"""UOp-built CPU kernels and cached shape-specialized kernel binding."""
import functools, math, platform
from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import Ops, KernelInfo

"""Cached UOp-kernel binding used by Mirage's optional CPU kernels."""

_KERNELS: dict[tuple, UOp] = {}

def _run_kernel(name:str, out:Tensor, *args:Tensor, fxn) -> Tensor:
  """Bind a previously built UOp kernel, like llm's _run_kernel."""
  key=(name,out.shape,out.dtype,out.device,tuple((a.shape,a.dtype,a.device) for a in args))
  if key not in _KERNELS:
    placeholders=[UOp.placeholder(s.shape,s.dtype,slot=i) for i,s in enumerate((out,*args))]
    _KERNELS[key]=fxn(*placeholders)
  return Tensor(out.uop.after(_KERNELS[key].call(out.uop,*[a.uop for a in args])))

_WHT_SCALE = 0.08838834764831845
_HAS_X86 = platform.machine().lower() in {"x86_64","amd64","i386","i686"}


def _wht128(v:list[UOp]) -> list[UOp]:
  """Build the normalized, in-place-order Walsh transform as a shared DAG."""
  assert len(v) == 128
  for width in (1, 2, 4, 8, 16, 32, 64):
    old = v
    v = old.copy()
    for base in range(0, 128, width * 2):
      for j in range(width):
        a, b = old[base+j], old[base+j+width]
        v[base+j], v[base+j+width] = a+b, a-b
  return [x * _WHT_SCALE for x in v]


def _tree_sum(v:list[UOp]) -> UOp:
  while len(v) > 1: v=[v[i]+v[i+1] for i in range(0,len(v)-1,2)]+(v[-1:] if len(v)&1 else [])
  return v[0]


def _amax(v:list[UOp]) -> UOp:
  ret = UOp.const(0.0, dtypes.float32)
  for x in v: ret = ret.maximum(x.abs())
  return ret


def _simd_dot(bits:int, tbl:UOp, ib:UOp, xq:UOp, xa:UOp) -> UOp:
  """One AVX2 128-value signed dot, expressed as a native UOp call."""
  code = r'''({
    typedef char v32 __attribute__((vector_size(32),aligned(1)));
    typedef short v16 __attribute__((vector_size(32)));
    typedef int v8 __attribute__((vector_size(32)));
    const v32 T=*(const v32*)({0});
    const signed char *xp=(const signed char*)({2}), *ap=(const signed char*)({3});
    v16 ones; for(int z=0;z<16;z++)ones[z]=1;
    v8 acc={};
  ''' + (r'''
    const v32 b=*(const v32*)({1});
    v32 mask; for(int z=0;z<32;z++)mask[z]=3;
    for(int k=0;k<4;k++) {
      v16 sh=__builtin_ia32_psrlwi256(__builtin_bit_cast(v16,b),2*k);
      v32 w=__builtin_ia32_pshufb256(T,__builtin_bit_cast(v32,sh)&mask);
      v32 xv=*(const v32*)(xp+k*32), av=*(const v32*)(ap+k*32);
      v32 ws=__builtin_ia32_psignb256(w,xv);
      #if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
      acc=__builtin_ia32_vpdpbusd256(acc,av,ws);
#else
      acc=acc+__builtin_ia32_pmaddwd256(__builtin_ia32_pmaddubsw256(av,ws),ones);
#endif
    }
  ''' if bits == 2 else r'''
    v32 mask; for(int z=0;z<32;z++)mask[z]=15;
    for(int c=0;c<2;c++) {
      const v32 b=*(const v32*)((const unsigned char*)({1})+c*32);
      v32 lo=__builtin_ia32_pshufb256(T,b&mask);
      v16 sh=__builtin_ia32_psrlwi256(__builtin_bit_cast(v16,b),4);
      v32 hi=__builtin_ia32_pshufb256(T,__builtin_bit_cast(v32,sh)&mask);
      v32 xv=*(const v32*)(xp+c*64), av=*(const v32*)(ap+c*64);
      v32 ws=__builtin_ia32_psignb256(lo,xv);
      #if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
      acc=__builtin_ia32_vpdpbusd256(acc,av,ws);
#else
      acc=acc+__builtin_ia32_pmaddwd256(__builtin_ia32_pmaddubsw256(av,ws),ones);
#endif
      xv=*(const v32*)(xp+c*64+32); av=*(const v32*)(ap+c*64+32);
      ws=__builtin_ia32_psignb256(hi,xv);
      #if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
      acc=__builtin_ia32_vpdpbusd256(acc,av,ws);
#else
      acc=acc+__builtin_ia32_pmaddwd256(__builtin_ia32_pmaddubsw256(av,ws),ones);
#endif
    }
  ''') + r'''
    int ret=0;for(int z=0;z<8;z++)ret+=acc[z];ret;
  })'''
  for i in range(4): code=code.replace('{'+str(i)+'}','@@'+str(i)+'@@')
  code=code.replace('{','{{').replace('}','}}')
  for i in range(4): code=code.replace('@@'+str(i)+'@@','{'+str(i)+'}')
  return UOp.native(code,shape=(),dtype=dtypes.int32,fmt=True).call(tbl,ib,xq,xa,inline=False)


@functools.lru_cache(None)
def cq_mm_fxn(M:int, N:int, K:int, bits:int):
  """Return a W2A8 packed-CQ matmul builder for an (M,K) x (K,N) product.

  ``out, x, idx, scales, cb`` have the same layout as ``CQ.mm``.  Activations
  are WHT-rotated and quantized independently for every 128-wide group, then
  stored in the packed order consumed by the CQ2/CQ4 SIMD decode.
  """
  assert bits in (2, 4) and M > 0 and N > 0 and K > 0
  G, PC = (K+127)//128, ((K+127)//128)*128
  group_bytes = bits*16
  name = f"uop_cactus_cq{bits}_w2a8_{M}_{K}_{N}"

  def fxn(out:UOp, x:UOp, idx:UOp, scales:UOp, cb:UOp) -> UOp:
    out, x, idx, scales, cb = out.flatten(), x.flatten(), idx.flatten(), scales.flatten(), cb.flatten()
    # Stack temporaries on CPU. REG avoids the memory fences associated with
    # AddrSpace.LOCAL while retaining explicit UOp stores and loads.
    xq = UOp.alloc((M*PC,), dtypes.int8, addrspace=AddrSpace.REG)
    xa = UOp.alloc((M*PC,), dtypes.int8, addrspace=AddrSpace.REG)
    sx = UOp.alloc((M*G,), dtypes.float32, addrspace=AddrSpace.REG)
    tbl = UOp.alloc((32,), dtypes.int8, addrspace=AddrSpace.REG)

    # Cactus uses an int8 codebook normalized by its largest absolute entry.
    cmax = _amax([cb[i].cast(dtypes.float32) for i in range(1 << bits)])
    cs = cmax / 127.0
    safe_cs = (cmax > 0).where(cs, UOp.const(1.0, dtypes.float32))
    table_stores = [tbl[i].store((cb[i%16].cast(dtypes.float32) / safe_cs).round().cast(dtypes.int8))
                    if i%16 < (1 << bits) else tbl[i].store(UOp.const(0, dtypes.int8)) for i in range(32)]
    table_done = UOp.group(*table_stores)

    # Activation preparation is shared by all N output rows. Its packed order
    # mirrors the original Cactus prep_x layout for each bit width.
    pm, pg = UOp.range(M, 0), UOp.range(G, 1)
    rotated = _wht128([x[(pm*K+pg*128+i).valid(pg*128+i < K)].cast(dtypes.float32) for i in range(128)])
    amax = _amax(rotated)
    inv = (amax > 0).where(127.0/amax, UOp.const(0.0, dtypes.float32))
    prep_stores = [sx[pm*G+pg].store(amax/127.0)]
    packed_positions = [(k*32+j, 4*j+k) for k in range(4) for j in range(32)] if bits == 2 else \
                       [(c*64+j+n*32, 2*(32*c+j)+n) for c in range(2) for j in range(32) for n in range(2)]
    for pos,natural in packed_positions:
      q = (rotated[natural]*inv).round().cast(dtypes.int8)
      prep_stores += [xq[pm*PC+pg*128+pos].store(q), xa[pm*PC+pg*128+pos].store(q.cast(dtypes.int32).abs().cast(dtypes.int8))]
    prep = UOp.group(*prep_stores).end(pg, pm)
    xq_r, xa_r, sx_r, tbl_r = xq.after(prep), xa.after(prep), sx.after(prep), tbl.after(table_done)

    # Accumulate each group's integer dot in float only after all 128 terms,
    # then apply activation and weight-group scales exactly once per group.
    m, r, g = UOp.range(M, 2), UOp.range(N, 3), UOp.range(G, 4)
    out_index = m*N+r
    init = out.after(prep, table_done)[out_index].store(UOp.const(0.0, dtypes.float32))
    if _HAS_X86:
      dot = _simd_dot(bits, tbl_r, idx[r*(G*group_bytes)+g*group_bytes],
                      xq_r[m*PC+g*128], xa_r[m*PC+g*128]).cast(dtypes.float32)
    else:
      terms = []
      for pos,natural in packed_positions:
        packed = idx[r*(G*group_bytes)+g*group_bytes+natural//(8//bits)].cast(dtypes.int32)
        code = (packed >> ((natural%(8//bits))*bits)) & ((1<<bits)-1)
        terms.append(tbl_r[code].cast(dtypes.int32)*xq_r[m*PC+g*128+pos].cast(dtypes.int32))
      dot = _tree_sum(terms).cast(dtypes.float32)
    group_value = dot * sx_r[m*G+g] * scales[r*G+g].cast(dtypes.float32)
    update = out.after(init, g)[out_index].store(out.after(init, g)[out_index].load() + group_value)
    groups_done = update.end(g)
    result = out.after(groups_done)[out_index].store(out.after(groups_done)[out_index].load() * cs)
    return result.end(r, m).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  return fxn


@functools.lru_cache(None)
def cq_rows_fxn(M:int, K:int, bits:int):
  """Return a packed-CQ row gather/dequant builder for ``M`` int32 ids."""
  assert bits in (2, 4) and M > 0 and K > 0
  G = (K+127)//128
  group_bytes, per_byte = bits*16, 8//bits
  name = f"uop_cactus_cq{bits}_rows_{M}_{K}"

  def fxn(out:UOp, ids:UOp, idx:UOp, scales:UOp, cb:UOp) -> UOp:
    out, ids, idx, scales, cb = out.flatten(), ids.flatten(), idx.flatten(), scales.flatten(), cb.flatten()
    m, g = UOp.range(M, 0), UOp.range(G, 1)
    row = ids[m].cast(dtypes.int64)
    scale = scales[row*G+g].cast(dtypes.float32)
    r = UOp.range(128, 2)
    packed = idx[row*(G*group_bytes)+g*group_bytes+r//per_byte].cast(dtypes.int32)
    code = (packed >> ((r%per_byte)*bits)) & ((1 << bits)-1)
    value = cb[code].cast(dtypes.float32)*scale

    if K % 128 == 0:
      # Decode straight into the output. Each of 64 iterations handles one
      # disjoint butterfly, so an in-place dynamic-length stage is safe.
      oi = m*K+g*128+r
      init = out.after(out[oi].store(value).end(r))
      s, r = UOp.range(7, 3), UOp.range(64, 4)
      length = UOp.const(1, dtypes.int) << s
      a = r+(r&(-length))  # 2*(r//length)*length + r%length, without div/mod
      state = out.after(init, s)
      oa = m*K+g*128+a
      av, bv = state[oa].load(), state[oa+length].load()
      # Folding normalization into the last stage avoids a separate copy and
      # preserves the original operation order (earlier multiplication is 1).
      final_scale = s.eq(6).where(UOp.const(_WHT_SCALE, dtypes.float32), UOp.const(1.0, dtypes.float32))
      stage = UOp.group(state[oa].store((av+bv)*final_scale),
                        state[oa+length].store((av-bv)*final_scale)).end(r, s)
      return stage.end(g, m).sink(arg=KernelInfo(name=name, opts_to_apply=()))

    # Partial groups need padded lanes, so use a 128-float stack temporary.
    v = UOp.alloc((128,), dtypes.float32, addrspace=AddrSpace.REG)
    init = v.after(v[r].store(value).end(r))
    s, r = UOp.range(7, 3), UOp.range(64, 4)
    length = UOp.const(1, dtypes.int) << s
    a = r+(r&(-length))
    state = v.after(init, s)
    av, bv = state[a].load(), state[a+length].load()
    final_scale = s.eq(6).where(UOp.const(_WHT_SCALE, dtypes.float32), UOp.const(1.0, dtypes.float32))
    stage = UOp.group(state[a].store((av+bv)*final_scale),
                      state[a+length].store((av-bv)*final_scale)).end(r, s)
    r = UOp.range(128, 5)
    state = v.after(stage)
    store = out.after(stage)[(m*K+g*128+r).valid(g*128+r < K)].store(state[r].load())
    return store.end(r, g, m).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  return fxn

__all__ = ["cq_mm_fxn", "cq_rows_fxn"]

@functools.lru_cache(None)
def _walsh512_fxn(M:int):
  name=f"mirage_uop_walsh512_{M}"
  scale=UOp.const(0.04419417382415922, dtypes.float32)
  def fxn(out:UOp, x:UOp) -> UOp:
    out,x=out.reshape(M,512),x.reshape(M,512)
    m=UOp.range(M,0)
    v=[UOp.alloc((512,),dtypes.float32,addrspace=AddrSpace.REG) for _ in range(2)]
    r=UOp.range(512,1)
    state=v[0].after(v[0][r].store(x[m,r]).end(r))
    length=1
    for stage in range(9):
      dst=v[(stage+1)&1]
      r=UOp.range(512,stage+2)
      a=(r//(2*length))*(2*length)+r%length
      av,bv=state[a].load(),state[a+length].load()
      butterfly=(r//length)%2
      value=butterfly.eq(0).where(av+bv,av-bv)
      state=dst.after(dst[r].store(value).end(r))
      length*=2
    r=UOp.range(512,11)
    gray=r^(r>>1)
    seq=UOp.const(0,dtypes.int)
    for b in range(9): seq=seq|(((gray>>b)&1)<<(8-b))
    store=out[m,r].store(state[seq].load()*scale)
    return store.end(r,m).sink(arg=KernelInfo(name=name))
  return fxn


def walsh512(x:Tensor) -> Tensor:
  assert x.device == "CPU" and x.dtype == dtypes.float32 and x.shape[-1] == 512
  shape=x.shape;flat=x.reshape(-1,512).contiguous();out=Tensor.empty(flat.shape,dtype=dtypes.float32,device="CPU")
  return _run_kernel(f'walsh512_{flat.shape[0]}',out,flat,fxn=_walsh512_fxn(flat.shape[0])).reshape(shape)


@functools.lru_cache(None)
def _fp32_mm_fxn(M:int,N:int,K:int):
  name=f"mirage_uop_fp32_mm_{M}_{N}_{K}"
  def fxn(out:UOp,x:UOp,w:UOp) -> UOp:
    out,x,w=out.reshape(M,N),x.reshape(M,K),w.reshape(K,N)
    # Four rows share each weight load, including a predicated final tile.
    mb=UOp.range((M+3)//4,0)
    n0=UOp.range(N,1)
    rows=[mb*4+i for i in range(4)]
    safe=[r.minimum(M-1) for r in rows]
    init=UOp.group(*[out[r.valid(r<M),n0].store(UOp.const(0.0,dtypes.float32)) for r in rows]).end(n0)
    acc=out.after(init)
    k,n=UOp.range(K,2),UOp.range(N,3)
    updates=[]
    for r,s in zip(rows,safe):
      updates.append(out[r.valid(r<M),n].store(acc.after(k,n)[s,n]+x[s,k]*w[k,n]))
    prog=UOp.group(*updates).end(n,k,mb)
    return prog.sink(arg=KernelInfo(name=name))
  return fxn


def fp32_mm(x:Tensor,w:Tensor) -> Tensor:
  assert x.device == w.device == "CPU" and x.dtype == w.dtype == dtypes.float32 and x.ndim == w.ndim == 2
  M,K=x.shape;N=w.shape[1]
  assert w.shape[0] == K
  out=Tensor.empty((M,N),dtype=dtypes.float32,device="CPU")
  return _run_kernel(f'fp32_mm_{M}_{N}_{K}',out,x.contiguous(),w.contiguous(),fxn=_fp32_mm_fxn(M,N,K))


@functools.lru_cache(None)
def _depthwise3_fxn(N:int,C:int,H:int,W:int,SY:int,SX:int):
  HO,WO=(H+SY-1)//SY,(W+SX-1)//SX
  name=f"mirage_uop_dw3_{N}_{C}_{H}_{W}_{SY}_{SX}"
  def fxn(out:UOp,x:UOp,w:UOp) -> UOp:
    out,x,w=out.reshape(N,C,HO,WO),x.reshape(N,C,H,W),w.reshape(3,3,C)
    n,c,oy,ox=(UOp.range(sz,i) for i,sz in enumerate((N,C,HO,WO)))
    acc=UOp.const(0.0,dtypes.float32)
    for ky in range(3):
      for kx in range(3):
        iy,ix=oy*SY+ky-1,ox*SX+kx-1
        valid=(iy>=0)&(iy<H)&(ix>=0)&(ix<W)
        sy,sx=iy.maximum(0).minimum(H-1),ix.maximum(0).minimum(W-1)
        acc=acc+valid.where(x[n,c,sy,sx]*w[ky,kx,c],UOp.const(0.0,dtypes.float32))
    return out[n,c,oy,ox].store(acc).end(ox,oy,c,n).sink(arg=KernelInfo(name=name))
  return fxn


def depthwise3(x:Tensor,w:Tensor,stride:tuple[int,int]) -> Tensor:
  assert x.device == w.device == "CPU" and x.dtype == w.dtype == dtypes.float32
  assert x.ndim == 4 and w.shape == (3,3,1,x.shape[1])
  N,C,H,W=x.shape;SY,SX=stride
  out=Tensor.empty((N,C,(H+SY-1)//SY,(W+SX-1)//SX),dtype=dtypes.float32,device="CPU")
  return _run_kernel(f'dw3_{N}_{C}_{H}_{W}_{SY}_{SX}',out,x.contiguous(),w.contiguous(),fxn=_depthwise3_fxn(N,C,H,W,SY,SX))


@functools.lru_cache(None)
def _top_attention_fxn(T:int):
  name=f"mirage_uop_top_attention_{T}"
  scale=UOp.const(0.1767766952966369,dtypes.float32)
  neg_inf=UOp.const(-math.inf,dtypes.float32)
  zero=UOp.const(0.0,dtypes.float32)
  def fxn(out:UOp,q:UOp,k:UOp,v:UOp,valid:UOp) -> UOp:
    out,q,k,v=out.reshape(T,4,64),q.reshape(4,T,32),k.reshape(T,32),v.reshape(T,64)
    valid=valid.flatten()
    h,i=UOp.range(4,0),UOp.range(T,1)
    scores=UOp.alloc((T,),dtypes.float32,addrspace=AddrSpace.REG)
    acc=UOp.alloc((64,),dtypes.float32,addrspace=AddrSpace.REG)

    # QK^T, with invalid keys represented by -infinity before the max.
    j=UOp.range(T,2)
    d=UOp.range(32,3)
    dot=(q[h,i,d]*k[j,d]).reduce(d,arg=Ops.ADD)*scale
    score_st=scores[j].store(valid[j].where(dot,neg_inf)).end(j)
    scores_r=scores.after(score_st)
    jm=UOp.range(T,4)
    mx=scores_r[jm].load().reduce(jm,arg=Ops.MAX)

    # Reuse the score array for exp(score-max), then reduce its denominator.
    je=UOp.range(T,5)
    exp_st=scores[je].store((scores_r[je].load()-mx).exp()).end(je)
    exp_scores=scores.after(exp_st)
    js=UOp.range(T,6)
    denom=exp_scores[js].load().reduce(js,arg=Ops.ADD)

    di=UOp.range(64,7)
    acc_zero=acc.after(h,i)[di].store(zero).end(di)
    acc_r=acc.after(acc_zero,exp_st)
    ja,da=UOp.range(T,8),UOp.range(64,9)
    acc_st=acc[da].store(acc_r.after(ja,da)[da]+exp_scores[ja].load()*v[ja,da]).end(da,ja)
    acc_out=acc.after(acc_st)
    do=UOp.range(64,10)
    store=out[i,h,do].store(acc_out[do].load()/denom)
    return store.end(do,i,h).sink(arg=KernelInfo(name=name))
  return fxn


def top_attention(q:Tensor,k:Tensor,v:Tensor,valid:Tensor) -> Tensor:
  T=q.shape[2]
  assert q.device == k.device == v.device == valid.device == "CPU"
  assert q.shape == (1,4,T,32) and k.shape == (1,1,T,32) and v.shape == (1,1,T,64)
  out=Tensor.empty((1,T,4,64),dtype=dtypes.float32,device="CPU")
  return _run_kernel(f'top_attention_{T}',out,q.contiguous(),k.contiguous(),v.contiguous(),valid.contiguous(),fxn=_top_attention_fxn(T))
