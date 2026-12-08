"""Cactus archive schema, packed linear projections, and model assembly."""
from __future__ import annotations
import functools, struct
from pathlib import Path
from tinygrad import Tensor, Device, dtypes
from tinygrad.nn.state import load_state_dict
from tinygrad.helpers import SLOP
from examples.mirage.kernels import _run_kernel, cq_mm_fxn, cq_rows_fxn

CHARSET_ENTRY, VOCAB_ENTRY = 804, 805

CB_SLICES = {2: slice(0,4), 4: slice(12,28)}

class PackedLinear:
  def __init__(self, weight:Tensor, K:int, bits:int):
    self.weight,self.K,self.bits = weight,K,bits
    self.idx = self.scales = self.cb = None
  @classmethod
  def empty(cls, N:int, K:int, bits:int):
    return cls(Tensor.empty((N,K),dtype=dtypes.float32),K,bits)
  @property
  def N(self): return self.weight.shape[0]
  @property
  def shape(self): return self.N,self.K
  @property
  def T(self): return self
  def __getitem__(self,index): return packed_row(self,index)
  @property
  def G(self): return (self.K+127)//128
  @property
  def PC(self): return self.G*128
  @staticmethod
  def dequant_parts(idx:Tensor, scales:Tensor, cb:Tensor, K:int, bits:int) -> Tensor:
    ids=Tensor.arange(idx.shape[0],dtype=dtypes.int32)
    out=Tensor.empty((idx.shape[0],K),dtype=dtypes.float32,device='CPU')
    return _run_kernel(f'cq{bits}_dequant_{idx.shape[0]}_{K}',out,ids,idx,scales,cb,fxn=cq_rows_fxn(idx.shape[0],K,bits))
  @classmethod
  def from_parts(cls, idx:Tensor, scales:Tensor, cb:Tensor, K:int, bits:int):
    return cls(cls.dequant_parts(idx,scales,cb,K,bits),K,bits)
  @classmethod
  def from_blob(cls, blob:bytes, shape:tuple[int,int], bits:int, codebook:tuple[float,...]):
    N,K=shape; G=(K+127)//128; PC=G*128; rb=PC*bits//8; ib=N*rb
    idx=Tensor(blob[:ib],dtype=dtypes.uint8,device='CPU').reshape(N,rb)
    scales=Tensor(blob[ib:ib+N*G*2],dtype=dtypes.float16,device='CPU').reshape(N,G)
    cb=Tensor(list(codebook[CB_SLICES[bits]]),dtype=dtypes.float32,device='CPU')
    return cls.from_parts(idx,scales,cb,K,bits)
  def set_quantized(self):
    """Recover packed buffers from the lazy dequantization expression, as GGUF does."""
    if self.idx is not None: return
    from tinygrad.uop.ops import Ops
    calls = [u for u in self.weight.uop.toposort() if u.op is Ops.CALL and getattr(u.body.arg,'name','').startswith('uop_cactus_cq')]
    if len(calls) != 1: raise ValueError('unable to recover packed CQ buffers')
    self.idx,self.scales,self.cb = (Tensor(x).contiguous() for x in calls[0].src[3:6])
  @functools.cached_property
  def tensor_args(self):
    self.set_quantized()
    ts=self.idx,self.scales,self.cb
    Tensor.realize(*ts)
    return ts
  def tensors(self): return self.tensor_args
  def dequant(self) -> Tensor: return self.weight
  @functools.cached_property
  def dense(self): return self.weight
  def mm(self,x:Tensor) -> Tensor:
    assert x.device == 'CPU' and x.dtype == dtypes.float32 and x.ndim == 2 and x.shape[1] == self.K
    if not SLOP: return x@self.dense.T
    M=x.shape[0]; idx,scales,cb=self.tensors()
    out=Tensor.empty((M,self.N),dtype=dtypes.float32,device='CPU')
    return _run_kernel(f'cq{self.bits}_mm_{M}_{self.K}_{self.N}',out,x,idx,scales,cb,fxn=cq_mm_fxn(M,self.N,self.K,self.bits))

class PackedCombined:
  def __init__(self,q:PackedLinear,layers:int=8): self.q,self.layers=q,layers
  def __getitem__(self,layer:int) -> PackedLinear:
    rows=self.q.N//self.layers
    idx,scales=self.q.tensors()[:2]
    return PackedLinear.from_parts(idx[layer*rows:(layer+1)*rows].contiguous(),self.q.scales[layer*rows:(layer+1)*rows].contiguous(),
                                   self.q.cb,self.q.K,self.q.bits)

def packed_cat(weights:list[PackedLinear]) -> PackedLinear:
  assert weights and all(q.K == weights[0].K and q.bits == weights[0].bits for q in weights)
  parts = [q.tensors() for q in weights]
  return PackedLinear.from_parts(parts[0][0].cat(*[p[0] for p in parts[1:]]),parts[0][1].cat(*[p[1] for p in parts[1:]]),
                                 weights[0].cb,weights[0].K,weights[0].bits)

def gather_packed(q:PackedLinear,ids) -> Tensor:
  if not isinstance(ids,Tensor): ids=Tensor(ids,dtype=dtypes.int32)
  shape=ids.shape
  flat = ids.reshape(1).clone().contiguous() if shape == () else ids.reshape(-1).contiguous()
  flat = flat.cast(dtypes.int32)
  idx,scales,cb=q.tensors()
  if not SLOP: return q.dense[flat].reshape(*shape,q.K)
  out=Tensor.empty((flat.shape[0],q.K),dtype=dtypes.float32,device='CPU')
  y=_run_kernel(f'cq{q.bits}_rows_{flat.shape[0]}_{q.K}',out,flat,idx,scales,cb,fxn=cq_rows_fxn(flat.shape[0],q.K,q.bits))
  return y.reshape(*shape,q.K)

def packed_row(q:PackedLinear,index) -> Tensor:
  if isinstance(index,tuple):
    table,ids=index
    return gather_packed(q,(ids if isinstance(ids,Tensor) else Tensor(ids,dtype=dtypes.int32))+table*18432)
  return gather_packed(q,index)

class PlanItem:
  def __init__(self, entry:int, name:str, shape:tuple[int,...], how:str="store", layer:int|None=None):
    self.entry, self.name, self.shape = entry, name, shape
    self.how, self.layer = how, layer


def mirage_plan() -> list[PlanItem]:
    p: list[PlanItem] = []

    def add(entry: int, name: str, shape: tuple[int, ...] | list[int],
            how: str = "store", layer: int | None = None) -> None:
        p.append(PlanItem(entry, name, tuple(shape), how, layer))

    add(0, "embedding/embedding", (8299, 512), "reshape")
    pre = "stack/layers/block/"
    for l in range(8):
        b = 1 + 27 * l
        add(b, pre + "ZCRMSNorm_0/scale", (8, 512), layer=l)
        for off, proj, rows in ((1, "q", 384), (2, "k", 96), (3, "v", 128)):
            add(b + off, pre + f"self_attn/{proj}_proj/kernel", (8, 512, rows), "T", l)
        for off, proj, rows in ((4, "q", 384), (5, "k", 96), (6, "v", 128)):
            add(b + off, pre + f"self_attn/{proj}_taps", (8, 3, rows), layer=l)
        add(b + 7, pre + "self_attn/q_norm/scale", (8, 48), layer=l)
        add(b + 8, pre + "self_attn/k_norm/scale", (8, 48), layer=l)
        add(b + 9, pre + "self_attn/gate_proj/kernel", (8, 512, 512), "T", l)
        add(b + 10, pre + "self_attn/out_proj/kernel", (8, 512, 512), "T", l)
        add(b + 11, pre + "post_attn_norm/scale", (8, 512), layer=l)
        add(b + 12, pre + "attn_gate", (8,), layer=l)
        add(b + 13, pre + "pre_hada_norm/scale", (8, 512), layer=l)
        h = pre + "hadamard_mlp/"
        for off, name in ((14, "d1"), (15, "d2"), (16, "b2"), (17, "d3"), (18, "d4")):
            add(b + off, h + name, (8, 512), layer=l)
        for off, name, n in ((19, "w1a", 16), (20, "w1b", 32), (21, "w2a", 16),
                             (22, "w2b", 32), (23, "w3a", 16), (24, "w3b", 32)):
            add(b + off, h + name, (8, n, n), layer=l)
        add(b + 25, h + "cond_v", (8, 512, 8), layer=l)
        add(b + 26, h + "cond_u", (8, 8, 512), layer=l)

    for off, name, shape in ((217, "stack/mhc_a_pre", (8,)), (218, "stack/mhc_a_post", (8,)),
                             (219, "stack/mhc_a_res", (8,)), (220, "stack/mhc_b_pre", (8, 4)),
                             (221, "stack/mhc_b_post", (8, 4)), (222, "stack/mhc_b_res", (8, 4, 4))):
        add(off, name, shape)
    for off, part, rows in ((223, "pre", 32), (224, "post", 32), (225, "res", 128)):
        add(off, f"stack/mhc_phi_{part}", (8, 2048, rows // 8), "T_per_layer")
    for i in range(2):
        b = 228 + 4 * i
        add(b, f"engrams_{i}/embedding", (4, 18432, 128), "reshape")
        add(b + 1, f"engrams_{i}/key_proj/kernel", (512, 512), "T")
        add(b + 2, f"engrams_{i}/value_proj/kernel", (512, 512), "T")
        add(b + 3, f"engrams_{i}/taps", (4, 512))
    add(236, "stack/final_norm/scale", (512,))

    for l in range(8):
        b = 238 + 10 * l
        add(b, pre + "cross_norm/scale", (8, 512), layer=l)
        for off, proj, rows in ((1, "q", 384), (2, "k", 384), (3, "v", 512),
                                (4, "gate", 512), (5, "out", 512)):
            add(b + off, pre + f"cross_attn/{proj}_proj/kernel", (8, 512, rows), "T", l)
        add(b + 6, pre + "cross_attn/q_norm/scale", (8, 48), layer=l)
        add(b + 7, pre + "cross_attn/k_norm/scale", (8, 48), layer=l)
        add(b + 8, pre + "post_cross_norm/scale", (8, 512), layer=l)
        add(b + 9, pre + "cross_gate", (8,), layer=l)

    add(318, "pe_gate", (1,))
    add(319, "stem/w0", (3, 3, 3, 32))
    add(320, "stem/norm_0/scale", (32,))
    for j, (cin, cout) in enumerate(((32, 64), (64, 128), (128, 256), (256, 512)), 1):
        b = 318 + 3 * j
        add(b, f"stem/dw_{j}", (3, 3, 1, cin))
        add(b + 1, f"stem/pw_{j}/kernel", (cin, cout))
        add(b + 2, f"stem/norm_{j}/scale", (cout,))

    for i in range(16):
        b, q = 333 + 13 * i, f"body_{i}/"
        for off, name, shape in (
            (0, "mix_norm/scale", (512,)), (1, "mix/dw_value", (3, 3, 1, 512)),
            (2, "mix/b_value", (512,)), (3, "mix/dw_gate", (3, 3, 1, 512)),
            (4, "mix/b_gate", (512,)), (5, "mix/dw_down", (3, 3, 1, 512)),
            (6, "hconv_norm/scale", (512,)), (7, "hconv/gate_conv", (512, 65)),
            (8, "hconv/gate_bias", (512,)), (9, "hconv/value_conv", (512, 65)),
            (10, "hconv/out_conv", (512, 65)), (11, "grn/gamma", (512,)),
            (12, "grn/beta", (512,))):
            add(b + off, q + name, shape)

    for t in range(12):
        b, q = 541 + 15 * t, f"top_{t}/"
        add(b, q + "attn_norm/scale", (512,))
        for off, proj, shape in ((1, "q", (512, 128)), (2, "k", (512, 32)),
                                 (3, "v", (512, 64)), (4, "gate", (512, 256)),
                                 (5, "out", (256, 512))):
            add(b + off, q + f"self_attn/{proj}_proj/kernel", shape, "T")
        add(b + 6, q + "self_attn/q_norm/scale", (32,))
        add(b + 7, q + "self_attn/k_norm/scale", (32,))
        add(b + 8, q + "post_attn_norm/scale", (512,))
        add(b + 9, q + "attn_gate", (1,))
        add(b + 10, q + "hconv_norm/scale", (512,))
        add(b + 11, q + "hconv/gate_conv", (512, 65))
        add(b + 12, q + "hconv/gate_bias", (512,))
        add(b + 13, q + "hconv/value_conv", (512, 65))
        add(b + 14, q + "hconv/out_conv", (512, 65))

    add(721, "enc_norm/scale", (512,))
    add(722, "registers", (4, 512))
    for l in range(12):
        add(723 + l, f"level_norm_{l}/scale", (512,))
    add(735, "level_gates", (12, 512))
    for entry, name, shape in (
        (736, "dense/coarse/kernel", (512, 128)), (737, "dense/fine/kernel", (128, 128)),
        (738, "dense/mid/kernel", (256, 128)), (739, "dense/neck_norm/scale", (128,)),
        (740, "dense/neck_dw", (3, 3, 1, 128)), (741, "dense/neck_pw/kernel", (128, 128))):
        add(entry, name, shape)
    for i in range(3):
        b = 742 + 3 * i
        add(b, f"dense/block_norm_{i}/scale", (128,))
        add(b + 1, f"dense/dw_{i}", (3, 3, 1, 128))
        add(b + 2, f"dense/pw_{i}/kernel", (128, 128))
    add(751, "dense/final_norm/scale", (128,))
    add(752, "dense/out/kernel", (128, 10))
    add(753, "dense/bias", (10,))
    add(754, "dense/edge/kernel", (64, 128))
    for prefix, b in (("proto", 755), ("coef", 763)):
        for i in range(2):
            add(b + 3 * i, f"dense/{prefix}_norm_{i}/scale", (128,))
            add(b + 3 * i + 1, f"dense/{prefix}_dw_{i}", (3, 3, 1, 128))
            add(b + 3 * i + 2, f"dense/{prefix}_pw_{i}/kernel", (128, 128))
        add(b + 6, f"dense/{prefix}_final_norm/scale", (128,))
        add(b + 7, f"dense/{'protos' if prefix == 'proto' else 'coef'}/kernel", (128, 32))
    add(771, "slot_proj/kernel", (192, 512))
    add(772, "slot_norm/scale", (512,))
    add(773, "slot_pool/kernel", (512, 512), "T")

    add(774, "reader/w0", (3, 3, 3, 32))
    add(775, "reader/stage_norm_0/scale", (32,))
    for j, (cin, cout) in enumerate(((32, 64), (64, 128), (128, 384))):
        b = 776 + 3 * j
        add(b, f"reader/dw_{j}", (3, 3, 1, cin))
        add(b + 1, f"reader/pw_{j}/kernel", (cin, cout), "T")
        add(b + 2, f"reader/stage_norm_{j + 1}/scale", (cout,))
    for b in range(4):
        i = 785 + 4 * b
        add(i, f"reader/norm_{b}/scale", (384,))
        add(i + 1, f"reader/mix_{b}", (1, 5, 1, 384))
        add(i + 2, f"reader/up_{b}/kernel", (384, 768), "T")
        add(i + 3, f"reader/down_{b}/kernel", (384, 384), "T")
    add(801, "reader/final_norm/scale", (384,))
    add(802, "reader/out/kernel", (384, 307), "T")
    add(803, "reader/out/bias", (307,))

    entries = [x.entry for x in p]
    assert len(entries) == 801 and len(set(entries)) == 801
    assert entries == sorted(entries)
    assert set(entries) | set(EXTRA_ENTRIES) == set(range(806))
    assert not set(entries) & set(EXTRA_ENTRIES)
    return p


EXTRA_ENTRIES = {
    226: "hmlp/perm1",       # float32 integer-valued permutation, seed 11
    227: "hmlp/perm2",       # float32 integer-valued permutation, seed 13
    237: "vision/manifest",  # 36 float32 configuration values; no checkpoint tensor
    804: "reader/charset",   # float32 Unicode code points
    805: "tokenizer/vocab",  # RAW SentencePiece-like blob, including scores/header
}


class Archive:
  def __init__(self,path:Path):
    self.data = path.read_bytes()
    fields = struct.unpack_from("<48I",self.data,0)
    if fields[0] != 0x05E12A84: raise ValueError("not a Cactus archive")
    self.codebook = struct.unpack_from(f"<{fields[2]}f",self.data,196)
    off = 196 + 4*fields[2]
    self.entries = []
    for _ in range(fields[1]):
      dtype,ndim = self.data[off],self.data[off+1]
      start,nbytes = struct.unpack_from("<QQ",self.data,off+20)
      self.entries.append((dtype,struct.unpack_from("<4I",self.data,off+4)[:ndim],start,nbytes,*struct.unpack_from("<II",self.data,off+36)))
      off += 44
  def raw(self,i:int) -> bytes:
    _,_,start,nbytes,_,_ = self.entries[i]
    return self.data[start:start+nbytes]
  def cq(self,i:int) -> PackedLinear:
    dtype,shape,_,_,_,bits = self.entries[i]
    assert dtype == 3
    return PackedLinear.from_blob(self.raw(i),shape,bits,self.codebook)
  def array(self,i:int) -> Tensor:
    dtype,shape,_,_,_,_ = self.entries[i]
    assert dtype in (1,2)
    return Tensor(self.raw(i),dtype=dtypes.float16 if dtype == 1 else dtypes.float32,device='CPU').float().reshape(shape)
  def non_cq_weights(self) -> dict[str,Tensor]:
    arrays:dict[str,Tensor|list[Tensor|None]] = {}
    for item in mirage_plan():
      if self.entries[item.entry][0] == 3: continue
      a = self.array(item.entry)
      if item.layer is None: arrays[item.name] = a.reshape(item.shape)
      else:
        if item.name not in arrays: arrays[item.name] = [None]*item.shape[0]
        arrays[item.name][item.layer] = a.reshape(item.shape[1:])
    ret = {k:(Tensor.stack(*v) if isinstance(v,list) else v).to(Device.DEFAULT) for k,v in arrays.items()}
    Tensor.realize(*ret.values())
    return ret
  def charset(self) -> str:
    raw = self.raw(CHARSET_ENTRY)
    return "".join(chr(int(c)) for c in struct.unpack(f"<{len(raw)//4}f",raw))


def cq_plan() -> list[dict]:
  plan = []
  def add(entry,name,shape,how="T",bits=2,layer=None):
    plan.append(dict(entry=entry,name=name,shape=shape,how=how,bits=bits,layer=layer))
  add(0,"embedding/embedding",(8299,512),"reshape",4)
  for l in range(8):
    for k,proj,rows in ((0,"q",384),(1,"k",96),(2,"v",128),(8,"gate",512),(9,"out",512)):
      add(2+27*l+k,f"stack/layers/block/self_attn/{proj}_proj/kernel",(rows,512),layer=l)
  for k,part,rows in ((0,"pre",32),(1,"post",32),(2,"res",128)):
    add(223+k,f"stack/mhc_phi_{part}",(rows,2048),"T_per_layer",4)
  for i in range(2):
    add(228+4*i,f"engrams_{i}/embedding",(73728,128),"reshape")
    add(229+4*i,f"engrams_{i}/key_proj/kernel",(512,512))
    add(230+4*i,f"engrams_{i}/value_proj/kernel",(512,512))
  for l in range(8):
    for k,proj,rows in ((0,"q",384),(1,"k",384),(2,"v",512),(3,"gate",512),(4,"out",512)):
      add(239+10*l+k,f"stack/layers/block/cross_attn/{proj}_proj/kernel",(rows,512),layer=l)
  for t in range(12):
    for k,proj,shape in ((0,"q",(128,512)),(1,"k",(32,512)),(2,"v",(64,512)),(3,"gate",(256,512)),(4,"out",(512,256))):
      add(542+15*t+k,f"top_{t}/self_attn/{proj}_proj/kernel",shape)
  add(773,"slot_pool/kernel",(512,512))
  for j,shape in enumerate(((64,32),(128,64),(384,128))): add(777+3*j,f"reader/pw_{j}/kernel",shape)
  for b in range(4):
    add(787+4*b,f"reader/up_{b}/kernel",(768,384))
    add(788+4*b,f"reader/down_{b}/kernel",(384,384))
  add(802,"reader/out/kernel",(307,384))
  return plan


def load_from_cact(path:Path):
  archive = Archive(path)
  p = archive.non_cq_weights()
  for item in cq_plan():
    q,name,layer = archive.cq(item["entry"]),item["name"],item["layer"]
    if layer is None: p[name] = PackedCombined(q) if item["how"] == "T_per_layer" else q
    else:
      if name not in p or not isinstance(p[name],list): p[name] = [None]*8
      p[name][layer] = q

  # Concatenate packed rows once. Runtime modules see one actual projection.
  for site in range(2):
    pre = f"engrams_{site}/"
    p[f"__engram_{site}"] = packed_cat([p[pre+"key_proj/kernel"],p[pre+"value_proj/kernel"]])
  for l in range(8):
    pre = "stack/layers/block/"
    p[f"__self_{l}"] = packed_cat([p[pre+f"self_attn/{n}_proj/kernel"][l] for n in ("q","k","v","gate")])
    p[f"__cross_kv_{l}"] = packed_cat([p[pre+"cross_attn/k_proj/kernel"][l],p[pre+"cross_attn/v_proj/kernel"][l]])
    p[f"__cross_qg_{l}"] = packed_cat([p[pre+"cross_attn/q_proj/kernel"][l],p[pre+"cross_attn/gate_proj/kernel"][l]])
    p[f"__mhc_{l}"] = packed_cat([p[f"stack/mhc_phi_{n}"][l] for n in ("pre","post","res")])
  for t in range(12):
    pre = f"top_{t}/self_attn/"
    p[f"__top_{t}"] = packed_cat([p[pre+f"{n}_proj/kernel"] for n in ("q","k","v","gate")])

  # Fused projections replace, rather than duplicate, their source matrices.
  for site in range(2):
    for name in ("key_proj","value_proj"): del p[f"engrams_{site}/{name}/kernel"]
  for name in ("q","k","v","gate"):
    del p[f"stack/layers/block/self_attn/{name}_proj/kernel"]
    del p[f"stack/layers/block/cross_attn/{name}_proj/kernel"]
  for name in ("pre","post","res"): del p[f"stack/mhc_phi_{name}"]
  for t in range(12):
    for name in ("q","k","v","gate"): del p[f"top_{t}/self_attn/{name}_proj/kernel"]
  # CQ weights are loaded as lazy dequantization expressions. PackedLinear
  # recovers idx/scales/cb on first use, just like GGUF's set_quantized path.
  model = build_model()
  load_state_dict(model,archive_state_dict(model,p),strict=True,verbose=False,realize=False)
  return model

# Legacy RandomState uses MT19937 and this masked-rejection shuffle. These are
# model architecture constants, not tensors stored in either weight format.
class _MT19937:
  def __init__(self, seed:int):
    self.mt = [0]*624
    self.mt[0] = seed & 0xffffffff
    for i in range(1,624): self.mt[i] = (1812433253*(self.mt[i-1]^(self.mt[i-1]>>30))+i) & 0xffffffff
    self.i = 624

  def u32(self) -> int:
    if self.i >= 624:
      for i in range(624):
        y = (self.mt[i]&0x80000000)|(self.mt[(i+1)%624]&0x7fffffff)
        self.mt[i] = self.mt[(i+397)%624]^(y>>1)^(0x9908b0df if y&1 else 0)
      self.i = 0
    y = self.mt[self.i]
    self.i += 1
    y ^= y>>11
    y ^= (y<<7)&0x9d2c5680
    y ^= (y<<15)&0xefc60000
    y ^= y>>18
    return y & 0xffffffff

  def interval(self, m:int) -> int:
    mask = m
    for shift in (1,2,4,8,16): mask |= mask>>shift
    while True:
      value = self.u32()&mask
      if value <= m: return value

  def permutation(self, n:int) -> list[int]:
    out = list(range(n))
    for i in range(n-1,0,-1):
      j = self.interval(i)
      out[i],out[j] = out[j],out[i]
    return out


def build_model():
  from examples.mirage.model import HConvGLU, BodyBlock, TopBlock, ResBlock, Neck, StemStage, Stem, MaskHead
  from examples.mirage.model import ReaderStage, ReaderBlock, Reader, Engram, HadamardMLP, MHC, DecoderLayer, DecoderStack
  from examples.mirage.model import walsh_sequency, DIM
  W = walsh_sequency(DIM)
  perm1 = Tensor(_MT19937(11).permutation(DIM),dtype=dtypes.int32)
  perm2 = Tensor(_MT19937(13).permutation(DIM),dtype=dtypes.int32)
  stem = Stem([StemStage(cin,cout) for cin,cout in ((32,64),(64,128),(128,256),(256,512))])
  body = [BodyBlock(HConvGLU(W)) for _ in range(16)]
  top = [TopBlock(HConvGLU(W)) for _ in range(12)]
  neck = Neck(ResBlock(),[ResBlock() for _ in range(3)])
  reader = Reader([ReaderStage(cin,cout,stride) for (cin,cout),stride in zip(((32,64),(64,128),(128,384)),((2,2),(2,1),(2,1)))],
                  [ReaderBlock() for _ in range(4)])
  engrams = {site:Engram() for site in (3,7)}
  layers = [DecoderLayer(l,engrams.get(l),HadamardMLP(perm1,perm2),MHC()) for l in range(8)]
  stack = DecoderStack(layers)
  from examples.mirage.model import Mirage
  return Mirage(stem,body,top,neck,MaskHead([ResBlock() for _ in range(2)]),MaskHead([ResBlock() for _ in range(2)]),reader,stack)


def archive_state_dict(model, p:dict) -> dict[str,Tensor]:
  """Convert archive names to module paths; every source tensor must be consumed."""
  from tinygrad.nn.state import get_state_dict
  flat = {}
  for key,value in p.items():
    if isinstance(value,list):
      assert len(value) == 8 and all(x is not None for x in value)
      for l,x in enumerate(value): flat[f"{key}[{l}]"] = x
    elif isinstance(value,Tensor) and (key.startswith("stack/layers/block/") or key.startswith("stack/mhc_")) and value.shape[0] == 8:
      for l in range(8): flat[f"{key}[{l}]"] = value[l]
    else: flat[key] = value
  out,used = {},set()
  def assign(dst,value):
    key = dst+'.weight' if isinstance(value,PackedLinear) else dst
    assert key not in out
    out[key] = value.weight if isinstance(value,PackedLinear) else value
  def take(src,dst):
    assert src in flat and src not in used, src
    used.add(src); assign(dst,flat[src])
  def take_indexed(src,l,dst): take(f"{src}[{l}]",dst)

  take("embedding/embedding","stack.T")
  out["T.weight"] = out["stack.T.weight"]
  take("registers","registers"); take("enc_norm/scale","enc_norm")
  for l in range(12): take(f"level_norm_{l}/scale",f"level_norms.{l}")
  take("level_gates","level_gates")

  take("stem/w0","stem.w0"); take("stem/norm_0/scale","stem.norm0")
  for j in range(1,5):
    dst=f"stem.stages.{j-1}"
    take(f"stem/dw_{j}",dst+".dw"); take(f"stem/pw_{j}/kernel",dst+".pw"); take(f"stem/norm_{j}/scale",dst+".norm")

  def hconv(src,dst):
    for name in ("gate_conv","gate_bias","value_conv","out_conv"): take(f"{src}/{name}",f"{dst}.{name}")
  for i in range(16):
    src,dst=f"body_{i}",f"body.{i}"
    for name,attr in (("mix_norm/scale","mix_norm"),("mix/dw_value","dw_value"),("mix/b_value","b_value"),
                      ("mix/dw_gate","dw_gate"),("mix/b_gate","b_gate"),("mix/dw_down","dw_down"),
                      ("hconv_norm/scale","hconv_norm"),("grn/gamma","grn_gamma"),("grn/beta","grn_beta")):
      take(f"{src}/{name}",f"{dst}.{attr}")
    hconv(src+"/hconv",dst+".hconv")
  for l in range(12):
    src,dst=f"top_{l}",f"top.{l}"
    take(f"__top_{l}",dst+".projection")
    for name,attr in (("attn_norm/scale","attn_norm"),("self_attn/out_proj/kernel","out_proj"),
                      ("self_attn/q_norm/scale","q_norm"),("self_attn/k_norm/scale","k_norm"),
                      ("post_attn_norm/scale","post_attn_norm"),("attn_gate","attn_gate"),("hconv_norm/scale","hconv_norm")):
      take(f"{src}/{name}",f"{dst}.{attr}")
    hconv(src+"/hconv",dst+".hconv")

  for name in ("coarse","mid","fine"): take(f"dense/{name}/kernel",f"neck.{name}")
  def res(src,dst):
    take(src+"_norm/scale",dst+".norm"); take(src+"_dw",dst+".dw"); take(src+"_pw/kernel",dst+".pw")
  res("dense/neck","neck.neck")
  for i in range(3):
    take(f"dense/block_norm_{i}/scale",f"neck.blocks.{i}.norm")
    take(f"dense/dw_{i}",f"neck.blocks.{i}.dw"); take(f"dense/pw_{i}/kernel",f"neck.blocks.{i}.pw")
  take("dense/final_norm/scale","neck.final_norm")
  take("dense/out/kernel","det_out"); take("dense/bias","det_bias"); take("dense/edge/kernel","edge")
  for name in ("proto","coef"):
    for i in range(2):
      take(f"dense/{name}_norm_{i}/scale",f"{name}.blocks.{i}.norm")
      take(f"dense/{name}_dw_{i}",f"{name}.blocks.{i}.dw"); take(f"dense/{name}_pw_{i}/kernel",f"{name}.blocks.{i}.pw")
    take(f"dense/{name}_final_norm/scale",f"{name}.final_norm")
    take(f"dense/{'protos' if name == 'proto' else 'coef'}/kernel",f"{name}.out")
  take("pe_gate","pe_gate"); take("slot_proj/kernel","slot_proj"); take("slot_norm/scale","slot_norm"); take("slot_pool/kernel","slot_pool")

  take("reader/w0","reader.w0"); take("reader/stage_norm_0/scale","reader.norm0")
  for j in range(3):
    dst=f"reader.stages.{j}"
    take(f"reader/dw_{j}",dst+".dw"); take(f"reader/pw_{j}/kernel",dst+".pw"); take(f"reader/stage_norm_{j+1}/scale",dst+".norm")
  for b in range(4):
    dst=f"reader.blocks.{b}"
    take(f"reader/norm_{b}/scale",dst+".norm"); take(f"reader/mix_{b}",dst+".mix")
    take(f"reader/up_{b}/kernel",dst+".up"); take(f"reader/down_{b}/kernel",dst+".down")
  take("reader/final_norm/scale","reader.final_norm"); take("reader/out/kernel","reader.out"); take("reader/out/bias","reader.bias")

  for site,l in ((0,3),(1,7)):
    dst=f"stack.layers.{l}.engram"
    take(f"engrams_{site}/embedding",dst+".embedding"); take(f"__engram_{site}",dst+".projection"); take(f"engrams_{site}/taps",dst+".taps")
  pre="stack/layers/block/"
  direct = (("ZCRMSNorm_0/scale","attn_norm"),("self_attn/out_proj/kernel","out_proj"),
            ("self_attn/q_taps","q_taps"),("self_attn/k_taps","k_taps"),("self_attn/v_taps","v_taps"),
            ("self_attn/q_norm/scale","q_norm"),("self_attn/k_norm/scale","k_norm"),
            ("post_attn_norm/scale","post_attn_norm"),("attn_gate","attn_gate"),("cross_norm/scale","cross_norm"),
            ("cross_attn/out_proj/kernel","cross_out_proj"),("cross_attn/q_norm/scale","cross_q_norm"),
            ("cross_attn/k_norm/scale","cross_k_norm"),("post_cross_norm/scale","post_cross_norm"),
            ("cross_gate","cross_gate"),("pre_hada_norm/scale","pre_hada_norm"))
  hnames = ("d1","d2","b2","d3","d4","w1a","w1b","w2a","w2b","w3a","w3b","cond_v","cond_u")
  for l in range(8):
    dst=f"stack.layers.{l}"
    take(f"__self_{l}",dst+".self_projection"); take(f"__cross_kv_{l}",dst+".cross_kv")
    take(f"__cross_qg_{l}",dst+".cross_qg"); take(f"__mhc_{l}",dst+".mhc.projection")
    for name,attr in direct: take_indexed(pre+name,l,f"{dst}.{attr}")
    for name in hnames: take_indexed(pre+"hadamard_mlp/"+name,l,f"{dst}.hmlp.{name}")
  for name in ("a_pre","a_post","a_res","b_pre","b_post","b_res"):
    for l in range(8): take(f"stack/mhc_{name}[{l}]",f"stack.layers.{l}.mhc.{name}")
  take("stack/final_norm/scale","stack.final_norm")

  assert used == set(flat), f"unmapped archive tensors: {sorted(set(flat)-used)}"
  model_state = get_state_dict(model)
  for key in model_state:
    if key.startswith("reader_jit.fxn."):
      source = "reader."+key.removeprefix("reader_jit.fxn.")
      assert source in out
      out[key] = out[source]
  assert not set(out)-set(model_state), f"unexpected module paths: {sorted(set(out)-set(model_state))}"
  missing = set(model_state)-set(out)
  constants = {k for k in model_state if k.endswith('.W') or k.endswith('.perm1') or k.endswith('.perm2')}
  assert missing <= constants, f"unmapped module tensors: {sorted(missing-constants)}"
  for key in missing: out[key] = model_state[key]
  assert all(isinstance(v,Tensor) for v in out.values()), {k:type(v).__name__ for k,v in out.items() if not isinstance(v,Tensor)}
  return out
