"""Single-call CPU runner for Mirage's captured decoder step.

TinyJit normally dispatches hundreds of small CPU kernels from Python. This
exports the captured linear as one C function, binds persistent weights and
KV caches by pointer, and keeps only the token, engram IDs and position live.
"""
from __future__ import annotations
import ctypes, hashlib, math, os, platform, subprocess, tempfile
from pathlib import Path

from tinygrad import Tensor, UOp, Device, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import get_call_arg_uops
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import diskcache_get, diskcache_put
from extra.export_model import iter_kernel_calls, export_model_clang


def compile_step(linear:UOp, output:Tensor, persistent:list[Tensor]):
  """Compile a captured LINEAR without giving aliased views independent storage."""
  output_name = {id(output.uop.base.realized): "output0"}
  force_ids = {id(t.uop.buf_uop.buffer.base) for t in persistent}
  functions, bufs, external, statements, source_names = {}, {}, {}, [], {}
  n = 0

  def name_of(bu:UOp, is_out:bool) -> str:
    nonlocal n
    if bu.op is Ops.PARAM:
      key, name, size = ("in",bu.arg.slot), f"input{bu.arg.slot}", math.prod(bu.shape)*bu.dtype.itemsize
    else:
      b = bu.buffer
      key, size = (id(b.base),b.offset,b.nbytes,bu.dtype), b.nbytes
      if key in bufs: return bufs[key][0]
      if (name:=output_name.get(id(b))) is None:
        name,n = f"buf_{n}",n+1
        # A persistent cache can first appear as an output. It must still share
        # the decoder's storage, rather than becoming a zeroed static C array.
        if not is_out or id(b.base) in force_ids: external[name] = b
    bufs[key] = (name,size,bu.dtype,key)
    return name

  for call in iter_kernel_calls(linear):
    prg = to_program(call.body, Device[get_call_arg_uops(call)[0].device].renderer)
    base,src = prg.src[0].arg.function_name,prg.src[2].arg
    key = (base,src)
    if key not in source_names:
      name = f"{base}_{len(source_names)}"
      source_names[key] = name
      functions[name] = src.replace(f"void {base}(",f"void {name}(")
    name = source_names[key]
    scalars = {p:UOp.variable(v.expr,v.vmin,v.vmax,p.dtype) if (v:=call.scalar_arg(p)).is_variable else v
               for p in prg.arg.params if p.addrspace is AddrSpace.ALU}
    cargs = [(s if (s:=scalars[p]).is_variable else str(s.arg)) if p.addrspace is AddrSpace.ALU else
             name_of(call.src[1+p.arg.slot],p.arg.slot == 0) for p in prg.kernel_params]
    dims = [[x.substitute(scalars,walk=True).ssimplify() if isinstance(x,UOp) else x for x in sz]
            for sz in (prg.arg.global_size,prg.arg.local_size)]
    statements.append((name,cargs,*dims))
  return functions,statements,{name:(size,dtype,key) for name,size,dtype,key in bufs.values()},external


def persistent_state(decoder) -> list[Tensor]:
  state = [decoder.mvalid,*decoder.ck,*decoder.cv,*decoder.K,*decoder.V,*decoder.engram_v.values(),decoder.logit_bias]
  return state + [v for r in decoder.raw for v in r.values()]


class NativeStep:
  def __init__(self, decoder):
    captured = decoder.step_jit.captured
    assert captured is not None and Device.DEFAULT == "CPU"
    state = persistent_state(decoder)
    functions,statements,bufs,external = compile_step(captured._linked,captured.ret,state)

    statements = [(name,[a.render() if isinstance(a,UOp) else a for a in args],*rest) for name,args,*rest in statements]
    weight_names = {data[2]:name for name,data in bufs.items() if name in external}
    bufs["start_pos"] = (0,dtypes.int,id(decoder.pos))
    source,_ = export_model_clang(functions,statements,bufs,external,[],["output0"],weight_names=weight_names,
                                  symbolic_vars={decoder.pos:"start_pos"},wasm=True)
    source = source.replace("#include <tgmath.h>","")
    # Binary caching avoids repeating the whole-program C compile on later runs.
    key = hashlib.sha256((source+platform.machine()+platform.processor()+os.getenv("CC","clang")+"-O3").encode()).hexdigest()
    if (lib_bytes:=diskcache_get("mirage_native_step",key)) is None:
      with tempfile.TemporaryDirectory(prefix="mirage-compile-") as td:
        c,so = Path(td)/"step.c",Path(td)/"step.so"
        c.write_text(source)
        subprocess.check_call([os.getenv("CC","clang"),"-shared","-fPIC","-O3","-march=native","-ffreestanding",
                               "-fno-math-errno","-nostdlib",str(c),"-o",str(so)])
        lib_bytes = so.read_bytes()
      diskcache_put("mirage_native_step",key,lib_bytes)
    self._state,self._lib_bytes,self._parent = state,lib_bytes,None
    self._external = [(name,external[name]) for name in bufs if name in external]  # retain buffer owners
    self._load()

  def _load(self):
    # Each instance needs private static intermediates and input variables.
    self._tmp = tempfile.TemporaryDirectory(prefix="mirage-native-")
    so = Path(self._tmp.name)/"step.so"
    so.write_bytes(self._lib_bytes)
    self.lib = ctypes.CDLL(str(so))
    self.lib.set_buf.argtypes = [ctypes.c_size_t,ctypes.c_void_p]
    for i,(name,b) in enumerate(self._external): self.lib.set_buf(i,b.get_buf("CPU"))
    self.lib.net.argtypes = [ctypes.POINTER(ctypes.c_int32),ctypes.c_int]
    self.lib.net.restype = None
    self._tok = (ctypes.c_int32*1).in_dll(self.lib,"input0")
    self._ids = (ctypes.c_int32*8).in_dll(self.lib,"input1")
    self._out = ctypes.c_int32()

  def clone(self,decoder) -> NativeStep:
    """Reuse the compiled graph with a new decoder's persistent cache storage."""
    other = object.__new__(NativeStep)
    other._lib_bytes,other._parent = self._lib_bytes,self
    other._state = persistent_state(decoder)
    old = {id(t.uop.buf_uop.buffer.base):i for i,t in enumerate(self._state)}
    other._external = [(name,other._state[old[id(b.base)]].uop.buf_uop.buffer if id(b.base) in old else b)
                       for name,b in self._external]
    other._load()
    return other

  def step(self,tok:int,pos:int,ids:list[list[int]]) -> int:
    self._tok[0] = tok
    for i,v in enumerate(v for site in ids for v in site): self._ids[i] = v
    self.lib.net(ctypes.byref(self._out),pos)
    return self._out.value
