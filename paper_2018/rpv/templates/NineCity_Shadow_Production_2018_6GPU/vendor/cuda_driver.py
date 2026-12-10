"""Small CUDA Driver/NVRTC binding: uses existing libraries, not PyTorch tensors.

Native CUBIN is preferred, avoiding newer-PTX/older-driver JIT incompatibility.
No package installation, nvcc, or driver changes are performed by this module.
"""
from __future__ import annotations
import ctypes as C
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import site
import shutil
import subprocess
import sys
import time
import numpy as np

P=C.c_void_p;U=C.c_uint;I=C.c_int;Z=C.c_size_t;D=C.c_uint64

class CudaError(RuntimeError):pass

def bind(lib,names,args,result=I):
    for name in names.split('|'):
        if hasattr(lib,name):
            f=getattr(lib,name);f.argtypes=args;f.restype=result;return f
    raise CudaError('Missing CUDA symbol '+names)

class Driver:
    def __init__(self):
        try:self.lib=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
        except OSError as e:raise CudaError('NVIDIA CUDA driver library unavailable: '+str(e)) from e
        signatures={
          'Init':('cuInit',[U]),'Version':('cuDriverGetVersion',[C.POINTER(I)]),
          'Count':('cuDeviceGetCount',[C.POINTER(I)]),'GetDevice':('cuDeviceGet',[C.POINTER(I),I]),
          'Name':('cuDeviceGetName',[P,I,I]),'Attribute':('cuDeviceGetAttribute',[C.POINTER(I),I,I]),
          'Retain':('cuDevicePrimaryCtxRetain',[C.POINTER(P),I]),'Release':('cuDevicePrimaryCtxRelease_v2|cuDevicePrimaryCtxRelease',[I]),
          'SetCurrent':('cuCtxSetCurrent',[P]),'Synchronize':('cuCtxSynchronize',[]),
          'MemoryInfo':('cuMemGetInfo_v2|cuMemGetInfo',[C.POINTER(Z),C.POINTER(Z)]),
          'Alloc':('cuMemAlloc_v2|cuMemAlloc',[C.POINTER(D),Z]),'Free':('cuMemFree_v2|cuMemFree',[D]),
          'HostAlloc':('cuMemHostAlloc',[C.POINTER(P),Z,U]),'HostFree':('cuMemFreeHost',[P]),
          'HtoD':('cuMemcpyHtoDAsync_v2|cuMemcpyHtoDAsync',[D,P,Z,P]),
          'DtoH':('cuMemcpyDtoHAsync_v2|cuMemcpyDtoHAsync',[P,D,Z,P]),
          'Zero':('cuMemsetD32Async',[D,U,Z,P]),
          'StreamCreate':('cuStreamCreate',[C.POINTER(P),U]),'StreamFree':('cuStreamDestroy_v2|cuStreamDestroy',[P]),
          'StreamWait':('cuStreamWaitEvent',[P,P,U]),
          'EventCreate':('cuEventCreate',[C.POINTER(P),U]),'EventFree':('cuEventDestroy_v2|cuEventDestroy',[P]),
          'EventRecord':('cuEventRecord',[P,P]),'EventWait':('cuEventSynchronize',[P]),
          'EventElapsed':('cuEventElapsedTime',[C.POINTER(C.c_float),P,P]),
          'ModuleLoad':('cuModuleLoadData',[C.POINTER(P),P]),'ModuleFree':('cuModuleUnload',[P]),
          'GetFunction':('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p]),
          'Launch':('cuLaunchKernel',[P,U,U,U,U,U,U,U,P,C.POINTER(P),P])}
        for name,(symbol,args) in signatures.items():setattr(self,name,bind(self.lib,symbol,args))
        self.error_name=bind(self.lib,'cuGetErrorName',[I,C.POINTER(C.c_char_p)])
        self.check(self.Init(0));v=I();self.check(self.Version(C.byref(v)));self.version=v.value
    def check(self,code):
        if code:
            text=C.c_char_p();self.error_name(code,C.byref(text))
            raise CudaError(f'CUDA driver error {code}: {text.value.decode() if text.value else "unknown"}')
    def devices(self):
        n=I();self.check(self.Count(C.byref(n)));result=[]
        for ordinal in range(n.value):
            device=I();self.check(self.GetDevice(C.byref(device),ordinal));name=C.create_string_buffer(256)
            self.check(self.Name(name,256,device.value));attrs={}
            for key,number in [('major',75),('minor',76),('async_engines',40),('multiprocessors',16)]:
                value=I();self.check(self.Attribute(C.byref(value),number,device.value));attrs[key]=value.value
            result.append(dict(ordinal=ordinal,handle=device.value,name=name.value.decode(),**attrs))
        return result

def nvrtc_candidates(explicit=None):
    if explicit or os.environ.get('TERRAIN_NVRTC_LIB'):
        return [explicit or os.environ['TERRAIN_NVRTC_LIB']]
    candidates=[]
    found=ctypes.util.find_library('nvrtc')
    if found:candidates.append(found)
    bases=[Path(sys.prefix)/'lib',Path(sys.prefix)/'Library/bin']
    for name in ('CUDA_HOME','CUDA_PATH'):
        if os.environ.get(name):bases.extend([Path(os.environ[name])/'lib64',Path(os.environ[name])/'bin'])
    if os.name=='nt':
        for prefix in [Path(sys.prefix),*Path(sys.prefix).parent.glob('*')]:
            if prefix.is_dir():bases.extend([prefix/'Lib/site-packages/torch/lib',prefix/'Library/bin'])
    else:
        bases.extend([Path('/usr/local/cuda/lib64'),Path('/usr/lib/x86_64-linux-gnu')])
        bases.extend(Path('/usr/local').glob('cuda-*/lib64'))
    for location in set([*sys.path,*site.getsitepackages()]):
        if location:bases.extend([Path(location)/'torch/lib',Path(location)/'nvidia/cuda_nvrtc/lib'])
    for base in bases:
        if base.is_dir():
            for pattern in (['nvrtc64*.dll'] if os.name=='nt' else ['libnvrtc*.so*']):
                candidates.extend(str(p) for p in sorted(base.glob(pattern)) if 'builtins' not in p.name)
    return list(dict.fromkeys(candidates))

class Compiler:
    def __init__(self,explicit=None):
        attempts=[];loaded=[];self.dll_directories=[]
        for path in nvrtc_candidates(explicit):
            try:
                if os.name=='nt' and Path(path).is_file() and hasattr(os,'add_dll_directory'):
                    self.dll_directories.append(os.add_dll_directory(str(Path(path).parent)))
                lib=C.CDLL(path)
                version=bind(lib,'nvrtcVersion',[C.POINTER(I),C.POINTER(I)])
                major=I();minor=I();code=version(C.byref(major),C.byref(minor))
                if code:raise CudaError('nvrtcVersion failed')
                loaded.append((major.value,minor.value,path,lib))
            except (OSError,CudaError) as e:attempts.append(f'{path}: {e}')
        if not loaded:raise CudaError('NVRTC library not found. Point --nvrtc-lib at an existing CUDA 11.x libnvrtc library. '+ '; '.join(attempts[-4:]))
        # Prefer existing CUDA 11 libraries for Kepler. Explicit path wins.
        selected=min(loaded,key=lambda t:(0 if t[0]==11 else 1,-t[0],-t[1]))
        self.major,self.minor,self.path,self.lib=selected
        self.builtins=[]
        if os.name=='nt':
            # NVRTC loads builtins internally by basename; explicitly load its sibling.
            for dll in Path(self.path).parent.glob('nvrtc-builtins*.dll'):
                self.builtins.append(C.WinDLL(str(dll)))
        self.create=bind(self.lib,'nvrtcCreateProgram',[C.POINTER(P),C.c_char_p,C.c_char_p,I,P,P])
        self.destroy=bind(self.lib,'nvrtcDestroyProgram',[C.POINTER(P)])
        self.compile_program=bind(self.lib,'nvrtcCompileProgram',[P,I,C.POINTER(C.c_char_p)])
        self.log_size=bind(self.lib,'nvrtcGetProgramLogSize',[P,C.POINTER(Z)])
        self.log_get=bind(self.lib,'nvrtcGetProgramLog',[P,P])
        self.native=hasattr(self.lib,'nvrtcGetCUBINSize')
        suffix='CUBIN' if self.native else 'PTX'
        self.binary_size=bind(self.lib,'nvrtcGet'+suffix+'Size',[P,C.POINTER(Z)])
        self.binary_get=bind(self.lib,'nvrtcGet'+suffix,[P,P])
    def compile(self,source,arch,cache):
        if arch<50 and self.major>=12:raise CudaError('K80 sm_37 needs an existing CUDA 11.x NVRTC, not CUDA 12+. Use --nvrtc-lib.')
        options=[f'--gpu-architecture={"sm" if self.native else "compute"}_{arch}','--std=c++11','--fmad=false','--ftz=false']
        key=hashlib.sha256(source.encode()+json.dumps([self.major,self.minor,options]).encode()).hexdigest()
        path=Path(cache)/(key+('.cubin' if self.native else '.ptx'));path.parent.mkdir(parents=True,exist_ok=True)
        if path.is_file():return path.read_bytes(),{'path':self.path,'version':[self.major,self.minor],'architecture':arch,'native_cubin':self.native,'cache_hit':True,'options':options}
        program=P();code=self.create(C.byref(program),source.encode(),b'shade_resident.cu',0,None,None)
        if code:raise CudaError('nvrtcCreateProgram error '+str(code))
        try:
            opts=(C.c_char_p*len(options))(*(s.encode() for s in options))
            code=self.compile_program(program,len(options),opts)
            size=Z();self.log_size(program,C.byref(size));log=C.create_string_buffer(max(1,size.value));self.log_get(program,log)
            if code:raise CudaError(f'NVRTC compile error {code}: '+log.value.decode(errors='replace'))
            code=self.binary_size(program,C.byref(size))
            if code or not size.value:raise CudaError('NVRTC produced no code')
            binary=C.create_string_buffer(size.value);code=self.binary_get(program,binary)
            if code:raise CudaError('NVRTC binary retrieval failed')
            data=bytes(binary.raw)
            temporary=path.with_name(path.name+f'.tmp-{os.getpid()}');temporary.write_bytes(data);os.replace(temporary,path)
            return data,{'path':self.path,'version':[self.major,self.minor],'architecture':arch,'native_cubin':self.native,'cache_hit':False,'options':options,'log':log.value.decode(errors='replace')}
        finally:self.destroy(C.byref(program))

class Allocation:
    def __init__(self,session,nbytes,pinned=False):
        self.session=session;self.nbytes=max(1,int(nbytes));self.pinned=pinned;self.closed=False
        self.pointer=P() if pinned else D()
        if pinned:session.driver.check(session.driver.HostAlloc(C.byref(self.pointer),self.nbytes,0))
        else:session.driver.check(session.driver.Alloc(C.byref(self.pointer),self.nbytes))
    @property
    def address(self):return self.pointer.value
    def array(self,dtype,shape):
        if not self.pinned:raise TypeError('Only pinned host memory has a numpy view')
        return np.ctypeslib.as_array((C.c_ubyte*self.nbytes).from_address(self.address)).view(dtype).reshape(shape)
    def copy_from(self,data):
        data=np.ascontiguousarray(data)
        if data.nbytes>self.nbytes:raise ValueError('Pinned staging buffer too small')
        C.memmove(self.address,int(data.ctypes.data),data.nbytes)
    def close(self):
        if not self.closed:
            self.session.driver.check((self.session.driver.HostFree if self.pinned else self.session.driver.Free)(self.pointer));self.closed=True

class NvccCompiler:
    """Use an already installed nvcc (including CUDA 10.1) when NVRTC is absent."""
    def __init__(self):
        self.path=shutil.which('nvcc')
        if not self.path:raise CudaError('Neither a usable NVRTC library nor nvcc was found; no software was installed.')
        result=subprocess.run([self.path,'--version'],capture_output=True,text=True,timeout=15)
        if result.returncode:raise CudaError(result.stderr)
        self.version=result.stdout
    def compile(self,source,arch,cache):
        options=['-cubin',f'-arch=sm_{arch}','-std=c++11','--fmad=false','--ftz=false']
        key=hashlib.sha256(source.encode()+json.dumps([self.version,options]).encode()).hexdigest()
        path=Path(cache)/(key+'.cubin');path.parent.mkdir(parents=True,exist_ok=True)
        info=dict(path=self.path,version=self.version,architecture=arch,native_cubin=True,options=options,backend='nvcc',cache_hit=path.is_file())
        if not path.is_file():
            src=path.with_name(key+f'.{os.getpid()}.cu');temporary=path.with_name(key+f'.{os.getpid()}.tmp.cubin')
            try:
                src.write_text(source,encoding='utf-8')
                result=subprocess.run([self.path,*options,str(src),'-o',str(temporary)],capture_output=True,text=True,timeout=180)
                if result.returncode:raise CudaError('nvcc compile failed: '+result.stdout+result.stderr)
                os.replace(temporary,path)
            finally:
                if src.exists():src.unlink()
                if temporary.exists():temporary.unlink()
        return path.read_bytes(),info

class Session:
    def __init__(self,ordinal,cache,nvrtc_lib=None):
        self.driver=Driver();devices=self.driver.devices()
        if not 0<=ordinal<len(devices):raise CudaError(f'GPU {ordinal} unavailable; detected {devices}')
        self.info=devices[ordinal];self.info['driver_cuda_api_version']=self.driver.version
        self.context=P();self.driver.check(self.driver.Retain(C.byref(self.context),self.info['handle']))
        self.driver.check(self.driver.SetCurrent(self.context));self.resources=[];self.events=[];self.streams=[];self.module=P();self.closed=False
        try:
            arch=self.info['major']*10+self.info['minor'];source=Path(__file__).with_name('shade_resident.cu').read_text()
            started=time.perf_counter()
            try:
                self.compiler=Compiler(nvrtc_lib);code,self.compile_info=self.compiler.compile(source,arch,cache)
            except CudaError:
                if nvrtc_lib or os.environ.get('TERRAIN_NVRTC_LIB'):raise
                self.compiler=NvccCompiler();code,self.compile_info=self.compiler.compile(source,arch,cache)
            self.binary=C.create_string_buffer(code)
            load_code=self.driver.ModuleLoad(C.byref(self.module),self.binary)
            if load_code and not isinstance(self.compiler,NvccCompiler) and not (nvrtc_lib or os.environ.get('TERRAIN_NVRTC_LIB')):
                # The server may have NVRTC 11.8 beside an older driver, plus nvcc 10.1.
                # If the first native binary is rejected, try its existing system compiler.
                first_info=self.compile_info
                self.compiler=NvccCompiler();code,self.compile_info=self.compiler.compile(source,arch,cache)
                self.compile_info['fallback_after_nvrtc_module_load_error']=load_code
                self.compile_info['first_compiler']=first_info
                self.binary=C.create_string_buffer(code)
                load_code=self.driver.ModuleLoad(C.byref(self.module),self.binary)
            self.driver.check(load_code)
            self.kernel=P();self.driver.check(self.driver.GetFunction(C.byref(self.kernel),self.module,b'shade_pack'))
            self.initialization_seconds=time.perf_counter()-started
        except BaseException:self.close();raise
    def allocate(self,nbytes,pinned=False):
        allocation=Allocation(self,nbytes,pinned);self.resources.append(allocation);return allocation
    def stream(self):
        value=P();self.driver.check(self.driver.StreamCreate(C.byref(value),1));self.streams.append(value);return value
    def event(self):
        value=P();self.driver.check(self.driver.EventCreate(C.byref(value),0));self.events.append(value);return value
    def record(self,event,stream):self.driver.check(self.driver.EventRecord(event,stream))
    def wait(self,event):self.driver.check(self.driver.EventWait(event))
    def elapsed(self,start,end):
        value=C.c_float();self.driver.check(self.driver.EventElapsed(C.byref(value),start,end));return value.value/1000.
    def memory(self):
        free=Z();total=Z();self.driver.check(self.driver.MemoryInfo(C.byref(free),C.byref(total)));return free.value,total.value
    def launch(self,boxes,grid,stream):
        args=(P*len(boxes))(*(C.cast(C.byref(box),P) for box in boxes))
        self.driver.check(self.driver.Launch(self.kernel,grid[0],grid[1],1,128,1,1,0,stream,args,None))
    def close(self):
        if self.closed:return
        try:
            if self.context.value:self.driver.check(self.driver.SetCurrent(self.context));self.driver.Synchronize()
            for resource in reversed(self.resources):resource.close()
            for event in self.events:self.driver.EventFree(event)
            for stream in self.streams:self.driver.StreamFree(stream)
            if self.module.value:self.driver.ModuleFree(self.module)
        finally:
            if self.context.value:self.driver.Release(self.info['handle'])
            self.closed=True
