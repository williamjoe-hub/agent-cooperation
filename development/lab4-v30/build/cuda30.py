"""Small direct interface to the local NVIDIA SDK. Training only. Float32 by default."""
import ctypes as ct,os
from pathlib import Path
import numpy as np
path=Path(os.environ['CUDA_PATH'])/'bin'/'x64'
if not path.exists():path=path.parent
context=os.add_dll_directory(str(path))
lib=ct.WinDLL('nvcuda.dll')
P=ct.c_void_p;I=ct.c_int;F=ct.c_float;U=ct.c_uint;S=ct.c_size_t;B=ct.byref
def check(code):
    if code:
        msg=ct.c_char_p()
        lib.cuGetErrorString(code,B(msg))
        raise RuntimeError(code,msg.value)
def memory():
    x=S();y=S();check(lib.cuMemGetInfo_v2(B(x),B(y)))
    return (x.value>>20,y.value>>20)
def init():
    check(lib.cuInit(0))
    ctx=P();check(lib.cuDevicePrimaryCtxRetain(B(ctx),0));check(lib.cuCtxSetCurrent(ctx))
    return ctx
def sync():check(lib.cuCtxSynchronize())
def jit(src,opts=()):
    nv=ct.WinDLL(str(next(path.glob('nvrtc64_*.dll'))))
    prog=P()
    assert nv.nvrtcCreateProgram(B(prog),src.encode('utf8'),b'cook.cu',0,None,None)==0
    parameters=[b'--std=c++17',b'--gpu-architecture=sm_120',b'--use_fast_math',*opts]
    args=(ct.c_char_p*len(parameters))(*parameters)
    status=nv.nvrtcCompileProgram(prog,len(parameters),args)
    length=S();nv.nvrtcGetProgramLogSize(prog,B(length))
    if length.value>1:
        log=ct.create_string_buffer(length.value)
        nv.nvrtcGetProgramLog(prog,log);print(log.value.decode('utf8',errors='ignore')[:1200])
    if status:raise ValueError(status)
    assert nv.nvrtcGetCUBINSize(prog,B(length))==0
    data=ct.create_string_buffer(length.value)
    assert nv.nvrtcGetCUBIN(prog,data)==0
    nv.nvrtcDestroyProgram(B(prog))
    module=P()
    check(lib.cuModuleLoadData(B(module),data))
    return module
def close(mod):check(lib.cuModuleUnload(mod))
def bind(mod,name):
    kernel=P()
    check(lib.cuModuleGetFunction(B(kernel),mod,name.encode()))
    def call(n,*params,block=192,grid=None,shared=0):
        params=[p.ptr if isinstance(p,Storage)else I(p)if isinstance(p,(int,np.integer)) else F(p)if isinstance(p,float)else p for p in params]
        args=(P*len(params))(*(ct.addressof(a)for a in params))
        if not grid:grid=((n+block-1)//block,1,1)
        if isinstance(block,int):block=(block,1,1)
        check(lib.cuLaunchKernel(kernel,*map(I,grid),*map(I,block),I(shared),None,args,None))
    return call
class Storage:
    def __init__(self,size,source=None):
        self.size=size
        self.ptr=P()
        check(lib.cuMemAlloc_v2(B(self.ptr),S(size)))
        if source is not None:self.set(source)
    def set(self,arr):
        assert arr.flags.c_contiguous and self.size>=arr.nbytes
        check(lib.cuMemcpyHtoD_v2(self.ptr,P(arr.ctypes.data),S(arr.nbytes)))
    def get(self,dest):
        assert dest.flags.c_contiguous and self.size>=dest.nbytes
        check(lib.cuMemcpyDtoH_v2(P(dest.ctypes.data),self.ptr,S(dest.nbytes)))
        return dest
    def offset(self,n):
        assert 0<=n<self.size
        return P(self.ptr.value+n)
    def zero(self,n=None):check(lib.cuMemsetD8_v2(self.ptr,0,S(n or self.size)))
    def close(self):
        if self.ptr:
            check(lib.cuMemFree_v2(self.ptr));self.ptr=None
def upload(x):
    arr=np.ascontiguousarray(x)
    return Storage(arr.nbytes,arr)
class Matrix:
    def __init__(self):
        self.blas=ct.WinDLL(str(next(path.glob('cublas64_*.dll'))))
        self.handle=P();assert self.blas.cublasCreate_v2(B(self.handle))==0
        self.one=F(1);self.zero=F(0)
    def product(self,a,b,c,m,n,k,fast=False):
        # c[m,n]=a[m,k]@b[k,n] in row-major format.
        pa=a.ptr if isinstance(a,Storage)else a
        pb=b.ptr if isinstance(b,Storage)else b
        pc=c.ptr if isinstance(c,Storage)else c
        if fast:
            rc=self.blas.cublasGemmEx(self.handle,0,0,n,m,k,B(self.one),pb,0,n,pa,0,k,B(self.zero),pc,0,n,77,-1)
        else:
            rc=self.blas.cublasSgemm_v2(self.handle,0,0,n,m,k,B(self.one),pb,n,pa,k,B(self.zero),pc,n)
        if rc:raise RuntimeError('mm',rc)
    def close(self):assert self.blas.cublasDestroy_v2(self.handle)==0
if __name__=='__main__':
    ctx=init()
    print('GPU free/total',memory())
    mod=jit('extern "C" __global__ void eval30(float *x,int n){int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<n)x[j]=tanhf(x[j]);}')
    mm=Matrix();f=bind(mod,'eval30')
    rng=np.random.default_rng(101)
    a=rng.normal(size=(4096,96)).astype('f');b=rng.normal(size=(96,96)).astype('f')*.02
    dev=[upload(a),upload(b),Storage(a.nbytes)]
    for fast in [False,True]:
        mm.product(*dev,4096,96,96,fast)
        f(a.size,dev[-1],a.size);sync()
        data=dev[-1].get(np.empty_like(a))
        print('matrix',fast,np.max(np.abs(data-np.tanh(a@b))))
    mm.close();close(mod)
    for obj in dev:obj.close()
    print('GPU free/total',memory())
