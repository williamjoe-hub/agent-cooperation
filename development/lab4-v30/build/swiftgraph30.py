"""Record a full training rollout. Unchanged kernels, data uploaded afresh on every call.
This is a learning-side optimization. No driver code is imported by the tournament agent.
"""
import ctypes as c
import numpy as np
import cuda30 as gpu
from cuda30 import lib,P,I,F,U,S,B,check,Storage
from functools import lru_cache

class Recorder:
    def __init__(self,net):
        self.net=net
        self.key=None;self.runs=0
        self.stream=P();self.plan=P()
        self.enabled=True;self.last=False
        check(lib.cuStreamCreate(B(self.stream),0))
    def dispatch(self,name):
        mod=self.net.mod
        fn=P()
        check(lib.cuModuleGetFunction(B(fn),mod,name.encode()))
        def call(count,*params,block=192,grid=None,shared=0):
            a=[p.ptr if isinstance(p,Storage)else I(p)if isinstance(p,(int,np.integer))else F(p)if isinstance(p,float)else p for p in params]
            args=(P*len(a))(*(c.addressof(q)for q in a))
            if not grid:grid=((count+block-1)//block,1,1)
            if isinstance(block,int):block=(block,1,1)
            check(lib.cuLaunchKernel(fn,*map(I,grid),*map(I,block),I(shared),self.stream,args,None))
        return call
    def record(self,key,submit):
        owner=self.net;mm=owner.mm
        assert self.key is None
        funcs=('pier_start','pier_peer','pier_input','pier_advance','odyssey_project','learn_activate')
        old={k:getattr(owner,k)for k in funcs}
        for k in funcs:setattr(owner,k,self.dispatch(k))
        gpu.sync()
        assert mm.blas.cublasSetStream_v2(mm.handle,self.stream)==0
        graph=P()
        try:
            # The first training batch used this exact architecture and warmed up cuBLAS.
            check(lib.cuStreamBeginCapture_v2(self.stream,1))
            submit()
            check(lib.cuStreamEndCapture(self.stream,B(graph)))
            check(lib.cuGraphInstantiateWithFlags(B(self.plan),graph,c.c_ulonglong(0)))
            self.key=key
        finally:
            if graph:check(lib.cuGraphDestroy(graph))
            for k,v in old.items():setattr(owner,k,v)
            assert mm.blas.cublasSetStream_v2(mm.handle,P())==0
    def run(self,key,submit):
        if not self.enabled or self.key is not None and key!=self.key:return submit()
        if self.key is None:
            if not self.last:
                self.last=True;return submit()
            self.record(key,submit)
        check(lib.cuGraphLaunch(self.plan,self.stream))
        check(lib.cuStreamSynchronize(self.stream))
        self.runs+=1
    def close(self):
        if self.plan:check(lib.cuGraphExecDestroy(self.plan));self.plan=P()
        if self.stream:check(lib.cuStreamDestroy_v2(self.stream));self.stream=P()

