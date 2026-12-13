"""Private parent/child array IPC; GPU state is isolated from CPU supervisor forks."""
import os,sys,time,traceback
from wire import send,receive
import numpy as np
import cupy as cp
from gpu_dapi import GPUImaging

def need(x,m):
    if not x:raise RuntimeError(m)

def main():
    need(os.environ.get('CHROMOCON_PHYSICAL_GPU') in ('4','5','6') and os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'),'DEVICE_POLICY')
    need(cp.cuda.runtime.getDeviceCount()==1 and cp.cuda.Device(0).compute_capability=='90','H100_REQUIRED')
    src=sys.stdin.buffer;dst=sys.stdout.buffer;models={};states={}
    while True:
        try:msg=receive(src)
        except EOFError:return
        try:
            op=msg['op'];o=msg.get('order');t=time.perf_counter()
            if op=='init':
                need(o in (4,8) and o not in models,'INIT_ORDER');models[o]=GPUImaging(msg['payload']);res={}
            elif op=='forward':
                g=models[o];c=np.asarray(msg['coeff']);need(c.shape==(g.m,3) and c.dtype==np.float64 and np.isfinite(c).all(),'COEFF');dev=cp.asarray(c);r,i=g.forward(dev);states[o]=(msg['token'],dev);res={'raw':cp.asnumpy(r).reshape(g.shape),'image':cp.asnumpy(i)}
            elif op=='vjp':
                g=models[o];token,c=states[o];need(token==msg['token'],'STALE_COEFFICIENT_TOKEN');v=np.asarray(msg['probe']);need(v.shape==(g.nv,) and v.dtype==np.float64 and np.isfinite(v).all(),'PROBE');res={'grad':cp.asnumpy(g.vjp(c,cp.asarray(v)))}
            elif op=='close':
                send(dst,{'ok':True});return
            else:raise RuntimeError('UNKNOWN_OP')
            cp.cuda.Stream.null.synchronize();res.update(ok=True,seconds=time.perf_counter()-t,pool_bytes=cp.get_default_memory_pool().total_bytes());send(dst,res)
        except Exception:
            send(dst,{'ok':False,'error':traceback.format_exc()});raise
if __name__=='__main__':main()
