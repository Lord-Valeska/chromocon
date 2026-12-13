"""D4E2 persistent DAPI client. Parent stays CUDA-free; one child per cell."""
import hashlib,os,subprocess,time,sys
from .wire import send,receive
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
GPU='/data/envs/chromocon_gpu/bin/python'

def need(x,m):
    if not x:raise RuntimeError(m)

def token(c):
    return hashlib.sha256(c.tobytes(order='C')).hexdigest()

class Client:
    def __init__(self,log,command=None):
        e=os.environ.copy();e.pop('PYTHONPATH',None);e.pop('PYTHONHOME',None)
        self.log=open(log,'xb');self.p=None
        try:self.p=subprocess.Popen(command or [GPU,'-B',str(HERE/'resident_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,env=e)
        except Exception:self.log.close();raise
        self.counts={k:0 for k in ('init','forward','vjp')};self.times={k:0. for k in self.counts};self.max_pool=0
    def request(self,msg):
        t=time.perf_counter();need(self.p.poll() is None,'RESIDENT_WORKER_EXIT');send(self.p.stdin,msg);r=receive(self.p.stdout);need(r.get('ok',False),'RESIDENT_WORKER '+str(r.get('error','')))
        op=msg['op'];self.counts[op]+=1;self.times[op]+=time.perf_counter()-t;self.max_pool=max(self.max_pool,r.get('pool_bytes',0));return r
    def close(self):
        if self.p is None:return
        try:
            if self.p.poll() is None:
                send(self.p.stdin,{'op':'close'});self.p.stdin.close();self.p.wait(timeout=15);need(self.p.returncode==0,'WORKER_CLOSE')
        finally:
            if self.p.poll() is None:self.p.kill();self.p.wait()
            self.p.stdout.close();self.p.stdin.close();self.log.close();self.p=None

