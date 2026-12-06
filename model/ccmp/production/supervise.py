"""Linux hard block limits. The parent never accepts a partial worker result.
Forked workers inherit read-only numerical input, and return only on completion.
"""
import multiprocessing as mp, time, tempfile, pickle, os, traceback
from pathlib import Path

def rss(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmHWM:'):return int(line.split()[1])/(1024**2)
    except FileNotFoundError:pass
    return 0.

def _worker(fn,args,path):
    try:out=fn(*args)
    except BaseException:out={'status':'BLOCKED_EXCEPTION','error':traceback.format_exc()}
    # Trusted intra-process transport, never load external pickle assets.
    out['_worker_peak_gib']=rss(os.getpid())
    with open(path,'wb') as f:pickle.dump(out,f,protocol=5)

def supervised(fn,args,deadline,rss_limit=2.):
    ctx=mp.get_context('fork')
    with tempfile.TemporaryDirectory(prefix='ccmp-worker-') as d:
        pth=Path(d)/'result';p=ctx.Process(target=_worker,args=(fn,args,pth));p.start();reason=None;peak=0.
        while p.is_alive():
            peak=max(peak,rss(p.pid))
            if time.perf_counter()>=deadline:reason='BLOCKED_TIMEOUT';break
            if peak>rss_limit:reason='BLOCKED_MEMORY';break
            p.join(.05)
        if reason:
            p.terminate();p.join(1)
            if p.is_alive():p.kill();p.join()
            return {'status':reason,'peak_gib':peak}
        p.join()
        if p.exitcode!=0 or not pth.exists():return {'status':'BLOCKED_WORKER_EXIT','exitcode':p.exitcode,'peak_gib':peak}
        with pth.open('rb') as f:out=pickle.load(f)
        out['peak_gib']=max(peak,out.get('_worker_peak_gib',0.))
        if out['peak_gib']>rss_limit:return {'status':'BLOCKED_MEMORY','peak_gib':out['peak_gib']}
        if time.perf_counter()>=deadline:return {'status':'BLOCKED_TIMEOUT','peak_gib':out['peak_gib']}
        return out
