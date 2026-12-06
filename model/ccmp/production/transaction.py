"""Production commit gate for the actual SLP result. Persistent commit is in persist.save_version."""

ACTIVE_STAGES=('1','2a','2b','3a')

def verify_result(stage,result,parent_version,live_version):
    import numpy as np
    if stage not in ACTIVE_STAGES:return False
    if parent_version!=live_version or result.get('parent_version')!=parent_version:return False
    if result.get('status')!='ACCEPTABLE':return False
    rows=[r for r in result.get('trace',[]) if r.get('event')=='nonlinear']
    if not rows:return False
    last=rows[-1];g=last.get('gates',{});needed={'fit','box','history'}
    protect={'1':(), '2a':('N',), '2b':('N','P'), '3a':('N','P','L')}
    needed.update('cap_'+m for m in protect[stage])
    if stage!='1':needed.add('feature_semantics')
    if stage=='3a':needed.add('arcs')
    if not all(g.get(k)==True for k in needed) or not last.get('descent'):return False
    if not np.isfinite(result['curve']).all():return False
    lps=[r for r in result['trace'] if r.get('event') in ('main_lp','correction_lp')]
    if not lps:return False
    r=lps[-1].get('recovery',{});bounds={'primal':1e-6,'stationarity':1e-5,'dual':1e-6,'complementarity':1e-6,'physical_primal':1e-6}
    return all(k in r and np.isfinite(r[k]) and 0<=r[k]<=v for k,v in bounds.items())
