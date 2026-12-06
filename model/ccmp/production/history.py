"""All-history checks wrapping the tested single-history certificate."""
import time
import numpy as np
from .spline import design, gauss_sites, span_table
from .certificate import certify


def explicit_sites(knots,fit,edges,exchange=()):
    return np.unique(np.concatenate([np.unique(knots),np.asarray(fit,float),np.asarray(exchange,float),*[gauss_sites(edges,n)[0] for n in (4,8,16)]]))


def envelope(field,knots,history,sites):
    if len(history)==0:raise ValueError('history empty')
    B=design(knots,np.asarray(sites,float)); out=None
    for p in history:
        v=np.maximum(field.value(B@p),0.)
        out=v if out is None else np.minimum(out,v)
    return out


def _cover(row,knots):
    if row.get('status')!='PASS' or not row.get('leaves'):return False
    z=row['leaves'];a=np.asarray(z['left']);b=np.asarray(z['right']);i=np.argsort(a);a,b=a[i],b[i]
    return bool(len(a) and np.isfinite([*a,*b]).all() and np.all(b>a) and abs(a[0]-knots[3])<=1e-5 and abs(b[-1]-knots[-4])<=1e-5 and np.max(abs(a[1:]-b[:-1]),initial=0)<=1e-5)


def validate_history(field,knots,trial,history,fit,edges,exchange,deadline):
    if not len(history):raise ValueError('history empty')
    spans=span_table(knots);rows=[];witnesses=[]
    sites=explicit_sites(knots,fit,edges,exchange)
    dense=np.linspace(knots[3],knots[-4],200001)
    def gap(s):
        v=field.value(design(knots,s)@trial)-envelope(field,knots,history,s)
        j=int(np.argmax(v));return float(v[j]),float(s[j])
    if time.perf_counter()>=deadline:return {'status':'UNRESOLVED','reason':'deadline'}
    g,where=gap(sites);gd,wd=gap(dense)
    if g>1e-6:witnesses.append(where)
    if gd>1e-6:witnesses.append(wd)
    for p in history:
        row=certify(spans,trial,[p],field,deadline);rows.append(row)
        for w in row.get('witnesses',[]):
            witnesses.append(w)
    ok=all(_cover(r,knots) and r.get('max_upper') is not None and r['max_upper']<=1e-3 and all(r[f]['width']<=1e-4 for f in ('f_out','f_deep')) for r in rows)
    return {'status':'PASS' if ok and g<=1e-6 and gd<=1e-6 else 'UNRESOLVED_OR_VIOLATION','explicit_gap':g,'dense_gap':gd,'certificates':rows,'witnesses':witnesses}
