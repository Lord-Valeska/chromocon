"""Fixed trilinear matrix, matching D2A raw-valid and stored-corner policy."""
import numpy as np
from scipy.sparse import coo_matrix

def mapping(queries,origin,shape):
    q=np.asarray(queries,np.float64); lo=np.floor(q).astype(np.int64); hi=np.ceil(q).astype(np.int64); f=q-lo
    valid=((q>=0)&(q<=np.array([34,2047,2047]))).all(1); corners=[]
    for k in (0,1):
        for i in (0,1):
            for j in (0,1):
                bits=np.array([k,i,j]); xyz=np.where(bits,hi,lo); w=np.prod(np.where(bits,f,1-f),axis=1); v=xyz-origin
                stored=((xyz>=0)&(xyz<=np.array([34,2047,2047]))&(v>=0)&(v<shape)).all(1); valid &= (w==0)|stored; corners.append((v,w,stored))
    rr=[];cc=[];dd=[]
    for v,w,stored in corners:
        take=valid&stored&(w>0);rr.append(np.flatnonzero(take));cc.append(np.ravel_multi_index(v[take].T,shape));dd.append(w[take])
    mat=coo_matrix((np.concatenate(dd),(np.concatenate(rr),np.concatenate(cc))),shape=(len(q),int(np.prod(shape)))).tocsr()
    return mat,valid
