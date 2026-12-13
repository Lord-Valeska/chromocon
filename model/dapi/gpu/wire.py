"""Version-independent local pipe protocol: JSON metadata and contiguous array bytes.
No pickle, arbitrary code execution, or NumPy module-path dependency across environments.
"""
import json,math,struct
import numpy as np

DTYPES={np.dtype(x).str for x in (np.float64,np.int64,np.int32,np.uint64,np.uint32,np.bool_)}
MAX_HEADER=1<<20
MAX_BYTES=8<<30

def send(f,message):
    arrays=[]
    def enc(x):
        if isinstance(x,np.ndarray):
            a=np.ascontiguousarray(x)
            if a.dtype.str not in DTYPES:raise ValueError('WIRE_DTYPE')
            i=len(arrays);arrays.append(a);return {'__array__':i,'dtype':a.dtype.str,'shape':list(a.shape)}
        if isinstance(x,np.generic):return enc(x.item())
        if isinstance(x,dict):return {k:enc(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [enc(v) for v in x]
        return x
    h=json.dumps(enc(message),allow_nan=False,separators=(',',':')).encode()
    if len(h)>MAX_HEADER or sum(a.nbytes for a in arrays)>MAX_BYTES:raise ValueError('WIRE_LIMIT')
    f.write(struct.pack('!Q',len(h)));f.write(h)
    for a in arrays:
        if a.nbytes:f.write(memoryview(a).cast('B'))
    f.flush()

def receive(f):
    prefix=f.read(8)
    if not prefix:raise EOFError('WIRE_EOF')
    if len(prefix)!=8:raise EOFError('WIRE_HEADER')
    n=struct.unpack('!Q',prefix)[0]
    if not 0<n<=MAX_HEADER:raise ValueError('WIRE_HEADER_LIMIT')
    h=f.read(n)
    if len(h)!=n:raise EOFError('WIRE_HEADER')
    total=0;count=0
    def dec(x):
        nonlocal total,count
        if isinstance(x,dict) and '__array__' in x:
            if set(x)!= {'__array__','dtype','shape'} or x['__array__']!=count or x['dtype'] not in DTYPES:raise ValueError('WIRE_ARRAY_META')
            count+=1;shape=x['shape']
            if len(shape)>4 or any(type(k) is not int or k<0 for k in shape):raise ValueError('WIRE_SHAPE')
            dtype=np.dtype(x['dtype']);size=math.prod(shape)*dtype.itemsize;total+=size
            if total>MAX_BYTES:raise ValueError('WIRE_LIMIT')
            a=np.empty(shape,dtype=dtype)
            if size:
                dst=memoryview(a).cast('B');got=0
                while got<size:
                    k=f.readinto(dst[got:])
                    if not k:raise EOFError('WIRE_ARRAY')
                    got+=k
            return a
        if isinstance(x,dict):return {k:dec(v) for k,v in x.items()}
        if isinstance(x,list):return [dec(v) for v in x]
        return x
    return dec(json.loads(h))
