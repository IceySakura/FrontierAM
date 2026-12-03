"""A compact pointwise residual model on local, multiscale features."""
import time

import numpy as np


RADII = [(1,[0,1,2,3,4,6]),(2,[0,1,2,3,4,6]),(4,[0,2,3,4])]
PLANES = [(0,1),(0,2),(1,2)]
ORIENTATIONS = ((0,0),(7,1),(3,0),(4,1),(5,0),(2,1),(6,0),(1,1))


def voxel_fields(f, j, c, diagonal=False):
    # j contains flattened ZYX voxel indices.
    z, y, x = j//1024, (j//32)%32, j%32
    pos = (z,y,x)
    f = f.reshape(7, -1)
    n = len(j)
    parts = [f[:,j].T]
    for radius, channels in RADII:
        a = []
        for d in range(3):
            l = pos[d]
            step = 32**(2-d)
            rear = j + (np.maximum(l-radius,0)-l)*step
            front = j + (np.minimum(l+radius,31)-l)*step
            v = f[np.ix_(channels,front)].T.astype(np.float32)
            u = f[np.ix_(channels,rear)].T.astype(np.float32)
            a.extend([.5*(u+v), .5*(u-v)])
        parts.extend(a)
    if diagonal:
        channels = [0,1,2,3]
        for d,e in PLANES:
            a=(np.maximum(pos[d]-1,0)-pos[d])*32**(2-d)
            b=(np.minimum(pos[d]+1,31)-pos[d])*32**(2-d)
            p=(np.maximum(pos[e]-1,0)-pos[e])*32**(2-e)
            q=(np.minimum(pos[e]+1,31)-pos[e])*32**(2-e)
            i00,i01 = (f[np.ix_(channels,j+a+t)].T.astype(np.float32) for t in (p,q))
            i10,i11 = (f[np.ix_(channels,j+b+t)].T.astype(np.float32) for t in (p,q))
            parts.extend([.25*(i00+i01+i10+i11),.25*(i00-i01-i10+i11)])
    parts.append(np.stack([np.minimum(t,31-t)*.078125 for t in pos],axis=1))
    parts.append(np.broadcast_to(c,(n,len(c))))
    return np.ascontiguousarray(np.concatenate(parts,axis=1),np.float32)


def feature_symmetry(diagonal, bits, xy, ncond):
    """Permutation and signs of local features under orientation changes."""
    order=(0,2,1) if xy else (0,1,2)
    sign=[-1 if bits&(1<<d) else 1 for d in order]
    ii=list(range(7))
    ss=[1]*7
    at=7
    for _,channels in RADII:
        nc=len(channels)
        for d,s in zip(order,sign):
            ii.extend(range(at+2*nc*d,at+2*nc*(d+1)))
            ss.extend([1]*nc+[s]*nc)
        at+=6*nc
    if diagonal:
        for d,e in PLANES:
            t=PLANES.index(tuple(sorted((order[d],order[e]))))
            ii.extend(range(at+t*8,at+(t+1)*8))
            ss.extend([1]*4+[sign[d]*sign[e]]*4)
        at+=24
    ii.extend([at+d for d in order])
    ss.extend([1]*3)
    at+=3
    ii.extend(range(at,at+ncond))
    ss.extend([1]*ncond)
    return ii,np.asarray(ss,dtype=np.float32)


class VoxInference:
    def __init__(self, file):
        with np.load(file, allow_pickle=False) as f:
            self.p = [f[k] for k in ['W0','b0','W1','b1','W2','b2','W3','b3']]
            self.diagonal = bool(f['diagonal']) if 'diagonal' in f else False

    def __call__(self, f):
        return self.predict(f)

    def predict(self, f, count=1, deadline=np.inf):
        w,b,w1,b1,w2,b2,w3,b3 = self.p
        weights = []
        for bits,xy in ORIENTATIONS[:count]:
            i,s = feature_symmetry(self.diagonal,bits,xy,f.shape[0]-7)
            v = np.empty_like(w)
            v[i] = w * s[:,None]
            weights.append(v)
        ret = np.empty(32768,np.float32)
        for start in range(0,len(ret),4096):
            if time.monotonic() > deadline:
                return None
            j = np.arange(start,start+4096)
            a = voxel_fields(f[:7],j,f[7:,0,0,0],self.diagonal)
            out = ret[start:start+len(j)]
            out.fill(0)
            for ww in weights:
                h = a@ww+b
                h = np.maximum(h,.1*h)
                k = h@w1+b1
                k = np.maximum(k,.1*k)
                k = h+.65*(k@w2+b2)
                k = np.maximum(k,.1*k)
                out += np.maximum(a[:,0]+(k@w3+b3)[:,0],0)
            out *= 1/len(weights)
        return ret.reshape(32,32,32)
