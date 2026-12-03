"""NumPy inference with channels-last GEMM on the half-resolution grid."""
import time
import numpy as np


def conv_layer(a, w, b, stride=1):
    if w.shape[0] == a.shape[-1]:
        return (a @ w)+b
    p = np.zeros(tuple(n+2 for n in a.shape[:3])+(a.shape[-1],), np.float32)
    p[1:-1,1:-1,1:-1] = a
    win = np.lib.stride_tricks.sliding_window_view(p,(3,3,3),axis=(0,1,2))
    win = win[::stride,::stride,::stride].transpose(0,1,2,4,5,6,3)
    out = np.empty(win.shape[:3]+(len(b),), np.float32)
    for z in range(0,out.shape[0],4):
        cols = win[z:z+4].reshape(-1,w.shape[0])
        np.matmul(cols,w,out=out[z:z+4].reshape(-1,len(b)))
    out += b
    return out


def act(x):
    return np.maximum(x, .1*x)


class Inference:
    layers = ('entry','pre1','pre2','down','low1','low2','low3','up','post1','post2','fin')

    def __init__(self, path, spatial=6):
        with np.load(path, allow_pickle=False) as f:
            self.params = {i: (f[i+'.weight'], f[i+'.bias']) for i in self.layers}
            self.anchor = f['anchor'] if 'anchor' in f else (.55,.32)
        self.spatial = spatial
        entry, b = self.params['entry']
        self.condition = entry[spatial*8:].reshape(-1,8,len(b)).sum(1)
        self.params['entry'] = (entry[:spatial*8], b)

    def __call__(self, f):
        w=self.params
        _,Z,Y,X=f.shape
        C=self.spatial
        packed = np.ascontiguousarray(f[:C].reshape(C,Z//2,2,Y//2,2,X//2,2)
             .transpose(1,3,5,0,2,4,6).reshape(Z//2,Y//2,X//2,C*8))
        W0, b0 = w['entry']
        a = act(conv_layer(packed, W0, b0+f[C:,0,0,0] @ self.condition))
        b = a+.75*conv_layer(act(conv_layer(a, *w['pre1'])), *w['pre2'])
        c = act(conv_layer(b, *w['down'], stride=2))
        d = c+.75*conv_layer(act(conv_layer(c, *w['low1'])), *w['low2'])
        e = conv_layer(act(conv_layer(d, *w['low3'])), *w['up'])
        e = e.repeat(2,0).repeat(2,1).repeat(2,2)
        a = e+b
        a = a+.75*conv_layer(act(conv_layer(a,*w['post1'])),*w['post2'])+.25*b
        out = conv_layer(act(a),*w['fin'])
        out = out.reshape(Z//2,Y//2,X//2,2,2,2).transpose(0,3,1,4,2,5).reshape(Z,Y,X)
        return np.maximum(out + self.anchor[0]*f[0] + self.anchor[1]*f[1],0)


def symmetries(f, model, count=8, deadline=np.inf, state=None):
    x = None
    cost = .035
    total = 0
    for it, (bits, xy) in enumerate(((0,0),(7,1),(3,0),(4,1),
                                     (5,0),(2,1),(6,0),(1,1),
                                     (1,0),(6,1),(2,0),(5,1),
                                     (4,0),(3,1),(7,0),(0,1))[:count]):
        t = time.monotonic()
        if t + max(.02, cost*1.45) >= deadline:
            break
        flips = tuple(slice(None,None,-1 if bits&(1<<i) else 1) for i in range(3))
        f1=f[(slice(None),)+flips]
        if xy:
            f1=f1.transpose(0,1,3,2)
        u=model(f1)
        if xy:
            u=u.transpose(0,2,1)
        u=u[flips]
        if x is None:
            x=u.copy()
        else:
            x+=u
        cost = max((.82*cost if it else 0), time.monotonic()-t)
        total += 1
    if state is not None:
        state.append(total)
    return f[0] if x is None else x/total
