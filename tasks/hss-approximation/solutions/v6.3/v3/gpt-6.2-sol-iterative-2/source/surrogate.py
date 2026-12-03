"""Local and smooth matrix surrogates from recorded test products."""

from functools import lru_cache
import numpy as np


def ridge_rhs(z,y,eps):
    u,s,vt = np.linalg.svd(z,full_matrices=False)
    w = s/(s*s+eps*max(1.e-30,np.mean(s*s)))
    return ((y@vt.T)*w)@u.T


@lru_cache(maxsize=256)
def dct(length,k):
    i = (np.arange(length)+.5)[:,None]
    j = np.arange(min(length,k))
    z = np.sqrt(2./length)*np.cos(np.pi/length*i*j)
    z[:,0] *= np.sqrt(.5)
    return z


def window(start, count, n, near, periodic, growth):
    if periodic:
        raw = start + np.arange(n)-((n-count)//2)
        ids = raw % n
        offset = (n-count)//2
    else:
        ids = np.arange(n)
        offset = start
    l,r = max(0,offset-near),min(n,offset+count+near)
    exact = ids[l:r]
    bounds = []
    w = max(near+1,count)
    for left in (True,False):
        j = l if left else r
        side = 0 if left else n
        h = w
        while j!=side:
            end = max(j-h,0) if left else min(j+h,n)
            bounds.append(ids[min(j,end):max(j,end)])
            j = end
            h = max(h+1, int(h*growth))
    return exact,bounds


def pieces(x,y,k,periodic,flavor=0):
    n,s = x.shape
    a = np.empty((n,n))
    count = max(2,k if s<80 else 2*k)
    frac = (.68,.81,.77)[flavor]
    max_dim = max(count+2,int(s*frac))
    near = min(4*k,max(1,(s-count)//(7 if flavor<2 else 4)))
    for beg in range(0,n,count):
        end = min(beg+count,n)
        exact,bounds = window(beg,end-beg,n,near,periodic, (1.9,2.35,1.65)[flavor])
        remain = max_dim-len(exact)
        sizes = np.array([len(ir) for ir in bounds])
        if remain < len(bounds) and near>1:
            exact,bounds = window(beg,end-beg,n,1,periodic,2.5)
            remain = max_dim-len(exact)
            sizes = np.array([len(ir) for ir in bounds])
        widths = np.minimum(sizes,1+((remain-len(bounds))//max(1,len(bounds))))
        widths = np.maximum(widths,0)
        for _ in range(max(0,remain-int(np.sum(widths)))):
            if len(widths)==0 or np.all(widths>=sizes):
                break
            score = np.where(widths<sizes, np.log1p(sizes)/(1+widths), -1.)
            widths[np.argmax(score)] += 1
        z = [x[exact]]
        for ir,w in zip(bounds,widths):
            if w:
                z.append(dct(len(ir),w).T@x[ir])
        fit = ridge_rhs(np.concatenate(z),y[beg:end],.003 if flavor!=2 else .012)
        a[beg:end,exact] = fit[:,:len(exact)]
        t = len(exact)
        for ir,w in zip(bounds,widths):
            if w:
                a[beg:end,ir] = fit[:,t:t+w]@dct(len(ir),w).T
            else:
                a[beg:end,ir] = 0.
            t += w
    return a


def spectral(x,y,band):
    n,s = x.shape
    f = np.fft.fft(x,axis=0,norm='ortho')
    g = np.fft.fft(y,axis=0,norm='ortho')
    a = np.zeros((n,n),dtype=complex)
    for i in range(n):
        idx = (i+np.arange(-band,band+1))%n
        z = f[idx]
        u,d,vh = np.linalg.svd(z,full_matrices=False)
        reg = .01*np.mean(d*d)
        a[i,idx] = ((g[i] @ vh.conj().T)*(d/(d*d+reg+1e-200))) @ u.conj().T
    return np.fft.fft(np.fft.ifft(a,axis=0,norm='ortho'),axis=1,norm='ortho').real


def near_fourier(x,y,b,periodic):
    n,s = x.shape
    eye_width = min(4*b,max(b,s//3))
    freq = max(1,min(100,(int(.74*s)-eye_width)//2))
    i,j = np.arange(n)[:,None],np.arange(1,freq+1)
    if periodic:
        phi = np.concatenate((np.ones((n,1))/np.sqrt(n),
                              np.sqrt(2/n)*np.cos((2*np.pi/n)*i*j),
                              np.sqrt(2/n)*np.sin((2*np.pi/n)*i*j)),axis=1)
    else:
        phi = dct(n,min(2*freq+1,n)).copy()
    ht = phi.T@x
    a = np.empty((n,n))
    t = max(2,b//2)
    for l in range(0,n,t):
        r = min(l+t,n)
        j = np.arange(l-(eye_width-(r-l))//2,l-(eye_width-(r-l))//2+eye_width)
        j = j%n if periodic else j[(j>=0)&(j<n)]
        xx = np.concatenate((x[j],ht-phi[j].T@x[j]))
        z = ridge_rhs(xx,y[l:r],.003)
        a[l:r] = z[:,len(j):]@phi.T
        a[l:r,j] = z[:,:len(j)]
    return a


def banded(x,y,w,periodic,eps=1.e-3):
    n,s = x.shape
    a = np.zeros((n,n))
    chunk = min(4,max(1,w//6))
    for l in range(0,n,chunk):
        r = min(l+chunk,n)
        j = np.arange(l-(w-chunk)//2,l-(w-chunk)//2+w)
        j = j%n if periodic else j[(j>=0)&(j<n)]
        a[l:r,j] = ridge_rhs(x[j],y[l:r],eps)
    return a


def real_fourier(x, inverse=False):
    n = len(x)
    odd = n % 2
    m = (n-1)//2
    if inverse:
        z = np.empty((n//2+1,*x.shape[1:]),dtype=complex)
        z[0] = x[0]
        z[1:m+1] = (x[1:2*m+1:2]-1j*x[2:2*m+1:2])/np.sqrt(2.)
        if not odd:
            z[-1] = x[-1]
        return np.fft.irfft(z,n=n,axis=0,norm='ortho')
    z = np.fft.rfft(x,axis=0,norm='ortho')
    t = np.empty_like(x)
    t[0] = z[0].real
    t[1:2*m+1:2] = np.sqrt(2.)*z[1:m+1].real
    t[2:2*m+1:2] = -np.sqrt(2.)*z[1:m+1].imag
    if not odd:
        t[-1] = z[-1].real
    return t


def frequency_bands(x,y):
    z = real_fourier(y)
    s = x.shape[-1]
    for w in sorted({max(2,int(.55*s)),max(2,int(.92*s))}):
        a = banded(x,z,w,False,eps=1.e-10)
        yield real_fourier(real_fourier(a,True).T,True).T

