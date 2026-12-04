"""Compact residual prior over several physics-based reconstructions."""
import ctypes
import os
import time
import numpy as np
from scipy import ndimage

QUADRATIC_STEPS = (40, 30, 25, 25)
ENSEMBLE_MAX = 2
_columns_workspace = None


def quadratic(y, op, regularization, deadline, iterations=50):
    x = np.maximum(y, 0)
    z = x.copy()
    momentum = 1.
    step = 1/(1+12*regularization)
    for i in range(iterations):
        gradient = op.adj(op.fwd(z)-y)-regularization*ndimage.laplace(z, mode="nearest")
        xn = np.maximum(z-step*gradient, 0)
        next_momentum = .5*(1+np.sqrt(1+4*momentum*momentum))
        z = xn+((momentum-1)/next_momentum)*(xn-x)
        x, momentum = xn, next_momentum
        if i % 8 == 7 and time.monotonic() > deadline:
            break
    return x


def hessian(y, op, initial, regularization, deadline, directory, iterations=100):
    lib = ctypes.CDLL(os.path.join(directory, "kernels.so"))
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_float
    lib.hessian_dual.argtypes = [array, array, integer, integer, integer, real, real]
    lib.hessian_primal.argtypes = [array, array, array, array, integer, integer, integer, real]
    lib.hessian_dual.restype = None
    lib.hessian_primal.restype = None
    x = np.ascontiguousarray(initial, dtype=np.float32)
    xbar = x.copy()
    dual = np.zeros((6, *x.shape), np.float32)
    for iteration in range(iterations):
        if iteration % 4 == 0 and time.monotonic() > deadline:
            break
        lib.hessian_dual(dual, xbar, *x.shape, .0032, regularization)
        gradient = np.ascontiguousarray(op.adj(op.fwd(x)-y))
        lib.hessian_primal(dual, x, xbar, gradient, *x.shape, .9)
    return x


def convolution(x, weights, bias, relu):
    global _columns_workspace
    channels, nz, ny, nx = x.shape
    kernel = weights.shape[-1]
    radius = kernel//2
    padded = np.pad(x, ((0,0), (radius,radius), (radius,radius), (radius,radius)), mode="edge")
    required=kernel**3*channels*nz*ny*nx
    if _columns_workspace is None or _columns_workspace.size<required:
        _columns_workspace=np.empty(kernel**3*max(channels,24)*nz*ny*nx,np.float32)
    columns=_columns_workspace[:required].reshape(kernel,kernel,kernel,channels,nz,ny,nx)
    for z in range(kernel):
        for y in range(kernel):
            for a in range(kernel):
                columns[z,y,a] = padded[:, z:z+nz, y:y+ny, a:a+nx]
    matrix = weights.transpose(0,2,3,4,1).reshape(weights.shape[0], -1)
    out = (matrix@columns.reshape(-1,nz*ny*nx)).reshape(weights.shape[0],nz,ny,nx)
    out += bias[:,None,None,None]
    if relu:
        np.maximum(out, .1*out, out=out)
    return out


def upsample(x):
    for axis in (1,2,3):
        shape=list(x.shape)
        shape[axis]*=2
        out=np.empty(shape,np.float32)
        even=[slice(None)]*4
        odd=[slice(None)]*4
        even[axis]=slice(0,None,2)
        odd[axis]=slice(1,None,2)
        previous=np.take(x,np.maximum(np.arange(x.shape[axis])-1,0),axis=axis)
        following=np.take(x,np.minimum(np.arange(x.shape[axis])+1,x.shape[axis]-1),axis=axis)
        out[tuple(even)]=.75*x+.25*previous
        out[tuple(odd)]=.75*x+.25*following
        x=out
    return x


def network(features, parameters, deadline):
    condition_count=int(parameters.get("conditioning_channels",9))
    def layer(x, index, activation=True):
        weights=parameters[f"w{index}"]
        bias=parameters[f"b{index}"]
        if index==0:
            # Replicate padding preserves the constant conditioning channels.
            data_channels=x.shape[0]-condition_count
            values=x[data_channels:,0,0,0]
            bias=bias+weights[:,data_channels:].sum(axis=(2,3,4))@values
            weights=weights[:,:data_channels]
            x=x[:data_channels]
        return convolution(x,weights,bias,activation)
    high=layer(features,0)
    high=layer(high,1)
    c,z,y,x=high.shape
    low=high.reshape(c,z//2,2,y//2,2,x//2,2).mean(axis=(2,4,6))
    for index in (2,3,4):
        if time.monotonic()>deadline-.055:
            return None
        low=layer(low,index)
    merged=np.concatenate([high,upsample(low)])
    merged=layer(merged,5)
    if time.monotonic()>deadline-.04:
        return None
    return layer(merged,6,False)[0]


def learned_solve(y, psf, op, sigma, deadline, directory):
    corrected = np.where(y == 0, -sigma*.798, y)
    highpass = np.diff(np.diff(np.diff(corrected, axis=0), axis=1), axis=2)
    variance = float(np.mean(highpass*highpass)/8)
    estimates = []
    for regularization,iterations in zip((.005, .02, .08, .32),QUADRATIC_STEPS):
        estimates.append(quadratic(corrected, op, regularization, deadline-.30,iterations))
    scale = max(float(np.sqrt(np.mean(estimates[2]**2))), .003)
    images = np.stack([*estimates, corrected])/scale
    initial = (images[1]+images[2])*.5
    rms = max(float(np.sqrt(np.mean(initial*initial))), 1e-8)
    q = float(np.sum(psf*psf))
    density = max(float(images[4].mean()/op.sens.mean()/rms), .01)
    factor = max(.7, (density/.35)**1.5)**(1/(1+(q/.015)**3))
    regularization = max(7*(variance/(scale*scale))/rms*q/(1+12*q)*factor, 1e-9)
    base = hessian(images[4], op, initial, regularization, deadline-.22, directory)
    if time.monotonic() > deadline-.17:
        return base*scale
    coordinates = np.indices(psf.shape, dtype=np.float32)
    coordinates -= np.array(psf.shape, np.float32)[:,None,None,None]//2
    center = (coordinates*psf).sum((1,2,3))
    coordinates -= center[:,None,None,None]
    covariance = np.einsum("izyx,jzyx,zyx->ij", coordinates, coordinates, psf)
    constants = np.array([
        sigma/scale, np.sqrt(variance)/scale,
        covariance[0,0]/4, covariance[1,1]/4, covariance[2,2]/4,
        covariance[0,1]/4, covariance[0,2]/4, covariance[1,2]/4,
        np.sqrt(q)*2,
    ], np.float32)
    mean=max(float(images[4].mean()),0)
    gain=max((float(constants[1])**2-.82*float(constants[0])**2)/max(mean,.02),0)
    constants=np.concatenate([constants,np.array([mean,np.log1p(min(gain,10))],np.float32)])
    with np.load(os.path.join(directory,"weights.npz"),allow_pickle=False) as stored:
        parameters={key:stored[key] for key in stored.files}
    features=np.concatenate([
        images,base[None],np.maximum(1-op.sens,0)[None],
        np.broadcast_to(constants[:,None,None,None],(len(constants),*y.shape)),
    ])
    network_start=time.monotonic()
    correction=network(features,parameters,deadline)
    network_seconds=time.monotonic()-network_start
    if correction is None:
        return base*scale
    reserve=max(.19,1.5*network_seconds+.02)
    if ENSEMBLE_MAX>1 and time.monotonic()<deadline-reserve:
        reflected=network(np.flip(features,axis=(1,2,3)),parameters,deadline)
        if reflected is not None:
            correction=.5*(correction+np.flip(reflected,axis=(0,1,2)))
    return np.maximum(base+correction,0)*scale
