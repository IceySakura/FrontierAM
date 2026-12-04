"""Small two-variable Nelder-Mead implementation for the noise fit."""
import numpy as np


def simplex_minimize(fun, theta, dx=.24, dy=.17, iterations=36, xatol=.022, fatol=.008):
    x=np.array(theta,dtype=np.float64)
    tri=x+np.array([[0,0],[dx,0],[0,dy]],dtype=np.float64)
    yy=np.array([fun(z) for z in tri],dtype=np.float64)
    for i in range(1,iterations):
        order=np.argsort(yy)
        tri=tri[order]
        yy=yy[order]
        if np.max(np.abs(tri[1:]-tri[0]))<=xatol and np.max(np.abs(yy[1:]-yy[0]))<=fatol:
            break
        m=(tri[0]+tri[1])*.5
        refl=2*m-tri[2]
        val=fun(refl)
        if val<yy[0]:
            y=3*m-2*tri[2]
            e=fun(y)
            if e<val:
                tri[2],yy[2]=y,e
            else:
                tri[2],yy[2]=refl,val
            continue
        if val<yy[1]:
            tri[2],yy[2]=refl,val
            continue
        if val<yy[2]:
            y=1.5*m-.5*tri[2]
            e=fun(y)
            if e<=val:
                tri[2],yy[2]=y,e
                continue
        else:
            y=.5*m+.5*tri[2]
            e=fun(y)
            if e<yy[2]:
                tri[2],yy[2]=y,e
                continue
        tri[1:]=(.5*tri[1:]+.5*tri[0])
        yy[1]=fun(tri[1])
        yy[2]=fun(tri[2])
    return tri[np.argmin(yy)]
