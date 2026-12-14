"""Enclosures for the real quadrature data, independent of the analytic
quadrature truncation estimates. Floats passed in here are proposals.
"""
from __future__ import annotations

import analytic_iv_bounds as aib
import math
import numpy as np
from mpmath import iv,mp
from scipy.special import roots_legendre
from part2_real_boxes import Box, box, profile_jets, up, down
from analytic_iv_bounds import fl_dn,fl_up


def radius(mid,x):
    return (x-mid).valid().mag()


def array_of_iv(a):
    a = np.array(a,dtype=object)
    return Box(np.array([fl_dn(x) for x in a.flat]).reshape(a.shape),
               np.array([fl_up(x) for x in a.flat]).reshape(a.shape)).valid()


def sequence(z,n):
    p = [z*0+1,z]
    for j in range(2,n+1):
        p.append(((2*j-1)*z*p[-1]-(j-1)*p[-2])/j)
    return p[:n+1]


def gauss_legendre(n):
    """n disjoint sign changes of the degree n polynomial determine
    every root. Use interval derivatives for the Christoffel weights.
    """
    if not 1<=n<=160 or min(mp.dps,iv.dps)<120:
        raise ValueError("use at least 120 digits for isolating GL nodes")
    roots,weights = [],[]
    def derivative(z,a):
        return n*(a[-2]-z*a[-1])/(1-z*z)
    for seed in roots_legendre(n)[0]:
        y = mp.mpf(float(seed))
        for _ in range(5):
            p = sequence(y,n)
            y -= p[-1]/derivative(y,p)
        z = iv.mpf(y)+iv.mpf(["-1e-95","1e-95"])
        if not (-1<z.a and z.b<1 and (not roots or roots[-1].b<z.a)):
            raise ArithmeticError("overlapping GL brackets")
        if not (sequence(z.a,n)[-1]*sequence(z.b,n)[-1]).b<0:
            raise ArithmeticError("missing GL sign change")
        dp = derivative(z,sequence(z,n))
        roots.append(z)
        weights.append(2/((1-z*z)*dp**2))
    return roots,weights


def normalized_vander(grid,p):
    a = [iv.sqrt(iv.mpf(2*k+1)/2) for k in range(p+1)]
    return array_of_iv([[u*v for u,v in zip(a,sequence(x,p))] for x in grid])


def joined_mesh(ivp,breaks):
    """Only the four interior joins are non-dyadic. Use tau_ref(x_j)
    itself there so each analytic panel is on its own real branch.
    """
    ref = dict(ivp)
    for k,v in (("p","p"),("beta_inf","beta"),("lam0","lam0"),
                ("tcl","tcl"),("tct","tct"),("pref","pref")):
        ref[k+"_iv"] = ivp[v+"_bar_iv"]
    tb = Box(breaks.copy(),breaks.copy())
    home = np.zeros(len(breaks)-1,dtype=int)
    for j,x in enumerate(ivp["edges_iv"][1:5]):
        theta = aib.eval_panel_finite_iv(ref,j,x)[0]
        t = iv.log(theta)/ref["tct_iv"]
        k = int(np.argmin(np.abs(breaks-float(t.mid))))
        if not (0<k<len(home) and home[k-1]==j and abs(t-float(breaks[k])).b<1e-12):
            raise ArithmeticError("missing or unordered profile join")
        tb.l[k],tb.h[k] = fl_dn(t),fl_up(t)
        home[k:] += 1
    if np.any(tb.l[1:]<=tb.h[:-1]):
        raise ArithmeticError("overlapping panel endpoints")
    return tb,home


def angular_transform(n):
    old = iv.dps,mp.dps
    try:
        iv.dps = mp.dps = 155
        t,w = gauss_legendre(n)
        c = normalized_vander(t,n-1)*array_of_iv(w)[:,None]
        return array_of_iv(t),Box(c.l.T,c.h.T)
    finally:
        iv.dps,mp.dps = old


def main_rule(nq,p,breaks):
    """Cosine transformed GL rule and its piecewise basis in exact panels."""
    old = iv.dps,mp.dps
    try:
        iv.dps = mp.dps = 155
        t,w = gauss_legendre(nq)
        ang = [iv.pi*(1+x)/2 for x in t]
        xi = [-iv.cos(a) for a in ang]
        ww = [iv.pi*wt*iv.sin(a)/2 for a,wt in zip(ang,w)]
        phi = normalized_vander(xi,p)
        l,r = box(breaks[:-1]),box(breaks[1:])
        half = (r-l)/2
        ti = (r+l)[:,None]/2+half[:,None]*array_of_iv(xi)[None,:]
        wi = half[:,None]*array_of_iv(ww)[None,:]
        return (Box(ti.l.ravel(),ti.h.ravel()),Box(wi.l.ravel(),wi.h.ravel()),
                phi[None,:,:]/half[:,None,None].sqrt())
    finally:
        iv.dps,mp.dps = old


def basis_radii(breaks,nq,B,weights,p):
    ti,wt,phi = main_rule(nq,p,breaks)
    br = np.zeros_like(B)
    weights[:] = .5*(wt.l+wt.h)
    wr = radius(weights,wt)
    for e in range(len(box(breaks).l)-1):
        rows = slice(e*nq,(e+1)*nq)
        cols = slice(e*(p+1),(e+1)*(p+1))
        B[rows,cols] = .5*(phi.l[e]+phi.h[e])
        br[rows,cols] = radius(B[rows,cols],phi[e])
    return ti,br,wr


def angle_rule(n,sub,p):
    """Interval interpolation matrix and cosine rule for a local integral.

    The angular interpolation basis is evaluated once. At subnodes
    use the Lagrange cardinal polynomial P_n(t)/((t-t_i) P_n'(t_i)).
    """
    old = iv.dps,mp.dps
    try:
        iv.dps = mp.dps = 155
        a,_ = gauss_legendre(n)
        b,w = gauss_legendre(sub)
        v,d = gauss_legendre(p)
        t = [-1+(1+x)*(1+y)/2 for x in a for y in b]
        angle = [iv.pi*(1+x)/2 for x in t]
        xi = array_of_iv([-iv.cos(x) for x in angle])
        ww = array_of_iv([iv.pi*(1+a[i//sub])*w[i%sub]*iv.sin(x)/4 for i,x in enumerate(angle)])
        # Compute the divided difference without interval dependency
        # in a long sum of products of Legendre polynomials.
        pn = array_of_iv([sequence(x,n)[-1] for x in t])
        dp = array_of_iv([n*(sequence(x,n)[-2]-x*sequence(x,n)[-1])/(1-x*x) for x in a])
        # Subtract in high precision when a transformed node is near a
        # main node. Otherwise binary subtraction is sufficient.
        delta = array_of_iv(t)[:,None]-array_of_iv(a)[None,:]
        i,j = np.nonzero(abs(delta).l<.01)
        tighter = array_of_iv([t[u]-a[k] for u,k in zip(i,j)])
        delta.l[i,j],delta.h[i,j] = tighter.l,tighter.h
        E = pn[:,None]/(delta*dp[None,:])
        def reshape(x,*args):
            return Box(x.l.reshape(n,sub,*args),x.h.reshape(n,sub,*args))
        return reshape(xi),reshape(ww),reshape(E,n),array_of_iv(v),array_of_iv(d)
    finally:
        iv.dps,mp.dps = old


def at(ivp,x):
    """Evaluate all branches touching a box, including exact joins."""
    edges = ivp["edges_iv"]
    names = ("t","v","be","a1","al","a3","a4")
    out = {k:Box(np.full(x.l.shape,np.inf),np.full(x.l.shape,-np.inf)) for k in names}
    for j in range(5):
        a = fl_dn(edges[j])
        b = fl_up(edges[j+1]) if j<4 else np.inf
        idx = (x.h>=a)&(x.l<=b)
        if not np.any(idx):
            continue
        y = Box(np.maximum(a,x.l[idx]),np.minimum(b,x.h[idx]))
        jet = profile_jets(ivp,j,y)
        for k in names:
            out[k].l[idx] = np.minimum(out[k].l[idx],jet[k].l)
            out[k].h[idx] = np.maximum(out[k].h[idx],jet[k].h)
    return {k:q.valid() for k,q in out.items()}


def inverse(ivp,gb,t,x):
    """Use the residual of log Theta/tct. Globally d log x / dt =
    v(x)/x <= sup v'(x) because v(0)=0, including at all four joins.
    Re-evaluate on the resulting x enclosure.
    """
    trial = at(ivp,Box(x))
    err = abs(trial["t"]-t)*gb["v1_max_ub"]
    if np.max(err.h)>1e-7:
        raise ArithmeticError("inverse coordinate residual")
    xi = Box(x)*Box(-err.h,err.h).exp()
    enclosed = at(ivp,xi)
    if not np.all((t.l<=enclosed["t"].h)&(enclosed["t"].l<=t.h)):
        raise ArithmeticError("missed inverse coordinate")
    enclosed["x"] = xi
    enclosed["time"] = t
    enclosed["psi"] = (Box.scalar(ivp["tct_bar_iv"])*t
                        -1.5*enclosed["v"].log()+Box(31)/50*(1+xi**2).log())
    return enclosed


def off_radius(nodes,wt,panels,mid):
    """Enclose the far-panel kernel using a stable expression for S-D."""
    out = np.empty_like(mid)
    y = nodes["x"][None,:]
    for start in range(0,len(panels),64):
        row = slice(start,start+64)
        x = nodes["x"][row,None]
        right = panels[row,None]<panels[None,:]
        near = np.abs(panels[row,None]-panels[None,:])<=1
        s = (x+y).sqrt()
        u,v = Box.where(right,x,y),Box.where(right,y,x)
        d = Box.where(near,1,v-u).sqrt()
        k = 2*u/(s*d*(s+d))
        j3 = Box.where(right,2*(s+d),4*y/(s+d))
        j4 = (Box(8)/3)*u*(2*v+s*d)/(s+d)
        a,b,c,e = (nodes[q][row,None] for q in ("a1","al","a3","a4"))
        kernel = (a*right+b*k+c*j3+e*j4)*nodes["be"][None,:]*wt[None,:]
        out[row] = radius(mid[row],Box.where(near,0,kernel))
    return out


def basis_box(x,degree,half):
    """Certified Legendre recursion using a defect for each step.

    At fixed |u|<=1, the homogeneous recursion transports (a,b) to
    ((1+r)u a-r b,a), r=(j-1)/j. The energy (b-u a)^2+(1-u^2)a^2
    decreases. An impulse of size e therefore changes P_j by at
    most (j+1)e. Sum all defects, including uncertainty of u.
    """
    if np.any(x.l>1) or np.any(x.h<-1):
        raise ValueError("Legendre argument outside panel")
    x = Box(np.maximum(-1,x.l),np.minimum(1,x.h))
    p0,p1 = np.ones_like(x.l),.5*(x.l+x.h)
    accum = err = radius(p1,x)
    l,h = [p0,x.l],[p0,x.h]
    for j in range(2,degree+1):
        val = ((2*j-1)*x*p1-(j-1)*Box(p0))/j
        mid = .5*(val.l+val.h)
        accum = up(accum+radius(mid,val))
        err = up(err+accum)
        l.append(down(mid-err))
        h.append(up(mid+err))
        p0,p1 = p1,mid
    a = Box(np.stack(l,axis=-1),np.stack(h,axis=-1))
    return a*(Box(2*np.arange(degree+1)+1)/(2*half)).sqrt()


def inner(ivp,gb,main,edges,breaks,rows,col,left,tg,wg,x_g=None):
    """Enclose Q2 in the integration variables, before evaluating the
    integrand. x_g supplied means use the same-branch u substitution.
    """
    a,b = box(breaks[col]),box(breaks[col+1])
    x = main["x"][rows,None]
    t = main["time"][rows,None]
    if x_g is None:
        point,l,r = x,edges["x"][col],edges["x"][col+1]
    else:
        point,l,r = t,a,b
    lo,hi = (point-r,point-l) if left else (l-point,r-point)
    low = Box(np.maximum(lo.l,0),np.maximum(lo.h,0)).sqrt()
    high = hi.sqrt()
    half = (high-low)/2
    u = low+half*(1+tg[None,:])
    dw = half*wg[None,:]
    if x_g is None:
        y = x-u**2 if left else x+u**2
        f = at(ivp,y)
        s,d = f["t"],u
        weight = f["be"]/f["v"]
        lead = Box(1)
    else:
        s = t-u**2 if left else t+u**2
        f = inverse(ivp,gb,s,x_g)
        y = f["x"]
        dt = u**2
        v = main["v"][rows,None]
        # Secant equals the average velocity. Use monotonicity
        # (global profile) and a trapezoid enclosure on short pairs.
        # |d_tau^2 v| <= (v_x^2+(v/x)|x v_xx|)v <= 21 v,
        # with the global jet checks enforced by the collar pass.
        maxv = np.maximum(v.h,f["v"].h)
        minv = np.minimum(v.l,f["v"].l)
        mid = (v+f["v"])/2
        err = (Box(maxv)*21*dt**2/12).h
        secant = abs(x-y)/dt
        m = Box(np.maximum(minv,np.maximum(secant.l,down(mid.l-err))),
                np.minimum(maxv,np.minimum(secant.h,up(mid.h+err)))).valid()
        lead = 1/m.sqrt()
        d = u*m.sqrt()
        weight = f["be"]
    sm = (x+y).sqrt()
    if left:
        small,big,j3,step = y,x,4*y/(sm+d),0
    else:
        small,big,j3,step = x,y,2*(sm+d),main["a1"][rows,None]
    j4 = (Box(8)/3)*small*(2*big+sm*d)/(sm+d)
    singular = main["al"][rows,None]*(lead-u/sm)
    smooth = step+main["a3"][rows,None]*j3+main["a4"][rows,None]*j4
    kernel = 2*dw*weight*(singular+smooth*u)
    return kernel.valid(),(s-a)/((b-a)/2)-1


def contract(kernel,xi,degree,half):
    """Use centered quadrature terms, accounting for their interval
    widths and for the floating-point contraction independently.
    """
    b = basis_box(xi,degree,half)
    v = kernel[:,:,None]*b
    mid = .5*(v.h+v.l)
    val = np.sum(mid,axis=1)
    # Sequential reduction bound plus underflow, also for radii.
    k = v.h.shape[1]
    if k>256:
        raise ValueError("inner reduction too long")
    cost = np.sum(radius(mid,v)+k*2.**-51*np.abs(mid),axis=1)
    return val,up(cost*(1+k*2.**-50)+8*k*np.finfo(float).tiny)


def cis_bounds(a):
    """Taylor reduction to [-0.8,0.8] for the sine and cosine."""
    k = np.rint((a.l+a.h)/math.pi).astype(np.int64)
    r = a-Box(k)*Box.scalar(iv.pi/2)
    if np.any(r.mag()>.8):
        raise ArithmeticError("trig reduction")
    u = -(r**2)
    c,s = Box(1),Box(1)
    for j in range(9,0,-1):
        c = 1+u*c/((2*j-1)*2*j)
        s = 1+u*s/((2*j+1)*2*j)
    # .8^20 / 20! < 5e-21
    c,s = c+Box(-1e-20,1e-20),r*s+Box(-1e-20,1e-20)
    sign = np.where(k%4>=2,-1.,1.)
    return sign*Box.where(k%2==0,c,-s),sign*Box.where(k%2==0,s,c)


def prop_radius(z,dt,dp,mid,weight=1):
    env = weight*(dp-z.real*dt).exp()
    c,s = cis_bounds(-z.imag*dt)
    return up(radius(mid.real,env*c)+radius(mid.imag,env*s))


def coefficient_radius(ivp,prof):
    """Supply the relative plus absolute coefficient enclosure used
    on complex boxes. Compare against all exact Chebyshev tables that
    enter the complex continuation, including the joined coefficient.
    """
    r = 0.
    for exact,approx in zip(ivp["d_panels_iv"],prof["d_panels"],strict=True):
        for a,c in zip(exact[:4],approx[:4],strict=True):
            for y,x in zip(a,c,strict=True):
                x = float(x)
                err = abs(y-iv.mpf(x))
                if err.b<=iv.mpf("5e-31"):
                    continue
                if x==0:
                    raise ArithmeticError("unrepresented complex coefficient")
                r = max(r,fl_up(err/abs(x)))
    return r
