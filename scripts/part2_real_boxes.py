"""Directed binary64 enclosures of the localized reference, in log x cells.

Only basic IEEE arithmetic, sqrt and exact power-of-two scalings enter
the interval endpoints. Proposals such as mesh locations need no padding.
"""
from __future__ import annotations

import math
import numpy as np
from mpmath import iv
from analytic_iv_bounds import fl_dn, fl_up


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def sum_up(x, axis=None):
    k = x.size if axis is None else x.shape[axis]
    if k >= 2**40 or np.any(x<0):
        raise ArithmeticError("nonnegative sum required")
    return up(np.sum(x,axis=axis)*(1+k*2.**-51) + k*np.finfo(float).tiny)


def box(x):
    return x if isinstance(x,Box) else Box(x)


class Box:
    __array_priority__ = 1000
    def __init__(self, l, h=None):
        self.l = np.asarray(l, dtype=float)
        self.h = self.l if h is None else np.asarray(h, dtype=float)

    @staticmethod
    def scalar(x):
        return Box(fl_dn(x),fl_up(x))

    @staticmethod
    def where(cond,a,b):
        a,b = box(a),box(b)
        return Box(np.where(cond,a.l,b.l),np.where(cond,a.h,b.h))

    @staticmethod
    def hull(a,b):
        return Box(np.minimum(a.l,b.l),np.maximum(a.h,b.h))

    def valid(self):
        if not np.all((self.l<=self.h)&np.isfinite(self.l)&np.isfinite(self.h)):
            raise ArithmeticError("invalid interval")
        return self

    def mag(self):
        return np.maximum(abs(self.l),abs(self.h))

    def __getitem__(self,key):
        return Box(self.l[key],self.h[key])

    def __neg__(self):
        return Box(-self.h,-self.l)

    def __abs__(self):
        return Box(np.maximum(0,np.maximum(self.l,-self.h)),self.mag())

    def __add__(self,y):
        y = box(y)
        return Box(down(self.l+y.l),up(self.h+y.h))

    __radd__ = __add__

    def __sub__(self,y):
        return self+(-box(y))

    def __rsub__(self,y):
        return box(y)+(-self)

    def __mul__(self,y):
        y = box(y)
        a,b,c,d = self.l*y.l,self.h*y.h,self.l*y.h,self.h*y.l
        return Box(down(np.minimum(np.minimum(a,b),np.minimum(c,d))),
                   up(np.maximum(np.maximum(a,b),np.maximum(c,d))))

    __rmul__ = __mul__

    def __truediv__(self,y):
        y = box(y)
        if np.any((y.l<=0)&(y.h>=0)):
            raise ZeroDivisionError("denominator contains zero")
        return self*Box(down(1/y.h),up(1/y.l))

    def __rtruediv__(self,y):
        return box(y)/self

    def __pow__(self,n):
        if n==2:
            a = abs(self)
            return Box(np.maximum(0,down(a.l*a.l)),up(a.h*a.h))
        if n==1:
            return self
        if n==0:
            return Box(1)
        if n<0:
            return 1/self**(-n)
        return ((self**(n//2))**2)*(self if n%2 else 1)

    def sqrt(self):
        if np.any(self.l<0):
            raise ValueError("negative square root")
        return Box(np.maximum(0,down(np.sqrt(self.l))),up(np.sqrt(self.h)))

    @staticmethod
    def _log(x):
        m,k = np.frexp(x)
        v = (Box(m)-1)/(Box(m)+1)
        a = v**2
        # |v|<=1/3. Omitted sum <= 2*3^-37/(37*(1-1/9)).
        p = Box(0)
        for j in range(35,0,-2):
            p = Box(1)/j+a*p
        return Box(k)*Box.scalar(iv.ln(2))+2*v*p+Box(-2e-18,2e-18)

    def log(self):
        if np.any(self.l<=0):
            raise ValueError("log domain")
        return Box(self._log(self.l).l,self._log(self.h).h)

    @staticmethod
    def _exp(x):
        if np.any(x>709):
            raise OverflowError("exp range")
        a = np.maximum(x,-746.)
        k = np.rint(a/math.log(2)).astype(np.int32)
        u = Box(a)-Box(k)*Box.scalar(iv.ln(2))
        if np.any(u.mag()>.35):
            raise ValueError("exp range reduction")
        # 2*.35^17 / 17! < 1e-21.
        p = Box(1)
        for j in range(16,0,-1):
            p = 1+u*p/j
        p += Box(-1e-21,1e-21)
        return Box(np.where(x<-746,0.,np.maximum(0,down(np.ldexp(p.l,k)))),
                   up(np.ldexp(p.h,k)))

    def exp(self):
        return Box(self._exp(self.l).l,self._exp(self.h).h)


def cheb_at(c,t):
    # Clenshaw with a posteriori local recurrence defects. The defect
    # at level j enters with multiplier T_j, of magnitude at most one.
    u = 2*Box(t)-1
    b1 = b2 = 0.
    err = 0.
    for k in range(len(c)-1,0,-1):
        y = Box.scalar(c[k])+2*u*b1-b2
        b = .5*(y.l+y.h)
        err = up(err+(y-b).mag())
        b2,b1 = b1,b
    return Box.scalar(c[0])+u*b1-b2+Box(-err,err)


def cheb_jet(dc,t,order=5):
    t = Box(np.maximum(0,t.l),np.minimum(1,t.h)).valid()
    c = (t.l+t.h)*.5
    d = t-c
    a = [cheb_at(v,c) for v in dc[:order+2]]
    r = sum_up(np.array([Box.scalar(v).mag() for v in dc[order+2]]))
    out = []
    for k in range(order+1):
        y = Box(-r,r)
        for j in range(order+1,k-1,-1):
            y = a[j]+d*y/(j+1-k)
        out.append(y/math.factorial(k))
    return out


def mul(a,b):
    return [sum(a[i]*b[k-i] for i in range(k+1)) for k in range(min(len(a),len(b)))]


def power(a,b):
    # a[0]=1. Differentiate y=a^b, then use a y'=b a' y.
    y = [Box(1)]
    for n in range(1,len(a)):
        y.append(sum(((b+1)*j-n)*a[j]*y[n-j] for j in range(1,n+1))/n)
    return y


def quotient(a,b):
    q = []
    for k,c in enumerate(a):
        q.append((c-sum(q[j]*b[k-j] for j in range(k)))/b[0])
    return q

def _tight_jets(raw,edges,x,far,power_correction=0):
    # Work from the highest derivative down. On every cell the nearest
    # endpoint is at most half a cell away. At infinity normalized jets
    # use d/dlog(x) J_j = (j-1+p r) J_j + (j+1) J_{j+1}.
    length = (Box(x.h/x.l).log() if far else Box(up(x.h-x.l)))
    if far:
        length = (Box(x.h)/Box(x.l)).log()
    step = Box(-length.h,length.h)/2
    for j in range(len(raw)-2,-1,-1):
        q = (j+1)*raw[j+1]
        if far:
            q += (j-1+power_correction)*raw[j]
        z = Box.hull(edges[j][:-1],edges[j][1:])+step*q
        raw[j] = Box(np.maximum(raw[j].l,z.l),np.minimum(raw[j].h,z.h)).valid()


def profile_jets(ivp,branch,x,*,order=5,edge_jets=None,save=None):
    """On finite panels differentiate in x. On the last panel use
    r = (X-x)/x, normalizing Theta(X) by x (1+x²)^(-p/2).
    This keeps the derivative denominator separated from zero.
    """
    dc = list(ivp["d_panels_iv"][branch])
    if len(dc)<order+3:
        from analytic_iv_bounds import _cheb_deriv_coeffs_01_iv
        while len(dc)<order+3:
            dc.append(_cheb_deriv_coeffs_01_iv(dc[-1]))
    C = Box.scalar
    tc, bw, pref = [C(ivp[k]) for k in ("tct_bar_iv","bw_iv","pref_bar_iv")]
    r2 = 1+x**2
    w = (bw*r2.log()/2).exp()
    if branch < 4:
        a,b = map(C,ivp["edges_iv"][branch:branch+2])
        f = [v/(b-a)**k for k,v in enumerate(cheb_jet(dc,(x-a)/(b-a),order))]
        th = [x*f[0]]+[x*f[k]+f[k-1] for k in range(1,order+1)]
        tcjet = [(k+1)*th[k+1] for k in range(order)]
        vel = quotient([tc*v for v in th[:order]],tcjet)
        if edge_jets is not None:
            _tight_jets(vel,edge_jets["vel"],x,False)
            _tight_jets(th,edge_jets["th"],x,False)
        n = tc*f[0]/th[1]
        v,v1,v2 = x*n,vel[1],2*vel[2]
        theta = th[0]
        scale = x
        def deriv(k):
            return [math.factorial(k+j)*th[k+j]*x**j for j in range(3)]
    else:
        p,b = C(ivp["p_bar_iv"]),C(ivp["beta_bar_iv"])
        rr = 1-1/r2
        rrjet = [Box(1),2*rr,rr]+[Box(0)]*(order-2)
        base = (-p*r2.log()/2).exp()
        y = (-b*(r2/C(ivp["R_far_iv"])).log()).exp()
        g = cheb_jet(dc,y,order)
        dy = [Box(0)]+[c*y for c in power(rrjet,-b)[1:]]
        gj = [g[order]]+[Box(0)]*order
        for k in range(order-1,-1,-1):
            gj = mul(gj,dy)
            gj[0] += g[k]
        f = mul(power(rrjet,-p/2),gj)
        th = [f[0]]+[f[k]+f[k-1] for k in range(1,order+1)]
        tcjet = [(k+1)*th[k+1] for k in range(order)]
        vel = quotient([tc*v for v in th[:order]],tcjet)
        if edge_jets is not None:
            _tight_jets(vel,edge_jets["vel"],x,True)
            _tight_jets(th,edge_jets["th"],x,True,p*rr)
        if np.any(x.l>=1e14):
            # The exactly linear leading term of v at y=z=0 has zero
            # higher derivatives. Near infinity retain the explicit
            # decay instead of dividing a roundoff floor by y.
            from part2_collars import _far
            _,_,bounds = _far(ivp)
            decay = (-x.log()*3/8).exp()
            for k in range(2,5):
                lim = (bounds[k]*decay).h
                vel[k] = Box.where(x.l>=1e14,
                    Box(np.maximum(-lim,vel[k].l),np.minimum(lim,vel[k].h)),vel[k]).valid()
        n = vel[0]
        v,v1,v2 = x*n,vel[1],2*vel[2]/x
        theta = x*base*th[0]
        scale = Box(1)
        def deriv(k):
            return [math.factorial(k+j)*th[k+j]*base/x**(k-1) for j in range(3)]
    if save is not None:
        save.update(vel=vel,th=th)
    if np.any((v.l<=0)|(th[1].l<=0)):
        raise ValueError("nonpositive velocity or profile derivative")
    t = theta.log()/tc
    sv = v.sqrt()
    # L = d/dtau log(sqrt(v) w), Lb = d/dtau log(sqrt(v)/w).
    rr = 1-1/r2 if branch==4 else x**2/r2
    xv2 = 2*vel[2] if branch==4 else x*v2
    dlogw = bw*rr*n
    ddlogw = bw*rr*n**2 + dlogw*(v1-2*rr*n)
    D = tc-1.5*v1+dlogw
    dD = -1.5*n*xv2+ddlogw
    L,Lb = v1/2+dlogw,v1/2-dlogw
    dL,dLb = n*xv2/2+ddlogw,n*xv2/2-ddlogw
    be = sv/w
    fields = dict(t=t,v=v,n=n,v1=v1,xv2=xv2,D=D,dD=dD,
                  be=be,db=be*Lb,eb=be*(Lb**2+dLb))
    def set_jet(label,c,jet):
        f0,f1,f2 = jet
        a = c*sv*w
        fields["a"+label] = a*f0
        fields["d"+label] = a*(L*f0+n*f1)
        fields["e"+label] = a*((L**2+dL)*f0+n*((2*L+v1)*f1+n*f2))
    set_jet("l",-pref,deriv(1))
    fields['dal'] = fields.pop("dl")
    fields['eal'] = fields.pop("el")
    fields["loc"] = -pref*sv*deriv(1)[0]
    units = 1 if branch < 4 else 1/x
    set_jet("1",1,[v2,6*vel[3]*scale*units,24*vel[4]*scale**2*units])
    set_jet("3",2*pref,deriv(2))
    set_jet("4",pref,deriv(3))
    return {k:q.valid() for k,q in fields.items()}


def gaussian_jets(t,system):
    # Expand the *sum* at the midpoint to keep cancellations between
    # neighboring translates. Use the interval derivative in the remainder.
    out = {}
    c = .5*(t.l+t.h)
    sig = Box(system["sig_g"])
    if not sig.l>0 or not np.array_equal(system["D_shift"],np.diag([1.5,.5])):
        raise ValueError("unexpected Gaussian deflation")
    def table(a,order):
        u = (a[:,None]-system["centers"][None,:])/sig
        tab = [(-(u**2)/2).exp()]
        for k in range(order):
            tab.append(-u*tab[-1]/sig-(k*tab[k-1]/sig**2 if k else 0))
        return tab
    mid,rem = table(Box(c),9),table(t,10)[10]
    for name in ("U","V"):
        for j,coef in enumerate(system["C_"+name.lower()].T):
            def dot(g):
                v = g*coef
                err = up(sum_up(v.mag(),1)*(len(coef)*2.**-51)+len(coef)*np.finfo(float).tiny)
                return Box(down(v.l.sum(1)-err),up(v.h.sum(1)+err))
            a = [dot(q) for q in mid]
            for j0 in range(3):
                y = dot(rem)
                for k in range(9,j0-1,-1):
                    y = a[k]+(t-c)*y/(k+1-j0)
                out["d"*j0+name+str(j)] = y.valid()
    return out


def panel_width(t, breaks):
    """Maximum width of every panel intersecting the closed interval."""
    h = np.zeros(t.l.shape)
    ends = box(breaks)
    for a,b in zip(ends.l,ends.h[1:]):
        h = np.where((t.h >= a) & (t.l <= b), np.maximum(h,up(b-a)), h)
    return h


def stack_boxes(seq):
    return Box(np.concatenate([v.l for v in seq]),np.concatenate([v.h for v in seq]))


def interior_boxes(ivp, system, refinement=1):
    """A contiguous finite cover. The infinite collars are handled separately.

    Partition suggestions need not be accurate. Insert both binary neighbors
    of each true join, evaluate the two formulas on an overlapping cover,
    and keep upper measures on every cell. No inverse grid determines the
    weights or the domain of a strip.
    """
    pieces = [(-205,-20,.4),(-20,-6,.045),(-6,-3,.012),(-3,3,.004),
              (3,10,.014),(10,30,.06),(30,66,.16),(66,230,.45)]
    grid = np.unique(np.concatenate([np.exp(np.linspace(a,b,math.ceil((b-a)*refinement/h)+1))
                                     for a,b,h in pieces]))
    if not (0 < grid[0] < 1e-88 and grid[-1] > 1e99 and np.all(np.diff(grid)>0)):
        raise ValueError("invalid truncation of log x domain")
    data = []
    for branch in range(5):
        l = grid[0] if branch == 0 else fl_dn(ivp["edges_iv"][branch])
        h = grid[-1] if branch == 4 else fl_up(ivp["edges_iv"][branch+1])
        points = np.r_[l,grid[(grid>l)&(grid<h)],h]
        if branch < 4:
            # Geometric spacing need not resolve the polynomial endpoints.
            points = np.unique(np.r_[points, np.linspace(l,h,300*refinement+1)])
        # Remove coincident suggestions at joins before taking differences.
        keep = np.diff(points)>1e-10*points[1:]
        points = np.r_[points[0],points[1:-1][keep[:-1]&keep[1:]],points[-1]]
        x = Box(points[:-1],points[1:])
        # Use monotonicity for exact time brackets and integration measures.
        # A binary neighbor is a bound on an exact join, not an
        # evaluation point of the branch extended beyond its domain.
        low, high = points.copy(),points.copy()
        if branch > 0:
            high[0] = fl_up(ivp["edges_iv"][branch])
        if branch < 4:
            low[-1] = fl_dn(ivp["edges_iv"][branch+1])
        jets = {}
        edge = profile_jets(ivp,branch,Box(low,high),order=12,save=jets)
        fields = profile_jets(ivp,branch,x,order=12,edge_jets=jets)
        t = Box(edge["t"].l[:-1], edge["t"].h[1:]).valid()
        # Intersect the natural enclosure with both endpoint Taylor
        # enclosures, on this branch only (no assumed continuity of jets).
        def tighten(k, derivative):
            a = edge[k][:-1]+derivative*Box(0,up(t.h-t.l))
            b = edge[k][1:]+derivative*Box(down(t.l-t.h),0)
            fields[k] = Box(np.maximum(fields[k].l,np.maximum(a.l,b.l)),
                            np.minimum(fields[k].h,np.minimum(a.h,b.h))).valid()
        for k,name in (("d1","e1"),("d3","e3"),("d4","e4"),("dal","eal"),
                       ("db","eb"),("D","dD"),("a1","d1"),("a3","d3"),
                       ("a4","d4"),("al","dal"),("be","db")):
            tighten(k,fields[name])
        tighten("v1",fields["n"]*fields["xv2"])
        if np.all(fields["v1"].l>0):
            fields["v"] = Box(edge["v"].l[:-1],edge["v"].h[1:]).valid()
        if np.any(fields["D"].h>=-.035):
            raise ValueError((branch,x.l[fields["D"].h>=-.035][:10],np.max(fields["D"].h)))
        fields["W"] = (-fields["D"]-Box(7)/200).sqrt()
        fields["t"] = t
        fields["x"] = x
        fields["dt"] = Box(up(t.h-t.l))
        fields["H"] = Box(panel_width(t,system["mesh_iv"][0] if system.get("mesh_iv") else system["tau_breaks"]))
        fields["branch"] = Box(np.full(len(points)-1,branch))
        data.append(fields)
    out = {k:stack_boxes([d[k] for d in data]) for k in data[0]}
    out.update(gaussian_jets(out["t"],system))
    return out


def strip_bounds(fields, gb, radii):
    """Lemma T and T* coefficients on closed two-variable strips.

    The first index denotes the output cell. A whole interval of possible
    inputs and all intervening cells is retained in each sliding window.
    The extrema of v therefore enclose the secant slope, even for pairs
    from the same cell. All suprema include panel-width jumps.
    """
    d = fields
    t, h = d["t"], d["H"]
    ix = np.flatnonzero(h.h>0)
    omega = max(abs(gb["v1_min_lb"]), abs(gb["v1_max_ub"]))
    if (not len(ix) or t.l[ix].min()-1 <= t.h[0] or t.h[ix].max()+1 >= t.l[-1]):
        raise ValueError("incomplete strip extension")
    if np.any(np.diff(t.l)<0) or np.any(np.diff(t.h)<0):
        raise ArithmeticError("unordered time cover")
    out = {}
    for delta in sorted(set(radii)):
        if not 0 < delta <= 0.31:
            raise ValueError("invalid strip radius")
        dl = np.searchsorted(t.h,down(t.l[ix]-delta),"left")
        dr = np.searchsorted(t.l,up(t.h[ix]+delta),"right")
        if not np.all((dl<=ix)&(ix<dr)):
            raise ArithmeticError("strip hole")
        def window(a, reduce):
            return np.array([reduce(a[l:r]) for l,r in zip(dl,dr)])
        def envelope(k):
            return Box(window(d[k].l,np.min),window(d[k].h,np.max))
        mv = envelope("v")
        iw = envelope("W")
        vt = d["v"][ix]
        inv = 1/mv.sqrt()
        # m >= min v and v(output)/m <= exp(omega delta).
        ratio = Box(np.minimum((vt/mv).h, (Box(omega)*delta).exp().h))
        ratio = Box(np.maximum(1.,ratio.h))
        s = d["x"][ix]+envelope("x")
        def sup(x):
            return float(np.max(x.valid().mag()))
        def triplet(ab):
            return [sup(ab*inv*ratio),sup(ab/s.sqrt()),sup(ab*vt/(2*s*s.sqrt()))]
        adj = d["be"][ix]*envelope("al")
        fwd = d["al"][ix]*envelope("be")
        width = h[ix]
        # Unweighted forward near term, ALL outputs. At fixed tau,
        # |alpha(t) beta(s)| / sqrt(m) =
        # |loc(t)| * (w(t)/w(s)) * sqrt(v(s)/m).
        all_near = Box(gb["a_loc_ub"])*((Box(gb["omega_w_ub"])+Box(omega)/2)*delta).exp()
        out[delta] = dict(A_all=sup(all_near), A_H=sup(width*fwd*inv),
                          A_W=sup(adj*inv/iw), fwd=triplet(width**2*fwd),
                          adj_W=triplet(width**2*adj*iw), adj_one=triplet(width**2*adj),
                          adj_iW=triplet(width*adj/iw))
    return omega, out
