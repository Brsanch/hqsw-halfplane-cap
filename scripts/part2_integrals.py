"""Block integral bounds in d tau. Rows are tau, columns sigma.

For singular kernels a table entry bounds the operator on the cell pair
divided by sqrt(dt_i dt_j). Schur on this table with masses dt gives a
bound on the direct sum operator. No HS estimate squares a singularity.
"""
from __future__ import annotations

import numpy as np
from part2_real_boxes import Box, box, down, up, sum_up


class Sums:
    def __init__(self, dt):
        self.dt = dt
        self.hs = {}
        self.sc = {}
        self.prop = {}
        self.compare = {}

    def begin(self, rows, cols):
        self.i, self.j = rows, cols
        self.dt1, self.dt2 = self.dt[rows,None], self.dt[None,cols]

    def add(self, key, m, *, hs=False, sc=True):
        a = m.valid().mag()
        if key in ("iAR","iK3","ip3","ws","wB","iB2","K2","qLc_iW","wR"):
            # The direct sum comparison matrix also permits weighted
            # Schur. Keep binary32 *upper* entries, then verify the
            # weights in binary64. Never use a computed singular value.
            if key not in self.compare:
                self.compare[key] = np.zeros((len(self.dt),len(self.dt)),dtype=np.float32)
            v = up(a*up(np.sqrt(up(self.dt1*self.dt2))))
            self.compare[key][self.i,self.j] = np.nextafter(v.astype(np.float32),np.float32(np.inf))
        if hs:
            q = up(up(up(a*self.dt1)*self.dt2)*a)
            self.hs[key] = up(self.hs.get(key,0.) + sum_up(q))
        if sc:
            if key not in self.sc:
                self.sc[key] = np.zeros_like(self.dt),np.zeros_like(self.dt)
            row, col = self.sc[key]
            row[self.i] = up(row[self.i]+sum_up(up(a*self.dt2),1))
            col[self.j] = up(col[self.j]+sum_up(up(a*self.dt1),0))

    def propagate(self,key,m):
        # For a bound on each output cell of the adjoint absolute
        # kernel, multiply the block norm by sqrt(dt_i) sup_i |wp|.
        v = self.prop.setdefault(key,np.zeros_like(self.dt))
        v[self.j] = up(v[self.j]+sum_up(up(m.valid().mag()*self.dt1),0))

    def finish(self,weighted=False,comparison=None):
        out = {k:float(up(np.sqrt(v))) for k,v in self.hs.items()}
        for k,(a,b) in self.sc.items():
            schur = float(up(np.sqrt(up(a.max()*b.max()))))
            out[k] = min(schur,out.get(k,np.inf))
        for k,v in self.prop.items():
            out[k] = float(up(np.sqrt(sum_up(up(up(v*v)*self.dt)))))
        if weighted:
            for key,m in self.compare.items():
                record = comparison if key == "K2" else None
                out[key] = min(out[key],weighted_norm(m,self.dt,record))
        return out


def weighted_norm(table,dt,record=None):
    """Collatz bound on ||B||^2 from B^T B x <= lambda x, x>0."""
    B = table.astype(float)
    if (B.shape != (len(dt),len(dt)) or not 0 < len(dt) <= 1000000
            or not np.all(np.isfinite(B)) or np.any(B<0)
            or not np.all(np.isfinite(dt)) or not np.all(dt>0)):
        raise ArithmeticError("invalid comparison matrix")
    x = np.sqrt(dt)
    def apply(M,v):
        return up((M @ v)*(1+len(v)*2.**-50)+np.finfo(float).tiny*len(v))
    for _ in range(10):
        x = B.T@(B@x)
        x = x/max(1e-100,x.max())+1e-30
    if not np.all(np.isfinite(x) & (x>0)):
        raise ArithmeticError("nonpositive comparison weight")
    y = apply(B.T,apply(B,x))
    upper = float(up(np.sqrt(up(y/x).max())))
    if not np.isfinite(upper):
        raise ArithmeticError("invalid weighted norm")
    if record is not None:
        record.update(weight=x.tolist(),gram_upper=y.tolist(),norm_upper=upper)
    return upper


def _pair(d, i, j, sums, omega, props):
    sums.begin(i,j)
    x,t,v,W,h,al,bx = [d[k][i,None] for k in ("x","t","v","W","H","al","be")]
    y,s,u,V,g,ay,be = [d[k][None,j] for k in ("x","t","v","W","H","al","be")]
    a1,a3,a4,d1,d3,d4,e1,e3,e4,da,ea = [d[k][i,None] for k in (
        "a1","a3","a4","d1","d3","d4","e1","e3","e4","dal","eal")]
    db,eb = d["db"][None,j], d["eb"][None,j]
    D0,dD = d["D"][i,None],d["dD"][i,None]
    v1,u1 = d["v1"][i,None],d["v1"][None,j]
    # Order by cell index. The only positive-measure ambiguous pair
    # consists of two copies of the same cell.
    ii, jj = np.arange(i.start,i.stop)[:,None],np.arange(j.start,j.stop)[None,:]
    equal, right = ii==jj, ii<jj
    ind = Box(right.astype(float),(right|equal).astype(float))
    sign = 2*ind-1
    big = Box.where(right,y,x)
    small = Box.where(right,x,y)
    S = (x+y).sqrt()
    diff = abs(x-y)
    D = diff.sqrt()
    close = (np.abs(ii-jj)<=1) | (diff.l<=0)
    # Diagonal and touching cells. For I,J of lengths a,b, the two
    # Schur integrals of |t-s|^(-1/2) are <= sqrt(8b), sqrt(8a).
    # v is increasing here, checked on the whole cover.
    vmin = Box(np.minimum(v.l,u.l))
    primitive = (Box(8)/vmin/(Box(sums.dt1)*sums.dt2).sqrt()).sqrt()
    invD = Box.where(close,Box(-primitive.h,primitive.h),1/Box.where(close,S,D))
    if np.any(close & (np.abs(ii-jj)>1)):
        raise ArithmeticError("overlapping nonadjacent spatial cells")
    # S-D = 2 min(x,y)/(S+D), including on the diagonal by continuity.
    smd = Box.where(equal,S-D,2*small/(S+D))
    plus = Box.where(equal,S+sign*D,Box.where(right,S+D,smd))
    minus = Box.where(equal,S-sign*D,Box.where(right,smd,S+D))
    J3 = 2*plus
    J4 = (Box(4)/3)*smd*(2*big+S*D)
    # On a same-cell pair the maximum may be either argument.
    J4 = Box.where(equal,(Box(4)/3)*smd*(S*S+D*S+diff),J4)
    odd = smd/S*invD
    even = 1/S+invD
    # Multiplying a signed smooth term by a cell integral majorant
    # cannot exploit pointwise cancellation. On touching cells the
    # absolute coefficients are combined by triangle inequality below.
    def add(k,a,**kw):
        sums.add(k,a,**kw)
    K2 = al*be*odd
    def A(z1,z3,z4):
        return z1*ind+z3*J3+z4*J4
    def G(f,l):
        return sum(d[f+str(k)][i,None]*shift*d[l+str(k)][None,j] for k,shift in enumerate((1.5,.5)))
    F = G("U","V")
    Fu,Fv = G("dU","V"),G("U","dV")
    base = A(a1,a3,a4)
    sm = base*be-F
    dsm = (A(d1,d3,d4)+v*a4*J3)*be-Fu
    p1,p3,p4 = D0*a1-d1,D0*a3-d3-v*a4,D0*a4-d4
    B = A(p1,p3,p4)*be+Fu-D0*F
    q = D0**2-dD
    q1 = e1-2*D0*d1+q*a1
    q3 = e3-2*D0*d3+q*a3+v*(2*d4+(v1-2*D0)*a4)
    q4 = e4-2*D0*d4+q*a4
    B2 = A(q1,q3,q4)*be-G("ddU","V")+2*D0*Fu-q*F
    # A Ksm = B + M_(a1 b) + a3 v k b.
    # A B has the analogous two pieces with p1,p3 and jump traces.
    add("sm",sm,hs=True,sc=False)
    add("ws",W*sm/V,hs=True,sc=False)
    add("wB",W*B/V,hs=True,sc=False)
    add("iB",B/(W*V),hs=True,sc=False)
    add("iB2",B2/(W*V),hs=True,sc=False)
    add("iK3",v*a3*be*odd/(W*V))
    add("ip3",v*p3*be*odd/(W*V))
    add("K2",K2)
    add("hsm",h*sm,hs=True,sc=False)
    add("h2sm",h**2*sm,hs=True,sc=False)
    add("h2dsm",h**2*dsm,hs=True,sc=False)
    add("h2sc",h**2*v*a3*be*odd)
    add("h2K2",h**2*K2)
    for label,(lo,hi,prop) in props.items():
        for suffix,mask in (("lo",t.l<=lo),("hi",t.h>=hi)):
            add(label+suffix+"sm",sm*mask,hs=True,sc=False)
            add(label+suffix+"K2",K2*mask)
        for suffix,mask in (("L",s.l<=lo),("H",s.h>=hi)):
            add(label+suffix+"sm",sm*mask,hs=True,sc=False)
            add(label+suffix+"K2",K2*mask)
        sums.propagate(label+"prop_sm",prop[i,None]*sm)
        sums.propagate(label+"prop_K2",prop[i,None]*K2)

    # Stable first and second simultaneous derivatives of the odd kernel.
    # For x >> y the difference of the divided slopes must keep a factor y/x.
    dx = Box.where(close,x+y,x-y)
    def slopes(a,b,diag):
        p = (a+b)/(x+y)
        m = Box.where(close,diag,(a-b)/dx)
        mp = Box.where(close,diag-p,2*((y/(x+y))*a-(x/(x+y))*b)/dx)
        return m,p,mp
    # A touching pair spans at most two consecutive cells.
    m,p,mp = slopes(v,u,Box.hull(v1,u1))
    def clip(a,l,h):
        return Box(np.maximum(a.l,l),np.minimum(a.h,h)).valid()
    # On all intervals v_x is enclosed by the global profile bounds.
    m = clip(m,-omega,omega)
    mp = clip(mp,(m-p).l,(m-p).h)
    wx,wy = v*v1,u*u1
    r1 = v1**2+d["n"][i,None]*d["xv2"][i,None]
    r2 = u1**2+d["n"][None,j]*d["xv2"][None,j]
    m2,p2,mp2 = slopes(wx,wy,Box.hull(r1,r2))
    m2 = clip(m2,-21,21)
    mp2 = clip(mp2,(m2-p2).l,(m2-p2).h)
    L = -(m*odd+mp/S)/2
    LL = (.75*m**2-.5*m2)*odd+(.75*mp*(m+p)-.5*mp2)/S
    cc = (da*be+al*db)*odd+al*be*L
    lc = (ea*be+2*da*db+al*eb)*odd+2*(da*be+al*db)*L+al*be*LL
    # J3 and J4 simultaneous derivatives. Eliminate small differences.
    lj3 = p*plus + sign*mp*D
    lj4 = v*J3+2*u*minus
    ds3 = wy*even-.5*u*(p/S+m*invD)
    ds4 = v*u*even+2*wy*minus-u**2*odd
    gg = A(d1,d3,d4)*be+base*db+be*(a3*lj3+a4*lj4)-Fu-Fv
    dk = base*db+be*u*(a3*even+2*a4*minus)-Fv
    dg = (A(d1,d3,d4)*db+be*u*(d3*even+2*d4*minus)
          +base*d["eb"][None,j]+db*u*(a3*even+2*a4*minus)
          +db*(a3*lj3+a4*lj4)+be*(a3*ds3+a4*ds4)
          -G("dU","dV")-G("U","ddV"))
    if np.any(close):
        # On touching pairs invD is an integrated majorant. First collect
        # the whole coefficient of the singularity. Only then add its
        # symmetric norm interval to the regular part. Distributing a
        # variable multiplier over a mixed interval can lose this bound.
        L0 = -mp/(2*S)
        LL0 = (.75*mp*(m+p)-.5*mp2)/S
        ab1 = da*be+al*db
        ab2 = ea*be+2*da*db+al*eb
        cc = Box.where(close, al*be*L0 + (ab1-.5*al*be*m)*odd, cc)
        lc = Box.where(close, 2*ab1*L0+al*be*LL0
                       + (ab2-ab1*m+al*be*(.75*m**2-.5*m2))*odd, lc)
        dreg = base*db+be*u*(a3/S+2*a4*minus)-Fv
        dk = Box.where(close, dreg+(be*u*a3)*invD, dk)
        ds30 = (wy-.5*u*p)/S
        ds40 = v*u/S+2*wy*minus
        reg = (A(d1,d3,d4)*db+be*u*(d3/S+2*d4*minus)
               +base*d["eb"][None,j]+db*u*(a3/S+2*a4*minus)
               +db*(a3*lj3+a4*lj4)+be*(a3*ds30+a4*ds40)
               -G("dU","dV")-G("U","ddV"))
        coeff = (be*u*d3+db*u*a3
                 +be*(a3*(wy-.5*u*m)+a4*(v*u-u**2*smd/S)))
        dg = Box.where(close, reg+coeff*invD, dg)
    for k,weight in (("h",g),("q",g**2)):
        add(k+"K2_W",weight*K2*W)
        add(k+"K2_1",weight*K2)
        add(k+"Ksm_W",weight*sm*W,hs=True)
        add(k+"Ksm_1",weight*sm,hs=True)
        add(k+"c_iW",weight*cc/W)
        add(k+"Gsm_iW",weight*gg/W,hs=True)
    add("qc_W",g**2*cc*W)
    add("qc_1",g**2*cc)
    add("qLc_iW",g**2*lc/W)
    add("qdGsm_iW",g**2*dg/W)
    # Far derivative on |t-s| > s_cut. Use an upper mask.
    sep = abs(t-s)
    far = sep.h > .3
    if np.any(close & far & ((g.h>0)|(h.h>0))):
        raise ArithmeticError("refine touching cells at far derivative cutoff")
    iD3 = invD**3
    # The difference of inverse cubes must also keep its small factor.
    delta3 = odd*(invD**2+invD/S+1/S**2)
    dy = Box.where(right,-delta3,iD3+1/S**3)/2
    dxk = Box.where(right,iD3+1/S**3,-delta3)/2
    for k,weight in (("W",g**2*W),("one",g**2),("iW",g/W)):
        add("dk_"+k,weight*dk)
        add("g1_"+k,weight*al*db*odd)
        add("far_"+k,weight*al*be*u*dy*far)
    add("g1_fwd",h**2*da*be*odd)
    add("far_fwd",h**2*al*be*v*dxk*far)


    # Subtract the Plancherel term before taking absolute values.
    # Let delta=t-s, m=(x-y)/delta, A=alpha(t) beta(s) / sqrt(m)
    # and F=A-loc(s) exp(-lambda |delta|). Then F(0)=0. The
    # apparent inverse cube cancels against F'(0) in the difference.
    loc = d["loc"][None,j]
    near = close | (sep.l < .09)
    asep = Box.where(near,1,sep)
    hh = (-1.5*asep).exp()/asep.sqrt()
    R = K2-hh*loc
    dR = da*be*odd+al*be*v*dxk-sign*(1.5+.5/asep)*hh*loc
    if np.any(near):
        I,J = np.nonzero(near)
        a,b = I+i.start,J+j.start
        left,right_edge = np.minimum(a,b),np.maximum(a,b)
        def span(name):
            # Range over every cell joining the two arguments. Use
            # overlapping dyadic intervals from the two ends.
            tables = d["spans"][name]
            w = right_edge-left+1
            q = np.searchsorted(1<<np.arange(len(tables.l)),w,"right")-1
            return Box.hull(tables[q,left],tables[q,right_edge+1-(1<<q)])
        delta = sep[near]
        m = span("v")
        # dm/dt = integral_0^1 r v'(s+r delta) dr
        dm = span("dv")/2
        z = d["loc"][b]
        direction = -sign[near]
        df = (span("dal")-span("al")*dm/(2*m))*d["be"][b]/m.sqrt()
        slope = df+1.5*direction*z*Box((-1.5*delta).exp().l,1.)
        at_t = ((d["dal"][a]-d["al"][a]*dm/(2*m))*d["be"][b]/m.sqrt()
                +1.5*direction*z*(-1.5*delta).exp())
        nr = direction*delta.sqrt()*slope-d["al"][a]*d["be"][b]/S[near]
        size = (Box(8)/(Box(sums.dt[a])*sums.dt[b]).sqrt()).sqrt()
        # The regular and singular operators add in norm. This is an
        # integrated estimate, not a pointwise bound by the primitive.
        positive = delta.l>0
        point = 1/Box(np.where(positive,delta.l,1.)).sqrt()
        size = np.where(positive,np.minimum(size.h,point.h),size.h)
        ndr = ((at_t-.5*slope)*Box(-size,size)
               -d["dal"][a]*d["be"][b]/S[near]
               +d["al"][a]*d["be"][b]*d["v"][a]/(2*S[near]**3))
        for raw,correction in ((R,nr),(dR,ndr)):
            raw.l[near] = correction.l
            raw.h[near] = correction.h
    add("wR",W*R/V,hs=True)
    add("iAR",(D0*R-dR)/(W*V))


def span_tables(d):
    for name in ("v","dv","al","dal"):
        x = d["v"]*d["v1"] if name=="dv" else d[name]
        l,h = [x.l],[x.h]
        k = 1
        while 2*k<=len(x.l):
            l.append(np.minimum(l[-1],np.roll(l[-1],-k)))
            h.append(np.maximum(h[-1],np.roll(h[-1],-k)))
            k *= 2
        yield name,Box(l,h)


def propagation(d,hi):
    # The exact propagator is exp(-integral W^2). Retain only
    # disjoint inner subintervals of cells ending before the cut.
    t = d["t"]
    widths = np.maximum(0,down(np.minimum(hi,t.l[2:])-t.h[:-2]))
    mass = np.r_[0.,down(widths*(d["W"][1:-1]**2).l)]
    f = np.zeros_like(t.l)
    for k in range(len(mass)-1,-1,-1):
        f[k] = max(0,down(f[k+1]+mass[k]))
    return Box.where(t.l<=hi,(-Box(np.r_[f[1:],0.])).exp(),0)


def integrate(d,gb,limits,block=160,progress=None,comparison=None):
    if gb["v1_min_lb"]<=0:
        raise ArithmeticError("monotonicity not verified")
    d = dict(d,spans=dict(span_tables(d)))
    dt = d["dt"].h
    sums = Sums(dt)
    props = {label:(lo,hi,propagation(d,hi)) for label,(lo,hi) in limits.items()}
    with np.errstate(over="raise",invalid="raise",divide="raise",under="ignore"):
        for i in range(0,len(dt),block):
            for j in range(0,len(dt),block):
                _pair(d,slice(i,min(len(dt),i+block)),slice(j,min(len(dt),j+block)),
                      sums,gb["v1_max_ub"],props)
            if progress:
                progress(min(len(dt),i+block),len(dt),sums.finish())
    return sums.finish(weighted=True,comparison=comparison)


def trace_cost(ivp,d,allowance):
    """B has piecewise H1 outputs. A B includes four delta traces.

    At a join only derivatives of a1 and a4 may jump. In d tau,
    ||W R delta_j|| <= 1/sqrt(2) by integrating the derivative of
    exp(-2 integral W^2). The absolute row cost is in d sigma.
    """
    from part2_real_boxes import profile_jets
    accum = []
    for j in range(1,5):
        x = Box.scalar(ivp["edges_iv"][j])
        left,right = (profile_jets(ivp,k,x) for k in (j-1,j))
        jump1 = left["d1"]-right["d1"]
        jump4 = left["d4"]-right["d4"]
        y = d["x"]
        S = (x+y).sqrt()
        D = abs(x-y).sqrt()
        after = d["branch"].l>=j
        small,big = Box.where(after,x,y),Box.where(after,y,x)
        J4 = (Box(8)/3)*small*(2*big+S*D)/(S+D)
        row = (jump1*after+jump4*J4)*d["be"]/d["W"]
        finite = Box(sum_up((row**2*d["dt"]).h)).sqrt()
        # Bound the infinite input columns also. For x<=4 and y>=1e99,
        # J4<=32 sqrt(y) and beta<=100 y^(-.74). For y<=1e-88
        # J4<=16 y, beta<=100 sqrt(y). Use ds<=4 dlog y.
        if not x.h<=4.0000000001 or max(jump1.mag(),jump4.mag())>1e6:
            raise ArithmeticError("jump exceeds trace envelope")
        tail = 3e10*((Box(1e99).log()*(-24)/100).exp()+Box(1e-88))
        accum.append(float(((finite+tail)/Box(2).sqrt()).h))
    return accum


def complete(ivp,d,gb,integrals,allowance):
    """Combine the block norms including multiplication and trace terms."""
    e = {k:Box(v)+allowance for k,v in integrals.items()}
    w,h = d["W"],d["H"]
    a = d["a1"]*d["be"]
    b = (d["D"]*d["a1"]-d["d1"])*d["be"]
    c = d["d1"]*d["be"]+d["a1"]*d["db"]
    def sup(z):
        return Box(float(np.max(z.valid().mag())))
    # H vanishes on both collars. The two weighted multiplications
    # decay as x or x^(-.36), so the operator allowance covers both.
    m1 = sup(a/w**2)+allowance
    m2 = sup(b/w**2)+allowance
    traces = trace_cost(ivp,d,allowance)
    e["dk_W"] += sup(h**2*a*w)
    e["dk_one"] += sup(h**2*a)
    e["dk_iW"] += sup(h*a/w)
    e["qdGsm_iW"] += sup(h**2*c/w)
    den = (2*Box(gb["gap0_lb"])).sqrt()
    # With the global dissipative gap, both the tail propagation
    # and the omitted part of the test function cost at most 1/den.
    sm = (Box(integrals["prop_sm"])+allowance/den)/den
    k2 = (Box(integrals["prop_K2"])+allowance/den)/den
    terms = {
        "K134_minus_F2_hs_ub":e["sm"],
        "K2_schur_ub":e["K2"],
        "W0_Ksm_W0inv_hs_ub":e["ws"],
        "W0_R2_W0inv_schur_ub":e["wR"],
        "W0inv_A0R2_W0inv_schur_ub":e["iAR"],
        "W0_A0Ksm_W0inv_hs_ub":e["wB"],
        "W0inv_A02Ksm_W0inv_hs_ub":e["iB2"]+m2+e["ip3"]+sum(map(Box,traces)),
        "W0inv_A0K1_W0inv_ub":m1,
        "W0inv_A0K3_W0inv_ub":e["iK3"],
        "H_Ksm_hs_ub":e["hsm"],
        "H2_Ksm_hs_ub":e["h2sm"],
        "H2_dKsm_ub":e["h2dsm"]+e["h2sc"]+sup(h**2*a),
        "H_dKsm_adj_W0_ub":e["dk_iW"],
        "Qlo_Kdef_ub":e["losm"]+e["loK2"],
        "Qhi_Kdef_ub":e["hism"]+e["hiK2"],
        "Kdef_Qlo_ub":e["Lsm"]+e["LK2"],
        "Kdef_Qhi_ub":e["Hsm"]+e["HK2"],
        "Qhi_prop_ub":Box(sm.h)+Box(k2.h),
    }
    result = {k:float(v.valid().h) for k,v in terms.items()}
    result.update(plancherel_lam=1.5,Qhi_prop_split={
        "sm":float(sm.h),"k2":float(k2.h),"functional":"absolute (DESIGN_v6_schur2 §4.4a)"},
        trace_costs=traces,raw={k:float(v.valid().h) for k,v in e.items()})
    return result


def constants(norms,gb,C1,radii,d0,cut):
    """Realize both tent estimates with the same interval tables."""
    r = norms["raw"]
    caps = norms["strips"]
    omega = Box(norms["omega_v"])
    sg = Box(gb["gap0_lb"]).sqrt()
    def df(delta,side):
        d = Box(delta)
        # cosh(u) <= (exp(u)+exp(-u))/2 for u>=0, equality here.
        if not 0 < delta <= d0 <= cut or ((omega*d).exp()+(-omega*d).exp()).h>4:
            raise ValueError("tent split not admissible")
        label = side if side=="fwd" else side[4:]
        a,b,c = caps[delta][side]
        u,_,v = caps[d0][side]
        x,_,y = caps[cut][side]
        near = 4*(1-.5*(-omega*d).exp())*a/d.sqrt()+2*Box(b)+d*c
        middle = 2*(1/d.sqrt()-1/Box(d0).sqrt())*u+2*(Box(d0)-d)*v
        far = 2*(1/Box(d0).sqrt()-1/Box(cut).sqrt())*x+2*(Box(cut)-d0)*y
        return near+middle+far+r["g1_"+label]+r["far_"+label]
    def table(k):
        return {s:r[k+s] for s in ("K2_W","K2_1","Ksm_W","Ksm_1","c_iW","Gsm_iW")}
    ca1,ca2 = table("h"),table("q")
    ca2.update({s:r["q"+s] for s in ("c_1","c_W","Lc_iW","dGsm_iW")})
    ca2.update(dKsm_W=r["dk_W"],dKsm_1=r["dk_one"])
    def g0(c):
        return float(((Box(c["K2_W"])+c["Ksm_W"]+c["c_iW"]+c["Gsm_iW"])/sg
                      +c["K2_1"]+c["Ksm_1"]).h)
    g1,ns,route,fwd = {},{},{},{}
    for delta in radii:
        u = df(delta,"adj_W")+ca2["dKsm_W"]+ca2["dGsm_iW"]+ca2["c_W"]+ca2["Lc_iW"]
        v = df(delta,"adj_one")+ca2["dKsm_1"]+ca2["c_1"]
        g1[delta] = float((u/sg+v).h)
        n = Box(8)/3*Box(delta).sqrt()*caps[delta]["A_W"]/sg
        ns[delta] = float(n.h)
        route[delta] = float((n+C1*(df(delta,"adj_iW")+r["dk_iW"])/sg).h)
        fwd[delta] = float(df(delta,"fwd").h)
    return dict(ca1=ca1,ca2=ca2,g0_1=g0(ca1),g0_2=g0(ca2),
                g1z=float((Box(ca2["c_iW"])/sg).h),G1=g1,NS=ns,route=route,
                dfwd=fwd,K2s_H2=r["h2K2"],A1s={d:caps[d]["A_all"] for d in radii},
                AHs={d:caps[d]["A_H"] for d in radii})


def box_norms(ivp,gb,system,radii,refinement=1,progress=None):
    from part2_real_boxes import interior_boxes, strip_bounds
    from part2_collars import collars
    if not ivp.get("is_c3_zref"):
        raise ValueError("localized C3 profile required")
    d = interior_boxes(ivp,system,refinement)
    omega,strips = strip_bounds(d,gb,radii)
    c = collars(ivp,d,gb,system)
    tb = system["tau_breaks"]
    comparison = {}
    integrals = integrate(d,gb,{"":(tb[0],tb[-1])},progress=progress,comparison=comparison)
    out = complete(ivp,d,gb,integrals,c["operator"])
    if integrals["K2"] != comparison["norm_upper"]:
        raise ArithmeticError("expected the weighted K2 certificate")
    out["K2_comparison"] = comparison
    out.update(collars=c,omega_v=omega,strips=strips,boxes=len(d["t"].l))
    return out
