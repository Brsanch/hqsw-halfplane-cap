"""Uniform majorants for the complement of the finite log-x cover.

Use S=min(1,sqrt(x)), M=max(1,x). The normalized jet tests below
bound the coefficients and their first two time derivatives by
C S M^p, where (name,p) = (1,.38), (3,-.13), (4,-1.13),
(alpha,.87), (beta,-.74). This estimate must also hold between
the two cuts, since the omitted region includes mixed rectangles.

Details of the constant 10^11 in the absolute kernel estimate
-------------------------------------------------------------
Set E(x)=min(x^.25,x^(-.18)), X=max(x,y), r=min(x,y)/X, d=|t-s|,
L=1+1/sqrt(d). The verified transport bounds imply
.25 d <= |log(x/y)| <= 3d, hence sqrt(X)/sqrt(|x-y|)<=2L.
Write Pj(x)=S(x) M(x)^j and B=P_(-.74)(y). The following products
are each <= E(x)E(y), by separating at 1 and ordering x,y:

  P_.38(x) B 1_{x<=y}
  P_(-.13)(x) B sqrt(X) min(1,y/x)
  P_(-1.13)(x) B min(x,y) sqrt(X)
  P_.87(x) B r / sqrt(X).

For example in the last product with x>=y>=1 the quotient by E E
is x^(-.45) y^.44. With x<=y<=1 it is (x/y)^1.25. Factors of
velocity satisfy v(x)<=3x, so x P_(-1.13)<=P_(-.13) and
x P_(-.13)<=P_.87 can be used before these four tests.

For each of the following bounds suppress E(x) E(y) L. The
multiplicative coefficient limits are 10^4 for rows 1,3,4,
10^3 for alpha, 100 for beta, also for two time derivatives.
H<=2, 1/W<=3, W<=2. The net weights are <=12. Every smooth
term has coefficient product <=10^6. J3 and J4 cost 4 and 8
in the second and third products, respectively. The step costs
one. D^2-D' costs at most 104. Thus the regular second step
costs <=12*10^6*(109+4*136+8*109) < 2*10^10. For simultaneous
and source derivatives, let m,p be the difference and sum slopes
of v. Their magnitudes are <=3 and |m-p|<=16r (use the explicit
difference formula for r<=1/2). In units of the corresponding
second and third products the following bounds include L:

                J3      J4
  d_s            9       12
  d_t+d_s       22       24
  d_s(d_t+d_s)  41      100

Indeed d_s J3 = v(y)(1/S_+ + 1/D_-), S_+=sqrt(x+y),
D_-=sqrt(|x-y|). For the mixed derivative use
v'(y) d_s J3 - v(y)(p/S_+ + m/D_-)/2.
For J4 use the formula for ds4 in the integrator, with
v(x)v(y)(1/S_+ + 1/D_-) <= 27 min(x,y) sqrt(X) L,
2v(y)v'(y)(S_+-sign(y-x)D_-) <=36 min(x,y) sqrt(X),
and v(y)^2 k <=36 min(x,y) sqrt(X) L. Summing the product
rule terms in the integrator costs <10^10 after the weights.

For the odd singular kernel k, |k|<=4r L/sqrt(X). For slopes
m2,p2 of v v' use |m2|<=21, |p2|<=9, |m2-p2|<=60r, by the same
difference formula. The two simultaneous derivatives then cost
<=14 and <=172 in units r L/sqrt(X). For d>=.09,
sqrt(X)/D_- <=7. The rationalized inverse-cube difference is
k*(D_-^-2 + 1/(D_- S_+) + S_+^-2). Hence a single time
derivative of k costs <=1300 in units r/sqrt(X), including
the velocity factor. The largest singular source product is
the differentiated regular row p3 times v, bounded by
(2+1+3)*3*10^6 in the last product before the factor 4.
All the singular bounds above cost < 10^10 including weights.

For the convolution, |loc(s)|<=2*10^5 E(y)^2 and
E(y)/E(x)<=exp(.75d). On d>=.09 its exponential absorbs that
ratio and the derivative coefficient 1.5+1/(2d) is <=8.
On d<.09 use the signed subtraction formula in the integrator.
There v(t)/v(s) and its reciprocal are <=exp(.27)<2. The
time secant m_x is between the two velocities and
|partial_t m_x|/m_x<=3. Thus |partial_t F|<=10^7 E(x)E(y)
also along the entire connecting interval (use x/y between
exp(-.27) and exp(.27) in the last product). The derivative
of F/sqrt(d) costs at most 1.5 times this bound times L,
and the smooth 1/S_+ term with its derivative costs <10^7.
These estimates fit in 10^11, also after D and the weights.
The Gaussian part is bounded separately by its L2 tails.
"""
from __future__ import annotations

import numpy as np
from part2_real_boxes import Box, cheb_jet, power, mul, quotient, up


def _far(ivp):
    # z=1/(1+x^2), y=(17z)^b. All operations here are on
    # normalized Taylor series in r=(X-x)/x, through order 5.
    C = Box.scalar
    p,b,tc = [C(ivp[k]) for k in ("p_bar_iv","beta_bar_iv","tct_bar_iv")]
    if p.l<.875 or p.h>.89 or (2*b).l<.375 or b.h>.2:
        raise ValueError("profile exponents outside collar proof")
    z,y = Box(0,1.1e-28),Box(0,1.2e-5)
    # y <= 17^.2 x^(-.375) <= 2 x^(-.375), z <= 1e-20 y for x>=1e14.
    r = 1-z
    h = [Box(1),2*r,r,Box(0),Box(0),Box(0)]
    hz = [Box(0),Box(-2),Box(-1),Box(0),Box(0),Box(0)]
    xx = [Box(1),Box(1)]+[Box(0)]*4
    Y = power(h,-b)
    f = mul(xx,power(h,-p/2))
    dy = [Box(0)]+[y*q for q in Y[1:]]
    g = cheb_jet(ivp["d_panels_iv"][4],y)
    # G' also needs the sixth derivative of G.
    dc = ivp["d_panels_iv"][4]
    g6 = sum(abs(C(v)) for v in dc[6])
    g.append(Box(-g6.h,g6.h)/720)
    def compose(a):
        out = [Box(0)]*6
        for c in reversed(a):
            out = mul(out,dy)
            out[0] += c
        return out
    G = compose(g[:6])
    Gp = compose([j*g[j] for j in range(1,7)])
    T = mul(f,G)
    def prime(series):
        return [j*series[j] for j in range(1,6)]
    V = quotient([tc*q for q in T[:5]],prime(T))
    # At y=z=0 velocity is exactly linear. Differentiate the quotient
    # in the two parameters first, then apply the mean value theorem.
    Ty = mul(f,mul(Gp,Y))
    Z = mul(hz,power(h,-1))
    Tz = mul(Z,[-p*a/2-b*y*c for a,c in zip(T,Ty)])
    def derivative(A):
        return quotient([tc*q-c for q,c in zip(A,mul(prime(A),V))],prime(T))
    vy,vz = derivative(Ty),derivative(Tz)
    # |V_j| <= 2 x^(-.375) (|Vy_j|+1e-20 |Vz_j|) for j>=2.
    residual = [2*(abs(a)+1e-20*abs(c)) for a,c in zip(vy,vz)]
    return T,V,residual


def _infinite(ivp):
    C = Box.scalar
    tc = C(ivp["tct_bar_iv"])
    X = Box(0,1e-88)
    edge = C(ivp["edges_iv"][1])
    f = [q/edge**j for j,q in enumerate(cheb_jet(ivp["d_panels_iv"][0],X/edge))]
    T = [X*f[0]]+[X*f[j]+f[j-1] for j in range(1,6)]
    V = quotient([tc*a for a in T[:5]],[j*T[j] for j in range(1,6)])
    V[0] = tc*f[0]/T[1]
    for far,(theta,vel,res) in enumerate(((T,V,V),_far(ivp))):
        n,v1 = vel[:2]
        if n.l<.25 or n.h>3 or v1.l<.25 or v1.h>3 or theta[1].l<=0:
            raise ArithmeticError("invalid infinite collar transport bounds")
        # The normalized magnitude of x v'' is bounded by this
        # product, before canceling the extra x^(-.375) at infinity.
        xv2 = 2*abs(vel[2])*(1 if far else X)
        if xv2.h>4:
            raise ArithmeticError("velocity curvature")
        r = Box(0,1e-175) if not far else Box(.99,1)
        w1 = C(ivp["bw_iv"])*r*n
        w2 = C(ivp["bw_iv"])*r*n**2+w1*(v1-2*r*n)
        L,Lb = v1/2+w1,v1/2-w1
        m,d = abs(L),n*xv2/2+abs(w2)
        a,b = (2*n.sqrt(),n.sqrt())
        yield "be",b*(1+abs(Lb)+Lb**2+d)
        pref = abs(C(ivp["pref_bar_iv"]))
        for key,fac,terms in [
                ("1",1,[2*res[2],6*res[3],24*res[4]]),
                ("l",pref,[theta[1],2*theta[2],6*theta[3]]),
                ("3",2*pref,[2*theta[2],6*theta[3],24*theta[4]]),
                ("4",pref,[6*theta[3],24*theta[4],120*theta[5]])]:
            a0,a1,a2 = map(abs,terms)
            yield key,fac*a*((1+m+m**2+d)*a0+n*((1+2*m+v1)*a1+n*a2))


def collars(ivp,d,gb,system):
    """Prove an operator-norm allowance for each omitted block.

    With E(x)=min(x^.25,x^(-.18)), the product majorant below
    is C E(x) E(y) (1+|t-s|^(-1/2)). On the omitted set one
    factor is at most the cut value. Integrate the other with
    dt<=4 dlog x for |t-s|>=1 and integrate the singular part
    exactly for |t-s|<=1. Both Schur directions cost at most
    C E_cut (8*(4+1/.18)+4). For absolute propagation the
    test vector has L2 norm <= 1/sqrt(2 gap).
    """
    x = d["x"]
    if x.l[0]>1e-88 or x.h[-1]<1e99 or d["t"].h[0]>-100 or d["t"].l[-1]<70:
        raise ValueError("cut outside collar hypotheses")
    limits = {"1":1e4,"3":1e4,"4":1e4,"l":1000,"be":100}
    if (gb["v1_min_lb"]<.25 or gb["v1_max_ub"]>3 or gb["D2_inf_ub"]>2
        or gb["dD2_dtau_inf_ub"]>100 or gb["gap0_lb"]<.125 or np.max(d["H"].h)>2
        or np.max(d["xv2"].mag())>4 or np.max(d["n"].h)>3 or np.min(d["n"].l)<.25):
        raise ArithmeticError("transport outside collar proof")
    S = Box(np.minimum(1,x.l)).sqrt()
    M = Box(np.maximum(1,x.l),np.maximum(1,x.h))
    maxima = {}
    for k,pow100 in (("1",38),("3",-13),("4",-113),("l",87),("be",-74)):
        keys = (("be","db","eb") if k=="be" else
                ("al","dal","eal") if k=="l" else ("a"+k,"d"+k,"e"+k))
        m = S*(M.log()*pow100/100).exp()
        maxima[k] = float(np.max((Box(np.maximum.reduce([d[q].mag() for q in keys]))/m).h))
    for k,val in _infinite(ivp):
        maxima[k] = max(maxima[k],float(val.valid().mag()))
    for k,b in limits.items():
        if not 0 <= maxima[k]<=b:
            raise ArithmeticError(f"normalized jet {k} exceeds envelope: {maxima[k]}")
    if (np.max(np.abs(system["centers"]))>18 or float(system["sig_g"])!=1.5
        or any(np.max(np.abs(system["C_"+k]))>1e8 for k in ("u","v"))
        or len(system["centers"])!=25):
        raise ValueError("Gaussian dictionary outside tail proof")
    # U,V and derivatives up to order two are bounded by
    # 1e11 exp(-dist(t,[-18,18])^2/9), by absorbing the degree-2
    # factor into half the exponent. At |t|>=70 one L2 tail is
    # <1e-110 by Mills, so every omitted Gaussian product costs
    # <1e-90 in HS even after weighting.
    edge = max(float((Box(x.l[0]).sqrt().sqrt()).h),
               float((Box(x.h[-1]).log()*(-18)/100).exp().h))
    return dict(normalized_jets=maxima,edge=edge,
                operator=float((Box(1e11)*edge*81+1e-90).h))
