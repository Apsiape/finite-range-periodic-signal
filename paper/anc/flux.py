"""Appendix B, reduced analogue of Propositions 10.4-10.5. Direct incoming rates on four grid spins; everything scaled by integer constants."""
from fractions import Fraction as F
from itertools import product
from math import prod
cos = (1,0,-1,0)
sin = (0,1,0,-1)
def w(a,b):
    return 2+cos[(a-b)%4]
def d(a,b):
    return -sin[(a-b)%4]
def local(a,b,c):
    return w(a,b)*w(b,c), d(b,a)*w(b,c)+w(a,b)*d(b,c)
for q in (4,2):
    S=range(0,4,4//q)
    states=list(product(S,repeat=2))
    survivors=0
    failures=0
    defect=F(0)
    for x,y in product(range(4),repeat=2):
        p={(a,b):w(x,a)*w(a,b)*w(b,y) for a,b in states}
        t={(a,b):(d(x,a)*w(b,y)+w(x,a)*d(y,b))*w(a,b) for a,b in states}
        z=sum(p.values())
        dz=sum(t.values())
        L={s:F(0) for s in states}
        N=L.copy()
        for s in states:
            for i in (0,1):
                a,c=(x,s[1]) if i==0 else (s[0],y)
                normal=sum(local(a,h,c)[0] for h in S)
                for h in S:
                    r=(h,s[1]) if i==0 else (s[0],h)
                    v,dv=local(a,h,c)
                    rate=F(4*v-dv,normal)
                    assert rate>0
                    L[r]+=p[s]*rate
                    L[s]-=p[s]*rate
                    N[r]+=F(p[s],q)
                    N[s]-=F(p[s],q)
        for s in states:
            err=L[s]/z-F(t[s]*z-p[s]*dz,z*z)
            failures+=int(bool(err))
            survivors+=int(bool(err+N[s]/z))
            defect=max(defect,abs(err))
    print(q,16*q*q,failures,defect,survivors)
    assert bool(failures)==(q==2) and survivors>0
