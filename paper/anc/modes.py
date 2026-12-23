"""Appendix B, reduced analogue of Propositions 10.4-10.5. Second method: extract Laurent coefficients before differentiating. No rate enumeration."""
from fractions import Fraction as F
from itertools import product
# W scaled to 4+z+1/z. Terms in four angles (left,1,2,right).
root=(1,1j,-1,-1j)
def evaluate(fields, keep, index, pins, stride, derivative=()):
    # exact Gaussian integer arithmetic as pairs, i**k
    real=imag=0
    for modes,amp in fields:
        if any(modes[j]%stride for j in index): continue
        k=sum(a*b for a,b in zip(modes,pins))
        if derivative:
            amp*=sum(modes[j] for j in derivative)
            k+=1
        if k%2: imag+=amp*(-1 if k%4==3 else 1)
        else: real+=amp*(-1 if k%4==2 else 1)
    assert imag==0
    return real
def expand(edges):
    z=[]
    for row in product((-1,0,1),repeat=len(edges)):
        a=[0]*4
        m=1
        for e,f in zip(edges,row):
            a[e]+=f
            a[e+1]-=f
            m*=4 if f==0 else 1
        z.append((a,m))
    return z
full=expand([0,1,2])
pairs={i:expand([i-1,i]) for i in (1,2)}
for q in (4,2):
    fails=reset=n=0
    maximum=F(0)
    for pins in product(range(4),range(0,4,4//q),range(0,4,4//q),range(4)):
        n+=1
        def val(index=(),diff=(),fields=full):
            return evaluate(fields,None,index,pins,q,diff)
        P=val()
        Z=q*q*val((1,2))
        dot=F(val((),(0,3))*Z-P*q*q*val((1,2),(0,3)),Z*Z)
        # The incoming mass from a derivative refresh is -partial_i P.
        # Its loss term corrects for aliases in the proposed total rate.
        direct=F(0)
        noise=F(0)
        for i in (1,2):
            direct+=F(-val((),(i,))+P*F(val((i,),(i,),pairs[i]),val((i,),(),pairs[i])),Z)
            noise+=F(val((i,))-P,Z)
        fails+=int(dot!=direct)
        reset+=int(dot!=direct+noise)
        maximum=max(maximum,abs(direct-dot))
    print(q,n,fails,maximum,reset)
    assert bool(fails)==(q==2) and reset>0
