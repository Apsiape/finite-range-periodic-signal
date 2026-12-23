"""Sections 8-9, equation (20). Two exact solvers share the rate construction.
They include the derivative in the target, unlike the final step in Proposition 9.4.
The code uses a,b,A,B for a_X,a_Y,A_X,A_Y and groups 0,1,2,3 for 0,X,Y,XY.
"""
from fractions import Fraction as F
from itertools import product
import sys
mode=sys.argv[1] if len(sys.argv)>=2 else "invalid"
assert mode in ("coeff","values")
# Largest matrix is 16 by 16. No torus allocations.
q=4
a,b=F(500),F(1)
A,B=F(10000),F(20)
s=F(1,10**(8 if '--stress' in sys.argv else 12))
r=s*s
chi=F(1,10**6)
tau=F(1,10**30)
speed=F(1,10**30)
off=4
sites=list(range(16))
def det(M):
    (a,b,c),(d,e,f),(g,h,i)=M
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
def linear(cols,y):
    if mode=="coeff":  # Cramer's rule
        den=det(cols)
        return [det(cols[:i]+[y]+cols[i+1:])/den for i in range(3)]
    # Interpolate using values and Gaussian elimination
    m=[list(row) for row in zip(*cols,y)]
    for i in range(3):
        pivot=next(j for j in range(i,3) if m[j][i])
        m[i],m[pivot]=m[pivot],m[i]
        m[i]=[F(v,m[i][i]) for v in m[i]]
        for j in range(3):
            if j!=i:
                m[j]=[v-m[j][i]*w for v,w in zip(m[j],m[i])]
    return [row[3] for row in m]
def abc(e):
    return (F(1),F(e),F(e)**2)
def dot(u,v):
    return sum(i*j for i,j in zip(u,v))
def mult(k,v):
    return [k*i for i in v]
def minus(u,v):
    return [x-y for x,y in zip(u,v)]
def plus(u,v):
    return [x+y for x,y in zip(u,v)]
def total(m):
    return [sum(c) for c in zip(*m)]
def density(i,j,e):
    # Physical values, in quarter turns. Directional derivative of incident weights.
    z=[(1,0),(0,1),(-1,0),(0,-1)]
    def factor(h,t,level):
        if t==off: return level,F(0)
        X,Y=z[h]
        U,V=z[t]
        return level*(2+X*U+Y*V)/2,level*(X*V-Y*U)/2
    p=[];d=[]
    for g,h in product(range(4),range(4)):
        x,dx=factor(h,i,A) if g&1 else (a,F(0))
        y,dy=factor(h,j,B) if g&2 else (b,F(0))
        x+=e*(r if g&1 else 1)
        y+=e*(s if g&2 else 1)
        p.append(x*y/q)
        d.append((dx*y+x*dy)/q)
    return p,d
def polynomial(i,j):
    p=[];d=[]
    def entry(h,i,u,w,c):
        if not c:return (u,F(1),F(0))
        if i==4:return (w,r if u==a else s,F(0))
        return (w*(2+(1,0,-1,0)[(h-i)%4])/2,r if u==a else s,
                w*(0,-1,0,1)[(h-i)%4]/2)
    for g,h in product(range(4),range(4)):
        x,t,dx=entry(h,i,a,A,g&1)
        y,u,dy=entry(h,j,b,B,g&2)
        p.append([x*y/q,(x*u+y*t)/q,t*u/q])
        d.append([(x*dy+y*dx)/q,(t*dy+u*dx)/q,F(0)])
    return p,d
def make(i,j):
    rho=[(1,r,s,r*s)[k//q]/(q*(1+r)*(1+s)) for k in sites]
    if mode=="coeff":
        p,d=polynomial(i,j)
        Z=total(p)
        targets=[minus([0,p[k][0]-rho[k]*Z[0],p[k][1]-rho[k]*Z[1]],mult(speed,d[k])) for k in sites]
        xx=[p[h+4][0]*q/b for h in range(q)]
        yy=[p[h+8][0]*q/a for h in range(q)]
        atb=[dot(p[k],abc(-b)) for k in sites]
    else:
        samples=[F(0),F(1),F(3)]
        P,D=zip(*(density(i,j,t) for t in samples))
        p=list(zip(*P))
        targets=[[t*(P[l][k]-rho[k]*sum(P[l]))-speed*D[l][k] for l,t in enumerate(samples)] for k in sites]
        xx=[q*v/b for v in P[0][4:8]]
        yy=[q*v/a for v in P[0][8:12]]
        atb=density(i,j,-b)[0]
    x,y,z=sum(xx)/q,sum(yy)/q,dot(xx,yy)/q
    V=chi*z/2
    # The last test is an optional extra for this example, beyond (22).
    assert z<a*x and chi*z<b*y and chi*max(yy)<y and chi*z/y<min(xx)
    pg=[total(p[h:h+q]) for h in range(0,16,q)]
    Q=[[F(0) for _ in sites] for _ in sites]
    for k in range(q,16):
        g,h=divmod(k,q)
        if g==1:fixed,amount=3,b*rho[k]*sum(atb)/(2*sum(atb[12:]))
        elif g==2:fixed,amount=1,V*yy[h]/(x*y*q)
        else:fixed,amount=2,chi*xx[h]*yy[h]/(y*q)
        unk=[l for l in range(4) if l not in (g,fixed)]
        rhs=minus(targets[k],mult(amount,pg[fixed]))
        rhs=minus(rhs,mult(tau,minus(pg[g],p[k])))
        u,v,diag=linear([pg[unk[0]],pg[unk[1]],p[k]],rhs)
        for l in sites:
            Q[k][l]=diag if k==l else {fixed:amount,unk[0]:u,unk[1]:v,g:tau}[l//q]
    for l in sites:
        if l<q:
            for k in range(q):
                if k!=l:Q[k][l]=tau
            Q[l][l]=-sum(row[l] for row in Q)
        else:
            u=-sum(row[l] for row in Q)/q
            for k in range(q):Q[k][l]=u
    assert all(sum(c)==0 for c in zip(*Q))
    if mode=="coeff":
        # Compare with explicitly evaluated fluxes at four points, enough even for cubic.
        for e in (F(0),F(1,100),F(5),F(11)):
            pp,dd=density(i,j,e)
            for k in sites:
                assert dot(Q[k],pp)+e*(rho[k]*sum(pp)-pp[k])==-speed*dd[k]
    else:
        # Check every polynomial coefficient independently, including the cubic.
        pp,dd=polynomial(i,j)
        for k in sites:
            for degree in range(4):
                flux=dot(Q[k],[v[degree] for v in pp])+speed*dd[k][degree] if degree<3 else 0
                if degree:flux+=rho[k]*sum(v[degree-1] for v in pp)-pp[k][degree-1]
                assert flux==0
    return Q
n=0;smallest=None;largest=0;bad=0
for i,j in product(range(5),repeat=2):
    Q=make(i,j)
    n+=1
    bad+=sum(Q[k][l]<=0 for k in sites for l in sites if k!=l)
    t=min(Q[k][l] for k in sites for l in sites if k!=l)
    smallest=t if smallest is None else min(t,smallest)
    largest=max(largest,max(-Q[k][k] for k in sites))
    if '--dump' in sys.argv:
        for row in Q: print(*row)
print(n,'tables,',n*16*15,'off-diagonals,',bad,'nonpositive, minimum',smallest)
assert bool(bad)==('--stress' in sys.argv)
print('maximum exit rate between',largest//1,'and',largest//1+1)




