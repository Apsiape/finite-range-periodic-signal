"""Lemmas 5.2, 5.3 and 7.2, reduced tests. Compare a compressed, two-component transfer calculation with a kernel calculation."""
from fractions import Fraction as F
from itertools import product
# Fourier weights b_j=t^(j^2), projected to [-2,2]^2. Include all +/-1 intermediate modes.
t=F(4,5)
m=2
modes=list(product(range(-m,m+1),repeat=2))
assert len(modes)**2==625
def b(p):
    return t**sum(x*x for x in p)
def step(p,axis,d):
    return tuple(x+(d if k==axis else 0) for k,x in enumerate(p))
def terms(p):
    for i,k in enumerate((2,-3)):
        for a in (1,-1): yield step(p,i,a),F(k,2),a
def square(p,q,sine,cut):
    # B + C K^{-1} C^*. Separate B's true intermediate modes from C's.
    z=0
    for v,c,a in terms(p):
        for w,d,u in terms(q):
            if v!=w: continue
            weight=c*d*(a*u if sine else 1)
            z+=weight*(b(p)+b(q)-2*b(v))
            if not cut or v in modes:
                z+=weight*(b(v)-b(p))*(b(v)-b(q))/b(v)
    return z
def kernel(p,q,sine):
    # Closed spatial expression, expanded in Fourier coefficients.
    ret=0
    for i,c in enumerate((2,-3)):
        for j in (-1,1):
            k=step(p,i,j)
            if p==q:ret+=F(c*c,4)*(1/t**2-1)*b(k)
            if q==step(p,i,2*j):
                ret+=F(c*c,4)*(t**2-1)*b(k)*(-1 if sine else 1)
    return ret
for sine in (False,True):
    negative=0
    for p,q in product(modes,repeat=2):
        v=square(p,q,sine,False)
        h=kernel(p,q,sine)
        assert v==h
        compressed=square(p,q,sine,True)
        # Here each excluded intermediate touches just one retained mode.
        if p!=q:assert compressed==h
        else:
            assert compressed<=h
            negative+=int(compressed<h)
    print('sine' if sine else 'cosine',len(modes)**2,'equalities,',negative,'strict compressed diagonals')
# Check the support and reversal used by the reflection argument by two tests.
count=0
for n in range(10,61):
    for offset in range(3,n-2):
        # Plane indices in [0,2n). The two cuts lie after offset+1 and after offset+1+n.
        left={j%(2*n) for j in range(offset+2-n,offset+2)}
        reflect=lambda i:(2*(offset+1)+1-i)%(2*n)
        assert set(range(4))<=left
        assert {reflect(i) for i in left}==set(range(2*n))-left
        assert [reflect(i) for i in range(4)]==list(range(2*offset+3,2*offset-1,-1))
        # Independent support check by graph deletion and reversal of crossed edges.
        broken={tuple(sorted((k,(k+1)%(2*n)))) for k in range(2*n) if reflect(k)==(k+1)%(2*n)}
        assert len(broken)==2
        stack=[0]; reach=set()
        while stack:
            i=stack.pop()
            if i in reach:continue
            reach.add(i)
            for j in ((i-1)%(2*n),(i+1)%(2*n)):
                if tuple(sorted((i,j))) not in broken:stack.append(j)
        assert reach==left
        assert all(reflect((i+1)%(2*n))%2==i%2 for i in range(2*n))
        count+=1
print(count,'torus reflections')
