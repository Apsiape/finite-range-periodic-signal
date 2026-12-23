"""Finite rule of Appendix A in unexpanded form, and exact reduced tests.
Run python -I -B rule.py. The test never allocates the theorem's alphabet.
All scalars must be rationals or elements of an exactly ordered real field.
An exact positive-square-root operation on the dyadic cosines is an input
to the general grid formula. For q=4 the tests need only Fraction.
The code uses a,b,A,B for a_X,a_Y,A_X,A_Y and groups 0,1,2,3 for 0,X,Y,XY.
"""
from fractions import Fraction as F
from itertools import product, count

V = tuple(product(range(2), repeat=3))
edges = tuple(tuple((v, v ^ (1 << axis)) for v in range(8)
                    if not v & (1 << axis)) for axis in range(3))


def majority(c, east, north):
    return int(c + east + north >= 2)


def band(x, y):
    level, low, bit = x + y, 2, 0
    if level < low:
        return 0
    while level >= low * low:
        low, bit = low * low, 1 - bit
    return bit


def registers(c, family):
    """External reads (displacement, register), centre reflected to corner 0."""
    offset = tuple(j ^ family for j in c)
    for v in V[1:]:
        delta = tuple((1 - 2*t)*i for t, i in zip(offset, v))
        yield delta, tuple(i ^ j for i, j in zip(c, v))


def constants():
    L = 1 << 16384
    m, q = 3*L + 2, 8*L
    eta, G = F(1, (1 + m)**40), 1 << 168
    xi = eta / (8*(G + 1))
    B = 32 / xi
    a = 2 * B * (G + 1)
    A = 32*a / xi
    return L, m, q, eta, a, F(1), A, B, xi/32


def grid(q, sqrt):
    """cos,sin of 2*pi*j/q. sqrt must return the positive algebraic root."""
    assert q >= 4 and q & (q - 1) == 0
    c, s, order = F(0), F(1), 4
    while order < q:
        c, s = sqrt((1 + c)/2), sqrt((1 - c)/2)
        order *= 2
    a, b = F(1), F(0)
    for _ in range(q):
        yield a, b
        a, b = a*c-b*s, a*s+b*c


def cube(theta, trig, L, m, eta):
    """Value and derivative in vertex zero. Product rule works even at zeros."""
    q, t = len(trig), F(4095, 4096)

    def factors(pairs, degree, ratio):
        val, der = F(1), F(0)
        for u, v in pairs:
            k, dk = F(1), F(0)
            for j in range(1, degree + 1):
                co, si = trig[(j*(theta[u] - theta[v])) % q]
                z = 2 * ratio**(j*j)
                k += z*co
                if u == 0:
                    dk -= j*z*si
            val, der = val*k, der*k + val*dk
        return val, der
    w, dw = factors(sum(edges, ()), L, t)
    for pairs in edges:
        j, dj = factors(pairs, m, F(1))
        w, dw = w + eta*j, dw + eta*dj
    return w, dw


def data(pins, level, trig, L, m, eta):
    q = len(trig)
    if pins is None:
        return ((level, F(0)),)*q
    return tuple(tuple(level*u for u in cube((h,)+pins, trig, L, m, eta))
                 for h in range(q))


def inputs(read, c, family):
    """read(delta, register) returns the projected pair (group, grid index)."""
    neighbours = [read(d, k) for d, k in registers(c, family)]
    return (tuple(h for g, h in neighbours)
            if all(g & (1 << family) for g, h in neighbours) else None)


def neighbourhoods(q):
    def pins():
        yield None
        for i in range(q**7):
            yield tuple((i // q**j) % q for j in range(7))
    for left in pins():
        for right in pins():
            yield left, right


def solve(cols, target):
    rows = [list(row) for row in zip(*cols, target)]
    for j in range(3):
        pivot = next((i for i in range(j, 3) if rows[i][j] != 0), None)
        if pivot is None:
            raise ZeroDivisionError
        rows[j], rows[pivot] = rows[pivot], rows[j]
        rows[j] = [u/rows[j][j] for u in rows[j]]
        for i in range(3):
            if i != j:
                rows[i] = [x-rows[i][j]*y for x, y in zip(rows[i], rows[j])]
    return tuple(row[-1] for row in rows)


def moments(xd, yd):
    q = len(xd)
    return (sum(u for u, _ in xd)/q, sum(v for v, _ in yd)/q,
            sum(u*v for (u, _), (v, _) in zip(xd, yd))/q)


def conditional(xd, yd, a, b, s, e):
    r, q = s*s, len(xd)
    p, dp = [], []
    for g in range(4):
        for (x, dx), (y, dy) in zip(xd, yd):
            u, du = (x+r*e, dx) if g & 1 else (a+e, F(0))
            v, dv = (y+s*e, dy) if g & 2 else (b+e, F(0))
            p.append(u*v/q)
            dp.append((du*v+u*dv)/q)
    return p, dp


def reset(q, s):
    k = s.denominator
    assert s.numerator == 1
    multiplicity = [n for n in (k**3, k, k*k, 1) for _ in range(q)]
    total = sum(multiplicity)
    return multiplicity, [F(n, total) for n in multiplicity]


def matrices(xd, yd, a, b, chi, s, tau):
    """Interpolate at 0,1,2. The left inverse uses just the 0,X,XY sums."""
    q = len(xd)
    I = range(4*q)
    _, rho = reset(q, s)
    x, y, z = moments(xd, yd)
    p, dp = zip(*(conditional(xd, yd, a, b, s, F(e)) for e in range(3)))
    at, _ = conditional(xd, yd, a, b, s, -b)
    Z = [sum(v) for v in p]
    P = [[sum(v[g*q:(g+1)*q]) for v in p] for g in range(4)]
    Q = [[F(0) for _ in I] for _ in I]
    H = [[F(0) for _ in I] for _ in I]
    for i in range(q, 4*q):
        g, h = divmod(i, q)
        if g == 1:
            fixed, j, k = 3, 0, 2
            rate = b*rho[i]*sum(at)/(2*sum(at[3*q:]))
        elif g == 2:
            fixed, j, k = 1, 0, 3
            rate = chi*z*yd[h][0]/(2*q*x*y)
        else:
            fixed, j, k = 2, 0, 1
            rate = chi*xd[h][0]*yd[h][0]/(q*y)
        rhs = [e*(p[e][i]-rho[i]*Z[e])-rate*P[fixed][e]
               - tau*(P[g][e]-p[e][i]) for e in range(3)]
        u, v, loss = solve([P[j], P[k], [-row[i] for row in p]], rhs)
        for col in I:
            Q[i][col] = -loss if col == i else {g:tau, fixed:rate, j:u, k:v}[col//q]
    for col in I:
        if col < q:
            for i in range(q):
                Q[i][col] = tau
            Q[col][col] -= sum(row[col] for row in Q)
        else:
            rem = -sum(row[col] for row in Q)
            for i in range(q):
                Q[i][col] = rem/q
    # P_selected = (group sums) times [p(0),p(1),p(2)].
    # Invert this matrix once per selected source group.
    selected = (0, 1, 3)
    for g in selected:
        coeff = solve(list(zip(*(P[j] for j in selected))),
                      [F(int(j == g)) for j in selected])
        for i in I:
            h = sum(row[i]*u for row, u in zip(dp, coeff))
            for col in range(g*q, (g+1)*q):
                H[i][col] = h
    return Q, H


def dyadics():
    for power in count(1):
        yield F(1, 1 << power)


def choose(all_data, a, b, q):
    """all_data() streams every pair of central functions; no reset input."""
    def sufficient(t, xd, yd):
        x, y, z = moments(xd, yd)
        return t*z < b*y and t*max(v for v, _ in yd) < y and z < a*x
    chi = next(t for t in dyadics() if all(sufficient(t, *d) for d in all_data()))

    def bounds(s, tau):
        least, biggest = None, F(0)
        try:
            for xd, yd in all_data():
                Q, H = matrices(xd, yd, a, b, chi, s, tau)
                for i, j in product(range(4*q), repeat=2):
                    if i == j or (not tau and i//q == j//q):
                        continue
                    u = Q[i][j]
                    if u <= 0:
                        return None
                    least = u if least is None else min(u, least)
                    biggest = max(biggest, abs(H[i][j]))
        except ZeroDivisionError:
            return None
        return least/(1+biggest)

    s = next(t for t in dyadics() if bounds(t, F(0)) is not None)
    upper = s * reset(q, s)[1][q]
    for tau in dyadics():
        if tau < upper:
            bound = bounds(s, tau)
            if bound is not None:
                break
    omega = next(t for t in dyadics() if t < bound)
    gamma = F(1)
    for d in all_data():
        Q, H = matrices(*d, a, b, chi, s, tau)
        gamma = max(gamma, max(1 - Q[i][i] + omega*H[i][i] for i in range(4*q)))
    return chi, s, tau, omega, gamma


def table(xd, yd, a, b, choices):
    chi, s, tau, omega, gamma = choices
    Q, H = matrices(xd, yd, a, b, chi, s, tau)
    return [[u-omega*v for u, v in zip(row, h)] for row, h in zip(Q, H)]


def lifted_column(Q, source, choices):
    """(projected target, number of copies, rate per copy) at the selected register.
    Uniformize at gamma, retaining the source copy on a null attempt.
    The physical rate is 8*gamma, with uniform choice among V.
    """
    q = len(Q)//4
    copies, _ = reset(q, choices[1])
    for i, n in enumerate(copies):
        if i != source:
            yield i, n, Q[i][source]/n


def specification(sqrt):
    """Mathematical generator, expressed over an exactly ordered radical field.
    A size guard prevents expansion of the full grid and rate matrices.
    """
    L, m, q, eta, a, b, A, B, eps0 = constants()
    if (4*q)**2 * 16 > 900_000_000:
        raise MemoryError("use the unexpanded specification in Appendix A")
    trig = tuple(grid(q, sqrt))

    def pair(left, right):
        return data(left, A, trig, L, m, eta), data(right, B, trig, L, m, eta)

    def all_data():
        for case in neighbourhoods(q):
            yield pair(*case)
    choices = choose(all_data, a, b, q)

    def transition(c, read, source):
        d = pair(inputs(read, c, 0), inputs(read, c, 1))
        return lifted_column(table(*d, a, b, choices), source, choices)
    return choices, eps0, transition

def verify(Q, d, a, b, choices):
    q = len(Q)//4
    chi, s, tau, omega, gamma = choices
    _, rho = reset(q, s)
    for col in zip(*Q):
        if sum(col) != 0:
            return False
    # Four evaluations determine a cubic. None are interpolation nodes.
    for e in (F(1, 5), F(3, 7), F(4), F(9)):
        p, dp = conditional(*d, a, b, s, e)
        for i, row in enumerate(Q):
            flux = sum(u*v for u, v in zip(row, p)) + e*(rho[i]*sum(p)-p[i])
            if flux != -omega*dp[i]:
                return False
    for i, j in product(range(4*q), repeat=2):
        if (i != j and Q[i][j] <= 0) or (i == j and -Q[i][i] >= gamma):
            return False
    return True


def test():
    for bits in product(range(2), repeat=3):
        assert majority(*bits) == sorted(bits)[1]
    for j in range(5):
        lo, hi = 2**(2**j), 2**(2**(j+1))
        assert band(lo, 0) == band(0, hi-1) == j % 2
    for c, family in product(V, (0, 1)):
        shown = set(registers(c, family)) | {((0, 0, 0), c)}
        anchor = tuple(-(u ^ family) for u in c)
        actual = {(tuple(z+w for z, w in zip(anchor, v)),
                   tuple(j ^ family for j in v)) for v in V}
        assert shown == actual
        for d, k in shown:
            assert tuple((v-u) % 2 for u, v in zip(d, k)) == c
    print("8 votes, 5 band boundaries, 16 incident cubes verified")
    L, m, q, eta, a, b, A, B, eps0 = constants()
    assert q > 2*m+1 and L//4096 > 174 + 40*(m+1).bit_length()
    assert 35-16*16384 < -196608-11
    assert F(1, 2)*(F(4096, 4095)**2-F(4095, 4096)**2) < F(1, 1200)
    # Corollary A.4. Compare powers of two without expanding the alphabet.
    assert (1 << 1584) < 3**1000 < (1 << 1585)
    assert q == 1 << 16387 and q**8 == 1 << 131096
    assert a/A == eps0 and (1 << 655599)*eps0 < 1 < (1 << 655600)*eps0
    print("cutoff and scale inequalities verified without expanding the grid")
    trig = tuple(grid(4, None))
    assert trig == ((1, 0), (0, 1), (-1, 0), (0, -1))
    assert len(set(sum(edges, ()))) == 12
    t = F(4095, 4096)
    # Degree one on the edges, degree one Dirichlet correction.
    for k, (co, si) in enumerate(trig):
        v, dv = cube((k, 0, 0, 0, 0, 0, 0, 0), trig, 1, 1, F(1, 20))
        assert v == (1+2*t*co)**3*(1+2*t)**9 + F(81, 20)*(1+2*co)
        assert dv == -6*t*si*(1+2*t*co)**2*(1+2*t)**9-F(162, 20)*si
    q, a, b = 4, F(500), F(1)

    def fixture(index, scale):
        if index == 4:
            return ((F(scale), F(0)),)*4
        return tuple((scale*(1+co/2), -scale*si/2)
                     for co, si in (trig[(h-index)%4] for h in range(4)))

    def all_data():
        for i, j in product(range(5), repeat=2):
            yield fixture(i, 10000), fixture(j, 20)
    choices = choose(all_data, a, b, q)
    passed = rejected = 0
    for d in all_data():
        Q = table(*d, a, b, choices)
        assert verify(Q, d, a, b, choices)
        for j in range(16):
            assert sum(n*v for _, n, v in lifted_column(Q, j, choices)) == -Q[j][j]
        passed += 1
        Q[1][0] += 1
        Q[0][0] -= 1
        assert not verify(Q, d, a, b, choices)
        rejected += 1
    print("4 cube evaluations,", passed, "valid tables,", rejected, "alterations rejected")


if __name__ == "__main__":
    test()
