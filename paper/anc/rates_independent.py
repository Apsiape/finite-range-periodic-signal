"""Exact plaquette test of Sections 8-9, especially Proposition 9.4 and (20).

Here each 'cube' is a square
plaquette of four sites; the site's X-plaquette weight is
    W_X = 1 + (1/5)[cos(h-t1) + cos(t1-t2) + cos(t2-t3) + cos(t3-h)]
and its Y-plaquette weight is
    W_Y = 1 + (1/7)[cos(h-u1) + cos(u1-u2) + cos(u2-u3) + cos(u3-h)] + (1/9) cos(h-u2+u1-u3)
(per-leg degree one; q = 4 grid, so sin and cos are rational on the grid).
x_h = A W_X if the three other X flags are on, else A; y_h likewise with B, W_Y.

Construction in Lemmas 9.1-9.3 and Proposition 9.4:
  * row X: k_{X,XY} fixed by the e=-b prescription of Lemma 9.2; solve k_{X,0}, k_{X,Y}, l_X
    with within-group rate tau included (Lemma 9.3);
  * row Y: k_{Y,X} fixed at the table value V y_h/(q x y); solve k_{Y,0}, k_{Y,XY}, l_Y;
  * row XY: k_{XY,Y} fixed at chi x_h y_h/(q y); solve k_{XY,0}, k_{XY,X}, l_XY;
  * exits to 0 uniform over the 0 angles; 0 states: rates k_{.,0} out, tau internal;
  * rotation: Q = Q0 - omega (dU) J with J = (U^T U)^{-1} U^T.
Checks (exact rationals): zero column sums, (Q + e N) p(e) = -omega d_h p(e) as a
polynomial identity in e (all coefficients, degree 0..3), every off-diagonal > 0.
The code uses a,b,A,B for a_X,a_Y,A_X,A_Y and groups 0,1,2,3 for 0,X,Y,XY.
"""
from fractions import Fraction as Fr
from itertools import product
import sys

q = 4
COS = (1, 0, -1, 0)
SIN = (0, 1, 0, -1)
a, b, A, B = Fr(200), Fr(1), Fr(5000), Fr(30)
s = Fr(1, 10 ** int(sys.argv[1])) if len(sys.argv) > 1 else Fr(1, 10 ** 10)
r = s * s
tau = Fr(1, 10 ** 30)


def c(k):
    return COS[k % 4]


def sn(k):
    return SIN[k % 4]


def wx(h, t1, t2, t3):
    val = 1 + Fr(1, 5) * (c(h - t1) + c(t1 - t2) + c(t2 - t3) + c(t3 - h))
    der = Fr(1, 5) * (-sn(h - t1) + sn(t3 - h))
    return val, der


def wy(h, u1, u2, u3):
    val = 1 + Fr(1, 7) * (c(h - u1) + c(u1 - u2) + c(u2 - u3) + c(u3 - h)) + Fr(1, 9) * c(h - u2 + u1 - u3)
    der = Fr(1, 7) * (-sn(h - u1) + sn(u3 - h)) - Fr(1, 9) * sn(h - u2 + u1 - u3)
    return val, der


def variants(level, w):
    out = {(tuple([level] * q), tuple([Fr(0)] * q))}
    for t in product(range(q), repeat=3):
        vals, ders = zip(*(w(h, *t) for h in range(q)))
        out.add((tuple(level * v for v in vals), tuple(level * d for d in ders)))
    return sorted(out)


XV = variants(A, wx)
YV = variants(B, wy)
maxW = max(max(v) for v, _ in YV) / B
assert a > B * max(1, maxW)
print(len(XV), "distinct x-functions,", len(YV), "distinct y-functions; s =", s)


def pmul(p, qq):
    out = [Fr(0)] * (len(p) + len(qq) - 1)
    for i, u in enumerate(p):
        for j, v in enumerate(qq):
            out[i + j] += u * v
    return out


def padd(*ps):
    n = max(len(p) for p in ps)
    return [sum((p[i] if i < len(p) else 0) for p in ps) for i in range(n)]


def pscale(k, p):
    return [k * u for u in p]


def pat(p, e):
    return sum(u * e ** i for i, u in enumerate(p))


def solve3(cols, rhs):
    """Solve sum_j x_j cols[j] = rhs for polynomials of degree <= 2 (3 coefficient eqs)."""
    M = [[(cols[j] + [0, 0, 0])[i] for j in range(3)] + [(rhs + [0, 0, 0, 0])[i]] for i in range(3)]
    assert all(u == 0 for u in (rhs + [0, 0, 0, 0])[3:]), "rhs degree > 2"
    for i in range(3):
        piv = next(k for k in range(i, 3) if M[k][i] != 0)
        M[i], M[piv] = M[piv], M[i]
        M[i] = [u / M[i][i] for u in M[i]]
        for k in range(3):
            if k != i:
                M[k] = [u - M[k][i] * v for u, v in zip(M[k], M[i])]
    return [M[i][3] for i in range(3)]


# choose chi over the whole finite list (the three inequalities of Lemma 9.2)
chi = Fr(1, 2)
for (xv, _), (yv, _) in product(XV, YV):
    x, y, z = sum(xv) / q, sum(yv) / q, sum(u * v for u, v in zip(xv, yv)) / q
    assert z < a * x
    while not (chi * z < b * y and chi * z / y < min(xv) and chi * max(yv) < y):
        chi /= 2
print("chi =", chi)

worst_off = None
worst_exit = None
limit_err = Fr(0)
results = []
for (xv, xd), (yv, yd) in product(XV, YV):
    x, y, z = sum(xv) / q, sum(yv) / q, sum(u * v for u, v in zip(xv, yv)) / q
    V, R = chi * z / 2, (1 - chi) * z
    u_, v_ = [a, Fr(1)], [b, Fr(1)]
    # p(e) per state (g,h): polynomial coefficient lists, and derivative d/dh
    p, dp = {}, {}
    for h in range(q):
        Xp, Yp = [xv[h], r], [yv[h], s]
        p[(0, h)] = pscale(Fr(1, q), pmul(u_, v_))
        p[(1, h)] = pscale(Fr(1, q), pmul(v_, Xp))
        p[(2, h)] = pscale(Fr(1, q), pmul(u_, Yp))
        p[(3, h)] = pscale(Fr(1, q), pmul(Xp, Yp))
        dp[(0, h)] = [Fr(0)] * 3
        dp[(1, h)] = pscale(Fr(1, q), pmul(v_, [xd[h]]))
        dp[(2, h)] = pscale(Fr(1, q), pmul(u_, [yd[h]]))
        dp[(3, h)] = pscale(Fr(1, q), padd(pmul([xd[h]], Yp), pmul(Xp, [yd[h]])))
    states = sorted(p)
    P = {g: padd(*[p[(g, h)] for h in range(q)]) for g in range(4)}
    Zp = padd(*P.values())
    wgt = (1, r, s, r * s)
    rho = {(g, h): wgt[g] / (q * (1 + r) * (1 + s)) for g, h in states}
    rate = {}   # rate[(to, frm)]
    loss = {}
    for g, h in states:
        if g == 0:
            continue
        k = (g, h)
        target = padd(pmul([Fr(0), Fr(1)], padd(p[k], pscale(-rho[k], Zp))))
        internal = pscale(tau, padd(P[g], pscale(-1, p[k])))
        if g == 1:
            fixed_g = 3
            fixed = b * rho[k] * pat(Zp, -b) / (2 * pat(P[3], -b))
            unk = (0, 2)
        elif g == 2:
            fixed_g, fixed, unk = 1, V * yv[h] / (q * x * y), (0, 3)
        else:
            fixed_g, fixed, unk = 2, chi * xv[h] * yv[h] / (q * y), (0, 1)
        rhs = padd(target, pscale(-fixed, P[fixed_g]), pscale(-1, internal))
        k1, k2, l = solve3([P[unk[0]], P[unk[1]], pscale(-1, p[k])], rhs)
        if g == 3:
            limit_err = max(limit_err, abs(k1 / s - (xv[h] / q) * (1 - chi * yv[h] / y)))
        for frm in states:
            if frm == k:
                continue
            gf = frm[0]
            if gf == g:
                rate[(k, frm)] = tau
            elif gf == fixed_g:
                rate[(k, frm)] = fixed
            elif gf == unk[0]:
                rate[(k, frm)] = k1
            elif gf == unk[1]:
                rate[(k, frm)] = k2
        loss[k] = l
    # exits to 0 and 0-internal jumps
    for frm in states:
        if frm[0] == 0:
            for to in states:
                if to[0] == 0 and to != frm:
                    rate[(to, frm)] = tau
            continue
        sent = sum(rate[(to, frm)] for to in states if to[0] != 0 and to != frm)
        rem = loss[frm] - sent
        worst_exit = rem if worst_exit is None else min(worst_exit, rem)
        for h in range(q):
            rate[((0, h), frm)] = rem / q
    idx = {st: i for i, st in enumerate(states)}
    n = len(states)
    Q0 = [[Fr(0)] * n for _ in range(n)]
    for (to, frm), val in rate.items():
        Q0[idx[to]][idx[frm]] = val
    for j in range(n):
        Q0[j][j] = -sum(Q0[i][j] for i in range(n) if i != j)
    # Q0 p(e) = e (p - rho Z) as polynomials, every state
    for i, st in enumerate(states):
        lhs = padd(*[pscale(Q0[i][j], p[states[j]]) for j in range(n)])
        want = pmul([Fr(0), Fr(1)], padd(p[st], pscale(-rho[st], Zp)))
        assert all(u == v for u, v in zip(lhs + [0] * 4, want + [0] * 4)), "Q0 identity fails"
    # rotation by a left inverse J of U
    U = [[(p[st] + [0, 0, 0])[d] for d in range(3)] for st in states]
    dU = [[(dp[st] + [0, 0, 0])[d] for d in range(3)] for st in states]
    G = [[sum(U[k][i] * U[k][j] for k in range(n)) for j in range(3)] for i in range(3)]
    Ginv_cols = [solve3([[G[0][j], G[1][j], G[2][j]] for j in range(3)], [Fr(int(i == t)) for i in range(3)])
                 for t in range(3)]
    Ginv = [[Ginv_cols[t][i] for t in range(3)] for i in range(3)]   # Ginv[i][t]
    J = [[sum(Ginv[i][t] * U[k][t] for t in range(3)) for k in range(n)] for i in range(3)]
    for i in range(3):
        for t in range(3):
            assert sum(J[i][k] * U[k][t] for k in range(n)) == (1 if i == t else 0)
    M = [[sum(dU[k][d] * J[d][j] for d in range(3)) for j in range(n)] for k in range(n)]
    for j in range(n):
        assert sum(M[k][j] for k in range(n)) == 0, "rotation correction breaks column sums"
    off_min = min(Q0[i][j] for i in range(n) for j in range(n) if i != j)
    big = max(abs(M[i][j]) for i in range(n) for j in range(n) if i != j)
    results.append((Q0, M, off_min, big, p, dp, rho, states))
# one omega for the whole list
nonpos0 = sum(1 for _, _, off, *_ in results if off <= 0)
if nonpos0:
    print(len(results), "neighbourhoods; Q0 identity holds exactly, but", nonpos0,
          "neighbourhoods have a nonpositive zero-speed off-diagonal; min exit remainder",
          float(worst_exit), "; min off-diagonal", float(min(off for _, _, off, *_ in results)))
    sys.exit(0)
omega = Fr(1)
while any(off - omega * big <= 0 for _, _, off, big, *_ in results):
    omega /= 10
omega /= 10
bad = 0
smallest = None
for Q0, M, off_min, big, p, dp, rho, states in results:
    n = len(states)
    Q = [[Q0[i][j] - omega * M[i][j] for j in range(n)] for i in range(n)]
    for j in range(n):
        assert sum(Q[i][j] for i in range(n)) == 0
    offs = [Q[i][j] for i in range(n) for j in range(n) if i != j]
    bad += sum(1 for o in offs if o <= 0)
    smallest = min(offs) if smallest is None else min(smallest, min(offs))
    Zp = padd(*[p[st] for st in states])
    for i, st in enumerate(states):
        lhs = padd(*[pscale(Q[i][j], p[states[j]]) for j in range(n)],
                   pmul([Fr(0), Fr(1)], padd(pscale(rho[st], Zp), pscale(-1, p[st]))))
        want = pscale(-omega, dp[st])
        assert all(u == v for u, v in zip(lhs + [0] * 5, want + [0] * 5)), "(20) fails"
print(len(results), "neighbourhoods; (20) holds exactly as a polynomial identity in e for all;",
      "nonpositive off-diagonals:", bad)
print("min exit-to-0 remainder:", float(worst_exit), "; min off-diagonal of Q:", float(smallest))
print("omega =", omega, "; max |k_{XY,0}/s - (x_h/q)(1-chi y_h/y)| =", float(limit_err))
