"""Sections 8-10, especially Proposition 10.5. Test the sampled forward equation
at several reset rates on a finite chain whose two boundary
spins are continuous angles rotating at speed omega.

Chain sites 0..5; 0 and 5 are boundary (continuous angles, flags held on); interior 1..4,
each with a grid angle (q values) and two flags. X pairs {0,1},{2,3},{4,5}; Y pairs {1,2},{3,4}.
Pair weight W(t,t') = 1 + kappa cos(t-t') (per-leg degree m = 1). Flag weights and pair
factors exactly as Definition 8.1, at reset rate e.

sigma_phi(config) = q^{-4} g(h - phi | b), g = interior Gibbs density with boundary b.
Claim: d/dphi sigma_phi * omega == (sigma L)(config), where L = sum over interior sites of
(Q_x + e N), Q_x solving (20) by Proposition 9.4 for that site's neighbourhood.
Controls: (i) reset rate different from the one in the law, with Q unchanged; (ii) rotation term removed from Q (omega = 0 in Q).
Positivity is not tested here (rates_independent.py does that, exactly); s is moderate.
The code uses a,b,A,B for a_X,a_Y,A_X,A_Y and groups 0,1,2,3 for 0,X,Y,XY.
"""
import numpy as np
from itertools import product

q, kappa = 4, 0.6
a, b, A, B = 200.0, 1.0, 5000.0, 30.0
s = 0.05
r = s * s
chi, tau = 1e-3, 1e-3
omega = 0.7
e_true = 0.37
b0, b5 = 0.3, 1.9
grid = 2 * np.pi * np.arange(q) / q


def W(t, u):
    return 1 + kappa * np.cos(t - u)


def dW(t, u):  # derivative in the first argument
    return -kappa * np.sin(t - u)


def site_vectors(xpart, ypart):
    """xpart/ypart: None (flag off) or partner angle. Returns x_h, dx_h, y_h, dy_h on the grid."""
    if xpart is None:
        xv, xd = np.full(q, A), np.zeros(q)
    else:
        xv, xd = A * W(grid, xpart), A * dW(grid, xpart)
    if ypart is None:
        yv, yd = np.full(q, B), np.zeros(q)
    else:
        yv, yd = B * W(grid, ypart), B * dW(grid, ypart)
    return xv, xd, yv, yd


def build_Q(xv, xd, yv, yd, with_rotation=True):
    """Section 9 in floating point; polynomials are length-3 coefficient arrays."""
    x, y, z = xv.mean(), yv.mean(), (xv * yv).mean()
    V = chi * z / 2
    u_, v_ = np.array([a, 1.0, 0]), np.array([b, 1.0, 0])

    def mul(p1, p2):
        out = np.convolve(p1[:3], p2[:3])
        assert np.allclose(out[3:], 0)
        return out[:3]
    p, dp = {}, {}
    for h in range(q):
        Xp, Yp = np.array([xv[h], r, 0]), np.array([yv[h], s, 0])
        p[(0, h)] = mul(u_, v_) / q
        p[(1, h)] = mul(v_, Xp) / q
        p[(2, h)] = mul(u_, Yp) / q
        p[(3, h)] = mul(Xp, Yp) / q
        dp[(0, h)] = np.zeros(3)
        dp[(1, h)] = mul(v_, np.array([xd[h], 0, 0])) / q
        dp[(2, h)] = mul(u_, np.array([yd[h], 0, 0])) / q
        dp[(3, h)] = (mul(np.array([xd[h], 0, 0]), Yp) + mul(Xp, np.array([yd[h], 0, 0]))) / q
    states = [(g, h) for g in range(4) for h in range(q)]
    P = {g: sum(p[(g, h)] for h in range(q)) for g in range(4)}
    Zp = sum(P.values())
    wgt = (1, r, s, r * s)
    rho = np.array([wgt[g] / (q * (1 + r) * (1 + s)) for g, h in states])
    n = len(states)
    Q0 = np.zeros((n, n))
    ev = lambda poly, e: poly[0] + poly[1] * e + poly[2] * e * e
    for i, (g, h) in enumerate(states):
        if g == 0:
            continue
        k = (g, h)
        target = np.convolve([0, 1.0], p[k] - rho[i] * Zp)
        assert abs(target[3]) < 1e-9 * np.abs(target).max()
        target = target[:3]
        internal = tau * (P[g] - p[k])
        if g == 1:
            fixed_g, fixed, unk = 3, b * rho[i] * ev(Zp, -b) / (2 * ev(P[3], -b)), (0, 2)
        elif g == 2:
            fixed_g, fixed, unk = 1, V * yv[h] / (q * x * y), (0, 3)
        else:
            fixed_g, fixed, unk = 2, chi * xv[h] * yv[h] / (q * y), (0, 1)
        rhs = target - fixed * P[fixed_g] - internal
        M = np.column_stack([P[unk[0]], P[unk[1]], -p[k]])
        k1, k2, l = np.linalg.solve(M, rhs)
        for j, frm in enumerate(states):
            if j == i:
                continue
            gf = frm[0]
            Q0[i, j] = {g: tau, fixed_g: fixed, unk[0]: k1, unk[1]: k2}[gf]
        Q0[i, i] = -l     # temporary: store loss
    loss = {j: -Q0[j, j] for j in range(n) if states[j][0] != 0}
    for j in range(n):
        Q0[j, j] = 0.0
    for j, frm in enumerate(states):
        if frm[0] == 0:
            for i, to in enumerate(states):
                if to[0] == 0 and i != j:
                    Q0[i, j] = tau
            continue
        sent = sum(Q0[i, j] for i in range(n) if states[i][0] != 0 and i != j)
        for i, to in enumerate(states):
            if to[0] == 0:
                Q0[i, j] = (loss[j] - sent) / q
    for j in range(n):
        Q0[j, j] = -Q0[:, j].sum()
    U = np.array([p[st] for st in states])
    dU = np.array([dp[st] for st in states])
    J = np.linalg.pinv(U)
    assert np.allclose(J @ U, np.eye(3), atol=1e-8)
    Q = Q0 - (omega * dU @ J if with_rotation else 0)
    assert np.allclose(Q.sum(axis=0), 0, atol=1e-9 * np.abs(Q).max())
    return Q, rho


def gibbs_weight(cfg_angles, cfg_flags, e, bb0, bb5):
    """Unnormalised interior weight; angles continuous. cfg arrays index interior sites 1..4."""
    th = {0: bb0, 5: bb5}
    th.update({i + 1: cfg_angles[i] for i in range(4)})
    fx = {0: 1, 5: 1}
    fy = {}
    for i in range(4):
        g = cfg_flags[i]
        fx[i + 1], fy[i + 1] = g & 1, (g >> 1) & 1
    w = 1.0
    for i in range(1, 5):
        w = w * np.where(fx[i] == 1, A + r * e, a + e) * np.where(fy[i] == 1, B + s * e, b + e)
    for (i, j) in ((0, 1), (2, 3), (4, 5)):
        w = w * np.where((fx[i] == 1) & (fx[j] == 1), (A * W(th[i], th[j]) + r * e) / (A + r * e), 1.0)
    for (i, j) in ((1, 2), (3, 4)):
        w = w * np.where((fy[i] == 1) & (fy[j] == 1), (B * W(th[i], th[j]) + s * e) / (B + s * e), 1.0)
    return w


configs = list(product(range(16), repeat=4))      # each site: state index g*q+h
gidx = np.array([[c // q for c in cfg] for cfg in configs])
hidx = np.array([[c % q for c in cfg] for cfg in configs])


def sigma(phi, e):
    ang = grid[hidx] - phi
    w = gibbs_weight([ang[:, i] for i in range(4)], [gidx[:, i] for i in range(4)], e, b0, b5)
    return w


def run(e_law, e_noise, with_rotation):
    w0 = sigma(0.0, e_law)
    Zn = w0.sum()      # grid sum = q^4 x continuum integral (exact quadrature, degree 2 < q)
    sig = w0 / Zn
    hstep = 1e-5
    dsig = omega * (sigma(hstep, e_law) - sigma(-hstep, e_law)) / (2 * hstep) / Zn
    flux = np.zeros_like(sig)
    cache = {}
    xpartner = {1: 0, 2: 3, 3: 2, 4: 5}
    ypartner = {1: 2, 2: 1, 3: 4, 4: 3}
    lookup = {cfg: k for k, cfg in enumerate(configs)}
    for site in range(1, 5):
        i = site - 1
        others = [j for j in range(4) if j != i]
        for rest in product(range(16), repeat=3):
            cfg_rest = dict(zip(others, rest))

            def partner_angle(pt, flagbit):
                if pt in (0, 5):
                    return b0 if pt == 0 else b5
                st = cfg_rest[pt - 1]
                return grid[st % q] if ((st // q) >> flagbit) & 1 else None
            key = (partner_angle(xpartner[site], 0), partner_angle(ypartner[site], 1))
            if key not in cache:
                cache[key] = build_Q(*site_vectors(*key), with_rotation)
            Q, rho = cache[key]
            ks = []
            for st in range(16):
                full = [0] * 4
                for j, v in cfg_rest.items():
                    full[j] = v
                full[i] = st
                ks.append(lookup[tuple(full)])
            vec = sig[ks]
            flux[ks] += Q @ vec + e_noise * (rho * vec.sum() - vec)
    return np.abs(flux - dsig).max() / np.abs(dsig).max(), np.abs(flux.sum()), len(cache)


err, tot, nq = run(e_true, e_true, True)
print(f"construction (law and reset both at e={e_true}): max rel |flux - d sigma/dt| = {err:.2e};"
      f" total flux {tot:.1e}; {nq} distinct neighbourhood tables")
for e_law, e_noise in ((0.0, 0.0), (1.3, 1.3)):
    err, _, _ = run(e_law, e_noise, True)
    print(f"construction at e={e_law}: max rel mismatch {err:.2e}  (same base table, no e input)")
err2, _, _ = run(e_true, e_true, False)
print(f"control (rotation term dropped from Q): rel mismatch {err2:.2e}")
err3, _, _ = run(e_true, 0.2, True)
print(f"control (law at e={e_true}, reset at 0.2): rel mismatch {err3:.2e}")
err4, _, _ = run(0.2, e_true, True)
print(f"control (law at e=0.2, reset at {e_true}): rel mismatch {err4:.2e}")
