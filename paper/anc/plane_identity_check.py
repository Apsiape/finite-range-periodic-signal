"""Section 6, Lemma 6.2, equation (16) and Proposition 6.3 on a plane
of two tiles, each tile a single crossing coordinate (1D convolution kernel).

Tile kernel: T(l,r) = P k(l-r) P + eta D_m(l-r)  (a 1D analogue of W).
Plane kernel: T_pl(l1,l2,r1,r2) = T(l1,r1) T(l2,r2), F = c1 f(l1) + c2 f(l2).

Checks:
 (i)  B_pl + C_pl T_pl^{-1} C_pl^*  ==  sum_i (B_i + C_i T_i^{-1} C_i^*) (x) T_j
      where B_pl, C_pl are computed directly from the 4-variable kernel;
 (ii) C_i^* = -C_i;
 (iii) the trace chain Tr(B_pl Comp) <= Tr(H_pl Comp) <= delta |c|^2 Z for a
      PSD, pointwise-positive Comp (here Comp = T_pl^3), with H_i = B_i + C_i T_i^{-1} C_i^*
      and delta = sup |H_i|/(|c_i|^2 T_i) computed on the grid.
"""
import numpy as np

beta, m, eta, N, JMAX = 1.0, 6, 1e-6, 32, 12
assert N**4 * 16 * 24 < 900e6, "memory guard"
th = 2 * np.pi * np.arange(N) / N


def heat(u):
    return sum(np.exp(-j * j / (2 * beta)) * np.cos(j * u) for j in range(-JMAX, JMAX + 1))


def dirichlet(u):
    return sum(np.cos(j * u) for j in range(-m, m + 1))


def coeffs2(K):
    """2-variable kernel K(l,r) -> matrix on modes |n|<=m."""
    Fk = np.fft.fft2(K) / N ** 2
    idx = np.arange(-m, m + 1)
    return Fk[np.ix_(idx % N, (-idx) % N)]


def kernel2(M):
    A = np.zeros((N, N), dtype=complex)
    idx = np.arange(-m, m + 1)
    A[np.ix_(idx % N, (-idx) % N)] = M
    return (np.fft.ifft2(A) * N ** 2).real


def coeffs4(K):
    Fk = np.fft.fftn(K) / N ** 4
    idx = np.arange(-m, m + 1)
    a, b = idx % N, (-idx) % N
    d = len(idx)
    return Fk[np.ix_(a, a, b, b)].reshape(d * d, d * d)


Lg, Rg = np.meshgrid(th, th, indexing="ij")
k_lr = heat(Lg - Rg)
Ttile = kernel2(coeffs2(k_lr)) + eta * dirichlet(Lg - Rg)
Tm = coeffs2(Ttile)
print("tile min pointwise", Ttile.min(), "min eig", np.linalg.eigvalsh((Tm + Tm.conj().T) / 2).min())
L1, L2, R1, R2 = np.meshgrid(th, th, th, th, indexing="ij")
Tpl = np.einsum("ac,bd->abcd", Ttile, Ttile)      # T(l1,r1) T(l2,r2) on grid, index order (l1,l2,r1,r2)
Tplm = coeffs4(Tpl)
assert np.allclose(Tplm, np.kron(Tm, Tm), atol=1e-13)
rng = np.random.default_rng(7)
for fname, f in (("cos", np.cos), ("sin", np.sin)):
    c1, c2 = rng.normal(size=2)
    Df = c1 * (f(L1) - f(R1)) + c2 * (f(L2) - f(R2))
    Bpl = coeffs4(Df * Df * Tpl)
    Cpl = coeffs4(Df * Tpl)
    lhs = Bpl + Cpl @ np.linalg.solve(Tplm, Cpl.conj().T)
    tiles = []
    for c in (c1, c2):
        D1 = c * (f(Lg) - f(Rg))
        Bi = coeffs2(D1 * D1 * Ttile)
        Ci = coeffs2(D1 * Ttile)
        assert np.allclose(Ci.conj().T, -Ci, atol=1e-14)
        tiles.append((Bi, Ci, Bi + Ci @ np.linalg.solve(Tm, Ci.conj().T)))
    rhs = np.kron(tiles[0][2], Tm) + np.kron(Tm, tiles[1][2])
    err = np.abs(lhs - rhs).max() / np.abs(lhs).max()
    # trace chain against Comp = T_pl^3 (PSD and pointwise positive)
    Comp = Tplm @ Tplm @ Tplm
    Z = np.trace(Tplm @ Comp).real
    lhs_tr = np.trace(Bpl @ Comp).real
    Hpl = rhs
    mid_tr = np.trace(Hpl @ Comp).real
    ratios = [(np.abs(kernel2(t[2])) / (c * c * Ttile)).max() for t, c in zip(tiles, (c1, c2))]
    delta = max(ratios)
    print(f"{fname}: identity rel err {err:.2e}; E|dF|^2 = {lhs_tr / Z:.6f} <= Tr(H Comp)/Z = {mid_tr / Z:.6f}"
          f" <= delta|c|^2 = {delta * (c1 * c1 + c2 * c2):.6f}  (delta={delta:.4f}, sinh(1/beta)={np.sinh(1 / beta):.4f})")
    assert err < 1e-8 and lhs_tr <= mid_tr * (1 + 1e-10) and mid_tr / Z <= delta * (c1 * c1 + c2 * c2) * (1 + 1e-10)
print("plane identity and trace chain verified")
