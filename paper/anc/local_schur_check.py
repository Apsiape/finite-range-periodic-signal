"""Lemmas 5.2-5.5, equations (10)-(14), on a
reduced geometry: a square plaquette (4 sites, 4 edges) instead of a cube.

Cut: left face (l1,l2), right face (r1,r2); crossing edges l1-r1, l2-r2;
in-face edges l1-l2 and r1-r2.  T_inf = k(l1-l2) k(r1-r2) k(l1-r1) k(l2-r2).
W = P T_inf P + eta (J_cross + J_face), J = products of Dirichlet kernels.

Checks, for f = cos and f = sin, c = e1, e2 and e1+e2, then polarization:
 (a) W is PSD on the range, W >= P T P + eta I, and the minimum sampled W;
 (b) the compressed block matrix [[PTP, Chat^*],[Chat, P(Hinf - Binf)P]] is PSD
     (the compressed block uses (11) for H_inf);
 (c) H - (B + C W^{-1} C^*) is PSD, with H from (14);
 (d) the pointwise ratio sup |H(l,r)| / (|c|^2 W(l,r)), compared with sinh(1/beta)
     only when the sampled minimum of W is positive.
Kernels are sampled on an N^4 grid; all trig polynomials involved have degree
< N/2 per variable, so FFT coefficients are exact up to rounding.
"""
import sys
import numpy as np

beta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
JMAX = 7          # heat-kernel truncation; b_8 = exp(-64/(2 beta)) is negligible
N = 40            # grid points per angle; 40^4 = 2.56e6 points
elements = N ** 4
assert elements * 16 * 20 < 900e6, "memory guard"

th = 2 * np.pi * np.arange(N) / N
L1, L2, R1, R2 = np.meshgrid(th, th, th, th, indexing="ij")


def heat(u):
    return sum(np.exp(-j * j / (2 * beta)) * np.cos(j * u) for j in range(-JMAX, JMAX + 1))


def dirichlet(u, m):
    return sum(np.cos(j * u) for j in range(-m, m + 1))


Tinf = heat(L1 - L2) * heat(R1 - R2) * heat(L1 - R1) * heat(L2 - R2)
print("beta", beta, "sinh(1/beta) =", np.sinh(1 / beta), "min T_inf", Tinf.min())


def coeffs(K, m):
    """Matrix M[(nl1,nl2),(nr1,nr2)] with K(l,r)=sum M e^{i nl.l} e^{-i nr.r}, |n|<=m."""
    Fk = np.fft.fftn(K) / elements
    idx = np.arange(-m, m + 1)
    a = idx % N
    b = (-idx) % N
    sub = Fk[np.ix_(a, a, b, b)]          # [nl1, nl2, nr1, nr2]
    d = len(idx)
    return sub.reshape(d * d, d * d)


def kernel(M, m):
    d = 2 * m + 1
    A = np.zeros((N, N, N, N), dtype=complex)
    idx = np.arange(-m, m + 1)
    a = idx % N
    b = (-idx) % N
    A[np.ix_(a, a, b, b)] = M.reshape(d, d, d, d)
    return np.fft.ifftn(A) * elements


def herm_min_eig(M):
    Hm = (M + M.conj().T) / 2
    return np.linalg.eigvalsh(Hm).min()


for m in (3, 4, 5, 6):
    for eta in (1e-4, 1e-6, 1e-8):
        d = (2 * m + 1) ** 2
        PTP = coeffs(Tinf, m)
        Wk = kernel(PTP, m).real + eta * (dirichlet(L1 - R1, m) * dirichlet(L2 - R2, m)
                                         + dirichlet(L1 - L2, m) * dirichlet(R1 - R2, m))
        Wm = coeffs(Wk, m)
        res_a1 = herm_min_eig(Wm - PTP - eta * np.eye(d))
        res_a2 = herm_min_eig(PTP)
        Winv = np.linalg.inv(Wm)
        worst_b = worst_c = 0.0
        ratio = {}
        for fname, f, sgn in (("cos", np.cos, 1.0), ("sin", np.sin, -1.0)):
            Hparts = {}
            for tag, c in (("e1", (1.0, 0.0)), ("e2", (0.0, 1.0)), ("e12", (1.0, 1.0))):
                Fl = c[0] * f(L1) + c[1] * f(L2)
                Fr = c[0] * f(R1) + c[1] * f(R2)
                Df = Fl - Fr
                Hinf = Tinf * sum(cj * cj / 2 * ((np.exp(1 / beta) - 1) * np.cos(l - r)
                                                 + sgn * (np.exp(-1 / beta) - 1) * np.cos(l + r))
                                  for cj, l, r in ((c[0], L1, R1), (c[1], L2, R2)))
                Binf = coeffs(Df * Df * Tinf, m)
                Chat = coeffs(Df * Tinf, m)
                PHP = coeffs(Hinf, m)
                block = np.block([[PTP, Chat.conj().T], [Chat, PHP - Binf]])
                worst_b = min(worst_b, herm_min_eig(block) / np.abs(block).max())
                B = coeffs(Df * Df * Wk, m)
                C = coeffs(Df * Wk, m)
                E = C - Chat
                H = PHP + (B - Binf) + (E @ E.conj().T) / eta
                X = B + C @ Winv @ C.conj().T
                worst_c = min(worst_c, herm_min_eig(H - X) / np.abs(H).max())
                Hparts[tag] = kernel(H, m).real
            H11, H22 = Hparts["e1"], Hparts["e2"]
            H12 = (Hparts["e12"] - H11 - H22) / 2
            # largest |eigenvalue| of the 2x2 form at each point
            tr = (H11 + H22) / 2
            disc = np.sqrt(((H11 - H22) / 2) ** 2 + H12 ** 2)
            spec = np.maximum(np.abs(tr + disc), np.abs(tr - disc))
            ratio[fname] = f"{(spec / Wk).max():.4f}" if Wk.min() > 0 else "undefined"
            del Hparts, H11, H22, H12, tr, disc, spec, Fl, Fr, Df, Hinf
        print(f"m={m} eta={eta:.0e}: (a) W-PTP-eta*I min eig {res_a1:.2e}, PTP min eig {res_a2:.2e},"
              f" min W {Wk.min():.3e}; (b) block rel min eig {worst_b:.1e};"
              f" (c) H-X rel min eig {worst_c:.1e}; (d) sup|H|/(|c|^2 W): cos {ratio['cos']}"
              f" sin {ratio['sin']}", flush=True)
