# Reproducing the finite checks

Run the commands below in the directory containing these files, with assertions enabled. The exact tests use the Python standard library. The three floating-point checks use NumPy. SciPy is optional. The reported run used Python 3.13.12, NumPy 2.4.3 and SciPy 1.17.1.

The flag routines use `a,b,A,B` for the paper's off weights a_X,a_Y and on weights A_X,A_Y. The four groups are indexed from 0 through 3 in the order 0, X, Y, XY. The rate split is `chi`. The transfer tests use `eta` for the Fourier correction. In the two small rate examples, the additional check chi*z/y < min(x_h) is specific to those examples. Equation (22) only requires the other two inequalities on chi.

## Exact tests

```text
python -I -B env_check.py
python -I -B flux.py
python -I -B modes.py
python -I -B transfer_test.py
```

The environment check prints versions. The next two programs use two interior spins a′ and b′ between endpoints x′ and y′ advancing at unit speed. With w(t)=2+cos(t), their mass is proportional to w(x′−a′)w(a′−b′)w(b′−y′). For a trial spin h let v(h) be the product of its two adjacent weights. Its incoming rate is (4v(h)−v′(h)) divided by the grid sum of v. The two programs compare normalized derivatives with fluxes by direct enumeration and by Laurent expansion with aliasing retained. Both print

```text
4 256 0 0 240
2 64 40 3/16 60
```

The columns give grid size, components, derivative mismatches, largest absolute discrepancy and mismatches after adding unit-rate uniform resets to the unchanged law. The transfer test uses two convolution factors with coefficients (4/5)^(j²) and c=(2,−3). For each of cosine and sine it reports 625 equalities and 16 strictly lowered diagonals when the first difference is compressed. Modular intervals and graph traversal agree on all 1,530 reflection tests for 10 ≤ n ≤ 60.

### Two solvers for the same construction

```text
python -I -B rate_test.py coeff
python -I -B rate_test.py values
python -I -B rate_test.py coeff --stress
python -I -B rate_test.py values --stress
python -I -B rate_test.py coeff --dump
python -I -B rate_test.py values --dump
python -I -B rate_test.py coeff --stress --dump
python -I -B rate_test.py values --stress --dump
```

Each incident factor is constant or proportional to 1+cos(h−i)/2 for one of four partner angles i. The weights are (500,1,10000,20), chi=10^-6 and tau=omega=10^-30. Both solvers put the derivative directly in the target. They share the construction, differing in coefficient extraction and linear algebra. One uses coefficients and Cramer's rule. The other interpolates and uses Gaussian elimination.

Each run checks 25 matrices of order 16. At s=10^-12 all 6,000 off-diagonals are positive, with minimum 10^-30. At s=10^-8 the stress case has 16 nonpositive entries despite exact flux. Both largest exit rates lie between 10019 and 10020. At each scale, compare the two complete dump outputs byte for byte. The two members of each pair agree.

### Independent plaquette calculation and rule

```text
python -I -B rates_independent.py
python -I -B rates_independent.py 6
python -I -B rates_independent.py 3
python -I -B rule.py
```

The independent calculation uses square plaquettes with different edge coefficients and a four-angle interaction. The 21 and 53 distinct functions give 1,113 neighbourhoods. The calculation checks the left inverse (U^T U)^−1 U^T, column sums and polynomial coefficients. The first two runs use chi=1/8192 and tau=10^-30 and report that (20) holds exactly. With omega=10^-31, all rates off the diagonal are positive.

| s | Minimum off-diagonal | Largest error in the limit in (23) |
| --- | --- | --- |
| 10^-10 | 9.65859 × 10^-31 | 8.41321 × 10^-10 |
| 10^-6 | 9.65859 × 10^-31 | 8.41242 × 10^-6 |

At s=10^-3 all 1,113 zero-speed tables fail positivity. The program reports the count and stops before rotation. The zero-speed identity still holds.

The rule program represents Appendix A by functions and finite searches. Its general formula accepts an exactly ordered field and positive square roots for the dyadic grid. A size guard blocks full expansion. The executable tests use rational quarter turns. Expect eight votes, five boundaries, sixteen incidences, the cutoff and scale inequalities of Appendix A, four cube and derivative evaluations, 25 valid reduced tables and 25 rejected changes. In each change one off-diagonal is increased by one and the diagonal is adjusted to keep the column sum zero.

## Numerical tests

```text
python -I -B local_schur_check.py
python -I -B plane_identity_check.py
python -I -B forward_equation_check.py
```

The Schur calculation uses a square with within-face factors, beta=0.7, frequencies through 7, a 40^4 grid, m=3,4,5,6 and corrections 10^-4, 10^-6, 10^-8. Polarization of the two basis vectors and their sum yields the largest absolute eigenvalue of the coefficient form at each grid point. The observed worst relative eigenvalue minima for the compressed block and Schur difference were −1.1 × 10^-15 and −4.6 × 10^-12. At m=3 the sampled weight becomes negative and both ratios are undefined. At m=6 with correction 10^-8 both give 1.9668. The untruncated comparison is sinh(1/beta)=1.9665414.

Two one-coordinate tiles test (16) against a tensor calculation, with the third power of the plane transfer as complement. The relative discrepancies for cosine and sine were 9.19 × 10^-15 and 8.59 × 10^-15. The normalized trace comparisons were

```text
0.028779 <= 0.051953 <= 0.110507
0.279990 <= 0.505444 <= 1.075109
```

The chain test with rotating boundary angles uses 65,536 interior assignments and 35 neighbourhoods. The central difference at phase zero gives relative discrepancies of 4.02, 3.68 and 3.74 times 10^-11 at reset rates 0, 0.37 and 1.3 respectively. Dropping the derivative gives 1.00. Pairing the law for 0.2 with resets at 0.37, or reversing those values, gives 1.73. The base table takes no reset rate as input. This tests the forward equation without checking positivity.

Numerical results may vary at rounding scale. The reduced geometries test identities. The infinite-volume order and evolution arguments are analytic.
