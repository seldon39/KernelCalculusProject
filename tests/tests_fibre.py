"""
Tests of the case of a non-trivial bundle E (fibre.py, matrices.py, developpement.py).

Each test compares the program with a result obtained in ANOTHER way:
  A. E trivial of rank 2 (H_E = I)            : b_k(E) = b_k · Id.
  B. E = L^m (rank 1, m symbolic)            : L^p ⊗ L^m = L^{p+m}, hence
         Σ_k b_k(E) p^{n-k} = Σ_j b_j (p+m)^{n-j}   =>   b_k(E) = Σ_j C(n-j, k-j) m^{k-j} b_j.
  C. E = L^{m1} ⊕ L^{m2} written in a NON-adapted holomorphic frame e' = e·B(z),
     B = I + zN (h^E becomes B^* diag(…) B, non-diagonal): the result at x_0 must not
     depend on the frame (B(0) = I), hence b_k(E) = diag(b_k(L^{m1}), b_k(L^{m2})).
  D. b_1 = ρ/2 · Id + Λ R^E  (Theorem 4.1.2 of the book: b_1 = r^X/8π + (√-1/2π) Λ_ω R^E),
     with R^E computed independently (SymPy): R_{ij̄} = -∂_{j̄}(H^{-1} ∂_i H)(0),
     Λ R^E = g^{j̄i} R_{ij̄}  (g = ∂∂̄φ), for a Hermitian metric h^E with complex coefficients.
  E. E = T^{1,0}ℂP² (non-abelian): b_1 = 6·Id, b_2 = 8·Id (Euler sequence).
  F. Generic h^E and generic holomorphic frame: b_1, b_2 unchanged; b_2 Hermitian.
Run:  python tests/tests_fibre.py      (about 10 seconds)

Notation in the code: HE is the Gram matrix H_E of the metric of E in the holomorphic frame
(list of q lists of q polynomials, H_E(0) = I); DeveloppementKahler(M, psi, HE=HE).bergman(k)
returns b_k(x_0) as a q × q matrix (list of lists).  The exponentials e^{-mφ} are replaced
by their truncated expansions (exp_serie, tronquer_degre), to a degree sufficient for b_k.

Reading the output: each check ends with True (passed) or False (failed);
[0.1 s]: computation time; the last line in brackets is the total time; summary from fin().
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import time
import flint
import sympy as sp
from kernelcalculus import modele_kahler, DeveloppementKahler
from kernelcalculus.affichage import en_sympy


def binom_gen(x, k):
    """C(x, k) pour x entier quelconque (éventuellement négatif)."""
    c = flint.fmpq(1)
    for i in range(k):
        c = c * (x - i) / (i + 1)
    return c


def exp_serie(M, X, degre):
    """exp(X) tronqué : Σ_{j≤degre} X^j / j!  (X sans terme constant)."""
    res, terme = M.un, M.un
    for j in range(1, degre + 1):
        terme = M.normaliser(terme * X) * flint.fmpq(1, j)
        res = res + terme
    return res


def tronquer_degre(M, p, d):
    n = M.n
    return M.ctx.from_dict({e: c for e, c in p.to_dict().items() if sum(e[:2 * n]) <= d})


t0 = time.perf_counter()

# ---------------------------------------------------------------- A
print("A. E trivial of rank 2: b_k(E) = b_k · Id")
M = modele_kahler(1, parametres=["c", "d"])
z, zb, c, d = M.z[0], M.zb[0], M.par["c"], M.par["d"]
psi = c * (z**2 * zb + z * zb**2) + d * z**2 * zb**2
X, XE = DeveloppementKahler(M, psi), DeveloppementKahler(M, psi, HE=[[M.un, M.zero], [M.zero, M.un]])
for k in (1, 2):
    b = X.bergman(k)
    print(f"  k={k}:", XE.bergman(k) == [[b, M.zero], [M.zero, b]])

# ---------------------------------------------------------------- B
print("\nB. E = L^m (m symbolic): b_k(E) = Σ_j C(n-j,k-j) m^(k-j) b_j")
for n, K in ((1, 3), (2, 2)):
    M = modele_kahler(n, parametres=["m", "c"])
    m, c = M.par["m"], M.par["c"]
    z, zb = M.z, M.zb
    S = sum((z[i] * zb[i] for i in range(n)), M.zero)
    # potentiel non radial à coefficient symbolique
    psi = c * (z[0]**2 * zb[0] + z[0] * zb[0]**2) + (M.pi * S)**2 * flint.fmpq(-1, 2)
    if n == 2:
        psi = psi + c * (z[0] * zb[1] * S + z[1] * zb[0] * S)
    phi = M.pi * S + psi
    HE = [[tronquer_degre(M, exp_serie(M, -m * phi, 2 * K + 2), 2 * K + 2)]]
    X, XE = DeveloppementKahler(M, psi), DeveloppementKahler(M, psi, HE=HE)
    b = [X.bergman(j) for j in range(K + 1)]
    for k in range(1, K + 1):
        attendu = M.normaliser(sum((b[j] * binom_gen(n - j, k - j) * m ** (k - j) for j in range(k + 1)), M.zero))
        t = time.perf_counter()
        print(f"  n={n}, k={k}:", XE.bergman(k)[0][0] == attendu, f"  [{time.perf_counter() - t:.1f} s]")

# ---------------------------------------------------------------- C
print("\nC. L^{m1} ⊕ L^{m2} in a non-adapted holomorphic frame (h^E non-diagonal)")
M = modele_kahler(1, parametres=["c"])
z, zb, c = M.z[0], M.zb[0], M.par["c"]
psi = c * (z**2 * zb + z * zb**2) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
phi = M.pi * z * zb + psi
K = 2
h1 = tronquer_degre(M, exp_serie(M, -phi, 2 * K + 2), 2 * K + 2)          # m1 = 1
h2 = tronquer_degre(M, exp_serie(M, 2 * phi, 2 * K + 2), 2 * K + 2)       # m2 = -2
N = [[0, 1], [3, 0]]                                                     # B = I + z N
B = [[(M.un if i == j else M.zero) + z * N[i][j] for j in range(2)] for i in range(2)]
Bs = [[(M.un if i == j else M.zero) + zb * N[j][i] for j in range(2)] for i in range(2)]   # B^*
D = [[h1, M.zero], [M.zero, h2]]
mul = lambda A, C: [[M.normaliser(sum((A[i][k] * C[k][j] for k in range(2)), M.zero)) for j in range(2)] for i in range(2)]
HE = [[tronquer_degre(M, x, 2 * K + 2) for x in l] for l in mul(mul(Bs, D), B)]
print("  h^E non-diagonal:", not HE[0][1].is_zero())
X = DeveloppementKahler(M, psi)
b = [X.bergman(j) for j in range(K + 1)]
XE = DeveloppementKahler(M, psi, HE=HE)
for k in range(1, K + 1):
    att = [M.normaliser(sum((b[j] * binom_gen(1 - j, k - j) * mm ** (k - j) for j in range(k + 1)), M.zero)) for mm in (1, -2)]
    t = time.perf_counter()
    print(f"  k={k}:", XE.bergman(k) == [[att[0], M.zero], [M.zero, att[1]]], f"  [{time.perf_counter() - t:.1f} s]")

# ---------------------------------------------------------------- D
print("\nD. b_1 = ρ/2·Id + Λ R^E, h^E Hermitian with complex coefficients (independent SymPy computation)")
for n in (1, 2):
    M = modele_kahler(n, avec_i=True)
    I = M.par["I"]
    z, zb = M.z, M.zb
    S = sum((z[i] * zb[i] for i in range(n)), M.zero)
    psi = (z[0]**2 * zb[0] + z[0] * zb[0]**2) * flint.fmpq(1, 3) + (M.pi * S)**2 * flint.fmpq(-1, 2)
    # h^E : I + termes hermitiens (h21 = conj(h12) avec z <-> z̄)
    h12 = (2 + I) * z[0] + flint.fmpq(1, 2) * zb[0] * z[0] + I * z[n - 1] * zb[0]
    h21 = (2 - I) * zb[0] + flint.fmpq(1, 2) * z[0] * zb[0] - I * zb[n - 1] * z[0]
    HE = [[M.un + 3 * z[0] * zb[0] + zb[0] + z[0], h12], [h21, M.un - z[n - 1] * zb[n - 1]]]
    b1 = DeveloppementKahler(M, psi, HE=HE).bergman(1)
    # --- calcul indépendant avec SymPy
    Z = sp.symbols(f"z1:{n+1}")
    Zb = sp.symbols(f"zb1:{n+1}")
    loc = {f"z{i+1}": Z[i] for i in range(n)} | {f"zb{i+1}": Zb[i] for i in range(n)} | {"pi": sp.pi, "ipi": 1 / sp.pi, "I": sp.I}
    en = lambda p: sp.sympify(str(p).replace("^", "**"), locals=loc)
    phi = sp.pi * sum(Z[i] * Zb[i] for i in range(n)) + en(psi)
    en0 = {v: 0 for v in Z + Zb}
    g = sp.Matrix(n, n, lambda i, j: sp.diff(phi, Z[i], Zb[j]))
    ginv0 = g.subs(en0).inv()
    rho0 = sp.expand(-sum(ginv0[j, i] * sp.diff(sp.log(g.det()), Z[i], Zb[j]) for i in range(n) for j in range(n)).subs(en0))
    H = sp.Matrix(2, 2, lambda a, bb: en(HE[a][bb]))
    Hinv = H.inv()
    LR = sp.zeros(2, 2)
    for i in range(n):
        for j in range(n):
            Rij = -sp.diff(Hinv * sp.diff(H, Z[i]), Zb[j]).subs(en0)
            LR += ginv0[j, i] * Rij
    attendu = sp.simplify(rho0 / 2 * sp.eye(2) + LR)
    obtenu = sp.Matrix(2, 2, lambda a, bb: en_sympy(M, b1[a][bb]))
    print(f"  n={n}:", sp.simplify(obtenu - attendu) == sp.zeros(2, 2))

# ---------------------------------------------------------------- E
print("\nE. E = T^{1,0}ℂP² (tangent bundle, Fubini–Study metric), L = O(1)")
# Suite d'Euler : h⁰(ℂP², T(p)) = 3·C(p+3,2) − C(p+2,2) = (p+2)(p+4) ; par homogénéité
# P_p(x,x) = h⁰ / (rg E · vol) · Id = (p² + 6p + 8) · Id  (vol = 1/2, rang 2) :
# b_1 = 6·Id, b_2 = 8·Id.  C'est un fibré NON abélien (courbure non diagonale).
N = 6
M = modele_kahler(2)
z, zb, pi = M.z, M.zb, M.pi
s = pi * (z[0] * zb[0] + z[1] * zb[1])
psi = tronquer_degre(M, M.normaliser(sum((s**k * flint.fmpq((-1) ** (k + 1), k) for k in range(2, 5)), M.zero)), N)
inv = M.zero                                    # 1/(1+s) = Σ (-s)^k
terme = M.un
for k in range(N + 1):
    inv = inv + terme
    terme = M.normaliser(terme * (-s))
inv2 = tronquer_degre(M, M.normaliser(inv * inv), N)


def g_sur_pi(i, j):
    """g_{i j̄}/π = [(1+s) δ_ij − π z̄_i z_j] / (1+s)²   (Fubini–Study)."""
    return tronquer_degre(M, M.normaliser(((1 + s) if i == j else 0) * inv2 - pi * zb[i] * z[j] * inv2), N)


HE = [[g_sur_pi(l, k) for l in range(2)] for k in range(2)]      # H_kl = h(e_l, e_k) = g_{l k̄}/π
X = DeveloppementKahler(M, psi, HE=HE)
for k, v in ((1, 6), (2, 8)):
    t = time.perf_counter()
    print(f"  b_{k} = {v}·Id:", X.bergman(k) == [[M.constante(v), M.zero], [M.zero, M.constante(v)]],
          f"  [{time.perf_counter() - t:.1f} s]")

# ---------------------------------------------------------------- F
print("\nF. Generic h^E (complex, non-diagonal) and generic holomorphic frame B(z)")
M = modele_kahler(1, avec_i=True)
I = M.par["I"]
z, zb = M.z[0], M.zb[0]
psi = (z**2 * zb + z * zb**2) * flint.fmpq(1, 3) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
H = [[M.un + 3 * z * zb + zb + z, (2 + I) * z + z * zb + zb**2],
     [(2 - I) * zb + z * zb + z**2, M.un - z * zb + I * z**2 * zb - I * z * zb**2]]
B = [[M.un + z, z**2], [2 * z, M.un - z]]                   # B(0) = I, B non nilpotent
Bs = [[B[0][0] - z + zb, 2 * zb], [zb**2, M.un - zb]]       # B^* (z <-> z̄, transposée ; coefficients réels)
mul = lambda A, C: [[M.normaliser(sum((A[i][k] * C[k][j] for k in range(2)), M.zero)) for j in range(2)] for i in range(2)]
H2 = [[tronquer_degre(M, x, 6) for x in l] for l in mul(mul(Bs, H), B)]
X1, X2 = DeveloppementKahler(M, psi, HE=H), DeveloppementKahler(M, psi, HE=H2)
b2 = X1.bergman(2)
print("  b_1, b_2 independent of the holomorphic frame:", X1.bergman(1) == X2.bergman(1) and b2 == X2.bergman(2))
conj = lambda p: M.normaliser(M.conj_coefficients(p))
print("  b_2 Hermitian:", all(conj(b2[a][c]) == b2[c][a] for a in range(2) for c in range(2)))

print(f"\n[{time.perf_counter() - t0:.0f} s]")

fin()
