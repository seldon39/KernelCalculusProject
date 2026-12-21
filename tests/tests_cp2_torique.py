"""
Independent geometric test in dimension 2: b_1 and b_2 on ℂP² endowed with a NON-homogeneous
toric metric, at a point where the complex Hessian of the potential is not diagonal.

We compare three computations of b_1, b_2 at the same point:
  A. the formula of Z. Lu, computed exactly (SymPy) from the potential;
  B. the program (coefficient_bergman_kahler), after normalisation of the coordinates;
  C. a direct NUMERICAL extraction of the Bergman kernel P_p(x, x), which uses neither the
     program nor Lu's formula (about 20 s more).

Metric.  φ = log(1 + |z1|² + |z2|²) + ε χ(μ1, μ2),   μ_i = |z_i|² / (1 + |z1|² + |z2|²),
         χ(m1, m2) = m1² + 2 m1 m2 + m2³,   ε = 1/4.
The μ_i are the components of the Fubini–Study moment map: χ(μ) is a smooth function
on ℂP², so φ defines a metric on O(1); it is positive for ε = 1/4
(checked numerically while designing the test).
Point: z0 = (1/2, 1).  Conventions: ω = (i/2π) ∂∂̄φ, volume ω²/2!, P_p(x,x) = Σ b_k p^{2-k}.

Dependencies: python-flint, sympy, numpy, mpmath.
Run:  python tests/tests_cp2_torique.py            (A, B and C, ~45 s)
      python tests/tests_cp2_torique.py --rapide   (A and B only, ~20 s)
(« --rapide » (French for "fast") is a command-line option: the program reads it in the list sys.argv.)

Reading the output:
  A. « ℂP² … calibration: True » checks the conventions of Lu's formula on ℂP²; then the
     values of b_1, b_2 (Lu's formula) at the point z0, to 20 digits.
  B. For two normalisations of the coordinates (A, and A followed by a rotation), b_1 and b_2 of the
     program and their gap to Lu: True if the gap is < 1e-30 (the coefficients containing √π
     are approximated by fractions with 60 digits, hence a nonzero but tiny gap).
  C. Check at ε = 0 (P_p = (p+1)(p+2) up to 1e-15; 50 machine ε if np.longdouble is only a
     float64, as on Apple Silicon Macs), then b_1, b_2 extracted numerically, their
     spread between three fits, and the gap to the program: True if < 3e-9 for b_1 and
     < 1e-5 for b_2.
The last line in brackets is the total time; summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import sys
import time
import itertools
import numpy as np
import sympy as sp
import mpmath as mp
import flint
from sympy.polys.rings import ring
from sympy import QQ
from kernelcalculus.geometrie import modele_kahler, coefficient_bergman_kahler
from kernelcalculus.affichage import en_sympy

EPS = sp.Rational(1, 4)
X1, X2 = sp.Rational(1, 2), sp.Integer(1)          # le point z0


def chi(m1, m2):
    return m1**2 + 2 * m1 * m2 + m2**3


# =====================================================================================
# 1. Développement de Taylor EXACT de φ en z0, jusqu'au degré 6
#    φ(z0 + ζ) = Σ c_{a,b} ζ^a η^b, où η joue le rôle de conj(ζ) (variable indépendante).
#    Pour b_2, les degrés ≤ 6 suffisent.
# =====================================================================================
ze1, ze2, et1, et2 = sp.symbols("ze1 ze2 et1 et2")
GENS = [ze1, ze2, et1, et2]
D = 6
# « ring » : polynômes creux de SymPy à coefficients rationnels (bien plus rapides que les
# expressions SymPy ordinaires pour développer des séries)
RING, rz1, rz2, re1, re2 = ring("ze1,ze2,et1,et2", QQ)


def _tronquer(P, d):
    """Garde les monômes de degré total ≤ d."""
    return RING({m: c for m, c in P.items() if sum(m) <= d})


def taylor_phi():
    x1, x2, e = QQ(1, 2), QQ(1), QQ(1, 4)
    z1, z2, w1, w2 = x1 + rz1, x2 + rz2, x1 + re1, x2 + re2
    S0 = 1 + x1**2 + x2**2
    q = (z1 * w1 + z2 * w2 - (x1**2 + x2**2)) * (1 / S0)     # S = S0 (1 + q), q sans constante
    logS, invS, qm = RING(0), RING(1), RING(1)
    for m in range(1, D + 1):                                  # log(1+q) et 1/(1+q) en séries
        qm = _tronquer(qm * q, D)
        logS += QQ((-1)**(m + 1), m) * qm
        invS += (-1)**m * qm
    invS = invS * (1 / S0)
    mu1 = _tronquer(z1 * w1 * invS, D)
    mu2 = _tronquer(z2 * w2 * invS, D)
    # la constante log S0 est omise (elle ne change pas la métrique)
    return _tronquer(logS + e * chi(mu1, mu2), D).as_expr(*GENS)


# =====================================================================================
# 2. Partie A : formule de Lu, exacte
#    g_{i j̄} = ∂_i ∂_j̄ φ,  Ric_{i j̄} = -∂_i ∂_j̄ log det g,  ρ = g^{i j̄} Ric_{i j̄},
#    Δf = g^{i j̄} ∂_i ∂_j̄ f,  R_{i j̄ k l̄} = -∂_k ∂_l̄ g_{i j̄} + g^{p q̄} ∂_k g_{i q̄} ∂_l̄ g_{p j̄},
#    b_1 = ρ/2,  b_2 = Δρ/3 + (|R|² - 4|Ric|² + 3ρ²)/24   (normes pour la métrique g).
# =====================================================================================
def _trunc(expr, gens, d):
    P = sp.Poly(sp.expand(expr), *gens)
    return sp.Add(*[c * sp.Mul(*[g**e for g, e in zip(gens, m)]) for m, c in P.terms() if sum(m) <= d])


def _en0(expr, gens):
    return sp.expand(expr).subs({g: 0 for g in gens})


def lu_b1_b2(phi, zs, ws):
    n = len(zs)
    gens = list(zs) + list(ws)
    G = sp.Matrix(n, n, lambda i, j: sp.diff(phi, zs[i], ws[j]))          # g_{i j̄}
    G0 = G.applyfunc(lambda e: _en0(e, gens))
    G0inv = G0.inv()
    E = (G - G0).applyfunc(sp.expand)
    # log det g = log det G0 + log(1 + e), développé en série (degré ≤ 4 utile)
    e = _trunc(sp.expand(G.det() / G0.det() - 1), gens, 4)
    ld, em = 0, 1
    for m in range(1, 5):
        em = _trunc(em * e, gens, 4)
        ld += sp.Rational((-1)**(m + 1), m) * em
    Ric = sp.Matrix(n, n, lambda i, j: -sp.diff(ld, zs[i], ws[j]))
    # g^{-1} = Σ_m (-G0^{-1} E)^m G0^{-1}, tronqué au degré 2
    X = (-G0inv * E).applyfunc(lambda t: _trunc(t, gens, 2))
    Ginv, Xm = G0inv, sp.eye(n)
    for m in range(1, 3):
        Xm = (Xm * X).applyfunc(lambda t: _trunc(t, gens, 2))
        Ginv = Ginv + Xm * G0inv
    rho = _trunc(sum(Ginv[j, i] * Ric[i, j] for i in range(n) for j in range(n)), gens, 2)
    rho0 = _en0(rho, gens)
    lap_rho0 = sum(G0inv[j, i] * _en0(sp.diff(rho, zs[i], ws[j]), gens) for i in range(n) for j in range(n))
    Ric0 = Ric.applyfunc(lambda t: _en0(t, gens))
    dG = {(i, j, k): _en0(sp.diff(G[i, j], zs[k]), gens) for i, j, k in itertools.product(range(n), repeat=3)}
    dGb = {(i, j, l): _en0(sp.diff(G[i, j], ws[l]), gens) for i, j, l in itertools.product(range(n), repeat=3)}
    R = {}
    for i, j, k, l in itertools.product(range(n), repeat=4):
        R[i, j, k, l] = sp.expand(-_en0(sp.diff(G[i, j], zs[k], ws[l]), gens)
                                  + sum(G0inv[q, p] * dG[i, q, k] * dGb[p, j, l]
                                        for p in range(n) for q in range(n)))
    # |R|² et |Ric|² : contraction avec g^{-1} en 0 (pas besoin de repère unitaire)
    R2 = sum(r * sp.conjugate(s) * G0inv[a, i] * G0inv[j, b] * G0inv[c, k] * G0inv[l, d]
             for (i, j, k, l), r in R.items() if r != 0
             for (a, b, c, d), s in R.items() if s != 0)
    Ric2 = sum(Ric0[i, j] * sp.conjugate(Ric0[a, b]) * G0inv[a, i] * G0inv[j, b]
               for i, j, a, b in itertools.product(range(n), repeat=4))
    b1 = sp.nsimplify(rho0 / 2)
    b2 = sp.simplify(lap_rho0 / 3 + (R2 - 4 * Ric2 + 3 * rho0**2) / 24)
    return b1, b2


# =====================================================================================
# 3. Partie B : le programme
#    La partie quadratique de φ en z0 est Σ H_{ij} ζ_i η_j.  On pose ζ = A w avec
#    A = √π (L^{-1})^T, H = L L^T (Cholesky ; ici H est réelle) : alors la partie
#    quadratique devient π|w|².  Les coefficients de ψ (contenant √π) sont approchés par
#    des fractions à ~60 chiffres, ce qui suffit largement.
# =====================================================================================
w1, w2, v1, v2 = sp.symbols("w1 w2 v1 v2")        # v = conj(w)


def fraction(x):
    """Nombre SymPy (évalué à 60 chiffres) -> fraction flint exacte."""
    num, den = sp.Rational(sp.N(x, 60)).as_numer_denom()
    return flint.fmpq(int(num), int(den))


def psi_programme(P, A):
    sub = {ze1: A[0, 0] * w1 + A[0, 1] * w2, ze2: A[1, 0] * w1 + A[1, 1] * w2,
           et1: A[0, 0] * v1 + A[0, 1] * v2, et2: A[1, 0] * v1 + A[1, 1] * v2}   # A réelle
    Q = sp.Poly(sp.expand(P.xreplace(sub)), w1, w2, v1, v2)
    M = modele_kahler(n=2)
    psi = M.zero
    for (a1, a2, c1, c2), c in Q.terms():
        if a1 + a2 == 0 or c1 + c2 == 0 or a1 + a2 + c1 + c2 <= 2:
            # Termes « pluriharmoniques » (sans w ou sans conj(w) : ils ne changent pas
            # la métrique, car ∂∂̄ les annule) et partie quadratique π|w|² : on les saute.
            continue
        psi += fraction(c) * M.z[0]**a1 * M.z[1]**a2 * M.zb[0]**c1 * M.zb[1]**c2
    return M, psi


# =====================================================================================
# 4. Partie C : extraction numérique de P_p(x0, x0)
#    Les monômes z^α (|α| ≤ p) forment une base orthogonale de H⁰(ℂP², O(p)).  En
#    coordonnées toriques t_i = log|z_i|² (t = t0 + u) :
#        P_p(x0,x0) = Σ_α 1 / I_α,   I_α = ∫_{R²} exp(α·u - p (F(t0+u) - F(t0))) det Hess F du,
#    où F(t) = φ.  Les intégrales sont calculées par la méthode des trapèzes (convergence
#    très rapide pour une intégrande analytique à décroissance gaussienne), en « long double »
#    (≈ 19 chiffres).  En écrivant α = p μ0 + β (μ0 = ∇F(t0)), l'intégrande est
#    exp(β·u) G(u), G(u) = exp(-p(F - F0 - μ0·u)) det Hess F : toutes les intégrales d'une
#    fenêtre de α s'obtiennent par un seul produit de matrices E1 · G · E2^T.  On ne garde que
#    les α dont le poids dépasse e^{-50} (au-delà, ils sont sous la précision de calcul).
# =====================================================================================
LD = np.longdouble
u1s, u2s = sp.symbols("u1 u2")


def F_u(eps):
    Y1, Y2 = X1**2 * sp.exp(u1s), X2**2 * sp.exp(u2s)
    S = 1 + Y1 + Y2
    return sp.log(S) + eps * chi(Y1 / S, Y2 / S)


def fonctions(eps):
    """F, det Hess F (fonctions numériques rapides), ∇F(t0) et Hess F(t0).
    sp.lambdify transforme une formule SymPy en fonction Python qui calcule avec numpy."""
    F = F_u(eps)
    H = sp.Matrix([[sp.diff(F, a, b) for b in (u1s, u2s)] for a in (u1s, u2s)])
    f = sp.lambdify((u1s, u2s), F, "numpy")
    fd = sp.lambdify((u1s, u2s), H[0, 0] * H[1, 1] - H[0, 1]**2, "numpy")   # det (sans simplification)
    mu0 = np.array([float(sp.diff(F, v).subs({u1s: 0, u2s: 0})) for v in (u1s, u2s)])
    mu0_ld = np.array([LD(str(sp.N(sp.diff(F, v).subs({u1s: 0, u2s: 0}), 25))) for v in (u1s, u2s)])
    H0 = np.array(sp.N(H.subs({u1s: 0, u2s: 0}), 20).tolist(), dtype=float)
    return f, fd, mu0, mu0_ld, H0


def P_p(p, fonc, seuil=50.0):
    f, fd, mu0, mu0_ld, H0 = fonc
    K = np.linalg.inv(H0)
    # fenêtre des α : boîte contenant l'ellipse β^T K β ≤ 2 p seuil
    r = np.sqrt(2 * seuil * p * np.diag(H0))
    a1 = np.arange(max(0, int(np.floor(p * mu0[0] - r[0]))), int(np.ceil(p * mu0[0] + r[0])) + 1)
    a2 = np.arange(max(0, int(np.floor(p * mu0[1] - r[1]))), int(np.ceil(p * mu0[1] + r[1])) + 1)
    # grille en u : demi-largeur Dm, pas h (h ≪ largeur de la gaussienne 1/√(p λmax))
    Dm = 3.2 * np.sqrt(2 * seuil * np.diag(K) / p)
    h = 1 / np.sqrt(p * np.linalg.eigvalsh(H0).max()) / 4
    g1 = np.arange(-int(np.ceil(Dm[0] / h)), int(np.ceil(Dm[0] / h)) + 1, dtype=LD) * LD(h)
    g2 = np.arange(-int(np.ceil(Dm[1] / h)), int(np.ceil(Dm[1] / h)) + 1, dtype=LD) * LD(h)
    U1, U2 = np.meshgrid(g1, g2, indexing="ij")
    G = np.exp(-LD(p) * (f(U1, U2) - f(LD(0), LD(0)) - mu0_ld[0] * U1 - mu0_ld[1] * U2)) * fd(U1, U2)
    B1 = a1.astype(LD) - LD(p) * mu0_ld[0]
    B2 = a2.astype(LD) - LD(p) * mu0_ld[1]
    # « @ » est le produit matriciel de numpy ; np.outer(x, y) est la matrice (x_i y_j).
    # I[i, j] = Σ_{k,l} exp(B1_i g1_k) G[k, l] exp(B2_j g2_l) h²  (méthode des trapèzes)
    I = (np.exp(np.outer(B1, g1)) @ G @ np.exp(np.outer(B2, g2)).T) * LD(h) * LD(h)
    Bm1, Bm2 = np.meshgrid(B1.astype(float), B2.astype(float), indexing="ij")
    q = (K[0, 0] * Bm1**2 + 2 * K[0, 1] * Bm1 * Bm2 + K[1, 1] * Bm2**2) / (2 * p)
    A1m, A2m = np.meshgrid(a1, a2, indexing="ij")
    garde = (q <= seuil) & (A1m + A2m <= p)
    return np.sum(1 / I[garde])


def ajuster(vals, J):
    """Moindres carrés (QR, 40 chiffres) : P_p/p² - 1 = Σ_{j=1..J} b_j p^{-j}."""
    mp.mp.dps = 40
    ps = sorted(vals)
    A = mp.matrix(len(ps), J)
    y = mp.matrix(len(ps), 1)
    for i, p in enumerate(ps):
        for j in range(1, J + 1):
            A[i, j - 1] = (mp.mpf(400) / p)**j        # variable réduite 400/p (bon conditionnement)
        y[i] = mp.mpf(str(vals[p])) / mp.mpf(p)**2 - 1
    x, _ = mp.qr_solve(A, y)
    return [x[j - 1] * mp.mpf(400)**j for j in range(1, 3)]


# =====================================================================================
if __name__ == "__main__":
    rapide = "--rapide" in sys.argv
    t0 = time.perf_counter()
    P = taylor_phi()

    print("A. Lu's formula (exact)")
    Z1, Z2, W1, W2 = sp.symbols("Z1 Z2 W1 W2")
    fs = lambda q: sum(sp.Rational((-1)**(m + 1), m) * q**m for m in range(1, 7))   # log(1+q)
    print("  ℂP² Fubini–Study calibration (b_1, b_2) = (3, 2):",
          lu_b1_b2(_trunc(fs(Z1 * W1 + Z2 * W2), [Z1, Z2, W1, W2], 6), [Z1, Z2], [W1, W2]) == (3, 2))
    b1L, b2L = lu_b1_b2(P, [ze1, ze2], [et1, et2])
    print(f"  b_1 = {sp.N(b1L, 20)},  b_2 = {sp.N(b2L, 20)}")

    print("\nB. Program")
    H = sp.Matrix(2, 2, lambda i, j: sp.Poly(P, *GENS).coeff_monomial([ze1, ze2][i] * [et1, et2][j]))
    print("  complex Hessian at z0:", H.tolist(), "(not diagonal)")
    L = H.cholesky(hermitian=False)
    A = sp.sqrt(sp.pi) * (L.T).inv()
    # Deuxième normalisation : A suivie d'une rotation réelle.  Une rotation est unitaire, donc
    # la partie quadratique reste π|w|² : c'est un autre choix de coordonnées admissible, et
    # b_k (qui ne dépend que du point) ne doit pas changer.
    rot = sp.Matrix([[sp.cos(1), -sp.sin(1)], [sp.sin(1), sp.cos(1)]])
    for nom, AA in [("A", A), ("A·rotation", A * rot)]:
        M, psi = psi_programme(P, AA)
        for k, ref in ((1, b1L), (2, b2L)):
            val = sp.N(en_sympy(M, coefficient_bergman_kahler(M, psi, k)), 40)
            ecart = abs(val - sp.N(ref, 40))
            print(f"  normalisation {nom}: b_{k} = {sp.N(val, 20)}, gap to Lu = {float(ecart):.1e}: {ecart < 1e-30}")

    if not rapide:
        print("\nC. Numerical extraction of P_p(x0, x0), p = 400, 500, …, 2000")
        fe = fonctions(EPS)
        f0 = fonctions(0)
        ex = [(p + 1) * (p + 2) for p in (400, 1000)]
        err = max(abs(P_p(p, f0) - e) / e for p, e in zip((400, 1000), ex))
        # Sur certaines machines (Mac Apple Silicon), np.longdouble = float64 : la tolérance
        # suit alors la précision réelle des calculs (50 ε_machine ≈ 1e-14).
        tol = max(1e-15, 50 * float(np.finfo(LD).eps))
        print(f"  check ε = 0: P_p = (p+1)(p+2) up to {float(err):.0e} (tolerance {tol:.0e}): {err < tol}")
        vals = {p: P_p(p, fe) for p in range(400, 2001, 100)}
        fits = [ajuster(vals, J) for J in (5, 6, 7)]
        b1n, b2n = fits[1]
        d1 = max(abs(f[0] - b1n) for f in fits)
        d2 = max(abs(f[1] - b2n) for f in fits)
        print(f"  numerical b_1 = {mp.nstr(b1n, 12)} (spread {mp.nstr(d1, 1)}), "
              f"gap to the program {mp.nstr(abs(b1n - sp.N(b1L, 30)), 1)}: {abs(b1n - sp.N(b1L, 30)) < 3e-9}")
        print(f"  numerical b_2 = {mp.nstr(b2n, 10)} (spread {mp.nstr(d2, 1)}), "
              f"gap to the program {mp.nstr(abs(b2n - sp.N(b2L, 30)), 1)}: {abs(b2n - sp.N(b2L, 30)) < 1e-5}")
    print(f"\n[{time.perf_counter() - t0:.0f} s]")
    fin()
