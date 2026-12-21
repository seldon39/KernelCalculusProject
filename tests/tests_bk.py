"""
Tests of geometrie.py: b_k computed automatically from a Kähler potential.
Run:  python tests/tests_bk.py        (requires sympy for test B)

A. ℂPⁿ, Fubini–Study: P_p(x,x) = (p+1)…(p+n)  =>  b_k = e_k(1,…,n).
B. Radial potential φ = f(π|z|²), f(s) = s + f_2 s² + …, f_m SYMBOLIC: at z = 0,
   P_p(0) = 1/N_0,  N_0 = ∫_0^∞ e^{-pu} g'(u) du  (u = f(s), g = s f'(s)),
   expanded exactly by Watson's lemma (independent computation, SymPy).
C. Non-radial potential (n = 1, 2): F_{2r+1}(0,0) = 0 and b_1 = r^X/(8π),
   r^X(x_0) = -4 Σ_i ∂_i∂_ī log det H (0).
D. Product ℂ × ℂ (n = 2): b_k(product) = Σ_{i+j=k} b_i(1) b_j(2).
E. Internal computation without π (coordinates u = √π z, model a = 2, used by default by
   coefficient_bergman_kahler) against the direct computation in the model with π (a = 2π): same b_1, b_2
   for three potentials, including coefficients containing powers of π.

Independent references: A is an exact formula (dimension of the space of sections of O(p)); B a separate
SymPy computation (Watson's lemma), which shares only the potential with the program; C the scalar
curvature computed directly from ψ (function b1_par_courbure); D the exact identity
P_p(product) = P_p(factor 1)·P_p(factor 2); E two different computation paths inside the program.

Reading the output: each check ends with True (passed) or False (failed); the
computed values are printed before it (« b_2 = 2  (expected 2) »); [0.01 s]: computation time;
summary from fin() at the end.  In the printed polynomials, ipi stands for 1/π.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import time
from itertools import combinations
from math import prod
import flint
import sympy as sp
import kernelcalculus.noyau as nx
from kernelcalculus.geometrie import modele_kahler, coefficient_bergman_kahler, operateurs_kahler
from kernelcalculus.recurrence import calculer_J


def chrono(f, *args):
    # appelle f(*args) (les arguments sont « déballés ») et renvoie (résultat, durée en secondes)
    t0 = time.perf_counter()
    r = f(*args)
    return r, time.perf_counter() - t0


# ---------- A. ℂPⁿ ----------
print("A. ℂPⁿ, Fubini–Study:  φ = log(1 + π Σ|z_i|²)")
for n, kmax in [(1, 4), (2, 4), (3, 3), (4, 2)]:
    M = modele_kahler(n)
    S = sum((M.z[i] * M.zb[i] for i in range(n)), M.zero)
    for k in range(1, kmax + 1):
        psi = sum(((M.pi * S) ** m * flint.fmpq((-1) ** (m + 1), m) for m in range(2, k + 2)), M.zero)
        bk, dt = chrono(coefficient_bergman_kahler, M, psi, k)
        # e_k(1, …, n) : somme des produits de k entiers distincts de {1, …, n}
        # (combinations(L, k) : les sous-ensembles à k éléments de L ; prod : produit de leurs éléments)
        attendu = sum(prod(c) for c in combinations(range(1, n + 1), k)) if k <= n else 0
        print(f"  n={n}: b_{k} = {bk}  (expected {attendu}): {bk == M.constante(attendu)}   [{dt:.2f} s]")

# ---------- B. Potentiel radial symbolique contre la méthode de Laplace ----------
print("\nB. Radial potential f(s) = s + f2 s² + f3 s³ + … (symbolic coefficients), at z = 0")


def bk_laplace(kmax):
    """b_1..b_kmax exacts par le lemme de Watson (SymPy)."""
    s, u, h = sp.symbols("s u h")
    fs = sp.symbols(f"f2:{kmax + 3}")
    N = kmax + 2
    f = s + sum(fs[m - 2] * s**m for m in range(2, N + 1))
    # inversion de u = f(s) en série : s = u + c_2 u² + …
    S = u
    for _ in range(N):
        S = sp.expand(u - (f.subs(s, S) - S))
        S = sp.series(S, u, 0, N + 1).removeO()
    g = sp.series((s * sp.diff(f, s)).subs(s, S), u, 0, N + 1).removeO()
    gam = [sp.expand(g.coeff(u, j)) for j in range(N + 1)]
    # N_0 ~ Σ_j j! γ_j p^{-j} ;  P_p(0) = 1/N_0 = p Σ_k b_k p^{-k}   (h = 1/p)
    serie = sum(sp.factorial(j) * gam[j] * h**(j - 1) for j in range(1, N + 1))
    inv = sp.series(1 / serie, h, 0, kmax + 1).removeO()
    return fs, [sp.expand(inv.coeff(h, k)) for k in range(kmax + 1)]


def flint_vers_sympy(M, p, noms):
    """Convertit un polynôme flint (variables pi, ipi, paramètres) en expression SymPy."""
    ipos = 4 * M.n
    res = 0
    for e, c in p.to_dict().items():
        terme = sp.Rational(int(c.p), int(c.q)) * sp.pi**(int(e[ipos]) - int(e[ipos + 1]))
        for j, nom in enumerate(noms):
            terme *= sp.Symbol(nom)**int(e[ipos + 3 + j])
        res += terme
    return sp.expand(res)


KMAX = 3
fs, b_lap = bk_laplace(KMAX)
noms = [str(f) for f in fs]
M = modele_kahler(1, parametres=noms)
zz = M.z[0] * M.zb[0]
for k in range(1, KMAX + 1):
    psi = sum((M.par[f"f{m}"] * (M.pi * zz) ** m for m in range(2, k + 2)), M.zero)
    bk, dt = chrono(coefficient_bergman_kahler, M, psi, k)
    ok = sp.expand(flint_vers_sympy(M, bk, noms) - b_lap[k]) == 0
    print(f"  b_{k} = {b_lap[k]}\n      program = Laplace: {ok}   [{dt:.2f} s]")

# ---------- C. Potentiel non radial ----------
print("\nC. Non-radial potential")


def b1_par_courbure(M, psi):
    """r^X(0)/(8π) avec r^X = -4 Σ_i ∂_i∂_ī log det H,  H = I + (1/π)∂∂̄ψ ; calcul exact en 0."""
    n = M.n
    E = [[M.normaliser(psi.derivative(i).derivative(n + j) * M.ipi) for j in range(n)] for i in range(n)]
    # log det(I+E) = tr E - tr(E²)/2 + …  ; en 0 seules les dérivées secondes comptent,
    # donc tr E - tr(E²)/2 suffit (E s'annule en 0 car ψ = O(|z|³)).
    trE = sum((E[i][i] for i in range(n)), M.zero)
    trE2 = sum((E[i][j] * E[j][i] for i in range(n) for j in range(n)), M.zero)
    logdet = M.normaliser(trE - trE2 * flint.fmpq(1, 2))
    lap = sum((logdet.derivative(i).derivative(n + i) for i in range(n)), M.zero)
    r0 = nx.valeur_en_zero(M, M.normaliser(lap * (-4)))
    return M.normaliser(r0 * M.ipi * flint.fmpq(1, 8))


for n in (1, 2):
    M = modele_kahler(n, parametres=["c", "d", "e"])
    c, d, e = M.par["c"], M.par["d"], M.par["e"]
    z, zb = M.z, M.zb
    if n == 1:
        psi = c * (z[0]**2 * zb[0] + z[0] * zb[0]**2) + d * z[0]**2 * zb[0]**2 + e * (z[0]**3 * zb[0] + z[0] * zb[0]**3)
    else:
        psi = (c * (z[0]**2 * zb[1] + z[1] * zb[0]**2) + d * z[0] * zb[0] * z[1] * zb[1]
               + e * (z[0] * z[1] * zb[0]**2 + z[0]**2 * zb[0] * zb[1]) + z[1]**2 * zb[1]**2)
    O = operateurs_kahler(M, psi, 4)
    pairs = all(nx.valeur_en_zero(M, calculer_J(M, r, O)).is_zero() for r in (1, 3))
    b1 = coefficient_bergman_kahler(M, psi, 1)
    ref = b1_par_courbure(M, psi)
    print(f"  n={n}: F_1(0,0) = F_3(0,0) = 0: {pairs}")
    print(f"  n={n}: b_1 = {b1}\n        = r^X/(8π): {b1 == ref}")

# ---------- D. Produit ℂ × ℂ ----------
print("\nD. Product (n = 2): ψ = ψ_1(z_1) + ψ_2(z_2)")
M1 = modele_kahler(1)
M2 = modele_kahler(2)
q1 = [flint.fmpq(1, 3), flint.fmpq(-2, 5)]         # f_2, f_3 du premier facteur
q2 = [flint.fmpq(-1, 2), flint.fmpq(1, 7)]         # f_2, f_3 du second
def radial(M, i, q):
    zz = M.z[i] * M.zb[i]
    return sum((q[m - 2] * (M.pi * zz) ** m for m in range(2, 4)), M.zero)
b_1 = [coefficient_bergman_kahler(M1, radial(M1, 0, q1), k) for k in range(3)]
b_2 = [coefficient_bergman_kahler(M1, radial(M1, 0, q2), k) for k in range(3)]
for k in (1, 2):
    bk, dt = chrono(coefficient_bergman_kahler, M2, radial(M2, 0, q1) + radial(M2, 1, q2), k)
    cauchy = sum((b_1[i] * b_2[k - i] for i in range(k + 1)), M1.zero)
    # les deux résultats vivent dans des modèles différents (n = 1 et n = 2) : on compare leurs textes
    print(f"  b_{k}(product) = {bk}, Σ b_i b_j = {cauchy}: {str(bk) == str(cauchy)}   [{dt:.2f} s]")

# ---------- E. Calcul interne sans π (coordonnées u = √π z) contre calcul direct avec π ----------
print("\nE. Internal computation without π against direct computation in the model with π")
import kernelcalculus.noyau as nx
from kernelcalculus.recurrence import calculer_tous_J
M = modele_kahler(1, parametres=["c", "d"])
Z, Zb, pi = M.z[0], M.zb[0], M.pi
cas = {
    "coefficients without π":         M.par["c"] * (Z**2 * Zb + Z * Zb**2) + M.par["d"] * Z**2 * Zb**2,
    "positive powers of π (r)":       pi**3 * M.par["c"] * (Z**2 * Zb + Z * Zb**2) + pi**5 * Z**2 * Zb**2 + M.par["d"] * Z**3 * Zb**3,
    "mixed powers of π":              M.ipi * (Z**2 * Zb + Z * Zb**2) + pi**4 * M.par["d"] * Z**2 * Zb**2,
}
for nom, psi in cas.items():
    for k in (1, 2):
        interne = coefficient_bergman_kahler(M, psi, k)
        direct = nx.valeur_en_zero(M, calculer_tous_J(M, 2 * k, operateurs_kahler(M, psi, 2 * k))[2 * k])
        print(f"  {nom:32s} b_{k} identical: {interne == M.normaliser(direct)}")

fin()
