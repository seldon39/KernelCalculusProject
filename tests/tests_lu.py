"""
Check of b_1 and b_2 against the formula of Z. Lu (Amer. J. Math. 122 (2000)):

        b_1 = ρ/2,
        b_2 = (1/3) Δρ + (1/24) ( |R|² − 4 |Ric|² + 3 ρ² ),

in the units where  ω = (i/2π) g_{i j̄} dz_i ∧ dz̄_j,  that is  g_{i j̄} = ∂_i ∂_j̄ φ  here.
Conventions (checked on ℂPⁿ and on radial potentials, see part A):
    R_{i j̄ k l̄} = −∂_k ∂_l̄ g_{i j̄} + g^{p q̄} ∂_k g_{i q̄} ∂_l̄ g_{p j̄}
    Ric_{i j̄}   = −∂_i ∂_j̄ log det g
    ρ           = g^{i j̄} Ric_{i j̄}
    Δ f         = g^{i j̄} ∂_i ∂_j̄ f
    |Ric|²      = g^{i l̄} g^{k j̄} Ric_{i j̄} Ric_{k l̄}
    |R|²        = g^{i q̄} g^{p j̄} g^{k s̄} g^{r l̄} R_{i j̄ k l̄} R_{p q̄ r s̄}
(the last one uses conj(R_{q p̄ s r̄}) = R_{p q̄ r s̄}, true for a Kähler metric).

The computation is done entirely with SymPy from the potential: it reuses
nothing from the engine (only the potential ψ is shared). z and z̄ are treated as
independent variables (Wirtinger derivatives); the coefficients of ψ are real.

Run:  python tests/tests_lu.py        (requires sympy; about 3 minutes)

Parts:
  A. Calibration of the conventions on cases where b_1, b_2 are known: ℂP¹, ℂP², ℂP³ (Fubini–Study)
     and a symbolic radial potential.
  B. The real check: NON-radial potentials, with symbolic coefficients (n = 1) or random
     complete ones up to degree 6 (n = 1, 2).
  C. Potentials with COMPLEX coefficients (x + i y in front of z^a z̄^b, x − i y in front of z^b z̄^a), n = 1, 2.

Reading the output: for each potential, a line « b_1: program = Lu: True  b_2: program =
Lu: True » followed by the computation times [Lu/SymPy … s | program … s]; in case of failure, the two
values are printed below.  Summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import random, time
from itertools import product
import flint
import sympy as sp
from kernelcalculus.geometrie import modele_kahler, coefficient_bergman_kahler


# ---------------------------------------------------------------------------
#  Partie « Lu » : invariants de courbure au point 0, avec SymPy
# ---------------------------------------------------------------------------

def _tronquer(expr, variables, D):
    """Garde les termes de degré total ≤ D en les variables (z, z̄)."""
    P = sp.Poly(sp.expand(expr), *variables)
    return sum((c * sp.prod([v**k for v, k in zip(variables, m)])
                for m, c in P.terms() if sum(m) <= D), sp.Integer(0))


def invariants_lu(phi, Z, Zb, D=4):
    """
    ρ, Δρ, |R|², |Ric|² en 0 pour le potentiel phi (expression SymPy en Z, Zb).

    Seules les dérivées d'ordre ≤ 4 en 0 interviennent (Δρ = dérivées 4-ièmes de
    log det g) : on développe donc g^{-1} et log det g en séries tronquées au degré D = 4,
    à partir de g = g0 + E (g0 = g(0) constant, E(0) = 0) :
        g^{-1}    = Σ_m (-g0^{-1} E)^m g0^{-1}
        log det g = log det g0 + Σ_{m≥1} (-1)^{m+1}/m · tr((g0^{-1} E)^m).
    """
    n = len(Z)
    V = list(Z) + list(Zb)
    en0 = {v: 0 for v in V}
    g = sp.Matrix(n, n, lambda i, j: _tronquer(sp.diff(phi, Z[i], Zb[j]), V, D + 2))
    g0 = g.subs(en0)
    g0inv = g0.inv()
    A = (g0inv * (g - g0)).applyfunc(lambda x: _tronquer(x, V, D))       # g0^{-1} E, nul en 0
    ginv, puiss = g0inv, sp.eye(n)
    logdet = sp.Integer(0)
    for m in range(1, D + 1):
        puiss = (puiss * A).applyfunc(lambda x: _tronquer(x, V, D))
        ginv = ginv + ((-1) ** m * puiss * g0inv).applyfunc(lambda x: _tronquer(x, V, D))
        logdet = logdet + sp.Rational((-1) ** (m + 1), m) * puiss.trace()
    logdet = _tronquer(logdet, V, D)
    Ric = sp.Matrix(n, n, lambda i, j: -sp.diff(logdet, Z[i], Zb[j]))   # degré ≤ D-2
    rho = _tronquer(sum(ginv[j, i] * Ric[i, j] for i in range(n) for j in range(n)), V, D - 2)
    lap = sum(ginv[j, i].subs(en0) * sp.diff(rho, Z[i], Zb[j]).subs(en0) for i in range(n) for j in range(n))
    G = ginv.subs(en0)
    Gi = lambda i, j: G[j, i]          # g^{i j̄} en 0
    RicG = Ric.subs(en0)
    ric2 = sum(Gi(i, l) * Gi(k, j) * RicG[i, j] * RicG[k, l]
               for i, j, k, l in product(range(n), repeat=4))
    dg = {(i, j, k): sp.diff(g[i, j], Z[k]).subs(en0) for i, j, k in product(range(n), repeat=3)}
    dgb = {(i, j, l): sp.diff(g[i, j], Zb[l]).subs(en0) for i, j, l in product(range(n), repeat=3)}
    R = {}
    for i, j, k, l in product(range(n), repeat=4):
        R[i, j, k, l] = (-sp.diff(g[i, j], Z[k], Zb[l]).subs(en0)
                         + sum(Gi(p, q) * dg[i, q, k] * dgb[p, j, l] for p, q in product(range(n), repeat=2)))
    R2 = sum(Gi(i, q) * Gi(p, j) * Gi(k, s) * Gi(r, l) * R[i, j, k, l] * R[p, q, r, s]
             for i, j, k, l, p, q, r, s in product(range(n), repeat=8))
    return sp.simplify(rho.subs(en0)), sp.simplify(lap), sp.simplify(R2), sp.simplify(ric2)


def b1_b2_lu(phi, Z, Zb):
    rho, lap, R2, ric2 = invariants_lu(phi, Z, Zb)
    return sp.simplify(rho / 2), sp.simplify(lap / 3 + (R2 - 4 * ric2 + 3 * rho**2) / 24)


# ---------------------------------------------------------------------------
#  Conversion flint -> SymPy (pour comparer)
# ---------------------------------------------------------------------------

def vers_sympy(M, p, Z=None, Zb=None):
    """Polynôme flint (z, z̄, pi, ipi, paramètres après 't') -> expression SymPy."""
    n = M.n
    noms = M.parametres[1:]
    res = 0
    for e, c in p.to_dict().items():
        t = sp.Rational(int(c.p), int(c.q)) * sp.pi**(int(e[4 * n]) - int(e[4 * n + 1]))
        for i in range(n):
            if Z is not None:
                t *= Z[i]**int(e[i]) * Zb[i]**int(e[n + i])
        for j, nom in enumerate(noms):
            t *= (sp.I if nom == "I" else sp.Symbol(nom))**int(e[4 * n + 3 + j])
        res += t
    return sp.expand(res)


def comparer(nom, M, psi):
    n = M.n
    Z, Zb = sp.symbols(f"z1:{n + 1}"), sp.symbols(f"zb1:{n + 1}")
    phi = sp.pi * sum(Z[i] * Zb[i] for i in range(n)) + vers_sympy(M, psi, Z, Zb)
    t0 = time.perf_counter()
    lu1, lu2 = b1_b2_lu(phi, Z, Zb)
    t_lu = time.perf_counter() - t0
    t0 = time.perf_counter()
    b1 = vers_sympy(M, coefficient_bergman_kahler(M, psi, 1))
    b2 = vers_sympy(M, coefficient_bergman_kahler(M, psi, 2))
    t_prog = time.perf_counter() - t0
    ok1 = sp.simplify(b1 - lu1) == 0
    ok2 = sp.simplify(b2 - lu2) == 0
    print(f"  {nom}\n      b_1: program = Lu: {ok1}      b_2: program = Lu: {ok2}"
          f"      [Lu/SymPy {t_lu:.1f} s | program {t_prog:.2f} s]")
    if not (ok1 and ok2):
        print("      program:", b1, "|", b2, "\n      Lu     :", lu1, "|", lu2)
    return ok1 and ok2


def psi_aleatoire(M, dmax, graine, complexe=False):
    """Potentiel réel aléatoire : tous les monômes z^a z̄^b + z^b z̄^a (a≠0, b≠0), 3 ≤ degré ≤ dmax."""
    random.seed(graine)
    n = M.n
    psi = M.zero
    for e in product(range(dmax + 1), repeat=2 * n):
        a, b = e[:n], e[n:]
        if not (3 <= sum(e) <= dmax) or not any(a) or not any(b) or a > b:
            continue
        c = flint.fmpq(random.randint(-4, 4), random.randint(1, 3))
        m1 = m2 = M.un
        for i in range(n):
            m1 = m1 * M.z[i]**a[i] * M.zb[i]**b[i]
            m2 = m2 * M.z[i]**b[i] * M.zb[i]**a[i]
        if complexe and a != b:                      # coefficient complexe x + i y et son conjugué
            y = flint.fmpq(random.randint(-4, 4), random.randint(1, 3))
            I = M.par["I"]
            psi = psi + (c + y * I) * m1 + (c - y * I) * m2
        else:
            psi = psi + c * (m1 + (m2 if a != b else 0))
    return psi


if __name__ == "__main__":
    print("A. Conventions of Lu's formula, checked on known cases")
    for n in (1, 2, 3):
        M = modele_kahler(n)
        S = sum((M.z[i] * M.zb[i] for i in range(n)), M.zero)
        comparer(f"ℂP{n} Fubini–Study (b_1 = {n*(n+1)//2}, b_2 = e_2(1..{n}))", M,
                 sum(((M.pi * S) ** m * flint.fmpq((-1) ** (m + 1), m) for m in range(2, 4)), M.zero))
    M = modele_kahler(1, parametres=["f2", "f3"])
    zz = M.z[0] * M.zb[0]
    comparer("symbolic radial potential f(π|z|²)", M,
             M.par["f2"] * (M.pi * zz) ** 2 + M.par["f3"] * (M.pi * zz) ** 3)

    print("\nB. NON-radial potentials (the real check)")
    M = modele_kahler(1, parametres=["c", "d", "e", "f"])
    Z, Zb = M.z[0], M.zb[0]
    comparer("n=1, symbolic coefficients (degrees 3 to 6)", M,
             M.par["c"] * (Z**2 * Zb + Z * Zb**2) + M.par["d"] * (Z**3 * Zb + Z * Zb**3)
             + M.par["e"] * Z**2 * Zb**2 + M.par["f"] * (Z**4 * Zb**2 + Z**2 * Zb**4))
    M = modele_kahler(1)
    for g in (1, 2):
        comparer(f"n=1, complete random potential (seed {g})", M, psi_aleatoire(M, 6, g))
    M = modele_kahler(2)
    for g in (1, 2):
        comparer(f"n=2, complete random potential (seed {g})", M, psi_aleatoire(M, 6, g))

    print("\nC. COMPLEX coefficients (x + i y for z^a z̄^b, x - i y for z^b z̄^a)")
    M = modele_kahler(1, avec_i=True)
    comparer("n=1, complete random complex potential", M, psi_aleatoire(M, 6, 3, complexe=True))
    M = modele_kahler(2, avec_i=True)
    comparer("n=2, complete random complex potential", M, psi_aleatoire(M, 6, 4, complexe=True))
    fin()
