"""
Tests of the pooled method (invariant subspace, Rayleigh–Schrödinger):
it must give EXACTLY the same polynomials J_r as the old method (words).
Run:  python tests/tests_mutualisation.py

The two methods:
  * calculer_tous_J (default method): recursion of Proposition 6.1 of the wiki
    (invariant subspace W, then projector W (W*W)^{-1} W*);
  * calculer_J_mots (reference): expansion of (4.1.89)–(4.1.91) of the book into products
    of operators P, O_j, L^{-k}P⊥ (« words »), term by term.
These are two different algorithms (the second has a number of terms exponential in r): if they
give the same polynomials, an error in one cannot be reproduced identically by
the other.  Cases tested: dilation (n = 2), translation (n = 1), O_2 of the book (symbol K0),
symbolic non-radial potential, ℂP² (Fubini–Study).

Reading the output: one line per case, « J_0..J_R identical: True » if the R + 1 polynomials
coincide exactly; in brackets, the times of the two methods; summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import time
import flint
from kernelcalculus.noyau import Modele
from kernelcalculus.operateurs import z, zb, b, bp
from kernelcalculus.recurrence import calculer_J_mots, calculer_tous_J
from kernelcalculus.kahler import modele_kahler_dim1, operateurs_kahler_dim1
from kernelcalculus.geometrie import modele_kahler, operateurs_kahler


def comparer(nom, M, O, R):
    t0 = time.perf_counter()
    nouveaux = calculer_tous_J(M, R, O)
    t_new = time.perf_counter() - t0
    t0 = time.perf_counter()
    anciens = [M.un] + [calculer_J_mots(M, r, O) for r in range(1, R + 1)]
    t_old = time.perf_counter() - t0
    ok = all(a == n for a, n in zip(anciens, nouveaux))
    # {nom:48s} : le texte nom, complété par des espaces jusqu'à 48 caractères (alignement des colonnes)
    print(f"  {nom:48s} J_0..J_{R} identical: {ok}   [new {t_new:6.2f} s | words {t_old:6.2f} s]")
    return ok


print("Comparison of the two methods:")
# dilatation
M = Modele(n=2, a=[1, (5, 3)], parametres=["eps"]); eps = M.par["eps"]
comparer("dilation, n=2", M, {2: (eps / 2) * (b(1) * z(1) + zb(1) * bp(1)), 4: (eps * eps / 4) * z(1) * zb(1)}, 4)
# translation
M = Modele(n=1, a=[(3, 2)], parametres=["c"]); c, a = M.par["c"], M.a[0]
comparer("translation, n=1", M, {1: (-a * c / 2) * (b(0) + bp(0)), 2: a * a * c * c / 4}, 5)
# Kähler, O_2 écrit à la main (coordonnées normales)
M = modele_kahler_dim1()
comparer("Kähler n=1, O_2 of the book (symbol K0)", M, operateurs_kahler_dim1(M), 4)
# potentiel non radial symbolique, n = 1
M = modele_kahler(1, parametres=["c", "d"])
Z, Zb = M.z[0], M.zb[0]
psi = M.par["c"] * (Z**2 * Zb + Z * Zb**2) + M.par["d"] * Z**2 * Zb**2 + (Z**3 * Zb + Z * Zb**3)
comparer("symbolic non-radial potential, n=1", M, operateurs_kahler(M, psi, 4), 4)
# ℂP², Fubini–Study
M = modele_kahler(2)
S = M.z[0] * M.zb[0] + M.z[1] * M.zb[1]
psi = sum(((M.pi * S) ** m * flint.fmpq((-1) ** (m + 1), m) for m in range(2, 4)), M.zero)
comparer("ℂP², Fubini–Study", M, operateurs_kahler(M, psi, 4), 4)

fin()
