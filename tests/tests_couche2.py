"""
Tests of layer 2 (recurrence.py). Run:  python tests/tests_couche2.py

Layer 2: the expansion F_0 + t F_1 + t² F_2 + … of the spectral projector of
L_t = L + Σ t^r O_r, with F_r = J_r P (running time: about one second).

What is checked, and against which reference:
  A. The « words » of F_1 and F_2 (Neumann expansion then residues, function mots_Fr) are
     PRINTED to be compared BY EYE with formula (4.1.93) of the book (Theorem 4.1.22).  The
     number of words of F_2 is printed (8 expected) without True/False: not counted by fin().
  B. Dilation a -> a + t²ε: the perturbed projector is P_{a+t²ε}, whose Taylor
     expansion in a gives J_2 = ε D, J_4 = (ε²/2)(D² − 1/a²), D = ∂_a log P_a (computation by hand,
     independent of the program).  EXACT comparison (n = 1, 2).
  C. Translation Z -> Z − tc (c real): the projector is P(Z−tc, Z'−tc) = P·exp(t c A), hence
     J_r = (cA)^r / r! exactly (odd orders, O_1 ≠ 0).
  D. Kähler case n = 1, with the operator O_2 written by hand from the book (symbol K0):
     O_2 formally self-adjoint, b_1 = K0/π = r^X/(8π) (Theorem 4.1.2), J_2 Hermitian.
     The line « P O_2 P = 0? (not required; info) » is mere information (it prints True);
     beware, if it printed False, fin() would count it as a failure.

Reading the output: each check ends with True (passed) or False (failed); the
numbers in brackets [0.00 s] are computation times; the last line is the summary from fin().
« J_4 exact: True » means that the computed polynomial J_4 is equal, exactly, to the expected polynomial.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import random, time
from math import factorial
import flint
import kernelcalculus.noyau as nx
from kernelcalculus.noyau import Modele
from kernelcalculus.operateurs import z, zb, b, bp, appliquer
from kernelcalculus.recurrence import mots_Fr, calculer_J, coefficient_bergman
from kernelcalculus.kahler import modele_kahler_dim1, operateurs_kahler_dim1

# ---------- A. Les mots de F_1 et F_2 sont ceux du Théorème 4.1.22 ----------
def lisible(mot):
    # chaque lettre l du mot est un tuple dont l[0] dit la nature (« P », « O » ou « R ») et l[-1]
    # (le dernier élément) l'indice : O_j, ou la puissance k de L^{-k}P⊥ ; " ".join colle les morceaux
    return " ".join({"P": "P", "O": f"O{l[-1]}", "R": f"L^-{l[-1]}P⊥"}[l[0]] for l in mot)

print("A. Words of the recursion (to be compared with (4.1.93)):")
for r in (1, 2):
    print(f"  F_{r} =")
    for s, m in mots_Fr(r, {1: None, 2: None}):
        print(f"     {'+' if s > 0 else '-'} {lisible(m)}")
print("  number of words of F_2: 8 expected ->", len(mots_Fr(2, {1: None, 2: None})))

# ---------- B. Cas exactement soluble n°1 : a -> a + t²ε (ordres pairs) ----------
def test_dilatation(n, a, i):
    M = Modele(n=n, a=a, parametres=["eps"])
    eps = M.par["eps"]
    O = {2: (eps / 2) * (b(i) * z(i) + zb(i) * bp(i)),       # L_t = (b + t²ε z̄/2)(b⁺ + t²ε z/2)
         4: (eps * eps / 4) * z(i) * zb(i)}
    Q = M.z[i] * M.zb[i] + M.w[i] * M.wb[i] - 2 * M.z[i] * M.wb[i]
    D = M.inv_a[i] - Q * flint.fmpq(1, 4)                    # ∂_a log P_a
    attendu = {2: eps * D, 4: (eps * eps * flint.fmpq(1, 2)) * (D * D - M.inv_a[i] ** 2)}
    for r in (2, 4):
        t0 = time.perf_counter()
        ok = calculer_J(M, r, O) == attendu[r]
        print(f"  n={n} a={a}, perturbation of a_{i+1}: J_{r} exact: {ok}  [{time.perf_counter()-t0:.2f} s]")

print("\nB. Dilation a -> a + t²ε:")
test_dilatation(1, [(3, 2)], 0)
test_dilatation(2, [1, (5, 3)], 1)

# ---------- C. Cas exactement soluble n°2 : translation de t·c (ordres impairs, O_1 ≠ 0) ----------
def test_translation(n, a, i, rmax=5):
    M = Modele(n=n, a=a, parametres=["c"])
    c, ai = M.par["c"], M.a[i]
    O = {1: (-ai * c / 2) * (b(i) + bp(i)),                  # L_t = (b - t a c/2)(b⁺ - t a c/2)
         2: ai * ai * c * c / 4}
    A = -(ai / 4) * (M.z[i] - M.zb[i] - M.w[i] + M.wb[i])  # P(Z-tc, Z'-tc) = P · exp(t c A)
    for r in range(1, rmax + 1):
        t0 = time.perf_counter()
        ok = calculer_J(M, r, O) == M.normaliser((c * A) ** r * flint.fmpq(1, factorial(r)))
        print(f"  n={n} a={a}, translation along x_{i+1}: J_{r} exact: {ok}  [{time.perf_counter()-t0:.2f} s]")

print("\nC. Translation Z -> Z - t c:")
test_translation(1, [(3, 2)], 0)
test_translation(2, [1, (5, 3)], 0, rmax=4)

# ---------- D. Cas Kähler n = 1 : b_1 = r^X/(8π) = K0/π  (Théorème 4.1.2) ----------
print("\nD. Kähler, n = 1:")
M = modele_kahler_dim1()
O = operateurs_kahler_dim1(M)
random.seed(2)
def h_alea():
    return M.ctx.from_dict({tuple(random.randint(0, 2) for _ in range(4)) + (0,) * (M.nvars - 4):
                            random.randint(-3, 3) for _ in range(4)})
noyaux = [nx.forme_normale(M, h_alea()) for _ in range(10)]
O2a = O[2].adjoint()
print("  O_2 formally self-adjoint:", all(appliquer(M, O[2], K) == appliquer(M, O2a, K) for K in noyaux))
print("  P O_2 P = 0? (not required; info):", not nx.projection_PN(M, appliquer(M, O[2], nx.noyau_P(M))))
b1 = coefficient_bergman(M, 1, O)
print("  b_1 =", b1, "  (expected K0·ipi = r^X/(8π)):", b1 == M.par["K0"] * M.ipi)
J2 = calculer_J(M, 2, O)
print("  J_2 Hermitian:", nx.adjoint_poly(M, J2) == J2)
print("  J_2 =", J2)

fin()
