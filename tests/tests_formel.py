"""
Tests of the symbolic computation (formel.py, invariants_dim1.py).
Run:  python tests/tests_formel.py            (fast, ~10 s)
      python tests/tests_formel.py --complet  (adds the identification of b_4, ~10 min)

A. b_1, b_2 in K-coordinates (n = 1) against the computation by hand (see the wiki,
   « Universal formulas »): b_1 = -2 a22, b_2 = 16 a22² - 12 a33.
B. Consistency with the Laplace method: on the diagonal terms a_{m m̄} = f_m
   (radial potential), we recover b_1, b_2, b_3 of tests_bk.py.
C. Reality: b_k is invariant under conjugation (a_{p q̄} <-> a_{q p̄}).
D. Identification in terms of ρ (n = 1): b_2 = Δρ/3;
   b_3 = Δ²ρ/8 - 5ρΔρ/24 - 5|∂ρ|²/24; (option --complet) b_4.
E. n = 2: b_1 = ρ/2 with ρ(0) = -Σ_{i,k} ∂_i∂_ī∂_k∂_k̄ φ(0) (Lu, K-coordinates).

Here b_k is computed SYMBOLICALLY: the coefficients a_{pq̄} of the potential φ = |u|² + Σ a_{pq̄} u^p ū^q
(Kähler normal coordinates, « K-coordinates ») are symbols, and b_k is a polynomial in
these symbols.  In the SymPy names, a2_3 stands for a_{2 3̄} (n = 1) and a20_02 stands for a_{(2,0)(0,2)‾}
(n = 2).  References: A and E computations by hand (wiki), B the Laplace method (tests_bk.py),
D the curvature invariants computed independently (invariants_dim1.py).

Reading the output: each check ends with True (passed) or False (failed);
[3.4 s]: computation time; summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import sys, time
import sympy as sp
from kernelcalculus.formel import coefficient_bergman_formel
from kernelcalculus.invariants_dim1 import identifier, formel_vers_sympy

S = sp.Symbol
a22, a33, a44, a23, a32 = S("a2_2"), S("a3_3"), S("a4_4"), S("a2_3"), S("a3_2")

print("A. Computation by hand (n = 1)")
M, b1, _ = coefficient_bergman_formel(1, 1)
M2, b2, _ = coefficient_bergman_formel(1, 2)
print("  b_1 = -2 a22:", sp.expand(formel_vers_sympy(M, b1) + 2 * a22) == 0)
print("  b_2 = 16 a22² - 12 a33:", sp.expand(formel_vers_sympy(M2, b2) - 16 * a22**2 + 12 * a33) == 0)

print("B. Diagonal terms = radial formulas (Laplace method)")
M3, b3, _ = coefficient_bergman_formel(1, 3)
b3s = formel_vers_sympy(M3, b3)
diag = b3s.subs({a23: 0, a32: 0})
print("  b_3|diag = -176 f2³ + 240 f2 f3 - 72 f4:",
      sp.expand(diag - (-176 * a22**3 + 240 * a22 * a33 - 72 * a44)) == 0)

print("C. Reality")
for k, (Mk, bk) in enumerate([(M, b1), (M2, b2), (M3, b3)], 1):
    print(f"  b_{k} invariant under conjugation:", Mk.conj_coefficients(bk) == bk)

print("D. Identification in terms of ρ (n = 1)")
attendus = {2: {"Δρ": sp.Rational(1, 3)},
            3: {"Δ²ρ": sp.Rational(1, 8), "ρ Δρ": sp.Rational(-5, 24), "|∂ρ|²": sp.Rational(-5, 24)},
            4: {"Δ³ρ": sp.Rational(1, 30), "ρ Δ²ρ": sp.Rational(-43, 240), "(Δρ)²": sp.Rational(-4, 15),
                "ρ² Δρ": sp.Rational(29, 240), "ρ |∂ρ|²": sp.Rational(37, 240),
                "⟨∂ρ,∂Δρ⟩+c.c.": sp.Rational(-4, 15), "|∇²ρ|²": sp.Rational(-7, 80)}}
ks = (2, 3, 4) if "--complet" in sys.argv else (2, 3)
for k in ks:
    t0 = time.perf_counter()
    Mk, bk, _ = coefficient_bergman_formel(1, k)
    vals, reste, libres = identifier(k, formel_vers_sympy(Mk, bk))
    ok = reste == 0 and not libres and all(vals[nm] == attendus[k].get(nm, 0) for nm in vals)
    print(f"  b_{k}: exact identification and expected coefficients: {ok}   [{time.perf_counter()-t0:.1f} s]")

print("E. Dimension 2: b_1 = ρ/2")
M4, b1n2, symb = coefficient_bergman_formel(2, 1)
b1s = formel_vers_sympy(M4, b1n2)
# ρ(0) = -Σ_{i,k} ∂_i∂_ī∂_k∂_k̄ φ(0) ; le monôme u^α ū^β contribue α! β! a_{αβ̄} si α = β = e_i + e_k
rho0 = 0
for i in range(2):
    for k in range(2):
        al = [0, 0]; al[i] += 1; al[k] += 1
        fact = sp.factorial(al[0]) * sp.factorial(al[1])
        rho0 -= fact**2 * S(f"a{al[0]}{al[1]}_{al[0]}{al[1]}")
print("  b_1 = ρ/2:", sp.expand(b1s - rho0 / 2) == 0, "  (b_1 =", b1s, ")")

fin()
