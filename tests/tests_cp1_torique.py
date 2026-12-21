"""
Independent geometric test: ℂP¹ with a toric (S¹-invariant) metric.

Principle
---------
Potential φ = F(t), t = log|z|², with
        F(t) = log(1 + e^t) + ε x²,     x = e^t / (1 + e^t).
ε = 0: Fubini–Study (area 1);  ε ≠ 0 (|ε| < 1/2): NON-homogeneous metric, area 1.

The sections z^k (k = 0..p) of O(p) are orthogonal, hence (volume form dv = ω)
        P_p(x, x) = Σ_k  e^{k t - p F(t)} / N_k,     N_k = ∫_R e^{k s - p F(s)} F''(s) ds.
We compute P_p numerically for several p, extrapolate P_p - p -> b_1,
and compare with the value given by the program:  b_1 = K0/π = r^X/(8π),
with, for this metric,  r^X = -4π (log F'')'' / F''   (Fubini–Study: r^X = 8π).

Dependencies: numpy and sympy (sympy is only used to differentiate log F'' exactly).
Run:  python tests/tests_cp1_torique.py

Independent reference: P_p(x, x) is computed directly, by numerical integration (trapezoidal
rule), from the orthogonal basis of monomials; this uses nothing from the program.
Only the symbolic value b_1 = K0/π comes from the program; it is converted into a number through
r^X = 8 K0, the scalar curvature r^X being computed exactly (SymPy) from F.
The extrapolation: D(p) = P_p(x, x) − p ≈ b_1 + b_2/p + …; a polynomial in 1/p of
degree 4 is fitted to the five values p = 100, 200, 400, 800, 1600 (np.polyfit); its constant term is b_1.

Reading the output: for each ε and each point t0 = log|z|², one line
« numerical b_1 = …, program = …, gap = …: True »; True means gap < 1e-5.  The value
« numerical b_2 ≈ » in parentheses is given for information (it is not checked
here; b_2 is tested by tests_lu.py and tests_numerique_b3_b4.py).  Summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import numpy as np
import sympy as sp
from kernelcalculus.kahler import modele_kahler_dim1, operateurs_kahler_dim1
from kernelcalculus.recurrence import coefficient_bergman


def b1_programme():
    """b_1 donné par le moteur, sous forme d'une fonction de r^X (on utilise r^X = 8 K0)."""
    M = modele_kahler_dim1()
    b1 = coefficient_bergman(M, 1, operateurs_kahler_dim1(M))
    assert b1 == M.par["K0"] * M.ipi                     # b_1 = K0/π
    return lambda rX: (rX / 8) / np.pi


def courbure_scalaire(eps):
    """r^X(t) = -4π (log F'')''/F'' pour le potentiel ci-dessus (calcul exact avec SymPy)."""
    t = sp.symbols("t", real=True)
    x = sp.exp(t) / (1 + sp.exp(t))
    F2 = sp.diff(sp.log(1 + sp.exp(t)) + eps * x**2, t, 2)
    return sp.lambdify(t, -4 * sp.pi * sp.diff(sp.log(F2), t, 2) / F2)


def bergman_numerique(eps, p, t0, T=70.0, N=56001):
    """P_p(x, x) au point |z|² = e^{t0}, par la formule de somme sur les monômes (trapèzes)."""
    tt = np.linspace(-T, T, N)
    dt = tt[1] - tt[0]
    sig = 1 / (1 + np.exp(-tt))
    F = np.logaddexp(0, tt) + eps * sig**2
    logF2 = -np.logaddexp(0, -tt) - np.logaddexp(0, tt) + np.log1p(eps * (4 * sig - 6 * sig**2))
    k = np.arange(p + 1)[:, None]
    g = k * tt[None, :] - p * F[None, :] + logF2[None, :]          # log de l'intégrande
    gm = g.max(axis=1, keepdims=True)                               # pour éviter les débordements
    logN = gm[:, 0] + np.log(np.exp(g - gm).sum(axis=1) * dt)
    x0 = 1 / (1 + np.exp(-t0))
    lt = np.arange(p + 1) * t0 - p * (np.logaddexp(0, t0) + eps * x0**2) - logN
    m = lt.max()
    return np.exp(m) * np.exp(lt - m).sum()


if __name__ == "__main__":
    b1_de_r = b1_programme()
    ps = (100, 200, 400, 800, 1600)
    for eps, points in [(0.0, [0.0, 1.5]), (0.3, [-2.0, -0.5, 0.0, 1.0, 2.5])]:
        rX = courbure_scalaire(eps)
        print(f"ε = {eps}")
        for t0 in points:
            D = np.array([bergman_numerique(eps, p, t0) - p for p in ps])
            coef = np.polyfit(1 / np.array(ps, float), D, len(ps) - 1)   # D ≈ b_1 + b_2/p + …
            b1_num, b1_prog = coef[-1], b1_de_r(float(rX(t0)))
            ok = abs(b1_num - b1_prog) < 1e-5
            print(f"  t0 = {t0:5.1f}: numerical b_1 = {b1_num:.9f}, program = {b1_prog:.9f}, "
                  f"gap = {abs(b1_num - b1_prog):.1e}: {ok}   (numerical b_2 ≈ {coef[-2]:.4f})")
    fin()
