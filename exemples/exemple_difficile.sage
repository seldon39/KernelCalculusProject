# exemple_difficile.sage — a computation out of reach by hand, with independent checks.
#
# Run:   sage exemples/exemple_difficile.sage        (about 5 seconds)
#
# The manifold is a deformation of ℂP² (Fubini–Study) with no symmetry left to exploit:
#     φ = log(1 + u1 + u2) + a·u1·u2 + b·π·(z1² z̄2 + z̄1² z2),      u_i = π|z_i|²,
# with two parameters a, b.  The term a·u1·u2 keeps the toric symmetry (z1 and z2 rotate
# independently); the term in b, of degree 3, breaks it (only (z1, z2) ↦ (e^{iθ} z1, e^{2iθ} z2)
# remains).  The metric is neither homogeneous, nor Kähler–Einstein, nor toric.
#
# Why it is out of reach by hand: b_k depends on the jet of φ up to degree 2k + 2, so b_4 uses the
# derivatives of order 10 of φ in two complex variables.  Already b_2 (formula of Z. Lu) is a heavy
# curvature computation; the general formula for b_3 has about twenty curvature terms, and no closed
# formula for b_4 in arbitrary dimension seems to be published.
#
# Independent checks (computed with Sage alone, without the package):
#   1. b_1 = ρ/2, the scalar curvature being computed from φ;
#   2. b_2 = (1/3) Δρ + (1/24) (|R|² − 4|Ric|² + 3ρ²)  (Z. Lu), for all a, b;
#   3. toric case b = 0: only the constant section is non-zero at x_0, so
#      P_p(x_0, x_0) = 1 / ∫ e^{-pφ} ω²/2!, whose expansion by Laplace's method gives b_0 … b_4.
# For b ≠ 0, b_3 and b_4 have no independent check: they rest on the Ma–Marinescu recurrence,
# validated elsewhere (tests/).
from kernelcalculus.sagemath import *
import time

a, b = var('a b')
(z1, z2), (zb1, zb2) = coordinates(2)
Z, Zb = [z1, z2], [zb1, zb2]
n = 2
u1, u2 = pi*z1*zb1, pi*z2*zb2
phi = log(1 + u1 + u2) + a*u1*u2 + b*pi*(z1^2*zb2 + zb1^2*z2)

# --- 1. The computation ------------------------------------------------------------------------------
X = Kahler(phi, name=r"\mathbb{CP}^2\ \text{deformed}")
debut = time.time()
B = X.bergman(4)
print(B)
print(f"[b_0 … b_4 in {time.time() - debut:.1f} s]")
for k in range(5):
    print(f"b_{k} =", B[k])


# --- tools for the checks (Sage only) ------------------------------------------------------------------
s = var('s')
zero = {v: 0 for v in Z + Zb}


def jet(e, d):
    """Taylor expansion of e at 0, up to total degree d in (z, z̄)."""
    return taylor(e.subs({v: s*v for v in Z + Zb}), s, 0, d).subs(s=1).expand()


def metrique(f):
    """The matrix g_{i j̄} = ∂_i ∂_j̄ f."""
    return matrix(SR, n, n, lambda i, j: diff(f, Z[i], Zb[j]))


# --- 2. Check 1: b_1 = ρ/2 ----------------------------------------------------------------------------
print("\nb_1 = ρ/2 (scalar curvature computed by Sage):", bool((B[1] - X.scalar_curvature()/2).simplify_full() == 0))

# --- 3. Check 2: b_2 = formula of Z. Lu (Amer. J. Math. 122 (2000)) ----------------------------------
# Conventions (those of tests/tests_lu.py): R_{ij̄kl̄} = −∂_k∂_l̄ g_{ij̄} + g^{q̄p} ∂_k g_{iq̄} ∂_l̄ g_{pj̄},
# Ric_{ij̄} = −∂_i∂_j̄ log det g, ρ = g^{ij̄} Ric_{ij̄}, Δf = g^{ij̄} ∂_i∂_j̄ f.  The jet of degree 8 of φ is
# enough (b_2 uses the derivatives of φ up to order 6).
F = jet(phi, 8)
g = metrique(F)
gi0 = g.subs(zero).inverse()
gj = g.apply_map(lambda e: jet(e, 6))
Ric = matrix(SR, n, n, lambda i, j: -diff(jet(log(jet(gj.det(), 6) / pi^2), 6), Z[i], Zb[j]))
gij = gj.inverse().apply_map(lambda e: jet(e, 6))
rho = jet(sum(gij[j, i] * Ric[i, j] for i in range(n) for j in range(n)), 4)
rho0 = rho.subs(zero)
Drho0 = sum(gi0[j, i] * diff(rho, Z[i], Zb[j]) for i in range(n) for j in range(n)).subs(zero)


def R(i, j, k, l):
    r = -diff(g[i, j], Z[k], Zb[l])
    r += sum(gi0[q, p] * diff(g[i, q], Z[k]) * diff(g[p, j], Zb[l]) for p in range(n) for q in range(n))
    return r.subs(zero)


I4 = [(i, j, k, l) for i in range(n) for j in range(n) for k in range(n) for l in range(n)]
Rt = {ind: R(*ind) for ind in I4}
Ric0 = Ric.subs(zero)
R2 = sum(gi0[q, i] * gi0[j, p] * gi0[t, k] * gi0[l, r] * Rt[i, j, k, l] * Rt[p, q, r, t]
         for (i, j, k, l) in I4 for (p, q, r, t) in I4)
Ric2 = sum(gi0[l, i] * gi0[j, k] * Ric0[i, j] * Ric0[k, l] for (i, j, k, l) in I4)
lu_b2 = Drho0 / 3 + (R2 - 4 * Ric2 + 3 * rho0^2) / 24
print("b_2 = formula of Lu (curvature computed by Sage):", bool((B[2] - lu_b2).simplify_full() == 0))

# --- 4. Check 3: toric case b = 0, Laplace's method ---------------------------------------------------
# P_p(x_0, x_0) = 1 / ∫ e^{-pφ} det(g)/π² dLeb.  With x = |z1|², y = |z2|²: ∫_{ℂ²} f(x, y) dLeb = π² ∫∫ f dx dy,
# and the rescaling x = X/p, y = Y/p turns the integral into a series in t = 1/p, integrated with
# ∫_0^∞ X^i e^{-πX} dX = i!/π^{i+1}.
x, y, X1, Y1, t = var('x y X1 Y1 t')
det_g = jet(metrique(phi.subs(b=0)).det(), 12)            # from the EXACT φ (degree 12: enough for b_4)
det_xy = det_g.subs({zb1: x / z1, zb2: y / z2}).expand()   # a function of |z1|², |z2|² only (toric)
psi = log(1 + pi*x + pi*y) + a*pi^2*x*y - pi*x - pi*y
K = 4
integrande = taylor((exp(-psi / t) * det_xy / pi^2).subs({x: X1*t, y: Y1*t}), t, 0, K)


def moments(e):
    e = e.expand(); res = 0
    for cX, i in e.coefficients(X1):
        for cY, j in SR(cX).coefficients(Y1):
            res += cY * factorial(i) * factorial(j) / pi^(i + j + 2)
    return res


# ∫ = t² S(t), hence P_p(x_0, x_0) = p² / S(1/p) = p² Σ_k b_k p^{-k}
S = pi^2 * sum(moments(integrande.coefficient(t, k)) * t^k for k in range(K + 1))
Q = taylor(1 / S, t, 0, K)
laplace = [Q.subs(t=0)] + [Q.coefficient(t, k) for k in range(1, K + 1)]
paquet = [B[k].subs(b=0) for k in range(K + 1)]
print("toric case b = 0, b_0 … b_4 = Laplace's method:",
      [bool((u - v).simplify_full() == 0) for u, v in zip(laplace, paquet)])
print("   b_k(a) =", [v.expand() for v in paquet])

# --- 5. Further (longer) ---------------------------------------------------------------------------
# Indicative times: b_5 in dimension 2 about 13 s; in dimension 3, with the same kind of deformation
# (log(1 + v1 + v2 + v3) + a v1 v2 + b π (w1² w̄2 + w̄1² w2) + b π (w2 w3 w̄1 + w̄2 w̄3 w1)), b_3 about 5 s
# and b_4 about 80 s.  Each order requires two more degrees of the jet of φ, hence the fast growth.
#     X.bergman(5)
