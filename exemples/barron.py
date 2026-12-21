"""
barron.py — the examples of chapters 3 (sphere) and 4 (torus) of T. Barron's book
"Toeplitz Operators on Kähler Manifolds" (SpringerBriefs in Mathematics, 2018), redone with
kernelcalculus.

Barron computes the MATRICES of T_f^{(k)} in an orthonormal basis, exactly for every k; the
program computes the kernel of T_{f,p} on the diagonal, at one point, order by order in 1/p
(Barron writes k for what the program calls p).  The two meet:
  * on the sphere, at the poles, where only one basis vector does not vanish;
  * on the torus, where Barron's matrices give exact identities between operators.
Explanations and proofs: wiki, page "Examples from Barron's book" (Barron-examples).  Systematic
check (against the exact formulas): tests/tests_barron.py.

Requires sympy (to write the symbols by a formula: kernelcalculus.jet).
Run:  python exemples/barron.py
"""
import flint
import sympy as sp
from kernelcalculus import kahler_model, KahlerExpansion, to_sympy, sympy_variables, jet

K = 4                                    # orders 0 … K in 1/p

# =====================================================================================
# 1. The sphere ℂP¹ (Barron, chapter 3)
#    Barron's coordinate z_B = √π z: φ = log(1 + |z_B|²) = log(1 + π|z|²) = π|z|² + ψ.
#    Height ζ = |z_B|²/(1 + |z_B|²) (the sphere has diameter 1, south pole at z = 0).
# =====================================================================================
M = kahler_model(1)
s = M.pi * M.z[0] * M.zb[0]
# ψ = log(1 + s) − s, up to degree 2K + 2 (which is enough for b_K)
psi = sum((s**j * flint.fmpq((-1)**(j + 1), j) for j in range(2, K + 2)), M.zero)
X = KahlerExpansion(M, psi)
(z,), (zb,) = sympy_variables(M)         # the SymPy symbols z1, zb1
u = sp.pi * z * zb                       # |z_B|²

print("=== Sphere: T_{ζ^m} at the south pole ===")
print("Barron, Prop. 3.2: (T_{ζ^m})_00 = m!(k+1)!/(k+m+1)!, and T_f(0,0) = (T_f)_00 · P_p(0,0)")
for m in (1, 2):
    f = jet(M, (u / (1 + u))**m, 2 * K)  # Taylor expansion of ζ^m up to degree 2K
    print(f"  m = {m}: b_j =", [to_sympy(M, X.toeplitz(f, j)) for j in range(K + 1)])
# m = 1: (p+1)/(p+2) = 1 − 1/p + 2/p² − …, hence b_0, b_1, b_2, … = 0, 1, −1, 2, −4

print("\n=== Sphere: norm of T_{ζ^m} (north pole) ===")
print("Barron, Cor. 3.1: ‖T_{ζ^m}‖ = (k+1)/(k+m+1) = (T_{ζ^m})_kk; at the north pole ζ = 1/(1 + |w|²)")
for m in (1, 2):
    f = jet(M, (1 / (1 + u))**m, 2 * K)
    b = [to_sympy(M, X.toeplitz(f, j)) for j in range(K + 1)]
    # T_f(N,N)/P_p(N,N) = Σ b_j p^{1-j} / (p + 1): the expansion of the norm
    pp = sp.Symbol("p")
    norm = sp.series(sum(c * pp**(1 - j) for j, c in enumerate(b)) / (pp + 1), pp, sp.oo, K)
    print(f"  m = {m}: ‖T‖ = {norm}   (exact: {sp.series((pp + 1) / (pp + m + 1), pp, sp.oo, K)})")

print("\n=== Sphere: Example 3.1, T_ζ T_ζ − T_ζ² ===")
zeta, zeta2 = jet(M, u / (1 + u), 2 * K), jet(M, (u / (1 + u))**2, 2 * K)
print("  b_{j,ζ,ζ} − b_{j,ζ²} =",
      [to_sympy(M, X.composition(zeta, zeta, j) - X.toeplitz(zeta2, j)) for j in range(K + 1)])
# exact: (p+1)·(−(p+1)/((p+2)²(p+3))) = −1/p + 5/p² − … (Barron: entry (00))

# =====================================================================================
# 2. The torus ℂ/(ℤ + iℤ) (Barron, chapter 4)
#    Flat metric: ψ = 0; Barron's coordinate z = x + iy.  Complex symbols: with_i=True.
# =====================================================================================
T = kahler_model(1, with_i=True)
Y = KahlerExpansion(T, T.zero)
(z,), (zb,) = sympy_variables(T)
x, iy = (z + zb) / 2, (z - zb) / 2
g = jet(T, sp.exp(2 * sp.pi * sp.I * x), 2 * K + 2)       # g = e^{2πix}
h = jet(T, sp.exp(2 * sp.pi * iy), 2 * K + 2)             # h = e^{2πiy}
hb = jet(T, sp.exp(-2 * sp.pi * iy), 2 * K + 2)           # h̄

print("\n=== Torus: T_g T_h = e^{iπ/k} T_{gh} (Barron, Prop. 4.3–4.4, Ex. 4.2) ===")
print("  C_j(g, h)(0) =", [to_sympy(T, Y.product(g, h, j)) for j in range(K + 1)])     # (iπ)^j/j!
print("  degree-1 jet of C_1(g, h):", to_sympy(T, Y.product(g, h, 1, degree=1)))       # iπ · gh
print("\n=== Torus: T_h* T_h = e^{−π/k} Id, hence ‖T_h‖ = e^{−π/2k} (Ex. 4.1) ===")
print("  C_j(h̄, h)(0) =", [to_sympy(T, Y.product(hb, h, j)) for j in range(K + 1)])   # (−π)^j/j!
print("\n=== Torus: commutator (Ex. 4.3): C_1(g,h) − C_1(h,g) = −i{g,h} = 2πi gh ===")
print("  value at 0:", to_sympy(T, Y.product(g, h, 1) - Y.product(h, g, 1)))
