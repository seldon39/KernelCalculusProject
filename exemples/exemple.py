"""
exemple.py — first steps with the kernelcalculus package.

After installation (pip install -e ".[tout]" in the repository folder), open this
file in your editor (VS Code, Spyder, PyCharm…) and run it. Each block is
independent: you can modify them one at a time.

Reminder of the setting: X Kähler, holomorphic coordinates centred at the point x_0,
Kähler potential  φ(z) = π|z|² + ψ(z, z̄)  with ψ = O(|z|³) real,
ω = (i/2π) ∂∂̄φ,  E trivial (except in example 5).  We compute b_k(x_0) in
        P_p(x_0, x_0) = Σ_k b_k(x_0) p^{n-k}.
For b_k, only the Taylor expansion of ψ up to degree 2k+2 matters.

The results are polynomials in pi, ipi (= 1/π) and parameters; if SymPy is installed,
they are displayed with the true π.  The comment at the end of a line gives the expected value.
"""
import time
import flint                                   # exact rational numbers: flint.fmpq(1, 3) = 1/3
from kernelcalculus import kahler_model, kahler_bergman_coefficient, KahlerExpansion

# sympy is optional: it is only used for nice display (π, fractions, LaTeX)
# try … except ImportError: we try the imports; if they fail (package missing), Python
# runs the "except" block instead of stopping with an error.
try:
    from kernelcalculus import to_sympy, to_latex
    import sympy
    DISPLAY = True
except ImportError:
    DISPLAY = False


def show(M, name, value):
    """Print a result, nicely if sympy is installed."""
    # f"…{x}…": a string in which the value of x is inserted in place of {x}
    if DISPLAY:
        print(f"{name} = {to_sympy(M, value)}")
    else:
        print(f"{name} = {value}      (ipi means 1/π)")


# ---------------------------------------------------------------------------
# Example 1: ℂP¹ with the Fubini–Study metric
#   φ = log(1 + π|z|²) = π|z|² - (π|z|²)²/2 + (π|z|²)³/3 - …
#   We know that P_p(x, x) = p + 1, so b_1 = 1 and b_k = 0 for k ≥ 2.
# ---------------------------------------------------------------------------
print("=== Example 1: ℂP¹, Fubini–Study ===")
M = kahler_model(n=1)                          # complex dimension 1
z, zb, pi = M.z[0], M.zb[0], M.pi              # the variables z, z̄ and the symbol π
s = pi * z * zb                                # s = π|z|²
psi = -s**2 / 2 + s**3 / 3 - s**4 / 4          # terms of degree 4, 6, 8 (enough up to b_3)
for k in (1, 2, 3):
    show(M, f"b_{k}", kahler_bergman_coefficient(M, psi, k))

# ---------------------------------------------------------------------------
# Example 2: SYMBOLIC coefficients
#   φ = f(π|z|²) with f(s) = s + f2 s² + f3 s³: we get b_2 as a formula in f2, f3.
# ---------------------------------------------------------------------------
print("\n=== Example 2: symbolic radial potential ===")
M = kahler_model(n=1, parameters=["f2", "f3"])    # the symbols are declared here
z, zb, pi = M.z[0], M.zb[0], M.pi
f2, f3 = M.par["f2"], M.par["f3"]                 # then we retrieve them
s = pi * z * zb
psi = f2 * s**2 + f3 * s**3
b2 = kahler_bergman_coefficient(M, psi, 2)
show(M, "b_2", b2)                                 # 16*f2**2 - 12*f3
if DISPLAY:
    print("in LaTeX:", to_latex(M, b2))

# ---------------------------------------------------------------------------
# Example 3: a non-radial potential in dimension 2
#   Warning: ψ must be REAL, so each monomial z^a z̄^b comes with z^b z̄^a
#   (same real coefficient).
# ---------------------------------------------------------------------------
print("\n=== Example 3: non-radial potential, n = 2 ===")
M = kahler_model(n=2)
z1, z2, zb1, zb2 = M.z[0], M.z[1], M.zb[0], M.zb[1]
psi = (flint.fmpq(1, 3) * (z1**2 * zb2 + z2 * zb1**2)      # degree-3 term (and its conjugate)
       + 2 * z1 * zb1 * z2 * zb2                            # |z1|² |z2|²
       - (z1**2 * zb1**2 + z2**2 * zb2**2))                 # -|z1|⁴ - |z2|⁴
for k in (1, 2):
    t0 = time.perf_counter()                       # clock (in seconds), to measure the duration
    bk = kahler_bergman_coefficient(M, psi, k)
    show(M, f"b_{k}", bk)
    print(f"   (computed in {time.perf_counter() - t0:.2f} s)")

# ---------------------------------------------------------------------------
# Example 4: Toeplitz operators T_{f,p} = P_p f P_p on ℂP¹
#   X = KahlerExpansion(M, psi) keeps the Bergman kernel in memory;
#   X.toeplitz(f, k)      : coefficient b_{k,f} of T_{f,p}(x_0, x_0)
#   X.product(f, g, k)    : C_k(f, g) in T_f T_g = Σ p^{-k} T_{C_k(f,g)}
#   (degree=d: its Taylor expansion at x_0 up to degree d)
# ---------------------------------------------------------------------------
print("\n=== Example 4: Toeplitz on ℂP¹ ===")
M = kahler_model(n=1)
z, zb, pi = M.z[0], M.zb[0], M.pi
s = pi * z * zb
X = KahlerExpansion(M, -s**2 / 2 + s**3 / 3 - s**4 / 4 + s**5 / 5)
show(M, "b_{1,f} for f = |z|²", X.toeplitz(z * zb, 1))             # 1/π
show(M, "C_1(z, z̄) up to degree 2", X.product(z, zb, 1, degree=2))  # -1/π - 2|z|²
show(M, "C_2(z, z̄)(0)", X.product(z, zb, 2))                       # 2/π

# ---------------------------------------------------------------------------
# Example 5: a bundle E = L^m (rank 1, m symbolic)
#   The metric of E is given by its Gram matrix H_E (here 1×1): e^{-mφ}, truncated.
#   Since L^p ⊗ L^m = L^{p+m}:  P_p = p + m + 1,  so b_1 = 1 + m.
#   (b_1 uses H_E only up to degree 2: truncating at j ≤ 4 is more than enough.)
#   With a bundle E, the results are q×q matrices (lists of lists), even for q = 1:
#   X.bergman(1)[0][0] is the (1, 1) entry of the matrix.
# ---------------------------------------------------------------------------
print("\n=== Example 5: bundle E = L^m ===")
M = kahler_model(n=1, parameters=["m"])
z, zb, pi, m = M.z[0], M.zb[0], M.pi, M.par["m"]
s = pi * z * zb
psi = -s**2 / 2 + s**3 / 3
phi = s + psi
h, term = M.one, M.one                             # h = Σ_{j ≤ 4} (-mφ)^j / j!
for j in range(1, 5):
    term = term * (-m * phi) / j
    h = h + term
X = KahlerExpansion(M, psi, HE=[[h]])
show(M, "b_1", X.bergman(1)[0][0])                 # m + 1
