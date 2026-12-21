# exemple_sage.sage — kernelcalculus in SageMath.
#
# Installation (once, from the repository folder):   sage -pip install -e .
# Run:   sage exemples/exemple_sage.sage
# or copy the blocks into a Sage notebook (sage -n jupyter), after a cell  %display latex
# to see the results as formulas.
#
# We give the manifold ONCE (the potential φ near the point x_0 = 0), then we manipulate the
# Toeplitz operators T_{f,p} = P_p f P_p.  Conventions: φ = π|z|² + ψ, ω = (i/2π)∂∂̄φ,
# P_p(x,x) = Σ b_k p^{n-k} (wiki, pages "Using the program in SageMath" and "Berezin–Toeplitz operators").
from kernelcalculus.sagemath import *

# --- 1. The manifold: ℂP¹ with the Fubini–Study metric -----------------------------------------
z, zb = coordinates()                    # z1, zb1 (zb = z̄)
X = Kahler(log(1 + pi*z*zb))             # equivalent: X = CP(1)
T = X.T                                  # T(f): the Toeplitz operator with symbol f
print(X.bergman())                       # P_p(x0,x0) = p + 1 + O(p^-3)
print("ρ(x0) =", X.scalar_curvature())   # 2, and b_1 = ρ/2 = 1

# --- 2. A Toeplitz operator ----------------------------------------------------------------------
print(T(z*zb).kernel())                  # T_{z1*zb1,p}(x0,x0) = 1/pi + 1/pi·p^-1 + O(p^-3)
u = pi*z*zb
print(T(u/(1 + u), name="ζ").kernel(4))  # ζ = height on the sphere (wiki, Examples from Barron's book)

# --- 3. Products: T_f T_g = Σ_j p^-j T_{C_j(f,g)} ------------------------------------------------
print(T(z) * T(zb))                      # C_1 = −1/π − 2|z|² + …, C_2(x0) = 2/π
print(T(zb) * T(z))                      # T_z̄ T_z = T_{z̄ z} exactly: C_j = 0 for j ≥ 1

# --- 4. Commutator and Poisson bracket -----------------------------------------------------------
print(X.commutator(z, zb))               # [T_z, T_z̄] = p^-1 T_{D_1} + …, D_1 = −i{z, z̄}
print(X.commutator(z^2, zb + z*zb).check())       # True: quantum-classical correspondence

# --- 5. A potential with parameters --------------------------------------------------------------
a, b = var('a b')
Y = Kahler(pi*z*zb + a*(pi*z*zb)^2 + b*(pi*z*zb)^3)
B = Y.bergman(2)
print(B)                                 # P_p = p − 2a + (16a² − 12b) p^-1 + O(p^-2)
print("b_2 = 0 for", solve(B[2] == 0, b))          # b = 4a²/3 (for instance log(1+s): a = −1/2, b = 1/3)

# --- 5 bis. The kernel near the diagonal, at scale 1/√p -----------------------------------------
print(X.bergman_rescaled(2))             # P(z,w) [J_0 + J_2 p^-1] + O(p^-3/2); J_2(0,0) = b_1 = 1
print(T(u/(1 + u), name="ζ").kernel_rescaled(2))   # Q_2(ζ) = 1 + π z1 w̄1

# --- 6. Other manifolds --------------------------------------------------------------------------
print(CP(2).bergman(2))                  # P_p = (p+1)(p+2) = p² + 3p + 2
print(Ball(1).bergman())                 # ball (Poincaré): P_p = p − 1
P = Flat(1)                              # ℂ or flat torus (Barron, chapter 4)
g, h = exp(pi*I*(z + zb)), exp(pi*(z - zb))        # e^{2πix}, e^{2πiy}
print((P.T(g, name="g") * P.T(h, name="h")).expansion(K=3, degree=0))   # C_j(x0) = (iπ)^j/j!
