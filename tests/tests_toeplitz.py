"""
Tests of the Toeplitz operators (toeplitz.py, developpement.py).

Each test compares the program with an INDEPENDENT computation:
  A. Flat case (ψ = 0, Bargmann–Fock space): exact formulas
         b_{k,f} = (1/π)^k/k! · D^k f   (D = Σ ∂_i∂_ī; Berezin transform = exp(D/πp)),
         C_k(f,g) = Σ_{|α|=k} (-1/π)^k/α! · ∂^α f · ∂̄^α g,
     for the values at 0 and for the jets of C_k.
  B. Radial metric with SYMBOLIC coefficients, at the centre, arbitrary symbols f, g
     (non-radial): exact computation of T_{f,p}(0,0) and of (T_f T_g)(0,0) in the orthogonal
     basis of monomials, then Watson's lemma.  We compare b_{k,f}, b_{k,f,g}, and
     the identity Σ_j p^{-j} T_{C_j}(0,0) = (T_f T_g)(0,0) with the computed jets of C_j.
  C. Ma–Marinescu formulas (arXiv:1009.4405, Theorems 0.1 and 0.3) for a non-radial
     metric, written with g = ∂∂̄φ (Z. Lu):  b_{1,f} = (ρ/2) f + Δf,
     C_1(f,g) = -g^{j̄i} ∂_i f ∂_{j̄} g  (value; in dimension 1, jet up to degree 2) and, in
     dimension 1, the formula for C_2 of Theorem 0.3: C_2 = ½ g^{-2} ∇²f ∇̄²g + ρ g^{-1} ∂f ∂̄g.
  D. E = L^m (m symbolic):  T^{L^m}_{f,p} = T_{f,p+m}, hence
         b_{k,f}(E) = Σ_j C(n-j,k-j) m^{k-j} b_{j,f},   C_k^E = Σ_j C(-j,k-j) m^{k-j} C_j.
  E. Matrix-valued (non-commutative) symbols:
     E1. E trivial of rank 2: C_k(F,G)_{ab} = Σ_c C_k(F_ac, G_cb)  (bilinearity);
     E2. L ⊕ L^{-2} in a non-adapted holomorphic frame B(z): symbols F' = B^{-1} diag(f1,f2) B;
         the jet of C_k(F',G') must be B^{-1} diag(C_k^{(1)}(f1,g1), C_k^{(-2)}(f2,g2)) B.
  F. Non-abelian E: b_{1,F} and C_1(F,G) against the formulas of the paper rewritten at x_0.
  G. Generic holomorphic frame of E: jets of C_0, C_1 and b_{k,F}, b_{k,F,G} (change of frame).
  H. Edge cases: constant symbol, order of the calls (cache of the J_r, variable r).
  I. Off-diagonal kernel (bergman_rescale) for a NON-RADIAL metric: ℂP¹ in the coordinate
     u = z + z²/3, φ = log(1 + π|u|²); J_0 … J_4 against the expansion of the exact kernel
     (p+1)(1 + π u(z) ū(w))^p e^{-p(φ(z)+φ(w))/2}, with κ^{1/2} at both ends (wiki, Toeplitz,
     Assumption 2.0 and « Frame of L »).  And: a pluriharmonic part of ψ does not change the J_r
     (they refer to the frame of φ without its pluriharmonic part).
Run:  python tests/tests_toeplitz.py      (about 30 seconds)

Notation in the code (class DeveloppementKahler, X = DeveloppementKahler(M, psi, HE=…)):
X.toeplitz(f, k) = b_{k,f}(x_0);  X.composition(f, g, k) = b_{k,f,g}(x_0);
X.produit(f, g, k, degre=d) = jet of degree d of C_k(f, g) at x_0 (d = 0: the value).
With a bundle E (HE given), these results are matrices (lists of lists).
The comparisons with SymPy go through en_sympy (conversion flint -> SymPy) and
sp.simplify(difference) == 0.

Reading the output: each check ends with True (passed) or False (failed);
« n=1 C_2(f,g), degree-2 jet: True » reads: in dimension 1, the degree-2 jet at 0 of
C_2(f, g) computed by the program is equal to that of the reference formula.  In E1, the
parenthesis « (C_k(F,G) ≠ C_k(G,F): True) » checks that the example is indeed non-commutative.
The last line in brackets is the total time; summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import time
import itertools
from math import factorial
import flint
import sympy as sp
from kernelcalculus import modele_kahler, DeveloppementKahler
from kernelcalculus.affichage import en_sympy

t0 = time.perf_counter()


def tronquer_degre(M, p, d):
    n = M.n
    return M.ctx.from_dict({e: c for e, c in p.to_dict().items() if sum(e[:2 * n]) <= d})


def binom_gen(x, k):
    c = flint.fmpq(1)
    for i in range(k):
        c = c * (x - i) / (i + 1)
    return c


def exp_serie(M, X, degre):
    res, terme = M.un, M.un
    for j in range(1, degre + 1):
        terme = M.normaliser(terme * X) * flint.fmpq(1, j)
        res = res + terme
    return res


# =====================================================================  A. plat
print("A. Flat case (Bargmann–Fock)")
for n in (1, 2):
    M = modele_kahler(n)
    z, zb = M.z, M.zb
    X = DeveloppementKahler(M, M.zero)
    if n == 1:
        f = 3 * z[0]**2 * zb[0]**2 + z[0] * zb[0] + 2 * z[0]**3 * zb[0] + 1
        g = zb[0]**2 + 5 * z[0] * zb[0]**3 + zb[0]
    else:
        f = z[0]**2 * zb[0] * zb[1] + z[1] * zb[1] + 2 * z[0] * z[1] * zb[0]**2
        g = zb[0]**2 * zb[1] + 3 * z[1] * zb[0] + zb[1]
    Zs = sp.symbols(f"z1:{n+1}"), sp.symbols(f"zb1:{n+1}")
    loc = {f"z{i+1}": Zs[0][i] for i in range(n)} | {f"zb{i+1}": Zs[1][i] for i in range(n)} | {"pi": sp.pi, "ipi": 1 / sp.pi}
    en = lambda p: sp.expand(sp.sympify(str(p).replace("^", "**"), locals=loc))
    fs, gs = en(f), en(g)
    en0 = {v: 0 for v in Zs[0] + Zs[1]}
    D = lambda h: sum(sp.diff(h, Zs[0][i], Zs[1][i]) for i in range(n))
    for k in range(4):
        h = fs
        for _ in range(k):
            h = D(h)
        attendu = (h / (sp.pi**k * factorial(k))).subs(en0)
        print(f"  n={n} b_{k},f:", sp.simplify(en_sympy(M, X.toeplitz(f, k)) - attendu) == 0)
    for k in range(4):
        Ck = 0
        for al in itertools.product(range(k + 1), repeat=n):
            if sum(al) != k:
                continue
            df, dg = fs, gs
            for i in range(n):
                df = sp.diff(df, Zs[0][i], al[i]) if al[i] else df
                dg = sp.diff(dg, Zs[1][i], al[i]) if al[i] else dg
            Ck += (-1)**k / (sp.pi**k * sp.prod([factorial(a) for a in al])) * df * dg
        Ck = sp.expand(Ck)
        jet = sum(t for t in sp.Add.make_args(Ck) if sp.Poly(t, *Zs[0], *Zs[1]).total_degree() <= 2)
        print(f"  n={n} C_{k}(f,g), degree-2 jet:", sp.simplify(en_sympy(M, X.produit(f, g, k, degre=2)) - jet) == 0)

# =====================================================================  B. radial, Watson
print("\nB. Symbolic radial metric, at the centre: exact Watson")
KMAX = 2
M = modele_kahler(1, parametres=["f2", "f3"])
z, zb, f2, f3 = M.z[0], M.zb[0], M.par["f2"], M.par["f3"]
s_ = M.pi * z * zb
psi = f2 * s_**2 + f3 * s_**3
X = DeveloppementKahler(M, psi)
f = 1 + 2 * z + zb + 3 * z * zb + z**2 * zb + 2 * z * zb**2 + z**2 * zb**2 + zb**3 * z
g = zb + 2 * z**2 + z * zb + 3 * z * zb**2 + z**3 * zb**2 + 5 * z**2 * zb**2

S2, S3 = sp.symbols("f2 f3")
x, v, s = sp.symbols("x v s")               # x = 1/p
ORD = 2 * KMAX + 4                           # ordre des développements en v


def integrales(amax):
    """I_a(p) = ∫_C |z|^{2a} e^{-pφ} ω, en séries de x = 1/p (a = 0..amax)."""
    F = s + S2 * s**2 + S3 * s**3
    sv = v
    for _ in range(ORD):
        sv = sp.expand(sp.series(v - (F - s).subs(s, sv), v, 0, ORD).removeO())
    G = sp.series((s * sp.diff(F, s)).subs(s, sv), v, 0, ORD + 1).removeO()
    Gp = sp.expand(sp.diff(G, v))
    res = []
    for a in range(amax + 1):
        integrande = sp.expand(sp.series((sv / sp.pi)**a * Gp, v, 0, ORD).removeO())
        res.append(sp.expand(sum(integrande.coeff(v, j) * factorial(j) * x**(j + 1) for j in range(ORD))))
    return res


I = integrales(6)
loc = {"z1": sp.Symbol("z1"), "zb1": sp.Symbol("zb1"), "pi": sp.pi, "ipi": 1 / sp.pi, "f2": S2, "f3": S3}
Z1, ZB1 = loc["z1"], loc["zb1"]


def coefficients(h):
    P = sp.Poly(sp.expand(sp.sympify(str(h).replace("^", "**"), locals=loc)), Z1, ZB1)
    return {m: c for m, c in P.terms()}


def T_centre(h):
    """T_{h,p}(0,0) = ⟨h·1, 1⟩ / ‖1‖⁴ = Σ_a h_{aa} I_a / I_0²."""
    hc = coefficients(h)
    return sum(c * I[a] for (a, b), c in hc.items() if a == b) / I[0]**2


def TT_centre(f, g):
    """(T_f T_g)(0,0) = Σ_k ⟨g, z^k⟩ ⟨f z^k, 1⟩ / (‖1‖⁴ ‖z^k‖²)."""
    fc, gc = coefficients(f), coefficients(g)
    tot = 0
    for k in range(5):
        a1 = sum(c * I[b + k] for (a, b), c in gc.items() if a == b + k)
        a2 = sum(c * I[a + k] for (a, b), c in fc.items() if b == a + k)
        tot += a1 * a2 / (I[0]**2 * I[k])
    return tot


def dev(expr, ordre):
    """expr = p·(c_0 + c_1 x + …) : renvoie [c_0, …, c_ordre]."""
    e = sp.series(expr * x, x, 0, ordre + 1).removeO()
    return [sp.simplify(e.coeff(x, j)) for j in range(ordre + 1)]


Tf = dev(T_centre(f), KMAX)
TTfg = dev(TT_centre(f, g), KMAX)
for k in range(KMAX + 1):
    print(f"  b_{k},f:", sp.simplify(en_sympy(M, X.toeplitz(f, k)) - Tf[k]) == 0)
    print(f"  b_{k},f,g:", sp.simplify(en_sympy(M, X.composition(f, g, k)) - TTfg[k]) == 0)
# Σ_j x^j T_{C_j}(0,0) = (T_f T_g)(0,0)
somme = 0
for j in range(KMAX + 1):
    Cj = X.produit(f, g, j, degre=2 * (KMAX - j))
    somme += x**j * T_centre(Cj)
print("  Σ_j p^{-j} T_{C_j}(0,0) = (T_f T_g)(0,0) up to order p^{-%d}:" % KMAX,
      all(sp.simplify(a - b) == 0 for a, b in zip(dev(somme, KMAX), TTfg)))

# =====================================================================  C. formules de l'article
print("\nC. Ma–Marinescu formulas (Theorems 0.1 and 0.3 of arXiv:1009.4405), non-radial metric")
for n in (1, 2):
    M = modele_kahler(n)
    z, zb = M.z, M.zb
    S = sum((z[i] * zb[i] for i in range(n)), M.zero)
    psi = (z[0]**2 * zb[0] + z[0] * zb[0]**2) * flint.fmpq(1, 3) + (M.pi * S)**2 * flint.fmpq(-1, 2) \
        + (z[0]**3 * zb[0] + z[0] * zb[0]**3) * flint.fmpq(1, 5) + z[n - 1]**2 * zb[n - 1]**2 * flint.fmpq(2, 7)
    f = 1 + z[0] + 2 * zb[n - 1] + z[0] * zb[0] + 3 * z[n - 1]**2 + z[0]**2 * zb[n - 1]
    g = zb[0] + z[0] * zb[n - 1] + 2 * zb[0]**2 + z[0] * zb[0]**2
    X = DeveloppementKahler(M, psi)
    Z = sp.symbols(f"z1:{n+1}")
    Zb = sp.symbols(f"zb1:{n+1}")
    loc = {f"z{i+1}": Z[i] for i in range(n)} | {f"zb{i+1}": Zb[i] for i in range(n)} | {"pi": sp.pi, "ipi": 1 / sp.pi}
    en = lambda p: sp.expand(sp.sympify(str(p).replace("^", "**"), locals=loc))
    phi = sp.pi * sum(Z[i] * Zb[i] for i in range(n)) + en(psi)
    fs, gs = en(f), en(g)
    en0 = {w: 0 for w in Z + Zb}
    G = sp.Matrix(n, n, lambda i, j: sp.diff(phi, Z[i], Zb[j]))
    G0inv = G.subs(en0).inv()
    rho0 = -sum(G0inv[j, i] * sp.diff(sp.log(G.det()), Z[i], Zb[j]) for i in range(n) for j in range(n)).subs(en0)
    lap_f = sum(G0inv[j, i] * sp.diff(fs, Z[i], Zb[j]) for i in range(n) for j in range(n)).subs(en0)
    b1f = rho0 / 2 * fs.subs(en0) + lap_f
    print(f"  n={n} b_1,f = (ρ/2) f + Δf:", sp.simplify(en_sympy(M, X.toeplitz(f, 1)) - b1f) == 0)
    if n == 1:
        # jet de degré 2 de C_1 = -g^{-1} ∂f ∂̄g
        u = sp.Symbol("u")
        C1 = -sp.diff(fs, Z[0]) * sp.diff(gs, Zb[0]) / G[0, 0]
        C1u = sp.series(C1.subs({Z[0]: u * Z[0], Zb[0]: u * Zb[0]}), u, 0, 3).removeO().subs(u, 1)
        print(f"  n={n} C_1(f,g) = -g^(-1) ∂f ∂̄g, degree-2 jet:",
              sp.simplify(en_sympy(M, X.produit(f, g, 1, degre=2)) - sp.expand(C1u)) == 0)
        # C_2 du Théorème 0.3, E trivial, écrit avec g = ∂∂̄φ (accouplement C-bilinéaire des formes) :
        #   C_2 = ½ g^{-2} ∇²f · ∇̄²g + ρ g^{-1} ∂f ∂̄g,   ∇²f = ∂²f - (∂ log g) ∂f
        lg = sp.log(G[0, 0])
        rho = -sp.diff(lg, Z[0], Zb[0]) / G[0, 0]
        N2f = sp.diff(fs, Z[0], 2) - sp.diff(lg, Z[0]) * sp.diff(fs, Z[0])
        N2g = sp.diff(gs, Zb[0], 2) - sp.diff(lg, Zb[0]) * sp.diff(gs, Zb[0])
        C2 = (N2f * N2g / (2 * G[0, 0]**2) + rho * sp.diff(fs, Z[0]) * sp.diff(gs, Zb[0]) / G[0, 0]).subs(en0)
        print(f"  n={n} C_2(f,g) = ½|∇²|-term + ρ ∂f ∂̄g / g  (Theorem 0.3):",
              sp.simplify(en_sympy(M, X.produit(f, g, 2)) - C2) == 0)
    else:
        C1 = -sum(G0inv[j, i] * sp.diff(fs, Z[i]) * sp.diff(gs, Zb[j]) for i in range(n) for j in range(n)).subs(en0)
        print(f"  n={n} C_1(f,g) = -g^(j̄i) ∂_i f ∂_j̄ g:", sp.simplify(en_sympy(M, X.produit(f, g, 1)) - C1) == 0)

# =====================================================================  D. E = L^m
print("\nD. E = L^m (m symbolic)")
K = 2
M = modele_kahler(1, parametres=["m"])
m = M.par["m"]
z, zb = M.z[0], M.zb[0]
psi = (z**2 * zb + z * zb**2) * flint.fmpq(1, 3) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
phi = M.pi * z * zb + psi
HE = [[tronquer_degre(M, exp_serie(M, -m * phi, 2 * K + 4), 2 * K + 4)]]
f = 1 + z + 2 * zb + z * zb + 3 * z**2 * zb
g = zb + z * zb + z**2
X, XE = DeveloppementKahler(M, psi), DeveloppementKahler(M, psi, HE=HE)
bf = [X.toeplitz(f, j) for j in range(K + 1)]
Cj = [X.produit(f, g, j, degre=2) for j in range(K + 1)]
for k in range(1, K + 1):
    att = M.normaliser(sum((bf[j] * binom_gen(1 - j, k - j) * m ** (k - j) for j in range(k + 1)), M.zero))
    print(f"  b_{k},f:", XE.toeplitz(f, k)[0][0] == att)
    att = M.normaliser(sum((Cj[j] * binom_gen(-j, k - j) * m ** (k - j) for j in range(k + 1)), M.zero))
    print(f"  C_{k}(f,g), degree-2 jet:", XE.produit(f, g, k, degre=2)[0][0] == att)

# =====================================================================  E. symboles matriciels
print("\nE1. E trivial of rank 2, matrix symbols: C_k(F,G)_ab = Σ_c C_k(F_ac, G_cb)")
M = modele_kahler(1)
z, zb = M.z[0], M.zb[0]
psi = (z**2 * zb + z * zb**2) * flint.fmpq(1, 3) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
F = [[z, 1 + zb], [z * zb, 2 * z**2]]
G = [[zb**2, z], [M.un, zb + z * zb]]
Id2 = [[M.un, M.zero], [M.zero, M.un]]
X, XE = DeveloppementKahler(M, psi), DeveloppementKahler(M, psi, HE=Id2)
for k in (1, 2):
    obt = XE.produit(F, G, k, degre=1)
    att = [[M.normaliser(sum((X.produit(F[a][c], G[c][b], k, degre=1) for c in range(2)), M.zero))
            for b in range(2)] for a in range(2)]
    print(f"  C_{k}(F,G):", obt == att, "  (C_k(F,G) ≠ C_k(G,F):", obt != XE.produit(G, F, k, degre=1), ")")

print("\nE2. L ⊕ L^{-2} in a non-adapted holomorphic frame, matrix symbols")
M = modele_kahler(1)
z, zb = M.z[0], M.zb[0]
K, DEG = 1, 2
psi = (z**2 * zb + z * zb**2) * flint.fmpq(1, 3) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
phi = M.pi * z * zb + psi
NN = 2 * K + DEG + 4
h1 = tronquer_degre(M, exp_serie(M, -phi, NN), NN)
h2 = tronquer_degre(M, exp_serie(M, 2 * phi, NN), NN)
mul = lambda A, C: [[M.normaliser(sum((A[i][k] * C[k][j] for k in range(2)), M.zero)) for j in range(2)] for i in range(2)]
B = [[M.un, z], [M.zero, M.un]]                 # B = I + z N, N nilpotent : B^{-1} = I - z N
Binv = [[M.un, -z], [M.zero, M.un]]
Bs = [[M.un, M.zero], [zb, M.un]]
HE = [[tronquer_degre(M, x, NN) for x in l] for l in mul(mul(Bs, [[h1, M.zero], [M.zero, h2]]), B)]
f1, f2_, g1, g2 = 1 + z + zb + z * zb, z**2 + 2 * zb, zb + z * zb**2, 3 * z + zb**2
Fp = mul(mul(Binv, [[f1, M.zero], [M.zero, f2_]]), B)
Gp = mul(mul(Binv, [[g1, M.zero], [M.zero, g2]]), B)
XE = DeveloppementKahler(M, psi, HE=HE)
H1 = DeveloppementKahler(M, psi, HE=[[h1]])
H2 = DeveloppementKahler(M, psi, HE=[[h2]])
for k in range(K + 1):
    obt = XE.produit(Fp, Gp, k, degre=DEG)
    diag = [[H1.produit(f1, g1, k, degre=DEG)[0][0], M.zero], [M.zero, H2.produit(f2_, g2, k, degre=DEG)[0][0]]]
    att = [[tronquer_degre(M, x, DEG) for x in l] for l in mul(mul(Binv, diag), B)]
    print(f"  C_{k}(F',G'), jet of degree {DEG}:", obt == att)
    print(f"  b_{k},F':", XE.toeplitz(Fp, k) == [[H1.toeplitz(f1, k)[0][0], M.zero], [M.zero, H2.toeplitz(f2_, k)[0][0]]])

# =====================================================================  F. E non abélien
print("\nF. Non-abelian bundle E (generic complex h^E), non-Hermitian matrix symbols")
# Formules de Ma–Marinescu (Théorèmes 0.1 et 0.3 de arXiv:1009.4405), écrites en x_0 dans le
# repère holomorphe de E (où H_E(x_0) = I), avec θ_i = H_E^{-1} ∂_i H_E et g = ∂∂̄φ :
#   b_{1,F} = (ρ/2) F + F·ΛR^E + g^{j̄i} ( ∂_i∂_j̄ F + [θ_i, ∂_j̄ F] ),
#   C_1(F,G) = − g^{j̄i} ( ∂_i F + [θ_i, F] ) ∂_j̄ G .
# (Réécriture de b_{1,f} et de C_1 ; l'ordre F·ΛR^E est contrôlé : ΛR^E·F donne un résultat faux.)
for n in (1, 2):
    M = modele_kahler(n, avec_i=True)
    I = M.par["I"]
    z, zb = M.z, M.zb
    S = sum((z[i] * zb[i] for i in range(n)), M.zero)
    psi = (z[0]**2 * zb[0] + z[0] * zb[0]**2) * flint.fmpq(1, 3) + (M.pi * S)**2 * flint.fmpq(-1, 2)
    h12 = (2 + I) * z[0] + flint.fmpq(1, 2) * zb[0] * z[0] + I * z[n - 1] * zb[0] + z[0]**2 * zb[n - 1]
    h21 = (2 - I) * zb[0] + flint.fmpq(1, 2) * z[0] * zb[0] - I * zb[n - 1] * z[0] + zb[0]**2 * z[n - 1]
    HE = [[M.un + 3 * z[0] * zb[0] + zb[0] + z[0], h12], [h21, M.un - z[n - 1] * zb[n - 1] + 2 * z[0] + 2 * zb[0]]]
    F = [[z[0] + 2 * zb[n - 1] * z[0], 1 + zb[0] + I * z[n - 1] * zb[n - 1]], [z[0] * zb[0], 2 * z[0]**2 + zb[n - 1]]]
    G = [[zb[0]**2 + zb[n - 1], z[0] + 3 * zb[0]], [M.un + I * zb[0], zb[0] + z[0] * zb[n - 1]]]
    X = DeveloppementKahler(M, psi, HE=HE)
    Z = sp.symbols(f"z1:{n+1}")
    Zb = sp.symbols(f"zb1:{n+1}")
    loc = {f"z{i+1}": Z[i] for i in range(n)} | {f"zb{i+1}": Zb[i] for i in range(n)} | {"pi": sp.pi, "ipi": 1 / sp.pi, "I": sp.I}
    en = lambda p: sp.sympify(str(p).replace("^", "**"), locals=loc)
    phi = sp.pi * sum(Z[i] * Zb[i] for i in range(n)) + en(psi)
    e0 = {w: 0 for w in Z + Zb}
    gm = sp.Matrix(n, n, lambda i, j: sp.diff(phi, Z[i], Zb[j]))
    gi = gm.subs(e0).inv()
    rho = -sum(gi[j, i] * sp.diff(sp.log(gm.det()), Z[i], Zb[j]) for i in range(n) for j in range(n)).subs(e0)
    H = sp.Matrix(2, 2, lambda a, c: en(HE[a][c]))
    Hi = H.inv()
    th = [Hi * sp.diff(H, Z[i]) for i in range(n)]
    th0 = [x.subs(e0) for x in th]
    LR = sp.zeros(2, 2)
    for i in range(n):
        for j in range(n):
            LR += gi[j, i] * (-sp.diff(th[i], Zb[j]).subs(e0))
    Fs = sp.Matrix(2, 2, lambda a, c: en(F[a][c]))
    Gs = sp.Matrix(2, 2, lambda a, c: en(G[a][c]))
    lap, c1 = sp.zeros(2, 2), sp.zeros(2, 2)
    for i in range(n):
        for j in range(n):
            dFb = sp.diff(Fs, Zb[j]).subs(e0)
            lap += gi[j, i] * (sp.diff(Fs, Z[i], Zb[j]).subs(e0) + th0[i] * dFb - dFb * th0[i])
            nF = sp.diff(Fs, Z[i]).subs(e0) + th0[i] * Fs.subs(e0) - Fs.subs(e0) * th0[i]
            c1 += -gi[j, i] * nF * sp.diff(Gs, Zb[j]).subs(e0)
    b1F = sp.Matrix(2, 2, lambda a, c: en_sympy(M, X.toeplitz(F, 1)[a][c]))
    C1 = sp.Matrix(2, 2, lambda a, c: en_sympy(M, X.produit(F, G, 1)[a][c]))
    print(f"  n={n} b_1,F:", sp.simplify(b1F - (rho / 2 * Fs.subs(e0) + Fs.subs(e0) * LR + lap)) == sp.zeros(2, 2))
    print(f"  n={n} C_1(F,G):", sp.simplify(C1 - c1) == sp.zeros(2, 2))

# =====================================================================  G. changement de repère générique
print("\nG. Generic holomorphic frame B(z) (not nilpotent), generic complex h^E")
M = modele_kahler(1, avec_i=True)
I = M.par["I"]
z, zb = M.z[0], M.zb[0]
psi = (z**2 * zb + z * zb**2) * flint.fmpq(1, 3) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
mul = lambda A, C: [[M.normaliser(sum((A[i][k] * C[k][j] for k in range(2)), M.zero)) for j in range(2)] for i in range(2)]
H = [[M.un + 3 * z * zb + zb + z, (2 + I) * z + z * zb + zb**2], [(2 - I) * zb + z * zb + z**2, M.un - z * zb + I * z**2 * zb - I * z * zb**2]]
B = [[M.un + z, z**2], [2 * z, M.un - z]]
Bs = [[M.un + zb, 2 * zb], [zb**2, M.un - zb]]
Nm = [[B[i][j] - (M.un if i == j else M.zero) for j in range(2)] for i in range(2)]
Binv, P_ = [[M.un, M.zero], [M.zero, M.un]], [[M.un, M.zero], [M.zero, M.un]]
for k in range(1, 9):                                          # B^{-1} = Σ (−N)^k
    P_ = [[tronquer_degre(M, x, 8) for x in l] for l in mul(P_, Nm)]
    Binv = [[Binv[i][j] + (-1)**k * P_[i][j] for j in range(2)] for i in range(2)]
D = 6
H2 = [[tronquer_degre(M, x, D) for x in l] for l in mul(mul(Bs, H), B)]
F = [[z + I * zb, 1 + zb * z], [z * zb**2 + 2 * zb, z**2]]
G = [[zb**2 + z, z], [M.un + I * zb, zb + z * zb]]
F2 = [[tronquer_degre(M, x, D) for x in l] for l in mul(mul(Binv, F), B)]
G2 = [[tronquer_degre(M, x, D) for x in l] for l in mul(mul(Binv, G), B)]
X1, X2 = DeveloppementKahler(M, psi, HE=H), DeveloppementKahler(M, psi, HE=H2)
for k, d in ((0, 2), (1, 2)):
    att = [[tronquer_degre(M, x, d) for x in l] for l in mul(mul(Binv, X1.produit(F, G, k, degre=d)), B)]
    print(f"  jet of degree {d} of C_{k}: B^(-1) C B:", att == X2.produit(F2, G2, k, degre=d))
for k in (1, 2):
    print(f"  b_{k},F and b_{k},F,G invariant:", X1.toeplitz(F, k) == X2.toeplitz(F2, k)
          and X1.composition(F, G, k) == X2.composition(F2, G2, k))

# =====================================================================  H. cas limites
print("\nH. Edge cases")
M = modele_kahler(1)
z, zb = M.z[0], M.zb[0]
psi = (z**2 * zb + z * zb**2) * flint.fmpq(1, 3) + (M.pi * z * zb)**2 * flint.fmpq(-1, 2)
X = DeveloppementKahler(M, psi)
print("  T_1 = P: b_{k,1} = b_k:", all(X.toeplitz(1, k) == X.bergman(k) for k in range(3)))
print("  C_k(1, g) = 0:", all(X.produit(1, zb + z**2 * zb, k, degre=2).is_zero() for k in (1, 2)))
# symbole contenant π³ : oblige à reconstruire le modèle interne ; l'ordre des appels ne doit pas compter
f, g = M.pi**3 * z * zb, zb + z * zb
A, B_ = DeveloppementKahler(M, psi), DeveloppementKahler(M, psi)
a = (A.produit(zb, g, 1), A.produit(f, g, 1, degre=1), A.bergman(2))
b = (B_.produit(f, g, 1, degre=1), B_.produit(zb, g, 1), B_.bergman(2))
print("  results independent of the order of the calls (cache, variable r):", a == (b[1], b[0], b[2]))

print("\nI. Off-diagonal kernel, non-radial metric (ℂP¹ in the coordinate u = z + z²/3)")
from kernelcalculus.symboles import jet
RI, eps = 4, sp.Rational(1, 3)
N = RI + 2                       # ordre utile en t des termes multipliés par p = t^{-2}
t, Z, Zb, W, Wb = sp.symbols("t z1 zb1 w1 wb1")


def tronque(e, N):
    """e développé en t, sans les puissances t^k, k > N."""
    e = sp.expand(e)
    return sum(e.coeff(t, k) * t**k for k in range(N + 1))


def log1p(x, N):
    """log(1 + x) pour x = O(t), jusqu'à t^N."""
    r, puiss = 0, 1
    for k in range(1, N + 1):
        puiss = tronque(puiss * x, N)
        r += sp.Rational((-1)**(k + 1), k) * puiss
    return tronque(r, N)


def expser(x, N):
    """exp(x) pour x = O(t), jusqu'à t^N."""
    r, puiss = 1, 1
    for k in range(1, N + 1):
        puiss = tronque(puiss * x / k, N)
        r += puiss
    return tronque(r, N)


u = lambda a: a + eps * a**2
M = modele_kahler(1)
psi_s = tronque(log1p(sp.pi * u(t * Z) * u(t * Zb), N), N).subs(t, 1) - sp.pi * Z * Zb
J = DeveloppementKahler(M, jet(M, psi_s, N)).bergman_rescale(RI)
# noyau exact (p+1)(1 + π u(z)ū(w))^p e^{-p(φ(z)+φ(w))/2}, κ = |u'|²/(1 + π|u|²)², au point (tZ, tW)
phi = lambda a, ab: log1p(sp.pi * u(t * a) * u(t * ab), N)
lk = lambda a, ab: (log1p(2 * eps * t * a, N) + log1p(2 * eps * t * ab, N) - 2 * phi(a, ab)) / 2
L = (log1p(t**2, N) + (log1p(sp.pi * u(t * Z) * u(t * Wb), N) - (phi(Z, Zb) + phi(W, Wb)) / 2) / t**2
     + lk(Z, Zb) + lk(W, Wb) + sp.pi / 2 * (Z * Zb + W * Wb - 2 * Z * Wb))        # − log P(Z, W)
serie = expser(tronque(L, RI), RI)
print(f"  J_0 … J_{RI} = expansion of the exact kernel:",
      all(sp.expand(serie.coeff(t, r) - en_sympy(M, J[r])) == 0 for r in range(RI + 1)))
psi = jet(M, psi_s, N)
z, zb = M.z[0], M.zb[0]
Jh = DeveloppementKahler(M, psi + M.pi * (z**3 + zb**3)).bergman_rescale(RI)
print("  with a pluriharmonic part π(z³ + z̄³) added to ψ, the J_r are unchanged:", Jh == J)

print(f"\n[{time.perf_counter() - t0:.0f} s]")

fin()
