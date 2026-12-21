"""
Examples from the book by T. Barron, « Toeplitz Operators on Kähler Manifolds » (SpringerBriefs in
Mathematics, 2018), chapters 3 (sphere) and 4 (torus): EXACT comparison, at all orders
tested, with the Toeplitz matrices computed in the book.  Details: wiki, page
« Examples from Barron's book ».

Conventions: Barron writes k for what the program writes p.  Sphere: Barron's coordinate
z_B = √π z, so that φ = log(1 + |z_B|²) = log(1 + π|z|²); height ζ = |z_B|²/(1 + |z_B|²).
Torus ℂ/(ℤ + iℤ): φ = π|z|² (up to a pluriharmonic term), same coordinates as Barron.

A. Sphere, south pole (z = 0).  Only the basis vector ϕ_0 does not vanish at 0, hence
   T_f(0,0)/P(0,0) = (T_f)_00 (entry of Barron's matrix) and P_p(0,0) = p + 1.
   Prop. 3.2: (T_{ζ^m})_00 = m!(p+1)!/(p+m+1)!  ⇒  Σ_j b_{j,ζ^m}(0) p^{-j} = m!(1+1/p)/((p+2)…(p+m+1)).
B. Sphere, north pole (chart w = 1/z_B, where ζ = 1/(1 + |w|²)).  (T_f)_kk = ‖T_{ζ^m}‖ = (p+1)/(p+m+1)
   (Cor. 3.1): the program gives the expansion of the NORM in powers of 1/p.
C. Sphere, Example 3.1: (T_ζ T_ζ − T_ζ²)_00 = −(p+1)/((p+2)²(p+3)), hence b_{j,ζ,ζ} − b_{j,ζ²}.
D. Torus, characters g = e^{2πix}, h = e^{2πiy}.  Props. 4.3–4.4 give T_g T_h = e^{iπ/p} T_{gh}
   and T_{h̄} T_h = e^{−π/p} Id (exactly), hence C_j(g,h) = (iπ)^j/j! · gh and C_j(h̄,h) = (−π)^j/j!;
   also T_h(x,x)/P(x,x) = e^{−π/p} h(x) (Berezin transform): b_{j,h} = (−π)^j/j! · h.
   We check the value at 0 and the degree-2 jet of C_j(g,h).
E. Poisson bracket (Th. 2.5(iii): ik[T_f, T_g] − T_{f,g} = O(1/k)): C_1(f,g) − C_1(g,f) = −i{f,g}
   with Barron's bracket.  Torus: {f,g} = (1/2π)(f_x g_y − f_y g_x) (formula of the book, §5.3);
   sphere, non-radial symbols: {f,g} = −i (∂∂̄φ)^{-1}(f_z g_z̄ − f_z̄ g_z) computed with SymPy.
F. The function symboles.jet: round trip with affichage.en_sympy.
G. Rescaled kernels (DeveloppementKahler.bergman_rescale, toeplitz_rescale), ℂP¹:
   p^{-1} κ^{1/2} K_p(z/√p, w/√p) κ^{1/2} = P(z,w) Σ_r X_r(z,w) p^{-r/2}, compared with the expansion in
   t = 1/√p of the EXACT kernels (unitary frame, x = π z w̄):
     P_p(z,w)    = (p+1) (1+x)^p / ((1+π|z|²)(1+π|w|²))^{p/2}              (X_r = J_r);
     T_{ζ,p}(z,w) = (p+1)/(p+2) (1+x)^{p-1}(1+x+px) / ((1+π|z|²)(1+π|w|²))^{p/2}  (X_r = Q_r(ζ)),
   the second one coming from Barron's diagonal entries (T_ζ)_jj = (j+1)/(p+2) (Prop. 3.2, m = 1).
   Also: Q_r(1) = J_r, Q_{2k}(f)(0,0) = b_{k,f}.
H. Rescaled kernels, NON-radial potentials (J_1 ≠ 0), n = 1, 2: the package's computation (internal
   coordinates u = √π z) equals the direct computation in the user's coordinates.

Independent reference: the exact formulas of the book (finite sums, integrals in the orthonormal
basis of monomials or of theta functions), which use nothing from the program.

Dependencies: python-flint, sympy.
Run:  python tests/tests_barron.py        (a few seconds)

Reading the output: each line ends with True if the computed coefficients are equal to the
exact coefficients (printed list).  Summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import time
import flint
import sympy as sp
from kernelcalculus import modele_kahler, DeveloppementKahler
from kernelcalculus.affichage import en_sympy
from kernelcalculus.symboles import variables_sympy, jet

p = sp.Symbol("p")


def coefficients(expr, K):
    """[c_0, …, c_K] avec expr = Σ_j c_j p^{-j} + O(p^{-K-1}) quand p → ∞."""
    serie = sp.expand(sp.series(expr, p, sp.oo, K + 1).removeO())
    return [sp.nsimplify(serie.coeff(p, -j)) for j in range(K + 1)]


def sphere(K):
    """ℂP¹, φ = log(1 + π|z|²), développé jusqu'au degré 2K + 2 (suffisant pour b_K)."""
    M = modele_kahler(1)
    s = M.pi * M.z[0] * M.zb[0]
    psi = sum((s**j * flint.fmpq((-1)**(j + 1), j) for j in range(2, K + 2)), M.zero)
    return M, DeveloppementKahler(M, psi)


if __name__ == "__main__":
    t0 = time.perf_counter()
    K = 5
    M, X = sphere(K)
    (Z,), (ZB,) = variables_sympy(M)
    U = sp.pi * Z * ZB                                     # |z_B|²

    print("A. Sphere, south pole: b_{j,ζ^m}(0), j = 0 … 5")
    for m in (1, 2, 3):
        calcul = [en_sympy(M, X.toeplitz(jet(M, (U / (1 + U))**m, 2 * K), j)) for j in range(K + 1)]
        attendu = coefficients(sp.factorial(m) * (1 + 1 / p) / sp.prod([p + i for i in range(2, m + 2)]), K)
        print(f"  m = {m}: {calcul}: {calcul == attendu}")

    print("\nB. Sphere, north pole: expansion of ‖T_{ζ^m}‖ = (p+1)/(p+m+1)")
    for m in (1, 2, 3):
        calcul = [en_sympy(M, X.toeplitz(jet(M, (1 / (1 + U))**m, 2 * K), j)) for j in range(K + 1)]
        attendu = coefficients((p + 1)**2 / (p * (p + m + 1)), K)
        print(f"  m = {m}: {calcul}: {calcul == attendu}")

    print("\nC. Sphere, Example 3.1: (T_ζ T_ζ − T_ζ²)(0,0)/p")
    zeta, zeta2 = jet(M, U / (1 + U), 2 * K), jet(M, (U / (1 + U))**2, 2 * K)
    calcul = [en_sympy(M, X.composition(zeta, zeta, j) - X.toeplitz(zeta2, j)) for j in range(K + 1)]
    attendu = coefficients(-(p + 1)**2 / (p * (p + 2)**2 * (p + 3)), K)
    print(f"  {calcul}: {calcul == attendu}")
    calcul = [en_sympy(M, X.composition(zeta, zeta, j)) for j in range(K + 1)]
    attendu = coefficients((p + 1) / (p * (p + 2)**2), K)
    print(f"  (T_ζ T_ζ)(0,0)/p: {calcul}: {calcul == attendu}")

    print("\nD. Torus ℂ/(ℤ + iℤ), characters g = e^{2πix}, h = e^{2πiy}")
    K = 4
    T = modele_kahler(1, avec_i=True)
    Y = DeveloppementKahler(T, T.zero)                     # tore plat : ψ = 0
    (Z,), (ZB,) = variables_sympy(T)
    x, iy = (Z + ZB) / 2, (Z - ZB) / 2
    g, h = sp.exp(2 * sp.pi * sp.I * x), sp.exp(2 * sp.pi * iy)
    gT, hT, hbT = jet(T, g, 2 * K + 2), jet(T, h, 2 * K + 2), jet(T, 1 / h, 2 * K + 2)
    calcul = [en_sympy(T, Y.produit(gT, hT, j)) for j in range(K + 1)]
    attendu = [(sp.I * sp.pi)**j / sp.factorial(j) for j in range(K + 1)]
    print(f"  C_j(g, h)(0) = (iπ)^j/j!: {calcul}: {calcul == attendu}")
    calcul = [en_sympy(T, Y.produit(hT, gT, j)) for j in range(K + 1)]
    attendu = [(-sp.I * sp.pi)**j / sp.factorial(j) for j in range(K + 1)]
    print(f"  C_j(h, g)(0) = (−iπ)^j/j!: {calcul}: {calcul == attendu}")
    calcul = [en_sympy(T, Y.produit(hbT, hT, j)) for j in range(K + 1)]
    attendu = [(-sp.pi)**j / sp.factorial(j) for j in range(K + 1)]
    print(f"  C_j(h̄, h)(0) = (−π)^j/j!: {calcul}: {calcul == attendu}")
    calcul = [en_sympy(T, Y.toeplitz(hT, j)) for j in range(K + 1)]
    print(f"  b_{{j,h}}(0) = (−π)^j/j!: {calcul}: {calcul == attendu}")
    ok = all(Y.produit(gT, hT, j, degre=2) == T.normaliser(jet(T, (sp.I * sp.pi)**j / sp.factorial(j) * g * h, 2))
             for j in range(3))
    print(f"  degree-2 jets: C_j(g, h) = (iπ)^j/j! · gh, j = 0, 1, 2: {ok}")

    print("\nE. Commutator and Barron's Poisson bracket: C_1(f,g) − C_1(g,f) = −i{f,g}")
    xr, yr = sp.symbols("x y", real=True)
    gr, hr = sp.exp(2 * sp.pi * sp.I * xr), sp.exp(2 * sp.pi * sp.I * yr)
    crochet = sp.simplify((sp.diff(gr, xr) * sp.diff(hr, yr) - sp.diff(gr, yr) * sp.diff(hr, xr)) / (2 * sp.pi))
    print(f"  torus: {{g, h}} = {crochet} (Barron, Ex. 4.3: −2π g h): {sp.simplify(crochet + 2 * sp.pi * gr * hr) == 0}")
    gauche = Y.produit(gT, hT, 1, degre=2) - Y.produit(hT, gT, 1, degre=2)
    droite = jet(T, -sp.I * crochet.subs({xr: x, yr: iy / sp.I}), 2)
    print(f"  torus, degree-2 jet: {T.normaliser(gauche - droite).is_zero()}")
    K = 2
    M, X = sphere(K + 1)
    (Z,), (ZB,) = variables_sympy(M)
    phi = sp.log(1 + sp.pi * Z * ZB)
    for f, g in [(Z + 2 * ZB, ZB - Z + Z * ZB), (Z / (1 + Z * ZB), ZB**3 - Z + 2 * ZB)]:
        g_zzb = sp.diff(phi, Z, ZB)
        crochet = -sp.I / g_zzb * (sp.diff(f, Z) * sp.diff(g, ZB) - sp.diff(f, ZB) * sp.diff(g, Z))
        attendu = sp.simplify(-sp.I * crochet.subs({Z: 0, ZB: 0}))
        fM, gM = jet(M, f, 2 * K), jet(M, g, 2 * K)
        calcul = sp.simplify(en_sympy(M, X.produit(fM, gM, 1) - X.produit(gM, fM, 1)))
        print(f"  sphere, f = {f}, g = {g}: {calcul} (expected {attendu}): {sp.simplify(calcul - attendu) == 0}")

    print("\nF. symboles.jet")
    T = modele_kahler(1, parametres=["c"], avec_i=True)
    (Z,), (ZB,) = variables_sympy(T)
    e = sp.Symbol("c") * Z**2 * ZB / sp.pi + sp.I * ZB - sp.Rational(3, 7) * sp.pi**2
    print(f"  round trip jet / en_sympy: {sp.simplify(en_sympy(T, jet(T, e, 3)) - e) == 0}")
    ok = False
    try:
        jet(T, sp.sqrt(sp.pi) * Z, 1)
    except ValueError:
        ok = True
    print(f"  √π rejected (ValueError): {ok}")

    print("\nG. Rescaled kernels, ℂP¹ (comparison with the exact kernels)")
    R = 6
    M, X = sphere(R)
    z1, zb1, w1, wb1 = sp.symbols("z1 zb1 w1 wb1")
    t = sp.Symbol("t", positive=True)                                 # t = 1/√p
    Pm = sp.exp(-sp.pi / 2 * (z1 * zb1 + w1 * wb1 - 2 * z1 * wb1))      # noyau du modèle P(z,w)
    kap = 1 / ((1 + sp.pi * t**2 * z1 * zb1) * (1 + sp.pi * t**2 * w1 * wb1))    # κ^{1/2}(z/√p) κ^{1/2}(w/√p)
    x = sp.pi * t**2 * z1 * wb1
    base = sp.exp((sp.log(1 + x) - sp.log(1 + sp.pi * t**2 * z1 * zb1) / 2 - sp.log(1 + sp.pi * t**2 * w1 * wb1) / 2) / t**2)
    exact_P = (1 + t**2) * kap * base / Pm
    exact_T = t**2 * (1 + t**2) / (1 + 2 * t**2) * kap * base * (1 + x + x / t**2) / (1 + x) / Pm
    J = X.bergman_rescale(R)
    zeta = jet(M, sp.pi * z1 * zb1 / (1 + sp.pi * z1 * zb1), R)
    Q = X.toeplitz_rescale(zeta, R)
    for nom, exact, L in (("J_r (Bergman)", exact_P, J), ("Q_r(ζ) (Toeplitz)", exact_T, Q)):
        serie = sp.expand(sp.series(exact, t, 0, R + 1).removeO())
        ok = [sp.simplify(serie.coeff(t, r) - en_sympy(M, L[r])) == 0 for r in range(R + 1)]
        print(f"  {nom}, r = 0 … {R}: {ok}: {all(ok)}")
    print(f"  J_2 = {sp.expand(en_sympy(M, J[2]))}")
    print(f"  Q_2(ζ) = {sp.expand(en_sympy(M, Q[2]))}")
    print(f"  Q_r(1) = J_r: {X.toeplitz_rescale(M.un, R) == J}")
    print(f"  Q_{{2k}}(ζ)(0,0) = b_{{k,ζ}}, k ≤ 3: "
          f"{all(en_sympy(M, Q[2 * k]).subs({z1: 0, zb1: 0, w1: 0, wb1: 0}) == en_sympy(M, X.toeplitz(zeta, k)) for k in range(4))}")

    print("\nH. Rescaled kernels, non-radial potentials: package = direct computation")
    from kernelcalculus.geometrie import operateurs_kahler
    from kernelcalculus.recurrence import calculer_tous_J
    from kernelcalculus.toeplitz import Q_toeplitz
    R = 4
    for n in (1, 2):
        M = modele_kahler(n)
        z, zb, pi = M.z, M.zb, M.pi
        if n == 1:
            psi = (pi**2 * (z[0]**2 * zb[0] + z[0] * zb[0]**2) * flint.fmpq(1, 3) - pi**2 * z[0]**2 * zb[0]**2 / 2
                   + pi**3 * (z[0]**3 * zb[0]**2 + z[0]**2 * zb[0]**3) * flint.fmpq(1, 5))
        else:
            psi = (pi**2 * (z[0]**2 * zb[1] + z[1] * zb[0]**2) - pi**2 * z[0] * zb[0] * z[1] * zb[1] / 2
                   + pi**2 * (z[1]**2 * zb[1] + z[1] * zb[1]**2) * flint.fmpq(1, 4))
        X = DeveloppementKahler(M, psi)
        direct = calculer_tous_J(M, R, operateurs_kahler(M, psi, R))
        J = X.bergman_rescale(R)
        f = z[0] * zb[0] + z[0]**2 + pi * zb[n - 1]**3
        fk = [[[M.ctx.from_dict({e: c for e, c in f.to_dict().items() if sum(e[:2 * n]) == d})]] for d in range(R + 1)]
        Qd = [A[0][0] for A in Q_toeplitz(M, [[[j]] for j in direct], fk, R)]
        Q = X.toeplitz_rescale(f, R)
        print(f"  n = {n}: J_1 ≠ 0: {not J[1].is_zero()}; J_r equal (r ≤ {R}): "
              f"{all(M.normaliser(a - b).is_zero() for a, b in zip(direct, J))}; Q_r(f) equal: "
              f"{all(M.normaliser(a - b).is_zero() for a, b in zip(Qd, Q))}")

    print(f"\n[{time.perf_counter() - t0:.0f} s]")
    fin()
