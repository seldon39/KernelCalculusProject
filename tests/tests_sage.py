"""
Tests of the SageMath interface (kernelcalculus/sagemath.py).

To be run with Sage's Python, after  sage -pip install -e .  (see the wiki, « Using the program
in SageMath »):
Run:  sage -python tests/tests_sage.py        (a few seconds)
With a Python without Sage, the file says so and stops without testing anything (exit code 0).

Numbers are written Integer(…), as Sage's preparser does in a notebook or a
.sage file: this is precisely the case where python-flint polynomials fail on their own.

A. Conversions: en_sage(depuis_sage(e)) = e for a polynomial with π^{±k}, i and a parameter.
B. ℂPⁿ, Fubini–Study, φ = log(1 + π|z|²) given as a Sage expression:
   b_k = e_k(1, …, n) (elementary symmetric function, computed by Sage) — exact reference,
   since P_p(x,x) = (p+1)⋯(p+n).  n = 1 (k ≤ 4), n = 2 (k ≤ 3).
C. Symbolic radial potential φ = s + c s² (s = π|z|²): same results as with the flint interface
   (DeveloppementKahler); b_1 = −2c (b_1 = ρ/2, ρ = −4c).
D. Barron's sphere (wiki, Examples from Barron's book): b_{j,ζ}(0) = coefficients of (p+1)/(p+2) in
   1/p (expansion computed by Sage); torus: C_j(g,h)(0) = (iπ)^j/j!, degree-1 jet.
E. Bundle E = L² ⊕ C over ℂP¹ (h^E = diag(e^{−2φ}, 1)): b_1 = diag(3, 1).
F. Errors: order too large, incorrect quadratic part.
G. Readable formulas (developpement_…): exact text and LaTeX on ℂP¹; coefficients accessible.
H. High-level interface (Kahler, X.T(f), products, commutators, Poisson bracket):
   same results as DeveloppementSage; ρ = n(n+1) on ℂPⁿ, −2 on the ball; D_1 = −i{f,g}
   (quantum-classical correspondence) on ℂP¹, ℂP², the ball and the torus; linearity of T;
   automatic extension of the orders; parameters detected in φ.
I. Rescaled kernels (X.bergman_rescale, T(f).noyau_rescale): same J_r, Q_r as DeveloppementKahler;
   J_2(0,0) = b_1 on ℂP²; text and LaTeX display (without « [ » at the start, for MathJax);
   with a pluriharmonic part π(z³ + z̄³) in φ, the J_r in the frame of φ = expansion of the exact kernel.
J. Data checks: wrong quadratic part, ψ alone, decimal numbers, conjugate, unknown coordinate,
   non-smooth symbol, operators of two manifolds, negative orders… raise a clear error;
   pluriharmonic quadratic terms accepted; matrix commutator with D_0 = [f, g].

Reading the output: each line ends with True if the result is the expected one; summary at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import time
from itertools import combinations

try:
    from sage.all import SR, Integer, I, pi, exp, log, factorial, matrix, var, taylor, prod
except ImportError:
    print("SageMath is not available in this Python: run  sage -python tests/tests_sage.py")
    sys.exit(0)

from kernelcalculus import modele_kahler, DeveloppementKahler
from kernelcalculus.sagemath import DeveloppementSage, Kahler, depuis_sage, en_sage, variables_sage


def e_k(n, k):
    """Fonction symétrique élémentaire e_k(1, …, n)."""
    return sum((prod(S) for S in combinations(range(1, n + 1), k)), Integer(0))


if __name__ == "__main__":
    t0 = time.perf_counter()

    print("A. Conversions")
    M = modele_kahler(1, parametres=["c"], avec_i=True)
    (z,), (zb,) = variables_sage(M)
    c = SR.var("c")
    e = c * z**2 * zb / pi + I * zb - Integer(3) / Integer(7) * pi**2 + pi**3 * z
    print(f"  en_sage(depuis_sage(e)) = e: {bool((en_sage(M, depuis_sage(M, e, 3)) - e).expand() == 0)}")
    print(f"  jet of exp(z) at degree 3: {bool((en_sage(M, depuis_sage(M, exp(z), 3)) - taylor(exp(z), z, 0, 3)).expand() == 0)}")

    print("\nB. ℂPⁿ, Fubini–Study: b_k = e_k(1, …, n)")
    for n, K in ((1, 4), (2, 3)):
        D = DeveloppementSage(n=Integer(n), ordre=Integer(K))
        D.potentiel(log(1 + pi * sum(a * b for a, b in zip(D.z, D.zb))))
        calcul = [D.bergman(Integer(k)) for k in range(K + 1)]
        attendu = [e_k(n, k) for k in range(K + 1)]
        print(f"  n = {n}: {calcul}: {all(bool(a == b) for a, b in zip(calcul, attendu))}")

    print("\nC. Symbolic radial potential φ = s + c s²")
    D = DeveloppementSage(n=1, ordre=Integer(2), parametres=["c"])
    z, zb, c = D.z[0], D.zb[0], D.par["c"]
    D.potentiel(pi * z * zb + c * (pi * z * zb)**2)
    M = modele_kahler(1, parametres=["c"])
    s = M.pi * M.z[0] * M.zb[0]
    X = DeveloppementKahler(M, M.par["c"] * s**2)
    for k in (1, 2):
        print(f"  b_{k} = {D.bergman(k)} (flint interface: {en_sage(M, X.bergman(k))}): "
              f"{bool((D.bergman(k) - en_sage(M, X.bergman(k))).expand() == 0)}")
    print(f"  b_1 = −2c: {bool(D.bergman(1) == -2 * c)}")

    print("\nD. Examples from Barron's book")
    K = 4
    D = DeveloppementSage(n=1, ordre=K)
    z, zb = D.z[0], D.zb[0]
    D.potentiel(log(1 + pi * z * zb))
    u = pi * z * zb
    p, x = var("p x")
    serie = taylor(((1 + x) / (1 + 2 * x)) * x, x, 0, K)            # (p+1)/(p+2) · x, x = 1/p
    attendu = [serie.coefficient(x, j) if j else serie.subs(x=0) for j in range(K + 1)]
    calcul = [D.toeplitz(u / (1 + u), Integer(j)) for j in range(K + 1)]
    print(f"  sphere, b_{{j,ζ}}(0) = {calcul}: {all(bool(a == b) for a, b in zip(calcul, attendu))}")
    T = DeveloppementSage(n=1, ordre=3, degre_max=1, avec_i=True).potentiel(pi * z * zb)
    g, h = exp(pi * I * (z + zb)), exp(pi * (z - zb))
    calcul = [T.produit(g, h, Integer(j)) for j in range(4)]
    attendu = [(I * pi)**j / factorial(j) for j in range(4)]
    print(f"  torus, C_j(g, h)(0) = {calcul}: {all(bool((a - b).expand() == 0) for a, b in zip(calcul, attendu))}")
    jet1 = T.produit(g, h, 1, degre=Integer(1))
    attendu = (I * pi * taylor(g * h, (z, 0), (zb, 0), 1)).expand()
    print(f"  torus, degree-1 jet of C_1(g, h) = iπ·gh: {bool((jet1 - attendu).expand() == 0)}")

    print("\nE. Bundle E = L² ⊕ C over ℂP¹")
    phi = log(1 + pi * z * zb)
    D = DeveloppementSage(n=1, ordre=1).potentiel(phi, HE=matrix(SR, [[exp(-2 * phi), 0], [0, 1]]))
    print(f"  b_1 = {list(D.bergman(1))}: {D.bergman(1) == matrix(SR, [[3, 0], [0, 1]])}")
    Y = Kahler(phi, HE=exp(-2 * phi))                  # HE scalaire : E = O(2), P_p = p + 3 exactement
    print(f"  Kahler(phi, HE=scalar), rank 1: {len(Y.HE) == 1 and Y.bergman(2).coefficients == [1, 3, 0]}")

    print("\nE'. Constants other than rationals, i, π (e, √2, log 2): recognised automatically")
    from sage.all import e, sqrt
    X1 = Kahler(phi)
    ok = [bool(c1 == e * c2) for c1, c2 in zip(X1.T(exp(z + zb + 1)).noyau(3).coefficients, X1.T(exp(z + zb)).noyau(3).coefficients)]
    print(f"  T(e^(z+z̄+1)) = e·T(e^(z+z̄)): {all(ok)}")
    print(f"  T(√2 |z|²): {X1.T(sqrt(2) * z * zb).noyau(2).coefficients == [0, sqrt(2) / pi, sqrt(2) / pi]}")
    print(f"  T(log(2 + |z|²)): {X1.T(log(2 + z * zb)).noyau(1).coefficients == [log(2), log(2) + 1 / (2 * pi)]}")
    Y2 = Kahler(log(1 + pi * z * zb) + log(2) * (pi * z * zb)**3)
    print(f"  constant in φ: b_2 = −12 log 2: {bool(Y2.bergman(2).coefficients[2] == -12 * log(2))}")
    c = var("c")
    print(f"  free symbol outside φ (T(c|z|²), HE = e^(-c|z|²)): {X1.T(c * z * zb).noyau(1).coefficients == [0, c / pi]}"
          f" and {Kahler(phi, HE=exp(-c * z * zb)).bergman(1).coefficients == [1, c / pi + 1]}")

    print("\nE''. Arithmetic of Toeplitz operators, public names")
    T1 = X1.T
    ok = ((T1(z) + 2).noyau(1).coefficients == [2, 2] and (2 + T1(z)).noyau(1).coefficients == [2, 2]
          and (1 - T1(z)).noyau(1).coefficients == [1, 1] and (-T1(z * zb)).noyau(1).coefficients == [0, -1 / pi]
          and (T1(z * zb) / 2).noyau(1).coefficients == [0, 1 / (2 * pi)])
    print(f"  T(f) + c, c + T(f), c − T(f), −T(f), T(f)/c: {ok}")
    refus = 0
    for essai in (lambda: T1(z) * zb, lambda: zb * T1(z), lambda: T1(z) + zb):
        try:
            essai()
        except TypeError:
            refus += 1
    print(f"  T(f) * g, g * T(f), T(f) + g with a function g are refused: {refus == 3}")
    import kernelcalculus.sagemath as interface
    print(f"  import *: public names only: {'jet' not in interface.__all__ and all(hasattr(interface, n) for n in interface.__all__)}")

    print("\nE3. Geometry in higher dimension (fast exact routes)")
    import time as _time
    debut = _time.time()
    from kernelcalculus.sagemath import CP, coordonnees
    X5 = CP(5)
    (w5, wb5) = coordonnees(5)
    ok_rho = bool(X5.scalar_curvature() == 30)                                  # n(n+1), jet of degree 4 of φ
    C5 = X5.commutateur(w5[0], wb5[1], K=1, degre=2)                       # inverse metric in rational functions
    attendu = -I * (1 + pi * sum(a * b for a, b in zip(w5, wb5))) * w5[0] * wb5[1]
    ok_crochet = bool((C5.crochet - attendu).expand() == 0) and C5.verifier()
    ok_secours = bool(Kahler(pi * z * zb + (pi * z * zb)**2 * exp(z * zb)).scalar_curvature() == -4)  # non-rational metric
    print(f"  ℂP⁵: ρ = 30, {{z1, z̄2}} = −i(1 + π|z|²) z1 z̄2 and D_1 = −i{{z1, z̄2}}, non-rational φ: "
          f"{ok_rho and ok_crochet and ok_secours}   [{_time.time() - debut:.0f} s]")

    print("\nF. Errors")
    ok = False
    try:
        DeveloppementSage(n=1, ordre=1).potentiel(phi).bergman(2)
    except ValueError:
        ok = True
    print(f"  order too large (ValueError): {ok}")
    ok = False
    try:
        DeveloppementSage(n=1, ordre=1).potentiel(2 * pi * z * zb)
    except ValueError:
        ok = True
    print(f"  quadratic part 2π|z|² (ValueError): {ok}")

    print("\nG. Readable formulas")
    from sage.all import latex
    D = DeveloppementSage(n=1, ordre=3, degre_max=2).potentiel(log(1 + pi * z * zb))
    F = D.developpement_bergman()
    print(f"  {F!r}: {repr(F) == 'P_p(x0,x0) = p + 1 + O(p^-3)'}")
    attendu = r"\begin{array}{l}\displaystyle {}P_p(x_0,x_0) = p + 1 + O(p^{-3})\end{array}"
    print(f"  LaTeX: {latex(F)}: {latex(F) == attendu}")
    F = D.developpement_toeplitz(z * zb)
    print(f"  {F!r}: {repr(F) == 'T_{z1*zb1,p}(x0,x0) = 1/pi + 1/pi·p^-1 + O(p^-3)'}")
    print(f"  F[1] = b_{{1,f}} = 1/π: {bool(F[1] == 1 / pi)}")
    F = D.developpement_produit(z, zb, 1, degre=2)
    attendu = ("T_{z1,p} T_{zb1,p} = T_{C_0,p} + p^-1 T_{C_1,p} + O(p^-2)\n"
               "  C_0 = z1*zb1 + O(|z|^3)\n  C_1 = -2*z1*zb1 - 1/pi + O(|z|^3)")
    print(f"  product (text): {repr(F) == attendu}")
    attendu = r"C_1 = -2 \, {z_{1}} {\bar{z}_{1}} - \frac{1}{\pi} + O(|z|^{3})"
    print(f"  product (LaTeX, line of C_1): {attendu in latex(F)}")
    F = D.developpement_toeplitz(pi * z * zb / (1 + pi * z * zb), nom="zeta")
    print(f"  long named symbol: {repr(F).splitlines()[1] == '  zeta = pi*z1*zb1/(pi*z1*zb1 + 1)'}")

    print("\nH. High-level interface")
    from kernelcalculus.sagemath import Kahler, CP, Plat, Boule, coordonnees
    z, zb = coordonnees()
    X = Kahler(log(1 + pi * z * zb))
    T = X.T
    print(f"  {T(z * zb).noyau()!r}: {repr(T(z * zb).noyau()) == 'T_{z1*zb1,p}(x0,x0) = 1/pi + 1/pi·p^-1 + O(p^-3)'}")
    print(f"  T(z) * T(z̄) = developpement_produit: {repr(T(z) * T(zb)) == repr(D.developpement_produit(z, zb, 2, degre=2))}")
    print(f"  {{z, z̄}} = −i(1 + π|z|²)²/π: {bool((X.poisson(z, zb) + I * (1 + pi * z * zb)**2 / pi).simplify_full() == 0)}")
    print(f"  ρ: ℂP¹ = 2, ℂP² = 6, ℂP³ = 12, ball = −2, flat = 0: "
          f"{[CP(n).courbure_scalaire() for n in (1, 2, 3)] + [Boule(1).courbure_scalaire(), Plat(1).courbure_scalaire()] == [2, 6, 12, -2, 0]}")
    print(f"  b_1 = ρ/2 (ℂP², ball B²): {all(bool(Y.bergman(1)[1] == Y.courbure_scalaire() / 2) for Y in (CP(2), Boule(2)))}")
    paires = [(X, z, zb), (X, z**2, zb + z * zb), (X, z * zb**2, exp(z)), (Boule(1), z**2 * zb, zb - z * zb),
              (Plat(1), exp(pi * I * (z + zb)), exp(pi * (z - zb)))]
    print(f"  D_1 = −i{{f,g}}, n = 1 (5 cases): {all(Y.commutateur(f, g, K=1, degre=2).verifier() for Y, f, g in paires)}")
    (z1, z2), (zb1, zb2) = coordonnees(2)
    print(f"  D_1 = −i{{f,g}}, ℂP²: {CP(2).commutateur(z1 * zb2, z2 + zb1 * z1, K=1, degre=1).verifier()}")
    a1 = [X._bf(z * zb + 2 * z**2 * zb**2, k) for k in range(3)]
    a2 = (T(z * zb) + 2 * T(z**2 * zb**2)).noyau(2).coefficients
    print(f"  linearity T(f) + 2T(g) = T(f + 2g): {all(bool(x == y) for x, y in zip(a1, a2))}")
    Y = Kahler(log(1 + pi * z * zb))
    petit, grand = Y.T(z * zb).noyau(1).coefficients, Y.T(z * zb).noyau(3).coefficients
    print(f"  automatic extension of the orders (K = 1 then 3): {petit == grand[:2] and grand == X.T(z * zb).noyau(3).coefficients}")
    a, b = SR.var("a b")
    Y = Kahler(pi * z * zb + a * (pi * z * zb)**2 + b * (pi * z * zb)**3)
    L = latex(X.commutateur(z, zb, K=1, degre=1))
    ok = L.startswith(r"\begin{array}{l}\displaystyle {}") and r"\big[T_" in L
    print(f"  LaTeX of the commutator: starts with {{}} (MathJax), left-hand side present: {ok}")
    print(f"  detected parameters {sorted(Y.par)}; b_2 = 16a² − 12b: {bool(Y.bergman(2)[2] == 16 * a**2 - 12 * b)}")

    print("\nDisplay of a manifold: the line bundle and its metric")
    # (tests avec « \ » calculés hors des f-strings : interdit dans les accolades avant Python 3.12)
    latex_cp3_ok = latex(CP(3)).startswith(r"\mathbb{CP}^{3}") and r"L=\mathcal O(1)" in latex(CP(3))
    print(f"  CP(3): {repr(CP(3)).startswith('CP^3 (Fubini–Study), line bundle L = O(1) with metric h^L = e^(-φ)')}"
          f" ; LaTeX: {latex_cp3_ok}")

    print("\nI. Rescaled kernels")
    import flint
    z, zb = coordonnees()
    X = CP(1)
    F = X.bergman_rescale(4)
    M = modele_kahler(1)
    s = M.pi * M.z[0] * M.zb[0]
    Y = DeveloppementKahler(M, sum((s**j * flint.fmpq((-1)**(j + 1), j) for j in range(2, 7)), M.zero))
    print(f"  J_r (r ≤ 4) = DeveloppementKahler.bergman_rescale: "
          f"{all(bool((a - en_sage(M, b)).expand() == 0) for a, b in zip(F.coefficients, Y.bergman_rescale(4)))}")
    u = pi * z * zb
    G = X.T(u / (1 + u), nom="ζ").noyau_rescale(4)
    w1, wb1 = SR.var("w1"), SR.var("wb1")
    print(f"  Q_2(ζ) = 1 + π z₁ w̄₁: {bool(G[2] == 1 + pi * z * wb1)}; Q_0(ζ) = Q_1(ζ) = 0: {bool(G[0] == 0) and bool(G[1] == 0)}")
    (z1, z2), (zb1, zb2) = coordonnees(2)
    J2 = CP(2).bergman_rescale(2)[2]
    print(f"  ℂP²: J_2(0,0) = 3 = b_1: {bool(J2.subs({v: 0 for v in (z1, z2, zb1, zb2, SR.var('w1'), SR.var('w2'), SR.var('wb1'), SR.var('wb2'))}) == 3)}")
    print(f"  text: {repr(X.bergman_rescale(1)).splitlines()[0] == 'p^-1 κ^1/2(z/√p) P_p(z/√p, w/√p) κ^1/2(w/√p) = P(z,w) [J_0] + O(p^-1)'}")
    L = latex(G)
    ok = L.startswith(r"\begin{array}{l}\displaystyle {}") and "P(z,w)" in L and "Q_2" in L
    print(f"  LaTeX: starts with {{}}, contains P(z,w) and Q_2: {ok}")
    # Frame of φ: φ = log(1 + π|z|²) + π(z³ + z̄³) (pluriharmonic part h + h̄, h = πz³).  Exact kernel in
    # the unitary frame of φ: (p+1)(1 + πz w̄)^p e^{-p(φ°(z)+φ°(w))/2} e^{p(h − h̄)(z)/2 − p(h − h̄)(w)/2}.
    t = SR.var("t")
    ser = exp(log(1 + t**2) + t**-2 * log(1 + pi * t**2 * z * wb1)
              - (t**-2 / 2 + 1) * (log(1 + pi * t**2 * z * zb) + log(1 + pi * t**2 * w1 * wb1))
              + t * pi / 2 * (z**3 - zb**3 - w1**3 + wb1**3) + pi / 2 * (z * zb + w1 * wb1 - 2 * z * wb1))
    ser = taylor(ser, t, 0, 3)
    J = Kahler(log(1 + u) + pi * (z**3 + zb**3)).bergman_rescale(3).coefficients
    print(f"  pluriharmonic part in φ: J_r (r ≤ 3) in the frame of φ = exact kernel: "
          f"{all(bool((ser.coefficient(t, r) - J[r]).expand() == 0) for r in range(4))}")

    print("\nJ. Data checks (clear errors instead of silently wrong results)")
    from sage.all import conjugate, matrix, diagonal_matrix
    from kernelcalculus.sagemath import Plat, Commutateur

    def erreur(f, types=(ValueError, TypeError)):
        try:
            f()
        except types:
            return True
        return False

    z, zb = coordonnees()
    s = pi * z * zb
    X = CP(1)
    cas = {
        "quadratic part 2π|z|²": lambda: Kahler(log(1 + 2 * s)),
        "ψ alone (no π|z|²)": lambda: Kahler(-s**2 / 2),
        "no coordinate in φ": lambda: Kahler(SR(0)),
        "decimal number": lambda: Kahler(s - SR(0.5) * s**2),
        "conjugate(z)": lambda: X.T(z * conjugate(z)),
        "z2 on ℂP¹": lambda: X.T(SR.var("z2")),
        "symbol 1/z": lambda: X.T(1 / z),
        "two manifolds": lambda: X.T(z) * Plat(1).T(zb),
        "K = −1": lambda: X.bergman(-1),
        "commutator, K = 0": lambda: X.commutateur(z, zb, 0),
        "CP(0)": lambda: CP(0),
        "three operators": lambda: X.T(z) * X.T(zb) * X.T(z),
        "rescaled kernel, pluriharmonic part of degree 2": lambda: Kahler(log(1 + s) + z**2 + zb**2).bergman_rescale(1),
    }
    print(f"  refused with ValueError/TypeError: {all(erreur(f) for f in cas.values())} "
          f"({[nom for nom, f in cas.items() if not erreur(f)] or 'all'})")
    print(f"  pluriharmonic quadratic part z² + z̄² accepted: b = {Kahler(log(1 + s) + z**2 + zb**2).bergman(2).coefficients}: "
          f"{Kahler(log(1 + s) + z**2 + zb**2).bergman(2).coefficients == [1, 1, 0]}")
    H = Kahler(log(1 + s), HE=diagonal_matrix([1 / (1 + s), 1 / (1 + s)**2]))
    C = H.commutateur(matrix([[z, 0], [0, 0]]), matrix([[0, zb], [0, 0]]), 1, 2)
    print(f"  matrix symbols: D_0 = [f, g] = E_12 z z̄: {C.D0 == matrix([[0, z * zb], [0, 0]])}; "
          f"display: {'D_0 =' in repr(C) and '-i{' not in repr(C)}")

    print(f"\n[{time.perf_counter() - t0:.0f} s]")
    fin()
