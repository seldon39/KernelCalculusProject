"""
English names of the commands (kernelcalculus/english.py and kernelcalculus/sagemath.py).

The package was written with French names; every command also has an English name.  This file
checks that the two names give the same results, so that the English documentation (docs/) and the
French names used inside the code describe the same program.

A. Developer-level aliases are the same objects as the French functions.
B. Main commands (Model, kahler_model, KahlerExpansion, product, bergman_rescaled, …): same
   results as their French counterparts on ℂP¹ and on a non-radial potential; English and
   French keyword arguments both accepted.
C. SageMath interface (only if this file is run with Sage's Python): coordinates, Flat, Ball,
   X.commutator, X.metric, X.scalar_curvature, T(f).kernel, .expansion, .check, SageExpansion…
   give the same results as the French names.

Run:  python tests/tests_english_api.py            (a few seconds; part C is skipped)
      sage -python tests/tests_english_api.py      (with part C)

Reading the output: each line ends with True if the check passed; summary at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # to find _verification.py
from _verification import print, fin
import flint
import kernelcalculus as kc
from kernelcalculus import noyau, operateurs, recurrence, geometrie, toeplitz


if __name__ == "__main__":
    print("A. Developer-level aliases")
    paires = [(kc.kernel_P, noyau.noyau_P), (kc.add_kernels, noyau.additionner), (kc.scale_kernel, noyau.multiplier_coef),
              (kc.apply_b, noyau.appliquer_b), (kc.apply_bplus, noyau.appliquer_bplus), (kc.multiply_z, noyau.multiplier_z),
              (kc.multiply_zb, noyau.multiplier_zb), (kc.multiply_monomial, noyau.multiplier_monome),
              (kc.normal_form, noyau.forme_normale), (kc.expand, noyau.developper), (kc.compose, noyau.composer),
              (kc.value_at_zero, noyau.valeur_en_zero), (kc.Operator, operateurs.Operateur), (kc.monomial, operateurs.monome),
              (kc.apply, operateurs.appliquer), (kc.compute_all_J, recurrence.calculer_tous_J),
              (kc.kahler_operators, geometrie.operateurs_kahler), (kc.kahler_series, geometrie.series_kahler),
              (kc.truncate, geometrie.tronquer), (kc.product_jets, toeplitz.jets_produit),
              (kc.inverse_model, toeplitz.inverse_modele), (kc.homogeneous_part, toeplitz.partie_de_degre)]
    print(f"  {len(paires)} aliases are the French objects: {all(a is b for a, b in paires)}")

    print("\nB. Main commands")
    M = kc.kahler_model(1)
    Mf = kc.modele_kahler(1)
    print(f"  kahler_model(1) and modele_kahler(1) have the same variables: {M.ctx is Mf.ctx}")
    z, zb = M.z[0], M.zb[0]
    s = M.pi * z * zb
    psi = sum((s**j * flint.fmpq((-1)**(j + 1), j) for j in range(2, 7)), M.zero)        # ℂP¹
    X, Xf = kc.KahlerExpansion(M, psi), kc.DeveloppementKahler(M, psi)
    ok = all(X.bergman(k) == Xf.bergman(k) for k in range(3))
    ok &= all(X.toeplitz(z * zb, k) == Xf.toeplitz(z * zb, k) for k in range(3))
    ok &= X.composition(z, zb, 2) == Xf.composition(z, zb, 2)
    ok &= all(X.product(z, zb, k, degree=2) == Xf.produit(z, zb, k, degre=2) for k in range(3))
    ok &= X.bergman_rescaled(3) == Xf.bergman_rescale(3) and X.toeplitz_rescaled(z * zb, 3) == Xf.toeplitz_rescale(z * zb, 3)
    print(f"  KahlerExpansion = DeveloppementKahler on ℂP¹ (bergman, toeplitz, composition, product, rescaled): {ok}")
    psi2 = M.pi**2 * (z**2 * zb + z * zb**2) / 3 - M.pi**2 * z**2 * zb**2 / 2
    print(f"  kahler_bergman_coefficient = coefficient_bergman_kahler (non-radial, k = 2): "
          f"{kc.kahler_bergman_coefficient(M, psi2, 2) == kc.coefficient_bergman_kahler(Mf, psi2, 2)}")
    O = kc.kahler_operators(M, psi2, 4)
    print(f"  compute_J(method=…) = compute_J(methode=…) = calculer_J: "
          f"{kc.compute_J(M, 4, O, method='mots') == kc.compute_J(M, 4, O, methode='mots') == recurrence.calculer_J(M, 4, O)}")
    print(f"  bergman_coefficient(method='mots') = coefficient_bergman: "
          f"{kc.bergman_coefficient(M, 2, O, method='mots') == recurrence.coefficient_bergman(M, 2, O)}")
    MM, MF = kc.Model(n=1, a=[2], with_pi=True, parameters=["c"]), kc.Modele(n=1, a=[2], avec_pi=True, parametres=["c"])
    print(f"  Model(with_pi, parameters) = Modele(avec_pi, parametres): {MM.ctx is MF.ctx and MM.P00() == MF.P00()}")
    print(f"  Model also accepts the French keywords: {kc.Model(n=1, a=[2], avec_pi=True).P00() == 1}")
    print(f"  M.normalize = M.normaliser, M.one = M.un, M.constant: "
          f"{M.normalize(M.pi * M.ipi) == M.un and M.one == M.un and M.constant(3) == 3 * M.un}")
    try:
        import sympy as sp
        Mi = kc.kahler_model(1, with_i=True)
        (Z,), (ZB,) = kc.sympy_variables(Mi)
        print(f"  jet, to_sympy, with_i: {sp.simplify(kc.to_sympy(Mi, kc.jet(Mi, sp.exp(sp.I * Z), 2)) - (1 + sp.I * Z - Z**2 / 2)) == 0}")
    except ImportError:
        print("  (SymPy absent: jet / to_sympy not checked)")

    try:
        from sage.all import log, pi, I, exp
    except ImportError:
        print("\nC. SageMath interface: skipped (run with  sage -python tests/tests_english_api.py)")
        fin()
        sys.exit(0)                      # fin() leaves the program only if a check failed
    import kernelcalculus.sagemath as ks
    print("\nC. SageMath interface")
    z, zb = ks.coordinates()
    print(f"  coordinates = coordonnees: {(z, zb) == ks.coordonnees()}")
    X = ks.Kahler(log(1 + pi * z * zb), name="CP1")
    print(f"  Kahler(name=…), repr: {repr(X).startswith('CP1, positive line bundle L with |e_L|^2 = e^(-φ) in a local holomorphic frame')} ; Kahler(parameters=…): {sorted(ks.Kahler(pi * z * zb, parameters=['c']).par) == ['c']}")
    Y = ks.Kahler(log(1 + pi * z * zb), name="CP^1", line_bundle=r"\mathcal O(1)")
    ok = (repr(Y).startswith(r"CP^1, line bundle L = \mathcal O(1) with metric h^L = e^(-φ)")
          and r"L=\mathcal O(1)" in Y._latex_() and r"\text{positive line bundle}" in X._latex_())
    print(f"  Kahler(line_bundle=…): {ok}")       # (le test est calculé avant : pas de « \ » dans une f-string avant Python 3.12)
    print(f"  metric = metrique, scalar_curvature = courbure_scalaire: "
          f"{X.metric() == X.metrique() and bool(X.scalar_curvature() == X.courbure_scalaire() == 2)}")
    T = X.T
    print(f"  T(f).kernel = noyau: {T(z * zb).kernel().coefficients == T(z * zb).noyau().coefficients}")
    print(f"  (T(f) T(g)).expansion = developpement: {repr((T(z) * T(zb)).expansion(K=1, degree=1)) == repr((T(z) * T(zb)).developpement(K=1, degre=1))}")
    C, Cf = X.commutator(z, zb, K=1, degree=2), X.commutateur(z, zb, K=1, degre=2)
    print(f"  commutator = commutateur, check = verifier: {repr(C) == repr(Cf) and C.check() == Cf.verifier() is True}")
    print(f"  bergman_rescaled, kernel_rescaled: {X.bergman_rescaled(2).coefficients == X.bergman_rescale(2).coefficients and T(z * zb).kernel_rescaled(2).coefficients == T(z * zb).noyau_rescale(2).coefficients}")
    print(f"  T(f, name=…): {repr(T(pi * z * zb / (1 + pi * z * zb), name='zeta')) == 'T_{zeta,p}'}")
    print(f"  Flat, Ball: {repr(ks.Flat(1)).startswith('flat C^1, line bundle L trivial') and bool(ks.Ball(1).scalar_curvature() == -2)}")
    D = ks.SageExpansion(n=1, order=2, max_degree=1, with_i=True).potential(pi * z * zb)
    g, h = exp(pi * I * (z + zb)), exp(pi * (z - zb))
    print(f"  SageExpansion (order, max_degree, with_i, potential, product): {bool(D.product(g, h, 1) == I * pi)}")
    print(f"  SageExpansion.*_expansion = developpement_*: {repr(D.toeplitz_expansion(z * zb, 1)) == repr(D.developpement_toeplitz(z * zb, 1))}")
    print(f"  from_sage / to_sage: {bool(ks.to_sage(X.M, ks.from_sage(X.M, pi * z**2 * zb, 3)) == pi * z**2 * zb)}")
    fin()
