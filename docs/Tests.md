# Tests and checks

A result of the program is considered established only if it agrees with an
**independent** computation: a known exact formula, a computation by another method, or a direct
numerical computation. This page lists these checks, from the most elementary to the most global.

- §1–3 give the complete tables for the core of the method ([Mathematics](Mathematics.md), §3–7): the computation
  rules, the formal projector, and the coefficients $`b_k`$ for a given metric.
- §4–7 concern the extensions (universal formulas, bundle $`E`$, Toeplitz operators, Barron's examples): their
  tables are on the corresponding pages, and are only summarized here.
- §8 gives the test files and how to run them.
- The experimental general formulas in any dimension have their own checks, on the page
  [General formulas](General-formulas.md), §3 (`tests_dimension_n.py`).

## 1. The computation rules (§§3–5 of [Mathematics](Mathematics.md))

| What is checked | Independent method | Result |
|---|---|---|
| Rules (R0)–(R3) | direct symbolic differentiation of the functions ($`n=1`$; computation done once, outside the test files) | exact |
| Normal form (Proposition 4.2) | $`\sum_\alpha b^\alpha(G_\alpha P)`$ is expanded back into $`J\cdot P`$ and the original polynomial is recovered (60 random polynomials, $`n=1,2`$) | exact |
| Commutation relations $`[b_i,b_j^+]`$, $`[z_i,b_j]`$, $`[\bar z_i,b_j^+]`$, … | applied to random kernels ($`n=1,2`$) | exact |
| Composition $`\mathcal K[F,G]`$ (Proposition 5.1) | direct numerical integration of $`\int F(Z,U)P(Z,U)G(U,Z')P(U,Z')\,dU`$ (Gauss–Hermite quadrature) | relative error $`\le3\cdot10^{-15}`$ |
| Wick formula for $`P\circ(z^\alpha\bar z^\beta P)`$ (used by the composition) | comparison with the former computation through the normal form ($`n=1,2`$, $`a`$ rational or $`2\pi`$) | exact |
| $`P\circ P=P`$, associativity of $`\mathcal K`$, $`\mathcal K[F,G]^*=\mathcal K[G^*,F^*]`$ | algebraic properties ($`n=1,2`$; adjoint: $`n=2`$) | exact |

## 2. The formal projector ([Mathematics](Mathematics.md) §6)

The model is perturbed in such a way that the perturbed projector is **known exactly**.

| Perturbation | Operators | Exact projector | Result |
|---|---|---|---|
| $`a\mapsto a+t^2\varepsilon`$ (dilation) | $`\mathcal O_2=\frac\varepsilon2(bz+\bar zb^+)`$, $`\mathcal O_4=\frac{\varepsilon^2}4z\bar z`$ | $`P_{a+t^2\varepsilon}`$ | $`J_2,J_4`$ exact, $`n=1,2`$ |
| $`Z\mapsto Z-tc`$, $`c`$ real (translation) | $`\mathcal O_1=-\frac{ac}2(b+b^+)`$, $`\mathcal O_2=\frac{a^2c^2}4`$ | $`P(Z-tc,Z'-tc)`$ | $`J_1,\dots,J_5`$ exact ($`n=1`$), $`J_1,\dots,J_4`$ ($`n=2`$) |

Moreover, the two methods of computing $`F_r`$ (expansion into products of operators according to
(4.1.89)–(4.1.91), and Proposition 6.1) give **the same polynomials** $`J_0,\dots,J_R`$ on five
families of examples.

## 3. The coefficients $`b_k`$ for a given metric ([Mathematics](Mathematics.md) §7)

| Case | Independent method | Result |
|---|---|---|
| ℂPⁿ, Fubini–Study | $`P_p(x,x)=(p+1)\cdots(p+n)`$, hence $`b_k=e_k(1,\dots,n)`$ | exact: $`n=1`$ ($`k\le4`$), $`n=2`$ ($`k\le4`$), $`n=3`$ ($`k\le3`$), $`n=4`$ ($`k\le2`$) |
| Radial metric $`\varphi=f(\pi\lvert z\rvert^2)`$, **symbolic** coefficients of $`f`$, at the centre | $`P_p(0)=1/\int_0^\infty e^{-pv}G'(v)\,dv`$ ($`v=f(s)`$, $`G=sf'(s)`$), expanded exactly by Watson's lemma ([Universal formulas](Universal-formulas.md), §2) | $`b_1,b_2,b_3`$ identical as polynomials |
| Real non-radial potentials, with rational or **complex** coefficients, $`n=1,2`$ | Z. Lu's formula for $`b_1`$, $`b_2`$; curvature invariants computed directly from the potential | exact, including complete random potentials of degree 6 |
| Non-homogeneous toric metric on ℂP¹, several points | $`b_1`$ extracted numerically from $`P_p(x,x)`$ (sum over the orthogonal basis of monomials, $`p`$ up to 1600) | error $`\le10^{-8}`$ |
| Non-homogeneous toric metric on **ℂP²**, at the point $`(1/2,1)`$ (non-diagonal Hessian, normalization by Cholesky) | $`b_1`$, $`b_2`$ extracted numerically from $`P_p(x,x)`$ ($`p\le2000`$); Lu's formula in exact rationals | program $`=`$ Lu up to $`10^{-30}`$ (coefficients in $`\sqrt\pi`$ approximated to 60 digits); deviation from the numerics $`3\cdot10^{-13}`$ ($`b_1`$) and $`2\cdot10^{-9}`$ ($`b_2`$), for a spread of the fits of $`2\cdot10^{-11}`$ and $`10^{-7}`$ (machine where `np.longdouble` has a 64-bit mantissa; on an Apple Silicon Mac, where it is only a `float64`: $`2\cdot10^{-10}`$ and $`4\cdot10^{-7}`$, spreads $`10^{-9}`$ and $`5\cdot10^{-6}`$) |
| Product $`\mathbb C\times\mathbb C`$ | $`b_k(\text{product})=\sum_{i+j=k}b_ib_j`$ | exact, $`k\le2`$ |
| $`\mathcal O_2`$ written by hand from the book, $`n=1`$ | $`b_1=r^X/8\pi=K_0/\pi`$ (Theorem 4.1.2) | exact |
| Parity | $`F_{2r+1}(0,0)=0`$ (Theorem 4.1.21) | exact |
| Computation without $`\pi`$ (Remark 7.3) | comparison with the direct computation with $`\pi`$ | exact |

## 4. The universal formulas

Direct proof of $`b_1`$, $`b_2`$; Laplace's method on the diagonal terms; reality; exact identification of $`b_2,b_3,b_4`$
in terms of $`\rho`$ (for $`b_4`$, an overdetermined system); high-precision numerical extraction of $`b_2,b_3,b_4`$ for a
non-homogeneous toric metric on ℂP¹. Table: [Universal formulas](Universal-formulas.md), §3 ("Independent checks");
details of the numerical check: same page, §4.

## 5. Non-trivial bundle $`E`$

Trivial $`E`$; $`E=L^m`$ with $`m`$ symbolic; $`L\oplus L^{-2}`$ and generic $`h^E`$ in non-adapted frames; the tangent bundle
of ℂP² (non-abelian); the formula for $`b_1`$ with $`R^E`$. Table: [Bundle E](Bundle-E.md), §3.

## 6. Toeplitz operators

Flat case (Bargmann–Fock); radial metrics with symbolic coefficients; the formulas of Ma–Marinescu for $`b_{1,f}`$,
$`C_1`$, $`C_2`$, including matrix symbols and non-abelian $`E`$; changes of frame; $`E=L^m`$; limiting cases; rescaled kernels.
Table: [Toeplitz](Toeplitz.md), §5.

## 7. Examples from Barron's book

$`b_{j,\zeta^m}`$ at the two poles of ℂP¹, the expansion of $`\lVert T_{\zeta^m}\rVert`$, products on the sphere, the exact
$`C_j`$ on the torus, and the Poisson bracket, compared with the exact matrices of T. Barron. Table:
[Examples from Barron's book](Barron-examples.md), §5 (the rescaled kernels on ℂP¹ are in the table of [Toeplitz](Toeplitz.md), §5).

## 8. Test files

Except where marked "outside the test files", each line above corresponds to a file of the folder
`tests`; running a file in a terminal, from the repository folder and with the environment
activated (for example `python tests/tests_toeplitz.py`, see [Installation](Installation.md), §4), prints
`True` for each successful check, and the last line is "All checks passed." (otherwise the failed
checks are listed). Some tests use `numpy`, `mpmath` or `sympy`
(installed by `pip install -e ".[tout]"`). The details (including the checks proposed for the future) are in
`tests/BATTERIE_DE_TESTS.md` (the test battery).

| File | Sections |
|---|---|
| `tests_couche1.py` (layer 1) | §1 |
| `tests_couche2.py` (layer 2; parts A–C), `tests_mutualisation.py` | §2 |
| `tests_bk.py`, `tests_lu.py`, `tests_cp1_torique.py`, `tests_cp2_torique.py`, `tests_couche2.py` (part D) | §3 |
| `tests_formel.py`, `tests_numerique_b3_b4.py` (long) | §4 ([Universal formulas](Universal-formulas.md), §3–4) |
| `tests_fibre.py` (bundle) | §5 ([Bundle E](Bundle-E.md), §3) |
| `tests_toeplitz.py` | §6 ([Toeplitz](Toeplitz.md), §5) |
| `tests_barron.py` | §7 ([Examples from Barron's book](Barron-examples.md), §5; parts G–H: [Toeplitz](Toeplitz.md), §5) |
| `tests_sage.py` (with `sage -python`) | SageMath interface: conversions, ℂPⁿ, Barron, bundle $`E`$ ([Using the program in SageMath](Using-SageMath.md)) |
| `tests_dimension_n.py` (~20 s; `--complet`: ~15 min) | experimental general formulas in any dimension: Xu's graphs, the formulas of Ma–Marinescu and Lu, Engliš's $`b_3`$, $`Q_2`$, the Ma–Marinescu computation of the package, covariant derivatives against a direct computation, ℂPⁿ for every $`n`$, displayed formulas read back and evaluated ([General formulas](General-formulas.md), §3) |
| `tests_english_api.py` | the English command names (`kahler_model`, `KahlerExpansion`, `X.commutator`, …) give the same results as the French ones (`modele_kahler`, `DeveloppementKahler`, `X.commutateur`, …); with `sage -python`, also the SageMath interface |

**Automatic runs on GitHub.** At every push, GitHub runs all these files with Python 3.10 and 3.12
(file `.github/workflows/tests.yml`; results in the *Actions* tab of the repository, and the badge at the
top of the README). A file fails if one of its checks prints `False`. SageMath is not installed there:
`tests_sage.py` and the SageMath part of `tests_english_api.py` are skipped, so run them locally with
`sage -python` after a change in `kernelcalculus/sagemath.py`.
