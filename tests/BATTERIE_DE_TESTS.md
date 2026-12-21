# Test suite

This file lists the tests of the `kernelcalculus` package: those that already exist (✅) and those
that we propose to add (☐). For each test, we state **what it checks**
and **why it is independent** (or not) of the code under test. A good test must
not redo the same computation as the code: otherwise it repeats the same errors.

Running the existing tests (from the repository folder, after `pip install -e ".[tout]"`):

```bash
python tests/tests_couche1.py
python tests/tests_couche2.py
python tests/tests_cp1_torique.py
python tests/tests_bk.py
python tests/tests_mutualisation.py
python tests/tests_lu.py            # ~3 min
python tests/tests_formel.py        # ~10 s; --complet: ~10 min
python tests/tests_fibre.py         # bundle E, ~10 s
python tests/tests_toeplitz.py      # Toeplitz, ~30 s
python tests/tests_cp2_torique.py   # ~45 s; --rapide: ~20 s
python tests/tests_numerique_b3_b4.py   # 5 to 25 min depending on the machine
python tests/tests_barron.py        # examples from Barron's book, a few seconds
sage -python tests/tests_sage.py    # SageMath interface (Sage's Python), a few seconds
python tests/tests_english_api.py   # English names = French names (with sage -python: also the Sage interface)
python tests/tests_dimension_n.py   # experimental general formulas in any dimension, ~20 s; --complet: ~15 min
```

Each printed line ends with `True` if the test passes.

### How to use this page

- **Where to type these commands.** In a *terminal*, placed in the repository folder (the one that
  contains `pyproject.toml`), with the virtual environment activated (see the *Installation* page of
  the wiki). The text after `#` is a comment (indicative running times), not to be typed.
- **Reading the output of a test.** Each check prints a line that ends with `True`
  (passed) or `False` (failed). The numbers in brackets, such as `[0.12 s]`, are computation
  times. A few lines print only a value (a numerical gap, a polynomial, a list of
  words): they must be read by eye, and the header of the file says what one should see there.
- **Summary and exit code.** Each file ends with `All checks passed.`
  or with the list of failed checks. In the latter case, the program ends with
  *exit code* 1 instead of 0 (the exit code is the integer a program returns to the system:
  0 = success); this is what a continuous-integration tool looks at. The mechanism is in
  `tests/_verification.py`.
- **Headers.** Each file `tests_*.py` begins with a text (docstring) that says what it
  checks, against which reference, and how to read what it prints.
- **The symbols.** ✅: test written and present in the repository (unless marked « outside the repository »);
  ☐: proposed test, not yet written.
- **The « Independence » column.** It says how independent the reference is from the code under
  test. *Medium*: the test compares the program with itself along another path (associativity,
  round trip, symmetry): it detects inconsistencies, not an error made in the same way
  everywhere. *Strong*: the reference is a known exact formula, another computation method, or a
  separate SymPy computation. *Very strong*: the reference is a direct numerical computation of the
  Bergman kernel, or an exact identity that uses none of the program's formulas.
- **The « layers ».** The program is organised in layers (*Architecture* page of the wiki):
  layer 0 = rewriting rules and normal form, layer 1 = composition K[F, G] (file
  `kernelcalculus/noyau.py`), layer 2 = recursion giving the J_r (`recurrence.py`), layer 2' =
  Toeplitz (`toeplitz.py`), layer 3 = the O_r derived from the geometry (`geometrie.py`, `fibre.py`;
  `kahler.py` contains the O_2 of the book written by hand). The numbers (4.1.89), Theorem 4.1.22…
  refer to the book by Ma–Marinescu; « Proposition 6.1 », « Lemma 7.1.1 »… to the book or to the wiki
  depending on the context of the line.

| File | Tables of this page |
|---|---|
| `tests_couche1.py` | Layer 0, Layer 1 (composition, Wick formula) |
| `tests_couche2.py` | Layer 2, Kähler case (O_2 of the book, b_1 = K_0/π) |
| `tests_mutualisation.py` | Pooled method |
| `tests_cp1_torique.py` | Kähler case (numerical validations) |
| `tests_bk.py`, `tests_cp2_torique.py` | Automatic computation of b_k |
| `tests_lu.py` | Kähler case, Automatic computation of b_k, Complex coefficients (part C) |
| `tests_numerique_b3_b4.py` | Kähler case, Automatic computation of b_k, Complex coefficients and universal formulas |
| `tests_formel.py` | Complex coefficients and universal formulas |
| `tests_fibre.py` | Non-trivial bundle E |
| `tests_toeplitz.py` | Toeplitz operators |
| `tests_barron.py` | Examples from Barron's book |
| `tests_sage.py` | SageMath interface |
| `tests_english_api.py` | English command names |
| `tests_dimension_n.py` | General formulas in any dimension (experimental) |

---

## Layer 0 — rewriting rules

Existing tests: `tests_couche1.py`, parts 1 and 4.

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | Round trip `developper(forme_normale(h)) == h` (n = 1, 2; 60 random polynomials) | The normal form does represent the same function as h·P | Medium: `developper` uses another formula, b(JP) = (−2∂J + a(z̄ − w̄)J)P |
| ✅ | Commutation relations [b,b⁺] = −2a, [z,b] = 2, [z̄,b⁺] = −2, [z̄,b] = 0, [z,b⁺] = 0 (n = 1, 2, on random kernels) | Mutual consistency of the four elementary actions | Medium: two orders of application are compared |
| ☐ | Symbolic check of the rules (R0)–(R3) with SymPy for **n = 2** (already done for n = 1, outside the repository) | The rules themselves | Strong: direct differentiation of functions |
| ☐ | Uniqueness of the normal form: two ways of writing the same operator give the same dictionary | Hypothesis of Lemma 7.1.1 | Medium |

## Layer 1 — composition of kernels K[F, G]

Existing tests: `tests_couche1.py`, parts 2, 3, 5 (and 6 for the Wick formula, below).

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | K[F,G] against numerical integration (Gauss–Hermite 60×60), n = 1, a = 1 and 3/2 | The composition formula | **Strong**: integrates the Gaussians directly. Gap ≈ 3·10⁻¹⁵ (printed value, to be read: the line does not print `True`/`False`) |
| ✅ | K[1,1] = 1, i.e. P∘P = P (n = 1, 2) | Normalisation of P | Medium |
| ✅ | Associativity K[K[F,G],H] = K[F,K[G,H]] (n = 1, 2) | Internal consistency | Medium |
| ✅ | Adjoint: K[F,G]* = K[G*,F*] (n = 2) | Compatibility with the adjoint | Medium |
| ☐ | Numerical integration for **n = 2** (4D quadrature, ~20⁴ points, vectorised with numpy) | K[F,G] in dimension 2 | Strong |
| ☐ | Explicit formulas of the book (Lemma 7.1.2, (7.1.9)–(7.1.12)) | Conventions shared with Ma–Marinescu | Strong (provided the conventions are read correctly) |
| ☐ | K[F,G] for different a_i (a_1 ≠ a_2) against numerical integration | Role of the a_i | Strong |

## Layer 2 — recursion (4.1.89) and coefficients F_r

Existing tests: `tests_couche2.py`, parts A, B, C. We look for the F_r of the expansion
F_0 + t F_1 + t² F_2 + … of the spectral projector of L_t = L + Σ t^r O_r, with F_r = J_r P.

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | List of the words of F_1 and F_2 compared with Theorem 4.1.22 (8 words for F_2) | Neumann expansion + residues | Strong (comparison with the book, by eye) |
| ✅ | **Dilation** a → a + t²ε: exact J_2, J_4 (n = 1, 2) | Full recursion, even orders, words with several O | **Strong**: the exact answer ∂_a P is known |
| ✅ | **Translation** Z → Z − tc: exact J_1 … J_5 (n = 1), J_1 … J_4 (n = 2) | Odd orders, O_1 ≠ 0 | **Strong**: the exact answer P(Z−tc, Z'−tc) is known |
| ☐ | Automatic (not by eye) comparison of the words of F_2 with (4.1.93) | Same | Strong |
| ☐ | Composition of two exact perturbations (dilation + translation at the same time) | Cross terms | Strong |
| ☐ | Translation in a complex direction (c complex) | Complex coefficients | Strong — possible since complex coefficients are supported; not yet written |
| ☐ | Hermiticity J_r* = J_r for all the cases above | Symmetry | Medium |

## Kähler case (n = 1)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | O_2 formally self-adjoint | Translation of (4.1.100) in terms of b, b⁺ | Medium |
| ✅ | b_1 = K_0/π = r^X/(8π), K_0 = ⟨R(∂_z,∂_z̄)∂_z,∂_z̄⟩ (formula (4.1.8)/(4.1.110)) | Translation of O_2 + recursion | Medium: same O_2 as the book, but a computation independent of the hand computation (4.1.109)–(4.1.110) |
| ✅ | ℂP¹, Fubini–Study (area 1): P_p(x,x) − p computed numerically, extrapolated: b_1 = 1, b_2 = 0 (`tests_cp1_torique.py`; only b_1 is checked automatically, b_2 is printed for information) | Conventions (r^X = 8π, normalisation of P) | **Strong** |
| ✅ | ℂP¹, **non-homogeneous** toric metric (ε = 0.3): b_1 extrapolated from P_p (p = 100…1600) against b_1 = r^X/(8π) from the program, at 5 points (`tests_cp1_torique.py`) | Full chain O_2 → b_1 + conventions K_0 ↔ r^X | **Very strong**: gap ≤ 10⁻⁸ (6·10⁻⁷ at the slowest point) |
| ✅ | b_2 in dimension 1 against Lu's formula (Z. Lu 2000) — done with the automatic O_r of `geometrie.py`, see `tests_lu.py` | O_3, O_4, recursion of order 4 | Strong |
| ✅ | Same toric test for b_2, b_3, b_4, away from the centre (`tests_numerique_b3_b4.py`) | O_3, O_4, … | **Very strong** |

## Automatic computation of b_k (`geometrie.py`, `tests_bk.py`)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | Closed formula for L_t (holomorphic coordinates) compared with the definition, SymPy, n = 1, non-radial potential | Layer 3 itself | **Strong** (outside the repository for now) |
| ✅ | ℂPⁿ Fubini–Study, b_k = e_k(1,…,n): n = 1 (k ≤ 4), n = 2 (k ≤ 4), n = 3 (k ≤ 3), n = 4 (k ≤ 2) | The whole chain, n ≥ 2, coupled potential | **Strong** (exact formula) |
| ✅ | Radial potential with symbolic coefficients f_2, f_3, f_4: b_1, b_2, b_3 against Watson's lemma | Exact b_k as a polynomial | **Very strong** |
| ✅ | Symbolic non-radial potential (n = 1, 2): b_1 = r^X/(8π) | Non-radial terms, O_1, O_3 ≠ 0 | Strong |
| ✅ | Parity F_1(0,0) = F_3(0,0) = 0 | Structure | Medium |
| ✅ | Product ℂ × ℂ: b_k = Σ b_i b_j (k ≤ 2) | n = 2 | Strong |
| ✅ | Internal computation without π identical to the direct computation with π (3 potentials including high powers of π, b_1 and b_2) | Change of coordinates u = √π z | Strong |
| ✅ | Performance before/after optimisation: results identical character for character (non-radial b_2..b_4, symbolic radial b_6, ℂP² b_4) | No regression | Strong |
| ☐ | Add to the repository the SymPy test of the closed formula for L_t | Same | Strong |
| ✅ | b_1, b_2 against Lu's formula (Z. Lu 2000): ℂP¹⁻³, symbolic radial, non-radial n = 1 (symbolic, random) and n = 2 (complete random) (`tests_lu.py`) | General b_2, including the term \|R\|² − 4\|Ric\|² + 3ρ² | **Strong**: curvature invariants computed independently (SymPy) |
| ✅ | Non-homogeneous toric metric on ℂP², point (1/2, 1), non-diagonal Hessian: b_1, b_2 from the program = Lu's formula (up to 10⁻³⁰: coefficients in √π approximated to 60 digits) = numerical extraction of P_p (gaps 3·10⁻¹³, 2·10⁻⁹) (`tests_cp2_torique.py`) | b_1, b_2, n = 2, normalisation of the coordinates | **Very strong** |
| ☐ | Same test for b_3 in dimension 2 | b_3, n = 2 | Very strong |
| ✅ | b_2 away from the origin on toric ℂP¹ (`tests_numerique_b3_b4.py`) | change of point + normalisation of the coordinates | Very strong |

## Pooled method (`tests_mutualisation.py`)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | J_0 … J_R identical to the method of words: dilation (n=2, R=4), translation (R=5), O_2 of the book (R=4), symbolic non-radial potential (R=4), ℂP² (R=4) | The invariant-subspace method | **Strong**: two different algorithms |
| ✅ | All the previous tests (exact cases, ℂPⁿ, Laplace) pass with the new default method | Same | Strong |

## Complex coefficients and universal formulas (`tests_lu.py` part C, `tests_formel.py`)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | Lu's formula for b_1, b_2 with potentials with random complex coefficients (n = 1, 2) | Conjugation of the coefficients, symbol I | Strong |
| ✅ | b_1 = -2 a22, b_2 = 16 a22² - 12 a33 in K-coordinates (n = 1) | Symbolic computation | Strong (direct proof: weights, rotations, radial case; see Universal formulas §2) |
| ✅ | Diagonal terms of the symbolic b_3 = radial formula (Laplace) | Symbolic computation | Strong |
| ✅ | Symbolic b_k invariant under conjugation | Reality | Medium |
| ✅ | b_2, b_3 (and b_4 with --complet) in terms of ρ: exact identification, expected coefficients | Curvature formulas (n = 1) | Strong (invariants computed independently; b_4 overdetermined) |
| ✅ | b_1 = ρ/2 in dimension 2 (K-coordinates) | Symbolic computation n = 2 | Strong |
| ✅ | b_3, b_4 (formulas in ρ) against a 32-digit numerical extraction of P_p(x,x) on non-homogeneous toric ℂP¹, away from the centre (`tests_numerique_b3_b4.py`, 5 to 25 min) | Curvature formulas, non-radial terms | **Very strong**: b_3 to 5·10⁻⁵, b_4 to 0.3 % |
| ✅ | Curvature formulas in any dimension n (b_2 of Lu, b_3 of Engliš, …): done by another method, see « General formulas in any dimension » below | Curvature formulas n ≥ 2 | Strong |

## Layer 1 — Wick formula

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | `_centre_wick` (closed formula) = `_centre_forme_normale` for all monomials of degree ≤ 3 in each variable (n = 1, 2; a rational or 2π) (`tests_couche1.py`) | The formula used by `composer` | **Strong**: two different methods |

## Non-trivial bundle E (`tests_fibre.py`)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | E trivial of rank 2: b_k(E) = b_k · Id | Matrix version of the recursion | Medium |
| ✅ | E = L^m, m symbolic, non-radial metric: b_k(E) = Σ_j C(n−j,k−j) m^{k−j} b_j (n = 1: k ≤ 3; n = 2: k ≤ 2) | Connection of E at all orders | **Very strong** (exact identity L^p ⊗ L^m = L^{p+m}) |
| ✅ | L ⊕ L^{−2} in a non-adapted holomorphic frame e·B(z) (h^E non-diagonal): b_k = diag(…) | Non-commutativity, square root of h^E | **Strong** (independence of the frame) |
| ✅ | b_1 = ρ/2·Id + g^{j̄i}R^E_{ij̄} (Theorem 4.1.2), h^E with complex coefficients, n = 1, 2 | General b_1 | **Strong** (R^E computed with SymPy) |
| ✅ | E = T^{1,0}ℂP² (non-abelian): b_1 = 6·Id, b_2 = 8·Id (Euler sequence); generic h^E and generic frame: b_1, b_2 unchanged, b_2 Hermitian | b_2 with non-abelian E | **Very strong** |
| ☐ | b_2 with E against the formula from the literature (L. Wang) | General b_2 with E | Strong |

## Toeplitz operators (`tests_toeplitz.py`)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | Flat case (Bargmann–Fock), n = 1, 2: b_{k,f} = D^k f/(π^k k!), C_k (k ≤ 3, degree-2 jets) | Q_r, inversion of h ↦ K[1,h] | **Strong** (exact formulas) |
| ✅ | Symbolic radial metric, at the centre, non-radial symbols: b_{k,f}, b_{k,f,g} (k ≤ 2) and Σ_j p^{−j} T_{C_j}(0,0) = (T_f T_g)(0,0) | The whole chain, jets of C_j | **Very strong** (exact computation in the basis of monomials + Watson) |
| ✅ | b_{1,f}, C_1 (arXiv:1009.4405, Theorems 0.1 and 0.3), n = 1, 2; C_2 (Theorem 0.3, n = 1), non-radial metric | First coefficients | **Strong** (SymPy) |
| ✅ | E = L^m, m symbolic: T^{L^m}_{f,p} = T_{f,p+m} (b_{k,f}, jets of C_k, k ≤ 2) | Toeplitz with E | **Very strong** |
| ✅ | Matrix symbols: bilinearity (E trivial of rank 2), change of frame of E | Order of products, frame | Strong |
| ☐ | Numerical extraction of T_{f,p}(x,x) for a non-homogeneous toric metric (away from the centre) | b_{2,f} away from the centre | Very strong |
| ✅ | Non-abelian E, matrix symbols: b_{1,F}, C_1(F,G) (n = 1, 2); generic holomorphic frame (jets of C_0, C_1, b_{k,F}, b_{k,F,G}); edge cases (T_1 = P, order of the calls) | Non-commutativity, frame, cache | Strong |
| ✅ | I. Off-diagonal kernel J_0…J_4 for a non-radial metric (ℂP¹ in the coordinate u = z + z²/3) against the expansion of the exact kernel; J_r unchanged by a pluriharmonic part of ψ | Assumption 2.0 in the holomorphic-unitary frame; frame of L | **Very strong** (exact kernel) |
| ☐ | b_{2,f} against Theorem 0.1 of the paper | General b_{2,f} | Strong (beware of the conventions) |

## Examples from Barron's book (`tests_barron.py`)

T. Barron, *Toeplitz Operators on Kähler Manifolds* (2018), chapters 3 and 4; wiki, page *Examples from Barron's book*.

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | ℂP¹, south pole: b_{j,ζ^m}(0) = coefficients of m!(1 + 1/p)/((p+2)…(p+m+1)), m = 1, 2, 3, j ≤ 5 | High-order b_{j,f}, symbols vanishing to order 2m | **Very strong** (exact matrices of the book) |
| ✅ | ℂP¹, north pole: expansion of ‖T_{ζ^m}‖ = (p+1)/(p+m+1), j ≤ 5 | b_{j,f}; norm read off the kernel | **Very strong** |
| ✅ | ℂP¹: b_{j,ζ,ζ} and b_{j,ζ,ζ} − b_{j,ζ²} at 0 (Example 3.1), j ≤ 5 | Composition T_f T_g | **Very strong** |
| ✅ | Torus: C_j(g,h) = (iπ)^j/j! gh, C_j(h,g), C_j(h̄,h) = (−π)^j/j!, j ≤ 4; degree-2 jets | C_j at all orders, complex symbols | **Very strong** (exact identities of the book) |
| ✅ | C_1(f,g) − C_1(g,f) = −i{f,g} (torus: real bracket of the book; sphere: SymPy) | Sign convention of the bracket | Strong |
| ✅ | symboles.jet: round trip with en_sympy; rejection of √π | Conversion of the symbols | Medium |
| ✅ | Rescaled kernels (bergman_rescale, toeplitz_rescale) on ℂP¹: J_r and Q_r(ζ), r ≤ 6, against the expansion in 1/√p of the exact kernels of P_p and T_{ζ,p} | Off-diagonal kernel, conversion u = √π z with w | **Very strong** (exact formulas) |
| ✅ | Rescaled kernels, non-radial potentials (J_1 ≠ 0), n = 1, 2: package = direct computation in the user's coordinates | Odd terms, conversion of the coordinates | Medium |
| ☐ | Away from the poles: non-homogeneous toric metric, diagonal entries through numerical integrals (Barron's method) | b_{j,f} without a closed formula | Very strong |

## General formulas in any dimension (`tests_dimension_n.py`, experimental)

Module `kernelcalculus/dimension_n.py` (graphs of H. Xu, conversion to curvature invariants) and
`kernelcalculus/evaluation.py` (value of a displayed formula on a manifold); wiki page « General formulas ».

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | A. Numbers of graphs (strongly connected of weight 4: 51; pointed: 1, 1, 2, 9, 61; Q_Γ ≠ 0: 1, 1, 1, 5, 36; G_BT: 1, 1, 2, 6, 24, 112) | Enumeration of the graphs | Strong (tables of Xu) |
| ✅ | B. b_1, b_2, b_{1,f}, b_{2,f}, C_1, C_2 written word for word as in Ma–Marinescu (0.8), (0.13), (0.14), (0.20), (0.21); Lu's b_2, b_{1,f}, C_2 with style "Lu" | Coefficients and display | Strong (published formulas) |
| ✅ | C. b_3 against Engliš's formula (basis of 15 invariants, Xu, Appendix A), compared in graphs | Covariant derivatives of R, Ricci identities | **Strong** (independent published computation) |
| ✅ | D. Q_2 f = ½Δ²f − ½ Ric_{ij̄} f_{;jī} (Lu's normalization) | Berezin transform, derivatives of f | Strong (Xu, Example 4.1) |
| ✅ | E. Graph sums b_k, b_{k,f}, C_k against the Ma–Marinescu algorithm of the package: n = 1 symbolic (b_1…b_4, b_{1,f}…b_{3,f}, C_1…C_3), n = 2 random (b_1…b_3, b_{1,f}, b_{2,f}, C_1, C_2) | Formulas of Xu, normalization | **Strong** (different algorithm) |
| ✅ | F. R_{ij̄kl̄;m…n̄…}, f_{;m…n̄…} (order 4) at the centre against a direct computation, n = 2 | Engine of covariant derivatives | Strong |
| ✅ | G. ℂPⁿ for every n: b_1…b_5 = e_k(1, …, n) | The whole chain, symbolic n | **Strong** (exact formula) |
| ✅ | H. The displayed formulas (LaTeX) read back term by term and evaluated from the curvature of g^{TX} in arbitrary coordinates (n = 2), against the package: b_k, b_{k,f}, C_k for k ≤ 2 (k ≤ 3 with --complet) | Display, conventions of Ma–Marinescu | **Strong** (direct computation, definitions of Ma–Marinescu) |
| ✅ | I. Computing times (b_4, b_{3,f}, C_4; with --complet b_5, b_{4,f}, b_{5,f}, C_5, b_6) | Performance | — |

## SageMath interface (`tests_sage.py`, to be run with `sage -python`)

| | Test | What it checks | Independence |
|---|---|---|---|
| ✅ | en_sage(depuis_sage(e)) = e (π^{±k}, i, parameter); jet of exp(z) against Sage's taylor | Conversions Sage ↔ package | Medium / Strong |
| ✅ | ℂPⁿ (n = 1, k ≤ 4; n = 2, k ≤ 3): b_k = e_k(1, …, n) computed by Sage, Sage Integer inputs | The whole chain from a Sage expression | **Strong** (exact formula) |
| ✅ | φ = s + c s²: same b_1, b_2 as with the flint interface; b_1 = −2c | Symbolic parameters | Medium |
| ✅ | Barron: b_{j,ζ} against the series of (p+1)/(p+2) computed by Sage; torus, C_j(g,h) and degree-1 jet | Symbols given by a formula, the number i | Strong |
| ✅ | E = L² ⊕ C: b_1 = diag(3, 1); errors (order too large, quadratic part) | Bundle E, messages | Strong |
| ✅ | Rescaled kernels in Sage: same J_r as the package; Q_2(ζ) = 1 + π z₁ w̄₁; ℂP²: J_2(0,0) = 3 = b_1; display | Interface, display | Medium |
| ✅ | φ with a pluriharmonic part π(z³ + z̄³): J_r (r ≤ 3) in the frame of φ against the exact kernel | Phase factor of the frame of φ | **Strong** (exact kernel) |
| ✅ | J. Data checks: wrong quadratic part, ψ alone, decimals, conjugate, unknown coordinate, non-smooth symbol, two manifolds, negative orders, three operators → clear error; z² + z̄² accepted; matrix commutator D_0 = [f, g] | Robustness of the interface | Medium |

## Performance

| | Test | Goal |
|---|---|---|
| ☐ | Computation time of J_r for r = 2 … 8 (translation, n = 1, 2, 3) | Find out where the time is spent |
| ☐ | Number of words of F_r as a function of r | Estimate the combinatorial growth |
| ✅ | Pooling (invariant-subspace method): non-radial b_3 73 s → 4 s | Done |
| ✅ | Global cache of normal forms in `composer`; grouped composition | non-radial b_4 60 s → 11 s |
| ✅ | Internal computation without π (coordinates u = √π z, model a = 2) | non-radial b_4 11 s → 1.5 s |
| ☐ | Parallelise the independent compositions; evaluate only what contributes at (0,0) | to be measured |
