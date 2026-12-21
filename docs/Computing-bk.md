# Computing $`b_k`$ for any $`k`$: `geometrie.py` (geometry)

This is the main goal of the program: **a function that takes $`k`$ as argument and
returns $`b_k(x_0)`$**, the coefficient of $`p^{n-k}`$ in the expansion of the Bergman kernel $`P_p(x_0,x_0)`$, for a
metric given by its Kähler potential near $`x_0`$. This page explains how to use it in plain Python, what it
computes and what has been checked. (In SageMath, the same computation is `Kahler(phi).bergman(k)`:
[Using the program in SageMath](Using-SageMath.md).)

How to read this page: §1 (usage), §3 (checks), §5 (computing times) and §6 (limitations) are for **users**;
§2 (the rescaled operator in the code) and §4 (the internal computation without $`\pi`$) describe **internals**, and
can be skipped.

## 1. Usage

**What the user provides.** Holomorphic coordinates centred at the point under study,
in which the Kähler potential reads
```math
\varphi(z) = \pi|z|^2 + \psi(z,\bar z),\qquad \psi = O(|z|^3)\ \text{real}.
```
- $`\psi`$ is given as a polynomial in the variables `M.z[i]`, `M.zb[i]` of a model `M` created by `kahler_model`
  (see the example below; the Taylor expansion
  of $`\psi`$ is enough: for $`b_k`$, only the terms of degree $`\le 2k+2`$ matter).
- The coefficients can be numbers (`flint.fmpq(1, 3)`), powers of π
  (`M.pi`) or **parameters** (symbolic coefficients) declared in `kahler_model(n, parameters=["c", "d"])`,
  then used as `M.par["c"]`.
- Purely holomorphic or antiholomorphic terms (without $`\bar z`$ or without $`z`$, including
  constants) are ignored automatically (they do not change the metric).
- To start from $`\psi=0`$, write `M.zero`. Numbers must be exact: `flint.fmpq(3, 7)`
  for $`3/7`$ (a floating-point number such as `0.5` is rejected).

**Example: ℂP².**

```python
import flint
from kernelcalculus import kahler_model, kahler_bergman_coefficient

# ℂP² with the Fubini–Study metric, at the point z = 0
M = kahler_model(n=2)
S = M.z[0]*M.zb[0] + M.z[1]*M.zb[1]                      # |z|²
psi = sum((M.pi*S)**m * flint.fmpq((-1)**(m+1), m) for m in range(2, 4))   # log(1+π|z|²) - π|z|²
print(kahler_bergman_coefficient(M, psi, 2))            # 2
```

Here `kahler_model` and `kahler_bergman_coefficient` are the two functions of `geometrie.py` used on this page.
Line by line: `kahler_model(n=2)` creates the model (dimension 2, $`a_1=a_2=2\pi`$), which contains the
variables `M.z[0]` $`=z_1`$, `M.zb[0]` $`=\bar z_1`$, … (indices starting at 0) and `M.pi` $`=\pi`$;
`flint.fmpq((-1)**(m+1), m)` is the exact fraction $`(-1)^{m+1}/m`$; `sum(... for m in range(2, 4))`
adds up the terms for $`m=2,3`$, that is $`\psi=-\frac12(\pi|z|^2)^2+\frac13(\pi|z|^2)^3`$: the expansion of
$`\log(1+\pi|z|^2)-\pi|z|^2`$ up to degree 6, which is enough for $`b_2`$. The result `2` is $`b_2`$ for ℂP²
(Example 5 of the page [Examples](Examples.md)).

**Reducing to the required form.** At an arbitrary point $`x`$, the Taylor expansion of the potential
in a holomorphic coordinate $`z`$ centred at $`x`$ has a quadratic part $`\sum_{i,j}Q_{ij}z_i\bar z_j`$ (in
addition to pluriharmonic terms, which are ignored). Set $`z=Aw`$ with $`A=\sqrt\pi\,(L^{-1})^T`$, where $`Q=LL^*`$ is the
Cholesky decomposition ($`L`$ lower triangular): then $`A^TQ\bar A=\pi I`$ and the quadratic part
becomes $`\pi|w|^2`$. Since $`P_p(x,x)`$ is a function (the volume $`\omega^n/n!`$ is intrinsic), $`b_k(x)`$ does not
depend on this choice. Example in dimension 1: if $`\varphi=2|z|^2+\dots`$, set $`z=\sqrt{\pi/2}\,w`$.
The program rejects a $`\psi`$ that still contains a term in $`|z|^2`$.

**Getting a numerical value.** The result is a polynomial in `pi` and `ipi`; the function `to_sympy`
(file `affichage.py`, requires SymPy) converts it into an ordinary mathematical expression, which `float`
evaluates (to be run after the previous block; here the printed result is `2 2.0`):

```python
from kernelcalculus import to_sympy
b2 = kahler_bergman_coefficient(M, psi, 2)
print(to_sympy(M, b2), float(to_sympy(M, b2)))
```

**What the function returns.** $`b_k(x_0)`$ as a polynomial in `pi`, `ipi` (= $`1/\pi`$) and
the symbols. Example for a symbolic radial potential
$`\varphi = f(\pi|z|^2)`$, $`f(s) = s + f_2 s^2 + f_3 s^3 + \dots`$:
```math
b_1 = -2f_2,\qquad b_2 = 16f_2^2 - 12f_3,\qquad b_3 = -176f_2^3 + 240f_2f_3 - 72f_4 .
```

**Conventions.** $`\omega = \frac{i}{2\pi}\partial\bar\partial\varphi`$, $`g^{TX} = \omega(\cdot, J\cdot)`$,
$`E`$ trivial, Bergman kernel with respect to the volume $`\omega^n/n!`$, expansion
$`P_p(x,x) = \sum_k b_k(x)\,p^{n-k}`$.

**See also.**
- The class `KahlerExpansion` (same data, plus an optional bundle $`E`$) computes
  $`b_k`$ (`.bergman(k)`) and the Toeplitz coefficients: see [Toeplitz](Toeplitz.md) and [Bundle E](Bundle-E.md).
- This page computes $`b_k`$ for a given potential (numbers or parameters). For the formulas valid for every metric,
  see [Universal formulas](Universal-formulas.md) (function `formal_bergman_coefficient`).
- Complex coefficients: see §6.

## 2. Internals: the rescaled operator in the code

The mathematics is in [Mathematics](Mathematics.md), §7: in the Kähler case with $`E`$ trivial, one can work directly in
the **holomorphic** coordinates of the potential, instead of the geodesic coordinates of the book, and the rescaled
operator has a closed form (Proposition 7.1, formula (M.11)):
```math
\boxed{\mathcal L_t = \sum_{i,j} C_{ij}\,(b_i + u_i)(b_j^+ + v_j)}
```
with $`b_i = -2\partial_i + \pi\bar z_i`$, $`b_i^+ = 2\partial_{\bar i} + \pi z_i`$ (here $`a_i = 2\pi`$) and
- $`H_{ij} = \delta_{ij} + \frac1\pi\,\partial_i\partial_{\bar j}\psi_t`$, where $`\psi_t(Z) = t^{-2}\psi(tZ)`$, $`t=1/\sqrt p`$;
- $`C = (H^T)^{-1}`$, $`\ell = \log\det H`$;
- $`u_i = \partial_{z_i}(\psi_t + \ell)`$, $`v_j = \partial_{\bar z_j}(\psi_t - \ell)`$.

At $`t = 0`$: $`H = I`$, $`u = v = 0`$, and $`\mathcal L_0 = \sum_i b_ib_i^+`$ is the model. The conjugation by $`\kappa^{1/2}`$
($`\kappa = \det H`$ is the density of the volume) makes the operator self-adjoint for the Lebesgue measure, as in
§4.1.3 of the book. This formula has been checked **symbolically** (SymPy, $`n = 1`$, non-radial potential with terms
of degrees 3, 4, 5, on three test functions), starting from the definition of $`2\square_p`$.

The program then proceeds in two steps.

**Step 1 — the $`\mathcal O_r`$.** Everything is now a series in $`t`$:
- $`\psi_t = \sum_{d\ge3} t^{d-2}\psi_d`$ ($`\psi_d`$ = homogeneous part of degree $`d`$);
- $`C = \sum_m (-\Theta^T)^m`$ where $`\Theta = H - I = O(t)`$ (geometric series);
- $`\ell = \log\det(I+\Theta) = \sum_{m\ge1}\frac{(-1)^{m+1}}{m}\mathop{\mathrm{tr}}(\Theta^m)`$.

These series are computed truncated at order $`t^{2k}`$ (the variable $`t`$ is one more flint
variable; `truncate` (French name `tronquer`) removes the powers that are too large), the product is expanded
and each term is sorted according to its power of $`t`$: this gives $`\mathcal O_1,\dots,\mathcal O_{2k}`$
as `Operator` objects (French name `Operateur`), with an additional letter `('m', e)` = "multiply by
the monomial $`z^a\bar z^b`$".

**Step 2 — the recursion** of [layer 2](Layer-2.md) gives $`F_{2k} = J_{2k}P`$ and
$`b_k = J_{2k}(0,0)\,P(0,0)`$, with $`P(0,0) = \prod a_j/2\pi = 1`$.

**In the code.** `kahler_bergman_coefficient(M, psi, k)` performs in turn:

| Step | Function (file `geometrie.py`, unless stated otherwise) |
|---|---|
| checks: $`\psi`$ real, with no term of degree $`\le2`$ other than pluriharmonic; $`k`$ integer $`\ge0`$ | `verifier_potentiel`, `verifier_ordre` (internal: check the potential, check the order) |
| switch to the model without $`\pi`$ (§4 below) | `_vers_interne` (to internal) |
| $`\psi_t`$ (monomial of degree $`d`$ multiplied by $`t^{d-2}`$, truncated) | `preparer_potentiel` (prepare the potential) |
| $`C=(H^T)^{-1}`$, $`u_i`$, $`v_j`$ (step 1) | `kahler_series` (French name `series_kahler`) |
| expansion of the product, sorting by power of $`t`$: `{r: O_r}` for $`1\le r\le2k`$ | `kahler_operators` (French name `operateurs_kahler`) |
| $`J_0,\dots,J_{2k}`$ (Proposition 6.1) | `compute_all_J` (French name `calculer_tous_J`, file `recurrence.py`) |
| $`J_{2k}(0,0)`$, then back to the variables `pi`, `ipi` | `value_at_zero` (French name `valeur_en_zero`, file `noyau.py`), `_depuis_interne` (from internal) |

For $`k=0`$, the function directly returns $`b_0=1`$.

**Why are we allowed to change coordinates and gauge?** See the sketch of proof of Proposition 7.2 in
[Mathematics](Mathematics.md): a change of unitary frame and of holomorphic chart does not modify $`P_p(x_0, x_0)`$, and the
structure of the $`\mathcal O_r`$ is the same as in the book. ⚠️ This argument is only sketched; it is **confirmed by
the tests** (§3).

## 3. What has been checked

The values of $`b_k`$ for a given metric are compared with independent computations: ℂPⁿ ($`P_p=(p+1)\cdots(p+n)`$
exactly; $`n\le4`$), radial potentials with symbolic coefficients (Watson's lemma), Z. Lu's formula for $`b_1`$, $`b_2`$
(non-radial potentials, $`n=1,2`$), the product $`\mathbb C\times\mathbb C`$, parity, and direct numerical extractions of
$`P_p(x,x)`$ for toric metrics on ℂP¹ and ℂP². The complete table, with the results, is
[Tests and checks](Tests.md), §3 (files `tests_bk.py`, `tests_lu.py`, `tests_cp1_torique.py`, `tests_cp2_torique.py`).

## 4. Internals: computation without π

(The mathematical justification is Remark 7.3 of [Mathematics](Mathematics.md); this section describes its implementation.)

In the Kähler model, $`a_j = 2\pi`$ is not rational; keeping $`\pi`$ and $`1/\pi`$ as
variables required simplifying $`\pi\cdot\pi^{-1} = 1`$ hundreds of thousands of times.
`kahler_bergman_coefficient` therefore performs the computation in the coordinates $`u = \sqrt\pi\,z`$:

- $`\pi|z|^2 = |u|^2`$: this is the model $`a = 2`$, which is **rational**;
- a monomial of $`\psi`$ of degree $`d`$ has its coefficient multiplied by $`s^d`$, where
  $`s = \pi^{-1/2}`$ is an ordinary variable (the powers of π already present in the
  coefficients are written $`\pi = s^{-2}`$; if an exponent becomes negative, we use
  $`r = s^{-1}`$ and the simplification $`s\,r = 1`$, a rare case). Thus the monomial
  $`c\,\pi^{m}z^\alpha\bar z^\beta`$ ($`m\in\mathbb Z`$, $`d=|\alpha|+|\beta|`$) becomes $`c\,s^{\,d-2m}u^\alpha\bar u^\beta`$; for
  example, for ℂP¹, $`-\frac12(\pi|z|^2)^2=-\frac12\pi^2z^2\bar z^2`$ becomes $`-\frac12u^2\bar u^2`$ ($`s^0`$);
- the formula for $`\mathcal L_t`$ is the same, with $`H = I + \frac2a\partial\bar\partial\psi_t`$ ($`\frac2a = 1`$);
- the ratio $`J_{2k}(0,0) = F_{2k}(0,0)/P(0,0)`$ does not depend on the coordinates, hence $`b_k = J_{2k}(0,0)`$;
- at the end, $`s^2 \to 1/\pi`$ (the powers of $`s`$ are even, by the symmetry $`u\mapsto -u`$):
  if $`e`$ is the net exponent of $`s`$ in a monomial (exponent of `s` minus exponent of `r`), it is even
  and $`s^e`$ becomes $`\pi^{-e/2}`$, written `ipi^(e/2)` if $`e>0`$ and `pi^(-e/2)` if $`e<0`$ (function
  `_depuis_interne`).

In the internal model, the parameters are, in this order, `t`, `s`, `r`, then those of the
user; the variables `pi` and `ipi` still exist but are not used (see
[Architecture](Architecture.md), "Variables of the polynomials").

✅ Test E of `tests_bk.py`: results identical to the direct computation with π, including with
high powers of π in the coefficients.

## 5. Computing times

This is the reference table of computing times for $`b_k`$ (other pages link here). The last column is the current
program; the other two are earlier versions, kept for comparison.

| Case | Words | Shared ("mutualisée") | **+ grouped `compose` + without π** |
|---|---|---|---|
| Non-radial ($`n=1`$), $`b_3`$ | 73 s | 4 s | **0.35 s** |
| Non-radial ($`n=1`$), $`b_4`$ | (hours) | 60 s | **1.5 s** |
| Non-radial ($`n=1`$), $`b_5`$ / $`b_6`$ | – | – | **5 s / 17 s** |
| Non-radial ($`n=2`$), $`b_2`$ / $`b_3`$ | – | – | **2.6 s / 50 s** |
| Symbolic radial, $`b_6`$ / $`b_8`$ | – | 2.2 s / – | **0.15 s / 0.7 s** |
| ℂP², $`b_4`$ | – | 3 s | **0.26 s** |
| ℂP³, $`b_3`$; ℂP⁴, $`b_2`$ | – | – | **0.4 s; 0.1 s** |

("non-radial": all real monomials of degree ≤ $`2k+2`$ present, rational coefficients.)

In SageMath (`kernelcalculus.sagemath`, which also handles the number $`i`$ and constants): `CP(3).bergman(4)`
takes about 1 s, `CP(2).bergman(5)` about 0.5 s.

## 6. Limitations

- Kähler case. The function `kahler_bergman_coefficient` handles $`E`$ trivial; for a bundle $`E`$,
  use `KahlerExpansion(M, psi, HE=...)` (page [Bundle E](Bundle-E.md)).
- **Real** potential; its coefficients may be complex, for example $`i(z^2\bar z - z\bar z^2)`$. Either declare
  conjugate parameters, `kahler_model(1, parameters=["c", "cb"], conjugates=[("c", "cb")])`, and write
  `c*z**2*zb + cb*z*zb**2`; or use the number $`i`$ with `kahler_model(1, with_i=True)` and `M.par["I"]` (slower).
- The quadratic part must already be $`\pi\lvert z\rvert^2`$ (see "Reducing to the required form", §1).
