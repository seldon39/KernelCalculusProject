# Layers 0 and 1: `noyau.py` (kernel)

This page goes through the file `kernelcalculus/noyau.py` function by function. The functions are
given under their English names, importable from the top level of the package
(`from kernelcalculus import normal_form, compose, Model`); the file itself uses the French names,
given in parentheses the first time.
See [Mathematics](Mathematics.md) for the rules (R0)–(R3) (Lemma 3.2), the normal form
(Proposition 4.2) and the composition (Proposition 5.1). Useful Python notions: dictionaries,
tuples and slices ([Python basics](Python-basics.md) §4, §5, §13), classes (§7), python-flint (§11).

Reminder: indices in the code start at 0. `M.z[i]` is $`z_{i+1}`$ and, in a multi-index
`α = (α[0], …, α[n-1])`, the slot `α[i]` is the exponent of $`b_{i+1}`$.

## The class `Model`

The class `Model` (French name `Modele`):

```python
from kernelcalculus import Model
M = Model(n=2, a=[1, (5, 3)], with_pi=False, parameters=["c"])   # a_1 = 1, a_2 = 5/3, parameter c
```

| Argument | Meaning |
|---|---|
| `n` | complex dimension |
| `a` | the $`a_j`$: an integer, or a pair `(p, q)` for $`p/q`$ |
| `with_pi` | if `True`, $`a_j`$ equals (given value) × π. Kähler case: `a=[2], with_pi=True` gives $`a_1 = 2\pi`$ |
| `parameters` | names of the parameters (symbolic coefficients: curvature components, test parameters…) |
| `inverses` | pairs `("x", "y")` of parameters inverse to each other ($`xy=1`$, simplified by `normalize`) |
| `conjugates` | pairs `("x", "y")` of complex conjugate parameters ($`y=\bar x`$); the other parameters are real |
| `with_i` | if `True`, adds the parameter `I` (the number $`i`$, with $`I^2=-1`$) |

(French keyword names: `avec_pi`, `parametres`, `inverses`, `conjugues`, `avec_i`.)

The object contains:
- `M.ctx`: the flint context (list of the variables);
- `M.z[i]`, `M.zb[i]`, `M.w[i]`, `M.wb[i]`, `M.pi`, `M.ipi`: the variables;
- `M.par["c"]`: the parameter `c`;
- `M.c[i]`: the rational number $`c_{i+1}`$ such that $`a_{i+1}=c_{i+1}`$ (or $`c_{i+1}\pi`$ if `with_pi=True`);
- `M.a[i]`, `M.inv_a[i]`: $`a_{i+1}`$ and $`1/a_{i+1}`$ as exact polynomials (in `pi`, `ipi` if `with_pi=True`);
- `M.zero`, `M.one` (French name `M.un`): the constant polynomials 0 and 1;
- `M.normalize(p)` (French name `M.normaliser`): simplifies $`\pi\cdot\pi^{-1} = 1`$ (if `with_pi=True`), $`xy=1`$ for the
  `inverses` pairs, and $`I^2=-1`$; with none of these, returns `p` unchanged;
- `M.conjugate_coefficients(p)` (French name `M.conj_coefficients`): conjugates the **coefficients** of `p` (swaps the conjugate parameters,
  $`I\mapsto-I`$) without touching the variables $`z,\bar z,w,\bar w`$;
- `M.P00()`: the value $`P(0,0) = \prod_i a_i/(2\pi)`$ (equal to 1 in the Kähler case $`a_i=2\pi`$).

## Representation of a kernel

A kernel $`\sum_\alpha b^\alpha(G_\alpha P)`$ is a dictionary `{α: G_α}`.

```python
from kernelcalculus import kernel_P
kernel_P(M)          # the kernel P itself: {(0,): 1}   (n = 1)
```

(`kernel_P`, French name `noyau_P`.) The empty dictionary `{}` is the zero kernel. Two utility functions:
`add_kernels(M, K1, K2, …)` (French name `additionner`; sum of kernels) and `scale_kernel(M, K, c)`
(French name `multiplier_coef`; product by a
coefficient `c`: a number, or a polynomial in `pi`, `ipi`, parameters).

## Layer 0: the elementary actions

Each one takes a kernel `K` (a dictionary `{α: G_α}`) and an index `i` (from 0 to $`n-1`$, for
variable number $`i+1`$), and returns a **new** kernel (the old one is not modified).

| Function | Formula | Justification |
|---|---|---|
| `apply_b(M, K, i)` (`appliquer_b`) | $`b_i\, b^\alpha(GP) = b^{\alpha+e_i}(GP)`$ | definition |
| `apply_bplus(M, K, i)` (`appliquer_bplus`) | $`b_i^+\, b^\alpha(GP) = 2a_i\alpha_i\, b^{\alpha-e_i}(GP)`$ | (R0): $`b^+b^m = b^m b^+ + 2am\,b^{m-1}`$, then (R1) |
| `multiply_z(M, K, i)` (`multiplier_z`) | $`z_i\, b^\alpha(GP) = b^\alpha(z_iGP) + 2\alpha_i\, b^{\alpha-e_i}(GP)`$ | (R3): $`z b^m = b^m z + 2m\, b^{m-1}`$ |
| `multiply_zb(M, K, i)` (`multiplier_zb`) | $`\bar z_i\, b^\alpha(GP) = \frac1{a_i} b^{\alpha+e_i}(GP) + b^\alpha\big((\frac{2}{a_i}\partial_{z_i}G + \bar w_i G)P\big)`$ | $`\bar z`$ commutes with $`b`$; (R2); $`G b = bG + 2\partial_z G`$ |

The utility function `_ajouter(M, K, α, G)` (add) adds `G` to the slot `α` **by modifying `K` in place**,
simplifies $`\pi\pi^{-1}`$, and removes the slot if it becomes zero (only the $`G_\alpha\neq0`$ are stored).
`multiply_monomial(M, K, e)` (French name `multiplier_monome`) multiplies by $`z^a\bar z^b`$ (`e = (a_1, …, a_n, b_1, …, b_n)`) by
applying `multiply_z` $`a_i`$ times and `multiply_zb` $`b_i`$ times.

### Worked example: $`\bar z^2 P`$ in dimension 1

We start from `{(0,): 1}` (this is $`P`$) and apply `multiply_zb` twice:

1. `{(0,): 1}` → `{(1,): 1/a, (0,): w̄}`   i.e. $`\bar z P = \frac1a bP + \bar wP`$ (R2).
2. Term `(1,): 1/a` → `(2,): 1/a²` and `(1,): w̄/a` (the derivative of the constant $`1/a`$ is zero).
   Term `(0,): w̄` → `(1,): w̄/a` and `(0,): w̄²`.

Result: `{(2,): 1/a², (1,): 2w̄/a, (0,): w̄²}`, that is
$`\bar z^2 P = \frac1{a^2}b^2P + \frac{2\bar w}{a} bP + \bar w^2 P`$.

## `normal_form(M, h)`

`normal_form` (French name `forme_normale`) puts $`h\cdot P`$ in normal form for an arbitrary polynomial $`h`$:
1. the monomials of $`h`$ are grouped according to their power of $`\bar z`$: $`h = \sum_q \bar z^q h_q`$;
2. each $`h_q P`$ is already in normal form (the kernel `{(0,…,0): h_q}`);
3. `multiply_zb` is applied $`q`$ times.

## `expand(M, K)`

`expand` (French name `developper`) is the inverse operation: it returns the polynomial $`J`$ such that $`\sum_\alpha b^\alpha(G_\alpha P) = J\,P`$,
thanks to $`b_i(JP) = \big(-2\partial_{z_i}J + a_i(\bar z_i - \bar w_i)J\big)P`$
(a consequence of $`b_iP = a_i(\bar z_i - \bar w_i)P`$, cf. (4.1.108)).

## Layer 1

| Function | Role |
|---|---|
| `projection_PN(M, K)` | $`P\circ K`$: keeps the slot $`\alpha = 0`$ |
| `inverse_L_perp(M, K)` | $`\mathcal L^{-1}P^\perp K`$: divides the slot $`\alpha`$ by $`2\langle\alpha,a\rangle`$, removes $`\alpha=0`$ |
| `adjoint_poly(M, J)` | adjoint kernel: $`J^*(Z,Z') = \overline{J(Z',Z)}`$; the monomial $`z^a\bar z^b w^c\bar w^d`$ becomes $`z^d\bar z^c w^b \bar w^a`$, and the coefficients are conjugated by `M.conjugate_coefficients` (identity if all the parameters are real) |
| `compose(M, F, G)` (`composer`) | $`\mathcal K[F,G]`$ such that $`(FP)\circ(GP) = \mathcal K[F,G]P`$ |
| `value_at_zero(M, J)` (`valeur_en_zero`) | $`J(0,0)`$: keeps the monomials without $`z,\bar z,w,\bar w`$ |

### How `compose` works

Write $`F = \sum f_1(Z)f_2(Z')`$ and $`G = \sum g_1(Z)g_2(Z')`$ monomial by monomial. Then
```math
(FP)\circ(GP) = \sum f_1\,\big[P\circ(f_2g_1)\circ P\big]\,g_2 .
```
The middle bracket only depends on the monomial $`f_2g_1=z^\alpha\bar z^\beta`$: this is the function `_centre` (centre).
It uses the **Wick formula** (Lemma 3.1 of the page [Toeplitz](Toeplitz.md)):
```math
P\circ(z^\alpha\bar z^\beta P)=\prod_i\sum_{k=0}^{\min(\alpha_i,\beta_i)}\binom{\alpha_i}k\binom{\beta_i}k\,k!\,\Big(\frac2{a_i}\Big)^kz_i^{\alpha_i-k}\bar w_i^{\beta_i-k}\cdot P,
```
written directly (function `_centre_wick`); the former method — putting $`(f_2g_1)P`$ in normal
form and keeping $`\alpha=0`$ (function `_centre_forme_normale`) — is used as a check in
`tests_couche1.py`. Its results are
kept in a **cache attached to the model** (`M._cache_centre`), shared by all the
calls: a given monomial is processed only once in the whole computation.

**Grouping (optimisation).** Rather than going through all pairs of
monomials (a slow Python loop), we group:
- the terms of $`F`$ according to their part in $`Z'`$: $`F = \sum_{e_2} F_{e_2}(Z)\,\bar w^{\dots}w^{\dots}`$;
- the terms of $`G`$ according to their part in $`Z`$: $`G = \sum_{e_1} z^{\dots}\bar z^{\dots}\,G_{e_1}(Z')`$;

then $`\mathcal K[F,G] = \sum_{e_2,e_1} F_{e_2}\cdot \mathrm{centre}(e_2+e_1)\cdot G_{e_1}`$: a single
flint multiplication (run in C) per pair of **groups**.

### Examples

- $`\mathcal K[1, \bar z] = \bar w`$: this is the kernel of $`P\circ(\bar z P)`$. Now
  $`\bar z P = \frac1a bP + \bar wP`$; the projection removes the term in $`b`$; what remains is $`\bar w P`$.
- $`\mathcal K[\bar z, 1] = \bar z`$: here $`\bar z`$ acts on the **left** variable,
  $`(\bar zP)\circ P = \bar z\,(P\circ P) = \bar zP`$. Be careful not to confuse the two.
- $`\mathcal K[z,\bar z] = z\bar w`$, $`\mathcal K[\bar z, z] = z\bar z`$ (because $`zP`$ is already in the image of $`P`$).

These values are compared with a direct numerical integration in `tests_couche1.py`. To
obtain them yourself (with $`a=2`$, hence $`\frac2a=1`$), see [Worked examples](Examples.md), Examples 1 and 2.
