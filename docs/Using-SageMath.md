# Using the program in SageMath

[SageMath](https://www.sagemath.org) contains its own Python. You install `kernelcalculus` in it
once, then write the potential and the Toeplitz symbols as **Sage expressions** (`pi`, `I`,
`exp`, `log`…); the results are Sage expressions too, which can be simplified,
substituted, solved, plotted…

Vocabulary: [Glossary](Glossary.md). Mathematical conventions: [Mathematics](Mathematics.md),
[Toeplitz](Toeplitz.md).

The commands are shown with their English names; the French names still work (list at the end of §3.8).

## 1. Installation

In a terminal, from the repository folder (the one that contains `pyproject.toml`):

```bash
sage -pip install -e .
```

`sage -pip` is the `pip` of Sage's Python: it installs `kernelcalculus` and `python-flint` **in
Sage** (Sage already contains SymPy, used for the conversions). As with `pip install -e`, a
change in the folder `kernelcalculus/` is taken into account without reinstalling. Check:

```bash
sage -python tests/tests_sage.py
```

The last line must be `All checks passed.`

## 2. General principles

### 2.1 What is computed

The setting is that of [Mathematics](Mathematics.md): a compact Kähler manifold $`X`$ of complex dimension $`n`$, a
positive line bundle $`L`$ with metric $`h^L`$, and possibly an auxiliary holomorphic bundle $`E`$ with metric $`h^E`$.
For each power $`p`$ one looks at the holomorphic sections of $`L^p`$ (or $`L^p\otimes E`$) and at three kinds of objects:

- the **Bergman kernel** $`P_p(x,y)`$, kernel of the orthogonal projection onto the holomorphic sections;
- the **Toeplitz operators** $`T_{f,p}=P_p\,f\,P_p`$, for a function (a *symbol*) $`f`$ on $`X`$;
- their **products** $`T_{f,p}T_{g,p}`$ and **commutators** $`[T_{f,p},T_{g,p}]`$.

The program computes their **asymptotic expansions** as $`p\to\infty`$, at a point $`x_0`$:

```math
P_p(x_0,x_0)=\sum_k b_k\,p^{n-k},\qquad T_{f,p}(x_0,x_0)=\sum_k b_{k,f}\,p^{n-k},\qquad T_{f,p}T_{g,p}=\sum_j p^{-j}\,T_{C_j(f,g),p},
```

and the expansions of the kernels near $`x_0`$ at scale $`1/\sqrt p`$ (coefficients $`J_r`$, $`Q_r(f)`$). All the coefficients
are **local**: they depend only on the Taylor expansions at $`x_0`$ of the metric and of the symbols. This is why the
manifold is given only near $`x_0`$, by a potential, and why a symbol only needs to be smooth at $`x_0`$.

### 2.2 The data: a potential near $`x_0`$

One chooses holomorphic coordinates $`z=(z_1,\dots,z_n)`$ centred at $`x_0`$, and a holomorphic frame of $`L`$ in which
$`|e_L|^2_{h^L}=e^{-\varphi}`$. The function $`\varphi`$ is the **Kähler potential**; the program requires
$`\varphi=\pi|z|^2+O(|z|^3)`$ (coordinates adapted at $`x_0`$; see [Computing b_k](Computing-bk.md) to reach this form).
The bundle $`E`$, if any, is given by its Gram matrix $`h^E`$ in a holomorphic frame.

In the program, $`\bar z_j`$ is written `zb_j` and treated as a variable independent of $`z_j`$: an expression such as
`z1*zb1` stands for $`|z_1|^2`$. All results are computed **exactly**: rational numbers, symbolic $`\pi`$, the number $`i`$
(`I`), parameters, and constants such as $`e`$ or $`\sqrt 2`$.

### 2.3 Three kinds of objects in the interface

A session always follows the same pattern:

1. **the manifold** `X`: created once from $`\varphi`$ (and $`h^E`$), by `Kahler(phi)` or a ready-made manifold such as `CP(n)`;
2. **the operators** `T(f)`, created from `X` (`T = X.T`), which can be added, multiplied and commuted like the
   operators they represent;
3. **the results**: each expansion is a *formula* object `F`. It is displayed as a formula, and keeps its
   coefficients (`F[k]`, `F.coefficients`) as Sage expressions, which can be simplified, substituted, solved…

### 2.4 Orders and display

Three integers fix how far the expansions go: `K` (number of terms in $`p^{-1}`$), `degree` (degree of the Taylor
jets at $`x_0`$ of the $`C_j`$, $`D_j`$, which are functions) and `R` (order in $`p^{-1/2}`$ of the rescaled kernels).
They have default values, and nothing needs to be planned in advance: the Taylor expansions of $`\varphi`$ and of the
symbols are extended automatically when a larger order is requested.

With `%display latex` at the top of the notebook (alone in its cell), the results are displayed as formulas; with
`%display plain`, as text, for example `T_{z1*zb1,p}(x0,x0) = 1/pi + 1/pi·p^-1 + O(p^-3)`. For a single result:
`show(F)`; for its LaTeX code: `latex(F)`. The variables `zb1`, `zb2`… are displayed as $`\bar z_1`$, $`\bar z_2`$…

## 3. The commands

Everything below comes from `from kernelcalculus.sagemath import *`. In the signatures, the values after `=` are the
defaults. Each command also has a French name, which remains valid (list at the end of §3.8).

### 3.1 Starting a session

A notebook starts with two cells: the display mode, then the import and the coordinates.

```python
%display latex
```

```python
from kernelcalculus.sagemath import *
z, zb = coordinates()                      # dimension 1: z₁, z̄₁
```

| Command | Effect |
|---|---|
| `%display latex` | display all results as formulas (`%display plain`: as text) |
| `from kernelcalculus.sagemath import *` | load the interface (all the commands below) |
| `z, zb = coordinates()` | the coordinates $`z_1`$, $`\bar z_1`$ (dimension 1) |
| `(z1, z2), (zb1, zb2) = coordinates(2)` | in dimension $`n`$: two tuples $`(z_1,\dots,z_n)`$ and $`(\bar z_1,\dots,\bar z_n)`$ |

### 3.2 The manifold

The manifold is given by its potential $`\varphi`$ near $`x_0`$ (§2.2). Either one writes $`\varphi`$ oneself with
`Kahler`, or one takes a ready-made manifold.

```python
X = Kahler(log(1 + pi*z*zb))               # ℂP¹ with the Fubini–Study metric
X = CP(1)                                  # the same manifold, ready-made
```

| Command | Meaning |
|---|---|
| `X = Kahler(phi, HE=None, parameters=(), name=None, line_bundle=None)` | the manifold given near $`x_0=0`$ by its potential $`\varphi`$ (Sage expression in `z1, zb1, …`) |
| `X = CP(n)` | $`\mathbb{CP}^n`$, Fubini–Study, $`\varphi=\log(1+\pi\lvert z\rvert^2)`$, $`L=\mathcal O(1)`$ |
| `X = Flat(n)` | $`\mathbb C^n`$ (or a torus), $`\varphi=\pi\lvert z\rvert^2`$, $`L`$ trivial |
| `X = Ball(n)` | the ball with the Poincaré metric, $`\varphi=-\log(1-\pi\lvert z\rvert^2)`$ |

The arguments of `Kahler`:
- `phi`: the potential. The dimension $`n`$ is read from its variables; its other variables (`a`, `b`, …, declared by
  `a, b = var('a b')`) become **parameters**, and the results are formulas in these parameters.
- `HE`: the metric $`h^E`$ of an auxiliary bundle $`E`$ (one then computes on $`L^p\otimes E`$): a scalar (rank 1), a list of
  rows or a Sage matrix (Gram matrix $`H[k][l]=h(e_l,e_k)`$ in a holomorphic frame, see [Bundle E](Bundle-E.md)). The
  results are then matrices, or scalars if $`E`$ has rank 1.
- `parameters=["c", …]`: parameters that appear in the symbols but not in $`\varphi`$. This argument is optional:
  free variables in the symbols or in `HE` are recognized automatically, like those of $`\varphi`$.
- `name`, `line_bundle`: names of the manifold and of $`L`$, used **only for the display** ($`\varphi`$ alone does not tell
  which bundle $`L`$ is). LaTeX is allowed: `name="CP^1", line_bundle=r"\mathcal O(1)"`.

Example with parameters: `a, b = var('a b')`, then `Kahler(pi*z*zb + a*(pi*z*zb)^2 + b*(pi*z*zb)^3)`.

`Kahler` takes the whole potential: its terms $`c_{ij}z_i\bar z_j`$ must be exactly $`\pi|z|^2`$ (otherwise, change
coordinates: [Computing b_k](Computing-bk.md)); terms $`z_iz_j`$, $`\bar z_i\bar z_j`$ are allowed (they do not change the metric).
Exact numbers only (`1/2`, not `0.5`); $`\bar z_i`$ is the independent variable `zb_i` (`conjugate`, `abs`, `real_part`
are refused: write $`|z|^2`$ as `z*zb`). Operators of two different manifolds cannot be combined.

### 3.3 Geometry of the manifold

These quantities are computed by Sage directly from $`\varphi`$, independently of the package: they serve as
references to check the expansions (for example $`b_1=\rho/2`$).

| Command | Result |
|---|---|
| `X` | display: the manifold, $`L`$ and its metric, $`\varphi`$, and $`E`$ if given (for `Kahler(phi)` without `line_bundle`: « positive line bundle $`L`$ … (local holomorphic frame) », since $`\varphi`$ alone does not identify $`L`$) |
| `X.metric()` | the matrix $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$ |
| `X.scalar_curvature()` | $`\rho(x_0)`$, in the normalization of the program ($`b_1=\rho/2`$) |
| `X.poisson(f, g)` | the Poisson bracket $`\{f,g\}`$ for $`\omega_B=i\partial\bar\partial\varphi`$ (Barron's convention, $`\omega_B=2\pi\omega`$) |
| `X.n`, `X.phi`, `X.HE` | the dimension, the potential, the metric of $`E`$ |

Example: `CP(1).metric(), CP(1).scalar_curvature()` gives $`\big(\pi/(\pi z_1\bar z_1+1)^2\big)`$ and $`2`$.

How they are computed. $`\rho(x_0)`$ involves the derivatives of $`\varphi`$ up to order 4 only, so it is computed exactly from the
Taylor expansion of $`\varphi`$ at $`x_0`$ up to degree 4 (for any smooth, strictly psh $`\varphi`$; this is not an approximation). The
Poisson bracket uses the exact inverse of $`g_{i\bar j}`$: when the $`g_{i\bar j}`$ are rational functions of $`z,\bar z`$ (for example
$`\mathbb{CP}^n`$, the ball, polynomial deformations), it is computed in Sage's field of rational functions, which stays fast in
higher dimension (on $`\mathbb{CP}^6`$: $`\rho`$ in 0.04 s, a commutator with $`K=1`$ and its Poisson bracket in 0.1 s; with the default $`K=2`$,
about 5 s, spent by the package on $`C_2`$); otherwise Sage's general
symbolic computation is used.

### 3.4 The Bergman kernel

| Command | Result |
|---|---|
| `X.bergman(K=3)` | $`P_p(x_0,x_0)=\sum_{k\le K}b_k\,p^{n-k}+O(p^{n-K-1})`$ |
| `X.bergman_rescaled(R=4)` | $`p^{-n}\kappa^{1/2}P_p(\tfrac z{\sqrt p},\tfrac w{\sqrt p})\kappa^{1/2}=P(z,w)\sum_{r\le R}J_r(z,w)\,p^{-r/2}+O(p^{-(R+1)/2})`$, then the $`J_r`$ and the Bargmann–Fock kernel $`P(z,w)`$; in the unitary frame $`e^{p\varphi/2}e_L^p`$, $`\vert e_L\vert ^2=e^{-\varphi}`$ (the pluriharmonic part of $`\varphi`$ counts here, see [Toeplitz](Toeplitz.md), §2) |

Example: `CP(1).bergman()` gives $`P_p(x_0,x_0)=p+1+O(p^{-3})`$; indeed $`P_p=p+1`$ exactly on $`\mathbb{CP}^1`$.

### 3.5 Toeplitz operators

An operator is created from a symbol $`f`$, a Sage expression smooth at $`x_0`$: polynomial, fraction, `exp`, `log`,
`sqrt`… Only its Taylor expansion at $`x_0`$ is used (§2.1). Constants such as $`e`$, $`\sqrt2`$, $`\log 2`$ are recognized
automatically; a symbol that is not smooth at $`x_0`$ (`sqrt(z*zb)` $`=\lvert z\rvert`$) is refused. With a bundle $`E`$ of rank
$`\ge2`$, $`f`$ may also be a matrix.

| Command | Result |
|---|---|
| `T = X.T` | shortcut: `T(f)` is then the operator $`T_{f,p}`$ |
| `T(f, name=None)` | the operator $`T_{f,p}`$; with `name="ζ"`, it is displayed as $`T_{\zeta,p}`$, followed by the definition of $`\zeta`$ (a long symbol is named automatically) |
| `T(f) + T(g)`, `T(f) - T(g)`, `c*T(f)` | linearity: $`T_{f+g,p}`$, $`T_{f-g,p}`$, $`T_{cf,p}`$ |
| `T(f).kernel(K=3)` | $`T_{f,p}(x_0,x_0)=\sum_{k\le K}b_{k,f}\,p^{n-k}+O(p^{n-K-1})`$ |
| `T(f).kernel_rescaled(R=4)` | the kernel near $`x_0`$ at scale $`1/\sqrt p`$: $`P(z,w)\sum_{r\le R}Q_r(f)(z,w)\,p^{-r/2}`$, then the $`Q_r`$ |
| `T(f) * T(g)` | the product (§3.6) |
| `T(f).commutator(T(g), K=2, degree=2)` | the commutator (§3.7), same as `X.commutator(f, g, K, degree)` |

Example: on $`\mathbb{CP}^1`$, `T(z*zb).kernel()` gives $`T_{z_1\bar z_1,p}(x_0,x_0)=\frac1\pi+\frac1\pi\,p^{-1}+O(p^{-3})`$.

### 3.6 The product of two operators

The product $`T_{f,p}T_{g,p}`$ is again a Toeplitz operator up to $`O(p^{-\infty})`$: $`T_{f,p}T_{g,p}=\sum_jp^{-j}\,T_{C_j(f,g),p}`$, where the
$`C_j(f,g)`$ are functions ($`C_0=fg`$; $`C_1`$ involves the first derivatives, see [Toeplitz](Toeplitz.md)). Since the
$`C_j`$ are functions, the program gives their Taylor expansions at $`x_0`$, up to the degree `degree`.

| Command (`P = T(f) * T(g)`) | Result |
|---|---|
| `P` | the expansion with $`K=2`$ and jets of degree 2 |
| `P.expansion(K=2, degree=2)` | $`T_{f,p}T_{g,p}=\sum_{j\le K}p^{-j}\,T_{C_j(f,g),p}+O(p^{-K-1})`$, then the $`C_j`$ up to degree `degree` (`degree=0`: the values $`C_j(x_0)`$) |
| `P.kernel(K=3)` | the kernel on the diagonal, $`(T_{f,p}T_{g,p})(x_0,x_0)=\sum_{k\le K}b_{k,f,g}\,p^{n-k}+O(p^{n-K-1})`$ |

Example: on $`\mathbb{CP}^1`$, `(T(z) * T(zb)).expansion(K=3, degree=0)` gives $`C_0(x_0)=0`$, $`C_1(x_0)=-\frac1\pi`$, $`C_2(x_0)=\frac2\pi`$,
$`C_3(x_0)=-\frac4\pi`$.

### 3.7 The commutator and the Poisson bracket

In the commutator the term $`C_0=fg`$ cancels: $`[T_{f,p},T_{g,p}]=\sum_{j\ge1}p^{-j}T_{D_j,p}`$ with $`D_j=C_j(f,g)-C_j(g,f)`$.
The first term is given by the Poisson bracket, $`D_1=-i\{f,g\}`$: this is the quantum–classical correspondence.
The program computes the $`D_j`$, computes $`\{f,g\}`$ with Sage from $`\varphi`$, and compares the two.

| Command (`C = X.commutator(f, g, K=2, degree=2)`) | Result |
|---|---|
| `C` | $`[T_{f,p},T_{g,p}]=\sum_{1\le j\le K}p^{-j}T_{D_j,p}+O(p^{-K-1})`$, the $`D_j`$ (jets of degree `degree`), $`\{f,g\}`$, and the check $`D_1=-i\{f,g\}`$ (✓) |
| `C.check()` | `True` if $`D_1=-i\{f,g\}`$ up to degree `degree` |
| `C.D` | the list $`[D_1,\dots,D_K]`$ |
| `C.D0` | for matrix symbols (bundle $`E`$): $`D_0=[f,g]`$ if it is not zero (it then starts the expansion), otherwise `None`; there is no Poisson bracket line and no check for matrix symbols |
| `C.bracket` (French name `C.crochet`) | the Poisson bracket $`\{f,g\}`$ |

Example: `X.commutator(z, zb)` on $`\mathbb{CP}^1`$ ends with $`\{z_1,\bar z_1\}=-i(\pi z_1\bar z_1+1)^2/\pi`$ and $`D_1=-i\{z_1,\bar z_1\}\ \checkmark`$.

### 3.8 The results

Every expansion above is a **formula** object `F`:

| Command | Result |
|---|---|
| `F` | display (formula with `%display latex`, otherwise text) |
| `F.coefficients` | the list of coefficients ($`b_k`$, $`b_{k,f}`$, $`C_j`$, $`J_r`$ or $`Q_r`$), as Sage expressions (matrices if $`E`$ has rank $`\ge2`$) |
| `F[k]` | the coefficient of index $`k`$: `X.bergman()[1]` $`=b_1`$, `X.bergman_rescaled(2)[2]` $`=J_2`$ |
| `show(F)`, `latex(F)`, `print(F)` | one formula displayed, its LaTeX code, its text form |

Example: `B = X.bergman()`, then `bool(B[1] == X.scalar_curvature()/2)` gives `True` ($`b_1=\rho/2`$). In Sage, `B[1] == …`
is an *equation*; `bool(…)` says whether it is true.

**French names** (still valid): `coordonnees`, `Plat`, `Boule`, `parametres=`, `nom=`, `fibre=`, `X.metrique()`,
`X.courbure_scalaire()`, `X.bergman_rescale(R)`, `X.commutateur(f, g, K, degre)`, `T(f, nom=…)`, `.noyau(K)`,
`.noyau_rescale(R)`, `.commutateur(…)`, `P.developpement(K, degre)`, `C.verifier()`.

**Lower level**: `SageExpansion` (§6), and the conversion functions `sage_variables`, `from_sage`, `to_sage`.

## 4. A first session: typical results

Here is a first session on $`\mathbb{CP}^1`$, in a Sage notebook (`sage -n jupyter`): the manifold is given once, then
the operators are handled as mathematical objects (§2.3).

```python
%display latex
from kernelcalculus.sagemath import *
z, zb = coordinates()                    # z₁, z̄₁ (coordinates(2): (z₁, z₂), (z̄₁, z̄₂))
X = Kahler(log(1 + pi*z*zb))             # ℂP¹ (Fubini–Study); equivalently: X = CP(1)
T = X.T                                  # T(f) is the Toeplitz operator T_{f,p}
```

The table below shows what some commands display (all of them are described in §3).

| Command | What is displayed |
|---|---|
| `X.bergman()` | $`P_p(x_0,x_0)=p+1+O(p^{-3})`$ |
| `T(z*zb).kernel()` | $`T_{z_1\bar z_1,p}(x_0,x_0)=\frac1\pi+\frac1\pi\,p^{-1}+O(p^{-3})`$ |
| `T(z) * T(zb)` | $`T_{z_1,p}T_{\bar z_1,p}=T_{C_0,p}+p^{-1}T_{C_1,p}+p^{-2}T_{C_2,p}+O(p^{-3})`$, then $`C_0=z_1\bar z_1`$, $`C_1=-2z_1\bar z_1-\frac1\pi`$, $`C_2=6z_1\bar z_1+\frac2\pi`$ (up to $`O(\lvert z\rvert^3)`$) |
| `(T(z) * T(zb)).expansion(K=3, degree=1)` | the same expansion, up to $`p^{-3}`$, jets of degree 1 |
| `(T(z) * T(zb)).kernel()` | $`(T_{z_1,p}T_{\bar z_1,p})(x_0,x_0)=\sum_kb_{k,f,g}\,p^{n-k}`$ |
| `X.commutator(z, zb)` | $`[T_{z_1,p},T_{\bar z_1,p}]=p^{-1}T_{D_1,p}+p^{-2}T_{D_2,p}+O(p^{-3})`$, the $`D_j`$, the bracket $`\{z_1,\bar z_1\}=-i(\pi z_1\bar z_1+1)^2/\pi`$, and $`D_1=-i\{z_1,\bar z_1\}\ \checkmark`$ |
| `X.poisson(z, zb)` | $`\{z_1,\bar z_1\}=-i(\pi z_1\bar z_1+1)^2/\pi`$ |
| `X.scalar_curvature()` | $`\rho(x_0)=2`$ (and $`b_1=\rho/2`$) |
| `X.metric()` | the matrix $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$ |
| `X.bergman_rescaled(R=4)` | the kernel near $`x_0`$, at scale $`1/\sqrt p`$: $`p^{-n}\kappa^{1/2}P_p(\frac z{\sqrt p},\frac w{\sqrt p})\kappa^{1/2}=P(z,w)\,[J_0+J_2\,p^{-1}+\dots]`$, then the $`J_r`$ (step 8 below) |
| `T(f).kernel_rescaled(R=4)` | the same expansion for $`T_{f,p}`$, with the $`Q_r(f)`$ |

The commutator illustrates the **quantum-classical correspondence**: $`[T_f,T_g]=p^{-1}T_{D_1}+O(p^{-2})`$ with
$`D_1=C_1(f,g)-C_1(g,f)=-i\{f,g\}`$, that is $`ik[T_f,T_g]=T_{\{f,g\}}+O(1/k)`$ (T. Barron, Theorem 2.5(iii);
conventions: [Examples from Barron's book](Barron-examples.md), §1). The Poisson bracket is computed by Sage from
$`\varphi`$, independently of the package, and `X.commutator(f, g).check()` compares the two.

## 5. A step-by-step example: the sphere, its Toeplitz operators, the Poisson bracket

This section is a tutorial: one session in a Sage notebook, one cell after the other, each result followed by its
mathematical justification. (Other examples: [Worked examples](Examples.md) proves statements and checks them in plain
Python; [Examples from Barron's book](Barron-examples.md) compares the program with T. Barron's exact formulas.) The notation is that of the pages [Mathematics](Mathematics.md) and
[Toeplitz](Toeplitz.md); the Poisson bracket follows the conventions of [Examples from Barron's book](Barron-examples.md), §1.

**Step 1 — Prepare the notebook.**

```python
%display latex
from kernelcalculus.sagemath import *
z, zb = coordinates()
```

For `%display latex`, see §2.4. `z`, `zb` are
$`z_1`$, $`\bar z_1`$: as everywhere in the program, $`\bar z`$ is an independent variable.

**Step 2 — The manifold.** We take $`\mathbb{CP}^1`$ with the Fubini–Study metric, $`\varphi=\log(1+\pi|z|^2)`$ near $`x_0`$.

```python
X = Kahler(log(1 + pi*z*zb))          # or X = CP(1)
X.metric(), X.scalar_curvature()
```

We get $`g=\partial\bar\partial\varphi=\pi/(\pi z_1\bar z_1+1)^2`$ and $`\rho(x_0)=2`$ (normalization $`\rho=r^X/4\pi`$; it is
$`n(n+1)`$ for $`\mathbb{CP}^n`$). These two results are computed by Sage directly from $`\varphi`$, without the
package: they will serve as a reference.

**Step 3 — The Bergman kernel.**

```python
B = X.bergman()                         # P_p(x_0,x_0) = p + 1 + O(p^{-3})
bool(B[1] == X.scalar_curvature()/2)    # True
```

*Explanation.* $`H^0(\mathbb{CP}^1,L^p)`$ has dimension $`p+1`$; the metric is homogeneous and the total volume is 1,
so $`P_p(x,x)=p+1`$ exactly: $`b_0=b_1=1`$, $`b_k=0`$ for $`k\ge2`$. The second line checks $`b_1=\rho/2`$
(Ma–Marinescu): analysis (the package) against geometry (Sage). In Sage, `B[1] == …` is an *equation*;
`bool(…)` says whether it is true.

**Step 4 — A Toeplitz operator.**

```python
T = X.T
T(z*zb).kernel()                      # T_{z₁z̄₁,p}(x_0,x_0) = 1/π + (1/π) p^{-1} + O(p^{-3})
u = pi*z*zb
T(u/(1 + u), name="ζ").kernel(4)      # 1 − p^{-1} + 2p^{-2} − 4p^{-3} + O(p^{-4})
```

*Explanation.* $`b_{0,f}=f(x_0)=0`$; $`b_{1,f}=\frac\rho2f+\Delta f`$ ([Toeplitz](Toeplitz.md), (T.5)) equals $`\Delta|z|^2(0)=g^{-1}(0)=1/\pi`$. For the
height function $`\zeta=\pi|z|^2/(1+\pi|z|^2)`$, the expansion is that of $`(p+1)/(p+2)`$, an exact value taken from the matrices
of T. Barron ([Examples from Barron's book](Barron-examples.md), Proposition 2.2). The order (`kernel(4)`) does not need to be planned
in advance.

**Step 5 — The product of two operators.**

```python
T(z) * T(zb)
T(zb) * T(z)
```

The first cell displays
```math
T_{z_1,p}\,T_{\bar z_1,p}=T_{C_0,p}+p^{-1}T_{C_1,p}+p^{-2}T_{C_2,p}+O(p^{-3}),
```
with $`C_0=z_1\bar z_1`$, $`C_1=-2z_1\bar z_1-\frac1\pi`$, $`C_2=6z_1\bar z_1+\frac2\pi`$ (up to $`O(|z|^3)`$). The second cell displays
$`C_0=z_1\bar z_1+O(|z|^3)`$, $`C_1=O(|z|^3)`$, $`C_2=O(|z|^3)`$: a jet that is zero up to the requested degree $`d`$ is displayed as
$`O(|z|^{d+1})`$, here $`d=2`$. *Explanation.* $`C_1(f,g)=-g^{-1}\partial f\,\bar\partial g`$
gives $`C_1(z,\bar z)=-(1+\pi|z|^2)^2/\pi`$, and $`C_2(x_0)=\rho/g(0)=2/\pi`$ ((T.5)–(T.6)). For the second cell, $`C_j=0`$ for
$`j\ge1`$ exactly: multiplication by $`z`$ preserves holomorphic sections, so $`T_{\bar z}T_z=P\bar zPzP=P\bar zzP=T_{\bar zz}`$
exactly. The order of the factors matters.

**Step 6 — The commutator and the Poisson bracket.**

```python
X.commutator(z, zb)
X.poisson(z, zb)                      # −i(πz₁z̄₁ + 1)²/π
X.commutator(z^2, zb + z*zb)          # with the tick ✓
```

The commutator is displayed as
```math
\big[T_{z_1,p},T_{\bar z_1,p}\big]=p^{-1}T_{D_1,p}+p^{-2}T_{D_2,p}+O(p^{-3}),\qquad D_1=-i\{z_1,\bar z_1\}\ \checkmark,
```
followed by $`D_1`$, $`D_2`$ and $`\{z_1,\bar z_1\}=-i(\pi z_1\bar z_1+1)^2/\pi`$. *Explanation.* $`D_j=C_j(f,g)-C_j(g,f)`$; the term $`C_0=fg`$
disappears. For $`\omega_B=i\partial\bar\partial\varphi`$ (Barron's convention, $`\omega_B=2\pi\omega`$), $`\{f,g\}=-i\,g^{-1}(\partial f\,\bar\partial g-\bar\partial f\,\partial g)`$, and (T.5) gives
$`D_1=-g^{-1}(\partial f\,\bar\partial g-\partial g\,\bar\partial f)=-i\{f,g\}`$: this is the quantum-classical correspondence
$`ik[T_f,T_g]=T_{\{f,g\}}+O(1/k)`$ (T. Barron, Theorem 2.5(iii)). The bracket is computed by Sage from $`\varphi`$; the
tick ✓ means that the program has compared $`D_1`$ with the Taylor expansion of $`-i\{f,g\}`$ (up to degree 2)
(if they differed, "(false!)" would be displayed instead).

**Step 7 — Changing the manifold.** The same commands apply to any potential. Three variations follow.

*Step 7a — Parameters in $`\varphi`$.*

```python
a, b = var('a b')
s = pi*z*zb
B = Kahler(s + a*s^2 + b*s^3).bergman(2)   # p − 2a + (16a² − 12b) p^{-1} + O(p^{-2})
solve(B[2] == 0, b)                        # b = 4a²/3
```

*Explanation.* The parameters $`a,b`$ of $`\varphi`$ are recognized automatically, and the results are formulas in $`a,b`$;
$`b_1=-2a=\rho/2`$, and $`b_2=16a^2-12b`$ is the radial formula of [Universal formulas](Universal-formulas.md). $`b_2=0`$ for
$`b=4a^2/3`$, for example $`a=-\frac12`$, $`b=\frac13`$: the beginning of $`\log(1+s)`$, that is $`\mathbb{CP}^1`$.

*Step 7b — Other ready-made manifolds.*

```python
CP(2).bergman(2), Ball(1).bergman()        # p² + 3p + 2 + O(p^{-1}),  p − 1 + O(p^{-3})
```

*Explanation.* On $`\mathbb{CP}^2`$, $`P_p=(p+1)(p+2)`$ exactly; on the Poincaré ball, $`\rho=-2`$ and $`b_1=-1`$.

*Step 7c — The torus: exact $`C_j`$.*

```python
P = Flat(1)
g, h = exp(pi*I*(z + zb)), exp(pi*(z - zb))
(P.T(g, name="g") * P.T(h, name="h")).expansion(K=3, degree=0)   # C_j(x_0) = (iπ)^j/j!
```

*Explanation.* Locally the torus $`\mathbb C/(\mathbb Z+i\mathbb Z)`$ is the flat $`\mathbb C`$, with $`\varphi=\pi|z|^2`$, and
$`g=e^{2\pi ix}`$, $`h=e^{2\pi iy}`$. The number $`i`$ (`I`) is recognized automatically. By T. Barron (chapter 4),
$`T_gT_h=e^{i\pi/k}T_{gh}`$ exactly, hence $`C_j(g,h)=(i\pi)^j/j!\,gh`$, which equals $`(i\pi)^j/j!`$ at $`x_0`$
([Examples from Barron's book](Barron-examples.md), Proposition 3.1).

**Step 8 — The kernel near the diagonal, at scale $`1/\sqrt p`$.**

```python
X = CP(1)
X.bergman_rescaled(4)
u = pi*z*zb
X.T(u/(1 + u), name="ζ").kernel_rescaled(4)
```

The first command displays
```math
p^{-1}\kappa^{1/2}\big(\tfrac z{\sqrt p}\big)P_p\big(\tfrac z{\sqrt p},\tfrac w{\sqrt p}\big)\kappa^{1/2}\big(\tfrac w{\sqrt p}\big)=P(z,w)\,\big[J_0+J_2\,p^{-1}+J_4\,p^{-2}\big]+O(p^{-5/2}),
```
with $`J_0=1`$, $`J_2=1-\pi(|z_1|^2+|w_1|^2)+\frac{\pi^2}4\big(|z_1|^4+|w_1|^4-2z_1^2\bar w_1^2\big)`$, $`J_4`$, and $`P(z,w)=e^{-\frac\pi2(|z_1|^2+|w_1|^2-2z_1\bar w_1)}`$.
The second gives $`Q_0=Q_1=0`$, $`Q_2(\zeta)=1+\pi z_1\bar w_1`$, etc.

*Explanation.* Here $`w`$ is the second variable of the kernel ($`z'`$), and $`\kappa=(1+\pi|z|^2)^{-2}`$ the density of the volume form.
Near $`x_0`$, at scale $`1/\sqrt p`$, the kernel looks like the kernel $`P`$ of the Bargmann–Fock space (the flat
model); the $`J_r`$ are the curvature corrections (Ma–Marinescu, Theorems 4.1.18 and 4.1.24; [Toeplitz](Toeplitz.md),
Assumption 2.0 and Proposition 2.1). On the diagonal at $`0`$: $`J_2(0,0)=1=b_1`$, $`Q_{2k}(f)(0,0)=b_{k,f}`$. On ℂP¹ these
expansions are **exact**: $`P_p(z,w)=(p+1)(1+\pi z\bar w)^p/\big((1+\pi|z|^2)(1+\pi|w|^2)\big)^{p/2}`$ in the unitary frame, and
$`T_{\zeta,p}`$ has a similar formula (taken from Barron's matrices); their expansions in $`1/\sqrt p`$ coincide with the
$`J_r`$ and $`Q_r(\zeta)`$ up to $`r=6`$ (`tests/tests_barron.py`, part G). The odd terms vanish here because $`\psi`$ is radial;
for a potential with terms of degree 3, $`J_1\ne0`$ off the diagonal.

**To play with**: a single cell, in which you change the first two lines.

```python
phi = log(1 + pi*z*zb)                # for example -log(1 - pi*z*zb): the ball
f, g = z, zb                          # for example z^2, zb + z*zb
X = Kahler(phi)
T = X.T
show(X.bergman())
show(T(f*g).kernel())
show(T(f) * T(g))
show(X.commutator(f, g))
```

(`show` displays each result; without it, Jupyter only displays the last one in a cell.)

A detailed French write-up of this example, and a second example in dimension 3, are listed in §8.

## 6. Lower-level interface: `SageExpansion`

**Why a special interface?** In Sage (notebook, `sage` console, `.sage` file), a **preparser** turns every number written
into a Sage object: `2` becomes `Integer(2)`, `1/3` becomes Sage's exact rational `1/3`. The
`python-flint` polynomials, used by the usual interface (`kahler_model`, `KahlerExpansion`),
cannot be combined with these objects: in Sage, `s**2/2` causes

```
TypeError: unsupported operand parent(s) for /: '<class 'flint.types.fmpq_mpoly.fmpq_mpoly'>' and 'Integer Ring'
```

The module `kernelcalculus.sagemath` avoids the problem: it takes and returns **only Sage
objects**, and does the conversion itself (through the Taylor expansion, see below). So one simply
writes `from kernelcalculus.sagemath import *` (§3.1).

The interface of §3 relies on a class closer to the package, useful for fine control of the
orders or to obtain the coefficients one by one.

**`SageExpansion(n=1, order=4, max_degree=0, parameters=(), with_i=False)`**

| Argument | Role |
|---|---|
| `n` | complex dimension |
| `order` | maximal $`k`$ for `bergman`, `toeplitz`, `composition`, `product` |
| `max_degree` | maximal degree of the requested jets of $`C_k`$ (`product(…, degree=d)`) |
| `parameters` | names of the parameters, for example `["c"]`; in Sage, the parameter is `D.par["c"]` |
| `with_i` | `True` if the potential, the metric of $`E`$ or the symbols contain the number $`i`$ (`I`) |

**`D.potential(phi, HE=None)`** sets the potential. You can give $`\varphi=\pi|z|^2+\psi`$ or $`\psi`$ alone (a
quadratic part $`\pi|z|^2`$ is understood as $`\varphi`$, a zero quadratic part as $`\psi`$).
`HE` is the Gram matrix of $`E`$ in a holomorphic frame ([Bundle E](Bundle-E.md)), given as a list of
lists or a Sage matrix. The method returns `D`, which allows writing
`D = SageExpansion(...).potential(phi)`.

**Computations** (results: Sage expressions, Sage matrices if `HE` is given):

| Method | Result |
|---|---|
| `D.bergman(k)` | $`b_k(x_0)`$ |
| `D.toeplitz(f, k)` | $`b_{k,f}(x_0)`$ |
| `D.composition(f, g, k)` | $`b_{k,f,g}(x_0)`$ |
| `D.product(f, g, k, degree=0)` | $`C_k(f,g)(x_0)`$, or its Taylor expansion up to degree `degree` |

**Whole formulas.** The `…_expansion` methods of `SageExpansion` return the complete formula instead
of the coefficients alone; with `%display latex`, it is displayed as in a paper:

```python
D.toeplitz_expansion(z*zb)
D.product_expansion(z, zb, 2, degree=2)
```

```math
T_{z_1\bar z_1,p}(x_0,x_0)=\frac1\pi+\frac1\pi\,p^{-1}+O(p^{-3})
```

```math
\begin{aligned}T_{z_1,p}\,T_{\bar z_1,p}&=T_{C_0,p}+p^{-1}\,T_{C_1,p}+p^{-2}\,T_{C_2,p}+O(p^{-3})\\ C_0&=z_1\bar z_1+O(|z|^3)\\ C_1&=-2\,z_1\bar z_1-\frac1\pi+O(|z|^3)\\ C_2&=6\,z_1\bar z_1+\frac2\pi+O(|z|^3)\end{aligned}
```

Without `%display latex`, the same formula is displayed as text:

```
T_{z1*zb1,p}(x0,x0) = 1/pi + 1/pi·p^-1 + O(p^-3)
```

| Method | Formula displayed |
|---|---|
| `D.bergman_expansion(K)` | $`P_p(x_0,x_0)=\sum_{k\le K}b_k\,p^{n-k}+O(p^{n-K-1})`$ |
| `D.toeplitz_expansion(f, K, name="f")` | $`T_{f,p}(x_0,x_0)=\sum_{k\le K}b_{k,f}\,p^{n-k}+O(p^{n-K-1})`$ |
| `D.composition_expansion(f, g, K)` | $`(T_{f,p}T_{g,p})(x_0,x_0)=\sum_{k\le K}b_{k,f,g}\,p^{n-k}+O(p^{n-K-1})`$ |
| `D.product_expansion(f, g, K, degree)` | $`T_{f,p}T_{g,p}=\sum_{j\le K}p^{-j}T_{C_j,p}+O(p^{-K-1})`$, then the $`C_j`$ (values at $`x_0`$ if `degree=0`, jets otherwise) |

`K` defaults to the `order` of `D`, `degree` to `max_degree`. A short symbol is written as a subscript
($`T_{z_1\bar z_1,p}`$); a long symbol (fraction, exponential, matrix) is replaced by its name (`name`,
`names=("f", "g")`, for example `name=r"\zeta"`), defined on a separate line. Zero terms of the expansion in $`p`$ (a coefficient $`b_k`$, $`b_{k,f}`$ or $`C_j`$ equal to 0) are omitted.
The coefficients remain accessible: `F = D.toeplitz_expansion(z*zb)`, then `F[1]` or
`F.coefficients`.

**What the interface does.** Every expression (potential, $`H_E`$, symbol) is replaced by its
Taylor expansion at $`x_0=0`$, to the necessary degree: $`\psi`$ up to degree 2·`order` + `max_degree` + 2,
a symbol up to degree $`2k`$ for $`b_{k,f}`$ and $`2k+d`$ for the jet of degree $`d`$ of $`C_k`$. The conversion
goes through SymPy (Sage's `_sympy_` method) then through `kernelcalculus.symboles.jet`; the coefficients
may contain integer powers of $`\pi`$, the number $`i`$ and the declared parameters. Unlike `Kahler`, `SageExpansion`
recognizes neither constants such as $`e`$, $`\sqrt2`$, $`\log 2`$, nor undeclared parameters: every parameter, in $`\varphi`$ as
well as in the symbols, must be listed in `parameters=`. The
results of the program (polynomials in `pi`, `ipi`, parameters) are converted back into Sage expressions.

**Conversion functions** (to mix with the usual interface, starting from a model `M`):
`sage_variables(M)` (the Sage variables `z1, …`, `zb1, …`), `from_sage(M, expr, degree)` (Sage
expression $`\to`$ polynomial of the model) and `to_sage(M, p)` (result $`\to`$ Sage expression).

## 7. Troubleshooting

| Message | Probable cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'kernelcalculus'` | the package is not installed in **Sage** (installing it in another Python is not enough) | `sage -pip install -e .` in the repository folder |
| `TypeError: unsupported operand parent(s) … fmpq_mpoly … Integer Ring` | the usual interface (`kahler_model`) was used with Sage numbers | use `Kahler` or `SageExpansion` (or, with the usual interface, write the numbers `int(2)`, `flint.fmpq(1, 3)`) |
| `ValueError: k = …, degree = …: create D with order ≥ … and max_degree ≥ …` | the potential was only expanded up to the degree needed for `order` and `max_degree` | re-create `D` with a larger `order` (or `max_degree`) |
| `ValueError: the quadratic part of φ in z, z̄ must be π\|z\|², but it is …` | the terms $`z_i\bar z_j`$ of $`\varphi`$ are not $`\pi\lvert z\rvert^2`$ | change coordinates ([Computing b_k](Computing-bk.md)) |
| `ValueError: φ has no term in z_i z̄_j: Kahler takes the whole potential …` | $`\psi`$ was given alone to `Kahler` (only `SageExpansion` accepts it) | write `pi*z*zb + ψ` |
| `ValueError: φ contains none of the coordinates z1, zb1, …` | variables created with `var('z zb')` | `z, zb = coordinates()` |
| `TypeError: …: the decimal number … is not exact` | a decimal number such as `0.5` | write `1/2` |
| `ValueError: …: conjugate(…) is not supported` (or `abs`, `real_part`, `imag_part`) | $`\bar z`$ written as `conjugate(z)` | write `zb`, $`\lvert z\rvert^2`$ as `z*zb` |
| `ValueError: …: the coordinate z2 does not exist in dimension 1` | a coordinate beyond the dimension of $`X`$ | check the dimension |
| `ValueError: the symbol … is not smooth at x_0 = 0` | `1/z`, `log(z*zb)`… | take $`x_0`$ where the symbol is smooth |
| `ValueError: these two Toeplitz operators belong to different manifolds` | `X.T(f) * Y.T(g)` with $`X\neq Y`$ | use the operators of one manifold |
| `TypeError: a product T(f) * T(g) cannot be multiplied further` | a product of three operators | not implemented: only $`T_fT_g`$ (and `T(f)^2`) |
| `ValueError: φ has a pluriharmonic part of degree 2 …` (rescaled kernels) | terms $`z^2`$, $`\bar z^2`$ in $`\varphi`$: off the diagonal, the kernel in the frame of $`\varphi`$ has no expansion of this form | remove these terms (change of frame; the metric is unchanged) |
| `ValueError: unrecognised factor in the symbol: c …` or `… E …`, `… log(2) …` (with `SageExpansion`) | a parameter `c` not listed in `parameters=`, or a constant ($`e`$ is written `E` in this message, $`\log 2`$) that `SageExpansion` does not recognize (§6) | use `Kahler`, which recognizes both; or `SageExpansion(…, parameters=["c"])` for a parameter |
| `ValueError: the symbol contains i …` (with `SageExpansion`) | the number `I` appears while `with_i=False` | create `D` with `with_i=True` |
| `ValueError: non-integer power in the symbol: …` | a symbol that is not smooth at $`x_0`$ (`sqrt(z*zb)` $`=\lvert z\rvert`$), or, with `SageExpansion`, $`\sqrt\pi`$ in an expression (`Kahler` accepts it) | take $`x_0`$ where the symbol is smooth; with `SageExpansion`, change coordinates so as to have only integer powers of $`\pi`$ |
| `ValueError: non-integer power in the symbol: sqrt(2)` (with `SageExpansion`) | a constant such as $`\sqrt2`$, which `SageExpansion` does not recognize (§6) | use `Kahler` |
| `ModuleNotFoundError: No module named 'flint'` in **VS Code** | VS Code starts Sage's Python without the variable `PYTHONUSERBASE`, which the command `sage` sets | use a kernel that sets it (`"env": {"PYTHONUSERBASE": "…/Library/SageMath-10-9"}` in its `kernel.json`) |
| formulas shown as raw `<html>\(…\)</html>` in **VS Code** | VS Code chooses the HTML output, which needs MathJax | setting `"notebook.displayOrder": ["text/latex", …]` (file `.vscode/settings.json` of the repository) |

Tests of the interface: `tests/tests_sage.py` (to be run with `sage -python`, a few seconds); see
[Tests](Tests.md).

## 8. Further reading

- **An example in dimension 3**: the notebook `exemples/exemple_cp3.ipynb` (ℂP³, the product ℂP¹ × ℂP², the bundles
  E = O(k), O(1) ⊕ O(2) and the tangent bundle of ℂP³, with `HE=` and `line_bundle=`), with explanations and all
  outputs, each compared with an exact result.
- **More examples**: the file `exemples/exemple_sage.sage`, run with `sage exemples/exemple_sage.sage`, or the same as a
  notebook with explanations and outputs, `exemples/exemple_sage.ipynb`.
- **A computation out of reach by hand**: `exemples/exemple_difficile.sage` (in English, about 5 s) computes $`b_0,\dots,b_4`$
  for a deformation of $`\mathbb{CP}^2`$ with two parameters and no symmetry, and checks them with Sage alone: $`b_1=\rho/2`$,
  $`b_2`$ by the formula of Z. Lu, and, in the toric case, $`b_0,\dots,b_4`$ by Laplace's method. It also gives indicative
  times for larger cases ($`b_5`$ in dimension 2, $`b_4`$ in dimension 3). The same example as a Jupyter notebook, with
  explanations and all outputs: `exemples/exemple_difficile.ipynb` (kernel SageMath; [notebook](../exemples/exemple_difficile.ipynb)).
