# General formulas in any dimension (experimental)

The module `kernelcalculus.dimension_n` gives the coefficients $`b_k`$ of the Bergman kernel, $`b_{k,f}`$ of the Toeplitz
operators and $`C_k(f,g)`$ of their product, $`T_{f,p}T_{g,p}=\sum_kp^{-k}T_{C_k(f,g),p}`$, **for every Kähler manifold, in any
dimension $`n`$** ($`E`$ trivial), written in terms of the curvature in the notation of Ma–Marinescu. It is experimental: it does not use the Ma–Marinescu algorithm of the rest of the package,
which serves as a check. Example notebooks (SageMath kernel), to be read with all their outputs:
- **the formulas** $`b_1,\dots,b_5`$, $`b_{1,f},\dots,b_{3,f}`$, $`C_1,\dots,C_4`$ and their notation:
  [notebook](../exemples/dimension_n.ipynb) (opens in any browser) — notebook
  [`exemples/dimension_n.ipynb`](../exemples/dimension_n.ipynb);
- **their values on examples** (ℂP², the ball, ℂP¹ × ℂP¹, a deformed metric with a parameter, $`b_3`$ term by term,
  Toeplitz kernels and products), against the direct computation:
  [notebook](../exemples/dimension_n_exemples.ipynb) — notebook
  [`exemples/dimension_n_exemples.ipynb`](../exemples/dimension_n_exemples.ipynb).


Tests: `tests/tests_dimension_n.py`. (On GitHub, the `.ipynb` links show the notebooks with their outputs.)

```python
from kernelcalculus.dimension_n import bergman_general, toeplitz_general, toeplitz_product_general
bergman_general(2)               # displayed in LaTeX in Jupyter; in SageMath: %display latex, or bergman_general(2).show()
toeplitz_general(1)
toeplitz_product_general(2)      # C_2(f, g)
bergman_general(3, style="Lu")   # normalization of Z. Lu (page Universal formulas)
```

French names (they keep working): `bergman_generale`, `toeplitz_generale`, `produit_toeplitz_general`, and the methods
`F.evaluer`, `F.afficher`.

Output (Ma–Marinescu, arXiv:1009.4405, (0.8) and (0.13)):
```math
b_1=\frac{r^X}{8\pi},\qquad b_2=\frac1{\pi^2}\Big(-\frac{\Delta r^X}{48}+\frac{|R^{TX}|^2}{96}-\frac{|\mathrm{Ric}_\omega|^2}{24}+\frac{(r^X)^2}{128}\Big),\qquad
b_{1,f}=\frac1\pi\Big(\frac{r^X f}{8}-\frac{\Delta f}{4}\Big),
```
```math
C_1(f,g)=-\frac1{2\pi}\langle\partial f,\bar\partial g\rangle_\omega,\qquad C_2(f,g)=\frac1{8\pi^2}\langle D^{1,0}\partial f,D^{0,1}\bar\partial g\rangle_\omega+\frac{\sqrt{-1}}{4\pi^2}\langle\mathrm{Ric}_\omega,\partial f\wedge\bar\partial g\rangle_\omega
```
((0.20)–(0.21) of Ma–Marinescu with $`E`$ trivial; for $`n=1`$, $`C_2`$ is (T.6) of the page [Toeplitz](Toeplitz.md)).

## 1. Notation

With the default `style="MM"`, everything is written in **one notation, that of Ma–Marinescu** (arXiv:1009.4405, §0 and §3):
the intrinsic notation whenever they have one, otherwise components in their coordinates.

- **Intrinsic objects.** $`r^X`$ (scalar curvature), $`\Delta=-\sum_j(\nabla_{e_j}\nabla_{e_j}-\nabla_{\nabla_{e_j}e_j})`$ (positive Laplacian,
  $`(e_j)`$ a local orthonormal frame of $`(TX,g^{TX})`$; $`\Delta_{MM}=-4\pi\Delta_{\mathrm{Lu}}`$), $`|R^{TX}|^2`$ and
  $`|\mathrm{Ric}_\omega|^2`$ as in their (0.8), $`\mathrm{Ric}_\omega=\mathrm{Ric}(J\cdot,\cdot)`$, and the $`\mathbb C`$-bilinear pairing
  $`\langle\alpha,\beta\rangle_\omega`$ of forms induced by $`g^{TX}`$ applied to $`\partial u`$, $`\bar\partial u`$, $`\partial\bar\partial u`$,
  $`D^{1,0}\partial u`$, $`D^{0,1}\bar\partial u`$ ($`u=r^X,f,g`$), $`\mathrm{Ric}_\omega`$, $`\partial f\wedge\bar\partial g`$.
  For instance $`b_{2,f}`$ contains $`-\frac{\sqrt{-1}}{8\pi^2}\langle\mathrm{Ric}_\omega,\partial\bar\partial f\rangle_\omega`$, exactly as in (0.14).
- **Other invariants** (from order 3 on: $`R_{i\bar kj\bar l;\bar m}R_{k\bar il\bar j;m}`$, products of three $`R`$, …): Ma–Marinescu have no
  name for them. They are written with components at $`x_0`$ in the coordinates of Ma–Marinescu, where
  $`g^{TX}(\partial_i,\partial_{\bar j})=\delta_{ij}/2`$ (so $`|dz_i|^2=2`$), $`\mathrm{Ric}_{i\bar j}=2R_{i\bar jk\bar k}`$, $`r^X=8R_{i\bar ik\bar k}`$,
  with summation over each pair $`(i,\bar i)`$ — as in their (0.9), where $`\pi^2b_2`$ contains $`\frac16R_{k\bar lm\bar q}R_{l\bar kq\bar m}`$.
- $`R_{i\bar jk\bar l;m\bar n}`$: covariant derivatives of the curvature of $`g^{TX}`$, **holomorphic derivatives first** (the order
  matters: exchanging $`\nabla_m`$ and $`\nabla_{\bar n}`$ produces curvature terms), with, writing $`h=g^{TX}`$,
  $`R_{i\bar jk\bar l}=-\partial_k\partial_{\bar l}h_{i\bar j}+h^{p\bar q}\partial_kh_{i\bar q}\partial_{\bar l}h_{p\bar j}`$, positive on $`\mathbb{CP}^n`$
  (the curvature of $`g^{TX}`$, not that of Lu's $`g=\partial\bar\partial\varphi=2\pi h`$: with lower indices they differ by $`2\pi`$).
- **The semicolon.** In $`T_{a\dots;m\dots}`$, the indices before ";" are those of the tensor, the indices after it are
  covariant derivatives: $`R_{i\bar jk\bar l;m\bar n}=(\nabla_{\bar n}\nabla_mR)_{i\bar jk\bar l}`$. A function has no indices of its
  own, so everything comes after the semicolon: $`f_{;ijk}=(\nabla^3f)_{ijk}`$.
- In $`C_k(f,g)`$, $`f`$ is only differentiated in holomorphic directions and $`g`$ in antiholomorphic ones (separation of variables).
- With `style="Lu"`: the normalization of Z. Lu, $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi=2\pi g^{TX}_{i\bar j}`$, $`\rho=r^X/4\pi`$,
  $`\Delta f=g^{\bar ji}\partial_i\partial_{\bar j}f`$, components in a unitary frame of $`g`$ ([Conventions](Conventions-and-limitations.md)).
  An invariant of weight $`2k`$ (each factor $`R`$ has weight 2, each derivative weight 1) written with $`g`$ equals $`(2\pi)^{-k}`$
  times the same invariant written with $`g^{TX}`$: hence the factor $`1/\pi^k`$ in the style of Ma–Marinescu.

**Evaluation on a given manifold.** `F.evaluate(X, f, g)` gives the value at $`x_0`$ of a displayed formula $`F`$ on a manifold of
the SageMath interface (`CP(n)`, `Ball(n)`, `Kahler(phi)`…), or on a `KahlerExpansion`: the LaTeX of $`F`$ is read back term by term,
and each term is computed directly from the Taylor expansion of $`\varphi`$ (module `kernelcalculus/evaluation.py`, independent of
the graphs). Only formulas in the default style `"MM"` can be evaluated, with $`E`$ trivial. For instance
`bergman_general(3).evaluate(CP(2))` gives $`0`$, like `CP(2).bergman(3)`. Examples:
[notebook](../exemples/dimension_n_exemples.ipynb) (notebook `exemples/dimension_n_exemples.ipynb`).

```python
from kernelcalculus.sagemath import *
from kernelcalculus.dimension_n import bergman_general, toeplitz_product_general
X = CP(1); z, zb = coordinates()
bergman_general(2).evaluate(CP(2))                                  # 2
toeplitz_product_general(2).evaluate(X, z + z^2*zb, zb + z*zb^2)    # 2/pi = C_2(f, g)(x_0)
```

## 2. Method

**Graphs.** In Kähler normal coordinates (page [Universal formulas](Universal-formulas.md), (U.1)), an invariant is a
complete contraction of the derivatives $`\partial^p\bar\partial^q\varphi(0)`$ ($`p,q\ge2`$) and $`\partial^p\bar\partial^qf(0)`$, that is,
a directed graph (one vertex per factor, one edge per contracted pair). H. Xu proved
```math
b_k=\sum_G z(G)\,G,\qquad z(G)=-\frac{\det(A_G-I)}{|\mathrm{Aut}\,G|}\ \text{ for } G \text{ strongly connected},
```
$`z`$ being multiplicative on connected components (divided by the permutations of identical components) and zero if a
component is not strongly connected (CMP 314 (2012), arXiv:1103.3060); and, for the Berezin transform,
$`Q_jf=\sum_\Gamma\det(A_{\Gamma^-}-I)/|\mathrm{Aut}\,\Gamma|\ \Gamma`$ over the strongly connected pointed graphs
(LMP 101 (2012), arXiv:1103.4175). Since $`T_{f,p}(x,x)=P_p(x,x)\,(I_pf)(x)`$, $`b_{k,f}=\sum_jb_{k-j}\,Q_jf`$. For the
product, Gammelgaard's formula in the form of Xu (arXiv:1204.2259, Theorem 1.1):
$`C_k(f,g)=\sum_{\Gamma\in\mathcal G_{BT}(k)}(-1)^{|E|}/|\mathrm{Aut}\,\Gamma|\ D_\Gamma(f,g)`$, where $`\mathcal G_{BT}(k)`$ is the set of
strongly connected pointed graphs whose strongly connected components (distinguished vertex removed) are single vertices
or simple cycles, and $`D_\Gamma(f,g)`$ sends the edges leaving the distinguished vertex to $`f`$, those arriving to $`g`$.

**Conversion to the curvature.** (These computations are done in Lu's normalization, $`g=\partial\bar\partial\varphi`$, $`\rho`$,
$`\Delta=g^{\bar ji}\partial_i\partial_{\bar j}`$; the notation of Ma–Marinescu only comes in at the display.) Each graph $`G`$ also defines a curvature invariant $`I(G)`$: same graph, each vertex
replaced by a tensor $`R_{i\bar jk\bar l;m\dots\bar n\dots}`$ (or $`f_{;m\dots\bar n\dots}`$). Its value at the centre of normal
coordinates is computed as a combination of graphs, by applying the covariant derivatives to the **jets** of $`g^{-1}`$,
$`\Gamma`$, $`R`$ at the centre (Leibniz rule), never to whole expressions. Since $`I(G)=(-1)^{|V|}G+{}`$(graphs with more
vertices), the change of basis is triangular and exact. A vertex all of whose edges are loops becomes $`\Delta^a\rho`$
(or $`\Delta^af`$), displayed as $`\Delta^ar^X`$ in the notation of Ma–Marinescu.

## 3. Checks (`tests/tests_dimension_n.py`, ~20 s; `--complet`: ~15 min)

| What is checked | Against | Result |
|---|---|---|
| Numbers of graphs | Xu's tables (51 strongly connected graphs of weight 4; pointed: 1, 1, 2, 9, 61; $`\mathcal G_{BT}`$: 1, 1, 2, 6, 24, 112) | exact |
| $`b_1,b_2`$, $`b_{1,f}`$, $`b_{2,f}`$, $`C_1`$, $`C_2`$ written **word for word** as (0.8), (0.13), (0.14), (0.20), (0.21) of Ma–Marinescu (same terms, coefficients and $`\sqrt{-1}`$; the order of the terms may differ); Lu's formulas with `style="Lu"` | Ma–Marinescu, Lu | exact |
| $`b_3`$ | Engliš's formula (basis of 15 invariants, Xu, Appendix A), compared in graphs | exact |
| $`Q_2f=\frac12\Delta^2f-\frac12\mathrm{Ric}_{i\bar j}f_{;j\bar i}`$ (Lu's normalization) | Xu, Example 4.1 | exact |
| Graph sums $`b_k`$, $`b_{k,f}`$, $`C_k`$ | the Ma–Marinescu algorithm of the package: $`n=1`$ symbolic ($`b_1\dots b_4`$, $`b_{1,f}\dots b_{3,f}`$, $`C_1\dots C_3`$), $`n=2`$ random ($`b_1\dots b_3`$, $`b_{1,f},b_{2,f}`$, $`C_1,C_2`$) | exact |
| Covariant derivatives $`R_{i\bar jk\bar l;mm'\bar n\bar n'}`$, $`f_{;\dots}`$ (order 4) at the centre | direct computation from a random potential, $`n=2`$ | exact |
| $`b_1\dots b_5`$ on $`\mathbb{CP}^n`$ **for every $`n`$** | $`P_p(x,x)=(p+1)\cdots(p+n)`$, i.e. $`b_k=e_k(1,\dots,n)`$ | exact |
| The **displayed** formulas $`b_k`$, $`b_{k,f}`$, $`C_k`$, $`k\le2`$ ($`k\le3`$ with `--complet`) (LaTeX read back term by term, with the definitions of Ma–Marinescu: pairing (3.5)–(3.6), $`\mathrm{Ric}_\omega`$, $`\lvert\mathrm{Ric}_\omega\rvert^2`$ in a real orthonormal frame) | direct computation of the curvature of $`g^{TX}`$ for a random potential $`\varphi=\pi\lvert z\rvert^2+\psi`$ in arbitrary coordinates ($`n=2`$), against the package (`bergman`, `toeplitz`, `product`) | exact |

## 4. Size and computing time

| | $`b_3`$ | $`b_4`$ | $`b_5`$ | $`b_6`$ | $`b_{3,f}`$ | $`b_{4,f}`$ | $`b_{5,f}`$ | $`C_3`$ | $`C_4`$ | $`C_5`$ |
|---|---|---|---|---|---|---|---|---|---|---|
| terms | 12 | 57 | 358 | 3248 | 29 | 177 | 1388 | 6 | 23 | 103 |
| time | < 0.1 s | 0.1 s | 2 s | 1 min | < 0.1 s | 0.2 s | 4 s | < 0.1 s | < 0.1 s | < 0.1 s |

$`b_6`$ uses about 0.8 GB of memory. In a notebook, a formula of more than 60 terms ($`b_5`$, $`b_6`$, $`b_{4,f}`$, $`b_{5,f}`$, $`C_5`$; $`b_4`$ has 57) is
displayed only up to its first 60 terms, followed by « … (N more terms) »: the whole of $`b_6`$ is about 440 000
characters of LaTeX, which makes the notebook crash. To read a long formula, export it: `F.save("b5.tex")` writes a
LaTeX document with the whole formula (55 pages for $`b_6`$, compiled by `pdflatex`, `xelatex` or `lualatex`);
`F.show(complete=True)` displays everything (slow), `F.latex()` gives the string.

## 5. Limitations

- $`E`$ trivial.
- The basis of invariants is fixed by a rule (the indices $`\bar j,\bar l`$ of each $`R`$ receive the loops first), not chosen
  for elegance: $`b_3`$ is written with $`\langle\mathrm{Ric}_\omega,\partial\bar\partial r^X\rangle_\omega`$ where Lu and Engliš use
  $`\mathrm{Ric}_{i\bar j}\mathrm{Ric}_{j\bar i;k\bar k}`$, so individual coefficients may differ from theirs (the sums agree).
