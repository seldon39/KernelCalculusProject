# Universal formulas for the coefficients $`b_k`$

This page describes the **formal** computation of the coefficients $`b_k`$: the result is not a value
for a given metric, but a formula valid for every Kähler metric (with
$`E=\mathbb C`$). The main result, in dimension 1, expresses the first coefficients in terms of the scalar
curvature $`\rho`$ and its derivatives (Theorem 3.1):
```math
b_1=\tfrac12\rho,\qquad b_2=\tfrac13\Delta\rho,\qquad b_3=\tfrac18\Delta^2\rho-\tfrac5{24}\,\rho\,\Delta\rho-\tfrac5{24}|\partial\rho|^2,
```
and $`b_4`$ (seven terms). In any dimension, $`b_k`$ is obtained as a universal polynomial in the Taylor
coefficients of the potential in Kähler normal coordinates (Theorem 2.1).

The page has two parts. §1–4 are mathematics and can be read without any knowledge of Python: normal
coordinates (§1), the formal computation (§2), the expression in terms of curvature (§3), and an independent
numerical check (§4). All the commands of the program, with their outputs, are in §5. Notation and basic results:
[Mathematics](Mathematics.md).

**Normalization (that of Z. Lu).** On this page we write $`\omega=\frac{\sqrt{-1}}{2\pi}g_{i\bar j}\,dz_i\wedge d\bar z_j`$,
that is, $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$ where $`|e_L|^2=e^{-\varphi}`$; thus
$`g=2\pi\,g^{TX}`$. We write

```math
\mathrm{Ric}_{i\bar j}=-\partial_i\partial_{\bar j}\log\det(g),\qquad \rho=g^{i\bar j}\mathrm{Ric}_{i\bar j},\qquad \Delta f=g^{i\bar j}\partial_i\partial_{\bar j}f ,
```

and $`R_{i\bar jk\bar l}=-\partial_k\partial_{\bar l}g_{i\bar j}+g^{p\bar q}\,\partial_kg_{i\bar q}\,\partial_{\bar l}g_{p\bar j}`$ (so that
$`\mathrm{Ric}_{i\bar j}=g^{k\bar l}R_{i\bar jk\bar l}`$). Norms are taken in a frame that is **unitary** for $`g`$
(for instance in the coordinates (U.1) below, where $`g_{i\bar j}(x_0)=\delta_{ij}`$):
```math
|R|^2=\sum_{i,j,k,l}|R_{i\bar jk\bar l}|^2,\qquad |\mathrm{Ric}|^2=\sum_{i,j}|\mathrm{Ric}_{i\bar j}|^2 .
```

With these conventions $`\rho=r^X/4\pi`$ and $`b_1=\rho/2`$ (M.2). For ℂPⁿ with the Fubini–Study metric,
$`R_{i\bar jk\bar l}=\delta_{ij}\delta_{kl}+\delta_{il}\delta_{kj}`$ in a unitary frame, so $`\mathrm{Ric}=(n+1)g`$ and $`\rho=n(n+1)`$.
The link with the notation of Ma–Marinescu ($`g^{TX}`$, $`r^X`$) is summarized in
[Conventions and limitations](Conventions-and-limitations.md).

---

## 1. Kähler normal coordinates

**Proposition 1.1** (Bochner; see Z. Lu, *Amer. J. Math.* 122 (2000), §2). At every point $`x_0`$
there exist holomorphic coordinates $`u`$ centred at $`x_0`$ and a holomorphic frame of $`L`$ such that

```math
\varphi(u)=|u|^2+\sum_{|\alpha|\ge2,\ |\beta|\ge2}a_{\alpha\bar\beta}\,u^\alpha\bar u^\beta,\qquad a_{\beta\bar\alpha}=\overline{a_{\alpha\bar\beta}} . \tag{U.1}
```

(For a smooth metric, (U.1) holds modulo $`O(|u|^N)`$ for every $`N`$, which is enough since $`b_k`$
depends only on a finite jet; it is exact if the metric is real-analytic.)

In other words, apart from $`|u|^2`$, $`\varphi`$ has no term $`u^\alpha\bar u^\beta`$ with $`|\alpha|\le1`$ or
$`|\beta|\le1`$ (in particular no purely holomorphic or antiholomorphic term, and no term of degree 3); equivalently, $`\partial^\gamma g_{i\bar j}(0)=0`$ for every holomorphic multi-index
$`\gamma\neq0`$. We take this classical result for granted.

**Lemma 1.2.** In the coordinates (U.1), at $`x_0`$:

```math
R_{i\bar jk\bar l}=-\partial_i\partial_{\bar j}\partial_k\partial_{\bar l}\varphi(0),\qquad \rho(x_0)=-\sum_{i,k}\partial_i\partial_{\bar i}\partial_k\partial_{\bar k}\varphi(0).
```

In dimension 1, $`\rho(x_0)=-4a_{2\bar2}`$.

*Proof.* $`R_{i\bar jk\bar l}=-\partial_k\partial_{\bar l}g_{i\bar j}+g^{p\bar q}\partial_kg_{i\bar q}\partial_{\bar l}g_{p\bar j}`$ and
the first derivatives of $`g`$ vanish at $`0`$; likewise
$`\partial_i\partial_{\bar i}\log\det g(0)=\sum_k\partial_i\partial_{\bar i}g_{k\bar k}(0)`$. In dimension 1,
$`\partial^2\bar\partial^2(a_{2\bar2}u^2\bar u^2)=4a_{2\bar2}`$. $`\square`$

## 2. The formal computation theorem

We take all the coefficients $`a_{\alpha\bar\beta}`$ of (U.1) with $`|\alpha|+|\beta|\le2k+2`$ as
**indeterminates** (with the conjugation relation), and we apply Proposition 7.2 of the page
[Mathematics](Mathematics.md) in the model $`a_j=2`$ (Remark 7.3).

**Theorem 2.1.** For every $`k\ge1`$ and every dimension $`n`$, there exists a universal polynomial
$`B_{n,k}`$ with rational coefficients such that, for every Kähler metric and at every point,

```math
b_k(x_0)=B_{n,k}\big((a_{\alpha\bar\beta})_{|\alpha|+|\beta|\le2k+2}\big) .
```

The program computes $`B_{n,k}`$ exactly.

*Proof.* By (M.11), the coefficients of the $`\mathcal O_r`$ are polynomials with rational coefficients
in the $`a_{\alpha\bar\beta}`$ (the series $`\sum(-\Theta^T)^m`$ and $`\log\det(I+\Theta)`$ of §7 of [Mathematics](Mathematics.md) only introduce
rational numbers), and the operations of §§3–6 of [Mathematics](Mathematics.md) are rational. By
Proposition 7.2, $`b_k(x_0)=J_{2k}(0,0)`$. $`\square`$

*Status.* Theorem 2.1, and Theorem 3.1 below which relies on it, are conditional on Proposition 7.2
of [Mathematics](Mathematics.md), which is only sketched. For $`b_2`$ the result agrees with Lu's theorem;
$`b_3`$ and $`b_4`$ are confirmed numerically (§4).

### Results in dimension 1

We write $`a_{pq}`$ for $`a_{p\bar q}`$ (so $`a_{qp}=\overline{a_{pq}}`$, and $`a_{pp}`$ is real).

```math
\begin{aligned}
b_1&=-2a_{22},\\
b_2&=16a_{22}^2-12a_{33},\\
b_3&=-176a_{22}^3+240a_{22}a_{33}+204\,|a_{23}|^2-72a_{44},\\
b_4&=2464a_{22}^4-4800a_{22}^2a_{33}-8808\,a_{22}|a_{23}|^2+1968a_{22}a_{44}+1728\,(a_{23}a_{43}+a_{32}a_{34})\\
&\quad+1488\,|a_{24}|^2+864a_{33}^2-480a_{55}.
\end{aligned}
```

$`b_5`$ (20 monomials) is given by the program in about 3 s.

**Direct proof of $`b_1`$ and $`b_2`$ in dimension 1** (independent of the book and of Lu).

*(i) Weights.* In (M.11), a monomial of $`\psi`$ of degree $`d`$ appears in $`\psi_t`$ with the factor $`t^{d-2}`$.
Since $`b_k=J_{2k}(0,0)`$ is the coefficient of $`t^{2k}`$, every monomial $`\prod_i a_{p_iq_i}`$ of $`b_k`$
satisfies $`\sum_i(p_i+q_i-2)=2k`$ (we say that $`a_{pq}`$ has **weight** $`p+q-2`$).

*(ii) Rotations.* The change of coordinates $`u\mapsto e^{i\theta}u`$ preserves the form (U.1), replaces
$`a_{pq}`$ by $`e^{i(p-q)\theta}a_{pq}`$ and does not change $`b_k(x_0)`$. Every monomial of $`b_k`$ therefore satisfies
$`\sum_i(p_i-q_i)=0`$.

For $`k=1`$ (weight 2, $`p,q\ge2`$) the only possible monomial is $`a_{22}`$. For $`k=2`$ (weight 4): $`a_{22}^2`$,
or a single $`a_{pq}`$ with $`p+q=6`$ and $`p=q`$, that is, $`a_{33}`$. Thus $`b_1=c\,a_{22}`$ and
$`b_2=c_1a_{22}^2+c_2a_{33}`$, and the constants can be read off from **radial** metrics
$`\varphi=f(|u|^2)`$, $`f(s)=s+f_2s^2+f_3s^3+\dots`$ (for which $`a_{22}=f_2`$, $`a_{33}=f_3`$).

*(iii) Radial case.* Since $`b_1,b_2`$ depend only on the jet of order 6 of $`\varphi`$ at $`0`$ (localization), we may assume that $`f`$ is defined on $`[0,\infty[`$, strictly increasing, with $`(sf')'>0`$ and $`f(s)\ge s/2`$. The monomials $`u^m`$ are orthogonal and only $`u^0`$ does not vanish at $`0`$, so
$`P_p(0,0)=1/\|1\|^2`$. With $`\omega=\frac{i}{2\pi}(sf')'\,du\wedge d\bar u`$ and $`dx\,dy=\frac12ds\,d\theta`$:
```math
\|1\|^2=\int_0^\infty e^{-pf(s)}(sf')'(s)\,ds=\int_0^\infty e^{-pv}\,G'(v)\,dv,\qquad G(v)=(sf')(s)\ \text{where}\ v=f(s).
```
Inverting $`v=f(s)`$: $`s=v-f_2v^2+(2f_2^2-f_3)v^3+O(v^4)`$, hence $`G(v)=v+f_2v^2+(2f_3-2f_2^2)v^3+O(v^4)`$.
Watson's lemma ($`\int_0^\infty e^{-pv}v^{m-1}dv=(m-1)!\,p^{-m}`$) gives
```math
\|1\|^2=\frac1p\Big(1+\frac{2f_2}p+\frac{12f_3-12f_2^2}{p^2}+O(p^{-3})\Big),\qquad
P_p(0,0)=p-2f_2+\frac{16f_2^2-12f_3}{p}+O(p^{-2}).
```
Hence $`b_1=-2a_{22}`$ and $`b_2=16a_{22}^2-12a_{33}`$. $`\square`$

Step (i) relies on Proposition 7.2 of [Mathematics](Mathematics.md) (only sketched); step (ii) is
elementary; step (iii) uses, besides Watson's lemma, the localization of the Bergman kernel (the replacement
of the compact manifold by a weighted Bergman space on ℂ), a classical but non-trivial result.

**Consistency with the book and with Lu** (this is not an independent proof: here we *assume*
(M.2) and Lu's formula). By Lemma 1.2, $`\rho/2=-2a_{22}=b_1`$. For $`b_2`$, set
$`g=\partial\bar\partial\varphi=1+\Theta`$ with $`\Theta=4a_{22}|u|^2+6a_{32}u^2\bar u+6a_{23}u\bar u^2+9a_{33}|u|^4+\dots`$
Since $`\Theta`$ has no term of degree $`<2`$, we find, modulo terms of degree $`\ge3`$,
```math
\partial\bar\partial\log g=4a_{22}+12a_{32}u+12a_{23}\bar u+(36a_{33}-32a_{22}^2)|u|^2+(\dots)u^2+(\dots)\bar u^2,
```
and then the coefficient of $`|u|^2`$ in $`\rho=-g^{-1}\partial\bar\partial\log g`$ is
$`-(36a_{33}-32a_{22}^2)+16a_{22}^2=48a_{22}^2-36a_{33}`$. In dimension 1, $`\Delta=g^{-1}\partial\bar\partial`$ and
$`g(0)=1`$, so $`\Delta\rho(0)=48a_{22}^2-36a_{33}`$ and

```math
b_2=16a_{22}^2-12a_{33}=\tfrac13\Delta\rho ,
```

which is Lu's formula in dimension 1: his term $`|R|^2-4|\mathrm{Ric}|^2+3\rho^2`$ vanishes if $`n=1`$,
since then $`R_{1\bar11\bar1}=\mathrm{Ric}_{1\bar1}=\rho`$ in a unitary frame.

## 3. Expression in terms of the curvature (dimension 1)

In dimension 1, the curvature reduces to $`\rho`$. In a holomorphic coordinate $`u`$ (with $`g=\partial_u\partial_{\bar u}\varphi`$,
$`\partial=\partial_u`$, $`\bar\partial=\partial_{\bar u}`$), we write, for real functions $`f,h`$:
```math
\langle\partial f,\partial h\rangle=g^{-1}\,\partial f\,\bar\partial h,\qquad |\partial f|^2=\langle\partial f,\partial f\rangle,
```
```math
\nabla^2f=\partial^2f-(\partial\log g)\,\partial f\ \ \text{(second covariant derivative of type (2,0))},\qquad
|\nabla^2f|^2_g=g^{-2}\,\nabla^2f\;\overline{\nabla^2f} .
```
These quantities do not depend on the chosen coordinate.

**Theorem 3.1.** In dimension 1, for every Kähler metric:

```math
\begin{aligned}
b_1&=\tfrac12\rho,\\
b_2&=\tfrac13\Delta\rho,\\
b_3&=\tfrac18\Delta^2\rho-\tfrac5{24}\,\rho\,\Delta\rho-\tfrac5{24}|\partial\rho|^2,\\
b_4&=\tfrac1{30}\Delta^3\rho-\tfrac{43}{240}\,\rho\,\Delta^2\rho-\tfrac4{15}(\Delta\rho)^2+\tfrac{29}{240}\,\rho^2\Delta\rho+\tfrac{37}{240}\,\rho\,|\partial\rho|^2\\
&\quad-\tfrac4{15}\big(\langle\partial\rho,\partial\Delta\rho\rangle+\langle\partial\Delta\rho,\partial\rho\rangle\big)-\tfrac7{80}|\nabla^2\rho|_g^2 .
\end{aligned}
```

*Proof (computer-assisted).* Every scalar invariant of weight $`2k`$ (where $`\rho`$ has weight 2 and
each derivative weight 1) evaluates at $`x_0`$, in the coordinates (U.1), to a polynomial in the
$`a_{pq}`$. We compute these polynomials, by a series computation independent of the rest of the program,
for a spanning family of invariants:

| Weight | Invariants |
|---|---|
| 4 | $`\Delta\rho,\ \rho^2`$ |
| 6 | $`\Delta^2\rho,\ \rho\Delta\rho,\ \lvert\partial\rho\rvert^2,\ \rho^3`$ |
| 8 | $`\Delta^3\rho,\ \rho\Delta^2\rho,\ (\Delta\rho)^2,\ \rho^2\Delta\rho,\ \rho\lvert\partial\rho\rvert^2,\ \langle\partial\rho,\partial\Delta\rho\rangle+\text{c.c.},\ \lvert\nabla^2\rho\rvert_g^2,\ \rho^4`$ |

We then write $`B_{1,k}=\sum_jx_jI_j`$ as an identity between polynomials in the $`a_{pq}`$ and identify
the coefficients of each monomial. This yields a linear system with rational coefficients,
solved exactly. For $`k=2,3,4`$, the solution exists, is unique and is the one in the statement. For
$`k=4`$ the system has 9 equations in 8 unknowns: the existence of a solution is therefore a non-trivial check.
Since both sides are universal functions of the metric that agree at every point
in the coordinates (U.1), the identity holds for every metric. $`\square`$

**Independent checks** (files `tests/tests_formel.py` and, for the last row, `tests/tests_numerique_b3_b4.py`):

| What is checked | Independent method | Result |
|---|---|---|
| $`b_1=-2a_{22}`$, $`b_2=16a_{22}^2-12a_{33}`$ ($`n=1`$) | direct proof (§2), and Lu's formula | exact |
| Diagonal terms of $`b_1,b_2,b_3`$ ($`a_{pq}=0`$ if $`p\ne q`$: radial metric) | exact computation of $`P_p(0,0)`$ by the Laplace method | exact |
| Reality of $`b_k`$ | invariance under $`a_{pq}\leftrightarrow a_{qp}`$ | exact |
| ℂP¹ (Fubini–Study, $`\rho`$ constant) | $`b_2=b_3=b_4=0`$, since $`P_p(x,x)=p+1`$ | exact |
| $`b_2,b_3,b_4`$ in terms of $`\rho`$ ($`n=1`$) | exact identification; for $`b_4`$, overdetermined system (9 equations, 8 unknowns), checked only with `python tests/tests_formel.py --complet` (~10 min) | unique solution |
| $`b_1=\rho/2`$ in dimension 2 | Lemma 1.2 | exact |
| $`b_2,b_3,b_4`$ away from the centre of a **non-homogeneous** toric metric on ℂP¹ (where $`\partial\rho\ne0`$) | high-precision numerical extraction from $`P_p(x,x)`$ (§4) | $`b_3`$ to within $`5\cdot10^{-5}`$, $`b_4`$ to within $`0.3\,\%`$ |

## 4. Independent numerical check of $`b_3`$ and $`b_4`$

We compare the formulas of Theorem 3.1 with a **direct numerical** extraction of the Bergman kernel,
which uses neither the Ma–Marinescu algorithm nor the formulas above.

**Method.** On ℂP¹, we take the toric potential $`\varphi=F(\log|z|^2)`$ with
$`F(t)=\log(1+e^t)+\varepsilon\,\sigma(t)^2`$, $`\sigma(t)=e^t/(1+e^t)`$, $`\varepsilon=0.3`$ (a non-homogeneous metric
of area 1). The monomials $`z^k`$ ($`0\le k\le p`$) form an orthogonal basis of $`H^0(\mathbb{CP}^1,\mathcal O(p))`$, so
```math
P_p(x,x)=\sum_{k=0}^p\frac{e^{kt-pF(t)}}{\int_{\mathbb R}e^{ks-pF(s)}F''(s)\,ds},\qquad t=\log|z|^2 .
```
Each integral is computed with 32 significant digits, for $`p=20,30,\dots,160`$, and then
$`P_p-p=\sum_jb_{j+1}p^{-j}`$ is fitted by least squares (degrees 8 to 11; the spread between the
fits gives the uncertainty). The "formula" values are those of Theorem 3.1, where $`\rho`$ and its
derivatives are computed from $`F`$ (in $`t`$: $`\rho=-(\log F'')''/F''`$, $`\Delta f=f''/F''`$,
$`|\partial f|^2=f'^2/F''`$). At the centre, where the variable $`t`$ is singular, the reference is the exact value
given by the Laplace method.

| Point | | $`b_2`$ | $`b_3`$ | $`b_4`$ |
|---|---|---|---|---|
| centre $`z=0`$ | Laplace (exact) | $`3.84`$ | $`-32.592`$ | $`340.7424`$ |
| | numerical | $`3.8399998`$ | $`-32.5919`$ | $`340.7`$ |
| $`\lvert z\rvert=1`$ ($`t=0`$) | formula | $`0.021465065`$ | $`-2.1150257`$ | $`-3.9514`$ |
| | numerical | $`0.02146505\pm10^{-7}`$ | $`-2.11502\pm5\cdot10^{-5}`$ | $`-3.95\pm0.01`$ |
| $`t=0.7`$ | formula | $`-0.80377535`$ | $`-10.31399`$ | $`-30.26`$ |
| | numerical | $`-0.80380\pm4\cdot10^{-5}`$ | $`-10.30\pm0.02`$ | $`-30\pm4`$ |

**Conclusion.** The three formulas are confirmed to the precisions indicated. The test is
discriminating: at $`t=0`$, where $`|\partial\rho|^2\approx0.50`$, changing the coefficient of
$`|\partial\rho|^2`$ in $`b_3`$ by $`\frac1{24}`$ would change $`b_3`$ by $`0.021`$, about 400 times the numerical uncertainty.
For $`b_4`$, the precision achieved ($`0.3\,\%`$ at $`t=0`$, about $`0.01\,\%`$ at the centre) confirms the formula but would not make it possible
to detect an error in the coefficient of a term that is small at that point. (An independent extraction with
30 digits and $`p`$ up to 240 gives $`b_4(t=0)=-3.95141`$, against $`-3.95140`$ for the formula.)

The computation can be reproduced by running `python tests/tests_numerique_b3_b4.py` from the repository folder (about 5 to 25 minutes depending on the machine).

## 5. Using the program

The commands below are typed in a Python window where the package is installed
(see [Installation](Installation.md)). In the results, the name
`a2_3` stands for $`a_{2\bar3}`$ and `a20_02` stands for $`a_{(2,0)\,\overline{(0,2)}}`$ (the name is `a`, then the
exponents of $`u`$, `_`, then those of $`\bar u`$).

`formal_bergman_coefficient(n, k)` (file `formel.py`) builds the potential (U.1) with all the
$`a_{\alpha\bar\beta}`$, $`|\alpha|,|\beta|\ge2`$, $`|\alpha|+|\beta|\le2k+2`$, as parameters (the pairs $`a_{\alpha\bar\beta}`$,
$`a_{\beta\bar\alpha}`$ are declared conjugate), computes the $`\mathcal O_r`$ by (M.11) in the model
$`a_j=2`$ and returns **three** values, which are retrieved with `M, b3, symbols = …`: the model `M`
(which contains these parameters), the polynomial $`B_{n,k}`$, and the list `symbols` of triples
`(name, α, β)`. There is no $`\pi`$ in the result: the normalization (U.1) is Lu's
($`\varphi=|u|^2+\dots`$), not $`\pi|z|^2+\dots`$ as in [Computing b_k](Computing-bk.md).

**Universal coefficients in terms of the $`a_{\alpha\bar\beta}`$** (Theorem 2.1):

```python
from kernelcalculus import formal_bergman_coefficient
M, b3, symbols = formal_bergman_coefficient(1, 3)     # dimension 1, k = 3
print(b3)
```

```
-176*a2_2^3 + 240*a2_2*a3_3 + 204*a2_3*a3_2 - 72*a4_4
```

In dimension 2:

```python
M, b1, symbols = formal_bergman_coefficient(2, 1)
print(b1)
```

```
-2*a02_02 - a11_11 - 2*a20_20
```

that is, $`b_1=-2a_{20\bar{20}}-a_{11\bar{11}}-2a_{02\bar{02}}=\rho/2`$ by Lemma 1.2.

**Expression in terms of $`\rho`$** (Theorem 3.1):

```python
from kernelcalculus import formal_bergman_coefficient
from kernelcalculus.invariants_dim1 import identifier, formel_vers_sympy
M, b3, symbols = formal_bergman_coefficient(1, 3)
values, remainder, free = identifier(3, formel_vers_sympy(M, b3))
print(values)
print(remainder)
```

```
{'Δ²ρ': 1/8, 'ρ Δρ': -5/24, '|∂ρ|²': -5/24, 'ρ³': 0}
0
```

`formel_vers_sympy` (French name: "formal to SymPy") converts the flint polynomial into a SymPy expression; `identifier(k, b)`
(French name, file `invariants_dim1.py`, requires SymPy) computes the invariants of weight $`2k`$ of the table
above in the coordinates (U.1), solves the linear system and returns three values: the
dictionary `{invariant name: coefficient}`, the remainder $`b-\sum_jx_jI_j`$ (zero if the identification
is exact), and the list of undetermined unknowns (empty if the solution is unique; free unknowns
are set to 0). If the system has no solution (incomplete list of invariants), the
function returns only **two** values, `None` and the discrepancy $`b-\sum_jx_jI_j`$: the line
`values, remainder, free = identifier(...)` then fails with a `ValueError` ("not enough values to
unpack").
A zero remainder means that the identification is exact. For $`k=4`$, replace `3` by `4`
(about 10 minutes: it is the computation of the invariants by series that takes time).

**Computing time for $`B_{n,k}`$** (function `formal_bergman_coefficient`, symbolic coefficients; not to be confused with the times on the page [Computing b_k](Computing-bk.md), which concern a given potential): $`n=1`$: $`b_4`$ in 0.4 s, $`b_5`$ in 3 s; $`n=2`$: $`b_1`$, $`b_2`$ in
a few seconds.

## 6. Outlook

- **Dimension $`n\ge2`$.** Theorem 2.1 gives $`B_{n,k}`$ in terms of the coefficients of the potential. The
  expression in terms of curvature invariants, in any dimension, is done (experimentally, by another method:
  the graphs of H. Xu) on the page [General formulas](General-formulas.md); in Lu's normalization,
  `bergman_general(3, style="Lu")` contains $`\frac18\Delta^2\rho`$, and $`b_3`$ agrees exactly with the formula of
  Engliš (page General formulas, §3).
