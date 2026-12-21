# Auxiliary bundle $`E`$

This page deals with the Bergman kernel of $`L^p\otimes E`$, where $`(E,h^E)`$ is a Hermitian holomorphic
vector bundle of rank $`q`$ (the *auxiliary* or *twisting* bundle). The coefficients $`b_k(x)`$ are then endomorphisms
of the fibre $`E_x`$, that is, $`q\times q`$ matrices in a frame. The method is the same as for $`E`$ trivial: only the
rescaled operator changes (§2), and its coefficients become matrices.

The notation is that of [Mathematics](Mathematics.md); as on the page
[Universal formulas](Universal-formulas.md), we also write $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$
(Z. Lu's normalization, $`g=2\pi g^{TX}`$) and $`\rho=r^X/4\pi`$. §1–3 are mathematics; the commands are all in §4,
which can be skipped by a reader interested only in the mathematics.

---

## 1. Statement of the problem

Let $`P_p(x,x')`$ be the kernel of the orthogonal projection onto $`H^0(X,L^p\otimes E)`$ (with respect to
$`dv_X=\omega^n/n!`$). On the diagonal, $`P_p(x,x)\in\mathop{\mathrm{End}}(E_x)`$ and (Theorem 4.1.2)
```math
P_p(x,x)=\sum_{r\ge0}b_r(x)\,p^{n-r},\qquad b_0=\mathrm{Id}_E,\qquad b_1=\frac{r^X}{8\pi}\,\mathrm{Id}_E+\frac{\sqrt{-1}}{2\pi}\Lambda_\omega(R^E). \tag{F.1}
```
With $`g=\partial\bar\partial\varphi`$, $`\frac{\sqrt{-1}}{2\pi}\Lambda_\omega(R^E)=g^{\bar ji}R^E_{i\bar j}`$ where $`R^E=R^E_{i\bar j}\,dz_i\wedge d\bar z_j`$, so
$`b_1=\frac\rho2\,\mathrm{Id}_E+g^{\bar ji}R^E_{i\bar j}`$.

**Data.** Let $`(e_1,\dots,e_q)`$ be a holomorphic frame of $`E`$ near $`x_0`$ and
$`H_E=(h^E(e_l,e_k))_{k,l}`$ its Gram matrix (Hermitian positive definite). Replacing
$`e`$ by $`e\,H_E(x_0)^{-1/2}`$ if necessary (a constant change of frame), we assume $`H_E(x_0)=I`$: the frame
$`e(x_0)`$ is orthonormal, and the $`b_r(x_0)`$ are written in this frame.

## 2. The rescaled operator

**Lemma 2.1.** In the holomorphic frame, the Chern connection of $`E`$ is
$`\nabla_i=\partial_i+H_E^{-1}\partial_iH_E`$, $`\nabla_{\bar j}=\partial_{\bar j}`$. Set $`A=H_E^{-1/2}`$ (the Hermitian positive definite
square root of $`H_E^{-1}`$; it exists everywhere, and near $`x_0`$, where $`H_E(x_0)=I`$, it is given by the
binomial series). In the unitary frame $`e\,A`$, that is, for
$`f=Au`$, we have $`f^*H_Ef=u^*u`$ and
```math
\nabla_i=\partial_i+U_i,\qquad \nabla_{\bar j}=\partial_{\bar j}+V_j,\qquad U_i=-(\partial_iA)A^{-1},\quad V_j=A^{-1}\partial_{\bar j}A,
```
with $`V_j^*=-U_j`$.

*Proof.* For a holomorphic section $`s=e f`$, $`|s|^2=f^*H_Ef`$ and $`\partial|s|^2=f^*(\partial H_E)f+f^*H_E\,\partial f`$;
the Chern connection is the unique connection compatible with $`h^E`$ whose $`(0,1)`$ part is $`\bar\partial`$,
hence $`\nabla^{1,0}f=\partial f+H_E^{-1}(\partial H_E)f`$. For $`f=Au`$:
$`A^{-1}\nabla_i(Au)=\partial_iu+\big(A^{-1}\partial_iA+A^{-1}H_E^{-1}(\partial_iH_E)A\big)u`$. With $`H_E=A^{-2}`$,
$`\partial_i(A^{-2})=-A^{-1}(\partial_iA)A^{-2}-A^{-2}(\partial_iA)A^{-1}`$, so
$`A^{-1}H_E^{-1}(\partial_iH_E)A=-(\partial_iA)A^{-1}-A^{-1}\partial_iA`$ and $`U_i=-(\partial_iA)A^{-1}`$. Likewise
$`A^{-1}\partial_{\bar j}(Au)=\partial_{\bar j}u+A^{-1}(\partial_{\bar j}A)u`$. Finally $`A`$ is Hermitian, so
$`V_j^*=(\partial_{\bar j}A)^*A^{-1}=(\partial_jA)A^{-1}=-U_j`$. $`\square`$

**Proposition 2.2.** With the notation of Proposition 7.1 of [Mathematics](Mathematics.md)
(the operator under study is $`2\square_p=D_p^2`$ on the sections of $`L^p\otimes E`$, in the unitary frame
$`e^{p\varphi/2}e_L^{\otimes p}\otimes e\,A`$)
($`C`$, $`\psi_t`$, $`\ell`$), write $`A^{(t)}(Z)=A(tZ)`$ and
$`U^{(t)}_i=-(\partial_{Z_i}A^{(t)})(A^{(t)})^{-1}`$, $`V^{(t)}_j=(A^{(t)})^{-1}\partial_{\bar Z_j}A^{(t)}`$ (so that
$`U^{(t)}_i(Z)=t\,U_i(tZ)`$). On $`L^p\otimes E`$, the rescaled operator is
```math
\mathcal L_t=\sum_{i,j=1}^nC_{ij}\,\big(b_i+\partial_{z_i}(\psi_t+\ell)-2U^{(t)}_i\big)\big(b_j^++\partial_{\bar z_j}(\psi_t-\ell)+2V^{(t)}_j\big). \tag{F.2}
```
It is formally self-adjoint, $`\mathcal L_0=\mathcal L\otimes\mathrm{Id}`$, and its coefficients $`\mathcal O_r`$ are
differential operators with **matrix-valued** polynomial coefficients.

*Proof.* Same computation as for Proposition 7.1, with $`\nabla_i`$ and $`\nabla_{\bar j}`$ from Lemma 2.1:
$`t\big(\partial_{x_i}-\frac p2\partial_{x_i}\varphi+U_i(x)\big)=-\frac12\big(b_i+\partial_i\psi_t-2U^{(t)}_i\big)`$ and
$`t\big(\partial_{\bar x_j}+\frac p2\partial_{\bar x_j}\varphi+V_j(x)\big)=\frac12\big(b_j^++\partial_{\bar j}\psi_t+2V^{(t)}_j\big)`$ at the point $`x=tZ`$.
Conjugation by $`\kappa^{1/2}`$ (a scalar) gives the terms in $`\ell`$. Formal self-adjointness comes from the facts that
$`2\square_p`$ is self-adjoint, the frame $`e\,A`$ is unitary, and conjugation by $`\kappa^{1/2}`$ turns $`dv_X`$ into the
Lebesgue measure; the identity $`V_j^*=-U_j`$ is its local expression (and the program checks that
the order 0 term is indeed $`\mathcal L\otimes\mathrm{Id}`$). $`\square`$

**Remark 2.3.** Proposition 6.1 (projector via the eigenspace) does not use the
commutativity of the coefficients: it remains true word for word for matrix-valued $`\mathcal O_r`$, provided
the order of products is respected. One obtains $`F_r=J_rP`$ with $`J_r`$ a $`q\times q`$ matrix of
polynomials, and, as in Proposition 7.2 (sketched), $`b_k(x_0)=J_{2k}(0,0)`$ in the frame $`e(x_0)`$.

## 3. Checks

| What is checked | Independent method | Result |
|---|---|---|
| trivial $`E`$ of rank 2 | $`b_k(E)=b_k\,\mathrm{Id}`$ | exact, $`k\le2`$ |
| $`E=L^m`$, $`m`$ **symbolic**, non-radial metric, $`n=1,2`$ | $`H^0(L^p\otimes L^m)=H^0(L^{p+m})`$, hence $`b_k(E)=\sum_j\binom{n-j}{k-j}m^{k-j}b_j`$ | exact, $`k\le3`$ ($`n=1`$), $`k\le2`$ ($`n=2`$) |
| $`L\oplus L^{-2}`$ in a non-adapted holomorphic frame $`e\,B(z)`$ ($`h^E`$ not diagonal) | independence of the frame: $`b_k=\mathop{\mathrm{diag}}(b_k(L),b_k(L^{-2}))`$ | exact, $`k\le2`$ |
| $`E=T^{1,0}\mathbb{CP}^2`$ (non-abelian), $`L=\mathcal O(1)`$ | Euler sequence: $`P_p=(p+2)(p+4)\,\mathrm{Id}`$ | exact: $`b_1=6\,\mathrm{Id}`$, $`b_2=8\,\mathrm{Id}`$ |
| generic complex $`h^E`$, generic holomorphic frame $`e\,B(z)`$ | independence of the frame; Hermitian symmetry | exact, $`k\le2`$ |
| (F.1) for Hermitian $`h^E`$ with complex coefficients, $`n=1,2`$ | $`R^E_{i\bar j}=-\partial_{\bar j}(H_E^{-1}\partial_iH_E)(x_0)`$ computed with SymPy | exact |

File: `tests/tests_fibre.py` (about 10 seconds). The case $`E=L^m`$ with symbolic $`m`$ involves the
connection of $`E`$ at all orders; the case $`T^{1,0}\mathbb{CP}^2`$ checks $`b_2`$ for a non-abelian bundle. The
program has also been compared, for non-abelian $`E`$, with the formulas for $`b_{1,F}`$ and $`C_1(F,G)`$ of the paper
(page [Toeplitz](Toeplitz.md)).

## 4. Program

The metric of $`E`$ is given by its Gram matrix $`H_E`$ in a holomorphic frame, through its Taylor expansion at $`x_0`$,
with $`H_E(x_0)=I`$. Example:
$`E=L^m\oplus L`$ on ℂP¹, written in the holomorphic frame $`e'=e\,B`$, $`B=\begin{pmatrix}1&z\\0&1\end{pmatrix}`$; then
$`H_E=B^*\mathop{\mathrm{diag}}(e^{-m\varphi},e^{-\varphi})B`$, which is not diagonal. Since
$`P_p(x,x)=\mathop{\mathrm{diag}}(p+m+1,\ p+2)`$, we must find $`b_1=\mathop{\mathrm{diag}}(1+m,2)`$ and $`b_2=0`$
(see also [Examples](Examples.md), Example 9).

### 4.1 In SageMath

`Kahler(phi, HE=…)` takes $`H_E`$ as a Sage matrix (or a list of rows); for a bundle of rank 1, $`H_E`$ is a single
expression. The Taylor expansions are computed by the program, and the parameter $`m`$ is recognized automatically.

```python
from kernelcalculus.sagemath import *
z, zb = coordinates()
m = var('m')
phi = log(1 + pi*z*zb)                                            # ℂP¹
B, Bstar = matrix([[1, z], [0, 1]]), matrix([[1, 0], [zb, 1]])    # B and B* (z̄ is written zb)
HE = Bstar * diagonal_matrix([exp(-m*phi), exp(-phi)]) * B
Kahler(phi, HE=HE).bergman(2)
```

Output (as text; with `%display latex` the matrices are typeset):

```
P_p(x0,x0) = [[1, 0], [0, 1]]·p + [[m + 1, 0], [0, 2]] + O(p^-2)
```

The zero coefficient $`b_2`$ is not displayed (`Kahler(phi, HE=HE).bergman(2)[2]` is the zero matrix). Note that
$`B^*`$ is written by hand with `zb`: Sage's `B.conjugate_transpose()` would write $`\bar z`$ as `conjugate(z1)`, which the
program does not identify with `zb1` (the check that $`H_E`$ is Hermitian then fails).

For a line bundle $`E=L^m`$ (rank 1), `Kahler(phi, HE=exp(-m*phi)).bergman(3)` displays
`P_p(x0,x0) = p + m + 1 + O(p^-3)`: indeed $`H^0(L^p\otimes L^m)=H^0(L^{p+m})`$, so $`P_p(x,x)=p+m+1`$.

### 4.2 In plain Python

Without SageMath, $`H_E`$ is a **list of lists** of polynomials in $`z,\bar z`$, and the Taylor expansions are written
by hand. The same example:

```python
from kernelcalculus import kahler_model, KahlerExpansion
M = kahler_model(1, parameters=["m"])
z, zb, pi, m = M.z[0], M.zb[0], M.pi, M.par["m"]
s = pi * z * zb
psi = -s**2/2 + s**3/3 - s**4/4
phi = s + psi
def truncated_exp(x, N):                  # Σ_{j≤N} x^j / j!
    term, total = M.one, M.one
    for j in range(1, N + 1):
        term = term * x / j
        total = total + term
    return total
def max_degree(p, d):                     # keeps the monomials of degree ≤ d in (z, z̄)
    # in dimension 1, e[0] and e[1] are the exponents of z and z̄ (order of the variables: see Architecture)
    return M.ctx.from_dict({e: c for e, c in p.to_dict().items() if e[0] + e[1] <= d})
# degree 6: more than enough (b_2 only uses h^E up to degree 4)
h1 = max_degree(truncated_exp(-m * phi, 6), 6)     # metric of L^m:      e^{-mφ}
h2 = max_degree(truncated_exp(-phi, 6), 6)         # metric of L  :      e^{-φ}
# non-adapted holomorphic frame  e' = e·B,  B = [[1, z], [0, 1]]:  H' = B* diag(h1, h2) B
HE = [[h1, max_degree(z * h1, 6)],
      [max_degree(zb * h1, 6), max_degree(z * zb * h1 + h2, 6)]]
X = KahlerExpansion(M, psi, HE=HE)
print(X.bergman(1))
print(X.bergman(2))
```

Output:

```
[[m + 1, 0], [0, 2]]
[[0, 0], [0, 0]]
```

**Reading the code.** `truncated_exp` and `max_degree` are two small functions defined in the script
itself (`def`): the first computes the Taylor polynomial of the exponential (sum of the $`x^j/j!`$
for $`j\le N`$, with exact divisions `x / j`), the second removes the monomials of degree $`>d`$ in
$`(z,\bar z)`$. It uses the representation of a polynomial as a dictionary
`{exponents: coefficient}` (`p.to_dict()`, then `M.ctx.from_dict(...)` to rebuild a polynomial)
and a dictionary comprehension with a filter (`if e[0] + e[1] <= d`): see
[Python basics](Python-basics.md), §5, §6 and §11. `HE` is a list of two lists (the two
rows of the matrix). The result is a $`2\times2`$ matrix, displayed as a list of lists;
`to_sympy(M, X.bergman(1))` converts it into a SymPy matrix.

**Required degrees.** For $`b_k`$, one needs $`\psi`$ up to degree $`2k+2`$ and $`H_E`$ up to degree $`2k`$ (terms
of higher degree play no role). In SageMath this is handled automatically.

### 4.3 What the program does

The program checks that `HE` is Hermitian (`conj(H[k][l]) = H[l][k]`) and that $`H_E(x_0)=I`$; otherwise
it stops with a `ValueError` saying so.

Then (`kernelcalculus/fibre.py` (bundle), `kernelcalculus/matrices.py`):
1. it computes $`A=H_E^{-1/2}`$ and $`A^{-1}=H_E^{1/2}`$ by the binomial series
   $`(I+D)^{x}=\sum_j\binom xjD^j`$ ($`D=H_E-I`$ vanishes at $`x_0`$, so the series is finite at the required order);
2. it forms $`U_i`$, $`V_j`$, and then expands (F.2): each factor is a "graded operator"
   $`\sum t^r\,A_{r,\text{word}}\cdot\text{word}`$, with matrix coefficients $`A`$, and the product concatenates the words
   and multiplies the matrices **in order**;
3. it applies the recursion of Proposition 6.1 to matrix-valued kernels: each entry is a
   scalar kernel, and $`\mathcal K[A,B]_{ij}=\sum_k\mathcal K[A_{ik},B_{kj}]`$.

| Step | Function (internal, French names) |
|---|---|
| Hermitian check of $`H_E`$ | `fibre.verifier_hermitienne` |
| $`A=H_E^{-1/2}`$, $`A^{-1}`$ (with $`H_E(tZ)`$: each monomial of degree $`d`$ receives $`t^d`$) | `fibre.racines_HE` (and `fibre.avec_t`) |
| $`U_i^{(t)}`$, $`V_j^{(t)}`$, then the $`\mathcal O_r`$ of (F.2), in the form `{r: {word: matrix}}` | `fibre.operateurs_fibre` |
| matrix-valued $`J_0,\dots,J_R`$ (Proposition 6.1, the order of products is respected) | `matrices.calculer_tous_J_mat` |
| the whole pipeline, and the cache of the $`J_r`$ | `KahlerExpansion` (`developpement.py`) |

As for trivial $`E`$, everything is computed in the internal model without $`\pi`$ ($`u=\sqrt\pi\,z`$, $`a_j=2`$:
see [Computing b_k](Computing-bk.md), §4).

**Computing time** ($`n=1`$, rank 2, arbitrary potential and $`h^E`$): $`b_1`$ 0.01 s, $`b_2`$ 0.1 s,
$`b_3`$ 0.8 s.
