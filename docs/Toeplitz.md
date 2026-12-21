# Berezin–Toeplitz operators

Berezin–Toeplitz quantization associates with a function $`f`$ on $`X`$ (the *symbol*) the operator
$`T_{f,p}=P_p\,f\,P_p`$ on the holomorphic sections of $`L^p`$: multiply by $`f`$, then project back. As $`p\to\infty`$ these
operators behave like functions, with corrections in powers of $`1/p`$: their kernel on the diagonal has
coefficients $`b_{k,f}`$, and the product $`T_{f,p}T_{g,p}`$ is again a Toeplitz operator, with symbol
$`\sum_kp^{-k}C_k(f,g)`$ (a star product). The program returns, at a point $`x_0`$, the numbers $`b_{k,f}(x_0)`$,
$`b_{k,f,g}(x_0)`$ and the Taylor expansions of the functions $`C_k(f,g)`$ at $`x_0`$.

How to read this page: §1 states the expansions, §4 gives the first coefficients in closed form, §2–§3 explain how the
program computes them (with proofs), §5 lists the checks and §6 the commands. In SageMath, the same computations are
done with `X.T(f)` ([Using the program in SageMath](Using-SageMath.md), §3.5–3.7).

References: X. Ma, G. Marinescu, *Holomorphic Morse inequalities and Bergman kernels* (2007), §7.2;
X. Ma, G. Marinescu, *Berezin–Toeplitz quantization on Kähler manifolds*, J. reine angew. Math. 662
(2012), arXiv:1009.4405 (cited below as "[MM12]"). Notation: [Mathematics](Mathematics.md);
$`g=\partial\bar\partial\varphi`$ and $`\rho=r^X/4\pi`$ as in [Universal formulas](Universal-formulas.md);
the possible bundle $`E`$ as in [Bundle E](Bundle-E.md).

---

## 1. Statements

For $`f\in\mathscr C^\infty(X,\mathop{\mathrm{End}}(E))`$, the Toeplitz operator is $`T_{f,p}=P_p\,f\,P_p`$. By [MM12,
Theorems 0.1–0.3],
```math
T_{f,p}(x,x)=\sum_{r\ge0}b_{r,f}(x)\,p^{n-r},\qquad (T_{f,p}T_{g,p})(x,x)=\sum_{r\ge0}b_{r,f,g}(x)\,p^{n-r}, \tag{T.1}
```
```math
T_{f,p}\,T_{g,p}=\sum_{r\ge0}p^{-r}\,T_{C_r(f,g),p}+O(p^{-\infty}), \tag{T.2}
```
where the $`C_r`$ are bidifferential operators, $`C_0(f,g)=fg`$. The program computes, at a point
$`x_0`$, the values $`b_{r,f}(x_0)`$, $`b_{r,f,g}(x_0)`$ and the **Taylor expansion** of $`C_r(f,g)`$ at $`x_0`$.

## 2. The kernel of $`T_{f,p}`$

We use the setting of Proposition 7.2: holomorphic coordinates centred at $`x_0`$, a unitary frame,
$`F_r=J_rP`$ the coefficients of the rescaled Bergman kernel (matrices if $`E`$ is non-trivial). Let
$`f(tZ)=\sum_kt^kf_k(Z)`$ be the Taylor expansion of the symbol ($`f_k`$ homogeneous of degree $`k`$), written in
the unitary frame of $`E`$.

**Assumption 2.0** (off-diagonal version of Proposition 7.2; like it, only sketched: it is
the adaptation of Theorems 4.1.21 and 4.1.24 of the book to the holomorphic chart and the unitary frame used
here). For every $`k`$, uniformly for $`|Z|,|Z'|\le\varepsilon`$,
```math
p^{-n}\kappa^{1/2}(Z)P_p(Z,Z')\kappa^{1/2}(Z')=\sum_{r=0}^{k}(J_rP)(\sqrt pZ,\sqrt pZ')\,p^{-r/2}+O\big(p^{-(k+1)/2}\big)\,(1+\sqrt p|Z|+\sqrt p|Z'|)^{M}e^{-c\sqrt p|Z-Z'|}.
```
The $`J_r`$ are polynomials with the parity of $`r`$: $`J_r(-Z,-Z')=(-1)^rJ_r(Z,Z')`$.

**Frame of $`L`$.** Off the diagonal, the kernel depends on the frame. The unitary frame is
$`e^{p\varphi/2}e_L^{\otimes p}`$, where $`e_L`$ is the holomorphic frame with $`|e_L|^2=e^{-\varphi}`$; it is not
the frame of the book (parallel transport along radial lines, in geodesic coordinates). The program
first removes from $`\psi`$ its pluriharmonic part $`h+\bar h`$ ($`h`$ holomorphic, without constant term),
which amounts to the frame $`e^\circ=e^{h}e_L`$ of the potential $`\varphi^\circ=\varphi-h-\bar h`$: the
$`J_r`$ and $`Q_r`$ of `bergman_rescale`, `toeplitz_rescale` refer to that frame. The values on the
diagonal and the $`C_k`$ do not depend on it (a change of unitary frame $`e^{\sqrt{-1}\theta}`$ conjugates every
$`T_{f,p}`$ by the same multiplication). In the frame of $`\varphi`$, the rescaled kernel is multiplied by
```math
\exp\Big(\tfrac12\sum_dp^{1-d/2}\big[h_d(Z)-\bar h_d(\bar Z)-h_d(Z')+\bar h_d(\bar Z')\big]\Big)
```
($`h_d`$ the homogeneous part of degree $`d`$). For $`d\ge3`$ this is a series in $`p^{-1/2}`$, and the SageMath
interface (`X.bergman_rescaled`, `T(f).kernel_rescaled`) applies it, so that its results refer to
the frame of $`\varphi`$ as typed; a pluriharmonic part of degree 1 or 2 gives no expansion of this
form, and the interface refuses it there.
Assumption 2.0, in this frame and for a non-radial metric, has been checked exactly on ℂP¹ in the
coordinate $`u=z+z^2/3`$ (so that $`\varphi`$ contains $`z^2\bar z`$, $`z\bar z^2`$…): $`J_0,\dots,J_4`$ agree with the expansion of
the exact kernel $`(p+1)(1+\pi u(z)\overline{u(w)})^p`$ (file `tests/tests_toeplitz.py`, part I).

**Proposition 2.1** ([book, (7.2.15)–(7.2.16)]). The kernel of $`T_{f,p}`$ has the expansion
$`p^{-n}\kappa^{1/2}(Z)\,T_{f,p}(Z,Z')\,\kappa^{1/2}(Z')\simeq\sum_r(Q_r(f)P)(\sqrt pZ,\sqrt pZ')\,p^{-r/2}`$, with
```math
Q_r(f)=\sum_{a+b+k=r}\mathcal K\big[J_a,\ f_k\,J_b\big], \tag{T.3}
```
where $`f_k\,J_b`$ denotes the polynomial $`(Z,Z')\mapsto f_k(Z)\,J_b(Z,Z')`$. In particular $`b_{r,f}(x_0)=Q_{2r}(f)(0,0)`$.

*Proof.* The kernel of $`P_pfP_p`$ is $`\int P_p(Z,U)f(U)P_p(U,Z')\,dv_X(U)`$. We write
$`dv_X=\kappa\,dU`$ and $`P_p(Z,U)=\kappa^{-1/2}(Z)\,\widetilde P_p(Z,U)\,\kappa^{-1/2}(U)`$, where $`\widetilde P_p`$ has the
expansion of Assumption 2.0: the factors $`\kappa^{-1/2}(U)`$ cancel with $`\kappa(U)`$ (the part
$`|U|\ge\varepsilon`$ of the integral is $`O(p^{-\infty})`$ by the exponential decay). We set $`U=W/\sqrt p`$,
expand $`f(W/\sqrt p)=\sum_kp^{-k/2}f_k(W)`$ and recognize the composition (M.7). Finally, $`\mathcal K`$ preserves
parity and $`f_k`$ has the parity of $`k`$, so $`Q_r(-Z,-Z')=(-1)^rQ_r(Z,Z')`$: for odd $`r`$, $`Q_r(0,0)=0`$. $`\square`$

**Corollary 2.2.** $`(T_{f,p}T_{g,p})`$ has the analogous expansion with
$`Q_r(f,g)=\sum_{a+b=r}\mathcal K[Q_a(f),Q_b(g)]`$, and $`b_{r,f,g}(x_0)=Q_{2r}(f,g)(0,0)`$.

## 3. Computing the $`C_r(f,g)`$

[MM12] obtains $`C_r`$ by induction from the $`b_{r,f,g}`$ and the $`b_{s,h}`$, which requires
knowing the $`C_j`$ ($`j<r`$) as **functions** near $`x_0`$. Here we proceed differently: we
compare the kernels **off the diagonal**, which directly gives the Taylor expansion of
$`C_r`$ at $`x_0`$.

**Lemma 3.1** (Wick formula). For $`h\in\mathbb C[z,\bar z]`$, $`\mathcal K[1,h]`$ depends only on $`(z,\bar w)`$ and
```math
\mathcal K[1,h](z,\bar w)=\Big(e^{\,\mathcal D}h\Big)\Big|_{\bar z\to\bar w},\qquad \mathcal D=\sum_is_i\,\partial_{z_i}\partial_{\bar z_i},\quad s_i=\frac2{a_i}.
```
The map $`h\mapsto\mathcal K[1,h]`$ is therefore a bijection from $`\mathbb C[z,\bar z]`$ onto $`\mathbb C[z,\bar w]`$, with inverse
$`R\mapsto e^{-\mathcal D}\big(R|_{\bar w\to\bar z}\big)`$ (a finite series).

*Proof.* $`P\circ(hP)(Z,Z')=\int P(Z,U)h(U)P(U,Z')\,dU`$. By (M.3),
$`P(Z,U)P(U,Z')/P(Z,Z')=\prod_i\frac{a_i}{2\pi}\exp\big(-\frac{a_i}2(u_i-z_i)(\bar u_i-\bar w_i)\big)`$ (an algebraic identity, to be
checked by expanding). For the generating function $`h=e^{\lambda\cdot u+\mu\cdot\bar u}`$, a complex change of
variables (legitimate by holomorphy in $`z`$ and in $`\bar w`$, then extension from $`\bar w=\bar z`$,
where it is a genuine Gaussian) gives $`\exp\big(\lambda\cdot z+\mu\cdot\bar w+\sum_is_i\lambda_i\mu_i\big)`$. Identifying the
coefficients of $`\lambda^\alpha\mu^\beta`$:
$`P\circ(u^\alpha\bar u^\beta P)=\prod_i\sum_k\binom{\alpha_i}k\binom{\beta_i}kk!\,s_i^kz_i^{\alpha_i-k}\bar w_i^{\beta_i-k}\cdot P`$, which is
$`e^{\mathcal D}(z^\alpha\bar z^\beta)`$ evaluated at $`\bar z=\bar w`$. $`\square`$

(This is also the formula that `compose` now uses for the "centre" $`P\circ(z^\alpha\bar z^\beta P)`$;
it is compared with the former computation through the normal form in `tests_couche1.py`.)

**Proposition 3.2.** Write $`C_j(f,g)(tZ)=\sum_mt^m(C_j)_m(Z)`$. For every $`r`$,
```math
Q_r(f,g)=\sum_{j\ge0}\ \sum_{a+b+m=r-2j}\mathcal K\big[J_a,\ (C_j)_m\,J_b\big]. \tag{T.4}
```
Consequently, if $`R_r`$ denotes $`Q_r(f,g)`$ minus all the terms of (T.4) except those with $`j\ge1`$,
$`a=b=0`$ and $`m=r-2j`$, then $`R_r\in\mathbb C[z,\bar w]`$ and
```math
H_r:=e^{-\mathcal D}\big(R_r|_{\bar w\to\bar z}\big)=\sum_{j\ge1}(C_j)_{r-2j} ;
```
the homogeneous part of degree $`r-2j`$ of $`H_r`$ is $`(C_j)_{r-2j}`$.

*Proof.* By (T.2), $`\mathcal R_N:=T_{f,p}T_{g,p}-\sum_{j\le N}p^{-j}T_{C_j,p}`$ has norm $`O(p^{-N-1})`$. Since
$`\mathcal R_N=P_p\mathcal R_NP_p`$, its kernel satisfies $`|\mathcal R_N(x,y)|\le\lVert\mathcal R_N\rVert\,\lVert P_p(x,x)\rVert^{1/2}\lVert P_p(y,y)\rVert^{1/2}=O(p^{n-N-1})`$.
Both sides have kernel expansions of the type of Proposition 2.1; fixing
$`W=\sqrt pZ`$, $`W'=\sqrt pZ'`$ and letting $`p\to\infty`$, we see that their coefficients (polynomials in $`W,W'`$)
agree up to order $`p^{-(2N+1)/2}`$. The kernel of $`p^{-j}T_{C_j,p}`$ contributes at order $`p^{-r/2}`$ through $`Q_{r-2j}(C_j)`$, which gives
(T.4) by (T.3). In (T.4), the terms with $`(a,b)\ne(0,0)`$ only involve $`(C_j)_m`$ with
$`m<r-2j`$, already known at order $`r`$ (induction on $`r`$); the terms $`j=0`$ are known ($`C_0=fg`$).
What remains is $`\sum_{j\ge1}\mathcal K[1,(C_j)_{r-2j}]=\mathcal K[1,H_r]`$, and we conclude by Lemma 3.1. The
$`(C_j)_{r-2j}`$, $`j\ge1`$, have pairwise distinct degrees. $`\square`$

**Remark 3.3.** At each order, the program **checks** that $`R_r`$ depends neither on $`\bar z`$ nor on $`w`$, and
that $`H_r`$ only has parts of degrees $`r-2,r-4,\dots`$: an error in the $`J_r`$ or in the symbols
would be detected.

## 4. First coefficients

In the flat case ($`\psi=0`$) we recover the Bargmann–Fock space. With $`D=\sum_i\partial_{z_i}\partial_{\bar z_i}`$ (so that
$`\frac1\pi D`$ is the operator $`\mathcal D`$ of Lemma 3.1 for $`a_i=2\pi`$), at $`x_0`$:
$`b_{k,f}=\frac1{\pi^kk!}D^kf`$ and $`C_k(f,g)=\sum_{|\alpha|=k}\frac{(-1)^k}{\pi^k\alpha!}\,\partial_z^\alpha f\,\partial_{\bar z}^\alpha g`$.
For an arbitrary metric, with $`g=\partial\bar\partial\varphi`$ and $`\Delta f=g^{\bar ji}\partial_i\partial_{\bar j}f`$:
```math
b_{1,f}=\frac\rho2\,f+\Delta f,\qquad C_1(f,g)=-g^{\bar ji}\,\partial_if\,\partial_{\bar j}g, \tag{T.5}
```
which is [MM12, Theorems 0.1 and 0.3] ($`\Delta_{MM}=-4\pi\Delta`$, $`\frac{r^X}{8\pi}=\frac\rho2`$). In dimension 1,
```math
C_2(f,g)=\frac1{2g^2}\,\nabla^2f\ \overline{\nabla}{}^2g+\frac\rho g\,\partial f\,\bar\partial g,\qquad \nabla^2f=\partial^2f-(\partial\log g)\,\partial f, \tag{T.6}
```
which corresponds to the formula for $`C_2`$ in [MM12, Theorem 0.3] (with $`E`$ trivial), the pairing
$`\langle\cdot,\cdot\rangle_\omega`$ being extended $`\mathbb C`$-bilinearly to forms. For an arbitrary bundle $`E`$ and
matrix-valued symbols, at $`x_0`$ and in the holomorphic frame of $`E`$ (where $`H_E(x_0)=I`$), with
$`\theta_i=H_E^{-1}\partial_iH_E`$ and $`\Lambda R^E=g^{\bar ji}R^E_{i\bar j}`$:
```math
b_{1,F}=\frac\rho2F+F\,\Lambda R^E+g^{\bar ji}\big(\partial_i\partial_{\bar j}F+[\theta_i,\partial_{\bar j}F]\big),\qquad
C_1(F,G)=-g^{\bar ji}\big(\partial_iF+[\theta_i,F]\big)\,\partial_{\bar j}G. \tag{T.7}
```
(T.7) is a rewriting of the formulas of [MM12, Theorems 0.1 and 0.3] in this frame (in particular,
$`\partial_iF+[\theta_i,F]`$ is the covariant derivative $`\nabla_iF`$ of the endomorphism $`F`$); the rewriting of $`b_{1,F}`$
is not detailed here. Formulas (T.5)–(T.7) are checked by the program, against an
independent computation done with SymPy (see §5).

## 5. Checks

| What is checked | Independent method | Result |
|---|---|---|
| Flat case, $`n=1,2`$ | Bargmann–Fock formulas (§4) | exact: $`b_{k,f}`$ ($`k\le3`$), degree-2 jets of $`C_k`$ ($`k\le3`$) |
| Radial metric with **symbolic** coefficients, at the centre, $`f,g`$ non-radial | exact computation in the orthogonal basis $`(z^k)`$: $`T_{f,p}(0,0)=\langle f,1\rangle/\lVert1\rVert^4`$, $`(T_fT_g)(0,0)=\sum_k\langle g,z^k\rangle\langle fz^k,1\rangle/(\lVert1\rVert^4\lVert z^k\rVert^2)`$, then Watson's lemma | exact: $`b_{k,f}`$, $`b_{k,f,g}`$ ($`k\le2`$), and $`\sum_jp^{-j}T_{C_j}(0,0)=(T_fT_g)(0,0)`$ up to $`p^{-2}`$ |
| (T.5), non-radial metric, $`n=1,2`$ | SymPy from the potential | exact (in dimension 1: degree-2 jet of $`C_1`$) |
| (T.6), $`n=1`$ | SymPy | exact |
| $`E=L^m`$, $`m`$ symbolic ($`n=1`$) | $`T^{L^m}_{f,p}=T_{f,p+m}`$: $`b_{k,f}(E)=\sum_j\binom{1-j}{k-j}m^{k-j}b_{j,f}`$, $`C_k^E=\sum_j\binom{-j}{k-j}m^{k-j}C_j`$ | exact, $`k\le2`$ (degree-2 jets) |
| Matrix-valued symbols, $`E`$ trivial of rank 2 | bilinearity: $`C_k(F,G)_{ab}=\sum_cC_k(F_{ac},G_{cb})`$; $`C_k(F,G)\ne C_k(G,F)`$ | exact, $`k\le2`$ |
| $`L\oplus L^{-2}`$ in a non-adapted frame, symbols $`B^{-1}\mathop{\mathrm{diag}}(f_1,f_2)B`$ | change of frame | exact: $`b_{k,F}`$, jets of $`C_k`$ ($`k\le1`$, degree 2) |
| (T.7), $`E`$ non-abelian (generic complex $`h^E`$), $`F,G`$ non-Hermitian, $`n=1,2`$ | SymPy | exact; the order $`F\,\Lambda R^E`$ is tested ($`\Lambda R^E\,F`$ gives a wrong result) |
| Generic holomorphic frame $`e\,B(z)`$ of $`E`$ | change of frame | exact: degree-2 jets of $`C_0,C_1`$; $`b_{k,F}`$, $`b_{k,F,G}`$ ($`k\le2`$) |
| Limiting cases | $`T_1=P`$; $`C_k(1,g)=0`$; results independent of the order of the calls | exact |
| Rescaled kernels $`J_r`$, $`Q_r(\zeta)`$ on ℂP¹ ($`\zeta`$: height) | expansion in $`1/\sqrt p`$ of the **exact** kernels of $`P_p`$ and $`T_{\zeta,p}`$ (monomial basis, [Examples from Barron's book](Barron-examples.md)) | exact, $`r\le6`$ (`tests_barron.py`, G) |
| Rescaled kernels, non-radial potentials ($`J_1\ne0`$), $`n=1,2`$ | direct computation in the user's coordinates (without the internal change $`u=\sqrt\pi z`$) | exact, $`r\le4`$ (`tests_barron.py`, H) |

File: `tests/tests_toeplitz.py` (about 30 s).

## 6. Program

A complete example on ℂP¹ (the commands below applied to $`f=|z|^2`$, $`z`$, $`\bar z`$, with the output and its comparison
with (T.5)–(T.6)) is [Worked examples](Examples.md), Example 8. In SageMath, the same computations are
`T(f).kernel()`, `T(f) * T(g)` and `X.commutator(f, g)` ([Using the program in SageMath](Using-SageMath.md), §3.5–3.7 and §5).

**How to use it.**
- `KahlerExpansion(M, psi, HE=None)`: the geometry (potential $`\varphi=\pi|z|^2+\psi`$ and, if needed,
  the Gram matrix of $`E`$).
- `X.toeplitz(f, k)`: $`b_{k,f}(x_0)`$; `X.composition(f, g, k)`: $`b_{k,f,g}(x_0)`$;
  `X.product(f, g, k, degree=d)`: $`C_k(f,g)`$, expanded at $`x_0`$ up to degree $`d`$ (by default, the value).
- **Rescaled kernels** (off the diagonal, at scale $`1/\sqrt p`$): `X.bergman_rescaled(R)` gives $`[J_0,\dots,J_R]`$ and
  `X.toeplitz_rescaled(f, R)` gives $`[Q_0(f),\dots,Q_R(f)]`$, polynomials in $`(z,\bar z,w,\bar w)`$ ($`w=z'`$), such that
  $`p^{-n}\kappa^{1/2}(\tfrac Z{\sqrt p})\,T_{f,p}(\tfrac Z{\sqrt p},\tfrac{Z'}{\sqrt p})\,\kappa^{1/2}(\tfrac{Z'}{\sqrt p})=P(Z,Z')\sum_{r\le R}Q_r(f)(Z,Z')\,p^{-r/2}+O(p^{-(R+1)/2})`$
  (Assumption 2.0 and Proposition 2.1; $`Q_r(1)=J_r`$, $`b_{k,f}=Q_{2k}(f)(0,0)`$). $`f`$ is used up to degree $`R`$.
- Symbols are polynomials in $`z,\bar z`$ (their Taylor expansions at $`x_0`$; for a symbol
  given by a formula, `jet(M, expr, degree)` (`from kernelcalculus import jet`) computes this expansion from
  a SymPy expression, see [Examples from Barron's book](Barron-examples.md), §4); for $`E`$ of
  rank $`q`$, $`q\times q`$ matrices written in the holomorphic frame of $`E`$.
- A scalar symbol is understood as $`f\cdot\mathrm{Id}_E`$; a number (integer, `flint.fmpq`) as a constant.
- Degrees needed: $`b_{k,f}`$ uses $`f`$ up to degree $`2k`$; $`C_k`$ at order $`d`$ uses $`f,g`$ and $`H_E`$
  up to degree $`2k+d`$, and $`\psi`$ up to degree $`2k+d+2`$. Terms of higher degree are ignored
  without any message: if fewer are given, the result is that of the truncated polynomials.
- Returned values: polynomials in `pi`, `ipi` and parameters (for `degree` $`>0`$, also in `z1`, `zb1`, …),
  or $`q\times q`$ matrices (lists of lists) if `HE` is given. The values at $`x_0`$ are the same
  in the holomorphic frame and in the unitary frame (since $`H_E(x_0)=I`$); the jets of degree $`>0`$ of
  $`C_k`$ are returned in the **holomorphic** frame of $`E`$.

**Computing times** ($`n=1`$, arbitrary potential of degree 10): $`b_{3,f}`$ 0.5 s; $`C_2(f,f)`$ 0.13 s;
degree-2 jet of $`C_1`$ 0.13 s. With a bundle of rank 2 and matrix-valued symbols, expect about
15 s for the degree-3 jet of $`C_1`$, and one minute for the degree-2 jet of $`C_2`$.

**What the program does** (`kernelcalculus/toeplitz.py`): it computes the $`J_r`$ (only once),
then (T.3), grouping the products $`f_kJ_b`$; the composition of Corollary 2.2; then the induction of
Proposition 3.2, checking at each order the properties of Remark 3.3.

| Mathematical object | Function |
|---|---|
| $`f_0,\dots,f_R`$ ($`f(tZ)=\sum_kt^kf_k(Z)`$, internal coordinates $`u=\sqrt\pi z`$, unitary frame $`A^{-1}FA`$ if $`E`$ is given) | internal method `KahlerExpansion._symbole_interne` (with `fibre.avec_t` and `toeplitz.parties_en_t`) |
| $`Q_0(f),\dots,Q_R(f)`$, formula (T.3) | `Q_toeplitz(Mi, J, fk, R)` |
| $`Q_r(f,g)`$, Corollary 2.2 | `Q_composition(Mi, Qf, Qg, R)` |
| $`R\mapsto h`$ such that $`\mathcal K[1,h]=R`$ (inverse of Lemma 3.1) | `inverse_model(Mi, R)` |
| jets $`(C_j)_m`$, Proposition 3.2 | `product_jets(Mi, J, fk, gk, R)`: dictionary `{j: [(C_j)_0, (C_j)_1, …]}` |
| back to the holomorphic frame ($`A\,C\,A^{-1}`$) and to the coordinates $`z`$ | end of `KahlerExpansion.product` (French `DeveloppementKahler.produit`), internal method `_jet` |

Here `Mi` is the internal model, `R` the maximal order in $`t`$: $`R=2k`$ for `toeplitz` and `composition`,
$`R=2k+d`$ for `product(f, g, k, degree=d)`.
