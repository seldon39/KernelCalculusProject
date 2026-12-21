# Mathematics of the kernel calculus

This page presents the mathematical results on which the program rests. It can be read
without any knowledge of Python. References of the form (4.1.31) refer to the
equations of X. Ma, G. Marinescu, *Holomorphic Morse inequalities and Bergman kernels*,
Progress in Math. 254, Birkhäuser, 2007; references (M.x) refer to the equations of
this page. Computations in arbitrary dimension are carried out with the same notation; most
statements are written for arbitrary $`n`$.

The results that are new with respect to the book are Proposition 4.2 (normal form),
Proposition 6.1 (formula for the projector via the eigenspace) and Proposition 7.1
(rescaled operator in holomorphic coordinates). Their status is indicated each time:
**proved** here, or **sketched** with the checks that were carried out.

## Overview

The method, in six steps (each one is a section below):

1. Localize near a point $`x_0`$ and rescale the coordinates by $`1/\sqrt p`$: with $`t=1/\sqrt p`$, the operator
   $`D_p^2`$ becomes a family $`\mathcal L_t=\mathcal L+\sum_{r\ge1}t^r\mathcal O_r`$ on $`\mathbb C^n`$ (§1–2).
2. The leading term $`\mathcal L`$ is the **model operator**; its kernel is explicit, and $`P`$ is the projector onto it (§3).
3. Kernels of the form $`F\cdot P`$, with $`F`$ a polynomial, form an algebra: they have a normal form (§4) and
   their composition is again of this form, $`(FP)\circ(GP)=\mathcal K[F,G]\,P`$ (§5).
4. The spectral projector of $`\mathcal L_t`$ is a formal series $`\sum_rF_rt^r`$, and each coefficient is of the form
   $`F_r=J_rP`$ with $`J_r`$ a polynomial, computed by a finite recursion (§6).
5. The coefficients of the Bergman kernel are read on the diagonal: $`b_k(x_0)=J_{2k}(0,0)`$.
6. In the Kähler case, the $`\mathcal O_r`$ are given by a closed formula in terms of the potential, in holomorphic
   coordinates (§7). Everything is then exact and automatic.

---

## 1. Setting

Let $`(X,J)`$ be a compact Kähler manifold of complex dimension $`n`$, $`(L,h^L)`$ a positive
Hermitian holomorphic line bundle, $`R^L`$ the curvature of its Chern connection, and

```math
\omega=\frac{\sqrt{-1}}{2\pi}R^L,\qquad g^{TX}=\omega(\cdot,J\cdot). \tag{M.1}
```

We denote by $`P_p(x,x')`$ the Bergman kernel of $`L^p`$ (the kernel of the orthogonal projection onto
$`H^0(X,L^p)`$ with respect to the volume form $`dv_X=\omega^n/n!`$). By Theorem 4.1.1 of the book,
for every $`k\in\mathbb N`$,

```math
P_p(x,x)=\sum_{r=0}^{k}b_r(x)\,p^{n-r}+O(p^{n-k-1}),\qquad b_0=1,\quad b_1=\frac{r^X}{8\pi}, \tag{M.2}
```

where $`r^X`$ is the scalar curvature of $`g^{TX}`$ (Theorem 4.1.2, with $`E=\mathbb C`$).

**Aim of the program.** To compute $`b_k`$ for arbitrary $`k`$: either its value at a point for
a given metric, or its universal formula in terms of the local geometry
(see [Universal formulas](Universal-formulas.md)).

## 2. Reminder: the method of Ma–Marinescu

Fix $`x_0\in X`$ and coordinates centred at $`x_0`$. After localization, trivialization of
$`L`$ and the change of scale $`Z\mapsto Z/\sqrt p`$, we set $`t=1/\sqrt p`$ and obtain a
family of operators $`\mathcal L_t`$ on $`\mathbb R^{2n}`$ (4.1.29), which admits an expansion

```math
\mathcal L_t=\mathcal L+\sum_{r\ge1}t^r\mathcal O_r , \tag{4.1.31}
```

where $`\mathcal L`$ is the model operator of §3 and the $`\mathcal O_r`$ are differential
operators of order $`\le2`$ with coefficients polynomial in $`Z`$ (Theorem 4.1.7). The spectral
projector $`P_{0,t}`$ of $`\mathcal L_t`$ associated with the small eigenvalues admits an expansion
$`P_{0,t}\sim\sum_rF_rt^r`$ (Theorem 4.1.18), the $`F_r`$ are computed by (4.1.89)–(4.1.91), and

```math
b_r(x_0)=F_{2r}(0,0) . \tag{4.1.97}
```

This equality comes from (4.1.96), which relates $`p^{-n}P_p(x_0,x_0)`$ to the $`F_r(0,0)`$; it involves the density
$`\kappa`$ of the volume form $`dv_X`$ with respect to the Lebesgue measure in the chosen coordinates (it
also appears in the definition (4.1.29) of $`\mathcal L_t`$), which satisfies $`\kappa(0)=1`$. The odd orders
do not contribute: $`F_{2r+1}(0,0)=0`$, because $`F_r`$ can be written $`J_rP`$, where $`P`$ is the kernel of the model (§3) and
$`J_r`$ is a polynomial with the parity of $`r`$ (Theorem 4.1.21; see also Corollary 6.3). The whole program consists in making this computation effective and automatic.

## 3. The model

**Definition 3.1.** Let $`a_1,\dots,a_n>0`$. On $`\mathbb C^n\simeq\mathbb R^{2n}`$, with
$`z_j=Z_{2j-1}+\sqrt{-1}Z_{2j}`$, we set (4.1.74)–(4.1.76)

```math
b_j=-2\frac{\partial}{\partial z_j}+\frac{a_j}{2}\bar z_j,\qquad
b_j^+=2\frac{\partial}{\partial\bar z_j}+\frac{a_j}{2}z_j,\qquad
\mathcal L=\sum_{j=1}^nb_jb_j^+ .
```

The orthogonal projector $`P`$ onto $`\mathop{\mathrm{Ker}}\mathcal L`$ has kernel (4.1.84), with
respect to the Lebesgue measure $`dZ'`$ and writing $`w=z'`$:

```math
P(Z,Z')=\prod_{j=1}^n\frac{a_j}{2\pi}\exp\Big(-\frac14\sum_ja_j\big(|z_j|^2+|w_j|^2-2z_j\bar w_j\big)\Big). \tag{M.3}
```

In what follows, all derivatives and multiplications act on the **first**
variable $`Z`$; the second variable $`Z'`$ plays the role of a parameter. We write $`P^\perp=\mathrm{Id}-P`$,
$`\langle\alpha,a\rangle=\sum_j\alpha_ja_j`$ for $`\alpha\in\mathbb N^n`$, $`e_i`$ for the $`i`$-th vector of the standard basis of
$`\mathbb N^n`$, and $`\alpha\ge\beta`$ if $`\alpha_i\ge\beta_i`$ for all $`i`$.

*A word of caution on notation:* the operators $`b_j`$, $`b_j^+`$ (indices $`i,j`$) must not be confused
with the coefficients $`b_k(x)`$ of (M.2); likewise, the $`a_j`$ above are the eigenvalues of the
model, not the coefficients $`a_{\alpha\bar\beta}`$ of the potential on the page
[Universal formulas](Universal-formulas.md).

**Lemma 3.2.** For $`1\le i,j\le n`$ and every polynomial $`g`$ in $`(z,\bar z)`$:

1. (R0) $`[b_i,b_j^+]=-2a_i\delta_{ij}`$;
2. (R1) $`b_i^+P=0`$, and more generally $`b_i^+(GP)=0`$ if $`G`$ does not depend on $`\bar z`$;
3. (R2) $`\bar z_iP=\frac1{a_i}\,b_iP+\bar w_i\,P`$;
4. (R3) $`[g,b_j]=2\,\partial_{z_j}g`$ and $`[g,b_j^+]=-2\,\partial_{\bar z_j}g`$; in particular
   $`[z_i,b_j]=2\delta_{ij}`$, $`[\bar z_i,b_j]=0`$.

*Proof.* (R0): only the terms $`j=i`$ contribute, and
$`[-2\partial_{z_i},\tfrac{a_i}2z_i]+[\tfrac{a_i}2\bar z_i,2\partial_{\bar z_i}]=-a_i-a_i`$.
(R3): for a function $`f`$, $`b_j(gf)=g\,b_jf-2(\partial_{z_j}g)f`$, hence $`[g,b_j]=2\partial_{z_j}g`$;
similarly for $`b_j^+`$. (R1): by (M.3), $`\partial_{\bar z_i}P=-\frac{a_i}4z_iP`$, so
$`b_i^+P=-\frac{a_i}2z_iP+\frac{a_i}2z_iP=0`$; if $`\partial_{\bar z}G=0`$, (R3) gives
$`b_i^+(GP)=G\,b_i^+P=0`$. (R2): $`\partial_{z_i}P=-\frac{a_i}4(\bar z_i-2\bar w_i)P`$, so
$`b_iP=a_i(\bar z_i-\bar w_i)P`$. $`\square`$

(R0)–(R3) have moreover been checked by symbolic computation for $`n=1`$ (a computation done once, not included in the test files).

## 4. Normal form of kernels

**Definition 4.1.** A *polynomial kernel* is a function $`F(Z,Z')P(Z,Z')`$ with $`F`$ a
polynomial in $`(z,\bar z,w,\bar w)`$. We denote by $`\mathbb C[z,w,\bar w]`$ the polynomials independent
of $`\bar z`$.

**Proposition 4.2 (normal form).** Every polynomial kernel can be written uniquely as

```math
F\,P=\sum_{\alpha\in\mathbb N^n}b^\alpha\big(G_\alpha P\big),\qquad G_\alpha\in\mathbb C[z,w,\bar w],\ \text{almost all zero}, \tag{M.4}
```

where $`b^\alpha=b_1^{\alpha_1}\cdots b_n^{\alpha_n}`$ acts on the variable $`Z`$. (This is Lemma 7.1.1 of the book,
with uniqueness in addition.)

*Proof.* *Existence.* By linearity, it suffices to treat $`F=\bar z^\beta G`$ with
$`G\in\mathbb C[z,w,\bar w]`$; we argue by induction on $`|\beta|`$. If $`\beta=0`$, there is nothing to do.
Otherwise, write $`\bar z^\beta=\bar z_i\,\bar z^{\beta-e_i}`$ and, by induction,
$`\bar z^{\beta-e_i}GP=\sum_\alpha b^\alpha(G_\alpha P)`$. Since $`\bar z_i`$ commutes with the $`b_j`$ (R3), it
suffices to write $`\bar z_iG_\alpha P`$ in normal form: by (R2) and then (R3),

```math
\bar z_iG_\alpha P=G_\alpha\Big(\frac1{a_i}b_iP+\bar w_iP\Big)=\frac1{a_i}b_i(G_\alpha P)+\Big(\frac2{a_i}\partial_{z_i}G_\alpha+\bar w_iG_\alpha\Big)P. \tag{M.5}
```

*Uniqueness.* Suppose $`\sum_\alpha b^\alpha(G_\alpha P)=0`$ with $`G_\alpha`$ not all zero, and let $`\alpha_0`$
be of maximal length $`|\alpha_0|`$ among the $`\alpha`$ such that $`G_\alpha\ne0`$. By (R0) and (R1),
$`b_i^+b^\alpha(GP)=2a_i\alpha_i\,b^{\alpha-e_i}(GP)`$. Applying $`(b^+)^{\alpha_0}`$, the terms with
$`\alpha\not\ge\alpha_0`$ vanish, and those with $`\alpha\ge\alpha_0`$, $`\alpha\neq\alpha_0`$, do not exist by
maximality; what remains is $`\prod_i(2a_i)^{\alpha_{0,i}}\alpha_{0,i}!\;G_{\alpha_0}P=0`$, so $`G_{\alpha_0}=0`$:
a contradiction. $`\square`$

**Corollary 4.3.** In the decomposition (M.4):

```math
P\circ(FP)=G_0\,P,\qquad \mathcal L^{-1}P^\perp(FP)=\sum_{\alpha\ne0}\frac{1}{2\langle\alpha,a\rangle}\,b^\alpha(G_\alpha P). \tag{M.6}
```

*Proof.* For $`G\in\mathbb C[z,w,\bar w]`$, $`GP`$ is, as a function of $`Z`$, holomorphic in $`z`$
times $`e^{-\sum a_j|z_j|^2/4}`$: it belongs to $`\mathop{\mathrm{Ker}}\mathcal L`$ (Theorem 4.1.20). By the
computation in the previous proof, $`\mathcal L\,b^\alpha(GP)=\sum_ib_ib_i^+b^\alpha(GP)=2\langle\alpha,a\rangle\,b^\alpha(GP)`$:
it is an eigenvector, orthogonal to $`\mathop{\mathrm{Ker}}\mathcal L`$ if $`\alpha\ne0`$. $`\square`$

**Remark 4.4.** The elementary actions on the decomposition (M.4) are explicit:
$`b_i`$ increases $`\alpha_i`$ by 1; $`b_i^+b^\alpha(GP)=2a_i\alpha_i\,b^{\alpha-e_i}(GP)`$;
$`z_ib^\alpha(GP)=b^\alpha(z_iGP)+2\alpha_i\,b^{\alpha-e_i}(GP)`$; and $`\bar z_i`$ acts by (M.5). Every
differential operator with polynomial coefficients, written in terms of $`z,\bar z,b,b^+`$, therefore acts
algebraically on the families $`(G_\alpha)_\alpha`$. This is what the program does.

## 5. Composition of kernels

**Proposition 5.1.** For polynomials $`F,G`$ in $`(z,\bar z,w,\bar w)`$, there is a unique polynomial
$`\mathcal K[F,G]`$ such that $`(FP)\circ(GP)=\mathcal K[F,G]\,P`$ (7.1.6). If $`F=f_1(Z)f_2(Z')`$ and
$`G=g_1(Z)g_2(Z')`$, then

```math
\mathcal K[F,G](Z,Z')=f_1(Z)\,H(Z,Z')\,g_2(Z'),\qquad HP=P\circ\big((f_2g_1)P\big), \tag{M.7}
```

and $`H`$ is the component $`\alpha=0`$ of the normal form of $`(f_2g_1)P`$ (Corollary 4.3).

*Proof.* The operator with kernel $`f_1(Z)P(Z,Z')f_2(Z')`$ is $`f_1\circ P\circ f_2`$ (multiplications
and projection). Hence $`(FP)\circ(GP)=f_1\circ\big(P\circ(f_2g_1)\circ P\big)\circ g_2`$, and the kernel of
$`P\circ h\circ P`$ is $`P\circ(hP)`$ since $`P\circ P=P`$. We conclude by linearity. $`\square`$

**Example 5.2.** $`\mathcal K[1,\bar z]=\bar w`$, $`\mathcal K[\bar z,1]=\bar z`$ and
$`\mathcal K[\bar w,z]=z\bar w+\frac2a`$ ($`n=1`$). See [Worked examples](Examples.md), Example 2.

## 6. The formal spectral projector

We work with formal power series in $`t`$ whose coefficients are operators with
polynomial kernels. Let $`\mathcal L_t=\mathcal L+\sum_{r\ge1}t^r\mathcal O_r`$ with the $`\mathcal O_r`$
formally self-adjoint (Remark 4.1.8).

**Proposition 6.1.** Define inductively $`W_0=P`$, $`\Lambda_0=0`$ and, for $`r\ge1`$,

```math
\Lambda_r=P\sum_{j=1}^{r}\mathcal O_jW_{r-j},\qquad
W_r=\mathcal L^{-1}P^\perp\Big(\sum_{j=1}^{r-1}W_{r-j}\Lambda_j-\sum_{j=1}^{r}\mathcal O_jW_{r-j}\Big). \tag{M.8}
```

Let $`W=\sum_rt^rW_r`$, $`N=W^*W=P+\sum_{r\ge1}t^rN_r`$, and $`S=\sum_rt^rS_r`$ the formal inverse of
$`N`$ on $`\mathop{\mathrm{Im}}P`$ ($`S_0=P`$, $`S_r=-\sum_{j=1}^rN_jS_{r-j}`$). Then the coefficients $`F_r`$ of the
spectral projector (4.1.91) are

```math
F_r=\sum_{a+b+c=r}W_a\,S_b\,W_c^* . \tag{M.9}
```

*Proof.* **(i) $`W`$ spans an invariant subspace.** Set $`\Lambda=\sum t^r\Lambda_r`$. Identifying
the coefficient of $`t^r`$ in $`\mathcal L_tW-W\Lambda`$ and using $`\mathcal LP=0`$,
$`PW_r=0`$ ($`r\ge1`$), we obtain $`\mathcal LW_r+\sum_{j=1}^r\mathcal O_jW_{r-j}-\sum_{j=1}^{r}W_{r-j}\Lambda_j`$.
Its component $`P(\cdot)`$ vanishes by definition of $`\Lambda_r`$, and its component $`P^\perp(\cdot)`$
vanishes by definition of $`W_r`$ (the term $`j=r`$, $`W_0\Lambda_r=P\Lambda_r`$, has no
$`P^\perp`$ component). Hence $`\mathcal L_tW=W\Lambda`$.

**(ii) $`Q:=WSW^*`$ is an orthogonal projector commuting with $`\mathcal L_t`$.** We have
$`Q^*=Q`$ and $`Q^2=WS(W^*W)SW^*=Q`$. By (i), $`\mathcal L_tQ=W\Lambda SW^*=Q\mathcal L_tQ`$; taking
adjoints, $`Q\mathcal L_t=Q\mathcal L_tQ`$, hence $`[\mathcal L_t,Q]=0`$. Finally $`Q(0)=P`$.

**(iii) Uniqueness.** Let $`Q=\sum t^rQ_r`$ be a formal series with $`Q^2=Q`$, $`Q^*=Q`$,
$`[\mathcal L_t,Q]=0`$ and $`Q_0=P`$. The coefficient of $`t^r`$ in $`Q^2=Q`$ gives
$`Q_r=PQ_r+Q_rP+\sum_{a,b\ge1,a+b=r}Q_aQ_b`$, whence $`PQ_rP`$ and $`P^\perp Q_rP^\perp`$ in terms of the
$`Q_s`$, $`s<r`$. The coefficient of $`t^r`$ in $`[\mathcal L_t,Q]=0`$, composed as $`P^\perp\cdot P`$, gives
$`\mathcal L\,P^\perp Q_rP=-P^\perp\sum_{j\ge1}[\mathcal O_j,Q_{r-j}]P`$, whence $`P^\perp Q_rP`$ since $`\mathcal L`$
is invertible on $`\mathop{\mathrm{Im}}P^\perp`$; and $`PQ_rP^\perp=(P^\perp Q_rP)^*`$. Thus $`Q`$ is
determined inductively.

**(iv) Conclusion.** The spectral projector $`P_{0,t}`$ is an orthogonal projector commuting with
$`\mathcal L_t`$, and $`F_0=P`$ (4.1.92); its Taylor coefficients $`F_r`$ (4.1.69) therefore satisfy
the relations of (iii), as do those of $`Q`$ by (ii). By uniqueness, $`F_r=Q_r`$, which is (M.9). $`\square`$

**Remark 6.2.** For $`r=1`$: $`W_1=-\mathcal L^{-1}P^\perp\mathcal O_1P`$, $`N_1=0`$, $`F_1=W_1+W_1^*`$, which
is the formula of Theorem 4.1.22. The recursion (M.8) involves only about $`r^2`$
operator applications and $`r^3`$ compositions, whereas expanding (4.1.89)–(4.1.91)
into products of operators produces a number of terms exponential in $`r`$ (3,116 terms
for $`F_6`$). Both methods are implemented and give identical results.

**Corollary 6.3.** Each $`F_r`$ is a polynomial kernel $`F_r=J_rP`$, and $`J_r`$ is computed
exactly by the rules of §§3–5 (this is Theorem 4.1.21, obtained here in an effective way).

## 7. The Kähler case in holomorphic coordinates

The book computes the $`\mathcal O_r`$ in geodesic normal coordinates, with parallel
transport: this is heavy beyond $`\mathcal O_2`$. In the Kähler case with $`E=\mathbb C`$, one
can work directly in **holomorphic** coordinates.

Let $`z`$ be holomorphic coordinates centred at $`x_0`$, and $`e_L`$ a holomorphic frame of $`L`$
with $`|e_L|^2_{h^L}=e^{-\varphi}`$. By a linear change of coordinates and a change of
holomorphic frame, we may assume

```math
\varphi(z)=\pi|z|^2+\psi(z,\bar z),\qquad\psi=O(|z|^3)\ \text{real}. \tag{M.10}
```

Then $`g^{TX}_{i\bar j}=\partial_i\partial_{\bar j}\varphi/2\pi`$ equals $`\delta_{ij}/2`$ at $`0`$, and $`a_j=2\pi`$.
The program removes from $`\psi`$ its pluriharmonic part (terms without $`\bar z`$ or without $`z`$): this is a change of
holomorphic frame, which changes neither the metric nor the values on the diagonal, only the kernels off the
diagonal ([Toeplitz](Toeplitz.md), §2, « Frame of $`L`$ »).

**Proposition 7.1.** Let $`t=1/\sqrt p`$, $`\psi_t(Z)=t^{-2}\psi(tZ)`$,
$`H_{ij}(t,Z)=\frac1\pi\partial_i\partial_{\bar j}\varphi(tZ)=\delta_{ij}+\frac1\pi\partial_i\partial_{\bar j}\psi_t(Z)`$,
$`C=(H^T)^{-1}`$ and $`\ell=\log\det H`$. In the unitary frame $`e^{p\varphi/2}e_L^{\otimes p}`$, after
the change of scale and conjugation by $`\kappa^{1/2}`$ as in (4.1.29), the operator
$`D_p^2|_{\Omega^{0,0}}=2\square_p`$ becomes

```math
\mathcal L_t=\sum_{i,j=1}^nC_{ij}\,\big(b_i+\partial_{z_i}(\psi_t+\ell)\big)\big(b_j^++\partial_{\bar z_j}(\psi_t-\ell)\big), \tag{M.11}
```

with $`b_i=-2\partial_{z_i}+\pi\bar z_i`$, $`b_i^+=2\partial_{\bar z_i}+\pi z_i`$. In particular $`\mathcal L_0=\mathcal L`$.

*Proof.* In this proof, we identify $`Z\in\mathbb R^{2n}`$ with the vector $`(z_1,\dots,z_n)\in\mathbb C^n`$;
$`\partial_{Z_i}`$ stands for $`\partial/\partial z_i`$, $`\partial_{\bar Z_j}`$ for $`\partial/\partial\bar z_j`$, and $`|Z|^2=\sum_i|z_i|^2`$. We denote by
$`g^{i\bar j}`$ the inverse matrix of $`g^{TX}_{i\bar j}`$. Recall (Chapter 1 of the book) that
$`D_p=\sqrt2(\bar\partial+\bar\partial^*)`$ is the Dirac–Dolbeault operator of $`L^p`$, that $`\square_p=\bar\partial^*\bar\partial`$ on
$`\Omega^{0,0}(X,L^p)`$ (the sections of $`L^p`$), and that $`\nabla_i`$ denotes the Chern covariant derivative of $`L^p`$
(and of $`TX`$) in the direction $`\partial_i`$. On a Kähler manifold, on functions with values in $`L^p`$,
$`\square_p=-g^{i\bar j}\nabla_i\nabla_{\bar j}`$ (the mixed Christoffel symbols vanish); the
normalization is checked on the flat model, where one recovers $`2\square_p=\mathcal L`$ (Remark 4.1.19).
In the frame $`e=e^{p\varphi/2}e_L^{\otimes p}`$ we have $`\bar\partial(fe)=(\bar\partial f+\frac p2f\bar\partial\varphi)e`$
and $`\nabla^{1,0}(fe)=(\partial f-\frac p2f\partial\varphi)e`$, hence

```math
2\square_p=-2g^{i\bar j}\Big(\partial_i-\frac p2\partial_i\varphi\Big)\Big(\partial_{\bar j}+\frac p2\partial_{\bar j}\varphi\Big),\qquad g^{i\bar j}=2\pi\,(\partial\bar\partial\varphi)^{-1}.
```

At the point $`x=tZ`$: $`t\big(\partial_{x_i}-\frac p2\partial_{x_i}\varphi\big)=\partial_{Z_i}-\frac12\partial_{Z_i}\big(\pi|Z|^2+\psi_t\big)=-\frac12\big(b_i+\partial_i\psi_t\big)`$,
and likewise $`t\big(\partial_{\bar x_j}+\frac p2\partial_{\bar x_j}\varphi\big)=\frac12\big(b_j^++\partial_{\bar j}\psi_t\big)`$; moreover
$`g^{i\bar j}(tZ)=2C_{ij}`$. Hence $`t^2\cdot2\square_p=\sum_{i,j}C_{ij}(b_i+\partial_i\psi_t)(b_j^++\partial_{\bar j}\psi_t)`$. The
density of $`dv_X`$ with respect to the Lebesgue measure is $`\kappa=\det H`$, and
$`\kappa^{1/2}\circ\partial\circ\kappa^{-1/2}=\partial-\frac12\partial\ell`$, which gives (M.11). $`\square`$

Formula (M.11) has been checked independently by symbolic computation ($`n=1`$, non-radial $`\psi`$
of degrees 3 to 5) starting from the definition of $`2\square_p`$ (a computation done once, not included in the
test files).

Expanding $`\psi_t=\sum_{d\ge3}t^{d-2}\psi_d`$ ($`\psi_d`$ the homogeneous part of degree $`d`$),
$`C=\sum_m(-\Theta^T)^m`$ and $`\ell=\sum_{m\ge1}\frac{(-1)^{m+1}}m\mathop{\mathrm{tr}}\Theta^m`$ where $`\Theta=H-I=O(t)`$, one obtains
all the $`\mathcal O_r`$; $`\mathcal O_r`$ depends only on $`\psi_3,\dots,\psi_{r+2}`$.

**Proposition 7.2.** With the $`\mathcal O_r`$ of (M.11) and $`F_{2k}=J_{2k}P`$ given by (M.9),

```math
b_k(x_0)=J_{2k}(0,0). \tag{M.12}
```

*Sketch of proof.* The operator (M.11) is $`D_p^2`$ written in a different chart (holomorphic instead
of geodesic) and a different unitary frame from those of the book. The ingredients of the proof of
Theorems 4.1.18 and 4.1.24 — localization by finite propagation speed, spectral gap of
the extended operator, structure of the $`\mathcal O_r`$ of Theorem 4.1.7 (degrees, parity) — do not depend
on these choices, and (4.1.96) gives $`p^{-n}P_p(x_0,x_0)=\sum_rF_r(0,0)p^{-r/2}+O(p^{-\infty})`$, because
$`\kappa(0)=1`$ and a change of unitary frame $`e^{\sqrt{-1}\theta}`$ does not change the kernel on the
diagonal. Parity ($`J_r`$ has the parity of $`r`$, Theorem 4.1.21) gives $`F_{2k+1}(0,0)=0`$, and $`P(0,0)=\prod_ja_j/2\pi=1`$. $`\square`$

This identification is confirmed by all the tests: ℂPⁿ ($`n\le4`$), radial metrics
(exact Laplace method), Lu's formula for $`b_2`$ (real non-radial potentials, with rational
or complex coefficients, $`n=1,2`$), numerical extraction of $`P_p(x,x)`$ for non-homogeneous
toric metrics on ℂP¹ ($`b_1,\dots,b_4`$) and ℂP² ($`b_1,b_2`$) — see [Tests](Tests.md).

**Remark 7.3 (computing without $`\pi`$).** In the coordinates $`u=\sqrt\pi\,z`$, (M.10) becomes
$`\varphi=|u|^2+\tilde\psi(u)`$, where the coefficient of a monomial of degree $`d`$ of $`\psi`$ is multiplied by
$`\pi^{-d/2}`$; (M.11) remains valid with $`\pi`$ replaced by $`1`$ ($`a_j=2`$). The ratio
$`F_{2k}(0,0)/P(0,0)=J_{2k}(0,0)`$ does not depend on the chart: the program therefore computes in this
rational model and reintroduces $`\pi`$ at the end (the powers of $`\pi^{-1/2}`$ are even by the
symmetry $`u\mapsto-u`$). How this is implemented (variables `s`, `r`): [Computing b_k](Computing-bk.md), §4.

## 8. What comes next

The universal formulas for $`b_k`$ (in terms of the coefficients of the potential in Kähler normal
coordinates, then in terms of the curvature) are the subject of the page
[Universal formulas](Universal-formulas.md). The case of an auxiliary bundle $`E`$ is treated in
[Bundle E](Bundle-E.md), and Toeplitz operators in [Toeplitz](Toeplitz.md).

## 9. Correspondence with the code

For the reader who wants to go from the statements to the functions (files in the folder `kernelcalculus/`;
detailed explanations in [Layers 0 and 1](Layers-0-and-1.md), [Layer 2](Layer-2.md) and
[Computing b_k](Computing-bk.md)). In the code, indices start at 0: `b(0)` is $`b_1`$.

| Statement | Object | Function (file) |
|---|---|---|
| Definition 3.1 | model: $`n`$, $`a_1,\dots,a_n`$ | `Model(n, a, with_pi=...)` (`noyau.py`, kernel); Kähler case `kahler_model(n)` (`geometrie.py`), $`a_j=2\pi`$ |
| Definition 3.1 | $`z_i`$, $`\bar z_i`$, $`b_i`$, $`b_i^+`$ as operators | `z(i)`, `zb(i)`, `b(i)`, `bp(i)` (`operateurs.py`) |
| (M.4) | kernel in normal form $`\sum_\alpha b^\alpha(G_\alpha P)`$ | dictionary `{α: G_α}`; `normal_form(M, F)` gives the one of $`FP`$, `expand(M, K)` the polynomial $`F`$ (`noyau.py`) |
| Remark 4.4, (M.5) | actions of $`b_i`$, $`b_i^+`$, $`z_i`$, $`\bar z_i`$ | `apply_b`, `apply_bplus`, `multiply_z`, `multiply_zb` (`noyau.py`) |
| Corollary 4.3 | $`P\circ(FP)`$, $`\mathcal L^{-1}P^\perp(FP)`$ | `projection_PN`, `inverse_L_perp` (`noyau.py`) |
| Proposition 5.1 | $`\mathcal K[F,G]`$ | `compose(M, F, G)` (`noyau.py`); the "centre" $`H`$ of (M.7) by Wick's formula (Lemma 3.1 of [Toeplitz](Toeplitz.md)) |
| — | adjoint kernel $`(JP)^*=\overline{J(Z',Z)}\,P`$ | `adjoint_poly(M, J)` (`noyau.py`) |
| Proposition 6.1, (M.8)–(M.9) | $`J_0,\dots,J_R`$ with $`F_r=J_rP`$ | `compute_all_J(M, R, O)` (`recurrence.py`), where `O = {r: O_r}`; matrix version `calculer_tous_J_mat` (French name, `matrices.py`) |
| (4.1.89)–(4.1.91) | same computation via words and residues (reference) | `compute_J(M, r, O, method="mots")` (`recurrence.py`) |
| Proposition 7.1, (M.11) | the $`\mathcal O_r`$ of a potential $`\psi`$ | `kahler_operators(M, psi, R)` (`geometrie.py`) |
| Proposition 7.2, (M.12) | $`b_k(x_0)=J_{2k}(0,0)`$ | `kahler_bergman_coefficient(M, psi, k)` or `KahlerExpansion(M, psi).bergman(k)` |
| Remark 7.3 | computing without $`\pi`$ ($`u=\sqrt\pi z`$, $`a_j=2`$) | `_vers_interne`, `_depuis_interne` (internal, French names, `geometrie.py`) |
| $`J(0,0)`$ | value on the diagonal at $`x_0`$ | `value_at_zero(M, J)` (`noyau.py`) |
