# Examples from Barron's book: the sphere and the torus

This page compares the program with the exact formulas of T. Barron's book for the sphere and the torus, order by
order. (For examples with complete proofs in plain Python, see [Worked examples](Examples.md); for a tutorial in
SageMath, [Using the program in SageMath](Using-SageMath.md), §5.)

Reference: T. Barron, *Toeplitz Operators on Kähler Manifolds*, SpringerBriefs in Mathematics,
Springer, 2018 (cited as "[B]"), chapters 3 (sphere) and 4 (torus). Notation of the program:
[Toeplitz](Toeplitz.md) (formulas (T.1)–(T.2)), [Mathematics](Mathematics.md).

[B] computes the **matrices** of the operators $`T^{(k)}_f`$ in an orthonormal basis, exactly for
every $`k`$. The program computes the **kernel** of $`T_{f,p}`$ on the diagonal, at a point, order by order
in $`1/p`$. This page explains where the two points of view meet (§2–§3), and compares the program order by
order with the exact formulas of the book. The discontinuous symbols of [B] (Theorem 3.1, Propositions 3.1
and 4.2) are out of reach: the program needs the Taylor expansion of the symbol.

## 1. Conventions

| | [B] | program |
|---|---|---|
| parameter | $`k`$ | $`p`$ |
| Kähler form | $`\omega`$, curvature of $`L`$ equal to $`-i\omega`$, $`\omega_0=\omega/2\pi`$ integral | $`\omega=\frac i{2\pi}\partial\bar\partial\varphi`$ ($`=\omega_0`$ of [B]) |
| sphere | $`\omega=i\partial\bar\partial\log(1+\lvert z_B\rvert^2)`$ | $`\varphi=\log(1+\pi\lvert z\rvert^2)`$, hence $`z_B=\sqrt\pi\,z`$ |
| torus $`\mathbb C/(\mathbb Z+i\mathbb Z)`$ | metric $`h=e^{-2k\pi y^2}`$, curvature $`\pi\,dz\wedge d\bar z`$ | $`\varphi=\pi\lvert z\rvert^2`$ (same coordinate $`z=x+iy`$) |
| Poisson bracket | $`\{f,g\}=\omega(X_f,X_g)`$, $`df=X_f\lrcorner\,\omega`$ | — |
| commutator | $`\lVert ik[T_f,T_g]-T_{\{f,g\}}\rVert=O(1/k)`$ ([B], Theorem 2.5(iii)) | $`C_1(f,g)-C_1(g,f)=-i\{f,g\}`$ |

On the torus, the two potentials $`2\pi y^2`$ and $`\pi|z|^2`$ differ by $`\frac\pi2(z^2+\bar z^2)`$, which is pluriharmonic:
they give the same geometry and the same coefficients. The volume ($`\omega^n/n!`$ in [B], $`\omega_0^n/n!=\omega_0`$ here, $`n=1`$) only
changes by a constant, which does not modify the projector $`\Pi^{(k)}`$ nor the $`T_f^{(k)}`$.

**Last row of the table.** In a local coordinate, $`\omega_B=i\,g_{z\bar z}\,dz\wedge d\bar z`$ with $`g_{z\bar z}=\partial\bar\partial\varphi`$,
and the definition of [B] gives $`\{f,g\}=-i\,g_{z\bar z}^{-1}(\partial f\,\bar\partial g-\bar\partial f\,\partial g)`$ (on the torus,
$`\{f,g\}=\frac1{2\pi}(f_xg_y-f_yg_x)`$, formula of [B], §5.3). With $`C_1(f,g)=-g_{z\bar z}^{-1}\partial f\,\bar\partial g`$ ([Toeplitz](Toeplitz.md),
(T.5)), we get $`C_1(f,g)-C_1(g,f)=-i\{f,g\}`$, and (T.2) gives
$`ik[T_f,T_g]=i\,T_{C_1(f,g)-C_1(g,f)}+O(1/k)=T_{\{f,g\}}+O(1/k)`$: this is Theorem 2.5(iii) of [B].

## 2. The sphere

Orthonormal basis of $`H^0(\mathbb{CP}^1,L^{k})`$ ([B], ch. 3): $`\phi_j=\sqrt{\tfrac{(k+1)!}{j!(k-j)!}}\,z_B^j`$, $`0\le j\le k`$. Height:
$`\zeta=|z_B|^2/(1+|z_B|^2)`$ (the sphere of [B] has diameter 1; south pole $`z_B=0`$, north pole $`z_B=\infty`$).

**Lemma 2.1** (poles). For every operator $`A`$ on $`H^0(L^k)`$, with matrix $`(A_{lj})`$ in the basis $`(\phi_j)`$,
```math
A(0,0)=A_{00}\,P_k(0,0),\qquad A(\infty,\infty)=A_{kk}\,P_k(\infty,\infty),\qquad P_k(x,x)=k+1 .
```

*Proof.* The kernel of $`A`$ is $`A(x,y)=\sum_{l,j}A_{lj}\,\phi_l(x)\otimes\phi_j(y)^*`$. At $`z_B=0`$, only $`\phi_0`$ does not vanish;
in the chart $`w=1/z_B`$ of the north pole, $`\phi_j`$ corresponds to $`w^{k-j}`$ (up to a constant), and only $`\phi_k`$ does
not vanish at $`w=0`$. Finally $`P_k(x,x)=\sum_j|\phi_j(x)|^2`$ is constant (homogeneity) and its integral equals
$`\dim H^0=k+1`$ for a total volume $`1`$. $`\square`$

**Proposition 2.2** (exact expansions at the south pole). For $`f=\zeta^m`$ ([B], Proposition 3.2):
```math
\sum_jb_{j,\zeta^m}(0)\,p^{1-j}=(p+1)\,\frac{m!\,(p+1)!}{(p+m+1)!}=\frac{m!\,(p+1)}{(p+2)\cdots(p+m+1)},
```
and for the product ([B], Example 3.1):
```math
\sum_j\big(b_{j,\zeta,\zeta}-b_{j,\zeta^2}\big)(0)\,p^{1-j}=-\frac{(p+1)^2}{(p+2)^2(p+3)},\qquad \sum_jb_{j,\zeta,\zeta}(0)\,p^{1-j}=\frac{p+1}{(p+2)^2}.
```

*Proof.* Lemma 2.1 with $`A=T_f`$ and $`A=T_\zeta T_\zeta`$; the matrices are diagonal ([B], Remark 3.1), so
$`(T_\zeta T_\zeta)_{00}=(T_\zeta)_{00}^2=1/(p+2)^2`$. $`\square`$

**Proposition 2.3** (norm, north pole). $`\lVert T_{\zeta^m}\rVert=(T_{\zeta^m})_{kk}=\frac{k+1}{k+m+1}`$ ([B], Corollary 3.1), hence
```math
\lVert T_{\zeta^m,p}\rVert=\frac{T_{\zeta^m,p}(N,N)}{P_p(N,N)}=\frac1{p+1}\sum_jb_{j,\zeta^m}(N)\,p^{1-j}.
```
At the north pole, in the chart $`w`$, $`\zeta=1/(1+|w|^2)`$: the program therefore gives the **expansion of the norm**
$`1-\frac mp+\dots`$ (for $`m=1`$: $`1-\frac1p+\frac2{p^2}-\frac4{p^3}+\dots`$), which illustrates Theorem 2.5(iv) of [B] at all orders.

## 3. The torus

With $`g=e^{2\pi ix}`$, $`h=e^{2\pi iy}`$ and $`\alpha_k=e^{-2\pi i/k}`$, Propositions 4.3 and 4.4 of [B] give, in the
orthonormal basis of theta functions: $`T_h=e^{-\pi/2k}e^{-2\pi i\mu/k}\mathop{\mathrm{diag}}(\alpha_k,\dots,\alpha_k^{k-1},1)`$; $`T_g`$ and $`T_{gh}`$ are
circular permutation matrices multiplied by phases.

**Proposition 3.1.** For every $`k`$, exactly:
```math
T_gT_h=e^{i\pi/k}\,T_{gh},\qquad T_{\bar h}T_h=e^{-\pi/k}\,\mathrm{Id}.
```
Consequently $`C_j(g,h)=\frac{(i\pi)^j}{j!}\,gh`$, $`C_j(h,g)=\frac{(-i\pi)^j}{j!}\,gh`$ and $`C_j(\bar h,h)=\frac{(-\pi)^j}{j!}`$ for every $`j`$.

*Proof.* The first equality is the computation of Example 4.2 of [B]: the matrices of $`T_gT_h`$ and of $`T_{gh}`$
differ only by the factor $`e^{-2\pi i(\mu+\nu)/k}/e^{-i\pi(2\mu+2\nu+1)/k}=e^{i\pi/k}`$. The second comes from $`T_{\bar h}=T_h^*`$ and from
the diagonal form of $`T_h`$, whose entries have modulus $`e^{-\pi/2k}`$. We expand $`e^{i\pi/k}=\sum_j(i\pi)^jk^{-j}/j!`$; the
$`C_j`$ are unique, since if $`\sum_{j\le N}p^{-j}T_{a_j,p}=O(p^{-N-1})`$ then $`a_0=\dots=a_N=0`$ by $`\lVert T_{a,p}\rVert\to|a|_\infty`$
([B], Theorem 2.5(iv)). $`\square`$

**Remark 3.2.** The characteristics $`(\mu,\nu)`$ of [B] (flat bundle $`L_{\mu,\nu}`$) only appear in phases:
locally, $`L_{\mu,\nu}`$ with its trivial metric is the trivial bundle, and the local coefficients do not depend
on $`(\mu,\nu)`$. The norm $`\lVert T_h\rVert=e^{-\pi/2k}`$ ([B], Example 4.1) can be read on $`C_j(\bar h,h)`$:
$`\lVert T_h\rVert^2=\lVert T_{\bar h}T_h\rVert=e^{-\pi/k}`$. On the other hand, the Berezin transform $`T_h(x,x)/P(x,x)`$ has
expansion $`e^{-\pi/p}h(x)`$ (Bargmann–Fock formula $`b_{j,f}=\frac1{\pi^jj!}(\partial\bar\partial)^jf`$, [Toeplitz](Toeplitz.md), §4): the
norm is not the maximum of the Berezin symbol.

**Commutator** ([B], Example 4.3). $`C_1(g,h)-C_1(h,g)=2\pi i\,gh=-i\{g,h\}`$, with $`\{g,h\}=-2\pi gh`$: this is the
last row of the table of §1.

## 4. Computation by the program

The symbols are functions (rational functions, exponentials), given at $`0`$ by their Taylor expansions.
$`b_{j,f}`$ uses $`f`$ up to degree $`2j`$; the degree-$`d`$ jet of $`C_j`$, up to degree $`2j+d`$.

**In SageMath** the symbols are written directly, and the Taylor expansions are taken by the program
([Using the program in SageMath](Using-SageMath.md), §3.5–3.6):

```python
from kernelcalculus.sagemath import *
z, zb = coordinates()
u = pi*z*zb                                    # |z_B|²
T = CP(1).T
T(u/(1 + u), name="ζ").kernel(4)               # ζ, south pole
T(1/(1 + u)).kernel(4)                         # ζ at the north pole
P = Flat(1)                                    # the torus, locally
g, h = exp(pi*I*(z + zb)), exp(pi*(z - zb))    # e^{2πix}, e^{2πiy}
(P.T(g, name="g") * P.T(h, name="h")).expansion(K=3, degree=0)
```

Output (as text; each command in its own cell):

```
T_{ζ,p}(x0,x0) = 1 - p^-1 + 2·p^-2 - 4·p^-3 + O(p^-4)
T_{f,p}(x0,x0) = p + p^-1 - 2·p^-2 + 4·p^-3 + O(p^-4)
T_{g,p} T_{h,p} = T_{C_0,p} + p^-1 T_{C_1,p} + p^-2 T_{C_2,p} + p^-3 T_{C_3,p} + O(p^-4)
  C_0(x0) = 1
  C_1(x0) = I*pi
  C_2(x0) = -1/2*pi^2
  C_3(x0) = -1/6*I*pi^3
```

(each expansion is followed by the definition of the symbol: `ζ = pi*z1*zb1/(pi*z1*zb1 + 1)`, etc.)

**In plain Python** the function `jet(M, expr, degree)` computes the Taylor expansion at $`0`$ of a
SymPy expression written with `z1`, `zb1` (requires SymPy):

```python
import sympy as sp
from kernelcalculus import kahler_model, KahlerExpansion, to_sympy, sympy_variables, jet

M = kahler_model(1)
s = M.pi * M.z[0] * M.zb[0]
X = KahlerExpansion(M, -s**2/2 + s**3/3 - s**4/4 + s**5/5)       # ℂP¹ up to degree 10
(z,), (zb,) = sympy_variables(M)
u = sp.pi * z * zb                                                # |z_B|²
zeta = jet(M, u / (1 + u), 8)                                     # ζ up to degree 8
print([to_sympy(M, X.toeplitz(zeta, j)) for j in range(5)])
north = jet(M, 1 / (1 + u), 8)                                    # ζ at the north pole
print([to_sympy(M, X.toeplitz(north, j)) for j in range(5)])

T = kahler_model(1, with_i=True)                                  # flat torus, complex symbols
Y = KahlerExpansion(T, T.zero)
(z,), (zb,) = sympy_variables(T)
g = jet(T, sp.exp(sp.pi * sp.I * (z + zb)), 8)                    # e^{2πix}
h = jet(T, sp.exp(sp.pi * (z - zb)), 8)                           # e^{2πiy}
print([to_sympy(T, Y.product(g, h, j)) for j in range(4)])
```

Output:

```
[0, 1, -1, 2, -4]
[1, 0, 1, -2, 4]
[1, I*pi, -pi**2/2, -I*pi**3/6]
```

Here each line lists the coefficients $`b_{0,f},b_{1,f},\dots`$ (respectively $`C_0,C_1,\dots`$ at $`0`$).
In both versions: the first expansion is $`(p+1)/(p+2)=1-\frac1p+\frac2{p^2}-\frac4{p^3}+\dots`$, that is $`\sum_jb_{j,\zeta}p^{1-j}`$ of
Proposition 2.2 ($`m=1`$); the second is $`(p+1)^2/(p+2)`$, i.e. $`(p+1)\lVert T_\zeta\rVert`$ (Proposition 2.3); the third
gives $`C_j(g,h)(0)=(i\pi)^j/j!`$ (Proposition 3.1).

## 5. Checks

| What is checked | Reference ([B]) | Result |
|---|---|---|
| $`b_{j,\zeta^m}(0)`$, $`m=1,2,3`$ | Proposition 3.2 and Lemma 2.1 | exact, $`j\le5`$ |
| expansion of $`\lVert T_{\zeta^m}\rVert`$ (north pole), $`m=1,2,3`$ | Corollary 3.1 | exact, $`j\le5`$ |
| $`b_{j,\zeta,\zeta}`$ and $`b_{j,\zeta,\zeta}-b_{j,\zeta^2}`$ at $`0`$ | Example 3.1 | exact, $`j\le5`$ |
| $`C_j(g,h)`$, $`C_j(h,g)`$, $`C_j(\bar h,h)`$ on the torus | Propositions 4.3–4.4, Examples 4.1–4.2 | exact, $`j\le4`$; degree-2 jets of $`C_j(g,h)`$, $`j\le2`$ |
| $`C_1(f,g)-C_1(g,f)=-i\{f,g\}`$ | Theorem 2.5(iii), Example 4.3 | exact (torus: degree-2 jet; sphere: non-radial symbols, at $`0`$) |

Files: `tests/tests_barron.py` (a few seconds); `exemples/barron.py` (the same computations, with comments), also as a
notebook, `exemples/barron.ipynb`.
