# Worked examples

This page proves a few statements by hand and then checks them with the program, in **plain Python**
and often at a low level (normal forms, compositions, the recursion itself). It complements two other pages:
[Using the program in SageMath](Using-SageMath.md), §5, is a tutorial (one session in SageMath, cell by cell), and
[Examples from Barron's book](Barron-examples.md) compares the program with the exact formulas of T. Barron's book.

Each example is presented in three steps: **the statement**, **its mathematical proof**, then **the
computation by the program** (the commands and the output it returns). The examples are in three groups:

- **A. Computations in the model** (Examples 1–3): the rules of §§3–6 of [Mathematics](Mathematics.md), applied to
  explicit kernels;
- **B. Coefficients $`b_k`$** (Examples 4–7): ℂP¹, ℂP², a universal formula, a non-radial potential;
- **C. Toeplitz operators and bundles** (Examples 8–9), after the pages [Toeplitz](Toeplitz.md) and [Bundle E](Bundle-E.md).

The notation is that of the page [Mathematics](Mathematics.md) and, for Examples 6 and 7, of the page
[Universal formulas](Universal-formulas.md).

**Running the commands.** The commands are typed in a Python window where the package
`kernelcalculus` is installed (see [Installation](Installation.md)): a `.py` file, a Python console or a notebook
([Using the program from an editor](Using-an-editor.md)). Each block of commands is
independent of the others, unless stated otherwise. All the outputs shown below were
obtained by running the blocks as they are. You do not need to know Python to follow them:
`M = Model(n=1, a=[2])` fixes the model ($`n=1`$, $`a_1=2`$); `M.z[0]`, `M.zb[0]`, `M.wb[0]` are $`z_1`$, $`\bar z_1`$, $`\bar w_1`$
(Python counts from 0); `x**2` is $`x^2`$; `print(x)` displays `x`. The other names are explained in the
[Glossary](Glossary.md) ("From paper to program") and the Python constructions in [Python basics](Python-basics.md).

For Examples 5, 7, 8 and 9, the equivalent SageMath command is also given; it is typed after
`from kernelcalculus.sagemath import *` and `z, zb = coordinates()` ([Using the program in SageMath](Using-SageMath.md), §3).

**Reading the output of the program.**

| Written by the program | Means |
|---|---|
| `z1`, `zb1` | $`z_1`$, $`\bar z_1`$ (first variable of the kernel) |
| `w1`, `wb1` | $`z'_1`$, $`\bar z'_1`$ (second variable of the kernel) |
| `pi`, `ipi` | $`\pi`$, $`1/\pi`$ |
| `x^3`, `x*y` | $`x^3`$, $`xy`$ |
| `{(2,): A, (1,): B, (0,): C}` | the kernel $`b^2(AP)+b(BP)+CP`$ written in the normal form (M.4) |
| `a2_3` | the coefficient $`a_{2\bar3}`$ of the potential in Kähler normal coordinates |

---

## A. Computations in the model

These three examples use only the model of §3 of [Mathematics](Mathematics.md) ($`n=1`$, a constant $`a>0`$): no
geometry yet. They check the rules (R0)–(R3), the composition $`\mathcal K[F,G]`$ and the recursion of §6 on cases
where the answer is known in closed form.

### Example 1 — Normal form of a kernel

**Statement.** For $`n=1`$ and $`a=2`$:
```math
\bar z^2P=\tfrac14\,b^2P+\bar w\,bP+\bar w^2P,\qquad P\circ(\bar z^2P)=\bar w^2P,\qquad
\mathcal L^{-1}P^\perp(\bar z^2P)=\tfrac1{32}\,b^2P+\tfrac14\bar w\,bP .
```

**Proof.** By (R2), $`\bar zP=\frac12bP+\bar wP`$. We multiply again by $`\bar z`$, which commutes with $`b`$ (R3):
$`\bar z^2P=\frac12b(\bar zP)+\bar w\,\bar zP=\frac14b^2P+\frac12\bar w\,bP+\frac12\bar w\,bP+\bar w^2P`$.
Corollary 4.3 gives the two other equalities: $`P`$ keeps the $`b^0`$ component, and
$`\mathcal L^{-1}P^\perp`$ divides the $`b^\alpha`$ component by $`2\alpha a=4\alpha`$: $`\frac14\cdot\frac18=\frac1{32}`$ and $`\bar w\cdot\frac14`$. $`\square`$

**Program.**

```python
from kernelcalculus import Model, normal_form, projection_PN, inverse_L_perp
M = Model(n=1, a=[2])
K = normal_form(M, M.zb[0]**2)
print(K)
print(projection_PN(M, K))
print(inverse_L_perp(M, K))
```

Output:

```
{(2,): 1/4, (1,): wb1, (0,): wb1^2}
{(0,): wb1^2}
{(2,): 1/32, (1,): 1/4*wb1}
```

---

### Example 2 — Composition of two kernels

**Statement.** For $`n=1`$ and $`a>0`$, with the notation of Proposition 5.1:
```math
\mathcal K[1,\bar z]=\bar w,\qquad \mathcal K[\bar z,1]=\bar z,\qquad \mathcal K[\bar w,z]=z\bar w+\frac2a .
```

**Proof.** By (M.7) with $`f_1=1`$, $`f_2=1`$, $`g_1=\bar z`$: $`H P=P\circ(\bar zP)`$, and
$`\bar zP=\frac1abP+\bar wP`$ has $`b^0`$ component $`\bar wP`$; hence $`\mathcal K[1,\bar z]=\bar w`$.
For $`\mathcal K[\bar z,1]`$: $`f_1=\bar z`$, $`f_2=g_1=g_2=1`$, and $`P\circ P=P`$. For $`\mathcal K[\bar w,z]`$:
$`f_2=\bar z`$ and $`g_1=z`$ act on the intermediate point, so $`HP=P\circ(z\bar zP)`$. Now
$`z\bar zP=z\big(\frac1abP+\bar wP\big)=\frac1a\big(b(zP)+2P\big)+z\bar wP`$ by (R3), whose
$`b^0`$ component is $`\big(\frac2a+z\bar w\big)P`$. $`\square`$

**Program** (with $`a=2`$, so $`\frac2a=1`$).

```python
from kernelcalculus import Model, compose
M = Model(n=1, a=[2])
z, zb, wb = M.z[0], M.zb[0], M.wb[0]
print(compose(M, M.one, zb))
print(compose(M, zb, M.one))
print(compose(M, wb, z))
```

Output:

```
wb1
zb1
z1*wb1 + 1
```

---

### Example 3 — A case where the projector is known exactly

**Statement.** Let $`n=1`$, $`a>0`$, and $`\mathcal L_t`$ the model operator associated with $`a+t^2\varepsilon`$ instead of $`a`$.
Then $`\mathcal O_1=\mathcal O_3=0`$,
```math
\mathcal O_2=\tfrac\varepsilon2\,(b\,z+\bar z\,b^+),\qquad \mathcal O_4=\tfrac{\varepsilon^2}4\,z\bar z,
```
and $`F_1=F_3=0`$, $`F_2=J_2P`$ with
```math
J_2=\varepsilon\Big(\frac1a-\frac14\big(|z|^2+|w|^2-2z\bar w\big)\Big).
```

**Proof.** If $`a`$ becomes $`a'=a+t^2\varepsilon`$, then $`b`$ becomes $`b+\frac{t^2\varepsilon}2\bar z`$ and $`b^+`$ becomes
$`b^++\frac{t^2\varepsilon}2z`$; expanding $`(b+\frac{t^2\varepsilon}2\bar z)(b^++\frac{t^2\varepsilon}2z)`$ we obtain
$`\mathcal O_2`$ and $`\mathcal O_4`$. The spectral projector of $`\mathcal L_t`$ is exactly $`P_{a'}`$, so
$`F_2=\varepsilon\,\partial_aP_a`$; since $`\log P_a=\log\frac a{2\pi}-\frac a4(|z|^2+|w|^2-2z\bar w)`$ by (M.3),
$`\partial_aP_a=\big(\frac1a-\frac14(|z|^2+|w|^2-2z\bar w)\big)P_a`$. $`\square`$

**Program** (with $`a=2`$: $`\frac1a=\frac12`$). The program only uses $`\mathcal O_2`$, $`\mathcal O_4`$ and
formula (M.9); it does not know the answer. `compute_all_J(M, 3, O)` returns the list
$`[J_0,J_1,J_2,J_3]`$ (Proposition 6.1, see [Layer 2](Layer-2.md)).

```python
from kernelcalculus import Model, z, zb, b, bp, compute_all_J
M = Model(n=1, a=[2], parameters=["eps"])
eps = M.par["eps"]
O = {2: (eps/2) * (b(0)*z(0) + zb(0)*bp(0)),
     4: (eps*eps/4) * z(0)*zb(0)}
J = compute_all_J(M, 3, O)
print(J[1])
print(J[2])
print(J[3])
```

Output:

```
0
-1/4*z1*zb1*eps + 1/2*z1*wb1*eps - 1/4*w1*wb1*eps + 1/2*eps
0
```

---

## B. Coefficients $`b_k`$

These four examples compute coefficients $`b_k`$ of the Bergman kernel: ℂP¹ step by step (Example 4), ℂP²
(Example 5), a universal formula (Example 6) and a non-radial potential with parameters (Example 7). The
potential is $`\varphi=\pi|z|^2+\psi`$ in a holomorphic chart, as in §7 of [Mathematics](Mathematics.md).

### Example 4 — ℂP¹: $`b_1=1`$, step by step

**Statement.** For ℂP¹ endowed with the Fubini–Study metric of area 1, $`b_1=1`$ and $`b_k=0`$ for $`k\ge2`$.

**Proof.** By homogeneity, $`P_p(x,x)`$ is constant, equal to $`\dim H^0(\mathbb{CP}^1,\mathcal O(p))/\mathop{\mathrm{vol}}=p+1`$. $`\square`$

**Proof by the algorithm.** In the affine chart, $`\varphi=\log(1+\pi|z|^2)=\pi|z|^2-\frac{(\pi|z|^2)^2}2+\dots`$
Since $`\varphi`$ only contains powers of $`|z|^2`$, (M.11) gives $`\mathcal O_1=0`$; hence
$`W_1=0`$ and, by (M.8), $`\Lambda_2=P\mathcal O_2P`$, $`W_2=-\mathcal L^{-1}P^\perp\mathcal O_2P`$. We have
$`N_2=PW_2+W_2^*P+W_1^*W_1=0`$, so $`S_2=0`$ and $`F_2=W_2+W_2^*`$ by (M.9). The explicit computation gives
$`\mathcal O_2P=-\frac\pi2\,b^2(z^2P)-\pi^2\,b(z^2\bar wP)`$, which has no $`b^0`$ component: $`\Lambda_2=0`$. By
Corollary 4.3 ($`2\alpha a=4\pi\alpha`$), $`W_2=\frac1{16}b^2(z^2P)+\frac\pi4b(z^2\bar wP)`$, which equals $`\frac12`$ at
$`(0,0)`$. Hence $`b_1=F_2(0,0)=\frac12+\frac12=1`$.

**Program.** The following lines redo exactly this computation, step by step, then
compare it with the automatic computation. They work in the **user** model of
`kahler_model` ($`a=2\pi`$, hence the `pi` in the outputs), and not in the internal model without
$`\pi`$ used by `kahler_bergman_coefficient`. `kahler_operators(M, psi, 2)` returns the
dictionary `{r: O_r}` of the non-zero $`\mathcal O_r`$ for $`r\le2`$ (Proposition 7.1);
`apply(M, O[2], kc.kernel_P(M))` computes $`\mathcal O_2P`$ in normal form; `scale_kernel(M, A, -1)`
changes its sign; `expand` goes from the normal form to the polynomial $`J`$ ($`W_2=J\cdot P`$);
`adjoint_poly` gives the polynomial of $`W_2^*`$; `value_at_zero` evaluates at $`(0,0)`$; `M.normalize`
simplifies `pi*ipi`.

```python
import kernelcalculus as kc
from kernelcalculus import kahler_model, kahler_operators, apply, compute_all_J
M = kahler_model(1)
s = M.pi * M.z[0] * M.zb[0]
O = kahler_operators(M, -s**2/2 + s**3/3, 2)
A = apply(M, O[2], kc.kernel_P(M))
W2 = kc.inverse_L_perp(M, kc.scale_kernel(M, A, -1))
JW2 = kc.expand(M, W2)
F2 = M.normalize(JW2 + kc.adjoint_poly(M, JW2))
print(sorted(O))
print(A)
print(kc.projection_PN(M, A))
print(W2)
print(kc.value_at_zero(M, JW2))
print(kc.value_at_zero(M, F2))
print(F2 == compute_all_J(M, 2, O)[2])
```

Output (in order: the non-zero $`\mathcal O_r`$, $`\mathcal O_2P`$, $`\Lambda_2`$, $`W_2`$, $`W_2(0,0)`$,
$`F_2(0,0)`$, and the comparison with the automatic computation):

```
[2]
{(2,): -1/2*z1^2*pi, (1,): -z1^2*wb1*pi^2}
{}
{(2,): 1/16*z1^2, (1,): 1/4*z1^2*wb1*pi}
1/2
1
True
```

And the automatic computation of the next coefficients (to be run **right after** the previous block:
it reuses `M` and `s`):

```python
from kernelcalculus import kahler_bergman_coefficient
psi = -s**2/2 + s**3/3 - s**4/4
print([kahler_bergman_coefficient(M, psi, k) for k in (1, 2, 3)])
```

```
[1, 0, 0]
```

---

### Example 5 — ℂP²: $`b_1=3`$, $`b_2=2`$, $`b_3=0`$

**Statement.** For ℂP² endowed with Fubini–Study normalized by (M.1) (potential $`\log(1+\pi|z|^2)`$ in the
affine chart), $`P_p(x,x)=(p+1)(p+2)`$, hence
$`b_1=3`$, $`b_2=2`$ and $`b_k=0`$ for $`k\ge3`$.

**Proof.** $`\dim H^0(\mathbb{CP}^2,\mathcal O(p))=\binom{p+2}2`$ and $`\mathop{\mathrm{vol}}=\int\omega^2/2=\frac12`$;
by homogeneity $`P_p(x,x)=\binom{p+2}2\cdot2=p^2+3p+2`$. We recover $`b_1=3=\rho/2`$ with
$`\rho=n(n+1)=6`$. For $`b_2`$, Lu's formula gives the same value: in a unitary frame,
$`R_{i\bar jk\bar l}=\delta_{ij}\delta_{kl}+\delta_{il}\delta_{kj}`$ (constant holomorphic sectional curvature), so
$`|R|^2=12`$, $`|\mathrm{Ric}|^2=18`$, $`\rho^2=36`$, $`\Delta\rho=0`$ and $`b_2=(12-72+108)/24=2`$. $`\square`$

**Program.**

```python
from kernelcalculus import kahler_model, kahler_bergman_coefficient
M = kahler_model(2)
S = M.pi * (M.z[0]*M.zb[0] + M.z[1]*M.zb[1])
psi = -S**2/2 + S**3/3 - S**4/4
print([kahler_bergman_coefficient(M, psi, k) for k in (1, 2, 3)])
```

Output:

```
[3, 2, 0]
```

**In SageMath.** `CP(2).bergman(3)` displays `P_p(x0,x0) = p^2 + 3·p + 2 + O(p^-2)` (the zero term $`b_3`$ is not
displayed).

---

### Example 6 — The universal formula $`b_2=\frac13\Delta\rho`$ in dimension 1

**Statement.** In Kähler normal coordinates (U.1), in dimension 1,
```math
b_1=-2a_{22}=\tfrac12\rho,\qquad b_2=16a_{22}^2-12a_{33}=\tfrac13\Delta\rho .
```

**Proof.** This is the direct proof of [Universal formulas](Universal-formulas.md), §2: by weight and
rotation invariance, $`b_1=c\,a_{22}`$ and $`b_2=c_1a_{22}^2+c_2a_{33}`$, and the radial case (Watson's lemma)
gives $`c=-2`$, $`c_1=16`$, $`c_2=-12`$. Finally $`\rho(0)=-4a_{22}`$ and $`\Delta\rho(0)=48a_{22}^2-36a_{33}`$ (same §2). $`\square`$

**Program.** The program computes $`b_1`$, $`b_2`$ for **symbolic** coefficients $`a_{pq}`$
(Theorem 2.1), then looks for the coefficients $`x_j`$ such that $`b_2=x_1\Delta\rho+x_2\rho^2`$ (§3).
The functions `identifier` (identify) and `formel_vers_sympy` (formal to SymPy) keep their French names.

```python
from kernelcalculus import formal_bergman_coefficient
from kernelcalculus.invariants_dim1 import identifier, formel_vers_sympy
M, b1, symbols = formal_bergman_coefficient(1, 1)
M, b2, symbols = formal_bergman_coefficient(1, 2)
print(b1)
print(b2)
print(identifier(2, formel_vers_sympy(M, b2)))
```

Output (the last line: the coefficients found, the remainder of the identification, and the
list of undetermined coefficients):

```
-2*a2_2
16*a2_2^2 - 12*a3_3
({'Δρ': 1/3, 'ρ²': 0}, 0, [])
```

---

### Example 7 — A non-radial potential with parameters

**Statement.** Let $`\varphi=\pi|z|^2+c\,(z^2\bar z+z\bar z^2)+d\,|z|^4`$ with $`c,d`$ real. Then
```math
b_1(0)=\frac{2(c^2-\pi d)}{\pi^3},\qquad b_2(0)=\frac{16\,(4c^4-5\pi c^2d+\pi^2d^2)}{\pi^6}.
```

**Proof of the formula for $`b_1`$.** We have $`g=\partial\bar\partial\varphi=\pi+2c(z+\bar z)+4d|z|^2`$ (Lu's normalization). At
$`0`$: $`\partial\bar\partial\log g=\frac{4d}\pi-\frac{(2c)^2}{\pi^2}`$, so $`\rho(0)=-g^{-1}\partial\bar\partial\log g=\frac{4c^2}{\pi^3}-\frac{4d}{\pi^2}`$, and
$`b_1=\rho/2`$. $`\square`$

The formula for $`b_2`$ is checked in the same way with Lu's formula (§2 of
[Universal formulas](Universal-formulas.md)); this is what the test `tests_lu.py` does, for a more
general potential with parameters (terms of degrees 3 to 6) that contains this one.

**Program.**

```python
from kernelcalculus import kahler_model, kahler_bergman_coefficient, to_sympy
M = kahler_model(1, parameters=["c", "d"])
z, zb, c, d = M.z[0], M.zb[0], M.par["c"], M.par["d"]
psi = c*(z**2*zb + z*zb**2) + d*z**2*zb**2
print(to_sympy(M, kahler_bergman_coefficient(M, psi, 1)))
print(to_sympy(M, kahler_bergman_coefficient(M, psi, 2)))
```

(`to_sympy` converts the result, written with `pi` and `ipi`, into a SymPy expression with the true $`\pi`$;
SymPy displays powers with `**`.)

Output:

```
2*(c**2 - pi*d)/pi**3
16*(4*c**4 - 5*pi*c**2*d + pi**2*d**2)/pi**6
```

**In SageMath.** The parameters are declared with `var` and recognized automatically:

```python
c, d = var('c d')
Kahler(pi*z*zb + c*(z^2*zb + z*zb^2) + d*z^2*zb^2).bergman(2)
```

displays `P_p(x0,x0) = p + 2*c^2/pi^3 - 2*d/pi^2 + (64*c^4/pi^6 - 80*c^2*d/pi^5 + 16*d^2/pi^4)·p^-1 + O(p^-2)`,
the same coefficients in expanded form.

---

## C. Toeplitz operators and bundles

The last two examples use the two extensions of the method: Toeplitz operators $`T_{f,p}=P_pfP_p`$
([Toeplitz](Toeplitz.md)) and an auxiliary bundle $`E`$ ([Bundle E](Bundle-E.md)). In plain Python, both use the class
`KahlerExpansion`, which keeps the $`J_r`$ in memory; in SageMath, the class `Kahler`.

### Example 8 — Toeplitz operators on ℂP¹

**Statement.** On ℂP¹ endowed with Fubini–Study (potential $`\varphi=\log(1+\pi|z|^2)`$), at the point $`z=0`$:
```math
b_{1,|z|^2}(0)=\frac1\pi,\qquad C_1(z,\bar z)=-\frac1\pi-2|z|^2+O(|z|^4),\qquad C_2(z,\bar z)(0)=\frac2\pi .
```

**Proof.** Here $`g=\partial\bar\partial\varphi=\pi(1+\pi|z|^2)^{-2}`$ and $`\rho=2`$. By [MM12, Theorems 0.1 and 0.3], written
with $`g`$ (formulas (T.5)–(T.6) of the page [Toeplitz](Toeplitz.md)): $`b_{1,f}(0)=\frac\rho2f(0)+\Delta f(0)=0+g(0)^{-1}=\frac1\pi`$;
$`C_1(z,\bar z)=-g^{-1}\partial z\,\bar\partial\bar z=-(1+\pi|z|^2)^2/\pi`$; and, since $`\partial\log g(0)=0`$, $`\nabla^2z(0)=0`$, so
$`C_2(z,\bar z)(0)=\rho\,g(0)^{-1}=2/\pi`$. $`\square`$

**Program.** The program does not know these formulas: it computes the kernels (Proposition 3.2 of the
page [Toeplitz](Toeplitz.md)). The commands are described in [Toeplitz](Toeplitz.md), §6. The last line checks that
$`T_{\bar z}T_z=T_{\bar zz}`$ (since $`z`$ preserves holomorphic sections), that is $`C_1(\bar z,z)=C_2(\bar z,z)=0`$.

```python
from kernelcalculus import kahler_model, KahlerExpansion
M = kahler_model(1)
z, zb, pi = M.z[0], M.zb[0], M.pi
s = pi * z * zb
psi = -s**2/2 + s**3/3 - s**4/4 + s**5/5          # ℂP¹: φ = log(1 + π|z|²)
X = KahlerExpansion(M, psi)
print(X.toeplitz(z * zb, 1))           # b_{1,f}(0),  f = |z|²
print(X.product(z, zb, 1))             # C_1(z, z̄)(0)
print(X.product(z, zb, 1, degree=2))   # degree-2 jet of C_1(z, z̄) at 0
print(X.product(z, zb, 2))             # C_2(z, z̄)(0)
print(X.product(zb, z, 1), X.product(zb, z, 2))
```

Output:

```
ipi
-ipi
-2*z1*zb1 - ipi
2*ipi
0 0
```

How to read it: `ipi` $`=1/\pi`$; `z1`, `zb1` $`=z,\bar z`$; the third line is the degree-2 jet of $`C_1(z,\bar z)`$,
a polynomial in $`z,\bar z`$. These are the values of the statement.

**In SageMath.** With `T = CP(1).T`: `T(z*zb).kernel(1)` displays `T_{z1*zb1,p}(x0,x0) = 1/pi + O(p^-1)`;
`T(z) * T(zb)` displays the expansion with $`C_0=z_1\bar z_1`$, $`C_1=-2z_1\bar z_1-\frac1\pi`$, $`C_2=6z_1\bar z_1+\frac2\pi`$
(each up to $`O(|z|^3)`$); `T(zb) * T(z)` gives $`C_1=C_2=O(|z|^3)`$, that is, zero jets. The same computation, step by step:
[Using the program in SageMath](Using-SageMath.md), §5, Steps 4–5.

---

### Example 9 — A bundle $`E`$ of rank 2

**Statement.** On ℂP¹ (Fubini–Study), let $`E=L^m\oplus L`$, endowed with the direct sum metric, but written
in the holomorphic frame $`e'=e\,B`$, $`B=\begin{pmatrix}1&z\\0&1\end{pmatrix}`$ (so that the Gram matrix
$`H_E=B^*\mathop{\mathrm{diag}}(e^{-m\varphi},e^{-\varphi})B`$ is not diagonal). Then
$`b_1(0)=\mathop{\mathrm{diag}}(1+m,2)`$ and $`b_k=0`$ for $`k\ge2`$.

**Proof.** $`H^0(L^p\otimes E)=H^0(L^{p+m})\oplus H^0(L^{p+1})`$, orthogonally; by homogeneity,
$`P_p(x,x)=\mathop{\mathrm{diag}}(p+m+1,\ p+2)`$ in an orthonormal frame adapted to the direct sum. At $`z=0`$,
$`B(0)=I`$: the frame $`e'(0)`$ is this frame. $`\square`$

**Program.** In SageMath the Gram matrix is written directly with `exp` and `log`; the program takes its Taylor
expansion itself:

```python
m = var('m')
phi = log(1 + pi*z*zb)
B, Bstar = matrix([[1, z], [0, 1]]), matrix([[1, 0], [zb, 1]])    # B and B* (z̄ is written zb)
HE = Bstar * diagonal_matrix([exp(-m*phi), exp(-phi)]) * B
Kahler(phi, HE=HE).bergman(2)
```

Output (as text; with `%display latex` the matrices are typeset):

```
P_p(x0,x0) = [[1, 0], [0, 1]]·p + [[m + 1, 0], [0, 2]] + O(p^-2)
```

(the zero term $`b_2`$ is not displayed; `Kahler(phi, HE=HE).bergman(2)[2]` is the zero matrix). The same
computation in plain Python, with the Taylor expansions of $`e^{-m\varphi}`$ and $`e^{-\varphi}`$ written by hand, is given
and explained on the page [Bundle E](Bundle-E.md), §4.
