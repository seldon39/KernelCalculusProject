# Kernel Calculus

This project is an **exact computer algebra** program for the asymptotic expansion of the
Bergman kernel and of Toeplitz operators on a Kähler manifold. It implements the algorithm of X. Ma and
G. Marinescu (*Holomorphic Morse inequalities and Bergman kernels*, Birkhäuser 2007, §4.1.7
and §7.1): Taylor expansion of the rescaled operator, then algebraic computation of the
coefficients by means of the Bergman kernel of the model.

## What is computed

Let $`X`$ be a compact Kähler manifold of complex dimension $`n`$ and $`L`$ a positive Hermitian line bundle on $`X`$.
For each integer $`p`$, the holomorphic sections of $`L^p`$ form a finite-dimensional space; if $`(s_j)`$ is an
orthonormal basis of it, the **Bergman kernel** on the diagonal is
```math
P_p(x,x)=\sum_j|s_j(x)|^2 .
```
As $`p\to\infty`$ it has an asymptotic expansion
```math
P_p(x,x)\sim\sum_{k\ge0}b_k(x)\,p^{n-k},\qquad b_0=1,
```
and each coefficient $`b_k(x)`$ depends only on the Taylor expansion of the metric at $`x`$, up to a finite order.
Computing the $`b_k`$ is the main purpose of the program.

**Without Kähler geometry.** In dimension 1, near a point $`x_0=0`$ of $`\mathbb C`$, the metric is given by a real
function $`\varphi(z)=\pi|z|^2+\psi(z,\bar z)`$ (the *Kähler potential*). Consider the holomorphic functions $`s`$ that are
square-integrable for the weight $`e^{-p\varphi}`$ (with respect to the measure $`\frac{i}{2\pi}\partial\bar\partial\varphi`$), and an
orthonormal basis $`(s_j)`$ of this space. Then $`P_p(0,0)=\sum_j|s_j(0)|^2\sim\sum_kb_k\,p^{1-k}`$, and the numbers $`b_k`$
depend only on the Taylor polynomial of $`\varphi`$ at $`0`$. The program takes this Taylor polynomial and returns
the $`b_k`$, exactly. (On a compact manifold, the functions are sections of a line bundle and the space is
finite-dimensional; the local result is the same.)

The same method gives the **Toeplitz operators** $`T_{f,p}=P_p\,f\,P_p`$, where $`f`$ is a function on $`X`$ (the *symbol*):
the expansion of their kernel on the diagonal, and the functions $`C_k(f,g)`$ such that
$`T_{f,p}T_{g,p}=\sum_kp^{-k}T_{C_k(f,g),p}`$. The words used on these pages are collected in the [Glossary](Glossary.md).

## What the program does

In the Kähler case ($`\omega=\frac{\sqrt{-1}}{2\pi}R^L`$):

1. **Value of $`b_k`$ at a point, for every $`k`$**, from the Taylor expansion of the Kähler potential
   in a holomorphic chart. The coefficients of the potential may be numbers or
   symbolic parameters.
2. **Universal formula for $`b_k`$** in terms of the coefficients of the potential in Kähler normal
   coordinates, in any dimension.
3. **Arbitrary auxiliary bundle $`E`$**: $`b_k(x)\in\mathop{\mathrm{End}}(E_x)`$ (see [Bundle E](Bundle-E.md)).
4. **Toeplitz operators** $`T_{f,p}=P_pfP_p`$: coefficients $`b_{k,f}`$ of the kernel on the diagonal, of the
   composition $`T_{f,p}T_{g,p}`$, and Taylor expansion of the $`C_k(f,g)`$ of the product
   $`T_{f,p}T_{g,p}=\sum_kp^{-k}T_{C_k(f,g),p}`$ (see [Toeplitz](Toeplitz.md)).
5. **In dimension 1, expression of $`b_k`$ in terms of the scalar curvature** and its derivatives,
   for example
   $`b_2=\tfrac13\Delta\rho,\ b_3=\tfrac18\Delta^2\rho-\tfrac5{24}\rho\,\Delta\rho-\tfrac5{24}|\partial\rho|^2`$,
   as well as $`b_4`$; here $`\rho=r^X/4\pi`$ is the scalar curvature normalized as in Z. Lu (see
   [Universal formulas](Universal-formulas.md) and the table of normalizations in
   [Conventions and limitations](Conventions-and-limitations.md)).
6. **Experimental: general formulas in any dimension.** $`b_k`$, $`b_{k,f}`$ and $`C_k(f,g)`$ in terms of the
   curvature, for every Kähler manifold, in the notation of Ma–Marinescu, and their value on a given manifold
   (see [General formulas](General-formulas.md)).

All computations are **exact** (rational numbers and symbolic $`\pi`$). The results are
checked against independent computations: ℂPⁿ, radial metrics (Laplace's method),
Z. Lu's formula for $`b_2`$, direct numerical computation of the Bergman kernel for non-homogeneous
toric metrics on ℂP¹ and ℂP² (see [Tests](Tests.md)).

## Where to start?

Three reading paths.

**1. You are a mathematician and want to understand the method and the results.**
[Mathematics of the kernel calculus](Mathematics.md) (setting, statements, proofs) →
[Worked examples](Examples.md) (each statement proved by hand, then computed) →
[Universal formulas](Universal-formulas.md) → [General formulas](General-formulas.md) → [Toeplitz](Toeplitz.md) → [Bundle E](Bundle-E.md) →
[Examples from Barron's book](Barron-examples.md) (sphere and torus) → [Tests and checks](Tests.md) →
[Conventions and limitations](Conventions-and-limitations.md).

**2. You want to use the program.**
[Installation](Installation.md) → [Using the program in SageMath](Using-SageMath.md) (the recommended route:
§2 explains the principles, §3 the commands, §5 is a guided session on the sphere) →
[Python basics](Python-basics.md) §1–5 and [Using the program from an editor](Using-an-editor.md) (if you work
without SageMath) → [Computing b_k](Computing-bk.md).

**3. You want to read or modify the code.**
[Python basics](Python-basics.md) §6–13 → [Architecture](Architecture.md) → [Layers 0 and 1](Layers-0-and-1.md) →
[Layer 2](Layer-2.md) → [Kähler case](Kahler-case.md).

## A first computation

Take the radial potential $`\varphi=f(\pi|z|^2)`$ with $`f(s)=s+as^2+bs^3`$, where $`a`$, $`b`$ are symbolic parameters.
The program finds $`b_1=-2a`$ and $`b_2=16a^2-12b`$.

**In SageMath** (after `sage -pip install -e .`, see [Using the program in SageMath](Using-SageMath.md), §1):

```python
from kernelcalculus.sagemath import *
z, zb = coordinates()
a, b = var('a b')
s = pi*z*zb
X = Kahler(s + a*s^2 + b*s^3)
X.bergman(2)
```

displays `P_p(x0,x0) = p - 2*a + (16*a^2 - 12*b)·p^-1 + O(p^-2)` (as a formula with `%display latex`).
The commands of this interface are explained in [Using the program in SageMath](Using-SageMath.md), §3–4.

**In plain Python** (after `pip install -e .`, see [Installation](Installation.md)):

```python
from kernelcalculus import kahler_model, kahler_bergman_coefficient
M = kahler_model(n=1, parameters=["a", "b"])
s = M.pi * M.z[0] * M.zb[0]
psi = M.par["a"] * s**2 + M.par["b"] * s**3        # φ = π|z|² + ψ
print(kahler_bergman_coefficient(M, psi, 2))
```

returns `16*a^2 - 12*b`. Here `M` is the *model*: it contains
the variables `M.z[0]` $`=z`$, `M.zb[0]` $`=\bar z`$, `M.pi` $`=\pi`$ and the declared parameters, `M.par["a"]`
$`=a`$; `psi` is $`\psi=\varphi-\pi|z|^2`$ (see the [Glossary](Glossary.md)).

The commands have English names (`kahler_model`, `kahler_bergman_coefficient`, `KahlerExpansion`…);
the original French names (`modele_kahler`, `coefficient_bergman_kahler`, `DeveloppementKahler`…)
still work.

## Project status

Installable Python package (`pip install -e .`), version 0.2. Kähler case, with an arbitrary
bundle $`E`$; Bergman kernel and Toeplitz operators. The expression of the coefficients in terms of
curvature invariants is done in dimension 1 for the Bergman kernel and, experimentally, in any dimension
for $`b_k`$, $`b_{k,f}`$ and $`C_k(f,g)`$ ($`E`$ trivial; [General formulas](General-formulas.md)). See
[Conventions and limitations](Conventions-and-limitations.md).
