# Conventions and current limitations

This page collects the normalizations used by the program (they differ between Ma–Marinescu, Z. Lu and the book of
T. Barron, and a factor $`2\pi`$ is easily lost), the form in which the data are given and the results returned, and
what the program cannot do yet.

## Conventions of the model (those of Ma–Marinescu 2007)

| Object | Convention |
|---|---|
| Complex coordinates | $`z_j = Z_{2j-1} + iZ_{2j}`$; $`w = z'`$ (second variable of the kernel); $`\lvert z\rvert^2=\sum_j\lvert z_j\rvert^2=\lvert Z\rvert^2`$ |
| Norm of vectors | $`\lvert\partial_{z_j}\rvert^2 = \frac12`$ for $`g^{TX}`$ (4.1.71) |
| Operators | $`b_j = -2\partial_{z_j} + \frac{a_j}{2}\bar z_j`$, $`b_j^+ = 2\partial_{\bar z_j} + \frac{a_j}{2}z_j`$ |
| Kernels | with respect to the Lebesgue measure $`dZ'`$ of $`\mathbb R^{2n}`$ |
| Kähler case | $`\omega = \frac{\sqrt{-1}}{2\pi}R^L`$, $`g^{TX}=\omega(\cdot,J\cdot)`$, $`a_j = 2\pi`$ |

## Kähler geometry: two normalizations

The pages [Mathematics](Mathematics.md), [Kähler case](Kahler-case.md), [Computing b_k](Computing-bk.md) and
[General formulas](General-formulas.md) (default style) use the notation of Ma–Marinescu; the page
[Universal formulas](Universal-formulas.md) uses that of Z. Lu (*Amer. J. Math.* 122, 2000). In both cases $`\omega=\frac{i}{2\pi}\partial\bar\partial\varphi`$, where
$`\lvert e_L\rvert^2=e^{-\varphi}`$, and the Bergman kernel is taken with respect to the volume $`\omega^n/n!`$.

| Quantity | Ma–Marinescu | Lu | Relation |
|---|---|---|---|
| Metric | $`g^{TX}_{i\bar j}=g^{TX}(\partial_i,\partial_{\bar j})=\frac1{2\pi}\partial_i\partial_{\bar j}\varphi`$ | $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$ | $`g_{i\bar j}=2\pi\,g^{TX}_{i\bar j}`$ |
| Scalar curvature | $`r^X`$ (Riemannian) | $`\rho=g^{i\bar j}\mathrm{Ric}_{i\bar j}`$ | $`\rho=r^X/4\pi`$ |
| First coefficient | $`b_1=r^X/8\pi`$ | $`b_1=\rho/2`$ | |
| ℂPⁿ, Fubini–Study | $`r^X=4\pi n(n+1)`$ | $`\rho=n(n+1)`$, $`\mathrm{Ric}=(n+1)g`$ | $`b_1=n(n+1)/2`$ |

**Dimension 1, page [Kähler case](Kahler-case.md).** There we also use
$`K_0=\langle R^{TX}(\partial_z,\partial_{\bar z})\partial_z,\partial_{\bar z}\rangle`$ (name `K0` in the program); then
$`r^X=8K_0`$, $`\rho=2K_0/\pi`$ and $`b_1=K_0/\pi`$.

Throughout the wiki, the letter $`\rho`$ denotes **only** Lu's scalar curvature. With
$`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$, the Laplacian is $`\Delta f=g^{\bar ji}\partial_i\partial_{\bar j}f`$; it is related to that
of [MM12] by $`\Delta_{MM}=-4\pi\Delta`$ (page [Toeplitz](Toeplitz.md), §4). Exception: on the page
[General formulas](General-formulas.md), in its default style, $`\Delta`$ is $`\Delta_{MM}`$ (positive Laplacian of $`g^{TX}`$), as in
Ma–Marinescu.

## What the user gives, what the program returns

The data and the results, with their normalizations:

| Object | Convention in the program |
|---|---|
| Coordinates | holomorphic, centred at the point $`x_0`$ under study; `M.z[i]` is $`z_{i+1}`$ (Python indices starting at 0) |
| Potential | $`\varphi=\pi\lvert z\rvert^2+\psi`$, the user gives `psi` ($`\psi=O(\lvert z\rvert^3)`$, real); hence $`a_j=2\pi`$ and $`g^{TX}(x_0)`$ standard ($`g^{TX}_{i\bar j}(x_0)=\delta_{ij}/2`$, $`g_{i\bar j}(x_0)=\pi\,\delta_{ij}`$) |
| Volume, expansion | $`dv_X=\omega^n/n!`$; $`P_p(x,x)=\sum_kb_k\,p^{n-k}`$; `bergman(k)` and `kahler_bergman_coefficient(M, psi, k)` (French name `coefficient_bergman_kahler`) return $`b_k(x_0)`$ |
| Toeplitz | $`T_{f,p}(x,x)=\sum_kb_{k,f}\,p^{n-k}`$, $`T_{f,p}T_{g,p}=\sum_kp^{-k}T_{C_k(f,g),p}`$; `toeplitz(f, k)`, `composition(f, g, k)`, `product(f, g, k, degree)` (French name `produit(f, g, k, degre)`) |
| Bundle $`E`$ | `HE` is the Gram matrix $`H_E(z)_{kl}=h^E(e_l,e_k)`$ in a **holomorphic** frame, with $`H_E(x_0)=I`$; matrix symbols are written in this frame; the results at $`x_0`$ are in the frame $`e(x_0)`$ (orthonormal), the jets of $`C_k`$ in the holomorphic frame. The internal computation is done in the **unitary** frame $`e\,H_E^{-1/2}`$ |
| Results | exact polynomials in `pi`, `ipi` ($`=1/\pi`$) and parameters ($`q\times q`$ matrices if $`E`$ is given); `to_sympy` (French name `en_sympy`) translates them with the true $`\pi`$ |
| Universal formulas | Kähler normal coordinates $`u`$: $`\varphi=\lvert u\rvert^2+\sum a_{\alpha\bar\beta}u^\alpha\bar u^\beta`$ (Lu's normalization, model $`a_j=2`$, no $`\pi`$); parameters `a2_3` $`=a_{2\bar3}`$, etc. |

**Internal** variables (which the user does not handle, but which appear in the code):

| Variable | Meaning |
|---|---|
| `t` | $`t=1/\sqrt p`$, parameter of the expansion $`\mathcal L_t=\mathcal L+\sum_rt^r\mathcal O_r`$; a monomial of $`\psi`$ of degree $`d`$ is multiplied by $`t^{d-2}`$, a monomial of a symbol or of $`H_E`$ of degree $`d`$ by $`t^d`$ |
| internal model, `s`, `r` | the computation is done without $`\pi`$, in the coordinates $`u=\sqrt\pi\,z`$ ($`a_j=2`$), with $`s=\pi^{-1/2}`$, $`r=s^{-1}`$: see [Mathematics](Mathematics.md), Remark 7.3, and [Computing b_k](Computing-bk.md), §4 |
| `ipi` | $`1/\pi`$; in a model created with `with_pi=True` (including `kahler_model`), `pi*ipi` is simplified to 1 |

## Current limitations

- **Complex coefficients**: supported through pairs of conjugate parameters
  (`conjugates=[("c", "cb")]`) or through the parameter `I` ($`I^2=-1`$, option `with_i=True`). With `I`,
  the computations are slower (simplification of $`I^2`$ at each step).
- **Kähler case** ($`\omega=\frac{\sqrt{-1}}{2\pi}R^L`$) only. The function `kahler_bergman_coefficient`
  (`geometrie.py`) handles $`E`$ trivial; for a bundle $`E`$, use `KahlerExpansion(M, psi, HE=...)` (French name `DeveloppementKahler`).
  Real potential (its coefficients may be complex); quadratic part normalized to
  $`\pi\lvert z\rvert^2`$.
- **Expression in terms of curvature invariants**: done in dimension 1 for $`k\le4`$; in dimension
  $`n\ge2`$, $`b_k`$ is given in terms of the coefficients of the potential in normal coordinates
  (see [Universal formulas](Universal-formulas.md)). Experimental: $`b_k`$, $`b_{k,f}`$ and $`C_k(f,g)`$ in terms
  of the curvature in any dimension, by another method (in practice up to $`k\approx6`$;
  [General formulas](General-formulas.md)).
- **Cost**: polynomial in $`k`$, but growing quickly with $`n`$ (computing times: [Computing b_k](Computing-bk.md), §5).
- **Bundle $`E`$**: supported (metric $`h^E`$ given by its Gram matrix in a holomorphic
  frame, normalized by $`h^E(x_0)=I`$); see [Bundle E](Bundle-E.md). Slower than $`E`$ trivial
  (matrix coefficients).
- **Toeplitz**: $`b_{k,f}`$, $`b_{k,f,g}`$ and the jets of $`C_k(f,g)`$ at a point; no
  universal formulas (generic symbols) expressed in terms of curvature yet, except the experimental
  $`b_{k,f}`$ and $`C_k(f,g)`$ of [General formulas](General-formulas.md). See [Toeplitz](Toeplitz.md).
- **SageMath interface** ([Using the program in SageMath](Using-SageMath.md)): computations at the point $`x_0=0`$ of the
  chart only (to study another point, recentre the potential); symbols must be smooth at $`x_0`$ (their Taylor
  expansion is used); constants ($`e`$, $`\sqrt2`$, $`\log2`$) and free parameters are recognized automatically by `Kahler`,
  but not by the lower-level `SageExpansion`, where every parameter must be declared.
