# Kähler case in dimension 1 ($`\mathcal O_2`$ of the book): `kahler.py`

## Assumptions

- $`X`$ Kähler of complex dimension $`n = 1`$, $`\omega = \frac{\sqrt{-1}}{2\pi}R^L`$,
  $`g^{TX} = \omega(\cdot, J\cdot)`$;
- $`E`$ trivial.

Then $`a_1 = 2\pi`$ (4.1.99) and Theorem 4.1.25 gives $`\mathcal O_1 = 0`$ and an explicit $`\mathcal O_2`$ (4.1.100).

## Translation of $`\mathcal O_2`$ into $`z, \bar z, b, b^+`$

Notation: $`K_0 = \langle R^{TX}(\partial_z,\partial_{\bar z})\partial_z, \partial_{\bar z}\rangle`$
($`\mathbb C`$-bilinear form induced by $`g^{TX}`$). This is **not** the scalar curvature $`\rho`$ of the other
pages: $`\rho=r^X/4\pi=2K_0/\pi`$ (see [Conventions](Conventions-and-limitations.md)). We use:
- $`\nabla_{0,\partial_z} = -b/2`$, $`\nabla_{0,\partial_{\bar z}} = b^+/2`$ (4.1.73);
- $`\sum_i e_i\otimes e_i = 2(\partial_z\otimes\partial_{\bar z} + \partial_{\bar z}\otimes\partial_z)`$ (since $`\langle\partial_z,\partial_{\bar z}\rangle = \frac12`$);
- $`R^{TX}(\partial_z,\partial_{\bar z})\partial_z = 2K_0\,\partial_z`$, $`R^{TX}(\partial_z,\partial_{\bar z})\partial_{\bar z} = -2K_0\,\partial_{\bar z}`$ ($`R^{TX}`$ is an antisymmetric (1,1)-form);
- $`R = z\partial_z + \bar z\partial_{\bar z}`$ (radial vector field).

| Term of (4.1.100) | Translation |
|---|---|
| $`\frac13\langle R^{TX}(R,e_i)R, e_j\rangle\nabla_{0,e_i}\nabla_{0,e_j}`$ | $`\frac{K_0}3\big[z^2 b^2 + z\bar z(bb^+ + b^+b) + \bar z^2(b^+)^2\big]`$ |
| $`\frac13\langle R^{TX}(R,e_k)e_k, e_j\rangle\nabla_{0,e_j}`$ | $`\frac{2K_0}{3}(\bar z b^+ - z b)`$ |
| $`\frac\pi3\langle R^{TX}(z,\bar z)R, e_j\rangle\nabla_{0,e_j}`$ | $`-\frac{\pi K_0}{3}z\bar z(zb + \bar z b^+)`$ |
| $`-\frac{r^X}{6}`$ | $`-\frac{4K_0}{3}`$ |

The last row uses $`r^X = 8K_0`$, which follows from the last equality of
(4.1.110) for $`n = 1`$. The coefficient $`\pi/3`$ of the third row is
confirmed by the term $`-\frac\pi3\langle R^{TX}(z,\bar z)z, \partial_{\bar z_j}\rangle b_j`$ of (4.1.109).

> This translation was done **by hand**. It is checked: $`\mathcal O_2`$ is
> formally self-adjoint, we recover the $`b_1`$ of the book, and the test `tests_cp1_torique.py`
> compares $`b_1`$ with a direct numerical extraction from $`P_p(x,x)`$ on ℂP¹ endowed with a
> non-homogeneous toric metric (discrepancy ≤ 10⁻⁸). This hand-written $`\mathcal O_2`$ is only used for
> $`b_1`$; for the next $`b_k`$, the program computes all the $`\mathcal O_r`$ automatically
> (see below).

## Result

```python
from kernelcalculus.kahler import modele_kahler_dim1, operateurs_kahler_dim1
from kernelcalculus import bergman_coefficient
M = modele_kahler_dim1()
print(bergman_coefficient(M, 1, operateurs_kahler_dim1(M)))    # ipi*K0
```

that is $`b_1 = K_0/\pi = r^X/(8\pi)`$, in agreement with (4.1.8) for $`E`$ trivial.

In these lines: `modele_kahler_dim1()` (French name) creates the model $`n=1`$, $`a_1=2\pi`$, with the parameter `K0`;
`operateurs_kahler_dim1(M)` (French name) returns the dictionary `{2: O_2}` (the table above, written with the
letters `z(0)`, `zb(0)`, `b(0)`, `bp(0)` of [Layer 2](Layer-2.md)); `bergman_coefficient(M, 1, O)` computes
$`J_2`$ by Proposition 6.1 and returns $`b_1=J_2(0,0)\,P(0,0)`$. The result `ipi*K0` reads $`K_0/\pi`$.
For ℂP¹ endowed with the Fubini–Study metric of area 1, $`r^X = 8\pi`$ and therefore $`b_1 = 1`$,
which is consistent with $`\dim H^0(\mathbb{CP}^1, \mathcal O(p)) = p + 1`$.

## Going further ($`b_2`$, $`b_3`$, …)

Computing $`b_k`$ requires $`\mathcal O_3,\dots,\mathcal O_{2k}`$. Rather than translating them by hand from the
geodesic coordinates of the book, `geometrie.py` (geometry) obtains them automatically from a Kähler
potential in holomorphic coordinates: see [Computing b_k](Computing-bk.md). The $`\mathcal O_2`$ of this
page remains useful as an independent check (`tests_mutualisation.py`).
