# Operators and layer 2: `operateurs.py` (operators) and `recurrence.py` (recursion)

This page explains how the program represents the operators $`\mathcal O_r`$ and how it computes
the $`J_r`$ ($`F_r=J_rP`$) of Proposition 6.1 of [Mathematics](Mathematics.md). The functions are given under
their English names, importable from the top level of the package; the files use the French names,
given in parentheses the first time. Useful Python
notions: overloading of the operators `+`, `-`, `*` and classes ([Python basics](Python-basics.md) §7–8),
generators (§10).

## `operateurs.py`: writing an operator as on paper

An operator is a sum of terms `coefficient · word`, where a word is a
product of letters $`z_i`$, $`\bar z_i`$, $`b_i`$, $`b_i^+`$. It is built with
the functions `z(i)`, `zb(i)`, `b(i)`, `bp(i)` (indices starting at 0) and the
operations `+`, `-`, `*`:

```python
from kernelcalculus import z, zb, b, bp
from kernelcalculus import Model
M = Model(n=1, a=[(3, 2)], parameters=["eps"])          # eps: parameter declared in the model
eps = M.par["eps"]
O = (eps / 2) * (b(0) * z(0) + zb(0) * bp(0))     # ε/2 (b₁ z₁ + z̄₁ b₁⁺)
```

(`eps` is a parameter declared in the model, as in the complete example at the end of the page.)
The letters are **scalar**: they do not depend on the model, and the value of $`a_i`$ only comes in
when they are applied to a kernel (function `apply(M, O, K)`, French name `appliquer`). A
coefficient (number, or polynomial in `pi`, `ipi`, parameters) commutes with all the letters.

**Beware of the order**: `b(0) * z(0)` is the composition $`b_1\circ z_1`$,
that is "multiply by $`z_1`$, *then* apply $`b_1`$". Words are
read from right to left, as in mathematics.

Internally, an `Operator` (French name `Operateur`) is a dictionary `{word: coefficient}` (attribute `O.termes`), where a word
is a tuple of letters, for example `(('b', 0), ('z', 0))`. The possible letters are `('z', i)`,
`('zb', i)`, `('b', i)`, `('bp', i)` and `('m', e)`: multiplication by the monomial $`z^a\bar z^b`$,
`e = (a_1, …, a_n, b_1, …, b_n)` (function `monomial(e)`, French name `monome`); this last letter is the one produced by
the automatic computation of the $`\mathcal O_r`$ ([Computing b_k](Computing-bk.md), §2, Step 1).

| Function / method | Role |
|---|---|
| `O.adjoint(M)` | formal adjoint for the Lebesgue measure: reverses the word, swaps $`z\leftrightarrow\bar z`$, $`b\leftrightarrow b^+`$, $`z^a\bar z^b\leftrightarrow z^b\bar z^a`$, and conjugates the coefficients (`M.conjugate_coefficients`); without `M`, the coefficients are assumed real |
| `apply(M, O, K)` | applies $`O`$ to the kernel $`K`$ (letters from right to left, see [Layers 0 and 1](Layers-0-and-1.md)) |

## `recurrence.py`: two methods to compute $`F_r`$

| Method | Function | Cost | Use |
|---|---|---|---|
| **Eigen-subspace** (Rayleigh–Schrödinger) | `compute_all_J(M, R, O)` (French name `calculer_tous_J`; returns the list `[J_0, …, J_R]`), and `compute_J(M, r, O)` (French name `calculer_J`) by default | polynomial in $`r`$ | normal method |
| Expansion in words + residues | `calculer_J_mots` (French name only, in `recurrence.py`), or `compute_J(M, r, O, method="mots")` | exponential in $`r`$ | reference for the tests |

Both give **exactly** the same polynomials $`J_r`$ (`tests_mutualisation.py`).
In both cases, the input `O` is a dictionary `{j: O_j}` of the **nonzero** $`\mathcal O_j`$ (a
missing $`\mathcal O_j`$ is 0; a constant $`\mathcal O_j`$ can be given as a plain number or
polynomial), and `M` is a model (`Model` or `kahler_model`) which fixes the $`a_i`$.

## Method 1: the eigen-subspace (shared, "mutualisée")

### The idea

Rather than computing the projector $`\Pi(t)`$ directly (which produces a sum of
words whose number explodes), we first build the **subspace** onto which it projects.

We look for a map $`W(t) = P + \sum_{r\ge1} t^r W_r`$ which sends the image of $`P`$ onto
the spectral subspace of $`\mathcal L_t`$ associated with the eigenvalues close to 0:
```math
\mathcal L_t\,W = W\,\Lambda,\qquad \Lambda = P\Lambda P,\qquad PW_r = 0\ (r\ge1).
```
($`\Lambda`$ plays the role of a "matrix" of $`\mathcal L_t`$ restricted to the subspace; the
condition $`PW_r = 0`$ fixes the choice of $`W`$.)

### The equations

We substitute $`\mathcal L_t = \mathcal L + \sum_j t^j\mathcal O_j`$ and identify the coefficients of
$`t^r`$. Applying $`P`$ (which kills $`\mathcal L`$ and the $`W_r`$, $`r\ge1`$), then $`P^\perp`$:
```math
\Lambda_r = P\sum_{j=1}^{r}\mathcal O_j W_{r-j},\qquad
W_r = \mathcal L^{-1}P^\perp\Big(\sum_{j=1}^{r-1}W_{r-j}\Lambda_j - \sum_{j=1}^{r}\mathcal O_jW_{r-j}\Big).
```
Each $`W_r`$ only depends on the previous ones: they are computed in the order $`r = 1, 2, \dots`$

### The projector

The **orthogonal** projector onto the image of $`W`$ is $`\Pi = W(W^*W)^{-1}W^*`$ (the
classical formula for the projection onto the image of an injective map). In series:
- $`W^*W = P + \sum_r t^r N_r`$, with $`N_r = \sum_{a+b=r}W_a^*W_b`$;
- $`(W^*W)^{-1} = \sum_r t^r S_r`$, with $`S_0 = P`$ and $`S_r = -\sum_{j=1}^r N_jS_{r-j}`$;
- $`F_r = \Pi_r = \sum_{a+b+c=r} W_a S_b W_c^*`$ (computed via $`T_m = \sum_{a+b=m}W_aS_b`$).

The spectral projector of Ma–Marinescu is orthogonal (the operator is self-adjoint),
so $`\Pi_r`$ is indeed their $`F_r`$.

**Check for $`r = 1`$:** $`W_1 = -\mathcal L^{-1}P^\perp\mathcal O_1P`$, $`N_1 = PW_1 + W_1^*P = 0`$,
hence $`F_1 = W_1 + W_1^*`$: this is the formula of Theorem 4.1.22.

**In the code** (`compute_all_J`, steps numbered 1 to 3 in the file): the list `NF[r]`
contains the normal form of $`W_r`$, `JW[r]` its polynomial ($`W_r=J\cdot P`$), `JL[r]` that of
$`\Lambda_r`$; then `JWs[a]` is the polynomial of $`W_a^*`$ (`adjoint_poly`), `N[r]` and `S[r]` those of
$`N_r`$ and $`S_r`$, `T[m]` that of $`T_m`$, and the returned value is the list of the polynomials of
$`\Pi_0,\dots,\Pi_R`$. Each product of operators $`AB`$ between kernels $`J_AP`$, $`J_BP`$ is computed
by `compose(M, J_A, J_B)` $`=\mathcal K[J_A,J_B]`$.

### Why it is faster

All these objects are kernels $`J\cdot P`$. Each $`W_r`$ is kept in two forms: the
normal form (to apply $`\mathcal O_j`$ and $`\mathcal L^{-1}P^\perp`$) and the polynomial $`J`$ (to
compose with `compose`). About $`r^2`$ applications of operators and $`r^3`$
compositions are needed, instead of thousands of words (3,116 for $`F_6`$, 68,032 for $`F_8`$).

## Method 2: the expansion in words (reference)

This method programs the formula of the book directly: the recursion (4.1.89) and the contour
integral (4.1.91) (recalled in §2 of [Mathematics](Mathematics.md)). With
$`G(\lambda)=P/\lambda+(\lambda-\mathcal L)^{-1}P^\perp`$, they are equivalent to
```math
F_r=\mathop{\mathrm{Res}}_{\lambda=0}\sum_{j_1+\dots+j_s=r}G\,\mathcal O_{j_1}\,G\,\mathcal O_{j_2}\cdots\mathcal O_{j_s}\,G ,
```
and, near $`0`$, $`(\lambda-\mathcal L)^{-1}P^\perp=-\sum_{m\ge0}\lambda^m\mathcal L^{-(m+1)}P^\perp`$ (holomorphic). A word
containing $`k\ge1`$ factors $`P/\lambda`$ and $`q`$ factors of the other type therefore has as residue the coefficient of
$`\lambda^{k-1}`$ of the product of the $`q`$ series, that is $`(-1)^q\sum_{m_1+\dots+m_q=k-1}`$ (word where the $`i`$-th
factor becomes $`\mathcal L^{-(m_i+1)}P^\perp`$); words without $`P`$ have zero residue. This reasoning is
written at the top of the file `recurrence.py`.

### Input

The same as for method 1: a dictionary `O = {j: O_j}` of the nonzero operators $`\mathcal O_j`$.

### Functions

These functions keep their French names (they live in `kernelcalculus.recurrence`), except the last one.

| Function | Role |
|---|---|
| `compositions(r)` | all lists of integers ≥ 1 with sum $`r`$ (the $`(j_1,\dots,j_s)`$) |
| `repartitions(total, q)` | all ways of writing $`\text{total} = m_1+\dots+m_q`$, $`m_i\ge0`$ |
| `mots_Fr(r, O)` (words of $`F_r`$) | the list of pairs `(sign, word)` whose sum is $`F_r`$ |
| `noyau_du_mot(M, mot, O, O_adj)` (kernel of the word) | the polynomial $`J`$ such that (kernel of the word) $`= J\,P`$ |
| `calculer_J_mots(M, r, O)`, or `compute_J(M, r, O, method="mots")` | $`J_r`$ such that $`F_r = J_r\,P`$, by this method |
| `bergman_coefficient(M, r, O)` (French name `coefficient_bergman`) | $`b_r = J_{2r}(0,0)\,P(0,0)`$ (by default with method 1; `method="mots"` for this one) |

### How `mots_Fr` builds the words

For each composition $`(j_1,\dots,j_s)`$ of $`r`$:
1. the basic word is $`G\,\mathcal O_{j_1}\,G\cdots\mathcal O_{j_s}\,G`$ ($`s+1`$ factors $`G`$);
2. each $`G`$ becomes `P` (for $`P/\lambda`$) or `R`: $`2^{s+1}`$ choices, enumerated by `product`;
3. with $`k`$ factors `P` and $`q`$ factors `R`, $`k-1`$ is distributed among the $`q`$ factors `R`;
   the $`i`$-th `R` becomes `('R', m_i + 1)`, that is $`\mathcal L^{-(m_i+1)}P^\perp`$; the sign is $`(-1)^q`$.

Words are written with the letters `('O', j)`, `('P',)` and `('R', m)`.
Example: the two words of $`F_1`$ are
```
- P O1 L^-1P⊥
- L^-1P⊥ O1 P
```
that is, as returned by `mots_Fr(1, O)` (if $`\mathcal O_1\neq0`$):
`[(-1, [('P',), ('O', 1), ('R', 1)]), (-1, [('R', 1), ('O', 1), ('P',)])]`. We recover
$`F_1=-P\mathcal O_1\mathcal L^{-1}P^\perp-\mathcal L^{-1}P^\perp\mathcal O_1P`$ (Theorem 4.1.22).

### How `noyau_du_mot` evaluates a word

1. The word is cut at the letters `P`: $`S_0\,P\,S_1\,P\cdots P\,S_k`$.
2. $`S_0P`$: apply $`S_0`$ (from right to left) to the kernel $`P`$, then expand into $`J_0P`$.
3. $`PS_iP`$: apply $`S_i`$ to $`P`$, project, expand.
4. $`PS_k`$: compute $`S_k^*P`$ then take the adjoint.
5. The pieces are composed with `compose`.

## Complete example: an exactly solvable case

If $`a`$ is replaced by $`a + t^2\varepsilon`$ in the model ($`n=1`$), then
$`b \mapsto b + \frac{t^2\varepsilon}{2}\bar z`$, $`b^+\mapsto b^+ + \frac{t^2\varepsilon}{2}z`$, hence
$`\mathcal O_2 = \frac\varepsilon2(b\,z + \bar z\,b^+)`$ and $`\mathcal O_4 = \frac{\varepsilon^2}{4}z\bar z`$.

```python
from kernelcalculus import Model
from kernelcalculus import z, zb, b, bp
from kernelcalculus import compute_J

M = Model(n=1, a=[(3, 2)], parameters=["eps"])
eps = M.par["eps"]
O = {2: (eps / 2) * (b(0) * z(0) + zb(0) * bp(0)),
     4: (eps * eps / 4) * z(0) * zb(0)}
print(compute_J(M, 2, O))
```

The exact projector is $`P_{a+t^2\varepsilon}`$, so we must find
$`J_2 = \varepsilon\,\partial_a \log P_a = \varepsilon\big(\frac1a - \frac14(|z|^2+|w|^2-2z\bar w)\big)`$: this is
what `tests_couche2.py` checks. With $`a=\frac32`$ (written `a=[(3, 2)]`), $`\frac1a=\frac23`$, and the
program prints

```
-1/4*z1*zb1*eps + 1/2*z1*wb1*eps - 1/4*w1*wb1*eps + 2/3*eps
```

([Example 3](Examples.md) redoes this computation with $`a=2`$.)
