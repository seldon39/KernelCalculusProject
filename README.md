# kernelcalculus

[![tests](https://github.com/seldon39/KernelCalculusProject/actions/workflows/tests.yml/badge.svg)](https://github.com/seldon39/KernelCalculusProject/actions/workflows/tests.yml)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

A Python / SageMath computer-algebra package for the **Ma–Marinescu "kernel calculus"**:
exact computation of the coefficients of the asymptotic expansion of the Bergman kernel and of
Berezin–Toeplitz operators on a Kähler manifold.

> **Status: research prototype, looking for a reviewer.** The program works and is checked by an extensive test
> suite against independent results, but its code has not yet been reviewed line by line by an experienced
> developer. See [Review wanted](#review-wanted) and [How this code was written](#how-this-code-was-written).

References: X. Ma, G. Marinescu, *Holomorphic Morse inequalities and Bergman kernels*,
Progress in Mathematics 254, Birkhäuser, 2007 (§4.1.7, §7.1–7.2);
X. Ma, G. Marinescu, *Berezin–Toeplitz quantization on Kähler manifolds*, J. reine angew. Math. 662 (2012), arXiv:1009.4405.

## What it computes

For a positive line bundle $`L`$ on a Kähler manifold $`X`$ of dimension $`n`$, the Bergman kernel on the diagonal has an
asymptotic expansion $`P_p(x,x)\sim\sum_{k\ge0}b_k(x)\,p^{n-k}`$. Given the Taylor expansion of a Kähler potential
at a point, the package returns the coefficients **exactly** (rational numbers, symbolic $`\pi`$, symbolic parameters):

- **Bergman kernel**: $`b_k(x_0)`$ for every $`k`$, in any dimension.
- **Auxiliary bundle $`E`$** of any rank: $`b_k(x_0)\in\mathop{\mathrm{End}}(E_{x_0})`$.
- **Kernels near the diagonal**, at scale $`1/\sqrt p`$: the polynomials $`J_r`$ (Bergman) and $`Q_r(f)`$ (Toeplitz).
- **Toeplitz operators** $`T_{f,p}=P_pfP_p`$: coefficients $`b_{k,f}`$, $`b_{k,f,g}`$, and Taylor
  expansion of the $`C_k(f,g)`$ of the product $`T_{f,p}T_{g,p}=\sum_kp^{-k}T_{C_k(f,g),p}`$; scalar or
  matrix-valued symbols.
- **Universal formulas**: $`b_k`$ in terms of the coefficients of the potential in normal coordinates;
  in dimension 1, in terms of the scalar curvature ($`b_2,b_3,b_4`$).
- **Examples from T. Barron's book** (*Toeplitz Operators on Kähler Manifolds*, 2018): sphere and torus,
  compared with the exact Toeplitz matrices of the book.
- *Experimental*: **general formulas in any dimension** ($`b_k`$, $`b_{k,f}`$, $`C_k(f,g)`$ in terms of the curvature,
  through Xu's graph formulas), module `kernelcalculus.dimension_n`, page [General formulas](docs/General-formulas.md).

The only mandatory dependency is [python-flint](https://github.com/flintlib/python-flint) (exact polynomial
arithmetic). SageMath is optional: it provides a friendlier interface (potentials and symbols written as Sage expressions).

## Installation

You need **Python 3.10 or newer** (`python3 --version`). Step-by-step explanations, including without `git`, are in
[docs/Installation.md](docs/Installation.md).

```bash
git clone https://github.com/seldon39/KernelCalculusProject.git
cd KernelCalculusProject
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[tout]"           # "tout" = "all": also SymPy, NumPy, mpmath (used by the tests)
```

`pip install -e .` alone installs the package with python-flint only.

**In SageMath** (tested with SageMath 10.9), from the same folder:

```bash
sage -pip install -e .
```

then, in Sage: `from kernelcalculus.sagemath import *` (see [Using the program in SageMath](docs/Using-SageMath.md)).

## First computation

**In SageMath** — the radial potential $`\varphi=s+as^2+bs^3`$, $`s=\pi|z|^2`$, with symbolic $`a,b`$:

```python
from kernelcalculus.sagemath import *
z, zb = coordinates()
a, b = var('a b')
s = pi*z*zb
X = Kahler(s + a*s^2 + b*s^3)
X.bergman(2)        # P_p(x0,x0) = p - 2*a + (16*a^2 - 12*b)·p^-1 + O(p^-2)
```

**In plain Python** — ℂP¹ with the Fubini–Study potential $`\varphi=\log(1+\pi|z|^2)`$, given by its Taylor
expansion $`\varphi=\pi|z|^2+\psi`$:

```python
from kernelcalculus import kahler_model, KahlerExpansion
M = kahler_model(1)
z, zb, pi = M.z[0], M.zb[0], M.pi
s = pi * z * zb
X = KahlerExpansion(M, -s**2/2 + s**3/3 - s**4/4 + s**5/5)   # psi = φ − π|z|²
print(X.bergman(1))              # b_1 = 1
print(X.toeplitz(z * zb, 1))     # b_{1,f}(0) for f = |z|²: ipi (= 1/π)
print(X.product(z, zb, 2))       # C_2(z, z̄)(0): 2*ipi
```

More: [Computing b_k](docs/Computing-bk.md), [Berezin–Toeplitz operators](docs/Toeplitz.md), and the notebooks in
[`exemples/`](exemples) (GitHub displays them with their outputs):

| Notebook | Kernel | Content |
|---|---|---|
| [`exemple.ipynb`](exemples/exemple.ipynb) | Python 3 | first steps |
| [`exemple_sage.ipynb`](exemples/exemple_sage.ipynb) | SageMath | the Sage interface on ℂP¹ |
| [`exemple_difficile.ipynb`](exemples/exemple_difficile.ipynb) | SageMath | a computation out of reach by hand ($`b_4`$ on a deformed ℂP²), with independent checks |
| [`exemple_cp3.ipynb`](exemples/exemple_cp3.ipynb) | SageMath | dimension 3: ℂP³, ℂP¹ × ℂP², bundles O(k), O(1) ⊕ O(2), tangent bundle |
| [`barron.ipynb`](exemples/barron.ipynb) | Python 3 | examples from Barron's book (sphere, torus) |
| [`dimension_n.ipynb`](exemples/dimension_n.ipynb), [`dimension_n_exemples.ipynb`](exemples/dimension_n_exemples.ipynb) | SageMath | experimental general formulas |

## Tests

Each test file prints `True` for each successful check and exits with code 1 if one fails. Run them from the
repository folder, with the environment activated:

```bash
for f in tests/tests_*.py; do python "$f" > /dev/null || echo "FAILED: $f"; done   # all of them (~5 min)
python tests/tests_toeplitz.py                                                    # or one file
sage -python tests/tests_sage.py                                                  # the SageMath interface
```

The same files run on GitHub Actions at every push (Python 3.10 and 3.12, without SageMath). What each test checks,
and why it is independent of the code it tests: [docs/Tests.md](docs/Tests.md) and
[tests/BATTERIE_DE_TESTS.md](tests/BATTERIE_DE_TESTS.md).

## Documentation

The folder [`docs/`](docs/README.md) contains the full documentation, in English, with three reading paths:

- **the mathematics** — [Mathematics of the kernel calculus](docs/Mathematics.md) (setting, statements, proofs),
  [Worked examples](docs/Examples.md), [Universal formulas](docs/Universal-formulas.md),
  [Conventions and limitations](docs/Conventions-and-limitations.md);
- **using the program** — [Installation](docs/Installation.md), [Using the program in SageMath](docs/Using-SageMath.md),
  [Computing b_k](docs/Computing-bk.md);
- **the code** — [Architecture](docs/Architecture.md), [Layers 0 and 1](docs/Layers-0-and-1.md),
  [Layer 2](docs/Layer-2.md), [Kähler case](docs/Kahler-case.md).

**A note on language.** The package was first written with French names (`noyau` = kernel, `fibre` = bundle,
`developpement` = expansion…) and its internal comments and docstrings are in French. Every public command has an
English name (`KahlerExpansion` = `DeveloppementKahler`, …; see `kernelcalculus/english.py`); the French names keep
working. Code comments refer to the documentation as "the wiki".

## Article (draft)

A draft article describes the method, the algorithms and the validation:
[article/kernelcalculus_article.pdf](article/kernelcalculus_article.pdf) (source `kernelcalculus_article.tex`).
Proposed additional sections, written for readers from computer algebra (the data structures, the algorithm in
pseudocode with its correspondence to the code, and the status of each step: published, proved, sketched or tested):
[article/nouvelles_sections.pdf](article/nouvelles_sections.pdf). Both are work in progress.

## Review wanted

We are looking for someone experienced with **Python packaging and SageMath / computer algebra** to review the code
and, ideally, collaborate. Knowledge of Bergman kernels is not needed: the algorithm is pure exact polynomial
algebra (normal forms of polynomial kernels, a Wick formula, a recursion). Useful reviews would cover:

1. the SageMath integration (`kernelcalculus/sagemath.py`, installation with `sage -pip`, conversions between Sage
   expressions and FLINT polynomials);
2. the structure and efficiency of the core (`noyau.py`, `operateurs.py`, `recurrence.py`, `geometrie.py`, `toeplitz.py`);
3. whether the code implements the algorithm described in [Mathematics](docs/Mathematics.md);
4. whether the tests are really independent of the code they check.

See [CONTRIBUTING.md](CONTRIBUTING.md). Contact: open an issue, or write to the author.

## How this code was written

The code and the documentation were written by an AI model (Claude, by Anthropic), under the direction of the
author, who chose the method and its structure (first on examples, then in general), the libraries (FLINT, then a
SageMath interface), the examples and the checks, and who tested the results. The correctness of the program rests
on its test suite, which compares the results with independent ones: exact formulas on ℂPⁿ and on radial
metrics, Z. Lu's formula for $`b_2`$, direct numerical computation of the Bergman kernel for non-homogeneous toric
metrics, and the examples of Barron's book. A line-by-line human review of the code has not been done yet; this is
what the section above asks for.

## License and citation

GNU General Public License v3.0 or later ([LICENSE](LICENSE)). To cite the package, use
[CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).
