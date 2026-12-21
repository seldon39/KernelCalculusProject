# Architecture of the program

This page describes how the files are organized and the path of a computation, from the potential given by
the user to $`b_k`$. The terms *package*, *module*, *import*, *cache* are explained in the
[Glossary](Glossary.md) and in [Python basics](Python-basics.md) §12.

## Organization of the files

```
KernelCalculusProject/
├── pyproject.toml        description of the package for pip (name, version, dependencies)
├── requirements.txt      shortcut:  pip install -r requirements.txt  =  pip install -e ".[tout]"
├── kernelcalculus/       the package (the computation code)
├── tests/                the test files  (python tests/tests_toeplitz.py, …)
├── exemples/            (examples) exemple.py (first steps), barron.py (Barron's book), exemple_sage.sage (SageMath), exemple_difficile.sage (a hard case with independent checks); each also as a notebook .ipynb; exemple_cp3.ipynb (ℂP³, products, bundles); dimension_n.ipynb and dimension_n_exemples.ipynb (experimental general formulas)
├── docs/                 this documentation (Markdown, rendered by GitHub; called "the wiki" in code comments)
├── references/           README.md: the papers the program relies on
```

A Python **package** is a folder containing a file `__init__.py`: `import kernelcalculus`
runs this file, which makes the main functions available (`kahler_model`,
`KahlerExpansion`…, under their English names and their original French names `modele_kahler`,
`DeveloppementKahler`…). The other files are **modules** of the package:
`from kernelcalculus.toeplitz import Q_toeplitz`. Inside the package, the modules
import each other through **relative** imports (`from .noyau import Modele`: the dot
means "in the same package").

The code was written with French names; the module `english.py` gives every command an English
name (`Model` = `Modele`, `normal_form` = `forme_normale`, `compose` = `composer`, …), and all these
English names can be imported from the top level of the package
(`from kernelcalculus import normal_form, compose, Model`). The French names keep working.

## The layers

The computation is split into layers; each layer only uses those below it.

| Layer | File | Role | Depends on the geometry? |
|---|---|---|---|
| 0 | `noyau.py` (kernel; first part) | Represent a kernel in normal form; actions of $`b`$, $`b^+`$, $`z`$, $`\bar z`$ | No |
| 1 | `noyau.py` (second part) | Projection $`P`$, $`\mathcal L^{-1}P^\perp`$, adjoint, composition $`\mathcal K[F,G]`$ (Wick formula) | No |
| — | `operateurs.py` (operators) | Write operators with the letters $`z,\bar z,b,b^+`$ and apply them | No |
| — | `matrices.py` (matrices) | The same objects with matrix values (bundle $`E`$ of rank $`q`$) | No |
| 2 | `recurrence.py` (recursion) | Ma–Marinescu recursion: $`F_r = J_r P`$, $`b_r`$ (and its matrix version in `matrices.py`) | No (receives the $`\mathcal O_r`$) |
| 2' | `toeplitz.py` | Toeplitz operators: $`Q_r(f)`$, composition, jets of $`C_k(f,g)`$ | No (receives the $`J_r`$ and the symbols) |
| 3 | `geometrie.py` (geometry) | The $`\mathcal O_r`$ computed automatically from a Kähler potential; $`b_k`$ | **Yes** |
| 3 | `fibre.py` (bundle) | The $`\mathcal O_r`$ of $`L^p\otimes E`$ (connection of $`h^E`$) | **Yes** |
| 4 | `developpement.py` (expansion) | The class `KahlerExpansion` (French name `DeveloppementKahler`), which brings everything together and keeps the $`J_r`$ in memory | **Yes** |
| — | `formel.py` (formal), `invariants_dim1.py` (invariants in dimension 1) | Universal formulas, expression in terms of curvature (dimension 1) | **Yes** |
| — | `kahler.py` | $`\mathcal O_2`$ written by hand (normal coordinates, book): used as a check | **Yes** |
| — | `affichage.py` (display) | Conversion of the results to SymPy / LaTeX (`to_sympy`, `to_latex`) | — |
| — | `symboles.py` (symbols) | Symbols written as a SymPy formula: their Taylor expansion (`jet`) | — |
| — | `english.py` | The English names of the commands (aliases of the French functions, with English documentation) | — |
| — | `sagemath.py` | SageMath interface: high-level commands (`Kahler`, `CP`, `X.T(f)`, `X.commutator`, `X.poisson`…), `SageExpansion`, conversions `from_sage` / `to_sage` ([Using SageMath](Using-SageMath.md)) | — |
| — | `dimension_n.py` (experimental) | General formulas $`b_k`$, $`b_{k,f}`$, $`C_k(f,g)`$ in terms of the curvature, in any dimension (graphs of H. Xu, covariant derivatives at the centre of normal coordinates); uses only python-flint, not the layers above; not imported by `__init__.py` ([General formulas](General-formulas.md)) | **Yes** |
| — | `evaluation.py` (experimental) | Value of a displayed general formula on a manifold (`F.evaluate(X)`): direct computation of the curvature from the potential; uses the model (`Modele`) and, for a SageMath manifold, `Kahler._donnees_locales` | **Yes** |

The two experimental modules stand apart from the layers: `dimension_n.py` does not use them at all (so that the
Ma–Marinescu computation of the package is an independent check of its formulas), and `evaluation.py` only reads the
Taylor expansion of the potential.

An important consequence: layers 0 to 2' can be **tested without any
geometry**, by giving them operators $`\mathcal O_r`$ (or $`J_r`$) whose exact answer is
known (see [Tests](Tests.md)).

## Outline of a computation

```
KahlerExpansion(M, psi, HE)            developpement.py: translation into the model without π
  │
  ├── O_1, …, O_R                      geometrie.py (E trivial) or fibre.py (any E)
  │
  ├── J_0, …, J_R                      recurrence.py or matrices.py (Proposition 6.1)
  │       │                              noyau.py: normal form, L⁻¹P⊥, composition K[F,G]
  │       │                              flint   : polynomials (compiled C code)
  │       └── .bergman(k)  = J_2k(0,0)
  │
  └── Q_r(f), Q_r(f,g), jets of C_k    toeplitz.py
          └── .toeplitz(f,k), .composition(f,g,k), .product(f,g,k,degree)
```

The $`J_r`$ are computed only once (up to the largest order requested) and reused by
all the methods.

## Why python-flint?

Measurement (multiplication of two polynomials with 150 terms in 6 variables,
rational coefficients, 15,702 terms in the result):

| Tool | Time | Installed size |
|---|---|---|
| SymPy `expand` | 5.6 s | 80 MB |
| SymPy `Poly` | 0.22 s | 80 MB |
| Pure Python (dictionaries + `Fraction`) | 0.079 s | 0 |
| **python-flint** | **0.00046 s** | **11 MB** |

SymPy represents an expression by a *tree* of Python objects and tries
general simplifications at each step: this is flexible but slow. python-flint
hands the computation loop over to the C library FLINT, compiled and specialized.

## Handling π

The **user** model has two variables `pi` and `ipi` (for $`\pi`$ and $`1/\pi`$), and `Model.normalize` (French name
`Modele.normaliser`) replaces $`\pi\cdot\pi^{-1}`$ by 1; the computations themselves are done without $`\pi`$ (see
[Computing b_k](Computing-bk.md), §4, and "User model and internal model" below). More generally, `Model(...,
inverses=[("x","y")])` declares two parameters that are inverse to each other.

## Variables of the polynomials

For a model of dimension $`n`$ with parameters (e.g. `c`), the
variables are, in this order:

```
z1..zn, zb1..zbn, w1..wn, wb1..wbn, pi, ipi, parameters...
```

`zb` = $`\bar z`$, `w` = $`z'`$ (the second variable of the kernel), `wb` = $`\bar z'`$.

Internally, a flint polynomial is a dictionary `{tuple of exponents: coefficient}`
([Python basics](Python-basics.md) §5 and §11), with one slot per variable, in the order above.
For a tuple of exponents `e` (slices: [Python basics](Python-basics.md) §13):

| Slice | Exponents of |
|---|---|
| `e[0:n]`, `e[n:2*n]` | $`z_1..z_n`$, $`\bar z_1..\bar z_n`$ |
| `e[2*n:3*n]`, `e[3*n:4*n]` | $`w_1..w_n`$, $`\bar w_1..\bar w_n`$ |
| `e[4*n]`, `e[4*n+1]` | `pi`, `ipi` |
| `e[4*n+2:]` | the parameters, in the order of declaration (for a model from `kahler_model`, `e[4*n+2]` is `t`) |

Example ($`n=1`$, model `Model(n=1)` without parameter): $`3z_1^2\bar w_1\pi`$ ↔ `{(2, 0, 0, 1, 1, 0): 3}`.

**User model and internal model.** `kahler_model(n, parameters=[...])` creates the
*user* model: its variables are those above, with as first parameter a variable `t`
(expansion parameter); $`a_j=2\pi`$. To be fast, `KahlerExpansion` (and
`kahler_bergman_coefficient`) compute in an *internal* model, built by
`geometrie._vers_interne` (to internal), where $`u=\sqrt\pi\,z`$ and $`a_j=2`$ (no more $`\pi`$); its parameters are, in this
order, `t`, `s` $`=\pi^{-1/2}`$, `r` $`=s^{-1}`$, then those of the user. A monomial of degree $`d`$ in
$`(z,\bar z)`$ receives the factor $`s^d`$. The variable `r` is only useful (and the simplification $`s\,r=1`$ is only
activated) if some data contain powers of $`\pi`$ larger than half of their degree; in
that case `KahlerExpansion` rebuilds its internal model before any computation, and empties its cache. The
results are converted back into the user model (`_depuis_interne` (from internal) for the values, the method
`_jet` for the Taylor expansions).
