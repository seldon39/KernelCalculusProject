# Instructions for coding agents

This file is for AI coding agents (and humans) working on this repository. `CLAUDE.md` imports it.

## The project in one paragraph

`kernelcalculus` computes, **exactly**, the coefficients of the asymptotic expansions of the Bergman kernel and of
Berezin–Toeplitz operators on a Kähler manifold, by the method of Ma–Marinescu (book of 2007, §4.1.7 and §7.1–7.2).
Input: the Taylor expansion of a Kähler potential at a point (and optionally a bundle metric, symbols $`f,g`$).
Output: polynomials with rational coefficients in $`\pi^{\pm1}`$ and symbolic parameters. The mathematics is in
`docs/Mathematics.md`; the code structure in `docs/Architecture.md`.

## Layout

| Path | Content |
|---|---|
| `kernelcalculus/` | the package. Layers: `noyau.py` (polynomial kernels in normal form) → `operateurs.py` → `recurrence.py` (formal spectral projector) → `geometrie.py`, `kahler.py`, `fibre.py` (rescaled operator from the potential) → `developpement.py`, `toeplitz.py` (user-level results) → `sagemath.py` (SageMath interface), `english.py` (English names). `dimension_n.py`, `evaluation.py`: experimental general formulas |
| `tests/` | one script per area; each prints `True` per check and exits with 1 on failure |
| `exemples/` | example scripts and notebooks (Python 3 and SageMath kernels) |
| `docs/` | the documentation (Markdown, rendered by GitHub; called "the wiki" in code comments) |
| `references/` | `README.md` lists the papers used; the PDFs are local only (copyright) and ignored by git |

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[tout]"   # setup
python tests/tests_toeplitz.py                                                   # one test file
for f in tests/tests_*.py; do python "$f" > /dev/null || echo "FAILED: $f"; done # all (~5 min)
sage -pip install -e . && sage -python tests/tests_sage.py                       # SageMath interface
```

Run the test files that cover what you changed before saying a change works; run the SageMath test whenever
`sagemath.py` or a function it calls changes. The CI (`.github/workflows/tests.yml`) runs every test file without SageMath.

## Rules

1. **Exact arithmetic only.** No floats in the computation code: rationals, FLINT polynomials, symbolic $`\pi`$
   (internally $`s=\pi^{-1/2}`$, see `docs/Architecture.md`). Floats appear only in numerical tests.
2. **Names.** Internal names are French. Every new public function or class gets an English alias in `english.py`
   (and in `sagemath.py` for the Sage interface), and a check in `tests/tests_english_api.py`. New comments and
   docstrings may be written in English.
3. **Input checks live in the interfaces** (`sagemath.py`, `english.py` entry points), not in the core layers,
   which assume valid input. Fixing a wrong result in the core is always allowed; say so in the commit message.
4. **Tests must be independent.** A new feature comes with a check that does not redo the same computation
   (closed formula, another method, a numerical computation, a known result from the literature). Say in
   `docs/Tests.md` what it checks and why it is independent.
5. **Documentation follows the code.** A change of behaviour or of a public name updates, in the same commit, the
   page of `docs/` that describes it and, if user-visible, `README.md`. One fact lives in one place; other pages
   link to it. Internal links between pages are relative and end in `.md` (`[Toeplitz](Toeplitz.md)`).
   **Formulas** use GitHub's protected syntax, which Markdown leaves untouched: inline math as ``$`b_k\,p^{n-k}`$``,
   display math in a fenced code block whose language is `math`. Plain dollar signs (single or double) break on
   GitHub: `\,` becomes a comma, `*` and `_` are read as emphasis. GitHub refuses `\operatorname`: write
   `\mathop{\mathrm{End}}`. Inside a table, write `\vert`, `\Vert` instead of `|`, `\|`. Inside a list item, use
   inline math (a `math` block there is not rendered).
6. **Mathematical claims are sourced or computed.** Cite the equation numbers of Ma–Marinescu (or the paper used);
   a formula that is new is marked as such, with its proof or its status ("sketched", "checked numerically").
7. **Experimental code stays separate.** `dimension_n.py` and `evaluation.py` are not imported by `__init__.py`.
8. **Never commit** the PDFs of `references/`, generated files (`*.sage.py`, `build/`, `*.egg-info`), or files
   outside the layout above without asking the maintainer.
9. **AI disclosure.** Keep the section "How this code was written" of `README.md` accurate.

Routine maintenance (releases, dependency updates, documentation checks): `MAINTENANCE.md`.
