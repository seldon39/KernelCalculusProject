# Maintenance

Routine tasks for the maintainer. Coding rules are in [AGENTS.md](AGENTS.md); how to contribute in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Supported versions

| Component | Supported | Last checked (2026-12-21) |
|---|---|---|
| Python | 3.10 and newer (`requires-python` in `pyproject.toml`) | 3.14 locally; 3.10 and 3.12 in the CI |
| python-flint | ≥ 0.7 | 0.9.0 |
| SageMath (optional) | 10.x | 10.9 (Python 3.14) |
| SymPy, NumPy, mpmath | used by the tests and the display only | — |

## Before each push

1. Run the test files of the areas you changed (see `AGENTS.md`); the CI runs all of them, without SageMath.
2. If `sagemath.py` changed: `sage -python tests/tests_sage.py`.
3. If a notebook's code or the results it shows changed, re-run it so that its saved outputs are current
   (GitHub displays the saved outputs):
   ```bash
   sage -python -m nbconvert --to notebook --execute --inplace exemples/exemple_sage.ipynb
   ```
4. If documentation pages changed, check the internal links (prints nothing when all links resolve):
   ```bash
   python3 - <<'EOF'
   import re, pathlib
   for p in [*pathlib.Path("docs").glob("*.md"), pathlib.Path("README.md")]:
       for t in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", p.read_text()):
           if not t.startswith("http") and not (p.parent / t).exists():
               print(p, "->", t)
   EOF
   ```

5. Check that no formula uses the unprotected `$…$` syntax (prints nothing when all is well; see the formula rule
   in `AGENTS.md`):
   ```bash
   python3 - <<'EOF'
   import re, pathlib
   for p in [*pathlib.Path(".").glob("*.md"), *pathlib.Path("docs").glob("*.md"), pathlib.Path("references/README.md")]:
       t = re.sub(r"^ *```.*?^ *```", "", p.read_text(), flags=re.S | re.M)   # fenced blocks
       t = re.sub(r"\$`.*?`\$", "", t)                                       # protected math
       t = re.sub(r"(`+).*?\1", "", t)                                        # code spans
       for n, line in enumerate(t.split("\n"), 1):
           if "$" in line or "\\operatorname" in line:
               print(p, n, line.strip()[:100])
   EOF
   ```

## Releasing a version

1. Choose the number (`0.x.y`: `x` for new features or changed results, `y` for fixes).
2. Update `version` in `pyproject.toml`, and `version` and `date-released` in `CITATION.cff`.
3. Update "Project status" in `docs/README.md` if the scope changed.
4. Commit, then tag and push that tag only: `git tag v0.x.y && git push origin v0.x.y` (not `--tags`, which would
   push every local tag); optionally create a GitHub release from the tag.

## Dependency watch (a few times a year, and before a release)

- `pip index versions python-flint`: read the changelog of new versions for changes in `fmpq_mpoly` / `fmpz_mpoly`
  (the core uses their contexts and constructors, `terms()`, `degrees()`, `coeffs()`, `gens()`); run all tests with the new version.
- New Python release: add it to the CI matrix once python-flint publishes wheels for it.
- New SageMath release: reinstall (`sage -pip install -e .`) and run `tests_sage.py` and the Sage notebooks.
- GitHub Actions: update `actions/checkout` and `actions/setup-python` when the CI warns about deprecated versions.

## Documentation map

Code comments and docstrings (in French) refer to documentation pages by their former French names:

| Name in code comments | Page |
|---|---|
| Mathematiques, Mathématiques | [docs/Mathematics.md](docs/Mathematics.md) |
| Notions-de-Python, Notions de Python | [docs/Python-basics.md](docs/Python-basics.md) |
| Fibre, Fibré E | [docs/Bundle-E.md](docs/Bundle-E.md) |
| Formules universelles | [docs/Universal-formulas.md](docs/Universal-formulas.md) |
| Conventions | [docs/Conventions-and-limitations.md](docs/Conventions-and-limitations.md) |
| Toeplitz, Architecture, Computing b_k | same name in `docs/` |

Equation labels such as (M.4), (M.12), (T.6), (F.2), (U.1) and the numbering of propositions are those of these pages;
keep them stable, or update the code comments that cite them.
