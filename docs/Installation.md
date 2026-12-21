# Installation and first run

We assume Python **3.10 or later** is installed (`python3 --version` to check): python-flint
is not available precompiled for Python 3.9.

The commands on this page are typed in a **terminal** (macOS: the *Terminal* application;
Windows: *PowerShell*; Linux: *Terminal*), one line at a time, pressing Enter. What follows
`#` on a line is a comment, not to be typed. `cd folder` ("change directory") moves the
terminal into a folder: the following commands run from this folder. On Windows, the
command is often called `python` instead of `python3`. See also the [Glossary](Glossary.md).

## 1. Get the code

```bash
git clone https://github.com/seldon39/KernelCalculusProject.git
cd KernelCalculusProject
```

`git` is a version control program; `git clone address` downloads a copy of the
**repository** (the project folder with its history) into a new folder `KernelCalculusProject`,
and `cd` moves into it.

(Without `git`: green button "Code" → "Download ZIP" on GitHub, then
unzip and open a terminal in the resulting folder.)

## 2. Create a virtual environment (recommended)

A **virtual environment** is a folder that contains a private copy of
Python and of the libraries installed for this project only. This avoids
conflicts with other projects.

```bash
python3 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate
```

The name `(.venv)` then appears at the beginning of the terminal line.

**In every new terminal**, you must reactivate the environment (`source .venv/bin/activate` from the
repository folder) before running Python; otherwise Python does not find the package
(`ModuleNotFoundError: No module named 'kernelcalculus'`). To leave the environment: `deactivate`.

## 3. Install the package

`pip` is the Python library installer; once the environment is activated, `python` and
`pip` refer to those of `.venv`. A **package** is a set of Python files that can be imported
(here the folder `kernelcalculus/`): see [Python basics](Python-basics.md), §12.

From the repository folder (the one that contains `pyproject.toml`):

```bash
python -m pip install --upgrade pip      # precaution: an old pip cannot install this package
pip install -e ".[tout]"
```

- `pip install` reads the file `pyproject.toml`, which describes the package `kernelcalculus` and its
  dependencies.
- `-e` (*editable*): pip does not install a copy of the code, it only tells Python where
  the folder `kernelcalculus/` is. A change in the code is therefore taken into account
  immediately.
- `".[tout]"` (*tout* is French for "all"): the package (the dot means the current folder) with all its optional
  dependencies: `sympy` (display, curvature formulas, tests), `numpy` and `mpmath` (numerical
  tests), `markdown` (HTML version of the wiki). The computation itself only needs
  `python-flint`: `pip install -e .` is enough if that is all you want.

`pip install -r requirements.txt` does the same as `pip install -e ".[tout]"`.

After this step, `import kernelcalculus` works **from any folder**, as long
as the environment `.venv` is activated.

## 4. Run the tests

```bash
python tests/tests_couche1.py
python tests/tests_toeplitz.py
```

Each check prints `True`; the last line must be "All checks passed."
(otherwise the failed checks are listed). The complete list is on the page [Tests](Tests.md).

## 5. First computation

Write the following lines in a file, for example `first.py`, and run it with
`python first.py` (environment activated), or type them one by one after starting `python` (the
Python console, which you leave with `exit()`). Explanations: `M` is the *model* (it contains the
variables $`z`$, $`\bar z`$ and $`\pi`$, see [Glossary](Glossary.md)); `psi` is $`\psi=\varphi-\pi|z|^2`$; `X` gathers the
computation and keeps the intermediate results in memory.

```python
from kernelcalculus import kahler_model, KahlerExpansion

M = kahler_model(1)                          # dimension 1
z, zb = M.z[0], M.zb[0]                      # z and z̄
psi = -(M.pi * z * zb)**2 / 2 + (M.pi * z * zb)**3 / 3     # ℂP¹: φ = log(1 + π|z|²)
X = KahlerExpansion(M, psi)
print(X.bergman(1))                          # b_1 = 1
print(X.toeplitz(z * zb, 1))                 # b_{1,f} for f = |z|²: 1/π, displayed ipi
```

(The French names `modele_kahler`, `DeveloppementKahler` still work.)

Detailed guide (VS Code, Spyder, Jupyter, rules to follow, common errors):
[Using the program from an editor](Using-an-editor.md). The file `exemples/exemple.py`
is a good starting point.

**In SageMath.** Sage has its own Python: the package is installed there with `sage -pip install -e .`
(from the repository folder), and one uses the SageMath interface (`Kahler`, `SageExpansion`): see
[Using the program in SageMath](Using-SageMath.md).

## 6. Read this documentation

The pages of the folder `docs/` are Markdown files: GitHub displays them with their formulas and links,
starting from [docs/README.md](README.md). Locally, any Markdown viewer works (for example the preview of VS Code).
