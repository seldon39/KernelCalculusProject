# Using the program from a Python editor

This page explains step by step how to compute coefficients $`b_k`$ from an editor
(VS Code, Spyder, PyCharm) or a Jupyter notebook. No advanced knowledge of
Python is needed. The words *terminal*, *interpreter*, *virtual environment*, *package*,
*notebook* are explained in the [Glossary](Glossary.md); the Python notions used in the
examples (multiple assignment, exact fractions, error messages) in
[Python basics](Python-basics.md), §1 to §3.

If SageMath is installed, the SageMath interface is simpler (no flint polynomials, the potential written as a formula):
see [Using the program in SageMath](Using-SageMath.md). The commands are shown with their English names; the French
names still work.

## 1. What you need

- **Python 3.10 or later.** Check in a terminal: `python3 --version`
  (on Windows: `python --version`).
- **The code**: `git clone https://github.com/seldon39/KernelCalculusProject.git`,
  or green button "Code" → "Download ZIP" on GitHub, then unzip.
- **An editor** (your choice, see below).

The code is a **Python package**, `kernelcalculus` (folder `kernelcalculus/`), which is installed
once and for all with `pip` (see [Installation](Installation.md)). After that, a script placed
**anywhere** can write `from kernelcalculus import …`, provided it uses the Python of the
environment where the package is installed. The example file is **`exemples/exemple.py`** (the same examples, with
explanations and outputs, are in the notebook `exemples/exemple.ipynb`, kernel Python 3; [notebook](../exemples/exemple.ipynb), readable in any browser).

## 2. With VS Code (recommended)

1. Install VS Code, then the **Python** extension (Microsoft) from the
   Extensions tab (the four-squares icon on the left).
2. **File → Open Folder…** → choose the repository folder (`KernelCalculusProject`).
3. Create a virtual environment (a Python installation specific to the project):
   `Ctrl+Shift+P` (macOS: `Cmd+Shift+P`) opens the *command palette* (a search field at the top
   of the window) → type **Python: Create Environment** →
   **Venv** → choose your Python → tick **requirements.txt**. VS Code installs the package
   `kernelcalculus` and its dependencies (`python-flint`, `sympy`, `numpy`…).
4. Check at the bottom right that the displayed interpreter is indeed `.venv`
   (otherwise: `Ctrl+Shift+P` → **Python: Select Interpreter**).
5. Open **`exemples/exemple.py`** and click on the triangle ▶ at the top right.
   The result is displayed in the terminal at the bottom.

**If "Create Environment" does not offer the right Python** (for example only
`/usr/bin/python3` in version 3.9, whereas `python3 --version` displays a recent version in
the Terminal), create the environment by hand in the VS Code terminal
(**Terminal → New Terminal**, which opens in the repository folder):

```bash
python3 -m venv .venv              # if python3 is old here: use the path given by "which python3" in the Terminal app
source .venv/bin/activate          # the line then starts with (.venv)
pip install -e ".[tout]"           # last line: "Successfully installed …"
python -c "import kernelcalculus; print(kernelcalculus.__version__)"   # must display 0.2.0
```

then `Cmd+Shift+P` → **Python: Select Interpreter** → the line containing `.venv` (or
**Enter interpreter path…** → `.venv/bin/python`). The chosen interpreter is displayed in the
**status bar** (the thin strip at the very bottom of the window), on the right, when a `.py` file
is open; the command **Python: Select Interpreter** also shows it ("Current").
python-flint is available for Python 3.10 to 3.14 (Intel Macs and Apple Silicon).

(`".[tout]"`, where *tout* is French for "all", installs the package with all its optional dependencies.)

**Tip (interactive mode).** Select a few lines then press `Shift+Enter`: they
run in an interactive window, where you can then type other commands
(for example change $`k`$ and rerun a single line).

## 3. With Spyder (Anaconda)

1. In an Anaconda terminal:
   ```bash
   conda create -n kernelcalc python=3.11
   conda activate kernelcalc
   cd path/to/KernelCalculusProject
   pip install -e ".[tout]" spyder
   spyder
   ```
2. **File → Open** `exemples/exemple.py`, then **F5** to run it.
3. The console (bottom right) keeps the variables: you can type
   `kahler_bergman_coefficient(M, psi, 2)` there directly after running (beware: `M` and `psi`
   are then those of the **last** block run in the file).

## 4. With a Jupyter notebook

In the terminal (environment activated):

```bash
pip install jupyterlab
jupyter lab
```

Create a notebook (**Python 3**, anywhere), then in a cell:

```python
from kernelcalculus import kahler_model, kahler_bergman_coefficient, to_sympy

M = kahler_model(n=1, parameters=["f2", "f3"])
z, zb, pi = M.z[0], M.zb[0], M.pi
s = pi * z * zb
psi = M.par["f2"] * s**2 + M.par["f3"] * s**3
to_sympy(M, kahler_bergman_coefficient(M, psi, 2))     # displays 16 f2² − 12 f3
```

In a notebook, the last line of a cell is displayed nicely (with real
fractions and π). In a `.py` script, nothing is displayed without `print(...)`:
write `print(to_sympy(M, ...))`.

## 5. Writing your own computation

The pattern is always the same:

```python
from kernelcalculus import kahler_model, kahler_bergman_coefficient
from kernelcalculus import to_sympy               # optional (requires sympy)
import flint                                      # for exact fractions: flint.fmpq(1, 3)

# (1) The model: dimension n, and the parameters if any
M = kahler_model(n=2, parameters=["c"])
z1, z2, zb1, zb2 = M.z[0], M.z[1], M.zb[0], M.zb[1]
pi, c = M.pi, M.par["c"]

# (2) The potential: φ = π|z|² + ψ; we write ψ (Taylor expansion)
psi = c * (z1**2 * zb2 + z2 * zb1**2) - (z1**2 * zb1**2 + z2**2 * zb2**2)

# (3) The computation
b2 = kahler_bergman_coefficient(M, psi, 2)
print(to_sympy(M, b2))     # 4*(4*c**4 + 13*pi*c**2 + 9*pi**2)/pi**6
```

Here `z1, z2, zb1, zb2 = M.z[0], M.z[1], M.zb[0], M.zb[1]` gives short names to the variables
$`z_1,z_2,\bar z_1,\bar z_2`$ (Python indices start at 0); `M.par["c"]` is the parameter $`c`$
declared in `parameters=["c"]`. The potential is real: $`c\,z_1^2\bar z_2`$ comes with its
conjugate $`c\,z_2\bar z_1^2`$ ($`c`$ is a real parameter).

### The rules to follow

| Rule | Why | What happens otherwise |
|---|---|---|
| **Use the Python of the environment** where `kernelcalculus` is installed | Python only knows the packages installed in the active environment | `ModuleNotFoundError: No module named 'kernelcalculus'` |
| **The quadratic part of φ is $`\pi\lvert z\rvert^2`$**: $`\psi`$ starts at degree 3 | The program assumes $`g^{TX}(x_0)`$ standard and $`a_j = 2\pi`$ | `ValueError: ψ must be O(\|z\|³)` |
| **ψ is real**: each monomial $`c\,z^a\bar z^b`$ comes with $`\bar c\,z^b\bar z^a`$ (conjugate coefficient; see [Computing b_k](Computing-bk.md) for complex coefficients) | A Kähler potential is real | `ValueError: ψ must be real` |
| **Enough Taylor terms**: for $`b_k`$, the degrees $`\le 2k+2`$ | Higher degrees do not contribute to $`b_k`$ | No error, but a result for another (truncated) potential |
| **Declare the parameters** in `kahler_model(..., parameters=[...])` | flint must know all the variables in advance | `KeyError` on `M.par[...]` |
| **Exact fractions**: `flint.fmpq(1, 3)`, or `x / 3` with `x` a polynomial | `1/3` and `0.5` are floating-point numbers (floats); beware, `1/3*s**3` is a float times `s**3`, whereas `s**3/3` is exact | `TypeError: unsupported operand type(s) for *: 'float' and '…fmpq_mpoly'` |

**Normalizing a potential.** If the quadratic part is $`\lambda|z|^2`$ with $`\lambda\ne\pi`$,
change coordinates $`z = \sqrt{\pi/\lambda}\,u`$ (in dimension 1). The purely
holomorphic or antiholomorphic terms (without $`\bar z`$ or without $`z`$) can be left: the
program ignores them (they do not change the metric).

### Reading the result

- Without `to_sympy`: a polynomial in `pi` and `ipi` (= $`1/\pi`$); for example, for the potential
  above, `print(kahler_bergman_coefficient(M, psi, 1))` displays `2*ipi^3*c^2 + 4*ipi^2`,
  that is $`b_1=\frac{2c^2}{\pi^3}+\frac4{\pi^2}`$. Powers are written `^` in this display, but
  `**` in Python commands.
- With `to_sympy(M, result)`: a SymPy expression with the true $`\pi`$, which can be
  simplified, evaluated (`.subs(...)`, `.evalf()`), or exported with `to_latex(M, result)`.

### Typical computation times

From less than a second ($`b_2`$, $`b_3`$ in dimension 1) to about a minute ($`b_3`$ in dimension 2, arbitrary potential):
see the table in [Computing b_k](Computing-bk.md), §5. Many parameters make the computation longer than numerical
coefficients.

For detailed examples, with the outputs of the program and the explanation of each step:
see [Worked examples](Examples.md).

## 6. Troubleshooting

| Message | Probable cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'flint'` | The editor uses a different Python from the one where the package is installed | Choose the interpreter `.venv` (VS Code) or the environment `kernelcalc` (Spyder) |
| `ModuleNotFoundError: No module named 'kernelcalculus'` | The package is not installed in the environment used | Activate `.venv` (or choose it as interpreter), then `pip install -e ".[tout]"` in the repository folder |
| `ModuleNotFoundError: No module named 'sympy'` | SymPy not installed | `pip install -e ".[tout]"`, or do not use `to_sympy` |
| `TypeError: unsupported operand type(s) … 'float' …` or `… contains a floating-point number` | A floating-point number (`0.5`, `1/3`, `math.pi`) | Write `x/3`, `flint.fmpq(1, 3)`, `M.pi` |
| `TypeError: psi must be built from the variables of THIS model M`, `IncompatibleContextError` | `z`, `zb`… come from an old model `M` (you redid `M = kahler_model(...)` with other parameters) | After each `kahler_model`, recompute `z, zb = M.z[0], M.zb[0]`, then `psi` |
| `NameError: name 'c' is not defined` | You wrote `c` without defining it | Declare `parameters=["c"]`, then `c = M.par["c"]` |
| `IndexError: tuple index out of range` | `M.z[1]` in dimension 1 | Indices start at 0: in dimension $`n`$, `M.z[0]` … `M.z[n-1]` |
| Very long computation | $`k`$ or $`n`$ too large, or many parameters | Start with a small $`k`$; use numerical coefficients |
