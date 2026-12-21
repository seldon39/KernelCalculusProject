# Glossary

This page gathers the words that recur in the wiki: the mathematical notation, the correspondence between the notation and the names in the code, and finally
the terms of Python and of the tools (terminal, `pip`, `git`…). The Python notions themselves (tuples,
dictionaries, classes…) are explained, with examples, in [Python basics](Python-basics.md).

## What the program computes

The objects computed by the program (the Bergman kernel $`P_p`$ and its coefficients $`b_k`$, the Toeplitz
operators), with an explanation that does not require Kähler geometry, are presented at the beginning of
the [Home](README.md) page, "What is computed".

## Mathematical terms

| Term | Meaning |
|---|---|
| **jet** (of degree $`d`$) | Taylor polynomial at $`x_0`$, up to degree $`d`$ |
| **symbol** $`f`$ | function by which we multiply before projecting: $`T_{f,p}=P_p\,f\,P_p`$ (Toeplitz operator). In this wiki, "symbol" is used only in this sense |
| **parameter** | a symbolic coefficient (a letter) in the potential, in the metric of $`E`$ or in a symbol, for example $`a`$, $`b`$ in $`\varphi=s+as^2+bs^3`$; the results are then formulas in the parameters |
| $`b_{k,f}`$, $`b_{k,f,g}`$ | coefficients of the expansion of $`T_{f,p}(x,x)`$, of $`(T_{f,p}T_{g,p})(x,x)`$ |
| $`C_k(f,g)`$ | functions such that $`T_{f,p}T_{g,p}=\sum_kp^{-k}T_{C_k(f,g),p}`$ |
| Kähler potential $`\varphi`$ | real function from which the metric derives: $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$ |
| $`\partial`$, $`\bar\partial`$ | derivatives $`\partial_z=\frac12(\partial_x-i\partial_y)`$, $`\partial_{\bar z}=\frac12(\partial_x+i\partial_y)`$ |
| ℂP¹, Fubini–Study | the Riemann sphere; in the chart $`z`$, $`\varphi=\log(1+\pi\lvert z\rvert^2)`$, and then $`P_p=p+1`$ |
| bundle $`E`$, rank $`q`$ | at each point, a vector space of dimension $`q`$; the coefficients become $`q\times q`$ matrices |
| $`h^E`$, Gram matrix $`H_E`$ | inner product on $`E`$; $`H_E(z)_{kl}=h^E(e_l,e_k)`$ in a frame $`(e_1,\dots,e_q)`$ |
| holomorphic / unitary frame | basis of $`E`$ at each point, holomorphic in $`z`$ / orthonormal for $`h^E`$; the program computes in the unitary frame $`e\,H_E^{-1/2}`$ and returns the jets of $`C_k`$ in the holomorphic frame (the two coincide at $`x_0`$, where $`H_E(x_0)=I`$) |
| $`\rho`$, $`\Delta`$ | scalar curvature normalized as in Z. Lu, $`\rho=r^X/4\pi`$, so that $`b_1=\rho/2`$; Laplacian $`\Delta f=g^{\bar ji}\partial_i\partial_{\bar j}f`$ with $`g_{i\bar j}=\partial_i\partial_{\bar j}\varphi`$ (in dimension 1: $`\Delta f=g^{-1}\partial\bar\partial f`$); see [Conventions and limitations](Conventions-and-limitations.md) |
| $`r^X`$, $`\Delta`$, $`\mathrm{Ric}_\omega`$, $`\langle\cdot,\cdot\rangle_\omega`$ (Ma–Marinescu) | on the pages written in the notation of Ma–Marinescu (in particular [General formulas](General-formulas.md)): Riemannian scalar curvature of $`g^{TX}`$ ($`r^X=4\pi\rho`$), positive Laplacian ($`\Delta_{MM}=-4\pi\Delta`$), Ricci form $`\mathrm{Ric}(J\cdot,\cdot)`$, $`\mathbb C`$-bilinear pairing of forms induced by $`g^{TX}`$ |
| pluriharmonic part | terms of $`\psi`$ without $`\bar z`$ or without $`z`$: they do not change the metric and are ignored (they only change the frame of $`L`$, hence the kernels off the diagonal: [Toeplitz](Toeplitz.md), §2) |
| normal form | writing of a kernel as $`\sum_\alpha b^\alpha(G_\alpha P)`$ with $`G_\alpha`$ free of $`\bar z`$ ([Mathematics](Mathematics.md), Proposition 4.2) |
| $`\mathcal K[F,G]`$ | the polynomial such that $`(FP)\circ(GP)=\mathcal K[F,G]\,P`$ (Proposition 5.1); function `compose` |

## From paper to program: names in the code

| In the code | In mathematics |
|---|---|
| `M` (model) | the object that contains the variables (`M.z`, `M.zb`, `M.pi`, `M.par[...]`) of a computation; created by `kahler_model(n, parameters=[...])` or `Model(...)` |
| `M.z[0]`, `M.zb[0]`, `M.w[0]`, `M.wb[0]` | $`z_1`$, $`\bar z_1`$, $`w_1=z'_1`$, $`\bar w_1`$: **Python counts from 0**, the index `i` in the code is the mathematical index $`i+1`$ (unless stated otherwise, everywhere in the program) |
| `z1`, `zb1`, `w1`, `wb1` | the same variables, as they are displayed in the results |
| `pi`, `ipi` | $`\pi`$ and $`1/\pi`$ (two variables; the product `pi*ipi` is simplified to 1) |
| `M.par["c"]` | the parameter $`c`$, declared by `parameters=["c"]` |
| `psi` | $`\psi=\varphi-\pi\lvert z\rvert^2`$, the part of the potential beyond degree 2 ($`a_j=2\pi`$) |
| `HE` | the Gram matrix $`H_E`$: in plain Python, a list of $`q`$ lists of $`q`$ polynomials; in SageMath (`Kahler(phi, HE=…)`), a list of rows, a Sage matrix, or a single expression if $`E`$ has rank 1 |
| `k` (in `bergman(k)`, `toeplitz(f, k)`, `product(f, g, k)`) | the index $`k`$ of $`b_k`$, $`b_{k,f}`$, $`C_k`$ |
| `degree` (in `product`) | the degree of the requested jet of $`C_k(f,g)`$ (0: the value at $`x_0`$) |
| `O = {r: O_r}` | the operators $`\mathcal O_r`$ of $`\mathcal L_t=\mathcal L+\sum_rt^r\mathcal O_r`$ (a missing $`\mathcal O_r`$ is zero) |
| `J[r]` | the polynomial $`J_r`$ such that $`F_r=J_rP`$ |
| `t` | the expansion variable $`t=1/\sqrt p`$ (first parameter of the models made by `kahler_model`, hidden in the display) |
| `s`, `r` | variables of the **internal model** without $`\pi`$ (coordinates $`u=\sqrt\pi\,z`$, $`a_j=2`$): $`s=\pi^{-1/2}`$, $`r=s^{-1}=\pi^{1/2}`$; see [Architecture](Architecture.md) and [Computing b_k §4](Computing-bk.md) |
| `a2_3`, `a20_02` | the coefficients $`a_{2\bar3}`$ ($`n=1`$), $`a_{(2,0)\overline{(0,2)}}`$ ($`n=2`$) of the potential in Kähler normal coordinates ([Universal formulas](Universal-formulas.md)) |
| `K0` | $`K_0=\langle R^{TX}(\partial_z,\partial_{\bar z})\partial_z,\partial_{\bar z}\rangle`$ (page [Kähler case](Kahler-case.md)); $`\rho=2K_0/\pi`$ |
| `I` | the number $`i`$ (option `with_i=True`), with `I**2` simplified to $`-1`$ |

Every command has an English name and its original French name, which still works
(`kahler_model` = `modele_kahler`, `Model` = `Modele`, `parameters` = `parametres`, `product` = `produit`,
`degree` = `degre`…); the source files keep their French names (`noyau.py`, the kernel;
`developpement.py`, the expansion…).

## Python and tool terms

| Term | Meaning |
|---|---|
| **terminal** (or console, shell) | window where commands are typed on the keyboard (macOS: the *Terminal* application; Windows: *PowerShell* or *Command Prompt*; Linux: *Terminal*). The code blocks marked `bash` in this wiki are typed in a terminal; what follows `#` is a comment, not to be typed |
| `cd folder` | "change directory": move into a folder; the following commands run from this folder |
| repository folder | the folder `KernelCalculusProject` obtained by `git clone` (or by unzipping the ZIP file): the one that contains `pyproject.toml`, `kernelcalculus/`, `wiki/`… |
| **git**, `git clone`, repository | `git` is a program that keeps the version history of a code; a **repository** is a folder tracked in this way; `git clone address` downloads a copy of it. **GitHub** is the website that hosts the repository online |
| Python **interpreter** | the program `python3` (or `python`) that runs Python code; several versions may coexist on the same machine |
| **script** | a `.py` file that is run as a whole (`python my_computation.py`); only what is passed to `print(...)` is displayed |
| **notebook** (Jupyter) | document made of code cells that can be run one at a time; the last line of a cell is displayed without `print` |
| **virtual environment** (`.venv`) | folder containing a private copy of Python and of the libraries of a project; it must be **activated** in each new terminal ([Installation](Installation.md), §2) |
| **pip** | the Python library installer: `pip install name` downloads and installs a library |
| **library**, **package**, **module** | reusable code: a module is a `.py` file, a package is a folder of modules (here `kernelcalculus/`); see [Python basics](Python-basics.md) §12 |
| **dependency** | library that a package needs (here `python-flint`; optional: `sympy`, `numpy`, `mpmath`, `markdown`) |
| `import`, `from … import …` | make functions of a package or module available in one's own file |
| **python-flint** (`flint`) | library for exact computation (rationals, polynomials) written in C, which the program uses for all its computations ([Python basics](Python-basics.md) §11) |
| **SymPy** | symbolic computation library in pure Python (slow but flexible): used here for **display** (`to_sympy`, `to_latex`) and for the independent checks in the tests |
| flint **context** | the list of variables of a flint polynomial; two polynomials from different contexts cannot be added |
| **class**, **object**, **attribute**, **method** | mould / instance / attached data (`M.n`) / attached function (`X.bergman(2)`) ([Python basics](Python-basics.md) §7) |
| **cache** | results kept in memory so as not to recompute them (the $`J_r`$ in `KahlerExpansion`) |
| **docstring** | explanatory text placed at the beginning of a function or a file, between `"""`; `help(function)` displays it |
| **traceback** | message displayed by Python when a command fails; read the **last** line first ([Python basics](Python-basics.md) §3) |
| **exit code** | number that every program returns to the system when it ends: `0` if all went well, something else otherwise. The files in `tests/` return `1` at the end if a check printed `False`; in a terminal, `echo $?` displays the code of the last command ([Tests](Tests.md)) |
| **continuous integration** | service (for example GitHub Actions) that automatically reruns the tests each time code is pushed to GitHub and reports those whose exit code is not `0`; the project uses GitHub Actions ([Tests](Tests.md)) |
| **float** | number with a decimal point (`0.5`, `1/3`): approximate, hence refused by the program, which only computes with exact fractions |
| **modify in place** | change an existing object (a list, a dictionary) instead of building a new one; lists and dictionaries allow it (they are said to be *mutable*), tuples do not |
| name starting with `_` | **internal** function or attribute (`_centre`, `_vers_interne`): the user does not need to call it |
| **wiki** | set of pages linked to each other (these ones); `.md` files (Markdown, text with light formatting) of the `docs/` folder, displayed by GitHub; the code comments call them "the wiki" |

For the precise definitions: [Mathematics](Mathematics.md), [Toeplitz](Toeplitz.md), [Bundle E](Bundle-E.md).
