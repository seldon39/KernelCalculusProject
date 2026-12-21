# Python basics used in the program

This page explains the Python notions used in the program that go beyond a first course in
Python (such as the one taught in French *classes préparatoires*). Sections 1 to 5 are enough to
**use** the program; sections 6 to 13 are for **reading its code**. Tool terms (terminal, `pip`,
virtual environment, `git`…) are in the [Glossary](Glossary.md).

The snippets on this page are illustrations: those of sections 1, 2 and 6 use
variables (`M`, `s`, `kernel`…) defined elsewhere and do not run as they are; a line
such as `kernel[(1,)]      # 2/3` means "this expression is 2/3" (in a Python console or a
notebook, the value is displayed; in a script, you need `print(...)`).

The commands have English names; the French names still work (see [Glossary](Glossary.md)).

## 1. Counting from 0; exact numbers

**Counting from 0.** Python numbers the elements of a list or a tuple **starting from 0**:
`L[0]` is the first element. Throughout the program, the index `i` in the code therefore corresponds to
the mathematical index $`i+1`$: `M.z[0]` is $`z_1`$, `b(1)` is $`b_2`$.

**Exact numbers.** In Python, `1/3` and `0.5` are **floating-point numbers** (floats), which are approximate. The program
only computes with **exact fractions**:

```python
import flint
flint.fmpq(1, 3)           # the exact fraction 1/3
s**3 / 3                   # exact: a polynomial divided by an integer
1/3 * s**3                 # ERROR: 1/3 is a float
```

(In SageMath, `1/3` is an exact rational: the SageMath interface does not need `flint.fmpq`.)

## 2. Multiple assignment and keyword arguments

```python
z, zb, pi = M.z[0], M.zb[0], M.pi      # three assignments in one line
```

A function can have **default arguments**: `def product(self, f, g, k, degree=0)`. You can
then omit `degree` (it is 0), or give it **by name** (a *keyword argument*): `X.product(f, g, 1, degree=2)`. The
special value `None` means "nothing": `KahlerExpansion(M, psi, HE=None)` means "no
bundle $`E`$". It is tested with `if HE is None:`.

## 3. Reading an error message

When a command fails, Python displays a **traceback**: the list of the functions
called, then, **on the last line**, the type of the error and a message. Read this last
line first, then go back up to the first line that comes from **your** file: that is
where the correction is needed.

```
Traceback (most recent call last):
  File "my_computation.py", line 7, in <module>     <- your line
    b = kahler_bergman_coefficient(M, psi, 2)
  ...
ValueError: ψ must be real: ...                     <- type and message
```

Common types: `TypeError` (wrong type of data, e.g. a float), `ValueError` (right type,
wrong value), `KeyError` (key missing from a dictionary, e.g. an undeclared parameter),
`NameError` (undefined variable), `IndexError` (index too large). The program **raises** its
own errors with `raise ValueError("message")` when some data is not suitable. The construction
`try: … except ImportError: …` is used to try a command and react if it fails (used in
`exemples/exemple.py` when SymPy is not installed).

## 4. Tuples

A **tuple** is a list that **cannot be modified**, written with parentheses:

```python
alpha = (2, 0)      # the multi-index α = (2, 0)
alpha[0]            # 2
(3,)                # tuple with a single element: the comma is mandatory
```

Because it cannot be modified, a tuple can be used as a dictionary **key** (a list
cannot).

## 5. Dictionaries

A **dictionary** associates *keys* with *values*:

```python
import flint
kernel = {(1,): flint.fmpq(2, 3), (0,): 5}
kernel[(1,)]          # 2/3
(0,) in kernel        # True  : the key exists
kernel.get((5,), 0)   # 0     : default value if the key is missing
for alpha, G in kernel.items():   # loop over the (key, value) pairs
    print(alpha, G)
```

In the program, **a kernel is a dictionary** `{α : G_α}` representing
$`\sum_\alpha b^\alpha(G_\alpha P)`$. A missing key means "zero coefficient": only what is
nonzero is stored (*sparse* representation). `d.setdefault(key, value)` returns `d[key]`, creating it with
`value` if it does not exist. `d.pop(key, None)` removes the key if it exists.

**Modify or copy.** A list or a dictionary can be **modified in place** (`kernel[key] = G`,
`L.append(x)`): all the variables that refer to this same object see the change. The functions
of the program that act on kernels (`multiply_z`, `apply_b`…), on the contrary, build a
**new** dictionary and do not modify the one they are given; only the internal function
`_ajouter` modifies in place the dictionary it receives (this is intended: it is used to fill a
result under construction). `dict(d)` makes a copy of `d`.

A **polynomial** is also, internally, a dictionary `{exponents : coefficient}`:
$`3x^2y - \tfrac12`$  ↔  `{(2,1): 3, (0,0): -1/2}`. The order of the variables of a model (hence the
meaning of `e[0]`, `e[1]`… in a tuple of exponents `e`) is given in
[Architecture](Architecture.md), "Variables of the polynomials".

## 6. Comprehensions

A **comprehension** builds a list or a dictionary in one line:

```python
squares = [k**2 for k in range(5)]                         # [0, 1, 4, 9, 16]
evens = [k for k in range(10) if k % 2 == 0]               # with a filter: [0, 2, 4, 6, 8]
shifted = {alpha + (0,): G for alpha, G in kernel.items()}  # new dictionary
Id = [[1 if i == j else 0 for j in range(3)] for i in range(3)]   # 3×3 matrix (list of lists)
```

The last line is a **nested** comprehension: this is how matrices are written
(file `matrices.py`). `a if condition else b` is `a` if the condition is true, `b` otherwise.
`sum(terms, M.zero)` adds starting from the zero polynomial (and not from the integer 0, so that an empty
sum is still a polynomial). `any(...)`, `all(...)` test whether a condition is true for at least one
element, for all of them. `zip(L1, L2)` runs through two lists in parallel, `enumerate(L)` gives the pairs
(index, element).

## 7. Classes and objects

A **class** is a "mould" that groups data and functions acting on them. An
**object** is made by calling the class:

```python
from kernelcalculus import Model
M = Model(n=2, a=[1, (5, 3)], with_pi=True)   # an object of the class Model: a_1 = π, a_2 = 5π/3
M.n                              # 2: a piece of data ("attribute") of the object
p = M.z[0] * M.pi * M.ipi
M.normalize(p)                   # a function of the object ("method"): here, z1
```

(Without `with_pi=True`, the model does not know that `pi` and `ipi` are inverse to each other, and
`M.normalize(p)` would return `z1*pi*ipi` without simplifying it.) Calling a method, `M.normalize(p)`,
amounts to calling the function `normalize` of the class with the object `M` as first argument.

In the definition of a class, the special function `__init__` is called when the
object is created, and `self` denotes the object itself. An object can keep results in memory in its
attributes (a **cache**): `KahlerExpansion` thus keeps the $`J_r`$ already computed in `self._J`.
`help(KahlerExpansion)` displays the documentation (*docstring*) of the class.

**Convention.** A name that starts with an underscore (`_internal`, `_centre`) denotes an
**internal** function or attribute, which the user does not need to call. `isinstance(x, list)` tests whether `x` is
a list. An attribute can be added to an object after its creation: `kahler_model` writes
`M.avec_t = True`; `getattr(M, "avec_t", False)` reads this attribute, and returns `False` if it does not
exist (case of a `Model` created directly).

## 8. Overloading the operators `+`, `-`, `*`

If a class defines the methods `__add__`, `__sub__`, `__mul__`, Python calls them when you write
`A + B`, `A - B`, `A * B`. This is what allows the differential operators to be written as on
paper:

```python
from kernelcalculus import Model, z, zb, b, bp
M = Model(n=1, a=[2], parameters=["eps"])
eps = M.par["eps"]
O2 = (eps / 2) * (b(0) * z(0) + zb(0) * bp(0))   # ε/2 (b z + z̄ b⁺)
```

Here `b(0) * z(0)` is not a multiplication of numbers but the **composition** $`b_1 \circ z_1`$ (we
apply $`z_1`$ first, then $`b_1`$). The methods `__radd__`, `__rmul__` handle the case where the number is
on the left (`3 * O`), `__neg__` the sign `-O`. The method `__repr__` sets what `print(O)` displays.
`@staticmethod` (written before a method; a line starting with `@` is called a *decorator*)
marks a function stored in the class but which does not use `self`. A line such as
`__radd__ = __add__` (in the class) simply gives a second name to the same method.

## 9. Functions inside functions, `lambda`

```python
square = lambda x: x * x         # a small function without a name: square(3) is 9
```

A function can be defined **inside** another one; it then sees the variables of the
enclosing function. To **modify** such a variable, it must be declared `nonlocal`.
`f(*list)` calls `f` with the elements of the list as arguments; `def f(*args)` accepts any
number of arguments.

## 10. Generators (`yield`) and `itertools.product`

A function that contains `yield` produces its results **one at a time** instead of building the whole
list at once:

```python
def compositions(r):          # all lists of integers ≥ 1 with sum r
    if r == 0:
        yield []
    for first in range(1, r + 1):
        for rest in compositions(r - first):
            yield [first] + rest

for c in compositions(3):     # [1,1,1], [1,2], [2,1], [3]
    print(c)
```

`itertools.product(("P", "R"), repeat=3)` lists all the possible triples:
`("P","P","P"), ("P","P","R"), …` (8 in total).

## 11. python-flint

`flint` is the polynomial library used. The essential objects:

```python
import flint
flint.fmpq(5, 3)                                   # the exact rational 5/3
ctx = flint.fmpq_mpoly_ctx.get(["x", "y"], "lex")  # "context": variables + ordering
x, y = ctx.gens()                                  # the variables
p = 3*x**2*y - flint.fmpq(1, 2)                    # a polynomial
p.derivative(0)                                    # derivative with respect to x: 6xy
p.to_dict()                                        # {(2, 1): 3, (0, 0): -1/2}
ctx.from_dict({(1, 0): 2})                         # the polynomial 2x
```

All the polynomials of the same computation must belong to the **same context** (same variables):
this is why each function receives the model `M`, which contains this context. If you re-create
a model (`M = kahler_model(...)`), you must **recompute** the variables `z, zb, …` and the potential.
(If the new model has exactly the same variables as the old one, flint reuses the same
context and nothing shows; but as soon as the list of parameters changes, mixing old and
new polynomials causes an `IncompatibleContextError` or the program's `TypeError`.)

The coefficients are read with `c.p` (numerator) and `c.q` (denominator) of an `fmpq`;
`p.is_zero()` tests whether a polynomial is zero; `p.context()` gives its context.

## 12. Modules, packages, imports

`from kernelcalculus import KahlerExpansion` fetches `KahlerExpansion` from the package
`kernelcalculus` (the folder of the same name, installed by `pip`). `import kernelcalculus.noyau as nx` gives
access to the functions of the file `noyau.py` in the form `nx.composer(...)` (French name; the English
name `compose` is importable from the package: `from kernelcalculus import compose`). Inside the package,
the files import each other with a dot (`from .noyau import Modele`): see
[Architecture](Architecture.md).

The file `kernelcalculus/__init__.py` is executed by `import kernelcalculus`. It imports the
main functions of the various files, so that one can write `from kernelcalculus import …`
without knowing in which file they are defined. It also contains `__version__` (the version
number) and `__all__`, the list of the names that `from kernelcalculus import *` imports.

## 13. Other constructions found in the code

**Unpacking a list with one element.** `(F,) = one_element_list` "unpacks" a list (or a tuple) with a single
element. It appears in `developpement.py`: the internal function `_preparer` returns a list of matrices, here with
a single element, which is retrieved in this way.

**Slices (sub-tuples).** `e[a:b]` is the tuple of the elements with indices $`a`$ to $`b-1`$; `e[a:]` goes
to the end, `e[:b]` starts from the beginning. The program uses this constantly to cut a tuple
of exponents (see "Variables of the polynomials" in [Architecture](Architecture.md)):

```python
n = 1
e = (2, 0, 0, 1, 1, 0)       # exponents of (z1, zb1, w1, wb1, pi, ipi): the monomial z1² w̄1 π
e[0:n], e[n:2*n]             # (2,) and (0,): exponents of z and z̄
e[2*n:4*n]                   # (0, 1): exponents of w and w̄
e[:2*n] + (0, 0) + e[4*n:]   # (2, 0, 0, 0, 1, 0): the same monomial without w, w̄ (+ concatenates two tuples)
```

**Formatted strings.** `f"z{i+1}"` is the string `"z1"` if `i` is 0: what is between braces is
computed and then inserted. They are found in variable names and error messages.

**`assert` and `AssertionError`.** `raise AssertionError("…")` (in `toeplitz.py`, `fibre.py`) signals
an **internal** inconsistency (a mathematical property that should be true is not): it
is not a user error, and it should never appear.

**Miscellaneous.** `reversed(L)` runs through `L` from the end to the beginning (the letters of a word are applied from
right to left); `x |= y` means `x = x | y` (logical "or"); `sorted(d)` gives the sorted list
of the keys of a dictionary; `a // b` and `a % b` are the quotient and the remainder of Euclidean
division.

**Sets.** `{"t", "s", "r"}` is a *set* (no order, no repetition); `set(L)` is
the set of the elements of a list, `A & B` the intersection, `A - B` the difference, `A <= B` inclusion.
`{x for x in L if …}` is a set comprehension. Example in `geometrie.py`:
`{"t", "s", "r"} & set(parametres)` is the set of reserved names that the user may have used.

**Text.** `"·".join(L)` glues the strings of the list `L` together, separating them by `·`;
`map(str, L)` applies `str` (conversion to text) to each element of `L`. Thus
`"".join(map(str, (2, 3)))` is `"23"` (this is how `formel.py` builds the name `a23_…`).

**`x or y`.** Is `x` if `x` is "true" (non-empty, nonzero), otherwise `y`. `" + ".join(pieces) or "0"`
displays `0` when there is no term; `terms or {}` replaces `None` by an empty dictionary.

**Querying an object.** `hasattr(c, "to_dict")` is true if `c` has an attribute or a method
`to_dict` (this is the case for a flint polynomial, not for an `fmpq`); `getattr(M, "avec_t", False)` reads
the attribute `M.avec_t` if it exists and returns `False` otherwise (in `affichage.py`, the display module).

**Optional import.** The block
```python
try:
    import sympy
    DISPLAY = True
except ImportError:
    DISPLAY = False
```
(in `exemples/exemple.py`) tries to import SymPy; if SymPy is not installed, Python raises
the error `ImportError`, which `except` catches: the program goes on, and `DISPLAY` indicates
whether it can use the SymPy display.

**Measuring a duration.** `t0 = time.perf_counter()` reads a clock (in seconds);
`time.perf_counter() - t0` is the time elapsed since then (used by the performance tests).

**Stopping a script.** `sys.exit(1)` or `raise SystemExit("message")` stops the program with a
nonzero *exit code* (see [Glossary](Glossary.md)): this is how a test signals a failure.

**Regular expressions.** The module `re` searches for *patterns* in a text (used by the
display and evaluation code, `sagemath.py`, `dimension_n.py`, `evaluation.py`, by `tests/_verification.py`, and by
the tools that build the HTML wiki and the lab worksheet). In a pattern, `\d` is a
digit, `\w` a letter or a digit, `+` "once or more", `(...)` captures the matched piece:
`re.findall(r"etape(\d+)", "etape3 etape12")` gives `['3', '12']` (*étape* is French for "step"). The `r` in front of the string ("raw
string") prevents Python from interpreting the `\` itself.

**Test files.** The files of `tests/` often end with
`if __name__ == "__main__":`: the block that follows is executed only if the file itself is run
(`python tests/tests_lu.py`), and not when another file imports it.
