"""
Small helper shared by the test files: a failing test must make the program fail.

Each test file prints its checks with print(..., True/False).  By importing
    from _verification import print, fin
the file uses this version of print, which records the lines containing the value False;
at the end, fin() prints the summary and exits with code 1 if there was a failure (useful for
continuous integration: the command « python tests_x.py » is then marked as failed).

In detail, for a reader new to these notions:
  * « from _verification import print, fin » replaces, in the test file, Python's print
    function by the one defined here (same name): the output is unchanged, but every line that
    contains the value False (argument False, or the word « False » in a text) is set aside
    in the list _ECHECS.
  * The exit code is an integer returned to the system at the end of the program: 0 = success,
    any other value = failure.  sys.exit(1) stops the program with code 1.  In a Linux or
    macOS terminal, « echo $? » prints the code of the previous command.
  * Reading the output of a test: each check ends with True (passed) or False
    (failed); the last line is either « All checks passed. », or
    « *** k check(s) failed: » followed by the faulty lines.
  * Limitation: only the lines that print True/False are checked; a line that prints
    only a value (a numerical gap, a polynomial) must be read by eye.
  * builtins.print is Python's original print (the builtins module contains the built-in
    functions); *args receives all the arguments passed to print, **kw the keyword arguments (end=…).
"""
import builtins
import re
import sys

_ECHECS = []


def print(*args, **kw):
    # un argument False, ou le mot False dans un texte (f-strings : f"... : {ok}")
    if any(a is False or (isinstance(a, str) and re.search(r"\bFalse\b", a)) for a in args):
        _ECHECS.append(" ".join(str(a) for a in args))
    builtins.print(*args, **kw)


def fin():
    if _ECHECS:
        builtins.print(f"\n*** {len(_ECHECS)} check(s) failed:")
        for e in _ECHECS:
            builtins.print("   ", e)
        sys.exit(1)
    builtins.print("\nAll checks passed.")
