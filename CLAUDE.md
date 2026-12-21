@AGENTS.md

## For Claude Code

- Commit only after the maintainer has approved the files and the message; never push, tag or open a pull request
  without being asked.
- Commit messages in English, in the imperative, with a short first line (as in the existing history).
- Before saying that something works, run the relevant test files and report their output; for a change that
  touches the SageMath interface, run `sage -python tests/tests_sage.py` too.
- Long test files (`tests_numerique_b3_b4.py`, `--complet` options) run in the background.
