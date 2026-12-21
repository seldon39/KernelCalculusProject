# Contributing

Thank you for your interest. This is a small research project; reviews, questions and bug reports are all welcome.

## Reviewing the code

The most useful contribution right now is a review (see "Review wanted" in [README.md](README.md)). Comments can be
sent as GitHub issues (one per topic) or as pull requests. A good starting point:

1. [docs/Mathematics.md](docs/Mathematics.md), §3–7: the algorithm in mathematical form (the model, normal form of
   polynomial kernels, composition, the recursion, the operator in holomorphic coordinates), and §9, the
   correspondence with the code;
2. [docs/Architecture.md](docs/Architecture.md) and [docs/Layers-0-and-1.md](docs/Layers-0-and-1.md): how it is
   implemented;
3. `kernelcalculus/noyau.py`, then the layers above it.

## Reporting a problem

Open an issue with: the input (potential, symbols, order), the command, the result obtained and the result
expected (with its source), your Python / SageMath / python-flint versions.

## Changing the code

Changes are proposed as pull requests (from a fork of the repository); the maintainer reviews them and decides
whether to merge them. Nothing is merged into `main` without the maintainer's approval.

1. Install in editable mode (`pip install -e ".[tout]"`, see [README.md](README.md)).
2. Follow the rules of [AGENTS.md](AGENTS.md): exact arithmetic, English aliases for public names, independent
   tests, documentation updated with the code.
3. Run the tests of the areas you changed; the CI runs all of them on every pull request.

By contributing, you agree that your contribution is distributed under the license of the project
(GPL-3.0-or-later).
