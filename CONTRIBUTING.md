# Contributing to pyharminv

Bug reports, questions and pull requests are welcome on
[GitHub](https://github.com/aeberspaecher/pyharminv/issues). For a bug,
please include a short script with a synthetic or attached signal that
shows the problem, and the versions of Python, NumPy and SciPy.

## Development setup

```bash
git clone https://github.com/aeberspaecher/pyharminv
cd pyharminv
pip install -e ".[test,docs,examples]" ruff mypy
```

Before opening a pull request:

```bash
ruff check .                                  # lint
mypy                                          # type check
pytest                                        # tests, about 15 s
sphinx-build -W docs docs/_build/html         # docs, warnings are errors
```

CI runs the tests on Linux, macOS and Windows with Python 3.10 to 3.13,
with the oldest supported NumPy and SciPy, and with their latest releases.

## Guidelines

* **Tests with known answers.** New numerical code comes with tests on
  synthetic signals whose frequencies, widths and amplitudes are known,
  including a noisy case. `pyharminv.synthetic_signal` and
  `pyharminv.signals.random_modes` help.
* **Conventions.** Time dependence `exp(-i omega t)`, angular frequencies in
  units of `1/dt`, amplitudes referred to the first sample. See the
  Conventions section of the documentation.
* **Docstrings** follow the numpydoc format; the API reference is built
  from them.
* **Notebooks** are stored with their outputs. Re-run a notebook you change
  from top to bottom before committing it.
* **Changelog.** Add a line to `CHANGELOG.md` for every user-visible change.

## API stability

pyharminv follows [semantic versioning](https://semver.org) from 1.0.0 on:

* The public API is what `pyharminv.__all__` exports, the attributes and
  methods of the result classes, and the documented arguments of public
  functions. Names starting with an underscore are private.
* Options after the data, the sampling interval and other required
  arguments are keyword-only, so new options can be added in minor
  releases.
* A public name or argument is removed only in a major release, after at
  least two minor releases in which it raises a `DeprecationWarning`.
* Numerical results may change slightly between minor releases when an
  algorithm improves; such changes are noted in the changelog.

## License

By contributing you agree that your contributions are licensed under the
project's BSD 3-clause license.
