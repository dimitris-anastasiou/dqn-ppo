# `arm_rl` Standalone Testing

Check the [Python API](standalone_usage.md) and [model assumptions](architecture.md). All tests run on CPU and require no external datasets or hardware.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the repository root after [installation](../README.md#installation), install the test extra in the same virtual environment. Reinstall after source changes.

```bash
source .venv/bin/activate
python -m pip install '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```


---



## Software Tests

From the same shell, run the complete suite, select a focused case or list tests without executing them.

```bash
python -m pytest -v -ra --setup-show
python -m pytest -k interfaces
python -m pytest -m unit
python -m pytest -m integration
python -m pytest --collect-only
```

Inspect `--setup-show` for fixture setup and `-ra` for skips. An empty selection fails collection. Use `-m unit` for isolated cases and `-m integration` for software interfaces.

| Test file | Checks |
|---|---|
| `unit/test_arguments.py` | Training settings and exploration limits |
| `integration/test_environment.py` | Gymnasium interfaces, torque mapping and episode endings |
| `integration/test_training.py` | Replay updates, checkpoint reload and deterministic evaluation |
| `integration/test_cli.py` | Command arguments and archive creation |


---



## Coverage

From the same directory, start with fresh counters. The source setting in `pyproject.toml` measures the installed `arm_rl` package including the command entry point. It excludes tests, test support, generated build files and third-party dependencies.

```bash
coverage erase
coverage run -m pytest -v -ra --setup-show
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> A successful short run establishes that optimization and checkpoint loading work. It does not establish that the arm reliably reaches targets.
