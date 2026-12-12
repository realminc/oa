"""Resolve the Python interpreter environment inherited by cargo builds.

pyo3-build-config resolves its interpreter from ``PYO3_PYTHON``, then
``VIRTUAL_ENV``/``CONDA_PREFIX``, then the ``python3`` on PATH. An inherited
``VIRTUAL_ENV`` pointing at a deleted or foreign checkout's venv aborts every
cargo invocation before rustc runs, so the repository prefers its own
``.venv`` and drops environment variables that resolve to nothing.
"""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VENV = ROOT / ".venv"


def venv_python() -> Path:
	return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _virtual_env_python(venv_path: str) -> Path:
	return (
		Path(venv_path) / ("Scripts" if os.name == "nt" else "bin") / "python"
	)


def cargo_env(env: dict[str, str] | None = None) -> dict[str, str]:
	"""Return an environment in which pyo3 resolves a usable interpreter.

	Priority: an explicit ``PYO3_PYTHON`` (the caller's choice) is preserved,
	the repository ``.venv`` wins when it exists, a valid inherited
	``VIRTUAL_ENV`` or ``CONDA_PREFIX`` is kept, and variables whose
	interpreter no longer exists are removed so pyo3 falls back to PATH.
	"""
	env = dict(os.environ if env is None else env)
	if env.get("PYO3_PYTHON"):
		return env
	repo_python = venv_python()
	if repo_python.is_file():
		env["PYO3_PYTHON"] = str(repo_python)
		env["VIRTUAL_ENV"] = str(VENV)
		return env
	for name, interpreter in (
		("VIRTUAL_ENV", _virtual_env_python),
		(
			"CONDA_PREFIX",
			lambda prefix: Path(prefix)
			/ ("python.exe" if os.name == "nt" else "bin/python"),
		),
	):
		value = env.get(name)
		if value and not interpreter(value).is_file():
			env.pop(name, None)
	env.pop("VIRTUAL_ENV_PROMPT", None)
	return env
