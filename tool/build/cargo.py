#!/usr/bin/env python3
"""Run cargo with the repository Python-interpreter environment.

See python_env.py: a stale inherited ``VIRTUAL_ENV`` makes pyo3-build-config
fail every compiling cargo command. Tasks route through this entry point so
check/build/test/clippy all resolve the same interpreter.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_env import cargo_env


def main() -> None:
	args = sys.argv[1:]
	if args[:1] == ["--"]:
		args = args[1:]
	if not args:
		print("usage: oa cargo <cargo args>", file=sys.stderr)
		sys.exit(2)
	command = ["cargo", *args]
	print(f"+ {' '.join(command)}", flush=True)
	os.execvpe(command[0], command, cargo_env())


if __name__ == "__main__":
	main()
