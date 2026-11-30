"""Run the SDK's manual and managed ML workflows against an installed wheel."""

import argparse
import subprocess
import tempfile
import venv
from pathlib import Path


EXAMPLES = (
	"src/py/examples/ml/ex_ml_regression.py",
	"src/py/tutorials/ml/tu_ml_basics/tu_ml_basics.py",
)


RUN_EXAMPLE = """
import importlib.metadata
from pathlib import Path
import runpy
import sys
import oa

assert Path(oa.__file__).is_relative_to(sys.prefix)
assert importlib.metadata.version("oapython") == oa.__version__
example, device = sys.argv[1:]
if device:
	oa.Runtime.set_default(oa.Runtime(device=int(device)))
sys.argv = [example]
runpy.run_path(example, run_name="__main__")
"""

def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("wheel", type=Path)
	parser.add_argument("sdk", type=Path, help="SDK checkout paired with the wheel")
	parser.add_argument("--device", type=int, help="Explicit Vulkan device index")
	args = parser.parse_args()
	wheel = args.wheel.resolve()
	examples = [args.sdk.resolve() / path for path in EXAMPLES]
	for path in [wheel, *examples]:
		if not path.is_file():
			parser.error(f"file does not exist: {path}")

	with tempfile.TemporaryDirectory(prefix="oa-ml-wheel-") as directory:
		environment = Path(directory) / "venv"
		venv.EnvBuilder(with_pip=True).create(environment)
		python = environment / "bin/python"
		subprocess.run(
			[python, "-I", "-m", "pip", "install", "--no-deps", wheel],
			cwd=directory,
			check=True,
		)
		device = "" if args.device is None else str(args.device)
		for example in examples:
			print(f"Running {example.name} against {wheel.name}", flush=True)
			subprocess.run(
				[python, "-I", "-c", RUN_EXAMPLE, example, device],
				cwd=directory,
				check=True,
			)


if __name__ == "__main__":
	main()
