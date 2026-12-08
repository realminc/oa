<p align="center">
  <a href="https://dev.realm.ws/oa/">
    <img src="https://raw.githubusercontent.com/realminc/oa/main/docs/external/asset/image/coverMl.jpg" width="100%" alt="OA machine learning cover">
  </a>
</p>

# OA Python SDK

[Realm](https://realm.ws/) · [Developer guide](https://dev.realm.ws/oa/)

`oapython` is the native Python distribution for the Rust OA runtime. It
installs the `oa` import package and mirrors Rust's public module structure:

```bash
python -m pip install oapython
```

```python
import oa

runtime = oa.Runtime()
one = oa.matrix.ones(runtime, [2, 3])
two = oa.matrix.full(runtime, [2, 3], 2.0)
total = oa.matrix.add(one, two)

assert total.shape == [2, 3]
assert total.to_list() == [3.0] * 6

image = oa.Image.new_from_matrix(oa.matrix.ones(runtime, [3, 2, 2]), "chw", "rgb")
flipped = oa.image.flip(image, horizontal=True, vertical=False)
```

Python mirrors Rust module ownership: root value aliases remain concise,
stateless operations live in `oa.matrix`, and the runtime owner is explicit.
Callers may use ordinary local abbreviations such as `import oa.matrix as oam`
or `import oa.core as oac`; OA does not publish duplicate alias modules. Host
observation through `read_f32()` or `to_list()` is the synchronization boundary.

The canonical PyO3 implementation lives in `pyo3/`. Root
`../pyproject.toml` and `../uv.lock` own packaging and environment
metadata; this directory owns the importable `oa` package and the native
extension crate. Runnable examples and tutorials live in the standalone
`oasdk` companion repository.

Build from the repository root with:

```bash
python3 tool/build/workflow.py --profile debug --python-only
```

The workflow creates or reuses the root `.venv`, rebuilds the native extension,
then verifies package imports and native/distribution version agreement in a
fresh Python process. Re-run it after changing native exports; an older installed
extension does not gain renamed classes from edits to the Python wrappers.

Tests are located in the repository `test/py/` directory and run with:

```bash
.venv/bin/python -m unittest discover -s test/py -v
```

Build the portable Python 3.10+ Linux wheel with:

```bash
.venv/bin/pip install ziglang
PATH="$PWD/.venv/bin:$PATH" ZIG_COMMAND=python-zig .venv/bin/maturin build --release --zig
```

The explicit Zig build prevents a developer workstation's newer glibc symbols
from leaking into a wheel labeled for PyPI.

The Rust-first preview exposes runtime ownership and logging, explicit
events, typed dense matrices, Matrix and ML functional operations, Image
values/codecs/transforms, Audio values/codecs/DSP/capture/playback,
cryptography, vision metrics, and the current Video surface.

Neural-network modules, optimizers, training sessions and programs, callbacks,
reinforcement-learning trainers, precision policies, and flow matching remain
experimental. Python targets compute, ML, media, Plot, and Viewer preview;
low-level Vulkan and UI construction remain Rust-only. Capability admission and
hardware qualification are separate from binding availability.

OA is licensed under the Apache License, Version 2.0. See `LICENSE`.

<p align="center">
  <a href="https://realm.ws/">
    <img src="https://raw.githubusercontent.com/realminc/oa/main/docs/external/asset/image/realmIdentityAscii.gif" width="100%" alt="Realm animated ASCII identity">
  </a>
</p>
