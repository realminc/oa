"""Python Module ownership tree and ScopedEval context manager.

Mirrors the Rust :class:`oa::ml::Module` / ``ModuleRegistry`` / ``ScopedEval``
contract: validated ASCII local names, unified local namespace across
parameters/buffers/children, duplicate identity and cycle rejection,
deterministic depth-first dotted traversal, recursive train/eval propagation,
and exception-safe mixed-mode restoration.
"""

from __future__ import annotations

import math
from typing import Any

from ..._native import (
	Matrix,
	Parameter,
	Sequential,
	ml_native_named_buffers,
	ml_native_named_parameters,
)


def _validate_local_name(name: str) -> str:
	if not isinstance(name, str) or not name:
		raise ValueError(
			f"module registration name {name!r} must be a nonempty ASCII identifier without dots"
		)
	first = name[0]
	if not (first.isascii() and (first.isalpha() or first == "_")):
		raise ValueError(
			f"module registration name {name!r} must be a nonempty ASCII identifier without dots"
		)
	for ch in name[1:]:
		if not (ch.isascii() and (ch.isalnum() or ch == "_")):
			raise ValueError(
				f"module registration name {name!r} must be a nonempty ASCII identifier without dots"
			)
	return name


def _join_path(prefix: str, suffix: str) -> str:
	return suffix if not prefix else f"{prefix}.{suffix}"


def _is_native_module(obj: Any) -> bool:
	if isinstance(obj, Module):
		return False
	mod_name = getattr(type(obj), "__module__", "")
	return mod_name.startswith("oa.") and callable(getattr(obj, "forward", None))


def _get_mode(obj: Any) -> bool | None:
	if isinstance(obj, Module):
		return obj._oa_training
	if hasattr(obj, "is_training"):
		return bool(obj.is_training)
	if hasattr(obj, "training"):
		return bool(obj.training)
	return None


def _set_mode_local_or_native(obj: Any, training: bool) -> None:
	if isinstance(obj, Module):
		object.__setattr__(obj, "_oa_training", bool(training))
		return
	if training:
		train_fn = getattr(obj, "train", None)
		if callable(train_fn):
			train_fn()
	else:
		eval_fn = getattr(obj, "eval", None)
		if callable(eval_fn):
			eval_fn()


def _set_mode_recursive(obj: Any, training: bool) -> None:
	if isinstance(obj, Module):
		obj.train(training)
		return
	_set_mode_local_or_native(obj, training)


def _contains_module(root: Any, target: Module, visited: set[int]) -> bool:
	if root is target:
		return True
	root_id = id(root)
	if root_id in visited:
		return False
	visited.add(root_id)
	if isinstance(root, Module):
		for child in root._oa_children.values():
			if _contains_module(child, target, visited):
				return True
	elif isinstance(root, Sequential):
		for child in root.layers():
			if _contains_module(child, target, visited):
				return True
	return False


class ScopedEval:
	"""Context manager that switches a module tree to evaluation mode and
	restores every registered module's exact prior mode on exit (including
	across exceptions and intentionally eval subtrees).
	"""

	def __init__(self, module: Any) -> None:
		self._root = module
		self._saved: list[tuple[Any, bool]] = []

	def _collect_and_eval(self, node: Any, visited: set[int]) -> None:
		node_id = id(node)
		if node_id in visited:
			return
		visited.add(node_id)

		mode = _get_mode(node)
		if mode is not None:
			self._saved.append((node, mode))

		if isinstance(node, Module):
			children = list(node._oa_children.values())
			_set_mode_local_or_native(node, False)
			for child in children:
				self._collect_and_eval(child, visited)
		elif isinstance(node, Sequential):
			children = node.layers()
			for child in children:
				self._collect_and_eval(child, visited)
			node.eval()
		else:
			if mode is not None:
				_set_mode_local_or_native(node, False)
			elif callable(getattr(node, "eval", None)):
				node.eval()

	def __enter__(self) -> ScopedEval:
		self._saved = []
		self._collect_and_eval(self._root, set())
		return self

	def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
		# Restore in forward order so container `.train()` calls (e.g. Sequential)
		# precede restoring individual children's saved modes.
		for node, previous in self._saved:
			_set_mode_local_or_native(node, previous)
		self._saved = []


class Module:
	"""Stateful neural-network component with one registered ownership tree.

	Subclasses must call ``super().__init__()`` before assigning :class:`Parameter`
	attributes, child layers, or buffers. Assigning a :class:`Parameter` or OA
	module attribute registers it automatically in declaration order; buffers are
	registered explicitly via :meth:`register_buffer` and updated via
	:meth:`replace_buffer`.
	"""

	_oa_is_module: bool = True

	def __init__(self) -> None:
		object.__setattr__(self, "_oa_parameters", {})
		object.__setattr__(self, "_oa_buffers", {})
		object.__setattr__(self, "_oa_children", {})
		object.__setattr__(self, "_oa_training", True)

	def _ensure_initialized(self) -> None:
		if "_oa_parameters" not in self.__dict__:
			raise RuntimeError(
				"Module.__init__() must be called before registering parameters, buffers, or child modules"
			)

	def _check_unused_name(self, name: str) -> str:
		name = _validate_local_name(name)
		if (
			name in self._oa_parameters
			or name in self._oa_buffers
			or name in self._oa_children
		):
			raise ValueError(f"module registration name {name!r} is already used")
		return name

	def register_parameter(self, name: str, parameter: Parameter) -> Parameter:
		"""Register one direct trainable parameter under a validated ASCII name."""
		self._ensure_initialized()
		if not isinstance(parameter, Parameter):
			raise TypeError(f"register_parameter expects a Parameter, got {type(parameter).__name__}")
		name = self._check_unused_name(name)
		for existing in self._oa_parameters.values():
			if existing.same_as(parameter):
				raise ValueError("module parameter handle is already registered")
		self._oa_parameters[name] = parameter
		object.__setattr__(self, name, parameter)
		return parameter

	def register_buffer(
		self,
		name: str,
		data: Matrix,
		*,
		persistent: bool = True,
	) -> Matrix:
		"""Register one direct non-trainable Matrix buffer."""
		self._ensure_initialized()
		if not isinstance(data, Matrix):
			raise TypeError(f"register_buffer expects a Matrix, got {type(data).__name__}")
		name = self._check_unused_name(name)
		for existing, _ in self._oa_buffers.values():
			if existing.same_value_as(data):
				raise ValueError("module buffer value is already registered")
		self._oa_buffers[name] = (data, bool(persistent))
		object.__setattr__(self, name, data)
		return data

	def replace_buffer(self, name: str, data: Matrix) -> Matrix:
		"""Replace a registered buffer with a Matrix of matching shape and dtype."""
		self._ensure_initialized()
		if not isinstance(data, Matrix):
			raise TypeError(f"replace_buffer expects a Matrix, got {type(data).__name__}")
		if name not in self._oa_buffers:
			raise KeyError(f"unknown module buffer {name!r}")
		current, persistent = self._oa_buffers[name]
		if current.shape != data.shape or current.dtype != data.dtype:
			raise ValueError(f"replacement data does not match module buffer {name!r}")
		for other_name, (existing, _) in self._oa_buffers.items():
			if other_name != name and existing.same_value_as(data):
				raise ValueError("module buffer value is already registered")
		self._oa_buffers[name] = (data, persistent)
		object.__setattr__(self, name, data)
		return data

	def register_module(self, name: str, module: Any) -> Any:
		"""Register one owned child module; the child immediately inherits train/eval mode."""
		self._ensure_initialized()
		if module is None or (
			not isinstance(module, Module) and not callable(getattr(module, "forward", None))
		):
			raise TypeError(
				f"register_module expects a Module or object exposing forward(), got {type(module).__name__}"
			)
		name = self._check_unused_name(name)
		if module is self or _contains_module(module, self, set()):
			raise ValueError("module registration would create a cycle")
		for existing in self._oa_children.values():
			if existing is module:
				raise ValueError("module child handle is already registered")
		_set_mode_recursive(module, self._oa_training)
		self._oa_children[name] = module
		object.__setattr__(self, name, module)
		return module

	def __setattr__(self, name: str, value: Any) -> None:
		if name.startswith("_oa_"):
			object.__setattr__(self, name, value)
			return
		if isinstance(value, Parameter):
			self.register_parameter(name, value)
			return
		if isinstance(value, Module) or _is_native_module(value):
			self.register_module(name, value)
			return
		if "_oa_parameters" in self.__dict__ and (
			name in self._oa_parameters
			or name in self._oa_buffers
			or name in self._oa_children
		):
			raise ValueError(
				f"cannot overwrite registered module entry {name!r}; use replace_buffer() for buffers"
			)
		object.__setattr__(self, name, value)

	# ── Direct inspection ─────────────────────────────────────────────────────

	def parameters(self) -> list[Parameter]:
		"""Return direct parameters only."""
		self._ensure_initialized()
		return list(self._oa_parameters.values())

	def named_parameters(self) -> list[tuple[str, Parameter]]:
		"""Return direct `(name, Parameter)` pairs in registration order."""
		self._ensure_initialized()
		return list(self._oa_parameters.items())

	def buffers(self, *, persistent_only: bool = False) -> list[Matrix]:
		"""Return direct non-trainable buffers only."""
		self._ensure_initialized()
		return [
			mat
			for mat, persistent in self._oa_buffers.values()
			if not persistent_only or persistent
		]

	def named_buffers(
		self,
		*,
		persistent_only: bool = False,
	) -> list[tuple[str, Matrix, bool]]:
		"""Return direct `(name, Matrix, persistent)` tuples in registration order."""
		self._ensure_initialized()
		return [
			(name, mat, persistent)
			for name, (mat, persistent) in self._oa_buffers.items()
			if not persistent_only or persistent
		]

	def children(self) -> list[tuple[str, Any]]:
		"""Return direct `(name, child)` pairs in registration order."""
		self._ensure_initialized()
		return list(self._oa_children.items())

	# ── Recursive deterministic traversal ─────────────────────────────────────

	def _collect_parameters(
		self,
		node: Any,
		prefix: str,
		seen_modules: set[int],
		output: list[tuple[str, Parameter]],
	) -> None:
		node_id = id(node)
		if node_id in seen_modules:
			label = "<root>" if not prefix else prefix
			raise RuntimeError(f"module registered through multiple tree paths, including {label}")
		seen_modules.add(node_id)

		def push(path: str, param: Parameter) -> None:
			for _, existing in output:
				if existing.same_as(param):
					raise RuntimeError(
						f"parameter registered through multiple module paths, including {path}"
					)
			output.append((path, param))

		if isinstance(node, Module):
			for name, param in node._oa_parameters.items():
				push(_join_path(prefix, name), param)
			for name, child in node._oa_children.items():
				self._collect_parameters(child, _join_path(prefix, name), seen_modules, output)
			return

		if isinstance(node, Sequential):
			layers = node.layers()
			if layers:
				for idx, layer in enumerate(layers):
					self._collect_parameters(layer, _join_path(prefix, str(idx)), seen_modules, output)
				return

		native_params = ml_native_named_parameters(node)
		if native_params is not None:
			for path, param in native_params:
				push(_join_path(prefix, path), param)
			return

		if callable(getattr(node, "all_named_parameters", None)):
			for path, param in node.all_named_parameters():
				push(_join_path(prefix, path), param)
		elif callable(getattr(node, "all_parameters", None)):
			for idx, param in enumerate(node.all_parameters()):
				push(_join_path(prefix, f"p{idx}"), param)
		elif callable(getattr(node, "parameters", None)):
			for idx, param in enumerate(node.parameters()):
				push(_join_path(prefix, f"p{idx}"), param)

	def all_named_parameters(self) -> list[tuple[str, Parameter]]:
		"""Return every parameter with its registration-derived dotted path."""
		self._ensure_initialized()
		output: list[tuple[str, Parameter]] = []
		self._collect_parameters(self, "", set(), output)
		return output

	def all_parameters(self) -> list[Parameter]:
		"""Return every parameter exactly once in deterministic depth-first order."""
		return [param for _, param in self.all_named_parameters()]

	def _collect_buffers(
		self,
		node: Any,
		prefix: str,
		seen_modules: set[int],
		output: list[tuple[str, Matrix, bool]],
	) -> None:
		node_id = id(node)
		if node_id in seen_modules:
			label = "<root>" if not prefix else prefix
			raise RuntimeError(f"module registered through multiple tree paths, including {label}")
		seen_modules.add(node_id)

		def push(path: str, mat: Matrix, persistent: bool) -> None:
			for _, existing, _ in output:
				if existing.same_value_as(mat):
					raise RuntimeError(
						f"buffer registered through multiple module paths, including {path}"
					)
			output.append((path, mat, persistent))

		if isinstance(node, Module):
			for name, (mat, persistent) in node._oa_buffers.items():
				push(_join_path(prefix, name), mat, persistent)
			for name, child in node._oa_children.items():
				self._collect_buffers(child, _join_path(prefix, name), seen_modules, output)
			return

		if isinstance(node, Sequential):
			layers = node.layers()
			if layers:
				for idx, layer in enumerate(layers):
					self._collect_buffers(layer, _join_path(prefix, str(idx)), seen_modules, output)
				return

		native_buffers = ml_native_named_buffers(node)
		if native_buffers is not None:
			for path, mat, persistent in native_buffers:
				push(_join_path(prefix, path), mat, persistent)

	def all_named_buffers(
		self,
		*,
		persistent_only: bool = False,
	) -> list[tuple[str, Matrix, bool]]:
		"""Return all direct and recursive buffers in deterministic depth-first order."""
		self._ensure_initialized()
		output: list[tuple[str, Matrix, bool]] = []
		self._collect_buffers(self, "", set(), output)
		if persistent_only:
			return [(path, mat, p) for path, mat, p in output if p]
		return output

	def all_buffers(self, *, persistent_only: bool = False) -> list[Matrix]:
		"""Return all direct and recursive buffer matrices."""
		return [mat for _, mat, _ in self.all_named_buffers(persistent_only=persistent_only)]

	def _collect_modules(
		self,
		node: Any,
		prefix: str,
		seen_modules: set[int],
		output: list[tuple[str, Any]],
	) -> None:
		node_id = id(node)
		if node_id in seen_modules:
			label = "<root>" if not prefix else prefix
			raise RuntimeError(f"module registered through multiple tree paths, including {label}")
		seen_modules.add(node_id)
		output.append((prefix, node))
		if isinstance(node, Module):
			for name, child in node._oa_children.items():
				self._collect_modules(child, _join_path(prefix, name), seen_modules, output)
		elif isinstance(node, Sequential):
			for idx, layer in enumerate(node.layers()):
				self._collect_modules(layer, _join_path(prefix, str(idx)), seen_modules, output)

	def named_modules(self, prefix: str = "") -> list[tuple[str, Any]]:
		"""Return `(dotted_path, module)` for this module and every descendant."""
		self._ensure_initialized()
		output: list[tuple[str, Any]] = []
		self._collect_modules(self, prefix, set(), output)
		return output

	def num_parameters(self) -> int:
		"""Return the total number of trainable scalar elements."""
		return sum(math.prod(param.shape) for param in self.all_parameters())

	def zero_grad(self) -> None:
		"""Clear accumulated gradients on every parameter in this module tree."""
		for param in self.all_parameters():
			param.clear_gradient()

	# ── Mode transitions ──────────────────────────────────────────────────────

	@property
	def is_training(self) -> bool:
		"""Return this module's current train/eval mode."""
		self._ensure_initialized()
		return self._oa_training

	def train(self, training: bool = True) -> Module:
		"""Set train/eval mode recursively across this module tree."""
		self._ensure_initialized()
		mode = bool(training)
		object.__setattr__(self, "_oa_training", mode)
		for child in self._oa_children.values():
			_set_mode_recursive(child, mode)
		return self

	def eval(self) -> Module:
		"""Enter evaluation mode recursively across this module tree."""
		return self.train(False)

	def scoped_eval(self) -> ScopedEval:
		"""Enter evaluation mode until the returned context manager exits."""
		return ScopedEval(self)

	# ── Forward dispatch ──────────────────────────────────────────────────────

	def forward(self, *args: Any, **kwargs: Any) -> Any:
		raise NotImplementedError(f"{type(self).__name__}.forward() is not implemented")

	def __call__(self, *args: Any, **kwargs: Any) -> Any:
		return self.forward(*args, **kwargs)


__all__ = ["Module", "ScopedEval"]
