"""Process-isolated, AST-whitelisted Differentiable Reward Sandbox (SimRSI v0.3.0)."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Set

import torch

_ALLOWED_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "float": float,
    "int": int,
    "len": len,
    "sum": sum,
}

_ALLOWED_TORCH_ATTRS: Set[str] = {
    "sum",
    "mean",
    "norm",
    "linalg",
    "sqrt",
    "exp",
    "log",
    "log1p",
    "tanh",
    "sigmoid",
    "relu",
    "clamp",
    "abs",
    "maximum",
    "minimum",
    "where",
    "stack",
    "cat",
    "tensor",
    "zeros_like",
    "ones_like",
    "nn",
    "functional",
    "softplus",
    "huber_loss",
    "float64",
}

_ALLOWED_MATH_ATTRS: Set[str] = {"pi", "sqrt", "exp", "log", "tanh", "sin", "cos"}


def validate_reward_ast(code: str) -> Set[str]:
    """Static AST whitelist audit blocking imports, dunders, file/OS access, and loops."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in reward code: {exc}") from exc

    fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_reward"]
    if len(tree.body) != 1 or len(fn_defs) != 1:
        raise ValueError("Reward code must contain exactly one top-level `def compute_reward(s):`.")

    extracted_keys: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
            raise ValueError(f"Disallowed AST construct: {type(node).__name__}")
        if isinstance(node, (ast.While, ast.AsyncFor, ast.AsyncFunctionDef, ast.Try, ast.With)):
            raise ValueError(f"Disallowed control-flow construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(f"Disallowed private/dunder identifier: {node.id!r}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("__"):
            raise ValueError(f"Disallowed dunder string literal: {node.value!r}")
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            extracted_keys.add(node.slice.value)
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"Disallowed private/dunder attribute: {node.attr!r}")
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                if node.attr not in _ALLOWED_TORCH_ATTRS:
                    raise ValueError(f"Disallowed torch attribute: torch.{node.attr}")
            if isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr not in _ALLOWED_MATH_ATTRS:
                    raise ValueError(f"Disallowed math attribute: math.{node.attr}")
    return extracted_keys


@dataclass
class SubprocessSandboxReport:
    ok: bool
    error_type: str = ""
    diagnostic: str = ""
    grad_norms: Dict[str, float] = field(default_factory=dict)


_WORKER_SCRIPT = r"""
import json, math, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
import torch
torch.set_num_threads(1)

payload = json.loads(sys.stdin.read())
code = payload["code"]
shapes = payload["shapes"]

safe_imp = lambda name, *a, **kw: __import__(name, *a, **kw) if name.startswith("torch") else (_ for _ in ()).throw(ImportError(name))
allowed_globals = {
    "__builtins__": {"abs": abs, "min": min, "max": max, "float": float, "int": int, "len": len, "sum": sum, "__import__": safe_imp},
    "torch": torch,
    "math": math,
}
ns = {}
exec(compile(code, "<isolated_reward>", "exec"), allowed_globals, ns)
fn = ns["compute_reward"]

torch.manual_seed(0)
state = {}
tracked = {}
for k, shp in shapes.items():
    t = (torch.randn(tuple(shp), dtype=torch.float64) * 0.15 + 0.2).detach().requires_grad_(True)
    state[k] = t
    tracked[k] = t

out = fn(state)
if not isinstance(out, torch.Tensor):
    print(json.dumps({"ok": False, "error_type": "TYPE_ERROR", "diagnostic": "Return must be torch.Tensor"}))
    sys.exit(0)
if out.ndim != 0:
    out = out.sum()
if not torch.isfinite(out).all():
    print(json.dumps({"ok": False, "error_type": "NAN_INF", "diagnostic": "Non-finite reward value"}))
    sys.exit(0)
if not out.requires_grad:
    print(json.dumps({"ok": False, "error_type": "NON_DIFFERENTIABLE", "diagnostic": "Output detached from graph"}))
    sys.exit(0)

out.backward()
grads = {}
for k, t in tracked.items():
    if t.grad is None:
        grads[k] = 0.0
    else:
        if not torch.isfinite(t.grad).all():
            print(json.dumps({"ok": False, "error_type": "NAN_GRAD", "diagnostic": f"NaN grad on {k}"}))
            sys.exit(0)
        grads[k] = float(torch.linalg.norm(t.grad).item())

state_grad_sum = sum(v for k, v in grads.items() if k != "action")
if state_grad_sum < 1e-8:
    print(json.dumps({"ok": False, "error_type": "ZERO_GRADIENT", "diagnostic": "Zero state gradient (step function)", "grad_norms": grads}))
    sys.exit(0)

print(json.dumps({"ok": True, "error_type": "", "diagnostic": "PASS", "grad_norms": grads}))
"""


class SubprocessRewardSandbox:
    """Process-isolated reward compiler + differentiable gradient auditor."""

    def __init__(self, code: str, sample_shapes: Dict[str, tuple] | None = None, timeout: float = 5.0) -> None:
        self.code = code
        self.timeout = timeout
        used_keys = validate_reward_ast(code)
        base_shapes: Dict[str, tuple] = {
            "q": (12,),
            "v": (11,),
            "action": (4,),
            "ee_pos": (3,),
            "puck_pos": (3,),
            "puck_vxy": (2,),
            "puck_speed": (),
            "target_pos": (3,),
            "handle_pos": (3,),
            "drawer_pos": (),
            "drawer_open_disp": (),
            "puck_goal_dist": (),
            "ee_puck_dist": (),
            "ee_handle_dist": (),
            "pelvis_pos": (3,),
            "pelvis_x": (),
            "pelvis_height": (),
            "upright_z": (),
            "dist_to_box": (),
            "ee_target_dist": (),
            "hand_target_dist": (),
        }
        for k in used_keys:
            base_shapes.setdefault(k, (2,))
        shapes = sample_shapes or base_shapes
        self.report = self.verify_in_subprocess(code, shapes, timeout=timeout)
        if not self.report.ok:
            raise ValueError(f"Sandbox rejected reward [{self.report.error_type}]: {self.report.diagnostic}")

        safe_imp = lambda name, *a, **kw: __import__(name, *a, **kw) if name.startswith("torch") else (_ for _ in ()).throw(ImportError(name))
        ns: Dict[str, Any] = {}
        exec(
            compile(code, "<verified_reward>", "exec"),
            {"__builtins__": {**_ALLOWED_BUILTINS, "__import__": safe_imp}, "torch": torch, "math": math},
            ns,
        )
        self.fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor] = ns["compute_reward"]

    @staticmethod
    def verify_in_subprocess(
        code: str, shapes: Dict[str, tuple], timeout: float = 5.0
    ) -> SubprocessSandboxReport:
        try:
            validate_reward_ast(code)
        except ValueError as exc:
            return SubprocessSandboxReport(ok=False, error_type="AST_REJECTED", diagnostic=str(exc))

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        py_paths = ["/tmp/pydeps", "/tmp/SimRSI"]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(py_paths)

        try:
            proc = subprocess.run(
                [sys.executable, "-c", _WORKER_SCRIPT],
                input=json.dumps({"code": code, "shapes": {k: list(v) for k, v in shapes.items()}}),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return SubprocessSandboxReport(ok=False, error_type="TIMEOUT", diagnostic="Reward evaluation timed out")

        if proc.returncode != 0:
            return SubprocessSandboxReport(
                ok=False,
                error_type="SUBPROCESS_CRASH",
                diagnostic=(proc.stderr or proc.stdout).strip()[-400:],
            )
        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return SubprocessSandboxReport(**data)
        except Exception as exc:
            return SubprocessSandboxReport(ok=False, error_type="PARSE_ERROR", diagnostic=f"{exc}: {proc.stdout}")

    def __call__(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.fn(state)
        if not isinstance(out, torch.Tensor):
            return torch.tensor(float(out), dtype=torch.float64)
        return out
