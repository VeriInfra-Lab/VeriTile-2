"""Protocol 1 request generator and TileLang harness for `tilelang-nanogpt-sqrt-001` (#2782).

Two kinds of test, one per nanoGPT TileLang kernel that used `**` on a TIR operand:

- `<family>/<kernel>/restated` runs the `T.sqrt` restatement (`kernels_sqrt.py`) and is compared
  with a Torch reference of the same arithmetic.
- `<family>/<kernel>/original` compiles the original kernel (`kernels.py`) and expects pinned
  TileLang to reject it with `TypeError: unsupported operand type(s) for ** or pow()`. It then
  raises the tagged `SqrtBatchCompileRejected` (exit 3, `compile_error`). An original that compiles
  raises `SqrtBatchOriginalCompiled`, whose name contains `compil`, so `gpurun` also records it as a
  `compile_error`; one that fails for another reason is recorded by its exception class. Either
  way its stderr lacks the `SqrtBatchCompileRejected` line, and the judge reports FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BATCH_ID = "tilelang-nanogpt-sqrt-001"
ENTRY = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
POW_ERROR = "unsupported operand type(s) for ** or pow()"
TAG = "SqrtBatchCompileRejected"
N = 256
ROWS, COLS = 4, 64
ADAMW = {"lr": 1e-3, "decay": 0.1, "beta1": 0.9, "beta2": 0.95, "step": 3, "eps": 1e-8}

SOURCES = {
    family: {kind: f"bench/nanogpt/{family}/tilelang/{name}"
             for kind, name in (("original", "kernels.py"), ("restated", "kernels_sqrt.py"))}
    for family in ("adamw", "gelu", "grad_clip", "layernorm")
}
SHA256 = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
          for kinds in SOURCES.values() for path in kinds.values()}


class SqrtBatchCompileRejected(Exception):
    """Pinned TileLang rejected `**` on a TIR operand, as expected for an original kernel."""


class SqrtBatchOriginalCompiled(Exception):
    """An original `**` kernel compiled: the expected rejection did not happen."""


def _vec(name, seed):
    return {"name": name, "dtype": "fp32", "shape": [N], "gen": {"class": "normal", "seed": seed}}


def _out(name, shape):
    return {"name": name, "dtype": "fp32", "shape": shape, "sentinel": "0x7fc00001"}


# family, kernel, inputs, restated outputs
KERNELS = [
    ("adamw", "adamw_step", [_vec(n, 278200 + k) for k, n in enumerate("pgmv")],
     [_out(n, [N]) for n in ("p_out", "m_out", "v_out")]),
    ("adamw", "adamw_coupled_l2_step", [_vec(n, 278210 + k) for k, n in enumerate("pgmv")],
     [_out(n, [N]) for n in ("p_out", "m_out", "v_out")]),
    ("gelu", "gelu_backward", [_vec("x", 278220), _vec("dy", 278221)], [_out("dx", [N])]),
    ("grad_clip", "coefficient",
     [{"name": "total", "dtype": "fp32", "shape": [1], "gen": {"class": "normal", "seed": 278230}}],
     [_out("norm", [1]), _out("coeff", [1])]),
    ("layernorm", "layernorm_forward_bias",
     [{"name": "x", "dtype": "fp32", "shape": [ROWS, COLS], "gen": {"class": "normal", "seed": 278240}},
      {"name": "w", "dtype": "fp32", "shape": [COLS], "gen": {"class": "normal", "seed": 278241}},
      {"name": "b", "dtype": "fp32", "shape": [COLS], "gen": {"class": "normal", "seed": 278242}}],
     [_out("y", [ROWS, COLS]), _out("mean", [ROWS]), _out("rstd", [ROWS])]),
    ("layernorm", "layernorm_forward_nobias",
     [{"name": "x", "dtype": "fp32", "shape": [ROWS, COLS], "gen": {"class": "normal", "seed": 278250}},
      {"name": "w", "dtype": "fp32", "shape": [COLS], "gen": {"class": "normal", "seed": 278251}}],
     [_out("y", [ROWS, COLS]), _out("mean", [ROWS]), _out("rstd", [ROWS])]),
]
MARKER = {"name": "marker", "dtype": "int32", "shape": [1], "sentinel": "0x7fc00001"}


def _digest(spec):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    from interp import gen_inputs
    return gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"]).sha256()


def launch_of(family, kernel, kind):
    path = SOURCES[family][kind]
    return {"family": family, "kernel": kernel, "kind": kind, "source_path": path,
            "source_sha256": SHA256[path], "compile_options": {"tl.enable_fast_math": False},
            **({"adamw": ADAMW} if family == "adamw" else {}),
            **({"max_norm": 1.0} if family == "grad_clip" else {})}


def build_batch():
    tests = []
    for family, kernel, inputs, outputs in KERNELS:
        ins = [{**spec, "sha256": _digest(spec)} for spec in inputs]
        for kind in ("restated", "original"):
            test = {"id": f"{family}/{kernel}/{kind}", "frontend": "tilelang", "entry": f"{ENTRY}::run",
                    "launch": launch_of(family, kernel, kind), "inputs": ins,
                    "outputs": outputs if kind == "restated" else [MARKER], "repeats": 1}
            if kind == "restated":
                test["reference"] = {"kind": "torch", "entry": f"{ENTRY}::reference"}
            tests.append(test)
    return {
        "protocol": 1, "batch_id": BATCH_ID, "mode": "compare", "supersedes": None,
        "requires": {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang", "free_memory_per_gpu_gib": 1}, "timeout_s": 900,
        "notes": [
            "#2782 owner decision (a): runs the T.sqrt restatements of the nanoGPT TileLang kernels "
            "that used `**` on a TIR operand, and confirms that pinned TileLang 35850c0 rejects the "
            "originals at compile time with TypeError (as in tilelang-l71-fused-layernorm-001).",
            "One visible H800. Run each test in its own process. The `original` tests are expected "
            "to end in compile_error; preserve their stderr logs.",
        ],
        "tests": tests,
    }


def _spec_of(launch):
    for family, kernel, inputs, outputs in KERNELS:
        for kind in ("restated", "original"):
            if launch == launch_of(family, kernel, kind):
                return family, kernel, kind
    raise ValueError(f"launch parameters drift: {launch!r}")


def _module(path):
    full = ROOT / path
    if hashlib.sha256(full.read_bytes()).hexdigest() != SHA256[path]:
        raise ValueError(f"source digest drift for {path}")
    name = "nanogpt_sqrt_001_" + path.replace("/", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, full)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare(family, inputs, torch):
    """The kernel arguments. Second moments and the squared norm are squares, so nonnegative."""
    if family == "adamw":
        a = ADAMW
        cfg = [a["lr"], a["decay"], a["beta1"], a["beta2"], 1.0 - a["beta1"] ** a["step"],
               1.0 - a["beta2"] ** a["step"], a["eps"]]
        dev = inputs["p"].device
        return [inputs["p"].clone(), inputs["g"].clone(), inputs["m"].clone(), inputs["v"] * inputs["v"],
                torch.tensor(cfg, dtype=torch.float32, device=dev)], [N]
    if family == "gelu":
        consts = torch.tensor([math.log2(math.e), math.pi], dtype=torch.float32, device=inputs["x"].device)
        return [inputs["x"], inputs["dy"], consts], [N]
    if family == "grad_clip":
        total = inputs["total"] * inputs["total"]
        return [total, torch.ones_like(total), torch.empty_like(total)], []
    x = inputs["x"]
    stats = [torch.empty(ROWS, dtype=torch.float32, device=x.device) for _ in range(2)]
    vectors = [inputs["w"], inputs["b"]] if "b" in inputs else [inputs["w"]]
    return [x, *vectors, *stats], [ROWS, COLS]


def pow_rejection(error):
    """The pin's `**` TypeError in the exception chain (the builder may wrap it), or None."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, TypeError) and POW_ERROR in str(error):
            return f"TypeError: {error}"
        error = error.__cause__ or error.__context__
    return None


def run(inputs, outputs, launch):
    """`gpurun` entry: run a restatement, or expect the pin to reject an original."""
    family, kernel, kind = _spec_of(launch)
    import torch
    jit = getattr(_module(SOURCES[family][kind]), kernel)
    tensors, sizes = prepare(family, inputs, torch)
    try:
        compiled = jit.compile(*tensors, *sizes)
    except Exception as error:
        if kind == "original" and pow_rejection(error):
            raise SqrtBatchCompileRejected(f"{TAG}: {kernel}: {pow_rejection(error)}") from error
        raise
    if kind == "original":
        raise SqrtBatchOriginalCompiled(f"{kernel}: the original `**` kernel compiled")
    result = compiled(*tensors)
    if family == "adamw":
        values = {"p_out": result, "m_out": tensors[2], "v_out": tensors[3]}
    elif family == "gelu":
        values = {"dx": result}
    elif family == "grad_clip":
        values = {"norm": tensors[2], "coeff": result}
    else:
        values = {"y": result, "mean": tensors[-2], "rstd": tensors[-1]}
    for name, value in values.items():
        outputs[name].copy_(value)


def reference(inputs, outputs, launch):
    """Torch reference of the restated arithmetic, in float32 in the kernel's operation order."""
    family, kernel, kind = _spec_of(launch)
    if kind != "restated":
        raise ValueError("original tests have no reference")
    import torch
    tensors, _ = prepare(family, inputs, torch)
    if family == "adamw":
        p, g, m, v, c = tensors
        if kernel == "adamw_coupled_l2_step":
            g = g + c[1] * p
        m1 = c[2] * m + (1.0 - c[2]) * g
        v1 = c[3] * v + (1.0 - c[3]) * (g * g)
        step = c[0] * (m1 / c[4]) / (torch.sqrt(v1 / c[5]) + c[6])
        p1 = p - step if kernel == "adamw_coupled_l2_step" else p * (1.0 - c[0] * c[1]) - step
        values = {"p_out": p1, "m_out": m1, "v_out": v1}
    elif family == "gelu":
        x, dy, c = tensors
        cdf = (1.0 + torch.erf(x / (2.0 ** 0.5))) / 2.0
        density = torch.exp2((-(x * x) / 2.0) * c[0]) / torch.sqrt(2.0 * c[1])
        values = {"dx": dy * (cdf + x * density)}
    elif family == "grad_clip":
        total, max_norm, _ = tensors
        norm = torch.sqrt(total)
        values = {"norm": norm, "coeff": torch.clamp(max_norm / (norm + 1.0e-6), max=1.0)}
    else:
        x, w = tensors[0], tensors[1]
        mu = x.sum(dim=1) / COLS
        var = ((x - mu[:, None]) * (x - mu[:, None])).sum(dim=1) / COLS
        rstd = 1.0 / torch.sqrt(var + 1.0e-5)
        y = (x - mu[:, None]) * rstd[:, None] * w
        if kernel == "layernorm_forward_bias":
            y = y + tensors[2]
        values = {"y": y, "mean": mu, "rstd": rstd}
    for name, value in values.items():
        outputs[name].copy_(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Write or check batch.json for {BATCH_ID}.")
    parser.add_argument("--check", action="store_true", help="exit 1 if batch.json is stale")
    args = parser.parse_args(argv)
    rendered = json.dumps(build_batch(), indent=2) + "\n"
    target = HERE / "batch.json"
    if args.check:
        if not target.is_file() or target.read_text() != rendered:
            print("batch.json is out of date; re-run runner.py", file=sys.stderr)
            return 1
        return 0
    target.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
