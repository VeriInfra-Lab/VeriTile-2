"""Protocol 1 compare batch for the project-written (项目自写) fused TileLang nanoGPT kernels (#2673).

`run` launches `bench/equiv/nanogpt_fusion/tilelang/kernels.py` (pinned by sha256) and
`reference` computes the same cell in float64 Torch. Two controls launch the kernel with a
zeroed input that the reference still reads, so they must disagree.
Use `--write` to regenerate batch.json and no flag to check it.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from interp import gen_inputs

BATCH_ID = "tilelang-nanogpt-fusion-001"
ENTRY = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
SOURCE = "bench/equiv/nanogpt_fusion/tilelang/kernels.py"
OPS = {"linear_gelu": "fused_linear_gelu", "linear_residual": "fused_linear_residual"}
# (case, op, M, N, K, control): the control zeroes this kernel input; the reference keeps it.
CASES = [
    ("linear_gelu/normal", "linear_gelu", 32, 48, 64, None),
    ("linear_gelu/ragged", "linear_gelu", 13, 19, 37, None),
    ("linear_residual/normal", "linear_residual", 32, 48, 64, None),
    ("linear_residual/ragged", "linear_residual", 13, 19, 37, None),
    ("linear_gelu/zero_bias", "linear_gelu", 13, 19, 37, "b"),
    ("linear_residual/zero_residual", "linear_residual", 13, 19, 37, "res"),
]
SEED = 267300


def input_spec(name, shape, seed):
    gen = {"class": "normal", "seed": seed}
    return dict(name=name, shape=shape, dtype="fp32", gen=gen,
                sha256=gen_inputs.generate("fp32", shape, gen).sha256())


def test(case_id, op, m, n, k, control):
    shapes = [("x", [m, k]), ("w", [n, k]), ("b", [n])] + ([("res", [m, n])] if op == "linear_residual" else [])
    launch = dict(case_id=case_id, op=op, m=m, n=n, k=k, control=control, source_path=SOURCE,
                  source_sha256=hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest(),
                  compile_options={"tl.enable_fast_math": False})
    return dict(id=case_id, frontend="tilelang", entry=ENTRY + "::run", launch=launch,
                inputs=[input_spec(name, shape, SEED + i) for i, (name, shape) in enumerate(shapes)],
                outputs=[dict(name="y", shape=[m, n], dtype="fp32", sentinel="0x7fc0dead")],
                reference={"kind": "torch", "entry": ENTRY + "::reference"}, repeats=1)


def build_batch():
    return dict(protocol=1, batch_id=BATCH_ID, mode="compare", supersedes=None,
                requires=dict(sm=90, gpus=1, nodes=1, env="tilelang", free_memory_per_gpu_gib=1), timeout_s=600,
                notes=["#2673, owner list 78 item 5d (b): project-written (项目自写) fused TileLang kernels "
                       "for nanoGPT linear+GELU and linear+residual. Not upstream TileLang kernels.",
                       "Every launch disables fast math. The torch reference is float64 on the same inputs.",
                       "zero_bias and zero_residual launch the kernel with that input zeroed; the reference "
                       "keeps it. Both controls must disagree; all other cases must agree."],
                tests=[test(*c) for c in CASES])


def check_launch(launch):
    expected = {t["id"]: t["launch"] for t in build_batch()["tests"]}
    if expected.get(launch.get("case_id")) != launch:
        raise ValueError("source pin or launch mismatch")


def run(inputs, outputs, launch):
    """gpurun entry: compile the pinned source and write Y."""
    check_launch(launch)
    import torch
    spec = importlib.util.spec_from_file_location("nanogpt_fusion_tilelang", ROOT / launch["source_path"])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    names = ["x", "w", "b"] + (["res"] if launch["op"] == "linear_residual" else [])
    args = [torch.zeros_like(inputs[n]) if n == launch["control"] else inputs[n] for n in names]
    kernel = getattr(module, OPS[launch["op"]]).compile(*args, launch["m"], launch["n"], launch["k"])
    y = kernel(*args)
    out = outputs["y"]
    if y.shape != out.shape or y.dtype != out.dtype:
        raise ValueError("TileLang output shape or dtype mismatch")
    out.copy_(y)


def reference(inputs, outputs, launch):
    """gpurun torch reference: the nanoGPT cell in float64 from the unmodified inputs."""
    check_launch(launch)
    import torch
    x, w, b = (inputs[n].double() for n in ("x", "w", "b"))
    z = x @ w.T + b
    if launch["op"] == "linear_gelu":
        y = z * (1 + torch.special.erf(z / 2 ** 0.5)) / 2
    else:
        y = inputs["res"].double() + z
    outputs["y"].copy_(y.float())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    path = HERE / "batch.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(build_batch(), indent=2) + "\n")
    elif json.loads(path.read_text()) != build_batch():
        raise SystemExit("batch.json drift against runner.build_batch()")
    print(BATCH_ID, len(build_batch()["tests"]), "tests")
