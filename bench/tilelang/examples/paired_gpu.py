"""Protocol 1 pairs for #2586 and #2673. Use --write to regenerate the requests."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

BATCHES = ROOT / "experiments/interp_gpu/batches"
DEPTH = "HyperConnectionsDepth"
WIDTH = "HyperConnectionsWidth"
LOG = "LogExp"
SOFT = "SoftmaxReciprocal"
V36 = "GemmSoftmax"
# A 3 by 2 grid and two K tiles. The softmax pair uses four complete rows.
GM, GN, GK, BM, BN, BK = 64, 192, 64, 32, 64, 32
SM, SB = 4, 128
PAIRS = {
    V36: ["stable_softmax", "gemm"],
    DEPTH: ["scalarKernel", "scalarOptimized", "matrixKernel", "matrixOptimized"],
    WIDTH: ["scalarKernel", "scalarMiddle", "scalarOptimized", "matrixKernel",
            "matrixMiddle", "matrixOptimized"],
    LOG: ["log_exp", "log_exp_guarded"],
    SOFT: ["stable_softmax", "reciprocal_softmax"],
}
# One full matrix tile fits the Triton dot minimum. Two rows exercise the batch stride.
M, B, S, N, D, ITERS, TAU = 2, 32, 16, 16, 16, 2, 1.25


def input_spec(name, shape, seed, dtype="fp32"):
    gen = {"class": "normal", "seed": seed}
    return dict(name=name, shape=shape, dtype=dtype, gen=gen,
                sha256=gen_inputs.generate(dtype, shape, gen).sha256())


def case(family, op, frontend, control=False):
    matrix = op.startswith("matrix")
    if family == DEPTH:
        shapes = [[M, S, D], [M, N, D], [N, S]] if matrix else [[M], [M], [1]]
        out = shapes[0]
    elif family == WIDTH:
        shapes = [[M, S, D], [S, S], [S, N]] if matrix else [[M], [1], [1]]
        out = [M, S + N, D] if matrix else [M, 2]
    else:
        shapes, out = [[M, B]], [M, B]
    dtype, sentinel = ("bf16", "0x7fcd") if family == SOFT else ("fp32", "0x7fc0dead")
    tile = frontend == "tilelang"
    path = (f"bench/tilelang/examples/{family.lower()}/kernels.py" if tile
            else f"bench/examples/{family}/{family}.py")
    input_dtype = "fp32"
    if family == V36:
        path = f"bench/equiv/cross_frontend_gemm_softmax/kernels_{frontend}.py"
        if op == "gemm":
            if control:
                raise ValueError("wrong_base is a softmax control")
            shapes, out = [[GM, GK], [GK, GN]], [GM, GN]
            dtype, sentinel = "fp16", "0x7ecd"
        else:
            shapes, out = [[SM, SB]], [SM, SB]
            dtype, sentinel = "bf16", "0x7fcd"
        input_dtype = dtype
    source = (ROOT / path).read_bytes()
    launch = dict(family=family, op=op, frontend=frontend, control=control,
                  source_path=path, source_sha256=hashlib.sha256(source).hexdigest(),
                  compile_options={"tl.enable_fast_math": False} if tile else {"enable_fp_fusion": False})
    if family in (DEPTH, WIDTH):
        launch["tau"] = TAU
        if matrix:
            launch["iters"] = ITERS
    return dict(id=op + ("/wrong_base" if control else "/normal"), frontend=frontend,
                entry="bench/tilelang/examples/paired_gpu.py::run", launch=launch,
                inputs=[input_spec(f"x{i}", shape, 258600 + i, input_dtype) for i, shape in enumerate(shapes)],
                outputs=[dict(name="y", shape=out, dtype=dtype, sentinel=sentinel)],
                reference={"kind": "none"})


def request(family, frontend):
    tests = [case(family, op, frontend) for op in PAIRS[family]]
    tests.append(case(family, PAIRS[family][0], frontend, True))
    return dict(protocol=1, batch_id=f"paired-{family.lower()}-{frontend}-001", mode="compare",
                requires=dict(sm=90, gpus=1, nodes=1, env=frontend), timeout_s=600,
                notes=[("#2673" if family == V36 else "#2586") +
                       ". Judge both environments together on identical generated inputs.",
                       "wrong_base: TileLang gets zero for log2(e). Triton repeats the original.",
                       "The control must disagree numerically, all other pairs must agree."],
                tests=tests)


def run(inputs, outputs, launch):
    """Load just the pinned source and check all launch fields before calling the JIT."""
    family, op, frontend = (launch[k] for k in ("family", "op", "frontend"))
    if frontend not in ("tilelang", "triton") or op not in PAIRS[family]:
        raise ValueError("unexpected entry")
    expected = case(family, op, frontend, launch["control"])
    if launch != expected["launch"]:
        raise ValueError("source pin or launch mismatch")
    import torch
    spec = importlib.util.spec_from_file_location("paired_kernel", ROOT / launch["source_path"])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    args = [inputs[x["name"]] for x in expected["inputs"]]
    out = outputs["y"]
    if family == V36 and op == "stable_softmax":
        scale = 0.0 if frontend == "tilelang" and launch["control"] else math.log2(math.e)
        args.append(torch.tensor([scale], device=out.device, dtype=torch.bfloat16))
    hc = family in (DEPTH, WIDTH)
    matrix = op.startswith("matrix")
    if frontend == "tilelang":
        fn = getattr(module, op)
        if family == V36:
            dims = (GM, GN, GK, BM, BN, BK, 2) if op == "gemm" else (SM, SB)
        else:
            consts = [0.0 if launch["control"] else math.log2(math.e), math.log(2.0)]
            if hc:
                args.append(torch.tensor([TAU], device=out.device, dtype=torch.float32))
            args.append(torch.tensor(consts, device=out.device, dtype=torch.float32))
            dims = (M, S, N, D, ITERS) if matrix else ((M,) if hc else (M, B))
        kernel = fn.compile(*args, *dims)
        y = kernel(*args)
        if y.shape != out.shape or y.dtype != out.dtype:
            raise ValueError("TileLang output shape or dtype mismatch")
        out.copy_(y)
        return
    name = {"scalarOptimized": "optimizedKernel", "scalarMiddle": "middleKernel"}.get(op, op)
    fn = getattr(module, name)
    if family == V36:
        if op == "gemm":
            fn[(GN // BN, GM // BM)](*args, out, GN, GK, BM, BN, BK, GK // BK,
                                     enable_fp_fusion=False)
        else:
            fn[(SM,)](*args, out, SB, enable_fp_fusion=False)
        return
    if not hc:
        fn[(M,)](*args, out, B, enable_fp_fusion=False)
        return
    buffers = [out]
    if family == WIDTH:
        buffers = [torch.full(shape, float("nan"), dtype=out.dtype, device=out.device)
                   for shape in ([[M, S, D], [M, N, D]] if matrix else [[M], [M]])]
    dims = (S, N, D, ITERS) if matrix else ()
    fn[(M,)](*args, *buffers, TAU, *dims, enable_fp_fusion=False)
    if family == WIDTH:
        out.copy_(torch.cat(buffers, dim=1) if matrix else torch.stack(buffers, dim=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    for_write = parser.parse_args().write
    for family in PAIRS:
        for frontend in ("tilelang", "triton"):
            batch = request(family, frontend)
            path = BATCHES / batch["batch_id"] / "batch.json"
            if for_write:
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(batch, indent=2) + "\n")
            elif json.loads(path.read_text()) != batch:
                raise ValueError(f"{path.name} drift in {path.parent.name}")
            print(batch["batch_id"], len(batch["tests"]))
