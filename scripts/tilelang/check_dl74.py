"""Protocol-1 entry and offline judge for #2276. No compiler import on the judge."""
import argparse
import ast
import hashlib
import json
import math
import runpy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BATCHES = ROOT / "experiments/interp_gpu/batches"
CAPACITY = 16384
REGION_OPS = ("tl.region", "tl.tileop.region")
PHASE = "frontend.get_tir/pre-LowerTileOp"
PINS = {"tilelang": "35850c06875bcc84751417982bf7b4d662bafdbc",
        "tilescale": "71e71457d40ed6e6a2dad297936bfdbff21d104b"}
# Protocol §5 environments and batch IDs. Never change a reviewed request in place.
REQUESTS = {"tilelang": ("tilelang", "tilelang-tir-001"),
            "tilescale": ("tilescale", "tilescale-tir-001"),
            "tilescale-retry": ("tilescale", "tilescale-tir-002"),
            "tilelang-bwd": ("tilelang", "tilelang-tir-002")}
BACKWARD = "bench/nanogpt/linear/tilelang/Backward/kernels.py"
BACKWARD_SHA256 = "fa5ce9c4f1a3e723849909663b678fbd416600d9b72cce059aa0367915cde692"
MOE = "bench/tilelang/fusedmoe/example_fusedmoe_tilelang.py"
LINEAR = "bench/nanogpt/linear/tilelang/Forward/kernels.py"
LINEAR_SHA256 = "ce145f4100cedc3a5383145c4e9210366b635612e2bbdee09411c4cac06b6689"
DDP = "bench/nanogpt/allreduce/tilescale/example_multimem_allreduce.py"


def cases(suite):
    if suite == "tilelang-bwd":
        row = dict(M=128, N=384, block_M=64, block_N=128, dtype="float16")
        gemm = dict(row, K=128, block_K=32, num_stages=3)
        return {"linear_dx": (BACKWARD, "linear_bwd_dx", gemm),
                "linear_dw": (BACKWARD, "linear_bwd_dw", gemm),
                "linear_db": (BACKWARD, "linear_bwd_db", row)}
    if suite == "tilelang":
        dims = dict(dhidden=384, dexpert=256, dtype="float16")
        linear = dict(M=128, N=384, K=128, block_M=64, block_N=128, block_K=32, dtype="float16")
        return {
            "shared": (MOE, "moe_forward_tilelang_shared", dict(dims, num_tokens=512)),
            "routed": (MOE, "moe_forward_tilelang_routed",
                       dict(dims, group_sum=512, group_count=3, n_routed_experts=4)),
            "linear_ss": (LINEAR, "linear_forward_nobias", dict(linear, num_stages=3)),
            "linear_bias": (LINEAR, "linear_forward_bias", dict(linear, num_stages=3)),
            "linear_rs": (LINEAR, "linear_forward_rs_nobias", linear),
        }
    if suite in ("tilescale", "tilescale-retry"):
        dims = dict(N=8192, block_N=1024, threads=128)
        return {key: (DDP, f"multimem_allreduce_{key}_kernel",
                      dims if key == "one_shot" else dict(dims, num_ranks=2))
                for key in ("one_shot", "two_shot", "two_shot_tma_copy")}
    raise ValueError(suite)


def identity(suite, key):
    env, _ = REQUESTS[suite]
    source, name, params = cases(suite)[key]
    return dict(phase=PHASE, pin=PINS[env], source=source, function=name, parameters=params,
                sha256=hashlib.sha256((ROOT / source).read_bytes()).hexdigest())


def observe(prim, tir):
    """Read primitive arguments, not Python call names or a printout of the IR."""
    events = []
    rank = False
    axes, scopes = {}, {}
    guards = exp2 = 0

    def operand(arg):
        if isinstance(arg, tir.Call) and str(arg.op.name) in REGION_OPS:
            arg = arg.args[0]
        if not isinstance(arg, (tir.BufferLoad, tir.BufferRegion)):
            raise ValueError(f"unexpected region {arg}")
        buf = arg.buffer
        scopes[buf.name] = str(buf.scope())
        return buf.name

    def visit(node):
        nonlocal rank, exp2, guards
        if isinstance(node, tir.For) and node.thread_binding is not None:
            axes.setdefault(node.thread_binding.thread_tag, []).append(int(node.extent))
        if isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent":
            axes.setdefault(node.node.thread_tag, []).append(int(node.value))
        if isinstance(node, tir.SBlock) and "tl.launch_threads" in node.annotations:
            for dim, extent in zip("xyz", node.annotations["tl.launch_threads"], strict=True):
                axes.setdefault("threadIdx." + dim, []).append(int(extent))
        if isinstance(node, tir.IfThenElse):
            guards += 1
        if isinstance(node, tir.BufferStore):
            events.append(["store", node.buffer.name])
        if not isinstance(node, tir.Call):
            return
        op, a = str(node.op.name), node.args
        # Both region spellings describe operands, not standalone events.
        # The enclosing operation records the underlying buffer and its scope.
        if op in REGION_OPS:
            return
        if op == "tirx.exp2":
            exp2 += 1
        elif op == "tl.get_rank":
            rank = True
        elif op == "tirx.tvm_storage_sync":
            events.append(["sync", str(a[0].value)])
        elif op == "tl.tma_store_wait":
            events.append(["wait", *map(int, a)])
        elif op.startswith("tl.tileop."):
            kind = op.split(".")[-1]
            count = {"fill": 1, "copy": 2, "gemm": 3, "reduce": 2, "multimem": 2, "tma_copy": 2}[kind]
            event = [kind, *(operand(a[i]) for i in range(count))]
            if kind == "gemm":
                # Dense ABI: transpose_A, transpose_B, M, N, K.
                event.extend(map(int, a[3:8]))
            elif kind == "reduce":
                event.extend([str(a[2].value), int(a[3]), int(a[4])])  # op, axis, clear
            elif kind == "multimem":
                event.extend(map(int, a[2:]))  # mode AND reduction kind
            elif kind == "fill":
                event.append(float(a[1].value))
            events.append(event)

    tir.stmt_functor.post_order_visit(prim.body, visit)
    # Either representation may omit unit launch dimensions.
    axes = {k: v for k, v in axes.items() if any(x != 1 for x in v)}
    return dict(rank=rank, events=events, scopes=scopes, axes=axes, guards=guards, exp2=exp2,
                tensors=[[prim.buffer_map[p].name, str(prim.buffer_map[p].dtype),
                          list(map(int, prim.buffer_map[p].shape))]
                         for p in prim.params if p in prim.buffer_map])


def encode(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) >= CAPACITY:
        raise ValueError("TIR observation exceeds protocol payload")
    return raw.ljust(CAPACITY, b"\0")


def run(inputs, outputs, launch):
    """gpurun entry. Load only the pinned factory, without the example's host harness."""
    import tilelang
    import tilelang.language as T
    import torch
    info = identity(launch.get("suite", launch["env"]), launch["case"])
    path = ROOT / info["source"]
    tree = ast.parse(path.read_text(), filename=str(path))
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == info["function"]]
    tree.body = [fn]
    scope = dict(tilelang=tilelang, T=T, math=math, __file__=str(path), __name__=__name__)
    exec(compile(tree, str(path), "exec"), scope)
    kwargs = info["parameters"].copy()
    if "dtype" in kwargs:
        kwargs["dtype"] = getattr(T, kwargs["dtype"])
    prim = scope[fn.name].get_tir(**kwargs)
    record = dict(info, structure=observe(prim, tilelang.tvm.tirx))
    outputs["tir"].copy_(torch.frombuffer(bytearray(encode(record)), dtype=torch.uint8))


def request(suite):
    env, batch_id = REQUESTS[suite]
    extra = {} if env == suite else {"suite": suite}
    previous = REQUESTS["tilescale"][1] if suite == "tilescale-retry" else None
    return dict(protocol=1, batch_id=batch_id, mode="compare", supersedes=previous,
                requires=dict(sm=90, nodes=1, gpus=1, env=env), timeout_s=300,
                tests=[dict(id=key, frontend=env, entry="scripts/tilelang/check_dl74.py::run",
                            launch=dict(env=env, case=key, **extra), inputs=[], reference=dict(kind="none"),
                            outputs=[dict(name="tir", dtype="uint8", shape=[CAPACITY], sentinel="0xad")])
                       for key in cases(suite)])


def check_sources():
    moe = runpy.run_path(str((ROOT / MOE).with_name("check_correspondence.py")))
    moe["check_blob_pin"]()
    moe["check_source"]()
    if hashlib.sha256((ROOT / LINEAR).read_bytes()).hexdigest() != LINEAR_SHA256:
        raise ValueError("Linear source differs from #204")
    linear = runpy.run_path(str((ROOT / LINEAR).with_name("check_correspondence.py")))
    linear["check_source"]()
    if hashlib.sha256((ROOT / BACKWARD).read_bytes()).hexdigest() != BACKWARD_SHA256:
        raise ValueError("Linear backward source differs from #205")
    runpy.run_path(str((ROOT / BACKWARD).with_name("check_correspondence.py")))["check_source"]()
    ddp = runpy.run_path(str((ROOT / DDP).with_name("check_sources.py")))
    ddp["check_pinned_blob"](ddp["PY_SOURCE"].read_bytes())
    ddp["check_correspondence"](ddp["PY_SOURCE"].read_text(), ddp["LEAN_KERNELS"].read_text())


def projected_events(source, name, params):
    """Derive the statement trace from the AST checked against the Lean quotation."""
    tree = ast.parse((ROOT / source).read_text())
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    events = []

    def base(arg):
        return (arg.value if isinstance(arg, ast.Subscript) else arg).id

    class Trace(ast.NodeVisitor):
        def visit_Assign(self, node):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    events.append(["store", base(target)])
            self.generic_visit(node)

        def visit_Expr(self, node):
            call = node.value
            if not isinstance(call, ast.Call):
                return
            op = ast.unparse(call.func)
            if op == "T.use_swizzle":
                return
            if op == "T.clear":
                events.append(["fill", base(call.args[0]), 0.0])
            elif op in ("T.copy", "T.tma_copy"):
                events.append([op[2:], *map(base, call.args)])
            elif op == "T.gemm":
                opts = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
                # Dense GEMM ABI reports output rows, output columns, contraction width.
                if source == BACKWARD:
                    order = ("N", "K", "M") if name == "linear_bwd_dw" else ("M", "K", "N")
                    tile = [params["block_" + k] for k in order]
                elif source == LINEAR:
                    tile = [params[k] for k in ("block_M", "block_N", "block_K")]
                else:
                    tile = [128, 128, 128]
                events.append(["gemm", *map(base, call.args), int(opts.get("transpose_A", False)),
                               int(opts.get("transpose_B", False)), *tile])
            elif op == "T.reduce_sum" and name == "linear_bwd_db":
                # At 35850c0 a shared-to-fragment reduce stages through a fresh fragment.
                src, dst = map(base, call.args)
                opts = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
                events.append(["copy", src, src + "_frag"])
                events.append(["reduce", src + "_frag", dst, "sum", opts["dim"], int(opts["clear"])])
            elif op == "T.multimem_ld_reduce":
                reduce, = call.keywords
                if ast.unparse(reduce.value) != "T.MultimemReduceOp.ADD":
                    raise ValueError("expected multicast ADD")
                events.append(["multimem", *map(base, call.args), 0, 0])
            elif op == "T.multimem_st":
                events.append(["multimem", *map(base, call.args), 1, -1])
            elif op == "T.sync_threads":
                events.append(["sync", "shared"])
            elif op == "T.tma_store_wait":
                events.append(["wait", *[int(ast.literal_eval(arg)) for arg in call.args]])
            else:
                raise ValueError(f"unmapped operation {op}")

    Trace().visit(fn)
    return events


def load_expected(suite):
    from gpurun.run import load_batch
    batch = request(suite)
    path = BATCHES / batch["batch_id"]
    if load_batch(path) != batch:
        raise ValueError("request changed")
    expected = json.loads((path / "expected.json").read_text())
    if expected.keys() != cases(suite).keys():
        raise ValueError("factory roster changed")
    for key, (source, name, params) in cases(suite).items():
        if expected[key]["events"] != projected_events(source, name, params):
            raise ValueError(f"{key}: expected events differ from transcription")
    return {key: dict(identity(suite, key), structure=obs) for key, obs in expected.items()}


def judge(suite, bundle, commit):
    from gpurun.env import mismatches
    from gpurun.platform_facts import require_platform
    from interp import tensorfile
    batch = request(suite)
    require_platform(batch, bundle)
    expected = load_expected(suite)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (not (bundle / "DONE").exists() or (bundle / "TIMEOUT").exists()
            or any(manifest[k] != batch[k] for k in ("batch_id", "protocol", "mode"))
            or manifest["request_commit"] != commit or manifest["env_mismatch"]
            or manifest["limits_exceeded"] or manifest["tests"] != dict.fromkeys(expected, "ok")
            or mismatches(batch["requires"], json.loads((bundle / "env.json").read_text()))):
        raise ValueError("incomplete, failed or mismatched batch")
    for key, record in expected.items():
        path = bundle / key
        meta = json.loads((path / "meta.json").read_text())
        tensor = tensorfile.read(path / "out/tir.tensor", meta["outputs"]["out/tir.tensor"])
        if (meta["status"] != "ok" or tensor.dtype != "uint8" or tensor.shape != (CAPACITY,)
                or tensor.data != encode(record)):
            raise ValueError(f"{key}: pre-LowerTileOp structure or identity differs")


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=REQUESTS)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("request_commit")
    args = parser.parse_args()
    check_sources()
    judge(args.suite, args.bundle, args.request_commit)
    print(args.suite, PHASE, "correspondence passed")
