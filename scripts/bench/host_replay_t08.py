"""T08 (#1789), pinned 7908e4ea. Count successful Python submissions per PE.

The profile is sm90+, WORLD_SIZE = LOCAL_WORLD_SIZE = 4, non-full-mesh.
Topology is a runtime choice. No claim about GPU progress or flag contents
on allocation. The pinned RS factory has no first-use clear of either half.
"""
import ast


def _require(ok, detail):
    if not ok:
        raise ValueError(f"T08 host replay: {detail}")


def _one(nodes, detail):
    matches = list(nodes)
    _require(len(matches) == 1, f"expected one {detail}, got {len(matches)}")
    return matches[0]


def _function(tree, name):
    return _one((x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == name), name)


def _calls(tree, name):
    return [x for x in ast.walk(tree) if isinstance(x, ast.Call) and ast.unparse(x.func) == name]


def _direct(block, name):
    """One unconditional call, ignoring neither duplicate nor nested calls."""
    call = _one(_calls(block, name), name)
    _require(any(getattr(s, "value", None) is call for s in block.body), f"conditional {name}")
    return call


def _args(call):
    return [ast.unparse(a) for a in call.args]


def _keywords(call):
    return {k.arg: ast.unparse(k.value) for k in call.keywords}


def _check_profiler(tree):
    fn = _function(tree, "perf_func")
    _require([a.arg for a in fn.args.args] == ["func", "iters", "warmup_iters"], "profiler signature")
    loops = [s for s in fn.body if isinstance(s, ast.For)]
    _require([ast.unparse(s.iter) for s in loops] == ["range(warmup_iters)", "range(iters)"],
             "warmup and measurement loops")
    _require(len(_calls(fn, "func")) == 2, "profiler callback multiplicity")
    for loop in loops:
        _require(len(loop.body) == 1 and not loop.orelse and not _direct(loop, "func").args
                 and ast.unparse(loop.body[0].value) == "func()",
                 "one callback per iteration")
    _require(not any(isinstance(s, (ast.If, ast.While, ast.With, ast.Try, ast.Return))
                     for s in fn.body[:-1]), "profiler control flow")


def check_profiler(tree: ast.Module) -> None:
    """Additional check on the pinned python/triton_dist/profiler_utils.py."""
    try:
        _check_profiler(tree)
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError("T08 host replay: unexpected profiler AST") from exc


def _count(tree):
    main = _one((s for s in tree.body if isinstance(s, ast.If)
                 and ast.unparse(s.test) == "__name__ == '__main__'"), "main block")
    _require(ast.unparse(main.body[0].test) == "torch.cuda.get_device_capability()[0] < 9"
             and _calls(main.body[0], "sys.exit"), "sm90 guard")
    ctx = _direct(main, "create_gemm_rs_context")
    _require(ast.unparse(main.body[14]) == "rs_stream: torch.cuda.Stream = torch.cuda.Stream(priority=-1)"
             and main.body[15].value is ctx and ast.unparse(main.body[15].targets[0]) == "dist_gemm_rs_ctx",
             "one RS stream and one shared context")
    for i, name in [(3, "WORLD_SIZE"), (4, "LOCAL_WORLD_SIZE")]:
        _require(ast.unparse(main.body[i]) == f"{name} = int(os.environ.get('{name}', 1))",
                 f"{name} must come from the launcher")
    _require(_args(ctx)[3:] == ["WORLD_SIZE", "LOCAL_WORLD_SIZE", "output_dtype", "rs_stream"],
             "context geometry")
    perf = _calls(main, "perf_func")
    _require(len(perf) == 2 and _args(perf[0].args[0])[0] == "torch_gemm_rs",
             "baseline and distributed measurements")
    call = perf[1]
    _require(any(isinstance(s, ast.Assign) and s.value is call for s in main.body)
             and ast.unparse(call.args[0].func) == "partial"
             and _args(call.args[0]) == ["gemm_rs_multi_node", "input", "weight", "dist_gemm_rs_ctx"],
             "distributed callback")
    _require(_keywords(call) == {"iters": "100", "warmup_iters": "20"}, "per-rank call count")
    _require(main.body[16].value is perf[0] and main.body[19].value is call
             and all([ast.unparse(s) for s in main.body[i:i+2]] ==
                     ["nvshmem_barrier_all_on_stream()", "torch.cuda.synchronize()"] for i in (17, 20)),
             "distributed profiling barriers")
    _require(_args(_direct(_function(tree, "gemm_rs_multi_node"), "gemm_rs_multi_node_persistent_op"))
             == ["a", "b", "ctx"], "persistent entry")
    return sum(int(v) for v in _keywords(call).values())


def _streams(tree):
    create = _function(tree, "create_gemm_rs_context")
    _require(_args(_direct(create, "create_reduce_scater_2d_ctx"))[2:5] ==
             ["rank", "world_size", "local_world_size"], "RS topology")
    ctx = _keywords(_direct(create, "GEMMReduceScatterTensorParallelContext"))
    _require(ctx["rs_stream"] == "rs_stream" and ctx["rs_ctx"] == "rs_ctx", "context streams")
    op = _function(tree, "gemm_rs_multi_node_persistent_op")
    body = [s for s in op.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    _require(len(body) == 24 and ast.unparse(body[2]) == "rs_stream = ctx.rs_stream", "RS stream alias")
    fork = _direct(op, "rs_stream.wait_stream")
    producer = _direct(op, "gemm_rs_producer_persistent")
    consumer = _one((s for s in body if isinstance(s, ast.With)), "consumer stream")
    join = _direct(op, "current_stream.wait_stream")
    _require([s.value for s in [body[-9], body[-4], body[-2]]] == [fork, producer, join]
             and body[-3] is consumer and ast.unparse(body[-10]) == "current_stream = torch.cuda.current_stream()"
             and _args(fork) == ["current_stream"] and _args(join) == ["rs_stream"],
             "fork before producer and join after RS")
    _require(ast.unparse(body[-7]) == "workspace = torch.zeros((world_size,), dtype=torch.int32, device=input.device)"
             and ast.unparse(body[-5]) == "scatter_signal = ctx.rs_ctx.scatter_signal_buf"
             and _args(producer)[3:5] == ["scatter_signal", "workspace"], "counter zero before producer")
    reduce = _direct(consumer, "reduce_scatter_2d_op")
    _require(len(consumer.items) == len(consumer.body) == 1
             and ast.unparse(consumer.items[0].context_expr) == "torch.cuda.stream(rs_stream)"
             and _args(reduce) == ["gemm_out", "ctx.rs_ctx"] and _keywords(reduce) == {"output": "output"},
             "consumer must run on rs_stream")
    kernel = "kernel_gemm_rs_producer_persistent"
    launch = _direct(_function(tree, "gemm_rs_producer_persistent"), kernel + "[grid]")
    args = [a.arg for a in _function(tree, kernel).args.args]
    _require(_args(launch)[6:8] == ["barrier", "workspace"]
             and _args(launch)[args.index("EPILOGUE_SUBTILE")] == "False", "K19 options")


def _flags(tree, rs):
    factory = _function(rs, "create_reduce_scater_2d_ctx")
    post = _function(rs, "__post_init__")
    _require(ast.unparse(factory.body[6]) == "num_signal_bufs = 2"
             and ast.unparse(factory.body[7]) ==
             "signal_bufs = nvshmem_create_tensors((world_size * num_signal_bufs,), NVSHMEM_SIGNAL_DTYPE, rank, local_world_size)"
             and _keywords(_direct(factory, "ReduceScatter2DContext"))["signal_bufs"] == "signal_bufs",
             "two flag banks")
    _require(ast.unparse(post.body[5]) == "self.nnodes = self.world_size // self.local_world_size"
             and ast.unparse(post.body[8]) == "self.scatter_signal_bufs = [buf[:self.world_size] for buf in self.signal_bufs]"
             and ast.unparse(post.body[9]) ==
             "self.rs_per_node_signal_bufs = [buf[self.world_size:self.world_size * 2] for buf in self.signal_bufs]",
             "flag split and node count")
    # A first-use clear would change the recorded limitation. A reset in
    # the previous call cannot establish it for the first warmup call.
    entry = _function(rs, "reduce_scatter_2d_op")
    reset = _function(rs, "reset_barriers")
    _require(len(entry.body) == 8 and len(reset.body) == 1, "one post-call reset")
    for block in (tree, factory, post, entry):
        for call in (n for n in ast.walk(block) if isinstance(n, ast.Call)):
            if call is entry.body[-2].value:
                continue
            _require(not isinstance(call.func, ast.Attribute) or
                     call.func.attr not in ("zero_", "fill_", "reset_barriers"), "first-use clear changed")
    _require([ast.unparse(s) for s in entry.body[-4:]] == [
        "nvshmem_barrier_all_on_stream(torch.cuda.current_stream())",
        "output = reduce_scatter_multi_node(input, ctx, output)",
        "ctx.reset_barriers()", "return output"], "RS entry barrier, work, then reset")
    _require(ast.unparse(reset.body[0]) ==
             "self.signal_bufs[self.local_rank].fill_(0)", "post-call reset")


def _ring(rs, ranks):
    driver = _function(rs, "reduce_scatter_multi_node")
    arm = driver.body[6]
    _require(ast.unparse(driver.body[3]) == "current_stream = torch.cuda.current_stream()"
             and ast.unparse(driver.body[4]) == "ctx.reduction_stream.wait_stream(current_stream)"
             and ast.unparse(arm.test) == "not has_fullmesh_nvlink()"
             and len(arm.body) == len(arm.orelse) == 1
             and ast.unparse(arm.body[0].value.func) == "reduce_scatter_for_each_node_ring"
             and ast.unparse(arm.orelse[0].value.func) == "reduce_scatter_for_each_node"
             and ast.unparse(driver.body[7].test) == "ctx.nnodes == 1"
             and isinstance(driver.body[7].body[0], ast.Return), "single-node ring dispatch")
    k20 = _one(_calls(rs, "kernel_inter_node_p2p_for_same_local_rank[grid]"), "K20")
    mesh = _function(rs, "reduce_scatter_for_each_node")
    _require(k20 in ast.walk(mesh) and any(
        isinstance(n, ast.If) and ast.unparse(n.test) == "nnodes > 1" and k20 in ast.walk(n.body[0])
        for n in ast.walk(mesh)), "K20 is multi-node mesh only")
    ring = _function(rs, "reduce_scatter_for_each_node_ring")
    nodes = _one((s for s in ring.body if isinstance(s, ast.For)), "node loop")
    ce = "reduce_scatter_ring_push_1d_intra_node_ce"
    call = _direct(nodes, ce)
    _require(ast.unparse(ring.body[1]) == "local_world_size = ctx.local_world_size"
             and ast.unparse(nodes.body[5].test) == "nnodes > 1" and not nodes.body[5].orelse
             and ast.unparse(nodes.iter) == "range(0, nnodes)"
             and ast.unparse(ring.body[6]) == "nnodes = ctx.nnodes"
             and _args(call)[1] == "local_world_size"
             and _args(call)[3] == "scatter_signal_buf_intra_node"
             and ast.unparse(call.args[5].generators[0].iter) == "ctx.rs_per_node_signal_bufs", "RS ring geometry and flags")
    ce_fn = _function(rs, ce)
    _require(ce_fn.args.args[1].arg == "num_ranks", "ring PE count")
    stages = _one((s for s in ce_fn.body if isinstance(s, ast.For)), "stage loop")
    _require(ast.unparse(stages.iter) == "range(num_ranks)" and ast.unparse(stages.target) == "stage"
             and not stages.orelse and len(stages.body) == 10, "ring stage count")
    waits = _calls(stages, "_wait_eq_cuda")
    add = _direct(stages.body[6], "add_continuous")
    _require(_one(_calls(ce_fn, "add_continuous"), "K21 wrapper") is add
             and stages.body[5].value is waits[0] and stages.body[6].body[0].value is waits[1]
             and not stages.body[6].orelse and not stages.body[7].orelse
             and [_args(c) for c in waits] == [["input_flag[segment]", "1"], ["symm_reduce_flags[rank][segment]", "1"]]
             and ast.unparse(stages.body[6].test) == "stage != 0"
             and _args(add) == ["src", "buffer", "cur_out"]
             and ast.unparse(stages.body[7].test) == "stage == num_ranks - 1"
             and isinstance(stages.body[7].body[0], ast.Break), "ring wait/add/final break")
    _require(ast.unparse(stages.body[8].test) == "stage == 0"
             and ast.unparse(stages.body[8].body[0]) == "dst.copy_(src)"
             and ast.unparse(stages.body[8].orelse[0]) == "dst.copy_(buffer)"
             and ast.unparse(stages.body[9]) == "_set_signal_cuda(symm_reduce_flags[to_rank][segment], 1)",
             "ring forwards before setting the peer flag")
    _direct(_function(rs, "add_continuous"), "add_continuous_kernel[num_ctas,]")
    return sum(stage != 0 for stage in range(ranks))


def replay(tree: ast.Module, rs: ast.Module) -> dict[str, int]:
    """Replay T08's pinned single-node four-PE ring path, per rank."""
    try:
        calls = _count(tree)
        _streams(tree)
        _flags(tree, rs)
        adds = _ring(rs, 4)
        return {"K19": calls, "K20": 0, "K21": calls * adds}
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("T08 host replay: unexpected launcher AST") from exc
