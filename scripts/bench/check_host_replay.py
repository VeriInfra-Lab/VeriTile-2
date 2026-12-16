"""Read-only, source-specific replay of the list 39 host paths (#1789).

Read the checked-in Python snapshots as data. No CUDA imports or execution.
The trace counts successful host submissions per rank, not completions or
retries. It covers only the indicated entrypoints and configurations.
"""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import re
import runpy

if __package__:
    from .host_replay_t08 import replay as replay_t08, check_profiler
else:
    from host_replay_t08 import replay as replay_t08, check_profiler

DIST = Path(__file__).resolve().parents[2] / "bench/dist"
TUT = DIST / "tutorials"
D1 = DIST / "moe/all_to_all_single_2d"
SOURCES = {
    "T01": (TUT / "T01/01-distributed-notify-wait.py", "e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913"),
    "T04": (TUT / "T04/04-deepseek-infer-all2all.py", "8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e"),
    "T05": (TUT / "T05/05-intra-node-reduce-scatter.py", "21359c5d1d584aca629763290aa25dc1c1938a3f79cd3a4f30bacfb1564655ad"),
    "T08": (TUT / "T08/08-overlapping-gemm-reduce-scatter.py", "af627854762a23bc2e6e07dc88d5370efc45c5c905d5c50d63f500f8ffc2b896"),
    "D1": (D1 / "all_to_all_single_2d.py", "a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6"),
    "D1-fixed": (D1 / "all_to_all_single_2d_fixed.py", "6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def single(items, label):
    result = list(items)
    require(len(result) == 1, f"{label}: expected one site, found {len(result)}")
    return result[0]


def function(tree, name):
    return single((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), name)


def entry(tree):
    return single((s for s in tree.body if isinstance(s, ast.If)
                   and ast.unparse(s.test) == "__name__ == '__main__'"), "main guard")


def target(call):
    return ast.unparse(call.func.value if isinstance(call.func, ast.Subscript) else call.func)


def calls(block, name):
    return sorted((n for n in ast.walk(block) if isinstance(n, ast.Call) and target(n) == name),
                  key=lambda n: (n.lineno, n.col_offset))


def call(block, name):
    return single(calls(block, name), name)


def keyword(site, name):
    return single((k.value for k in site.keywords if k.arg == name), name)


def assignment(block, name):
    return single((s for s in block.body if isinstance(s, (ast.Assign, ast.AnnAssign))
                   and ast.unparse(s.target if isinstance(s, ast.AnnAssign) else s.targets[0]) == name), name)


def ordered(block, *nodes):
    """A nested or conditional clear does not dominate a later launch."""
    top = [getattr(s, "value", None) for s in block.body]
    indices = []
    for node in nodes:
        if node in block.body:
            indices.append(block.body.index(node))
        else:
            require(node in top, f"conditional or nested event on line {node.lineno}")
            indices.append(top.index(node))
    require(indices == sorted(set(indices)), f"host order changed at {[n.lineno for n in nodes]}")
    require(not any(isinstance(s, (ast.Return, ast.Break, ast.Continue, ast.Raise))
                    for s in block.body[:indices[-1]]), "early exit before host event")


def lean(path, *patterns):
    source = path.read_text()
    for pattern in patterns:
        require(pattern in source, f"{path.name}: model anchor changed: {pattern}")


def current_only(fn):
    require(not any(calls(fn, s) for s in ("torch.cuda.stream", "torch.cuda.set_stream",
                "torch.cuda.Stream", "torch.cuda.default_stream")), "unexpected stream change")


def t01(tree):
    main = function(tree, "main")
    ordered(tree, call(tree, "main"))
    current_only(main)
    loop = single((s for s in main.body if isinstance(s, ast.For)), "K1 repeats")
    require(ast.unparse(call(main, "queue.fill_")) == "queue.fill_(-1)", "K1 queue initial value")
    first, reset = calls(main, "signal.fill_")
    before, barrier = calls(main, "nvshmem_barrier_all_on_stream")
    op = call(main, "producer_consumer_kernel")
    ordered(main, assignment(main, "stream"), assignment(main, "signal"), call(main, "queue.fill_"),
            first, before, assignment(main, "NUM_REPEAS"), loop)
    ordered(loop, reset, barrier, op)
    require(ast.unparse(assignment(main, "stream").value) == "torch.cuda.current_stream()"
            and all(ast.unparse(c) == "nvshmem_barrier_all_on_stream(stream)" for c in (before, barrier)),
            "K1 barriers must use the current stream")
    require(all(ast.unparse(c) == "signal.fill_(0)" for c in (first, reset))
            and ast.unparse(op.args[6]) == "signal", "K1 requires fresh zero signals")
    require(ast.unparse(loop.iter) == "range(NUM_REPEAS)" and not loop.orelse
            and ast.literal_eval(op.func.slice) == (20,), "K1 loop or CTA count")
    count = ast.literal_eval(assignment(main, "NUM_REPEAS").value)
    require(count == 20, "K1 expected 20 repeats")
    lean(TUT / "T01/Proofs/WholeBridge.lean", "(initial.cell (sig d p)).readAs .nat = some 0")
    lean(TUT / "T01/Proofs/Execution.lean", "if r < 2 ∧ pid < producers + consumers then")
    return {"K1": count}


def t05(tree):
    main = entry(tree)
    zero = call(main, "symm_sync_buf.fill_")
    before, after = calls(main, "nvshmem_barrier_all_on_stream")
    op = call(main, "reduce_scatter_intra_node")
    ordered(main, assignment(main, "symm_sync_buf"), zero, before, op, after)
    require(ast.unparse(zero) == "symm_sync_buf.fill_(0)" and ast.unparse(op.args[2]) == "symm_sync_buf"
            and all(ast.unparse(c.args[0]) == "torch.cuda.current_stream()" for c in (before, after)),
            "K11 sync buffer or outer barrier")
    fn = function(tree, "reduce_scatter_intra_node")
    current_only(fn)
    current_only(main)
    scatter, barrier, reduce = (call(fn, s) for s in ("intra_node_scatter",
        "barrier_all_intra_node_atomic_cas_block", "ring_reduce"))
    ordered(fn, assignment(fn, "stream"), scatter, barrier, reduce)
    require(ast.unparse(assignment(fn, "stream").value) == "torch.cuda.current_stream()"
            and ast.unparse(scatter.args[-1]) == ast.unparse(reduce.args[-1]) == "stream"
            and ast.literal_eval(barrier.func.slice) == (1,)
            and ast.unparse(barrier.args[-1]) == "sync_buf", "K11 must use the scatter stream and sync buffer")
    copy = function(tree, "intra_node_scatter")
    context = single((s for s in copy.body if isinstance(s, ast.With)), "scatter stream")
    loop = single((s for s in context.body if isinstance(s, ast.For)), "scatter loop")
    ordered(loop, call(copy, "remote_buf.copy_"))
    require(ast.unparse(context.items[0].context_expr) == "torch.cuda.stream(stream)"
            and ast.unparse(loop.iter) == "range(0, local_world_size)", "scatter stream or fanout")
    ring = function(tree, "ring_reduce")
    branch = single((s for s in ring.body if isinstance(s, ast.If)), "K10 grid choice")
    require(len(reduce.args) == 5 and not reduce.keywords and ring.args.args[-1].arg == "num_sms"
            and ast.literal_eval(ring.args.defaults[-1]) == -1 and ast.unparse(branch.test) == "num_sms == -1",
            "K10 persistent branch no longer disabled")
    active = single((s for s in branch.body if isinstance(s, ast.With)), "ring stream")
    require(ast.unparse(active.items[0].context_expr) == "torch.cuda.stream(stream)", "ring stream changed")
    ordered(active, call(active, "kernel_ring_reduce"))
    lean(TUT / "T05/Proofs/BarrierSpec.lean", "give (preAgent r) (Stream.streamCounter r Bool.false) .gpu",
         "[(entryEmission r t, [])] ++ k11ExpectedGroups n r t ++ [(postEmission r t, [])]",
         "(s.cell (flag r.val t.val)).readAs .nat = some 0")
    return {"K10": 1, "K11": 1}


def t04(tree):
    main = entry(tree)
    current_only(main)
    opt = single((c for c in calls(function(tree, "parse_args"), "parser.add_argument")
                  if ast.literal_eval(c.args[0]) == "--online_quant_fp8"), "quant flag")
    require(ast.literal_eval(keyword(opt, "action")) == "store_true"
            and not any(k.arg == "default" for k in opt.keywords)
            and ast.unparse(assignment(main, "ONLINE_QUANT").value) == "args.online_quant_fp8",
            "T04 quantization must be opt-in")
    loop = single((s for s in main.body if isinstance(s, ast.For)), "K6 rounds")
    alloc = assignment(main, "signal_buf")
    ordered(main, call(main, "calc_gather_index"), alloc, assignment(main, "act_pos"), loop)
    gather = function(tree, "calc_gather_index")
    ordered(gather, call(gather, "_kernel"))
    require(target(alloc.value) == "nvshmem_create_tensor" and
            ast.unparse(alloc.value.args[0]) == "[WORLD_SIZE * 2]", "T04 two signal banks")
    # Fail if a new clear is added. The ledger and first-use control must then change together.
    users = [n for n in ast.walk(main) if isinstance(n, ast.Name) and n.id == "signal_buf"]
    allowed = [alloc.target, single((c for c in calls(main, "nvshmem_free_tensor_sync")
                                    if ast.unparse(c.args[0]) == "signal_buf"), "free signal_buf").args[0]]
    allowed.extend(c.args[7] for c in calls(main, "all_to_all_kernel"))
    require(set(users) == set(allowed), "T04 signal_buf no-clear finding needs review")
    bank = ast.literal_eval(assignment(main, "act_pos").value)
    flip = single((s for s in loop.body if isinstance(s, ast.AugAssign)), "K6 bank flip")
    require(ast.unparse(flip) == "act_pos ^= 1" and ast.unparse(loop.target) == "round"
            and ast.unparse(loop.iter) == "range(1, 4)", "T04 bank or round count")
    dispatch, combine = calls(main, "all_to_all_kernel")
    split = assignment(loop, "combine_offset")
    read = assignment(loop, "combined_tokens")
    ordered(loop, flip, assignment(loop, "kwargs"), dispatch, assignment(loop, "dis_splits_buf"),
            assignment(loop, "dis_tokens_buf"), split, assignment(loop, "num_tokens_from_each_rank"),
            assignment(loop, "combine_splits_cumsum"), combine, read, assignment(loop, "combine_ref"))
    require("split_recv_buf[" in ast.unparse(assignment(loop, "dis_splits_buf").value)
            and "recv_buf[" in ast.unparse(assignment(loop, "dis_tokens_buf").value)
            and ast.unparse(split.value).startswith("dis_splits_buf[")
            and ast.unparse(read.value).startswith("send_buf["), "K6 host read buffers")
    kwargs = assignment(loop, "kwargs").value
    options = dict(zip(map(ast.literal_eval, kwargs.keys), map(ast.unparse, kwargs.values)))
    require(options["ONLINE_QUANT_FP8"] == "ONLINE_QUANT", "K6 quant flag forwarded")
    for mode, site in enumerate((dispatch, combine)):
        expected = ["send_buf", "recv_buf"] if mode == 0 else ["recv_buf", "send_buf"]
        require(list(map(ast.unparse, site.args[1:3])) == expected and ast.unparse(site.args[7]) == "signal_buf"
                and ast.literal_eval(keyword(site, "MODE")) == mode
                and ast.unparse(keyword(site, "call_count")) == ("round * 2" if not mode else "round * 2 + 1")
                and ast.unparse(keyword(site, "act_pos")) == "act_pos"
                and ast.unparse(keyword(site, None)) == "kwargs", "K6 mode, buffers, count or bank")
    events = []
    for i in range(*map(ast.literal_eval, loop.iter.args)):
        bank ^= 1
        for site in (dispatch, combine):
            mode = ast.literal_eval(keyword(site, "MODE"))
            events.append((mode, bank, i * 2 + mode))
    require(events == [(0, 0, 2), (1, 0, 3), (0, 1, 4), (1, 1, 5), (0, 0, 6), (1, 0, 7)],
            "K6 signal sequence")
    require(not calls(loop, "nvshmem_barrier_all_on_stream") and not calls(loop, "torch.cuda.synchronize"),
            "T04 extra inter-launch synchronization")
    quant = single((s for s in loop.body if isinstance(s, ast.If)), "K9 branch")
    ref = assignment(loop, "combine_ref").value
    require(ast.unparse(quant.test) == ast.unparse(ref.test) == "ONLINE_QUANT"
            and len(calls(quant, "dequant_fp8_bf16")) == 1
            and ast.unparse(ref.body) == "dequant_fp8_bf16(*quant_bf16_fp8(scattered_input_cur_rank))"
            and ast.unparse(ref.orelse) == "scattered_input_cur_rank", "K8/K9 branch")
    for wrapper, kernel in (("quant_bf16_fp8", "_quant_kernel"), ("dequant_fp8_bf16", "_dequant_kernel")):
        fn = function(tree, wrapper)
        ordered(fn, call(fn, kernel))
    require(ast.unparse(call(loop, "torch.testing.assert_close").args[0]) == "combined_tokens.float()"
            and ast.unparse(assignment(loop, "num_tokens_from_each_rank").value).endswith(".tolist()"),
            "K6 readback changed")
    lean(TUT / "T04/Proofs/HostReturnGrid.lean",
         f'if combine then "T04:{combine.lineno}-{combine.end_lineno}" else "T04:{dispatch.lineno}-{dispatch.end_lineno}"',
         f'if combine then "T04:{read.lineno}-633" else "T04:{split.lineno}-598"', ".queued stream readAt")
    return {"K5": 0, "K6": len(events), "K7": 1, "K8": 0, "K9": 0,
            "K8 opt-in": len(calls(ref, "quant_bf16_fp8")) * len(events) // 2,
            "K9 opt-in": len(calls(loop, "dequant_fp8_bf16")) * len(events) // 2}


def d1(original, fixed):
    # The original barrier is conditional. Only the repaired host has the
    # five submissions of HostBarrier.callHistory on both host branches.
    old = function(original, "all_to_all_single_2d")
    cond = single((s for s in old.body if isinstance(s, ast.If)
                   and ast.unparse(s.test) == "not is_intra_node"), "original D1 barrier")
    original_branch = single((s for s in old.body if isinstance(s, ast.If)
                              and ast.unparse(s.test) == "ctx.world_size <= ctx.local_world_size"),
                             "original topology")
    require([ast.unparse(s) for s in original_branch.body + original_branch.orelse] ==
            ["is_intra_node = True", "is_intra_node = False"], "original intra-node option")
    original_copy = call(old, "cp_from_recv_buf")
    ordered(old, call(old, "all_to_all_single_2d_kernel"), original_branch, cond, original_copy)
    ordered(cond, call(old, "nvshmem_barrier_all_on_stream"))
    require(ast.unparse(keyword(original_copy, "IS_INTRA_NODE")) == "is_intra_node",
            "original topology forwarded")
    cls = single((s for s in fixed.body if isinstance(s, ast.ClassDef)
                  and s.name == "AllToAllSingle2DContext"), "D1 context")
    init = function(cls, "__init__")
    ordered(init, assignment(init, "self.intra_node_sync_buf"), call(init, "self.intra_node_sync_buf.zero_"),
            call(init, "nvshmem_barrier_all_on_stream"))
    fn = function(fixed, "all_to_all_single_2d")
    current_only(fn)
    send, copy = call(fn, "all_to_all_single_2d_kernel"), call(fn, "cp_from_recv_buf")
    mid, trail = calls(fn, "nvshmem_barrier_all_on_stream")
    data = single((s.value for s in fn.body if isinstance(s, ast.Expr)
                   and isinstance(s.value, ast.Call) and target(s.value).endswith(".copy_")), "D1 input copy")
    disabled = assignment(fn, "is_intra_node")
    ordered(fn, data, send, disabled, mid, copy, trail)
    require(ast.literal_eval(disabled.value) is False and ast.unparse(keyword(copy, "IS_INTRA_NODE")) == "is_intra_node"
            and not any(c.args or c.keywords for c in (mid, trail)), "D1 K11 disabled and default stream")
    trace = [data, send, mid, copy, trail]
    model = (D1 / "Proofs/HostBarrier.lean").read_text().split("def callHistory ", 1)[1].split("]", 1)[0]
    expected = re.findall(r'submit r (0|sendStream) "D1:([0-9]+)"', model)
    require("sendStream : Nat := 0" in model and
            expected == [("sendStream" if c is send else "0", str(c.lineno)) for c in trace],
            "D1 submit sequence differs from callHistory")
    lean(D1 / "Proofs/HostBarrier.lean", f'"all_to_all_single_2d_fixed.py:{mid.lineno}"',
         f'"all_to_all_single_2d_fixed.py:{copy.lineno}-{copy.end_lineno}"', "2, .queued ⟨r, 0⟩ 3")
    return {"D1 sender": 1, "D1 copy": 1, "D1 K11": 0}


def pinned(name):
    path, digest = SOURCES[name]
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"{name}: source snapshot changed")
    return ast.parse(data, filename=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Triton-distributed checkout for external helper checks")
    args = parser.parse_args()
    repo = runpy.run_path(str(TUT / "T08/check_sources.py"))
    if args.checkout:
        check_profiler(repo["pinned_checkout"](args.checkout, "python/triton_dist/profiler_utils.py"))
    counts = {**t01(pinned("T01")), **t04(pinned("T04")), **t05(pinned("T05")),
              **d1(pinned("D1"), pinned("D1-fixed")),
              **replay_t08(pinned("T08"), repo["pinned_reduce_scatter"]())}
    print("| Row | Host calls per rank |")
    print("|---|---:|")
    for name, count in counts.items():
        print(f"| {name} | {count} |")
    print("| D3 | coordinator replay pending |")
    print("K1: queue -1, signal zero and stream barrier, then reset and barrier each repeat.")
    print("K6: no explicit signal_buf clear on first use of either bank. Counts 2..7 are signal values.")
    print("K10/K11: scatter, one barrier, default-grid reduce. sync buffer cleared. Stream marks are model-only.")
    print("Original D1: mid barrier only across nodes, no trailing barrier. Intra-node enables K11.")
    print("D1: per repaired call, mid and trailing barriers. num_sm = world_size is a caller condition.")
    print("T08: single-node four-rank ring. First flag clear missing. Later resets do not establish first use.")
    print("Profiler loop body:", "checked" if args.checkout else "external dependency, use --checkout")


if __name__ == "__main__":
    main()
