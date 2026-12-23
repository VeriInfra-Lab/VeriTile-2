"""Check D6 source, executed writer paths and the separate same-stream collective."""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PIN = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"
FILE = "allgather_group_gemm.py"
SWIZZLE_FILE = "threadblock_swizzle_ag_moe_triton.py"
SWIZZLE_SHA256 = "3c410b39955401dd862d757281191962eb8f08cb5ef8a23a04acfd101f46a81f"
KERNEL = "kernel_consumer_m_parallel_scatter_group_gemm"
SYNC = {"dl.wait", "dl.consume_token", "__syncthreads", "tl.atomic_add", "libshmem_device.barrier_all_block",
        "barrier_on_this_grid"}
SITE_LINES = {"_copy_and_reset_and_barrier_all_kernel": (61,62,81,82),
              "calc_sorted_gather_index_kernel": (118,124,126,129,138,142,148,160), "swizzle_2d": (),
              KERNEL: (596,600,601,602), "moe_grouped_gemm_kernel": (),
              "moe_grouped_gemm_persistent_kernel_slow": (), "moe_grouped_gemm_persistent_kernel": (),
              "moe_grouped_gemm_persistent_tma_kernel": ()}
SWIZZLE_SITE_LINES = {
    "local_segment_to_local_stage": (),
    "segment_to_stage": (),
    "get_tile_stage": (),
    "bisect_right_with_offset_kernel": (),
    "threadblock_swizzle_ag_moe_kernel": (166, 182, 183, 185, 191, 197, 206),
}


def src(file):
    return (HERE / file).read_text().split("\n", 3)[3]


def jit_roots(source):
    return {f.name:f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and any(
        ast.unparse(d.func if isinstance(d, ast.Call) else d) in {"triton.jit","triton_dist.jit"} for d in f.decorator_list)}


def nodes(code):
    return [ast.dump(s) for s in ast.parse(textwrap.dedent(code)).body]


def quote(lean, label):
    for sep in (f"def {label} ", f"def {label}\n"):
        if sep in lean:
            return nodes(lean.split(sep, 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0])
    raise KeyError(f"definition {label} not found")


def calls(fn):
    return sorted((n for n in ast.walk(fn) if isinstance(n, ast.Call)), key=lambda n: n.lineno)


def check(source, fixed):
    orig, new = jit_roots(source), jit_roots(fixed)
    assert orig.keys() == new.keys() == SITE_LINES.keys()
    for name, fn in orig.items():
        assert tuple(c.lineno for c in calls(fn) if ast.unparse(c.func) in SYNC) == SITE_LINES[name]
        if name != KERNEL:
            assert ast.dump(fn) == ast.dump(new[name])
    lean = (HERE / "Kernels.lean").read_text()
    assert quote(lean, "bootstrapTwoRanks") == [ast.dump(x) for x in orig["_copy_and_reset_and_barrier_all_kernel"].body]
    assert quote(lean, "awaitSegments") == nodes("\n".join(source.splitlines()[599:601]))
    helpers = (ROOT / "VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean").read_text()
    sys.path.insert(0, str(ROOT))
    from scripts.bench.jit_correspondence import call_signature, check_statement_function
    assert call_signature(lean, "fullBootstrapSig") == {
        "pointers": [["local_data_ptr", "fp16"], ["out_data_ptr", "fp16"], ["barrier_ptr", "i64"],
                     ["grid_barrier_ptr", "i32"]],
        "scalars": [["N", "integer"], ["rank", "integer"]],
        "constexpr": ["NUM_RANKS", "BLOCK_SIZE", "use_cooperative"],
    }, "bootstrap call signature changed"
    assert call_signature(lean, "waitSig") == {
        "pointers": [["block_barrier_ptr", "i64"]],
        "scalars": [["segment_start", "integer"], ["segment_end", "integer"]], "constexpr": [],
    }, "consumer wait signature changed"
    for name, signature in [("bootstrapTwoRanks", "fullBootstrapSig"), ("awaitSegments", "waitSig")]:
        declaration = lean.split(f"def {name} ", 1)[1].split("in triton {", 1)[0]
        assert declaration.rstrip().endswith(f"with_triton_signature {signature}"), f"{name} signature binding changed"
    # The shared checker consumes one complete declaration at a time.
    start = helpers.index("def swizzleM :")
    declaration = helpers[start:helpers.index("\n}", start) + 2]
    comparison = check_statement_function(source, declaration, "swizzle_2d", "swizzleM")
    assert comparison["status"] == "PASS" and comparison["statements"] == 7
    # Remove only rank-range loads, the wait/barrier, and its consumed token from the copy.
    orig[KERNEL].body = [n for n in orig[KERNEL].body if n.lineno not in (594,595,600,601,602)]
    assert ast.dump(orig[KERNEL]) == ast.dump(new[KERNEL]), "fixed GEMM changed a retained operation"
    # The complete fixed consumer quotation is the fixed body, byte for byte (#190).
    quoted = (HERE / "FixedConsumer.lean").read_text().split("] in triton {\n", 1)[1].split("\n}\n", 1)[0]
    fn = new[KERNEL]
    assert quoted == "\n".join(fixed.splitlines()[fn.body[0].lineno - 1:fn.end_lineno]), "fixed consumer quotation changed"
    # #1446: quoted phases and signatures of calc_sorted_gather_index_kernel.
    routing = (HERE / "RoutingSources.lean").read_text()
    assert call_signature(routing, "calcSortedSig") == {
        "pointers": [
            ["topk_ids_ptr", "i32"], ["sorted_pad_gather_index_ptr", "i32"],
            ["ntokens_pad_by_expert_acc_ptr", "i32"], ["ntokens_by_rank_by_expert_ptr", "i32"],
            ["ntokens_by_expert_by_rank_acc_ptr", "i32"], ["M_pad_ptr", "i32"],
        ],
        "scalars": [["ntokens", "i32"]],
        "constexpr": ["TP_SIZE", "NUM_EXPERTS", "TOPK", "TILE_SIZE_M", "BLOCK_SIZE"],
    }, "calc_sorted_gather_index_kernel call signature changed"
    assert call_signature(routing, "padLoopSig") == {
        "pointers": [["sorted_pad_gather_index_ptr", "i32"]],
        "scalars": [["M_pad", "i32"]],
        "constexpr": ["BLOCK_SIZE"],
    }, "pad loop call signature changed"
    cs_fn = new["calc_sorted_gather_index_kernel"]
    cs_body = cs_fn.body
    # Setup + zero + __syncthreads() = first 19 statements (L103-121).
    assert quote(routing, "setupZeroTwoByTwo") == [ast.dump(x) for x in cs_body[:19]], "routing setupZeroTwoByTwo changed"
    # Histogram atomic phase = lines 105-109 (cs_body[2:7]) + loop & barrier (cs_body[19:21]),
    # with keyword step=1 normalized to positional 1 in range(pid, num_blocks, step=1).
    hist_expected = [ast.dump(x) for x in cs_body[2:7]]
    hist_loop = ast.parse(ast.unparse(cs_body[19])).body[0]
    assert isinstance(hist_loop, ast.For) and isinstance(hist_loop.iter, ast.Call)
    assert len(hist_loop.iter.keywords) == 1 and hist_loop.iter.keywords[0].arg == "step"
    hist_loop.iter.args.append(hist_loop.iter.keywords[0].value)
    hist_loop.iter.keywords = []
    hist_expected += [ast.dump(hist_loop), ast.dump(cs_body[20])]
    assert quote(routing, "histPhase") == hist_expected, "routing histPhase changed"
    # Initial index setup, then the post-histogram load through its last barrier.
    assert quote(routing, "prefixTwoByTwo") == [ast.dump(x) for x in cs_body[:17] + cs_body[21:34]], \
        "routing prefixTwoByTwo changed"
    # #2601 / #976 A-4: prefix phase extended through the L147 counter reset (cs_body[34])
    # and non-power-of-two 3x3 specializations for setup/zero and prefix+reset.
    prefix_reset_expected = [ast.dump(x) for x in cs_body[:17] + cs_body[21:35]]
    assert quote(routing, "prefixResetTwoByTwo") == prefix_reset_expected, \
        "routing prefixResetTwoByTwo changed"
    assert quote(routing, "setupZeroThreeByThree") == [ast.dump(x) for x in cs_body[:19]], \
        "routing setupZeroThreeByThree changed"
    assert quote(routing, "prefixResetThreeByThree") == prefix_reset_expected, \
        "routing prefixResetThreeByThree changed"
    # Negative mutation self-checks on L147 counter reset (cs_body[34]).
    reset_line = "    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_raval)"
    assert ast.unparse(cs_body[34]) == reset_line.strip(), "unexpected L147 counter reset AST"
    for mutated_stmt in (
        "tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 1, mask=mask_raval)",
        "tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_by_expert)",
    ):
        mutated_expected = [ast.dump(x) for x in cs_body[:17] + cs_body[21:34]] + nodes(mutated_stmt)
        assert quote(routing, "prefixResetTwoByTwo") != mutated_expected, \
            f"missed L147 mutation in prefixResetTwoByTwo: {mutated_stmt}"
        assert quote(routing, "prefixResetThreeByThree") != mutated_expected, \
            f"missed L147 mutation in prefixResetThreeByThree: {mutated_stmt}"
    assert quote(routing, "prefixResetTwoByTwo") != [ast.dump(x) for x in cs_body[:17] + cs_body[21:34]], \
        "missed dropped L147 counter reset in prefixResetTwoByTwo"
    # Padding 0xffffffff phase = pid (cs_body[5]) + pad loop & barrier (cs_body[35:37]).
    assert quote(routing, "padPhase") == [ast.dump(cs_body[5]), ast.dump(cs_body[35]), ast.dump(cs_body[36])], \
        "routing padPhase changed"
    # Scatter atomic phase = lines 105-109 (cs_body[2:7]) + scatter loop (cs_body[37]).
    assert quote(routing, "scatterPhase") == [ast.dump(x) for x in cs_body[2:7]] + [ast.dump(cs_body[37])], \
        "routing scatterPhase changed"
    # Check same-stream routing launch order in host helpers.
    calc_helper, = [f for f in ast.parse(fixed).body if getattr(f, "name", "") == "calc_sorted_gather_index"]
    assert any(ast.unparse(c.func) == "calc_sorted_gather_index_kernel[1,]" for c in calls(calc_helper)), \
        "calc_sorted_gather_index must launch calc_sorted_gather_index_kernel[(1,)]"
    sort_helper, = [f for f in ast.parse(fixed).body if getattr(f, "name", "") == "sort_topk_ids_align_block_size"]
    sort_calls = [ast.unparse(c.func) for c in calls(sort_helper)]
    assert sort_calls.index("calc_sorted_gather_index") < sort_calls.index("threadblock_swizzle_ag_moe_kernel[1,]"), \
        "calc_sorted_gather_index must precede threadblock_swizzle_ag_moe_kernel"
    dispatcher, = [f for f in ast.parse(fixed).body if getattr(f, "name", "") == "rowise_ag_scatter_group_gemm_dispatcher"]
    used = [ast.unparse(c.func) for c in calls(dispatcher)]
    assert used.index("gather_input") < used.index("sort_topk_ids_align_block_size") < used.index(KERNEL+"[grid]")
    assert not any("producer_all_gather" in name or "wait_stream" in name or "copy_and_reset" in name for name in used)
    launch, = [c for c in calls(dispatcher) if ast.unparse(c.func) == KERNEL+"[grid]"]
    assert ast.unparse(launch.args[0]) == "local_ag_buffer"
    gather, = [n for n in dispatcher.body if isinstance(n, ast.Assign) and any(
        ast.unparse(t) == "local_ag_buffer" for t in n.targets)]
    assert ast.unparse(gather.value) == "gather_input(a, ctx)"
    # #190 Q2 (b1): the dispatcher rejects a BLOCK_K that does not divide the launched K before the launch.
    guard_k, = [n for n in dispatcher.body if isinstance(n, ast.If) and ast.unparse(n.test) == "ctx.K % ctx.BLOCK_K != 0"]
    assert not guard_k.orelse and len(guard_k.body) == 1 and isinstance(guard_k.body[0], ast.Raise), "BLOCK_K check must raise"
    assert guard_k.lineno < launch.lineno, "BLOCK_K check must precede the launch"
    assert ast.unparse(launch.args[12]) == "ctx.K" and ast.unparse(launch.args[22]) == "ctx.BLOCK_K", "launched K or BLOCK_K changed"
    helper, = [f for f in ast.parse(fixed).body if getattr(f, "name", "") == "gather_input"]
    operations = [stmt for stmt in helper.body if not (isinstance(stmt, ast.Expr)
                  and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))]
    assert len(operations) == 4, "expected guard, allocation, collective and return"
    guard, _, collective, result = operations
    assert isinstance(guard, ast.If) and ast.unparse(guard.test) == (
        "torch.distributed.get_rank() != ctx.rank or torch.distributed.get_world_size() != ctx.num_ranks"
    ), "collective rank/size guard changed"
    assert not guard.orelse and len(guard.body) == 1 and isinstance(guard.body[0], ast.Raise), "invalid rank/size must raise"
    assert ast.unparse(collective) == (
        "torch.distributed.all_gather_into_tensor(gathered, a.contiguous(), async_op=False)"
    ) and ast.unparse(result) == "return gathered", "synchronous gather or returned buffer changed"
    return jit_roots(source)


def check_swizzle(swizzle_source, fixed):
    """Check #1446 Part 2 vendored swizzle source, quoted phases, and host launch."""
    jits = jit_roots(swizzle_source)
    assert jits.keys() == SWIZZLE_SITE_LINES.keys(), "swizzle JIT roots changed"
    for name, fn in jits.items():
        assert tuple(c.lineno for c in calls(fn) if ast.unparse(c.func) in SYNC) == SWIZZLE_SITE_LINES[name], \
            f"swizzle sync sites changed in {name}"
    sys.path.insert(0, str(ROOT))
    from scripts.bench.jit_correspondence import call_signature, check_statement_function
    swiz_lean = (HERE / "SwizzleSources.lean").read_text()
    # Check local_segment_to_local_stage via shared statement-function checker.
    start = swiz_lean.index("def localStageFn :")
    decl = swiz_lean[start:swiz_lean.index("\n}", start) + 2]
    comparison = check_statement_function(swizzle_source, decl, "local_segment_to_local_stage", "localStageFn")
    assert comparison["status"] == "PASS" and comparison["statements"] == 1, f"localStageFn mismatch: {comparison}"
    # Check call signatures.
    assert call_signature(swiz_lean, "swizzleSig") == {
        "pointers": [
            ["ntokens_by_rank_by_expert_ptr", "i32"], ["expert_id_ptr", "i32"],
            ["tiled_m_ptr", "i32"], ["segment_start_ptr", "i32"],
            ["segment_end_ptr", "i32"], ["ntiles_ptr", "i32"],
            ["ntokens_by_expert_by_rank_acc_ptr", "i32"], ["ntiles_by_expert_acc_ptr", "i32"],
            ["ntiles_by_expert_by_stage_ptr", "i32"], ["ntiles_by_expert_by_stage_acc_ptr", "i32"],
        ],
        "scalars": [["rank", "i32"]],
        "constexpr": ["N_EXPERTS", "TP_SIZE", "LOCAL_TP_SIZE", "NTILES_NEXT_POW_OF_2", "BLOCK_SIZE_M", "DEBUG"],
    }, "threadblock_swizzle_ag_moe_kernel call signature changed"
    assert call_signature(swiz_lean, "tileIdxSig") == {
        "pointers": [],
        "scalars": [["ntiles", "i32"]],
        "constexpr": ["NTILES_NEXT_POW_OF_2"],
    }, "tileIdxSig changed"
    assert call_signature(swiz_lean, "stageHistAtomicSig") == {
        "pointers": [
            ["ntiles_by_expert_by_stage_ptr", "i32"],
            ["expert_id_in_ptr", "i32"],
            ["stage_in_ptr", "i32"],
        ],
        "scalars": [["ntiles", "i32"]],
        "constexpr": ["TP_SIZE", "NTILES_NEXT_POW_OF_2"],
    }, "stageHistAtomicSig changed"
    assert call_signature(swiz_lean, "swizzleScatterSig") == {
        "pointers": [
            ["ntiles_by_expert_by_stage_acc_ptr", "i32"],
            ["expert_id_ptr", "i32"], ["tiled_m_ptr", "i32"],
            ["segment_start_ptr", "i32"], ["segment_end_ptr", "i32"],
            ["expert_id_in_ptr", "i32"], ["stage_in_ptr", "i32"],
            ["off_by_expert_in_ptr", "i32"], ["off_in_expert_in_stage_in_ptr", "i32"],
            ["segment_start_in_ptr", "i32"], ["segment_end_in_ptr", "i32"],
        ],
        "scalars": [["ntiles", "i32"]],
        "constexpr": ["TP_SIZE", "NTILES_NEXT_POW_OF_2"],
    }, "swizzleScatterSig changed"
    swiz_body = jits["threadblock_swizzle_ag_moe_kernel"].body
    # Phase 1 setup + load (upstream L138-149, body[2:13]).
    assert quote(swiz_lean, "setupLoadTwoByTwo") == [ast.dump(x) for x in swiz_body[2:13]], \
        "swizzle setupLoadTwoByTwo changed"
    # Tile index + mask + CTA barrier (upstream L163-166, body[21:24]).
    assert quote(swiz_lean, "tilePrefixTwoByTwo") == [ast.dump(x) for x in swiz_body[2:21]], \
        "swizzle tilePrefixTwoByTwo changed"
    assert quote(swiz_lean, "stagePrefixTwoByTwo") == [ast.dump(x) for x in swiz_body[2:10] + swiz_body[30:35]], \
        "swizzle stagePrefixTwoByTwo changed"
    assert quote(swiz_lean, "tileIndexPhase") == [ast.dump(x) for x in swiz_body[21:24]], \
        "swizzle tileIndexPhase changed"
    # Stage-histogram zero + CTA barrier (upstream L138-145 + L181-182, body[2:10] + body[26:28]).
    assert quote(swiz_lean, "stageHistZeroTwoByTwo") == [ast.dump(x) for x in swiz_body[2:10] + swiz_body[26:28]], \
        "swizzle stageHistZeroTwoByTwo changed"
    # Stage-histogram relaxed atomic_add phase (upstream L163-164 + L182-185, body[21:23] + body[27:30]),
    # with phase-input loads for (expert_id, stage) and keyword order normalized (mask before sem/scope).
    atomic_quoted = quote(swiz_lean, "stageHistAtomicPhase")
    assert len(atomic_quoted) == 7, f"unexpected stageHistAtomicPhase length {len(atomic_quoted)}"
    assert atomic_quoted[:2] == [ast.dump(x) for x in swiz_body[21:23]], "stageHistAtomicPhase prelude changed"
    atomic_stmt = ast.parse(ast.unparse(swiz_body[28])).body[0]
    assert isinstance(atomic_stmt, ast.Assign) and isinstance(atomic_stmt.value, ast.Call)
    kw_by_name = {kw.arg: kw for kw in atomic_stmt.value.keywords}
    assert set(kw_by_name.keys()) == {"mask", "sem", "scope"}, "unexpected atomic_add keywords"
    atomic_stmt.value.keywords = [kw_by_name["mask"], kw_by_name["sem"], kw_by_name["scope"]]
    assert atomic_quoted[4:] == [ast.dump(swiz_body[27]), ast.dump(atomic_stmt), ast.dump(swiz_body[29])], \
        "stageHistAtomicPhase body changed"
    # Swizzle scatter phase (upstream L163-164 + L199-211, body[21:23] + body[35:42]),
    # with 6 phase-input loads for intermediate tile-indexed registers.
    scatter_quoted = quote(swiz_lean, "swizzleScatterPhase")
    assert len(scatter_quoted) == 15, f"unexpected swizzleScatterPhase length {len(scatter_quoted)}"
    assert scatter_quoted[:2] == [ast.dump(x) for x in swiz_body[21:23]], "swizzleScatterPhase prelude changed"
    assert scatter_quoted[8:] == [ast.dump(x) for x in swiz_body[35:42]], "swizzleScatterPhase body changed"
    # Verify host launch in sort_topk_ids_align_block_size supplies ntiles_next_pow_of_2, DEBUG=False, and num_warps.
    sort_helper, = [f for f in ast.parse(fixed).body if getattr(f, "name", "") == "sort_topk_ids_align_block_size"]
    sort_assigns = {
        ast.unparse(stmt.targets[0]): ast.unparse(stmt.value)
        for stmt in sort_helper.body
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
    }
    assert sort_assigns.get("ntiles_pad_approx") == "triton.cdiv(ntokens * topk, block_size) + num_experts", \
        f"ntiles_pad_approx formula changed: {sort_assigns.get('ntiles_pad_approx')}"
    assert sort_assigns.get("ntiles_next_pow_of_2") == "triton.next_power_of_2(ntiles_pad_approx)", \
        f"ntiles_next_pow_of_2 formula changed: {sort_assigns.get('ntiles_next_pow_of_2')}"
    swiz_launch, = [c for c in calls(sort_helper) if ast.unparse(c.func) == "threadblock_swizzle_ag_moe_kernel[1,]"]
    assert [ast.unparse(a) for a in swiz_launch.args] == [
        "ntokens_by_rank_by_expert", "expert_idx", "tile_index", "segment_start", "segment_end",
        "ntiles_pad_gpu", "ntokens_by_expert_by_rank_acc", "ntiles_by_expert_acc",
        "ntiles_by_expert_by_stage", "ntiles_by_expert_by_stage_acc",
        "rank", "num_experts", "num_ranks", "num_local_ranks", "ntiles_next_pow_of_2",
    ], "threadblock_swizzle_ag_moe_kernel positional launch args changed"
    launch_kws = {kw.arg: ast.unparse(kw.value) for kw in swiz_launch.keywords}
    assert launch_kws == {
        "BLOCK_SIZE_M": "block_size",
        "DEBUG": "False",
        "num_warps": "swizzle_num_warps",
    }, f"threadblock_swizzle_ag_moe_kernel keyword launch args changed: {launch_kws}"
    return jits


def check_writers(checkout):
    path = "python/triton_dist/kernels/nvidia/allgather.py"
    upstream = subprocess.check_output(["git", "-C", checkout, "show", f"{PIN}:{path}"], text=True)
    functions = {f.name:f for f in ast.parse(upstream).body if isinstance(f, ast.FunctionDef)}
    dispatchers = ["cp_engine_producer_all_gather_intra_node","cp_engine_producer_all_gather_inter_node"]
    cases = [ast.unparse(n.comparators[0]) for name in dispatchers for n in ast.walk(functions[name])
             if isinstance(n, ast.Compare) and ast.unparse(n.left) == "all_gather_method"]
    assert sorted(cases) == sorted("AllGatherMethod."+m for m in (
        "All2All_IntraNode","Ring1D_IntraNode","Ring2D_IntraNode","All2All_InterNode","Ring2D_InterNode"))
    sites = [(124,"barrier_buffers[rank][src_rank]"),(156,"barrier_buffers[to_rank][send_segment]"),
             (199,"barrier_buffers[to_rank][send_segment]"),(291,"barrier_buffers[to_rank][segment]"),
             (431,"signal_buffer[local_dst_rank][rank]"),(449,"signal_buffer[local_dst_rank][recv_rank]")]
    paths = ["cp_engine_producer_all_gather_"+n for n in ("full_mesh_pull","ring_push_1d","ring_push_numa_2d",
             "ring_push_2d_inter_node","full_mesh_pull_inter_node")]
    active = [c for name in paths for c in calls(functions[name])]
    assert [(c.lineno,ast.unparse(c.args[0])) for c in active if ast.unparse(c.func)=="_set_signal_cuda"] == sites
    assert [c.lineno for c in active if ast.unparse(c.func)=="_wait_eq_cuda"] == [152,195,287,436]
    assert [c.lineno for c in active if ast.unparse(c.func)=="pynvshmem.putmem_signal_on_stream"] == [269]
    device, = [c for c in calls(functions["nvshmem_device_producer_p2p_put_block_kernel"])
               if ast.unparse(c.func)=="libshmem_device.putmem_signal_block"]
    assert device.lineno == 376


def collective_worker():
    # Import the unchanged AST of the committed fixed callable without importing CUDA-only Triton extensions.
    import torch
    import torch.distributed as dist
    helper, = [n for n in ast.parse(src("allgather_group_gemm_fixed.py")).body if getattr(n,"name","")=="gather_input"]
    namespace = {"torch":torch}
    exec(compile(ast.Module([helper], type_ignores=[]), FILE, "exec"), namespace)
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        ctx = SimpleNamespace(rank=rank,num_ranks=2)
        shard = (torch.arange(6).reshape(3,2) + rank*16).T
        assert not shard.is_contiguous()
        both = namespace["gather_input"](shard,ctx)
        expected = torch.cat([torch.arange(6).reshape(3,2).T,(torch.arange(6)+16).reshape(3,2).T])
        torch.testing.assert_close(both, expected)
        for bad in (SimpleNamespace(rank=1-rank, num_ranks=2), SimpleNamespace(rank=rank, num_ranks=3)):
            try:
                namespace["gather_input"](shard, bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"mismatched process-group context accepted: {bad}")
        print(f"PE {rank}: two rank-ordered non-contiguous shards collected; wrong rank and size rejected")
    finally:
        dist.destroy_process_group()

def probe_whole(kernel, source):
    """Compile the actual computational body, including helper calls and early returns."""
    original = source.splitlines()
    for node in ast.walk(kernel):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            original[node.lineno-1:node.end_lineno] = [""] * (node.end_lineno-node.lineno+1)
    body = textwrap.dedent("\n".join(original[kernel.body[0].lineno-1:kernel.end_lineno]))
    consts = [a.arg for a in kernel.args.args if a.annotation]
    pointers = [a.arg for a in kernel.args.args if a.arg.endswith("_ptr")]
    scalars = [a.arg for a in kernel.args.args if a.arg not in consts + pointers]
    floating = {"a_ptr", "b_ptr", "c_ptr", "out_data_ptr", "local_data_ptr"}
    def dtype(p):
        return "fp16" if p in floating else "i64" if p in {"barrier_ptr", "block_barrier_ptr"} else "i32"
    def pairs(names, get_type):
        return "[" + ", ".join(f'("{n}", .{get_type(n)})' for n in names) + "]"
    nat = [c for c in consts if c != "use_cooperative"]
    groups = [(pointers, "RegionName"), (nat, "Nat")] + [([c], "Bool") for c in consts if c == "use_cooperative"]
    bindings = " ".join(f"({' '.join(names)} : {kind})" for names, kind in groups if names)
    header = """import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Triton.DSL.PythonTensorTuples
import VeriTile.Triton.DSL.CallSignature
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist
def sig : CallSignature where
"""
    header += f"  pointers := {pairs(pointers, dtype)}\n  scalars := {pairs(scalars, lambda _: 'integer')}\n"
    header += "  constexpr := [" + ", ".join(f'"{c}"' for c in consts) + "]\n"
    target = "Body" if any(ast.unparse(c.func) in SYNC for c in ast.walk(kernel) if isinstance(c, ast.Call)) else "ComputeKernel"
    header += f"def kernel {bindings} : {target} := with_local_jit_helpers in with_triton_signature sig in triton {{\n"
    with tempfile.TemporaryDirectory() as tmp:
        trial = Path(tmp) / "Complete.lean"
        trial.write_text(header + textwrap.indent(body, "  ") + "\n}\n")
        run = subprocess.run(["lake", "env", "lean", str(trial)], text=True, capture_output=True)
    if run.returncode == 0:
        return "accepted"
    out = run.stdout + run.stderr
    if "error:" not in out:
        raise RuntimeError(out)
    return out.split("error: ", 1)[1].splitlines()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--collective-worker", action="store_true")
    args = parser.parse_args()
    if args.collective_worker:
        collective_worker()
        return
    source, fixed, swizzle_source = src(FILE), src("allgather_group_gemm_fixed.py"), src(SWIZZLE_FILE)
    assert hashlib.sha256(source.encode()).hexdigest() == "b8e743943486dd1b73f5eeec599d1242510ec29ea95e9ace13233cf9af963b3a"
    assert hashlib.sha256(swizzle_source.encode()).hexdigest() == SWIZZLE_SHA256
    kernels = check(source, fixed)
    check_swizzle(swizzle_source, fixed)
    if args.checkout:
        check_writers(args.checkout)
    if args.whole:
        for name, fn in kernels.items():
            if name != "swizzle_2d":
                print(name, probe_whole(fn, source), flush=True)
        print("fixed consumer", probe_whole(jit_roots(fixed)[KERNEL], fixed), flush=True)
    print("8 original JITs, 5 vendored swizzle JITs, complete two-rank bootstrap, complete swizzle, original GEMM wait, complete fixed consumer, routing phases and swizzle phases checked.")


if __name__ == "__main__":
    main()
