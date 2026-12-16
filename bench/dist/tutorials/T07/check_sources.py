"""Verify T07 source bindings and the ready-word paths. Never imports the tutorials."""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import textwrap

from check_host_domain import check_host_domain

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "07-overlapping-allgather-gemm.py"
FIXED = HERE / "07-overlapping-allgather-gemm-fixed.py"
CONSUMER = "kernel_consumer_gemm_persistent"
PRODUCER = "nvshmem_device_producer_p2p_put_block_kernel"


def jits(tree):
    def jit(dec):
        return ast.unparse(dec.func if isinstance(dec, ast.Call) else dec) in {"triton.jit", "triton_dist.jit"}
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(map(jit, n.decorator_list))}


def calls(node, name):
    return sorted([n for n in ast.walk(node) if isinstance(n, ast.Call) and
                   ast.unparse(n.func) == name], key=lambda n: n.lineno)


def exact(node, name, expressions):
    assert [ast.dump(n) for n in calls(node, name)] == [
        ast.dump(ast.parse(s, mode="eval").body) for s in expressions], f"{name}: changed arguments or site count"


def quoted(name):
    lean = (HERE / "Kernels.lean").read_text().split(f"def {name} ", 1)[1]
    code = lean.split("in triton {", 1)[1].split("\n}", 1)[0]
    return [ast.dump(n) for n in ast.parse(textwrap.dedent(code)).body]


def check():
    assert hashlib.sha256(ORIGINAL.read_bytes().split(b"\n", 3)[3]).hexdigest() == (
        "34692d7a2fe28370aee901a63139545bb618168062d07a2a86c58d3abc5ede44"), "original pin"
    old, new = [ast.parse(p.read_text()) for p in (ORIGINAL, FIXED)]
    # The recording host client executes the repaired launcher. Bind its K18 grid
    # and argument checks to the original launcher as well.
    def launcher(tree):
        return next(fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "inter_node_allgather")
    assert ast.dump(launcher(old)) == ast.dump(launcher(new)), "K18 host launcher differs"
    check_host_domain(new)
    orig, fixed = jits(old), jits(new)
    assert set(orig) == {CONSUMER, PRODUCER}
    assert set(fixed) == {CONSUMER, PRODUCER, "publish_ready", "await_forward", "put_segment_signal"}
    assert quoted("await_forward") == [ast.dump(x) for x in fixed["await_forward"].body]
    assert quoted("put_segment_signal") == [ast.dump(x) for x in fixed["put_segment_signal"].body]
    for fn in (orig[PRODUCER], fixed[PRODUCER]):
        assert quoted(PRODUCER) == [ast.dump(x) for x in fn.body], "K18 quotation differs"
    token, = [x for x in ast.walk(orig[CONSUMER]) if isinstance(x, ast.Assign)
              and ast.unparse(x.targets[0]) == "token"]
    assert quoted("originalReady") == [ast.dump(token)], "K17 wait quotation differs"
    exact(old, "set_signal", [
        "set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), signal_target, intranode_ag_stream, True)",
        "set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), signal_target, intranode_ag_stream, True)",
        "set_signal(ctx.symm_barrier[rank].data_ptr(), 1, torch.cuda.current_stream(), True)"])
    exact(old, "wait_eq", ["wait_eq(signal_buffer[local_rank][recv_rank].data_ptr(), signal_target, intranode_ag_stream, True)"])
    exact(orig[CONSUMER], "dl.consume_token", ["dl.consume_token(a_desc, token)"])
    for name in ("set_signal", "wait_eq", "dl.wait", "dl.consume_token", "cudart.cudaMemcpyAsync"):
        exact(new, name, [])
    exact(new, "publish_ready[1,]", [
        "publish_ready[(1,)](ctx.symm_barrier[rank:], 1, rank)"])
    exact(fixed["publish_ready"], "libshmem_device.signal_op", [
        "libshmem_device.signal_op(word.to(tl.pointer_type(tl.uint64)), value, libshmem_device.NVSHMEM_SIGNAL_SET, peer)"])
    exact(fixed["await_forward"], "libshmem_device.signal_wait_until", [
        "libshmem_device.signal_wait_until(word, libshmem_device.NVSHMEM_CMP_EQ, value)"])
    exact(new, "await_forward[1,]", ["await_forward[(1,)](signal_buffer[local_rank][recv_rank:], signal_target)"])
    exact(fixed["put_segment_signal"], "libshmem_device.putmem_signal_block", [
        "libshmem_device.putmem_signal_block(ag_buffer_ptr + src_rank * elem_per_rank, ag_buffer_ptr + src_rank * elem_per_rank, elem_per_rank * size_per_elem, signal_buffer_ptr + src_rank, signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer)"])
    exact(new, "put_segment_signal[1,]", [
        "put_segment_signal[(1,)](ag_buffer[local_rank], signal_buffer[local_rank], rank, M_per_rank * N, local_tensor.element_size(), signal_target, peer)",
        "put_segment_signal[(1,)](ag_buffer[local_rank], signal_buffer[local_rank], recv_rank, M_per_rank * N, local_tensor.element_size(), signal_target, peer)"])
    exact(fixed[CONSUMER], "libshmem_device.signal_wait_until", [
        "libshmem_device.signal_wait_until(ready_ptr + source_pe, libshmem_device.NVSHMEM_CMP_EQ, ready_value)"])
    host = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "cp_engine_producer_all_gather_put")
    assignments = [ast.unparse(n) for n in ast.walk(host) if isinstance(n, ast.Assign)]
    assert assignments.count("peer = node_rank * local_world_size + local_dst_rank") == 2, "remote PE"
    direct, forward = host.body[-2:]
    assert all(isinstance(n, ast.For) for n in (direct, forward))
    for block in (direct, forward.body[-1]):
        names = [ast.unparse(n.value.func) for n in block.body
                 if isinstance(n, (ast.Expr, ast.Assign)) and isinstance(n.value, ast.Call)]
        assert names == ["put_segment_signal[1,]"], "single bundled putmem_signal_block transfer"
    assert calls(forward, "await_forward[1,]")[0].lineno < forward.body[-1].lineno, "incoming wait before relay"
    rounds = [n for n in ast.walk(fixed[CONSUMER]) if isinstance(n, ast.For)
              and ast.unparse(n.target) == "source_pe"]
    assert len(rounds) == 1 and ast.unparse(rounds[0].iter) == "range(rank_beg, rank_end + 1)", "covered tile flags"
    loop = rounds[0]
    # A first-iteration projection takes its loop index as an integer register.
    preceding, = [body[index - 1] for parent in ast.walk(fixed[CONSUMER])
                  for body in [getattr(parent, "body", None)] if isinstance(body, list)
                  for index, stmt in enumerate(body) if index and stmt is loop]
    assert ast.unparse(preceding) == "tile_ready = True", "first iteration must start ready"
    assert quoted("repairedReady") == [ast.dump(stmt) for stmt in [preceding, *loop.body]], (
        "K17 ready initialization, wait and continuation must match the repaired source")
    assert ast.unparse(rounds[0].body[-1]) == "tile_ready = tile_ready & (observed == ready_value)", "wait result"
    guards = [n for n in ast.walk(fixed[CONSUMER]) if isinstance(n, ast.If) and ast.unparse(n.test) == "tile_ready"]
    assert len(guards) == 1 and calls(guards[0].body[0], "a_desc.load") == calls(fixed[CONSUMER], "a_desc.load")
    for variant in (orig, fixed):
        exact(variant[CONSUMER], "b_desc.load", ["b_desc.load([offs_bn, offs_k])"])
        exact(variant[CONSUMER], "tl.dot", ["tl.dot(a, b.T, accumulator)"])
    exact(new, "create_ag_gemm_context", ["create_ag_gemm_context(max_M=M, N=N, K=K, dtype=dtype, rank=rank, num_ranks=WORLD_SIZE, num_local_ranks=LOCAL_WORLD_SIZE)"])
    exact(new, "internode_ag_stream.wait_stream", ["internode_ag_stream.wait_stream(current_stream)"])
    # The host prologue that InitData folds in (owner decision T07-S7, 2026-12-10): pin the four call sites
    # not pinned above (fixed 437, 541, 542, 544) and their order around the pinned 438 and 545.
    exact(new, "ag_stream.wait_stream", ["ag_stream.wait_stream(current_stream)"])
    exact(new, "ctx.symm_barrier.fill_", ["ctx.symm_barrier.fill_(0)"])
    exact(new, "nvshmem_barrier_all_on_stream", ["nvshmem_barrier_all_on_stream(torch.cuda.current_stream())"])
    exact(new, "ctx.symm_workspace[rank * M_per_rank:(rank + 1) * M_per_rank, :].copy_", ["ctx.symm_workspace[rank * M_per_rank:(rank + 1) * M_per_rank, :].copy_(A)"])
    joins = [calls(new, n)[0].lineno for n in ("ag_stream.wait_stream", "internode_ag_stream.wait_stream")]
    assert max(joins) < calls(new, "inter_node_allgather")[0].lineno, "stream joins before the K18 launcher"
    prologue = [calls(new, n)[0].lineno for n in (
        "ctx.symm_barrier.fill_", "nvshmem_barrier_all_on_stream", "ctx.symm_workspace[rank * M_per_rank:(rank + 1) * M_per_rank, :].copy_", "publish_ready[1,]")]
    assert prologue == sorted(prologue), "zero fill, barrier, local copy, publish_ready order"
    assert "local_dst_rank = (local_rank + local_world_size - i) % local_world_size" in assignments
    assert "local_dst_rank = (local_rank + local_world_size - j) % local_world_size" in assignments
    assert "recv_rank = local_rank + (node_rank + n_nodes - i) % n_nodes * local_world_size" in assignments
    for nodes, local in ((2, 1), (2, 2), (3, 4)):
        world = nodes * local
        writers = []
        for rank in range(world):
            node, lane = divmod(rank, local)
            writers.append((rank, rank))  # local bootstrap: (destination, source slot)
            for step in range(1, nodes):
                writers.append((((node + step) % nodes) * local + lane, rank))  # K18
            for j in range(1, local):
                destination = node * local + (lane - j) % local
                writers.append((destination, rank))  # direct copy
                for i in range(1, nodes):
                    incoming = lane + ((node - i) % nodes) * local
                    writers.append((destination, incoming))  # forwarded slice
        assert sorted(writers) == [(dst, src) for dst in range(world) for src in range(world)]
    print("T07: pin, 2 original / 5 repaired JITs, 2 complete K18 bodies, put_segment_signal, await_forward and both K17 wait slices; "
          "4 writer paths (E-NV8 putmem_signal_block for intra-node/relay), 2 wait sites, guarded descriptor load and pinned host bindings")


def local_size_binding(kernel, launch, original):
    """Distinguish the original kernel default from the repair's host argument."""
    names = [arg.arg for arg in kernel.args.args]
    local_position = names.index("local_world_size")
    assert len(launch.args) <= local_position, "unexpected positional local_world_size"
    local_keywords = [ast.unparse(kw.value) for kw in launch.keywords if kw.arg == "local_world_size"]
    if original:
        defaults = dict(zip(names[-len(kernel.args.defaults):], kernel.args.defaults))
        assert ast.literal_eval(defaults["local_world_size"]) == 8 and not local_keywords, "original host default"
    else:
        assert local_keywords == ["local_world_size"], "repaired host must pass its local_world_size"


def correspondence():
    """Check the complete typed K17 and K18 quotations and the repaired receive helper."""
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import check as check_jit
    lean = (HERE / "Kernels.lean").read_text()
    producer = {"pointers": [["ag_buffer_ptr", "fp16"], ["signal_buffer_ptr", "i64"]],
                "scalars": [[s, "integer"] for s in
                            ("elem_per_rank", "size_per_elem", "signal_target", "rank",
                             "local_world_size", "world_size")], "constexpr": []}
    receiver = {"pointers": [["word", "i64"]], "scalars": [["value", "integer"]], "constexpr": []}
    put_segment = {"pointers": [["ag_buffer_ptr", "fp16"], ["signal_buffer_ptr", "i64"]],
                   "scalars": [[s, "integer"] for s in
                               ("src_rank", "elem_per_rank", "size_per_elem", "signal_target", "peer")],
                   "constexpr": []}
    for path, name, signature, expected in (
        (ORIGINAL, PRODUCER, "producerSignature", producer),
        (FIXED, PRODUCER, "producerSignature", producer),
        (FIXED, "await_forward", "awaitSignature", receiver),
        (FIXED, "put_segment_signal", "putSegmentSignature", put_segment),
    ):
        result = check_jit(path.read_text(), lean, name, name, signature, expected)
        print(f"{path.name}: {name}: {result['status']}, {result['statements']} statements")

    consumer = {
        "pointers": [["a_ptr", "fp16"], ["b_ptr", "fp16"], ["c_ptr", "fp16"],
                     ["ready_ptr", "i64"], ["comm_buf_ptr", "i32"]],
        "scalars": [[name, "integer"] for name in ("M", "N", "K")],
        "constexpr": ["rank", "num_ranks", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K",
                      "GROUP_SIZE_M", "NUM_SMS", "ready_value", "local_world_size", "EPILOGUE_SUBTILE"],
    }
    quotations = (HERE / "K17.lean").read_text()
    for path, definition in ((ORIGINAL, "originalConsumer"), (FIXED, "repairedConsumer")):
        source = path.read_text()
        result = check_jit(source, quotations, CONSUMER, definition, "consumerSignature", consumer)
        tree = ast.parse(source)
        flag = [arg.arg for arg in jits(tree)[CONSUMER].args.args].index("EPILOGUE_SUBTILE")
        host_calls = [call for call in ast.walk(tree) if isinstance(call, ast.Call)
                      and isinstance(call.func, ast.Subscript) and ast.unparse(call.func.value) == CONSUMER]
        assert len(host_calls) == 1 and ast.literal_eval(host_calls[0].args[flag]) is False
        local_size_binding(jits(tree)[CONSUMER], host_calls[0], path == ORIGINAL)
        print(f"{path.name}: {definition}: {result['status']}, {result['statements']} statements; host sub-tile=False")


def probe():
    """Elaborate both importable bodies at the actual host epilogue and checked budget."""
    subprocess.run(["lake", "env", "lean", str(HERE / "K17.lean")], check=True)
    print("T07: originalConsumer and repairedConsumer both elaborate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", action="store_true", help="also probe both full K17 bodies with Lake")
    parser.add_argument("--correspondence", action="store_true", help="check the three complete typed entries using the shared checker")
    args = parser.parse_args()
    check()
    if args.correspondence:
        correspondence()
    if args.frontend:
        probe()
