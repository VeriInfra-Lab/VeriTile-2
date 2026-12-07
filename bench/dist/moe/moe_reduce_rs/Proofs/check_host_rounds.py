"""Two actual D4 host invocations with a recording two-stream CPU backend.

The device callbacks replay only the producer's final ready store and the
consumer's per-chunk ready wait. The scope is same-rank stream ordering on
each PE. Device arithmetic, all-CTA participation and inter-rank barriers
are outside this replay.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
HOST = "run_moe_reduce_rs"
PRODUCE = "moe_gather_rs_grouped_gemm"
REDUCE = "reduce_topk_reduce_scatter_"
MESH = REDUCE + "a2a_intra_node"
RING = REDUCE + "ring_intra_node"


class Stream:
    """A FIFO stream join captures the source prefix at submission."""

    def __init__(self):
        self.queue = []
        self.done = 0

    def wait_stream(self, source):
        cut = len(source.queue)
        self.queue.append(lambda: source.advance(cut))

    def advance(self, limit=None):
        while self.done < (len(self.queue) if limit is None else limit):
            if self.queue[self.done]() is False:
                return False
            self.done += 1
        return True


class Tensor:
    dtype = "bf16"
    is_cuda = True
    itemsize = 2

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(shape)

    def stride(self, dim):
        return prod(self.shape[dim + 1:])

    def view(self, *shape):
        return Tensor(shape)


class Flag:
    def __init__(self, runtime, size, dtype):
        self.runtime, self.dtype = runtime, dtype
        self.cells = [0] * size
        self.writers = [0] * size

    def __add__(self, offset):
        assert 0 <= offset < len(self.cells)
        return self, offset

    def zero_(self):
        def reset():
            self.cells[:] = [0] * len(self.cells)
            self.writers[:] = [0] * len(self.writers)
        self.runtime.active.queue.append(reset)


class Kernel:
    def __init__(self, runtime, definition):
        self.rt = runtime
        self.definition = definition

    def __getitem__(self, grid):
        def launch(*args, **kw):
            node = self.definition
            bindings = dict(zip((a.arg for a in node.args.args), args))
            bindings.update(kw)
            producing = node.name.startswith(PRODUCE)
            expr, = [n for n in ast.walk(node) if isinstance(n, ast.Call) and
                     ast.unparse(n.func) == ("st" if producing else "dl.wait")]
            epoch = self.rt.epoch
            self.rt.launches.append(node.name)
            if producing:
                assert self.rt.active is self.rt.current
                count = bindings["N"] // (kw["BLOCK_SIZE_N"] * kw["GROUP_SIZE_N"])
            else:
                assert self.rt.active is self.rt.reduce
                count = kw["N_CHUNKS"]
            assert count == 2
            for chunk in range(count):
                env = dict(bindings, n_chunk=chunk, group_id=chunk)
                if not producing and node.name.startswith(RING):
                    assignment, = [n for n in ast.walk(node) if isinstance(n, ast.Assign) and
                                   ast.unparse(n.targets[0]) == "gemm_done_signal_this_chunk_ptr"]
                    env["gemm_done_signal_this_chunk_ptr"] = evaluate(assignment.value, env)

                # These callbacks use the actual host arguments bound to the kernel formals.
                def store(address, value, *, semantic, scope):
                    flag, index = address
                    assert semantic == "release" and scope == ("sys" if "persistent" in node.name else "gpu")
                    flag.cells[index], flag.writers[index] = value, epoch

                def wait(address, count, *, scope, semantic, waitValue):
                    flag, index = address
                    assert count == 1 and scope == "gpu" and semantic == "acquire"
                    self.rt.reads.append((epoch, index, flag.cells[index], flag.writers[index]))
                    return flag.cells[index] == waitValue

                env.update(st=store, dl=SimpleNamespace(wait=wait))
                if not producing:
                    self.rt.active.queue.append(lambda e=env: evaluate(expr, e))
                    continue

                elected, = [n for n in ast.walk(node) if isinstance(n, ast.If) and n.body
                            and isinstance(n.body[0], ast.Assign) and isinstance(n.body[0].value, ast.Call)
                            and ast.unparse(n.body[0].value.func) == "atomic_add"]
                suite = compile(ast.Module(elected.body, []), "<D4 elected producer>", "exec")
                counter = bindings["counter_ptr"]

                def add(address, value, *, semantic, scope):
                    tensor, index = address
                    assert tensor is counter and tensor.dtype == "i32" and scope == "gpu"
                    assert semantic == self.rt.counter_order and value == 1
                    old = tensor.cells[index]
                    tensor.cells[index] += value
                    self.rt.counter_reads.append((epoch, index, old))
                    return old

                def reset(address, value):
                    tensor, index = address
                    assert tensor is counter and value == 0 and tensor.cells[index] == 2
                    tensor.cells[index] = value

                # Supply two live tiles per chunk at the elected-branch boundary.
                env.update(atomic_add=add, tl=SimpleNamespace(store=reset), num_block_m=2, tiles_n_this_group=1)
                for _ in range(2):
                    self.rt.active.queue.append(lambda e=env: exec(suite, {"__builtins__": {}}, e))
        return launch


def evaluate(node, bindings):
    return eval(compile(ast.Expression(node), "<D4 source expression>", "eval"), {"__builtins__": {}}, bindings)


class Runtime:
    def __init__(self, mesh, fixed):
        self.counter_order = "acq_rel" if fixed else "release"
        self.counter_reads = []
        self.current, self.reduce = Stream(), Stream()
        self.active = self.current
        self.epoch = 0
        self.reads = []
        self.launches = []
        self.mesh = mesh

    @contextmanager
    def use(self, stream):
        previous, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = previous

    def load(self, path):
        nodes = {f.name: f for f in ast.parse(path.read_text()).body
                 if isinstance(f, (ast.FunctionDef, ast.ClassDef))}
        cuda = SimpleNamespace(current_stream=lambda: self.active, stream=self.use, current_device=lambda: 0,
                               get_device_properties=lambda _: SimpleNamespace(multi_processor_count=64),
                               Stream=lambda **_: self.reduce, synchronize=lambda: self.current.advance())
        env = dict(__name__=__name__, dataclass=dataclass, field=field, NVSHMEM_SIGNAL_DTYPE="i64",
                   nvshmem_create_tensor=lambda shape, dtype: Flag(self, shape[0], dtype) if len(shape) == 1 else Tensor(shape),
                   torch=SimpleNamespace(cuda=cuda, empty=lambda shape, **_: Tensor(shape),
                                         bfloat16="bf16", float16="fp16", int32="i32",
                                         zeros=lambda shape, dtype, **_: Flag(self, shape[0], dtype),
                                         sum=lambda *args, **kw: None),
                   triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n-1).bit_length()),
                   calc_gather_scatter_index_v2_triton=lambda *args: (None, None, None, None, None),
                   has_fullmesh_nvlink=lambda: self.mesh, launch_cooperative_grid_options=lambda: {},
                   nvshmem_barrier_all_on_stream=lambda s: s.queue.append(lambda: True))
        for key in (PRODUCE + "_kernel", PRODUCE + "_persistent_kernel", MESH + "_kernel", RING + "_kernel"):
            env[key] = Kernel(self, nodes[key])
        names = ("MoEReduceRSContext", "create_moe_rs_context", HOST, PRODUCE, REDUCE + "intra_node", MESH, RING)
        hosts = [nodes[k] for k in names]
        exec(compile(ast.Module(hosts, []), str(path), "exec"), env)
        return env["create_moe_rs_context"], env[HOST]


def run(path, fixed, persistent, mesh, rank):
    rt = Runtime(mesh, fixed)
    create, invoke = rt.load(path)
    ctx = create(rank, 2, 2, 128, 128, 2, 2, "bf16", n_chunks_max=2)
    flag = ctx.gemm_done_flag
    assert flag is not ctx.gemm_counter and flag.dtype == "i32" and flag.cells == [0, 0]
    options = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_N": 1}
    config = SimpleNamespace(kwargs=options, all_kwargs=lambda: options)
    inputs = [Tensor(shape) for shape in ((128, 32), (2, 32, 128), (64, 2), (64, 2))]

    rt.epoch = 1
    invoke(*inputs, ctx, persistent=persistent, config=config)
    assert rt.current.advance() and rt.reduce.advance()
    assert rt.reads == [(1, 0, 1, 1), (1, 1, 1, 1)]
    assert flag.cells == [1, 1]

    rt.epoch = 2
    invoke(*inputs, ctx, persistent=persistent, config=config)
    # Let the reduction stream advance as far as its captured prefix permits.
    # The current stream makes no independent progress before this observation.
    assert rt.reduce.advance() is (not fixed)
    early = rt.reads[2:]
    assert early == ([(2, 0, 0, 0)] if fixed else [(2, 0, 1, 1), (2, 1, 1, 1)]), early
    assert rt.current.advance() and rt.reduce.advance()
    final = rt.reads[2:]
    assert final == ([(2, 0, 0, 0), (2, 0, 1, 2), (2, 1, 1, 2)] if fixed else early), final
    assert flag.writers == [2, 2]
    assert rt.counter_reads == [(call, chunk, old)
                                for call in (1, 2) for chunk in (0, 1) for old in (0, 1)]
    assert ctx.gemm_counter.cells == [0, 0]
    producer = PRODUCE + ("_persistent_kernel" if persistent else "_kernel")
    consumer = (MESH if mesh else RING) + "_kernel"
    assert rt.launches == [producer, consumer] * 2


def main():
    for fixed, name in ((False, "moe_reduce_rs.py"), (True, "moe_reduce_rs_fixed.py")):
        for persistent in (False, True):
            for mesh in (False, True):
                for rank in (0, 1):
                    run(HERE / name, fixed, persistent, mesh, rank)
    print("D4: 16 two-invocation host replays across two PEs; both producer variants and both consumer topologies; "
          "original reads prior call's two ones; moved reset blocks until this call publishes; "
          "both calls read 0 then 1 on each counter and plain-reset both to 0.")


if __name__ == "__main__":
    main()
