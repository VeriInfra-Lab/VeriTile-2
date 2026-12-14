"""Replay the two T03 wrappers and kernel branches with recording CPU primitives."""
import ast
import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FIXED = (HERE / "03-inter-node-allgather-fixed.py").read_text()
REPAIR = (HERE / "03-inter-node-allgather-chunked.py").read_text()
CASES = (("all_gather_push_1d", 128), ("all_gather_push_2d", 1024))


def replay(source, name, world, nodes, rank, pid, lanes):
    """Run the real wrapper. Collect per-lane calls without simulating delivery."""
    trace = []
    lane = 0

    def record(op):
        return lambda *args: trace.append((lane, op, *args))

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def launch(*args, num_warps=4):
                nonlocal lane
                if grid != (world,) or 32 * num_warps != dict(CASES)[name]:
                    raise AssertionError("wrong launch geometry")
                for lane in lanes:
                    self.fn(*args)
            return launch

    shmem = SimpleNamespace(signal_wait_until=record("wait"), NVSHMEM_CMP_EQ="eq",
                            putmem_signal_block=record("put"), putmem_signal_nbi_block=record("nbi"),
                            NVSHMEM_SIGNAL_SET="set")
    tl = SimpleNamespace(constexpr=int, program_id=lambda _: pid, int8=int,
                         pointer_type=lambda t: t, cast=lambda p, _: p,
                         cdiv=lambda n, d: (n + d - 1) // d)
    env = dict(tl=tl, triton_dist=SimpleNamespace(jit=lambda **kw: Kernel),
               libshmem_device=shmem, tid=lambda _: lane, __syncthreads=record("join"),
               AllGatherContext=object, torch=SimpleNamespace(Tensor=object))
    funcs = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
             and n.name in {name, name + "_kernel"}]
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "T03", "exec"), env)

    class Buffer(int):
        nbytes = 4 * world

    ctx = SimpleNamespace(num_ranks=world, num_nodes=nodes, rank=rank,
                          signal_value=11, symm_signals=[10000, 20000])
    env[name](ctx, Buffer(0))
    return trace


class ChunkedPolling(unittest.TestCase):
    def test_source_delta(self):
        self.assertEqual(hashlib.sha256(FIXED.encode()).hexdigest(),
                         "6bc3b56abfc625930c57e1ecf66a3b645b3b96b1c84e38212df4b7c95aa42717")
        old, new = map(ast.parse, (FIXED, REPAIR))
        for name, threads in CASES:
            def function(tree, suffix):
                return next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == name + suffix)

            def waiting(tree):
                branch = function(tree, "_kernel").body[-1]
                return branch.body if threads == 128 else branch.body[0].orelse

            # Check the entire self loop, then restore the old poll for the
            # whole-module AST comparison. Leave the final join in that comparison.
            expected = ast.parse(f"""
for chunk in range(tl.cdiv(WORLD_SIZE, {threads})):
    poll_peer = chunk * {threads} + thread_idx
    if poll_peer < WORLD_SIZE and poll_peer != rank:
        libshmem_device.signal_wait_until(symm_flag + poll_peer, libshmem_device.NVSHMEM_CMP_EQ, signal_value)
""")
            self.assertEqual(list(map(ast.dump, waiting(new)[:-1])), [ast.dump(expected.body[0])])
            waiting(new)[:-1] = waiting(old)[:-1]
            if threads == 128:
                kw, = function(new, "").body[1].value.keywords
                self.assertEqual((kw.arg, ast.literal_eval(kw.value)), ("num_warps", 4))
                function(new, "").body[1].value.keywords.clear()
        self.assertEqual(ast.dump(old), ast.dump(new))

    def check_self(self, source, name, t, world, nodes, rank):
        calls = replay(source, name, world, nodes, rank, rank, range(t))
        expected = []
        for lane in range(t):
            expected.extend((lane, "wait", 10000 + peer, "eq", 12)
                            for peer in range(lane, world, t) if peer != rank)
            expected.append((lane, "join"))
        self.assertEqual(calls, expected)

    def test_self_cta(self):
        for name, t in CASES:
            for w in (1, t - 1, t, t + 1, 2*t, 2*t + 3):
                for rank in {0, w // 2, w - 1}:
                    with self.subTest(name=name, world=w, rank=rank):
                        self.check_self(REPAIR, name, t, w, w, rank)

    def test_first_missing_sender(self):
        for name, t in CASES:
            w = t + 1
            with self.subTest(name=name):
                for src in (FIXED, REPAIR):
                    sent = replay(src, name, w, w, t, 0, [0])
                    self.assertEqual(sent, [(0, "put" if t == 128 else "nbi",
                                             4*t, 4*t, 4, 10000+t, 12, "set", 0)])
                old = replay(FIXED, name, w, w, 0, 0, range(t))
                self.assertEqual([a[2] for a in old if a[1] == "wait"], list(range(10001, 10000+t)))
                self.assertIn((0, "wait", 10000+t, "eq", 12), replay(REPAIR, name, w, w, 0, 0, range(t)))

    def test_relay_segment(self):
        # W=5*205. PE 1024 -> 204 -> 0 uses the original segment, not the relay's rank.
        name, t = CASES[1]
        self.check_self(REPAIR, name, t, 1025, 5, 0)
        self.assertEqual(replay(REPAIR, name, 1025, 5, 1024, 204, [0]),
                         [(0, "nbi", 4096, 4096, 4, 11024, 12, "set", 204)])
        self.assertEqual(replay(REPAIR, name, 1025, 5, 204, 820, [0]),
                         [(0, "wait", 11024, "eq", 12), (0, "join"),
                          (0, "put", 4096, 4096, 4, 11024, 12, "set", 0)])


if __name__ == "__main__":
    unittest.main()
