"""Independent AST mutations for the T08 single-node host replay (#1789)."""
import ast
from pathlib import Path
import runpy
import unittest

if __package__:
    from .host_replay_t08 import check_profiler, replay
else:
    from host_replay_t08 import check_profiler, replay


HERE = Path(__file__).resolve().parents[2] / "bench/dist/tutorials/T08"


class HostReplayT08(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        helpers = runpy.run_path(str(HERE / "check_sources.py"))
        cls.tree = ast.parse((HERE / helpers["TUTORIAL"]).read_text(encoding="utf-8"))
        cls.rs = helpers["pinned_reduce_scatter"]()

    def test_ring_counts(self):
        self.assertEqual(replay(self.tree, self.rs), {"K19": 120, "K20": 0, "K21": 360})

    def reject(self, original, edits, function=None):
        source = ast.unparse(original)
        target = source if function is None else ast.unparse(next(
            f for f in original.body if isinstance(f, ast.FunctionDef) and f.name == function))
        for before, after in edits:
            with self.subTest(before=before):
                self.assertEqual(target.count(before), 1)
                changed = ast.parse(source.replace(target, target.replace(before, after)))
                with self.assertRaises(ValueError):
                    if original is self.tree:
                        replay(changed, self.rs)
                    else:
                        replay(self.tree, changed)

    def test_host(self):
        self.reject(self.tree, [
            ("dist_gemm_rs_ctx), iters=100", "dist_gemm_rs_ctx), iters=101"),
            ("partial(gemm_rs_multi_node,", "partial(torch_gemm_rs,"),
            ("c = gemm_rs_multi_node_persistent_op(a, b, ctx)", "c = a"),
            ("rs_stream.wait_stream(current_stream)", "current_stream.wait_stream(rs_stream)"),
            ("with torch.cuda.stream(rs_stream):", "with torch.cuda.stream(current_stream):"),
            ("current_stream.wait_stream(rs_stream)", "pass"),
            ("workspace = torch.zeros", "workspace = torch.empty"),
            ("GROUP_SIZE_M, False, NUM_SMS=", "GROUP_SIZE_M, True, NUM_SMS="),
            ("compiled = kernel_gemm_rs_producer_persistent[grid](", "compiled = other[grid]("),
        ])

    def test_flags(self):
        self.reject(self.rs, [
            ("num_signal_bufs = 2", "num_signal_bufs = 1"),
            ("self.signal_bufs[self.local_rank].fill_(0)", "self.signal_bufs[self.local_rank].fill_(1)"),
            ("ctx.reset_barriers()", "pass"),
            ("self.nnodes = self.world_size", "self.reset_barriers()\n        self.nnodes = self.world_size"),
            ("output = reduce_scatter_multi_node(input, ctx, output)\n    ctx.reset_barriers()",
             "ctx.reset_barriers()\n    output = reduce_scatter_multi_node(input, ctx, output)"),
        ])

    def test_topology_and_stage_count(self):
        self.reject(self.rs, [
            ("if not has_fullmesh_nvlink():", "if has_fullmesh_nvlink():"),
            ("kernel_inter_node_p2p_for_same_local_rank[grid](", "other[grid]("),
            ("_wait_eq_cuda(symm_reduce_flags[rank][segment], 1)", "pass"),
            ("add_continuous(src, buffer, cur_out)", "pass"),
            ("add_continuous_kernel[num_ctas,](", "other[num_ctas,]("),
            ("_set_signal_cuda(symm_reduce_flags[to_rank][segment], 1)", "pass"),
        ])
        self.reject(self.rs, [
            ("for stage in range(num_ranks):", "for stage in range(num_ranks - 1):"),
            ("if stage != 0:", "if stage != 1:"),
        ], function="reduce_scatter_ring_push_1d_intra_node_ce")

    def test_profiler(self):
        # Synthetic callback harness. An external checkout supplies the actual pin.
        source = """def perf_func(func, iters, warmup_iters):
    for i in range(warmup_iters):
        x = func()
    for i in range(iters):
        y = func()
    return y
"""
        check_profiler(ast.parse(source))
        for change in ("x = func() + func()", "x = 0", "if i: x = func()"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_profiler(ast.parse(source.replace("x = func()", change)))


if __name__ == "__main__":
    unittest.main()
