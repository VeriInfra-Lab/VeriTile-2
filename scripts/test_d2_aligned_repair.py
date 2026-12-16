"""CPU replay of D2's public V1 host and scan indexing. No device or value model."""
from __future__ import annotations

import ast
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

HERE = Path(__file__).resolve().parents[1] / "bench/dist/moe/all_to_all_vdev_2d_offset"
SCAN = "single_block_prefix_sum_kernel_scan_scan"
GUARD = "if is_valid_tile and lane_id < valid_len:"
ALLOCATION = "torch.zeros((partial_elems, )"
BOUND = "partial_elems = _scan_workspace_elems(world_size, ne)"


def pinned(suffix, digest):
    data = (HERE / f"all_to_all_vdev_2d_offset{suffix}.py").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("review the changed D2 source before replay")
    return data.decode()


ORIGINAL = pinned("", "9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8")
REPAIRED = pinned("_aligned", "0a9e69837bd27a18a77c9aaa345815cdb705e1cf888df793e9d3c655451314c2")


def cdiv(x, y):
    return (x + y - 1) // y


def client(text):
    # Compile only these hash-pinned definitions and test-controlled substitutions.
    # Supply inert allocations and intercept the launch. No package imports or JIT.
    names = {"_scan_workspace_elems", "create_context", "all_to_all_v_offset_op",
             "all_to_all_vdev_2d", "all_to_all_vdev_2d_offset", SCAN}
    defs = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in names]
    for node in defs:
        node.decorator_list = []
    torch = MagicMock()
    torch.zeros.side_effect = lambda shape, **kwargs: shape[0]
    alloc = MagicMock()
    launch = MagicMock()
    tl = SimpleNamespace(minimum=min, maximum=max, cdiv=cdiv, cast=lambda x, _: x)
    env = dict(torch=torch, triton=tl, tl=tl, math=math, nvshmem_create_tensor=alloc,
               nvshmem_barrier_all_on_stream=lambda stream: None,
               AllToAllContext=SimpleNamespace, launch_cooperative_grid_options=dict,
               all_to_all_v_2d_kernel=launch, warp_prefix_sum_kernel=lambda *args: 0,
               __shfl_sync_i32=lambda *args: 0, __syncthreads=lambda: None)
    exec(compile(ast.Module(body=defs, type_ignores=[]), "<D2>", "exec"), env)
    return env


def context(env, w, e):
    ctx = env["create_context"](0, w, e, 1, 1, object())
    ctx.nsplits = w * e
    ctx.dispatch_splits_offsets = ctx.combine_splits_offsets = MagicMock()
    ctx.dispatch_data = ctx.combine_data = MagicMock()
    ctx.profile_buf = None
    return ctx


def launch(env, w, e, route, align):
    ctx = context(env, w, e)
    if route:
        env["all_to_all_vdev_2d"](ctx, copy_to_symm_buffer=False, major_align=align)
    elif align == 1:
        env["all_to_all_vdev_2d_offset"](ctx, copy_to_symm_buffer=False)
    else:
        env["all_to_all_v_offset_op"](ctx, False, copy_to_symm_buffer=False, major_align=align)
    args = env["all_to_all_v_2d_kernel"].__getitem__.return_value.call_args.kwargs
    if (args["rank_in_row"], args["num_expert_per_rank"], args["MAJOR_ALIGN"],
            args["num_warps"]) != (route, e, align, 32):
        raise ValueError("unexpected V1 launch")
    if args["local_split_offset"] is not ctx.local_offset_buf:
        raise ValueError("unexpected output buffer")
    torch = env["torch"]
    torch.zeros.assert_called_once_with((args["partial_sum_ptr"],), dtype=torch.int32, device="cuda")
    torch.empty.assert_any_call((w * e,), dtype=torch.int32, device="cuda")
    return args


class Address:
    dtype = SimpleNamespace(element_ty=int)

    def __init__(self, buffer, index=0):
        self.buffer, self.index = buffer, index

    def __add__(self, n):
        return Address(self.buffer, self.index + n)

    def __sub__(self, n):
        return self + (-n)


def replay(text, w, e, route=True, align=2):
    env = client(text)
    args = launch(env, w, e, route, align)
    # The pinned V1 calls the helper with (N, M) at D2:260–268.
    m, n = (e, w) if args["rank_in_row"] else (w, e)
    capacity = args["partial_sum_ptr"]
    limits = {"splits": m*n, "partial": capacity, "result": m*n}
    faults, writes = [], Counter()

    def access(p):
        if not 0 <= p.index < limits[p.buffer]:
            faults.append((thread, p.buffer, p.index, limits[p.buffer]))
        return 0

    def store(p, value):
        access(p)
        if p.buffer == "result":
            writes[p.index] += 1

    env.update(ld=access, st=store, tid=lambda axis: thread, laneid=lambda: thread % 32)
    for thread in range(32 * args["num_warps"]):
        env[SCAN](Address("splits"), Address("partial"), Address("result"),
                  m, n, args["num_warps"], MAJOR_ALIGN=args["MAJOR_ALIGN"])
    return capacity, faults, writes


class TestAlignedRepair(unittest.TestCase):
    def test_source_correspondence(self):
        path = HERE / "all_to_all_vdev_2d_offset_aligned.py.attribution"
        self.assertTrue(REPAIRED.startswith(path.read_text()))
        self.assertIn(sha256(ORIGINAL.encode()).hexdigest(), path.read_text())
        body = REPAIRED.removeprefix(path.read_text())
        self.assertEqual(body.split("    else:\n        # we have to identify")[0],
                         ORIGINAL.split("    else:\n        # we have to identify")[0])
        helper = body[body.index("def _scan_workspace_elems"):body.index("def create_context")]
        restored = (body.replace(GUARD, "if lane_id < valid_len:")
                    .replace(helper, "").replace(f"    {BOUND}\n", "")
                    .replace(f"    partial_sum_buf = {ALLOCATION}",
                             "    num_tiles = triton.cdiv(nsplits, 32)\n"
                             "    partial_sum_buf = torch.zeros((2 * num_tiles, )"))
        self.assertEqual(restored, ORIGINAL)

    def test_guard(self):
        witness = (64, "result", 4, 4)
        for src in (ORIGINAL, REPAIRED.replace(GUARD, "if lane_id < valid_len:")):
            self.assertIn(witness, replay(src, 2, 2)[1])
        self.assertEqual(replay(REPAIRED, 2, 2)[1], [])

    def test_capacity(self):
        witness = (65, "partial", 2, 2)
        reverted = REPAIRED.replace(ALLOCATION, "torch.zeros((2 * triton.cdiv(nsplits, 32), )")
        for src in (ORIGINAL, reverted):
            self.assertIn(witness, replay(src, 2, 3)[1])
        self.assertEqual(replay(REPAIRED, 2, 3)[:2], (3, []))

    def test_batches_and_reused_flat_scan(self):
        # Full batches, short column tiles and a second or third iteration.
        for w, e in [(2, 2), (2, 3), (2, 32), (2, 33), (2, 64), (8, 65), (8, 128)]:
            flat = 2 * cdiv(w * e, 32)
            for route in (True, False):
                for align in (1, 2):
                    with self.subTest(w=w, e=e, route=route, align=align):
                        cap, faults, writes = replay(REPAIRED, w, e, route, align)
                        self.assertEqual(cap, max(flat, e * cdiv(w, 32), w * cdiv(e, 32)))
                        self.assertEqual(faults, [])
                        self.assertEqual(writes, Counter(range(w * e)))
                        old, errors, original = replay(ORIGINAL, w, e, route, align)
                        self.assertEqual(old, flat)
                        rows, cols = (e, w) if route else (w, e)
                        tiles = rows * cdiv(cols, 32)
                        if align == 1 or (tiles % 32 == 0 and tiles <= old):
                            self.assertEqual(errors, [])
                            self.assertEqual(original, writes)
                        else:
                            self.assertTrue(errors)

    def test_representability_before_allocation(self):
        env = client(REPAIRED)
        # 5 * 429496723 + 32 fits, but the padded start exceeds INT_MAX.
        for w, e in [(0, 2), (1, -1), (2, 3.0), (1, 2**31 - 32),
                     (5, 429496723), (429496723, 5),
                     (33, 65075234), (65075234, 33)]:
            with self.assertRaises(ValueError):
                context(env, w, e)
        env["nvshmem_create_tensor"].assert_not_called()
        self.assertEqual(context(env, 1, 2**31 - 33).partial_sum_buf, 2**31 - 33)
        reverted = client(REPAIRED.replace(BOUND, "partial_elems = 2 * triton.cdiv(world_size * ne, 32)"))
        context(reverted, 5, 429496723)
        reverted["nvshmem_create_tensor"].assert_called()
        # The row product fits in both orientations. Only the padded column
        # offset takes this pair past the signed limit.
        row_only = client(REPAIRED.replace(
            "if row * cols + col_tile * 32 > limit:", "if row * cols > limit:"
        ))
        context(row_only, 33, 65075234)
        row_only["nvshmem_create_tensor"].assert_called()


if __name__ == "__main__":
    unittest.main()
