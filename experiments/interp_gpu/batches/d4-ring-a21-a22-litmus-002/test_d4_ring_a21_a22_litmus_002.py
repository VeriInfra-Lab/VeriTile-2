#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `d4-ring-a21-a22-litmus-002` (Issue #2440).

Requires no GPU, torch, triton, or triton_dist installation.
"""
import ast
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

BATCH_DIR = Path(__file__).resolve().parent
ROOT = BATCH_DIR.parents[3]
SCRIPTS = ROOT / "scripts"
for _p in (str(SCRIPTS), str(ROOT), str(BATCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402


class _FakeTensor:
    """Minimal pure-Python N-D tensor supporting the PyTorch ops used by harness.py."""

    def __init__(self, flat_data, dtype, device="cuda:0", shape=None):
        self._data = list(flat_data)
        self.dtype = dtype
        self.device = device
        self.shape = tuple(shape) if shape is not None else (len(self._data),)

    def _size(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def reshape(self, *dims):
        if len(dims) == 1 and dims[0] == -1:
            return _FakeTensor(self._data, self.dtype, self.device, shape=(len(self._data),))
        return _FakeTensor(self._data, self.dtype, self.device, shape=dims)

    def copy_(self, other):
        self._data = list(other._data)
        self.shape = other.shape
        return self

    def zero_(self):
        return self.fill_(0)

    def fill_(self, val):
        self._data = [val] * self._size()
        return self

    def __add__(self, scalar):
        return _FakeTensor([v + scalar for v in self._data], self.dtype, self.device, self.shape)

    def __ne__(self, other):
        return _FakeTensor([a != b for a, b in zip(self._data, other._data)], "bool", self.device, self.shape)

    def __eq__(self, other):
        return _FakeTensor([a == b for a, b in zip(self._data, other._data)], "bool", self.device, self.shape)

    def __and__(self, other):
        return _FakeTensor(
            [bool(a) and bool(b) for a, b in zip(self._data, other._data)],
            "bool",
            self.device,
            self.shape,
        )

    def any(self, dim=None):
        assert dim is not None and 0 <= dim < len(self.shape)
        outer = 1
        for d in self.shape[:dim]:
            outer *= d
        axis = self.shape[dim]
        inner = 1
        for d in self.shape[dim + 1:]:
            inner *= d
        out = []
        for o in range(outer):
            for i in range(inner):
                val = False
                for a in range(axis):
                    if self._data[(o * axis + a) * inner + i]:
                        val = True
                        break
                out.append(val)
        new_shape = self.shape[:dim] + self.shape[dim + 1:]
        return _FakeTensor(out, "bool", self.device, shape=new_shape)

    def tolist(self):
        def _nest(data, dims):
            if len(dims) == 1:
                return list(data)
            stride = 1
            for d in dims[1:]:
                stride *= d
            return [_nest(data[i * stride:(i + 1) * stride], dims[1:]) for i in range(dims[0])]

        return _nest(self._data, self.shape)

    def sum(self):
        return _FakeTensor([sum(int(v) for v in self._data)], "int64", self.device, shape=())

    def nonzero(self, as_tuple=False):
        assert not as_tuple and len(self.shape) == 1
        idxs = [i for i, v in enumerate(self._data) if v]
        return _FakeTensor(idxs, "int64", self.device, shape=(len(idxs), 1))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            assert len(key) == len(self.shape)
            flat = 0
            for k, d in zip(key, self.shape):
                flat = flat * d + k
            return _FakeTensor([self._data[flat]], self.dtype, self.device, shape=())
        return _FakeTensor([self._data[key]], self.dtype, self.device, shape=())

    def item(self):
        assert len(self._data) == 1
        return self._data[0]


def _make_fake_torch(device_idx=0):
    mod = types.ModuleType("torch")
    mod.int32 = "int32"
    mod.int64 = "int64"
    mod.uint64 = "uint64"
    mod.cuda = types.SimpleNamespace(
        current_device=lambda: device_idx,
        current_stream=lambda: "fake_stream",
        synchronize=lambda: None,
    )

    def _size(shape):
        n = 1
        for d in shape:
            n *= d
        return n

    mod.arange = lambda n, dtype=None, device=None: _FakeTensor(list(range(n)), dtype, device, shape=(n,))
    mod.zeros = lambda shape, dtype=None, device=None: _FakeTensor([0] * _size(shape), dtype, device, shape=shape)
    mod.empty = lambda shape, dtype=None, device=None: _FakeTensor([0] * _size(shape), dtype, device, shape=shape)
    mod.tensor = lambda vals, dtype=None, device=None: _FakeTensor(list(vals), dtype, device, shape=(len(vals),))
    return mod


def _pack_int32(vals):
    return tensorfile.Tensor("int32", [len(vals)], struct.pack(f"<{len(vals)}i", *vals))


def _pack_int64(vals):
    return tensorfile.Tensor("int64", [len(vals)], struct.pack(f"<{len(vals)}q", *vals))


def _write_tensor_blob(test_dir, rank, name, tensor):
    out_dir = test_dir / "out" / f"rank{rank}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "tmp.tensor"
    tensorfile.write(tmp, tensor)
    digest = sha256(tmp.read_bytes()).hexdigest()
    final = out_dir / f"{digest}.tensor"
    tmp.replace(final)
    return digest


def _make_synthetic_bundle(
    root,
    *,
    request_commit="a" * 40,
    omit_done=False,
    drop_platform_for=(),
    stale_injections=None,
    warmup_injections=None,
    other_mismatch_injections=None,
    sentinel_injections=None,
    short_repeats_for=None,
    status_override=None,
    witness_override=None,
    drop_env_version=None,
):
    """Build a synthetic protocol-1 GPU result bundle matching `batch.json`."""
    bundle = Path(root)
    bundle.mkdir(parents=True, exist_ok=True)
    batch = json.loads((BATCH_DIR / "batch.json").read_text())
    stale_injections = stale_injections or {}
    warmup_injections = warmup_injections or {}
    other_mismatch_injections = other_mismatch_injections or {}
    sentinel_injections = sentinel_injections or {}
    short_repeats_for = short_repeats_for or {}
    status_override = status_override or {}
    witness_override = witness_override or {}

    versions = {
        "torch": "2.8.0+cu126",
        "triton": "3.7.1",
        "triton_dist": "3.7.1+git7908e4ea",
        "nvshmem_library": "3.6.5",
        "nvshmem_bindings": "0.3.0",
    }
    if drop_env_version:
        versions.pop(drop_env_version, None)
    (bundle / "env.json").write_text(json.dumps({
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "565.57.01",
        "nodes": 1,
        "gpus": [{"name": "NVIDIA H800 PCIe", "sm": 90}, {"name": "NVIDIA H800 PCIe", "sm": 90}],
        "versions": versions,
    }))

    tests_status = {}
    for test in batch["tests"]:
        tid = test["id"]
        t_status = status_override.get(tid, "ok")
        tests_status[tid] = t_status
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)

        launch = test["launch"]
        writer_ctas = int(launch["writer_ctas"])
        block_size = int(launch["block_size"])
        n_segments = int(launch["n_segments"])
        n_trials = int(launch["n_trials"])
        n_rounds = int(launch["n_rounds"])
        window_stride = int(launch["window_stride"])
        cta_stride = int(launch["cta_stride"])
        buf_cells = n_segments * n_trials * writer_ctas * block_size
        trials_per_rank = (n_rounds // 2) * n_trials
        cells_per_rank = (n_rounds // 2) * buf_cells

        if t_status != "ok":
            meta = {"status": t_status, "ranks": test["ranks"], "launcher": test["launcher"]}
        else:
            short_cfg = short_repeats_for.get(tid)
            if isinstance(short_cfg, dict):
                n_run_entries = int(short_cfg.get("len_runs", test["repeats"]))
                meta_repeats_field = int(short_cfg.get("meta_repeats", n_run_entries))
                fail_rep = short_cfg.get("fail_repeat")
            elif isinstance(short_cfg, int):
                n_run_entries = short_cfg
                meta_repeats_field = short_cfg
                fail_rep = None
            else:
                n_run_entries = test["repeats"]
                meta_repeats_field = test["repeats"]
                fail_rep = None

            runs = []
            distinct = {}
            for rep_idx in range(n_run_entries):
                outs = {}
                for rank in range(test["ranks"]):
                    topo_vals = [rank, test["ranks"], test["ranks"], 1, rank, rank]
                    cfg_vals = judge._expected_config(rank, test["ranks"], launch)

                    stale_init = 0
                    stale_trials = 0
                    other_mm = int(other_mismatch_injections.get((tid, rep_idx, rank), 0))
                    warmup_mm = int(warmup_injections.get((tid, rep_idx, rank), 0))
                    witness_vals = [-1, -1, -1, -1, -1, -1, -1, -1]

                    inj = stale_injections.get((tid, rep_idx, rank))
                    if inj is not None:
                        w_round = inj.get("round_idx", 0 if rank == 1 else 1)
                        w_flat = inj.get("flat_idx", 137)
                        stale_init = int(inj.get("stale_init", 4))
                        stale_trials = int(inj.get("stale_trials", 1))
                        t_idx, seg_idx, w_cta, _lane = harness.decode_flat_index(
                            w_flat,
                            n_trials=n_trials,
                            n_segments=n_segments,
                            writer_ctas=writer_ctas,
                            block_size=block_size,
                            window_stride=window_stride,
                            cta_stride=cta_stride,
                        )
                        exp_v = harness.WRITE_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + w_flat
                        init_v = harness.INIT_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + w_flat
                        obs_v = inj.get("observed_value", init_v)
                        witness_vals = [w_round, t_idx, seg_idx, w_cta, w_flat, exp_v, obs_v, init_v]
                    elif other_mm > 0:
                        w_round = 0 if rank == 1 else 1
                        w_flat = 19
                        stale_trials = 1
                        t_idx, seg_idx, w_cta, _lane = harness.decode_flat_index(
                            w_flat,
                            n_trials=n_trials,
                            n_segments=n_segments,
                            writer_ctas=writer_ctas,
                            block_size=block_size,
                            window_stride=window_stride,
                            cta_stride=cta_stride,
                        )
                        exp_v = harness.WRITE_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + w_flat
                        init_v = harness.INIT_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + w_flat
                        witness_vals = [w_round, t_idx, seg_idx, w_cta, w_flat, exp_v, -1, init_v]

                    if (tid, rep_idx, rank) in witness_override:
                        witness_vals = list(witness_override[(tid, rep_idx, rank)])

                    stale_cells = stale_init + other_mm
                    stats_vals = [
                        trials_per_rank,
                        cells_per_rank,
                        stale_trials,
                        stale_cells,
                        stale_init,
                        other_mm,
                        warmup_mm,
                    ]

                    sent_target = sentinel_injections.get((tid, rep_idx, rank))
                    if sent_target == "topology":
                        topo_vals = [judge.INT32_SENTINEL] * 6
                    elif sent_target == "config":
                        cfg_vals = [judge.INT32_SENTINEL] * 14
                    elif sent_target == "stats":
                        stats_vals = [judge.INT64_SENTINEL] * 7
                    elif sent_target == "first_witness":
                        witness_vals = [judge.INT64_SENTINEL] * 8

                    blobs = {
                        "topology": _pack_int32(topo_vals),
                        "config": _pack_int32(cfg_vals),
                        "stats": _pack_int64(stats_vals),
                        "first_witness": _pack_int64(witness_vals),
                    }
                    for name, tensor in blobs.items():
                        key = f"rank{rank}/{name}"
                        dig = _write_tensor_blob(tdir, rank, name, tensor)
                        outs[key] = dig
                        distinct.setdefault(key, {})
                        distinct[key][dig] = distinct[key].get(dig, 0) + 1

                if fail_rep is not None and rep_idx == fail_rep:
                    runs.append({
                        "status": "runtime_error",
                        "exit_code": 1,
                        "rank_status": ["ok", "runtime_error"],
                        "outputs": outs,
                    })
                else:
                    runs.append({
                        "status": "ok",
                        "exit_code": 0,
                        "rank_status": ["ok"] * test["ranks"],
                        "outputs": outs,
                    })

            meta = {
                "status": "ok",
                "ranks": test["ranks"],
                "launcher": test["launcher"],
                "repeats": meta_repeats_field,
                "runs": runs,
                "distinct": distinct,
            }

        if tid not in drop_platform_for:
            meta["platform"] = platform_record(test)
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2))

    (bundle / "manifest.json").write_text(json.dumps({
        "batch_id": harness.BATCH_ID,
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "limits_exceeded": False,
        "tests": tests_status,
    }, indent=2))
    if not omit_done:
        (bundle / "DONE").write_text("")
    return bundle


def _parse_kernel_defs():
    src = (BATCH_DIR / "kernels.py").read_text()
    tree = ast.parse(src, filename=str(BATCH_DIR / "kernels.py"))
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def _call_name(call_node):
    fn = call_node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts = []
        cur = fn
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
    return None


def _calls_in_node(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _const_kwarg(call_node, name):
    for kw in call_node.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


class ManifestAndBijectionTests(unittest.TestCase):
    def test_batch_json_loads_and_matches_harness_request(self):
        loaded = gpurun_run.load_batch(BATCH_DIR)
        expected = harness.request()
        self.assertEqual(loaded, expected)
        self.assertEqual(loaded, judge.build_batch_spec())
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "d4-ring-a21-a22-litmus-002")
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual(len(loaded["tests"]), 4)
        for t in loaded["tests"]:
            self.assertEqual(t["ranks"], 2)
            self.assertEqual(t["launcher"], "triton-dist")
            self.assertGreaterEqual(t["repeats"], 20)
            self.assertEqual(t["launch"]["writer_ctas"], 32)
            self.assertEqual(t["launch"]["reader_ctas"], 32)
            self.assertEqual(t["launch"]["n_segments"], 16)
            self.assertEqual(t["launch"]["n_trials"], 256)
            self.assertEqual(t["launch"]["n_rounds"], 8)

    def test_pinned_repo_sources_match_on_disk(self):
        digests = harness.verify_pinned_sources(ROOT)
        self.assertEqual(digests["moe_reduce_rs_fixed.py"], harness.MOE_REDUCE_RS_FIXED_SHA256)
        self.assertEqual(digests["moe_reduce_rs.py"], harness.MOE_REDUCE_RS_ORIG_SHA256)
        self.assertEqual(digests["moe_utils.py"], harness.MOE_UTILS_SHA256)

    def test_strided_window_addressing_is_exact_bijection(self):
        """Exhaustively verify all 16 x 256 x 32 = 131,072 CTA-segment-trial blocks map 1-to-1."""
        n_trials = harness.DEFAULT_N_TRIALS
        n_segments = harness.DEFAULT_N_SEGMENTS
        writer_ctas = harness.DEFAULT_WRITER_CTAS
        block_size = harness.DEFAULT_BLOCK_SIZE
        w_stride = harness.DEFAULT_WINDOW_STRIDE
        c_stride = harness.DEFAULT_CTA_STRIDE
        s_stride = harness.DEFAULT_SEG_ORDER_STRIDE

        seen_blocks = set()
        for trial in range(n_trials):
            for pid in range(writer_ctas):
                for step in range(n_segments):
                    flat0 = harness.encode_flat_index(
                        trial,
                        step,
                        pid,
                        0,
                        n_trials=n_trials,
                        n_segments=n_segments,
                        writer_ctas=writer_ctas,
                        block_size=block_size,
                        window_stride=w_stride,
                        cta_stride=c_stride,
                        seg_order_stride=s_stride,
                    )
                    self.assertEqual(flat0 % block_size, 0)
                    block_id = flat0 // block_size
                    seen_blocks.add(block_id)
                    dt, dseg, dpid, dlane = harness.decode_flat_index(
                        flat0 + 37,
                        n_trials=n_trials,
                        n_segments=n_segments,
                        writer_ctas=writer_ctas,
                        block_size=block_size,
                        window_stride=w_stride,
                        cta_stride=c_stride,
                    )
                    self.assertEqual((dt, dpid, dlane), (trial, pid, 37))
                    self.assertEqual(dseg, ((step + pid) * s_stride) % n_segments)

        self.assertEqual(len(seen_blocks), n_trials * n_segments * writer_ctas)
        self.assertEqual(min(seen_blocks), 0)
        self.assertEqual(max(seen_blocks), n_trials * n_segments * writer_ctas - 1)


class KernelSourceInspectionTests(unittest.TestCase):
    """AST inspection of `kernels.py` proving positive vs. negative sync separation."""

    def _split_writer_trial_body(self, fn_node):
        trial_loop = next(n for n in fn_node.body if isinstance(n, ast.For))
        # Statements after the inner payload store loop form the writer publication tail.
        store_loop_idx = next(i for i, st in enumerate(trial_loop.body) if isinstance(st, ast.For))
        return trial_loop.body[:store_loop_idx], trial_loop.body[store_loop_idx], trial_loop.body[store_loop_idx + 1:]

    def _split_reader_trial_body(self, fn_node):
        trial_loop = next(n for n in fn_node.body if isinstance(n, ast.For))
        for_indices = [i for i, st in enumerate(trial_loop.body) if isinstance(st, ast.For)]
        self.assertEqual(len(for_indices), 2, f"{fn_node.name} must have warmup loop and capture loop")
        warmup_loop = trial_loop.body[for_indices[0]]
        capture_loop = trial_loop.body[for_indices[1]]
        between = trial_loop.body[for_indices[0] + 1:for_indices[1]]
        return warmup_loop, between, capture_loop

    def test_positive_writer_retains_d4_ring_fence_and_signal_op(self):
        defs = _parse_kernel_defs()
        fn = defs["d4_ring_fenced_positive_writer_kernel"]
        _pre, store_loop, tail = self._split_writer_trial_body(fn)

        # Full multi-segment strided payload loop intact.
        store_calls = [_call_name(c) for c in _calls_in_node(store_loop)]
        self.assertIn("tl.store", store_calls)
        all_names = {n.id for n in ast.walk(store_loop) if isinstance(n, ast.Name)}
        for required_const in ("N_SEGMENTS", "WINDOW_STRIDE", "CTA_STRIDE", "SEG_ORDER_STRIDE"):
            self.assertIn(required_const, all_names)

        # Publication tail: __syncthreads() + sys acq_rel atomic_add + libshmem_device.fence() + signal_op.
        tail_calls = [c for st in tail for c in _calls_in_node(st)]
        tail_names = [_call_name(c) for c in tail_calls]
        self.assertIn("__syncthreads", tail_names)
        self.assertIn("libshmem_device.fence", tail_names)
        self.assertIn("libshmem_device.signal_op", tail_names)
        self.assertLess(tail_names.index("libshmem_device.fence"), tail_names.index("libshmem_device.signal_op"))
        atomics = [c for c in tail_calls if _call_name(c) == "atomic_add"]
        self.assertEqual(len(atomics), 1)
        self.assertEqual(_const_kwarg(atomics[0], "scope"), "sys")
        self.assertEqual(_const_kwarg(atomics[0], "semantic"), "acq_rel")

    def test_unfenced_negative_writer_omits_fence_and_keeps_full_payload_stress(self):
        defs = _parse_kernel_defs()
        pos_fn = defs["d4_ring_fenced_positive_writer_kernel"]
        neg_fn = defs["d4_ring_unfenced_negative_writer_kernel"]
        _p_pre, pos_store, _p_tail = self._split_writer_trial_body(pos_fn)
        _n_pre, neg_store, neg_tail = self._split_writer_trial_body(neg_fn)

        # Identical full multi-segment strided payload loop.
        self.assertEqual(ast.dump(pos_store), ast.dump(neg_store))

        # No fence in publication tail; uses sys release counter + signal_op (moe_reduce_rs.py:724-730).
        tail_calls = [c for st in neg_tail for c in _calls_in_node(st)]
        tail_names = [_call_name(c) for c in tail_calls]
        self.assertNotIn("libshmem_device.fence", tail_names)
        self.assertNotIn("__fence", tail_names)
        self.assertIn("libshmem_device.signal_op", tail_names)
        atomics = [c for c in tail_calls if _call_name(c) == "atomic_add"]
        self.assertEqual(len(atomics), 1)
        self.assertEqual(_const_kwarg(atomics[0], "scope"), "sys")
        self.assertEqual(_const_kwarg(atomics[0], "semantic"), "release")

    def test_relaxed_signal_negative_writer_omits_fence_and_release_and_keeps_full_payload_stress(self):
        defs = _parse_kernel_defs()
        pos_fn = defs["d4_ring_fenced_positive_writer_kernel"]
        rel_fn = defs["d4_ring_relaxed_signal_negative_writer_kernel"]
        _p_pre, pos_store, _p_tail = self._split_writer_trial_body(pos_fn)
        _r_pre, rel_store, rel_tail = self._split_writer_trial_body(rel_fn)

        # Identical full multi-segment strided payload loop.
        self.assertEqual(ast.dump(pos_store), ast.dump(rel_store))

        # No fence, no signal_op, relaxed gpu counter, relaxed sys peer store.
        tail_calls = [c for st in rel_tail for c in _calls_in_node(st)]
        tail_names = [_call_name(c) for c in tail_calls]
        self.assertNotIn("libshmem_device.fence", tail_names)
        self.assertNotIn("__fence", tail_names)
        self.assertNotIn("libshmem_device.signal_op", tail_names)
        atomics = [c for c in tail_calls if _call_name(c) == "atomic_add"]
        self.assertEqual(len(atomics), 1)
        self.assertEqual(_const_kwarg(atomics[0], "scope"), "gpu")
        self.assertEqual(_const_kwarg(atomics[0], "semantic"), "relaxed")
        stores = [c for c in tail_calls if _call_name(c) == "st"]
        self.assertEqual(len(stores), 1)
        self.assertEqual(_const_kwarg(stores[0], "scope"), "sys")
        self.assertEqual(_const_kwarg(stores[0], "semantic"), "relaxed")

    def test_readers_match_signal_wait_and_relaxed_poll_with_identical_payload_loops(self):
        defs = _parse_kernel_defs()
        wait_fn = defs["d4_ring_signal_wait_reader_kernel"]
        poll_fn = defs["d4_ring_relaxed_poll_reader_kernel"]
        w_warm, w_mid, w_cap = self._split_reader_trial_body(wait_fn)
        p_warm, p_mid, p_cap = self._split_reader_trial_body(poll_fn)

        # Identical L1 warmup and reverse-order payload capture loops.
        self.assertEqual(ast.dump(w_warm), ast.dump(p_warm))
        self.assertEqual(ast.dump(w_cap), ast.dump(p_cap))

        # Signal-wait reader: Phase 2 has signal_wait_until + __syncthreads(), no post-wait __fence.
        w_phase2 = w_mid[-2:]
        w_p2_calls = [_call_name(c) for st in w_phase2 for c in _calls_in_node(st)]
        self.assertIn("libshmem_device.signal_wait_until", w_p2_calls)
        self.assertIn("__syncthreads", w_p2_calls)
        self.assertNotIn("__fence", w_p2_calls)

        # Relaxed-poll reader: Phase 2 has while ld(..., scope="sys", semantic="relaxed") != 1 + __syncthreads().
        p_phase2 = p_mid[-2:]
        p_p2_calls = [c for st in p_phase2 for c in _calls_in_node(st)]
        p_p2_names = [_call_name(c) for c in p_p2_calls]
        self.assertNotIn("libshmem_device.signal_wait_until", p_p2_names)
        self.assertNotIn("__fence", p_p2_names)
        self.assertIn("__syncthreads", p_p2_names)
        lds = [c for c in p_p2_calls if _call_name(c) == "ld"]
        self.assertEqual(len(lds), 1)
        self.assertEqual(_const_kwarg(lds[0], "scope"), "sys")
        self.assertEqual(_const_kwarg(lds[0], "semantic"), "relaxed")


class HarnessExecutionTests(unittest.TestCase):
    def _small_launch(self, variant="d4_ring_fenced_positive"):
        spec = harness.VARIANT_SPECS[variant]
        return {
            "variant": variant,
            "role": spec["role"],
            "assumptions": list(spec["assumptions"]),
            "source_ref": spec["source_ref"],
            "writer_ctas": 2,
            "reader_ctas": 2,
            "block_size": 4,
            "n_segments": 2,
            "n_trials": 4,
            "n_rounds": 2,
            "window_stride": 3,
            "cta_stride": 1,
            "seg_order_stride": 1,
            "writer_use_fence": spec["writer_use_fence"],
            "writer_counter_mode": spec["writer_counter_mode"],
            "writer_signal_relaxed": spec["writer_signal_relaxed"],
            "reader_wait_relaxed": spec["reader_wait_relaxed"],
        }

    def _run_mocked_rank(self, rank, launch, *, inject_stale_flat=None):
        fake_torch = _make_fake_torch(device_idx=rank)
        with tempfile.TemporaryDirectory() as tmp:
            utils_path = Path(tmp) / "utils.py"
            utils_path.write_bytes(b"# fake utils\n")
            fake_utils_sha = sha256(utils_path.read_bytes()).hexdigest()

            td_pkg = types.ModuleType("triton_dist")
            td_utils = types.ModuleType("triton_dist.utils")
            td_utils.__file__ = str(utils_path)
            td_utils.NVSHMEM_SIGNAL_DTYPE = "uint64"
            td_utils.initialize_distributed = lambda: types.SimpleNamespace(rank=lambda: rank, size=lambda: 2)
            td_utils.finalize_distributed = mock.Mock()
            td_utils.nvshmem_barrier_all_on_stream = lambda _stream: None
            td_utils.nvshmem_create_tensor = lambda shape, dtype: fake_torch.zeros(shape, dtype=dtype, device=f"cuda:{rank}")
            td_utils.nvshmem_free_tensor_sync = mock.Mock()

            def _make_kernel_proxy(is_writer):
                class _Proxy:
                    def __getitem__(self, _grid):
                        def _launch(*args, **kwargs):
                            if is_writer:
                                return None
                            symm_payload, _sig, _rdy, _cnt, warmup_sink, captured, _peer = args[:7]
                            n_trials = kwargs["N_TRIALS"]
                            n_segments = kwargs["N_SEGMENTS"]
                            writer_ctas = kwargs["WRITER_CTAS"]
                            block_size = kwargs["BLOCK_SIZE"]
                            buf_cells = n_segments * n_trials * writer_ctas * block_size
                            # Copy initial sentinels to warmup_sink.
                            warmup_sink.copy_(symm_payload)
                            # Infer current round from init_tag stored at flat index 0.
                            init_tag = symm_payload._data[0]
                            round_idx = (init_tag - harness.INIT_TAG_BASE) // harness.ROUND_TAG_STRIDE
                            write_tag = harness.WRITE_TAG_BASE + round_idx * harness.ROUND_TAG_STRIDE
                            expected = [write_tag + i for i in range(buf_cells)]
                            if inject_stale_flat is not None:
                                expected[inject_stale_flat] = symm_payload._data[inject_stale_flat]
                            captured._data = expected
                            return None

                        return _launch

                return _Proxy()

            fake_kernels = types.SimpleNamespace(
                d4_ring_fenced_positive_writer_kernel=_make_kernel_proxy(True),
                d4_ring_unfenced_negative_writer_kernel=_make_kernel_proxy(True),
                d4_ring_relaxed_signal_negative_writer_kernel=_make_kernel_proxy(True),
                d4_ring_signal_wait_reader_kernel=_make_kernel_proxy(False),
                d4_ring_relaxed_poll_reader_kernel=_make_kernel_proxy(False),
            )

            outputs = {
                "topology": fake_torch.zeros((6,), dtype="int32", device=f"cuda:{rank}"),
                "config": fake_torch.zeros((14,), dtype="int32", device=f"cuda:{rank}"),
                "stats": fake_torch.zeros((7,), dtype="int64", device=f"cuda:{rank}"),
                "first_witness": fake_torch.zeros((8,), dtype="int64", device=f"cuda:{rank}"),
            }
            env = {
                "RANK": str(rank),
                "LOCAL_RANK": str(rank),
                "WORLD_SIZE": "2",
                "LOCAL_WORLD_SIZE": "2",
            }
            mods = {"torch": fake_torch, "triton_dist": td_pkg, "triton_dist.utils": td_utils}
            with mock.patch.dict(sys.modules, mods), \
                 mock.patch.dict(os.environ, env), \
                 mock.patch.object(harness, "TRITON_DIST_UTILS_SHA256", fake_utils_sha), \
                 mock.patch.object(harness, "load_kernels_module", return_value=fake_kernels), \
                 contextlib.redirect_stdout(io.StringIO()):
                harness.run(rank, 2, {}, outputs, launch)
            td_utils.finalize_distributed.assert_called_once_with()
            return {k: v._data for k, v in outputs.items()}

    def test_harness_run_clean_and_stale_witness(self):
        launch = self._small_launch("d4_ring_unfenced_negative")
        clean = self._run_mocked_rank(1, launch)
        self.assertEqual(clean["stats"], [4, 64, 0, 0, 0, 0, 0])
        self.assertEqual(clean["first_witness"], [-1, -1, -1, -1, -1, -1, -1, -1])

        stale_flat = 29
        stale = self._run_mocked_rank(1, launch, inject_stale_flat=stale_flat)
        self.assertEqual(stale["stats"], [4, 64, 1, 1, 1, 0, 0])
        w = stale["first_witness"]
        t_idx, seg_idx, w_cta, _lane = harness.decode_flat_index(
            stale_flat,
            n_trials=4,
            n_segments=2,
            writer_ctas=2,
            block_size=4,
            window_stride=3,
            cta_stride=1,
        )
        self.assertEqual(w[0], 0)
        self.assertEqual(w[1], t_idx)
        self.assertEqual(w[2], seg_idx)
        self.assertEqual(w[3], w_cta)
        self.assertEqual(w[4], stale_flat)
        self.assertEqual(w[5], harness.WRITE_TAG_BASE + stale_flat)
        self.assertEqual(w[6], harness.INIT_TAG_BASE + stale_flat)
        self.assertEqual(w[7], harness.INIT_TAG_BASE + stale_flat)

    def test_harness_rejects_tampered_triton_dist_utils(self):
        launch = self._small_launch("d4_ring_fenced_positive")
        fake_torch = _make_fake_torch(0)
        with tempfile.TemporaryDirectory() as tmp:
            bad_utils = Path(tmp) / "utils.py"
            bad_utils.write_bytes(b"# tampered\n")
            td_pkg = types.ModuleType("triton_dist")
            td_utils = types.ModuleType("triton_dist.utils")
            td_utils.__file__ = str(bad_utils)
            td_utils.initialize_distributed = mock.Mock(
                side_effect=AssertionError("must not enter initialize_distributed on tampered utils")
            )
            env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}
            mods = {"torch": fake_torch, "triton_dist": td_pkg, "triton_dist.utils": td_utils}
            with mock.patch.dict(sys.modules, mods), mock.patch.dict(os.environ, env):
                with self.assertRaisesRegex(ValueError, r"triton_dist/utils\.py differs"):
                    harness.run(0, 2, {}, {"stats": fake_torch.zeros((7,), "int64")}, launch)
            td_utils.initialize_distributed.assert_not_called()

    def test_validate_launch_rejects_non_coprime_strides_and_sync_drift(self):
        env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}
        with mock.patch.dict(os.environ, env):
            bad_stride = self._small_launch("d4_ring_fenced_positive")
            bad_stride["window_stride"] = 2  # gcd(2, 4) != 1
            with self.assertRaisesRegex(ValueError, "coprime"):
                harness.validate_launch(0, 2, bad_stride)

            bad_sync = self._small_launch("d4_ring_unfenced_negative")
            bad_sync["writer_use_fence"] = True
            with self.assertRaisesRegex(ValueError, "disagree with VARIANT_SPECS"):
                harness.validate_launch(0, 2, bad_sync)

    def test_kernels_module_import_verifies_pinned_triton_dist_modules_and_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mod_files = {
                "triton_dist": root / "td_init.py",
                "triton_dist.language": root / "td_lang.py",
                "triton_dist.language.extra.libshmem_device": root / "td_shmem.py",
                "triton_dist.language.extra.language_extra": root / "td_extra.py",
                "triton_dist.language.extra.cuda.language_extra": root / "td_cuda_extra.py",
            }
            for p in mod_files.values():
                p.write_bytes(f"# mock {p.name}\n".encode())

            tl_mod = types.ModuleType("triton.language")
            tl_mod.constexpr = object
            triton_pkg = types.ModuleType("triton")
            triton_pkg.language = tl_mod

            td_init = types.ModuleType("triton_dist")
            td_init.__file__ = str(mod_files["triton_dist"])
            td_init.jit = lambda fn: fn

            td_lang = types.ModuleType("triton_dist.language")
            td_lang.__file__ = str(mod_files["triton_dist.language"])
            td_shmem = types.ModuleType("triton_dist.language.extra.libshmem_device")
            td_shmem.__file__ = str(mod_files["triton_dist.language.extra.libshmem_device"])
            td_extra = types.ModuleType("triton_dist.language.extra.language_extra")
            td_extra.__file__ = str(mod_files["triton_dist.language.extra.language_extra"])
            for attr in ("__syncthreads", "atomic_add", "ld", "st", "tid"):
                setattr(td_extra, attr, lambda *_a, **_kw: None)
            td_cuda = types.ModuleType("triton_dist.language.extra.cuda.language_extra")
            td_cuda.__file__ = str(mod_files["triton_dist.language.extra.cuda.language_extra"])
            td_cuda.__fence = lambda *_a, **_kw: None

            mods = {
                "triton": triton_pkg,
                "triton.language": tl_mod,
                "triton_dist": td_init,
                "triton_dist.language": td_lang,
                "triton_dist.language.extra": types.ModuleType("triton_dist.language.extra"),
                "triton_dist.language.extra.cuda": types.ModuleType("triton_dist.language.extra.cuda"),
                "triton_dist.language.extra.libshmem_device": td_shmem,
                "triton_dist.language.extra.language_extra": td_extra,
                "triton_dist.language.extra.cuda.language_extra": td_cuda,
            }

            # Importing real kernels.py with unpatched pins MUST fail closed on mismatched mock bytes.
            sys.modules.pop("d4_ring_a21_a22_litmus_002_kernels", None)
            with mock.patch.dict(sys.modules, mods):
                with self.assertRaisesRegex(ValueError, r"triton_dist/__init__\.py differs"):
                    harness.load_kernels_module()
            sys.modules.pop("d4_ring_a21_a22_litmus_002_kernels", None)


class JudgeVerdictTests(unittest.TestCase):
    def test_sensitive_confirmed_when_positive_clean_and_negative_triggers(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                stale_injections={
                    ("d4_ring_relaxed_signal_negative", 3, 1): {"round_idx": 2, "flat_idx": 4099, "stale_init": 12, "stale_trials": 2},
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
            self.assertEqual(report["verdict"], "sensitive_confirmed")
            self.assertIsNone(report["error_kind"])
            self.assertTrue(report["ok"])
            self.assertFalse(report["candidate_1709"])
            self.assertTrue(report["sensitivity"]["sensitivity_demonstrated"])
            self.assertFalse(report["sensitivity"]["can_discharge_or_narrow_a21_a22"])
            self.assertEqual(
                report["sensitivity"]["triggered_negative_controls"],
                ["d4_ring_relaxed_signal_negative"],
            )
            self.assertFalse(report["sensitivity"]["unfenced_negative_triggered"])
            self.assertEqual(report["sensitivity"]["unfenced_negative_stale_init_sentinel_cells"], 0)
            self.assertIn("did NOT trigger", report["sensitivity"]["note"])
            relaxed_entry = next(t for t in report["tests"] if t["id"] == "d4_ring_relaxed_signal_negative")
            self.assertEqual(relaxed_entry["assumptions"], ["A21"])
            md = judge.render_markdown(report)
            self.assertIn("`unfenced_negative_triggered` (`d4_ring_unfenced_negative`): `no`", md)
            self.assertIn("| `d4_ring_relaxed_signal_negative` | `negative_control` | A21 |", md)
            self.assertEqual(
                report["sensitivity"]["positive_control_observation"],
                "observed_consistent",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--request-commit", "a" * 40, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["verdict"], "sensitive_confirmed")
            self.assertFalse(parsed["sensitivity"]["unfenced_negative_triggered"])

        # When source-level `d4_ring_unfenced_negative` itself triggers, `unfenced_negative_triggered` is True.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                stale_injections={
                    ("d4_ring_unfenced_negative", 1, 0): {"round_idx": 1, "flat_idx": 256, "stale_init": 5, "stale_trials": 1},
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
            self.assertEqual(report["verdict"], "sensitive_confirmed")
            self.assertTrue(report["sensitivity"]["unfenced_negative_triggered"])
            self.assertEqual(report["sensitivity"]["unfenced_negative_stale_init_sentinel_cells"], 5)
            self.assertIn("Source-level A21 negative `d4_ring_unfenced_negative` triggered", report["sensitivity"]["note"])
            md = judge.render_markdown(report)
            self.assertIn("`unfenced_negative_triggered` (`d4_ring_unfenced_negative`): `yes` (stale_init=5)", md)

    def test_insensitive_negative_control_when_all_zero_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
            self.assertEqual(report["verdict"], "insensitive_negative_control")
            self.assertNotEqual(report["verdict"], "sensitive_confirmed")
            self.assertIsNone(report["error_kind"])
            self.assertTrue(report["ok"])
            self.assertFalse(report["candidate_1709"])
            self.assertFalse(report["sensitivity"]["sensitivity_demonstrated"])
            self.assertFalse(report["sensitivity"]["can_discharge_or_narrow_a21_a22"])
            self.assertEqual(report["sensitivity"]["triggered_negative_controls"], [])
            self.assertIn("NOT sensitive", report["sensitivity"]["note"])
            self.assertIn("Cannot discharge or narrow A21 or A22", report["sensitivity"]["note"])

            md = judge.render_markdown(report)
            self.assertIn("`insensitive_negative_control`", md)
            self.assertIn("`sensitivity_demonstrated`: `no`", md)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--request-commit", "a" * 40])
            self.assertEqual(rc, 0)

    def test_positive_control_violation_flags_1709_candidate_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                stale_injections={
                    ("d4_ring_fenced_positive", 0, 1): {"round_idx": 0, "flat_idx": 512, "stale_init": 1, "stale_trials": 1},
                    ("d4_ring_unfenced_negative", 0, 1): {"round_idx": 0, "flat_idx": 512, "stale_init": 3, "stale_trials": 1},
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
            self.assertEqual(report["verdict"], "positive_control_violation")
            self.assertFalse(report["ok"])
            self.assertTrue(report["candidate_1709"])
            pos = next(t for t in report["tests"] if t["id"] == "d4_ring_fenced_positive")
            self.assertEqual(pos["observation"], "observed_reordering")
            self.assertTrue(pos["counterexample_observed"])
            self.assertFalse(pos["ok"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--request-commit", "a" * 40])
            self.assertEqual(rc, 1)

    def test_compile_error_and_runtime_error_verdicts(self):
        for status in ("compile_error", "runtime_error"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(
                    tmp,
                    status_override={"d4_ring_relaxed_both_negative": status},
                )
                report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
                self.assertEqual(report["verdict"], "error")
                self.assertEqual(report["error_kind"], status)
                self.assertFalse(report["ok"])
                t = next(e for e in report["tests"] if e["id"] == "d4_ring_relaxed_both_negative")
                self.assertEqual(t["observation"], status)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = judge.main([str(bundle), "--batch", str(BATCH_DIR)])
                self.assertEqual(rc, 1)

    def test_short_repeats_is_inconclusive_and_exits_1(self):
        cases = (
            ("fewer_runs", 5),
            ("meta_repeats_short", {"len_runs": 20, "meta_repeats": 10}),
            ("failed_repeat_inside_runs", {"len_runs": 20, "meta_repeats": 20, "fail_repeat": 7}),
        )
        for label, short_cfg in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(
                    tmp,
                    short_repeats_for={"d4_ring_unfenced_negative": short_cfg},
                )
                report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
                self.assertEqual(report["verdict"], "inconclusive")
                self.assertEqual(report["error_kind"], "short_repeats")
                self.assertFalse(report["ok"])
                t = next(e for e in report["tests"] if e["id"] == "d4_ring_unfenced_negative")
                self.assertEqual(t["observation"], "short_repeats")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = judge.main([str(bundle), "--batch", str(BATCH_DIR)])
                self.assertEqual(rc, 1)

    def test_untouched_sentinel_rejected_on_every_output_tensor(self):
        for tensor_name in ("topology", "config", "stats", "first_witness"):
            with self.subTest(tensor=tensor_name), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(
                    tmp,
                    sentinel_injections={("d4_ring_fenced_positive", 1, 0): tensor_name},
                )
                report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
                self.assertEqual(report["verdict"], "error")
                self.assertEqual(report["error_kind"], "sentinel_untouched")
                self.assertFalse(report["ok"])
                t = next(e for e in report["tests"] if e["id"] == "d4_ring_fenced_positive")
                self.assertEqual(t["observation"], "sentinel_untouched")
                self.assertTrue(t["sentinel_untouched"])
                self.assertTrue(any("untouched sentinel" in err for err in t["errors"]))

    def test_protocol_errors_other_mismatch_warmup_and_corrupt_witness(self):
        with tempfile.TemporaryDirectory() as tmp:
            b1 = _make_synthetic_bundle(
                Path(tmp) / "other",
                other_mismatch_injections={("d4_ring_unfenced_negative", 0, 1): 2},
            )
            r1 = judge.judge_bundle(BATCH_DIR, b1)
            self.assertEqual(r1["verdict"], "error")
            self.assertEqual(r1["error_kind"], "protocol_error")
            self.assertFalse(r1["ok"])

            b2 = _make_synthetic_bundle(
                Path(tmp) / "warmup",
                warmup_injections={("d4_ring_fenced_positive", 0, 0): 1},
            )
            r2 = judge.judge_bundle(BATCH_DIR, b2)
            self.assertEqual(r2["verdict"], "error")
            self.assertEqual(r2["error_kind"], "protocol_error")
            self.assertFalse(r2["ok"])

            b3 = _make_synthetic_bundle(
                Path(tmp) / "witness",
                stale_injections={
                    ("d4_ring_unfenced_negative", 0, 1): {"round_idx": 0, "flat_idx": 256, "stale_init": 1, "stale_trials": 1},
                },
                witness_override={
                    ("d4_ring_unfenced_negative", 0, 1): [0, 999, 0, 0, 256, 1, 2, 2],
                },
            )
            r3 = judge.judge_bundle(BATCH_DIR, b3)
            self.assertEqual(r3["verdict"], "error")
            self.assertEqual(r3["error_kind"], "protocol_error")
            self.assertFalse(r3["ok"])

    def test_bundle_errors_return_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            b_done = _make_synthetic_bundle(Path(tmp) / "no_done", omit_done=True)
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, b_done)

            b_plat = _make_synthetic_bundle(Path(tmp) / "no_plat", drop_platform_for=("d4_ring_fenced_positive",))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, b_plat)

            b_ver = _make_synthetic_bundle(Path(tmp) / "no_ver", drop_env_version="nvshmem_library")
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, b_ver)

            b_ok = _make_synthetic_bundle(Path(tmp) / "ok_commit", request_commit="a" * 40)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = judge.main([str(b_ok), "--batch", str(BATCH_DIR), "--request-commit", "b" * 40])
            self.assertEqual(rc, 2)

    def test_write_batch_roundtrip_matches_committed_batch_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main(["--write-batch", "--batch", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(
                (out_dir / "batch.json").read_text(),
                (BATCH_DIR / "batch.json").read_text(),
            )


if __name__ == "__main__":
    unittest.main()
