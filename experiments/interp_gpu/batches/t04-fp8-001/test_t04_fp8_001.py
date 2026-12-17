#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `t04-fp8-001` (Issue #1965).

No GPU, torch, triton, or triton_dist installation required.
"""
from collections import Counter, defaultdict
import contextlib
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
for p in (str(SCRIPTS), str(ROOT), str(BATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

SAMPLE_COMMIT = "a" * 40


def _all_e4m3fn_values():
    vals = set()
    for byte in range(256):
        sign = -1.0 if (byte & 0x80) else 1.0
        exp = (byte >> 3) & 0xF
        man = byte & 0x7
        if exp == 15 and man == 7:
            continue  # NaN
        if exp == 0:
            v = sign * (man / 8.0) * (2.0 ** -6)
        else:
            v = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.add(v)
    return vals


E4M3FN_EXACT = _all_e4m3fn_values()


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", _f32(x)))[0]
    hi, lo = bits >> 16, bits & 0xFFFF
    if lo > 0x8000 or (lo == 0x8000 and (hi & 1)):
        hi = (hi + 1) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", hi << 16))[0]


def _sample_env():
    return {
        "nodes": 1,
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "560.35.03",
        "gpus": [
            {"name": "NVIDIA H800 80GB HBM3", "sm": 90, "memory_mb": 81559},
            {"name": "NVIDIA H800 80GB HBM3", "sm": 90, "memory_mb": 81559},
        ],
        "versions": {
            "torch": "2.8.0+cu126",
            "triton": "3.7.1",
            "triton_dist": "0.1.0+git7908e4e",
            "nvshmem_library": "3.6.5",
            "nvshmem_bindings": "0.3.0",
        },
        "env": "triton-dist",
    }


def _write_tensor_blob(test_dir, rank, name, tensor):
    out_dir = test_dir / "out" / f"rank{rank}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = tensor.sha256()
    path = out_dir / f"{digest}.tensor"
    if not path.is_file():
        tensorfile.write(path, tensor)
    return digest


def _make_guard_tensor(guard_rows, num_groups, overwrite_rows=(), overwrite_val=0.0):
    buf = bytearray()
    ov_bytes = struct.pack("<f", overwrite_val)
    ov_set = set(overwrite_rows)
    for gr in range(guard_rows):
        for _ in range(num_groups):
            buf += ov_bytes if gr in ov_set else judge.GUARD_SENTINEL_BYTES
    return tensorfile.Tensor("fp32", (guard_rows, num_groups), bytes(buf))


def _build_bundle(
    root_dir,
    *,
    request_commit=SAMPLE_COMMIT,
    overrides=None,
    statuses=None,
    env_override=None,
    omit_done=False,
    omit_platform_for=None,
    platform_error_for=None,
):
    """Build a complete protocol-1 result bundle for `t04-fp8-001`.

    `overrides` maps `(test_id, rep_idx, rank, output_name)` -> `Tensor`.
    `statuses` maps `test_id` -> status string (default `"ok"`).
    """
    overrides = overrides or {}
    statuses = statuses or {}
    batch = judge.build_batch_spec()
    bundle_dir = Path(root_dir) / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    env_info = _sample_env() if env_override is None else env_override
    (bundle_dir / "env.json").write_text(json.dumps(env_info, indent=2) + "\n")

    manifest_tests = {}
    for test in batch["tests"]:
        tid = test["id"]
        status = statuses.get(tid, "ok")
        manifest_tests[tid] = status
        test_dir = bundle_dir / tid
        test_dir.mkdir(parents=True, exist_ok=True)

        if status == "skipped_env":
            meta = {"status": "skipped_env", "reasons": ["env mismatch"]}
        elif status != "ok":
            meta = {
                "status": status,
                "ranks": test["ranks"],
                "launcher": test["launcher"],
                "repeats": test["repeats"],
                "runs": [],
                "distinct": {},
                "inputs": {
                    spec["name"]: {
                        "expected_sha256": spec["sha256"],
                        "sha256": spec["sha256"],
                        "match": True,
                    }
                    for spec in test["inputs"]
                },
                "platform": platform_record(test),
            }
        else:
            exp = judge.expected_outputs(test)
            runs = []
            seen = defaultdict(Counter)
            for rep_idx in range(test["repeats"]):
                out_map = {}
                for rank in range(test["ranks"]):
                    for spec in test["outputs"]:
                        name = spec["name"]
                        tensor = overrides.get((tid, rep_idx, rank, name), exp[rank][name])
                        digest = _write_tensor_blob(test_dir, rank, name, tensor)
                        key = f"rank{rank}/{name}"
                        out_map[key] = digest
                        seen[key][digest] += 1
                runs.append({
                    "status": "ok",
                    "exit_code": 0,
                    "rank_status": ["ok"] * test["ranks"],
                    "wall_time_s": 0.1,
                    "outputs": out_map,
                })
            meta = {
                "status": "ok",
                "ranks": test["ranks"],
                "launcher": test["launcher"],
                "repeats": test["repeats"],
                "inputs": {
                    spec["name"]: {
                        "expected_sha256": spec["sha256"],
                        "sha256": spec["sha256"],
                        "match": True,
                    }
                    for spec in test["inputs"]
                },
                "runs": runs,
                "distinct": {k: dict(v) for k, v in seen.items()},
                "wall_time_s": 0.3,
                "platform": platform_record(test),
            }
        if omit_platform_for and tid in omit_platform_for:
            meta.pop("platform", None)
        if platform_error_for and tid in platform_error_for:
            meta["platform_error"] = "platform evidence unavailable or incomplete"
        (test_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "batch_id": judge.BATCH_ID,
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "started": "2026-12-17T00:00:00Z",
        "finished": "2026-12-17T00:01:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not omit_done:
        (bundle_dir / "DONE").write_text("")
    return bundle_dir


# ---- Minimal CPU fake torch/triton/triton_dist for harness execution tests ----

class _Buf:
    """Flat contiguous storage supporting leading-row slices (for guard-region tests)."""

    def __init__(self, flat, shape, dtype, device="cuda:0", offset=0):
        self._flat = flat
        self._offset = offset
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def data_ptr(self):
        return id(self._flat) + self._offset * 4

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def _size_of(self, shape):
        n = 1
        for d in shape:
            n *= d
        return n

    def _get_vals(self):
        return self._flat[self._offset:self._offset + self.numel()]

    def to(self, dtype):
        vals = self._get_vals()
        if dtype == "fp32":
            out = [_f32(float(v)) for v in vals]
        elif dtype == "bf16":
            out = [_bf16(float(v)) for v in vals]
        elif dtype == "fp8e4m3fn":
            out = [float(v) for v in vals]
        elif dtype in ("int32", "int64", "int8"):
            out = [int(v) for v in vals]
        else:
            out = list(vals)
        return _Buf(out, self.shape, dtype, self.device)

    def zero_(self):
        for i in range(self.numel()):
            self._flat[self._offset + i] = 0 if self.dtype in ("int8", "int32", "int64") else 0.0
        return self

    def copy_(self, other):
        src = other._get_vals()
        assert len(src) == self.numel(), f"copy_ size mismatch {len(src)} != {self.numel()}"
        for i, v in enumerate(src):
            self._flat[self._offset + i] = v
        return self

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        total = self.numel()
        if -1 in shape:
            known = 1
            for d in shape:
                if d != -1:
                    known *= d
            shape = tuple(total // known if d == -1 else d for d in shape)
        assert self._size_of(shape) == total
        return _Buf(self._flat, shape, self.dtype, self.device, self._offset)

    reshape = view

    def flatten(self):
        return self.view(self.numel())

    def squeeze(self, dim=-1):
        d = dim if dim >= 0 else len(self.shape) + dim
        assert self.shape[d] == 1
        return self.view(self.shape[:d] + self.shape[d + 1:])

    def unsqueeze(self, dim=-1):
        d = dim if dim >= 0 else len(self.shape) + 1 + dim
        return self.view(self.shape[:d] + (1,) + self.shape[d:])

    def item(self):
        assert self.numel() == 1
        return self._flat[self._offset]

    def tolist(self):
        vals = self._get_vals()
        if len(self.shape) == 1:
            return list(vals)
        rows, cols = self.shape
        return [vals[r * cols:(r + 1) * cols] for r in range(rows)]

    def abs(self):
        return _Buf([abs(v) for v in self._get_vals()], self.shape, self.dtype, self.device)

    def amax(self, dim=-1, keepdim=False):
        assert dim == -1 and len(self.shape) == 3
        a, b, c = self.shape
        vals = self._get_vals()
        out = [max(vals[(i * b + j) * c:(i * b + j + 1) * c]) for i in range(a) for j in range(b)]
        new_shape = (a, b, 1) if keepdim else (a, b)
        return _Buf(out, new_shape, self.dtype, self.device)

    def sum(self, dim=1):
        assert dim == 1 and len(self.shape) == 2
        r, c = self.shape
        vals = self._get_vals()
        return _Buf([sum(vals[i * c:(i + 1) * c]) for i in range(r)], (r,), self.dtype, self.device)

    def repeat_interleave(self, repeats, dim=1):
        assert dim == 1 and len(self.shape) == 2
        r, c = self.shape
        vals = self._get_vals()
        out = []
        for i in range(r):
            for j in range(c):
                out.extend([vals[i * c + j]] * repeats)
        return _Buf(out, (r, c * repeats), self.dtype, self.device)

    def _bcast_op(self, other, fn):
        if not isinstance(other, _Buf):
            return _Buf([fn(v, other) for v in self._get_vals()], self.shape, self.dtype, self.device)
        s1, s2 = self.shape, other.shape
        ndim = max(len(s1), len(s2))
        p1 = (1,) * (ndim - len(s1)) + s1
        p2 = (1,) * (ndim - len(s2)) + s2
        out_shape = tuple(max(a, b) for a, b in zip(p1, p2))
        v1, v2 = self._get_vals(), other._get_vals()

        def strides(sh):
            st = [1] * len(sh)
            for k in range(len(sh) - 2, -1, -1):
                st[k] = st[k + 1] * sh[k + 1]
            return st

        st1, st2 = strides(p1), strides(p2)
        total = self._size_of(out_shape)
        out = []
        for idx in range(total):
            rem = idx
            i1 = i2 = 0
            for k in range(ndim - 1, -1, -1):
                coord = rem % out_shape[k]
                rem //= out_shape[k]
                if p1[k] > 1:
                    i1 += coord * st1[k]
                if p2[k] > 1:
                    i2 += coord * st2[k]
            out.append(fn(v1[i1], v2[i2]))
        return _Buf(out, out_shape, self.dtype, self.device)

    def __add__(self, other):
        return self._bcast_op(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._bcast_op(other, lambda a, b: a - b)

    def __mul__(self, other):
        return self._bcast_op(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._bcast_op(other, lambda a, b: b * a)

    def __truediv__(self, other):
        return self._bcast_op(other, lambda a, b: a / b)

    def __mod__(self, other):
        return self._bcast_op(other, lambda a, b: a % b)

    def __eq__(self, other):
        return self._bcast_op(other, lambda a, b: a == b)

    def __getitem__(self, key):
        if isinstance(key, int):
            stride = self.numel() // self.shape[0]
            return _Buf(self._flat, self.shape[1:], self.dtype, self.device, self._offset + key * stride)
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            assert step == 1
            stride = self.numel() // self.shape[0]
            new_shape = (stop - start,) + self.shape[1:]
            return _Buf(self._flat, new_shape, self.dtype, self.device, self._offset + start * stride)
        if isinstance(key, _Buf):
            # Fancy indexing: self[idx_buf] on 1D self
            assert len(self.shape) == 1
            src = self._get_vals()
            return _Buf([src[int(i)] for i in key._get_vals()], key.shape, self.dtype, self.device)
        if isinstance(key, tuple):
            # Handle [:, None], [None, :], [:, ::step], [:, :k], [s:e, :]
            if len(key) == 2 and key[1] is None and isinstance(key[0], slice) and key[0] == slice(None):
                return self.view(self.shape[0], 1)
            if len(key) == 2 and key[0] is None and isinstance(key[1], slice) and key[1] == slice(None):
                return self.view(1, self.shape[0])
            if len(key) == 2 and isinstance(key[0], slice) and isinstance(key[1], slice):
                r_start, r_stop, r_step = key[0].indices(self.shape[0])
                c_start, c_stop, c_step = key[1].indices(self.shape[1])
                rows, cols = self.shape
                if r_step == 1 and c_start == 0 and c_stop == cols and c_step == 1:
                    return _Buf(
                        self._flat, (r_stop - r_start, cols), self.dtype, self.device,
                        self._offset + r_start * cols,
                    )
                src = self._get_vals()
                out = []
                r_cnt = 0
                c_cnt = 0
                for r in range(r_start, r_stop, r_step):
                    r_cnt += 1
                    c_cnt = 0
                    for c in range(c_start, c_stop, c_step):
                        c_cnt += 1
                        out.append(src[r * cols + c])
                return _Buf(out, (r_cnt, c_cnt), self.dtype, self.device)
        raise NotImplementedError(f"unsupported __getitem__ key: {key!r}")

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            assert step == 1
            vals = value._get_vals()
            assert len(vals) == stop - start
            for i, v in enumerate(vals):
                self._flat[self._offset + start + i] = v
            return
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], slice) and isinstance(key[1], slice):
            r_start, r_stop, r_step = key[0].indices(self.shape[0])
            c_start, c_stop, c_step = key[1].indices(self.shape[1])
            _, cols = self.shape
            vals = value._get_vals()
            idx = 0
            for r in range(r_start, r_stop, r_step):
                for c in range(c_start, c_stop, c_step):
                    self._flat[self._offset + r * cols + c] = vals[idx]
                    idx += 1
            return
        raise NotImplementedError(f"unsupported __setitem__ key: {key!r}")


def _make_fake_torch(device_idx=0):
    mod = types.ModuleType("torch")
    mod.int8 = "int8"
    mod.int32 = "int32"
    mod.int64 = "int64"
    mod.float32 = "fp32"
    mod.bfloat16 = "bf16"
    mod.float8_e4m3fn = "fp8e4m3fn"
    mod.finfo = lambda dt: types.SimpleNamespace(max=448.0)
    mod.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        current_device=lambda: device_idx,
        current_stream=lambda: "stream0",
    )

    def _shape_norm(shape):
        return (shape,) if isinstance(shape, int) else tuple(shape)

    def _size(shape):
        n = 1
        for d in shape:
            n *= d
        return n

    def tensor(val, dtype=None, device=None):
        if isinstance(val, (int, float)):
            return _Buf([val], (), dtype or "fp32", device or f"cuda:{device_idx}")
        if isinstance(val, (list, tuple)):
            return _Buf(list(val), (len(val),), dtype or "fp32", device or f"cuda:{device_idx}")
        raise TypeError(val)

    def arange(*args, dtype="int64", device=None):
        if len(args) == 1:
            seq = list(range(args[0]))
        else:
            seq = list(range(args[0], args[1]))
        return _Buf(seq, (len(seq),), dtype, device or f"cuda:{device_idx}")

    def full(shape, fill_value, dtype="fp32", device=None):
        sh = _shape_norm(shape)
        return _Buf([fill_value] * _size(sh), sh, dtype, device or f"cuda:{device_idx}")

    def zeros(shape, dtype="fp32", device=None):
        sh = _shape_norm(shape)
        z = 0 if dtype in ("int8", "int32", "int64") else 0.0
        return _Buf([z] * _size(sh), sh, dtype, device or f"cuda:{device_idx}")

    def empty(shape, dtype="fp32", device=None):
        return zeros(shape, dtype=dtype, device=device)

    def where(cond, a, b):
        cv = cond._get_vals()
        av = a.item() if a.numel() == 1 else a._get_vals()
        bv = b.item() if b.numel() == 1 else b._get_vals()
        out = [av if c else bv for c in cv] if isinstance(av, (int, float)) else [
            av[i] if cv[i] else bv[i] for i in range(len(cv))
        ]
        return _Buf(out, cond.shape, a.dtype, cond.device)

    def argsort(buf, stable=True):
        vals = buf._get_vals()
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        return _Buf(order, buf.shape, "int64", buf.device)

    def div(buf, denom, rounding_mode="floor"):
        return _Buf([int(v) // int(denom) for v in buf._get_vals()], buf.shape, buf.dtype, buf.device)

    def index_select(buf, dim=0, index=None):
        assert dim == 0
        cols = buf.shape[1]
        src = buf._get_vals()
        out = []
        for idx in index._get_vals():
            i = int(idx)
            out.extend(src[i * cols:(i + 1) * cols])
        return _Buf(out, (index.numel(), cols), buf.dtype, buf.device)

    def bincount(buf, minlength=0):
        vals = [int(v) for v in buf._get_vals()]
        size = max(minlength, (max(vals) + 1) if vals else 0)
        counts = [0] * size
        for v in vals:
            counts[v] += 1
        return _Buf(counts, (size,), "int64", buf.device)

    def cumsum(buf, dim=0, out=None):
        vals = buf._get_vals()
        acc = 0
        res = []
        for v in vals:
            acc += v
            res.append(acc)
        t = _Buf(res, buf.shape, buf.dtype, buf.device)
        if out is not None:
            out.copy_(t)
            return out
        return t

    def cat(parts, dim=0):
        assert dim == 0
        out = []
        rows = 0
        for p in parts:
            out.extend(p._get_vals())
            rows += p.shape[0]
        tail = parts[0].shape[1:]
        return _Buf(out, (rows,) + tail, parts[0].dtype, parts[0].device)

    mod.tensor = tensor
    mod.arange = arange
    mod.full = full
    mod.zeros = zeros
    mod.empty = empty
    mod.where = where
    mod.argsort = argsort
    mod.div = div
    mod.index_select = index_select
    mod.bincount = bincount
    mod.cumsum = cumsum
    mod.cat = cat
    mod.concat = cat
    return mod


class TestT04Fp8001(unittest.TestCase):
    def test_batch_json_matches_builder_and_passes_gpurun(self):
        expected = judge.build_batch_spec()
        actual = gpurun_run.load_batch(BATCH_DIR)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["protocol"], 1)
        self.assertEqual(actual["batch_id"], "t04-fp8-001")
        self.assertEqual(actual["mode"], "dist")
        self.assertIsNone(actual["supersedes"])
        self.assertEqual(actual["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual(actual["timeout_s"], 600)

        ids = [t["id"] for t in actual["tests"]]
        self.assertEqual(
            ids,
            [
                "t04_fp8/fixed/normal",
                "t04_fp8/fixed/boundary",
                "t04_fp8/original/normal",
                "t04_fp8/original/boundary",
            ],
        )
        for test in actual["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["repeats"], 3)
            self.assertEqual(test["launcher"], "triton-dist")
            self.assertEqual(test["timeout_s"], 300)
            self.assertTrue(test["launch"]["online_quant_fp8"])
            self.assertEqual(test["launch"]["N"] % 512, 0)
            self.assertEqual(test["launch"]["guard_rows"], 16)
            m_rows = test["launch"]["M"] * test["launch"]["topk"]
            if test["launch"]["case"] == "normal":
                self.assertEqual(m_rows % 16, 0)
            else:
                self.assertNotEqual(m_rows % 16, 0)

    def test_pinned_source_hashes_verify_and_reject_tamper(self):
        harness.verify_pinned_file(harness.T04_ORIG_PATH, harness.T04_ORIG_SHA256, "T04 original")
        harness.verify_pinned_file(harness.T04_FIXED_PATH, harness.T04_FIXED_SHA256, "T04 fixed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.T04_FIXED_PATH, "0" * 64, "T04 fixed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.T04_ORIG_PATH, "0" * 64, "T04 original")

    def test_exact_fp8_input_encoding_roundtrips_bit_for_bit(self):
        """Every group in every test has exact power-of-two scale and exact E4M3FN round trip."""
        batch = judge.build_batch_spec()
        inv448 = _f32(1.0 / 448.0)
        for test in batch["tests"][:2]:  # normal and boundary geometries
            exp = judge.expected_outputs(test)
            n = test["launch"]["N"]
            max_m = test["launch"]["M"] * test["launch"]["topk"]
            num_groups = n // harness.FP8_GSIZE
            for r in range(2):
                bf16_vals, _ = interp_compare.decode(exp[r]["combined"])
                scale_vals, _ = interp_compare.decode(exp[r]["quant_scales"])
                self.assertEqual(len(bf16_vals), max_m * n)
                self.assertEqual(len(scale_vals), max_m * num_groups)
                for row in range(max_m):
                    for g in range(num_groups):
                        grp = bf16_vals[row * n + g * 128:row * n + (g + 1) * 128]
                        expected_scale = scale_vals[row * num_groups + g]
                        self.assertIn(expected_scale, harness.GROUP_SCALES)
                        computed_scale = _f32(_f32(max(abs(v) for v in grp)) * inv448)
                        self.assertEqual(computed_scale, expected_scale)
                        for v in grp:
                            self.assertNotEqual(v, 0.0)
                            q = _f32(v) / computed_scale
                            self.assertIn(q, E4M3FN_EXACT)
                            deq = _bf16(_f32(q) * computed_scale)
                            self.assertEqual(deq, v)

    def test_harness_executes_fixed_and_original_with_guard_region(self):
        """Run `harness.run` on CPU mocks for fixed/boundary and original/boundary."""
        batch = judge.build_batch_spec()
        for tid in ("t04_fp8/fixed/boundary", "t04_fp8/original/boundary"):
            test = next(t for t in batch["tests"] if t["id"] == tid)
            variant = test["launch"]["variant"]
            exp_all = judge.expected_outputs(test)
            inputs_raw = judge._regenerate_inputs(test)
            code_vals, _ = interp_compare.decode(inputs_raw["token_codes"])
            idx_vals, _ = interp_compare.decode(inputs_raw["exp_indices"])

            fake_torch = _make_fake_torch(device_idx=0)
            fake_triton = types.ModuleType("triton")
            fake_triton.cdiv = lambda a, b: (a + b - 1) // b

            with tempfile.TemporaryDirectory() as tmp:
                utils_file = Path(tmp) / "utils.py"
                utils_file.write_bytes(b"pinned-utils-stub")
                utils_sha = harness.sha256(utils_file.read_bytes()).hexdigest()

                fake_td = types.ModuleType("triton_dist")
                fake_utils = types.ModuleType("triton_dist.utils")
                fake_utils.__file__ = str(utils_file)
                fake_utils.NVSHMEM_SIGNAL_DTYPE = "int64"
                group = types.SimpleNamespace(rank=lambda: 0, size=lambda: 2)
                fake_utils.initialize_distributed = lambda: group
                fake_utils.finalize_distributed = mock.MagicMock()
                fake_utils.nvshmem_barrier_all_on_stream = mock.MagicMock()
                fake_utils.nvshmem_create_tensor = lambda sh, dt: fake_torch.zeros(sh, dtype=dt)
                fake_utils.nvshmem_free_tensor_sync = mock.MagicMock()
                fake_td.utils = fake_utils

                quant_calls = []
                a2a_calls = []

                class _FakeQuantKernel:
                    def __getitem__(self, grid):
                        def launch(q_out, out_scale, tensor_in, m, n):
                            quant_calls.append((grid, m, n))
                            num_groups = n // 128
                            # Write exact scales into out_scale[0..m-1]
                            in_vals = tensor_in._get_vals()
                            for row in range(m):
                                for grp in range(num_groups):
                                    chunk = in_vals[row * n + grp * 128:row * n + (grp + 1) * 128]
                                    s = _f32(_f32(max(abs(v) for v in chunk)) * _f32(1.0 / 448.0))
                                    out_scale._flat[out_scale._offset + row * num_groups + grp] = s
                            # Simulate original K8 lacking `off_m[:, None] < m` in `scale_mask`:
                            # writes 0.0 into backing rows m .. cdiv(m, 16)*16 - 1!
                            if variant == "original":
                                padded_m = grid[0] * 16
                                for row in range(m, padded_m):
                                    for grp in range(num_groups):
                                        out_scale._flat[out_scale._offset + row * num_groups + grp] = 0.0
                        return launch

                class _FakeA2AKernel:
                    def __getitem__(self, grid):
                        def launch(*args, **kwargs):
                            a2a_calls.append((grid, kwargs["MODE"], kwargs["ONLINE_QUANT_FP8"]))
                            if kwargs["MODE"] == 0:
                                split_recv = args[6]
                                act_pos = kwargs["act_pos"]
                                g_exp = kwargs["NUM_TOT_EXPERTS"]
                                hdr = interp_compare.decode(exp_all[0]["dispatch_splits"])[0]
                                st = act_pos * (g_exp + 2)
                                for i, val in enumerate(hdr):
                                    split_recv._flat[split_recv._offset + st + i] = val
                            else:
                                send_buf = args[2]
                                ref_vals = interp_compare.decode(exp_all[0]["combined"])[0]
                                for i, val in enumerate(ref_vals):
                                    send_buf._flat[send_buf._offset + i] = val
                        return launch

                fake_t04_mod = types.SimpleNamespace(
                    splits_to_cumsum=lambda sp: fake_torch.cat(
                        [fake_torch.zeros((1,), dtype="int32"), fake_torch.cumsum(sp, 0)]
                    ),
                    calc_gather_index=lambda exp_idx, r0, r1: fake_torch.div(
                        fake_torch.argsort(exp_idx.flatten(), stable=True),
                        test["launch"]["topk"],
                    ).to("int32"),
                    _quant_kernel=_FakeQuantKernel(),
                    dequant_fp8_bf16=lambda q_in, s_in: (
                        _Buf(
                            list(interp_compare.decode(exp_all[0]["quant_dequant"])[0]),
                            (q_in.shape[0], q_in.shape[1] * 2),
                            "bf16",
                        )
                        if q_in.shape[0] == test["launch"]["M"] * test["launch"]["topk"]
                        else fake_torch.zeros((q_in.shape[0], q_in.shape[1] * 2), dtype="bf16")
                    ),
                    all_to_all_kernel=_FakeA2AKernel(),
                )

                inputs_buf = {
                    "token_codes": _Buf(list(code_vals), test["inputs"][0]["shape"], "int8"),
                    "exp_indices": _Buf(list(idx_vals), test["inputs"][1]["shape"], "int32"),
                }
                outputs_buf = {
                    spec["name"]: fake_torch.zeros(spec["shape"], dtype=spec["dtype"])
                    for spec in test["outputs"]
                }

                env_vars = {
                    "RANK": "0",
                    "WORLD_SIZE": "2",
                    "LOCAL_RANK": "0",
                    "LOCAL_WORLD_SIZE": "2",
                }
                with mock.patch.dict(sys.modules, {
                    "torch": fake_torch,
                    "triton": fake_triton,
                    "triton_dist": fake_td,
                    "triton_dist.utils": fake_utils,
                }), mock.patch.dict(os.environ, env_vars), \
                        mock.patch.object(harness, "UTILS_SHA256", utils_sha), \
                        mock.patch.object(harness, "load_pinned_module", return_value=fake_t04_mod) as load_mock:
                    harness.run(0, 2, inputs_buf, outputs_buf, test["launch"])

                load_mock.assert_called_once()
                self.assertEqual(quant_calls, [((2,), 18, 512)])
                self.assertEqual(len(a2a_calls), 6)  # 3 rounds * (dispatch + combine)
                self.assertTrue(all(c[2] is True for c in a2a_calls))
                self.assertEqual(outputs_buf["topology"]._get_vals(), [0, 2, 2, 1, 0, 0])
                self.assertEqual(
                    outputs_buf["pytorch_ref"]._get_vals(),
                    list(interp_compare.decode(exp_all[0]["pytorch_ref"])[0]),
                )
                guard_vals = outputs_buf["quant_scale_guard"]._get_vals()
                if variant == "fixed":
                    self.assertTrue(all(v == harness.GUARD_SENTINEL_F32 for v in guard_vals))
                else:
                    # 14 tail rows (56 cells) overwritten to 0.0; trailing 2 rows (8 cells) still 999.0
                    self.assertEqual(guard_vals[:56], [0.0] * 56)
                    self.assertEqual(guard_vals[56:], [harness.GUARD_SENTINEL_F32] * 8)

    def test_harness_rejects_invalid_launch_parameters(self):
        with self.assertRaisesRegex(ValueError, "ranks=2"):
            harness.run(0, 4, {}, {}, {"tutorial": "04", "variant": "fixed", "online_quant_fp8": True})
        with self.assertRaisesRegex(ValueError, "online_quant_fp8=True"):
            harness.run(0, 2, {}, {}, {"tutorial": "04", "variant": "fixed", "online_quant_fp8": False})
        with self.assertRaisesRegex(ValueError, "unsupported variant"):
            harness.run(0, 2, {}, {}, {"tutorial": "04", "variant": "other", "online_quant_fp8": True})
        with self.assertRaisesRegex(ValueError, "invalid T04 FP8 geometry"):
            harness.run(
                0, 2, {}, {},
                {"tutorial": "04", "variant": "fixed", "online_quant_fp8": True,
                 "M": 8, "N": 128, "G": 4, "topk": 2, "rounds": 3, "guard_rows": 16},
            )

    def test_judge_all_pass_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["passed"])
            self.assertTrue(report["repaired_passed"])
            self.assertEqual(report["summary"]["fixed"]["verdict"], "pass")
            self.assertEqual(report["summary"]["original"]["verdict"], "pass")
            for entry in report["tests"]:
                self.assertEqual(entry["verdict"], "pass")
                self.assertEqual(entry["classes"], [])
                for obs in entry["guard_observations"].values():
                    self.assertEqual(obs["observation"], "unchanged")
                    self.assertEqual(obs["changed_elements"], 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn("t04-fp8-001", buf.getvalue())

    def test_judge_records_original_boundary_oob_control_without_crashing(self):
        """Realistic H800 outcome: fixed/* pass; original/boundary overwrites guard rows 0..13 with 0.0."""
        overrides = {}
        oob_guard = _make_guard_tensor(16, 4, overwrite_rows=range(14), overwrite_val=0.0)
        for rep in range(3):
            for rank in range(2):
                overrides[("t04_fp8/original/boundary", rep, rank, "quant_scale_guard")] = oob_guard
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp, overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["repaired_passed"])
            self.assertFalse(report["passed"])
            by_id = {e["id"]: e for e in report["tests"]}
            self.assertEqual(by_id["t04_fp8/fixed/normal"]["verdict"], "pass")
            self.assertEqual(by_id["t04_fp8/fixed/boundary"]["verdict"], "pass")
            self.assertEqual(by_id["t04_fp8/original/normal"]["verdict"], "pass")

            orig_b = by_id["t04_fp8/original/boundary"]
            self.assertEqual(orig_b["verdict"], "mismatch")
            self.assertEqual(orig_b["classes"], ["guard_overwritten"])
            obs0 = orig_b["guard_observations"]["rank0/quant_scale_guard"]
            self.assertEqual(obs0["observation"], "overwritten_as_modeled")
            self.assertEqual(obs0["changed_elements"], 56)
            self.assertEqual(obs0["changed_rows"], list(range(14)))
            self.assertEqual(obs0["expected_oob_rows"], 14)
            self.assertEqual(obs0["first_changed_out_scale_index"], 72)
            self.assertTrue(obs0["overwritten_all_zero"])

    def test_fixed_boundary_guard_overwrite_fails(self):
        """Strict guard-region integrity check: ANY guard write on fixed/boundary MUST fail."""
        bad_guard_bytes = bytearray(judge.GUARD_SENTINEL_BYTES * (16 * 4))
        bad_guard_bytes[0:4] = struct.pack("<f", 0.0)  # clobber out_scale[m * 4]
        bad_guard = tensorfile.Tensor("fp32", (16, 4), bytes(bad_guard_bytes))
        overrides = {
            ("t04_fp8/fixed/boundary", rep, 0, "quant_scale_guard"): bad_guard
            for rep in range(3)
        }
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp, overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["repaired_passed"])
            self.assertFalse(report["passed"])
            by_id = {e["id"]: e for e in report["tests"]}
            fb = by_id["t04_fp8/fixed/boundary"]
            self.assertEqual(fb["verdict"], "mismatch")
            self.assertIn("guard_overwritten", fb["classes"])
            self.assertEqual(fb["guard_observations"]["rank0/quant_scale_guard"]["changed_elements"], 1)
            self.assertEqual(fb["guard_observations"]["rank0/quant_scale_guard"]["first_changed_out_scale_index"], 72)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 1)

    def test_unfilled_sentinel_guard_fails_even_on_original_boundary(self):
        unfilled = tensorfile.filled("fp32", (16, 4), "0x7fc0dead")
        overrides = {
            ("t04_fp8/original/boundary", rep, 0, "quant_scale_guard"): unfilled
            for rep in range(3)
        }
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp, overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            by_id = {e["id"]: e for e in report["tests"]}
            self.assertIn("sentinel", by_id["t04_fp8/original/boundary"]["classes"])

    def test_pytorch_ref_and_value_mismatch_fail(self):
        batch = judge.build_batch_spec()
        test = next(t for t in batch["tests"] if t["id"] == "t04_fp8/fixed/normal")
        exp = judge.expected_outputs(test)
        corrupted = bytearray(exp[0]["combined"].data)
        corrupted[0] ^= 0x01  # 1-bit flip in BF16 output
        bad_combined = tensorfile.Tensor("bf16", exp[0]["combined"].shape, bytes(corrupted))
        overrides = {("t04_fp8/fixed/normal", rep, 0, "combined"): bad_combined for rep in range(3)}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp, overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["repaired_passed"])
            fn = next(e for e in report["tests"] if e["id"] == "t04_fp8/fixed/normal")
            self.assertEqual(fn["verdict"], "mismatch")
            self.assertIn("pytorch_ref_mismatch", fn["classes"])
            self.assertIn("value_mismatch", fn["classes"])

    def test_flaky_repeat_fails(self):
        batch = judge.build_batch_spec()
        test = next(t for t in batch["tests"] if t["id"] == "t04_fp8/fixed/normal")
        exp = judge.expected_outputs(test)
        corrupted = bytearray(exp[0]["combined"].data)
        corrupted[0] ^= 0x01
        bad_combined = tensorfile.Tensor("bf16", exp[0]["combined"].shape, bytes(corrupted))
        overrides = {("t04_fp8/fixed/normal", 2, 0, "combined"): bad_combined}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp, overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            fn = next(e for e in report["tests"] if e["id"] == "t04_fp8/fixed/normal")
            self.assertIn("flaky", fn["classes"])

    def test_timeout_recorded_cleanly_as_liveness_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_bundle(tmp, statuses={"t04_fp8/original/normal": "timeout"})
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["repaired_passed"])
            self.assertFalse(report["passed"])
            on = next(e for e in report["tests"] if e["id"] == "t04_fp8/original/normal")
            self.assertEqual(on["gpu_status"], "timeout")
            self.assertEqual(on["verdict"], "mismatch")
            self.assertEqual(on["classes"], ["liveness"])

    def test_dl03_platform_and_bundle_errors_return_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            b1 = _build_bundle(Path(tmp) / "no_plat", omit_platform_for={"t04_fp8/fixed/normal"})
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(b1), "--batch", str(BATCH_DIR)]), 2)

            b2 = _build_bundle(Path(tmp) / "plat_err", platform_error_for={"t04_fp8/fixed/boundary"})
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(b2), "--batch", str(BATCH_DIR)]), 2)

            b3 = _build_bundle(Path(tmp) / "no_done", omit_done=True)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(b3), "--batch", str(BATCH_DIR)]), 2)

            b4 = _build_bundle(Path(tmp) / "bad_gpu", env_override={
                **_sample_env(),
                "gpus": [
                    {"name": "NVIDIA A100 80GB", "sm": 80, "memory_mb": 81559},
                    {"name": "NVIDIA A100 80GB", "sm": 80, "memory_mb": 81559},
                ],
            })
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(b4), "--batch", str(BATCH_DIR)]), 2)

            b5 = _build_bundle(Path(tmp) / "ok_bundle")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    judge.main([str(b5), "--batch", str(BATCH_DIR), "--request-commit", "b" * 40]),
                    2,
                )


if __name__ == "__main__":
    unittest.main()
