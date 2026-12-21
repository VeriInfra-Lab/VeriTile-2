"""CPU-only unit tests for the S8.3 / #2289 TileLang and TileScale litmus suite (Refs #281)."""
import ast
from collections import Counter
import contextlib
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import (  # noqa: E402
    harness,
    judge,
    table,
    tilelang_kernels,
    tilescale_kernels,
)
from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402

SHA = "a" * 40
TL_BATCH = ROOT / "experiments/interp_gpu/batches/litmus-tilelang-001"
TS_BATCH = ROOT / "experiments/interp_gpu/batches/litmus-tilescale-001"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _pack_i32(values) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def _make_fake_tilelang_language():
    """Minimal mock `tilelang.language` object whose `@T.prim_func` records decorated functions."""
    T = MagicMock()
    T.prim_func.side_effect = lambda fn: fn
    return T


def _build_compare_bundle(
    bundle_dir: Path,
    commit: str = SHA,
    overrides: dict | None = None,
    env_override: dict | None = None,
) -> None:
    """Synthesize a valid Protocol-1 `litmus-tilelang-001` result bundle (no GPU)."""
    overrides = overrides or {}
    batch = gpurun_run.load_batch(TL_BATCH)
    rows = table.load_frontend_table("tilelang")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "DONE").write_text("", encoding="utf-8")

    env_doc = {
        "gpus": [{"name": "H800", "sm": 90}],
        "nodes": 1,
        "cuda": "12.6",
        "driver": "550.90",
        "python": "3.11.9",
        "os": "Ubuntu 22.04",
        "kernel": "6.8.0",
        "versions": {
            "torch": "2.5.1",
            "triton": None,
            "triton_dist": None,
            "tilelang": "0.1.6+git35850c0",
            "nvshmem_library": None,
            "nvshmem_bindings": None,
        },
    }
    if env_override:
        env_doc.update(env_override)
    _write_json(bundle_dir / "env.json", env_doc)

    tests_status = {}
    for test in batch["tests"]:
        row_id = test["id"]
        row = rows[row_id]
        trials = test["launch"]["trials"]
        width = row.output_width
        if row_id in overrides:
            trial_vecs = overrides[row_id]
        elif row.classification == "drf":
            allowed_val = next(iter(sorted(row.allowed)))
            trial_vecs = [allowed_val] * trials
        else:
            # UB row: populate mixed legal/stale outcomes to verify histogram recording.
            zero_vec = (0,) * width
            alt_vec = tuple(range(10, 10 + width))
            trial_vecs = [zero_vec if i % 2 == 0 else alt_vec for i in range(trials)]

        flat = [v for vec in trial_vecs for v in vec]
        out_tensor = tensorfile.Tensor("int32", (trials, width), _pack_i32(flat))
        cnt_tensor = tensorfile.Tensor("int32", (2,), _pack_i32([trials, width]))
        case_dir = bundle_dir / row_id
        (case_dir / "out").mkdir(parents=True, exist_ok=True)
        out_sha = tensorfile.write(case_dir / "out/outcomes.tensor", out_tensor)
        cnt_sha = tensorfile.write(case_dir / "out/meta_counts.tensor", cnt_tensor)

        meta = {
            "status": "ok",
            "repeats": 1,
            "inputs": {},
            "outputs": {
                "out/outcomes.tensor": out_sha,
                "out/meta_counts.tensor": cnt_sha,
            },
            "wall_time_s": 0.1,
            "platform": {
                "devices": [0],
                "cudaDevP2PAttrNativeAtomicSupported": {},
                "nvlink": {},
                "nvshmem_transport": None,
            },
        }
        _write_json(case_dir / "meta.json", meta)
        tests_status[row_id] = "ok"

    _write_json(
        bundle_dir / "manifest.json",
        {
            "protocol": 1,
            "batch_id": batch["batch_id"],
            "mode": batch["mode"],
            "request_commit": commit,
            "limits_exceeded": [],
            "env_mismatch": [],
            "tests": tests_status,
        },
    )


def _build_dist_bundle(
    bundle_dir: Path,
    commit: str = SHA,
    overrides: dict | None = None,
    p2p_atomic: dict | None = None,
    nvlink: dict | None = None,
    rank0_sentinel: int = harness.SENTINEL_I32_VALUE,
    batch_dir: Path = TS_BATCH,
) -> None:
    """Synthesize a valid Protocol-1 TileScale litmus result bundle (no GPU)."""
    overrides = overrides or {}
    p2p_atomic = p2p_atomic if p2p_atomic is not None else {"0->1": True, "1->0": True}
    nvlink = nvlink if nvlink is not None else {"0->1": 4, "1->0": 4}
    batch = gpurun_run.load_batch(batch_dir)
    rows = table.load_frontend_table("tilescale")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "DONE").write_text("", encoding="utf-8")

    _write_json(
        bundle_dir / "env.json",
        {
            "gpus": [{"name": "H800", "sm": 90}, {"name": "H800", "sm": 90}],
            "nodes": 1,
            "cuda": "12.6",
            "driver": "550.90",
            "python": "3.11.9",
            "os": "Ubuntu 22.04",
            "kernel": "6.8.0",
            "versions": {
                "torch": "2.5.1",
                "triton": None,
                "triton_dist": None,
                "tilelang": "0.1.6+git71e7145",
                "nvshmem_library": None,
                "nvshmem_bindings": None,
            },
        },
    )

    tests_status = {}
    for test in batch["tests"]:
        row_id = test["id"]
        row = rows[row_id]
        trials = test["launch"]["trials"]
        repeats = test["repeats"]
        both_ranks = row.observing_ranks == (0, 1)

        if row_id in overrides:
            per_repeat = overrides[row_id]
        elif row.classification == "drf":
            allowed_val = next(iter(sorted(row.allowed)))
            if both_ranks:
                per_repeat = [([allowed_val[0]] * trials, [allowed_val[1]] * trials)] * repeats
            else:
                per_repeat = [([rank0_sentinel] * trials, [allowed_val[0]] * trials)] * repeats
        else:
            vals = [0 if i % 2 == 0 else 42 for i in range(trials)]
            per_repeat = [([rank0_sentinel] * trials, vals)] * repeats

        case_dir = bundle_dir / row_id
        keys = ("rank0/outcomes", "rank0/meta_counts", "rank1/outcomes", "rank1/meta_counts")
        counts = {k: Counter() for k in keys}
        runs = []
        for r0_vals, r1_vals in per_repeat:
            r0_cnt_vals = [trials, 1] if both_ranks else [rank0_sentinel, rank0_sentinel]
            r1_cnt_vals = [trials, 1]
            tensors = {
                "rank0/outcomes": tensorfile.Tensor("int32", (trials, 1), _pack_i32(r0_vals)),
                "rank0/meta_counts": tensorfile.Tensor("int32", (2,), _pack_i32(r0_cnt_vals)),
                "rank1/outcomes": tensorfile.Tensor("int32", (trials, 1), _pack_i32(r1_vals)),
                "rank1/meta_counts": tensorfile.Tensor("int32", (2,), _pack_i32(r1_cnt_vals)),
            }
            out_digests = {}
            for key, t_obj in tensors.items():
                digest = t_obj.sha256()
                path = case_dir / "out" / key / f"{digest}.tensor"
                path.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(path, t_obj)
                counts[key][digest] += 1
                out_digests[key] = digest
            runs.append(
                {
                    "status": "ok",
                    "exit_code": 0,
                    "rank_status": ["ok", "ok"],
                    "outputs": out_digests,
                    "wall_time_s": 0.1,
                }
            )

        meta = {
            "status": "ok",
            "ranks": 2,
            "launcher": test["launcher"],
            "repeats": repeats,
            "inputs": {},
            "runs": runs,
            "distinct": {k: dict(c) for k, c in counts.items()},
            "wall_time_s": 0.3,
            "platform": {
                "devices": [0, 1],
                "cudaDevP2PAttrNativeAtomicSupported": dict(p2p_atomic),
                "nvlink": dict(nvlink),
                "nvshmem_transport": None,
            },
        }
        _write_json(case_dir / "meta.json", meta)
        tests_status[row_id] = "ok"

    _write_json(
        bundle_dir / "manifest.json",
        {
            "protocol": 1,
            "batch_id": batch["batch_id"],
            "mode": batch["mode"],
            "request_commit": commit,
            "limits_exceeded": [],
            "env_mismatch": [],
            "tests": tests_status,
        },
    )


class TestLitmusTablePinning(unittest.TestCase):
    def test_loads_all_20_s83_rows_from_repo(self):
        rows = table.load_table(ROOT)
        self.assertEqual(tuple(rows.keys()), table.EXPECTED_ALL_IDS)
        self.assertEqual(len(table.load_frontend_table("tilelang", ROOT)), 10)
        self.assertEqual(len(table.load_frontend_table("tilescale", ROOT)), 10)

        # Spot-check parsed allowed sets match documents/dist/LitmusTileLang.md directly.
        self.assertEqual(rows["TL-01"].allowed, frozenset({(42,)}))
        self.assertEqual(rows["TL-04"].allowed, frozenset({(11, 22, 33)}))
        self.assertEqual(rows["TL-06"].allowed, frozenset({(11, 21)}))
        self.assertEqual(rows["TL-08"].allowed, frozenset({(12,)}))
        self.assertEqual(rows["TL-10"].allowed, frozenset({(42,)}))
        for ub_id in ("TL-02", "TL-03", "TL-05", "TL-07", "TL-09"):
            self.assertEqual(rows[ub_id].classification, "ub")
            self.assertIsNone(rows[ub_id].allowed)

        self.assertEqual(rows["TS-01"].allowed, frozenset({(42,)}))
        self.assertTrue(rows["TS-01"].requires_a8)
        self.assertEqual(rows["TS-03"].classification, "d2_split")
        self.assertEqual(rows["TS-03"].allowed_global, frozenset({(42,)}))
        self.assertIsNone(rows["TS-03"].allowed_own_rank)
        self.assertFalse(rows["TS-03"].batch_runnable)
        self.assertEqual(rows["TS-04"].allowed, frozenset({(77, 42)}))
        self.assertEqual(rows["TS-04"].observing_ranks, (0, 1))
        self.assertEqual(rows["TS-07"].allowed, frozenset({(42,)}))
        self.assertTrue(rows["TS-07"].requires_a8)
        self.assertEqual(rows["TS-09"].allowed, frozenset({(12,)}))
        self.assertTrue(rows["TS-09"].requires_a8)
        for ub_id in ("TS-02", "TS-05", "TS-06", "TS-08", "TS-10"):
            self.assertEqual(rows[ub_id].classification, "ub")
            self.assertIsNone(rows[ub_id].allowed)

    def test_rejects_tampered_table_or_lean_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            md_dst = fake_root / table.LITMUS_TABLE_REL
            lean_dst = fake_root / table.LITMUS_LEAN_REL
            md_dst.parent.mkdir(parents=True, exist_ok=True)
            lean_dst.parent.mkdir(parents=True, exist_ok=True)
            md_bytes = (ROOT / table.LITMUS_TABLE_REL).read_bytes()
            lean_bytes = (ROOT / table.LITMUS_LEAN_REL).read_bytes()

            md_dst.write_bytes(md_bytes + b"\n")
            lean_dst.write_bytes(lean_bytes)
            with self.assertRaisesRegex(ValueError, "SHA-256 drift"):
                table.load_table(fake_root)

            md_dst.write_bytes(md_bytes)
            lean_dst.write_bytes(lean_bytes + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 drift"):
                table.load_table(fake_root)


class TestKernelFactories(unittest.TestCase):
    def test_all_20_kernel_builders_exist_and_construct_prim_funcs(self):
        T = _make_fake_tilelang_language()
        self.assertEqual(tuple(tilelang_kernels.TILELANG_SPECS), table.EXPECTED_TILELANG_IDS)
        self.assertEqual(tuple(tilescale_kernels.TILESCALE_SPECS), table.EXPECTED_TILESCALE_IDS)

        for spec in tilelang_kernels.TILELANG_SPECS.values():
            fn = spec.builder(T)
            self.assertTrue(callable(fn), spec.row_id)
        for spec in tilescale_kernels.TILESCALE_SPECS.values():
            fn = spec.builder(T)
            self.assertTrue(callable(fn), spec.row_id)
        self.assertTrue(callable(tilescale_kernels.build_ts08_relaxed_load(T)))

    def test_kernel_ast_primitives_match_s83_rows(self):
        def calls_in(fn):
            tree = ast.parse(inspect.getsource(fn))
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    names.add(node.func.attr)
            return names

        self.assertIn("tma_copy", calls_in(tilelang_kernels.build_tl01))
        self.assertIn("mbarrier_wait_parity", calls_in(tilelang_kernels.build_tl01))
        self.assertNotIn("mbarrier_wait_parity", calls_in(tilelang_kernels.build_tl02))
        self.assertIn("mbarrier_arrive", calls_in(tilelang_kernels.build_tl03))
        self.assertIn("mbarrier_wait_parity", calls_in(tilelang_kernels.build_tl04))
        # TL-05 has only consumer wait, never the producer empty-barrier wait.
        self.assertNotIn("parity=phase ^ 1", inspect.getsource(tilelang_kernels.build_tl05))
        self.assertIn("Parallel", calls_in(tilelang_kernels.build_tl06))
        self.assertIn("Parallel", calls_in(tilelang_kernels.build_tl07))
        self.assertIn("atomic_add", calls_in(tilelang_kernels.build_tl08))
        self.assertNotIn("atomic_add", calls_in(tilelang_kernels.build_tl09))
        self.assertIn("sync_threads", calls_in(tilelang_kernels.build_tl10))

        self.assertIn("put_block", calls_in(tilescale_kernels.build_ts01))
        self.assertIn("wait_eq", calls_in(tilescale_kernels.build_ts01))
        self.assertNotIn("wait_eq", calls_in(tilescale_kernels.build_ts02))
        self.assertIn("get_block", calls_in(tilescale_kernels.build_ts03))
        self.assertIn("barrier_blocks", calls_in(tilescale_kernels.build_ts04))
        self.assertIn("fence_sys", calls_in(tilescale_kernels.build_ts04))
        self.assertIn("sync_blocks", calls_in(tilescale_kernels.build_ts05))
        self.assertIn("wait_ge", calls_in(tilescale_kernels.build_ts06))
        self.assertIn("ld", calls_in(tilescale_kernels.build_ts07))
        self.assertIn('sem="relaxed"', inspect.getsource(tilescale_kernels.build_ts08))
        self.assertIn("atom_add", calls_in(tilescale_kernels.build_ts09))
        self.assertNotIn("atomic_add", calls_in(tilescale_kernels.build_ts09))
        ts09_tree = ast.parse(inspect.getsource(tilescale_kernels.build_ts09))
        ts09_atom_calls = [
            node
            for node in ast.walk(ts09_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "atom_add"
        ]
        self.assertEqual(len(ts09_atom_calls), 2)
        for call in ts09_atom_calls:
            kw_map = {kw.arg: kw.value.value for kw in call.keywords if isinstance(kw.value, ast.Constant)}
            self.assertNotIn("dst_pe", kw_map)
            self.assertEqual(kw_map.get("scope"), "sys")
            self.assertEqual(kw_map.get("sem"), "acq_rel")
        self.assertNotIn("atom_add", calls_in(tilescale_kernels.build_ts10))


class TestMockedHarnesses(unittest.TestCase):
    def test_run_tilelang_all_10_rows_mocked(self):
        batch = gpurun_run.load_batch(TL_BATCH)
        for test in batch["tests"]:
            torch_mod = MagicMock()
            tl_mod = MagicMock()
            lang_mod = _make_fake_tilelang_language()
            compiled_kernel = MagicMock()
            tl_mod.compile.return_value = compiled_kernel

            out_buf = MagicMock()
            cnt_buf = MagicMock()
            launch = dict(test["launch"], trials=3)
            with patch.dict(
                sys.modules,
                {"torch": torch_mod, "tilelang": tl_mod, "tilelang.language": lang_mod},
            ):
                harness.run_tilelang({}, {"outcomes": out_buf, "meta_counts": cnt_buf}, launch)

            tl_mod.compile.assert_called_once()
            self.assertEqual(compiled_kernel.call_count, 3)
            cnt_buf.copy_.assert_called_once()

    def test_run_tilelang_compile_error_maps_to_exit_3(self):
        batch = gpurun_run.load_batch(TL_BATCH)
        test = batch["tests"][0]
        torch_mod = MagicMock()
        tl_mod = MagicMock()
        lang_mod = _make_fake_tilelang_language()
        tl_mod.compile.side_effect = RuntimeError("nvcc rejected kernel")

        def body(_):
            with patch.dict(
                sys.modules,
                {"torch": torch_mod, "tilelang": tl_mod, "tilelang.language": lang_mod},
            ):
                harness.run_tilelang(
                    {},
                    {"outcomes": MagicMock(), "meta_counts": MagicMock()},
                    dict(test["launch"], trials=1),
                )

        with contextlib.redirect_stderr(io.StringIO()):
            exit_code = gpurun_run.child_main(Path("unused"), body=body)
        self.assertEqual(exit_code, gpurun_run.COMPILE_ERROR_EXIT)

    def test_run_tilescale_all_runnable_rows_and_tamper_rejection(self):
        batch = gpurun_run.load_batch(TS_BATCH)
        pins = json.loads((TS_BATCH / "modules.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            # Create one dummy source file and pin map matching it for valid runs.
            dummy = Path(tmp) / "pinned.py"
            dummy.write_text("# pinned tilescale module\n", encoding="utf-8")
            dummy_sha = sha256(dummy.read_bytes()).hexdigest()
            custom_pins_path = Path(tmp) / "modules.json"
            custom_pins_path.write_text(
                json.dumps({name: dummy_sha for name in pins}), encoding="utf-8"
            )

            def make_modules(tamper_name=None):
                mods = {}
                for name in pins:
                    mod = types.ModuleType(name)
                    mod.__file__ = str(dummy)
                    if name == tamper_name:
                        bad = Path(tmp) / "tampered.py"
                        bad.write_text("# tampered\n", encoding="utf-8")
                        mod.__file__ = str(bad)
                    mods[name] = mod
                mods["tilelang.language"].prim_func = lambda fn: fn
                mods["tilelang.language"].Tensor = MagicMock()
                mods["tilelang"].compile = MagicMock()
                mods["tilelang"].get_allocator = MagicMock()
                mods["tilelang"].tensor = MagicMock(side_effect=lambda *a, **k: MagicMock())
                mods["tilelang.distributed.host"].init_dist = MagicMock(
                    side_effect=lambda r, w: (r, w, "group")
                )
                return mods

            # Tamper check: fails BEFORE init_dist or compile.
            tampered_mods = make_modules(tamper_name="tilelang.language.distributed.comm")
            torch_mod, dist_mod = MagicMock(), MagicMock()
            with patch.dict(
                sys.modules,
                {"torch": torch_mod, "torch.distributed": dist_mod, **tampered_mods},
            ):
                with self.assertRaisesRegex(ValueError, "differs from TileScale"):
                    harness.run_tilescale(
                        0,
                        2,
                        {},
                        {"outcomes": MagicMock(), "meta_counts": MagicMock()},
                        dict(batch["tests"][0]["launch"], trials=2),
                        modules_json=custom_pins_path,
                    )
            tampered_mods["tilelang.distributed.host"].init_dist.assert_not_called()
            tampered_mods["tilelang"].compile.assert_not_called()

            # Valid execution across all 9 runnable tests on both ranks.
            for test in batch["tests"]:
                for rank in (0, 1):
                    mods = make_modules()
                    compiled = MagicMock()
                    mods["tilelang"].compile.return_value = compiled
                    allocator = mods["tilelang"].get_allocator.return_value
                    torch_mod, dist_mod = MagicMock(), MagicMock()
                    out_buf, cnt_buf = MagicMock(), MagicMock()

                    with patch.dict(
                        sys.modules,
                        {"torch": torch_mod, "torch.distributed": dist_mod, **mods},
                    ):
                        harness.run_tilescale(
                            rank,
                            2,
                            {},
                            {"outcomes": out_buf, "meta_counts": cnt_buf},
                            dict(test["launch"], trials=2),
                            modules_json=custom_pins_path,
                        )

                    compiled.initialize.assert_called_once_with(allocator=allocator)
                    self.assertEqual(compiled.call_count, 2)
                    allocator.close.assert_called_once_with()
                    dist_mod.destroy_process_group.assert_called_once_with()
                    if test["id"] == "TS-04" or rank == 1:
                        cnt_buf.copy_.assert_called_once()
                    else:
                        cnt_buf.copy_.assert_not_called()


class TestOfflineJudge(unittest.TestCase):
    def _run_cli(self, batch_dir: Path, bundle_dir: Path, commit: str = SHA, fmt: str = "markdown"):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(batch_dir / "judge.py"),
                str(bundle_dir),
                "--request-commit",
                commit,
                "--format",
                fmt,
            ],
            capture_output=True,
            text=True,
        )

    def test_tilelang_pass_and_model_finding_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            _build_compare_bundle(bundle)
            res = self._run_cli(TL_BATCH, bundle, fmt="markdown")
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("| TL-01 | `R(A19)` | {42} | 42 × 64 | PASS |", res.stdout)
            self.assertIn("| TL-04 | `R(A19)` | {[11, 22, 33]} | [11, 22, 33] × 64 | PASS |", res.stdout)
            self.assertIn("| TL-02 | `Q` | UB |", res.stdout)
            self.assertIn("race, observations only", res.stdout)

            # JSON output check
            res_json = self._run_cli(TL_BATCH, bundle, fmt="json")
            self.assertEqual(res_json.returncode, 0, res_json.stderr)
            payload = json.loads(res_json.stdout)
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["model_findings"], [])

            # Disallowed outcome on DRF row TL-01 (stale 0) -> model_finding, exit 1.
            bundle_bad = Path(tmp) / "bundle_finding"
            _build_compare_bundle(bundle_bad, overrides={"TL-01": [(42,)] * 63 + [(0,)]})
            res_find = self._run_cli(TL_BATCH, bundle_bad, fmt="json")
            self.assertEqual(res_find.returncode, 1, res_find.stderr + res_find.stdout)
            finding_doc = json.loads(res_find.stdout)
            self.assertFalse(finding_doc["passed"])
            self.assertEqual(finding_doc["model_findings"], ["TL-01"])
            self.assertEqual(finding_doc["rows"]["TL-01"]["verdict"], "model_finding")
            self.assertEqual(finding_doc["rows"]["TL-01"]["unexpected"], ["0"])

            # Wrong commit -> exit 2, empty stdout, no Traceback.
            res_commit = self._run_cli(TL_BATCH, bundle, commit="b" * 40)
            self.assertEqual(res_commit.returncode, 2)
            self.assertEqual(res_commit.stdout, "")
            self.assertNotIn("Traceback", res_commit.stderr)

            # Truncated tensor -> exit 2.
            t_path = bundle / "TL-01/out/outcomes.tensor"
            t_path.write_bytes(t_path.read_bytes()[:-1])
            res_dmg = self._run_cli(TL_BATCH, bundle)
            self.assertEqual(res_dmg.returncode, 2)
            self.assertNotIn("Traceback", res_dmg.stderr)

    def test_tilescale_pass_and_model_finding_and_a8_and_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "ts_bundle"
            _build_dist_bundle(bundle)
            res = self._run_cli(TS_BATCH, bundle, fmt="markdown")
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("| TS-01 | `R(A1 c, A8)` | {42} | 42 × 96 | PASS |", res.stdout)
            self.assertIn("| TS-03 | `D2` | D2 split | deferred | deferred (3 ranks + NVSHMEM required) |", res.stdout)
            self.assertIn("| TS-04 | `Q` | {[77, 42]} | [77, 42] × 96 | PASS |", res.stdout)
            self.assertIn("| TS-09 | `R(A1 c, A8)` | {12} | 12 × 96 | PASS |", res.stdout)

            # Disallowed lost update on DRF row TS-09 -> model_finding, exit 1.
            bundle_find = Path(tmp) / "ts_finding"
            bad_rep = ([harness.SENTINEL_I32_VALUE] * 32, [12] * 31 + [5])
            good_rep = ([harness.SENTINEL_I32_VALUE] * 32, [12] * 32)
            _build_dist_bundle(bundle_find, overrides={"TS-09": [good_rep, bad_rep, good_rep]})
            res_find = self._run_cli(TS_BATCH, bundle_find, fmt="json")
            self.assertEqual(res_find.returncode, 1, res_find.stderr + res_find.stdout)
            doc = json.loads(res_find.stdout)
            self.assertEqual(doc["model_findings"], ["TS-09"])
            self.assertEqual(doc["rows"]["TS-09"]["unexpected"], ["5"])

            # A8 P-ATOM false -> invalid evidence, exit 2.
            bundle_no_a8 = Path(tmp) / "ts_no_a8"
            _build_dist_bundle(bundle_no_a8, p2p_atomic={"0->1": True, "1->0": False})
            res_a8 = self._run_cli(TS_BATCH, bundle_no_a8)
            self.assertEqual(res_a8.returncode, 2)
            self.assertIn("A8", res_a8.stderr)
            self.assertNotIn("Traceback", res_a8.stderr)

            # NVLink missing on A8 row -> exit 2.
            bundle_no_nvlink = Path(tmp) / "ts_no_nvlink"
            _build_dist_bundle(bundle_no_nvlink, nvlink={"0->1": 0, "1->0": 4})
            res_nv = self._run_cli(TS_BATCH, bundle_no_nvlink)
            self.assertEqual(res_nv.returncode, 2)
            self.assertNotIn("Traceback", res_nv.stderr)

            # Rank 0 sentinel modified on rank-1-only row -> exit 2.
            bundle_sent = Path(tmp) / "ts_sent"
            _build_dist_bundle(bundle_sent, rank0_sentinel=0)
            res_sent = self._run_cli(TS_BATCH, bundle_sent)
            self.assertEqual(res_sent.returncode, 2)
            self.assertNotIn("Traceback", res_sent.stderr)

            # Missing DONE marker -> exit 2.
            (bundle / "DONE").unlink()
            res_done = self._run_cli(TS_BATCH, bundle)
            self.assertEqual(res_done.returncode, 2)
            self.assertNotIn("Traceback", res_done.stderr)

    def test_d2_split_evaluation_for_ts03(self):
        row = table.load_table(ROOT)["TS-03"]
        ev_pass = judge.evaluate_row(row, Counter({(42,): 10}), d2_reach="global")
        self.assertFalse(ev_pass["model_finding"])
        self.assertEqual(ev_pass["verdict"], "PASS (.global)")

        ev_find = judge.evaluate_row(row, Counter({(42,): 9, (0,): 1}), d2_reach="global")
        self.assertTrue(ev_find["model_finding"])
        self.assertEqual(ev_find["unexpected"], ["0"])

        ev_own = judge.evaluate_row(row, Counter({(0,): 5, (42,): 5}), d2_reach="ownRank")
        self.assertFalse(ev_own["model_finding"])
        self.assertEqual(ev_own["verdict"], "race, observations only (.ownRank)")

    def test_every_drf_row_rejects_forbidden_outcome(self):
        rows = table.load_table(ROOT)
        tested_drf = []
        for row_id, row in rows.items():
            if row.classification == "drf":
                allowed_set = row.allowed
                kwargs = {}
            elif row.classification == "d2_split":
                allowed_set = row.allowed_global
                kwargs = {"d2_reach": "global"}
            else:
                continue
            self.assertIsNotNone(allowed_set, row_id)
            tested_drf.append(row_id)
            sample = next(iter(sorted(allowed_set)))
            forbidden = tuple(9999 for _ in sample)
            self.assertNotIn(forbidden, allowed_set, row_id)

            ev_ok = judge.evaluate_row(row, Counter({sample: 4}), **kwargs)
            self.assertFalse(ev_ok["model_finding"], row_id)
            self.assertTrue(ev_ok["verdict"].startswith("PASS"), (row_id, ev_ok))

            ev_bad = judge.evaluate_row(row, Counter({sample: 3, forbidden: 1}), **kwargs)
            self.assertTrue(ev_bad["model_finding"], row_id)
            self.assertEqual(ev_bad["verdict"], "model_finding", row_id)
            self.assertIn(judge._format_outcome(forbidden), ev_bad["unexpected"], row_id)

        self.assertEqual(
            tested_drf,
            ["TL-01", "TL-04", "TL-06", "TL-08", "TL-10", "TS-01", "TS-03", "TS-04", "TS-07", "TS-09"],
        )


if __name__ == "__main__":
    unittest.main()
