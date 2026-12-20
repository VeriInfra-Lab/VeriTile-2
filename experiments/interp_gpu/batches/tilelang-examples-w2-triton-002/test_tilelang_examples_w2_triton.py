"""CPU-only unit tests for `tilelang-examples-w2-triton-002` and cross-front-end judge (#235 / #2372 Wave 2).

Covers:
1. Protocol 1 `batch.json` freshness, `gpurun.run.load_batch`, byte-identical input
   alignment with `tilelang-examples-w2-002`, shared output alignment (including
   multi-output Welford `mean`/`var`), and Triton `compile_options` (`enable_fp_fusion: False`).
2. Tier-A F1 Lean-tied concrete value checks across all 6 paired Triton/TileLang
   families (including K-L.7 Pairs 4-7 in `bench/equiv/examples/Check.lean` and
   K-L.5 `logsumexp/Check.lean` & `welford/Check.lean`).
3. Tier-A F2 forbidden-outcome judge tests looping over ALL 28/28 entries in
   `batch["tests"]` (and every shared output tensor for Welford):
   - Standalone Triton compare (`judge_triton`): corrupting `tr_out` fails.
   - Cross-front-end Triton side (`judge_cross_frontend`): corrupting `tr_out` fails (`triton_failed`).
   - Cross-front-end TileLang side (`judge_cross_frontend`): corrupting `tl_out` fails (`numerical_mismatch`).
   - Reference drift (`reference_drift`) and TileLang compile rejection (`tilelang_compile_rejected`).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run as gpurun_run  # noqa: E402
from gpurun.bundle import write_json  # noqa: E402
from interp import tensorfile  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TR_RUNNER = _load("tilelang_examples_w2_triton_runner_test", HERE / "runner.py")
TR_JUDGE = _load("tilelang_examples_w2_triton_judge_test", HERE / "judge.py")
TL_DIR = HERE.parent / TR_RUNNER.PAIRED_TILELANG_BATCH_ID
TL_RUNNER = _load("tilelang_examples_w2_001_runner_from_tr", TL_DIR / "runner.py")
TL_TESTS = _load("tilelang_examples_w2_001_tests_helper", TL_DIR / "test_tilelang_examples_w2.py")
CASES = TR_RUNNER.CASES

SHA_TR = "c" * 40
SHA_TL = "d" * 40


def _fake_env(env_name: str, pkg_map: dict) -> dict:
    return {
        "gpus": [{"sm": 90}],
        "versions": dict(pkg_map),
    }


def _build_compare_bundle(
    batch: dict,
    raw: Path,
    commit: str,
    env_name: str,
    pkg_map: dict,
    ref_cache: dict,
    *,
    compile_tag: str | None = None,
) -> None:
    manifest_tests = {}
    write_json(raw / "env.json", _fake_env(env_name, pkg_map))
    for test in batch["tests"]:
        tid = test["id"]
        spec = CASES.CASE_BY_ID[tid]
        tdir = raw / tid
        tdir.mkdir(parents=True, exist_ok=True)
        inputs_meta = {
            inp["name"]: {
                "match": True,
                "sha256": inp["sha256"],
                "expected_sha256": inp["sha256"],
            }
            for inp in test["inputs"]
        }
        if spec["control_kind"] == "negative_refusal_or_disagree" and compile_tag is not None:
            meta = {
                "status": "compile_error",
                "exit_code": gpurun_run.COMPILE_ERROR_EXIT,
                "repeats": 1,
                "inputs": inputs_meta,
                "outputs": {},
                "compile_options": test["launch"]["compile_options"],
                "platform": TL_TESTS._fake_platform(),
            }
            (tdir / "stderr.log").write_text(f"{compile_tag} for {tid}\n", encoding="utf-8")
            write_json(tdir / "meta.json", meta)
            manifest_tests[tid] = "compile_error"
            continue

        ref_tensors = ref_cache[tid]
        if spec["control_kind"] in CASES.NEGATIVE_CONTROL_KINDS:
            out_tensors = CASES.negative_expected_tensors(test, spec)
        else:
            out_tensors = ref_tensors

        outputs_meta = {}
        (tdir / "out").mkdir(parents=True, exist_ok=True)
        (tdir / "ref").mkdir(parents=True, exist_ok=True)
        for out_spec in test["outputs"]:
            name = out_spec["name"]
            out_digest = tensorfile.write(tdir / "out" / f"{name}.tensor", out_tensors[name])
            ref_digest = tensorfile.write(tdir / "ref" / f"{name}.tensor", ref_tensors[name])
            outputs_meta[f"out/{name}.tensor"] = out_digest
            outputs_meta[f"ref/{name}.tensor"] = ref_digest

        meta = {
            "status": "ok",
            "repeats": 1,
            "inputs": inputs_meta,
            "outputs": outputs_meta,
            "platform": TL_TESTS._fake_platform(),
        }
        if "compile_options" in test["launch"]:
            meta["compile_options"] = test["launch"]["compile_options"]
        write_json(tdir / "meta.json", meta)
        manifest_tests[tid] = "ok"

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": commit,
        "started": "2026-12-20T00:00:00Z",
        "finished": "2026-12-20T00:01:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    write_json(raw / "manifest.json", manifest)
    (raw / "DONE").write_text("", encoding="utf-8")


class Wave2TritonBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr_batch = TR_RUNNER.build_batch()
        cls.tl_batch = TL_RUNNER.build_batch()
        cls.tr_on_disk = gpurun_run.load_batch(HERE)
        cls.tl_ref_cache = {
            test["id"]: TL_TESTS._eval_torch_ref_for_test(test, CASES.CASE_BY_ID[test["id"]])
            for test in cls.tl_batch["tests"]
        }
        cls.tr_ref_cache = {
            test["id"]: {
                out_spec["name"]: cls.tl_ref_cache[test["id"]][out_spec["name"]]
                for out_spec in test["outputs"]
            }
            for test in cls.tr_batch["tests"]
        }

    def test_batch_manifest_and_byte_identical_inputs_with_tilelang(self):
        self.assertEqual(self.tr_on_disk, self.tr_batch)
        self.assertEqual(self.tr_batch["batch_id"], "tilelang-examples-w2-triton-002")
        self.assertEqual(self.tr_batch["supersedes"], "tilelang-examples-w2-triton-001")
        self.assertEqual(self.tr_batch["mode"], "compare")
        self.assertEqual(
            self.tr_batch["requires"],
            {"sm": 90, "gpus": 1, "nodes": 1, "env": "triton"},
        )
        self.assertEqual(len(self.tr_batch["tests"]), 28)

        tl_by_id = {t["id"]: t for t in self.tl_batch["tests"]}
        for tr_test in self.tr_batch["tests"]:
            tl_test = tl_by_id[tr_test["id"]]
            self.assertEqual(tr_test["inputs"], tl_test["inputs"])
            tl_outs = {o["name"]: o for o in tl_test["outputs"]}
            for out_spec in tr_test["outputs"]:
                self.assertEqual(tl_outs[out_spec["name"]], out_spec)
            if tr_test["launch"]["op"] in TR_RUNNER.FP_FUSION_OFF_OPS:
                self.assertEqual(tr_test["launch"]["compile_options"], {"enable_fp_fusion": False})

    def test_lean_value_witness_ties_for_all_six_triton_counterpart_families(self):
        """Tier-A F1: Verify `cases.torch_reference` on K-L.7 & K-L.5 concrete Lean witnesses."""
        fake_torch = TL_TESTS._make_fake_torch()

        def _eval(op, params, x_rows, out_specs):
            inputs = {"x": TL_TESTS.NumericTensor(x_rows, dtype="float32")}
            outputs = {
                name: TL_TESTS.NumericTensor([0.0] * tensorfile.count(shape), shape=shape, dtype=dtype)
                for name, (shape, dtype) in out_specs.items()
            }
            with patch.dict(sys.modules, {"torch": fake_torch}):
                CASES.torch_reference(inputs, outputs, {"op": op, "params": params})
            return {name: t.tolist() for name, t in outputs.items()}

        # K-L.7 Pair 4 RowWiseSum (bench/equiv/examples/Check.lean#L291-L315,L346-L354)
        self.assertEqual(
            _eval("row_wise_sum", {"m": 2, "n": 4, "b": 4}, [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], {"out": ((2,), "float32")})["out"][1],
            26.0,
        )
        # K-L.7 Pair 5 RowWiseMax (bench/equiv/examples/Check.lean#L360-L383,L421-L439)
        self.assertEqual(
            _eval("row_wise_max", {"m": 2, "n": 4, "b": 4}, [[1.0, 2.0, 3.0, 4.0], [5.0, 12.0, 7.0, 8.0]], {"out": ((2,), "float32")})["out"][1],
            12.0,
        )
        # K-L.7 Pair 6 SoftmaxStable & Pair 7 OnlineSoftmax (bench/equiv/examples/Check.lean#L445-L470,L533-L577)
        self.assertEqual(
            _eval("stable_softmax", {"m": 2, "b": 2}, [[0.0, 0.0], [0.0, math.log(3.0)]], {"out": ((2, 2), "bfloat16")})["out"][1],
            [0.25, 0.75],
        )
        online_got = _eval("online_softmax", {"m": 2, "b": 2}, [[0.0, 0.0], [0.0, math.log(3.0)]], {"out": ((2, 2), "float32")})["out"][1]
        self.assertAlmostEqual(online_got[0], 0.25, places=6)
        self.assertAlmostEqual(online_got[1], 0.75, places=6)
        # K-L.5 StableLogSumExp (bench/tilelang/examples/logsumexp/Check.lean#L44-L60,L86-L121)
        self.assertEqual(
            _eval("guarded_logsumexp", {"m": 2, "n": 3}, [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], {"out": ((2,), "bfloat16")})["out"],
            [TL_TESTS._to_bf16(math.log(3.0)), TL_TESTS._to_bf16(2.0 + math.log(3.0))],
        )
        # K-L.5 Welford single-row Triton spec (bench/tilelang/examples/welford/Check.lean#L181-L188)
        wf_got = _eval(
            "welford_online",
            {"m": 1, "n": 4},
            [[1.0, 3.0, 5.0, 7.0]],
            {"mean": ((1,), "bfloat16"), "var": ((1,), "bfloat16")},
        )
        self.assertEqual(wf_got, {"mean": [4.0], "var": [5.0]})

    def test_launch_drift_rejected(self):
        spec = TR_RUNNER.PAIRED_CASES[0]
        bad = dict(TR_RUNNER.expected_launch(spec), m=999)
        with self.assertRaises(ValueError):
            TR_RUNNER.run({}, {}, bad)

    def test_execute_case_dispatches_all_triton_counterpart_ops(self):
        """Exercise every Triton dispatch arm in `runner.execute_case` with a stubbed Triton module."""
        import types

        launches = []

        def _jit(fn):
            class _Kernel:
                __name__ = fn.__name__

                def __getitem__(self, grid):
                    def _call(*args, **kwargs):
                        launches.append((fn.__name__, grid, kwargs))

                    return _call

            return _Kernel()

        triton_mod = types.ModuleType("triton")
        triton_mod.jit = _jit
        tl_mod = types.ModuleType("triton.language")
        tl_mod.constexpr = int
        extra_mod = types.ModuleType("triton.language.extra")
        cuda_mod = types.ModuleType("triton.language.extra.cuda")
        libdev_mod = types.ModuleType("triton.language.extra.cuda.libdevice")
        cuda_mod.libdevice = libdev_mod
        extra_mod.cuda = cuda_mod
        tl_mod.extra = extra_mod
        triton_mod.language = tl_mod

        covered_ops = set()
        stubs = {
            "triton": triton_mod,
            "triton.language": tl_mod,
            "triton.language.extra": extra_mod,
            "triton.language.extra.cuda": cuda_mod,
            "triton.language.extra.cuda.libdevice": libdev_mod,
        }
        with patch.dict(sys.modules, stubs):
            for spec in TR_RUNNER.PAIRED_CASES:
                if spec["op"] in covered_ops:
                    continue
                covered_ops.add(spec["op"])
                inputs = {inp["name"]: object() for inp in spec["inputs"]}
                outputs = {out["name"]: object() for out in spec["triton_outputs"]}
                TR_RUNNER.execute_case(spec, inputs, outputs)

        self.assertEqual(len(covered_ops), 13)
        self.assertEqual(len(launches), 13)
        # OnlineSoftmax and Welford must pass enable_fp_fusion=False
        fp_off_names = {"stableSoftmaxKernel", "onlineSoftmaxKernel", "onlineWelfordKernel", "twopassWelfordKernel"}
        for name, _grid, kwargs in launches:
            if name in fp_off_names:
                self.assertIs(kwargs.get("enable_fp_fusion"), False, f"{name} missing enable_fp_fusion=False")

    def test_cross_frontend_baseline_and_cli_markdown(self):
        with TemporaryDirectory() as tmp:
            root_tmp = Path(tmp)
            tr_raw = root_tmp / "triton"
            tl_raw = root_tmp / "tilelang"
            _build_compare_bundle(self.tr_batch, tr_raw, SHA_TR, "triton", {"triton": "3.5.1"}, self.tr_ref_cache)
            _build_compare_bundle(
                self.tl_batch,
                tl_raw,
                SHA_TL,
                "tilelang",
                {"tilelang": "0.1+git35850c0"},
                self.tl_ref_cache,
                compile_tag=TL_RUNNER.COMPILE_ERROR_TAG,
            )

            tr_rep = TR_JUDGE.judge_triton(tr_raw, SHA_TR)
            self.assertTrue(tr_rep["all_passed"])
            self.assertEqual(tr_rep["total_cases"], 28)
            self.assertEqual(tr_rep["agree_count"], 27)
            self.assertEqual(tr_rep["boundary_count"], 1)
            self.assertEqual(tr_rep["disagree_count"], 0)
            self.assertEqual(tr_rep["counts"]["match_bit_identical"], 27)
            self.assertEqual(tr_rep["counts"]["out_of_model_scope"], 1)

            pair_rep = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
            self.assertTrue(pair_rep["all_agreed"])
            self.assertEqual(pair_rep["total_pairs"], 28)
            self.assertEqual(pair_rep["agree_count"], 27)
            self.assertEqual(pair_rep["boundary_count"], 1)
            self.assertEqual(pair_rep["disagree_count"], 0)
            self.assertEqual(pair_rep["counts"]["agree_bit_identical"], 27)
            self.assertEqual(pair_rep["counts"]["out_of_model_scope"], 1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = TR_JUDGE.main([
                    str(tr_raw),
                    "--request-commit",
                    SHA_TR,
                    "--tilelang-bundle",
                    str(tl_raw),
                    "--tilelang-request-commit",
                    SHA_TL,
                    "--format",
                    "markdown",
                ])
            self.assertEqual(rc, 0)
            self.assertIn("Wave 2 Cross-Front-End Agreement", buf.getvalue())
            self.assertIn("Pair 4: RowWiseSum", buf.getvalue())
            self.assertIn("Pair 7: OnlineSoftmax", buf.getvalue())

    def test_forbidden_outcome_every_entry_both_sides_rejected(self):
        """Tier-A F2: Corrupting ANY of the 28 entries on Triton OR TileLang fails both judges."""
        with TemporaryDirectory() as tmp:
            root_tmp = Path(tmp)
            tr_raw = root_tmp / "triton"
            tl_raw = root_tmp / "tilelang"
            _build_compare_bundle(self.tr_batch, tr_raw, SHA_TR, "triton", {"triton": "3.5.1"}, self.tr_ref_cache)
            _build_compare_bundle(
                self.tl_batch,
                tl_raw,
                SHA_TL,
                "tilelang",
                {"tilelang": "0.1+git35850c0"},
                self.tl_ref_cache,
                compile_tag=TL_RUNNER.COMPILE_ERROR_TAG,
            )

            self.assertTrue(TR_JUDGE.judge_triton(tr_raw, SHA_TR)["all_passed"])
            self.assertTrue(TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)["all_agreed"])
            self.assertEqual(len(self.tr_batch["tests"]), 28)

            checked = 0
            with (
                patch.object(TR_JUDGE.TRITON_RUNNER, "build_batch", return_value=self.tr_batch),
                patch.object(TR_JUDGE.TILELANG_RUNNER, "build_batch", return_value=self.tl_batch),
            ):
                for test in self.tr_batch["tests"]:
                    tid = test["id"]
                    for out_spec in test["outputs"]:
                        name = out_spec["name"]
                        bad_tensor = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            TL_TESTS._pack_constant(out_spec["dtype"], out_spec["shape"], 999.0),
                        )

                        # 1) Standalone Triton compare + cross-front-end triton_failed path
                        tr_out_path = tr_raw / tid / "out" / f"{name}.tensor"
                        tr_meta_path = tr_raw / tid / "meta.json"
                        orig_tr_bytes = tr_out_path.read_bytes()
                        orig_tr_meta = tr_meta_path.read_text(encoding="utf-8")
                        try:
                            bad_d = tensorfile.write(tr_out_path, bad_tensor)
                            meta = json.loads(orig_tr_meta)
                            meta["outputs"][f"out/{name}.tensor"] = bad_d
                            write_json(tr_meta_path, meta)

                            with self.subTest(mode="standalone_triton_bad", case=tid, output=name):
                                rep = TR_JUDGE.judge_triton(tr_raw, SHA_TR)
                                self.assertFalse(rep["all_passed"])
                                row = next(r for r in rep["rows"] if r["id"] == tid)
                                self.assertEqual(row["classification"], "numerical_mismatch")
                                self.assertFalse(row["vs_torch"][name]["passed"])

                            with self.subTest(mode="cross_frontend_triton_bad", case=tid, output=name):
                                prep = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
                                self.assertFalse(prep["all_agreed"])
                                prow = next(r for r in prep["rows"] if r["id"] == tid)
                                self.assertEqual(prow["classification"], "triton_failed")
                                self.assertFalse(prow["triton"]["vs_torch"][name]["passed"])
                        finally:
                            tr_out_path.write_bytes(orig_tr_bytes)
                            tr_meta_path.write_text(orig_tr_meta, encoding="utf-8")

                        # 2) Cross-front-end TileLang candidate mismatch path
                        tl_out_path = tl_raw / tid / "out" / f"{name}.tensor"
                        tl_meta_path = tl_raw / tid / "meta.json"
                        orig_tl_bytes = tl_out_path.read_bytes()
                        orig_tl_meta = tl_meta_path.read_text(encoding="utf-8")
                        try:
                            bad_d = tensorfile.write(tl_out_path, bad_tensor)
                            meta = json.loads(orig_tl_meta)
                            meta["outputs"][f"out/{name}.tensor"] = bad_d
                            write_json(tl_meta_path, meta)

                            with self.subTest(mode="cross_frontend_tilelang_bad", case=tid, output=name):
                                prep = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
                                self.assertFalse(prep["all_agreed"])
                                prow = next(r for r in prep["rows"] if r["id"] == tid)
                                self.assertEqual(prow["classification"], "numerical_mismatch")
                                self.assertFalse(prow["tilelang_vs_triton"][name]["passed"])
                        finally:
                            tl_out_path.write_bytes(orig_tl_bytes)
                            tl_meta_path.write_text(orig_tl_meta, encoding="utf-8")

                    checked += 1

            self.assertEqual(checked, 28)

    def test_reference_drift_and_tilelang_compile_rejected_detected(self):
        with TemporaryDirectory() as tmp:
            root_tmp = Path(tmp)
            tr_raw = root_tmp / "triton"
            tl_raw = root_tmp / "tilelang"
            _build_compare_bundle(self.tr_batch, tr_raw, SHA_TR, "triton", {"triton": "3.5.1"}, self.tr_ref_cache)
            _build_compare_bundle(
                self.tl_batch,
                tl_raw,
                SHA_TL,
                "tilelang",
                {"tilelang": "0.1+git35850c0"},
                self.tl_ref_cache,
                compile_tag=TL_RUNNER.COMPILE_ERROR_TAG,
            )

            # 1) Inject reference drift on first paired case
            t0 = self.tr_batch["tests"][0]
            tid0 = t0["id"]
            out0 = t0["outputs"][0]
            drift_t = tensorfile.Tensor(
                out0["dtype"],
                tuple(out0["shape"]),
                TL_TESTS._pack_constant(out0["dtype"], out0["shape"], 555.0),
            )
            tl_ref_path = tl_raw / tid0 / "ref/out.tensor"
            tl_meta_path = tl_raw / tid0 / "meta.json"
            orig_ref = tl_ref_path.read_bytes()
            orig_meta = tl_meta_path.read_text(encoding="utf-8")
            try:
                d = tensorfile.write(tl_ref_path, drift_t)
                meta = json.loads(orig_meta)
                meta["outputs"]["ref/out.tensor"] = d
                write_json(tl_meta_path, meta)
                prep = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
                self.assertFalse(prep["all_agreed"])
                self.assertEqual(prep["rows"][0]["classification"], "reference_drift")
            finally:
                tl_ref_path.write_bytes(orig_ref)
                tl_meta_path.write_text(orig_meta, encoding="utf-8")

            # 2) Inject tagged TileLang compile rejection on first paired case
            manifest_path = tl_raw / "manifest.json"
            orig_manifest = manifest_path.read_text(encoding="utf-8")
            try:
                meta = json.loads(orig_meta)
                meta["status"] = "compile_error"
                meta["exit_code"] = gpurun_run.COMPILE_ERROR_EXIT
                meta["outputs"] = {}
                write_json(tl_meta_path, meta)
                (tl_raw / tid0 / "stderr.log").write_text(
                    f"{TL_RUNNER.COMPILE_ERROR_TAG} for {tid0}\n", encoding="utf-8"
                )
                manifest = json.loads(orig_manifest)
                manifest["tests"][tid0] = "compile_error"
                write_json(manifest_path, manifest)

                prep = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
                self.assertFalse(prep["all_agreed"])
                self.assertEqual(prep["rows"][0]["classification"], "tilelang_compile_rejected")
            finally:
                tl_meta_path.write_text(orig_meta, encoding="utf-8")
                manifest_path.write_text(orig_manifest, encoding="utf-8")

    def test_stated_boundaries_nan_drop_and_welford_twopass_compile_refusal(self):
        """Issue #2372: NaN drop on row_wise_max/special (both front ends) and TileLang ones_f refusal on welford_twopass are classified apart from agree/disagree; any other mismatch fails."""
        import struct

        with TemporaryDirectory() as tmp:
            root_tmp = Path(tmp)
            tr_raw = root_tmp / "triton"
            tl_raw = root_tmp / "tilelang"
            _build_compare_bundle(self.tr_batch, tr_raw, SHA_TR, "triton", {"triton": "3.5.1"}, self.tr_ref_cache)
            _build_compare_bundle(
                self.tl_batch,
                tl_raw,
                SHA_TL,
                "tilelang",
                {"tilelang": "0.1+git35850c0"},
                self.tl_ref_cache,
                compile_tag=TL_RUNNER.COMPILE_ERROR_TAG,
            )

            # 1) Reproduce #2368/#2370 candidate A: both Triton & TileLang drop NaN on row 3 identically
            spec_id = "reduce/row_wise_max/special"
            out_floats = list(struct.unpack("<8f", self.tr_ref_cache[spec_id]["out"].data))
            self.assertTrue(math.isnan(out_floats[3]))
            out_floats[3] = 1.395751953125
            nan_drop_t = tensorfile.Tensor("fp32", (8,), struct.pack("<8f", *out_floats))
            for raw_root in (tr_raw, tl_raw):
                d_drop = tensorfile.write(raw_root / spec_id / "out/out.tensor", nan_drop_t)
                m = json.loads((raw_root / spec_id / "meta.json").read_text(encoding="utf-8"))
                m["outputs"]["out/out.tensor"] = d_drop
                write_json(raw_root / spec_id / "meta.json", m)

            # 2) Reproduce #2368 candidate B on TileLang side only (Triton still passes welford_twopass)
            tl_manifest = json.loads((tl_raw / "manifest.json").read_text(encoding="utf-8"))
            for wid in ("welford/welford_twopass/single_row", "welford/welford_twopass/single_row_boundary"):
                wdir = tl_raw / wid
                wm = json.loads((wdir / "meta.json").read_text(encoding="utf-8"))
                wm["status"] = "compile_error"
                wm["exit_code"] = gpurun_run.COMPILE_ERROR_EXIT
                wm["outputs"] = {}
                write_json(wdir / "meta.json", wm)
                (wdir / "stderr.log").write_text(
                    "tvm.error.InternalError: Check failed: layout_map.count(buffer) != 0 (0 vs. 0) : "
                    f"{CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE}.\n"
                    "  --> <repo>/bench/tilelang/examples/welford/kernels.py:93:1\n"
                    "     |\n"
                    " 93 |         ones_f = T.alloc_fragment([N], T.float32)\n"
                    "     |         ^\n\n"
                    "The above exception was the direct cause of the following exception:\n"
                    f"gpurun_entry_runner.{TL_RUNNER.COMPILE_ERROR_TAG} for {wid}\n",
                    encoding="utf-8",
                )
                tl_manifest["tests"][wid] = "compile_error"
            write_json(tl_raw / "manifest.json", tl_manifest)

            # Standalone Triton passes: 27 agree + 1 out_of_model_scope
            tr_rep = TR_JUDGE.judge_triton(tr_raw, SHA_TR)
            self.assertTrue(tr_rep["all_passed"])
            self.assertEqual(tr_rep["agree_count"], 27)
            self.assertEqual(tr_rep["boundary_count"], 1)
            self.assertEqual(tr_rep["disagree_count"], 0)
            self.assertEqual(tr_rep["counts"]["out_of_model_scope"], 1)

            # Cross-front-end passes: 25 agree + 1 out_of_model_scope + 2 compile_refusal
            xfe_rep = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
            self.assertTrue(xfe_rep["all_agreed"])
            self.assertEqual(xfe_rep["agree_count"], 25)
            self.assertEqual(xfe_rep["boundary_count"], 3)
            self.assertEqual(xfe_rep["disagree_count"], 0)
            self.assertEqual(xfe_rep["counts"]["out_of_model_scope"], 1)
            self.assertEqual(xfe_rep["counts"]["compile_refusal"], 2)
            for wid in ("welford/welford_twopass/single_row", "welford/welford_twopass/single_row_boundary"):
                wrow = next(r for r in xfe_rep["rows"] if r["id"] == wid)
                summary = wrow["tilelang"]["error_summary"]
                self.assertTrue(summary.startswith("tvm.error.InternalError:"), summary)
                self.assertIn(CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE, summary)
                self.assertNotIn("^", summary)

            # 3) If TileLang disagrees with Triton even on row 3 of row_wise_max/special -> FAILS
            tl_spec_out = tl_raw / spec_id / "out/out.tensor"
            tl_spec_meta = tl_raw / spec_id / "meta.json"
            orig_tl_spec = tl_spec_out.read_bytes()
            orig_tl_spec_meta = tl_spec_meta.read_text(encoding="utf-8")
            try:
                diff_floats = list(out_floats)
                diff_floats[3] = 7.0
                d_diff = tensorfile.write(
                    tl_spec_out, tensorfile.Tensor("fp32", (8,), struct.pack("<8f", *diff_floats))
                )
                m = json.loads(orig_tl_spec_meta)
                m["outputs"]["out/out.tensor"] = d_diff
                write_json(tl_spec_meta, m)
                rep_diff = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
                self.assertFalse(rep_diff["all_agreed"])
                row = next(r for r in rep_diff["rows"] if r["id"] == spec_id)
                self.assertEqual(row["classification"], "numerical_mismatch")
            finally:
                tl_spec_out.write_bytes(orig_tl_spec)
                tl_spec_meta.write_text(orig_tl_spec_meta, encoding="utf-8")

            # 4) Real disagreement on another entry (softmax/online_softmax/normal) STILL FAILS
            other_id = "softmax/online_softmax/normal"
            tr_other = tr_raw / other_id / "out/out.tensor"
            tr_other_meta = tr_raw / other_id / "meta.json"
            orig_tr_other = tr_other.read_bytes()
            orig_tr_other_meta = tr_other_meta.read_text(encoding="utf-8")
            try:
                other_spec = next(t for t in self.tr_batch["tests"] if t["id"] == other_id)["outputs"][0]
                bad_t = tensorfile.Tensor(
                    other_spec["dtype"],
                    tuple(other_spec["shape"]),
                    TL_TESTS._pack_constant(other_spec["dtype"], other_spec["shape"], 999.0),
                )
                d_bad = tensorfile.write(tr_other, bad_t)
                m = json.loads(orig_tr_other_meta)
                m["outputs"]["out/out.tensor"] = d_bad
                write_json(tr_other_meta, m)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = TR_JUDGE.main([str(tr_raw), "--request-commit", SHA_TR])
                self.assertEqual(rc, 1)
                self.assertFalse(TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)["all_agreed"])
            finally:
                tr_other.write_bytes(orig_tr_other)
                tr_other_meta.write_text(orig_tr_other_meta, encoding="utf-8")

            # 5) Wrong-cause compile error on TileLang welford_twopass STILL FAILS
            wid0 = "welford/welford_twopass/single_row"
            w_stderr = tl_raw / wid0 / "stderr.log"
            orig_w = w_stderr.read_text(encoding="utf-8")
            try:
                w_stderr.write_text(f"{TL_RUNNER.COMPILE_ERROR_TAG} for {wid0}: unrelated error\n", encoding="utf-8")
                rep_wc = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
                self.assertFalse(rep_wc["all_agreed"])
                row = next(r for r in rep_wc["rows"] if r["id"] == wid0)
                self.assertEqual(row["classification"], "tilelang_compile_rejected")
            finally:
                w_stderr.write_text(orig_w, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
