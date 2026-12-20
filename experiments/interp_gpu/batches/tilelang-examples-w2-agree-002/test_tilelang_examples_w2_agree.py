"""CPU-only unit tests for `tilelang-examples-w2-agree-002` (Issue #235 / #2372 Wave 2).

Covers:
1. Protocol 1 `mode: "agree"` `batch.json` freshness, `gpurun.run.load_batch`,
   byte-identical input/output matching against `tilelang-examples-w2-002`, and
   `original` / `candidate` launch validation.
2. Tier-A F1 Lean-tied concrete value checks for every Wave 2 agree pair family
   (`RowWiseSum`, `RowWiseMax`, `SoftmaxStable`, `OnlineSoftmax`, `StableLogSumExp`,
   `Welford`).
3. Tier-A F2 forbidden-outcome judge tests looping over ALL 13/13 pairs in
   `batch["tests"]` (and every output tensor `mean`, `m2`, `var` for multi-output
   Welford) on BOTH `candidate` AND `original` sides!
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


AG_RUNNER = _load("tilelang_examples_w2_agree_002_runner_test", HERE / "runner.py")
AG_JUDGE = _load("tilelang_examples_w2_agree_002_judge_test", HERE / "judge.py")
TL_DIR = HERE.parent / AG_RUNNER.TILELANG_COMPARE_BATCH_ID
TL_RUNNER = _load("tilelang_examples_w2_002_runner_from_ag", TL_DIR / "runner.py")
TL_TESTS = _load("tilelang_examples_w2_002_tests_from_ag", TL_DIR / "test_tilelang_examples_w2.py")
CASES = AG_RUNNER.CASES

SHA = "e" * 40


class Wave2AgreeBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = AG_RUNNER.build_batch()
        cls.tl_batch = TL_RUNNER.build_batch()
        cls.on_disk = gpurun_run.load_batch(HERE)
        cls.ref_cache = {}
        tl_by_id = {t["id"]: t for t in cls.tl_batch["tests"]}
        for pair in CASES.AGREE_PAIRS:
            orig_id = pair["original_case_id"]
            cls.ref_cache[pair["id"]] = TL_TESTS._eval_torch_ref_for_test(
                tl_by_id[orig_id], CASES.CASE_BY_ID[orig_id]
            )

    def _build_bundle(self, raw: Path) -> None:
        manifest_tests = {}
        write_json(raw / "env.json", TL_TESTS._fake_env())
        for test in self.batch["tests"]:
            pid = test["id"]
            tdir = raw / pid
            tdir.mkdir(parents=True, exist_ok=True)
            inputs_meta = {
                inp["name"]: {
                    "match": True,
                    "sha256": inp["sha256"],
                    "expected_sha256": inp["sha256"],
                }
                for inp in test["inputs"]
            }
            ref_tensors = self.ref_cache[pid]
            outputs_meta = {}
            (tdir / "original").mkdir(parents=True, exist_ok=True)
            (tdir / "candidate").mkdir(parents=True, exist_ok=True)
            for out_spec in test["outputs"]:
                name = out_spec["name"]
                orig_d = tensorfile.write(tdir / "original" / f"{name}.tensor", ref_tensors[name])
                cand_d = tensorfile.write(tdir / "candidate" / f"{name}.tensor", ref_tensors[name])
                outputs_meta[f"original/{name}.tensor"] = orig_d
                outputs_meta[f"candidate/{name}.tensor"] = cand_d

            meta = {
                "status": "ok",
                "repeats": 1,
                "inputs": inputs_meta,
                "outputs": outputs_meta,
                "compile_options": test["launch"]["compile_options"],
                "platform": TL_TESTS._fake_platform(),
            }
            write_json(tdir / "meta.json", meta)
            manifest_tests[pid] = "ok"

        manifest = {
            "batch_id": self.batch["batch_id"],
            "protocol": self.batch["protocol"],
            "mode": self.batch["mode"],
            "request_commit": SHA,
            "started": "2026-12-20T00:00:00Z",
            "finished": "2026-12-20T00:01:00Z",
            "env_mismatch": [],
            "limits_exceeded": False,
            "tests": manifest_tests,
        }
        write_json(raw / "manifest.json", manifest)
        (raw / "DONE").write_text("", encoding="utf-8")

    def test_manifest_matches_builder_and_compare_batch_inputs(self):
        self.assertEqual(self.on_disk, self.batch)
        self.assertEqual(self.batch["batch_id"], "tilelang-examples-w2-agree-002")
        self.assertEqual(self.batch["supersedes"], "tilelang-examples-w2-agree-001")
        self.assertEqual(self.batch["mode"], "agree")
        self.assertEqual(len(self.batch["tests"]), 13)

        tl_by_id = {t["id"]: t for t in self.tl_batch["tests"]}
        for test in self.batch["tests"]:
            orig_id = test["launch"]["original_case_id"]
            cand_id = test["launch"]["candidate_case_id"]
            self.assertEqual(test["inputs"], tl_by_id[orig_id]["inputs"])
            self.assertEqual(test["inputs"], tl_by_id[cand_id]["inputs"])
            self.assertEqual(test["outputs"], tl_by_id[orig_id]["outputs"])
            self.assertEqual(test["outputs"], tl_by_id[cand_id]["outputs"])
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})

    def test_entry_routing_and_launch_drift_rejected(self):
        pair = CASES.AGREE_PAIRS[0]
        launch = AG_RUNNER.expected_launch(pair)
        seen = []
        with patch.object(AG_RUNNER.TL_RUNNER, "execute_case", side_effect=lambda s, i, o: seen.append(s["id"])):
            AG_RUNNER.original({}, {}, launch)
            AG_RUNNER.candidate({}, {}, launch)
        self.assertEqual(seen, [pair["original_case_id"], pair["candidate_case_id"]])

        bad = dict(launch, original_op="bogus")
        with self.assertRaises(ValueError):
            AG_RUNNER.original({}, {}, bad)

    def test_lean_value_witness_ties_for_all_agree_pair_families(self):
        """Tier-A F1: Verify original and candidate ops agree on concrete Lean witnesses."""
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

        # K-L.3 RowWiseSum vs reversed (reduce/Check.lean#L9-L15,L41-L48)
        rows_r = [[47.0, 47.0, 47.0, 47.0, 47.0], [-3.0, -1.0, -5.0, 47.0, 47.0]]
        self.assertEqual(
            _eval("row_wise_sum", {"m": 2, "n": 5, "b": 3}, rows_r, {"out": ((2,), "float32")})["out"][1],
            -9.0,
        )
        self.assertEqual(
            _eval("row_wise_sum_reversed", {"m": 2, "n": 5, "b": 3}, rows_r, {"out": ((2,), "float32")})["out"][1],
            -9.0,
        )
        # K-L.3 RowWiseMax vs inlined
        self.assertEqual(
            _eval("row_wise_max", {"m": 2, "n": 5, "b": 3}, rows_r, {"out": ((2,), "float32")})["out"][1],
            -1.0,
        )
        self.assertEqual(
            _eval("row_wise_max_inlined", {"m": 2, "n": 5, "b": 3}, rows_r, {"out": ((2,), "float32")})["out"][1],
            -1.0,
        )
        # K-L.4 Softmax pairs (equiv/Check.lean#L445-L470,L533-L577)
        rows_s = [[0.0, 0.0], [0.0, math.log(3.0)]]
        for op in ("naive_softmax", "stable_softmax"):
            self.assertEqual(_eval(op, {"m": 2, "b": 2}, rows_s, {"out": ((2, 2), "bfloat16")})["out"][1], [0.25, 0.75])
        for op in ("batch_softmax", "online_softmax"):
            got = _eval(op, {"m": 2, "b": 2}, rows_s, {"out": ((2, 2), "float32")})["out"][1]
            self.assertAlmostEqual(got[0], 0.25, places=6)
            self.assertAlmostEqual(got[1], 0.75, places=6)
        # K-L.5 LogSumExp pairs (logsumexp/Check.lean#L44-L60,L86-L121)
        rows_l = [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]
        exp_l = [TL_TESTS._to_bf16(math.log(3.0)), TL_TESTS._to_bf16(2.0 + math.log(3.0))]
        for op in ("direct_logsumexp", "stable_logsumexp", "guarded_logsumexp"):
            self.assertEqual(_eval(op, {"m": 2, "n": 3}, rows_l, {"out": ((2,), "bfloat16")})["out"], exp_l)
        # K-L.5 Welford pairs (welford/Check.lean#L42-L63,L86-L137)
        rows_w = [[1.0, 3.0, 5.0, 7.0], [2.0, 2.0, 6.0, 10.0]]
        for op in ("welford_online", "welford_twopass"):
            got = _eval(op, {"m": 2, "n": 4}, rows_w, {"mean": ((2,), "bfloat16"), "m2": ((2,), "float32"), "var": ((2,), "bfloat16")})
            self.assertEqual(got, {"mean": [4.0, 5.0], "m2": [20.0, 44.0], "var": [5.0, 11.0]})

    def test_baseline_passes_and_renders_markdown(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            rep = AG_JUDGE.judge(raw, SHA)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["total_pairs"], 13)
            # 11 single-output pairs + 2 Welford 3-output pairs = 17 rows
            self.assertEqual(len(rep["rows"]), 17)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = AG_JUDGE.main([str(raw), "--request-commit", SHA, "--format", "markdown"])
            self.assertEqual(rc, 0)
            self.assertIn("`tilelang-examples-w2-agree-002`", buf.getvalue())

    def test_forbidden_outcome_every_pair_both_sides_rejected(self):
        """Tier-A F2: Corrupting ANY of the 13 pairs (candidate OR original, every output) fails the judge."""
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            self.assertTrue(AG_JUDGE.judge(raw, SHA)["passed"])
            self.assertEqual(len(self.batch["tests"]), 13)

            checked = 0
            with patch.object(AG_JUDGE.RUNNER, "build_batch", return_value=self.batch):
                for test in self.batch["tests"]:
                    pid = test["id"]
                    for out_spec in test["outputs"]:
                        name = out_spec["name"]
                        bad_tensor = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            TL_TESTS._pack_constant(out_spec["dtype"], out_spec["shape"], 999.0),
                        )
                        for side in ("candidate", "original"):
                            out_path = raw / pid / side / f"{name}.tensor"
                            orig_bytes = out_path.read_bytes()
                            try:
                                tensorfile.write(out_path, bad_tensor)
                                with self.subTest(pair=pid, output=name, side=side):
                                    rep = AG_JUDGE.judge(raw, SHA)
                                    self.assertFalse(rep["passed"])
                                    row = next(
                                        r
                                        for r in rep["rows"]
                                        if r["test"] == pid and r["output"] == name
                                    )
                                    self.assertFalse(row["passed"])
                                    self.assertGreater(row["gate"], 0)
                            finally:
                                out_path.write_bytes(orig_bytes)
                    checked += 1

            self.assertEqual(checked, 13)

    def test_welford_twopass_compile_refusal_boundary_and_other_failures(self):
        """Issue #2372: welford/online_vs_twopass/* ones_f refusal is reported apart from agree/disagree as compile_refusal; any other pair failure still fails."""
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)

            manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
            for pid in sorted(CASES.STATED_COMPILE_REFUSAL_PAIR_IDS):
                pdir = raw / pid
                meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
                meta["status"] = "compile_error"
                meta["exit_code"] = gpurun_run.COMPILE_ERROR_EXIT
                meta["outputs"] = {}
                write_json(pdir / "meta.json", meta)
                (pdir / "stderr.log").write_text(
                    "tvm.error.InternalError: Check failed: layout_map.count(buffer) != 0 (0 vs. 0) : "
                    f"{CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE}.\n"
                    "  --> <repo>/bench/tilelang/examples/welford/kernels.py:93:1\n"
                    "     |\n"
                    " 93 |         ones_f = T.alloc_fragment([N], T.float32)\n"
                    "     |         ^\n\n"
                    "The above exception was the direct cause of the following exception:\n"
                    f"tilelang_examples_w2_002_runner.{TL_RUNNER.COMPILE_ERROR_TAG} for {pid}\n",
                    encoding="utf-8",
                )
                manifest["tests"][pid] = "compile_error"
            write_json(raw / "manifest.json", manifest)

            rep = AG_JUDGE.judge(raw, SHA)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["agree_count"], 11)
            self.assertEqual(rep["boundary_count"], 2)
            self.assertEqual(rep["disagree_count"], 0)
            self.assertEqual(rep["counts"]["compile_refusal"], 2)
            for pid in CASES.STATED_COMPILE_REFUSAL_PAIR_IDS:
                row = next(r for r in rep["rows"] if r["test"] == pid)
                self.assertEqual(row["classification"], "compile_refusal")
                self.assertTrue(row["stated_boundary"])
                self.assertFalse(row["passed"])
                self.assertTrue(row["error_summary"].startswith("tvm.error.InternalError:"), row["error_summary"])
                self.assertIn(CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE, row["error_summary"])
                self.assertNotIn("^", row["error_summary"])

            # CLI exit code is 0 and markdown mentions compile_refusal
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = AG_JUDGE.main([str(raw), "--request-commit", SHA, "--format", "markdown"])
            self.assertEqual(rc, 0)
            self.assertIn("`compile_refusal`", buf.getvalue())

            # 1) Real disagreement on another pair STILL FAILS (exit 1)
            other_pid = "reduce/row_wise_max_vs_inlined/normal"
            cand_path = raw / other_pid / "candidate/out.tensor"
            orig_cand = cand_path.read_bytes()
            try:
                bad_t = tensorfile.Tensor("fp32", (4,), TL_TESTS._pack_constant("fp32", [4], 999.0))
                tensorfile.write(cand_path, bad_t)
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc_bad = AG_JUDGE.main([str(raw), "--request-commit", SHA])
                self.assertEqual(rc_bad, 1)
                rep_bad = json.loads(buf2.getvalue())
                self.assertFalse(rep_bad["passed"])
                self.assertEqual(rep_bad["disagree_count"], 1)
                row = next(r for r in rep_bad["rows"] if r["test"] == other_pid)
                self.assertEqual(row["classification"], "numerical_mismatch")
            finally:
                cand_path.write_bytes(orig_cand)

            # 2) Wrong-cause compile error on welford/online_vs_twopass/single_row STILL FAILS
            pid0 = "welford/online_vs_twopass/single_row"
            w_stderr = raw / pid0 / "stderr.log"
            orig_w_stderr = w_stderr.read_text(encoding="utf-8")
            try:
                w_stderr.write_text(f"{TL_RUNNER.COMPILE_ERROR_TAG} for {pid0}: unrelated error\n", encoding="utf-8")
                rep_wc = AG_JUDGE.judge(raw, SHA)
                self.assertFalse(rep_wc["passed"])
                row = next(r for r in rep_wc["rows"] if r["test"] == pid0)
                self.assertEqual(row["classification"], "compile_rejected")
            finally:
                w_stderr.write_text(orig_w_stderr, encoding="utf-8")

            # 3) Compile error on another pair (even with ones_f text!) STILL FAILS
            o_meta_path = raw / other_pid / "meta.json"
            orig_o_meta = o_meta_path.read_text(encoding="utf-8")
            orig_manifest_text = (raw / "manifest.json").read_text(encoding="utf-8")
            try:
                om = json.loads(orig_o_meta)
                om["status"] = "compile_error"
                om["exit_code"] = gpurun_run.COMPILE_ERROR_EXIT
                om["outputs"] = {}
                write_json(o_meta_path, om)
                (raw / other_pid / "stderr.log").write_text(
                    f"{CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE}\n{TL_RUNNER.COMPILE_ERROR_TAG} for {other_pid}\n",
                    encoding="utf-8",
                )
                mm = json.loads(orig_manifest_text)
                mm["tests"][other_pid] = "compile_error"
                write_json(raw / "manifest.json", mm)
                rep_op = AG_JUDGE.judge(raw, SHA)
                self.assertFalse(rep_op["passed"])
                row = next(r for r in rep_op["rows"] if r["test"] == other_pid)
                self.assertEqual(row["classification"], "compile_rejected")
            finally:
                o_meta_path.write_text(orig_o_meta, encoding="utf-8")
                (raw / "manifest.json").write_text(orig_manifest_text, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
