#!/usr/bin/env python3
"""Unit tests for scripts/gen_finding_records.py (#1708, DL-58)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_finding_records as gfr  # noqa: E402


class FindingRecordsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = gfr.generate_records(ROOT)
        cls.by_id = {r["id"]: r for r in cls.payload["records"]}

    def test_summary_counts_match_dl60(self) -> None:
        s = self.payload["summary"]
        self.assertEqual(s["total"], 29)
        self.assertEqual(s["by_class"]["model counterexample"], 9)
        self.assertEqual(s["by_class"]["undocumented reliance"], 13)
        self.assertEqual(s["by_class"]["observed failure"], 2)
        self.assertEqual(s["by_class"]["source-read defect"], 5)
        self.assertEqual(s["model_counterexample_subtypes"], {"1a": 4, "1b": 5})
        self.assertEqual(s["with_negative_theorem"], 9)
        self.assertEqual(s["without_negative_theorem"], 20)
        self.assertEqual(s["paper_bug_table"], 11)

    def test_all_counterexamples_use_typed_body_ast_map(self) -> None:
        expected_lines = {
            "F01": [
                ("tutorials/01-distributed-notify-wait.py", [109, 116], "typed_body_script"),
                ("tutorials/01-distributed-notify-wait.py", [126, 133], "typed_body_script"),
                ("tutorials/01-distributed-notify-wait.py", [102, 104], "typed_body_script"),
                ("tutorials/01-distributed-notify-wait.py", [135, 135], "typed_body_script"),
            ],
            "F02": [
                ("tutorials/02-intra-node-allgather.py", [123, 131], "typed_body_script"),
                ("tutorials/02-intra-node-allgather.py", [123, 131], "typed_body_script"),
            ],
            "F04": [
                ("tutorials/04-deepseek-infer-all2all.py", [357, 357], "typed_body_script"),
                ("tutorials/04-deepseek-infer-all2all.py", [366, 368], "typed_body_script"),
            ],
            "F05": [
                ("python/triton_dist/kernels/nvidia/common_ops.py", [241, 241], "python_host_ast"),
                ("python/triton_dist/kernels/nvidia/common_ops.py", [196, 196], "python_ast"),
                ("python/triton_dist/kernels/nvidia/common_ops.py", [177, 177], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/common_ops.py", [178, 179], "typed_body_script"),
            ],
            "F06": [
                ("python/triton_dist/kernels/nvidia/all_to_all_single_2d.py", [67, 72], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/all_to_all_single_2d.py", [107, 109], "typed_body_script"),
            ],
            "F07": [
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [243, 243], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [246, 246], "typed_body_script"),
            ],
            "F08": [
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [583, 583], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [611, 611], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [238, 238], "python_ast"),
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [920, 920], "python_host_ast"),
                ("python/triton_dist/kernels/nvidia/moe_reduce_rs.py", [945, 945], "python_host_ast"),
            ],
            "F09": [
                ("python/triton_dist/kernels/nvidia/moe_reduce_ar.py", [614, 614], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/moe_reduce_ar.py", [640, 640], "typed_body_script"),
            ],
            "F11": [
                ("python/triton_dist/kernels/nvidia/allgather_group_gemm.py", [606, 606], "typed_body_script"),
                ("python/triton_dist/kernels/nvidia/allgather_group_gemm.py", [607, 607], "typed_body_script"),
            ],
        }
        for fid, expected in expected_lines.items():
            rec = self.by_id[fid]
            self.assertTrue(rec["has_negative_theorem"], fid)
            self.assertEqual(rec["class"], "model counterexample", fid)
            self.assertIsNotNone(rec["theorem_name"], fid)
            self.assertIsNotNone(rec["launch"], fid)
            self.assertIsNotNone(rec["schedule"], fid)
            self.assertIsNotNone(rec["cell"], fid)
            actual = [(a["source_file"], a["lines"], a["derivation"]) for a in rec["conflicting_accesses"]]
            self.assertEqual(actual, expected, fid)

    def test_findings_without_theorem_are_explicitly_marked(self) -> None:
        no_thm = [r for r in self.payload["records"] if not r["has_negative_theorem"]]
        self.assertEqual(len(no_thm), 20)
        for rec in no_thm:
            self.assertNotEqual(rec["class"], "model counterexample")
            self.assertIsNone(rec["theorem_name"], rec["id"])
            self.assertIsNone(rec["launch"], rec["id"])
            self.assertIsNone(rec["schedule"], rec["id"])
            self.assertIsNotNone(rec["schedule_note"], rec["id"])

    def test_no_trail_launch_resolves_exact_namespace_line(self) -> None:
        f06 = self.by_id["F06"]
        self.assertEqual(f06["launch"]["qualified_name"], "VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.launch")
        self.assertEqual(f06["launch"]["line"], 714)

    def test_multi_range_excerpt_attribution_map(self) -> None:
        attr = gfr.parse_source_attribution(ROOT, "bench/dist/tutorials/T06/common_ops_fallback.py")
        self.assertEqual(attr.upstream_path, "python/triton_dist/kernels/nvidia/common_ops.py")
        self.assertEqual(attr.line_map[5], 172)
        self.assertEqual(attr.line_map[10], 177)
        self.assertEqual(attr.line_map[17], 184)
        self.assertEqual(attr.line_map[29], 196)
        self.assertEqual(attr.line_map[32], 227)
        self.assertEqual(attr.line_map[46], 241)
        self.assertEqual(attr.line_map[67], 262)

    def test_committed_artifacts_match_generator(self) -> None:
        expected_json = gfr.render_json(self.payload)
        expected_md = gfr.render_markdown(self.payload)
        self.assertEqual(gfr.JSON_OUT.read_bytes(), expected_json)
        self.assertEqual(gfr.MD_OUT.read_bytes(), expected_md)
        # Round-trip JSON validity
        parsed = json.loads(gfr.JSON_OUT.read_text(encoding="utf-8"))
        self.assertEqual(len(parsed["records"]), 29)

    def test_red_typed_body_mutation_breaks_ast_match(self) -> None:
        """RED check: perturbing a typed body statement must fail AST matching against pinned Python."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            lean_rel = "bench/dist/tutorials/T01/Kernels.lean"
            py_rel = "bench/dist/tutorials/T01/01-distributed-notify-wait.py"
            (tmp_root / lean_rel).parent.mkdir(parents=True, exist_ok=True)
            mutated_lean = (ROOT / lean_rel).read_text(encoding="utf-8").replace(
                'token = dl.wait(signal_ptr + queue_offset, 1, "gpu", "acquire", waitValue=queue_repeat * 2 + 1)',
                'token = dl.wait(signal_ptr + queue_offset, 1, "sys", "acquire", waitValue=queue_repeat * 2 + 1)',
                1,
            )
            (tmp_root / lean_rel).write_text(mutated_lean, encoding="utf-8")
            shutil.copy2(ROOT / py_rel, tmp_root / py_rel)
            shutil.copy2(ROOT / (py_rel + ".attribution"), tmp_root / (py_rel + ".attribution"))

            with self.assertRaises(ValueError) as ctx:
                gfr.map_typed_body_access_to_python(
                    root=tmp_root,
                    lean_rel=lean_rel,
                    def_name="producer_consumer_kernel",
                    typed_selector={"kind": "call_stmt", "callee": "dl.wait", "must_contain": ["'sys'", "queue_repeat * 2 + 1"]},
                    vendored_py_rel=py_rel,
                    py_scope="producer_consumer_kernel",
                )
            self.assertIn("expected 1 exact AST match", str(ctx.exception))

    def test_red_k8_scale_mask_mutation_breaks_ast_match(self) -> None:
        """RED check: adding a row bound in typed body `_quant_kernel` must fail matching pinned Python."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            lean_rel = "bench/dist/tutorials/T04/QuantKernels.lean"
            py_rel = "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py"
            (tmp_root / lean_rel).parent.mkdir(parents=True, exist_ok=True)
            mutated_lean = (ROOT / lean_rel).read_text(encoding="utf-8").replace(
                "scale_mask = tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i",
                "scale_mask = (off_m[:, None] < m) and (tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i)",
                1,
            )
            (tmp_root / lean_rel).write_text(mutated_lean, encoding="utf-8")
            shutil.copy2(ROOT / py_rel, tmp_root / py_rel)
            shutil.copy2(ROOT / (py_rel + ".attribution"), tmp_root / (py_rel + ".attribution"))

            with self.assertRaises(ValueError) as ctx:
                gfr.map_typed_body_access_to_python(
                    root=tmp_root,
                    lean_rel=lean_rel,
                    def_name="_quant_kernel",
                    typed_selector={"kind": "assign", "target": "scale_mask", "must_contain": ["NUM_GROUPS - i"]},
                    vendored_py_rel=py_rel,
                    py_scope="_quant_kernel",
                )
            self.assertIn("expected 1 exact AST match", str(ctx.exception))

    def test_red_nonexistent_theorem_fails_verification(self) -> None:
        """RED check: citing a nonexistent Lean theorem or wrong namespace must fail."""
        with self.assertRaises(ValueError):
            gfr.verify_lean_decl(
                ROOT,
                "bench/dist/tutorials/T02/OriginalRace.lean",
                "nonexistent_theorem_name",
                "VeriTile.Bench.T02.RouteB.Dispatch.nonexistent_theorem_name",
                ("theorem", "lemma"),
            )
        with self.assertRaises(ValueError):
            gfr.verify_lean_decl(
                ROOT,
                "bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean",
                "quant_pinned_launch_clobbers_oob",
                "VeriTile.Bench.T04.Proofs.QuantFinalMemory.WrongNs.quant_pinned_launch_clobbers_oob",
                ("theorem", "lemma"),
            )

    def test_red_invalid_payload_rejected(self) -> None:
        bad = copy.deepcopy(self.payload)
        bad["records"][0]["has_negative_theorem"] = False
        with self.assertRaises(ValueError):
            gfr.validate_payload(bad)

        bad2 = copy.deepcopy(self.payload)
        for a in bad2["records"][0]["conflicting_accesses"]:
            a["derivation"] = "manual_source_citation"
        with self.assertRaises(ValueError):
            gfr.validate_payload(bad2)

    def test_cli_check_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/gen_finding_records.py"), "--check"],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("29 finding records verified", res.stdout)


if __name__ == "__main__":
    unittest.main()
