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
        self.assertEqual(s["total"], 36)
        self.assertEqual(s["signed_classes_total"], 36)
        self.assertEqual(s["pending_owner"], 0)
        self.assertEqual(s["by_class"]["model counterexample"], 12)
        self.assertEqual(s["by_class"]["undocumented reliance"], 15)
        self.assertEqual(s["by_class"]["observed failure"], 5)
        self.assertEqual(s["by_class"]["source-read defect"], 4)
        self.assertEqual(s["model_counterexample_subtypes"], {"1a": 3, "1b": 9})
        self.assertEqual(s["with_negative_theorem"], 15)
        self.assertEqual(s["without_negative_theorem"], 21)
        self.assertEqual(s["paper_bug_table"], 17)

    def test_volatile_offset_loads_withdrawn(self) -> None:
        # #1798 retires F22 without reassigning the other manual citations; #2132 adds F34 for K23 DD:70.
        self.assertNotIn("F22", self.by_id)
        self.assertNotIn("F22", gfr.FINDING_ANCHORS)
        self.assertIn("F34", self.by_id)
        self.assertEqual(self.by_id["F34"]["class"], "undocumented reliance")
        self.assertEqual(self.by_id["F34"]["kernel"], "K23 notify_dispatch_main")
        manual = {key for key, rec in self.by_id.items() if rec["access_line_source"] == "manual_source_read"}
        self.assertEqual(manual, {"F21", "F27", "F34", "N3"})
        self.assertEqual(self.payload["summary"]["by_access_line_source"]["manual_source_read"], 4)
        text = gfr.render_markdown(self.payload).decode("utf-8")
        self.assertNotIn("DD:432", text)
        self.assertNotIn("DD:674", text)
        self.assertIn(
            "F22 (K25/K26 `volatile` offset loads) was withdrawn on #1798 (owner list 40 item 7) "
            "and retained as [ML2](ModelLimitations.md#ml2-volatile-offset-loads-in-k25-and-k26). Identifiers are never reused.",
            text,
        )

    def test_class_status_and_pending_owner_markings(self) -> None:
        signed_recs = [r for r in self.payload["records"] if r["class_status"] == "signed"]
        pending_recs = [r for r in self.payload["records"] if r["class_status"] == "pending owner"]
        self.assertEqual(len(signed_recs), 36)
        self.assertEqual(pending_recs, [])
        # Owner list 38 item 4 (2026-12-15): K19 N4 is a candidate again; D3 one CTA added under owner list 36.
        srd = [r["id"] for r in signed_recs if r["class"] == "source-read defect"]
        self.assertEqual(srd, ["N6", "N2", "N3", "N7"])
        self.assertNotIn("N4", self.by_id)
        for r in signed_recs:
            self.assertIn(r["class"], gfr.SIGNED_CLASSES)

        md = gfr.MD_OUT.read_text(encoding="utf-8")
        self.assertIn("36 signed + 0 pending owner = 36", md)
        self.assertIn(gfr.SOURCE_READ_DEFECT_QUALIFIER, md)
        for lineno, line in enumerate(md.splitlines(), 1):
            if "source-read defect" in line:
                self.assertNotIn("proposed", line, f"FindingRecords.md:{lineno} still calls `source-read defect` proposed")
                self.assertNotIn(gfr.PENDING_OWNER_QUALIFIER, line, f"FindingRecords.md:{lineno}")

    def test_localisation_boundary_and_1b_notes(self) -> None:
        md = gfr.MD_OUT.read_text(encoding="utf-8")
        self.assertIn("## What this catalogue does not establish", md)
        boundary_idx = md.index("## What this catalogue does not establish")
        summary_idx = md.index("## Summary")
        self.assertLess(boundary_idx, summary_idx)
        boundary_sec = md[boundary_idx:summary_idx]
        self.assertIn("hand-written per finding", boundary_sec)
        self.assertIn("theorem statements are not parsed or checked", boundary_sec)
        self.assertIn("no mechanical link between the hand-written model and the typed body", boundary_sec)
        self.assertIn("Localisation from a refuting run or failed proof to a source line is not automatic", boundary_sec)

        for fid in ("N1", "N5", "F05", "F06", "F28", "F07", "F08", "F11", "F31", "F32", "F33"):
            rec = self.by_id[fid]
            if fid in ("F05", "F06"):
                # Observed failures (owner list 74) keep their 1b negative theorems in `reading`.
                self.assertIsNone(rec["class_subtype"], fid)
                self.assertIn("model counterexample 1b", rec["reading"], fid)
            else:
                self.assertEqual(rec["class_subtype"], "1b", fid)
            self.assertIn("no mechanical link", rec["notes"], fid)
            self.assertIn("hand-written", rec["notes"], fid)

        # N5 exact corrected wording
        self.assertIn("PE 0 returns early with stale output; PE 2 stalls", self.by_id["N5"]["schedule"])
        self.assertIn("PE 0 returns early with stale output; PE 2 stalls", self.by_id["N5"]["notes"])

    def test_all_counterexamples_use_mechanical_ast_map(self) -> None:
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
            "N1": [
                ("tutorials/03-inter-node-allgather.py", [277, 277], "python_host_ast"),
                ("tutorials/03-inter-node-allgather.py", [72, 76], "typed_body_script"),
                ("tutorials/03-inter-node-allgather.py", [150, 154], "typed_body_script"),
            ],
            "N5": [
                ("tutorials/03-inter-node-allgather.py", [69, 76], "typed_body_script"),
                ("tutorials/03-inter-node-allgather.py", [149, 154], "typed_body_script"),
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
            "F28": [
                ("python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py", [139, 139], "python_ast"),
                ("python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py", [142, 142], "python_ast"),
                ("python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py", [272, 272], "python_ast"),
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
            "F31": [
                ("python/triton_dist/kernels/nvidia/allreduce.py", [629, 629], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [634, 634], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [639, 639], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [646, 646], "python_ast"),
            ],
            "F32": [
                ("python/triton_dist/kernels/nvidia/allreduce.py", [464, 464], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [466, 466], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [494, 501], "python_ast"),
            ],
            "F33": [
                ("python/triton_dist/kernels/nvidia/allreduce.py", [291, 291], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [324, 325], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [303, 304], "python_ast"),
                ("python/triton_dist/kernels/nvidia/allreduce.py", [312, 312], "python_ast"),
            ],
        }
        self.assertEqual(len(expected_lines), 15)
        for fid, expected in expected_lines.items():
            rec = self.by_id[fid]
            self.assertTrue(rec["has_negative_theorem"], fid)
            expected_class = "observed failure" if fid in ("F04", "F05", "F06") else "model counterexample"
            self.assertEqual(rec["class"], expected_class, fid)
            self.assertIsNotNone(rec["theorem_name"], fid)
            self.assertIsNotNone(rec["launch"], fid)
            self.assertIsNotNone(rec["schedule"], fid)
            self.assertIsNotNone(rec["cell"], fid)
            actual = [(a["source_file"], a["lines"], a["derivation"]) for a in rec["conflicting_accesses"]]
            self.assertEqual(actual, expected, fid)

    def test_step1_reread_additions_match_ledger(self) -> None:
        # (a) K6 HIDDEN % 512 vs host % 128
        n6 = self.by_id["N6"]
        self.assertEqual(n6["class"], "source-read defect")
        self.assertEqual(n6["class_status"], "signed")
        self.assertEqual(
            [(a["lines"], a["derivation"]) for a in n6["conflicting_accesses"]],
            [
                ([189, 190], "python_ast"),
                ([199, 199], "python_ast"),
                ([208, 208], "python_ast"),
                ([209, 210], "python_ast"),
                ([464, 464], "python_host_ast"),
            ],
        )
        # D3 one CTA (owner list 36 condition): pinned lines, vendored copy offset +3
        n7 = self.by_id["N7"]
        self.assertEqual(n7["class"], "source-read defect")
        self.assertFalse(n7["has_negative_theorem"])
        self.assertEqual(n7["pin"]["commit"][:7], "7908e4e")
        self.assertEqual(
            [(a["lines"], a["derivation"]) for a in n7["conflicting_accesses"]],
            [
                ([183, 231], "python_ast"),
                ([215, 221], "python_ast"),
                ([226, 231], "python_ast"),
                ([278, 278], "python_ast"),
                ([291, 292], "python_ast"),
                ([299, 304], "python_ast"),
                ([528, 528], "python_host_ast"),
                ([529, 529], "python_host_ast"),
            ],
        )
        # (b) D3 LIT-c08 / D2 third-rank mixed-fabric visibility
        f30 = self.by_id["F30"]
        self.assertEqual(f30["class"], "undocumented reliance")
        self.assertEqual(f30["reading"], "LIT-c08, D2")
        self.assertEqual([a["lines"] for a in f30["conflicting_accesses"]], [[215, 221], [299, 304]])
        # (c) D3 second LIT-b07 wait on exchange_meta_signal
        f29 = self.by_id["F29"]
        self.assertEqual(f29["class"], "undocumented reliance")
        self.assertEqual(f29["reading"], "LIT-b07, E-NV12")
        self.assertEqual([a["lines"] for a in f29["conflicting_accesses"]], [[185, 193], [194, 202], [236, 237]])
        # (d) D3 L139 .plainZero race
        f28 = self.by_id["F28"]
        self.assertEqual(f28["class"], "model counterexample")
        self.assertEqual(f28["class_subtype"], "1b")
        self.assertEqual(f28["reading"], "reach .ownRank under D2")
        self.assertEqual(
            [t["name"] for t in f28["theorem_name"]],
            ["plainZero_ownRank_race_and_not_drf", "d3_plainZero_ownRank_race_client"],
        )
        self.assertEqual(
            f28["launch"]["qualified_name"],
            "VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank.d3ReuseOwnRankLaunch",
        )

    def test_findings_without_theorem_are_explicitly_marked(self) -> None:
        no_thm = [r for r in self.payload["records"] if not r["has_negative_theorem"]]
        self.assertEqual(len(no_thm), 21)
        for rec in no_thm:
            self.assertNotEqual(rec["class"], "model counterexample")
            self.assertIsNone(rec["theorem_name"], rec["id"])
            self.assertIsNone(rec["launch"], rec["id"])
            self.assertIsNone(rec["schedule"], rec["id"])
            self.assertIsNotNone(rec["schedule_note"], rec["id"])

    def test_no_trail_launch_resolves_exact_namespace_anchor(self) -> None:
        f06 = self.by_id["F06"]
        self.assertEqual(f06["launch"]["qualified_name"], "VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.launch")
        self.assertEqual(f06["launch"]["kind"], "def")
        self.assertNotIn("line", f06["launch"])
        line, kind = gfr.locate_lean_decl(
            ROOT,
            f06["launch"]["file"],
            f06["launch"]["name"],
            f06["launch"]["qualified_name"],
            ("def", "abbrev"),
        )
        self.assertEqual(kind, "def")
        self.assertGreater(line, 0)

    def test_no_volatile_lean_line_numbers_in_artifacts(self) -> None:
        for rec in self.payload["records"]:
            for acc in rec["conflicting_accesses"]:
                tb = acc["typed_body"]
                if tb is not None:
                    self.assertNotIn("lean_def_line", tb, rec["id"])
                    self.assertNotIn("lean_stmt_line", tb, rec["id"])
                    self.assertTrue(tb["def_name"], rec["id"])
                    self.assertTrue(tb["lean_file"], rec["id"])
                    self.assertTrue(tb["statement"], rec["id"])
            if rec["theorem_name"] is not None:
                for thm in rec["theorem_name"]:
                    self.assertNotIn("line", thm, rec["id"])
                    self.assertIn(thm["kind"], ("theorem", "lemma"), rec["id"])
            if rec["launch"] is not None:
                self.assertNotIn("line", rec["launch"], rec["id"])
                self.assertIn(rec["launch"]["kind"], ("def", "abbrev"), rec["id"])

        md = gfr.MD_OUT.read_text(encoding="utf-8")
        self.assertNotIn(".lean#L", md)
        self.assertNotIn(".lean:L", md)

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
        self.assertEqual(len(parsed["records"]), 36)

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

        bad3 = copy.deepcopy(self.payload)
        bad3["records"][-1]["class_status"] = "pending owner"  # signed class since owner list 38 item 4
        with self.assertRaises(ValueError):
            gfr.validate_payload(bad3)

        bad4 = copy.deepcopy(self.payload)
        bad4["records"][0]["theorem_name"][0]["line"] = 198
        with self.assertRaises(ValueError):
            gfr.validate_payload(bad4)

        bad5 = copy.deepcopy(self.payload)
        bad5["records"][0]["conflicting_accesses"][0]["typed_body"]["lean_stmt_line"] = 33
        with self.assertRaises(ValueError):
            gfr.validate_payload(bad5)

    def _copy_referenced_files_to_temp(self, tmp_root: Path) -> None:
        """Copy all files read by `gen_finding_records.py --check` into `tmp_root`."""
        rel_files: set[str] = {
            "documents/dist/FrozenStatements.tsv",
            "documents/dist/finding_records.json",
            "documents/dist/FindingRecords.md",
            "documents/TargetLedger.md",
        }
        for spec in gfr.build_finding_specs():
            vpath = spec["pin"]["vendored_path"]
            if vpath:
                rel_files.add(vpath)
                if (ROOT / (vpath + ".attribution")).is_file():
                    rel_files.add(vpath + ".attribution")
            for acc in spec["access_specs"]:
                if "lean_file" in acc:
                    rel_files.add(acc["lean_file"])
                if "py_file" in acc:
                    rel_files.add(acc["py_file"])
                    if (ROOT / (acc["py_file"] + ".attribution")).is_file():
                        rel_files.add(acc["py_file"] + ".attribution")
            if spec["theorems"]:
                for _, _, fpath in spec["theorems"]:
                    rel_files.add(fpath)
            if spec["launch"]:
                rel_files.add(spec["launch"]["file"])

        for rel in rel_files:
            dst = tmp_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)

    def test_unrelated_line_insert_above_lean_decl_passes_check(self) -> None:
        """FIX 3: inserting unrelated lines above cited Lean typed body, theorem, and launch passes --check."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self._copy_referenced_files_to_temp(tmp_root)

            # 1. Insert unrelated comment + blank lines + helper def above a cited Lean typed body def
            kernels_path = tmp_root / "bench/dist/tutorials/T01/Kernels.lean"
            kernels_text = kernels_path.read_text(encoding="utf-8")
            marker_def = "def producer_consumer_kernel"
            self.assertIn(marker_def, kernels_text)
            kernels_path.write_text(
                kernels_text.replace(
                    marker_def,
                    "-- unrelated comment inserted above typed body\n"
                    "/- block comment mentioning def producer_consumer_kernel -/\n"
                    "def unrelatedHelperForTest : Nat := 42\n\n" + marker_def,
                    1,
                ),
                encoding="utf-8",
            )

            # 2. Insert unrelated lines above a cited Lean theorem
            race_path = tmp_root / "bench/dist/tutorials/T01/Proofs/OriginalRace.lean"
            race_text = race_path.read_text(encoding="utf-8")
            marker_thm = "theorem original_signal_race"
            self.assertIn(marker_thm, race_text)
            race_path.write_text(
                race_text.replace(
                    marker_thm,
                    "-- unrelated comment above theorem\n\n\n" + marker_thm,
                    1,
                ),
                encoding="utf-8",
            )

            # 3. Insert unrelated lines above a cited Lean launch def (inside nested namespace)
            neg_path = tmp_root / "bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean"
            neg_text = neg_path.read_text(encoding="utf-8")
            marker_ns = "namespace NoTrail"
            self.assertIn(marker_ns, neg_text)
            neg_path.write_text(
                neg_text.replace(
                    marker_ns,
                    "-- unrelated lines shifting NoTrail.launch line number\n\n\n" + marker_ns,
                    1,
                ),
                encoding="utf-8",
            )

            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts/gen_finding_records.py"),
                    "--check",
                    "--root",
                    str(tmp_root),
                ],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("36 finding records verified", res.stdout)

    def test_red_renamed_lean_decl_fails_check(self) -> None:
        """RED check: renaming a cited Lean theorem must fail `--check`."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self._copy_referenced_files_to_temp(tmp_root)
            race_path = tmp_root / "bench/dist/tutorials/T01/Proofs/OriginalRace.lean"
            race_text = race_path.read_text(encoding="utf-8")
            race_path.write_text(
                race_text.replace("theorem original_signal_race", "theorem original_signal_race_renamed", 1),
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts/gen_finding_records.py"),
                    "--check",
                    "--root",
                    str(tmp_root),
                ],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("original_signal_race", res.stderr + res.stdout)

    def test_red_shifted_vendored_python_fails_check(self) -> None:
        """RED check: shifting lines in a vendored Python file must fail `--check`."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self._copy_referenced_files_to_temp(tmp_root)
            py_path = tmp_root / "bench/dist/tutorials/T01/01-distributed-notify-wait.py"
            py_path.write_text("# shifted line\n" + py_path.read_text(encoding="utf-8"), encoding="utf-8")
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts/gen_finding_records.py"),
                    "--check",
                    "--root",
                    str(tmp_root),
                ],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("attribution range", res.stderr + res.stdout)

    def test_red_ambiguous_lean_decl_fails_verification(self) -> None:
        """RED check: duplicate Lean declaration under the same qualified namespace must fail."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            lean_rel = "tmp/Dup.lean"
            p = tmp_root / lean_rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "namespace Foo\ntheorem bar : True := trivial\ntheorem bar : True := trivial\nend Foo\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                gfr.verify_lean_decl(tmp_root, lean_rel, "bar", "Foo.bar", ("theorem", "lemma"))
            self.assertIn("ambiguous", str(ctx.exception))

    def _check_ledger_edit(self, edit, expected: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._copy_referenced_files_to_temp(root)
            path = root / "documents/TargetLedger.md"
            original = path.read_text(encoding="utf-8")
            changed = edit(original)
            self.assertNotEqual(original, changed)
            path.write_text(changed, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/gen_finding_records.py"),
                 "--check", "--root", str(root)],
                capture_output=True, text=True, cwd=ROOT,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn(expected, result.stderr)

    def test_check_rejects_swapped_finding_ids(self) -> None:
        # Same class and same counts, even at row level.
        def swap(text: str) -> str:
            return (text.replace("(N2): host publication", "(N3): host publication")
                    .replace("(N3): documented launch", "(N2): documented launch"))

        self._check_ledger_edit(swap, "K17")

    def test_check_rejects_removed_d3_finding(self) -> None:
        # The one-CTA finding N7 is cited by description, not a literal ID.
        def remove(text: str) -> str:
            start = text.index("; `source-read defect` (no reading; owner list 36 condition)")
            return text[:start] + text[text.index(" | ", start):]

        self._check_ledger_edit(remove, "N7")

    def test_check_rejects_finding_without_record(self) -> None:
        self._check_ledger_edit(
            lambda text: text.replace("original ring driver wait",
                                      "original ring driver wait; `observed failure` (F99): unrecorded", 1),
            "F99",
        )

    def test_check_rejects_redirected_shared_findings(self) -> None:
        self._check_ledger_edit(
            lambda text: text.replace("same findings as K17", "same findings as K3", 1),
            "K18",
        )

    def test_red_ledger_count_mismatch_fails_check(self) -> None:
        """RED check: drifting TargetLedger.md Findings summary counts must fail `--check`."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self._copy_referenced_files_to_temp(tmp_root)
            ledger_path = tmp_root / "documents/TargetLedger.md"
            ledger_text = ledger_path.read_text(encoding="utf-8")
            self.assertIn("| `model counterexample` | 12 |", ledger_text)
            ledger_path.write_text(
                ledger_text.replace("| `model counterexample` | 12 |", "| `model counterexample` | 13 |", 1),
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts/gen_finding_records.py"),
                    "--check",
                    "--root",
                    str(tmp_root),
                ],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("disagree with documents/TargetLedger.md", res.stderr + res.stdout)

    def test_cli_check_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/gen_finding_records.py"), "--check"],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("36 finding records verified", res.stdout)


if __name__ == "__main__":
    unittest.main()
