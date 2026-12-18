#!/usr/bin/env python3
"""Unit and mutation tests for scripts/check_registry_affected_kernels.py (#1700)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import check_registry_affected_kernels as reg


class AstCallGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = reg.build_call_graph(reg.ROOT)
        cls.traced = reg.trace_targets(cls.graph)

    def test_real_repo_passes(self) -> None:
        self.assertEqual(reg.check_all(reg.ROOT), [])

    def test_a2_reachability(self) -> None:
        self.assertEqual(self.traced["T01"]["notify"], ["T01:producer_consumer_kernel (intra_node)"])
        self.assertEqual(self.traced["T08"]["notify"], ["T08:kernel_gemm_rs_producer_persistent (gpu)"])
        for target in ("T02", "T03", "T04", "T05", "T06", "T07", "D1", "D2", "D3", "D4", "D5", "D6"):
            with self.subTest(target=target):
                self.assertEqual(self.traced[target]["notify"], [])

    def test_reduce_scatter_sm_kernels_unreached_by_t06_and_t08(self) -> None:
        reached = set(self.traced["T06"]["reached"]) | set(self.traced["T08"]["reached"])
        self.assertNotIn(("reduce_scatter", "reduce_scatter_ring_push_1d_intra_node_kernel"), reached)
        self.assertNotIn(("reduce_scatter", "reduce_scatter_ring_push_1d_intra_node_rma_kernel"), reached)
        self.assertIn(("reduce_scatter", "add_continuous_kernel"), reached)
        self.assertIn(("reduce_scatter", "kernel_inter_node_p2p_for_same_local_rank"), reached)

    def test_d4_ifexp_dispatch_and_moe_utils_direct_grid_barrier(self) -> None:
        d4_tags = self.traced["D4"]["by_tag"]
        assert isinstance(d4_tags, dict)
        self.assertIn("D4:reduce_topk_reduce_scatter_a2a_intra_node_kernel", d4_tags["A9"])
        self.assertIn("D4:reduce_topk_reduce_scatter_ring_intra_node_kernel", d4_tags["A1(b)"])
        self.assertIn("common_ops.barrier_all_intra_node_atomic_cas_block", d4_tags["A1(b)"])
        self.assertIn("moe_utils.calc_gather_scatter_index_v2_kernel", d4_tags["A9_direct"])
        self.assertIn("moe_utils.calc_gather_scatter_index_v2_kernel", d4_tags["A1(d)"])

    def test_d3_cross_module_prefix_sum_reachability(self) -> None:
        d3_tags = self.traced["D3"]["by_tag"]
        assert isinstance(d3_tags, dict)
        self.assertIn("D2:single_block_prefix_sum_kernel_scan_scan", d3_tags["A1(a)"])
        self.assertIn("D3:all_to_all_v_2d_inter_node_kernel", d3_tags["A1(a)"])
        self.assertIn("D3:all_to_all_v_2d_inter_node_kernel", d3_tags["A9"])

    def test_t07_reaches_no_vendored_a1_or_a2(self) -> None:
        self.assertEqual(self.traced["T07"]["by_tag"], {})
        self.assertEqual(self.traced["T07"]["notify"], [])

    def test_synthetic_ast_reachability_ignores_uncalled_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.py").write_text(
                "from triton_dist.language.extra.language_extra import st, atomic_add\n"
                "def uncalled_helper(p):\n"
                "    st(p, 1)\n"
                "def branch_a(p):\n"
                "    atomic_add(p, 1, scope='gpu', semantic='release')\n"
                "def branch_b(p):\n"
                "    pass\n"
                "def entry(p, flag):\n"
                "    fn = branch_a if flag else branch_b\n"
                "    return fn(p)\n",
                encoding="utf-8",
            )
            g = reg.build_call_graph(root, modules={"M": "sample.py"})
            reached = g.reachable((("M", "entry"),))
            self.assertIn(("M", "branch_a"), reached)
            self.assertIn(("M", "branch_b"), reached)
            self.assertNotIn(("M", "uncalled_helper"), reached)
            self.assertIn("A1(b)", g.tags[("M", "branch_a")])
            self.assertIn("A1(a)", g.tags[("M", "uncalled_helper")])


class RegistryMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = (reg.ROOT / reg.PRIMITIVE_SOURCES).read_bytes().decode("utf-8")
        cls.client = (reg.ROOT / reg.K6_CLIENT).read_text(encoding="utf-8")
        cls.assumptions = (reg.ROOT / reg.ASSUMPTIONS_LEAN).read_text(encoding="utf-8")
        cls.graph = reg.build_call_graph(reg.ROOT)

    def test_dropped_affected_kernel_rejected(self) -> None:
        mutated = self.document.replace(
            "`T08:kernel_gemm_rs_producer_persistent (gpu)`",
            "`T08:dropped`",
            1,
        )
        self.assertNotEqual(mutated, self.document)
        errs = reg.check_affected_kernels(mutated, self.graph)
        self.assertTrue(any("A2: Affected kernels row does not match" in e for e in errs), errs)

    def test_mutated_a8_statement_rejected(self) -> None:
        target = "The property belongs to the platform and does not follow from the string `sys`"
        mutated = self.document.replace(target, target + " ", 1)
        self.assertNotEqual(mutated, self.document)
        errs = reg.check_statement_hashes(mutated, self.assumptions, self.client)
        self.assertTrue(any("A8" in e and "Statement SHA-256 mismatch" in e for e in errs), errs)

    def test_broken_a8_recorded_hash_pin_rejected(self) -> None:
        a8_hash = reg.STATEMENT_HASHES["A8"]
        bad_hash = ("0" if a8_hash[0] != "0" else "1") + a8_hash[1:]
        mutated = self.document.replace(a8_hash, bad_hash, 1)
        self.assertNotEqual(mutated, self.document)
        errs = reg.check_statement_hashes(mutated, self.assumptions, self.client)
        self.assertTrue(any("A8" in e and "recorded metadata hash pin" in e for e in errs), errs)

    def test_mutated_a14_main_block_rejected(self) -> None:
        target = "when one CTA's source path reaches a `dl.simt_exec_region`"
        mutated = self.document.replace(target, target.replace("reaches", "hits"), 1)
        self.assertNotEqual(mutated, self.document)
        errs = reg.check_statement_hashes(mutated, self.assumptions, self.client)
        self.assertTrue(any("A14" in e and "Statement SHA-256 mismatch" in e for e in errs), errs)

    def test_mutated_b3b_and_n5_blockquotes_rejected(self) -> None:
        mut_b3b = self.document.replace("Mere host submission or return,", "Mere host submission,", 1)
        self.assertNotEqual(mut_b3b, self.document)
        errs_b3b = reg.check_statement_hashes(mut_b3b, self.assumptions, self.client)
        self.assertTrue(any("same_rank_current_stream_order" in e for e in errs_b3b), errs_b3b)

        mut_n5 = self.document.replace(
            "not by a theorem. A plain load, computation and store",
            "not by a theorem. A plain load and store",
            1,
        )
        self.assertNotEqual(mut_n5, self.document)
        errs_n5 = reg.check_statement_hashes(mut_n5, self.assumptions, self.client)
        self.assertTrue(any("N5" in e and "Statement SHA-256 mismatch" in e for e in errs_n5), errs_n5)

    def test_unpinned_section7_entry_rejected(self) -> None:
        injected = "\n### A99 `fake_unpinned_assumption`\n\n| Field | Value |\n| --- | --- |\n| Statement | Fake |\n"
        mutated = self.document.replace("\n## 8. Counts\n", injected + "\n## 8. Counts\n", 1)
        errs = reg.check_statement_hashes(mutated, self.assumptions, self.client)
        self.assertTrue(any("A99" in e and "missing Statement SHA-256 pin" in e for e in errs), errs)

    def test_a25_requires_the_single_k6_attribute(self) -> None:
        target = "fenced_nbi_delivery_before_same_pe_update"
        attr = f"attribute [trust_assumption fenceMetadata] {target}"
        for original, change in (
            (attr, ""),
            (attr, f"-- {attr}"),
            (attr, attr.replace(target, "Participates")),
            (attr, f"{attr}\n{attr}"),
            ("namespace VeriTile.Bench.K6FenceReading", "namespace Elsewhere"),
            (f"statement := {target} h", "statement := True"),
            ("PrimitiveSources.md §7 A25", "PrimitiveSources.md §7 A24"),
            ('affectedKernels := ["K6"]', 'affectedKernels := ["K6", "D3"]'),
            ("assumptionClass := .semanticSource", "assumptionClass := .translationCorrectness"),
        ):
            with self.subTest(change=change):
                self.assertEqual(self.client.count(original), 1)
                errors = reg.check_statement_hashes(
                    self.document, self.assumptions, self.client.replace(original, change))
                self.assertTrue(any("A25" in e for e in errors), errors)

    def test_a25_pins_both_definition_bodies(self) -> None:
        for name, original, change in (
            ("Participates", "caller = .thread c 0 0", "caller = .thread c 0 1"),
            ("fenced_nbi_delivery_before_same_pe_update", "i < j → j < k", "i ≤ j → j < k"),
            ("Participates", ".release),.noValue⟩)\n\ntheorem elected_participates",
             ".release),.noValue⟩)\n\n    ∨ True\n\ntheorem elected_participates"),
        ):
            with self.subTest(name=name, change=change):
                self.assertEqual(self.client.count(original), 1)
                errors = reg.check_statement_hashes(
                    self.document, self.assumptions, self.client.replace(original, change))
                self.assertTrue(any(f"A25: {name} source SHA-256 mismatch" in e for e in errors), errors)

    def test_a25_rejects_renaming_and_duplicate_builtin(self) -> None:
        name = "fenced_nbi_delivery_before_same_pe_update"
        for field in ("### A25", "| Name |"):
            text = self.document.replace(f"{field} `{name}`", f"{field} `other`")
            errors = reg.check_statement_hashes(text, self.assumptions, self.client)
            self.assertTrue(any("A25" in e for e in errors), errors)
        duplicate = self.assumptions.replace(
            "``Assumption.p2p_native_atomic_supported", f"``Assumption.{name}, ``Assumption.p2p_native_atomic_supported", 1)
        errors = reg.check_statement_hashes(self.document, duplicate, self.client)
        self.assertTrue(any("A25" in e and "built-in" in e for e in errors), errors)

    def test_missing_lean_registration_rejected(self) -> None:
        mutated_lean = self.assumptions.replace("``Assumption.p2p_native_atomic_supported", "``Assumption.removed_a8", 1)
        errs = reg.check_statement_hashes(self.document, mutated_lean, self.client)
        self.assertTrue(any("p2p_native_atomic_supported" in e and "missing from" in e for e in errs), errs)

    def test_reintroduced_not_checked_text_rejected(self) -> None:
        mutated = self.document + "\nNot checked in this revision: something.\n"
        errs = reg.check_not_checked_closure(mutated)
        self.assertTrue(any("Not checked in this revision:" in e for e in errs), errs)

        mutated2 = self.document.replace(reg.CLOSURE_HEADING, "### Removed heading", 1)
        errs2 = reg.check_not_checked_closure(mutated2)
        self.assertTrue(any("missing §10" in e for e in errs2), errs2)

    def test_non_closed_closure_rows_require_owner_or_ticket(self) -> None:
        partly_open_old = (
            "| \"Nothing was compiled or run\" for A3–A10 and D8 | Partly open |"
        )
        self.assertIn(partly_open_old, self.document)
        mut_partly = self.document.replace(
            "| Empirical inventory recorded in `#1700`; unrun K15/K16 fallback owned by GPU operator / project owner (§10 item 7); unrun K24/K26 cached-dispatch path owned by project owner / `#179`; unrun K-M/A9 batches owned by GPU operator / `#1698`; `dist-tutorials-002` ran (#1863). |",
            "| Unassigned follow-up. |",
            1,
        )
        self.assertNotEqual(mut_partly, self.document)
        errs_partly = reg.check_not_checked_closure(mut_partly)
        self.assertTrue(
            any("non-closed closure row" in e and "Partly open" in e for e in errs_partly),
            errs_partly,
        )

        boundary_old = (
            "| Project owner (explicit scope boundary; any future admission requires a dedicated scope ticket). |"
        )
        self.assertIn(boundary_old, self.document)
        mut_boundary = self.document.replace(
            boundary_old,
            "| Explicit scope boundary with no ticket or assignee. |",
            1,
        )
        self.assertNotEqual(mut_boundary, self.document)
        errs_boundary = reg.check_not_checked_closure(mut_boundary)
        self.assertTrue(
            any("non-closed closure row" in e and "Boundary" in e for e in errs_boundary),
            errs_boundary,
        )

        # Also verify main() returns exit code 1 when a Boundary or Partly open row lacks an owner/ticket.
        for label, mutated in (("Partly open", mut_partly), ("Boundary", mut_boundary)):
            with self.subTest(status=label):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_root = Path(tmp)
                    (tmp_root / "documents/dist").mkdir(parents=True)
                    (tmp_root / reg.PRIMITIVE_SOURCES).write_text(mutated, encoding="utf-8")
                    (tmp_root / "VeriTile/Dist").mkdir(parents=True)
                    (tmp_root / reg.ASSUMPTIONS_LEAN).write_text(self.assumptions, encoding="utf-8")
                    for rel in [reg.K6_CLIENT, *reg.VENDORED_MODULES.values()]:
                        dst = tmp_root / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes((reg.ROOT / rel).read_bytes())
                    rc = reg.main(["--root", str(tmp_root)])
                    self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
