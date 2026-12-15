"""Mutation checks for the repository's actual A8 census and registrations."""
import unittest

from check_a8_coverage import ROOT, check, inputs


class A8Coverage(unittest.TestCase):
    def setUp(self):
        self.data = inputs(ROOT)

    def rejects(self, index, changed, message):
        self.assertNotEqual(self.data[index], changed)
        self.data[index] = changed
        with self.assertRaisesRegex(ValueError, message):
            check(*self.data)

    def test_repository(self):
        check(*self.data)

    def test_missing_ledger_text(self):
        for key in ("K1", "D2"):
            with self.subTest(key=key):
                ledger = self.data[2]
                row, = [s for s in ledger.splitlines() if s.startswith(f"| {key} `")]
                self.rejects(2, ledger.replace(row, row.replace("A8", "A80")),
                             f"missing A8 coverage for {key}")
                self.data[2] = ledger

    def test_missing_lean_label(self):
        self.rejects(4, self.data[4].replace('"D2 all_to_all_v_2d_kernel", ', ""),
                     "labels disagree.*D2")

    def test_mismatched_registry(self):
        document = self.data[3]
        self.rejects(3, document.replace("D5 `reduce_topk_allreduce_kernel` in",
                                         "D5 `other_kernel` in"), "labels disagree.*D5")

    def test_both_lists_lose_existing_label(self):
        self.data[3] = self.data[3].replace("(K25)", "(removed)")
        self.rejects(4, self.data[4].replace('"K25", ', ""), "missing required.*K25")

    def test_registered_kernel_from_another_row(self):
        census = self.data[0]
        changed = census.replace("headline\tD2\tD2 all_to_all_v_2d_kernel",
                                 "headline\tD2\tD4 reduce_topk_reduce_scatter_a2a_intra_node_kernel")
        self.rejects(0, changed, "headline.*kernel labels.*D2")

    def test_wrong_barrier_for_k10(self):
        self.rejects(0, self.data[0].replace("source_model\tK10\tK11", "source_model\tK10\tK1"),
                     "source_model.*kernel labels.*K10")

    def test_incomplete_fallback_pair(self):
        self.rejects(0, self.data[0].replace("K15,K16\tK15,K16", "K15,K16\tK15", 1),
                     "kernel labels.*K15,K16")

    def test_owner_exception_reversed(self):
        self.rejects(3, self.data[3].replace("except K10's `source_ordered_launch`",
                                            "including K10's `source_ordered_launch`"),
                     "A8 applicability sentence")

    def test_missing_census_entry(self):
        self.rejects(0, self.data[0].rsplit("\n", 2)[0], "expected the 33")

    def test_duplicate_census_entry(self):
        lines = self.data[0].splitlines()
        lines[-1] = lines[1]
        self.rejects(0, "\n".join(lines), "duplicate signed statement")

    def test_unknown_statement(self):
        name = self.data[0].splitlines()[1].split("\t")[0]
        self.rejects(1, self.data[1].replace(name, "unknown"), "unknown or duplicate")

    def test_missing_ledger_row_with_registered_label(self):
        self.rejects(2, self.data[2].replace("| K13 `", "| gone `"), "missing ledger row K13")
