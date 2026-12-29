"""Exercise both sources of DL-09 coverage errors and stale paper exports."""
from pathlib import Path
import tempfile
import unittest

import check_source_trust as st


class SourceTrust(unittest.TestCase):
    def setUp(self):
        self.inputs = [(st.ROOT / p).read_text() for p in
                       (st.TABLE, st.SNAPSHOT, st.FROZEN, st.LEDGER, st.REGISTRY)]

    def reject(self, index, before, after, message):
        self.assertIn(before, self.inputs[index])
        self.inputs[index] = self.inputs[index].replace(before, after, 1)
        with self.assertRaisesRegex(ValueError, message):
            st.check(*self.inputs)

    def test_repository(self):
        rows = st.check(*self.inputs)
        self.assertEqual(st.render(rows), (st.ROOT / st.EXPORT).read_text())

    def test_ledger_reference_missing_from_census(self):
        self.reject(0, "registry:A2,registry:A8,", "registry:A8,", "K1: unlisted.*A2")

    def test_new_ledger_reference(self):
        self.reject(3, "| K5 `", "| K5 `registry:A2` ", "K5: unlisted.*A2")

    def test_decision_and_file_ids(self):
        self.assertEqual(st.ledger_ids("D2:33, D5 file, decision D4 and D8", {}),
                         {"decision:D4", "decision:D8"})
        self.reject(3, "| K5 `", "| K5 `decision:D2` ", "K5: unlisted.*D2")

    def test_host_and_model_records(self):
        for text, tag in [("§5.9", "record:H"), ("B3(b):C", "B3(b):C"),
                          ("B3(b) stream-join", "B3(b):J"), ("ML1", "model:ML1")]:
            self.assertEqual(st.ledger_ids(text, {}), {tag})

    def test_missing_trust_print_entry(self):
        self.reject(0, "166,378=registry:A3,registry:A8,", "166,378=registry:A3,",
                    "K10: trust print mismatch at 378")

    def test_corrupted_snapshot(self):
        self.reject(1, "p2p_native_atomic_supported,", "", "K10: trust print mismatch at 166")

    def test_print_replay(self):
        log = "".join(f"Trust assumptions used by {name}:\n" +
                      "".join(f"  {n}\n" for n in names.split(","))
                      for _, name, names in st.records(self.inputs[1], "id statement printed_names"))
        st.check(*self.inputs, log=log)
        with self.assertRaisesRegex(ValueError, "replay differs"):
            st.check(*self.inputs, log=log.replace("  none", "  same_rank_stream_join_order", 1))

    def test_separate_print_groups(self):
        self.reject(0, "239=registry:A20;457-458=registry:A20,B3(b):C", "239,457-458=registry:A20",
                    "D6: trust print mismatch at 457")
        self.setUp()
        self.reject(0, "239=registry:A20;457-458=", "239=registry:A20;239,457-458=",
                    "D6: invalid printed group")

    def test_missing_shared_result(self):
        self.reject(0, "K13\t191-200,241-246", "K13\t191-200,242-246", "K13: invalid printed")

    def test_d3_signed_scope(self):
        self.reject(0, "D3\t315-322\t", "D3\t-\t", "D3: invalid signed scope")

    def test_k20_outside_census(self):
        self.reject(1, "\n503\t", "\n506\t", "not every trust print is assigned")

    def test_k20_row_in_census(self):
        self.reject(0, "K21\t179-185,379-394\t", "K21\t179-185,379-394,504\t", "not every trust print")

    def add_generated_client(self, row):
        self.inputs[2] += ("VeriTile.Bench.DeepEP.Probe.k24_probe\tbench.tilelang.deepep_v1.Probe\t"
                           + "0" * 64 + "\tprobe\n")
        self.inputs[1] += "999\tVeriTile.Bench.DeepEP.Probe.k24_probe\tnone\n"
        if row == "K27":
            self.inputs[0] = self.inputs[0].replace("\nD1\t", "\nK27\t999\t-\t-\t-\tprobe\nD1\t", 1)
        else:
            self.inputs[0] = self.inputs[0].replace("K21\t179-185,379-394\t", "K21\t179-185,379-394,999\t", 1)

    def test_generated_launch_row(self):
        self.add_generated_client("K27")
        self.assertEqual([r[0] for r in st.check(*self.inputs)][-7], "K27")

    def test_generated_client_outside_k22_k28(self):
        self.add_generated_client("K21")
        with self.assertRaisesRegex(ValueError, "K21: generated-launch clients \\[999\\]"):
            st.check(*self.inputs)

    def test_stale_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (st.TABLE, st.SNAPSHOT, st.FROZEN, st.LEDGER, st.REGISTRY, st.EXPORT):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes((st.ROOT / path).read_bytes())
            (root / st.EXPORT).write_text("old")
            with self.assertRaisesRegex(ValueError, "stale"):
                st.main(root, [])
            st.main(root, ["--write"])
            self.assertEqual((root / st.EXPORT).read_bytes(), (st.ROOT / st.EXPORT).read_bytes())
