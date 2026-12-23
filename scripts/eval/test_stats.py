"""Unit, fixture-tree, and snapshot-commit tests for cost_stats.py and reuse_rate.py."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "scripts/eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import cost_stats  # noqa: E402
import measure_check_cost  # noqa: E402
import reuse_rate  # noqa: E402


def _write_file(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip("\n") + "\n", encoding="utf-8")
    return path


def _build_synthetic_repo(root: Path, *, include_pr2312: bool = True) -> None:
    """Populate a complete, self-contained synthetic repository with known exact counts."""
    _write_file(
        root,
        "documents/TargetLedger.md",
        """# Target Ledger

**State.** Updated on 2026-12-19 against fork `main` at `abcdef123`.

| Value | Meaning |
| --- | --- |
| `provable as written` | ok |
| `proved on an abstract model` | abs |
| `repaired variant proved` | rep |
| `findings only` | fnd |

| Group | Rows | `provable as written` | `proved on an abstract model` | `repaired variant proved` | `findings only` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tutorials 01–08 | 2 | 1 | 0 | 1 | 0 |
| MoE | 2 | 0 | 1 | 0 | 1 |
| **Total** | **4** | **1** | **1** | **1** | **1** |

| Class | Meaning |
| --- | --- |
| `model counterexample` | bug |
| `undocumented reliance` | rel |
| `observed failure` | obs |
| `source-read defect` | src |

## Tutorials

| Kernel | Source | Result | Connected | Findings |
| --- | --- | --- | --- | --- |
| K1 demo | src1 | `provable as written` | yes | none |
| K2 demo | src2 | `repaired variant proved` | partial: model | `model counterexample` (x); `undocumented reliance` (y) |

## MoE

| Kernel | Source | Result | Connected | Findings |
| --- | --- | --- | --- | --- |
| D1 demo | src3 | `proved on an abstract model` | partial: model | same finding as K2 |
| L1 demo | src4 | `findings only` | none | `observed failure` (z); `source-read defect` (w) |
""",
    )

    _write_file(
        root,
        "experiments/eval/mutants/proposals.json",
        json.dumps(
            [
                {"id": "m1", "classification": "real defect"},
                {"id": "m2", "classification": "surviving mutant, equivalent under the model"},
                {"id": "m3", "classification": "benign change"},
                {"id": "m4", "classification": "violates a source restriction, not detected"},
            ],
            indent=2,
        ),
    )

    _write_file(
        root,
        "experiments/interp_gpu/reports/dist-mutants-001.md",
        """# Dist Mutants

| Source | E.1 operator | E.2 verdict | Counterexample | GPU triggers / runs |
| --- | --- | --- | --- | --- |
| A07 | `remove-wait` | rejected `remove_wait_refuted` | cx1 | 3/5 (`batch-1`) |
| T01 | `omit-fence` | surviving mutant, equivalent under the model `omit_fence_limit` | none | 0/5 (`batch-2`) |
| TileLang | `stage-modulus` | benign change `stage_modulus` | none | 0/1 (`batch-3`) |
| A07 | `noncoherent-load` | violates a source restriction, not detected `noncoherent_load` | none | 0/5 (`batch-1`) |
""",
    )

    _write_file(
        root,
        "experiments/interp_gpu/reports/seq-full-001.md",
        """# Seq Full

| Family | Primary tasks | Specs | CPU cases | CPU tensors | Bound specs | GPU cases | GPU outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 2/3 | 4 | 10 | 12 | 3 | 8 | 10 |
| **Total** | 2/3 | 4 | 10 | 12 | 3 | 8 | 10 |

| Family | Cases | Expected tensors | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 8 | 10 | 6 | 3 | 1 |
| **Total** | **8** | **10** | **6** | **3** | **1** |
""",
    )

    _write_file(
        root,
        "bench/equiv/speedup/results.md",
        """# V3 Results

| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |
| --- | --- | --- | --- | --- |
| V3.1 | `VeriTile.Bench.Equiv.Demo.thm` | none | `0.10` / `0.05` | withheld (owner sign-off on #258 pending) |

| Pair | GPU agreement (3 cases) | Interpreter ref | Timing batch |
| --- | --- | --- | --- |
| V3.1 | pair match only (3/3 cases) | agree (3/3 cases) | `v3-timing-001` |
""",
    )

    _write_file(
        root,
        "experiments/interp_gpu/batches/batch-a/batch.json",
        json.dumps({"mode": "dist"}),
    )
    _write_file(
        root,
        "experiments/interp_gpu/batches/batch-b/batch.json",
        json.dumps({"mode": "compare"}),
    )
    _write_file(
        root,
        "experiments/interp_gpu/batches/batch-c/README.md",
        "no batch.json here",
    )

    # Lean files across areas, exercising def, abbrev, structure, inductive, and class.
    _write_file(
        root,
        "VeriTile/Triton/Core.lean",
        "\n".join(
            [
                "def coreDef : Nat := 1",
                "abbrev CoreAlias := Nat",
                "class CoreClass (α : Type) where val : α",
                "theorem core_ok : coreDef = 1 := rfl",
            ]
        ),
    )
    _write_file(
        root,
        "VeriTile/Dist/Model.lean",
        "\n".join(
            [
                "structure DistState where x : Nat",
                "inductive DistKind | a | b",
                "theorem dist_ok : True := trivial",
                "#axiomsClean dist_ok",
                "#print_trust_assumptions dist_ok",
            ]
        ),
    )
    _write_file(
        root,
        "bench/nanogpt/demo/Spec.lean",
        "\n".join(
            [
                "import VeriTile.Triton.Core",
                "def demoSpec (x : Nat) := x",
                "theorem demo_spec_id (x : Nat) : demoSpec x = x := rfl",
            ]
        ),
    )
    _write_file(
        root,
        "bench/nanogpt/demo/triton/Correct.lean",
        "\n".join(
            [
                "import bench.nanogpt.demo.Spec",
                "theorem tri_demo : True := trivial",
            ]
        ),
    )
    _write_file(
        root,
        "bench/nanogpt/demo/tilelang/Correct.lean",
        "\n".join(
            [
                "import bench.nanogpt.demo.Spec",
                "/- theorem commented_out : True := trivial -/",
                "theorem tl_demo_1 : True := trivial",
                "lemma tl_demo_2 : True := trivial",
            ]
        ),
    )
    _write_file(
        root,
        "bench/equiv/demo_equiv/Equiv.lean",
        "\n".join(
            [
                "import VeriTile.Triton.Core",
                "abbrev EquivAlias := Nat",
                "theorem equiv_ok : True := trivial",
            ]
        ),
    )
    _write_file(
        root,
        "bench/examples/SoftmaxStable/RealCorrect.lean",
        "\n".join(
            [
                "import VeriTile.Triton.Core",
                "def smStableSpec := 0",
                "theorem sm_stable_ok : smStableSpec = 0 := rfl",
            ]
        ),
    )
    _write_file(
        root,
        "bench/examples/OnlineSoftmax/RealCorrect.lean",
        "\n".join(
            [
                "import VeriTile.Triton.Core",
                "def smOnlineSpec := 1",
                "theorem sm_online_ok : smOnlineSpec = 1 := rfl",
            ]
        ),
    )
    _write_file(
        root,
        "tests/lean/Smoke.lean",
        "theorem smoke_ok : True := trivial\n#axiomsClean smoke_ok",
    )

    if include_pr2312:
        _write_file(
            root,
            "bench/tilelang/examples/softmax/RealCorrect.lean",
            "\n".join(
                [
                    "import bench.examples.OnlineSoftmax.RealCorrect",
                    "theorem tl_sm_ok : smOnlineSpec = 1 := sm_online_ok",
                ]
            ),
        )
        _write_file(
            root,
            "bench/tilelang/examples/softmax/Reuse.lean",
            "\n".join(
                [
                    "import bench.examples.SoftmaxStable.RealCorrect",
                    "import bench.examples.OnlineSoftmax.RealCorrect",
                    "import bench.tilelang.examples.softmax.RealCorrect",
                    'def reuseHarness := "E.4 softmax lemma lines"',
                ]
            ),
        )
        _write_file(
            root,
            "scripts/eval/reuse_lean_output.txt",
            "\n".join(
                [
                    "# Synthetic Reuse.lean recorded output",
                    "E.4 softmax lemma lines: Triton 120, TileLang 80, shared 20, union 180",
                ]
            ),
        )

    _write_file(
        root,
        "documents/dist/FrozenStatements.tsv",
        "\n".join(
            [
                "statement\tmodule\tsha256\tsigned",
                "VeriTile.Dist.dist_ok\tVeriTile.Dist.Model\t00\tyes",
                "bench.dist.k1\tbench.dist.K1\t11\tyes",
            ]
        ),
    )
    _write_file(
        root,
        "documents/dist/FrozenDefinitions.tsv",
        "\n".join(
            [
                "definition\tsha256",
                "VeriTile.Dist.DistState\t00",
                "VeriTile.Dist.DistKind\t11",
                "VeriTile.Triton.coreDef\t22",
            ]
        ),
    )
    _write_file(
        root,
        "documents/dist/SourceTrust.tsv",
        "\n".join(
            [
                "row\tsigned_ids\tin_trust_print\tin_text_only\tcontrast_only\tscope",
                "K1\t1\tnone\tnone\tnone\tfull",
                "K2\t2\tA01\tnone\tnone\tfull",
            ]
        ),
    )
    _write_file(
        root,
        "documents/dist/SourceTrustPrints.tsv",
        "\n".join(
            [
                "id\tstatement\tprinted_names",
                "1\tk1\tnone",
                "2\tk2\tA01,A02",
                "3\tk3\tnone",
            ]
        ),
    )
    _write_file(
        root,
        "documents/dist/PrimitiveSources.md",
        "\n".join(
            [
                "# Primitive Sources",
                "### A01 `first_assumption`",
                "### A02 `second_assumption`",
            ]
        ),
    )
    _write_file(
        root,
        "scripts/kernel-manifest.tsv",
        "\n".join(
            [
                "id\tfile\ttheorem\tkind\tstatus\tsource\tsource_ref\tconfig\tlabel\tnotes",
                "m1\tVeriTile/Triton/Core.lean\tcore_ok\tlib\tproven\ts\tr\tc\tl\tn",
                "m2\tbench/examples/SoftmaxStable/RealCorrect.lean\tsm_stable_ok\tex\tproven\ts\tr\tc\tl\tn",
                "m3\ttests/lean/Smoke.lean\tsmoke_ok\ttest\tproven\ts\tr\tc\tl\tn",
                "m4\ttests/lean/Wip.lean\twip\ttest\tpending\ts\tr\tc\tl\tn",
            ]
        ),
    )


class CommentStripperTests(unittest.TestCase):
    def test_nested_block_comments_line_comments_strings_and_all_def_kinds(self):
        sample = "\n".join(
            [
                "import VeriTile.Core -- import Fake.Mod",
                "/- outer comment",
                '   /- nested comment with "unclosed quote',
                "      theorem fake_nested : True := trivial -/",
                "   theorem fake_outer : True := trivial",
                "-/",
                'def msg : String := "theorem fake_in_string -- not a comment"',
                "abbrev MyAlias := Nat",
                "structure MyStruct where x : Nat",
                "inductive MyInd | a",
                "class MyClass (α : Type) where val : α",
                "@[simp] private theorem real_thm : True := trivial",
                "noncomputable lemma real_lem : True := trivial",
                "#axiomsClean real_thm",
                "-- #axiomsClean commented_out",
                "#print_trust_assumptions real_lem",
            ]
        )
        stripped = reuse_rate.strip_lean_comments(sample)
        self.assertEqual(len(stripped.splitlines()), len(sample.splitlines()))
        self.assertEqual(reuse_rate.IMPORT_RE.findall(stripped), ["VeriTile.Core"])
        self.assertEqual(len(reuse_rate.THEOREM_RE.findall(stripped)), 2)
        self.assertEqual(len(reuse_rate.DEF_RE.findall(stripped)), 5)
        self.assertEqual(len(reuse_rate.AXIOMS_CLEAN_RE.findall(stripped)), 1)
        self.assertEqual(len(reuse_rate.PRINT_TRUST_RE.findall(stripped)), 1)


class ReuseLeanOutputTests(unittest.TestCase):
    def test_parse_committed_reuse_lean_output(self):
        out_path = ROOT / reuse_rate.REUSE_LEAN_OUTPUT_PATH
        self.assertTrue(out_path.is_file(), "scripts/eval/reuse_lean_output.txt must exist")
        parsed = reuse_rate.parse_reuse_lean_output(out_path.read_text(encoding="utf-8"))
        self.assertEqual(
            (
                parsed["triton_lemma_lines"],
                parsed["tilelang_lemma_lines"],
                parsed["shared_lemma_lines"],
                parsed["union_lemma_lines"],
            ),
            (658, 448, 138, 968),
        )
        self.assertEqual(parsed["shared_of_tilelang_pct"], 30.8)
        self.assertEqual(parsed["shared_of_union_pct"], 14.3)

    def test_parse_handles_lean_info_prefix_and_rejects_malformed(self):
        prefixed = (
            "bench/tilelang/examples/softmax/Reuse.lean:53:2: info: "
            "E.4 softmax lemma lines: Triton 658, TileLang 448, shared 138, union 968\n"
        )
        parsed = reuse_rate.parse_reuse_lean_output(prefixed)
        self.assertEqual(parsed["union_lemma_lines"], 968)

        # Missing line fails cleanly.
        with self.assertRaises(ValueError):
            reuse_rate.parse_reuse_lean_output("# comment only\nno metrics here\n")

        # Duplicate metric lines fail cleanly.
        with self.assertRaises(ValueError):
            reuse_rate.parse_reuse_lean_output(prefixed + prefixed)

        # Inconsistent inclusion-exclusion (triton + tilelang - shared != union) fails cleanly.
        with self.assertRaises(ValueError):
            reuse_rate.parse_reuse_lean_output(
                "E.4 softmax lemma lines: Triton 658, TileLang 448, shared 138, union 999\n"
            )

    def test_reuse_lean_source_loginfo_format_matches_parser(self):
        reuse_lean = (ROOT / reuse_rate.PR2312_REUSE_PATH).read_text(encoding="utf-8")
        m = re.search(r'logInfo\s+m!"([^"]+)"', reuse_lean)
        self.assertIsNotNone(m, "Reuse.lean must contain a `logInfo m!\"...\"` statement")
        fmt = m.group(1)
        values = iter(("658", "448", "138", "968"))
        rendered = re.sub(r"\{[^}]+\}", lambda _: next(values), fmt)
        parsed = reuse_rate.parse_reuse_lean_output(rendered)
        self.assertEqual(
            (
                parsed["triton_lemma_lines"],
                parsed["tilelang_lemma_lines"],
                parsed["shared_lemma_lines"],
                parsed["union_lemma_lines"],
            ),
            (658, 448, 138, 968),
        )

    def test_check_reuse_lean_with_mocked_runner(self):
        def make_runner(returncode: int, stdout: str, stderr: str = ""):
            def _runner(cmd, cwd=None, capture_output=True, text=True):
                self.assertEqual(cmd, ["lake", "env", "lean", reuse_rate.PR2312_REUSE_PATH])
                return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

            return _runner

        # Matching output (with Lean info prefix) succeeds.
        rc, msg = reuse_rate.check_reuse_lean(
            ROOT,
            runner=make_runner(
                0,
                "bench/tilelang/examples/softmax/Reuse.lean:53:2: info: "
                "E.4 softmax lemma lines: Triton 658, TileLang 448, shared 138, union 968\n",
            ),
        )
        self.assertEqual(rc, 0, msg)
        self.assertIn("matches", msg)

        # Mismatched count fails.
        rc, msg = reuse_rate.check_reuse_lean(
            ROOT,
            runner=make_runner(
                0,
                "E.4 softmax lemma lines: Triton 658, TileLang 448, shared 139, union 967\n",
            ),
        )
        self.assertEqual(rc, 1)
        self.assertIn("mismatch", msg)

        # Non-zero Lean exit fails.
        rc, msg = reuse_rate.check_reuse_lean(
            ROOT, runner=make_runner(1, "", "error: failed to elaborate\n")
        )
        self.assertEqual(rc, 1)
        self.assertIn("failed", msg)

        # Malformed output fails.
        rc, msg = reuse_rate.check_reuse_lean(ROOT, runner=make_runner(0, "unexpected\n"))
        self.assertEqual(rc, 1)
        self.assertIn("failed to parse", msg)

    def test_evaluation_tables_emits_authoritative_reuse_lean_counts(self):
        doc_text = (ROOT / "documents/eval/EvaluationTables.md").read_text(encoding="utf-8")
        self.assertIn("### 4b. PR `#2312` Softmax Reachable-Theorem Reuse (`Reuse.lean`)", doc_text)
        self.assertIn(
            "E.4 softmax lemma lines: Triton 658, TileLang 448, shared 138, union 968",
            doc_text,
        )
        self.assertIn("| Triton softmax reachable lemma lines | 658 |", doc_text)
        self.assertIn("| TileLang softmax reachable lemma lines | 448 |", doc_text)
        self.assertIn("| Shared reachable lemma lines (Triton ∩ TileLang) | 138 |", doc_text)
        self.assertIn("| Union reachable lemma lines (Triton ∪ TileLang) | 968 |", doc_text)
        self.assertIn("| Shared share of TileLang (`138 / 448`) | 30.8% |", doc_text)
        self.assertIn("| Shared share of union (`138 / 968`) | 14.3% |", doc_text)

        # Section 7 #2312 row must carry the Reuse.lean counts, never the import-closure recount.
        sec7_rows = [
            line
            for line in doc_text.splitlines()
            if line.startswith("| PR #2312 Softmax cross-frontend reuse")
        ]
        self.assertEqual(len(sec7_rows), 1)
        row = sec7_rows[0]
        for token in ("Triton 658", "TileLang 448", "shared 138", "union 968", "30.8%", "14.3%"):
            self.assertIn(token, row)
        self.assertNotIn("54.2%", row)
        self.assertNotIn("55.9%", row)


class SyntheticReuseTests(unittest.TestCase):
    def test_synthetic_pairs_and_pr2312_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=False)

            before = reuse_rate.collect_reuse(root)
            self.assertEqual(before["landed_pair_count"], 1)
            self.assertFalse(before["pr2312_softmax"]["present"])
            self.assertEqual(before["pr2312_softmax"]["status"], "pending #2312 landing")
            self.assertIsNone(before["pr2312_softmax"]["triton_lemma_lines"])

            demo = before["pairs"][0]
            self.assertEqual(demo["name"], "nanogpt/demo")
            self.assertEqual(demo["direct_shared_lines"], 3)
            self.assertEqual(demo["direct_shared_theorems"], 1)
            self.assertEqual(demo["tilelang_code_lines"], 3)
            self.assertEqual(demo["tilelang_theorems"], 2)
            self.assertEqual(demo["tilelang_direct_line_share_pct"], 50.0)
            self.assertEqual(demo["tilelang_direct_thm_share_pct"], 33.3)
            self.assertEqual(demo["shared_veritile_mod_count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=True)

            after = reuse_rate.collect_reuse(root)
            self.assertEqual(after["landed_pair_count"], 2)
            # Reuse.lean is excluded from Section 4a's examples/softmax import-closure pair.
            sm_pair = next(p for p in after["pairs"] if p["name"] == "examples/softmax")
            self.assertEqual(sm_pair["tilelang_files"], 1)
            self.assertEqual(sm_pair["tilelang_code_lines"], 2)
            self.assertEqual(sm_pair["direct_shared_lines"], 3)

            # pr2312_softmax carries authoritative Reuse.lean counts from reuse_lean_output.txt.
            pr = after["pr2312_softmax"]
            self.assertTrue(pr["present"])
            self.assertEqual(pr["status"], "landed")
            self.assertEqual(
                (
                    pr["triton_lemma_lines"],
                    pr["tilelang_lemma_lines"],
                    pr["shared_lemma_lines"],
                    pr["union_lemma_lines"],
                ),
                (120, 80, 20, 180),
            )
            self.assertEqual(pr["shared_of_tilelang_pct"], 25.0)
            self.assertEqual(pr["shared_of_union_pct"], 11.1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = reuse_rate.main(["--json", "--root", str(root)])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["pr2312_softmax"]["shared_lemma_lines"], 20)


class SyntheticFullRepoTests(unittest.TestCase):
    def test_write_check_exact_counts_and_red_drift_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=True)

            # --write generates documents/eval/EvaluationTables.md.
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = cost_stats.main(["--write", "--root", str(root)])
            self.assertEqual(rc, 0)
            doc_path = root / "documents/eval/EvaluationTables.md"
            self.assertTrue(doc_path.is_file())

            # --check passes immediately after --write.
            chk_buf = io.StringIO()
            with contextlib.redirect_stdout(chk_buf):
                rc = cost_stats.main(["--check", "--root", str(root)])
            self.assertEqual(rc, 0)
            self.assertIn("up to date:", chk_buf.getvalue())

            # Verify exact counts via --json.
            json_buf = io.StringIO()
            with contextlib.redirect_stdout(json_buf):
                rc = cost_stats.main(["--json", "--root", str(root)])
            self.assertEqual(rc, 0)
            data = json.loads(json_buf.getvalue())

            self.assertEqual(data["coverage"]["total_rows"], 4)
            self.assertEqual(data["coverage"]["main26"]["total"], 3)
            self.assertEqual(data["coverage"]["main26"]["connected_yes"], 1)
            self.assertEqual(data["coverage"]["findings"]["total"], 4)
            self.assertEqual(data["coverage"]["findings"]["paper_bug_table_total"], 2)
            self.assertEqual(data["mutants"]["total_proposals"], 4)
            self.assertEqual(data["mutants"]["by_e2_verdict"]["rejected"], 1)
            self.assertEqual(data["gpu_vs_verifier"]["seq_full_001"]["total"]["cases"], 8)
            self.assertEqual(data["gpu_vs_verifier"]["gpu_inventory"]["batch_count"], 3)
            self.assertEqual(data["gpu_vs_verifier"]["gpu_inventory"]["batch_manifest_count"], 2)
            self.assertEqual(data["gpu_vs_verifier"]["gpu_inventory"]["active_batch_manifest_count"], 2)
            self.assertEqual(data["gpu_vs_verifier"]["gpu_inventory"]["superseded_batch_manifest_count"], 0)
            self.assertEqual(data["gpu_vs_verifier"]["gpu_inventory"]["report_count"], 2)
            self.assertEqual(data["reuse"]["landed_pair_count"], 2)
            self.assertEqual(data["reuse"]["pr2312_softmax"]["shared_lemma_lines"], 20)
            self.assertEqual(data["lean_census"]["total"]["files"], 11)
            # Core.lean has def + abbrev + class = 3 defs; Model.lean has struct + inductive = 2 defs.
            triton_area = next(
                a for a in data["lean_census"]["areas"] if a["area"] == "VeriTile/Triton"
            )
            self.assertEqual(triton_area["defs"], 3)
            self.assertEqual(data["trust_base"]["frozen_statements_total"], 2)
            self.assertEqual(data["trust_base"]["frozen_definitions_total"], 3)
            self.assertEqual(data["trust_base"]["source_trust_signed_clients"], 3)
            self.assertEqual(data["trust_base"]["primitive_sources_registered_assumptions"], 2)
            self.assertEqual(data["trust_base"]["kernel_manifest_proven"], 3)

            original = doc_path.read_text(encoding="utf-8")
            self.assertIn("Defs/abbrevs/structs/inductives/classes", original)
            self.assertIn("module-import-closure lines", original)
            self.assertIn("Triton 120, TileLang 80, shared 20, union 180", original)

            # RED drift verification across every major table.
            mutations = [
                ("| **Total** | **4** |", "| **Total** | **5** |"),
                ("| **Total** | **4** | **2 in bug table** |", "| **Total** | **5** | **2 in bug table** |"),
                ("- **E.2 tally (4 proposals):**", "- **E.2 tally (5 proposals):**"),
                ("| **Total** | **8** | **10** |", "| **Total** | **9** | **10** |"),
                ("| Shared reachable lemma lines (Triton ∩ TileLang) | 20 |", "| Shared reachable lemma lines (Triton ∩ TileLang) | 21 |"),
                ("| **Total** | **11** |", "| **Total** | **12** |"),
                ("| Frozen signed statements (`FrozenStatements.tsv`) | 2 |", "| Frozen signed statements (`FrozenStatements.tsv`) | 3 |"),
            ]
            for before_s, after_s in mutations:
                self.assertIn(before_s, original)
                doc_path.write_text(original.replace(before_s, after_s, 1), encoding="utf-8")
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = cost_stats.main(["--check", "--root", str(root)])
                self.assertEqual(rc, 1, f"drift not caught for {before_s!r}")
                self.assertIn("drift detected", err_buf.getvalue())

            # Missing output file fails cleanly.
            doc_path.unlink()
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cost_stats.main(["--check", "--root", str(root)])
            self.assertEqual(rc, 1)
            self.assertIn("missing generated file", err_buf.getvalue())

    def test_synthetic_without_pr2312_reports_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=False)
            data = cost_stats.collect_all(root)
            rendered = cost_stats.render_markdown(data)
            self.assertIn("pending #2312 landing", rendered)

    def test_gpu_supersedes_pending_v3_and_extra_pairs_and_nanogpt_equiv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=True)

            # Add superseding chain batch-a-003 -> batch-a-002 -> batch-a.
            _write_file(
                root,
                "experiments/interp_gpu/batches/batch-a-002/batch.json",
                json.dumps({"mode": "dist", "supersedes": "batch-a"}),
            )
            _write_file(
                root,
                "experiments/interp_gpu/batches/batch-a-003/batch.json",
                json.dumps({"mode": "dist", "supersedes": "batch-a-002"}),
            )

            # Add mixed measured + Batch I pending GPU run rows with multi-theorem cell.
            _write_file(
                root,
                "bench/equiv/speedup/results.md",
                """# V3 Results

| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |
| --- | --- | --- | --- | --- |
| [V3.1](../demo/REPORT.md) | [`VeriTile.Bench.Equiv.Demo.thm`](../demo/Equiv.lean) | none | `0.10` / `0.05` | withheld (owner sign-off on #258 pending) |
| K-L: [`batch-b`](../../../experiments/interp_gpu/batches/batch-b/batch.json) | [`VeriTile.Bench.Equiv.Ex.t1`](../ex/T1.lean); [`VeriTile.Bench.Equiv.Ex.t2`](../ex/T2.lean) | none | pending GPU run | withheld (owner sign-off on #258 pending) |

| Pair | GPU agreement (3 cases) | Interpreter ref | Timing batch |
| --- | --- | --- | --- |
| V3.1 | pair match only (3/3 cases) | agree (3/3 cases) | `v3-timing-001` |

| Family | Batch manifest | Report | Judge | GPU bundle status | Bundle lookup path | Requested configuration |
| --- | --- | --- | --- | --- | --- | --- |
| K-L | [`batch-b`](../../../experiments/interp_gpu/batches/batch-b/batch.json) | [REPORT.md](../ex/REPORT.md) | [`judge.py`](../../../experiments/interp_gpu/batches/batch-b/judge.py) | pending GPU run | `results/batch-b` | 1 GPU |
""",
            )

            # Add logsumexp, reduce, welford example pairs, overlap proof dir, and bench/nanogpt/equiv.
            _write_file(
                root,
                "bench/examples/StableLogSumExp/RealCorrect.lean",
                "import VeriTile.Triton.Core\ntheorem lse_tri : True := trivial",
            )
            _write_file(
                root,
                "bench/tilelang/examples/logsumexp/Correct.lean",
                "import bench.examples.StableLogSumExp.RealCorrect\ntheorem lse_tl : True := trivial",
            )
            _write_file(
                root,
                "bench/examples/RowWiseSum/RealCorrect.lean",
                "import VeriTile.Triton.Core\ntheorem rws_tri : True := trivial",
            )
            _write_file(
                root,
                "bench/tilelang/examples/reduce/RealCorrect.lean",
                "import VeriTile.Triton.Core\ntheorem rws_tl : True := trivial",
            )
            _write_file(
                root,
                "bench/examples/Welford/RealCorrect.lean",
                "import VeriTile.Triton.Core\ntheorem welf_tri : True := trivial",
            )
            _write_file(
                root,
                "bench/tilelang/examples/welford/Correct.lean",
                "import bench.examples.Welford.RealCorrect\ntheorem welf_tl : True := trivial",
            )
            _write_file(
                root,
                "bench/dist/tutorials/T07/Correct.lean",
                "import VeriTile.Dist.Model\ntheorem t07_tri : True := trivial",
            )
            _write_file(
                root,
                "bench/tilelang/overlap/allgather_gemm/Kernels.lean",
                "import VeriTile.Dist.Model\ndef agKernel : Nat := 1",
            )
            _write_file(
                root,
                "bench/tilelang/overlap/allgather_gemm_proof/RealCorrect.lean",
                "import bench.tilelang.overlap.allgather_gemm.Kernels\ntheorem ag_proof : True := trivial",
            )
            _write_file(
                root,
                "VeriTile/Equiv/CrossFrontend.lean",
                "def crossFrontendMarker : Nat := 1",
            )
            _write_file(
                root,
                "bench/nanogpt/equiv/Batch1.lean",
                "import VeriTile.Equiv.CrossFrontend\ntheorem ng_xfe : True := trivial",
            )

            data = cost_stats.collect_all(root)
            inv = data["gpu_vs_verifier"]["gpu_inventory"]
            self.assertEqual(inv["batch_count"], 5)
            self.assertEqual(inv["batch_manifest_count"], 4)
            self.assertEqual(inv["non_manifest_dir_count"], 1)
            self.assertEqual(inv["active_batch_manifest_count"], 2)
            self.assertEqual(inv["superseded_batch_manifest_count"], 2)
            self.assertEqual(inv["superseded_batches"], ["batch-a", "batch-a-002"])
            self.assertEqual(inv["active_batches_by_mode"], {"compare": 1, "dist": 1})
            self.assertEqual(inv["superseded_batches_by_mode"], {"dist": 2})

            v3 = data["gpu_vs_verifier"]["v3_speedup"]
            self.assertEqual(v3["pair_count"], 2)
            self.assertEqual(v3["measured_pair_count"], 1)
            self.assertEqual(v3["pending_pair_count"], 1)
            pending_row = next(p for p in v3["pairs"] if p["status"] == "pending")
            self.assertEqual(
                pending_row["theorems"],
                ["VeriTile.Bench.Equiv.Ex.t1", "VeriTile.Bench.Equiv.Ex.t2"],
            )
            self.assertEqual(pending_row["gpu_agreement"], "pending GPU run")
            self.assertEqual(pending_row["interp_reference"], "—")

            pair_names = [p["name"] for p in data["reuse"]["pairs"]]
            for expected_pair in (
                "examples/logsumexp",
                "examples/reduce",
                "examples/welford",
                "overlap/allgather_gemm",
            ):
                self.assertIn(expected_pair, pair_names)
            ag_pair = next(
                p for p in data["reuse"]["pairs"] if p["name"] == "overlap/allgather_gemm"
            )
            # Both allgather_gemm/Kernels.lean and allgather_gemm_proof/RealCorrect.lean counted.
            self.assertEqual(ag_pair["tilelang_files"], 2)
            self.assertEqual(ag_pair["tilelang_theorems"], 1)

            eq_by_name = {p["name"]: p for p in data["reuse"]["equiv_packages"]}
            self.assertIn("bench/nanogpt/equiv", eq_by_name)
            self.assertEqual(eq_by_name["bench/nanogpt/equiv"]["kind"], "cross-frontend")
            self.assertEqual(eq_by_name["bench/nanogpt/equiv"]["files"], 1)

            rendered = cost_stats.render_markdown(data)
            self.assertIn("1 measured V3 pairs; 1 Batch I rows pending GPU run", rendered)
            self.assertIn(
                "`VeriTile.Bench.Equiv.Ex.t1`; `VeriTile.Bench.Equiv.Ex.t2`", rendered
            )
            self.assertIn("2 active (`compare`: 1, `dist`: 1); 2 superseded (`dist`: 2).", rendered)
            self.assertIn("`bench/nanogpt/equiv` | cross-frontend | 1 |", rendered)

    def test_snapshot_commit_check_ignores_later_commits_and_untracked_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _build_synthetic_repo(repo, include_pr2312=True)

            def git(*args: str) -> str:
                return subprocess.check_output(
                    ["git", *args], cwd=repo, text=True
                ).strip()

            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            git("add", ".")
            git("commit", "-qm", "base snapshot")
            snap_sha = git("rev-parse", "--short=9", "HEAD")

            # Generate pinned to snap_sha.
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = cost_stats.main(
                    ["--write", "--root", str(repo), "--snapshot-commit", snap_sha]
                )
            self.assertEqual(rc, 0)
            doc_path = repo / "documents/eval/EvaluationTables.md"
            self.assertEqual(
                cost_stats.parse_snapshot_commit(doc_path.read_text(encoding="utf-8")),
                snap_sha,
            )

            # Commit EvaluationTables.md PLUS unrelated new Lean/GPU files in a later commit.
            _write_file(repo, "tests/lean/LaterCommitFile.lean", "theorem later : True := trivial")
            _write_file(
                repo,
                "experiments/interp_gpu/batches/later-batch/batch.json",
                json.dumps({"mode": "dist"}),
            )
            _write_file(repo, "experiments/interp_gpu/reports/later-report.md", "# Later\n")
            git("add", ".")
            git("commit", "-qm", "later unrelated PR files")

            # Also add an untracked Lean file in the working tree.
            _write_file(repo, "tests/lean/UntrackedScratch.lean", "theorem scratch : True := trivial")

            # --check MUST still pass against the immutable recorded snapshot commit!
            chk_buf = io.StringIO()
            with contextlib.redirect_stdout(chk_buf):
                rc = cost_stats.main(["--check", "--root", str(repo)])
            self.assertEqual(rc, 0, chk_buf.getvalue())
            self.assertIn("up to date:", chk_buf.getvalue())

            # Mutating EvaluationTables.md MUST still fail --check!
            text = doc_path.read_text(encoding="utf-8")
            doc_path.write_text(
                text.replace("| **Total** | **11** |", "| **Total** | **99** |", 1),
                encoding="utf-8",
            )
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cost_stats.main(["--check", "--root", str(repo)])
            self.assertEqual(rc, 1)
            self.assertIn("drift detected", err_buf.getvalue())


def _sample_check_cost_payload() -> dict:
    return {
        "schema_version": 1,
        "recording_policy": "prospective_measured",
        "recorded_utc": "2026-12-20T16:00:00Z",
        "commit": "abcdef123",
        "dirty": False,
        "lean_version": "Lean (version 4.29.0, x86_64-unknown-linux-gnu, Release)",
        "measurement_method": measure_check_cost.MEASUREMENT_METHOD,
        "environment": {
            "os": "Linux",
            "arch": "x86_64",
            "cpu_model": "Sample CPU 64-Core Processor",
            "cpu_count": 32,
            "mem_total_gib": 256.0,
            "lean_num_threads": 12,
            "load_avg_1m_start": 4.25,
        },
        "targets": [
            {
                "area": "VeriTile/Triton",
                "label": "Core demo",
                "path": "VeriTile/Triton/Core.lean",
                "command": "lake env lean VeriTile/Triton/Core.lean",
                "wall_s": 2.5,
                "user_s": 2.0,
                "sys_s": 0.5,
                "max_rss_kib": 1024000,
                "max_rss_mib": 1000.0,
                "exit_code": 0,
            },
            {
                "area": "VeriTile/Dist",
                "label": "Model demo",
                "path": "VeriTile/Dist/Model.lean",
                "command": "lake env lean VeriTile/Dist/Model.lean",
                "wall_s": 5.0,
                "user_s": 4.5,
                "sys_s": 1.0,
                "max_rss_kib": 2048000,
                "max_rss_mib": 2000.0,
                "exit_code": 0,
            },
            {
                "area": "tests/lean",
                "label": "Smoke demo",
                "path": "tests/lean/Smoke.lean",
                "command": "lake env lean tests/lean/Smoke.lean",
                "wall_s": 10.5,
                "user_s": 12.0,
                "sys_s": 2.0,
                "max_rss_kib": 3072000,
                "max_rss_mib": 3000.0,
                "exit_code": 0,
            },
        ],
        "summary": {
            "target_count": 3,
            "total_wall_s": 18.0,
            "median_wall_s": 5.0,
            "max_wall_s": 10.5,
            "max_rss_mib": 3000.0,
            "median_rss_mib": 2000.0,
        },
    }


def _sample_human_hours_payload(entries: list[dict] | None = None) -> dict:
    return {
        "schema_version": 1,
        "recording_policy": "prospective_only_no_posthoc_reconstruction",
        "historical_pre_log_status": (
            "unrecorded (pre-2026-12-20 authoring and review effort was not logged "
            "prospectively and is never reconstructed post hoc)"
        ),
        "log_started_utc": "2026-12-20T16:00:00Z",
        "entries": entries if entries is not None else [],
    }


class ProspectiveCostAndHoursTests(unittest.TestCase):
    def test_check_cost_parsing_summary_and_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=True)
            _write_file(
                root,
                "experiments/eval/check_cost.json",
                json.dumps(_sample_check_cost_payload(), indent=2),
            )
            _write_file(
                root,
                "experiments/eval/human_hours.json",
                json.dumps(_sample_human_hours_payload(), indent=2),
            )

            data = cost_stats.collect_all(root)
            cc = data["check_cost"]
            self.assertTrue(cc["present"])
            self.assertEqual(cc["summary"]["target_count"], 3)
            self.assertEqual(cc["summary"]["total_wall_s"], 18.0)
            self.assertEqual(cc["summary"]["median_wall_s"], 5.0)
            self.assertEqual(cc["summary"]["max_wall_s"], 10.5)
            self.assertEqual(cc["summary"]["median_rss_mib"], 2000.0)
            self.assertEqual(cc["summary"]["max_rss_mib"], 3000.0)
            self.assertEqual(cc["summary"]["total_cpu_s"], 22.0)

            rendered = cost_stats.render_markdown(data)
            self.assertIn("### 7a. Lean Verification Check Time and Peak RSS Memory", rendered)
            self.assertIn(
                "Sample CPU 64-Core Processor, 32 CPUs, 256.0 GiB RAM, `LEAN_NUM_THREADS=12`, 1m load 4.25 at start",
                rendered,
            )
            self.assertNotIn("(dirty working tree)", rendered)
            self.assertIn("| `VeriTile/Triton` | Core demo | `VeriTile/Triton/Core.lean` | 2.50 | 2.50 | 1,000.0 |", rendered)
            self.assertIn("| **Summary (3 targets)** | total / median / max | — | **18.00 / 5.00 / 10.50** | **22.00** | **median 2,000.0 / max 3,000.0** |", rendered)
            self.assertIn("not a cold full-repo build", rendered)
            self.assertIn("### 7b. Prospective Human-Hours Log", rendered)
            self.assertIn("Prospective entries logged since `2026-12-20T16:00:00Z`: **0**", rendered)

            # Dirty working-tree flag renders explicitly when true.
            dirty_payload = _sample_check_cost_payload()
            dirty_payload["dirty"] = True
            _write_file(
                root,
                "experiments/eval/check_cost.json",
                json.dumps(dirty_payload, indent=2),
            )
            dirty_rendered = cost_stats.render_markdown(cost_stats.collect_all(root))
            self.assertIn("at commit `abcdef123` (dirty working tree)", dirty_rendered)
            _write_file(
                root,
                "experiments/eval/check_cost.json",
                json.dumps(_sample_check_cost_payload(), indent=2),
            )

            # Write and check drift detection on check_cost table.
            w_buf = io.StringIO()
            with contextlib.redirect_stdout(w_buf):
                rc = cost_stats.main(["--write", "--root", str(root)])
            self.assertEqual(rc, 0)
            chk_buf = io.StringIO()
            with contextlib.redirect_stdout(chk_buf):
                rc = cost_stats.main(["--check", "--root", str(root)])
            self.assertEqual(rc, 0, chk_buf.getvalue())

    def test_check_cost_rejects_malformed_negative_nonzero_and_leaks(self):
        def check_rejected(mutator, desc: str) -> None:
            payload = _sample_check_cost_payload()
            mutator(payload)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_file(
                    root,
                    "experiments/eval/check_cost.json",
                    json.dumps(payload, indent=2),
                )
                with self.assertRaises(ValueError, msg=f"expected rejection for {desc}"):
                    cost_stats.collect_check_cost(root)

        check_rejected(lambda p: p["targets"][0].update({"wall_s": -0.1}), "negative wall_s")
        check_rejected(lambda p: p["targets"][0].update({"user_s": -1.0}), "negative user_s")
        check_rejected(lambda p: p["targets"][0].update({"sys_s": -0.5}), "negative sys_s")
        check_rejected(lambda p: p["targets"][0].update({"exit_code": 1}), "non-zero exit_code")
        check_rejected(lambda p: p["targets"][0].update({"max_rss_mib": 9999.0}), "rss MiB/KiB mismatch")
        check_rejected(lambda p: p["targets"][0].update({"path": "/etc/passwd"}), "absolute path")
        check_rejected(lambda p: p["summary"].update({"median_wall_s": 99.0}), "summary mismatch")
        check_rejected(lambda p: p.update({"targets": []}), "empty targets")
        check_rejected(lambda p: p.pop("lean_version"), "missing lean_version")
        check_rejected(lambda p: p.update({"dirty": "yes"}), "non-bool dirty")
        check_rejected(lambda p: p["environment"].pop("cpu_model"), "missing cpu_model")
        check_rejected(lambda p: p["environment"].update({"mem_total_gib": 0}), "non-positive mem_total_gib")
        check_rejected(lambda p: p["environment"].update({"hostname": "box01"}), "forbidden env key")
        check_rejected(
            lambda p: p["targets"][0].update({"label": "path /" + "home/user/demo"}),
            "local path leak",
        )

    def test_human_hours_empty_and_populated_rendering_and_validation(self):
        entries = [
            {
                "date_utc": "2026-12-20",
                "ticket_or_pr": "#267",
                "participant": "author-1",
                "activity": "evaluation",
                "hours": 1.5,
                "notes": "Prospective measurement pipeline review",
            },
            {
                "date_utc": "2026-12-21",
                "ticket_or_pr": "#268",
                "participant": "author-2",
                "activity": "proof_review",
                "hours": 2.25,
                "notes": "Verified distributed proof statement",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=True)
            _write_file(
                root,
                "experiments/eval/human_hours.json",
                json.dumps(_sample_human_hours_payload(entries), indent=2),
            )
            data = cost_stats.collect_all(root)
            hh = data["human_hours"]
            self.assertTrue(hh["present"])
            self.assertEqual(hh["entry_count"], 2)
            self.assertEqual(hh["total_hours"], 3.75)
            self.assertEqual(
                hh["hours_by_activity"], {"evaluation": 1.5, "proof_review": 2.25}
            )
            rendered = cost_stats.render_markdown(data)
            self.assertIn("2 prospective entries, 3.75 h", rendered)
            self.assertIn("| `2026-12-20` | #267 | author-1 | `evaluation` | 1.50 |", rendered)
            self.assertIn("| **Total (2 entries)** | — | — | — | **3.75** | — |", rendered)

        def check_hh_rejected(payload: dict, desc: str) -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_file(
                    root,
                    "experiments/eval/human_hours.json",
                    json.dumps(payload, indent=2),
                )
                with self.assertRaises(ValueError, msg=f"expected rejection for {desc}"):
                    cost_stats.collect_human_hours(root)

        bad_neg = _sample_human_hours_payload([dict(entries[0], hours=-0.5)])
        check_hh_rejected(bad_neg, "negative hours")
        bad_bool = _sample_human_hours_payload([dict(entries[0], hours=True)])
        check_hh_rejected(bad_bool, "boolean hours")
        bad_missing = _sample_human_hours_payload(
            [{k: v for k, v in entries[0].items() if k != "activity"}]
        )
        check_hh_rejected(bad_missing, "missing activity")
        bad_date = _sample_human_hours_payload([dict(entries[0], date_utc="Dec 20")])
        check_hh_rejected(bad_date, "non-ISO date")
        bad_calendar = _sample_human_hours_payload([dict(entries[0], date_utc="2026-02-30")])
        check_hh_rejected(bad_calendar, "invalid calendar date")
        bad_backdated = _sample_human_hours_payload([dict(entries[0], date_utc="2026-11-01")])
        check_hh_rejected(bad_backdated, "backdated entry before log_started_utc")
        bad_day_before = _sample_human_hours_payload([dict(entries[0], date_utc="2026-12-19")])
        check_hh_rejected(bad_day_before, "entry dated day before log_started_utc")
        bad_start = _sample_human_hours_payload([])
        bad_start["log_started_utc"] = "not-a-date"
        check_hh_rejected(bad_start, "invalid log_started_utc")
        bad_email = _sample_human_hours_payload(
            [dict(entries[0], participant="dev" + "@" + "example.org")]
        )
        check_hh_rejected(bad_email, "email leak")

        # Confirm CLI --write and --check refuse to render a backdated human_hours entry.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_repo(root, include_pr2312=True)
            _write_file(
                root,
                "experiments/eval/human_hours.json",
                json.dumps(bad_backdated, indent=2),
            )
            with self.assertRaises(ValueError):
                cost_stats.main(["--write", "--root", str(root)])

    def test_gnu_time_verbose_parser_and_mocked_measure_target(self):
        sample_ok = "\n".join(
            [
                '\tCommand being timed: "lake env lean VeriTile/Triton/Core.lean"',
                "\tUser time (seconds): 15.46",
                "\tSystem time (seconds): 5.27",
                "\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:12.90",
                "\tMaximum resident set size (kbytes): 4049836",
                "\tExit status: 0",
            ]
        )
        parsed = measure_check_cost.parse_gnu_time_verbose(sample_ok)
        self.assertEqual(parsed["user_s"], 15.46)
        self.assertEqual(parsed["sys_s"], 5.27)
        self.assertEqual(parsed["max_rss_kib"], 4049836)
        self.assertEqual(parsed["exit_code"], 0)

        sample_nonzero = sample_ok.replace("Exit status: 0", "Exit status: 1")
        with self.assertRaises(ValueError):
            measure_check_cost.parse_gnu_time_verbose(sample_nonzero)
        parsed_nz = measure_check_cost.parse_gnu_time_verbose(
            sample_nonzero, allow_nonzero_exit=True
        )
        self.assertEqual(parsed_nz["exit_code"], 1)

        with self.assertRaises(ValueError):
            measure_check_cost.parse_gnu_time_verbose("User time (seconds): 1.0\n")

        with self.assertRaises(ValueError):
            measure_check_cost.compute_summary([])

        env = measure_check_cost.collect_environment()
        self.assertTrue(isinstance(env["cpu_model"], str) and env["cpu_model"].strip())
        self.assertGreater(env["cpu_count"], 0)
        self.assertGreater(env["mem_total_gib"], 0)
        cost_stats._check_no_local_leaks(env, context="collect_environment")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_file(root, "VeriTile/Triton/Core.lean", "theorem ok : True := trivial")

            def ok_runner(cmd, cwd=None, capture_output=True, text=True):
                o_idx = cmd.index("-o") + 1
                Path(cmd[o_idx]).write_text(sample_ok + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            rec = measure_check_cost.measure_target(
                root,
                "VeriTile/Triton",
                "Core",
                "VeriTile/Triton/Core.lean",
                runner=ok_runner,
            )
            self.assertEqual(rec["max_rss_kib"], 4049836)
            self.assertEqual(rec["max_rss_mib"], 3954.9)
            self.assertEqual(rec["exit_code"], 0)

            def fail_runner(cmd, cwd=None, capture_output=True, text=True):
                o_idx = cmd.index("-o") + 1
                Path(cmd[o_idx]).write_text(sample_nonzero + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 1, "", "error: elaboration failed")

            with self.assertRaises(RuntimeError):
                measure_check_cost.measure_target(
                    root,
                    "VeriTile/Triton",
                    "Core",
                    "VeriTile/Triton/Core.lean",
                    runner=fail_runner,
                )


class SnapshotCommitEvaluationTablesTests(unittest.TestCase):
    DOC_PATH = ROOT / "documents/eval/EvaluationTables.md"
    EXPECTED_SNAPSHOT = "05e5177a1"

    def test_recorded_snapshot_commit_and_cli_check_pass(self):
        self.assertTrue(self.DOC_PATH.is_file(), "documents/eval/EvaluationTables.md must exist")
        text = self.DOC_PATH.read_text(encoding="utf-8")
        self.assertEqual(cost_stats.parse_snapshot_commit(text), self.EXPECTED_SNAPSHOT)
        self.assertIn("manual step", text)
        self.assertIn("--write --snapshot-commit", text)
        self.assertIn("Defs/abbrevs/structs/inductives/classes", text)
        self.assertIn("3 measured V3 pairs; 11 Batch I rows pending GPU run", text)
        self.assertIn("97 active", text)
        self.assertIn("24 superseded", text)
        self.assertIn("`examples/logsumexp`", text)
        self.assertIn("`examples/welford`", text)
        self.assertIn("`bench/nanogpt/equiv`", text)
        self.assertIn("### 7a. Lean Verification Check Time and Peak RSS Memory", text)
        self.assertIn("### 7b. Prospective Human-Hours Log", text)
        self.assertIn("experiments/eval/check_cost.json", text)
        self.assertIn("experiments/eval/human_hours.json", text)

        # Validate committed prospective artifacts strictly.
        cc = cost_stats.collect_check_cost(ROOT)
        self.assertTrue(cc["present"])
        self.assertRegex(cc["commit"], r"^[0-9a-f]{7,40}$")
        self.assertIs(cc["dirty"], False)
        self.assertGreaterEqual(cc["summary"]["target_count"], 12)
        env = cc["environment"]
        self.assertTrue(env["cpu_model"].strip())
        self.assertGreater(env["mem_total_gib"], 0)
        self.assertIsNotNone(env["load_avg_1m_start"])
        self.assertIn(env["cpu_model"], text)
        self.assertIn(f"{env['mem_total_gib']:.1f} GiB RAM", text)
        self.assertIn(f"1m load {env['load_avg_1m_start']:.2f} at start", text)

        hh = cost_stats.collect_human_hours(ROOT)
        self.assertTrue(hh["present"])
        self.assertEqual(hh["recording_policy"], "prospective_only_no_posthoc_reconstruction")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cost_stats.main(["--check", "--root", str(ROOT)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("up to date:", buf.getvalue())

    def test_mutated_copy_of_evaluation_tables_fails_snapshot_check(self):
        original = self.DOC_PATH.read_text(encoding="utf-8")
        mutated = original.replace(
            "| Shared reachable lemma lines (Triton ∩ TileLang) | 138 |",
            "| Shared reachable lemma lines (Triton ∩ TileLang) | 139 |",
            1,
        )
        self.assertNotEqual(mutated, original)
        with tempfile.TemporaryDirectory() as tmp:
            copy_path = Path(tmp) / "EvaluationTables.md"
            copy_path.write_text(mutated, encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cost_stats.main(
                    ["--check", "--root", str(ROOT), "--output", str(copy_path)]
                )
            self.assertEqual(rc, 1)
            self.assertIn("drift detected", err_buf.getvalue())

    def test_prospective_boundaries_and_no_local_leaks(self):
        text = self.DOC_PATH.read_text(encoding="utf-8")
        self.assertIn("prospectively recorded in `experiments/eval/check_cost.json`", text)
        self.assertIn("historical pre-log effort unrecorded", text)
        self.assertIn("never reconstructed post hoc", text)
        forbidden = (
            "/" + "home/",
            "/" + "mnt/",
            "/" + "dev/" + "shm/",
            "/" + "tmp/",
            "local" + "host",
        )
        for rel in (
            "documents/eval/EvaluationTables.md",
            "experiments/eval/check_cost.json",
            "experiments/eval/human_hours.json",
        ):
            content = (ROOT / rel).read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, content, f"forbidden token {token!r} in {rel}")


if __name__ == "__main__":
    unittest.main()
