#!/usr/bin/env python3
"""Unit tests for scripts/check_ptx_qualifier_vocab.py (#1796)."""
from pathlib import Path
import shutil
import tempfile
import unittest

import scripts.check_ptx_qualifier_vocab as checker

FIXTURE_FILES = (
    checker.VOCAB_DOC,
    checker.VERSION_TABLE,
    checker.PRIMITIVE_SOURCES,
    checker.TRITON_DIST_SUBSET,
    checker.SCALE_MEM_LEAN,
    checker.SCALE_COMM_LEAN,
    checker.TILELANG_ATOMIC_LEAN,
)


def make_fixture(tmp_path: str) -> Path:
    """Copy vocabulary doc, cited docs, and read-only front-end Lean files into tmp_path."""
    root = Path(tmp_path)
    for rel in FIXTURE_FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checker.ROOT / rel, dst)

    td_src = checker.ROOT / checker.TRITON_DIST_DIR
    td_dst = root / checker.TRITON_DIST_DIR
    td_dst.mkdir(parents=True, exist_ok=True)
    for lean_file in sorted(td_src.glob("*.lean")):
        shutil.copy2(lean_file, td_dst / lean_file.name)

    doc_text = (root / checker.VOCAB_DOC).read_text(encoding="utf-8")
    doc_dir = (root / checker.VOCAB_DOC).parent
    for match in checker.LINK_RE.finditer(doc_text):
        href = match.group(1).strip("<>").split("#", 1)[0]
        if not href or "://" in href or href.startswith("/"):
            continue
        target = (doc_dir / href).resolve()
        if target.is_relative_to(root.resolve()) and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("stub\n", encoding="utf-8")
    return root


class CheckPtxQualifierVocabTests(unittest.TestCase):
    def test_repo_passes(self):
        self.assertEqual(checker.check(checker.ROOT), [])

    def test_fixture_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            self.assertEqual(checker.check(root), [])

    def test_new_scope_in_dl_lean_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            dl = root / checker.DL_LEAN
            text = dl.read_text(encoding="utf-8")
            self.assertIn('| "sys" => `(Scope.sys)', text)
            dl.write_text(
                text.replace(
                    '| "sys" => `(Scope.sys)',
                    '| "sys" => `(Scope.sys)\n  | "warp_new" => `(Scope.cta)',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for scope string 'warp_new'" in e for e in errors),
                errors,
            )

    def test_new_semantic_in_language_extra_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            le = root / checker.LANGUAGE_EXTRA_LEAN
            text = le.read_text(encoding="utf-8")
            target = '| .add, "acq_rel" | .cas, "acq_rel" | .tritonAdd, "acq_rel" => `(MemOrder.acqRel)'
            self.assertIn(target, text)
            le.write_text(
                text.replace(
                    target,
                    target + '\n    | .add, "seq_cst_new" => `(MemOrder.acqRel)',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for semantic string 'seq_cst_new'" in e for e in errors),
                errors,
            )

    def test_new_membar_scope_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            le = root / checker.LANGUAGE_EXTRA_LEAN
            text = le.read_text(encoding="utf-8")
            self.assertIn('["cta", "gl", "sys"].contains scope', text)
            le.write_text(
                text.replace(
                    '["cta", "gl", "sys"].contains scope',
                    '["cta", "gl", "sys", "node_new"].contains scope',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for scope string 'node_new'" in e for e in errors),
                errors,
            )

    def test_new_fence_string_in_typed_pointers_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            tp = root / checker.TYPED_POINTERS_LEAN
            text = tp.read_text(encoding="utf-8")
            self.assertIn('order.getString == "acq_rel"', text)
            tp.write_text(
                text.replace(
                    'order.getString == "acq_rel"',
                    '(order.getString == "acq_rel" || order.getString == "fence_new")',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for semantic string 'fence_new'" in e for e in errors),
                errors,
            )

    def test_new_parser_file_under_tritondist_caught_by_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            synthetic = root / checker.TRITON_DIST_DIR / "SyntheticScope.lean"
            synthetic.write_text(
                'private def extraScope (s : String) :=\n'
                '  match s with\n'
                '  | "grid_new" => Scope.gpu\n'
                '  | _ => Scope.cta\n',
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for scope string 'grid_new'" in e for e in errors),
                errors,
            )

    def test_rejected_string_newly_accepted_in_frontend_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            dl = root / checker.DL_LEAN
            text = dl.read_text(encoding="utf-8")
            dl.write_text(
                text.replace(
                    '| "sys" => `(Scope.sys)',
                    '| "sys" => `(Scope.sys)\n  | "cluster" => `(Scope.gpu)',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("('scope', 'cluster') does not record acceptance by TritonDist" in e for e in errors),
                errors,
            )

    def test_new_tilescale_semantic_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            mem = root / checker.SCALE_MEM_LEAN
            text = mem.read_text(encoding="utf-8")
            self.assertIn('["weak", "volatile", "relaxed", "acquire"].contains sem', text)
            mem.write_text(
                text.replace(
                    '["weak", "volatile", "relaxed", "acquire"].contains sem',
                    '["weak", "volatile", "relaxed", "acquire", "fancy_sem"].contains sem',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for semantic string 'fancy_sem'" in e for e in errors),
                errors,
            )

    def test_new_tilelang_order_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            at = root / checker.TILELANG_ATOMIC_LEAN
            text = at.read_text(encoding="utf-8")
            self.assertIn('"seq_cst"]', text)
            at.write_text(
                text.replace('"seq_cst"]', '"seq_cst", "fancy_order"]', 1),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for semantic string 'fancy_order'" in e for e in errors),
                errors,
            )

    def test_removed_table_row_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / checker.VOCAB_DOC
            lines = [
                line
                for line in doc.read_text(encoding="utf-8").splitlines()
                if not line.startswith("| `scope` | `gl` |")
            ]
            doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for scope string 'gl'" in e for e in errors),
                errors,
            )

    def test_missing_relaxation_notice_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / checker.VOCAB_DOC
            text = doc.read_text(encoding="utf-8")
            doc.write_text(
                text.replace("for this item (`#1796`, limits row DL-10) only", "globally"),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("for this item ... only" in e for e in errors),
                errors,
            )

    def test_missing_ptx_citation_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / checker.VOCAB_DOC
            lines = []
            mutated = False
            for line in doc.read_text(encoding="utf-8").splitlines():
                if not mutated and line.startswith("| `scope` | `gl` |"):
                    parts = line.split("|")
                    parts[6] = " `TD-LEC:959-962` "
                    line = "|".join(parts)
                    mutated = True
                lines.append(line)
            self.assertTrue(mutated)
            doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
            errors = checker.check(root)
            self.assertTrue(
                any("lacks a PTX ISA citation" in e for e in errors),
                errors,
            )

    def test_missing_cross_link_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            ps = root / checker.PRIMITIVE_SOURCES
            ps.write_text(
                ps.read_text(encoding="utf-8").replace(
                    "[PtxQualifierVocabulary.md](PtxQualifierVocabulary.md)",
                    "PtxQualifierVocabulary",
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing cross-link" in e for e in errors),
                errors,
            )

    def test_multiline_match_arm_in_language_extra_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            le = root / checker.LANGUAGE_EXTRA_LEAN
            text = le.read_text(encoding="utf-8")
            target = '| .cas, "cta" | .tritonAdd, "cta" => `(Scope.cta)'
            self.assertIn(target, text)
            le.write_text(
                text.replace(
                    target,
                    '| .cas, "cta"\n  | .tritonAdd, "multiline_new" => `(Scope.cta)',
                    1,
                ),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any("missing row for scope string 'multiline_new'" in e for e in errors),
                errors,
            )

    def test_commented_out_string_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            dl = root / checker.DL_LEAN
            text = dl.read_text(encoding="utf-8")
            dl.write_text(
                text.replace(
                    '| "sys" => `(Scope.sys)',
                    '| "sys" => `(Scope.sys)\n  -- | "commented_only" => `(Scope.gpu)',
                    1,
                ),
                encoding="utf-8",
            )
            self.assertEqual(checker.check(root), [])

    def test_m3_mismapped_gpu_ptx_qualifier_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / checker.VOCAB_DOC
            lines = []
            mutated = False
            for line in doc.read_text(encoding="utf-8").splitlines():
                if not mutated and line.startswith("| `scope` | `gpu` |"):
                    parts = line.split("|")
                    self.assertIn("`.gpu`", parts[5])
                    parts[5] = parts[5].replace("`.gpu`", "`.sys`", 1)
                    line = "|".join(parts)
                    mutated = True
                lines.append(line)
            self.assertTrue(mutated)
            doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
            errors = checker.check(root)
            self.assertTrue(
                any(
                    "('scope', 'gpu') PTX qualifier cell maps to '.sys', expected '.gpu'" in e
                    for e in errors
                ),
                errors,
            )

    def test_m4_mismapped_seq_cst_ptx_qualifier_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / checker.VOCAB_DOC
            lines = []
            mutated = False
            for line in doc.read_text(encoding="utf-8").splitlines():
                if not mutated and line.startswith("| `semantic` | `seq_cst` |"):
                    parts = line.split("|")
                    self.assertIn("`.acq_rel`", parts[5])
                    parts[5] = parts[5].replace("`.acq_rel`", "`.relaxed`", 1)
                    line = "|".join(parts)
                    mutated = True
                lines.append(line)
            self.assertTrue(mutated)
            doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
            errors = checker.check(root)
            self.assertTrue(
                any(
                    "('semantic', 'seq_cst') PTX qualifier cell maps to '.relaxed', expected '.acq_rel'" in e
                    for e in errors
                ),
                errors,
            )

    def test_m5_mismapped_wait_scope_constructor_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            dl = root / checker.DL_LEAN
            text = dl.read_text(encoding="utf-8")
            self.assertIn('| "gpu" => `(Scope.gpu)', text)
            dl.write_text(
                text.replace('| "gpu" => `(Scope.gpu)', '| "gpu" => `(Scope.sys)', 1),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any(
                    "DL.lean:waitScope: string 'gpu' maps to 'Scope.sys', expected 'Scope.gpu'" in e
                    for e in errors
                ),
                errors,
            )

    def test_m5_dot_shorthand_wait_scope_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            dl = root / checker.DL_LEAN
            text = dl.read_text(encoding="utf-8")
            self.assertIn('| "gpu" => `(Scope.gpu)', text)
            dl.write_text(
                text.replace('| "gpu" => `(Scope.gpu)', '| "gpu" => `(.sys)', 1),
                encoding="utf-8",
            )
            errors = checker.check(root)
            self.assertTrue(
                any(
                    "DL.lean:waitScope: string 'gpu' maps to" in e and "expected 'Scope.gpu'" in e
                    for e in errors
                ),
                errors,
            )

    def test_none_expected_ptx_cell_mutation_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / checker.VOCAB_DOC
            lines = []
            mutated = False
            for line in doc.read_text(encoding="utf-8").splitlines():
                if not mutated and line.startswith("| `scope` | `inter_node` |"):
                    parts = line.split("|")
                    parts[5] = " `.sys` (wrong) "
                    line = "|".join(parts)
                    mutated = True
                lines.append(line)
            self.assertTrue(mutated)
            doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
            errors = checker.check(root)
            self.assertTrue(
                any(
                    "('scope', 'inter_node') PTX qualifier cell must start with '*(none' or '*(omitted'" in e
                    for e in errors
                ),
                errors,
            )


if __name__ == "__main__":
    unittest.main()
