"""Unit tests for bench/tilelang/overlap/allgather_gemm/check_sources.py (#2333)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_sources  # noqa: E402


class TestAllGatherGemmCheckSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orig_bytes = (HERE / "example_allgather_gemm_overlapped.py").read_bytes()
        cls.fixed_bytes = (HERE / "example_allgather_gemm_overlapped_fixed.py").read_bytes()
        cls.fixed_text = cls.fixed_bytes.decode("utf-8")

    def test_unmodified_sources_and_self_test_pass(self) -> None:
        check_sources.check_original_source(self.orig_bytes)
        check_sources.check_fixed_source(self.fixed_bytes)
        check_sources.check_lean_and_report()
        check_sources.run_self_test(self.orig_bytes, self.fixed_bytes)

    def test_fixed_source_content_hash_rejects_any_byte_change(self) -> None:
        with self.assertRaisesRegex(AssertionError, "SHA-256 mismatch"):
            check_sources.check_fixed_source(self.fixed_bytes + b"\n")

    def test_gemm_tile_index_mutation_rejected_by_hash_and_ast(self) -> None:
        mutated = self.fixed_text.replace(
            "T.copy(B[k * block_K, pid_n * block_N], B_shared)",
            "T.copy(B[k * block_K, pid_m * block_N], B_shared)",
            1,
        )
        self.assertNotEqual(mutated, self.fixed_text)
        with self.assertRaises(AssertionError):
            check_sources.check_fixed_source_hash(mutated.encode("utf-8"))
        with self.assertRaisesRegex(AssertionError, "B tile copy index"):
            check_sources.check_fixed_source_ast(mutated)

    def test_wait_value_mutation_rejected_by_hash_and_ast(self) -> None:
        mutated = self.fixed_text.replace(
            'T.wait_eq(signal_buffer[owner_rank], 1, scope="sys", semantics="acquire")',
            'T.wait_eq(signal_buffer[owner_rank], 2, scope="sys", semantics="acquire")',
            1,
        )
        self.assertNotEqual(mutated, self.fixed_text)
        with self.assertRaises(AssertionError):
            check_sources.check_fixed_source_hash(mutated.encode("utf-8"))
        with self.assertRaises(AssertionError):
            check_sources.check_fixed_source_ast(mutated)


if __name__ == "__main__":
    unittest.main()
