#!/usr/bin/env python3
"""CPU-only unit tests for the candidate P2P tail-CTA litmus host check (#2596, #3162, #1709).

Runs with Python standard library only (zero torch / tilelang / CUDA required).
Verifies:
  1. Geometry and #3162 model predictions across probe_candidate_block4_M5,
     probe_candidate_block128_M129, upstream block_M=4096 (M=4097), and
     probe_candidate_divisible_block4_M8.
  2. Bit-exact float32 round-trip and disjointness of all payload/sentinel bands.
  3. Exact AST identity between the litmus kernel and vendored `_kernel_get_block`.
  4. Host-check classification for Outcome A (exact #3162 match & partial/zero-fill),
     Outcome B (guards intact / clipped), Outcome C (compile/runtime refusal),
     corrupted valid slice, corrupted far canary, and divisible control.
  5. Candidate status invariants (#1709) and GPU authorization guard.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p2p_tail_cta_litmus as litmus


class CandidateP2PTailCtaLitmusTests(unittest.TestCase):
    def test_3162_probe_geometries(self) -> None:
        # #3162 probe_candidate_block4_M5: block_M=4, M=5, threads=1
        cfg4 = litmus.LitmusConfig(block_M=4, M=5, threads=1)
        pred4 = cfg4.model_3162_prediction()
        self.assertEqual(pred4["status"], "candidate")
        self.assertEqual(pred4["pin_grid"], 2)
        self.assertEqual(pred4["backing_extent"], 8)
        self.assertEqual(pred4["tail_bx"], 1)
        self.assertEqual(pred4["tail_base"], 4)
        self.assertTrue(pred4["start_index_guard_true"])
        self.assertEqual(pred4["predicted_oob_range"], [5, 8])
        self.assertEqual(pred4["predicted_oob_count"], 3)
        self.assertEqual(pred4["predicted_first_oob_owner_thread"], 0)
        self.assertEqual(pred4["predicted_last_oob_owner_thread"], 0)

        # #3162 probe_candidate_block128_M129: block_M=128, M=129, threads=32 and 128
        for threads in (32, 128):
            cfg128 = litmus.LitmusConfig(block_M=128, threads=threads)
            pred128 = cfg128.model_3162_prediction()
            self.assertEqual(cfg128.M, 129)
            self.assertEqual(pred128["pin_grid"], 2)
            self.assertEqual(pred128["backing_extent"], 256)
            self.assertEqual(pred128["tail_bx"], 1)
            self.assertTrue(pred128["start_index_guard_true"])
            self.assertEqual(pred128["predicted_oob_range"], [129, 256])
            self.assertEqual(pred128["predicted_oob_count"], 127)
            self.assertEqual(pred128["predicted_first_oob_owner_thread"], 0)
            self.assertEqual(pred128["predicted_last_oob_owner_thread"], 31)

        # Upstream test_put_get.py _BLOCK_M = 4096 -> M = 4097
        cfg4096 = litmus.LitmusConfig(block_M=4096, threads=128)
        pred4096 = cfg4096.model_3162_prediction()
        self.assertEqual(cfg4096.M, 4097)
        self.assertEqual(pred4096["pin_grid"], 2)
        self.assertEqual(pred4096["backing_extent"], 8192)
        self.assertEqual(pred4096["predicted_oob_count"], 4095)
        self.assertEqual(pred4096["predicted_first_oob_owner_thread"], 0)
        self.assertEqual(pred4096["predicted_last_oob_owner_thread"], 127)

        # #3162 probe_candidate_divisible_block4_M8: block_M=4, M=8
        cfg_div = litmus.LitmusConfig(block_M=4, M=8, threads=1)
        pred_div = cfg_div.model_3162_prediction()
        self.assertFalse(pred_div["is_non_divisible"])
        self.assertEqual(pred_div["pin_grid"], 2)
        self.assertEqual(pred_div["backing_extent"], 8)
        self.assertEqual(pred_div["predicted_oob_count"], 0)
        self.assertEqual(pred_div["predicted_oob_range"], [])

    def test_exact_float32_and_disjoint_sentinel_bands(self) -> None:
        for block_m in (4, 128, 4096):
            cfg = litmus.LitmusConfig(block_M=block_m, num_ranks=2, extra_guard=16)
            seen_values: set[float] = {
                0.0,
                litmus.DST_INIT_SENTINEL,
                litmus.DST_GUARD_SENTINEL,
                litmus.DST_FAR_GUARD_SENTINEL,
            }
            for sentinel in list(seen_values):
                self.assertEqual(struct.unpack("<f", struct.pack("<f", sentinel))[0], sentinel)
            for rank in range(cfg.num_ranks):
                src_buf, dst_buf = litmus.build_initial_buffers(cfg, rank)
                self.assertEqual(len(src_buf), cfg.backing_len)
                self.assertEqual(len(dst_buf), cfg.backing_len)
                for val in src_buf:
                    rt = struct.unpack("<f", struct.pack("<f", val))[0]
                    self.assertEqual(rt, val)
                    self.assertNotIn(val, seen_values)
                    seen_values.add(val)

    def test_kernel_ast_matches_vendored_pinned_source(self) -> None:
        info = litmus.verify_kernel_matches_pinned_source()
        self.assertEqual(info["status"], "candidate")
        self.assertEqual(info["pinned_sha256"], litmus.UPSTREAM_SHA256)
        self.assertTrue(info["kernel_ast_equal"])

    def test_outcome_a_exact_match_3162_model(self) -> None:
        for block_m in (4, 128, 4096):
            cfg = litmus.LitmusConfig(block_M=block_m)
            verdict = litmus.simulate_model_execution(cfg, mode="unclipped_3162")
            self.assertEqual(verdict["status"], "candidate")
            self.assertFalse(verdict["gpu_run_performed"])
            self.assertEqual(verdict["policy_ref"], "#1709")
            self.assertEqual(verdict["model_ref"], "#3162")
            self.assertEqual(verdict["cluster_outcome"], litmus.OUTCOME_A_MATCHES_3162)
            self.assertTrue(verdict["any_rank_tail_cta_wrote_past_M"])
            for report in verdict["rank_reports"]:
                self.assertEqual(report["status"], "candidate")
                self.assertEqual(report["outcome"], litmus.OUTCOME_A_MATCHES_3162)
                self.assertEqual(report["valid_region"]["mismatches"], 0)
                guard = report["guard_region_past_M"]
                self.assertEqual(guard["total"], block_m - 1)
                self.assertEqual(guard["modified_count"], block_m - 1)
                self.assertEqual(guard["intact_count"], 0)
                self.assertEqual(guard["matched_peer_src_oob_count"], block_m - 1)
                self.assertEqual(guard["first_modified_index"], block_m + 1)
                self.assertEqual(guard["last_modified_index"], 2 * block_m - 1)
                self.assertEqual(report["far_guard_region"]["modified_count"], 0)

    def test_outcome_b_guards_intact_clipped(self) -> None:
        cfg = litmus.LitmusConfig(block_M=128)
        verdict = litmus.simulate_model_execution(cfg, mode="clipped")
        self.assertEqual(verdict["status"], "candidate")
        self.assertFalse(verdict["gpu_run_performed"])
        self.assertEqual(verdict["cluster_outcome"], litmus.OUTCOME_B_GUARDS_INTACT)
        self.assertFalse(verdict["any_rank_tail_cta_wrote_past_M"])
        for report in verdict["rank_reports"]:
            self.assertEqual(report["valid_region"]["mismatches"], 0)
            guard = report["guard_region_past_M"]
            self.assertEqual(guard["total"], 127)
            self.assertEqual(guard["intact_count"], 127)
            self.assertEqual(guard["modified_count"], 0)
            self.assertIsNone(guard["first_modified_index"])
            self.assertEqual(report["far_guard_region"]["modified_count"], 0)

    def test_outcome_a_partial_and_zero_fill_guard_overwrites(self) -> None:
        cfg = litmus.LitmusConfig(block_M=8)
        peer_src, _ = litmus.build_initial_buffers(cfg, rank=1)
        _, dst_partial = litmus.build_initial_buffers(cfg, rank=0)
        # Valid [0, M) copied cleanly; only first guard word M overwritten with peer_src[M].
        for i in range(cfg.M):
            dst_partial[i] = peer_src[i]
        dst_partial[cfg.M] = peer_src[cfg.M]
        rep_partial = litmus.check_rank_destination(cfg, 0, dst_partial, peer_src)
        self.assertEqual(rep_partial["outcome"], litmus.OUTCOME_A_PARTIAL_OR_NON_PEER)
        self.assertTrue(rep_partial["tail_cta_wrote_past_M"])
        self.assertEqual(rep_partial["guard_region_past_M"]["modified_count"], 1)
        self.assertEqual(rep_partial["guard_region_past_M"]["first_modified_index"], cfg.M)
        self.assertEqual(rep_partial["guard_region_past_M"]["last_modified_index"], cfg.M)

        # Valid [0, M) copied cleanly; guard region zero-filled instead of peer_src_oob.
        _, dst_zero = litmus.build_initial_buffers(cfg, rank=0)
        for i in range(cfg.M):
            dst_zero[i] = peer_src[i]
        for i in range(cfg.M, cfg.backing_extent):
            dst_zero[i] = 0.0
        rep_zero = litmus.check_rank_destination(cfg, 0, dst_zero, peer_src)
        self.assertEqual(rep_zero["outcome"], litmus.OUTCOME_A_PARTIAL_OR_NON_PEER)
        self.assertEqual(rep_zero["guard_region_past_M"]["zeroed_count"], cfg.block_M - 1)
        self.assertEqual(rep_zero["guard_region_past_M"]["matched_peer_src_oob_count"], 0)

    def test_corrupted_valid_row_and_far_canary_detection(self) -> None:
        cfg = litmus.LitmusConfig(block_M=8)
        peer_src, _ = litmus.build_initial_buffers(cfg, rank=1)

        # Missing tail valid element dst[block_M] (left at DST_INIT_SENTINEL).
        _, dst_miss_tail = litmus.build_initial_buffers(cfg, rank=0)
        for i in range(cfg.block_M):
            dst_miss_tail[i] = peer_src[i]
        rep_miss = litmus.check_rank_destination(cfg, 0, dst_miss_tail, peer_src)
        self.assertEqual(rep_miss["outcome"], litmus.OUTCOME_ANOMALOUS)
        self.assertEqual(rep_miss["valid_region"]["mismatches"], 1)
        self.assertEqual(rep_miss["valid_region"]["tail_valid_mismatches"], 1)
        self.assertEqual(rep_miss["valid_region"]["still_init_sentinel_count"], 1)
        self.assertEqual(rep_miss["valid_region"]["first_mismatch"]["index"], cfg.block_M)

        # Corrupted far canary past 2 * block_M.
        _, dst_far = litmus.build_initial_buffers(cfg, rank=0)
        for i in range(cfg.backing_extent):
            dst_far[i] = peer_src[i]
        dst_far[cfg.backing_extent] = 42.0
        rep_far = litmus.check_rank_destination(cfg, 0, dst_far, peer_src)
        self.assertEqual(rep_far["outcome"], litmus.OUTCOME_ANOMALOUS)
        self.assertEqual(rep_far["far_guard_region"]["modified_count"], 1)
        self.assertEqual(rep_far["far_guard_region"]["first_modified_index"], cfg.backing_extent)

    def test_outcome_c_refusal_report(self) -> None:
        cfg = litmus.LitmusConfig(block_M=128)
        rep = litmus.record_outcome_c_refusal(
            cfg, rank=0, stage="compile_or_initialize", exc=ValueError("non-divisible M refused")
        )
        self.assertEqual(rep["status"], "candidate")
        self.assertEqual(rep["outcome"], litmus.OUTCOME_C_REFUSAL)
        self.assertFalse(rep["tail_cta_wrote_past_M"])
        self.assertEqual(rep["refusal"]["stage"], "compile_or_initialize")
        self.assertEqual(rep["refusal"]["exception_type"], "ValueError")

    def test_divisible_control_pass_and_fail(self) -> None:
        cfg = litmus.LitmusConfig(block_M=4, M=8)
        verdict = litmus.simulate_model_execution(cfg, mode="divisible_control")
        self.assertEqual(verdict["cluster_outcome"], litmus.OUTCOME_DIVISIBLE_CONTROL_PASS)
        self.assertFalse(verdict["any_rank_tail_cta_wrote_past_M"])

        peer_src, _ = litmus.build_initial_buffers(cfg, rank=1)
        _, dst_bad = litmus.build_initial_buffers(cfg, rank=0)
        for i in range(cfg.M):
            dst_bad[i] = peer_src[i]
        dst_bad[cfg.backing_extent] = 999.0
        rep_bad = litmus.check_rank_destination(cfg, 0, dst_bad, peer_src)
        self.assertEqual(rep_bad["outcome"], litmus.OUTCOME_DIVISIBLE_CONTROL_FAIL)

    def test_cli_dry_run_and_gpu_authorization_guard(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = litmus.main(["dry-run-sim", "--block-m", "16", "--mode", "unclipped_3162"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["status"], "candidate")
        self.assertFalse(payload["gpu_run_performed"])
        self.assertEqual(payload["cluster_outcome"], litmus.OUTCOME_A_MATCHES_3162)

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_gpu = litmus.main(["run-gpu", "--block-m", "16"])
        self.assertEqual(rc_gpu, 2)
        self.assertIn("candidate", err.getvalue().lower())
        self.assertIn("owner", err.getvalue().lower())

        with self.assertRaises(RuntimeError):
            litmus.run_gpu_litmus_rank(litmus.LitmusConfig(block_M=16), 0, 2, owner_authorized=False)


if __name__ == "__main__":
    unittest.main()
