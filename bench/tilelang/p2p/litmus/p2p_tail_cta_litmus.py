#!/usr/bin/env python3
"""Candidate GPU litmus prep and host check for TileScale P2P tail CTA (#2596, #3162, #1709).

STATUS: CANDIDATE (PREP ONLY — NO GPU RUN PERFORMED, NO gpu:request OPENED).
Under the #1709 classification policy, this litmus targets a model-side candidate
hypothesis from PR #3162 (`bench/tilelang/p2p/TailCtaCandidate.lean`), NOT an
observed failure on hardware and NOT a counted ledger finding. The owner decides
whether to authorize a GPU run.

Pinned upstream source modeled:
  tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b
  testing/python/distributed/primitives/comm/test_put_get.py:35-49 (`_kernel_get_block`)
  vendored unmodified at `bench/tilelang/p2p/test_put_get.py`
  (SHA-256: b733e63bde186e150f4fb8db2407a07a640ffcae28b71d8b19ddb2c38bef73a6).

Geometry probed:
  1D `float32` tensors `dst: T.Tensor((M), "float32")` and `src: T.Tensor((M), "float32")`
  with `M = block_M + 1`, grid `T.ceildiv(M, block_M) = 2` CTAs, and fixed
  `size=block_M` `T.get_block(..., src_pe=rank[0] ^ 1)` followed by `T.fence_sys()`.

Memory layout:
  Both `dst` and `src` are backed by contiguous symmetric-heap tensors of length
  `backing_len = backing_extent + extra_guard` (`2 * block_M + extra_guard` when
  `M = block_M + 1`) and passed to the kernel as zero-offset contiguous views
  `dst_backing[:M]` and `src_backing[:M]`. Guard words occupy `[M, 2 * block_M)`
  immediately past index `M - 1`, and far canaries occupy `[2 * block_M, backing_len)`.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Candidate status and pinned upstream metadata (#1709 / #2596 / #3162)
# ---------------------------------------------------------------------------

CANDIDATE_STATUS = "candidate"
ISSUE_REF = "#2596"
MODEL_PR_REF = "#3162"
NON_DIV_PR_REF = "#3155"
CLASSIFICATION_POLICY_REF = "#1709"

UPSTREAM_REPO = "tile-ai/tilescale"
UPSTREAM_COMMIT = "71e71457d40ed6e6a2dad297936bfdbff21d104b"
UPSTREAM_PATH = "testing/python/distributed/primitives/comm/test_put_get.py"
UPSTREAM_LINES = "35-49"
UPSTREAM_KERNEL_NAME = "_kernel_get_block"
UPSTREAM_SHA256 = "b733e63bde186e150f4fb8db2407a07a640ffcae28b71d8b19ddb2c38bef73a6"

# Default geometry matches #3162 `probe_candidate_block128_M129` and upstream
# `_THREADS = 128` (`test_put_get.py:27`); upstream `_BLOCK_M = 4096` can be
# selected with `--block-m 4096`, and #3162's minimal probe with `--block-m 4`.
DEFAULT_BLOCK_M = 128
DEFAULT_THREADS = 128
DEFAULT_NUM_RANKS = 2
DEFAULT_EXTRA_GUARD = 16
ALLOCATOR_BYTES = 2**25

# Exact-in-float32 disjoint sentinels (all integers with |v| < 2^24 = 16_777_216).
DST_INIT_SENTINEL = -1_000_000.0
DST_GUARD_SENTINEL = -2_000_000.0
DST_FAR_GUARD_SENTINEL = -3_000_000.0

_VALID_RANK_BAND_BASE = 1
_OOB_RANK_BAND_BASE = 5
_FAR_RANK_BAND_BASE = 9
_BAND_STRIDE = 1_000_000
_MAX_EXACT_FLOAT32_INT = 1 << 24

# Candidate outcome identifiers (explicitly tied to #3162 hypotheses and #1709).
OUTCOME_A_MATCHES_3162 = "outcome_a_matches_3162_candidate_model"
OUTCOME_A_PARTIAL_OR_NON_PEER = "outcome_a_partial_or_non_peer_guard_overwrite"
OUTCOME_B_GUARDS_INTACT = "outcome_b_guards_intact_refutes_3162_unclipped_candidate"
OUTCOME_C_REFUSAL = "outcome_c_compile_or_runtime_refusal"
OUTCOME_ANOMALOUS = "anomalous_or_corrupted"
OUTCOME_DIVISIBLE_CONTROL_PASS = "divisible_control_pass"
OUTCOME_DIVISIBLE_CONTROL_FAIL = "divisible_control_fail"


# ---------------------------------------------------------------------------
# Geometry and #3162 model prediction
# ---------------------------------------------------------------------------


def ceildiv(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"divisor must be positive, got {b}")
    return (a + b - 1) // b


def _assert_exact_float32_int(value: float, label: str) -> None:
    if not value.is_integer() or abs(value) > _MAX_EXACT_FLOAT32_INT:
        raise ValueError(f"{label}={value!r} is not an exact binary32 integer")
    roundtrip = struct.unpack("<f", struct.pack("<f", value))[0]
    if roundtrip != value:
        raise ValueError(f"{label}={value!r} lost precision in float32 ({roundtrip!r})")


def src_valid_value(rank: int, idx: int) -> float:
    """Distinct exact-in-float32 payload for valid source element `src[idx]` on `rank`."""
    return float((_VALID_RANK_BAND_BASE + rank) * _BAND_STRIDE + idx + 1)


def src_oob_value(rank: int, idx: int) -> float:
    """Distinct exact-in-float32 sentinel for backing tail `src[idx]` (`M <= idx < backing_extent`)."""
    return float((_OOB_RANK_BAND_BASE + rank) * _BAND_STRIDE + idx + 1)


def src_far_value(rank: int, idx: int) -> float:
    """Distinct exact-in-float32 sentinel for far backing `src[idx]` (`idx >= backing_extent`)."""
    return float((_FAR_RANK_BAND_BASE + rank) * _BAND_STRIDE + idx + 1)


@dataclass(frozen=True)
class LitmusConfig:
    """Validated geometry for the candidate P2P tail-CTA litmus."""

    block_M: int = DEFAULT_BLOCK_M
    M: int | None = None
    threads: int = DEFAULT_THREADS
    num_ranks: int = DEFAULT_NUM_RANKS
    extra_guard: int = DEFAULT_EXTRA_GUARD

    def __post_init__(self) -> None:
        resolved_m = self.block_M + 1 if self.M is None else self.M
        object.__setattr__(self, "M", resolved_m)
        if self.block_M < 1:
            raise ValueError(f"block_M must be >= 1, got {self.block_M}")
        if resolved_m < 1:
            raise ValueError(f"M must be >= 1, got {resolved_m}")
        if resolved_m == self.block_M + 1 and self.block_M < 2:
            raise ValueError("M = block_M + 1 probe requires block_M >= 2 so M % block_M != 0")
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")
        if self.num_ranks < 2 or self.num_ranks % 2 != 0:
            raise ValueError(f"num_ranks must be even and >= 2 for rank ^ 1 pairing, got {self.num_ranks}")
        if self.num_ranks > 4:
            raise ValueError(f"num_ranks must be <= 4 to keep float32 sentinel bands disjoint, got {self.num_ranks}")
        if self.extra_guard < 0:
            raise ValueError(f"extra_guard must be >= 0, got {self.extra_guard}")
        if self.backing_len >= _BAND_STRIDE:
            raise ValueError(
                f"backing_len={self.backing_len} must be < {_BAND_STRIDE} to keep "
                "exact float32 sentinel bands disjoint"
            )
        # Verify upper bound of far sentinel stays exact in float32.
        max_val = src_far_value(self.num_ranks - 1, self.backing_len - 1)
        _assert_exact_float32_int(max_val, "max_src_far_value")

    @property
    def pin_grid(self) -> int:
        """Launched 1D CTA count `T.ceildiv(M, block_M)` (`TailCtaCandidate.pinGrid`)."""
        return ceildiv(self.M, self.block_M)

    @property
    def backing_extent(self) -> int:
        """Total flat elements covered by all launched CTAs (`TailCtaCandidate.backingExtent`)."""
        return self.pin_grid * self.block_M

    @property
    def backing_len(self) -> int:
        """Total allocated elements in `src_backing` and `dst_backing` (includes far guard)."""
        return self.backing_extent + self.extra_guard

    @property
    def is_non_divisible(self) -> bool:
        return (self.M % self.block_M) != 0

    @property
    def tail_bx(self) -> int | None:
        return (self.M // self.block_M) if self.is_non_divisible else None

    @property
    def tail_base(self) -> int | None:
        return (self.tail_bx * self.block_M) if self.tail_bx is not None else None

    @property
    def start_index_guard_true(self) -> bool:
        """`LegalizeSafeMemoryAccess` start-index predicate `bx * block_M < M` on last launched CTA."""
        last_bx = self.pin_grid - 1
        return (last_bx * self.block_M) < self.M

    @property
    def predicted_oob_start(self) -> int | None:
        return self.M if self.is_non_divisible else None

    @property
    def predicted_oob_end(self) -> int | None:
        return self.backing_extent if self.is_non_divisible else None

    @property
    def predicted_oob_count(self) -> int:
        return self.backing_extent - self.M

    def owner_thread_for_tail_offset(self, off: int, chunk: int = 4) -> int:
        """Per-thread chunk ownership matching #3162 `GetBlockCut.owner` / `copy.h` 16-byte striping."""
        if not (0 <= off < self.block_M):
            raise ValueError(f"tail offset {off} out of range [0, {self.block_M})")
        full_chunks_end = (self.block_M // chunk) * chunk
        if off < full_chunks_end:
            return (off // chunk) % self.threads
        return 0

    def model_3162_prediction(self) -> dict[str, Any]:
        """Exact candidate prediction under PR #3162 `TailCtaCandidate.lean`."""
        first_owner = None
        last_owner = None
        if self.is_non_divisible and self.tail_base is not None:
            first_off = self.M - self.tail_base
            last_off = (self.backing_extent - 1) - self.tail_base
            first_owner = self.owner_thread_for_tail_offset(first_off)
            last_owner = self.owner_thread_for_tail_offset(last_off)
        return {
            "status": CANDIDATE_STATUS,
            "model_ref": MODEL_PR_REF,
            "policy_ref": CLASSIFICATION_POLICY_REF,
            "M": self.M,
            "block_M": self.block_M,
            "threads": self.threads,
            "num_ranks": self.num_ranks,
            "pin_grid": self.pin_grid,
            "backing_extent": self.backing_extent,
            "backing_len": self.backing_len,
            "extra_guard": self.extra_guard,
            "is_non_divisible": self.is_non_divisible,
            "tail_bx": self.tail_bx,
            "tail_base": self.tail_base,
            "start_index_guard_true": self.start_index_guard_true,
            "predicted_oob_range": (
                [self.predicted_oob_start, self.predicted_oob_end]
                if self.is_non_divisible
                else []
            ),
            "predicted_oob_count": self.predicted_oob_count,
            "predicted_first_oob_owner_thread": first_owner,
            "predicted_last_oob_owner_thread": last_owner,
            "predicted_far_guard_range": [self.backing_extent, self.backing_len],
            "predicted_far_guard_writes": 0,
            "predicted_outcome_if_model_holds": (
                OUTCOME_A_MATCHES_3162
                if self.is_non_divisible
                else OUTCOME_DIVISIBLE_CONTROL_PASS
            ),
        }


# ---------------------------------------------------------------------------
# Litmus kernel definition (verbatim body matching pinned `_kernel_get_block`)
# ---------------------------------------------------------------------------


def make_p2p_get_block_litmus_kernel(M: int, num_rank: int, block_M: int, threads: int):
    """Build the TileScale P2P `T.get_block` candidate litmus kernel (`@T.prim_func`).

    The inner `@T.prim_func def main(...)` body matches pinned upstream
    `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
    `testing/python/distributed/primitives/comm/test_put_get.py:35-49`
    (`_kernel_get_block`) verbatim. Importing `tilelang.language` is deferred
    to call time so CPU-only self-tests and dry-run simulations require no GPU
    or TileScale installation.
    """
    import tilelang.language as T

    @T.prim_func
    def main(dst: T.Tensor((M), "float32"), src: T.Tensor((M), "float32")):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx):
            rank = T.alloc_local([1], "uint64")
            rank[0] = T.get_rank()
            T.get_block(
                src=T.address_of(src[bx * block_M]),
                dst=T.address_of(dst[bx * block_M]),
                size=block_M,
                src_pe=rank[0] ^ 1,
            )
            T.fence_sys()

    return main


def _extract_inner_prim_func(py_source: str, outer_name: str) -> ast.FunctionDef:
    tree = ast.parse(py_source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == outer_name:
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "main":
                    return stmt
    raise ValueError(f"could not find inner `def main` inside `{outer_name}`")


def verify_kernel_matches_pinned_source(pinned_path: Path | None = None) -> dict[str, Any]:
    """Verify via AST that `make_p2p_get_block_litmus_kernel`'s `main` matches vendored `_kernel_get_block`."""
    here = Path(__file__).resolve()
    target = pinned_path if pinned_path is not None else here.parent.parent / "test_put_get.py"
    pinned_bytes = target.read_bytes()
    digest = hashlib.sha256(pinned_bytes).hexdigest()
    if digest != UPSTREAM_SHA256:
        raise ValueError(
            f"vendored test_put_get.py SHA-256 mismatch: got {digest}, expected {UPSTREAM_SHA256}"
        )
    pinned_main = _extract_inner_prim_func(pinned_bytes.decode("utf-8"), UPSTREAM_KERNEL_NAME)
    litmus_main = _extract_inner_prim_func(here.read_text(encoding="utf-8"), "make_p2p_get_block_litmus_kernel")
    if ast.dump(pinned_main) != ast.dump(litmus_main):
        raise ValueError(
            "litmus kernel `main` AST differs from pinned `_kernel_get_block`:\n"
            f"--- pinned ---\n{ast.unparse(pinned_main)}\n"
            f"--- litmus ---\n{ast.unparse(litmus_main)}"
        )
    return {
        "status": CANDIDATE_STATUS,
        "pinned_sha256": digest,
        "kernel_ast_equal": True,
        "upstream_kernel": UPSTREAM_KERNEL_NAME,
    }


# ---------------------------------------------------------------------------
# Pure-Python host buffer setup and guard-word verification
# ---------------------------------------------------------------------------


def build_initial_buffers(cfg: LitmusConfig, rank: int) -> tuple[list[float], list[float]]:
    """Construct initial `(src_backing, dst_backing)` buffers of length `cfg.backing_len`."""
    if not (0 <= rank < cfg.num_ranks):
        raise ValueError(f"rank {rank} out of range [0, {cfg.num_ranks})")
    src_backing = [0.0] * cfg.backing_len
    dst_backing = [0.0] * cfg.backing_len

    for i in range(cfg.M):
        src_backing[i] = src_valid_value(rank, i)
        dst_backing[i] = DST_INIT_SENTINEL

    for i in range(cfg.M, cfg.backing_extent):
        src_backing[i] = src_oob_value(rank, i)
        dst_backing[i] = DST_GUARD_SENTINEL

    for i in range(cfg.backing_extent, cfg.backing_len):
        src_backing[i] = src_far_value(rank, i)
        dst_backing[i] = DST_FAR_GUARD_SENTINEL

    return src_backing, dst_backing


def check_rank_destination(
    cfg: LitmusConfig,
    rank: int,
    dst_after: Sequence[float],
    peer_src_backing: Sequence[float] | None = None,
    *,
    gpu_run_performed: bool = False,
) -> dict[str, Any]:
    """Inspect one rank's full `dst_backing` after launch and classify the candidate outcome."""
    if not (0 <= rank < cfg.num_ranks):
        raise ValueError(f"rank {rank} out of range [0, {cfg.num_ranks})")
    if len(dst_after) != cfg.backing_len:
        raise ValueError(
            f"dst_after length {len(dst_after)} != expected backing_len {cfg.backing_len}"
        )
    peer_rank = rank ^ 1
    if peer_src_backing is not None and len(peer_src_backing) != cfg.backing_len:
        raise ValueError(
            f"peer_src_backing length {len(peer_src_backing)} != expected backing_len {cfg.backing_len}"
        )

    def expected_peer_valid(idx: int) -> float:
        return float(peer_src_backing[idx]) if peer_src_backing is not None else src_valid_value(peer_rank, idx)

    def expected_peer_oob(idx: int) -> float:
        return float(peer_src_backing[idx]) if peer_src_backing is not None else src_oob_value(peer_rank, idx)

    # 1. Valid region [0, M)
    valid_mismatches = 0
    valid_still_init_count = 0
    first_valid_mismatch: dict[str, Any] | None = None
    interior_end = min(cfg.block_M, cfg.M)
    cta0_mismatches = 0
    tail_valid_mismatches = 0

    for i in range(cfg.M):
        obs = float(dst_after[i])
        exp = expected_peer_valid(i)
        if obs != exp:
            valid_mismatches += 1
            if i < interior_end:
                cta0_mismatches += 1
            else:
                tail_valid_mismatches += 1
            if obs == DST_INIT_SENTINEL:
                valid_still_init_count += 1
            if first_valid_mismatch is None:
                first_valid_mismatch = {"index": i, "expected": exp, "observed": obs}

    # 2. Guard region past M: [M, backing_extent)
    guard_total = cfg.backing_extent - cfg.M
    guard_intact_count = 0
    guard_modified_count = 0
    guard_matched_peer_src_oob_count = 0
    guard_zeroed_count = 0
    guard_other_modified_count = 0
    first_modified_guard_index: int | None = None
    last_modified_guard_index: int | None = None
    modified_guard_samples: list[dict[str, Any]] = []

    for i in range(cfg.M, cfg.backing_extent):
        obs = float(dst_after[i])
        exp_peer_oob = expected_peer_oob(i)
        if obs == DST_GUARD_SENTINEL:
            guard_intact_count += 1
        else:
            guard_modified_count += 1
            if first_modified_guard_index is None:
                first_modified_guard_index = i
            last_modified_guard_index = i
            if obs == exp_peer_oob:
                guard_matched_peer_src_oob_count += 1
            elif obs == 0.0:
                guard_zeroed_count += 1
            else:
                guard_other_modified_count += 1
            if len(modified_guard_samples) < 8:
                modified_guard_samples.append(
                    {
                        "index": i,
                        "expected_guard": DST_GUARD_SENTINEL,
                        "observed": obs,
                        "expected_peer_src_oob": exp_peer_oob,
                        "matched_peer_src_oob": obs == exp_peer_oob,
                    }
                )

    # 3. Far canary region [backing_extent, backing_len)
    far_guard_total = cfg.backing_len - cfg.backing_extent
    far_guard_intact_count = 0
    far_guard_modified_count = 0
    first_modified_far_guard_index: int | None = None

    for i in range(cfg.backing_extent, cfg.backing_len):
        obs = float(dst_after[i])
        if obs == DST_FAR_GUARD_SENTINEL:
            far_guard_intact_count += 1
        else:
            far_guard_modified_count += 1
            if first_modified_far_guard_index is None:
                first_modified_far_guard_index = i

    # 4. Candidate outcome classification
    if not cfg.is_non_divisible:
        if valid_mismatches == 0 and far_guard_modified_count == 0:
            outcome = OUTCOME_DIVISIBLE_CONTROL_PASS
        else:
            outcome = OUTCOME_DIVISIBLE_CONTROL_FAIL
    elif valid_mismatches > 0 or far_guard_modified_count > 0:
        outcome = OUTCOME_ANOMALOUS
    elif guard_modified_count == 0:
        outcome = OUTCOME_B_GUARDS_INTACT
    elif (
        guard_modified_count == guard_total
        and guard_matched_peer_src_oob_count == guard_total
    ):
        outcome = OUTCOME_A_MATCHES_3162
    else:
        outcome = OUTCOME_A_PARTIAL_OR_NON_PEER

    return {
        "status": CANDIDATE_STATUS,
        "issue_ref": ISSUE_REF,
        "model_ref": MODEL_PR_REF,
        "policy_ref": CLASSIFICATION_POLICY_REF,
        "gpu_run_performed": gpu_run_performed,
        "rank": rank,
        "peer_rank": peer_rank,
        "M": cfg.M,
        "block_M": cfg.block_M,
        "pin_grid": cfg.pin_grid,
        "backing_extent": cfg.backing_extent,
        "backing_len": cfg.backing_len,
        "outcome": outcome,
        "tail_cta_wrote_past_M": guard_modified_count > 0 or far_guard_modified_count > 0,
        "valid_region": {
            "range": [0, cfg.M],
            "total": cfg.M,
            "mismatches": valid_mismatches,
            "cta0_mismatches": cta0_mismatches,
            "tail_valid_mismatches": tail_valid_mismatches,
            "still_init_sentinel_count": valid_still_init_count,
            "first_mismatch": first_valid_mismatch,
        },
        "guard_region_past_M": {
            "range": [cfg.M, cfg.backing_extent],
            "total": guard_total,
            "intact_count": guard_intact_count,
            "modified_count": guard_modified_count,
            "matched_peer_src_oob_count": guard_matched_peer_src_oob_count,
            "zeroed_count": guard_zeroed_count,
            "other_modified_count": guard_other_modified_count,
            "first_modified_index": first_modified_guard_index,
            "last_modified_index": last_modified_guard_index,
            "samples": modified_guard_samples,
        },
        "far_guard_region": {
            "range": [cfg.backing_extent, cfg.backing_len],
            "total": far_guard_total,
            "intact_count": far_guard_intact_count,
            "modified_count": far_guard_modified_count,
            "first_modified_index": first_modified_far_guard_index,
        },
    }


def record_outcome_c_refusal(
    cfg: LitmusConfig,
    rank: int,
    stage: str,
    exc: BaseException,
    *,
    gpu_run_performed: bool = False,
) -> dict[str, Any]:
    """Build a structured Outcome C candidate report when compile or launch refuses `M % block_M != 0`."""
    return {
        "status": CANDIDATE_STATUS,
        "issue_ref": ISSUE_REF,
        "model_ref": MODEL_PR_REF,
        "policy_ref": CLASSIFICATION_POLICY_REF,
        "gpu_run_performed": gpu_run_performed,
        "rank": rank,
        "peer_rank": rank ^ 1,
        "M": cfg.M,
        "block_M": cfg.block_M,
        "pin_grid": cfg.pin_grid,
        "backing_extent": cfg.backing_extent,
        "backing_len": cfg.backing_len,
        "outcome": OUTCOME_C_REFUSAL,
        "tail_cta_wrote_past_M": False,
        "refusal": {
            "stage": stage,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        },
    }


def aggregate_cluster_verdict(
    cfg: LitmusConfig,
    rank_reports: Sequence[dict[str, Any]],
    *,
    gpu_run_performed: bool = False,
    execution_mode: str = "cpu_dry_run_simulation",
) -> dict[str, Any]:
    """Aggregate per-rank host-check reports into a single candidate summary."""
    if len(rank_reports) != cfg.num_ranks:
        raise ValueError(
            f"expected {cfg.num_ranks} rank reports, got {len(rank_reports)}"
        )
    seen_ranks = sorted(int(r["rank"]) for r in rank_reports)
    if seen_ranks != list(range(cfg.num_ranks)):
        raise ValueError(f"rank reports must cover 0..{cfg.num_ranks - 1}, got {seen_ranks}")

    outcomes = [str(r["outcome"]) for r in rank_reports]
    unique_outcomes = sorted(set(outcomes))
    cluster_outcome = unique_outcomes[0] if len(unique_outcomes) == 1 else "mixed_across_ranks"
    any_oob_write = any(bool(r.get("tail_cta_wrote_past_M")) for r in rank_reports)

    return {
        "status": CANDIDATE_STATUS,
        "issue_ref": ISSUE_REF,
        "model_ref": MODEL_PR_REF,
        "policy_ref": CLASSIFICATION_POLICY_REF,
        "classification_note": (
            "Candidate litmus only (#1709): model-side candidate from #3162; "
            "neither a counted ledger finding nor an observed GPU failure unless "
            "explicitly executed on pinned hardware and triaged by the owner."
        ),
        "gpu_run_performed": gpu_run_performed,
        "execution_mode": execution_mode,
        "upstream_source": {
            "repo": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "path": UPSTREAM_PATH,
            "lines": UPSTREAM_LINES,
            "kernel": UPSTREAM_KERNEL_NAME,
            "sha256": UPSTREAM_SHA256,
        },
        "config": asdict(cfg),
        "model_3162_prediction": cfg.model_3162_prediction(),
        "cluster_outcome": cluster_outcome,
        "any_rank_tail_cta_wrote_past_M": any_oob_write,
        "rank_reports": list(rank_reports),
    }


# ---------------------------------------------------------------------------
# CPU-only dry-run simulator (zero torch / CUDA required)
# ---------------------------------------------------------------------------


def simulate_model_execution(
    cfg: LitmusConfig,
    mode: str = "unclipped_3162",
) -> dict[str, Any]:
    """Simulate a 2-rank (or even-rank) run on CPU lists to exercise the host check.

    Supported `mode` values:
      - `unclipped_3162`: simulates PR #3162 `TailCtaCandidate` unclipped `block_M`-element
        P2P copy on every launched CTA whose `startIndexGuard` (`bx * block_M < M`) is true.
      - `clipped`: simulates clamping the tail CTA transfer to `min(block_M, M - bx * block_M)`.
      - `divisible_control`: requires `M % block_M == 0` and copies `[0, M)`.
    """
    if mode not in ("unclipped_3162", "clipped", "divisible_control"):
        raise ValueError(f"unsupported simulation mode: {mode!r}")
    if mode == "divisible_control" and cfg.is_non_divisible:
        raise ValueError("divisible_control mode requires M % block_M == 0")

    src_by_rank: dict[int, list[float]] = {}
    dst_by_rank: dict[int, list[float]] = {}
    for rank in range(cfg.num_ranks):
        src_buf, dst_buf = build_initial_buffers(cfg, rank)
        src_by_rank[rank] = src_buf
        dst_by_rank[rank] = dst_buf

    for rank in range(cfg.num_ranks):
        peer = rank ^ 1
        peer_src = src_by_rank[peer]
        dst = dst_by_rank[rank]
        for bx in range(cfg.pin_grid):
            base = bx * cfg.block_M
            # `LegalizeSafeMemoryAccess` start-index predicate: `bx * block_M < M`.
            if not (base < cfg.M):
                continue
            copy_len = cfg.block_M if mode == "unclipped_3162" else min(cfg.block_M, cfg.M - base)
            for off in range(copy_len):
                idx = base + off
                dst[idx] = peer_src[idx]

    reports = [
        check_rank_destination(
            cfg,
            rank,
            dst_by_rank[rank],
            src_by_rank[rank ^ 1],
            gpu_run_performed=False,
        )
        for rank in range(cfg.num_ranks)
    ]
    return aggregate_cluster_verdict(
        cfg,
        reports,
        gpu_run_performed=False,
        execution_mode=f"cpu_dry_run_simulation:{mode}",
    )


# ---------------------------------------------------------------------------
# Owner-authorized GPU runner (NOT invoked by default or in prep checks)
# ---------------------------------------------------------------------------


def run_gpu_litmus_rank(
    cfg: LitmusConfig,
    local_rank: int,
    num_ranks: int,
    *,
    owner_authorized: bool = False,
) -> dict[str, Any]:
    """Execute one rank of the candidate litmus on TileScale `71e71457` CUDA P2P hardware.

    PREP ONLY: Requires explicit `owner_authorized=True` so no accidental GPU run
    can happen during prep or local CI.
    """
    if not owner_authorized:
        raise RuntimeError(
            "Refusing to run on GPU without explicit owner authorization "
            "(prep-only candidate litmus under #2596 / #1709)."
        )
    if num_ranks != cfg.num_ranks:
        raise ValueError(f"num_ranks={num_ranks} != cfg.num_ranks={cfg.num_ranks}")

    import torch
    import torch.distributed as dist
    import tilelang
    from tilelang.distributed.host import init_dist

    rank, world, group = init_dist(local_rank, num_ranks)
    if (rank, world) != (local_rank, num_ranks):
        raise RuntimeError(f"unexpected distributed rank/world: ({rank}, {world})")

    allocator = tilelang.get_allocator(
        size=ALLOCATOR_BYTES,
        device="cuda",
        is_distributed=True,
        local_rank=rank,
        num_local_ranks=num_ranks,
        group=group,
    )
    try:
        try:
            prim_func = make_p2p_get_block_litmus_kernel(
                cfg.M, num_ranks, cfg.block_M, cfg.threads
            )
            kernel = tilelang.compile(
                prim_func,
                compile_once=True,
                compile_group=group,
            )
            kernel.initialize(allocator=allocator)
        except Exception as exc:
            return record_outcome_c_refusal(
                cfg, rank, "compile_or_initialize", exc, gpu_run_performed=True
            )

        src_init, dst_init = build_initial_buffers(cfg, rank)
        src_backing = tilelang.tensor((cfg.backing_len,), torch.float32, allocator=allocator)
        dst_backing = tilelang.tensor((cfg.backing_len,), torch.float32, allocator=allocator)
        src_backing.copy_(torch.tensor(src_init, dtype=torch.float32, device=src_backing.device))
        dst_backing.copy_(torch.tensor(dst_init, dtype=torch.float32, device=dst_backing.device))

        # Contiguous zero-offset logical views of shape (M,): guard words stay
        # immediately past index M - 1 inside the same symmetric-heap allocation.
        src_view = src_backing[: cfg.M]
        dst_view = dst_backing[: cfg.M]
        assert src_view.is_contiguous() and dst_view.is_contiguous()
        assert src_view.storage_offset() == 0 and dst_view.storage_offset() == 0
        assert src_view.data_ptr() == src_backing.data_ptr()
        assert dst_view.data_ptr() == dst_backing.data_ptr()
        assert tuple(src_view.shape) == (cfg.M,) and tuple(dst_view.shape) == (cfg.M,)

        torch.cuda.synchronize()
        dist.barrier(group)
        try:
            kernel(dst_view, src_view)
            torch.cuda.synchronize()
        except Exception as exc:
            return record_outcome_c_refusal(
                cfg, rank, "launch_or_runtime", exc, gpu_run_performed=True
            )
        dist.barrier(group)

        dst_after = dst_backing.detach().cpu().tolist()
        return check_rank_destination(cfg, rank, dst_after, gpu_run_performed=True)
    finally:
        allocator.close()
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Candidate P2P tail-CTA litmus prep & host check (#2596, #3162, #1709). "
            "Default modes are CPU-only; GPU execution requires explicit owner authorization."
        )
    )
    sub = parser.add_subparsers(dest="command")

    def add_common_geometry(p: argparse.ArgumentParser) -> None:
        p.add_argument("--block-m", type=int, default=DEFAULT_BLOCK_M, help="TileScale block_M (default: 128)")
        p.add_argument("--m", type=int, default=None, help="Logical extent M (default: block_M + 1)")
        p.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="Threads per CTA (default: 128)")
        p.add_argument("--num-ranks", type=int, default=DEFAULT_NUM_RANKS, help="Even rank count (default: 2)")
        p.add_argument(
            "--extra-guard",
            type=int,
            default=DEFAULT_EXTRA_GUARD,
            help="Far guard elements past backing_extent (default: 16)",
        )

    p_sim = sub.add_parser("dry-run-sim", help="Run CPU-only dry-run simulation of the host check (no GPU).")
    add_common_geometry(p_sim)
    p_sim.add_argument(
        "--mode",
        choices=("unclipped_3162", "clipped", "divisible_control"),
        default="unclipped_3162",
        help="Simulated tail-CTA behavior (default: unclipped_3162).",
    )

    p_ast = sub.add_parser("check-source", help="Verify litmus kernel AST matches vendored _kernel_get_block.")
    p_ast.add_argument("--pinned-path", type=Path, default=None, help="Optional path to test_put_get.py.")

    p_gpu = sub.add_parser(
        "run-gpu",
        help="Owner-authorized GPU rank entrypoint (under torchrun --nproc_per_node=2). Prep only: do not run without owner decision.",
    )
    add_common_geometry(p_gpu)
    p_gpu.add_argument(
        "--i-acknowledge-owner-authorized-gpu-run",
        action="store_true",
        help="Required explicit acknowledgement that the owner authorized a GPU run.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "dry-run-sim"):
        block_m = getattr(args, "block_m", DEFAULT_BLOCK_M)
        m_val = getattr(args, "m", None)
        threads = getattr(args, "threads", DEFAULT_THREADS)
        num_ranks = getattr(args, "num_ranks", DEFAULT_NUM_RANKS)
        extra_guard = getattr(args, "extra_guard", DEFAULT_EXTRA_GUARD)
        mode = getattr(args, "mode", "unclipped_3162")
        cfg = LitmusConfig(
            block_M=block_m,
            M=m_val,
            threads=threads,
            num_ranks=num_ranks,
            extra_guard=extra_guard,
        )
        verdict = simulate_model_execution(cfg, mode=mode)
        print(json.dumps(verdict, indent=2))
        return 0

    if args.command == "check-source":
        info = verify_kernel_matches_pinned_source(args.pinned_path)
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "run-gpu":
        if not args.i_acknowledge_owner_authorized_gpu_run:
            print(
                "ERROR [candidate / #2596 / #1709]: Refusing GPU execution without "
                "--i-acknowledge-owner-authorized-gpu-run. This litmus is prep-only; "
                "the owner decides whether to run on GPU.",
                file=sys.stderr,
            )
            return 2
        import os

        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", str(args.num_ranks)))
        cfg = LitmusConfig(
            block_M=args.block_m,
            M=args.m,
            threads=args.threads,
            num_ranks=world_size,
            extra_guard=args.extra_guard,
        )
        report = run_gpu_litmus_rank(
            cfg,
            local_rank=local_rank,
            num_ranks=world_size,
            owner_authorized=True,
        )
        print(json.dumps(report, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
