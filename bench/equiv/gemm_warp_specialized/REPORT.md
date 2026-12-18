# Problem Report (Tutorial Style): TileLang Warp-Specialized GEMM Candidate Upstream Parity Finding & All-Schedules Equivalence (`#253`, V3.5)

## 1. Summary

In TileLang's warp-specialized barrier-pipeline GEMM example, the `mbarrier` phase-parity operand is written modulo `num_stages` instead of modulo `2`:

- **Pinned upstream source:** `tile-ai/tilelang` commit `35850c06875bcc84751417982bf7b4d662bafdbc`
  - Warp-specialized kernel (census root 9): `examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py`, lines 13, 30, and 43 (fixture copy: `scripts/fixtures/tilelang_roots/example_warp_specialize_gemm_barrierpipe_stage2.py.txt`, git blob `a8010ca7cd95430d18317aa9b62800e4d5b0e9b6`).
  - Sequential baseline (census root 8): `examples/gemm/example_gemm.py`, lines 5–26 (fixture copy: `scripts/fixtures/tilelang_roots/example_gemm.py.txt`, git blob `b432ffd59e4173704ea820c78593a029a71e81ca`).

```python
# examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py
num_stages = 2                                                                       # line 13
...
for ko in range(T.ceildiv(K, block_K)):
    with T.ws(1):  # Producer warpgroup (TMA loads)
        T.mbarrier_wait_parity(
            mbarrier=mbars[ko % num_stages + num_stages],
            parity=((ko // num_stages) % num_stages) ^ 1,                            # line 30  <-- latent defect if num_stages != 2
        )
        ...
    with T.ws(0):  # Consumer warpgroup (GEMM)
        T.mbarrier_wait_parity(
            mbarrier=mbars[ko % num_stages],
            parity=(ko // num_stages) % num_stages,                                  # line 43  <-- latent defect if num_stages != 2
        )
```

Because line 13 hardcodes `num_stages = 2`, `(ko // num_stages) % num_stages` simplifies to `(ko // 2) % 2` — **the pinned example (`num_stages = 2`) is correct** (`upstream_parity_coincides_stage2` proves it coincides with `% 2` and is accepted by signed S2 A19). The finding below is a **candidate finding under our reading** (a latent defect when `num_stages` is changed to a value `≠ 2`, not a confirmed `#1709` bug on the pinned source, and not run on a GPU): for odd `num_stages` it fails in our hand-written S4 model (`upstreamOddLaunch`, class 1b) under PTX `lowBit` (differing from the repaired kernel only at `ko = stages²`), while for even `num_stages ≥ 4` the operand falls outside A19's `{0, 1}` range but is safe under PTX `lowBit` (`MbarrierRing.upstream_lowBit_even_safe`). Replacing `% num_stages` with `% 2` makes the warp-specialized barrier-pipe GEMM safe, data-race-free, deadlock-free, and observationally equivalent (`DistEquiv`) to the sequential TileLang GEMM loop **for every `num_stages ≥ 1` and every schedule**, proved directly per-kernel / per-cell in Lean 4 without relying on C3.

---

## 2. Tutorial Walkthrough: Why `(ko // num_stages) % num_stages` Breaks

### 2.1 How an `mbarrier` Ring Buffer Tracks Phase Parity

A `num_stages`-slot ring buffer assigns K-tile iteration `ko` to:
- **slot index:** `slot = ko % num_stages` (ranges over `0 .. num_stages - 1`),
- **lap (epoch) index:** `lap = ko // num_stages` (how many times this slot has already been used).

Each slot has two hardware `mbarrier` objects initialized at phase `0`:
- `mbars[slot]` (**full** barrier): completed by the producer's two TMA copies plus arrival; awaited by the consumer before `T.gemm`.
- `mbars[slot + num_stages]` (**empty** barrier): completed by the consumer's arrival after `T.gemm`; awaited by the producer before overwriting the slot.

A hardware `mbarrier` tracks only a **1-bit alternating phase** (`0 → 1 → 0 → 1 → …`), never `num_stages` distinct phases:
- On lap `lap`, the consumer wants `fullBar[slot]` to leave phase `lap % 2` (entering phase `(lap + 1) % 2`), so it waits with `parity = lap % 2`.
- On lap `lap`, the producer wants `emptyBar[slot]` to be in phase `lap % 2` (meaning the previous lap `lap - 1` has finished, or on `lap = 0` that the barrier is still in its fresh phase `0`), so it waits with `parity = (lap % 2) ^ 1`.

**The modulus for phase parity is always `2`, regardless of `num_stages`.**

### 2.2 What Happens for Each Value of `num_stages`

| `num_stages` | Upstream `(ko // s) % s` | First failing `ko` | Signed S2 (`A19`) | PTX ISA 9.5 `lowBit` execution | Unsourced `exact` model |
|---|---|---|---|---|---|
| **`1`** | `0, 0, 0, …` (never flips!) | `ko = 1` (slot 0, lap 1) | **Refused** (`none`) | **Data race & wrong GEMM output** (e.g., `4 ≠ 8`) | **Fails** (`ko = 1`) |
| **`2`** (pinned) | `0, 0, 1, 1, 0, 0, …` | None (coincides with `% 2`) | Accepted (masked!) | Safe (masked!) | Safe (masked!) |
| **Odd `≥ 3`** (e.g. `3`) | `0, 1, 2, 0, 1, 2, …` | `ko = 6` (S2), `ko = 9` (PTX) | **Refused** at `ko = 2s` (`parity = 2 ∉ {0,1}`) | **Data race & wrong GEMM output** at `ko = s²` (e.g., `52 ≠ 55`) | **Fails** (`ko = 2s`) |
| **Even `≥ 4`** (e.g. `4`) | `0, 1, 2, 3, 0, 1, …` | `ko = 8` (S2 / `exact`) | **Refused** at `ko = 2s` (`parity = 2 ∉ {0,1}`) | Bit 0 agrees with `% 2` (masked in hardware, violates A19 `{0,1}` contract) | **Fails** (`ko = 2s`) |

#### Case 1: `num_stages = 1` (Immediate failure on iteration 1)
For `num_stages = 1`, `(ko // 1) % 1 = 0` and `((ko // 1) % 1) ^ 1 = 1` for **every** `ko`:
1. **Producer race:** After producer fills slot `0` for `ko = 0`, `emptyBar[0]` is still at phase `0` (consumer has not read `ko = 0` yet). Producer starts `ko = 1` with `parity = 1`; since `0 % 2 ≠ 1`, the wait passes **immediately**, issuing `tma_copy` for `ko = 1` into `A_shared[0]` **concurrently** with consumer's `T.gemm` reading `ko = 0` (`upstreamOddLaunch_dataRace`).
2. **Stale consumer read:** If `ko = 0` completes first (`fullBar[0] = 1`), consumer starts `ko = 1` with `parity = 0`; since `1 % 2 ≠ 0`, the wait passes **before producer even starts `ko = 1`**, so `T.gemm` reads stale tile `0` a second time. On our concrete 2×2×4 fixture (`tileDot 0 = 2`, `tileDot 1 = 6`), the modified-`num_stages` model finishes with `C[0,0] = 4` instead of `8` (`concrete_neg_stage1`).

#### Case 2: Odd `num_stages ≥ 3` (Silent wraparound failure at lap `num_stages`, `ko = num_stages²`)
Take `num_stages = 3` (the exact same pattern holds for every odd `s ≥ 3`):
- Laps `0` (`ko = 0..2`) and `1` (`ko = 3..5`) pass operands `0` and `1` (matching `% 2`).
- Lap `2` (`ko = 6..8`) passes `parity = 2` (and `2 ^ 1 = 3`), which is **outside `{0, 1}`** and immediately refused by signed S2 `TileLangSync.underReading` (`upstream_s2_rejected_of_ne_two`).
- On PTX hardware (PTX ISA 9.5 `mbarrier.try_wait.parity` tests bit 0 of the operand, `Reading.lowBit`), lap `2`'s `2 % 2 = 0` happens to pass, **delaying the crash until lap `3` (`ko = 9 = 3²`)**, where `3 % 3 = 0` has bit `0` instead of `3 % 2 = 1`:
  - **Data race:** Once producer finishes laps `0..2` (so `fullBar[0] = 3` and `emptyBar[0] = 2`), producer enters `ko = 9` with `emptyParity = 0 ^ 1 = 1`. Because `emptyBar[0] = 2` is even (`2 % 2 ≠ 1`), producer overwrites `A_shared[0]` with tile `9` **concurrently** with consumer's `T.gemm(6)` reading `A_shared[0]` (`upstreamOddLaunch_dataRace`).
  - **Wrong GEMM output:** If iterations `0..8` complete first (`fullBar[0] = 3`), consumer enters `ko = 9` with `fullParity = 0`. Because `3 % 2 ≠ 0`, consumer reads **stale tile `6`** from slot `0` instead of tile `9`. On our concrete 1×1×10 fixture (`B[k,0] = k + 1`, exact sum `55`), the modified-`num_stages` model finishes with `C[0,0] = 52` (`55 - 10 + 7`) instead of `55` (`concrete_neg_stage3`).

#### Case 3: Even `num_stages ≥ 4` (`#1298 Q1 (b)` nuance)
For even `s ≥ 4` (e.g. `s = 4`), at `ko = 2s = 8`, `(8 // 4) % 4 = 2 ∉ {0, 1}` falls outside A19's 1-bit parity operand range `{0, 1}` and is refused by signed S2 (`upstream_s2_rejected_of_ne_two`, `concrete_neg_stage4`). Because `2 ∣ s`, bit 0 of `(lap % s)` agrees with `lap % 2`, so PTX `lowBit` lowering is safe (`MbarrierRing.upstream_lowBit_even_safe`) — a latent fragility only if lowering or static checks ever enforce `{0, 1}` operands.

---

## 3. Exact Repair

Change `% num_stages` to `% 2` in both `T.mbarrier_wait_parity` calls (lines 30 and 43):

```diff
- T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages + num_stages], parity=((ko // num_stages) % num_stages) ^ 1)
+ T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages + num_stages], parity=((ko // num_stages) % 2) ^ 1)
...
- T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages], parity=(ko // num_stages) % num_stages)
+ T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages], parity=(ko // num_stages) % 2)
```

---

## 4. Formal Verification Architecture (`bench/equiv/gemm_warp_specialized/`)

Proved per-kernel / per-cell in VeriTile S4 + S3 + signed S2 (`A19`) with **zero C3 dependence** and **zero `CountingEdge` constructions**:

- **`Spec.lean`**
  - Front-end admission of both census root 8 (`root8Program_accepted`) and census root 9 (`both_roots_accepted`).
  - Parametric multi-CTA geometry `GemmConfig` (`numM, numN, numK, BM, BN, BK, stages ≥ 1, bytesA, bytesB`), disjoint 2D shared/local/global regions and mbarrier addresses.
  - TileLang S3 contracts literally using `VeriTile.TileLang.Ops.gemmContract supportConservative` and `VeriTile.TileLang.Ops.copyContract .triv`.
  - Signed S2 link `ws_s2_events_from_underReading`: maps all 6 `SyncOp`s of `MbarrierRingS2.root9Program.syncSteps` through signed `TileLangSync.underReading r` (`A19`).
  - Exact mathematical matrix-product spec `matmulSpec A B` and `gemmDot_eq_tileDot` bridge.
- **`Sequential.lean`**
  - Defines `seqGemmLaunch cfg` (single warpgroup per CTA executing `T.clear`, `numK` iterations of `T.copy A`, `T.copy B`, `T.gemm`, and `T.copy` out).
  - Proves `seqGemmLaunch_soundLaunch`, `seqGemmLaunch_drf`, `seqGemmLaunch_no_fault`, `seqGemmLaunch_safe`, `seqGemmLaunch_canCompleteFromEveryPrefix`, `seqGemmLaunch_completes`, and `seqGemmLaunch_post`.
- **`WarpSpecialized.lean`, `WarpSpecializedStep.lean`, `WarpSpecializedSafety.lean`**
  - Defines `wsGemmLaunch cfg r` (two warpgroups `T.ws(1)` producer and `T.ws(0)` consumer per CTA, `% 2` parity, all `stages ≥ 1`, all synchronization emissions and multi-cell TMA transfers constructed from signed `TileLangSync.underReading r`).
  - Proves `wsGemmLaunch_soundLaunch` and the full per-CTA ring + memory-value + history-ordering invariant `WsInv` across every segment, fire, and TMA delivery step.
  - Proves `wsGemmLaunch_drf` (via `SyncEdge.hb_of_readsFrom` only — zero `CountingEdge`s), `wsGemmLaunch_no_fault`, `wsGemmLaunch_safe`, `wsGemmLaunch_canCompleteFromEveryPrefix`, `wsGemmLaunch_completes`, and `wsGemmLaunch_post`.
- **`Equiv.lean`**
  - **Headline theorem `gemm_warp_specialized_equiv`:** for all `cfg : GemmConfig` (all `stages ≥ 1`, all `numK`, arbitrary CTA grid and tile shapes), all `A, B`, and all `ValidGemmInit`: both `wsGemmLaunch cfg r` and `seqGemmLaunch cfg` satisfy `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv` on `observeC` and every frame-respecting `GlobalObserver`, and exact cell-for-cell agreement with `matmulSpec A B`.
  - **Genuine overlap contrast `ws_allows_producer_ahead`:** for `2 ≤ stages` and `2 ≤ numK`, exhibits a reachable prefix where producer warpgroup `T.ws(1)` advances into slot `1` (`ko = 1`) before consumer `T.ws(0)` runs a single `T.gemm`.
- **`Negative.lean`**
  - `upstream_parity_coincides_stage2`: at `stages = 2`, upstream parity matches `% 2` identically.
  - `upstream_s2_rejected_of_ne_two` & `upstream_s2_accepted_iff_stage2`: signed `TileLangSync.underReading` accepts upstream parity for all `ko` **iff** `stages = 2`.
  - `upstream_protocol_trichotomy`: packages `#1298` `MbarrierRing` (`lowBit` odd rejected, `lowBit` even safe, unsourced `exact` rejected for `stages ≠ 2`).
  - `upstreamOddLaunch` & `upstreamOddLaunch_dataRace` / `upstreamOddLaunch_corrupted_complete` / `upstreamOddLaunch_not_equiv`: full S4 GEMM failure for **every odd `stages`** (`stages * stages < numK`) under PTX `lowBit` lowering (`DataRace`, `¬ DRF`, `¬ Safe`, complete stale-read execution, `¬ DistEquiv`).
- **`Concrete.lean` & `tests/lean/equiv/GemmWarpSpecialized.lean`**
  - Zero-`open private` public client audited with `#axiomsClean` and `#guard_msgs in #print_trust_assumptions`.
  - Concrete FP16-representable multi-CTA 2×2 grid (`4×4×8`, outputs `20, 44, 80, 176`, untouched exterior cell `42`) verified across `stages = 1, 2, 3, 4` plus concrete negative witnesses (`stages = 1`: `4 ≠ 8`; `stages = 3`: `52 ≠ 55`; `stages = 4`: S2 refusal at `ko = 8`).

---

## 5. Trust & Scope Boundaries

- **Axioms & trust assumptions:** Every client theorem passes `#axiomsClean` (standard Lean base only: `propext`, `Quot.sound`, `Classical.choice`). Theorems involving `wsGemmLaunch` or `TileLangSync.underReading` depend solely on signed semantic-source assumption **A19** (`Assumption.tilelang_barrier_phase_reading`); pure front-end, `MbarrierRing`, and `upstreamOddLaunch_dataRace` theorems report `Trust assumptions: none`. Zero `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, staging imports, or `CountingEdge` constructions.
- **Warpgroup-as-one actor model vs. 128-thread arrival interleaving:** `wsGemmLaunch` models each warpgroup role (`T.ws(0)` and `T.ws(1)`) as one collective actor per CTA (`prodActor = .group c 1`, `consActor = .group c 0`), matching both `MbarrierRing` (`MbarrierRing.lean:36-37`) and TileLang S3's warpgroup-collective `gemmContract`/`copyContract` (which do not expose per-thread fragment layouts). Per-thread 128-thread arrival interleaving on the mbarrier ring itself is separately proved in `#1298` (`VeriTile/Dist/MbarrierRingS2.lean`).
- **Per-kernel S2 link vs. whole-compiler pass:** Both census root programs are parsed and accepted by the TileLang front end (`both_roots_accepted`), and all 6 synchronization ops of `root9Program.syncSteps` are mapped literally through signed `TileLangSync.underReading` (`ws_s2_events_from_underReading`). The loop control-flow wrapper (`WsPC`) is constructed per-kernel rather than by a verified whole-compiler lowering pass.
- **Unsourced `exact` reading (`#1298 Q1 (b)`):** Per owner decision of 2026-12-10 (`#1298 Q1 (b)`), `MbarrierRing.Reading.exact` has no hardware or compiler source and is cited only to record the full protocol trichotomy; all hardware-backed S4 negative theorems (`upstreamOddLaunch`) use the documented PTX ISA 9.5 `lowBit` reading, and all signed S2 rejections use A19 (`TileLangSync.underReading`), which gives no reading to parity operands outside `{0, 1}`.
- **Exact real carrier (`#1677`–`#1691`):** Following VeriTile's dtype-erased S3 contracts (`RoundingModel.triv`), GEMM arithmetic is proved over exact reals in `.of .fp16`/`.of .fp32` cells. All concrete fixture values (`1..176`, `4`, `8`, `42`, `52`, `55`) are exact IEEE-754 FP16 integers verified by `scripts/check_concrete_dtype_representable.py`.
- **Candidate finding boundary & upstream-reporting status (`#1705`, `#1709`):** The pinned upstream example (`num_stages = 2`) is correct (`upstream_parity_coincides_stage2`); any failure requires changing `num_stages` to a value `≠ 2`. For odd values, the S4 failure (`upstreamOddLaunch`) is proved on a hand-written S4 model (class 1b) under the PTX `lowBit` reading whose wait thresholds are hand-coded and differ from the repaired kernel only at `ko = stages²`. For even values `≥ 4`, the operand is only outside A19's `{0, 1}` range and is safe under `lowBit` (`MbarrierRing.upstream_lowBit_even_safe`). Nothing was run on a GPU. Under `#1709`, this is a candidate finding (not a counted finding or confirmed bug); it is recorded as a candidate on `#1705`, has not been reported upstream, and goes out only with the `#1705` batch if approved by the owner.
- **Deferred GPU agreement (V3.12):** Empirical GPU execution agreement runs (V3.12) are not included in this PR (V3.5 left `#260`'s paper scope by owner decision of 2026-12-13; PR uses `Refs #253.` pending the owner's decision on waiving the `#253` GPU sentence).
