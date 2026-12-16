# V3.8: GEMM+RS Overlap Equivalence (`#256`)

## Goal

Prove that the multi-rank overlapped Tutorial 08 GEMM+reduce-scatter launch (`VeriTile.Bench.T08.RingHandoff.launch`) and the non-overlapped sequential composition (`GEMM` then `reduce-scatter`, `seqLaunch`) produce identical outputs under **all schedules** on the signed T08 single-node `N = 4` geometry (proved directly by forward simulation and happens-before transport; the headline does **not** use `#244` `Chunked.overlap`), compose with the unsigned `T08.Overlap.consumer_gemm_reduce_scatter`, verify a non-vacuous nonzero multi-rank instance, and prove a negative control showing that removing the ready wait breaks safety, data-race freedom, and observational equivalence. The public client also instantiates `#244` `Chunked.overlap` (with `#1559` distinct-CTA support) on two hand-written 4-chunk layouts at T08 cell addresses that take only `cells`/`symm`/`reach`/`gridRank` from `RingHandoff.launch` and are **not** linked to the T08 launch or front end (the link is tracked separately in `#1575`).

## Architecture

- **`bench/equiv/gemm_rs_overlap/Sequential.lean`**
  - Defines the 36-actor non-overlapped launch `seqLaunch w vals` on the exact signed T08 single-node `N = 4` geometry (32 K19 producers `prod r s q` + 4 ring consumers `ring r`). Each consumer `ring r` awaits all four local GEMM ready flags (`inFlagAddr r (segOf r 0..3)`) before initiating stage-0 NBI ring transfer `putEmit r 0` or executing any K21 reduction segment.
  - Proves `seq_sound_launch : SoundLaunch (seqLaunch w vals)`.
  - Proves `seq_non_overlap`: while any local GEMM segment on rank `r` has counter `< 2`, `ring r` has initiated zero ring transfers and executed zero K21 reduction segments.
  - Constructs a step-preserving forward simulation `seq_sim_overlapped` from every reachable run of `seqLaunch` to a reachable run of `RingHandoff.launch` preserving identical memory (`cSeq.mem = sw.cOvl.mem`), mapped pending transfers, and exact history correspondence (`idxMap` / `earlyTag`) for happens-before transport.

- **`bench/equiv/gemm_rs_overlap/Equiv.lean`**
  - Transports happens-before (`hb_transport`) from `RingHandoff.launch` to `seqLaunch` using only `po`, `transfer`, and `SyncEdge`/`ReadsFrom` (zero `CountingEdge` constructions).
  - Proves all-schedule `seq_drf`, `seq_no_fault`, `seq_safe`, `seq_post`, `seq_can_complete_from_every_prefix`, and `seq_completes`.
  - Proves headline equivalence theorems:
    - `gemm_rs_overlap_equiv`: both `RingHandoff.launch` and `seqLaunch` satisfy `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv` on `observeOutputs` and every frame-respecting observation, and exact cell-by-cell agreement on all 8 `outAddr r q` cells matching `gemmReduceScatter` and the exact mathematical sum across every pair of complete schedules.
    - `gemm_rs_overlap_matches_t08_correct`: specializes to `T08.Overlap.lhs` / `T08.Overlap.rhs` and proves exact agreement with `gemmReduceScatter T08.Overlap.tree`.
    - `gemm_rs_overlap_agrees_with_fourStream`: composes with the unsigned `T08.Overlap.consumer_gemm_reduce_scatter` to show that every complete run of `RingHandoff.launch`, `seqLaunch`, and T06's `FourStream.launch` agrees on all 4 ranks' outputs under the signed `LocalExact`/`NodeExact` BF16 exactness premises.
    - `overlapped_allows_early_stage0`: genuine overlap contrast exhibiting an 11-step reachable prefix of `RingHandoff.launch` where `ring 0` initiates and delivers stage 0 to rank 3 while segments 1, 2, 3 still have counter `0` (impossible in `seqLaunch` by `seq_non_overlap`).

- **`bench/equiv/gemm_rs_overlap/Negative.lean`**
  - Defines `noWaitLaunch w vals`: the exact 36-actor overlapped T08 ring launch with the consumer's `waitInEmit` ready-waits on `inFlagAddr` removed.
  - Proves `noWait_sound_launch : SoundLaunch (noWaitLaunch w vals)`.
  - Proves `noWait_race`: a concrete 4-step prefix exhibits a `DataRace` on `inAddr 0 (segOf 0 0) false` between the unguarded stage-0 transfer delivery load and the producer's plain store.
  - Proves `noWait_not_drf_not_safe`: `¬ DRF` and `¬ Safe`.
  - Proves `noWait_stale_complete`: from any initial state holding stale pre-GEMM values `stale` in `inAddr`, there exists a complete schedule where all 4 ring consumers complete the entire reduce-scatter before any producer writes `inAddr`, producing `(ringOrder r).eval (fun p => stale p r q)` in every `outAddr r q`.
  - Proves `noWait_not_equiv`: whenever the stale and produced reductions differ at some `(r, q)`, `noWaitLaunch` fails `DRF`, `Safe`, `DistEquiv` against both `seqLaunch` and `RingHandoff.launch`, and exhibits a complete execution whose observed outputs strictly disagree with every complete run of both safe launches.

- **`bench/equiv/gemm_rs_overlap/Concrete.lean`**
  - Non-vacuous 4-rank × 4-row × 2-column (`K = 2`) concrete fixture (`concreteA`, `concreteB`, `cleanInit`) with nonzero tile entries and untouched frame cell `neighborAddr = 42`.
  - `concrete_gemm_rs_equiv`: verifies `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv`, frame preservation (`neighborAddr = 42`), and all 8 exact nonzero outputs (`98, 126, 122, 158, 146, 190, 170, 222`, all BF16-representable at every input, intermediate, and output, with all 8 products per output cell strictly distinct and nonzero) on every complete schedule of both launches.
  - `concrete_t08_correct_match`: verifies concrete rational `(concreteA_rat, concreteB_rat)` outputs (`38, 50, 62, 74`) against `gemmReduceScatter T08.Overlap.tree`.
  - `concrete_noWait_negative`: instantiates `noWait_not_equiv` on the exact same fixture, proving `¬ DRF`, `¬ Safe`, `¬ DistEquiv`, and exhibiting a complete stale-read run outputting `0` at `(rank 0, col 0)` against `98` on every complete run of both `seqLaunch` and `RingHandoff.launch`.

- **`tests/lean/equiv/GemmRsOverlap.lean`**
  - Zero-`open private` public client instantiating every headline theorem above (`client_gemm_rs_overlap_equiv`, `client_matches_t08_correct`, `client_overlap_contrast`, `client_concrete_nonzero_equiv`, `client_noWait_negative`) and separately instantiating `#244` `VeriTile.Equiv.Optimization.Chunked.overlap` (`eager` vs `delayed`) on two hand-written 4-chunk layouts at T08 cell addresses (`client_chunked_overlap_t08_same_rank` for same-rank distinct-CTA enabled by `#1559`, and `client_chunked_overlap_t08_reduce` for cross-rank 4-chunk reduction) that take only `cells`/`symm`/`reach`/`gridRank` from `RingHandoff.launch` and are **not** linked to the T08 launch or front end.

## Trust & Scope Notes

- Every headline and client theorem passes `#axiomsClean` (standard Lean base only: `propext`, `Quot.sound`, `Classical.choice`) and `#print_trust_assumptions` (`none`).
- **Lean-model trust caveat:** `"Trust assumptions: none"` holds for the Lean model only. Because each `ring r` fuses the host loop into one CTA, a real implementation relies on `same_rank_current_stream_order`.
- Zero `sorry`, `admit`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, or new `CountingEdge` constructions.
- All files under `bench/equiv/gemm_rs_overlap/` obey `scripts/check_bench_staging_imports.py`; `#244` `VeriTile.Staging.Equiv.EquivLibSpec` is imported only in `tests/lean/equiv/GemmRsOverlap.lean`.
- **Producer-cut scope:** Both launches (`RingHandoff.launch` and `seqLaunch`) start at the post-GEMM store of precomputed `gemmVals A B`, and the K19 GEMM loop is in neither launch (inheriting signed T08's producer cut). The equivalence therefore covers publication and reduce-scatter order over precomputed GEMM tiles, not the GEMM loop itself.
- **Geometry & arithmetic scope:** The multi-rank equivalence covers the fixed single-node `N = 4` T08 ring geometry (4 ranks, 4 segments, 2 columns per segment, matching signed `T08.RingHandoff.launch`) for arbitrary inner GEMM dimension `K`. `RingHandoff.launch` and `seqLaunch` operate on exact real-valued `.of .bf16 (some x)` cells (matching signed `RingHandoff.launch` and K21); floating-point/BF16 rounding exactness is bridged at the unsigned `T08.Overlap.consumer_gemm_reduce_scatter` boundary (connecting to T06's `FourStream.launch`) via its signed `LocalExact` / `NodeExact` premises.
- **Role of `#244` `Chunked.overlap`:** The headline 36-actor multi-rank T08 ring equivalence (`gemm_rs_overlap_equiv`) does **not** use `Chunked.overlap`; it is proved directly by forward simulation (`seq_sim_overlapped`) and happens-before transport (`hb_transport`) between `RingHandoff.launch` and `seqLaunch`. The two `Chunked.overlap` clients in `tests/lean/equiv/GemmRsOverlap.lean` use hand-written 4-chunk layouts at T08 cell addresses that take only `cells`/`symm`/`reach`/`gridRank` from `RingHandoff.launch` and are **not** linked to the T08 launch or front end (the link is tracked separately in `#1575`).
- **Out of scope:** GPU agreement runs (V3.12, `#260`) are explicitly out of scope for `#256`.
