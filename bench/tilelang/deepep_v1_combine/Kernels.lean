import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.Spec.MoE
import VeriTile.Triton.Float

/-! # DeepEP v1 intranode port (TileScale `9ba8a605`): Part 2 — Layout (K22), Notify Combine (K27), and Combine (K28)

Hand-written Lean transcription of the DeepEP version 1 intranode layout, notify-combine,
and combine kernels from TileScale commit `9ba8a605d347f600a95d0275e2639cb00122c084`
(`examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py`,
`examples/distributed/deepseek_deepep/intranode/combine.py`), compared against the DeepEP v1
reference (`b57e5e212ab75350f53c72064333e4fe1076b1da` / `567632dd59810d77b3cc05553df953cc0f779799`).

## Admission, Pin Fidelity, and Source-Reading Bridge (A6, A10, A11)

TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375 (`71e71457` surface), but
lowering an admitted program to a `Dist.Launch` is not implemented. Accordingly, this module provides a
**hand-written Lean transcription** checked mechanically by `check_sources.py` against the
pinned `9ba8a605` metadata in this repository:
- `experiments/interp_gpu/deepep_v1/source-sha256.json`
- `experiments/interp_gpu/deepep_v1/combine-cta.patch` (G3 `#636` CTA-scope shared-array variant)
- `experiments/interp_gpu/deepep_v1/dispatch-release.patch` (G2(a) `DC:265` `channel_head_idx` release store)
- `experiments/interp_gpu/deepep_v1/CombineVariant.md` and `combine-cta.cu`
  (SHA-256 `efd51079bc674e76309fde260b6e8a1d11bad122e057cad72cec023de283460f`)
- `documents/dist/DeepEPInventory.md` (§4.2) and `documents/dist/EventControlFlow.md` (§4.2, §5)

**Source-reading bridge (prose note; not a Lean hypothesis):**
- At the `9ba8a605` pin, `T.wait_ge` and `T.wait_ne` omit explicit scope and semantics strings
  in source (`tilelang/language/distributed/common.py:135–142`). Reading them as
  `scope="sys"`, `semantics="acquire"` in `dc175_wait_ge_head_lower` rests on **A6** in prose.
- The §5.5 TileScale rows in `VeriTile.Dist.Event.Instances` (`Rows.TileScale.*`) and their
  documentation evidence live at TileScale `main` commit `71e71457`; applying those `71e71457`
  rows to the `9ba8a605` DeepEP v1 port rests on **A10** (`deepep_v1_calls_read_by_main_rows`)
  in prose only. A10 is not a Lean hypothesis here, so `#print_trust_assumptions` does not list it.
- Block-scoped CTA release/acquire on `shared_channel_tail_idx`, `warp_channel_head_idx`, and
  `warp_retired` in K28 (`#636` variant) rests on **A11** (`deepep_v1_cta_scope_is_block`).

## Stated Boundaries (NO proof depends on `T.barrier_blocks` exit acquire, E-TS19)

1. **K22 (`get_dispatch_layout_main`, `DL:78–154`)** is recorded as an explicit **boundary record**
   (`K22LayoutBoundary`, fields set by hand; no source reading is checked — not evidence for K22):
   it documents that K22 emits no distributed synchronization event, and its 256 CTA threads write
   rows of `tokens_per_expert_per_thread` / `tokens_per_rank_per_thread` (`DL:88–108`) and then
   read all rows (`DL:119–152`) with **no barrier call in the source** (unestablished intra-CTA
   order, marked **U** in `DeepEPInventory.md` §4.2 and `EventControlFlow.md` §1.1, §4.2).
2. **K27 (`cached_notify_combine_main`, `DC:25–71`)** is recorded as an explicit **stated boundary**:
   its inter-block rendezvous calls `T.sync_blocks` (`DC:36`) and `T.barrier_blocks` (`DC:39`).
   Per `PrimitiveSources.md` E-TS7, E-TS8, E-TS19 (owner list 46 item 5), `T.barrier_blocks`
   carries a system-scope release on entry and **no acquire on exit** (`.plain` wait), and both
   block barriers lie in `Scale.Comm.noCounterpart`. No theorem in this library relies on
   `T.barrier_blocks` exit acquire; the K28 combine witness in `CombineContract.lean` records the
   post-K27 setup as an explicit boundary record (`PostK27Boundary`, fields set by hand; no source
   reading is checked — not evidence for K27).

## Address Abstraction Note

Every `*_lower` lemma in this file holds for an arbitrary address `p : Addr` (or arbitrary
address lists `srcs dsts : List Addr`), verifying the S2 primitive lowering via
`Scale.Mem.lower .deepEPIntranode9ba8a605` and `Scale.Comm.lowerWait`. Concrete address
wiring for the two-rank combine S4 launch lives in `CombineContract.lean`.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.Kernels

open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.TileLang.Scale
open VeriTile.Triton
open scoped BigOperators

/-! ## Section 1: Boundary Records — K22 (`DL:78–154`) and K27 (`DC:25–71`) -/

/-- Boundary record for K22 (`get_dispatch_layout_main`, `DL:78–154`): **fields set by hand; no
source reading is checked** (this record is NOT formal evidence for K22). It records the prose
boundary that `DL:88–108` writes per-thread rows of CTA-shared `tokens_per_expert_per_thread` and
`tokens_per_rank_per_thread`, and `DL:119–152` reads all rows with no barrier call in source
(unestablished intra-CTA order **U**, `DeepEPInventory.md` §4.2, `EventControlFlow.md` §4.2). -/
structure K22LayoutBoundary where
  /-- Number of ranks (`R`). -/
  numRanks : Nat
  /-- Number of tokens on this rank. -/
  numTokens : Nat
  /-- Distributed events recorded for K22 (field set by hand to `[]`). -/
  distEvents : List Event
  /-- Whether K22 contains a source-level intra-CTA barrier between `DL:88–108` and `DL:119–152`
  (field set by hand to `false`). -/
  hasSourceIntraCtaBarrier : Bool
  /-- Whether the compiler inserts an implicit intra-CTA barrier (unchecked `U`, field set by
  hand to `false`). -/
  intraCtaOrderEstablished : Bool

/-- Hand-populated K22 (`DL:78–154`) boundary record instance for `numRanks` ranks and `numTokens`
tokens (fields set by hand; no source reading is checked; not evidence for K22). -/
def k22Boundary (numRanks numTokens : Nat) : K22LayoutBoundary where
  numRanks := numRanks
  numTokens := numTokens
  distEvents := []
  hasSourceIntraCtaBarrier := Bool.false
  intraCtaOrderEstablished := Bool.false

/-- Field projection on the hand-populated boundary record `k22Boundary` (fields set by hand; no
source reading is checked; not evidence for K22). -/
theorem k22_emits_no_dist_events (numRanks numTokens : Nat) :
    (k22Boundary numRanks numTokens).distEvents = [] := rfl

/-- Field projection on the hand-populated boundary record `k22Boundary` (fields set by hand; no
source reading is checked; not evidence for K22). -/
theorem k22_unestablished_intra_cta_order (numRanks numTokens : Nat) :
    (k22Boundary numRanks numTokens).hasSourceIntraCtaBarrier = Bool.false ∧
      (k22Boundary numRanks numTokens).intraCtaOrderEstablished = Bool.false := ⟨rfl, rfl⟩

/-- Boundary record for the post-K27 (`cached_notify_combine_main`, `DC:25–71`) start-state
precondition assumed by the K28 combine model in `CombineContract.lean`: **fields set by hand; no
source reading is checked** (not evidence for K27). Taking this precondition as an explicit
boundary record ensures no proof relies on `T.barrier_blocks` exit acquire (E-TS19). Note that
in `initialPostK27Boundary`, `dispatchOutputsVisible` is a statement about the specification
tensor (`MoEDispatch ... twoRankRecv`), not about S4 memory. -/
structure PostK27Boundary (numRanks numTokens : Nat) where
  /-- Channel head/tail metadata cleared to 0 prior to K28 launch. -/
  channelIndicesZeroed : Prop
  /-- `send_head[t, r]` entries of `-1` rewritten to negative next-expected position `-next - 1`
  (`DC:40–69`). -/
  sendHeadRewritten : Prop
  /-- Specification-level dispatch visibility property (in `initialPostK27Boundary`, a statement
  about the specification tensor `MoEDispatch ... twoRankRecv`, not about S4 memory). -/
  dispatchOutputsVisible : Prop

/-- `DC:36` (`cached_notify_combine_main`): `T.sync_blocks(barrier_signal)` lowers to a
rendezvous barrier with `.plain` arrival and `.plain` wait (no memory order; E-TS7, E-TS8, A10). -/
theorem dc36_sync_blocks_lower (x : Args) (e c : Nat) :
    Rows.TileScale.«sync_blocks».instantiate { x with epoch := e + 1, count := c + 1 } =
      some (.barrier (.bump ⟨.rendezvous (4 * x.key + 2), .add, 1, .plain⟩)
                     (.wait (.rendezvous (4 * x.key + 2)) .ge ((e + 1) * (c + 1)) .plain)
                     Bool.false) :=
  rfl

/-- `DC:39` (`cached_notify_combine_main`): `T.barrier_blocks(barrier_signal)` lowers to a
rendezvous barrier with `.atomic .sys .release` on entry and **`.plain` (no acquire) on exit**
(E-TS7, E-TS8, E-TS19, A10). -/
theorem dc39_barrier_blocks_lower (x : Args) (e c : Nat) :
    Rows.TileScale.«barrier_blocks».instantiate { x with epoch := e + 1, count := c + 1 } =
      some (.barrier (.bump ⟨.rendezvous (4 * x.key + 2), .add, 1, .atomic .sys .release⟩)
                     (.wait (.rendezvous (4 * x.key + 2)) .ge ((e + 1) * (c + 1)) .plain)
                     Bool.false) :=
  rfl

/-- `DC:56` (`cached_notify_combine_main`): `T.ld(send_head[token_idx, rank_id], nc=True)`
lowers to a W1 plain load at arbitrary address `p : Addr`. -/
theorem dc56_send_head_ld_nc_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- Negative primitive control (K27 / E-TS19): `T.barrier_blocks` has no Triton-distributed /
SHMEM counterpart in `Scale.Comm.noCounterpart`. -/
theorem k27_barrier_blocks_in_noCounterpart :
    Rows.TileScale.«barrier_blocks» ∈ Comm.noCounterpart := by
  simp [Comm.noCounterpart]

/-- Negative primitive control (K27 / E-TS8): `T.sync_blocks` has no Triton-distributed /
SHMEM counterpart in `Scale.Comm.noCounterpart`. -/
theorem k27_sync_blocks_in_noCounterpart :
    Rows.TileScale.«sync_blocks» ∈ Comm.noCounterpart := by
  simp [Comm.noCounterpart]

/-- Negative primitive control (E-TS19, owner list 46 item 5): `T.barrier_blocks` carries no
exit acquire (`.plain` wait), so its entry release and exit wait form **no `SyncEdge`** for any
`reach`, address `p`, rendezvous `key`, participant `count`, or pair of agents `a b`. -/
theorem k27_barrier_blocks_no_exit_acquire_syncEdge
    (reach : ShmemReach) (p : Addr) (key count : Nat) (a b : Agent) :
    ¬ SyncEdge reach p
        (a, .bump ⟨.rendezvous (4 * key + 2), .add, 1, .atomic .sys .release⟩)
        (b, .wait (.rendezvous (4 * key + 2)) .ge count .plain) :=
  not_syncEdge_of_plain (c := .rendezvous (4 * key + 2)) (.inr rfl)

/-- Negative primitive control (E-TS8): `T.sync_blocks` has `.plain` entry and `.plain` exit,
forming no `SyncEdge`. -/
theorem k27_sync_blocks_no_syncEdge
    (reach : ShmemReach) (p : Addr) (key count : Nat) (a b : Agent) :
    ¬ SyncEdge reach p
        (a, .bump ⟨.rendezvous (4 * key + 2), .add, 1, .plain⟩)
        (b, .wait (.rendezvous (4 * key + 2)) .ge count .plain) :=
  not_syncEdge_of_plain (c := .rendezvous (4 * key + 2)) (.inl rfl)

/-! ## Section 2: K28 (`combine_main`, `DC:119–352`) Arbitrary-Address `*_lower` Lemmas

Every call site below is lowered via `Scale.Mem.lower .deepEPIntranode9ba8a605` (with A10/A11)
or `Scale.Comm.lowerWait` (with A6/A10) for arbitrary `p : Addr`. -/

/-- `DC:175–179` (K28 sender): `T.wait_ge(channel_head_idx[...], expected, peer=send_rank_id)`
lowers under A6/A10 to a system-scope acquire GE wait on arbitrary word `p : Addr`. -/
theorem dc175_wait_ge_head_lower (p : Addr) (v : Nat) (x : Args) :
    Comm.lowerWait .ge "sys" "acquire" { x with word := p, value := v } =
      some (.events [.wait (.word p) .ge v (.atomic .sys .acquire)]) :=
  Comm.lowerWait_eq (scope := "sys") (semantics := "acquire")
    (m := .atomic .sys .acquire) rfl .ge { x with word := p, value := v }

/-- `DC:189–196` (K28 sender): `T.put_warp(..., dst_pe=send_rank_id)` lowers under W1/E-TS1/E-TS3
to plain per-lane load+store pairs over arbitrary source/destination lists of equal length. -/
theorem dc189_put_warp_lower (srcs dsts : List Addr) (x : Args) (h : srcs.length = dsts.length) :
    Rows.TileScale.«put_warp».instantiate { x with src := srcs, dst := dsts } =
      some (.lanes ((srcs.zip dsts).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st Rows.TileScale.«put_warp» (by simp [Comm.copyRows])
    { x with src := srcs, dst := dsts } h).1

/-- `DC:201` (K28 sender): `T.ld(src_idx[...], nc=True)` lowers to a W1 plain load. -/
theorem dc201_src_idx_ld_nc_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- `DC:202` (K28 sender): `T.st(channel_src_idx_buffers[...], dst_pe=send_rank_id)` (default
weak) lowers to a W1 plain store. -/
theorem dc202_channel_src_idx_st_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) :=
  rfl

/-- `DC:207` (K28 sender): `T.ld(topk_weights[...], nc=True)` lowers to a W1 plain load. -/
theorem dc207_topk_weights_ld_nc_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- `DC:208–210` (K28 sender): `T.st(channel_topk_weights_buffers[...], dst_pe=send_rank_id)`
(default weak) lowers to a W1 plain store. -/
theorem dc208_channel_topk_weights_st_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) :=
  rfl

/-- `DC:218–224` (K28 sender): `T.st(channel_tail_idx[...], scope="sys", sem="release",
dst_pe=send_rank_id)` lowers to a system-scope release store. -/
theorem dc218_channel_tail_st_release_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) :=
  rfl

/-- `DC:230, 232` (K28 receiver, `#636` `combine-cta.patch`): ordinary int32 zero-initialization
of `warp_retired` and `warp_channel_head_idx` prior to the whole-block barrier at `DC:237`. -/
theorem dc230_232_shared_init_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "cta" "weak" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) :=
  rfl

/-- `DC:247` (K28 receiver warp 0, `#636` `combine-cta.patch`, A11):
`T.ld(warp_retired[i], retired_i, sem="acquire", scope="cta")` lowers to a CTA-scope acquire load. -/
theorem dc247_warp_retired_ld_cta_acquire_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .cta .acquire)]]) :=
  rfl

/-- `DC:253` (K28 receiver warp 0): `T.ld(channel_tail_idx[...], sem="acquire", scope="sys")`
lowers to a system-scope acquire load. -/
theorem dc253_channel_tail_ld_sys_acquire_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .sys .acquire)]]) :=
  rfl

/-- `DC:255` (K28 receiver warp 0, A11): `T.st(shared_channel_tail_idx[lane_id], new_tail,
sem="release", scope="cta")` lowers to a CTA-scope release store. -/
theorem dc255_shared_tail_st_cta_release_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "cta" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .cta .release)]]) :=
  rfl

/-- `DC:261` (K28 receiver warp 0, `#636` `combine-cta.patch`, A11):
`T.ld(warp_retired[i], retired_i, sem="acquire", scope="cta")` lowers to a CTA-scope acquire load. -/
theorem dc261_warp_retired_ld_cta_acquire_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .cta .acquire)]]) :=
  rfl

/-- `DC:262` (K28 receiver warp 0, `#636` `combine-cta.patch`, A11):
`T.ld(warp_channel_head_idx[i, lane_id], head_i, sem="acquire", scope="cta")` lowers to a
CTA-scope acquire load. -/
theorem dc262_warp_head_ld_cta_acquire_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .cta .acquire)]]) :=
  rfl

/-- `DC:265` (K28 receiver warp 0, **G2(a) repaired** per `dispatch-release.patch`, also present
upstream in `intranode.cu:870`): `T.st(channel_head_idx[...], min_head, sem="release",
scope="sys")` lowers to a system-scope release store. -/
theorem dc265_channel_head_st_sys_release_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) :=
  rfl

/-- `DC:265` (**unmodified G2(a)**): `T.st(channel_head_idx[...], min_head, sem="relaxed",
scope="sys")` lowers to a system-scope **relaxed** store (no release side). -/
theorem dc265_unmodified_channel_head_st_sys_relaxed_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .relaxed)]]) :=
  rfl

/-- `DC:281` (K28 reduction warps): `T.ld(send_head[token_idx, lane_id], nc=True)` lowers to a
W1 plain load. -/
theorem dc281_send_head_ld_nc_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- `DC:284, 286` (K28 reduction warps, A11): `T.ld(shared_channel_tail_idx[lane_id], ...,
sem="acquire", scope="cta")` lowers to a CTA-scope acquire load. -/
theorem dc284_286_shared_tail_ld_cta_acquire_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p (.atomic .cta .acquire)]]) :=
  rfl

/-- `DC:312–316` (K28 reduction warps): `T.ld(channel_x_buffers[...], nc=True)` lowers to a
W1 plain load. -/
theorem dc312_channel_x_ld_nc_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- `DC:333–337` (K28 reduction warps): `T.ld(channel_topk_weights_buffers[...], nc=True)` lowers
to a W1 plain load. -/
theorem dc333_channel_weights_ld_nc_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- `DC:343–345` (K28 reduction warps, `#636` `combine-cta.patch`, A11):
`T.st(warp_channel_head_idx[warp_id, lane_id], ..., sem="release", scope="cta")` lowers to a
CTA-scope release store. -/
theorem dc343_345_warp_head_st_cta_release_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "cta" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .cta .release)]]) :=
  rfl

/-- `DC:350` (K28 reduction warps, `#636` `combine-cta.patch`, A11):
`T.st(warp_retired[warp_id], 1, sem="release", scope="cta")` lowers to a CTA-scope release store. -/
theorem dc350_warp_retired_st_cta_release_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "cta" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .cta .release)]]) :=
  rfl

/-- Unmodified G3 lowering control (`DC:247, 261, 262, 343–345, 350`): plain/relaxed CTA-scope
accesses under `Scale.Mem.lower .deepEPIntranode9ba8a605` stay `.plain` (A11 excludes semantics
other than acquire/release with `scope="cta"`). -/
theorem k28_unmodified_g3_cta_plain_and_relaxed_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 .st "cta" "weak" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) ∧
    Mem.lower .deepEPIntranode9ba8a605 .st "cta" "relaxed" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) ∧
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) ∧
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "relaxed" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- A11 pin-specificity control: outside the pinned DeepEP v1 intranode port (i.e., under
`tileScale71e7145`), `scope="cta"` release/acquire lowers to `.plain`. -/
theorem a11_cta_scope_restricted_to_deepep_pin (p : Addr) (x : Args) :
    Mem.lower .tileScale71e7145 .st "cta" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) ∧
    Mem.lower .tileScale71e7145 (.ld Bool.false) "cta" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  ⟨rfl, rfl⟩

/-! ## Section 3: Positive & Negative `SyncEdge` Theorems for K28 (G2(a) + G3) -/

/-- Positive cross-rank `SyncEdge`: K28 sender's `DC:218` `channel_tail_idx` `sys` release store
synchronizes with receiver warp 0's `DC:253` `sys` acquire load across arbitrary agents (including
distinct ranks). -/
theorem k28_channel_tail_sys_syncEdge
    (reach : ShmemReach) (tailCell payloadCell : Addr) (sender receiver : Agent) :
    SyncEdge reach payloadCell
      (sender, .access .store tailCell (.atomic .sys .release))
      (receiver, .access .load tailCell (.atomic .sys .acquire)) :=
  ⟨.word tailCell, .atomic .sys .release, .atomic .sys .acquire,
    by simp [Event.releaseOf?, AccessKind.writes],
    by simp [Event.acquireOf?, AccessKind.reads],
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Positive cross-rank `SyncEdge` (G2(a) repaired): K28 receiver warp 0's repaired `DC:265`
`channel_head_idx` `sys` release store (`dispatch-release.patch` / upstream `intranode.cu:870`)
synchronizes with sender's `DC:175` `T.wait_ge` `sys` acquire wait across arbitrary agents. -/
theorem k28_channel_head_g2a_repaired_syncEdge
    (reach : ShmemReach) (headCell payloadCell : Addr) (expected : Nat)
    (receiver sender : Agent) :
    SyncEdge reach payloadCell
      (receiver, .access .store headCell (.atomic .sys .release))
      (sender, .wait (.word headCell) .ge expected (.atomic .sys .acquire)) :=
  ⟨.word headCell, .atomic .sys .release, .atomic .sys .acquire,
    by simp [Event.releaseOf?, AccessKind.writes],
    by simp [Event.acquireOf?],
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Positive intra-CTA `SyncEdge` (A11): warp 0's `DC:255` CTA release store to
`shared_channel_tail_idx` synchronizes with a reduction warp's `DC:284/286` CTA acquire load
within the same CTA `c`. -/
theorem k28_shared_tail_cta_syncEdge
    (reach : ShmemReach) (sharedTailCell payloadCell : Addr) {c : Cta}
    {w0 w1 : Agent} (h0 : w0.cta? = some c) (h1 : w1.cta? = some c) :
    SyncEdge reach payloadCell
      (w0, .access .store sharedTailCell (.atomic .cta .release))
      (w1, .access .load sharedTailCell (.atomic .cta .acquire)) :=
  ⟨.word sharedTailCell, .atomic .cta .release, .atomic .cta .acquire,
    by simp [Event.releaseOf?, AccessKind.writes],
    by simp [Event.acquireOf?, AccessKind.reads],
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, h0, h1]⟩

/-- Positive intra-CTA `SyncEdge` (G3 `#636` `combine-cta.patch`, A11): a reduction warp's
`DC:343–345` CTA release store to `warp_channel_head_idx` synchronizes with warp 0's `DC:262`
CTA acquire load within the same CTA `c`. -/
theorem k28_warp_head_cta_syncEdge
    (reach : ShmemReach) (warpHeadCell payloadCell : Addr) {c : Cta}
    {redWarp warp0 : Agent} (hred : redWarp.cta? = some c) (h0 : warp0.cta? = some c) :
    SyncEdge reach payloadCell
      (redWarp, .access .store warpHeadCell (.atomic .cta .release))
      (warp0, .access .load warpHeadCell (.atomic .cta .acquire)) :=
  ⟨.word warpHeadCell, .atomic .cta .release, .atomic .cta .acquire,
    by simp [Event.releaseOf?, AccessKind.writes],
    by simp [Event.acquireOf?, AccessKind.reads],
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, hred, h0]⟩

/-- Positive intra-CTA `SyncEdge` (G3 `#636` `combine-cta.patch`, A11): a reduction warp's
`DC:350` CTA release store to `warp_retired` synchronizes with warp 0's `DC:247/261` CTA acquire
load within the same CTA `c`. -/
theorem k28_warp_retired_cta_syncEdge
    (reach : ShmemReach) (warpRetiredCell payloadCell : Addr) {c : Cta}
    {redWarp warp0 : Agent} (hred : redWarp.cta? = some c) (h0 : warp0.cta? = some c) :
    SyncEdge reach payloadCell
      (redWarp, .access .store warpRetiredCell (.atomic .cta .release))
      (warp0, .access .load warpRetiredCell (.atomic .cta .acquire)) :=
  ⟨.word warpRetiredCell, .atomic .cta .release, .atomic .cta .acquire,
    by simp [Event.releaseOf?, AccessKind.writes],
    by simp [Event.acquireOf?, AccessKind.reads],
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, hred, h0]⟩

/-- Scope-boundary control: CTA-scoped release/acquire forms **no `SyncEdge`** across distinct
CTAs (when `a.cta? ≠ b.cta?`). -/
theorem k28_cta_no_syncEdge_across_ctas
    (reach : ShmemReach) (sharedCell payloadCell : Addr) {a b : Agent}
    (hne : a.cta? ≠ b.cta?) :
    ¬ SyncEdge reach payloadCell
        (a, .access .store sharedCell (.atomic .cta .release))
        (b, .access .load sharedCell (.atomic .cta .acquire)) := by
  intro h
  have hcov := h.covers (c := .word sharedCell) (c' := .word sharedCell)
    (s := .cta) (s' := .cta) (o := .release) (o' := .acquire)
    (by simp [Event.releaseOf?, AccessKind.writes])
    (by simp [Event.acquireOf?, AccessKind.reads])
  exact hne hcov.1.2

/-- Negative primitive control (G3 unmodified `DC:343–345 → DC:262` and `DC:350 → DC:247, 261`):
unmodified plain/relaxed shared-array accesses on `warp_retired` or `warp_channel_head_idx` form
**no CTA `SyncEdge`** and **directly `Conflict`** under `conflict_of_plain` (I1/W1). -/
theorem k28_g3_unmodified_plain_shared_no_syncEdge_and_conflict
    (reach : ShmemReach) (sharedCell payloadCell : Addr) (redWarp warp0 : Agent) :
    ¬ SyncEdge reach payloadCell
        (redWarp, .access .store sharedCell .plain)
        (warp0, .access .load sharedCell .plain) ∧
      Conflict
        (redWarp, .access .store sharedCell .plain)
        (warp0, .access .load sharedCell .plain) :=
  ⟨not_syncEdge_of_plain (c := .word sharedCell) (.inl rfl),
   conflict_of_plain (kind := .store) (kind' := .load) (p := sharedCell) (mode := .plain)
     (by simp [Event.accesses]) (by simp [Event.accesses]) (Or.inl rfl)⟩

/-- Negative primitive control (G2(a) unmodified `DC:265 → DC:175`): unmodified `DC:265` stores
`channel_head_idx` with `sem="relaxed"` (`scope="sys"`), which has no release side and forms
**no cross-rank `SyncEdge`** with the sender's `T.wait_ge` acquire wait. -/
theorem k28_g2a_unmodified_head_relaxed_no_syncEdge
    (reach : ShmemReach) (headCell payloadCell : Addr) (expected : Nat)
    (receiver sender : Agent) :
    ¬ SyncEdge reach payloadCell
        (receiver, .access .store headCell (.atomic .sys .relaxed))
        (sender, .wait (.word headCell) .ge expected (.atomic .sys .acquire)) := by
  rintro ⟨c, m, m', hrel, hacq, hpairs⟩
  simp [Event.releaseOf?, AccessKind.writes] at hrel
  obtain ⟨rfl, rfl⟩ := hrel
  simp [Event.acquireOf?] at hacq
  obtain ⟨rfl, rfl⟩ := hacq
  simp [Mode.Pairs, MemOrder.releases] at hpairs

/-! ## Section 4: Two-Rank MoE Dispatch → Expert → Combine Round-Trip (`moeCombine_of_moeDispatch`)
and Exact IEEE BF16 / FP32 Accumulation Witness

Concrete two-rank (`WORLD_SIZE = 2`, 2 tokens per rank, scalar hidden slot `Unit`) instance:
- Rank 0 tokens: `x(0, 0) = 4` routed to `{0, 1}` (weights `1/4`, `3/4`; expert outputs `1`, `3`;
  combined `1 + 3 = 4`); `x(0, 1) = 10` routed to `{1}` (weight `1/2`; expert output `5`;
  combined `5`). Rank 1 therefore returns **2 tokens (`3`, then `5`)** through Rank 0's 1-slot
  ring buffer (exercising genuine slot reuse with distinct values `3 ≠ 5`).
- Rank 1 tokens: `x(1, 0) = 8` routed to `{0, 1}` (weights `1/4`, `3/4`; expert outputs `2`, `6`;
  combined `2 + 6 = 8`); `x(1, 1) = 12` routed to `{1}` (weight `1/2`; expert output `6`;
  combined `6`, local-only with `send_head[1, 0] = -2`). -/

/-- Two-rank MoE routing (`numRanks = 2`, `numTokens = 2`). -/
noncomputable def twoRankRouting : MoERouting 2 2 where
  dest s t :=
    match s.val, t.val with
    | 0, 0 => {0, 1}
    | 0, 1 => {1}
    | 1, 0 => {0, 1}
    | _, _ => {1}
  weight s t d :=
    match s.val, t.val, d.val with
    | 0, 0, 0 => (1 : ℝ) / 4
    | 0, 0, 1 => (3 : ℝ) / 4
    | 0, 1, 1 => (1 : ℝ) / 2
    | 1, 0, 0 => (1 : ℝ) / 4
    | 1, 0, 1 => (3 : ℝ) / 4
    | 1, 1, 1 => (1 : ℝ) / 2
    | _, _, _ => 0

/-- Deterministic DeepEP row assignment (ordered by source rank, then token index,
`DeepEPInventory.md` §3.2):
- Rank 0 receives rows `0 ↦ (0, 0)` and `1 ↦ (1, 0)`.
- Rank 1 receives rows `0 ↦ (0, 0)`, `1 ↦ (0, 1)`, `2 ↦ (1, 0)`, and `3 ↦ (1, 1)`. -/
def twoRankRows : MoERows 2 2 := fun d p =>
  match d.val, p with
  | 0, 0 => some (0, 0)
  | 0, 1 => some (1, 0)
  | 1, 0 => some (0, 0)
  | 1, 1 => some (0, 1)
  | 1, 2 => some (1, 0)
  | 1, 3 => some (1, 1)
  | _, _ => none

/-- Post-K27 rewritten `send_head[s, t, r]` table (`DC:40–69`): non-negative values give the
channel stream index on rank `r`; `-2` encodes `-next - 1` where `next = 1` for unrouted slots. -/
def twoRankSendHead (s t r : Fin 2) : Int :=
  match s.val, t.val, r.val with
  | 0, 0, 0 => 0
  | 0, 0, 1 => 0
  | 0, 1, 0 => -2
  | 0, 1, 1 => 1
  | 1, 0, 0 => 0
  | 1, 0, 1 => 0
  | 1, 1, 0 => -2
  | _, _, _ => 1

/-- Natural-number values of the input tokens on both ranks (all exact in IEEE BF16). -/
def twoRankTokenNat (s t : Fin 2) : Nat :=
  match s.val, t.val with
  | 0, 0 => 4
  | 0, 1 => 10
  | 1, 0 => 8
  | _, _ => 12

/-- Real-valued input tensor for `VeriTile.Dist.MoEDispatch`. -/
def twoRankTokens : RankTensor 2 (Fin 2 × Unit) := fun s i => (twoRankTokenNat s i.1 : ℝ)

/-- Dispatched receive buffer rows on both ranks. -/
def twoRankRecv : RankTensor 2 (Nat × Unit) := fun d i =>
  match d.val, i.1 with
  | 0, 0 => 4
  | 0, 1 => 8
  | 1, 0 => 4
  | 1, 1 => 10
  | 1, 2 => 8
  | 1, 3 => 12
  | _, _ => 0

/-- Natural-number post-expert row outputs on both ranks (all exact in IEEE BF16). -/
def twoRankResultNat (d : Fin 2) (p : Nat) : Nat :=
  match d.val, p with
  | 0, 0 => 1
  | 0, 1 => 2
  | 1, 0 => 3
  | 1, 1 => 5
  | 1, 2 => 6
  | 1, 3 => 6
  | _, _ => 0

/-- Real-valued post-expert row tensor on both ranks. -/
def twoRankResults : RankTensor 2 (Nat × Unit) := fun d i => (twoRankResultNat d i.1 : ℝ)

/-- Returned per-rank contributions (`back s d (t, ())`) delivered by K28. -/
def twoRankBackNat (s d t : Fin 2) : Nat :=
  match s.val, d.val, t.val with
  | 0, 0, 0 => 1
  | 0, 1, 0 => 3
  | 0, 1, 1 => 5
  | 1, 0, 0 => 2
  | 1, 1, 0 => 6
  | 1, 1, 1 => 6
  | _, _, _ => 0

/-- Real-valued store-back tensor for `VeriTile.Dist.MoEStoreBack`. -/
def twoRankBack : Fin 2 → RankTensor 2 (Fin 2 × Unit) := fun s d i => (twoRankBackNat s d i.1 : ℝ)

/-- Increasing-rank combine reduction order (`DC:306–325`: rank 0 then rank 1 when both
participate; rank 1 alone otherwise). -/
def twoRankOrder : Fin 2 → Fin 2 → ReduceOrder (Fin 2) := fun s t =>
  match s.val, t.val with
  | 0, 0 => .add (.input 0) (.input 1)
  | 0, 1 => .input 1
  | 1, 0 => .add (.input 0) (.input 1)
  | _, _ => .input 1

/-- Expected natural-number combined outputs (`out0_0 = 4`, `out0_1 = 5`, `out1_0 = 8`,
`out1_1 = 6`). -/
def twoRankExpectedCombineNat (s t : Fin 2) : Nat :=
  match s.val, t.val with
  | 0, 0 => 4
  | 0, 1 => 5
  | 1, 0 => 8
  | _, _ => 6

theorem twoRank_moeDispatch :
    MoEDispatch twoRankRouting twoRankRows twoRankTokens twoRankRecv := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro s t d hd
    fin_cases s <;> fin_cases t <;> fin_cases d <;>
      simp [twoRankRouting] at hd
    · refine ⟨0, rfl, ?_⟩; intro p hp; match p with | 0 => rfl | 1 | _ + 2 => simp [twoRankRows] at hp
    · refine ⟨0, rfl, ?_⟩; intro p hp; match p with | 0 => rfl | 1 | 2 | 3 | _ + 4 => simp [twoRankRows] at hp
    · refine ⟨1, rfl, ?_⟩; intro p hp; match p with | 1 => rfl | 0 | 2 | 3 | _ + 4 => simp [twoRankRows] at hp
    · refine ⟨1, rfl, ?_⟩; intro p hp; match p with | 1 => rfl | 0 | _ + 2 => simp [twoRankRows] at hp
    · refine ⟨2, rfl, ?_⟩; intro p hp; match p with | 2 => rfl | 0 | 1 | 3 | _ + 4 => simp [twoRankRows] at hp
    · refine ⟨3, rfl, ?_⟩; intro p hp; match p with | 3 => rfl | 0 | 1 | 2 | _ + 4 => simp [twoRankRows] at hp
  · intro d p s t hrow
    fin_cases d <;> (
      match p with
      | 0 | 1 | 2 | 3 | _ + 4 =>
        simp [twoRankRows] at hrow <;>
        rcases hrow with ⟨rfl, rfl⟩ <;>
        simp [twoRankRouting])
  · intro d p s t hrow j
    fin_cases d <;> (
      match p with
      | 0 | 1 | 2 | 3 | _ + 4 =>
        simp [twoRankRows] at hrow <;>
        rcases hrow with ⟨rfl, rfl⟩ <;>
        simp [twoRankRecv, twoRankTokens, twoRankTokenNat])

theorem twoRank_expert :
    ∀ d p s t, twoRankRows d p = some (s, t) → ∀ j,
      twoRankResults d (p, j) = twoRankRouting.weight s t d * twoRankRecv d (p, j) := by
  intro d p s t hrow j
  fin_cases d <;> (
    match p with
    | 0 | 1 | 2 | 3 | _ + 4 =>
      simp [twoRankRows] at hrow <;>
      rcases hrow with ⟨rfl, rfl⟩ <;>
      simp [twoRankResults, twoRankResultNat, twoRankRouting, twoRankRecv] <;>
      norm_num)

theorem twoRank_storeBack :
    MoEStoreBack twoRankRows twoRankResults twoRankBack := by
  intro d p s t hrow j
  fin_cases d <;> (
    match p with
    | 0 | 1 | 2 | 3 | _ + 4 =>
      simp [twoRankRows] at hrow <;>
      rcases hrow with ⟨rfl, rfl⟩ <;>
      simp [twoRankBack, twoRankBackNat, twoRankResults, twoRankResultNat])

theorem twoRank_order_valid :
    ∀ s t, ∀ d ∈ (twoRankOrder s t).leaves, d ∈ twoRankRouting.dest s t := by
  intro s t d hd
  fin_cases s <;> fin_cases t <;>
    simp [twoRankOrder, ReduceOrder.leaves] at hd <;>
    (try rcases hd with rfl | rfl) <;>
    simp [twoRankRouting]

/-- End-to-end two-rank round-trip theorem instantiating **signed**
`VeriTile.Dist.moeCombine_of_moeDispatch`: dispatching `twoRankTokens`, applying `twoRank_expert`,
and combining via `twoRankOrder` / `twoRankBack` produces the exact expected combined tensor
`(4, 5)` on Rank 0 and `(8, 6)` on Rank 1. -/
theorem twoRankCombine_roundtrip_moeCombine_of_moeDispatch :
    (moeCombine twoRankOrder twoRankBack =
      fun s i => (twoRankOrder s i.1).eval fun d =>
        twoRankRouting.weight s i.1 d * twoRankTokens s i) ∧
    ∀ s t, moeCombine twoRankOrder twoRankBack s (t, ()) = (twoRankExpectedCombineNat s t : ℝ) := by
  have hmain := moeCombine_of_moeDispatch twoRankRouting twoRankRows twoRankOrder
    twoRankTokens twoRankRecv twoRankResults twoRankBack
    twoRank_moeDispatch twoRank_expert twoRank_storeBack twoRank_order_valid
  refine ⟨hmain, ?_⟩
  intro s t
  rw [hmain]
  fin_cases s <;> fin_cases t <;>
    simp [twoRankOrder, ReduceOrder.eval, twoRankRouting, twoRankTokens, twoRankTokenNat,
      twoRankExpectedCombineNat] <;>
    norm_num

/-- Exact IEEE BF16 encoding + FP32 accumulation + BF16 narrowing witness (`DC:306–325`,
`combine-cta.cu:216–237`), checked by the Lean kernel via `decide +kernel`. Every input token,
gate weight, post-expert value, FP32 partial sum, and BF16 combined output is exactly
representable with zero rounding error. -/
theorem twoRankCombine_bf16_exact :
    let bf16 := fun q : Rat => FP.round .bf16 .ieeeValue q Bool.false
    let f32 := fun q : Rat => FP.round .fp32 .ieeeValue q Bool.false
    let f32Add := fun x y => FP.add .ieeeValue x y
    -- Input tokens exact in BF16:
    (bf16 4).toRat? = some 4 ∧
    (bf16 10).toRat? = some 10 ∧
    (bf16 8).toRat? = some 8 ∧
    (bf16 12).toRat? = some 12 ∧
    -- Gate weights exact in BF16 (and FP32):
    (bf16 (1 / 4)).toRat? = some (1 / 4) ∧
    (bf16 (3 / 4)).toRat? = some (3 / 4) ∧
    (bf16 (1 / 2)).toRat? = some (1 / 2) ∧
    -- Expert outputs exact in BF16:
    (bf16 1).toRat? = some 1 ∧
    (bf16 3).toRat? = some 3 ∧
    (bf16 5).toRat? = some 5 ∧
    (bf16 2).toRat? = some 2 ∧
    (bf16 6).toRat? = some 6 ∧
    -- FP32 accumulation of Rank 0 token 0 (1 + 3 = 4) and Rank 1 token 0 (2 + 6 = 8),
    -- narrowed back to BF16:
    (f32Add (f32 1) (f32 3)).toRat? = some 4 ∧
    (bf16 4).toRat? = some 4 ∧
    (f32Add (f32 2) (f32 6)).toRat? = some 8 ∧
    (bf16 8).toRat? = some 8 := by
  decide +kernel

end VeriTile.Bench.TileScaleDeepEPV1Combine.Kernels
