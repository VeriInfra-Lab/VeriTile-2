import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout
import bench.dist.moe.all_to_all_single_2d.Proofs.HostBarrier
import bench.dist.moe.all_to_all_single_2d.Proofs.SourceBridge
import bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall
import bench.dist.moe.all_to_all_single_2d.Proofs.TwoCallReuse
import bench.dist.moe.all_to_all_single_2d.Proofs.Negatives

/-! Public contract surface for MoE D1 (`all_to_all_single_2d`, `#182`).

Packages the complete S4 + S7 verification suite for the repaired host wrapper
`all_to_all_single_2d_fixed.py` (`D1:174-205`, device kernels byte-identical to the pin)
together with source correspondence, the §5.9 `Call.TeamAdmitted` host-history conditions
(`Call.RunAdmitted` not proved), a model-level composition of two consecutive calls, and two
negative defect counterexamples:

1. **Single-call correctness (`single_call_correct`)**: for arbitrary `p : Params`
   (`0 < p.H`, `p.FitsCapacity`), arbitrary `reach : ShmemReach` (including `.ownRank`),
   arbitrary `w : CellWrites`, and arbitrary `init : DistState`, proves `SoundLaunch`,
   `DRF` (zero `CountingEdge`s; M6 `BarrierCompletionEdge` + PO), fault freedom,
   `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against signed S7
   `AllToAllV p.compactLayout` (on `"output"`) and `AllToAllV p.slottedLayout` (on `"recv_buf"`),
   plus exact physical cell equalities and frame on untouched cells.
2. **Consecutive two-call reuse (`two_call_reuse_correct`)**: for arbitrary `tp : TwoParams`
   (`0 < tp.H`, `tp.p1.FitsCapacity`, `tp.p2.FitsCapacity`) sharing one
   `AllToAllSingle2DContext` (`send_buf` and `recv_buf`) across two consecutive calls with
   independent split matrices `count1` and `count2` (`reach = .global`), proves `SoundLaunch`,
   `DRF` (zero `CountingEdge`s), fault freedom, `CanCompleteFromEveryPrefix`, `Completes`,
   and `ImplementsAll` establishing signed S7 `AllToAllV` for both Call 1 (`"output1"`) and
   Call 2 (`"output2"`), reused `"recv_buf"` and `"send_buf"`, and frame. This is a
   composition at the model level: the inter-call order is assumed through `rankAgent` program
   order and the `.global` rendezvous edge of the trailing barrier, and is not proved for the
   source (see the scope list below).
3. **Source correspondence (`sender_put_from_source`, `copy_inter_3x2_verified`,
   `repaired_copy_skips_k11`)**: lowers the compiled `putmem_nbi_block` site of
   `Kernels.all_to_all_single_2d_kernel` via `Shmem.Call.lower` to `p.putTransfer s d`, with
   operand values supplied per route by `routeShmemContext` (this fixes the call kind and the
   lowering function; the operands are not derived from the kernel arithmetic at `D1:58–66`),
   states that compiled `Kernels.cp_from_recv_buf_inter` (`IS_INTRA_NODE = False`) projects
   and targets `"output"` at 3×2 (the `[1, 3, 2]` execution comparison is a `#guard` check, not
   part of the theorem), and verifies that verbatim `Kernels.cp_from_recv_buf` skips K11
   when `IS_INTRA_NODE = False`.
4. **§5.9 `Call.TeamAdmitted` (host-history conditions; `Call.RunAdmitted` not proved)
   (`host_barrier_admitted`)**: proves zero stream joins for both the mid-call (`D1:184`) and
   trailing (`D1:204`) `nvshmem_barrier_all_on_stream()` calls on proxy `.cta ⟨r, [1]⟩`,
   `TeamAdmitted` for both (the trust report prints B3(b) `same_rank_stream_join_order`, vacuous
   with zero joins), exact lowering plan (`Trust assumptions: none`), `.ownRank` pairing bound,
   fresh host rendezvous counter, and unjoined-stream drop control. These facts are not used by
   the correctness theorems: `SingleCall.launch` and `TwoCallReuse.launch` lower each barrier
   directly on `rankAgent r = .cta ⟨r, [0]⟩` via M6 `PendingArrival` + `BarrierCompletionEdge`
   rather than via the proxy CTA (see the scope list below).
5. **Negative counterexamples (`missing_mid_barrier_defects`,
   `missing_trailing_barrier_defects`)**: for arbitrary `reach : ShmemReach` (including
   `.global`) and arbitrary `w : CellWrites`, constructs complete S4 runs exhibiting both
   a concrete `DataRace` (`¬ DRF`) and violation of signed S7 `AllToAllV` when (a) the
   mid-call barrier is omitted (stale `0 ≠ 20`), or (b) the trailing barrier between two
   consecutive calls is omitted (pinned `all_to_all_single_2d.py` Finding 2; Call 2 overwrites
   rank 1's `recv_buf[0]` to `40 ≠ 20` before rank 1 runs Call 1's `cp_from_recv_buf`).

### Honest scope, assumptions, and abstraction boundaries
- **No floating-point claim**: payload values are observed via dtype-erased S3 real-valued
  BF16 cell projections (`tensor`); D1 performs pure BF16 copy/unpack with no FP arithmetic.
- **Abstracted per-rank launch (`no, abstract model`)**: models `num_sm = 1` (one stream-ordered
  agent `rankAgent r` per rank vs multi-CTA `num_sm > 1`); `copyAllSeg` and `stageSendSeg`
  abstract the tiled `cp_from_recv_buf` and `send_buf.copy_` loops (while `SourceBridge` ties
  `putTransfer` to compiled `all_to_all_single_2d_kernel` and reflects `cp_from_recv_buf_inter`
  at 3×2).
- **M6 stand-in for the host barrier**: the correctness theorems represent the host `nvshmem_barrier_all_on_stream()` by the M6 device-barrier lowering on `rankAgent r` (`num_sm = 1`); the signed text (owner decision of 2026-12-06, item (d), under E-NV13 in `PrimitiveSources.md`) assigns D1's fixed host to §5.9; the §5.9 facts in `HostBarrier.lean` are separate and are not used by the correctness theorems (follow-up #1331).
- **Source-level assumptions**: `#print_trust_assumptions` prints `none` on the S4/S7 model
  theorems because the hand-built launch takes its primitives as given. Representing the source
  rests on `host_barrier_on_stream` (no claim on direct load/store runs; see below),
  NVSHMEM `putmem_nbi_block` (M1), and same-rank CUDA current-stream order **B3(b)** (encoded
  as sequential program order of `rankAgent r` in `SingleCall`/`TwoCallReuse`; not a registered
  B3(b) use in `PrimitiveSources.md`, and not listed in the trust report).
- **Reach boundary**: single-call DRF holds for every `reach` (including `.ownRank`);
  two-call reuse fixes `reach = .global` for the cross-rank WAR edge on reused `recv_buf`
  (while `send_buf` reuse is ordered by the mid barrier's completion of the caller's own puts,
  round 1, even at `.ownRank`).
- **Two-call reuse is model-level**: the order of rank `d`'s call-1 `recv_buf` reads before a
  peer's call-2 put is assumed, through `rankAgent` program order and the `.global` rendezvous
  edge of the trailing barrier. The signed §5.9 row declines this order ("Ordering of earlier
  stream work's reads before a peer's later write (reuse of a buffer after the barrier) ...
  needs its own named assumption"), and admits only `.ownRank`; a D1 read-before-peer-write
  assumption of the A18 kind would be needed and does not exist. No source-level buffer reuse
  is claimed.
- **NVLink direct load/store runs (list `bh`, decided)**: the owner decided on 2026-12-04
  (list `bh`, option (ii); signed §5.9 record in `documents/dist/PrimitiveSources.md`) that
  `host_barrier_on_stream` makes no claim for `NVSHMEMI_JOB_GPU_LDST` or
  `NVSHMEMI_JOB_GPU_LDST_ATOMICS` runs. The repaired wrapper forces `is_intra_node = False` on
  single-node NVLink runs as well, so on those runs this representation gives no source-level
  claim.
- **K11 single-round scope**: the repaired host wrapper unconditionally sets
  `is_intra_node = False`, skipping K11 (`barrier_all_intra_node_atomic_cas_block`) and
  synchronizing via `nvshmem_barrier_all_on_stream()`; K11's verified scope in this repository
  is strictly single-round from zeroed flags (never multi-round reuse). -/

namespace VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D.Layout

abbrev SingleCallParams := Layout.Params
abbrev TwoCallParams := TwoCallReuse.TwoParams
noncomputable abbrev SingleCallLaunch := SingleCall.launch
abbrev SingleCallPost := SingleCall.Post
noncomputable abbrev TwoCallLaunch := TwoCallReuse.launch
abbrev TwoCallPost := TwoCallReuse.Post
noncomputable abbrev NoMidLaunch := Negatives.NoMid.launch
noncomputable abbrev NoTrailLaunch := Negatives.NoTrail.launch

/-! ## 1. Single-call repaired D1 correctness (arbitrary `reach`, including `.ownRank`) -/

/-- Complete S4 + S7 correctness bundle for single-call repaired D1 across every reachable
prefix and every completed schedule, for arbitrary `p : Params` (`0 < p.H`, `p.FitsCapacity`),
arbitrary `reach : ShmemReach` (including `.ownRank`), arbitrary `w : CellWrites`, and
arbitrary `init : DistState` (zero `CountingEdge`s; `#print_trust_assumptions`: `none` on this
abstract-model theorem; see module docstring for source-level premises). -/
theorem single_call_correct (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    let l := SingleCall.launch p reach w
    SoundLaunch l ∧
    DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init ∧
    ImplementsAll l init (SingleCall.Post p init) :=
  ⟨SingleCall.sound p cap width reach w,
   SingleCall.drf p cap width reach w init,
   fun _ _ run => SingleCall.no_fault p cap width reach w init run,
   SingleCall.can_complete_from_every_prefix p cap width reach w init,
   SingleCall.completes p cap width reach w init,
   SingleCall.implements_all p cap width reach w init⟩

/-! ## 2. Consecutive two-call reuse of one `AllToAllSingle2DContext` (`reach = .global`) -/

/-- Complete S4 + S7 correctness bundle for consecutive two-call reuse of one
`AllToAllSingle2DContext` (`send_buf` and `recv_buf`) with independent split matrices
`count1` and `count2`: a composition at the model level, delivering signed S7 `AllToAllV` for
both Call 1 and Call 2 over every completed schedule (`reach = .global`; zero `CountingEdge`s;
`#print_trust_assumptions`: `none` on this abstract-model theorem). The inter-call order is
assumed, through `rankAgent` program order and the `.global` rendezvous edge of the trailing
barrier (M6 stand-in for `nvshmem_barrier_all_on_stream()`), and is not proved for the source:
the signed §5.9 non-claims leave a call's reads before a peer's later write to a named
assumption, and no D1 read-before-peer-write assumption (A18 kind) exists. `send_buf` reuse is
ordered by the mid barrier (round 1), not by the trailing barrier. See the module docstring for
source-level premises. -/
theorem two_call_reuse_correct (tp : TwoCallParams)
    (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity) (width : 0 < tp.H)
    (w : CellWrites) (init : DistState) :
    let l := TwoCallReuse.launch tp w
    l.reach = .global ∧
    SoundLaunch l ∧
    DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init ∧
    ImplementsAll l init (TwoCallReuse.Post tp init) :=
  ⟨rfl,
   TwoCallReuse.sound tp cap1 cap2 width w,
   TwoCallReuse.drf tp cap1 cap2 width w init,
   fun _ _ run => TwoCallReuse.no_fault tp cap1 cap2 width w init run,
   TwoCallReuse.can_complete_from_every_prefix tp cap1 cap2 width w init,
   TwoCallReuse.completes tp cap1 cap2 width w init,
   TwoCallReuse.implements_all tp cap1 cap2 width w init⟩

/-! ## 3. Source correspondence to compiled `Kernels.lean` -/

/-- Direct lowering of the compiled `putmem_nbi_block` site in
`Kernels.all_to_all_single_2d_kernel` to `p.putTransfer s d` for every `p : Params` and
route `(s, d)`, with operand values (PE `d`, byte count `count·H·2`, source and destination
cell ranges) supplied per route by `routeShmemContext`; the operands are not derived from the
kernel arithmetic at `D1:58–66`. -/
theorem sender_put_from_source (p : Params) (s d : Fin p.W) :
    (SourceBridge.senderPutCall s.val p.W p.M p.H 2).bind
      (Frontend.TritonDist.Shmem.Call.lower (SourceBridge.routeShmemContext p s d)) =
    some (.transfer ⟨rankAgent s, p.putTransfer s d, Bool.false⟩) :=
  SourceBridge.sender_put_lowers_to_putTransfer p s d

/-- Compiled `Kernels.cp_from_recv_buf_inter` (`IS_INTRA_NODE = False`) projects cleanly
to `Algorithm` and targets `"output"` at the 3×2 host-unpack geometry (the `[1, 3, 2]`
execution comparison in `SourceBridge.lean` is a `#guard` check, not part of this theorem). -/
theorem copy_inter_3x2_verified :
    (SourceBridge.copyInter3x2.toAlgorithm?).isOk = Bool.true ∧
    SourceBridge.copyInter3x2.outputs = ["output"] :=
  ⟨SourceBridge.copyInter3x2_projects, SourceBridge.copyInter3x2_outputs⟩

/-- Setting `IS_INTRA_NODE = False` in `all_to_all_single_2d_fixed.py` causes verbatim
`Kernels.cp_from_recv_buf` to skip the K11 `barrier_all_intra_node_atomic_cas_block` call. -/
theorem repaired_copy_skips_k11 :
    let intra := cp_from_recv_buf "intra_node_sync_buf" "output" "recv_buf" "output_splits"
      0 0 3 3 4 2 2 2 Bool.true
    let inter := cp_from_recv_buf "intra_node_sync_buf" "output" "recv_buf" "output_splits"
      0 0 3 3 4 2 2 2 Bool.false
    (match intra.nodes, inter.nodes with
     | [.site _, .branch _ _ [.code [_, .assign .bool [] _ (.constBool bT)], _, _]],
       [.site _, .branch _ _ [.code [_, .assign .bool [] _ (.constBool bF)], _, _]] =>
       bT && !bF
     | _, _ => Bool.false) = Bool.true :=
  SourceBridge.copy_verbatim_skips_k11_when_false

/-! ## 4. §5.9 `Call.TeamAdmitted` (host-history conditions; `Call.RunAdmitted` not proved) -/

/-- §5.9 `Call.TeamAdmitted` (host-history conditions; `Call.RunAdmitted` not proved) for the
single-stream repaired host wrapper (`all_to_all_single_2d_fixed.py`, `D1:177-204`): zero
stream joins, `TeamAdmitted` for both mid-call and trailing barriers (the trust report prints
B3(b) `same_rank_stream_join_order`, vacuous with zero joins), exact lowering plan, and
unjoined-stream negative control. Not used by `single_call_correct` or
`two_call_reuse_correct`, which use the M6 stand-in. -/
theorem host_barrier_admitted (W r : Nat) (hr : r < W) :
    (HostBarrier.midCall r 0).joins = [] ∧
    (HostBarrier.trailCall r 0).joins = [] ∧
    (HostBarrier.midCall r 0).TeamAdmitted (HostBarrier.midTeam W 0) (HostBarrier.d1Issued W) ∧
    (HostBarrier.trailCall r 0).TeamAdmitted (HostBarrier.trailTeam W 0) (HostBarrier.d1Issued W) ∧
    (HostBarrier.midCall r 0).plan (HostBarrier.midTeam W 0) (HostBarrier.d1Issued W) HostBarrier.midRound =
      (List.range W).map (fun k =>
        Event.wait (.delivered (.cta ⟨k, [0]⟩)) .ge W (.shmem .acquire)) ++
      [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge W (.shmem .acquire)] ∧
    (HostBarrier.action r "D1:180" ∉ (HostBarrier.midCall r 1).covered ∧
      (HostBarrier.midTeam W 1).flatMap (fun k => k.waits (HostBarrier.d1Issued W)) = []) :=
  ⟨(HostBarrier.midCall_covered_and_no_joins r).2,
   (HostBarrier.trailCall_covered_and_no_joins r).2,
   HostBarrier.midTeam_admitted W r hr,
   HostBarrier.trailTeam_admitted W r hr,
   HostBarrier.midCall_plan W r (Nat.lt_of_le_of_lt (Nat.zero_le r) hr),
   HostBarrier.unjoined_send_dropped W r⟩

/-! ## 5. Negative defect counterexamples (arbitrary `reach` and `w : CellWrites`) -/

/-- Negative 1: omitting `nvshmem_barrier_all_on_stream()` between
`all_to_all_single_2d_kernel` and `cp_from_recv_buf` produces a concrete complete S4 run
with BOTH a `DataRace` (`¬ DRF`) AND a stale read (`0 ≠ 20`) violating signed S7 `AllToAllV`,
even under `.global` reach. -/
theorem missing_mid_barrier_defects (reach : ShmemReach) (w : CellWrites) :
    (∃ cs f,
      Run (Negatives.NoMid.launch reach w) ((Negatives.NoMid.launch reach w).initial Negatives.negInit) cs f ∧
      Complete f ∧
      DataRace (Negatives.NoMid.launch reach w) f.history ∧
      tensor (W := 2) (H := 1) f.mem "output" Negatives.r1 (0, ⟨0, by decide⟩) = 0 ∧
      ¬ AllToAllV Negatives.negParams.compactLayout
          (tensor (W := 2) (H := 1) Negatives.negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output")) ∧
    ¬ DRF (Negatives.NoMid.launch reach w) Negatives.negInit :=
  ⟨Negatives.NoMid.missing_mid_barrier_witness reach w,
   Negatives.NoMid.missing_mid_barrier_not_drf reach w⟩

/-- Negative 2 (pinned `all_to_all_single_2d.py` Finding 2): retaining both mid-call
barriers while omitting the trailing barrier between two consecutive calls on one
`AllToAllSingle2DContext` produces a concrete complete S4 run with BOTH a `DataRace`
(`¬ DRF`) on rank 1's `recv_buf[0]` AND corrupted Call-1 output (`40 ≠ 20`) violating signed
S7 `AllToAllV`, even under `.global` reach. -/
theorem missing_trailing_barrier_defects (reach : ShmemReach) (w : CellWrites) :
    (∃ cs f,
      Run (Negatives.NoTrail.launch reach w) ((Negatives.NoTrail.launch reach w).initial Negatives.negInit) cs f ∧
      Complete f ∧
      DataRace (Negatives.NoTrail.launch reach w) f.history ∧
      tensor (W := 2) (H := 1) f.mem "output1" Negatives.r1 (0, ⟨0, by decide⟩) = 40 ∧
      ¬ AllToAllV Negatives.negParams.compactLayout
          (tensor (W := 2) (H := 1) Negatives.negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output1")) ∧
    ¬ DRF (Negatives.NoTrail.launch reach w) Negatives.negInit :=
  ⟨Negatives.NoTrail.missing_trailing_barrier_witness reach w,
   Negatives.NoTrail.missing_trailing_barrier_not_drf reach w⟩

#axiomsClean single_call_correct
#axiomsClean two_call_reuse_correct
#axiomsClean sender_put_from_source
#axiomsClean copy_inter_3x2_verified
#axiomsClean repaired_copy_skips_k11
#axiomsClean host_barrier_admitted
#axiomsClean missing_mid_barrier_defects
#axiomsClean missing_trailing_barrier_defects
#print_trust_assumptions single_call_correct
#print_trust_assumptions two_call_reuse_correct
#print_trust_assumptions sender_put_from_source
#print_trust_assumptions copy_inter_3x2_verified
#print_trust_assumptions repaired_copy_skips_k11
#print_trust_assumptions host_barrier_admitted
#print_trust_assumptions missing_mid_barrier_defects
#print_trust_assumptions missing_trailing_barrier_defects

end VeriTile.Bench.MoeAllToAllSingle2D
