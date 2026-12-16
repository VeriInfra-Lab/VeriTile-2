import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout
import bench.dist.moe.all_to_all_single_2d.Proofs.HostBarrier
import bench.dist.moe.all_to_all_single_2d.Proofs.SourceBridge
import bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall
import bench.dist.moe.all_to_all_single_2d.Proofs.TwoCallReuse
import bench.dist.moe.all_to_all_single_2d.Proofs.Negatives

/-! Public contract surface for MoE D1 (`all_to_all_single_2d`, `#182`, `#1331`).

Packages the complete S4 + S7 verification suite for the repaired host wrapper
`all_to_all_single_2d_fixed.py` (`D1:174-205`, device kernels byte-identical to the pin)
together with source correspondence, signed §5.9 `HostBarrier` lowering with proved
`Call.RunAdmitted` at `.ownRank` for the single call, a model-level composition of two
consecutive calls, and two negative defect counterexamples:

1. **Single-call correctness (`single_call_correct`)**: for arbitrary `p : Params`
   (`0 < p.H`, `p.FitsCapacity`), arbitrary `w : CellWrites`, and arbitrary `init : DistState`
   with `SingleCall.FreshMidMarkers p.W init` (the private B3(b) bookkeeping word
   `HostBarrier.midMarker r` starts at `0`), lowered at `reach = .ownRank` through signed §5.9
   `HostBarrier` with **distinct proxies** for `D1:184` (`midProxy r = .cta ⟨r, [1]⟩`,
   `midRound` key 0 → `.rendezvous 1`) and `D1:204` (`trailProxy r = .cta ⟨r, [2]⟩`,
   `trailRound` key 1 → `.rendezvous 3`), `num_sm = W` sender CTAs (`sendAgent r d = .cta ⟨r, [3 + d]⟩`,
   1 NBI put per sender CTA: `grid = (num_sm, )` at fixed `D1:179` with the caller argument
   `num_sm = W`, so the loop at fixed `D1:62` gives each CTA one target), and B3(b)
   `CurrentStreamOrder.sourceCompletion` (`same_rank_current_stream_order`) on `midProxy r → copyAgent r`
   (`D1:184 → D1:188`), proves `l.reach = .ownRank`, `SoundLaunch` (M2 `RosterDiscipline` on both
   `.rendezvous 1` and `.rendezvous 3`), `DRF` (zero new `CountingEdge`s: the private-word
   counting edge of the B3(b) handoff is built inside the guarded
   `CurrentStreamOrder.sourceCompletion`), fault freedom,
   signed §5.9 `Call.RunAdmitted` for BOTH `midCall` (`D1:184`) and `trailCall` (`D1:204`) on
   every reachable run, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against
   signed S7 `AllToAllV p.compactLayout` (on `"output"`) and `AllToAllV p.slottedLayout` (on
   `"recv_buf"`), plus exact physical cell equalities and frame on untouched cells.
   `#print_trust_assumptions` explicitly reports both B3(b) uses:
   `same_rank_current_stream_order (semantic source)` (non-vacuous, on `midProxy r → copyAgent r`)
   and `same_rank_stream_join_order (semantic source)` (from `Call.TeamAdmitted`, vacuous with
   zero joins).
2. **Consecutive two-call reuse (`two_call_reuse_correct`)**: for arbitrary `tp : TwoParams`
   (`0 < tp.H`, `tp.p1.FitsCapacity`, `tp.p2.FitsCapacity`) sharing one
   `AllToAllSingle2DContext` (`send_buf` and `recv_buf`) across two consecutive calls with
   independent split matrices `count1` and `count2` (`reach = .global`), proves `SoundLaunch`,
   `DRF` (zero `CountingEdge`s), fault freedom, `CanCompleteFromEveryPrefix`, `Completes`,
   and `ImplementsAll` establishing signed S7 `AllToAllV` for both Call 1 (`"output1"`) and
   Call 2 (`"output2"`), reused `"recv_buf"` and `"send_buf"`, and frame. This remains a
   composition at the model level using the M6 device-barrier stand-in on `rankAgent r`: the
   inter-call order is assumed through `rankAgent` program order and the `.global` rendezvous
   edge of the trailing barrier, and is not proved for the source (see the scope list below).
3. **Source correspondence (`sender_put_from_source`, `copy_inter_3x2_verified`,
   `repaired_copy_skips_k11`)**: lowers the compiled `putmem_nbi_block` site of
   `Kernels.all_to_all_single_2d_kernel` via `Shmem.Call.lower` to `p.putTransfer s d`, with
   operand values supplied per route by `routeShmemContext` (this fixes the call kind and the
   lowering function; the operands are not derived from the kernel arithmetic at `D1:58–66`),
   states that compiled `Kernels.cp_from_recv_buf_inter` (`IS_INTRA_NODE = False`) projects
   and targets `"output"` at 3×2 (the `[1, 3, 2]` execution comparison is a `#guard` check, not
   part of the theorem), and verifies that verbatim `Kernels.cp_from_recv_buf` skips K11
   when `IS_INTRA_NODE = False`.
4. **§5.9 `HostBarrier` host-history admission & plans (`host_barrier_admitted`)**: proves zero
   stream joins and `TeamAdmitted` for both the mid-call (`D1:184`, `midProxy = .cta ⟨r, [1]⟩`,
   `.rendezvous 1`) and trailing (`D1:204`, `trailProxy = .cta ⟨r, [2]⟩`, `.rendezvous 3`)
   `nvshmem_barrier_all_on_stream()` calls (reporting B3(b) `same_rank_stream_join_order`,
   vacuous with zero joins), exact lowering plans (`allDeliveryWaits W` + M2 rendezvous),
   counter disjointness (`host_counter_disjoint`, `trail_counter_disjoint`,
   `mid_ne_trail_counter`), and the unjoined-stream drop control (`unjoined_send_dropped`).
   `SingleCall.launch` executes both plans directly on their distinct proxies and proves
   `Call.RunAdmitted` for both on every reachable run inside `single_call_correct`.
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
- **Abstracted launches (`no, abstract model`)**:
  - `SingleCall.launch` models `all_to_all_single_2d_kernel` (`D1:180`) at the caller argument
    `num_sm = W` (`grid = (num_sm, )`, fixed `D1:179`; the loop
    `for tgt_rank in range(pid, WORLD_SIZE, npid)` at fixed `D1:62` then gives each CTA one target):
    each rank launches `W` sender CTAs (`sendAgent r d = .cta ⟨r, [3 + d]⟩`, `1` NBI put per CTA),
    one unpack agent (`copyAgent r = .cta ⟨r, [0]⟩`), and two distinct §5.9 barrier proxies
    (`midProxy r = .cta ⟨r, [1]⟩` for `D1:184` and `trailProxy r = .cta ⟨r, [2]⟩` for `D1:204`),
    with `copyAllSeg` abstracting the tiled `cp_from_recv_buf` loop. General `num_sm ≠ W`
    (for `num_sm < W`, several NBI puts per sender CTA on one `.delivered` counter) is not modeled.
  - In `SingleCall`, `trailProxy r` is not stream-ordered after `copyAgent r` (no
    `D1:188 → D1:204` handoff): the trailing barrier only demonstrates `Call.RunAdmitted` and
    orders no access. `Post`'s frame excludes the model-private `midMarker` words.
    `send_buf.copy_` (fixed `D1:177`) is not modeled: `send_buf` is read from `init`.
  - `TwoCallReuse.launch` remains a model-level composition at `num_sm = 1` using the M6
    device-barrier stand-in (`PendingArrival` + `BarrierCompletionEdge`) on `rankAgent r`
    with `copyAllSeg` and `stageSendSeg` abstracting the tiled loops.
- **B3(b) trust reporting & source-level assumptions**:
  - On `single_call_correct`, `#print_trust_assumptions` explicitly reports
    `same_rank_current_stream_order (semantic source)` (from `CurrentStreamOrder.sourceCompletion`
    on `midProxy r → copyAgent r`, `D1:184 → D1:188`) and
    `same_rank_stream_join_order (semantic source)` (from `Call.TeamAdmitted`, vacuous with
    zero joins). Representing the source additionally rests on signed §5.9 `host_barrier_on_stream`
    (no claim on direct load/store runs; see below) and NVSHMEM `putmem_nbi_block` (M1).
    The `D1:184 → D1:188` use is registered as the D1 use row
    `all_to_all_single_2d_fixed.py:184 → 188–203` of `same_rank_current_stream_order` in
    `PrimitiveSources.md` §7, checked by `d1BarrierToCopy_checked`; `midStreamUse_checked`
    ties `HostBarrier.midStreamUse` to that client.
  - On `two_call_reuse_correct`, `#print_trust_assumptions` prints `none` because that
    model-level launch still uses the M6 stand-in and encodes current-stream order as `rankAgent r`
    program order.
- **Reach boundary**: `SingleCall.launch` fixes `reach = .ownRank` (required by signed §5.9
  `Call.RunAdmitted`); `TwoCallReuse.launch` fixes `reach = .global` for the cross-rank WAR
  edge on reused `recv_buf` (while `send_buf` reuse is ordered by the mid barrier's completion
  of the caller's own puts, round 1, even at `.ownRank`).
- **Two-call reuse is model-level**: the order of rank `d`'s call-1 `recv_buf` reads before a
  peer's call-2 put is assumed, through `rankAgent` program order and the `.global` rendezvous
  edge of the trailing barrier (M6 stand-in). The signed §5.9 row declines this order ("Ordering
  of earlier stream work's reads before a peer's later write (reuse of a buffer after the
  barrier) ... needs its own named assumption"), and admits only `.ownRank`; a D1
  read-before-peer-write assumption of the A18 kind would be needed and does not exist. No
  source-level buffer reuse is claimed.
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
abbrev SingleCallFreshMidMarkers := SingleCall.FreshMidMarkers
abbrev SingleCallPost := SingleCall.Post
noncomputable abbrev TwoCallLaunch := TwoCallReuse.launch
abbrev TwoCallPost := TwoCallReuse.Post
noncomputable abbrev NoMidLaunch := Negatives.NoMid.launch
noncomputable abbrev NoTrailLaunch := Negatives.NoTrail.launch

/-! ## 1. Single-call repaired D1 correctness (signed §5.9 `HostBarrier`, `reach = .ownRank`) -/

/-- Complete S4 + S7 correctness bundle for single-call repaired D1 (`num_sm = W`, signed §5.9
`HostBarrier` with distinct proxies for `D1:184` and `D1:204`, proved `Call.RunAdmitted` for
both barriers at `reach = .ownRank`, zero new `CountingEdge`s, B3(b) `CurrentStreamOrder` on
`midProxy r → copyAgent r`). `#print_trust_assumptions` reports
`same_rank_current_stream_order (semantic source)` and
`same_rank_stream_join_order (semantic source)`. -/
theorem single_call_correct (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : SingleCallFreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := SingleCall.launch p w
    l.reach = .ownRank ∧
    SoundLaunch l ∧
    DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    (∀ sched f, Run l (l.initial init) sched f → ∀ r : Fin p.W,
      (HostBarrier.midCall r.val 0).RunAdmitted (HostBarrier.midTeam p.W 0)
        (HostBarrier.d1Issued p.W) HostBarrier.midRound l f.history ∧
      (HostBarrier.trailCall r.val 0).RunAdmitted (HostBarrier.trailTeam p.W 0)
        (HostBarrier.d1Issued p.W) HostBarrier.trailRound l f.history) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init ∧
    ImplementsAll l init (SingleCall.Post p init) :=
  ⟨rfl,
   SingleCall.sound p cap width w,
   SingleCall.drf p cap width w init hFresh hOrder,
   fun _ _ run => SingleCall.no_fault p cap width w init hFresh run,
   fun _ _ run r => ⟨SingleCall.mid_run_admitted p cap width w init run r,
     SingleCall.trail_run_admitted p cap width w init run r⟩,
   SingleCall.can_complete_from_every_prefix p cap width w init hFresh,
   SingleCall.completes p cap width w init hFresh hOrder,
   SingleCall.implements_all p cap width w init hFresh hOrder⟩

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

/-! ## 4. §5.9 `HostBarrier` host-history admission & lowering plans -/

/-- §5.9 `Call.TeamAdmitted`, exact lowering plans, counter disjointness, and unjoined-stream
negative control for the single-stream repaired host wrapper (`all_to_all_single_2d_fixed.py`,
`D1:177-204`, distinct proxies `.cta ⟨r, [1]⟩` and `.cta ⟨r, [2]⟩` on `.rendezvous 1` and
`.rendezvous 3`). `SingleCall.launch` executes both plans directly and proves `Call.RunAdmitted`
for both inside `single_call_correct`; `two_call_reuse_correct` still uses the M6 stand-in. -/
theorem host_barrier_admitted (W r : Nat) (hr : r < W) :
    (HostBarrier.midCall r 0).joins = [] ∧
    (HostBarrier.trailCall r 0).joins = [] ∧
    (HostBarrier.midCall r 0).TeamAdmitted (HostBarrier.midTeam W 0) (HostBarrier.d1Issued W) ∧
    (HostBarrier.trailCall r 0).TeamAdmitted (HostBarrier.trailTeam W 0) (HostBarrier.d1Issued W) ∧
    (HostBarrier.midCall r 0).plan (HostBarrier.midTeam W 0) (HostBarrier.d1Issued W) HostBarrier.midRound =
      HostBarrier.allDeliveryWaits W ++
      [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge W (.shmem .acquire)] ∧
    (HostBarrier.trailCall r 0).plan (HostBarrier.trailTeam W 0) (HostBarrier.d1Issued W) HostBarrier.trailRound =
      HostBarrier.allDeliveryWaits W ++
      [.bump ⟨.rendezvous 3, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 3) .ge W (.shmem .acquire)] ∧
    VeriTile.Dist.HostBarrier.counter HostBarrier.midRound ≠
      VeriTile.Dist.HostBarrier.counter HostBarrier.trailRound ∧
    (HostBarrier.action r "D1:180" ∉ (HostBarrier.midCall r 1).covered ∧
      (HostBarrier.midTeam W 1).flatMap (fun k => k.waits (HostBarrier.d1Issued W)) = []) :=
  ⟨(HostBarrier.midCall_covered_and_no_joins r).2,
   (HostBarrier.trailCall_covered_and_no_joins r).2,
   HostBarrier.midTeam_admitted W r hr,
   HostBarrier.trailTeam_admitted W r hr,
   HostBarrier.midCall_plan W r,
   HostBarrier.trailCall_plan W r,
   HostBarrier.mid_ne_trail_counter,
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

#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct ⊆
  [VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.d1Issued,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.midCall,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.midRound,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.midStreamUse,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.midTeam,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.trailCall,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.trailRound,
   VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.trailTeam,
   VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params,
   VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.FitsCapacity,
   VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.H,
   VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.W,
   VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.PC,
   VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.Post,
   VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.launch,
   VeriTile.Bench.MoeAllToAllSingle2D.SingleCallFreshMidMarkers,
   VeriTile.Dist.Assumption.same_rank_current_stream_order,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DRF,
   VeriTile.Dist.DistState, VeriTile.Dist.Fault, VeriTile.Dist.HostBarrier.Call.RunAdmitted,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Launch.reach, VeriTile.Dist.Machine.history, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Dist.ShmemReach.ownRank,
   VeriTile.Dist.SoundLaunch]
