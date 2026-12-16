import bench.dist.tutorials.T04.Correct
import tests.lean.dist.FetchAddObservation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

/-! Concrete 3-rank, host-width (`H = 128`, `W = 3`, `e = 1`, `M = 4`, `bank = 1`,
`BM = 16`, `BN = 128`) public client (no `open private`) for Tutorial 04's single-scheduler
full-grid host-return proof (`HostReturnGrid`, `Contract`, `Correct`).

Exercises both `ShmemReach.ownRank` (strict E-NV2/E-NV15 reach) and `ShmemReach.global` with
no direct `CountingEdge` HB step (the delivery-to-quiet wait enters only through the signed M6
`QuietCompletionEdge`, #819 Decision A, and the CTA-exit-to-host-join edge enters through B3(b)
`CurrentStreamOrder.sourceCompletion`, so `#print_trust_assumptions` lists
`same_rank_current_stream_order (semantic source)` on the positive theorems):
- Full-grid `hostReturn_dispatch_correct` (`SET2`/`EQ2`): `ImplementsAll` against signed S7
  `AllToAllV (compact 3 1 counts)`, explicit non-empty `hostReadSegment` executed on all 3 ranks
  in the same scheduler history, `DRF` across all NBI deliveries and host-return reads (via M6
  `QuietCompletionEdge`), `Completes`, `CanCompleteFromEveryPrefix`, and concrete nonzero BF16
  readbacks `41`/`43`/`53`/`59` at columns `0` and `127`.
- Full-grid `hostReturn_combine_correct` (`SET3`/`EQ3`) and `hostReturn_roundTrip_correct`:
  transposed S7 `AllToAllV`, explicit host-return read segments on all 3 ranks, and exact
  round-trip restoration of `41`/`43` (PE1 row 0) and `53`/`59` (PE2 row 2).
- Direct source correspondence (`dispatch_put_from_source`, `combine_put_from_source`,
  `header_put_from_source`, `signals_and_threshold_from_source`) at host width `H = 128`.
- Full-grid missing-quiet negatives (`withQuiet = false`) on the same host-return launch:
  1. Dispatch payload route `(2, 1)` col 127: post-`EQ`/post-`hostJoin` `Fault`, stale sentinel
     `bf16 7` (instead of `59`), `¬ DRF`, `¬ Safe`, and signed `DataRace` in a `Complete` run.
  2. Dispatch split-header route `(0, 2)` (empty payload `count = 0`): post-`EQ`/post-`hostJoin`
     `Fault`, stale sentinel `int 99`, `¬ DRF`, `¬ Safe`, and signed `DataRace` in a `Complete` run.
  3. Combine payload route `(2, 1)` (`SET3`/`EQ3`): post-`EQ`/post-`hostJoin` `Fault`, stale
     sentinel `bf16 7`, `¬ DRF`, `¬ Safe`, and signed `DataRace` in a `Complete` run.
- B3(b) join-bookkeeping negatives (`join_bookkeeping_negatives_3rank`):
  1. Initialized `joinWord 1 = 0` blocks `hostActor 1` at `hostJoin 3 1` before CTA exit.
  2. Stale `joinWord 1 = 3` (`staleDispInput`) breaks `DRF` and `Safe` even with `withQuiet = true`,
     allowing `hostActor 1` to read prematurely and race with CTA `(2, 1)`'s data delivery. -/

namespace VeriTile.Tests.Tutorial04HostReturnGrid
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04
open HostLayout Delivered
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def counts : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, 1 => 2
  | 0, 2 => 0
  | 1, 0 => 0
  | 1, 1 => 1
  | 1, 2 => 2
  | 2, 0 => 1
  | 2, 1 => 3
  | 2, 2 => 0
  | _, _ => 0

private def splitWord (pe pos : Nat) : Int :=
  let peer := pos / 2
  let field := pos % 2
  if field < 1 then counts pe peer else before (counts pe) peer

/-- Initial 3-rank state at host width `H = 128`, `bank = 1`, with zeroed signal words
(distinct from `roundCount = 2`, satisfying both `InitializedSignals` and `FreshSignals`),
staged int32 split headers, and distinct nonzero BF16 values at columns `0` and `127`:
- PE1 row 0 (sent to PE1 via diagonal self-route `(1, 1)`): col 0 = `41`, col 127 = `43`.
- PE2 row 2 (second row of `(2, 1)`): col 0 = `53`, col 127 = `59`.
- Destination payload sentinel is `bf16 7`; destination header sentinel is `int 99`. -/
private noncomputable def dispInput : DistState :=
  { (DistState.single default) with
    numRanks := 3
    cell := fun addr =>
      match addr.space, addr.region with
      | .global _, "flag" => .of .nat 0
      | .global _, "t04_host_join" => .of .nat 0
      | .global rank, "splits_src" => .of .int (splitWord rank addr.offset)
      | .global _, "splits_dst" => .of .int 99
      | .global rank, "src" =>
        if rank = 1 ∧ addr.offset = 0 then .of .bf16 (some 41)
        else if rank = 1 ∧ addr.offset = 127 then .of .bf16 (some 43)
        else if rank = 2 ∧ addr.offset = 2 * 128 then .of .bf16 (some 53)
        else if rank = 2 ∧ addr.offset = 2 * 128 + 127 then .of .bf16 (some 59)
        else .of .bf16 (some 11)
      | _, _ => .of .bf16 (some 7) }

private abbrev dispP (withQuiet : Bool) : GridParams :=
  dispatchParams withQuiet 3 1 4 128 1 2 counts

private abbrev combP (withQuiet : Bool) : GridParams :=
  combineParams withQuiet 3 1 4 128 1 3 counts

private theorem cap_ok (withQuiet : Bool) : (dispP withQuiet).FitsCapacity := by
  intro s d
  fin_cases s <;> fin_cases d <;> decide +revert

private theorem cap_comb_ok (withQuiet : Bool) : (combP withQuiet).FitsCapacity :=
  cap_ok withQuiet

private theorem signals_ok (withQuiet : Bool) : (dispP withQuiet).InitializedSignals dispInput :=
  fun _ => ⟨0, rfl⟩

private theorem fresh_disp_ok (withQuiet : Bool) : FreshSignals (dispP withQuiet) dispInput := by
  intro q h
  change (MemCell.of .nat 0).readAs .nat = some 2 at h
  cases h

private theorem headers_ok : Delivered.HeaderInput 3 1 counts dispInput := by
  rintro ⟨s, d⟩ j hj
  fin_cases s <;> fin_cases d <;> interval_cases j <;> rfl

private theorem join_disp_ok : InitializedJoinWords 3 dispInput := fun _ => rfl

/-- Single-scheduler full-grid host-width (`H = 128`) dispatch correctness WITH explicit
host-return observation across all 3 ranks, for arbitrary `reach : ShmemReach`
(instantiated below at BOTH `.ownRank` and `.global`) and per-rank B3(b)
`same_rank_current_stream_order`. -/
theorem dispatch_3rank_hostReturn (reach : ShmemReach)
    (stream : Fin 3 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 3 → Nat)
    (orders : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d))) :
    let p := dispP Bool.true
    let l := hostReturnLaunch p reach putCellWrites
    l.reach = reach ∧
    ImplementsAll l dispInput (fun f =>
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (compact 3 1 counts)
        (tensor (H := 128) dispInput "src")
        (hostPacked 1 4 1 (headerRead f.mem) (tensor f.mem "dst"))) ∧
    Completes l dispInput ∧
    CanCompleteFromEveryPrefix l dispInput ∧
    ∃ cs f, Run l (l.initial dispInput) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (2, ⟨0, by decide⟩) = 41 ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (2, ⟨127, by decide⟩) = 43 ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (4, ⟨0, by decide⟩) = 53 ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (4, ⟨127, by decide⟩) = 59 := by
  obtain ⟨hReach, hImpl, hComp, hEvery⟩ :=
    hostReturn_dispatch_correct 3 1 4 128 1 2 counts reach putCellWrites dispInput
      (cap_ok Bool.true) (by decide) (signals_ok Bool.true) (fresh_disp_ok Bool.true)
      join_disp_ok stream launchAt readAt orders headers_ok
  obtain ⟨cs, f, run, done_, noRace⟩ := hComp
  obtain ⟨hReads, hS7⟩ := hImpl.2 cs f run done_
  refine ⟨hReach, hImpl, ⟨cs, f, run, done_, noRace⟩, hEvery, cs, f, run, done_, noRace, hReads,
    ?_, ?_, ?_, ?_⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 1 1 0 (by decide) ⟨0, by decide⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 1 1 0 (by decide) ⟨127, by decide⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 2 1 1 (by decide) ⟨0, by decide⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 2 1 1 (by decide) ⟨127, by decide⟩

/-- Explicit `.ownRank` (strict E-NV2/E-NV15 reach) specialization of 3-rank host-return dispatch. -/
theorem dispatch_3rank_hostReturn_ownRank
    (stream : Fin 3 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 3 → Nat)
    (orders : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d))) :
    let p := dispP Bool.true
    let l := hostReturnLaunch p .ownRank putCellWrites
    l.reach = .ownRank ∧
    ImplementsAll l dispInput (fun f =>
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (compact 3 1 counts)
        (tensor (H := 128) dispInput "src")
        (hostPacked 1 4 1 (headerRead f.mem) (tensor f.mem "dst"))) ∧
    Completes l dispInput ∧
    CanCompleteFromEveryPrefix l dispInput := by
  obtain ⟨h1, h2, h3, h4, _⟩ := dispatch_3rank_hostReturn .ownRank stream launchAt readAt orders
  exact ⟨h1, h2, h3, h4⟩

/-- Explicit `.global` specialization of 3-rank host-return dispatch. -/
theorem dispatch_3rank_hostReturn_global
    (stream : Fin 3 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 3 → Nat)
    (orders : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d))) :
    let p := dispP Bool.true
    let l := hostReturnLaunch p .global putCellWrites
    l.reach = .global ∧
    ImplementsAll l dispInput (fun f =>
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (compact 3 1 counts)
        (tensor (H := 128) dispInput "src")
        (hostPacked 1 4 1 (headerRead f.mem) (tensor f.mem "dst"))) ∧
    Completes l dispInput ∧
    CanCompleteFromEveryPrefix l dispInput := by
  obtain ⟨h1, h2, h3, h4, _⟩ := dispatch_3rank_hostReturn .global stream launchAt readAt orders
  exact ⟨h1, h2, h3, h4⟩

/-- Stage the combine input by placing dispatch's received `"dst"` buffer into `"src"`,
setting round-2 signal words to `2` (initialized and distinct from combine's `roundCount = 3`),
and resetting the model-private `"t04_host_join"` bookkeeping words to `0`. -/
private noncomputable def combInput (dispMem : DistState) : DistState :=
  { dispMem with
    cell := fun addr =>
      match addr.space, addr.region with
      | .global _, "flag" => .of .nat 2
      | .global _, "t04_host_join" => .of .nat 0
      | .global r, "src" => dispMem.cell ⟨.global r, "dst", addr.offset⟩
      | .global _, "dst" => .of .bf16 (some 7)
      | _, _ => dispMem.cell addr }

private theorem join_comb_ok (m : DistState) : InitializedJoinWords 3 (combInput m) := fun _ => rfl

/-- Single-scheduler full-grid host-width (`H = 128`) dispatch (`SET2`/`EQ2`) → combine
(`SET3`/`EQ3`) round-trip WITH explicit host-return observation on all 3 ranks in BOTH launches,
for arbitrary `reachD reachC : ShmemReach` and per-rank B3(b) `same_rank_current_stream_order`. -/
theorem combine_and_roundtrip_3rank_hostReturn (reachD reachC : ShmemReach)
    (streamD : Fin 3 → CurrentStreamOrder.StreamId) (launchAtD readAtD : Fin 3 → Nat)
    (ordersD : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (streamD d) (launchAtD d) (readAtD d)))
    (streamC : Fin 3 → CurrentStreamOrder.StreamId) (launchAtC readAtC : Fin 3 → Nat)
    (ordersC : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.true d (streamC d) (launchAtC d) (readAtC d))) :
    ∃ csD fD csC fC,
      let pD := dispP Bool.true
      let pC := combP Bool.true
      let lD := hostReturnLaunch pD reachD putCellWrites
      let lC := hostReturnLaunch pC reachC putCellWrites
      let initC := combInput fD.mem
      Run lD (lD.initial dispInput) csD fD ∧ Complete fD ∧ ¬ DataRace lD fD.history ∧
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet pD d) ∅ ∈ fD.history) ∧
      lC.reach = reachC ∧
      ImplementsAll lC initC (fun g =>
        (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet pC d) ∅ ∈ g.history) ∧
        let L := HostLayout.combine 3 1 1 (headerRead fD.mem)
        L = (compact 3 1 counts).transpose ∧
        AllToAllV L
          (hostPacked 1 4 1 (headerRead fD.mem) (tensor (H := 128) initC "src"))
          (tensor (H := 128) g.mem "dst")) ∧
      CanCompleteFromEveryPrefix lC initC ∧
      Run lC (lC.initial initC) csC fC ∧ Complete fC ∧ ¬ DataRace lC fC.history ∧
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet pC d) ∅ ∈ fC.history) ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨0, by decide⟩) = 41 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨127, by decide⟩) = 43 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨0, by decide⟩) = 53 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨127, by decide⟩) = 59 := by
  obtain ⟨_, hImplD, ⟨csD, fD, runD, doneD, noRaceD⟩, _⟩ :=
    hostReturn_dispatch_correct 3 1 4 128 1 2 counts reachD putCellWrites dispInput
      (cap_ok Bool.true) (by decide) (signals_ok Bool.true) (fresh_disp_ok Bool.true)
      join_disp_ok streamD launchAtD readAtD ordersD headers_ok
  have hReadsD := (hImplD.2 csD fD runD doneD).1
  have hinitC : (combP Bool.true).InitializedSignals (combInput fD.mem) := fun _ => ⟨2, rfl⟩
  have hfreshC : FreshSignals (combP Bool.true) (combInput fD.mem) := by
    intro q h
    change (MemCell.of .nat 2).readAs .nat = some 3 at h
    cases h
  obtain ⟨hReachC, hImplC, ⟨csC, fC, runC, doneC, noRaceC⟩, hEveryC⟩ :=
    hostReturn_combine_correct 3 1 4 128 1 2 3 counts reachD reachC putCellWrites putCellWrites
      dispInput (combInput fD.mem) (by decide) (cap_ok Bool.true) (by decide) hinitC hfreshC
      (join_comb_ok fD.mem) streamC launchAtC readAtC ordersC headers_ok runD doneD
  have hReadsC := (hImplC.2 csC fC runC doneC).1
  have hHandoff : tensor (n := 3) (H := 128) (combInput fD.mem) "src" =
      tensor (n := 3) (H := 128) fD.mem "dst" := by
    funext d pos; rfl
  have hRT := fun s d i hi j =>
    hostReturn_roundTrip_correct 3 1 4 128 1 2 3 counts reachD reachC putCellWrites putCellWrites
      dispInput (combInput fD.mem) (by decide) (cap_ok Bool.true) (by decide) headers_ok
      runD doneD runC doneC hHandoff s d i hi j
  refine ⟨csD, fD, csC, fC, runD, doneD, noRaceD, hReadsD, hReachC, hImplC, hEveryC,
    runC, doneC, noRaceC, hReadsC, ?_, ?_, ?_, ?_⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 1 1 0 (by decide) ⟨0, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 1 1 0 (by decide) ⟨127, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 2 1 1 (by decide) ⟨0, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 2 1 1 (by decide) ⟨127, by decide⟩

/-- Explicit `.ownRank` round-trip specialization. -/
theorem combine_and_roundtrip_3rank_hostReturn_ownRank
    (streamD : Fin 3 → CurrentStreamOrder.StreamId) (launchAtD readAtD : Fin 3 → Nat)
    (ordersD : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (streamD d) (launchAtD d) (readAtD d)))
    (streamC : Fin 3 → CurrentStreamOrder.StreamId) (launchAtC readAtC : Fin 3 → Nat)
    (ordersC : ∀ d : Fin 3,
      Assumption.same_rank_current_stream_order (joinUse Bool.true d (streamC d) (launchAtC d) (readAtC d))) :
    ∃ csD fD csC fC,
      let pD := dispP Bool.true
      let pC := combP Bool.true
      let lD := hostReturnLaunch pD .ownRank putCellWrites
      let lC := hostReturnLaunch pC .ownRank putCellWrites
      let initC := combInput fD.mem
      Run lD (lD.initial dispInput) csD fD ∧ Complete fD ∧ ¬ DataRace lD fD.history ∧
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet pD d) ∅ ∈ fD.history) ∧
      Run lC (lC.initial initC) csC fC ∧ Complete fC ∧ ¬ DataRace lC fC.history ∧
      (∀ d : Fin 3, Occurrence.segment (hostActor d) (hostReadSet pC d) ∅ ∈ fC.history) ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨0, by decide⟩) = 41 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨127, by decide⟩) = 43 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨0, by decide⟩) = 53 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨127, by decide⟩) = 59 := by
  obtain ⟨csD, fD, csC, fC, h1, h2, h3, h4, _, _, _, h5, h6, h7, h8, h9, h10, h11, h12⟩ :=
    combine_and_roundtrip_3rank_hostReturn .ownRank .ownRank
      streamD launchAtD readAtD ordersD streamC launchAtC readAtC ordersC
  exact ⟨csD, fD, csC, fC, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩

/-- Round-trip witness without B3(b) or signal premises: both complete runs come from
`HostReturnGrid.can_complete_from_every_prefix`, which needs only `FitsCapacity`, `0 < H` and
`InitializedJoinWords`, so `hostReturn_roundTrip_correct` is instantiated with no trust
assumption. On the same fixture (both phases at strict `.ownRank` reach), the combine phase starts
from the dispatch run's received rows, and the returned rows read back `41`/`43` (PE1 row 0,
columns 0 and 127) and `53`/`59` (PE2 row 2), the original values. -/
theorem roundtrip_3rank_hostReturn_noTrust :
    ∃ csD fD csC fC,
      let lD := hostReturnLaunch (dispP Bool.true) .ownRank putCellWrites
      let lC := hostReturnLaunch (combP Bool.true) .ownRank putCellWrites
      Run lD (lD.initial dispInput) csD fD ∧ Complete fD ∧
      Run lC (lC.initial (combInput fD.mem)) csC fC ∧ Complete fC ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨0, by decide⟩) = 41 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨127, by decide⟩) = 43 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨0, by decide⟩) = 53 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨127, by decide⟩) = 59 := by
  obtain ⟨csD, fD, runD, doneD⟩ :=
    HostReturnGrid.can_complete_from_every_prefix (dispP Bool.true) (cap_ok Bool.true) (by decide)
      .ownRank putCellWrites dispInput join_disp_ok [] _ (.nil _)
  obtain ⟨csC, fC, runC, doneC⟩ :=
    HostReturnGrid.can_complete_from_every_prefix (combP Bool.true) (cap_comb_ok Bool.true) (by decide)
      .ownRank putCellWrites (combInput fD.mem) (join_comb_ok fD.mem) [] _ (.nil _)
  have hHandoff : tensor (n := 3) (H := 128) (combInput fD.mem) "src" =
      tensor (n := 3) (H := 128) fD.mem "dst" := by
    funext d pos; rfl
  have hRT := fun s d i hi j =>
    hostReturn_roundTrip_correct 3 1 4 128 1 2 3 counts .ownRank .ownRank putCellWrites putCellWrites
      dispInput (combInput fD.mem) (by decide) (cap_ok Bool.true) (by decide) headers_ok
      runD doneD runC doneC hHandoff s d i hi j
  refine ⟨csD, fD, csC, fC, runD, doneD, runC, doneC, ?_, ?_, ?_, ?_⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 1 1 0 (by decide) ⟨0, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 1 1 0 (by decide) ⟨127, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 2 1 1 (by decide) ⟨0, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 2 1 1 (by decide) ⟨127, by decide⟩

/-- Direct source-correspondence instantiation on the 3-rank host-width (`H = 128`,
`BM = 16`, `BN = 128`, `bank = 1`) grid connecting `hostReturnLaunch`'s transfers, `SET2`/`EQ2` &
`SET3`/`EQ3` signals, and issuer-quiet thresholds to the compiled repaired BF16 K6 quotations. -/
theorem source_correspondence_3rank_hostReturn :
    RoutedLaunch.issuedPut Bool.false Bool.false 3 1 4 128 16 128 1 2 1 (before (counts 2)) (fun _ => 0) =
      some ((dispP Bool.true).dataTx (2, 1)) ∧
    RoutedLaunch.issuedPut Bool.true Bool.false 3 1 4 128 16 128 1 2 1
      (fun k => if k ≤ 1 * 1 then 0 else rows 1 counts 1 2)
      (fun k => before (counts k) (2 * 1)) =
      some ((combP Bool.true).dataTx (2, 1)) ∧
    RoutedLaunch.issuedPut Bool.false Bool.true 3 1 4 128 16 128 1 2 1 (before (counts 2)) (fun _ => 0) =
      some ((dispP Bool.true).headerTx (2, 1)) ∧
    GridSignals.lowered Bool.false (2 : Fin 3) (1 : Fin 3) 1 2 =
      some ((dispP Bool.true).notify (2, 1), (dispP Bool.true).waitFor (2, 1)) ∧
    GridSignals.lowered Bool.true (1 : Fin 3) (1 : Fin 3) 1 3 =
      some ((combP Bool.true).notify (1, 1), (combP Bool.true).waitFor (1, 1)) ∧
    (GridSignals.repaired Bool.false 3).putsBeforeQuiet = 2 ∧
    (GridSignals.repaired Bool.true 3).putsBeforeQuiet = 1 :=
  ⟨dispatch_put_from_source Bool.true 3 1 4 128 16 128 1 2 counts (2, 1),
   combine_put_from_source Bool.true 3 1 4 128 16 128 1 3 counts (2, 1) (by decide),
   header_put_from_source Bool.true 3 1 4 128 16 128 1 2 counts (2, 1) (before (counts 2)) (fun _ => 0),
   (signals_and_threshold_from_source (dispP Bool.true) (2, 1) (by decide)).1,
   (signals_and_threshold_from_source (combP Bool.true) (1, 1) (by decide)).1,
   (signals_and_threshold_from_source (dispP Bool.true) (2, 1) (by decide)).2,
   (signals_and_threshold_from_source (combP Bool.true) (1, 1) (by decide)).2⟩

/-- Full-grid missing-quiet negatives (`withQuiet = false`) on the EXACT SAME single-scheduler
host-return launch at host width `H = 128`, for arbitrary `reach : ShmemReach` (`.ownRank` and
`.global`):
1. Dispatch payload route `(2, 1)` col 127 (`idx = 1 * 128 + 127 = 255`): post-`EQ`/post-`hostJoin`
   `Fault` with stale sentinel `.of .bf16 (some 7)` (instead of `59`), `¬ DRF`, `¬ Safe`, and a
   signed `DataRace` persisting in a `Complete` execution.
2. Dispatch split-header route `(0, 2)` (an EMPTY-payload route `counts 0 2 = 0`!) word `0`:
   post-`EQ`/post-`hostJoin` `Fault` with stale sentinel `.of .int 99`, `¬ DRF`, `¬ Safe`, and a
   signed `DataRace` persisting in a `Complete` execution.
3. Combine payload route `(2, 1)` at `SET3`/`EQ3` (`idx = 0`): post-`EQ`/post-`hostJoin` `Fault`
   with stale sentinel `.of .bf16 (some 7)`, `¬ DRF`, `¬ Safe`, and a signed `DataRace` persisting
   in a `Complete` execution. -/
theorem unquiet_3rank_hostReturn_races (reach : ShmemReach) :
    let lDisp := hostReturnLaunch (dispP Bool.false) reach putCellWrites
    let lComb := hostReturnLaunch (combP Bool.false) reach putCellWrites
    let pData := Delivered.dest Delivered.payload (dispP Bool.false).layout 128
      (dispP Bool.false).dstBase ((2 : Fin 3), (1 : Fin 3)) (1 * 128 + 127)
    let pHdr := Delivered.dest Delivered.headers (Delivered.headerLayout 3 1) 1
      (1 * (3 * 1 + 3)) ((0 : Fin 3), (2 : Fin 3)) 0
    let pComb := Delivered.dest Delivered.payload (combP Bool.false).layout 128
      (combP Bool.false).dstBase ((2 : Fin 3), (1 : Fin 3)) 0
    (¬ DRF lDisp dispInput ∧ ¬ Safe lDisp dispInput ∧
      ∃ csMid mid, ∃ o : Outstanding,
        Run lDisp (lDisp.initial dispInput) csMid mid ∧
        Occurrence.issued (hostActor (1 : Fin 3)) (hostJoin 3 1) ∈ mid.history ∧
        InFlight mid.trace pData ∧
        mid.mem.cell pData = .of .bf16 (some 7) ∧
        Fault lDisp mid ∧
        ∃ copied raced,
          step lDisp mid (.delivery o.start) copied ∧
          step lDisp copied (.agent (hostActor (1 : Fin 3))) raced ∧
          DataRace lDisp raced.history ∧
          ∃ csDone done_, Run lDisp raced csDone done_ ∧ Complete done_ ∧ DataRace lDisp done_.history) ∧
    (∃ csMid mid, ∃ o : Outstanding,
        Run lDisp (lDisp.initial dispInput) csMid mid ∧
        Occurrence.issued (hostActor (2 : Fin 3)) (hostJoin 3 2) ∈ mid.history ∧
        InFlight mid.trace pHdr ∧
        mid.mem.cell pHdr = .of .int 99 ∧
        Fault lDisp mid ∧
        ∃ copied raced,
          step lDisp mid (.delivery o.start) copied ∧
          step lDisp copied (.agent (hostActor (2 : Fin 3))) raced ∧
          DataRace lDisp raced.history ∧
          ∃ csDone done_, Run lDisp raced csDone done_ ∧ Complete done_ ∧ DataRace lDisp done_.history) ∧
    (¬ DRF lComb (combInput dispInput) ∧ ¬ Safe lComb (combInput dispInput) ∧
      ∃ csMid mid, ∃ o : Outstanding,
        Run lComb (lComb.initial (combInput dispInput)) csMid mid ∧
        Occurrence.issued (hostActor (1 : Fin 3)) (hostJoin 3 1) ∈ mid.history ∧
        InFlight mid.trace pComb ∧
        mid.mem.cell pComb = .of .bf16 (some 7) ∧
        Fault lComb mid ∧
        ∃ copied raced,
          step lComb mid (.delivery o.start) copied ∧
          step lComb copied (.agent (hostActor (1 : Fin 3))) raced ∧
          DataRace lComb raced.history ∧
          ∃ csDone done_, Run lComb raced csDone done_ ∧ Complete done_ ∧ DataRace lComb done_.history) := by
  obtain ⟨⟨cs1, mid1, o1, hrun1, _, hjoin1, _, _, _, hinf1, hstale1, hflt1,
      cop1, rac1, hdel1, hrd1, hrace1, csd1, dn1, hrund1, hcomp1, hraced1⟩, hndrf1, hnsafe1⟩ :=
    hostReturn_unquiet_data_race (dispP Bool.false) rfl (cap_ok Bool.false) (by decide)
      reach putCellWrites dispInput join_disp_ok (2, 1) (1 * 128 + 127) (by decide)
  obtain ⟨⟨cs2, mid2, o2, hrun2, _, hjoin2, _, _, _, hinf2, hstale2, hflt2,
      cop2, rac2, hdel2, hrd2, hrace2, csd2, dn2, hrund2, hcomp2, hraced2⟩, _, _⟩ :=
    hostReturn_unquiet_header_race (dispP Bool.false) rfl rfl (cap_ok Bool.false) (by decide)
      reach putCellWrites dispInput join_disp_ok (0, 2) 0 (by decide)
  obtain ⟨⟨cs3, mid3, o3, hrun3, _, hjoin3, _, _, _, hinf3, hstale3, hflt3,
      cop3, rac3, hdel3, hrd3, hrace3, csd3, dn3, hrund3, hcomp3, hraced3⟩, hndrf3, hnsafe3⟩ :=
    hostReturn_unquiet_data_race (combP Bool.false) rfl (cap_comb_ok Bool.false) (by decide)
      reach putCellWrites (combInput dispInput) (join_comb_ok dispInput) (2, 1) 0 (by decide)
  exact ⟨⟨hndrf1, hnsafe1, cs1, mid1, o1, hrun1, hjoin1, hinf1,
      hstale1.trans rfl, hflt1, cop1, rac1, hdel1, hrd1, hrace1, csd1, dn1, hrund1, hcomp1, hraced1⟩,
    ⟨cs2, mid2, o2, hrun2, hjoin2, hinf2,
      hstale2.trans rfl, hflt2, cop2, rac2, hdel2, hrd2, hrace2, csd2, dn2, hrund2, hcomp2, hraced2⟩,
    ⟨hndrf3, hnsafe3, cs3, mid3, o3, hrun3, hjoin3, hinf3,
      hstale3.trans rfl, hflt3, cop3, rac3, hdel3, hrd3, hrace3, csd3, dn3, hrund3, hcomp3, hraced3⟩⟩

/-- Explicit `.ownRank` missing-quiet race negative. -/
theorem unquiet_3rank_hostReturn_races_ownRank :
    ¬ DRF (hostReturnLaunch (dispP Bool.false) .ownRank putCellWrites) dispInput ∧
    ¬ Safe (hostReturnLaunch (dispP Bool.false) .ownRank putCellWrites) dispInput ∧
    ¬ DRF (hostReturnLaunch (combP Bool.false) .ownRank putCellWrites) (combInput dispInput) ∧
    ¬ Safe (hostReturnLaunch (combP Bool.false) .ownRank putCellWrites) (combInput dispInput) := by
  obtain ⟨⟨h1, h2, _⟩, _, ⟨h3, h4, _⟩⟩ := unquiet_3rank_hostReturn_races .ownRank
  exact ⟨h1, h2, h3, h4⟩

/-- Explicit `.global` missing-quiet race negative. -/
theorem unquiet_3rank_hostReturn_races_global :
    ¬ DRF (hostReturnLaunch (dispP Bool.false) .global putCellWrites) dispInput ∧
    ¬ Safe (hostReturnLaunch (dispP Bool.false) .global putCellWrites) dispInput ∧
    ¬ DRF (hostReturnLaunch (combP Bool.false) .global putCellWrites) (combInput dispInput) ∧
    ¬ Safe (hostReturnLaunch (combP Bool.false) .global putCellWrites) (combInput dispInput) := by
  obtain ⟨⟨h1, h2, _⟩, _, ⟨h3, h4, _⟩⟩ := unquiet_3rank_hostReturn_races .global
  exact ⟨h1, h2, h3, h4⟩

/-- Stale join-bookkeeping fixture: identical to `dispInput`, except `"t04_host_join"` starts
at `3` (= `W`), violating `InitializedJoinWords`. -/
private noncomputable def staleDispInput : DistState :=
  { dispInput with
    cell := fun addr =>
      match addr.space, addr.region with
      | .global _, "t04_host_join" => .of .nat 3
      | _, _ => dispInput.cell addr }

/-- B3(b) join-bookkeeping negative controls on the 3-rank host-width (`H = 128`) repaired
(`withQuiet = true`) dispatch launch:
1. With `InitializedJoinWords` (`dispInput`), `hostActor 1` parks at `hostJoin 3 1` and cannot
   step before any CTA on rank 1 exits.
2. With stale `joinWord 1 = 3` (`staleDispInput`), even WITH `withQuiet = true`, `hostActor 1`
   fires `hostJoin` and reads prematurely, racing with CTA `(2, 1)`'s data delivery (`¬ DRF`,
   `¬ Safe`). -/
theorem join_bookkeeping_negatives_3rank (reach : ShmemReach) :
    let l := hostReturnLaunch (dispP Bool.true) reach putCellWrites
    (∃ s, Run l (l.initial dispInput) [.agent (hostActor (1 : Fin 3))] s ∧
      s.pc (hostActor (1 : Fin 3)) = some (.waiting (hostJoin 3 1) [] (fun _ => 1)) ∧
      ¬ ∃ f', step l s (.agent (hostActor (1 : Fin 3))) f') ∧
    ¬ DRF l staleDispInput ∧
    ¬ Safe l staleDispInput := by
  have hblk := hostReturn_join_blocks_before_cta_exit (dispP Bool.true) reach putCellWrites
    dispInput join_disp_ok (1 : Fin 3)
  obtain ⟨_, hndrf, hnsafe⟩ :=
    hostReturn_stale_join_allows_premature_host_read (dispP Bool.true) reach putCellWrites
      staleDispInput ((2 : Fin 3), (1 : Fin 3)) (1 * 128 + 127) (by decide) rfl
  exact ⟨hblk, hndrf, hnsafe⟩

#axiomsClean dispatch_3rank_hostReturn
#axiomsClean dispatch_3rank_hostReturn_ownRank
#axiomsClean dispatch_3rank_hostReturn_global
#axiomsClean combine_and_roundtrip_3rank_hostReturn
#axiomsClean combine_and_roundtrip_3rank_hostReturn_ownRank
#axiomsClean roundtrip_3rank_hostReturn_noTrust
#axiomsClean source_correspondence_3rank_hostReturn
#axiomsClean unquiet_3rank_hostReturn_races
#axiomsClean unquiet_3rank_hostReturn_races_ownRank
#axiomsClean unquiet_3rank_hostReturn_races_global
#axiomsClean join_bookkeeping_negatives_3rank
#print_trust_assumptions dispatch_3rank_hostReturn
#print_trust_assumptions dispatch_3rank_hostReturn_ownRank
#print_trust_assumptions combine_and_roundtrip_3rank_hostReturn
#print_trust_assumptions combine_and_roundtrip_3rank_hostReturn_ownRank
#print_trust_assumptions roundtrip_3rank_hostReturn_noTrust
#print_trust_assumptions source_correspondence_3rank_hostReturn
#print_trust_assumptions unquiet_3rank_hostReturn_races
#print_trust_assumptions unquiet_3rank_hostReturn_races_ownRank
#print_trust_assumptions join_bookkeeping_negatives_3rank
end VeriTile.Tests.Tutorial04HostReturnGrid
