import bench.dist.tutorials.T04.Correct
import tests.lean.dist.FetchAddObservation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

/-! Concrete 3-rank, host-width (`H = 128`, `W = 3`, `e = 1`, `M = 4`, `bank = 1`) public client
for Tutorial 04's full-grid `Contract` and `Correct` theorems.

Exercises:
- Asymmetric variable-length counts with empty routes `(0, 2)`, `(1, 0)`, `(2, 2)`, a diagonal
  self-route `(1, 1)`, and multi-row routes `(0, 1) = 2`, `(2, 1) = 3`.
- Full-grid `dispatch_correct` (`ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`) and
  concrete nonzero BF16 readbacks at columns `0` and `127` through host-packed delivered headers.
- Full-grid `combine_correct` and `roundTrip_correct` restoring the exact BF16 words at their
  original expert-sorted positions on PE1 and PE2.
- Direct source correspondence (`dispatch_put_from_source`, `combine_put_from_source`,
  `header_put_from_source`, `signals_and_threshold_from_source`) at `H = 128, BM = 16, BN = 128`.
- Positive issuer-quiet ordering (`quiet_orders_issuer`) contrasted with the unquiet negative
  witness (`unquiet_allows_early_signal`) on both cross-PE `(2, 1)` and diagonal `(1, 1)` routes. -/

namespace VeriTile.Tests.Tutorial04FullGrid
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

/-- Initial 3-rank state at host width `H = 128`, `bank = 1`, with zeroed signal words,
staged int32 split headers, and distinct nonzero BF16 values at columns `0` and `127`:
- PE1 row 0 (sent to PE1 via diagonal self-route `(1, 1)`): col 0 = `41`, col 127 = `43`.
- PE2 row 2 (second row of `(2, 1)`, since PE2 sends row 0 to PE0 and rows 1..3 to PE1):
  col 0 = `53`, col 127 = `59`.
- All destination cells start at sentinel `7`. -/
private noncomputable def dispInput : DistState :=
  { (DistState.single default) with
    numRanks := 3
    cell := fun addr =>
      match addr.space, addr.region with
      | .global _, "flag" => .of .nat 0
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

private theorem signals_ok (withQuiet : Bool) : (dispP withQuiet).InitializedSignals dispInput := by
  intro q
  exact ⟨0, rfl⟩

private theorem headers_ok : Delivered.HeaderInput 3 1 counts dispInput := by
  rintro ⟨s, d⟩ j hj
  fin_cases s <;> fin_cases d <;> interval_cases j <;> rfl

/-- Full 3-rank host-width (`H = 128`) dispatch proof with concrete nonzero BF16 readbacks
through `hostPacked` driven by the delivered int32 split headers.
On PE1: sender 0 contributes 2 rows (compact rows 0–1), self-route sender 1 contributes
1 row (compact row 2), and sender 2 contributes 3 rows (compact rows 3–5). -/
theorem dispatch_3rank_host_width :
    let l := (dispP Bool.true).launch putCellWrites
    l.reach = .global ∧
    ImplementsAll l dispInput (fun f =>
      AllToAllV (compact 3 1 counts)
        (tensor (H := 128) dispInput "src")
        (hostPacked 1 4 1 (headerRead f.mem) (tensor f.mem "dst"))) ∧
    Completes l dispInput ∧
    CanCompleteFromEveryPrefix l dispInput ∧
    ∃ cs f, Run l (l.initial dispInput) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (2, ⟨0, by decide⟩) = 41 ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (2, ⟨127, by decide⟩) = 43 ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (4, ⟨0, by decide⟩) = 53 ∧
      hostPacked 1 4 1 (headerRead f.mem) (tensor (n := 3) (H := 128) f.mem "dst") 1 (4, ⟨127, by decide⟩) = 59 := by
  obtain ⟨hReach, hImpl, hComp, hEvery⟩ :=
    dispatch_correct Bool.true 3 1 4 128 1 2 counts putCellWrites dispInput
      (cap_ok Bool.true) (by decide) (signals_ok Bool.true) headers_ok
  obtain ⟨cs, f, run, done_, noRace⟩ := hComp
  have hS7 := hImpl.2 cs f run done_
  refine ⟨hReach, hImpl, ⟨cs, f, run, done_, noRace⟩, hEvery, cs, f, run, done_, noRace, ?_, ?_, ?_, ?_⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 1 1 0 (by decide) ⟨0, by decide⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 1 1 0 (by decide) ⟨127, by decide⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 2 1 1 (by decide) ⟨0, by decide⟩
  · simpa [compact, rows, before, counts, tensor, dispInput] using
      hS7 2 1 1 (by decide) ⟨127, by decide⟩

/-- Stage the combine input by placing dispatch's received `"dst"` buffer into `"src"`
and setting round-2 signal words to `2` (initialized as natural numbers, distinct from
combine's round-3 count). -/
private noncomputable def combInput (dispMem : DistState) : DistState :=
  { dispMem with
    cell := fun addr =>
      match addr.space, addr.region with
      | .global _, "flag" => .of .nat 2
      | .global r, "src" => dispMem.cell ⟨.global r, "dst", addr.offset⟩
      | .global _, "dst" => .of .bf16 (some 7)
      | _, _ => dispMem.cell addr }

/-- Full 3-rank host-width (`H = 128`) dispatch → combine round-trip proof:
every completed combine schedule satisfies the transposed S7 `AllToAllV` driven by the
delivered dispatch headers, and a concrete race-free round-trip witness restores exact
BF16 values `41`/`43` on PE1 row 0 and `53`/`59` on PE2 row 2 (columns 0 and 127). -/
theorem combine_and_roundtrip_3rank :
    ∃ csD fD csC fC,
      let lD := (dispP Bool.true).launch putCellWrites
      let lC := (combP Bool.true).launch putCellWrites
      let initC := combInput fD.mem
      Run lD (lD.initial dispInput) csD fD ∧ Complete fD ∧ ¬ DataRace lD fD.history ∧
      lC.reach = .global ∧
      ImplementsAll lC initC (fun g =>
        let L := HostLayout.combine 3 1 1 (headerRead fD.mem)
        L = (compact 3 1 counts).transpose ∧
        AllToAllV L
          (hostPacked 1 4 1 (headerRead fD.mem) (tensor (H := 128) initC "src"))
          (tensor (H := 128) g.mem "dst")) ∧
      CanCompleteFromEveryPrefix lC initC ∧
      Run lC (lC.initial initC) csC fC ∧ Complete fC ∧ ¬ DataRace lC fC.history ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨0, by decide⟩) = 41 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 1 (0, ⟨127, by decide⟩) = 43 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨0, by decide⟩) = 53 ∧
      tensor (n := 3) (H := 128) fC.mem "dst" 2 (2, ⟨127, by decide⟩) = 59 := by
  obtain ⟨_, _, ⟨csD, fD, runD, doneD, noRaceD⟩, _⟩ :=
    dispatch_correct Bool.true 3 1 4 128 1 2 counts putCellWrites dispInput
      (cap_ok Bool.true) (by decide) (signals_ok Bool.true) headers_ok
  have hinitC : (combP Bool.true).InitializedSignals (combInput fD.mem) := fun _ => ⟨2, rfl⟩
  obtain ⟨hReachC, hImplC, ⟨csC, fC, runC, doneC, noRaceC⟩, hEveryC⟩ :=
    combine_correct Bool.true Bool.true 3 1 4 128 1 2 3 counts putCellWrites putCellWrites
      dispInput (combInput fD.mem) (by decide) (cap_ok Bool.true) (by decide) hinitC
      headers_ok runD doneD
  have hHandoff : tensor (n := 3) (H := 128) (combInput fD.mem) "src" =
      tensor (n := 3) (H := 128) fD.mem "dst" := by
    funext d pos; rfl
  have hRT := fun s d i hi j =>
    roundTrip_correct Bool.true Bool.true 3 1 4 128 1 2 3 counts putCellWrites putCellWrites
      dispInput (combInput fD.mem) (by decide) (cap_ok Bool.true) (by decide) headers_ok
      runD doneD runC doneC hHandoff s d i hi j
  refine ⟨csD, fD, csC, fC, runD, doneD, noRaceD, hReachC, hImplC, hEveryC, runC, doneC, noRaceC, ?_, ?_, ?_, ?_⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 1 1 0 (by decide) ⟨0, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 1 1 0 (by decide) ⟨127, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 2 1 1 (by decide) ⟨0, by decide⟩
  · simpa [compact, before, counts, tensor, dispInput] using hRT 2 1 1 (by decide) ⟨127, by decide⟩

/-- Direct source-correspondence instantiation on the 3-rank host-width (`H = 128`,
`BM = 16`, `BN = 128`, `bank = 1`) grid for both off-diagonal `(2, 1)` and diagonal `(1, 1)` routes. -/
theorem source_correspondence_3rank :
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

/-- Negative check on the 3-rank host-width grid: without issuer quiet (`withQuiet = false`),
both off-diagonal `(2, 1)` and diagonal `(1, 1)` admit reachable schedules where `SET` and the
reciprocal `EQ` complete while the route's 128-column payload transfer is still pending.
With issuer quiet (`withQuiet = true`), every completed run drains both transfers of `(2, 1)`
before `SET`. -/
theorem quiet_and_negative_3rank :
    (∃ cs f, Run ((dispP Bool.false).launch putCellWrites) (((dispP Bool.false).launch putCellWrites).initial dispInput) cs f ∧
      Occurrence.issued (Delivered.owner ((2 : Fin 3), (1 : Fin 3))) ((dispP Bool.false).notify (2, 1)) ∈ f.history ∧
      Occurrence.issued (Delivered.owner ((1 : Fin 3), (2 : Fin 3))) ((dispP Bool.false).waitFor (1, 2)) ∈ f.history ∧
      ∃ o ∈ f.pending, o.owner = Delivered.owner ((2 : Fin 3), (1 : Fin 3)) ∧ o.transfer = (dispP Bool.false).dataTx (2, 1)) ∧
    (∃ cs f, Run ((dispP Bool.false).launch putCellWrites) (((dispP Bool.false).launch putCellWrites).initial dispInput) cs f ∧
      Occurrence.issued (Delivered.owner ((1 : Fin 3), (1 : Fin 3))) ((dispP Bool.false).notify (1, 1)) ∈ f.history ∧
      Occurrence.issued (Delivered.owner ((1 : Fin 3), (1 : Fin 3))) ((dispP Bool.false).waitFor (1, 1)) ∈ f.history ∧
      ∃ o ∈ f.pending, o.owner = Delivered.owner ((1 : Fin 3), (1 : Fin 3)) ∧ o.transfer = (dispP Bool.false).dataTx (1, 1)) ∧
    (∀ cs f, Run ((dispP Bool.true).launch putCellWrites) (((dispP Bool.true).launch putCellWrites).initial dispInput) cs f →
      Occurrence.issued (Delivered.owner ((2 : Fin 3), (1 : Fin 3))) ((dispP Bool.true).notify (2, 1)) ∈ f.history →
      (∃ a, (a, Event.complete ((dispP Bool.true).dataTx (2, 1))) ∈ f.trace) ∧
      (∃ a, (a, Event.complete ((dispP Bool.true).headerTx (2, 1))) ∈ f.trace) ∧
      ∀ o ∈ f.pending, o.owner ≠ Delivered.owner ((2 : Fin 3), (1 : Fin 3))) :=
  ⟨unquiet_allows_early_signal (dispP Bool.false) rfl putCellWrites dispInput (2, 1),
   unquiet_allows_early_signal (dispP Bool.false) rfl putCellWrites dispInput (1, 1),
   fun _ _ run hnot =>
     let ⟨hd, hh, hp⟩ := (quiet_orders_issuer (dispP Bool.true) rfl putCellWrites dispInput run (2, 1)).2 hnot
     ⟨hd, hh rfl, hp⟩⟩

#axiomsClean dispatch_3rank_host_width
#axiomsClean combine_and_roundtrip_3rank
#axiomsClean source_correspondence_3rank
#axiomsClean quiet_and_negative_3rank
#print_trust_assumptions dispatch_3rank_host_width
#print_trust_assumptions combine_and_roundtrip_3rank
#print_trust_assumptions quiet_and_negative_3rank
end VeriTile.Tests.Tutorial04FullGrid
