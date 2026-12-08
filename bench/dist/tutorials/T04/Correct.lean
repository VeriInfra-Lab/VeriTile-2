import bench.dist.tutorials.T04.Contract
import bench.dist.tutorials.T04.Proofs.HostRace
import bench.dist.tutorials.T04.Proofs.QuietRaceFree

/-! Top-level correctness theorems for Tutorial 04 (`all_to_all_kernel`, K6).

Covers the full `W × W` communication projection of the repaired BF16 kernel (with or without
per-CTA representative thread-0 issuer quiet):

- `dispatch_correct`: global reach (`l.reach = .global`), signed `ImplementsAll` against S7
  `AllToAllV (HostLayout.compact W e count)` with host packing driven by the delivered int32
  split headers, plus `Completes` and `CanCompleteFromEveryPrefix`.
- `combine_correct`: global reach (`lC.reach = .global`), signed `ImplementsAll` against the
  transposed S7 `AllToAllV` layout read from any completed dispatch's delivered headers, plus
  `Completes` and `CanCompleteFromEveryPrefix`.
- `roundTrip_correct`: composing any completed dispatch run with any completed combine run
  restores every routed row across all `W × W` routes via signed `allToAllV_roundTrip`.
- Note on `withQuiet = false`: `dispatch_correct`, `combine_correct`, `roundTrip_correct`, `drf`,
  and the completion theorems hold for `withQuiet = false` too because no read follows `EQ` in the
  communication projection, so they cannot detect a missing quiet (the missing-quiet negative
  remains the two-rank host-read `DataRace` in `host_read_race_separation`).
- `quiet_orders_issuer` and `unquiet_allows_early_signal`: full-grid issuer-quiet ordering
  contrasted with the unquiet negative witness (where `SET` and reciprocal `EQ` complete while
  the payload NBI transfer is still pending).
- `host_read_race_separation`: re-exports the two-rank physical host-read separation at `.global`
  reach showing `DataRace` when issuer quiet is omitted (`HostRace.no_quiet_race`) vs race freedom
  on the 512-caller staged quiet history (`QuietRaceFree.history_no_race`, whose reachable prefix
  is checked in `tests/lean/dist/Tutorial04HostRead.lean`). -/

namespace VeriTile.Bench.T04
open VeriTile.Dist

/-- Full-grid dispatch correctness at `.global` reach: every completed schedule yields the S7
variable-length all-to-all result under host packing from the delivered int32 headers, all
reachable schedules are `SoundLaunch`, `DRF`, and fault-free, a race-free completing schedule
exists (`Completes`), and every reachable prefix can complete (`CanCompleteFromEveryPrefix`).
Note: `dispatch_correct`, `drf`, and the completion theorems hold for `withQuiet = false` too
because no read follows `EQ` in the communication projection, so they cannot detect a missing
quiet (the missing-quiet negative remains the two-rank host-read `DataRace` in
`host_read_race_separation`). -/
theorem dispatch_correct (withQuiet : Bool) (W e M H bank roundCount : Nat)
    (count : Nat → Nat → Nat) (w : CellWrites) (init : DistState)
    (cap : (dispatchParams withQuiet W e M H bank roundCount count).FitsCapacity)
    (width : 0 < H)
    (hinit : (dispatchParams withQuiet W e M H bank roundCount count).InitializedSignals init)
    (staged : HeaderInput W e count init) :
    let l := (dispatchParams withQuiet W e M H bank roundCount count).launch w
    l.reach = .global ∧
    ImplementsAll l init (fun f =>
      AllToAllV (HostLayout.compact W e count)
        (Delivered.tensor (H := H) init "src")
        (HostLayout.hostPacked e M bank (Delivered.headerRead f.mem) (Delivered.tensor f.mem "dst"))) ∧
    Completes l init ∧
    CanCompleteFromEveryPrefix l init :=
  ⟨rfl,
   GridCompleted.Params.implements_all_dispatch _ rfl cap width w init hinit staged,
   GridCompleted.Params.completes _ cap width w init,
   GridCompleted.Params.can_complete_from_every_prefix _ cap width w init⟩

/-- Full-grid combine correctness at `.global` reach given any completed dispatch run: the combine
layout read from the delivered int32 headers equals `(HostLayout.compact W e count).transpose`,
every completed combine schedule yields the transposed S7 `AllToAllV` result, and the launch
satisfies `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix`.
Note: `combine_correct`, `drf`, and the completion theorems hold for `withQuiet = false` too
because no read follows `EQ` in the communication projection, so they cannot detect a missing
quiet (the missing-quiet negative remains the two-rank host-read `DataRace` in
`host_read_race_separation`). -/
theorem combine_correct (quietD quietC : Bool) (W e M H bank rcD rcC : Nat)
    (count : Nat → Nat → Nat) (wD wC : CellWrites) (initD initC : DistState)
    (ep : 0 < e)
    (cap : (dispatchParams quietD W e M H bank rcD count).FitsCapacity)
    (width : 0 < H)
    (hinitC : (combineParams quietC W e M H bank rcC count).InitializedSignals initC)
    (staged : HeaderInput W e count initD)
    {csD fD}
    (runD : Run ((dispatchParams quietD W e M H bank rcD count).launch wD)
      (((dispatchParams quietD W e M H bank rcD count).launch wD).initial initD) csD fD)
    (doneD : Complete fD) :
    let lC := (combineParams quietC W e M H bank rcC count).launch wC
    lC.reach = .global ∧
    ImplementsAll lC initC (fun fC =>
      let L := HostLayout.combine W e bank (Delivered.headerRead fD.mem)
      L = (HostLayout.compact W e count).transpose ∧
      AllToAllV L
        (HostLayout.hostPacked e M bank (Delivered.headerRead fD.mem)
          (Delivered.tensor (H := H) initC "src"))
        (Delivered.tensor (H := H) fC.mem "dst")) ∧
    Completes lC initC ∧
    CanCompleteFromEveryPrefix lC initC := by
  have capC : (combineParams quietC W e M H bank rcC count).FitsCapacity := cap
  exact ⟨rfl,
    GridCompleted.Params.implements_all_combine
      (dispatchParams quietD W e M H bank rcD count)
      (combineParams quietC W e M H bank rcC count)
      rfl rfl rfl rfl rfl rfl rfl rfl ep cap width wD wC initD initC hinitC staged runD doneD,
    GridCompleted.Params.completes _ capC width wC initC,
    GridCompleted.Params.can_complete_from_every_prefix _ capC width wC initC⟩

/-- Full-grid round-trip correctness: composing any completed dispatch run with any completed
combine run whose staged source matches the dispatch receive buffer returns every routed row
`(s, d, i, j)` to rank `s`'s original expert-sorted position.
Note: `roundTrip_correct` holds for `quietD = false` / `quietC = false` too because no read
follows `EQ` in the communication projection, so it cannot detect a missing quiet (the
missing-quiet negative remains the two-rank host-read `DataRace` in `host_read_race_separation`). -/
theorem roundTrip_correct (quietD quietC : Bool) (W e M H bank rcD rcC : Nat)
    (count : Nat → Nat → Nat) (wD wC : CellWrites) (initD initC : DistState)
    (ep : 0 < e)
    (cap : (dispatchParams quietD W e M H bank rcD count).FitsCapacity)
    (width : 0 < H)
    (staged : HeaderInput W e count initD)
    {csD fD csC fC}
    (runD : Run ((dispatchParams quietD W e M H bank rcD count).launch wD)
      (((dispatchParams quietD W e M H bank rcD count).launch wD).initial initD) csD fD)
    (doneD : Complete fD)
    (runC : Run ((combineParams quietC W e M H bank rcC count).launch wC)
      (((combineParams quietC W e M H bank rcC count).launch wC).initial initC) csC fC)
    (doneC : Complete fC)
    (handoff : Delivered.tensor (n := W) (H := H) initC "src" =
      Delivered.tensor (n := W) (H := H) fD.mem "dst")
    (s d : Fin W) (i : Nat) (hi : i < HostLayout.rows e count s d) (j : Fin H) :
    Delivered.tensor (n := W) (H := H) fC.mem "dst" s
        ((HostLayout.compact W e count).sendOffset s d + i, j) =
      Delivered.tensor (n := W) (H := H) initD "src" s
        ((HostLayout.compact W e count).sendOffset s d + i, j) :=
  GridCompleted.Params.completed_roundTrip
    (dispatchParams quietD W e M H bank rcD count)
    (combineParams quietC W e M H bank rcC count)
    rfl rfl rfl rfl rfl rfl rfl rfl ep cap width wD wC initD initC staged
    runD doneD runC doneC handoff s d i hi j

/-- Full-grid issuer-quiet ordering (`withQuiet = true`): no CTA can fire its issuer quiet
while any of its transfers remain pending, and once a CTA fires `SET`, all of its transfers
have already delivered with none left pending. -/
theorem quiet_orders_issuer (p : GridParams) (hqw : p.withQuiet = Bool.true)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (q : Delivered.Route p.W) :
    (∀ k, f.pc (Delivered.owner q) = some (.waiting (p.quietWait q) [] k) →
      (∃ o ∈ f.pending, o.owner = Delivered.owner q) →
      ¬ ∃ f', step (p.launch w) f (.agent (Delivered.owner q)) f') ∧
    (Occurrence.issued (Delivered.owner q) (p.notify q) ∈ f.history →
      (∃ a, (a, Event.complete (p.dataTx q)) ∈ f.trace) ∧
      (p.combine = Bool.false → ∃ a, (a, Event.complete (p.headerTx q)) ∈ f.trace) ∧
      (∀ o ∈ f.pending, o.owner ≠ Delivered.owner q)) :=
  ⟨fun _ atQ pend => GridCompleted.Params.quiet_blocks_while_pending p hqw w init run q atQ pend,
   fun hnot => GridCompleted.Params.quiet_drains_before_notify p hqw w init run q hnot⟩

/-- Negative example across arbitrary `W × W` grids: without issuer quiet (`withQuiet = false`),
for every route `q` there exists a reachable schedule where CTA `q` fires `SET` and reciprocal
CTA `(q.2, q.1)` completes its `EQ` wait while `dataTx q` is still pending (undelivered). -/
theorem unquiet_allows_early_signal (p : GridParams) (hnoQ : p.withQuiet = Bool.false)
    (w : CellWrites) (init : DistState) (q : Delivered.Route p.W) :
    ∃ cs f, Run (p.launch w) ((p.launch w).initial init) cs f ∧
      Occurrence.issued (Delivered.owner q) (p.notify q) ∈ f.history ∧
      Occurrence.issued (Delivered.owner (q.2, q.1)) (p.waitFor (q.2, q.1)) ∈ f.history ∧
      ∃ o ∈ f.pending, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q :=
  GridCompleted.Params.unquiet_signal_before_delivery p hnoQ w init q

/-- Physical host-read race separation on the two-rank PE0→PE1 route at global reach:
removing the issuer quiet admits a signed `DataRace` between delivery and the subsequent
host read (`HostRace.no_quiet_race`), whereas keeping the 512-caller issuer quiet yields
a race-free staged quiet history (its reachable prefix is checked in
`tests/lean/dist/Tutorial04HostRead.lean`) (`QuietRaceFree.history_no_race`). -/
theorem host_read_race_separation (d : Bool) (w : CellWrites) (init : DistState) (i : Fin 2) :
    let l := SignalBeforeDelivery.launch d w
    let p := SignalBeforeDelivery.addr 1 "dst" ((if d then 0 else 6) + i.val)
    l.reach = .global ∧ (HostReadPoint.hostLaunch w p).reach = .global ∧
    (∃ cs mid copied final, Run l (l.initial init) cs mid ∧
      mid.history.getLast? = some (.issued SignalBeforeDelivery.reader SignalBeforeDelivery.poll) ∧
      step l mid (.delivery 5) copied ∧
      step (HostReadPoint.hostLaunch w p) (HostReadPoint.attach w p copied.toMachine)
        (.agent HostReadPoint.proxy) final ∧
      DataRace (HostReadPoint.hostLaunch w p) final.history) ∧
    ¬ DataRace (HostReadPoint.hostLaunch w p) (QuietRaceFree.history d p) := by
  dsimp only
  obtain ⟨g, cs, mid, copied, final, run, last, deliv, read_, _, _, race⟩ :=
    HostRace.no_quiet_race d w init i
  exact ⟨g, rfl, ⟨cs, mid, copied, final, run, last, deliv, read_, race⟩,
    QuietRaceFree.history_no_race _ rfl d _⟩

#axiomsClean dispatch_correct
#axiomsClean combine_correct
#axiomsClean roundTrip_correct
#axiomsClean quiet_orders_issuer
#axiomsClean unquiet_allows_early_signal
#axiomsClean host_read_race_separation
#print_trust_assumptions dispatch_correct
#print_trust_assumptions combine_correct
#print_trust_assumptions roundTrip_correct
#print_trust_assumptions quiet_orders_issuer
#print_trust_assumptions unquiet_allows_early_signal
#print_trust_assumptions host_read_race_separation
end VeriTile.Bench.T04
