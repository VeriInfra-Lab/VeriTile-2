import bench.dist.tutorials.T04.Contract
import bench.dist.tutorials.T04.Proofs.HostRace
import bench.dist.tutorials.T04.Proofs.QuietRaceFree
import bench.dist.tutorials.T04.Proofs.WholeCorrect
import bench.dist.tutorials.T04.Proofs.GuardedCorrect

/-! Top-level correctness theorems for Tutorial 04 (`all_to_all_kernel`, K6).

Covers both the CTA-only communication projection (`dispatch_correct`, `combine_correct`,
`roundTrip_correct`, `quiet_orders_issuer`, `unquiet_allows_early_signal`,
`host_read_race_separation`) and the single-scheduler full-grid host-return launch
(`hostReturn_dispatch_correct`, `hostReturn_combine_correct`, `hostReturn_roundTrip_correct`,
`hostReturn_unquiet_data_race`, `hostReturn_unquiet_header_race`,
`hostReturn_join_blocks_before_cta_exit`, `hostReturn_stale_join_allows_premature_host_read`)
combining all `W × W` CTAs (data + header NBI puts, fences, representative thread-0 issuer quiets,
CTA barriers, `SET`/`EQ`, rank-local GPU-scope exit release on the B3(b) `joinBookkeeping` word)
and all `W` explicit host-return observation actors (`hostActor d = .rank d.val`, acquiring
`joinBookkeeping` and reading all delivered payload + dispatch header cells in `hostReadSet`) in
one `Dist.Launch` per phase under arbitrary `reach : ShmemReach` (both strict `.ownRank` and
`.global`), with no direct `CountingEdge` HB step (the delivery-to-quiet wait enters only through
the signed M6 `QuietCompletionEdge`, #819 Decision A, and the CTA-exit-to-host-join edge enters
through `CurrentStreamOrder.sourceCompletion`, so `#print_trust_assumptions` reports
`same_rank_current_stream_order (semantic source)`):

- `hostReturn_dispatch_correct` / `hostReturn_combine_correct`:
  with `withQuiet = true`, `FitsCapacity`, `InitializedSignals`, `FreshSignals`,
  `InitializedJoinWords`, and per-rank B3(b) `same_rank_current_stream_order`, proves
  `ImplementsAll` against signed S7 `AllToAllV` (including `SoundLaunch`, `DRF` across every
  NBI delivery and every host-return read via signed M6 `QuietCompletionEdge` and B3(b)
  `CurrentStreamOrder.sourceCompletion`, and `noFault`), `Completes`, `CanCompleteFromEveryPrefix`,
  and that every completed run executes every rank's non-empty `hostReadSegment` (reporting
  `same_rank_current_stream_order (semantic source)` in `#print_trust_assumptions`).
- `hostReturn_roundTrip_correct`: composes any completed dispatch run with any completed combine
  run algebraically to restore every routed row `(s, d, i, j)` across all `W × W` routes and all
  `H` columns (does not assert `DRF` or `HB`, so it needs no B3(b) premise).
- `hostReturn_unquiet_data_race` / `hostReturn_unquiet_header_race`: on the same
  single-scheduler full-grid host-return launch with `withQuiet = false`, proves concrete
  reachable post-`EQ`/post-`hostJoin` `Fault` + stale pre-delivery cell + signed `DataRace`
  (`¬ DRF`, `¬ Safe`) persisting into a `Complete` execution, for any active payload route
  (dispatch or combine) and any dispatch split-header route (even when payload count is 0).
- `hostReturn_join_blocks_before_cta_exit` / `hostReturn_stale_join_allows_premature_host_read`:
  negative controls on the B3(b) join-bookkeeping word showing that an initialized zero join word
  blocks premature host reads before CTA exit, whereas a stale `joinWord = W` breaks `DRF` and
  `Safe` even with `withQuiet = true`.
- `dispatch_correct`, `combine_correct`, `roundTrip_correct`: CTA-only communication projection
  at `.global` reach (retained unchanged; note that because no read follows `EQ` in the CTA-only
  projection, those CTA-only theorems hold for `withQuiet = false` too, whereas the full-grid
  host-return launch above closes that exact gap).
- `wholeLaunch_dispatch_correct` / `wholeLaunch_combine_correct` (#1373): the whole lowered K6
  launch at `W = 2` (`WholeLaunch.launch`, CTA staging segments included) for admissible inputs:
  `DRF`, no `Fault`, every completed run executes each rank's host read and yields the S7 result
  relative to the staged send buffer `stage σ`, `Completes` and `CanCompleteFromEveryPrefix`.
  `SoundLaunch` is not part of these statements: the raw `agentProgram` cut reads the rank count
  in `prepare`, which `NextLocal` excludes.
- `guardedLaunch_dispatch_correct` and `guardedLaunch_combine_correct` (#1452) use the
  local cursor with a checked entry and register-only suffixes. They prove `ImplementsAll`
  (including `Safe`) against the same host-read and staged S7 results and retain both
  completion results. These additions are unsigned. -/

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

/-- Signed (K-T04.2, #156). Single-scheduler full-grid dispatch correctness with explicit per-rank
host-return observation
under arbitrary `reach : ShmemReach` (both strict `.ownRank` and `.global`, no direct
`CountingEdge` HB step — the delivery-to-quiet wait enters only through the signed M6
`QuietCompletionEdge`, and the CTA-exit-to-host-join edge enters through B3(b)
`CurrentStreamOrder.sourceCompletion`):
with `withQuiet = true`, `FitsCapacity`, `InitializedSignals`, `FreshSignals`,
`InitializedJoinWords`, per-rank B3(b) `same_rank_current_stream_order`, and `HeaderInput`,
every reachable schedule is `SoundLaunch`, `DRF` (including all host-return reads against all NBI
data and header deliveries via signed M6 `QuietCompletionEdge` and B3(b) `sourceCompletion`), and
fault-free (`noFault`); every completed run executes every rank's non-empty `hostReadSegment` and
yields the signed S7 `AllToAllV (HostLayout.compact W e count)` result; a race-free completing run
exists (`Completes`), and every reachable prefix extends to completion (`CanCompleteFromEveryPrefix`). -/
theorem hostReturn_dispatch_correct (W e M H bank roundCount : Nat)
    (count : Nat → Nat → Nat) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (cap : (dispatchParams Bool.true W e M H bank roundCount count).FitsCapacity)
    (width : 0 < H)
    (hinit : (dispatchParams Bool.true W e M H bank roundCount count).InitializedSignals init)
    (hfresh : FreshSignals (dispatchParams Bool.true W e M H bank roundCount count) init)
    (hjoin0 : InitializedJoinWords W init)
    (stream : Fin W → CurrentStreamOrder.StreamId) (launchAt readAt : Fin W → Nat)
    (orders : ∀ d : Fin W,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d)))
    (staged : HeaderInput W e count init) :
    let p := dispatchParams Bool.true W e M H bank roundCount count
    let l := hostReturnLaunch p reach w
    l.reach = reach ∧
    ImplementsAll l init (fun f =>
      (∀ d : Fin W, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (HostLayout.compact W e count)
        (Delivered.tensor (H := H) init "src")
        (HostLayout.hostPacked e M bank (Delivered.headerRead f.mem) (Delivered.tensor f.mem "dst"))) ∧
    Completes l init ∧
    CanCompleteFromEveryPrefix l init := by
  let p := dispatchParams Bool.true W e M H bank roundCount count
  refine ⟨rfl,
    HostReturnGrid.implements_all_dispatch p rfl rfl cap width reach w init hinit hfresh hjoin0
      stream launchAt readAt orders staged,
    HostReturnGrid.completes p rfl cap width reach w init hfresh hjoin0 stream launchAt readAt orders,
    HostReturnGrid.can_complete_from_every_prefix p cap width reach w init hjoin0⟩

/-- Signed (K-T04.2, #156). Single-scheduler full-grid combine correctness with explicit per-rank
host-return observation
under arbitrary `reach : ShmemReach` (both `.ownRank` and `.global`, no direct `CountingEdge` HB
step — the delivery-to-quiet wait enters only through the signed M6 `QuietCompletionEdge`, and the
CTA-exit-to-host-join edge enters through B3(b) `CurrentStreamOrder.sourceCompletion`),
given any completed dispatch run of the host-return launch. -/
theorem hostReturn_combine_correct (W e M H bank rcD rcC : Nat)
    (count : Nat → Nat → Nat) (reachD reachC : ShmemReach) (wD wC : CellWrites)
    (initD initC : DistState)
    (ep : 0 < e)
    (cap : (dispatchParams Bool.true W e M H bank rcD count).FitsCapacity)
    (width : 0 < H)
    (hinitC : (combineParams Bool.true W e M H bank rcC count).InitializedSignals initC)
    (hfreshC : FreshSignals (combineParams Bool.true W e M H bank rcC count) initC)
    (hjoin0C : InitializedJoinWords W initC)
    (streamC : Fin W → CurrentStreamOrder.StreamId) (launchAtC readAtC : Fin W → Nat)
    (ordersC : ∀ d : Fin W,
      Assumption.same_rank_current_stream_order (joinUse Bool.true d (streamC d) (launchAtC d) (readAtC d)))
    (staged : HeaderInput W e count initD)
    {csD fD}
    (runD : Run (hostReturnLaunch (dispatchParams Bool.true W e M H bank rcD count) reachD wD)
      ((hostReturnLaunch (dispatchParams Bool.true W e M H bank rcD count) reachD wD).initial initD)
      csD fD)
    (doneD : Complete fD) :
    let pC := combineParams Bool.true W e M H bank rcC count
    let lC := hostReturnLaunch pC reachC wC
    lC.reach = reachC ∧
    ImplementsAll lC initC (fun fC =>
      (∀ d : Fin W, Occurrence.segment (hostActor d) (hostReadSet pC d) ∅ ∈ fC.history) ∧
      let L := HostLayout.combine W e bank (Delivered.headerRead fD.mem)
      L = (HostLayout.compact W e count).transpose ∧
      AllToAllV L
        (HostLayout.hostPacked e M bank (Delivered.headerRead fD.mem)
          (Delivered.tensor (H := H) initC "src"))
        (Delivered.tensor (H := H) fC.mem "dst")) ∧
    Completes lC initC ∧
    CanCompleteFromEveryPrefix lC initC := by
  let pD := dispatchParams Bool.true W e M H bank rcD count
  let pC := combineParams Bool.true W e M H bank rcC count
  have capC : pC.FitsCapacity := cap
  refine ⟨rfl,
    HostReturnGrid.implements_all_combine pD pC rfl rfl rfl rfl rfl rfl rfl rfl rfl
      ep cap width reachD reachC wD wC initD initC hinitC hfreshC hjoin0C
      streamC launchAtC readAtC ordersC staged runD doneD,
    HostReturnGrid.completes pC rfl capC width reachC wC initC hfreshC hjoin0C
      streamC launchAtC readAtC ordersC,
    HostReturnGrid.can_complete_from_every_prefix pC capC width reachC wC initC hjoin0C⟩

/-- Signed (K-T04.2, #156). Single-scheduler full-grid host-return round-trip correctness (terminal
level): composing any completed dispatch
run with any completed combine run of `hostReturnLaunch` restores every routed row `(s, d, i, j)`
to rank `s`'s original expert-sorted position across all `W × W` routes and all `H` columns. -/
theorem hostReturn_roundTrip_correct (W e M H bank rcD rcC : Nat)
    (count : Nat → Nat → Nat) (reachD reachC : ShmemReach) (wD wC : CellWrites)
    (initD initC : DistState)
    (ep : 0 < e)
    (cap : (dispatchParams Bool.true W e M H bank rcD count).FitsCapacity)
    (width : 0 < H)
    (staged : HeaderInput W e count initD)
    {csD fD csC fC}
    (runD : Run (hostReturnLaunch (dispatchParams Bool.true W e M H bank rcD count) reachD wD)
      ((hostReturnLaunch (dispatchParams Bool.true W e M H bank rcD count) reachD wD).initial initD)
      csD fD)
    (doneD : Complete fD)
    (runC : Run (hostReturnLaunch (combineParams Bool.true W e M H bank rcC count) reachC wC)
      ((hostReturnLaunch (combineParams Bool.true W e M H bank rcC count) reachC wC).initial initC)
      csC fC)
    (doneC : Complete fC)
    (handoff : Delivered.tensor (n := W) (H := H) initC "src" =
      Delivered.tensor (n := W) (H := H) fD.mem "dst")
    (s d : Fin W) (i : Nat) (hi : i < HostLayout.rows e count s d) (j : Fin H) :
    Delivered.tensor (n := W) (H := H) fC.mem "dst" s
        ((HostLayout.compact W e count).sendOffset s d + i, j) =
      Delivered.tensor (n := W) (H := H) initD "src" s
        ((HostLayout.compact W e count).sendOffset s d + i, j) :=
  HostReturnGrid.completed_roundTrip
    (dispatchParams Bool.true W e M H bank rcD count)
    (combineParams Bool.true W e M H bank rcC count)
    rfl rfl rfl rfl rfl rfl rfl rfl ep cap width reachD reachC wD wC initD initC staged
    runD doneD runC doneC handoff s d i hi j

/-- Signed (K-T04.2, #156). Full-grid missing-quiet negative on any active payload route `q = (s, d)` of `hostReturnLaunch`
(`withQuiet = false`, both dispatch and combine, arbitrary `reach : ShmemReach`): dropping the
issuer quiet breaks both `DRF` and `Safe`, exposing a post-`EQ`/post-`hostJoin` `Fault` with stale
pre-delivery payload cell and a signed `DataRace` persisting in a `Complete` execution. -/
theorem hostReturn_unquiet_data_race (p : GridParams) (hnoQ : p.withQuiet = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hjoin0 : InitializedJoinWords p.W init) (q : Delivered.Route p.W) (idx : Nat)
    (hidx : idx < p.layout.count q.1 q.2 * p.H) :
    (∃ csMid mid o,
      Run (hostReturnLaunch p reach w) ((hostReturnLaunch p reach w).initial init) csMid mid ∧
      mid.pc (hostActor q.2) = some (.ready 1) ∧
      Occurrence.issued (hostActor q.2) (hostJoin p.W q.2) ∈ mid.history ∧
      o ∈ mid.pending ∧ o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧
      InFlight mid.trace (Delivered.dest Delivered.payload p.layout p.H p.dstBase q idx) ∧
      mid.mem.cell (Delivered.dest Delivered.payload p.layout p.H p.dstBase q idx) =
        init.cell (Delivered.dest Delivered.payload p.layout p.H p.dstBase q idx) ∧
      Fault (hostReturnLaunch p reach w) mid ∧
      ∃ copied raced,
        step (hostReturnLaunch p reach w) mid (.delivery o.start) copied ∧
        step (hostReturnLaunch p reach w) copied (.agent (hostActor q.2)) raced ∧
        DataRace (hostReturnLaunch p reach w) raced.history ∧
        ∃ csDone done_, Run (hostReturnLaunch p reach w) raced csDone done_ ∧
          Complete done_ ∧ DataRace (hostReturnLaunch p reach w) done_.history) ∧
    ¬ DRF (hostReturnLaunch p reach w) init ∧
    ¬ Safe (hostReturnLaunch p reach w) init :=
  HostReturnGrid.unquiet_data_race_and_fault p hnoQ cap width reach w init hjoin0 q idx hidx

/-- Signed (K-T04.2, #156). Full-grid missing-quiet negative on any dispatch split-header route `q = (s, d)` of
`hostReturnLaunch` (`withQuiet = false`, even when `layout.count s d = 0`, arbitrary `reach`):
dropping the issuer quiet breaks both `DRF` and `Safe`, exposing a post-`EQ`/post-`hostJoin`
`Fault` with stale pre-delivery header cell and a signed `DataRace` persisting in a `Complete`
execution. -/
theorem hostReturn_unquiet_header_race (p : GridParams) (hcomb : p.combine = Bool.false)
    (hnoQ : p.withQuiet = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hjoin0 : InitializedJoinWords p.W init) (q : Delivered.Route p.W)
    (idx : Nat) (hidx : idx < p.e + 1) :
    (∃ csMid mid o,
      Run (hostReturnLaunch p reach w) ((hostReturnLaunch p reach w).initial init) csMid mid ∧
      mid.pc (hostActor q.2) = some (.ready 1) ∧
      Occurrence.issued (hostActor q.2) (hostJoin p.W q.2) ∈ mid.history ∧
      o ∈ mid.pending ∧ o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧
      InFlight mid.trace (Delivered.dest Delivered.headers (Delivered.headerLayout p.W p.e) 1
        (p.bank * (p.W * p.e + p.W)) q idx) ∧
      mid.mem.cell (Delivered.dest Delivered.headers (Delivered.headerLayout p.W p.e) 1
        (p.bank * (p.W * p.e + p.W)) q idx) =
        init.cell (Delivered.dest Delivered.headers (Delivered.headerLayout p.W p.e) 1
        (p.bank * (p.W * p.e + p.W)) q idx) ∧
      Fault (hostReturnLaunch p reach w) mid ∧
      ∃ copied raced,
        step (hostReturnLaunch p reach w) mid (.delivery o.start) copied ∧
        step (hostReturnLaunch p reach w) copied (.agent (hostActor q.2)) raced ∧
        DataRace (hostReturnLaunch p reach w) raced.history ∧
        ∃ csDone done_, Run (hostReturnLaunch p reach w) raced csDone done_ ∧
          Complete done_ ∧ DataRace (hostReturnLaunch p reach w) done_.history) ∧
    ¬ DRF (hostReturnLaunch p reach w) init ∧
    ¬ Safe (hostReturnLaunch p reach w) init :=
  HostReturnGrid.unquiet_header_race_and_fault p hcomb hnoQ cap width reach w init hjoin0 q idx hidx

/-- B3(b) join-bookkeeping negative control 1: starting from `InitializedJoinWords`
(`joinWord d = 0`), `hostActor d` parks at `hostJoin p.W d` and cannot advance to
`hostReadSegment` before CTAs on rank `d` exit. -/
theorem hostReturn_join_blocks_before_cta_exit (p : GridParams) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hjoin0 : InitializedJoinWords p.W init) (d : Fin p.W) :
    ∃ s, Run (hostReturnLaunch p reach w) ((hostReturnLaunch p reach w).initial init)
        [.agent (hostActor d)] s ∧
      s.pc (hostActor d) = some (.waiting (hostJoin p.W d) [] (fun _ => 1)) ∧
      ¬ ∃ f', step (hostReturnLaunch p reach w) s (.agent (hostActor d)) f' :=
  HostReturnGrid.join_blocks_before_cta_exit p reach w init hjoin0 d

/-- B3(b) join-bookkeeping negative control 2: even with `withQuiet = true`, violating
`InitializedJoinWords` with a stale `joinWord q.2 = p.W` gives a run whose history contains
`hostActor q.2`'s `hostReadSegment` and a delivery of `dataTx q` and has a signed `DataRace`, so
`¬ DRF` and `¬ Safe`. -/
theorem hostReturn_stale_join_allows_premature_host_read (p : GridParams) (reach : ShmemReach)
    (w : CellWrites) (init : DistState) (q : Delivered.Route p.W) (idx : Nat)
    (hidx : idx < p.layout.count q.1 q.2 * p.H)
    (hstaleJoin : (init.cell (joinWord q.2)).readAs .nat = some p.W) :
    (∃ cs f,
      Run (hostReturnLaunch p reach w) ((hostReturnLaunch p reach w).initial init) cs f ∧
      f.pc (hostActor q.2) = none ∧
      Occurrence.segment (hostActor q.2) (hostReadSet p q.2) ∅ ∈ f.history ∧
      (∃ st, Occurrence.delivered (Delivered.owner q) (p.dataTx q) st ∈ f.history) ∧
      DataRace (hostReturnLaunch p reach w) f.history) ∧
    ¬ DRF (hostReturnLaunch p reach w) init ∧
    ¬ Safe (hostReturnLaunch p reach w) init :=
  HostReturnGrid.stale_join_allows_premature_host_read p reach w init q idx hidx hstaleJoin

/-- Whole lowered K6 dispatch launch at `W = 2` (#1373): for admissible inputs
(`WholeSim.Admissible`: capacity, round-count bound, two ranks, entry views with their inputs,
a writer that keeps the rank count) with `InitializedSignals`, `FreshSignals`,
`InitializedJoinWords` and per-rank B3(b) `same_rank_current_stream_order`, the launch with
its CTA staging segments is `DRF` and fault free; every completed run executes each rank's
host read and yields S7 `AllToAllV (compact 2 1 count)` from the staged send buffer
`stage σ`; a race-free completing run exists and every reachable prefix extends to completion. -/
theorem wholeLaunch_dispatch_correct (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (reach : ShmemReach) (w : CellWrites) (σ : DistState)
    (adm : WholeSim.Admissible Bool.false bank roundCount count σ w)
    (hinit : (WholeInit.proj Bool.false bank roundCount count).InitializedSignals σ)
    (hfresh : FreshSignals (WholeInit.proj Bool.false bank roundCount count) σ)
    (hjoin0 : InitializedJoinWords 2 σ)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d))) :
    let p := WholeInit.proj Bool.false bank roundCount count
    let l := WholeLaunch.launch p reach w
    DRF l σ ∧ (∀ cs f, Run l (l.initial σ) cs f → ¬ Fault l f) ∧
    (∀ cs f, Run l (l.initial σ) cs f → Complete f →
      (∀ d : Fin 2, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (HostLayout.compact 2 1 count)
        (Delivered.tensor (H := 128) (WholeInit.stage Bool.false bank count σ) "src")
        (HostLayout.hostPacked 1 4 bank (Delivered.headerRead f.mem) (Delivered.tensor f.mem "dst"))) ∧
    Completes l σ ∧ CanCompleteFromEveryPrefix l σ :=
  ⟨WholeCorrect.whole_drf adm reach hfresh hjoin0 stream launchAt readAt orders,
   WholeCorrect.whole_no_fault adm reach hinit hfresh hjoin0,
   fun _ _ run done => WholeCorrect.whole_dispatch_spec adm reach run done,
   WholeCorrect.whole_completes adm reach hfresh hjoin0 stream launchAt readAt orders,
   WholeCorrect.whole_can_complete adm reach hjoin0⟩

/-- Whole lowered K6 combine launch at `W = 2` (#1373): for admissible inputs with
`InitializedSignals`, `FreshSignals`, `InitializedJoinWords` and per-rank B3(b)
`same_rank_current_stream_order`, the combine launch with its CTA staging segments is `DRF`
and fault free; given any completed run of the whole dispatch launch, every completed combine
run executes each rank's host read and yields the transposed S7 result read from the
dispatch's delivered headers, from the combine's staged send buffer; a race-free completing
run exists and every reachable prefix extends to completion. -/
theorem wholeLaunch_combine_correct (bank rcD rcC : Nat) (count : Nat → Nat → Nat)
    (reachD reachC : ShmemReach) (wD wC : CellWrites) (σD σC : DistState)
    (admD : WholeSim.Admissible Bool.false bank rcD count σD wD)
    (admC : WholeSim.Admissible Bool.true bank rcC count σC wC)
    (hinit : (WholeInit.proj Bool.true bank rcC count).InitializedSignals σC)
    (hfresh : FreshSignals (WholeInit.proj Bool.true bank rcC count) σC)
    (hjoin0 : InitializedJoinWords 2 σC)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (joinUse Bool.true d (stream d) (launchAt d) (readAt d)))
    {csD : List Choice} {fD : Config WholeLaunch.PC}
    (runD : Run (WholeLaunch.launch (WholeInit.proj Bool.false bank rcD count) reachD wD)
      ((WholeLaunch.launch (WholeInit.proj Bool.false bank rcD count) reachD wD).initial σD) csD fD)
    (doneD : Complete fD) :
    let p := WholeInit.proj Bool.true bank rcC count
    let l := WholeLaunch.launch p reachC wC
    DRF l σC ∧ (∀ cs f, Run l (l.initial σC) cs f → ¬ Fault l f) ∧
    (∀ cs f, Run l (l.initial σC) cs f → Complete f →
      (∀ d : Fin 2, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      let L := HostLayout.combine 2 1 bank (Delivered.headerRead fD.mem)
      L = (HostLayout.compact 2 1 count).transpose ∧
      AllToAllV L
        (HostLayout.hostPacked 1 4 bank (Delivered.headerRead fD.mem)
          (Delivered.tensor (H := 128) (WholeInit.stage Bool.true bank count σC) "src"))
        (Delivered.tensor (H := 128) f.mem "dst")) ∧
    Completes l σC ∧ CanCompleteFromEveryPrefix l σC :=
  ⟨WholeCorrect.whole_drf admC reachC hfresh hjoin0 stream launchAt readAt orders,
   WholeCorrect.whole_no_fault admC reachC hinit hfresh hjoin0,
   fun _ _ run done => WholeCorrect.whole_combine_spec admD admC reachD reachC runD doneD run done,
   WholeCorrect.whole_completes admC reachC hfresh hjoin0 stream launchAt readAt orders,
   WholeCorrect.whole_can_complete admC reachC hjoin0⟩

#axiomsClean dispatch_correct
#axiomsClean combine_correct
#axiomsClean roundTrip_correct
#axiomsClean quiet_orders_issuer
#axiomsClean unquiet_allows_early_signal
#axiomsClean host_read_race_separation
#axiomsClean hostReturn_dispatch_correct
#axiomsClean hostReturn_combine_correct
#axiomsClean hostReturn_roundTrip_correct
#axiomsClean hostReturn_unquiet_data_race
#axiomsClean hostReturn_unquiet_header_race
#axiomsClean hostReturn_join_blocks_before_cta_exit
#axiomsClean hostReturn_stale_join_allows_premature_host_read
#print_trust_assumptions dispatch_correct
#print_trust_assumptions combine_correct
#print_trust_assumptions roundTrip_correct
#print_trust_assumptions quiet_orders_issuer
#print_trust_assumptions unquiet_allows_early_signal
#print_trust_assumptions host_read_race_separation
#print_trust_assumptions hostReturn_dispatch_correct
#print_trust_assumptions hostReturn_combine_correct
#print_trust_assumptions hostReturn_roundTrip_correct
#print_trust_assumptions hostReturn_unquiet_data_race
#print_trust_assumptions hostReturn_unquiet_header_race
#print_trust_assumptions hostReturn_join_blocks_before_cta_exit
#print_trust_assumptions hostReturn_stale_join_allows_premature_host_read
#axiomsClean wholeLaunch_dispatch_correct
#axiomsClean wholeLaunch_combine_correct
#print_trust_assumptions wholeLaunch_dispatch_correct
#print_trust_assumptions wholeLaunch_combine_correct

/-- UNSIGNED. Guarded K6 dispatch implements S7 for the staged source,
executes both host observations on completion, and can complete from every prefix. -/
theorem guardedLaunch_dispatch_correct (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (reach : ShmemReach) (w : CellWrites) (σ : DistState)
    (adm : WholeSim.Admissible Bool.false bank roundCount count σ w)
    (hinit : (WholeInit.proj Bool.false bank roundCount count).InitializedSignals σ)
    (hfresh : FreshSignals (WholeInit.proj Bool.false bank roundCount count) σ)
    (hjoin0 : InitializedJoinWords 2 σ)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d))) :
    let p := WholeInit.proj Bool.false bank roundCount count
    let l := WholeLaunch.guardedLaunch Bool.false bank roundCount count reach w
    ImplementsAll l σ (fun f =>
      (∀ d : Fin 2, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (HostLayout.compact 2 1 count)
        (Delivered.tensor (H := 128) (WholeInit.stage Bool.false bank count σ) "src")
        (HostLayout.hostPacked 1 4 bank (Delivered.headerRead f.mem) (Delivered.tensor f.mem "dst"))) ∧
    Completes l σ ∧ CanCompleteFromEveryPrefix l σ := by
  have safe := WholeLaunch.guarded_safe adm reach hinit hfresh hjoin0 stream launchAt readAt orders
  refine ⟨⟨safe, ?_⟩, WholeLaunch.guarded_completes adm reach hjoin0 safe,
    WholeLaunch.guarded_can_complete adm reach hjoin0⟩
  intro cs f run done
  exact WholeCorrect.whole_dispatch_spec adm reach ((WholeLaunch.guarded_matched reach adm).mp run) done

/-- UNSIGNED. Given any completed guarded dispatch, the guarded combine implements
the transposed S7 relation using its delivered header and the staged combine source. -/
theorem guardedLaunch_combine_correct (bank rcD rcC : Nat) (count : Nat → Nat → Nat)
    (reachD reachC : ShmemReach) (wD wC : CellWrites) (σD σC : DistState)
    (admD : WholeSim.Admissible Bool.false bank rcD count σD wD)
    (admC : WholeSim.Admissible Bool.true bank rcC count σC wC)
    (hinit : (WholeInit.proj Bool.true bank rcC count).InitializedSignals σC)
    (hfresh : FreshSignals (WholeInit.proj Bool.true bank rcC count) σC)
    (hjoin0 : InitializedJoinWords 2 σC)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (joinUse Bool.true d (stream d) (launchAt d) (readAt d)))
    {csD : List Choice} {fD : Config WholeLaunch.PC}
    (runD : Run (WholeLaunch.guardedLaunch Bool.false bank rcD count reachD wD)
      ((WholeLaunch.guardedLaunch Bool.false bank rcD count reachD wD).initial σD) csD fD)
    (doneD : Complete fD) :
    let p := WholeInit.proj Bool.true bank rcC count
    let l := WholeLaunch.guardedLaunch Bool.true bank rcC count reachC wC
    ImplementsAll l σC (fun f =>
      (∀ d : Fin 2, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      let L := HostLayout.combine 2 1 bank (Delivered.headerRead fD.mem)
      L = (HostLayout.compact 2 1 count).transpose ∧
      AllToAllV L
        (HostLayout.hostPacked 1 4 bank (Delivered.headerRead fD.mem)
          (Delivered.tensor (H := 128) (WholeInit.stage Bool.true bank count σC) "src"))
        (Delivered.tensor (H := 128) f.mem "dst")) ∧
    Completes l σC ∧ CanCompleteFromEveryPrefix l σC := by
  have safe := WholeLaunch.guarded_safe admC reachC hinit hfresh hjoin0 stream launchAt readAt orders
  refine ⟨⟨safe, ?_⟩, WholeLaunch.guarded_completes admC reachC hjoin0 safe,
    WholeLaunch.guarded_can_complete admC reachC hjoin0⟩
  intro cs f run done
  exact WholeCorrect.whole_combine_spec admD admC reachD reachC
    ((WholeLaunch.guarded_matched reachD admD).mp runD) doneD
    ((WholeLaunch.guarded_matched reachC admC).mp run) done

#axiomsClean guardedLaunch_dispatch_correct
#axiomsClean guardedLaunch_combine_correct
#print_trust_assumptions guardedLaunch_dispatch_correct
#print_trust_assumptions guardedLaunch_combine_correct
end VeriTile.Bench.T04

#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_dispatch_correct ⊆
  [VeriTile.Bench.T04.Delivered.headerRead, VeriTile.Bench.T04.Delivered.tensor,
   VeriTile.Bench.T04.FreshSignals, VeriTile.Bench.T04.GridCompleted.Params.FitsCapacity,
   VeriTile.Bench.T04.GridCompleted.Params.InitializedSignals, VeriTile.Bench.T04.GridParams,
   VeriTile.Bench.T04.HeaderInput, VeriTile.Bench.T04.HostLayout.compact,
   VeriTile.Bench.T04.HostLayout.hostPacked, VeriTile.Bench.T04.InitializedJoinWords,
   VeriTile.Bench.T04.dispatchParams, VeriTile.Bench.T04.hostActor, VeriTile.Bench.T04.hostReadSet,
   VeriTile.Bench.T04.hostReturnLaunch, VeriTile.Bench.T04.joinUse, VeriTile.Dist.Addr,
   VeriTile.Dist.AllToAllV, VeriTile.Dist.Assumption.same_rank_current_stream_order,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.CurrentStreamOrder.StreamId,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.reach, VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.segment, VeriTile.Dist.ShmemReach,
   VeriTile.Triton.Region.mk, VeriTile.Triton.TileDType.real]

#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_combine_correct ⊆
  [VeriTile.Bench.T04.Delivered.headerRead, VeriTile.Bench.T04.Delivered.tensor,
   VeriTile.Bench.T04.FreshSignals, VeriTile.Bench.T04.GridCompleted.Params.FitsCapacity,
   VeriTile.Bench.T04.GridCompleted.Params.InitializedSignals, VeriTile.Bench.T04.GridParams,
   VeriTile.Bench.T04.HeaderInput, VeriTile.Bench.T04.HostLayout.combine,
   VeriTile.Bench.T04.HostLayout.compact, VeriTile.Bench.T04.HostLayout.hostPacked,
   VeriTile.Bench.T04.InitializedJoinWords, VeriTile.Bench.T04.combineParams,
   VeriTile.Bench.T04.dispatchParams, VeriTile.Bench.T04.hostActor, VeriTile.Bench.T04.hostReadSet,
   VeriTile.Bench.T04.hostReturnLaunch, VeriTile.Bench.T04.joinUse, VeriTile.Dist.Addr,
   VeriTile.Dist.AllToAllLayout, VeriTile.Dist.AllToAllLayout.transpose, VeriTile.Dist.AllToAllV,
   VeriTile.Dist.Assumption.same_rank_current_stream_order,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Complete,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.CurrentStreamOrder.StreamId, VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial, VeriTile.Dist.Launch.reach,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.segment, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.Region.mk, VeriTile.Triton.TileDType.real]

#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_roundTrip_correct ⊆
  [VeriTile.Bench.T04.Delivered.tensor, VeriTile.Bench.T04.GridCompleted.Params.FitsCapacity,
   VeriTile.Bench.T04.HeaderInput, VeriTile.Bench.T04.HostLayout.compact,
   VeriTile.Bench.T04.HostLayout.rows, VeriTile.Bench.T04.combineParams,
   VeriTile.Bench.T04.dispatchParams, VeriTile.Bench.T04.hostReturnLaunch,
   VeriTile.Dist.AllToAllLayout.sendOffset, VeriTile.Dist.CellWrites, VeriTile.Dist.Complete,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.RankTensor,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Triton.Region.mk,
   VeriTile.Triton.TileDType.real]

#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_unquiet_data_race ⊆
  [VeriTile.Bench.T04.Delivered.Route, VeriTile.Bench.T04.Delivered.dest,
   VeriTile.Bench.T04.Delivered.owner, VeriTile.Bench.T04.Delivered.payload,
   VeriTile.Bench.T04.GridCompleted.Params.FitsCapacity, VeriTile.Bench.T04.GridCompleted.Params.H,
   VeriTile.Bench.T04.GridCompleted.Params.W, VeriTile.Bench.T04.GridCompleted.Params.dataTx,
   VeriTile.Bench.T04.GridCompleted.Params.dstBase, VeriTile.Bench.T04.GridCompleted.Params.layout,
   VeriTile.Bench.T04.GridCompleted.Params.withQuiet, VeriTile.Bench.T04.GridParams,
   VeriTile.Bench.T04.InitializedJoinWords, VeriTile.Bench.T04.hostActor,
   VeriTile.Bench.T04.hostJoin, VeriTile.Bench.T04.hostReturnLaunch, VeriTile.Dist.Agent,
   VeriTile.Dist.AllToAllLayout.count, VeriTile.Dist.CellWrites, VeriTile.Dist.Choice.agent,
   VeriTile.Dist.Choice.delivery, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.pc, VeriTile.Dist.Config.toMachine, VeriTile.Dist.Cursor,
   VeriTile.Dist.Cursor.ready, VeriTile.Dist.DRF, VeriTile.Dist.DataRace, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.Fault, VeriTile.Dist.InFlight,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Machine.pending, VeriTile.Dist.Machine.trace, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.issued, VeriTile.Dist.Outstanding, VeriTile.Dist.Outstanding.owner,
   VeriTile.Dist.Outstanding.start, VeriTile.Dist.Outstanding.transfer, VeriTile.Dist.Run,
   VeriTile.Dist.Safe, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Dist.Transfer,
   VeriTile.Dist.step, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_unquiet_header_race ⊆
  [VeriTile.Bench.T04.Delivered.Route, VeriTile.Bench.T04.Delivered.dest,
   VeriTile.Bench.T04.Delivered.headerLayout, VeriTile.Bench.T04.Delivered.headers,
   VeriTile.Bench.T04.Delivered.owner, VeriTile.Bench.T04.GridCompleted.Params.FitsCapacity,
   VeriTile.Bench.T04.GridCompleted.Params.H, VeriTile.Bench.T04.GridCompleted.Params.W,
   VeriTile.Bench.T04.GridCompleted.Params.bank, VeriTile.Bench.T04.GridCompleted.Params.combine,
   VeriTile.Bench.T04.GridCompleted.Params.e, VeriTile.Bench.T04.GridCompleted.Params.headerTx,
   VeriTile.Bench.T04.GridCompleted.Params.withQuiet, VeriTile.Bench.T04.GridParams,
   VeriTile.Bench.T04.InitializedJoinWords, VeriTile.Bench.T04.hostActor,
   VeriTile.Bench.T04.hostJoin, VeriTile.Bench.T04.hostReturnLaunch, VeriTile.Dist.Agent,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Choice.agent, VeriTile.Dist.Choice.delivery,
   VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.Config.pc,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.Cursor, VeriTile.Dist.Cursor.ready,
   VeriTile.Dist.DRF, VeriTile.Dist.DataRace, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.Fault, VeriTile.Dist.InFlight,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Machine.pending, VeriTile.Dist.Machine.trace, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.issued, VeriTile.Dist.Outstanding, VeriTile.Dist.Outstanding.owner,
   VeriTile.Dist.Outstanding.start, VeriTile.Dist.Outstanding.transfer, VeriTile.Dist.Run,
   VeriTile.Dist.Safe, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Dist.Transfer,
   VeriTile.Dist.step, VeriTile.Triton.MemCell]
