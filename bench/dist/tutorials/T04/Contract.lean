import bench.dist.tutorials.T04.Proofs.GridCompleted
import bench.dist.tutorials.T04.Proofs.HostReturnGrid

/-! Public contract surface for Tutorial 04 (`all_to_all_kernel`, K6) variable-length
all-to-all across arbitrary `W × W` grids.

Exposes:
- The parameterized communication-projection launch (`GridParams`, `Params.launch`) and the
  single-scheduler full-grid host-return launch (`hostReturnLaunch`, combining all `W × W`
  repaired K6 CTAs and all `W` per-rank host-return reader actors `hostActor d = .rank d.val`
  with non-empty read footprint `hostReadSet` under arbitrary `reach : ShmemReach`, including
  strict `.ownRank` and `.global`).
- Capacity, signal, and B3(b) join-bookkeeping preconditions (`FitsCapacity`,
  `InitializedSignals`, `FreshSignals`, `InitializedJoinWords`, `joinWord`, `joinBookkeeping`,
  `joinUse`).
- The source-staged split-header invariant (`HeaderInput`).
- Direct source-correspondence theorems connecting `Params.dataTx`, `Params.headerTx`,
  `Params.notify`, `Params.waitFor`, and `Params.putsThreshold` to the compiled repaired BF16 K6
  quotations in `Kernels.lean`. -/

namespace VeriTile.Bench.T04
open VeriTile.Dist

abbrev GridParams := GridCompleted.Params
abbrev HeaderInput := Delivered.HeaderInput
abbrev FitsCapacity := GridCompleted.Params.FitsCapacity
abbrev InitializedSignals := GridCompleted.Params.InitializedSignals
abbrev FreshSignals := HostReturnGrid.FreshSignals
abbrev InitializedJoinWords := HostReturnGrid.InitializedJoinWords
abbrev joinWord := @HostReturnGrid.joinWord
abbrev joinBookkeeping := HostReturnGrid.joinBookkeeping
abbrev joinUse := @HostReturnGrid.joinUse
abbrev hostReturnLaunch := HostReturnGrid.launch
abbrev hostActor := @HostReturnGrid.hostActor
abbrev hostJoin := HostReturnGrid.hostJoin
abbrev hostReadSet := HostReturnGrid.hostReadSet

/-- Dispatch parameters for a `W`-rank grid with `e` experts per rank, slot capacity `M`,
payload width `H`, buffer half `bank`, round signal `roundCount`, and per-rank expert counts. -/
abbrev dispatchParams (withQuiet : Bool) (W e M H bank roundCount : Nat)
    (count : Nat → Nat → Nat) : GridParams :=
  ⟨Bool.false, withQuiet, W, e, M, H, bank, roundCount, count⟩

/-- Combine parameters matching `dispatchParams` on the same `W`-rank grid and buffer half. -/
abbrev combineParams (withQuiet : Bool) (W e M H bank roundCount : Nat)
    (count : Nat → Nat → Nat) : GridParams :=
  ⟨Bool.true, withQuiet, W, e, M, H, bank, roundCount, count⟩

/-- Every dispatch data put of the full-grid launch matches the compiled repaired BF16
quotation lowered through `RoutedLaunch.issuedPut`. -/
theorem dispatch_put_from_source (withQuiet : Bool) (W e M H BM BN bank roundCount : Nat)
    (count : Nat → Nat → Nat) (q : Delivered.Route W) :
    RoutedLaunch.issuedPut Bool.false Bool.false W e M H BM BN bank q.1 q.2
      (HostLayout.before (count q.1.val)) (fun _ => 0) =
      some ((dispatchParams withQuiet W e M H bank roundCount count).dataTx q) :=
  GridCompleted.Params.dispatch_dataTx_from_source
    (dispatchParams withQuiet W e M H bank roundCount count) BM BN q rfl

/-- Every combine data put of the full-grid launch (for `0 < e`) matches the compiled repaired
BF16 quotation lowered through `RoutedLaunch.issuedPut`. -/
theorem combine_put_from_source (withQuiet : Bool) (W e M H BM BN bank roundCount : Nat)
    (count : Nat → Nat → Nat) (q : Delivered.Route W) (ep : 0 < e) :
    RoutedLaunch.issuedPut Bool.true Bool.false W e M H BM BN bank q.1 q.2
      (fun k => if k ≤ q.2.val * e then 0 else HostLayout.rows e count q.2.val q.1.val)
      (fun k => HostLayout.before (count k) (q.1.val * e)) =
      some ((combineParams withQuiet W e M H bank roundCount count).dataTx q) :=
  GridCompleted.Params.combine_dataTx_from_source
    (combineParams withQuiet W e M H bank roundCount count) BM BN q rfl ep

/-- Every dispatch split-header put matches the compiled repaired BF16 quotation. -/
theorem header_put_from_source (withQuiet : Bool) (W e M H BM BN bank roundCount : Nat)
    (count : Nat → Nat → Nat) (q : Delivered.Route W) (f g : Nat → Nat) :
    RoutedLaunch.issuedPut Bool.false Bool.true W e M H BM BN bank q.1 q.2 f g =
      some ((dispatchParams withQuiet W e M H bank roundCount count).headerTx q) :=
  GridCompleted.Params.headerTx_from_source
    (dispatchParams withQuiet W e M H bank roundCount count) BM BN q f g

/-- Every route's `SET`/`EQ` pair and issuer-quiet threshold match the compiled repaired b1
body at the checked host-width geometry (`e = 1, M = 4, H = 128, BM = 16, BN = 128`). -/
theorem signals_and_threshold_from_source (p : GridParams) (q : Delivered.Route p.W)
    (bound : p.roundCount < 2 ^ 64) :
    GridSignals.lowered p.combine q.1 q.2 p.bank p.roundCount = some (p.notify q, p.waitFor q) ∧
    (GridSignals.repaired p.combine p.W).putsBeforeQuiet = p.putsThreshold :=
  GridCompleted.Params.signals_from_source p q bound

#axiomsClean dispatch_put_from_source
#axiomsClean combine_put_from_source
#axiomsClean header_put_from_source
#axiomsClean signals_and_threshold_from_source
#print_trust_assumptions dispatch_put_from_source
#print_trust_assumptions signals_and_threshold_from_source
end VeriTile.Bench.T04
