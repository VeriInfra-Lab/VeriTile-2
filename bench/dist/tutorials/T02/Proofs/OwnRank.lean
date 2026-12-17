import bench.dist.tutorials.T02.Dispatch
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K2 at own-rank SHMEM visibility (#1794)

A second judgment for the repaired dispatch. Only the reach changes.
The scheduler does not inspect reach, but happens-before does. We therefore
recheck race freedom from the shape of K2's accesses on every prefix. -/

/-! Changing SHMEM visibility preserves execution and the seven launch
obligations. Race freedom still needs a separate proof for the new reach. -/

namespace VeriTile.Dist.ReachTransfer
open VeriTile.Triton

variable {l : Launch P} {s f : Config P}

/-- Reach affects the interpretation of a history, not which events fire. -/
theorem fireAt (r : ShmemReach) (h : FireGroup l a u xs v vs) :
    FireGroup { l with reach := r } a u xs v vs := by
  induction h with
  | nil m => exact .nil m
  | cons access available ordered fire _ ih =>
    refine .cons access available ordered ?_ ih
    cases fire with
    | load a p m => exact .load a p m
    | store a p m value => exact .store a p m value
    | update a p m fn => exact .update a p m fn
    | fence a m => exact .fence a m
    | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
    | bump a b old read => exact .bump a b old read
    | discardAdd a p n m old read => exact .discardAdd a p n m old read
    | initiate a t sizes => exact .initiate a t sizes

theorem stepAt (r : ShmemReach) (h : step l s c f) :
    step { l with reach := r } s c f := by
  cases h with
  | segment pc code owner access success => exact .segment pc code owner access success
  | fire pc owned events => exact .fire pc owned (fireAt r events)
  | deliver out bound count ord disjoint access free =>
    exact .deliver out bound count ord disjoint access free

theorem runAt (r : ShmemReach) (h : Run l s cs f) :
    Run { l with reach := r } s cs f := by
  induction h with
  | nil m => exact .nil m
  | cons hd _ ih => exact .cons (stepAt r hd) ih

theorem restoreFault {r : ShmemReach} (h : Fault { l with reach := r } f) : Fault l f := by
  rcases h with ⟨a, cursor, pc, stuck, fault⟩ | pending
  · refine Or.inl ⟨a, cursor, pc, fun ⟨next, st⟩ => stuck ⟨next, stepAt r st⟩, ?_⟩
    cases cursor with
    | ready => trivial
    | waiting =>
      rintro ⟨owned, pre, x, post, mid, vs, es, group, blocked⟩
      exact fault ⟨owned, pre, x, post, mid, vs, es, fireAt r group, blocked⟩
  · exact Or.inr pending

theorem soundAt (r : ShmemReach) (h : SoundLaunch l) : SoundLaunch { l with reach := r } :=
  ⟨h.localNext, h.footprints, h.pidLength, h.groups,
    fun s cs f run => h.nestedPath s cs f (runAt (l := { l with reach := r }) l.reach run),
    fun s cs f run => h.uniqueThreadPath s cs f (runAt (l := { l with reach := r }) l.reach run),
    fun s cs f run => h.rosters s cs f (runAt (l := { l with reach := r }) l.reach run)⟩

#axiomsClean fireAt
/--
info: Trust assumptions used by fireAt:
  none
-/
#guard_msgs in
#print_trust_assumptions fireAt
#axiomsClean stepAt
/--
info: Trust assumptions used by stepAt:
  none
-/
#guard_msgs in
#print_trust_assumptions stepAt
#axiomsClean runAt
/--
info: Trust assumptions used by runAt:
  none
-/
#guard_msgs in
#print_trust_assumptions runAt
#axiomsClean restoreFault
/--
info: Trust assumptions used by restoreFault:
  none
-/
#guard_msgs in
#print_trust_assumptions restoreFault
#axiomsClean soundAt
/--
info: Trust assumptions used by soundAt:
  none
-/
#guard_msgs in
#print_trust_assumptions soundAt

end VeriTile.Dist.ReachTransfer

namespace VeriTile.Bench.T02.RouteB.OwnRank
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.ReachTransfer

open private run_hinv initial_hinv HInv HInv.shape HInv.once reads writes issued_shape
  delivered_shape idle_no_access no_read_write unique_writer from bench.dist.tutorials.T02.Proofs.Race

/-- Every load reads the sender's local slice. Every store is a remote
delivery and there is at most one delivery for each written cell. -/
private theorem disjoint (w : CellWrites) (s : DistState) (n width : Nat) :
    DRF { launch n width w with reach := .ownRank } s := by
  intro cs f run
  have inv := run_hinv w (initial_hinv s w) (n := n) (width := width) (runAt .global run)
  have classify : ∀ {i : Nat} {x : Occurrence} {p : Addr} {k : AccessKind} {m : Mode},
      f.history[i]? = some x → x.access p k m →
      ∃ j : Job n, (k = .load ∧ reads j width p) ∨
        (k = .store ∧ writes j width p ∧
          ∃ t, f.history[i]? = some (.delivered j.owner (transfer j.src j.dst width) t)) := by
    intro i x p k m at_i acc
    rcases HInv.shape inv x (List.mem_of_getElem? at_i) with ⟨a, rfl⟩ | ⟨j, rfl⟩ | ⟨j, t, rfl⟩
    · exact (idle_no_access a acc).elim
    · exact ⟨j, Or.inl (issued_shape j acc)⟩
    · obtain ⟨store, dst⟩ := delivered_shape j t acc
      exact ⟨j, Or.inr ⟨store, dst, t, at_i⟩⟩
  rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, write, _, _⟩
  obtain ⟨u, ⟨rfl, rx⟩ | ⟨rfl, wx, tx, dx⟩⟩ := classify hx ax <;>
    obtain ⟨v, ⟨rfl, ry⟩ | ⟨rfl, wy, ty, dy⟩⟩ := classify hy ay
  · cases write <;> contradiction
  · exact no_read_write u v ⟨rx, wy⟩
  · exact no_read_write v u ⟨ry, wx⟩
  · cases unique_writer wx wy
    exact (Nat.ne_of_lt lt) (HInv.once inv _ _ _ _ _ _ _ dx dy)

#axiomsClean disjoint
/--
info: Trust assumptions used by disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions disjoint

/-- Companion to the signed K2 row, for all ranks and widths at own-rank
visibility. As in that row, completion is existential. -/
theorem launch_implementsAll_completes (w : CellWrites) (s : DistState)
    (x : RankTensor n (Fin width × Unit)) (inputs : Inputs x s) :
    ImplementsAll { launch n width w with reach := .ownRank } s (fun f => Result x f.mem) ∧
      Completes { launch n width w with reach := .ownRank } s := by
  obtain ⟨⟨⟨sound, _, safe⟩, post⟩, cs, f, run, done_, _⟩ :=
    RouteB.launch_implementsAll_completes w s x inputs
  have drf := disjoint w s n width
  have witness := runAt .ownRank run
  exact ⟨⟨⟨soundAt .ownRank sound, drf,
    fun c g h fault => safe c g (runAt .global h) (restoreFault fault)⟩,
    fun c g h => post c g (runAt .global h)⟩, cs, f, witness, done_, drf cs f witness⟩

/-- The evaluated source still projects to precisely the repaired job launch. -/
theorem sourceLaunch_eq (n width : Nat) (w : CellWrites) :
    { sourceLaunch n width w with reach := .ownRank } =
      { launch n width w with reach := .ownRank } := by
  rw [RouteB.sourceLaunch_eq]

/-- The same judgment for the repaired host argument of the guarded quotation. -/
theorem repaired_implementsAll_completes (w : CellWrites) (s : DistState)
    (x : RankTensor n (Fin width × Unit)) (inputs : Inputs x s) :
    ImplementsAll { Dispatch.launch n width (n-1) w with reach := .ownRank } s
      (fun f => Result x f.mem) ∧
    Completes { Dispatch.launch n width (n-1) w with reach := .ownRank } s := by
  apply Dispatch.of_repaired_source w n width
    (fun _ l => ImplementsAll { l with reach := .ownRank } s (fun f => Result x f.mem) ∧
      Completes { l with reach := .ownRank } s)
  rw [sourceLaunch_eq]
  exact launch_implementsAll_completes w s x inputs

#axiomsClean launch_implementsAll_completes
/--
info: Trust assumptions used by launch_implementsAll_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions launch_implementsAll_completes
#axiomsClean sourceLaunch_eq
/--
info: Trust assumptions used by sourceLaunch_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions sourceLaunch_eq
#axiomsClean repaired_implementsAll_completes
/--
info: Trust assumptions used by repaired_implementsAll_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions repaired_implementsAll_completes

end VeriTile.Bench.T02.RouteB.OwnRank

#stmtSurfaceSubset VeriTile.Bench.T02.RouteB.OwnRank.launch_implementsAll_completes ⊆
  [VeriTile.Bench.T02.RouteB.Inputs,
   VeriTile.Bench.T02.RouteB.Job,
   VeriTile.Bench.T02.RouteB.Result,
   VeriTile.Bench.T02.RouteB.launch,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.RankTensor,
   VeriTile.Dist.ShmemReach.ownRank]
