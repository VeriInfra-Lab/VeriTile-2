import bench.dist.tutorials.T05.Proofs.CappedGridSlices

/-! UNSIGNED (#1570). One K10 segment per capped CTA. Its event-free
grid-stride loop threads the actual structural interpreter state between
rounds. Descriptor slices are used only to describe the access sets. -/
namespace VeriTile.Bench.T05.PersistentRoles
open Capped.Persistent
open Capped (sliceReads sliceWrites sliceReads_eq sliceWrites_eq tileOf index_slice slice_lt)
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open SourceSegment (memoryView)
open private statements tileBody prologue from bench.dist.tutorials.T05.Proofs.CappedGridRun
open private prologue_registers from bench.dist.tutorials.T05.Proofs.CappedGridExecution
open private gathered gathered_eq fold_values_map from bench.dist.tutorials.T05.Proofs.SourceSegment
open private paint readSum_congr from tests.lean.dist.Tutorial05K10
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 2000000

abbrev Role (g : Geometry) := Fin g.ranks × Fin (grid g)
abbrev Coord (g : Geometry) := Coordinate g.rows g.cols
abbrev Inputs (g : Geometry) := RankTensor g.ranks (Fin (g.ranks*g.rows) × Fin g.cols)
abbrev State := FP.Structural.State (WithBot ℝ)

variable {g : Geometry}

def rounds (u : Role g) := visits u.2 (tiles g) (grid g)

def startState (u : Role g) (m : DistState) :=
  prologue g.ranks g.rows g.cols u.1 (memoryView u.1 u.2 (grid g) m)

def runRound (u : Role g) (s : State) (k : Nat) :=
  FP.Structural.run VeriTile.Interp.realAlgebra (tileBody g.ranks g.rows g.cols u.1)
    (s.setReg "tile_id" .nat [] (fun _ => k))

def execute (u : Role g) (m : DistState) :=
  FP.Structural.exec VeriTile.Interp.realAlgebra
    (ringAt "scatter" "output" g.rows g.cols u.1 g.ranks 256 128)
    (memoryView u.1 u.2 (grid g) m)

open FP.Structural in
private theorem loop (u : Role g) (k : Nat) (s : State) :
    FP.Structural.range VeriTile.Interp.realAlgebra "tile_id" k (tiles g) (grid g)
      (tileBody g.ranks g.rows g.cols u.1) s =
    (visits k (tiles g) (grid g)).foldlM (runRound u) s := by
  have pos := Nat.zero_lt_of_lt u.2.isLt
  rw [FP.Structural.range, visits, if_neg pos.ne', if_neg pos.ne']
  split
  · rw [List.foldlM_cons]
    change (runRound u s k).bind _ = (runRound u s k).bind _
    congr 1
    funext t
    exact loop u (k + grid g) t
  · rfl
termination_by tiles g - k
decreasing_by have := u.2.isLt; omega

open FP.Structural in
theorem execute_rounds (u : Role g) (m : DistState) :
    execute u m = (startState u m).bind ((rounds u).foldlM (runRound u)) := by
  obtain ⟨t,pre,hp,ht,hg⟩ := prologue_registers g u.1 u.2 m
  let b := tileBody g.ranks g.rows g.cols u.1
  let stmt := ComputeStmt.forRangeDyn "tile_id" (.ref .nat [] "pid")
    (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") b
  unfold startState
  rw [pre, Option.bind_some]
  change run VeriTile.Interp.realAlgebra (((statements g.ranks g.rows g.cols u.1).take 7) ++ [stmt])
    (memoryView u.1 u.2 (grid g) m) = _
  rw [run_append]
  change (prologue g.ranks g.rows g.cols u.1 (memoryView u.1 u.2 (grid g) m)).bind _ = _
  rw [pre]
  simp only [Option.bind_some,run]
  change (step VeriTile.Interp.realAlgebra stmt t).bind some = _
  calc
    _ = step VeriTile.Interp.realAlgebra stmt t := by
      cases step VeriTile.Interp.realAlgebra stmt t <;> rfl
    _ = _ := by
      simpa only [stmt,b,FP.Structural.step,FP.Structural.evalOp,hp,ht,hg,Option.bind_some,bind,Option.bind,rounds]
        using loop u u.2 t

/-- At *every* split, the prefix succeeds and the suffix receives precisely
the state it left, reaching the final state of the original full kernel. -/
theorem split_rounds (u : Role g) (m : DistState) (before after : List Nat)
    (cut : rounds u = before ++ after) :
    ∃ a b f, startState u m = some a ∧ before.foldlM (runRound u) a = some b ∧
      after.foldlM (runRound u) b = some f ∧ execute u m = some f := by
  obtain ⟨f,ran,_⟩ := CapExecution.live_output g u.1 u.2 m
  change execute u m = some f at ran
  have seq := ran
  rw [execute_rounds,cut] at seq
  obtain ⟨a,h,ha⟩ := Option.bind_eq_some_iff.mp seq
  rw [List.foldlM_append] at ha
  obtain ⟨b,hb,done⟩ := Option.bind_eq_some_iff.mp ha
  exact ⟨a,b,f,h,hb,done,ran⟩

/-- Include physical reads across a partial bottom tile's shard boundary. -/
def reads (u : Role g) : Set Addr :=
  {p | ∃ b : Fin (Whole.tiles g.rows g.cols),
    tileOf g.cols b ∈ rounds u ∧ p ∈ sliceReads u.1 b}

def writes (u : Role g) : Set Addr :=
  {p | ∃ i : Coord g, CapExecution.index i ∈ rounds u ∧ p = outputSlot u.1 i.1 i.2}

theorem writes_physical (u : Role g) (p : Addr) :
    p ∈ writes u ↔ ∃ b : Fin (Whole.tiles g.rows g.cols),
      tileOf g.cols b ∈ rounds u ∧ p ∈ sliceWrites u.1 b := by
  simp only [sliceWrites_eq]
  constructor
  · rintro ⟨i,mem,rfl⟩
    rw [index_slice] at mem
    exact ⟨⟨_,tileIndex_lt_grid i⟩,mem,i,rfl,rfl⟩
  · rintro ⟨b,mem,i,eq,rfl⟩
    exact ⟨i,by rw [index_slice,eq]; exact mem,rfl⟩

theorem reads_logical (u : Role g) (i : Coord g) (h : CapExecution.index i ∈ rounds u)
    (q : Fin g.ranks) : scatterSlot u.1 q i.1 i.2 ∈ reads u := by
  rw [index_slice] at h
  refine ⟨⟨_,tileIndex_lt_grid i⟩,h,?_⟩
  rw [sliceReads_eq]
  exact Aligned.logical_reads_subset _ ⟨i,q,rfl,rfl⟩

open Classical in
/-- Execute the real-algebra CTA exactly once. Reject a missing or ill-typed
logical operand before exposing any result of the structural interpreter. -/
def values (u : Role g) (m : DistState) : Option (Addr → MemCell) :=
  if ∀ i : Coord g, CapExecution.index i ∈ rounds u → (readSum m u.1 i.1 i.2).isSome then do
    let f ← execute u m
    return fun p => if p ∈ writes u then
      .of .real ((f.mem p.region p.offset).read .bf16) else finiteCell 0
  else none

open Classical in
private theorem values_eq (u : Role g) (m : DistState) :
    values u m =
      if ∀ i : Coord g, CapExecution.index i ∈ rounds u → (readSum m u.1 i.1 i.2).isSome then
        some fun p => if h : p ∈ writes u then
          finiteCell ((readSum m u.1 h.choose.1 h.choose.2).getD 0) else finiteCell 0
      else none := by
  obtain ⟨f,ran,out⟩ := CapExecution.live_output g u.1 u.2 m
  change execute u m = some f at ran
  unfold values
  split
  next h =>
    rw [ran]
    apply congrArg some
    funext p
    by_cases hp : p ∈ writes u
    · let i : Coord g := hp.choose
      obtain ⟨owned,addr⟩ := hp.choose_spec
      have present := h i owned
      cases got : gathered u.1 i m with
      | none =>
        unfold readSum at present
        change ((gathered u.1 i m).bind _).isSome at present
        rw [got] at present; contradiction
      | some xs =>
        have sumEq : readSum m u.1 i.1 i.2 = some (foldValues id xs) := by
          change (gathered u.1 i m).bind _ = _
          rw [got]; rfl
        have vals := gathered_eq _ _ xs got
        have result := out i owned
        rw [←fold_values_map,←vals] at result
        simp only [hp,ite_true,dite_true]
        change MemCell.of .real ((f.mem p.region p.offset).read .bf16) =
          finiteCell ((readSum m u.1 i.1 i.2).getD 0)
        rw [addr,sumEq]
        exact congrArg (MemCell.of .real) result
    · simp [hp]
  next => rfl

def segment (u : Role g) : Segment :=
  tileAction ⟨u.1,[u.2]⟩ (reads u) (writes u) (values u)

theorem sound (u : Role g) : (segment u).FootprintSound := by
  classical
  apply tileAction_sound
  · rintro _ ⟨i,_,rfl⟩
    exact ViewName.visible_global _ _ _ _
  intro m t agree
  have eq (i : Coord g) (hi : CapExecution.index i ∈ rounds u) :=
    readSum_congr u.1 i (fun src => agree _ (reads_logical u i hi src))
  rw [values_eq,values_eq]
  split_ifs with a b b
  · congr 1; funext p
    split_ifs with h
    · rw [eq h.choose h.choose_spec.1]
    · rfl
  · exact False.elim (b (fun i h => (eq i h) ▸ a i h))
  · exact False.elim (a (fun i h => (eq i h).symm ▸ b i h))
  · rfl

theorem segment_run (x : Inputs g) (u : Role g) (m : DistState) (placed : Placed x m) :
    ∃ f, (segment u).run m = some f ∧
      ∀ i : Coord g, CapExecution.index i ∈ rounds u →
        f.cell (outputSlot u.1 i.1 i.2) =
          finiteCell (reduceScatter (fun q _ => shapeOrder (senders q)) x u.1 i) := by
  classical
  have sum (i : Coord g) := readSum_spec x m u.1 i.1 i.2 (placed u.1 i)
  have good (i : Coord g) (_ : CapExecution.index i ∈ rounds u) :
      (readSum m u.1 i.1 i.2).isSome := by simp [sum i]
  simp only [segment,tileAction,values_eq,if_pos good,Option.map_some]
  refine ⟨_,rfl,?_⟩
  intro i hi
  have own : outputSlot u.1 i.1 i.2 ∈ writes u := ⟨i,hi,rfl⟩
  have unique : own.choose = i := (outputSlot_injective own.choose_spec.2).2.symm
  simp [paint,own,unique,sum i]

#axiomsClean execute_rounds
#axiomsClean split_rounds
#axiomsClean writes_physical
#axiomsClean sound
#axiomsClean segment_run
#print_trust_assumptions split_rounds
#print_trust_assumptions segment_run

end
end VeriTile.Bench.T05.PersistentRoles
