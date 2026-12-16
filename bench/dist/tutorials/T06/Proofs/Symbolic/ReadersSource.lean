import bench.dist.tutorials.T06.Proofs.Symbolic.Geometry
import bench.dist.tutorials.T06.Proofs.WholeGrid

/-! K13 and K14 on two nodes with any number of local ranks.
Both readers address the calling rank's two packed slices. The source
receives the node number as its ring position. -/
namespace VeriTile.Bench.T06.Symbolic.Readers
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState reader_active_or_idle)

noncomputable section
variable {L : Nat}

open private get_same get_other run_append from bench.dist.tutorials.T05.Proofs.WordLoop
set_option maxRecDepth 25000
set_option maxHeartbeats 2000000

def slot (r : Fin (2 * L)) (n : Fin 2) (size j : Nat) : Addr := ⟨.global r,"p2p",n.val*size+j⟩
def output (r : Fin (2 * L)) (j : Nat) : Addr := ⟨.global r,"output",j⟩

private def fromRaw (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) (get : RegionName → Nat → Option Word) : State (Option Word) :=
  let init : State (Option Word) := {
    init := fun region k => .mk .bf16 (get region k)
    pids := fun _ => pid
    numPids := fun _ => if tma then VeriTile.Tests.T05Pilot.Whole.tiles rows cols else 16
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (init.setReg "elems_per_rank" .int [] (fun _ => (rows*cols : Nat))).setReg "begin_idx" .int []
    (fun _ => ((node r).val : Int))

def sourceState (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) (s : DistState) : State (Option Word) :=
  fromRaw tma r rows cols pid fun region k => if region = "p2p" ∧ k < 2*(rows*cols) then
    readBF16 (s.cell ⟨.global r,region,k⟩) else none

def execute (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) (s : DistState) :=
  let k := if tma then T05.ringAt.mirror "p2p" "output" rows cols (node r).val 2 256 64
    else FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768
  interp (FPValue.partialAlgebra .bf16) k (sourceState tma r rows cols pid s)

theorem source_cell (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) (s : DistState)
    (q : Fin 2) (j : Fin (rows*cols)) :
    ((sourceState tma r rows cols pid s).read "p2p" (q.val*(rows*cols)+j)).read .bf16 =
      readBF16 (s.cell (slot r q (rows*cols) j)) := by
  let st := sourceState tma r rows cols pid s
  have noWrites (reg : RegionName) (k : Nat) : st.read reg k = st.init reg k := Std.HashMap.getD_empty
  change (st.read _ _).read .bf16 = _
  rw [noWrites]
  have lim : q.val*(rows*cols)+j.val < 2*(rows*cols) := by
    calc
      _ < (q.val+1)*(rows*cols) := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left j.isLt _
      _ ≤ _ := Nat.mul_le_mul_right _ q.isLt
  simp [st,sourceState,fromRaw,slot,FP.Structural.Cell.read,lim,State.setReg]

/-- The default TMA grid executes the actual bound 256×64 source quotation
for any valid output coordinate, including partial row and column tiles.
Only the two contributing physical inputs need be defined for this value. -/
theorem k13_output (r : Fin (2 * L)) {rows cols : Nat} (u : Coordinate rows cols) (s : DistState)
    (word : Fin 2 → Word) (placed : ∀ q, readBF16 (s.cell (slot r q (rows*cols) (offset u))) = some (word q)) :
    ∃ f, execute Bool.true r rows cols (owner Bool.true u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 = some (addWords [word (other (node r)),word (node r)]) := by
  let st := sourceState Bool.true r rows cols (owner Bool.true u) s
  let ws (q : Fin 2) (_ : Fin (2*rows) × Fin cols) := word q
  have inputs (q : Fin 2) : (st.read "p2p" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
      some (ws q (finProdFinEquiv (node r,u.1),u.2)) := by
    have h := source_cell Bool.true r rows cols (owner Bool.true u) s q (index u)
    change (st.read "p2p" _).read .bf16 = some (word q)
    rw [Nat.add_mul,Nat.mul_assoc,Nat.add_assoc]
    exact h.trans (placed q)
  obtain ⟨f,ran,value⟩ := valid_output_of_placement_from (inputRegion := "p2p") (node r) u st rfl rfl ws inputs
  refine ⟨f,ran,?_⟩
  have order (n : Fin 2) : (senders n).map (fun q => word q) = [word (other n),word n] := by
    fin_cases n <;> rfl
  exact value.trans (congrArg (fun words => some (addWords words)) (order (node r)))

/-- The flat reader uses all grid-stride tiles of the owner PID and its actual final mask. -/
theorem k14_output (r : Fin (2 * L)) {rows cols : Nat} (u : Coordinate rows cols) (s : DistState)
    (word : Fin 2 → Word) (placed : ∀ q, readBF16 (s.cell (slot r q (rows*cols) (offset u))) = some (word q)) :
    ∃ f, execute Bool.false r rows cols (owner Bool.false u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 = some (addWords [word (other (node r)),word (node r)]) := by
  let st := sourceState Bool.false r rows cols (owner Bool.false u) s
  have cell (q : Fin 2) := (source_cell Bool.false r rows cols (owner Bool.false u) s q (index u)).trans (placed q)
  exact FlatShard.flat_output st (node r) (rows*cols) (index u) rfl rfl
    (by simp [st,sourceState,fromRaw,get_same,get_other]) (by simp [st,sourceState,fromRaw,get_same]) _ _
    (by rw [Nat.mul_comm (rows*cols), Nat.add_comm (node r).val 1]; exact cell (other (node r)))
    (by rw [Nat.mul_comm (rows*cols)]; exact cell (node r))

open private M stmts start count body from bench.dist.tutorials.T06.Proofs.FlatShard in
/-- A K14 CTA beyond the tile count executes the prologue and takes
the zero-trip branch in the actual flat kernel. -/
theorem k14_idle_execute (r : Fin (2 * L)) (rows cols pid : Nat) (s : DistState)
    (hidle : (rows * cols + 32767) / 32768 ≤ pid) :
    ∃ f, execute Bool.false r rows cols pid s = some f := by
  let st := sourceState Bool.false r rows cols pid s
  let size := rows * cols
  let t := ((st.setReg "num_blocks" .int [] (fun _ => (count size : Int))).setReg
    "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  have hel : st.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) := by
    simp [st, size, sourceState, fromRaw, get_same, get_other]
  have startRun : Interp.run M (stmts.take 3) st = some t := start st size pid rfl rfl hel
  refine ⟨t, ?_⟩
  change Interp.run M (stmts.take 3 ++ [stmts[3]'(by decide)]) st = some t
  rw [run_append, startRun, Option.bind_some]
  have last : Interp.step M (stmts[3]'(by decide)) t = some t := by
    change Interp.step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") body) t = _
    have halt : ¬ (pid : Int) < (count size : Int) := by
      have : count size ≤ pid := hidle
      omega
    have done_ : Interp.rangeInt M "n" (pid : Int) (count size : Int) 16 body t = some t := by
      rw [Interp.rangeInt]; simp [halt]
    simpa [Interp.step, Interp.evalOp, t, get_same, get_other] using done_
  simp [Interp.run, last]

/-- All inputs lie in the two physical slices. A default TMA descriptor may
load padding rows that belong to the next split, so this footprint includes
both complete slices even when only one output tile is active. -/
def reads (r : Fin (2 * L)) (size : Nat) : Set Addr :=
  {p | p.space = .global r ∧ p.region = "p2p" ∧ p.offset < 2*size}

def writes (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) : Set Addr :=
  {p | ∃ u : Coordinate rows cols, owner tma u = pid ∧ p = output r (offset u)}

/-- Require a BF16 value for every owned output coordinate before committing
a segment. A reader with no owned coordinates still executes its source. -/
def readerValues (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) (s : DistState) :
    Option (Addr → MemCell) := do
  let f ← execute tma r rows cols pid s
  guard ((((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b)))).all fun u =>
    decide (owner tma u ≠ pid) || ((f.read "output" (offset u)).read .bf16).isSome)
  return fun p => bf16Payload (((f.read "output" p.offset).read .bf16).getD (FP.Value.zero .bf16))

def actor (r : Fin (2 * L)) (pid : Nat) := Agent.cta ⟨r,[pid]⟩

def segment (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) : Segment :=
  tileAction ⟨r,[pid]⟩ (reads r (rows*cols)) (writes tma r rows cols pid) (readerValues tma r rows cols pid)

theorem segment_run_eq (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) (s : DistState) :
    (segment tma r rows cols pid).run s =
      (readerValues tma r rows cols pid s).map (paintState s (writes tma r rows cols pid)) :=
  rfl

theorem readerValues_congr {tma : Bool} {r : Fin (2 * L)} {rows cols pid : Nat} {s t : DistState}
    (agree : DistState.AgreesOn (reads r (rows * cols)) s t) :
    readerValues tma r rows cols pid s = readerValues tma r rows cols pid t := by
  have same : (fun (region : RegionName) (k : Nat) =>
      if region = "p2p" ∧ k < 2*(rows*cols) then readBF16 (s.cell ⟨.global r,region,k⟩) else none) =
      (fun (region : RegionName) (k : Nat) =>
      if region = "p2p" ∧ k < 2*(rows*cols) then readBF16 (t.cell ⟨.global r,region,k⟩) else none) := by
    funext reg k
    split
    next h => rw [agree _ ⟨rfl,h⟩]
    next => rfl
  have src : sourceState tma r rows cols pid s = sourceState tma r rows cols pid t :=
    congrArg (fromRaw tma r rows cols pid) same
  simp only [readerValues, execute, src]

theorem footprint (tma : Bool) (r : Fin (2 * L)) (rows cols pid : Nat) :
    (segment tma r rows cols pid).FootprintSound := by
  apply tileAction_sound
  · intro p h; obtain ⟨u,_,rfl⟩ := h; exact ViewName.visible_global _ _ _ _
  · intro a b agree
    exact readerValues_congr agree

#axiomsClean source_cell
/--
info: Trust assumptions used by source_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions source_cell
#axiomsClean k13_output
/--
info: Trust assumptions used by k13_output:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_output
#axiomsClean k14_output
/--
info: Trust assumptions used by k14_output:
  none
-/
#guard_msgs in
#print_trust_assumptions k14_output
#axiomsClean k14_idle_execute
/--
info: Trust assumptions used by k14_idle_execute:
  none
-/
#guard_msgs in
#print_trust_assumptions k14_idle_execute
#axiomsClean segment_run_eq
/--
info: Trust assumptions used by segment_run_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_run_eq
#axiomsClean readerValues_congr
/--
info: Trust assumptions used by readerValues_congr:
  none
-/
#guard_msgs in
#print_trust_assumptions readerValues_congr
#axiomsClean footprint
/--
info: Trust assumptions used by footprint:
  none
-/
#guard_msgs in
#print_trust_assumptions footprint

end
end VeriTile.Bench.T06.Symbolic.Readers
