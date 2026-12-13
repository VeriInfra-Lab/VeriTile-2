import bench.dist.tutorials.T05.Correct
import bench.dist.tutorials.T05.Proofs.CappedGridSlices

/-! Capped K10 at the tutorial's S4 boundary. Each scheduler role projects
one active 64-column slice of a 128-column round. It runs the owning CTA
from its prologue through every persistent iteration. The projection forgets
program order between slices, so safety must survive arbitrary interleaving.
The only values exposed by a slice are its own masked outputs. -/
namespace VeriTile.Bench.T05.Capped
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open SourceSegment (memoryView)
open private gathered gathered_eq fold_values_map from bench.dist.tutorials.T05.Proofs.SourceSegment
open BF16
noncomputable section
set_option maxHeartbeats 2000000

/-- The persistent CTA that owns the selected 64-column slice. -/
def owner (rows cols sms slice : Nat) :=
  tileOf cols slice % min (((rows+255)/256)*((cols+127)/128)) sms

private theorem projection {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols))
    (sms : Nat) (cap : 0 < sms) (m : DistState) :
    ∃ f, FP.Structural.exec VeriTile.Interp.realAlgebra (ringAt "scatter" "output" rows cols r n 256 128)
        (memoryView r (owner rows cols sms pid) (Persistent.grid ⟨n,rows,cols,sms⟩) m) = some f ∧
      ∀ u : Coordinate rows cols, tileIndex u = pid →
        (f.mem "output" (u.1.val*cols+u.2.val)).read .bf16 =
          ((foldValues (fun q => (cellValue m (scatterSlot r q u.1 u.2)).getD 0) (senders r) : ℝ) : WithBot ℝ) := by
  let g : Persistent.Geometry := ⟨n,rows,cols,sms⟩
  have ok : tileOf cols pid < Persistent.tiles g := slice_lt pid
  have pos : 0 < Persistent.grid g := lt_min (Nat.zero_lt_of_lt ok) cap
  let p : Fin (Persistent.grid g) := ⟨owner rows cols sms pid, Nat.mod_lt _ pos⟩
  obtain ⟨f,ran,outputs⟩ := CapExecution.live_output g r p m
  refine ⟨f,ran,?_⟩
  intro u hu
  apply outputs u
  rw [Persistent.mem_visits pos,index_slice,hu]
  exact ⟨ok,tileOf cols pid / Persistent.grid g,(Nat.mod_add_div _ _).symm⟩

/-- At the segment boundary check that all logical inputs have finite-real
payloads. Project the actual structural result to this slice. -/
private def sourceValues (sms : Nat) {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) (m : DistState) :
    Option (Addr → MemCell) := open Classical in
  if ∀ u : Coordinate rows cols, tileIndex u = pid → (gathered r u m).isSome then do
    let f ← FP.Structural.exec VeriTile.Interp.realAlgebra (ringAt "scatter" "output" rows cols r n 256 128)
      (memoryView r (owner rows cols sms pid) (Persistent.grid ⟨n,rows,cols,sms⟩) m)
    return fun addr => if addr ∈ @writesOf n rows cols r pid then
      .of .real ((f.mem addr.region addr.offset).read .bf16) else finiteCell 0
  else none

private theorem sourceValues_eq {sms : Nat} (cap : 0 < sms) {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) (m : DistState) :
    sourceValues sms r pid m = @valuesOf n rows cols r pid m := by
  classical
  have abi (u : Coordinate rows cols) : (gathered r u m).isSome = (readSum m r u.1 u.2).isSome := by
    unfold gathered readSum
    cases (senders r).mapM (fun q => cellValue m (scatterSlot r q u.1 u.2)) <;> rfl
  obtain ⟨f,ran,outputs⟩ := projection r pid sms cap m
  unfold sourceValues valuesOf
  simp only [abi]
  split
  next h =>
    rw [ran]
    apply congrArg some
    funext p
    by_cases hp : p ∈ @writesOf n rows cols r pid
    · let u : Coordinate rows cols := hp.choose
      obtain ⟨cell,paddr⟩ := hp.choose_spec
      have present := h u cell
      cases got : gathered r u m with
      | none => rw [←abi,got] at present; contradiction
      | some xs =>
        have sumEq : readSum m r u.1 u.2 = some (foldValues id xs) := by
          change (gathered r u m).bind _ = _
          rw [got]; rfl
        have vals := gathered_eq _ _ xs got
        have out := outputs u cell
        rw [←fold_values_map,←vals] at out
        simp only [hp,ite_true,dite_true]
        change MemCell.of .real ((f.mem p.region p.offset).read .bf16) = finiteCell ((readSum m r u.1 u.2).getD 0)
        rw [paddr,sumEq]
        exact congrArg (MemCell.of .real) out
    · simp [hp]
  next => rfl

/-- K10's S4 segment executes the quoted CTA against the current rank's memory. -/
def sourceTileSeg (sms : Nat) {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) : Segment :=
  tileAction ⟨r,[pid.val+2]⟩ (sliceReads r pid) (sliceWrites r pid)
    (sourceValues sms r pid)

theorem sourceTileSeg_eq {sms : Nat} (cap : 0 < sms) {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) :
    sourceTileSeg sms r pid = Aligned.physicalTileSeg r rows cols pid := by
  have e : sourceValues sms r pid = @valuesOf n rows cols r pid := funext (sourceValues_eq cap r pid)
  unfold sourceTileSeg Aligned.physicalTileSeg encodedTileSeg tileAction
  rw [e,sliceReads_eq,sliceWrites_eq]

def sourceLaunch (sms n lanes rows cols : Nat) (w : CellWrites) : Launch Nat :=
  let l := launch Bool.true n lanes rows cols w
  {l with program := fun a => {(l.program a) with segment := fun pc =>
    match (decode n lanes rows cols a), pc with
    | some (.tile r pid),1 => sourceTileSeg sms r pid
    | _,_ => (l.program a).segment pc}}

theorem sourceLaunch_eq {sms : Nat} (cap : 0 < sms) (n lanes rows cols : Nat) (w : CellWrites) :
    sourceLaunch sms n lanes rows cols w = Aligned.physicalLaunch n lanes rows cols w := by
  let build (seg : Fin n → Fin (tiles rows cols) → Segment) : Launch Nat :=
    let l := launch Bool.true n lanes rows cols w
    {l with program := fun a => {(l.program a) with segment := fun pc =>
      match (decode n lanes rows cols a), pc with
      | some (.tile r pid),1 => seg r pid
      | _,_ => (l.program a).segment pc}}
  exact congrArg build (funext (fun r => funext (fun pid => sourceTileSeg_eq cap r pid)))

/-- Prefix safety, real S7 output and race-free completion for every
positive SMS cap at the slice granularity of this tutorial-local model. -/
theorem source_model {sms : Nat} (cap : 0 < sms) {n lanes rows cols : Nat} {w : CellWrites} {s : DistState}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} (initial : Initial x s) (fits : n ≤ lanes) :
    let l := sourceLaunch sms n lanes rows cols w
    ImplementsAll l s (fun f => Output x f.mem) ∧ Completes l s := by
  rw [sourceLaunch_eq cap]
  exact physical_model initial fits

/-- The same judgment with the decoded BF16 sender-order result under
finite inputs and exact prefix sums. No hardware progress is asserted. -/
theorem source_ordered_launch {sms : Nat} (cap : 0 < sms) {n lanes rows cols : Nat} {s : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (spin : Assumption.spin_wait_one_blocking_event) (peer : Assumption.p2p_native_atomic_supported)
    (stream : Assumption.t05_current_stream_order) (copy : Assumption.t05_host_scatter_copy)
    (initial : Initial (fun src coord => (value src coord : ℝ)) s) (fits : n ≤ lanes)
    (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun src => value src (finProdFinEquiv (r,u.1),u.2)))) :
    let l := sourceLaunch sms n lanes rows cols w
    ImplementsAll l s (fun f => Output (fun src c => (value src c : ℝ)) f.mem ∧ WordOutput word f.mem) ∧
      Completes l s := by
  rw [sourceLaunch_eq cap]
  exact physical_ordered_launch word value (.pinned spin peer stream copy) initial fits finite exactSums

#axiomsClean source_ordered_launch

#axiomsClean source_model
#axiomsClean sourceLaunch_eq
#print_trust_assumptions source_model
#print_trust_assumptions source_ordered_launch

end
end VeriTile.Bench.T05.Capped
