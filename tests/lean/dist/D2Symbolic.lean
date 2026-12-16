import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadHeadline
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! D2 clients with actual rank counts, nonconstant send buffers, and a
committed grid wait by both CTAs on every rank. -/

namespace VeriTile.Tests.D2Symbolic
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.PlanLaunch
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic
open LaunchModel FixedPart PerThreadModel PerThreadHeadline

private def writer : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

variable {W : Nat}

def initial (P : Params W) : DistState :=
  ⟨W, fun q => match q.space with
    | .global r => if q.region = "in_splits" then .of .nat (P.inSplits r q.offset)
        else if q.region = "in_offset" then .of .nat (P.inOff r q.offset)
        else if q.region = "send_data" then .of .nat (100 * r + q.offset + 1)
        else .of .nat 0
    | _ => .of .nat 0, fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩⟩

def Witness (T : Nat) (hT : W ≤ T) (P : Params W) (f : Config Nat) : Prop :=
  let l := d2Launch P (perThreadComp T hT P) .global writer
  (initial P).numRanks = W ∧ D2Pre P (initial P) ∧
    (∃ cs, Run l (l.initial (initial P)) cs f) ∧ Complete f ∧
    ¬ DataRace l f.history ∧ Postcondition P (initial P) f ∧
    ∀ r : Fin W, ∀ pid : Fin 2, ∃ i < f.history.length,
      (f.history[i]? >>= Occurrence.event?) =
        some (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire))

theorem completed (T : Nat) (hT : W ≤ T) (P : Params W) :
    ∃ f, Witness T hT P f := by
  have precond : D2Pre P (initial P) := by
    refine ⟨?_, ?_, ?_⟩
    · intro r j; constructor <;> simp [ReadsNat, initial]
    · intro r j; simp [ReadsNat, initial]
    · intro r j; simp [ReadsNat, initial]
  obtain ⟨⟨-, post⟩, ⟨cs, f, run, hc, drf⟩, -, -⟩ :=
    perThread_headline T hT P .global writer _ precond
  refine ⟨f, rfl, precond, ⟨cs, run⟩, hc, drf, post cs f run hc, ?_⟩
  intro r pid
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  obtain ⟨wt, hwt, _, _, _, hw, _⟩ := arrived_of_wait_pt run (d := r) (pid := pid)
    (by rw [pe_of_none_pt inv (hc.1 _)]; exact flat_pre_le_pt r pid)
  exact ⟨wt, hwt, hw⟩

def two : Params 2 := ⟨1, Bool.false, fun _ _ => 1, fun _ j => j⟩
def three : Params 3 := ⟨1, Bool.true, fun _ _ => 2, fun _ j => 2*j⟩

/-- Sender 1 to receiver 0. Each thread is an active K11 lane. -/
theorem two_readback :
    ∃ f, Witness 2 (by decide) two f ∧ f.mem.cell (recvCell 0 1) = .of .nat 101 := by
  obtain ⟨f, hf⟩ := completed 2 (by decide) two
  exact ⟨f, hf, hf.2.2.2.2.2.1.1 0 1 (by decide) 0 (by decide)⟩

/-- Sender 2 to receiver 1. The fourth thread has no peer in the K11 round.
The last word of the receive buffer reads send offset 3 on rank 2. -/
theorem three_readback :
    ∃ f, Witness 4 (by decide) three f ∧ f.mem.cell (recvCell 1 5) = .of .nat 204 := by
  obtain ⟨f, hf⟩ := completed 4 (by decide) three
  exact ⟨f, hf, hf.2.2.2.2.2.1.1 1 2 (by decide) 1 (by decide)⟩

def four : Params 4 := ⟨2, Bool.false, fun s j => (s + j) % 3, fun s j => 3 * j + s⟩
def five : Params 5 := ⟨2, Bool.true, fun s j => 1 + (s * j) % 2, fun _ j => 2 * j⟩

/-- Four ranks with T = W, two experts and zero-row tasks. Receiver 2 reads
the second row of task 6 from send offset 10 on rank 3. -/
theorem four_readback :
    ∃ f, Witness 4 (by decide) four f ∧ f.mem.cell (recvCell 2 7) = .of .nat 311 := by
  obtain ⟨f, hf⟩ := completed 4 (by decide) four
  exact ⟨f, hf, hf.2.2.2.2.2.1.1 2 6 (by decide) 1 (by decide)⟩

/-- Five ranks, seven thread agents and two experts on the rank-in-row route.
Receiver 4 reads task 7 (peer 2, expert 1) from send offset 18 on rank 2. -/
theorem five_readback :
    ∃ f, Witness 7 (by decide) five f ∧ f.mem.cell (recvCell 4 8) = .of .nat 219 := by
  obtain ⟨f, hf⟩ := completed 7 (by decide) five
  exact ⟨f, hf, hf.2.2.2.2.2.1.1 4 7 (by decide) 0 (by decide)⟩

#axiomsClean completed
/--
info: Trust assumptions used by completed:
  none
-/
#guard_msgs in
#print_trust_assumptions completed
#axiomsClean two_readback
/--
info: Trust assumptions used by two_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions two_readback
#axiomsClean three_readback
/--
info: Trust assumptions used by three_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions three_readback
#axiomsClean four_readback
/--
info: Trust assumptions used by four_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions four_readback
#axiomsClean five_readback
/--
info: Trust assumptions used by five_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions five_readback

end VeriTile.Tests.D2Symbolic
