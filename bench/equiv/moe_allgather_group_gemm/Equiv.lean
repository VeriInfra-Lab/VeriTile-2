import VeriTile.Equiv.Judgment
import bench.tilelang.moe.allgather_group_gemm_proof.Correct
import bench.dist.moe.allgather_group_gemm.Proofs.Launch


/-! #289. Compare each rank's two outputs with the signed D6 consumer on
the same gathered input. The consumer starts after the S7 gathering boundary. -/

namespace VeriTile.Bench.TileScale.GroupGemm
open VeriTile.Equiv VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm
open VeriTile.Bench.MoeAGGroupGemm.Consumer

noncomputable section
set_option maxHeartbeats 1500000

def geometry : Shape := ⟨2, 1, 2, 1, 2, by decide, by decide⟩
def expertOf (t : Nat) := 1 - t
def rows : RankTensor geometry.w (Fin geometry.rows × Fin geometry.K) :=
  fun r i => input r.val i.2.val

def d6Launch (r : Fin 2) : Launch Unit :=
  consumerLaunch "a" "b" "Y" sortedR expertsR tiledR ntilesR
    1 1 2 1 1 2 1 2 2 1 2 1 1 1 1 r.val 2 (fun _ => Bool.false) .global (launch Bool.true Bool.false).cells

def view (r : Fin 2) := common.view (gridAgent r.val 0)

theorem routing (r : Fin 2) : RoutingTables geometry.M 1 2 2 (tbl (view r) tiledR)
    (tbl (view r) sortedR) (tbl (view r) expertsR) expertOf := by
  have ht : tbl (view r) tiledR = fun (i : Nat) => (i : Int) := by
    funext i
    rfl
  have hs : tbl (view r) sortedR = fun (i : Nat) => (i : Int) := by
    funext i
    rfl
  have he : tbl (view r) expertsR = fun (i : Nat) => 1 - (i : Int) := by
    funext i
    rfl
  rw [ht,hs,he]
  refine ⟨by decide, by intros; omega, by intros; omega, ?_, ?_⟩
  · intro pm hp i hi t _ h
    simp [expertOf] at *
    omega
  · intro t ht'
    change t < 2 at ht'
    refine ⟨(t,0), by simp [ht'], ?_⟩
    rintro ⟨p,i⟩ h
    simp at h
    exact Prod.ext (by simp; omega) (by simp; omega)

theorem gathered (r : Fin 2) :
    Gathered geometry rows r (bufOf (view r) "a" 2 1) := by
  intro row k
  change Fin 2 at row k
  have readA (i : Nat) : memVal (view r) "a" i = (input (i / 2) (i % 2) : ℝ) := by
    unfold memVal BlockState.readMemValue BlockState.readMemAs view
    rw [view_mem_plain _ _ _ (by unfold PlainRegion; decide)]
    rfl
  unfold bufOf
  rw [readA]
  fin_cases row <;> fin_cases k <;> rfl

def goalValue (r t : Fin 2) : ℝ :=
  if r.val = 0 then (if t.val = 0 then 7 else 10)
  else if t.val = 0 then 12 else 19

theorem spec_value (r t : Fin 2) :
    MoeAGGroupGemm.expected geometry rows r (wOf (view r) "b" 2 1 1)
      expertOf t 0 = goalValue r t := by
  rw [MoeAGGroupGemm.expected, gemmSum]
  rw [show Finset.range geometry.K = {0,1} by decide, Finset.sum_pair (by decide : (0:Nat) ≠ 1)]
  simp only [dif_pos (show 0 < geometry.K by decide),dif_pos (show 1 < geometry.K by decide)]
  have readB (i : Nat) : memVal (view r) "b" i = (weight r.val (i / 2) (i % 2) : ℝ) := by
    unfold memVal BlockState.readMemValue BlockState.readMemAs view
    rw [view_mem_plain _ _ _ (by unfold PlainRegion; decide)]
    fin_cases r <;> rfl
  simp only [wOf, readB]
  fin_cases r <;> fin_cases t <;>
    norm_num [allGather, rows, Fin.divNat, geometry, Shape.tokenRow, weight, input, expertOf, goalValue]

theorem d6_correct (r : Fin 2) (gsrc : Assumption.d6_fixed_allgather_gathered) :
    Completes (d6Launch r) common ∧
    ∀ cs f, Run (d6Launch r) ((d6Launch r).initial common) cs f → Complete f →
    ∀ t : Fin 2, f.mem.cell ⟨.global r.val, "Y", t.val⟩ = MemCell.of .fp16 (some (goalValue r t)) := by
  obtain ⟨_, _, _, post, _, comp⟩ := consumer_launch common r.val geometry
    "a" "b" "Y" sortedR expertsR tiledR ntilesR 1 1 1 1 2 1 2 1 1 1 1 2 2
    rows r expertOf (fun _ => Bool.false) .global (launch Bool.true Bool.false).cells
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
    ⟨by
      intro reg hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩
    (fun _ _ => rfl) rfl (routing r) (gathered r) gsrc
  refine ⟨comp, fun cs f run fin t => ?_⟩
  have cell := (post.2 cs f run fin).1 t 0 Nat.one_pos
  simpa only [Nat.mul_one, Nat.zero_mul, Nat.add_zero, ← spec_value r t, view] using cell

/-- Equal numeric observations, keeping absent or ill-typed results distinct
from the value zero. The two programs use different storage carriers. -/
def decode (cell : MemCell) : Option ℝ :=
  match cell.readAs .nat with
  | some n => some n
  | none => (cell.readAs .fp16).join

def readRank (r : Fin 2) (mem : Addr → MemCell) (t : Fin 2) :=
  decode (mem ⟨.global r.val,"Y",t.val⟩)

theorem tile_values (r : Fin 2) {f : Config Phase} (h : observe outputs f = expected) :
    readRank r f.mem.cell = fun t => some (goalValue r t) := by
  simp [observe, outputs, expected] at h
  obtain ⟨a,b,c,d,_⟩ := h
  funext t
  fin_cases r <;> fin_cases t <;>
    norm_num [readRank, decode, goalValue, a,b,c,d]

/-- All four TileScale outputs meet the D6 formula with S7 allGather.
No D6 trust assumption is used for this arithmetic comparison. -/
theorem tile_meets_spec {cs f}
    (run : Run (launch Bool.true Bool.false) ((launch Bool.true Bool.false).initial common) cs f)
    (fin : Complete f) (r t : Fin 2) :
    readRank r f.mem.cell t = some (MoeAGGroupGemm.expected geometry rows r
      (wOf (view r) "b" 2 1 1) expertOf t 0) := by
  rw [tile_values r (launch_correct.2 _ _ run fin), spec_value]

theorem d6_values (r : Fin 2) (gsrc : Assumption.d6_fixed_allgather_gathered)
    {cs f} (run : Run (d6Launch r) ((d6Launch r).initial common) cs f) (fin : Complete f) :
    readRank r f.mem.cell = fun t => some (goalValue r t) := by
  funext t
  unfold readRank
  rw [(d6_correct r gsrc).2 cs f run fin t]
  rfl

/-- Whole-output-set equivalence for either rank. D6 is the signed consumer,
so A20 remains and the reference buffer is populated at entry. -/
theorem rank_equiv (r : Fin 2) (gsrc : Assumption.d6_fixed_allgather_gathered) :
    DistEquiv (d6Launch r) (launch Bool.true Bool.false) common (readRank r) := by
  intro out
  constructor
  · rintro ⟨cs, f, run, fin, rfl⟩
    obtain ⟨ss, u, rs, done'⟩ := launch_correct.1
    exact ⟨ss, u, rs, done', (tile_values r (launch_correct.2 _ _ rs done')).trans
      (d6_values r gsrc run fin).symm⟩
  · rintro ⟨cs, f, run, fin, rfl⟩
    obtain ⟨ss, u, rs, done', _⟩ := (d6_correct r gsrc).1
    exact ⟨ss, u, rs, done', (d6_values r gsrc rs done').trans
      (tile_values r (launch_correct.2 _ _ run fin)).symm⟩

theorem missing_wait_not_equiv (gsrc : Assumption.d6_fixed_allgather_gathered) :
    ¬ DistEquiv (d6Launch 0) (launch Bool.false Bool.false) common (readRank 0) := by
  intro eqv
  obtain ⟨cs, f, run, fin, h⟩ := early_read
  obtain ⟨ss, u, rs, done', e⟩ := (eqv (readRank 0 f.mem.cell)).mpr ⟨cs, f, run, fin, rfl⟩
  have bad := congrFun (e.symm.trans (d6_values 0 gsrc rs done')) (1 : Fin 2)
  simp [observe, outputs, stale] at h
  norm_num [readRank, decode, goalValue, h.2.1] at bad

#axiomsClean tile_meets_spec
#print_trust_assumptions tile_meets_spec
#axiomsClean rank_equiv
#axiomsClean missing_wait_not_equiv
#print_trust_assumptions rank_equiv
#print_trust_assumptions missing_wait_not_equiv

end
end VeriTile.Bench.TileScale.GroupGemm
