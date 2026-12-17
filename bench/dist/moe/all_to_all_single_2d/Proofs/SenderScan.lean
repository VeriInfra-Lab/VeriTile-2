import bench.dist.moe.all_to_all_single_2d.Proofs.SenderPick
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderAccumulate

/-! #1472. The compiled D1 split scan accumulates the first k splits
up to and including each lane. A bound on the sender total suffices
for all i32 narrowings in this scan. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

variable {p : Params} {s : Fin p.W} {sms pid : Nat} {st : BlockState}

def scanCode (W : Nat) : List Stmt :=
  [.assign .int [] "vt_sum_value0" (pickOp W),
   .assign .int [W] "input_splits_cumsum" (sumOp W)]

def scanned (p : Params) (s : Fin p.W) (k : Nat) (d : Fin p.W) : Nat :=
  prefixSum (fun a => if ha : a < p.W then p.count s ⟨a, ha⟩ else 0) (min k (d.val + 1))

structure Scanning (p : Params) (s : Fin p.W) (sms pid k : Nat) (st : BlockState) : Prop where
  pidReg : st.regs .nat [] "pid" = some (Tile.scalar pid)
  npidReg : st.regs .nat [] "npid" = some (Tile.scalar sms)
  input : st.regs .int [p.W] "vt_sum_input0" = some (Tile.vec (fun d => (p.count s d : Int)))
  offsets : st.regs .nat [p.W] "vt_sum_offsets0" = some (Tile.vec (fun d => d.val))
  sums : st.regs .int [p.W] "input_splits_cumsum" =
    some (Tile.vec (fun d => (scanned p s k d : Int)))

theorem scanned_done (p : Params) (s d : Fin p.W) :
    scanned p s p.W d = p.sendOffset s d + p.count s d := by
  unfold scanned Params.sendOffset
  rw [min_eq_right d.isLt, prefixSum_succ, dif_pos d.isLt]

private theorem scanned_next (p : Params) (s j d : Fin p.W) :
    scanned p s (j.val + 1) d =
      scanned p s j.val d + if j.val ≤ d.val then p.count s j else 0 := by
  unfold scanned
  by_cases le : j.val ≤ d.val
  · rw [min_eq_left (by omega), min_eq_left (by omega), prefixSum_succ, dif_pos j.isLt, if_pos le]
  · rw [min_eq_right (by omega), min_eq_right (by omega), if_neg le]
    simp

private theorem scan_one (j : Fin p.W) (fit : p.totalSend s < 2^31)
    (inv : Scanning p s sms pid j.val st) :
    ∃ out, stepStmts (scanCode p.W) (st.setReg "vt_sum_lane0" .nat [] (Tile.scalar j.val)) =
      some out ∧ Scanning p s sms pid (j.val + 1) out := by
  let a := st.setReg "vt_sum_lane0" .nat [] (Tile.scalar j.val)
  let b := a.setReg "vt_sum_value0" .int [] (Tile.scalar (p.count s j : Int))
  have pick := pick_value (s := a) j (p.count s)
    (by simpa [a,BlockState.setReg] using inv.input)
    (by simpa [a,BlockState.setReg] using inv.offsets)
    (by simp [a,BlockState.setReg])
  have safe (d : Fin p.W) : scanned p s j.val d + p.count s j < 2^31 := by
    have le : scanned p s j.val d ≤ p.sendOffset s j :=
      prefixSum_mono _ (min_le_left _ _)
    exact lt_of_le_of_lt (Nat.add_le_add_right le _)
      (lt_of_le_of_lt (p.sendOffset_add_le_totalSend s j) fit)
  have add := sum_value (st := b) j (scanned p s j.val) (p.count s j) safe
    (by simpa [b,a,BlockState.setReg] using inv.sums)
    (by simpa [b,a,BlockState.setReg] using inv.offsets)
    (by simp [b,a,BlockState.setReg]) (by simp [b,BlockState.setReg])
  simp_rw [← scanned_next] at add
  let c := b.setReg "input_splits_cumsum" .int [p.W]
    (Tile.vec (fun d => (scanned p s (j.val + 1) d : Int)))
  refine ⟨c, ?_, ?_⟩
  · have first : stepStmt (.assign .int [] "vt_sum_value0" (pickOp p.W)) a = some b := by
      rw [stepStmt, pick]; rfl
    have second : stepStmt (.assign .int [p.W] "input_splits_cumsum" (sumOp p.W)) b = some c := by
      rw [stepStmt, add]; rfl
    change stepStmts (scanCode p.W) a = some c
    simp only [scanCode, stepStmts, first, second]
  · constructor <;> simp [c,b,a,BlockState.setReg,inv.pidReg,inv.npidReg,inv.input,inv.offsets]

theorem finish_scan {st : BlockState} {k : Nat} (hk : k ≤ p.W) (fit : p.totalSend s < 2^31)
    (inv : Scanning p s sms pid k st) :
    ∃ out, stepForRangeAux "vt_sum_lane0" k p.W 1 (scanCode p.W) st = some out ∧
      Scanning p s sms pid p.W out := by
  rw [stepForRangeAux, if_neg (by decide)]
  split
  · rename_i lt
    obtain ⟨mid,step,next⟩ := scan_one ⟨k,lt⟩ fit inv
    obtain ⟨out,rest,done⟩ := finish_scan (k := k + 1) lt fit next
    refine ⟨out, ?_, done⟩
    simp only [step]
    exact rest
  · have eq : k = p.W := by omega
    exact ⟨st,rfl,eq ▸ inv⟩
termination_by p.W - k
decreasing_by omega


#axiomsClean scanned_done
/--
info: Trust assumptions used by scanned_done:
  none
-/
#guard_msgs in
#print_trust_assumptions scanned_done

#axiomsClean scanned_next
/--
info: Trust assumptions used by scanned_next:
  none
-/
#guard_msgs in
#print_trust_assumptions scanned_next

#axiomsClean scan_one
/--
info: Trust assumptions used by scan_one:
  none
-/
#guard_msgs in
#print_trust_assumptions scan_one

#axiomsClean finish_scan
/--
info: Trust assumptions used by finish_scan:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_scan

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
