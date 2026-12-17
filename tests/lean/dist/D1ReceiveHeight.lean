import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveHeight

/-! #1936. The two single-device probes use splits [n,0]. Observe
the first output of CTA zero so that its address needs no large product. -/

namespace VeriTile.Tests.D1ReceiveHeight
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.Receive

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private def p (n : Nat) : Params :=
  ⟨2,2^31-1023,2,fun s d => if s.val = 0 ∧ d.val = 0 then n else 0⟩

private def input (n : Nat) : BlockState :=
  { (default : BlockState) with
    pids := fun _ => 0
    numPids := fun a => if a = 0 then 2 else 1
    mem := fun r k =>
      if r = "output_splits" then .of .int (if k = 0 then (n : Int) else 0)
      else if r = "recv_buf" then .of .bf16 (some 1) else .of .bf16 (some (-127)) }

private theorem splits (n : Nat) : Splits (p n) ⟨0,by change 0 < 2; decide⟩ (input n) := by
  intro i
  change Fin 2 at i
  fin_cases i <;> rfl

/-- On the control split, check the trip count at the loop header. -/
theorem control :
    let n := 2^31 - 1024
    let q := p n
    let z : Fin q.W := ⟨0,by decide⟩
    ∃ b, Ready q z z (hostRows q.H) (hostCols q.H) b ∧
      evalOp (stop (hostRows q.H)) b = some (Tile.scalar (2097151 : Int)) := by
  intro n q z
  obtain ⟨cols,rows⟩ := pair_shape (show q.H = 2 from rfl)
  rw [rows,cols]
  obtain ⟨b,_,r,_,_⟩ := to_tiles q z z 1024 2 (input n) rfl (splits n)
    (by decide +revert) (by decide +revert) (by decide) (by decide +revert)
  exact ⟨b,r,stop_value (n := 2^31 - 1024) (rows := 1024) (by decide) (by decide) r.nr⟩

theorem candidate :
    let n := 2^31 - 1023
    let q := p n
    let z : Fin q.W := ⟨0,by decide⟩
    q.FitsCapacity ∧ q.totalRecv z = n ∧
      (input n).mem "recv_buf" 0 = .of .bf16 (some 1) ∧
      ∃ ev, (root q z (hostRows q.H) (hostCols q.H)).start.prepare (args q z z) (input n) =
        some ⟨ev,none⟩ ∧
        evalOp (stop (hostRows q.H)) ev.state = some (Tile.scalar (-2097152 : Int)) ∧
        ev.state.mem "output" 0 = .of .bf16 (some (-127)) := by
  intro n q z
  obtain ⟨ev,hit,mem,bound⟩ := host_skipped q z z (input n) rfl (splits n)
    (by decide +revert) (by decide +revert) rfl rfl
  refine ⟨?_,by change (p (2^31 - 1023)).totalRecv ⟨0,by decide⟩ = 2^31 - 1023; decide,rfl,ev,hit,bound,?_⟩
  · intro a b
    change (if a.val = 0 ∧ b.val = 0 then n else 0) ≤ 2^31 - 1023
    unfold n
    split <;> decide
  · rw [mem]
    rfl

theorem widths : hostRows 1 = 2048 ∧ hostCols 3 = 4 ∧ hostRows 3 = 512 ∧
    hostCols 2049 = 4096 ∧ hostRows 2049 = 1 ∧ hostCols (2^32 + 1) = 2^33 := by decide

#axiomsClean splits
/--
info: Trust assumptions used by splits:
  none
-/
#guard_msgs in
#print_trust_assumptions splits

#axiomsClean control
/--
info: Trust assumptions used by control:
  none
-/
#guard_msgs in
#print_trust_assumptions control

#axiomsClean candidate
/--
info: Trust assumptions used by candidate:
  none
-/
#guard_msgs in
#print_trust_assumptions candidate

#axiomsClean widths
/--
info: Trust assumptions used by widths:
  none
-/
#guard_msgs in
#print_trust_assumptions widths

end VeriTile.Tests.D1ReceiveHeight
