import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFold

/-! D1 #1472. Two ranks and two BF16 columns give 1024 rows per
tile at fixed D1:185–186. Source 0 contributes three rows. CTA 1
must start at output element 6. The model can represent large split
counts without allocating a device buffer. -/

namespace VeriTile.Tests.D1ReceiveEntry
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.Receive

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private def p (n : Nat) : Params :=
  ⟨2,2^31-1023,2,fun s d => if d.val = 1 then 0 else if s.val = 0 then 3 else n⟩

private def input (n : Nat) : BlockState :=
  { (default : BlockState) with
    pids := fun a => if a = 0 then 1 else 0
    numPids := fun a => if a = 0 then 2 else 1
    mem := fun r k =>
      if r = "output_splits" then .of .int (if k = 0 then 3 else (n : Int))
      else if r = "recv_buf" then .of .bf16 (some 90) else .of .bf16 (some 7) }

private theorem splits (n : Nat) : Splits (p n) ⟨0,by change 0 < 2; decide⟩ (input n) := by
  intro i
  change Fin 2 at i
  fin_cases i <;> rfl

theorem zero_rows :
    let q := p 0
    let d : Fin q.W := ⟨0,by decide⟩
    let s : Fin q.W := ⟨1,by decide⟩
    ∃ ev, (root q d 1024 2).start.prepare (args q d s) (input 0) = some ⟨ev,none⟩ ∧
      ev.state.mem = (input 0).mem :=
  empty (p 0) ⟨0,by decide⟩ ⟨1,by decide⟩ 1024 2 _ rfl (splits 0)
    (by decide) (by decide) (by decide) (by decide) rfl

/-- The last safe numerator gives 2097151 iterations. This checks the
loop bound and actual registers, without executing all those stores. -/
theorem last_safe :
    let n := 2^31 - 1024
    let q := p n
    let d : Fin q.W := ⟨0,by decide⟩
    let s : Fin q.W := ⟨1,by decide⟩
    ∃ b, Ready q d s 1024 2 b ∧ b.regs .int [] "output_row_offset" = some (Tile.scalar (3 : Int)) ∧
      evalOp (stop 1024) b = some (Tile.scalar (2097151 : Int)) ∧
      stepStmt (loop 1024 (tileBody q d 1024 2)) b = tiles q d s 1024 2 b := by
  intro n q d s
  obtain ⟨b,_,r,eq,_⟩ := to_tiles q d s 1024 2 (input n) rfl (splits n)
    (by decide +revert) (by decide +revert) (by decide) (by decide +revert)
  exact ⟨b,r,r.base,stop_value (n := 2^31 - 1024) (rows := 1024) (by decide) (by decide) r.nr,eq⟩

/-- Per-source capacity and split-total fit do not protect the ceiling
numerator. The source slot holds 90 and the first destination stays 7. -/
theorem overflow :
    let n := 2^31 - 1023
    let q := p n
    let d : Fin q.W := ⟨0,by decide⟩
    let s : Fin q.W := ⟨1,by decide⟩
    q.FitsCapacity ∧ q.totalRecv d < 2^31 ∧ q.recvOffset d s = 3 ∧ q.count s d = n ∧
      (input n).mem "recv_buf" (s.val * q.M * q.H) = .of .bf16 (some 90) ∧
      ∃ ev, (root q d 1024 2).start.prepare (args q d s) (input n) = some ⟨ev,none⟩ ∧
        evalOp (stop 1024) ev.state = some (Tile.scalar (-2097152 : Int)) ∧
        ev.state.mem "output" (q.recvOffset d s * q.H) = .of .bf16 (some 7) := by
  intro n q d s
  have fit : q.totalRecv d < 2^31 := by decide +revert
  obtain ⟨ev,hit,mem,nr⟩ := skipped q d s 2 (input n) rfl (splits n) (by decide +revert) fit rfl
  refine ⟨?_,fit,rfl,rfl,rfl,ev,hit,stop_wrap nr,?_⟩
  · intro a b
    change (if b.val = 1 then 0 else if a.val = 0 then 3 else n) ≤ 2^31 - 1023
    unfold n
    split_ifs <;> decide
  · rw [mem]
    rfl

theorem copied_rows (recv out : Nat → MemCell) :
    let q := Sender.two
    let d : Fin 2 := 0
    let s : Fin 2 := 1
    ∃ b final ev, Ready q d s 1024 2 b ∧ tiles q d s 1024 2 b = some final ∧
      (root q d 1024 2).start.prepare (args q d s) (CopyGrid.entry d s recv out) =
        some ⟨ev,none⟩ ∧ ev.state = final ∧
      final.mem "output" 2 = CopyGrid.copied (recv 4) ∧
      final.mem "output" 5 = CopyGrid.copied (recv 7) ∧ final.mem "output" 6 = out 6 := by
  obtain ⟨b,final,ev,r,hit,cut,same,mem⟩ := two_rank 0 1 recv out
  exact ⟨b,final,ev,r,hit,cut,same,by rw [mem]; rfl,by rw [mem]; rfl,by rw [mem]; rfl⟩

#axiomsClean splits
/--
info: Trust assumptions used by splits:
  none
-/
#guard_msgs in
#print_trust_assumptions splits

#axiomsClean zero_rows
/--
info: Trust assumptions used by zero_rows:
  none
-/
#guard_msgs in
#print_trust_assumptions zero_rows

#axiomsClean last_safe
/--
info: Trust assumptions used by last_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions last_safe

#axiomsClean overflow
/--
info: Trust assumptions used by overflow:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow

#axiomsClean copied_rows
/--
info: Trust assumptions used by copied_rows:
  none
-/
#guard_msgs in
#print_trust_assumptions copied_rows

end VeriTile.Tests.D1ReceiveEntry
