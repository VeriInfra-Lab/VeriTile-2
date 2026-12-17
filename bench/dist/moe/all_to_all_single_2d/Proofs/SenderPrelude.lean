import bench.dist.moe.all_to_all_single_2d.Proofs.SenderLoad
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderScan
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderBindings

/-! #1472. Run the D1 sender from its source input view through the
initial code and the frontend's actual iteration bindings. The theorem
stops before the first route-specific statement. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

variable {p : Params} {s : Fin p.W} {sms pid : Nat} {st : BlockState}
open private iterationBindings from VeriTile.Dist.Frontend.TritonDist.Segments

def preludeCode (W : Nat) : List Stmt :=
  loadCode W ++
    [.forRange "vt_sum_lane0" 0 W 1 (scanCode W),
     .assign .nat [] "__triton_dist_control_8_start" (.ref .nat [] "pid"),
     .assign .nat [] "__triton_dist_control_8_stop" (.constNat W),
     .assign .nat [] "__triton_dist_control_8_step" (.ref .nat [] "npid")]

def controlBounds : LoopBounds :=
  .natRange "__triton_dist_control_8_start" "__triton_dist_control_8_stop"
    "__triton_dist_control_8_step"

theorem compiled_prelude (p : Params) (s : Fin p.W) :
    ∃ code site, (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
      s p.W p.M p.H 2).nodes =
      [.code (preludeCode p.W), .loop "tgt_rank" controlBounds [.code code, .site site]] :=
  ⟨_, _, rfl⟩

def cumulative (p : Params) (s : Fin p.W) : Tile .int [p.W] :=
  Tile.vec (fun d => ((p.sendOffset s d + p.count s d : Nat) : Int))

/-- The sole arithmetic bound here is for signed split accumulation.
It does not cover byte-count or pointer arithmetic in the loop. -/
theorem prelude (p : Params) (s : Fin p.W) (sms pid : Nat)
    (act : pid < sms) (fit : p.totalSend s < 2^31) :
    ∃ out, stepStmts (preludeCode p.W) (view p s sms pid) = some out ∧
      out.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s) ∧
      iterationBindings out "tgt_rank" controlBounds =
        some ((Grid.targets p.W sms pid).map (fun d => .assign .nat [] "tgt_rank" (.constNat d.val))) := by
  obtain ⟨a,loaded,regs⟩ := load_ready p s sms pid
  have base : Scanning p s sms pid 0 a :=
    ⟨regs.pidReg, regs.npidReg, regs.input, regs.offsets, by simpa [scanned] using regs.zero⟩
  obtain ⟨b,loop,fin⟩ := finish_scan (Nat.zero_le _) fit base
  let c := b.setReg "__triton_dist_control_8_start" .nat [] (Tile.scalar pid)
  let d := c.setReg "__triton_dist_control_8_stop" .nat [] (Tile.scalar p.W)
  let out := d.setReg "__triton_dist_control_8_step" .nat [] (Tile.scalar sms)
  refine ⟨out, ?_, ?_, ?_⟩
  · have scan : stepStmt (.forRange "vt_sum_lane0" 0 p.W 1 (scanCode p.W)) a = some b := by
      rw [stepStmt]; exact loop
    have start : stepStmt (.assign .nat [] "__triton_dist_control_8_start" (.ref .nat [] "pid")) b =
        some c := by rw [stepStmt, evalOp, fin.pidReg]; rfl
    have stop : stepStmt (.assign .nat [] "__triton_dist_control_8_stop" (.constNat p.W)) c =
        some d := by rw [stepStmt, evalOp]; rfl
    have step : stepStmt (.assign .nat [] "__triton_dist_control_8_step" (.ref .nat [] "npid")) d =
        some out := by
      have reg : d.regs .nat [] "npid" = some (Tile.scalar sms) := by
        simpa [d,c,BlockState.setReg] using fin.npidReg
      rw [stepStmt, evalOp, reg]; rfl
    rw [preludeCode, stepStmts.append_some loaded, stepStmts.cons_some scan,
      stepStmts.cons_some start, stepStmts.cons_some stop, stepStmts.cons_some step, stepStmts.nil]
  · simp [out,d,c,BlockState.setReg,fin.sums,cumulative,scanned_done]
  · unfold controlBounds
    apply iteration_targets act <;> simp [out,d,c,BlockState.setReg]

/-- The precise success returned by the compiled prefix of Sender.lower.
The sender loop itself still has to evaluate each binding and put. -/
noncomputable def entry (p : Params) (s : Fin p.W) (sms pid : Nat) :
    Option (BlockState × List Stmt) := do
  let root := all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
      s p.W p.M p.H 2
  let [.code init, .loop idx bounds [.code _, .site _]] := root.nodes | none
  let out ← stepStmts init (view p s sms pid)
  let bindings ← iterationBindings out idx bounds
  return (out, bindings)

theorem entry_result (p : Params) (s : Fin p.W) (sms pid : Nat)
    (act : pid < sms) (fit : p.totalSend s < 2^31) :
    ∃ out, entry p s sms pid =
      some (out, (Grid.targets p.W sms pid).map (fun d => .assign .nat [] "tgt_rank" (.constNat d.val))) ∧
      out.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s) := by
  obtain ⟨code,site,nodes⟩ := compiled_prelude p s
  obtain ⟨out,run,sums,binds⟩ := prelude p s sms pid act fit
  refine ⟨out, ?_, sums⟩
  simp [entry, nodes, run, binds]

open private execute cutLoop from bench.dist.moe.all_to_all_single_2d.Proofs.Sender

/-- Reduce the original lowering function to the remaining loop. It
starts from the proved split register, with the exact ordered bindings. -/
theorem lower_from_scan (p : Params) (s : Fin p.W) (sms pid : Nat)
    (act : pid < sms) (fit : p.totalSend s < 2^31) :
    let root := all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
      s p.W p.M p.H 2
    ∃ code site out,
      root.nodes = [.code (preludeCode p.W), .loop "tgt_rank" controlBounds [.code code, .site site]] ∧
      stepStmts (preludeCode p.W) (view p s sms pid) = some out ∧
      out.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s) ∧
      lower p s sms pid = cutLoop stepStmts (args p s pid) code site
        ((Grid.targets p.W sms pid).map (fun d => .assign .nat [] "tgt_rank" (.constNat d.val)))
        root.start out := by
  obtain ⟨code,site,nodes⟩ := compiled_prelude p s
  obtain ⟨out,run,sums,binds⟩ := prelude p s sms pid act fit
  refine ⟨code, site, out, nodes, run, sums, ?_⟩
  simp [lower, execute, nodes, run, binds]

/-- Every idle physical CTA evaluates its prelude and emits no put. -/
theorem lower_idle (p : Params) (s : Fin p.W) (sms pid : Nat)
    (act : pid < sms) (idle : p.W ≤ pid) (fit : p.totalSend s < 2^31) :
    lower p s sms pid = some [] := by
  obtain ⟨_,_,_,_,_,_,eq⟩ := lower_from_scan p s sms pid act fit
  rw [eq, Grid.idle ⟨pid,act⟩ idle]
  rfl

#axiomsClean compiled_prelude
/--
info: Trust assumptions used by compiled_prelude:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_prelude

#axiomsClean prelude
/--
info: Trust assumptions used by prelude:
  none
-/
#guard_msgs in
#print_trust_assumptions prelude

#axiomsClean entry_result
/--
info: Trust assumptions used by entry_result:
  none
-/
#guard_msgs in
#print_trust_assumptions entry_result

#axiomsClean lower_from_scan
/--
info: Trust assumptions used by lower_from_scan:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_from_scan

#axiomsClean lower_idle
/--
info: Trust assumptions used by lower_idle:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_idle

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
