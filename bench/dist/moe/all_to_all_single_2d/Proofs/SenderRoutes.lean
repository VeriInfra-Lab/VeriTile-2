import bench.dist.moe.all_to_all_single_2d.Proofs.SenderEndpoints
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderArguments
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderSite

/-! #1472. Feed each bound destination to the compiled statement
sequence and lower its actual put. The block-put participation and uniformity
and the contiguous BF16 ABI remain those of Sender.args. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

variable {p : Params} {s : Fin p.W} {sms pid : Nat} {st : BlockState}

open private execute cutLoop from bench.dist.moe.all_to_all_single_2d.Proofs.Sender
open private lowerSite from VeriTile.Dist.Frontend.TritonDist.Segments

def routeCode (p : Params) (s : Fin p.W) := Select.segment p.W ++ arguments p s

theorem compiled_route (p : Params) (s : Fin p.W) :
    (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
      s p.W p.M p.H 2).nodes =
      [.code (preludeCode p.W), .loop "tgt_rank" controlBounds
        [.code (routeCode p s), .site (putSite p s)]] := rfl

/-- All four operands come from the evaluated register file. Even a
zero count retains its own initiation and physical completion counter. -/
theorem one_put (small : p.W ≤ 2^31) (fit : p.totalSend s < 2^31)
    (sums : st.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s))
    (pid : Nat) (d : Fin p.W) (pc : Cursor) :
    ∃ out next,
      stepStmts (.assign .nat [] "tgt_rank" (.constNat d.val) :: routeCode p s) st = some out ∧
      out.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s) ∧
      lowerSite (args p s pid) pc out (putSite p s) =
        some (next,[.emit ⟨.mk (.initiate (Grid.transfer p s pid d)) none, [], none⟩]) ∧
      next.deliveredCount = pc.deliveredCount + 1 := by
  let bound := st.setReg "tgt_rank" .nat [] (Tile.scalar d.val)
  have live : Select.Live p s d bound := by
    constructor <;> simp [bound,BlockState.setReg,sums]
  obtain ⟨mid,ran,regs,start,stop⟩ := Select.endpoints small fit live
  obtain ⟨out,eval,frame,dst,src,bytes,pe⟩ := assign_arguments regs start stop
  obtain ⟨next,emit,inc⟩ := lower_put p s pid d pc out dst src bytes pe
  refine ⟨out,next,?_,frame,emit,inc⟩
  have set : stepStmt (.assign .nat [] "tgt_rank" (.constNat d.val)) st = some bound := by
    rw [stepStmt,evalOp]; rfl
  rw [stepStmts.cons_some set, routeCode, stepStmts.append_some ran, eval]

private theorem loop_puts (small : p.W ≤ 2^31) (fit : p.totalSend s < 2^31)
    (sums : st.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s))
    (pid : Nat) (ds : List (Fin p.W)) (pc : Cursor) :
    cutLoop stepStmts (args p s pid) (routeCode p s) (putSite p s)
      (ds.map (fun d => .assign .nat [] "tgt_rank" (.constNat d.val))) pc st =
        some (ds.map (Grid.transfer p s pid)) := by
  induction ds generalizing st pc with
  | nil => rfl
  | cons d ds ih =>
    obtain ⟨out,next,run,frame,emit,inc⟩ := one_put small fit sums pid d pc
    simp [cutLoop,run,emit,inc,ih frame next]

theorem lower_all (p : Params) (s : Fin p.W) (sms pid : Nat)
    (act : pid < sms) (small : p.W ≤ 2^31) (fit : p.totalSend s < 2^31) :
    lower p s sms pid = some (Grid.planned p s sms pid) := by
  obtain ⟨out,run,sums,binds⟩ := prelude p s sms pid act fit
  simp [lower, execute, compiled_route, run, binds, loop_puts small fit sums, Grid.planned]

theorem ready_all (p : Params) (sms : Nat) (small : p.W ≤ 2^31)
    (fit : ∀ s, p.totalSend s < 2^31) : Ready p sms := by
  intro s i
  rw [lower_all p s sms i i.isLt small (fit s)]
  rfl

/-- Equality to the grid with its physical per-CTA transfer lists.
This is the existing route-table lowering. -/
theorem launch_all (p : Params) (sms : Nat) (w : CellWrites) (pos : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31) (ok : Ready p sms) :
    launch p sms w ok = Grid.launch p sms w := by
  have eq : table p sms ok = Grid.routes p sms := by
    funext s i
    unfold table Grid.routes
    split
    next hi => exact Option.get_of_eq_some _ (lower_all p s sms i hi small (fit s))
    next hi =>
      have empty : Grid.targets p.W sms i = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro d h
        simp only [Grid.targets, List.mem_filter, beq_iff_eq] at h
        exact hi (h.2 ▸ Nat.mod_lt d.val pos)
      simp [Grid.planned, empty]
  rw [launch, eq, Grid.launch]

#axiomsClean compiled_route
/--
info: Trust assumptions used by compiled_route:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_route

#axiomsClean one_put
/--
info: Trust assumptions used by one_put:
  none
-/
#guard_msgs in
#print_trust_assumptions one_put

#axiomsClean loop_puts
/--
info: Trust assumptions used by loop_puts:
  none
-/
#guard_msgs in
#print_trust_assumptions loop_puts

#axiomsClean lower_all
/--
info: Trust assumptions used by lower_all:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_all

#axiomsClean ready_all
/--
info: Trust assumptions used by ready_all:
  none
-/
#guard_msgs in
#print_trust_assumptions ready_all

#axiomsClean launch_all
/--
info: Trust assumptions used by launch_all:
  none
-/
#guard_msgs in
#print_trust_assumptions launch_all

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
