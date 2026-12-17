import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWrite
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveJoin
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveBounds

/-! #1472. Pointwise memory outcome for a whole D1 receiver CTA on
the compiled inter-node branch, with arbitrary payloads. Bounds on
padded rows are sufficient conditions for the signed conversions. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

structure Shape (p : Params) (d s : Fin p.W) (rows cols : Nat) : Prop where
  pos : 0 < rows
  width : 0 < p.H
  wide : p.H ≤ cols
  small : p.W ≤ 2^31
  fit : p.totalRecv d < 2^31
  ceil : p.count s d + rows - 1 < 2^31
  src : (s.val * p.M + trips (p.count s d) rows * rows) * p.H ≤ 2^31
  dst : (p.recvOffset d s + trips (p.count s d) rows * rows) * p.H ≤ 2^31

variable {p : Params} {d s : Fin p.W} {rows cols : Nat} {st : BlockState}

private theorem first (shape : Shape p d s rows cols) (regs : Ready p d s rows cols st)
    (k : Nat) (hk : k ≤ trips (p.count s d) rows) :
    ∃ f, (List.range k).foldlM (fun b (i : Nat) =>
      stepStmts (tileBody p d rows cols) (b.setReg "vt_range_index0" .int []
        (Tile.scalar (i : Int)))) st = some f ∧ Ready p d s rows cols f ∧
      Copies p.H (s.val * p.M) (p.recvOffset d s) 0 (min (p.count s d) (k * rows)) st f := by
  induction k with
  | zero =>
    exact ⟨st,rfl,regs,by simpa using Copies.idle p.H (s.val*p.M) (p.recvOffset d s) 0 st⟩
  | succ k ih =>
    obtain ⟨a,run,r,old⟩ := ih (by omega)
    obtain ⟨f,exec,ready,more⟩ := tile
      (tile_bounds shape.pos shape.width shape.wide shape.src shape.dst hk) r
    have active := trip_live shape.pos hk
    rw [min_eq_right active.le] at old
    refine ⟨f,?_,ready,old.join more (Nat.zero_le _) (le_min active.le ?_)⟩
    · rw [List.range_succ,List.foldlM_append,run]
      simp [List.foldlM_cons,exec]
    · rw [Nat.succ_mul]
      omega

theorem all_tiles (shape : Shape p d s rows cols) (regs : Ready p d s rows cols st) :
    ∃ f, tiles p d s rows cols st = some f ∧
      Copies p.H (s.val * p.M) (p.recvOffset d s) 0 (p.count s d) st f := by
  obtain ⟨f,run,_,hit⟩ := first shape regs _ le_rfl
  rw [min_eq_left (rounded shape.pos).1] at hit
  exact ⟨f,run,hit⟩

/-- The unmodified CTA role finishes with exactly the live rectangle
copied, preserving the remainder of memory. This is a local block
result. It establishes no ordering between different CTAs. -/
theorem receive (shape : Shape p d s rows cols)
    (pid : st.pids 0 = s.val) (splits : Splits p d st) :
    ∃ ev, (root p d rows cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
      Copies p.H (s.val * p.M) (p.recvOffset d s) 0 (p.count s d) st ev.state := by
  obtain ⟨b,mem,r,_,finish⟩ := to_tiles p d s rows cols st pid splits
    shape.small shape.fit shape.pos shape.ceil
  obtain ⟨f,run,post⟩ := all_tiles shape r
  obtain ⟨ev,cut,same⟩ := finish f run
  exact ⟨ev,cut,same.symm ▸ post.start mem.symm⟩

#axiomsClean first
/--
info: Trust assumptions used by first:
  none
-/
#guard_msgs in
#print_trust_assumptions first

#axiomsClean all_tiles
/--
info: Trust assumptions used by all_tiles:
  none
-/
#guard_msgs in
#print_trust_assumptions all_tiles

#axiomsClean receive
/--
info: Trust assumptions used by receive:
  none
-/
#guard_msgs in
#print_trust_assumptions receive

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
