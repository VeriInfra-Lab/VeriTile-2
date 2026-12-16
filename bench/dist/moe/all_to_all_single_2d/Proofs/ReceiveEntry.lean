import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveCursor

/-! #1472. A successful fold over the expected tiles implies an actual
terminal cut of the compiled receiver. No success premise is required to
show that an overflowing 1024-row ceiling can skip every tile. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

noncomputable def tiles (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState) :
    Option BlockState :=
  (List.range ((p.count s d + rows - 1) / rows)).foldlM (fun b (i : Nat) =>
    stepStmts (tileBody p d rows cols)
      (b.setReg "vt_range_index0" .int [] (Tile.scalar (i : Int)))) st

theorem to_tiles (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState)
    (pid : st.pids 0 = s.val) (splits : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31)
    (pos : 0 < rows) (safe : p.count s d + rows - 1 < 2^31) :
    ∃ b, b.mem = st.mem ∧ Ready p d s rows cols b ∧
      stepStmt (loop rows (tileBody p d rows cols)) b = tiles p d s rows cols b ∧
      ∀ out, tiles p d s rows cols b = some out →
        ∃ ev, (root p d rows cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
          ev.state = out := by
  obtain ⟨b,mem,r,finish⟩ := at_loop p d s rows cols st pid splits small fit
  have eq := loop_trips pos safe r.nr (tileBody p d rows cols)
  exact ⟨b,mem,r,eq,fun _ h => finish _ (eq.trans h)⟩

/-- Zero count really reaches the end of the compiled CTA without
touching a cell. The other senders may still have nonzero counts. -/
theorem empty (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState)
    (pid : st.pids 0 = s.val) (splits : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31)
    (pos : 0 < rows) (bound : rows ≤ 2^31) (zero : p.count s d = 0) :
    ∃ ev, (root p d rows cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
      ev.state.mem = st.mem := by
  obtain ⟨b,mem,_,_,finish⟩ := to_tiles p d s rows cols st pid splits small fit pos (by omega)
  have hit : tiles p d s rows cols b = some b := by
    simp [tiles,zero,Nat.div_eq_of_lt (show rows - 1 < rows by omega)]
  obtain ⟨ev,h,e⟩ := finish b hit
  exact ⟨ev,h,e ▸ mem⟩

/-- The split total fits i32. With a 1024-row tile the first overflowing
ceiling numerator still leaves every cell unchanged at a terminal cut. -/
theorem skipped (p : Params) (d s : Fin p.W) (cols : Nat) (st : BlockState)
    (pid : st.pids 0 = s.val) (splits : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31)
    (large : p.count s d = 2^31 - 1023) :
    ∃ ev, (root p d 1024 cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
      ev.state.mem = st.mem ∧ ev.state.regs .int [] "n_row" =
        some (Tile.scalar (p.count s d : Int)) := by
  obtain ⟨b,mem,r,finish⟩ := at_loop p d s 1024 cols st pid splits small fit
  have nr := r.nr
  rw [large] at nr
  obtain ⟨ev,h,e⟩ := finish b (loop_wrap nr _)
  exact ⟨ev,h,e ▸ mem,e ▸ r.nr⟩

#axiomsClean to_tiles
/--
info: Trust assumptions used by to_tiles:
  none
-/
#guard_msgs in
#print_trust_assumptions to_tiles

#axiomsClean empty
/--
info: Trust assumptions used by empty:
  none
-/
#guard_msgs in
#print_trust_assumptions empty

#axiomsClean skipped
/--
info: Trust assumptions used by skipped:
  none
-/
#guard_msgs in
#print_trust_assumptions skipped

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
