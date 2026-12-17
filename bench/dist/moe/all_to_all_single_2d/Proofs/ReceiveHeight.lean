import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveEntry

/-! D1:186–203. Compute the receiver launch shape from the hidden
dimension. The six shifts follow triton@0add6826, python/triton/__init__.py:72–82.
Only positive widths are in scope. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

def hostCols (h : Nat) : Nat :=
  let x := h - 1
  let x := x ||| (x >>> 1)
  let x := x ||| (x >>> 2)
  let x := x ||| (x >>> 4)
  let x := x ||| (x >>> 8)
  let x := x ||| (x >>> 16)
  let x := x ||| (x >>> 32)
  x + 1

def hostRows (h : Nat) : Nat := max (2048 / hostCols h) 1

theorem pair_shape {h : Nat} (width : h = 2) :
    hostCols h = 2 ∧ hostRows h = 1024 := by
  subst h
  decide

/-- With H = 2 the compiled CTA skips the entire candidate split.
The dimensions of the launched root depend only on the host width. -/
theorem host_skipped (p : Params) (d s : Fin p.W) (st : BlockState)
    (pid : st.pids 0 = s.val) (splits : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31)
    (width : p.H = 2) (large : p.count s d = 2^31 - 1023) :
    ∃ ev, (root p d (hostRows p.H) (hostCols p.H)).start.prepare (args p d s) st =
        some ⟨ev,none⟩ ∧ ev.state.mem = st.mem ∧
      evalOp (stop (hostRows p.H)) ev.state = some (Tile.scalar (-2097152 : Int)) := by
  obtain ⟨cols,rows⟩ := pair_shape width
  rw [cols,rows]
  obtain ⟨ev,hit,mem,nr⟩ := skipped p d s 2 st pid splits small fit large
  rw [large] at nr
  exact ⟨ev,hit,mem,stop_wrap nr⟩

#axiomsClean pair_shape
/--
info: Trust assumptions used by pair_shape:
  none
-/
#guard_msgs in
#print_trust_assumptions pair_shape

#axiomsClean host_skipped
/--
info: Trust assumptions used by host_skipped:
  none
-/
#guard_msgs in
#print_trust_assumptions host_skipped

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
