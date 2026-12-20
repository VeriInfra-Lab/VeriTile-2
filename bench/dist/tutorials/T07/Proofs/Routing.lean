import bench.dist.tutorials.T07.Proofs.PublicationSources
import bench.dist.tutorials.T07.Proofs.SupportedShape

/-! K18's host launches one CTA per other node. For a K17 row fetched directly
from another node, identify the unique K18 CTA selecting the consumer PE.
The source proofs execute the rank arithmetic and both K17 selection slices. -/
namespace VeriTile.Bench.T07.Routing
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Publication
open private vr addi muli divi modi subi seti slot eval_divi eval_modi eval_addi eval_muli nat_step from bench.dist.tutorials.T07.Proofs.SupportedShape
open private iterationBindings intBindings from VeriTile.Dist.Frontend.TritonDist.Segments
noncomputable section
set_option maxRecDepth 16000

private abbrev startName : RegName := "__triton_dist_control_5_start"
private abbrev stopName : RegName := "__triton_dist_control_5_stop"
private abbrev stepName : RegName := "__triton_dist_control_5_step"
private def pre : List Stmt := [
  .assign .nat [] "pid" (.programId 0), .assign .nat [] "num_pid" (.numPrograms 0),
  seti "n_nodes" (divi (vr "world_size") (vr "local_world_size")),
  seti "local_rank" (modi (vr "rank") (vr "local_world_size")),
  seti "node_rank" (divi (vr "rank") (vr "local_world_size")),
  seti startName (.castNatToInt (.ref .nat [] "pid")),
  seti stopName (subi (vr "n_nodes") (.constInt 1)),
  .assign .nat [] stepName (.ref .nat [] "num_pid")]

private def peerOp : Op .int [] := addi (vr "local_rank") (muli
  (modi (addi (addi (vr "node_rank") (vr "i")) (.constInt 1)) (vr "n_nodes")) (vr "local_world_size"))

/-- Destination PE at the same local rank on the next cyclically selected node. -/
def peer (w l s i : Nat) := s%l + ((s/l+i+1)%(w/l))*l

/-- Execute K18's entire quoted prologue and its sole actual loop binding, then
the first statement of the iteration. Return the machine integer that the source
uses as the destination of the put. A non-singleton grid result is rejected. -/
def sourcePeer (body : Body) (s : BlockState) : Option Int := do
  let [.code setup,.loop index bounds [.code issue,.site _]] := body.nodes | none
  let t ← stepStmts setup s
  let [binding] ← iterationBindings t index bounds | none
  let atPid ← stepStmt binding t
  let stmt ← issue[0]?
  let out ← stepStmt stmt atPid
  let v ← out.regs .int [] "peer"
  return v.data PUnit.unit

private def consumePeer (s : BlockState) : Option Int := do
  let [binding] ← iterationBindings s "i" (.intRange startName stopName stepName) | none
  let atPid ← stepStmt binding s
  let out ← stepStmt (seti "peer" peerOp) atPid
  let v ← out.regs .int [] "peer"
  return v.data PUnit.unit

private theorem quoted (s) : sourcePeer wrBody s = (stepStmts pre s).bind consumePeer := by rfl

private theorem one (first stride : Nat) (inside : first < stride) :
    intBindings "i" first stride stride = [.assign .int [] "i" (.constInt first)] := by
  have positive : 0 < stride := by omega
  have diff : ((stride:Int)-first).toNat = stride-first := by omega
  have count : (stride - first + stride - 1) / stride = 1 := by
    apply (Nat.div_eq_iff positive).2
    omega
  simp [intBindings,Nat.ne_of_gt positive,diff,count]

/-- Under the pinned host grid, CTA pid runs only its own iteration and the
full source computes this peer from its ABI registers. -/
theorem source_peer {w l count src i : Nat} (valid : i < w/l-1) :
    sourcePeer wrBody (registers w l count src i) = some ((peer w l src i : Nat) : Int) := by
  let n := w/l
  have hpos : 0<n := by dsimp [n]; omega
  -- The ported divisor checks need a positive node size, implied by w/l > 0.
  have hl : 0<l := Nat.pos_of_ne_zero fun h => by simp [n, h] at hpos
  let s := registers w l count src i
  let a := s.setReg "pid" .nat [] (Tile.scalar i)
  let b := a.setReg "num_pid" .nat [] (Tile.scalar (n-1))
  let c := slot b "n_nodes" (n:Int)
  let d := slot c "local_rank" ((src%l:Nat):Int)
  let e := slot d "node_rank" ((src/l:Nat):Int)
  let f := slot e startName i
  let g := slot f stopName ((n:Int)-1)
  let h := g.setReg stepName .nat [] (Tile.scalar (n-1))
  have h₁ : stepStmt (.assign .nat [] "pid" (.programId 0)) s = some a := by simp [stepStmt,a]; rfl
  have h₂ : stepStmt (.assign .nat [] "num_pid" (.numPrograms 0)) a = some b := by simp [stepStmt,b]; rfl
  have h₃ := nat_step b "n_nodes" _ n (eval_divi (vr "world_size") (vr "local_world_size") b w l (by rfl') (by rfl') hl)
  have h₄ := nat_step c "local_rank" _ (src%l) (eval_modi (vr "rank") (vr "local_world_size") c src l (by rfl') (by rfl') hl)
  have h₅ := nat_step d "node_rank" _ (src/l) (eval_divi (vr "rank") (vr "local_world_size") d src l (by rfl') (by rfl') hl)
  have h₆ : stepStmt (seti startName (.castNatToInt (.ref .nat [] "pid"))) e = some f := by simp only [seti,stepStmt,evalOp]; rfl'
  have h₇ : stepStmt (seti stopName (subi (vr "n_nodes") (.constInt 1))) f = some g := by simp only [seti,subi,stepStmt,evalOp]; rfl'
  have h₈ : stepStmt (.assign .nat [] stepName (.ref .nat [] "num_pid")) g = some h := by simp only [stepStmt,evalOp]; rfl'
  let atPid := slot h "i" i
  have bindings : iterationBindings h "i" (.intRange startName stopName stepName) =
      some [.assign .int [] "i" (.constInt i)] := by
    -- The ported nonzero-stride guard holds: the stride n-1 exceeds the pid.
    have hstep : ¬ n - 1 = 0 := by omega
    change ((guard (n - 1 ≠ 0) : Option Unit).bind fun _ => some (intBindings "i" i ((n:Int)-1) (n-1))) = _
    simp only [guard, ne_eq, hstep, not_false_eq_true, if_true, Option.bind]
    rw [show (n:Int)-1 = ((n-1:Nat):Int) by omega,one _ _ valid]
  have issued : stepStmt (.assign .int [] "i" (.constInt i)) h = some atPid := by
    simp [stepStmt,evalOp,atPid,slot]
  have selected := nat_step atPid "peer" peerOp (peer w l src i) (eval_addi _ _ _ (src%l) (((src/l+i+1)%(w/l))*l) (by rfl')
    (eval_muli _ _ _ ((src/l+i+1)%(w/l)) l (eval_modi _ _ _ (src/l+i+1) (w/l)
      (eval_addi _ _ _ (src/l+i) 1 (eval_addi _ _ _ (src/l) i (by rfl') (by rfl')) (by rfl')) (by rfl') hpos) (by rfl')))
  rw [quoted,pre,stepStmts.cons_some h₁,stepStmts.cons_some h₂,stepStmts.cons_some h₃,stepStmts.cons_some h₄,
    stepStmts.cons_some h₅,stepStmts.cons_some h₆,stepStmts.cons_some h₇,stepStmts.cons_some h₈,stepStmts.nil]
  change consumePeer h = _
  unfold consumePeer
  rw [bindings]
  dsimp only [Bind.bind,Option.bind]
  rw [issued]
  dsimp only [Bind.bind,Option.bind]
  rw [selected]
  rfl'

private theorem rotate_eq {n q i : Nat} (hq : q < n) (hi : i < n-1) :
    (q+i+1)%n = if q+i+1 < n then q+i+1 else q+i+1-n := by
  split <;> rename_i h
  · exact Nat.mod_eq_of_lt h
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]

private theorem rotate_unique {n q d : Nat} (hq : q < n) (hd : d < n) (away : d ≠ q) :
    ∃! i : Fin (n-1), (q+i.val+1)%n = d := by
  let i : Fin (n-1) := ⟨if q < d then d-q-1 else (n-q)+d-1, by split <;> omega⟩
  have hit : (q+i.val+1)%n = d := by
    rw [rotate_eq hq i.isLt]
    dsimp [i]
    split <;> split <;> omega
  refine ⟨i,hit,?_⟩
  intro j hj
  apply Fin.ext
  rw [rotate_eq hq i.isLt] at hit
  rw [rotate_eq hq j.isLt] at hj
  split at hit <;> split at hj <;> have := i.isLt <;> have := j.isLt <;> omega

/-- For each physical destination on a different node with the same local
rank there is exactly one loop index whose actual K18 peer instruction
selects that destination. Each other local rank is outside this direct path. -/
theorem unique_direct {n l : Nat} (positive : 0 < l) (src dst : Fin (n*l))
    (same : dst.val%l = src.val%l) (remote : dst.val/l ≠ src.val/l) (count : Nat) :
    ∃! i : Fin (n-1), sourcePeer wrBody (registers (n*l) l count src i) = some (dst.val : Int) := by
  have hs := (Nat.div_lt_iff_lt_mul positive).mpr src.isLt
  have hd := (Nat.div_lt_iff_lt_mul positive).mpr dst.isLt
  obtain ⟨i,hit,only⟩ := rotate_unique hs hd remote
  have eq (j : Fin (n-1)) : sourcePeer wrBody (registers (n*l) l count src j) = some (dst.val : Int) ↔
      (src.val/l+j.val+1)%n = dst.val/l := by
    rw [source_peer (by simp [Nat.mul_div_cancel n positive]),Option.some.injEq,Int.natCast_inj,peer,Nat.mul_div_cancel _ positive]
    constructor
    · intro h
      have div := congrArg (·/l) h
      simpa [Nat.add_mul_div_right _ _ positive, Nat.div_eq_of_lt (Nat.mod_lt _ positive)] using div
    · intro h
      rw [h,← same, Nat.mul_comm (dst.val/l) l, Nat.mod_add_div]
  exact ⟨i,(eq i).mpr hit,fun j hj => only j ((eq j).mp hj)⟩

theorem avoids_home_node {n l : Nat} (positive : 0 < l) (src : Fin (n*l)) (i : Fin (n-1)) :
    peer (n*l) l src i / l ≠ src.val/l ∧ peer (n*l) l src i % l = src.val%l := by
  have hs := (Nat.div_lt_iff_lt_mul positive).mpr src.isLt
  simp only [peer,Nat.mul_div_cancel _ positive,Nat.add_mul_div_right _ _ positive,
    Nat.div_eq_of_lt (Nat.mod_lt _ positive), Nat.zero_add,Nat.add_mul_mod_self_right,Nat.mod_mod]
  rw [rotate_eq hs i.isLt]
  have hi : i.val+1 < n := by have := i.isLt; omega
  split <;> constructor <;> first | trivial | omega

/-- For each row in a selected K17 tile, the computed ready interval contains
the row's source rank. If that rank reaches this consumer directly through K18,
exactly one source loop index selects the consumer PE. Other local-rank pairs
go through the separate host relay path. -/
theorem producer_for_wait {n l rows bm : Nat} (dst : Fin (n*l))
    (accepts : Geometry.hostAccepts (n*l) l rows bm dst.val = Bool.true)
    (N K bn bk group sms value col : Nat) (fits : sms < 2^31) :
    let world := n*l
    let body := Geometry.sourceBody Bool.true (world*rows) N K dst.val world bm bn bk group sms value l fits
    ∃ perm : Equiv.Perm (Fin (Geometry.cdiv (world*rows) bm)), ∀ tile : Fin (Geometry.cdiv (world*rows) bm),
      let row := (perm tile).val
      let off := row*bm
      let last := min (off+bm) (world*rows)-1
      Geometry.sourceSwizzle body (Geometry.rowEntry world l dst.val tile (Geometry.cdiv (world*rows) bm)
          (Geometry.cdiv rows bm)) = some (row:Int) ∧
      Geometry.sourceInterval body (Geometry.intervalEntry world rows row col) = some (↑off,↑(off/rows),↑(last/rows)) ∧
      ∀ x, off ≤ x → x < off+bm → x < world*rows →
        (x/rows)%l = dst.val%l → (x/rows)/l ≠ dst.val/l →
        off/rows ≤ x/rows ∧ x/rows ≤ last/rows ∧
        ∃! i : Fin (n-1), sourcePeer wrBody (registers world l (rows*K) (x/rows) i) = some (dst.val : Int) := by
  obtain ⟨_,hl,hr,_,_⟩ := (Geometry.hostAccepts_iff ..).mp accepts
  obtain ⟨perm,checked⟩ := Geometry.accepted_wait_coverage accepts N K bn bk group sms value col fits
  refine ⟨perm,fun tile => ?_⟩
  obtain ⟨sw,iv,_,_,_,cover⟩ := checked tile
  refine ⟨sw,iv,fun x left inside bound same remote => ?_⟩
  obtain ⟨lo,hi⟩ := cover x left inside bound
  exact ⟨lo,hi,unique_direct hl ⟨x/rows,(Nat.div_lt_iff_lt_mul hr).mpr bound⟩ dst same.symm remote.symm (rows*K)⟩
#axiomsClean producer_for_wait
#print_trust_assumptions producer_for_wait

#axiomsClean unique_direct
#axiomsClean avoids_home_node

#axiomsClean source_peer
end
end VeriTile.Bench.T07.Routing
