import bench.dist.tutorials.T05.Proofs.WordLoop

/-! Capped K10 (#1535). At num_sms = 1, M_per_rank = N = 256 the
256 × 128 specialization assigns two tiles to one CTA. In the reflected
program the second tile starts with the first tile's entire result state. -/
namespace VeriTile.Bench.T05.Capped
open VeriTile.Triton VeriTile.Interp
open private get_same get_other pid_set grid_set run_append from bench.dist.tutorials.T05.Proofs.WordLoop
set_option maxRecDepth 16000
set_option maxHeartbeats 1200000

private abbrev M := FPValue.partialAlgebra .bf16
private abbrev S := State (Option BF16.Word)

def kernel (rank : Fin 2) :=
  ringAt.mirror "scatter" "output" 256 256 rank.val 2 256 128

private def code (rank : Fin 2) : List QStmt :=
  let .mk _ _ ss := kernel rank
  ss

def tileBody (rank : Fin 2) : List QStmt :=
  match (code rank)[7]? with
  | some (QStmt.forRangeDyn _ _ _ _ body) => body
  | _ => []

def prologue (rank : Fin 2) (s : S) := run M ((code rank).take 7) s

def tile (rank : Fin 2) (id : Nat) (s : S) :=
  run M (tileBody rank) (s.setReg "tile_id" .nat [] (fun _ => id))

theorem registers (rank : Fin 2) (s : S) (pid : s.pids 0 = 0) (grid : s.numPids 0 = 1) :
    ∃ t, prologue rank s = some t ∧
      t.getReg .nat [] "pid" = some (fun _ => 0) ∧
      t.getReg .nat [] "total_tiles" = some (fun _ => 2) ∧
      t.getReg .nat [] "num_pid" = some (fun _ => 1) := by
  simp [prologue, code, kernel, ringAt.mirror, run, step, Interp.evalExpr, Interp.evalOp,
    Interp.numeric, get_same, get_other, pid_set, grid_set, pid, grid]
  funext u
  change (256 + 256 - 1) / 256 * ((256 + 128 - 1) / 128) = (2 : Nat)
  decide

private theorem twice (rank : Fin 2) (s : S) :
    Interp.range M "tile_id" 0 2 1 (tileBody rank) s =
      (tile rank 0 s).bind (tile rank 1) := by
  rw [Interp.range]
  change ((tile rank 0 s).bind fun t => Interp.range M "tile_id" 1 2 1 (tileBody rank) t) = _
  congr 1
  funext t
  rw [Interp.range]
  change ((tile rank 1 t).bind fun u => Interp.range M "tile_id" 2 2 1 (tileBody rank) u) = _
  cases tile rank 1 t with
  | none => rfl
  | some u =>
    change Interp.range M "tile_id" 2 2 1 (tileBody rank) u = some u
    rw [Interp.range]
    rfl

/-- Equality of the complete BF16 interpreter result, including failure.
This isolates the two rounds without assuming that either succeeds. -/
theorem kernel_two_tiles (rank : Fin 2) (s : S) (pid : s.pids 0 = 0) (grid : s.numPids 0 = 1) :
    ∃ t, prologue rank s = some t ∧
      interp M (kernel rank) s = (tile rank 0 t).bind (tile rank 1) := by
  obtain ⟨t, pre, hp, ht, hg⟩ := registers rank s pid grid
  refine ⟨t, pre, ?_⟩
  let loop := QStmt.forRangeDyn "tile_id" (.ref .nat [] "pid")
    (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") (tileBody rank)
  change run M (((code rank).take 7) ++ [loop]) s = _
  rw [run_append]
  change (prologue rank s).bind _ = _
  rw [pre]
  simp only [Option.bind_some, run]
  change (step M loop t).bind some = _
  calc
    _ = step M loop t := by cases step M loop t <;> rfl
    _ = _ := by
      simpa only [loop, step, Interp.evalOp, hp, ht, hg, Option.bind_some, bind, Option.bind]
        using twice rank t

#axiomsClean registers
#axiomsClean kernel_two_tiles
#print_trust_assumptions kernel_two_tiles
namespace Persistent

/-- Host geometry in the positive num_sms branch. -/
structure Geometry where
  ranks : Nat
  rows : Nat
  cols : Nat
  sms : Nat

def tiles (g : Geometry) := ((g.rows + 255) / 256) * ((g.cols + 127) / 128)
def grid (g : Geometry) := min (tiles g) g.sms

def source (g : Geometry) (r : Fin g.ranks) :=
  ringAt.mirror "scatter" "output" g.rows g.cols r.val g.ranks 256 128

private def stmts (g : Geometry) (r : Fin g.ranks) : List QStmt :=
  let .mk _ _ ss := source g r
  ss

def prepare (g : Geometry) (r : Fin g.ranks) (s : S) := run M ((stmts g r).take 7) s

def body (g : Geometry) (r : Fin g.ranks) : List QStmt :=
  match (stmts g r)[7]? with
  | some (QStmt.forRangeDyn _ _ _ _ b) => b
  | _ => []

/-- Tile IDs visited by a single CTA, in program order. -/
def visits (cur stop stride : Nat) : List Nat :=
  if stride = 0 then [] else if cur < stop then cur :: visits (cur + stride) stop stride else []
termination_by stop - cur
decreasing_by omega

theorem mem_visits {i cur stop stride : Nat} (pos : 0 < stride) :
    i ∈ visits cur stop stride ↔ i < stop ∧ ∃ round, i = cur + stride * round := by
  rw [visits, if_neg (by omega : stride ≠ 0)]
  split
  · rw [List.mem_cons, mem_visits pos]
    constructor
    · rintro (rfl | ⟨h, j, hj⟩)
      · exact ⟨by omega, 0, by simp⟩
      · exact ⟨h, j+1, by rw [Nat.mul_succ]; omega⟩
    · rintro ⟨h, j, hj⟩
      cases j with
      | zero => left; simpa using hj
      | succ k => right; exact ⟨h, k, by rw [Nat.mul_succ] at hj; omega⟩
  · simp only [List.not_mem_nil, false_iff]
    rintro ⟨_, j, hj⟩
    omega
termination_by stop - cur
decreasing_by omega

theorem no_repeat (cur stop stride : Nat) (pos : 0 < stride) :
    (visits cur stop stride).Nodup := by
  rw [visits, if_neg (by omega : stride ≠ 0)]
  split
  · rw [List.nodup_cons]
    refine ⟨?_, no_repeat _ _ _ pos⟩
    rw [mem_visits pos]
    rintro ⟨_, j, hj⟩
    omega
  · exact List.nodup_nil
termination_by stop - cur
decreasing_by omega

theorem unique_owner (g : Geometry) (cap : 0 < g.sms) (i : Fin (tiles g)) :
    ∃! p : Fin (grid g), i.val ∈ visits p.val (tiles g) (grid g) := by
  have pos : 0 < grid g := lt_min (Nat.zero_lt_of_lt i.isLt) cap
  refine ⟨⟨i.val % grid g, Nat.mod_lt _ pos⟩, ?_, ?_⟩
  · exact (mem_visits pos).mpr ⟨i.isLt, i.val / grid g, (Nat.mod_add_div _ _).symm⟩
  · intro p h
    obtain ⟨_, j, hj⟩ := (mem_visits pos).mp h
    apply Fin.ext
    change p.val = i.val % grid g
    rw [hj, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt p.isLt]

def iteration (b : List QStmt) (s : S) (i : Nat) :=
  run M b (s.setReg "tile_id" .nat [] (fun _ => i))

theorem range_visits (b : List QStmt) (cur stop stride : Nat) (s : S) :
    Interp.range M "tile_id" cur stop stride b s =
      if stride = 0 then none else (visits cur stop stride).foldlM (iteration b) s := by
  rw [Interp.range, visits]
  split
  · rfl
  next nz =>
    split
    · rw [List.foldlM_cons]
      change (iteration b s cur).bind _ = (iteration b s cur).bind _
      congr 1
      funext t
      simpa only [if_neg nz] using range_visits b (cur + stride) stop stride t
    · rfl
termination_by stop - cur
decreasing_by omega

/-- The actual reflected BF16 loop threads its entire state between
successive tiles. A failed iteration still makes the launch fail. -/
theorem kernel_visits (g : Geometry) (r : Fin g.ranks) (p : Fin (grid g)) (s : S)
    (pid : s.pids 0 = p.val) (hg : s.numPids 0 = grid g) :
    ∃ t, prepare g r s = some t ∧ interp M (source g r) s =
      (visits p.val (tiles g) (grid g)).foldlM (iteration (body g r)) t := by
  have regs : ∃ t, prepare g r s = some t ∧
      t.getReg .nat [] "pid" = some (fun _ => p.val) ∧
      t.getReg .nat [] "total_tiles" = some (fun _ => tiles g) ∧
      t.getReg .nat [] "num_pid" = some (fun _ => grid g) := by
    simp [prepare, stmts, source, ringAt.mirror, run, step, Interp.evalExpr, Interp.evalOp,
      Interp.numeric, get_same, get_other, pid_set, grid_set, pid, hg]
    funext u
    change (g.rows + 256 - 1) / 256 * ((g.cols + 128 - 1) / 128) = tiles g
    rw [show g.rows + 256 - 1 = g.rows + 255 by omega,
        show g.cols + 128 - 1 = g.cols + 127 by omega]
    rfl
  obtain ⟨t, pre, hp, ht, hn⟩ := regs
  refine ⟨t, pre, ?_⟩
  let loop := QStmt.forRangeDyn "tile_id" (.ref .nat [] "pid")
    (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") (body g r)
  change run M (((stmts g r).take 7) ++ [loop]) s = _
  rw [run_append]
  change (prepare g r s).bind _ = _
  rw [pre]
  simp only [Option.bind_some, run]
  change (step M loop t).bind some = _
  calc
    _ = step M loop t := by cases step M loop t <;> rfl
    _ = _ := by
      simpa only [loop, step, Interp.evalOp, hp, ht, hn, Option.bind_some, bind, Option.bind,
        if_neg (Nat.ne_of_gt (Nat.zero_lt_of_lt p.isLt))]
        using range_visits (body g r) p.val (tiles g) (grid g) t

#axiomsClean unique_owner
#axiomsClean no_repeat
#axiomsClean kernel_visits
#print_trust_assumptions kernel_visits

end Persistent

end VeriTile.Bench.T05.Capped
