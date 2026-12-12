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
end VeriTile.Bench.T05.Capped
