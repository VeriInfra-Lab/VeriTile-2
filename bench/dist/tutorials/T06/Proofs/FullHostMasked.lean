import bench.dist.tutorials.T06.Proofs.ShardReaders

/-! The fifteen nonzero K14 PIDs at the one-word FullHost geometry (#1536).
The loop has no iterations for these CTAs, independently of every input cell.
The conservative read footprint of the suffix model is retained. -/
namespace VeriTile.Bench.T06
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16
open private get_same get_other read_set run_append from bench.dist.tutorials.T05.Proofs.WordLoop
open private M S stmts body start count from bench.dist.tutorials.T06.Proofs.FlatShard
open private values coords fromRaw from bench.dist.tutorials.T06.Proofs.ShardReaders
open private paint from tests.lean.dist.Tutorial05K10
open ShardReaders
noncomputable section
set_option maxRecDepth 25000
set_option maxHeartbeats 2000000

/-- The quoted K14 program itself preserves every cell when its first block
index is already past the end. Only the prologue registers change. -/
theorem flat_idle (s : State (Option Word)) (pid : Nat) (pos : 0 < pid)
    (id : s.pids 0 = pid) (gr : s.numPids 0 = 16)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (1 : Int))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768) s = some f ∧
      ∀ reg k, f.read reg k = s.read reg k := by
  let t := ((s.setReg "num_blocks" .int [] (fun _ => (count 1 : Int))).setReg
       "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  refine ⟨t, ?_, fun _ _ => rfl⟩
  let lp := stmts[3]'(by decide)
  change run M (stmts.take 3 ++ [lp]) s = _
  rw [run_append, start s 1 pid id gr el, Option.bind_some]
  change run M [lp] t = _
  rw [run]
  suffices h : step M lp t = some t by rw [h]; simp [run]
  change step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
    (.ref .int [] "num_blocks") (.ref .nat [] "npid") body) t = _
  have done : ¬ (pid : Int) < (count 1 : Int) := by
    change ¬ (pid : Int) < 1
    omega
  simp [Interp.step, Interp.evalOp, t, get_other, get_same]
  rw [Interp.rangeInt]
  simp [done]

theorem masked_writes (r : Fin 4) (pid : Fin 16) (pos : 0 < pid.val) :
    writes Bool.false r 1 1 pid.val = ∅ := by
  apply Set.eq_empty_of_forall_notMem
  rintro _ ⟨⟨i,j⟩, h, _⟩
  simp [owner, offset] at h
  omega

theorem masked_run (r : Fin 4) (pid : Fin 16) (pos : 0 < pid.val) (s : DistState) :
    (segment Bool.false r 1 1 pid.val).run s = some s := by
  obtain ⟨f, h, _⟩ := flat_idle (sourceState Bool.false r 1 1 pid.val s) pid.val pos rfl rfl
    (by simp [sourceState, fromRaw, get_other, get_same])
  have ran : execute Bool.false r 1 1 pid.val s = some f := h
  have zero : (0 : Nat) ≠ pid.val := by omega
  simp [ShardReaders.segment, paint, tileAction, values, ran, coords, owner, offset, zero, masked_writes r pid pos]

#axiomsClean flat_idle
#axiomsClean masked_writes
#axiomsClean masked_run
#print_trust_assumptions masked_run
end
end VeriTile.Bench.T06
