import bench.dist.tutorials.T06.Proofs.FullHostGrid
import bench.dist.tutorials.T06.Proofs.FullHostNegative
import tests.lean.dist.FetchAddObservation

/-! Public client for unsigned #1536 stage 1. K14 at 1×1 still launches
all 16 PIDs on each rank. The control aliases the last PID to the active
one, making the same write-footprint assertion false. -/
namespace VeriTile.Tests.T06FullHostGrid
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Bench.T06.FullHostNegative
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private theorem finite (q r : Fin 4) : (sampleInputs q r).toRat? = some (sampleValues q r) := by
  fin_cases q <;> fin_cases r <;> decide +kernel

private theorem localExact : SignedOutputs.LocalExact sampleValues := by
  intro r n
  fin_cases r <;> fin_cases n <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem nodeExact : SignedOutputs.NodeExact sampleValues := by
  intro r
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

/-- Every nonzero source PID has its own cursor and runs the quoted
zero-iteration program for every input state. -/
theorem exact_grid (r : Fin 4) (pid : Fin 16) (pos : 0 < pid.val) (s : DistState) :
    ∃ a : Reader, a.rank = r ∧ a.pid = pid ∧
      (launch putCellWrites).start a.actor = some 0 ∧
      let seg := ((launch putCellWrites).program a.actor).segment 1
      seg.run s = (ShardReaders.segment Bool.false r 1 1 pid.val).run s ∧
      seg.run s = some s ∧ seg.reads s = ∅ ∧ seg.writes s = ∅ := by
  let a : Reader := ⟨r,⟨pid.val - 1,by omega⟩⟩
  have eq : a.pid = pid := Fin.ext (by simp [Reader.pid,a]; omega)
  refine ⟨a,rfl,eq,(starts _ a).1,?_⟩
  rw [(starts _ a).2,← eq]
  exact ⟨rfl,(reader_run a s).1,rfl,(reader_run a s).2⟩

/-- Red control. Selecting PID 0 instead of PID 15 exposes the output
write for the very same geometry and any input state. -/
theorem unmasked (r : Fin 4) (s : DistState) :
    let a : Reader := ⟨r,14⟩
    let real := ((launch putCellWrites).program a.actor).segment 1
    real.writes s = ∅ ∧ (ShardReaders.segment Bool.false r 1 1 0).writes s ≠ ∅ := by
  let a : Reader := ⟨r,14⟩
  refine ⟨(reader_steps _ a s).2.2.1, fun bad => ?_⟩
  have mem : ShardReaders.output r 0 ∈ (ShardReaders.segment Bool.false r 1 1 0).writes s :=
    ⟨(0,0),rfl,rfl⟩
  rw [bad] at mem
  exact mem.elim

/-- Concrete completions exist and every one has all sixty extra
acquires, their source segments, the expected outputs and zero flags. -/
theorem completed_grid :
    let l := launch putCellWrites
    let init := FullHost.setup sampleInputs bf16ZeroAmbient
    ImplementsAll l init (fun f =>
      (∀ r, SignedOutputs.observation f r = some (SignedOutputs.reference sampleValues r) ∧
        (readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat? = some (10 : Rat)) ∧
      SerialCopy.flagsZero f.mem ∧ ∀ a, Fired a f.history) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init := by
  obtain ⟨⟨safe,post⟩,live,complete_⟩ :=
    full_s7 sampleInputs putCellWrites bf16ZeroAmbient sampleValues finite localExact nodeExact
  refine ⟨⟨safe,fun cs f run end_ => ?_⟩,live,complete_⟩
  obtain ⟨s7,flags⟩ := post cs f run end_
  have raw := ((full_judgment _ _ _).1.2 cs f run end_).1
  refine ⟨fun r => ⟨s7 r,?_⟩,flags,all_fired run end_⟩
  rw [raw r,Option.bind_some]
  fin_cases r <;> decide +kernel

#axiomsClean exact_grid
#axiomsClean unmasked
#axiomsClean completed_grid
#print_trust_assumptions exact_grid
#print_trust_assumptions unmasked
#print_trust_assumptions completed_grid

end VeriTile.Tests.T06FullHostGrid
