import bench.dist.tutorials.T02.Proofs.Race
import bench.dist.tutorials.T02.Proofs.SourceTrace

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist

/-- S4 completion and the S7 result for every completed device schedule of the
repaired dispatch. Initial local slices contain the input; signals and remote
slices need no assumed result value. The source-to-launch equality is proved in `SourceTrace`. -/
theorem correct (w : CellWrites) (s : DistState) (x : RankTensor n (Fin width × Unit))
    (inputs : Inputs x s) : Completes (sourceLaunch n width w) s ∧
    ∀ cs final, Run (sourceLaunch n width w) ((sourceLaunch n width w).initial s) cs final →
      Complete final → Result x final.mem := by
  rw [sourceLaunch_eq]
  classical
  obtain ⟨cs, f, run, done_, history⟩ := completed_run w s n width
  refine ⟨⟨cs, f, run, done_, ?_⟩, fun _ _ run done_ => all_complete_schedules w inputs run done_⟩
  rw [history]
  exact canonical_no_race _ _ (Finset.nodup_toList _)

#axiomsClean correct

/-- Every reachable schedule prefix of the repaired source launch is race-free. -/
theorem source_drf (w : CellWrites) (s : DistState) (n width : Nat) :
    DRF (sourceLaunch n width w) s := by
  rw [sourceLaunch_eq]
  exact launch_drf w s n width

#axiomsClean source_drf

/-- The repaired source implements the physical allgather on every completed
schedule, with sound actor ownership, race and fault freedom on every prefix,
and a separate witness of completion. -/
theorem implementsAll_completes (w : CellWrites) (s : DistState)
    (x : RankTensor n (Fin width × Unit)) (inputs : Inputs x s) :
    ImplementsAll (sourceLaunch n width w) s (fun f => Result x f.mem) ∧
      Completes (sourceLaunch n width w) s := by
  obtain ⟨live, post⟩ := correct w s x inputs
  refine ⟨⟨⟨?_, source_drf w s n width, ?_⟩, post⟩, live⟩ <;> rw [sourceLaunch_eq]
  · exact launch_sound w n width
  · exact fun _ _ run => launch_no_fault w s run

#axiomsClean implementsAll_completes

/-- Signing row (decision list cb, option B): the hand-written repaired launch
(CTA `p < n-1` of rank `r` puts its slice to `(r+p+1) % n`) implements S7
allGather. The proof does not pass through `sourceLaunch` or the front end; the
source launch reaches this statement through `sourceLaunch_eq`, which the gate
rebuilds and `tests/lean/dist/Tutorial02SourceBridge.lean` pins. -/
theorem launch_implementsAll_completes (w : CellWrites) (s : DistState)
    (x : RankTensor n (Fin width × Unit)) (inputs : Inputs x s) :
    ImplementsAll (launch n width w) s (fun f => Result x f.mem) ∧
      Completes (launch n width w) s := by
  classical
  obtain ⟨cs, f, run, done_, history⟩ := completed_run w s n width
  refine ⟨⟨⟨launch_sound w n width, launch_drf w s n width, fun _ _ run => launch_no_fault w s run⟩,
    fun _ _ run done_ => all_complete_schedules w inputs run done_⟩, ⟨cs, f, run, done_, ?_⟩⟩
  rw [history]
  exact canonical_no_race _ _ (Finset.nodup_toList _)

#axiomsClean launch_implementsAll_completes

namespace Example
open VeriTile.Triton

/-- Four distinct FP16 inputs. -/
def values : RankTensor 2 (Fin 2 × Unit) := fun r ci => (2*r.val + ci.1.val + 1 : Nat)

/-- Each remote payload cell begins at zero. The fixed host initializes its own ready word. -/
noncomputable def initial : DistState where
  numRanks := 2
  context := (DistState.single default).context
  cell p := match p.space with
    | .global r => if p.region = "payload" then
        if p.offset/2 = r then .of .fp16 ((p.offset+1 : Nat) : WithBot ℝ) else .of .fp16 ((0 : ℝ) : WithBot ℝ)
      else .of .nat (if p.region = "ready" ∧ p.offset = r then 1 else 0)
    | _ => .of .nat 0

/-- Before delivery, the remote slice differs from the required allgather result. -/
theorem initial_not_result : ¬ Result values initial := by
  intro h
  have z := h (1 : Fin 2) (0 : Fin 2) (0 : Fin 2)
  rw [allGather_apply] at z
  revert z
  norm_num [initial, payload, values, MemCell.of]
#axiomsClean initial_not_result

def writer : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by unfold DistState.SameLocal DistState.view; cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- The counter for rank 0's peer transfer cannot emit on rank 1's CTA. -/
theorem wrong_owner_finishes (s : DistState) :
    ((sourceLaunch 2 2 writer).program (.cta ⟨1,[0]⟩)).next
      (some ⟨0,1,by decide⟩) s = .finish := by
  rw [sourceLaunch_eq]
  simp [launch, Job.owner]

#axiomsClean wrong_owner_finishes

theorem initialized : Inputs values initial := by
  intro r i
  fin_cases r <;> fin_cases i <;> norm_num [initial,payload,values]

/-- Actual returned-sender prefix with the stale sentinel on PE 1. -/
theorem missingWait :
    ∃ cs mid, Run (sourceLaunch 2 2 writer) ((sourceLaunch 2 2 writer).initial initial) cs mid ∧
      ¬ Complete mid ∧ mid.mem.cell (payload 1 0) ≠ .of .fp16 (values 0 (0,())) ∧
      ∀ reader final vals, ¬ FireGroup (sourceLaunch 2 2 writer) reader mid.toMachine
        [⟨reader,.access .load (payload 1 0) .plain,.noValue⟩] final vals := by
  rw [sourceLaunch_eq]
  let j : Job 2 := ⟨0,1,by decide⟩
  have differ : initial.cell (payload j.dst (j.src.val*2+0)) ≠ initial.cell (payload j.src (j.src.val*2+0)) := by
    norm_num [initial, payload, j, MemCell.of]
  obtain ⟨cs, f, run, _, pending, stale, blocked⟩ :=
    without_completion_before_read (width := 2) writer initial j 0 differ
  rw [initialized j.src (0 : Fin 2)] at stale
  exact ⟨cs,f,run,pending,stale,blocked⟩

/-- A signed, race-free complete run on the four actual input cells returns
the concatenation on both ranks. -/
theorem twoRanks : ∃ cs f, Run (sourceLaunch 2 2 writer) ((sourceLaunch 2 2 writer).initial initial) cs f ∧
    Complete f ∧ ¬ DataRace (sourceLaunch 2 2 writer) f.history ∧ Result values f.mem := by
  obtain ⟨completes, post⟩ := correct writer initial values initialized
  obtain ⟨cs, f, run, done_, safe⟩ := completes
  exact ⟨cs, f, run, done_, safe, post cs f run done_⟩

/-- The repaired source judgment for four distinct FP16 inputs on two ranks. -/
theorem inst : ImplementsAll (sourceLaunch 2 2 writer) initial (fun f => Result values f.mem) ∧
    Completes (sourceLaunch 2 2 writer) initial :=
  implementsAll_completes writer initial values initialized

/-- The hand-written launch judgment for the same four distinct FP16 inputs on
two ranks; `initial_not_result` shows the start state is not already the result. -/
theorem launchInst :
    ImplementsAll (launch 2 2 writer) initial (fun f => Result values f.mem) ∧
      Completes (launch 2 2 writer) initial :=
  launch_implementsAll_completes writer initial values initialized

#axiomsClean inst
#axiomsClean launchInst
#axiomsClean twoRanks
#axiomsClean initialized
#axiomsClean missingWait
end Example

end VeriTile.Bench.T02.RouteB

#stmtSurfaceSubset VeriTile.Bench.T02.RouteB.launch_implementsAll_completes ⊆
  [VeriTile.Bench.T02.RouteB.Inputs, VeriTile.Bench.T02.RouteB.Job,
   VeriTile.Bench.T02.RouteB.Result, VeriTile.Bench.T02.RouteB.launch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.RankTensor]
