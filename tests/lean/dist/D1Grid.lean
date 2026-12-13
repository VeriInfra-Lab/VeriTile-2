import bench.dist.moe.all_to_all_single_2d.Proofs.Sender
import bench.dist.moe.all_to_all_single_2d.Proofs.Staging
import tests.lean.dist.FetchAddObservation

/-! #1472. Compare unequal splits on both sides of num_sm = W. -/
namespace VeriTile.Tests.D1Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)

private abbrev a : Fin two.W := ⟨0, by decide⟩
private abbrev b : Fin two.W := ⟨1, by decide⟩
private abbrev sms := 3

/-- For rank one the first put sends two rows, the next one row.
A per-destination delivery counter or a threshold of one would fail. -/
theorem shared_counter :
    Sender.lower two b 1 0 = some [Grid.transfer two b 0 a, Grid.transfer two b 0 b] ∧
    (Grid.transfer two b 0 a).src = [sendAddr b 0, sendAddr b 1, sendAddr b 2, sendAddr b 3] ∧
    (Grid.transfer two b 0 b).src = [sendAddr b 4, sendAddr b 5] ∧
    (Grid.transfer two b 0 b).dst = [recvAddr b 4, recvAddr b 5] ∧
    (HostBarrier.midCall 1 0).waits (Grid.issued 2 1) =
      [.wait (.delivered (HostBarrier.sendAgent 1 0)) .ge 2 (.shmem .acquire)] ∧
    (HostBarrier.trailCall 1 0).count (Grid.issued 2 1) (HostBarrier.sendAgent 1 0) = 2 := by
  exact ⟨Sender.shared b, rfl, rfl, rfl, by rfl', (Grid.threshold 2 1 1 0).2⟩

/-- Two successive puts at distinct program counters, on the same
physical CTA and the same delivered counter. No execution-order claim. -/
theorem shared_program (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let cta := HostBarrier.sendAgent 1 0
    let step := (l.program cta).next
    l.start cta = some (.proxy 0) ∧
    step (.proxy 0) m = .emitGroup ⟨cta, .initiate (Grid.transfer two b 0 a), .noValue⟩ []
      (fun _ => .proxy 1) ∧
    step (.proxy 1) m = .emitGroup ⟨cta, .initiate (Grid.transfer two b 0 b), .noValue⟩ []
      (fun _ => .proxy 2) ∧
    step (.proxy 2) m = .finish := by
  rw [Sender.launch_shared]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem idle_cta :
    Sender.lower two b sms 2 = some [] ∧
    (Grid.launch two sms putCellWrites).start (HostBarrier.sendAgent 1 2) = none ∧
    (HostBarrier.midCall 1 0).count (Grid.issued 2 sms) (HostBarrier.sendAgent 1 2) = 0 := by
  exact ⟨Sender.wide b ⟨2, by decide⟩, rfl, (Grid.threshold 2 sms 1 2).1⟩

/-- The distinct inputs replace stale payloads in send_buf. -/
private noncomputable def init : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun q =>
      match q.space, q.region, q.offset with
      | .global 0, { name := "input_tensor" }, 2 => .of .bf16 (some 17)
      | .global 1, { name := "input_tensor" }, 4 => .of .bf16 (some 43)
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      | _, _, _ => .of .bf16 (some 7) }

private theorem fresh : SingleCall.FreshMidMarkers two.W init := by
  intro r
  fin_cases r <;> rfl

private theorem fits : two.FitsCapacity := by
  intro s d
  fin_cases s <;> fin_cases d <;> decide

theorem staged_and_complete
    (order : ∀ r : Fin two.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch two sms putCellWrites Sender.ready_wide
    let m := Staging.ready two init
    init.cell (sendAddr a 2) = .of .bf16 (some 7) ∧
    m.cell (sendAddr a 2) = .of .bf16 (some 17) ∧
    CanCompleteFromEveryPrefix l m ∧
    ∃ cs f, Run l (l.initial m) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      Staging.Fired two f ∧
      tensor (W := 2) (H := 2) f.mem "output" 1 (0, 0) = 17 ∧
      tensor (W := 2) (H := 2) f.mem "output" 1 (2, 0) = 43 := by
  rw [Sender.launch_wide]
  obtain ⟨progress,⟨cs,f,run,done,drf⟩,impl⟩ := Staging.staged_correct two sms
    (by decide) fits (by decide) putCellWrites init fresh order
  have s7 := (impl.2 cs f run done).1
  refine ⟨rfl, ?_, progress,cs,f,run,done,drf,
    Staging.fired two sms (by decide) fits (by decide) putCellWrites _ run done, ?_, ?_⟩
  · exact Staging.staged two _ init a (List.mem_finRange a) (off := 2) (by decide)
  · simpa [tensor, Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      two, a, b, init] using s7 a b 0 (by decide) ⟨0, by decide⟩
  · simpa [tensor, Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      two, a, b, init] using s7 b b 0 (by decide) ⟨0, by decide⟩

#axiomsClean shared_counter
#axiomsClean idle_cta
#axiomsClean shared_program
#print_trust_assumptions shared_program
#axiomsClean staged_and_complete
#print_trust_assumptions shared_counter
#print_trust_assumptions idle_cta
#print_trust_assumptions staged_and_complete

end VeriTile.Tests.D1Grid
