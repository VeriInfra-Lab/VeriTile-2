import bench.dist.tutorials.T05.Proofs.SymbolicBarrier

/-! #1810. Exercise one complete round at the original width and at two warps.
Every observation in each instance refers to the same trace. -/
namespace VeriTile.Tests.K11Symbolic

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05 VeriTile.Bench.T05.Symbolic
open VeriTile.Bench.T05.BarrierSpec (preAgent laneAgent preEmission postEmission
  entryEmission K11Initial)
open VeriTile.Tests.E2ReadsFromDetermined (flag w1)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (take)
open private k11BarrierInv_run from bench.dist.tutorials.T05.Proofs.SymbolicInvariant
open private lane_earlier_issued lane_issuedIdx_active from bench.dist.tutorials.T05.Proofs.SymbolicHB
open private groupEntries issuedIdx from bench.dist.tutorials.T05.Proofs.BarrierSpec

noncomputable def zero (n : Nat) : DistState :=
  { numRanks := n
    context := (DistState.single default).context
    cell := fun _ => MemCell.of .nat 0 }

/-- Lane zero of rank one acquires the flag from rank zero. The final
inactive lane of rank one is ordered after rank zero's entry as well. -/
def Replay (threads n : Nat) (w : CellWrites) : Prop :=
  ∃ cs f, Run (k11BarrierLaunch threads n w)
      ((k11BarrierLaunch threads n w).initial (zero n)) cs f ∧ Complete f ∧
    ¬ DataRace (k11BarrierLaunch threads n w) f.history ∧
    (f.mem.cell (flag 1 0)).readAs .nat = some 0 ∧
    (∃ a b c : Nat, a < b ∧ b < c ∧
      f.history[a]? = some (.issued (laneAgent 1 0) (entryEmission 1 0)) ∧
      f.history[b]? = some (.issued (laneAgent 1 0) (w1 1 0)) ∧
      f.history[c]? = some (.issued (laneAgent 1 0) (postEmission 1 0))) ∧
    (∃ i j, f.history[i]? = some (.issued (preAgent 0) (preEmission 0)) ∧
      f.history[j]? = some (.issued (laneAgent 1 (threads-1)) (postEmission 1 (threads-1))) ∧
      HB (k11BarrierLaunch threads n w) f.history (flag 1 0) i j)

theorem replay {threads n : Nat} (two : 2 ≤ n) (inactive : n < threads)
    (w : CellWrites) : Replay threads n w := by
  have init : K11Initial n (zero n) := ⟨fun _ _ => rfl, fun _ _ => rfl⟩
  obtain ⟨impl,cs,f,run,done,drf⟩ := k11BarrierLaunch_correct threads n inactive.le w init
  obtain ⟨flags,ordered⟩ := impl.2 cs f run done
  let r : Fin n := ⟨1, by omega⟩
  let s : Fin n := ⟨0, by omega⟩
  let t : Fin threads := ⟨0, by omega⟩
  let last : Fin threads := ⟨threads - 1, by omega⟩
  have act : t.val < n := s.isLt
  obtain ⟨_,j,_,post,_⟩ := ordered s r t (flag 1 0)
  have inv := k11BarrierInv_run threads run
  have pos : issuedIdx f.history (laneAgent r.val t.val) j = 7 :=
    lane_issuedIdx_active threads inv r t act post
  obtain ⟨b,bj,acq,bpos⟩ := lane_earlier_issued threads inv r t post (k := 3)
    (e₁ := w1 r.val t.val) rfl rfl
    (by simp [laneFullGroups,k11ExpectedGroups,act,groupEntries,w1,
      VeriTile.Tests.E2ReadsFromDetermined.thr,laneAgent,Stream.lane]) (by omega)
  obtain ⟨a,ab,entry,_⟩ := lane_earlier_issued threads inv r t acq (k := 0)
    (e₁ := entryEmission r.val t.val) rfl rfl
    (by simp [laneFullGroups,k11ExpectedGroups,act,groupEntries,entryEmission,take]) (by omega)
  exact ⟨cs,f,run,done,drf,flags r s,⟨a,b,j,ab,bj,entry,acq,post⟩,
    ordered s r last (flag 1 0)⟩

theorem four_warps (w : CellWrites) : Replay 128 2 w := replay (by decide) (by decide) w
theorem two_warps (w : CellWrites) : Replay 64 3 w := replay (by decide) (by decide) w

/-- The configured width affects source arguments, the launch, and the last
member of its roster. Lane 64 is absent at width 64 and started at width 128. -/
theorem width_boundary (w : CellWrites) :
    (sourceArgs 64 3 1 0).threadCount = 64 ∧
    (k11BarrierLaunch 64 3 w).start (laneAgent 1 64) = none ∧
    ((k11BarrierLaunch 128 2 w).start (laneAgent 1 64)).isSome ∧
    (k11CtaRoster 64 1).getLast? = some (laneAgent 1 63) := by
  exact ⟨rfl,rfl,rfl,by decide⟩

#axiomsClean replay
#print_trust_assumptions replay
#axiomsClean four_warps
#print_trust_assumptions four_warps
#axiomsClean two_warps
#print_trust_assumptions two_warps
#axiomsClean width_boundary
#print_trust_assumptions width_boundary
end VeriTile.Tests.K11Symbolic

/--
info: Trust assumptions used by VeriTile.Bench.T05.Symbolic.k11BarrierLaunch_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T05.Symbolic.k11BarrierLaunch_correct
