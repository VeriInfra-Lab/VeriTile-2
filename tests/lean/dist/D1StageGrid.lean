import bench.dist.moe.all_to_all_single_2d.Proofs.StageOrdered
import tests.lean.dist.D1SenderRoutes

/-! #1472. Five ranks, two active sender CTAs per rank, reverse rank
order. Staging replaces an actual BF16 sentinel and all ten waits fire
before we inspect the grid PCs. No sender put has issued at the cut. -/

namespace VeriTile.Tests.D1StageGrid
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall
open Staging (book handoff)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first gap fits initial from tests.lean.dist.D1SenderRoutes

set_option maxRecDepth 12000
set_option maxHeartbeats 1600000

private noncomputable def init : DistState :=
  { initial with cell := fun q =>
    if q.region = "D1.stage.stream" then .of .nat 0 else initial.cell q }

private noncomputable def base :=
  Sender.launch five 2 putCellWrites (Sender.ready_all five 2 (by decide) fits)

private abbrev ranks := (List.finRange five.W).reverse

theorem blocked :
    let l := prepend five base
    let f := l.initial init
    ¬ Fire l f.toMachine ⟨sendAgentOf a first, (book a).acquire, .noValue⟩
      f.mem f.pending none := by
  exact no_acquire_zero (f := (prepend five base).initial init) a first rfl

theorem staged (order : ∀ r i : Fin five.W, i.val < 2 →
    Assumption.same_rank_current_stream_order (handoff r i)) :
    let l := prepend five base
    init.cell (sendAddr a 20) = .of .bf16 (some 7) ∧
    ∃ g, Run l (l.initial init) (ranks.flatMap (rankChoices 2)) g ∧
      g.history.length = 30 ∧ g.pending = [] ∧
      g.mem.cell (sendAddr a 20) = .of .bf16 (some 90) ∧
      g.mem.cell (sendAddr a 32) = .of .bf16 (some 7) ∧
      g.pc (sendAgentOf a first) = some (.ready (.proxy 0)) ∧
      g.pc (sendAgentOf a gap) = none ∧
      g.pc (copyAgentOf b) = some (.ready .copyAcquire) ∧
      (∀ r : Fin five.W, g.mem.cell (book r).word = .of .nat 1) ∧
      (∀ r i : Fin five.W, i.val < 2 → Handoff five l g r i) := by
  have fresh (r : Fin five.W) : (init.cell (book r).word).readAs .nat = some 0 := rfl
  obtain ⟨g,run,hist,empty,_,pc,markers,copy,frame,hb⟩ :=
    compiled_entry five 2 putCellWrites (by decide) (by decide) fits init fresh
      ranks (by simp [ranks,List.nodup_finRange]) (by simp [ranks])
  refine ⟨rfl,g,run,?_,empty,?_,?_,?_,?_,?_,markers,fun r i hi => hb r i hi (order r i hi)⟩
  · rw [hist]
    rfl
  · rw [copy a 20 (by decide)]
    rfl
  · rw [frame _ (by intro r; simp [sendAddr,book]), Staging.frame]
    · rfl
    · intro r _
      rintro ⟨k,hk,eq⟩
      have e : k = 32 := by simpa [sendAddr] using (congrArg Addr.offset eq).symm
      have bound : five.totalSend r * five.H = 32 := rfl
      omega
  · rw [pc,Launch.initial,Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    rfl
  · rw [pc,Launch.initial,Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    rfl
  · rw [pc,Launch.initial,Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    rfl

#axiomsClean blocked
/--
info: Trust assumptions used by blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions blocked


#axiomsClean staged
/--
info: Trust assumptions used by staged:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions staged

end VeriTile.Tests.D1StageGrid
