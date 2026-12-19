import bench.tilelang.overlap.allgather_gemm.Contract
import VeriTile.Dist.RankJob

/-! K-S.2 seeds both ranks' cells from DistState.single. Its launch does
not inspect numRanks. Correct the advertised count and transport runs in
both directions, including blocked waits. -/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Proof

open VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.TileScale.AllGatherGemm.Contract

def twoRankInit : DistState := { agInit with numRanks := 2 }

theorem twoRank_job (v : AGVariant) : RankJob 2 (agGemmLaunch v) twoRankInit where
  positive := by decide
  size := rfl
  bounded a h := by
    simp only [agGemmLaunch] at h
    split at h <;> try contradiction
    all_goals split at h <;> first | assumption | contradiction
  represented r := ⟨prodAgent r, rfl, by fin_cases r <;> rfl⟩

private def flipState (s : DistState) : DistState :=
  { s with numRanks := Equiv.swap 1 2 s.numRanks }

private def flipMachine (s : Machine) : Machine := { s with mem := flipState s.mem }

def flipConfig (s : Config AGPC) : Config AGPC := { s with mem := flipState s.mem }

theorem flip_twice (s : Config AGPC) : flipConfig (flipConfig s) = s := by
  simp [flipConfig, flipState]

variable {v : AGVariant}

private theorem flip_count (s : Machine) (c : Counter) :
    (flipMachine s).count? (agGemmLaunch v).initialCount c =
      s.count? (agGemmLaunch v).initialCount c := by cases c <;> rfl

private theorem flip_fire {s x m p z}
    (h : Fire (agGemmLaunch v) s x m p z) :
    Fire (agGemmLaunch v) (flipMachine s) x (flipState m) p z := by
  cases h with
  | load => exact .load ..
  | store => exact .store ..
  | update => exact .update ..
  | fence => exact .fence ..
  | wait a c cmp n mode old read enabled =>
    exact .wait a c cmp n mode old ((flip_count _ _).trans read) enabled
  | bump a b old read =>
    have h := Fire.bump (l := agGemmLaunch v) (s := flipMachine s) a b old
      (fun h => (flip_count _ _).trans (read h))
    cases b with
    | mk c op n mode => cases c <;> exact h
  | discardAdd a p n m old read => exact .discardAdd a p n m old ((flip_count _ _).trans read)
  | initiate a t eq => exact .initiate a t eq

private theorem flip_group {a s xs f vs} (h : FireGroup (agGemmLaunch v) a s xs f vs) :
    FireGroup (agGemmLaunch v) a (flipMachine s) xs (flipMachine f) vs := by
  induction h with
  | nil => exact .nil _
  | cons acc av ord fire _ ih => exact .cons acc av ord (flip_fire fire) ih

private theorem flip_blocked {a s xs} (h : BlockedGroup (agGemmLaunch v) a s xs) :
    BlockedGroup (agGemmLaunch v) a (flipMachine s) xs := by
  obtain ⟨pre, x, post, mid, vs, eq, fire, acc, av, ord | wait⟩ := h
  · exact ⟨pre, x, post, flipMachine mid, vs, eq, flip_group fire, acc, av, .inl ord⟩
  · obtain ⟨c, cmp, n, m, old, data, ev, read, disabled⟩ := wait
    exact ⟨pre, x, post, flipMachine mid, vs, eq, flip_group fire, acc, av,
      .inr ⟨c, cmp, n, m, old, data, ev, (flip_count _ _).trans read, disabled⟩⟩

private theorem no_pending {σ sched f}
    (run : Run (agGemmLaunch v) ((agGemmLaunch v).initial σ) sched f) :
    ∀ o ∈ f.pending, False := by
  apply Run.no_pending_of_noInitiate _ run
  intro a pc s h t k next x hx tr ev
  simp only [agGemmLaunch, agProgram] at next
  split at next <;> try contradiction
  all_goals
    split at next <;> try contradiction
    cases pc <;> cases next <;> obtain rfl := List.mem_singleton.mp hx <;> cases ev

private theorem flip_step {s f ch} (empty : ∀ o ∈ s.pending, False)
    (h : step (agGemmLaunch v) s ch f) :
    step (agGemmLaunch v) (flipConfig s) ch (flipConfig f) := by
  cases h with
  | @segment a pc seg mem cur code owner acc success =>
    subst seg
    change some s.mem = some mem at success
    cases success
    exact step.segment (s := flipConfig s) (l := agGemmLaunch v) (mem := flipState s.mem)
      (a := a) (pc := pc) cur rfl owner acc rfl
  | fire cur owned events => exact step.fire (s := flipConfig s) cur owned (flip_group events)
  | @deliver pre post o _ _ outstanding => exact (empty o (by simp [outstanding])).elim

private theorem snoc {s f g t c} (h : Run (agGemmLaunch v) s t f)
    (st : step (agGemmLaunch v) f c g) : Run (agGemmLaunch v) s (t ++ [c]) g := by
  induction h with
  | nil => exact .cons st (.nil _)
  | cons first _ ih => exact .cons first (ih st)

theorem flip_run {σ pre s sched f}
    (reach : Run (agGemmLaunch v) ((agGemmLaunch v).initial σ) pre s)
    (run : Run (agGemmLaunch v) s sched f) :
    Run (agGemmLaunch v) (flipConfig s) sched (flipConfig f) := by
  induction run generalizing pre with
  | nil => exact .nil _
  | cons st _ ih => exact .cons (flip_step (no_pending reach) st) (ih (snoc reach st))

theorem flip_initial (v : AGVariant) :
    flipConfig ((agGemmLaunch v).initial agInit) = (agGemmLaunch v).initial twoRankInit := by
  have count : agInit.numRanks = 1 := rfl
  simp [flipConfig, flipState, Launch.initial, count, twoRankInit]

theorem twoRank_run {sched f}
    (run : Run (agGemmLaunch v) ((agGemmLaunch v).initial twoRankInit) sched f) :
    Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) sched (flipConfig f) :=
  by
    have h := flip_run (.nil _) run
    rw [← flip_initial, flip_twice] at h
    exact h

theorem twoRank_safe : Safe (agGemmLaunch fixedVariant) twoRankInit := by
  refine ⟨agGemm_soundLaunch _, fun sched f run => agGemm_drf sched (flipConfig f) (twoRank_run run), ?_⟩
  intro sched f run fault
  have old := twoRank_run run
  apply agGemm_noFault sched _ old
  rcases fault with ⟨a, cursor, pc, stuck, bad⟩ | ⟨o, ho, _⟩
  · left
    refine ⟨a, cursor, pc, ?_, ?_⟩
    · rintro ⟨next, st⟩
      have back := flip_step (no_pending old) st
      rw [flip_twice] at back
      exact stuck ⟨_, back⟩
    · cases cursor with
      | ready => trivial
      | waiting =>
        rintro ⟨owned, block⟩
        have back := flip_blocked block
        change BlockedGroup _ _ (flipConfig (flipConfig f)).toMachine _ at back
        rw [flip_twice] at back
        exact bad ⟨owned, back⟩
  · exact (no_pending run o ho).elim

theorem twoRank_progress : CanCompleteFromEveryPrefix (agGemmLaunch fixedVariant) twoRankInit := by
  intro sched f run
  have old := twoRank_run run
  obtain ⟨rest, g, steps, done⟩ := agGemm_canCompleteFromEveryPrefix sched _ old
  have back := flip_run old steps
  rw [flip_twice] at back
  exact ⟨rest, _, back, done⟩

end VeriTile.Bench.TileScale.AllGatherGemm.Proof
