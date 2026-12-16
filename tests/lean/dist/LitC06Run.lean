import tests.lean.dist.IssuerCompletionLitmus
import tests.lean.dist.FetchAddObservation

/-! #1307 (review suggestion 6 of PR #1228): LIT-c06 on a complete `Run`, not only on a
hand-written history. `IssuerCompletionLitmus.c06_hb` shows the quiet edge on the history
`Hc06`; here the machine itself produces a history with that edge.

Rank 0's CTA `WC` issues `putmem_nbi_block(d, src)` to rank 1 (completion on its delivery
count), `quiet` (a wait for that count to reach 1), and sets the signal `sig1` on rank 1;
rank 1's thread `R1` waits for the signal. The launch reads under `.ownRank`, where the quiet
edge is the only edge from the delivery to `R1` (`IssuerCompletionLitmus`, LIT-c06).

- `run`: the schedule that delivers the put before the quiet completes with nothing pending
  and has the history `H`.
- `quiet_edge_on_run`: on that run's history, `QuietCompletionEdge` holds from the delivery
  (index 2) to `R1`'s wait (index 9), and so does `HB` at the destination cell `d`.

The run stops at `R1`'s wait: its final segment reads nothing, so the load of `d` in `Hc06`
is not on the run. This module shows the edge and `HB` up to the wait; the step from the wait
to the load is program order, as in the last step of `c06_hb`. -/

namespace VeriTile.Tests.LitC06Run
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment putCellWrites)
open VeriTile.Tests.IssuerCompletionLitmus (WC R1 src d sig1 tc done)

def evs : Agent → List Event
  | .cta ⟨0, [0]⟩ => [.initiate tc, .wait (.delivered WC) .ge 1 (.shmem .acquire),
      .bump ⟨.word sig1, .set, 1, .shmem .release⟩]
  | _ => [.wait (.word sig1) .eq 1 (.shmem .acquire)]

def launch : Launch Nat where
  program a := ⟨fun _ => emptySegment a, fun pc _ => match (evs a)[pc]? with
    | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
    | none => .finish⟩
  start a := if a = WC ∨ a = R1 then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := putCellWrites

theorem evs_WC : evs WC = [.initiate tc, .wait (.delivered WC) .ge 1 (.shmem .acquire),
    .bump ⟨.word sig1, .set, 1, .shmem .release⟩] := rfl
theorem evs_R1 : evs R1 = [.wait (.word sig1) .eq 1 (.shmem .acquire)] := rfl

theorem WC_ne_R1 : WC ≠ R1 := by decide
theorem R1_ne_WC : R1 ≠ WC := by decide

def S : Bump := ⟨.word sig1, .set, 1, .shmem .release⟩
def Q : Event := .wait (.delivered WC) .ge 1 (.shmem .acquire)
def W : Event := .wait (.word sig1) .eq 1 (.shmem .acquire)

/-- Put, delivery, quiet, signal; then the reader's wait. -/
def schedule : Schedule :=
  [.agent WC, .agent WC, .delivery 1, .agent WC, .agent WC, .agent WC, .agent WC, .agent WC,
   .agent R1, .agent R1, .agent R1]

def H : History :=
  [.segment WC ∅ ∅, .issued WC ⟨WC, .initiate tc, .noValue⟩, .delivered WC tc 1,
   .segment WC ∅ ∅, .issued WC ⟨WC, Q, .noValue⟩, .segment WC ∅ ∅,
   .issued WC ⟨WC, .bump S, .noValue⟩, .segment WC ∅ ∅, .segment R1 ∅ ∅,
   .issued R1 ⟨R1, W, .noValue⟩, .segment R1 ∅ ∅]

set_option maxHeartbeats 4000000 in
theorem run (σ : DistState) : ∃ f, Run launch (launch.initial σ) schedule f ∧
    Complete f ∧ f.pending = [] ∧ f.history = H := by
  refine ⟨_, .cons (.segment (a := WC) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := WC) (h := ⟨WC, .initiate tc, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate WC tc rfl) (.nil _)))
    (.cons (.deliver (pre := []) (post := []) (o := ⟨WC, tc, 1, none⟩)
      (b := done) (old := 0) ?_ rfl ?_ ?_ ?_ ?_ ?_)
    (.cons (.segment (a := WC) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := WC) (h := ⟨WC, .wait (.delivered WC) .ge 1 (.shmem .acquire), .noValue⟩)
        (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait WC (.delivered WC) .ge 1 (.shmem .acquire) 1 ?_ ?_) (.nil _)))
    (.cons (.segment (a := WC) (pc := 0 + 1 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := WC) (h := ⟨WC, .bump S, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump WC S 0 ?_) (.nil _)))
    (.cons (.segment (a := WC) (pc := 0 + 1 + 1 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.segment (a := R1) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := R1) (h := ⟨R1, .wait (.word sig1) .eq 1 (.shmem .acquire), .noValue⟩)
        (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait R1 (.word sig1) .eq 1 (.shmem .acquire) 1 ?_ ?_) (.nil _)))
    (.cons (.segment (a := R1) (pc := 0 + 1) ?_ rfl rfl ?_ rfl) (.nil _))))))))))),
    ?_, ?_, ?_⟩
  all_goals
    simp [Launch.initial, launch, evs_WC, evs_R1, emptySegment, Next.cursor, Function.update,
      WC_ne_R1, R1_ne_WC, Machine.trace, InFlight, Transfer.pending, PendingFence, Machine.count?,
      Counter.value, Occurrence.event?, Event.bump?, Launch.initialCount, S, Q, W, H,
      Event.accesses, Bump.accesses, Event.AccessibleBy, Cmp.holds, tc, done, src, d, sig1,
      Complete, FencedBefore, putCellWrites]
  all_goals first
    | decide
    | rfl
    | (intro (x : Agent); by_cases h1 : x = WC <;> by_cases h2 : x = R1 <;> simp_all)
    | (intro k p m h; rcases h with ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩ <;> decide)
    | (intros; subst_vars; decide)
    | (intros; subst_vars; rename_i x _; by_cases hxt : x = tc <;> simp_all [List.countP_cons])

/-- The quiet edge from the delivery to the reader's wait, on the run's own history. -/
theorem quiet_edge_on_run (σ : DistState) : ∃ f, Run launch (launch.initial σ) schedule f ∧
    Complete f ∧ QuietCompletionEdge launch f.history d 2 9 ∧ HB launch f.history d 2 9 := by
  obtain ⟨f, r, done', -, hist⟩ := run σ
  have edge : QuietCompletionEdge launch H d 2 9 := by
    refine ⟨WC, tc, 1, 4, 6, WC, R1, W, rfl, by simp [tc], ⟨done, rfl, rfl⟩, ?_, by decide, rfl,
      rfl, rfl, rfl, .inr rfl, .inr ⟨_, .word sig1, .shmem .release, rfl, rfl,
        ⟨by decide, ?_, by simp [Counter.IsBarrier]⟩, ⟨.word sig1, .shmem .release, .shmem .acquire, rfl, rfl, ?_⟩⟩⟩
    · refine ⟨WC, .complete tc, WC, .delivered WC, 1, .shmem .release, .ge, 1, .shmem .acquire,
        by decide, rfl, rfl, rfl, .inl rfl, by simp [Counter.IsBarrier], ?_, ?_⟩
      · intro k x lo hi hx
        obtain rfl : k = 3 := by omega
        simp [H] at hx; subst hx; simp [Occurrence.onlyAddsTo]
      · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires]
    · intro k x lo hi hx
      obtain rfl | rfl : k = 7 ∨ k = 8 := by omega
      all_goals
        simp [H] at hx; subst hx
        intro k m h; cases k <;> cases m <;> simp_all [Occurrence.access]
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, launch, d, R1, Agent.rankOf]
  refine ⟨f, r, done', ?_⟩
  rw [hist]
  exact ⟨edge, .single ⟨_, _, rfl, rfl, by decide, .inr (.inr (.inr (.inr (.inr (.inr edge)))))⟩⟩

#axiomsClean run
#axiomsClean quiet_edge_on_run

end VeriTile.Tests.LitC06Run
