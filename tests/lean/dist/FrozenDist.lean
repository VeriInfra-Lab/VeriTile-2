import tests.lean.dist.ScopeCheck
import tests.lean.dist.WaitMonotone
import VeriTile.Dist.ThreadGuard

/-! Concrete witnesses for signed Dist statements retained on #834. -/
namespace VeriTile.Tests.FrozenDist
open VeriTile.Dist

private def cta0 : Cta := ⟨0, [0]⟩
private def cta1 : Cta := ⟨0, [1]⟩
private def running (c : Cta) (tid : Nat) := c = cta1 ∧ tid = 2

theorem lifetimes :
    (Space.global 1).live running ∧ ¬ (Space.shared cta0).live running ∧
    ¬ (Space.local cta1 1).live running ∧ (Space.local cta1 2).live running := by
  refine ⟨Space.live_of_lifetime_kernel rfl, Space.not_live_of_cta_ended (c := cta0) rfl ?_,
    Space.not_live_local_of_thread_ended (by simp [running]), ⟨rfl, rfl⟩⟩
  intro t h
  exact (by decide : cta0 ≠ cta1) h.1

theorem selectedThread :
    (∃! t, (ThreadGuard.tidEq 2).Runs 4 t) ∧ (ThreadGuard.tidEq 2).Runs 4 2 ∧
    ¬ (ThreadGuard.tidEq 2).Runs 4 3 := by
  exact ⟨ThreadGuard.existsUnique_runs_tidEq (by decide), by simp [ThreadGuard.Runs, ThreadGuard.tidEq], by simp [ThreadGuard.Runs, ThreadGuard.tidEq]⟩

theorem widerScope :
    Scope.gpu.covers (.thread cta0 0 1) (.thread cta0 0 2) :=
  Scope.covers_mono (s := .cta) (by decide) (by decide)

open WaitMonotone (flag raise incr zero)
private theorem orderedSets : (.word flag : Counter).SetsMonotone zero [raise, incr] := by
  intro pre x post b split bump _ set
  rcases pre with _ | ⟨a, _ | ⟨c, rest⟩⟩ <;> simp at split
  · obtain ⟨rfl, rfl⟩ := split
    cases bump
    decide
  · obtain ⟨rfl, rfl, rfl⟩ := split
    cases bump
    cases set

theorem growingWord :
    let c := Counter.word flag
    c.value zero [raise] = 1 ∧ c.value zero [raise, incr] = 2 ∧
    c.value zero [raise] ≤ c.value zero [raise, incr] ∧ Cmp.ge.holds (c.value zero [raise, incr]) 1 :=
  ⟨rfl, rfl, Counter.mono orderedSets ⟨[incr], rfl⟩,
    Counter.ge_stable (pre := [raise]) orderedSets ⟨[incr], rfl⟩ (Nat.le_refl 1)⟩

private def src : Addr := ⟨.global 0, "input", 4⟩
private def dst : Addr := ⟨.global 1, "output", 8⟩
private def put : Transfer := ⟨[src], [dst], true,
  some ⟨.delivered (.rank 0), .add, 1, .atomic .sys .release⟩⟩
private def donePut : Agent × Event := (.rank 0, .complete put)
private def takeCount : Agent × Event :=
  (.rank 1, .wait (.delivered (.rank 0)) .ge 1 (.atomic .sys .acquire))

theorem pendingAndConflict :
    InFlight [(.rank 0, .initiate put)] dst ∧
    Conflict donePut (.rank 1, .access .load dst .plain) := by
  refine ⟨inFlight_of_initiate (a := .rank 0) (t := put) (by decide) ?_ (by decide),
    conflict_complete (kind := .load) (p := dst) (mode := .plain) (by decide) (by decide)⟩
  intro x hx
  obtain rfl := List.mem_singleton.mp hx
  decide

theorem completionEdge :
    let x := donePut
    let y := takeCount
    (∃ b m, put.completion = some b ∧ y.2.acquireOf? = some (b.counter, m)) ∧
    Scope.sys.covers x.1 y.1 ∧ Scope.sys.covers x.1 y.1 := by
  have edge : SyncEdge .ownRank dst donePut takeCount :=
    ⟨.delivered (.rank 0), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
  exact ⟨SyncEdge.of_complete edge, SyncEdge.covers edge rfl rfl⟩

/-- The release and acquire belong to different CTAs of the same GPU. -/
theorem gpuCompletionCoverage :
    Scope.gpu.covers (.cta cta0) (.cta cta1) ∧ ¬ Scope.cta.covers (.cta cta0) (.cta cta1) := by
  let localDst : Addr := ⟨.global 0, "output", 8⟩
  let transfer : Transfer := ⟨[src], [localDst], true,
    some ⟨.delivered (.rank 0), .add, 1, .atomic .gpu .release⟩⟩
  let writer : Agent × Event := (.cta cta0, .complete transfer)
  let reader : Agent × Event :=
    (.cta cta1, .wait (.delivered (.rank 0)) .ge 1 (.atomic .gpu .acquire))
  have edge : SyncEdge .ownRank localDst writer reader := by
    refine ⟨.delivered (.rank 0), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, writer, reader,
      Agent.rankOf, cta0, cta1]
  exact ⟨(SyncEdge.covers edge rfl rfl).1, by decide⟩

private def store (m : Mode) : Agent × Event := (.rank 0, .access .store flag m)
private def load (m : Mode) : Agent × Event := (.rank 1, .access .load flag m)

theorem badModes :
    ¬ SyncEdge .ownRank flag (store (.atomic .sys .release)) (load (.atomic .gpu .acquire)) ∧
    ¬ SyncEdge .ownRank flag (store .plain) (load (.atomic .sys .acquire)) ∧
    Conflict (store .plain) (load (.atomic .sys .acquire)) ∧
    Conflict (store (.atomic .sys .release)) (load (.shmem .acquire)) := by
  refine ⟨not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl (by decide),
    not_syncEdge_of_plain (c := .word flag) (Or.inl rfl), ?_, ?_⟩
  · exact conflict_of_plain (kind := .store) (kind' := .load) (p := flag)
      (mode := .atomic .sys .acquire) (by decide) (by decide) (Or.inl rfl)
  · exact conflict_of_atomic_of_shmem (kind := .store) (kind' := .load) (p := flag)
      (s := .sys) (o := .release) (o' := .acquire) (by decide) (by decide) (Or.inl rfl)

private def rankPair (s : Scope) : ScopeReliance :=
  ⟨flag, (.rank 0, .bump ⟨.word flag, .set, 1, .atomic .sys .release⟩),
    (.rank 1, .wait (.word flag) .eq 1 (.atomic s .acquire))⟩

theorem scopeSwitch :
    scopeConsistent .ownRank [rankPair .gpu] = false ∧
    scopeConsistent .ownRank [rankPair .sys] = true :=
  ⟨scopeConsistent_crossRankGpu, scopeConsistent_crossRankSys⟩

/-- Inspect two registered assumptions with different classes; neither proposition is assumed. -/
theorem registeredClasses :
    TrustAssumptions.notify_atomic_release.assumptionClass = .semanticSource ∧
    TrustAssumptions.documented_atomic_update_lowering.assumptionClass = .translationCorrectness ∧
    "Triton-distributed tutorial 01" ∈ TrustAssumptions.notify_atomic_release.affectedKernels ∧
    TrustAssumptions.notify_atomic_release.name ≠ TrustAssumptions.documented_atomic_update_lowering.name :=
  ⟨rfl, rfl, by decide, by decide⟩

end VeriTile.Tests.FrozenDist
