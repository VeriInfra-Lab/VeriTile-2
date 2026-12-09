import bench.dist.tutorials.T01.Proofs.OriginalLaunch
import VeriTile.Staging.Dist.JudgmentSpec
/-! Races on the compiled original T01 launch under equality waits (#1375).

On `originalHostLaunch .eq physicalWriter` from `hostState` (the geometry and
initial state of `hostLaunch_drf`), the runs of `OriginalLaunch` end in two data
races between PE0 CTA0 and PE1 CTA16:

* race B, after twelve choices: the producer's system-release SET of the PE1
  signal word (T01:109-116) and the consumer's gpu-acquire wait on that word
  (T01:126-133);
* race A, after thirteen choices: the producer's plain store of the PE1 queue
  tile (T01:102-104) and the consumer's plain load of it (T01:135).

Hence the launch is not `DRF`, not `DetRaceFree` and not `Safe`.

Scope of the result. The races come from the model's scope reading (E-CU2):
a `gpu` scope covers no pair of agents on different ranks, so the consumer's
acquire pairs with no release of the producer (`Mode.Pairs`), and the two signal
accesses are not atomic for each other (`Mode.AtomicFor`). The no-order lemma
`first_stays` uses only that fact about the consumer's acquires, besides the
singleton CTA rosters and the absence of deliveries. In the fixed launch only
Appendix A change 1 (`gpu` to `sys` waits) restores an edge: `__fence` gives no
synchronization edge (W2) and the token dependency of change 3 is not an HB
edge. So this result shows that the judgment detects the scope defect; it does
not separate source defects 2 and 3, and it says nothing about hardware. It is
stated for `hostState` and the EQ reading only. -/
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Original
open VeriTile.Bench.T01 VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput

/-! ## No happens-before edge leaves the first of two agents -/

/-- An occurrence of agent `a`, or of agent `b` whose acquires pair with no
release of `a`. -/
def Side (l : Launch Q) (a b : Agent) (x : Occurrence) : Prop :=
  (x.program? = some a ∧ ∀ e, x.event? = some e → e.1 = a) ∨
  (x.program? = some b ∧ ∀ e, x.event? = some e → e.1 = b ∧
    ∀ c m', e.2.acquireOf? = some (c, m') → ∀ p m, ¬ Mode.Pairs l.reach p a b m m')

theorem first_direct {l : Launch Q} {h : History} {a b : Agent} {p : Addr} (ne : a ≠ b)
    (sides : ∀ x ∈ h, Side l a b x)
    (roster : ∀ c ms, l.roster c = some ms → ∀ u ∈ ms, ∀ v ∈ ms, u = v)
    {i j : Nat} (edge : DirectHB l h p i j) (hi : (h[i]? >>= Occurrence.program?) = some a) :
    (h[j]? >>= Occurrence.program?) = some a := by
  obtain ⟨x, y, hx, hy, _, kind⟩ := edge
  rw [hx] at hi
  change x.program? = some a at hi
  rw [hy]; change y.program? = some a
  have xa : ∀ e, x.event? = some e → e.1 = a := by
    rcases sides x (List.mem_of_getElem? hx) with ⟨_, h⟩ | ⟨hb, _⟩
    · exact h
    · rw [hi] at hb; exact absurd (Option.some.inj hb) ne
  rcases sides y (List.mem_of_getElem? hy) with ⟨ya, _⟩ | ⟨yb, yB⟩
  · exact ya
  exfalso
  rcases kind with po | round | delivery | sync | count | m6 | quiet
  · obtain ⟨c, xc, yc⟩ := po
    rw [hi] at xc; rw [yb] at yc
    exact ne ((Option.some.inj xc).trans (Option.some.inj yc).symm)
  · obtain ⟨c, u, v, _, _, members, _, _, ros, _, um, vm, _, _, _, eu, ev, _⟩ := round
    rw [hx] at eu; rw [hy] at ev
    have hu := xa _ eu
    have hv := (yB _ ev).1
    simp only at hu hv
    exact ne (hu.symm.trans ((roster c members ros u um v vm).trans hv))
  · obtain ⟨_, _, _, rfl⟩ := delivery
    simp [Occurrence.program?] at yb
  · obtain ⟨u, v, _, _, xu, yv, _, _, c', m1, m2, _, acq, pairs⟩ := sync
    rw [xa u xu, (yB v yv).1] at pairs
    exact (yB v yv).2 _ _ acq p m1 pairs
  · obtain ⟨u, _, v, c, _, m, _, _, m', _, src, _, dst, _, _, _, pairs⟩ := count
    rw [hx] at src; rw [hy] at dst
    have yv := yB _ dst
    have hu : u = a := xa _ src
    have hv : v = b := yv.1
    rw [hu, hv] at pairs
    exact yv.2 c m' rfl p m pairs
  · obtain ⟨_, _, _, _, _, _, del, _⟩ := m6
    rw [hx] at del; cases del
    simp [Occurrence.program?] at hi
  · obtain ⟨_, _, _, _, _, _, _, _, del, _⟩ := quiet
    rw [hx] at del; cases del
    simp [Occurrence.program?] at hi

/-- Happens-before from an occurrence of `a` stays with `a`. -/
theorem first_stays {l : Launch Q} {h : History} {a b : Agent} {p : Addr} (ne : a ≠ b)
    (sides : ∀ x ∈ h, Side l a b x)
    (roster : ∀ c ms, l.roster c = some ms → ∀ u ∈ ms, ∀ v ∈ ms, u = v)
    {i j : Nat} (hb : HB l h p i j) (hi : (h[i]? >>= Occurrence.program?) = some a) :
    (h[j]? >>= Occurrence.program?) = some a := by
  induction hb with
  | single e => exact first_direct ne sides roster e hi
  | tail _ e ih => exact first_direct ne sides roster e ih

theorem first_unordered {l : Launch Q} {h : History} {a b : Agent} {p : Addr} (ne : a ≠ b)
    (sides : ∀ x ∈ h, Side l a b x)
    (roster : ∀ c ms, l.roster c = some ms → ∀ u ∈ ms, ∀ v ∈ ms, u = v)
    {i j : Nat} (hi : (h[i]? >>= Occurrence.program?) = some a)
    (hj : (h[j]? >>= Occurrence.program?) = some b) : ¬ HB l h p i j := fun hb => by
  rw [first_stays ne sides roster hb hi] at hj
  exact ne (Option.some.inj hj)

/-! ## The two runs satisfy the hypotheses -/

theorem launch_roster : ∀ c ms, launch.roster c = some ms → ∀ u ∈ ms, ∀ v ∈ ms, u = v := by
  intro c ms h u hu v hv
  cases c <;> simp [launch, originalHostLaunch] at h
  subst h
  simp only [List.mem_singleton] at hu hv
  rw [hu, hv]

/-- The consumer's gpu acquire pairs with nothing of the producer (E-CU2). -/
theorem gpu_no_pairs (p : Addr) (m : Mode) :
    ¬ Mode.Pairs launch.reach p producer0 consumer0 m (.atomic .gpu .acquire) := by
  cases m <;> simp [Mode.Pairs, Scope.covers, Agent.rankOf, producer0, consumer0]

/-- Every occurrence so far belongs to the producer, or to the consumer with gpu acquires. -/
def Sides (s : Config PC) : Prop := ∀ x ∈ s.history, Side launch producer0 consumer0 x

theorem sides_seg {s : Config PC} {a : Agent} {cut : CutResult}
    (h : Sides s) (ha : a = producer0 ∨ a = consumer0) : Sides (afterSeg s a cut) := by
  simp only [Sides, afterSeg, List.mem_append, List.mem_singleton]
  rintro x (hx | rfl)
  · exact h x hx
  · rcases ha with rfl | rfl
    · exact .inl ⟨rfl, by simp [Occurrence.event?]⟩
    · exact .inr ⟨rfl, by simp [Occurrence.event?]⟩

theorem sides_fire {s : Config PC} {a : Agent} {e : Emission} {m : DistState} {k : PC}
    (h : Sides s) (he : e.actor = a)
    (side : a = producer0 ∨ (a = consumer0 ∧
      ∀ c m', e.event.acquireOf? = some (c, m') → m' = .atomic .gpu .acquire)) :
    Sides (afterFire s a e m k) := by
  simp only [Sides, afterFire, List.mem_append, List.mem_singleton]
  rintro x (hx | rfl)
  · exact h x hx
  · rcases side with rfl | ⟨rfl, acq⟩
    · exact .inl ⟨rfl, by simp [Occurrence.event?, he]⟩
    · refine .inr ⟨rfl, ?_⟩
      simp only [Occurrence.event?, Option.some.injEq]
      rintro _ rfl
      refine ⟨he, fun c m' hm p m => ?_⟩
      rw [acq c m' hm]
      exact gpu_no_pairs p m

theorem sides12 : Sides c12 := by
  have s0 : Sides c0 := by simp [Sides, c0, Launch.initial]
  have pr : producer0 = producer0 ∨ producer0 = consumer0 := .inl rfl
  have s1 : Sides c1 := sides_seg s0 pr
  have s2 : Sides c2 := sides_fire s1 rfl (.inl rfl)
  have s3 : Sides c3 := sides_seg s2 pr
  have s4 : Sides c4 := sides_fire s3 rfl (.inl rfl)
  have s5 : Sides c5 := sides_seg s4 pr
  have s6 : Sides c6 := sides_fire s5 rfl (.inl rfl)
  have s7 : Sides c7 := sides_seg s6 pr
  have s8 : Sides c8 := sides_fire s7 rfl (.inl rfl)
  have s9 : Sides c9 := sides_seg s8 pr
  have s10 : Sides c10 := sides_fire s9 rfl (.inl rfl)
  have s11 : Sides c11 := sides_seg s10 (.inr rfl)
  exact sides_fire s11 rfl (.inr ⟨rfl, by simp [waitFull, gpuWait, Event.acquireOf?]⟩)

theorem sides13 : Sides c13 := sides_seg sides12 (.inr rfl)

/-! ## The races -/

theorem at9 : c12.history[9]? = some (.issued producer0 setFull) := rfl
theorem at11 : c12.history[11]? = some (.issued consumer0 waitFull) := rfl
theorem at2 : c13.history[2]? = some (.segment producer0
    ((Segment.ofStmts producer0 pcut1.evaluated.code).reads c2.mem)
    ((Segment.ofStmts producer0 pcut1.evaluated.code).writes c2.mem)) := rfl
theorem at12 : c13.history[12]? = some (.segment consumer0
    ((Segment.ofStmts consumer0 ccut1.evaluated.code).reads c12.mem)
    ((Segment.ofStmts consumer0 ccut1.evaluated.code).writes c12.mem)) := rfl

/-- Race B: the SET 1 of PE1 `signal[0]` (system release) and the EQ1 wait of
PE1 CTA16 on it (gpu acquire) are unordered and not atomic for each other. -/
theorem race_signal : DataRace launch c12.history := by
  refine ⟨9, 11, .issued producer0 setFull, .issued consumer0 waitFull, peerSignal, .store, .load,
    .atomic .sys .release, .atomic .gpu .acquire, by decide, at9, at11, ?_, ?_, Or.inl rfl, ?_, ?_⟩
  · simp [Occurrence.access, setFull, Event.accesses, Bump.accesses, SignalOp.kind]
  · simp [Occurrence.access, waitFull, gpuWait, Event.accesses, peerSignal]
  · simp [Mode.AtomicFor, Occurrence.owner, setFull, waitFull, Scope.covers, Agent.rankOf,
      producer0, consumer0]
  · exact first_unordered (by decide) sides12 launch_roster (by rw [at9]; rfl) (by rw [at11]; rfl)

/-- Race A: the producer's plain store of PE1 `queue[0]` and the consumer's
plain load of it are unordered. -/
theorem race_queue : DataRace launch c13.history := by
  refine ⟨2, 12, _, _, ⟨.global 1, "queue", 0⟩, .store, .load, .plain, .plain, by decide, at2, at12,
    ?_, ?_, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  · exact (payload_cells _).2.mpr ⟨0, rfl⟩
  · exact (copy_cells _).1.mpr ⟨0, rfl⟩
  · exact first_unordered (by decide) sides13 launch_roster (by rw [at2]; rfl) (by rw [at12]; rfl)

/-- Race B on a concrete run of the original launch (twelve choices). -/
theorem original_signal_race :
    ∃ sched f, Run (originalHostLaunch .eq physicalWriter)
      ((originalHostLaunch .eq physicalWriter).initial hostState) sched f ∧
      DataRace (originalHostLaunch .eq physicalWriter) f.history :=
  ⟨_, _, runB, race_signal⟩

/-- Race A on a concrete run of the original launch (thirteen choices). -/
theorem original_queue_race :
    ∃ sched f, Run (originalHostLaunch .eq physicalWriter)
      ((originalHostLaunch .eq physicalWriter).initial hostState) sched f ∧
      DataRace (originalHostLaunch .eq physicalWriter) f.history :=
  ⟨_, _, runA, race_queue⟩

/-- The original launch is not data-race free, at the geometry and initial state
of `hostLaunch_drf`. -/
theorem originalHostLaunch_not_drf : ¬ DRF (originalHostLaunch .eq physicalWriter) hostState :=
  fun drf => drf _ _ runB race_signal

theorem originalHostLaunch_not_detRaceFree :
    ¬ DetRaceFree (originalHostLaunch .eq physicalWriter) hostState :=
  fun det => originalHostLaunch_not_drf det.1

theorem originalHostLaunch_not_safe : ¬ Safe (originalHostLaunch .eq physicalWriter) hostState :=
  fun safe => originalHostLaunch_not_drf safe.2.1

#axiomsClean original_signal_race
#axiomsClean original_queue_race
#axiomsClean originalHostLaunch_not_drf
#axiomsClean originalHostLaunch_not_detRaceFree
#axiomsClean originalHostLaunch_not_safe
#print_trust_assumptions originalHostLaunch_not_drf
#print_trust_assumptions original_queue_race

end VeriTile.Bench.T01.Original
