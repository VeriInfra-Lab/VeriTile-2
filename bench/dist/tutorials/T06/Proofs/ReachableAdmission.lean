import bench.dist.tutorials.T06.Proofs.FourJudgment
import bench.dist.tutorials.T06.Proofs.StreamSafety

/-! `Call.RunAdmitted` on every reachable history of the three T06 launches
whose barrier proxies run the unsigned §5.9 plan: `WorldBarrier.launch`,
`ReturnToReader.launch` and `FourStream.launch`. Each extends the phase launch
by quiet events only (`PlanExtension`), and its proxies' segments access no cell. -/

namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist VeriTile.Dist.HostBarrier
open private fireHistory from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private proxyPrefix owners from bench.dist.tutorials.T06.Proofs.PhaseSafety

/-- A proxy whose segments read and write no cell leaves only empty segments. -/
private theorem empty_segments {l : Launch Nat} {init cs f} (r : Fin 4)
    (idle : ∀ pc σ, ((l.program (proxy r)).segment pc).reads σ = ∅ ∧
      ((l.program (proxy r)).segment pc).writes σ = ∅)
    (run : Run l (l.initial init) cs f) :
    ∀ R W, Occurrence.segment (proxy r) R W ∈ f.history → R = ∅ ∧ W = ∅ := by
  let prop (s : Config Nat) := ∀ R W, Occurrence.segment (proxy r) R W ∈ s.history → R = ∅ ∧ W = ∅
  have advance {s z : Config Nat} {c} (prev : prop s) (one : step l s c z) : prop z := by
    intro R W mem
    cases one with
    | segment atPC code owned access eval =>
      obtain h|h := List.mem_append.mp mem
      · exact prev _ _ h
      · simp only [List.mem_singleton, Occurrence.segment.injEq] at h
        obtain ⟨rfl,rfl,rfl⟩ := h
        rw [code]
        exact idle _ _
    | fire atPC owner group =>
      rw [fireHistory group] at mem
      obtain h|h := List.mem_append.mp mem
      · exact prev _ _ h
      · obtain ⟨_,_,eq⟩ := List.mem_map.mp h; cases eq
    | deliver =>
      obtain h|h := List.mem_append.mp mem
      · exact prev _ _ h
      · simp at h
  have go {s z : Config Nat} {cs} (rr : Run l s cs z) (h : prop s) : prop z := by
    induction rr with
    | nil => exact h
    | cons one _ ih => exact ih (advance h one)
  exact go run (by simp [prop,Launch.initial])

/-- An issued event at history index i is exactly the next entry in this
agent's projected program. Indices count its own earlier emissions only. -/
private theorem next_event {h : List Occurrence} {i : Nat} {a : Agent} {x : Emission} (atI : h[i]? = some (.issued a x)) :
    (agentEvents a h)[(agentEvents a (h.take i)).length]? = some x.event := by
  obtain ⟨lt, hi⟩ := List.getElem?_eq_some_iff.mp atI
  have eqn := List.take_append_drop i h
  rw [List.drop_eq_getElem_cons lt,hi] at eqn
  conv_lhs => arg 1; rw [← eqn]
  simp [agentEvents]

private theorem one_plan {w extra l} (ext : PlanExtension w extra l) {init cs f} (r : Fin 4)
    (run : Run l (l.initial init) cs f)
    (own : ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a)
    (empty : ∀ R W, Occurrence.segment (proxy r) R W ∈ f.history → R = ∅ ∧ W = ∅) :
    (call Bool.true r).RunsPlanFirst (plan Bool.true r) f.history := by
  have px : (call Bool.true r).proxy = proxy r := rfl
  have shape : plan Bool.true r = ranks.map waitFor ++ [arrive,waitAll] := (plans r).1
  have pre : agentEvents (proxy r) f.history <+: plan Bool.true r ++ extra (proxy r) := by
    rw [shape]; exact proxy_program_prefix ext run r
  constructor
  · intro i a e hit act
    have owner : e.actor = a := own (.issued a e) (List.getElem?_eq_some_iff.mp hit |> fun hh => List.mem_iff_getElem.mpr ⟨i,hh.1,hh.2⟩) a rfl
    exact owner.symm.trans act
  · intro i x hit prog bound
    rw [px] at prog bound
    cases x with
    | delivered => trivial
    | segment a R W =>
      cases Option.some.inj prog
      exact empty R W (List.mem_iff_getElem.mpr ⟨i,(List.getElem?_eq_some_iff.mp hit).1,(List.getElem?_eq_some_iff.mp hit).2⟩)
    | issued a e =>
      cases Option.some.inj prog
      have owner : e.actor = _ := own (.issued (proxy r) e) (List.mem_iff_getElem.mpr ⟨i,(List.getElem?_eq_some_iff.mp hit).1,(List.getElem?_eq_some_iff.mp hit).2⟩) (proxy r) rfl
      refine ⟨owner,?_⟩
      have h := next_event hit
      obtain ⟨more,eqn⟩ := pre
      have lt := (List.getElem?_eq_some_iff.mp h).1
      rw [px]
      rw [← List.getElem?_append_left (l₂ := extra (proxy r)) (by omega), ← eqn,
        List.getElem?_append_left lt]
      exact h

private def arrival (y : Agent × Event) : Bool :=
  match y.2.bump?.map (·.counter) with
  | some (Counter.phase ..) | some (Counter.rendezvous ..) => Bool.true
  | _ => Bool.false

private theorem at_most_one {w extra l} (ext : PlanExtension w extra l) {init cs f} (r : Fin 4)
    (run : Run l (l.initial init) cs f)
    (own : ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a) :
    barrierArrivals (proxy r) f.history ≤ 1 := by
  have pre := proxyPrefix ext run own r
  have h := List.IsPrefix.countP_le (p := arrival) pre
  have quiet : ((extra (proxy r)).map (proxy r, ·)).countP arrival = 0 := by
    refine List.countP_eq_zero.mpr fun y hy => ?_
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hy
    rcases ext.quiet _ e he with ⟨b, rfl, nb⟩ | ⟨c, cmp, n, m, rfl, -⟩
    · simp only [arrival, Event.bump?, Option.map_some]
      cases hc : b.counter <;> simp_all [Counter.IsBarrier]
    · simp [arrival, Event.bump?]
  have one : ((ranks.map waitFor ++ [arrive,waitAll] ++ extra (proxy r)).map (proxy r, ·)).countP arrival = 1 := by
    rw [List.map_append, List.countP_append, quiet]
    fin_cases r <;> decide
  rw [one,List.countP_filter] at h
  simpa only [barrierArrivals, Machine.trace, arrival, Bool.and_comm] using h

private theorem of_mem {k} (hk : k ∈ world Bool.true) : ∃ r : Fin 4, k = call Bool.true r := by
  simp only [world,ranks,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at hk
  rcases hk with rfl|rfl|rfl|rfl
  exacts [⟨0,rfl⟩,⟨1,rfl⟩,⟨2,rfl⟩,⟨3,rfl⟩]

/-- Admission on any reachable history of a quiet extension of the phase
launch with `.ownRank` reach whose proxies' segments access no cell. -/
private theorem admission_of {w extra l} (ext : PlanExtension w extra l) {init cs f} (r : Fin 4)
    (run : Run l (l.initial init) cs f)
    (own : ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a)
    (idle : ∀ (q : Fin 4) pc σ, ((l.program (proxy q)).segment pc).reads σ = ∅ ∧
      ((l.program (proxy q)).segment pc).writes σ = ∅)
    (reach : l.reach = .ownRank)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true r).RunAdmitted (world Bool.true) issued round l f.history := by
  refine ⟨admitted r joins, ?_, reach, by rw [ext.roster]; rfl, ?_⟩
  · intro k hk; obtain ⟨q,rfl⟩ := of_mem hk
    exact one_plan ext q run own (empty_segments q (idle q) run)
  · intro k hk; obtain ⟨q,rfl⟩ := of_mem hk; exact at_most_one ext q run own

/-- On every reachable prefix of the four-rank phase launch `WorldBarrier.launch`
(the K12 puts and the four proxies, cited by `BarrierOrder`, `BarrierSweep` and
`WorldRun`), the unsigned §5.9 team follows its plan and each proxy arrives at
most once. The registered B3(b) joins supply the host-side part of admission. -/
theorem reachable_admission {w init cs f} (r : Fin 4)
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true r).RunAdmitted (world Bool.true) issued round (launch Bool.true w) f.history :=
  admission_of (extra := fun _ => [])
    ⟨rfl, rfl, rfl, fun _ _ h => (List.not_mem_nil h).elim, fun _ _ _ => by simp only [List.append_nil]; rfl⟩
    r run (owners run) (fun _ _ _ => ⟨rfl, rfl⟩) rfl joins

#axiomsClean reachable_admission
#print_trust_assumptions reachable_admission
end VeriTile.Bench.T06.WorldBarrier

namespace VeriTile.Bench.T06.ReturnToReader
open VeriTile.Dist VeriTile.Dist.HostBarrier WorldBarrier
open private extended all_paths from bench.dist.tutorials.T06.Proofs.StreamSafety

/-- On every reachable prefix of the PE3 return-to-reader launch, for either
final reader, the unsigned §5.9 team follows its plan and each proxy arrives at
most once; the barrier proxy's marker release after its GE4 wait is on no
barrier counter. The registered B3(b) joins supply the host-side part. -/
theorem reachable_admission {tma w init cs f} (r : Fin 4)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true r).RunAdmitted (world Bool.true) issued round (launch tma w) f.history :=
  admission_of (extended tma w) r run (all_paths run).2
    (fun q _ _ => by
      have apart : proxy q ≠ reader := by fin_cases q <;> decide
      simp [launch, apart, WorldBarrier.launch]
      exact ⟨rfl, rfl⟩)
    rfl joins

#axiomsClean reachable_admission
#print_trust_assumptions reachable_admission
end VeriTile.Bench.T06.ReturnToReader

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Dist.HostBarrier WorldBarrier
open private all_paths extended from bench.dist.tutorials.T06.Proofs.FourSafety
open private proxyRole from bench.dist.tutorials.T06.Proofs.FourStream

/-- On every reachable prefix of the four-rank, one-word K12-to-reader
launch, the unsigned §5.9 team follows its plan and each proxy arrives at
most once. The repaired host's registered B3(b) joins supply the host-side
part of admission. The earlier K11 invocations are separate launches. -/
theorem reachable_admission {tma w init cs f} (r : Fin 4)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true r).RunAdmitted (world Bool.true) issued round (launch tma w) f.history :=
  admission_of (extended tma w) r run (all_paths run).2
    (fun _ _ _ => by simp [launch,proxyRole,WorldBarrier.launch]; exact ⟨rfl,rfl⟩) rfl joins

#axiomsClean reachable_admission
#print_trust_assumptions reachable_admission
end VeriTile.Bench.T06.FourStream
