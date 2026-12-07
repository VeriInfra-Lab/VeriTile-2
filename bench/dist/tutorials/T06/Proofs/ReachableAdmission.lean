import bench.dist.tutorials.T06.Proofs.FourJudgment

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Dist.HostBarrier WorldBarrier
open private all_paths extended extra from bench.dist.tutorials.T06.Proofs.FourSafety
open private role proxyRole from bench.dist.tutorials.T06.Proofs.FourStream
open private fireHistory from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private proxyPrefix from bench.dist.tutorials.T06.Proofs.PhaseSafety

/-- The PID-16 host proxy has no memory footprint, including its stream handoff. -/
private theorem empty_segments {tma w init cs f} (r : Fin 4)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) :
    ∀ R W, Occurrence.segment (proxy r) R W ∈ f.history → R = ∅ ∧ W = ∅ := by
  let prop (s : Config Nat) := ∀ R W, Occurrence.segment (proxy r) R W ∈ s.history → R = ∅ ∧ W = ∅
  have advance {s z : Config Nat} {c} (prev : prop s) (one : step (launch tma w) s c z) : prop z := by
    intro R W mem
    cases one with
    | segment atPC code owned access eval =>
      obtain h|h := List.mem_append.mp mem
      · exact prev _ _ h
      · simp only [List.mem_singleton, Occurrence.segment.injEq] at h
        obtain ⟨rfl,rfl,rfl⟩ := h
        rw [code]
        simp [launch,proxyRole,WorldBarrier.launch]
        exact ⟨rfl,rfl⟩
    | fire atPC owner group =>
      rw [fireHistory group] at mem
      obtain h|h := List.mem_append.mp mem
      · exact prev _ _ h
      · obtain ⟨_,_,eq⟩ := List.mem_map.mp h; cases eq
    | deliver =>
      obtain h|h := List.mem_append.mp mem
      · exact prev _ _ h
      · simp at h
  have go {s z : Config Nat} {cs} (rr : Run (launch tma w) s cs z) (h : prop s) : prop z := by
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

private theorem one_plan {tma w init cs f} (r : Fin 4)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) :
    (call Bool.true r).RunsPlanFirst (plan Bool.true r) f.history := by
  have owners := (all_paths run).2
  have px : (call Bool.true r).proxy = proxy r := rfl
  have shape : plan Bool.true r = ranks.map waitFor ++ [arrive,waitAll] := (plans r).1
  have pre : agentEvents (proxy r) f.history <+: plan Bool.true r ++ extra (proxy r) := by
    rw [shape]; exact proxy_program_prefix (extended tma w) run r
  constructor
  · intro i a e hit act
    have own : e.actor = a := owners (.issued a e) (List.getElem?_eq_some_iff.mp hit |> fun hh => List.mem_iff_getElem.mpr ⟨i,hh.1,hh.2⟩) a rfl
    exact own.symm.trans act
  · intro i x hit prog bound
    rw [px] at prog bound
    cases x with
    | delivered => trivial
    | segment a R W =>
      cases Option.some.inj prog
      exact empty_segments r run R W (List.mem_iff_getElem.mpr ⟨i,(List.getElem?_eq_some_iff.mp hit).1,(List.getElem?_eq_some_iff.mp hit).2⟩)
    | issued a e =>
      cases Option.some.inj prog
      have own : e.actor = _ := owners (.issued (proxy r) e) (List.mem_iff_getElem.mpr ⟨i,(List.getElem?_eq_some_iff.mp hit).1,(List.getElem?_eq_some_iff.mp hit).2⟩) (proxy r) rfl
      refine ⟨own,?_⟩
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

private theorem at_most_one {tma w init cs f} (r : Fin 4)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) :
    barrierArrivals (proxy r) f.history ≤ 1 := by
  have pre := proxyPrefix (extended tma w) run (all_paths run).2 r
  have h := List.IsPrefix.countP_le (p := arrival) pre
  have one : ((ranks.map waitFor ++ [arrive,waitAll] ++ extra (proxy r)).map (proxy r, ·)).countP arrival = 1 := by
    fin_cases r <;> decide
  rw [one,List.countP_filter] at h
  simpa only [barrierArrivals, Machine.trace, arrival, Bool.and_comm] using h

private theorem of_mem {k} (hk : k ∈ world Bool.true) : ∃ r : Fin 4, k = call Bool.true r := by
  simp only [world,ranks,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at hk
  rcases hk with rfl|rfl|rfl|rfl
  exacts [⟨0,rfl⟩,⟨1,rfl⟩,⟨2,rfl⟩,⟨3,rfl⟩]

/-- On every reachable prefix of the four-rank, one-word K12-to-reader
launch, the unsigned §5.9 team follows its plan and each proxy arrives at
most once. The repaired host's registered B3(b) joins supply the host-side
part of admission. The earlier K11 invocations are separate launches. -/
theorem reachable_admission {tma w init cs f} (r : Fin 4)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true r).RunAdmitted (world Bool.true) issued round (launch tma w) f.history := by
  refine ⟨admitted r joins, ?_, rfl, rfl, ?_⟩
  · intro k hk; obtain ⟨q,rfl⟩ := of_mem hk; exact one_plan q run
  · intro k hk; obtain ⟨q,rfl⟩ := of_mem hk; exact at_most_one q run

#axiomsClean reachable_admission
#print_trust_assumptions reachable_admission
end VeriTile.Bench.T06.FourStream
