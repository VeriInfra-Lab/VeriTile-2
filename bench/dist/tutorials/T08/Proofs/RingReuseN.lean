import bench.dist.tutorials.T08.Proofs.RingReuse

/-! General single-node, `N`-PE (`N ≥ 2`) non-mesh host route for T08 part 4
(#1184, building on #1173's `RingReuse`). Reuses `RingReuse.proxy`,
`RingReuse.arrival`, and `RingReuse.depart`.

For any `N ≥ 2` PEs on one node across two calls to `RS:828`:
1. `reuse_planN`: each PE's second-call entry covers its own earlier same-stream
   reset (`RS:106`), stage-0 CE peer copy (`RS:277`), stage-0 driver SET
   (`RS:280`), and every intermediate stage's CE copy (`RS:279.stage*`) and
   driver SET (`RS:280.stage*`). Moving `RS:106` to an unjoined stream drops it
   from coverage. With the empty `Issued` map for these host actions, the team
   emits zero device-delivery waits, and the barrier plans are
   `[arrival, depart N]` then `[arrival, depart (2 * N)]`.
2. `teamN_admitted`: every PE `r < N` satisfies `Call.TeamAdmitted`.
3. `roundsN`: for any `N ≥ 2` and any partial second-round arrival count
   `k < N`, the public S4 scheduler executes round 1 (all `N` arrivals and `N`
   departs at `N`), advances `k` proxies into round 2 to count `N + k` where
   **no** proxy can fire `depart (2 * N)`, and then completes the remaining
   `N - k` arrivals and all `N` round-2 departs at `2 * N`, preserving `σ`.
4. `omitSecondArrival_blocks_round2`: negative mutation theorem — if PE 0 drops
   its second `RS:828` barrier call (`launchNOmitSecondArrival`), then across
   **every** schedule and **every** reachable state, the rendezvous counter
   stays strictly below `2 * N` and `depart (2 * N)` can never fire for any PE.

The word memory is arbitrary; peer copies, CUDA word operations, and K21 are
outside this host-barrier launch. -/

namespace VeriTile.Bench.T08.RingReuseN
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep)
open VeriTile.Bench.T08.RingReuse (proxy arrival depart)

def action (r : Nat) (site : String) (epoch : Nat) : Action :=
  ⟨.cta ⟨r, [0]⟩, site, epoch⟩

private def submit (r s : Nat) (site : String) (epoch : Nat) : HostStep :=
  ⟨[(⟨r, s⟩, action r site epoch)], none⟩

/-- One stage of `reduce_scatter_ring_push_1d_intra_node_ce` (`RS:266-285`) on
PE `r` in an `N`-PE single-node ring. For `N = 2`, this matches `RingReuse`. -/
def stageSteps (N r stage : Nat) : List HostStep :=
  let eqIn := [submit r 0 (if stage == 0 then "RS:268" else s!"RS:268.stage{stage}") 1]
  let red :=
    if stage == 0 then []
    else [submit r 0 (if stage + 1 == N then "RS:270" else s!"RS:270.stage{stage}") 1,
          submit r 0 (if stage + 1 == N then "RS:273" else s!"RS:273.stage{stage}") 1]
  let push :=
    if stage + 1 < N then
      [submit r 0 (if stage == 0 then "RS:277" else s!"RS:279.stage{stage}") 1,
       submit r 0 (if stage == 0 then "RS:280" else s!"RS:280.stage{stage}") 1]
    else []
  eqIn ++ red ++ push

def beforeN (N r resetStream : Nat) : List HostStep :=
  [submit r 0 "RS:828" 1] ++
    ((List.range N).flatMap (stageSteps N r)) ++
    [submit r resetStream "RS:106" 1]

def callN (N r : Nat) (second : Bool) (resetStream : Nat := 0) : Call :=
  let before := if second then beforeN N r resetStream else []
  ⟨r, ⟨r, 0⟩, "RS:828", before ++ [submit r 0 "RS:828" (if second then 2 else 1)],
    before.length, proxy r⟩

def teamN (N : Nat) (second : Bool) : List Call :=
  (List.range N).map (fun r => callN N r second)

def planN (N r : Nat) (second : Bool) : List Event :=
  (callN N r second).plan (teamN N second) (fun _ => []) ⟨0, if second then 2 else 1⟩

private theorem coveredAt_take_append (h1 h2 : List HostStep) :
    ∀ n ≤ h1.length, ∀ s : StreamId, coveredAt (h1 ++ h2) s n = coveredAt h1 s n := by
  intro n
  induction n with
  | zero => intro _ _; rfl
  | succ k ih =>
    intro hle s
    have hlt : k < h1.length := Nat.lt_of_succ_le hle
    have hprev := ih (Nat.le_of_lt hlt)
    simp only [coveredAt, hprev, List.getElem?_append_left hlt]

private theorem coveredAt_no_join (h : List HostStep) (s : StreamId)
    (hno : ∀ st ∈ h, st.join = none) :
    ∀ n ≤ h.length, coveredAt h s n = (h.take n).flatMap (fun st => StreamJoinOrder.submissions s [st]) := by
  intro n
  induction n with
  | zero => intro _; rfl
  | succ k ih =>
    intro hle
    have hlt : k < h.length := Nat.lt_of_succ_le hle
    have hst : h[k]? = some h[k] := List.getElem?_eq_getElem hlt
    have hj : h[k].join = none := hno h[k] (List.getElem_mem hlt)
    rw [coveredAt, ih (Nat.le_of_lt hlt), hst]
    dsimp only
    rw [hj, List.take_succ_eq_append_getElem hlt, List.flatMap_append]
    simp

private theorem beforeN_no_join (N r rs : Nat) : ∀ st ∈ beforeN N r rs, st.join = none := by
  intro st hmem
  simp only [beforeN, List.mem_append, List.mem_singleton, List.mem_flatMap, stageSteps] at hmem
  rcases hmem with (rfl | ⟨stage, _, hst⟩) | rfl
  · rfl
  · rcases hst with (rfl | hred) | hpush
    · rfl
    · split at hred
      · cases hred
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hred
        rcases hred with rfl | rfl <;> rfl
    · split at hpush
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hpush
        rcases hpush with rfl | rfl <;> rfl
      · cases hpush
  · rfl

private theorem callN_true_covered (N r rs : Nat) :
    (callN N r Bool.true rs).covered =
      ((beforeN N r rs).flatMap (fun st => StreamJoinOrder.submissions ⟨r, 0⟩ [st])).dedup := by
  simp only [callN, Call.covered, if_true]
  rw [coveredAt_take_append _ _ _ (Nat.le_refl _) _,
      coveredAt_no_join _ _ (beforeN_no_join N r rs) _ (Nat.le_refl _),
      List.take_length]

private theorem sub_submit_self (r s : Nat) (site : String) (ep : Nat) :
    StreamJoinOrder.submissions ⟨r, 0⟩ [submit r s site ep] =
      if s = 0 then [action r site ep] else [] := by
  by_cases hs : s = 0
  · subst hs; simp [StreamJoinOrder.submissions, submit]
  · simp [StreamJoinOrder.submissions, submit, hs, Ne.symm hs]

private theorem waits_empty_teamN (N : Nat) (second : Bool) :
    (teamN N second).flatMap (·.waits (fun _ => [])) = [] := by
  simp [teamN, Call.waits, Call.issuers]

private theorem rs106_ne_append (p s : String) (hp : 7 ≤ p.toList.length) :
    "RS:106" ≠ p ++ s := by
  intro h
  have hl := congrArg (fun x : String => x.toList.length) h
  dsimp only at hl
  rw [String.toList_append, List.length_append] at hl
  have h6 : ("RS:106" : String).toList.length = 6 := by decide
  omega

private theorem planN_eq (N r : Nat) (second : Bool) :
    planN N r second = [arrival, depart (if second then 2 * N else N)] := by
  rw [planN, Call.plan, waits_empty_teamN]
  simp only [List.nil_append, Frontend.TritonDist.Shmem.Barrier.events,
    Frontend.TritonDist.Shmem.Barrier.counter, teamN, List.length_map, List.length_range,
    arrival, depart]
  cases second <;> simp

/-- General single-node, `N`-PE (`N ≥ 2`) coverage and plan theorem. Each PE's
second-call entry covers its own earlier same-stream reset (`RS:106`), stage-0
CE peer copy (`RS:277`) and driver SET (`RS:280`), plus every intermediate
stage's CE copy and driver SET. Moving the reset to an unjoined stream drops it
from coverage. With the empty `Issued` map, the team emits zero device-delivery
waits and the plans are `[arrival, depart N]` then `[arrival, depart (2 * N)]`. -/
theorem reuse_planN (N r : Nat) (hN : 2 ≤ N) :
    action r "RS:106" 1 ∈ (callN N r Bool.true).covered ∧
    action r "RS:280" 1 ∈ (callN N r Bool.true).covered ∧
    action r "RS:277" 1 ∈ (callN N r Bool.true).covered ∧
    (∀ stage, 0 < stage → stage + 1 < N →
      action r s!"RS:279.stage{stage}" 1 ∈ (callN N r Bool.true).covered ∧
      action r s!"RS:280.stage{stage}" 1 ∈ (callN N r Bool.true).covered) ∧
    action r "RS:106" 1 ∉ (callN N r Bool.true 1).covered ∧
    (teamN N Bool.true).flatMap (·.waits (fun _ => [])) = [] ∧
    planN N r Bool.false = [arrival, depart N] ∧
    planN N r Bool.true = [arrival, depart (2 * N)] := by
  have hmem : ∀ rs x, x ∈ (callN N r Bool.true rs).covered ↔
      ∃ st ∈ beforeN N r rs, x ∈ StreamJoinOrder.submissions ⟨r, 0⟩ [st] := by
    intro rs x
    rw [callN_true_covered, List.mem_dedup, List.mem_flatMap]
  have h0in : 0 ∈ List.range N := List.mem_range.mpr (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_, waits_empty_teamN N Bool.true,
          by simpa using planN_eq N r Bool.false, by simpa using planN_eq N r Bool.true⟩
  · rw [hmem]
    exact ⟨submit r 0 "RS:106" 1, by simp [beforeN], by simp [sub_submit_self]⟩
  · rw [hmem]
    refine ⟨submit r 0 "RS:280" 1, ?_, by simp [sub_submit_self]⟩
    simp only [beforeN, List.mem_append, List.mem_flatMap]
    left; right
    refine ⟨0, h0in, ?_⟩
    have hlt : (0 : Nat) + 1 < N := by omega
    simp [stageSteps, hlt]
  · rw [hmem]
    refine ⟨submit r 0 "RS:277" 1, ?_, by simp [sub_submit_self]⟩
    simp only [beforeN, List.mem_append, List.mem_flatMap]
    left; right
    refine ⟨0, h0in, ?_⟩
    have hlt : (0 : Nat) + 1 < N := by omega
    simp [stageSteps, hlt]
  · intro stage hpos hlt
    have hsin : stage ∈ List.range N := List.mem_range.mpr (by omega)
    have hne0 : (stage == 0) = Bool.false := by
      cases stage with
      | zero => omega
      | succ _ => rfl
    constructor
    · rw [hmem]
      refine ⟨submit r 0 s!"RS:279.stage{stage}" 1, ?_, by simp [sub_submit_self]⟩
      simp only [beforeN, List.mem_append, List.mem_flatMap]
      left; right
      refine ⟨stage, hsin, ?_⟩
      simp [stageSteps, hne0, hlt]
    · rw [hmem]
      refine ⟨submit r 0 s!"RS:280.stage{stage}" 1, ?_, by simp [sub_submit_self]⟩
      simp only [beforeN, List.mem_append, List.mem_flatMap]
      left; right
      refine ⟨stage, hsin, ?_⟩
      simp [stageSteps, hne0, hlt]
  · rw [hmem]
    rintro ⟨st, hst, hx⟩
    simp only [beforeN, List.mem_append, List.mem_singleton, List.mem_flatMap, stageSteps] at hst
    rcases hst with (rfl | ⟨stage, _, hs⟩) | rfl
    · simp only [sub_submit_self, ↓reduceIte, List.mem_singleton, action, Action.mk.injEq] at hx
      exact absurd hx.2.1 (by decide)
    · rcases hs with (rfl | hred) | hpush
      · simp only [sub_submit_self, ↓reduceIte, List.mem_singleton, action, Action.mk.injEq] at hx
        rcases hx with ⟨_, hsite, _⟩
        split at hsite
        · exact absurd hsite (by decide)
        · exact rs106_ne_append "RS:268.stage" (toString stage) (by decide) hsite
      · split at hred
        · cases hred
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at hred
          rcases hred with rfl | rfl <;>
          · simp only [sub_submit_self, ↓reduceIte, List.mem_singleton, action, Action.mk.injEq] at hx
            rcases hx with ⟨_, hsite, _⟩
            split at hsite
            · exact absurd hsite (by decide)
            · first
              | exact rs106_ne_append "RS:270.stage" (toString stage) (by decide) hsite
              | exact rs106_ne_append "RS:273.stage" (toString stage) (by decide) hsite
      · split at hpush
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at hpush
          rcases hpush with rfl | rfl <;>
          · simp only [sub_submit_self, ↓reduceIte, List.mem_singleton, action, Action.mk.injEq] at hx
            rcases hx with ⟨_, hsite, _⟩
            split at hsite
            · exact absurd hsite (by decide)
            · first
              | exact rs106_ne_append "RS:279.stage" (toString stage) (by decide) hsite
              | exact rs106_ne_append "RS:280.stage" (toString stage) (by decide) hsite
        · cases hpush
    · simp only [sub_submit_self] at hx
      simp at hx

private theorem joinsAt_no_join (h : List HostStep) (s : StreamId)
    (hno : ∀ st ∈ h, st.join = none) : ∀ n ≤ h.length, joinsAt h s n = [] := by
  intro n
  induction n with
  | zero => intro _; rfl
  | succ k ih =>
    intro hle
    have hlt : k < h.length := Nat.lt_of_succ_le hle
    have hst : h[k]? = some h[k] := List.getElem?_eq_getElem hlt
    have hj : h[k].join = none := hno h[k] (List.getElem_mem hlt)
    simp [joinsAt, ih (Nat.le_of_lt hlt), hst, hj]

private theorem callN_admitted (N r : Nat) (second : Bool) :
    (callN N r second).Admitted (fun _ => []) where
  streamRank := rfl
  proxyCta := ⟨[1], rfl⟩
  submitted := by
    refine ⟨action r "RS:828" (if second then 2 else 1), ?_⟩
    simp [callN, submit]
  joins := by
    intro u hu
    simp only [Call.joins, callN] at hu
    have hno : ∀ st ∈ (if second then beforeN N r 0 else []) ++
        [submit r 0 "RS:828" (if second then 2 else 1)], st.join = none := by
      intro st hst
      simp only [List.mem_append, List.mem_singleton] at hst
      rcases hst with h1 | rfl
      · cases second
        · cases h1
        · exact beforeN_no_join N r 0 st h1
      · rfl
    have hle : (if second then beforeN N r 0 else []).length ≤
        ((if second then beforeN N r 0 else []) ++
          [submit r 0 "RS:828" (if second then 2 else 1)]).length := by simp
    rw [joinsAt_no_join _ _ hno _ hle] at hu
    cases hu
  localIssuers := by intro _ _ _ h; cases h
  proxyFresh := by intro _ _ _ h; cases h

/-- Every PE `r < N` in the single-node `N`-PE team is `Call.TeamAdmitted`. -/
theorem teamN_admitted (N r : Nat) (hr : r < N) (second : Bool) :
    (callN N r second).TeamAdmitted (teamN N second) (fun _ => []) where
  member := List.mem_map.mpr ⟨r, List.mem_range.mpr hr, rfl⟩
  distinct := by
    have hmap : (teamN N second).map (·.rank) = List.range N := by
      simp [teamN, callN, Function.comp_def]
    rw [hmap]
    exact List.nodup_range
  admitted := by
    intro k hk
    rcases List.mem_map.mp hk with ⟨r', _, rfl⟩
    exact callN_admitted N r' second

/-! ## General-`N` S4 launch and two-round execution -/

private def isProxyBelow (N : Nat) : Agent → Bool
  | .cta ⟨r, [1]⟩ => decide (r < N)
  | _ => Bool.false

/-- The `N`-PE single-node launch runs both dynamic `RS:828` barrier plans
(`planN N r false ++ planN N r true`) on each proxy `proxy r` (`r < N`). -/
def launchN (N : Nat) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
    fun pc _ => match (planN N a.rankOf Bool.false ++ planN N a.rankOf Bool.true)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isProxyBelow N a then some 0 else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => N
  abstractInitial := fun _ => 0
  roster := fun c => if c = .rendezvous 1 then some ((List.range N).map proxy) else none
  cells := w

private def record (s : Config Nat) (r pc : Nat) (e : Event) : Config Nat :=
  let a := proxy r
  { s with history := s.history ++ [.segment a ∅ ∅, .issued a ⟨a, e, .noValue⟩],
           pc := Function.update s.pc a (some (.ready (pc + 1))) }

private def parked (s : Config Nat) (r pc : Nat) (e : Event) : Config Nat :=
  let a := proxy r
  { s with history := s.history ++ [.segment a ∅ ∅],
           pc := Function.update s.pc a (some (.waiting ⟨a, e, .noValue⟩ [] (fun _ => pc + 1))) }

private theorem trace_record (s : Config Nat) (r pc : Nat) (e : Event) :
    (record s r pc e).trace = s.trace ++ [(proxy r, e)] := by
  simp [Machine.trace, record, List.filterMap_append, Occurrence.event?]

private theorem count_parked (l : Launch Nat) (s : Config Nat) (r pc : Nat) (e : Event) :
    (parked s r pc e).count? l.initialCount (.rendezvous 1) =
    s.count? l.initialCount (.rendezvous 1) := by
  simp [Machine.count?, Machine.trace, parked, List.filterMap_append, Occurrence.event?]

private theorem count_record_arrival (l : Launch Nat) (s : Config Nat) (r pc n : Nat)
    (hc : s.count? l.initialCount (.rendezvous 1) = some n) :
    (record s r pc arrival).count? l.initialCount (.rendezvous 1) = some (n + 1) := by
  simp only [Machine.count?, Option.some.injEq] at hc ⊢
  rw [trace_record s r pc arrival]
  unfold Counter.value at hc ⊢
  rw [List.foldl_append, hc]
  rfl

private theorem count_record_depart (l : Launch Nat) (s : Config Nat) (r pc d n : Nat)
    (hc : s.count? l.initialCount (.rendezvous 1) = some n) :
    (record s r pc (depart d)).count? l.initialCount (.rendezvous 1) = some n := by
  simp only [Machine.count?, Option.some.injEq] at hc ⊢
  rw [trace_record s r pc (depart d)]
  unfold Counter.value at hc ⊢
  rw [List.foldl_append, hc]
  rfl

private theorem advanceN (N : Nat) (w : CellWrites) (s : Config Nat) (r pc : Nat) (e : Event)
    (ready : s.pc (proxy r) = some (.ready pc))
    (code : ([arrival, depart N, arrival, depart (2 * N)] : List Event)[pc]? = some e)
    (shape : e = arrival ∨ ∃ n, e = depart n)
    (fire : Fire (launchN N w) (parked s r pc e).toMachine ⟨proxy r, e, .noValue⟩ s.mem s.pending none)
    (empty_ : s.pending = []) :
    step (launchN N w) s (.agent (proxy r)) (parked s r pc e) ∧
    step (launchN N w) (parked s r pc e) (.agent (proxy r)) (record s r pc e) := by
  have hp1 := planN_eq N (proxy r).rankOf Bool.false
  have hp2 := planN_eq N (proxy r).rankOf Bool.true
  simp only [Bool.false_eq_true, ↓reduceIte] at hp1
  simp only [↓reduceIte] at hp2
  constructor
  · convert step.segment (l := launchN N w) ready rfl rfl (by simp [launchN]) rfl using 1
    simp [parked, launchN, hp1, hp2, code, Next.cursor]
  · have eaccess : e.accesses = [] := by rcases shape with rfl | ⟨n, rfl⟩ <;> rfl
    convert step.fire (l := launchN N w) (s := parked s r pc e) (a := proxy r)
      (h := ⟨proxy r, e, .noValue⟩) (t := []) (k := fun _ => pc + 1)
      (by simp [parked]) (by simp [proxy, Agent.within, Agent.cta?])
      (.cons (by simp [Event.AccessibleBy, eaccess]) (by simp [eaccess])
        (by simp [PendingFence, parked, empty_]) fire (.nil _)) using 1
    simp [parked, record, Function.update_idem, List.append_assoc]

private theorem proxy_inj {r1 r2 : Nat} (h : proxy r1 = proxy r2) : r1 = r2 := by
  simp [proxy] at h
  exact h

private def phaseSched (rs : List Nat) : Schedule :=
  rs.flatMap fun r => [.agent (proxy r), .agent (proxy r)]

private def runPhase (pc : Nat) (e : Event) (rs : List Nat) (s : Config Nat) : Config Nat :=
  rs.foldl (fun st r => record st r pc e) s

private theorem run_append {P} {l : Launch P} {s t u : Config P} {sc1 sc2 : Schedule}
    (h1 : Run l s sc1 t) (h2 : Run l t sc2 u) : Run l s (sc1 ++ sc2) u := by
  induction h1 with
  | nil _ => exact h2
  | cons hs _ ih => exact .cons hs (ih h2)

private theorem runPhase_arrival (N : Nat) (w : CellWrites) (pc : Nat)
    (hcode : ([arrival, depart N, arrival, depart (2 * N)] : List Event)[pc]? = some arrival)
    (rs : List Nat) (hnodup : rs.Nodup) :
    ∀ s c,
      s.pending = [] →
      s.count? (launchN N w).initialCount (.rendezvous 1) = some c →
      (∀ r ∈ rs, s.pc (proxy r) = some (.ready pc)) →
      let t := runPhase pc arrival rs s
      Run (launchN N w) s (phaseSched rs) t ∧
      t.pending = [] ∧
      t.mem = s.mem ∧
      t.count? (launchN N w).initialCount (.rendezvous 1) = some (c + rs.length) ∧
      t.trace = s.trace ++ rs.map (fun r => (proxy r, arrival)) ∧
      (∀ r, t.pc (proxy r) = if r ∈ rs then some (.ready (pc + 1)) else s.pc (proxy r)) := by
  induction rs with
  | nil =>
    intro s c hp hc _
    exact ⟨.nil _, hp, rfl, by simpa using hc, by simp [runPhase], fun _ => by simp [runPhase]⟩
  | cons r rest ih =>
    intro s c hp hc hpc
    rw [List.nodup_cons] at hnodup
    rcases hnodup with ⟨hrnot, hrest⟩
    have hfire : Fire (launchN N w) (parked s r pc arrival).toMachine
        ⟨proxy r, arrival, .noValue⟩ s.mem s.pending none :=
      .bump _ _ c (fun _ => by rw [count_parked]; exact hc)
    have hstep := advanceN N w s r pc arrival (hpc r (List.mem_cons_self ..)) hcode
      (Or.inl rfl) hfire hp
    let s1 := record s r pc arrival
    have hc1 : s1.count? (launchN N w).initialCount (.rendezvous 1) = some (c + 1) :=
      count_record_arrival (launchN N w) s r pc c hc
    have hpc1 : ∀ r' ∈ rest, s1.pc (proxy r') = some (.ready pc) := by
      intro r' hr'
      have hne : proxy r' ≠ proxy r := fun heq => hrnot (proxy_inj heq ▸ hr')
      simp [s1, record, Function.update, hne, hpc r' (List.mem_cons_of_mem _ hr')]
    have hih := ih hrest s1 (c + 1) hp hc1 hpc1
    rcases hih with ⟨hrun, hp', hmem', hc', htr', hpc'⟩
    have hfold : runPhase pc arrival (r :: rest) s = runPhase pc arrival rest s1 := rfl
    have hsched : phaseSched (r :: rest) = .agent (proxy r) :: .agent (proxy r) :: phaseSched rest := rfl
    rw [hfold, hsched]
    refine ⟨.cons hstep.1 (.cons hstep.2 hrun), hp', hmem', ?_, ?_, ?_⟩
    · rw [hc']; congr 1; simp; omega
    · rw [htr', trace_record]; simp [List.append_assoc]
    · intro r'
      rw [hpc' r']
      by_cases hmem_r : r' ∈ rest
      · simp [hmem_r]
      · by_cases heq : r' = r
        · subst heq; simp [hrnot, s1, record]
        · have hne : proxy r' ≠ proxy r := fun h => heq (proxy_inj h)
          simp [hmem_r, heq, s1, record, Function.update, hne]

private theorem runPhase_depart (N : Nat) (w : CellWrites) (pc d : Nat)
    (hcode : ([arrival, depart N, arrival, depart (2 * N)] : List Event)[pc]? = some (depart d))
    (rs : List Nat) (hnodup : rs.Nodup) :
    ∀ s c,
      s.pending = [] →
      s.count? (launchN N w).initialCount (.rendezvous 1) = some c →
      d ≤ c →
      (∀ r ∈ rs, s.pc (proxy r) = some (.ready pc)) →
      let t := runPhase pc (depart d) rs s
      Run (launchN N w) s (phaseSched rs) t ∧
      t.pending = [] ∧
      t.mem = s.mem ∧
      t.count? (launchN N w).initialCount (.rendezvous 1) = some c ∧
      t.trace = s.trace ++ rs.map (fun r => (proxy r, depart d)) ∧
      (∀ r, t.pc (proxy r) = if r ∈ rs then some (.ready (pc + 1)) else s.pc (proxy r)) := by
  induction rs with
  | nil =>
    intro s c hp hc _ _
    exact ⟨.nil _, hp, rfl, hc, by simp [runPhase], fun _ => by simp [runPhase]⟩
  | cons r rest ih =>
    intro s c hp hc hdc hpc
    rw [List.nodup_cons] at hnodup
    rcases hnodup with ⟨hrnot, hrest⟩
    have hfire : Fire (launchN N w) (parked s r pc (depart d)).toMachine
        ⟨proxy r, depart d, .noValue⟩ s.mem s.pending none :=
      .wait _ _ _ _ _ c (by rw [count_parked]; exact hc) hdc
    have hstep := advanceN N w s r pc (depart d) (hpc r (List.mem_cons_self ..)) hcode
      (Or.inr ⟨d, rfl⟩) hfire hp
    let s1 := record s r pc (depart d)
    have hc1 : s1.count? (launchN N w).initialCount (.rendezvous 1) = some c :=
      count_record_depart (launchN N w) s r pc d c hc
    have hpc1 : ∀ r' ∈ rest, s1.pc (proxy r') = some (.ready pc) := by
      intro r' hr'
      have hne : proxy r' ≠ proxy r := fun heq => hrnot (proxy_inj heq ▸ hr')
      simp [s1, record, Function.update, hne, hpc r' (List.mem_cons_of_mem _ hr')]
    have hih := ih hrest s1 c hp hc1 hdc hpc1
    rcases hih with ⟨hrun, hp', hmem', hc', htr', hpc'⟩
    have hfold : runPhase pc (depart d) (r :: rest) s = runPhase pc (depart d) rest s1 := rfl
    have hsched : phaseSched (r :: rest) = .agent (proxy r) :: .agent (proxy r) :: phaseSched rest := rfl
    rw [hfold, hsched]
    refine ⟨.cons hstep.1 (.cons hstep.2 hrun), hp', hmem', hc', ?_, ?_⟩
    · rw [htr', trace_record]; simp [List.append_assoc]
    · intro r'
      rw [hpc' r']
      by_cases hmem_r : r' ∈ rest
      · simp [hmem_r]
      · by_cases heq : r' = r
        · subst heq; simp [hrnot, s1, record]
        · have hne : proxy r' ≠ proxy r := fun h => heq (proxy_inj h)
          simp [hmem_r, heq, s1, record, Function.update, hne]

/-- Schedule up to the partial second-round arrival of `k` PEs (ranks `N - k` through `N - 1`). -/
def prefixScheduleN (N k : Nat) : Schedule :=
  phaseSched (List.range N) ++
  phaseSched (List.range N) ++
  phaseSched ((List.range N).drop (N - k))

/-- Schedule completing the remaining `N - k` round-2 arrivals and all `N` round-2 departs. -/
def suffixScheduleN (N k : Nat) : Schedule :=
  phaseSched ((List.range N).take (N - k)) ++
  phaseSched (List.range N)

/-- Complete two-round trace for `N` PEs with `k` early round-2 arrivals. -/
def expectedN (N k : Nat) : Trace :=
  (List.range N).map (fun r => (proxy r, arrival)) ++
  (List.range N).map (fun r => (proxy r, depart N)) ++
  ((List.range N).drop (N - k)).map (fun r => (proxy r, arrival)) ++
  ((List.range N).take (N - k)).map (fun r => (proxy r, arrival)) ++
  (List.range N).map (fun r => (proxy r, depart (2 * N)))

private theorem nodup_drop {α : Type} {l : List α} (h : l.Nodup) (n : Nat) : (l.drop n).Nodup := by
  have hsp : l = l.take n ++ l.drop n := (List.take_append_drop n l).symm
  rw [hsp, List.nodup_append] at h
  exact h.2.1

private theorem nodup_take {α : Type} {l : List α} (h : l.Nodup) (n : Nat) : (l.take n).Nodup := by
  have hsp : l = l.take n ++ l.drop n := (List.take_append_drop n l).symm
  rw [hsp, List.nodup_append] at h
  exact h.1

/-- General single-node, `N`-PE (`N ≥ 2`) two-round rendezvous theorem.
For any partial second-round arrival count `k < N` (e.g., `N = 4, k = 3`),
all `N` proxies complete round 1 at count `N`, `k` proxies arrive in round 2
reaching count `N + k` where **no** proxy can fire `depart (2 * N)`, and the
remaining `N - k` arrivals enable all `N` proxies to pass `depart (2 * N)` and
finish both calls with `σ` preserved. -/
theorem roundsN (N k : Nat) (_hN : 2 ≤ N) (hk : k < N) (w : CellWrites) (σ : DistState) :
    ∃ mid final,
      Run (launchN N w) ((launchN N w).initial σ) (prefixScheduleN N k) mid ∧
      mid.count? (launchN N w).initialCount (.rendezvous 1) = some (N + k) ∧
      (∀ r, ¬ ∃ m q v, Fire (launchN N w) mid.toMachine ⟨proxy r, depart (2 * N), .noValue⟩ m q v) ∧
      Run (launchN N w) mid (suffixScheduleN N k) final ∧
      final.trace = expectedN N k ∧
      final.mem = σ ∧
      (∀ r, r < N → final.pc (proxy r) = some (.ready 4)) := by
  let l := launchN N w
  let s0 := l.initial σ
  have hs0p : s0.pending = [] := rfl
  have hs0c : s0.count? l.initialCount (.rendezvous 1) = some 0 := rfl
  have hs0pc : ∀ r ∈ List.range N, s0.pc (proxy r) = some (.ready 0) := by
    intro r hr
    have hlt : r < N := List.mem_range.mp hr
    simp [s0, Launch.initial, l, launchN, isProxyBelow, proxy, hlt]
  -- Phase 1a: all N round-1 arrivals (0 -> N)
  have h1a := runPhase_arrival N w 0 rfl (List.range N) List.nodup_range s0 0 hs0p hs0c hs0pc
  rcases h1a with ⟨hr1a, hp1a, hm1a, hc1a, htr1a, hpc1a⟩
  let s1 := runPhase 0 arrival (List.range N) s0
  simp only [List.length_range, Nat.zero_add] at hc1a
  -- Phase 1b: all N round-1 departs (at N)
  have hpc1b_pre : ∀ r ∈ List.range N, s1.pc (proxy r) = some (.ready 1) := by
    intro r hr; rw [hpc1a r]; simp [hr]
  have h1b := runPhase_depart N w 1 N rfl (List.range N) List.nodup_range s1 N hp1a hc1a (Nat.le_refl N) hpc1b_pre
  rcases h1b with ⟨hr1b, hp1b, hm1b, hc1b, htr1b, hpc1b⟩
  let s2 := runPhase 1 (depart N) (List.range N) s1
  -- Phase 2a: k partial round-2 arrivals (N -> N + k)
  let early := (List.range N).drop (N - k)
  let late := (List.range N).take (N - k)
  have hpc2a_pre : ∀ r ∈ early, s2.pc (proxy r) = some (.ready 2) := by
    intro r hr
    have hrN : r ∈ List.range N := List.mem_of_mem_drop hr
    rw [hpc1b r]; simp [hrN]
  have h2a := runPhase_arrival N w 2 rfl early (nodup_drop List.nodup_range (N - k)) s2 N hp1b hc1b hpc2a_pre
  rcases h2a with ⟨hr2a, hp2a, hm2a, hc2a, htr2a, hpc2a⟩
  let mid := runPhase 2 arrival early s2
  have hearly_len : early.length = k := by simp [early]; omega
  rw [hearly_len] at hc2a
  -- Blocked at mid: N + k < 2 * N so no proxy can fire depart (2 * N)
  have hblocked : ∀ r, ¬ ∃ m q v, Fire l mid.toMachine ⟨proxy r, depart (2 * N), .noValue⟩ m q v := by
    rintro r ⟨_, _, _, hf⟩
    cases hf with
    | wait _ _ _ _ _ old read enabled =>
      rw [hc2a] at read
      cases read
      simp [Cmp.holds] at enabled
      omega
  -- Phase 2b: remaining N - k round-2 arrivals (N + k -> 2 * N)
  have hpc2b_pre : ∀ r ∈ late, mid.pc (proxy r) = some (.ready 2) := by
    intro r hr
    have hnot_early : r ∉ early := by
      have hnd := List.nodup_range (n := N)
      rw [← List.take_append_drop (N - k) (List.range N), List.nodup_append] at hnd
      intro hmem
      exact hnd.2.2 r hr r hmem rfl
    have hrN : r ∈ List.range N := List.mem_of_mem_take hr
    rw [hpc2a r, if_neg hnot_early, hpc1b r, if_pos hrN]
  have h2b := runPhase_arrival N w 2 rfl late (nodup_take List.nodup_range (N - k)) mid (N + k) hp2a hc2a hpc2b_pre
  rcases h2b with ⟨hr2b, hp2b, hm2b, hc2b, htr2b, hpc2b⟩
  let s4 := runPhase 2 arrival late mid
  have hlate_len : late.length = N - k := by simp [late]
  have hc4 : s4.count? l.initialCount (.rendezvous 1) = some (2 * N) := by
    rw [hc2b, hlate_len]; congr 1; omega
  -- Phase 2c: all N round-2 departs (at 2 * N)
  have hpc2c_pre : ∀ r ∈ List.range N, s4.pc (proxy r) = some (.ready 3) := by
    intro r hr
    rw [hpc2b r]
    by_cases hl : r ∈ late
    · simp [hl]
    · have he : r ∈ early := by
        rw [← List.take_append_drop (N - k) (List.range N), List.mem_append] at hr
        exact hr.resolve_left hl
      rw [if_neg hl, hpc2a r, if_pos he]
  have h2c := runPhase_depart N w 3 (2 * N) rfl (List.range N) List.nodup_range s4 (2 * N) hp2b hc4 (Nat.le_refl _) hpc2c_pre
  rcases h2c with ⟨hr2c, _, hm2c, _, htr2c, hpc2c⟩
  let final := runPhase 3 (depart (2 * N)) (List.range N) s4
  refine ⟨mid, final, run_append (run_append hr1a hr1b) hr2a, hc2a, hblocked,
          run_append hr2b hr2c, ?_, ?_, ?_⟩
  · have hs0tr : s0.trace = [] := rfl
    rw [htr2c, htr2b, htr2a, htr1b, htr1a, hs0tr]
    simp [expectedN, early, late, List.append_assoc]
  · rw [hm2c, hm2b, hm2a, hm1b, hm1a]; rfl
  · intro r hr
    rw [hpc2c r, if_pos (List.mem_range.mpr hr)]

/-! ## Negative mutation theorem: omitting PE 0's second barrier blocks round 2 across all schedules -/

/-- Mutated `N`-PE launch where PE 0 omits its second `RS:828` barrier call
(running only `planN N 0 false`), while PEs `1 .. N - 1` run both calls. -/
def launchNOmitSecondArrival (N : Nat) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
    fun pc _ =>
      let code := if a.rankOf = 0 then planN N 0 Bool.false
                  else planN N a.rankOf Bool.false ++ planN N a.rankOf Bool.true
      match code[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if isProxyBelow N a then some 0 else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => N
  abstractInitial := fun _ => 0
  roster := fun c => if c = .rendezvous 1 then some ((List.range N).map proxy) else none
  cells := w

private def omitCode (N r : Nat) : List Event :=
  if r = 0 then [arrival, depart N] else [arrival, depart N, arrival, depart (2 * N)]

private theorem omitCode_eq (N : Nat) (a : Agent) :
    (if a.rankOf = 0 then planN N 0 Bool.false
     else planN N a.rankOf Bool.false ++ planN N a.rankOf Bool.true) =
    omitCode N a.rankOf := by
  have hp1 := planN_eq N 0 Bool.false
  have hp2 := planN_eq N a.rankOf Bool.false
  have hp3 := planN_eq N a.rankOf Bool.true
  simp only [Bool.false_eq_true, ↓reduceIte] at hp1 hp2
  simp only [↓reduceIte] at hp3
  by_cases h0 : a.rankOf = 0
  · simp [h0, hp1, omitCode]
  · simp [h0, hp2, hp3, omitCode]

private def arrivalsAtPc (r pc : Nat) : Nat :=
  if r = 0 then (if pc = 0 then 0 else 1)
  else (if pc = 0 then 0 else if pc ≤ 2 then 1 else 2)

private def arrivalsDone (r : Nat) : Option (Cursor Nat) → Nat
  | none => if r = 0 then 1 else 2
  | some (.ready pc) => arrivalsAtPc r pc
  | some (.waiting _ _ k) => arrivalsAtPc r (k [] - 1)

private def ValidOmitCursor (N r : Nat) : Option (Cursor Nat) → Prop
  | none => True
  | some (.ready _) => True
  | some (.waiting h t k) =>
      t = [] ∧ ∃ pc e, (omitCode N r)[pc]? = some e ∧
        h = ⟨proxy r, e, .noValue⟩ ∧ k = (fun _ => pc + 1)

private structure OmitInv (N : Nat) (w : CellWrites) (s : Config Nat) : Prop where
  pending_empty : s.pending = []
  other_none : ∀ a, isProxyBelow N a = Bool.false → s.pc a = none
  valid_cursor : ∀ r < N, ValidOmitCursor N r (s.pc (proxy r))
  count_eq : Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1) =
    ((List.range N).map (fun r => arrivalsDone r (s.pc (proxy r)))).sum

private theorem list_sum_update_range (N r : Nat) (hr : r < N) (f g : Nat → Nat)
    (heq : ∀ r', r' ≠ r → g r' = f r') :
    ((List.range N).map g).sum + f r = ((List.range N).map f).sum + g r := by
  have hgen : ∀ l : List Nat, l.Nodup → r ∈ l →
      (l.map g).sum + f r = (l.map f).sum + g r := by
    intro l
    induction l with
    | nil => intro _ h; cases h
    | cons x xs ih =>
      intro hnd hmem
      rw [List.nodup_cons] at hnd
      simp only [List.map_cons, List.sum_cons]
      by_cases hxr : x = r
      · subst hxr
        have hxs : xs.map g = xs.map f := by
          apply List.map_congr_left
          intro y hy
          exact heq y (fun h => hnd.1 (h ▸ hy))
        rw [hxs]; omega
      · have hmem' : r ∈ xs := by
          rcases List.mem_cons.mp hmem with rfl | h
          · exact absurd rfl hxr
          · exact h
        have hih := ih hnd.2 hmem'
        rw [heq x hxr]
        omega
  exact hgen (List.range N) List.nodup_range (List.mem_range.mpr hr)

private theorem omitInv_init (N : Nat) (w : CellWrites) (σ : DistState) :
    OmitInv N w ((launchNOmitSecondArrival N w).initial σ) where
  pending_empty := rfl
  other_none := by intro a ha; simp [Launch.initial, launchNOmitSecondArrival, ha]
  valid_cursor := by
    intro r hr
    simp [Launch.initial, launchNOmitSecondArrival, isProxyBelow, proxy, hr, ValidOmitCursor]
  count_eq := by
    have hzero : ∀ r ∈ List.range N,
        arrivalsDone r (((launchNOmitSecondArrival N w).initial σ).pc (proxy r)) = 0 := by
      intro r hr
      have hlt : r < N := List.mem_range.mp hr
      simp [Launch.initial, launchNOmitSecondArrival, isProxyBelow, proxy, hlt,
        arrivalsDone, arrivalsAtPc]
    have hmap : ((List.range N).map
        (fun r => arrivalsDone r (((launchNOmitSecondArrival N w).initial σ).pc (proxy r)))).sum = 0 := by
      have : (List.range N).map
          (fun r => arrivalsDone r (((launchNOmitSecondArrival N w).initial σ).pc (proxy r))) =
          (List.range N).map (fun _ => 0) :=
        List.map_congr_left hzero
      rw [this]
      simp
    rw [hmap]; rfl

private theorem isProxyBelow_true_iff (N : Nat) (a : Agent) :
    isProxyBelow N a = Bool.true ↔ ∃ r < N, a = proxy r := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp [isProxyBelow, proxy]
    | cons x xs =>
      cases xs with
      | nil =>
        by_cases hx : x = 1
        · subst hx
          simp [isProxyBelow, proxy]
        · simp [isProxyBelow, proxy, hx]
      | cons y ys =>
        simp [isProxyBelow, proxy]
  | rank _ => simp [isProxyBelow, proxy]
  | group _ _ => simp [isProxyBelow, proxy]
  | thread _ _ => simp [isProxyBelow, proxy]

private theorem omitInv_step (N : Nat) (w : CellWrites) {s t : Config Nat} {c : Choice}
    (hinv : OmitInv N w s) (hs : step (launchNOmitSecondArrival N w) s c t) :
    OmitInv N w t := by
  cases hs with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    have hpa : isProxyBelow N a = Bool.true := by
      by_cases hb : isProxyBelow N a = Bool.true
      · exact hb
      · have hbf : isProxyBelow N a = Bool.false := Bool.eq_false_iff.mpr hb
        rw [hinv.other_none a hbf] at atPC; cases atPC
    rcases (isProxyBelow_true_iff N a).mp hpa with ⟨r, hr, rfl⟩
    have hrank : (proxy r).rankOf = r := rfl
    have hnext : ((launchNOmitSecondArrival N w).program (proxy r)).next pc s.mem =
        match (omitCode N r)[pc]? with
        | some e => .emitGroup ⟨proxy r, e, .noValue⟩ [] (fun _ => pc + 1)
        | none => .finish := by
      simp only [launchNOmitSecondArrival, omitCode_eq, hrank]
    have harr_same : arrivalsDone r (((launchNOmitSecondArrival N w).program (proxy r)).next pc s.mem).cursor =
        arrivalsDone r (s.pc (proxy r)) := by
      rw [hnext, atPC]
      cases hget : (omitCode N r)[pc]? with
      | some e => simp [Next.cursor, arrivalsDone]
      | none =>
        simp only [Next.cursor, arrivalsDone, arrivalsAtPc]
        by_cases h0 : r = 0
        · subst h0
          simp only [omitCode, ↓reduceIte] at hget
          have hge : 2 ≤ pc := by
            cases pc with
            | zero => simp at hget
            | succ k => cases k with | zero => simp at hget | succ _ => omega
          simp [show pc ≠ 0 by omega]
        · simp only [omitCode, h0, ↓reduceIte] at hget
          have hge : 4 ≤ pc := by
            match pc with
            | 0 | 1 | 2 | 3 => simp at hget
            | _ + 4 => omega
          simp [h0, show pc ≠ 0 by omega, show ¬ pc ≤ 2 by omega]
    refine ⟨hinv.pending_empty, ?_, ?_, ?_⟩
    · intro a' ha'
      have hne : a' ≠ proxy r := fun h => by rw [h] at ha'; exact absurd hpa (by rw [ha']; decide)
      simp [Function.update, hne, hinv.other_none a' ha']
    · intro r' hr'
      by_cases heq : r' = r
      · subst heq
        simp only [Function.update_self, hnext]
        cases hget : (omitCode N r')[pc]? with
        | none => simp [Next.cursor, ValidOmitCursor]
        | some e =>
          simp only [Next.cursor, ValidOmitCursor]
          exact ⟨trivial, pc, e, hget, rfl, rfl⟩
      · have hne : proxy r' ≠ proxy r := fun h => heq (proxy_inj h)
        simp [Function.update, hne, hinv.valid_cursor r' hr']
    · have htr : ({ s with
          mem := mem,
          history := s.history ++ [.segment (proxy r) (seg.reads s.mem) (seg.writes s.mem)],
          pc := Function.update s.pc (proxy r)
            (((launchNOmitSecondArrival N w).program (proxy r)).next pc s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr, hinv.count_eq]
      congr 1
      apply List.map_congr_left
      intro r' _
      by_cases heq : r' = r
      · subst heq; simp [harr_same]
      · have hne : proxy r' ≠ proxy r := fun h => heq (proxy_inj h)
        simp [Function.update, hne]
  | fire atPC owned events =>
    rename_i a h tlist k final values
    have hpa : isProxyBelow N a = Bool.true := by
      by_cases hb : isProxyBelow N a = Bool.true
      · exact hb
      · have hbf : isProxyBelow N a = Bool.false := Bool.eq_false_iff.mpr hb
        rw [hinv.other_none a hbf] at atPC; cases atPC
    rcases (isProxyBelow_true_iff N a).mp hpa with ⟨r, hr, rfl⟩
    have hvc := hinv.valid_cursor r hr
    rw [atPC] at hvc
    rcases hvc with ⟨htnil, pc, e, hget, rfl, rfl⟩
    subst htnil
    cases events with
    | cons _ _ _ hfire hrest =>
      cases hrest
      have hnot_init : ∀ tr, e ≠ .initiate tr := by
        intro tr heq
        have hmem : e ∈ omitCode N r := List.mem_of_getElem? hget
        rw [heq] at hmem
        by_cases h0 : r = 0
        · simp [omitCode, h0, arrival, depart] at hmem
        · simp [omitCode, h0, arrival, depart] at hmem
      have hpend_fin : ∀ {m p v}, Fire (launchNOmitSecondArrival N w) s.toMachine ⟨proxy r, e, .noValue⟩ m p v → p = [] := by
        intro m p v hf
        cases hf with
        | initiate _ tr _ => exact absurd rfl (hnot_init tr)
        | _ => exact hinv.pending_empty
      have hpend : _ = [] := hpend_fin hfire
      have hsum_upd := list_sum_update_range N r hr
        (fun r' => arrivalsDone r' (s.pc (proxy r')))
        (fun r' => arrivalsDone r' (Function.update s.pc (proxy r) (some (.ready (pc + 1))) (proxy r')))
        (fun r' hne => by
          have hpne : proxy r' ≠ proxy r := fun h => hne (proxy_inj h)
          simp [Function.update, hpne])
      have hdelta :
          (match e.bump? with
           | some b => if b.counter = .rendezvous 1 then b.op.apply
               (Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1)) b.amount
             else Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1)
           | none => Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1)) +
          arrivalsDone r (s.pc (proxy r)) =
          Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1) +
          arrivalsDone r (some (.ready (pc + 1))) := by
        rw [atPC]
        simp only [arrivalsDone, Nat.add_sub_cancel]
        by_cases h0 : r = 0
        · subst h0
          simp only [omitCode, ↓reduceIte] at hget
          match pc with
          | 0 =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp [arrival, Event.bump?, SignalOp.apply, arrivalsAtPc]
          | 1 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp [depart, Event.bump?, arrivalsAtPc]
          | _ + 2 => simp at hget
        · simp only [omitCode, h0, ↓reduceIte] at hget
          match pc with
          | 0 =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp [arrival, Event.bump?, SignalOp.apply, arrivalsAtPc, h0]
          | 1 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp [depart, Event.bump?, arrivalsAtPc, h0]
          | 2 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp [arrival, Event.bump?, SignalOp.apply, arrivalsAtPc, h0]
          | 3 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp [depart, Event.bump?, arrivalsAtPc, h0]
          | _ + 4 => simp at hget
      refine ⟨hpend, ?_, ?_, ?_⟩
      · intro a' ha'
        have hne : a' ≠ proxy r := fun h => by rw [h] at ha'; exact absurd hpa (by rw [ha']; decide)
        simp [Function.update, hne, hinv.other_none a' ha']
      · intro r' hr'
        by_cases heq : r' = r
        · subst heq; simp [ValidOmitCursor]
        · have hne : proxy r' ≠ proxy r := fun h => heq (proxy_inj h)
          simp [Function.update, hne, hinv.valid_cursor r' hr']
      · have htr_eq : ∀ m p, Machine.trace
            ({ mem := m, history := s.history ++ [.issued (proxy r) ⟨proxy r, e, .noValue⟩],
               pending := p } : Machine) = s.trace ++ [(proxy r, e)] := by
          intro m p
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        rw [htr_eq]
        unfold Counter.value at hdelta ⊢
        rw [List.foldl_append]
        simp only [List.foldl_cons, List.foldl_nil]
        dsimp only at hsum_upd
        have hself : arrivalsDone r (Function.update s.pc (proxy r) (some (.ready (pc + 1))) (proxy r)) =
            arrivalsDone r (some (.ready (pc + 1))) := by simp
        rw [hself] at hsum_upd
        have hceq := hinv.count_eq
        unfold Counter.value at hceq
        exact Nat.add_right_cancel (hdelta.trans (by rw [hceq, ← hsum_upd]))
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hinv.pending_empty] at outstanding
    exact absurd outstanding (by simp)

private theorem omitInv_run (N : Nat) (w : CellWrites) {s t : Config Nat} {sc : Schedule}
    (hinv : OmitInv N w s) (hrun : Run (launchNOmitSecondArrival N w) s sc t) :
    OmitInv N w t := by
  induction hrun with
  | nil _ => exact hinv
  | cons hs _ ih => exact ih (omitInv_step N w hinv hs)

private theorem arrivalsDone_le (r : Nat) (c : Option (Cursor Nat)) :
    arrivalsDone r c ≤ if r = 0 then 1 else 2 := by
  cases c with
  | none => simp [arrivalsDone]
  | some cur =>
    cases cur with
    | ready pc =>
      by_cases h0 : r = 0
      · subst h0; simp only [arrivalsDone, arrivalsAtPc, ↓reduceIte]; split <;> omega
      · simp only [arrivalsDone, arrivalsAtPc, h0, ↓reduceIte]; split <;> (try split) <;> omega
    | waiting _ _ k =>
      by_cases h0 : r = 0
      · subst h0; simp only [arrivalsDone, arrivalsAtPc, ↓reduceIte]; split <;> omega
      · simp only [arrivalsDone, arrivalsAtPc, h0, ↓reduceIte]; split <;> (try split) <;> omega

private theorem list_sum_le_bound (N : Nat) (hN : 1 ≤ N) (f : Nat → Nat)
    (hf : ∀ r, f r ≤ if r = 0 then 1 else 2) :
    ((List.range N).map f).sum ≤ 2 * N - 1 := by
  have haux : ∀ k, ((List.range k).map (fun r => f (r + 1))).sum ≤ 2 * k := by
    intro k
    induction k with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append]
      have h1 : f (m + 1) ≤ 2 := by simpa using hf (m + 1)
      simp; omega
  obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
  rw [List.range_succ_eq_map, List.map_cons, List.sum_cons, List.map_map]
  have h0 : f 0 ≤ 1 := by simpa using hf 0
  have hm := haux m
  change f 0 + ((List.range m).map (fun r => f (r + 1))).sum ≤ 2 * (m + 1) - 1
  omega

/-- Negative mutation theorem (all schedules, any `N ≥ 2`): if PE 0 omits its
second `RS:828` barrier call, then in **every** reachable state `s` under
**every** schedule `sched`, the rendezvous counter stays strictly below `2 * N`
and no proxy `r` can ever fire `depart (2 * N)`. -/
theorem omitSecondArrival_blocks_round2 (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (σ : DistState) (sched : Schedule) (s : Config Nat)
    (hrun : Run (launchNOmitSecondArrival N w) ((launchNOmitSecondArrival N w).initial σ) sched s) :
    Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1) < 2 * N ∧
    ∀ r, ¬ ∃ m q v, Fire (launchNOmitSecondArrival N w) s.toMachine
      ⟨proxy r, depart (2 * N), .noValue⟩ m q v := by
  have hinv := omitInv_run N w (omitInv_init N w σ) hrun
  have hle : Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1) ≤ 2 * N - 1 := by
    rw [hinv.count_eq]
    exact list_sum_le_bound N (by omega) _ (fun r => arrivalsDone_le r _)
  have hlt : Counter.value (launchNOmitSecondArrival N w).initialCount s.trace (.rendezvous 1) < 2 * N := by
    omega
  refine ⟨hlt, ?_⟩
  rintro r ⟨_, _, _, hf⟩
  cases hf with
  | wait _ _ _ _ _ old read enabled =>
    simp only [Machine.count?, Option.some.injEq] at read
    simp only [Cmp.holds] at enabled
    rw [← read] at enabled
    omega

#axiomsClean reuse_planN
#axiomsClean teamN_admitted
#axiomsClean roundsN
#axiomsClean omitSecondArrival_blocks_round2
#print_trust_assumptions roundsN
#print_trust_assumptions omitSecondArrival_blocks_round2
end VeriTile.Bench.T08.RingReuseN
