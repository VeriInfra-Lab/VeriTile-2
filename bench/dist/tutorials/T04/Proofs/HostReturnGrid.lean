import bench.dist.tutorials.T04.Proofs.GridCompleted
import bench.dist.tutorials.T04.Proofs.HostRace
import VeriTile.Dist.CurrentStreamOrder.Source

/-! Single-scheduler full-grid (`W × W`, host width `H`) launch for repaired K6
(`all_to_all_dispatch_repaired` and `all_to_all_combine_repaired`) with explicit per-rank
host-return observation actors (`Agent.rank d.val`) in the same `Dist.Launch`, routed through
the registered B3(b) `CurrentStreamOrder` bookkeeping (`same_rank_current_stream_order`).

Combines in one `Dist.Launch` (parameterized by `reach : ShmemReach`, so every theorem holds
under both strict `.ownRank` reach and `.global` reach):
- All `W × W` kernel CTAs (`Delivered.owner q`), executing the entry CTA barrier, data put,
  optional dispatch header put, NVSHMEM fence, optional b1 issuer quiet (`withQuiet`), exit CTA
  barrier, thread-0 `SET`, thread-0 `EQ`, and a GPU-scope B3(b) completion release (`ctaExit q =
  (joinBookkeeping p.W q.1).release`) on rank `q.1`'s fresh model-private word `joinWord q.1`.
- All `W` explicit host-return reader actors (`Agent.rank d.val`), synchronizing with all `W`
  CTAs on rank `d` via `(joinBookkeeping p.W d).acquire` (`.wait (.word (joinWord d)) .ge W
  (.atomic .gpu .acquire)`) and then executing a non-empty host-return read segment
  (`hostReadSegment`) whose declared read footprint covers every delivered BF16 payload cell (all
  `W` senders, all `H` columns) and (in dispatch) every delivered int32 split-header cell arriving
  on rank `d`.

The host join routes through `CurrentStreamOrder.sourceCompletion` using T04's two registered
B3(b) `same_rank_current_stream_order` uses (`T04:552-569 → T04:582-598` in dispatch and
`T04:607-625 → T04:626-633` in combine), so `#print_trust_assumptions` reports
`same_rank_current_stream_order (semantic source)` on every positive HB/DRF/Safe/ImplementsAll/
Completes theorem, and `check_counting_edges.py` adds 0 new direct counting edges.

Proves (for arbitrary `W, e, M, H > 0, bank, roundCount, count` and any `reach : ShmemReach`):
1. `sound_launch`: unconditional `SoundLaunch` (all 7 fields including M2 `RosterDiscipline` for
   CTA `.phase` rosters and `FootprintSound` for the non-empty host-return read segments;
   `Trust assumptions: none`).
2. With `withQuiet = true`, `FitsCapacity`, `InitializedSignals`, `FreshSignals`,
   `InitializedJoinWords`, and `orders : ∀ d, Assumption.same_rank_current_stream_order (joinUse ...)`:
   - `delivery_hb_host_read`: every NBI data or header delivery happens-before the destination
     rank's host-return read via signed M6 `QuietCompletionEdge` → `CurrentStreamOrder.sourceCompletion`
     → PO.
   - `drf`: full-grid `DRF` including all host-return reads against all NBI deliveries across
     every reachable schedule.
   - `no_fault`, `safe`, `can_complete_from_every_prefix`, `completes`.
   - `implements_all_dispatch`, `implements_all_combine`, `completed_roundTrip` against signed
     S7 `AllToAllV`, with explicit host-return observation on every rank `d : Fin W` in the same
     scheduler history, plus `host_join_implies_delivered` at the exact per-rank host-return point
     even before other ranks finish.
3. Full-grid negatives on the same `launch` (`Trust assumptions: none`):
   - Missing quiet (`withQuiet = false`): `unquiet_data_race_and_fault` and
     `unquiet_header_race_and_fault` exhibit a reachable post-`EQ`/post-`hostJoin` cut with a
     concrete `Fault` and stale pre-delivery cell, followed by an adjacent delivery + host-return
     read producing a signed `DataRace` (`¬ DRF`, `¬ Safe`) persisting into a `Complete` run.
   - Join bookkeeping controls: `join_blocks_before_cta_exit` (at initial `joinWord = 0`,
     `hostJoin` blocks before CTAs exit) and `stale_join_allows_premature_host_read` (even with
     `withQuiet = true`, a stale `joinWord = W` lets the host read execute before CTA delivery,
     yielding a signed `DataRace`, `¬ DRF`, `¬ Safe`). -/

namespace VeriTile.Bench.T04.HostReturnGrid
open VeriTile.Triton VeriTile.Dist
open Delivered (Route payload headers headerLayout headerRead HeaderInput)
open HostLayout (before rows compact slotted hostPacked)
open GridCompleted (Params)
open private runBalance balanced from bench.dist.tutorials.T06.CounterRuns
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private copy_eq copy_frame copy_hit unique_dest from bench.dist.tutorials.T04.Proofs.Delivered
noncomputable section

/-! ### Actors, B3(b) `CurrentStreamOrder` bookkeeping, emissions, and single-scheduler launch -/

/-- Host-return reader actor on rank `d`. -/
def hostActor {W : Nat} (d : Fin W) : Agent := .rank d.val

/-- Recover rank `d : Fin W` from a host-return actor. -/
def hostRank (W : Nat) : Agent → Option (Fin W)
  | .rank r => if h : r < W then some ⟨r, h⟩ else none
  | _ => none

/-- Fresh model-private B3(b) bookkeeping word on rank `d`, disjoint from all source payload,
header, and signal regions (`"src"`, `"dst"`, `"splits_src"`, `"splits_dst"`, `"flag"`). -/
def joinWord {W : Nat} (d : Fin W) : Addr :=
  ⟨.global d.val, "t04_host_join", 0⟩

/-- Reserved non-bookkeeping address footprint (all source input, output, payload, header, and
signal cells). -/
def joinReserved : Set Addr :=
  { a | a.region ≠ "t04_host_join" }

/-- All `W` K6 CTA completion participants on rank `d`. -/
def joinParticipants (W : Nat) (d : Fin W) : List Agent :=
  (List.finRange W).map (fun s => Delivered.owner (d, s))

/-- Registered B3(b) `CurrentStreamOrder.Bookkeeping` for rank `d`'s K6-to-host join. -/
def joinBookkeeping (W : Nat) (d : Fin W) : CurrentStreamOrder.Bookkeeping where
  word := joinWord d
  reserved := joinReserved
  participants := joinParticipants W d

/-- Registered B3(b) `CurrentStreamOrder.Use` for rank `d`'s K6 launch → host reads
(`T04:552-569 → T04:582-598` in dispatch; `T04:607-625 → T04:626-633` in combine). -/
def joinUse (combine : Bool) {W : Nat} (d : Fin W)
    (stream : CurrentStreamOrder.StreamId) (launchAt readAt : Nat) : CurrentStreamOrder.Use :=
  ⟨stream,
   ⟨hostActor d, if combine then "T04:607-625" else "T04:552-569", 0⟩,
   ⟨hostActor d, if combine then "T04:626-633" else "T04:582-598", 0⟩,
   launchAt,
   .queued stream readAt⟩

/-- GPU-scope B3(b) CTA-exit completion release on rank `q.1`'s private join word. -/
def ctaExit {W : Nat} (q : Route W) : Emission :=
  ⟨Delivered.owner q, (joinBookkeeping W q.1).release, .noValue⟩

/-- Host-return actor's GPU-scope B3(b) stream join waiting for all `W` CTAs on rank `d`. -/
def hostJoin (W : Nat) (d : Fin W) : Emission :=
  ⟨hostActor d, (joinBookkeeping W d).acquire, .noValue⟩

/-- Full CTA communication plan in the host-return launch: repaired K6 CTA plan followed by
its GPU-scope B3(b) completion release on its rank's private join word. -/
def ctaCode (p : Params) (q : Route p.W) : List Emission :=
  p.ctaCode q ++ [ctaExit q]

/-- Host-return actor's synchronization event preceding its observation segment. -/
def hostCode (W : Nat) (d : Fin W) : List Emission :=
  [hostJoin W d]

/-- Complete per-agent event plan across all `W × W` CTAs and `W` host-return actors. -/
def plan (p : Params) (a : Agent) : List Emission :=
  match Params.agentRoute p.W a with
  | some q => ctaCode p q
  | none =>
    match hostRank p.W a with
    | some d => hostCode p.W d
    | none => []

/-- Every delivered payload cell (all `W` senders, all `H` columns) and, in dispatch, every
delivered split-header cell (all `W` senders, all `e + 1` int32 words) observed by rank `d`'s
host-return actor after kernel completion. -/
def hostReadSet (p : Params) (d : Fin p.W) : Set Addr :=
  { addr | (∃ s : Fin p.W, addr ∈ (p.dataTx (s, d)).dst) ∨
           (p.combine = Bool.false ∧ ∃ s : Fin p.W, addr ∈ (p.headerTx (s, d)).dst) }

/-- Explicit host-return observation segment for rank `d`. -/
def hostReadSegment (p : Params) (d : Fin p.W) : Segment :=
  { agent := hostActor d
    run := some
    reads := fun _ => hostReadSet p d
    writes := fun _ => ∅ }

/-- Single-scheduler full-grid launch combining all `W × W` repaired K6 CTAs (data puts, header
puts, fences, optional issuer quiets, CTA barriers, SET/EQ, B3(b) completion release) and all `W`
host-return observation actors (B3(b) acquire wait + host-return read segment) under arbitrary
`reach : ShmemReach` (`.ownRank` or `.global`). -/
def launch (p : Params) (reach : ShmemReach) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun pc =>
        match hostRank p.W a with
        | some d =>
          if pc = 1 then hostReadSegment p d
          else ⟨a, some, fun _ => ∅, fun _ => ∅⟩
        | none => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
     fun pc _ =>
       match (plan p a)[pc]? with
       | some e => .emitGroup e [] (fun _ => pc + 1)
       | none => .finish⟩
  start a := if (Params.agentRoute p.W a).isSome || (hostRank p.W a).isSome then some 0 else none
  symm := Params.symmRegion
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster
    | .phase c 0 => some [.cta c]
    | _ => none
  cells := w

/-- Fresh-signal precondition: every active-bank signal word initially differs from `roundCount`,
excluding premature `EQ` satisfaction before the sender's `SET` (matches the open `T04:515–528`
signal-initialization finding). -/
def FreshSignals (p : Params) (init : DistState) : Prop :=
  ∀ q : Route p.W, (init.cell (GridSignals.word p.bank q.1 q.2)).readAs .nat ≠ some p.roundCount

/-- Initial-zero precondition on rank-local B3(b) join bookkeeping words (`joinWord d`). -/
def InitializedJoinWords (W : Nat) (init : DistState) : Prop :=
  ∀ d : Fin W, (init.cell (joinWord d)).readAs .nat = some 0

/-! ### Basic actor, bookkeeping, plan, and disjointness lemmas -/

theorem hostRank_hostActor {W : Nat} (d : Fin W) : hostRank W (hostActor d) = some d := by
  simp [hostRank, hostActor, d.isLt]

theorem hostActor_of_hostRank {W : Nat} {a : Agent} {d : Fin W}
    (h : hostRank W a = some d) : a = hostActor d := by
  cases a with
  | rank r =>
    simp only [hostRank] at h
    split at h
    · cases h; rfl
    · cases h
  | _ => simp [hostRank] at h

theorem hostActor_inj {W : Nat} {d₁ d₂ : Fin W} (h : hostActor d₁ = hostActor d₂) : d₁ = d₂ :=
  Fin.ext (Agent.rank.inj h)

theorem agentRoute_hostActor {W : Nat} (d : Fin W) : Params.agentRoute W (hostActor d) = none := rfl

theorem hostRank_owner {W : Nat} (q : Route W) : hostRank W (Delivered.owner q) = none := rfl

theorem hostActor_ne_owner {W : Nat} (d : Fin W) (q : Route W) : hostActor d ≠ Delivered.owner q := by
  intro h; cases h

theorem joinWord_inj {W : Nat} {d₁ d₂ : Fin W} (h : joinWord d₁ = joinWord d₂) : d₁ = d₂ := by
  have hs := congrArg Addr.space h
  simp only [joinWord, Space.global.injEq] at hs
  exact Fin.ext hs

theorem joinWord_disjoint {W : Nat} (d : Fin W) (a : Addr)
    (ha : a.region = "src" ∨ a.region = "dst" ∨ a.region = "splits_src" ∨
          a.region = "splits_dst" ∨ a.region = "flag") :
    joinWord d ≠ a := by
  intro h
  have hr := congrArg Addr.region h
  simp only [joinWord] at hr
  rcases ha with h1 | h2 | h3 | h4 | h5
  · rw [h1] at hr; exact absurd hr (by decide)
  · rw [h2] at hr; exact absurd hr (by decide)
  · rw [h3] at hr; exact absurd hr (by decide)
  · rw [h4] at hr; exact absurd hr (by decide)
  · rw [h5] at hr; exact absurd hr (by decide)

theorem joinWord_ne_flag {W : Nat} (d : Fin W) (bank : Nat) (s r : Fin W) :
    GridSignals.word bank s r ≠ joinWord d := by
  intro h
  have hr := congrArg Addr.region h
  simp [GridSignals.word, joinWord] at hr

theorem joinParticipants_length (W : Nat) (d : Fin W) : (joinParticipants W d).length = W := by
  simp [joinParticipants]

theorem joinParticipants_nodup (W : Nat) (d : Fin W) : (joinParticipants W d).Nodup :=
  (List.nodup_finRange W).map (fun _ _ h => congrArg Prod.snd (Params.owner_inj h))

theorem owner_mem_joinParticipants (W : Nat) (d s : Fin W) :
    Delivered.owner (d, s) ∈ joinParticipants W d :=
  List.mem_map.mpr ⟨s, List.mem_finRange s, rfl⟩

theorem joinUse_admitted (combine : Bool) {W : Nat} (d : Fin W)
    (stream : CurrentStreamOrder.StreamId) (launchAt readAt : Nat)
    (hr : stream.rank = d.val) (ho : launchAt < readAt) :
    (joinUse combine d stream launchAt readAt).Admitted := by
  cases combine <;>
    simp [joinUse, CurrentStreamOrder.Use.Admitted, hostActor, Agent.rankOf, hr, ho]

theorem joinBookkeeping_valid (combine : Bool) {W : Nat} (d : Fin W)
    (stream : CurrentStreamOrder.StreamId) (launchAt readAt : Nat)
    (hr : stream.rank = d.val) :
    (joinBookkeeping W d).Valid (joinUse combine d stream launchAt readAt) := by
  refine ⟨by simp [joinBookkeeping, joinWord, joinUse, hr],
    by simp [joinBookkeeping, joinWord, joinReserved],
    joinParticipants_nodup W d, ?_, ?_⟩
  · intro hempty
    have hmem := owner_mem_joinParticipants W d d
    change Delivered.owner (d, d) ∈ (joinBookkeeping W d).participants at hmem
    rw [hempty] at hmem
    cases hmem
  · intro a ha
    obtain ⟨s, _, rfl⟩ := List.mem_map.mp ha
    simp [Delivered.owner, Agent.rankOf, joinUse, hr]

theorem plan_owner (p : Params) (q : Route p.W) : plan p (Delivered.owner q) = ctaCode p q := by
  simp [plan, Params.agentRoute_owner]

theorem plan_host (p : Params) (d : Fin p.W) : plan p (hostActor d) = hostCode p.W d := by
  simp [plan, agentRoute_hostActor, hostRank_hostActor]

private def ctaBaseLen (p : Params) : Nat :=
  (if p.combine then 0 else 1) + (if p.withQuiet then 1 else 0) + 8

private theorem ctaCode_base_length (p : Params) (q : Route p.W) :
    (p.ctaCode q).length = ctaBaseLen p := by
  unfold Params.ctaCode ctaBaseLen
  cases p.combine <;> cases p.withQuiet <;> simp

private theorem ctaCode_length (p : Params) (q : Route p.W) :
    (ctaCode p q).length = ctaBaseLen p + 1 := by
  simp [ctaCode, ctaCode_base_length]

private theorem ctaCode_get_exit (p : Params) (q : Route p.W) :
    (ctaCode p q)[ctaBaseLen p]? = some (ctaExit q) := by
  unfold ctaCode
  rw [List.getElem?_append_right (by rw [ctaCode_base_length]), ctaCode_base_length, Nat.sub_self]
  rfl

private theorem ctaCode_get_waitFor (p : Params) (q : Route p.W) :
    (ctaCode p q)[ctaBaseLen p - 1]? = some (p.waitFor q) := by
  unfold ctaCode Params.ctaCode ctaBaseLen
  cases p.combine <;> cases p.withQuiet <;> rfl

private theorem ctaCode_get_notify (p : Params) (q : Route p.W) :
    (ctaCode p q)[ctaBaseLen p - 2]? = some (p.notify q) := by
  unfold ctaCode Params.ctaCode ctaBaseLen
  cases p.combine <;> cases p.withQuiet <;> rfl

private theorem ctaEmit_cases {p : Params} {q : Route p.W} {x : Emission} (hx : x ∈ ctaCode p q) :
    x = Params.arrive q ∨ x = Params.atPhase q 1 ∨ x = Params.issue q (p.dataTx q) ∨
    (p.combine = Bool.false ∧ x = Params.issue q (p.headerTx q)) ∨
    x = Params.fence q ∨ (p.withQuiet = Bool.true ∧ x = p.quietWait q) ∨
    x = Params.atPhase q 2 ∨ x = p.notify q ∨ x = p.waitFor q ∨ x = ctaExit q := by
  unfold ctaCode Params.ctaCode at hx
  cases hc : p.combine <;> cases hq : p.withQuiet <;> simp [hc, hq] at hx <;> tauto

private theorem hostEmit_cases {W : Nat} {d : Fin W} {x : Emission} (hx : x ∈ hostCode W d) :
    x = hostJoin W d := by
  simpa [hostCode] using hx

/-! ### Position invariant and per-agent event tracking -/

private def programEvents (h : History) (a : Agent) : List Emission :=
  h.filterMap fun o =>
    match o with
    | .issued b x => if b = a then some x else none
    | _ => none

private def Position (code : List Emission) (seen : List Emission) : Option (Cursor Nat) → Prop
  | none => seen = code
  | some (.ready n) => n ≤ code.length ∧ seen = code.take n
  | some (.waiting x xs k) => ∃ n e, code[n]? = some e ∧ x = e ∧ xs = [] ∧
      k = (fun _ => n + 1) ∧ seen = code.take n

private theorem fireHistory {P} {l : Launch P} {s f : Machine} {a es vs}
    (fire : FireGroup l a s es f vs) : f.history = s.history ++ es.map (.issued a) := by
  induction fire with
  | nil => simp
  | cons _ _ _ _ _ ih => simpa using ih

private theorem appendRun {P} {l : Launch P} {a b c : Config P} {xs ys}
    (r1 : Run l a xs b) (r2 : Run l b ys c) : Run l a (xs ++ ys) c := by
  induction r1 with
  | nil => exact r2
  | cons one _ ih => exact .cons one (ih r2)

private theorem keepPosition {p : Params} {reach : ShmemReach} {w : CellWrites}
    {s f : Config Nat} {a : Agent} {ch}
    (prev : Position (plan p a) (programEvents s.history a) (s.pc a))
    (one : step (launch p reach w) s ch f) :
    Position (plan p a) (programEvents f.history a) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC op owner access success =>
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨bound, seen⟩ := prev
      change Position _ (programEvents (s.history ++ [.segment a _ _]) a) (Function.update s.pc a _ a)
      rw [Function.update_self]
      simp only [programEvents, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        List.append_nil]
      change Position _ (programEvents s.history a)
        ((match (plan p a)[pc]? with
          | some e => Next.emitGroup e [] (fun _ => pc + 1)
          | none => Next.finish).cursor)
      cases atCode : (plan p a)[pc]? with
      | some e => exact ⟨pc, e, atCode, rfl, rfl, rfl, seen⟩
      | none =>
        have lim := List.getElem?_eq_none_iff.mp atCode
        exact seen.trans (List.take_of_length_le lim)
    · simpa [Function.update_of_ne eq, programEvents] using prev
  | @fire actor x es k final vs atPC own grp =>
    have history := fireHistory grp
    change Position _ (programEvents final.history a) (Function.update s.pc actor _ a)
    rw [history]
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨n, e, atCode, rfl, rfl, rfl, seen⟩ := prev
      rw [Function.update_self]
      refine ⟨(List.getElem?_eq_some_iff.mp atCode).1, ?_⟩
      change programEvents (s.history ++ [Occurrence.issued a x]) a = _
      rw [show programEvents (s.history ++ [Occurrence.issued a x]) a =
            programEvents s.history a ++ [x] by simp [programEvents], seen]
      rw [List.take_succ_eq_append_getElem (List.getElem?_eq_some_iff.mp atCode).1,
          (List.getElem?_eq_some_iff.mp atCode).2]
    · rw [Function.update_of_ne eq]
      have seen : programEvents (s.history ++ (x :: es).map (.issued actor)) a =
          programEvents s.history a := by
        simp [programEvents, Ne.symm eq, List.filterMap_map]
      rw [seen]; exact prev
  | deliver => simpa [programEvents] using prev

private theorem runPosition {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (a : Agent) :
    Position (plan p a) (programEvents f.history a) (f.pc a) := by
  have go {u v : Config Nat} {xs} (r : Run (launch p reach w) u xs v)
      (h : Position (plan p a) (programEvents u.history a) (u.pc a)) :
      Position (plan p a) (programEvents v.history a) (v.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  apply go run
  unfold Launch.initial launch plan
  cases h1 : Params.agentRoute p.W a with
  | some q => simp [h1, Position, programEvents]
  | none =>
    cases h2 : hostRank p.W a with
    | some d => simp [h1, h2, Position, programEvents]
    | none => simp [h1, h2, Position, programEvents]

private theorem programEvents_prefix {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (a : Agent) :
    ∃ n, programEvents f.history a = (plan p a).take n := by
  have h := runPosition run a
  cases hpc : f.pc a with
  | none =>
    rw [hpc] at h
    exact ⟨(plan p a).length, h.trans List.take_length.symm⟩
  | some cur =>
    rw [hpc] at h
    cases cur with
    | ready n => exact ⟨n, h.2⟩
    | waiting x xs k =>
      obtain ⟨n, _, _, _, _, _, seen⟩ := h
      exact ⟨n, seen⟩

private theorem issued_mem_plan {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) {a : Agent} {x : Emission}
    (hmem : Occurrence.issued a x ∈ f.history) : x ∈ plan p a := by
  obtain ⟨n, hpre⟩ := programEvents_prefix run a
  have hpe : x ∈ programEvents f.history a :=
    List.mem_filterMap.mpr ⟨.issued a x, hmem, by simp⟩
  rw [hpre] at hpe
  exact List.mem_of_mem_take hpe

private theorem unstarted_pc_none {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) {a : Agent}
    (h1 : Params.agentRoute p.W a = none) (h2 : hostRank p.W a = none) :
    f.pc a = none ∧ ∀ o ∈ f.history, o.program? ≠ some a := by
  have go {u v : Config Nat} {xs} (r : Run (launch p reach w) u xs v)
      (h : u.pc a = none ∧ ∀ o ∈ u.history, o.program? ≠ some a) :
      v.pc a = none ∧ ∀ o ∈ v.history, o.program? ≠ some a := by
    induction r with
    | nil => exact h
    | cons one _ ih =>
      apply ih
      cases one with
      | @segment actor pc seg mem atPC _ _ _ _ =>
        have hne : a ≠ actor := fun heq => by subst heq; rw [h.1] at atPC; cases atPC
        refine ⟨by simp [Function.update_of_ne hne, h.1], fun o ho => ?_⟩
        rcases List.mem_append.mp ho with ho' | hnew
        · exact h.2 o ho'
        · simp only [List.mem_singleton] at hnew; subst hnew; simp [Occurrence.program?, hne.symm]
      | @fire actor x es k final vs atPC _ grp =>
        have hne : a ≠ actor := fun heq => by subst heq; rw [h.1] at atPC; cases atPC
        refine ⟨by simp [Function.update_of_ne hne, h.1], fun o ho => ?_⟩
        rw [fireHistory grp] at ho
        rcases List.mem_append.mp ho with ho' | hnew
        · exact h.2 o ho'
        · obtain ⟨_, _, rfl⟩ := List.mem_map.mp hnew; simp [Occurrence.program?, hne.symm]
      | deliver =>
        refine ⟨h.1, fun o ho => ?_⟩
        rcases List.mem_append.mp ho with ho' | hnew
        · exact h.2 o ho'
        · simp only [List.mem_singleton] at hnew; subst hnew; simp [Occurrence.program?]
  exact go run ⟨by simp [Launch.initial, launch, h1, h2], by simp [Launch.initial]⟩

/-! ### Segment classification & host-read completion tracking -/

private theorem segment_classified {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    (∀ a rs ws, Occurrence.segment a rs ws ∈ f.history →
      (rs = ∅ ∧ ws = ∅) ∨ (∃ d : Fin p.W, a = hostActor d ∧ rs = hostReadSet p d ∧ ws = ∅)) ∧
    (∀ d : Fin p.W, f.pc (hostActor d) = none →
      Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
    (∀ (i : Nat) (d : Fin p.W) rs ws, f.history[i]? = some (Occurrence.segment (hostActor d) rs ws) →
      rs ≠ ∅ → rs = hostReadSet p d ∧ ws = ∅ ∧
        ∃ jIdx < i, f.history[jIdx]? = some (Occurrence.issued (hostActor d) (hostJoin p.W d))) := by
  have go {u v : Config Nat} {xs}
      (r : Run (launch p reach w) u xs v)
      (hu_run : ∃ pre, Run (launch p reach w) ((launch p reach w).initial init) pre u)
      (inv :
        (∀ a rs ws, Occurrence.segment a rs ws ∈ u.history →
          (rs = ∅ ∧ ws = ∅) ∨ (∃ d : Fin p.W, a = hostActor d ∧ rs = hostReadSet p d ∧ ws = ∅)) ∧
        (∀ d : Fin p.W, u.pc (hostActor d) = none →
          Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ u.history) ∧
        (∀ (i : Nat) (d : Fin p.W) rs ws, u.history[i]? = some (Occurrence.segment (hostActor d) rs ws) →
          rs ≠ ∅ → rs = hostReadSet p d ∧ ws = ∅ ∧
            ∃ jIdx < i, u.history[jIdx]? = some (Occurrence.issued (hostActor d) (hostJoin p.W d)))) :
      (∀ a rs ws, Occurrence.segment a rs ws ∈ v.history →
        (rs = ∅ ∧ ws = ∅) ∨ (∃ d : Fin p.W, a = hostActor d ∧ rs = hostReadSet p d ∧ ws = ∅)) ∧
      (∀ d : Fin p.W, v.pc (hostActor d) = none →
        Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ v.history) ∧
      (∀ (i : Nat) (d : Fin p.W) rs ws, v.history[i]? = some (Occurrence.segment (hostActor d) rs ws) →
        rs ≠ ∅ → rs = hostReadSet p d ∧ ws = ∅ ∧
          ∃ jIdx < i, v.history[jIdx]? = some (Occurrence.issued (hostActor d) (hostJoin p.W d))) := by
    induction r with
    | nil => exact inv
    | @cons s t u' c cs' one rest ih =>
      obtain ⟨pre, hpre⟩ := hu_run
      apply ih ⟨pre ++ [c], appendRun hpre (.cons one (.nil _))⟩
      obtain ⟨hcls, hdone, hord⟩ := inv
      cases one with
      | @segment actor pc seg mem atPC code_ _ _ _ =>
        subst code_
        refine ⟨?_, ?_, ?_⟩
        · intro a rs ws hm
          rcases List.mem_append.mp hm with hold | hnew
          · exact hcls a rs ws hold
          · simp only [List.mem_singleton, Occurrence.segment.injEq] at hnew
            obtain ⟨rfl, rfl, rfl⟩ := hnew
            dsimp only [launch]
            cases hr : hostRank p.W a with
            | none => exact Or.inl ⟨rfl, rfl⟩
            | some d =>
              by_cases hpc1 : pc = 1
              · subst hpc1
                exact Or.inr ⟨d, hostActor_of_hostRank hr, rfl, rfl⟩
              · simp [hpc1]
        · intro d hpcNone
          by_cases hEq : hostActor d = actor
          · subst hEq
            have hpos := runPosition hpre (hostActor d)
            rw [atPC, plan_host] at hpos
            have hle : pc ≤ 1 := hpos.1
            have hnone' : ((launch p reach w).program (hostActor d)).next pc s.mem = .finish := by
              dsimp only at hpcNone
              rw [Function.update_self] at hpcNone
              cases hn : ((launch p reach w).program (hostActor d)).next pc s.mem with
              | finish => rfl
              | emitGroup _ _ _ => simp [hn, Next.cursor] at hpcNone
            have hpc1 : pc = 1 := by
              simp only [launch, plan_host, hostCode] at hnone'
              interval_cases pc <;> simp at hnone' ⊢
            subst hpc1
            simp [launch, hostRank_hostActor, hostReadSegment]
          · dsimp only at hpcNone
            rw [Function.update_of_ne hEq] at hpcNone
            exact List.mem_append_left _ (hdone d hpcNone)
        · intro i d rs ws hget hne
          by_cases hlt : i < s.history.length
          · rw [List.getElem?_append_left hlt] at hget
            obtain ⟨hrs, hws, jIdx, hjlt, hjget⟩ := hord i d rs ws hget hne
            exact ⟨hrs, hws, jIdx, hjlt, by rw [List.getElem?_append_left (Nat.lt_trans hjlt hlt)]; exact hjget⟩
          · have hlen := (List.getElem?_eq_some_iff.mp hget).1
            simp only [List.length_append, List.length_singleton] at hlen
            have hi : i = s.history.length := by omega
            subst hi
            rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hget
            simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hget
            obtain ⟨rfl, rfl, rfl⟩ := hget
            have hpc1 : pc = 1 := by
              by_contra hne1
              apply hne
              simp [launch, hostRank_hostActor, hne1]
            subst hpc1
            have hpos := runPosition hpre (hostActor d)
            rw [atPC, plan_host] at hpos
            have hjoinMem : hostJoin p.W d ∈ programEvents s.history (hostActor d) := by
              rw [hpos.2]; simp [hostCode]
            obtain ⟨o, hoMem, hoEq⟩ := List.mem_filterMap.mp hjoinMem
            have ho : o = .issued (hostActor d) (hostJoin p.W d) := by
              cases o with
              | segment _ _ _ => simp at hoEq
              | delivered _ _ _ => simp at hoEq
              | issued b y =>
                by_cases hba : b = hostActor d
                · subst hba; simp at hoEq; subst hoEq; rfl
                · simp [hba] at hoEq
            subst ho
            obtain ⟨jIdx, hjget⟩ := List.mem_iff_getElem?.mp hoMem
            refine ⟨by simp [launch, hostRank_hostActor, hostReadSegment],
                    by simp [launch, hostRank_hostActor, hostReadSegment],
                    jIdx, (List.getElem?_eq_some_iff.mp hjget).1, ?_⟩
            rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjget).1]
            exact hjget
      | @fire actor x es k final vs atPC _ grp =>
        have hhist := fireHistory grp
        refine ⟨?_, ?_, ?_⟩
        · intro a rs ws hm
          rw [hhist] at hm
          rcases List.mem_append.mp hm with hold | hnew
          · exact hcls a rs ws hold
          · obtain ⟨_, _, heq⟩ := List.mem_map.mp hnew; cases heq
        · intro d hpcNone
          have hne : hostActor d ≠ actor := by
            intro hEq; subst hEq; dsimp only at hpcNone; rw [Function.update_self] at hpcNone; cases hpcNone
          dsimp only at hpcNone
          rw [Function.update_of_ne hne] at hpcNone
          rw [hhist]; exact List.mem_append_left _ (hdone d hpcNone)
        · intro i d rs ws hget hne
          rw [hhist] at hget
          by_cases hlt : i < s.history.length
          · rw [List.getElem?_append_left hlt] at hget
            obtain ⟨hrs, hws, jIdx, hjlt, hjget⟩ := hord i d rs ws hget hne
            exact ⟨hrs, hws, jIdx, hjlt, by rw [hhist, List.getElem?_append_left (Nat.lt_trans hjlt hlt)]; exact hjget⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hget
            have hmem := List.mem_of_getElem? hget
            obtain ⟨_, _, heq⟩ := List.mem_map.mp hmem; cases heq
      | deliver =>
        refine ⟨?_, ?_, ?_⟩
        · intro a rs ws hm
          rcases List.mem_append.mp hm with hold | hnew
          · exact hcls a rs ws hold
          · simp at hnew
        · intro d hpcNone
          exact List.mem_append_left _ (hdone d hpcNone)
        · intro i d rs ws hget hne
          by_cases hlt : i < s.history.length
          · rw [List.getElem?_append_left hlt] at hget
            obtain ⟨hrs, hws, jIdx, hjlt, hjget⟩ := hord i d rs ws hget hne
            exact ⟨hrs, hws, jIdx, hjlt, by rw [List.getElem?_append_left (Nat.lt_trans hjlt hlt)]; exact hjget⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hget
            have hmem := List.mem_of_getElem? hget
            simp at hmem
  exact go run ⟨[], .nil _⟩
    ⟨by simp [Launch.initial],
     fun d hnone => by simp [Launch.initial, launch, hostRank_hostActor] at hnone,
     fun i d rs ws hget _ => by simp [Launch.initial] at hget⟩

/-! ### Initiation uniqueness, transfer balance, and value invariant -/

private theorem countP_programEvents_eq {h : History} {a : Agent} (pred : Emission → Bool) :
    (programEvents h a).countP pred =
      h.countP (fun o => match o with | .issued b x => decide (b = a) && pred x | _ => Bool.false) := by
  induction h with
  | nil => rfl
  | cons o os ih =>
    cases o with
    | segment _ _ _ => simpa [programEvents] using ih
    | delivered _ _ _ => simpa [programEvents] using ih
    | issued b x =>
      by_cases eq : b = a
      · subst eq
        unfold programEvents at ih ⊢
        simp only [List.filterMap_cons, ↓reduceIte]
        rw [List.countP_cons, List.countP_cons, ih]; simp
      · unfold programEvents at ih ⊢
        simp only [List.filterMap_cons, eq, ↓reduceIte]
        rw [List.countP_cons, ih]; simp [eq]

private theorem countP_take_le {α : Type} (xs : List α) (n : Nat) (pred : α → Bool) :
    (xs.take n).countP pred ≤ xs.countP pred := by
  induction xs generalizing n with
  | nil => simp
  | cons x xs ih =>
    cases n with
    | zero => simp
    | succ n =>
      simp only [List.take_succ_cons, List.countP_cons]
      have := ih n; cases pred x <;> omega

private theorem countP_congr_mem {α : Type} {xs : List α} {f g : α → Bool}
    (h : ∀ x ∈ xs, f x = g x) : xs.countP f = xs.countP g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.countP_cons, h x List.mem_cons_self]
    rw [ih (fun y hy => h y (List.mem_cons_of_mem x hy))]

private theorem countP_trace_initiate (h : History) (t : Transfer) :
    (h.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.initiate t)) =
      h.countP (fun o => match o with | .issued _ x => decide (x.event = Event.initiate t) | _ => Bool.false) := by
  induction h with
  | nil => rfl
  | cons o os ih =>
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a t' st =>
      change ((a, Event.complete t') :: os.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.initiate t)) =
        ((Occurrence.delivered a t' st) :: os).countP _
      rw [List.countP_cons, List.countP_cons, ih]; simp
    | issued b x =>
      change ((x.actor, x.event) :: os.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.initiate t)) =
        ((Occurrence.issued b x) :: os).countP _
      rw [List.countP_cons, List.countP_cons, ih]

private theorem countP_initiate_le_one {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (t : Transfer) :
    f.trace.countP (fun z => decide (z.2 = Event.initiate t)) ≤ 1 := by
  unfold Machine.trace
  rw [countP_trace_initiate]
  let pred : Occurrence → Bool := fun o =>
    match o with | .issued _ x => decide (x.event = Event.initiate t) | _ => Bool.false
  change f.history.countP pred ≤ 1
  by_cases hex : ∃ o ∈ f.history, pred o = Bool.true
  · obtain ⟨o, hmem, hpred⟩ := hex
    cases o with
    | segment _ _ _ => simp [pred] at hpred
    | delivered _ _ _ => simp [pred] at hpred
    | issued a x =>
      simp only [pred, decide_eq_true_eq] at hpred
      have hxin := issued_mem_plan run hmem
      unfold plan at hxin
      cases hq : Params.agentRoute p.W a with
      | none =>
        rw [hq] at hxin
        cases hr : hostRank p.W a with
        | none => simp [hr] at hxin
        | some d =>
          rw [hr] at hxin
          cases hostEmit_cases hxin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at hpred
      | some q =>
        rw [hq] at hxin
        have ha : a = Delivered.owner q := Params.owner_of_agentRoute hq
        subst ha
        have htx : t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q) := by
          rcases ctaEmit_cases hxin with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
          all_goals try (simp [Params.arrive, Params.atPhase, Params.fence, Params.quietWait,
            Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
            ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hpred)
          · exact Or.inl (Event.initiate.inj hpred).symm
          · exact Or.inr ⟨hc, (Event.initiate.inj hpred).symm⟩
        have hsame_actor : ∀ o' ∈ f.history,
            pred o' =
            (match o' with | .issued b y => decide (b = Delivered.owner q) && decide (y.event = Event.initiate t) | _ => Bool.false) := by
          intro o' ho'
          cases o' with
          | segment _ _ _ => rfl
          | delivered _ _ _ => rfl
          | issued b y =>
            by_cases hba : b = Delivered.owner q
            · simp [pred, hba]
            · simp only [pred, hba, decide_false, Bool.false_and]
              cases hy : decide (y.event = Event.initiate t)
              · rfl
              · exfalso
                have hyEq := of_decide_eq_true hy
                have hyin := issued_mem_plan run ho'
                unfold plan at hyin
                cases hq' : Params.agentRoute p.W b with
                | none =>
                  rw [hq'] at hyin
                  cases hr' : hostRank p.W b with
                  | none => simp [hr'] at hyin
                  | some d' =>
                    rw [hr'] at hyin
                    cases hostEmit_cases hyin
                    simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at hyEq
                | some q' =>
                  rw [hq'] at hyin
                  have hb : b = Delivered.owner q' := Params.owner_of_agentRoute hq'
                  rcases ctaEmit_cases hyin with rfl | rfl | rfl | ⟨hc', rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
                  all_goals try (simp [Params.arrive, Params.atPhase, Params.fence, Params.quietWait,
                    Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                    ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hyEq)
                  · have hteq := Event.initiate.inj hyEq
                    rcases htx with rfl | ⟨_, rfl⟩
                    · exact hba (hb.trans (congrArg Delivered.owner (Params.dataTx_inj p hteq)))
                    · exact p.dataTx_ne_headerTx q' q hteq
                  · have hteq := Event.initiate.inj hyEq
                    rcases htx with rfl | ⟨_, rfl⟩
                    · exact p.dataTx_ne_headerTx q q' hteq.symm
                    · exact hba (hb.trans (congrArg Delivered.owner (Params.headerTx_inj p hteq)))
        rw [countP_congr_mem hsame_actor, ← countP_programEvents_eq]
        obtain ⟨n, hpre⟩ := programEvents_prefix run (Delivered.owner q)
        rw [hpre, plan_owner]
        refine Nat.le_trans (countP_take_le _ n _) ?_
        rcases htx with rfl | ⟨hc, rfl⟩
        · unfold ctaCode Params.ctaCode
          cases hcb : p.combine <;> cases hqw : p.withQuiet <;>
            simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
              Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
              Ne.symm (p.dataTx_ne_headerTx q q)]
        · unfold ctaCode Params.ctaCode
          cases hqw : p.withQuiet <;>
            simp [hc, Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
              Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
              p.dataTx_ne_headerTx q q]
  · have hz : f.history.countP pred = 0 :=
      List.countP_eq_zero.mpr fun o ho => by
        cases hp : pred o
        · decide
        · exact (hex ⟨o, ho, hp⟩).elim
    omega

private theorem complete_plus_pending_le_one {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (t : Transfer) :
    f.trace.countP (fun z => decide (z.2 = Event.complete t)) +
      f.pending.countP (fun o => decide (o.transfer = t)) ≤ 1 := by
  have hbal := runBalance run t (by simp [balanced, Launch.initial, Machine.trace])
  have hle := countP_initiate_le_one run t
  unfold balanced at hbal
  omega

private theorem runTicketsAndDelivered {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    (∀ o ∈ f.pending,
      (∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧ o.values = none) ∨
      (p.combine = Bool.false ∧ ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧ o.values = none)) ∧
    (∀ a t st, Occurrence.delivered a t st ∈ f.history →
      ∃ q : Route p.W, a = Delivered.owner q ∧ (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))) := by
  have go {u v : Config Nat} {xs} (r : Run (launch p reach w) u xs v)
      (hpre : ∃ pre, Run (launch p reach w) ((launch p reach w).initial init) pre u)
      (h :
        (∀ o ∈ u.pending,
          (∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧ o.values = none) ∨
          (p.combine = Bool.false ∧ ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧ o.values = none)) ∧
        (∀ a t st, Occurrence.delivered a t st ∈ u.history →
          ∃ q : Route p.W, a = Delivered.owner q ∧ (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q)))) :
      (∀ o ∈ v.pending,
        (∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧ o.values = none) ∨
        (p.combine = Bool.false ∧ ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧ o.values = none)) ∧
      (∀ a t st, Occurrence.delivered a t st ∈ v.history →
        ∃ q : Route p.W, a = Delivered.owner q ∧ (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))) := by
    induction r with
    | nil => exact h
    | @cons s t_ u' c cs' one _ ih =>
      obtain ⟨pre, hrun⟩ := hpre
      apply ih ⟨pre ++ [c], appendRun hrun (.cons one (.nil _))⟩
      obtain ⟨htick, hdel⟩ := h
      cases one with
      | segment =>
        refine ⟨htick, fun a tr st hm => ?_⟩
        rcases List.mem_append.mp hm with hold | hnew
        · exact hdel a tr st hold
        · simp at hnew
      | @fire actor x es k final vs atPC _ grp =>
        have hpos := runPosition hrun actor
        rw [atPC] at hpos
        obtain ⟨n, e, hget, rfl, rfl, rfl, _⟩ := hpos
        have hin : x ∈ plan p actor := List.mem_of_getElem? hget
        cases grp with
        | cons _ _ _ hf rest =>
          cases rest
          refine ⟨?_, ?_⟩
          · intro o ho
            cases hf with
            | initiate a tr _ =>
              rcases List.mem_cons.mp ho with rfl | hold
              · unfold plan at hin
                cases hq : Params.agentRoute p.W actor with
                | none =>
                  rw [hq] at hin
                  cases hr : hostRank p.W actor with
                  | none => simp [hr] at hin
                  | some d =>
                    rw [hr] at hin
                    have h_ := hostEmit_cases hin; cases h_
                | some q =>
                  rw [hq] at hin
                  rcases ctaEmit_cases hin with h_ | h_ | h_ | ⟨hc, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_
                  all_goals try cases h_
                  · exact Or.inl ⟨q, rfl, rfl, by simp [Params.dataTx, Delivered.transfer]⟩
                  · exact Or.inr ⟨hc, q, rfl, rfl, by simp [Params.headerTx, Delivered.transfer]⟩
              · exact htick o hold
            | load | store | update | fence | wait | bump | discardAdd => exact htick o ho
          · intro a tr st hm
            rcases List.mem_append.mp hm with hold | hnew
            · exact hdel a tr st hold
            · simp at hnew
      | @deliver pre_ post_ o b old hpend _ _ _ _ _ _ =>
        have ho := htick o (by rw [hpend]; simp)
        refine ⟨fun o' ho' => htick o' (by rw [hpend]; simp at ho' ⊢; tauto), fun a tr st hm => ?_⟩
        rcases List.mem_append.mp hm with hold | hnew
        · exact hdel a tr st hold
        · simp only [List.mem_singleton, Occurrence.delivered.injEq] at hnew
          obtain ⟨rfl, rfl, rfl⟩ := hnew
          rcases ho with ⟨q, hown, htr, _⟩ | ⟨hc, q, hown, htr, _⟩
          · exact ⟨q, hown, Or.inl htr⟩
          · exact ⟨q, hown, Or.inr ⟨hc, htr⟩⟩
  exact go run ⟨[], .nil _⟩ ⟨by simp [Launch.initial], by simp [Launch.initial]⟩

private theorem sum_fin_indicator {W : Nat} (s₀ : Fin W) (g : Fin W → Nat)
    (hg : ∀ s, s ≠ s₀ → g s = 0) : ((List.finRange W).map g).sum = g s₀ := by
  have go : ∀ (xs : List (Fin W)), xs.Nodup → s₀ ∈ xs → (xs.map g).sum = g s₀ := by
    intro xs hnd hm
    induction xs with
    | nil => cases hm
    | cons y ys ih =>
      rw [List.nodup_cons] at hnd
      rw [List.map_cons, List.sum_cons]
      rcases List.mem_cons.mp hm with rfl | hys
      · have hz : (ys.map g).sum = 0 := List.sum_eq_zero (fun v hv => by
          obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hv
          exact hg s (fun h => hnd.1 (h ▸ hs)))
        omega
      · have hne : y ≠ s₀ := fun h => hnd.1 (h ▸ hys)
        rw [hg y hne, Nat.zero_add]
        exact ih hnd.2 hys
  exact go (List.finRange W) (List.nodup_finRange W) (List.mem_finRange s₀)

private theorem sum_fin_add {W : Nat} (g₁ g₂ : Fin W → Nat) :
    ((List.finRange W).map (fun s => g₁ s + g₂ s)).sum =
      ((List.finRange W).map g₁).sum + ((List.finRange W).map g₂).sum := by
  induction List.finRange W with
  | nil => simp
  | cons y ys ih => simp [ih]; omega

private def exitCount (p : Params) (h : History) (d : Fin p.W) : Nat :=
  ((List.finRange p.W).map fun s' =>
    (programEvents h (Delivered.owner (d, s'))).countP
      (fun e => decide (e.event = (ctaExit (d, s')).event))).sum

private theorem exitCount_append_non_exit (p : Params) (h : History) (o : Occurrence) (d : Fin p.W)
    (hnon : ∀ s' : Fin p.W, o ≠ .issued (Delivered.owner (d, s')) (ctaExit (d, s')))
    (hnonEv : ∀ s' : Fin p.W, ∀ e : Emission, o = .issued (Delivered.owner (d, s')) e →
      e.event ≠ (ctaExit (d, s')).event) :
    exitCount p (h ++ [o]) d = exitCount p h d := by
  unfold exitCount
  apply congrArg List.sum
  apply List.map_congr_left
  intro s' _
  cases o with
  | segment _ _ _ => simp [programEvents, List.filterMap_append]
  | delivered _ _ _ => simp [programEvents, List.filterMap_append]
  | issued b e =>
    by_cases heq : b = Delivered.owner (d, s')
    · subst heq
      have hne := hnonEv s' e rfl
      simp [programEvents, List.filterMap_append, List.countP_append, hne]
    · simp [programEvents, List.filterMap_append, heq]

private theorem exitCount_append_exit (p : Params) (h : History) (q : Route p.W) (d : Fin p.W) :
    exitCount p (h ++ [.issued (Delivered.owner q) (ctaExit q)]) d =
      exitCount p h d + (if q.1 = d then 1 else 0) := by
  unfold exitCount
  by_cases hdd : q.1 = d
  · simp only [hdd, ↓reduceIte]
    have hsplit : ∀ s' : Fin p.W,
        (programEvents (h ++ [.issued (Delivered.owner q) (ctaExit q)]) (Delivered.owner (d, s'))).countP
          (fun e => decide (e.event = (ctaExit (d, s')).event)) =
        (programEvents h (Delivered.owner (d, s'))).countP
          (fun e => decide (e.event = (ctaExit (d, s')).event)) +
        (if s' = q.2 then 1 else 0) := by
      intro s'
      by_cases hss : s' = q.2
      · subst hss
        have hqEq : q = (d, q.2) := Prod.ext hdd rfl
        conv_lhs => rw [hqEq]
        simp [programEvents, List.filterMap_append, List.countP_append]
      · have hneO : Delivered.owner q ≠ Delivered.owner (d, s') :=
          fun h' => hss (congrArg Prod.snd (Params.owner_inj h')).symm
        simp [programEvents, List.filterMap_append, hneO, hss]
    have hmap : ((List.finRange p.W).map fun s' =>
          (programEvents (h ++ [.issued (Delivered.owner q) (ctaExit q)]) (Delivered.owner (d, s'))).countP
            (fun e => decide (e.event = (ctaExit (d, s')).event))).sum =
        ((List.finRange p.W).map fun s' =>
          (programEvents h (Delivered.owner (d, s'))).countP
            (fun e => decide (e.event = (ctaExit (d, s')).event))).sum +
        ((List.finRange p.W).map fun s' => if s' = q.2 then 1 else 0).sum := by
      rw [← sum_fin_add]
      apply congrArg List.sum
      apply List.map_congr_left
      intro s' _; exact hsplit s'
    have h1 : ((List.finRange p.W).map fun s' => if s' = q.2 then 1 else 0).sum = 1 := by
      simpa using sum_fin_indicator q.2 (fun s' => if s' = q.2 then 1 else 0) (fun s' hs' => by simp [hs'])
    rw [hmap, h1]
  · simp only [hdd, ↓reduceIte, Nat.add_zero]
    apply congrArg List.sum
    apply List.map_congr_left
    intro s' _
    have hneO : Delivered.owner q ≠ Delivered.owner (d, s') :=
      fun h' => hdd (congrArg Prod.fst (Params.owner_inj h'))
    simp [programEvents, List.filterMap_append, hneO]

private structure ValueInv (p : Params) (init : DistState) (s : Config Nat) : Prop where
  srcSame : ∀ addr : Addr, addr.region = "src" → s.mem.cell addr = init.cell addr
  splitSrcSame : ∀ addr : Addr, addr.region = "splits_src" → s.mem.cell addr = init.cell addr
  dstCopied : ∀ (q : Route p.W) (idx : Nat), idx < p.layout.count q.1 q.2 * p.H →
    (∃ a, (a, Event.complete (p.dataTx q)) ∈ s.trace) →
    s.mem.cell (Delivered.dest payload p.layout p.H p.dstBase q idx) =
      init.cell (Delivered.source payload p.layout p.H p.srcBase q idx)
  headerCopied : p.combine = Bool.false →
    ∀ (q : Route p.W) (idx : Nat), idx < (headerLayout p.W p.e).count q.1 q.2 * 1 →
      (∃ a, (a, Event.complete (p.headerTx q)) ∈ s.trace) →
      s.mem.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx) =
        init.cell (Delivered.source headers (headerLayout p.W p.e) 1 0 q idx)
  flagsNat : p.InitializedSignals init → p.InitializedSignals s.mem
  flagOrNotified : ∀ q : Route p.W,
    s.mem.cell (GridSignals.word p.bank q.1 q.2) = init.cell (GridSignals.word p.bank q.1 q.2) ∨
    ∃ rIdx < s.history.length,
      s.history[rIdx]? = some (.issued (Delivered.owner q) (p.notify q))
  joinWordVal : InitializedJoinWords p.W init → ∀ d : Fin p.W,
    (s.mem.cell (joinWord d)).readAs .nat = some (exitCount p s.history d)

private theorem deliver_values {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} {s : Config Nat} {pre post o b old}
    (v : ValueInv p init s)
    (htick :
      (∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧ o.values = none) ∨
      (p.combine = Bool.false ∧ ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧ o.values = none))
    (hbound : o.transfer.completion = some b) :
    ValueInv p init
      { s with
        mem := deliverMemory w s.toMachine o b old
        pending := pre ++ post
        history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hwell := p.layout_wellFormed cap
  have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
  have hcomp_bump : b.counter = .delivered o.owner := by
    rcases htick with ⟨q, hown, htr, _⟩ | ⟨_, q, hown, htr, _⟩
    all_goals rw [htr] at hbound; simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hbound
    all_goals rw [← hbound, hown]
  have extend_flagOrNot : ∀ q' : Route p.W,
      (deliverMemory w s.toMachine o b old).cell (GridSignals.word p.bank q'.1 q'.2) =
        s.mem.cell (GridSignals.word p.bank q'.1 q'.2) →
      (deliverMemory w s.toMachine o b old).cell (GridSignals.word p.bank q'.1 q'.2) =
        init.cell (GridSignals.word p.bank q'.1 q'.2) ∨
      ∃ rIdx < (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).length,
        (s.history ++ [Occurrence.delivered o.owner o.transfer o.start])[rIdx]? =
          some (Occurrence.issued (Delivered.owner q') (p.notify q')) := by
    intro q' hsame
    rw [hsame]
    rcases v.flagOrNotified q' with hinit_ | ⟨rIdx, hrlt, hrget⟩
    · exact Or.inl hinit_
    · exact Or.inr ⟨rIdx, by simp; omega, by rw [List.getElem?_append_left hrlt]; exact hrget⟩
  rcases htick with ⟨q₀, hown, htr, hval⟩ | ⟨hcomb, q₀, hown, htr, hval⟩
  · rw [htr] at hbound
    simp only [Params.dataTx, Delivered.transfer, Option.some.injEq] at hbound
    subst hbound
    have hmem : deliverMemory w s.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old =
        Delivered.copy payload p.layout p.H p.srcBase p.dstBase w s.mem q₀ := by
      rcases o with ⟨actor, tr, st, vals⟩
      dsimp only at hown htr hval
      subst actor; subst tr; subst vals; rfl
    have hother_reg (addr : Addr) (hne : addr.region ≠ "dst") :
        (deliverMemory w s.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old).cell addr =
          s.mem.cell addr := by
      rw [hmem]
      exact copy_frame payload p.layout p.H p.srcBase p.dstBase w s.mem q₀ addr
        (fun _ _ heq => hne (by rw [heq]; rfl))
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro addr hr; rw [hother_reg addr (by simp [hr])]; exact v.srcSame addr hr
    · intro addr hr; rw [hother_reg addr (by simp [hr])]; exact v.splitSrcSame addr hr
    · intro q idx hidx hcomp
      change (deliverMemory ..).cell _ = _
      by_cases hq : q = q₀
      · subst hq
        rw [hmem, copy_hit payload p.layout p.H p.srcBase p.dstBase w s.mem q hidx]
        exact v.srcSame _ rfl
      · have hapart : ∀ j < p.layout.count q₀.1 q₀.2 * p.H,
            Delivered.dest payload p.layout p.H p.dstBase q idx ≠
            Delivered.dest payload p.layout p.H p.dstBase q₀ j :=
          fun j hj heq => hq (unique_dest payload hwell width hidx hj heq).1
        rw [hmem, copy_frame payload p.layout p.H p.srcBase p.dstBase w s.mem q₀ _ hapart]
        obtain ⟨a, ha⟩ := hcomp
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.mem_append, List.mem_singleton] at ha
        rcases ha with hold | hnew
        · exact v.dstCopied q idx hidx ⟨a, hold⟩
        · exfalso
          have hteq := Event.complete.inj (congrArg Prod.snd hnew)
          rw [htr] at hteq
          exact hq (Params.dataTx_inj p hteq)
    · intro hc q idx hidx hcomp
      rw [hother_reg _ (by simp [Delivered.dest, headers])]
      obtain ⟨a, ha⟩ := hcomp
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.mem_append, List.mem_singleton] at ha
      rcases ha with hold | hnew
      · exact v.headerCopied hc q idx hidx ⟨a, hold⟩
      · exfalso
        have hteq := Event.complete.inj (congrArg Prod.snd hnew)
        rw [htr] at hteq
        exact p.dataTx_ne_headerTx q₀ q hteq.symm
    · intro hinit q
      change ∃ val, ((deliverMemory ..).cell (GridSignals.word p.bank q.1 q.2)).readAs .nat = some val
      rw [hother_reg _ (by simp [GridSignals.word])]
      exact v.flagsNat hinit q
    · intro q'
      exact extend_flagOrNot q' (hother_reg _ (by simp [GridSignals.word]))
    · intro hjoin0 d
      change ((deliverMemory ..).cell (joinWord d)).readAs .nat = _
      rw [hother_reg _ (by simp [joinWord]), exitCount_append_non_exit p _ _ d (fun _ h => by cases h) (fun _ _ h => by cases h)]
      exact v.joinWordVal hjoin0 d
  · rw [htr] at hbound
    simp only [Params.headerTx, Delivered.transfer, Option.some.injEq] at hbound
    subst hbound
    have hmem : deliverMemory w s.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old =
        Delivered.copy headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w s.mem q₀ := by
      rcases o with ⟨actor, tr, st, vals⟩
      dsimp only at hown htr hval
      subst actor; subst tr; subst vals; rfl
    have hother_reg (addr : Addr) (hne : addr.region ≠ "splits_dst") :
        (deliverMemory w s.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old).cell addr =
          s.mem.cell addr := by
      rw [hmem]
      exact copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w s.mem q₀ addr
        (fun _ _ heq => hne (by rw [heq]; rfl))
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro addr hr; rw [hother_reg addr (by simp [hr])]; exact v.srcSame addr hr
    · intro addr hr; rw [hother_reg addr (by simp [hr])]; exact v.splitSrcSame addr hr
    · intro q idx hidx hcomp
      rw [hother_reg _ (by simp [Delivered.dest, payload])]
      obtain ⟨a, ha⟩ := hcomp
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.mem_append, List.mem_singleton] at ha
      rcases ha with hold | hnew
      · exact v.dstCopied q idx hidx ⟨a, hold⟩
      · exfalso
        have hteq := Event.complete.inj (congrArg Prod.snd hnew)
        rw [htr] at hteq
        exact p.dataTx_ne_headerTx q q₀ hteq
    · intro hc q idx hidx hcomp
      change (deliverMemory ..).cell _ = _
      by_cases hq : q = q₀
      · subst hq
        rw [hmem, copy_hit headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w s.mem q hidx]
        exact v.splitSrcSame _ rfl
      · have hapart : ∀ j < (headerLayout p.W p.e).count q₀.1 q₀.2 * 1,
            Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx ≠
            Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q₀ j :=
          fun j hj heq => hq (unique_dest headers hwellH (by decide) hidx hj heq).1
        rw [hmem, copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w s.mem q₀ _ hapart]
        obtain ⟨a, ha⟩ := hcomp
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.mem_append, List.mem_singleton] at ha
        rcases ha with hold | hnew
        · exact v.headerCopied hc q idx hidx ⟨a, hold⟩
        · exfalso
          have hteq := Event.complete.inj (congrArg Prod.snd hnew)
          rw [htr] at hteq
          exact hq (Params.headerTx_inj p hteq)
    · intro hinit q
      change ∃ val, ((deliverMemory ..).cell (GridSignals.word p.bank q.1 q.2)).readAs .nat = some val
      rw [hother_reg _ (by simp [GridSignals.word])]
      exact v.flagsNat hinit q
    · intro q'
      exact extend_flagOrNot q' (hother_reg _ (by simp [GridSignals.word]))
    · intro hjoin0 d
      change ((deliverMemory ..).cell (joinWord d)).readAs .nat = _
      rw [hother_reg _ (by simp [joinWord]), exitCount_append_non_exit p _ _ d (fun _ h => by cases h) (fun _ _ h => by cases h)]
      exact v.joinWordVal hjoin0 d

private theorem runValues {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    ValueInv p init f := by
  have go {u v : Config Nat} {xs} (r : Run (launch p reach w) u xs v)
      (hpre : ∃ pre, Run (launch p reach w) ((launch p reach w).initial init) pre u)
      (hv : ValueInv p init u) : ValueInv p init v := by
    induction r with
    | nil => exact hv
    | @cons s t_ u' c cs' one _ ih =>
      obtain ⟨pre, hrun⟩ := hpre
      apply ih ⟨pre ++ [c], appendRun hrun (.cons one (.nil _))⟩
      cases one with
      | @segment actor pc seg mem atPC code_ _ _ hsucc =>
        subst code_
        have hmemEq : mem = s.mem := by
          dsimp only [launch] at hsucc
          cases hr : hostRank p.W actor with
          | none => simp [hr] at hsucc; exact hsucc.symm
          | some d =>
            rw [hr] at hsucc
            by_cases hpc1 : pc = 1
            · simp [hpc1, hostReadSegment] at hsucc; exact hsucc.symm
            · simp [hpc1] at hsucc; exact hsucc.symm
        subst hmemEq
        refine ⟨hv.srcSame, hv.splitSrcSame, ?_, ?_, hv.flagsNat, ?_, ?_⟩
        · intro q idx hidx hcomp
          apply hv.dstCopied q idx hidx
          simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hcomp
        · intro hc q idx hidx hcomp
          apply hv.headerCopied hc q idx hidx
          simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hcomp
        · intro q'
          rcases hv.flagOrNotified q' with h_ | ⟨rIdx, hrlt, hrget⟩
          · exact Or.inl h_
          · exact Or.inr ⟨rIdx, by simp; omega, by rw [List.getElem?_append_left hrlt]; exact hrget⟩
        · intro hjoin0 d
          rw [exitCount_append_non_exit p _ _ d (fun _ h => by cases h) (fun _ _ h => by cases h)]
          exact hv.joinWordVal hjoin0 d
      | @fire actor x es k final vs atPC _ grp =>
        have hpos := runPosition hrun actor
        rw [atPC] at hpos
        obtain ⟨n, e, hget, rfl, rfl, rfl, _⟩ := hpos
        have hin : x ∈ plan p actor := List.mem_of_getElem? hget
        cases grp with
        | cons _ _ _ hf rest =>
          cases rest
          have hnoComp : ∀ tr a', (a', Event.complete tr) ∈ (s.history ++ [Occurrence.issued actor x]).filterMap Occurrence.event? →
              (a', Event.complete tr) ∈ s.trace := by
            intro tr a' hm
            simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
              Occurrence.event?, List.mem_append, List.mem_singleton] at hm
            rcases hm with hold | hnew
            · exact hold
            · exfalso
              have heq := congrArg Prod.snd hnew
              unfold plan at hin
              cases hq : Params.agentRoute p.W actor with
              | none =>
                rw [hq] at hin
                cases hr : hostRank p.W actor with
                | none => simp [hr] at hin
                | some d =>
                  rw [hr] at hin
                  cases hostEmit_cases hin
                  simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at heq
              | some q =>
                rw [hq] at hin
                rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
                  simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                    Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                    ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at heq
          have hkeepMem : ∀ {mem' : DistState} {pend' : List Outstanding}, mem' = s.mem →
              (∀ d : Fin p.W, ∀ s' : Fin p.W, x.event ≠ (ctaExit (d, s')).event) → ValueInv p init
              { mem := mem'
                history := s.history ++ [Occurrence.issued actor x]
                pending := pend'
                pc := Function.update s.pc actor (some (.ready (n + 1))) } := by
            intro mem' pend' hEq hneExit; subst hEq
            refine ⟨hv.srcSame, hv.splitSrcSame,
              fun q idx hidx ⟨a', ha'⟩ => hv.dstCopied q idx hidx ⟨a', hnoComp _ a' ha'⟩,
              fun hc q idx hidx ⟨a', ha'⟩ => hv.headerCopied hc q idx hidx ⟨a', hnoComp _ a' ha'⟩,
              hv.flagsNat, fun q' => ?_, fun hjoin0 d => ?_⟩
            · rcases hv.flagOrNotified q' with h_ | ⟨rIdx, hrlt, hrget⟩
              · exact Or.inl h_
              · exact Or.inr ⟨rIdx, by simp; omega, by rw [List.getElem?_append_left hrlt]; exact hrget⟩
            · rw [exitCount_append_non_exit p _ _ d
                (fun s' h => hneExit d s' (congrArg Emission.event (Occurrence.issued.inj h).2))
                (fun s' _ h => (Occurrence.issued.inj h).2 ▸ hneExit d s')]
              exact hv.joinWordVal hjoin0 d
          cases hf with
          | load | fence | wait | initiate =>
            exact hkeepMem rfl (fun d s' => by simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release])
          | store | update | discardAdd =>
            exfalso
            unfold plan at hin
            cases hq : Params.agentRoute p.W actor with
            | none =>
              rw [hq] at hin
              cases hr : hostRank p.W actor with
              | none => simp [hr] at hin
              | some d =>
                rw [hr] at hin
                have h_ := hostEmit_cases hin; cases h_
            | some q =>
              rw [hq] at hin
              rcases ctaEmit_cases hin with h_ | h_ | h_ | ⟨_, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_ <;> cases h_
          | bump a_ b_ old_ hread_ =>
            cases hc : b_.counter with
            | phase _ _ | rendezvous _ | delivered _ =>
              exact hkeepMem (by simp [bumpMem, hc]) (fun d s' h => by
                simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at h
                rw [h] at hc; cases hc)
            | word paddr =>
              -- Either `notify q₀` (writes `"flag"`) or `ctaExit q₀` (adds 1 to `joinWord q₀.1`)!
              have hcase :
                  (∃ q₀ : Route p.W, actor = Delivered.owner q₀ ∧
                    (⟨a_, Event.bump b_, AccessValue.noValue⟩ : Emission) = p.notify q₀ ∧
                    paddr = GridSignals.word p.bank q₀.1 q₀.2 ∧ b_.op = .set ∧ b_.amount = p.roundCount) ∨
                  (∃ q₀ : Route p.W, actor = Delivered.owner q₀ ∧
                    (⟨a_, Event.bump b_, AccessValue.noValue⟩ : Emission) = ctaExit q₀ ∧
                    paddr = joinWord q₀.1 ∧ b_.op = .add ∧ b_.amount = 1) := by
                unfold plan at hin
                cases hq : Params.agentRoute p.W actor with
                | none =>
                  rw [hq] at hin
                  cases hr : hostRank p.W actor with
                  | none => simp [hr] at hin
                  | some d =>
                    rw [hr] at hin
                    have h_ := hostEmit_cases hin; cases h_
                | some q =>
                  rw [hq] at hin
                  have ha := Params.owner_of_agentRoute hq
                  rcases ctaEmit_cases hin with h_ | h_ | h_ | ⟨_, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_
                  all_goals try cases h_
                  · simp [Params.phaseOf] at hc
                  · simp at hc
                    exact Or.inl ⟨q, ha, rfl, hc.symm, rfl, rfl⟩
                  · simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hc
                    exact Or.inr ⟨q, ha, rfl, hc.symm, rfl, rfl⟩
              rcases hcase with ⟨q₀, hact, hxEq, hpaddr, hop, hamt⟩ | ⟨q₀, hact, hxEq, hpaddr, hop, hamt⟩
              · have hput : bumpMem w s.mem b_ old_ = w.put s.mem (GridSignals.word p.bank q₀.1 q₀.2) (.of .nat p.roundCount) := by
                  simp [bumpMem, hc, hpaddr, hop, hamt, SignalOp.apply]
                have hne_flag : ∀ addr : Addr, addr.region ≠ "flag" → addr ≠ GridSignals.word p.bank q₀.1 q₀.2 := by
                  intro addr hne heq; rw [heq] at hne; exact hne rfl
                refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                · intro addr hr; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_flag addr (by simp [hr]))]; exact hv.srcSame addr hr
                · intro addr hr; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_flag addr (by simp [hr]))]; exact hv.splitSrcSame addr hr
                · intro q idx hidx ⟨a', ha'⟩; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_flag _ (by simp [Delivered.dest, payload]))]
                  exact hv.dstCopied q idx hidx ⟨a', hnoComp _ a' ha'⟩
                · intro hc' q idx hidx ⟨a', ha'⟩; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_flag _ (by simp [Delivered.dest, headers]))]
                  exact hv.headerCopied hc' q idx hidx ⟨a', hnoComp _ a' ha'⟩
                · intro hinit q; simp only [launch, hput]
                  by_cases hqq : q = q₀
                  · subst hqq; rw [w.read_same]; exact ⟨p.roundCount, rfl⟩
                  · rw [w.read_other _ _ _ _ (fun heq => hqq (by
                      have h := (GridSignals.word_eq (W := p.W)).mp heq
                      exact Prod.ext h.2.1 h.2.2))]
                    exact hv.flagsNat hinit q
                · intro q'; simp only [launch, hput]
                  by_cases hqq : q' = q₀
                  · subst hqq
                    right
                    refine ⟨s.history.length, by simp, ?_⟩
                    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
                    simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq]
                    exact ⟨hact, hxEq⟩
                  · rw [w.read_other _ _ _ _ (fun heq => hqq (by
                      have h := (GridSignals.word_eq (W := p.W)).mp heq
                      exact Prod.ext h.2.1 h.2.2))]
                    rcases hv.flagOrNotified q' with h_ | ⟨rIdx, hrlt, hrget⟩
                    · exact Or.inl h_
                    · exact Or.inr ⟨rIdx, by simp; omega, by rw [List.getElem?_append_left hrlt]; exact hrget⟩
                · intro hjoin0 d; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_flag _ (by simp [joinWord]))]
                  rw [exitCount_append_non_exit p _ _ d
                    (fun s' h => by
                      have hev := congrArg Emission.event (Occurrence.issued.inj h).2
                      rw [hxEq] at hev
                      simp [Params.notify, GridSignals.notify, ctaExit, joinBookkeeping,
                        CurrentStreamOrder.Bookkeeping.release] at hev)
                    (fun s' e' h => by
                      have heq := (Occurrence.issued.inj h).2
                      rw [← heq, hxEq]
                      simp [Params.notify, GridSignals.notify, ctaExit, joinBookkeeping,
                        CurrentStreamOrder.Bookkeeping.release])]
                  exact hv.joinWordVal hjoin0 d
              · have hput : bumpMem w s.mem b_ old_ = w.put s.mem (joinWord q₀.1) (.of .nat (old_ + 1)) := by
                  simp [bumpMem, hc, hpaddr, hop, hamt, SignalOp.apply]
                have hne_join : ∀ addr : Addr, addr.region ≠ "t04_host_join" → addr ≠ joinWord q₀.1 := by
                  intro addr hne heq; rw [heq] at hne; exact hne rfl
                refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                · intro addr hr; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_join addr (by simp [hr]))]; exact hv.srcSame addr hr
                · intro addr hr; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_join addr (by simp [hr]))]; exact hv.splitSrcSame addr hr
                · intro q idx hidx ⟨a', ha'⟩; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_join _ (by simp [Delivered.dest, payload]))]
                  exact hv.dstCopied q idx hidx ⟨a', hnoComp _ a' ha'⟩
                · intro hc' q idx hidx ⟨a', ha'⟩; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_join _ (by simp [Delivered.dest, headers]))]
                  exact hv.headerCopied hc' q idx hidx ⟨a', hnoComp _ a' ha'⟩
                · intro hinit q; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_join _ (by simp [GridSignals.word]))]
                  exact hv.flagsNat hinit q
                · intro q'; simp only [launch, hput]
                  rw [w.read_other _ _ _ _ (hne_join _ (by simp [GridSignals.word]))]
                  rcases hv.flagOrNotified q' with h_ | ⟨rIdx, hrlt, hrget⟩
                  · exact Or.inl h_
                  · exact Or.inr ⟨rIdx, by simp; omega, by rw [List.getElem?_append_left hrlt]; exact hrget⟩
                · intro hjoin0 d; simp only [launch, hput]
                  have hocc : Occurrence.issued actor ⟨a_, Event.bump b_, AccessValue.noValue⟩ =
                      Occurrence.issued (Delivered.owner q₀) (ctaExit q₀) := by
                    rw [hact, hxEq]
                  rw [hocc, exitCount_append_exit]
                  by_cases hdd : q₀.1 = d
                  · subst hdd
                    simp only [↓reduceIte]
                    rw [w.read_same]
                    have hro := hread_ hop
                    simp only [Machine.count?, hc, hpaddr] at hro
                    have hvj := hv.joinWordVal hjoin0 q₀.1
                    rw [hvj] at hro
                    cases hro
                    rfl
                  · simp only [hdd, ↓reduceIte, Nat.add_zero]
                    rw [w.read_other _ _ _ _ (fun heq => hdd (joinWord_inj heq).symm)]
                    exact hv.joinWordVal hjoin0 d
      | @deliver pre_ post_ o b old hpend hbound _ _ _ _ _ =>
        exact deliver_values cap width hv ((runTicketsAndDelivered hrun).1 o (by rw [hpend]; simp)) hbound
  exact go run ⟨[], .nil _⟩
    ⟨fun _ _ => rfl, fun _ _ => rfl,
     fun _ _ _ ⟨_, ha⟩ => by simp [Launch.initial, Machine.trace] at ha,
     fun _ _ _ _ ⟨_, ha⟩ => by simp [Launch.initial, Machine.trace] at ha,
     fun h => h, fun _ => Or.inl rfl,
     fun hjoin0 d => by simpa [Launch.initial, exitCount, programEvents] using hjoin0 d⟩

/-! ### Counter fold characterizations (`delivered`, `phase`) -/

private theorem foldl_counter_shift (tr : Trace) (c : Counter)
    (hadd : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1)
    (initVal : Nat) :
    Counter.value (fun _ => initVal) tr c =
      initVal + tr.countP (fun x => decide (x.2.bump?.map Bump.counter = some c)) := by
  unfold Counter.value
  induction tr generalizing initVal with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.countP_cons]
    have hxs : ∀ y ∈ xs, ∀ b, y.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1 :=
      fun y hy => hadd y (List.mem_cons_of_mem x hy)
    cases hb : x.2.bump? with
    | none => simpa [hb] using ih hxs initVal
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨hop, hamt⟩ := hadd x List.mem_cons_self b hb hc
        simp only [hc, hop, hamt, SignalOp.apply, Option.map_some, decide_true, ↓reduceIte]
        have h := ih hxs (initVal + 1)
        exact h.trans (by omega)
      · simp only [hc, ↓reduceIte, Option.map_some, Option.some.injEq]
        simpa [Nat.add_zero] using ih hxs initVal

private theorem counter_value_delivered {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (q : Route p.W) :
    Counter.value (launch p reach w).initialCount f.trace (.delivered (Delivered.owner q)) =
      f.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) +
      (if p.combine then 0 else f.trace.countP (fun z => decide (z.2 = Event.complete (p.headerTx q)))) := by
  have hdel := (runTicketsAndDelivered run).2
  have hinit0 : (launch p reach w).initialCount (.delivered (Delivered.owner q)) = 0 := rfl
  have hadd : ∀ z ∈ f.trace, ∀ b, z.2.bump? = some b → b.counter = .delivered (Delivered.owner q) →
      b.op = .add ∧ b.amount = 1 := by
    intro z hz b hb hbc
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hz
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoe
    | issued prog e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      have hin := issued_mem_plan run ho
      unfold plan at hin
      cases hq' : Params.agentRoute p.W prog with
      | none =>
        rw [hq'] at hin
        cases hr' : hostRank p.W prog with
        | none => simp [hr'] at hin
        | some d' =>
          rw [hr'] at hin
          cases hostEmit_cases hin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb
      | some q' =>
        rw [hq'] at hin
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
          simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
            Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
            ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hb
        all_goals (cases hb; simp at hbc)
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨q', _, htx⟩ := hdel a t st ho
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.bump?] at hb; cases hb; exact ⟨rfl, rfl⟩)
  have hfold : Counter.value (launch p reach w).initialCount f.trace (.delivered (Delivered.owner q)) =
      f.trace.countP (fun z => decide (z.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q)))) := by
    have h0 := foldl_counter_shift f.trace (.delivered (Delivered.owner q)) hadd 0
    simpa [Counter.value, hinit0] using h0
  rw [hfold]
  have hsum : ∀ (xs : Trace),
      (∀ z ∈ xs, z ∈ f.trace) →
      xs.countP (fun z => decide (z.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q)))) =
      xs.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) +
      (if p.combine then 0 else xs.countP (fun z => decide (z.2 = Event.complete (p.headerTx q)))) := by
    intro xs hsub
    induction xs with
    | nil => simp
    | cons z zs ih =>
      have hih := ih (fun y hy => hsub y (List.mem_cons_of_mem z hy))
      have hz := hsub z List.mem_cons_self
      obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hz
      cases o with
      | segment _ _ _ => simp [Occurrence.event?] at hoe
      | issued prog e =>
        simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
        have hin := issued_mem_plan run ho
        have hnotB : e.event.bump?.map Bump.counter ≠ some (Counter.delivered (Delivered.owner q)) := by
          unfold plan at hin
          cases hq' : Params.agentRoute p.W prog with
          | none =>
            rw [hq'] at hin
            cases hr' : hostRank p.W prog with
            | none => simp [hr'] at hin
            | some d' =>
              rw [hr'] at hin
              cases hostEmit_cases hin
              simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?]
          | some q' =>
            rw [hq'] at hin
            rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
              simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
                Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
        have hnotC : ∀ tr, e.event ≠ Event.complete tr := by
          unfold plan at hin
          cases hq' : Params.agentRoute p.W prog with
          | none =>
            rw [hq'] at hin
            cases hr' : hostRank p.W prog with
            | none => simp [hr'] at hin
            | some d' =>
              rw [hr'] at hin
              cases hostEmit_cases hin
              simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire]
          | some q' =>
            rw [hq'] at hin
            rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
        simp only [List.countP_cons, decide_eq_false hnotB, decide_eq_false (hnotC _)]
        cases hc : p.combine <;> simp [hc] at hih ⊢ <;> omega
      | delivered a t st =>
        simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
        obtain ⟨q', _, htx⟩ := hdel a t st ho
        rcases htx with rfl | ⟨hcomb, rfl⟩
        · have hbD : (Event.complete (p.dataTx q')).bump?.map Bump.counter = some (.delivered (Delivered.owner q')) := rfl
          by_cases hqq : q' = q
          · subst hqq
            simp only [List.countP_cons, hbD, decide_true, ↓reduceIte]
            have hneH : Event.complete (p.dataTx q') ≠ Event.complete (p.headerTx q') :=
              fun h => p.dataTx_ne_headerTx q' q' (Event.complete.inj h)
            cases hc : p.combine
            · simp only [hc, Bool.false_eq_true, ↓reduceIte, decide_eq_false hneH] at hih ⊢; omega
            · simp only [hc, ↓reduceIte] at hih ⊢; omega
          · have hneO : Delivered.owner q' ≠ Delivered.owner q := fun h => hqq (Params.owner_inj h)
            have hneD : Event.complete (p.dataTx q') ≠ Event.complete (p.dataTx q) :=
              fun h => hqq (Params.dataTx_inj p (Event.complete.inj h))
            have hneH : Event.complete (p.dataTx q') ≠ Event.complete (p.headerTx q) :=
              fun h => p.dataTx_ne_headerTx q' q (Event.complete.inj h)
            have hneB : some (Counter.delivered (Delivered.owner q')) ≠ some (Counter.delivered (Delivered.owner q)) := by
              simp [hneO]
            simp only [List.countP_cons, hbD, decide_eq_false hneB, decide_eq_false hneD, decide_eq_false hneH,
              Bool.false_eq_true, ↓reduceIte]
            cases hc : p.combine <;> simp only [hc, Bool.false_eq_true, ↓reduceIte] at hih ⊢ <;> omega
        · have hbH : (Event.complete (p.headerTx q')).bump?.map Bump.counter = some (.delivered (Delivered.owner q')) := rfl
          by_cases hqq : q' = q
          · subst hqq
            have hneDH : Event.complete (p.headerTx q') ≠ Event.complete (p.dataTx q') :=
              fun h => p.dataTx_ne_headerTx q' q' (Event.complete.inj h).symm
            simp only [List.countP_cons, hbH, hcomb, Bool.false_eq_true, ↓reduceIte,
              decide_true, decide_eq_false hneDH] at hih ⊢
            omega
          · have hneO : Delivered.owner q' ≠ Delivered.owner q := fun h => hqq (Params.owner_inj h)
            have hneH : Event.complete (p.headerTx q') ≠ Event.complete (p.headerTx q) :=
              fun h => hqq (Params.headerTx_inj p (Event.complete.inj h))
            have hneDH : Event.complete (p.headerTx q') ≠ Event.complete (p.dataTx q) :=
              fun h => p.dataTx_ne_headerTx q q' (Event.complete.inj h).symm
            have hneB : some (Counter.delivered (Delivered.owner q')) ≠ some (Counter.delivered (Delivered.owner q)) := by
              simp [hneO]
            simp only [List.countP_cons, hbH, hcomb, Bool.false_eq_true, ↓reduceIte,
              decide_eq_false hneB, decide_eq_false hneH, decide_eq_false hneDH] at hih ⊢
            omega
  exact hsum f.trace (fun _ h => h)

private theorem counter_value_phase {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (q : Route p.W) :
    Counter.value (launch p reach w).initialCount f.trace (Params.phaseOf q) =
      (programEvents f.history (Delivered.owner q)).countP (fun e => decide (e.event = (Params.arrive q).event)) := by
  have hdel := (runTicketsAndDelivered run).2
  have hinit0 : (launch p reach w).initialCount (Params.phaseOf q) = 0 := rfl
  have hadd : ∀ z ∈ f.trace, ∀ b, z.2.bump? = some b → b.counter = Params.phaseOf q →
      b.op = .add ∧ b.amount = 1 := by
    intro z hz b hb hbc
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hz
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoe
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨q', _, htx⟩ := hdel a t st ho
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.bump?] at hb; cases hb; simp [Params.phaseOf] at hbc)
    | issued prog e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      have hin := issued_mem_plan run ho
      unfold plan at hin
      cases hq' : Params.agentRoute p.W prog with
      | none =>
        rw [hq'] at hin
        cases hr' : hostRank p.W prog with
        | none => simp [hr'] at hin
        | some d' =>
          rw [hr'] at hin
          cases hostEmit_cases hin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb
      | some q' =>
        rw [hq'] at hin
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
          simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
            Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
            ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hb
        · cases hb; exact ⟨rfl, rfl⟩
        · cases hb; simp [Params.phaseOf] at hbc
        · cases hb; simp [Params.phaseOf] at hbc
  have hfold : Counter.value (launch p reach w).initialCount f.trace (Params.phaseOf q) =
      f.trace.countP (fun z => decide (z.2.bump?.map Bump.counter = some (Params.phaseOf q))) := by
    have h0 := foldl_counter_shift f.trace (Params.phaseOf q) hadd 0
    simpa [Counter.value, hinit0] using h0
  rw [hfold, countP_programEvents_eq]
  have hstep : ∀ (hs : History),
      (∀ o ∈ hs, o ∈ f.history) →
      (hs.filterMap Occurrence.event?).countP (fun z => decide (z.2.bump?.map Bump.counter = some (Params.phaseOf q))) =
        hs.countP (fun o => match o with
          | .issued b x => decide (b = Delivered.owner q) && decide (x.event = (Params.arrive q).event)
          | _ => Bool.false) := by
    intro hs hsub
    induction hs with
    | nil => rfl
    | cons o os ih =>
      have hih := ih (fun y hy => hsub y (List.mem_cons_of_mem o hy))
      have ho := hsub o List.mem_cons_self
      cases o with
      | segment _ _ _ => simpa [Occurrence.event?] using hih
      | delivered a t st =>
        obtain ⟨q', _, htx⟩ := hdel a t st ho
        have hnot : (Event.complete t).bump?.map Bump.counter ≠ some (Params.phaseOf q) := by
          rcases htx with rfl | ⟨_, rfl⟩ <;> simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.bump?, Params.phaseOf]
        simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons, decide_eq_false hnot]
        exact hih
      | issued prog e =>
        have hin := issued_mem_plan run ho
        have heq_pred : decide (e.event.bump?.map Bump.counter = some (Params.phaseOf q)) =
            (decide (prog = Delivered.owner q) && decide (e.event = (Params.arrive q).event)) := by
          unfold plan at hin
          cases hq' : Params.agentRoute p.W prog with
          | none =>
            rw [hq'] at hin
            cases hr' : hostRank p.W prog with
            | none => simp [hr'] at hin
            | some d' =>
              rw [hr'] at hin
              cases hostEmit_cases hin
              simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?, Params.phaseOf, Params.arrive]
          | some q' =>
            rw [hq'] at hin
            have hp : prog = Delivered.owner q' := Params.owner_of_agentRoute hq'
            subst hp
            rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
            all_goals try simp [Params.atPhase, Params.issue, Params.fence, Params.quietWait,
              Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
              Params.arrive, Params.phaseOf, Event.bump?]
            by_cases hqq : q' = q
            · subst hqq; simp
            · have hneC : Params.ctaOf q' ≠ Params.ctaOf q := by
                intro h; apply hqq
                have : Delivered.owner q' = Delivered.owner q := congrArg Agent.cta h
                exact Params.owner_inj this
              have hneO : Delivered.owner q' ≠ Delivered.owner q := fun h => hqq (Params.owner_inj h)
              simp [hneC, hneO]
        have hstep1 : ((Occurrence.issued prog e :: os).filterMap Occurrence.event?).countP
            (fun z => decide (z.2.bump?.map Bump.counter = some (Params.phaseOf q))) =
            (os.filterMap Occurrence.event?).countP
              (fun z => decide (z.2.bump?.map Bump.counter = some (Params.phaseOf q))) +
            if (decide (prog = Delivered.owner q) && decide (e.event = (Params.arrive q).event)) = Bool.true then 1 else 0 := by
          simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons, heq_pred]
        have hstep2 : (Occurrence.issued prog e :: os).countP
            (fun o => match o with
              | .issued b x => decide (b = Delivered.owner q) && decide (x.event = (Params.arrive q).event)
              | _ => Bool.false) =
            os.countP (fun o => match o with
              | .issued b x => decide (b = Delivered.owner q) && decide (x.event = (Params.arrive q).event)
              | _ => Bool.false) +
            if (decide (prog = Delivered.owner q) && decide (e.event = (Params.arrive q).event)) = Bool.true then 1 else 0 := by
          simp only [List.countP_cons]
        rw [hstep1, hstep2, hih]
  exact hstep f.history (fun _ h => h)

/-! ### Prefix-preserved causal ordering invariant (`quiet` → `notify` → `waitFor` → `ctaExit` → `hostJoin` → `hostRead`) -/

private theorem mem_history_of_mem_programEvents {h : History} {a : Agent} {e : Emission}
    (hm : e ∈ programEvents h a) :
    ∃ idx < h.length, h[idx]? = some (.issued a e) := by
  obtain ⟨o, hoMem, hoEq⟩ := List.mem_filterMap.mp hm
  cases o with
  | segment _ _ _ => simp at hoEq
  | delivered _ _ _ => simp at hoEq
  | issued b x =>
    by_cases hba : b = a
    · subst hba; simp at hoEq; subst hoEq
      obtain ⟨idx, hget⟩ := List.mem_iff_getElem?.mp hoMem
      exact ⟨idx, (List.getElem?_eq_some_iff.mp hget).1, hget⟩
    · simp [hba] at hoEq

private theorem finRange_all_eq_one_of_sum_ge {W : Nat} (g : Fin W → Nat)
    (hle : ∀ s : Fin W, g s ≤ 1) (hge : W ≤ ((List.finRange W).map g).sum) :
    ∀ s : Fin W, g s = 1 := by
  have hsum_le : ∀ (xs : List (Fin W)), (xs.map g).sum ≤ xs.length := by
    intro xs
    induction xs with
    | nil => simp
    | cons y ys ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      have := hle y; omega
  have hall : ∀ (xs : List (Fin W)), xs.length ≤ (xs.map g).sum → ∀ s ∈ xs, g s = 1 := by
    intro xs hsum s hs
    induction xs with
    | nil => cases hs
    | cons y ys ih =>
      simp only [List.length_cons, List.map_cons, List.sum_cons] at hsum
      have hy := hle y
      have hys := hsum_le ys
      rcases List.mem_cons.mp hs with rfl | hmem
      · omega
      · exact ih (by omega) hmem
  intro s
  exact hall (List.finRange W) (by simpa using hge) s (List.mem_finRange s)

private structure CausalOrd (p : Params) (s : Config Nat) : Prop where
  deliveryBeforeQuiet : p.withQuiet = Bool.true →
    ∀ (qIdx : Nat) (q : Route p.W),
      s.history[qIdx]? = some (.issued (Delivered.owner q) (p.quietWait q)) →
      (∃ dIdx < qIdx, ∃ st, s.history[dIdx]? = some (.delivered (Delivered.owner q) (p.dataTx q) st)) ∧
      (p.combine = Bool.false →
        ∃ dIdx < qIdx, ∃ st, s.history[dIdx]? = some (.delivered (Delivered.owner q) (p.headerTx q) st))
  quietBeforeNotify : p.withQuiet = Bool.true →
    ∀ (rIdx : Nat) (q : Route p.W),
      s.history[rIdx]? = some (.issued (Delivered.owner q) (p.notify q)) →
      ∃ qIdx < rIdx, s.history[qIdx]? = some (.issued (Delivered.owner q) (p.quietWait q))
  notifyBeforeWaitFor :
    ∀ (wIdx : Nat) (q : Route p.W),
      s.history[wIdx]? = some (.issued (Delivered.owner q) (p.waitFor q)) →
      ∃ rIdx < wIdx, s.history[rIdx]? = some (.issued (Delivered.owner (q.2, q.1)) (p.notify (q.2, q.1)))
  waitForBeforeExit :
    ∀ (eIdx : Nat) (q : Route p.W),
      s.history[eIdx]? = some (.issued (Delivered.owner q) (ctaExit q)) →
      ∃ wIdx < eIdx, s.history[wIdx]? = some (.issued (Delivered.owner q) (p.waitFor q))
  exitBeforeJoin :
    ∀ (jIdx : Nat) (d : Fin p.W),
      s.history[jIdx]? = some (.issued (hostActor d) (hostJoin p.W d)) →
      ∀ s' : Fin p.W, ∃ eIdx < jIdx, s.history[eIdx]? = some (.issued (Delivered.owner (d, s')) (ctaExit (d, s')))

private theorem causalOrd_extend {p : Params} {s t : Config Nat} {extra : History}
    (ht : t.history = s.history ++ extra)
    (h : CausalOrd p s)
    (hnew : ∀ (i : Nat) (x : Occurrence), s.history.length ≤ i → (s.history ++ extra)[i]? = some x →
      (p.withQuiet = Bool.true → ∀ q, x = .issued (Delivered.owner q) (p.quietWait q) →
        (∃ dIdx < i, ∃ st, (s.history ++ extra)[dIdx]? = some (.delivered (Delivered.owner q) (p.dataTx q) st)) ∧
        (p.combine = Bool.false → ∃ dIdx < i, ∃ st, (s.history ++ extra)[dIdx]? = some (.delivered (Delivered.owner q) (p.headerTx q) st))) ∧
      (p.withQuiet = Bool.true → ∀ q, x = .issued (Delivered.owner q) (p.notify q) →
        ∃ qIdx < i, (s.history ++ extra)[qIdx]? = some (.issued (Delivered.owner q) (p.quietWait q))) ∧
      (∀ q, x = .issued (Delivered.owner q) (p.waitFor q) →
        ∃ rIdx < i, (s.history ++ extra)[rIdx]? = some (.issued (Delivered.owner (q.2, q.1)) (p.notify (q.2, q.1)))) ∧
      (∀ q, x = .issued (Delivered.owner q) (ctaExit q) →
        ∃ wIdx < i, (s.history ++ extra)[wIdx]? = some (.issued (Delivered.owner q) (p.waitFor q))) ∧
      (∀ d, x = .issued (hostActor d) (hostJoin p.W d) →
        ∀ s' : Fin p.W, ∃ eIdx < i, (s.history ++ extra)[eIdx]? = some (.issued (Delivered.owner (d, s')) (ctaExit (d, s'))))) :
    CausalOrd p t := by
  have lift {k : Nat} {y : Occurrence} (hlt : k < s.history.length) (hget : s.history[k]? = some y) :
      t.history[k]? = some y := by
    rw [ht, List.getElem?_append_left hlt]; exact hget
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hqw i q hget
    rw [ht] at hget
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨⟨dIdx, hdlt, st, hdget⟩, hhd⟩ := h.deliveryBeforeQuiet hqw i q hget
      exact ⟨⟨dIdx, hdlt, st, lift (Nat.lt_trans hdlt hlt) hdget⟩, fun hc =>
        let ⟨d2, hd2, st2, hg2⟩ := hhd hc
        ⟨d2, hd2, st2, lift (Nat.lt_trans hd2 hlt) hg2⟩⟩
    · simpa only [ht] using (hnew i _ (Nat.le_of_not_lt hlt) hget).1 hqw q rfl
  · intro hqw i q hget
    rw [ht] at hget
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨qIdx, hqlt, hqget⟩ := h.quietBeforeNotify hqw i q hget
      exact ⟨qIdx, hqlt, lift (Nat.lt_trans hqlt hlt) hqget⟩
    · simpa only [ht] using (hnew i _ (Nat.le_of_not_lt hlt) hget).2.1 hqw q rfl
  · intro i q hget
    rw [ht] at hget
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨rIdx, hrlt, hrget⟩ := h.notifyBeforeWaitFor i q hget
      exact ⟨rIdx, hrlt, lift (Nat.lt_trans hrlt hlt) hrget⟩
    · simpa only [ht] using (hnew i _ (Nat.le_of_not_lt hlt) hget).2.2.1 q rfl
  · intro i q hget
    rw [ht] at hget
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨wIdx, hwlt, hwget⟩ := h.waitForBeforeExit i q hget
      exact ⟨wIdx, hwlt, lift (Nat.lt_trans hwlt hlt) hwget⟩
    · simpa only [ht] using (hnew i _ (Nat.le_of_not_lt hlt) hget).2.2.2.1 q rfl
  · intro i d hget
    rw [ht] at hget
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hget
      intro s'
      obtain ⟨eIdx, helt, heget⟩ := h.exitBeforeJoin i d hget s'
      exact ⟨eIdx, helt, lift (Nat.lt_trans helt hlt) heget⟩
    · simpa only [ht] using (hnew i _ (Nat.le_of_not_lt hlt) hget).2.2.2.2 d rfl

private theorem runCausalOrd {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState}
    (hfresh : FreshSignals p init) (hjoin0 : InitializedJoinWords p.W init) {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    CausalOrd p f := by
  have go {u v : Config Nat} {xs} (r : Run (launch p reach w) u xs v)
      (hpre : ∃ pre, Run (launch p reach w) ((launch p reach w).initial init) pre u)
      (h : CausalOrd p u) : CausalOrd p v := by
    induction r with
    | nil => exact h
    | @cons s t_ u' c cs' one _ ih =>
      obtain ⟨pre, hrun⟩ := hpre
      apply ih ⟨pre ++ [c], appendRun hrun (.cons one (.nil _))⟩
      cases one with
      | @segment a_ pc_ seg_ mem_ _ _ _ _ _ =>
        exact causalOrd_extend rfl h (fun i x hge hget => by
          rw [List.getElem?_append_right hge] at hget
          have hm : x = Occurrence.segment a_ (seg_.reads s.mem) (seg_.writes s.mem) := by
            have := List.mem_of_getElem? hget
            simpa only [List.mem_singleton] using this
          refine ⟨(fun _ _ hc => by rw [hm] at hc; cases hc),
            (fun _ _ hc => by rw [hm] at hc; cases hc),
            (fun _ hc => by rw [hm] at hc; cases hc),
            (fun _ hc => by rw [hm] at hc; cases hc),
            (fun _ hc => by rw [hm] at hc; cases hc)⟩)
      | @deliver _ _ o_ _ _ _ _ _ _ _ _ _ =>
        exact causalOrd_extend rfl h (fun i x hge hget => by
          rw [List.getElem?_append_right hge] at hget
          have hm : x = Occurrence.delivered o_.owner o_.transfer o_.start := by
            have := List.mem_of_getElem? hget
            simpa only [List.mem_singleton] using this
          refine ⟨(fun _ _ hc => by rw [hm] at hc; cases hc),
            (fun _ _ hc => by rw [hm] at hc; cases hc),
            (fun _ hc => by rw [hm] at hc; cases hc),
            (fun _ hc => by rw [hm] at hc; cases hc),
            (fun _ hc => by rw [hm] at hc; cases hc)⟩)
      | @fire actor x es k final vs atPC _ grp =>
        have hpos := runPosition hrun actor
        rw [atPC] at hpos
        obtain ⟨n, e, hgetP, rfl, rfl, rfl, hseen⟩ := hpos
        cases grp with
        | cons _ _ _ hf rest =>
          cases rest
          apply causalOrd_extend rfl h
          intro i y hge hget
          have hlen := (List.getElem?_eq_some_iff.mp hget).1
          simp only [List.length_append, List.length_singleton] at hlen
          have hi : i = s.history.length := by omega
          subst hi
          rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hget
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
          subst hget
          have lift {k' : Nat} {z : Occurrence} (hk : k' < s.history.length) (hg : s.history[k']? = some z) :
              (s.history ++ [.issued actor x])[k']? = some z := by
            rw [List.getElem?_append_left hk]; exact hg
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · -- 1. `deliveryBeforeQuiet`
            intro hqw q hEq
            obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj hEq
            cases hf with
            | wait _ _ _ _ _ old hread henabled =>
              have hcnt : p.putsThreshold ≤
                  s.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) +
                  (if p.combine then 0 else s.trace.countP (fun z => decide (z.2 = Event.complete (p.headerTx q)))) := by
                have h1 : old = Counter.value (launch p reach w).initialCount s.trace (.delivered (Delivered.owner q)) := by
                  simp [Machine.count?] at hread; exact hread.symm
                have h2 := counter_value_delivered hrun q
                change p.putsThreshold ≤ old at henabled
                omega
              have hdLe := complete_plus_pending_le_one hrun (p.dataTx q)
              have hhLe := complete_plus_pending_le_one hrun (p.headerTx q)
              have find_del (tr : Transfer) (hown_eq : ∀ q'', tr = p.dataTx q'' ∨ (p.combine = Bool.false ∧ tr = p.headerTx q'') → q'' = q)
                  (hpos' : 0 < s.trace.countP (fun z => decide (z.2 = Event.complete tr))) :
                  ∃ dIdx < s.history.length, ∃ st,
                    (s.history ++ [.issued (Delivered.owner q) (p.quietWait q)])[dIdx]? =
                      some (.delivered (Delivered.owner q) tr st) := by
                obtain ⟨⟨a', ev'⟩, hm, hEq'⟩ := List.countP_pos_iff.mp hpos'
                have hev : ev' = Event.complete tr := of_decide_eq_true hEq'
                subst hev
                obtain ⟨o, hoMem, hoEv⟩ := List.mem_filterMap.mp hm
                cases o with
                | segment _ _ _ => simp [Occurrence.event?] at hoEv
                | issued prog' e' =>
                  simp only [Occurrence.event?, Option.some.injEq] at hoEv
                  have he' := congrArg Prod.snd hoEv
                  have hin' := issued_mem_plan hrun hoMem
                  unfold plan at hin'
                  cases hq' : Params.agentRoute p.W prog' with
                  | none =>
                    rw [hq'] at hin'
                    cases hr' : hostRank p.W prog' with
                    | none => simp [hr'] at hin'
                    | some d' =>
                      rw [hr'] at hin'
                      cases hostEmit_cases hin'
                      simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at he'
                  | some q' =>
                    rw [hq'] at hin'
                    rcases ctaEmit_cases hin' with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
                      simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                        Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                        ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at he'
                | delivered a'' tr'' st'' =>
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoEv
                  obtain ⟨rfl, htrEq⟩ := hoEv
                  have htr' := Event.complete.inj htrEq; subst htr'
                  obtain ⟨q'', hown'', htx''⟩ := (runTicketsAndDelivered hrun).2 a'' tr'' st'' hoMem
                  have hqq : q'' = q := hown_eq q'' htx''
                  subst hqq
                  obtain ⟨dIdx, hdget⟩ := List.mem_iff_getElem?.mp hoMem
                  have hdlt := (List.getElem?_eq_some_iff.mp hdget).1
                  exact ⟨dIdx, hdlt, st'', hown'' ▸ lift hdlt hdget⟩
              have hdata_own : ∀ q'', p.dataTx q = p.dataTx q'' ∨ (p.combine = Bool.false ∧ p.dataTx q = p.headerTx q'') → q'' = q := by
                intro q'' h_
                rcases h_ with h_ | ⟨_, h_⟩
                · exact (Params.dataTx_inj p h_).symm
                · exact (p.dataTx_ne_headerTx q q'' h_).elim
              have hhead_own : ∀ q'', p.headerTx q = p.dataTx q'' ∨ (p.combine = Bool.false ∧ p.headerTx q = p.headerTx q'') → q'' = q := by
                intro q'' h_
                rcases h_ with h_ | ⟨_, h_⟩
                · exact (p.dataTx_ne_headerTx q'' q h_.symm).elim
                · exact (Params.headerTx_inj p h_).symm
              cases hc : p.combine
              · simp only [hc, Params.putsThreshold, Bool.false_eq_true, ↓reduceIte] at hcnt
                have hposD : 0 < s.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) := by omega
                have hposH : 0 < s.trace.countP (fun z => decide (z.2 = Event.complete (p.headerTx q))) := by omega
                exact ⟨find_del (p.dataTx q) hdata_own hposD, fun _ => find_del (p.headerTx q) hhead_own hposH⟩
              · simp only [hc, Params.putsThreshold, ↓reduceIte, Nat.add_zero] at hcnt
                have hposD : 0 < s.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) := by omega
                exact ⟨find_del (p.dataTx q) hdata_own hposD, fun hfalse => by cases hfalse⟩
          · -- 2. `quietBeforeNotify`
            intro hqw q hEq
            obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj hEq
            rw [plan_owner] at hgetP hseen
            have hn : n = ctaBaseLen p - 2 := by
              unfold ctaCode Params.ctaCode at hgetP
              unfold ctaBaseLen
              cases hc : p.combine <;> simp [hc, hqw] at hgetP ⊢
              · have hlt : n < 11 := by
                  have := (List.getElem?_eq_some_iff.mp hgetP).1; simpa using this
                interval_cases n <;>
                  simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                    Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                    ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
                    GridSignals.word, joinWord] at hgetP
                rfl
              · have hlt : n < 10 := by
                  have := (List.getElem?_eq_some_iff.mp hgetP).1; simpa using this
                interval_cases n <;>
                  simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                    Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                    ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
                    GridSignals.word, joinWord] at hgetP
                rfl
            have hqMem : p.quietWait q ∈ programEvents s.history (Delivered.owner q) := by
              rw [hseen, hn]
              unfold ctaCode Params.ctaCode ctaBaseLen
              cases hc : p.combine <;> simp [hqw]
            obtain ⟨qIdx, hqlt, hqget⟩ := mem_history_of_mem_programEvents hqMem
            exact ⟨qIdx, hqlt, lift hqlt hqget⟩
          · -- 3. `notifyBeforeWaitFor`
            intro q hEq
            obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj hEq
            cases hf with
            | wait _ _ _ _ _ old hread henabled =>
              have hval := runValues cap width hrun
              change old = p.roundCount at henabled
              subst henabled
              change (s.mem.cell (GridSignals.word p.bank q.2 q.1)).readAs .nat = some p.roundCount at hread
              rcases hval.flagOrNotified (q.2, q.1) with hstill | ⟨rIdx, hrlt, hrget⟩
              · exfalso
                rw [hstill] at hread
                exact hfresh (q.2, q.1) hread
              · exact ⟨rIdx, hrlt, lift hrlt hrget⟩
          · -- 4. `waitForBeforeExit`
            intro q hEq
            obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj hEq
            rw [plan_owner] at hgetP hseen
            have hn : n = ctaBaseLen p := by
              unfold ctaCode Params.ctaCode at hgetP
              unfold ctaBaseLen
              cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hgetP ⊢
              all_goals
                have hlt := (List.getElem?_eq_some_iff.mp hgetP).1
                simp at hlt
                interval_cases n <;>
                  simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                    Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                    ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
                    GridSignals.word, joinWord] at hgetP
                rfl
            have hwMem : p.waitFor q ∈ programEvents s.history (Delivered.owner q) := by
              rw [hseen, hn]
              unfold ctaCode Params.ctaCode ctaBaseLen
              cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp
            obtain ⟨wIdx, hwlt, hwget⟩ := mem_history_of_mem_programEvents hwMem
            exact ⟨wIdx, hwlt, lift hwlt hwget⟩
          · -- 5. `exitBeforeJoin`
            intro d hEq
            obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj hEq
            cases hf with
            | wait _ _ _ _ _ old hread henabled =>
              have hval := (runValues cap width hrun).joinWordVal hjoin0 d
              change (s.mem.cell (joinWord d)).readAs .nat = some old at hread
              rw [hval] at hread
              cases hread
              change (joinParticipants p.W d).length ≤ exitCount p s.history d at henabled
              rw [joinParticipants_length] at henabled
              have hctaLe : ∀ s' : Fin p.W,
                  (programEvents s.history (Delivered.owner (d, s'))).countP
                    (fun e => decide (e.event = (ctaExit (d, s')).event)) ≤ 1 := by
                intro s'
                obtain ⟨m, hm⟩ := programEvents_prefix hrun (Delivered.owner (d, s'))
                rw [hm, plan_owner]
                refine Nat.le_trans (countP_take_le _ m _) ?_
                unfold ctaCode Params.ctaCode
                cases hc : p.combine <;> cases hqw : p.withQuiet <;>
                  simp [Params.arrive, Params.atPhase, Params.issue, Params.fence,
                    Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify,
                    GridSignals.waitFor, ctaExit, joinBookkeeping,
                    CurrentStreamOrder.Bookkeeping.release, GridSignals.word, joinWord]
              have hctaAll := finRange_all_eq_one_of_sum_ge _ hctaLe henabled
              intro s'
              have hposS : 0 < (programEvents s.history (Delivered.owner (d, s'))).countP
                  (fun e => decide (e.event = (ctaExit (d, s')).event)) := by rw [hctaAll s']; omega
              obtain ⟨e0, he0Mem, he0Eq⟩ := List.countP_pos_iff.mp hposS
              have hev0 := of_decide_eq_true he0Eq
              have he0In : e0 ∈ ctaCode p (d, s') := by
                obtain ⟨m, hm⟩ := programEvents_prefix hrun (Delivered.owner (d, s'))
                rw [hm, plan_owner] at he0Mem; exact List.mem_of_mem_take he0Mem
              have he0 : e0 = ctaExit (d, s') := by
                rcases ctaEmit_cases he0In with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
                all_goals try simp [Params.arrive, Params.atPhase, Params.issue, Params.fence,
                  Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify,
                  GridSignals.waitFor, ctaExit, joinBookkeeping,
                  CurrentStreamOrder.Bookkeeping.release, GridSignals.word, joinWord] at hev0
                rfl
              subst he0
              obtain ⟨eIdx, helt, heget⟩ := mem_history_of_mem_programEvents he0Mem
              exact ⟨eIdx, helt, lift helt heget⟩
  exact go run ⟨[], .nil _⟩
    ⟨fun _ _ _ hget => by simp [Launch.initial] at hget,
     fun _ _ _ hget => by simp [Launch.initial] at hget,
     fun _ _ hget => by simp [Launch.initial] at hget,
     fun _ _ hget => by simp [Launch.initial] at hget,
     fun _ _ hget => by simp [Launch.initial] at hget⟩

/-! ### Helper accessibility, footprint, and `SoundLaunch` proofs -/

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  cases a with
  | rank _ => rfl
  | cta c => exact σ.setBlock_block c.rank c.pid
  | group c g => exact σ.setSubView_subView (.group c g)
  | thread c g t => exact σ.setSubView_subView (.thread c g t)

private theorem readOnlySeg_footprintSound (a : Agent) (rs : Set Addr) :
    ({ agent := a, run := some, reads := fun _ => rs, writes := fun _ => ∅ } : Segment).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by cases h; exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ _ _ hl := ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => hp.elim, hl⟩⟩

private theorem owner_within_of_plan {p : Params} {a : Agent} {x : Emission} (hx : x ∈ plan p a) :
    x.actor.within a := by
  unfold plan at hx
  cases hq : Params.agentRoute p.W a with
  | none =>
    rw [hq] at hx
    cases hr : hostRank p.W a with
    | none => simp [hr] at hx
    | some d =>
      rw [hr] at hx
      have ha : a = hostActor d := hostActor_of_hostRank hr
      subst ha
      cases hostEmit_cases hx
      simp [hostJoin, hostActor, Agent.within, Agent.rankOf]
  | some q =>
    rw [hq] at hx
    have ha : a = Delivered.owner q := Params.owner_of_agentRoute hq
    subst ha
    rcases ctaEmit_cases hx with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
      simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
        Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        GridSignals.elected, Delivered.owner, ctaExit, Agent.within, Agent.cta?]

private theorem accessible_of_plan {p : Params} {a : Agent} {x : Emission} (hx : x ∈ plan p a) :
    x.event.AccessibleBy Params.symmRegion x.actor := by
  unfold plan at hx
  cases hq : Params.agentRoute p.W a with
  | none =>
    rw [hq] at hx
    cases hr : hostRank p.W a with
    | none => simp [hr] at hx
    | some d =>
      rw [hr] at hx
      cases hostEmit_cases hx
      intro k addr m hm
      simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses,
        joinWord, hostActor] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact ⟨trivial, Or.inl rfl⟩
  | some q =>
    rw [hq] at hx
    rcases ctaEmit_cases hx with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
    all_goals intro k addr m hm
    all_goals try (simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
      Params.quietWait, Params.dataTx, Params.headerTx, Delivered.transfer,
      Event.accesses, Bump.accesses] at hm)
    · simp [Params.notify, GridSignals.notify, GridSignals.word] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact ⟨trivial, Or.inr rfl⟩
    · simp [Params.waitFor, GridSignals.waitFor, GridSignals.word] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact ⟨trivial, Or.inr rfl⟩
    · simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.accesses,
        Bump.accesses, joinWord, Delivered.owner] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact ⟨trivial, Or.inl rfl⟩

private theorem transfer_accessible {p : Params} {o : Outstanding}
    (htick :
      (∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧ o.values = none) ∨
      (p.combine = Bool.false ∧ ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧ o.values = none)) :
    (Event.complete o.transfer).AccessibleBy Params.symmRegion o.owner := by
  intro k addr m hm
  rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
  all_goals rw [htr] at hm
  all_goals simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses,
    Delivered.source, Delivered.dest, payload, headers, List.mem_map] at hm
  all_goals rcases hm with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩
  all_goals exact ⟨trivial, Or.inr rfl⟩

private theorem split_filterMap_event {h : History} {pre post : Trace} {x : Agent × Event}
    (hsplit : h.filterMap Occurrence.event? = pre ++ x :: post) :
    ∃ (n : Nat) (o : Occurrence),
      h[n]? = some o ∧ o.event? = some x ∧
      (h.take n).filterMap Occurrence.event? = pre := by
  induction h generalizing pre with
  | nil => simp at hsplit
  | cons u us ih =>
    cases hu : u.event? with
    | none =>
      simp only [List.filterMap_cons, hu] at hsplit
      obtain ⟨n, o, hget, hev, hpre⟩ := ih hsplit
      exact ⟨n + 1, o, by simpa using hget, hev, by simp [hu, hpre]⟩
    | some y =>
      simp only [List.filterMap_cons, hu] at hsplit
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at hsplit
        exact ⟨0, u, rfl, hsplit.1 ▸ hu, rfl⟩
      | cons p0 ps =>
        simp only [List.cons_append, List.cons.injEq] at hsplit
        obtain ⟨rfl, htail⟩ := hsplit
        obtain ⟨n, o, hget, hev, hpre⟩ := ih htail
        exact ⟨n + 1, o, by simpa using hget, hev, by simp [hu, hpre]⟩

private theorem take_split_prefix {α : Type} {xs pre post : List α} {y : α} {n : Nat}
    (h1 : xs.take n = pre ++ y :: post) :
    ∃ k < n, xs[k]? = some y ∧ xs.take k = pre := by
  have hklt : pre.length < (xs.take n).length := by rw [h1]; simp
  have hlt_n : pre.length < n := Nat.lt_of_lt_of_le hklt (List.length_take_le n xs)
  refine ⟨pre.length, hlt_n, ?_, ?_⟩
  · have hget : (xs.take n)[pre.length]? = some y := by rw [h1]; simp
    rwa [List.getElem?_take_of_lt hlt_n] at hget
  · have htake : (xs.take n).take pre.length = pre := by rw [h1]; simp
    rwa [List.take_take, Nat.min_eq_left (Nat.le_of_lt hlt_n)] at htake

private theorem arrivals_eq_countP_arrive {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    {n : Nat} (q : Route p.W) :
    Trace.arrivals ((f.history.take n).filterMap Occurrence.event?) (Delivered.owner q) (Params.phaseOf q) =
      (programEvents (f.history.take n) (Delivered.owner q)).countP
        (fun e => decide (e.event = (Params.arrive q).event)) := by
  have hdel := (runTicketsAndDelivered run).2
  have hstep : ∀ (hs : History), (∀ o ∈ hs, o ∈ f.history) →
      Trace.arrivals (hs.filterMap Occurrence.event?) (Delivered.owner q) (Params.phaseOf q) =
        (programEvents hs (Delivered.owner q)).countP (fun e => decide (e.event = (Params.arrive q).event)) := by
    intro hs hsub
    induction hs with
    | nil => rfl
    | cons o os ih =>
      have hih := ih (fun y hy => hsub y (List.mem_cons_of_mem o hy))
      have ho := hsub o List.mem_cons_self
      cases o with
      | segment _ _ _ => simpa [Trace.arrivals, Occurrence.event?, programEvents] using hih
      | delivered a t st =>
        obtain ⟨q', _, htx⟩ := hdel a t st ho
        have hnot : (Event.complete t).bump?.map Bump.counter ≠ some (Params.phaseOf q) := by
          rcases htx with rfl | ⟨_, rfl⟩ <;> simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.bump?, Params.phaseOf]
        simp only [Trace.arrivals, List.filterMap_cons, Occurrence.event?, List.countP_cons,
          programEvents, hnot, and_false, decide_false]
        exact hih
      | issued prog e =>
        have hin := issued_mem_plan run ho
        unfold Trace.arrivals at hih ⊢
        simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
        by_cases hprog : prog = Delivered.owner q
        · subst hprog
          rw [plan_owner] at hin
          simp only [programEvents, List.filterMap_cons, ↓reduceIte, List.countP_cons]
          have hbool : decide (e.actor = Delivered.owner q ∧ e.event.bump?.map Bump.counter = some (Params.phaseOf q)) =
              decide (e.event = (Params.arrive q).event) := by
            rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
              simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
                Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
          rw [hbool]; unfold programEvents at hih
          by_cases hcond : e.event = (Params.arrive q).event
          · rw [decide_eq_true hcond]; simp only [↓reduceIte]; exact congrArg (· + 1) hih
          · rw [decide_eq_false hcond]; simp only [Bool.false_eq_true, ↓reduceIte]; exact hih
        · simp only [programEvents, List.filterMap_cons, hprog, ↓reduceIte]
          have hfalse : decide (e.actor = Delivered.owner q ∧ e.event.bump?.map Bump.counter = some (Params.phaseOf q)) = Bool.false := by
            unfold plan at hin
            cases hq' : Params.agentRoute p.W prog with
            | none =>
              rw [hq'] at hin
              cases hr' : hostRank p.W prog with
              | none => simp [hr'] at hin
              | some d' =>
                rw [hr'] at hin
                cases hostEmit_cases hin
                simp [hostJoin, hostActor, Delivered.owner]
            | some q' =>
              rw [hq'] at hin
              have hne : Delivered.owner q' ≠ Delivered.owner q := (Params.owner_of_agentRoute hq') ▸ hprog
              rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
                simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
                  Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                  ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.bump?, hne]
          rw [hfalse]; unfold programEvents at hih; exact hih
  exact hstep (f.history.take n) (fun o ho => List.mem_of_mem_take ho)

private theorem roster_discipline {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    RosterDiscipline (launch p reach w) f.trace := by
  intro pre x post hsplit c hbar
  obtain ⟨n, o, hget, hoEv, hpreEq⟩ := split_filterMap_event hsplit
  have hdel := (runTicketsAndDelivered run).2
  have hmemO : o ∈ f.history := List.mem_of_getElem? hget
  -- Also observe `(programEvents (f.history.take n) prog)` is a prefix of `programEvents f.history prog`.
  constructor
  · -- Bump clause
    intro b hb hbc
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoEv
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoEv; subst hoEv
      obtain ⟨q, _, htx⟩ := hdel a t st hmemO
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.bump?] at hb; cases hb; rw [← hbc] at hbar; cases hbar)
    | issued prog e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoEv; subst hoEv
      have hin := issued_mem_plan run hmemO
      unfold plan at hin
      cases hq : Params.agentRoute p.W prog with
      | none =>
        rw [hq] at hin
        cases hr : hostRank p.W prog with
        | none => simp [hr] at hin
        | some d =>
          rw [hr] at hin
          cases hostEmit_cases hin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb
      | some q =>
        rw [hq] at hin
        have hprog := Params.owner_of_agentRoute hq; subst hprog
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals try (simp [Params.atPhase, Params.issue, Params.fence, Params.quietWait,
          Params.waitFor, GridSignals.waitFor, Event.bump?] at hb)
        · -- `arrive q` on `.phase (ctaOf q) 0`
          simp only [Params.arrive, Option.some.injEq] at hb
          subst hb; subst hbc
          refine ⟨[Delivered.owner q], .atomic .cta .release, rfl, List.nodup_singleton _, rfl,
            List.mem_cons_self .., rfl, ?_⟩
          dsimp only [Params.arrive]
          rw [← hpreEq, arrivals_eq_countP_arrive run q]
          obtain ⟨m, hm⟩ := programEvents_prefix run (Delivered.owner q)
          have hsplitH : f.history = f.history.take n ++ (.issued (Delivered.owner q) (Params.arrive q)) :: f.history.drop (n + 1) := by
            have hlt := (List.getElem?_eq_some_iff.mp hget).1
            have hv := (List.getElem?_eq_some_iff.mp hget).2
            conv_lhs => rw [← List.take_append_drop n f.history, List.drop_eq_getElem_cons hlt, hv]
          have hpeSplit : programEvents f.history (Delivered.owner q) =
              programEvents (f.history.take n) (Delivered.owner q) ++
                Params.arrive q :: programEvents (f.history.drop (n + 1)) (Delivered.owner q) := by
            conv_lhs => rw [hsplitH]
            simp [programEvents, List.filterMap_append]
          rw [hm, plan_owner] at hpeSplit
          obtain ⟨k, _, hkget, hktake⟩ := take_split_prefix hpeSplit
          have hklt : k < (ctaCode p q).length := (List.getElem?_eq_some_iff.mp hkget).1
          rw [← hktake]
          have hcases : k = 0 ∨ k = (if p.combine then 0 else 1) + (if p.withQuiet then 1 else 0) + 4 := by
            unfold ctaCode Params.ctaCode at hkget hklt
            cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hkget hklt ⊢
            all_goals interval_cases k <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hkget <;>
              omega
          rcases hcases with rfl | hk2
          · left; simp
          · right
            have hcnt : ((ctaCode p q).take k).countP (fun e => decide (e.event = (Params.arrive q).event)) = 1 := by
              rw [hk2]; unfold ctaCode Params.ctaCode
              cases hc : p.combine <;> cases hqw : p.withQuiet <;>
                simp [Params.arrive, Params.atPhase, Params.issue, Params.fence,
                  Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                  ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
            rw [hcnt, List.length_singleton, Nat.mul_one]
            refine ⟨.atomic .cta .acquire, ?_⟩
            have hmemW : Params.atPhase q 1 ∈ programEvents (f.history.take n) (Delivered.owner q) := by
              rw [← hktake, hk2]; unfold ctaCode Params.ctaCode
              cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp
            obtain ⟨o', ho'Mem, ho'Eq⟩ := List.mem_filterMap.mp hmemW
            apply List.mem_filterMap.mpr
            refine ⟨o', ho'Mem, ?_⟩
            cases o' with
            | segment _ _ _ => simp at ho'Eq
            | delivered _ _ _ => simp at ho'Eq
            | issued b' y' =>
              by_cases hb' : b' = Delivered.owner q
              · subst hb'; simp at ho'Eq; subst ho'Eq; rfl
              · simp [hb'] at ho'Eq
        · -- `notify q`: `.word _` is not a barrier
          simp only [Params.notify, GridSignals.notify, Option.some.injEq] at hb
          subst hb; rw [← hbc] at hbar; cases hbar
        · -- `ctaExit q`: `.word (joinWord q.1)` is not a barrier
          simp only [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, Event.bump?,
            Option.some.injEq] at hb
          subst hb; rw [← hbc] at hbar; cases hbar
  · -- Wait clause
    intro cmp thr m members hwait hros
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoEv
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoEv; subst hoEv; cases hwait
    | issued prog e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoEv; subst hoEv
      have hin := issued_mem_plan run hmemO
      unfold plan at hin
      cases hq : Params.agentRoute p.W prog with
      | none =>
        rw [hq] at hin
        cases hr : hostRank p.W prog with
        | none => simp [hr] at hin
        | some d =>
          rw [hr] at hin
          cases hostEmit_cases hin
          simp only [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire,
            Event.wait.injEq] at hwait
          obtain ⟨rfl, _, _, _⟩ := hwait; cases hbar
      | some q =>
        rw [hq] at hin
        have hprog := Params.owner_of_agentRoute hq; subst hprog
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals try (simp [Params.arrive, Params.issue, Params.fence, Params.notify, GridSignals.notify,
          ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hwait)
        · -- `atPhase q 1`
          simp only [Params.atPhase, Event.wait.injEq] at hwait
          obtain ⟨rfl, rfl, rfl, rfl⟩ := hwait
          simp only [launch, Params.phaseOf, Option.some.injEq] at hros
          subst hros
          refine ⟨List.mem_cons_self .., rfl, ?_⟩
          dsimp only [Params.atPhase]
          rw [← hpreEq, arrivals_eq_countP_arrive run q]
          have hsplitH : f.history = f.history.take n ++ (.issued (Delivered.owner q) (Params.atPhase q 1)) :: f.history.drop (n + 1) := by
            have hlt := (List.getElem?_eq_some_iff.mp hget).1
            have hv := (List.getElem?_eq_some_iff.mp hget).2
            conv_lhs => rw [← List.take_append_drop n f.history, List.drop_eq_getElem_cons hlt, hv]
          have hpeSplit : programEvents f.history (Delivered.owner q) =
              programEvents (f.history.take n) (Delivered.owner q) ++
                Params.atPhase q 1 :: programEvents (f.history.drop (n + 1)) (Delivered.owner q) := by
            conv_lhs => rw [hsplitH]
            simp [programEvents, List.filterMap_append]
          obtain ⟨k0, hk0⟩ := programEvents_prefix run (Delivered.owner q)
          rw [hk0, plan_owner] at hpeSplit
          obtain ⟨k, _, hkget, hktake⟩ := take_split_prefix hpeSplit
          have hk : k = 1 := by
            unfold ctaCode Params.ctaCode at hkget
            have hlt := (List.getElem?_eq_some_iff.mp hkget).1
            cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hkget hlt
            all_goals interval_cases k <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hkget
            all_goals rfl
          rw [← hktake, hk]
          simp [ctaCode, Params.ctaCode]
        · -- `quietWait q` on `.delivered _`: not a barrier
          simp only [Params.quietWait, Event.wait.injEq] at hwait
          obtain ⟨rfl, _, _, _⟩ := hwait; cases hbar
        · -- `atPhase q 2`
          simp only [Params.atPhase, Event.wait.injEq] at hwait
          obtain ⟨rfl, rfl, rfl, rfl⟩ := hwait
          simp only [launch, Params.phaseOf, Option.some.injEq] at hros
          subst hros
          refine ⟨List.mem_cons_self .., rfl, ?_⟩
          dsimp only [Params.atPhase]
          rw [← hpreEq, arrivals_eq_countP_arrive run q]
          have hsplitH : f.history = f.history.take n ++ (.issued (Delivered.owner q) (Params.atPhase q 2)) :: f.history.drop (n + 1) := by
            have hlt := (List.getElem?_eq_some_iff.mp hget).1
            have hv := (List.getElem?_eq_some_iff.mp hget).2
            conv_lhs => rw [← List.take_append_drop n f.history, List.drop_eq_getElem_cons hlt, hv]
          have hpeSplit : programEvents f.history (Delivered.owner q) =
              programEvents (f.history.take n) (Delivered.owner q) ++
                Params.atPhase q 2 :: programEvents (f.history.drop (n + 1)) (Delivered.owner q) := by
            conv_lhs => rw [hsplitH]
            simp [programEvents, List.filterMap_append]
          obtain ⟨k0, hk0⟩ := programEvents_prefix run (Delivered.owner q)
          rw [hk0, plan_owner] at hpeSplit
          obtain ⟨k, _, hkget, hktake⟩ := take_split_prefix hpeSplit
          have hk : k = (if p.combine then 0 else 1) + (if p.withQuiet then 1 else 0) + 5 := by
            unfold ctaCode Params.ctaCode at hkget
            have hlt := (List.getElem?_eq_some_iff.mp hkget).1
            cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hkget hlt ⊢
            all_goals interval_cases k <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hkget
            all_goals rfl
          rw [← hktake, hk]
          unfold ctaCode Params.ctaCode
          cases hc : p.combine <;> cases hqw : p.withQuiet <;>
            simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
              Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
        · -- `waitFor q` on `.word _`: not a barrier
          simp only [Params.waitFor, GridSignals.waitFor, Event.wait.injEq] at hwait
          obtain ⟨rfl, _, _, _⟩ := hwait; cases hbar

/-- Unconditional `SoundLaunch` for the single-scheduler full-grid host-return launch (all 7
fields, including M2 `RosterDiscipline` for CTA `.phase` rosters and `FootprintSound` for every
host-return read segment). -/
theorem sound_launch (p : Params) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (launch p reach w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    dsimp only [launch]
    cases hr : hostRank p.W a with
    | none => exact readOnlySeg_footprintSound a ∅
    | some d =>
      by_cases hpc1 : pc = 1
      · simp only [hpc1, ↓reduceIte]; exact readOnlySeg_footprintSound (hostActor d) (hostReadSet p d)
      · simp only [hpc1, ↓reduceIte]; exact readOnlySeg_footprintSound a ∅
  pidLength a c hstart hcta := by
    simp only [launch] at hstart
    split at hstart
    · rename_i hor
      rcases Bool.or_eq_true_iff.mp hor with h1 | h2
      · obtain ⟨q, hq⟩ := Option.isSome_iff_exists.mp h1
        have ha := Params.owner_of_agentRoute hq
        subst ha; simp [Delivered.owner, Agent.cta?] at hcta; subst hcta; rfl
      · obtain ⟨d, hd⟩ := Option.isSome_iff_exists.mp h2
        have ha := hostActor_of_hostRank hd
        subst ha; simp [hostActor, Agent.cta?] at hcta
    · cases hstart
  groups a pc s h t k hnext := by
    simp only [launch] at hnext
    cases hget : (plan p a)[pc]? with
    | none => simp [hget] at hnext
    | some e =>
      simp only [hget, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, fun y hy => ?_⟩
      simp only [List.mem_singleton] at hy; subst hy
      exact owner_within_of_plan (List.mem_of_getElem? hget)
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have owner_eq_or_t0 : ∀ o ∈ f.history, o.program? = some a →
        o.owner = a ∨ ∃ q : Route p.W, a = Delivered.owner q ∧ o.owner = GridSignals.elected q.1 q.2 := by
      intro o ho hpo
      cases o with
      | segment b _ _ => simp [Occurrence.program?] at hpo; subst hpo; exact Or.inl rfl
      | delivered _ _ _ => simp [Occurrence.program?] at hpo
      | issued b e =>
        simp [Occurrence.program?] at hpo; subst b
        have hin := issued_mem_plan run ho
        unfold plan at hin
        cases hq : Params.agentRoute p.W a with
        | none =>
          rw [hq] at hin
          cases hr : hostRank p.W a with
          | none => simp [hr] at hin
          | some d =>
            rw [hr] at hin
            have ha := hostActor_of_hostRank hr; subst ha
            cases hostEmit_cases hin
            exact Or.inl rfl
        | some q =>
          rw [hq] at hin
          have ha := Params.owner_of_agentRoute hq; subst ha
          rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
          all_goals try exact Or.inl rfl
          all_goals exact Or.inr ⟨q, rfl, rfl⟩
    have refl_w : ∀ z : Agent, z.within z := fun z => by cases z <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
    have t0_w (q : Route p.W) : (GridSignals.elected q.1 q.2).within (Delivered.owner q) := by
      simp [GridSignals.elected, Delivered.owner, Agent.within, Agent.cta?]
    rcases owner_eq_or_t0 x hx hpx with hx' | ⟨q, rfl, hx'⟩ <;>
      rcases owner_eq_or_t0 y hy hpy with hy' | ⟨q', hq', hy'⟩
    · rw [hx', hy']; exact Or.inl (refl_w a)
    · rw [hx', hq', hy']; exact Or.inr (t0_w q')
    · rw [hx', hy']; exact Or.inl (t0_w q)
    · have := Params.owner_inj hq'; subst this; rw [hx', hy']; exact Or.inl (refl_w _)
  uniqueThreadPath s sched f run x hx y hy c g t hxo hyo a b hpx hpy := by
    have prog_of_thread : ∀ o ∈ f.history, o.owner = .thread c g t → ∀ p0, o.program? = some p0 → p0 = .cta c := by
      intro o ho hown p0 hp0
      cases o with
      | segment p1 _ _ =>
        simp [Occurrence.owner] at hown; subst hown
        simp [Occurrence.program?] at hp0; subst hp0
        exact ((unstarted_pc_none run rfl rfl).2 _ ho rfl).elim
      | delivered _ _ _ => simp [Occurrence.program?] at hp0
      | issued p1 e =>
        simp [Occurrence.program?] at hp0; subst p1
        have hin := issued_mem_plan run ho
        have hw := owner_within_of_plan hin
        change e.actor = .thread c g t at hown
        rw [hown] at hw
        unfold plan at hin
        cases hq : Params.agentRoute p.W p0 with
        | none =>
          rw [hq] at hin
          cases hr : hostRank p.W p0 with
          | none => simp [hr] at hin
          | some d =>
            rw [hr] at hin
            cases hostEmit_cases hin
            simp [hostJoin, hostActor] at hown
        | some q =>
          have ha := Params.owner_of_agentRoute hq; subst ha
          simp [Delivered.owner, Agent.within, Agent.cta?] at hw
          rw [hw]; rfl
    exact (prog_of_thread x hx hxo a hpx).trans (prog_of_thread y hy hyo b hpy).symm
  rosters s sched f run := roster_discipline run

/-! ### Happens-before from every NBI delivery to the destination host-return read (via signed M6 `QuietCompletionEdge`, works under both `.ownRank` and `.global`) -/

private theorem countP_ge_two_of_indices {α : Type} {xs : List α} {pred : α → Bool}
    {i j : Nat} {x y : α} (hij : i < j) (hi : xs[i]? = some x) (hj : xs[j]? = some y)
    (hpx : pred x = Bool.true) (hpy : pred y = Bool.true) : 2 ≤ xs.countP pred := by
  induction xs generalizing i j with
  | nil => simp at hi
  | cons u us ih =>
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
        simp only [List.getElem?_cons_succ] at hj
        rw [List.countP_cons, hpx]
        simp only [↓reduceIte]
        have hpos : 0 < us.countP pred := List.countP_pos_iff.mpr ⟨y, List.mem_of_getElem? hj, hpy⟩
        omega
    | succ i' =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem?_cons_succ] at hi hj
        have hsub := ih (Nat.lt_of_succ_lt_succ hij) hi hj
        rw [List.countP_cons]; cases pred u <;> omega

private theorem countP_trace_complete_eq (h : History) (t : Transfer) :
    (h.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.complete t)) =
      h.countP (fun o => match o.event? with | some z => decide (z.2 = Event.complete t) | none => Bool.false) := by
  induction h with
  | nil => rfl
  | cons u us ih =>
    cases hu : u.event? with
    | none => simp [hu, ih]
    | some z =>
      simp only [List.filterMap_cons, hu]
      rw [List.countP_cons, List.countP_cons, hu, ih]

private theorem delivery_unique_index {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    {t : Transfer} {i j : Nat} {a1 a2 : Agent} {s1 s2 : Nat}
    (hi : f.history[i]? = some (.delivered a1 t s1))
    (hj : f.history[j]? = some (.delivered a2 t s2)) : i = j := by
  by_contra hne
  have hle := complete_plus_pending_le_one run t
  have hge : 2 ≤ (f.history.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.complete t)) := by
    rw [countP_trace_complete_eq]
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · exact countP_ge_two_of_indices hlt hi hj (by simp [Occurrence.event?]) (by simp [Occurrence.event?])
    · exact countP_ge_two_of_indices hgt hj hi (by simp [Occurrence.event?]) (by simp [Occurrence.event?])
  have hle' : (f.history.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.complete t)) ≤ 1 := by
    change f.trace.countP (fun z => decide (z.2 = Event.complete t)) ≤ 1
    exact Nat.le_trans (Nat.le_add_right _ _) hle
  omega

private theorem onlyAddsTo_delivered_all {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    (a : Agent) {u : Occurrence} (hu : u ∈ f.history) :
    u.onlyAddsTo (.delivered a) := by
  cases u with
  | segment _ _ _ => intro q hq; cases hq
  | delivered a' t' st' =>
    obtain ⟨q', _, htx⟩ := (runTicketsAndDelivered run).2 a' t' st' hu
    constructor
    · intro b hb _
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hb; subst hb; exact ⟨rfl, fun h => by cases h⟩)
    · intro addr _ hq; cases hq
  | issued prog e =>
    have hin := issued_mem_plan run hu
    unfold plan at hin
    cases hq' : Params.agentRoute p.W prog with
    | none =>
      rw [hq'] at hin
      cases hr' : hostRank p.W prog with
      | none => simp [hr'] at hin
      | some d' =>
        rw [hr'] at hin
        cases hostEmit_cases hin
        simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, hostJoin, joinBookkeeping,
          CurrentStreamOrder.Bookkeeping.acquire]
    | some q' =>
      rw [hq'] at hin
      rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl <;>
        simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, Params.arrive, Params.atPhase, Params.phaseOf,
          Params.issue, Params.fence, Params.quietWait, Params.notify, Params.waitFor,
          GridSignals.notify, GridSignals.waitFor, ctaExit, joinBookkeeping,
          CurrentStreamOrder.Bookkeeping.release]

private theorem onlyAddsTo_joinWord_all {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    (d : Fin p.W) {u : Occurrence} (hu : u ∈ f.history) :
    u.onlyAddsTo (.word (joinWord d)) := by
  cases u with
  | segment a rs ws =>
    rcases (segment_classified run).1 a rs ws hu with ⟨_, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
      (intro q _; simp)
  | delivered a' t' st' =>
    obtain ⟨q', _, htx⟩ := (runTicketsAndDelivered run).2 a' t' st' hu
    constructor
    · intro b hb hbc
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hb; subst hb; cases hbc)
    · intro addr hdst hEq
      have hreg := congrArg Addr.region (Counter.word.inj hEq)
      rcases htx with rfl | ⟨_, rfl⟩
      · simp [Params.dataTx, Delivered.transfer, Delivered.dest, payload, List.mem_map] at hdst
        obtain ⟨_, _, rfl⟩ := hdst; simp [joinWord] at hreg
      · simp [Params.headerTx, Delivered.transfer, Delivered.dest, headers, List.mem_map] at hdst
        obtain ⟨_, _, rfl⟩ := hdst; simp [joinWord] at hreg
  | issued prog e =>
    have hin := issued_mem_plan run hu
    unfold plan at hin
    cases hq' : Params.agentRoute p.W prog with
    | none =>
      rw [hq'] at hin
      cases hr' : hostRank p.W prog with
      | none => simp [hr'] at hin
      | some d' =>
        rw [hr'] at hin
        cases hostEmit_cases hin
        simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, hostJoin, joinBookkeeping,
          CurrentStreamOrder.Bookkeeping.acquire]
    | some q' =>
      rw [hq'] at hin
      rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
      all_goals try simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, Params.arrive, Params.atPhase,
        Params.phaseOf, Params.issue, Params.fence, Params.quietWait, Params.waitFor,
        GridSignals.waitFor, ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
      · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, Params.notify, GridSignals.notify]
        intro hEq
        have hreg := congrArg Addr.region (Counter.word.inj hEq)
        simp [GridSignals.word, joinWord] at hreg

private theorem notify_unique_index {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    {q : Route p.W} {i j : Nat}
    (hi : f.history[i]? = some (.issued (Delivered.owner q) (p.notify q)))
    (hj : f.history[j]? = some (.issued (Delivered.owner q) (p.notify q))) : i = j := by
  by_contra hne
  have hle : (programEvents f.history (Delivered.owner q)).countP (fun e => decide (e.event = (p.notify q).event)) ≤ 1 := by
    obtain ⟨m, hm⟩ := programEvents_prefix run (Delivered.owner q)
    rw [hm, plan_owner]
    refine Nat.le_trans (countP_take_le _ m _) ?_
    unfold ctaCode Params.ctaCode
    cases hc : p.combine <;> cases hqw : p.withQuiet <;>
      simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
        Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release, GridSignals.word, joinWord]
  rw [countP_programEvents_eq] at hle
  have hge : 2 ≤ f.history.countP (fun o => match o with | .issued b x => decide (b = Delivered.owner q) && decide (x.event = (p.notify q).event) | _ => Bool.false) := by
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · exact countP_ge_two_of_indices hlt hi hj (by simp) (by simp)
    · exact countP_ge_two_of_indices hgt hj hi (by simp) (by simp)
  omega

/-- Signed M6 `QuietCompletionEdge` + B3(b) `CurrentStreamOrder.sourceCompletion` + PO: with
`withQuiet = true`, `FreshSignals`, `InitializedJoinWords`, and the registered B3(b) premise
`same_rank_current_stream_order`, every NBI data or header delivery `(s, d)` happens-before
rank `d`'s host-return read segment on every destination cell `addr ∈ t.dst`, under both
`.ownRank` and `.global` reach (no direct `CountingEdge` HB step in this file). -/
theorem delivery_hb_host_read (p : Params) (hqw : p.withQuiet = Bool.true)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hfresh : FreshSignals p init) (hjoin0 : InitializedJoinWords p.W init)
    {d : Fin p.W}
    (stream : CurrentStreamOrder.StreamId) (launchAt readAt : Nat)
    (order : Assumption.same_rank_current_stream_order (joinUse p.combine d stream launchAt readAt))
    {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    {s : Fin p.W} {t : Transfer} {st dIdx rdIdx : Nat} {addr : Addr}
    (htx : t = p.dataTx (s, d) ∨ (p.combine = Bool.false ∧ t = p.headerTx (s, d)))
    (haddr : addr ∈ t.dst)
    (hdel : f.history[dIdx]? = some (.delivered (Delivered.owner (s, d)) t st))
    (hread : f.history[rdIdx]? = some (.segment (hostActor d) (hostReadSet p d) ∅)) :
    dIdx < rdIdx ∧ HB (launch p reach w) f.history addr dIdx rdIdx := by
  have hord := runCausalOrd cap width hfresh hjoin0 run
  have hseg := (segment_classified run).2.2
  have hne : hostReadSet p d ≠ ∅ := by
    intro hempty
    have hmem : addr ∈ hostReadSet p d := by
      rcases htx with rfl | ⟨hc, rfl⟩
      · exact Or.inl ⟨s, haddr⟩
      · exact Or.inr ⟨hc, s, haddr⟩
    rw [hempty] at hmem; exact hmem
  obtain ⟨_, _, jIdx, hjlt, hjget⟩ := hseg rdIdx d (hostReadSet p d) ∅ hread hne
  have hexits := hord.exitBeforeJoin jIdx d hjget
  -- For every CTA `(d, s')` on rank `d`, pick its `ctaExit` index `< jIdx` and preceding `waitFor` index.
  let eIdxOf : Fin p.W → Nat := fun s' => Classical.choose (hexits s')
  have heIdxSpec : ∀ s' : Fin p.W, eIdxOf s' < jIdx ∧
      f.history[eIdxOf s']? = some (.issued (Delivered.owner (d, s')) (ctaExit (d, s'))) :=
    fun s' => Classical.choose_spec (hexits s')
  let wIdxOf : Fin p.W → Nat := fun s' =>
    Classical.choose (hord.waitForBeforeExit (eIdxOf s') (d, s') (heIdxSpec s').2)
  have hwIdxSpec : ∀ s' : Fin p.W, wIdxOf s' < eIdxOf s' ∧
      f.history[wIdxOf s']? = some (.issued (Delivered.owner (d, s')) (p.waitFor (d, s'))) :=
    fun s' => Classical.choose_spec (hord.waitForBeforeExit (eIdxOf s') (d, s') (heIdxSpec s').2)
  let eIdx := eIdxOf s
  have helt : eIdx < jIdx := (heIdxSpec s).1
  let wIdx := wIdxOf s
  have hwlt : wIdx < eIdx := (hwIdxSpec s).1
  have hwget : f.history[wIdx]? = some (.issued (Delivered.owner (d, s)) (p.waitFor (d, s))) := (hwIdxSpec s).2
  obtain ⟨rIdx, hrlt, hrget⟩ := hord.notifyBeforeWaitFor wIdx (d, s) hwget
  obtain ⟨qIdx, hqlt, hqget⟩ := hord.quietBeforeNotify hqw rIdx (s, d) hrget
  obtain ⟨⟨d0, hd0lt, st0, hd0get⟩, hhd0⟩ := hord.deliveryBeforeQuiet hqw qIdx (s, d) hqget
  -- Match `dIdx` with the unique delivery index before `qIdx`!
  have hd_lt_q : dIdx < qIdx := by
    rcases htx with rfl | ⟨hc, rfl⟩
    · have heq := delivery_unique_index run hdel hd0get; subst heq; exact hd0lt
    · obtain ⟨d1, hd1lt, st1, hd1get⟩ := hhd0 hc
      have heq := delivery_unique_index run hdel hd1get; subst heq; exact hd1lt
  have hlt_all : dIdx < rdIdx := by omega
  refine ⟨hlt_all, ?_⟩
  -- Check `addr.space = .global d.val` (so `Mode.Pairs` holds for BOTH `.ownRank` and `.global`!).
  have haddr_space : addr.space = .global d.val := by
    rcases htx with rfl | ⟨_, rfl⟩
    · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr
      obtain ⟨_, _, rfl⟩ := haddr; rfl
    · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr
      obtain ⟨_, _, rfl⟩ := haddr; rfl
  -- Hop 1: `dIdx → wIdx` via signed M6 `QuietCompletionEdge` (7th disjunct of `DirectHB`, no direct `CountingEdge` HB step).
  have hcomp_bump : t.completion = some ⟨.delivered (Delivered.owner (s, d)), .add, 1, .shmem .release⟩ := by
    rcases htx with rfl | ⟨_, rfl⟩ <;> rfl
  have hreadsFrom : ReadsFrom f.history rIdx wIdx (.word (GridSignals.word p.bank s d)) := by
    refine ⟨hrlt, ?_, by simp [Counter.IsBarrier]⟩
    intro k u hrk hkw hku kind mode hacc hwr
    -- Show NO occurrence at index `k > rIdx` writes `GridSignals.word p.bank s d`!
    exfalso
    have huMem := List.mem_of_getElem? hku
    cases u with
    | segment a_ rs_ ws_ =>
      rcases (segment_classified run).1 a_ rs_ ws_ huMem with ⟨_, rfl⟩ | ⟨_, _, _, rfl⟩
      all_goals cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
      all_goals cases hwr
    | delivered a_ t_ st_ =>
      obtain ⟨q_, _, htx_⟩ := (runTicketsAndDelivered run).2 a_ t_ st_ huMem
      simp only [Occurrence.access] at hacc
      rcases htx_ with rfl | ⟨_, rfl⟩
      · simp [Params.dataTx, Delivered.transfer, Event.accesses, Bump.accesses,
          Delivered.source, Delivered.dest, payload, List.mem_map] at hacc
        rcases hacc with ⟨_, _, _, heq, _⟩ | ⟨_, _, _, heq, _⟩
        all_goals (have := congrArg Addr.region heq; simp [GridSignals.word] at this)
      · simp [Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses,
          Delivered.source, Delivered.dest, headers, List.mem_map] at hacc
        rcases hacc with ⟨_, _, _, heq, _⟩ | ⟨_, _, _, heq, _⟩
        all_goals (have := congrArg Addr.region heq; simp [GridSignals.word] at this)
    | issued prog e =>
      have hin := issued_mem_plan run huMem
      simp only [Occurrence.access] at hacc
      unfold plan at hin
      cases hq' : Params.agentRoute p.W prog with
      | none =>
        rw [hq'] at hin
        cases hr' : hostRank p.W prog with
        | none => simp [hr'] at hin
        | some d' =>
          rw [hr'] at hin
          cases hostEmit_cases hin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, _, _⟩ := hacc; cases hwr
      | some q' =>
        rw [hq'] at hin
        have hp' := Params.owner_of_agentRoute hq'; subst hp'
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals try simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
          Params.quietWait, Params.dataTx, Params.headerTx, Delivered.transfer,
          Event.accesses, Bump.accesses] at hacc
        · simp [Params.notify, GridSignals.notify] at hacc
          obtain ⟨_, hword, _⟩ := hacc
          have hqEq := (GridSignals.word_eq (W := p.W)).mp hword
          have hpair : q' = (s, d) := Prod.ext hqEq.2.1.symm hqEq.2.2.symm
          subst hpair
          have hkEq := notify_unique_index run hrget hku
          omega
        · simp [Params.waitFor, GridSignals.waitFor] at hacc
          obtain ⟨rfl, _, _⟩ := hacc; cases hwr
        · simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
            Event.accesses, Bump.accesses] at hacc
          obtain ⟨_, hword, _⟩ := hacc
          have hreg := congrArg Addr.region hword
          simp [joinWord, GridSignals.word] at hreg
  have hop1 : HB (launch p reach w) f.history addr dIdx wIdx := by
    apply Relation.TransGen.single
    refine ⟨_, _, hdel, hwget, by omega, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩
    refine ⟨Delivered.owner (s, d), t, st, qIdx, rIdx, Delivered.owner (s, d),
      GridSignals.elected d s, (p.waitFor (d, s)).event,
      hdel, haddr, ⟨_, hcomp_bump, rfl⟩,
      ⟨Delivered.owner (s, d), Event.complete t, GridSignals.elected s d,
        .delivered (Delivered.owner (s, d)), 1, .shmem .release, .ge, p.putsThreshold, .shmem .acquire,
        hd_lt_q, by simp [hdel, Occurrence.event?], by simp [Event.bump?, hcomp_bump],
        by simp [hqget, Occurrence.event?, Params.quietWait],
        Or.inl rfl, by simp [Counter.IsBarrier],
        fun k u _ _ hku => onlyAddsTo_delivered_all run _ (List.mem_of_getElem? hku),
        ⟨rfl, rfl, Or.inl rfl⟩⟩,
      hqlt, by simp [hqget, Occurrence.program?], by simp [hrget, Occurrence.program?], rfl,
      by simp [hwget, Occurrence.event?, Params.waitFor, GridSignals.waitFor],
      Or.inr (by simpa [GridSignals.elected, Agent.rankOf] using haddr_space),
      Or.inr ⟨(GridSignals.elected s d, (p.notify (s, d)).event),
        .word (GridSignals.word p.bank s d), .shmem .release,
        by simp [hrget, Occurrence.event?, Params.notify, GridSignals.notify],
        rfl,
        hreadsFrom,
        ⟨.word (GridSignals.word p.bank s d), .shmem .release, .shmem .acquire,
          rfl, rfl,
          ⟨rfl, rfl, Or.inr (by simpa [GridSignals.elected, Agent.rankOf] using haddr_space)⟩⟩⟩⟩
  -- Hop 2+3: `wIdx → jIdx` via B3(b) `CurrentStreamOrder.sourceCompletion` on `joinBookkeeping p.W d`!
  let u := joinUse p.combine d stream launchAt readAt
  let b := joinBookkeeping p.W d
  have hbValid : b.Valid u := joinBookkeeping_valid p.combine d stream launchAt readAt order.1.1.symm
  let g : CurrentStreamOrder.GuardedHistory (launch p reach w) u b (b.plan u) f jIdx := {
    source := .pinned order hbValid
    initial := init
    schedule := cs
    run := run
    initialZero := hjoin0 d
    completionAt := fun a =>
      match Params.agentRoute p.W a with
      | some (_, s') => wIdxOf s'
      | none => 0
    releaseAt := fun a =>
      match Params.agentRoute p.W a with
      | some (_, s') => eIdxOf s'
      | none => 0
    beforeRelease := by
      intro entry hentry
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hentry
      obtain ⟨s', _, rfl⟩ := List.mem_map.mp ha
      simp only [Params.agentRoute_owner]
      exact (hwIdxSpec s').1
    atCompletion := by
      intro entry hentry
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hentry
      obtain ⟨s', _, rfl⟩ := List.mem_map.mp ha
      simp only [Params.agentRoute_owner]
      exact ⟨_, (hwIdxSpec s').2, rfl⟩
    beforeWait := by
      intro entry hentry
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hentry
      obtain ⟨s', _, rfl⟩ := List.mem_map.mp ha
      simp only [Params.agentRoute_owner]
      exact (heIdxSpec s').1
    atRelease := by
      intro entry hentry
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hentry
      obtain ⟨s', _, rfl⟩ := List.mem_map.mp ha
      simp only [Params.agentRoute_owner]
      exact (heIdxSpec s').2
    atWait := hjget
  }
  have hop23 : HB (launch p reach w) f.history addr wIdx jIdx := by
    have hsc := CurrentStreamOrder.sourceCompletion u b (b.plan u) g
      (fun x hx => onlyAddsTo_joinWord_all run d (List.mem_of_mem_take hx))
      addr (Delivered.owner (d, s)) (owner_mem_joinParticipants p.W d s)
    simpa [g, Params.agentRoute_owner, wIdx] using hsc
  -- Hop 4: `jIdx → rdIdx` via program order of `hostActor d`.
  have hop4 : HB (launch p reach w) f.history addr jIdx rdIdx :=
    .single ⟨_, _, hjget, hread, hjlt, Or.inl ⟨hostActor d, rfl, rfl⟩⟩
  exact (hop1.trans hop23).trans hop4

/-! ### Full-grid `DRF`, `no_fault`, and `Safe` (with `withQuiet = true`, `FreshSignals`, `InitializedJoinWords`, and B3(b) `same_rank_current_stream_order`) -/

private inductive AccessClass (p : Params) (addr : Addr) (ka : AccessKind) (ma : Mode) (u : Occurrence) : Prop
  | flagAtomic (hreg : addr.region = "flag") (hm : ∃ o, ma = .shmem o)
  | joinAtomic (d : Fin p.W) (haddr : addr = joinWord d) (hrank : u.owner.rankOf = d.val)
      (hm : ∃ o, ma = .atomic .gpu o)
  | srcLoad (hreg : addr.region = "src") (hk : ka = .load)
  | splitSrcLoad (hreg : addr.region = "splits_src") (hk : ka = .load)
  | dataDest (q : Route p.W) (idx st : Nat)
      (hidx : idx < p.layout.count q.1 q.2 * p.H)
      (haddr : addr = Delivered.dest payload p.layout p.H p.dstBase q idx)
      (hu : u = .delivered (Delivered.owner q) (p.dataTx q) st)
  | headerDest (q : Route p.W) (idx st : Nat)
      (hidx : idx < (headerLayout p.W p.e).count q.1 q.2 * 1)
      (haddr : addr = Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx)
      (hu : u = .delivered (Delivered.owner q) (p.headerTx q) st)
  | hostDataRead (d s : Fin p.W) (idx : Nat)
      (hidx : idx < p.layout.count s d * p.H)
      (haddr : addr = Delivered.dest payload p.layout p.H p.dstBase (s, d) idx)
      (hk : ka = .load)
      (hu : u = .segment (hostActor d) (hostReadSet p d) ∅)
  | hostHeaderRead (d s : Fin p.W) (idx : Nat)
      (hc : p.combine = Bool.false)
      (hidx : idx < (headerLayout p.W p.e).count s d * 1)
      (haddr : addr = Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) (s, d) idx)
      (hk : ka = .load)
      (hu : u = .segment (hostActor d) (hostReadSet p d) ∅)

/-- Full-grid data-race freedom (`DRF`) including ALL `W` host-return reader actors observing ALL
delivered payload and header cells across ALL `W × W` routes, under BOTH `.ownRank` and `.global`
reach, when `withQuiet = true`, `FreshSignals`, `InitializedJoinWords`, and B3(b)
`same_rank_current_stream_order` hold. -/
theorem drf (p : Params) (hqw : p.withQuiet = Bool.true) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hfresh : FreshSignals p init) (hjoin0 : InitializedJoinWords p.W init)
    (stream : Fin p.W → CurrentStreamOrder.StreamId) (launchAt readAt : Fin p.W → Nat)
    (orders : ∀ d : Fin p.W,
      Assumption.same_rank_current_stream_order (joinUse p.combine d (stream d) (launchAt d) (readAt d))) :
    DRF (launch p reach w) init := by
  intro sched f run hrace
  obtain ⟨i, j, x, y, addr, k, k', m, m', hij, hxi, hyj, haccX, haccY, hwr, hnotAt, hnoHB⟩ := hrace
  have hwell := p.layout_wellFormed cap
  have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
  have ⟨_, hdelOk⟩ := runTicketsAndDelivered run
  have classify {u : Occurrence} {ka : AccessKind} {ma : Mode}
      (hu : u ∈ f.history) (hacc : u.access addr ka ma) :
      AccessClass p addr ka ma u := by
    cases u with
    | segment a rs ws =>
      rcases (segment_classified run).1 a rs ws hu with ⟨rfl, rfl⟩ | ⟨d, rfl, rfl, rfl⟩
      · cases ka <;> cases ma <;> simp [Occurrence.access] at hacc
      · cases ka <;> cases ma <;> simp [Occurrence.access] at hacc
        rcases hacc with ⟨s, hs⟩ | ⟨hc, s, hs⟩
        · simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range] at hs
          obtain ⟨idx, hidx, haddr⟩ := hs
          exact .hostDataRead d s idx hidx haddr.symm rfl rfl
        · simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range] at hs
          obtain ⟨idx, hidx, haddr⟩ := hs
          exact .hostHeaderRead d s idx hc (by simpa using hidx) haddr.symm rfl rfl
    | issued a e =>
      have hin := issued_mem_plan run hu
      simp only [Occurrence.access] at hacc
      unfold plan at hin
      cases hq : Params.agentRoute p.W a with
      | none =>
        rw [hq] at hin
        cases hr : hostRank p.W a with
        | none => simp [hr] at hin
        | some d =>
          rw [hr] at hin
          cases hostEmit_cases hin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨_, rfl, rfl⟩ := hacc
          exact .joinAtomic d rfl (by simp [Occurrence.owner, hostJoin, hostActor, Agent.rankOf]) ⟨.acquire, rfl⟩
      | some q =>
        rw [hq] at hin
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals try (simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
          Params.quietWait, Params.dataTx, Params.headerTx, Delivered.transfer,
          Event.accesses, Bump.accesses] at hacc)
        · simp [Params.notify, GridSignals.notify, GridSignals.word] at hacc
          obtain ⟨_, rfl, rfl⟩ := hacc
          exact .flagAtomic rfl ⟨.release, rfl⟩
        · simp [Params.waitFor, GridSignals.waitFor, GridSignals.word] at hacc
          obtain ⟨_, rfl, rfl⟩ := hacc
          exact .flagAtomic rfl ⟨.acquire, rfl⟩
        · simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
            Event.accesses, Bump.accesses] at hacc
          obtain ⟨_, rfl, rfl⟩ := hacc
          exact .joinAtomic q.1 rfl (by simp [Occurrence.owner, ctaExit, Delivered.owner, Agent.rankOf]) ⟨.release, rfl⟩
    | delivered a t st =>
      obtain ⟨q, rfl, htx⟩ := hdelOk a t st hu
      simp only [Occurrence.access] at hacc
      rcases htx with rfl | ⟨_, rfl⟩
      · simp [Params.dataTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨idx, hidx, hka, haddr, _⟩ | ⟨idx, hidx, hka, haddr, _⟩
        · exact .dataDest q idx st hidx haddr.symm rfl
        · exact .srcLoad (by rw [← haddr]; rfl) hka.symm
      · simp [Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨idx, hidx, hka, haddr, _⟩ | ⟨idx, hidx, hka, haddr, _⟩
        · exact .headerDest q idx st (by simpa using hidx) haddr.symm rfl
        · exact .splitSrcLoad (by rw [← haddr]; rfl) hka.symm
  have hcx := classify (List.mem_of_getElem? hxi) haccX
  have hcy := classify (List.mem_of_getElem? hyj) haccY
  have hno_dup (t : Transfer) (a1 a2 : Agent) (s1 s2 : Nat)
      (hx : x = .delivered a1 t s1) (hy : y = .delivered a2 t s2) : False := by
    subst hx; subst hy
    have := delivery_unique_index run hxi hyj
    omega
  rcases hcx with ⟨hrx, ox, rfl⟩ | ⟨dx, hax, hrx, ox, rfl⟩ | ⟨hrx, rfl⟩ | ⟨hrx, rfl⟩ |
      ⟨qx, ix, sx, hix, hax, rfl⟩ | ⟨qx, ix, sx, hix, hax, rfl⟩ |
      ⟨dx, sx, ix, hix, hax, rfl, rfl⟩ | ⟨dx, sx, ix, hcx_, hix, hax, rfl, rfl⟩ <;>
    rcases hcy with ⟨hry, oy, rfl⟩ | ⟨dy, hay, hry, oy, rfl⟩ | ⟨hry, rfl⟩ | ⟨hry, rfl⟩ |
      ⟨qy, iy, sy, hiy, hay, rfl⟩ | ⟨qy, iy, sy, hiy, hay, rfl⟩ |
      ⟨dy, sy, iy, hiy, hay, rfl, rfl⟩ | ⟨dy, sy, iy, hcy_, hiy, hay, rfl, rfl⟩
  all_goals try exact hnotAt trivial
  all_goals try (simp [AccessKind.writes] at hwr)
  all_goals try (rw [hax] at hry; simp [Delivered.dest, payload, headers, joinWord] at hry)
  all_goals try (rw [hay] at hrx; simp [Delivered.dest, payload, headers, joinWord] at hrx)
  all_goals try (have := hrx.symm.trans hry; contradiction)
  all_goals try (have hreg := congrArg Addr.region (hax.symm.trans hay); simp [Delivered.dest, payload, headers, joinWord] at hreg)
  · -- joinAtomic vs joinAtomic: both `.atomic .gpu _` on the SAME rank `dx = dy`!
    have hd : dx = dy := joinWord_inj (hax.symm.trans hay)
    subst hd
    exact hnotAt ⟨by simp [Scope.covers, hrx, hry], by simp [Scope.covers, hrx, hry]⟩
  · -- dataDest vs dataDest
    have hq := (unique_dest payload hwell width hix hiy (hax.symm.trans hay)).1
    subst hq; exact hno_dup (p.dataTx qx) _ _ sx sy rfl rfl
  · -- dataDest (at `i`) vs hostDataRead (at `j`) -> ordered by `delivery_hb_host_read`!
    have hq := (unique_dest payload hwell width hix hiy (hax.symm.trans hay)).1
    rw [hq] at hxi hix hax
    have hmemDst : addr ∈ (p.dataTx (sy, dy)).dst := by
      rw [hay]; simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨iy, hiy, rfl⟩
    exact hnoHB (delivery_hb_host_read p hqw cap width reach w init hfresh hjoin0
      (stream dy) (launchAt dy) (readAt dy) (orders dy) run (Or.inl rfl) hmemDst hxi hyj).2
  · -- headerDest vs headerDest
    have hq := (unique_dest headers hwellH (by decide) hix hiy (hax.symm.trans hay)).1
    subst hq; exact hno_dup (p.headerTx qx) _ _ sx sy rfl rfl
  · -- headerDest (at `i`) vs hostHeaderRead (at `j`) -> ordered by `delivery_hb_host_read`!
    have hq := (unique_dest headers hwellH (by decide) hix hiy (hax.symm.trans hay)).1
    rw [hq] at hxi hix hax
    have hmemDst : addr ∈ (p.headerTx (sy, dy)).dst := by
      rw [hay]; simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨iy, by simpa using hiy, rfl⟩
    exact hnoHB (delivery_hb_host_read p hqw cap width reach w init hfresh hjoin0
      (stream dy) (launchAt dy) (readAt dy) (orders dy) run (Or.inr ⟨hcy_, rfl⟩) hmemDst hxi hyj).2
  · -- hostDataRead (at `i`) vs dataDest (at `j`) -> impossible since `delivery_hb_host_read` forces `j < i`!
    have hq := (unique_dest payload hwell width hix hiy (hax.symm.trans hay)).1
    rw [← hq] at hyj hiy hay
    have hmemDst : addr ∈ (p.dataTx (sx, dx)).dst := by
      rw [hax]; simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨ix, hix, rfl⟩
    have hlt := (delivery_hb_host_read p hqw cap width reach w init hfresh hjoin0
      (stream dx) (launchAt dx) (readAt dx) (orders dx) run (Or.inl rfl) hmemDst hyj hxi).1
    omega
  · -- hostHeaderRead (at `i`) vs headerDest (at `j`) -> impossible since `delivery_hb_host_read` forces `j < i`!
    have hq := (unique_dest headers hwellH (by decide) hix hiy (hax.symm.trans hay)).1
    rw [← hq] at hyj hiy hay
    have hmemDst : addr ∈ (p.headerTx (sx, dx)).dst := by
      rw [hax]; simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨ix, by simpa using hix, rfl⟩
    have hlt := (delivery_hb_host_read p hqw cap width reach w init hfresh hjoin0
      (stream dx) (launchAt dx) (readAt dx) (orders dx) run (Or.inr ⟨hcx_, rfl⟩) hmemDst hyj hxi).1
    omega

/-! ### Fault freedom (`no_fault`), `Safe`, and per-rank host-return point values -/

private theorem nonDest_not_inFlight {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) {addr : Addr}
    (hnd : addr.region ≠ "dst") (hnh : addr.region ≠ "splits_dst") : ¬ InFlight f.trace addr := by
  rintro ⟨t, hpos, hdst⟩
  have hmem : ∃ z ∈ f.trace, decide (z.2 = Event.initiate t) = Bool.true := by
    apply List.countP_pos_iff.mp
    unfold Transfer.pending at hpos; omega
  obtain ⟨⟨a, ev⟩, hm, hEq⟩ := hmem
  have hev : ev = Event.initiate t := of_decide_eq_true hEq; subst hev
  obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hm
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at hoe
  | delivered _ _ _ => simp [Occurrence.event?] at hoe
  | issued prog e =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe
    have he := congrArg Prod.snd hoe
    have hin := issued_mem_plan run ho
    unfold plan at hin
    cases hq : Params.agentRoute p.W prog with
    | none =>
      rw [hq] at hin
      cases hr : hostRank p.W prog with
      | none => simp [hr] at hin
      | some d =>
        rw [hr] at hin
        cases hostEmit_cases hin
        simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at he
    | some q =>
      rw [hq] at hin
      rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
      all_goals try (simp [Params.arrive, Params.atPhase, Params.fence, Params.quietWait,
        Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at he)
      · have ht := Event.initiate.inj he; subst ht
        simp [Params.dataTx, Delivered.transfer, Delivered.dest, payload, List.mem_map] at hdst
        obtain ⟨_, _, rfl⟩ := hdst; exact hnd rfl
      · have ht := Event.initiate.inj he; subst ht
        simp [Params.headerTx, Delivered.transfer, Delivered.dest, headers, List.mem_map] at hdst
        obtain ⟨_, _, rfl⟩ := hdst; exact hnh rfl

private theorem flag_not_inFlight {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) {addr : Addr}
    (hreg : addr.region = "flag") : ¬ InFlight f.trace addr :=
  nonDest_not_inFlight run (by simp [hreg]) (by simp [hreg])

private theorem joinWord_not_inFlight {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) {addr : Addr}
    (hreg : addr.region = "t04_host_join") : ¬ InFlight f.trace addr :=
  nonDest_not_inFlight run (by simp [hreg]) (by simp [hreg])

private theorem not_pendingFence {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f} {a x}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (hx : x ∈ plan p a) :
    ¬ PendingFence f.toMachine x := by
  rintro (⟨o, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨_, _, hev⟩, _⟩)
  · rcases (runTicketsAndDelivered run).1 o ho with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
    all_goals rw [htr] at hnbi; simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hnbi
  · unfold plan at hx
    cases hq : Params.agentRoute p.W a with
    | none =>
      rw [hq] at hx
      cases hr : hostRank p.W a with
      | none => simp [hr] at hx
      | some d =>
        rw [hr] at hx
        cases hostEmit_cases hx
        simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at hev
    | some q =>
      rw [hq] at hx
      rcases ctaEmit_cases hx with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
      all_goals simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
        Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hev

/-- Once rank `d`'s `hostJoin` has fired (under `withQuiet = true`, `FreshSignals`, and
`InitializedJoinWords`), EVERY transfer targeting rank `d` has already completed, NO address in
`hostReadSet p d` is in flight, and EVERY delivered payload and (in dispatch) header cell on rank
`d` already equals its staged source cell in `f.mem` — even before other ranks finish! -/
theorem host_join_implies_delivered (p : Params) (hqw : p.withQuiet = Bool.true)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hfresh : FreshSignals p init) (hjoin0 : InitializedJoinWords p.W init) {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    {d : Fin p.W} (hjoined : Occurrence.issued (hostActor d) (hostJoin p.W d) ∈ f.history) :
    (∀ s : Fin p.W, (∃ a, (a, Event.complete (p.dataTx (s, d))) ∈ f.trace) ∧
      (p.combine = Bool.false → ∃ a, (a, Event.complete (p.headerTx (s, d))) ∈ f.trace)) ∧
    (∀ addr ∈ hostReadSet p d, ¬ InFlight f.trace addr) ∧
    (∀ (s : Fin p.W) (idx : Nat), idx < p.layout.count s d * p.H →
      f.mem.cell (Delivered.dest payload p.layout p.H p.dstBase (s, d) idx) =
        init.cell (Delivered.source payload p.layout p.H p.srcBase (s, d) idx)) ∧
    (p.combine = Bool.false → ∀ (s : Fin p.W) (idx : Nat), idx < (headerLayout p.W p.e).count s d * 1 →
      f.mem.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) (s, d) idx) =
        init.cell (Delivered.source headers (headerLayout p.W p.e) 1 0 (s, d) idx)) := by
  have hord := runCausalOrd cap width hfresh hjoin0 run
  have hval := runValues cap width run
  obtain ⟨jIdx, hjget⟩ := List.mem_iff_getElem?.mp hjoined
  have hexits := hord.exitBeforeJoin jIdx d hjget
  have hcomp : ∀ s : Fin p.W, (∃ a, (a, Event.complete (p.dataTx (s, d))) ∈ f.trace) ∧
      (p.combine = Bool.false → ∃ a, (a, Event.complete (p.headerTx (s, d))) ∈ f.trace) := by
    intro s
    obtain ⟨eIdx, _, heget⟩ := hexits s
    obtain ⟨wIdx, _, hwget⟩ := hord.waitForBeforeExit eIdx (d, s) heget
    obtain ⟨rIdx, _, hrget⟩ := hord.notifyBeforeWaitFor wIdx (d, s) hwget
    obtain ⟨qIdx, _, hqget⟩ := hord.quietBeforeNotify hqw rIdx (s, d) hrget
    obtain ⟨⟨d0, _, st0, hd0get⟩, hhd0⟩ := hord.deliveryBeforeQuiet hqw qIdx (s, d) hqget
    constructor
    · exact ⟨Delivered.owner (s, d), List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hd0get, rfl⟩⟩
    · intro hc
      obtain ⟨d1, _, st1, hd1get⟩ := hhd0 hc
      exact ⟨Delivered.owner (s, d), List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hd1get, rfl⟩⟩
  have hnoInF : ∀ addr ∈ hostReadSet p d, ¬ InFlight f.trace addr := by
    intro addr hmem ⟨t, hpos, hdst⟩
    -- Identify `t` as an initiated transfer of the launch.
    have hinit_mem : ∃ z ∈ f.trace, decide (z.2 = Event.initiate t) = Bool.true := by
      apply List.countP_pos_iff.mp; unfold Transfer.pending at hpos; omega
    obtain ⟨⟨_, ev⟩, hm, hEq⟩ := hinit_mem
    have hev : ev = Event.initiate t := of_decide_eq_true hEq; subst hev
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hm
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoe
    | delivered _ _ _ => simp [Occurrence.event?] at hoe
    | issued prog e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe
      have he := congrArg Prod.snd hoe
      have hin := issued_mem_plan run ho
      unfold plan at hin
      cases hq' : Params.agentRoute p.W prog with
      | none =>
        rw [hq'] at hin
        cases hr' : hostRank p.W prog with
        | none => simp [hr'] at hin
        | some d' =>
          rw [hr'] at hin
          cases hostEmit_cases hin
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at he
      | some q' =>
        rw [hq'] at hin
        have hwell := p.layout_wellFormed cap
        have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨hc', rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals try (simp [Params.arrive, Params.atPhase, Params.fence, Params.quietWait,
          Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
          ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at he)
        · have ht := Event.initiate.inj he; subst ht
          simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range] at hdst
          obtain ⟨i1, hi1, haddr1⟩ := hdst
          rcases hmem with ⟨s, hs⟩ | ⟨_, s, hs⟩
          · simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range] at hs
            obtain ⟨i2, hi2, haddr2⟩ := hs
            have hqEq := (unique_dest payload hwell width hi1 hi2 (haddr1.trans haddr2.symm)).1
            subst hqEq
            obtain ⟨a, ha⟩ := (hcomp s).1
            have hcompPos : 0 < f.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx (s, d)))) :=
              List.countP_pos_iff.mpr ⟨(a, Event.complete (p.dataTx (s, d))), ha, by simp⟩
            have hinitLe := countP_initiate_le_one run (p.dataTx (s, d))
            unfold Transfer.pending at hpos; omega
          · simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range] at hs
            obtain ⟨_, _, haddr2⟩ := hs
            have hreg := congrArg Addr.region (haddr1.trans haddr2.symm)
            simp [Delivered.dest, payload, headers] at hreg
        · have ht := Event.initiate.inj he; subst ht
          simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range] at hdst
          obtain ⟨i1, hi1, haddr1⟩ := hdst
          rcases hmem with ⟨s, hs⟩ | ⟨_, s, hs⟩
          · simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range] at hs
            obtain ⟨_, _, haddr2⟩ := hs
            have hreg := congrArg Addr.region (haddr1.trans haddr2.symm)
            simp [Delivered.dest, payload, headers] at hreg
          · simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range] at hs
            obtain ⟨i2, hi2, haddr2⟩ := hs
            have hqEq := (unique_dest headers hwellH (by decide) (by simpa using hi1) (by simpa using hi2)
              (haddr1.trans haddr2.symm)).1
            subst hqEq
            obtain ⟨a, ha⟩ := (hcomp s).2 hc'
            have hcompPos : 0 < f.trace.countP (fun z => decide (z.2 = Event.complete (p.headerTx (s, d)))) :=
              List.countP_pos_iff.mpr ⟨(a, Event.complete (p.headerTx (s, d))), ha, by simp⟩
            have hinitLe := countP_initiate_le_one run (p.headerTx (s, d))
            unfold Transfer.pending at hpos; omega
  exact ⟨hcomp, hnoInF,
    fun s idx hidx => hval.dstCopied (s, d) idx hidx (hcomp s).1,
    fun hc s idx hidx => hval.headerCopied hc (s, d) idx hidx ((hcomp s).2 hc)⟩

/-- Full-grid fault freedom (`no_fault`) when `withQuiet = true`, `InitializedSignals`,
`FreshSignals`, and `InitializedJoinWords`: EVERY ready segment (including rank `d`'s non-empty
`hostReadSegment` at `pc = 1`!) can step without hitting an in-flight address, every waiting group
is either enabled or a valid `BlockedGroup`, and no pending transfer is a `PendingFault`. -/
theorem no_fault (p : Params) (hqw : p.withQuiet = Bool.true) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hinit : p.InitializedSignals init) (hfresh : FreshSignals p init)
    (hjoin0 : InitializedJoinWords p.W init) :
    ∀ cs f, Run (launch p reach w) ((launch p reach w).initial init) cs f → ¬ Fault (launch p reach w) f := by
  intro cs f run hfault
  have v := runValues cap width run
  rcases hfault with ⟨a, cur, hpc, hnoStep, hbad⟩ | ⟨o, ho, hpf⟩
  · cases cur with
    | ready pc =>
      have haccSeg : ∀ addr, addr ∈ (((launch p reach w).program a).segment pc).reads f.mem ∪
          (((launch p reach w).program a).segment pc).writes f.mem →
          AccessibleAt (launch p reach w).symm a addr ∧ ¬ InFlight f.trace addr := by
        intro addr hmem
        dsimp only [launch] at hmem
        cases hr : hostRank p.W a with
        | none => simp [hr] at hmem
        | some d =>
          have ha := hostActor_of_hostRank hr; subst ha
          rw [hr] at hmem
          by_cases hpc1 : pc = 1
          · subst hpc1
            simp only [↓reduceIte, hostReadSegment, Set.union_empty] at hmem
            have hpos := runPosition run (hostActor d)
            rw [hpc, plan_host] at hpos
            have hjoinMem : hostJoin p.W d ∈ programEvents f.history (hostActor d) := by
              rw [hpos.2]; simp [hostCode]
            obtain ⟨jIdx, _, hjget⟩ := mem_history_of_mem_programEvents hjoinMem
            have hnoInF := (host_join_implies_delivered p hqw cap width reach w init hfresh hjoin0 run
              (List.mem_of_getElem? hjget)).2.1 addr hmem
            have haccAddr : AccessibleAt Params.symmRegion (hostActor d) addr := by
              rcases hmem with ⟨s, hs⟩ | ⟨_, s, hs⟩
              · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs
                obtain ⟨_, _, rfl⟩ := hs; exact ⟨trivial, Or.inl rfl⟩
              · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs
                obtain ⟨_, _, rfl⟩ := hs; exact ⟨trivial, Or.inl rfl⟩
            exact ⟨haccAddr, hnoInF⟩
          · simp [hpc1] at hmem
      have hsegOwner : (((launch p reach w).program a).segment pc).agent = a := by
        dsimp only [launch]
        cases hr : hostRank p.W a with
        | none => rfl
        | some d =>
          by_cases hpc1 : pc = 1
          · simp only [hpc1, ↓reduceIte, hostReadSegment]; exact (hostActor_of_hostRank hr).symm
          · simp [hpc1]
      have hsegRun : (((launch p reach w).program a).segment pc).run f.mem = some f.mem := by
        dsimp only [launch]
        cases hostRank p.W a with
        | none => rfl
        | some d => by_cases hpc1 : pc = 1 <;> simp [hpc1, hostReadSegment]
      have hst : step (launch p reach w) f (.agent a)
          { f with
            history := f.history ++ [.segment a
              ((((launch p reach w).program a).segment pc).reads f.mem)
              ((((launch p reach w).program a).segment pc).writes f.mem)]
            pc := Function.update f.pc a (((launch p reach w).program a).next pc f.mem).cursor } :=
        step.segment hpc rfl hsegOwner haccSeg hsegRun
      exact hnoStep ⟨_, hst⟩
    | waiting x xs k =>
      have pos := runPosition run a
      rw [hpc] at pos
      obtain ⟨n, e, hget, rfl, rfl, rfl, _⟩ := pos
      have hin := List.mem_of_getElem? hget
      have hwithin := owner_within_of_plan hin
      have hacc := accessible_of_plan hin
      have hnoInFlight : ∀ k' addr m', (k', addr, m') ∈ x.event.accesses → ¬ InFlight f.trace addr := by
        intro k' addr m' hmem
        unfold plan at hin
        cases hq : Params.agentRoute p.W a with
        | none =>
          rw [hq] at hin
          cases hr : hostRank p.W a with
          | none => simp [hr] at hin
          | some d =>
            rw [hr] at hin
            cases hostEmit_cases hin
            simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire,
              Event.accesses] at hmem
            obtain ⟨_, rfl, _⟩ := hmem
            exact joinWord_not_inFlight run rfl
        | some q =>
          rw [hq] at hin
          rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
          · simp [Params.arrive, Params.phaseOf, Event.accesses, Bump.accesses] at hmem
          · simp [Params.atPhase, Params.phaseOf, Event.accesses] at hmem
          · simp [Params.issue, Params.dataTx, Delivered.transfer, Event.accesses] at hmem
          · simp [Params.issue, Params.headerTx, Delivered.transfer, Event.accesses] at hmem
          · simp [Params.fence, Event.accesses] at hmem
          · simp [Params.quietWait, Event.accesses] at hmem
          · simp [Params.atPhase, Params.phaseOf, Event.accesses] at hmem
          · simp [Params.notify, GridSignals.notify, Event.accesses, Bump.accesses] at hmem
            rcases hmem with ⟨_, rfl, _⟩; exact flag_not_inFlight run rfl
          · simp [Params.waitFor, GridSignals.waitFor, Event.accesses] at hmem
            rcases hmem with ⟨_, rfl, _⟩; exact flag_not_inFlight run rfl
          · simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
              Event.accesses, Bump.accesses] at hmem
            rcases hmem with ⟨_, rfl, _⟩; exact joinWord_not_inFlight run rfl
      have hnoFence := not_pendingFence run hin
      have canFire {mem' pend' ret} (hf : Fire (launch p reach w) f.toMachine x mem' pend' ret) : False := by
        have grp : FireGroup (launch p reach w) a f.toMachine [x]
            ⟨mem', f.history ++ [.issued a x], pend'⟩ [ret] :=
          .cons hacc hnoInFlight hnoFence hf (.nil _)
        exact hnoStep ⟨_, step.fire hpc (by simpa using hwithin) grp⟩
      have blocked {c cmp thresh mode actual} (hd : x.data = .noValue)
          (hev : x.event = .wait c cmp thresh mode)
          (hcnt : f.toMachine.count? (launch p reach w).initialCount c = some actual)
          (hnot : ¬ cmp.holds actual thresh) : False := by
        apply hbad
        refine ⟨by simpa using hwithin, [], x, [], f.toMachine, [], rfl, .nil _,
          hacc, hnoInFlight, Or.inr ⟨c, cmp, thresh, mode, actual, hd, hev, hcnt, hnot⟩⟩
      unfold plan at hin
      cases hq : Params.agentRoute p.W a with
      | none =>
        rw [hq] at hin
        cases hr : hostRank p.W a with
        | none => simp [hr] at hin
        | some d =>
          rw [hr] at hin
          cases hostEmit_cases hin
          have hread : f.toMachine.count? (launch p reach w).initialCount (.word (joinWord d)) =
              some (exitCount p f.history d) := v.joinWordVal hjoin0 d
          by_cases hge : (joinParticipants p.W d).length ≤ exitCount p f.history d
          · exact canFire (.wait _ _ _ _ _ _ hread hge)
          · exact blocked rfl rfl hread hge
      | some q =>
        rw [hq] at hin
        rcases ctaEmit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        · exact canFire (.bump _ _ _ (fun _ => rfl))
        · by_cases hge : 1 ≤ Counter.value (launch p reach w).initialCount f.trace (Params.phaseOf q)
          · exact canFire (.wait _ _ _ _ _ _ rfl hge)
          · exact blocked rfl rfl rfl hge
        · exact canFire (.initiate _ _ (by simp [Params.dataTx, Delivered.transfer]))
        · exact canFire (.initiate _ _ (by simp [Params.headerTx, Delivered.transfer]))
        · exact canFire (.fence _ _)
        · by_cases hge : p.putsThreshold ≤ Counter.value (launch p reach w).initialCount f.trace (.delivered (Delivered.owner q))
          · exact canFire (.wait _ _ _ _ _ _ rfl hge)
          · exact blocked rfl rfl rfl hge
        · by_cases hge : 2 ≤ Counter.value (launch p reach w).initialCount f.trace (Params.phaseOf q)
          · exact canFire (.wait _ _ _ _ _ _ rfl hge)
          · exact blocked rfl rfl rfl hge
        · exact canFire (.bump _ _ 0 (fun h => by cases h))
        · obtain ⟨actual, hread⟩ := v.flagsNat hinit (q.2, q.1)
          by_cases heq : actual = p.roundCount
          · exact canFire (.wait _ _ _ _ _ actual hread heq)
          · exact blocked rfl rfl hread heq
        · exact canFire (.bump _ _ (exitCount p f.history q.1) (fun _ => v.joinWordVal hjoin0 q.1))
  · have htick := (runTicketsAndDelivered run).1 o ho
    rcases hpf with hacc | ⟨k', addr, m', hmem, hdead⟩ | ⟨b, hb, hop, hnone⟩ | ⟨b, ptr, hb, hcnt, _⟩
    · exact hacc (transfer_accessible htick)
    · rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
      all_goals rw [htr] at hmem
      all_goals simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses,
        Delivered.source, Delivered.dest, payload, headers, List.mem_map] at hmem
      all_goals rcases hmem with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩
      all_goals exact hdead trivial
    · rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
      all_goals rw [htr] at hb; simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hb; subst hb
      all_goals simp [Machine.count?] at hnone
    · rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
      all_goals rw [htr] at hb; simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hb; subst hb
      all_goals cases hcnt

/-- Full signed `Safe` judgment for the single-scheduler full-grid host-return launch under ANY
`reach : ShmemReach` (`.ownRank` or `.global`). -/
theorem safe (p : Params) (hqw : p.withQuiet = Bool.true) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hinit : p.InitializedSignals init) (hfresh : FreshSignals p init)
    (hjoin0 : InitializedJoinWords p.W init)
    (stream : Fin p.W → CurrentStreamOrder.StreamId) (launchAt readAt : Fin p.W → Nat)
    (orders : ∀ d : Fin p.W,
      Assumption.same_rank_current_stream_order (joinUse p.combine d (stream d) (launchAt d) (readAt d))) :
    Safe (launch p reach w) init :=
  ⟨sound_launch p reach w, drf p hqw cap width reach w init hfresh hjoin0 stream launchAt readAt orders,
   no_fault p hqw cap width reach w init hinit hfresh hjoin0⟩

/-! ### Completed-schedule S7 `AllToAllV` and explicit host-return observation -/

private theorem complete_transfer {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    (done_ : Complete f) (q : Route p.W) (t : Transfer)
    (hissue : Params.issue q t ∈ ctaCode p q)
    (hbound : t.completion.isSome = Bool.true) :
    ∃ a, (a, Event.complete t) ∈ f.trace := by
  have hpos := runPosition run (Delivered.owner q)
  rw [done_.1 (Delivered.owner q), plan_owner] at hpos
  have hin : Params.issue q t ∈ programEvents f.history (Delivered.owner q) := hpos.symm ▸ hissue
  obtain ⟨_, _, hget⟩ := mem_history_of_mem_programEvents hin
  have htr : (Delivered.owner q, Event.initiate t) ∈ f.trace :=
    List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hget, rfl⟩
  have hinitPos : 0 < f.trace.countP (fun z => decide (z.2 = Event.initiate t)) :=
    List.countP_pos_iff.mpr ⟨_, htr, by simp⟩
  have hbal := runBalance run t (by simp [balanced, Launch.initial, Machine.trace])
  have hpend0 : f.pending.countP (fun o => decide (o.transfer = t)) = 0 := by
    refine List.countP_eq_zero.mpr fun o ho => ?_
    simp only [decide_eq_true_eq]
    intro heq
    have hnone := done_.2 o ho
    rw [heq] at hnone
    rw [hnone] at hbound; cases hbound
  unfold balanced at hbal
  have hcompPos : 0 < f.trace.countP (fun z => decide (z.2 = Event.complete t)) := by omega
  obtain ⟨⟨a, ev⟩, hm, heq⟩ := List.countP_pos_iff.mp hcompPos
  exact ⟨a, (of_decide_eq_true heq) ▸ hm⟩

private theorem word_bound {len i H : Nat} (row : i < len) (j : Fin H) : i * H + j.val < len * H := by
  have h1 : (i + 1) * H ≤ len * H := Nat.mul_le_mul_right H (Nat.succ_le_of_lt row)
  rw [Nat.succ_mul] at h1; omega

theorem completed_cells (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (done_ : Complete f) :
    (∀ d : Fin p.W, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
    (∀ (q : Route p.W) (idx : Nat), idx < p.layout.count q.1 q.2 * p.H →
      f.mem.cell (Delivered.dest payload p.layout p.H p.dstBase q idx) =
        init.cell (Delivered.source payload p.layout p.H p.srcBase q idx)) ∧
    (p.combine = Bool.false →
      ∀ (q : Route p.W) (idx : Nat), idx < (headerLayout p.W p.e).count q.1 q.2 * 1 →
        f.mem.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx) =
          init.cell (Delivered.source headers (headerLayout p.W p.e) 1 0 q idx)) := by
  have v := runValues cap width run
  refine ⟨fun d => (segment_classified run).2.1 d (done_.1 (hostActor d)), ?_, ?_⟩
  · intro q idx hidx
    apply v.dstCopied q idx hidx
    exact complete_transfer run done_ q (p.dataTx q)
      (by simp [ctaCode, Params.ctaCode]) (by simp [Params.dataTx, Delivered.transfer])
  · intro hc q idx hidx
    apply v.headerCopied hc q idx hidx
    exact complete_transfer run done_ q (p.headerTx q)
      (by simp [ctaCode, Params.ctaCode, hc]) (by simp [Params.headerTx, Delivered.transfer])

theorem completed_dispatch_s7 (p : Params) (hcomb : p.combine = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (staged : HeaderInput p.W p.e p.count init) {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) (done_ : Complete f) :
    (∀ d : Fin p.W, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
    AllToAllV (compact p.W p.e p.count)
      (Delivered.tensor (H := p.H) init "src")
      (hostPacked p.e p.M p.bank (headerRead f.mem) (Delivered.tensor f.mem "dst")) := by
  obtain ⟨hobs, hdata, hhead⟩ := completed_cells p cap width reach w init run done_
  have hread : ∀ q : Route p.W, Delivered.ReadPrefix p.e p.bank p.count (headerRead f.mem) q := by
    intro q peer _ j hj
    unfold headerRead
    have hcell := hhead hcomb (peer, q.2) j (by simp [headerLayout, AllToAllLayout.fixedSize]; omega)
    have hdest : Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) (peer, q.2) j =
        ⟨.global q.2.val, "splits_dst", HostLayout.headerWord p.W p.e p.bank peer.val j⟩ := by
      simp [Delivered.dest, headers, headerLayout, AllToAllLayout.fixedSize, HostLayout.headerWord]
    have hsrc : Delivered.source headers (headerLayout p.W p.e) 1 0 (peer, q.2) j =
        ⟨.global peer.val, "splits_src", q.2.val * (p.e + 1) + j⟩ := by
      simp [Delivered.source, headers, headerLayout, AllToAllLayout.fixedSize]
    rw [hdest, hsrc] at hcell
    rw [hcell, staged (peer, q.2) j hj]
    split <;> rfl
  refine ⟨hobs, ?_⟩
  intro s d i hi j
  change hostPacked p.e p.M p.bank (headerRead f.mem) (Delivered.tensor f.mem "dst") d
      (before (fun src => rows p.e p.count src d.val) s.val + i, j) =
    Delivered.tensor init "src" s (before (p.count s.val) (d.val * p.e) + i, j)
  rw [Delivered.packed_at p.count (headerRead f.mem) (s, d) (hread (s, d)) i hi j]
  have hk : i * p.H + j.val < p.layout.count s d * p.H := by
    have : p.layout.count s d = rows p.e p.count s d := by simp [Params.layout, hcomb, slotted, compact]
    rw [this]; exact word_bound hi j
  have hcell := hdata (s, d) (i * p.H + j.val) hk
  apply congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0)
  simpa [Delivered.dest, Delivered.source, payload, Params.layout, Params.srcBase, Params.dstBase, hcomb,
    slotted, compact, Nat.add_mul, Nat.add_assoc] using hcell

private theorem layout_eq {n : Nat} {L₁ L₂ : AllToAllLayout n}
    (hc : L₁.count = L₂.count) (hs : L₁.sendOffset = L₂.sendOffset) (hr : L₁.recvOffset = L₂.recvOffset) :
    L₁ = L₂ := by
  cases L₁; cases L₂; congr

theorem completed_combine_s7 (pDisp pComb : Params)
    (hDisp : pDisp.combine = Bool.false) (hComb : pComb.combine = Bool.true)
    (hW : pComb.W = pDisp.W) (he : pComb.e = pDisp.e) (hM : pComb.M = pDisp.M)
    (hH : pComb.H = pDisp.H) (hbank : pComb.bank = pDisp.bank) (hcnt : pComb.count = pDisp.count)
    (ep : 0 < pDisp.e) (cap : pDisp.FitsCapacity) (width : 0 < pDisp.H)
    (reachD reachC : ShmemReach) (wD wC : CellWrites) (initD initC : DistState)
    (staged : HeaderInput pDisp.W pDisp.e pDisp.count initD)
    {csD fD csC fC}
    (runD : Run (launch pDisp reachD wD) ((launch pDisp reachD wD).initial initD) csD fD)
    (doneD : Complete fD)
    (runC : Run (launch pComb reachC wC) ((launch pComb reachC wC).initial initC) csC fC)
    (doneC : Complete fC) :
    (∀ d : Fin pComb.W, Occurrence.segment (hostActor d) (hostReadSet pComb d) ∅ ∈ fC.history) ∧
    let L := HostLayout.combine pDisp.W pDisp.e pDisp.bank (headerRead fD.mem)
    L = (compact pDisp.W pDisp.e pDisp.count).transpose ∧
    AllToAllV L
      (hostPacked pDisp.e pDisp.M pDisp.bank (headerRead fD.mem) (Delivered.tensor (H := pDisp.H) initC "src"))
      (Delivered.tensor (H := pDisp.H) fC.mem "dst") := by
  cases pComb with
  | mk combC qwC WC eC MC HC bankC rcC cntC =>
    dsimp only at hComb hW he hM hH hbank hcnt
    subst hComb; subst hW; subst he; subst hM; subst hH; subst hbank; subst hcnt
    have capC : (Params.mk Bool.true qwC pDisp.W pDisp.e pDisp.M pDisp.H pDisp.bank rcC pDisp.count).FitsCapacity := cap
    obtain ⟨_, _, hheadD⟩ := completed_cells pDisp cap width reachD wD initD runD doneD
    obtain ⟨hobsC, hdataC, _⟩ := completed_cells _ capC width reachC wC initC runC doneC
    have hread : ∀ q : Route pDisp.W, Delivered.ReadPrefix pDisp.e pDisp.bank pDisp.count (headerRead fD.mem) q := by
      intro q peer _ j hj
      unfold headerRead
      have hcell := hheadD hDisp (peer, q.2) j (by simp [headerLayout, AllToAllLayout.fixedSize]; omega)
      have hdest : Delivered.dest headers (headerLayout pDisp.W pDisp.e) 1
          (pDisp.bank * (pDisp.W * pDisp.e + pDisp.W)) (peer, q.2) j =
          ⟨.global q.2.val, "splits_dst", HostLayout.headerWord pDisp.W pDisp.e pDisp.bank peer.val j⟩ := by
        simp [Delivered.dest, headers, headerLayout, AllToAllLayout.fixedSize, HostLayout.headerWord]
      have hsrc : Delivered.source headers (headerLayout pDisp.W pDisp.e) 1 0 (peer, q.2) j =
          ⟨.global peer.val, "splits_src", q.2.val * (pDisp.e + 1) + j⟩ := by
        simp [Delivered.source, headers, headerLayout, AllToAllLayout.fixedSize]
      rw [hdest, hsrc] at hcell
      rw [hcell, staged (peer, q.2) j hj]
      split <;> rfl
    have hL : HostLayout.combine pDisp.W pDisp.e pDisp.bank (headerRead fD.mem) =
        (compact pDisp.W pDisp.e pDisp.count).transpose := by
      apply layout_eq
      · funext a b
        have hf := Delivered.read_return ep pDisp.count (headerRead fD.mem) (a, b) (hread (b, a))
        simpa [compact, AllToAllLayout.transpose] using hf.1
      · funext a b
        have hf := Delivered.read_return ep pDisp.count (headerRead fD.mem) (a, b) (hread (b, a))
        simpa [compact, AllToAllLayout.transpose] using hf.2.1
      · funext a b
        have hf := Delivered.read_return ep pDisp.count (headerRead fD.mem) (b, a) (hread (a, b))
        simpa [compact, AllToAllLayout.transpose] using hf.2.2
    refine ⟨hobsC, hL, ?_⟩
    rw [hL]
    intro s d i hi j
    change Delivered.tensor fC.mem "dst" d (before (pDisp.count d.val) (s.val * pDisp.e) + i, j) =
      hostPacked pDisp.e pDisp.M pDisp.bank (headerRead fD.mem) (Delivered.tensor initC "src") s
        (before (fun src => rows pDisp.e pDisp.count src s.val) d.val + i, j)
    rw [Delivered.packed_at pDisp.count (headerRead fD.mem) (d, s) (hread (d, s)) i hi j]
    have hk : i * pDisp.H + j.val <
        (slotted pDisp.W pDisp.e pDisp.M pDisp.count).transpose.count s d * pDisp.H :=
      word_bound hi j
    have hcell := hdataC (s, d) (i * pDisp.H + j.val) hk
    apply congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0)
    simpa [Delivered.dest, Delivered.source, payload, Params.layout, Params.srcBase, Params.dstBase,
      slotted, compact, AllToAllLayout.transpose, Nat.add_mul, Nat.add_assoc] using hcell

theorem completed_roundTrip (pDisp pComb : Params)
    (hDisp : pDisp.combine = Bool.false) (hComb : pComb.combine = Bool.true)
    (hW : pComb.W = pDisp.W) (he : pComb.e = pDisp.e) (hM : pComb.M = pDisp.M)
    (hH : pComb.H = pDisp.H) (hbank : pComb.bank = pDisp.bank) (hcnt : pComb.count = pDisp.count)
    (ep : 0 < pDisp.e) (cap : pDisp.FitsCapacity) (width : 0 < pDisp.H)
    (reachD reachC : ShmemReach) (wD wC : CellWrites) (initD initC : DistState)
    (staged : HeaderInput pDisp.W pDisp.e pDisp.count initD)
    {csD fD csC fC}
    (runD : Run (launch pDisp reachD wD) ((launch pDisp reachD wD).initial initD) csD fD)
    (doneD : Complete fD)
    (runC : Run (launch pComb reachC wC) ((launch pComb reachC wC).initial initC) csC fC)
    (doneC : Complete fC)
    (handoff : Delivered.tensor (n := pDisp.W) (H := pDisp.H) initC "src" =
      Delivered.tensor (n := pDisp.W) (H := pDisp.H) fD.mem "dst")
    (s d : Fin pDisp.W) (i : Nat) (hi : i < rows pDisp.e pDisp.count s d) (j : Fin pDisp.H) :
    Delivered.tensor (n := pDisp.W) (H := pDisp.H) fC.mem "dst" s
        ((compact pDisp.W pDisp.e pDisp.count).sendOffset s d + i, j) =
      Delivered.tensor (n := pDisp.W) (H := pDisp.H) initD "src" s
        ((compact pDisp.W pDisp.e pDisp.count).sendOffset s d + i, j) := by
  have hD := (completed_dispatch_s7 pDisp hDisp cap width reachD wD initD staged runD doneD).2
  obtain ⟨_, hL, hC⟩ := completed_combine_s7 pDisp pComb hDisp hComb hW he hM hH hbank hcnt
    ep cap width reachD reachC wD wC initD initC staged runD doneD runC doneC
  rw [hL, handoff] at hC
  exact allToAllV_roundTrip hD hC s d i hi j

/-- Full signed `ImplementsAll` for single-scheduler full-grid host-return dispatch against S7
`AllToAllV (HostLayout.compact W e count)` WITH explicit per-rank host-return observation, under
ANY `reach : ShmemReach` (`.ownRank` or `.global`). -/
theorem implements_all_dispatch (p : Params) (hcomb : p.combine = Bool.false)
    (hqw : p.withQuiet = Bool.true) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hinit : p.InitializedSignals init) (hfresh : FreshSignals p init)
    (hjoin0 : InitializedJoinWords p.W init)
    (stream : Fin p.W → CurrentStreamOrder.StreamId) (launchAt readAt : Fin p.W → Nat)
    (orders : ∀ d : Fin p.W,
      Assumption.same_rank_current_stream_order (joinUse p.combine d (stream d) (launchAt d) (readAt d)))
    (staged : HeaderInput p.W p.e p.count init) :
    ImplementsAll (launch p reach w) init fun f =>
      (∀ d : Fin p.W, Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history) ∧
      AllToAllV (compact p.W p.e p.count)
        (Delivered.tensor (H := p.H) init "src")
        (hostPacked p.e p.M p.bank (headerRead f.mem) (Delivered.tensor f.mem "dst")) :=
  ⟨safe p hqw cap width reach w init hinit hfresh hjoin0 stream launchAt readAt orders,
   fun _ _ run done_ => completed_dispatch_s7 p hcomb cap width reach w init staged run done_⟩

/-- Full signed `ImplementsAll` for single-scheduler full-grid host-return combine against the
transposed S7 `AllToAllV` read from any completed dispatch's delivered headers, WITH explicit
per-rank host-return observation, under ANY `reach : ShmemReach` (`.ownRank` or `.global`). -/
theorem implements_all_combine (pDisp pComb : Params)
    (hDisp : pDisp.combine = Bool.false) (hComb : pComb.combine = Bool.true)
    (hqwC : pComb.withQuiet = Bool.true)
    (hW : pComb.W = pDisp.W) (he : pComb.e = pDisp.e) (hM : pComb.M = pDisp.M)
    (hH : pComb.H = pDisp.H) (hbank : pComb.bank = pDisp.bank) (hcnt : pComb.count = pDisp.count)
    (ep : 0 < pDisp.e) (cap : pDisp.FitsCapacity) (width : 0 < pDisp.H)
    (reachD reachC : ShmemReach) (wD wC : CellWrites) (initD initC : DistState)
    (hinitC : pComb.InitializedSignals initC) (hfreshC : FreshSignals pComb initC)
    (hjoin0C : InitializedJoinWords pComb.W initC)
    (streamC : Fin pComb.W → CurrentStreamOrder.StreamId) (launchAtC readAtC : Fin pComb.W → Nat)
    (ordersC : ∀ d : Fin pComb.W,
      Assumption.same_rank_current_stream_order (joinUse pComb.combine d (streamC d) (launchAtC d) (readAtC d)))
    (staged : HeaderInput pDisp.W pDisp.e pDisp.count initD)
    {csD fD} (runD : Run (launch pDisp reachD wD) ((launch pDisp reachD wD).initial initD) csD fD)
    (doneD : Complete fD) :
    ImplementsAll (launch pComb reachC wC) initC fun fC =>
      (∀ d : Fin pComb.W, Occurrence.segment (hostActor d) (hostReadSet pComb d) ∅ ∈ fC.history) ∧
      let L := HostLayout.combine pDisp.W pDisp.e pDisp.bank (headerRead fD.mem)
      L = (compact pDisp.W pDisp.e pDisp.count).transpose ∧
      AllToAllV L
        (hostPacked pDisp.e pDisp.M pDisp.bank (headerRead fD.mem) (Delivered.tensor (H := pDisp.H) initC "src"))
        (Delivered.tensor (H := pDisp.H) fC.mem "dst") := by
  have capC : pComb.FitsCapacity := by
    cases pComb; dsimp only at hW he hM hcnt; subst hW; subst he; subst hM; subst hcnt; exact cap
  have widthC : 0 < pComb.H := hH ▸ width
  exact ⟨safe pComb hqwC capC widthC reachC wC initC hinitC hfreshC hjoin0C streamC launchAtC readAtC ordersC,
    fun _ _ runC doneC => completed_combine_s7 pDisp pComb hDisp hComb hW he hM hH hbank hcnt
      ep cap width reachD reachC wD wC initD initC staged runD doneD runC doneC⟩

/-! ### Deadlock-free completion (`CanCompleteFromEveryPrefix` and `Completes`) -/

private theorem deliver_split {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs s pre post o}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hpend : s.pending = pre ++ o :: post) :
    ∃ s', step (launch p reach w) s (.delivery o.start) s' ∧
      s'.pending = pre ++ post ∧ s'.pc = s.pc ∧
      s'.history = s.history ++ [.delivered o.owner o.transfer o.start] ∧
      (∀ q : Route p.W, s'.mem.cell (GridSignals.word p.bank q.1 q.2) =
        s.mem.cell (GridSignals.word p.bank q.1 q.2)) := by
  have hwell := p.layout_wellFormed cap
  have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
  have htickets := (runTicketsAndDelivered run).1
  have ho := htickets o (by rw [hpend]; simp)
  have hbound : ∃ b, o.transfer.completion = some b ∧ b.counter = .delivered o.owner := by
    rcases ho with ⟨q, hown, htr, _⟩ | ⟨_, q, hown, htr, _⟩
    all_goals exact ⟨⟨.delivered o.owner, .add, 1, .shmem .release⟩, by rw [htr, hown]; rfl, rfl⟩
  obtain ⟨b, hb, hbc⟩ := hbound
  have hordered : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o := by
    intro prior _ hf
    have hnbi := hf.2.1
    rcases ho with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
    all_goals rw [htr] at hnbi; simp [Params.dataTx, Params.headerTx, Delivered.transfer] at hnbi
  have hdisj : ∀ addr, b.counter = .word addr → addr ∉ o.transfer.dst := by
    intro addr hc; rw [hbc] at hc; cases hc
  have hfree : ∀ k addr m, (k, addr, m) ∈ (Event.complete o.transfer).accesses →
      ∀ other ∈ pre ++ post, addr ∉ other.transfer.dst := by
    intro k addr m hmem other hother hdst
    have hoth := htickets other (by rw [hpend]; simp at hother ⊢; tauto)
    have hdiff : o.transfer ≠ other.transfer := by
      intro heq
      have hle := complete_plus_pending_le_one run o.transfer
      have hge : 2 ≤ s.pending.countP (fun z => decide (z.transfer = o.transfer)) := by
        rw [hpend, List.countP_append, List.countP_cons]
        simp only [decide_true, ↓reduceIte]
        rcases List.mem_append.mp hother with hm1 | hm2
        · have hp : 0 < pre.countP (fun z => decide (z.transfer = o.transfer)) :=
            List.countP_pos_iff.mpr ⟨other, hm1, by simp [heq]⟩
          omega
        · have hp : 0 < post.countP (fun z => decide (z.transfer = o.transfer)) :=
            List.countP_pos_iff.mpr ⟨other, hm2, by simp [heq]⟩
          omega
      omega
    rcases ho with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩ <;>
      rcases hoth with ⟨q', _, htr', _⟩ | ⟨_, q', _, htr', _⟩
    · rw [htr] at hmem; rw [htr'] at hdst
      simp [Params.dataTx, Delivered.transfer, Event.accesses, Bump.accesses, List.mem_map, List.mem_range] at hmem hdst
      obtain ⟨i2, hi2, haddr2⟩ := hdst
      rcases hmem with ⟨i1, hi1, _, haddr1, _⟩ | ⟨i1, hi1, _, haddr1, _⟩
      · have hqEq := (unique_dest payload hwell width hi1 hi2 (haddr1.trans haddr2.symm)).1
        exact hdiff (by rw [htr, htr', hqEq])
      · have hreg := congrArg Addr.region (haddr1.trans haddr2.symm)
        simp [Delivered.source, Delivered.dest, payload] at hreg
    · rw [htr] at hmem; rw [htr'] at hdst
      simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses, List.mem_map, List.mem_range] at hmem hdst
      obtain ⟨_, _, haddr2⟩ := hdst
      rcases hmem with ⟨_, _, _, haddr1, _⟩ | ⟨_, _, _, haddr1, _⟩
      all_goals have hreg := congrArg Addr.region (haddr1.trans haddr2.symm)
      all_goals simp [Delivered.source, Delivered.dest, payload, headers] at hreg
    · rw [htr] at hmem; rw [htr'] at hdst
      simp [Params.dataTx, Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses, List.mem_map, List.mem_range] at hmem hdst
      obtain ⟨_, _, haddr2⟩ := hdst
      rcases hmem with ⟨_, _, _, haddr1, _⟩ | ⟨_, _, _, haddr1, _⟩
      all_goals have hreg := congrArg Addr.region (haddr1.trans haddr2.symm)
      all_goals simp [Delivered.source, Delivered.dest, payload, headers] at hreg
    · rw [htr] at hmem; rw [htr'] at hdst
      simp [Params.headerTx, Delivered.transfer, Event.accesses, Bump.accesses, List.mem_map, List.mem_range] at hmem hdst
      obtain ⟨i2, hi2, haddr2⟩ := hdst
      rcases hmem with ⟨i1, hi1, _, haddr1, _⟩ | ⟨i1, hi1, _, haddr1, _⟩
      · have hqEq := (unique_dest headers hwellH (by decide) (by simpa using hi1) (by simpa using hi2) (haddr1.trans haddr2.symm)).1
        exact hdiff (by rw [htr, htr', hqEq])
      · have hreg := congrArg Addr.region (haddr1.trans haddr2.symm)
        simp [Delivered.source, Delivered.dest, headers] at hreg
  have hst := step.deliver (l := launch p reach w) (s := s) (pre := pre) (post := post) (o := o)
    (b := b) (old := Counter.value (launch p reach w).initialCount s.trace (.delivered o.owner))
    hpend hb (fun _ => by simp [Machine.count?, hbc]) hordered hdisj (transfer_accessible ho) hfree
  refine ⟨_, hst, rfl, rfl, rfl, fun q' => ?_⟩
  rcases ho with ⟨q₀, hown, htr, hval⟩ | ⟨_, q₀, hown, htr, hval⟩
  · rw [htr] at hb; simp only [Params.dataTx, Delivered.transfer, Option.some.injEq] at hb; subst hb
    have hmem : deliverMemory w s.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩
          (Counter.value (launch p reach w).initialCount s.trace (.delivered o.owner)) =
        Delivered.copy payload p.layout p.H p.srcBase p.dstBase w s.mem q₀ := by
      rcases o with ⟨actor, tr, st, vals⟩; dsimp only at hown htr hval; subst actor; subst tr; subst vals; rfl
    change (deliverMemory w ..).cell _ = _; rw [hmem]
    exact copy_frame payload p.layout p.H p.srcBase p.dstBase w s.mem q₀ _
      (fun _ _ heq => by have := congrArg Addr.region heq; simp [GridSignals.word, Delivered.dest, payload] at this)
  · rw [htr] at hb; simp only [Params.headerTx, Delivered.transfer, Option.some.injEq] at hb; subst hb
    have hmem : deliverMemory w s.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩
          (Counter.value (launch p reach w).initialCount s.trace (.delivered o.owner)) =
        Delivered.copy headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w s.mem q₀ := by
      rcases o with ⟨actor, tr, st, vals⟩; dsimp only at hown htr hval; subst actor; subst tr; subst vals; rfl
    change (deliverMemory w ..).cell _ = _; rw [hmem]
    exact copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w s.mem q₀ _
      (fun _ _ heq => by have := congrArg Addr.region heq; simp [GridSignals.word, Delivered.dest, headers] at this)

private theorem drain_pending {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧ s'.pc = s.pc ∧
      (∀ q : Route p.W, s'.mem.cell (GridSignals.word p.bank q.1 q.2) =
        s.mem.cell (GridSignals.word p.bank q.1 q.2)) ∧
      (∀ o ∈ s.history, o ∈ s'.history) := by
  have go : ∀ (n : Nat) {cs₀ s₀}, s₀.pending.length = n →
      Run (launch p reach w) ((launch p reach w).initial init) cs₀ s₀ →
      ∃ cs' s', Run (launch p reach w) s₀ cs' s' ∧ s'.pending = [] ∧ s'.pc = s₀.pc ∧
        (∀ q : Route p.W, s'.mem.cell (GridSignals.word p.bank q.1 q.2) =
          s₀.mem.cell (GridSignals.word p.bank q.1 q.2)) ∧
        (∀ o ∈ s₀.history, o ∈ s'.history) := by
    intro n
    induction n with
    | zero =>
      intro _ s₀ hlen _
      exact ⟨[], s₀, .nil _, List.eq_nil_of_length_eq_zero hlen, rfl, fun _ => rfl, fun _ h => h⟩
    | succ k ih =>
      intro cs₀ s₀ hlen hrun
      cases hp : s₀.pending with
      | nil => simp [hp] at hlen
      | cons o rest =>
        obtain ⟨s₁, hstep, hp₁, hpc₁, hhist₁, hflag₁⟩ := deliver_split cap width hrun (pre := []) (by simpa using hp)
        have hlen₁ : s₁.pending.length = k := by rw [hp₁]; simp [hp] at hlen ⊢; exact hlen
        obtain ⟨cs₂, s₂, hrun₂, hp₂, hpc₂, hflag₂, hsub₂⟩ := ih hlen₁ (appendRun hrun (.cons hstep (.nil _)))
        exact ⟨.delivery o.start :: cs₂, s₂, .cons hstep hrun₂, hp₂, hpc₂.trans hpc₁,
          fun q => (hflag₂ q).trans (hflag₁ q), fun x hx => hsub₂ x (by rw [hhist₁]; simp [hx])⟩
  exact go s.pending.length rfl run

private theorem not_inFlight_of_pending_nil {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp : s.pending = []) (addr : Addr) : ¬ InFlight s.trace addr := by
  rintro ⟨t, hpos, _⟩
  have hbal := runBalance run t (by simp [balanced, Launch.initial, Machine.trace])
  unfold balanced at hbal; unfold Transfer.pending at hpos
  simp [hp] at hbal; omega

/-- Helper: advance CTA `q` from any cursor state until its `notify q` has fired (leaving `pending = []`
and leaving every other agent's cursor untouched). -/
private theorem advance_cta_to_notify {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp0 : s.pending = []) (q : Route p.W) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧
      Occurrence.issued (Delivered.owner q) (p.notify q) ∈ s'.history ∧
      s'.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount ∧
      (∀ q' : Route p.W, q' ≠ q → s'.mem.cell (GridSignals.word p.bank q'.1 q'.2) =
        s.mem.cell (GridSignals.word p.bank q'.1 q'.2)) ∧
      (∀ b, b ≠ Delivered.owner q → s'.pc b = s.pc b) ∧
      (∀ o ∈ s.history, o ∈ s'.history) := by
  -- Step CTA `q` forward one event at a time whenever `pc` is before `waitFor` (index `< ctaBaseLen p - 1`).
  have step_before_wait : ∀ (fuel : Nat) {cs₀ s₀},
      Run (launch p reach w) ((launch p reach w).initial init) cs₀ s₀ →
      s₀.pending = [] →
      (match s₀.pc (Delivered.owner q) with
        | some (.ready n) => ctaBaseLen p - 1 - n
        | some (.waiting _ _ _) => ctaBaseLen p - 1 - (programEvents s₀.history (Delivered.owner q)).length
        | none => 0) ≤ fuel →
      ∃ cs' s', Run (launch p reach w) s₀ cs' s' ∧ s'.pending = [] ∧
        Occurrence.issued (Delivered.owner q) (p.notify q) ∈ s'.history ∧
        (∀ q' : Route p.W, q' ≠ q → s'.mem.cell (GridSignals.word p.bank q'.1 q'.2) =
          s₀.mem.cell (GridSignals.word p.bank q'.1 q'.2)) ∧
        (∀ b, b ≠ Delivered.owner q → s'.pc b = s₀.pc b) ∧
        (∀ o ∈ s₀.history, o ∈ s'.history) := by
    intro fuel
    induction fuel with
    | zero =>
      intro cs₀ s₀ hrun hp hle
      have hpos := runPosition hrun (Delivered.owner q)
      rw [plan_owner] at hpos
      have hnotMem : Occurrence.issued (Delivered.owner q) (p.notify q) ∈ s₀.history := by
        have hpe : p.notify q ∈ programEvents s₀.history (Delivered.owner q) := by
          cases hpc : s₀.pc (Delivered.owner q) with
          | none =>
            rw [hpc] at hpos; rw [hpos]; simp [ctaCode, Params.ctaCode]
          | some cur =>
            rw [hpc] at hpos hle
            cases cur with
            | ready n =>
              change ctaBaseLen p - 1 - n ≤ 0 at hle
              have hge : ctaBaseLen p - 1 ≤ n := by omega
              rw [hpos.2]
              have hget := ctaCode_get_notify p q
              have hlt : ctaBaseLen p - 2 < n := by unfold ctaBaseLen at hge ⊢; omega
              exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt hlt]; exact hget)
            | waiting x xs k =>
              change ctaBaseLen p - 1 - (programEvents s₀.history (Delivered.owner q)).length ≤ 0 at hle
              obtain ⟨n, e, hget, rfl, rfl, rfl, hseen⟩ := hpos
              have hlen : (programEvents s₀.history (Delivered.owner q)).length = n := by
                rw [hseen, List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hget).1)]
              rw [hlen] at hle
              have hlt : ctaBaseLen p - 2 < n := by unfold ctaBaseLen at hle ⊢; omega
              rw [hseen]
              exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt hlt]; exact ctaCode_get_notify p q)
        obtain ⟨_, _, hget⟩ := mem_history_of_mem_programEvents hpe
        exact List.mem_of_getElem? hget
      exact ⟨[], s₀, .nil _, hp, hnotMem, fun _ _ => rfl, fun _ _ => rfl, fun _ h => h⟩
    | succ k ih =>
      intro cs₀ s₀ hrun hp hle
      have hpos := runPosition hrun (Delivered.owner q)
      rw [plan_owner] at hpos
      -- Helper to fire a waiting CTA event at index `n < ctaBaseLen p - 1` and drain pending.
      have fire_at : ∀ {cs₁ s₁} (hrun₁ : Run (launch p reach w) ((launch p reach w).initial init) cs₁ s₁)
          (hp₁ : s₁.pending = []) {n : Nat} {e : Emission}
          (hpc₁ : s₁.pc (Delivered.owner q) = some (.waiting e [] (fun _ => n + 1)))
          (hget : (ctaCode p q)[n]? = some e) (hnlt : n < ctaBaseLen p - 1)
          (hseen : programEvents s₁.history (Delivered.owner q) = (ctaCode p q).take n),
          ∃ cs₂ s₂, Run (launch p reach w) s₁ cs₂ s₂ ∧ s₂.pending = [] ∧
            s₂.pc (Delivered.owner q) = some (.ready (n + 1)) ∧
            (∀ q' : Route p.W, q' ≠ q → s₂.mem.cell (GridSignals.word p.bank q'.1 q'.2) =
              s₁.mem.cell (GridSignals.word p.bank q'.1 q'.2)) ∧
            (∀ b, b ≠ Delivered.owner q → s₂.pc b = s₁.pc b) ∧
            (∀ o ∈ s₁.history, o ∈ s₂.history) := by
        intro cs₁ s₁ hrun₁ hp₁ n e hpc₁ hget hnlt hseen
        have hin : e ∈ plan p (Delivered.owner q) := by rw [plan_owner]; exact List.mem_of_getElem? hget
        have hwithin := owner_within_of_plan hin
        have hacc := accessible_of_plan hin
        have hnoInF : ∀ k' addr m', (k', addr, m') ∈ e.event.accesses → ¬ InFlight s₁.trace addr :=
          fun _ addr _ _ => not_inFlight_of_pending_nil hrun₁ hp₁ addr
        have hnoFence := not_pendingFence hrun₁ hin
        have hfire_and_drain : ∀ {mem' pend' ret}
            (hf : Fire (launch p reach w) s₁.toMachine e mem' pend' ret)
            (hflag : ∀ q' : Route p.W, q' ≠ q → mem'.cell (GridSignals.word p.bank q'.1 q'.2) =
              s₁.mem.cell (GridSignals.word p.bank q'.1 q'.2)),
            ∃ cs₂ s₂, Run (launch p reach w) s₁ cs₂ s₂ ∧ s₂.pending = [] ∧
              s₂.pc (Delivered.owner q) = some (.ready (n + 1)) ∧
              (∀ q' : Route p.W, q' ≠ q → s₂.mem.cell (GridSignals.word p.bank q'.1 q'.2) =
                s₁.mem.cell (GridSignals.word p.bank q'.1 q'.2)) ∧
              (∀ b, b ≠ Delivered.owner q → s₂.pc b = s₁.pc b) ∧
              (∀ o ∈ s₁.history, o ∈ s₂.history) := by
          intro mem' pend' ret hf hflag
          have grp : FireGroup (launch p reach w) (Delivered.owner q) s₁.toMachine [e]
              ⟨mem', s₁.history ++ [.issued (Delivered.owner q) e], pend'⟩ [ret] :=
            .cons hacc hnoInF hnoFence hf (.nil _)
          have hst := step.fire hpc₁ (by simpa using hwithin) grp
          obtain ⟨csd, sd, hrund, hpd, hpcd, hflagd, hsubd⟩ :=
            drain_pending cap width (appendRun hrun₁ (.cons hst (.nil _)))
          refine ⟨.agent (Delivered.owner q) :: csd, sd, .cons hst hrund, hpd, ?_,
            fun q' hne => (hflagd q').trans (hflag q' hne),
            fun b hne => by rw [hpcd]; exact Function.update_of_ne hne ..,
            fun o ho => hsubd o (by simp [ho])⟩
          rw [hpcd]; exact Function.update_self ..
        have hmemC : e ∈ ctaCode p q := List.mem_of_getElem? hget
        rcases ctaEmit_cases hmemC with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | ⟨hqw, rfl⟩ | rfl | rfl | rfl | rfl
        · exact hfire_and_drain (.bump _ _ _ (fun _ => rfl)) (fun _ _ => rfl)
        · have hn1 : n = 1 := by
            unfold ctaCode Params.ctaCode at hget
            have hlt := (List.getElem?_eq_some_iff.mp hget).1
            cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hget hlt
            all_goals interval_cases n <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
            all_goals rfl
          have hge : 1 ≤ Counter.value (launch p reach w).initialCount s₁.trace (Params.phaseOf q) := by
            rw [counter_value_phase hrun₁ q, hseen, hn1]; simp [ctaCode, Params.ctaCode]
          exact hfire_and_drain (.wait _ _ _ _ _ _ rfl hge) (fun _ _ => rfl)
        · exact hfire_and_drain (.initiate _ _ (by simp [Params.dataTx, Delivered.transfer])) (fun _ _ => rfl)
        · exact hfire_and_drain (.initiate _ _ (by simp [Params.headerTx, Delivered.transfer])) (fun _ _ => rfl)
        · exact hfire_and_drain (.fence _ _) (fun _ _ => rfl)
        · -- `quietWait q`: since `pending = []`, every already-issued transfer of `q` has completed!
          have hnQ : n = (if p.combine then 0 else 1) + 4 := by
            unfold ctaCode Params.ctaCode at hget
            have hlt := (List.getElem?_eq_some_iff.mp hget).1
            cases hc : p.combine <;> simp [hc, hqw] at hget hlt ⊢
            all_goals interval_cases n <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
            all_goals rfl
          have hcomp_of_issued : ∀ (tr : Transfer), Params.issue q tr ∈ (ctaCode p q).take n →
              0 < s₁.trace.countP (fun z => decide (z.2 = Event.complete tr)) := by
            intro tr htr
            rw [← hseen] at htr
            obtain ⟨_, _, hgi⟩ := mem_history_of_mem_programEvents htr
            have htrMem : (Delivered.owner q, Event.initiate tr) ∈ s₁.trace :=
              List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hgi, rfl⟩
            have hinitPos : 0 < s₁.trace.countP (fun z => decide (z.2 = Event.initiate tr)) :=
              List.countP_pos_iff.mpr ⟨_, htrMem, by simp⟩
            have hbal := runBalance hrun₁ tr (by simp [balanced, Launch.initial, Machine.trace])
            unfold balanced at hbal; simp [hp₁] at hbal; omega
          have hge : p.putsThreshold ≤ Counter.value (launch p reach w).initialCount s₁.trace (.delivered (Delivered.owner q)) := by
            rw [counter_value_delivered hrun₁ q]
            cases hc : p.combine
            · have h1 := hcomp_of_issued (p.dataTx q) (by rw [hnQ]; simp [ctaCode, Params.ctaCode, hc])
              have h2 := hcomp_of_issued (p.headerTx q) (by rw [hnQ]; simp [ctaCode, Params.ctaCode, hc])
              simp [Params.putsThreshold, hc]; omega
            · have h1 := hcomp_of_issued (p.dataTx q) (by rw [hnQ]; simp [ctaCode, Params.ctaCode, hc])
              simp only [Params.putsThreshold, hc, ↓reduceIte, Nat.add_zero]
              omega
          exact hfire_and_drain (.wait _ _ _ _ _ _ rfl hge) (fun _ _ => rfl)
        · have hn2 : n = (if p.combine then 0 else 1) + (if p.withQuiet then 1 else 0) + 5 := by
            unfold ctaCode Params.ctaCode at hget
            have hlt := (List.getElem?_eq_some_iff.mp hget).1
            cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hget hlt ⊢
            all_goals interval_cases n <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
            all_goals rfl
          have hge : 2 ≤ Counter.value (launch p reach w).initialCount s₁.trace (Params.phaseOf q) := by
            rw [counter_value_phase hrun₁ q, hseen, hn2]
            unfold ctaCode Params.ctaCode
            cases hc : p.combine <;> cases hqw : p.withQuiet <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
          exact hfire_and_drain (.wait _ _ _ _ _ _ rfl hge) (fun _ _ => rfl)
        · exact hfire_and_drain (.bump _ _ 0 (fun h => by cases h)) (fun q' hne => by
            simp only [launch, bumpMem, SignalOp.apply]
            exact w.read_other _ _ _ _ (fun heq => hne (by
              have h := (GridSignals.word_eq (W := p.W)).mp heq; exact Prod.ext h.2.1 h.2.2)))
        · -- `waitFor q` is at index `ctaBaseLen p - 1`, contradicting `hnlt`!
          exfalso
          unfold ctaCode Params.ctaCode at hget
          unfold ctaBaseLen at hnlt
          cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hget hnlt
          all_goals interval_cases n <;>
            simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
              Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
        · -- `ctaExit q` is at index `ctaBaseLen p`, contradicting `hnlt`!
          exfalso
          unfold ctaCode Params.ctaCode at hget
          unfold ctaBaseLen at hnlt
          cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hget hnlt
          all_goals interval_cases n <;>
            simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
              Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
              GridSignals.word, joinWord] at hget
      cases hpc : s₀.pc (Delivered.owner q) with
      | none =>
        exact ih hrun hp (by simp [hpc])
      | some cur =>
        rw [hpc] at hpos hle
        cases cur with
        | ready n =>
          change ctaBaseLen p - 1 - n ≤ k + 1 at hle
          by_cases hlt : n < ctaBaseLen p - 1
          · have hltLen : n < (ctaCode p q).length := by rw [ctaCode_length]; omega
            let e : Emission := (ctaCode p q)[n]'hltLen
            have hget : (ctaCode p q)[n]? = some e := List.getElem?_eq_getElem hltLen
            have hget' : (plan p (Delivered.owner q))[n]? = some e := by rw [plan_owner]; exact hget
            let sMid : Config Nat :=
              { s₀ with
                history := s₀.history ++ [.segment (Delivered.owner q) ∅ ∅]
                pc := Function.update s₀.pc (Delivered.owner q) (some (.waiting e [] (fun _ => n + 1))) }
            have hst1 : step (launch p reach w) s₀ (.agent (Delivered.owner q)) sMid := by
              have h := step.segment (l := launch p reach w) (mem := s₀.mem) hpc rfl
                (by simp [launch, hostRank_owner]) (fun _ hm => by simp [launch, hostRank_owner] at hm)
                (by simp [launch, hostRank_owner])
              simpa [sMid, launch, hostRank_owner, hget', Next.cursor] using h
            have hrun1 := appendRun hrun (.cons hst1 (.nil _))
            have hseen1 : programEvents sMid.history (Delivered.owner q) = (ctaCode p q).take n := by
              simpa [sMid, programEvents, List.filterMap_append] using hpos.2
            obtain ⟨cs₂, s₂, hrun₂, hp₂, hpc₂, hflag₂, hother₂, hsub₂⟩ :=
              fire_at hrun1 hp (by simp [sMid, Function.update_self]) hget hlt hseen1
            obtain ⟨cs₃, s₃, hrun₃, hp₃, hnot₃, hflag₃, hother₃, hsub₃⟩ :=
              ih (appendRun hrun1 hrun₂) hp₂ (by rw [hpc₂]; change ctaBaseLen p - 1 - (n + 1) ≤ k; omega)
            refine ⟨.agent (Delivered.owner q) :: (cs₂ ++ cs₃), s₃, .cons hst1 (appendRun hrun₂ hrun₃),
              hp₃, hnot₃, fun q' hne => (hflag₃ q' hne).trans (hflag₂ q' hne),
              fun b hne => (hother₃ b hne).trans ((hother₂ b hne).trans (Function.update_of_ne hne ..)),
              fun o ho => hsub₃ o (hsub₂ o (by simp [sMid, ho]))⟩
          · exact ih hrun hp (by rw [hpc]; change ctaBaseLen p - 1 - n ≤ k; omega)
        | waiting x xs cont =>
          change ctaBaseLen p - 1 - (programEvents s₀.history (Delivered.owner q)).length ≤ k + 1 at hle
          obtain ⟨n, e, hget, rfl, rfl, rfl, hseen⟩ := hpos
          have hlen : (programEvents s₀.history (Delivered.owner q)).length = n := by
            rw [hseen, List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hget).1)]
          rw [hlen] at hle
          by_cases hlt : n < ctaBaseLen p - 1
          · obtain ⟨cs₂, s₂, hrun₂, hp₂, hpc₂, hflag₂, hother₂, hsub₂⟩ :=
              fire_at hrun hp hpc hget hlt hseen
            obtain ⟨cs₃, s₃, hrun₃, hp₃, hnot₃, hflag₃, hother₃, hsub₃⟩ :=
              ih (appendRun hrun hrun₂) hp₂ (by rw [hpc₂]; change ctaBaseLen p - 1 - (n + 1) ≤ k; omega)
            exact ⟨cs₂ ++ cs₃, s₃, appendRun hrun₂ hrun₃, hp₃, hnot₃,
              fun q' hne => (hflag₃ q' hne).trans (hflag₂ q' hne),
              fun b hne => (hother₃ b hne).trans (hother₂ b hne),
              fun o ho => hsub₃ o (hsub₂ o ho)⟩
          · exact ih hrun hp (by rw [hpc]; change ctaBaseLen p - 1 - (programEvents s₀.history (Delivered.owner q)).length ≤ k; rw [hlen]; omega)
  obtain ⟨cs', s', hrun', hp', hnot', hflag', hother', hsub'⟩ :=
    step_before_wait (ctaBaseLen p) run hp0 (by
      cases hpc_ : s.pc (Delivered.owner q) with
      | none => simp
      | some cur =>
        cases cur with
        | ready n => change ctaBaseLen p - 1 - n ≤ ctaBaseLen p; omega
        | waiting _ _ _ => change ctaBaseLen p - 1 - _ ≤ ctaBaseLen p; omega)
  have hval := runValues cap width (appendRun run hrun')
  -- Since `notify q ∈ s'.history`, `s'.mem.cell (word bank q.1 q.2) = .of .nat p.roundCount`!
  -- Prove this directly by noting only `notify q` writes `word bank q.1 q.2` (to `.of .nat p.roundCount`).
  have hflagEq : s'.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount := by
    have go : ∀ {u v : Config Nat} {xs}, Run (launch p reach w) u xs v →
        (∃ pre, Run (launch p reach w) ((launch p reach w).initial init) pre u) →
        (Occurrence.issued (Delivered.owner q) (p.notify q) ∈ u.history →
          u.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount) →
        (Occurrence.issued (Delivered.owner q) (p.notify q) ∈ v.history →
          v.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount) := by
      intro u v xs r
      induction r with
      | nil => intro _ h; exact h
      | @cons a b c ch cs' one _ ih =>
        intro ⟨pre, hpre⟩ ha
        apply ih ⟨pre ++ [ch], appendRun hpre (.cons one (.nil _))⟩
        intro hmem
        cases one with
        | @segment actor pc seg mem _ code_ _ _ hsucc =>
          subst code_
          have hmemEq : mem = a.mem := by
            dsimp only [launch] at hsucc
            cases hr : hostRank p.W actor with
            | none => simp [hr] at hsucc; exact hsucc.symm
            | some d => rw [hr] at hsucc; by_cases hpc1 : pc = 1 <;> simp [hpc1, hostReadSegment] at hsucc <;> exact hsucc.symm
          subst hmemEq
          rcases List.mem_append.mp hmem with hold | hnew
          · exact ha hold
          · simp at hnew
        | @deliver pre_ post_ o b_ old_ hpend hbound _ _ _ _ _ =>
          rcases List.mem_append.mp hmem with hold | hnew
          · rcases (runTicketsAndDelivered hpre).1 o (by rw [hpend]; simp) with ⟨q₀, hown, htr, hval_⟩ | ⟨_, q₀, hown, htr, hval_⟩
            · rw [htr] at hbound; simp only [Params.dataTx, Delivered.transfer, Option.some.injEq] at hbound; subst hbound
              have hm : deliverMemory w a.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old_ =
                  Delivered.copy payload p.layout p.H p.srcBase p.dstBase w a.mem q₀ := by
                rcases o with ⟨ac, tr, st, vl⟩; dsimp only at hown htr hval_; subst ac; subst tr; subst vl; rfl
              change (deliverMemory w ..).cell _ = _; rw [hm]
              rw [copy_frame payload p.layout p.H p.srcBase p.dstBase w a.mem q₀ _
                (fun _ _ heq => by have := congrArg Addr.region heq; simp [GridSignals.word, Delivered.dest, payload] at this)]
              exact ha hold
            · rw [htr] at hbound; simp only [Params.headerTx, Delivered.transfer, Option.some.injEq] at hbound; subst hbound
              have hm : deliverMemory w a.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old_ =
                  Delivered.copy headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w a.mem q₀ := by
                rcases o with ⟨ac, tr, st, vl⟩; dsimp only at hown htr hval_; subst ac; subst tr; subst vl; rfl
              change (deliverMemory w ..).cell _ = _; rw [hm]
              rw [copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w a.mem q₀ _
                (fun _ _ heq => by have := congrArg Addr.region heq; simp [GridSignals.word, Delivered.dest, headers] at this)]
              exact ha hold
          · simp at hnew
        | @fire actor x es k final vs atPC _ grp =>
          have hpos_ := runPosition hpre actor; rw [atPC] at hpos_
          obtain ⟨_, _, hget_, rfl, rfl, rfl, _⟩ := hpos_
          have hin_ := List.mem_of_getElem? hget_
          cases grp with
          | cons _ _ _ hf rest =>
            cases rest
            cases hf with
            | load | fence | wait | initiate =>
              rcases List.mem_append.mp hmem with hold | hnew
              · exact ha hold
              · simp only [List.mem_singleton, Occurrence.issued.injEq] at hnew
                obtain ⟨_, heq⟩ := hnew
                simp [Params.notify, GridSignals.notify] at heq
            | store | update | discardAdd =>
              exfalso
              unfold plan at hin_
              cases hq_ : Params.agentRoute p.W actor with
              | none =>
                rw [hq_] at hin_
                cases hr_ : hostRank p.W actor with
                | none => simp [hr_] at hin_
                | some d_ => rw [hr_] at hin_; have h_ := hostEmit_cases hin_; cases h_
              | some q_ =>
                rw [hq_] at hin_
                rcases ctaEmit_cases hin_ with h_ | h_ | h_ | ⟨_, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_ <;> cases h_
            | bump a_ b_ old_ _ =>
              cases hc_ : b_.counter with
              | phase _ _ | rendezvous _ | delivered _ =>
                rcases List.mem_append.mp hmem with hold | hnew
                · simp only [bumpMem, hc_]; exact ha hold
                · simp only [List.mem_singleton, Occurrence.issued.injEq] at hnew
                  have hev := congrArg Emission.event hnew.2
                  simp [Params.notify, GridSignals.notify] at hev
                  cases hev; simp at hc_
              | word paddr =>
                unfold plan at hin_
                cases hq_ : Params.agentRoute p.W actor with
                | none =>
                  rw [hq_] at hin_
                  cases hr_ : hostRank p.W actor with
                  | none => simp [hr_] at hin_
                  | some d_ =>
                    rw [hr_] at hin_
                    have h_ := hostEmit_cases hin_; cases h_
                | some q_ =>
                  rw [hq_] at hin_
                  rcases ctaEmit_cases hin_ with h_ | h_ | h_ | ⟨_, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_
                  all_goals try cases h_
                  · simp [Params.phaseOf] at hc_
                  · simp at hc_
                    subst paddr
                    by_cases hqq : q_ = q
                    · subst hqq; simp only [launch, bumpMem, SignalOp.apply]; exact w.read_same ..
                    · simp only [launch, bumpMem, SignalOp.apply]
                      rw [w.read_other _ _ _ _ (fun heq => hqq (by
                        have h := (GridSignals.word_eq (W := p.W)).mp heq; exact Prod.ext h.2.1.symm h.2.2.symm))]
                      rcases List.mem_append.mp hmem with hold | hnew
                      · exact ha hold
                      · exfalso
                        simp only [List.mem_singleton, Occurrence.issued.injEq] at hnew
                        exact hqq (Params.owner_inj ((Params.owner_of_agentRoute hq_).symm.trans hnew.1.symm))
                  · simp [ctaExit] at hc_
                    subst paddr
                    simp only [launch, bumpMem, SignalOp.apply, joinBookkeeping]
                    rw [w.read_other _ _ _ _ (joinWord_ne_flag q_.1 p.bank q.1 q.2)]
                    rcases List.mem_append.mp hmem with hold | hnew
                    · exact ha hold
                    · exfalso
                      simp only [List.mem_singleton, Occurrence.issued.injEq] at hnew
                      have hev := congrArg Emission.event hnew.2
                      simp [Params.notify, GridSignals.notify, ctaExit, joinBookkeeping,
                        CurrentStreamOrder.Bookkeeping.release, GridSignals.word, joinWord] at hev
    exact go (appendRun run hrun') ⟨[], .nil _⟩ (fun h => by simp [Launch.initial] at h) hnot'
  exact ⟨cs', s', hrun', hp', hnot', hflagEq, hflag', hother', hsub'⟩

private theorem advance_list_to_notify {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (qs : List (Route p.W)) {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp0 : s.pending = []) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧
      (∀ q ∈ qs, s'.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount) ∧
      (∀ q : Route p.W, q ∉ qs → s'.mem.cell (GridSignals.word p.bank q.1 q.2) =
        s.mem.cell (GridSignals.word p.bank q.1 q.2)) ∧
      (∀ o ∈ s.history, o ∈ s'.history) := by
  induction qs generalizing cs s with
  | nil => exact ⟨[], s, .nil _, hp0, (fun _ h => by cases h), fun _ _ => rfl, fun _ h => h⟩
  | cons q rest ih =>
    obtain ⟨cs₁, s₁, hr₁, hp₁, _, hfl₁, hoth₁, _, hsub₁⟩ := advance_cta_to_notify cap width run hp0 q
    obtain ⟨cs₂, s₂, hr₂, hp₂, hall₂, hoth₂, hsub₂⟩ := ih (appendRun run hr₁) hp₁
    refine ⟨cs₁ ++ cs₂, s₂, appendRun hr₁ hr₂, hp₂, ?_, ?_, fun o ho => hsub₂ o (hsub₁ o ho)⟩
    · intro q' hq'
      rcases List.mem_cons.mp hq' with rfl | hrest
      · by_cases hmem : q' ∈ rest
        · exact hall₂ q' hmem
        · rw [hoth₂ q' hmem]; exact hfl₁
      · exact hall₂ q' hrest
    · intro q' hnot
      have hne : q' ≠ q := fun h => hnot (h ▸ List.mem_cons_self ..)
      have hnr : q' ∉ rest := fun h => hnot (List.mem_cons_of_mem q h)
      rw [hoth₂ q' hnr, hoth₁ q' hne]

/-- Helper: finish CTA `q` (through `waitFor`, `ctaExit`, and `.finish`) once all signal words hold
`roundCount` and `pending = []`. -/
private theorem finish_cta_from_notified {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hjoin0 : InitializedJoinWords p.W init)
    {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp0 : s.pending = [])
    (hallFlags : ∀ q' : Route p.W, s.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount)
    (q : Route p.W) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧
      s'.pc (Delivered.owner q) = none ∧
      (∀ q' : Route p.W, s'.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount) ∧
      (∀ b, b ≠ Delivered.owner q → s'.pc b = s.pc b) := by
  -- First ensure `notify q` has fired (so `pc` is either `none`, `ready (≥ ctaBaseLen p - 1)`, or `waiting` at `≥ ctaBaseLen p - 1`).
  obtain ⟨cs₀, s₀, hr₀, hp₀, _, hfl₀, hoth₀, hpc₀, _⟩ := advance_cta_to_notify cap width run hp0 q
  have hall₀ : ∀ q' : Route p.W, s₀.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount := by
    intro q'
    by_cases hqq : q' = q
    · subst hqq; exact hfl₀
    · rw [hoth₀ q' hqq]; exact hallFlags q'
  -- Now finish from `pc` (at most 3 steps: `waitFor`, `ctaExit`, `.finish`).
  have go : ∀ (fuel : Nat) {cs₁ s₁},
      Run (launch p reach w) ((launch p reach w).initial init) cs₁ s₁ →
      s₁.pending = [] →
      (∀ q' : Route p.W, s₁.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount) →
      (match s₁.pc (Delivered.owner q) with
        | none => 0
        | some (.ready n) => (ctaBaseLen p + 1 - n) * 2 + 1
        | some (.waiting _ _ _) => (ctaBaseLen p + 1 - (programEvents s₁.history (Delivered.owner q)).length) * 2) ≤ fuel →
      ∃ cs' s', Run (launch p reach w) s₁ cs' s' ∧ s'.pending = [] ∧
        s'.pc (Delivered.owner q) = none ∧
        (∀ q' : Route p.W, s'.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount) ∧
        (∀ b, b ≠ Delivered.owner q → s'.pc b = s₁.pc b) := by
    intro fuel
    induction fuel with
    | zero =>
      intro cs₁ s₁ hrun₁ hp₁ hall₁ hle
      cases hpc : s₁.pc (Delivered.owner q) with
      | none => exact ⟨[], s₁, .nil _, hp₁, hpc, hall₁, fun _ _ => rfl⟩
      | some cur =>
        rw [hpc] at hle
        cases cur with
        | ready n => change (ctaBaseLen p + 1 - n) * 2 + 1 ≤ 0 at hle; omega
        | waiting x xs cont =>
          change (ctaBaseLen p + 1 - (programEvents s₁.history (Delivered.owner q)).length) * 2 ≤ 0 at hle
          have hpos := runPosition hrun₁ (Delivered.owner q)
          rw [hpc, plan_owner] at hpos
          obtain ⟨n, e, hget, rfl, rfl, rfl, hseen⟩ := hpos
          have hlt : n < ctaBaseLen p + 1 := by
            have := (List.getElem?_eq_some_iff.mp hget).1; rwa [ctaCode_length] at this
          have hlen : (programEvents s₁.history (Delivered.owner q)).length = n := by
            rw [hseen, List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hget).1)]
          omega
    | succ k ih =>
      intro cs₁ s₁ hrun₁ hp₁ hall₁ hle
      cases hpc : s₁.pc (Delivered.owner q) with
      | none => exact ⟨[], s₁, .nil _, hp₁, hpc, hall₁, fun _ _ => rfl⟩
      | some cur =>
        have hpos := runPosition hrun₁ (Delivered.owner q)
        rw [hpc, plan_owner] at hpos
        cases cur with
        | ready n =>
          rw [hpc] at hle
          change (ctaBaseLen p + 1 - n) * 2 + 1 ≤ k + 1 at hle
          cases hget : (plan p (Delivered.owner q))[n]? with
          | none =>
            have hst := step.segment (l := launch p reach w) (mem := s₁.mem) hpc rfl
              (by simp [launch, hostRank_owner]) (fun _ hm => by simp [launch, hostRank_owner] at hm)
              (by simp [launch, hostRank_owner])
            have hpcEnd : Function.update s₁.pc (Delivered.owner q) (((launch p reach w).program (Delivered.owner q)).next n s₁.mem).cursor =
                Function.update s₁.pc (Delivered.owner q) none := by
              simp [launch, hget, Next.cursor]
            refine ⟨[.agent (Delivered.owner q)], _, .cons hst (.nil _), hp₁, ?_, hall₁, ?_⟩
            · dsimp only; rw [hpcEnd, Function.update_self]
            · intro b hne; dsimp only; rw [hpcEnd, Function.update_of_ne hne]
          | some e =>
            have hst := step.segment (l := launch p reach w) (mem := s₁.mem) hpc rfl
              (by simp [launch, hostRank_owner]) (fun _ hm => by simp [launch, hostRank_owner] at hm)
              (by simp [launch, hostRank_owner])
            have hpcW : Function.update s₁.pc (Delivered.owner q)
                (((launch p reach w).program (Delivered.owner q)).next n s₁.mem).cursor (Delivered.owner q) =
                some (.waiting e [] (fun _ => n + 1)) := by
              simp [launch, hget, Next.cursor, Function.update_self]
            have hlenW : (programEvents (s₁.history ++ [.segment (Delivered.owner q) ∅ ∅]) (Delivered.owner q)).length = n := by
              have hseen' : programEvents (s₁.history ++ [.segment (Delivered.owner q) ∅ ∅]) (Delivered.owner q) =
                  (ctaCode p q).take n := by simpa [programEvents, List.filterMap_append] using hpos.2
              rw [hseen', List.length_take, Nat.min_eq_left hpos.1]
            obtain ⟨cs₂, s₂, hrun₂, hp₂, hdone₂, hall₂, hoth₂⟩ :=
              ih (appendRun hrun₁ (.cons hst (.nil _))) hp₁ hall₁ (by
                dsimp only; rw [hpcW]; change (ctaBaseLen p + 1 - (programEvents _ _).length) * 2 ≤ k
                simp only [launch, hostRank_owner]; rw [hlenW]; omega)
            refine ⟨.agent (Delivered.owner q) :: cs₂, s₂, .cons hst hrun₂, hp₂, hdone₂, hall₂,
              fun b hne => (hoth₂ b hne).trans (by dsimp only; exact Function.update_of_ne hne ..)⟩
        | waiting x xs cont =>
          rw [hpc] at hle
          change (ctaBaseLen p + 1 - (programEvents s₁.history (Delivered.owner q)).length) * 2 ≤ k + 1 at hle
          obtain ⟨n, e, hget, hxe, rfl, rfl, hseen⟩ := hpos
          subst hxe
          have hlen : (programEvents s₁.history (Delivered.owner q)).length = n := by
            rw [hseen, List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hget).1)]
          rw [hlen] at hle
          have hltLen : n < ctaBaseLen p + 1 := by
            have := (List.getElem?_eq_some_iff.mp hget).1; rwa [ctaCode_length] at this
          have hin : x ∈ plan p (Delivered.owner q) := by rw [plan_owner]; exact List.mem_of_getElem? hget
          have hwithin := owner_within_of_plan hin
          have hacc := accessible_of_plan hin
          have hnoInF : ∀ k' addr m', (k', addr, m') ∈ x.event.accesses → ¬ InFlight s₁.trace addr :=
            fun _ addr _ _ => not_inFlight_of_pending_nil hrun₁ hp₁ addr
          have hnoFence := not_pendingFence hrun₁ hin
          have hfire : ∀ {mem' pend' ret}
              (hf : Fire (launch p reach w) s₁.toMachine x mem' pend' ret)
              (hfl : ∀ q' : Route p.W, mem'.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount),
              ∃ cs' s', Run (launch p reach w) s₁ cs' s' ∧ s'.pending = [] ∧
                s'.pc (Delivered.owner q) = none ∧
                (∀ q' : Route p.W, s'.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount) ∧
                (∀ b, b ≠ Delivered.owner q → s'.pc b = s₁.pc b) := by
            intro mem' pend' ret hf hfl
            have grp : FireGroup (launch p reach w) (Delivered.owner q) s₁.toMachine [x]
                ⟨mem', s₁.history ++ [.issued (Delivered.owner q) x], pend'⟩ [ret] :=
              .cons hacc hnoInF hnoFence hf (.nil _)
            have hst := step.fire hpc (by simpa using hwithin) grp
            obtain ⟨csd, sd, hrund, hpd, hpcd, hflagd, _⟩ :=
              drain_pending cap width (appendRun hrun₁ (.cons hst (.nil _)))
            obtain ⟨cs₂, s₂, hrun₂, hp₂, hdone₂, hall₂, hoth₂⟩ :=
              ih (appendRun (appendRun hrun₁ (.cons hst (.nil _))) hrund) hpd
                (fun q' => (hflagd q').trans (hfl q'))
                (by rw [hpcd]; dsimp only; rw [Function.update_self]; change (ctaBaseLen p + 1 - (n + 1)) * 2 + 1 ≤ k; omega)
            refine ⟨.agent (Delivered.owner q) :: (csd ++ cs₂), s₂,
              .cons hst (appendRun hrund hrun₂), hp₂, hdone₂, hall₂,
              fun b hne => (hoth₂ b hne).trans (by rw [hpcd]; exact Function.update_of_ne hne ..)⟩
          rcases ctaEmit_cases (List.mem_of_getElem? hget) with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨hqw, rfl⟩ | rfl | rfl | rfl | rfl
          · exact hfire (.bump _ _ _ (fun _ => rfl)) hall₁
          · have hn1 : n = 1 := by
              unfold ctaCode Params.ctaCode at hget
              have hlt := (List.getElem?_eq_some_iff.mp hget).1
              cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hget hlt
              all_goals interval_cases n <;>
                simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                  Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                  ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
              all_goals rfl
            have hge : 1 ≤ Counter.value (launch p reach w).initialCount s₁.trace (Params.phaseOf q) := by
              rw [counter_value_phase hrun₁ q, hseen, hn1]; simp [ctaCode, Params.ctaCode]
            exact hfire (.wait _ _ _ _ _ _ rfl hge) hall₁
          · exact hfire (.initiate _ _ (by simp [Params.dataTx, Delivered.transfer])) hall₁
          · exact hfire (.initiate _ _ (by simp [Params.headerTx, Delivered.transfer])) hall₁
          · exact hfire (.fence _ _) hall₁
          · have hnQ : n = (if p.combine then 0 else 1) + 4 := by
              unfold ctaCode Params.ctaCode at hget
              have hlt := (List.getElem?_eq_some_iff.mp hget).1
              cases hc : p.combine <;> simp [hc, hqw] at hget hlt ⊢
              all_goals interval_cases n <;>
                simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                  Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                  ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
              all_goals rfl
            have hcomp_of_issued : ∀ (tr : Transfer), Params.issue q tr ∈ (ctaCode p q).take n →
                0 < s₁.trace.countP (fun z => decide (z.2 = Event.complete tr)) := by
              intro tr htr
              rw [← hseen] at htr
              obtain ⟨_, _, hgi⟩ := mem_history_of_mem_programEvents htr
              have htrMem : (Delivered.owner q, Event.initiate tr) ∈ s₁.trace :=
                List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hgi, rfl⟩
              have hinitPos : 0 < s₁.trace.countP (fun z => decide (z.2 = Event.initiate tr)) :=
                List.countP_pos_iff.mpr ⟨_, htrMem, by simp⟩
              have hbal := runBalance hrun₁ tr (by simp [balanced, Launch.initial, Machine.trace])
              unfold balanced at hbal; simp [hp₁] at hbal; omega
            have hge : p.putsThreshold ≤ Counter.value (launch p reach w).initialCount s₁.trace (.delivered (Delivered.owner q)) := by
              rw [counter_value_delivered hrun₁ q]
              cases hc : p.combine
              · have h1 := hcomp_of_issued (p.dataTx q) (by rw [hnQ]; simp [ctaCode, Params.ctaCode, hc])
                have h2 := hcomp_of_issued (p.headerTx q) (by rw [hnQ]; simp [ctaCode, Params.ctaCode, hc])
                simp [Params.putsThreshold, hc]; omega
              · have h1 := hcomp_of_issued (p.dataTx q) (by rw [hnQ]; simp [ctaCode, Params.ctaCode, hc])
                simp only [Params.putsThreshold, hc, ↓reduceIte, Nat.add_zero]
                omega
            exact hfire (.wait _ _ _ _ _ _ rfl hge) hall₁
          · have hn2 : n = (if p.combine then 0 else 1) + (if p.withQuiet then 1 else 0) + 5 := by
              unfold ctaCode Params.ctaCode at hget
              have hlt := (List.getElem?_eq_some_iff.mp hget).1
              cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [hc, hqw] at hget hlt ⊢
              all_goals interval_cases n <;>
                simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                  Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                  ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hget
              all_goals rfl
            have hge : 2 ≤ Counter.value (launch p reach w).initialCount s₁.trace (Params.phaseOf q) := by
              rw [counter_value_phase hrun₁ q, hseen, hn2]
              unfold ctaCode Params.ctaCode
              cases hc : p.combine <;> cases hqw : p.withQuiet <;>
                simp [Params.arrive, Params.atPhase, Params.issue, Params.fence, Params.quietWait,
                  Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
                  ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
            exact hfire (.wait _ _ _ _ _ _ rfl hge) hall₁
          · exact hfire (.bump _ _ 0 (fun h => by cases h)) (fun q' => by
              simp only [launch, bumpMem, SignalOp.apply]
              by_cases hqq : q' = q
              · subst hqq; exact w.read_same ..
              · rw [w.read_other _ _ _ _ (fun heq => hqq (by
                  have h := (GridSignals.word_eq (W := p.W)).mp heq; exact Prod.ext h.2.1 h.2.2))]
                exact hall₁ q')
          · have hread : s₁.toMachine.count? (launch p reach w).initialCount
                (.word (GridSignals.word p.bank q.2 q.1)) = some p.roundCount := by
              change (s₁.mem.cell (GridSignals.word p.bank q.2 q.1)).readAs .nat = some p.roundCount
              rw [hall₁ (q.2, q.1)]; rfl
            exact hfire (.wait _ _ _ _ _ p.roundCount hread rfl) hall₁
          · exact hfire (.bump _ _ (exitCount p s₁.history q.1)
              (fun _ => (runValues cap width hrun₁).joinWordVal hjoin0 q.1)) (fun q' => by
              simp only [launch, bumpMem, SignalOp.apply, joinBookkeeping]
              rw [w.read_other _ _ _ _ (joinWord_ne_flag q.1 p.bank q'.1 q'.2)]
              exact hall₁ q')
  obtain ⟨cs₁, s₁, hr₁, hp₁, hdone₁, hall₁, hoth₁⟩ :=
    go ((ctaBaseLen p + 1) * 2 + 1) (appendRun run hr₀) hp₀ hall₀ (by
      cases hpc_ : s₀.pc (Delivered.owner q) with
      | none => simp
      | some cur =>
        cases cur with
        | ready n => change (ctaBaseLen p + 1 - n) * 2 + 1 ≤ (ctaBaseLen p + 1) * 2 + 1; omega
        | waiting _ _ _ => change (ctaBaseLen p + 1 - _) * 2 ≤ (ctaBaseLen p + 1) * 2 + 1; omega)
  exact ⟨cs₀ ++ cs₁, s₁, appendRun hr₀ hr₁, hp₁, hdone₁, hall₁,
    fun b hne => (hoth₁ b hne).trans (hpc₀ b hne)⟩

private theorem finish_list_ctas {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hjoin0 : InitializedJoinWords p.W init)
    (qs : List (Route p.W)) {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp0 : s.pending = [])
    (hallFlags : ∀ q' : Route p.W, s.mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧
      (∀ q ∈ qs, s'.pc (Delivered.owner q) = none) ∧
      (∀ b, (∀ q ∈ qs, b ≠ Delivered.owner q) → s'.pc b = s.pc b) := by
  induction qs generalizing cs s with
  | nil => exact ⟨[], s, .nil _, hp0, (fun _ h => by cases h), fun _ _ => rfl⟩
  | cons q rest ih =>
    obtain ⟨cs₁, s₁, hr₁, hp₁, hdone₁, hall₁, hoth₁⟩ := finish_cta_from_notified cap width hjoin0 run hp0 hallFlags q
    obtain ⟨cs₂, s₂, hr₂, hp₂, hdone₂, hoth₂⟩ := ih (appendRun run hr₁) hp₁ hall₁
    refine ⟨cs₁ ++ cs₂, s₂, appendRun hr₁ hr₂, hp₂, ?_, ?_⟩
    · intro q' hq'
      rcases List.mem_cons.mp hq' with rfl | hrest
      · by_cases hm : q' ∈ rest
        · exact hdone₂ q' hm
        · rw [hoth₂ (Delivered.owner q') (fun q'' hq'' heq => hm ((Params.owner_inj heq.symm) ▸ hq''))]; exact hdone₁
      · exact hdone₂ q' hrest
    · intro b hb
      rw [hoth₂ b (fun q'' hq'' => hb q'' (List.mem_cons_of_mem q hq'')),
          hoth₁ b (hb q List.mem_cons_self)]

/-- Helper: finish host-return actor `d` (through `hostJoin`, `hostReadSegment`, and `.finish`)
once all `W` CTAs on rank `d` have finished and `pending = []`. -/
private theorem finish_host_actor {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hjoin0 : InitializedJoinWords p.W init)
    {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp0 : s.pending = []) (d : Fin p.W)
    (hctas : ∀ s' : Fin p.W, s.pc (Delivered.owner (d, s')) = none) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧
      s'.pc (hostActor d) = none ∧
      (∀ b, b ≠ hostActor d → s'.pc b = s.pc b) := by
  have go : ∀ (fuel : Nat) {cs₁ s₁},
      Run (launch p reach w) ((launch p reach w).initial init) cs₁ s₁ →
      s₁.pending = [] →
      (∀ s' : Fin p.W, s₁.pc (Delivered.owner (d, s')) = none) →
      (match s₁.pc (hostActor d) with
        | none => 0
        | some (.ready n) => (2 - n) * 2 + 1
        | some (.waiting _ _ _) => (2 - (programEvents s₁.history (hostActor d)).length) * 2) ≤ fuel →
      ∃ cs' s', Run (launch p reach w) s₁ cs' s' ∧ s'.pending = [] ∧
        s'.pc (hostActor d) = none ∧
        (∀ b, b ≠ hostActor d → s'.pc b = s₁.pc b) := by
    intro fuel
    induction fuel with
    | zero =>
      intro cs₁ s₁ hrun₁ hp₁ _ hle
      cases hpc : s₁.pc (hostActor d) with
      | none => exact ⟨[], s₁, .nil _, hp₁, hpc, fun _ _ => rfl⟩
      | some cur =>
        rw [hpc] at hle
        cases cur with
        | ready n => change (2 - n) * 2 + 1 ≤ 0 at hle; omega
        | waiting x xs cont =>
          change (2 - (programEvents s₁.history (hostActor d)).length) * 2 ≤ 0 at hle
          have hpos := runPosition hrun₁ (hostActor d)
          rw [hpc, plan_host] at hpos
          obtain ⟨n, e, hget, rfl, rfl, rfl, hseen⟩ := hpos
          have hlt : n < 1 := by
            have := (List.getElem?_eq_some_iff.mp hget).1; simpa [hostCode] using this
          have hlen : (programEvents s₁.history (hostActor d)).length = n := by
            rw [hseen, List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hget).1)]
          omega
    | succ k ih =>
      intro cs₁ s₁ hrun₁ hp₁ hctas₁ hle
      cases hpc : s₁.pc (hostActor d) with
      | none => exact ⟨[], s₁, .nil _, hp₁, hpc, fun _ _ => rfl⟩
      | some cur =>
        have hpos := runPosition hrun₁ (hostActor d)
        rw [hpc, plan_host] at hpos
        cases cur with
        | ready n =>
          rw [hpc] at hle
          have haccSeg : ∀ addr, addr ∈ (((launch p reach w).program (hostActor d)).segment n).reads s₁.mem ∪
              (((launch p reach w).program (hostActor d)).segment n).writes s₁.mem →
              AccessibleAt (launch p reach w).symm (hostActor d) addr ∧ ¬ InFlight s₁.trace addr := by
            intro addr hmem
            dsimp only [launch] at hmem
            rw [hostRank_hostActor] at hmem
            by_cases hn1 : n = 1
            · simp only [hn1, ↓reduceIte, hostReadSegment, Set.union_empty] at hmem
              refine ⟨?_, not_inFlight_of_pending_nil hrun₁ hp₁ addr⟩
              rcases hmem with ⟨s', hs'⟩ | ⟨_, s', hs'⟩
              · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs'
                obtain ⟨_, _, rfl⟩ := hs'; exact ⟨trivial, Or.inl rfl⟩
              · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs'
                obtain ⟨_, _, rfl⟩ := hs'; exact ⟨trivial, Or.inl rfl⟩
            · simp [hn1] at hmem
          have howner : (((launch p reach w).program (hostActor d)).segment n).agent = hostActor d := by
            dsimp only [launch]; rw [hostRank_hostActor]; by_cases hn1 : n = 1 <;> simp [hn1, hostReadSegment]
          have hrunSeg : (((launch p reach w).program (hostActor d)).segment n).run s₁.mem = some s₁.mem := by
            dsimp only [launch]; rw [hostRank_hostActor]; by_cases hn1 : n = 1 <;> simp [hn1, hostReadSegment]
          have hst := step.segment (l := launch p reach w) hpc rfl howner haccSeg hrunSeg
          cases hget : (plan p (hostActor d))[n]? with
          | none =>
            have hpcEnd : Function.update s₁.pc (hostActor d)
                (((launch p reach w).program (hostActor d)).next n s₁.mem).cursor =
                Function.update s₁.pc (hostActor d) none := by
              simp [launch, hget, Next.cursor]
            refine ⟨[.agent (hostActor d)], _, .cons hst (.nil _), hp₁, ?_, ?_⟩
            · dsimp only; rw [hpcEnd, Function.update_self]
            · intro b hne; dsimp only; rw [hpcEnd, Function.update_of_ne hne]
          | some e =>
            have hpcW : Function.update s₁.pc (hostActor d)
                (((launch p reach w).program (hostActor d)).next n s₁.mem).cursor (hostActor d) =
                some (.waiting e [] (fun _ => n + 1)) := by
              simp [launch, hget, Next.cursor, Function.update_self]
            have hlenW : (programEvents (s₁.history ++ [.segment (hostActor d)
                ((((launch p reach w).program (hostActor d)).segment n).reads s₁.mem)
                ((((launch p reach w).program (hostActor d)).segment n).writes s₁.mem)]) (hostActor d)).length = n := by
              have hseen' : programEvents (s₁.history ++ [.segment (hostActor d)
                  ((((launch p reach w).program (hostActor d)).segment n).reads s₁.mem)
                  ((((launch p reach w).program (hostActor d)).segment n).writes s₁.mem)]) (hostActor d) =
                  (hostCode p.W d).take n := by simpa [programEvents, List.filterMap_append] using hpos.2
              rw [hseen', List.length_take, Nat.min_eq_left hpos.1]
            obtain ⟨cs₂, s₂, hrun₂, hp₂, hdone₂, hoth₂⟩ :=
              ih (appendRun hrun₁ (.cons hst (.nil _))) hp₁
                (fun s' => by dsimp only; rw [Function.update_of_ne (Ne.symm (hostActor_ne_owner d (d, s')))]; exact hctas₁ s')
                (by
                  change (2 - n) * 2 + 1 ≤ k + 1 at hle
                  dsimp only; rw [hpcW]; change (2 - (programEvents _ _).length) * 2 ≤ k; rw [hlenW]; omega)
            refine ⟨.agent (hostActor d) :: cs₂, s₂, .cons hst hrun₂, hp₂, hdone₂,
              fun b hne => (hoth₂ b hne).trans (by dsimp only; exact Function.update_of_ne hne ..)⟩
        | waiting x xs cont =>
          rw [hpc] at hle
          change (2 - (programEvents s₁.history (hostActor d)).length) * 2 ≤ k + 1 at hle
          obtain ⟨n, e, hget, hxe, rfl, rfl, hseen⟩ := hpos
          subst hxe
          have hlen : (programEvents s₁.history (hostActor d)).length = n := by
            rw [hseen, List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp hget).1)]
          rw [hlen] at hle
          have hlt1 : n < 1 := by have := (List.getElem?_eq_some_iff.mp hget).1; simpa [hostCode] using this
          have hin : x ∈ plan p (hostActor d) := by rw [plan_host]; exact List.mem_of_getElem? hget
          have hwithin := owner_within_of_plan hin
          have hacc := accessible_of_plan hin
          have hnoInF : ∀ k' addr m', (k', addr, m') ∈ x.event.accesses → ¬ InFlight s₁.trace addr :=
            fun _ addr _ _ => not_inFlight_of_pending_nil hrun₁ hp₁ addr
          have hnoFence := not_pendingFence hrun₁ hin
          have hfire : ∀ {mem' pend' ret}
              (hf : Fire (launch p reach w) s₁.toMachine x mem' pend' ret) (hpend' : pend' = []),
              ∃ cs' s', Run (launch p reach w) s₁ cs' s' ∧ s'.pending = [] ∧
                s'.pc (hostActor d) = none ∧
                (∀ b, b ≠ hostActor d → s'.pc b = s₁.pc b) := by
            intro mem' pend' ret hf hpend'
            have grp : FireGroup (launch p reach w) (hostActor d) s₁.toMachine [x]
                ⟨mem', s₁.history ++ [.issued (hostActor d) x], pend'⟩ [ret] :=
              .cons hacc hnoInF hnoFence hf (.nil _)
            have hst := step.fire hpc (by simpa using hwithin) grp
            obtain ⟨cs₂, s₂, hrun₂, hp₂, hdone₂, hoth₂⟩ :=
              ih (appendRun hrun₁ (.cons hst (.nil _))) hpend'
                (fun s' => by dsimp only; rw [Function.update_of_ne (Ne.symm (hostActor_ne_owner d (d, s')))]; exact hctas₁ s')
                (by dsimp only; rw [Function.update_self]; change (2 - (n + 1)) * 2 + 1 ≤ k; omega)
            refine ⟨.agent (hostActor d) :: cs₂, s₂, .cons hst hrun₂, hp₂, hdone₂,
              fun b hne => (hoth₂ b hne).trans (by dsimp only; exact Function.update_of_ne hne ..)⟩
          cases hostEmit_cases (List.mem_of_getElem? hget)
          -- `hostJoin p.W d`: all `W` CTAs on rank `d` finished so `joinWord d` holds `p.W`!
          have hcta1 : ∀ s' : Fin p.W,
              (programEvents s₁.history (Delivered.owner (d, s'))).countP
                (fun e => decide (e.event = (ctaExit (d, s')).event)) = 1 := by
            intro s'
            have hposS := runPosition hrun₁ (Delivered.owner (d, s'))
            rw [hctas₁ s', plan_owner] at hposS
            rw [hposS]; unfold ctaCode Params.ctaCode
            cases hc : p.combine <;> cases hqw : p.withQuiet <;>
              simp [Params.arrive, Params.atPhase, Params.issue, Params.fence,
                Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify,
                GridSignals.waitFor, ctaExit, joinBookkeeping,
                CurrentStreamOrder.Bookkeeping.release, GridSignals.word, joinWord]
          have hsum : exitCount p s₁.history d = p.W := by
            unfold exitCount
            have hmap : ((List.finRange p.W).map fun s' =>
                (programEvents s₁.history (Delivered.owner (d, s'))).countP
                  (fun e => decide (e.event = (ctaExit (d, s')).event))) =
                (List.finRange p.W).map (fun _ => 1) :=
              List.map_congr_left (fun s' _ => hcta1 s')
            rw [hmap]; simp
          have hread : s₁.toMachine.count? (launch p reach w).initialCount (.word (joinWord d)) = some p.W := by
            have hv := (runValues cap width hrun₁).joinWordVal hjoin0 d
            rwa [hsum] at hv
          have hge : (joinParticipants p.W d).length ≤ p.W := by rw [joinParticipants_length]
          exact hfire (.wait _ _ _ _ _ p.W hread hge) hp₁
  exact go 5 run hp0 hctas (by
    cases hpc_ : s.pc (hostActor d) with
    | none => simp
    | some cur =>
      cases cur with
      | ready n => change (2 - n) * 2 + 1 ≤ 5; omega
      | waiting _ _ _ => change (2 - _) * 2 ≤ 5; omega)

private theorem finish_list_hosts {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hjoin0 : InitializedJoinWords p.W init)
    (ds : List (Fin p.W)) {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (hp0 : s.pending = [])
    (hctas : ∀ q : Route p.W, s.pc (Delivered.owner q) = none) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧ s'.pending = [] ∧
      (∀ d ∈ ds, s'.pc (hostActor d) = none) ∧
      (∀ q : Route p.W, s'.pc (Delivered.owner q) = none) ∧
      (∀ b, (∀ d ∈ ds, b ≠ hostActor d) → s'.pc b = s.pc b) := by
  induction ds generalizing cs s with
  | nil => exact ⟨[], s, .nil _, hp0, (fun _ h => by cases h), hctas, fun _ _ => rfl⟩
  | cons d rest ih =>
    obtain ⟨cs₁, s₁, hr₁, hp₁, hdone₁, hoth₁⟩ :=
      finish_host_actor cap width hjoin0 run hp0 d (fun s' => hctas (d, s'))
    have hctas₁ : ∀ q : Route p.W, s₁.pc (Delivered.owner q) = none :=
      fun q => (hoth₁ _ (Ne.symm (hostActor_ne_owner d q))).trans (hctas q)
    obtain ⟨cs₂, s₂, hr₂, hp₂, hdone₂, hctas₂, hoth₂⟩ := ih (appendRun run hr₁) hp₁ hctas₁
    refine ⟨cs₁ ++ cs₂, s₂, appendRun hr₁ hr₂, hp₂, ?_, hctas₂, ?_⟩
    · intro d' hd'
      rcases List.mem_cons.mp hd' with rfl | hrest
      · by_cases hm : d' ∈ rest
        · exact hdone₂ d' hm
        · rw [hoth₂ (hostActor d') (fun d'' hd'' heq => hm ((hostActor_inj heq.symm) ▸ hd''))]; exact hdone₁
      · exact hdone₂ d' hrest
    · intro b hb
      rw [hoth₂ b (fun d'' hd'' => hb d'' (List.mem_cons_of_mem d hd'')),
          hoth₁ b (hb d List.mem_cons_self)]

/-- Deadlock-freedom (`CanCompleteFromEveryPrefix`, signed #50): every reachable finite prefix
of the single-scheduler full-grid host-return launch extends to a `Complete` configuration across
all `W × W` CTAs and all `W` host-return observation actors (given `InitializedJoinWords`). -/
theorem can_complete_from_every_prefix (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hjoin0 : InitializedJoinWords p.W init) :
    CanCompleteFromEveryPrefix (launch p reach w) init := by
  intro cs f run
  obtain ⟨r1, f1, hrun1, hf1p, _, _, _⟩ := drain_pending cap width run
  have hrun_f1 := appendRun run hrun1
  obtain ⟨r2, f2, hrun2, hf2p, hallFlags, _, _⟩ :=
    advance_list_to_notify cap width (RoutedLaunch.grid p.W) hrun_f1 hf1p
  have hallF : ∀ q : Route p.W, f2.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount :=
    fun q => hallFlags q (RoutedLaunch.mem_grid q.1 q.2)
  have hrun_f2 := appendRun hrun_f1 hrun2
  obtain ⟨r3, f3, hrun3, hf3p, hctasDone, _⟩ :=
    finish_list_ctas cap width hjoin0 (RoutedLaunch.grid p.W) hrun_f2 hf2p hallF
  have hallC : ∀ q : Route p.W, f3.pc (Delivered.owner q) = none :=
    fun q => hctasDone q (RoutedLaunch.mem_grid q.1 q.2)
  have hrun_f3 := appendRun hrun_f2 hrun3
  obtain ⟨r4, g, hrun4, hgp, hhostsDone, hctasG, _⟩ :=
    finish_list_hosts cap width hjoin0 (List.finRange p.W) hrun_f3 hf3p hallC
  refine ⟨r1 ++ r2 ++ r3 ++ r4, g, appendRun (appendRun (appendRun hrun1 hrun2) hrun3) hrun4, ?_, by simp [hgp]⟩
  intro a
  cases hq : Params.agentRoute p.W a with
  | some q =>
    rw [Params.owner_of_agentRoute hq]; exact hctasG q
  | none =>
    cases hr : hostRank p.W a with
    | some d =>
      rw [hostActor_of_hostRank hr]; exact hhostsDone d (List.mem_finRange d)
    | none =>
      exact (unstarted_pc_none (appendRun hrun_f3 hrun4) hq hr).1

/-- Existential completion (`Completes`): with `withQuiet = true`, `FreshSignals`,
`InitializedJoinWords`, and B3(b) `same_rank_current_stream_order`, the single-scheduler
full-grid host-return launch admits a completing, data-race-free schedule across all `W × W`
routes and all `W` host-return readers (under BOTH `.ownRank` and `.global`). -/
theorem completes (p : Params) (hqw : p.withQuiet = Bool.true) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hfresh : FreshSignals p init) (hjoin0 : InitializedJoinWords p.W init)
    (stream : Fin p.W → CurrentStreamOrder.StreamId) (launchAt readAt : Fin p.W → Nat)
    (orders : ∀ d : Fin p.W,
      Assumption.same_rank_current_stream_order (joinUse p.combine d (stream d) (launchAt d) (readAt d))) :
    Completes (launch p reach w) init := by
  obtain ⟨cs, f, run, done_⟩ := can_complete_from_every_prefix p cap width reach w init hjoin0 [] _ (.nil _)
  exact ⟨cs, f, run, done_, drf p hqw cap width reach w init hfresh hjoin0 stream launchAt readAt orders cs f run⟩

/-! ### Full-grid missing-quiet NEGATIVES (`withQuiet = false`) on the EXACT SAME `launch`!

When `withQuiet = false`, for ANY active route `q = (s, d)` (payload route with `0 < layout.count s d`,
or ANY route in dispatch for its split header), the EXACT SAME full-grid host-return launch admits:
1. A reachable post-`EQ`/post-`hostJoin` configuration `mid` where rank `d`'s host-return actor is
   at `pc = 2` (ready to read), `targetTx` is STILL pending, `addr ∈ targetTx.dst` is `InFlight`,
   `mid.mem.cell addr = init.cell addr` (stale pre-delivery value!), AND `Fault (launch p reach w) mid`;
2. A 2-step extension (`deliver targetTx` then `hostReadSegment d`) to `raced` with a signed
   `DataRace` (`¬ DRF (launch p reach w) init`);
3. A completing extension `done` (`Complete done`) that STILL carries the signed `DataRace`! -/

private theorem run_history_prefix {P} {l : Launch P} {s t : Config P} {cs}
    (r : Run l s cs t) : ∃ suf, t.history = s.history ++ suf := by
  induction r with
  | nil => exact ⟨[], by simp⟩
  | cons one _ ih =>
    obtain ⟨suf, hsuf⟩ := ih
    cases one with
    | segment => exact ⟨_ :: suf, by rw [hsuf, List.append_assoc]; rfl⟩
    | fire _ _ grp => exact ⟨(_ :: _).map (.issued _) ++ suf, by rw [hsuf, fireHistory grp, List.append_assoc]⟩
    | deliver => exact ⟨_ :: suf, by rw [hsuf, List.append_assoc]; rfl⟩

private theorem drain_except {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    (target : Transfer) :
    ∃ cs' s', Run (launch p reach w) s cs' s' ∧
      (∀ o ∈ s'.pending, o.transfer = target) ∧
      (∀ o ∈ s.pending, o.transfer = target → o ∈ s'.pending) ∧
      s'.pc = s.pc := by
  have go : ∀ (n : Nat) {cs₀ s₀},
      s₀.pending.countP (fun o => decide (o.transfer ≠ target)) = n →
      Run (launch p reach w) ((launch p reach w).initial init) cs₀ s₀ →
      ∃ cs' s', Run (launch p reach w) s₀ cs' s' ∧
        (∀ o ∈ s'.pending, o.transfer = target) ∧
        (∀ o ∈ s₀.pending, o.transfer = target → o ∈ s'.pending) ∧
        s'.pc = s₀.pc := by
    intro n
    induction n with
    | zero =>
      intro _ s₀ hcnt _
      refine ⟨[], s₀, .nil _, fun o ho => ?_, fun _ ho _ => ho, rfl⟩
      have h0 := List.countP_eq_zero.mp hcnt o ho
      by_contra hne; simp [hne] at h0
    | succ k ih =>
      intro cs₀ s₀ hcnt hrun
      have hpos : 0 < s₀.pending.countP (fun o => decide (o.transfer ≠ target)) := by omega
      obtain ⟨o, hoMem, hoNe⟩ := List.countP_pos_iff.mp hpos
      have hne : o.transfer ≠ target := of_decide_eq_true hoNe
      obtain ⟨pre, post, hpend⟩ := List.mem_iff_append.mp hoMem
      obtain ⟨s₁, hstep, hp₁, hpc₁, _, _⟩ := deliver_split cap width hrun hpend
      have hcnt₁ : s₁.pending.countP (fun o => decide (o.transfer ≠ target)) = k := by
        rw [hp₁]
        rw [hpend, List.countP_append, List.countP_cons] at hcnt
        simp only [decide_eq_true hne, ↓reduceIte] at hcnt
        rw [List.countP_append]; omega
      obtain ⟨cs₂, s₂, hrun₂, hall₂, hkeep₂, hpc₂⟩ := ih hcnt₁ (appendRun hrun (.cons hstep (.nil _)))
      refine ⟨.delivery o.start :: cs₂, s₂, .cons hstep hrun₂, hall₂, fun o' ho' ht' => ?_, hpc₂.trans hpc₁⟩
      apply hkeep₂ o' _ ht'
      rw [hp₁]; rw [hpend] at ho'
      simp only [List.mem_append, List.mem_cons] at ho' ⊢
      rcases ho' with h1 | rfl | h2
      · exact Or.inl h1
      · exact (hne ht').elim
      · exact Or.inr h2
  exact go (s.pending.countP (fun o => decide (o.transfer ≠ target))) rfl run

/-- If a destination address `addr` is disjoint from every delivered transfer in `s.history` (and is
not in `"flag"`), then `s.mem.cell addr = init.cell addr` (stale pre-delivery value). -/
private theorem cell_eq_init_of_undelivered {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs s}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs s)
    {addr : Addr} (hnotFlag : addr.region ≠ "flag") (hnotJoin : addr.region ≠ "t04_host_join")
    (hundel : ∀ a t st, Occurrence.delivered a t st ∈ s.history → addr ∉ t.dst) :
    s.mem.cell addr = init.cell addr := by
  have go {u v : Config Nat} {xs} (r : Run (launch p reach w) u xs v)
      (hpre : ∃ pre, Run (launch p reach w) ((launch p reach w).initial init) pre u)
      (hu : u.mem.cell addr = init.cell addr)
      (hv : ∀ a t st, Occurrence.delivered a t st ∈ v.history → addr ∉ t.dst) :
      v.mem.cell addr = init.cell addr := by
    induction r with
    | nil => exact hu
    | @cons a b c ch cs' one rest ih =>
      obtain ⟨pre, hrun⟩ := hpre
      obtain ⟨suf, hsuf⟩ := run_history_prefix rest
      apply ih ⟨pre ++ [ch], appendRun hrun (.cons one (.nil _))⟩ _ hv
      cases one with
      | @segment actor pc seg mem _ code_ _ _ hsucc =>
        subst code_
        have hmemEq : mem = a.mem := by
          dsimp only [launch] at hsucc
          cases hr : hostRank p.W actor with
          | none => simp [hr] at hsucc; exact hsucc.symm
          | some d => rw [hr] at hsucc; by_cases hpc1 : pc = 1 <;> simp [hpc1, hostReadSegment] at hsucc <;> exact hsucc.symm
        rw [hmemEq]; exact hu
      | @fire actor x es k final vs atPC _ grp =>
        have hpos := runPosition hrun actor; rw [atPC] at hpos
        obtain ⟨_, _, hget, rfl, rfl, rfl, _⟩ := hpos
        have hin := List.mem_of_getElem? hget
        cases grp with
        | cons _ _ _ hf rest_ =>
          cases rest_
          cases hf with
          | load | fence | wait | initiate => exact hu
          | store | update | discardAdd =>
            exfalso
            unfold plan at hin
            cases hq : Params.agentRoute p.W actor with
            | none =>
              rw [hq] at hin
              cases hr : hostRank p.W actor with
              | none => simp [hr] at hin
              | some d => rw [hr] at hin; have h_ := hostEmit_cases hin; cases h_
            | some q =>
              rw [hq] at hin
              rcases ctaEmit_cases hin with h_ | h_ | h_ | ⟨_, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_ <;> cases h_
          | bump a_ b_ old_ _ =>
            cases hc : b_.counter with
            | phase _ _ | rendezvous _ | delivered _ => simpa [bumpMem, hc] using hu
            | word paddr =>
              have hreg : paddr.region = "flag" ∨ paddr.region = "t04_host_join" := by
                unfold plan at hin
                cases hq : Params.agentRoute p.W actor with
                | none =>
                  rw [hq] at hin
                  cases hr : hostRank p.W actor with
                  | none => simp [hr] at hin
                  | some d =>
                    rw [hr] at hin
                    have h_ := hostEmit_cases hin; cases h_
                | some q =>
                  rw [hq] at hin
                  rcases ctaEmit_cases hin with h_ | h_ | h_ | ⟨_, h_⟩ | h_ | ⟨_, h_⟩ | h_ | h_ | h_ | h_
                  all_goals try cases h_
                  · simp [Params.phaseOf] at hc
                  · simp at hc; subst paddr; exact Or.inl rfl
                  · simp [ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hc
                    subst paddr; exact Or.inr rfl
              have hne : addr ≠ paddr := fun heq => by
                rcases hreg with h1 | h2
                · exact hnotFlag (heq ▸ h1)
                · exact hnotJoin (heq ▸ h2)
              simp only [launch, bumpMem, hc]
              rw [w.read_other _ _ _ _ hne]; exact hu
      | @deliver pre_ post_ o b_ old_ hpend hbound _ _ _ _ _ =>
        have hnotIn : addr ∉ o.transfer.dst :=
          hv o.owner o.transfer o.start (by rw [hsuf]; simp)
        rcases (runTicketsAndDelivered hrun).1 o (by rw [hpend]; simp) with ⟨q₀, hown, htr, hval⟩ | ⟨_, q₀, hown, htr, hval⟩
        · rw [htr] at hbound; simp only [Params.dataTx, Delivered.transfer, Option.some.injEq] at hbound; subst hbound
          have hm : deliverMemory w a.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old_ =
              Delivered.copy payload p.layout p.H p.srcBase p.dstBase w a.mem q₀ := by
            rcases o with ⟨ac, tr, st, vl⟩; dsimp only at hown htr hval; subst ac; subst tr; subst vl; rfl
          change (deliverMemory w ..).cell _ = _; rw [hm]
          rw [copy_frame payload p.layout p.H p.srcBase p.dstBase w a.mem q₀ addr (fun j hj heq => hnotIn (by
            rw [htr, heq]; simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨j, hj, rfl⟩))]
          exact hu
        · rw [htr] at hbound; simp only [Params.headerTx, Delivered.transfer, Option.some.injEq] at hbound; subst hbound
          have hm : deliverMemory w a.toMachine o ⟨.delivered (Delivered.owner q₀), .add, 1, .shmem .release⟩ old_ =
              Delivered.copy headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w a.mem q₀ := by
            rcases o with ⟨ac, tr, st, vl⟩; dsimp only at hown htr hval; subst ac; subst tr; subst vl; rfl
          change (deliverMemory w ..).cell _ = _; rw [hm]
          rw [copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w a.mem q₀ addr (fun j hj heq => hnotIn (by
            rw [htr, heq]; simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨j, by simpa using hj, rfl⟩))]
          exact hu
  exact go run ⟨[], .nil _⟩ rfl hundel

/-- Core missing-quiet negative constructor on the full-grid host-return launch (`withQuiet = false`):
for ANY route `q = (s, d)` and ANY transfer `targetTx` issued by CTA `q` (either `dataTx q` or
dispatch `headerTx q`) with an address `addr ∈ targetTx.dst` (so `addr ∈ hostReadSet p d`),
constructs:
1. A reachable post-`EQ`/post-`hostJoin` configuration `mid` where `hostActor d` is ready at `pc = 2`,
   `targetTx` is still pending (`InFlight`), `mid.mem.cell addr = init.cell addr` (stale pre-delivery
   value!), and `Fault (launch p reach w) mid` holds (`¬ Safe`);
2. A 2-step extension (`deliver targetTx` then `hostReadSegment d`) to `raced` with a signed
   `DataRace` (`¬ DRF (launch p reach w) init`);
3. A completing extension `done` (`Complete done`) that STILL has `DataRace`! -/
private theorem unquiet_core_race_and_fault (p : Params) (hnoQ : p.withQuiet = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hjoin0 : InitializedJoinWords p.W init)
    (q : Route p.W) (targetTx : Transfer)
    (htx : targetTx = p.dataTx q ∨ (p.combine = Bool.false ∧ targetTx = p.headerTx q))
    (addr : Addr) (haddr : addr ∈ targetTx.dst) :
    (∃ csMid mid o,
      Run (launch p reach w) ((launch p reach w).initial init) csMid mid ∧
      mid.pc (hostActor q.2) = some (.ready 1) ∧
      Occurrence.issued (hostActor q.2) (hostJoin p.W q.2) ∈ mid.history ∧
      o ∈ mid.pending ∧ o.owner = Delivered.owner q ∧ o.transfer = targetTx ∧
      InFlight mid.trace addr ∧
      mid.mem.cell addr = init.cell addr ∧
      Fault (launch p reach w) mid ∧
      ∃ copied raced,
        step (launch p reach w) mid (.delivery o.start) copied ∧
        step (launch p reach w) copied (.agent (hostActor q.2)) raced ∧
        raced.history = mid.history ++ [.delivered (Delivered.owner q) targetTx o.start,
          .segment (hostActor q.2) (hostReadSet p q.2) ∅] ∧
        DataRace (launch p reach w) raced.history ∧
        ∃ csDone done_, Run (launch p reach w) raced csDone done_ ∧
          Complete done_ ∧ DataRace (launch p reach w) done_.history) ∧
    ¬ DRF (launch p reach w) init ∧
    ¬ Safe (launch p reach w) init := by
  -- Step A: run one CTA `r` from `ready 0` through `notify r` WITHOUT delivering any transfer!
  have run_cta_to_notify (r : Route p.W) {cs0 s0}
      (hrun0 : Run (launch p reach w) ((launch p reach w).initial init) cs0 s0)
      (hpc0 : s0.pc (Delivered.owner r) = some (.ready 0)) :
      ∃ cs1 s1, Run (launch p reach w) s0 cs1 s1 ∧
        s1.pc (Delivered.owner r) = some (.ready (ctaBaseLen p - 1)) ∧
        (∃ o ∈ s1.pending, o.owner = Delivered.owner r ∧ o.transfer = p.dataTx r) ∧
        (p.combine = Bool.false → ∃ o ∈ s1.pending, o.owner = Delivered.owner r ∧ o.transfer = p.headerTx r) ∧
        (∀ o ∈ s0.pending, o ∈ s1.pending) ∧
        (∀ b, b ≠ Delivered.owner r → s1.pc b = s0.pc b) ∧
        (s1.mem.cell (GridSignals.word p.bank r.1 r.2) = .of .nat p.roundCount) ∧
        (∀ r' : Route p.W, r' ≠ r → s1.mem.cell (GridSignals.word p.bank r'.1 r'.2) =
          s0.mem.cell (GridSignals.word p.bank r'.1 r'.2)) := by
    have step_one (n : Nat) {cs s} (hr : Run (launch p reach w) ((launch p reach w).initial init) cs s)
        (hpc : s.pc (Delivered.owner r) = some (.ready n)) (ev : Emission)
        (hget : (ctaCode p r)[n]? = some ev)
        {mem' pend' ret}
        (hf : Fire (launch p reach w)
          ({ s with
             history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
             pc := Function.update s.pc (Delivered.owner r) (some (.waiting ev [] (fun _ => n + 1))) } : Config Nat).toMachine
          ev mem' pend' ret) :
        ∃ s', Run (launch p reach w) s [.agent (Delivered.owner r), .agent (Delivered.owner r)] s' ∧
          s'.pc = Function.update s.pc (Delivered.owner r) (some (.ready (n + 1))) ∧
          s'.mem = mem' ∧ s'.pending = pend' ∧
          s'.history = s.history ++ [.segment (Delivered.owner r) ∅ ∅, .issued (Delivered.owner r) ev] := by
      have hget' : (plan p (Delivered.owner r))[n]? = some ev := by rw [plan_owner]; exact hget
      let sMid : Config Nat :=
        { s with
          history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
          pc := Function.update s.pc (Delivered.owner r) (some (.waiting ev [] (fun _ => n + 1))) }
      have hst1 : step (launch p reach w) s (.agent (Delivered.owner r)) sMid := by
        have h := step.segment (l := launch p reach w) (mem := s.mem) hpc rfl
          (by simp [launch, hostRank_owner]) (fun _ hm => by simp [launch, hostRank_owner] at hm)
          (by simp [launch, hostRank_owner])
        simpa [sMid, launch, hostRank_owner, hget', Next.cursor] using h
      have hrun1 := appendRun hr (.cons hst1 (.nil _))
      have hin : ev ∈ plan p (Delivered.owner r) := List.mem_of_getElem? hget'
      have hnoInF : ∀ k' addr' m', (k', addr', m') ∈ ev.event.accesses → ¬ InFlight sMid.trace addr' := by
        intro k' addr' m' hm
        have hcl := ctaEmit_cases (by rwa [plan_owner] at hin)
        rcases hcl with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
          Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
          ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
          Event.accesses, Bump.accesses, Params.dataTx, Params.headerTx, Delivered.transfer] at hm
        · obtain ⟨_, rfl, _⟩ := hm; exact flag_not_inFlight hrun1 rfl
        · obtain ⟨_, rfl, _⟩ := hm; exact flag_not_inFlight hrun1 rfl
        · obtain ⟨_, rfl, _⟩ := hm; exact joinWord_not_inFlight hrun1 rfl
      have grp : FireGroup (launch p reach w) (Delivered.owner r) sMid.toMachine [ev]
          ⟨mem', sMid.history ++ [.issued (Delivered.owner r) ev], pend'⟩ [ret] :=
        .cons (accessible_of_plan hin) hnoInF (not_pendingFence hrun1 hin) hf (.nil _)
      have hst2 := step.fire (l := launch p reach w) (s := sMid) (Function.update_self _ _ _)
        (by simpa using owner_within_of_plan hin) grp
      refine ⟨_, .cons hst1 (.cons hst2 (.nil _)), ?_, rfl, rfl, by simp [sMid, List.append_assoc]⟩
      funext b
      by_cases hb : b = Delivered.owner r
      · subst hb; simp [sMid, Function.update_self]
      · simp [sMid, Function.update_of_ne hb]
    have hseg_tr (s : Config Nat) (c_ : Cursor Nat) :
        ({ s with
           history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
           pc := Function.update s.pc (Delivered.owner r) (some c_) } : Config Nat).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    obtain ⟨s1, hr1, hpc1, hmem1, hpend1, hhist1⟩ := step_one 0 hrun0 hpc0 (Params.arrive r)
      (by simp [ctaCode, Params.ctaCode]) (.bump _ _ _ (fun _ => rfl))
    have hrun1 := appendRun hrun0 hr1
    have hph1 : 1 ≤ Counter.value (launch p reach w).initialCount s1.trace (Params.phaseOf r) := by
      rw [counter_value_phase hrun1 r, hhist1]
      have hmem : Params.arrive r ∈ programEvents (s0.history ++ [.segment (Delivered.owner r) ∅ ∅, .issued (Delivered.owner r) (Params.arrive r)]) (Delivered.owner r) := by
        simp [programEvents, List.filterMap_append]
      exact List.countP_pos_iff.mpr ⟨Params.arrive r, hmem, by simp⟩
    obtain ⟨s2, hr2, hpc2, hmem2, hpend2, hhist2⟩ := step_one 1 hrun1 (by rw [hpc1, Function.update_self]) (Params.atPhase r 1)
      (by simp [ctaCode, Params.ctaCode]) (.wait _ _ _ _ _ _ rfl (by change 1 ≤ Counter.value _ _ _; rw [hseg_tr]; exact hph1))
    have hrun2 := appendRun hrun1 hr2
    obtain ⟨s3, hr3, hpc3, hmem3, hpend3, hhist3⟩ := step_one 2 hrun2 (by rw [hpc2, Function.update_self]) (Params.issue r (p.dataTx r))
      (by simp [ctaCode, Params.ctaCode]) (.initiate _ _ (by simp [Params.dataTx, Delivered.transfer]))
    have hrun3 := appendRun hrun2 hr3
    cases hc : p.combine
    · obtain ⟨s4, hr4, hpc4, hmem4, hpend4, hhist4⟩ := step_one 3 hrun3 (by rw [hpc3, Function.update_self]) (Params.issue r (p.headerTx r))
        (by simp [ctaCode, Params.ctaCode, hc]) (.initiate _ _ (by simp [Params.headerTx, Delivered.transfer]))
      have hrun4 := appendRun hrun3 hr4
      obtain ⟨s5, hr5, hpc5, hmem5, hpend5, hhist5⟩ := step_one 4 hrun4 (by rw [hpc4, Function.update_self]) (Params.fence r)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.fence _ _)
      have hrun5 := appendRun hrun4 hr5
      obtain ⟨s6, hr6, hpc6, hmem6, hpend6, hhist6⟩ := step_one 5 hrun5 (by rw [hpc5, Function.update_self]) (Params.arrive r)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.bump _ _ _ (fun _ => rfl))
      have hrun6 := appendRun hrun5 hr6
      have hph2 : 2 ≤ Counter.value (launch p reach w).initialCount s6.trace (Params.phaseOf r) := by
        rw [counter_value_phase hrun6 r]
        have hpos6 := runPosition hrun6 (Delivered.owner r)
        rw [plan_owner, hpc6, Function.update_self] at hpos6
        rw [hpos6.2]; simp [ctaCode, Params.ctaCode, hc, hnoQ, Params.arrive, Params.atPhase, Params.issue, Params.fence]
      obtain ⟨s7, hr7, hpc7, hmem7, hpend7, hhist7⟩ := step_one 6 hrun6 (by rw [hpc6, Function.update_self]) (Params.atPhase r 2)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.wait _ _ _ _ _ _ rfl (by change 2 ≤ Counter.value _ _ _; rw [hseg_tr]; exact hph2))
      have hrun7 := appendRun hrun6 hr7
      obtain ⟨s8, hr8, hpc8, hmem8, hpend8, hhist8⟩ := step_one 7 hrun7 (by rw [hpc7, Function.update_self]) (p.notify r)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.bump _ _ 0 (fun h => by cases h))
      refine ⟨_, s8, appendRun (appendRun (appendRun (appendRun (appendRun (appendRun (appendRun hr1 hr2) hr3) hr4) hr5) hr6) hr7) hr8,
        ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hpc8, Function.update_self]; simp [ctaBaseLen, hc, hnoQ]
      · refine ⟨⟨Delivered.owner r, p.dataTx r, (s2.history ++ [Occurrence.segment (Delivered.owner r) ∅ ∅]).length, none⟩, ?_, rfl, rfl⟩
        rw [hpend8, hpend7, hpend6, hpend5, hpend4, hpend3]; simp [Params.dataTx, Delivered.transfer]
      · intro _
        refine ⟨⟨Delivered.owner r, p.headerTx r, (s3.history ++ [Occurrence.segment (Delivered.owner r) ∅ ∅]).length, none⟩, ?_, rfl, rfl⟩
        rw [hpend8, hpend7, hpend6, hpend5, hpend4]; simp [Params.headerTx, Delivered.transfer]
      · intro o ho; rw [hpend8, hpend7, hpend6, hpend5, hpend4, hpend3, hpend2, hpend1]; simp [ho]
      · intro b hb; rw [hpc8, Function.update_of_ne hb, hpc7, Function.update_of_ne hb,
          hpc6, Function.update_of_ne hb, hpc5, Function.update_of_ne hb,
          hpc4, Function.update_of_ne hb, hpc3, Function.update_of_ne hb,
          hpc2, Function.update_of_ne hb, hpc1, Function.update_of_ne hb]
      · rw [hmem8]; simp only [launch, bumpMem, SignalOp.apply]; exact w.read_same ..
      · intro r' hne
        rw [hmem8]; simp only [launch, bumpMem, SignalOp.apply]
        rw [w.read_other _ _ _ _ (fun heq => hne (by
          have h := (GridSignals.word_eq (W := p.W)).mp heq; exact Prod.ext h.2.1 h.2.2)),
          hmem7, hmem6, hmem5, hmem4, hmem3, hmem2, hmem1]
        simp [bumpMem, Params.phaseOf]
    · obtain ⟨s4, hr4, hpc4, hmem4, hpend4, hhist4⟩ := step_one 3 hrun3 (by rw [hpc3, Function.update_self]) (Params.fence r)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.fence _ _)
      have hrun4 := appendRun hrun3 hr4
      obtain ⟨s5, hr5, hpc5, hmem5, hpend5, hhist5⟩ := step_one 4 hrun4 (by rw [hpc4, Function.update_self]) (Params.arrive r)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.bump _ _ _ (fun _ => rfl))
      have hrun5 := appendRun hrun4 hr5
      have hph2 : 2 ≤ Counter.value (launch p reach w).initialCount s5.trace (Params.phaseOf r) := by
        rw [counter_value_phase hrun5 r]
        have hpos5 := runPosition hrun5 (Delivered.owner r)
        rw [plan_owner, hpc5, Function.update_self] at hpos5
        rw [hpos5.2]; simp [ctaCode, Params.ctaCode, hc, hnoQ, Params.arrive, Params.atPhase, Params.issue, Params.fence]
      obtain ⟨s6, hr6, hpc6, hmem6, hpend6, hhist6⟩ := step_one 5 hrun5 (by rw [hpc5, Function.update_self]) (Params.atPhase r 2)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.wait _ _ _ _ _ _ rfl (by change 2 ≤ Counter.value _ _ _; rw [hseg_tr]; exact hph2))
      have hrun6 := appendRun hrun5 hr6
      obtain ⟨s7, hr7, hpc7, hmem7, hpend7, hhist7⟩ := step_one 6 hrun6 (by rw [hpc6, Function.update_self]) (p.notify r)
        (by simp [ctaCode, Params.ctaCode, hc, hnoQ]) (.bump _ _ 0 (fun h => by cases h))
      refine ⟨_, s7, appendRun (appendRun (appendRun (appendRun (appendRun (appendRun hr1 hr2) hr3) hr4) hr5) hr6) hr7,
        ?_, ?_, (fun h => by cases h), ?_, ?_, ?_, ?_⟩
      · rw [hpc7, Function.update_self]; simp [ctaBaseLen, hc, hnoQ]
      · refine ⟨⟨Delivered.owner r, p.dataTx r, (s2.history ++ [Occurrence.segment (Delivered.owner r) ∅ ∅]).length, none⟩, ?_, rfl, rfl⟩
        rw [hpend7, hpend6, hpend5, hpend4, hpend3]; simp [Params.dataTx, Delivered.transfer]
      · intro o ho; rw [hpend7, hpend6, hpend5, hpend4, hpend3, hpend2, hpend1]; simp [ho]
      · intro b hb; rw [hpc7, Function.update_of_ne hb, hpc6, Function.update_of_ne hb,
          hpc5, Function.update_of_ne hb, hpc4, Function.update_of_ne hb,
          hpc3, Function.update_of_ne hb, hpc2, Function.update_of_ne hb,
          hpc1, Function.update_of_ne hb]
      · rw [hmem7]; simp only [launch, bumpMem, SignalOp.apply]; exact w.read_same ..
      · intro r' hne
        rw [hmem7]; simp only [launch, bumpMem, SignalOp.apply]
        rw [w.read_other _ _ _ _ (fun heq => hne (by
          have h := (GridSignals.word_eq (W := p.W)).mp heq; exact Prod.ext h.2.1 h.2.2)),
          hmem6, hmem5, hmem4, hmem3, hmem2, hmem1]
        simp [bumpMem, Params.phaseOf]
  -- Step B: run a list of distinct CTAs from `ready 0` through `notify` without delivering anything!
  have run_list_notify : ∀ (rs : List (Route p.W)), rs.Nodup →
      ∀ {cs0 s0}, Run (launch p reach w) ((launch p reach w).initial init) cs0 s0 →
      (∀ r ∈ rs, s0.pc (Delivered.owner r) = some (.ready 0)) →
      ∃ cs1 s1, Run (launch p reach w) s0 cs1 s1 ∧
        (∀ r ∈ rs, s1.pc (Delivered.owner r) = some (.ready (ctaBaseLen p - 1))) ∧
        (∀ r ∈ rs, s1.mem.cell (GridSignals.word p.bank r.1 r.2) = .of .nat p.roundCount) ∧
        (∀ r' : Route p.W, r' ∉ rs →
          s1.mem.cell (GridSignals.word p.bank r'.1 r'.2) = s0.mem.cell (GridSignals.word p.bank r'.1 r'.2)) ∧
        (∀ r ∈ rs, ∃ o ∈ s1.pending, o.owner = Delivered.owner r ∧ o.transfer = p.dataTx r) ∧
        (p.combine = Bool.false → ∀ r ∈ rs, ∃ o ∈ s1.pending, o.owner = Delivered.owner r ∧ o.transfer = p.headerTx r) ∧
        (∀ o ∈ s0.pending, o ∈ s1.pending) ∧
        (∀ b, (∀ r ∈ rs, b ≠ Delivered.owner r) → s1.pc b = s0.pc b) := by
    intro rs hnd
    induction rs with
    | nil =>
      intro _ s0 _ _
      exact ⟨[], s0, .nil _, (fun _ h => by cases h), (fun _ h => by cases h),
        fun _ _ => rfl, (fun _ h => by cases h), (fun _ _ h => by cases h), fun _ h => h, fun _ _ => rfl⟩
    | cons r rest ih =>
      rw [List.nodup_cons] at hnd
      intro cs0 s0 hrun0 hpc0
      obtain ⟨cs1, s1, hr1, hpc1, hd1, hh1, hp1, hoth1, hfl1, hflOth1⟩ :=
        run_cta_to_notify r hrun0 (hpc0 r List.mem_cons_self)
      have hpcRest : ∀ r' ∈ rest, s1.pc (Delivered.owner r') = some (.ready 0) := by
        intro r' hr'
        rw [hoth1 _ (fun h => hnd.1 ((Params.owner_inj h) ▸ hr'))]
        exact hpc0 r' (List.mem_cons_of_mem r hr')
      obtain ⟨cs2, s2, hr2, hpc2, hfl2, hflKeep2, hd2, hh2, hp2, hoth2⟩ :=
        ih hnd.2 (appendRun hrun0 hr1) hpcRest
      refine ⟨cs1 ++ cs2, s2, appendRun hr1 hr2, ?_, ?_, ?_, ?_, ?_, fun o ho => hp2 o (hp1 o ho), ?_⟩
      · intro r' hr'
        rcases List.mem_cons.mp hr' with rfl | hrest
        · rw [hoth2 (Delivered.owner r') (fun r'' hr'' heq => hnd.1 ((Params.owner_inj heq.symm) ▸ hr''))]; exact hpc1
        · exact hpc2 r' hrest
      · intro r' hr'
        rcases List.mem_cons.mp hr' with rfl | hrest
        · rw [hflKeep2 r' hnd.1]; exact hfl1
        · exact hfl2 r' hrest
      · intro r' hnot
        have hne : r' ≠ r := fun heq => hnot (heq ▸ List.mem_cons_self)
        have hnotRest : r' ∉ rest := fun hm => hnot (List.mem_cons_of_mem r hm)
        rw [hflKeep2 r' hnotRest, hflOth1 r' hne]
      · intro r' hr'
        rcases List.mem_cons.mp hr' with rfl | hrest
        · obtain ⟨o, ho, h1, h2⟩ := hd1; exact ⟨o, hp2 o ho, h1, h2⟩
        · exact hd2 r' hrest
      · intro hc r' hr'
        rcases List.mem_cons.mp hr' with rfl | hrest
        · obtain ⟨o, ho, h1, h2⟩ := hh1 hc; exact ⟨o, hp2 o ho, h1, h2⟩
        · exact hh2 hc r' hrest
      · intro b hb
        rw [hoth2 b (fun r'' hr'' => hb r'' (List.mem_cons_of_mem r hr'')),
            hoth1 b (hb r List.mem_cons_self)]
  -- Step C: finish a CTA `r` from `ready (ctaBaseLen p - 1)` through `waitFor r`, `ctaExit r`,
  -- and `.finish` WITHOUT delivering any pending transfer (preserving `"flag"` cells & `pending`).
  have finish_cta_no_deliver (r : Route p.W) {cs0 s0}
      (hrun0 : Run (launch p reach w) ((launch p reach w).initial init) cs0 s0)
      (hpc0 : s0.pc (Delivered.owner r) = some (.ready (ctaBaseLen p - 1)))
      (hflag : s0.mem.cell (GridSignals.word p.bank r.2 r.1) = .of .nat p.roundCount) :
      ∃ cs1 s1, Run (launch p reach w) s0 cs1 s1 ∧
        s1.pc (Delivered.owner r) = none ∧
        (∀ r' : Route p.W, s1.mem.cell (GridSignals.word p.bank r'.1 r'.2) =
          s0.mem.cell (GridSignals.word p.bank r'.1 r'.2)) ∧
        s1.pending = s0.pending ∧
        (∀ b, b ≠ Delivered.owner r → s1.pc b = s0.pc b) := by
    have step_ev (n : Nat) {cs s} (hr : Run (launch p reach w) ((launch p reach w).initial init) cs s)
        (hpc : s.pc (Delivered.owner r) = some (.ready n)) (ev : Emission)
        (hget : (ctaCode p r)[n]? = some ev)
        {mem' pend' ret}
        (hf : Fire (launch p reach w)
          ({ s with
             history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
             pc := Function.update s.pc (Delivered.owner r) (some (.waiting ev [] (fun _ => n + 1))) } : Config Nat).toMachine
          ev mem' pend' ret) :
        ∃ s', Run (launch p reach w) s [.agent (Delivered.owner r), .agent (Delivered.owner r)] s' ∧
          s'.pc = Function.update s.pc (Delivered.owner r) (some (.ready (n + 1))) ∧
          s'.mem = mem' ∧ s'.pending = pend' := by
      have hget' : (plan p (Delivered.owner r))[n]? = some ev := by rw [plan_owner]; exact hget
      let sMid : Config Nat :=
        { s with
          history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
          pc := Function.update s.pc (Delivered.owner r) (some (.waiting ev [] (fun _ => n + 1))) }
      have hst1 : step (launch p reach w) s (.agent (Delivered.owner r)) sMid := by
        have h := step.segment (l := launch p reach w) (mem := s.mem) hpc rfl
          (by simp [launch, hostRank_owner]) (fun _ hm => by simp [launch, hostRank_owner] at hm)
          (by simp [launch, hostRank_owner])
        simpa [sMid, launch, hostRank_owner, hget', Next.cursor] using h
      have hrun1 := appendRun hr (.cons hst1 (.nil _))
      have hin : ev ∈ plan p (Delivered.owner r) := List.mem_of_getElem? hget'
      have hnoInF : ∀ k' addr' m', (k', addr', m') ∈ ev.event.accesses → ¬ InFlight sMid.trace addr' := by
        intro k' addr' m' hm
        have hcl := ctaEmit_cases (by rwa [plan_owner] at hin)
        rcases hcl with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
        all_goals simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
          Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
          ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
          Event.accesses, Bump.accesses, Params.dataTx, Params.headerTx, Delivered.transfer] at hm
        · obtain ⟨_, rfl, _⟩ := hm; exact flag_not_inFlight hrun1 rfl
        · obtain ⟨_, rfl, _⟩ := hm; exact flag_not_inFlight hrun1 rfl
        · obtain ⟨_, rfl, _⟩ := hm; exact joinWord_not_inFlight hrun1 rfl
      have grp : FireGroup (launch p reach w) (Delivered.owner r) sMid.toMachine [ev]
          ⟨mem', sMid.history ++ [.issued (Delivered.owner r) ev], pend'⟩ [ret] :=
        .cons (accessible_of_plan hin) hnoInF (not_pendingFence hrun1 hin) hf (.nil _)
      have hst2 := step.fire (l := launch p reach w) (s := sMid) (Function.update_self _ _ _)
        (by simpa using owner_within_of_plan hin) grp
      refine ⟨_, .cons hst1 (.cons hst2 (.nil _)), ?_, rfl, rfl⟩
      funext b
      by_cases hb : b = Delivered.owner r
      · subst hb; simp [sMid, Function.update_self]
      · simp [sMid, Function.update_of_ne hb]
    have hge1 : 1 ≤ ctaBaseLen p := by unfold ctaBaseLen; cases p.combine <;> cases p.withQuiet <;> decide
    have hsub1 : ctaBaseLen p - 1 + 1 = ctaBaseLen p := by omega
    obtain ⟨s1, hr1, hpc1, hmem1, hpend1⟩ := step_ev (ctaBaseLen p - 1) hrun0 hpc0 (p.waitFor r)
      (ctaCode_get_waitFor p r)
      (.wait _ _ _ _ _ p.roundCount (by
        change (s0.mem.cell (GridSignals.word p.bank r.2 r.1)).readAs .nat = some p.roundCount
        rw [hflag]; rfl) rfl)
    have hrun1 := appendRun hrun0 hr1
    obtain ⟨s2, hr2, hpc2, hmem2, hpend2⟩ := step_ev (ctaBaseLen p) hrun1
      (by rw [hpc1, Function.update_self, hsub1]) (ctaExit r)
      (ctaCode_get_exit p r)
      (.bump _ _ (exitCount p s1.history r.1) (fun _ => (runValues cap width hrun1).joinWordVal hjoin0 r.1))
    have hgetNone : (plan p (Delivered.owner r))[ctaBaseLen p + 1]? = none := by
      rw [plan_owner, List.getElem?_eq_none_iff, ctaCode_length]
    let s3 : Config Nat :=
      { s2 with
        history := s2.history ++ [.segment (Delivered.owner r) ∅ ∅]
        pc := Function.update s2.pc (Delivered.owner r) none }
    have hst3 : step (launch p reach w) s2 (.agent (Delivered.owner r)) s3 := by
      have h := step.segment (l := launch p reach w) (mem := s2.mem) (by rw [hpc2, Function.update_self]) rfl
        (by simp [launch, hostRank_owner]) (fun _ hm => by simp [launch, hostRank_owner] at hm)
        (by simp [launch, hostRank_owner])
      simpa [s3, launch, hostRank_owner, hgetNone, Next.cursor] using h
    refine ⟨_, s3, appendRun (appendRun hr1 hr2) (.cons hst3 (.nil _)),
      by simp [s3, Function.update_self], ?_, by simp [s3, hpend2, hpend1], ?_⟩
    · intro r'
      simp only [s3, hmem2, hmem1, launch, bumpMem, joinBookkeeping, SignalOp.apply]
      exact w.read_other _ _ _ _ (joinWord_ne_flag r.1 p.bank r'.1 r'.2)
    · intro b hb
      simp only [s3]
      rw [Function.update_of_ne hb, hpc2, Function.update_of_ne hb, hpc1, Function.update_of_ne hb]
  -- Step D: finish all `W` CTAs `(q.2, s')` on destination rank `q.2` without delivering anything.
  have finish_rank_ctas : ∀ (ss : List (Fin p.W)), ss.Nodup →
      ∀ {cs0 s0}, Run (launch p reach w) ((launch p reach w).initial init) cs0 s0 →
      (∀ s' ∈ ss, s0.pc (Delivered.owner (q.2, s')) = some (.ready (ctaBaseLen p - 1))) →
      (∀ r : Route p.W, s0.mem.cell (GridSignals.word p.bank r.1 r.2) = .of .nat p.roundCount) →
      ∃ cs1 s1, Run (launch p reach w) s0 cs1 s1 ∧
        (∀ s' ∈ ss, s1.pc (Delivered.owner (q.2, s')) = none) ∧
        (∀ r : Route p.W, s1.mem.cell (GridSignals.word p.bank r.1 r.2) = .of .nat p.roundCount) ∧
        s1.pending = s0.pending ∧
        (∀ b, (∀ s' ∈ ss, b ≠ Delivered.owner (q.2, s')) → s1.pc b = s0.pc b) := by
    intro ss hnd
    induction ss with
    | nil =>
      intro _ s0 _ _ hfl0
      exact ⟨[], s0, .nil _, (fun _ h => by cases h), hfl0, rfl, fun _ _ => rfl⟩
    | cons s' rest ih =>
      rw [List.nodup_cons] at hnd
      intro cs0 s0 hrun0 hpc0 hfl0
      obtain ⟨cs1, s1, hr1, hdone1, hflKeep1, hpend1, hoth1⟩ :=
        finish_cta_no_deliver (q.2, s') hrun0 (hpc0 s' List.mem_cons_self) (hfl0 (s', q.2))
      have hpcRest : ∀ s'' ∈ rest, s1.pc (Delivered.owner (q.2, s'')) = some (.ready (ctaBaseLen p - 1)) := by
        intro s'' hs''
        rw [hoth1 _ (fun heq => hnd.1 ((Prod.mk.inj (Params.owner_inj heq)).2 ▸ hs''))]
        exact hpc0 s'' (List.mem_cons_of_mem s' hs'')
      have hfl1 : ∀ r : Route p.W, s1.mem.cell (GridSignals.word p.bank r.1 r.2) = .of .nat p.roundCount :=
        fun r => (hflKeep1 r).trans (hfl0 r)
      obtain ⟨cs2, s2, hr2, hdone2, hfl2, hpend2, hoth2⟩ :=
        ih hnd.2 (appendRun hrun0 hr1) hpcRest hfl1
      refine ⟨cs1 ++ cs2, s2, appendRun hr1 hr2, ?_, hfl2, hpend2.trans hpend1, ?_⟩
      · intro s'' hs''
        rcases List.mem_cons.mp hs'' with rfl | hrest
        · rw [hoth2 (Delivered.owner (q.2, s'')) (fun u hu heq => hnd.1 ((Prod.mk.inj (Params.owner_inj heq.symm)).2 ▸ hu))]; exact hdone1
        · exact hdone2 s'' hrest
      · intro b hb
        rw [hoth2 b (fun u hu => hb u (List.mem_cons_of_mem s' hu)),
            hoth1 b (hb s' List.mem_cons_self)]
  -- Step E: build the nodup list of all `W × W` routes and run Steps B -> D -> `hostJoin` -> `drain_except`.
  let allRoutes : List (Route p.W) :=
    (List.finRange p.W).flatMap (fun s => (List.finRange p.W).map (fun d => (s, d)))
  have hallMem : ∀ r : Route p.W, r ∈ allRoutes := by
    intro ⟨s, d⟩
    simp [allRoutes, List.mem_flatMap, List.mem_map]
  have hallNodup : allRoutes.Nodup := by
    refine List.nodup_flatMap.mpr ⟨fun s _ => (List.nodup_finRange p.W).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
    refine (List.nodup_finRange p.W).imp ?_
    intro s1 s2 hne x hx1 hx2
    simp only [List.mem_map] at hx1 hx2
    obtain ⟨_, _, rfl⟩ := hx1
    obtain ⟨_, _, hpair⟩ := hx2
    exact hne (Prod.mk.inj hpair).1.symm
  have hpcInitRoute : ∀ r ∈ allRoutes, ((launch p reach w).initial init).pc (Delivered.owner r) = some (.ready 0) := by
    intro r _
    simp [Launch.initial, launch, Params.agentRoute_owner]
  obtain ⟨cs1, s1, hrun1, hpc1, hfl1, _, hd1, hh1, _, hoth1⟩ :=
    run_list_notify allRoutes hallNodup (.nil _) hpcInitRoute
  have hpcHost1 : s1.pc (hostActor q.2) = some (.ready 0) := by
    rw [hoth1 _ (fun r _ => hostActor_ne_owner q.2 r)]
    simp [Launch.initial, launch, hostRank_hostActor]
  obtain ⟨cs2, s2, hrun2, hdone2, _, hpend2, hoth2⟩ :=
    finish_rank_ctas (List.finRange p.W) (List.nodup_finRange p.W) hrun1
      (fun s' _ => hpc1 (q.2, s') (hallMem (q.2, s')))
      (fun r => hfl1 r (hallMem r))
  have hrun02 := appendRun hrun1 hrun2
  have hpcHost2 : s2.pc (hostActor q.2) = some (.ready 0) := by
    rw [hoth2 _ (fun s' _ => hostActor_ne_owner q.2 (q.2, s'))]; exact hpcHost1
  -- Step `hostActor q.2` through `hostJoin p.W q.2` (pc = 0 -> 1), preserving `s2.pending` untouched!
  let s2a : Config Nat :=
    { s2 with
      history := s2.history ++ [.segment (hostActor q.2) ∅ ∅]
      pc := Function.update s2.pc (hostActor q.2) (some (.waiting (hostJoin p.W q.2) [] (fun _ => 1))) }
  have hst2a : step (launch p reach w) s2 (.agent (hostActor q.2)) s2a := by
    have h := step.segment (l := launch p reach w) (mem := s2.mem) hpcHost2 rfl
      (by simp [launch, hostRank_hostActor]) (fun _ hm => by simp [launch, hostRank_hostActor] at hm)
      (by simp [launch, hostRank_hostActor])
    simpa [s2a, launch, hostRank_hostActor, plan_host, hostCode, Next.cursor] using h
  have hrun2a := appendRun hrun02 (.cons hst2a (.nil _))
  have hinJoin : hostJoin p.W q.2 ∈ plan p (hostActor q.2) := by rw [plan_host]; simp [hostCode]
  have hcta1 : ∀ s' : Fin p.W,
      (programEvents s2a.history (Delivered.owner (q.2, s'))).countP
        (fun e => decide (e.event = (ctaExit (q.2, s')).event)) = 1 := by
    intro s'
    have hpcCta : s2a.pc (Delivered.owner (q.2, s')) = none := by
      have hne : Delivered.owner (q.2, s') ≠ hostActor q.2 := Ne.symm (hostActor_ne_owner q.2 (q.2, s'))
      simp only [s2a, Function.update_of_ne hne]
      exact hdone2 s' (List.mem_finRange s')
    have hposS := runPosition hrun2a (Delivered.owner (q.2, s'))
    rw [hpcCta, plan_owner] at hposS
    rw [hposS]; unfold ctaCode Params.ctaCode
    cases hc : p.combine <;> cases hqw : p.withQuiet <;>
      simp [Params.arrive, Params.atPhase, Params.issue, Params.fence,
        Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify,
        GridSignals.waitFor, ctaExit, joinBookkeeping,
        CurrentStreamOrder.Bookkeeping.release, GridSignals.word, joinWord]
  have hsumJoin : exitCount p s2a.history q.2 = p.W := by
    unfold exitCount
    have hmap : ((List.finRange p.W).map fun s' =>
        (programEvents s2a.history (Delivered.owner (q.2, s'))).countP
          (fun e => decide (e.event = (ctaExit (q.2, s')).event))) =
        (List.finRange p.W).map (fun _ => 1) :=
      List.map_congr_left (fun s' _ => hcta1 s')
    rw [hmap]; simp
  have hreadJoin : s2a.toMachine.count? (launch p reach w).initialCount (.word (joinWord q.2)) = some p.W := by
    have hv := (runValues cap width hrun2a).joinWordVal hjoin0 q.2
    rwa [hsumJoin] at hv
  have hgeJoin : (joinParticipants p.W q.2).length ≤ p.W := by rw [joinParticipants_length]
  let s3 : Config Nat :=
    { s2a with
      history := s2a.history ++ [.issued (hostActor q.2) (hostJoin p.W q.2)]
      pc := Function.update s2a.pc (hostActor q.2) (some (.ready 1)) }
  have hst3 : step (launch p reach w) s2a (.agent (hostActor q.2)) s3 := by
    have grp : FireGroup (launch p reach w) (hostActor q.2) s2a.toMachine [hostJoin p.W q.2]
        ⟨s2a.mem, s2a.history ++ [.issued (hostActor q.2) (hostJoin p.W q.2)], s2a.pending⟩ [some (.of .nat p.W)] :=
      .cons (accessible_of_plan hinJoin)
        (fun _ _ _ hm => by
          simp [hostJoin, joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hm
          obtain ⟨_, rfl, _⟩ := hm
          exact joinWord_not_inFlight hrun2a rfl)
        (not_pendingFence hrun2a hinJoin) (.wait _ _ _ _ _ p.W hreadJoin hgeJoin) (.nil _)
    have h := step.fire (l := launch p reach w) (s := s2a) (Function.update_self _ _ _)
      (by simpa using owner_within_of_plan hinJoin) grp
    simpa [s3] using h
  have hrun3 := appendRun hrun2a (.cons hst3 (.nil _))
  -- Target transfer ticket `o` is STILL in `s3.pending`!
  have ho3 : ∃ o ∈ s3.pending, o.owner = Delivered.owner q ∧ o.transfer = targetTx := by
    have hpEq : s3.pending = s1.pending := by simp [s3, s2a, hpend2]
    rw [hpEq]
    rcases htx with rfl | ⟨hc, rfl⟩
    · exact hd1 q (hallMem q)
    · exact hh1 hc q (hallMem q)
  -- Drain every OTHER pending transfer, leaving ONLY `targetTx` pending in `mid`!
  obtain ⟨csDr, mid, hrunDr, hallMid, hkeepMid, hpcMid⟩ := drain_except cap width hrun3 targetTx
  have hrunMid := appendRun hrun3 hrunDr
  obtain ⟨o, hoS3, hoOwn, hoTx⟩ := ho3
  have hoMid : o ∈ mid.pending := hkeepMid o hoS3 hoTx
  have hpcMid1 : mid.pc (hostActor q.2) = some (.ready 1) := by
    rw [hpcMid]; simp [s3, Function.update_self]
  have hjoinMid : Occurrence.issued (hostActor q.2) (hostJoin p.W q.2) ∈ mid.history := by
    obtain ⟨suf, hsuf⟩ := run_history_prefix hrunDr
    rw [hsuf]; simp [s3]
  -- `addr` is in `hostReadSet p q.2` and `addr` is `InFlight` in `mid.trace`!
  have haddrRead : addr ∈ hostReadSet p q.2 := by
    rcases htx with rfl | ⟨hc, rfl⟩
    · exact Or.inl ⟨q.1, haddr⟩
    · exact Or.inr ⟨hc, q.1, haddr⟩
  have hpendPos : 0 < mid.pending.countP (fun o' => decide (o'.transfer = targetTx)) :=
    List.countP_pos_iff.mpr ⟨o, hoMid, by simp [hoTx]⟩
  have hinFl : InFlight mid.trace addr := by
    refine ⟨targetTx, ?_, haddr⟩
    have hbal := runBalance hrunMid targetTx (by simp [balanced, Launch.initial, Machine.trace])
    unfold balanced at hbal; unfold Transfer.pending
    omega
  -- `mid.mem.cell addr = init.cell addr` (stale pre-delivery value!).
  have hnotFlag : addr.region ≠ "flag" := by
    rcases htx with rfl | ⟨_, rfl⟩
    · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr
      obtain ⟨_, _, rfl⟩ := haddr; simp [payload]
    · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr
      obtain ⟨_, _, rfl⟩ := haddr; simp [headers]
  have hnotJoin : addr.region ≠ "t04_host_join" := by
    rcases htx with rfl | ⟨_, rfl⟩
    · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr
      obtain ⟨_, _, rfl⟩ := haddr; simp [payload]
    · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr
      obtain ⟨_, _, rfl⟩ := haddr; simp [headers]
  have hstale : mid.mem.cell addr = init.cell addr := by
    apply cell_eq_init_of_undelivered hrunMid hnotFlag hnotJoin
    intro a' t' st' hdel' hmem'
    by_cases hteq : t' = targetTx
    · subst hteq
      have hcompPos : 0 < mid.trace.countP (fun z => decide (z.2 = Event.complete t')) := by
        change 0 < (mid.history.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.complete t'))
        rw [countP_trace_complete_eq]
        exact List.countP_pos_iff.mpr ⟨.delivered a' t' st', hdel', decide_eq_true rfl⟩
      have hle := complete_plus_pending_le_one hrunMid t'
      omega
    · obtain ⟨q', _, ht'⟩ := (runTicketsAndDelivered hrunMid).2 a' t' st' hdel'
      rcases htx with rfl | ⟨_, rfl⟩
      · rcases ht' with rfl | ⟨_, rfl⟩
        · simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range] at haddr hmem'
          obtain ⟨j1, hj1, rfl⟩ := haddr
          obtain ⟨j2, hj2, heq⟩ := hmem'
          have hqeq := (unique_dest payload (p.layout_wellFormed cap) width hj2 hj1 heq).1
          exact hteq (congrArg p.dataTx hqeq)
        · simp [Params.dataTx, Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr hmem'
          obtain ⟨_, _, rfl⟩ := haddr
          obtain ⟨_, _, heq⟩ := hmem'
          have hreg := congrArg Addr.region heq; simp [payload, headers] at hreg
      · rcases ht' with rfl | ⟨_, rfl⟩
        · simp [Params.dataTx, Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at haddr hmem'
          obtain ⟨_, _, rfl⟩ := haddr
          obtain ⟨_, _, heq⟩ := hmem'
          have hreg := congrArg Addr.region heq; simp [payload, headers] at hreg
        · simp [Params.headerTx, Delivered.transfer, List.mem_map, List.mem_range] at haddr hmem'
          obtain ⟨j1, hj1, rfl⟩ := haddr
          obtain ⟨j2, hj2, heq⟩ := hmem'
          have hqeq := (unique_dest headers (AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1))
            Nat.zero_lt_one (by simpa using hj2) (by simpa using hj1) heq).1
          exact hteq (congrArg p.headerTx hqeq)
  -- `Fault (launch p reach w) mid`: `hostActor q.2` at `ready 1` cannot execute `hostReadSegment` because `addr` is `InFlight`!
  have hfault : Fault (launch p reach w) mid := by
    refine Or.inl ⟨hostActor q.2, .ready 1, hpcMid1, ?_, trivial⟩
    rintro ⟨nxt, hst⟩
    cases hst with
    | segment atPC hsegEq _ hacc _ =>
      rw [hpcMid1] at atPC; cases atPC
      have hseg := hacc addr (by rw [hsegEq]; simp [launch, hostRank_hostActor, hostReadSegment, haddrRead])
      exact hseg.2 hinFl
    | fire atPC => rw [hpcMid1] at atPC; cases atPC
  -- Deliver `o` (leaving `copied.pending = []`!) and immediately step `hostActor q.2` at `pc = 1`!
  obtain ⟨pre, post, hpendSplit⟩ := List.mem_iff_append.mp hoMid
  obtain ⟨copied, hstDel, hpCopied, hpcCopied, hhistCopied, _⟩ := deliver_split cap width hrunMid hpendSplit
  have hrunCopied := appendRun hrunMid (.cons hstDel (.nil _))
  have hpNil : copied.pending = [] := by
    rw [hpCopied]
    cases hpp : pre ++ post with
    | nil => rfl
    | cons o2 rest2 =>
      exfalso
      have ho2Mem : o2 ∈ mid.pending := by
        rw [hpendSplit]
        have hm : o2 ∈ pre ++ post := by rw [hpp]; exact List.mem_cons_self
        rw [List.mem_append] at hm ⊢
        rcases hm with h1 | h2
        · exact Or.inl h1
        · exact Or.inr (List.mem_cons_of_mem o h2)
      have ho2Tx : o2.transfer = targetTx := hallMid o2 ho2Mem
      have hcnt2 : 2 ≤ mid.pending.countP (fun o' => decide (o'.transfer = targetTx)) := by
        rw [hpendSplit, List.countP_append, List.countP_cons]
        simp only [decide_eq_true hoTx, ↓reduceIte]
        have hsum : (pre ++ post).countP (fun o' => decide (o'.transfer = targetTx)) =
            pre.countP (fun o' => decide (o'.transfer = targetTx)) +
            post.countP (fun o' => decide (o'.transfer = targetTx)) := List.countP_append
        have hpos2 : 1 ≤ (pre ++ post).countP (fun o' => decide (o'.transfer = targetTx)) := by
          rw [hpp, List.countP_cons]; simp only [decide_eq_true ho2Tx, ↓reduceIte]; omega
        omega
      have hle := complete_plus_pending_le_one hrunMid targetTx
      omega
  have hpcCopied1 : copied.pc (hostActor q.2) = some (.ready 1) := by rw [hpcCopied]; exact hpcMid1
  have hgetHostNone : (plan p (hostActor q.2))[1]? = none := by rw [plan_host]; simp [hostCode]
  let raced : Config Nat :=
    { copied with
      history := copied.history ++ [.segment (hostActor q.2) (hostReadSet p q.2) ∅]
      pc := Function.update copied.pc (hostActor q.2) none }
  have hstRead : step (launch p reach w) copied (.agent (hostActor q.2)) raced := by
    have haccSeg : ∀ a' ∈ hostReadSet p q.2 ∪ ∅,
        AccessibleAt (launch p reach w).symm (hostActor q.2) a' ∧ ¬ InFlight copied.trace a' := by
      intro a' ha'
      simp only [Set.union_empty] at ha'
      refine ⟨?_, not_inFlight_of_pending_nil hrunCopied hpNil a'⟩
      rcases ha' with ⟨s', hs'⟩ | ⟨_, s', hs'⟩
      · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs'
        obtain ⟨_, _, rfl⟩ := hs'; exact ⟨trivial, Or.inl rfl⟩
      · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs'
        obtain ⟨_, _, rfl⟩ := hs'; exact ⟨trivial, Or.inl rfl⟩
    have h := step.segment (l := launch p reach w) (mem := copied.mem) hpcCopied1 rfl
      (by simp [launch, hostRank_hostActor, hostReadSegment])
      (by simpa [launch, hostRank_hostActor, hostReadSegment] using haccSeg)
      (by simp [launch, hostRank_hostActor, hostReadSegment])
    simpa [raced, launch, hostRank_hostActor, hostReadSegment, hgetHostNone, Next.cursor] using h
  have hhistRaced : raced.history = mid.history ++
      [.delivered (Delivered.owner q) targetTx o.start, .segment (hostActor q.2) (hostReadSet p q.2) ∅] := by
    simp only [raced, hhistCopied, hoOwn, hoTx, List.append_assoc]; rfl
  have hraceRaced : DataRace (launch p reach w) raced.history := by
    apply HostRace.adjacent_race (launch p reach w) raced.history addr
      (i := mid.history.length) (a := Delivered.owner q) (t := targetTx) (start := o.start)
      (b := hostActor q.2) (rs := hostReadSet p q.2) (ws := ∅) _ _ haddr haddrRead
    · rw [hhistRaced, List.getElem?_append_right (Nat.le_refl _)]; simp
    · rw [hhistRaced, List.getElem?_append_right (Nat.le_succ _)]; simp
  have hrunRaced := appendRun hrunCopied (.cons hstRead (.nil _))
  obtain ⟨csDone, done_, hrunDone, hcompDone⟩ :=
    can_complete_from_every_prefix p cap width reach w init hjoin0 _ raced hrunRaced
  have hraceDone : DataRace (launch p reach w) done_.history := by
    obtain ⟨suf, hsuf⟩ := run_history_prefix hrunDone
    have hhd : done_.history = mid.history ++
        ([.delivered (Delivered.owner q) targetTx o.start,
          .segment (hostActor q.2) (hostReadSet p q.2) ∅] ++ suf) := by
      rw [hsuf, hhistRaced, List.append_assoc]
    apply HostRace.adjacent_race (launch p reach w) done_.history addr
      (i := mid.history.length) (a := Delivered.owner q) (t := targetTx) (start := o.start)
      (b := hostActor q.2) (rs := hostReadSet p q.2) (ws := ∅) _ _ haddr haddrRead
    · rw [hhd, List.getElem?_append_right (Nat.le_refl _)]; simp
    · rw [hhd, List.getElem?_append_right (Nat.le_succ _)]; simp
  refine ⟨⟨_, mid, o, hrunMid, hpcMid1, hjoinMid, hoMid, hoOwn, hoTx, hinFl, hstale, hfault,
    copied, raced, hstDel, hstRead, hhistRaced, hraceRaced, csDone, done_, hrunDone, hcompDone, hraceDone⟩,
    ?_, ?_⟩
  · intro hdrf; exact hdrf _ raced hrunRaced hraceRaced
  · intro hsafe; exact hsafe.2.2 _ mid hrunMid hfault

/-- Full-grid missing-quiet negative on ANY active payload route `q = (s, d)` (both dispatch and
combine, arbitrary `W`, arbitrary host width `H > 0`, arbitrary `reach` `.ownRank` or `.global`):
dropping the issuer quiet (`withQuiet = false`) breaks BOTH `DRF` and `Safe` on the exact same
single-scheduler full-grid host-return launch, exposing a post-`EQ`/post-`hostJoin` `Fault` with
stale pre-delivery cell at `Delivered.dest payload ... q idx` AND a concrete `DataRace` that
persists in a `Complete` execution! -/
theorem unquiet_data_race_and_fault (p : Params) (hnoQ : p.withQuiet = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hjoin0 : InitializedJoinWords p.W init)
    (q : Route p.W) (idx : Nat) (hidx : idx < p.layout.count q.1 q.2 * p.H) :
    (∃ csMid mid o,
      Run (launch p reach w) ((launch p reach w).initial init) csMid mid ∧
      mid.pc (hostActor q.2) = some (.ready 1) ∧
      Occurrence.issued (hostActor q.2) (hostJoin p.W q.2) ∈ mid.history ∧
      o ∈ mid.pending ∧ o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧
      InFlight mid.trace (Delivered.dest payload p.layout p.H p.dstBase q idx) ∧
      mid.mem.cell (Delivered.dest payload p.layout p.H p.dstBase q idx) =
        init.cell (Delivered.dest payload p.layout p.H p.dstBase q idx) ∧
      Fault (launch p reach w) mid ∧
      ∃ copied raced,
        step (launch p reach w) mid (.delivery o.start) copied ∧
        step (launch p reach w) copied (.agent (hostActor q.2)) raced ∧
        DataRace (launch p reach w) raced.history ∧
        ∃ csDone done_, Run (launch p reach w) raced csDone done_ ∧
          Complete done_ ∧ DataRace (launch p reach w) done_.history) ∧
    ¬ DRF (launch p reach w) init ∧
    ¬ Safe (launch p reach w) init := by
  have hmem : Delivered.dest payload p.layout p.H p.dstBase q idx ∈ (p.dataTx q).dst := by
    simp [Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨idx, hidx, rfl⟩
  obtain ⟨⟨csMid, mid, o, h1, h2, h3, h4, h5, h6, h7, h8, h9, copied, raced, h10, h11, _, h12,
    csDone, done_, h13, h14, h15⟩, hndrf, hnsafe⟩ :=
    unquiet_core_race_and_fault p hnoQ cap width reach w init hjoin0 q (p.dataTx q) (Or.inl rfl) _ hmem
  exact ⟨⟨csMid, mid, o, h1, h2, h3, h4, h5, h6, h7, h8, h9, copied, raced, h10, h11, h12,
    csDone, done_, h13, h14, h15⟩, hndrf, hnsafe⟩

/-- Full-grid missing-quiet negative on ANY dispatch split-header route `q = (s, d)` (even when
`layout.count s d = 0`! Both `.ownRank` and `.global`): dropping the issuer quiet (`withQuiet = false`)
exposes a post-`EQ`/post-`hostJoin` `Fault` with stale pre-delivery header cell at
`Delivered.dest headers ... q idx` AND a signed `DataRace` persisting in a `Complete` run! -/
theorem unquiet_header_race_and_fault (p : Params) (hcomb : p.combine = Bool.false)
    (hnoQ : p.withQuiet = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (hjoin0 : InitializedJoinWords p.W init)
    (q : Route p.W) (idx : Nat) (hidx : idx < p.e + 1) :
    (∃ csMid mid o,
      Run (launch p reach w) ((launch p reach w).initial init) csMid mid ∧
      mid.pc (hostActor q.2) = some (.ready 1) ∧
      Occurrence.issued (hostActor q.2) (hostJoin p.W q.2) ∈ mid.history ∧
      o ∈ mid.pending ∧ o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧
      InFlight mid.trace (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx) ∧
      mid.mem.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx) =
        init.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx) ∧
      Fault (launch p reach w) mid ∧
      ∃ copied raced,
        step (launch p reach w) mid (.delivery o.start) copied ∧
        step (launch p reach w) copied (.agent (hostActor q.2)) raced ∧
        DataRace (launch p reach w) raced.history ∧
        ∃ csDone done_, Run (launch p reach w) raced csDone done_ ∧
          Complete done_ ∧ DataRace (launch p reach w) done_.history) ∧
    ¬ DRF (launch p reach w) init ∧
    ¬ Safe (launch p reach w) init := by
  have hmem : Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx ∈
      (p.headerTx q).dst := by
    simp [Params.headerTx, Delivered.transfer, headerLayout, List.mem_map, List.mem_range]
    exact ⟨idx, hidx, rfl⟩
  obtain ⟨⟨csMid, mid, o, h1, h2, h3, h4, h5, h6, h7, h8, h9, copied, raced, h10, h11, _, h12,
    csDone, done_, h13, h14, h15⟩, hndrf, hnsafe⟩ :=
    unquiet_core_race_and_fault p hnoQ cap width reach w init hjoin0 q (p.headerTx q) (Or.inr ⟨hcomb, rfl⟩) _ hmem
  exact ⟨⟨csMid, mid, o, h1, h2, h3, h4, h5, h6, h7, h8, h9, copied, raced, h10, h11, h12,
    csDone, done_, h13, h14, h15⟩, hndrf, hnsafe⟩

/-! ### B3(b) join-bookkeeping negative controls (`join_blocks_before_cta_exit` and `stale_join_allows_premature_host_read`) -/

/-- Negative control 1 on B3(b) join bookkeeping: starting from `InitializedJoinWords` (`joinWord d = 0`),
once `hostActor d` advances to `waiting (hostJoin p.W d)` before any CTA on rank `d` has exited,
`hostActor d` is blocked and cannot step (cannot reach `hostReadSegment` prematurely). -/
theorem join_blocks_before_cta_exit (p : Params) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hjoin0 : InitializedJoinWords p.W init) (d : Fin p.W) :
    ∃ s, Run (launch p reach w) ((launch p reach w).initial init) [.agent (hostActor d)] s ∧
      s.pc (hostActor d) = some (.waiting (hostJoin p.W d) [] (fun _ => 1)) ∧
      ¬ ∃ f', step (launch p reach w) s (.agent (hostActor d)) f' := by
  let s0 := (launch p reach w).initial init
  let s1 : Config Nat :=
    { s0 with
      history := [.segment (hostActor d) ∅ ∅]
      pc := Function.update s0.pc (hostActor d) (some (.waiting (hostJoin p.W d) [] (fun _ => 1))) }
  have hpc0 : s0.pc (hostActor d) = some (.ready 0) := by
    simp [s0, Launch.initial, launch, hostRank_hostActor]
  have hst1 : step (launch p reach w) s0 (.agent (hostActor d)) s1 := by
    have h := step.segment (l := launch p reach w) (mem := s0.mem) hpc0 rfl
      (by simp [launch, hostRank_hostActor]) (fun _ hm => by simp [launch, hostRank_hostActor] at hm)
      (by simp [launch, hostRank_hostActor])
    simpa [s1, s0, Launch.initial, launch, hostRank_hostActor, plan_host, hostCode, Next.cursor] using h
  refine ⟨s1, .cons hst1 (.nil _), by simp [s1, Function.update_self], ?_⟩
  rintro ⟨f', hst⟩
  cases hst with
  | segment atPC => simp [s1, Function.update_self] at atPC
  | fire atPC _ grp =>
    simp [s1, Function.update_self] at atPC
    obtain ⟨rfl, rfl, _⟩ := atPC
    cases grp with
    | cons _ _ _ hf _ =>
      cases hf with
      | wait _ _ _ _ _ old hread henabled =>
        change (init.cell (joinWord d)).readAs .nat = some old at hread
        rw [hjoin0 d] at hread
        cases hread
        change (joinParticipants p.W d).length ≤ 0 at henabled
        rw [joinParticipants_length] at henabled
        have := d.isLt
        omega

/-- Negative control 2 on B3(b) join bookkeeping: even with `withQuiet = true`, if the initial-zero
bookkeeping precondition is violated by a stale `(init.cell (joinWord q.2)).readAs .nat = some p.W`,
`hostActor q.2` fires `hostJoin` and executes `hostReadSegment` BEFORE any CTA on rank `q.2` even
runs, observing stale memory while CTA `q` later delivers `dataTx q`, producing a concrete signed
`DataRace`, `¬ DRF`, and `¬ Safe`. -/
theorem stale_join_allows_premature_host_read (p : Params) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (q : Route p.W) (idx : Nat) (hidx : idx < p.layout.count q.1 q.2 * p.H)
    (hstaleJoin : (init.cell (joinWord q.2)).readAs .nat = some p.W) :
    (∃ cs f,
      Run (launch p reach w) ((launch p reach w).initial init) cs f ∧
      f.pc (hostActor q.2) = none ∧
      Occurrence.segment (hostActor q.2) (hostReadSet p q.2) ∅ ∈ f.history ∧
      (∃ st, Occurrence.delivered (Delivered.owner q) (p.dataTx q) st ∈ f.history) ∧
      DataRace (launch p reach w) f.history) ∧
    ¬ DRF (launch p reach w) init ∧
    ¬ Safe (launch p reach w) init := by
  let l := launch p reach w
  let s0 := l.initial init
  have hpcH0 : s0.pc (hostActor q.2) = some (.ready 0) := by
    simp [s0, l, Launch.initial, launch, hostRank_hostActor]
  -- Step 1: hostActor q.2 runs empty segment at pc = 0 -> waiting (hostJoin)
  let s1 : Config Nat :=
    { s0 with
      history := [.segment (hostActor q.2) ∅ ∅]
      pc := Function.update s0.pc (hostActor q.2) (some (.waiting (hostJoin p.W q.2) [] (fun _ => 1))) }
  have hst1 : step l s0 (.agent (hostActor q.2)) s1 := by
    have h := step.segment (l := l) (mem := s0.mem) hpcH0 rfl
      (by simp [l, launch, hostRank_hostActor]) (fun _ hm => by simp [l, launch, hostRank_hostActor] at hm)
      (by simp [l, launch, hostRank_hostActor])
    simpa [s1, s0, l, Launch.initial, launch, hostRank_hostActor, plan_host, hostCode, Next.cursor] using h
  have hrun1 : Run l s0 [.agent (hostActor q.2)] s1 := .cons hst1 (.nil _)
  -- Step 2: hostActor q.2 fires hostJoin IMMEDIATELY using the stale `joinWord q.2 = p.W`!
  let s2 : Config Nat :=
    { s1 with
      history := s1.history ++ [.issued (hostActor q.2) (hostJoin p.W q.2)]
      pc := Function.update s1.pc (hostActor q.2) (some (.ready 1)) }
  have hinJoin : hostJoin p.W q.2 ∈ plan p (hostActor q.2) := by rw [plan_host]; simp [hostCode]
  have hst2 : step l s1 (.agent (hostActor q.2)) s2 := by
    have hread : s1.toMachine.count? l.initialCount (.word (joinWord q.2)) = some p.W := hstaleJoin
    have hge : (joinParticipants p.W q.2).length ≤ p.W := by rw [joinParticipants_length]
    have grp : FireGroup l (hostActor q.2) s1.toMachine [hostJoin p.W q.2]
        ⟨s1.mem, s1.history ++ [.issued (hostActor q.2) (hostJoin p.W q.2)], s1.pending⟩ [some (.of .nat p.W)] :=
      .cons (accessible_of_plan hinJoin)
        (fun _ addr _ _ => not_inFlight_of_pending_nil hrun1 rfl addr)
        (not_pendingFence hrun1 hinJoin) (.wait _ _ _ _ _ p.W hread hge) (.nil _)
    have h := step.fire (l := l) (s := s1) (Function.update_self _ _ _)
      (by simpa using owner_within_of_plan hinJoin) grp
    simpa [s2] using h
  have hrun2 := appendRun hrun1 (.cons hst2 (.nil _))
  -- Step 3: hostActor q.2 executes hostReadSegment at pc = 1 -> pc = none!
  let s3 : Config Nat :=
    { s2 with
      history := s2.history ++ [.segment (hostActor q.2) (hostReadSet p q.2) ∅]
      pc := Function.update s2.pc (hostActor q.2) none }
  have hst3 : step l s2 (.agent (hostActor q.2)) s3 := by
    have hpc2 : s2.pc (hostActor q.2) = some (.ready 1) := by simp [s2, Function.update_self]
    have hgetNone : (plan p (hostActor q.2))[1]? = none := by rw [plan_host]; simp [hostCode]
    have haccSeg : ∀ a' ∈ hostReadSet p q.2 ∪ ∅,
        AccessibleAt l.symm (hostActor q.2) a' ∧ ¬ InFlight s2.trace a' := by
      intro a' ha'
      simp only [Set.union_empty] at ha'
      refine ⟨?_, not_inFlight_of_pending_nil hrun2 rfl a'⟩
      rcases ha' with ⟨s', hs'⟩ | ⟨_, s', hs'⟩
      · simp [Params.dataTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs'
        obtain ⟨_, _, rfl⟩ := hs'; exact ⟨trivial, Or.inl rfl⟩
      · simp [Params.headerTx, Delivered.transfer, Delivered.dest, List.mem_map] at hs'
        obtain ⟨_, _, rfl⟩ := hs'; exact ⟨trivial, Or.inl rfl⟩
    have h := step.segment (l := l) (mem := s2.mem) hpc2 rfl
      (by simp [l, launch, hostRank_hostActor, hostReadSegment])
      (by simpa [l, launch, hostRank_hostActor, hostReadSegment] using haccSeg)
      (by simp [l, launch, hostRank_hostActor, hostReadSegment])
    simpa [s3, l, launch, hostRank_hostActor, hostReadSegment, hgetNone, Next.cursor] using h
  have hrun3 := appendRun hrun2 (.cons hst3 (.nil _))
  -- Step 4: Now CTA `q` runs `arrive`, `atPhase 1`, `issue (dataTx q)` and delivers `dataTx q`!
  have step_cta (n : Nat) {cs s} (hr : Run l s0 cs s)
      (hpc : s.pc (Delivered.owner q) = some (.ready n)) (ev : Emission)
      (hget : (ctaCode p q)[n]? = some ev)
      {mem' pend' ret}
      (hf : Fire l
        ({ s with
           history := s.history ++ [.segment (Delivered.owner q) ∅ ∅]
           pc := Function.update s.pc (Delivered.owner q) (some (.waiting ev [] (fun _ => n + 1))) } : Config Nat).toMachine
        ev mem' pend' ret) :
      ∃ s', Run l s [.agent (Delivered.owner q), .agent (Delivered.owner q)] s' ∧
        s'.pc = Function.update s.pc (Delivered.owner q) (some (.ready (n + 1))) ∧
        s'.mem = mem' ∧ s'.pending = pend' ∧
        s'.history = s.history ++ [.segment (Delivered.owner q) ∅ ∅, .issued (Delivered.owner q) ev] := by
    have hget' : (plan p (Delivered.owner q))[n]? = some ev := by rw [plan_owner]; exact hget
    let sMid : Config Nat :=
      { s with
        history := s.history ++ [.segment (Delivered.owner q) ∅ ∅]
        pc := Function.update s.pc (Delivered.owner q) (some (.waiting ev [] (fun _ => n + 1))) }
    have hstA : step l s (.agent (Delivered.owner q)) sMid := by
      have h := step.segment (l := l) (mem := s.mem) hpc rfl
        (by simp [l, launch, hostRank_owner]) (fun _ hm => by simp [l, launch, hostRank_owner] at hm)
        (by simp [l, launch, hostRank_owner])
      simpa [sMid, l, launch, hostRank_owner, hget', Next.cursor] using h
    have hrunA := appendRun hr (.cons hstA (.nil _))
    have hin : ev ∈ plan p (Delivered.owner q) := List.mem_of_getElem? hget'
    have hnoInF : ∀ k' addr' m', (k', addr', m') ∈ ev.event.accesses → ¬ InFlight sMid.trace addr' := by
      intro k' addr' m' hm
      have hcl := ctaEmit_cases (by rwa [plan_owner] at hin)
      rcases hcl with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl | rfl
      all_goals simp [Params.arrive, Params.atPhase, Params.phaseOf, Params.issue, Params.fence,
        Params.quietWait, Params.notify, Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        ctaExit, joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
        Event.accesses, Bump.accesses, Params.dataTx, Params.headerTx, Delivered.transfer] at hm
      · obtain ⟨_, rfl, _⟩ := hm; exact flag_not_inFlight hrunA rfl
      · obtain ⟨_, rfl, _⟩ := hm; exact flag_not_inFlight hrunA rfl
      · obtain ⟨_, rfl, _⟩ := hm; exact joinWord_not_inFlight hrunA rfl
    have grp : FireGroup l (Delivered.owner q) sMid.toMachine [ev]
        ⟨mem', sMid.history ++ [.issued (Delivered.owner q) ev], pend'⟩ [ret] :=
      .cons (accessible_of_plan hin) hnoInF (not_pendingFence hrunA hin) hf (.nil _)
    have hstB := step.fire (l := l) (s := sMid) (Function.update_self _ _ _)
      (by simpa using owner_within_of_plan hin) grp
    refine ⟨_, .cons hstA (.cons hstB (.nil _)), ?_, rfl, rfl, by simp [sMid, List.append_assoc]⟩
    funext b
    by_cases hb : b = Delivered.owner q
    · subst hb; simp [sMid, Function.update_self]
    · simp [sMid, Function.update_of_ne hb]
  have hpcQ3 : s3.pc (Delivered.owner q) = some (.ready 0) := by
    have hne : Delivered.owner q ≠ hostActor q.2 := Ne.symm (hostActor_ne_owner q.2 q)
    simp [s3, s2, s1, s0, l, Launch.initial, launch, Params.agentRoute_owner, Function.update_of_ne hne]
  obtain ⟨s4, hr4, hpc4, _, hpend4, hhist4⟩ := step_cta 0 hrun3 hpcQ3 (Params.arrive q)
    (by simp [ctaCode, Params.ctaCode]) (.bump _ _ _ (fun _ => rfl))
  have hrun4 := appendRun hrun3 hr4
  have hph1 : 1 ≤ Counter.value l.initialCount s4.trace (Params.phaseOf q) := by
    rw [counter_value_phase hrun4 q, hhist4]
    have hmem : Params.arrive q ∈ programEvents (s3.history ++ [.segment (Delivered.owner q) ∅ ∅, .issued (Delivered.owner q) (Params.arrive q)]) (Delivered.owner q) := by
      simp [programEvents, List.filterMap_append]
    exact List.countP_pos_iff.mpr ⟨Params.arrive q, hmem, by simp⟩
  have hseg_tr (s : Config Nat) (c_ : Cursor Nat) :
      ({ s with
         history := s.history ++ [.segment (Delivered.owner q) ∅ ∅]
         pc := Function.update s.pc (Delivered.owner q) (some c_) } : Config Nat).trace = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  obtain ⟨s5, hr5, hpc5, _, hpend5, hhist5⟩ := step_cta 1 hrun4 (by rw [hpc4, Function.update_self])
    (Params.atPhase q 1) (by simp [ctaCode, Params.ctaCode])
    (.wait _ _ _ _ _ _ rfl (by change 1 ≤ Counter.value _ _ _; rw [hseg_tr]; exact hph1))
  have hrun5 := appendRun hrun4 hr5
  obtain ⟨s6, hr6, hpc6, _, hpend6, hhist6⟩ := step_cta 2 hrun5 (by rw [hpc5, Function.update_self])
    (Params.issue q (p.dataTx q)) (by simp [ctaCode, Params.ctaCode])
    (.initiate _ _ (by simp [Params.dataTx, Delivered.transfer]))
  have hrun6 := appendRun hrun5 hr6
  let o : Outstanding := ⟨Delivered.owner q, p.dataTx q,
    (s5.history ++ [Occurrence.segment (Delivered.owner q) ∅ ∅]).length, none⟩
  have hpend6_eq : s6.pending = [o] := by
    rw [hpend6, hpend5, hpend4]
    simp [o, s3, s2, s1, s0, Launch.initial, Params.dataTx, Delivered.transfer]
  -- Deliver `o`!
  have htick : (∃ q' : Route p.W, o.owner = Delivered.owner q' ∧ o.transfer = p.dataTx q' ∧ o.values = none) ∨
      (p.combine = Bool.false ∧ ∃ q' : Route p.W, o.owner = Delivered.owner q' ∧ o.transfer = p.headerTx q' ∧ o.values = none) :=
    Or.inl ⟨q, rfl, rfl, rfl⟩
  let bComp : Bump := ⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩
  let s7 : Config Nat :=
    { s6 with
      mem := deliverMemory w s6.toMachine o bComp (Counter.value l.initialCount s6.trace (.delivered (Delivered.owner q)))
      pending := []
      history := s6.history ++ [.delivered (Delivered.owner q) (p.dataTx q) o.start] }
  have hstDel : step l s6 (.delivery o.start) s7 :=
    step.deliver (l := l) (s := s6) (pre := []) (post := []) (o := o) (b := bComp)
      (old := Counter.value l.initialCount s6.trace (.delivered (Delivered.owner q)))
      hpend6_eq (by simp [o, Params.dataTx, Delivered.transfer, bComp])
      (fun _ => by simp [Machine.count?, bComp])
      (fun _ h => by cases h) (fun _ hc => by cases hc)
      (transfer_accessible htick) (fun _ _ _ _ _ h => by cases h)
  have hrun7 := appendRun hrun6 (.cons hstDel (.nil _))
  have hhist7 : s7.history =
      [.segment (hostActor q.2) ∅ ∅,
       .issued (hostActor q.2) (hostJoin p.W q.2),
       .segment (hostActor q.2) (hostReadSet p q.2) ∅,
       .segment (Delivered.owner q) ∅ ∅,
       .issued (Delivered.owner q) (Params.arrive q),
       .segment (Delivered.owner q) ∅ ∅,
       .issued (Delivered.owner q) (Params.atPhase q 1),
       .segment (Delivered.owner q) ∅ ∅,
       .issued (Delivered.owner q) (Params.issue q (p.dataTx q)),
       .delivered (Delivered.owner q) (p.dataTx q) o.start] := by
    simp only [s7, hhist6, hhist5, hhist4, s3, s2, s1, List.cons_append, List.nil_append, List.append_assoc]
  let addr := Delivered.dest payload p.layout p.H p.dstBase q idx
  have haddrDst : addr ∈ (p.dataTx q).dst := by
    simp [addr, Params.dataTx, Delivered.transfer, List.mem_map, List.mem_range]; exact ⟨idx, hidx, rfl⟩
  have haddrRead : addr ∈ hostReadSet p q.2 := Or.inl ⟨q.1, haddrDst⟩
  have hnoHB : ¬ HB l s7.history addr 2 9 := by
    have hnoOut : ∀ {a b}, HB l s7.history addr a b → a ≠ 2 := by
      intro a b h
      induction h with
      | @single b hdir =>
        intro ha; subst ha
        obtain ⟨x, y, hx, hy, hlt, hkind⟩ := hdir
        rw [hhist7] at hx hy
        simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hx
        subst x
        rcases hkind with ⟨ag, hpx, hpy⟩ | hround | hinitDel | hsync | hcnt | hbar | hquiet
        · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst ag
          have hblt : b < 10 := by
            have := (List.getElem?_eq_some_iff.mp hy).1; simpa using this
          interval_cases b <;>
            (simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hy
             subst y
             simp [Occurrence.program?, (hostActor_ne_owner q.2 q).symm] at hpy)
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
          rw [hhist7] at hsrc; simp [Occurrence.event?] at hsrc
        · obtain ⟨_, _, hsrc, _⟩ := hinitDel
          simp [Occurrence.event?] at hsrc
        · obtain ⟨_, _, _, _, hsrc, _⟩ := hsync
          simp [Occurrence.event?] at hsrc
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hcnt
          rw [hhist7] at hsrc; simp [Occurrence.event?] at hsrc
        · obtain ⟨_, _, _, _, _, _, hsrc, _⟩ := hbar
          rw [hhist7] at hsrc; simp at hsrc
        · obtain ⟨_, _, _, _, _, _, _, _, hsrc, _⟩ := hquiet
          rw [hhist7] at hsrc; simp at hsrc
      | tail _ _ ih => exact ih
    exact fun hhb => hnoOut hhb rfl
  have hrace : DataRace l s7.history := by
    refine ⟨2, 9, .segment (hostActor q.2) (hostReadSet p q.2) ∅,
      .delivered (Delivered.owner q) (p.dataTx q) o.start, addr, .load, .store, .plain, .plain,
      by decide, by rw [hhist7]; rfl, by rw [hhist7]; rfl,
      haddrRead, ?_, by decide, by simp [Mode.AtomicFor], hnoHB⟩
    simp only [Occurrence.access, Event.accesses, Params.dataTx, Delivered.transfer,
      List.mem_append, List.mem_map, List.mem_range]
    exact Or.inl (Or.inl ⟨addr, ⟨idx, hidx, rfl⟩, rfl⟩)
  have hpcH7 : s7.pc (hostActor q.2) = none := by
    have hne : hostActor q.2 ≠ Delivered.owner q := hostActor_ne_owner q.2 q
    simp only [s7, hpc6, hpc5, hpc4, Function.update_of_ne hne, s3, Function.update_self]
  refine ⟨⟨_, s7, hrun7, hpcH7, by rw [hhist7]; simp, ⟨o.start, by rw [hhist7]; simp⟩, hrace⟩,
    fun hdrf => hdrf _ s7 hrun7 hrace,
    fun hsafe => hsafe.2.1 _ s7 hrun7 hrace⟩

/-- In every completed run of the single-scheduler full-grid host-return launch, EVERY rank `d`'s
non-empty host-return read segment (`hostReadSegment p d`, reading all delivered payload cells
and, in dispatch, all delivered split-header cells on rank `d`) actually executed in `f.history`. -/
theorem completed_host_read_executed (p : Params) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) {cs f}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f)
    (done_ : Complete f) (d : Fin p.W) :
    Occurrence.segment (hostActor d) (hostReadSet p d) ∅ ∈ f.history :=
  (segment_classified run).2.1 d (done_.1 (hostActor d))

#axiomsClean joinWord_disjoint
#axiomsClean joinUse_admitted
#axiomsClean joinBookkeeping_valid
#axiomsClean sound_launch
#axiomsClean delivery_hb_host_read
#axiomsClean drf
#axiomsClean host_join_implies_delivered
#axiomsClean no_fault
#axiomsClean safe
#axiomsClean completed_cells
#axiomsClean completed_dispatch_s7
#axiomsClean completed_combine_s7
#axiomsClean completed_roundTrip
#axiomsClean implements_all_dispatch
#axiomsClean implements_all_combine
#axiomsClean can_complete_from_every_prefix
#axiomsClean completes
#axiomsClean unquiet_data_race_and_fault
#axiomsClean unquiet_header_race_and_fault
#axiomsClean join_blocks_before_cta_exit
#axiomsClean stale_join_allows_premature_host_read
#axiomsClean completed_host_read_executed

#print_trust_assumptions sound_launch
#print_trust_assumptions delivery_hb_host_read
#print_trust_assumptions drf
#print_trust_assumptions host_join_implies_delivered
#print_trust_assumptions no_fault
#print_trust_assumptions safe
#print_trust_assumptions completed_cells
#print_trust_assumptions completed_dispatch_s7
#print_trust_assumptions completed_combine_s7
#print_trust_assumptions completed_roundTrip
#print_trust_assumptions implements_all_dispatch
#print_trust_assumptions implements_all_combine
#print_trust_assumptions can_complete_from_every_prefix
#print_trust_assumptions completes
#print_trust_assumptions unquiet_data_race_and_fault
#print_trust_assumptions unquiet_header_race_and_fault
#print_trust_assumptions join_blocks_before_cta_exit
#print_trust_assumptions stale_join_allows_premature_host_read
#print_trust_assumptions completed_host_read_executed

end
end VeriTile.Bench.T04.HostReturnGrid
