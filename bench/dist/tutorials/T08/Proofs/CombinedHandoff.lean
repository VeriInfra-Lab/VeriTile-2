import bench.dist.tutorials.T08.Proofs.MeshPublication

/-! Single combined four-actor S4 launch for Tutorial 08 (`K19` repaired producer +
repaired `RS:570` device wait + `RS:573` local copy-engine proxy on PE 0), under
owner decision Q6(a) (one call starting from cleared `counter`, `ready`, and
`mesh_stream_completion` flags). Repeated calls (the tutorial calls the kernel
120 times) are not covered; see #1274.

Closes the split-launch gap between `ProducerRun` and `MeshHandoff`:
- All four actors (`actor false`, `actor true`, `waiter`, `engine`) execute
  concurrently in one `Launch` (`CombinedHandoff.launch w`).
- Every reachable schedule maintains the exact counter/ready/stream-marker
  state invariant (`run_inv`), so `waiter` cannot fire `EQ 1` while `counter < 2`
  (`no_early_consumer` — negative check for starting reduce-scatter early).
- Assuming `Assumption.same_rank_current_stream_order MeshHandoff.use_`, every
  reachable schedule that reaches `engine`'s read has end-to-end `HB` from BOTH
  producer `128 × 256` tile stores (`storeSegment false` and `storeSegment true`)
  through `counter` (`acqRel`), `ready` (`SET 1`/`EQ 1`), and `privateWord`
  (`ADD 1`/`GE 1`) to `engine`'s read of `{payload false, payload true}`, giving
  all-schedule `DRF` (`combined_drf`), `ImplementsAll` (`combined_implements_all`),
  and `Completes` (`combined_completes`).
- Unconditionally (without any trust assumption), proves `SoundLaunch`
  (`sound_launch`), fault freedom (`combined_no_fault`), and true deadlock-freedom
  from every reachable finite prefix (`combined_can_complete_from_every_prefix`).
- Also proves the cleared-flag negative check (`stale_flag_allows_early_read`):
  starting with a stale `ready = 1` lets `waiter` and `engine` read `C[0]` and
  `C[256]` before either producer CTA runs. -/

namespace VeriTile.Bench.T08.K19Repair.CombinedHandoff
open VeriTile VeriTile.Triton VeriTile.Dist
open PublicationFootprint Scheduled MeshHandoff MeshPublication CurrentStreamOrder
noncomputable section

inductive PC where
  | tile (q : Bool)
  | publish (q : Bool) (evt : Event)
  | waitReady
  | markDone
  | waitStream
  | copyRead
  | stop
  deriving DecidableEq

/-- Compiled continuation after producer CTA `q`'s `acqRel` counter RMW. -/
def resume (q : Bool) : List (Option MemCell) → PC
  | some old :: _ => match inspect 0 (pidFor q) 0 old with
    | some (_, _, some (.bump ⟨.word a, op, amt, m⟩)) => .publish q (.bump ⟨.word a, op, amt, m⟩)
    | some (_, _, some (.bump _)) => .stop
    | some (_, _, some (.initiate _)) => .stop
    | some (_, _, some (.complete _)) => .stop
    | some (_, _, some ev) => .publish q ev
    | _ => .stop
  | _ => .stop

theorem resume_zero (q : Bool) : resume q [some (.of .nat 0)] = .stop := by
  cases q <;> simp [resume, pidFor, source_returns.1, source_returns.2.2.1]

theorem resume_one (q : Bool) : resume q [some (.of .nat 1)] = .publish q (Publication.set 0 0) := by
  cases q <;> simp [resume, pidFor, source_returns.2.1, source_returns.2.2.2.1, Publication.set]

def waitEmit : Emission := ⟨waiter, acquire, .noValue⟩
def relEmit : Emission := ⟨waiter, book.release, .noValue⟩
def acqEmit : Emission := ⟨engine, book.acquire, .noValue⟩
def readSet : Set Addr := {payload Bool.false, payload Bool.true}
def copyReadSeg : Segment := ⟨engine, some, fun _ => readSet, fun _ => ∅⟩
def idleSeg (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- Single combined 4-actor launch on PE 0: both repaired K19 producer CTAs
running their compiled `128 × 256` BF16 `outputStore` segments and `acqRel`
counter/ready continuations, together with `waiter` (`RS:570` device wait) and
`engine` (`RS:573` local copy-engine proxy reading both tiles' representatives). -/
def launch (w : CellWrites) : Launch PC where
  program a :=
    ⟨fun pc => match pc with
      | .tile q => if a = actor q then storeSegment q else idleSeg a
      | .copyRead => if a = engine then copyReadSeg else idleSeg a
      | _ => idleSeg a,
     fun pc _ => match pc with
      | .tile q =>
        if a = actor q then .emitGroup (rmw q) [] (resume q) else .finish
      | .publish q ev =>
        if a = actor q then .emitGroup ⟨actor q, ev, .noValue⟩ [] (fun _ => .stop)
        else .finish
      | .waitReady =>
        if a = waiter then .emitGroup waitEmit [] (fun _ => .markDone) else .finish
      | .markDone =>
        if a = waiter then .emitGroup relEmit [] (fun _ => .stop) else .finish
      | .waitStream =>
        if a = engine then .emitGroup acqEmit [] (fun _ => .copyRead) else .finish
      | .copyRead => .finish
      | .stop => .finish⟩
  start a :=
    if a = actor Bool.false then some (.tile Bool.false)
    else if a = actor Bool.true then some (.tile Bool.true)
    else if a = waiter then some .waitReady
    else if a = engine then some .waitStream
    else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private theorem actor_ne_not (q : Bool) : actor q ≠ actor (!q) := by cases q <;> decide
private theorem actor_ne_waiter (q : Bool) : actor q ≠ waiter := by cases q <;> decide
private theorem actor_ne_engine (q : Bool) : actor q ≠ engine := by cases q <;> decide
private theorem waiter_ne_engine : waiter ≠ engine := by decide
private theorem counter_ne_ready : Overlap.counter ≠ ready := by decide
private theorem counter_ne_marker : Overlap.counter ≠ privateWord := by decide
private theorem ready_ne_marker : ready ≠ privateWord := by decide
private theorem payload_ne_counter (q : Bool) : payload q ≠ Overlap.counter := by cases q <;> decide
private theorem payload_ne_ready (q : Bool) : payload q ≠ ready := by cases q <;> decide
private theorem payload_ne_marker (q : Bool) : payload q ≠ privateWord := by cases q <;> decide
private theorem bool_eq_not {q r : Bool} (hne : r ≠ q) : r = !q := by cases q <;> cases r <;> simp_all
private theorem actor_inj {q r : Bool} (h : actor q = actor r) : q = r := by
  cases q <;> cases r <;> first | rfl | exact (actor_ne_not _ h).elim

private theorem rmw_event (q : Bool) : (rmw q).event = update 0 0 := rfl
private theorem rmw_actor (q : Bool) : (rmw q).actor = actor q := by cases q <;> rfl

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  cases a with
  | rank _ => rfl
  | cta c => exact σ.setBlock_block c.rank c.pid
  | group c g => exact σ.setSubView_subView (.group c g)
  | thread c g t => exact σ.setSubView_subView (.thread c g t)

private theorem noopSeg_footprintSound (a : Agent) (rs : Set Addr) :
    ({ agent := a, run := some, reads := fun _ => rs, writes := fun _ => ∅ } : Segment).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by cases h; exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ _ _ hl := ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => hp.elim, hl⟩⟩

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Source correspondence: the `.tile q` transition uses the exact compiled `emission (pidFor q) 0`. -/
theorem launch_tile_next_eq_source (w : CellWrites) (q : Bool) (σ : DistState) :
    ((launch w).program (actor q)).next (.tile q) σ =
      match emission (pidFor q) 0 with
      | some src => .emitGroup src [] (resume q)
      | none => .finish := by
  simp [launch, actual_rmw]

private def SafeEvent (ev : Event) : Prop :=
  (∀ t, ev ≠ .initiate t) ∧ (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier)

private def SafePC : PC → Prop
  | .publish _ ev => SafeEvent ev
  | _ => True

private theorem resume_safe (q : Bool) (vs : List (Option MemCell)) : SafePC (resume q vs) := by
  cases vs with
  | nil => trivial
  | cons x _ =>
    cases x with
    | none => trivial
    | some old =>
      dsimp only [resume]
      cases inspect 0 (pidFor q) 0 old with
      | none => trivial
      | some p =>
        rcases p with ⟨_, _, me⟩
        cases me with
        | none => trivial
        | some ev =>
          cases ev with
          | bump b =>
            cases b with
            | mk ctr op amt m =>
              cases ctr with
              | word _ =>
                exact ⟨(fun _ h => by cases h),
                  (fun b' hb => by simp [Event.bump?] at hb; subst hb; simp [Counter.IsBarrier])⟩
              | phase _ | rendezvous _ | delivered _ => trivial
          | initiate _ | complete _ => trivial
          | _ => exact ⟨(fun _ h => by cases h), (fun b' hb => by simp [Event.bump?] at hb)⟩

private def SafeConfig (s : Config PC) : Prop :=
  s.pending = [] ∧
  (∀ a pc, s.pc a = some (.ready pc) → SafePC pc) ∧
  (∀ a e es k, s.pc a = some (.waiting e es k) →
    (∀ vs, SafePC (k vs)) ∧
    ∀ x ∈ e :: es, x.actor = a ∧ SafeEvent x.event) ∧
  ∀ occ ∈ s.history,
    (∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a ev, occ.event? = some (a, ev) → ∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier)

private theorem safeConfig_init (w : CellWrites) (s : DistState) :
    SafeConfig ((launch w).initial s) := by
  refine ⟨rfl, ?_, ?_, fun _ h => by simp [Launch.initial] at h⟩
  · intro a pc hpc
    dsimp only [Launch.initial, launch] at hpc
    split_ifs at hpc <;> cases hpc <;> trivial
  · intro a e es k hpc
    dsimp only [Launch.initial, launch] at hpc
    split_ifs at hpc <;> cases hpc

private theorem safeConfig_run {w : CellWrites} {s0 f : Config PC} {cs : Schedule}
    (h0 : SafeConfig s0) (run : Run (launch w) s0 cs f) : SafeConfig f := by
  induction run with
  | nil => exact h0
  | @cons s t u _ _ hstep _ ih =>
    apply ih
    obtain ⟨hpend, hready, hwait, hhist⟩ := h0
    cases hstep with
    | deliver hm _ _ _ _ _ _ => rw [hpend] at hm; simp at hm
    | @segment a pc seg mem' hpc _ _ _ _ =>
      have hspc := hready a pc hpc
      refine ⟨hpend, ?_, ?_, ?_⟩
      · intro a' pc' h'
        dsimp only at h'
        by_cases heq : a' = a
        · subst heq; rw [Function.update_self] at h'
          cases pc with
          | tile q | publish _ _ | waitReady | markDone | waitStream =>
            dsimp only [launch] at h'; split at h' <;> cases h'
          | copyRead | stop => cases h'
        · rw [Function.update_of_ne heq] at h'; exact hready a' pc' h'
      · intro a' e es k h'
        dsimp only at h'
        by_cases heq : a' = a
        · subst heq; rw [Function.update_self] at h'
          cases pc with
          | tile q =>
            dsimp only [launch] at h'; split at h'
            · rename_i ha; subst ha; cases h'
              refine ⟨resume_safe q, fun x hx => ?_⟩
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
              exact ⟨rfl, (fun _ h => by rw [rmw_event] at h; cases h),
                (fun b hb => by rw [rmw_event] at hb; simp [update, Event.bump?] at hb)⟩
            · cases h'
          | publish q ev =>
            dsimp only [launch] at h'; split at h'
            · rename_i ha; subst ha; cases h'
              refine ⟨fun _ => trivial, fun x hx => ?_⟩
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
              exact ⟨rfl, hspc⟩
            · cases h'
          | waitReady =>
            dsimp only [launch] at h'; split at h'
            · rename_i ha; subst ha; cases h'
              refine ⟨fun _ => trivial, fun x hx => ?_⟩
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
              exact ⟨rfl, fun _ h => by simp [waitEmit, acquire] at h, fun b hb => by simp [waitEmit, acquire, Event.bump?] at hb⟩
            · cases h'
          | markDone =>
            dsimp only [launch] at h'; split at h'
            · rename_i ha; subst ha; cases h'
              refine ⟨fun _ => trivial, fun x hx => ?_⟩
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
              exact ⟨rfl, fun _ h => by simp [relEmit, book, Bookkeeping.release] at h, fun b hb => by
                simp [relEmit, book, Bookkeeping.release, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier]⟩
            · cases h'
          | waitStream =>
            dsimp only [launch] at h'; split at h'
            · rename_i ha; subst ha; cases h'
              refine ⟨fun _ => trivial, fun x hx => ?_⟩
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
              exact ⟨rfl, fun _ h => by simp [acqEmit, book, Bookkeeping.acquire] at h, fun b hb => by simp [acqEmit, book, Bookkeeping.acquire, Event.bump?] at hb⟩
            · cases h'
          | copyRead | stop => cases h'
        · rw [Function.update_of_ne heq] at h'; exact hwait a' e es k h'
      · intro occ hm
        rcases List.mem_append.mp hm with h1 | h2
        · exact hhist occ h1
        · rw [List.mem_singleton.mp h2]
          exact ⟨fun _ hp => by simpa [Occurrence.program?, Occurrence.owner] using hp,
            fun _ _ he => by simp [Occurrence.event?] at he⟩
    | @fire a e es k fin vs hpc _ hfg =>
      obtain ⟨hkSafe, hxs⟩ := hwait a e es k hpc
      have hfgProps : ∀ {m1 m2 ems vs'}, FireGroup (launch w) a m1 ems m2 vs' →
          m1.pending = [] →
          (∀ x ∈ ems, x.actor = a ∧ SafeEvent x.event) →
          (∀ occ ∈ m1.history,
            (∀ a', occ.program? = some a' → occ.owner = a') ∧
            (∀ a' ev, occ.event? = some (a', ev) → ∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier)) →
          m2.pending = [] ∧
          ∀ occ ∈ m2.history,
            (∀ a', occ.program? = some a' → occ.owner = a') ∧
            (∀ a' ev, occ.event? = some (a', ev) → ∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) := by
        intro m1 m2 ems vs' hfg
        induction hfg with
        | nil _ => intro hp _ hm; exact ⟨hp, hm⟩
        | @cons m1 x mem' pend' v xs m2 vs' _ _ _ hfire _ ihf =>
          intro hp hxs' hm
          have hx := hxs' x (List.mem_cons_self ..)
          have hxAct : x.actor = a := hx.1
          have hxNoInit : ∀ t, x.event ≠ .initiate t := hx.2.1
          have hxNoBar : ∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier := hx.2.2
          have hStepHist : ∀ {mem'' pend''}, Fire (launch w) m1 x mem'' pend'' v →
              pend'' = [] ∧
              ∀ occ ∈ m1.history ++ [Occurrence.issued a x],
                (∀ a', occ.program? = some a' → occ.owner = a') ∧
                (∀ a' ev, occ.event? = some (a', ev) → ∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) := by
            intro mem'' pend'' hf
            have hpend'' : pend'' = [] := by
              cases hf with
              | initiate _ tr => exact (hxNoInit tr rfl).elim
              | _ => exact hp
            refine ⟨hpend'', fun occ hmem => ?_⟩
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hm occ h1
            · rw [List.mem_singleton.mp h2]
              exact ⟨fun _ hpr => by simpa [Occurrence.program?, Occurrence.owner, hxAct] using hpr,
                fun _ _ he b hb => by
                  simp [Occurrence.event?] at he; obtain ⟨_, rfl⟩ := he
                  exact hxNoBar b hb⟩
          have ⟨hp', hmid⟩ := hStepHist hfire
          exact ihf hp' (fun y hy => hxs' y (List.mem_cons_of_mem _ hy)) hmid
      have ⟨hpend', hhist'⟩ := hfgProps hfg hpend hxs hhist
      refine ⟨hpend', ?_, ?_, hhist'⟩
      · intro a' pc' h'
        dsimp only at h'
        by_cases heq : a' = a
        · subst heq; rw [Function.update_self] at h'; cases h'; exact hkSafe vs
        · rw [Function.update_of_ne heq] at h'; exact hready a' pc' h'
      · intro a' e' es' k' h'
        dsimp only at h'
        by_cases heq : a' = a
        · subst heq; rw [Function.update_self] at h'; cases h'
        · rw [Function.update_of_ne heq] at h'; exact hwait a' e' es' k' h'

/-- All seven `SoundLaunch` obligations hold unconditionally for `CombinedHandoff.launch w`. -/
theorem sound_launch (w : CellWrites) : SoundLaunch (launch w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    cases pc with
    | tile q =>
      dsimp only [launch]; split
      · rename_i h; subst h; exact Segment.ofStmts_footprintSound ⟨0, [pidFor q]⟩ [outputStore]
      · exact noopSeg_footprintSound a ∅
    | copyRead =>
      dsimp only [launch]; split
      · rename_i h; subst h; exact noopSeg_footprintSound engine readSet
      · exact noopSeg_footprintSound a ∅
    | publish _ _ | waitReady | markDone | waitStream | stop =>
      exact noopSeg_footprintSound a ∅
  pidLength a c h hcta := by
    dsimp only [launch] at h ⊢
    split_ifs at h with h1 h2 h3 h4
    · subst h1; simp [actor, Overlap.worker, Agent.cta?] at hcta; subst hcta; rfl
    · subst h2; simp [actor, Overlap.worker, Agent.cta?] at hcta; subst hcta; rfl
    · subst h3; simp [waiter, Agent.cta?] at hcta; subst hcta; rfl
    · subst h4; simp [engine, Agent.cta?] at hcta; subst hcta; rfl
    · simp at h
  groups a pc σ h es k hnext := by
    cases pc with
    | tile q =>
      dsimp only [launch] at hnext; split at hnext
      · rename_i ha; subst ha; cases hnext
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
        exact agent_within_self (actor q)
      · cases hnext
    | publish q ev =>
      dsimp only [launch] at hnext; split at hnext
      · rename_i ha; subst ha; cases hnext
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
        exact agent_within_self (actor q)
      · cases hnext
    | waitReady =>
      dsimp only [launch] at hnext; split at hnext
      · rename_i ha; subst ha; cases hnext
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
        exact agent_within_self waiter
      · cases hnext
    | markDone =>
      dsimp only [launch] at hnext; split at hnext
      · rename_i ha; subst ha; cases hnext
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
        exact agent_within_self waiter
      · cases hnext
    | waitStream =>
      dsimp only [launch] at hnext; split at hnext
      · rename_i ha; subst ha; cases hnext
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx
        exact agent_within_self engine
      · cases hnext
    | copyRead | stop => cases hnext
  nestedPath s sched f run x hx y hy a px py := by
    have hprops := (safeConfig_run (safeConfig_init w s) run).2.2.2
    have h1 := (hprops x hx).1 a px
    have h2 := (hprops y hy).1 a py
    rw [h1, h2]; exact Or.inl (agent_within_self a)
  uniqueThreadPath s sched f run x hx y hy c g t ox oy a b px py := by
    have hprops := (safeConfig_run (safeConfig_init w s) run).2.2.2
    exact ((hprops x hx).1 a px).symm.trans (ox.trans (oy.symm.trans ((hprops y hy).1 b py)))
  rosters s sched f run := by
    intro pre x post htr c hbar
    have hprops := (safeConfig_run (safeConfig_init w s) run).2.2.2
    constructor
    · intro b hb hbc
      have hxmem : x ∈ f.trace := by rw [htr]; exact List.mem_append_right _ (List.mem_cons_self ..)
      obtain ⟨occ, hocc, hsome⟩ := List.mem_filterMap.mp hxmem
      exact ((hprops occ hocc).2 x.1 x.2 hsome b hb (hbc ▸ hbar)).elim
    · intro _ _ _ _ _ hros; simp [launch] at hros

/-- Single-call cleared-flags initial state condition (owner Q6(a)). -/
structure ClearedFlags (ambient : DistState) : Prop where
  counterZero : ambient.cell Overlap.counter = .of .nat 0
  readyZero : ambient.cell ready = .of .nat 0
  markerZero : ambient.cell privateWord = .of .nat 0

private inductive ProdStage | beforeStore | parkedRmw | afterRmw | parkedSet | done deriving DecidableEq
private inductive WaitStage | beforeWait | parkedWait | afterWait | parkedRel | done deriving DecidableEq
private inductive EngStage | beforeAcq | parkedAcq | afterAcq | done deriving DecidableEq

private def WaitPC (st : WaitStage) (c : Option (Dist.Cursor PC)) : Prop :=
  match st with
  | .beforeWait => c = some (.ready .waitReady)
  | .parkedWait => c = some (.waiting waitEmit [] (fun _ => .markDone))
  | .afterWait => c = some (.ready .markDone)
  | .parkedRel => c = some (.waiting relEmit [] (fun _ => .stop))
  | .done => c = some (.ready .stop) ∨ c = none

private def EngPC (st : EngStage) (c : Option (Dist.Cursor PC)) : Prop :=
  match st with
  | .beforeAcq => c = some (.ready .waitStream)
  | .parkedAcq => c = some (.waiting acqEmit [] (fun _ => .copyRead))
  | .afterAcq => c = some (.ready .copyRead)
  | .done => c = none

private def didStore : ProdStage → Bool | .beforeStore => Bool.false | _ => Bool.true
private def didRmw : ProdStage → Bool | .beforeStore | .parkedRmw => Bool.false | _ => Bool.true
private def didWait : WaitStage → Bool | .beforeWait | .parkedWait => Bool.false | _ => Bool.true
private def didRel : WaitStage → Bool | .done => Bool.true | _ => Bool.false
private def didAcq : EngStage → Bool | .beforeAcq | .parkedAcq => Bool.false | _ => Bool.true

private inductive OccClass (occ : Occurrence) : Prop
  | emptySeg (a : Agent) (h : occ = .segment a ∅ ∅)
  | storeSeg (q : Bool) (ws : Set Addr) (h : occ = .segment (actor q) ∅ ws)
      (hws : ∀ p ∈ ws, ∃ (i : Fin 128) (j : Fin 256), p = Overlap.dataCell (i.val * 512 + (column q + j.val)))
  | rmwOcc (q : Bool) (h : occ = .issued (actor q) (rmw q))
  | setOcc (q : Bool) (h : occ = .issued (actor q) (signal q))
  | waitOcc (h : occ = .issued waiter waitEmit)
  | relOcc (h : occ = .issued waiter relEmit)
  | acqOcc (h : occ = .issued engine acqEmit)
  | readSeg (h : occ = .segment engine readSet ∅)

private theorem occ_onlyAddsTo_private {occ : Occurrence} (hc : OccClass occ) :
    occ.onlyAddsTo (.word privateWord) := by
  cases hc with
  | emptySeg _ h => subst h; intro _ _ hm; exact hm
  | readSeg h => subst h; intro _ _ hm; exact hm
  | storeSeg _ _ h hws =>
    subst h; intro q hq hm; cases hq
    obtain ⟨_, _, heq⟩ := hws privateWord hm
    have := congrArg Addr.region heq; simp [privateWord, Publication.word, Overlap.dataCell] at this
  | rmwOcc q h =>
    subst h; simp only [Occurrence.onlyAddsTo, rmw_event, update, Event.onlyAddsTo]
    intro heq; exact absurd (Counter.word.inj heq) counter_ne_marker.symm
  | setOcc q h =>
    subst h; simp only [Occurrence.onlyAddsTo, signal, Publication.set, Event.onlyAddsTo]
    intro heq; exact absurd (Counter.word.inj heq) ready_ne_marker
  | waitOcc h => subst h; trivial
  | relOcc h =>
    subst h; simp only [Occurrence.onlyAddsTo, relEmit, book, Bookkeeping.release, Event.onlyAddsTo]
    intro _; exact ⟨trivial, by decide⟩
  | acqOcc h => subst h; trivial

private structure InvState where
  stP : Bool → ProdStage
  hasPub : Option Bool
  pubFired : Bool
  stW : WaitStage
  stE : EngStage

private structure InvAt (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (st : InvState) (s : Config PC) : Prop where
  pendingEmpty : s.pending = []
  othersNone : ∀ a, a ≠ actor Bool.false → a ≠ actor Bool.true → a ≠ waiter → a ≠ engine → s.pc a = none
  pcP : ∀ q, match st.stP q with
    | .beforeStore => s.pc (actor q) = some (.ready (.tile q))
    | .parkedRmw => s.pc (actor q) = some (.waiting (rmw q) [] (resume q))
    | .afterRmw => st.hasPub = some q ∧ s.pc (actor q) = some (.ready (.publish q (Publication.set 0 0)))
    | .parkedSet => st.hasPub = some q ∧ s.pc (actor q) = some (.waiting (signal q) [] (fun _ => .stop))
    | .done => (st.hasPub = some q → st.pubFired = Bool.true) ∧ (s.pc (actor q) = some (.ready .stop) ∨ s.pc (actor q) = none)
  pcW : WaitPC st.stW (s.pc waiter)
  pcE : EngPC st.stE (s.pc engine)
  pubConsistency : match st.hasPub with
    | none => ¬ (didRmw (st.stP Bool.false) = Bool.true ∧ didRmw (st.stP Bool.true) = Bool.true) ∧ st.pubFired = Bool.false
    | some q => didRmw (st.stP q) = Bool.true ∧ didRmw (st.stP (!q)) = Bool.true ∧
        (st.pubFired = Bool.true → st.stP q = .done) ∧
        (st.pubFired = Bool.false → st.stP q = .afterRmw ∨ st.stP q = .parkedSet)
  waitNeedsPub : didWait st.stW = Bool.true → st.pubFired = Bool.true
  acqNeedsRel : didAcq st.stE = Bool.true → didRel st.stW = Bool.true
  counterVal : s.mem.cell Overlap.counter = .of .nat
    ((if didRmw (st.stP Bool.false) then 1 else 0) + (if didRmw (st.stP Bool.true) then 1 else 0))
  readyVal : s.mem.cell ready = .of .nat (if st.pubFired then 1 else 0)
  markerVal : s.mem.cell privateWord = .of .nat (if didRel st.stW then 1 else 0)
  liveBefore : ∀ q, st.stP q = .beforeStore →
    Live (s.mem.view (actor q)) q ∧ (s.mem.view (actor q)).regs .bf16 [128, 256] "c" = some (values q)
  storedVal : ∀ q, didStore (st.stP q) = Bool.true → s.mem.cell (payload q) = firstValue (values q)
  allClass : ∀ occ ∈ s.history, OccClass occ
  storeIdx : ∀ q, didStore (st.stP q) = Bool.true →
    ∃ i ws, i < s.history.length ∧ s.history[i]? = some (.segment (actor q) ∅ ws) ∧
      payload q ∈ ws ∧
      (∀ p ∈ ws, ∃ (r : Fin 128) (c : Fin 256), p = Overlap.dataCell (r.val * 512 + (column q + c.val))) ∧
      (∀ (j : Nat) ws', s.history[j]? = some (.segment (actor q) ∅ ws') → ws' ≠ ∅ → j = i)
  rmwIdx : ∀ q, didRmw (st.stP q) = Bool.true →
    ∃ i, i < s.history.length ∧ s.history[i]? = some (.issued (actor q) (rmw q)) ∧
      (∀ (si : Nat) ws, s.history[si]? = some (.segment (actor q) ∅ ws) → ws ≠ ∅ → si < i) ∧
      (∀ (j : Nat), s.history[j]? = some (.issued (actor q) (rmw q)) → j = i)
  rmwOrder : ∀ q, st.hasPub = some q →
    ∃ i1 i2, i1 < i2 ∧ i2 < s.history.length ∧
      s.history[i1]? = some (.issued (actor (!q)) (rmw (!q))) ∧
      s.history[i2]? = some (.issued (actor q) (rmw q)) ∧
      ReadsFrom s.history i1 i2 (.word Overlap.counter)
  setIdx : st.pubFired = Bool.true →
    ∃ q i, st.hasPub = some q ∧ i < s.history.length ∧
      s.history[i]? = some (.issued (actor q) (signal q)) ∧
      (∀ (j : Nat), s.history[j]? = some (.issued (actor q) (rmw q)) → j < i) ∧
      (∀ q' (j : Nat), s.history[j]? = some (.issued (actor q') (signal q')) → q' = q ∧ j = i)
  eqIdx : didWait st.stW = Bool.true →
    ∃ i, i < s.history.length ∧ s.history[i]? = some (.issued waiter waitEmit) ∧
      (∀ q (si : Nat), s.history[si]? = some (.issued (actor q) (signal q)) →
        si < i ∧ ReadsFrom s.history si i (.word ready)) ∧
      (∀ (j : Nat), s.history[j]? = some (.issued waiter waitEmit) → j = i)
  relIdx : didRel st.stW = Bool.true →
    ∃ i, i < s.history.length ∧ s.history[i]? = some (.issued waiter relEmit) ∧
      (∀ (wi : Nat), s.history[wi]? = some (.issued waiter waitEmit) → wi < i) ∧
      (∀ (j : Nat), s.history[j]? = some (.issued waiter relEmit) → j = i)
  acqIdx : didAcq st.stE = Bool.true →
    ∃ i, i < s.history.length ∧ s.history[i]? = some (.issued engine acqEmit) ∧
      (∀ (ri : Nat), s.history[ri]? = some (.issued waiter relEmit) → ri < i) ∧
      (∀ (j : Nat), s.history[j]? = some (.issued engine acqEmit) → j = i)
  readIdx : st.stE = .done →
    ∃ i, i < s.history.length ∧ s.history[i]? = some (.segment engine readSet ∅) ∧
      (∀ (ai : Nat), s.history[ai]? = some (.issued engine acqEmit) → ai < i) ∧
      (∀ (j : Nat), s.history[j]? = some (.segment engine readSet ∅) → j = i)
  noStoreBefore : ∀ q, didStore (st.stP q) = Bool.false →
    ∀ (j : Nat) ws, s.history[j]? = some (.segment (actor q) ∅ ws) → ws = ∅
  noRmwBefore : ∀ q, didRmw (st.stP q) = Bool.false → ∀ (j : Nat), s.history[j]? ≠ some (.issued (actor q) (rmw q))
  noSetBefore : st.pubFired = Bool.false → ∀ q (j : Nat), s.history[j]? ≠ some (.issued (actor q) (signal q))
  noWaitBefore : didWait st.stW = Bool.false → ∀ (j : Nat), s.history[j]? ≠ some (.issued waiter waitEmit)
  noRelBefore : didRel st.stW = Bool.false → ∀ (j : Nat), s.history[j]? ≠ some (.issued waiter relEmit)
  noAcqBefore : didAcq st.stE = Bool.false → ∀ (j : Nat), s.history[j]? ≠ some (.issued engine acqEmit)
  noReadBefore : st.stE ≠ .done → ∀ (j : Nat), s.history[j]? ≠ some (.segment engine readSet ∅)


private def Inv (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (s : Config PC) : Prop :=
  ∃ st, InvAt w ambient values st s

private abbrev initInvState : InvState :=
  ⟨fun _ => .beforeStore, none, Bool.false, .beforeWait, .beforeAcq⟩

private theorem init_inv (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient) :
    InvAt w ambient values initInvState ((launch w).initial (atStoreCut ambient values)) where
  pendingEmpty := rfl
  othersNone a h1 h2 h3 h4 := by simp [Launch.initial, launch, h1, h2, h3, h4]
  pcP q := by cases q with | «false» => simp [Launch.initial, launch] | «true» => simp [Launch.initial, launch, (by decide : actor Bool.true ≠ actor Bool.false)]
  pcW := by simp [WaitPC, Launch.initial, launch, (actor_ne_waiter Bool.false).symm, (actor_ne_waiter Bool.true).symm]
  pcE := by simp [EngPC, Launch.initial, launch, (actor_ne_engine Bool.false).symm, (actor_ne_engine Bool.true).symm, waiter_ne_engine.symm]
  pubConsistency := ⟨by simp [didRmw], rfl⟩
  waitNeedsPub h := by simp [didWait] at h
  acqNeedsRel h := by simp [didAcq] at h
  counterVal := hc.counterZero
  readyVal := hc.readyZero
  markerVal := hc.markerZero
  liveBefore q _ := cut_locals ambient values q
  storedVal q h := by simp [didStore] at h
  allClass _ h := by simp [Launch.initial] at h
  storeIdx _ h := by simp [didStore] at h
  rmwIdx _ h := by simp [didRmw] at h
  rmwOrder _ h := by cases h
  setIdx h := by cases h
  eqIdx h := by simp [didWait] at h
  relIdx h := by simp [didRel] at h
  acqIdx h := by simp [didAcq] at h
  readIdx h := by cases h
  noStoreBefore _ _ _ _ h := by simp [Launch.initial] at h
  noRmwBefore _ _ _ h := by simp [Launch.initial] at h
  noSetBefore _ _ _ h := by simp [Launch.initial] at h
  noWaitBefore _ _ h := by simp [Launch.initial] at h
  noRelBefore _ _ h := by simp [Launch.initial] at h
  noAcqBefore _ _ h := by simp [Launch.initial] at h
  noReadBefore _ _ h := by simp [Launch.initial] at h

private theorem getElem?_append_lt {α} {xs : List α} {x : α} {i : Nat} (hi : i < xs.length) :
    (xs ++ [x])[i]? = xs[i]? := List.getElem?_append_left hi

private theorem getElem?_append_eq {α} {xs : List α} {x : α} :
    (xs ++ [x])[xs.length]? = some x := by rw [List.getElem?_append_right (Nat.le_refl _)]; simp

private theorem mem_append_singleton_idx {α} {xs : List α} {x y : α} {j : Nat}
    (hj : (xs ++ [x])[j]? = some y) : (j < xs.length ∧ xs[j]? = some y) ∨ (j = xs.length ∧ y = x) := by
  by_cases hlt : j < xs.length
  · exact Or.inl ⟨hlt, by rwa [List.getElem?_append_left hlt] at hj⟩
  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
    cases hsub : j - xs.length with
    | zero => rw [hsub] at hj; simp at hj; exact Or.inr ⟨by omega, hj.symm⟩
    | succ k => rw [hsub] at hj; simp at hj

private theorem readsFrom_append {h : History} {i j : Nat} {c : Counter} {x : Occurrence}
    (hj : j < h.length) (hrf : ReadsFrom h i j c) : ReadsFrom (h ++ [x]) i j c :=
  ⟨hrf.1, fun k u hlo hhi hget =>
    hrf.2.1 k u hlo hhi (by rwa [List.getElem?_append_left (by omega)] at hget), hrf.2.2⟩

private theorem nonwrite_of_class_counter {occ : Occurrence} (hc : OccClass occ)
    (hne : ∀ q, occ ≠ .issued (actor q) (rmw q)) : ∀ k m, occ.access Overlap.counter k m → ¬ k.writes := by
  intro k m hacc hwr
  cases hc with
  | emptySeg _ h | readSeg h => subst h; cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
  | storeSeg q ws h hws =>
    subst h; cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    obtain ⟨_, _, heq⟩ := hws _ hacc
    have := congrArg Addr.region heq; simp [Overlap.counter, Publication.word, Overlap.dataCell] at this
  | rmwOcc q h => exact (hne q h).elim
  | setOcc q h =>
    subst h; simp [Occurrence.access, signal, Publication.set, Event.accesses, Bump.accesses] at hacc
    exact counter_ne_ready hacc.2.1
  | waitOcc h =>
    subst h; simp [Occurrence.access, waitEmit, acquire, Event.accesses] at hacc
    exact counter_ne_ready hacc.2.1
  | relOcc h =>
    subst h; simp [Occurrence.access, relEmit, book, Bookkeeping.release, Event.accesses, Bump.accesses] at hacc
    exact counter_ne_marker hacc.2.1
  | acqOcc h =>
    subst h; simp [Occurrence.access, acqEmit, book, Bookkeeping.acquire, Event.accesses] at hacc
    exact counter_ne_marker hacc.2.1

private theorem nonwrite_of_class_ready {occ : Occurrence} (hc : OccClass occ)
    (hne : ∀ q, occ ≠ .issued (actor q) (signal q)) : ∀ k m, occ.access ready k m → ¬ k.writes := by
  intro k m hacc hwr
  cases hc with
  | emptySeg _ h | readSeg h => subst h; cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
  | storeSeg q ws h hws =>
    subst h; cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    obtain ⟨_, _, heq⟩ := hws _ hacc
    have := congrArg Addr.region heq; simp [ready, Publication.word, Overlap.dataCell] at this
  | rmwOcc q h =>
    subst h; simp [Occurrence.access, rmw_event, update, Event.accesses] at hacc
    exact counter_ne_ready hacc.2.1.symm
  | setOcc q h => exact (hne q h).elim
  | waitOcc h =>
    subst h; simp [Occurrence.access, waitEmit, acquire, Event.accesses] at hacc
    rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
  | relOcc h =>
    subst h; simp [Occurrence.access, relEmit, book, Bookkeeping.release, Event.accesses, Bump.accesses] at hacc
    exact ready_ne_marker hacc.2.1
  | acqOcc h =>
    subst h; simp [Occurrence.access, acqEmit, book, Bookkeeping.acquire, Event.accesses] at hacc
    exact ready_ne_marker hacc.2.1

private theorem carry_live {s t : DistState} {q : Bool} {vals : Tile .bf16 [128, 256]}
    (hSame : DistState.SameLocal (actor q) s t)
    (hLive : Live (s.view (actor q)) q ∧ (s.view (actor q)).regs .bf16 [128, 256] "c" = some vals) :
    Live (t.view (actor q)) q ∧ (t.view (actor q)).regs .bf16 [128, 256] "c" = some vals := by
  have hregs : (s.view (actor q)).regs = (t.view (actor q)).regs := by
    unfold DistState.SameLocal at hSame
    have projected := congrArg BlockState.regs hSame
    exact projected
  exact ⟨⟨hregs ▸ hLive.1.desc, hregs ▸ hLive.1.row, hregs ▸ hLive.1.col⟩, hregs ▸ hLive.2⟩

private theorem store_outside {q : Bool} {σ : DistState} (h : Live (σ.view (actor q)) q)
    {p : Addr} (hreg : p.region ≠ "c") : p ∉ (storeSegment q).writes σ := by
  intro hm; obtain ⟨_, _, rfl⟩ := (writes_iff h).1 hm; exact hreg rfl

private theorem prod_tiles_disjoint {q : Bool} {i₁ i₂ : Fin 128} {j₁ j₂ : Fin 256} :
    Overlap.dataCell (i₁.val * 512 + (column q + j₁.val)) ≠
    Overlap.dataCell (i₂.val * 512 + (column (!q) + j₂.val)) := by
  intro h; have hoff := congrArg Addr.offset h; simp only [Overlap.dataCell] at hoff
  have hj1 := j₁.isLt; have hj2 := j₂.isLt
  cases q <;> simp [column] at hoff <;> omega

private theorem rmw_ne_signal (q r : Bool) : rmw q ≠ signal r := by
  intro h; have := congrArg Emission.event h; cases q <;> cases r <;> simp [rmw_event, signal, update, Publication.set] at this

private theorem wait_ne_rel : waitEmit ≠ relEmit := by
  intro h; have := congrArg Emission.event h; simp [waitEmit, relEmit, acquire, book, Bookkeeping.release] at this

private theorem occ_prog_ne {x y : Occurrence} (h : x = y) (hne : x.program? ≠ y.program?) : False :=
  hne (congrArg Occurrence.program? h)

private theorem readSet_ne_empty : readSet ≠ ∅ := fun h => by
  have hm : payload Bool.false ∈ readSet := Set.mem_insert _ _
  rw [h] at hm; exact hm

private theorem counter_sum_eq (f : Bool → ProdStage) (q : Bool) :
    (if didRmw (f Bool.false) then 1 else 0) + (if didRmw (f Bool.true) then 1 else 0) =
    (if didRmw (f q) then 1 else 0) + (if didRmw (f (!q)) then 1 else 0) := by
  cases q <;> simp [Nat.add_comm]

/-- Helper for all 6 idle-segment transitions (mem unchanged, appends `.segment a ∅ ∅`). -/
private theorem inv_empty_seg_at {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (a : Agent) (pc' : Option (Dist.Cursor PC))
    (stP' : Bool → ProdStage) (stW' : WaitStage) (stE' : EngStage)
    (hSameStore : ∀ q, didStore (stP' q) = didStore (st.stP q))
    (hSameRmw : ∀ q, didRmw (stP' q) = didRmw (st.stP q))
    (hSameWait : didWait stW' = didWait st.stW)
    (hSameRel : didRel stW' = didRel st.stW)
    (hSameAcq : didAcq stE' = didAcq st.stE)
    (hSameDoneE : stE' = .done ↔ st.stE = .done)
    (hLive : ∀ q, stP' q = .beforeStore → st.stP q = .beforeStore)
    (hPubC : match st.hasPub with
      | none => ¬ (didRmw (stP' Bool.false) = Bool.true ∧ didRmw (stP' Bool.true) = Bool.true) ∧ st.pubFired = Bool.false
      | some q => didRmw (stP' q) = Bool.true ∧ didRmw (stP' (!q)) = Bool.true ∧
          (st.pubFired = Bool.true → stP' q = .done) ∧
          (st.pubFired = Bool.false → stP' q = .afterRmw ∨ stP' q = .parkedSet))
    (hOther : ∀ b, b ≠ actor Bool.false → b ≠ actor Bool.true → b ≠ waiter → b ≠ engine →
      Function.update s.pc a pc' b = none)
    (hPcP : ∀ q, match stP' q with
      | .beforeStore => Function.update s.pc a pc' (actor q) = some (.ready (.tile q))
      | .parkedRmw => Function.update s.pc a pc' (actor q) = some (.waiting (rmw q) [] (resume q))
      | .afterRmw => st.hasPub = some q ∧ Function.update s.pc a pc' (actor q) = some (.ready (.publish q (Publication.set 0 0)))
      | .parkedSet => st.hasPub = some q ∧ Function.update s.pc a pc' (actor q) = some (.waiting (signal q) [] (fun _ => .stop))
      | .done => (st.hasPub = some q → st.pubFired = Bool.true) ∧
          (Function.update s.pc a pc' (actor q) = some (.ready .stop) ∨ Function.update s.pc a pc' (actor q) = none))
    (hPcW : WaitPC stW' (Function.update s.pc a pc' waiter))
    (hPcE : EngPC stE' (Function.update s.pc a pc' engine)) :
    InvAt w ambient values ⟨stP', st.hasPub, st.pubFired, stW', stE'⟩
      { s with pc := Function.update s.pc a pc', history := s.history ++ [.segment a ∅ ∅] } where
  pendingEmpty := h.pendingEmpty
  othersNone := hOther
  pcP := hPcP
  pcW := hPcW
  pcE := hPcE
  pubConsistency := hPubC
  waitNeedsPub hw := h.waitNeedsPub (by rwa [← hSameWait])
  acqNeedsRel ha := by rw [hSameRel]; exact h.acqNeedsRel (by rwa [← hSameAcq])
  counterVal := by simpa only [hSameRmw] using h.counterVal
  readyVal := h.readyVal
  markerVal := by simpa only [hSameRel] using h.markerVal
  liveBefore q hq := h.liveBefore q (hLive q hq)
  storedVal q hq := h.storedVal q (by rwa [← hSameStore])
  allClass occ hm := by
    rcases List.mem_append.mp hm with h1 | h2
    · exact h.allClass occ h1
    · rw [List.mem_singleton.mp h2]; exact .emptySeg a rfl
  storeIdx q hq := by
    obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx q (by rwa [← hSameStore])
    refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact huniq j ws' hprev hne
    · cases heq; exact (hne rfl).elim
  rmwIdx q hq := by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx q (by rwa [← hSameRmw])
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact hbef si ws hprev hne
      · cases heq; exact (hne rfl).elim
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact huniq j hprev
      · cases heq
  rmwOrder q hq := by
    obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder q hq
    exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
      by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
  setIdx hp := by
    obtain ⟨q, i, hpub, hlt, hget, hbef, huniq⟩ := h.setIdx hp
    refine ⟨q, i, hpub, by simp; omega, by rwa [getElem?_append_lt hlt], fun j hj => ?_, fun q' j hj => ?_⟩
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact hbef j hprev
      · cases heq
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact huniq q' j hprev
      · cases heq
  eqIdx hw := by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.eqIdx (by rwa [← hSameWait])
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun q si hsi => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, heq⟩
      · obtain ⟨hlt', hrf⟩ := hbef q si hprev; exact ⟨hlt', readsFrom_append hlt hrf⟩
      · cases heq
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact huniq j hprev
      · cases heq
  relIdx hr := by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx (by rwa [← hSameRel])
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact hbef wi hprev
      · cases heq
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact huniq j hprev
      · cases heq
  acqIdx ha := by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.acqIdx (by rwa [← hSameAcq])
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ri hri => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hri with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact hbef ri hprev
      · cases heq
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact huniq j hprev
      · cases heq
  readIdx hd := by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.readIdx (hSameDoneE.mp hd)
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ai hai => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hai with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact hbef ai hprev
      · cases heq
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
      · exact huniq j hprev
      · injection heq with _ hr _; exact (readSet_ne_empty hr).elim
  noStoreBefore q hq j ws hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noStoreBefore q (by rwa [← hSameStore]) j ws hprev
    · cases heq; rfl
  noRmwBefore q hq j hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noRmwBefore q (by rwa [← hSameRmw]) j hprev
    · cases heq
  noSetBefore hp q j hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noSetBefore hp q j hprev
    · cases heq
  noWaitBefore hw j hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noWaitBefore (by rwa [← hSameWait]) j hprev
    · cases heq
  noRelBefore hr j hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noRelBefore (by rwa [← hSameRel]) j hprev
    · cases heq
  noAcqBefore ha j hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noAcqBefore (by rwa [← hSameAcq]) j hprev
    · cases heq
  noReadBefore hd j hj := by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, heq⟩
    · exact h.noReadBefore (fun h' => hd (hSameDoneE.mpr h')) j hprev
    · injection heq with _ hr _; exact readSet_ne_empty hr

private theorem inv_empty_seg {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (a : Agent) (pc' : Option (Dist.Cursor PC))
    (stP' : Bool → ProdStage) (stW' : WaitStage) (stE' : EngStage)
    (hSameStore : ∀ q, didStore (stP' q) = didStore (st.stP q))
    (hSameRmw : ∀ q, didRmw (stP' q) = didRmw (st.stP q))
    (hSameWait : didWait stW' = didWait st.stW)
    (hSameRel : didRel stW' = didRel st.stW)
    (hSameAcq : didAcq stE' = didAcq st.stE)
    (hSameDoneE : stE' = .done ↔ st.stE = .done)
    (hLive : ∀ q, stP' q = .beforeStore → st.stP q = .beforeStore)
    (hPubC : match st.hasPub with
      | none => ¬ (didRmw (stP' Bool.false) = Bool.true ∧ didRmw (stP' Bool.true) = Bool.true) ∧ st.pubFired = Bool.false
      | some q => didRmw (stP' q) = Bool.true ∧ didRmw (stP' (!q)) = Bool.true ∧
          (st.pubFired = Bool.true → stP' q = .done) ∧
          (st.pubFired = Bool.false → stP' q = .afterRmw ∨ stP' q = .parkedSet))
    (hOther : ∀ b, b ≠ actor Bool.false → b ≠ actor Bool.true → b ≠ waiter → b ≠ engine →
      Function.update s.pc a pc' b = none)
    (hPcP : ∀ q, match stP' q with
      | .beforeStore => Function.update s.pc a pc' (actor q) = some (.ready (.tile q))
      | .parkedRmw => Function.update s.pc a pc' (actor q) = some (.waiting (rmw q) [] (resume q))
      | .afterRmw => st.hasPub = some q ∧ Function.update s.pc a pc' (actor q) = some (.ready (.publish q (Publication.set 0 0)))
      | .parkedSet => st.hasPub = some q ∧ Function.update s.pc a pc' (actor q) = some (.waiting (signal q) [] (fun _ => .stop))
      | .done => (st.hasPub = some q → st.pubFired = Bool.true) ∧
          (Function.update s.pc a pc' (actor q) = some (.ready .stop) ∨ Function.update s.pc a pc' (actor q) = none))
    (hPcW : WaitPC stW' (Function.update s.pc a pc' waiter))
    (hPcE : EngPC stE' (Function.update s.pc a pc' engine)) :
    Inv w ambient values { s with pc := Function.update s.pc a pc', history := s.history ++ [.segment a ∅ ∅] } :=
  ⟨_, inv_empty_seg_at h a pc' stP' stW' stE' hSameStore hSameRmw hSameWait hSameRel hSameAcq hSameDoneE hLive hPubC hOther hPcP hPcW hPcE⟩

/-- Transition 1: producer `q` executes compiled `storeSegment q`. -/
private theorem inv_prod_store {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (q : Bool) (hstq : st.stP q = .beforeStore) {mem' : DistState}
    (hrun : (storeSegment q).run s.mem = some mem') :
    Inv w ambient values { s with
      mem := mem'
      pc := Function.update s.pc (actor q) (some (.waiting (rmw q) [] (resume q)))
      history := s.history ++ [.segment (actor q) ((storeSegment q).reads s.mem) ((storeSegment q).writes s.mem)] } := by
  have hLive := h.liveBefore q hstq
  have hReads : (storeSegment q).reads s.mem = ∅ := reads_empty q s.mem
  have hSound := Segment.ofStmts_footprintSound ⟨0, [pidFor q]⟩ [outputStore]
  have hFrame : ∀ p, p ∉ (storeSegment q).writes s.mem → mem'.cell p = s.mem.cell p :=
    fun p hp => Segment.frame hSound hrun hp
  have hConf := hSound.confined s.mem mem' hrun
  let stP' : Bool → ProdStage := fun r => if r = q then .parkedRmw else st.stP r
  have hSameRmw : ∀ r, didRmw (stP' r) = didRmw (st.stP r) := fun r => by
    by_cases hr : r = q <;> simp [stP', hr, hstq, didRmw]
  exact ⟨⟨stP', st.hasPub, st.pubFired, st.stW, st.stE⟩, {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by
      try dsimp only; rw [Function.update_of_ne (by cases q <;> assumption)]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun r => by
      dsimp only
      by_cases hr : r = q
      · subst hr; simp [stP']
      · simp only [stP', hr, ↓reduceIte]
        have hp := h.pcP r
        cases hsr : st.stP r <;> rw [hsr] at hp <;>
          simp only [Function.update_of_ne (fun heq => hr (actor_inj heq))] <;> exact hp
    pcW := by try dsimp only; rw [Function.update_of_ne (actor_ne_waiter q).symm]; exact h.pcW
    pcE := by try dsimp only; rw [Function.update_of_ne (actor_ne_engine q).symm]; exact h.pcE
    pubConsistency := by
      have hc := h.pubConsistency
      cases hp : st.hasPub with
      | none => rw [hp] at hc; simpa only [hSameRmw] using hc
      | some p =>
        rw [hp] at hc
        have hpne : p ≠ q := fun heq => by subst heq; have := hc.1; rw [hstq] at this; simp [didRmw] at this
        have hStEq : stP' p = st.stP p := by simp [stP', hpne]
        dsimp only
        exact ⟨(by rw [hSameRmw]; exact hc.1), (by rw [hSameRmw]; exact hc.2.1),
          (fun h1 => by rw [hStEq]; exact hc.2.2.1 h1),
          (fun h1 => by rw [hStEq]; exact hc.2.2.2 h1)⟩
    waitNeedsPub := h.waitNeedsPub
    acqNeedsRel := h.acqNeedsRel
    counterVal := by rw [hFrame _ (store_outside hLive.1 (by decide))]; simpa only [hSameRmw] using h.counterVal
    readyVal := by rw [hFrame _ (store_outside hLive.1 (by decide))]; exact h.readyVal
    markerVal := by rw [hFrame _ (store_outside hLive.1 (by decide))]; exact h.markerVal
    liveBefore := fun r hr => by
      by_cases heq : r = q
      · subst heq; simp [stP'] at hr
      · simp only [stP', heq, ↓reduceIte] at hr
        exact carry_live (hConf.2 (actor r)
          (by rw [bool_eq_not heq]; cases q <;> simp [Segment.ofStmts, Agent.within, Agent.cta?, actor, Overlap.worker, pidFor])
          (by rw [bool_eq_not heq]; cases q <;> simp [Segment.ofStmts, Agent.within, Agent.cta?, actor, Overlap.worker, pidFor])) (h.liveBefore r hr)
    storedVal := fun r hr => by
      by_cases heq : r = q
      · subst heq; exact written_value hLive.1 (values r) hLive.2 hrun
      · simp only [stP', heq, ↓reduceIte] at hr
        rw [bool_eq_not heq] at hr ⊢
        rw [hFrame _ (other_absent hLive.1)]; exact h.storedVal (!q) hr
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2, hReads]; exact .storeSeg q _ rfl (fun p hp => (writes_iff hLive.1).mp hp)
    storeIdx := fun r hr => by
      by_cases heq : r = q
      · subst heq
        refine ⟨s.history.length, (storeSegment r).writes s.mem, by simp, ?_, representative hLive.1,
          fun p hp => (writes_iff hLive.1).mp hp, fun j ws' hj hne => ?_⟩
        · rw [hReads]; exact getElem?_append_eq
        · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
          · exact (hne (h.noStoreBefore r (by simp [hstq, didStore]) j ws' hprev)).elim
          · exact hj'
      · simp only [stP', heq, ↓reduceIte] at hr
        obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx r hr
        refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
        rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j ws' hprev hne
        · injection hocc with ha _ _; exact (heq (actor_inj ha)).elim
    rmwIdx := fun r hr => by
      rw [hSameRmw] at hr
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx r hr
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact hbef si ws hprev hne
        · injection hocc with ha _ _; have := actor_inj ha; subst this; rw [hstq] at hr; simp [didRmw] at hr
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · cases hocc
    rmwOrder := fun r hr => by
      obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder r hr
      exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
        by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
    setIdx := fun hp => by
      obtain ⟨r, i, hpub, hlt, hget, hbef, huniq⟩ := h.setIdx hp
      refine ⟨r, i, hpub, by simp; omega, by rwa [getElem?_append_lt hlt], fun j hj => ?_, fun r' j hj => ?_⟩
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef j hprev; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq r' j hprev; cases hocc
    eqIdx := fun hw => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.eqIdx hw
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun r si hsi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · obtain ⟨hlt', hrf⟩ := hbef r si hprev; exact ⟨hlt', readsFrom_append hlt hrf⟩
        · cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
    relIdx := fun hr => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx hr
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef wi hprev; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
    acqIdx := fun ha => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.acqIdx ha
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ri hri => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hri with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ri hprev; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
    readIdx := fun hd => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.readIdx hd
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ai hai => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hai with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ai hprev; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    noStoreBefore := fun r hr j ws hj => by
      by_cases heq : r = q
      · subst heq; simp [stP', didStore] at hr
      · simp only [stP', heq, ↓reduceIte] at hr
        rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact h.noStoreBefore r hr j ws hprev
        · injection hocc with ha _ _; exact (heq (actor_inj ha)).elim
    noRmwBefore := fun r hr j hj => by
      rw [hSameRmw] at hr
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noRmwBefore r hr j hprev; cases hocc
    noSetBefore := fun hp r j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noSetBefore hp r j hprev; cases hocc
    noWaitBefore := fun hw j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noWaitBefore hw j hprev; cases hocc
    noRelBefore := fun hr j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noRelBefore hr j hprev; cases hocc
    noAcqBefore := fun ha j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noAcqBefore ha j hprev; cases hocc
    noReadBefore := fun hd j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noReadBefore hd j hprev
      · exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
  }⟩

/-- Transition 2a: producer `q` executes the FIRST RMW (`old = 0`). -/
private theorem inv_prod_rmw_first {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (q : Bool) (hstq : st.stP q = .parkedRmw) (hOthNo : didRmw (st.stP (!q)) = Bool.false) :
    Inv w ambient values { s with
      mem := w.put s.mem Overlap.counter (transform (pidFor q) 0 (s.mem.cell Overlap.counter))
      pc := Function.update s.pc (actor q) (some (.ready (resume q [some (s.mem.cell Overlap.counter)])))
      history := s.history ++ [.issued (actor q) (rmw q)] } := by
  have hNoQ : didRmw (st.stP q) = Bool.false := by simp [hstq, didRmw]
  have hVal0 : s.mem.cell Overlap.counter = .of .nat 0 := by
    have hc := h.counterVal; rw [counter_sum_eq st.stP q, hNoQ, hOthNo] at hc; simpa using hc
  have hPubNone : st.hasPub = none := by
    cases hp : st.hasPub with
    | none => rfl
    | some p =>
      have hc := h.pubConsistency; rw [hp] at hc
      by_cases heq : p = q
      · subst heq; have := hc.1; rw [hNoQ] at this; cases this
      · rw [bool_eq_not heq] at hc; have := hc.1; rw [hOthNo] at this; cases this
  have hPubFalse : st.pubFired = Bool.false := by have hc := h.pubConsistency; rw [hPubNone] at hc; exact hc.2
  have hRes : resume q [some (s.mem.cell Overlap.counter)] = .stop := by rw [hVal0]; exact resume_zero q
  let stP' : Bool → ProdStage := fun r => if r = q then .done else st.stP r
  exact ⟨⟨stP', none, Bool.false, st.stW, st.stE⟩, {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by
      try dsimp only; rw [Function.update_of_ne (by cases q <;> assumption)]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun r => by
      by_cases heq : r = q
      · subst heq; simp only [stP', ↓reduceIte, hRes]; exact ⟨(fun hx => by cases hx), Or.inl (Function.update_self ..)⟩
      · dsimp only; simp only [stP', heq, ↓reduceIte]
        have hp := h.pcP r; rw [hPubNone, hPubFalse] at hp
        cases hsr : st.stP r <;> rw [hsr] at hp <;>
          simp only [Function.update_of_ne (fun e => heq (actor_inj e))] <;> exact hp
    pcW := by try dsimp only; rw [Function.update_of_ne (actor_ne_waiter q).symm]; exact h.pcW
    pcE := by try dsimp only; rw [Function.update_of_ne (actor_ne_engine q).symm]; exact h.pcE
    pubConsistency := ⟨(fun ⟨h0, h1⟩ => by
      have : didRmw (stP' (!q)) = Bool.true := by cases q <;> assumption
      simp [stP', (by cases q <;> decide : (!q) ≠ q), hOthNo] at this), rfl⟩
    waitNeedsPub := fun hw => by have := h.waitNeedsPub hw; rw [hPubFalse] at this; cases this
    acqNeedsRel := h.acqNeedsRel
    counterVal := by
      dsimp only; rw [w.read_same, hVal0, increment, counter_sum_eq stP' q]
      have h1 : didRmw (stP' q) = Bool.true := by simp [stP', didRmw]
      have h2 : didRmw (stP' (!q)) = Bool.false := by
        have hne : (!q) ≠ q := by cases q <;> decide
        simp [stP', hne, hOthNo]
      rw [h1, h2]; rfl
    readyVal := by rw [w.read_other _ _ _ _ counter_ne_ready.symm]; simpa [hPubFalse] using h.readyVal
    markerVal := by rw [w.read_other _ _ _ _ counter_ne_marker.symm]; exact h.markerVal
    liveBefore := fun r hr => by
      by_cases heq : r = q
      · subst heq; simp [stP'] at hr
      · simp only [stP', heq, ↓reduceIte] at hr
        exact carry_live (w.local_frame s.mem Overlap.counter _ (actor r)) (h.liveBefore r hr)
    storedVal := fun r hr => by
      rw [w.read_other _ _ _ _ (payload_ne_counter r)]
      exact h.storedVal r (by by_cases heq : r = q <;> simp_all [stP', didStore])
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2]; exact .rmwOcc q rfl
    storeIdx := fun r hr => by
      obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx r (by by_cases heq : r = q <;> simp_all [stP', didStore])
      refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j ws' hprev hne; cases hocc
    rmwIdx := fun r hr => by
      by_cases heq : r = q
      · subst heq
        refine ⟨s.history.length, by simp, getElem?_append_eq, fun si ws hsi hne => ?_, fun j hj => ?_⟩
        · rcases mem_append_singleton_idx hsi with ⟨hlt', _⟩ | ⟨_, hocc⟩; exact hlt'; cases hocc
        · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
          · exact (h.noRmwBefore r hNoQ j hprev).elim
          · exact hj'
      · simp only [stP', heq, ↓reduceIte] at hr; rw [bool_eq_not heq, hOthNo] at hr; cases hr
    rmwOrder := fun _ hx => by cases hx
    setIdx := fun hx => by cases hx
    eqIdx := fun hw => by have := h.waitNeedsPub hw; rw [hPubFalse] at this; cases this
    relIdx := fun hr => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx hr
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef wi hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
    acqIdx := fun ha => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.acqIdx ha
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ri hri => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hri with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ri hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    readIdx := fun hd => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.readIdx hd
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ai hai => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hai with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ai hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
    noStoreBefore := fun r hr j ws hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noStoreBefore r (by by_cases heq : r = q <;> simp_all [stP', didStore]) j ws hprev
      · cases hocc
    noRmwBefore := fun r hr j hj => by
      by_cases heq : r = q
      · subst heq; simp [stP', didRmw] at hr
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact h.noRmwBefore r (by simpa [stP', heq] using hr) j hprev
        · injection hocc with ha _; exact heq (actor_inj ha)
    noSetBefore := fun _ r j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noSetBefore hPubFalse r j hprev
      · injection hocc with _ he; exact rmw_ne_signal q r he.symm
    noWaitBefore := fun hw j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noWaitBefore hw j hprev
      · injection hocc with ha _; exact (actor_ne_waiter q).symm ha
    noRelBefore := fun hr j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRelBefore hr j hprev
      · injection hocc with ha _; exact (actor_ne_waiter q).symm ha
    noAcqBefore := fun ha j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noAcqBefore ha j hprev
      · exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    noReadBefore := fun hd j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noReadBefore hd j hprev
      · cases hocc
  }⟩

/-- Transition 2b: producer `q` executes the SECOND RMW (`old = 1`, wins publication!). -/
private theorem inv_prod_rmw_second {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (q : Bool) (hstq : st.stP q = .parkedRmw) (hOthYes : didRmw (st.stP (!q)) = Bool.true) :
    Inv w ambient values { s with
      mem := w.put s.mem Overlap.counter (transform (pidFor q) 0 (s.mem.cell Overlap.counter))
      pc := Function.update s.pc (actor q) (some (.ready (resume q [some (s.mem.cell Overlap.counter)])))
      history := s.history ++ [.issued (actor q) (rmw q)] } := by
  have hNoQ : didRmw (st.stP q) = Bool.false := by simp [hstq, didRmw]
  have hVal1 : s.mem.cell Overlap.counter = .of .nat 1 := by
    have hc := h.counterVal; rw [counter_sum_eq st.stP q, hNoQ, hOthYes] at hc; simpa using hc
  have hPubNone : st.hasPub = none := by
    cases hp : st.hasPub with
    | none => rfl
    | some p =>
      have hc := h.pubConsistency; rw [hp] at hc
      by_cases heq : p = q
      · subst heq; have := hc.1; rw [hNoQ] at this; cases this
      · rw [bool_eq_not heq] at hc; dsimp only at hc; rw [Bool.not_not] at hc; have := hc.2.1; rw [hNoQ] at this; cases this
  have hPubFalse : st.pubFired = Bool.false := by have hc := h.pubConsistency; rw [hPubNone] at hc; exact hc.2
  have hRes : resume q [some (s.mem.cell Overlap.counter)] = .publish q (Publication.set 0 0) := by
    rw [hVal1]; exact resume_one q
  obtain ⟨i1, hlt1, hget1, hbef1, huniq1⟩ := h.rmwIdx (!q) hOthYes
  let stP' : Bool → ProdStage := fun r => if r = q then .afterRmw else st.stP r
  exact ⟨⟨stP', some q, Bool.false, st.stW, st.stE⟩, {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by
      try dsimp only; rw [Function.update_of_ne (by cases q <;> assumption)]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun r => by
      by_cases heq : r = q
      · subst heq; dsimp only; simp [stP', hRes]
      · dsimp only; simp only [stP', heq, ↓reduceIte]
        have hp := h.pcP r; rw [hPubNone] at hp
        have hNot : r = !q := bool_eq_not heq
        subst hNot
        cases hs : st.stP (!q) <;> rw [hs] at hp hOthYes
        · simp [didRmw] at hOthYes
        · simp [didRmw] at hOthYes
        · cases hp.1
        · cases hp.1
        · refine ⟨fun hx => ?_, by simpa [Function.update_of_ne (actor_ne_not q).symm] using hp.2⟩
          cases q <;> cases hx
    pcW := by try dsimp only; rw [Function.update_of_ne (actor_ne_waiter q).symm]; exact h.pcW
    pcE := by try dsimp only; rw [Function.update_of_ne (actor_ne_engine q).symm]; exact h.pcE
    pubConsistency := ⟨(by simp [stP', didRmw]), (by simp [stP', (by cases q <;> decide : (!q) ≠ q), hOthYes]),
      (fun hx => by cases hx), (fun _ => Or.inl (by simp [stP']))⟩
    waitNeedsPub := fun hw => by have := h.waitNeedsPub hw; rw [hPubFalse] at this; cases this
    acqNeedsRel := h.acqNeedsRel
    counterVal := by
      dsimp only; rw [w.read_same, hVal1, increment, counter_sum_eq stP' q]
      have h1 : didRmw (stP' q) = Bool.true := by simp [stP', didRmw]
      have h2 : didRmw (stP' (!q)) = Bool.true := by
        have hne : (!q) ≠ q := by cases q <;> decide
        simp [stP', hne, hOthYes]
      rw [h1, h2]; rfl
    readyVal := by rw [w.read_other _ _ _ _ counter_ne_ready.symm]; simpa [hPubFalse] using h.readyVal
    markerVal := by rw [w.read_other _ _ _ _ counter_ne_marker.symm]; exact h.markerVal
    liveBefore := fun r hr => by
      by_cases heq : r = q
      · subst heq; simp [stP'] at hr
      · simp only [stP', heq, ↓reduceIte] at hr
        rw [bool_eq_not heq] at hr; rw [hr] at hOthYes; simp [didRmw] at hOthYes
    storedVal := fun r hr => by
      rw [w.read_other _ _ _ _ (payload_ne_counter r)]
      exact h.storedVal r (by by_cases heq : r = q <;> simp_all [stP', didStore])
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2]; exact .rmwOcc q rfl
    storeIdx := fun r hr => by
      obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx r (by by_cases heq : r = q <;> simp_all [stP', didStore])
      refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j ws' hprev hne; cases hocc
    rmwIdx := fun r hr => by
      by_cases heq : r = q
      · subst heq
        refine ⟨s.history.length, by simp, getElem?_append_eq, fun si ws hsi hne => ?_, fun j hj => ?_⟩
        · rcases mem_append_singleton_idx hsi with ⟨hlt', _⟩ | ⟨_, hocc⟩; exact hlt'; cases hocc
        · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
          · exact (h.noRmwBefore r hNoQ j hprev).elim
          · exact hj'
      · have hNot := bool_eq_not heq; subst hNot
        refine ⟨i1, by simp; omega, by rwa [getElem?_append_lt hlt1], fun si ws hsi hne => ?_, fun j hj => ?_⟩
        · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef1 si ws hprev hne; cases hocc
        · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
          · exact huniq1 j hprev
          · injection hocc with ha _; exact (actor_ne_not q ha.symm).elim
    rmwOrder := fun r hr => by
      cases hr
      refine ⟨i1, s.history.length, hlt1, by simp, by rwa [getElem?_append_lt hlt1], getElem?_append_eq,
        ⟨hlt1, fun k u hlo hhi hget => ?_, by simp [Counter.IsBarrier]⟩⟩
      rw [getElem?_append_lt (by omega)] at hget
      intro k' m' hacc hwr
      exact (nonwrite_of_class_counter (h.allClass u (List.mem_of_getElem? hget)) (fun r' hr' => by
        subst hr'
        by_cases heq : r' = q
        · subst heq; exact h.noRmwBefore r' hNoQ k hget
        · rw [bool_eq_not heq] at hget; have := huniq1 k hget; omega) k' m' hacc hwr).elim
    setIdx := fun hx => by cases hx
    eqIdx := fun hw => by have := h.waitNeedsPub hw; rw [hPubFalse] at this; cases this
    relIdx := fun hr => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx hr
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef wi hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
    acqIdx := fun ha => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.acqIdx ha
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ri hri => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hri with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ri hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    readIdx := fun hd => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.readIdx hd
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ai hai => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hai with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ai hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
    noStoreBefore := fun r hr j ws hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noStoreBefore r (by by_cases heq : r = q <;> simp_all [stP', didStore]) j ws hprev
      · cases hocc
    noRmwBefore := fun r hr => by
      by_cases heq : r = q
      · subst heq; simp [stP', didRmw] at hr
      · rw [bool_eq_not heq] at hr; simp [stP', (by cases q <;> decide : (!q) ≠ q), hOthYes] at hr
    noSetBefore := fun _ r j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noSetBefore hPubFalse r j hprev
      · injection hocc with _ he; exact rmw_ne_signal q r he.symm
    noWaitBefore := fun hw j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noWaitBefore hw j hprev
      · injection hocc with ha _; exact (actor_ne_waiter q).symm ha
    noRelBefore := fun hr j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRelBefore hr j hprev
      · injection hocc with ha _; exact (actor_ne_waiter q).symm ha
    noAcqBefore := fun ha j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noAcqBefore ha j hprev
      · exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    noReadBefore := fun hd j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noReadBefore hd j hprev
      · cases hocc
  }⟩

/-- Transition 3: winning producer `q` fires `SET 1` on `ready`. -/
private theorem inv_prod_set {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (q : Bool) (hstq : st.stP q = .parkedSet) (hpub : st.hasPub = some q) :
    Inv w ambient values { s with
      mem := w.put s.mem ready (.of .nat 1)
      pc := Function.update s.pc (actor q) (some (.ready .stop))
      history := s.history ++ [.issued (actor q) (signal q)] } := by
  have hPubFalse : st.pubFired = Bool.false := by
    have hc := h.pubConsistency; rw [hpub] at hc
    cases hpf : st.pubFired with
    | «false» => rfl
    | «true» => have := hc.2.2.1 hpf; rw [hstq] at this; cases this
  let stP' : Bool → ProdStage := fun r => if r = q then .done else st.stP r
  have hSameRmw : ∀ r, didRmw (stP' r) = didRmw (st.stP r) := fun r => by by_cases hr : r = q <;> simp [stP', hr, hstq, didRmw]
  have hSameStore : ∀ r, didStore (stP' r) = didStore (st.stP r) := fun r => by by_cases hr : r = q <;> simp [stP', hr, hstq, didStore]
  exact ⟨⟨stP', some q, Bool.true, st.stW, st.stE⟩, {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by
      try dsimp only; rw [Function.update_of_ne (by cases q <;> assumption)]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun r => by
      by_cases heq : r = q
      · subst heq; dsimp only; simp [stP']
      · dsimp only; simp only [stP', heq, ↓reduceIte]
        have hp := h.pcP r; rw [hpub] at hp
        cases hs : st.stP r <;> rw [hs] at hp
        · simpa [Function.update_of_ne (fun e => heq (actor_inj e))] using hp
        · simpa [Function.update_of_ne (fun e => heq (actor_inj e))] using hp
        · cases hp.1; exact (heq rfl).elim
        · cases hp.1; exact (heq rfl).elim
        · exact ⟨(fun hx => by cases hx; exact (heq rfl).elim),
            by simpa [Function.update_of_ne (fun e => heq (actor_inj e))] using hp.2⟩
    pcW := by try dsimp only; rw [Function.update_of_ne (actor_ne_waiter q).symm]; exact h.pcW
    pcE := by try dsimp only; rw [Function.update_of_ne (actor_ne_engine q).symm]; exact h.pcE
    pubConsistency := by
      have hc := h.pubConsistency; rw [hpub] at hc
      exact ⟨by simp [stP', didRmw], by simp [stP', (by cases q <;> decide : (!q) ≠ q), hc.2.1],
        fun _ => by simp [stP'], fun hx => by cases hx⟩
    waitNeedsPub := fun _ => rfl
    acqNeedsRel := h.acqNeedsRel
    counterVal := by rw [w.read_other _ _ _ _ counter_ne_ready]; simpa only [hSameRmw] using h.counterVal
    readyVal := by rw [w.read_same]; rfl
    markerVal := by rw [w.read_other _ _ _ _ ready_ne_marker.symm]; exact h.markerVal
    liveBefore := fun r hr => by
      by_cases heq : r = q
      · subst heq; simp [stP'] at hr
      · simp only [stP', heq, ↓reduceIte] at hr
        exact carry_live (w.local_frame s.mem ready _ (actor r)) (h.liveBefore r hr)
    storedVal := fun r hr => by
      rw [w.read_other _ _ _ _ (payload_ne_ready r)]; exact h.storedVal r (by rwa [← hSameStore])
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2]; exact .setOcc q rfl
    storeIdx := fun r hr => by
      obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx r (by rwa [← hSameStore])
      refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j ws' hprev hne; cases hocc
    rmwIdx := fun r hr => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx r (by rwa [← hSameRmw])
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef si ws hprev hne; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · injection hocc with _ he; exact (rmw_ne_signal r q he).elim
    rmwOrder := fun r hr => by
      obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder r (by rwa [hpub])
      exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
        by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
    setIdx := fun _ => by
      refine ⟨q, s.history.length, rfl, by simp, getElem?_append_eq, fun j hj => ?_, fun r' j hj => ?_⟩
      · rcases mem_append_singleton_idx hj with ⟨hlt', _⟩ | ⟨_, hocc⟩
        · exact hlt'
        · injection hocc with _ he; exact (rmw_ne_signal q q he).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', hocc⟩
        · exact (h.noSetBefore hPubFalse r' j hprev).elim
        · injection hocc with ha _; exact ⟨actor_inj ha, hj'⟩
    eqIdx := fun hw => by have := h.waitNeedsPub hw; rw [hPubFalse] at this; cases this
    relIdx := fun hr => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx hr
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef wi hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
    acqIdx := fun ha => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.acqIdx ha
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ri hri => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hri with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ri hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_waiter q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    readIdx := fun hd => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.readIdx hd
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ai hai => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hai with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ai hprev; exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
    noStoreBefore := fun r hr j ws hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noStoreBefore r (by rwa [← hSameStore]) j ws hprev
      · cases hocc
    noRmwBefore := fun r hr j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRmwBefore r (by rwa [← hSameRmw]) j hprev
      · injection hocc with _ he; exact rmw_ne_signal r q he
    noSetBefore := fun hx => by cases hx
    noWaitBefore := fun hw j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noWaitBefore hw j hprev
      · injection hocc with ha _; exact (actor_ne_waiter q).symm ha
    noRelBefore := fun hr j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRelBefore hr j hprev
      · injection hocc with ha _; exact (actor_ne_waiter q).symm ha
    noAcqBefore := fun ha j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noAcqBefore ha j hprev
      · exact (occ_prog_ne hocc (by simp [Occurrence.program?, (actor_ne_engine q).symm])).elim
    noReadBefore := fun hd j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noReadBefore hd j hprev; cases hocc
  }⟩

/-- Transition 4: `waiter` fires `EQ 1` on `ready` (forces `st.pubFired = true`). -/
private theorem inv_wait_eq {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (hstW : st.stW = .parkedWait) (hReady1 : (s.mem.cell ready).readAs .nat = some 1) :
    InvAt w ambient values ⟨st.stP, st.hasPub, st.pubFired, .afterWait, st.stE⟩ { s with
      pc := Function.update s.pc waiter (some (.ready .markDone))
      history := s.history ++ [.issued waiter waitEmit] } := by
  have hPubTrue : st.pubFired = Bool.true := by
    cases hpf : st.pubFired with
    | «true» => rfl
    | «false» => have hr := h.readyVal; rw [hpf] at hr; rw [hr] at hReady1; cases hReady1
  obtain ⟨qPub, sIdx, _, _, _, _, huniqS⟩ := h.setIdx hPubTrue
  refine {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by try dsimp only; rw [Function.update_of_ne h3]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun q => by try dsimp only; rw [Function.update_of_ne (actor_ne_waiter q)]; exact h.pcP q
    pcW := by simp [WaitPC]
    pcE := by try dsimp only; rw [Function.update_of_ne waiter_ne_engine.symm]; exact h.pcE
    pubConsistency := h.pubConsistency
    waitNeedsPub := fun _ => hPubTrue
    acqNeedsRel := fun ha => by dsimp only; have := h.acqNeedsRel ha; simp [hstW, didRel] at this
    counterVal := h.counterVal
    readyVal := h.readyVal
    markerVal := by simpa [hstW, didRel] using h.markerVal
    liveBefore := h.liveBefore
    storedVal := h.storedVal
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2]; exact .waitOcc rfl
    storeIdx := fun q hq => by
      obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx q hq
      refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j ws' hprev hne; cases hocc
    rmwIdx := fun q hq => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx q hq
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef si ws hprev hne; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · injection hocc with ha _; exact (actor_ne_waiter q ha).elim
    rmwOrder := fun q hq => by
      obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder q hq
      exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
        by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
    setIdx := fun hp => by
      obtain ⟨q, i, hpub, hlt, hget, hbef, huniq⟩ := h.setIdx hp
      refine ⟨q, i, hpub, by simp; omega, by rwa [getElem?_append_lt hlt], fun j hj => ?_, fun q' j hj => ?_⟩
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact hbef j hprev
        · injection hocc with ha _; exact (actor_ne_waiter q ha).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq q' j hprev
        · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_waiter q'])).elim
    eqIdx := fun _ => by
      refine ⟨s.history.length, by simp, getElem?_append_eq, fun q si hsi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨hlt', hprev⟩ | ⟨_, hocc⟩
        · obtain ⟨rfl, rfl⟩ := huniqS q si hprev
          refine ⟨hlt', ⟨hlt', fun k u hlo hhi hget => ?_, by simp [Counter.IsBarrier]⟩⟩
          rw [getElem?_append_lt (by omega)] at hget
          intro k' m' hacc hwr
          exact (nonwrite_of_class_ready (h.allClass u (List.mem_of_getElem? hget)) (fun q' hq' => by
            subst hq'; have := (huniqS q' k hget).2; omega) k' m' hacc hwr).elim
        · injection hocc with ha _; exact (actor_ne_waiter q ha).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
        · exact (h.noWaitBefore (by simp [hstW, didWait]) j hprev).elim
        · exact hj'
    relIdx := fun hr => by simp [didRel] at hr
    acqIdx := fun ha => by have := h.acqNeedsRel ha; simp [hstW, didRel] at this
    readIdx := fun hd => by
      have := h.acqNeedsRel (by rw [hd]; rfl)
      simp [hstW, didRel] at this
    noStoreBefore := fun q hq j ws hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noStoreBefore q hq j ws hprev; cases hocc
    noRmwBefore := fun q hq j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRmwBefore q hq j hprev
      · exact occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_waiter q])
    noSetBefore := fun hp => by rw [hPubTrue] at hp; cases hp
    noWaitBefore := fun hw => by simp [didWait] at hw
    noRelBefore := fun _ j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRelBefore (by simp [hstW, didRel]) j hprev
      · injection hocc with _ he; exact wait_ne_rel he.symm
    noAcqBefore := fun ha j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noAcqBefore ha j hprev
      · injection hocc with ha _; exact waiter_ne_engine.symm ha
    noReadBefore := fun hd j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noReadBefore hd j hprev; cases hocc
  }

/-- Transition 5: `waiter` fires `ADD 1` on `privateWord`. -/
private theorem inv_wait_rel {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (hstW : st.stW = .parkedRel) :
    InvAt w ambient values ⟨st.stP, st.hasPub, st.pubFired, .done, st.stE⟩ { s with
      mem := w.put s.mem privateWord (.of .nat 1)
      pc := Function.update s.pc waiter (some (.ready .stop))
      history := s.history ++ [.issued waiter relEmit] } := by
  have hNoRel : didRel st.stW = Bool.false := by simp [hstW, didRel]
  refine {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by try dsimp only; rw [Function.update_of_ne h3]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun q => by try dsimp only; rw [Function.update_of_ne (actor_ne_waiter q)]; exact h.pcP q
    pcW := by simp [WaitPC]
    pcE := by try dsimp only; rw [Function.update_of_ne waiter_ne_engine.symm]; exact h.pcE
    pubConsistency := h.pubConsistency
    waitNeedsPub := fun _ => h.waitNeedsPub (by simp [hstW, didWait])
    acqNeedsRel := fun _ => rfl
    counterVal := by rw [w.read_other _ _ _ _ counter_ne_marker]; exact h.counterVal
    readyVal := by rw [w.read_other _ _ _ _ ready_ne_marker]; exact h.readyVal
    markerVal := by rw [w.read_same]; rfl
    liveBefore := fun q hq => carry_live (w.local_frame s.mem privateWord _ (actor q)) (h.liveBefore q hq)
    storedVal := fun q hq => by rw [w.read_other _ _ _ _ (payload_ne_marker q)]; exact h.storedVal q hq
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2]; exact .relOcc rfl
    storeIdx := fun q hq => by
      obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx q hq
      refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j ws' hprev hne; cases hocc
    rmwIdx := fun q hq => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx q hq
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef si ws hprev hne; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · injection hocc with ha _; exact (actor_ne_waiter q ha).elim
    rmwOrder := fun q hq => by
      obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder q hq
      exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
        by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
    setIdx := fun hp => by
      obtain ⟨q, i, hpub, hlt, hget, hbef, huniq⟩ := h.setIdx hp
      refine ⟨q, i, hpub, by simp; omega, by rwa [getElem?_append_lt hlt], fun j hj => ?_, fun q' j hj => ?_⟩
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact hbef j hprev
        · injection hocc with ha _; exact (actor_ne_waiter q ha).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq q' j hprev
        · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_waiter q'])).elim
    eqIdx := fun _ => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.eqIdx (by simp [hstW, didWait])
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun q si hsi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · obtain ⟨hlt', hrf⟩ := hbef q si hprev; exact ⟨hlt', readsFrom_append hlt hrf⟩
        · injection hocc with ha _; exact (actor_ne_waiter q ha).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · cases hocc
    relIdx := fun _ => by
      refine ⟨s.history.length, by simp, getElem?_append_eq, fun wi hwi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hwi with ⟨hlt', _⟩ | ⟨_, hocc⟩
        · exact hlt'
        · cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
        · exact (h.noRelBefore hNoRel j hprev).elim
        · exact hj'
    acqIdx := fun ha => by have := h.acqNeedsRel ha; rw [hNoRel] at this; cases this
    readIdx := fun hd => by
      have := h.acqNeedsRel (by rw [hd]; rfl)
      rw [hNoRel] at this; cases this
    noStoreBefore := fun q hq j ws hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noStoreBefore q hq j ws hprev; cases hocc
    noRmwBefore := fun q hq j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRmwBefore q hq j hprev
      · exact occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_waiter q])
    noSetBefore := fun hp q j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noSetBefore hp q j hprev
      · exact occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_waiter q])
    noWaitBefore := fun hw => by simp [didWait] at hw
    noRelBefore := fun hr => by simp [didRel] at hr
    noAcqBefore := fun ha j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noAcqBefore ha j hprev
      · injection hocc with ha _; exact waiter_ne_engine.symm ha
    noReadBefore := fun hd j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noReadBefore hd j hprev; cases hocc
  }

/-- Transition 6: `engine` fires `GE 1` on `privateWord` (forces `didRel st.stW = true`). -/
private theorem inv_eng_acq {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (hstE : st.stE = .parkedAcq) {v : Nat}
    (hread : (s.mem.cell privateWord).readAs .nat = some v) (hen : 1 ≤ v) :
    InvAt w ambient values ⟨st.stP, st.hasPub, st.pubFired, st.stW, .afterAcq⟩ { s with
      pc := Function.update s.pc engine (some (.ready .copyRead))
      history := s.history ++ [.issued engine acqEmit] } := by
  have hRelTrue : didRel st.stW = Bool.true := by
    cases hr : didRel st.stW with
    | «true» => rfl
    | «false» => have hm := h.markerVal; rw [hr] at hm; simp only [Bool.false_eq_true, ↓reduceIte] at hm; rw [hm] at hread; have hv : v = 0 := (Option.some.inj hread).symm; omega
  refine {
    pendingEmpty := h.pendingEmpty
    othersNone := fun b h1 h2 h3 h4 => by try dsimp only; rw [Function.update_of_ne h4]; exact h.othersNone b h1 h2 h3 h4
    pcP := fun q => by try dsimp only; rw [Function.update_of_ne (actor_ne_engine q)]; exact h.pcP q
    pcW := by try dsimp only; rw [Function.update_of_ne waiter_ne_engine]; exact h.pcW
    pcE := by simp [EngPC]
    pubConsistency := h.pubConsistency
    waitNeedsPub := h.waitNeedsPub
    acqNeedsRel := fun _ => hRelTrue
    counterVal := h.counterVal
    readyVal := h.readyVal
    markerVal := h.markerVal
    liveBefore := h.liveBefore
    storedVal := h.storedVal
    allClass := fun occ hm => by
      rcases List.mem_append.mp hm with h1 | h2
      · exact h.allClass occ h1
      · rw [List.mem_singleton.mp h2]; exact .acqOcc rfl
    storeIdx := fun q hq => by
      obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx q hq
      refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j ws' hprev hne; cases hocc
    rmwIdx := fun q hq => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx q hq
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef si ws hprev hne; cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])).elim
    rmwOrder := fun q hq => by
      obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder q hq
      exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
        by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
    setIdx := fun hp => by
      obtain ⟨q, i, hpub, hlt, hget, hbef, huniq⟩ := h.setIdx hp
      refine ⟨q, i, hpub, by simp; omega, by rwa [getElem?_append_lt hlt], fun j hj => ?_, fun q' j hj => ?_⟩
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact hbef j hprev
        · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq q' j hprev
        · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q'])).elim
    eqIdx := fun hw => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.eqIdx hw
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun q si hsi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · obtain ⟨hlt', hrf⟩ := hbef q si hprev; exact ⟨hlt', readsFrom_append hlt hrf⟩
        · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])).elim
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · cases hocc
    relIdx := fun hr => by
      obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx hr
      refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact hbef wi hprev
        · cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
        · exact huniq j hprev
        · cases hocc
    acqIdx := fun _ => by
      refine ⟨s.history.length, by simp, getElem?_append_eq, fun ri hri => ?_, fun j hj => ?_⟩
      · rcases mem_append_singleton_idx hri with ⟨hlt', _⟩ | ⟨_, hocc⟩
        · exact hlt'
        · cases hocc
      · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
        · exact (h.noAcqBefore (by simp [hstE, didAcq]) j hprev).elim
        · exact hj'
    readIdx := fun hd => by cases hd
    noStoreBefore := fun q hq j ws hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noStoreBefore q hq j ws hprev; cases hocc
    noRmwBefore := fun q hq j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noRmwBefore q hq j hprev
      · exact occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])
    noSetBefore := fun hp q j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noSetBefore hp q j hprev
      · exact occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])
    noWaitBefore := fun hw j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact h.noWaitBefore hw j hprev
      · injection hocc with ha _; exact waiter_ne_engine ha
    noRelBefore := fun hr => by rw [hRelTrue] at hr; cases hr
    noAcqBefore := fun ha => by simp [didAcq] at ha
    noReadBefore := fun _ j hj => by
      rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noReadBefore (by simp [hstE]) j hprev; cases hocc
  }

/-- Transition 7: `engine` executes `copyReadSeg` reading `{payload false, payload true}`. -/
private theorem inv_eng_read {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (hstE : st.stE = .afterAcq) :
    InvAt w ambient values ⟨st.stP, st.hasPub, st.pubFired, st.stW, .done⟩ { s with
      pc := Function.update s.pc engine none
      history := s.history ++ [.segment engine readSet ∅] } where
  pendingEmpty := h.pendingEmpty
  othersNone := fun b h1 h2 h3 h4 => by try dsimp only; rw [Function.update_of_ne h4]; exact h.othersNone b h1 h2 h3 h4
  pcP := fun q => by try dsimp only; rw [Function.update_of_ne (actor_ne_engine q)]; exact h.pcP q
  pcW := by try dsimp only; rw [Function.update_of_ne waiter_ne_engine]; exact h.pcW
  pcE := by simp [EngPC]
  pubConsistency := h.pubConsistency
  waitNeedsPub := h.waitNeedsPub
  acqNeedsRel := fun _ => h.acqNeedsRel (by simp [hstE, didAcq])
  counterVal := h.counterVal
  readyVal := h.readyVal
  markerVal := h.markerVal
  liveBefore := h.liveBefore
  storedVal := h.storedVal
  allClass := fun occ hm => by
    rcases List.mem_append.mp hm with h1 | h2
    · exact h.allClass occ h1
    · rw [List.mem_singleton.mp h2]; exact .readSeg rfl
  storeIdx := fun q hq => by
    obtain ⟨i, ws, hlt, hget, hp, hws, huniq⟩ := h.storeIdx q hq
    refine ⟨i, ws, by simp; omega, by rwa [getElem?_append_lt hlt], hp, hws, fun j ws' hj hne => ?_⟩
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
    · exact huniq j ws' hprev hne
    · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])).elim
  rmwIdx := fun q hq => by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.rmwIdx q hq
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun si ws hsi hne => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · exact hbef si ws hprev hne
      · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])).elim
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
  rmwOrder := fun q hq => by
    obtain ⟨i1, i2, hlt12, hlt2, h1, h2, hrf⟩ := h.rmwOrder q hq
    exact ⟨i1, i2, hlt12, by simp; omega, by rwa [getElem?_append_lt (by omega)],
      by rwa [getElem?_append_lt hlt2], readsFrom_append hlt2 hrf⟩
  setIdx := fun hp => by
    obtain ⟨q, i, hpub, hlt, hget, hbef, huniq⟩ := h.setIdx hp
    refine ⟨q, i, hpub, by simp; omega, by rwa [getElem?_append_lt hlt], fun j hj => ?_, fun q' j hj => ?_⟩
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef j hprev; cases hocc
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq q' j hprev; cases hocc
  eqIdx := fun hw => by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.eqIdx hw
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun q si hsi => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hsi with ⟨_, hprev⟩ | ⟨_, hocc⟩
      · obtain ⟨hlt', hrf⟩ := hbef q si hprev; exact ⟨hlt', readsFrom_append hlt hrf⟩
      · cases hocc
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
  relIdx := fun hr => by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.relIdx hr
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun wi hwi => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hwi with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef wi hprev; cases hocc
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
  acqIdx := fun _ => by
    obtain ⟨i, hlt, hget, hbef, huniq⟩ := h.acqIdx (by simp [hstE, didAcq])
    refine ⟨i, by simp; omega, by rwa [getElem?_append_lt hlt], fun ri hri => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hri with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact hbef ri hprev; cases hocc
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact huniq j hprev; cases hocc
  readIdx := fun _ => by
    refine ⟨s.history.length, by simp, getElem?_append_eq, fun ai hai => ?_, fun j hj => ?_⟩
    · rcases mem_append_singleton_idx hai with ⟨hlt', _⟩ | ⟨_, hocc⟩; exact hlt'; cases hocc
    · rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨hj', _⟩
      · exact (h.noReadBefore (by simp [hstE]) j hprev).elim
      · exact hj'
  noStoreBefore := fun q hq j ws hj => by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩
    · exact h.noStoreBefore q hq j ws hprev
    · exact (occ_prog_ne hocc (by simp [Occurrence.program?, actor_ne_engine q])).elim
  noRmwBefore := fun q hq j hj => by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noRmwBefore q hq j hprev; cases hocc
  noSetBefore := fun hp q j hj => by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noSetBefore hp q j hprev; cases hocc
  noWaitBefore := fun hw j hj => by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noWaitBefore hw j hprev; cases hocc
  noRelBefore := fun hr j hj => by
    rcases mem_append_singleton_idx hj with ⟨_, hprev⟩ | ⟨_, hocc⟩; exact h.noRelBefore hr j hprev; cases hocc
  noAcqBefore := fun ha => by simp [didAcq] at ha
  noReadBefore := fun hd => (hd rfl).elim

/-- Producer segment-step helper for either `q : Bool`. -/
private theorem inv_step_prod_seg {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (q : Bool) {pc seg mem'} (hpc : s.pc (actor q) = some (.ready pc))
    (hcode : seg = ((launch w).program (actor q)).segment pc) (hrun : seg.run s.mem = some mem') :
    Inv w ambient values { s with
      mem := mem'
      pc := Function.update s.pc (actor q) (((launch w).program (actor q)).next pc s.mem).cursor
      history := s.history ++ [.segment (actor q) (seg.reads s.mem) (seg.writes s.mem)] } := by
  have hpcq := h.pcP q
  cases hstq : st.stP q with
  | beforeStore =>
    rw [hstq] at hpcq; rw [hpcq] at hpc; cases hpc
    have hSeg : seg = storeSegment q := by simpa [launch] using hcode
    subst hSeg
    have hNext : ((launch w).program (actor q)).next (.tile q) s.mem = .emitGroup (rmw q) [] (resume q) := by
      simp [launch]
    rw [hNext]; exact inv_prod_store h q hstq hrun
  | parkedRmw => rw [hstq] at hpcq; rw [hpcq] at hpc; cases hpc
  | afterRmw =>
    rw [hstq] at hpcq; obtain ⟨hpub, hpcq⟩ := hpcq; rw [hpcq] at hpc; cases hpc
    have hSeg : seg = idleSeg (actor q) := by simpa [launch] using hcode
    subst hSeg; cases hrun; dsimp only [idleSeg]
    have hNext : ((launch w).program (actor q)).next (.publish q (Publication.set 0 0)) s.mem =
        .emitGroup (signal q) [] (fun _ => .stop) := by cases q <;> simp [launch, signal, actor, pidFor]
    rw [hNext]
    exact inv_empty_seg h (actor q) (some (.waiting (signal q) [] (fun _ => .stop)))
      (fun r => if r = q then .parkedSet else st.stP r) st.stW st.stE
      (fun r => by by_cases hr : r = q <;> simp [hr, hstq, didStore])
      (fun r => by by_cases hr : r = q <;> simp [hr, hstq, didRmw])
      rfl rfl rfl Iff.rfl (fun r hr => by by_cases heq : r = q <;> simp_all)
      (by rw [hpub]; have hc := h.pubConsistency; rw [hpub] at hc; simpa [(by cases q <;> decide : (!q) ≠ q), hstq, didRmw] using hc)
      (fun b h1 h2 h3 h4 => by rw [Function.update_of_ne (by cases q <;> assumption)]; exact h.othersNone b h1 h2 h3 h4)
      (fun r => by
        by_cases heq : r = q
        · subst heq; simp [hpub]
        · simp only [heq, ↓reduceIte]; have hp := h.pcP r
          cases hsr : st.stP r <;> rw [hsr] at hp <;> simp only [Function.update_of_ne (fun e => heq (actor_inj e))] <;> exact hp)
      (by rw [Function.update_of_ne (actor_ne_waiter q).symm]; exact h.pcW)
      (by rw [Function.update_of_ne (actor_ne_engine q).symm]; exact h.pcE)
  | parkedSet => rw [hstq] at hpcq; rw [hpcq.2] at hpc; cases hpc
  | done =>
    rw [hstq] at hpcq; obtain ⟨hpf, hpcq | hpcq⟩ := hpcq
    · rw [hpcq] at hpc; cases hpc
      have hSeg : seg = idleSeg (actor q) := by simpa [launch] using hcode
      subst hSeg; cases hrun; dsimp only [idleSeg]
      have hNext : ((launch w).program (actor q)).next .stop s.mem = .finish := by simp [launch]
      rw [hNext]
      exact inv_empty_seg h (actor q) none st.stP st.stW st.stE
        (fun _ => rfl) (fun _ => rfl) rfl rfl rfl Iff.rfl (fun _ hx => hx) h.pubConsistency
        (fun b h1 h2 h3 h4 => by rw [Function.update_of_ne (by cases q <;> assumption)]; exact h.othersNone b h1 h2 h3 h4)
        (fun r => by
          by_cases heq : r = q
          · subst heq; rw [hstq]; exact ⟨hpf, Or.inr (Function.update_self ..)⟩
          · try dsimp only; rw [Function.update_of_ne (fun e => heq (actor_inj e))]; exact h.pcP r)
        (by rw [Function.update_of_ne (actor_ne_waiter q).symm]; exact h.pcW)
        (by rw [Function.update_of_ne (actor_ne_engine q).symm]; exact h.pcE)
    · rw [hpcq] at hpc; cases hpc

/-- Producer fire-step helper for either `q : Bool`. -/
private theorem inv_step_prod_fire {w ambient values} {st : InvState} {s : Config PC} (h : InvAt w ambient values st s)
    (q : Bool) {e es k fin vs} (hpc : s.pc (actor q) = some (.waiting e es k))
    (hfg : FireGroup (launch w) (actor q) s.toMachine (e :: es) fin vs) :
    Inv w ambient values { fin with pc := Function.update s.pc (actor q) (some (.ready (k vs))) } := by
  have hpcq := h.pcP q
  cases hstq : st.stP q with
  | beforeStore => rw [hstq] at hpcq; rw [hpcq] at hpc; cases hpc
  | afterRmw => rw [hstq] at hpcq; rw [hpcq.2] at hpc; cases hpc
  | done => rw [hstq] at hpcq; rcases hpcq.2 with h1 | h1 <;> (rw [h1] at hpc; cases hpc)
  | parkedRmw =>
    rw [hstq] at hpcq; rw [hpcq] at hpc; cases hpc
    cases hfg with
    | cons _ _ _ hfire hrest =>
      cases hrest with
      | nil =>
        cases hfire with
        | update =>
          cases hOth : didRmw (st.stP (!q)) with
          | «false» => exact inv_prod_rmw_first h q hstq hOth
          | «true» => exact inv_prod_rmw_second h q hstq hOth
  | parkedSet =>
    rw [hstq] at hpcq; obtain ⟨hpub, hpcq⟩ := hpcq; rw [hpcq] at hpc; cases hpc
    cases hfg with
    | cons _ _ _ hfire hrest =>
      cases hrest with
      | nil =>
        cases hfire with
        | bump =>
          exact inv_prod_set h q hstq hpub

/-- Clean dispatcher proving `step` preserves `Inv`. -/
private theorem inv_step {w ambient values} {s t : Config PC} {c : Choice}
    (h : Inv w ambient values s) (hst : step (launch w) s c t) : Inv w ambient values t := by
  obtain ⟨st, h⟩ := h
  cases hst with
  | deliver hpend _ _ _ _ _ _ => rw [h.pendingEmpty] at hpend; simp at hpend
  | @segment a pc seg mem' hpc hcode _ _ hrun =>
    by_cases ha0 : a = actor Bool.false
    · subst ha0; exact inv_step_prod_seg h Bool.false hpc hcode hrun
    · by_cases ha1 : a = actor Bool.true
      · subst ha1; exact inv_step_prod_seg h Bool.true hpc hcode hrun
      · by_cases haw : a = waiter
        · subst haw; have hpcW := h.pcW
          cases hstW : st.stW with
          | beforeWait =>
            rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
            have hSeg : seg = idleSeg waiter := by simpa [launch] using hcode
            subst hSeg; cases hrun; dsimp only [idleSeg]
            have hNext : ((launch w).program waiter).next .waitReady s.mem = .emitGroup waitEmit [] (fun _ => .markDone) := by simp [launch]
            rw [hNext]
            exact inv_empty_seg h waiter (some (.waiting waitEmit [] (fun _ => .markDone))) st.stP .parkedWait st.stE
              (fun _ => rfl) (fun _ => rfl) (by simp [hstW, didWait]) (by simp [hstW, didRel]) rfl Iff.rfl
              (fun _ hx => hx) h.pubConsistency
              (fun b h1 h2 h3 h4 => by rw [Function.update_of_ne h3]; exact h.othersNone b h1 h2 h3 h4)
              (fun q => by rw [Function.update_of_ne (actor_ne_waiter q)]; exact h.pcP q)
              (by simp [WaitPC]) (by rw [Function.update_of_ne waiter_ne_engine.symm]; exact h.pcE)
          | parkedWait => rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
          | afterWait =>
            rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
            have hSeg : seg = idleSeg waiter := by simpa [launch] using hcode
            subst hSeg; cases hrun; dsimp only [idleSeg]
            have hNext : ((launch w).program waiter).next .markDone s.mem = .emitGroup relEmit [] (fun _ => .stop) := by simp [launch]
            rw [hNext]
            exact inv_empty_seg h waiter (some (.waiting relEmit [] (fun _ => .stop))) st.stP .parkedRel st.stE
              (fun _ => rfl) (fun _ => rfl) (by simp [hstW, didWait]) (by simp [hstW, didRel]) rfl Iff.rfl
              (fun _ hx => hx) h.pubConsistency
              (fun b h1 h2 h3 h4 => by rw [Function.update_of_ne h3]; exact h.othersNone b h1 h2 h3 h4)
              (fun q => by rw [Function.update_of_ne (actor_ne_waiter q)]; exact h.pcP q)
              (by simp [WaitPC]) (by rw [Function.update_of_ne waiter_ne_engine.symm]; exact h.pcE)
          | parkedRel => rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
          | done =>
            rw [hstW] at hpcW; rcases hpcW with hpcW | hpcW
            · rw [hpcW] at hpc; cases hpc
              have hSeg : seg = idleSeg waiter := by simpa [launch] using hcode
              subst hSeg; cases hrun; dsimp only [idleSeg]
              have hNext : ((launch w).program waiter).next .stop s.mem = .finish := by simp [launch]
              rw [hNext]
              exact inv_empty_seg h waiter none st.stP .done st.stE
                (fun _ => rfl) (fun _ => rfl) (by simp [hstW]) (by simp [hstW]) rfl Iff.rfl
                (fun _ hx => hx) h.pubConsistency
                (fun b h1 h2 h3 h4 => by rw [Function.update_of_ne h3]; exact h.othersNone b h1 h2 h3 h4)
                (fun q => by rw [Function.update_of_ne (actor_ne_waiter q)]; exact h.pcP q)
                (by simp [WaitPC]) (by rw [Function.update_of_ne waiter_ne_engine.symm]; exact h.pcE)
            · rw [hpcW] at hpc; cases hpc
        · by_cases hae : a = engine
          · subst hae; have hpcE := h.pcE
            cases hstE : st.stE with
            | beforeAcq =>
              rw [hstE] at hpcE; rw [hpcE] at hpc; cases hpc
              have hSeg : seg = idleSeg engine := by simpa [launch] using hcode
              subst hSeg; cases hrun; dsimp only [idleSeg]
              have hNext : ((launch w).program engine).next .waitStream s.mem = .emitGroup acqEmit [] (fun _ => .copyRead) := by simp [launch]
              rw [hNext]
              exact inv_empty_seg h engine (some (.waiting acqEmit [] (fun _ => .copyRead))) st.stP st.stW .parkedAcq
                (fun _ => rfl) (fun _ => rfl) rfl rfl (by simp [hstE, didAcq]) (by simp [hstE])
                (fun _ hx => hx) h.pubConsistency
                (fun b h1 h2 h3 h4 => by rw [Function.update_of_ne h4]; exact h.othersNone b h1 h2 h3 h4)
                (fun q => by rw [Function.update_of_ne (actor_ne_engine q)]; exact h.pcP q)
                (by rw [Function.update_of_ne waiter_ne_engine]; exact h.pcW) (by simp [EngPC])
            | parkedAcq | done => rw [hstE] at hpcE; rw [hpcE] at hpc; cases hpc
            | afterAcq =>
              rw [hstE] at hpcE; rw [hpcE] at hpc; cases hpc
              have hSeg : seg = copyReadSeg := by simpa [launch] using hcode
              subst hSeg; cases hrun; dsimp only [copyReadSeg]
              have hNext : ((launch w).program engine).next .copyRead s.mem = .finish := by simp [launch]
              rw [hNext]; exact ⟨_, inv_eng_read h hstE⟩
          · rw [h.othersNone a ha0 ha1 haw hae] at hpc; cases hpc
  | @fire a e es k fin vs hpc _ hfg =>
    by_cases ha0 : a = actor Bool.false
    · subst ha0; exact inv_step_prod_fire h Bool.false hpc hfg
    · by_cases ha1 : a = actor Bool.true
      · subst ha1; exact inv_step_prod_fire h Bool.true hpc hfg
      · by_cases haw : a = waiter
        · subst haw; have hpcW := h.pcW
          cases hstW : st.stW with
          | beforeWait | afterWait => rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
          | done => rw [hstW] at hpcW; rcases hpcW with h1 | h1 <;> (rw [h1] at hpc; cases hpc)
          | parkedWait =>
            rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
            cases hfg with
            | cons _ _ _ hfire hrest =>
              cases hrest with
              | nil =>
                cases hfire with
                | wait _ _ _ _ _ v hread hen =>
                  subst hen; exact ⟨_, inv_wait_eq h hstW hread⟩
          | parkedRel =>
            rw [hstW] at hpcW; rw [hpcW] at hpc; cases hpc
            cases hfg with
            | cons _ _ _ hfire hrest =>
              cases hrest with
              | nil =>
                cases hfire with
                | bump _ _ old hread =>
                  have hNoRel : didRel st.stW = Bool.false := by simp [hstW, didRel]
                  have hm := h.markerVal; rw [hNoRel] at hm
                  have hr := hread (by decide)
                  change (s.mem.cell privateWord).readAs .nat = some old at hr
                  rw [hm] at hr; cases hr
                  exact ⟨_, inv_wait_rel h hstW⟩
        · by_cases hae : a = engine
          · subst hae; have hpcE := h.pcE
            cases hstE : st.stE with
            | beforeAcq | afterAcq | done => rw [hstE] at hpcE; rw [hpcE] at hpc; cases hpc
            | parkedAcq =>
              rw [hstE] at hpcE; rw [hpcE] at hpc; cases hpc
              cases hfg with
              | cons _ _ _ hfire hrest =>
                cases hrest with
                | nil =>
                  cases hfire with
                  | wait _ _ _ _ _ v hread hen => exact ⟨_, inv_eng_acq h hstE hread hen⟩
          · rw [h.othersNone a ha0 ha1 haw hae] at hpc; cases hpc

private theorem run_inv {w ambient values cs f} (hc : ClearedFlags ambient)
    (run : Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f) :
    Inv w ambient values f := by
  have go {s1 s2 cs} (h : Inv w ambient values s1) (r : Run (launch w) s1 cs s2) :
      Inv w ambient values s2 := by
    induction r with
    | nil => exact h
    | cons st _ ih => exact ih (inv_step h st)
  exact go ⟨_, init_inv w ambient values hc⟩ run

/-- Negative acceptance theorem (#165): on ANY reachable prefix starting from cleared
flags, while the tile counter is below its target (`< 2`), the reduce-scatter device
wait (`EQ 1` on `ready`) cannot fire, the copy-engine stream wait (`GE 1`) cannot fire,
and `engine` has not read either tile. -/
theorem no_early_consumer (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient) {cs f}
    (run : Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f)
    {n : Nat} (hcnt : f.mem.cell Overlap.counter = .of .nat n) (hlt : n < 2) :
    (¬ ∃ m ps v, Fire (launch w) f.toMachine waitEmit m ps v) ∧
    (¬ ∃ m ps v, Fire (launch w) f.toMachine acqEmit m ps v) ∧
    (∀ (j : Nat), f.history[j]? ≠ some (.segment engine readSet ∅)) := by
  obtain ⟨st, hi⟩ := run_inv hc run
  have hnotBoth : ¬ (didRmw (st.stP Bool.false) = Bool.true ∧ didRmw (st.stP Bool.true) = Bool.true) := by
    rintro ⟨h0, h1⟩
    have hcEq := hi.counterVal; rw [h0, h1] at hcEq
    have hnat : n = 2 := by simpa using congrArg (fun cell => cell.readAs .nat) (hcnt.symm.trans hcEq)
    omega
  have hPubFalse : st.pubFired = Bool.false := by
    cases hp : st.hasPub with
    | none => have c := hi.pubConsistency; rw [hp] at c; exact c.2
    | some q =>
      have c := hi.pubConsistency; rw [hp] at c
      cases q <;> exact (hnotBoth ⟨by first | exact c.1 | exact c.2.1, by first | exact c.1 | exact c.2.1⟩).elim
  have hReady0 : (f.mem.cell ready).readAs .nat = some 0 := by rw [hi.readyVal, hPubFalse]; rfl
  have hNoWait : didWait st.stW = Bool.false := by
    cases hw : didWait st.stW with
    | «false» => rfl
    | «true» => have := hi.waitNeedsPub hw; rw [hPubFalse] at this; cases this
  have hNoRel : didRel st.stW = Bool.false := by
    cases hstW : st.stW <;> rw [hstW] at hNoWait <;> simp [didWait, didRel] at hNoWait ⊢
  have hMark0 : (f.mem.cell privateWord).readAs .nat = some 0 := by rw [hi.markerVal, hNoRel]; rfl
  have hNoRead : st.stE ≠ .done := fun hd => by
    have := hi.acqNeedsRel (by rw [hd]; rfl); rw [hNoRel] at this; cases this
  refine ⟨MeshHandoff.zero_blocks (launch w) f.toMachine hReady0, ?_, hi.noReadBefore hNoRead⟩
  rintro ⟨m, ps, v, hf⟩
  cases hf with
  | wait _ _ _ _ _ val hread hen =>
    change (f.mem.cell privateWord).readAs .nat = some val at hread
    rw [hMark0] at hread; cases hread; exact absurd hen (by simp [Cmp.holds, book])

/-- Every completed run of `CombinedHandoff.launch w` records `engine`'s read segment. -/
theorem combined_completed_has_read (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient) {cs f}
    (run : Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f)
    (done_ : Complete f) :
    ∃ (readPos : Nat), f.history[readPos]? = some (.segment engine readSet ∅) := by
  obtain ⟨st, hi⟩ := run_inv hc run
  have hDoneE : st.stE = .done := by
    have hpc := hi.pcE; have hnone := done_.1 engine
    cases he : st.stE with
    | done => rfl
    | beforeAcq | parkedAcq | afterAcq => rw [he] at hpc; simp only [EngPC] at hpc; rw [hnone] at hpc; cases hpc
  obtain ⟨rIdx, _, hget, _, _⟩ := hi.readIdx hDoneE
  exact ⟨rIdx, hget⟩

/-- End-to-end happens-before in ONE committed run: for EVERY reachable schedule of
`CombinedHandoff.launch w` that reaches `engine`'s read, assuming
`Assumption.same_rank_current_stream_order MeshHandoff.use_`, BOTH producer CTAs'
`128 × 256` tile stores happen-before `engine`'s read in the same history. -/
theorem combined_hb (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient)
    (order : Assumption.same_rank_current_stream_order MeshHandoff.use_) {cs f}
    (run : Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f)
    {readPos : Nat} (hRead : f.history[readPos]? = some (.segment engine readSet ∅)) (p : Addr) :
    ∀ q : Bool, ∃ stPos ws,
      f.history[stPos]? = some (.segment (actor q) ∅ ws) ∧
      payload q ∈ ws ∧
      HB (launch w) f.history p stPos readPos := by
  obtain ⟨st, hi⟩ := run_inv hc run
  have hDoneE : st.stE = .done := by by_contra hne; exact hi.noReadBefore hne readPos hRead
  obtain ⟨rIdx, _, hgetR, hbefR, huniqR⟩ := hi.readIdx hDoneE
  have hEqR : readPos = rIdx := huniqR readPos hRead; subst hEqR
  have hAcqTrue : didAcq st.stE = Bool.true := by rw [hDoneE]; rfl
  have hRelTrue : didRel st.stW = Bool.true := hi.acqNeedsRel hAcqTrue
  have hWaitTrue : didWait st.stW = Bool.true := by
    cases hstW : st.stW <;> rw [hstW] at hRelTrue <;> simp [didRel, didWait] at hRelTrue ⊢
  have hPubTrue : st.pubFired = Bool.true := hi.waitNeedsPub hWaitTrue
  obtain ⟨aIdx, _, hgetA, hbefA, _⟩ := hi.acqIdx hAcqTrue
  obtain ⟨relIdx, _, hgetRel, hbefRel, _⟩ := hi.relIdx hRelTrue
  obtain ⟨eqIdx, _, hgetEq, hbefEq, _⟩ := hi.eqIdx hWaitTrue
  obtain ⟨qPub, setIdx, hPubEq, _, hgetSet, hbefSet, _⟩ := hi.setIdx hPubTrue
  obtain ⟨i1, i2, _, _, hget1, hget2, hrfCnt⟩ := hi.rmwOrder qPub hPubEq
  have hRmwBoth : didRmw (st.stP qPub) = Bool.true ∧ didRmw (st.stP (!qPub)) = Bool.true := by
    have c := hi.pubConsistency; rw [hPubEq] at c; exact ⟨c.1, c.2.1⟩
  have hStoreBoth : ∀ q, didStore (st.stP q) = Bool.true := fun q => by
    have hr : didRmw (st.stP q) = Bool.true := by
      by_cases hq : q = qPub
      · subst hq; exact hRmwBoth.1
      · rw [bool_eq_not hq]; exact hRmwBoth.2
    cases hs : st.stP q <;> rw [hs] at hr <;> simp [didRmw, didStore] at hr ⊢
  have hA_R : HB (launch w) f.history p aIdx readPos :=
    .single ⟨.issued engine acqEmit, .segment engine readSet ∅, hgetA, hgetR, hbefR aIdx hgetA, Or.inl ⟨engine, rfl, rfl⟩⟩
  let g : GuardedHistory (launch w) MeshHandoff.use_ MeshHandoff.book
      (MeshHandoff.book.plan MeshHandoff.use_) f aIdx := {
    source := .pinned order MeshHandoff.eligible.2
    initial := atStoreCut ambient values
    schedule := cs
    run := run
    initialZero := by change (ambient.cell privateWord).readAs .nat = some 0; rw [hc.markerZero]; rfl
    completionAt := fun _ => eqIdx
    releaseAt := fun _ => relIdx
    beforeRelease := fun _ _ => hbefRel eqIdx hgetEq
    atCompletion := fun x hmem => by
      have heq : x = (waiter, MeshHandoff.book.release) := by simpa [MeshHandoff.book, Bookkeeping.plan] using hmem
      subst heq; exact ⟨_, hgetEq, rfl⟩
    beforeWait := fun _ _ => hbefA relIdx hgetRel
    atRelease := fun x hmem => by
      have heq : x = (waiter, MeshHandoff.book.release) := by simpa [MeshHandoff.book, Bookkeeping.plan] using hmem
      subst heq; exact hgetRel
    atWait := hgetA
  }
  have hOnly : ∀ occ ∈ f.history.take aIdx, occ.onlyAddsTo (.word privateWord) :=
    fun occ hmem => occ_onlyAddsTo_private (hi.allClass occ (List.mem_of_mem_take hmem))
  have hEq_A : HB (launch w) f.history p eqIdx aIdx :=
    sourceCompletion MeshHandoff.use_ MeshHandoff.book (MeshHandoff.book.plan MeshHandoff.use_) g
      hOnly p waiter (by simp [MeshHandoff.book])
  obtain ⟨_, hrfReady⟩ := hbefEq qPub setIdx hgetSet
  have hSet_Eq : HB (launch w) f.history p setIdx eqIdx := by
    apply SyncEdge.hb_of_readsFrom (c := .word ready) (m := .atomic .gpu .release)
      (rel := (actor qPub, Publication.set 0 0)) (acq := (waiter, acquire))
    · exact ⟨_, _, _, rfl, rfl, by
        cases qPub <;> simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires,
          actor, Overlap.worker, pidFor, waiter, Agent.rankOf]⟩
    · change (f.history[setIdx]? >>= Occurrence.event?) = _; rw [hgetSet]; rfl
    · change (f.history[eqIdx]? >>= Occurrence.event?) = _; rw [hgetEq]; rfl
    · rfl
    · exact hrfReady
  have hI2_Set : HB (launch w) f.history p i2 setIdx :=
    .single ⟨_, _, hget2, hgetSet, hbefSet i2 hget2, Or.inl ⟨actor qPub, rfl, rfl⟩⟩
  have hI1_I2 : HB (launch w) f.history p i1 i2 := by
    apply SyncEdge.hb_of_readsFrom (c := .word Overlap.counter) (m := .atomic .gpu .acqRel)
      (rel := (actor (!qPub), update 0 0)) (acq := (actor qPub, update 0 0))
    · exact ⟨_, _, _, rfl, rfl, by
        cases qPub <;> simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires,
          actor, Overlap.worker, pidFor, Agent.rankOf]⟩
    · change (f.history[i1]? >>= Occurrence.event?) = _; rw [hget1]; rfl
    · change (f.history[i2]? >>= Occurrence.event?) = _; rw [hget2]; rfl
    · rfl
    · exact hrfCnt
  intro q
  obtain ⟨stPos, ws, _, hgetSt, hpSt, _, _⟩ := hi.storeIdx q (hStoreBoth q)
  have hwsNe : ws ≠ ∅ := fun hemp => by rw [hemp] at hpSt; exact hpSt
  by_cases hq : q = qPub
  · subst hq
    obtain ⟨r2, _, _, hbefR2, huniqR2⟩ := hi.rmwIdx q hRmwBoth.1
    have hi2Eq : i2 = r2 := huniqR2 i2 hget2; subst hi2Eq
    have hSt_I2 : HB (launch w) f.history p stPos i2 :=
      .single ⟨_, _, hgetSt, hget2, hbefR2 stPos ws hgetSt hwsNe, Or.inl ⟨actor q, rfl, rfl⟩⟩
    exact ⟨stPos, ws, hgetSt, hpSt, ((hSt_I2.trans hI2_Set).trans hSet_Eq).trans (hEq_A.trans hA_R)⟩
  · have hqNot := bool_eq_not hq; subst hqNot
    obtain ⟨r1, _, _, hbefR1, huniqR1⟩ := hi.rmwIdx (!qPub) hRmwBoth.2
    have hi1Eq : i1 = r1 := huniqR1 i1 hget1; subst hi1Eq
    have hSt_I1 : HB (launch w) f.history p stPos i1 :=
      .single ⟨_, _, hgetSt, hget1, hbefR1 stPos ws hgetSt hwsNe, Or.inl ⟨actor (!qPub), rfl, rfl⟩⟩
    exact ⟨stPos, ws, hgetSt, hpSt, (((hSt_I1.trans hI1_I2).trans hI2_Set).trans hSet_Eq).trans (hEq_A.trans hA_R)⟩

private inductive AccessCat (addr : Addr) (ka : AccessKind) (ma : Mode) (occ : Occurrence) : Prop
  | gpuAtomic (hm : ∃ o, ma = .atomic .gpu o) (ha : addr = Overlap.counter ∨ addr = ready ∨ addr = privateWord)
  | tileStore (q : Bool) (ws : Set Addr) (hocc : occ = .segment (actor q) ∅ ws) (hmem : addr ∈ ws)
      (hk : ka = .store) (hcell : ∃ (r : Fin 128) (c : Fin 256), addr = Overlap.dataCell (r.val * 512 + (column q + c.val)))
  | engRead (hocc : occ = .segment engine readSet ∅) (hmem : addr ∈ readSet) (hk : ka = .load)

/-- All-schedule data-race freedom for `CombinedHandoff.launch w` under `same_rank_current_stream_order`. -/
theorem combined_drf (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient)
    (order : Assumption.same_rank_current_stream_order MeshHandoff.use_) :
    DRF (launch w) (atStoreCut ambient values) := by
  intro cs f run hrace
  obtain ⟨i, j, x, y, addr, k, k', m, m', hij, hxi, hyj, haccX, haccY, hwr, hnotAt, hnoHB⟩ := hrace
  obtain ⟨st, hi⟩ := run_inv hc run
  have classify {occ : Occurrence} {ka : AccessKind} {ma : Mode}
      (hocc : OccClass occ) (hacc : occ.access addr ka ma) : AccessCat addr ka ma occ := by
    cases hocc with
    | emptySeg _ h => subst h; cases ka <;> cases ma <;> simp [Occurrence.access] at hacc
    | storeSeg q ws h hws =>
      subst h; cases ka <;> cases ma <;> simp [Occurrence.access] at hacc
      exact .tileStore q ws rfl hacc rfl (hws addr hacc)
    | rmwOcc q h =>
      subst h; simp [Occurrence.access, rmw_event, update, Event.accesses] at hacc
      exact .gpuAtomic ⟨.acqRel, hacc.2.2⟩ (Or.inl hacc.2.1)
    | setOcc q h =>
      subst h; simp [Occurrence.access, signal, Publication.set, Event.accesses, Bump.accesses] at hacc
      exact .gpuAtomic ⟨.release, hacc.2.2⟩ (Or.inr (Or.inl hacc.2.1))
    | waitOcc h =>
      subst h; simp [Occurrence.access, waitEmit, acquire, Event.accesses] at hacc
      exact .gpuAtomic ⟨.acquire, hacc.2.2⟩ (Or.inr (Or.inl hacc.2.1))
    | relOcc h =>
      subst h; simp [Occurrence.access, relEmit, book, Bookkeeping.release, Event.accesses, Bump.accesses] at hacc
      exact .gpuAtomic ⟨.release, hacc.2.2⟩ (Or.inr (Or.inr hacc.2.1))
    | acqOcc h =>
      subst h; simp [Occurrence.access, acqEmit, book, Bookkeeping.acquire, Event.accesses] at hacc
      exact .gpuAtomic ⟨.acquire, hacc.2.2⟩ (Or.inr (Or.inr hacc.2.1))
    | readSeg h =>
      subst h; cases ka <;> cases ma <;> simp [Occurrence.access] at hacc
      exact .engRead rfl hacc rfl
  rcases classify (hi.allClass x (List.mem_of_getElem? hxi)) haccX with
      ⟨⟨ox, rfl⟩, hax⟩ | ⟨qx, wsx, rfl, hmx, rfl, rx, cx, hax⟩ | ⟨rfl, hmx, rfl⟩ <;>
    rcases classify (hi.allClass y (List.mem_of_getElem? hyj)) haccY with
      ⟨⟨oy, rfl⟩, hay⟩ | ⟨qy, wsy, rfl, hmy, rfl, ry, cy, hay⟩ | ⟨rfl, hmy, rfl⟩
  · have hrx : x.owner.rankOf = 0 := by
      cases hi.allClass x (List.mem_of_getElem? hxi) with
      | emptySeg _ h | storeSeg _ _ h _ | readSeg h => subst h; cases k <;> simp [Occurrence.access] at haccX
      | rmwOcc q h => subst h; cases q <;> rfl
      | setOcc q h => subst h; cases q <;> rfl
      | waitOcc h | relOcc h | acqOcc h => subst h; rfl
    have hry : y.owner.rankOf = 0 := by
      cases hi.allClass y (List.mem_of_getElem? hyj) with
      | emptySeg _ h | storeSeg _ _ h _ | readSeg h => subst h; cases k' <;> simp [Occurrence.access] at haccY
      | rmwOcc q h => subst h; cases q <;> rfl
      | setOcc q h => subst h; cases q <;> rfl
      | waitOcc h | relOcc h | acqOcc h => subst h; rfl
    exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, hrx, hry])
  · rcases hax with rfl | rfl | rfl <;>
      (have hr := congrArg Addr.region hay; simp [Overlap.counter, ready, privateWord, Publication.word, Overlap.dataCell] at hr)
  · rcases hmy with hmy | hmy <;> rcases hax with hax | hax | hax <;>
      (have := hmy.symm.trans hax; simp [payload, Overlap.dataCell, Overlap.counter, ready, privateWord, Publication.word] at this)
  · rcases hay with rfl | rfl | rfl <;>
      (have hr := congrArg Addr.region hax; simp [Overlap.counter, ready, privateWord, Publication.word, Overlap.dataCell] at hr)
  · by_cases hq : qx = qy
    · subst hq
      have hwsxNe : wsx ≠ ∅ := fun he => by rw [he] at hmx; exact hmx
      have hwsyNe : wsy ≠ ∅ := fun he => by rw [he] at hmy; exact hmy
      have hds : didStore (st.stP qx) = Bool.true := by
        cases hq' : didStore (st.stP qx) with
        | «true» => rfl
        | «false» => exact (hwsxNe (hi.noStoreBefore qx hq' i wsx hxi)).elim
      obtain ⟨_, _, _, _, _, _, huniq⟩ := hi.storeIdx qx hds
      have h1 := huniq i wsx hxi hwsxNe; have h2 := huniq j wsy hyj hwsyNe; omega
    · have hqy := bool_eq_not (Ne.symm hq); rw [hqy] at hay; exact prod_tiles_disjoint (hax.symm.trans hay)
  · obtain ⟨stPos, ws, hgetSt, hpSt, hhb⟩ := combined_hb w ambient values hc order run hyj addr qx
    have hwsxNe : wsx ≠ ∅ := fun he => by rw [he] at hmx; exact hmx
    have hds : didStore (st.stP qx) = Bool.true := by
      cases hq' : didStore (st.stP qx) with
      | «true» => rfl
      | «false» => exact (hwsxNe (hi.noStoreBefore qx hq' i wsx hxi)).elim
    obtain ⟨_, _, _, _, _, _, huniq⟩ := hi.storeIdx qx hds
    have hwsNe : ws ≠ ∅ := fun he => by rw [he] at hpSt; exact hpSt
    have : i = stPos := (huniq i wsx hxi hwsxNe).trans (huniq stPos ws hgetSt hwsNe).symm
    subst this; exact hnoHB hhb
  · rcases hmx with hmx | hmx <;> rcases hay with hay | hay | hay <;>
      (have := hmx.symm.trans hay; simp [payload, Overlap.dataCell, Overlap.counter, ready, privateWord, Publication.word] at this)
  · obtain ⟨stPos, ws, hgetSt, hpSt, hhb⟩ := combined_hb w ambient values hc order run hxi addr qy
    have hwsyNe : wsy ≠ ∅ := fun he => by rw [he] at hmy; exact hmy
    have hds : didStore (st.stP qy) = Bool.true := by
      cases hq' : didStore (st.stP qy) with
      | «true» => rfl
      | «false» => exact (hwsyNe (hi.noStoreBefore qy hq' j wsy hyj)).elim
    obtain ⟨_, _, _, _, _, _, huniq⟩ := hi.storeIdx qy hds
    have hwsNe : ws ≠ ∅ := fun he => by rw [he] at hpSt; exact hpSt
    have h1 := huniq j wsy hyj hwsyNe; have h2 := huniq stPos ws hgetSt hwsNe
    have hlt := HB.lt hhb; omega
  · simp [AccessKind.writes] at hwr

private theorem no_inFlight_of_inv {w ambient values st s} (hi : InvAt w ambient values st s) :
    ∀ p, ¬ InFlight s.trace p := by
  intro p ⟨t, hpos, _⟩
  have hzero : s.trace.countP (fun z => decide (z.2 = Event.initiate t)) = 0 := by
    refine List.countP_eq_zero.mpr ?_
    intro z hz
    obtain ⟨occ, hocc, hsome⟩ := List.mem_filterMap.mp hz
    cases hi.allClass occ hocc with
    | emptySeg _ h | storeSeg _ _ h _ | readSeg h => subst h; simp [Occurrence.event?] at hsome
    | rmwOcc _ h => subst h; simp [Occurrence.event?, rmw_event, rmw_actor, update] at hsome; subst hsome; simp
    | setOcc _ h => subst h; simp [Occurrence.event?, signal, Publication.set] at hsome; subst hsome; simp
    | waitOcc h => subst h; simp [Occurrence.event?, waitEmit, acquire] at hsome; subst hsome; simp
    | relOcc h => subst h; simp [Occurrence.event?, relEmit, book, Bookkeeping.release] at hsome; subst hsome; simp
    | acqOcc h => subst h; simp [Occurrence.event?, acqEmit, book, Bookkeeping.acquire] at hsome; subst hsome; simp
  unfold Transfer.pending at hpos; omega

/-- Unconditional fault freedom for every reachable state of `CombinedHandoff.launch w`. -/
theorem combined_no_fault (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient) {cs f}
    (run : Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f) :
    ¬ Fault (launch w) f := by
  obtain ⟨st, hi⟩ := run_inv hc run
  have hNoFlight := no_inFlight_of_inv hi
  have hNoPend : ∀ x, ¬ PendingFence f.toMachine x := by rintro _ (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> (rw [hi.pendingEmpty] at hm; cases hm)
  rintro (⟨a, cursor, hpc, hnoStep, hnotBlk⟩ | ⟨o, ho, _⟩)
  · by_cases ha0 : a = actor Bool.false
    · subst ha0
      have hpcq := hi.pcP Bool.false
      cases hstq : st.stP Bool.false <;> rw [hstq] at hpcq
      · rw [hpcq] at hpc; cases hpc
        have hLive := hi.liveBefore Bool.false hstq
        obtain ⟨mem', hrun⟩ := runs hLive.1 (values Bool.false) hLive.2
        exact hnoStep ⟨_, step.segment (seg := storeSegment Bool.false) hpcq (by simp [launch]) rfl
          (fun p hp => by
            rw [reads_empty, Set.empty_union] at hp
            obtain ⟨_, _, rfl⟩ := (writes_iff hLive.1).mp hp; exact ⟨⟨trivial, Or.inl rfl⟩, hNoFlight _⟩) hrun⟩
      · rw [hpcq] at hpc; cases hpc
        have hfg : FireGroup (launch w) (actor Bool.false) f.toMachine [rmw Bool.false] _ _ :=
          FireGroup.cons
            (fun _ p _ hp => by simp [rmw_event, update, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hNoFlight p) (hNoPend _)
            (Fire.update (actor Bool.false) Overlap.counter (.atomic .gpu .acqRel) (transform (pidFor Bool.false) 0)) (.nil _)
        exact hnoStep ⟨_, step.fire hpcq (by intro x hx; simp at hx; subst x; decide) hfg⟩
      · rw [hpcq.2] at hpc; cases hpc
        exact hnoStep ⟨_, step.segment (seg := idleSeg (actor Bool.false)) hpcq.2 (by simp [launch]) rfl (by simp [idleSeg]) rfl⟩
      · rw [hpcq.2] at hpc; cases hpc
        have hfg : FireGroup (launch w) (actor Bool.false) f.toMachine [signal Bool.false] _ _ :=
          FireGroup.cons
            (fun _ p _ hp => by simp [signal, Publication.set, Event.accesses, Bump.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hNoFlight p) (hNoPend _)
            (Fire.bump (actor Bool.false) _ 0 (fun hx => by cases hx)) (.nil _)
        exact hnoStep ⟨_, step.fire hpcq.2 (by intro x hx; simp at hx; subst x; decide) hfg⟩
      · rcases hpcq.2 with hstop | hnone
        · rw [hstop] at hpc; cases hpc
          exact hnoStep ⟨_, step.segment (seg := idleSeg (actor Bool.false)) hstop (by simp [launch]) rfl (by simp [idleSeg]) rfl⟩
        · rw [hnone] at hpc; cases hpc
    · by_cases ha1 : a = actor Bool.true
      · subst ha1
        have hpcq := hi.pcP Bool.true
        cases hstq : st.stP Bool.true <;> rw [hstq] at hpcq
        · rw [hpcq] at hpc; cases hpc
          have hLive := hi.liveBefore Bool.true hstq
          obtain ⟨mem', hrun⟩ := runs hLive.1 (values Bool.true) hLive.2
          exact hnoStep ⟨_, step.segment (seg := storeSegment Bool.true) hpcq (by simp [launch]) rfl
            (fun p hp => by
              rw [reads_empty, Set.empty_union] at hp
              obtain ⟨_, _, rfl⟩ := (writes_iff hLive.1).mp hp; exact ⟨⟨trivial, Or.inl rfl⟩, hNoFlight _⟩) hrun⟩
        · rw [hpcq] at hpc; cases hpc
          have hfg : FireGroup (launch w) (actor Bool.true) f.toMachine [rmw Bool.true] _ _ :=
            FireGroup.cons
              (fun _ p _ hp => by simp [rmw_event, update, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
              (fun _ p _ _ => hNoFlight p) (hNoPend _)
              (Fire.update (actor Bool.true) Overlap.counter (.atomic .gpu .acqRel) (transform (pidFor Bool.true) 0)) (.nil _)
          exact hnoStep ⟨_, step.fire hpcq (by intro x hx; simp at hx; subst x; decide) hfg⟩
        · rw [hpcq.2] at hpc; cases hpc
          exact hnoStep ⟨_, step.segment (seg := idleSeg (actor Bool.true)) hpcq.2 (by simp [launch]) rfl (by simp [idleSeg]) rfl⟩
        · rw [hpcq.2] at hpc; cases hpc
          have hfg : FireGroup (launch w) (actor Bool.true) f.toMachine [signal Bool.true] _ _ :=
            FireGroup.cons
              (fun _ p _ hp => by simp [signal, Publication.set, Event.accesses, Bump.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
              (fun _ p _ _ => hNoFlight p) (hNoPend _)
              (Fire.bump (actor Bool.true) _ 0 (fun hx => by cases hx)) (.nil _)
          exact hnoStep ⟨_, step.fire hpcq.2 (by intro x hx; simp at hx; subst x; decide) hfg⟩
        · rcases hpcq.2 with hstop | hnone
          · rw [hstop] at hpc; cases hpc
            exact hnoStep ⟨_, step.segment (seg := idleSeg (actor Bool.true)) hstop (by simp [launch]) rfl (by simp [idleSeg]) rfl⟩
          · rw [hnone] at hpc; cases hpc
      · by_cases haw : a = waiter
        · subst haw
          have hpcW := hi.pcW
          cases hstW : st.stW <;> rw [hstW] at hpcW <;> simp only [WaitPC] at hpcW
          · rw [hpcW] at hpc; cases hpc
            exact hnoStep ⟨_, step.segment (l := launch w) (seg := idleSeg waiter) hpcW rfl rfl (by simp [idleSeg]) rfl⟩
          · rw [hpcW] at hpc; cases hpc
            cases hpf : st.pubFired with
            | «true» =>
              have hR1 : (f.mem.cell ready).readAs .nat = some 1 := by rw [hi.readyVal, hpf]; rfl
              have hfg : FireGroup (launch w) waiter f.toMachine [waitEmit] _ _ :=
                FireGroup.cons
                  (fun _ p _ hp => by simp [waitEmit, acquire, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
                  (fun _ p _ _ => hNoFlight p) (hNoPend _)
                  (Fire.wait waiter (.word ready) .eq 1 (.atomic .gpu .acquire) 1 hR1 rfl) (.nil _)
              exact hnoStep ⟨_, step.fire hpcW (by intro x hx; simp at hx; subst x; decide) hfg⟩
            | «false» =>
              have hR0 : (f.mem.cell ready).readAs .nat = some 0 := by rw [hi.readyVal, hpf]; rfl
              exact hnotBlk ⟨(by intro x hx; simp at hx; subst x; decide),
                ⟨[], waitEmit, [], f.toMachine, [], rfl, .nil _,
                  (fun _ p _ hp => by simp [waitEmit, acquire, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩),
                  (fun _ p _ _ => hNoFlight p),
                  Or.inr ⟨.word ready, .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl, hR0, by simp [Cmp.holds]⟩⟩⟩
          · rw [hpcW] at hpc; cases hpc
            exact hnoStep ⟨_, step.segment (l := launch w) (seg := idleSeg waiter) hpcW rfl rfl (by simp [idleSeg]) rfl⟩
          · rw [hpcW] at hpc; cases hpc
            have hM0 : (f.mem.cell privateWord).readAs .nat = some 0 := by rw [hi.markerVal, hstW]; rfl
            have hfg : FireGroup (launch w) waiter f.toMachine [relEmit] _ _ :=
              FireGroup.cons
                (fun _ p _ hp => by simp [relEmit, book, Bookkeeping.release, Event.accesses, Bump.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
                (fun _ p _ _ => hNoFlight p) (hNoPend _)
                (Fire.bump waiter _ 0 (fun _ => hM0)) (.nil _)
            exact hnoStep ⟨_, step.fire hpcW (by intro x hx; simp at hx; subst x; decide) hfg⟩
          · rcases hpcW with hstop | hnone
            · rw [hstop] at hpc; cases hpc
              exact hnoStep ⟨_, step.segment (l := launch w) (seg := idleSeg waiter) hstop rfl rfl (by simp [idleSeg]) rfl⟩
            · rw [hnone] at hpc; cases hpc
        · by_cases hae : a = engine
          · subst hae
            have hpcE := hi.pcE
            cases hstE : st.stE <;> rw [hstE] at hpcE <;> simp only [EngPC] at hpcE
            · rw [hpcE] at hpc; cases hpc
              exact hnoStep ⟨_, step.segment (l := launch w) (seg := idleSeg engine) hpcE rfl rfl (by simp [idleSeg]) rfl⟩
            · rw [hpcE] at hpc; cases hpc
              cases hrel : didRel st.stW with
              | «true» =>
                have hM1 : (f.mem.cell privateWord).readAs .nat = some 1 := by rw [hi.markerVal, hrel]; rfl
                have hfg : FireGroup (launch w) engine f.toMachine [acqEmit] _ _ :=
                  FireGroup.cons
                    (fun _ p _ hp => by simp [acqEmit, book, Bookkeeping.acquire, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩)
                    (fun _ p _ _ => hNoFlight p) (hNoPend _)
                    (Fire.wait engine (.word privateWord) .ge 1 (.atomic .gpu .acquire) 1 hM1 (Nat.le_refl _)) (.nil _)
                exact hnoStep ⟨_, step.fire hpcE (by intro x hx; simp at hx; subst x; decide) hfg⟩
              | «false» =>
                have hM0 : (f.mem.cell privateWord).readAs .nat = some 0 := by rw [hi.markerVal, hrel]; rfl
                exact hnotBlk ⟨(by intro x hx; simp at hx; subst x; decide),
                  ⟨[], acqEmit, [], f.toMachine, [], rfl, .nil _,
                    (fun _ p _ hp => by simp [acqEmit, book, Bookkeeping.acquire, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩),
                    (fun _ p _ _ => hNoFlight p),
                    Or.inr ⟨.word privateWord, .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, hM0, by simp [Cmp.holds]⟩⟩⟩
            · rw [hpcE] at hpc; cases hpc
              exact hnoStep ⟨_, step.segment (l := launch w) (seg := copyReadSeg) hpcE rfl rfl
                (fun p hp => by
                  simp only [copyReadSeg, Set.union_empty, readSet] at hp
                  rcases hp with rfl | rfl <;> exact ⟨⟨trivial, Or.inl rfl⟩, hNoFlight _⟩) rfl⟩
            · rw [hpcE] at hpc; cases hpc
          · rw [hi.othersNone a ha0 ha1 haw hae] at hpc; cases hpc
  · rw [hi.pendingEmpty] at ho; cases ho

/-- Every completed schedule yields both published BF16 tile representatives and final
synchronization words (`counter = 2`, `ready = 1`, `privateWord = 1`). -/
theorem combined_post (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient) {cs f}
    (run : Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f)
    (done_ : Complete f) :
    f.mem.cell (payload Bool.false) = firstValue (values Bool.false) ∧
    f.mem.cell (payload Bool.true) = firstValue (values Bool.true) ∧
    f.mem.cell Overlap.counter = .of .nat 2 ∧
    f.mem.cell ready = .of .nat 1 ∧
    f.mem.cell privateWord = .of .nat 1 := by
  obtain ⟨st, hi⟩ := run_inv hc run
  have hDoneP : ∀ q, st.stP q = .done := fun q => by
    have hpc := hi.pcP q; have hnone := done_.1 (actor q)
    cases hq : st.stP q with
    | done => rfl
    | beforeStore | parkedRmw => rw [hq] at hpc; rw [hnone] at hpc; cases hpc
    | afterRmw | parkedSet => rw [hq] at hpc; rw [hnone] at hpc; cases hpc.2
  have hDoneW : st.stW = .done := by
    have hpc := hi.pcW; have hnone := done_.1 waiter
    cases hw : st.stW with
    | done => rfl
    | beforeWait | parkedWait | afterWait | parkedRel =>
      rw [hw] at hpc; simp only [WaitPC] at hpc; rw [hnone] at hpc; cases hpc
  have hPubTrue : st.pubFired = Bool.true := hi.waitNeedsPub (by rw [hDoneW]; rfl)
  refine ⟨hi.storedVal Bool.false (by rw [hDoneP]; rfl), hi.storedVal Bool.true (by rw [hDoneP]; rfl),
    by simpa [hDoneP, didRmw] using hi.counterVal,
    by simpa [hPubTrue] using hi.readyVal,
    by simpa [hDoneW, didRel] using hi.markerVal⟩

/-- All-schedule `ImplementsAll` for the combined 4-actor handoff launch. -/
theorem combined_implements_all (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient)
    (order : Assumption.same_rank_current_stream_order MeshHandoff.use_) :
    ImplementsAll (launch w) (atStoreCut ambient values) (fun f =>
      f.mem.cell (payload Bool.false) = firstValue (values Bool.false) ∧
      f.mem.cell (payload Bool.true) = firstValue (values Bool.true) ∧
      f.mem.cell Overlap.counter = .of .nat 2 ∧
      f.mem.cell ready = .of .nat 1 ∧
      f.mem.cell privateWord = .of .nat 1) :=
  ⟨⟨sound_launch w, combined_drf w ambient values hc order,
    fun _ _ run => combined_no_fault w ambient values hc run⟩,
   fun _ _ run done_ => combined_post w ambient values hc run done_⟩

-- Fast stage-from-PC uniqueness helpers for `CanCompleteFromEveryPrefix`
private def remProd (st : ProdStage) (pc : Option (Dist.Cursor PC)) : Nat :=
  match st with
  | .beforeStore => 5 | .parkedRmw => 4 | .afterRmw => 3 | .parkedSet => 2
  | .done => match pc with | some _ => 1 | none => 0

private def remWait (st : WaitStage) (pc : Option (Dist.Cursor PC)) : Nat :=
  match st with
  | .beforeWait => 5 | .parkedWait => 4 | .afterWait => 3 | .parkedRel => 2
  | .done => match pc with | some _ => 1 | none => 0

private def remEng : EngStage → Nat | .beforeAcq => 3 | .parkedAcq => 2 | .afterAcq => 1 | .done => 0

private def remTotal (st : InvState) (s : Config PC) : Nat :=
  remProd (st.stP Bool.false) (s.pc (actor Bool.false)) +
  remProd (st.stP Bool.true) (s.pc (actor Bool.true)) +
  remWait st.stW (s.pc waiter) + remEng st.stE

private theorem prod_stage_eq_of_pc {w ambient values st st' s s'}
    (h : InvAt w ambient values st s) (h' : InvAt w ambient values st' s') (q : Bool)
    (heq : s'.pc (actor q) = s.pc (actor q)) : st'.stP q = st.stP q := by
  have h1 := h.pcP q; have h2 := h'.pcP q
  rw [heq] at h2
  have contra : ∀ {e1 e2 : Emission} {k1 k2 : List (Option MemCell) → PC},
      some (Dist.Cursor.waiting e1 [] k1) = some (Dist.Cursor.waiting e2 [] k2) → e1 = e2 := fun hh => by
    have h' := Option.some.inj hh; injection h'
  cases s1 : st.stP q <;> cases s2 : st'.stP q <;> rw [s1] at h1 <;> rw [s2] at h2
  all_goals first
    | rfl
    | (have := h1.symm.trans h2; cases this)
    | (have := h1.symm.trans h2.2; cases this)
    | (have := h1.2.symm.trans h2; cases this)
    | (have := h1.2.symm.trans h2.2; cases this)
    | (rcases h1.2 with a | a <;> (first | have := a.symm.trans h2 | have := a.symm.trans h2.2) <;> cases this)
    | (rcases h2.2 with a | a <;> (first | have := h1.symm.trans a | have := h1.2.symm.trans a) <;> cases this)


private theorem wait_stage_eq_of_pc {w ambient values st st' s s'}
    (h : InvAt w ambient values st s) (h' : InvAt w ambient values st' s')
    (heq : s'.pc waiter = s.pc waiter) : st'.stW = st.stW := by
  have h1 := h.pcW; have h2 := h'.pcW
  rw [heq] at h2
  have contra : ∀ {e1 e2 : Emission} {k1 k2 : List (Option MemCell) → PC},
      some (Dist.Cursor.waiting e1 [] k1) = some (Dist.Cursor.waiting e2 [] k2) → e1 = e2 := fun hh => by
    have h' := Option.some.inj hh; injection h'
  cases w1 : st.stW <;> cases w2 : st'.stW <;> rw [w1] at h1 <;> rw [w2] at h2 <;> simp only [WaitPC] at h1 h2
  all_goals first
    | rfl
    | (have := h1.symm.trans h2; cases this)
    | (rcases h1 with a | a <;> have := a.symm.trans h2 <;> cases this)
    | (rcases h2 with a | a <;> have := h1.symm.trans a <;> cases this)


private theorem eng_stage_eq_of_pc {w ambient values st st' s s'}
    (h : InvAt w ambient values st s) (h' : InvAt w ambient values st' s')
    (heq : s'.pc engine = s.pc engine) : st'.stE = st.stE := by
  have h1 := h.pcE; have h2 := h'.pcE
  cases e1 : st.stE <;> cases e2 : st'.stE <;> rw [e1] at h1 <;> rw [e2] at h2 <;> simp only [EngPC] at h1 h2
  all_goals first | rfl | (rw [heq, h1] at h2; cases h2)

/-- Every non-complete state satisfying `Inv` can take a single legal step decreasing `remTotal`. -/
private theorem progress_step {w ambient values st s} (h : InvAt w ambient values st s) (hNotDone : ¬ Complete s) :
    ∃ c s' st', step (launch w) s c s' ∧ InvAt w ambient values st' s' ∧ remTotal st' s' < remTotal st s := by
  have hNoFlight := no_inFlight_of_inv h
  have advProd : ∀ q : Bool, s.pc (actor q) ≠ none →
      ∃ s' st', step (launch w) s (.agent (actor q)) s' ∧
        InvAt w ambient values st' s' ∧ remTotal st' s' < remTotal st s := by
    intro q hne
    have finishRem : ∀ {s'} (hst : step (launch w) s (.agent (actor q)) s'),
        s'.pc (actor (!q)) = s.pc (actor (!q)) → s'.pc waiter = s.pc waiter → s'.pc engine = s.pc engine →
        (∀ {st'}, InvAt w ambient values st' s' → remProd (st'.stP q) (s'.pc (actor q)) < remProd (st.stP q) (s.pc (actor q))) →
        ∃ s'' st', step (launch w) s (.agent (actor q)) s'' ∧ InvAt w ambient values st' s'' ∧ remTotal st' s'' < remTotal st s := by
      intro s' hst hpo hpw hpe hdec
      obtain ⟨st', h'⟩ := inv_step ⟨st, h⟩ hst
      have h1 := prod_stage_eq_of_pc h h' (!q) hpo
      have h2 := wait_stage_eq_of_pc h h' hpw
      have h3 := eng_stage_eq_of_pc h h' hpe
      have h4 := hdec h'
      refine ⟨s', st', hst, h', ?_⟩
      unfold remTotal
      cases q <;> simp_all
    have hpcq := h.pcP q
    cases hstq : st.stP q with
    | beforeStore =>
      rw [hstq] at hpcq; have hLive := h.liveBefore q hstq
      obtain ⟨mem', hrun⟩ := runs hLive.1 (values q) hLive.2
      have hst : step (launch w) s (.agent (actor q)) _ :=
        step.segment (seg := storeSegment q) hpcq (by simp [launch]) rfl (fun p hp => by
          rw [reads_empty, Set.empty_union] at hp
          obtain ⟨_, _, rfl⟩ := (writes_iff hLive.1).mp hp; exact ⟨⟨trivial, Or.inl rfl⟩, hNoFlight _⟩) hrun
      exact finishRem hst (by dsimp only; exact Function.update_of_ne (actor_ne_not q).symm _ _)
        (by dsimp only; exact Function.update_of_ne (actor_ne_waiter q).symm _ _) (by dsimp only; exact Function.update_of_ne (actor_ne_engine q).symm _ _) (fun {st'} h' => by
          have hqNext : ((launch w).program (actor q)).next (.tile q) s.mem = .emitGroup (rmw q) [] (resume q) := by
            simp [launch]
          have hpcq' := h'.pcP q; simp only [hqNext, Next.cursor, Function.update_self] at hpcq'
          cases hx : st'.stP q <;> rw [hx] at hpcq' <;> simp [remProd, hstq] at hpcq' ⊢
          try exact (rmw_ne_signal q q hpcq'.2).elim)
    | parkedRmw =>
      rw [hstq] at hpcq
      have hfg : FireGroup (launch w) (actor q) s.toMachine [rmw q]
          ⟨w.put s.mem Overlap.counter (transform (pidFor q) 0 (s.mem.cell Overlap.counter)),
           s.history ++ [.issued (actor q) (rmw q)], s.pending⟩ [some (s.mem.cell Overlap.counter)] := by
        apply FireGroup.cons
        · intro _ p _ hp; simp [rmw_event, update, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
        · intro _ p _ _; exact hNoFlight p
        · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> (rw [h.pendingEmpty] at hm; cases hm)
        · exact Fire.update (actor q) Overlap.counter (.atomic .gpu .acqRel) (transform (pidFor q) 0)
        · exact .nil _
      have hst := step.fire hpcq (by intro x hx; simp at hx; subst x; cases q <;> decide) hfg
      exact finishRem hst (by dsimp only; exact Function.update_of_ne (actor_ne_not q).symm _ _)
        (by dsimp only; exact Function.update_of_ne (actor_ne_waiter q).symm _ _) (by dsimp only; exact Function.update_of_ne (actor_ne_engine q).symm _ _) (fun {st'} h' => by
          have hpcq' := h'.pcP q; simp only [Function.update_self] at hpcq' ⊢
          have hCnt := h.counterVal; rw [counter_sum_eq st.stP q, hstq] at hCnt
          cases hOth : didRmw (st.stP (!q)) with
          | «false» =>
            have h0 : s.mem.cell Overlap.counter = .of .nat 0 := by rw [hCnt, hOth]; rfl
            rw [h0, resume_zero] at hpcq' ⊢
            cases hx : st'.stP q <;> rw [hx] at hpcq' <;> simp [remProd, hstq] at hpcq' ⊢
          | «true» =>
            have h1 : s.mem.cell Overlap.counter = .of .nat 1 := by rw [hCnt, hOth]; rfl
            rw [h1, resume_one] at hpcq' ⊢
            cases hx : st'.stP q <;> rw [hx] at hpcq' <;> simp [remProd, hstq] at hpcq' ⊢)
    | afterRmw =>
      rw [hstq] at hpcq
      have hst := step.segment (l := launch w) (seg := idleSeg (actor q)) hpcq.2 rfl rfl (by simp [idleSeg]) rfl
      exact finishRem hst (by dsimp only; exact Function.update_of_ne (actor_ne_not q).symm _ _)
        (by dsimp only; exact Function.update_of_ne (actor_ne_waiter q).symm _ _) (by dsimp only; exact Function.update_of_ne (actor_ne_engine q).symm _ _) (fun {st'} h' => by
          have hqNext : ((launch w).program (actor q)).next (.publish q (Publication.set 0 0)) s.mem =
              .emitGroup (signal q) [] (fun _ => .stop) := by cases q <;> simp [launch, signal, actor, pidFor]
          have hpcq' := h'.pcP q; simp only [hqNext, Next.cursor, Function.update_self] at hpcq'
          cases hx : st'.stP q <;> rw [hx] at hpcq' <;> simp [remProd, hstq] at hpcq' ⊢
          · exact (rmw_ne_signal q q hpcq'.1.symm).elim)
    | parkedSet =>
      rw [hstq] at hpcq
      have hfg : FireGroup (launch w) (actor q) s.toMachine [signal q]
          ⟨w.put s.mem ready (.of .nat 1), s.history ++ [.issued (actor q) (signal q)], s.pending⟩ [none] := by
        apply FireGroup.cons
        · intro _ p _ hp; simp [signal, Publication.set, Event.accesses, Bump.accesses] at hp
          obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
        · intro _ p _ _; exact hNoFlight p
        · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> (rw [h.pendingEmpty] at hm; cases hm)
        · exact Fire.bump (actor q) _ 0 (fun hx => by cases hx)
        · exact .nil _
      have hst := step.fire hpcq.2 (by intro x hx; simp at hx; subst x; cases q <;> decide) hfg
      exact finishRem hst (by dsimp only; exact Function.update_of_ne (actor_ne_not q).symm _ _)
        (by dsimp only; exact Function.update_of_ne (actor_ne_waiter q).symm _ _) (by dsimp only; exact Function.update_of_ne (actor_ne_engine q).symm _ _) (fun {st'} h' => by
          have hpcq' := h'.pcP q; simp only [Function.update_self] at hpcq' ⊢
          cases hx : st'.stP q <;> rw [hx] at hpcq' <;> simp [remProd, hstq] at hpcq' ⊢)
    | done =>
      rw [hstq] at hpcq; rcases hpcq.2 with hstop | hnone
      · have hst := step.segment (l := launch w) (seg := idleSeg (actor q)) hstop rfl rfl (by simp [idleSeg]) rfl
        exact finishRem hst (by dsimp only; exact Function.update_of_ne (actor_ne_not q).symm _ _)
          (by dsimp only; exact Function.update_of_ne (actor_ne_waiter q).symm _ _) (by dsimp only; exact Function.update_of_ne (actor_ne_engine q).symm _ _) (fun {st'} h' => by
            have hqNext : ((launch w).program (actor q)).next .stop s.mem = .finish := by simp [launch]
            have hpcq' := h'.pcP q; simp only [hqNext, Next.cursor, Function.update_self] at hpcq' ⊢
            cases hx : st'.stP q <;> rw [hx] at hpcq' <;> simp [remProd, hstq, hstop] at hpcq' ⊢)
      · exact (hne hnone).elim
  by_cases hp0 : s.pc (actor Bool.false) ≠ none
  · obtain ⟨s', st', hst, h', hlt⟩ := advProd Bool.false hp0; exact ⟨_, s', st', hst, h', hlt⟩
  · push Not at hp0
    by_cases hp1 : s.pc (actor Bool.true) ≠ none
    · obtain ⟨s', st', hst, h', hlt⟩ := advProd Bool.true hp1; exact ⟨_, s', st', hst, h', hlt⟩
    · push Not at hp1
      have hDoneP : ∀ q, st.stP q = .done := fun q => by
        have hpc := h.pcP q; have hn : s.pc (actor q) = none := by cases q <;> [exact hp0; exact hp1]
        cases hq : st.stP q with
        | done => rfl
        | beforeStore | parkedRmw => rw [hq] at hpc; rw [hn] at hpc; cases hpc
        | afterRmw | parkedSet => rw [hq] at hpc; rw [hn] at hpc; cases hpc.2
      have hPubTrue : st.pubFired = Bool.true := by
        cases hpub : st.hasPub with
        | none => have c := h.pubConsistency; rw [hpub] at c; exact (c.1 ⟨by rw [hDoneP]; rfl, by rw [hDoneP]; rfl⟩).elim
        | some q => have hpc := h.pcP q; rw [hDoneP] at hpc; exact hpc.1 hpub
      by_cases hpw : s.pc waiter ≠ none
      · have finishW : ∀ {s'} (hst : step (launch w) s (.agent waiter) s'),
            s'.pc (actor Bool.false) = s.pc (actor Bool.false) →
            s'.pc (actor Bool.true) = s.pc (actor Bool.true) → s'.pc engine = s.pc engine →
            (∀ {st'}, InvAt w ambient values st' s' → remWait st'.stW (s'.pc waiter) < remWait st.stW (s.pc waiter)) →
            ∃ c s'' st', step (launch w) s c s'' ∧ InvAt w ambient values st' s'' ∧ remTotal st' s'' < remTotal st s := by
          intro s' hst h0 h1 he hdec
          obtain ⟨st', h'⟩ := inv_step ⟨st, h⟩ hst
          have hp0' := prod_stage_eq_of_pc h h' Bool.false h0
          have hp1' := prod_stage_eq_of_pc h h' Bool.true h1
          have he' := eng_stage_eq_of_pc h h' he
          have hw' := hdec h'
          refine ⟨_, s', st', hst, h', ?_⟩
          unfold remTotal; rw [hp0', hp1', he', h0, h1]; omega
        have hpcW := h.pcW
        cases hstW : st.stW with
        | beforeWait =>
          rw [hstW] at hpcW
          have hst := step.segment (l := launch w) (seg := idleSeg waiter) hpcW rfl rfl (by simp [idleSeg]) rfl
          exact finishW hst (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine.symm _ _) (fun {st'} h' => by
              have hN : ((launch w).program waiter).next .waitReady s.mem = .emitGroup waitEmit [] (fun _ => .markDone) := by simp [launch]
              have hpc' := h'.pcW; simp only [WaitPC, hN, Next.cursor, Function.update_self] at hpc'
              cases wx : st'.stW <;> rw [wx] at hpc' <;> simp [remWait, hstW] at hpc' ⊢)
        | parkedWait =>
          rw [hstW] at hpcW
          have hReady1 : (s.mem.cell ready).readAs .nat = some 1 := by rw [h.readyVal, hPubTrue]; rfl
          have hfg : FireGroup (launch w) waiter s.toMachine [waitEmit]
              ⟨s.mem, s.history ++ [.issued waiter waitEmit], s.pending⟩ [some (.of .nat 1)] := by
            apply FireGroup.cons
            · intro _ p _ hp; simp [waitEmit, acquire, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
            · intro _ p _ _; exact hNoFlight p
            · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> (rw [h.pendingEmpty] at hm; cases hm)
            · exact Fire.wait waiter (.word ready) .eq 1 (.atomic .gpu .acquire) 1 hReady1 rfl
            · exact .nil _
          have hst := step.fire hpcW (by intro x hx; simp at hx; subst x; decide) hfg
          exact finishW hst (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine.symm _ _) (fun {st'} h' => by
              have hpc' := h'.pcW; simp only [WaitPC, Function.update_self] at hpc'
              cases wx : st'.stW <;> rw [wx] at hpc' <;> simp [remWait, hstW] at hpc' ⊢)
        | afterWait =>
          rw [hstW] at hpcW
          have hst := step.segment (l := launch w) (seg := idleSeg waiter) hpcW rfl rfl (by simp [idleSeg]) rfl
          exact finishW hst (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine.symm _ _) (fun {st'} h' => by
              have hN : ((launch w).program waiter).next .markDone s.mem = .emitGroup relEmit [] (fun _ => .stop) := by simp [launch]
              have hpc' := h'.pcW; simp only [WaitPC, hN, Next.cursor, Function.update_self] at hpc'
              cases wx : st'.stW <;> rw [wx] at hpc' <;> simp [remWait, hstW] at hpc' ⊢
              · exact (wait_ne_rel hpc'.1.symm).elim)
        | parkedRel =>
          rw [hstW] at hpcW
          have hMark0 : (s.mem.cell privateWord).readAs .nat = some 0 := by rw [h.markerVal, hstW]; rfl
          have hfg : FireGroup (launch w) waiter s.toMachine [relEmit]
              ⟨w.put s.mem privateWord (.of .nat 1), s.history ++ [.issued waiter relEmit], s.pending⟩ [some (.of .nat 0)] := by
            apply FireGroup.cons
            · intro _ p _ hp; simp [relEmit, book, Bookkeeping.release, Event.accesses, Bump.accesses] at hp
              obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
            · intro _ p _ _; exact hNoFlight p
            · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> (rw [h.pendingEmpty] at hm; cases hm)
            · exact Fire.bump waiter _ 0 (fun _ => hMark0)
            · exact .nil _
          have hst := step.fire hpcW (by intro x hx; simp at hx; subst x; decide) hfg
          exact finishW hst (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine.symm _ _) (fun {st'} h' => by
              have hpc' := h'.pcW; simp only [WaitPC, Function.update_self] at hpc'
              cases wx : st'.stW <;> rw [wx] at hpc' <;> simp [remWait, hstW] at hpc' ⊢)
        | done =>
          rw [hstW] at hpcW; rcases hpcW with hstop | hnone
          · have hst := step.segment (l := launch w) (seg := idleSeg waiter) hstop rfl rfl (by simp [idleSeg]) rfl
            exact finishW hst (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.false) _ _)
              (by dsimp only; exact Function.update_of_ne (actor_ne_waiter Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine.symm _ _) (fun {st'} h' => by
                have hN : ((launch w).program waiter).next .stop s.mem = .finish := by simp [launch]
                have hpc' := h'.pcW; simp only [WaitPC, hN, Next.cursor, Function.update_self] at hpc' ⊢
                cases wx : st'.stW <;> rw [wx] at hpc' <;> simp [remWait, hstW, hstop] at hpc' ⊢)
          · exact (hpw hnone).elim
      · push Not at hpw
        have hDoneW : st.stW = .done := by
          have hpcW := h.pcW
          cases wx : st.stW with
          | done => rfl
          | beforeWait | parkedWait | afterWait | parkedRel =>
            rw [wx] at hpcW; simp only [WaitPC] at hpcW; rw [hpw] at hpcW; cases hpcW
        have hpe : s.pc engine ≠ none := fun hnone => hNotDone ⟨fun a => by
          by_cases h0 : a = actor Bool.false; · subst h0; exact hp0
          by_cases h1 : a = actor Bool.true; · subst h1; exact hp1
          by_cases hw : a = waiter; · subst hw; exact hpw
          by_cases he : a = engine; · subst he; exact hnone
          exact h.othersNone a h0 h1 hw he, fun o ho => by rw [h.pendingEmpty] at ho; cases ho⟩
        have finishE : ∀ {s'} (hst : step (launch w) s (.agent engine) s'),
            s'.pc (actor Bool.false) = s.pc (actor Bool.false) →
            s'.pc (actor Bool.true) = s.pc (actor Bool.true) → s'.pc waiter = s.pc waiter →
            (∀ {st'}, InvAt w ambient values st' s' → remEng st'.stE < remEng st.stE) →
            ∃ c s'' st', step (launch w) s c s'' ∧ InvAt w ambient values st' s'' ∧ remTotal st' s'' < remTotal st s := by
          intro s' hst h0 h1 hw hdec
          obtain ⟨st', h'⟩ := inv_step ⟨st, h⟩ hst
          have hp0' := prod_stage_eq_of_pc h h' Bool.false h0
          have hp1' := prod_stage_eq_of_pc h h' Bool.true h1
          have hw' := wait_stage_eq_of_pc h h' hw
          have he' := hdec h'
          refine ⟨_, s', st', hst, h', ?_⟩
          unfold remTotal; rw [hp0', hp1', hw', h0, h1, hw]; omega
        have hpcE := h.pcE
        cases hstE : st.stE with
        | beforeAcq =>
          rw [hstE] at hpcE
          have hst := step.segment (l := launch w) (seg := idleSeg engine) hpcE rfl rfl (by simp [idleSeg]) rfl
          exact finishE hst (by dsimp only; exact Function.update_of_ne (actor_ne_engine Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_engine Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine _ _) (fun {st'} h' => by
              have hN : ((launch w).program engine).next .waitStream s.mem = .emitGroup acqEmit [] (fun _ => .copyRead) := by simp [launch]
              have hpc' := h'.pcE; simp only [EngPC, hN, Next.cursor, Function.update_self] at hpc'
              cases ex : st'.stE <;> rw [ex] at hpc' <;> simp [remEng, hstE] at hpc' ⊢)
        | parkedAcq =>
          rw [hstE] at hpcE
          have hMark1 : (s.mem.cell privateWord).readAs .nat = some 1 := by rw [h.markerVal, hDoneW]; rfl
          have hfg : FireGroup (launch w) engine s.toMachine [acqEmit]
              ⟨s.mem, s.history ++ [.issued engine acqEmit], s.pending⟩ [some (.of .nat 1)] := by
            apply FireGroup.cons
            · intro _ p _ hp; simp [acqEmit, book, Bookkeeping.acquire, Event.accesses] at hp
              obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
            · intro _ p _ _; exact hNoFlight p
            · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> (rw [h.pendingEmpty] at hm; cases hm)
            · exact Fire.wait engine (.word privateWord) .ge 1 (.atomic .gpu .acquire) 1 hMark1 (Nat.le_refl _)
            · exact .nil _
          have hst := step.fire hpcE (by intro x hx; simp at hx; subst x; decide) hfg
          exact finishE hst (by dsimp only; exact Function.update_of_ne (actor_ne_engine Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_engine Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine _ _) (fun {st'} h' => by
              have hpc' := h'.pcE; simp only [EngPC, Function.update_self] at hpc'
              cases ex : st'.stE <;> rw [ex] at hpc' <;> simp [remEng, hstE] at hpc' ⊢)
        | afterAcq =>
          rw [hstE] at hpcE
          have hst := step.segment (l := launch w) (seg := copyReadSeg) hpcE rfl rfl (fun p hp => by
            simp only [copyReadSeg, Set.union_empty, readSet] at hp
            rcases hp with rfl | rfl <;> exact ⟨⟨trivial, Or.inl rfl⟩, hNoFlight _⟩) rfl
          exact finishE hst (by dsimp only; exact Function.update_of_ne (actor_ne_engine Bool.false) _ _)
            (by dsimp only; exact Function.update_of_ne (actor_ne_engine Bool.true) _ _) (by dsimp only; exact Function.update_of_ne waiter_ne_engine _ _) (fun {st'} h' => by
              have hN : ((launch w).program engine).next .copyRead s.mem = .finish := by simp [launch]
              have hpc' := h'.pcE; simp only [EngPC, hN, Next.cursor, Function.update_self] at hpc'
              cases ex : st'.stE <;> rw [ex] at hpc' <;> simp [remEng, hstE] at hpc' ⊢)
        | done => rw [hstE] at hpcE; exact (hpe hpcE).elim

/-- True deadlock-freedom (`CanCompleteFromEveryPrefix`): EVERY reachable finite prefix
of `CombinedHandoff.launch w` (from cleared flags) can be extended to a `Complete`
state, unconditionally (no trust assumption needed). -/
theorem combined_can_complete_from_every_prefix (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient) :
    CanCompleteFromEveryPrefix (launch w) (atStoreCut ambient values) := by
  intro pre s run
  obtain ⟨st, h⟩ := run_inv hc run
  have go : ∀ n st s (hi : InvAt w ambient values st s), remTotal st s ≤ n →
      ∃ rest t, Run (launch w) s rest t ∧ Complete t := by
    intro n
    induction n with
    | zero =>
      intro st s hi hle
      by_cases hd : Complete s
      · exact ⟨[], s, .nil _, hd⟩
      · obtain ⟨_, _, _, _, _, hlt⟩ := progress_step hi hd; omega
    | succ n ih =>
      intro st s hi hle
      by_cases hd : Complete s
      · exact ⟨[], s, .nil _, hd⟩
      · obtain ⟨c, s', st', hst, hi', hlt⟩ := progress_step hi hd
        obtain ⟨rest, t, rrest, done_⟩ := ih st' s' hi' (by omega)
        exact ⟨c :: rest, t, .cons hst rrest, done_⟩
  exact go (remTotal st s) st s h (Nat.le_refl _)

/-- A race-free completing schedule exists (`Completes`) under `same_rank_current_stream_order`. -/
theorem combined_completes (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256]) (hc : ClearedFlags ambient)
    (order : Assumption.same_rank_current_stream_order MeshHandoff.use_) :
    Completes (launch w) (atStoreCut ambient values) := by
  obtain ⟨cs, f, run, done_⟩ := combined_can_complete_from_every_prefix w ambient values hc [] _ (.nil _)
  exact ⟨cs, f, run, done_, combined_drf w ambient values hc order cs f run⟩

/-- Negative check for owner decision Q6(a) (cleared flags): if `ready` starts stale at `1`
(while neither producer CTA has executed), `waiter` and `engine` can complete the entire
consumer side and read the stale pre-GEMM values at `C[0]` and `C[256]` before either producer runs. -/
theorem stale_flag_allows_early_read (w : CellWrites) (ambient : DistState)
    (values : Bool → Tile .bf16 [128, 256])
    (hStaleReady : (ambient.cell ready).readAs .nat = some 1)
    (hMark0 : (ambient.cell privateWord).readAs .nat = some 0) :
    ∃ cs f, Run (launch w) ((launch w).initial (atStoreCut ambient values)) cs f ∧
      f.pc (actor Bool.false) = some (.ready (.tile Bool.false)) ∧
      f.pc (actor Bool.true) = some (.ready (.tile Bool.true)) ∧
      f.pc engine = none ∧
      f.history[6]? = some (.segment engine readSet ∅) ∧
      f.mem.cell (payload Bool.false) = ambient.cell (payload Bool.false) ∧
      f.mem.cell (payload Bool.true) = ambient.cell (payload Bool.true) := by
  let l := launch w
  let init := atStoreCut ambient values
  let s0 := l.initial init
  let s1 : Config PC := { s0 with
    pc := Function.update s0.pc waiter (some (.waiting waitEmit [] (fun _ => .markDone)))
    history := s0.history ++ [.segment waiter ∅ ∅] }
  let s2 : Config PC := { s1 with
    pc := Function.update s1.pc waiter (some (.ready .markDone))
    history := s1.history ++ [.issued waiter waitEmit] }
  let s3 : Config PC := { s2 with
    pc := Function.update s2.pc waiter (some (.waiting relEmit [] (fun _ => .stop)))
    history := s2.history ++ [.segment waiter ∅ ∅] }
  let s4 : Config PC := { s3 with
    mem := w.put init privateWord (.of .nat 1)
    pc := Function.update s3.pc waiter (some (.ready .stop))
    history := s3.history ++ [.issued waiter relEmit] }
  let s5 : Config PC := { s4 with
    pc := Function.update s4.pc engine (some (.waiting acqEmit [] (fun _ => .copyRead)))
    history := s4.history ++ [.segment engine ∅ ∅] }
  let s6 : Config PC := { s5 with
    pc := Function.update s5.pc engine (some (.ready .copyRead))
    history := s5.history ++ [.issued engine acqEmit] }
  let s7 : Config PC := { s6 with
    pc := Function.update s6.pc engine none
    history := s6.history ++ [.segment engine readSet ∅] }
  have hw0 : s0.pc waiter = some (.ready .waitReady) := by
    simp [s0, Launch.initial, l, launch, (actor_ne_waiter Bool.false).symm, (actor_ne_waiter Bool.true).symm]
  have st1 : step l s0 (.agent waiter) s1 :=
    step.segment (l := l) (seg := idleSeg waiter) hw0 rfl rfl (by simp [idleSeg]) rfl
  have hp1 : s1.pc waiter = some (.waiting waitEmit [] (fun _ => PC.markDone)) := by simp [s1]
  have hp2 : s2.pc waiter = some (.ready PC.markDone) := by simp [s2]
  have hp3 : s3.pc waiter = some (.waiting relEmit [] (fun _ => PC.stop)) := by simp [s3]
  have hp5 : s5.pc engine = some (.waiting acqEmit [] (fun _ => PC.copyRead)) := by simp [s5]
  have hp6 : s6.pc engine = some (.ready PC.copyRead) := by simp [s6]
  have st2 : step l s1 (.agent waiter) s2 := by
    refine step.fire (values := [some (.of .nat 1)]) hp1 (by intro x hx; simp at hx; subst x; decide) ?_
    apply FireGroup.cons
    · intro _ p _ hp; simp [waitEmit, acquire, Event.accesses] at hp; obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
    · intro _ p _ _ ⟨t, hp, _⟩; simp [s1, s0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at hp
    · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [s1, s0, Launch.initial] at hm
    · exact Fire.wait waiter (.word ready) .eq 1 (.atomic .gpu .acquire) 1 hStaleReady rfl
    · exact .nil _
  have st3 : step l s2 (.agent waiter) s3 :=
    step.segment (l := l) (seg := idleSeg waiter) hp2 rfl rfl (by simp [idleSeg]) rfl
  have st4 : step l s3 (.agent waiter) s4 := by
    refine step.fire (values := [some (.of .nat 0)]) hp3 (by intro x hx; simp at hx; subst x; decide) ?_
    apply FireGroup.cons
    · intro _ p _ hp; simp [relEmit, book, Bookkeeping.release, Event.accesses, Bump.accesses] at hp
      obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
    · intro _ p _ _ ⟨t, hp, _⟩
      simp [s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, waitEmit, acquire, Transfer.pending] at hp
    · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [s3, s2, s1, s0, Launch.initial] at hm
    · exact Fire.bump waiter _ 0 (fun _ => hMark0)
    · exact .nil _
  have he4 : s4.pc engine = some (.ready .waitStream) := by
    simp [s4, s3, s2, s1, s0, Launch.initial, l, launch,
      (actor_ne_engine Bool.false).symm, (actor_ne_engine Bool.true).symm, waiter_ne_engine.symm]
  have st5 : step l s4 (.agent engine) s5 :=
    step.segment (l := l) (seg := idleSeg engine) he4 rfl rfl (by simp [idleSeg]) rfl
  have st6 : step l s5 (.agent engine) s6 := by
    refine step.fire (values := [some (.of .nat 1)]) hp5 (by intro x hx; simp at hx; subst x; decide) ?_
    apply FireGroup.cons
    · intro _ p _ hp; simp [acqEmit, book, Bookkeeping.acquire, Event.accesses] at hp
      obtain ⟨_, rfl, _⟩ := hp; exact ⟨trivial, Or.inl rfl⟩
    · intro _ p _ _ ⟨t, hp, _⟩
      simp [s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, waitEmit, acquire, relEmit, book, Bookkeeping.release, Transfer.pending] at hp
    · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [s5, s4, s3, s2, s1, s0, Launch.initial] at hm
    · exact Fire.wait engine (.word privateWord) .ge 1 (.atomic .gpu .acquire) 1 (by
        change ((w.put init privateWord (.of .nat 1)).cell privateWord).readAs .nat = some 1
        rw [w.read_same]; rfl) (Nat.le_refl _)
    · exact .nil _
  have st7 : step l s6 (.agent engine) s7 :=
    step.segment (l := l) (seg := copyReadSeg) hp6 rfl rfl (fun p hp => by
      simp only [copyReadSeg, Set.union_empty, readSet] at hp
      rcases hp with rfl | rfl <;> refine ⟨⟨trivial, Or.inl rfl⟩, fun ⟨t, hpos, _⟩ => ?_⟩ <;>
        simp [s6, s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, waitEmit, acquire, relEmit, acqEmit, book, Bookkeeping.release, Bookkeeping.acquire, Transfer.pending] at hpos) rfl
  refine ⟨_, s7, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.nil _))))))),
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [s7, s6, s5, s4, s3, s2, s1, Function.update_of_ne (actor_ne_engine Bool.false), Function.update_of_ne (actor_ne_waiter Bool.false),
      s0, Launch.initial, l, launch]
  · simp [s7, s6, s5, s4, s3, s2, s1, Function.update_of_ne (actor_ne_engine Bool.true), Function.update_of_ne (actor_ne_waiter Bool.true),
      s0, Launch.initial, l, launch, (by decide : actor Bool.true ≠ actor Bool.false)]
  · simp [s7]
  · simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  · exact w.read_other _ _ _ _ (payload_ne_marker Bool.false)
  · exact w.read_other _ _ _ _ (payload_ne_marker Bool.true)

#axiomsClean sound_launch
#axiomsClean no_early_consumer
#axiomsClean combined_completed_has_read
#axiomsClean combined_hb
#axiomsClean combined_drf
#axiomsClean combined_no_fault
#axiomsClean combined_post
#axiomsClean combined_implements_all
#axiomsClean combined_can_complete_from_every_prefix
#axiomsClean combined_completes
#axiomsClean stale_flag_allows_early_read
#print_trust_assumptions sound_launch
#print_trust_assumptions no_early_consumer
#print_trust_assumptions combined_can_complete_from_every_prefix
#print_trust_assumptions combined_implements_all
#print_trust_assumptions combined_completes
#print_trust_assumptions stale_flag_allows_early_read
end
end VeriTile.Bench.T08.K19Repair.CombinedHandoff
