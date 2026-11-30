import VeriTile.Staging.Dist.SegmentSpec
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Frontend.TritonDist.Segments

/-! Bridge from composed Triton-distributed bodies to the signed S3 program.
This is the one staging module that kernel transcriptions may import while
the S3 execution types live in staging (decision Q1 of #82, gate #704).
Main frontend modules depend only on S1/S2, never on this bridge. -/

namespace VeriTile.Dist.Frontend.TritonDist

open VeriTile.Triton

/-- The one construction of an `AccessValue.update` payload under the front
end (#696). Mutation tests of the S3 bridge target this definition. -/
def AtomicOp.toValue (op : AtomicOp) : AccessValue := .update op.apply

def SiteEvent.emission (a : Agent) : SiteEvent → Emission
  | .mk event store => ⟨a, event, store.map AccessValue.store |>.getD .noValue⟩
  | .ldAcquire wait => ⟨a, wait.event, .noValue⟩
  | .atomic addr mode op => ⟨a, .access .update addr mode, op.toValue⟩

private noncomputable def enterDist (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    Option DistState := do
  if pc.returned.isNone then return σ
  let entered ← pc.enter (σ.view args.agent)
  return σ.setView args.agent entered

private noncomputable def prepareIn (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    Option CutResult := do
  guard args.agent.cta?.isSome
  guard (σ.numRanks = args.numRanks)
  pc.prepare args (σ.view args.agent)

/-- Build the segment selected by the same preparation that produces its
next event. A failed projection has a failed run. The signed Next type has
no error case, and Step tests the run before taking the continuation. -/
noncomputable def agentProgram (args : LaunchArgs) : AgentProgram Cursor where
  segment pc := {
    agent := args.agent
    run := fun σ => do
      let cut ← prepareIn args pc σ
      let start ← enterDist args pc σ
      (Segment.ofStmts args.agent cut.evaluated.code).run start
    reads := fun σ => match prepareIn args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).reads start
      | _, _ => ∅
    writes := fun σ => match prepareIn args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).writes start
      | _, _ => ∅ }
  next pc σ := match (prepareIn args pc σ).bind (·.next) with
    | none => .finish
    | some (group, rest) =>
      .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
        (rest.resume group)

/-- A finite projection of a closed path. A bound counts cuts, rather than
ordinary statements. Paths that need a runtime event return or an indivisible
multi-event group use the cursor program. -/
private noncomputable def projectFlatGo (args : LaunchArgs) :
    Nat → Cursor → BlockState → Option (List (Stmt ⊕ SiteEvent))
  | 0, pc, state => do
    let prepared ← pc.prepare args state
    guard prepared.next.isNone
    return prepared.evaluated.code.map Sum.inl
  | remaining + 1, pc, state => do
    let prepared ← pc.prepare args state
    let code := prepared.evaluated.code.map Sum.inl
    match prepared.next with
    | none => return code
    | some (group, rest) =>
      guard (group.tail.isEmpty && group.readLane.isNone)
      let suffix ← projectFlatGo args remaining rest prepared.evaluated.state
      return code ++ [.inr group.head] ++ suffix

/-- Project the same path as `projectFlat`, keeping source tags at their
original statement or emission index. -/
noncomputable def projectFlatSites (args : LaunchArgs)
    (cuts : Nat) (pc : Cursor) (state : BlockState) : Option (List (Stmt ⊕ SiteEvent)) := do
  let c ← args.agent.cta?
  projectFlatGo args cuts pc { state with pids := DistState.programIds c.pid }

noncomputable def projectFlat (args : LaunchArgs)
    (cuts : Nat) (pc : Cursor) (state : BlockState) : Option (List (Stmt ⊕ Emission)) :=
  (projectFlatSites args cuts pc state).map (List.map (Sum.map id (SiteEvent.emission args.agent)))

/-- A source-tagged spin and its emitted wait occupy the same flat index.
The tagged result determines the flat entry. Its word is the evaluated
spin operand, including any view and offset. -/
def FlatLdAcquireWaitsPlain : Prop :=
  ∀ {args : LaunchArgs} {cuts : Nat} {pc : Cursor} {state : BlockState}
    {sites : List (Stmt ⊕ SiteEvent)}
    {i : Nat} {wait : LanguageExtra.LdAcquireWait},
    projectFlatSites args cuts pc state = some sites →
    sites[i]? = some (.inr (.ldAcquire wait)) →
    ∃ emission : Emission,
      (projectFlat args cuts pc state).bind (·[i]?) = some (.inr emission) ∧
      emission.event.acquireOf? = some (.word wait.addr, .plain) ∧
      (.load, wait.addr, .plain) ∈ emission.event.accesses

theorem projectFlat_ldAcquire_plain : FlatLdAcquireWaitsPlain := by
  unfold FlatLdAcquireWaitsPlain
  intro args cuts pc state sites i wait hs hi
  refine ⟨(SiteEvent.ldAcquire wait).emission args.agent, ?_, rfl, List.Mem.head []⟩
  simp [projectFlat, hs, List.getElem?_map, hi]

theorem projectFlat_ldAcquire_noSync {args : LaunchArgs} {cuts : Nat} {pc : Cursor} {state : BlockState}
    {sites : List (Stmt ⊕ SiteEvent)}
    {i : Nat} {wait : LanguageExtra.LdAcquireWait}
    (hs : projectFlatSites args cuts pc state = some sites)
    (hi : sites[i]? = some (.inr (.ldAcquire wait)))
    (reach : ShmemReach) (addr : Addr) (writer : Agent × Event) :
    ∃ emission : Emission,
      (projectFlat args cuts pc state).bind (·[i]?) = some (.inr emission) ∧
      emission.event.acquireOf? = some (.word wait.addr, .plain) ∧
      ¬ SyncEdge reach addr writer (emission.actor, emission.event) := by
  obtain ⟨emission, hat, hmode, _⟩ := projectFlat_ldAcquire_plain hs hi
  exact ⟨emission, hat, hmode, not_syncEdge_of_plain (Or.inr hmode)⟩

/-- The plain read conflicts with a write to the same word, in particular
with an NVSHMEM signal. The conclusion exposes the plain load. -/
theorem projectFlat_ldAcquire_conflict {args : LaunchArgs} {cuts : Nat} {pc : Cursor} {state : BlockState}
    {sites : List (Stmt ⊕ SiteEvent)}
    {i : Nat} {wait : LanguageExtra.LdAcquireWait}
    (hs : projectFlatSites args cuts pc state = some sites)
    (hi : sites[i]? = some (.inr (.ldAcquire wait)))
    {writer : Agent × Event} {kind : AccessKind} {mode : Mode}
    (hwrite : (kind, wait.addr, mode) ∈ writer.2.accesses) (hw : kind.writes = Bool.true) :
    ∃ emission : Emission,
      (projectFlat args cuts pc state).bind (·[i]?) = some (.inr emission) ∧
      (.load, wait.addr, .plain) ∈ emission.event.accesses ∧
      Conflict (emission.actor, emission.event) writer := by
  obtain ⟨emission, hat, _, hread⟩ := projectFlat_ldAcquire_plain hs hi
  exact ⟨emission, hat, hread, conflict_of_plain hread hwrite (Or.inr hw)⟩

#print axioms projectFlat_ldAcquire_plain
#print axioms projectFlat_ldAcquire_noSync
#print axioms projectFlat_ldAcquire_conflict

/-- Compare the termination or the complete group issued by two steps with
different continuation representations. -/
def sameIssue {P Q : Type} : Next P → Next Q → Prop
  | .finish, .finish => True
  | .emitGroup e es _, .emitGroup f fs _ => e = f ∧ es = fs
  | _, _ => False

private theorem view_pids {a : Agent} {c : Cta} (σ : DistState)
    (h : a.cta? = some c) : (σ.view a).pids = DistState.programIds c.pid := by
  cases a with
  | rank r => simp [Agent.cta?] at h
  | cta c' =>
    cases h
    rfl
  | group c' g => exact DistState.subView_pids σ h
  | thread c' g t => exact DistState.subView_pids σ h

private theorem projectFlatGo_head {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {state : BlockState} {sites : List (Stmt ⊕ SiteEvent)} {prepared : CutResult}
    (hp : pc.prepare args state = some prepared)
    (hf : projectFlatGo args cuts pc state = some sites) :
    match prepared.next with
    | none => sites = prepared.evaluated.code.map Sum.inl
    | some (group, _) => group.tail = [] ∧ ∃ suffix,
        sites = prepared.evaluated.code.map Sum.inl ++ .inr group.head :: suffix := by
  cases hn : prepared.next with
  | none =>
    change sites = prepared.evaluated.code.map Sum.inl
    symm
    cases cuts <;> simpa [projectFlatGo, hp, hn] using hf
  | some pair =>
    obtain ⟨group, rest⟩ := pair
    cases cuts with
    | zero => simp [projectFlatGo, hp, hn] at hf
    | succ n =>
      cases ht : group.tail with
      | cons e es => simp [projectFlatGo, hp, hn, ht] at hf
      | nil =>
        cases hr : group.readLane with
        | some lane => simp [projectFlatGo, hp, hn, ht, hr] at hf
        | none =>
          cases hs : projectFlatGo args n rest prepared.evaluated.state with
          | none => simp [projectFlatGo, hp, hn, ht, hr, hs] at hf
          | some suffix =>
            refine ⟨ht, suffix, ?_⟩
            symm
            simpa [projectFlatGo, hp, hn, ht, hr, hs] using hf

private theorem flatPrefix (code : List Stmt) (tail : List (Stmt ⊕ Emission)) :
    ((code.map Sum.inl ++ tail).takeWhile Sum.isLeft).filterMap Sum.getLeft? =
        code ++ (tail.takeWhile Sum.isLeft).filterMap Sum.getLeft? ∧
      (code.map Sum.inl ++ tail).dropWhile Sum.isLeft = tail.dropWhile Sum.isLeft := by
  induction code with
  | nil => simp
  | cons s code ih => simp [ih.2]

/-- The first step at the state of a successful flat projection agrees on the
segment's run, reads, writes and issued events when the cursor has no pending
load result, as with `Body.start`. The continuations are unrelated, even when
the event preserves the view. The continuation agreement is tracked by #752. -/
theorem agentProgram_projectFlat_agrees {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {σ : DistState} {flat : List (Stmt ⊕ Emission)}
    (hranks : σ.numRanks = args.numRanks) (hreturned : pc.returned = none)
    (hflat : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    let dyn := agentProgram args
    let projected := AgentProgram.ofBody args.agent
    (dyn.segment pc).run σ = (projected.segment flat).run σ ∧
    (dyn.segment pc).reads σ = (projected.segment flat).reads σ ∧
    (dyn.segment pc).writes σ = (projected.segment flat).writes σ ∧
    sameIssue (dyn.next pc σ) (projected.next flat σ) := by
  cases hc : args.agent.cta? with
  | none => simp [projectFlat, projectFlatSites, hc] at hflat
  | some c =>
    have hpid : { σ.view args.agent with pids := DistState.programIds c.pid } =
        σ.view args.agent := by
      rw [← view_pids σ hc]
    have hprojection : (projectFlatGo args cuts pc (σ.view args.agent)).map
        (List.map (Sum.map id (SiteEvent.emission args.agent))) = some flat := by
      simpa [projectFlat, projectFlatSites, hc, hpid] using hflat
    cases hs : projectFlatGo args cuts pc (σ.view args.agent) with
    | none => simp [hs] at hprojection
    | some sites =>
      have hitems : sites.map (Sum.map id (SiteEvent.emission args.agent)) = flat := by
        simpa [hs] using hprojection
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => cases cuts <;> simp [projectFlatGo, hp] at hs
      | some ready =>
        have hprepare : prepareIn args pc σ = some ready := by
          simp [prepareIn, hc, hranks, hp]
        have henter : enterDist args pc σ = some σ := by
          simp [enterDist, hreturned]
        have hhead := projectFlatGo_head hp hs
        cases hn : ready.next with
        | none =>
          have hf : flat = ready.evaluated.code.map Sum.inl := by
            simp [hn] at hhead
            simpa [hhead, List.map_map, Function.comp_def] using hitems.symm
          have hpre := flatPrefix ready.evaluated.code []
          simp only [List.append_nil, List.takeWhile_nil, List.filterMap_nil,
            List.dropWhile_nil] at hpre
          simp [hf, agentProgram, hprepare, henter, hn, AgentProgram.ofBody,
            sameIssue, hpre.1, hpre.2]
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          simp [hn] at hhead
          obtain ⟨htail, suffix, hsites⟩ := hhead
          let tail : List (Stmt ⊕ Emission) :=
            .inr (group.head.emission args.agent) ::
              suffix.map (Sum.map id (SiteEvent.emission args.agent))
          have hf : flat = ready.evaluated.code.map Sum.inl ++ tail := by
            simpa [hsites, tail, List.map_map, Function.comp_def] using hitems.symm
          have hpre := flatPrefix ready.evaluated.code tail
          simp [hf, agentProgram, hprepare, henter, hn, htail, AgentProgram.ofBody,
            sameIssue, hpre.2, tail]

/-- The first successful cursor step at the projection state has a flat step
with the same result state and issue. This relates the two step outcomes. -/
theorem agentProgram_projectFlat_step {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {σ σ' : DistState} {flat : List (Stmt ⊕ Emission)} {next : Next Cursor}
    (hranks : σ.numRanks = args.numRanks) (hreturned : pc.returned = none)
    (hflat : projectFlat args cuts pc (σ.view args.agent) = some flat)
    (hstep : (agentProgram args).Step pc σ σ' next) :
    ∃ other, (AgentProgram.ofBody args.agent).Step flat σ σ' other ∧ sameIssue next other := by
  obtain ⟨hrun, _, _, hissue⟩ := agentProgram_projectFlat_agrees hranks hreturned hflat
  exact ⟨_, ⟨hrun.symm.trans hstep.1, rfl⟩, hstep.2 ▸ hissue⟩

#print axioms agentProgram_projectFlat_agrees
#print axioms agentProgram_projectFlat_step

/-- A successful flat projection supplies the body run by `AgentProgram.ofBody`.
Its traces are the slices of that body, using the signed S3.3 statement (#45).
The cursor agreement in `agentProgram_projectFlat_step` covers the first step
at the projection state only. It leaves the cursor continuation unrelated to
the flat remainder. The continuation lemma in #752 must show
`rest.resume group vs = rest` for a flat cut and that projecting `rest`
with the remaining budget yields the flat remainder when the post-event
view, with CTA program IDs restored, equals the evaluated prefix state. -/
theorem flat_steps (args : LaunchArgs) (pc : Cursor) (state : BlockState) (cuts : Nat)
    (trace : List (Segment ⊕ Event)) :
    (projectFlat args cuts pc state).map
      (fun flat => (AgentProgram.ofBody args.agent).Steps flat trace) =
    (projectFlat args cuts pc state).map (fun flat => trace = slice args.agent flat) := by
  cases projectFlat args cuts pc state with
  | none => rfl
  | some flat => exact congrArg some (propext (AgentProgram.ofBody_steps args.agent flat trace))

/-- The plain-kernel entry point for a kernel without atomics uses the
existing algorithm body directly. `Body.ofKernel` cuts the atomics of any
other kernel (#696). -/
def projectPlain (k : Kernel) : Option (List (Stmt ⊕ Emission)) :=
  if noAtomicStmts k.body then some (k.body.map Sum.inl) else none

theorem projectPlain_noSync (c : Cta) (k : Kernel) (h : noAtomicStmts k.body = Bool.true) :
    (projectPlain k).map (slice (.cta c)) = some [.inl (Segment.ofStmts (.cta c) k.body)] := by
  simp [projectPlain, h, slice_noSync]

private theorem inr_not_mem_stmts (body : List Stmt) (e : Emission) :
    Sum.inr e ∉ body.map Sum.inl := by
  simp

/-- The S3.4 semantic corollary, from the signed `exec_noSync_eq_exec` (#46). -/
theorem projectPlain_step (c : Cta) (k : Kernel) (h : noAtomicStmts k.body = Bool.true)
    (σ σ' : DistState) (next : Next (List (Stmt ⊕ Emission))) :
    ((projectPlain k).map fun flat => (AgentProgram.ofBody (.cta c)).Step flat σ σ' next) =
      some ((exec k (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        next = .finish) := by
  have proj : projectPlain k = some (k.body.map Sum.inl) := by simp [projectPlain, h]
  rw [proj]
  change some ((AgentProgram.ofBody (.cta c)).Step (k.body.map Sum.inl) σ σ' next) = some _
  congr 1
  apply propext
  exact exec_noSync_eq_exec c k _ (by simp) (inr_not_mem_stmts k.body) σ σ' next

/-! Open obligation, Q3 (a) condition 1 of #696, owned by #46. For a kernel
with atomic statements and no distributed call, running `agentProgram` from
`(Body.ofKernel k).start` sequentially as its one CTA agent, firing each
update by `Fire.update`, gives the result of upstream `exec k`, apart from the
lifted registers, which are fresh for `k` (#755, #758). Proved so far: the
one-lane step (`baseAtomic_fire_agrees`) and the atomic-free case
(`agentProgram_ofKernel_noAtomic`). The case with atomics chains steps beyond
the first and needs the cursor continuation of #752. -/

/-- The atomic-free case of Q3 (a) condition 1 (#46). From the start of an
atomic-free kernel, the one CTA agent takes one step: upstream `exec k` on the
block state of the CTA, written back, then it finishes. Nothing is lifted, so
the result is exact. -/
theorem agentProgram_ofKernel_noAtomic {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (hrank : c.rank < args.numRanks)
    (k : Kernel) (h : noAtomicStmts k.body = Bool.true)
    {σ σ' : DistState} (hranks : σ.numRanks = args.numRanks) (n : Next Cursor) :
    (agentProgram args).Step (Body.ofKernel k).start σ σ' n ↔
      (exec k (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish := by
  have hargs : (args.agent.cta?.isSome && args.agent.rankOf < args.numRanks) = Bool.true := by
    simp [hagent, Agent.cta?, Agent.rankOf, hrank]
  have hprep : prepareIn args (Body.ofKernel k).start σ =
      (stepStmts k.body (σ.view args.agent)).map fun after => ⟨⟨after, k.body⟩, none⟩ := by
    simp [prepareIn, hagent, Agent.cta?, hranks, Cursor.prepare_ofKernel_noAtomic k h args _ hargs]
  have henter : enterDist args (Body.ofKernel k).start σ = some σ := by
    simp [enterDist, Body.start]
  have hview : σ.view args.agent = σ.block c.rank c.pid := by rw [hagent]; rfl
  have hset : ∀ b, σ.setView args.agent b = σ.setBlock c.rank c.pid b := by
    rw [hagent]; exact fun _ => rfl
  rw [hview] at hprep
  simp only [AgentProgram.Step, agentProgram, hprep, henter, exec, Segment.ofStmts_run_view]
  cases hrun : stepStmts k.body (σ.block c.rank c.pid) <;> simp [eq_comm (a := n), hrun, hview, hset]

#print axioms flat_steps
#print axioms projectPlain_noSync
#print axioms inr_not_mem_stmts
#print axioms projectPlain_step
#print axioms agentProgram_ofKernel_noAtomic

/-! ### The S3 bridge for atomics (#696)

`SiteEvent.atomic` is the source tag of a documented atomic. The composed
lowering builds it in two places only: `projectAccess` for the add plan of
`language_extra.atomic_add` and scoped `tl.atomic_add`, and `atomicLanes` for
a base `Stmt.atomicAdd`. Every other site event carries no update payload. -/

/-- Only the atomic tag carries an update payload, and it is `toValue` of its operation. -/
theorem SiteEvent.emission_update {a : Agent} {e : SiteEvent} {f : MemCell → MemCell}
    (h : (e.emission a).data = .update f) :
    ∃ addr mode op, e = .atomic addr mode op ∧ (e.emission a).data = op.toValue ∧ f = op.apply := by
  cases e with
  | mk event store => cases store <;> simp [SiteEvent.emission] at h
  | ldAcquire wait => simp [SiteEvent.emission] at h
  | atomic addr mode op =>
    refine ⟨addr, mode, op, rfl, rfl, ?_⟩
    simp only [SiteEvent.emission, AtomicOp.toValue, AccessValue.update.injEq] at h
    exact h.symm

/-- The projection theorem of the S3 bridge. Every emission with an update
payload `f`, in the head or the tail of a group issued by the projected program
from any cursor and state, is the update access of an atomic site event whose
payload is `toValue op`, so `f = op.apply` for an `AtomicOp` `op`. -/
theorem agentProgram_update_documented {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {head : Emission} {tail : List Emission} {k : List (Option MemCell) → Cursor}
    (hnext : (agentProgram args).next pc σ = .emitGroup head tail k)
    {x : Emission} (hx : x ∈ head :: tail) {f : MemCell → MemCell} (hf : x.data = .update f) :
    ∃ addr mode op, x = (SiteEvent.atomic addr mode op).emission args.agent ∧
      x.event = .access .update addr mode ∧ x.data = op.toValue ∧ f = op.apply := by
  simp only [agentProgram] at hnext
  split at hnext
  · cases hnext
  · rename_i group rest _
    cases hnext
    obtain ⟨e, rfl⟩ : ∃ e : SiteEvent, x = e.emission args.agent := by
      simp only [List.mem_cons, List.mem_map] at hx
      rcases hx with rfl | ⟨e, -, rfl⟩
      exacts [⟨_, rfl⟩, ⟨_, rfl⟩]
    obtain ⟨addr, mode, op, rfl, hv, hfa⟩ := SiteEvent.emission_update hf
    exact ⟨addr, mode, op, rfl, rfl, hv, hfa⟩

/-- The same law for a flat projection. -/
theorem projectFlat_update_documented {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {state : BlockState} {flat : List (Stmt ⊕ Emission)}
    (hflat : projectFlat args cuts pc state = some flat)
    {x : Emission} (hx : .inr x ∈ flat) {f : MemCell → MemCell} (hf : x.data = .update f) :
    ∃ addr mode op, x = (SiteEvent.atomic addr mode op).emission args.agent ∧
      x.data = op.toValue ∧ f = op.apply := by
  simp only [projectFlat, Option.map_eq_some_iff] at hflat
  obtain ⟨sites, -, rfl⟩ := hflat
  simp only [List.mem_map] at hx
  obtain ⟨item, -, hitem⟩ := hx
  cases item with
  | inl _ => cases hitem
  | inr e =>
    cases hitem
    obtain ⟨addr, mode, op, rfl, hv, hfa⟩ := SiteEvent.emission_update hf
    exact ⟨addr, mode, op, rfl, hv, hfa⟩

/-- Upstream agreement (#696). A scalar base `Stmt.atomicAdd` with no mask,
issued by a CTA, has one update. When it fires, it writes the cell that
upstream `stepStmt` writes on the block state of that CTA, and it returns the
old cell. -/
theorem baseAtomic_fire_agrees {P : Type} {l : Launch P} {s : Machine} {args : LaunchArgs}
    {c : Cta} (hagent : args.agent = .cta c) {site : Nat} {dtype : TileDType}
    {numeric : NumericDType dtype} {mem : MemAccess dtype []} {value : Op dtype []}
    {lanes : List SiteEvent}
    (hlanes : atomicLanes args site numeric [] mem value .none (s.mem.block c.rank c.pid) =
      some lanes) :
    ∃ e after region offset, lanes = [e] ∧
      stepStmt (.atomicAdd numeric [] mem value .none) (s.mem.block c.rank c.pid) = some after ∧
      e.event = .access .update (ViewName.address args.agent region offset) baseAtomicMode ∧
      ∀ {mem' : DistState} {pending : List Outstanding} {old : Option MemCell},
        Fire l s (e.emission args.agent) mem' pending old →
          mem'.cell (ViewName.address args.agent region offset) = after.mem region offset ∧
          old = some ((s.mem.block c.rank c.pid).mem region offset) := by
  obtain ⟨region, offset, v, -, rfl, hstep⟩ := atomicLanes_scalar hlanes
  refine ⟨_, _, region, offset, rfl, hstep, rfl, ?_⟩
  intro mem' pending old hfire
  simp only [SiteEvent.emission, AtomicOp.toValue] at hfire
  cases hfire
  have hcell : s.mem.cell (ViewName.address args.agent region offset) =
      (s.mem.block c.rank c.pid).mem region offset := by
    rw [hagent]; rfl
  rw [l.cells.read_same, hcell, AtomicOp.apply_add]
  exact ⟨rfl, rfl⟩

#print axioms baseAtomic_fire_agrees
#print axioms SiteEvent.emission_update
#print axioms agentProgram_update_documented
#print axioms projectFlat_update_documented

end VeriTile.Dist.Frontend.TritonDist
