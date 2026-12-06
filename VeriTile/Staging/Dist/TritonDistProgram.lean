import VeriTile.Staging.Dist.SegmentSpec
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Judgment
import VeriTile.Dist.SegmentBridge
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
  | .threadZero c event => ⟨.thread c 0 0, event, .noValue⟩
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

/-- A rank agent has no enclosing CTA (`Agent.cta? (.rank r) = none`), so
`agentProgram` never runs a segment for a rank agent (#881). -/
theorem agentProgram_run_rank (args : LaunchArgs) (r : Rank) (h : args.agent = .rank r)
    (pc : Cursor) (σ : DistState) :
    ((agentProgram args).segment pc).run σ = none := by
  simp [agentProgram, prepareIn, h, Agent.cta?]

/-- A rank agent has no enclosing CTA (`Agent.cta? (.rank r) = none`), so
`projectFlat` returns `none` on a rank agent (#881). -/
theorem projectFlat_rank (args : LaunchArgs) (r : Rank) (h : args.agent = .rank r)
    (cuts : Nat) (pc : Cursor) (state : BlockState) :
    projectFlat args cuts pc state = none := by
  simp [projectFlat, projectFlatSites, h, Agent.cta?]

#print axioms agentProgram_run_rank
#print axioms projectFlat_rank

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
load result, as with `Body.start`. See `agentProgram_projectFlat_steps` for agreement
through all cuts whose following views equal their evaluated prefix states. -/
theorem agentProgram_projectFlat_agrees {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {σ : DistState} {flat : List (Stmt ⊕ Emission)}
    (hranks : σ.numRanks = args.numRanks) (hreturned : pc.returned = none)
    (hflat : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    let dyn := agentProgram args
    let projected := AgentProgram.ofBody args.agent .executingAgent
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
            BodySpelling.statements, sameIssue, hpre.1, hpre.2]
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
            BodySpelling.statements, sameIssue, hpre.2, tail]

/-- The first successful cursor step at the projection state has a flat step
with the same result state and issue. This relates the two step outcomes. -/
theorem agentProgram_projectFlat_step {args : LaunchArgs} {cuts : Nat} {pc : Cursor}
    {σ σ' : DistState} {flat : List (Stmt ⊕ Emission)} {next : Next Cursor}
    (hranks : σ.numRanks = args.numRanks) (hreturned : pc.returned = none)
    (hflat : projectFlat args cuts pc (σ.view args.agent) = some flat)
    (hstep : (agentProgram args).Step pc σ σ' next) :
    ∃ other, (AgentProgram.ofBody args.agent .executingAgent).Step flat σ σ' other ∧ sameIssue next other := by
  obtain ⟨hrun, _, _, hissue⟩ := agentProgram_projectFlat_agrees hranks hreturned hflat
  exact ⟨_, ⟨hrun.symm.trans hstep.1, rfl⟩, hstep.2 ▸ hissue⟩

/-- A flat cut has no return lane, so the cursor takes the same continuation
for every result vector. -/
theorem Cursor.resume_flat {pc : Cursor} {group : SiteGroup} (hr : group.readLane = none)
    (vs : List (Option MemCell)) : pc.resume group vs = pc := by
  simp [Cursor.resume, hr]

private theorem projectFlat_view {args : LaunchArgs} {c : Cta} (hc : args.agent.cta? = some c)
    (cuts : Nat) (pc : Cursor) (σ : DistState) :
    projectFlat args cuts pc (σ.view args.agent) =
      (projectFlatGo args cuts pc (σ.view args.agent)).map
        (List.map (Sum.map id (SiteEvent.emission args.agent))) := by
  have normalized : { σ.view args.agent with pids := DistState.programIds c.pid } =
      σ.view args.agent := by rw [← view_pids σ hc]
  simp [projectFlat, projectFlatSites, hc, normalized]

/-- Reuse a projection prepared from another block state, including `default`,
when installing the CTA's program IDs makes it equal to the actual initial view. -/
theorem projectFlat_of_normalized_view {args : LaunchArgs} {c : Cta} {state : BlockState}
    {σ : DistState} (hc : args.agent.cta? = some c)
    (hv : { state with pids := DistState.programIds c.pid } = σ.view args.agent)
    (cuts : Nat) (pc : Cursor) :
    projectFlat args cuts pc state = projectFlat args cuts pc (σ.view args.agent) := by
  rw [projectFlat_view hc]
  simp [projectFlat, projectFlatSites, hc, hv]

/-- A cut starts reading its statement footprint after installing the returned register. -/
def CutReads (Q : Set BlockCell) (pc : Cursor) (s : BlockState) (cut : CutResult) : Prop :=
  ∀ entered, pc.enter s = some entered → (stmtsFoot cut.evaluated.code entered).1 ⊆ Q

/-- Read support of the actual remaining path. Failing, terminal and
non-flat cuts have no further flat suffix. -/
def ProjectionReads (args : LaunchArgs) (Q : Set BlockCell) : Nat → Cursor → BlockState → Prop
  | 0, pc, s => ∀ cut, pc.prepare args s = some cut → CutReads Q pc s cut
  | n+1, pc, s => ∀ cut, pc.prepare args s = some cut → CutReads Q pc s cut ∧
      ∀ g rest, cut.next = some (g,rest) → g.tail = [] → g.readLane = none →
        ProjectionReads args Q n rest cut.evaluated.state

theorem ProjectionReads.univ (args : LaunchArgs) (n : Nat) (pc : Cursor) (s : BlockState) :
    ProjectionReads args Set.univ n pc s := by
  induction n generalizing pc s with
  | zero => exact fun _ _ _ _ => Set.subset_univ _
  | succ n ih => exact fun _ _ => ⟨fun _ _ => Set.subset_univ _, fun _ _ _ _ _ => ih _ _⟩

private theorem projectFlatGo_frame {args : LaunchArgs} {Q : Set BlockCell}
    (resolver : args.ByteRangeRespects Q) (n : Nat) (pc : Cursor) (s t : BlockState)
    (agree : BlockAgree Q s t) (read : ProjectionReads args Q n pc s)
    {flat} (run : projectFlatGo args n pc s = some flat) :
    projectFlatGo args n pc t = some flat := by
  cases hp : pc.prepare args s with
  | none => cases n <;> simp [projectFlatGo,hp] at run
  | some cut =>
    have entered : ∃ v, pc.enter s = some v := by
      unfold Cursor.prepare at hp
      obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp hp
      obtain ⟨v,hv,_⟩ := Option.bind_eq_some_iff.mp h
      exact ⟨v,hv⟩
    obtain ⟨v,hv⟩ := entered
    cases n with
    | zero =>
      obtain ⟨other,otherRun,nextEq,codeEq,_⟩ :=
        pc.prepare_frame resolver hp hv agree (read _ hp v hv)
      simpa [projectFlatGo,otherRun,nextEq,codeEq] using
        (show (do guard cut.next.isNone; pure (cut.evaluated.code.map Sum.inl)) = some flat from
          by simpa [projectFlatGo,hp] using run)
    | succ n =>
      obtain ⟨covers,nextReads⟩ := read _ hp
      obtain ⟨other,otherRun,nextEq,codeEq,after⟩ :=
        pc.prepare_frame resolver hp hv agree (covers v hv)
      cases hn : cut.next with
      | none => simpa [projectFlatGo,otherRun,nextEq,hn,codeEq] using
          (show cut.evaluated.code.map Sum.inl = flat from by simpa [projectFlatGo,hp,hn] using run)
      | some pair =>
        rcases pair with ⟨g,rest⟩
        cases ht : g.tail with
        | cons => simp [projectFlatGo,hp,hn,ht] at run
        | nil =>
          cases hr : g.readLane with
          | some => simp [projectFlatGo,hp,hn,ht,hr] at run
          | none =>
            cases hs : projectFlatGo args n rest cut.evaluated.state with
            | none => simp [projectFlatGo,hp,hn,ht,hr,hs] at run
            | some suffix =>
              have more := nextReads g rest hn ht hr
              have replay := projectFlatGo_frame resolver n rest _ _ after more hs
              simpa [projectFlatGo,otherRun,nextEq,hn,ht,hr,codeEq,replay] using
                (show cut.evaluated.code.map Sum.inl ++ Sum.inr g.head :: suffix = flat from
                  by simpa [projectFlatGo,hp,hn,ht,hr,hs] using run)
termination_by n

/-- Every statement read on the remaining path and every layout callback
read is in a common frame. The observed block states can differ elsewhere. -/
def SuffixFrame (args : LaunchArgs) (pc : Cursor) (s t : BlockState) : Prop :=
  ∃ Q, args.ByteRangeRespects Q ∧ BlockAgree Q s t ∧ ∀ n, ProjectionReads args Q n pc s

theorem SuffixFrame.refl (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    SuffixFrame args pc s s :=
  ⟨Set.univ, args.byteRangeRespects_univ, ⟨fun _ _ _ => rfl,rfl,rfl,rfl,rfl⟩,
    fun n => ProjectionReads.univ args n pc s⟩

/-- Reusing an actually successful projection at another CTA view requires
only its finite read support, including the resolver. -/
theorem projectFlat_frame {args : LaunchArgs} {pc : Cursor} {σ τ : DistState}
    {n : Nat} {flat : List (Stmt ⊕ Emission)}
    (frame : SuffixFrame args pc (σ.view args.agent) (τ.view args.agent))
    (projected : projectFlat args n pc (σ.view args.agent) = some flat) :
    projectFlat args n pc (τ.view args.agent) = some flat := by
  cases hc : args.agent.cta? with
  | none => simp [projectFlat, projectFlatSites, hc] at projected
  | some c =>
    rw [projectFlat_view hc] at projected ⊢
    obtain ⟨Q,resolver,agree,reads⟩ := frame
    cases run : projectFlatGo args n pc (σ.view args.agent) with
    | none => simp [run] at projected
    | some result =>
      have next := projectFlatGo_frame resolver n pc _ _ agree (reads n) run
      simpa only [next] using (show (some result).map _ = some flat from
        by simpa only [run] using projected)

/-- With support for each starting view, projections agree as Options, even
when neither view admits a complete flat projection. The one-way successful
form above suffices at an already projected continuation. -/
theorem projectFlat_eq_of_frames {args : LaunchArgs} {pc : Cursor} {σ τ : DistState}
    (n : Nat) (forward : SuffixFrame args pc (σ.view args.agent) (τ.view args.agent))
    (backward : SuffixFrame args pc (τ.view args.agent) (σ.view args.agent)) :
    projectFlat args n pc (σ.view args.agent) = projectFlat args n pc (τ.view args.agent) := by
  cases left : projectFlat args n pc (σ.view args.agent) with
  | some flat => exact (projectFlat_frame forward left).symm
  | none =>
    cases right : projectFlat args n pc (τ.view args.agent) with
    | none => rfl
    | some flat =>
      have contradiction := projectFlat_frame backward right
      rw [left] at contradiction
      cases contradiction

/-- After an event or another agent's write changes a word read by the
continuation, re-project at that actual next view. Even without a frame
from the previous view, one real resumed cursor step is then reproduced by
the fresh flat body with exactly the same issue. -/
theorem projectFlat_reproject_step {args : LaunchArgs} {pc rest : Cursor}
    {original : BlockState} {ready : CutResult} {g : SiteGroup} {vs : List (Option MemCell)}
    {τ τ' : DistState} {flat : List (Stmt ⊕ Emission)} {next : Next Cursor}
    {n : Nat} (first : pc.prepare args original = some ready)
    (cut : ready.next = some (g,rest)) (noRead : g.readLane = none)
    (ranks : τ.numRanks = args.numRanks)
    (fresh : projectFlat args n (rest.resume g vs) (τ.view args.agent) = some flat)
    (step : (agentProgram args).Step (rest.resume g vs) τ τ' next) :
    ∃ other, (AgentProgram.ofBody args.agent .executingAgent).Step flat τ τ' other ∧ sameIssue next other := by
  apply agentProgram_projectFlat_step ranks _ fresh step
  rw [Cursor.resume_flat noRead]
  exact Cursor.prepare_rest_returned_none first cut

/-- Relate the actual flat tail and the actual resumed cursor at the next cut.
The input views of both states already carry the CTA's program IDs. -/
theorem projectFlat_continuation {args : LaunchArgs} {cuts : Nat} {pc rest : Cursor}
    {σ τ : DistState} {flat : List (Stmt ⊕ Emission)} {ready : CutResult} {group : SiteGroup}
    (hf : projectFlat args cuts pc (σ.view args.agent) = some flat)
    (hp : pc.prepare args (σ.view args.agent) = some ready)
    (hn : ready.next = some (group, rest))
    (frame : SuffixFrame args rest ready.evaluated.state (τ.view args.agent)) :
    ∃ n suffix, cuts = n + 1 ∧ group.tail = [] ∧ group.readLane = none ∧
      flat = ready.evaluated.code.map Sum.inl ++ .inr (group.head.emission args.agent) :: suffix ∧
      rest.returned = none ∧ ∀ vs, rest.resume group vs = rest ∧
        projectFlat args n (rest.resume group vs) (τ.view args.agent) = some suffix := by
  cases hc : args.agent.cta? with
  | none => simp [projectFlat, projectFlatSites, hc] at hf
  | some c =>
    rw [projectFlat_view hc] at hf
    cases cuts with
    | zero => simp [projectFlatGo, hp, hn] at hf
    | succ n =>
      cases ht : group.tail with
      | cons x xs => simp [projectFlatGo, hp, hn, ht] at hf
      | nil =>
        cases hr : group.readLane with
        | some lane => simp [projectFlatGo, hp, hn, ht, hr] at hf
        | none =>
          cases hs : projectFlatGo args n rest ready.evaluated.state with
          | none => simp [projectFlatGo, hp, hn, ht, hr, hs] at hf
          | some suffix =>
            refine ⟨n, suffix.map (Sum.map id (SiteEvent.emission args.agent)), rfl, rfl, rfl, ?_,
              Cursor.prepare_rest_returned_none hp hn, fun vs => ⟨Cursor.resume_flat hr vs, ?_⟩⟩
            · simpa [projectFlatGo, hp, hn, ht, hr, hs, List.map_map, Function.comp_def] using hf.symm
            · obtain ⟨Q,resolver,agrees,reads⟩ := frame
              have replay := projectFlatGo_frame resolver n rest _ _ agrees (reads n) hs
              rw [Cursor.resume_flat hr, projectFlat_view hc, replay]; rfl

/-- Witness the states chosen by the signed Steps constructors. After an
issue the next chosen state must agree with the evaluated prefix on the issuing
agent's view. Other agents' state is unrestricted. -/
inductive ViewStableSteps (args : LaunchArgs) :
    Cursor → DistState → List (DistState × (Segment ⊕ Event)) → Prop where
  | finish {pc σ} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .finish) :
      ViewStableSteps args pc σ [(σ, .inl ((agentProgram args).segment pc))]
  | emit {pc σ τ e es k vs observed} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (view : ∀ ready, pc.prepare args (σ.view args.agent) = some ready →
        τ.view args.agent = ready.evaluated.state)
      (more : ViewStableSteps args (k vs) τ observed) :
      ViewStableSteps args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        ((e :: es).map (fun x => (σ, .inr x.event)) ++ observed))

/-- Each interleaving can modify cells outside the actual suffix frame.
State-independent resolvers contribute no additional memory reads. -/
inductive FramedSteps (args : LaunchArgs) :
    Cursor → DistState → List (DistState × (Segment ⊕ Event)) → Prop where
  | finish {pc σ} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .finish) :
      FramedSteps args pc σ [(σ, .inl ((agentProgram args).segment pc))]
  | emit {pc σ τ e es k vs observed} (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (frame : ∀ ready group rest, pc.prepare args (σ.view args.agent) = some ready →
        ready.next = some (group,rest) → SuffixFrame args rest ready.evaluated.state (τ.view args.agent))
      (more : FramedSteps args (k vs) τ observed) :
      FramedSteps args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        ((e :: es).map (fun x => (σ, .inr x.event)) ++ observed))

/-- Whole-view stability is a special case, including an arbitrary resolver. -/
theorem ViewStableSteps.framed {args pc σ observed} (p : ViewStableSteps args pc σ observed) :
    FramedSteps args pc σ observed := by
  induction p with
  | finish ranks issue => exact .finish ranks issue
  | emit ranks issue arity same _ ih =>
    refine .emit ranks issue arity (fun ready _ _ ok _ => ?_) ih
    rw [same ready ok]
    exact SuffixFrame.refl _ _ _

/-- The dynamic cursor path is independent of any flat projection. -/
theorem FramedSteps.steps {args pc σ observed} (path : FramedSteps args pc σ observed) :
    (agentProgram args).Steps pc (observed.map Prod.snd) := by
  induction path with
  | finish _ issue => exact .finish issue
  | emit _ issue arity _ _ ih => simpa using AgentProgram.Steps.emitGroup issue arity ih

/-- Segments are observed at the states of the cursor derivation. Their other
state inputs may select different paths. Events retain signed Steps ordering. -/
def AgreesAt : DistState × (Segment ⊕ Event) → Segment ⊕ Event → Prop
  | (σ, .inl a), .inl b =>
    a.agent = b.agent ∧ a.run σ = b.run σ ∧ a.reads σ = b.reads σ ∧ a.writes σ = b.writes σ
  | (_, .inr a), .inr b => a = b
  | _, _ => False

/-- A framed cursor execution has a flat execution with equal events and
equal segment results and footprints at every chosen state. Its own signed
Steps derivation is available separately from `FramedSteps.steps`.
The initial projection is for the actual initial view; each later projection
follows from `projectFlat_continuation`, including for arbitrary event results. -/
theorem agentProgram_projectFlat_steps {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {observed : List (DistState × (Segment ⊕ Event))} (path : FramedSteps args pc σ observed)
    {cuts : Nat} {flat : List (Stmt ⊕ Emission)} (clear : pc.returned = none)
    (projection : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    ∃ trace, (AgentProgram.ofBody args.agent .executingAgent).Steps flat trace ∧
        List.Forall₂ AgreesAt observed trace := by
  induction path generalizing cuts flat with
  | @finish pc σ ranks issue =>
    obtain ⟨run, reads, writes, same⟩ := agentProgram_projectFlat_agrees ranks clear projection
    rw [issue] at same
    cases hf : (AgentProgram.ofBody args.agent .executingAgent).next flat σ with
    | finish =>
      exact ⟨_, .finish hf, .cons ⟨rfl, run, reads, writes⟩ .nil⟩
    | emitGroup => simp [hf, sameIssue] at same
  | @emit pc σ τ e es k vs observed ranks issue arity view more ih =>
    obtain ⟨run, reads, writes, _⟩ := agentProgram_projectFlat_agrees ranks clear projection
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => simp [agentProgram, prepareIn, hc, ranks, hp] at issue
      | some ready =>
        cases hn : ready.next with
        | none => simp [agentProgram, prepareIn, hc, ranks, hp, hn] at issue
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          obtain ⟨n, tail, _, empty, _, head, returned, nextTail⟩ :=
            projectFlat_continuation projection hp hn (view ready group rest hp hn)
          have pre : prepareIn args pc σ = some ready := by simp [prepareIn, hc, ranks, hp]
          have dyn : (agentProgram args).next pc σ =
              .emitGroup (group.head.emission args.agent) [] (rest.resume group) := by
            simp [agentProgram, pre, hn, empty]
          cases dyn.symm.trans issue
          obtain ⟨resume, projected⟩ := nextTail vs
          obtain ⟨flatTrace, flatSteps, agree⟩ := ih (by rw [resume]; exact returned) projected
          let event := group.head.emission args.agent
          have advance : (AgentProgram.ofBody args.agent .executingAgent).next flat σ =
              .emitGroup event [] (fun _ => tail) := by
            rw [head]
            simp [AgentProgram.ofBody, (flatPrefix ready.evaluated.code (.inr event :: tail)).2, event]
          exact ⟨_, AgentProgram.Steps.emitGroup advance arity flatSteps,
            .cons ⟨rfl, run, reads, writes⟩ (.cons rfl agree)⟩

/-- Record the first chosen state of a signed cursor trace. Later choices
remain those of the signed Steps relation. -/
inductive CursorStepsAt (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    List (Segment ⊕ Event) → Prop where
  | finish (h : (agentProgram args).next pc σ = .finish) :
      CursorStepsAt args pc σ [.inl ((agentProgram args).segment pc)]
  | emit {e es k vs tail} (h : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1) (more : (agentProgram args).Steps (k vs) tail) :
      CursorStepsAt args pc σ (.inl ((agentProgram args).segment pc) ::
        ((e :: es).map (fun x => .inr x.event) ++ tail))

theorem CursorStepsAt.steps {args pc σ trace} (atState : CursorStepsAt args pc σ trace) :
    (agentProgram args).Steps pc trace := by
  cases atState with
  | finish h => exact .finish h
  | emit h arity more => exact .emitGroup h arity more

/-- A cursor path through its first failed suffix frame. The last observed
group has already issued. The updated view selected for its continuation is
the first one for which the original flat suffix is no longer justified. -/
inductive UntilUnstable (args : LaunchArgs) :
    Cursor → DistState → List (DistState × (Segment ⊕ Event)) → List (Segment ⊕ Event) → Prop where
  | stop {pc} {σ τ : DistState} {e es k vs ready group rest later}
      (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (prepared : pc.prepare args (σ.view args.agent) = some ready)
      (next : ready.next = some (group,rest))
      (unstable : ¬ SuffixFrame args rest ready.evaluated.state (τ.view args.agent))
      (suffix : CursorStepsAt args (k vs) τ later) :
      UntilUnstable args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        (e :: es).map (fun x => (σ, .inr x.event))) later
  | emit {pc σ τ e es k vs earlier later}
      (ranks : σ.numRanks = args.numRanks)
      (issue : (agentProgram args).next pc σ = .emitGroup e es k)
      (arity : vs.length = es.length + 1)
      (frame : ∀ ready group rest, pc.prepare args (σ.view args.agent) = some ready →
        ready.next = some (group,rest) → SuffixFrame args rest ready.evaluated.state (τ.view args.agent))
      (more : UntilUnstable args (k vs) τ earlier later) :
      UntilUnstable args pc σ ((σ, .inl ((agentProgram args).segment pc)) ::
        ((e :: es).map (fun x => (σ, .inr x.event)) ++ earlier)) later

theorem UntilUnstable.steps {args pc σ observed later}
    (p : UntilUnstable args pc σ observed later) :
    (agentProgram args).Steps pc (observed.map Prod.snd ++ later) := by
  induction p with
  | stop _ issue arity _ _ _ suffix =>
    simpa using AgentProgram.Steps.emitGroup issue arity suffix.steps
  | emit _ issue arity _ _ ih =>
    simpa [List.append_assoc] using AgentProgram.Steps.emitGroup issue arity ih

private theorem issuedEvents_agree (σ : DistState) (events : List Emission) :
    List.Forall₂ AgreesAt (events.map (fun x => (σ, .inr x.event)))
      (events.map (fun x => .inr x.event)) := by
  induction events with
  | nil => exact .nil
  | cons _ _ ih => exact .cons rfl ih

/-- Along the supplied path, the two signed executions agree on each observed
segment and event, including the group issued at the chosen stopping point.
Prefix agreement uses only `ranks`, `issue` and `arity` from `UntilUnstable.stop`
and ignores its `prepared`, `next`, `unstable` and `suffix` fields; it does not
establish minimality of the stopping point. See `UntilUnstable.stop_no_suffixFrame`
and `agentProgram_projectFlat_untilUnstable_boundary` for conclusions that
consume `prepared`, `next` and `unstable`. -/
theorem agentProgram_projectFlat_untilUnstable {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {observed : List (DistState × (Segment ⊕ Event))} {later : List (Segment ⊕ Event)}
    (path : UntilUnstable args pc σ observed later) {cuts : Nat} {flat : List (Stmt ⊕ Emission)}
    (clear : pc.returned = none)
    (projection : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    ∃ before after, (AgentProgram.ofBody args.agent .executingAgent).Steps flat (before ++ after) ∧
      List.Forall₂ AgreesAt observed before := by
  induction path generalizing cuts flat with
  | @stop pc σ τ e es k vs ready group rest later ranks issue arity _ _ _ _ =>
    obtain ⟨run, reads, writes, same⟩ := agentProgram_projectFlat_agrees ranks clear projection
    rw [issue] at same
    cases hf : (AgentProgram.ofBody args.agent .executingAgent).next flat σ with
    | finish => simp [hf, sameIssue] at same
    | emitGroup f fs next =>
      rw [hf] at same
      obtain ⟨rfl,rfl⟩ := same
      let future := slice args.agent (next vs) .executingAgent
      have suffix : (AgentProgram.ofBody args.agent .executingAgent).Steps (next vs) future :=
        (AgentProgram.ofBody_steps _ _ _ .executingAgent).mpr rfl
      exact ⟨(.inl ((AgentProgram.ofBody args.agent .executingAgent).segment flat) :: (e :: es).map (fun (x : Emission) => (Sum.inr (Emission.event x) : Segment ⊕ Event))),
        future, AgentProgram.Steps.emitGroup hf arity suffix,
        .cons ⟨rfl,run,reads,writes⟩ (issuedEvents_agree _ _)⟩
  | @emit pc σ τ e es k vs earlier later ranks issue arity frame _ ih =>
    obtain ⟨run, reads, writes, _⟩ := agentProgram_projectFlat_agrees ranks clear projection
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => simp [agentProgram, prepareIn, hc, ranks, hp] at issue
      | some ready =>
        cases hn : ready.next with
        | none => simp [agentProgram, prepareIn, hc, ranks, hp, hn] at issue
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          obtain ⟨n, tail, _, empty, _, head, returned, nextTail⟩ :=
            projectFlat_continuation projection hp hn (frame ready group rest hp hn)
          have pre : prepareIn args pc σ = some ready := by simp [prepareIn, hc, ranks, hp]
          have dyn : (agentProgram args).next pc σ =
              .emitGroup (group.head.emission args.agent) [] (rest.resume group) := by
            simp [agentProgram, pre, hn, empty]
          cases dyn.symm.trans issue
          obtain ⟨resume, projected⟩ := nextTail vs
          obtain ⟨before,after,flatSteps,agree⟩ := ih (by rw [resume]; exact returned) projected
          let event := group.head.emission args.agent
          have advance : (AgentProgram.ofBody args.agent .executingAgent).next flat σ =
              .emitGroup event [] (fun _ => tail) := by
            rw [head]
            simp [AgentProgram.ofBody, (flatPrefix ready.evaluated.code (.inr event :: tail)).2, event]
          exact ⟨.inl ((AgentProgram.ofBody args.agent .executingAgent).segment flat) :: .inr event.event :: before,
            after, AgentProgram.Steps.emitGroup advance arity flatSteps,
            .cons ⟨rfl,run,reads,writes⟩ (.cons rfl agree)⟩

/-- An `UntilUnstable` path yields a cut where `prepare` succeeds with a next
group, and `SuffixFrame` fails between its continuation state and some view
`τ'`. The statement does not relate these witnesses to the path. -/
theorem UntilUnstable.stop_no_suffixFrame {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {observed : List (DistState × (Segment ⊕ Event))} {later : List (Segment ⊕ Event)}
    (path : UntilUnstable args pc σ observed later) :
    ∃ (pc' : Cursor) (σ' τ' : DistState) (ready : CutResult) (group : SiteGroup) (rest : Cursor),
      pc'.prepare args (σ'.view args.agent) = some ready ∧
      ready.next = some (group, rest) ∧
      ¬ SuffixFrame args rest ready.evaluated.state (τ'.view args.agent) := by
  induction path with
  | @stop pc σ τ _ _ _ _ ready group rest _ _ _ _ prepared next unstable _ =>
    exact ⟨pc, σ, τ, ready, group, rest, prepared, next, unstable⟩
  | emit _ _ _ _ _ ih => exact ih

/-- Along an `UntilUnstable` path from a flat projection, there exists a cut
at which `projectFlat` succeeds and the `SuffixFrame` hypothesis of
`projectFlat_continuation` fails. The statement exposes existential witnesses
and rules out `projectFlat_continuation`'s frame hypothesis at that cut; it
does not relate those witnesses to the path or to the original `flat` (#884). -/
theorem agentProgram_projectFlat_untilUnstable_boundary {args : LaunchArgs} {pc : Cursor}
    {σ : DistState} {observed : List (DistState × (Segment ⊕ Event))}
    {later : List (Segment ⊕ Event)}
    (path : UntilUnstable args pc σ observed later) {cuts : Nat} {flat : List (Stmt ⊕ Emission)}
    (clear : pc.returned = none)
    (projection : projectFlat args cuts pc (σ.view args.agent) = some flat) :
    ∃ (pc' : Cursor) (σ' τ' : DistState) (ready : CutResult) (group : SiteGroup) (rest : Cursor)
      (n : Nat) (flat' : List (Stmt ⊕ Emission)),
      projectFlat args (n + 1) pc' (σ'.view args.agent) = some flat' ∧
      pc'.prepare args (σ'.view args.agent) = some ready ∧
      ready.next = some (group, rest) ∧
      ¬ SuffixFrame args rest ready.evaluated.state (τ'.view args.agent) := by
  induction path generalizing cuts flat with
  | @stop pc σ τ _ _ _ _ ready group rest _ _ _ _ prepared next unstable _ =>
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases cuts with
      | zero =>
        rw [projectFlat_view hc] at projection
        simp [projectFlatGo, prepared, next] at projection
      | succ n =>
        exact ⟨pc, σ, τ, ready, group, rest, n, flat, projection, prepared, next, unstable⟩
  | @emit pc σ τ e es k vs earlier later ranks issue arity frame _ ih =>
    cases hc : args.agent.cta? with
    | none => simp [projectFlat, projectFlatSites, hc] at projection
    | some c =>
      cases hp : pc.prepare args (σ.view args.agent) with
      | none => simp [agentProgram, prepareIn, hc, ranks, hp] at issue
      | some ready =>
        cases hn : ready.next with
        | none => simp [agentProgram, prepareIn, hc, ranks, hp, hn] at issue
        | some pair =>
          obtain ⟨group, rest⟩ := pair
          obtain ⟨n, tail, _, empty, _, _, returned, nextTail⟩ :=
            projectFlat_continuation projection hp hn (frame ready group rest hp hn)
          have pre : prepareIn args pc σ = some ready := by simp [prepareIn, hc, ranks, hp]
          have dyn : (agentProgram args).next pc σ =
              .emitGroup (group.head.emission args.agent) [] (rest.resume group) := by
            simp [agentProgram, pre, hn, empty]
          cases dyn.symm.trans issue
          obtain ⟨resume, projected⟩ := nextTail vs
          exact ih (by rw [resume]; exact returned) projected

#print axioms agentProgram_projectFlat_untilUnstable
#print axioms UntilUnstable.stop_no_suffixFrame
#print axioms agentProgram_projectFlat_untilUnstable_boundary

#print axioms projectFlat_eq_of_frames
#print axioms projectFlat_frame
#print axioms projectFlat_reproject_step
#print axioms FramedSteps.steps
#print axioms projectFlat_of_normalized_view
#print axioms projectFlat_continuation
#print axioms agentProgram_projectFlat_steps

#print axioms agentProgram_projectFlat_agrees
#print axioms agentProgram_projectFlat_step

/-- A successful flat projection supplies the body run by `AgentProgram.ofBody`.
Its traces are the slices of that body, using the signed S3.3 statement (#45).
For the cursor's complete annotated trace, use `agentProgram_projectFlat_steps`.
Its first projection uses the initial agent view. It reprojects the resumed
cursor after every event when its callback support and all remaining reads
are preserved. Outside that frame, the tail must be projected anew. A flat body
prepared from `default` instead needs equality after CTA program IDs have
been installed, or a separate proof that both views select the same trace. -/
theorem flat_steps (args : LaunchArgs) (pc : Cursor) (state : BlockState) (cuts : Nat)
    (trace : List (Segment ⊕ Event)) :
    (projectFlat args cuts pc state).map
      (fun flat => (AgentProgram.ofBody args.agent .executingAgent).Steps flat trace) =
    (projectFlat args cuts pc state).map (fun flat => trace = slice args.agent flat .executingAgent) := by
  cases projectFlat args cuts pc state with
  | none => rfl
  | some flat => exact congrArg some (propext (AgentProgram.ofBody_steps args.agent flat trace .executingAgent))

/-- The plain-kernel entry point for a kernel without atomics uses the
existing algorithm body directly. `Body.ofKernel` cuts the atomics of any
other kernel (#696). -/
def projectPlain (k : Kernel) : Option (List (Stmt ⊕ Emission)) :=
  if noAtomicStmts k.body then some (k.body.map Sum.inl) else none

theorem projectPlain_noSync (c : Cta) (k : Kernel) (h : noAtomicStmts k.body = Bool.true) :
    (projectPlain k).map (slice (.cta c)) = some [.inl (Segment.ofStmts (.cta c) k.body)] := by
  simp [projectPlain, h, slice_noSync, BodySpelling.statements]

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

/-! Obligation Q3 (a) condition 1 of #696, owned by #46, discharged in the
soundness direction (F4). For a kernel with atomic statements and no
distributed call, running `agentProgram` from `(Body.ofKernel k).start`
sequentially as its one CTA agent, firing each update by `Fire.update`, gives
the result of upstream `exec k`, apart from the lifted registers, which are
fresh for `k` (#755, #758): `seqRun_ofKernel_exec`, under the identity launch
order at every site. It composes the cursor simulation (`seqRun_readBack`,
F2) with the register frame (`exec_of_readBack`, F3); the atomic legs rest on
`atomicLanes_identity` and the lane fold of F1, and the atomic-free case is
`agentProgram_ofKernel_noAtomic`. Not proved: the converse (a successful
`exec k` has a run; it fails for `atomicRMW` and block-pointer atomics, which
stay code and have no projection), other lane orders (false for the float
dtypes), and that a scheduler `FireGroup` run maps to a `SeqRun`. A committed
run with two fired updates is `loopAtomic_seqRun` in
`tests/lean/dist/SegmentBridge.lean`. -/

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
  | threadZero c event => simp [SiteEvent.emission] at h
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

/-- The upstream fold of a base atomic, written on its evaluated operands. -/
private theorem stepStmt_atomicAdd_fold {dtype : TileDType} {numeric : NumericDType dtype}
    {shape : TileShape} {mem : MemAccess dtype shape} {value : Op dtype shape}
    {mask : MaskOpt dtype shape} {state : BlockState} {values : Tile dtype shape}
    {active : TileIndex shape → Bool} {cell : TileIndex shape → RegionName × Nat}
    (hv : evalOp value state = some values) (ha : atomicActive state mask = some active)
    (hc : atomicCell state mem = some cell) :
    stepStmt (.atomicAdd numeric shape mem value mask) state =
      some ((TileShape.allIndices shape).foldl (fun acc i =>
        if active i then
          acc.writeMemTyped dtype (cell i).1 (cell i).2
            (numeric.add (acc.readMemValue dtype (cell i).1 (cell i).2) (values.data i))
        else acc) state) := by
  cases mem with
  | blockPtr => simp [atomicCell] at hc
  | region region off =>
    simp only [atomicCell, Option.map_eq_some_iff] at hc
    obtain ⟨offsets, ho, rfl⟩ := hc
    cases mask <;> rw [stepStmt] <;> simp only [atomicActive, Option.map_eq_some_iff, Option.some.injEq] at ha <;>
      (try obtain ⟨_, hm, rfl⟩ := ha) <;> simp [*]
  | ptr ptr =>
    simp only [atomicCell, Option.map_eq_some_iff] at hc
    obtain ⟨ptrs, hp, rfl⟩ := hc
    cases mask <;> rw [stepStmt] <;> simp only [atomicActive, Option.map_eq_some_iff, Option.some.injEq] at ha <;>
      (try obtain ⟨_, hm, rfl⟩ := ha) <;> simp [*]

/-- An update at a cell named by a CTA changes that one cell of the block
state of the CTA (the cell writes of S1.5). -/
private theorem block_put_address {P : Type} (l : Launch P) (σ : DistState) (c : Cta)
    (n : RegionName) (i : Nat) (v : MemCell) :
    (l.cells.put σ (ViewName.address (.cta c) n i) v).block c.rank c.pid =
      { σ.block c.rank c.pid with mem := fun n' i' =>
          if n' = n ∧ i' = i then v else (σ.block c.rank c.pid).mem n' i' } := by
  have hlocal : { σ.block c.rank c.pid with
      mem := (l.cells.put σ (ViewName.address (.cta c) n i) v).block c.rank c.pid |>.mem } =
      (l.cells.put σ (ViewName.address (.cta c) n i) v).block c.rank c.pid :=
    l.cells.local_frame σ _ v (.cta c)
  rw [← hlocal]
  dsimp only
  congr 1
  funext n' i'
  change (l.cells.put σ _ v).cell (ViewName.address (.cta c) n' i') = _
  by_cases h : n' = n ∧ i' = i
  · obtain ⟨rfl, rfl⟩ := h
    simp [l.cells.read_same]
  · rw [l.cells.read_other _ _ _ _ ?_, if_neg h]
    · rfl
    intro heq
    have hi : i' = i := congrArg Addr.offset heq
    subst hi
    exact h ⟨ViewName.address_injective (.cta c) i' heq, rfl⟩

/-- A typed write changes one cell. -/
private theorem writeMemTyped_eq (s : BlockState) (dtype : TileDType) (n : RegionName) (i : Nat)
    (x : TileCarrier dtype) :
    s.writeMemTyped dtype n i x = { s with mem := fun n' i' =>
      if n' = n ∧ i' = i then (s.writeMemTyped dtype n i x).mem n i else s.mem n' i' } := by
  cases dtype <;> simp only [BlockState.writeMemTyped, BlockState.writeMemAs] <;> congr 1

/-- Fire each site event of `es` as its own group, in order (#46). Each lane
of a base atomic is its own group (`visitNode`), so the sequential run fires
its lanes one by one. -/
inductive FireEach {P : Type} (l : Launch P) (a : Agent) : Machine → List SiteEvent → Machine → Prop
  | nil (s : Machine) : FireEach l a s [] s
  | cons {s : Machine} {e : SiteEvent} {mem : DistState} {pending : List Outstanding}
      {v : Option MemCell} {es : List SiteEvent} {t : Machine}
      (fire : Fire l s (e.emission a) mem pending v)
      (rest : FireEach l a ⟨mem, s.history ++ [.issued a (e.emission a)], pending⟩ es t) :
      FireEach l a s (e :: es) t

/-- Updates always fire: a list of atomic site events has a sequential run
from every machine. -/
theorem FireEach.exists_of_atomic {P : Type} (l : Launch P) (a : Agent) :
    ∀ {lanes : List SiteEvent}, (∀ e ∈ lanes, ∃ addr mode op, e = .atomic addr mode op) →
      ∀ s, ∃ t, FireEach l a s lanes t
  | [], _, s => ⟨s, .nil s⟩
  | e :: es, h, s => by
    obtain ⟨addr, mode, op, rfl⟩ := h e List.mem_cons_self
    obtain ⟨t, ht⟩ := FireEach.exists_of_atomic l a (fun x hx => h x (List.mem_cons_of_mem _ hx)) _
    exact ⟨t, .cons (.update _ _ _ _) ht⟩

/-- The lanes of a base atomic, fired in order from machine `s`, fold the
upstream lane writes over the block state of the CTA. -/
private theorem fireEach_fold {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) {dtype : TileDType} (numeric : NumericDType dtype)
    {shape : TileShape} (values : Tile dtype shape) (active : TileIndex shape → Bool)
    (cell : TileIndex shape → RegionName × Nat) :
    ∀ (L : List (TileIndex shape)) {s t : Machine} {lanes : List SiteEvent},
      (L.filter active).mapM (fun lane => do
        let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
        guard (AccessibleAt args.symmetric args.agent addr)
        return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))) = some lanes →
      FireEach l args.agent s lanes t →
      t.mem.block c.rank c.pid = L.foldl (fun acc i =>
        if active i then
          acc.writeMemTyped dtype (cell i).1 (cell i).2
            (numeric.add (acc.readMemValue dtype (cell i).1 (cell i).2) (values.data i))
        else acc) (s.mem.block c.rank c.pid)
  | [], s, t, lanes, hmap, hfire => by
    simp only [List.filter_nil, List.mapM_nil, Option.pure_def, Option.some.injEq] at hmap
    subst hmap
    cases hfire
    rfl
  | i :: L, s, t, lanes, hmap, hfire => by
    by_cases hi : active i
    · simp only [List.filter_cons_of_pos hi, List.mapM_cons, Option.bind_eq_bind, Option.pure_def] at hmap
      by_cases hacc : AccessibleAt args.symmetric args.agent
          (ViewName.address args.agent (cell i).1 (cell i).2)
      · simp only [hacc, guard_true, Option.pure_def, Option.bind_some, Option.bind_eq_some_iff,
          Option.some.injEq] at hmap
        obtain ⟨es, hes, rfl⟩ := hmap
        cases hfire with
        | cons fire rest =>
          simp only [SiteEvent.emission, AtomicOp.toValue] at fire
          cases fire
          rw [fireEach_fold hagent numeric values active cell L hes rest, List.foldl_cons, if_pos hi]
          congr 1
          rw [hagent, block_put_address, writeMemTyped_eq, ← AtomicOp.apply_add]
          rfl
      · simp [hacc] at hmap
    · simp only [List.filter_cons_of_neg hi] at hmap
      simpa [hi] using fireEach_fold hagent numeric values active cell L hmap hfire

/-- Upstream agreement for a whole base atomic (#46, generalising
`baseAtomic_fire_agrees`). A base `Stmt.atomicAdd` of any shape and mask,
issued by a CTA whose launch order is the identity at its site: firing its
updates in order, each as its own event, from machine `s` to `t` gives the
block state of the CTA that upstream `stepStmt` gives. Under another order,
lanes that share a cell add in another order, and the result can differ
because storing `⊥` (negative infinity) writes 0: with the cell at 1 and lanes
`⊥` then 5 on that cell, index order leaves 5 and the swapped order leaves 0. -/
theorem atomicLanes_fire_agrees {P : Type} {l : Launch P} {s t : Machine} {args : LaunchArgs}
    {c : Cta} (hagent : args.agent = .cta c) {site : Nat} (horder : ∀ n, args.order site n = 1)
    {dtype : TileDType} {numeric : NumericDType dtype} {shape : TileShape}
    {mem : MemAccess dtype shape} {value : Op dtype shape} {mask : MaskOpt dtype shape}
    {lanes : List SiteEvent}
    (hlanes : atomicLanes args site numeric shape mem value mask (s.mem.block c.rank c.pid) =
      some lanes)
    (hfire : FireEach l args.agent s lanes t) :
    stepStmt (.atomicAdd numeric shape mem value mask) (s.mem.block c.rank c.pid) =
      some (t.mem.block c.rank c.pid) := by
  rw [atomicLanes_identity horder] at hlanes
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hlanes
  obtain ⟨values, hv, active, ha, cell, hc, hmap⟩ := hlanes
  rw [stepStmt_atomicAdd_fold hv ha hc, fireEach_fold hagent numeric values active cell _ hmap hfire]

#print axioms baseAtomic_fire_agrees
#print axioms atomicLanes_fire_agrees
#print axioms FireEach.exists_of_atomic
#print axioms SiteEvent.emission_update
#print axioms agentProgram_update_documented
#print axioms projectFlat_update_documented

/-! ### Cursor simulation (#46, F2)

The sequential run of `agentProgram` as its one CTA agent: a step, then the
single lane its group holds, fired by `Fire`, then the resumed cursor. From work
`[.code nodes]` it leaves the block state that upstream `stepStmts` of the
nodes' read-back (`Nodes.readBack`) computes. -/

/-- The lanes of a base atomic, applied in order to a block state by their
updates, fold the upstream lane writes. The block form of `fireEach_fold`. -/
private theorem laneRuns_fold {args : LaunchArgs} {dtype : TileDType} (numeric : NumericDType dtype)
    {shape : TileShape} (values : Tile dtype shape) (active : TileIndex shape → Bool)
    (cell : TileIndex shape → RegionName × Nat) :
    ∀ (L : List (TileIndex shape)) {b b' : BlockState} {lanes : List SiteEvent},
      (L.filter active).mapM (fun lane => do
        let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
        guard (AccessibleAt args.symmetric args.agent addr)
        return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))) = some lanes →
      WorkRuns args.agent (lanes.map fun e => .emit { head := e }) b b' →
      b' = L.foldl (fun acc i =>
        if active i then
          acc.writeMemTyped dtype (cell i).1 (cell i).2
            (numeric.add (acc.readMemValue dtype (cell i).1 (cell i).2) (values.data i))
        else acc) b
  | [], b, b', lanes, hmap, hrun => by
    simp only [List.filter_nil, List.mapM_nil, Option.pure_def, Option.some.injEq] at hmap
    subst hmap
    cases hrun
    rfl
  | i :: L, b, b', lanes, hmap, hrun => by
    by_cases hi : active i
    · simp only [List.filter_cons_of_pos hi, List.mapM_cons, Option.bind_eq_bind, Option.pure_def] at hmap
      by_cases hacc : AccessibleAt args.symmetric args.agent
          (ViewName.address args.agent (cell i).1 (cell i).2)
      · simp only [hacc, guard_true, Option.pure_def, Option.bind_some, Option.bind_eq_some_iff,
          Option.some.injEq] at hmap
        obtain ⟨es, hes, rfl⟩ := hmap
        cases hrun with
        | lane fire rest =>
          obtain ⟨n, j, mode, op, he, rfl⟩ := fire
          simp only [SiteEvent.atomic.injEq] at he
          obtain ⟨haddr, rfl, rfl⟩ := he
          have hj : (cell i).2 = j := congrArg Addr.offset haddr
          subst hj
          have hn : (cell i).1 = n := ViewName.address_injective args.agent _ haddr
          subst hn
          rw [laneRuns_fold numeric values active cell L hes rest, List.foldl_cons, if_pos hi]
          congr 1
          rw [writeMemTyped_eq, ← AtomicOp.apply_add]
      · simp [hacc] at hmap
    · simp only [List.filter_cons_of_neg hi] at hmap
      simpa [hi] using laneRuns_fold numeric values active cell L hmap hrun

/-- Under the identity lane order at every site, the lanes of a lifted atomic,
fired in order, give upstream `stepStmt` of the atomic on its registers. -/
theorem laneAgreement_of_identity {args : LaunchArgs} (horder : ∀ site n, args.order site n = 1) :
    LaneAgreement args := by
  intro id dtype numeric shape address value mask b b' lanes hl hrun
  unfold liftedLanes at hl
  rw [atomicLanes_identity (horder id)] at hl
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hl
  obtain ⟨values, hv, active, ha, cell, hc, hmap⟩ := hl
  rw [stepStmt_atomicAdd_fold hv ha hc, laneRuns_fold numeric values active cell _ hmap hrun]

/-- The sequential run of `agentProgram` as the only running agent (#46, F2):
a step, then the single member of the group it issues, fired by `Fire`, then
the resumed cursor, until the step that finishes. -/
inductive SeqRun {P : Type} (l : Launch P) (args : LaunchArgs) : Cursor → Machine → Machine → Prop
  | finish {pc : Cursor} {s : Machine} {σ' : DistState}
      (step : (agentProgram args).Step pc s.mem σ' .finish) :
      SeqRun l args pc s { s with mem := σ' }
  | emit {pc : Cursor} {s t : Machine} {σ' mem : DistState} {e : Emission}
      {k : List (Option MemCell) → Cursor} {pending : List Outstanding} {v : Option MemCell}
      (step : (agentProgram args).Step pc s.mem σ' (.emitGroup e [] k))
      (fire : Fire l { s with mem := σ' } e mem pending v)
      (rest : SeqRun l args (k [v]) ⟨mem, s.history ++ [.issued args.agent e], pending⟩ t) :
      SeqRun l args pc s t

/-- A step of a CTA's cursor with no pending load result runs its prepared cut
and writes the cut state back as the CTA's view. -/
private theorem agentProgram_step_cut {args : LaunchArgs} {c : Cta} (hagent : args.agent = .cta c)
    {pc : Cursor} {σ σ' : DistState} {n : Next Cursor} (hret : pc.returned = none)
    (step : (agentProgram args).Step pc σ σ' n) :
    ∃ cut, pc.prepare args (σ.view args.agent) = some cut ∧
      σ'.view args.agent = cut.evaluated.state ∧
      n = match cut.next with
        | none => .finish
        | some (group, rest) => .emitGroup (group.head.emission args.agent)
            (group.tail.map (·.emission args.agent)) (rest.resume group) := by
  obtain ⟨hrun, hnext⟩ := step
  cases hp : prepareIn args pc σ with
  | none => simp [agentProgram, hp] at hrun
  | some cut =>
    have hprep : pc.prepare args (σ.view args.agent) = some cut := by
      unfold prepareIn at hp
      obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      exact hp
    have henter : pc.enter (σ.view args.agent) = some (σ.view args.agent) := by
      cases hi : pc.invalid
      · simp [Cursor.enter, hret, hi]
      · simp [Cursor.prepare, Cursor.enter, hi] at hprep
    have hcode := Cursor.prepare_code_runs hprep henter
    have hdist : enterDist args pc σ = some σ := by simp [enterDist, hret]
    simp only [agentProgram, hp, hdist, Option.bind_eq_bind, Option.bind_some,
      Segment.ofStmts_run_view, hcode, Option.map_some, Option.some.injEq] at hrun
    subst hrun
    refine ⟨cut, hprep, DistState.view_setView_after_stepStmts (by rw [hagent]; rfl) σ _ hcode, ?_⟩
    rw [← hnext]
    simp only [agentProgram, hp, Option.bind_some]

private theorem seqRun_workRuns {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (agree : LaneAgreement args) {pc : Cursor} {s t : Machine}
    (run : SeqRun l args pc s t) : pc.returned = none → (∀ x ∈ pc.work, x.ReadsBack args.agent) →
    WorkRuns args.agent pc.work (s.mem.view args.agent) (t.mem.view args.agent) := by
  induction run with
  | @finish pc s σ' step =>
    intro hret hwork
    obtain ⟨cut, hprep, hview, hn⟩ := agentProgram_step_cut hagent hret step
    obtain ⟨hfin, -⟩ := Cursor.prepare_workRuns agree hret hwork hprep
    cases hnext : cut.next with
    | none =>
      change WorkRuns args.agent pc.work (s.mem.view args.agent) (σ'.view args.agent)
      rw [hview]
      exact hfin hnext
    | some pair =>
      obtain ⟨g, r⟩ := pair
      rw [hnext] at hn
      cases hn
  | @emit pc s t σ' mem e k pending v step fire rest ih =>
    intro hret hwork
    obtain ⟨cut, hprep, hview, hn⟩ := agentProgram_step_cut hagent hret step
    obtain ⟨-, hcut⟩ := Cursor.prepare_workRuns agree hret hwork hprep
    cases hnext : cut.next with
    | none =>
      rw [hnext] at hn
      cases hn
    | some pair =>
      obtain ⟨g, r⟩ := pair
      rw [hnext] at hn
      simp only [Next.emitGroup.injEq] at hn
      obtain ⟨rfl, -, rfl⟩ := hn
      obtain ⟨⟨-, hgr, n, i, mode, op, hhead⟩, hrw, hback⟩ := hcut g r hnext
      have hk : r.resume g [v] = r := Cursor.resume_flat hgr _
      have ih' := ih (by rw [hk]; exact Cursor.prepare_rest_returned_none hprep hnext)
        (by rw [hk]; exact hrw)
      rw [hk] at ih'
      refine hback _ _ ⟨n, i, mode, op, hhead, ?_⟩ ih'
      rw [hhead] at fire
      simp only [SiteEvent.emission, AtomicOp.toValue] at fire
      cases fire
      rw [← hview]
      revert hhead
      rw [hagent]
      intro _
      change (l.cells.put σ' _ _).block c.rank c.pid = _
      rw [block_put_address]
      rfl

/-- Cursor simulation (#46, F2). A sequential run of `agentProgram` from a
cursor with work `[.code nodes]` and no pending load result, as a CTA whose
launch order is the identity at every site (`horder` quantifies over all
sites, not only atomic ones), leaves the block state of
the CTA that upstream `stepStmts` of the nodes' read-back computes: an atomic
node as `atomicAdd` on its registers, a lifted loop as `forRangeDyn` or
`forRangeInt` on its bound registers, a lifted branch as `ifThenElse`. This is
the soundness direction: the run is given. -/
theorem seqRun_readBack {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (horder : ∀ site n, args.order site n = 1)
    {nodes : List Node} {body : List Stmt} (hread : Nodes.readBack nodes = some body)
    {pc : Cursor} (hwork : pc.work = [.code nodes]) (hret : pc.returned = none)
    {s t : Machine} (run : SeqRun l args pc s t) :
    stepStmts body (s.mem.block c.rank c.pid) = some (t.mem.block c.rank c.pid) := by
  have h := seqRun_workRuns hagent (laneAgreement_of_identity horder) run hret
    (by rw [hwork]; simp [Work.ReadsBack, hread])
  rw [hwork, hagent] at h
  cases h with
  | code read run rest =>
    rw [hread] at read
    cases read
    cases rest
    exact run

/-- Q3 (a) condition 1 of #696 with base atomics (#46, F4). For an upstream
kernel `k`, which by its type has no distributed call and so no
synchronization point, every sequential run of `agentProgram` from the start
of its cut body, as a CTA whose launch order is the identity at every site,
firing each update by `Fire`, is matched by upstream `exec k` on the block
state of the CTA: `exec k` succeeds, and its result agrees with the block
state after the run except on the lifted registers, which are fresh for `k`
(`liftPrefix`). F2's `seqRun_readBack` composed with F3's `exec_of_readBack`.
This is the soundness direction: the run is given. -/
theorem seqRun_ofKernel_exec {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) (horder : ∀ site n, args.order site n = 1) (k : Kernel)
    {s t : Machine} (run : SeqRun l args (Body.ofKernel k).start s t) :
    ∃ e, exec k (s.mem.block c.rank c.pid) = some e ∧
      AgreeOff (liftPrefix k) e (t.mem.block c.rank c.pid) := by
  obtain ⟨stmts, hread, -⟩ := Body.ofKernel_readBack_frame k
  exact exec_of_readBack hread (seqRun_readBack hagent horder hread rfl rfl run)

/-- A CTA's cursor with no pending load result takes a step whenever its cut
prepares on the CTA's view: it writes the cut state back as the view, then
finishes or issues the cut's group (#46, F4, for building runs). -/
theorem agentProgram_step_of_prepare {args : LaunchArgs} {c : Cta} (hagent : args.agent = .cta c)
    {pc : Cursor} (hret : pc.returned = none) {σ : DistState} (hranks : σ.numRanks = args.numRanks)
    {cut : CutResult} (hprep : pc.prepare args (σ.view args.agent) = some cut) :
    (agentProgram args).Step pc σ (σ.setView args.agent cut.evaluated.state)
      (match cut.next with
        | none => .finish
        | some (group, rest) => .emitGroup (group.head.emission args.agent)
            (group.tail.map (·.emission args.agent)) (rest.resume group)) := by
  have hp : prepareIn args pc σ = some cut := by
    have hcta : args.agent.cta?.isSome = Bool.true := by rw [hagent]; rfl
    simp [prepareIn, hcta, hranks, hprep]
  have henter : pc.enter (σ.view args.agent) = some (σ.view args.agent) := by
    cases hi : pc.invalid
    · simp [Cursor.enter, hret, hi]
    · simp [Cursor.prepare, Cursor.enter, hi] at hprep
  have hdist : enterDist args pc σ = some σ := by simp [enterDist, hret]
  refine ⟨?_, ?_⟩
  · simp only [agentProgram, hp, hdist, Option.bind_eq_bind, Option.bind_some,
      Segment.ofStmts_run_view, Cursor.prepare_code_runs hprep henter, Option.map_some]
  · simp only [agentProgram, hp, Option.bind_some]

/-- The last step of a sequential run: the cut prepares and has no next group. -/
theorem SeqRun.finish_of_prepare {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) {pc : Cursor} (hret : pc.returned = none) {s : Machine}
    (hranks : s.mem.numRanks = args.numRanks) {cut : CutResult}
    (hprep : pc.prepare args (s.mem.view args.agent) = some cut) (hnext : cut.next = none) :
    SeqRun l args pc s { s with mem := s.mem.setView args.agent cut.evaluated.state } := by
  have step := agentProgram_step_of_prepare hagent hret hranks hprep
  rw [hnext] at step
  exact .finish step

/-- An emit step of a sequential run: the cut prepares, its group is one atomic
update that returns no lane to the continuation, and `Fire.update` fires it. -/
theorem SeqRun.atomic_of_prepare {P : Type} {l : Launch P} {args : LaunchArgs} {c : Cta}
    (hagent : args.agent = .cta c) {pc : Cursor} (hret : pc.returned = none) {s t : Machine}
    (hranks : s.mem.numRanks = args.numRanks) {cut : CutResult}
    (hprep : pc.prepare args (s.mem.view args.agent) = some cut)
    {g : SiteGroup} {rest : Cursor} (hnext : cut.next = some (g, rest))
    {addr : Addr} {mode : Mode} {op : AtomicOp} (hhead : g.head = .atomic addr mode op)
    (htail : g.tail = []) (hread : g.readLane = none)
    (run : SeqRun l args rest
      ⟨l.cells.put (s.mem.setView args.agent cut.evaluated.state) addr
          (op.apply ((s.mem.setView args.agent cut.evaluated.state).cell addr)),
        s.history ++ [.issued args.agent (g.head.emission args.agent)], s.pending⟩ t) :
    SeqRun l args pc s t := by
  have step := agentProgram_step_of_prepare hagent hret hranks hprep
  rw [hnext] at step
  simp only [htail, List.map_nil] at step
  have fire : Fire l { s with mem := s.mem.setView args.agent cut.evaluated.state }
      (g.head.emission args.agent)
      (l.cells.put (s.mem.setView args.agent cut.evaluated.state) addr
        (op.apply ((s.mem.setView args.agent cut.evaluated.state).cell addr)))
      s.pending (some ((s.mem.setView args.agent cut.evaluated.state).cell addr)) := by
    rw [hhead]
    exact .update _ _ _ _
  exact .emit step fire (by rw [Cursor.resume_flat hread]; exact run)

#print axioms laneAgreement_of_identity
#print axioms seqRun_readBack
#print axioms seqRun_ofKernel_exec
#print axioms agentProgram_step_of_prepare
#print axioms SeqRun.finish_of_prepare
#print axioms SeqRun.atomic_of_prepare

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a with
  | rank r => rfl
  | cta c => rfl
  | group c g => exact ⟨rfl, rfl⟩
  | thread c g t => rfl

/-- Any `SiteEvent` satisfying `withinAgent a` emits an actor within `a`. -/
theorem SiteEvent.emission_actor_within {a : Agent} {e : SiteEvent}
    (h : e.withinAgent a) : (e.emission a).actor.within a := by
  cases e with
  | mk _ _ | ldAcquire _ | atomic _ _ _ => exact agent_within_self a
  | threadZero _ _ => exact h

/-- Every `SiteGroup` emitted by `agentProgram args` from a cursor with
well-formed work is a `CASGroup` whose members stay within `args.agent`, and
every continuation preserves `Cursor.ValidWork` (#828). -/
theorem agentProgram_next_validGroup {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hvalid : pc.ValidWork args.agent)
    (hnext : (agentProgram args).next pc σ = .emitGroup h t k) :
    CASGroup h t ∧ (∀ x ∈ h :: t, x.actor.within args.agent) ∧
      ∀ vs, (k vs).ValidWork args.agent := by
  unfold agentProgram at hnext
  dsimp only at hnext
  cases hprep : prepareIn args pc σ with
  | none => simp [hprep] at hnext
  | some ready =>
    cases hn : ready.next with
    | none => simp [hprep, hn] at hnext
    | some pair =>
      obtain ⟨group, rest⟩ := pair
      simp only [hprep, hn, Option.bind_some, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      unfold prepareIn at hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨⟨hcas, hhd, htl⟩, hrest⟩ := Cursor.prepare_validWork hvalid hprep hn
      refine ⟨?_, ?_, ?_⟩
      · rcases hcas with hnil | ⟨p, expected, next, scope, rOrd, wOrd, hhead, htail, hr, hw⟩
        · exact .inl (by simp [hnil])
        · exact .inr ⟨args.agent, p, expected, next, scope, rOrd, wOrd,
            by simp [hhead, SiteEvent.emission],
            by simp [htail, SiteEvent.emission], hr, hw⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact SiteEvent.emission_actor_within hhd
        · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
          exact SiteEvent.emission_actor_within (htl e he)
      · intro vs
        exact (Cursor.resume_validWork args.agent rest group vs).mpr hrest

#print axioms SiteEvent.emission_actor_within
#print axioms agentProgram_next_validGroup

/-! ### Local-state-only cursor preparation and `SoundLaunch` lemmas (#1047)

`prepareIn` guards `σ.numRanks = args.numRanks`, which depends on `σ.numRanks`
outside `DistState.SameLocal args.agent σ τ` (so raw `agentProgram` fails
`AgentProgram.NextLocal` across states differing only in `numRanks`).
`prepareLocal` / `agentProgramLocal` drop that guard while retaining the exact
same cursor lowering whenever `σ.numRanks = args.numRanks`. For `Cursor.ReadFree`
cursors and static byte-range resolvers (`args.ByteRangeRespects ∅`), every
prepared cut reads no memory cells, giving both `NextLocal` and `FootprintSound`
for every CTA, group, and thread agent (`a.cta? = some c`). -/

private noncomputable def prepareLocal (args : LaunchArgs) (pc : Cursor) (σ : DistState) :
    Option CutResult := do
  guard args.agent.cta?.isSome
  pc.prepare args (σ.view args.agent)

/-- Local-state cursor program identical to `agentProgram` except that
preparation does not guard `σ.numRanks = args.numRanks` (#1047). -/
noncomputable def agentProgramLocal (args : LaunchArgs) : AgentProgram Cursor where
  segment pc := {
    agent := args.agent
    run := fun σ => do
      let cut ← prepareLocal args pc σ
      let start ← enterDist args pc σ
      (Segment.ofStmts args.agent cut.evaluated.code).run start
    reads := fun σ => match prepareLocal args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).reads start
      | _, _ => ∅
    writes := fun σ => match prepareLocal args pc σ, enterDist args pc σ with
      | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).writes start
      | _, _ => ∅ }
  next pc σ := match (prepareLocal args pc σ).bind (·.next) with
    | none => .finish
    | some (group, rest) =>
      .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
        (rest.resume group)

/-- When `σ.numRanks = args.numRanks`, `prepareLocal` agrees with `prepareIn`. -/
theorem prepareLocal_eq_prepareIn {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    (h : σ.numRanks = args.numRanks) :
    prepareLocal args pc σ = prepareIn args pc σ := by
  simp [prepareLocal, prepareIn, h]

/-- When `σ.numRanks = args.numRanks`, `agentProgramLocal` has the same `next`
transition as `agentProgram`. -/
theorem agentProgramLocal_next_eq_agentProgram {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    (h : σ.numRanks = args.numRanks) :
    (agentProgramLocal args).next pc σ = (agentProgram args).next pc σ := by
  simp [agentProgramLocal, agentProgram, prepareLocal_eq_prepareIn h]

/-- An empty/failing segment (used for unlaunched agents or inactive lanes)
trivially satisfies `Segment.FootprintSound` (#1047). -/
theorem emptySegment_footprintSound (a : Agent) :
    ({ agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound where
  frame _ _ h := nomatch h
  confined _ _ h := nomatch h
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ h => nomatch h⟩

/-- Group validity and `Cursor.ValidWork` preservation for `agentProgramLocal` (#1047). -/
theorem agentProgramLocal_next_validGroup {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hvalid : pc.ValidWork args.agent)
    (hnext : (agentProgramLocal args).next pc σ = .emitGroup h t k) :
    CASGroup h t ∧ (∀ x ∈ h :: t, x.actor.within args.agent) ∧
      ∀ vs, (k vs).ValidWork args.agent := by
  unfold agentProgramLocal at hnext
  dsimp only at hnext
  cases hprep : prepareLocal args pc σ with
  | none => simp [hprep] at hnext
  | some ready =>
    cases hn : ready.next with
    | none => simp [hprep, hn] at hnext
    | some pair =>
      obtain ⟨group, rest⟩ := pair
      simp only [hprep, hn, Option.bind_some, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      unfold prepareLocal at hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨⟨hcas, hhd, htl⟩, hrest⟩ := Cursor.prepare_validWork hvalid hprep hn
      refine ⟨?_, ?_, ?_⟩
      · rcases hcas with hnil | ⟨p, expected, next, scope, rOrd, wOrd, hhead, htail, hr, hw⟩
        · exact .inl (by simp [hnil])
        · exact .inr ⟨args.agent, p, expected, next, scope, rOrd, wOrd,
            by simp [hhead, SiteEvent.emission],
            by simp [htail, SiteEvent.emission], hr, hw⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact SiteEvent.emission_actor_within hhd
        · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
          exact SiteEvent.emission_actor_within (htl e he)
      · intro vs
        exact (Cursor.resume_validWork args.agent rest group vs).mpr hrest

/-- Every continuation of `agentProgramLocal` from a `Cursor.ReadFree` cursor
preserves `Cursor.ReadFree` (#1047). -/
theorem agentProgramLocal_next_readFree {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hrf : pc.ReadFree)
    (hnext : (agentProgramLocal args).next pc σ = .emitGroup h t k) :
    ∀ vs, (k vs).ReadFree := by
  unfold agentProgramLocal at hnext
  dsimp only at hnext
  cases hprep : prepareLocal args pc σ with
  | none => simp [hprep] at hnext
  | some ready =>
    cases hn : ready.next with
    | none => simp [hprep, hn] at hnext
    | some pair =>
      obtain ⟨group, rest⟩ := pair
      simp only [hprep, hn, Option.bind_some, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      unfold prepareLocal at hprep
      obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
      obtain ⟨_, hrest⟩ := Cursor.prepare_readFree hrf hprep
      obtain ⟨hrl, hrestRF⟩ := hrest group rest hn
      intro vs
      exact (Cursor.resume_readFree hrl vs).mpr hrestRF

private theorem blockAgree_empty_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : BlockAgree ∅ (σ₁.view a) (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := congrArg BlockState.regs hl'
  have hp := congrArg BlockState.pids hl'
  have hu := congrArg BlockState.undef hl'
  have hn := congrArg BlockState.numPids hl'
  exact ⟨fun _ _ h => False.elim h, hr, hp, hu, hn⟩

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := (congrArg BlockState.regs hl').symm
  have hp := (congrArg BlockState.pids hl').symm
  have hu := (congrArg BlockState.undef hl').symm
  have hn := (congrArg BlockState.numPids hl').symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn
  rfl

private theorem prepareLocal_congr_of_readFree {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState} {cut₁ : CutResult}
    (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂)
    (h1 : prepareLocal args pc σ₁ = some cut₁) :
    ∃ cut₂, prepareLocal args pc σ₂ = some cut₂ ∧
      cut₂.next = cut₁.next ∧ cut₂.evaluated.code = cut₁.evaluated.code := by
  unfold prepareLocal at h1 ⊢
  obtain ⟨_, hcta, hp1⟩ := Option.bind_eq_some_iff.mp h1
  have hent : pc.enter (σ₁.view args.agent) = some (σ₁.view args.agent) := by
    unfold Cursor.prepare at hp1
    obtain ⟨_, _, hp1'⟩ := Option.bind_eq_some_iff.mp hp1
    obtain ⟨e, he, _⟩ := Option.bind_eq_some_iff.mp hp1'
    unfold Cursor.enter at he ⊢
    by_cases hinv : pc.invalid = Bool.true
    · simp [hinv] at he
    · simp [hinv, hrf.1] at he ⊢
  have hcov : (stmtsFoot cut₁.evaluated.code (σ₁.view args.agent)).1 ⊆ ∅ := by
    rw [(Cursor.prepare_readFree hrf hp1).1]
  obtain ⟨cut₂, hp2, hnext, hcode, _⟩ :=
    Cursor.prepare_frame hbr hp1 hent (blockAgree_empty_of_sameLocal hlocal) hcov
  refine ⟨cut₂, ?_, hnext, hcode⟩
  rw [hcta]; exact hp2

/-- `NextLocal` congruence for `agentProgramLocal` on any `Cursor.ReadFree`
cursor with a memory-independent byte-range resolver (`args.ByteRangeRespects ∅`),
including across states with different `numRanks` (#1047). -/
theorem agentProgramLocal_next_congr_of_readFree {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState}
    (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂) :
    (agentProgramLocal args).next pc σ₁ = (agentProgramLocal args).next pc σ₂ := by
  unfold agentProgramLocal
  dsimp only
  cases h1 : prepareLocal args pc σ₁ with
  | some cut₁ =>
    obtain ⟨cut₂, h2, hnext, _⟩ := prepareLocal_congr_of_readFree hbr hrf hlocal h1
    rw [h2, Option.bind_some, Option.bind_some, hnext]
  | none =>
    cases h2 : prepareLocal args pc σ₂ with
    | none => rfl
    | some cut₂ =>
      obtain ⟨cut₁, h1', _, _⟩ := prepareLocal_congr_of_readFree hbr hrf (sameLocal_symm hlocal) h2
      rw [h1] at h1'
      cases h1'

/-- `FootprintSound` for every CTA, group, and thread agent (`args.agent.cta? = some c`)
on any `Cursor.ReadFree` cursor of `agentProgramLocal` with `args.ByteRangeRespects ∅` (#1047). -/
theorem agentProgramLocal_segment_footprintSound_of_readFree {args : LaunchArgs} {c : Cta}
    {pc : Cursor} (ha : args.agent.cta? = some c)
    (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree) :
    ((agentProgramLocal args).segment pc).FootprintSound := by
  have henter : ∀ σ : DistState, enterDist args pc σ = some σ := fun σ => by
    simp [enterDist, hrf.1]
  have hrunEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).run σ =
        (prepareLocal args pc σ).bind fun cut => (Segment.ofStmts args.agent cut.evaluated.code).run σ := fun σ => by
    simp [agentProgramLocal, henter]
  have hreadsEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).reads σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).reads σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]
    cases prepareLocal args pc σ <;> rfl
  have hwritesEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).writes σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).writes σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]
    cases prepareLocal args pc σ <;> rfl
  constructor
  · intro σ σ' hrun p hp
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    rw [hwritesEq, hprep] at hp
    exact (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).frame σ σ' hsegRun p hp
  · intro σ σ' hrun
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    exact (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).confined σ σ' hsegRun
  · intro σ₁ σ₂ hagree hlocal
    change DistState.SameLocal args.agent σ₁ σ₂ at hlocal
    cases h1 : prepareLocal args pc σ₁ with
    | some cut₁ =>
      obtain ⟨cut₂, h2, _, hcode⟩ := prepareLocal_congr_of_readFree hbr hrf hlocal h1
      have hseg := Segment.ofStmts_footprintSound_of_cta ha cut₁.evaluated.code
      simp only [hreadsEq, h1] at hagree
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hagree hlocal
      refine ⟨?_, ?_, ?_⟩
      · simp only [hreadsEq, h1, h2, hcode]; exact hr
      · simp only [hwritesEq, h1, h2, hcode]; exact hw
      · intro σ₁' hrun₁
        rw [hrunEq, h1, Option.bind_some] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        refine ⟨σ₂', ?_, ?_, hlocW⟩
        · rw [hrunEq, h2, Option.bind_some, hcode]; exact hrun₂
        · simp only [hwritesEq, h1]; exact hagW
    | none =>
      have h2 : prepareLocal args pc σ₂ = none := by
        cases h2' : prepareLocal args pc σ₂ with
        | none => rfl
        | some cut₂ =>
          obtain ⟨cut₁, h1', _, _⟩ := prepareLocal_congr_of_readFree hbr hrf (sameLocal_symm hlocal) h2'
          rw [h1] at h1'; cases h1'
      refine ⟨?_, ?_, ?_⟩
      · rw [hreadsEq, hreadsEq, h1, h2]
      · rw [hwritesEq, hwritesEq, h1, h2]
      · intro σ₁' hrun₁
        rw [hrunEq, h1] at hrun₁
        cases hrun₁

#print axioms prepareLocal_eq_prepareIn
#print axioms agentProgramLocal_next_eq_agentProgram
#print axioms emptySegment_footprintSound
#print axioms agentProgramLocal_next_validGroup
#print axioms agentProgramLocal_next_readFree
#print axioms agentProgramLocal_next_congr_of_readFree
#print axioms agentProgramLocal_segment_footprintSound_of_readFree

end VeriTile.Dist.Frontend.TritonDist
