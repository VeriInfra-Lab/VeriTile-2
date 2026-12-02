import VeriTile.Triton.Semantics.Step
import VeriTile.Dist.State
import VeriTile.Dist.Segment
import VeriTile.Dist.Footprint.Stmt
import VeriTile.Dist.Exec
import VeriTile.Dist.Slice
import VeriTile.Dist.Event.Transfer

/-! Upstream statement segments, flat-body slicing, and the signed execution bridge. -/

namespace VeriTile.Dist

open VeriTile.Triton (BlockState MemCell Stmt Kernel stepStmts exec)

/-! # Part 1: segments, footprint soundness, the bridge for one segment -/

/-! ## Segments of upstream statements (S3.3) -/

/-- Under signed statements (S3.3). Part 1. The segment that runs the upstream
statements `code` as agent `a`: upstream `stepStmts` on the view of `a`,
written back. The footprints are the cells the run accesses from the state it
starts in (`stmtsFoot`, `VeriTile/Dist/Footprint/Stmt.lean`): the active lanes
of its loads and atomics are read, the active lanes of its stores and atomics
are written, along the branches and loop iterations the run takes. Each cell
of the view of `a` is named by `ViewName.address`. Empty code has empty
footprints. -/
noncomputable def Segment.ofStmts (a : Agent) (code : List Stmt) : Segment where
  agent := a
  run σ := (stepStmts code (σ.view a)).map (σ.setView a)
  reads σ := {p | ∃ q ∈ (stmtsFoot code (σ.view a)).1, ViewName.address a q.1 q.2 = p}
  writes σ := {p | ∃ q ∈ (stmtsFoot code (σ.view a)).2, ViewName.address a q.1 q.2 = p}

/-- Signed. Part 1. Proved by S3.3. A segment made from statements is run by
the agent it was made for. -/
theorem Segment.ofStmts_agent (a : Agent) (code : List Stmt) :
    (Segment.ofStmts a code).agent = a := rfl

/-- Signed. Part 1. Proved by S3.3. The bridge for one segment of a CTA:
running it on the distributed state is running the upstream `stepStmts` of its
statements on the block state of the CTA and writing the result back. It fails
exactly when the upstream execution fails. -/
theorem Segment.ofStmts_run (c : Cta) (code : List Stmt) (σ : DistState) :
    (Segment.ofStmts (.cta c) code).run σ =
      (stepStmts code (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) := rfl

/-- Signed. Part 1. Proved by S3.3. The same equation for every agent, on
the projection of the agent. For a group or a thread it is what running
upstream statements as that agent means, and it says nothing before S1.6
defines the projection. Not claimed: that the runs of the threads of a CTA
compose to the upstream execution on the block state of the CTA. -/
theorem Segment.ofStmts_run_view (a : Agent) (code : List Stmt) (σ : DistState) :
    (Segment.ofStmts a code).run σ = (stepStmts code (σ.view a)).map (σ.setView a) := rfl

/-- A block state with its memory replaced by that of another one is the other
one when the rest agrees. -/
private theorem withMem_eq {x y : BlockState} (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : { x with mem := y.mem } = y := by
  cases x; cases y; cases hr; cases hp; cases hu; cases hn; rfl

/-- The upstream projection and readback laws give the computed footprint for
every CTA, group and thread with an enclosing CTA. -/
theorem Segment.ofStmts_footprintSound_of_cta {a : Agent} {c : Cta}
    (ha : a.cta? = some c) (code : List Stmt) : (Segment.ofStmts a code).FootprintSound := by
  have hcell : ∀ (σ : DistState) (q : BlockCell),
      (σ.view a).mem q.1 q.2 = σ.cell (ViewName.address a q.1 q.2) :=
    by
    intro σ q
    have h := DistState.subView_mem_visible σ ha (ViewName.address a q.1 q.2)
      (ViewName.visible_address a q.1 q.2)
    simpa only [DistState.view_eq_subView, ViewName.name_address] using h
  have hset : ∀ (σ : DistState) (b : BlockState) (q : BlockCell),
      (σ.setView a b).cell (ViewName.address a q.1 q.2) = b.mem q.1 q.2 := by
    intro σ b q
    rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_visible _ ha _ _ (ViewName.visible_address _ _ _),
      ViewName.name_address]
    rfl
  constructor
  · intro σ σ' hrun p hp
    rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at hrun
    obtain ⟨b, hb, rfl⟩ := hrun
    by_cases hv : ViewName.Visible a p
    · have hsim := (stmtsFoot_congr code _ (σ.view a) (σ.view a)
        (BlockState.AgreeOn.refl _ _) le_rfl).2
      rw [hb] at hsim
      cases hsim with
      | some hrel =>
          have hq : (ViewName.name a p hv, p.offset) ∉
              (stmtsFoot code (σ.view a)).2 :=
            fun hq => hp ⟨_, hq, ViewName.address_name _ _ hv⟩
          rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_visible _ ha _ _ hv, hrel.2.1 _ hq, hcell,
            ViewName.address_name]
    · rw [DistState.setView_eq_setSubView]
      exact DistState.cell_setSubView_of_not_visible _ _ _ _ hv
  · intro σ σ' hrun
    rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at hrun
    obtain ⟨b, -, rfl⟩ := hrun
    refine ⟨⟨b, rfl⟩, fun t ht _ => DistState.sameLocal_setView_ne σ ?_ b⟩
    rintro rfl
    exact ht (by cases t <;> simp [Segment.ofStmts_agent, Agent.within, Agent.cta?, Agent.rankOf])
  · intro σ₁ σ₂ hagree hlocal
    -- The two block states agree on the read set and on everything that is not memory.
    have hl : { σ₁.view a with mem := (σ₂.view a).mem } =
        σ₂.view a := hlocal
    have hag : BlockAgree (stmtsFoot code (σ₁.view a)).1
        (σ₁.view a) (σ₂.view a) := by
      refine ⟨fun n i hq => ?_, ?_, ?_, ?_, ?_⟩
      · rw [hcell σ₁ (n,i), hcell σ₂ (n,i)]
        exact hagree _ ⟨(n, i), hq, rfl⟩
      · have h := congrArg BlockState.regs hl
        exact h
      · have h := congrArg BlockState.pids hl
        exact h
      · have h := congrArg BlockState.undef hl
        exact h
      · have h := congrArg BlockState.numPids hl
        exact h
    obtain ⟨hfoot, hsim⟩ := stmtsFoot_congr code _ _ _ hag le_rfl
    change stmtsFoot code (σ₂.view a) = stmtsFoot code (σ₁.view a)
      at hfoot
    refine ⟨?_, ?_, fun σ₁' hrun => ?_⟩
    · show {p | ∃ q ∈ (stmtsFoot code (σ₂.view a)).1, _} = _
      rw [hfoot]; rfl
    · show {p | ∃ q ∈ (stmtsFoot code (σ₂.view a)).2, _} = _
      rw [hfoot]; rfl
    rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at hrun
    obtain ⟨b₁, hb₁, rfl⟩ := hrun
    rw [hb₁] at hsim
    cases h₂ : stepStmts code (σ₂.view a) with
    | none => rw [h₂] at hsim; cases hsim
    | some b₂ =>
        rw [h₂] at hsim
        cases hsim with
        | some hrel =>
            refine ⟨σ₂.setView a b₂, ?_, ?_, ?_⟩
            · rw [Segment.ofStmts_run_view, h₂, Option.map_some]
            · rintro p ⟨q, hq, rfl⟩
              rw [hset, hset]
              exact hrel.1.mem (Or.inr hq)
            · change { (σ₁.setView a b₁).view a with mem := ((σ₂.setView a b₂).view a).mem } =
                  (σ₂.setView a b₂).view a
              rw [DistState.view_setView_after_stepStmts ha _ _ hb₁,
                DistState.view_setView_after_stepStmts ha _ _ h₂]
              exact withMem_eq hrel.1.regs hrel.1.pids hrel.1.undef hrel.1.numPids

/-- Signed. Part 1. The computed footprints of a CTA are sound. -/
theorem Segment.ofStmts_footprintSound (c : Cta) (code : List Stmt) :
    (Segment.ofStmts (.cta c) code).FootprintSound :=
  Segment.ofStmts_footprintSound_of_cta rfl code

/-! # Part 2: the continuation of an agent -/

/-! ## Programs and steps (S3.3) -/

/-! The 2026-11-24 choices on #47 supersede the historical N8 and singleton
notes in the header. Every issue names its actor; the scheduling unit is one
nonempty group. SoundLaunch restricts multi-event groups to a CAS pair.
The declarations marked "Signed (#47, via step_comm)" are frozen under
`step_comm`; those marked "Signed (#43, part 2)" are signed with #43 part 2.
`EventCut` and `AgentProgram.ofCuts` are decided (N7) but not frozen. -/

/-- Signed (#43, part 2). Owner: S3.3. One step of an agent: from program state
`p` and state `σ` it runs the segment up to its next event, reaches `σ'`, and
then finishes or emits that event and continues, as `n` says. The effect of
the event and the interleaving with other agents belong to S4. -/
def AgentProgram.Step {P : Type} (prog : AgentProgram P) (p : P) (σ σ' : DistState)
    (n : Next P) : Prop :=
  (prog.segment p).run σ = some σ' ∧ prog.next p σ = n

/-- Signed (#43, part 2). Owner: S3.3. `prog.Steps p l`: started in program state
`p`, the agent can take the steps `l` for some states and some values read at
its events: the segments it runs and the events it emits, in order, down to
the end of the program. The runs are not required to succeed. -/
inductive AgentProgram.Steps {P : Type} (prog : AgentProgram P) :
    P → List (Segment ⊕ Event) → Prop where
  | finish {p : P} {σ : DistState} (h : prog.next p σ = .finish) :
      prog.Steps p [Sum.inl (prog.segment p)]
  | emitGroup {p : P} {σ : DistState} {e : Emission} {es : List Emission}
      {k : List (Option MemCell) → P} {vs : List (Option MemCell)} {l : List (Segment ⊕ Event)}
      (h : prog.next p σ = .emitGroup e es k) (arity : vs.length = es.length + 1)
      (rest : prog.Steps (k vs) l) :
      prog.Steps p (.inl (prog.segment p) :: ((e :: es).map (fun x => .inr x.event) ++ l))

/-- UNSIGNED. Part 2. N7, decided as written (2026-11-25); not frozen. A cut
can compute its events from the state in which the preceding
segment starts. This includes K6's loaded lengths; ofBody retains fixed events. -/
structure EventCut where
  code : Segment
  issue : DistState → Emission × List Emission

/-- UNSIGNED. Part 2. N7, decided as written (2026-11-25); not frozen. Run
the segments and issue their event groups in list order. -/
noncomputable def AgentProgram.ofCuts (owner : Agent) : AgentProgram (List EventCut) where
  segment cuts := cuts.head?.map EventCut.code |>.getD (Segment.ofStmts owner [])
  next cuts σ := match cuts with
    | [] => .finish
    | c :: rest => let (e, es) := c.issue σ; .emitGroup e es fun _ => rest

/-- Signed (#43, part 2). Proved by S3.3. The segment part of a step is
deterministic: a program state and a state fix the state reached, the event
and the continuation. -/
theorem AgentProgram.Step.deterministic {P : Type} {prog : AgentProgram P} {p : P}
    {σ σ₁ σ₂ : DistState} {n₁ n₂ : Next P} (h₁ : prog.Step p σ σ₁ n₁)
    (h₂ : prog.Step p σ σ₂ n₂) : σ₁ = σ₂ ∧ n₁ = n₂ :=
  ⟨Option.some.inj (h₁.1.symm.trans h₂.1), h₁.2.symm.trans h₂.2⟩

/-- A singleton event can branch on its result just like a member of a CAS group. -/
example (seg : Segment) (e : Emission) (σ : DistState) (v : MemCell) :
    let prog : AgentProgram Bool :=
      ⟨fun _ => seg, fun p _ => if p then .emitGroup e [] (fun vs => vs.head?.join.isSome)
                                else .finish⟩
    prog.Steps true [.inl seg, .inr e.event, .inl seg] ∧
      prog.Steps true [.inl seg, .inr e.event, .inl seg, .inr e.event, .inl seg] :=
by
  let prog : AgentProgram Bool :=
    ⟨fun _ => seg, fun p _ => if p then .emitGroup e [] (fun vs => vs.head?.join.isSome) else .finish⟩
  change prog.Steps true _ ∧ prog.Steps true _
  have done_ : prog.Steps false [.inl seg] := .finish (σ := σ) rfl
  have once : prog.Steps true [.inl seg, .inr e.event, .inl seg] :=
    .emitGroup (p := true) (σ := σ) (e := e) (es := []) (vs := [none])
      (k := fun vs => vs.head?.join.isSome) rfl rfl done_
  exact ⟨once, .emitGroup (p := true) (σ := σ) (e := e) (es := []) (vs := [some v])
    (k := fun vs => vs.head?.join.isSome) rfl rfl once⟩

/-! ## The flat body as a program (S3.3) -/

/-- Signed (#43, part 2). Owner: S3.3. The program of agent `a` whose program
state is what is left of a flat body: upstream statements and, at each
synchronization or communication point, the event performed there. A step
runs the statements before the first event, emits that event and continues
with the body after it, whatever the event read. CTA operands are respelled
for threads; an explicitly agent-encoded projection keeps its own spelling. -/
noncomputable def AgentProgram.ofBody (a : Agent) (spelling : BodySpelling := .enclosingCTA) :
    AgentProgram (List (Stmt ⊕ Emission)) where
  segment body :=
    Segment.ofStmts a (spelling.statements a ((body.takeWhile Sum.isLeft).filterMap Sum.getLeft?))
  next body _ :=
    match body.dropWhile Sum.isLeft with
    | Sum.inr e :: rest => .emitGroup e [] fun _ => rest
    | _ => .finish

/-- Every cut runs an upstream statement segment with sound physical
footprints, including a thread cut whose CTA operands have been translated. -/
theorem AgentProgram.ofBody_segment_footprintSound {a : Agent} {c : Cta}
    (ha : a.cta? = some c) (body : List (Stmt ⊕ Emission))
    (spelling : BodySpelling := .enclosingCTA) :
    ((AgentProgram.ofBody a spelling).segment body).FootprintSound :=
  Segment.ofStmts_footprintSound_of_cta ha _

private theorem body_prefix (code : List Stmt) (tail : List (Stmt ⊕ Emission)) :
    ((code.map Sum.inl ++ tail).takeWhile Sum.isLeft).filterMap Sum.getLeft? =
        code ++ (tail.takeWhile Sum.isLeft).filterMap Sum.getLeft? ∧
      (code.map Sum.inl ++ tail).dropWhile Sum.isLeft = tail.dropWhile Sum.isLeft := by
  induction code with
  | nil => simp
  | cons s code ih => simp [ih.2]

/-- Signed (#43, part 2). Proved by S3.3. A step with no event left is the
upstream execution of the rest on the projection of the agent, written back;
then the agent has finished. -/
theorem AgentProgram.ofBody_step_noSync (a : Agent) (code : List Stmt) (σ σ' : DistState)
    (n : Next (List (Stmt ⊕ Emission))) (spelling : BodySpelling := .enclosingCTA) :
    (AgentProgram.ofBody a spelling).Step (code.map Sum.inl) σ σ' n ↔
      (stepStmts (spelling.statements a code) (σ.view a)).map (σ.setView a) = some σ' ∧ n = .finish := by
  obtain ⟨head,tail⟩ := body_prefix code []
  simp at head tail
  simp [Step,ofBody,head,tail,Segment.ofStmts_run_view,eq_comm (a := n)]

/-- Signed (#43, part 2). Owner: S3.3. Slicing of a flat body of agent `a`. The
result lists, in program order, the segments between the events and the
events. It is fixed before execution. `go code` slices a body after the
statements `code`, which have not yet been closed into a segment. -/
noncomputable def slice (a : Agent) (body : List (Stmt ⊕ Emission))
    (spelling : BodySpelling := .enclosingCTA) : List (Segment ⊕ Event) :=
  go [] body
where
  go (code : List Stmt) : List (Stmt ⊕ Emission) → List (Segment ⊕ Event)
    | [] => [.inl (Segment.ofStmts a (spelling.statements a code))]
    | .inl stmt :: rest => go (code ++ [stmt]) rest
    | .inr e :: rest => .inl (Segment.ofStmts a (spelling.statements a code)) :: .inr e.event :: go [] rest

private theorem slice.go_stmts (a : Agent) (spelling : BodySpelling) (code more : List Stmt)
    (rest : List (Stmt ⊕ Emission)) :
    slice.go a spelling code (more.map Sum.inl ++ rest) = slice.go a spelling (code ++ more) rest := by
  induction more generalizing code with
  | nil => simp
  | cons stmt more ih => simp [slice.go, ih]

/-- Signed (#43, part 2). A body with no event is one segment. -/
theorem slice_noSync (a : Agent) (code : List Stmt) (spelling : BodySpelling := .enclosingCTA) :
    slice a (code.map Sum.inl) spelling = [Sum.inl (Segment.ofStmts a (spelling.statements a code))] := by
  simpa [slice.go] using slice.go_stmts a spelling [] code []

/-- Signed (#43, part 2). Slicing cuts at the first event: the
statements before it are one segment, and the rest of the body is sliced in
the same way. -/
theorem slice_sync (a : Agent) (code : List Stmt) (e : Emission) (rest : List (Stmt ⊕ Emission))
    (spelling : BodySpelling := .enclosingCTA) :
    slice a (code.map Sum.inl ++ Sum.inr e :: rest) spelling =
      Sum.inl (Segment.ofStmts a (spelling.statements a code)) :: Sum.inr e.event :: slice a rest spelling := by
  simpa [slice.go] using slice.go_stmts a spelling [] code (Sum.inr e :: rest)

private theorem first_event (body : List (Stmt ⊕ Emission)) :
    (∃ code : List Stmt, body = code.map Sum.inl) ∨
      ∃ (code : List Stmt) (e : Emission) (rest : List (Stmt ⊕ Emission)),
        body = code.map Sum.inl ++ .inr e :: rest := by
  induction body with
  | nil => exact .inl ⟨[],rfl⟩
  | cons head tail ih =>
    cases head with
    | inr e => exact .inr ⟨[],e,tail,rfl⟩
    | inl s =>
      obtain ⟨code,rfl⟩|⟨code,e,rest,rfl⟩ := ih
      · exact .inl ⟨s :: code,rfl⟩
      · exact .inr ⟨s :: code,e,rest,rfl⟩

/-- Signed (#43, part 2). Proved by S3.3. The derived lemma: for a flat body, a
program with no loop around an event, the steps the agent takes are exactly
the segments and events of the flat list, whatever the states are. The proof
needs one state to exist; `DistState` (S1.5) has one. -/
theorem AgentProgram.ofBody_steps (a : Agent) (body : List (Stmt ⊕ Emission))
    (l : List (Segment ⊕ Event)) (spelling : BodySpelling := .enclosingCTA) :
    (AgentProgram.ofBody a spelling).Steps body l ↔ l = slice a body spelling := by
  obtain ⟨code,rfl⟩|⟨code,e,rest,rfl⟩ := first_event body
  · obtain ⟨head,tail⟩ := body_prefix code []
    simp at head tail
    rw [slice_noSync a code spelling]
    constructor
    · intro steps
      cases steps with
      | finish => simp [ofBody,head]
      | emitGroup h _ _ => simp [ofBody,tail] at h
    · rintro rfl
      have done_ := Steps.finish (prog := ofBody a spelling) (p := code.map Sum.inl)
        (σ := DistState.single default) (by simp [ofBody,tail])
      simpa [ofBody,head] using done_
  · obtain ⟨head,tail⟩ := body_prefix code (.inr e :: rest)
    simp at head tail
    rw [slice_sync a code e rest spelling]
    constructor
    · intro steps
      cases steps with
      | finish h => simp [ofBody] at h
      | emitGroup h _ next =>
        simp [ofBody] at h
        obtain ⟨rfl,rfl,rfl⟩ := h
        simp [ofBody,(ofBody_steps a rest _ spelling).mp next]
    · rintro rfl
      have next := (ofBody_steps a rest _ spelling).mpr rfl
      have more := Steps.emitGroup (prog := ofBody a spelling) (p := code.map Sum.inl ++ .inr e :: rest)
        (σ := DistState.single default) (e := e) (es := []) (k := fun _ => rest) (vs := [none])
        (by simp [ofBody]) rfl next
      simpa [ofBody,head] using more
termination_by body.length
decreasing_by all_goals subst body; simp; omega

/-! ## Bridge to the upstream execution (S3.4) -/

/-- Signed (#43, part 2). Proved by S3.4. A kernel with no synchronization point
takes one step: it runs the upstream `exec` on the block state of the CTA,
writes the result back and finishes. `body` is the body of the instance that
CTA `c` runs; `hbody` says that its statements are those of the upstream
kernel `k`, and `hsync` that it holds no event. -/
theorem exec_noSync_eq_exec (c : Cta) (k : Kernel) (body : List (Stmt ⊕ Emission))
    (hbody : body.filterMap Sum.getLeft? = k.body) (hsync : ∀ e, Sum.inr e ∉ body)
    (σ σ' : DistState) (n : Next (List (Stmt ⊕ Emission))) :
    (AgentProgram.ofBody (.cta c)).Step body σ σ' n ↔
      (exec k (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish := by
  have flat : body = k.body.map Sum.inl := by
    rw [← hbody]
    clear hbody
    induction body with
    | nil => rfl
    | cons x xs ih =>
      cases x with
      | inl s => exact congrArg (Sum.inl s :: ·) (ih fun e h => hsync e (.tail _ h))
      | inr e => exact absurd (.head _) (hsync e)
  subst flat
  exact AgentProgram.ofBody_step_noSync (.cta c) k.body σ σ' n

end VeriTile.Dist
