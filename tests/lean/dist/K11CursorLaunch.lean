import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.TritonDistFrontend

/-! #828: `SoundLaunch` path and group conditions for the two-rank K11 cursor
launch built from `agentProgram` over `Body.threadArgs`.

Decision 1a wraps `Cursor` in `K11State` (reachable cursors of the four K11
threads across ranks 0 and 1), delegating `segment` and `next` to
`agentProgram args` so the literal `SoundLaunch.groups` statement holds.

Decision 2a delivers the four unconditional theorems (`pidLength`, `groups`,
`nestedPath`, `uniqueThreadPath`), plus the conditional `SoundLaunch` wrapper
`k11CursorLaunch_sound_of_local`. As tracked by #1047, `AgentProgram.NextLocal`
does not currently hold on raw `agentProgram` because `prepareIn` guards
`σ.numRanks = args.numRanks` while `DistState.SameLocal` compares only
`σ.view a`; `k11CursorLaunch_sound_of_local` must not be cited as K11 soundness
until #1047 closes `localNext` and thread-agent `footprints`. -/

namespace VeriTile.Tests.K11CursorLaunch

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.TritonDistFrontend
open private prepareIn from VeriTile.Staging.Dist.TritonDistProgram

/-- The two-thread `Body.threadArgs` roster for K11 on rank `rank : Fin 2`. -/
def k11Roster (rank : Fin 2) : Option (List LaunchArgs) :=
  (k11Body "flag" rank.val).threadArgs (launchArgs (.cta ⟨rank.val, [0]⟩)) 2

/-- Closed form of the `LaunchArgs` produced by `Body.threadArgs` for `(rank, lane)`. -/
def k11LaneArgs (rank lane : Fin 2) : LaunchArgs :=
  { launchArgs (.cta ⟨rank.val, [0]⟩) with
    agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    wholeCta := Bool.false
    threadCount := 2 }

theorem k11Roster_eq (rank : Fin 2) :
    k11Roster rank = some [k11LaneArgs rank 0, k11LaneArgs rank 1] := by
  fin_cases rank <;> rfl

/-- Look up an agent's `(LaunchArgs, Body)` in the union of both ranks'
`Body.threadArgs` rosters. -/
def k11ThreadSpec (a : Agent) : Option (LaunchArgs × Body) :=
  ([(0 : Fin 2), 1]).findSome? fun rank => do
    let roster ← k11Roster rank
    let args ← roster.find? (fun x => x.agent == a)
    pure (args, k11Body "flag" rank.val)

theorem k11ThreadSpec_lane (rank lane : Fin 2) :
    k11ThreadSpec (.thread ⟨rank.val, [0]⟩ 0 lane.val) =
      some (k11LaneArgs rank lane, k11Body "flag" rank.val) := by
  fin_cases rank <;> fin_cases lane <;>
    simp [k11ThreadSpec, k11Roster_eq, k11LaneArgs]

theorem k11ThreadSpec_cases {a : Agent} {args : LaunchArgs} {body : Body}
    (h : k11ThreadSpec a = some (args, body)) :
    ∃ rank lane : Fin 2,
      a = .thread ⟨rank.val, [0]⟩ 0 lane.val ∧
      args = k11LaneArgs rank lane ∧
      body = k11Body "flag" rank.val := by
  unfold k11ThreadSpec at h
  simp only [List.findSome?_cons, List.findSome?_nil, k11Roster_eq] at h
  dsimp only [List.find?, Bind.bind, Option.bind, Pure.pure, Option.pure_def] at h
  cases h00 : ((k11LaneArgs 0 0).agent == a)
  · simp only [h00] at h
    cases h01 : ((k11LaneArgs 0 1).agent == a)
    · simp only [h01] at h
      cases h10 : ((k11LaneArgs 1 0).agent == a)
      · simp only [h10] at h
        cases h11 : ((k11LaneArgs 1 1).agent == a)
        · simp [h11] at h
        · simp only [h11, Option.some.injEq, Prod.mk.injEq] at h
          exact ⟨1, 1, (beq_iff_eq.mp h11).symm, h.1.symm, h.2.symm⟩
      · simp only [h10, Option.some.injEq, Prod.mk.injEq] at h
        exact ⟨1, 0, (beq_iff_eq.mp h10).symm, h.1.symm, h.2.symm⟩
    · simp only [h01, Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨0, 1, (beq_iff_eq.mp h01).symm, h.1.symm, h.2.symm⟩
  · simp only [h00, Option.some.injEq, Prod.mk.injEq] at h
    exact ⟨0, 0, (beq_iff_eq.mp h00).symm, h.1.symm, h.2.symm⟩

theorem k11Body_atomicCasModes (rank : Fin 2) :
    Nodes.atomicCasModes (k11Body "flag" rank.val).nodes = Bool.true := by
  fin_cases rank <;> rfl

/-- Cursors reachable from `start` under `agentProgram args`. -/
inductive K11Reachable (args : LaunchArgs) (start : Cursor) : Cursor → Prop where
  | start : K11Reachable args start start
  | step {pc σ h t k vs} :
      K11Reachable args start pc →
      (agentProgram args).next pc σ = .emitGroup h t k →
      vs.length = t.length + 1 →
      K11Reachable args start (k vs)

theorem K11Reachable.validWork {rank lane : Fin 2} {pc : Cursor}
    (hreach : K11Reachable (k11LaneArgs rank lane) (k11Body "flag" rank.val).start pc) :
    pc.ValidWork (k11LaneArgs rank lane).agent := by
  induction hreach with
  | start => exact Body.start_validWork _ (k11Body_atomicCasModes rank)
  | step _ hnext _ ih => exact (agentProgram_next_validGroup ih hnext).2.2 _

/-- Reachable cursor wrapper for the K11 cursor launch (Decision 1a).
Pairs a `Cursor` with its owning thread and reachability proof from `body.start`. -/
structure K11State where
  owner : Agent
  cursor : Cursor
  spec : ∃ args body, k11ThreadSpec owner = some (args, body) ∧
    K11Reachable args body.start cursor

private noncomputable def k11CursorProgram (a : Agent) : AgentProgram K11State :=
  match hspec : k11ThreadSpec a with
  | none =>
    { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }
  | some (args, body) =>
    { segment := fun s => (agentProgram args).segment s.cursor
      next := fun s σ =>
        if ho : s.owner = a then
          match hn : (agentProgram args).next s.cursor σ with
          | .finish => .finish
          | .emitGroup h t k =>
            .emitGroup h t fun vs =>
              if hlen : vs.length = t.length + 1 then
                ⟨a, k vs, args, body, hspec, .step (by
                  obtain ⟨a', b', hs', hr⟩ := s.spec
                  rw [ho, hspec] at hs'
                  cases hs'
                  exact hr) hn hlen⟩
              else
                ⟨a, body.start, args, body, hspec, .start⟩
        else .finish }

/-- Two-rank K11 cursor launch built from `agentProgram` over `Body.threadArgs`.
Both rank 0 and rank 1 launch their two active CTA threads
(`.thread ⟨rank, [0]⟩ 0 0` and `.thread ⟨rank, [0]⟩ 0 1`), delegating segments
and valid-length continuations to `agentProgram`; a continuation called with a
value list of the wrong length restarts at `body.start` (which `FireGroup`
never triggers).

Limits (what this launch does not cover):
- one CTA per rank (`gridRank = 1`);
- two active threads per CTA (`threadCount := 2`; the pinned AOT launch has
  4 warps / 128 threads, and the 126 inactive lanes are not in this launch);
- `local_rank = rank` on one node;
- `groups` is proved over the `K11State` reachable-cursor wrapper (decision 1a),
  not over the raw `Cursor` program. -/
noncomputable def k11CursorLaunch (w : CellWrites) : Launch K11State where
  program := k11CursorProgram
  start a := match h : k11ThreadSpec a with
    | some (args, body) => some ⟨a, body.start, args, body, h, .start⟩
    | none => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨0, [0]⟩ 0 => (k11Programs 0).map (List.map Prod.fst)
    | .phase ⟨1, [0]⟩ 0 => (k11Programs 1).map (List.map Prod.fst)
    | _ => none
  cells := w

/-- Both ranks' CTA barrier rosters agree with `k11MatchesPilot`. -/
theorem k11CursorLaunch_roster (w : CellWrites) (rank : Fin 2) :
    (k11CursorLaunch w).roster (.phase ⟨rank.val, [0]⟩ 0) =
      some [.thread ⟨rank.val, [0]⟩ 0 0, .thread ⟨rank.val, [0]⟩ 0 1] := by
  fin_cases rank
  · change (k11Programs (0 : Fin 2)).map (List.map Prod.fst) = _
    rw [k11MatchesPilot 0]; rfl
  · change (k11Programs (1 : Fin 2)).map (List.map Prod.fst) = _
    rw [k11MatchesPilot 1]; rfl

/-! ## Reusing `k11MatchesPilot`: each thread's cursor cuts match the pilot groups -/

/-- Directly extracts each `(rank, lane)` thread's projected cut sequence from
`k11MatchesPilot`. -/
theorem k11Cuts_eq_pilot (rank lane : Fin 2) :
    k11Cuts (k11LaneArgs rank lane) (k11Body "flag" rank.val).start default 4 =
      some (k11PilotGroups rank lane) := by
  have hp := k11MatchesPilot rank
  unfold k11Programs at hp
  change (k11Roster rank).bind _ = _ at hp
  rw [k11Roster_eq rank, Option.bind_some] at hp
  simp only [List.mapM_cons, List.mapM_nil, Option.pure_def] at hp
  obtain ⟨⟨a0, g0⟩, h0, hrest⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨rest, hrest, heq⟩ := Option.bind_eq_some_iff.mp hrest
  obtain ⟨⟨a1, g1⟩, h1, htail⟩ := Option.bind_eq_some_iff.mp hrest
  obtain ⟨tail, htail, hrestEq⟩ := Option.bind_eq_some_iff.mp htail
  cases htail; cases hrestEq; cases heq
  obtain ⟨gs0, hgs0, h0eq⟩ := Option.bind_eq_some_iff.mp h0
  obtain ⟨gs1, hgs1, h1eq⟩ := Option.bind_eq_some_iff.mp h1
  cases h0eq; cases h1eq
  fin_cases lane
  · exact hgs0
  · exact hgs1

/-- Initial 2-rank distributed state whose view for every K11 thread is `default`. -/
private noncomputable def k11InitState : DistState :=
  { (DistState.single default) with numRanks := 2 }

private theorem k11InitState_view (rank lane : Fin 2) :
    k11InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val) = default := by
  have hcta : (Agent.thread ⟨rank.val, [0]⟩ 0 lane.val).cta? = some ⟨rank.val, [0]⟩ := rfl
  have hpids : (default : BlockState).pids = DistState.programIds [0] := by
    funext ax
    cases ax with
    | zero => rfl
    | succ k => cases k <;> rfl
  have hmem : ∀ r o, (k11InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).mem r o =
      (default : BlockState).mem r o := by
    intro r o
    have hv := DistState.subView_mem_visible k11InitState hcta
      (ViewName.address (.thread ⟨rank.val, [0]⟩ 0 lane.val) r o)
      (ViewName.visible_address _ _ _)
    rw [DistState.view_eq_subView]
    rw [ViewName.name_address] at hv
    exact hv
  cases h : k11InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val) with
  | mk mem regs pids undef numPids =>
    have hmem' : mem = (default : BlockState).mem := by
      funext r o; simpa [h] using hmem r o
    have hsub : k11InitState.subView (.thread ⟨rank.val, [0]⟩ 0 lane.val) =
        { mem := mem, regs := regs, pids := pids, undef := undef, numPids := numPids } := by
      rw [← DistState.view_eq_subView]; exact h
    have hp : pids = (default : BlockState).pids := by
      have hp' := DistState.subView_pids k11InitState hcta
      rw [hsub] at hp'
      exact hp'.trans hpids.symm
    have hr : regs = (default : BlockState).regs := by
      have hr' : (k11InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).regs =
          (default : BlockState).regs := rfl
      rw [h] at hr'; exact hr'
    have hu : undef = (default : BlockState).undef := by
      have hu' : (k11InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).undef =
          (default : BlockState).undef := rfl
      rw [h] at hu'; exact hu'
    have hn : numPids = (default : BlockState).numPids := by
      have hn' : (k11InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).numPids =
          (default : BlockState).numPids := rfl
      rw [h] at hn'; exact hn'
    subst hmem'; subst hp; subst hr; subst hu; subst hn; rfl

/-- Step-level correspondence in the style of `agentProgram_projectFlat_steps`:
any finite `k11Cuts` sequence produces an `AgentProgram.Steps` trace of
`k11CursorLaunch` emitting the exact same groups and finishing. -/
theorem k11Cuts_steps {w : CellWrites} {rank lane : Fin 2} {fuel : Nat}
    {pc : Cursor} {σ : DistState} {state : BlockState} {groups : List K11Group}
    (hreach : K11Reachable (k11LaneArgs rank lane) (k11Body "flag" rank.val).start pc)
    (hret : pc.returned = none)
    (hranks : σ.numRanks = 2)
    (hview : σ.view (.thread ⟨rank.val, [0]⟩ 0 lane.val) = state)
    (hcuts : k11Cuts (k11LaneArgs rank lane) pc state fuel = some groups) :
    ∃ trace,
      ((k11CursorLaunch w).program (.thread ⟨rank.val, [0]⟩ 0 lane.val)).Steps
        ⟨.thread ⟨rank.val, [0]⟩ 0 lane.val, pc,
          k11LaneArgs rank lane, k11Body "flag" rank.val,
          k11ThreadSpec_lane rank lane, hreach⟩
        trace ∧
      trace.filterMap Sum.getRight? =
        groups.flatMap (fun g => (g.1 :: g.2).map (·.event)) := by
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  let args := k11LaneArgs rank lane
  let body := k11Body "flag" rank.val
  have hspec : k11ThreadSpec a = some (args, body) := k11ThreadSpec_lane rank lane
  have hagent : args.agent = a := rfl
  have hcta : args.agent.cta? = some ⟨rank.val, [0]⟩ := rfl
  have hctaA : a.cta? = some ⟨rank.val, [0]⟩ := rfl
  have hranks' : σ.numRanks = args.numRanks := hranks
  induction fuel generalizing pc σ state groups with
  | zero =>
    unfold k11Cuts at hcuts
    obtain ⟨prep, hprep, hguard⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨_, hnone, hret⟩ := Option.bind_eq_some_iff.mp hguard
    cases hret
    have hnone' : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone)
    have hdyn : (agentProgram args).next pc σ = .finish := by
      have hprepIn : prepareIn args pc σ = some prep := by
        unfold prepareIn
        simp only [hagent, hctaA, Option.isSome_some, hranks', guard,
          ↓reduceIte, Pure.pure, Bind.bind, Option.bind]
        rw [hview]
        exact hprep
      simp [agentProgram, hprepIn, hnone']
    have hnext : ((k11CursorLaunch w).program a).next
        ⟨a, pc, args, body, hspec, hreach⟩ σ = .finish := by
      dsimp only [k11CursorLaunch, k11CursorProgram]
      split
      · rfl
      · rename_i args' body' hsomeSpec
        rw [hspec] at hsomeSpec; cases hsomeSpec
        dsimp only
        rw [dif_pos rfl]
        split
        · rfl
        · rename_i _ _ _ heq; rw [hdyn] at heq; cases heq
    exact ⟨[.inl (((k11CursorLaunch w).program a).segment ⟨a, pc, args, body, hspec, hreach⟩)],
      .finish hnext, rfl⟩
  | succ n ih =>
    unfold k11Cuts at hcuts
    obtain ⟨prep, hprep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨⟨group, rest⟩, hnextPrep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨_, hreadNone, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨tailGroups, htailCuts, hret⟩ := Option.bind_eq_some_iff.mp hcuts
    cases hret
    have hrl : group.readLane = none :=
      Option.isNone_iff_eq_none.mp (by simpa [guard] using hreadNone)
    have hdyn : (agentProgram args).next pc σ =
        .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
          (rest.resume group) := by
      have hprepIn : prepareIn args pc σ = some prep := by
        unfold prepareIn
        simp only [hagent, hctaA, Option.isSome_some, hranks', guard,
          ↓reduceIte, Pure.pure, Bind.bind, Option.bind]
        rw [hview]
        exact hprep
      simp [agentProgram, hprepIn, hnextPrep]
    let vs : List (Option MemCell) := List.replicate (group.tail.length + 1) none
    have hlen : vs.length = (group.tail.map (·.emission args.agent)).length + 1 := by
      simp [vs]
    have hresume : rest.resume group vs = rest := by simp [Cursor.resume, hrl]
    have hreach' : K11Reachable args body.start rest := by
      rw [← hresume]
      exact .step hreach hdyn hlen
    let σ' : DistState := σ.setView a prep.evaluated.state
    have hranksNext : σ'.numRanks = 2 := hranks
    have hviewNext : σ'.view a = prep.evaluated.state := by
      have hprep' := hprep
      unfold Cursor.prepare at hprep'
      obtain ⟨_, _, hprep'⟩ := Option.bind_eq_some_iff.mp hprep'
      obtain ⟨entered, henter, _⟩ := Option.bind_eq_some_iff.mp hprep'
      have heqState : entered = state := by
        unfold Cursor.enter at henter
        obtain ⟨_, _, he⟩ := Option.bind_eq_some_iff.mp henter
        simp [hret] at he
        exact he.symm
      subst heqState
      have hcode := Cursor.prepare_code_runs hprep henter
      rw [← hview] at hcode
      exact DistState.view_setView_after_stepStmts hctaA σ prep.evaluated.code hcode
    have hretNext : rest.returned = none := by
      have := Cursor.prepare_rest_returned_none hprep hnextPrep
      simpa using this
    obtain ⟨tailTrace, htailSteps, htailEvs⟩ :=
      ih hreach' hretNext hranksNext hviewNext htailCuts hranksNext
    have hnextProg : ((k11CursorLaunch w).program a).next
        ⟨a, pc, args, body, hspec, hreach⟩ σ =
        .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
          (fun vs' =>
            if hlen' : vs'.length = (group.tail.map (·.emission args.agent)).length + 1 then
              ⟨a, rest.resume group vs', args, body, hspec, .step hreach hdyn hlen'⟩
            else ⟨a, body.start, args, body, hspec, .start⟩) := by
      dsimp only [k11CursorLaunch, k11CursorProgram]
      split
      · rename_i hnoneSpec; rw [hspec] at hnoneSpec; cases hnoneSpec
      · rename_i args' body' hsomeSpec
        rw [hspec] at hsomeSpec; cases hsomeSpec
        dsimp only
        rw [dif_pos rfl]
        split
        · rename_i heq; rw [hdyn] at heq; cases heq
        · rename_i h' t' k' heq
          rw [hdyn] at heq; cases heq
          rfl
    have hcont : (if hlen' : vs.length = (group.tail.map (·.emission args.agent)).length + 1 then
        ⟨a, rest.resume group vs, args, body, hspec, .step hreach hdyn hlen'⟩
      else ⟨a, body.start, args, body, hspec, .start⟩ : K11State) =
      ⟨a, rest, args, body, hspec, hreach'⟩ := by
      simp only [hlen, ↓reduceDIte, K11State.mk.injEq, true_and]
      exact hresume
    refine ⟨_, AgentProgram.Steps.emitGroup hnextProg hlen (hcont ▸ htailSteps), ?_⟩
    simp [List.filterMap_append, List.filterMap_map, Function.comp_def, htailEvs, args]

/-- Every thread across both ranks in `k11CursorLaunch` has an `AgentProgram.Steps`
trace emitting the exact four pilot groups given by `k11MatchesPilot`. -/
theorem k11CursorLaunch_emits_pilot (w : CellWrites) (rank lane : Fin 2) :
    let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    ∃ s0 trace,
      (k11CursorLaunch w).start a = some s0 ∧
      ((k11CursorLaunch w).program a).Steps s0 trace ∧
      trace.filterMap Sum.getRight? =
        (k11PilotGroups rank lane).flatMap (fun g => (g.1 :: g.2).map (·.event)) := by
  dsimp only
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  have hspec := k11ThreadSpec_lane rank lane
  obtain ⟨trace, hsteps, hevs⟩ :=
    k11Cuts_steps (w := w) (rank := rank) (lane := lane) .start rfl
      (σ := k11InitState) rfl (k11InitState_view rank lane) (k11Cuts_eq_pilot rank lane)
  refine ⟨⟨a, (k11Body "flag" rank.val).start, k11LaneArgs rank lane,
    k11Body "flag" rank.val, hspec, .start⟩, trace, ?_, hsteps, hevs⟩
  dsimp only [k11CursorLaunch]
  split
  · rename_i args' body' hsome
    rw [hspec] at hsome; cases hsome; rfl
  · rename_i hnone
    rw [hspec] at hnone; cases hnone

/-! ## Four unconditional `SoundLaunch` obligations (Decision 2a) -/

/-- Obligation 1 (`pidLength`): every started thread of `k11CursorLaunch` has
1D CTA PID matching `gridRank`. -/
theorem k11CursorLaunch_pidLength (w : CellWrites) :
    ∀ a c, ((k11CursorLaunch w).start a).isSome → a.cta? = some c →
      c.pid.length = (k11CursorLaunch w).gridRank c.rank := by
  intro a c hstart hcta
  dsimp only [k11CursorLaunch] at hstart
  split at hstart
  · rename_i args body hspec
    obtain ⟨rank, lane, rfl, -, -⟩ := k11ThreadSpec_cases hspec
    simp only [Agent.cta?, Option.some.injEq] at hcta
    subst hcta
    rfl
  · cases hstart

/-- Obligation 2 (`groups`): every group emitted by `k11CursorLaunch` from any
reachable `K11State` at any `DistState` is a `CASGroup` whose members stay
within the owning thread agent. -/
theorem k11CursorLaunch_groups (w : CellWrites) :
    ∀ a pc s h t k, ((k11CursorLaunch w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k hnext
  dsimp only [k11CursorLaunch, k11CursorProgram] at hnext
  split at hnext
  · cases hnext
  · rename_i args body hspec
    dsimp only at hnext
    by_cases ho : pc.owner = a
    · rw [dif_pos ho] at hnext
      split at hnext
      · cases hnext
      · rename_i h' t' k' hn
        cases hnext
        obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k11ThreadSpec_cases hspec
        obtain ⟨a', b', hs', hreach⟩ := pc.spec
        rw [ho, hspec] at hs'
        cases hs'
        have hvalid := hreach.validWork
        obtain ⟨hcas, hwithin, -⟩ := agentProgram_next_validGroup hvalid hn
        exact ⟨hcas, hwithin⟩
    · rw [dif_neg ho] at hnext; cases hnext

private def K11RunInv (c : Config K11State) : Prop :=
  (∀ a, (c.pc a).isSome → (k11ThreadSpec a).isSome) ∧
  (∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a)

private theorem k11RunInv_initial (w : CellWrites) (s : DistState) :
    K11RunInv ((k11CursorLaunch w).initial s) := by
  refine ⟨?_, fun _ hx => nomatch hx⟩
  intro a hpc
  dsimp only [Launch.initial, k11CursorLaunch] at hpc
  split at hpc
  · rename_i args body hspec; simp [hspec]
  · cases hpc

private theorem fireGroup_owner {w : CellWrites} {a : Agent} {m final : Machine}
    {es : List Emission} {vals : List (Option MemCell)}
    (hthread : ∃ c g t, a = .thread c g t)
    (howned : ∀ x ∈ es, x.actor.within a)
    (hhist : ∀ x ∈ m.history, ∀ b, x.program? = some b → x.owner = b)
    (hfg : FireGroup (k11CursorLaunch w) a m es final vals) :
    ∀ x ∈ final.history, ∀ b, x.program? = some b → x.owner = b := by
  induction hfg with
  | nil _ => exact hhist
  | @cons s x mem pending v xs final vs _ _ _ _ _ ih =>
    apply ih (fun y hy => howned y (List.mem_cons_of_mem _ hy))
    intro occ hocc b hb
    rcases List.mem_append.mp hocc with hpre | hnew
    · exact hhist occ hpre b hb
    · simp only [List.mem_singleton] at hnew
      subst hnew
      simp only [Occurrence.program?, Option.some.injEq] at hb
      subst hb
      obtain ⟨c, g, t, rfl⟩ := hthread
      exact howned x (List.mem_cons_self ..)

private theorem k11RunInv_step {w : CellWrites} {c c' : Config K11State} {ch : Choice}
    (hinv : K11RunInv c) (hstep : step (k11CursorLaunch w) c ch c') :
    K11RunInv c' := by
  obtain ⟨hdom, hhist⟩ := hinv
  cases hstep with
  | @segment a _ _ _ hpc _ _ _ _ =>
    have hsome : (k11ThreadSpec a).isSome := hdom a (by simp [hpc])
    refine ⟨?_, ?_⟩
    · intro b hb
      by_cases hba : b = a
      · subst hba; exact hsome
      · exact hdom b (by simpa [Function.update, hba] using hb)
    · intro occ hocc b hb
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact hhist occ hpre b hb
      · simp only [List.mem_singleton] at hnew
        subst hnew
        simp only [Occurrence.program?, Option.some.injEq] at hb
        subst hb
        rfl
  | @fire a _ _ _ _ _ hpc howned hfg =>
    have hsome : (k11ThreadSpec a).isSome := hdom a (by simp [hpc])
    cases hspec : k11ThreadSpec a with
    | none => simp [hspec] at hsome
    | some pair =>
      obtain ⟨args, body⟩ := pair
      obtain ⟨rank, lane, ha, -, -⟩ := k11ThreadSpec_cases hspec
      refine ⟨?_, fireGroup_owner ⟨⟨rank.val, [0]⟩, 0, lane.val, ha⟩ howned hhist hfg⟩
      intro b hb
      by_cases hba : b = a
      · subst hba; exact hsome
      · exact hdom b (by simpa [Function.update, hba] using hb)
  | deliver _ _ _ _ _ _ _ =>
    refine ⟨hdom, ?_⟩
    intro occ hocc b hb
    rcases List.mem_append.mp hocc with hpre | hnew
    · exact hhist occ hpre b hb
    · simp only [List.mem_singleton] at hnew
      subst hnew
      cases hb

/-- Every occurrence attributed to program `a` in any reachable run of
`k11CursorLaunch` has `owner = a`. -/
theorem k11CursorLaunch_run_owner (w : CellWrites) {s : DistState} {sched : List Choice}
    {f : Config K11State} (hrun : Run (k11CursorLaunch w) ((k11CursorLaunch w).initial s) sched f) :
    ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a := by
  have hinv : ∀ {c f : Config K11State} {sched : List Choice},
      K11RunInv c → Run (k11CursorLaunch w) c sched f → K11RunInv f := by
    intro c f sched hc hr
    induction hr with
    | nil _ => exact hc
    | cons hs _ ih => exact ih (k11RunInv_step hc hs)
  exact (hinv (k11RunInv_initial w s) hrun).2

/-- Obligation 3 (`nestedPath`): every two occurrences of the same program in
any reachable run of `k11CursorLaunch` have nested owners (in fact identical
thread owners). -/
theorem k11CursorLaunch_nestedPath (w : CellWrites) :
    ∀ s sched f, Run (k11CursorLaunch w) ((k11CursorLaunch w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f hrun x hx y hy a px py
  have hx' := k11CursorLaunch_run_owner w hrun x hx a px
  have hy' := k11CursorLaunch_run_owner w hrun y hy a py
  left
  rw [hx', hy']
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

/-- Obligation 4 (`uniqueThreadPath`): every explicit thread occurrence in any
reachable run of `k11CursorLaunch` belongs to the unique source path of that
thread. -/
theorem k11CursorLaunch_uniqueThreadPath (w : CellWrites) :
    ∀ s sched f, Run (k11CursorLaunch w) ((k11CursorLaunch w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f hrun x hx y hy c g t ox oy a b px py
  have hx' := k11CursorLaunch_run_owner w hrun x hx a px
  have hy' := k11CursorLaunch_run_owner w hrun y hy b py
  exact hx'.symm.trans (ox.trans (oy.symm.trans hy'))

/-! ## Conditional `SoundLaunch` wrapper (Decision 2a) -/

/-- Conditional `SoundLaunch` for the two-rank K11 cursor launch over raw `agentProgram`.

**Important limit (Decision 2a / #1047):** `AgentProgram.NextLocal` is **refuted** on
raw `agentProgram` (`VeriTile.Tests.K11LocalSoundLaunch.k11CursorLaunch_not_nextLocal`)
because `prepareIn` guards `σ.numRanks = args.numRanks`, whereas
`DistState.SameLocal (p.segment pc).agent σ τ` compares only `σ.view a`. Consequently
`hLocal` is permanently unsatisfiable for `k11CursorLaunch`, and this wrapper must
**not** be cited as K11 soundness; see
`VeriTile.Tests.K11LocalSoundLaunch.k11LocalLaunch_sound` for unconditional
`SoundLaunch` over `agentProgramLocal`. `hRosters` (#818 B) is likewise assumed
here; `k11LocalLaunch_rosters` proves it for the local launch. The four
unconditional theorems above
(`k11CursorLaunch_pidLength`, `k11CursorLaunch_groups`, `k11CursorLaunch_nestedPath`,
`k11CursorLaunch_uniqueThreadPath`) carry no vacuous premise. -/
theorem k11CursorLaunch_sound_of_local (w : CellWrites)
    (hLocal : ∀ a, ((k11CursorLaunch w).program a).NextLocal)
    (hFoot : ∀ a pc, (((k11CursorLaunch w).program a).segment pc).FootprintSound)
    (hRosters : ∀ s sched f, Run (k11CursorLaunch w) ((k11CursorLaunch w).initial s) sched f →
      RosterDiscipline (k11CursorLaunch w) f.trace) :
    SoundLaunch (k11CursorLaunch w) where
  localNext := hLocal
  footprints := hFoot
  pidLength := k11CursorLaunch_pidLength w
  groups := k11CursorLaunch_groups w
  nestedPath := k11CursorLaunch_nestedPath w
  uniqueThreadPath := k11CursorLaunch_uniqueThreadPath w
  rosters := hRosters

/-! ## Non-degeneracy witness: all four threads across both ranks start and run -/

/-- Non-degeneracy witness: all four threads across rank 0 and rank 1 start in
`k11CursorLaunch` and each emits its first pilot CAS group from `k11InitState`. -/
theorem k11CursorLaunch_nondegenerate (w : CellWrites) (rank lane : Fin 2) :
    let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    ∃ s0 h t k,
      (k11CursorLaunch w).start a = some s0 ∧
      ((k11CursorLaunch w).program a).next s0 k11InitState = .emitGroup h t k ∧
      (k11PilotGroups rank lane).head? = some (h, t) := by
  dsimp only
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  have hspec := k11ThreadSpec_lane rank lane
  have hcuts := k11Cuts_eq_pilot rank lane
  unfold k11Cuts at hcuts
  obtain ⟨prep, hprep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨⟨group, rest⟩, hnextPrep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, _, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨tailGroups, _, hret⟩ := Option.bind_eq_some_iff.mp hcuts
  have hview : k11InitState.view a = default := k11InitState_view rank lane
  have hagent : (k11LaneArgs rank lane).agent = a := rfl
  have hctaA : a.cta? = some ⟨rank.val, [0]⟩ := rfl
  have hranks : k11InitState.numRanks = (k11LaneArgs rank lane).numRanks := rfl
  have hprepIn : prepareIn (k11LaneArgs rank lane) (k11Body "flag" rank.val).start k11InitState =
      some prep := by
    simp [prepareIn, hagent, hctaA, hranks, hview, hprep]
  have hdyn : (agentProgram (k11LaneArgs rank lane)).next (k11Body "flag" rank.val).start k11InitState =
      .emitGroup (group.head.emission a) (group.tail.map (·.emission a)) (rest.resume group) := by
    simp [agentProgram, hprepIn, hnextPrep, hagent]
  let s0 : K11State := ⟨a, (k11Body "flag" rank.val).start, k11LaneArgs rank lane,
    k11Body "flag" rank.val, hspec, .start⟩
  let h0 : Emission := group.head.emission a
  let t0 : List Emission := group.tail.map (·.emission a)
  let k0 : List (Option MemCell) → K11State := fun vs =>
    if hlen : vs.length = t0.length + 1 then
      ⟨a, rest.resume group vs, k11LaneArgs rank lane, k11Body "flag" rank.val, hspec,
        .step .start hdyn hlen⟩
    else s0
  refine ⟨s0, h0, t0, k0, ?_, ?_, ?_⟩
  · dsimp only [k11CursorLaunch]
    split
    · rename_i args' body' hsome; rw [hspec] at hsome; cases hsome; rfl
    · rename_i hnone; rw [hspec] at hnone; cases hnone
  · dsimp only [k11CursorLaunch, k11CursorProgram]
    split
    · rename_i hnone; rw [hspec] at hnone; cases hnone
    · rename_i args' body' hsome; rw [hspec] at hsome; cases hsome
      dsimp only
      rw [dif_pos rfl]
      split
      · rename_i heq; rw [hdyn] at heq; cases heq
      · rename_i h' t' k' heq; rw [hdyn] at heq; cases heq; rfl
  · rw [← Option.some_inj.mp hret]; rfl

#axiomsClean k11Roster_eq
#axiomsClean k11CursorLaunch_roster
#axiomsClean k11Cuts_eq_pilot
#axiomsClean k11Cuts_steps
#axiomsClean k11CursorLaunch_emits_pilot
#axiomsClean k11CursorLaunch_pidLength
#axiomsClean k11CursorLaunch_groups
#axiomsClean k11CursorLaunch_run_owner
#axiomsClean k11CursorLaunch_nestedPath
#axiomsClean k11CursorLaunch_uniqueThreadPath
#axiomsClean k11CursorLaunch_sound_of_local
#axiomsClean k11CursorLaunch_nondegenerate

end VeriTile.Tests.K11CursorLaunch
