import bench.dist.tutorials.T04.Proofs.GuardedCut

/-! # K6 guarded cursor, arbitrary local states (#1452)

A resumed PC is admitted only with a register-only walk to the compiled
end cursor. The witness is independent of memory. It cannot match the
initial cut, whose code contains the input loads. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

open private Prefix.run visitWork visitNodes visitNode from VeriTile.Dist.Frontend.TritonDist.Segments
open private code first_cut tailCut atMostOne_eq from bench.dist.tutorials.T04.Proofs.WholePath
open private flatRun_eq from bench.dist.tutorials.T04.Proofs.RepairedSource
open private tailCut_eval from bench.dist.tutorials.T04.Proofs.WholeSim
open private walk_one prepare_enter from bench.dist.tutorials.T04.Proofs.WholeView
open private prepareLocal sameLocal_symm from VeriTile.Staging.Dist.TritonDistProgram

private theorem start_code {c : Bool} {q : Route 2} {s : BlockState} {cut : CutResult}
    (hp : (body c 2).start.prepare (args q) s = some cut) :
    cut.evaluated.code = stageCode c := by
  cases run : stepStmts (code c) s with
  | some t =>
    rw [←flatRun_eq atMostOne_eq] at run
    have eq := first_cut c q _ _ run
    have ev := tailCut_eval c q t
    rw [← eq, hp] at ev
    exact congrArg (·.code) (Option.some.inj ev)
  | none =>
    have nodes : (body c 2).nodes = .code (code c) :: (body c 2).nodes.drop 1 := by
      cases c <;> kernel_rfl
    have simt : (body c 2).start.wholeSimt = Bool.false := by cases c <;> kernel_rfl
    have valid : ((args q).agent.cta?.isSome &&
        decide ((args q).agent.rankOf < (args q).numRanks)) = Bool.true := by
      obtain ⟨⟨i,hi⟩,⟨p,hp'⟩⟩ := q
      interval_cases i <;> interval_cases p <;> kernel_rfl
    have clean : noAtomicStmts (code c) = Bool.true := by cases c <;> kernel_rfl
    have enter : (body c 2).start.enter s = some s := by cases c <;> rfl
    have first : Prefix.run ⟨s,[]⟩ (code c) = none := by
      simp [Prefix.run, clean, stepPrefixCode_eq, run]
    have work : (body c 2).start.work = [.code (.code (code c) :: (body c 2).nodes.drop 1)] :=
      congrArg (fun ns => [Work.code ns]) nodes
    unfold Cursor.prepare at hp
    simp only [simt, Bool.not_false, Bool.true_or, Bool.and_true, enter, valid, guard, ite_true,
      bind, pure, Option.bind_some, work, visitWork, visitNodes, visitNode, first, Option.bind_none] at hp
    cases hp

abbrev KCursor := Frontend.TritonDist.Cursor

/-- Lifting a single source cut to the local cursor has no rank-count premise. -/
theorem localCut {q : Route 2} {free : Bool} {k k' : KCursor} {s' : BlockState}
    {e : SiteEvent} {σ : DistState} (ret : k.returned = none)
    (walk : walkTo (args q) free 1 k (σ.view (agentOf q)) = some ([e], k', s')) :
    (localSeg q k).run σ = some (σ.setView (agentOf q) s') ∧
    (agentProgramLocal (args q)).next k σ = .emitGroup (e.emission (agentOf q)) [] (fun _ => k') ∧
    k'.returned = none ∧ (σ.setView (agentOf q) s').view (agentOf q) = s' := by
  obtain ⟨cut, g, rest, hp, hn, ht, hr, -, he, hk, hs⟩ := walk_one walk
  cases (List.cons.inj he).1
  subst hk hs
  have prep : prepareLocal (args q) k σ = some cut := hp
  have runs := Cursor.prepare_code_runs hp (prepare_enter ret hp)
  refine ⟨?_, ?_, Cursor.prepare_rest_returned_none hp hn,
    DistState.view_setView_after_stepStmts (cta_of q) σ _ runs⟩
  · rw [(prepared_eq ret hp).run]
    show (stepStmts _ _).map _ = _
    rw [runs]; rfl
  · simp only [agentProgramLocal, prep, Option.bind_some, hn, ht, List.map_nil]
    congr 1
    funext vs
    exact Cursor.resume_flat hr vs

/-- Advance the local cursor by the first event of any source walk. -/
theorem advance {q : Route 2} {k : KCursor} {σ : DistState} {free c : Bool} {n : Nat}
    {evs : List SiteEvent} {S : BlockState} (ret : k.returned = none)
    (walk : ((walkTo (args q) free 1 k (σ.view (agentOf q))).bind fun r =>
        (walkTo (args q) Bool.true n r.2.1 r.2.2).map fun r' => (r.1 ++ r'.1, r'.2)) =
      some (evs, finished c, S)) :
    ∃ x R k' τ, evs.map (·.emission (agentOf q)) = x :: R ∧
      (localSeg q k).run σ = some τ ∧
      (agentProgramLocal (args q)).next k σ = .emitGroup x [] (fun _ => k') ∧ Rest q τ k' R := by
  obtain ⟨⟨es1, k1, s1⟩, first, rest⟩ := Option.bind_eq_some_iff.mp walk
  obtain ⟨⟨es2, k2, s2⟩, more, out⟩ := Option.map_eq_some_iff.mp rest
  obtain ⟨-, g, -, -, -, -, -, -, single, -, -⟩ := walk_one first
  subst single
  simp only [Prod.mk.injEq] at out
  obtain ⟨hes, rfl, rfl⟩ := out
  obtain ⟨run, next, ret', view⟩ := localCut ret first
  refine ⟨_, _, _, _, by rw [← hes]; rfl, run, next, ret', c, n, s1, es2, s2, more, rfl, ?_⟩
  rw [view]
  exact ⟨fun _ _ _ => rfl, rfl, rfl, rfl, rfl⟩

/-- Every successful guard yields the concrete K6 source script, even for
inputs outside global capacity or states with a different rank count. -/
theorem stage_script {q : Route 2} {σ : DistState} {c : Bool} (ok : guardAccepts c q σ) :
    ∃ bank count mst rows recv x R k' τ,
      (sourceEvents c q bank count mst rows recv).map (·.emission (agentOf q)) = x :: R ∧
      (guardedStage c q).run σ = some τ ∧
      (agentProgramLocal (args q)).next (body c 2).start σ = .emitGroup x [] (fun _ => k') ∧
      Rest q τ k' R := by
  rw [(stage_local ok).run]
  obtain ⟨bank, count, mst, rows, recv, b, hm, hr, bound, view⟩ := ok
  obtain ⟨S, walk, _⟩ := source_path c q bank count mst rows recv b hm hr bound
  rw [← view] at walk
  exact ⟨bank, count, mst, rows, recv, advance (q := q) (free := Bool.false) rfl walk⟩

theorem rest_prepared {q : Route 2} {σ : DistState} {k : KCursor} {R : List Emission}
    (h : Rest q σ k R) (c : Bool) :
    k ≠ (body c 2).start ∧ ∃ cut, k.prepare (args q) (σ.view (agentOf q)) = some cut := by
  obtain ⟨ret, c', n, S, Rs, S', walk, _, agree⟩ := h
  obtain ⟨_, moved, _⟩ := free_frame q n ret walk agree
  cases n with
  | zero =>
    simp only [walkTo, Option.some.injEq, Prod.mk.injEq] at moved
    rw [moved.2.1]
    refine ⟨?_, _, finished_prepare c' q _⟩
    intro bad
    have := congrArg Cursor.ctaPhase bad
    cases c' <;> cases c <;> cases this
  | succ n =>
    rw [Nat.add_comm, walkTo_add] at moved
    obtain ⟨⟨es, k1, t⟩, first, _⟩ := Option.bind_eq_some_iff.mp moved
    obtain ⟨cut, _, _, hp, _, _, _, free, _⟩ := walk_one first
    refine ⟨?_, _, hp⟩
    intro bad
    subst k
    have reg := free rfl
    rw [start_code hp] at reg
    have nope : (stageCode c).all registerStmt = Bool.false := by cases c <;> kernel_rfl
    rw [nope] at reg
    cases reg

theorem rest_step {q : Route 2} {σ : DistState} {k : KCursor} {x : Emission}
    {R : List Emission} (h : Rest q σ k (x :: R)) :
    ∃ k' τ, (localSeg q k).run σ = some τ ∧
      (agentProgramLocal (args q)).next k σ = .emitGroup x [] (fun _ => k') ∧ Rest q τ k' R := by
  obtain ⟨ret, c', n, S, Rs, S', walk, evs, agree⟩ := h
  obtain ⟨_, moved, _⟩ := free_frame q n ret walk agree
  cases n with
  | zero =>
    simp only [walkTo, Option.some.injEq, Prod.mk.injEq] at moved
    rw [← moved.1] at evs
    cases evs
  | succ n =>
    rw [Nat.add_comm, walkTo_add] at moved
    obtain ⟨x', R', k', τ, evs', result⟩ := advance ret moved
    cases (evs'.symm.trans evs)
    exact ⟨k', τ, result⟩

theorem rest_finish {q : Route 2} {σ : DistState} {k : KCursor} (h : Rest q σ k []) :
    (agentProgramLocal (args q)).next k σ = .finish := by
  obtain ⟨ret, c', n, S, Rs, S', walk, evs, _⟩ := h
  rw [List.map_eq_nil_iff.mp evs] at walk
  rw [← (walk_nil walk).2.1]
  have prep : prepareLocal (args q) (finished c') σ = some ⟨⟨σ.view (agentOf q), []⟩, none⟩ :=
    finished_prepare c' q _
  simp [agentProgramLocal, prep]

#axiomsClean stage_script
#axiomsClean rest_prepared
#axiomsClean rest_step
#axiomsClean rest_finish
#print_trust_assumptions stage_script

end
end VeriTile.Bench.T04.WholeLaunch
