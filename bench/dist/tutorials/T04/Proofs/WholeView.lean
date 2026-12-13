-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: lift the per-CTA cursor walk of the whole lowered launch to the signed distributed state.
import bench.dist.tutorials.T04.Proofs.WholePath

/-! Per-CTA source path on the distributed state (#1373, step 2).

`WholePath` walks the signed cursor of CTA `q` on block states. This module lifts that
walk to `agentProgram (WholeLaunch.args q)` on `DistState`, the program each CTA runs in
`WholeLaunch.launch`:
- `cut_lift`: one cut of the walk from the CTA's view runs the cut's code on the
  distributed state, writes it back with `setView`, and issues the cut's event alone.
- `cut_foot`: a register-only cut reads and writes no cell.
- `free_frame`: a register-only walk runs the same way, with the same events and cursors,
  from every block state that agrees with it outside memory.
- `free_step`: together, each later cut of the path runs on any distributed state whose
  CTA view agrees with the walk outside memory, as other agents' writes and deliveries
  leave it, with empty footprints.
- `finished_step`: after the `EQ`, the program runs nothing and finishes.
- `view_path` (headline): from every two-rank state whose CTA view is an entry state with
  the tier-A inputs, the staging segment runs and the first event issues; a register-only
  walk then emits the rest of `GridCompleted.Params.ctaCode` (without the quiet) and
  reaches `finished`.

The launch's CTA program `WholeLaunch.ctaProgram` around the cursor:
- `cta_segment`, `cta_idle`: it runs the cursor's segments at source points and idles
  elsewhere.
- `cta_emit`, `cta_quiet`, `cta_finish`, `cta_done`: it issues each cursor event unchanged,
  inserts the CTA-collective b1 quiet after the fence release (unless the launch drops it,
  `withQuiet = false`), and issues the B3(b) exit release when the cursor finishes.
- `whole_issue`: around the projection's CTA plan, these events are exactly
  `HostReturnGrid.ctaCode` at the same geometry and the same `withQuiet`, except that the
  quiet is `WholeLaunch.quietWait`. It has the same event as the projection's thread-0 quiet; only the
  actor differs.

The staging segment's run, footprint and staged memory are in `WholeStageCopy` and
`WholeInit`; the simulation that uses them is in `WholeSim`. -/

namespace VeriTile.Bench.T04.WholeView
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
noncomputable section

open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram

/-- The CTA agent of route `q`. -/
abbrev agentOf (q : Route 2) : Agent := (WholeLaunch.args q).agent

private theorem cta_some (q : Route 2) : (agentOf q).cta? = some ⟨q.1.val, [q.2.val]⟩ := rfl

/-- One prepared cut of the walk: its cut result, event and continuation. -/
private theorem walk_one {cfg : LaunchArgs} {free : Bool} {k k' : Cursor} {s s' : BlockState}
    {es : List SiteEvent} (walk : walkTo cfg free 1 k s = some (es, k', s')) :
    ∃ cut g rest, k.prepare cfg s = some cut ∧ cut.next = some (g, rest) ∧ g.tail = [] ∧
      g.readLane = none ∧ (free = Bool.true → cut.evaluated.code.all registerStmt = Bool.true) ∧
      es = [g.head] ∧ k' = rest ∧ s' = cut.evaluated.state := by
  simp only [walkTo, bind, Option.bind_eq_some_iff] at walk
  obtain ⟨cut, hp, ⟨g, rest⟩, hn, u, hg, r, hr, hw⟩ := walk
  simp only [guard] at hg
  split at hg
  next ok =>
    simp only [Bool.and_eq_true, List.isEmpty_iff, Option.isNone_iff_eq_none, Bool.or_eq_true,
      Bool.not_eq_eq_eq_not, Bool.not_true] at ok
    simp only [Option.some.injEq] at hr
    subst hr
    simp only [pure, Option.some.injEq, Prod.mk.injEq] at hw
    obtain ⟨he, hk, hs⟩ := hw
    refine ⟨cut, g, rest, hp, hn, ok.1.1, ok.1.2, fun hf => ?_, he.symm, ?_, hs.symm⟩
    · rcases ok.2 with h | h
      · rw [hf] at h; cases h
      · exact h
    · rw [← hk, Cursor.resume_flat ok.1.2]
  next => cases hg

private theorem prepare_enter {cfg : LaunchArgs} {k : Cursor} {s : BlockState} {cut : CutResult}
    (ret : k.returned = none) (hp : k.prepare cfg s = some cut) : k.enter s = some s := by
  unfold Cursor.prepare at hp
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨v, hv, _⟩ := Option.bind_eq_some_iff.mp h
  have : v = s := by
    unfold Cursor.enter at hv
    simp only [ret] at hv
    cases hi : k.invalid <;> simp_all [guard]
  subst this; exact hv

/-- **One cut, on the distributed state.** If the walk takes one cut from the view of CTA
`q`, the CTA's signed program runs that cut's code on `σ`, writes the result back, and
issues the cut's event alone, with the next cursor for every result vector. -/
theorem cut_lift {q : Route 2} {free : Bool} {k k' : Cursor} {s' : BlockState} {e : SiteEvent} {σ : DistState}
    (ranks : σ.numRanks = 2) (ret : k.returned = none)
    (walk : walkTo (WholeLaunch.args q) free 1 k (σ.view (agentOf q)) = some ([e], k', s')) :
    ((agentProgram (WholeLaunch.args q)).segment k).run σ = some (σ.setView (agentOf q) s') ∧
    (agentProgram (WholeLaunch.args q)).next k σ = .emitGroup (e.emission (agentOf q)) [] (fun _ => k') ∧
    k'.returned = none := by
  obtain ⟨cut, g, rest, hp, hn, ht, hr, -, he, hk, hs⟩ := walk_one walk
  cases (List.cons.inj he).1
  subst hk hs
  have pin : prepareIn (WholeLaunch.args q) k σ = some cut := by
    simp [prepareIn, cta_some, ranks, hp, guard]; rfl
  have ent : enterDist (WholeLaunch.args q) k σ = some σ := by simp [enterDist, ret]
  have runs := Cursor.prepare_code_runs hp (prepare_enter ret hp)
  refine ⟨?_, ?_, Cursor.prepare_rest_returned_none hp hn⟩
  · simp only [agentProgram, pin, ent, bind, Option.bind_some]
    show (stepStmts _ _).map _ = _
    rw [runs]; rfl
  · simp only [agentProgram, pin, Option.bind_some, hn, ht, List.map_nil]
    congr 1
    funext vs
    exact Cursor.resume_flat hr vs

/-- A register-only cut reads and writes no cell of the distributed state. -/
theorem cut_foot {q : Route 2} {k k' : Cursor} {s' : BlockState} {e : SiteEvent} {σ : DistState}
    (ranks : σ.numRanks = 2) (ret : k.returned = none)
    (walk : walkTo (WholeLaunch.args q) Bool.true 1 k (σ.view (agentOf q)) = some ([e], k', s')) :
    ((agentProgram (WholeLaunch.args q)).segment k).reads σ = ∅ ∧
    ((agentProgram (WholeLaunch.args q)).segment k).writes σ = ∅ := by
  obtain ⟨cut, g, rest, hp, hn, ht, hr, free, -, -, -⟩ := walk_one walk
  have pin : prepareIn (WholeLaunch.args q) k σ = some cut := by
    simp [prepareIn, cta_some, ranks, hp, guard]; rfl
  have ent : enterDist (WholeLaunch.args q) k σ = some σ := by simp [enterDist, ret]
  have foot := register_foot _ (free rfl) (σ.view (agentOf q))
  simp only [agentProgram, pin, ent, Segment.ofStmts, foot]
  exact ⟨Set.eq_empty_iff_forall_notMem.mpr (fun _ ⟨_, h, _⟩ => h),
    Set.eq_empty_iff_forall_notMem.mpr (fun _ ⟨_, h, _⟩ => h)⟩

private theorem resolver (q : Route 2) : (WholeLaunch.args q).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ _ (fun _ => rfl) _

/-- **Register-only cuts ignore memory.** A register-only walk from one block state runs
the same way from every block state that agrees with it outside memory, and the end
states again agree outside memory. -/
theorem free_frame (q : Route 2) (n : Nat) : ∀ {k k' : Cursor} {s s' t : BlockState} {es : List SiteEvent},
    k.returned = none → walkTo (WholeLaunch.args q) Bool.true n k s = some (es, k', s') → BlockAgree ∅ s t →
    ∃ t', walkTo (WholeLaunch.args q) Bool.true n k t = some (es, k', t') ∧ BlockAgree ∅ s' t' := by
  induction n with
  | zero =>
    intro k k' s s' t es _ walk agree
    simp only [walkTo, Option.some.injEq, Prod.mk.injEq] at walk
    obtain ⟨rfl, rfl, rfl⟩ := walk
    exact ⟨t, rfl, agree⟩
  | succ n ih =>
    intro k k' s s' t es ret walk agree
    simp only [walkTo, bind, Option.bind_eq_some_iff] at walk
    obtain ⟨cut, hp, ⟨g, r⟩, hn, u, hg, ⟨es2, k2, s2⟩, more, hw⟩ := walk
    simp only [guard] at hg
    split at hg
    next ok =>
      simp only [Bool.and_eq_true, List.isEmpty_iff, Option.isNone_iff_eq_none, Bool.not_true,
        Bool.false_or] at ok
      obtain ⟨⟨ht, hr⟩, code⟩ := ok
      obtain ⟨cut', hp', hn', hc', after⟩ := Cursor.prepare_frame (resolver q) hp (prepare_enter ret hp) agree
        (by simp [register_foot _ code])
      have ret1 : (r.resume g []).returned = none := by
        rw [Cursor.resume_flat hr]; exact Cursor.prepare_rest_returned_none hp hn
      simp only [pure, Option.some.injEq, Prod.mk.injEq] at hw
      obtain ⟨rfl, rfl, rfl⟩ := hw
      obtain ⟨t', walk', agree'⟩ := ih ret1 more after
      refine ⟨t', ?_, agree'⟩
      simp only [walkTo, bind, Option.bind_some, hp', hn', hn, hc', code, ht, hr, List.isEmpty_nil,
        Option.isNone_none, Bool.and_self, guard, walk']
      rfl
    next => cases hg

/-- **A register-only cut on the distributed state.** Take a register-only walk whose
first cut issues `e`, and any distributed state whose CTA view agrees with the walk's
block state outside memory, as other agents' writes and deliveries leave it. The CTA's
signed program runs that cut without reading or writing a cell, issues `e` alone, and the
rest of the walk runs from a block state that agrees with the new view outside memory. -/
theorem free_step {q : Route 2} {m : Nat} {k k'' : Cursor} {s s'' : BlockState} {e : SiteEvent}
    {es : List SiteEvent} {τ : DistState} (ret : k.returned = none) (ranks : τ.numRanks = 2)
    (walk : walkTo (WholeLaunch.args q) Bool.true (m + 1) k s = some (e :: es, k'', s''))
    (agree : BlockAgree ∅ s (τ.view (agentOf q))) :
    ∃ k' t' s', ((agentProgram (WholeLaunch.args q)).segment k).run τ = some (τ.setView (agentOf q) t') ∧
      ((agentProgram (WholeLaunch.args q)).segment k).reads τ = ∅ ∧
      ((agentProgram (WholeLaunch.args q)).segment k).writes τ = ∅ ∧
      (agentProgram (WholeLaunch.args q)).next k τ = .emitGroup (e.emission (agentOf q)) [] (fun _ => k') ∧
      k'.returned = none ∧ walkTo (WholeLaunch.args q) Bool.true m k' s' = some (es, k'', s'') ∧
      BlockAgree ∅ s' t' := by
  rw [Nat.add_comm, walkTo_add] at walk
  obtain ⟨⟨es1, k1, s1⟩, first, rest⟩ := Option.bind_eq_some_iff.mp walk
  obtain ⟨⟨es2, k2, s2⟩, more, out⟩ := Option.map_eq_some_iff.mp rest
  obtain ⟨-, g, -, -, -, -, -, -, single, -, -⟩ := walk_one first
  subst single
  simp only [Prod.mk.injEq] at out
  obtain ⟨hes, rfl, rfl⟩ := out
  simp only [List.singleton_append, List.cons.injEq] at hes
  obtain ⟨rfl, rfl⟩ := hes
  obtain ⟨t', moved, agree'⟩ := free_frame q 1 ret first agree
  obtain ⟨run, next, ret'⟩ := cut_lift ranks ret moved
  obtain ⟨reads, writes⟩ := cut_foot ranks ret moved
  exact ⟨k1, t', s1, run, reads, writes, next, ret', more, agree'⟩

/-- After the `EQ`, the CTA's signed program runs no code, reads and writes nothing, and
finishes, from every distributed state. -/
theorem finished_step (c : Bool) (q : Route 2) (τ : DistState) (ranks : τ.numRanks = 2) :
    ((agentProgram (WholeLaunch.args q)).segment (finished c)).run τ = some τ ∧
    ((agentProgram (WholeLaunch.args q)).segment (finished c)).reads τ = ∅ ∧
    ((agentProgram (WholeLaunch.args q)).segment (finished c)).writes τ = ∅ ∧
    (agentProgram (WholeLaunch.args q)).next (finished c) τ = .finish := by
  have pin : prepareIn (WholeLaunch.args q) (finished c) τ = some ⟨⟨τ.view (agentOf q), []⟩, none⟩ := by
    simp [prepareIn, cta_some, ranks, finished_prepare, guard]; rfl
  have ent : enterDist (WholeLaunch.args q) (finished c) τ = some τ := by simp [enterDist, finished]
  have foot := register_foot [] rfl (τ.view (agentOf q))
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [agentProgram, pin, ent, bind, Option.bind_some]
    show (stepStmts [] _).map _ = _
    simp [DistState.setView_view]
  · simp only [agentProgram, pin, ent, Segment.ofStmts, foot]
    exact Set.eq_empty_iff_forall_notMem.mpr (fun _ ⟨_, h, _⟩ => h)
  · simp only [agentProgram, pin, ent, Segment.ofStmts, foot]
    exact Set.eq_empty_iff_forall_notMem.mpr (fun _ ⟨_, h, _⟩ => h)
  · simp [agentProgram, pin]

/-- **Per-CTA path on the distributed state.** Take a two-rank distributed state whose
view of CTA `q` is an entry state with the tier-A inputs, under `FitsCapacity` and a round
count below `2^64`. The CTA's signed program runs its staging segment on that state and
issues the first event alone. Then a register-only walk from the staged block state
emits the rest of the projection's CTA plan (without the quiet) and reaches `finished`.
`free_step` runs each of those cuts on any later state whose view agrees with the walk
outside memory, and `finished_step` ends the program. -/
theorem view_path (c : Bool) (q : Route 2) (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom c bank roundCount count).FitsCapacity) (bound : roundCount < 2^64) (b : BlockState)
    (σ : DistState) (ranks : σ.numRanks = 2)
    (view : σ.view (agentOf q) =
      entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b) :
    ∃ e k1 S1 evs S,
      ((agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start).run σ =
        some (σ.setView (agentOf q) S1) ∧
      (agentProgram (WholeLaunch.args q)).next (WholeLaunch.body c 2).start σ =
        .emitGroup (e.emission (agentOf q)) [] (fun _ => k1) ∧
      k1.returned = none ∧
      walkTo (WholeLaunch.args q) Bool.true ((if c then 5 else 6) + 2) k1 S1 = some (evs, finished c, S) ∧
      (e :: evs).map (·.emission (Delivered.owner q)) = (geom c bank roundCount count).ctaCode q := by
  obtain ⟨evs, S, run, plan, -⟩ := source_plan c q bank roundCount count fits bound b
  rw [← view] at run
  unfold walkSrc at run
  obtain ⟨⟨es1, k1, S1⟩, first, rest⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨⟨es2, k2, s2⟩, more, out⟩ := Option.map_eq_some_iff.mp rest
  obtain ⟨-, g, -, -, -, -, -, -, single, -, -⟩ := walk_one first
  subst single
  simp only [Prod.mk.injEq] at out
  obtain ⟨hes, rfl, rfl⟩ := out
  obtain ⟨runs, next, ret⟩ := cut_lift ranks rfl first
  refine ⟨g.head, k1, S1, es2, s2, runs, next, ret, more, ?_⟩
  rw [← plan, ← hes]; rfl

/-! ### The launch's CTA program around the cursor

`WholeLaunch.ctaProgram` runs the cursor's segments unchanged, inserts the b1 quiet after
a fence-release event, and issues the B3(b) exit release when the cursor finishes. -/

open private isFence idle from bench.dist.tutorials.T04.Proofs.WholeLaunch

/-- An event is the fence release after which the launch inserts the b1 quiet. -/
def fenceRelease (x : Emission) : Bool :=
  match x.event with
  | .fence (.shmem .release) => Bool.true
  | _ => Bool.false

/-- At a source point, the launch's CTA program runs the cursor's segment. -/
theorem cta_segment (c : Bool) (q : Route 2) (k : Cursor) {wq : Bool} :
    (WholeLaunch.ctaProgram c q wq).segment (.src k) = (agentProgram (WholeLaunch.args q)).segment k := rfl

/-- At a source point, a single event of the cursor is issued unchanged; after a fence
release the program continues at the quiet, otherwise at the next source point. -/
theorem cta_emit {c wq : Bool} {q : Route 2} {k k' : Cursor} {h : Emission} {σ : DistState}
    (next : (agentProgram (WholeLaunch.args q)).next k σ = .emitGroup h [] (fun _ => k')) :
    (WholeLaunch.ctaProgram c q wq).next (.src k) σ =
      .emitGroup h [] (if wq && fenceRelease h then fun _ => .quiet k' else fun _ => .src k') := by
  have same : isFence h = fenceRelease h := rfl
  simp only [WholeLaunch.ctaProgram, next, List.isEmpty_nil, Bool.and_true, same]
  cases wq <;> cases fenceRelease h <;> rfl

/-- When the cursor finishes, the program issues the B3(b) exit release and then ends. -/
theorem cta_finish {c wq : Bool} {q : Route 2} {k : Cursor} {σ : DistState}
    (next : (agentProgram (WholeLaunch.args q)).next k σ = .finish) :
    (WholeLaunch.ctaProgram c q wq).next (.src k) σ =
      .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => .done) := by
  simp only [WholeLaunch.ctaProgram, next]

/-- At the quiet point, the program issues the CTA-collective b1 quiet and resumes the
cursor. -/
theorem cta_quiet (c : Bool) (q : Route 2) (k : Cursor) (σ : DistState) {wq : Bool} :
    (WholeLaunch.ctaProgram c q wq).next (.quiet k) σ =
      .emitGroup (WholeLaunch.quietWait c q) [] (fun _ => .src k) := rfl

/-- After the exit release, the program ends. -/
theorem cta_done (c : Bool) (q : Route 2) (σ : DistState) {wq : Bool} :
    (WholeLaunch.ctaProgram c q wq).next .done σ = .finish := rfl

/-- Away from source points, the program's segments are idle: they run nothing and have
empty footprints. -/
theorem cta_idle (c : Bool) (q : Route 2) (σ : DistState) (k : Cursor) {wq : Bool} :
    ((WholeLaunch.ctaProgram c q wq).segment (.quiet k)).run σ = some σ ∧
    ((WholeLaunch.ctaProgram c q wq).segment (.quiet k)).reads σ = ∅ ∧
    ((WholeLaunch.ctaProgram c q wq).segment (.quiet k)).writes σ = ∅ ∧
    ((WholeLaunch.ctaProgram c q wq).segment .done).run σ = some σ ∧
    ((WholeLaunch.ctaProgram c q wq).segment .done).reads σ = ∅ ∧
    ((WholeLaunch.ctaProgram c q wq).segment .done).writes σ = ∅ :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The events the launch's CTA program issues for a cursor's event sequence: each event,
the b1 quiet after the fence release (when `wq`), then the exit release. -/
def wholeIssue (wq c : Bool) (q : Route 2) (evs : List Emission) : List Emission :=
  evs.flatMap (fun x => if wq && fenceRelease x then [x, WholeLaunch.quietWait c q] else [x]) ++
    [HostReturnGrid.ctaExit q]

/-- **The launch's CTA plan.** Around the projection's CTA plan without the quiet, the
launch's CTA program issues exactly `HostReturnGrid.ctaCode` at the same geometry and the same
`withQuiet`, except that the b1 quiet is the CTA-collective `WholeLaunch.quietWait`. That quiet
has the same event as the projection's thread-0 quiet; only its actor differs. -/
theorem whole_issue (wq c : Bool) (q : Route 2) (bank roundCount : Nat) (count : Nat → Nat → Nat) :
    let p : GridCompleted.Params := { geom c bank roundCount count with withQuiet := wq }
    wholeIssue wq c q ((geom c bank roundCount count).ctaCode q) =
      [GridCompleted.Params.arrive q, GridCompleted.Params.atPhase q 1,
        GridCompleted.Params.issue q (p.dataTx q)] ++
      (if c then [] else [GridCompleted.Params.issue q (p.headerTx q)]) ++
      [GridCompleted.Params.fence q] ++ (if wq then [WholeLaunch.quietWait c q] else []) ++
      [GridCompleted.Params.arrive q,
        GridCompleted.Params.atPhase q 2, p.notify q, p.waitFor q, HostReturnGrid.ctaExit q] ∧
    HostReturnGrid.ctaCode p q =
      [GridCompleted.Params.arrive q, GridCompleted.Params.atPhase q 1,
        GridCompleted.Params.issue q (p.dataTx q)] ++
      (if c then [] else [GridCompleted.Params.issue q (p.headerTx q)]) ++
      [GridCompleted.Params.fence q] ++ (if wq then [p.quietWait q] else []) ++
      [GridCompleted.Params.arrive q,
        GridCompleted.Params.atPhase q 2, p.notify q, p.waitFor q, HostReturnGrid.ctaExit q] ∧
    (WholeLaunch.quietWait c q).event = (p.quietWait q).event := by
  cases c <;> cases wq <;> exact ⟨rfl, rfl, rfl⟩

end

#axiomsClean cut_lift
#axiomsClean cut_foot
#axiomsClean free_frame
#axiomsClean free_step
#axiomsClean finished_step
#axiomsClean view_path
#print_trust_assumptions view_path
#axiomsClean cta_segment
#axiomsClean cta_emit
#axiomsClean cta_finish
#axiomsClean cta_quiet
#axiomsClean cta_done
#axiomsClean cta_idle
#axiomsClean whole_issue

end VeriTile.Bench.T04.WholeView
