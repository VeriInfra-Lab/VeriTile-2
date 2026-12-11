-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,573-619
-- Licence: MIT
-- Changes: the stage guards and cursors of the launched producers, consumer CTAs and lanes along every run
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerSound

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 1: the
run invariants of `A2AConsumerSound.launch`.

- `ginv_run`: on every reachable configuration, every launched agent that is ready at
  stage `p` satisfies its stage invariant `Inv` (which implies the stage guard,
  `inv_guard`), and every waiting agent satisfies the invariant of each stage it can
  resume to. The one exception is a producer that resumed to `stuck`, which happens
  only when its counter RMW read a value other than 0 or 1; the counter invariant that
  excludes it is the next step.
- `prod_link`, with `lane_prepare` and `cta_resume`: under its invariant, the stage a
  group resumes to is the compiled cursor the group resumes to (`base.next` agrees with
  `cursorOf ∘ cont`), for every read result that does not stop the producer.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private bumpMem from VeriTile.Dist.Exec
open private view_setView_of_enter from bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer
noncomputable section

/-! ### A segment's view is the state of its cut -/

theorem enter_of_prepare {args : LaunchArgs} {pc : Cursor} {s : BlockState} {cut : CutResult}
    (h : pc.prepare args s = some cut) : ∃ e, pc.enter s = some e := by
  unfold Cursor.prepare at h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨e, he, _⟩ := Option.bind_eq_some_iff.mp h
  exact ⟨e, he⟩

/-- After a segment of `agentProgramLocal`, the agent's view is the state its cut evaluated. -/
theorem run_view {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor}
    {σ σ' : DistState} (h : ((agentProgramLocal args).segment pc).run σ = some σ') :
    ∃ cut, pc.prepare args (σ.view args.agent) = some cut ∧ σ'.view args.agent = cut.evaluated.state := by
  simp only [agentProgramLocal] at h
  rcases hc : prepareLocal args pc σ with _ | cut
  · simp [hc] at h
  have hp : pc.prepare args (σ.view args.agent) = some cut := by
    simpa [prepareLocal, ha] using hc
  obtain ⟨e, he⟩ := enter_of_prepare hp
  simp only [hc, enterDist_of_enter he] at h
  change (Segment.ofStmts args.agent cut.evaluated.code).run (σ.setView args.agent e) = some σ' at h
  have hv : (σ.setView args.agent e).view args.agent = e := by
    exact view_setView_of_enter ha σ he
  have hrun : stepStmts cut.evaluated.code ((σ.setView args.agent e).view args.agent) = some cut.evaluated.state := by
    rw [hv]; exact Cursor.prepare_code_runs hp he
  rw [Segment.ofStmts_run_view, hrun] at h
  simp only [Option.map_some, Option.some.injEq] at h
  subst h
  exact ⟨cut, hp, DistState.view_setView_after_stepStmts ha _ _ hrun⟩

/-! ### Kernel-checked facts of the lanes and producers on any memory -/

/-- Lane `t` of rank `r` after group `i`: the registers of `laneState (i + 1)`, and the
memory it ran on (a lane's segments write no cell). -/
@[irreducible] def LaneRegs (r t i : Nat) (m : RegionName → Nat → MemCell) : Prop :=
  stateOf ((laneCursor r t i).prepare (laneArgs r t) { laneState r t i with mem := m }) =
    { laneState r t (i + 1) with mem := m }

theorem laneRegs_0_0_0 (m : RegionName → Nat → MemCell) : LaneRegs 0 0 0 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_0_1 (m : RegionName → Nat → MemCell) : LaneRegs 0 0 1 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_0_2 (m : RegionName → Nat → MemCell) : LaneRegs 0 0 2 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_0_3 (m : RegionName → Nat → MemCell) : LaneRegs 0 0 3 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_0_4 (m : RegionName → Nat → MemCell) : LaneRegs 0 0 4 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_0_5 (m : RegionName → Nat → MemCell) : LaneRegs 0 0 5 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_1_0 (m : RegionName → Nat → MemCell) : LaneRegs 0 1 0 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_1_1 (m : RegionName → Nat → MemCell) : LaneRegs 0 1 1 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_1_2 (m : RegionName → Nat → MemCell) : LaneRegs 0 1 2 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_1_3 (m : RegionName → Nat → MemCell) : LaneRegs 0 1 3 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_1_4 (m : RegionName → Nat → MemCell) : LaneRegs 0 1 4 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_0_1_5 (m : RegionName → Nat → MemCell) : LaneRegs 0 1 5 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_0_0 (m : RegionName → Nat → MemCell) : LaneRegs 1 0 0 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_0_1 (m : RegionName → Nat → MemCell) : LaneRegs 1 0 1 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_0_2 (m : RegionName → Nat → MemCell) : LaneRegs 1 0 2 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_0_3 (m : RegionName → Nat → MemCell) : LaneRegs 1 0 3 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_0_4 (m : RegionName → Nat → MemCell) : LaneRegs 1 0 4 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_0_5 (m : RegionName → Nat → MemCell) : LaneRegs 1 0 5 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_1_0 (m : RegionName → Nat → MemCell) : LaneRegs 1 1 0 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_1_1 (m : RegionName → Nat → MemCell) : LaneRegs 1 1 1 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_1_2 (m : RegionName → Nat → MemCell) : LaneRegs 1 1 2 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_1_3 (m : RegionName → Nat → MemCell) : LaneRegs 1 1 3 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_1_4 (m : RegionName → Nat → MemCell) : LaneRegs 1 1 4 m := by
  unfold LaneRegs; kernel_rfl

theorem laneRegs_1_1_5 (m : RegionName → Nat → MemCell) : LaneRegs 1 1 5 m := by
  unfold LaneRegs; kernel_rfl

theorem lane_regs (r t : Fin 2) (i : Fin 6) (m : RegionName → Nat → MemCell) : LaneRegs r t i m := by
  fin_cases r <;> fin_cases t <;> fin_cases i
  exacts [laneRegs_0_0_0 m, laneRegs_0_0_1 m, laneRegs_0_0_2 m, laneRegs_0_0_3 m, laneRegs_0_0_4 m, laneRegs_0_0_5 m, laneRegs_0_1_0 m, laneRegs_0_1_1 m, laneRegs_0_1_2 m, laneRegs_0_1_3 m, laneRegs_0_1_4 m, laneRegs_0_1_5 m, laneRegs_1_0_0 m, laneRegs_1_0_1 m, laneRegs_1_0_2 m, laneRegs_1_0_3 m, laneRegs_1_0_4 m, laneRegs_1_0_5 m, laneRegs_1_1_0 m, laneRegs_1_1_1 m, laneRegs_1_1_2 m, laneRegs_1_1_3 m, laneRegs_1_1_4 m, laneRegs_1_1_5 m]

/-- The last lane segment (after the handoff exit) writes no cell either. -/
@[irreducible] def LaneEnd (r t : Nat) (m : RegionName → Nat → MemCell) : Prop :=
  (stateOf ((laneCursor r t 6).prepare (laneArgs r t) { laneState r t 6 with mem := m })).mem = m

theorem laneEnd_0_0 (m : RegionName → Nat → MemCell) : LaneEnd 0 0 m := by unfold LaneEnd; kernel_rfl
theorem laneEnd_0_1 (m : RegionName → Nat → MemCell) : LaneEnd 0 1 m := by unfold LaneEnd; kernel_rfl
theorem laneEnd_1_0 (m : RegionName → Nat → MemCell) : LaneEnd 1 0 m := by unfold LaneEnd; kernel_rfl
theorem laneEnd_1_1 (m : RegionName → Nat → MemCell) : LaneEnd 1 1 m := by unfold LaneEnd; kernel_rfl

theorem lane_end (r t : Fin 2) (m : RegionName → Nat → MemCell) :
    (stateOf ((laneCursor r t 6).prepare (laneArgs r t) { laneState r t 6 with mem := m })).mem = m := by
  have h : LaneEnd r t m := by
    fin_cases r <;> fin_cases t
    exacts [laneEnd_0_0 m, laneEnd_0_1 m, laneEnd_1_0 m, laneEnd_1_1 m]
  unfold LaneEnd at h; exact h

/-- A block state is itself with its own memory (stated so that no register is computed). -/
theorem with_mem_self (x : BlockState) : x = { x with mem := x.mem } := rfl

/-- Cut A's state is the view cut B expects, with its own memory. -/
theorem sA_mix (r : Nat) (m : RegionName → Nat → MemCell) : sA r m = mixA r m (sA r m).mem := by
  unfold mixA; exact with_mem_self _

theorem state_of_prepare {x : Option CutResult} {cut : CutResult} (h : x = some cut) :
    cut.evaluated.state = stateOf x := by rw [h]; rfl

/-- The state of a cut read off the cut (generic, so that no cut is computed). -/
theorem state_of_some {c : CutResult} {x : BlockState} {code : List Stmt} {n : Option (SiteGroup × Cursor)}
    (h : some c = some ⟨⟨x, code⟩, n⟩) : c.evaluated.state = x := by
  cases h; rfl

/-- The state of a cut read off a `map` of it (generic, so that no cut is computed). -/
theorem state_of_map {cut : CutResult} {x : BlockState} {y : Option (SiteGroup × Cursor)}
    (h : (some cut).map (fun c => (c.evaluated.state, c.next)) = some (x, y)) : cut.evaluated.state = x :=
  congrArg Prod.fst (Option.some.inj h)

/-! ### The stage invariants -/

/-- The view after cut B (the grid-barrier arrival), up to its memory. -/
def arrView (r : Nat) (m₀ m₁ m : RegionName → Nat → MemCell) : BlockState :=
  { gArr r (mixA r m₀ m₁) with mem := m }

theorem gArr_view (r : Nat) (m₀ m₁ : RegionName → Nat → MemCell) :
    gArr r (mixA r m₀ m₁) = arrView r m₀ m₁ (gArr r (mixA r m₀ m₁)).mem := by
  unfold arrView
  generalize gArr r (mixA r m₀ m₁) = G
  rfl

/-- The consumer CTA's invariant: its guard, and after the grid-barrier arrival the
registers of cut B (the guard there is `True`). -/
def ctaInv (r : Nat) : CPC → BlockState → Prop
  | .start => fun b => b = ctaInit r b.mem
  | .afterReady => fun b => ∃ m₀, b = mixA r m₀ b.mem
  | .afterArrive => fun b => ∃ m₀ m₁, b = arrView r m₀ m₁ b.mem
  | .afterGridWait => fun b => ∃ m₀ m₁, b = arrView r m₀ m₁ b.mem
  | _ => fun _ => True

/-! The consumer CTA's invariants at its cut states, stated on opaque states so that
no cut is computed. -/

theorem inv_afterReady (r : Nat) (m : RegionName → Nat → MemCell) : ctaInv r .afterReady (sA r m) :=
  ⟨m, sA_mix r m⟩

theorem inv_afterArrive (r : Nat) (m₀ m₁ : RegionName → Nat → MemCell) :
    ctaInv r .afterArrive (gArr r (mixA r m₀ m₁)) :=
  ⟨m₀, m₁, gArr_view r m₀ m₁⟩

theorem inv_afterGridWait (r : Nat) (b : BlockState) (h : ctaInv r .afterArrive b) : ctaInv r .afterGridWait b := h

def Inv (keep : Bool) : Who → PC → BlockState → Prop
  | .cta r, .cta s, b => ctaInv r s b
  | .lane r t, .lane i, b => laneGuard r t i b
  | .prod r j, .prod s, b => prodGuard keep r j s b
  | _, _, _ => False

theorem inv_memFree (keep : Bool) (x : Who) (p : PC) : MemFree (Inv keep x p) := by
  intro b m g
  cases x <;> cases p <;> try exact g.elim
  case cta.cta r s =>
    cases s
    · exact with_mem_of_eq (F := consumerRegs r) m g
    · obtain ⟨m₀, g⟩ := g; exact ⟨m₀, with_mem_of_eq (F := sA r m₀) m g⟩
    · obtain ⟨m₀, m₁, g⟩ := g; exact ⟨m₀, m₁, with_mem_of_eq m g⟩
    · obtain ⟨m₀, m₁, g⟩ := g; exact ⟨m₀, m₁, with_mem_of_eq m g⟩
    all_goals trivial
  case lane.lane r t i => exact laneGuard_memFree r t i b m g
  case prod.prod r j s => exact prodGuard_memFree keep r j s b m g

theorem inv_guard {keep : Bool} {x : Who} {p : PC} {b : BlockState} (g : Inv keep x p b) :
    (stagesOf keep x).guard p b := by
  cases x <;> cases p <;> try exact g.elim
  case cta.cta r s =>
    refine ⟨s, rfl, ?_⟩
    cases s <;> first | exact g | trivial
  case lane.lane r t i => exact ⟨i, rfl, g⟩
  case prod.prod r j s => exact g

/-! ### One segment of an agent keeps its invariant for the next stage -/

theorem lane_lt {r t i : Nat} (h : (laneGroup r t i).isSome) : i < 6 := by
  by_contra hlt
  have : (k11Groups r t)[i]? = none := List.getElem?_eq_none (by simp [k11Groups]; omega)
  simp [laneGroup, this] at h

/-- After the segment of stage `p`, the agent satisfies the invariant of every stage
its group can resume to, except `stuck`. -/
theorem inv_next (keep : Bool) (x : Who) (p : PC) {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ')
    (hg : (grpOf keep x p).isSome) (vs : List (Option MemCell))
    (hs : (stagesOf keep x).cont p vs ≠ .prod .stuck) :
    Inv keep x ((stagesOf keep x).cont p vs) (σ'.view x.agent) := by
  have hb : ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ = some σ' := by
    have hgd := inv_guard hI
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    rw [← hag] at hgd
    simpa [Stages.program, hgd] using hrun
  cases x <;> cases p <;> try exact hI.elim
  case cta.cta r s =>
    obtain ⟨cut, hp, hv⟩ := run_view (args := runArgs r) (c := ⟨r, [0]⟩) rfl hb
    change (cpcCursor r s).prepare (runArgs r) (σ.view (ctaAgent r)) = some cut at hp
    change σ'.view (ctaAgent r) = _ at hv
    change ctaInv r (cpcCont s vs) (σ'.view (ctaAgent r))
    change ctaInv r s (σ.view (ctaAgent r)) at hI
    generalize σ.view (ctaAgent r) = b at hI hp
    rw [hv]
    cases s with
    | start =>
      rw [hI] at hp
      simp only [cpcCursor] at hp
      rw [state_of_some (hp.symm.trans (cta_cuts r b.mem b.mem b.mem).1)]
      exact inv_afterReady r b.mem
    | afterReady =>
      obtain ⟨m₀, hI⟩ := hI
      rw [hI] at hp
      simp only [cpcCursor] at hp
      have h := (cta_cuts r m₀ b.mem b.mem).2.1
      rw [hp] at h
      rw [state_of_map h]
      exact inv_afterArrive r m₀ b.mem
    | afterArrive =>
      simp only [cpcCursor] at hp
      rw [state_of_some (hp.symm.trans ((cta_cuts r b.mem b.mem b.mem).2.2.1 b))]
      exact inv_afterGridWait r b hI
    | afterGridWait => trivial
    | afterEntry => trivial
    | done => simp [grpOf, PC.cta?, cpcGroup] at hg
  case lane.lane r t i =>
    have hi := lane_lt (by simpa [grpOf, PC.lane?] using hg)
    obtain ⟨cut, hp, hv⟩ := run_view (args := laneArgs r t) (c := ⟨r, [0]⟩) rfl hb
    change (laneCursor r t i).prepare (laneArgs r t) (σ.view (laneAgent r t)) = some cut at hp
    change σ'.view (laneAgent r t) = _ at hv
    change laneGuard r t (i + 1) (σ'.view (laneAgent r t))
    obtain ⟨_, hI⟩ := hI
    change σ.view (laneAgent r t) = _ at hI
    rw [hI] at hp
    have h := lane_regs r t ⟨i, hi⟩ (σ.view (laneAgent r t)).mem
    unfold LaneRegs at h
    have e : cut.evaluated.state = { laneState r t (i + 1) with mem := (σ.view (laneAgent r t)).mem } :=
      (state_of_prepare hp).trans h
    rw [hv]
    exact ⟨by omega, by rw [e]⟩
  case prod.prod r j s =>
    obtain ⟨cut, hp, hv⟩ := run_view (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hb
    change (prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j)) = some cut at hp
    change σ'.view (prodAgent r j) = _ at hv
    change prodGuard keep r j (prodCont s vs) (σ'.view (prodAgent r j))
    change prodGuard keep r j s (σ.view (prodAgent r j)) at hI
    have hs' : prodCont s vs ≠ .stuck := fun h => hs (by simp [stagesOf, prodPC, localStages, h])
    generalize σ.view (prodAgent r j) = b at hI hp
    rw [hv]
    have G := prod_groups keep r j
    cases s with
    | start =>
      change b = _ at hI
      have hc : prodCont .start vs = .rmw Bool.false ∨ prodCont .start vs = .rmw Bool.true := by
        by_cases h0 : vs = [some (lastVal Bool.false)]
        · exact .inl (by simp [prodCont, h0])
        by_cases h1 : vs = [some (lastVal Bool.true)]
        · exact .inr (by simp [prodCont, h1, lastVal_ne])
        exact (hs' (by simp [prodCont, h0, h1])).elim
      have e0 : st0 keep r j b.mem = cut.evaluated.state := by
        rw [state_of_prepare hp]; unfold st0; rw [← hI]; rfl
      rcases hc with hc | hc <;> rw [hc] <;> exact ⟨b.mem, by rw [e0]⟩
    | rmw last =>
      cases last
      · simp [grpOf, G.2.2.1] at hg
      · obtain ⟨m₀, hI⟩ := hI
        rw [hI] at hp
        have h := (prodFacts_all keep r j m₀ b.mem)
        unfold ProdFacts at h
        have h := h.2.2.1
        refine ⟨m₀, ?_⟩
        rw [state_of_prepare hp]
        exact h
    | ready => simp [grpOf, G.2.2.2.1] at hg
    | stuck => exact hI.elim

/-! ### The run invariant -/

/-- Every ready agent satisfies its stage invariant (or is a stopped producer), and every
waiting agent satisfies the invariant of each stage it can resume to, except `stuck`. -/
def GInv (keep : Bool) (s : Config PC) : Prop :=
  ∀ x : Who, match s.pc x.agent with
    | none => True
    | some (.ready p) => Inv keep x p (s.mem.view x.agent) ∨ p = .prod .stuck
    | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ vs, (stagesOf keep x).cont p vs ≠ .prod .stuck → Inv keep x ((stagesOf keep x).cont p vs) (s.mem.view x.agent)

/-- The clause of an agent survives a change of memory that keeps its registers. -/
theorem clause_sameLocal (keep : Bool) (x : Who) (c : Option (Cursor PC)) {σ τ : DistState}
    (h : DistState.SameLocal x.agent σ τ) :
    (match c with
      | none => True
      | some (.ready p) => Inv keep x p (σ.view x.agent) ∨ p = .prod .stuck
      | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
          ∀ vs, (stagesOf keep x).cont p vs ≠ .prod .stuck → Inv keep x ((stagesOf keep x).cont p vs) (σ.view x.agent)) →
    (match c with
      | none => True
      | some (.ready p) => Inv keep x p (τ.view x.agent) ∨ p = .prod .stuck
      | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
          ∀ vs, (stagesOf keep x).cont p vs ≠ .prod .stuck → Inv keep x ((stagesOf keep x).cont p vs) (τ.view x.agent)) := by
  rcases c with _ | _ | ⟨h', t', k'⟩
  · exact id
  · rintro (g | g)
    · exact .inl ((inv_memFree keep x _).sameLocal h g)
    · exact .inr g
  · rintro ⟨p, hg, hk, hI⟩
    exact ⟨p, hg, hk, fun vs hs => (inv_memFree keep x _).sameLocal h (hI vs hs)⟩

/-- A fired group only writes cells: every agent keeps its registers. -/
theorem fireGroup_sameLocal {l : Launch PC} {a : Agent} {m final : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs) (y : Agent)
    {G : BlockState → Prop} (hG : MemFree G) (h0 : G (m.mem.view y)) : G (final.mem.view y) := by
  induction g with
  | nil => exact h0
  | cons _ _ _ fire _ ih =>
    apply ih
    cases fire with
    | load => exact h0
    | store => exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
    | update => exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
    | fence => exact h0
    | wait => exact h0
    | bump a b old _ =>
      unfold bumpMem
      split
      · exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
      · exact h0
    | discardAdd => exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
    | initiate => exact h0

theorem ginv_init (keep : Bool) (w : CellWrites) (init : DistState)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) :
    GInv keep ((launch keep w).initial init) := by
  intro x
  simp only [Launch.initial, launch, who?_agent, Option.map_some]
  exact .inl (hstart x)

theorem ginv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (st : step (launch keep w) s ch u) : GInv keep u := by
  obtain ⟨_, hdom, hpend, _, _⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | rfl
      · exact hx
      · have ng : ¬ (stagesOf keep x).guard (.prod .stuck) (s.mem.view (stagesOf keep x).agent) := by
          cases x <;> simp [stagesOf, Stages.embed, PC.cta?, PC.lane?, prodPC, localStages, prodGuard]
        rw [launch_program, (Stages.Exact.not_guard ng).1] at success
        cases success
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    rw [launch_program] at success
    have hfp := ((stagesOf_good keep x).footprints p).confined _ _ success
    obtain ⟨B, hB⟩ := hfp.1
    intro y
    by_cases hyx : y = x
    · subst hyx
      dsimp only; rw [Function.update_self, hnx]
      cases hg : grpOf keep y p with
      | none => simp [fixedNext, Next.cursor]
      | some ht =>
        obtain ⟨h, t⟩ := ht
        simp only [fixedNext, Next.cursor]
        exact ⟨p, hg, rfl, fun vs hs => inv_next keep y p hI success (by simp [hg]) vs hs⟩
    · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
      dsimp only; rw [Function.update_of_ne hne]
      have hsl : DistState.SameLocal y.agent s.mem mem := by
        rw [hB]; exact DistState.sameLocal_setView_ne _
          (by rw [show ((stagesOf keep x).program.segment p).agent = x.agent from hag]; exact hne) B
      exact clause_sameLocal keep y _ hsl (hi y)
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    obtain ⟨p, _, rfl, hI⟩ := hx
    intro y
    by_cases hyx : y = x
    · subst hyx
      change match Function.update s.pc y.agent _ y.agent with
        | none => True
        | some (.ready p) => _ | some (.waiting h t k) => _
      rw [Function.update_self]
      by_cases hs : (stagesOf keep y).cont p vs = .prod .stuck
      · exact .inr hs
      · exact .inl (fireGroup_sameLocal events y.agent (inv_memFree keep y _) (hI vs hs))
    · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
      change match Function.update s.pc x.agent _ y.agent with
        | none => True
        | some (.ready p) => _ | some (.waiting h t k) => _
      rw [Function.update_of_ne hne]
      have hy := hi y
      revert hy
      rcases s.pc y.agent with _ | ⟨q⟩ | ⟨h', t', k'⟩
      · exact id
      · rintro (g | g)
        · exact .inl (fireGroup_sameLocal events y.agent (inv_memFree keep y _) g)
        · exact .inr g
      · rintro ⟨q, hg, hk, hq⟩
        exact ⟨q, hg, hk, fun vs hs => fireGroup_sameLocal events y.agent (inv_memFree keep y _) (hq vs hs)⟩
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-- The run invariant, from launch registers on which every agent starts in its invariant. -/
theorem ginv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : GInv keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → GInv keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ h => h
    | cons st _ ih => exact fun hu hg => ih (uinv_step hu st) (ginv_step hu hg st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)

/-- Every ready agent of a reachable configuration satisfies its stage guard, unless it
is a producer stopped by a counter read other than 0 or 1. -/
theorem guard_reachable {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (x : Who) {p : PC}
    (hp : f.pc x.agent = some (.ready p)) :
    (stagesOf keep x).guard p (f.mem.view x.agent) ∨ p = .prod .stuck := by
  have h := ginv_run hstart run x
  rw [hp] at h
  exact h.imp inv_guard id

#axiomsClean run_view
#axiomsClean inv_next
#axiomsClean ginv_run
#axiomsClean guard_reachable
#print_trust_assumptions guard_reachable

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
