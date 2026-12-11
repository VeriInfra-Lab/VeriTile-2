-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619
-- Licence: MIT
-- Changes: every unfinished reachable state of the launch has a step
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerWords

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 3
(`Completes`), third step: on every reachable state that is not complete, some agent
can step (`progress`).

- A ready agent runs its segment: the segment runs (its cut prepares), and it reads and
  writes only cells the agent may access, none in flight. A producer's GEMM store reads
  `gemm_out` of its own rank only (kernel-checked, `GemmFoot`).
- A waiting producer fires: its groups (the counter RMW, the ready store) do not wait.
- Otherwise the waits fire in this order: every CTA wait other than the exit wait (the
  ready word reads 1 once the producers finished, the grid counter reads 1 once the CTA
  arrived); a lane's first CAS (its own word reads 0 until it sets it), its `__syncthreads`
  arrival and its exit; a lane's entry wait (the CTA has entered); a lane's second CAS (the
  peer lane has set the word); the `__syncthreads` wait (both lanes arrived); the CTA's
  exit wait (both lanes left).
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerProgress
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerDRF VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerHist VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents VeriTile.Bench.MoeReduceRS.A2AConsumerWords
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private view_setView_of_enter from bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer
noncomputable section

def symmL : RegionName → Bool := (consumerArgs 0).symmetric

/-! ### No transfer is in flight -/

theorem not_inFlight_of_noInit {h : History}
    (hni : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨x, hx, heq⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro hev
    exact hni x hx ae.1 t (by rw [heq, ← hev])
  simp [Transfer.pending, hzero] at hpos

/-! ### A ready agent runs its segment -/

theorem local_run_some {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor} {σ : DistState}
    (hp : (pc.prepare args (σ.view args.agent)).isSome = Bool.true) :
    ∃ σ', ((agentProgramLocal args).segment pc).run σ = some σ' := by
  obtain ⟨cut, hp⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨e, he⟩ := enter_of_prepare hp
  have hc : prepareLocal args pc σ = some cut := by simpa [prepareLocal, ha] using hp
  have hrun : stepStmts cut.evaluated.code e = some cut.evaluated.state := Cursor.prepare_code_runs hp he
  refine ⟨(σ.setView args.agent e).setView args.agent cut.evaluated.state, ?_⟩
  simp only [agentProgramLocal]
  simp only [hc, enterDist_of_enter he]
  change (Segment.ofStmts args.agent cut.evaluated.code).run (σ.setView args.agent e) = _
  rw [Segment.ofStmts_run_view, view_setView_of_enter ha σ he, hrun]
  rfl

/-- Every stage, under its invariant, has a segment that runs. -/
theorem seg_run_some (keep : Bool) (x : Who) (p : PC) (σ : DistState) (hI : Inv keep x p (σ.view x.agent)) :
    ∃ σ', ((stagesOf keep x).program.segment p).run σ = some σ' := by
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  have hgd := inv_guard hI
  rw [← hag] at hgd
  have hrun : ((stagesOf keep x).program.segment p).run σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ := if_pos hgd
  rw [hrun]
  cases x with
  | cta r =>
    obtain ⟨s0, hs, g⟩ := hgd
    obtain ⟨cut, hc, -⟩ := cta_prepare r s0 _ g
    cases p with
    | cta s1 =>
      cases hs
      exact local_run_some (args := runArgs r) (c := ⟨r, [0]⟩) rfl (Option.isSome_iff_exists.mpr ⟨cut, hc⟩)
    | _ => cases hs
  | lane r t =>
    obtain ⟨i, hs, g⟩ := hgd
    obtain ⟨cut, hc, -⟩ := lane_prepare r t i _ g
    cases p with
    | lane i' =>
      cases hs
      exact local_run_some (args := laneArgs r t) (c := ⟨r, [0]⟩) rfl (Option.isSome_iff_exists.mpr ⟨cut, hc⟩)
    | _ => cases hs
  | prod r j =>
    cases p with
    | prod s0 => exact local_run_some (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl (prod_facts keep r j s0 _ hgd).1
    | _ => exact hgd.elim

/-- Every cell a segment of `agentProgramLocal` touches has an upstream spelling. -/
theorem local_visible (args : LaunchArgs) (pc : Cursor) (σ : DistState) (q : Addr)
    (hq : q ∈ ((agentProgramLocal args).segment pc).reads σ ∪ ((agentProgramLocal args).segment pc).writes σ) :
    ViewName.Visible args.agent q := by
  simp only [agentProgramLocal] at hq
  rcases h1 : prepareLocal args pc σ with _ | cut <;> rcases h2 : enterDist args pc σ with _ | start <;>
    simp only [h1, h2, Set.mem_union] at hq
  · simp at hq
  · simp at hq
  · simp at hq
  · simp only [Segment.ofStmts, Set.mem_setOf_eq] at hq
    rcases hq with ⟨q', -, rfl⟩ | ⟨q', -, rfl⟩ <;> exact ViewName.visible_address _ _ _

/-- The producer's GEMM store reads `gemm_out` of its own rank only. -/
@[irreducible] def GemmFoot (keep : Bool) (r j : Fin 2) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  ((prodCursor keep r j .start).prepare (prodArgs r j) (prodView keep r j m₀ m .start)).bind (fun cut =>
    ((prodCursor keep r j .start).enter (prodView keep r j m₀ m .start)).bind (fun s' =>
      (ftsL cut.evaluated.code s').map
        (chk (prodAgent r j) (fun p => decide (p.space = .global r)) (fun _ => Bool.true)))) =
    some Bool.true

theorem gemmFoot_false_0_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 0 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_false_0_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 0 1 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_false_1_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 1 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_false_1_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 1 1 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_true_0_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 0 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_true_0_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 0 1 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_true_1_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 1 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
theorem gemmFoot_true_1_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 1 1 m₀ m := by
  unfold GemmFoot; kernel_rfl

theorem gemm_read (keep : Bool) (r j : Fin 2) (σ : DistState)
    (hI : prodGuard keep r j .start (σ.view (prodAgent r j))) :
    ∀ q ∈ ((prodPC keep r j).base.segment ((prodPC keep r j).cursorOf (.prod .start))).reads σ,
      q.space = .global r := by
  obtain ⟨m₀, hv⟩ : ∃ m₀, σ.view (prodAgent r j) = prodView keep r j m₀ (σ.view (prodAgent r j)).mem .start :=
    ⟨(σ.view (prodAgent r j)).mem, hI⟩
  have hk : GemmFoot keep r j m₀ (σ.view (prodAgent r j)).mem := by
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [gemmFoot_false_0_0 _ _, gemmFoot_false_0_1 _ _, gemmFoot_false_1_0 _ _, gemmFoot_false_1_1 _ _,
      gemmFoot_true_0_0 _ _, gemmFoot_true_0_1 _ _, gemmFoot_true_1_0 _ _, gemmFoot_true_1_1 _ _]
  unfold GemmFoot at hk
  rw [← hv] at hk
  obtain ⟨cut, hc, hk⟩ := Option.bind_eq_some_iff.mp hk
  obtain ⟨s', he, hk⟩ := Option.bind_eq_some_iff.mp hk
  obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp hk
  obtain ⟨start, hd, hsv⟩ := enterDist_entered (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl he
  intro q hq
  have := (seg_chk (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hc hd (by rw [hsv]; exact hF) hk).1 q hq
  simpa using this

theorem accAt_of {a : Agent} {q : Addr} (hv : ViewName.Visible a q)
    (h : ∀ r', q.space = .global r' → r' = a.rankOf ∨ symmL q.region = Bool.true) : AccessibleAt symmL a q := by
  refine ⟨(ViewName.visible_iff_accessible a q).1 hv, ?_⟩
  rcases q with ⟨sp, n, i⟩
  cases sp with
  | global r' => exact h r' rfl
  | _ => trivial

/-- A segment of a stage, run under its invariant, touches only cells its agent may
access. -/
theorem seg_access (keep : Bool) (w : CellWrites) (x : Who) (p : PC) (s : Config PC)
    (hI : Inv keep x p (s.mem.view x.agent)) (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∀ q, q ∈ (((launch keep w).program x.agent).segment p).reads s.mem ∪
        (((launch keep w).program x.agent).segment p).writes s.mem →
      AccessibleAt (launch keep w).symm x.agent q ∧ ¬ InFlight s.trace q := by
  intro q hq
  refine ⟨?_, not_inFlight_of_noInit hni q⟩
  rw [launch_program] at hq
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  have hgd := inv_guard hI
  rw [← hag] at hgd
  have hR : ((stagesOf keep x).program.segment p).reads s.mem =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).reads s.mem := if_pos hgd
  have hW : ((stagesOf keep x).program.segment p).writes s.mem =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).writes s.mem := if_pos hgd
  have hF := seg_foot keep x p s.mem hI
  have hq' := hq
  rw [hR, hW] at hq'
  have hv : ViewName.Visible x.agent q := by
    cases x with
    | cta r => exact local_visible (runArgs r) _ _ q hq'
    | lane r t => exact local_visible (laneArgs r t) _ _ q hq'
    | prod r j => exact local_visible (prodArgs r j) _ _ q hq'
  refine accAt_of hv (fun r' hsp => ?_)
  rcases Set.mem_union _ _ _ |>.mp hq with hr | hw
  · have hf := hF.1 q hr
    cases x with
    | cta r =>
      cases p with
      | cta s0 =>
        cases s0 <;> simp only [footR] at hf <;> try cases hf
        simp only [ctaR, Bool.and_eq_true, decide_eq_true_eq] at hf
        rw [hf.1] at hsp; cases hsp; exact .inl rfl
      | _ => cases hf
    | lane r t => cases hf
    | prod r j =>
      cases p with
      | prod s0 =>
        cases s0 with
        | start =>
          rw [hR] at hr
          rw [gemm_read keep r j s.mem hI q hr] at hsp; cases hsp; exact .inl rfl
        | _ => cases hf
      | _ => cases hf
  · have hf := hF.2 q hw
    cases x with
    | cta r =>
      cases p with
      | cta s0 =>
        cases s0 <;> simp only [footW] at hf <;> try cases hf
        simp only [ctaW, Bool.and_eq_true, decide_eq_true_eq] at hf
        right; simp [symmL, consumerArgs, hf.1]
      | _ => cases hf
    | lane r t => cases hf
    | prod r j =>
      cases p with
      | prod s0 =>
        cases s0 with
        | start =>
          simp only [footW, prodW, Bool.and_eq_true, decide_eq_true_eq] at hf
          rw [hf.1.1] at hsp; cases hsp; exact .inl rfl
        | ready =>
          simp only [footW, resetW, decide_eq_true_eq] at hf
          subst hf; cases hsp; exact .inl rfl
        | _ => cases hf
      | _ => cases hf

/-- **A ready agent steps.** -/
theorem seg_step {keep : Bool} {w : CellWrites} {s : Config PC} (hg : GInv keep s) (hc : CInv keep s)
    (hw : WInv keep w s) {x : Who} {p : PC} (atPC : s.pc x.agent = some (.ready p)) :
    ∃ u, step (launch keep w) s (.agent x.agent) u := by
  have hx := hg x
  rw [atPC] at hx
  have hI : Inv keep x p (s.mem.view x.agent) := by
    rcases hx with hx | rfl
    · exact hx
    · exact (hc.2.2 x atPC).elim
  obtain ⟨σ', hrun⟩ := seg_run_some keep x p s.mem hI
  exact ⟨_, step.segment atPC rfl (by rw [launch_program]; cases x <;> rfl)
    (seg_access keep w x p s hI hw.noInit) (by rw [launch_program]; exact hrun)⟩

/-! ### A waiting agent fires its group -/

def accE (e : Emission) : Bool := e.event.accesses.all (fun y => decide (AccessibleAt symmL e.actor y.2.1))

theorem accE_spec {e : Emission} (h : accE e = Bool.true) : e.event.AccessibleBy symmL e.actor := by
  intro k p m hm
  have := List.all_eq_true.mp h _ hm
  simpa using this

theorem acc_cta (s : CPC) : ∀ r : Fin 2, grpAll accE (cpcGroup r s) = Bool.true := by
  cases s <;> decide

theorem acc_lane : ∀ r t : Fin 2, ∀ i : Fin 6, grpAll accE (laneGroup r t i) = Bool.true := by
  decide

theorem acc_rmw : ∀ r j : Fin 2, accE ⟨prodAgent r j, rmwEvent r, .noValue⟩ = Bool.true := by decide
theorem acc_rdy : ∀ k : Bool, ∀ r j : Fin 2, accE ⟨prodAgent r j, readyEvent k r, .noValue⟩ = Bool.true := by
  decide

/-- Every event of every group is accessible to its actor. -/
theorem grp_acc (keep : Bool) (x : Who) (p : PC) {h : Emission} {t : List Emission}
    (hg : grpOf keep x p = some (h, t)) : ∀ e ∈ h :: t, e.event.AccessibleBy symmL e.actor := by
  intro e he
  apply accE_spec
  have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
  cases x with
  | cta r =>
    obtain ⟨s0, rfl⟩ := cta_stage hs
    exact grpAll_mem hg (acc_cta s0 r) e he
  | lane r t' =>
    obtain ⟨i, rfl, hi⟩ := lane_stage hs
    exact grpAll_mem hg (acc_lane r t' ⟨i, hi⟩) e he
  | prod r j =>
    obtain ⟨s0, rfl⟩ := prod_stage' hs
    have G := prod_groups keep r j
    cases s0 with
    | start =>
      obtain ⟨f, hf, -⟩ := rmw_group keep r j
      rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      simp only [List.mem_singleton] at he; subst he
      exact acc_rmw r j
    | rmw last =>
      cases last
      · simp [grpOf, G.2.2.1] at hs
      · obtain ⟨v, hv, -⟩ := rdy_group keep r j
        rw [hv] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        exact acc_rdy keep r j
    | ready => simp [grpOf, G.2.2.2.1] at hs
    | stuck => simp [grpOf, G.2.2.2.2] at hs

theorem noFence {m : Machine} (hp : m.pending = []) (x : Emission) : ¬ PendingFence m x := by
  simp [PendingFence, PendingArrival, hp]

/-- A waiting agent whose group fires steps. -/
theorem fire_step {keep : Bool} {w : CellWrites} {s : Config PC} {x : Who} {p : PC} {h : Emission}
    {t : List Emission} (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)))
    (hg : grpOf keep x p = some (h, t)) {final : Machine} {vs : List (Option MemCell)}
    (events : FireGroup (launch keep w) x.agent s.toMachine (h :: t) final vs) :
    ∃ u, step (launch keep w) s (.agent x.agent) u :=
  ⟨_, step.fire atPC (fun e he => by rw [(groupOf_ok keep x p hg []).actor e he]; exact within_refl _) events⟩

theorem fg_single {l : Launch PC} {a : Agent} {m : Machine} {e : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option MemCell} (acc : e.event.AccessibleBy l.symm e.actor)
    (hp : m.pending = []) (hni : ∀ o ∈ m.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (fire : Fire l m e mem pend v) : ∃ final vs, FireGroup l a m [e] final vs :=
  ⟨_, _, .cons acc (fun _ q _ _ => not_inFlight_of_noInit hni q) (noFence hp e) fire (.nil _)⟩

theorem fg_pair {l : Launch PC} {a : Agent} {m : Machine} {e₁ e₂ : Emission} {mem : DistState}
    {pend : List Outstanding} {v₁ v₂ : Option MemCell}
    (acc₁ : e₁.event.AccessibleBy l.symm e₁.actor) (acc₂ : e₂.event.AccessibleBy l.symm e₂.actor)
    (hp : m.pending = []) (hni : ∀ o ∈ m.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (ni₁ : ∀ t, e₁.event ≠ .initiate t)
    (f₁ : Fire l m e₁ m.mem m.pending v₁)
    (f₂ : Fire l ⟨m.mem, m.history ++ [.issued a e₁], m.pending⟩ e₂ mem pend v₂) :
    ∃ final vs, FireGroup l a m [e₁, e₂] final vs := by
  have hni' : ∀ o ∈ m.history ++ [.issued a e₁], ∀ a' t, o.event? ≠ some (a', .initiate t) := by
    intro o ho a' t
    rcases List.mem_append.mp ho with ho | ho
    · exact hni o ho a' t
    · rw [List.mem_singleton.mp ho]
      simp only [Occurrence.event?, ne_eq, Option.some.injEq, Prod.mk.injEq, not_and]
      exact fun _ => ni₁ t
  exact ⟨_, _, .cons acc₁ (fun _ q _ _ => not_inFlight_of_noInit hni q) (noFence hp e₁) f₁
    (.cons acc₂ (fun _ q _ _ => not_inFlight_of_noInit hni' q) (noFence (m := ⟨m.mem, m.history ++ [.issued a e₁], m.pending⟩) hp e₂) f₂ (.nil _))⟩

/-! ### Which agents can fire -/

/-- Agent `x` waits on the group of its stage `p`. -/
def Wt (keep : Bool) (s : Config PC) (x : Who) (p : PC) : Prop :=
  ∃ h t, s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)) ∧ grpOf keep x p = some (h, t)

theorem classify {keep : Bool} {w : CellWrites} {s : Config PC} (hu : UInv keep w s) (x : Who) :
    s.pc x.agent = none ∨ (∃ p, s.pc x.agent = some (.ready p)) ∨ ∃ p, Wt keep s x p := by
  have hx := hu.2.2.2.2 x
  rcases hpc : s.pc x.agent with _ | c
  · exact .inl rfl
  · cases c with
    | ready p => exact .inr (.inl ⟨p, rfl⟩)
    | waiting h t k =>
      rw [hpc] at hx
      obtain ⟨p, hg, rfl, -⟩ := hx
      exact .inr (.inr ⟨p, h, t, hpc, hg⟩)

theorem wt_pos {keep : Bool} {s : Config PC} {x : Who} {p : PC} (hW : Wt keep s x p) :
    posAt s x = 2 * ord p + 1 := by
  obtain ⟨h, t, hpc, hg⟩ := hW
  have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
  have oc' := (ord_cont keep x p hs vstar).1
  simp only [posAt, hpc, pos, oc']; omega

/-- The context of a firing: the run invariants of the state. -/
structure Ctx (keep : Bool) (w : CellWrites) (s : Config PC) : Prop where
  u : UInv keep w s
  g : GInv keep s
  c : CInv keep s
  w : WInv keep w s

theorem Ctx.pend {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) : s.pending = [] := C.u.2.2.1

/-- A one-event group fires when its event does. -/
theorem fire1 {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) {x : Who} {p : PC}
    (hW : Wt keep s x p) {e : Emission} (he : grpOf keep x p = some (e, []))
    (hf : ∃ mem pend v, Fire (launch keep w) s.toMachine e mem pend v) :
    ∃ u, step (launch keep w) s (.agent x.agent) u := by
  obtain ⟨h, t, atPC, hg⟩ := hW
  rw [he] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
  obtain ⟨mem, pend, v, f⟩ := hf
  obtain ⟨final, vs, fg⟩ := fg_single (l := launch keep w) (a := x.agent) (grp_acc keep x p he _ (by simp)) C.pend C.w.noInit f
  exact fire_step atPC he fg

/-- A CAS group fires when its wait does. -/
theorem fire2 {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) {x : Who} {p : PC}
    (hW : Wt keep s x p) {a : Agent} {q : Addr} {n k : Nat} {m₁ m₂ : Mode}
    (he : grpOf keep x p = some (⟨a, .wait (.word q) .eq n m₁, .noValue⟩, [⟨a, .bump ⟨.word q, .set, k, m₂⟩, .noValue⟩]))
    (hq : (s.mem.cell q).readAs .nat = some n) :
    ∃ u, step (launch keep w) s (.agent x.agent) u := by
  obtain ⟨h, t, atPC, hg⟩ := hW
  rw [he] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
  have acc := grp_acc keep x p he
  obtain ⟨final, vs, fg⟩ := fg_pair (l := launch keep w) (a := x.agent) (acc ⟨a, .wait (.word q) .eq n m₁, .noValue⟩ (by simp))
    (acc ⟨a, .bump ⟨.word q, .set, k, m₂⟩, .noValue⟩ (by simp)) C.pend C.w.noInit
    (fun t => by simp) (Fire.wait a (.word q) .eq n m₁ n hq rfl)
    (Fire.bump a ⟨.word q, .set, k, m₂⟩ 0 (fun h => by cases h))
  exact fire_step atPC he fg

/-- A one-event wait group fires when the counter it reads satisfies the wait. -/
theorem fireWait {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) {x : Who} {p : PC}
    (hW : Wt keep s x p) {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat} {md : Mode}
    (he : grpOf keep x p = some (⟨a, .wait c cmp n md, .noValue⟩, [])) {old : Nat}
    (hr : s.count? (launch keep w).initialCount c = some old) (hh : cmp.holds old n) :
    ∃ u, step (launch keep w) s (.agent x.agent) u :=
  fire1 C hW he ⟨_, _, _, Fire.wait a c cmp n md old hr hh⟩

/-- A one-event add group fires when the counter it bumps has a value. -/
theorem fireAdd {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) {x : Who} {p : PC}
    (hW : Wt keep s x p) {a : Agent} {b : Bump}
    (he : grpOf keep x p = some (⟨a, .bump b, .noValue⟩, [])) {old : Nat}
    (hr : s.count? (launch keep w).initialCount b.counter = some old) :
    ∃ u, step (launch keep w) s (.agent x.agent) u :=
  fire1 C hW he ⟨_, _, _, Fire.bump a b old (fun _ => hr)⟩

/-! ### Progress -/

theorem cta_grp (keep : Bool) (r : Fin 2) (s0 : CPC) : grpOf keep (.cta r) (.cta s0) = cpcGroup r s0 := rfl

theorem ind_one {b : Prop} [Decidable b] (h : b) : ind b = 1 := if_pos h

/-- **Progress.** On a state with the run invariants, if some agent has not finished, some
agent steps. -/
theorem progress {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) (hnc : ¬ Complete s) :
    ∃ a u, step (launch keep w) s (.agent a) u := by
  have cl := classify C.u
  -- 1. a ready agent runs its segment
  by_cases hR : ∃ (x : Who) (p : PC), s.pc x.agent = some (.ready p)
  · obtain ⟨x, p, hp⟩ := hR
    exact ⟨_, seg_step C.g C.c C.w hp⟩
  have nR : ∀ (x : Who) (p : PC), s.pc x.agent ≠ some (.ready p) := fun x p h => hR ⟨x, p, h⟩
  -- 2. a waiting producer fires
  by_cases hP : ∃ r j p, Wt keep s (.prod r j) p
  · obtain ⟨r, j, p, hW⟩ := hP
    obtain ⟨h, t, atPC, hg⟩ := hW
    have hs : (grpOf keep (.prod r j) p).isSome := by rw [hg]; rfl
    obtain ⟨s0, rfl⟩ := prod_stage' hs
    have G := prod_groups keep r j
    refine ⟨(Who.prod r j).agent, ?_⟩
    cases s0 with
    | start =>
      obtain ⟨f, hf, -⟩ := rmw_group keep r j
      exact fire1 C ⟨h, t, atPC, hg⟩ hf ⟨_, _, _, Fire.update _ _ _ _⟩
    | rmw last =>
      cases last
      · simp [grpOf, G.2.2.1] at hs
      · obtain ⟨v, hv, -⟩ := rdy_group keep r j
        exact fire1 C ⟨h, t, atPC, hg⟩ hv ⟨_, _, _, Fire.store _ _ _ _⟩
    | ready => simp [grpOf, G.2.2.2.1] at hs
    | stuck => simp [grpOf, G.2.2.2.2] at hs
  have nP : ∀ r j : Fin 2, s.pc (prodAgent r j) = none := by
    intro r j
    rcases cl (.prod r j) with h | ⟨p, h⟩ | ⟨p, h⟩
    · exact h
    · exact (nR _ _ h).elim
    · exact (hP ⟨r, j, p, h⟩).elim
  -- positions
  have pW : ∀ x p, Wt keep s x p → posAt s x = 2 * ord p + 1 := fun x p h => wt_pos h
  have pN : ∀ x, s.pc x.agent = none → posAt s x = top x := fun x h => by simp [posAt, h, pos]
  -- 3. a CTA wait other than the exit wait fires
  by_cases hC : ∃ r s0, s0 ≠ .afterEntry ∧ Wt keep s (.cta r) (.cta s0)
  · obtain ⟨r, s0, hne, hW⟩ := hC
    have px := pW _ _ hW
    refine ⟨(Who.cta r).agent, ?_⟩
    cases s0 with
    | start =>
      -- the producers finished, so the ready word reads 1
      have hP' : ∀ j, ¬ Pending keep s r j := fun j hj => by
        change PendC keep r j (s.pc (prodAgent r j)) at hj; rw [nP r j] at hj; exact hj
      have h1 : ReadyOne s r := by
        rcases C.w.rdyAll r hP' with ⟨j, hj⟩ | h1
        · change LastC keep r j (s.pc (prodAgent r j)) at hj; rw [nP r j] at hj; exact hj.elim
        · exact h1
      exact fireWait C hW (cta_grp keep r .start) h1 rfl
    | afterReady =>
      exact fireAdd C hW (cta_grp keep r .afterReady) (old := Counter.value _ s.trace _) rfl
    | afterArrive =>
      have hv := C.w.rdv r
      rw [px] at hv
      exact fireWait C hW (cta_grp keep r .afterArrive) (old := Counter.value _ s.trace _) rfl
        (by change 1 ≤ _; rw [hv]; simp [ind, ord, ordC])
    | afterGridWait =>
      exact fireAdd C hW (cta_grp keep r .afterGridWait) (C.w.entry r)
    | afterEntry => exact (hne rfl).elim
    | done =>
      obtain ⟨h, t, -, hg⟩ := hW; cases hg
  have nC : ∀ r : Fin 2, s.pc (Who.cta r).agent = none ∨ Wt keep s (.cta r) (.cta .afterEntry) := by
    intro r
    rcases cl (.cta r) with h | ⟨p, h⟩ | ⟨p, h⟩
    · exact .inl h
    · exact (nR _ _ h).elim
    · obtain ⟨h', t', -, hg⟩ := id h
      have hs : (grpOf keep (.cta r) p).isSome := by rw [hg]; rfl
      obtain ⟨s0, rfl⟩ := cta_stage hs
      by_cases e : s0 = .afterEntry
      · subst e; exact .inr h
      · exact (hC ⟨r, s0, e, h⟩).elim
  have posC : ∀ r : Fin 2, 9 ≤ posAt s (.cta r) := by
    intro r
    rcases nC r with h | h
    · rw [pN _ h]; simp [top]
    · rw [pW _ _ h]; simp [ord, ordC]
  -- 4. a lane's first CAS, its arrival or its exit fires
  by_cases hL : ∃ r t : Fin 2, ∃ i : Nat, (i = 1 ∨ i = 3 ∨ i = 5) ∧ Wt keep s (.lane r t) (.lane i)
  · obtain ⟨r, t, i, hi, hW⟩ := hL
    have px := pW _ _ hW
    refine ⟨(Who.lane r t).agent, ?_⟩
    rcases hi with rfl | rfl | rfl
    · -- its own word reads 0 until it sets it
      have hb := C.w.bar t r
      rw [px] at hb
      have : ind (4 ≤ 2 * ord (PC.lane 1) + 1 ∧ posAt s (.lane t r) < 6) = 0 := by simp [ind, ord]
      rw [this] at hb
      exact fire2 C hW rfl hb
    · exact fireAdd C hW rfl (old := Counter.value _ s.trace _) rfl
    · exact fireAdd C hW rfl (C.w.exit r)
  have nL : ∀ (r t : Fin 2) (i : Nat), Wt keep s (.lane r t) (.lane i) → i = 0 ∨ i = 2 ∨ i = 4 := by
    intro r t i hW
    obtain ⟨h', t', hpc', hg⟩ := hW
    have hs : (grpOf keep (.lane r t) (.lane i)).isSome := by rw [hg]; rfl
    have hi := lane_lt hs
    by_contra hn
    exact hL ⟨r, t, i, by omega, ⟨h', t', hpc', hg⟩⟩
  -- 5. a lane's entry wait fires: the CTA has entered
  by_cases h0 : ∃ r t : Fin 2, Wt keep s (.lane r t) (.lane 0)
  · obtain ⟨r, t, hW⟩ := h0
    have he := C.w.entry r
    rw [ind_one (by have := posC r; omega)] at he
    exact ⟨_, fireWait C hW rfl (old := 1) he (by change 1 ≤ 1; omega)⟩
  -- lane positions are now at least 5
  have posL : ∀ r t : Fin 2, 5 ≤ posAt s (.lane r t) := by
    intro r t
    rcases cl (.lane r t) with h | ⟨p, h⟩ | ⟨p, h⟩
    · rw [pN _ h]; simp [top]
    · exact (nR _ _ h).elim
    · obtain ⟨h', t', -, hg⟩ := id h
      have hs : (grpOf keep (.lane r t) p).isSome := by rw [hg]; rfl
      obtain ⟨i, rfl, -⟩ := lane_stage hs
      rcases nL r t i h with rfl | rfl | rfl
      · exact (h0 ⟨r, t, h⟩).elim
      · rw [pW _ _ h]; simp [ord]
      · rw [pW _ _ h]; simp [ord]
  -- 6. a lane's second CAS fires: the peer lane has set the word
  by_cases h2 : ∃ r t : Fin 2, Wt keep s (.lane r t) (.lane 2)
  · obtain ⟨r, t, hW⟩ := h2
    have px := pW _ _ hW
    have hb := C.w.bar r t
    rw [ind_one ⟨by have := posL t r; omega, by rw [px]; simp [ord]⟩] at hb
    exact ⟨_, fire2 C hW rfl hb⟩
  have posL7 : ∀ r t : Fin 2, 9 ≤ posAt s (.lane r t) := by
    intro r t
    rcases cl (.lane r t) with h | ⟨p, h⟩ | ⟨p, h⟩
    · rw [pN _ h]; simp [top]
    · exact (nR _ _ h).elim
    · obtain ⟨h', t', -, hg⟩ := id h
      have hs : (grpOf keep (.lane r t) p).isSome := by rw [hg]; rfl
      obtain ⟨i, rfl, -⟩ := lane_stage hs
      rcases nL r t i h with rfl | rfl | rfl
      · exact (h0 ⟨r, t, h⟩).elim
      · exact (h2 ⟨r, t, h⟩).elim
      · rw [pW _ _ h]; simp [ord]
  -- 7. the `__syncthreads` wait fires: both lanes arrived
  by_cases h4 : ∃ r t : Fin 2, Wt keep s (.lane r t) (.lane 4)
  · obtain ⟨r, t, hW⟩ := h4
    have hv := C.w.phase r
    rw [ind_one (by have := posL7 r 0; omega), ind_one (by have := posL7 r 1; omega)] at hv
    exact ⟨_, fireWait C hW rfl (old := Counter.value _ s.trace _) rfl (by change 2 ≤ _; omega)⟩
  have lN : ∀ r t : Fin 2, s.pc (Who.lane r t).agent = none := by
    intro r t
    rcases cl (.lane r t) with h | ⟨p, h⟩ | ⟨p, h⟩
    · exact h
    · exact (nR _ _ h).elim
    · obtain ⟨h', t', -, hg⟩ := id h
      have hs : (grpOf keep (.lane r t) p).isSome := by rw [hg]; rfl
      obtain ⟨i, rfl, -⟩ := lane_stage hs
      rcases nL r t i h with rfl | rfl | rfl
      · exact (h0 ⟨r, t, h⟩).elim
      · exact (h2 ⟨r, t, h⟩).elim
      · exact (h4 ⟨r, t, h⟩).elim
  -- 8. the CTA's exit wait fires: both lanes left
  by_cases h8 : ∃ r : Fin 2, Wt keep s (.cta r) (.cta .afterEntry)
  · obtain ⟨r, hW⟩ := h8
    have hx := C.w.exit r
    rw [pN _ (lN r 0), pN _ (lN r 1)] at hx
    exact ⟨_, fireWait C hW (cta_grp keep r .afterEntry) hx (by simp [Cmp.holds, ind, top])⟩
  -- 9. otherwise every agent finished
  exfalso
  apply hnc
  refine ⟨fun a => ?_, fun o ho => by rw [C.pend] at ho; cases ho⟩
  by_contra ha
  obtain ⟨x, rfl⟩ := C.u.2.1 a ha
  cases x with
  | cta r => rcases nC r with h | h
             · exact ha h
             · exact h8 ⟨r, h⟩
  | lane r t => exact ha (lN r t)
  | prod r j => exact ha (nP r j)

#axiomsClean seg_step
#axiomsClean progress

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerProgress
