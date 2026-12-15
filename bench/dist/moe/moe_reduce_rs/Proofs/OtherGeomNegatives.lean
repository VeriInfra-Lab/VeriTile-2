import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Load-Bearing Negative Controls

Five concrete negative / must-fail controls on a 4-rank, 2-chunk, 6-CTA/rank geometry
(`negGeom4x6`: `numRanks = 4`, `tokensPerRank = 3`, `topk = 2`, `nChunks = 2`,
`nPerChunk = 2`, `blockM = 1`, `blockN = 1`, `numRingCtas = 6`, `numA2ACtas = 16`):

1. `overlapping_ring_cta_not_drf`: Two of the 6 ring CTAs (`pid = 0`, `pid = 1`) writing
   the same `symmBufAddr` cell without synchronization produce a concrete `DataRace` (`¬ DRF`).
2. `missing_ring_cta_breaks_post`: Dropping the 6th ring CTA (`pid = 5`) leaves its owned
   tile `(t = 2, cl = 1)` at `0` instead of the nonzero `Reference.output` (`¬ ImplementsAll`).
3. `aliased_chunk_signal_not_drf`: Chunk `ch = 1` waiting on chunk `ch = 0`'s ready flag
   `flagAddr 0 0` allows chunk `ch = 0`'s producer to unblock chunk `ch = 1`'s consumer while
   chunk `ch = 1`'s producer still writes chunk `ch = 1`'s `gemmAddr` (`¬ DRF`).
4. `wrong_ring_wrap_breaks_covers`: Hardcoding a 2-rank peer wrap `(seg + 1) % 2` on
   `num_ranks = 4` fails `ReduceOrder.Covers` and produces `4 ≠ 8` vs `Reference.output`.
5. `unrepaired_6cta_ring_counter_not_drf`: Weakening the 6-CTA ring arrival counter
   `rsCntAddr` RMW from `.atomic .sys .acqRel` to `.atomic .sys .release` (the upstream
   `moe_reduce_rs.py:723` bug at 4 ranks, 2 chunks, 6 CTAs/rank) breaks the inter-CTA
   release-acquire chain between CTA `0` and CTA `5` and produces a concrete cross-rank
   `DataRace` on `symmBufAddr` (`¬ DRF`).

All five controls carry zero A21/A22 assumptions and zero `CountingEdge`s.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomNegatives

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing
open scoped BigOperators

noncomputable section

/-! ## Shared 4-Rank, 2-Chunk, 6-CTA/Rank Negative Geometry & Helpers -/

/-- Concrete 4-rank, 3-token/rank (`ntokens = 12`), 2-chunk (`N_CHUNKS = 2`),
`N = 4`, 6-ring-CTA/rank (`blocksPerChunkPerRank = 6`), 16-A2A-CTA/rank geometry. -/
def negGeom4x6 : D4Geom where
  numRanks := 4
  tokensPerRank := 3
  topk := 2
  nChunks := 2
  nPerChunk := 2
  blockM := 1
  blockN := 1
  numProdPerChunk := 2
  numRingCtas := 6
  numA2ACtas := 16
  hRanks := by decide
  hTokens := by decide
  hTopk := by decide
  hChunks := by decide
  hNPerChunk := by decide
  hBlockM := by decide
  hBlockN := by decide
  hProd := by decide
  hRingCtas := by decide
  hA2ACtas := by decide

/-- Constant unit GEMM inputs (`vals = 1`) for concrete nonzero negative controls. -/
def unitVals4x6 : Fin negGeom4x6.numRanks → Fin negGeom4x6.numRanks →
    Fin negGeom4x6.tokensPerRank → Fin negGeom4x6.topk →
    Fin negGeom4x6.nChunks → Fin negGeom4x6.nPerChunk → ℝ :=
  fun _ _ _ _ _ _ => 1

/-- Initial zeroed `DistState` for 4-rank negative controls (`outAddr = 0`, flags/counters = `0`). -/
def negZeroState : DistState where
  numRanks := 4
  cell p :=
    if p.region == "moe_out" || p.region == "gemm_out" || p.region == "symm_reduced_topk" then
      .of .fp16 (some 0)
    else
      .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private def singleWriteSeg (c : Cta) (p : Addr) (v : MemCell) : Segment :=
  D4Geom.mkGlobalSeg c ∅ (fun a => a == p) (fun _ _ => v)

private theorem singleWriteSeg_sound (c : Cta) (p : Addr) (v : MemCell)
    (hGlob : ∃ rk, p.space = .global rk) :
    (singleWriteSeg c p v).FootprintSound := by
  apply D4Geom.mkGlobalSeg_footprintSound
  · intro a ha; simp only [beq_iff_eq] at ha; subst ha; exact hGlob
  · intro _ _ _ _ _; rfl

private def singleReadSeg (c : Cta) (p : Addr) : Segment :=
  D4Geom.mkGlobalSeg c {p} (fun _ => false) (fun σ a => σ.cell a)

private theorem singleReadSeg_sound (c : Cta) (p : Addr) :
    (singleReadSeg c p).FootprintSound :=
  D4Geom.mkGlobalSeg_footprintSound c {p} (fun _ => false) _ (fun _ h => by cases h)
    (fun _ _ _ _ h => by cases h)

private theorem noopSeg_sound (a : Agent) :
    ({ agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound :=
  ⟨fun _ _ h _ _ => by cases h; rfl,
   fun σ _ h => by
     cases h
     refine ⟨⟨σ.view a, ?_⟩, fun _ _ _ => rfl⟩
     rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
     exact (σ.setSubView_subView a).symm,
   fun _ σ₂ _ hloc => ⟨rfl, rfl, fun _ hrun => by cases hrun; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩

private theorem actor_within_self_neg (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Generic `SoundLaunch` constructor for non-transfer, non-barrier launches with singleton
self-owned emission groups and `roster = fun _ => none`. -/
private theorem simpleSoundLaunch {P : Type} (L : Launch P)
    (hLocalNext : ∀ a pc σ τ, (L.program a).next pc σ = (L.program a).next pc τ)
    (hFoot : ∀ a pc, ((L.program a).segment pc).FootprintSound)
    (hPidLen : ∀ a c, (L.start a).isSome → a.cta? = some c → c.pid.length = L.gridRank c.rank)
    (hRoster : ∀ c, L.roster c = none)
    (hEmit : ∀ a pc s h t k, (L.program a).next pc s = .emitGroup h t k →
      t = [] ∧ h.actor = a ∧
      (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ cc cmp n m, h.event = .wait cc cmp n m → ¬ cc.IsBarrier) ∧
      (∀ tr, h.event ≠ .initiate tr)) :
    SoundLaunch L := by
  have hinv : ∀ {s sched f}, Run L (L.initial s) sched f →
      (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es,
        x.actor = a ∧
        (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ cc cmp n m, x.event = .wait cc cmp n m → ¬ cc.IsBarrier) ∧
        (∀ tr, x.event ≠ .initiate tr)) ∧
      (∀ occ ∈ f.history, ∀ a ev, occ.event? = some (a, ev) →
        (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) ∧
      f.pending = [] := by
    intro s sched f run
    let Inv := fun (c : Config P) =>
      (∀ occ ∈ c.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c.pc a = some (.waiting e es k) → ∀ x ∈ e :: es,
        x.actor = a ∧
        (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ cc cmp n m, x.event = .wait cc cmp n m → ¬ cc.IsBarrier) ∧
        (∀ tr, x.event ≠ .initiate tr)) ∧
      (∀ occ ∈ c.history, ∀ a ev, occ.event? = some (a, ev) →
        (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) ∧
      c.pending = []
    have go : ∀ {c₁ c₂ cs}, Inv c₁ → Run L c₁ cs c₂ → Inv c₂ := by
      intro c₁ c₂ cs h r
      induction r with
      | nil _ => exact h
      | cons stp _ ih =>
        apply ih
        cases stp with
        | @segment a pc seg mem' atPC _ _ _ _ =>
          refine ⟨?_, ?_, ?_, h.2.2.2⟩
          · intro occ hocc a' ha'
            simp only [List.mem_append, List.mem_singleton] at hocc
            rcases hocc with h1 | rfl
            · exact h.1 occ h1 a' ha'
            · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; exact ha'
          · intro a' e es k hpc x hx
            by_cases heq : a' = a
            · subst heq
              simp only [Function.update_self, Next.cursor] at hpc
              split at hpc
              · cases hpc
              · rename_i eh et ek hnx
                injection hpc with hwait
                injection hwait with h1 h2 _
                subst h1; subst h2
                obtain ⟨rfl, hact, hnb, hnw, hni⟩ := hEmit a' pc _ eh et ek hnx
                simp at hx; subst hx; exact ⟨hact, hnb, hnw, hni⟩
            · simp only [Function.update_of_ne heq] at hpc
              exact h.2.1 a' e es k hpc x hx
          · intro occ hocc a' ev hev
            simp only [List.mem_append, List.mem_singleton] at hocc
            rcases hocc with h1 | rfl
            · exact h.2.2.1 occ h1 a' ev hev
            · simp [Occurrence.event?] at hev
        | @fire a e es k final vals' atPC _ events =>
          have hwait := h.2.1 a e es k atPC
          have hg : ∀ {m₁ m₂ xs vs}, FireGroup L a m₁ xs m₂ vs →
              (∀ occ ∈ m₁.history, ∀ a', occ.program? = some a' → occ.owner = a') →
              (∀ occ ∈ m₁.history, ∀ a' ev, occ.event? = some (a', ev) →
                (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
                (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) →
              m₁.pending = [] →
              (∀ x ∈ xs, x.actor = a ∧
                (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
                (∀ cc cmp n m, x.event = .wait cc cmp n m → ¬ cc.IsBarrier) ∧
                (∀ tr, x.event ≠ .initiate tr)) →
              (∀ occ ∈ m₂.history, ∀ a', occ.program? = some a' → occ.owner = a') ∧
              (∀ occ ∈ m₂.history, ∀ a' ev, occ.event? = some (a', ev) →
                (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
                (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) ∧
              m₂.pending = [] := by
            intro m₁ m₂ xs vs fg
            induction fg with
            | nil _ => intro h1 h2 hp _; exact ⟨h1, h2, hp⟩
            | cons _ _ _ fstep _ ihr =>
              intro h1 h2 hp hxs
              have hhead := hxs _ List.mem_cons_self
              apply ihr _ _ (by cases fstep with | initiate _ tr _ => exact (hhead.2.2.2 tr rfl).elim | _ => exact hp)
                (fun y hy => hxs y (List.mem_cons_of_mem _ hy))
              · intro occ hocc a' ha'
                simp only [List.mem_append, List.mem_singleton] at hocc
                rcases hocc with ho | rfl
                · exact h1 occ ho a' ha'
                · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; rw [← ha']; exact hhead.1
              · intro occ hocc a' ev hev
                simp only [List.mem_append, List.mem_singleton] at hocc
                rcases hocc with ho | rfl
                · exact h2 occ ho a' ev hev
                · simp [Occurrence.event?] at hev; obtain ⟨rfl, rfl⟩ := hev; exact ⟨hhead.2.1, hhead.2.2.1⟩
          have hfg := hg events h.1 h.2.2.1 h.2.2.2 hwait
          refine ⟨hfg.1, ?_, hfg.2.1, hfg.2.2⟩
          intro a' e' es' k' hpc x hx
          by_cases heq : a' = a
          · subst heq; simp [Function.update_self] at hpc
          · simp only [Function.update_of_ne heq] at hpc; exact h.2.1 a' e' es' k' hpc x hx
        | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
          have : o ∈ pre ++ o :: post := by simp
          rw [← hout, h.2.2.2] at this; cases this
    refine go ⟨(fun _ hc => by cases hc), ?_, (fun _ hc => by cases hc), rfl⟩ run
    intro a e es k hpc
    simp only [Launch.initial] at hpc
    cases L.start a <;> simp at hpc
  exact
    { localNext := fun a pc σ τ _ _ => hLocalNext a pc σ τ
      footprints := hFoot
      pidLength := hPidLen
      groups := fun a pc s h t k hnx => by
        obtain ⟨rfl, hact, _, _, _⟩ := hEmit a pc s h t k hnx
        refine ⟨Or.inl rfl, fun x hx => ?_⟩
        simp at hx; subst hx; rw [hact]; exact actor_within_self_neg a
      nestedPath := fun s sched f run x hx y hy a hpx hpy => by
        have h1 := (hinv run).1
        rw [h1 x hx a hpx, h1 y hy a hpy]; exact Or.inl (actor_within_self_neg a)
      uniqueThreadPath := fun s sched f run x hx y hy _ _ _ hox hoy a b hpx hpy => by
        have h1 := (hinv run).1
        rw [← h1 x hx a hpx, ← h1 y hy b hpy, hox, hoy]
      rosters := fun s sched f run pre x post htr c hc => by
        have hnb := (hinv run).2.2.1
        have hxmem : x ∈ f.trace := by rw [htr]; simp
        simp only [Machine.trace, List.mem_filterMap] at hxmem
        obtain ⟨occ, hocc, hev⟩ := hxmem
        have hocc_nb := hnb occ hocc x.1 x.2 hev
        exact ⟨fun b hb hbc => (hocc_nb.1 b hb (hbc ▸ hc)).elim,
               fun _ _ _ _ _ hros => by rw [hRoster] at hros; cases hros⟩ }

private theorem no_inFlight_of_no_init {h : History}
    (hno : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    rw [List.mem_filterMap] at hae
    obtain ⟨x, hxmem, hxe⟩ := hae
    simp only [decide_eq_true_eq]
    intro heq
    have : ae = (ae.1, .initiate t) := by cases ae; simp_all
    rw [this] at hxe
    exact hno x hxmem ae.1 t hxe
  omega

private theorem no_pendingFence_of_nil {c : Config P} (h : c.pending = []) (e : Emission) :
    ¬ PendingFence c.toMachine e := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [h] at ho; cases ho)

private theorem plain_write_not_atomic (a b : Agent) :
    ¬ Mode.AtomicFor a b .plain .plain := by
  intro h; cases h

private theorem directHB_lt {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (d : DirectHB l h p i j) : i < j := by
  rcases d with ⟨_, _, _, _, hlt, _⟩; exact hlt

private theorem hb_lt_neg {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hb : HB l h p i j) : i < j := by
  induction hb with
  | single d => exact directHB_lt d
  | tail _ d ih => exact Nat.lt_trans ih (directHB_lt d)

/-! ## Negative 1: Overlapping 6-CTA Ring Partition Produces Write-Write `DataRace` -/

private def negOverlapAddr : Addr :=
  negGeom4x6.symmBufAddr ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩

private def negOverlapCta0 : Cta := ringCta negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩
private def negOverlapCta1 : Cta := ringCta negGeom4x6 ⟨0, by decide⟩ ⟨1, by decide⟩

private def negOverlapProg (c : Cta) : AgentProgram Unit where
  segment _ := singleWriteSeg c negOverlapAddr (.of .fp16 (some 1))
  next _ _ := .finish

private def negIdleUnitProg (a : Agent) : AgentProgram Unit where
  segment _ := { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Broken 4-rank, 2-chunk, 6-CTA/rank launch where ring CTA 0 and ring CTA 1 both write
`negOverlapAddr` without disjoint tile ownership. -/
def negOverlapLaunch (reach : ShmemReach) (w : CellWrites) : Launch Unit where
  program a :=
    if a == .cta negOverlapCta0 then negOverlapProg negOverlapCta0
    else if a == .cta negOverlapCta1 then negOverlapProg negOverlapCta1
    else negIdleUnitProg a
  start a :=
    if a == .cta negOverlapCta0 || a == .cta negOverlapCta1 then some () else none
  symm := D4Geom.isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem negOverlapLaunch_sound (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (negOverlapLaunch reach w) := by
  apply simpleSoundLaunch
  · intro a pc σ τ
    simp only [negOverlapLaunch]
    split <;> [rfl; (split <;> rfl)]
  · intro a pc
    simp only [negOverlapLaunch]
    split
    · exact singleWriteSeg_sound negOverlapCta0 negOverlapAddr _ ⟨1, rfl⟩
    · split
      · exact singleWriteSeg_sound negOverlapCta1 negOverlapAddr _ ⟨1, rfl⟩
      · exact noopSeg_sound a
  · intro a c hstart hcta
    simp only [negOverlapLaunch, Option.isSome] at hstart
    by_cases h0 : a = .cta negOverlapCta0
    · subst h0; simp [Agent.cta?] at hcta; subst hcta; rfl
    · by_cases h1 : a = .cta negOverlapCta1
      · subst h1; simp [Agent.cta?] at hcta; subst hcta; rfl
      · simp [h0, h1] at hstart
  · intro _; rfl
  · intro a pc s h t k hnx
    simp only [negOverlapLaunch] at hnx
    split at hnx
    · simp [negOverlapProg] at hnx
    · split at hnx <;> simp [negOverlapProg, negIdleUnitProg] at hnx

/-- Negative 1: overlapping writes by CTA 0 and CTA 1 of the 6 ring CTAs on rank 0
produce a concrete 2-step `DataRace` (`¬ DRF`) for every `reach` and initial state `s₀`. -/
theorem overlapping_ring_cta_not_drf (reach : ShmemReach) (w : CellWrites) (s₀ : DistState) :
    ¬ DRF (negOverlapLaunch reach w) s₀ := by
  intro hdrf
  let l := negOverlapLaunch reach w
  let c0 := l.initial s₀
  let seg0 := singleWriteSeg negOverlapCta0 negOverlapAddr (.of .fp16 (some 1))
  let seg1 := singleWriteSeg negOverlapCta1 negOverlapAddr (.of .fp16 (some 1))
  have hne : (.cta negOverlapCta0 : Agent) ≠ .cta negOverlapCta1 := by decide
  have hpc0 : c0.pc (.cta negOverlapCta0) = some (.ready ()) := by
    simp [c0, Launch.initial, l, negOverlapLaunch]
  have hprog0 : (l.program (.cta negOverlapCta0)).segment () = seg0 := by
    simp [l, negOverlapLaunch, negOverlapProg, seg0]
  have hacc0 : ∀ addr ∈ seg0.reads c0.mem ∪ seg0.writes c0.mem,
      AccessibleAt l.symm (.cta negOverlapCta0) addr ∧ ¬ InFlight c0.trace addr := by
    intro addr hm
    rcases hm with hR | hW
    · cases hR
    · simp only [seg0, singleWriteSeg, D4Geom.mkGlobalSeg, Set.mem_setOf_eq, beq_iff_eq] at hW
      subst hW
      refine ⟨?_, by simp [c0, Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩
      simp [AccessibleAt, Accessible, l, negOverlapLaunch, D4Geom.isSymm, negOverlapAddr, D4Geom.symmBufAddr]
  have stp1 : step l c0 (.agent (.cta negOverlapCta0))
      { mem := { s₀ with cell := fun p => if (p == negOverlapAddr) then .of .fp16 (some 1) else s₀.cell p }
        pc := Function.update c0.pc (.cta negOverlapCta0) none
        history := [Occurrence.segment (.cta negOverlapCta0) ∅ {p | (p == negOverlapAddr) = true}]
        pending := [] } :=
    step.segment (seg := seg0) hpc0 hprog0 rfl hacc0 rfl
  set c1 := ({ mem := { s₀ with cell := fun p => if (p == negOverlapAddr) then .of .fp16 (some 1) else s₀.cell p }
               pc := Function.update c0.pc (.cta negOverlapCta0) none
               history := [Occurrence.segment (.cta negOverlapCta0) ∅ {p | (p == negOverlapAddr) = true}]
               pending := [] } : Config Unit)
  have hpc1 : c1.pc (.cta negOverlapCta1) = some (.ready ()) := by
    simp [c1, Function.update_of_ne hne.symm, c0, Launch.initial, l, negOverlapLaunch]
  have hprog1 : (l.program (.cta negOverlapCta1)).segment () = seg1 := by
    have hne' : negOverlapCta1 ≠ negOverlapCta0 := by decide
    simp [l, negOverlapLaunch, hne', negOverlapProg, seg1]
  have hacc1 : ∀ addr ∈ seg1.reads c1.mem ∪ seg1.writes c1.mem,
      AccessibleAt l.symm (.cta negOverlapCta1) addr ∧ ¬ InFlight c1.trace addr := by
    intro addr hm
    rcases hm with hR | hW
    · cases hR
    · simp only [seg1, singleWriteSeg, D4Geom.mkGlobalSeg, Set.mem_setOf_eq, beq_iff_eq] at hW
      subst hW
      refine ⟨?_, no_inFlight_of_no_init (by intro x hx; simp [c1] at hx; subst hx; simp [Occurrence.event?]) _⟩
      simp [AccessibleAt, Accessible, l, negOverlapLaunch, D4Geom.isSymm, negOverlapAddr, D4Geom.symmBufAddr]
  have stp2 : step l c1 (.agent (.cta negOverlapCta1))
      { mem := { c1.mem with cell := fun p => if (p == negOverlapAddr) then .of .fp16 (some 1) else c1.mem.cell p }
        pc := Function.update c1.pc (.cta negOverlapCta1) none
        history := c1.history ++ [Occurrence.segment (.cta negOverlapCta1) ∅ {p | (p == negOverlapAddr) = true}]
        pending := [] } :=
    step.segment (seg := seg1) hpc1 hprog1 rfl hacc1 rfl
  set c2 := ({ mem := { c1.mem with cell := fun p => if (p == negOverlapAddr) then .of .fp16 (some 1) else c1.mem.cell p }
               pc := Function.update c1.pc (.cta negOverlapCta1) none
               history := c1.history ++ [Occurrence.segment (.cta negOverlapCta1) ∅ {p | (p == negOverlapAddr) = true}]
               pending := [] } : Config Unit)
  have hrun : Run l c0 [.agent (.cta negOverlapCta0), .agent (.cta negOverlapCta1)] c2 :=
    Run.cons stp1 (Run.cons stp2 (Run.nil _))
  apply hdrf _ _ hrun
  refine ⟨0, 1,
    Occurrence.segment (.cta negOverlapCta0) ∅ {p | (p == negOverlapAddr) = true},
    Occurrence.segment (.cta negOverlapCta1) ∅ {p | (p == negOverlapAddr) = true},
    negOverlapAddr, .store, .store, .plain, .plain,
    by decide, rfl, rfl,
    by simp [Occurrence.access], by simp [Occurrence.access],
    Or.inl rfl, plain_write_not_atomic _ _, ?_⟩
  intro hb
  have hdir : DirectHB l c2.history negOverlapAddr 0 1 := by
    cases hb with
    | single d => exact d
    | tail hb' d =>
      have h1 := hb_lt_neg hb'
      have h2 := directHB_lt d
      omega
  rcases hdir with ⟨x, y, hx, hy, _, hcase⟩
  simp [c2, c1] at hx hy; subst hx; subst hy
  rcases hcase with ⟨a, ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hce | hbc | hqc
  · simp [Occurrence.program?] at ha1 ha2; exact hne (ha1.trans ha2.symm)
  · rcases hre with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, h0, _⟩
    simp [c2, c1, Occurrence.event?] at h0
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · rcases hce with ⟨_, _, _, _, _, _, _, _, _, _, h0, _⟩
    simp [c2, c1, Occurrence.event?] at h0
  · rcases hbc with ⟨_, _, _, _, _, _, h0, _⟩
    simp [c2, c1] at h0
  · rcases hqc with ⟨_, _, _, _, _, _, _, _, h0, _⟩
    simp [c2, c1] at h0

/-! ## Negative 2: Missing 6th Ring CTA (`pid = 5`) Breaks Full Output Postcondition -/

/-- Ring CTA `pid` writes the exact `Reference.output` value (`8`) on every chunk-0 cell
it owns EXCEPT `pid = 5`, which omits its write (runs `idleSeg`). -/
private def missingCta5Seg (pid : Fin negGeom4x6.numRingCtas) : Segment :=
  if pid.val = 5 then D4Geom.idleSeg (ringCta negGeom4x6 ⟨0, by decide⟩ pid)
  else
    D4Geom.mkGlobalSeg (ringCta negGeom4x6 ⟨0, by decide⟩ pid) ∅
      (fun a => (decodeOut negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ pid a).isSome)
      (fun _ _ => .of .fp16 (some 8))

private theorem missingCta5Seg_sound (pid : Fin negGeom4x6.numRingCtas) :
    (missingCta5Seg pid).FootprintSound := by
  unfold missingCta5Seg
  split
  · exact D4Geom.idleSeg_footprintSound _
  · apply D4Geom.mkGlobalSeg_footprintSound
    · intro a ha
      cases hd : decodeOut negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ pid a with
      | none => simp [hd] at ha
      | some _ => rw [(decodeOut_eq_some_iff.mp hd).1]; exact ⟨0, rfl⟩
    · intro _ _ _ _ _; rfl

private def negMissingWho? : Agent → Option (Fin negGeom4x6.numRingCtas)
  | .cta ⟨0, [1, pid, 0]⟩ =>
      if h : pid < negGeom4x6.numRingCtas then some ⟨pid, h⟩ else none
  | _ => none

private theorem negMissingWho?_ring (pid : Fin negGeom4x6.numRingCtas) :
    negMissingWho? (ringAgent negGeom4x6 ⟨0, by decide⟩ pid) = some pid := by
  simp [negMissingWho?, ringAgent, ringCta, pid.isLt]

private theorem eq_ring_of_negMissingWho? {a : Agent} {pid : Fin negGeom4x6.numRingCtas}
    (h : negMissingWho? a = some pid) : a = ringAgent negGeom4x6 ⟨0, by decide⟩ pid := by
  unfold negMissingWho? at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

/-- Launch of 6 ring CTAs on rank 0 where CTAs `0..4` write their owned tiles in chunk 0
and CTA `5` skips its write (modeling a 5-CTA launch on a 6-tile chunk). -/
def negMissingCtaLaunch (reach : ShmemReach) (w : CellWrites) : Launch (RingPC negGeom4x6) where
  program a :=
    match negMissingWho? a with
    | some pid =>
      { segment := fun _ => missingCta5Seg pid
        next := fun _ _ => .finish }
    | none => idleProg negGeom4x6 a
  start a :=
    match negMissingWho? a with
    | some _ => some .ringDone
    | none => none
  symm := D4Geom.isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem negMissingCtaLaunch_sound (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (negMissingCtaLaunch reach w) := by
  apply simpleSoundLaunch
  · intro a pc σ τ
    simp only [negMissingCtaLaunch]; cases negMissingWho? a <;> rfl
  · intro a pc
    simp only [negMissingCtaLaunch]
    cases negMissingWho? a with
    | none => exact noopSeg_sound a
    | some pid => exact missingCta5Seg_sound pid
  · intro a c hstart hcta
    simp only [negMissingCtaLaunch] at hstart ⊢
    cases hw : negMissingWho? a with
    | none => rw [hw] at hstart; simp at hstart
    | some pid =>
      have ha := eq_ring_of_negMissingWho? hw; subst ha
      simp [ringAgent, ringCta, Agent.cta?] at hcta; subst hcta; rfl
  · intro _; rfl
  · intro a pc s h t k hnx
    simp only [negMissingCtaLaunch] at hnx
    cases hw : negMissingWho? a with
    | none => rw [hw] at hnx; simp [idleProg] at hnx
    | some pid => rw [hw] at hnx; simp at hnx

private theorem negMissing_cta5_tile :
    negGeom4x6.ringOwnerCta ⟨2, by decide⟩ ⟨1, by decide⟩ = ⟨5, by decide⟩ := by
  decide

/-- Negative 2: when CTA `5` of 6 skips its write on `negGeom4x6`, there is a `Complete`
6-step execution leaving cell `(t = 2, cl = 1)` at `0` instead of `Reference.output = 8`,
refuting `ImplementsAll _ _ (RingGeomPost negGeom4x6 unitVals4x6 negZeroState)`. -/
theorem missing_ring_cta_breaks_post (reach : ShmemReach) (w : CellWrites) :
    ¬ ImplementsAll (negMissingCtaLaunch reach w) negZeroState
        (RingGeomPost negGeom4x6 unitVals4x6 negZeroState) := by
  intro ⟨_, himpl⟩
  let l := negMissingCtaLaunch reach w
  let cell5 := negGeom4x6.outAddr ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
  have hnot5 : ∀ pid : Fin negGeom4x6.numRingCtas, pid.val ≠ 5 →
      (decodeOut negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ pid cell5).isSome = false := by
    intro pid hne
    cases hd : decodeOut negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ pid cell5 with
    | none => rfl
    | some u =>
      obtain ⟨haddr, hown⟩ := decodeOut_eq_some_iff.mp hd
      obtain ⟨_, ht, _, hcl⟩ := negGeom4x6.outAddr_inj haddr
      have h5 := negMissing_cta5_tile
      rw [← ht, ← hcl] at hown
      rw [h5] at hown
      exact (hne (congrArg Fin.val hown.symm)).elim
  have fireCta : ∀ (c : Config (RingPC negGeom4x6)) (pid : Fin negGeom4x6.numRingCtas),
      c.pc (ringAgent negGeom4x6 ⟨0, by decide⟩ pid) = some (.ready .ringDone) →
      c.mem.cell cell5 = .of .fp16 (some 0) →
      c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      ∃ c', step l c (.agent (ringAgent negGeom4x6 ⟨0, by decide⟩ pid)) c' ∧
        c'.pc = Function.update c.pc (ringAgent negGeom4x6 ⟨0, by decide⟩ pid) none ∧
        c'.mem.cell cell5 = .of .fp16 (some 0) ∧
        c'.pending = [] ∧
        (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) := by
    intro c pid hpc hcell hpend hno
    have hprog : missingCta5Seg pid =
        (l.program (ringAgent negGeom4x6 ⟨0, by decide⟩ pid)).segment .ringDone := by
      simp [l, negMissingCtaLaunch, negMissingWho?_ring]
    have hacc : ∀ addr ∈ (missingCta5Seg pid).reads c.mem ∪ (missingCta5Seg pid).writes c.mem,
        AccessibleAt l.symm (ringAgent negGeom4x6 ⟨0, by decide⟩ pid) addr ∧ ¬ InFlight c.trace addr := by
      intro addr hm
      refine ⟨?_, no_inFlight_of_no_init hno addr⟩
      unfold missingCta5Seg at hm
      split at hm
      · rcases hm with hR | hW
        · cases hR
        · simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at hW
      · rcases hm with hR | hW
        · cases hR
        · change (decodeOut negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ pid addr).isSome = true at hW
          cases hd : decodeOut negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ pid addr with
          | none => simp [hd] at hW
          | some _ =>
            rw [(decodeOut_eq_some_iff.mp hd).1]
            simp [AccessibleAt, Accessible, ringAgent, ringCta, Agent.rankOf, D4Geom.outAddr]
    have hrunSeg : ∃ mem', (missingCta5Seg pid).run c.mem = some mem' ∧ mem'.cell cell5 = .of .fp16 (some 0) := by
      unfold missingCta5Seg
      split
      · refine ⟨_, rfl, ?_⟩; simp [hcell]
      · rename_i hne5
        refine ⟨_, rfl, ?_⟩; simp [hnot5 pid hne5, hcell]
    obtain ⟨mem', hrun', hcell'⟩ := hrunSeg
    have hown : (missingCta5Seg pid).agent = ringAgent negGeom4x6 ⟨0, by decide⟩ pid := by
      unfold missingCta5Seg; split <;> rfl
    have hnext : ((l.program (ringAgent negGeom4x6 ⟨0, by decide⟩ pid)).next .ringDone c.mem).cursor = none := by
      simp [l, negMissingCtaLaunch, negMissingWho?_ring, Next.cursor]
    have hstp := step.segment (l := l) (seg := missingCta5Seg pid) hpc hprog hown hacc hrun'
    rw [hnext] at hstp
    refine ⟨{ mem := mem'
              pc := Function.update c.pc (ringAgent negGeom4x6 ⟨0, by decide⟩ pid) none
              history := c.history ++ [Occurrence.segment (ringAgent negGeom4x6 ⟨0, by decide⟩ pid)
                ((missingCta5Seg pid).reads c.mem) ((missingCta5Seg pid).writes c.mem)]
              pending := c.pending },
      hstp,
      rfl, hcell', hpend, ?_⟩
    intro x hx a t
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno x hx a t
    · simp [Occurrence.event?]
  have hcell0 : (l.initial negZeroState).mem.cell cell5 = .of .fp16 (some 0) := by
    simp [Launch.initial, negZeroState, cell5, D4Geom.outAddr]
  have hpc_init : ∀ pid : Fin negGeom4x6.numRingCtas,
      (l.initial negZeroState).pc (ringAgent negGeom4x6 ⟨0, by decide⟩ pid) = some (.ready .ringDone) := by
    intro pid; simp [Launch.initial, l, negMissingCtaLaunch, negMissingWho?_ring]
  have hne_ag : ∀ p₁ p₂ : Fin negGeom4x6.numRingCtas, p₁ ≠ p₂ →
      ringAgent negGeom4x6 ⟨0, by decide⟩ p₁ ≠ ringAgent negGeom4x6 ⟨0, by decide⟩ p₂ := by
    intro p₁ p₂ hne heq; exact hne (ringAgent_inj heq).2
  obtain ⟨c1, s1, hpc1, hc1, hp1, hn1⟩ := fireCta (l.initial negZeroState) ⟨0, by decide⟩ (hpc_init _) hcell0 rfl (by intro x hx; cases hx)
  obtain ⟨c2, s2, hpc2, hc2, hp2, hn2⟩ := fireCta c1 ⟨1, by decide⟩ (by rw [hpc1, Function.update_of_ne (hne_ag _ _ (by decide))]; exact hpc_init _) hc1 hp1 hn1
  obtain ⟨c3, s3, hpc3, hc3, hp3, hn3⟩ := fireCta c2 ⟨2, by decide⟩ (by rw [hpc2, Function.update_of_ne (hne_ag _ _ (by decide)), hpc1, Function.update_of_ne (hne_ag _ _ (by decide))]; exact hpc_init _) hc2 hp2 hn2
  obtain ⟨c4, s4, hpc4, hc4, hp4, hn4⟩ := fireCta c3 ⟨3, by decide⟩ (by rw [hpc3, Function.update_of_ne (hne_ag _ _ (by decide)), hpc2, Function.update_of_ne (hne_ag _ _ (by decide)), hpc1, Function.update_of_ne (hne_ag _ _ (by decide))]; exact hpc_init _) hc3 hp3 hn3
  obtain ⟨c5, s5, hpc5, hc5, hp5, hn5⟩ := fireCta c4 ⟨4, by decide⟩ (by rw [hpc4, Function.update_of_ne (hne_ag _ _ (by decide)), hpc3, Function.update_of_ne (hne_ag _ _ (by decide)), hpc2, Function.update_of_ne (hne_ag _ _ (by decide)), hpc1, Function.update_of_ne (hne_ag _ _ (by decide))]; exact hpc_init _) hc4 hp4 hn4
  obtain ⟨c6, s6, hpc6, hc6, hp6, _⟩ := fireCta c5 ⟨5, by decide⟩ (by rw [hpc5, Function.update_of_ne (hne_ag _ _ (by decide)), hpc4, Function.update_of_ne (hne_ag _ _ (by decide)), hpc3, Function.update_of_ne (hne_ag _ _ (by decide)), hpc2, Function.update_of_ne (hne_ag _ _ (by decide)), hpc1, Function.update_of_ne (hne_ag _ _ (by decide))]; exact hpc_init _) hc5 hp5 hn5
  have hrun : Run l (l.initial negZeroState)
      [.agent (ringAgent negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩),
       .agent (ringAgent negGeom4x6 ⟨0, by decide⟩ ⟨1, by decide⟩),
       .agent (ringAgent negGeom4x6 ⟨0, by decide⟩ ⟨2, by decide⟩),
       .agent (ringAgent negGeom4x6 ⟨0, by decide⟩ ⟨3, by decide⟩),
       .agent (ringAgent negGeom4x6 ⟨0, by decide⟩ ⟨4, by decide⟩),
       .agent (ringAgent negGeom4x6 ⟨0, by decide⟩ ⟨5, by decide⟩)] c6 :=
    .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.nil _))))))
  have hcomp : Complete c6 := by
    refine ⟨fun a => ?_, fun o ho => by rw [hp6] at ho; cases ho⟩
    cases hw : negMissingWho? a with
    | none =>
      have hne_all : ∀ pid : Fin negGeom4x6.numRingCtas, a ≠ ringAgent negGeom4x6 ⟨0, by decide⟩ pid := by
        intro pid heq; subst heq; rw [negMissingWho?_ring] at hw; cases hw
      rw [hpc6, Function.update_of_ne (hne_all _), hpc5, Function.update_of_ne (hne_all _),
          hpc4, Function.update_of_ne (hne_all _), hpc3, Function.update_of_ne (hne_all _),
          hpc2, Function.update_of_ne (hne_all _), hpc1, Function.update_of_ne (hne_all _)]
      simp [Launch.initial, l, negMissingCtaLaunch, hw]
    | some pid =>
      have ha := eq_ring_of_negMissingWho? hw; subst ha
      fin_cases pid
      · rw [hpc6, Function.update_of_ne (hne_ag _ _ (by decide)), hpc5, Function.update_of_ne (hne_ag _ _ (by decide)),
            hpc4, Function.update_of_ne (hne_ag _ _ (by decide)), hpc3, Function.update_of_ne (hne_ag _ _ (by decide)),
            hpc2, Function.update_of_ne (hne_ag _ _ (by decide)), hpc1, Function.update_self]
      · rw [hpc6, Function.update_of_ne (hne_ag _ _ (by decide)), hpc5, Function.update_of_ne (hne_ag _ _ (by decide)),
            hpc4, Function.update_of_ne (hne_ag _ _ (by decide)), hpc3, Function.update_of_ne (hne_ag _ _ (by decide)),
            hpc2, Function.update_self]
      · rw [hpc6, Function.update_of_ne (hne_ag _ _ (by decide)), hpc5, Function.update_of_ne (hne_ag _ _ (by decide)),
            hpc4, Function.update_of_ne (hne_ag _ _ (by decide)), hpc3, Function.update_self]
      · rw [hpc6, Function.update_of_ne (hne_ag _ _ (by decide)), hpc5, Function.update_of_ne (hne_ag _ _ (by decide)),
            hpc4, Function.update_self]
      · rw [hpc6, Function.update_of_ne (hne_ag _ _ (by decide)), hpc5, Function.update_self]
      · rw [hpc6, Function.update_self]
  have hpost := (himpl _ c6 hrun hcomp).1 ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
  rw [negGeom4x6.refOutput_eq_sum (fun r _ => negGeom4x6.ringReduceOrder r) unitVals4x6
      ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
      (negGeom4x6.ringReduceOrder_covers ⟨0, by decide⟩)] at hpost
  have hsum8 : (∑ q : Fin negGeom4x6.numRanks, ∑ k : Fin negGeom4x6.topk,
      unitVals4x6 q ⟨0, by decide⟩ ⟨2, by decide⟩ k ⟨0, by decide⟩ ⟨1, by decide⟩) = (8 : ℝ) := by
    change (∑ _ : Fin 4, ∑ _ : Fin 2, (1 : ℝ)) = 8
    norm_num
  rw [hsum8] at hpost
  change c6.mem.cell cell5 = .of .fp16 (some 8) at hpost
  rw [hc6] at hpost
  have h08 : (0 : ℝ) = 8 := by
    simpa [D4Geom.fp16Real_of] using congrArg D4Geom.fp16Real hpost
  norm_num at h08

/-! ## Negative 3: Aliased Multi-Chunk Signal (`N_CHUNKS = 2`) Produces `DataRace` -/

private def aliasGemm1Addr : Addr :=
  negGeom4x6.gemmAddr ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩

private def aliasFlag0Addr : Addr :=
  negGeom4x6.flagAddr ⟨0, by decide⟩ ⟨0, by decide⟩

private def aliasProd0Cta : Cta := prodCta negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
private def aliasProd1Cta : Cta := prodCta negGeom4x6 ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩
private def aliasConsCta : Cta := ringCta negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩

private def aliasSetFlag0Em : Emission :=
  ⟨.cta aliasProd0Cta, .bump ⟨.word aliasFlag0Addr, .set, 1, .atomic .gpu .release⟩, .noValue⟩

private def aliasWaitFlag0Em : Emission :=
  ⟨.cta aliasConsCta, .wait (.word aliasFlag0Addr) .eq 1 (.atomic .gpu .acquire), .noValue⟩

private inductive AliasPC : Type where
  | s0 | s1 | done
  deriving DecidableEq

/-- Broken `N_CHUNKS = 2` launch where chunk 1's consumer waits on chunk 0's `flagAddr 0 0`
instead of `flagAddr 0 1`, then reads chunk 1's `gemmAddr` while chunk 1's producer writes it. -/
def negAliasedChunkLaunch (reach : ShmemReach) (w : CellWrites) : Launch AliasPC where
  program a :=
    if a == .cta aliasProd0Cta then
      { segment := fun _ => D4Geom.idleSeg aliasProd0Cta
        next := fun pc _ => match pc with
          | .s0 => .emitGroup aliasSetFlag0Em [] (fun _ => .done)
          | _ => .finish }
    else if a == .cta aliasProd1Cta then
      { segment := fun _ => singleWriteSeg aliasProd1Cta aliasGemm1Addr (.of .fp16 (some 5))
        next := fun _ _ => .finish }
    else if a == .cta aliasConsCta then
      { segment := fun pc => match pc with
          | .s1 => singleReadSeg aliasConsCta aliasGemm1Addr
          | _ => D4Geom.idleSeg aliasConsCta
        next := fun pc _ => match pc with
          | .s0 => .emitGroup aliasWaitFlag0Em [] (fun _ => .s1)
          | _ => .finish }
    else
      { segment := fun _ => { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  start a :=
    if a == .cta aliasProd0Cta || a == .cta aliasProd1Cta || a == .cta aliasConsCta then
      some .s0
    else none
  symm := D4Geom.isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem negAliasedChunkLaunch_sound (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (negAliasedChunkLaunch reach w) := by
  apply simpleSoundLaunch
  · intro a pc σ τ
    simp only [negAliasedChunkLaunch]
    split <;> [rfl; (split <;> [rfl; (split <;> rfl)])]
  · intro a pc
    simp only [negAliasedChunkLaunch]
    split
    · exact D4Geom.idleSeg_footprintSound _
    · split
      · exact singleWriteSeg_sound aliasProd1Cta aliasGemm1Addr _ ⟨0, rfl⟩
      · split
        · cases pc <;> first | exact D4Geom.idleSeg_footprintSound _ | exact singleReadSeg_sound aliasConsCta aliasGemm1Addr
        · exact noopSeg_sound a
  · intro a c hstart hcta
    simp only [negAliasedChunkLaunch, Option.isSome] at hstart
    by_cases h0 : a = .cta aliasProd0Cta
    · subst h0; simp [Agent.cta?] at hcta; subst hcta; rfl
    · by_cases h1 : a = .cta aliasProd1Cta
      · subst h1; simp [Agent.cta?] at hcta; subst hcta; rfl
      · by_cases h2 : a = .cta aliasConsCta
        · subst h2; simp [Agent.cta?] at hcta; subst hcta; rfl
        · simp [h0, h1, h2] at hstart
  · intro _; rfl
  · intro a pc s h t k hnx
    simp only [negAliasedChunkLaunch] at hnx
    by_cases h0 : a = .cta aliasProd0Cta
    · subst h0; simp at hnx
      cases pc <;> simp at hnx
      obtain ⟨rfl, rfl, _⟩ := hnx
      exact ⟨rfl, rfl, fun b hb => by simp [aliasSetFlag0Em, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
             fun _ _ _ _ hw => by simp [aliasSetFlag0Em] at hw, fun _ hi => by simp [aliasSetFlag0Em] at hi⟩
    · by_cases h1 : a = .cta aliasProd1Cta
      · subst h1; have hne : aliasProd1Cta ≠ aliasProd0Cta := by decide
        simp [hne] at hnx
      · by_cases h2 : a = .cta aliasConsCta
        · subst h2
          have hne0 : aliasConsCta ≠ aliasProd0Cta := by decide
          have hne1 : aliasConsCta ≠ aliasProd1Cta := by decide
          simp [hne0, hne1] at hnx
          cases pc <;> simp at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨rfl, rfl, fun b hb => by simp [aliasWaitFlag0Em, Event.bump?] at hb,
                 fun _ _ _ _ hw => by simp [aliasWaitFlag0Em] at hw; rw [← hw.1]; simp [Counter.IsBarrier],
                 fun _ hi => by simp [aliasWaitFlag0Em] at hi⟩
        · simp [h0, h1, h2] at hnx

/-- Negative 3: aliasing chunk `1`'s ready wait onto chunk `0`'s `flagAddr 0 0` produces a
concrete `DataRace` on chunk `1`'s `gemmAddr` (`¬ DRF`). -/
theorem aliased_chunk_signal_not_drf (reach : ShmemReach) (w : CellWrites) (s₀ : DistState) :
    ¬ DRF (negAliasedChunkLaunch reach w) s₀ := by
  intro hdrf
  let l := negAliasedChunkLaunch reach w
  have hne01 : (.cta aliasProd0Cta : Agent) ≠ .cta aliasProd1Cta := by decide
  have hne0c : (.cta aliasProd0Cta : Agent) ≠ .cta aliasConsCta := by decide
  have hne1c : (.cta aliasProd1Cta : Agent) ≠ .cta aliasConsCta := by decide
  have hne0c' : aliasConsCta ≠ aliasProd0Cta := by decide
  have hne1c' : aliasConsCta ≠ aliasProd1Cta := by decide
  have hne10' : aliasProd1Cta ≠ aliasProd0Cta := by decide
  let c0 := l.initial s₀
  -- Step 1: prod0 idle segment -> waiting on aliasSetFlag0Em
  have stp1 : step l c0 (.agent (.cta aliasProd0Cta))
      { mem := s₀
        pc := Function.update c0.pc (.cta aliasProd0Cta) (some (.waiting aliasSetFlag0Em [] (fun _ => .done)))
        history := [Occurrence.segment (.cta aliasProd0Cta) ∅ ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c0) (a := .cta aliasProd0Cta) (pc := .s0)
      (seg := D4Geom.idleSeg aliasProd0Cta) (mem := s₀)
      (by simp [c0, Launch.initial, l, negAliasedChunkLaunch])
      (by simp [l, negAliasedChunkLaunch]) rfl
      (fun _ hm => by rcases hm with hR | hW <;> simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at *)
      (by simp [c0, Launch.initial, D4Geom.idleSeg, D4Geom.mkGlobalSeg])
    simpa [c0, Launch.initial, l, negAliasedChunkLaunch, Next.cursor, D4Geom.idleSeg, D4Geom.mkGlobalSeg] using h
  set c1 := ({ mem := s₀
               pc := Function.update c0.pc (.cta aliasProd0Cta) (some (.waiting aliasSetFlag0Em [] (fun _ => .done)))
               history := [Occurrence.segment (.cta aliasProd0Cta) ∅ ∅]
               pending := [] } : Config AliasPC)
  -- Step 2: prod0 fires aliasSetFlag0Em (sets flagAddr 0 0 := 1)
  have fg2 : FireGroup l (.cta aliasProd0Cta) c1.toMachine [aliasSetFlag0Em]
      { mem := w.put s₀ aliasFlag0Addr (.of .nat 1)
        history := c1.history ++ [Occurrence.issued (.cta aliasProd0Cta) aliasSetFlag0Em]
        pending := [] } [none] := by
    refine FireGroup.cons ?_
      (fun _ q _ _ => no_inFlight_of_no_init (by intro x hx; simp [c1] at hx; subst hx; simp [Occurrence.event?]) q)
      (no_pendingFence_of_nil rfl _)
      (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _)
    intro _ q _ hq
    simp [aliasSetFlag0Em, Event.accesses, Bump.accesses] at hq
    rw [hq.2.1]; simp [AccessibleAt, Accessible, aliasSetFlag0Em, aliasProd0Cta, prodCta, Agent.rankOf, aliasFlag0Addr, D4Geom.flagAddr]
  have stp2 : step l c1 (.agent (.cta aliasProd0Cta))
      { mem := w.put s₀ aliasFlag0Addr (.of .nat 1)
        pc := Function.update c1.pc (.cta aliasProd0Cta) (some (.ready .done))
        history := c1.history ++ [Occurrence.issued (.cta aliasProd0Cta) aliasSetFlag0Em]
        pending := [] } :=
    step.fire (l := l) (s := c1) (a := .cta aliasProd0Cta) (k := fun _ => .done)
      (by simp [c1, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg2
  set c2 := ({ mem := w.put s₀ aliasFlag0Addr (.of .nat 1)
               pc := Function.update c1.pc (.cta aliasProd0Cta) (some (.ready .done))
               history := c1.history ++ [Occurrence.issued (.cta aliasProd0Cta) aliasSetFlag0Em]
               pending := [] } : Config AliasPC)
  have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c2, c1] at hx; rcases hx with rfl | rfl <;> simp [Occurrence.event?, aliasSetFlag0Em]
  -- Step 3: cons idle segment -> waiting on aliasWaitFlag0Em
  have stp3 : step l c2 (.agent (.cta aliasConsCta))
      { mem := c2.mem
        pc := Function.update c2.pc (.cta aliasConsCta) (some (.waiting aliasWaitFlag0Em [] (fun _ => .s1)))
        history := c2.history ++ [Occurrence.segment (.cta aliasConsCta) ∅ ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c2) (a := .cta aliasConsCta) (pc := .s0)
      (seg := D4Geom.idleSeg aliasConsCta) (mem := c2.mem)
      (by simp [c2, c1, Function.update_of_ne hne0c.symm, c0, Launch.initial, l, negAliasedChunkLaunch])
      (by simp [l, negAliasedChunkLaunch, hne0c', hne1c']) rfl
      (fun _ hm => by rcases hm with hR | hW <;> simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at *)
      (by simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg])
    simpa [l, negAliasedChunkLaunch, hne0c', hne1c', Next.cursor, D4Geom.idleSeg, D4Geom.mkGlobalSeg] using h
  set c3 := ({ mem := c2.mem
               pc := Function.update c2.pc (.cta aliasConsCta) (some (.waiting aliasWaitFlag0Em [] (fun _ => .s1)))
               history := c2.history ++ [Occurrence.segment (.cta aliasConsCta) ∅ ∅]
               pending := [] } : Config AliasPC)
  have hno3 : ∀ x ∈ c3.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c3] at hx; rcases hx with hx | rfl
    · exact hno2 x hx
    · simp [Occurrence.event?]
  -- Step 4: cons fires aliasWaitFlag0Em (succeeds because flagAddr 0 0 = 1!)
  have hflag1 : c3.mem.cell aliasFlag0Addr = .of .nat 1 := by
    change (w.put s₀ aliasFlag0Addr (.of .nat 1)).cell aliasFlag0Addr = .of .nat 1
    exact w.read_same s₀ aliasFlag0Addr (.of .nat 1)
  have fg4 : FireGroup l (.cta aliasConsCta) c3.toMachine [aliasWaitFlag0Em]
      { mem := c3.mem
        history := c3.history ++ [Occurrence.issued (.cta aliasConsCta) aliasWaitFlag0Em]
        pending := [] } [some (.of .nat 1)] := by
    refine FireGroup.cons ?_ (fun _ q _ _ => no_inFlight_of_no_init hno3 q)
      (no_pendingFence_of_nil rfl _) ?_ (FireGroup.nil _)
    · intro _ q _ hq
      simp [aliasWaitFlag0Em, Event.accesses] at hq
      rw [hq.2.1]; simp [AccessibleAt, Accessible, aliasWaitFlag0Em, aliasConsCta, ringCta, Agent.rankOf, aliasFlag0Addr, D4Geom.flagAddr]
    · apply Fire.wait (old := 1)
      · simp [Machine.count?, hflag1]
      · simp [Cmp.holds]
  have stp4 : step l c3 (.agent (.cta aliasConsCta))
      { mem := c3.mem
        pc := Function.update c3.pc (.cta aliasConsCta) (some (.ready .s1))
        history := c3.history ++ [Occurrence.issued (.cta aliasConsCta) aliasWaitFlag0Em]
        pending := [] } :=
    step.fire (l := l) (s := c3) (a := .cta aliasConsCta) (k := fun _ => .s1)
      (by simp [c3, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg4
  set c4 := ({ mem := c3.mem
               pc := Function.update c3.pc (.cta aliasConsCta) (some (.ready .s1))
               history := c3.history ++ [Occurrence.issued (.cta aliasConsCta) aliasWaitFlag0Em]
               pending := [] } : Config AliasPC)
  have hno4 : ∀ x ∈ c4.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c4] at hx; rcases hx with hx | rfl
    · exact hno3 x hx
    · simp [Occurrence.event?, aliasWaitFlag0Em]
  -- Step 5: cons plain-reads chunk 1's aliasGemm1Addr (history index 4)
  have stp5 : step l c4 (.agent (.cta aliasConsCta))
      { mem := c4.mem
        pc := Function.update c4.pc (.cta aliasConsCta) none
        history := c4.history ++ [Occurrence.segment (.cta aliasConsCta) {aliasGemm1Addr} ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c4) (a := .cta aliasConsCta) (pc := .s1)
      (seg := singleReadSeg aliasConsCta aliasGemm1Addr) (mem := c4.mem)
      (by simp [c4, Function.update_self])
      (by simp [l, negAliasedChunkLaunch, hne0c', hne1c']) rfl
      (fun addr hm => by
        rcases hm with hR | hW
        · simp only [singleReadSeg, D4Geom.mkGlobalSeg, Set.mem_singleton_iff] at hR; subst hR
          exact ⟨by simp [AccessibleAt, Accessible, aliasConsCta, ringCta, Agent.rankOf, aliasGemm1Addr, D4Geom.gemmAddr],
                 no_inFlight_of_no_init hno4 _⟩
        · simp [singleReadSeg, D4Geom.mkGlobalSeg] at hW)
      (by simp [singleReadSeg, D4Geom.mkGlobalSeg])
    simpa [l, negAliasedChunkLaunch, hne0c', hne1c', Next.cursor, singleReadSeg, D4Geom.mkGlobalSeg] using h
  set c5 := ({ mem := c4.mem
               pc := Function.update c4.pc (.cta aliasConsCta) none
               history := c4.history ++ [Occurrence.segment (.cta aliasConsCta) {aliasGemm1Addr} ∅]
               pending := [] } : Config AliasPC)
  have hno5 : ∀ x ∈ c5.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c5] at hx; rcases hx with hx | rfl
    · exact hno4 x hx
    · simp [Occurrence.event?]
  -- Step 6: prod1 plain-writes chunk 1's aliasGemm1Addr (history index 5)
  let segP1 := singleWriteSeg aliasProd1Cta aliasGemm1Addr (.of .fp16 (some 5))
  have stp6 : step l c5 (.agent (.cta aliasProd1Cta))
      { mem := { c5.mem with cell := fun p => if (p == aliasGemm1Addr) then .of .fp16 (some 5) else c5.mem.cell p }
        pc := Function.update c5.pc (.cta aliasProd1Cta) none
        history := c5.history ++ [Occurrence.segment (.cta aliasProd1Cta) ∅ {p | (p == aliasGemm1Addr) = true}]
        pending := [] } := by
    have h := step.segment (l := l) (s := c5) (a := .cta aliasProd1Cta) (pc := .s0) (seg := segP1)
      (by simp [c5, c4, c3, c2, c1, Function.update_of_ne hne1c, Function.update_of_ne hne01.symm,
                c0, Launch.initial, l, negAliasedChunkLaunch])
      (by simp [l, negAliasedChunkLaunch, hne10', segP1]) rfl
      (fun addr hm => by
        rcases hm with hR | hW
        · cases hR
        · simp only [segP1, singleWriteSeg, D4Geom.mkGlobalSeg, Set.mem_setOf_eq, beq_iff_eq] at hW
          subst hW
          exact ⟨by simp [AccessibleAt, Accessible, aliasProd1Cta, prodCta, Agent.rankOf, aliasGemm1Addr, D4Geom.gemmAddr],
                 no_inFlight_of_no_init hno5 _⟩)
      rfl
    simpa [l, negAliasedChunkLaunch, hne10', Next.cursor, segP1, singleWriteSeg, D4Geom.mkGlobalSeg] using h
  set c6 := ({ mem := { c5.mem with cell := fun p => if (p == aliasGemm1Addr) then .of .fp16 (some 5) else c5.mem.cell p }
               pc := Function.update c5.pc (.cta aliasProd1Cta) none
               history := c5.history ++ [Occurrence.segment (.cta aliasProd1Cta) ∅ {p | (p == aliasGemm1Addr) = true}]
               pending := [] } : Config AliasPC)
  have hrun : Run l c0
      [.agent (.cta aliasProd0Cta), .agent (.cta aliasProd0Cta),
       .agent (.cta aliasConsCta), .agent (.cta aliasConsCta),
       .agent (.cta aliasConsCta), .agent (.cta aliasProd1Cta)] c6 :=
    .cons stp1 (.cons stp2 (.cons stp3 (.cons stp4 (.cons stp5 (.cons stp6 (.nil _))))))
  apply hdrf _ _ hrun
  refine ⟨4, 5,
    Occurrence.segment (.cta aliasConsCta) {aliasGemm1Addr} ∅,
    Occurrence.segment (.cta aliasProd1Cta) ∅ {p | (p == aliasGemm1Addr) = true},
    aliasGemm1Addr, .load, .store, .plain, .plain,
    by decide, rfl, rfl,
    by simp [Occurrence.access], by simp [Occurrence.access],
    Or.inr rfl, plain_write_not_atomic _ _, ?_⟩
  intro hb
  have hdir : DirectHB l c6.history aliasGemm1Addr 4 5 := by
    cases hb with
    | single d => exact d
    | tail hb' d =>
      have h1 := hb_lt_neg hb'
      have h2 := directHB_lt d
      omega
  rcases hdir with ⟨x, y, hx, hy, _, hcase⟩
  simp [c6, c5, c4, c3, c2, c1] at hx hy; subst hx; subst hy
  rcases hcase with ⟨a, ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hce | hbc | hqc
  · simp [Occurrence.program?] at ha1 ha2; exact hne1c (ha2.trans ha1.symm)
  · rcases hre with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, h0, _⟩
    simp [c6, c5, c4, c3, c2, c1, Occurrence.event?] at h0
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · rcases hce with ⟨_, _, _, _, _, _, _, _, _, _, h0, _⟩
    simp [c6, c5, c4, c3, c2, c1, Occurrence.event?] at h0
  · rcases hbc with ⟨_, _, _, _, _, _, h0, _⟩
    simp [c6, c5, c4, c3, c2, c1] at h0
  · rcases hqc with ⟨_, _, _, _, _, _, _, _, h0, _⟩
    simp [c6, c5, c4, c3, c2, c1] at h0

/-! ## Negative 4: Hardcoded 2-Rank Ring Wrap Fails on `num_ranks = 4` -/

/-- Broken 2-rank ring reduction order hardcoded to `(seg + 1) % 2` and `seg % 2` on 4 ranks. -/
def broken2RankOrder4 (seg : Fin negGeom4x6.numRanks) : ReduceOrder (Fin negGeom4x6.numRanks) :=
  .add (.input ⟨(seg.val + 1) % 2, by have : (seg.val + 1) % 2 < 2 := Nat.mod_lt _ (by decide); exact Nat.lt_trans this (by decide)⟩)
       (.input ⟨seg.val % 2, by have : seg.val % 2 < 2 := Nat.mod_lt _ (by decide); exact Nat.lt_trans this (by decide)⟩)

/-- Negative 4: a hardcoded 2-rank ring wrap on `num_ranks = 4` fails `ReduceOrder.Covers`
for every segment `seg : Fin 4` AND computes `4 ≠ 8 = Reference.output` on exact unit inputs. -/
theorem wrong_ring_wrap_breaks_covers :
    (∀ seg : Fin negGeom4x6.numRanks, ¬ (broken2RankOrder4 seg).Covers) ∧
    (broken2RankOrder4 ⟨0, by decide⟩).eval
      (fun q => ∑ k : Fin negGeom4x6.topk, unitVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩) ≠
    Reference.output (fun r _ => negGeom4x6.ringReduceOrder r) (negGeom4x6.toRefRows unitVals4x6)
      ⟨0, by decide⟩ (⟨0, by decide⟩, negGeom4x6.flatCol ⟨0, by decide⟩ ⟨0, by decide⟩) := by
  constructor
  · intro seg hcov
    have hmem : (⟨2, by decide⟩ : Fin negGeom4x6.numRanks) ∈ (broken2RankOrder4 seg).leaves :=
      (hcov.2 ⟨2, by decide⟩).mpr (Finset.mem_univ _)
    simp only [broken2RankOrder4, ReduceOrder.leaves, List.mem_append, List.mem_singleton] at hmem
    rcases hmem with h1 | h2
    · have hv := congrArg Fin.val h1; dsimp at hv; omega
    · have hv := congrArg Fin.val h2; dsimp at hv; omega
  · rw [negGeom4x6.refOutput_eq_sum (fun r _ => negGeom4x6.ringReduceOrder r) unitVals4x6
        ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
        (negGeom4x6.ringReduceOrder_covers ⟨0, by decide⟩)]
    have hL : (broken2RankOrder4 ⟨0, by decide⟩).eval
        (fun q => ∑ k : Fin negGeom4x6.topk, unitVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩) = 4 := by
      change (∑ _ : Fin 2, (1 : ℝ)) + (∑ _ : Fin 2, (1 : ℝ)) = 4
      norm_num
    have hR : (∑ q : Fin negGeom4x6.numRanks, ∑ k : Fin negGeom4x6.topk,
        unitVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩) = 8 := by
      change (∑ _ : Fin 4, ∑ _ : Fin 2, (1 : ℝ)) = 8
      norm_num
    rw [hL, hR]; norm_num

/-! ## Negative 5: Unrepaired `.release` `rs_counter` RMW on 4-Rank, 2-Chunk, 6-CTA/Rank Geometry -/

private def negWeakCta0 : Cta := ringCta negGeom4x6 ⟨0, by decide⟩ ⟨0, by decide⟩
private def negWeakCta5 : Cta := ringCta negGeom4x6 ⟨0, by decide⟩ ⟨5, by decide⟩
private def negWeakPeer : Cta := ringCta negGeom4x6 ⟨1, by decide⟩ ⟨0, by decide⟩

private def negWeakBufAddr : Addr :=
  negGeom4x6.symmBufAddr ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩

private def negWeakCntAddr : Addr :=
  negGeom4x6.rsCntAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨3, by decide⟩

private def negWeakSigAddr : Addr :=
  negGeom4x6.symmSigAddr ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨3, by decide⟩

/-- Buggy `.atomic .sys .release` counter RMW (missing `.acquire`, matching upstream `moe_reduce_rs.py:723`). -/
private def negWeakCntEm (c : Cta) : Emission :=
  ⟨.cta c, .bump ⟨.word negWeakCntAddr, .add, 1, .atomic .sys .release⟩, .noValue⟩

private def negWeakFenceEm : Emission :=
  ⟨.cta negWeakCta5, .fence (.shmem .release), .noValue⟩

private def negWeakSigSetEm : Emission :=
  ⟨.cta negWeakCta5, .bump ⟨.word negWeakSigAddr, .set, 1, .shmem .release⟩, .noValue⟩

private def negWeakSigWaitEm : Emission :=
  ⟨.cta negWeakPeer, .wait (.word negWeakSigAddr) .eq 1 (.shmem .acquire), .noValue⟩

private inductive WeakPC : Type where
  | s0 | s1 | s2 | done
  deriving DecidableEq

/-- 4-rank, 2-chunk, 6-CTA/rank launch reproducing the unrepaired `.atomic .sys .release`
`rs_counter` RMW between CTA `0` and CTA `5` (the elected signaller) on rank `0`, and peer
rank `1` CTA `0` reading `symmBufAddr` after `signal_wait_until`. -/
def negWeakCounterLaunch (reach : ShmemReach) (w : CellWrites) : Launch WeakPC where
  program a :=
    if a == .cta negWeakCta0 then
      { segment := fun pc => match pc with
          | .s0 => singleWriteSeg negWeakCta0 negWeakBufAddr (.of .fp16 (some 3))
          | _ => D4Geom.idleSeg negWeakCta0
        next := fun pc _ => match pc with
          | .s0 => .emitGroup (negWeakCntEm negWeakCta0) [] (fun _ => .done)
          | _ => .finish }
    else if a == .cta negWeakCta5 then
      { segment := fun _ => D4Geom.idleSeg negWeakCta5
        next := fun pc _ => match pc with
          | .s0 => .emitGroup (negWeakCntEm negWeakCta5) [] (fun _ => .s1)
          | .s1 => .emitGroup negWeakFenceEm [] (fun _ => .s2)
          | .s2 => .emitGroup negWeakSigSetEm [] (fun _ => .done)
          | .done => .finish }
    else if a == .cta negWeakPeer then
      { segment := fun pc => match pc with
          | .s1 => singleReadSeg negWeakPeer negWeakBufAddr
          | _ => D4Geom.idleSeg negWeakPeer
        next := fun pc _ => match pc with
          | .s0 => .emitGroup negWeakSigWaitEm [] (fun _ => .s1)
          | _ => .finish }
    else
      { segment := fun _ => { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  start a :=
    if a == .cta negWeakCta0 || a == .cta negWeakCta5 || a == .cta negWeakPeer then
      some .s0
    else none
  symm := D4Geom.isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem negWeakCounterLaunch_sound (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (negWeakCounterLaunch reach w) := by
  apply simpleSoundLaunch
  · intro a pc σ τ
    simp only [negWeakCounterLaunch]
    split <;> [rfl; (split <;> [rfl; (split <;> rfl)])]
  · intro a pc
    simp only [negWeakCounterLaunch]
    split
    · cases pc <;> first | exact singleWriteSeg_sound negWeakCta0 negWeakBufAddr _ ⟨1, rfl⟩ | exact D4Geom.idleSeg_footprintSound _
    · split
      · exact D4Geom.idleSeg_footprintSound _
      · split
        · cases pc <;> first | exact singleReadSeg_sound negWeakPeer negWeakBufAddr | exact D4Geom.idleSeg_footprintSound _
        · exact noopSeg_sound a
  · intro a c hstart hcta
    simp only [negWeakCounterLaunch, Option.isSome] at hstart
    by_cases h0 : a = .cta negWeakCta0
    · subst h0; simp [Agent.cta?] at hcta; subst hcta; rfl
    · by_cases h5 : a = .cta negWeakCta5
      · subst h5; simp [Agent.cta?] at hcta; subst hcta; rfl
      · by_cases hp : a = .cta negWeakPeer
        · subst hp; simp [Agent.cta?] at hcta; subst hcta; rfl
        · simp [h0, h5, hp] at hstart
  · intro _; rfl
  · intro a pc s h t k hnx
    simp only [negWeakCounterLaunch] at hnx
    by_cases h0 : a = .cta negWeakCta0
    · subst h0; simp at hnx
      cases pc <;> simp at hnx
      obtain ⟨rfl, rfl, _⟩ := hnx
      exact ⟨rfl, rfl, fun b hb => by simp [negWeakCntEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
             fun _ _ _ _ hw => by simp [negWeakCntEm] at hw, fun _ hi => by simp [negWeakCntEm] at hi⟩
    · by_cases h5 : a = .cta negWeakCta5
      · subst h5; have hne : negWeakCta5 ≠ negWeakCta0 := by decide
        simp [hne] at hnx
        cases pc <;> simp at hnx <;>
          (obtain ⟨rfl, rfl, _⟩ := hnx
           exact ⟨rfl, rfl,
             fun b hb => by simp [negWeakCntEm, negWeakFenceEm, negWeakSigSetEm, Event.bump?] at hb; try (subst hb; simp [Counter.IsBarrier]),
             fun _ _ _ _ hw => by simp [negWeakCntEm, negWeakFenceEm, negWeakSigSetEm] at hw,
             fun _ hi => by simp [negWeakCntEm, negWeakFenceEm, negWeakSigSetEm] at hi⟩)
      · by_cases hp : a = .cta negWeakPeer
        · subst hp
          have hne0 : negWeakPeer ≠ negWeakCta0 := by decide
          have hne5 : negWeakPeer ≠ negWeakCta5 := by decide
          simp [hne0, hne5] at hnx
          cases pc <;> simp at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨rfl, rfl, fun b hb => by simp [negWeakSigWaitEm, Event.bump?] at hb,
                 fun _ _ _ _ hw => by simp [negWeakSigWaitEm] at hw; rw [← hw.1]; simp [Counter.IsBarrier],
                 fun _ hi => by simp [negWeakSigWaitEm] at hi⟩
        · simp [h0, h5, hp] at hnx

/-- Negative 5: weakening `rsCntAddr` RMW to `.atomic .sys .release` (missing `.acquire`)
on the 4-rank, 2-chunk, 6-CTA/rank geometry breaks the inter-CTA release-acquire chain
between CTA `0` and CTA `5`, yielding a concrete cross-rank `DataRace` on `symmBufAddr`
(`¬ DRF`) for every `reach` (including `.ownRank`). -/
theorem unrepaired_6cta_ring_counter_not_drf (reach : ShmemReach) (w : CellWrites) :
    ¬ DRF (negWeakCounterLaunch reach w) negZeroState := by
  intro hdrf
  let l := negWeakCounterLaunch reach w
  have hne05 : (.cta negWeakCta0 : Agent) ≠ .cta negWeakCta5 := by decide
  have hne0p : (.cta negWeakCta0 : Agent) ≠ .cta negWeakPeer := by decide
  have hne5p : (.cta negWeakCta5 : Agent) ≠ .cta negWeakPeer := by decide
  have hne50' : negWeakCta5 ≠ negWeakCta0 := by decide
  have hnep0' : negWeakPeer ≠ negWeakCta0 := by decide
  have hnep5' : negWeakPeer ≠ negWeakCta5 := by decide
  let c0 := l.initial negZeroState
  -- 0: CTA 0 plain-writes negWeakBufAddr
  let seg0 := singleWriteSeg negWeakCta0 negWeakBufAddr (.of .fp16 (some 3))
  have stp1 : step l c0 (.agent (.cta negWeakCta0))
      { mem := { negZeroState with cell := fun p => if (p == negWeakBufAddr) then .of .fp16 (some 3) else negZeroState.cell p }
        pc := Function.update c0.pc (.cta negWeakCta0) (some (.waiting (negWeakCntEm negWeakCta0) [] (fun _ => .done)))
        history := [Occurrence.segment (.cta negWeakCta0) ∅ {p | (p == negWeakBufAddr) = true}]
        pending := [] } := by
    have h := step.segment (l := l) (s := c0) (a := .cta negWeakCta0) (pc := .s0) (seg := seg0)
      (by simp [c0, Launch.initial, l, negWeakCounterLaunch])
      (by simp [l, negWeakCounterLaunch, seg0]) rfl
      (fun addr hm => by
        rcases hm with hR | hW
        · cases hR
        · simp only [seg0, singleWriteSeg, D4Geom.mkGlobalSeg, Set.mem_setOf_eq, beq_iff_eq] at hW; subst hW
          exact ⟨by simp [AccessibleAt, Accessible, l, negWeakCounterLaunch, D4Geom.isSymm, negWeakBufAddr, D4Geom.symmBufAddr],
                 by simp [c0, Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩)
      rfl
    simpa [c0, Launch.initial, l, negWeakCounterLaunch, Next.cursor, seg0, singleWriteSeg, D4Geom.mkGlobalSeg] using h
  set c1 := ({ mem := { negZeroState with cell := fun p => if (p == negWeakBufAddr) then .of .fp16 (some 3) else negZeroState.cell p }
               pc := Function.update c0.pc (.cta negWeakCta0) (some (.waiting (negWeakCntEm negWeakCta0) [] (fun _ => .done)))
               history := [Occurrence.segment (.cta negWeakCta0) ∅ {p | (p == negWeakBufAddr) = true}]
               pending := [] } : Config WeakPC)
  -- 1: CTA 0 bumps negWeakCntAddr with .atomic .sys .release
  have hcnt0 : c1.mem.cell negWeakCntAddr = .of .nat 0 := by
    simp [c1, negZeroState, negWeakCntAddr, D4Geom.rsCntAddr, negWeakBufAddr, D4Geom.symmBufAddr]
  have fg2 : FireGroup l (.cta negWeakCta0) c1.toMachine [negWeakCntEm negWeakCta0]
      { mem := w.put c1.mem negWeakCntAddr (.of .nat 1)
        history := c1.history ++ [Occurrence.issued (.cta negWeakCta0) (negWeakCntEm negWeakCta0)]
        pending := [] } [some (.of .nat 0)] := by
    refine FireGroup.cons ?_ (fun _ q _ _ => no_inFlight_of_no_init (by intro x hx; simp [c1] at hx; subst hx; simp [Occurrence.event?]) q)
      (no_pendingFence_of_nil rfl _) ?_ (FireGroup.nil _)
    · intro _ q _ hq
      simp [negWeakCntEm, Event.accesses, Bump.accesses] at hq
      rw [hq.2.1]; simp [AccessibleAt, Accessible, negWeakCntEm, negWeakCta0, ringCta, Agent.rankOf, negWeakCntAddr, D4Geom.rsCntAddr]
    · apply Fire.bump (old := 0)
      intro _
      simp [Machine.count?, hcnt0]
  have stp2 : step l c1 (.agent (.cta negWeakCta0))
      { mem := w.put c1.mem negWeakCntAddr (.of .nat 1)
        pc := Function.update c1.pc (.cta negWeakCta0) (some (.ready .done))
        history := c1.history ++ [Occurrence.issued (.cta negWeakCta0) (negWeakCntEm negWeakCta0)]
        pending := [] } :=
    step.fire (l := l) (s := c1) (a := .cta negWeakCta0) (k := fun _ => .done)
      (by simp [c1, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg2
  set c2 := ({ mem := w.put c1.mem negWeakCntAddr (.of .nat 1)
               pc := Function.update c1.pc (.cta negWeakCta0) (some (.ready .done))
               history := c1.history ++ [Occurrence.issued (.cta negWeakCta0) (negWeakCntEm negWeakCta0)]
               pending := [] } : Config WeakPC)
  have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c2, c1] at hx; rcases hx with rfl | rfl <;> simp [Occurrence.event?, negWeakCntEm]
  -- 2: CTA 5 idle segment -> waiting on negWeakCntEm negWeakCta5
  have stp3 : step l c2 (.agent (.cta negWeakCta5))
      { mem := c2.mem
        pc := Function.update c2.pc (.cta negWeakCta5) (some (.waiting (negWeakCntEm negWeakCta5) [] (fun _ => .s1)))
        history := c2.history ++ [Occurrence.segment (.cta negWeakCta5) ∅ ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c2) (a := .cta negWeakCta5) (pc := .s0)
      (seg := D4Geom.idleSeg negWeakCta5) (mem := c2.mem)
      (by simp [c2, c1, Function.update_of_ne hne05.symm, c0, Launch.initial, l, negWeakCounterLaunch])
      (by simp [l, negWeakCounterLaunch, hne50']) rfl
      (fun _ hm => by rcases hm with hR | hW <;> simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at *)
      (by simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg])
    simpa [l, negWeakCounterLaunch, hne50', Next.cursor, D4Geom.idleSeg, D4Geom.mkGlobalSeg] using h
  set c3 := ({ mem := c2.mem
               pc := Function.update c2.pc (.cta negWeakCta5) (some (.waiting (negWeakCntEm negWeakCta5) [] (fun _ => .s1)))
               history := c2.history ++ [Occurrence.segment (.cta negWeakCta5) ∅ ∅]
               pending := [] } : Config WeakPC)
  have hno3 : ∀ x ∈ c3.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c3] at hx; rcases hx with hx | rfl
    · exact hno2 x hx
    · simp [Occurrence.event?]
  -- 3: CTA 5 bumps negWeakCntAddr with .atomic .sys .release (missing acquire!)
  have hcnt1 : c3.mem.cell negWeakCntAddr = .of .nat 1 := by
    change (w.put c1.mem negWeakCntAddr (.of .nat 1)).cell negWeakCntAddr = .of .nat 1
    exact w.read_same _ _ _
  have fg4 : FireGroup l (.cta negWeakCta5) c3.toMachine [negWeakCntEm negWeakCta5]
      { mem := w.put c3.mem negWeakCntAddr (.of .nat 2)
        history := c3.history ++ [Occurrence.issued (.cta negWeakCta5) (negWeakCntEm negWeakCta5)]
        pending := [] } [some (.of .nat 1)] := by
    refine FireGroup.cons ?_ (fun _ q _ _ => no_inFlight_of_no_init hno3 q)
      (no_pendingFence_of_nil rfl _) ?_ (FireGroup.nil _)
    · intro _ q _ hq
      simp [negWeakCntEm, Event.accesses, Bump.accesses] at hq
      rw [hq.2.1]; simp [AccessibleAt, Accessible, negWeakCntEm, negWeakCta5, ringCta, Agent.rankOf, negWeakCntAddr, D4Geom.rsCntAddr]
    · apply Fire.bump (old := 1)
      intro _
      simp [Machine.count?, hcnt1]
  have stp4 : step l c3 (.agent (.cta negWeakCta5))
      { mem := w.put c3.mem negWeakCntAddr (.of .nat 2)
        pc := Function.update c3.pc (.cta negWeakCta5) (some (.ready .s1))
        history := c3.history ++ [Occurrence.issued (.cta negWeakCta5) (negWeakCntEm negWeakCta5)]
        pending := [] } :=
    step.fire (l := l) (s := c3) (a := .cta negWeakCta5) (k := fun _ => .s1)
      (by simp [c3, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg4
  set c4 := ({ mem := w.put c3.mem negWeakCntAddr (.of .nat 2)
               pc := Function.update c3.pc (.cta negWeakCta5) (some (.ready .s1))
               history := c3.history ++ [Occurrence.issued (.cta negWeakCta5) (negWeakCntEm negWeakCta5)]
               pending := [] } : Config WeakPC)
  have hno4 : ∀ x ∈ c4.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c4] at hx; rcases hx with hx | rfl
    · exact hno3 x hx
    · simp [Occurrence.event?, negWeakCntEm]
  -- 4: CTA 5 idle segment -> waiting on negWeakFenceEm
  have stp5 : step l c4 (.agent (.cta negWeakCta5))
      { mem := c4.mem
        pc := Function.update c4.pc (.cta negWeakCta5) (some (.waiting negWeakFenceEm [] (fun _ => .s2)))
        history := c4.history ++ [Occurrence.segment (.cta negWeakCta5) ∅ ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c4) (a := .cta negWeakCta5) (pc := .s1)
      (seg := D4Geom.idleSeg negWeakCta5) (mem := c4.mem)
      (by simp [c4, Function.update_self])
      (by simp [l, negWeakCounterLaunch, hne50']) rfl
      (fun _ hm => by rcases hm with hR | hW <;> simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at *)
      (by simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg])
    simpa [l, negWeakCounterLaunch, hne50', Next.cursor, D4Geom.idleSeg, D4Geom.mkGlobalSeg] using h
  set c5 := ({ mem := c4.mem
               pc := Function.update c4.pc (.cta negWeakCta5) (some (.waiting negWeakFenceEm [] (fun _ => .s2)))
               history := c4.history ++ [Occurrence.segment (.cta negWeakCta5) ∅ ∅]
               pending := [] } : Config WeakPC)
  have hno5 : ∀ x ∈ c5.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c5] at hx; rcases hx with hx | rfl
    · exact hno4 x hx
    · simp [Occurrence.event?]
  -- 5: CTA 5 fires negWeakFenceEm
  have fg6 : FireGroup l (.cta negWeakCta5) c5.toMachine [negWeakFenceEm]
      { mem := c5.mem
        history := c5.history ++ [Occurrence.issued (.cta negWeakCta5) negWeakFenceEm]
        pending := [] } [none] :=
    FireGroup.cons (fun _ _ _ hq => by simp [negWeakFenceEm, Event.accesses] at hq)
      (fun _ q _ _ => no_inFlight_of_no_init hno5 q) (no_pendingFence_of_nil rfl _)
      (Fire.fence _ _) (FireGroup.nil _)
  have stp6 : step l c5 (.agent (.cta negWeakCta5))
      { mem := c5.mem
        pc := Function.update c5.pc (.cta negWeakCta5) (some (.ready .s2))
        history := c5.history ++ [Occurrence.issued (.cta negWeakCta5) negWeakFenceEm]
        pending := [] } :=
    step.fire (l := l) (s := c5) (a := .cta negWeakCta5) (k := fun _ => .s2)
      (by simp [c5, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg6
  set c6 := ({ mem := c5.mem
               pc := Function.update c5.pc (.cta negWeakCta5) (some (.ready .s2))
               history := c5.history ++ [Occurrence.issued (.cta negWeakCta5) negWeakFenceEm]
               pending := [] } : Config WeakPC)
  have hno6 : ∀ x ∈ c6.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c6] at hx; rcases hx with hx | rfl
    · exact hno5 x hx
    · simp [Occurrence.event?, negWeakFenceEm]
  -- 6: CTA 5 idle segment -> waiting on negWeakSigSetEm
  have stp7 : step l c6 (.agent (.cta negWeakCta5))
      { mem := c6.mem
        pc := Function.update c6.pc (.cta negWeakCta5) (some (.waiting negWeakSigSetEm [] (fun _ => .done)))
        history := c6.history ++ [Occurrence.segment (.cta negWeakCta5) ∅ ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c6) (a := .cta negWeakCta5) (pc := .s2)
      (seg := D4Geom.idleSeg negWeakCta5) (mem := c6.mem)
      (by simp [c6, Function.update_self])
      (by simp [l, negWeakCounterLaunch, hne50']) rfl
      (fun _ hm => by rcases hm with hR | hW <;> simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at *)
      (by simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg])
    simpa [l, negWeakCounterLaunch, hne50', Next.cursor, D4Geom.idleSeg, D4Geom.mkGlobalSeg] using h
  set c7 := ({ mem := c6.mem
               pc := Function.update c6.pc (.cta negWeakCta5) (some (.waiting negWeakSigSetEm [] (fun _ => .done)))
               history := c6.history ++ [Occurrence.segment (.cta negWeakCta5) ∅ ∅]
               pending := [] } : Config WeakPC)
  have hno7 : ∀ x ∈ c7.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c7] at hx; rcases hx with hx | rfl
    · exact hno6 x hx
    · simp [Occurrence.event?]
  -- 7: CTA 5 fires negWeakSigSetEm (sets symmSigAddr := 1)
  have fg8 : FireGroup l (.cta negWeakCta5) c7.toMachine [negWeakSigSetEm]
      { mem := w.put c7.mem negWeakSigAddr (.of .nat 1)
        history := c7.history ++ [Occurrence.issued (.cta negWeakCta5) negWeakSigSetEm]
        pending := [] } [none] := by
    refine FireGroup.cons ?_ (fun _ q _ _ => no_inFlight_of_no_init hno7 q)
      (no_pendingFence_of_nil rfl _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _)
    intro _ q _ hq
    simp [negWeakSigSetEm, Event.accesses, Bump.accesses] at hq
    rw [hq.2.1]; simp [AccessibleAt, Accessible, l, negWeakCounterLaunch, D4Geom.isSymm, negWeakSigAddr, D4Geom.symmSigAddr]
  have stp8 : step l c7 (.agent (.cta negWeakCta5))
      { mem := w.put c7.mem negWeakSigAddr (.of .nat 1)
        pc := Function.update c7.pc (.cta negWeakCta5) (some (.ready .done))
        history := c7.history ++ [Occurrence.issued (.cta negWeakCta5) negWeakSigSetEm]
        pending := [] } :=
    step.fire (l := l) (s := c7) (a := .cta negWeakCta5) (k := fun _ => .done)
      (by simp [c7, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg8
  set c8 := ({ mem := w.put c7.mem negWeakSigAddr (.of .nat 1)
               pc := Function.update c7.pc (.cta negWeakCta5) (some (.ready .done))
               history := c7.history ++ [Occurrence.issued (.cta negWeakCta5) negWeakSigSetEm]
               pending := [] } : Config WeakPC)
  have hno8 : ∀ x ∈ c8.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c8] at hx; rcases hx with hx | rfl
    · exact hno7 x hx
    · simp [Occurrence.event?, negWeakSigSetEm]
  -- 8: Peer rank 1 CTA 0 idle segment -> waiting on negWeakSigWaitEm
  have stp9 : step l c8 (.agent (.cta negWeakPeer))
      { mem := c8.mem
        pc := Function.update c8.pc (.cta negWeakPeer) (some (.waiting negWeakSigWaitEm [] (fun _ => .s1)))
        history := c8.history ++ [Occurrence.segment (.cta negWeakPeer) ∅ ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c8) (a := .cta negWeakPeer) (pc := .s0)
      (seg := D4Geom.idleSeg negWeakPeer) (mem := c8.mem)
      (by simp [c8, c7, c6, c5, c4, c3, c2, c1, Function.update_of_ne hne5p.symm,
                Function.update_of_ne hne0p.symm, c0, Launch.initial, l, negWeakCounterLaunch])
      (by simp [l, negWeakCounterLaunch, hnep0', hnep5']) rfl
      (fun _ hm => by rcases hm with hR | hW <;> simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg] at *)
      (by simp [D4Geom.idleSeg, D4Geom.mkGlobalSeg])
    simpa [l, negWeakCounterLaunch, hnep0', hnep5', Next.cursor, D4Geom.idleSeg, D4Geom.mkGlobalSeg] using h
  set c9 := ({ mem := c8.mem
               pc := Function.update c8.pc (.cta negWeakPeer) (some (.waiting negWeakSigWaitEm [] (fun _ => .s1)))
               history := c8.history ++ [Occurrence.segment (.cta negWeakPeer) ∅ ∅]
               pending := [] } : Config WeakPC)
  have hno9 : ∀ x ∈ c9.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c9] at hx; rcases hx with hx | rfl
    · exact hno8 x hx
    · simp [Occurrence.event?]
  -- 9: Peer rank 1 CTA 0 fires negWeakSigWaitEm
  have hsig1 : c9.mem.cell negWeakSigAddr = .of .nat 1 := by
    change (w.put c7.mem negWeakSigAddr (.of .nat 1)).cell negWeakSigAddr = .of .nat 1
    exact w.read_same _ _ _
  have fg10 : FireGroup l (.cta negWeakPeer) c9.toMachine [negWeakSigWaitEm]
      { mem := c9.mem
        history := c9.history ++ [Occurrence.issued (.cta negWeakPeer) negWeakSigWaitEm]
        pending := [] } [some (.of .nat 1)] := by
    refine FireGroup.cons ?_ (fun _ q _ _ => no_inFlight_of_no_init hno9 q)
      (no_pendingFence_of_nil rfl _) ?_ (FireGroup.nil _)
    · intro _ q _ hq
      simp [negWeakSigWaitEm, Event.accesses] at hq
      rw [hq.2.1]; simp [AccessibleAt, Accessible, l, negWeakCounterLaunch, D4Geom.isSymm, negWeakSigAddr, D4Geom.symmSigAddr]
    · apply Fire.wait (old := 1)
      · simp [Machine.count?, hsig1]
      · simp [Cmp.holds]
  have stp10 : step l c9 (.agent (.cta negWeakPeer))
      { mem := c9.mem
        pc := Function.update c9.pc (.cta negWeakPeer) (some (.ready .s1))
        history := c9.history ++ [Occurrence.issued (.cta negWeakPeer) negWeakSigWaitEm]
        pending := [] } :=
    step.fire (l := l) (s := c9) (a := .cta negWeakPeer) (k := fun _ => .s1)
      (by simp [c9, Function.update_self]) (by intro x hx; simp at hx; subst hx; rfl) fg10
  set c10 := ({ mem := c9.mem
                pc := Function.update c9.pc (.cta negWeakPeer) (some (.ready .s1))
                history := c9.history ++ [Occurrence.issued (.cta negWeakPeer) negWeakSigWaitEm]
                pending := [] } : Config WeakPC)
  have hno10 : ∀ x ∈ c10.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c10] at hx; rcases hx with hx | rfl
    · exact hno9 x hx
    · simp [Occurrence.event?, negWeakSigWaitEm]
  -- 10: Peer rank 1 CTA 0 plain-reads negWeakBufAddr (history index 10)
  have stp11 : step l c10 (.agent (.cta negWeakPeer))
      { mem := c10.mem
        pc := Function.update c10.pc (.cta negWeakPeer) none
        history := c10.history ++ [Occurrence.segment (.cta negWeakPeer) {negWeakBufAddr} ∅]
        pending := [] } := by
    have h := step.segment (l := l) (s := c10) (a := .cta negWeakPeer) (pc := .s1)
      (seg := singleReadSeg negWeakPeer negWeakBufAddr) (mem := c10.mem)
      (by simp [c10, Function.update_self])
      (by simp [l, negWeakCounterLaunch, hnep0', hnep5']) rfl
      (fun addr hm => by
        rcases hm with hR | hW
        · simp only [singleReadSeg, D4Geom.mkGlobalSeg, Set.mem_singleton_iff] at hR; subst hR
          exact ⟨by simp [AccessibleAt, Accessible, l, negWeakCounterLaunch, D4Geom.isSymm, negWeakBufAddr, D4Geom.symmBufAddr],
                 no_inFlight_of_no_init hno10 _⟩
        · simp [singleReadSeg, D4Geom.mkGlobalSeg] at hW)
      (by simp [singleReadSeg, D4Geom.mkGlobalSeg])
    simpa [l, negWeakCounterLaunch, hnep0', hnep5', Next.cursor, singleReadSeg, D4Geom.mkGlobalSeg] using h
  set c11 := ({ mem := c10.mem
                pc := Function.update c10.pc (.cta negWeakPeer) none
                history := c10.history ++ [Occurrence.segment (.cta negWeakPeer) {negWeakBufAddr} ∅]
                pending := [] } : Config WeakPC)
  have hrun : Run l c0
      [.agent (.cta negWeakCta0), .agent (.cta negWeakCta0),
       .agent (.cta negWeakCta5), .agent (.cta negWeakCta5),
       .agent (.cta negWeakCta5), .agent (.cta negWeakCta5),
       .agent (.cta negWeakCta5), .agent (.cta negWeakCta5),
       .agent (.cta negWeakPeer), .agent (.cta negWeakPeer),
       .agent (.cta negWeakPeer)] c11 :=
    .cons stp1 (.cons stp2 (.cons stp3 (.cons stp4 (.cons stp5 (.cons stp6
      (.cons stp7 (.cons stp8 (.cons stp9 (.cons stp10 (.cons stp11 (.nil _)))))))))))
  -- Prove there is NO DirectHB edge out of {0, 1} to any index ≥ 2!
  have hno_escape : ∀ i j, (i = 0 ∨ i = 1) → DirectHB l c11.history negWeakBufAddr i j → j = 1 := by
    intro i j hi hdir
    rcases hdir with ⟨x, y, hx, hy, hlt, hcase⟩
    have hj_lt : j < 11 := by
      have : j < c11.history.length := by
        by_contra hge
        rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
      simpa [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] using this
    rcases hi with rfl | rfl
    · -- i = 0: segment of negWeakCta0, only PO edge is to j = 1
      simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hx; subst hx
      rcases hcase with ⟨a, ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hce | hbc | hqc
      · simp [Occurrence.program?] at ha1; subst ha1
        interval_cases j
        · rfl
        all_goals
          simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy
          subst hy
          simp [Occurrence.program?] at ha2
          first | exact (hne50' ha2).elim | exact (hnep0' ha2).elim
      · rcases hre with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, h0, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at h0
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?] at hev
      · rcases hce with ⟨_, _, _, _, _, _, _, _, _, _, h0, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at h0
      · rcases hbc with ⟨_, _, _, _, _, _, h0, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at h0
      · rcases hqc with ⟨_, _, _, _, _, _, _, _, h0, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at h0
    · -- i = 1: bump negWeakCntAddr .atomic .sys .release — NO outgoing DirectHB edge at all!
      exfalso
      simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hx; subst hx
      rcases hcase with ⟨a, ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨ae, be, cc, mm, hev1, hev2, hrel, _, hse⟩ | hce | hbc | hqc
      · simp [Occurrence.program?] at ha1; subst ha1
        interval_cases j <;> (
          simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy
          subst hy
          simp [Occurrence.program?] at ha2
          first | exact hne50' ha2 | exact hnep0' ha2)
      · rcases hre with ⟨c, _, _, _, _, _, _, hbar, _, _, _, _, _, _, _, h1, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?, negWeakCntEm] at h1
        rcases h1 with ⟨_, rfl, _⟩; exact hbar
      · simp [Occurrence.event?, negWeakCntEm] at hev
      · simp [Occurrence.event?, negWeakCntEm] at hev1; subst hev1
        simp [Event.releaseOf?] at hrel
        obtain ⟨rfl, rfl⟩ := hrel
        interval_cases j
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy; simp [Occurrence.event?] at hev2
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy
          simp [Occurrence.event?, negWeakCntEm] at hev2; subst hev2
          rcases hse with ⟨_, _, _, hrel', hacq, hpairs⟩
          simp [Event.releaseOf?] at hrel'; obtain ⟨rfl, rfl⟩ := hrel'
          simp [Event.acquireOf?] at hacq; obtain ⟨_, rfl⟩ := hacq
          simp [Mode.Pairs, MemOrder.acquires] at hpairs
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy; simp [Occurrence.event?] at hev2
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy
          simp [Occurrence.event?, negWeakFenceEm] at hev2; subst hev2
          rcases hse with ⟨_, _, _, _, hacq, _⟩
          simp [Event.acquireOf?] at hacq
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy; simp [Occurrence.event?] at hev2
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy
          simp [Occurrence.event?, negWeakSigSetEm] at hev2; subst hev2
          rcases hse with ⟨_, _, _, _, hacq, _⟩
          simp [Event.acquireOf?] at hacq
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy; simp [Occurrence.event?] at hev2
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy
          simp [Occurrence.event?, negWeakSigWaitEm] at hev2; subst hev2
          rcases hse with ⟨c₁, m₁, m₂, hrel', hacq', _⟩
          simp [Event.releaseOf?] at hrel'
          simp [Event.acquireOf?] at hacq'
          have := hrel'.1.trans hacq'.1.symm; cases this
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at hy; subst hy; simp [Occurrence.event?] at hev2
      · rcases hce with ⟨_, _, _, c, _, _, _, _, _, _, h1, hb1, hjw, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?, negWeakCntEm] at h1
        obtain ⟨rfl, rfl⟩ := h1; simp [Event.bump?] at hb1; rcases hb1 with ⟨rfl, _⟩
        interval_cases j
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?, negWeakCntEm] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?, negWeakFenceEm] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?, negWeakSigSetEm] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?, negWeakSigWaitEm, negWeakCntAddr, negWeakSigAddr, D4Geom.rsCntAddr, D4Geom.symmSigAddr] at hjw
        · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, Occurrence.event?] at hjw
      · rcases hbc with ⟨_, _, _, _, _, _, h1, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at h1
      · rcases hqc with ⟨_, _, _, _, _, _, _, _, h1, _⟩
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1] at h1
  apply hdrf _ _ hrun
  refine ⟨0, 10,
    Occurrence.segment (.cta negWeakCta0) ∅ {p | (p == negWeakBufAddr) = true},
    Occurrence.segment (.cta negWeakPeer) {negWeakBufAddr} ∅,
    negWeakBufAddr, .store, .load, .plain, .plain,
    by decide, rfl, rfl,
    by simp [Occurrence.access], by simp [Occurrence.access],
    Or.inl rfl, plain_write_not_atomic _ _, ?_⟩
  intro hb
  have h1 : ∀ k, HB l c11.history negWeakBufAddr 0 k → k = 1 := by
    intro k hbk
    induction hbk with
    | single d => exact hno_escape 0 _ (Or.inl rfl) d
    | tail _ d ih => exact hno_escape _ _ (Or.inr ih) d
  have := h1 10 hb
  omega

end

#axiomsClean negOverlapLaunch_sound
#axiomsClean overlapping_ring_cta_not_drf
#axiomsClean negMissingCtaLaunch_sound
#axiomsClean missing_ring_cta_breaks_post
#axiomsClean negAliasedChunkLaunch_sound
#axiomsClean aliased_chunk_signal_not_drf
#axiomsClean wrong_ring_wrap_breaks_covers
#axiomsClean negWeakCounterLaunch_sound
#axiomsClean unrepaired_6cta_ring_counter_not_drf

end VeriTile.Bench.MoeReduceRS.OtherGeomNegatives
