import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Raw `agentProgram` Lockstep Transfer for Scaled MoE D5 (`moe_reduce_ar`, `#188`)

Carries the parametric `P ≥ 1` CTA × `N_CHUNKS ∈ {1, 2}` (`twoChunks : Bool`) compiled
repaired consumer theorems from `ScaledConsumer` / `ScaledConsumerProofs` (`scaledLaunch`
over `ScaledPC` and `agentProgramLocal`) directly to the **raw `agentProgram` launch**
`scaledSourceLaunch P hP twoChunks w : Launch Cursor` executing
`RepairedSourceConsumer.arFixedBody` (`moe_reduce_ar_fixed.py:566-647`, BF16 cooperative
specialization) on raw `Cursor` states.

Proves via exact bidirectional lockstep simulation (`sim_run_backward`, `sim_run_forward`):
- `scaledSource_drf`: all-schedules `DRF` with zero `CountingEdge`s;
- `scaledSource_no_fault`: `¬ Fault` on every reachable prefix;
- `scaledSource_can_complete_from_every_prefix` and `scaledSource_completes`;
- `scaledSource_post`: universal S7.3 `Reference.output`, `symm_reduce_buffer`, and
  exterior frame preservation (`scaledPost`) on every completed schedule.

Instantiates explicit concrete corollaries for:
1. `multiChunk2x2_source_*`: `P = 2, N_CHUNKS = 2` (`N = 4`, 4 barrier phases `2, 4, 6, 8`);
2. `commSM32_1chunk_source_*`: `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = 32`,
   2 barrier phases `32, 64`);
3. `commSM32_2chunk_source_*`: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N = 64`,
   4 barrier phases `32, 64, 96, 128`). -/

namespace VeriTile.Bench.MoeReduceAR.ScaledRawTransfer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer

set_option linter.unusedVariables false

noncomputable section

/-- Raw `agentProgram`-backed launch of `RepairedSourceConsumer.arFixedBody` for arbitrary
grid width `P ≥ 1` CTAs per rank and `N_CHUNKS ∈ {1, 2}` (`twoChunks : Bool`), operating
directly on raw `Cursor` states with the exact same cooperative grid barrier roster
`gridRoster P`. -/
def scaledSourceLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  start a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < P then some RepairedSourceConsumer.arFixedBody.start else none else none
    | _ => none
  program a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < P then agentProgram (scaledArgs P ⟨r, hr⟩ ⟨p, hp⟩)
        else { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ },
               next := fun _ _ => .finish }
      else { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ },
             next := fun _ _ => .finish }
    | _ => { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ },
             next := fun _ _ => .finish }
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  cells := w
  roster c :=
    match c with
    | .rendezvous 0 => some (gridRoster P 0)
    | .rendezvous 2 => some (gridRoster P 1)
    | _ => none

theorem scaledSourceLaunch_start_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (scaledSourceLaunch P hP twoChunks w).start (cta r p) =
      some RepairedSourceConsumer.arFixedBody.start := by
  unfold scaledSourceLaunch cta
  dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem scaledSourceLaunch_program_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (scaledSourceLaunch P hP twoChunks w).program (cta r p) =
      agentProgram (scaledArgs P r p) := by
  unfold scaledSourceLaunch cta
  dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem scaledSourceLaunch_start_none_of_not_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) (a : Agent) (hna : ¬ ∃ (r : Fin 2) (p : Fin P), a = cta r p) :
    (scaledSourceLaunch P hP twoChunks w).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    match pid with
    | [p] =>
      unfold scaledSourceLaunch
      dsimp only
      by_cases hr : r < 2
      · by_cases hp : p < P
        · exact False.elim (hna ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩)
        · rw [dif_pos hr, dif_neg hp]
      · rw [dif_neg hr]
    | [] | _ :: _ :: _ => rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

/-! ### Reachable guard invariant on `scaledLaunch` for lockstep transfer -/

private theorem cutGuard_of_sameLocal {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    CutGuard P twoChunks r p pc (σ₁.view (cta r p)) ↔
      CutGuard P twoChunks r p pc (σ₂.view (cta r p)) := by
  cases pc <;> simp only [CutGuard, initView_of_sameLocal hl, coreView_of_sameLocal hl]

private theorem fireGroup_singleton {Q : Type} {l : Launch Q} {a : Agent} {m final : Machine}
    {e : Emission} {vs} (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl⟩

private theorem fixedGroup_not_initiate {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {g : SiteGroup} (hfg : fixedGroup P twoChunks r p pc = some g)
    (t : Transfer) :
    (g.head.emission (cta r p)).event ≠ .initiate t := by
  cases pc with
  | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission]
  | inChunk ch st =>
    cases st with
    | localReduce | postArrive =>
      simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission]
    | preWait | postWait =>
      simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission]
    | afterPre =>
      simp only [fixedGroup] at hfg
      split at hfg <;> cases hfg <;> simp [SiteEvent.emission, gStoreTopkS, RepairedSourceConsumer.gBumpGrid]
    | poll0 | poll1 =>
      simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission]
    | allreduce =>
      simp only [fixedGroup] at hfg
      split at hfg <;> cases hfg
      simp [SiteEvent.emission, gWaitGemmS]

/-- Lightweight reachable invariant on `scaledLaunch` tracking `numRanks = 2`, empty `pending`,
roster domain, and per-CTA `activePC` + `CutGuard` at every `ready` and `waiting` cursor. -/
private structure GuardInv (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (s : Config (ScaledPC twoChunks)) : Prop where
  numRanks : s.mem.numRanks = 2
  pending : s.pending = []
  dom : ∀ a, (s.pc a).isSome → ∃ (r : Fin 2) (p : Fin P), a = cta r p
  pcGuard : ∀ (r : Fin 2) (p : Fin P),
    match s.pc (cta r p) with
    | none => True
    | some (.ready pc) =>
      activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (s.mem.view (cta r p))
    | some (.waiting h t k) =>
      t = [] ∧
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup P twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, k vs = fixedCont p pc) ∧
        activePC p (fixedCont p pc) = Bool.true ∧
        CutGuard P twoChunks r p (fixedCont p pc) (s.mem.view (cta r p))

private theorem guardInv_init {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    GuardInv P hP twoChunks w ((scaledLaunch P hP twoChunks w).initial init) where
  numRanks := hv.1
  pending := rfl
  dom a ha := by
    have hsome : ((scaledLaunch P hP twoChunks w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (scaledLaunch P hP twoChunks w).start a <;> simp [hs] at ha ⊢
    exact (scaledLaunch_start_iff P hP twoChunks w a).mp hsome
  pcGuard r p := by
    simp only [Launch.initial, scaledLaunch_start_cta]
    exact ⟨rfl, scaled_initView_of_validInit hv r p⟩

private theorem guardInv_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {s u : Config (ScaledPC twoChunks)} {ch : Choice}
    (hi : GuardInv P hP twoChunks w s) (st : step (scaledLaunch P hP twoChunks w) s ch u) :
    GuardInv P hP twoChunks w u := by
  cases st with
  | @deliver pre post o b old outstanding =>
    rw [hi.pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    obtain ⟨hact, hg, hcont, hloc, hnum⟩ := scaled_segment_preserves_guard (hP := hP) (w := w) success
    have hnx := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
    refine ⟨hnum.trans hi.numRanks, hi.pending, ?_, ?_⟩
    · intro b hb
      by_cases hba : b = cta r p
      · subst hba; exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, hnx]
        cases hfg : fixedGroup P twoChunks r p pc with
        | none => trivial
        | some g =>
          obtain ⟨hact', hg'⟩ := hcont (by simp [hfg])
          exact ⟨rfl, pc, g, hact, hfg, rfl, fun _ => rfl, hact', hg'⟩
      · simp only [Function.update_of_ne heq]
        have hsame := hloc (cta r' p') heq
        have hprev := hi.pcGuard r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => trivial
        | some cur =>
          rw [hpc'] at hprev
          cases cur with
          | ready pc' =>
            exact ⟨hprev.1, (cutGuard_of_sameLocal hsame).mp hprev.2⟩
          | waiting h' t' k' =>
            rcases hprev with ⟨ht', pc', g', hact', hfg', hh', hk', hactC', hgC'⟩
            exact ⟨ht', pc', g', hact', hfg', hh', hk', hactC', (cutGuard_of_sameLocal hsame).mp hgC'⟩
  | @fire a h tail k final vs atPC _ events =>
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hprev := hi.pcGuard r p
    rw [atPC] at hprev
    rcases hprev with ⟨rfl, pc, g, hact, hfg, hh, hk, hactC, hgC⟩
    obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
    have hmemProp : mem'.numRanks = 2 ∧ pend' = [] ∧ ∀ b, DistState.SameLocal b s.mem mem' := by
      cases hf with
      | load _ _ _ => exact ⟨hi.numRanks, hi.pending, fun _ => rfl⟩
      | fence _ _ => exact ⟨hi.numRanks, hi.pending, fun _ => rfl⟩
      | wait _ _ _ _ _ _ _ _ => exact ⟨hi.numRanks, hi.pending, fun _ => rfl⟩
      | store _ q _ val =>
        exact ⟨(hw s.mem q val).trans hi.numRanks, hi.pending, fun b => w.local_frame s.mem q val b⟩
      | update _ q _ fn =>
        exact ⟨(hw s.mem q _).trans hi.numRanks, hi.pending, fun b => w.local_frame s.mem q _ b⟩
      | discardAdd _ q _ _ _ _ =>
        exact ⟨(hw s.mem q _).trans hi.numRanks, hi.pending, fun b => w.local_frame s.mem q _ b⟩
      | bump _ b _ _ =>
        cases b with
        | mk cnt op amt md =>
          cases cnt with
          | word q =>
            exact ⟨(hw s.mem q _).trans hi.numRanks, hi.pending, fun a' => w.local_frame s.mem q _ a'⟩
          | phase _ _ | rendezvous _ | delivered _ =>
            exact ⟨hi.numRanks, hi.pending, fun _ => rfl⟩
      | initiate _ t _ =>
        exact False.elim (fixedGroup_not_initiate hfg t (congrArg Emission.event hh.symm))
    rcases hmemProp with ⟨hnum', hpend', hsame⟩
    refine ⟨hnum', hpend', ?_, ?_⟩
    · intro b hb
      by_cases hba : b = cta r p
      · subst hba; exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, hk]
        exact ⟨hactC, (cutGuard_of_sameLocal (hsame (cta r p))).mp hgC⟩
      · simp only [Function.update_of_ne heq]
        have hprev' := hi.pcGuard r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => trivial
        | some cur =>
          rw [hpc'] at hprev'
          cases cur with
          | ready pc' =>
            exact ⟨hprev'.1, (cutGuard_of_sameLocal (hsame (cta r' p'))).mp hprev'.2⟩
          | waiting h' t' k' =>
            rcases hprev' with ⟨ht', pc', g', hact', hfg', hh', hk', hactC', hgC'⟩
            exact ⟨ht', pc', g', hact', hfg', hh', hk', hactC',
              (cutGuard_of_sameLocal (hsame (cta r' p'))).mp hgC'⟩

private theorem guardInv_of_run {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init)
    {sched : Schedule} {f : Config (ScaledPC twoChunks)}
    (run : Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) sched f) :
    GuardInv P hP twoChunks w f := by
  have go : ∀ {s t : Config (ScaledPC twoChunks)} {cs},
      Run (scaledLaunch P hP twoChunks w) s cs t →
      GuardInv P hP twoChunks w s → GuardInv P hP twoChunks w t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (guardInv_step hw hi st)
  exact go run (guardInv_init hv)

/-! ### Exact bidirectional lockstep simulation between `scaledLaunch` and `scaledSourceLaunch` -/

/-- Map a `ScaledPC twoChunks` execution cursor to the corresponding raw `Cursor` cursor. -/
def mapCursor (P : Nat) (twoChunks : Bool) (r : Fin 2) :
    Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) →
      Option (VeriTile.Dist.Cursor VeriTile.Dist.Frontend.TritonDist.Cursor)
  | none => none
  | some (.ready pc) => some (.ready (cursorOf P twoChunks r pc))
  | some (.waiting h t k) => some (.waiting h t (fun vs => cursorOf P twoChunks r (k vs)))

/-- Configuration lockstep relation between `scaledLaunch` and `scaledSourceLaunch`. -/
def SimConfig (P : Nat) (twoChunks : Bool)
    (sL : Config (ScaledPC twoChunks))
    (sS : Config VeriTile.Dist.Frontend.TritonDist.Cursor) : Prop :=
  sS.toMachine = sL.toMachine ∧
  (∀ a, (¬ ∃ (r : Fin 2) (p : Fin P), a = cta r p) → sS.pc a = none) ∧
  (∀ (r : Fin 2) (p : Fin P), sS.pc (cta r p) = mapCursor P twoChunks r (sL.pc (cta r p)))

private theorem simConfig_init (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (init : DistState) :
    SimConfig P twoChunks
      ((scaledLaunch P hP twoChunks w).initial init)
      ((scaledSourceLaunch P hP twoChunks w).initial init) := by
  refine ⟨rfl, fun a hna => ?_, fun r p => ?_⟩
  · simp [Launch.initial, scaledSourceLaunch_start_none_of_not_cta P hP twoChunks w a hna]
  · simp [Launch.initial, scaledSourceLaunch_start_cta, scaledLaunch_start_cta, mapCursor, cursorOf]

private theorem fireGroup_transfer {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hsymm : l1.symm = l2.symm) (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l1 a s es final vs) : FireGroup l2 a s es final vs := by
  induction fg with
  | nil => exact .nil _
  | cons acc avail ord fire _ ih =>
    refine .cons (by rw [← hsymm]; exact acc) avail ord ?_ ih
    cases fire with
    | load a p m => exact .load a p m
    | store a p m v => rw [hcells]; exact .store a p m v
    | update a p m f => rw [hcells]; exact .update a p m f
    | fence a m => exact .fence a m
    | wait a c cmp n m old read en => exact .wait a c cmp n m old (by rw [← hinit]; exact read) en
    | bump a b old read => rw [hcells]; exact .bump a b old (fun h => by rw [← hinit]; exact read h)
    | discardAdd a p n m old read => rw [hcells]; exact .discardAdd a p n m old (by rw [← hinit]; exact read)
    | initiate a t sz => exact .initiate a t sz

private theorem initialCount_eq (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    (scaledLaunch P hP twoChunks w).initialCount =
      (scaledSourceLaunch P hP twoChunks w).initialCount := by
  funext c; cases c <;> rfl

private theorem sim_step_forward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {sL uL : Config (ScaledPC twoChunks)}
    {sS : Config VeriTile.Dist.Frontend.TritonDist.Cursor} {ch : Choice}
    (hi : GuardInv P hP twoChunks w sL) (hsim : SimConfig P twoChunks sL sS)
    (st : step (scaledLaunch P hP twoChunks w) sL ch uL) :
    ∃ uS, step (scaledSourceLaunch P hP twoChunks w) sS ch uS ∧ SimConfig P twoChunks uL uS := by
  obtain ⟨hmach, hdomS, hpcS⟩ := hsim
  cases st with
  | @deliver pre post o b old outstanding =>
    rw [hi.pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ access success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hprev := hi.pcGuard r p
    rw [atPC] at hprev
    rcases hprev with ⟨hact, hg⟩
    obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ :=
      scaled_program_eq_agentProgram_of_guard (hP := hP) (w := w) hi.numRanks hact hg
    have hnxL := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
    have hmemEq : sS.mem = sL.mem := congrArg Machine.mem hmach
    have htrEq : sS.trace = sL.trace := congrArg Machine.trace hmach
    have hatS : sS.pc (cta r p) = some (.ready (cursorOf P twoChunks r pc)) := by
      rw [hpcS r p, atPC]; rfl
    have hsegRunS :
        (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).run sS.mem =
          some mem := by
      rw [scaledSourceLaunch_program_cta, hmemEq, hrunS]; exact success
    have hreadsEq :
        (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).reads sS.mem =
          (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads sL.mem := by
      rw [scaledSourceLaunch_program_cta, hmemEq, hreadsS]
    have hwritesEq :
        (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).writes sS.mem =
          (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes sL.mem := by
      rw [scaledSourceLaunch_program_cta, hmemEq, hwritesS]
    have haccS : ∀ q,
        q ∈ (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).reads sS.mem ∪
            (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).writes sS.mem →
        AccessibleAt (scaledSourceLaunch P hP twoChunks w).symm (cta r p) q ∧ ¬ InFlight sS.trace q := by
      intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [htrEq]; exact access q hq
    refine ⟨_, step.segment hatS rfl (by rw [scaledSourceLaunch_program_cta]; rfl) haccS hsegRunS, ?_, ?_, ?_⟩
    · cases sS; cases sL; cases hmach
      simp [hreadsEq, hwritesEq]
    · intro b hnb
      have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
      simp only [Function.update_of_ne hba]; exact hdomS b hnb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, scaledSourceLaunch_program_cta, hmemEq, hnxS, hnxL]
        cases fixedGroup P twoChunks r p pc <;> rfl
      · simp only [Function.update_of_ne heq]; exact hpcS r' p'
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hatS : sS.pc (cta r p) = some (.waiting h t (fun vs => cursorOf P twoChunks r (k vs))) := by
      rw [hpcS r p, atPC]; rfl
    have hevS : FireGroup (scaledSourceLaunch P hP twoChunks w) (cta r p) sS.toMachine (h :: t) final vs := by
      rw [hmach]
      exact fireGroup_transfer (l1 := scaledLaunch P hP twoChunks w) (l2 := scaledSourceLaunch P hP twoChunks w)
        rfl (initialCount_eq P hP twoChunks w) rfl events
    refine ⟨_, step.fire hatS owned hevS, rfl, ?_, ?_⟩
    · intro b hnb
      have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
      simp only [Function.update_of_ne hba]; exact hdomS b hnb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; simp [mapCursor]
      · simp only [Function.update_of_ne heq]; exact hpcS r' p'

private theorem sim_step_backward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {sL : Config (ScaledPC twoChunks)}
    {sS uS : Config VeriTile.Dist.Frontend.TritonDist.Cursor} {ch : Choice}
    (hi : GuardInv P hP twoChunks w sL) (hsim : SimConfig P twoChunks sL sS)
    (st : step (scaledSourceLaunch P hP twoChunks w) sS ch uS) :
    ∃ uL, step (scaledLaunch P hP twoChunks w) sL ch uL ∧ SimConfig P twoChunks uL uS := by
  obtain ⟨hmach, hdomS, hpcS⟩ := hsim
  cases st with
  | @deliver pre post o b old outstanding =>
    have hp : sS.pending = [] := (congrArg Machine.pending hmach).trans hi.pending
    rw [hp] at outstanding; simp at outstanding
  | @segment a cur seg mem atPC hcode _ access success =>
    subst hcode
    have hdomA : ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
      by_contra hna; exact absurd atPC (by rw [hdomS a hna]; simp)
    obtain ⟨r, p, rfl⟩ := hdomA
    have hmap := hpcS r p
    rw [atPC] at hmap
    cases hpcL : sL.pc (cta r p) with
    | none => rw [hpcL] at hmap; simp [mapCursor] at hmap
    | some cL =>
      rw [hpcL] at hmap
      cases cL with
      | waiting _ _ _ => simp [mapCursor] at hmap
      | ready pc =>
        simp only [mapCursor, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hmap
        subst hmap
        have hprev := hi.pcGuard r p
        rw [hpcL] at hprev
        rcases hprev with ⟨hact, hg⟩
        obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ :=
          scaled_program_eq_agentProgram_of_guard (hP := hP) (w := w) hi.numRanks hact hg
        have hnxL := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
        have hmemEq : sS.mem = sL.mem := congrArg Machine.mem hmach
        have htrEq : sS.trace = sL.trace := congrArg Machine.trace hmach
        have hsegRunL :
            (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).run sL.mem = some mem := by
          rw [← hrunS, ← hmemEq, ← scaledSourceLaunch_program_cta P hP twoChunks w r p]; exact success
        have hreadsEq :
            (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads sL.mem =
              (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).reads sS.mem := by
          rw [scaledSourceLaunch_program_cta, hmemEq, hreadsS]
        have hwritesEq :
            (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes sL.mem =
              (((scaledSourceLaunch P hP twoChunks w).program (cta r p)).segment (cursorOf P twoChunks r pc)).writes sS.mem := by
          rw [scaledSourceLaunch_program_cta, hmemEq, hwritesS]
        have haccL : ∀ q,
            q ∈ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads sL.mem ∪
                (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes sL.mem →
            AccessibleAt (scaledLaunch P hP twoChunks w).symm (cta r p) q ∧ ¬ InFlight sL.trace q := by
          intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [← htrEq]; exact access q hq
        have hownerL : (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).agent = cta r p := by
          rw [scaledLaunch_program_cta]; rfl
        refine ⟨_, step.segment hpcL rfl hownerL haccL hsegRunL, ?_, ?_, ?_⟩
        · cases sS; cases sL; cases hmach
          simp [hreadsEq, hwritesEq]
        · intro b hnb
          have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
          simp only [Function.update_of_ne hba]; exact hdomS b hnb
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, scaledSourceLaunch_program_cta, hmemEq, hnxS, hnxL]
            cases fixedGroup P twoChunks r p pc <;> rfl
          · simp only [Function.update_of_ne heq]; exact hpcS r' p'
  | @fire a h t kS final vs atPC owned events =>
    have hdomA : ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
      by_contra hna; exact absurd atPC (by rw [hdomS a hna]; simp)
    obtain ⟨r, p, rfl⟩ := hdomA
    have hmap := hpcS r p
    rw [atPC] at hmap
    cases hpcL : sL.pc (cta r p) with
    | none => rw [hpcL] at hmap; simp [mapCursor] at hmap
    | some cL =>
      rw [hpcL] at hmap
      cases cL with
      | ready _ => simp [mapCursor] at hmap
      | waiting hL tL kL =>
        simp only [mapCursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hmap
        obtain ⟨rfl, rfl, rfl⟩ := hmap
        have hevL : FireGroup (scaledLaunch P hP twoChunks w) (cta r p) sL.toMachine (h :: t) final vs := by
          rw [← hmach]
          exact fireGroup_transfer (l1 := scaledSourceLaunch P hP twoChunks w) (l2 := scaledLaunch P hP twoChunks w)
            rfl (initialCount_eq P hP twoChunks w).symm rfl events
        refine ⟨_, step.fire hpcL owned hevL, rfl, ?_, ?_⟩
        · intro b hnb
          have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
          simp only [Function.update_of_ne hba]; exact hdomS b hnb
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; simp [mapCursor]
          · simp only [Function.update_of_ne heq]; exact hpcS r' p'

private theorem run_snoc {Q : Type} {l : Launch Q} {s t u : Config Q} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st0 _ ih => exact .cons st0 (ih st)

/-- Backward lockstep simulation: every finite execution of the raw `agentProgram` launch
`scaledSourceLaunch P hP twoChunks w` is simulated step-for-step by `scaledLaunch P hP twoChunks w`
on the exact same schedule and machine state (`mem`, `history`, `pending`). -/
theorem scaledSource_sim_backward (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init)
    {sched : Schedule} {fS : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (runS : Run (scaledSourceLaunch P hP twoChunks w)
      ((scaledSourceLaunch P hP twoChunks w).initial init) sched fS) :
    ∃ fL, Run (scaledLaunch P hP twoChunks w)
      ((scaledLaunch P hP twoChunks w).initial init) sched fL ∧
      SimConfig P twoChunks fL fS := by
  have go : ∀ {sS tS : Config VeriTile.Dist.Frontend.TritonDist.Cursor} {cs},
      Run (scaledSourceLaunch P hP twoChunks w) sS cs tS →
      ∀ {sL : Config (ScaledPC twoChunks)} {pre},
      Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) pre sL →
      SimConfig P twoChunks sL sS →
      ∃ tL, Run (scaledLaunch P hP twoChunks w) sL cs tL ∧ SimConfig P twoChunks tL tS := by
    intro sS tS cs runS'
    induction runS' with
    | nil => intro sL _ _ hsim; exact ⟨sL, .nil _, hsim⟩
    | @cons _ _ _ ch _ st _ ih =>
      intro sL pre runPre hsim
      have hi := guardInv_of_run hw hv runPre
      obtain ⟨uL, stL, hsim'⟩ := sim_step_backward hi hsim st
      obtain ⟨tL, restL, hsimF⟩ := ih (run_snoc runPre stL) hsim'
      exact ⟨tL, .cons stL restL, hsimF⟩
  exact go runS (.nil _) (simConfig_init P hP twoChunks w init)

/-- Forward lockstep simulation: from any reachable simulated pair `(sL, sS)`, every finite
continuation of `scaledLaunch P hP twoChunks w` is simulated step-for-step by the raw
`agentProgram` launch `scaledSourceLaunch P hP twoChunks w`. -/
theorem scaledSource_sim_forward (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init)
    {pre cs : Schedule} {sL tL : Config (ScaledPC twoChunks)}
    {sS : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (runPre : Run (scaledLaunch P hP twoChunks w)
      ((scaledLaunch P hP twoChunks w).initial init) pre sL)
    (hsim : SimConfig P twoChunks sL sS)
    (runL : Run (scaledLaunch P hP twoChunks w) sL cs tL) :
    ∃ tS, Run (scaledSourceLaunch P hP twoChunks w) sS cs tS ∧ SimConfig P twoChunks tL tS := by
  induction runL generalizing sS pre with
  | nil => exact ⟨sS, .nil _, hsim⟩
  | @cons _ _ _ ch _ st _ ih =>
    have hi := guardInv_of_run hw hv runPre
    obtain ⟨uS, stS, hsim'⟩ := sim_step_forward hi hsim st
    obtain ⟨tS, restS, hsimF⟩ := ih (run_snoc runPre st) hsim'
    exact ⟨tS, .cons stS restS, hsimF⟩

/-! ### Parametric raw `agentProgram` headline theorems (`P ≥ 1`, `twoChunks : Bool`) -/

/-- Transferred all-schedules `DRF` (zero `CountingEdge`s, directly via PO + single-counter
`RoundEdge` + `SyncEdge.hb_of_readsFrom`) on the raw `agentProgram` launch
`scaledSourceLaunch P hP twoChunks w` for arbitrary `P ≥ 1` and `N_CHUNKS ∈ {1, 2}`. -/
theorem scaledSource_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init) :
    DRF (scaledSourceLaunch P hP twoChunks w) init := by
  intro sched final runS
  obtain ⟨fL, runL, hsim⟩ := scaledSource_sim_backward P hP twoChunks w hw hv runS
  rw [congrArg Machine.history hsim.1]
  exact scaled_not_dataRace_for P hP twoChunks w hv rfl
    (fun r => by fin_cases r <;> rfl) (fun r => by fin_cases r <;> rfl) runL

/-- Transferred `¬ Fault` on every reachable prefix of the raw `agentProgram` launch
`scaledSourceLaunch P hP twoChunks w`. -/
theorem scaledSource_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch P hP twoChunks w)
        ((scaledSourceLaunch P hP twoChunks w).initial init) sched final →
      ¬ Fault (scaledSourceLaunch P hP twoChunks w) final := by
  intro sched final runS hfault
  obtain ⟨fL, runL, hsim⟩ := scaledSource_sim_backward P hP twoChunks w hw hv runS
  have hi := guardInv_of_run hw hv runL
  have hnfL := scaled_no_fault P hP twoChunks w hv sched fL runL
  apply hnfL
  rcases hfault with ⟨a, cur, atPC, hno, hwhy⟩ | ⟨o, ho, _⟩
  · have hdomA : ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
      by_contra hna; rw [hsim.2.1 a hna] at atPC; cases atPC
    obtain ⟨r, p, rfl⟩ := hdomA
    have hmap := hsim.2.2 r p; rw [atPC] at hmap
    cases hpcL : fL.pc (cta r p) with
    | none => rw [hpcL] at hmap; simp [mapCursor] at hmap
    | some cL =>
      left
      refine ⟨cta r p, cL, hpcL, ?_, ?_⟩
      · rintro ⟨uL, stL⟩
        obtain ⟨uS, stS, _⟩ := sim_step_forward hi hsim stL
        exact hno ⟨uS, stS⟩
      · cases cL with
        | ready _ => trivial
        | waiting h t k =>
          rw [hpcL] at hmap
          simp only [mapCursor, Option.some.injEq] at hmap
          subst hmap
          intro ⟨hown, pre, x, post, mid, vs, heq, hfg, hbm⟩
          apply hwhy
          refine ⟨hown, pre, x, post, mid, vs, heq, ?_, ?_⟩
          · rw [hsim.1]
            exact fireGroup_transfer (l1 := scaledLaunch P hP twoChunks w) (l2 := scaledSourceLaunch P hP twoChunks w)
              rfl (initialCount_eq P hP twoChunks w) rfl hfg
          · rcases hbm with ⟨hacc, hav, hpf | ⟨c, cmp, n, m', act, hd, hev, hread, hnh⟩⟩
            · exact ⟨hacc, hav, Or.inl hpf⟩
            · exact ⟨hacc, hav, Or.inr ⟨c, cmp, n, m', act, hd, hev, by
                rw [← initialCount_eq P hP twoChunks w]; exact hread, hnh⟩⟩
  · have hp : final.pending = [] := (congrArg Machine.pending hsim.1).trans hi.pending
    rw [hp] at ho; cases ho

/-- Transferred `CanCompleteFromEveryPrefix` on the raw `agentProgram` launch
`scaledSourceLaunch P hP twoChunks w`. -/
theorem scaledSource_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (scaledSourceLaunch P hP twoChunks w) init := by
  intro sched fS runS
  obtain ⟨fL, runL, hsim⟩ := scaledSource_sim_backward P hP twoChunks w hw hv runS
  obtain ⟨rest, gL, runRestL, hcompL⟩ :=
    scaled_can_complete_from_every_prefix P hP twoChunks w hv sched fL runL
  obtain ⟨gS, runRestS, hsimG⟩ :=
    scaledSource_sim_forward P hP twoChunks w hw hv runL hsim runRestL
  refine ⟨rest, gS, runRestS, fun a => ?_, by rw [congrArg Machine.pending hsimG.1]; exact hcompL.2⟩
  by_cases h : ∃ (r : Fin 2) (p : Fin P), a = cta r p
  · obtain ⟨r, p, rfl⟩ := h; rw [hsimG.2.2 r p, hcompL.1 (cta r p)]; rfl
  · exact hsimG.2.1 a h

/-- Transferred `Completes` (non-vacuous completing race-free run) on the raw `agentProgram`
launch `scaledSourceLaunch P hP twoChunks w`. -/
theorem scaledSource_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init) :
    Completes (scaledSourceLaunch P hP twoChunks w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    scaledSource_can_complete_from_every_prefix P hP twoChunks w hw hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, scaledSource_drf P hP twoChunks w hw hv sched final run⟩

/-- Transferred universal functional postcondition (`scaledPost`: exact S7.3 `Reference.output`,
`symm_reduce_buffer`, and exterior frame preservation) on every completed schedule of the
raw `agentProgram` launch `scaledSourceLaunch P hP twoChunks w`. -/
theorem scaledSource_post (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch P hP twoChunks w)
        ((scaledSourceLaunch P hP twoChunks w).initial init) sched final →
      Complete final → scaledPost P twoChunks inp init final.mem := by
  intro sched final runS hcompS
  obtain ⟨fL, runL, hsim⟩ := scaledSource_sim_backward P hP twoChunks w hw hv runS
  have hi := guardInv_of_run hw hv runL
  have hcompL : Complete fL := by
    refine ⟨fun a => ?_, by rw [← congrArg Machine.pending hsim.1]; exact hcompS.2⟩
    cases hpc : fL.pc a with
    | none => rfl
    | some c =>
      obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [hpc])
      have h1 := hcompS.1 (cta r p); rw [hsim.2.2 r p, hpc] at h1
      cases c <;> simp [mapCursor] at h1
  rw [congrArg Machine.mem hsim.1]
  exact (scaled_implements_all P hP twoChunks w hv).2 sched fL runL hcompL

/-! ### Explicit concrete corollaries (`P = 2, N_CHUNKS = 2` and `P = 32, N_CHUNKS ∈ {1, 2}`) -/

/-- Concrete raw `agentProgram` corollary: `P = 2, N_CHUNKS = 2` (`N = 4`, 4 barrier phases `2, 4, 6, 8`). -/
theorem multiChunk2x2_source_drf (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 2 Bool.true inp init) :
    DRF (scaledSourceLaunch 2 (by decide) Bool.true w) init :=
  scaledSource_drf 2 (by decide) Bool.true w hw hv

theorem multiChunk2x2_source_no_fault (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 2 Bool.true inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch 2 (by decide) Bool.true w)
        ((scaledSourceLaunch 2 (by decide) Bool.true w).initial init) sched final →
      ¬ Fault (scaledSourceLaunch 2 (by decide) Bool.true w) final :=
  scaledSource_no_fault 2 (by decide) Bool.true w hw hv

theorem multiChunk2x2_source_can_complete (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 2 Bool.true inp init) :
    CanCompleteFromEveryPrefix (scaledSourceLaunch 2 (by decide) Bool.true w) init :=
  scaledSource_can_complete_from_every_prefix 2 (by decide) Bool.true w hw hv

theorem multiChunk2x2_source_completes (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 2 Bool.true inp init) :
    Completes (scaledSourceLaunch 2 (by decide) Bool.true w) init :=
  scaledSource_completes 2 (by decide) Bool.true w hw hv

theorem multiChunk2x2_source_post (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 2 Bool.true inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch 2 (by decide) Bool.true w)
        ((scaledSourceLaunch 2 (by decide) Bool.true w).initial init) sched final →
      Complete final → scaledPost 2 Bool.true inp init final.mem :=
  scaledSource_post 2 (by decide) Bool.true w hw hv

/-- Concrete raw `agentProgram` corollary: `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = 32`,
2 barrier phases `32, 64`). -/
theorem commSM32_1chunk_source_drf (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.false inp init) :
    DRF (scaledSourceLaunch 32 (by decide) Bool.false w) init :=
  scaledSource_drf 32 (by decide) Bool.false w hw hv

theorem commSM32_1chunk_source_no_fault (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.false inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.false w)
        ((scaledSourceLaunch 32 (by decide) Bool.false w).initial init) sched final →
      ¬ Fault (scaledSourceLaunch 32 (by decide) Bool.false w) final :=
  scaledSource_no_fault 32 (by decide) Bool.false w hw hv

theorem commSM32_1chunk_source_can_complete (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.false inp init) :
    CanCompleteFromEveryPrefix (scaledSourceLaunch 32 (by decide) Bool.false w) init :=
  scaledSource_can_complete_from_every_prefix 32 (by decide) Bool.false w hw hv

theorem commSM32_1chunk_source_completes (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.false inp init) :
    Completes (scaledSourceLaunch 32 (by decide) Bool.false w) init :=
  scaledSource_completes 32 (by decide) Bool.false w hw hv

theorem commSM32_1chunk_source_post (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.false inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.false w)
        ((scaledSourceLaunch 32 (by decide) Bool.false w).initial init) sched final →
      Complete final → scaledPost 32 Bool.false inp init final.mem :=
  scaledSource_post 32 (by decide) Bool.false w hw hv

/-- Concrete raw `agentProgram` corollary: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N = 64`,
`N_per_chunk = 32`, 4 barrier phases `32, 64, 96, 128`). -/
theorem commSM32_2chunk_source_drf (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.true inp init) :
    DRF (scaledSourceLaunch 32 (by decide) Bool.true w) init :=
  scaledSource_drf 32 (by decide) Bool.true w hw hv

theorem commSM32_2chunk_source_no_fault (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.true inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.true w)
        ((scaledSourceLaunch 32 (by decide) Bool.true w).initial init) sched final →
      ¬ Fault (scaledSourceLaunch 32 (by decide) Bool.true w) final :=
  scaledSource_no_fault 32 (by decide) Bool.true w hw hv

theorem commSM32_2chunk_source_can_complete (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.true inp init) :
    CanCompleteFromEveryPrefix (scaledSourceLaunch 32 (by decide) Bool.true w) init :=
  scaledSource_can_complete_from_every_prefix 32 (by decide) Bool.true w hw hv

theorem commSM32_2chunk_source_completes (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.true inp init) :
    Completes (scaledSourceLaunch 32 (by decide) Bool.true w) init :=
  scaledSource_completes 32 (by decide) Bool.true w hw hv

theorem commSM32_2chunk_source_post (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit 32 Bool.true inp init) :
    ∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.true w)
        ((scaledSourceLaunch 32 (by decide) Bool.true w).initial init) sched final →
      Complete final → scaledPost 32 Bool.true inp init final.mem :=
  scaledSource_post 32 (by decide) Bool.true w hw hv

#axiomsClean scaledSource_drf
#axiomsClean scaledSource_no_fault
#axiomsClean scaledSource_can_complete_from_every_prefix
#axiomsClean scaledSource_completes
#axiomsClean scaledSource_post
#axiomsClean multiChunk2x2_source_drf
#axiomsClean multiChunk2x2_source_no_fault
#axiomsClean multiChunk2x2_source_can_complete
#axiomsClean multiChunk2x2_source_completes
#axiomsClean multiChunk2x2_source_post
#axiomsClean commSM32_1chunk_source_drf
#axiomsClean commSM32_1chunk_source_no_fault
#axiomsClean commSM32_1chunk_source_can_complete
#axiomsClean commSM32_1chunk_source_completes
#axiomsClean commSM32_1chunk_source_post
#axiomsClean commSM32_2chunk_source_drf
#axiomsClean commSM32_2chunk_source_no_fault
#axiomsClean commSM32_2chunk_source_can_complete
#axiomsClean commSM32_2chunk_source_completes
#axiomsClean commSM32_2chunk_source_post

#print_trust_assumptions scaledSource_drf
#print_trust_assumptions scaledSource_no_fault
#print_trust_assumptions scaledSource_can_complete_from_every_prefix
#print_trust_assumptions scaledSource_completes
#print_trust_assumptions scaledSource_post
#print_trust_assumptions multiChunk2x2_source_drf
#print_trust_assumptions multiChunk2x2_source_no_fault
#print_trust_assumptions multiChunk2x2_source_can_complete
#print_trust_assumptions multiChunk2x2_source_completes
#print_trust_assumptions multiChunk2x2_source_post
#print_trust_assumptions commSM32_1chunk_source_drf
#print_trust_assumptions commSM32_1chunk_source_no_fault
#print_trust_assumptions commSM32_1chunk_source_can_complete
#print_trust_assumptions commSM32_1chunk_source_completes
#print_trust_assumptions commSM32_1chunk_source_post
#print_trust_assumptions commSM32_2chunk_source_drf
#print_trust_assumptions commSM32_2chunk_source_no_fault
#print_trust_assumptions commSM32_2chunk_source_can_complete
#print_trust_assumptions commSM32_2chunk_source_completes
#print_trust_assumptions commSM32_2chunk_source_post

end
end VeriTile.Bench.MoeReduceAR.ScaledRawTransfer

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_drf ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSourceLaunch, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.DRF,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_no_fault ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSourceLaunch, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.Config,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks, VeriTile.Dist.Fault,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Launch.initial, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSourceLaunch, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites,
   VeriTile.Dist.CellWrites.put, VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_completes ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSourceLaunch, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.numRanks,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_post ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledPost,
   VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSourceLaunch, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.CellWrites.put, VeriTile.Dist.Complete,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.numRanks, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Triton.MemCell]
