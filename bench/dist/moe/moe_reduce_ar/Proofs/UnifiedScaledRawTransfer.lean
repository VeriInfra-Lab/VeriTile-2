import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledProofs
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Raw `agentProgram` Lockstep Transfer & Must-Fail Negatives for Unified Parametric `P`-CTA D5 (`moe_reduce_ar`, `#1517`)

Carries the parametric `P ≥ 1` CTA × `N_CHUNKS ∈ {1, 2}` (`twoChunks : Bool`) composed
producer + consumer theorems from `UnifiedScaledProofs` (`unifiedScaledLaunch`, initial
`gemm_done_flag_ptr = 0`) directly to the **raw `agentProgram` launch**
`unifiedScaledSourceLaunch P hP twoChunks persistent w : Launch Cursor` executing:
- compiled producer `prodWithTileBody P persistent` via `agentProgram (prodArgs P r ch k)`, and
- compiled consumer `RepairedSourceConsumer.arFixedBody` via `agentProgram (scaledArgs P r p)`.

Proves via exact bidirectional lockstep simulation (`unifiedScaledSource_sim_backward`,
`unifiedScaledSource_sim_forward`):
- `unifiedScaledSource_drf`: all-schedules `DRF` with zero `CountingEdge`s from `gemm_done_flag_ptr = 0`;
- `unifiedScaledSource_no_fault`: `¬ Fault` on every reachable prefix;
- `unifiedScaledSource_can_complete_from_every_prefix` and `unifiedScaledSource_completes`;
- `unifiedScaledSource_post`: universal `unifiedScaledPost` on every completed schedule.

Also proves two parametric must-fail negative theorems (instantiated at `P = 32, twoChunks = true`):
1. `dropped_notify_not_completes`: dropping producer `gemm_done_flag_ptr` notification blocks
   completion (`¬ Completes`) from `gemm_done_flag_ptr = 0`;
2. `unrepaired_counter_scaled_not_drf`: reverting producer `gemm_counter` from repaired `.gpu .acqRel`
   to release-only `.gpu .release` breaks `DRF` via an explicit 9-step `DataRace` on
   `grouped_gemm_out_ptr`.
-/

namespace VeriTile.Bench.MoeReduceAR.UnifiedScaledRawTransfer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Raw `agentProgram` composed producer + consumer launch -/

private def idleCursorProgram (a : Agent) : AgentProgram VeriTile.Dist.Frontend.TritonDist.Cursor where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Raw `agentProgram`-backed composed launch executing both `prodWithTileBody P persistent`
(for `2 × chunkCount twoChunks × 2` producer actors) and `RepairedSourceConsumer.arFixedBody`
(for `2 × P` consumer CTAs) directly on raw `Cursor` states. -/
def unifiedScaledSourceLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) : Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  start a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeProdPid P twoChunks pid with
        | some _ => some (prodWithTileBody P persistent).start
        | none => none
      else none
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < P then some RepairedSourceConsumer.arFixedBody.start else none else none
    | _ => none
  program a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeProdPid P twoChunks pid with
        | some (ch, k) => agentProgram (prodArgs P ⟨r, hr⟩ ch k)
        | none => idleCursorProgram a
      else idleCursorProgram a
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < P then agentProgram (scaledArgs P ⟨r, hr⟩ ⟨p, hp⟩)
        else idleCursorProgram a
      else idleCursorProgram a
    | _ => idleCursorProgram a
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .rendezvous 0 => some (gridRoster P 0)
    | .rendezvous 2 => some (gridRoster P 1)
    | _ => none
  cells := w

theorem unifiedScaledSourceLaunch_start_prod (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    (unifiedScaledSourceLaunch P hP twoChunks persistent w).start (prod P r ch k) =
      some (prodWithTileBody P persistent).start := by
  unfold unifiedScaledSourceLaunch prod
  dsimp only
  rw [dif_pos r.isLt, decodeProdPid_spec]

theorem unifiedScaledSourceLaunch_program_prod (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    (unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k) =
      agentProgram (prodArgs P r ch k) := by
  unfold unifiedScaledSourceLaunch prod
  dsimp only
  rw [dif_pos r.isLt, decodeProdPid_spec]

theorem unifiedScaledSourceLaunch_start_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) (r : Fin 2) (p : Fin P) :
    (unifiedScaledSourceLaunch P hP twoChunks persistent w).start (cta r p) =
      some RepairedSourceConsumer.arFixedBody.start := by
  unfold unifiedScaledSourceLaunch cta
  dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem unifiedScaledSourceLaunch_program_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) (r : Fin 2) (p : Fin P) :
    (unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p) =
      agentProgram (scaledArgs P r p) := by
  unfold unifiedScaledSourceLaunch cta
  dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem unifiedScaledSourceLaunch_start_none (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) (a : Agent)
    (hnp : ¬ ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k)
    (hnc : ¬ ∃ (r : Fin 2) (p : Fin P), a = cta r p) :
    (unifiedScaledSourceLaunch P hP twoChunks persistent w).start a = none := by
  cases a with
  | rank _ | group _ _ => rfl
  | cta c =>
    rcases c with ⟨r, pid⟩
    match pid with
    | [p] =>
      unfold unifiedScaledSourceLaunch; dsimp only
      by_cases hr : r < 2
      · by_cases hp : p < P
        · exact False.elim (hnc ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩)
        · rw [dif_pos hr, dif_neg hp]
      · rw [dif_neg hr]
    | [] | _ :: _ :: _ => rfl
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    match pid, g, t with
    | [p], 0, 0 =>
      unfold unifiedScaledSourceLaunch; dsimp only
      by_cases hr : r < 2
      · rw [dif_pos hr]
        cases hdec : decodeProdPid P twoChunks p with
        | none => rfl
        | some chk =>
          rcases chk with ⟨ch, k⟩
          exfalso; apply hnp
          refine ⟨⟨r, hr⟩, ch, k, ?_⟩
          have hp := (decodeProdPid_eq_some_iff P twoChunks p ch k).mp hdec
          simp [prod, hp]
      · rw [dif_neg hr]
    | [], _, _ | _ :: _ :: _, _, _ | [_], _ + 1, _ | [_], 0, _ + 1 => rfl

/-! ### Section 2: Bidirectional lockstep simulation between compiled and raw launches -/

/-- Map a consumer execution cursor from `UnifiedScaledPC` to raw `Cursor`. -/
def mapConsCursor (P : Nat) (twoChunks : Bool) (r : Fin 2) :
    Option (VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks)) →
      Option (VeriTile.Dist.Cursor VeriTile.Dist.Frontend.TritonDist.Cursor)
  | none => none
  | some (.ready (.inr cpc)) => some (.ready (cursorOf P twoChunks r cpc))
  | some (.waiting h t fn) => some (.waiting h t (fun vs =>
      match fn vs with
      | .inr cpc => cursorOf P twoChunks r cpc
      | .inl _ => RepairedSourceConsumer.arFixedBody.start))
  | some (.ready (.inl _)) => none

/-- Relation between a producer's compiled cursor and raw `Cursor`. -/
def ProdCursorRel (P : Nat) {twoChunks : Bool} (persistent : Bool)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2)
    (cL : Option (VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks)))
    (cS : Option (VeriTile.Dist.Cursor VeriTile.Dist.Frontend.TritonDist.Cursor)) : Prop :=
  match cL with
  | none => cS = none
  | some (.ready (.inl ppc)) => cS = some (.ready (prodCursorOf P persistent r ch.val ppc))
  | some (.waiting h t _) =>
    t = [] ∧
    ((h = (gProdCounter r ch.val).head.emission (prod P r ch k) ∧
      cS = some (.waiting h [] (prodAfterCounterCursor.resume (gProdCounter r ch.val)))) ∨
     (h = (gProdBarrier r ch.val).head.emission (prod P r ch k) ∧
      cS = some (.waiting h [] (prodAfterBarrierCursor.resume (gProdBarrier r ch.val)))))
  | some (.ready (.inr _)) => False

/-- Configuration lockstep relation between `unifiedScaledLaunch` and `unifiedScaledSourceLaunch`. -/
def UniSimConfig (P : Nat) (twoChunks : Bool) (persistent : Bool)
    (sL : Config (UnifiedScaledPC twoChunks))
    (sS : Config VeriTile.Dist.Frontend.TritonDist.Cursor) : Prop :=
  sS.toMachine = sL.toMachine ∧
  (∀ a,
    (¬ ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) →
    (¬ ∃ (r : Fin 2) (p : Fin P), a = cta r p) →
    sS.pc a = none) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    ProdCursorRel P persistent r ch k (sL.pc (prod P r ch k)) (sS.pc (prod P r ch k))) ∧
  (∀ (r : Fin 2) (p : Fin P), sS.pc (cta r p) = mapConsCursor P twoChunks r (sL.pc (cta r p)))

private theorem uniSimConfig_init (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (init : DistState) :
    UniSimConfig P twoChunks persistent
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init)
      ((unifiedScaledSourceLaunch P hP twoChunks persistent w).initial init) := by
  refine ⟨rfl, fun a hnp hnc => ?_, fun r ch k => ?_, fun r p => ?_⟩
  · simp [Launch.initial, unifiedScaledSourceLaunch_start_none P hP twoChunks persistent w a hnp hnc]
  · simp only [Launch.initial, unifiedScaledLaunch_start_prod, unifiedScaledSourceLaunch_start_prod,
      Option.map_some, ProdCursorRel, prodCursorOf]
  · simp only [Launch.initial, unifiedScaledLaunch_start_cta, unifiedScaledSourceLaunch_start_cta,
      Option.map_some, mapConsCursor, cursorOf]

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

private theorem initialCount_eq (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) :
    (unifiedScaledLaunch P hP twoChunks persistent w).initialCount =
      (unifiedScaledSourceLaunch P hP twoChunks persistent w).initialCount := by
  funext c; cases c <;> rfl

private theorem fireGroup_singleton_update_val {Q : Type} {l : Launch Q} {a : Agent}
    {m final : Machine} {addr : Addr} {mode : Mode} {f : MemCell → MemCell} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [⟨a, .access .update addr mode, .update f⟩] final vs) :
    vs = [some (m.mem.cell addr)] := by
  cases fg with
  | cons _ _ _ hf rest =>
    cases rest with
    | nil => cases hf; rfl

private theorem uniSim_step_forward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {pre : Schedule} {sL uL : Config (UnifiedScaledPC twoChunks)}
    {sS : Config VeriTile.Dist.Frontend.TritonDist.Cursor} {chC : Choice}
    (runPre : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) pre sL)
    (hsim : UniSimConfig P twoChunks persistent sL sS)
    (st : step (unifiedScaledLaunch P hP twoChunks persistent w) sL chC uL) :
    ∃ uS, step (unifiedScaledSourceLaunch P hP twoChunks persistent w) sS chC uS ∧
      UniSimConfig P twoChunks persistent uL uS := by
  obtain ⟨hpend, hnum, hdom, hprodReady, hprodWait, hconsReady, hconsWait⟩ :=
    unifiedScaled_reach_guards hP twoChunks persistent w hw hv runPre
  obtain ⟨hmach, hdomS, hprodRel, hconsRel⟩ := hsim
  have hmemEq : sS.mem = sL.mem := congrArg Machine.mem hmach
  have htrEq : sS.trace = sL.trace := congrArg Machine.trace hmach
  cases st with
  | @deliver pre0 post0 o b old outstanding =>
    rw [hpend] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ access success =>
    subst hcode
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer segment
      obtain ⟨ppc, rfl, hpg⟩ := hprodReady r ch k pc atPC
      have hrel := hprodRel r ch k
      rw [atPC] at hrel
      dsimp only [ProdCursorRel] at hrel
      obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ :=
        prod_program_eq_agentProgram_of_guard P persistent r ch k ppc sL.mem hnum hpg
      have hnxL := prodProgram_next_of_guard P persistent r ch k ppc sL.mem hpg
      have hsegRunS :
          (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
            (prodCursorOf P persistent r ch.val ppc)).run sS.mem = some mem := by
        rw [unifiedScaledSourceLaunch_program_prod, hmemEq, hrunS]
        rw [unifiedScaledLaunch_program_prod] at success; exact success
      have hreadsEq :
          (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
            (prodCursorOf P persistent r ch.val ppc)).reads sS.mem =
          (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).reads sL.mem := by
        rw [unifiedScaledSourceLaunch_program_prod, unifiedScaledLaunch_program_prod, hmemEq, hreadsS]; rfl
      have hwritesEq :
          (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
            (prodCursorOf P persistent r ch.val ppc)).writes sS.mem =
          (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).writes sL.mem := by
        rw [unifiedScaledSourceLaunch_program_prod, unifiedScaledLaunch_program_prod, hmemEq, hwritesS]; rfl
      have haccS : ∀ q,
          q ∈ (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
                (prodCursorOf P persistent r ch.val ppc)).reads sS.mem ∪
              (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
                (prodCursorOf P persistent r ch.val ppc)).writes sS.mem →
          AccessibleAt (unifiedScaledSourceLaunch P hP twoChunks persistent w).symm (prod P r ch k) q ∧
            ¬ InFlight sS.trace q := by
        intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [htrEq]; exact access q hq
      refine ⟨_, step.segment hrel rfl (by rw [unifiedScaledSourceLaunch_program_prod]; rfl) haccS hsegRunS, ?_, ?_, ?_, ?_⟩
      · cases sS; cases sL; cases hmach; simp [hreadsEq, hwritesEq]
      · intro b hnp hnc
        have hba : b ≠ prod P r ch k := fun heq => hnp ⟨r, ch, k, heq⟩
        simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
      · intro r' ch' k'
        by_cases heq : prod P r' ch' k' = prod P r ch k
        · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq
          simp only [Function.update_self, unifiedScaledLaunch_program_prod, unifiedScaledSourceLaunch_program_prod,
            liftProd, hmemEq, hnxL, hnxS]
          cases ppc with
          | counter => exact ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩
          | afterFirst => rfl
          | afterLast => exact ⟨rfl, Or.inr ⟨rfl, rfl⟩⟩
          | reset => rfl
        · simp only [Function.update_of_ne heq]; exact hprodRel r' ch' k'
      · intro r' p'
        have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
        simp only [Function.update_of_ne hne]; exact hconsRel r' p'
    · -- Consumer segment
      obtain ⟨cpc, rfl, hact, hg⟩ := hconsReady r p pc atPC
      have hrel := hconsRel r p
      rw [atPC] at hrel; dsimp only [mapConsCursor] at hrel
      obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ :=
        scaled_program_eq_agentProgram_of_guard (hP := hP) (w := w) hnum hact hg
      have hnxL := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
      have hsegRunS :
          (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
            (cursorOf P twoChunks r cpc)).run sS.mem = some mem := by
        rw [unifiedScaledSourceLaunch_program_cta, hmemEq, hrunS]
        rw [unifiedScaledLaunch_program_cta] at success; exact success
      have hreadsEq :
          (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
            (cursorOf P twoChunks r cpc)).reads sS.mem =
          (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).reads sL.mem := by
        rw [unifiedScaledSourceLaunch_program_cta, unifiedScaledLaunch_program_cta, hmemEq, hreadsS]; rfl
      have hwritesEq :
          (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
            (cursorOf P twoChunks r cpc)).writes sS.mem =
          (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).writes sL.mem := by
        rw [unifiedScaledSourceLaunch_program_cta, unifiedScaledLaunch_program_cta, hmemEq, hwritesS]; rfl
      have haccS : ∀ q,
          q ∈ (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
                (cursorOf P twoChunks r cpc)).reads sS.mem ∪
              (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
                (cursorOf P twoChunks r cpc)).writes sS.mem →
          AccessibleAt (unifiedScaledSourceLaunch P hP twoChunks persistent w).symm (cta r p) q ∧
            ¬ InFlight sS.trace q := by
        intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [htrEq]; exact access q hq
      refine ⟨_, step.segment hrel rfl (by rw [unifiedScaledSourceLaunch_program_cta]; rfl) haccS hsegRunS, ?_, ?_, ?_, ?_⟩
      · cases sS; cases sL; cases hmach; simp [hreadsEq, hwritesEq]
      · intro b hnp hnc
        have hba : b ≠ cta r p := fun heq => hnc ⟨r, p, heq⟩
        simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
      · intro r' ch' k'
        have hne := prod_ne_cta (P := P) r' ch' k' r p
        simp only [Function.update_of_ne hne]; exact hprodRel r' ch' k'
      · intro r' p'
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
          simp only [Function.update_self, unifiedScaledLaunch_program_cta, unifiedScaledSourceLaunch_program_cta,
            liftCons, hmemEq, hnxL, hnxS]
          cases fixedGroup P twoChunks r p cpc <;> rfl
        · simp only [Function.update_of_ne heq]; exact hconsRel r' p'
  | @fire a h t fn final vs atPC owned events =>
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer fire
      obtain ⟨rfl, hcases⟩ := hprodWait r ch k h t fn atPC
      have hrel := hprodRel r ch k
      rw [atPC] at hrel; dsimp only [ProdCursorRel] at hrel
      rcases hcases with ⟨rfl, rfl, hcell01⟩ | ⟨rfl, rfl⟩
      · -- gProdCounter fire
        have hatS : sS.pc (prod P r ch k) =
            some (.waiting ((gProdCounter r ch.val).head.emission (prod P r ch k)) []
              (prodAfterCounterCursor.resume (gProdCounter r ch.val))) := by
          rcases hrel.2 with ⟨_, hs⟩ | ⟨hbad, _⟩
          · exact hs
          · simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hbad
        have hvs : vs = [some (sL.mem.cell (cntCell r.val ch.val))] :=
          fireGroup_singleton_update_val events
        have hevS : FireGroup (unifiedScaledSourceLaunch P hP twoChunks persistent w) (prod P r ch k)
            sS.toMachine [(gProdCounter r ch.val).head.emission (prod P r ch k)] final vs := by
          rw [hmach]
          exact fireGroup_transfer
            (l1 := unifiedScaledLaunch P hP twoChunks persistent w)
            (l2 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
            rfl (initialCount_eq P hP twoChunks persistent w) rfl events
        refine ⟨_, step.fire hatS owned hevS, rfl, ?_, ?_, ?_⟩
        · intro b hnp hnc
          have hba : b ≠ prod P r ch k := fun heq => hnp ⟨r, ch, k, heq⟩
          simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
        · intro r' ch' k'
          by_cases heq : prod P r' ch' k' = prod P r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
            simp only [Function.update_self, ProdCursorRel, hvs]
            rcases hcell01 with hc0 | hc1
            · rw [hc0, prodAfterCounter_resume_eq P persistent r ch.val 0 (Or.inl rfl)]; rfl
            · rw [hc1, prodAfterCounter_resume_eq P persistent r ch.val 1 (Or.inr rfl)]; rfl
          · simp only [Function.update_of_ne heq]; exact hprodRel r' ch' k'
        · intro r' p'
          have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
          simp only [Function.update_of_ne hne]; exact hconsRel r' p'
      · -- gProdBarrier fire
        have hatS : sS.pc (prod P r ch k) =
            some (.waiting ((gProdBarrier r ch.val).head.emission (prod P r ch k)) []
              (prodAfterBarrierCursor.resume (gProdBarrier r ch.val))) := by
          rcases hrel.2 with ⟨hbad, _⟩ | ⟨_, hs⟩
          · simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hbad
          · exact hs
        have hevS : FireGroup (unifiedScaledSourceLaunch P hP twoChunks persistent w) (prod P r ch k)
            sS.toMachine [(gProdBarrier r ch.val).head.emission (prod P r ch k)] final vs := by
          rw [hmach]
          exact fireGroup_transfer
            (l1 := unifiedScaledLaunch P hP twoChunks persistent w)
            (l2 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
            rfl (initialCount_eq P hP twoChunks persistent w) rfl events
        refine ⟨_, step.fire hatS owned hevS, rfl, ?_, ?_, ?_⟩
        · intro b hnp hnc
          have hba : b ≠ prod P r ch k := fun heq => hnp ⟨r, ch, k, heq⟩
          simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
        · intro r' ch' k'
          by_cases heq : prod P r' ch' k' = prod P r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
            simp only [Function.update_self, ProdCursorRel]
            rw [prodAfterBarrier_resume_eq P persistent r ch.val vs]
          · simp only [Function.update_of_ne heq]; exact hprodRel r' ch' k'
        · intro r' p'
          have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
          simp only [Function.update_of_ne hne]; exact hconsRel r' p'
    · -- Consumer fire
      obtain ⟨rfl, cpc, g0, _, _, _, hfn⟩ := hconsWait r p h t fn atPC
      have hatS : sS.pc (cta r p) = some (.waiting h [] (fun xs =>
          match fn xs with
          | .inr cpc' => cursorOf P twoChunks r cpc'
          | .inl _ => RepairedSourceConsumer.arFixedBody.start)) := by
        rw [hconsRel r p, atPC]; rfl
      have hevS : FireGroup (unifiedScaledSourceLaunch P hP twoChunks persistent w) (cta r p)
          sS.toMachine [h] final vs := by
        rw [hmach]
        exact fireGroup_transfer
          (l1 := unifiedScaledLaunch P hP twoChunks persistent w)
          (l2 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
          rfl (initialCount_eq P hP twoChunks persistent w) rfl events
      refine ⟨_, step.fire hatS owned hevS, rfl, ?_, ?_, ?_⟩
      · intro b hnp hnc
        have hba : b ≠ cta r p := fun heq => hnc ⟨r, p, heq⟩
        simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
      · intro r' ch' k'
        have hne := prod_ne_cta (P := P) r' ch' k' r p
        simp only [Function.update_of_ne hne]; exact hprodRel r' ch' k'
      · intro r' p'
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
          simp [Function.update_self, hfn, mapConsCursor]
        · simp only [Function.update_of_ne heq]; exact hconsRel r' p'

private theorem uniSim_step_backward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {pre : Schedule} {sL : Config (UnifiedScaledPC twoChunks)}
    {sS uS : Config VeriTile.Dist.Frontend.TritonDist.Cursor} {chC : Choice}
    (runPre : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) pre sL)
    (hsim : UniSimConfig P twoChunks persistent sL sS)
    (st : step (unifiedScaledSourceLaunch P hP twoChunks persistent w) sS chC uS) :
    ∃ uL, step (unifiedScaledLaunch P hP twoChunks persistent w) sL chC uL ∧
      UniSimConfig P twoChunks persistent uL uS := by
  obtain ⟨hpend, hnum, hdom, hprodReady, hprodWait, hconsReady, hconsWait⟩ :=
    unifiedScaled_reach_guards hP twoChunks persistent w hw hv runPre
  obtain ⟨hmach, hdomS, hprodRel, hconsRel⟩ := hsim
  have hmemEq : sS.mem = sL.mem := congrArg Machine.mem hmach
  have htrEq : sS.trace = sL.trace := congrArg Machine.trace hmach
  cases st with
  | @deliver pre0 post0 o b old outstanding =>
    have hp : sS.pending = [] := (congrArg Machine.pending hmach).trans hpend
    rw [hp] at outstanding; simp at outstanding
  | @segment a cur seg mem atPC hcode _ access success =>
    subst hcode
    have hdomA :
        (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
        (∃ (r : Fin 2) (p : Fin P), a = cta r p) := by
      by_contra hna
      push Not at hna
      exact absurd atPC (by rw [hdomS a (fun ⟨r, ch, k, h⟩ => hna.1 r ch k h) (fun ⟨r, p, h⟩ => hna.2 r p h)]; simp)
    rcases hdomA with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer segment backward
      have hrel := hprodRel r ch k
      cases hpcL : sL.pc (prod P r ch k) with
      | none => rw [hpcL] at hrel; dsimp only [ProdCursorRel] at hrel; rw [hrel] at atPC; cases atPC
      | some cL =>
        rw [hpcL] at hrel
        cases cL with
        | waiting _ _ _ =>
          dsimp only [ProdCursorRel] at hrel
          rcases hrel.2 with ⟨_, h⟩ | ⟨_, h⟩ <;> (rw [h] at atPC; cases atPC)
        | ready pc =>
          obtain ⟨ppc, rfl, hpg⟩ := hprodReady r ch k pc hpcL
          dsimp only [ProdCursorRel] at hrel
          rw [hrel] at atPC; simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at atPC
          subst atPC
          obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ :=
            prod_program_eq_agentProgram_of_guard P persistent r ch k ppc sL.mem hnum hpg
          have hnxL := prodProgram_next_of_guard P persistent r ch k ppc sL.mem hpg
          have hsegRunL :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).run sL.mem =
                some mem := by
            rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]
            rw [← hrunS, ← hmemEq, ← unifiedScaledSourceLaunch_program_prod P hP twoChunks persistent w r ch k]
            exact success
          have hreadsEq :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).reads sL.mem =
              (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
                (prodCursorOf P persistent r ch.val ppc)).reads sS.mem := by
            rw [unifiedScaledLaunch_program_prod, unifiedScaledSourceLaunch_program_prod, hmemEq, hreadsS]; rfl
          have hwritesEq :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).writes sL.mem =
              (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment
                (prodCursorOf P persistent r ch.val ppc)).writes sS.mem := by
            rw [unifiedScaledLaunch_program_prod, unifiedScaledSourceLaunch_program_prod, hmemEq, hwritesS]; rfl
          have haccL : ∀ q,
              q ∈ (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).reads sL.mem ∪
                  (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).writes sL.mem →
              AccessibleAt (unifiedScaledLaunch P hP twoChunks persistent w).symm (prod P r ch k) q ∧
                ¬ InFlight sL.trace q := by
            intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [← htrEq]; exact access q hq
          have hownerL :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl ppc)).agent =
                prod P r ch k := by
            rw [unifiedScaledLaunch_program_prod]; rfl
          refine ⟨_, step.segment hpcL rfl hownerL haccL hsegRunL, ?_, ?_, ?_, ?_⟩
          · cases sS; cases sL; cases hmach; simp [hreadsEq, hwritesEq]
          · intro b hnp hnc
            have hba : b ≠ prod P r ch k := fun heq => hnp ⟨r, ch, k, heq⟩
            simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
          · intro r' ch' k'
            by_cases heq : prod P r' ch' k' = prod P r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq
              simp only [Function.update_self, unifiedScaledLaunch_program_prod, unifiedScaledSourceLaunch_program_prod,
                liftProd, hmemEq, hnxL, hnxS]
              cases ppc with
              | counter => exact ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩
              | afterFirst => rfl
              | afterLast => exact ⟨rfl, Or.inr ⟨rfl, rfl⟩⟩
              | reset => rfl
            · simp only [Function.update_of_ne heq]; exact hprodRel r' ch' k'
          · intro r' p'
            have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
            simp only [Function.update_of_ne hne]; exact hconsRel r' p'
    · -- Consumer segment backward
      have hrel := hconsRel r p
      rw [atPC] at hrel
      cases hpcL : sL.pc (cta r p) with
      | none => rw [hpcL] at hrel; simp [mapConsCursor] at hrel
      | some cL =>
        rw [hpcL] at hrel
        cases cL with
        | waiting _ _ _ => simp [mapConsCursor] at hrel
        | ready pc =>
          obtain ⟨cpc, rfl, hact, hg⟩ := hconsReady r p pc hpcL
          simp only [mapConsCursor, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hrel
          subst hrel
          obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ :=
            scaled_program_eq_agentProgram_of_guard (hP := hP) (w := w) hnum hact hg
          have hnxL := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
          have hsegRunL :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).run sL.mem =
                some mem := by
            rw [unifiedScaledLaunch_program_cta]; dsimp only [liftCons]
            rw [← hrunS, ← hmemEq, ← unifiedScaledSourceLaunch_program_cta P hP twoChunks persistent w r p]
            exact success
          have hreadsEq :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).reads sL.mem =
              (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
                (cursorOf P twoChunks r cpc)).reads sS.mem := by
            rw [unifiedScaledLaunch_program_cta, unifiedScaledSourceLaunch_program_cta, hmemEq, hreadsS]; rfl
          have hwritesEq :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).writes sL.mem =
              (((unifiedScaledSourceLaunch P hP twoChunks persistent w).program (cta r p)).segment
                (cursorOf P twoChunks r cpc)).writes sS.mem := by
            rw [unifiedScaledLaunch_program_cta, unifiedScaledSourceLaunch_program_cta, hmemEq, hwritesS]; rfl
          have haccL : ∀ q,
              q ∈ (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).reads sL.mem ∪
                  (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).writes sL.mem →
              AccessibleAt (unifiedScaledLaunch P hP twoChunks persistent w).symm (cta r p) q ∧
                ¬ InFlight sL.trace q := by
            intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [← htrEq]; exact access q hq
          have hownerL :
              (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).agent =
                cta r p := by
            rw [unifiedScaledLaunch_program_cta, scaledLaunch_program_cta]; rfl
          refine ⟨_, step.segment hpcL rfl hownerL haccL hsegRunL, ?_, ?_, ?_, ?_⟩
          · cases sS; cases sL; cases hmach; simp [hreadsEq, hwritesEq]
          · intro b hnp hnc
            have hba : b ≠ cta r p := fun heq => hnc ⟨r, p, heq⟩
            simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
          · intro r' ch' k'
            have hne := prod_ne_cta (P := P) r' ch' k' r p
            simp only [Function.update_of_ne hne]; exact hprodRel r' ch' k'
          · intro r' p'
            by_cases heq : cta r' p' = cta r p
            · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
              simp only [Function.update_self, unifiedScaledLaunch_program_cta, unifiedScaledSourceLaunch_program_cta,
                liftCons, hmemEq, hnxL, hnxS]
              cases fixedGroup P twoChunks r p cpc <;> rfl
            · simp only [Function.update_of_ne heq]; exact hconsRel r' p'
  | @fire a h t kS final vs atPC owned events =>
    have hdomA :
        (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
        (∃ (r : Fin 2) (p : Fin P), a = cta r p) := by
      by_contra hna
      push Not at hna
      exact absurd atPC (by rw [hdomS a (fun ⟨r, ch, k, h⟩ => hna.1 r ch k h) (fun ⟨r, p, h⟩ => hna.2 r p h)]; simp)
    rcases hdomA with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer fire backward
      have hrel := hprodRel r ch k
      cases hpcL : sL.pc (prod P r ch k) with
      | none => rw [hpcL] at hrel; dsimp only [ProdCursorRel] at hrel; rw [hrel] at atPC; cases atPC
      | some cL =>
        rw [hpcL] at hrel
        cases cL with
        | ready pc =>
          obtain ⟨ppc, rfl, _⟩ := hprodReady r ch k pc hpcL
          dsimp only [ProdCursorRel] at hrel; rw [hrel] at atPC; cases atPC
        | waiting hL tL fnL =>
          obtain ⟨rfl, hcases⟩ := hprodWait r ch k hL tL fnL hpcL
          dsimp only [ProdCursorRel] at hrel
          have hevL : FireGroup (unifiedScaledLaunch P hP twoChunks persistent w) (prod P r ch k)
              sL.toMachine (h :: t) final vs := by
            rw [← hmach]
            exact fireGroup_transfer
              (l1 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
              (l2 := unifiedScaledLaunch P hP twoChunks persistent w)
              rfl (initialCount_eq P hP twoChunks persistent w).symm rfl events
          rcases hcases with ⟨rfl, rfl, hcell01⟩ | ⟨rfl, rfl⟩
          · have hS : sS.pc (prod P r ch k) =
                some (.waiting ((gProdCounter r ch.val).head.emission (prod P r ch k)) []
                  (prodAfterCounterCursor.resume (gProdCounter r ch.val))) := by
              rcases hrel.2 with ⟨_, hs⟩ | ⟨hbad, _⟩
              · exact hs
              · simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hbad
            rw [hS] at atPC
            simp only [Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at atPC
            rcases atPC with ⟨rfl, rfl, rfl⟩
            have hvs : vs = [some (sL.mem.cell (cntCell r.val ch.val))] :=
              fireGroup_singleton_update_val hevL
            refine ⟨_, step.fire hpcL owned hevL, rfl, ?_, ?_, ?_⟩
            · intro b hnp hnc
              have hba : b ≠ prod P r ch k := fun heq => hnp ⟨r, ch, k, heq⟩
              simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
            · intro r' ch' k'
              by_cases heq : prod P r' ch' k' = prod P r ch k
              · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
                simp only [Function.update_self, ProdCursorRel, hvs]
                rcases hcell01 with hc0 | hc1
                · rw [hc0, prodAfterCounter_resume_eq P persistent r ch.val 0 (Or.inl rfl)]; rfl
                · rw [hc1, prodAfterCounter_resume_eq P persistent r ch.val 1 (Or.inr rfl)]; rfl
              · simp only [Function.update_of_ne heq]; exact hprodRel r' ch' k'
            · intro r' p'
              have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
              simp only [Function.update_of_ne hne]; exact hconsRel r' p'
          · have hS : sS.pc (prod P r ch k) =
                some (.waiting ((gProdBarrier r ch.val).head.emission (prod P r ch k)) []
                  (prodAfterBarrierCursor.resume (gProdBarrier r ch.val))) := by
              rcases hrel.2 with ⟨hbad, _⟩ | ⟨_, hs⟩
              · simp [gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hbad
              · exact hs
            rw [hS] at atPC
            simp only [Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at atPC
            rcases atPC with ⟨rfl, rfl, rfl⟩
            refine ⟨_, step.fire hpcL owned hevL, rfl, ?_, ?_, ?_⟩
            · intro b hnp hnc
              have hba : b ≠ prod P r ch k := fun heq => hnp ⟨r, ch, k, heq⟩
              simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
            · intro r' ch' k'
              by_cases heq : prod P r' ch' k' = prod P r ch k
              · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
                simp only [Function.update_self, ProdCursorRel]
                rw [prodAfterBarrier_resume_eq P persistent r ch.val vs]
              · simp only [Function.update_of_ne heq]; exact hprodRel r' ch' k'
            · intro r' p'
              have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
              simp only [Function.update_of_ne hne]; exact hconsRel r' p'
    · -- Consumer fire backward
      have hrel := hconsRel r p
      rw [atPC] at hrel
      cases hpcL : sL.pc (cta r p) with
      | none => rw [hpcL] at hrel; simp [mapConsCursor] at hrel
      | some cL =>
        rw [hpcL] at hrel
        cases cL with
        | ready pc =>
          obtain ⟨cpc, rfl, _, _⟩ := hconsReady r p pc hpcL
          simp [mapConsCursor] at hrel
        | waiting hL tL fnL =>
          obtain ⟨rfl, cpc, g0, _, _, _, hfn⟩ := hconsWait r p hL tL fnL hpcL
          simp only [mapConsCursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hrel
          rcases hrel with ⟨rfl, rfl, rfl⟩
          have hevL : FireGroup (unifiedScaledLaunch P hP twoChunks persistent w) (cta r p)
              sL.toMachine [h] final vs := by
            rw [← hmach]
            exact fireGroup_transfer
              (l1 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
              (l2 := unifiedScaledLaunch P hP twoChunks persistent w)
              rfl (initialCount_eq P hP twoChunks persistent w).symm rfl events
          refine ⟨_, step.fire hpcL owned hevL, rfl, ?_, ?_, ?_⟩
          · intro b hnp hnc
            have hba : b ≠ cta r p := fun heq => hnc ⟨r, p, heq⟩
            simp only [Function.update_of_ne hba]; exact hdomS b hnp hnc
          · intro r' ch' k'
            have hne := prod_ne_cta (P := P) r' ch' k' r p
            simp only [Function.update_of_ne hne]; exact hprodRel r' ch' k'
          · intro r' p'
            by_cases heq : cta r' p' = cta r p
            · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
              simp [Function.update_self, hfn, mapConsCursor]
            · simp only [Function.update_of_ne heq]; exact hconsRel r' p'

private theorem run_snoc {Q : Type} {l : Launch Q} {s t u : Config Q} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st0 _ ih => exact .cons st0 (ih st)

/-- Backward lockstep simulation: every finite execution of the raw `agentProgram` composed
launch `unifiedScaledSourceLaunch` is simulated step-for-step by `unifiedScaledLaunch`. -/
theorem unifiedScaledSource_sim_backward (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {sched : Schedule} {fS : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (runS : Run (unifiedScaledSourceLaunch P hP twoChunks persistent w)
      ((unifiedScaledSourceLaunch P hP twoChunks persistent w).initial init) sched fS) :
    ∃ fL, Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) sched fL ∧
      UniSimConfig P twoChunks persistent fL fS := by
  have go : ∀ {sS tS : Config VeriTile.Dist.Frontend.TritonDist.Cursor} {cs},
      Run (unifiedScaledSourceLaunch P hP twoChunks persistent w) sS cs tS →
      ∀ {sL : Config (UnifiedScaledPC twoChunks)} {pre},
      Run (unifiedScaledLaunch P hP twoChunks persistent w)
        ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) pre sL →
      UniSimConfig P twoChunks persistent sL sS →
      ∃ tL, Run (unifiedScaledLaunch P hP twoChunks persistent w) sL cs tL ∧
        UniSimConfig P twoChunks persistent tL tS := by
    intro sS tS cs runS'
    induction runS' with
    | nil => intro sL _ _ hsim; exact ⟨sL, .nil _, hsim⟩
    | @cons _ _ _ ch _ st _ ih =>
      intro sL pre runPre hsim
      obtain ⟨uL, stL, hsim'⟩ := uniSim_step_backward hw hv runPre hsim st
      obtain ⟨tL, restL, hsimF⟩ := ih (run_snoc runPre stL) hsim'
      exact ⟨tL, .cons stL restL, hsimF⟩
  exact go runS (.nil _) (uniSimConfig_init P hP twoChunks persistent w init)

/-- Forward lockstep simulation from any reachable simulated pair `(sL, sS)`. -/
theorem unifiedScaledSource_sim_forward (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {pre cs : Schedule} {sL tL : Config (UnifiedScaledPC twoChunks)}
    {sS : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (runPre : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) pre sL)
    (hsim : UniSimConfig P twoChunks persistent sL sS)
    (runL : Run (unifiedScaledLaunch P hP twoChunks persistent w) sL cs tL) :
    ∃ tS, Run (unifiedScaledSourceLaunch P hP twoChunks persistent w) sS cs tS ∧
      UniSimConfig P twoChunks persistent tL tS := by
  induction runL generalizing sS pre with
  | nil => exact ⟨sS, .nil _, hsim⟩
  | @cons _ _ _ ch _ st _ ih =>
    obtain ⟨uS, stS, hsim'⟩ := uniSim_step_forward hw hv runPre hsim st
    obtain ⟨tS, restS, hsimF⟩ := ih (run_snoc runPre st) hsim'
    exact ⟨tS, .cons stS restS, hsimF⟩

/-! ### Section 3: Transferred parametric raw `agentProgram` headline theorems -/

/-- Transferred all-schedules `DRF` (zero `CountingEdge`s) on the raw `agentProgram` composed
launch `unifiedScaledSourceLaunch` starting from `gemm_done_flag_ptr = 0`. -/
theorem unifiedScaledSource_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    DRF (unifiedScaledSourceLaunch P hP twoChunks persistent w) init := by
  intro sched final runS
  obtain ⟨fL, runL, hsim⟩ := unifiedScaledSource_sim_backward P hP twoChunks persistent w hw hv runS
  rw [congrArg Machine.history hsim.1]
  exact unifiedScaled_not_dataRace_for P hP twoChunks persistent w hv rfl
    (fun r => by fin_cases r <;> rfl) (fun r => by fin_cases r <;> rfl) runL

/-- Transferred `¬ Fault` on every reachable prefix of `unifiedScaledSourceLaunch`. -/
theorem unifiedScaledSource_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (unifiedScaledSourceLaunch P hP twoChunks persistent w)
        ((unifiedScaledSourceLaunch P hP twoChunks persistent w).initial init) sched final →
      ¬ Fault (unifiedScaledSourceLaunch P hP twoChunks persistent w) final := by
  intro sched final runS hfault
  obtain ⟨fL, runL, hsim⟩ := unifiedScaledSource_sim_backward P hP twoChunks persistent w hw hv runS
  obtain ⟨hpend, _, _, hprodReady, hprodWait, hconsReady, hconsWait⟩ :=
    unifiedScaled_reach_guards hP twoChunks persistent w hw hv runL
  have hnfL := unifiedScaled_no_fault P hP twoChunks persistent w hv sched fL runL
  apply hnfL
  rcases hfault with ⟨a, cur, atPC, hno, hwhy⟩ | ⟨o, ho, _⟩
  · have hdomA :
        (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
        (∃ (r : Fin 2) (p : Fin P), a = cta r p) := by
      by_contra hna
      push Not at hna
      rw [hsim.2.1 a (fun ⟨r, ch, k, h⟩ => hna.1 r ch k h) (fun ⟨r, p, h⟩ => hna.2 r p h)] at atPC
      cases atPC
    rcases hdomA with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hrel := hsim.2.2.1 r ch k
      cases hpcL : fL.pc (prod P r ch k) with
      | none => rw [hpcL] at hrel; dsimp only [ProdCursorRel] at hrel; rw [hrel] at atPC; cases atPC
      | some cL =>
        left; refine ⟨prod P r ch k, cL, hpcL, ?_, ?_⟩
        · rintro ⟨uL, stL⟩
          obtain ⟨uS, stS, _⟩ := uniSim_step_forward hw hv runL hsim stL
          exact hno ⟨uS, stS⟩
        · cases cL with
          | ready _ => trivial
          | waiting hL tL fnL =>
            rw [hpcL] at hrel; dsimp only [ProdCursorRel] at hrel
            rcases hrel with ⟨rfl, ⟨_, hS⟩ | ⟨_, hS⟩⟩ <;>
            · rw [hS] at atPC; cases atPC
              intro ⟨hown, pre, x, post, mid, vs, heq, hfg, hbm⟩
              apply hwhy
              refine ⟨hown, pre, x, post, mid, vs, heq, ?_, ?_⟩
              · rw [hsim.1]
                exact fireGroup_transfer
                  (l1 := unifiedScaledLaunch P hP twoChunks persistent w)
                  (l2 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
                  rfl (initialCount_eq P hP twoChunks persistent w) rfl hfg
              · rcases hbm with ⟨hacc, hav, hpf | ⟨c, cmp, n, m', act, hd, hev, hread, hnh⟩⟩
                · exact ⟨hacc, hav, Or.inl hpf⟩
                · exact ⟨hacc, hav, Or.inr ⟨c, cmp, n, m', act, hd, hev, by
                    rw [← initialCount_eq P hP twoChunks persistent w]; exact hread, hnh⟩⟩
    · have hrel := hsim.2.2.2 r p; rw [atPC] at hrel
      cases hpcL : fL.pc (cta r p) with
      | none => rw [hpcL] at hrel; simp [mapConsCursor] at hrel
      | some cL =>
        left; refine ⟨cta r p, cL, hpcL, ?_, ?_⟩
        · rintro ⟨uL, stL⟩
          obtain ⟨uS, stS, _⟩ := uniSim_step_forward hw hv runL hsim stL
          exact hno ⟨uS, stS⟩
        · cases cL with
          | ready _ => trivial
          | waiting hL tL fnL =>
            rw [hpcL] at hrel; simp only [mapConsCursor, Option.some.injEq] at hrel; subst hrel
            intro ⟨hown, pre, x, post, mid, vs, heq, hfg, hbm⟩
            apply hwhy
            refine ⟨hown, pre, x, post, mid, vs, heq, ?_, ?_⟩
            · rw [hsim.1]
              exact fireGroup_transfer
                (l1 := unifiedScaledLaunch P hP twoChunks persistent w)
                (l2 := unifiedScaledSourceLaunch P hP twoChunks persistent w)
                rfl (initialCount_eq P hP twoChunks persistent w) rfl hfg
            · rcases hbm with ⟨hacc, hav, hpf | ⟨c, cmp, n, m', act, hd, hev, hread, hnh⟩⟩
              · exact ⟨hacc, hav, Or.inl hpf⟩
              · exact ⟨hacc, hav, Or.inr ⟨c, cmp, n, m', act, hd, hev, by
                  rw [← initialCount_eq P hP twoChunks persistent w]; exact hread, hnh⟩⟩
  · have hp : final.pending = [] := (congrArg Machine.pending hsim.1).trans hpend
    rw [hp] at ho; cases ho

/-- Transferred `CanCompleteFromEveryPrefix` on `unifiedScaledSourceLaunch` from `gemm_done_flag_ptr = 0`. -/
theorem unifiedScaledSource_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (unifiedScaledSourceLaunch P hP twoChunks persistent w) init := by
  intro sched fS runS
  obtain ⟨fL, runL, hsim⟩ := unifiedScaledSource_sim_backward P hP twoChunks persistent w hw hv runS
  obtain ⟨rest, gL, runRestL, hcompL⟩ :=
    unifiedScaled_can_complete_from_every_prefix P hP twoChunks persistent w hv sched fL runL
  obtain ⟨gS, runRestS, hsimG⟩ :=
    unifiedScaledSource_sim_forward P hP twoChunks persistent w hw hv runL hsim runRestL
  refine ⟨rest, gS, runRestS, fun a => ?_, by rw [congrArg Machine.pending hsimG.1]; exact hcompL.2⟩
  by_cases hp : ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k
  · obtain ⟨r, ch, k, rfl⟩ := hp
    have hrel := hsimG.2.2.1 r ch k
    rw [hcompL.1 (prod P r ch k)] at hrel; exact hrel
  · by_cases hc : ∃ (r : Fin 2) (p : Fin P), a = cta r p
    · obtain ⟨r, p, rfl⟩ := hc
      rw [hsimG.2.2.2 r p, hcompL.1 (cta r p)]; rfl
    · exact hsimG.2.1 a hp hc

/-- Transferred `Completes` on `unifiedScaledSourceLaunch` from `gemm_done_flag_ptr = 0`. -/
theorem unifiedScaledSource_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    Completes (unifiedScaledSourceLaunch P hP twoChunks persistent w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    unifiedScaledSource_can_complete_from_every_prefix P hP twoChunks persistent w hw hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, unifiedScaledSource_drf P hP twoChunks persistent w hw hv sched final run⟩

/-- Transferred universal functional postcondition (`unifiedScaledPost`) on every completed
schedule of the raw `agentProgram` launch `unifiedScaledSourceLaunch`. -/
theorem unifiedScaledSource_post (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (unifiedScaledSourceLaunch P hP twoChunks persistent w)
        ((unifiedScaledSourceLaunch P hP twoChunks persistent w).initial init) sched final →
      Complete final → unifiedScaledPost P twoChunks inp init final.mem := by
  intro sched final runS hcompS
  obtain ⟨fL, runL, hsim⟩ := unifiedScaledSource_sim_backward P hP twoChunks persistent w hw hv runS
  obtain ⟨hpend, _, hdom, hprodReady, hprodWait, hconsReady, hconsWait⟩ :=
    unifiedScaled_reach_guards hP twoChunks persistent w hw hv runL
  have hcompL : Complete fL := by
    refine ⟨fun a => ?_, fun o ho => by rw [hpend] at ho; cases ho⟩
    cases hpcL : fL.pc a with
    | none => rfl
    | some cL =>
      rcases hdom a (by simp [hpcL]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · have hrel := hsim.2.2.1 r ch k
        rw [hpcL, hcompS.1 (prod P r ch k)] at hrel
        cases cL with
        | ready pc =>
          obtain ⟨ppc, rfl, _⟩ := hprodReady r ch k pc hpcL
          dsimp only [ProdCursorRel] at hrel; cases hrel
        | waiting _ _ _ =>
          dsimp only [ProdCursorRel] at hrel
          rcases hrel.2 with ⟨_, h⟩ | ⟨_, h⟩ <;> cases h
      · have hrel := hsim.2.2.2 r p
        rw [hpcL, hcompS.1 (cta r p)] at hrel
        cases cL with
        | ready pc =>
          obtain ⟨cpc, rfl, _, _⟩ := hconsReady r p pc hpcL
          simp [mapConsCursor] at hrel
        | waiting _ _ _ => simp [mapConsCursor] at hrel
  rw [congrArg Machine.mem hsim.1]
  exact (unifiedScaled_implements_all P hP twoChunks persistent w hv).2 sched fL runL hcompL

/-! ### Section 4: Named concrete geometry corollaries (raw `agentProgram` launch) -/

theorem unified2x2_2chunk_source_drf (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    DRF (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent w) init :=
  unifiedScaledSource_drf 2 (by decide) Bool.true persistent w hw hv

theorem unified2x2_2chunk_source_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    Completes (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent w) init :=
  unifiedScaledSource_completes 2 (by decide) Bool.true persistent w hw hv

theorem unified2x2_2chunk_source_post (persistent : Bool) (w : CellWrites)
    {inp : Inputs 2 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 2 Bool.true inp init) :
    ∀ sched final,
      Run (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent w)
        ((unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent w).initial init) sched final →
      Complete final → unifiedScaledPost 2 Bool.true inp init final.mem :=
  unifiedScaledSource_post 2 (by decide) Bool.true persistent w hw hv

theorem unified32_1chunk_source_drf (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    DRF (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent w) init :=
  unifiedScaledSource_drf 32 (by decide) Bool.false persistent w hw hv

theorem unified32_1chunk_source_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    Completes (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent w) init :=
  unifiedScaledSource_completes 32 (by decide) Bool.false persistent w hw hv

theorem unified32_1chunk_source_post (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.false} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.false inp init) :
    ∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent w)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent w).initial init) sched final →
      Complete final → unifiedScaledPost 32 Bool.false inp init final.mem :=
  unifiedScaledSource_post 32 (by decide) Bool.false persistent w hw hv

theorem unified32_2chunk_source_drf (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    DRF (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w) init :=
  unifiedScaledSource_drf 32 (by decide) Bool.true persistent w hw hv

theorem unified32_2chunk_source_no_fault (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    ∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w).initial init) sched final →
      ¬ Fault (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w) final :=
  unifiedScaledSource_no_fault 32 (by decide) Bool.true persistent w hw hv

theorem unified32_2chunk_source_can_complete (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    CanCompleteFromEveryPrefix (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w) init :=
  unifiedScaledSource_can_complete_from_every_prefix 32 (by decide) Bool.true persistent w hw hv

theorem unified32_2chunk_source_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    Completes (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w) init :=
  unifiedScaledSource_completes 32 (by decide) Bool.true persistent w hw hv

theorem unified32_2chunk_source_post (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    ∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent w).initial init) sched final →
      Complete final → unifiedScaledPost 32 Bool.true inp init final.mem :=
  unifiedScaledSource_post 32 (by decide) Bool.true persistent w hw hv

/-! ### Section 5: Parametric Must-Fail Negative Theorems -/

/-! #### Negative 1: Dropping producer `gemm_done_flag_ptr` notification blocks completion -/

/-- Mutated producer program that drops the `gemm_done_flag_ptr` release (`gProdBarrier`),
finishing immediately after `.afterLast`. -/
def prodNoNotifyProgram (P : Nat) {twoChunks : Bool} (persistent : Bool)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : AgentProgram ProdPC where
  segment := (prodProgram P persistent r ch k).segment
  next pc σ :=
    match pc with
    | .afterLast => .finish
    | _ => (prodProgram P persistent r ch k).next pc σ

/-- Composed `P`-CTA launch identical to `unifiedScaledLaunch` except producers omit the
`gemm_done_flag_ptr` notification store. -/
def unifiedScaledNoNotifyLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) : Launch (UnifiedScaledPC twoChunks) :=
  { unifiedScaledLaunch P hP twoChunks persistent w with
    program := fun a =>
      match a with
      | .thread ⟨r, [pid]⟩ 0 0 =>
        if hr : r < 2 then
          match decodeProdPid P twoChunks pid with
          | some (ch, k) => liftProd (prodNoNotifyProgram P persistent ⟨r, hr⟩ ch k) (prod P ⟨r, hr⟩ ch k)
          | none => (unifiedScaledLaunch P hP twoChunks persistent w).program a
        else (unifiedScaledLaunch P hP twoChunks persistent w).program a
      | _ => (unifiedScaledLaunch P hP twoChunks persistent w).program a }

private def ch0' (twoChunks : Bool) : Fin (chunkCount twoChunks) :=
  ⟨0, by cases twoChunks <;> simp [chunkCount]⟩

private structure NoNotifyInv (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (init : DistState) (s : Config (UnifiedScaledPC twoChunks)) : Prop where
  pending : s.pending = []
  gd0 : ∀ r : Fin 2, s.mem.cell (gemmDoneCell r.val 0) = .of .nat 0
  dom : ∀ a, (s.pc a).isSome →
    (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
    (∃ (r : Fin 2) (p : Fin P), a = cta r p)
  consState : ∀ (r : Fin 2) (p : Fin P),
    (s.pc (cta r p) = some (.ready (.inr .start)) ∧ CutGuard P twoChunks r p .start (s.mem.view (cta r p))) ∨
    s.pc (cta r p) = some (.waiting ((gWaitGemmS r 0).head.emission (cta r p)) []
      (fun _ => .inr (.inChunk (ch0' twoChunks) .localReduce)))
  prodWait : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) h t fn,
    s.pc (prod P r ch k) = some (.waiting h t fn) →
    t = [] ∧ h = (gProdCounter r ch.val).head.emission (prod P r ch k) ∧
    ∀ vs, fn vs ≠ .inl .counter
  prodCounterLoc : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    s.pc (prod P r ch k) = some (.ready (.inl .counter)) →
    DistState.SameLocal (prod P r ch k) init s.mem

private theorem sameLocal_trans' {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  rw [← h23, ← h12]

private theorem noNotify_init {P : Nat} (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    NoNotifyInv P hP twoChunks init ((unifiedScaledNoNotifyLaunch P hP twoChunks persistent w).initial init) where
  pending := rfl
  gd0 r := hv.2.2.2.2.1 r (ch0' twoChunks)
  dom a ha := by
    simp only [Launch.initial, unifiedScaledNoNotifyLaunch, unifiedScaledLaunch] at ha
    cases a with
    | rank _ | group _ _ => simp at ha
    | cta c =>
      rcases c with ⟨r, pid⟩
      match pid with
      | [p] =>
        by_cases hr : r < 2
        · by_cases hp : p < P
          · exact Or.inr ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩
          · simp [hr, hp] at ha
        · simp [hr] at ha
      | [] | _ :: _ :: _ => simp at ha
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      match g, t, pid with
      | 0, 0, [pid0] =>
        by_cases hr : r < 2
        · cases hdec : decodeProdPid P twoChunks pid0 with
          | none => simp [hr, hdec] at ha
          | some chk =>
            have hp := (decodeProdPid_eq_some_iff P twoChunks pid0 chk.1 chk.2).mp hdec
            exact Or.inl ⟨⟨r, hr⟩, chk.1, chk.2, by simp [prod, hp]⟩
        · simp [hr] at ha
      | 0, 0, [] | 0, 0, _ :: _ :: _ | _ + 1, _, _ | _, _ + 1, _ => simp at ha
  consState r p := Or.inl ⟨by
    simp only [Launch.initial, unifiedScaledNoNotifyLaunch, unifiedScaledLaunch_start_cta]; rfl,
    scaled_initView_of_validInit (scaledConsInit_validInit hP hv) r p⟩
  prodWait r ch k h t fn hpc := by
    simp only [Launch.initial, unifiedScaledNoNotifyLaunch, unifiedScaledLaunch_start_prod] at hpc
    cases hpc
  prodCounterLoc _ _ _ _ := by unfold DistState.SameLocal; rfl

private theorem prodInit_of_valid {P : Nat} {twoChunks : Bool} {inp : Inputs P twoChunks}
    {init : DistState} (hv : UnifiedScaledValidInit P twoChunks inp init)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    ProdGuard ch.val (init.view (prod P r ch k)) ∧
    (init.view (prod P r ch k)).regs .nat [] "tile_base" =
      some (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P)) ∧
    (init.view (prod P r ch k)).regs .bf16 [P] "gemm_tile" =
      some (prodGemmTile P twoChunks inp r ch k) := by
  have hreg : (init.view (prod P r ch k)).regs = prodInitRegs P twoChunks inp r ch k := by
    have hctx := hv.2.2.1 r ch k
    simp only [DistState.view, DistState.subView, prod]
    exact congrArg AgentContext.regs hctx
  have h1 : HasReg (init.view (prod P r ch k)) "group_id" .int [] (Tile.scalar (ch.val : Int)) := by
    rw [HasReg, hreg]
    refine ⟨by simp [prodInitRegs, BlockState.setReg], fun dt' sh' hne => ?_⟩
    simp only [prodInitRegs, BlockState.setReg, default]; split_ifs <;> simp_all
  have h2 : HasReg (init.view (prod P r ch k)) "num_block_m" .int [] (Tile.scalar (1 : Int)) := by
    rw [HasReg, hreg]
    refine ⟨by simp [prodInitRegs, BlockState.setReg], fun dt' sh' hne => ?_⟩
    simp only [prodInitRegs, BlockState.setReg, default]; split_ifs <;> simp_all
  have h3 : HasReg (init.view (prod P r ch k)) "tiles_n_this_group" .int [] (Tile.scalar (2 : Int)) := by
    rw [HasReg, hreg]
    refine ⟨by simp [prodInitRegs, BlockState.setReg], fun dt' sh' hne => ?_⟩
    simp only [prodInitRegs, BlockState.setReg, default]; split_ifs <;> simp_all
  exact ⟨⟨h1, h2, h3⟩, by rw [hreg]; simp [prodInitRegs, BlockState.setReg],
         by rw [hreg]; simp [prodInitRegs, BlockState.setReg]⟩

private theorem noNotify_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {s u : Config (UnifiedScaledPC twoChunks)} {chC : Choice}
    (hi : NoNotifyInv P hP twoChunks init s)
    (st : step (unifiedScaledNoNotifyLaunch P hP twoChunks persistent w) s chC u) :
    NoNotifyInv P hP twoChunks init u := by
  have cutGuard_sameLocal : ∀ (r : Fin 2) (p : Fin P) {σ₁ σ₂ : DistState},
      DistState.SameLocal (cta r p) σ₁ σ₂ →
      CutGuard P twoChunks r p .start (σ₁.view (cta r p)) →
      CutGuard P twoChunks r p .start (σ₂.view (cta r p)) := by
    intro r p σ₁ σ₂ hl hg; exact (initView_of_sameLocal hl).mp hg
  have hregsEq : ∀ {a σ₁ σ₂}, DistState.SameLocal a σ₁ σ₂ → (σ₁.view a).regs = (σ₂.view a).regs := by
    intro a σ₁ σ₂ h; simpa [DistState.SameLocal] using congrArg BlockState.regs h
  cases st with
  | @deliver _ _ _ _ _ outstanding => rw [hi.pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    rcases hi.dom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer segment
      have hprog : (unifiedScaledNoNotifyLaunch P hP twoChunks persistent w).program (prod P r ch k) =
          liftProd (prodNoNotifyProgram P persistent r ch k) (prod P r ch k) := by
        unfold unifiedScaledNoNotifyLaunch prod; dsimp only
        rw [dif_pos r.isLt, decodeProdPid_spec]
      rw [hprog] at success
      cases pc with
      | inr _ => simp [liftProd] at success
      | inl ppc =>
        dsimp only [liftProd, prodNoNotifyProgram] at success
        obtain ⟨hpg, _, hloc, _⟩ := prod_segment_preserves_guard P persistent r ch k ppc success
        have hgd' : ∀ r' : Fin 2, mem.cell (gemmDoneCell r'.val 0) = .of .nat 0 := by
          intro r'
          cases ppc with
          | counter =>
            have hloc0 := hi.prodCounterLoc r ch k atPC
            have hregs0 : (s.mem.view (prod P r ch k)).regs = (init.view (prod P r ch k)).regs :=
              (hregsEq hloc0).symm
            obtain ⟨hpg0, htb0, hgt0⟩ := prodInit_of_valid hv r ch k
            have htb' : (s.mem.view (prod P r ch k)).regs .nat [] "tile_base" =
                some (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P)) := by
              rw [hregs0]; exact htb0
            have hgt' : (s.mem.view (prod P r ch k)).regs .bf16 [P] "gemm_tile" =
                some (prodGemmTile P twoChunks inp r ch k) := by
              rw [hregs0]; exact hgt0
            obtain ⟨σ1, hrun1, _, _, _, _, hother1, _, _⟩ :=
              prod_cut_segment_counter P twoChunks persistent (inp := inp) r ch k s.mem hpg.1 htb' hgt'
            have hσ : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
            subst hσ
            rw [hother1 (gemmDoneCell r'.val 0) (fun p' h => by simp [gemmDoneCell, gemmCell] at h)]
            exact hi.gd0 r'
          | afterFirst =>
            obtain ⟨σ1, hrun1, _, _, hcells1, _, _⟩ := prod_cut_segment_afterFirst P persistent r ch k s.mem hpg
            have hσ : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
            subst hσ; rw [hcells1]; exact hi.gd0 r'
          | afterLast =>
            obtain ⟨σ1, hrun1, _, _, _, hcells1, _, _⟩ := prod_cut_segment_afterLast P persistent r ch k s.mem hpg
            have hσ : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
            subst hσ; rw [hcells1]; exact hi.gd0 r'
          | reset =>
            obtain ⟨σ1, hrun1, _, _, _, hother1, _, _⟩ := prod_cut_segment_reset P persistent r ch k s.mem hpg
            have hσ : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
            subst hσ; rw [hother1 _ (by simp [gemmDoneCell, cntCell])]; exact hi.gd0 r'
        refine ⟨hi.pending, hgd', ?_, ?_, ?_, ?_⟩
        · intro b hb; by_cases hba : b = prod P r ch k
          · exact Or.inl ⟨r, ch, k, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
        · intro r' p'
          have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
          simp only [Function.update_of_ne hne]
          rcases hi.consState r' p' with ⟨hpc, hg⟩ | hwait
          · exact Or.inl ⟨hpc, cutGuard_sameLocal r' p' (hloc (cta r' p') hne) hg⟩
          · exact Or.inr hwait
        · intro r' ch' k' h' t' fn' hpc'
          by_cases heq : prod P r' ch' k' = prod P r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
            simp only [Function.update_self, hprog, liftProd, prodNoNotifyProgram] at hpc'
            have hnx := prodProgram_next_of_guard P persistent r ch k ppc s.mem hpg
            cases ppc with
            | counter =>
              simp only [hnx, Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpc'
              refine ⟨hpc'.2.1.symm, hpc'.1.symm, fun vs => ?_⟩
              rw [← hpc'.2.2]; dsimp only; split <;> simp
            | afterFirst => simp [hnx, Next.cursor] at hpc'
            | afterLast => simp [Next.cursor] at hpc'
            | reset => simp [hnx, Next.cursor] at hpc'
          · simp only [Function.update_of_ne heq] at hpc'
            exact hi.prodWait r' ch' k' h' t' fn' hpc'
        · intro r' ch' k' hpc'
          by_cases heq : prod P r' ch' k' = prod P r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
            simp only [Function.update_self, hprog, liftProd, prodNoNotifyProgram] at hpc'
            have hnx := prodProgram_next_of_guard P persistent r ch k ppc s.mem hpg
            cases ppc with
            | counter => simp [hnx, Next.cursor] at hpc'
            | afterFirst => simp [hnx, Next.cursor] at hpc'
            | afterLast => simp [Next.cursor] at hpc'
            | reset => simp [hnx, Next.cursor] at hpc'
          · simp only [Function.update_of_ne heq] at hpc'
            exact sameLocal_trans' (hi.prodCounterLoc r' ch' k' hpc') (hloc (prod P r' ch' k') heq)
    · -- Consumer segment: only `.start` is reachable!
      rcases hi.consState r p with ⟨hpc0, hg0⟩ | hwait0
      · rw [hpc0] at atPC; cases atPC
        have hprog : (unifiedScaledNoNotifyLaunch P hP twoChunks persistent w).program (cta r p) =
            liftCons ((scaledLaunch P hP twoChunks w).program (cta r p)) (cta r p) := by
          unfold unifiedScaledNoNotifyLaunch; exact unifiedScaledLaunch_program_cta P hP twoChunks persistent w r p
        rw [hprog] at success; dsimp only [liftCons] at success
        obtain ⟨σ1, hrun1, _, _, _, hcells1, hloc1, _⟩ :=
          scaled_cut_segment_pure (hP := hP) (w := w) (pc := .start) rfl hg0 (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩)
        have hσ : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
        subst hσ
        have hnx := scaled_prog_next_of_guard (hP := hP) (w := w) (pc := .start) rfl hg0
        refine ⟨hi.pending, fun r' => by rw [hcells1]; exact hi.gd0 r', ?_, ?_, ?_, ?_⟩
        · intro b hb; by_cases hba : b = cta r p
          · exact Or.inr ⟨r, p, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq
            refine Or.inr ?_
            simp only [Function.update_self, hprog, liftCons, hnx, fixedGroup, fixedCont, Next.cursor]
            rfl
          · simp only [Function.update_of_ne heq]
            rcases hi.consState r' p' with ⟨hpc, hg⟩ | hwait
            · exact Or.inl ⟨hpc, cutGuard_sameLocal r' p' (hloc1 (cta r' p') heq) hg⟩
            · exact Or.inr hwait
        · intro r' ch' k' h' t' fn' hpc'
          have hne := prod_ne_cta (P := P) r' ch' k' r p
          simp only [Function.update_of_ne hne] at hpc'
          exact hi.prodWait r' ch' k' h' t' fn' hpc'
        · intro r' ch' k' hpc'
          have hne := prod_ne_cta (P := P) r' ch' k' r p
          simp only [Function.update_of_ne hne] at hpc'
          exact sameLocal_trans' (hi.prodCounterLoc r' ch' k' hpc') (hloc1 (prod P r' ch' k') hne)
      · rw [hwait0] at atPC; cases atPC
  | @fire a h t fn final vs atPC _ events =>
    rcases hi.dom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer fire: ONLY gProdCounter (updates cntCell, never touches gemmDoneCell!)
      obtain ⟨rfl, rfl, hfnNe⟩ := hi.prodWait r ch k h t fn atPC
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | update _ _ _ _ =>
            refine ⟨hi.pending, fun r' => ?_, ?_, ?_, ?_, ?_⟩
            · dsimp only [unifiedScaledNoNotifyLaunch, unifiedScaledLaunch]
              rw [w.read_other s.mem (cntCell r.val ch.val) (gemmDoneCell r'.val 0) _ (by simp [gemmDoneCell, cntCell])]
              exact hi.gd0 r'
            · intro b hb; by_cases hba : b = prod P r ch k
              · exact Or.inl ⟨r, ch, k, hba⟩
              · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb
            · intro r' p'
              have hne : cta r' p' ≠ prod P r ch k := (prod_ne_cta r ch k r' p').symm
              simp only [Function.update_of_ne hne]
              rcases hi.consState r' p' with ⟨hpc, hg⟩ | hwait
              · exact Or.inl ⟨hpc, cutGuard_sameLocal r' p' (w.local_frame s.mem _ _ (cta r' p')) hg⟩
              · exact Or.inr hwait
            · intro r' ch' k' h' t' fn' hpc'
              by_cases heq : prod P r' ch' k' = prod P r ch k
              · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq
                simp only [Function.update_self] at hpc'; cases hpc'
              · simp only [Function.update_of_ne heq] at hpc'
                exact hi.prodWait r' ch' k' h' t' fn' hpc'
            · intro r' ch' k' hpc'
              by_cases heq : prod P r' ch' k' = prod P r ch k
              · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq.symm
                simp only [Function.update_self, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hpc'
                exact False.elim (hfnNe _ hpc')
              · simp only [Function.update_of_ne heq] at hpc'
                exact sameLocal_trans' (hi.prodCounterLoc r' ch' k' hpc')
                  (w.local_frame s.mem _ _ (prod P r' ch' k'))
    · -- Consumer fire: ONLY gWaitGemmS r 0, which CANNOT fire while gemmDoneCell r 0 = 0!
      rcases hi.consState r p with ⟨hpc0, _⟩ | hwait0
      · rw [hpc0] at atPC; cases atPC
      · rw [hwait0] at atPC
        simp only [Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at atPC
        rcases atPC with ⟨rfl, rfl, _⟩
        cases events with
        | cons _ _ _ hf _ =>
          cases hf with
          | wait _ _ _ _ _ old hread henb =>
            have h0 : s.toMachine.count? (unifiedScaledNoNotifyLaunch P hP twoChunks persistent w).initialCount
                (.word (gemmDoneCell r.val 0)) = some 0 := by
              simp [Machine.count?, hi.gd0 r]
            rw [h0] at hread; cases hread; simp [Cmp.holds] at henb

/-- **Must-fail negative 1 (parametric `P ≥ 1, twoChunks : Bool`)**: when producers omit the
`gemm_done_flag_ptr` release (`unifiedScaledNoNotifyLaunch`), starting from `gemm_done_flag_ptr = 0`
cannot complete (`¬ Completes`): every consumer CTA blocks permanently at `gWaitGemmS`. -/
theorem dropped_notify_not_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ¬ Completes (unifiedScaledNoNotifyLaunch P hP twoChunks persistent w) init := by
  rintro ⟨sched, final, hrun, hcomp, _⟩
  have hinv : NoNotifyInv P hP twoChunks init final := by
    have go : ∀ {s t : Config (UnifiedScaledPC twoChunks)} {cs},
        Run (unifiedScaledNoNotifyLaunch P hP twoChunks persistent w) s cs t →
        NoNotifyInv P hP twoChunks init s → NoNotifyInv P hP twoChunks init t := by
      intro s t cs r
      induction r with
      | nil => exact id
      | cons st _ ih => exact fun hi => ih (noNotify_step hv hi st)
    exact go hrun (noNotify_init hP twoChunks persistent w hv)
  have hnone := hcomp.1 (cta 0 ⟨0, hP⟩)
  rcases hinv.consState 0 ⟨0, hP⟩ with ⟨h1, _⟩ | h2
  · rw [hnone] at h1; cases h1
  · rw [hnone] at h2; cases h2

/-- Concrete `P = 32, N_CHUNKS = 2` corollary of must-fail negative 1. -/
theorem dropped_notify_32_2chunk_not_completes (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    ¬ Completes (unifiedScaledNoNotifyLaunch 32 (by decide) Bool.true persistent w) init :=
  dropped_notify_not_completes 32 (by decide) Bool.true persistent w hv

/-! #### Negative 2: Reverting producer `gemm_counter` to release-only breaks `DRF` -/

/-- Pinned release-only `gemm_counter` group (reverting the `.acqRel` repair on `gemm_counter[ch]`). -/
def gProdCounterBuggy (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .atomic (cntCell r.val ch) (.atomic .gpu .release) (.add .nat 1) }

open Classical in
/-- Mutated producer program using release-only `.atomic .gpu .release` on `gemm_counter[ch]`. -/
def prodBuggyCounterProgram (P : Nat) {twoChunks : Bool} (persistent : Bool)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : AgentProgram ProdPC where
  segment := (prodProgram P persistent r ch k).segment
  next pc σ :=
    match pc with
    | .counter =>
      if ProdPcGuard P ch.val .counter (σ.view (prod P r ch k)) then
        .emitGroup ((gProdCounterBuggy r ch.val).head.emission (prod P r ch k)) []
          (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
      else .finish
    | _ => (prodProgram P persistent r ch k).next pc σ

/-- Composed `P`-CTA launch identical to `unifiedScaledLaunch` except producers use pinned
release-only `.gpu .release` on `gemm_counter[ch]`. -/
def unifiedScaledBuggyCounterLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) : Launch (UnifiedScaledPC twoChunks) :=
  { unifiedScaledLaunch P hP twoChunks persistent w with
    program := fun a =>
      match a with
      | .thread ⟨r, [pid]⟩ 0 0 =>
        if hr : r < 2 then
          match decodeProdPid P twoChunks pid with
          | some (ch, k) => liftProd (prodBuggyCounterProgram P persistent ⟨r, hr⟩ ch k) (prod P ⟨r, hr⟩ ch k)
          | none => (unifiedScaledLaunch P hP twoChunks persistent w).program a
        else (unifiedScaledLaunch P hP twoChunks persistent w).program a
      | _ => (unifiedScaledLaunch P hP twoChunks persistent w).program a }

/-- **Must-fail negative 2 (parametric `P ≥ 1, twoChunks : Bool`)**: reverting producer
`gemm_counter` from repaired `.gpu .acqRel` to pinned release-only `.gpu .release` admits an
explicit 9-step finite schedule with a signed `DataRace` on `grouped_gemm_out_ptr[0, 0, 0]`
between producer `(0, ch0, 0)` and consumer CTA `(0, 0)`. -/
theorem unrepaired_counter_scaled_not_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (persistent : Bool) (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ¬ DRF (unifiedScaledBuggyCounterLaunch P hP twoChunks persistent w) init := by
  intro hdrf
  let L := unifiedScaledBuggyCounterLaunch P hP twoChunks persistent w
  let ch0 := ch0' twoChunks
  let p0 : Agent := prod P 0 ch0 0
  let p1 : Agent := prod P 0 ch0 1
  let c0 : Agent := cta 0 ⟨0, hP⟩
  have hp0ne1 : p0 ≠ p1 := fun h => by have := (prod_inj h).2.2; cases this
  have hp0nec : p0 ≠ c0 := prod_ne_cta 0 ch0 0 0 ⟨0, hP⟩
  have hp1nec : p1 ≠ c0 := prod_ne_cta 0 ch0 1 0 ⟨0, hP⟩
  have hnoIF_clean : ∀ (h : History), (∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      ∀ q, ¬ InFlight (h.filterMap Occurrence.event?) q := by
    intro h hcl q ⟨t, hpos, _⟩
    have h0 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      rw [List.countP_eq_zero]; intro ae hae
      obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
      simp only [decide_eq_true_eq]; intro hi
      have hpair : ae = (ae.1, .initiate t) := Prod.ext rfl hi
      rw [hpair] at hxe; exact hcl x hx ae.1 t hxe
    unfold Transfer.pending at hpos; omega
  have hnoPF_nil : ∀ (m : Machine) e, m.pending = [] → ¬ PendingFence m e := by
    intro m e hnil hpf; rcases hpf with ⟨_, h, _⟩ | ⟨_, _, h, _⟩ <;> rw [hnil] at h <;> cases h
  -- Initial config s0
  let s0 := L.initial init
  have hprogP : ∀ k : Fin 2, L.program (prod P 0 ch0 k) =
      liftProd (prodBuggyCounterProgram P persistent 0 ch0 k) (prod P 0 ch0 k) := fun k => by
    unfold L unifiedScaledBuggyCounterLaunch prod; dsimp only
    rw [dif_pos (0 : Fin 2).isLt, decodeProdPid_spec]
  have hprogC : L.program c0 = liftCons ((scaledLaunch P hP twoChunks w).program c0) c0 :=
    unifiedScaledLaunch_program_cta P hP twoChunks persistent w 0 ⟨0, hP⟩
  have hpc0_p0 : s0.pc p0 = some (.ready (.inl .counter)) := by
    simp [s0, Launch.initial, L, unifiedScaledBuggyCounterLaunch, p0, unifiedScaledLaunch_start_prod]
  have hpc0_p1 : s0.pc p1 = some (.ready (.inl .counter)) := by
    simp [s0, Launch.initial, L, unifiedScaledBuggyCounterLaunch, p1, unifiedScaledLaunch_start_prod]
  have hpc0_c0 : s0.pc c0 = some (.ready (.inr .start)) := by
    simp [s0, Launch.initial, L, unifiedScaledBuggyCounterLaunch, c0, unifiedScaledLaunch_start_cta]
  -- Producer guards at init
  have hpg_init : ∀ k : Fin 2, ProdGuard ch0.val (init.view (prod P 0 ch0 k)) ∧
      (init.view (prod P 0 ch0 k)).regs .nat [] "tile_base" =
        some (Tile.scalar (k.val * totalCols P twoChunks + ch0.val * P)) ∧
      (init.view (prod P 0 ch0 k)).regs .bf16 [P] "gemm_tile" =
        some (prodGemmTile P twoChunks inp 0 ch0 k) :=
    fun k => prodInit_of_valid hv 0 ch0 k
  -- Step 1: p0 executes .counter segment (writes gemmCell 0 0 0..P-1)
  obtain ⟨hpg0, htb0, hgt0⟩ := hpg_init 0
  obtain ⟨σ1, hrun1, hr1, hw1, hpg1_p0, hgemm0, hother1, hloc1, _⟩ :=
    prod_cut_segment_counter P twoChunks persistent (inp := inp) 0 ch0 0 init hpg0 htb0 hgt0
  have hstep1 : step L s0 (.agent p0)
      { mem := σ1
        history := [.segment p0 ∅ { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks 0 0 (0 * P + p.val) }]
        pending := []
        pc := Function.update s0.pc p0 (some (.waiting ((gProdCounterBuggy 0 0).head.emission p0) []
          (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) } := by
    have hpsg0 : ProdPcGuard P ch0.val .counter (init.view (prod P 0 ch0 0)) :=
      ⟨hpg0, by rw [htb0]; rfl, by rw [hgt0]; rfl⟩
    have hstep := step.segment (l := L) (s := s0) (a := p0) (pc := .inl .counter) hpc0_p0 rfl
      (by rw [hprogP 0]; rfl)
      (by intro q hq; dsimp only [s0, Launch.initial] at hq
          rw [hprogP 0] at hq; dsimp only [liftProd, prodBuggyCounterProgram] at hq
          rw [hr1, hw1] at hq; rcases hq with h | ⟨p', rfl⟩
          · exact False.elim h
          · exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, p0, prod],
              hnoIF_clean [] (fun _ h => by cases h) _⟩)
      (by dsimp only [s0, Launch.initial]; rw [hprogP 0]; exact hrun1)
    convert hstep using 2
    · dsimp only [s0, Launch.initial]; rw [hprogP 0]; dsimp only [liftProd, prodBuggyCounterProgram]; rw [hr1, hw1]; rfl
    · dsimp only [s0, Launch.initial]; rw [hprogP 0]; dsimp only [liftProd, prodBuggyCounterProgram]; rw [if_pos hpsg0]; rfl
  -- Step 2: p0 fires buggy gProdCounter (reads 0, writes 1)
  have hcnt1 : σ1.cell (cntCell 0 0) = .of .nat 0 := by
    rw [hother1 _ (fun p' h => by simp [cntCell, gemmCell] at h)]
    exact hv.2.2.2.1 0 ch0
  let σ2 := w.put σ1 (cntCell 0 0) (.of .nat 1)
  let s1 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ1
      history := [.segment p0 ∅ { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks 0 0 (0 * P + p.val) }]
      pending := []
      pc := Function.update s0.pc p0 (some (.waiting ((gProdCounterBuggy 0 0).head.emission p0) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) }
  let s2 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ2
      history := s1.history ++ [.issued p0 ((gProdCounterBuggy 0 0).head.emission p0)]
      pending := []
      pc := Function.update s1.pc p0 (some (.ready (.inl .afterFirst))) }
  have hstep2 : step L s1 (.agent p0) s2 := by
    have hf : Fire L s1.toMachine ((gProdCounterBuggy 0 0).head.emission p0) σ2 [] (some (.of .nat 0)) := by
      have hfu := Fire.update (l := L) (s := s1.toMachine) p0 (cntCell 0 0) (.atomic .gpu .release) (AtomicOp.add .nat 1).apply
      simpa [L, unifiedScaledBuggyCounterLaunch, unifiedScaledLaunch, gProdCounterBuggy, SiteEvent.emission,
        AtomicOp.toValue, AtomicOp.apply, s1, hcnt1, σ2] using hfu
    have hstep := step.fire (l := L) (a := p0) (s := s1) (Function.update_self _ _ _)
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdCounterBuggy, SiteEvent.emission, Agent.within, p0, prod])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gProdCounterBuggy, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gProdCounterBuggy, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, cntCell, p0, prod])
        (fun _ q _ _ => hnoIF_clean s1.history (fun x hx _ _ => by simp [s1] at hx; subst hx; simp [Occurrence.event?]) q)
        (hnoPF_nil _ _ rfl) hf (FireGroup.nil _))
    simpa [s2] using hstep
  -- Helper: SameLocal preserves regs (and is transitive)
  have hregsEq : ∀ {a σ₁ σ₂}, DistState.SameLocal a σ₁ σ₂ → (σ₁.view a).regs = (σ₂.view a).regs := by
    intro a σ₁ σ₂ h; simpa [DistState.SameLocal] using congrArg BlockState.regs h
  -- Step 3: p1 executes .counter segment (writes gemmCell 0 1 0..P-1)
  have hregsP1_2 : (σ2.view p1).regs = (init.view p1).regs :=
    ((hregsEq (hloc1 p1 hp0ne1.symm)).trans (hregsEq (w.local_frame σ1 (cntCell 0 0) (.of .nat 1) p1))).symm
  obtain ⟨hpg1_i, htb1_i, hgt1_i⟩ := hpg_init 1
  have hpg1_2 : ProdGuard ch0.val (σ2.view p1) := by
    rcases hpg1_i with ⟨h1, h2, h3⟩
    exact ⟨by unfold HasReg at h1 ⊢; rw [hregsP1_2]; exact h1,
           by unfold HasReg at h2 ⊢; rw [hregsP1_2]; exact h2,
           by unfold HasReg at h3 ⊢; rw [hregsP1_2]; exact h3⟩
  have htb1_2 : (σ2.view p1).regs .nat [] "tile_base" =
      some (Tile.scalar (1 * totalCols P twoChunks + ch0.val * P)) := by
    rw [hregsP1_2]; exact htb1_i
  have hgt1_2 : (σ2.view p1).regs .bf16 [P] "gemm_tile" =
      some (prodGemmTile P twoChunks inp 0 ch0 1) := by
    rw [hregsP1_2]; exact hgt1_i
  obtain ⟨σ3, hrun3, hr3, hw3, hpg3_p1, hgemm1, hother3, hloc3, _⟩ :=
    prod_cut_segment_counter P twoChunks persistent (inp := inp) 0 ch0 1 σ2 hpg1_2 htb1_2 hgt1_2
  let s3 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ3
      history := s2.history ++ [.segment p1 ∅ { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks 0 1 (0 * P + p.val) }]
      pending := []
      pc := Function.update s2.pc p1 (some (.waiting ((gProdCounterBuggy 0 0).head.emission p1) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) }
  have hstep3 : step L s2 (.agent p1) s3 := by
    have hpc2_p1 : s2.pc p1 = some (.ready (.inl .counter)) := by
      simp [s2, s1, Function.update_of_ne hp0ne1.symm, hpc0_p1]
    have hpsg1 : ProdPcGuard P ch0.val .counter (s2.mem.view p1) :=
      ⟨hpg1_2, by change ((σ2.view p1).regs .nat [] "tile_base").isSome; rw [htb1_2]; rfl,
               by change ((σ2.view p1).regs .bf16 [P] "gemm_tile").isSome; rw [hgt1_2]; rfl⟩
    have hstep := step.segment (l := L) (s := s2) (a := p1) (pc := .inl .counter) hpc2_p1 rfl
      (by rw [hprogP 1]; rfl)
      (by intro q hq; rw [hprogP 1] at hq; dsimp only [liftProd, prodBuggyCounterProgram] at hq
          rw [hr3, hw3] at hq; rcases hq with h | ⟨p', rfl⟩
          · exact False.elim h
          · exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, p1, prod],
              hnoIF_clean s2.history (fun x hx _ _ => by simp [s2, s1] at hx; rcases hx with rfl | rfl <;> simp [Occurrence.event?, gProdCounterBuggy, SiteEvent.emission]) _⟩)
      (by rw [hprogP 1]; exact hrun3)
    convert hstep using 2
    · rw [hprogP 1]; dsimp only [liftProd, prodBuggyCounterProgram]; rw [hr3, hw3]; rfl
    · rw [hprogP 1]; dsimp only [liftProd, prodBuggyCounterProgram]; rw [if_pos hpsg1]; rfl
  -- Step 4: p1 fires buggy gProdCounter (reads 1, writes 2 → moves to .afterLast)
  have hcnt3 : σ3.cell (cntCell 0 0) = .of .nat 1 := by
    rw [hother3 _ (fun p' h => by simp [cntCell, gemmCell] at h)]
    exact w.read_same σ1 (cntCell 0 0) (.of .nat 1)
  let σ4 := w.put σ3 (cntCell 0 0) (.of .nat 2)
  let s4 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ4
      history := s3.history ++ [.issued p1 ((gProdCounterBuggy 0 0).head.emission p1)]
      pending := []
      pc := Function.update s3.pc p1 (some (.ready (.inl .afterLast))) }
  have hstep4 : step L s3 (.agent p1) s4 := by
    have hf : Fire L s3.toMachine ((gProdCounterBuggy 0 0).head.emission p1) σ4 [] (some (.of .nat 1)) := by
      have hfu := Fire.update (l := L) (s := s3.toMachine) p1 (cntCell 0 0) (.atomic .gpu .release) (AtomicOp.add .nat 1).apply
      simpa [L, unifiedScaledBuggyCounterLaunch, unifiedScaledLaunch, gProdCounterBuggy, SiteEvent.emission,
        AtomicOp.toValue, AtomicOp.apply, s3, hcnt3, σ4] using hfu
    have hstep := step.fire (l := L) (a := p1) (s := s3) (Function.update_self _ _ _)
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdCounterBuggy, SiteEvent.emission, Agent.within, p1, prod])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gProdCounterBuggy, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gProdCounterBuggy, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, cntCell, p1, prod])
        (fun _ q _ _ => hnoIF_clean s3.history (fun x hx _ _ => by simp [s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterBuggy, SiteEvent.emission]) q)
        (hnoPF_nil _ _ rfl) hf (FireGroup.nil _))
    simpa [s4] using hstep
  -- Step 5: p1 executes .afterLast segment
  have hpg4_p1 : ProdGuard ch0.val (σ4.view p1) := by
    have hr := (hregsEq (w.local_frame σ3 (cntCell 0 0) (.of .nat 2) p1)).symm
    rcases hpg3_p1 with ⟨h1, h2, h3⟩
    exact ⟨by unfold HasReg at h1 ⊢; rw [hr]; exact h1,
           by unfold HasReg at h2 ⊢; rw [hr]; exact h2,
           by unfold HasReg at h3 ⊢; rw [hr]; exact h3⟩
  obtain ⟨σ5, hrun5, hr5, hw5, _, hcells5, hloc5, _⟩ :=
    prod_cut_segment_afterLast P persistent 0 ch0 1 σ4 hpg4_p1
  let s5 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ5
      history := s4.history ++ [.segment p1 ∅ ∅]
      pending := []
      pc := Function.update s4.pc p1 (some (.waiting ((gProdBarrier 0 0).head.emission p1) [] (fun _ => .inl .reset))) }
  have hstep5 : step L s4 (.agent p1) s5 := by
    have hnx5 := prodProgram_next_of_guard P persistent 0 ch0 1 .afterLast σ4 hpg4_p1
    have hstep := step.segment (l := L) (s := s4) (a := p1) (pc := .inl .afterLast) (by simp only [s4, Function.update_self]) rfl
      (by rw [hprogP 1]; rfl)
      (by intro q hq; rw [hprogP 1] at hq; dsimp only [liftProd, prodBuggyCounterProgram] at hq; rw [hr5, hw5] at hq; simp at hq)
      (by rw [hprogP 1]; exact hrun5)
    convert hstep using 2
    · rw [hprogP 1]; dsimp only [liftProd, prodBuggyCounterProgram]; rw [hr5, hw5]
    · rw [hprogP 1]; dsimp only [liftProd, prodBuggyCounterProgram]; rw [hnx5]; rfl
  -- Step 6: p1 fires gProdBarrier (sets gemmDoneCell 0 0 := 1)
  have hgd5 : σ5.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [hcells5, w.read_other σ3 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [gemmDoneCell, cntCell]),
        hother3 _ (fun p' h => by simp [gemmDoneCell, gemmCell] at h),
        w.read_other σ1 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [gemmDoneCell, cntCell]),
        hother1 _ (fun p' h => by simp [gemmDoneCell, gemmCell] at h)]
    exact hv.2.2.2.2.1 0 ch0
  let σ6 := w.put σ5 (gemmDoneCell 0 0) (.of .nat 1)
  let s6 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ6
      history := s5.history ++ [.issued p1 ((gProdBarrier 0 0).head.emission p1)]
      pending := []
      pc := Function.update s5.pc p1 (some (.ready (.inl .reset))) }
  have hstep6 : step L s5 (.agent p1) s6 := by
    have hf : Fire L s5.toMachine ((gProdBarrier 0 0).head.emission p1) σ6 [] (some (.of .nat 0)) := by
      have hfu := Fire.update (l := L) (s := s5.toMachine) p1 (gemmDoneCell 0 0) (.atomic .sys .release) (AtomicOp.add .nat 1).apply
      simpa [L, unifiedScaledBuggyCounterLaunch, unifiedScaledLaunch, gProdBarrier, SiteEvent.emission,
        AtomicOp.toValue, AtomicOp.apply, s5, hgd5, σ6] using hfu
    have hstep := step.fire (l := L) (a := p1) (s := s5) (Function.update_self _ _ _)
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdBarrier, SiteEvent.emission, Agent.within, p1, prod])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gProdBarrier, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, p1, prod])
        (fun _ q _ _ => hnoIF_clean s5.history (fun x hx _ _ => by simp [s5, s4, s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterBuggy, SiteEvent.emission]) q)
        (hnoPF_nil _ _ rfl) hf (FireGroup.nil _))
    simpa [s6] using hstep
  -- Step 7: c0 executes .start segment
  have hsameC0_6 : DistState.SameLocal c0 init σ6 := by
    have h1 := hloc1 c0 hp0nec.symm
    have h2 := w.local_frame σ1 (cntCell 0 0) (.of .nat 1) c0
    have h3 := hloc3 c0 hp1nec.symm
    have h4 := w.local_frame σ3 (cntCell 0 0) (.of .nat 2) c0
    have h5 := hloc5 c0 hp1nec.symm
    have h6 := w.local_frame σ5 (gemmDoneCell 0 0) (.of .nat 1) c0
    unfold DistState.SameLocal at *
    have hfin : ∀ (a b c : DistState),
        { a.view c0 with mem := (b.view c0).mem } = b.view c0 →
        { b.view c0 with mem := (c.view c0).mem } = c.view c0 →
        { a.view c0 with mem := (c.view c0).mem } = c.view c0 := by
      intro a b c hab hbc; rw [← hbc, ← hab]
    exact hfin _ _ _ (hfin _ _ _ (hfin _ _ _ (hfin _ _ _ (hfin _ _ _ h1 h2) h3) h4) h5) h6
  have hcgC0_6 : CutGuard P twoChunks 0 ⟨0, hP⟩ .start (σ6.view c0) :=
    (initView_of_sameLocal hsameC0_6).mp (scaled_initView_of_validInit (scaledConsInit_validInit hP hv) 0 ⟨0, hP⟩)
  obtain ⟨σ7, hrun7, hr7, hw7, hcv7, hcells7, _, _⟩ :=
    scaled_cut_segment_pure (hP := hP) (w := w) (r := 0) (p := ⟨0, hP⟩) (pc := .start) rfl hcgC0_6
      (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩)
  let s7 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ7
      history := s6.history ++ [.segment c0 ∅ ∅]
      pending := []
      pc := Function.update s6.pc c0 (some (.waiting ((gWaitGemmS 0 0).head.emission c0) []
        (fun _ => .inr (.inChunk ch0 .localReduce)))) }
  have hstep7 : step L s6 (.agent c0) s7 := by
    have hpc6_c0 : s6.pc c0 = some (.ready (.inr .start)) := by
      simp [s6, s5, s4, s3, s2, s1, Function.update_of_ne hp1nec.symm, Function.update_of_ne hp0nec.symm, hpc0_c0]
    have hnx7 := scaled_prog_next_of_guard (hP := hP) (w := w) (r := 0) (p := ⟨0, hP⟩) (pc := .start) rfl hcgC0_6
    have hstep := step.segment (l := L) (s := s6) (a := c0) (pc := .inr .start) hpc6_c0 rfl
      (by rw [hprogC, scaledLaunch_program_cta]; rfl)
      (by intro q hq; rw [hprogC] at hq; dsimp only [liftCons] at hq; rw [hr7, hw7] at hq; simp at hq)
      (by rw [hprogC]; exact hrun7)
    convert hstep using 2
    · rw [hprogC]; dsimp only [liftCons]; rw [hr7, hw7]
    · rw [hprogC]; dsimp only [liftCons]; rw [hnx7]; rfl
  -- Step 8: c0 fires gWaitGemmS 0 0 (reads gemmDoneCell 0 0 = 1)
  have hgd7 : σ7.cell (gemmDoneCell 0 0) = .of .nat 1 := by
    rw [hcells7]; exact w.read_same σ5 (gemmDoneCell 0 0) (.of .nat 1)
  let s8 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ7
      history := s7.history ++ [.issued c0 ((gWaitGemmS 0 0).head.emission c0)]
      pending := []
      pc := Function.update s7.pc c0 (some (.ready (.inr (.inChunk ch0 .localReduce)))) }
  have hstep8 : step L s7 (.agent c0) s8 := by
    have hf : Fire L s7.toMachine ((gWaitGemmS 0 0).head.emission c0) σ7 [] (some (.of .nat 1)) :=
      Fire.wait c0 (.word (gemmDoneCell 0 0)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, s7, hgd7]) rfl
    have hstep := step.fire (l := L) (a := c0) (s := s7) (Function.update_self c0 _ s6.pc)
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gWaitGemmS, SiteEvent.emission, Agent.within, Agent.cta?, c0, cta])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gWaitGemmS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gWaitGemmS, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, c0, cta])
        (fun _ q _ _ => hnoIF_clean s7.history (fun x hx _ _ => by simp [s7, s6, s5, s4, s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterBuggy, gProdBarrier, SiteEvent.emission]) q)
        (hnoPF_nil _ _ rfl) hf (FireGroup.nil _))
    simpa [s8] using hstep
  -- Step 9: c0 executes .localReduce segment (plain read of gemmCell 0 0 0 & gemmCell 0 1 0)
  have hgc0_7 : σ7.cell (gemmCell P twoChunks 0 0 (ch0.val * P + 0)) = .of .bf16 (some (inp 0 0 (colOf P twoChunks ch0 ⟨0, hP⟩))) := by
    rw [hcells7, w.read_other σ5 (gemmDoneCell 0 0) _ _ (by simp [gemmCell, gemmDoneCell]),
        hcells5, w.read_other σ3 (cntCell 0 0) _ _ (by simp [gemmCell, cntCell]),
        hother3 _ (fun p' h => by
          have ho := congrArg Addr.offset h
          simp [gemmCell, totalCols, chunkCount, ch0, ch0'] at ho
          cases twoChunks <;> simp at ho <;> omega),
        w.read_other σ1 (cntCell 0 0) _ _ (by simp [gemmCell, cntCell])]
    exact hgemm0 ⟨0, hP⟩
  have hgc1_7 : σ7.cell (gemmCell P twoChunks 0 1 (ch0.val * P + 0)) = .of .bf16 (some (inp 0 1 (colOf P twoChunks ch0 ⟨0, hP⟩))) := by
    rw [hcells7, w.read_other σ5 (gemmDoneCell 0 0) _ _ (by simp [gemmCell, gemmDoneCell]),
        hcells5, w.read_other σ3 (cntCell 0 0) _ _ (by simp [gemmCell, cntCell])]
    exact hgemm1 ⟨0, hP⟩
  have hcv7' : CutGuard P twoChunks 0 ⟨0, hP⟩ (.inChunk ch0 .localReduce) (σ7.view c0) := hcv7
  obtain ⟨σ9, hrun9, hr9, hw9, _, _, _, _, _⟩ :=
    scaled_cut_segment_localReduce (hP := hP) (w := w) (r := 0) (p := ⟨0, hP⟩) (ch := ch0) hcv7' hgc0_7 hgc1_7
  let s9 : Config (UnifiedScaledPC twoChunks) :=
    { mem := σ9
      history := s8.history ++ [.segment c0 {gemmCell P twoChunks 0 0 0, gemmCell P twoChunks 0 1 0} {reduceCell 0 0}]
      pending := []
      pc := Function.update s8.pc c0 ((((L.program c0).next (.inr (.inChunk ch0 .localReduce)) σ7)).cursor) }
  have hstep9 : step L s8 (.agent c0) s9 := by
    have hstep := step.segment (l := L) (s := s8) (a := c0) (pc := .inr (.inChunk ch0 .localReduce)) (by simp only [s8, Function.update_self]) rfl
      (by rw [hprogC, scaledLaunch_program_cta]; rfl)
      (by intro q hq; rw [hprogC] at hq; dsimp only [liftCons] at hq; rw [hr9, hw9] at hq
          have hno9 := hnoIF_clean s8.history (fun x hx _ _ => by simp [s8, s7, s6, s5, s4, s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterBuggy, gProdBarrier, gWaitGemmS, SiteEvent.emission]) q
          rcases hq with (h | h) | h
          · exact ⟨by rw [h]; simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, c0, cta], hno9⟩
          · rw [Set.mem_singleton_iff] at h
            exact ⟨by rw [h]; simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, c0, cta], hno9⟩
          · rw [Set.mem_singleton_iff] at h
            exact ⟨by rw [h]; simp [AccessibleAt, Accessible, Agent.rankOf, reduceCell, c0, cta], hno9⟩)
      (by rw [hprogC]; exact hrun9)
    have hhist9 : s8.history ++ [.segment c0 (((L.program c0).segment (.inr (.inChunk ch0 .localReduce))).reads s8.mem)
        (((L.program c0).segment (.inr (.inChunk ch0 .localReduce))).writes s8.mem)] = s9.history := by
      dsimp only [s9, s8]; rw [hprogC]; dsimp only [liftCons]; rw [hr9, hw9]; simp [ch0, ch0']
    simpa only [s9, hhist9] using hstep
  -- Combine 9 steps into a Run
  have hrun : Run L s0 [.agent p0, .agent p0, .agent p1, .agent p1, .agent p1, .agent p1, .agent c0, .agent c0, .agent c0] s9 :=
    Run.cons hstep1 (Run.cons hstep2 (Run.cons hstep3 (Run.cons hstep4 (Run.cons hstep5
      (Run.cons hstep6 (Run.cons hstep7 (Run.cons hstep8 (Run.cons hstep9 (Run.nil s9)))))))))
  -- Apply DRF to derive a contradiction with the DataRace between index 0 and index 8!
  apply hdrf _ s9 hrun
  let qRace : Addr := gemmCell P twoChunks 0 0 0
  have h0 : s9.history[0]? = some (.segment p0 ∅ { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks 0 0 (0 * P + p.val) }) := by
    simp [s9, s8, s7, s6, s5, s4, s3, s2, s1]
  have h8 : s9.history[8]? = some (.segment c0 {gemmCell P twoChunks 0 0 0, gemmCell P twoChunks 0 1 0} {reduceCell 0 0}) := by
    simp [s9, s8, s7, s6, s5, s4, s3, s2, s1]
  refine ⟨0, 8, _, _, qRace, .store, .load, .plain, .plain, by decide, h0, h8,
    ⟨⟨0, hP⟩, by simp [qRace]⟩, Or.inl rfl, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  -- Prove ¬ HB L s9.history qRace 0 8 by showing {0, 1} is closed under DirectHB!
  have hclosed : ∀ i j, i < 2 → DirectHB L s9.history qRace i j → j < 2 := by
    intro i j hi2 hd
    rcases hd with ⟨x, y, hxi, hyj, hij, hkind⟩
    have hjLen : j < 9 := by
      have h := (List.getElem?_eq_some_iff.mp hyj).1
      simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at h; exact h
    rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hinitX, _⟩ | ⟨a, b, c, m, hex, hey, hrel, _, hsync⟩ | hcount | hbar | hquiet
    · -- PO: only indices 0, 1 have program? = some p0; indices 2..8 have p1 or c0
      interval_cases i <;> interval_cases j <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi hyj; subst hxi; subst hyj;
         simp [Occurrence.program?] at hpx hpy; subst hpx; try omega)
      all_goals first | exact False.elim (hp0ne1 hpy.symm) | exact False.elim (hp0nec hpy.symm)
    · -- RoundEdge: neither index 0 nor index 1 is a .bump
      rcases hround with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩
      interval_cases i <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hsrc; simp [Occurrence.event?, gProdCounterBuggy, SiteEvent.emission] at hsrc)
    · -- initiate: neither index 0 nor index 1 is .initiate
      interval_cases i <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi; subst hxi;
         simp [Occurrence.event?, gProdCounterBuggy, SiteEvent.emission] at hinitX)
    · -- SyncEdge: index 0 has no event?; index 1 releases cntCell 0 0, and NO index 2..8 acquires cntCell 0 0!
      interval_cases i
      · simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi; subst hxi; simp [Occurrence.event?] at hex
      · simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi; subst hxi
        simp only [Occurrence.event?, Option.some.injEq] at hex; subst hex
        simp only [gProdCounterBuggy, SiteEvent.emission, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
          Option.some.injEq, Prod.mk.injEq] at hrel
        rcases hrel with ⟨rfl, rfl⟩
        rcases hsync with ⟨c', m1, m2, hrel', hacq', hpairs⟩
        simp only [gProdCounterBuggy, SiteEvent.emission, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
          Option.some.injEq, Prod.mk.injEq] at hrel'
        rcases hrel' with ⟨rfl, rfl⟩
        -- Check every j ∈ 2..8: none has acquireOf? = some (.word (cntCell 0 0), m2) with m2.acquires = true!
        interval_cases j <;> try omega
        all_goals
          simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hyj; subst hyj
          simp [Occurrence.event?, gProdCounterBuggy, gProdBarrier, gWaitGemmS, SiteEvent.emission] at hey
          try (subst hey; simp only [Event.acquireOf?, AccessKind.reads, ↓reduceIte,
               Option.some.injEq, Prod.mk.injEq, Counter.word.injEq] at hacq';
               rcases hacq' with ⟨haddr, rfl⟩;
               first
               | (simp [Mode.Pairs, MemOrder.acquires] at hpairs; done)
               | exact absurd (congrArg (fun a => a.region.name) haddr) (by decide))
    · -- CountingEdge: neither index 0 nor index 1 is a .bump
      rcases hcount with ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩
      interval_cases i <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hsrc; simp [Occurrence.event?, gProdCounterBuggy, SiteEvent.emission] at hsrc;
         try (rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump))
    · -- BarrierCompletionEdge: neither index 0 nor index 1 is .delivered
      obtain ⟨_, _, _, hdel⟩ := hbar.delivered
      interval_cases i <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hdel
    · -- QuietCompletionEdge: neither index 0 nor index 1 is .delivered
      obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
      interval_cases i <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hdel
  intro hhb
  have hlt2 : ∀ i j, HB L s9.history qRace i j → i < 2 → j < 2 := by
    intro i j h
    induction h with
    | single d => exact fun hi => hclosed _ _ hi d
    | tail _ d ih => exact fun hi => hclosed _ _ (ih hi) d
  have := hlt2 0 8 hhb (by decide)
  omega

/-- Concrete `P = 32, N_CHUNKS = 2` corollary of must-fail negative 2. -/
theorem unrepaired_counter_32_2chunk_not_drf (persistent : Bool) (w : CellWrites)
    {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : UnifiedScaledValidInit 32 Bool.true inp init) :
    ¬ DRF (unifiedScaledBuggyCounterLaunch 32 (by decide) Bool.true persistent w) init :=
  unrepaired_counter_scaled_not_drf 32 (by decide) Bool.true persistent w hv

#axiomsClean unifiedScaledSource_drf
#axiomsClean unifiedScaledSource_no_fault
#axiomsClean unifiedScaledSource_can_complete_from_every_prefix
#axiomsClean unifiedScaledSource_completes
#axiomsClean unifiedScaledSource_post
#axiomsClean unified2x2_2chunk_source_drf
#axiomsClean unified2x2_2chunk_source_completes
#axiomsClean unified2x2_2chunk_source_post
#axiomsClean unified32_1chunk_source_drf
#axiomsClean unified32_1chunk_source_completes
#axiomsClean unified32_1chunk_source_post
#axiomsClean unified32_2chunk_source_drf
#axiomsClean unified32_2chunk_source_no_fault
#axiomsClean unified32_2chunk_source_can_complete
#axiomsClean unified32_2chunk_source_completes
#axiomsClean unified32_2chunk_source_post
#axiomsClean dropped_notify_not_completes
#axiomsClean dropped_notify_32_2chunk_not_completes
#axiomsClean unrepaired_counter_scaled_not_drf
#axiomsClean unrepaired_counter_32_2chunk_not_drf
#print_trust_assumptions unifiedScaledSource_drf
#print_trust_assumptions unifiedScaledSource_no_fault
#print_trust_assumptions unifiedScaledSource_can_complete_from_every_prefix
#print_trust_assumptions unifiedScaledSource_completes
#print_trust_assumptions unifiedScaledSource_post
#print_trust_assumptions dropped_notify_not_completes
#print_trust_assumptions unrepaired_counter_scaled_not_drf

end
end VeriTile.Bench.MoeReduceAR.UnifiedScaledRawTransfer

