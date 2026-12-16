import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Scaled Compiled Consumer Proofs for MoE D5 (`moe_reduce_ar`, `#188`)

Proves `DRF` (zero `CountingEdge`s), `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`,
`Completes`, and `ImplementsAll` against signed S7.3 `Reference.output` for the
parametric `P`-CTA × `N_CHUNKS ∈ {1, 2}` compiled repaired consumer launch
`ScaledConsumer.scaledLaunch P hP twoChunks w` (executing `RepairedSourceConsumer.arFixedBody`
directly through `agentProgramLocal`).

Instantiates three concrete scaling corollaries:
1. `multiChunk2x2_*`: `P = 2, N_CHUNKS = 2` (`N = 4`, 4 barrier phases `2, 4, 6, 8`,
   chunk-0 and chunk-1 `gemm_done_flag_ptr[0..1]` and `topk_done_ptr[0..1]`).
2. `commSM32_1chunk_*`: `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = N_per_chunk = 32`,
   `16 ∣ 32`, 2 barrier phases `32, 64`).
3. `commSM32_2chunk_*`: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N_CHUNKS = 2`,
   `N = 64`, `N_per_chunk = 32`, `16 ∣ 32`, 4 barrier phases `32, 64, 96, 128`). -/

namespace VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: List-sum & pigeonhole helpers for arbitrary `P ≥ 1` -/

private theorem list_sum_le_mul_length {α : Type} (l : List α) (f : α → Nat) (k : Nat)
    (hle : ∀ x ∈ l, f x ≤ k) :
    (l.map f).sum ≤ k * l.length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have ha : f a ≤ k := hle a (List.mem_cons_self ..)
    have ht : (t.map f).sum ≤ k * t.length := ih (fun x hx => hle x (List.mem_cons_of_mem a hx))
    have hmul : k * (t.length + 1) = k + k * t.length := by ring
    omega

private theorem all_eq_of_list_sum_ge_mul {α : Type} (l : List α) (f : α → Nat) (k : Nat)
    (hle : ∀ x ∈ l, f x ≤ k) (hge : k * l.length ≤ (l.map f).sum) :
    ∀ x ∈ l, f x = k := by
  induction l with
  | nil => intro x hx; cases hx
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons] at hge
    have ha : f a ≤ k := hle a (List.mem_cons_self ..)
    have htLe : (t.map f).sum ≤ k * t.length :=
      list_sum_le_mul_length t f k (fun x hx => hle x (List.mem_cons_of_mem a hx))
    have hmul : k * (t.length + 1) = k + k * t.length := by ring
    have haEq : f a = k := by omega
    have htGe : k * t.length ≤ (t.map f).sum := by omega
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hxt
    · exact haEq
    · exact ih (fun y hy => hle y (List.mem_cons_of_mem a hy)) htGe x hxt

private theorem list_sum_ge_mul_of_all_ge {α : Type} (l : List α) (f : α → Nat) (k : Nat)
    (hge : ∀ x ∈ l, k ≤ f x) :
    k * l.length ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have ha : k ≤ f a := hge a (List.mem_cons_self ..)
    have ht : k * t.length ≤ (t.map f).sum := ih (fun x hx => hge x (List.mem_cons_of_mem a hx))
    have hmul : k * (t.length + 1) = k + k * t.length := by ring
    omega

private theorem finRange_sum_update_add {P : Nat} (f : Fin P → Nat) (p0 : Fin P) (δ : Nat) :
    ((List.finRange P).map (Function.update f p0 (f p0 + δ))).sum =
      ((List.finRange P).map f).sum + δ := by
  have go : ∀ (l : List (Fin P)), l.Nodup → p0 ∈ l →
      (l.map (Function.update f p0 (f p0 + δ))).sum = (l.map f).sum + δ := by
    intro l hnd hmem
    induction l with
    | nil => cases hmem
    | cons a t ih =>
      rcases List.nodup_cons.mp hnd with ⟨hnot, hndt⟩
      simp only [List.map_cons, List.sum_cons]
      by_cases h : a = p0
      · subst h
        have htail : t.map (Function.update f a (f a + δ)) = t.map f := by
          apply List.map_congr_left
          intro x hxt
          have hne : x ≠ a := fun heq => hnot (heq ▸ hxt)
          simp [Function.update_of_ne hne]
        rw [Function.update_self, htail]; omega
      · have hmemt : p0 ∈ t := (List.mem_cons.mp hmem).resolve_left (Ne.symm h)
        rw [Function.update_of_ne h, ih hndt hmemt]; omega
  exact go (List.finRange P) (List.nodup_finRange P) (List.mem_finRange p0)

private theorem finRange_sum_eq_zero {P : Nat} (f : Fin P → Nat) (h0 : ∀ p, f p = 0) :
    ((List.finRange P).map f).sum = 0 := by
  have go : ∀ (l : List (Fin P)), (l.map f).sum = 0 := by
    intro l; induction l with
    | nil => rfl
    | cons a t ih => simp [h0 a, ih]
  exact go (List.finRange P)

private theorem finRange_sum_congr {P : Nat} {f g : Fin P → Nat} (h : ∀ p, f p = g p) :
    ((List.finRange P).map f).sum = ((List.finRange P).map g).sum := by
  congr 1; apply List.map_congr_left; intro p _; exact h p

private theorem exists_min_of_nonempty {α : Type} [DecidableEq α] (l : List α) (hne : l ≠ []) (f : α → Nat) :
    ∃ x ∈ l, ∀ y ∈ l, f x ≤ f y := by
  induction l with
  | nil => exact False.elim (hne rfl)
  | cons a t ih =>
    cases t with
    | nil => exact ⟨a, List.mem_cons_self .., fun y hy => by rw [List.mem_singleton.mp hy]⟩
    | cons b t' =>
      obtain ⟨m, hm, hmin⟩ := ih (List.cons_ne_nil b t')
      by_cases hle : f a ≤ f m
      · refine ⟨a, List.mem_cons_self .., fun y hy => ?_⟩
        rcases List.mem_cons.mp hy with rfl | hyt
        · exact Nat.le_refl _
        · exact Nat.le_trans hle (hmin y hyt)
      · refine ⟨m, List.mem_cons_of_mem a hm, fun y hy => ?_⟩
        rcases List.mem_cons.mp hy with rfl | hyt
        · omega
        · exact hmin y hyt

private theorem list_sum_le_of_le {α : Type} (l : List α) (f g : α → Nat)
    (hle : ∀ x ∈ l, f x ≤ g x) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have ha := hle a (List.mem_cons_self ..)
    have ht := ih (fun x hx => hle x (List.mem_cons_of_mem a hx))
    omega

private theorem list_sum_lt_of_le_and_exists_lt {α : Type} (l : List α) (f g : α → Nat)
    (hle : ∀ x ∈ l, f x ≤ g x) (hlt : ∃ x ∈ l, f x < g x) :
    (l.map f).sum < (l.map g).sum := by
  induction l with
  | nil => rcases hlt with ⟨_, hx, _⟩; cases hx
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have ha : f a ≤ g a := hle a (List.mem_cons_self ..)
    have htle : (t.map f).sum ≤ (t.map g).sum :=
      list_sum_le_of_le t f g (fun y hy => hle y (List.mem_cons_of_mem a hy))
    rcases hlt with ⟨x, hx, hxlt⟩
    rcases List.mem_cons.mp hx with rfl | hxt
    · omega
    · have htlt := ih (fun y hy => hle y (List.mem_cons_of_mem a hy)) ⟨x, hxt, hxlt⟩
      omega

/-! ### Section 2: Stage encoding, expected cursors, and arrival counts -/

/-- Final (completed) stage number: `17` for `N_CHUNKS = 1`, `33` for `N_CHUNKS = 2`. -/
def finalStage (twoChunks : Bool) : Nat :=
  16 * chunkCount twoChunks + 1

/-- Barrier arrival count on `gridBar r` contributed by a CTA at stage `st`. -/
def arrCount (st : Nat) : Nat :=
  (if 4 ≤ st then 1 else 0) +
  (if 14 ≤ st then 1 else 0) +
  (if 20 ≤ st then 1 else 0) +
  (if 30 ≤ st then 1 else 0)

private theorem arrCount_le_of_le (st ch : Nat) :
    (st ≤ 16 * ch + 5 → arrCount st ≤ 2 * ch + 1) ∧
    (st ≤ 16 * ch + 15 → arrCount st ≤ 2 * ch + 2) := by
  constructor <;> intro h <;> unfold arrCount <;> split_ifs <;> omega

private theorem chunk_lt_two {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) : ch.val < 2 := by
  have h : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks <;> (simp only [chunkCount, ↓reduceIte, Bool.false_eq_true] at h; omega)

private theorem chunk_stage_lt_final {twoChunks : Bool} (ch : Fin (chunkCount twoChunks))
    (k : Nat) (hk : k ≤ 16) : 16 * ch.val + k < finalStage twoChunks := by
  have h : ch.val < chunkCount twoChunks := ch.isLt
  unfold finalStage
  omega

private theorem chunk_stage_le_final {twoChunks : Bool} (ch : Fin (chunkCount twoChunks))
    (k : Nat) (hk : k ≤ 17) : 16 * ch.val + k ≤ finalStage twoChunks := by
  have h : ch.val < chunkCount twoChunks := ch.isLt
  unfold finalStage
  omega

private theorem chunk_eq_zero_or_one {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) :
    ch.val = 0 ∨ (twoChunks = Bool.true ∧ ch.val = 1) := by
  have h : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · simp only [chunkCount, ↓reduceIte, Bool.false_eq_true] at h; exact Or.inl (by omega)
  · simp only [chunkCount, ↓reduceIte] at h
    by_cases h0 : ch.val = 0
    · exact Or.inl h0
    · exact Or.inr ⟨rfl, by omega⟩

private theorem arrCount_ge_iff {twoChunks : Bool} (st : Nat) (ch : Fin (chunkCount twoChunks)) :
    (2 * ch.val + 1 ≤ arrCount st ↔ 16 * ch.val + 4 ≤ st) ∧
    (2 * ch.val + 2 ≤ arrCount st ↔ 16 * ch.val + 14 ≤ st) := by
  have hlt : ch.val < 2 := chunk_lt_two ch
  have h01 : ch.val = 0 ∨ ch.val = 1 := by omega
  rcases h01 with h | h <;> rw [h] <;> constructor <;> (unfold arrCount; split_ifs <;> omega)

private theorem colOf_inj {P : Nat} {twoChunks : Bool}
    {ch₁ ch₂ : Fin (chunkCount twoChunks)} {p₁ p₂ : Fin P}
    (h : ch₁.val * P + p₁.val = ch₂.val * P + p₂.val) : ch₁ = ch₂ ∧ p₁ = p₂ := by
  have hp1 := p₁.isLt; have hp2 := p₂.isLt
  have hq : ch₁.val = ch₂.val := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ch₁.val + 1) * P ≤ ch₂.val * P := Nat.mul_le_mul_right P hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ch₂.val + 1) * P ≤ ch₁.val * P := Nat.mul_le_mul_right P hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact ⟨Fin.ext hq, Fin.ext (by rw [hq] at h; omega)⟩

private theorem col_decomp {P : Nat} (hP : 0 < P) (twoChunks : Bool) (c : Fin (totalCols P twoChunks)) :
    ∃ (ch : Fin (chunkCount twoChunks)) (p : Fin P), c = colOf P twoChunks ch p := by
  have hcLt : c.val < chunkCount twoChunks * P := c.isLt
  have hq : c.val / P < chunkCount twoChunks := (Nat.div_lt_iff_lt_mul hP).mpr hcLt
  have hr : c.val % P < P := Nat.mod_lt c.val hP
  refine ⟨⟨c.val / P, hq⟩, ⟨c.val % P, hr⟩, Fin.ext ?_⟩
  simp only [colOf]
  rw [Nat.mul_comm]
  exact (Nat.div_add_mod c.val P).symm

/-- Chunk-0 `Fin (chunkCount twoChunks)`. -/
private def ch0 (twoChunks : Bool) : Fin (chunkCount twoChunks) :=
  ⟨0, by cases twoChunks <;> simp [chunkCount]⟩

/-- Chunk-1 `Fin (chunkCount true)`. -/
private def ch1 : Fin (chunkCount Bool.true) :=
  ⟨1, by simp [chunkCount]⟩

/-- Expected cursor of CTA `(r, p)` at monotone stage `st ∈ 0..finalStage twoChunks`. -/
def expectedCursor (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (st : Nat) :
    Option (Cursor (ScaledPC twoChunks)) :=
  match st with
  | 0 => some (.ready .start)
  | 1 => some (.waiting ((gWaitGemmS r 0).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .localReduce))
  | 2 => some (.ready (.inChunk (ch0 twoChunks) .localReduce))
  | 3 => some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .preWait))
  | 4 => some (.ready (.inChunk (ch0 twoChunks) .preWait))
  | 5 => some (.waiting ((gWaitGrid r (1 * P)).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .afterPre))
  | 6 => some (.ready (.inChunk (ch0 twoChunks) .afterPre))
  | 7 => some (.waiting ((gStoreTopkS r 0).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .poll0))
  | 8 => some (.ready (.inChunk (ch0 twoChunks) .poll0))
  | 9 => some (.waiting ((gPollTopkS 0 0).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .poll1))
  | 10 => some (.ready (.inChunk (ch0 twoChunks) .poll1))
  | 11 => some (.waiting ((gPollTopkS 1 0).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .postArrive))
  | 12 => some (.ready (.inChunk (ch0 twoChunks) .postArrive))
  | 13 => some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .postWait))
  | 14 => some (.ready (.inChunk (ch0 twoChunks) .postWait))
  | 15 => some (.waiting ((gWaitGrid r (2 * P)).head.emission (cta r p)) [] (fun _ => .inChunk (ch0 twoChunks) .allreduce))
  | 16 => some (.ready (.inChunk (ch0 twoChunks) .allreduce))
  | n + 17 =>
    match twoChunks with
    | Bool.false => none
    | Bool.true =>
      match n with
      | 0 => some (.waiting ((gWaitGemmS r 1).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .localReduce))
      | 1 => some (.ready (.inChunk ch1 .localReduce))
      | 2 => some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .preWait))
      | 3 => some (.ready (.inChunk ch1 .preWait))
      | 4 => some (.waiting ((gWaitGrid r (3 * P)).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .afterPre))
      | 5 => some (.ready (.inChunk ch1 .afterPre))
      | 6 => some (.waiting ((gStoreTopkS r 1).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .poll0))
      | 7 => some (.ready (.inChunk ch1 .poll0))
      | 8 => some (.waiting ((gPollTopkS 0 1).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .poll1))
      | 9 => some (.ready (.inChunk ch1 .poll1))
      | 10 => some (.waiting ((gPollTopkS 1 1).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .postArrive))
      | 11 => some (.ready (.inChunk ch1 .postArrive))
      | 12 => some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .postWait))
      | 13 => some (.ready (.inChunk ch1 .postWait))
      | 14 => some (.waiting ((gWaitGrid r (4 * P)).head.emission (cta r p)) [] (fun _ => .inChunk ch1 .allreduce))
      | 15 => some (.ready (.inChunk ch1 .allreduce))
      | _ => none

/-- O(1) left-inverse of `expectedCursor` on `0..finalStage twoChunks`. -/
private def cursorStage {twoChunks : Bool} : Option (Cursor (ScaledPC twoChunks)) → Nat
  | none => finalStage twoChunks
  | some (.ready .start) => 0
  | some (.ready (.inChunk ch st)) => 16 * ch.val + match st with
      | .localReduce => 2 | .preWait => 4 | .afterPre => 6
      | .poll0 => 8 | .poll1 => 10 | .postArrive => 12 | .postWait => 14 | .allreduce => 16
  | some (.waiting _ _ k) => match k [] with
      | .start => 0
      | .inChunk ch st => 16 * ch.val + match st with
          | .localReduce => 1 | .preWait => 3 | .afterPre => 5
          | .poll0 => 7 | .poll1 => 9 | .postArrive => 11 | .postWait => 13 | .allreduce => 15

private theorem cursorStage_expectedCursor (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (st : Nat) (hle : st ≤ finalStage twoChunks) :
    cursorStage (expectedCursor P twoChunks r p st) = st := by
  cases twoChunks
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> simp [expectedCursor, cursorStage, ch0, finalStage, chunkCount]
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> simp [expectedCursor, cursorStage, ch0, ch1, finalStage, chunkCount]

/-- Valid stage predicate: non-zero CTAs skip the `poll0`/`poll1`/`postArrive` stages `7..12`
(and `23..28` in chunk 1). -/
def validStage {P : Nat} (twoChunks : Bool) (p : Fin P) (st : Nat) : Prop :=
  st ≤ finalStage twoChunks ∧
  (p.val ≠ 0 → ¬ (7 ≤ st ∧ st ≤ 12) ∧ ¬ (23 ≤ st ∧ st ≤ 28))

/-- Expected `CoreView` chunk index when `st ≥ 1`. -/
def viewChunk (st : Nat) : Nat :=
  if 17 ≤ st then 1 else 0

/-! ### Section 3: Ghost state and reachable invariant `ScaledInv` -/

structure ScaledGhost (P : Nat) (twoChunks : Bool) where
  stage : Fin 2 → Fin P → Nat
  iRed : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat
  iArr1 : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat
  iWait1 : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat
  iStoreTopk : Fin 2 → Fin (chunkCount twoChunks) → Nat
  iPollTopk : Fin 2 → Fin 2 → Fin (chunkCount twoChunks) → Nat
  iArr2 : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat
  iWait2 : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat
  iAllred : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat

private def initScaledGhost (P : Nat) (twoChunks : Bool) : ScaledGhost P twoChunks where
  stage := fun _ _ => 0
  iRed := fun _ _ _ => 0
  iArr1 := fun _ _ _ => 0
  iWait1 := fun _ _ _ => 0
  iStoreTopk := fun _ _ => 0
  iPollTopk := fun _ _ _ => 0
  iArr2 := fun _ _ _ => 0
  iWait2 := fun _ _ _ => 0
  iAllred := fun _ _ _ => 0

private def histTrace (h : History) : Trace :=
  h.filterMap Occurrence.event?

private theorem histTrace_append (h₁ h₂ : History) :
    histTrace (h₁ ++ h₂) = histTrace h₁ ++ histTrace h₂ := by
  simp [histTrace, List.filterMap_append]

private theorem histTrace_take_append {h₁ h₂ : History} {n : Nat} (hn : n ≤ h₁.length) :
    histTrace ((h₁ ++ h₂).take n) = histTrace (h₁.take n) := by
  rw [List.take_append_of_le_length hn]

private theorem list_getElem?_append_left_of_lt {α : Type} {l₁ l₂ : List α} {i : Nat}
    (hi : i < l₁.length) : (l₁ ++ l₂)[i]? = l₁[i]? :=
  List.getElem?_append_left hi

private theorem trace_arrivals_append_one (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil]
  by_cases h : e.1 = who ∧ e.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (e : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [e]) c =
      match e.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value; rw [List.foldl_append]; rfl

/-- Reachable invariant for `scaledLaunch P hP twoChunks w` from `ScaledValidInit`. -/
structure ScaledInv (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (inp : Inputs P twoChunks) (init : DistState)
    (s : Config (ScaledPC twoChunks)) (g : ScaledGhost P twoChunks) : Prop where
  stageValid : ∀ (r : Fin 2) (p : Fin P), validStage twoChunks p (g.stage r p)
  pcEq : ∀ (r : Fin 2) (p : Fin P), s.pc (cta r p) = expectedCursor P twoChunks r p (g.stage r p)
  pcDom : ∀ a, (s.pc a).isSome → ∃ (r : Fin 2) (p : Fin P), a = cta r p
  pendingNil : s.pending = []
  viewInv : ∀ (r : Fin 2) (p : Fin P),
    (g.stage r p = 0 → InitView P twoChunks r p (s.mem.view (cta r p))) ∧
    (1 ≤ g.stage r p → g.stage r p < finalStage twoChunks →
      CoreView P twoChunks r p (viewChunk (g.stage r p)) (s.mem.view (cta r p)))
  gemmDoneConst : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1
  gemmConst : ∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)),
    s.mem.cell (gemmCell P twoChunks r.val k.val c.val) = .of .bf16 (some (inp r k c))
  reduceVal : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 3 ≤ g.stage r p →
    s.mem.cell (reduceCell r.val (ch.val * P + p.val)) =
      .of .bf16 (some (inp r 0 (colOf P twoChunks ch p) + inp r 1 (colOf P twoChunks ch p)))
  topkVal : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    s.mem.cell (topkDoneCell r.val ch.val) =
      if 16 * ch.val + 8 ≤ g.stage r ⟨0, hP⟩ then .of .nat 1 else .of .nat 0
  outVal : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 17 ≤ g.stage r p →
    s.mem.cell (outCell r.val (ch.val * P + p.val)) =
      .of .bf16 (some (expectedOutput inp r (colOf P twoChunks ch p)))
  frameUnwritten : ∀ q : Addr, ¬ ScaledWritten P twoChunks q → s.mem.cell q = init.cell q
  gridCounterEq : ∀ r : Fin 2,
    Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r) =
      ((List.finRange P).map (fun p => arrCount (g.stage r p))).sum
  arrivalsExact : ∀ (r : Fin 2) (p : Fin P),
    Trace.arrivals s.trace (cta r p) (gridBar r) = arrCount (g.stage r p)
  gridBumps : ∀ x ∈ s.history, ∀ ae b,
    x.event? = some ae → ae.2.bump? = some b → ∀ r : Fin 2, b.counter = gridBar r →
    ∃ p : Fin P, ae.1 = cta r p ∧ ae.2 = .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  -- Barrier phase monotonicity: once any CTA exits phase (2*ch+1) or (2*ch+2), all CTAs have arrived
  phase1Mono : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (∃ p : Fin P, 16 * ch.val + 6 ≤ g.stage r p) →
    ∀ q : Fin P, 16 * ch.val + 4 ≤ g.stage r q
  phase2Mono : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (∃ p : Fin P, 16 * ch.val + 16 ≤ g.stage r p) →
    ∀ q : Fin P, 16 * ch.val + 14 ≤ g.stage r q
  -- History index witnesses for zero-CountingEdge HB chain
  redWit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 3 ≤ g.stage r p →
    g.iRed r p ch < s.history.length ∧
    s.history[g.iRed r p ch]? = some (.segment (cta r p)
      {gemmCell P twoChunks r.val 0 (ch.val * P + p.val), gemmCell P twoChunks r.val 1 (ch.val * P + p.val)}
      {reduceCell r.val (ch.val * P + p.val)})
  arr1Wit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 4 ≤ g.stage r p →
    g.iRed r p ch < g.iArr1 r p ch ∧ g.iArr1 r p ch < s.history.length ∧
    s.history[g.iArr1 r p ch]? = some (.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))) ∧
    Trace.arrivals (histTrace (s.history.take (g.iArr1 r p ch + 1))) (cta r p) (gridBar r) = 2 * ch.val + 1
  wait1Wit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 6 ≤ g.stage r p →
    g.iArr1 r p ch < g.iWait1 r p ch ∧ g.iWait1 r p ch < s.history.length ∧
    s.history[g.iWait1 r p ch]? = some (.issued (cta r p) ((gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p))) ∧
    ∀ q : Fin P, 16 * ch.val + 4 ≤ g.stage r q ∧ g.iArr1 r q ch < g.iWait1 r p ch ∧
      2 * ch.val + 1 ≤ Trace.arrivals (histTrace (s.history.take (g.iWait1 r p ch))) (cta r q) (gridBar r)
  storeTopkWit : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 8 ≤ g.stage r ⟨0, hP⟩ →
    g.iWait1 r ⟨0, hP⟩ ch < g.iStoreTopk r ch ∧ g.iStoreTopk r ch < s.history.length ∧
    s.history[g.iStoreTopk r ch]? = some (.issued (cta r ⟨0, hP⟩) ((gStoreTopkS r ch.val).head.emission (cta r ⟨0, hP⟩)))
  pollTopkWit : ∀ (r peer : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (if peer.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ g.stage r ⟨0, hP⟩ →
    16 * ch.val + 8 ≤ g.stage peer ⟨0, hP⟩ ∧
    g.iStoreTopk peer ch < g.iPollTopk r peer ch ∧
    g.iPollTopk r peer ch < s.history.length ∧
    s.history[g.iPollTopk r peer ch]? = some (.issued (cta r ⟨0, hP⟩) ((gPollTopkS peer ch.val).head.emission (cta r ⟨0, hP⟩)))
  arr2Wit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 14 ≤ g.stage r p →
    (p.val = 0 → ∀ peer : Fin 2, g.iPollTopk r peer ch < g.iArr2 r p ch) ∧
    g.iArr2 r p ch < s.history.length ∧
    s.history[g.iArr2 r p ch]? = some (.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))) ∧
    Trace.arrivals (histTrace (s.history.take (g.iArr2 r p ch + 1))) (cta r p) (gridBar r) = 2 * ch.val + 2
  wait2Wit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 16 ≤ g.stage r p →
    g.iArr2 r p ch < g.iWait2 r p ch ∧ g.iWait2 r p ch < s.history.length ∧
    s.history[g.iWait2 r p ch]? = some (.issued (cta r p) ((gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p))) ∧
    ∀ q : Fin P, 16 * ch.val + 14 ≤ g.stage r q ∧ g.iArr2 r q ch < g.iWait2 r p ch ∧
      2 * ch.val + 2 ≤ Trace.arrivals (histTrace (s.history.take (g.iWait2 r p ch))) (cta r q) (gridBar r)
  allredWit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 17 ≤ g.stage r p →
    g.iWait2 r p ch < g.iAllred r p ch ∧ g.iAllred r p ch < s.history.length ∧
    s.history[g.iAllred r p ch]? = some (.segment (cta r p)
      {reduceCell 0 (ch.val * P + p.val), reduceCell 1 (ch.val * P + p.val)}
      {outCell r.val (ch.val * P + p.val)})
  -- Uniqueness / exclusivity of plain & topkDone accesses in history
  plainReadOnly : ∀ u x q k m,
    s.history[u]? = some x → Occurrence.access q x k m → m = .plain → k = .load →
    (∃ (r k' : Fin 2) (c : Fin (totalCols P twoChunks)), q = gemmCell P twoChunks r.val k'.val c.val) ∨
    (∃ (dst : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) (src : Fin 2),
      16 * ch.val + 17 ≤ g.stage dst p ∧ u = g.iAllred dst p ch ∧ q = reduceCell src.val (ch.val * P + p.val))
  plainWriteOnly : ∀ u x q k m,
    s.history[u]? = some x → Occurrence.access q x k m → m = .plain → k = .store →
    (∃ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
      16 * ch.val + 3 ≤ g.stage r p ∧ u = g.iRed r p ch ∧ q = reduceCell r.val (ch.val * P + p.val)) ∨
    (∃ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
      16 * ch.val + 17 ≤ g.stage r p ∧ u = g.iAllred r p ch ∧ q = outCell r.val (ch.val * P + p.val))
  atomicAccessOnly : ∀ (u : Nat) x q k m,
    s.history[u]? = some x → Occurrence.access q x k m → m ≠ .plain →
    (k = .load ∧ ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q = gemmDoneCell r.val ch.val) ∨
    ((∃ o, m = .atomic .sys o) ∧ ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q = topkDoneCell r.val ch.val)
  topkWriteOnly : ∀ (u : Nat) x r ch k m,
    s.history[u]? = some x → Occurrence.access (topkDoneCell r.val ch.val) x k m → k.writes = Bool.true →
    16 * ch.val + 8 ≤ g.stage r ⟨0, hP⟩ ∧ u = g.iStoreTopk r ch
  noPlainUpdate : ∀ (u : Nat) x q, s.history[u]? = some x → ¬ Occurrence.access q x .update .plain
  noInitiate : ∀ x ∈ s.history, ∀ a t, x.event? ≠ some (a, .initiate t)

private theorem scaledInv_init {P : Nat} (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : ScaledValidInit P twoChunks inp init) :
    ScaledInv P hP twoChunks w inp init
      ((scaledLaunch P hP twoChunks w).initial init) (initScaledGhost P twoChunks) where
  stageValid r p := by
    refine ⟨?_, fun _ => ⟨by simp [initScaledGhost], by simp [initScaledGhost]⟩⟩
    cases twoChunks <;> simp [initScaledGhost, finalStage, chunkCount]
  pcEq r p := by
    simp [Launch.initial, scaledLaunch_start_cta, initScaledGhost, expectedCursor]
  pcDom a h := by
    simp only [Launch.initial] at h
    cases hs : (scaledLaunch P hP twoChunks w).start a with
    | none => simp [hs] at h
    | some _ => exact (scaledLaunch_start_iff P hP twoChunks w a).mp (by simp [hs])
  pendingNil := rfl
  viewInv r p := ⟨fun _ => scaled_initView_of_validInit hv r p, fun h _ => by simp [initScaledGhost] at h⟩
  gemmDoneConst r ch := hv.2.2.1 r ch
  gemmConst r k c := hv.2.2.2.2 r k c
  reduceVal r p ch h := by simp [initScaledGhost] at h
  topkVal r ch := by simp [initScaledGhost]; exact hv.2.2.2.1 r ch
  outVal r p ch h := by simp [initScaledGhost] at h
  frameUnwritten q _ := rfl
  gridCounterEq r := by
    have h0 : Counter.value (scaledLaunch P hP twoChunks w).initialCount [] (gridBar r) = 0 := by
      fin_cases r <;> rfl
    change Counter.value (scaledLaunch P hP twoChunks w).initialCount [] (gridBar r) = _
    rw [h0]
    exact (finRange_sum_eq_zero _ (fun _ => rfl)).symm
  arrivalsExact r p := rfl
  gridBumps x hx := by cases hx
  phase1Mono r ch := by rintro ⟨p, hp⟩; simp [initScaledGhost] at hp
  phase2Mono r ch := by rintro ⟨p, hp⟩; simp [initScaledGhost] at hp
  redWit r p ch h := by simp [initScaledGhost] at h
  arr1Wit r p ch h := by simp [initScaledGhost] at h
  wait1Wit r p ch h := by simp [initScaledGhost] at h
  storeTopkWit r ch h := by simp [initScaledGhost] at h
  pollTopkWit r peer ch h := by
    simp [initScaledGhost] at h
    split at h <;> omega
  arr2Wit r p ch h := by simp [initScaledGhost] at h
  wait2Wit r p ch h := by simp [initScaledGhost] at h
  allredWit r p ch h := by simp [initScaledGhost] at h
  plainReadOnly u x _ _ _ hx := by simp [Launch.initial] at hx
  plainWriteOnly u x _ _ _ hx := by simp [Launch.initial] at hx
  atomicAccessOnly u x _ _ _ hx := by simp [Launch.initial] at hx
  topkWriteOnly u x _ _ _ _ hx := by simp [Launch.initial] at hx
  noPlainUpdate u x _ hx := by simp [Launch.initial] at hx
  noInitiate x hx := by cases hx

/-! ### Section 4: Step preservation (`scaledInv_step`) -/

private theorem gridBar_ne {r₁ r₂ : Fin 2} (hne : r₁ ≠ r₂) : gridBar r₁ ≠ gridBar r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> first | exact False.elim (hne rfl) | decide

private theorem fireGroup_singleton_eq {P : Type} {l : Launch P} {a : Agent} {m : Machine}
    {e : Emission} {m' : Machine} {vals : List (Option MemCell)}
    (h : FireGroup l a m [e] m' vals) :
    ∃ mem' pend' v, Fire l m e mem' pend' v ∧
      m' = { mem := mem', history := m.history ++ [.issued a e], pending := pend' } := by
  cases h with
  | cons _ _ _ hf hrest =>
    cases hrest
    exact ⟨_, _, _, hf, rfl⟩

private theorem not_inFlight_of_noInitiate {h : History}
    (hno : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : t.pending (h.filterMap Occurrence.event?) = 0 := by
    unfold Transfer.pending
    have h0 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      rw [List.countP_eq_zero]
      intro ae hae
      obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
      simp only [decide_eq_true_eq]
      intro hinit
      have heq : ae = (ae.1, .initiate t) := Prod.ext rfl hinit
      rw [heq] at hxe
      exact hno x hx ae.1 t hxe
    omega
  omega

/-- Helper: when a CTA is at stage `16*ch + 16` (`allreduce`), BOTH `reduceCell 0 (ch*P+p)`
and `reduceCell 1 (ch*P+p)` are already written with their exact S3 sums. -/
private theorem reduce_ready_at_allreduce {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)} {g : ScaledGhost P twoChunks}
    (hi : ScaledInv P hP twoChunks w inp init s g)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) (h16 : 16 * ch.val + 16 ≤ g.stage r p)
    (src : Fin 2) :
    16 * ch.val + 3 ≤ g.stage src p ∧
    s.mem.cell (reduceCell src.val (ch.val * P + p.val)) =
      .of .bf16 (some (inp src 0 (colOf P twoChunks ch p) + inp src 1 (colOf P twoChunks ch p))) := by
  have h0_14 : 16 * ch.val + 14 ≤ g.stage r ⟨0, hP⟩ := hi.phase2Mono r ch ⟨p, h16⟩ ⟨0, hP⟩
  have hpoll : (if src.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ g.stage r ⟨0, hP⟩ := by
    fin_cases src <;> simp <;> omega
  have hsrc_8 : 16 * ch.val + 8 ≤ g.stage src ⟨0, hP⟩ := (hi.pollTopkWit r src ch hpoll).1
  have hsrc_p_4 : 16 * ch.val + 4 ≤ g.stage src p := hi.phase1Mono src ch ⟨⟨0, hP⟩, by omega⟩ p
  exact ⟨by omega, hi.reduceVal src p ch (by omega)⟩

set_option maxHeartbeats 1600000 in
private theorem scaledInv_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    {s t : Config (ScaledPC twoChunks)} {c : Choice} {g : ScaledGhost P twoChunks}
    (hi : ScaledInv P hP twoChunks w inp init s g)
    (hst : step (scaledLaunch P hP twoChunks w) s c t) :
    ∃ g', ScaledInv P hP twoChunks w inp init t g' := by
  cases hst with
  | @segment a pc seg σ' hpc hcode _ _ hrun =>
    subst hcode
    have haDom : (s.pc a).isSome := by simp [hpc]
    obtain ⟨r, p, rfl⟩ := hi.pcDom a haDom
    have hpcEq := (hi.pcEq r p).symm.trans hpc
    have hstV := hi.stageValid r p
    have hcase :
        (g.stage r p = 0 ∧ pc = .start) ∨
        (∃ ch : Fin (chunkCount twoChunks),
          ((g.stage r p = 16 * ch.val + 2 ∧ pc = .inChunk ch .localReduce) ∨
           (g.stage r p = 16 * ch.val + 4 ∧ pc = .inChunk ch .preWait) ∨
           (g.stage r p = 16 * ch.val + 6 ∧ pc = .inChunk ch .afterPre)) ∨
          ((g.stage r p = 16 * ch.val + 8 ∧ pc = .inChunk ch .poll0 ∧ p.val = 0) ∨
           (g.stage r p = 16 * ch.val + 10 ∧ pc = .inChunk ch .poll1 ∧ p.val = 0) ∨
           (g.stage r p = 16 * ch.val + 12 ∧ pc = .inChunk ch .postArrive ∧ p.val = 0)) ∨
          ((g.stage r p = 16 * ch.val + 14 ∧ pc = .inChunk ch .postWait) ∨
           (g.stage r p = 16 * ch.val + 16 ∧ pc = .inChunk ch .allreduce))) := by
      have hle := hstV.1
      have hnp := hstV.2
      cases twoChunks
      ·
        simp [finalStage, chunkCount] at hle
        match hs : g.stage r p with
        | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
        | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inl (Or.inl ⟨rfl, rfl⟩)⟩
        | 4 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
        | 6 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
        | 8 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inl ⟨rfl, rfl, hp0⟩))⟩
        | 10 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, rfl, hp0⟩)))⟩
        | 12 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, rfl, hp0⟩)))⟩
        | 14 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
        | 16 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
        | n + 18 => omega
      ·
        simp [finalStage, chunkCount] at hle
        match hs : g.stage r p with
        | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
        | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 | 33 =>
          rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inl (Or.inl ⟨rfl, rfl⟩)⟩
        | 4 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
        | 6 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
        | 8 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inl ⟨rfl, rfl, hp0⟩))⟩
        | 10 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, rfl, hp0⟩)))⟩
        | 12 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, rfl, hp0⟩)))⟩
        | 14 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
        | 16 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
        | 18 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inl (Or.inl ⟨rfl, rfl⟩)⟩
        | 20 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
        | 22 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
        | 24 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inl (Or.inl ⟨rfl, rfl, hp0⟩))⟩
        | 26 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, rfl, hp0⟩)))⟩
        | 28 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, rfl, hp0⟩)))⟩
        | 30 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
        | 32 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
        | n + 34 => omega
    -- Helper: pure segment transition
    have pureStep : ∀ (hact : activePC p pc = Bool.true)
        (hg : CutGuard P twoChunks r p pc (s.mem.view (cta r p)))
        (hpure : ∀ ch, pc ≠ .inChunk ch .localReduce ∧ pc ≠ .inChunk ch .allreduce)
        (st' : Nat)
        (hval' : validStage twoChunks p st')
        (harrEq : arrCount st' = arrCount (g.stage r p))
        (hpos : 1 ≤ st')
        (hgeMono : g.stage r p ≤ st')
        (hnoCross : ∀ ch : Fin (chunkCount twoChunks),
          (16 * ch.val + 3 ≤ st' → 16 * ch.val + 3 ≤ g.stage r p) ∧
          (16 * ch.val + 4 ≤ st' → 16 * ch.val + 4 ≤ g.stage r p) ∧
          (16 * ch.val + 6 ≤ st' → 16 * ch.val + 6 ≤ g.stage r p) ∧
          (p.val = 0 → 16 * ch.val + 8 ≤ st' → 16 * ch.val + 8 ≤ g.stage r p) ∧
          (p.val = 0 → 16 * ch.val + 10 ≤ st' → 16 * ch.val + 10 ≤ g.stage r p) ∧
          (p.val = 0 → 16 * ch.val + 12 ≤ st' → 16 * ch.val + 12 ≤ g.stage r p) ∧
          (16 * ch.val + 14 ≤ st' → 16 * ch.val + 14 ≤ g.stage r p) ∧
          (16 * ch.val + 16 ≤ st' → 16 * ch.val + 16 ≤ g.stage r p) ∧
          (16 * ch.val + 17 ≤ st' → 16 * ch.val + 17 ≤ g.stage r p))
        (hvc : viewChunk st' = match pc with | .start => 0 | .inChunk ch _ => ch.val)
        (hnxCur : (match fixedGroup P twoChunks r p pc with
            | none => none
            | some grp => some (.waiting (grp.head.emission (cta r p)) [] (fun _ => fixedCont p pc))) =
            expectedCursor P twoChunks r p st'),
        ∃ g', ScaledInv P hP twoChunks w inp init
          { s with
            mem := σ',
            history := s.history ++ [.segment (cta r p)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads s.mem)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes s.mem)],
            pc := Function.update s.pc (cta r p)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).next pc s.mem).cursor) } g' := by
      intro hact hg hpure st' hval' harrEq hpos hgeMono hnoCross hvc hnxCur
      obtain ⟨σ₁, hrun₁, hreads₁, hwrites₁, hcv₁, hcells₁, hloc₁, _⟩ :=
        scaled_cut_segment_pure (w := w) hact hg hpure
      have hσ : σ' = σ₁ := Option.some.inj (hrun.symm.trans hrun₁)
      subst hσ
      have hnx := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
      have htrEq : (Machine.mk σ' (s.history ++ [.segment (cta r p)
            ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads s.mem)
            ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes s.mem)])
            s.pending).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
      let g' : ScaledGhost P twoChunks :=
        { g with stage := fun r' p' => if r' = r ∧ p' = p then st' else g.stage r' p' }
      refine ⟨g', ?_⟩
      constructor
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using hval'
        · simpa [g', h] using hi.stageValid r' p'
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', and_self, ↓reduceIte, Function.update_self, hnx]
          cases hfg : fixedGroup P twoChunks r p pc <;> simpa [hfg, Next.cursor] using hnxCur
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]
          exact hi.pcEq r' p'
      · intro a ha
        by_cases h : a = cta r p
        · exact ⟨r, p, h⟩
        · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
      · exact hi.pendingNil
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
          simp only [g', and_self, ↓reduceIte, hvc]
          cases pc <;> exact hcv₁
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          have hsame := hloc₁ (cta r' p') hne
          simp only [g', h, ↓reduceIte]
          exact ⟨fun h0 => (initView_of_sameLocal hsame).mp ((hi.viewInv r' p').1 h0),
                 fun h1 h2 => (coreView_of_sameLocal hsame).mp ((hi.viewInv r' p').2 h1 h2)⟩
      · intro r' ch; rw [hcells₁]; exact hi.gemmDoneConst r' ch
      · intro r' k c; rw [hcells₁]; exact hi.gemmConst r' k c
      · intro r' p' ch hge; rw [hcells₁]
        apply hi.reduceVal r' p' ch
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).1 (by simpa [g'] using hge)
        · simpa [g', h] using hge
      · intro r' ch; rw [hcells₁, hi.topkVal r' ch]
        by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0
          have hiff : 16 * ch.val + 8 ≤ st' ↔ 16 * ch.val + 8 ≤ g.stage r' ⟨0, hP⟩ :=
            ⟨(hnoCross ch).2.2.2.1 rfl, fun hle => Nat.le_trans hle hgeMono⟩
          simp [g', hiff]
        · simp [g', h]
      · intro r' p' ch hge; rw [hcells₁]
        apply hi.outVal r' p' ch
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).2.2.2.2.2.2.2.2 (by simpa [g'] using hge)
        · simpa [g', h] using hge
      · intro q hnw; rw [hcells₁]; exact hi.frameUnwritten q hnw
      · intro r'
        rw [htrEq, hi.gridCounterEq r']
        apply finRange_sum_congr; intro p'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
        · simp [g', h]
      · intro r' p'
        rw [htrEq, hi.arrivalsExact r' p']
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
        · simp [g', h]
      · intro x hx ae b hae hb r' hbc
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.gridBumps x hx ae b hae hb r' hbc
        · rw [List.mem_singleton.mp hx] at hae; cases hae
      · intro r' ch ⟨q, hq⟩ q'
        have hqOld : 16 * ch.val + 6 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; exact (hnoCross ch).2.2.1 (by simpa [g'] using hq)
          · simpa [g', h] using hq
        have hold := hi.phase1Mono r' ch ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' ch ⟨q, hq⟩ q'
        have hqOld : 16 * ch.val + 16 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; exact (hnoCross ch).2.2.2.2.2.2.2.1 (by simpa [g'] using hq)
          · simpa [g', h] using hq
        have hold := hi.phase2Mono r' ch ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' p' ch hge
        have hge' : 16 * ch.val + 3 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).1 (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch hge'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
      · intro r' p' ch hge
        have hge' : 16 * ch.val + 4 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).2.1 (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch hge
        have hge' : 16 * ch.val + 6 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).2.2.1 (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' ch hge
        have hge' : 16 * ch.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; exact (hnoCross ch).2.2.2.1 rfl (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro r' peer ch hge
        have hge' : (if peer.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0
            split_ifs at hge ⊢
            · exact (hnoCross ch).2.2.2.2.1 rfl (by simpa [g'] using hge)
            · exact (hnoCross ch).2.2.2.2.2.1 rfl (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch hge'
        refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
        by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using h1
      · intro r' p' ch hge
        have hge' : 16 * ch.val + 14 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).2.2.2.2.2.2.1 (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch hge
        have hge' : 16 * ch.val + 16 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).2.2.2.2.2.2.2.1 (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' p' ch hge
        have hge' : 16 * ch.val + 17 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; exact (hnoCross ch).2.2.2.2.2.2.2.2 (by simpa [g'] using hge)
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch, src, hge, hu, hq⟩
          · exact Or.inl h1
          · refine Or.inr ⟨dst, p', ch, src, ?_, hu, hq⟩
            by_cases h : dst = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; rw [hreads₁, hwrites₁] at hacc; subst hm; subst hk; simp [Occurrence.access] at hacc
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch, hge, hu, hq⟩ | ⟨r', p', ch, hge, hu, hq⟩
          · refine Or.inl ⟨r', p', ch, ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · refine Or.inr ⟨r', p', ch, ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; rw [hreads₁, hwrites₁] at hacc; subst hm; subst hk; simp [Occurrence.access] at hacc
      · intro u x q k m hx hacc hm
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          exact hi.atomicAccessOnly u x q k m hx hacc hm
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; cases k <;> cases m <;> simp [Occurrence.access] at hacc hm
      · intro u x r' ch k m hx hacc hw
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch k m hx hacc hw
          refine ⟨?_, hu⟩
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; rw [hreads₁, hwrites₁] at hacc; cases k <;> cases m <;> simp [Occurrence.access] at hacc
      · intro u x q hx hacc
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access] at hacc
      · intro x hx a' t'
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.noInitiate x hx a' t'
        · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?]
    -- Dispatch segment cases
    rcases hcase with ⟨hst0, rfl⟩ | ⟨ch, hst⟩
    · -- Stage 0: .start -> 1
      have hguard : CutGuard P twoChunks r p .start (s.mem.view (cta r p)) := (hi.viewInv r p).1 hst0
      exact pureStep rfl hguard (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) 1
        ⟨by cases twoChunks <;> simp [finalStage, chunkCount], fun _ => ⟨by omega, by omega⟩⟩
        (by rw [hst0]; rfl) (by omega) (by omega)
        (fun ch' => by rw [hst0]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
        rfl (by simp [fixedGroup, fixedCont, expectedCursor, ch0])
    · have hchLt : ch.val < chunkCount twoChunks := ch.isLt
      have hch01 : ch.val = 0 ∨ (twoChunks = Bool.true ∧ ch.val = 1) := chunk_eq_zero_or_one ch
      rcases hst with (⟨hstEq, rfl⟩ | ⟨hstEq, rfl⟩ | ⟨hstEq, rfl⟩) | (⟨hstEq, rfl, hp0⟩ | ⟨hstEq, rfl, hp0⟩ | ⟨hstEq, rfl, hp0⟩) | (⟨hstEq, rfl⟩ | ⟨hstEq, rfl⟩)
      · -- localReduce: 16*ch + 2 -> 16*ch + 3
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by
            rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        have hgemm0 : s.mem.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) =
            .of .bf16 (some (inp r 0 (colOf P twoChunks ch p))) := hi.gemmConst r 0 (colOf P twoChunks ch p)
        have hgemm1 : s.mem.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) =
            .of .bf16 (some (inp r 1 (colOf P twoChunks ch p))) := hi.gemmConst r 1 (colOf P twoChunks ch p)
        obtain ⟨σ₁, hrun₁, hreads₁, hwrites₁, hcv₁, hredCell, hotherCell, hloc₁, _⟩ :=
          scaled_cut_segment_localReduce (w := w) hcv hgemm0 hgemm1
        have hσ : σ' = σ₁ := Option.some.inj (hrun.symm.trans hrun₁)
        subst hσ
        have hnx := scaled_prog_next_of_guard (hP := hP) (w := w) (r := r) (p := p) (pc := .inChunk ch .localReduce) rfl hcv
        have htrEq : (Machine.mk σ' (s.history ++ [.segment (cta r p)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)).reads s.mem)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)).writes s.mem)])
              s.pending).trace = s.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
        let g' : ScaledGhost P twoChunks :=
          { g with
            stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 3 else g.stage r' p'
            iRed := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then s.history.length else g.iRed r' p' ch' }
        have harrEq : arrCount (16 * ch.val + 3) = arrCount (g.stage r p) := by
          rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
        refine ⟨g', ?_⟩
        constructor
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                    fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
          · simpa [g', h] using hi.stageValid r' p'
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            simp only [g', and_self, ↓reduceIte, Function.update_self, hnx, fixedGroup, fixedCont]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
          · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
            simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
        · intro a ha; by_cases h : a = cta r p
          · exact ⟨r, p, h⟩
          · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
        · exact hi.pendingNil
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
            have hvc : viewChunk (16 * ch.val + 3) = ch.val := by
              unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
            simpa [g', hvc] using hcv₁
          · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
            have hsame := hloc₁ (cta r' p') hne
            simp only [g', h, ↓reduceIte]
            exact ⟨fun h0 => (initView_of_sameLocal hsame).mp ((hi.viewInv r' p').1 h0),
                   fun h1 h2 => (coreView_of_sameLocal hsame).mp ((hi.viewInv r' p').2 h1 h2)⟩
        · intro r' ch'; rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]; exact hi.gemmDoneConst r' ch'
        · intro r' k c; rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]; exact hi.gemmConst r' k c
        · intro r' p' ch' hge
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'; exact hredCell
          · have hne : reduceCell r'.val (ch'.val * P + p'.val) ≠ reduceCell r.val (ch.val * P + p.val) := by
              intro heq; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
              have hrEq : r' = r := Fin.ext heq.1
              obtain ⟨hchEq, hpEq⟩ := colOf_inj heq.2
              exact h ⟨hrEq, hpEq, hchEq⟩
            rw [hotherCell _ hne]
            apply hi.reduceVal r' p' ch'
            by_cases hrp : r' = r ∧ p' = p
            · rcases hrp with ⟨rfl, rfl⟩
              have hchNe : ch' ≠ ch := fun hc => h ⟨rfl, rfl, hc⟩
              simp only [g', and_self, ↓reduceIte] at hge
              have : ch'.val ≠ ch.val := fun hv => hchNe (Fin.ext hv)
              omega
            · simpa [g', hrp] using hge
        · intro r' ch'
          rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq), hi.topkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 3 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', h]
        · intro r' p' ch' hge
          rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]
          apply hi.outVal r' p' ch'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · intro q hnw
          have hne : q ≠ reduceCell r.val (ch.val * P + p.val) := fun heq =>
            hnw (Or.inl ⟨r, colOf P twoChunks ch p, heq⟩)
          rw [hotherCell q hne]; exact hi.frameUnwritten q hnw
        · intro r'
          rw [htrEq, hi.gridCounterEq r']
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro r' p'
          rw [htrEq, hi.arrivalsExact r' p']
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro x hx ae b hae hb r' hbc
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.gridBumps x hx ae b hae hb r' hbc
          · rw [List.mem_singleton.mp hx] at hae; cases hae
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' p' ch' hge
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
            refine ⟨by simp [g'], ?_⟩
            simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
              Nat.sub_self, List.getElem?_cons_zero, hreads₁, hwrites₁]
          · have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
              by_cases hrp : r' = r ∧ p' = p
              · rcases hrp with ⟨rfl, rfl⟩
                have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
                simp only [g', and_self, ↓reduceIte] at hge; omega
              · simpa [g', hrp] using hge
            obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
            simp only [g', h, ↓reduceIte]
            exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases hrp : r' = r ∧ p' = p
            · rcases hrp with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hrp] using hge
          have hnot : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := by
            rintro ⟨rfl, rfl, rfl⟩; omega
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          simp only [g', hnot, ↓reduceIte]
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
            by_cases hrp : r' = r ∧ p' = p
            · rcases hrp with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hrp] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' ch' hge
          have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro r' peer ch' hge
          have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
          refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
          by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using h1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
            · exact Or.inl h1
            · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
              by_cases h : dst = r ∧ p' = p
              · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; rw [hreads₁, hwrites₁] at hacc; subst hm; subst hk
            simp only [Occurrence.access, Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
            rcases hacc with rfl | rfl
            · exact Or.inl ⟨r, 0, colOf P twoChunks ch p, rfl⟩
            · exact Or.inl ⟨r, 1, colOf P twoChunks ch p, rfl⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
            · have hnot : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
              refine Or.inl ⟨r', p', ch', ?_, by simpa [g', hnot] using hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
            · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; rw [hreads₁, hwrites₁] at hacc; subst hm; subst hk
            simp only [Occurrence.access, Set.mem_singleton_iff] at hacc
            exact Or.inl ⟨r, p, ch, by simp [g'], by simp [g'], hacc⟩
        · intro u x q k m hx hacc hm
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            exact hi.atomicAccessOnly u x q k m hx hacc hm
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; cases k <;> cases m <;> simp [Occurrence.access] at hacc hm
        · intro u x r' ch' k m hx hacc hw
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
            refine ⟨?_, hu⟩
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; rw [hreads₁, hwrites₁] at hacc
            cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
            simp [topkDoneCell, reduceCell, outCell] at hacc
        · intro u x q hx hacc
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access] at hacc
        · intro x hx a' t'
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.noInitiate x hx a' t'
          · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?]
      · -- preWait: 16*ch + 4 -> 16*ch + 5
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        exact pureStep rfl hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 5)
          ⟨by unfold finalStage; omega,
           fun _ => by rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
          (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
          (by omega) (by omega)
          (fun ch' => by rw [hstEq]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
          (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
          (by
            simp only [fixedGroup, fixedCont]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
      · -- afterPre: 16*ch + 6 -> 16*ch + 7 (if p = 0) or 16*ch + 13 (if p ≠ 0)
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        by_cases hp0 : p.val = 0
        · exact pureStep rfl hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 7)
            ⟨by unfold finalStage; omega,
             fun hne => False.elim (hne hp0)⟩
            (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
            (by omega) (by omega)
            (fun ch' => by rw [hstEq]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
            (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
            (by
              simp only [fixedGroup, fixedCont, hp0, ↓reduceIte]
              rcases hch01 with h0 | ⟨htwo, h1⟩
              · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
              · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
        · exact pureStep rfl hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 13)
            ⟨by unfold finalStage; omega,
             fun _ => by rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
            (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
            (by omega) (by omega)
            (fun ch' => by
              rw [hstEq]
              refine ⟨by omega, by omega, by omega, fun h => False.elim (hp0 h), fun h => False.elim (hp0 h), fun h => False.elim (hp0 h), by omega, by omega, by omega⟩)
            (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
            (by
              simp only [fixedGroup, fixedCont, hp0, ↓reduceIte]
              rcases hch01 with h0 | ⟨htwo, h1⟩
              · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
              · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
      · -- poll0: 16*ch + 8 -> 16*ch + 9 (p = 0)
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        exact pureStep (by simp [activePC, hp0]) hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 9)
          ⟨by unfold finalStage; omega,
           fun hne => False.elim (hne hp0)⟩
          (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
          (by omega) (by omega)
          (fun ch' => by rw [hstEq]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
          (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
          (by
            simp only [fixedGroup, fixedCont]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
      · -- poll1: 16*ch + 10 -> 16*ch + 11 (p = 0)
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        exact pureStep (by simp [activePC, hp0]) hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 11)
          ⟨by unfold finalStage; omega,
           fun hne => False.elim (hne hp0)⟩
          (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
          (by omega) (by omega)
          (fun ch' => by rw [hstEq]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
          (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
          (by
            simp only [fixedGroup, fixedCont]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
      · -- postArrive: 16*ch + 12 -> 16*ch + 13 (p = 0)
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        exact pureStep (by simp [activePC, hp0]) hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 13)
          ⟨by unfold finalStage; omega,
           fun hne => False.elim (hne hp0)⟩
          (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
          (by omega) (by omega)
          (fun ch' => by rw [hstEq]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
          (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
          (by
            simp only [fixedGroup, fixedCont]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
      · -- postWait: 16*ch + 14 -> 16*ch + 15
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        exact pureStep rfl hcv (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩) (16 * ch.val + 15)
          ⟨by unfold finalStage; omega,
           fun _ => by rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
          (by rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0])
          (by omega) (by omega)
          (fun ch' => by rw [hstEq]; refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega, by omega⟩)
          (by unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0])
          (by
            simp only [fixedGroup, fixedCont]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1])
      · -- allreduce: 16*ch + 16 -> 16*ch + 17
        have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
          have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          have hvc : viewChunk (g.stage r p) = ch.val := by rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          rwa [hvc] at h
        have hred0 := (reduce_ready_at_allreduce hi r p ch (by omega) 0).2
        have hred1 := (reduce_ready_at_allreduce hi r p ch (by omega) 1).2
        obtain ⟨σ₁, hrun₁, hreads₁, hwrites₁, hnextCV, houtCell, hotherCell, hloc₁, _⟩ :=
          scaled_cut_segment_allreduce (w := w) hcv hred0 hred1
        have hσ : σ' = σ₁ := Option.some.inj (hrun.symm.trans hrun₁)
        subst hσ
        have hnx := scaled_prog_next_of_guard (hP := hP) (w := w) (r := r) (p := p) (pc := .inChunk ch .allreduce) rfl hcv
        have htrEq : (Machine.mk σ' (s.history ++ [.segment (cta r p)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .allreduce)).reads s.mem)
              ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .allreduce)).writes s.mem)])
              s.pending).trace = s.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
        let g' : ScaledGhost P twoChunks :=
          { g with
            stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 17 else g.stage r' p'
            iAllred := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then s.history.length else g.iAllred r' p' ch' }
        have harrEq : arrCount (16 * ch.val + 17) = arrCount (g.stage r p) := by
          rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
        have houtExp : σ'.cell (outCell r.val (ch.val * P + p.val)) =
            .of .bf16 (some (expectedOutput inp r (colOf P twoChunks ch p))) := by
          rw [expectedOutput_eq]; exact houtCell
        refine ⟨g', ?_⟩
        constructor
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                    fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
          · simpa [g', h] using hi.stageValid r' p'
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            simp only [g', and_self, ↓reduceIte, Function.update_self, hnx, fixedGroup, fixedCont]
            cases twoChunks
            ·
              have hch0 : ch.val = 0 := by simp only [chunkCount, ↓reduceIte, Bool.false_eq_true] at hchLt; omega
              simp [chunkCount, hch0, expectedCursor, Next.cursor]
            ·
              rcases hch01 with h0 | ⟨_, h1⟩
              · simp [chunkCount, h0, expectedCursor, Next.cursor, ch1]
              · simp [chunkCount, h1, expectedCursor, Next.cursor]
          · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
            simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
        · intro a ha; by_cases h : a = cta r p
          · exact ⟨r, p, h⟩
          · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
        · exact hi.pendingNil
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ hltF => ?_⟩
            simp only [g', and_self, ↓reduceIte] at hltF ⊢
            have hltC : ch.val + 1 < chunkCount twoChunks := by
              cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hchLt hltF ⊢; omega)
            have hch0 : ch.val = 0 := by
              cases twoChunks <;> (simp only [chunkCount, ↓reduceIte, Bool.false_eq_true] at hchLt hltC; omega)
            have hvc : viewChunk (16 * ch.val + 17) = ch.val + 1 := by simp [viewChunk, hch0]
            rw [hvc]; exact hnextCV hltC
          · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
            have hsame := hloc₁ (cta r' p') hne
            simp only [g', h, ↓reduceIte]
            exact ⟨fun h0 => (initView_of_sameLocal hsame).mp ((hi.viewInv r' p').1 h0),
                   fun h1 h2 => (coreView_of_sameLocal hsame).mp ((hi.viewInv r' p').2 h1 h2)⟩
        · intro r' ch'; rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]; exact hi.gemmDoneConst r' ch'
        · intro r' k c; rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]; exact hi.gemmConst r' k c
        · intro r' p' ch' hge
          rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]
          apply hi.reduceVal r' p' ch'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · intro r' ch'
          rw [hotherCell _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq), hi.topkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 17 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', h]
        · intro r' p' ch' hge
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'; exact houtExp
          · have hne : outCell r'.val (ch'.val * P + p'.val) ≠ outCell r.val (ch.val * P + p.val) := by
              intro heq; simp only [outCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
              have hrEq : r' = r := Fin.ext heq.1
              obtain ⟨hchEq, hpEq⟩ := colOf_inj heq.2
              exact h ⟨hrEq, hpEq, hchEq⟩
            rw [hotherCell _ hne]
            apply hi.outVal r' p' ch'
            by_cases hrp : r' = r ∧ p' = p
            · rcases hrp with ⟨rfl, rfl⟩
              have hchNe : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
              simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hrp] using hge
        · intro q hnw
          have hne : q ≠ outCell r.val (ch.val * P + p.val) := fun heq =>
            hnw (Or.inr (Or.inr ⟨r, colOf P twoChunks ch p, heq⟩))
          rw [hotherCell q hne]; exact hi.frameUnwritten q hnw
        · intro r'
          rw [htrEq, hi.gridCounterEq r']
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro r' p'
          rw [htrEq, hi.arrivalsExact r' p']
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro x hx ae b hae hb r' hbc
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.gridBumps x hx ae b hae hb r' hbc
          · rw [List.mem_singleton.mp hx] at hae; cases hae
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
          exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' ch' hge
          have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro r' peer ch' hge
          have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
          refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
          by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using h1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' p' ch' hge
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
            have hwait2 := hi.wait2Wit r p ch (by omega)
            refine ⟨by simp [g', hwait2.2.1], by simp [g'], ?_⟩
            simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
              Nat.sub_self, List.getElem?_cons_zero, hreads₁, hwrites₁]
          · have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
              by_cases hrp : r' = r ∧ p' = p
              · rcases hrp with ⟨rfl, rfl⟩
                have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
                simp only [g', and_self, ↓reduceIte] at hge; omega
              · simpa [g', hrp] using hge
            obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
            simp only [g', h, ↓reduceIte]
            exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
            · exact Or.inl h1
            · have hnot : ¬ (dst = r ∧ p' = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
              refine Or.inr ⟨dst, p', ch', src, ?_, by simpa [g', hnot] using hu, hq⟩
              by_cases h : dst = r ∧ p' = p
              · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; rw [hreads₁, hwrites₁] at hacc; subst hm; subst hk
            simp only [Occurrence.access, Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
            rcases hacc with rfl | rfl
            · exact Or.inr ⟨r, p, ch, 0, by simp [g'], by simp [g'], rfl⟩
            · exact Or.inr ⟨r, p, ch, 1, by simp [g'], by simp [g'], rfl⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
            · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
            · have hnot : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
              refine Or.inr ⟨r', p', ch', ?_, by simpa [g', hnot] using hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; rw [hreads₁, hwrites₁] at hacc; subst hm; subst hk
            simp only [Occurrence.access, Set.mem_singleton_iff] at hacc
            exact Or.inr ⟨r, p, ch, by simp [g'], by simp [g'], hacc⟩
        · intro u x q k m hx hacc hm
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            exact hi.atomicAccessOnly u x q k m hx hacc hm
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; cases k <;> cases m <;> simp [Occurrence.access] at hacc hm
        · intro u x r' ch' k m hx hacc hw
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
            refine ⟨?_, hu⟩
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; rw [hreads₁, hwrites₁] at hacc
            cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
            simp [topkDoneCell, reduceCell, outCell] at hacc
        · intro u x q hx hacc
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access] at hacc
        · intro x hx a' t'
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.noInitiate x hx a' t'
          · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?]
  | @fire a h t k final vals hpc _ hfire =>
    have haDom : (s.pc a).isSome := by simp [hpc]
    obtain ⟨r, p, rfl⟩ := hi.pcDom a haDom
    have hpcEq := (hi.pcEq r p).symm.trans hpc
    have hstV := hi.stageValid r p
    -- Classify every waiting stage
    have hcase :
        (∃ ch : Fin (chunkCount twoChunks),
          ((g.stage r p = 16 * ch.val + 1 ∧ h = (gWaitGemmS r ch.val).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .localReduce) ∨
           (g.stage r p = 16 * ch.val + 3 ∧ h = (gBumpGrid r).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .preWait) ∨
           (g.stage r p = 16 * ch.val + 5 ∧ h = (gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .afterPre)) ∨
          ((g.stage r p = 16 * ch.val + 7 ∧ p.val = 0 ∧ h = (gStoreTopkS r ch.val).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .poll0) ∨
           (g.stage r p = 16 * ch.val + 9 ∧ p.val = 0 ∧ h = (gPollTopkS 0 ch.val).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .poll1) ∨
           (g.stage r p = 16 * ch.val + 11 ∧ p.val = 0 ∧ h = (gPollTopkS 1 ch.val).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .postArrive)) ∨
          ((g.stage r p = 16 * ch.val + 13 ∧ h = (gBumpGrid r).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .postWait) ∨
           (g.stage r p = 16 * ch.val + 15 ∧ h = (gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p) ∧ t = [] ∧ k = fun _ => .inChunk ch .allreduce))) := by
      have hle := hstV.1; have hnp := hstV.2
      cases twoChunks
      ·
        simp [finalStage, chunkCount] at hle
        match hs : g.stage r p with
        | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | 1 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inl (Or.inl ⟨rfl, rfl, rfl, rfl⟩)⟩
        | 3 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inl (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 5 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inl (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 7 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inl ⟨rfl, hp0, rfl, rfl, rfl⟩))⟩
        | 9 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, hp0, rfl, rfl, rfl⟩)))⟩
        | 11 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, hp0, rfl, rfl, rfl⟩)))⟩
        | 13 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 15 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl⟩))⟩
        | n + 18 => omega
      ·
        simp [finalStage, chunkCount] at hle
        match hs : g.stage r p with
        | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 33 =>
          rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | 1 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inl (Or.inl ⟨rfl, rfl, rfl, rfl⟩)⟩
        | 3 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inl (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 5 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inl (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 7 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inl ⟨rfl, hp0, rfl, rfl, rfl⟩))⟩
        | 9 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, hp0, rfl, rfl, rfl⟩)))⟩
        | 11 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, hp0, rfl, rfl, rfl⟩)))⟩
        | 13 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 15 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 17 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inl (Or.inl ⟨rfl, rfl, rfl, rfl⟩)⟩
        | 19 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inl (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 21 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inl (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 23 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inl (Or.inl ⟨rfl, hp0, rfl, rfl, rfl⟩))⟩
        | 25 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, hp0, rfl, rfl, rfl⟩)))⟩
        | 27 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, hp0, rfl, rfl, rfl⟩)))⟩
        | 29 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))⟩
        | 31 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl⟩))⟩
        | n + 34 => omega
    rcases hcase with ⟨ch, hst⟩
    have hchLt : ch.val < chunkCount twoChunks := ch.isLt
    have hch01 : ch.val = 0 ∨ (twoChunks = Bool.true ∧ ch.val = 1) := chunk_eq_zero_or_one ch
    rcases hst with (⟨hstEq, rfl, rfl, rfl⟩ | ⟨hstEq, rfl, rfl, rfl⟩ | ⟨hstEq, rfl, rfl, rfl⟩) |
      (⟨hstEq, hp0, rfl, rfl, rfl⟩ | ⟨hstEq, hp0, rfl, rfl, rfl⟩ | ⟨hstEq, hp0, rfl, rfl, rfl⟩) |
      (⟨hstEq, rfl, rfl, rfl⟩ | ⟨hstEq, rfl, rfl, rfl⟩)
    · -- 16*ch + 1 -> 16*ch + 2: gWaitGemmS r ch
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      cases hf
      have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ((gWaitGemmS r ch.val).head.emission (cta r p))], pending := s.pending } : Machine).trace =
          s.trace ++ [(cta r p, ((gWaitGemmS r ch.val).head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
      let g' : ScaledGhost P twoChunks :=
        { g with stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 2 else g.stage r' p' }
      have harrEq : arrCount (16 * ch.val + 2) = arrCount (g.stage r p) := by
        rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
      refine ⟨g', ?_⟩
      rw [hmEq]; constructor
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                 fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
        · simpa [g', h] using hi.stageValid r' p'
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', and_self, ↓reduceIte, Function.update_self]
          rcases hch01 with h0 | ⟨htwo, h1⟩
          · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
          · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
      · intro a ha; by_cases h : a = cta r p
        · exact ⟨r, p, h⟩
        · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
      · exact hi.pendingNil
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
          have hvc : viewChunk (16 * ch.val + 2) = viewChunk (g.stage r p) := by
            rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          simp only [g', and_self, ↓reduceIte, hvc]
          exact (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
      · exact hi.gemmDoneConst
      · exact hi.gemmConst
      · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · intro r' ch'; rw [hi.topkVal r' ch']
        by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0
          have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 2 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
          simp [g', hiff]
        · simp [g', h]
      · intro r' p' ch' hge; apply hi.outVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · exact hi.frameUnwritten
      · intro r'
        rw [htr, counter_value_append_one]
        simp only [gWaitGemmS, SiteEvent.emission, Event.bump?, hi.gridCounterEq r']
        apply finRange_sum_congr; intro p'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
        · simp [g', h]
      · intro r' p'
        rw [htr, trace_arrivals_append_one]
        simp only [gWaitGemmS, SiteEvent.emission, Event.bump?, hi.arrivalsExact r' p', Option.map_none, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
        · simp [g', h]
      · intro x hx ae b hae hb r' hbc
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.gridBumps x hx ae b hae hb r' hbc
        · rw [List.mem_singleton.mp hx] at hae; simp [Occurrence.event?, gWaitGemmS, SiteEvent.emission] at hae
          subst hae; simp [Event.bump?] at hb
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' ch' hge
        have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro r' peer ch' hge
        have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
        refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
        by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using h1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
          · exact Or.inl h1
          · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
            by_cases h : dst = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gWaitGemmS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
          · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gWaitGemmS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
      · intro u x q k m hx hacc hm
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          exact hi.atomicAccessOnly u x q k m hx hacc hm
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gWaitGemmS, SiteEvent.emission, Event.accesses] at hacc
          exact Or.inl ⟨hacc.1, r, ch, hacc.2.1⟩
      · intro u x r' ch' k m hx hacc hw
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
          refine ⟨?_, hu⟩
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gWaitGemmS, SiteEvent.emission, Event.accesses] at hacc
          rcases hacc with ⟨rfl, _, _⟩; cases hw
      · intro u x q hx hacc
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gWaitGemmS, SiteEvent.emission, Event.accesses] at hacc
      · intro x hx a' t'
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.noInitiate x hx a' t'
        · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gWaitGemmS, SiteEvent.emission]
    · -- 16*ch + 3 -> 16*ch + 4: gBumpGrid r (phase 2*ch + 1)
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      have hmem_s : mem' = s.mem ∧ pend' = s.pending := by
        cases hf; fin_cases r <;> exact ⟨rfl, rfl⟩
      rcases hmem_s with ⟨rfl, rfl⟩
      have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))], pending := s.pending } : Machine).trace =
          s.trace ++ [(cta r p, ((gBumpGrid r).head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, gBumpGrid, SiteEvent.emission]
      let g' : ScaledGhost P twoChunks :=
        { g with
          stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 4 else g.stage r' p'
          iArr1 := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then s.history.length else g.iArr1 r' p' ch' }
      have harrOld : arrCount (g.stage r p) = 2 * ch.val := by
        rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
      have harrNew : arrCount (16 * ch.val + 4) = 2 * ch.val + 1 := by
        rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
      refine ⟨g', ?_⟩
      rw [hmEq]
      constructor
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                 fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
        · simpa [g', h] using hi.stageValid r' p'
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', and_self, ↓reduceIte, Function.update_self]
          rcases hch01 with h0 | ⟨htwo, h1⟩
          · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
          · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
      · intro a ha; by_cases h : a = cta r p
        · exact ⟨r, p, h⟩
        · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
      · exact hi.pendingNil
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
          have hvc : viewChunk (16 * ch.val + 4) = viewChunk (g.stage r p) := by
            rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          simp only [g', and_self, ↓reduceIte, hvc]
          exact (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
      · exact hi.gemmDoneConst
      · exact hi.gemmConst
      · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · intro r' ch'; rw [hi.topkVal r' ch']
        by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0
          have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 4 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
          simp [g', hiff]
        · simp [g', h]
      · intro r' p' ch' hge; apply hi.outVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · exact hi.frameUnwritten
      · intro r'
        rw [htr, counter_value_append_one]
        simp only [gBumpGrid, SiteEvent.emission, Event.bump?, SignalOp.apply, hi.gridCounterEq r']
        by_cases hr : r' = r
        · subst hr; simp only [↓reduceIte]
          rw [← finRange_sum_update_add (fun q => arrCount (g.stage r' q)) p 1]
          apply finRange_sum_congr; intro q
          by_cases hq : q = p
          · subst hq; simp [g', harrOld, harrNew]
          · simp [g', hq, Function.update_of_ne hq]
        · have hne : gridBar r ≠ gridBar r' := gridBar_ne (Ne.symm hr)
          simp only [hne, ↓reduceIte]
          apply finRange_sum_congr; intro q; simp [g', hr]
      · intro r' p'
        rw [htr, trace_arrivals_append_one, hi.arrivalsExact r' p']
        simp only [gBumpGrid, SiteEvent.emission, Event.bump?, Option.map_some]
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp [g', harrOld, harrNew]
        · have hne : ¬ (cta r p = cta r' p' ∧ gridBar r = gridBar r') := fun ⟨hc, _⟩ => h ⟨(cta_inj hc).1.symm, (cta_inj hc).2.symm⟩
          simp [g', h, hne]
      · intro x hx ae b hae hb r' hbc
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.gridBumps x hx ae b hae hb r' hbc
        · rw [List.mem_singleton.mp hx] at hae
          simp [Occurrence.event?, gBumpGrid, SiteEvent.emission] at hae
          subst hae; simp [Event.bump?] at hb; subst hb
          have hrEq : r = r' := by by_contra hne; exact gridBar_ne hne hbc
          subst hrEq; exact ⟨p, rfl, rfl⟩
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
      · intro r' p' ch' hge
        by_cases h : r' = r ∧ p' = p ∧ ch' = ch
        · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
          have hred := hi.redWit r p ch (by omega)
          refine ⟨by simp [g', hred.1], by simp [g'], ?_, ?_⟩
          · simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
              Nat.sub_self, List.getElem?_cons_zero]
          · simp only [g', and_self, ↓reduceIte]
            have htake : (s.history ++ [Occurrence.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))]).take (s.history.length + 1) =
                s.history ++ [Occurrence.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))] := by
              rw [List.take_of_length_le (by simp)]
            rw [htake, histTrace_append]
            have htr1 : histTrace s.history = s.trace := rfl
            rw [htr1]
            simp only [histTrace, List.filterMap_cons, List.filterMap_nil, Occurrence.event?]
            rw [trace_arrivals_append_one, hi.arrivalsExact r p, harrOld]
            simp [gBumpGrid, SiteEvent.emission, Event.bump?]
        · have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases hrp : r' = r ∧ p' = p
            · rcases hrp with ⟨rfl, rfl⟩
              have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
              simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hrp] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          simp only [g', h, ↓reduceIte]
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        have hnot : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
        simp only [g', hnot, ↓reduceIte]
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        have hnotq : ¬ (r' = r ∧ q = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
        simp only [hnotq, ↓reduceIte]
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
        · simpa [h] using hq1
      · intro r' ch' hge
        have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro r' peer ch' hge
        have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
        refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
        by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using h1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
          · exact Or.inl h1
          · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
            by_cases h : dst = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
          · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x q k m hx hacc hm
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          exact hi.atomicAccessOnly u x q k m hx hacc hm
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x r' ch' k m hx hacc hw
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
          refine ⟨?_, hu⟩
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x q hx hacc
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro x hx a' t'
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.noInitiate x hx a' t'
        · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gBumpGrid, SiteEvent.emission]
    · -- 16*ch + 5 -> 16*ch + 6: gWaitGrid r ((2*ch + 1) * P) — PIGEONHOLE PHASE 1!
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      cases hf with
      | wait _ _ _ _ _ old hread henabled =>
        have hcntGe : (2 * ch.val + 1) * P ≤ Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r) := by
          have hr1 : s.toMachine.count? (scaledLaunch P hP twoChunks w).initialCount (gridBar r) =
              some (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)) := by
            fin_cases r <;> rfl
          have holdEq : old = Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r) :=
            Option.some.inj (hread.symm.trans hr1)
          rw [← holdEq]; exact henabled
        -- Pigeonhole: every CTA q on rank r has already arrived at phase 2*ch + 1!
        have hallArr : ∀ q : Fin P, 16 * ch.val + 4 ≤ g.stage r q := by
          by_cases hex : ∃ q0 : Fin P, 16 * ch.val + 6 ≤ g.stage r q0
          · exact hi.phase1Mono r ch hex
          · push Not at hex
            have hle : ∀ q ∈ List.finRange P, arrCount (g.stage r q) ≤ 2 * ch.val + 1 := fun q _ =>
              (arrCount_le_of_le (g.stage r q) ch.val).1 (by have := hex q; omega)
            have hsumGe : (2 * ch.val + 1) * (List.finRange P).length ≤
                ((List.finRange P).map (fun q => arrCount (g.stage r q))).sum := by
              rw [List.length_finRange, ← hi.gridCounterEq r]; exact hcntGe
            have hallEq := all_eq_of_list_sum_ge_mul (List.finRange P) (fun q => arrCount (g.stage r q)) (2 * ch.val + 1) hle hsumGe
            intro q
            have hqEq := hallEq q (List.mem_finRange q)
            exact ((arrCount_ge_iff (g.stage r q) ch).1).mp (Nat.le_of_eq hqEq.symm)
        have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ((gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p))], pending := s.pending } : Machine).trace =
            s.trace ++ [(cta r p, ((gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p)).event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
        let g' : ScaledGhost P twoChunks :=
          { g with
            stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 6 else g.stage r' p'
            iWait1 := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then s.history.length else g.iWait1 r' p' ch' }
        have harrEq : arrCount (16 * ch.val + 6) = arrCount (g.stage r p) := by
          rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
        refine ⟨g', ?_⟩
        rw [hmEq]; constructor
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                   fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
          · simpa [g', h] using hi.stageValid r' p'
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            simp only [g', and_self, ↓reduceIte, Function.update_self]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
          · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
            simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
        · intro a ha; by_cases h : a = cta r p
          · exact ⟨r, p, h⟩
          · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
        · exact hi.pendingNil
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
            have hvc : viewChunk (16 * ch.val + 6) = viewChunk (g.stage r p) := by
              rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
            simp only [g', and_self, ↓reduceIte, hvc]
            exact (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
        · exact hi.gemmDoneConst
        · exact hi.gemmConst
        · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · intro r' ch'; rw [hi.topkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 6 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', h]
        · intro r' p' ch' hge; apply hi.outVal r' p' ch'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · exact hi.frameUnwritten
        · intro r'
          rw [htr, counter_value_append_one]
          simp only [gWaitGrid, SiteEvent.emission, Event.bump?, hi.gridCounterEq r']
          apply finRange_sum_congr; intro q
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro r' p'
          rw [htr, trace_arrivals_append_one]
          simp only [gWaitGrid, SiteEvent.emission, Event.bump?, hi.arrivalsExact r' p', Option.map_none, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro x hx ae b hae hb r' hbc
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.gridBumps x hx ae b hae hb r' hbc
          · rw [List.mem_singleton.mp hx] at hae; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission] at hae
            subst hae; simp [Event.bump?] at hb
        · intro r' ch' ⟨q, hq⟩ q'
          by_cases hrc : r' = r ∧ ch' = ch
          · rcases hrc with ⟨rfl, rfl⟩
            have hold := hallArr q'
            by_cases hq' : q' = p
            · subst hq'; simp [g']
            · simp [g', hq']; omega
          · have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
              by_cases h : r' = r ∧ q = p
              · rcases h with ⟨rfl, rfl⟩
                have hne : ch'.val ≠ ch.val := fun hv => hrc ⟨rfl, Fin.ext hv⟩
                simp only [g', and_self, ↓reduceIte] at hq; omega
              · simpa [g', h] using hq
            have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
            by_cases h : r' = r ∧ q' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hold
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
          exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
            have ha1 := hi.arr1Wit r p ch (by omega)
            refine ⟨by simp [g', ha1.2.1], by simp [g'], ?_, fun q => ?_⟩
            · simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
                Nat.sub_self, List.getElem?_cons_zero]
            · have hq4 := hallArr q
              have haq := hi.arr1Wit r q ch hq4
              simp only [g', and_self, ↓reduceIte]
              refine ⟨?_, haq.2.1, ?_⟩
              · by_cases hqp : q = p
                · subst hqp; simp
                · simp [hqp]; omega
              · rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
                change 2 * ch.val + 1 ≤ Trace.arrivals s.trace (cta r q) (gridBar r)
                rw [hi.arrivalsExact r q]
                exact ((arrCount_ge_iff (g.stage r q) ch).1).mpr hq4
          · have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
              by_cases hrp : r' = r ∧ p' = p
              · rcases hrp with ⟨rfl, rfl⟩
                have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
                simp only [g', and_self, ↓reduceIte] at hge; omega
              · simpa [g', hrp] using hge
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
            simp only [g', h, ↓reduceIte]
            refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
            obtain ⟨hq1, hq2, hq3⟩ := h4 q
            refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
            by_cases hrq : r' = r ∧ q = p
            · rcases hrq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
            · simpa [hrq] using hq1
        · intro r' ch' hge
          have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          have hnot : ¬ (r' = r ∧ (⟨0, hP⟩ : Fin P) = p ∧ ch' = ch) := by rintro ⟨rfl, hp0, rfl⟩; subst hp0; omega
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          simp only [g', hnot, ↓reduceIte]
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro r' peer ch' hge
          have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
          refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
          by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using h1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
            · exact Or.inl h1
            · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
              by_cases h : dst = r ∧ p' = p
              · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
            · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
            · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x q k m hx hacc hm
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            exact hi.atomicAccessOnly u x q k m hx hacc hm
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x r' ch' k m hx hacc hw
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
            refine ⟨?_, hu⟩
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x q hx hacc
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro x hx a' t'
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.noInitiate x hx a' t'
          · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission]
    · -- 16*ch + 7 -> 16*ch + 8: gStoreTopkS r ch (p = 0)
      have hpEq : p = ⟨0, hP⟩ := Fin.ext hp0
      subst hpEq
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      cases hf
      have htr : (Machine.mk (w.put s.mem (topkDoneCell r.val ch.val) (.of .nat 1))
            (s.history ++ [.issued (cta r ⟨0, hP⟩) ((gStoreTopkS r ch.val).head.emission (cta r ⟨0, hP⟩))])
            s.pending).trace =
          s.trace ++ [(cta r ⟨0, hP⟩, ((gStoreTopkS r ch.val).head.emission (cta r ⟨0, hP⟩)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
      let g' : ScaledGhost P twoChunks :=
        { g with
          stage := fun r' p' => if r' = r ∧ p' = ⟨0, hP⟩ then 16 * ch.val + 8 else g.stage r' p'
          iStoreTopk := fun r' ch' => if r' = r ∧ ch' = ch then s.history.length else g.iStoreTopk r' ch' }
      have harrEq : arrCount (16 * ch.val + 8) = arrCount (g.stage r ⟨0, hP⟩) := by
        rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
      refine ⟨g', ?_⟩
      rw [hmEq]; change ScaledInv P hP twoChunks w inp init
        { mem := w.put s.mem (topkDoneCell r.val ch.val) (.of .nat 1),
          history := s.history ++ [.issued (cta r ⟨0, hP⟩) ((gStoreTopkS r ch.val).head.emission (cta r ⟨0, hP⟩))],
          pending := s.pending,
          pc := Function.update s.pc (cta r ⟨0, hP⟩) (some (.ready (.inChunk ch .poll0))) } g'
      constructor
      · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                 fun hne => False.elim (hne rfl)⟩
        · simpa [g', h] using hi.stageValid r' p'
      · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', and_self, ↓reduceIte, Function.update_self]
          rcases hch01 with h0 | ⟨htwo, h1⟩
          · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
          · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
        · have hne : cta r' p' ≠ cta r ⟨0, hP⟩ := fun heq => h (cta_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
      · intro a ha; by_cases h : a = cta r ⟨0, hP⟩
        · exact ⟨r, ⟨0, hP⟩, h⟩
        · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
      · exact hi.pendingNil
      · intro r' p'
        have hsame := w.local_frame s.mem (topkDoneCell r.val ch.val) (.of .nat 1) (cta r' p')
        by_cases h : r' = r ∧ p' = ⟨0, hP⟩
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
          have hvc : viewChunk (16 * ch.val + 8) = viewChunk (g.stage r ⟨0, hP⟩) := by
            rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          simp only [g', and_self, ↓reduceIte, hvc]
          exact (coreView_of_sameLocal hsame).mp ((hi.viewInv r ⟨0, hP⟩).2 (by omega)
            (by unfold finalStage; omega))
        · simp only [g', h, ↓reduceIte]
          exact ⟨fun h0 => (initView_of_sameLocal hsame).mp ((hi.viewInv r' p').1 h0),
                 fun h1 h2 => (coreView_of_sameLocal hsame).mp ((hi.viewInv r' p').2 h1 h2)⟩
      · intro r' ch'
        rw [w.read_other _ _ _ _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]; exact hi.gemmDoneConst r' ch'
      · intro r' k c
        rw [w.read_other _ _ _ _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]; exact hi.gemmConst r' k c
      · intro r' p' ch' hge
        rw [w.read_other _ _ _ _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]
        apply hi.reduceVal r' p' ch'
        by_cases h : r' = r ∧ p' = ⟨0, hP⟩
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · intro r' ch'
        by_cases h : r' = r ∧ ch' = ch
        · rcases h with ⟨hr', hch'⟩; subst r'; subst ch'
          rw [w.read_same]; simp [g']
        · have hne : topkDoneCell r'.val ch'.val ≠ topkDoneCell r.val ch.val := by
            intro heq; simp only [topkDoneCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
            exact h ⟨Fin.ext heq.1, Fin.ext heq.2⟩
          rw [w.read_other _ _ _ _ hne, hi.topkVal r' ch']
          by_cases hr : r' = r
          · subst hr
            have hchNe : ch'.val ≠ ch.val := fun hv => h ⟨rfl, Fin.ext hv⟩
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 8 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', hr]
      · intro r' p' ch' hge
        rw [w.read_other _ _ _ _ (by intro heq; simp [gemmDoneCell, gemmCell, reduceCell, topkDoneCell, outCell] at heq)]
        apply hi.outVal r' p' ch'
        by_cases h : r' = r ∧ p' = ⟨0, hP⟩
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · intro q hnw
        have hne : q ≠ topkDoneCell r.val ch.val := fun heq => hnw (Or.inr (Or.inl ⟨r, ch, heq⟩))
        rw [w.read_other _ _ _ _ hne]; exact hi.frameUnwritten q hnw
      · intro r'
        rw [htr, counter_value_append_one]
        simp only [gStoreTopkS, SiteEvent.emission, Event.bump?, hi.gridCounterEq r']
        apply finRange_sum_congr; intro q
        by_cases h : r' = r ∧ q = ⟨0, hP⟩
        · rcases h with ⟨rfl, rfl⟩; simpa [g'] using harrEq.symm
        · simp [g', h]
      · intro r' p'
        rw [htr, trace_arrivals_append_one]
        simp only [gStoreTopkS, SiteEvent.emission, Event.bump?, hi.arrivalsExact r' p', Option.map_none, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
        by_cases h : r' = r ∧ p' = ⟨0, hP⟩
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
        · simp [g', h]
      · intro x hx ae b hae hb r' hbc
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.gridBumps x hx ae b hae hb r' hbc
        · rw [List.mem_singleton.mp hx] at hae; simp [Occurrence.event?, gStoreTopkS, SiteEvent.emission] at hae
          subst hae; simp [Event.bump?] at hb
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = ⟨0, hP⟩
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = ⟨0, hP⟩
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = ⟨0, hP⟩
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' ch' hge
        by_cases h : r' = r ∧ ch' = ch
        · rcases h with ⟨hr', hch'⟩; subst r'; subst ch'
          have hw1 := hi.wait1Wit r ⟨0, hP⟩ ch (by omega)
          refine ⟨by simp [g', hw1.2.1], by simp [g'], ?_⟩
          simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
            Nat.sub_self, List.getElem?_cons_zero]
        · have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases hr : r' = r
            · subst hr
              have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, Fin.ext hv⟩
              simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hr] using hge
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          simp only [g', h, ↓reduceIte]
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro r' peer ch' hge
        have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases hr : r' = r
          · subst hr; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
          · simpa [g', hr] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
        have hnot : ¬ (peer = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
        simp only [g', hnot, ↓reduceIte]
        refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
        by_cases hpr : peer = r
        · subst hpr; simp only [and_self, ↓reduceIte]; omega
        · simpa [hpr] using h1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = ⟨0, hP⟩
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
          · exact Or.inl h1
          · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
            by_cases h : dst = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gStoreTopkS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
          · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gStoreTopkS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
      · intro u x q k m hx hacc hm
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          exact hi.atomicAccessOnly u x q k m hx hacc hm
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gStoreTopkS, SiteEvent.emission, Event.accesses] at hacc
          exact Or.inr ⟨⟨_, hacc.2.2⟩, r, ch, hacc.2.1⟩
      · intro u x r' ch' k m hx hacc hw
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
          have hnot : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
          simp only [g', hnot, ↓reduceIte]
          refine ⟨?_, hu⟩
          by_cases hr : r' = r
          · subst hr; simp only [and_self, ↓reduceIte]; omega
          · simpa [hr] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gStoreTopkS, SiteEvent.emission, Event.accesses] at hacc
          have haddr := hacc.2.1
          simp only [topkDoneCell, Addr.mk.injEq, Space.global.injEq, true_and] at haddr
          have hrEq : r' = r := Fin.ext haddr.1
          have hchEq : ch' = ch := Fin.ext haddr.2
          subst hrEq; subst hchEq
          exact ⟨by simp [g'], by simp [g']⟩
      · intro u x q hx hacc
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gStoreTopkS, SiteEvent.emission, Event.accesses] at hacc
      · intro x hx a' t'
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.noInitiate x hx a' t'
        · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gStoreTopkS, SiteEvent.emission]
    · -- 16*ch + 9 -> 16*ch + 10: gPollTopkS 0 ch (p = 0)
      have hpEq : p = ⟨0, hP⟩ := Fin.ext hp0; subst hpEq
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      cases hf with
      | wait _ _ _ _ _ old hread henabled =>
        have hpeer8 : 16 * ch.val + 8 ≤ g.stage 0 ⟨0, hP⟩ := by
          by_cases h8 : 16 * ch.val + 8 ≤ g.stage 0 ⟨0, hP⟩
          · exact h8
          · exfalso
            have hv0 := hi.topkVal 0 ch
            rw [if_neg h8] at hv0
            unfold Machine.count? at hread; dsimp only at hread; rw [hv0] at hread
            have hold0 : old = 0 := Option.some.inj (by simpa [MemCell.of, MemCell.readAs] using hread.symm)
            subst hold0; simp [Cmp.holds] at henabled
        have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r ⟨0, hP⟩) ((gPollTopkS 0 ch.val).head.emission (cta r ⟨0, hP⟩))], pending := s.pending } : Machine).trace =
            s.trace ++ [(cta r ⟨0, hP⟩, ((gPollTopkS 0 ch.val).head.emission (cta r ⟨0, hP⟩)).event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
        let g' : ScaledGhost P twoChunks :=
          { g with
            stage := fun r' p' => if r' = r ∧ p' = ⟨0, hP⟩ then 16 * ch.val + 10 else g.stage r' p'
            iPollTopk := fun r' peer' ch' => if r' = r ∧ peer' = 0 ∧ ch' = ch then s.history.length else g.iPollTopk r' peer' ch' }
        have harrEq : arrCount (16 * ch.val + 10) = arrCount (g.stage r ⟨0, hP⟩) := by
          rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
        refine ⟨g', ?_⟩
        rw [hmEq]; constructor
        · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                   fun hne => False.elim (hne rfl)⟩
          · simpa [g', h] using hi.stageValid r' p'
        · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            simp only [g', and_self, ↓reduceIte, Function.update_self]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
          · have hne : cta r' p' ≠ cta r ⟨0, hP⟩ := fun heq => h (cta_inj heq)
            simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
        · intro a ha; by_cases h : a = cta r ⟨0, hP⟩
          · exact ⟨r, ⟨0, hP⟩, h⟩
          · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
        · exact hi.pendingNil
        · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
            have hvc : viewChunk (16 * ch.val + 10) = viewChunk (g.stage r ⟨0, hP⟩) := by
              rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
            simp only [g', and_self, ↓reduceIte, hvc]
            exact (hi.viewInv r ⟨0, hP⟩).2 (by omega) (by unfold finalStage; omega)
          · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
        · exact hi.gemmDoneConst
        · exact hi.gemmConst
        · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · intro r' ch'; rw [hi.topkVal r' ch']
          by_cases hr : r' = r
          · subst hr
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 10 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', hr]
        · intro r' p' ch' hge; apply hi.outVal r' p' ch'
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · exact hi.frameUnwritten
        · intro r'
          rw [htr, counter_value_append_one]
          simp only [gPollTopkS, SiteEvent.emission, Event.bump?, hi.gridCounterEq r']
          apply finRange_sum_congr; intro q
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro r' p'
          rw [htr, trace_arrivals_append_one]
          simp only [gPollTopkS, SiteEvent.emission, Event.bump?, hi.arrivalsExact r' p', Option.map_none, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro x hx ae b hae hb r' hbc
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.gridBumps x hx ae b hae hb r' hbc
          · rw [List.mem_singleton.mp hx] at hae; simp [Occurrence.event?, gPollTopkS, SiteEvent.emission] at hae
            subst hae; simp [Event.bump?] at hb
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = ⟨0, hP⟩
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = ⟨0, hP⟩
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
          exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' ch' hge
          have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases hr : r' = r
            · subst hr; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hr] using hge
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro r' peer ch' hge
          by_cases h : r' = r ∧ peer = 0 ∧ ch' = ch
          · rcases h with ⟨hr', hpeer, hch'⟩; subst r'; subst peer; subst ch'
            have hst0 := hi.storeTopkWit 0 ch hpeer8
            refine ⟨?_, by simp [g', hst0.2.1], by simp [g'], ?_⟩
            · by_cases hr0 : (0 : Fin 2) = r
              · subst hr0; simp [g']
              · simp [g', hr0]; exact hpeer8
            · simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
                Nat.sub_self, List.getElem?_cons_zero]
          · have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
              by_cases hr : r' = r
              · subst hr
                simp only [g', and_self, ↓reduceIte] at hge
                fin_cases peer
                · have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
                  simp at hge ⊢; omega
                · simp at hge ⊢; omega
              · simpa [g', hr] using hge
            obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
            simp only [g', h, ↓reduceIte]
            refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
            by_cases hpr : peer = r
            · subst hpr; simp only [and_self, ↓reduceIte]; omega
            · simpa [hpr] using h1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          refine ⟨fun hp0' peer => ?_, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
          have hnot : ¬ (r' = r ∧ peer = 0 ∧ ch' = ch) := by
            rintro ⟨rfl, rfl, rfl⟩
            have : p' = ⟨0, hP⟩ := Fin.ext hp0'
            subst this; omega
          simp only [g', hnot, ↓reduceIte]; exact h1 hp0' peer
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
            · exact Or.inl h1
            · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
              by_cases h : dst = r ∧ p' = ⟨0, hP⟩
              · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
            · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = ⟨0, hP⟩
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
            · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = ⟨0, hP⟩
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
        · intro u x q k m hx hacc hm
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            exact hi.atomicAccessOnly u x q k m hx hacc hm
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc
            exact Or.inr ⟨⟨_, hacc.2.2⟩, 0, ch, hacc.2.1⟩
        · intro u x r' ch' k m hx hacc hw
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
            refine ⟨?_, hu⟩
            by_cases hr : r' = r
            · subst hr; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', hr] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc
            rcases hacc with ⟨rfl, _, _⟩; cases hw
        · intro u x q hx hacc
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc
        · intro x hx a' t'
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.noInitiate x hx a' t'
          · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gPollTopkS, SiteEvent.emission]
    · -- 16*ch + 11 -> 16*ch + 12: gPollTopkS 1 ch (p = 0)
      have hpEq : p = ⟨0, hP⟩ := Fin.ext hp0; subst hpEq
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      cases hf with
      | wait _ _ _ _ _ old hread henabled =>
        have hpeer8 : 16 * ch.val + 8 ≤ g.stage 1 ⟨0, hP⟩ := by
          by_cases h8 : 16 * ch.val + 8 ≤ g.stage 1 ⟨0, hP⟩
          · exact h8
          · exfalso
            have hv1 := hi.topkVal 1 ch
            rw [if_neg h8] at hv1
            unfold Machine.count? at hread; dsimp only at hread; rw [hv1] at hread
            have hold0 : old = 0 := Option.some.inj (by simpa [MemCell.of, MemCell.readAs] using hread.symm)
            subst hold0; simp [Cmp.holds] at henabled
        have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r ⟨0, hP⟩) ((gPollTopkS 1 ch.val).head.emission (cta r ⟨0, hP⟩))], pending := s.pending } : Machine).trace =
            s.trace ++ [(cta r ⟨0, hP⟩, ((gPollTopkS 1 ch.val).head.emission (cta r ⟨0, hP⟩)).event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
        let g' : ScaledGhost P twoChunks :=
          { g with
            stage := fun r' p' => if r' = r ∧ p' = ⟨0, hP⟩ then 16 * ch.val + 12 else g.stage r' p'
            iPollTopk := fun r' peer' ch' => if r' = r ∧ peer' = 1 ∧ ch' = ch then s.history.length else g.iPollTopk r' peer' ch' }
        have harrEq : arrCount (16 * ch.val + 12) = arrCount (g.stage r ⟨0, hP⟩) := by
          rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
        refine ⟨g', ?_⟩
        rw [hmEq]; constructor
        · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                   fun hne => False.elim (hne rfl)⟩
          · simpa [g', h] using hi.stageValid r' p'
        · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            simp only [g', and_self, ↓reduceIte, Function.update_self]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
          · have hne : cta r' p' ≠ cta r ⟨0, hP⟩ := fun heq => h (cta_inj heq)
            simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
        · intro a ha; by_cases h : a = cta r ⟨0, hP⟩
          · exact ⟨r, ⟨0, hP⟩, h⟩
          · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
        · exact hi.pendingNil
        · intro r' p'; by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
            have hvc : viewChunk (16 * ch.val + 12) = viewChunk (g.stage r ⟨0, hP⟩) := by
              rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
            simp only [g', and_self, ↓reduceIte, hvc]
            exact (hi.viewInv r ⟨0, hP⟩).2 (by omega) (by unfold finalStage; omega)
          · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
        · exact hi.gemmDoneConst
        · exact hi.gemmConst
        · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · intro r' ch'; rw [hi.topkVal r' ch']
          by_cases hr : r' = r
          · subst hr
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 12 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', hr]
        · intro r' p' ch' hge; apply hi.outVal r' p' ch'
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · exact hi.frameUnwritten
        · intro r'
          rw [htr, counter_value_append_one]
          simp only [gPollTopkS, SiteEvent.emission, Event.bump?, hi.gridCounterEq r']
          apply finRange_sum_congr; intro q
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro r' p'
          rw [htr, trace_arrivals_append_one]
          simp only [gPollTopkS, SiteEvent.emission, Event.bump?, hi.arrivalsExact r' p', Option.map_none, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
          by_cases h : r' = r ∧ p' = ⟨0, hP⟩
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro x hx ae b hae hb r' hbc
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.gridBumps x hx ae b hae hb r' hbc
          · rw [List.mem_singleton.mp hx] at hae; simp [Occurrence.event?, gPollTopkS, SiteEvent.emission] at hae
            subst hae; simp [Event.bump?] at hb
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = ⟨0, hP⟩
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = ⟨0, hP⟩
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
          exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' ch' hge
          have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases hr : r' = r
            · subst hr; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hr] using hge
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro r' peer ch' hge
          by_cases h : r' = r ∧ peer = 1 ∧ ch' = ch
          · rcases h with ⟨hr', hpeer, hch'⟩; subst r'; subst peer; subst ch'
            have hst1 := hi.storeTopkWit 1 ch hpeer8
            refine ⟨?_, by simp [g', hst1.2.1], by simp [g'], ?_⟩
            · by_cases hr1 : (1 : Fin 2) = r
              · subst hr1; simp [g']
              · simp [g', hr1]; exact hpeer8
            · simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
                Nat.sub_self, List.getElem?_cons_zero]
          · have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
              by_cases hr : r' = r
              · subst hr
                simp only [g', and_self, ↓reduceIte] at hge
                fin_cases peer
                · simp at hge ⊢; omega
                · have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
                  simp at hge ⊢; omega
              · simpa [g', hr] using hge
            obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
            simp only [g', h, ↓reduceIte]
            refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
            by_cases hpr : peer = r
            · subst hpr; simp only [and_self, ↓reduceIte]; omega
            · simpa [hpr] using h1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          refine ⟨fun hp0' peer => ?_, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
          have hnot : ¬ (r' = r ∧ peer = 1 ∧ ch' = ch) := by
            rintro ⟨rfl, rfl, rfl⟩
            have : p' = ⟨0, hP⟩ := Fin.ext hp0'
            subst this; omega
          simp only [g', hnot, ↓reduceIte]; exact h1 hp0' peer
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = ⟨0, hP⟩
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = ⟨0, hP⟩
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
            · exact Or.inl h1
            · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
              by_cases h : dst = r ∧ p' = ⟨0, hP⟩
              · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
            · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = ⟨0, hP⟩
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
            · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = ⟨0, hP⟩
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc; rw [hacc.2.2] at hm; cases hm
        · intro u x q k m hx hacc hm
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            exact hi.atomicAccessOnly u x q k m hx hacc hm
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc
            exact Or.inr ⟨⟨_, hacc.2.2⟩, 1, ch, hacc.2.1⟩
        · intro u x r' ch' k m hx hacc hw
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
            refine ⟨?_, hu⟩
            by_cases hr : r' = r
            · subst hr; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', hr] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc
            rcases hacc with ⟨rfl, _, _⟩; cases hw
        · intro u x q hx hacc
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gPollTopkS, SiteEvent.emission, Event.accesses] at hacc
        · intro x hx a' t'
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.noInitiate x hx a' t'
          · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gPollTopkS, SiteEvent.emission]
    · -- 16*ch + 13 -> 16*ch + 14: gBumpGrid r (phase 2*ch + 2)
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      have hmem_s : mem' = s.mem ∧ pend' = s.pending := by
        cases hf; fin_cases r <;> exact ⟨rfl, rfl⟩
      rcases hmem_s with ⟨rfl, rfl⟩
      have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))], pending := s.pending } : Machine).trace =
          s.trace ++ [(cta r p, ((gBumpGrid r).head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, gBumpGrid, SiteEvent.emission]
      let g' : ScaledGhost P twoChunks :=
        { g with
          stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 14 else g.stage r' p'
          iArr2 := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then s.history.length else g.iArr2 r' p' ch' }
      have harrOld : arrCount (g.stage r p) = 2 * ch.val + 1 := by
        rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
      have harrNew : arrCount (16 * ch.val + 14) = 2 * ch.val + 2 := by
        rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
      refine ⟨g', ?_⟩
      rw [hmEq]
      constructor
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                 fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
        · simpa [g', h] using hi.stageValid r' p'
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', and_self, ↓reduceIte, Function.update_self]
          rcases hch01 with h0 | ⟨htwo, h1⟩
          · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
          · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
      · intro a ha; by_cases h : a = cta r p
        · exact ⟨r, p, h⟩
        · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
      · exact hi.pendingNil
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
          have hvc : viewChunk (16 * ch.val + 14) = viewChunk (g.stage r p) := by
            rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
          simp only [g', and_self, ↓reduceIte, hvc]
          exact (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
      · exact hi.gemmDoneConst
      · exact hi.gemmConst
      · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · intro r' ch'; rw [hi.topkVal r' ch']
        by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0
          have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 14 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
          simp [g', hiff]
        · simp [g', h]
      · intro r' p' ch' hge; apply hi.outVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · exact hi.frameUnwritten
      · intro r'
        rw [htr, counter_value_append_one]
        simp only [gBumpGrid, SiteEvent.emission, Event.bump?, SignalOp.apply, hi.gridCounterEq r']
        by_cases hr : r' = r
        · subst hr; simp only [↓reduceIte]
          rw [← finRange_sum_update_add (fun q => arrCount (g.stage r' q)) p 1]
          apply finRange_sum_congr; intro q
          by_cases hq : q = p
          · subst hq; simp [g', harrOld, harrNew]
          · simp [g', hq, Function.update_of_ne hq]
        · have hne : gridBar r ≠ gridBar r' := gridBar_ne (Ne.symm hr)
          simp only [hne, ↓reduceIte]
          apply finRange_sum_congr; intro q; simp [g', hr]
      · intro r' p'
        rw [htr, trace_arrivals_append_one, hi.arrivalsExact r' p']
        simp only [gBumpGrid, SiteEvent.emission, Event.bump?, Option.map_some]
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp [g', harrOld, harrNew]
        · have hne : ¬ (cta r p = cta r' p' ∧ gridBar r = gridBar r') := fun ⟨hc, _⟩ => h ⟨(cta_inj hc).1.symm, (cta_inj hc).2.symm⟩
          simp [g', h, hne]
      · intro x hx ae b hae hb r' hbc
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.gridBumps x hx ae b hae hb r' hbc
        · rw [List.mem_singleton.mp hx] at hae
          simp [Occurrence.event?, gBumpGrid, SiteEvent.emission] at hae
          subst hae; simp [Event.bump?] at hb; subst hb
          have hrEq : r = r' := by by_contra hne; exact gridBar_ne hne hbc
          subst hrEq; exact ⟨p, rfl, rfl⟩
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
          by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hq1
      · intro r' ch' hge
        have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro r' peer ch' hge
        have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
        refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
        by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using h1
      · intro r' p' ch' hge
        by_cases h : r' = r ∧ p' = p ∧ ch' = ch
        · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
          refine ⟨fun hp0' peer => ?_, by simp [g'], ?_, ?_⟩
          · have hpEq : p = ⟨0, hP⟩ := Fin.ext hp0'; subst hpEq
            have hpl := hi.pollTopkWit r peer ch (by fin_cases peer <;> simp <;> omega)
            simp [g', hpl.2.2.1]
          · simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
              Nat.sub_self, List.getElem?_cons_zero]
          · simp only [g', and_self, ↓reduceIte]
            have htake : (s.history ++ [Occurrence.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))]).take (s.history.length + 1) =
                s.history ++ [Occurrence.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))] := by
              rw [List.take_of_length_le (by simp)]
            rw [htake, histTrace_append]
            have htr1 : histTrace s.history = s.trace := rfl
            rw [htr1]
            simp only [histTrace, List.filterMap_cons, List.filterMap_nil, Occurrence.event?]
            rw [trace_arrivals_append_one, hi.arrivalsExact r p, harrOld]
            simp [gBumpGrid, SiteEvent.emission, Event.bump?]
        · have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases hrp : r' = r ∧ p' = p
            · rcases hrp with ⟨rfl, rfl⟩
              have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
              simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', hrp] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          simp only [g', h, ↓reduceIte]
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        have hnot : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
        simp only [g', hnot, ↓reduceIte]
        refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        have hnotq : ¬ (r' = r ∧ q = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
        simp only [hnotq, ↓reduceIte]
        refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
        by_cases h : r' = r ∧ q = p
        · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
        · simpa [h] using hq1
      · intro r' p' ch' hge
        have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
          · exact Or.inl h1
          · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
            by_cases h : dst = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x q k m hx hacc hm hk
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
          · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x q k m hx hacc hm
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          exact hi.atomicAccessOnly u x q k m hx hacc hm
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x r' ch' k m hx hacc hw
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx
          obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
          refine ⟨?_, hu⟩
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hge
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro u x q hx hacc
        by_cases hlt : u < s.history.length
        · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
        · have hu : u = s.history.length := by
            have hle := (List.getElem?_eq_some_iff.mp hx).1

            simp only [List.length_append, List.length_singleton] at hle; omega
          subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx; simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hacc
          fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
      · intro x hx a' t'
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.noInitiate x hx a' t'
        · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gBumpGrid, SiteEvent.emission]
    · -- 16*ch + 15 -> 16*ch + 16: gWaitGrid r ((2*ch + 2) * P) — PIGEONHOLE PHASE 2!
      obtain ⟨mem', pend', v, hf, hmEq⟩ := fireGroup_singleton_eq hfire
      cases hf with
      | wait _ _ _ _ _ old hread henabled =>
        have hcntGe : (2 * ch.val + 2) * P ≤ Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r) := by
          have hr1 : s.toMachine.count? (scaledLaunch P hP twoChunks w).initialCount (gridBar r) =
              some (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)) := by
            fin_cases r <;> rfl
          have holdEq : old = Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r) :=
            Option.some.inj (hread.symm.trans hr1)
          rw [← holdEq]; exact henabled
        have hallArr : ∀ q : Fin P, 16 * ch.val + 14 ≤ g.stage r q := by
          by_cases hex : ∃ q0 : Fin P, 16 * ch.val + 16 ≤ g.stage r q0
          · exact hi.phase2Mono r ch hex
          · push Not at hex
            have hle : ∀ q ∈ List.finRange P, arrCount (g.stage r q) ≤ 2 * ch.val + 2 := fun q _ =>
              (arrCount_le_of_le (g.stage r q) ch.val).2 (by have := hex q; omega)
            have hsumGe : (2 * ch.val + 2) * (List.finRange P).length ≤
                ((List.finRange P).map (fun q => arrCount (g.stage r q))).sum := by
              rw [List.length_finRange, ← hi.gridCounterEq r]; exact hcntGe
            have hallEq := all_eq_of_list_sum_ge_mul (List.finRange P) (fun q => arrCount (g.stage r q)) (2 * ch.val + 2) hle hsumGe
            intro q
            have hqEq := hallEq q (List.mem_finRange q)
            exact ((arrCount_ge_iff (g.stage r q) ch).2).mp (Nat.le_of_eq hqEq.symm)
        have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ((gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p))], pending := s.pending } : Machine).trace =
            s.trace ++ [(cta r p, ((gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p)).event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gWaitGemmS, gBumpGrid, gWaitGrid, gStoreTopkS, gPollTopkS]
        let g' : ScaledGhost P twoChunks :=
          { g with
            stage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 16 else g.stage r' p'
            iWait2 := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then s.history.length else g.iWait2 r' p' ch' }
        have harrEq : arrCount (16 * ch.val + 16) = arrCount (g.stage r p) := by
          rw [hstEq]; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [arrCount, h0]
        refine ⟨g', ?_⟩
        rw [hmEq]; constructor
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            exact ⟨by simp only [g', and_self, ↓reduceIte, finalStage]; omega,
                   fun _ => by simp only [g', and_self, ↓reduceIte]; rcases hch01 with h0 | ⟨_, h0⟩ <;> omega⟩
          · simpa [g', h] using hi.stageValid r' p'
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            simp only [g', and_self, ↓reduceIte, Function.update_self]
            rcases hch01 with h0 | ⟨htwo, h1⟩
            · have hchEq : ch = ch0 twoChunks := Fin.ext h0; subst hchEq; simp [expectedCursor, Next.cursor, ch0]
            · subst htwo; have hchEq : ch = ch1 := Fin.ext h1; subst hchEq; simp [expectedCursor, Next.cursor, ch1]
          · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
            simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcEq r' p'
        · intro a ha; by_cases h : a = cta r p
          · exact ⟨r, p, h⟩
          · simp only [Function.update_of_ne h] at ha; exact hi.pcDom a ha
        · exact hi.pendingNil
        · intro r' p'; by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
            refine ⟨fun h0 => by simp only [g', and_self, ↓reduceIte] at h0; omega, fun _ _ => ?_⟩
            have hvc : viewChunk (16 * ch.val + 16) = viewChunk (g.stage r p) := by
              rw [hstEq]; unfold viewChunk; rcases hch01 with h0 | ⟨_, h0⟩ <;> simp [h0]
            simp only [g', and_self, ↓reduceIte, hvc]
            exact (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
          · simp only [g', h, ↓reduceIte]; exact hi.viewInv r' p'
        · exact hi.gemmDoneConst
        · exact hi.gemmConst
        · intro r' p' ch' hge; apply hi.reduceVal r' p' ch'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · intro r' ch'; rw [hi.topkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0
            have hiff : 16 * ch'.val + 8 ≤ 16 * ch.val + 16 ↔ 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by rw [hstEq]; omega
            simp [g', hiff]
          · simp [g', h]
        · intro r' p' ch' hge; apply hi.outVal r' p' ch'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
          · simpa [g', h] using hge
        · exact hi.frameUnwritten
        · intro r'
          rw [htr, counter_value_append_one]
          simp only [gWaitGrid, SiteEvent.emission, Event.bump?, hi.gridCounterEq r']
          apply finRange_sum_congr; intro q
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro r' p'
          rw [htr, trace_arrivals_append_one]
          simp only [gWaitGrid, SiteEvent.emission, Event.bump?, hi.arrivalsExact r' p', Option.map_none, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simpa [g'] using harrEq.symm
          · simp [g', h]
        · intro x hx ae b hae hb r' hbc
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.gridBumps x hx ae b hae hb r' hbc
          · rw [List.mem_singleton.mp hx] at hae; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission] at hae
            subst hae; simp [Event.bump?] at hb
        · intro r' ch' ⟨q, hq⟩ q'
          have hqOld : 16 * ch'.val + 6 ≤ g.stage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
            · simpa [g', h] using hq
          have hold := hi.phase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hold
        · intro r' ch' ⟨q, hq⟩ q'
          by_cases hrc : r' = r ∧ ch' = ch
          · rcases hrc with ⟨rfl, rfl⟩
            have hold := hallArr q'
            by_cases hq' : q' = p
            · subst hq'; simp [g']
            · simp [g', hq']; omega
          · have hqOld : 16 * ch'.val + 16 ≤ g.stage r' q := by
              by_cases h : r' = r ∧ q = p
              · rcases h with ⟨rfl, rfl⟩
                have hne : ch'.val ≠ ch.val := fun hv => hrc ⟨rfl, Fin.ext hv⟩
                simp only [g', and_self, ↓reduceIte] at hq; omega
              · simpa [g', h] using hq
            have hold := hi.phase2Mono r' ch' ⟨q, hqOld⟩ q'
            by_cases h : r' = r ∧ q' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hold
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 3 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨hlt, hget⟩ := hi.redWit r' p' ch' hge'
          exact ⟨by simp [g']; omega, by rw [list_getElem?_append_left_of_lt hlt]; exact hget⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 4 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr1Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 6 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' ch' hge'
          refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
          obtain ⟨hq1, hq2, hq3⟩ := h4 q
          refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using hq1
        · intro r' ch' hge
          have hge' : 16 * ch'.val + 8 ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3⟩ := hi.storeTopkWit r' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro r' peer ch' hge
          have hge' : (if peer.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.stage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.pollTopkWit r' peer ch' hge'
          refine ⟨?_, h2, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h3]; exact h4⟩
          by_cases h : peer = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
          · simpa [g', h] using h1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 14 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          obtain ⟨h1, h2, h3, h4⟩ := hi.arr2Wit r' p' ch' hge'
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3,
            by rw [histTrace_take_append]; exact h4; (try simp only [g']); omega⟩
        · intro r' p' ch' hge
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
            have ha2 := hi.arr2Wit r p ch (by omega)
            refine ⟨by simp [g', ha2.2.1], by simp [g'], ?_, fun q => ?_⟩
            · simp only [g', and_self, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _),
                Nat.sub_self, List.getElem?_cons_zero]
            · have hq14 := hallArr q
              have haq := hi.arr2Wit r q ch hq14
              simp only [g', and_self, ↓reduceIte]
              refine ⟨?_, haq.2.1, ?_⟩
              · by_cases hqp : q = p
                · subst hqp; simp
                · simp [hqp]; omega
              · rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
                change 2 * ch.val + 2 ≤ Trace.arrivals s.trace (cta r q) (gridBar r)
                rw [hi.arrivalsExact r q]
                exact ((arrCount_ge_iff (g.stage r q) ch).2).mpr hq14
          · have hge' : 16 * ch'.val + 16 ≤ g.stage r' p' := by
              by_cases hrp : r' = r ∧ p' = p
              · rcases hrp with ⟨rfl, rfl⟩
                have hne : ch'.val ≠ ch.val := fun hv => h ⟨rfl, rfl, Fin.ext hv⟩
                simp only [g', and_self, ↓reduceIte] at hge; omega
              · simpa [g', hrp] using hge
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' ch' hge'
            simp only [g', h, ↓reduceIte]
            refine ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3, fun q => ?_⟩
            obtain ⟨hq1, hq2, hq3⟩ := h4 q
            refine ⟨?_, hq2, by rw [histTrace_take_append]; exact hq3; (try simp only [g']); omega⟩
            by_cases hrq : r' = r ∧ q = p
            · rcases hrq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
            · simpa [hrq] using hq1
        · intro r' p' ch' hge
          have hge' : 16 * ch'.val + 17 ≤ g.stage r' p' := by
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte] at hge; omega
            · simpa [g', h] using hge
          have hnot : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := by rintro ⟨rfl, rfl, rfl⟩; omega
          obtain ⟨h1, h2, h3⟩ := hi.allredWit r' p' ch' hge'
          simp only [g', hnot, ↓reduceIte]
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_append_left_of_lt h2]; exact h3⟩
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainReadOnly u x q k m hx hacc hm hk with h1 | ⟨dst, p', ch', src, hge, hu, hq⟩
            · exact Or.inl h1
            · refine Or.inr ⟨dst, p', ch', src, ?_, hu, hq⟩
              by_cases h : dst = r ∧ p' = p
              · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x q k m hx hacc hm hk
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            rcases hi.plainWriteOnly u x q k m hx hacc hm hk with ⟨r', p', ch', hge, hu, hq⟩ | ⟨r', p', ch', hge, hu, hq⟩
            · refine Or.inl ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
            · refine Or.inr ⟨r', p', ch', ?_, hu, hq⟩
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; omega
              · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x q k m hx hacc hm
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            exact hi.atomicAccessOnly u x q k m hx hacc hm
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x r' ch' k m hx hacc hw
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx
            obtain ⟨hge, hu⟩ := hi.topkWriteOnly u x r' ch' k m hx hacc hw
            refine ⟨?_, hu⟩
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
            · simpa [g', h] using hge
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro u x q hx hacc
          by_cases hlt : u < s.history.length
          · rw [list_getElem?_append_left_of_lt hlt] at hx; exact hi.noPlainUpdate u x q hx hacc
          · have hu : u = s.history.length := by
              have hle := (List.getElem?_eq_some_iff.mp hx).1

              simp only [List.length_append, List.length_singleton] at hle; omega
            subst hu; simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
            subst hx; simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses] at hacc
            fin_cases r <;> simp [gridBar, Bump.accesses] at hacc
        · intro x hx a' t'
          rcases List.mem_append.mp hx with hx | hx
          · exact hi.noInitiate x hx a' t'
          · rw [List.mem_singleton.mp hx]; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission]
  | @deliver pre post o b old hmem _ _ _ _ _ _ =>
    simp [hi.pendingNil] at hmem

private theorem scaledInv_of_run {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init)
    {sched : Schedule} {f : Config (ScaledPC twoChunks)}
    (run : Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) sched f) :
    ∃ g, ScaledInv P hP twoChunks w inp init f g := by
  have go : ∀ {s t : Config (ScaledPC twoChunks)} {sc : Schedule},
      Run (scaledLaunch P hP twoChunks w) s sc t →
      (∃ g, ScaledInv P hP twoChunks w inp init s g) →
      ∃ g', ScaledInv P hP twoChunks w inp init t g' := by
    intro s t sc hrun
    induction hrun with
    | nil _ => exact id
    | cons hst _ ih =>
      rintro ⟨g, hi⟩
      exact ih (scaledInv_step hi hst)
  exact go run ⟨initScaledGhost P twoChunks, scaledInv_init hP twoChunks w hv⟩

/-! ### Section 5: Headline theorems — `DRF`, `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` -/

private theorem hb_po {Q : Type} {l : Launch Q} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hlt : i < j)
    (hxp : x.program? = some a) (hyp : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hxp, hyp⟩⟩

private theorem roundArrivals_eq {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    (n : Nat) (r : Fin 2) (who : Agent) :
    ((s.history.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)) =
    Trace.arrivals (histTrace (s.history.take n)) who (gridBar r) := by
  unfold Trace.arrivals histTrace
  apply List.countP_congr
  intro ae hae
  obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
  simp only [decide_eq_true_eq]
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨h1, by rw [h2]; rfl⟩
  · rintro ⟨h1, h2⟩
    cases hb : ae.2.bump? with
    | none => simp [hb] at h2
    | some b =>
      simp only [hb, Option.map_some, Option.some.injEq] at h2
      obtain ⟨_, _, hae2⟩ := hi.gridBumps x (List.mem_of_mem_take hx) ae b hxe hb r h2
      exact ⟨h1, by rw [← hb, hae2]; rfl⟩

/-- Parametric phase-`(2*ch+1)` single-counter `RoundEdge` on `gridBar r` across all `P` CTAs
for any launch `l` sharing `.global` reachability, `gridRoster P`, and zero initial barrier count. -/
private theorem hb_round1 {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    (hreach : l.reach = .global)
    (hroster : ∀ r : Fin 2, l.roster (gridBar r) = some (gridRoster P r))
    (hinit : ∀ r : Fin 2, l.initialCount (gridBar r) = 0)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) (addr : Addr)
    (h6 : 16 * ch.val + 6 ≤ g.stage r ⟨0, hP⟩) :
    HB l s.history addr (g.iArr1 r p ch) (g.iWait1 r ⟨0, hP⟩ ch) := by
  obtain ⟨_, hltW, hgetW, hall⟩ := hi.wait1Wit r ⟨0, hP⟩ ch h6
  obtain ⟨hp4, hltAW, _⟩ := hall p
  obtain ⟨_, _, hgetA, harr1⟩ := hi.arr1Wit r p ch hp4
  refine .single ⟨_, _, hgetA, hgetW, hltAW, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, cta r p, cta r ⟨0, hP⟩, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster P r, 2 * ch.val + 1,
    by fin_cases r <;> trivial,
    hroster r,
    gridRoster_nodup P r,
    cta_mem_gridRoster r p,
    cta_mem_gridRoster r ⟨0, hP⟩,
    hinit r,
    by omega, hltAW,
    by rw [hgetA]; rfl,
    by rw [hgetW, gridRoster_length]; rfl,
    ?_, ?_, by rw [hreach]; exact ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae b hb hbc
    obtain ⟨q, hqa, hqb⟩ := hi.gridBumps x (List.mem_of_mem_take hx) ae b hae hb r hbc
    exact ⟨hqa ▸ cta_mem_gridRoster r q, hqb⟩
  · dsimp only
    refine ⟨by rw [roundArrivals_eq hi]; exact harr1, fun who hwho => ?_⟩
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp hwho
    rw [roundArrivals_eq hi]
    exact (hall q).2.2

/-- Parametric phase-`(2*ch+2)` single-counter `RoundEdge` on `gridBar dst` across all `P` CTAs
for any launch `l` sharing `.global` reachability, `gridRoster P`, and zero initial barrier count. -/
private theorem hb_round2 {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    (hreach : l.reach = .global)
    (hroster : ∀ r : Fin 2, l.roster (gridBar r) = some (gridRoster P r))
    (hinit : ∀ r : Fin 2, l.initialCount (gridBar r) = 0)
    (dst : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) (addr : Addr)
    (h16 : 16 * ch.val + 16 ≤ g.stage dst p) :
    HB l s.history addr (g.iArr2 dst ⟨0, hP⟩ ch) (g.iWait2 dst p ch) := by
  obtain ⟨_, hltW, hgetW, hall⟩ := hi.wait2Wit dst p ch h16
  obtain ⟨h0_14, hltAW, _⟩ := hall ⟨0, hP⟩
  obtain ⟨_, _, hgetA, harr2⟩ := hi.arr2Wit dst ⟨0, hP⟩ ch h0_14
  refine .single ⟨_, _, hgetA, hgetW, hltAW, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar dst, cta dst ⟨0, hP⟩, cta dst p, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster P dst, 2 * ch.val + 2,
    by fin_cases dst <;> trivial,
    hroster dst,
    gridRoster_nodup P dst,
    cta_mem_gridRoster dst ⟨0, hP⟩,
    cta_mem_gridRoster dst p,
    hinit dst,
    by omega, hltAW,
    by rw [hgetA]; rfl,
    by rw [hgetW, gridRoster_length]; rfl,
    ?_, ?_, by rw [hreach]; exact ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae b hb hbc
    obtain ⟨q, hqa, hqb⟩ := hi.gridBumps x (List.mem_of_mem_take hx) ae b hae hb dst hbc
    exact ⟨hqa ▸ cta_mem_gridRoster dst q, hqb⟩
  · dsimp only
    refine ⟨by rw [roundArrivals_eq hi]; exact harr2, fun who hwho => ?_⟩
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp hwho
    rw [roundArrivals_eq hi]
    exact (hall q).2.2

/-- Cross-rank `SyncEdge` on `topkDoneCell src ch` (`.sys .release` → `.sys .acquire`). -/
private theorem hb_sync_topk {Q : Type} {l : Launch Q}
    {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    (hreach : l.reach = .global)
    (dst src : Fin 2) (ch : Fin (chunkCount twoChunks)) (addr : Addr)
    (hpoll : (if src.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ g.stage dst ⟨0, hP⟩) :
    HB l s.history addr (g.iStoreTopk src ch) (g.iPollTopk dst src ch) := by
  obtain ⟨hsrc8, hltSP, _, hgetP⟩ := hi.pollTopkWit dst src ch hpoll
  obtain ⟨_, _, hgetS⟩ := hi.storeTopkWit src ch hsrc8
  refine .single ⟨_, _, hgetS, hgetP, hltSP, Or.inr (Or.inr (Or.inr (Or.inl ?_)))⟩
  refine ⟨(cta src ⟨0, hP⟩, ((gStoreTopkS src ch.val).head.emission (cta src ⟨0, hP⟩)).event),
          (cta dst ⟨0, hP⟩, ((gPollTopkS src ch.val).head.emission (cta dst ⟨0, hP⟩)).event),
          .word (topkDoneCell src.val ch.val), .atomic .sys .release, rfl, rfl,
          by simp [gStoreTopkS, SiteEvent.emission, Event.releaseOf?, AccessKind.writes],
          ⟨hltSP, ?_, by simp [Counter.IsBarrier]⟩, ?_⟩
  · intro u z hu1 hu2 huz ak m hacc hwr
    have ⟨_, huEq⟩ := hi.topkWriteOnly u z src ch ak m huz hacc hwr
    omega
  · refine ⟨.word (topkDoneCell src.val ch.val), .atomic .sys .release, .atomic .sys .acquire,
      by simp [gStoreTopkS, SiteEvent.emission, Event.releaseOf?, AccessKind.writes],
      by simp [gPollTopkS, SiteEvent.emission, Event.acquireOf?], ?_⟩
    rw [hreach]
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]

/-- Zero-`CountingEdge` data-race freedom for any launch `l` sharing `.global` reachability,
`gridRoster P`, and zero initial barrier counts on every reachable history of
`scaledLaunch P hP twoChunks w`. -/
theorem scaled_not_dataRace_for {Q : Type} {l : Launch Q}
    (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init)
    (hreach : l.reach = .global)
    (hroster : ∀ r : Fin 2, l.roster (gridBar r) = some (gridRoster P r))
    (hinit : ∀ r : Fin 2, l.initialCount (gridBar r) = 0)
    {sched : Schedule} {f : Config (ScaledPC twoChunks)}
    (run : Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) sched f) :
    ¬ DataRace l f.history := by
  obtain ⟨g, hi⟩ := scaledInv_of_run hv run
  intro hRace
  rcases hRace with ⟨i, j, x, y, p, kx, ky, mx, my, hij, hxi, hyj, hax, hay, hconf, hna, hnhb⟩
  -- Non-atomic conflict means at least one of mx, my is .plain; show both must be .plain on the same addr
  have hplainBoth : mx = .plain ∧ my = .plain := by
    by_cases hmx : mx = .plain
    · by_cases hmy : my = .plain
      · exact ⟨hmx, hmy⟩
      · exfalso
        have hat := hi.atomicAccessOnly j y p ky my hyj hay hmy
        cases kx with
        | load =>
          rcases hi.plainReadOnly i x p .load mx hxi hax hmx rfl with ⟨r, k', c, rfl⟩ | ⟨dst, p', ch, src, _, _, rfl⟩
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [gemmCell, gemmDoneCell, topkDoneCell] at h
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [reduceCell, gemmDoneCell, topkDoneCell] at h
        | store =>
          rcases hi.plainWriteOnly i x p .store mx hxi hax hmx rfl with ⟨r, p', ch, _, _, rfl⟩ | ⟨r, p', ch, _, _, rfl⟩
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [reduceCell, gemmDoneCell, topkDoneCell] at h
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [outCell, gemmDoneCell, topkDoneCell] at h
        | update => exact hi.noPlainUpdate i x p hxi (hmx ▸ hax)
    · by_cases hmy : my = .plain
      · exfalso
        have hat := hi.atomicAccessOnly i x p kx mx hxi hax hmx
        cases ky with
        | load =>
          rcases hi.plainReadOnly j y p .load my hyj hay hmy rfl with ⟨r, k', c, rfl⟩ | ⟨dst, p', ch, src, _, _, rfl⟩
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [gemmCell, gemmDoneCell, topkDoneCell] at h
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [reduceCell, gemmDoneCell, topkDoneCell] at h
        | store =>
          rcases hi.plainWriteOnly j y p .store my hyj hay hmy rfl with ⟨r, p', ch, _, _, rfl⟩ | ⟨r, p', ch, _, _, rfl⟩
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [reduceCell, gemmDoneCell, topkDoneCell] at h
          · rcases hat with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> simp [outCell, gemmDoneCell, topkDoneCell] at h
        | update => exact hi.noPlainUpdate j y p hyj (hmy ▸ hay)
      · exfalso
        rcases hi.atomicAccessOnly i x p kx mx hxi hax hmx with ⟨rfl, r1, ch1, rfl⟩ | ⟨⟨ox, rfl⟩, r1, ch1, rfl⟩
        · rcases hi.atomicAccessOnly j y _ ky my hyj hay hmy with ⟨rfl, _, _, _⟩ | ⟨_, _, _, h⟩
          · simp [AccessKind.writes] at hconf
          · simp [gemmDoneCell, topkDoneCell] at h
        · rcases hi.atomicAccessOnly j y _ ky my hyj hay hmy with ⟨_, _, _, h⟩ | ⟨⟨oy, rfl⟩, _, _, _⟩
          · simp [gemmDoneCell, topkDoneCell] at h
          · exact hna ⟨by simp [Scope.covers], by simp [Scope.covers]⟩
  rcases hplainBoth with ⟨rfl, rfl⟩
  cases kx with
  | update => exact hi.noPlainUpdate i x p hxi hax
  | load =>
    cases ky with
    | load => simp [AccessKind.writes] at hconf
    | update => exact hi.noPlainUpdate j y _ hyj hay
    | store =>
      -- i is plain load, j is plain store, i < j
      rcases hi.plainWriteOnly j y p .store .plain hyj hay rfl rfl with
        ⟨r, p', ch, hgeR, rfl, rfl⟩ | ⟨r, p', ch, hgeO, rfl, rfl⟩
      · -- j writes reduceCell r (ch*P+p'), so i must read reduceCell r (ch*P+p') at iAllred dst p' ch
        rcases hi.plainReadOnly i x _ .load .plain hxi hax rfl rfl with
          ⟨_, _, _, heq⟩ | ⟨dst, p'', ch', src, hgeA, rfl, heq⟩
        · simp [reduceCell, gemmCell, outCell] at heq
        · simp only [reduceCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
          have hrEq : src = r := Fin.ext heq.1.symm
          obtain ⟨hchEq, hpEq⟩ := colOf_inj heq.2.symm
          subst src; subst ch'; subst p''
          have hw2 := hi.wait2Wit dst p' ch (by omega)
          have h0_14 := (hw2.2.2.2 ⟨0, hP⟩).1
          have ha2 := hi.arr2Wit dst ⟨0, hP⟩ ch h0_14
          have hpl := hi.pollTopkWit dst r ch (by fin_cases r <;> simp <;> omega)
          have hst := hi.storeTopkWit r ch hpl.1
          have hw1 := hi.wait1Wit r ⟨0, hP⟩ ch (by omega)
          have ha1 := hi.arr1Wit r p' ch (hw1.2.2.2 p').1
          have hallred := hi.allredWit dst p' ch hgeA
          have h1 := ha2.1 rfl r
          have h2 := (hw2.2.2.2 ⟨0, hP⟩).2.1
          have h3 := (hw1.2.2.2 p').2.1
          omega
      · rcases hi.plainReadOnly i x _ .load .plain hxi hax rfl rfl with
          ⟨_, _, _, heq⟩ | ⟨_, _, _, _, _, _, heq⟩ <;> simp [reduceCell, gemmCell, outCell] at heq
  | store =>
    rcases hi.plainWriteOnly i x p .store .plain hxi hax rfl rfl with
      ⟨r, p', ch, hgeR, rfl, rfl⟩ | ⟨r, p', ch, hgeO, rfl, rfl⟩
    · cases ky with
      | update => exact hi.noPlainUpdate j y _ hyj hay
      | store =>
        rcases hi.plainWriteOnly j y _ .store .plain hyj hay rfl rfl with
          ⟨r2, p2, ch2, _, rfl, heq⟩ | ⟨_, _, _, _, _, heq⟩
        · simp only [reduceCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
          have hrEq : r2 = r := Fin.ext heq.1.symm
          obtain ⟨hchEq, hpEq⟩ := colOf_inj heq.2.symm
          subst r2; subst ch2; subst p2; omega
        · simp [reduceCell, gemmCell, outCell] at heq
      | load =>
        rcases hi.plainReadOnly j y _ .load .plain hyj hay rfl rfl with
          ⟨_, _, _, heq⟩ | ⟨dst, p'', ch', src, hgeA, rfl, heq⟩
        · simp [reduceCell, gemmCell, outCell] at heq
        · simp only [reduceCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
          have hrEq : src = r := Fin.ext heq.1.symm
          obtain ⟨hchEq, hpEq⟩ := colOf_inj heq.2.symm
          subst src; subst ch'; subst p''
          have hw2 := hi.wait2Wit dst p' ch (by omega)
          have h0_14 := (hw2.2.2.2 ⟨0, hP⟩).1
          have ha2 := hi.arr2Wit dst ⟨0, hP⟩ ch h0_14
          have hpl := hi.pollTopkWit dst r ch (by fin_cases r <;> simp <;> omega)
          have hst := hi.storeTopkWit r ch hpl.1
          have hw1 := hi.wait1Wit r ⟨0, hP⟩ ch (by omega)
          have ha1 := hi.arr1Wit r p' ch (hw1.2.2.2 p').1
          have hred := hi.redWit r p' ch (by omega)
          have hallred := hi.allredWit dst p' ch hgeA
          have e1 := hb_po (l := l) (p := reduceCell r.val (ch.val * P + p'.val))
            hred.2 ha1.2.2.1 ha1.1 rfl rfl
          have e2 := hb_round1 (l := l) hi hreach hroster hinit r p' ch (reduceCell r.val (ch.val * P + p'.val)) (by omega)
          have e3 := hb_po (l := l) (p := reduceCell r.val (ch.val * P + p'.val))
            hw1.2.2.1 hst.2.2 hst.1 rfl rfl
          have e4 := hb_sync_topk (l := l) hi hreach dst r ch (reduceCell r.val (ch.val * P + p'.val)) (by fin_cases r <;> simp <;> omega)
          have e5 := hb_po (l := l) (p := reduceCell r.val (ch.val * P + p'.val))
            hpl.2.2.2 ha2.2.2.1 (ha2.1 rfl r) rfl rfl
          have e6 := hb_round2 (l := l) hi hreach hroster hinit dst p' ch (reduceCell r.val (ch.val * P + p'.val)) (by omega)
          have e7 := hb_po (l := l) (p := reduceCell r.val (ch.val * P + p'.val))
            hw2.2.2.1 hallred.2.2 hallred.1 rfl rfl
          exact hnhb (e1.trans (e2.trans (e3.trans (e4.trans (e5.trans (e6.trans e7))))))
    · cases ky with
      | update => exact hi.noPlainUpdate j y _ hyj hay
      | load =>
        rcases hi.plainReadOnly j y _ .load .plain hyj hay rfl rfl with
          ⟨_, _, _, heq⟩ | ⟨_, _, _, _, _, _, heq⟩ <;> simp [reduceCell, gemmCell, outCell] at heq
      | store =>
        rcases hi.plainWriteOnly j y _ .store .plain hyj hay rfl rfl with
          ⟨_, _, _, _, _, heq⟩ | ⟨r2, p2, ch2, _, rfl, heq⟩
        · simp [reduceCell, gemmCell, outCell] at heq
        · simp only [outCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at heq
          have hrEq : r2 = r := Fin.ext heq.1.symm
          obtain ⟨hchEq, hpEq⟩ := colOf_inj heq.2.symm
          subst r2; subst ch2; subst p2; omega

/-- Zero-`CountingEdge` data-race freedom for `scaledLaunch P hP twoChunks w` across all `P ≥ 1`
and `N_CHUNKS ∈ {1, 2}`. -/
theorem scaled_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    DRF (scaledLaunch P hP twoChunks w) init :=
  fun _ _ run => scaled_not_dataRace_for P hP twoChunks w hv rfl
    (gridRoster_gridBar P hP twoChunks w) (fun r => by fin_cases r <;> rfl) run

/-- Helper: every ready CTA `(r, p)` at a reachable state has an enabled segment step (never faults). -/
private theorem scaled_ready_run_some {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} (hpc : s.pc (cta r p) = some (.ready pc)) :
    ∃ σ', (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).run s.mem = some σ' := by
  have hpcEq := (hi.pcEq r p).symm.trans hpc
  have hstV := hi.stageValid r p
  have hle := hstV.1; have hnp := hstV.2
  have hready :
      (g.stage r p = 0 ∧ pc = .start) ∨
      (∃ ch : Fin (chunkCount twoChunks),
        (g.stage r p = 16 * ch.val + 2 ∧ pc = .inChunk ch .localReduce) ∨
        (g.stage r p = 16 * ch.val + 16 ∧ pc = .inChunk ch .allreduce) ∨
        (activePC p pc = Bool.true ∧ (∀ c, pc ≠ .inChunk c .localReduce ∧ pc ≠ .inChunk c .allreduce) ∧
         (∃ st, pc = .inChunk ch st) ∧
         1 ≤ g.stage r p ∧ g.stage r p < finalStage twoChunks ∧ viewChunk (g.stage r p) = ch.val)) := by
    cases twoChunks
    ·
      simp [finalStage, chunkCount] at hle
      match hs : g.stage r p with
      | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
      | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
      | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inl ⟨rfl, rfl⟩⟩
      | 16 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
      | 4 | 6 | 14 =>
        rw [hs] at hpcEq; cases hpcEq
        exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr ⟨rfl, fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
      | 8 | 10 | 12 =>
        have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
        rw [hs] at hpcEq; cases hpcEq
        exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr ⟨by simp [activePC, hp0], fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
      | n + 18 => omega
    ·
      simp [finalStage, chunkCount] at hle
      match hs : g.stage r p with
      | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
      | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 | 33 =>
        rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
      | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inl ⟨rfl, rfl⟩⟩
      | 16 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
      | 18 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inl ⟨rfl, rfl⟩⟩
      | 32 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
      | 4 | 6 | 14 =>
        rw [hs] at hpcEq; cases hpcEq
        exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr ⟨rfl, fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
      | 8 | 10 | 12 =>
        have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
        rw [hs] at hpcEq; cases hpcEq
        exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr ⟨by simp [activePC, hp0], fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
      | 20 | 22 | 30 =>
        rw [hs] at hpcEq; cases hpcEq
        exact Or.inr ⟨ch1, Or.inr (Or.inr ⟨rfl, fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch1]⟩)⟩
      | 24 | 26 | 28 =>
        have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
        rw [hs] at hpcEq; cases hpcEq
        exact Or.inr ⟨ch1, Or.inr (Or.inr ⟨by simp [activePC, hp0], fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch1]⟩)⟩
      | n + 34 => omega
  have hreadyStep : ∃ t, step (scaledLaunch P hP twoChunks w) s (.agent (cta r p)) t := by
    have hnoInf : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_noInitiate hi.noInitiate
    have howner : (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).agent = cta r p := by
      rw [scaledLaunch_program_cta]; rfl
    rcases hready with ⟨h0, rfl⟩ | ⟨ch, ⟨hstEq, rfl⟩ | ⟨hstEq, rfl⟩ | ⟨hact, hpure, hpcCh, hge1, hltF, hvc⟩⟩
    · obtain ⟨σ', hrun, hreads, hwrites, _⟩ :=
        scaled_cut_segment_pure (hP := hP) (w := w) (pc := .start) rfl ((hi.viewInv r p).1 h0) (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩)
      exact ⟨_, step.segment hpc rfl howner (fun q hq => by simp [hreads, hwrites] at hq) hrun⟩
    · have hchLt := ch.isLt
      have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
        have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        have hvc : viewChunk (g.stage r p) = ch.val := by
          rw [hstEq]; have := chunk_lt_two ch; unfold viewChunk; split_ifs <;> omega
        rwa [hvc] at h
      obtain ⟨σ', hrun, hreads, hwrites, _⟩ := scaled_cut_segment_localReduce (w := w) hcv
        (hi.gemmConst r 0 (colOf P twoChunks ch p)) (hi.gemmConst r 1 (colOf P twoChunks ch p))
      refine ⟨_, step.segment hpc rfl howner (fun q hq => ⟨?_, hnoInf q⟩) hrun⟩
      simp only [hreads, hwrites, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with (rfl | rfl) | rfl
      · simp [scaledLaunch, AccessibleAt, Accessible, cta, gemmCell, Agent.rankOf]
      · simp [scaledLaunch, AccessibleAt, Accessible, cta, gemmCell, Agent.rankOf]
      · simp [scaledLaunch, AccessibleAt, Accessible, cta, reduceCell, Agent.rankOf]
    · have hchLt := ch.isLt
      have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
        have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        have hvc : viewChunk (g.stage r p) = ch.val := by
          rw [hstEq]; have := chunk_lt_two ch; unfold viewChunk; split_ifs <;> omega
        rwa [hvc] at h
      obtain ⟨σ', hrun, hreads, hwrites, _⟩ := scaled_cut_segment_allreduce (w := w) hcv
        (reduce_ready_at_allreduce hi r p ch (by omega) 0).2 (reduce_ready_at_allreduce hi r p ch (by omega) 1).2
      refine ⟨_, step.segment hpc rfl howner (fun q hq => ⟨?_, hnoInf q⟩) hrun⟩
      simp only [hreads, hwrites, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with (rfl | rfl) | rfl
      · simp [scaledLaunch, AccessibleAt, Accessible, cta, reduceCell, isSymm]
      · simp [scaledLaunch, AccessibleAt, Accessible, cta, reduceCell, isSymm]
      · simp [scaledLaunch, AccessibleAt, Accessible, cta, outCell, Agent.rankOf]
    · have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
        have h := (hi.viewInv r p).2 hge1 hltF; rwa [hvc] at h
      rcases hpcCh with ⟨st, rfl⟩
      obtain ⟨σ', hrun, hreads, hwrites, _⟩ := scaled_cut_segment_pure (hP := hP) (w := w) hact hcv hpure
      exact ⟨_, step.segment hpc rfl howner (fun q hq => by simp [hreads, hwrites] at hq) hrun⟩
  obtain ⟨t, hst⟩ := hreadyStep
  cases hst with
  | segment hpc' hcode _ _ hrun =>
    rw [hpc] at hpc'; cases hpc'; subst hcode; exact ⟨_, hrun⟩
  | fire hpc' _ _ => rw [hpc] at hpc'; cases hpc'

/-- Helper: every ready CTA `(r, p)` at a reachable state has an enabled `step`. -/
private theorem scaled_ready_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} (hpc : s.pc (cta r p) = some (.ready pc)) :
    ∃ t, step (scaledLaunch P hP twoChunks w) s (.agent (cta r p)) t := by
  have hnoInf : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_noInitiate hi.noInitiate
  have howner : (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).agent = cta r p := by
    rw [scaledLaunch_program_cta]; rfl
  obtain ⟨σ', hrun⟩ := scaled_ready_run_some hi hpc
  have hpcEq := (hi.pcEq r p).symm.trans hpc
  have hstV := hi.stageValid r p
  have hle := hstV.1; have hnp := hstV.2
  have hacc : ∀ q, q ∈ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads s.mem ∪
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes s.mem →
      AccessibleAt (scaledLaunch P hP twoChunks w).symm (cta r p) q ∧ ¬ InFlight s.trace q := by
    intro q hq
    refine ⟨?_, hnoInf q⟩
    have hcase :
        (g.stage r p = 0 ∧ pc = .start) ∨
        (∃ ch : Fin (chunkCount twoChunks),
          (g.stage r p = 16 * ch.val + 2 ∧ pc = .inChunk ch .localReduce) ∨
          (g.stage r p = 16 * ch.val + 16 ∧ pc = .inChunk ch .allreduce) ∨
          (activePC p pc = Bool.true ∧ (∀ c, pc ≠ .inChunk c .localReduce ∧ pc ≠ .inChunk c .allreduce) ∧
           (∃ st, pc = .inChunk ch st) ∧
           1 ≤ g.stage r p ∧ g.stage r p < finalStage twoChunks ∧ viewChunk (g.stage r p) = ch.val)) := by
      cases twoChunks
      ·
        simp [finalStage, chunkCount] at hle
        match hs : g.stage r p with
        | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
        | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inl ⟨rfl, rfl⟩⟩
        | 16 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
        | 4 | 6 | 14 =>
          rw [hs] at hpcEq; cases hpcEq
          exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr ⟨rfl, fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
        | 8 | 10 | 12 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq
          exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr ⟨by simp [activePC, hp0], fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
        | n + 18 => omega
      ·
        simp [finalStage, chunkCount] at hle
        match hs : g.stage r p with
        | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
        | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 | 33 =>
          rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inl ⟨rfl, rfl⟩⟩
        | 16 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
        | 18 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inl ⟨rfl, rfl⟩⟩
        | 32 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨ch1, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
        | 4 | 6 | 14 =>
          rw [hs] at hpcEq; cases hpcEq
          exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr ⟨rfl, fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
        | 8 | 10 | 12 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).1 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq
          exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr ⟨by simp [activePC, hp0], fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch0]⟩)⟩
        | 20 | 22 | 30 =>
          rw [hs] at hpcEq; cases hpcEq
          exact Or.inr ⟨ch1, Or.inr (Or.inr ⟨rfl, fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch1]⟩)⟩
        | 24 | 26 | 28 =>
          have hp0 : p.val = 0 := by by_contra hne; exact (hnp hne).2 ⟨by omega, by omega⟩
          rw [hs] at hpcEq; cases hpcEq
          exact Or.inr ⟨ch1, Or.inr (Or.inr ⟨by simp [activePC, hp0], fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩, ⟨_, rfl⟩, by omega, by simp [finalStage, chunkCount], by simp [viewChunk, ch1]⟩)⟩
        | n + 34 => omega
    rcases hcase with ⟨h0, rfl⟩ | ⟨ch, ⟨hstEq, rfl⟩ | ⟨hstEq, rfl⟩ | ⟨hact, hpure, hpcCh, hge1, hltF, hvc⟩⟩
    · obtain ⟨_, _, hreads, hwrites, _⟩ :=
        scaled_cut_segment_pure (hP := hP) (w := w) (pc := .start) rfl ((hi.viewInv r p).1 h0) (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩)
      simp [hreads, hwrites] at hq
    · have hchLt := ch.isLt
      have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
        have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        have hvc : viewChunk (g.stage r p) = ch.val := by
          rw [hstEq]; have := chunk_lt_two ch; unfold viewChunk; split_ifs <;> omega
        rwa [hvc] at h
      obtain ⟨_, _, hreads, hwrites, _⟩ := scaled_cut_segment_localReduce (hP := hP) (w := w) hcv
        (hi.gemmConst r 0 (colOf P twoChunks ch p)) (hi.gemmConst r 1 (colOf P twoChunks ch p))
      simp only [hreads, hwrites, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with (rfl | rfl) | rfl <;> simp [scaledLaunch, AccessibleAt, Accessible, cta, gemmCell, reduceCell, Agent.rankOf]
    · have hchLt := ch.isLt
      have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
        have h := (hi.viewInv r p).2 (by omega) (by unfold finalStage; omega)
        have hvc : viewChunk (g.stage r p) = ch.val := by
          rw [hstEq]; have := chunk_lt_two ch; unfold viewChunk; split_ifs <;> omega
        rwa [hvc] at h
      obtain ⟨_, _, hreads, hwrites, _⟩ := scaled_cut_segment_allreduce (hP := hP) (w := w) hcv
        (reduce_ready_at_allreduce hi r p ch (by omega) 0).2 (reduce_ready_at_allreduce hi r p ch (by omega) 1).2
      simp only [hreads, hwrites, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with (rfl | rfl) | rfl <;> simp [scaledLaunch, AccessibleAt, Accessible, cta, reduceCell, outCell, isSymm, Agent.rankOf]
    · have hcv : CoreView P twoChunks r p ch.val (s.mem.view (cta r p)) := by
        have h := (hi.viewInv r p).2 hge1 hltF; rwa [hvc] at h
      rcases hpcCh with ⟨st, rfl⟩
      obtain ⟨_, _, hreads, hwrites, _⟩ := scaled_cut_segment_pure (hP := hP) (w := w) hact hcv hpure
      simp [hreads, hwrites] at hq
  exact ⟨_, step.segment hpc rfl howner hacc hrun⟩

/-- Helper: every waiting emission in `scaledLaunch` is accessible and has no pending fence. -/
private theorem scaled_wait_accessible_and_nofence {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    {r : Fin 2} {p : Fin P} {h : Emission}
    (hform :
      ((∃ ch : Fin (chunkCount twoChunks), h = (gWaitGemmS r ch.val).head.emission (cta r p)) ∨
       h = (gBumpGrid r).head.emission (cta r p) ∨
       (∃ k : Nat, h = (gWaitGrid r (k * P)).head.emission (cta r p))) ∨
      ((∃ ch : Fin (chunkCount twoChunks), h = (gStoreTopkS r ch.val).head.emission (cta r p)) ∨
       (∃ peer : Fin 2, ∃ ch : Fin (chunkCount twoChunks), h = (gPollTopkS peer ch.val).head.emission (cta r p)))) :
    h.actor.within (cta r p) ∧
    h.event.AccessibleBy (scaledLaunch P hP twoChunks w).symm h.actor ∧
    (∀ k q m, (k, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
    ¬ PendingFence s.toMachine h := by
  have hnoInf := not_inFlight_of_noInitiate hi.noInitiate
  have hnoPF : ∀ e, ¬ PendingFence s.toMachine e := by
    intro e hpf
    rcases hpf with ⟨o, ho, _⟩ | hpa
    · simp [hi.pendingNil] at ho
    · simp [PendingArrival, hi.pendingNil] at hpa
  rcases hform with (⟨ch, rfl⟩ | rfl | ⟨k, rfl⟩) | (⟨ch, rfl⟩ | ⟨peer, ch, rfl⟩)
  · refine ⟨by simp [gWaitGemmS, SiteEvent.emission, cta, Agent.within, Agent.cta?],
      by rintro _ _ _ hacc; simp [gWaitGemmS, SiteEvent.emission, Event.accesses] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩; simp [scaledLaunch, AccessibleAt, Accessible, cta, gemmDoneCell, Agent.rankOf, gWaitGemmS, SiteEvent.emission],
      fun _ q _ _ => hnoInf q, hnoPF _⟩
  · refine ⟨by simp [gBumpGrid, SiteEvent.emission, cta, Agent.within, Agent.cta?],
      by simp [gBumpGrid, SiteEvent.emission, Event.AccessibleBy, Event.accesses, Bump.accesses]; fin_cases r <;> simp [gridBar],
      fun _ q _ _ => hnoInf q, hnoPF _⟩
  · refine ⟨by simp [gWaitGrid, SiteEvent.emission, cta, Agent.within, Agent.cta?],
      by simp [gWaitGrid, SiteEvent.emission, Event.AccessibleBy, Event.accesses]; fin_cases r <;> simp [gridBar],
      fun _ q _ _ => hnoInf q, hnoPF _⟩
  · refine ⟨by simp [gStoreTopkS, SiteEvent.emission, cta, Agent.within, Agent.cta?],
      by rintro _ _ _ hacc; simp [gStoreTopkS, SiteEvent.emission, Event.accesses] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩; simp [scaledLaunch, AccessibleAt, Accessible, cta, topkDoneCell, isSymm],
      fun _ q _ _ => hnoInf q, hnoPF _⟩
  · refine ⟨by simp [gPollTopkS, SiteEvent.emission, cta, Agent.within, Agent.cta?],
      by rintro _ _ _ hacc; simp [gPollTopkS, SiteEvent.emission, Event.accesses] at hacc; rcases hacc with ⟨rfl, rfl, rfl⟩; simp [scaledLaunch, AccessibleAt, Accessible, cta, topkDoneCell, isSymm],
      fun _ q _ _ => hnoInf q, hnoPF _⟩

/-- No execution of `scaledLaunch P hP twoChunks w` from `ScaledValidInit` ever faults. -/
theorem scaled_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    ∀ sched final, Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) sched final →
      ¬ Fault (scaledLaunch P hP twoChunks w) final := by
  intro sched s run hflt
  obtain ⟨g, hi⟩ := scaledInv_of_run hv run
  rcases hflt with ⟨a, cur, hpc, hno, hwhy⟩ | ⟨o, ho, _⟩
  · obtain ⟨r, p, rfl⟩ := hi.pcDom a (by simp [hpc])
    cases cur with
    | ready pc => exact hno (scaled_ready_step hi hpc)
    | waiting h tail k =>
      have hpcEq := (hi.pcEq r p).symm.trans hpc
      have hle := (hi.stageValid r p).1
      have hwait :
          tail = [] ∧
          (((∃ ch : Fin (chunkCount twoChunks), h = (gWaitGemmS r ch.val).head.emission (cta r p)) ∨
            h = (gBumpGrid r).head.emission (cta r p) ∨
            (∃ ch : Fin (chunkCount twoChunks), h = (gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p))) ∨
           ((∃ ch : Fin (chunkCount twoChunks), h = (gStoreTopkS r ch.val).head.emission (cta r p)) ∨
            (∃ peer : Fin 2, ∃ ch : Fin (chunkCount twoChunks), h = (gPollTopkS peer ch.val).head.emission (cta r p)) ∨
            (∃ ch : Fin (chunkCount twoChunks), h = (gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p)))) := by
        cases twoChunks
        ·
          simp [finalStage, chunkCount] at hle
          match hs : g.stage r p with
          | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
          | 1 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inl ⟨ch0 Bool.false, rfl⟩)⟩
          | 3 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inl rfl))⟩
          | 5 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inr ⟨ch0 Bool.false, rfl⟩))⟩
          | 7 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inl ⟨ch0 Bool.false, rfl⟩)⟩
          | 9 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨0, ch0 Bool.false, rfl⟩))⟩
          | 11 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨1, ch0 Bool.false, rfl⟩))⟩
          | 13 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inl rfl))⟩
          | 15 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inr ⟨ch0 Bool.false, rfl⟩))⟩
          | n + 18 => omega
        ·
          simp [finalStage, chunkCount] at hle
          match hs : g.stage r p with
          | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 33 =>
            rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
          | 1 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inl ⟨ch0 Bool.true, rfl⟩)⟩
          | 3 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inl rfl))⟩
          | 5 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inr ⟨ch0 Bool.true, rfl⟩))⟩
          | 7 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inl ⟨ch0 Bool.true, rfl⟩)⟩
          | 9 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨0, ch0 Bool.true, rfl⟩))⟩
          | 11 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨1, ch0 Bool.true, rfl⟩))⟩
          | 13 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inl rfl))⟩
          | 15 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inr ⟨ch0 Bool.true, rfl⟩))⟩
          | 17 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inl ⟨ch1, rfl⟩)⟩
          | 19 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inl rfl))⟩
          | 21 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inr ⟨ch1, rfl⟩))⟩
          | 23 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inl ⟨ch1, rfl⟩)⟩
          | 25 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨0, ch1, rfl⟩))⟩
          | 27 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨1, ch1, rfl⟩))⟩
          | 29 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inl (Or.inr (Or.inl rfl))⟩
          | 31 => rw [hs] at hpcEq; cases hpcEq; exact ⟨rfl, Or.inr (Or.inr (Or.inr ⟨ch1, rfl⟩))⟩
          | n + 34 => omega
      rcases hwait with ⟨rfl, hkind⟩
      rcases hkind with (⟨ch, rfl⟩ | rfl | ⟨ch, rfl⟩) | (⟨ch, rfl⟩ | ⟨peer, ch, rfl⟩ | ⟨ch, rfl⟩)
      · obtain ⟨hown, hacc, hfree, hpf⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inl ⟨ch, rfl⟩))
        have hf : Fire (scaledLaunch P hP twoChunks w) s.toMachine ((gWaitGemmS r ch.val).head.emission (cta r p)) s.mem s.pending (some (.of .nat 1)) :=
          Fire.wait _ _ _ _ _ 1 (by unfold Machine.count?; dsimp only; rw [hi.gemmDoneConst r ch]; rfl) rfl
        exact hno ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown) (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _))⟩
      · obtain ⟨hown, hacc, hfree, hpf⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inl rfl)))
        have hf := Fire.bump (l := scaledLaunch P hP twoChunks w) (s := s.toMachine) (cta r p)
          ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r))
          (fun _ => by fin_cases r <;> rfl)
        exact hno ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown) (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _))⟩
      · obtain ⟨hown, hacc, hfree, hpf⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inr ⟨2 * ch.val + 1, rfl⟩)))
        by_cases hge : (2 * ch.val + 1) * P ≤ Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)
        · have hf := Fire.wait (l := scaledLaunch P hP twoChunks w) (s := s.toMachine) (cta r p) (gridBar r) .ge ((2 * ch.val + 1) * P)
            (.atomic .gpu .acquire) (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r))
            (by fin_cases r <;> rfl) hge
          exact hno ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown) (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _))⟩
        · exact hwhy ⟨fun x hx => by rw [List.mem_singleton.mp hx]; exact hown,
            [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
            hacc, hfree, Or.inr ⟨gridBar r, .ge, (2 * ch.val + 1) * P, .atomic .gpu .acquire,
              Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r),
              rfl, rfl, by fin_cases r <;> rfl, hge⟩⟩
      · obtain ⟨hown, hacc, hfree, hpf⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inr (Or.inl ⟨ch, rfl⟩))
        have hf := Fire.store (l := scaledLaunch P hP twoChunks w) (s := s.toMachine) (cta r p) (topkDoneCell r.val ch.val) (.atomic .sys .release) (.of .nat 1)
        exact hno ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown) (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _))⟩
      · obtain ⟨hown, hacc, hfree, hpf⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inr (Or.inr ⟨peer, ch, rfl⟩))
        by_cases h8 : 16 * ch.val + 8 ≤ g.stage peer ⟨0, hP⟩
        · have hf := Fire.wait (l := scaledLaunch P hP twoChunks w) (s := s.toMachine) (cta r p) (.word (topkDoneCell peer.val ch.val)) .eq 1
            (.atomic .sys .acquire) 1 (by unfold Machine.count?; dsimp only; rw [hi.topkVal peer ch, if_pos h8]; rfl) rfl
          exact hno ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown) (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _))⟩
        · exact hwhy ⟨fun x hx => by rw [List.mem_singleton.mp hx]; exact hown,
            [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
            hacc, hfree, Or.inr ⟨.word (topkDoneCell peer.val ch.val), .eq, 1, .atomic .sys .acquire, 0,
              rfl, rfl, by unfold Machine.count?; dsimp only; rw [hi.topkVal peer ch, if_neg h8]; rfl, by simp [Cmp.holds]⟩⟩
      · obtain ⟨hown, hacc, hfree, hpf⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inr ⟨2 * ch.val + 2, rfl⟩)))
        by_cases hge : (2 * ch.val + 2) * P ≤ Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)
        · have hf := Fire.wait (l := scaledLaunch P hP twoChunks w) (s := s.toMachine) (cta r p) (gridBar r) .ge ((2 * ch.val + 2) * P)
            (.atomic .gpu .acquire) (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r))
            (by fin_cases r <;> rfl) hge
          exact hno ⟨_, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown) (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _))⟩
        · exact hwhy ⟨fun x hx => by rw [List.mem_singleton.mp hx]; exact hown,
            [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
            hacc, hfree, Or.inr ⟨gridBar r, .ge, (2 * ch.val + 2) * P, .atomic .gpu .acquire,
              Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r),
              rfl, rfl, by fin_cases r <;> rfl, hge⟩⟩
  · simp [hi.pendingNil] at ho

/-- Full `Safe` theorem (`SoundLaunch ∧ DRF ∧ ¬ Fault`) for `scaledLaunch P hP twoChunks w`. -/
theorem scaled_safe (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    Safe (scaledLaunch P hP twoChunks w) init :=
  ⟨scaled_sound P hP twoChunks w, scaled_drf P hP twoChunks w hv, scaled_no_fault P hP twoChunks w hv⟩

/-- One-step progress: from any reachable non-complete state, the minimum-stage CTA has an
enabled `step` that strictly increases its stage (strictly decreasing the total remaining stage sum). -/
private theorem scaled_progress_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState} {s : Config (ScaledPC twoChunks)}
    {g : ScaledGhost P twoChunks} (hi : ScaledInv P hP twoChunks w inp init s g)
    (hnotDone : ¬ (∀ r p, g.stage r p = finalStage twoChunks)) :
    ∃ (c : Choice) (t : Config (ScaledPC twoChunks)) (g' : ScaledGhost P twoChunks),
      step (scaledLaunch P hP twoChunks w) s c t ∧
      ScaledInv P hP twoChunks w inp init t g' ∧
      (∀ r p, g.stage r p ≤ g'.stage r p) ∧
      (∃ r p, g.stage r p < g'.stage r p) := by
  let allCtas : List (Fin 2 × Fin P) :=
    (List.finRange 2).flatMap fun r => (List.finRange P).map fun p => (r, p)
  have hmemAll : ∀ r p, (r, p) ∈ allCtas := fun r p =>
    List.mem_flatMap.mpr ⟨r, List.mem_finRange r, List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩⟩
  have hneAll : allCtas ≠ [] := fun hnil => by
    have h0 := hmemAll 0 ⟨0, hP⟩; rw [hnil] at h0; cases h0
  obtain ⟨⟨r, p⟩, _, hmin⟩ := exists_min_of_nonempty allCtas hneAll (fun rp => g.stage rp.1 rp.2)
  have hminAll : ∀ r' p', g.stage r p ≤ g.stage r' p' := fun r' p' => hmin (r', p') (hmemAll r' p')
  have hltF : g.stage r p < finalStage twoChunks := by
    have hle := (hi.stageValid r p).1
    by_contra hge
    apply hnotDone
    intro r' p'
    have hle' := (hi.stageValid r' p').1
    have hmin' := hminAll r' p'
    omega
  have hstepExists : ∃ (c : Choice) (t : Config (ScaledPC twoChunks)),
      step (scaledLaunch P hP twoChunks w) s c t ∧
      (∀ r' p', (r' ≠ r ∨ p' ≠ p) → t.pc (cta r' p') = s.pc (cta r' p')) ∧
      t.pc (cta r p) ≠ s.pc (cta r p) := by
    cases hpc : s.pc (cta r p) with
    | none =>
      have hpcEq := (hi.pcEq r p).symm.trans hpc
      cases twoChunks
      ·
        simp [finalStage, chunkCount] at hltF
        match hs : g.stage r p with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 =>
          rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | n + 17 => omega
      ·
        simp [finalStage, chunkCount] at hltF
        match hs : g.stage r p with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16
        | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 =>
          rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
        | n + 33 => omega
    | some cur =>
      cases cur with
      | ready pc =>
        obtain ⟨t, hst⟩ := scaled_ready_step hi hpc
        refine ⟨.agent (cta r p), t, hst, ?_, ?_⟩
        · cases hst with
          | segment _ _ _ _ _ =>
            intro r' p' hne
            have hneA : cta r' p' ≠ cta r p := fun heq => by
              obtain ⟨rfl, rfl⟩ := cta_inj heq; exact hne.elim (fun h => h rfl) (fun h => h rfl)
            simp [Function.update_of_ne hneA]
          | fire hpc' _ _ => rw [hpc] at hpc'; cases hpc'
        · cases hst with
          | segment _ _ _ _ _ =>
            simp only [Function.update_self]
            cases ((scaledLaunch P hP twoChunks w).program (cta r p)).next _ s.mem <;> simp [Next.cursor]
          | fire hpc' _ _ => rw [hpc] at hpc'; cases hpc'
      | waiting h tail k =>
        have hpcEq := (hi.pcEq r p).symm.trans hpc
        have htailNil : tail = [] := by
          cases twoChunks
          ·
            simp [finalStage, chunkCount] at hltF
            match hs : g.stage r p with
            | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
            | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 => rw [hs] at hpcEq; cases hpcEq; rfl
            | n + 17 => omega
          ·
            simp [finalStage, chunkCount] at hltF
            match hs : g.stage r p with
            | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 =>
              rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
            | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 =>
              rw [hs] at hpcEq; cases hpcEq; rfl
            | n + 33 => omega
        subst htailNil
        have hwaitCase :
            (∃ ch : Fin (chunkCount twoChunks),
              ((g.stage r p = 16 * ch.val + 1 ∧ h = (gWaitGemmS r ch.val).head.emission (cta r p)) ∨
               (g.stage r p = 16 * ch.val + 3 ∧ h = (gBumpGrid r).head.emission (cta r p)) ∨
               (g.stage r p = 16 * ch.val + 5 ∧ h = (gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p))) ∨
              ((g.stage r p = 16 * ch.val + 7 ∧ h = (gStoreTopkS r ch.val).head.emission (cta r p)) ∨
               (g.stage r p = 16 * ch.val + 9 ∧ h = (gPollTopkS 0 ch.val).head.emission (cta r p)) ∨
               (g.stage r p = 16 * ch.val + 11 ∧ h = (gPollTopkS 1 ch.val).head.emission (cta r p))) ∨
              ((g.stage r p = 16 * ch.val + 13 ∧ h = (gBumpGrid r).head.emission (cta r p)) ∨
               (g.stage r p = 16 * ch.val + 15 ∧ h = (gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p)))) := by
          cases twoChunks
          ·
            simp [finalStage, chunkCount] at hltF
            match hs : g.stage r p with
            | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 => rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
            | 1 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inl (Or.inl ⟨rfl, rfl⟩)⟩
            | 3 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
            | 5 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
            | 7 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inl ⟨rfl, rfl⟩))⟩
            | 9 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩)))⟩
            | 11 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩)))⟩
            | 13 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
            | 15 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
            | n + 17 => omega
          ·
            simp [finalStage, chunkCount] at hltF
            match hs : g.stage r p with
            | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 =>
              rw [hs] at hpcEq; simp [expectedCursor] at hpcEq
            | 1 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inl (Or.inl ⟨rfl, rfl⟩)⟩
            | 3 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
            | 5 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
            | 7 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inl ⟨rfl, rfl⟩))⟩
            | 9 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩)))⟩
            | 11 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩)))⟩
            | 13 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
            | 15 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
            | 17 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inl (Or.inl ⟨rfl, rfl⟩)⟩
            | 19 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
            | 21 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
            | 23 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inl (Or.inl ⟨rfl, rfl⟩))⟩
            | 25 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inl (Or.inr (Or.inl ⟨rfl, rfl⟩)))⟩
            | 27 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inl (Or.inr (Or.inr ⟨rfl, rfl⟩)))⟩
            | 29 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
            | 31 => rw [hs] at hpcEq; cases hpcEq; exact ⟨ch1, Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))⟩
            | n + 33 => omega
        have hfireFull : h.actor.within (cta r p) ∧
            h.event.AccessibleBy (scaledLaunch P hP twoChunks w).symm h.actor ∧
            (∀ k q m, (k, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
            ¬ PendingFence s.toMachine h ∧
            ∃ mem' pend' v, Fire (scaledLaunch P hP twoChunks w) s.toMachine h mem' pend' v := by
          rcases hwaitCase with ⟨ch, (⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨hstEq, rfl⟩) | (⟨_, rfl⟩ | ⟨hstEq, rfl⟩ | ⟨hstEq, rfl⟩) | (⟨_, rfl⟩ | ⟨hstEq, rfl⟩)⟩
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inl ⟨ch, rfl⟩))
            refine ⟨h1, h2, h3, h4, s.mem, s.pending, some (.of .nat 1), Fire.wait _ _ _ _ _ 1 ?_ rfl⟩
            unfold Machine.count?; dsimp only; rw [hi.gemmDoneConst r ch]; rfl
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inl rfl)))
            refine ⟨h1, h2, h3, h4, _, s.pending, _, Fire.bump _ _ (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)) ?_⟩
            intro _; fin_cases r <;> rfl
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inr ⟨2 * ch.val + 1, rfl⟩)))
            refine ⟨h1, h2, h3, h4, s.mem, s.pending, none, Fire.wait _ _ _ _ _ (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)) ?_ ?_⟩
            · fin_cases r <;> rfl
            · rw [hi.gridCounterEq r]
              have hge : ∀ q ∈ List.finRange P, 2 * ch.val + 1 ≤ arrCount (g.stage r q) := fun q _ =>
                ((arrCount_ge_iff (g.stage r q) ch).1).mpr (by have := hminAll r q; omega)
              have hsum := list_sum_ge_mul_of_all_ge (List.finRange P) (fun q => arrCount (g.stage r q)) (2 * ch.val + 1) hge
              simpa [List.length_finRange] using hsum
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inr (Or.inl ⟨ch, rfl⟩))
            exact ⟨h1, h2, h3, h4, _, s.pending, none, Fire.store _ _ _ _⟩
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inr (Or.inr ⟨0, ch, rfl⟩))
            refine ⟨h1, h2, h3, h4, s.mem, s.pending, some (.of .nat 1), Fire.wait _ _ _ _ _ 1 ?_ rfl⟩
            have h0ge : 16 * ch.val + 8 ≤ g.stage 0 ⟨0, hP⟩ := by have := hminAll 0 ⟨0, hP⟩; omega
            unfold Machine.count?; dsimp only; rw [hi.topkVal 0 ch, if_pos h0ge]; rfl
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inr (Or.inr ⟨1, ch, rfl⟩))
            refine ⟨h1, h2, h3, h4, s.mem, s.pending, some (.of .nat 1), Fire.wait _ _ _ _ _ 1 ?_ rfl⟩
            have h1ge : 16 * ch.val + 8 ≤ g.stage 1 ⟨0, hP⟩ := by have := hminAll 1 ⟨0, hP⟩; omega
            unfold Machine.count?; dsimp only; rw [hi.topkVal 1 ch, if_pos h1ge]; rfl
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inl rfl)))
            refine ⟨h1, h2, h3, h4, _, s.pending, _, Fire.bump _ _ (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)) ?_⟩
            intro _; fin_cases r <;> rfl
          · obtain ⟨h1, h2, h3, h4⟩ := scaled_wait_accessible_and_nofence hi (r := r) (p := p) (Or.inl (Or.inr (Or.inr ⟨2 * ch.val + 2, rfl⟩)))
            refine ⟨h1, h2, h3, h4, s.mem, s.pending, none, Fire.wait _ _ _ _ _ (Counter.value (scaledLaunch P hP twoChunks w).initialCount s.trace (gridBar r)) ?_ ?_⟩
            · fin_cases r <;> rfl
            · rw [hi.gridCounterEq r]
              have hge : ∀ q ∈ List.finRange P, 2 * ch.val + 2 ≤ arrCount (g.stage r q) := fun q _ =>
                ((arrCount_ge_iff (g.stage r q) ch).2).mpr (by have := hminAll r q; omega)
              have hsum := list_sum_ge_mul_of_all_ge (List.finRange P) (fun q => arrCount (g.stage r q)) (2 * ch.val + 2) hge
              simpa [List.length_finRange] using hsum
        obtain ⟨hown, hacc, hfree, hpf, mem', pend', v, hf⟩ := hfireFull
        refine ⟨.agent (cta r p), _, step.fire hpc (fun x hx => by rw [List.mem_singleton.mp hx]; exact hown)
          (FireGroup.cons hacc hfree hpf hf (FireGroup.nil _)), ?_, ?_⟩
        · intro r' p' hne
          have hneA : cta r' p' ≠ cta r p := fun heq => by
            obtain ⟨rfl, rfl⟩ := cta_inj heq; exact hne.elim (fun h => h rfl) (fun h => h rfl)
          simp [Function.update_of_ne hneA]
        · simp [Function.update_self, hpc]
  obtain ⟨c, t, hst, hpcOther, hpcChanged⟩ := hstepExists
  obtain ⟨g', hi'⟩ := scaledInv_step hi hst
  have hcurInj : ∀ (r' : Fin 2) (p' : Fin P) (st₁ st₂ : Nat),
      validStage twoChunks p' st₁ → validStage twoChunks p' st₂ →
      expectedCursor P twoChunks r' p' st₁ = expectedCursor P twoChunks r' p' st₂ → st₁ = st₂ := by
    intro r' p' st₁ st₂ hv1 hv2 heq
    rw [← cursorStage_expectedCursor P twoChunks r' p' st₁ hv1.1,
        ← cursorStage_expectedCursor P twoChunks r' p' st₂ hv2.1, heq]
  have hstageOther : ∀ r' p', (r' ≠ r ∨ p' ≠ p) → g'.stage r' p' = g.stage r' p' := fun r' p' hne =>
    hcurInj r' p' _ _ (hi'.stageValid r' p') (hi.stageValid r' p')
      ((hi'.pcEq r' p').symm.trans ((hpcOther r' p' hne).trans (hi.pcEq r' p')))
  have hstageGt : g.stage r p < g'.stage r p := by
    cases hst with
    | @segment a' pc' seg' σ' hpc' hcode' _ _ hrun' =>
      have haEq : a' = cta r p := by
        by_contra hne
        apply hpcChanged; simp [Function.update_of_ne (Ne.symm hne)]
      subst haEq
      have hpcEq := (hi.pcEq r p).symm.trans hpc'
      have hpcEq' := hi'.pcEq r p
      simp only [Function.update_self] at hpcEq'
      have h1 := (hi.stageValid r p).1
      have h2 := (hi'.stageValid r p).1
      have hcs' : g'.stage r p = cursorStage (((scaledLaunch P hP twoChunks w).program (cta r p)).next pc' s.mem).cursor := by
        rw [← cursorStage_expectedCursor P twoChunks r p (g'.stage r p) h2, ← hpcEq']
      rw [hcs']
      cases twoChunks
      · simp [finalStage, chunkCount] at h1
        interval_cases hs1 : g.stage r p <;> try (simp [expectedCursor] at hpcEq)
        all_goals
          have hact : activePC p pc' = Bool.true := by
            cases hpcEq
            first | rfl | (simp [activePC]; by_contra hne; exact ((hi.stageValid r p).2 hne).1 ⟨by omega, by omega⟩)
          have hguard : CutGuard P Bool.false r p pc' (s.mem.view (cta r p)) := by
            cases hpcEq
            first | exact (hi.viewInv r p).1 hs1 | (have h := (hi.viewInv r p).2 (by omega) (by simp [finalStage, chunkCount]; omega); simpa [viewChunk, hs1, ch0] using h)
          rw [scaled_prog_next_of_guard (hP := hP) (w := w) hact hguard]
          cases hpcEq
          by_cases hp0 : p.val = 0 <;> simp [hp0, fixedGroup, fixedCont, Next.cursor, cursorStage, ch0, finalStage, chunkCount]
      · simp [finalStage, chunkCount] at h1
        interval_cases hs1 : g.stage r p <;> try (simp [expectedCursor] at hpcEq)
        all_goals
          have hact : activePC p pc' = Bool.true := by
            cases hpcEq
            first
            | rfl
            | (simp [activePC]; by_contra hne; exact ((hi.stageValid r p).2 hne).1 ⟨by omega, by omega⟩)
            | (simp [activePC]; by_contra hne; exact ((hi.stageValid r p).2 hne).2 ⟨by omega, by omega⟩)
          have hguard : CutGuard P Bool.true r p pc' (s.mem.view (cta r p)) := by
            cases hpcEq
            first | exact (hi.viewInv r p).1 hs1 | (have h := (hi.viewInv r p).2 (by omega) (by simp [finalStage, chunkCount]; omega); simpa [viewChunk, hs1, ch0, ch1] using h)
          rw [scaled_prog_next_of_guard (hP := hP) (w := w) hact hguard]
          cases hpcEq
          by_cases hp0 : p.val = 0 <;> simp [hp0, fixedGroup, fixedCont, Next.cursor, cursorStage, ch0, ch1, finalStage, chunkCount]
    | @fire a' h' t' k' fin' vals' hpc' _ hfg' =>
      have haEq : a' = cta r p := by
        by_contra hne
        apply hpcChanged; simp [Function.update_of_ne (Ne.symm hne)]
      subst haEq
      have hpcEq := (hi.pcEq r p).symm.trans hpc'
      have hpcEq' := hi'.pcEq r p
      simp only [Function.update_self] at hpcEq'
      have h1 := (hi.stageValid r p).1
      have h2 := (hi'.stageValid r p).1
      have hcs' : g'.stage r p = cursorStage (some (.ready (k' vals'))) := by
        rw [← cursorStage_expectedCursor P twoChunks r p (g'.stage r p) h2, ← hpcEq']
      rw [hcs']
      cases twoChunks
      · simp [finalStage, chunkCount] at h1
        interval_cases hs1 : g.stage r p <;> simp [expectedCursor] at hpcEq
        all_goals rcases hpcEq with ⟨_, _, rfl⟩; simp [cursorStage, ch0]
      · simp [finalStage, chunkCount] at h1
        interval_cases hs1 : g.stage r p <;> simp [expectedCursor] at hpcEq
        all_goals rcases hpcEq with ⟨_, _, rfl⟩; simp [cursorStage, ch0, ch1]
    | @deliver _ _ _ _ _ hmem _ _ _ _ _ _ => simp [hi.pendingNil] at hmem
  refine ⟨c, t, g', hst, hi', fun r' p' => ?_, ⟨r, p, hstageGt⟩⟩
  by_cases h : r' = r ∧ p' = p
  · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; omega
  · have hne : r' ≠ r ∨ p' ≠ p := by tauto
    rw [hstageOther r' p' hne]

/-- Deadlock-freedom / progress from every reachable prefix for `scaledLaunch P hP twoChunks w`. -/
theorem scaled_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (scaledLaunch P hP twoChunks w) init := by
  intro sched s run
  obtain ⟨g, hi⟩ := scaledInv_of_run hv run
  let allCtas : List (Fin 2 × Fin P) :=
    (List.finRange 2).flatMap fun r => (List.finRange P).map fun p => (r, p)
  have hmemAll : ∀ r p, (r, p) ∈ allCtas := fun r p =>
    List.mem_flatMap.mpr ⟨r, List.mem_finRange r, List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩⟩
  let meas (gh : ScaledGhost P twoChunks) : Nat :=
    (allCtas.map fun rp => finalStage twoChunks - gh.stage rp.1 rp.2).sum
  have go : ∀ (n : Nat) (s : Config (ScaledPC twoChunks)) (g : ScaledGhost P twoChunks),
      ScaledInv P hP twoChunks w inp init s g → meas g ≤ n →
      ∃ rest final, Run (scaledLaunch P hP twoChunks w) s rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro s g hi hm0
      have hall : ∀ r p, g.stage r p = finalStage twoChunks := by
        intro r p
        have hle := (hi.stageValid r p).1
        have hzero : finalStage twoChunks - g.stage r p = 0 := by
          have hmem := hmemAll r p
          have hsub : finalStage twoChunks - g.stage r p ≤ meas g :=
            List.le_sum_of_mem (List.mem_map.mpr ⟨(r, p), hmem, rfl⟩)
          omega
        omega
      refine ⟨[], s, Run.nil s, ?_, fun o ho => by simp [hi.pendingNil] at ho⟩
      intro a
      cases hpc : s.pc a with
      | none => rfl
      | some _ =>
        obtain ⟨r, p, rfl⟩ := hi.pcDom a (by simp [hpc])
        have hpcEq := (hi.pcEq r p).symm.trans hpc
        rw [hall r p] at hpcEq
        cases twoChunks <;> simp [finalStage, chunkCount, expectedCursor] at hpcEq
    | succ n ih =>
      intro s g hi hle
      by_cases hdone : ∀ r p, g.stage r p = finalStage twoChunks
      · refine ⟨[], s, Run.nil s, ?_, fun o ho => by simp [hi.pendingNil] at ho⟩
        intro a
        cases hpc : s.pc a with
        | none => rfl
        | some _ =>
          obtain ⟨r, p, rfl⟩ := hi.pcDom a (by simp [hpc])
          have hpcEq := (hi.pcEq r p).symm.trans hpc
          rw [hdone r p] at hpcEq
          cases twoChunks <;> simp [finalStage, chunkCount, expectedCursor] at hpcEq
      · obtain ⟨c, t, g', hst, hi', hmono, r0, p0, hlt⟩ := scaled_progress_step hi hdone
        have hltMeas : meas g' < meas g := by
          apply list_sum_lt_of_le_and_exists_lt allCtas
          · intro rp _; have := hmono rp.1 rp.2; omega
          · refine ⟨(r0, p0), hmemAll r0 p0, ?_⟩
            have hle1 := (hi.stageValid r0 p0).1
            have hle2 := (hi'.stageValid r0 p0).1
            dsimp only
            omega
        obtain ⟨rest, final, hrun, hcomp⟩ := ih t g' hi' (by omega)
        exact ⟨c :: rest, final, Run.cons hst hrun, hcomp⟩
  exact go (meas g) s g hi (Nat.le_refl _)

/-- Every valid initial state of `scaledLaunch P hP twoChunks w` has a completing, race-free execution. -/
theorem scaled_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    Completes (scaledLaunch P hP twoChunks w) init := by
  obtain ⟨rest, final, hrun, hcomp⟩ :=
    scaled_can_complete_from_every_prefix P hP twoChunks w hv [] _ (Run.nil _)
  exact ⟨rest, final, hrun, hcomp, scaled_drf P hP twoChunks w hv rest final hrun⟩

/-- Universal functional correctness (`ImplementsAll`) against signed S7.3 `Reference.output`
for all `N = chunkCount twoChunks * P` columns, all `symm_reduce_buffer` slots, and exterior frame. -/
theorem scaled_implements_all (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : ScaledValidInit P twoChunks inp init) :
    ImplementsAll (scaledLaunch P hP twoChunks w) init (fun f => scaledPost P twoChunks inp init f.mem) := by
  refine ⟨scaled_safe P hP twoChunks w hv, fun sched final run hcomp => ?_⟩
  obtain ⟨g, hi⟩ := scaledInv_of_run hv run
  have hallDone : ∀ (r : Fin 2) (p : Fin P), g.stage r p = finalStage twoChunks := by
    intro r p
    have hnone := hcomp.1 (cta r p)
    have hpcEq := (hi.pcEq r p).symm.trans hnone
    rw [← cursorStage_expectedCursor P twoChunks r p (g.stage r p) (hi.stageValid r p).1, hpcEq]
    rfl
  refine ⟨?_, ?_, hi.frameUnwritten⟩
  · intro dst c
    obtain ⟨ch, p, rfl⟩ := col_decomp hP twoChunks c
    have h17 : 16 * ch.val + 17 ≤ g.stage dst p := by
      rw [hallDone dst p]; have hlt := ch.isLt
      cases twoChunks <;> simp [finalStage, chunkCount] at hlt ⊢ <;> omega
    exact hi.outVal dst p ch h17
  · intro r c
    obtain ⟨ch, p, rfl⟩ := col_decomp hP twoChunks c
    have h3 : 16 * ch.val + 3 ≤ g.stage r p := by
      rw [hallDone r p]; have hlt := ch.isLt
      cases twoChunks <;> simp [finalStage, chunkCount] at hlt ⊢ <;> omega
    exact hi.reduceVal r p ch h3

/-! ### Section 6: Named concrete geometry corollaries -/

/-- Concrete Corollary 1: `P = 2, N_CHUNKS = 2` (`N = 4`, 4 barrier phases `2, 4, 6, 8`,
chunk-0 and chunk-1 `gemm_done_flag_ptr[0..1]` and `topk_done_ptr[0..1]`). -/
theorem multiChunk2x2_safe (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : ScaledValidInit 2 Bool.true inp init) :
    Safe (scaledLaunch 2 (by decide) Bool.true w) init :=
  scaled_safe 2 (by decide) Bool.true w hv

theorem multiChunk2x2_can_complete (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : ScaledValidInit 2 Bool.true inp init) :
    CanCompleteFromEveryPrefix (scaledLaunch 2 (by decide) Bool.true w) init :=
  scaled_can_complete_from_every_prefix 2 (by decide) Bool.true w hv

theorem multiChunk2x2_completes (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : ScaledValidInit 2 Bool.true inp init) :
    Completes (scaledLaunch 2 (by decide) Bool.true w) init :=
  scaled_completes 2 (by decide) Bool.true w hv

theorem multiChunk2x2_implements_all (w : CellWrites) {inp : Inputs 2 Bool.true} {init : DistState}
    (hv : ScaledValidInit 2 Bool.true inp init) :
    ImplementsAll (scaledLaunch 2 (by decide) Bool.true w) init (fun f => scaledPost 2 Bool.true inp init f.mem) :=
  scaled_implements_all 2 (by decide) Bool.true w hv

/-- Concrete Corollary 2: `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = N_per_chunk = 32`,
`16 ∣ 32`, 2 barrier phases `32, 64`). -/
theorem commSM32_1chunk_safe (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : ScaledValidInit 32 Bool.false inp init) :
    Safe (scaledLaunch 32 (by decide) Bool.false w) init :=
  scaled_safe 32 (by decide) Bool.false w hv

theorem commSM32_1chunk_can_complete (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : ScaledValidInit 32 Bool.false inp init) :
    CanCompleteFromEveryPrefix (scaledLaunch 32 (by decide) Bool.false w) init :=
  scaled_can_complete_from_every_prefix 32 (by decide) Bool.false w hv

theorem commSM32_1chunk_completes (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : ScaledValidInit 32 Bool.false inp init) :
    Completes (scaledLaunch 32 (by decide) Bool.false w) init :=
  scaled_completes 32 (by decide) Bool.false w hv

theorem commSM32_1chunk_implements_all (w : CellWrites) {inp : Inputs 32 Bool.false} {init : DistState}
    (hv : ScaledValidInit 32 Bool.false inp init) :
    ImplementsAll (scaledLaunch 32 (by decide) Bool.false w) init (fun f => scaledPost 32 Bool.false inp init f.mem) :=
  scaled_implements_all 32 (by decide) Bool.false w hv

/-- Concrete Corollary 3: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N_CHUNKS = 2`,
`N = 64`, `N_per_chunk = 32`, `16 ∣ 32`, 4 barrier phases `32, 64, 96, 128`). -/
theorem commSM32_2chunk_safe (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : ScaledValidInit 32 Bool.true inp init) :
    Safe (scaledLaunch 32 (by decide) Bool.true w) init :=
  scaled_safe 32 (by decide) Bool.true w hv

theorem commSM32_2chunk_can_complete (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : ScaledValidInit 32 Bool.true inp init) :
    CanCompleteFromEveryPrefix (scaledLaunch 32 (by decide) Bool.true w) init :=
  scaled_can_complete_from_every_prefix 32 (by decide) Bool.true w hv

theorem commSM32_2chunk_completes (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : ScaledValidInit 32 Bool.true inp init) :
    Completes (scaledLaunch 32 (by decide) Bool.true w) init :=
  scaled_completes 32 (by decide) Bool.true w hv

theorem commSM32_2chunk_implements_all (w : CellWrites) {inp : Inputs 32 Bool.true} {init : DistState}
    (hv : ScaledValidInit 32 Bool.true inp init) :
    ImplementsAll (scaledLaunch 32 (by decide) Bool.true w) init (fun f => scaledPost 32 Bool.true inp init f.mem) :=
  scaled_implements_all 32 (by decide) Bool.true w hv

#axiomsClean scaled_drf
#axiomsClean scaled_no_fault
#axiomsClean scaled_safe
#axiomsClean scaled_can_complete_from_every_prefix
#axiomsClean scaled_completes
#axiomsClean scaled_implements_all
#axiomsClean multiChunk2x2_safe
#axiomsClean multiChunk2x2_implements_all
#axiomsClean commSM32_1chunk_safe
#axiomsClean commSM32_1chunk_implements_all
#axiomsClean commSM32_2chunk_safe
#axiomsClean commSM32_2chunk_implements_all
#print_trust_assumptions scaled_drf
#print_trust_assumptions scaled_no_fault
#print_trust_assumptions scaled_safe
#print_trust_assumptions scaled_can_complete_from_every_prefix
#print_trust_assumptions scaled_completes
#print_trust_assumptions scaled_implements_all

end
end VeriTile.Bench.MoeReduceAR.ScaledConsumer

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaled_implements_all ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledPC,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledLaunch,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledPost, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaled_completes ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledPC,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaled_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.ScaledConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledPC,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.ScaledValidInit,
   VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaledLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]
