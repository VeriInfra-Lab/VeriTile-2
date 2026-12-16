import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledLaunch
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Compositional Distributed Proofs for Unified Parametric `P`-CTA D5 (`moe_reduce_ar`, `#1517`)

Proves the complete 6-part distributed judgment for the unified parametric `P`-CTA ×
`N_CHUNKS ∈ {1, 2}` compiled producer + consumer launch
`UnifiedScaledLaunch.unifiedScaledLaunch P hP twoChunks persistent w` starting from
`UnifiedScaledValidInit P twoChunks inp init` (where `gemm_done_flag_ptr[ch] = 0`,
`gemm_counter[ch] = 0`, `topk_done_ptr[ch] = 0`, and `grouped_gemm_out_ptr` is arbitrary):

- `unifiedScaled_drf` (plus launch-parameterized `unifiedScaled_not_dataRace_for`):
  all-schedules zero-`CountingEdge` `DRF`, chaining producer GEMM tile store →
  GPU `acq_rel` `gemm_counter[ch]` `SyncEdge` → SYS `release` / GPU `acquire`
  `gemm_done_flag_ptr[ch]` `SyncEdge` → consumer local reduction → single-counter
  cooperative grid barrier `RoundEdge` + `topk_done_ptr[ch]` `SyncEdge` → allreduce;
- `unifiedScaled_no_fault`: `¬ Fault` on every reachable prefix;
- `unifiedScaled_safe`: `Safe` (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`);
- `unifiedScaled_can_complete_from_every_prefix` and `unifiedScaled_completes`;
- `unifiedScaled_implements_all`: universal `unifiedScaledPost` (signed S7.3 `Reference.output`,
  `symm_reduce_buffer`, `grouped_gemm_out_ptr`, `gemm_counter[ch] = .of .int 0`,
  `gemm_done_flag_ptr[ch] = .of .nat 1`, and exterior frame preservation);
- `unifiedScaled_reach_guards`: public reachable guard invariant feeding lockstep raw
  `agentProgram` transfer in `UnifiedScaledRawTransfer.lean`.

Instantiates explicit concrete corollaries for:
1. `unified2x2_2chunk_*`: `P = 2, N_CHUNKS = 2` (`N = 4`, 4 barrier phases `2, 4, 6, 8`);
2. `unified32_1chunk_*`: `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = 32`, 2 phases `32, 64`);
3. `unified32_2chunk_*`: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N = 64`, 4 phases `32, 64, 96, 128`). -/

namespace VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Projected consumer initial state `scaledConsInit` -/

/-- Flip a 2-slot index `k : Fin 2` (`0 ↦ 1`, `1 ↦ 0`). -/
def flipFin2 (k : Fin 2) : Fin 2 := ⟨1 - k.val, by omega⟩

theorem flipFin2_ne (k : Fin 2) : flipFin2 k ≠ k := by
  fin_cases k <;> decide

theorem flipFin2_flipFin2 (k : Fin 2) : flipFin2 (flipFin2 k) = k := by
  fin_cases k <;> decide

theorem fin2_eq_or_flip (a k : Fin 2) : a = k ∨ a = flipFin2 k := by
  fin_cases a <;> fin_cases k <;> decide

/-- Projected consumer initial cell map: overlays `gemmDoneCell r ch = 1` and
`gemmCell P twoChunks r k c = .of .bf16 (some (inp r k c))` on top of `init` so that
`scaledLaunch P hP twoChunks w` starts from a `ScaledValidInit` state. -/
def scaledConsInitCell (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks)
    (init : DistState) (q : Addr) : MemCell :=
  match q with
  | ⟨.global r, ⟨"gemm_done_flag_ptr"⟩, ch⟩ =>
    if r < 2 ∧ ch < chunkCount twoChunks then .of .nat 1 else init.cell q
  | ⟨.global r, ⟨"grouped_gemm_out_ptr"⟩, off⟩ =>
    if hr : r < 2 then
      if hpos : 0 < totalCols P twoChunks then
        if htc : off < 2 * totalCols P twoChunks then
          let k : Fin 2 := ⟨off / totalCols P twoChunks, (Nat.div_lt_iff_lt_mul hpos).mpr htc⟩
          let c : Fin (totalCols P twoChunks) := ⟨off % totalCols P twoChunks, Nat.mod_lt off hpos⟩
          .of .bf16 (some (inp ⟨r, hr⟩ k c))
        else init.cell q
      else init.cell q
    else init.cell q
  | _ => init.cell q

/-- Projected consumer initial state for `scaledLaunch P hP twoChunks w`. -/
def scaledConsInit (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init : DistState) :
    DistState :=
  { init with cell := scaledConsInitCell P twoChunks inp init }

private theorem totalCols_pos {P : Nat} (hP : 0 < P) (twoChunks : Bool) :
    0 < totalCols P twoChunks := by
  unfold totalCols chunkCount; split_ifs <;> omega

theorem scaledConsInit_gemmDone (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks)
    (init : DistState) (r : Fin 2) (ch : Fin (chunkCount twoChunks)) :
    (scaledConsInit P twoChunks inp init).cell (gemmDoneCell r.val ch.val) = .of .nat 1 := by
  simp [scaledConsInit, scaledConsInitCell, gemmDoneCell, r.isLt, ch.isLt]

theorem scaledConsInit_gemmCell {P : Nat} (hP : 0 < P) (twoChunks : Bool)
    (inp : Inputs P twoChunks) (init : DistState) (r k : Fin 2) (c : Fin (totalCols P twoChunks)) :
    (scaledConsInit P twoChunks inp init).cell (gemmCell P twoChunks r.val k.val c.val) =
      .of .bf16 (some (inp r k c)) := by
  have hNpos := totalCols_pos hP twoChunks
  have hlt : k.val * totalCols P twoChunks + c.val < 2 * totalCols P twoChunks := by
    have hk := k.isLt; have hc := c.isLt
    have h1 : (k.val + 1) * totalCols P twoChunks ≤ 2 * totalCols P twoChunks :=
      Nat.mul_le_mul_right _ hk
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  simp only [scaledConsInit, scaledConsInitCell, gemmCell, r.isLt, hNpos, hlt, ↓reduceDIte]
  have hkEq : (⟨(k.val * totalCols P twoChunks + c.val) / totalCols P twoChunks,
      (Nat.div_lt_iff_lt_mul hNpos).mpr hlt⟩ : Fin 2) = k := by
    apply Fin.ext; dsimp only
    rw [Nat.mul_comm, Nat.mul_add_div hNpos, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
  have hcEq : (⟨(k.val * totalCols P twoChunks + c.val) % totalCols P twoChunks,
      Nat.mod_lt _ hNpos⟩ : Fin (totalCols P twoChunks)) = c := by
    apply Fin.ext; dsimp only
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
  rw [hkEq, hcEq]

theorem scaledConsInit_other {P : Nat} (hP : 0 < P) (twoChunks : Bool)
    (inp : Inputs P twoChunks) (init : DistState) {q : Addr}
    (h1 : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ gemmDoneCell r.val ch.val)
    (h2 : ∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)), q ≠ gemmCell P twoChunks r.val k.val c.val) :
    (scaledConsInit P twoChunks inp init).cell q = init.cell q := by
  rcases q with ⟨sp, ⟨reg⟩, off⟩
  cases sp with
  | global r =>
    by_cases hgd : reg = "gemm_done_flag_ptr"
    · subst hgd
      simp only [scaledConsInit, scaledConsInitCell]
      split_ifs with h
      · exact False.elim (h1 ⟨r, h.1⟩ ⟨off, h.2⟩ rfl)
      · rfl
    · by_cases hgm : reg = "grouped_gemm_out_ptr"
      · subst hgm
        simp only [scaledConsInit, scaledConsInitCell]
        split_ifs with hr hpos htc
        · let k : Fin 2 := ⟨off / totalCols P twoChunks, (Nat.div_lt_iff_lt_mul hpos).mpr htc⟩
          let c : Fin (totalCols P twoChunks) := ⟨off % totalCols P twoChunks, Nat.mod_lt off hpos⟩
          have hoff : k.val * totalCols P twoChunks + c.val = off := by
            dsimp [k, c]; rw [Nat.mul_comm]; exact Nat.div_add_mod off (totalCols P twoChunks)
          exact False.elim (h2 ⟨r, hr⟩ k c (by simp [gemmCell, hoff]))
        all_goals rfl
      · unfold scaledConsInit scaledConsInitCell
        dsimp only
        split
        · rename_i r' off' heq; injection heq with _ hreg _; injection hreg with hs; exact False.elim (hgd hs)
        · rename_i r' off' heq; injection heq with _ hreg _; injection hreg with hs; exact False.elim (hgm hs)
        · rfl
  | _ => rfl

theorem scaledConsInit_validInit {P : Nat} (hP : 0 < P) {twoChunks : Bool}
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    ScaledValidInit P twoChunks inp (scaledConsInit P twoChunks inp init) := by
  refine ⟨hv.1, hv.2.1, scaledConsInit_gemmDone P twoChunks inp init, fun r ch => ?_,
          scaledConsInit_gemmCell hP twoChunks inp init⟩
  rw [scaledConsInit_other hP twoChunks inp init
        (fun r' ch' h => by simp [topkDoneCell, gemmDoneCell] at h)
        (fun r' k' c' h => by simp [topkDoneCell, gemmCell] at h)]
  exact hv.2.2.2.2.2 r ch

theorem scaledConsInit_sameLocal (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks)
    (init : DistState) (a : Agent) :
    DistState.SameLocal a init (scaledConsInit P twoChunks inp init) := by
  unfold DistState.SameLocal scaledConsInit
  cases a <;> rfl

/-! ### Section 2: Address disjointness, stage helpers, and history classifications -/

private theorem gemmCell_inj {P : Nat} (hP : 0 < P) {twoChunks : Bool}
    {r₁ k₁ r₂ k₂ : Fin 2} {ch₁ ch₂ : Fin (chunkCount twoChunks)} {p₁ p₂ : Fin P}
    (h : gemmCell P twoChunks r₁.val k₁.val (ch₁.val * P + p₁.val) =
         gemmCell P twoChunks r₂.val k₂.val (ch₂.val * P + p₂.val)) :
    r₁ = r₂ ∧ k₁ = k₂ ∧ ch₁ = ch₂ ∧ p₁ = p₂ := by
  unfold gemmCell at h
  injection h with hsp _ hoff
  have hr : r₁.val = r₂.val := by injection hsp
  have hc1 : ch₁.val * P + p₁.val < totalCols P twoChunks := (colOf P twoChunks ch₁ p₁).isLt
  have hc2 : ch₂.val * P + p₂.val < totalCols P twoChunks := (colOf P twoChunks ch₂ p₂).isLt
  have hk : k₁.val = k₂.val := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (k₁.val + 1) * totalCols P twoChunks ≤ k₂.val * totalCols P twoChunks :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (k₂.val + 1) * totalCols P twoChunks ≤ k₁.val * totalCols P twoChunks :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hcol : ch₁.val * P + p₁.val = ch₂.val * P + p₂.val := by rw [hk] at hoff; omega
  have hp1 := p₁.isLt; have hp2 := p₂.isLt
  have hch : ch₁.val = ch₂.val := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ch₁.val + 1) * P ≤ ch₂.val * P := Nat.mul_le_mul_right P hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ch₂.val + 1) * P ≤ ch₁.val * P := Nat.mul_le_mul_right P hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact ⟨Fin.ext hr, Fin.ext hk, Fin.ext hch, Fin.ext (by rw [hch] at hcol; omega)⟩

private theorem col_decomp {P : Nat} (hP : 0 < P) (twoChunks : Bool) (c : Fin (totalCols P twoChunks)) :
    ∃ (ch : Fin (chunkCount twoChunks)) (p : Fin P), c = colOf P twoChunks ch p := by
  have hcLt : c.val < chunkCount twoChunks * P := c.isLt
  have hq : c.val / P < chunkCount twoChunks := (Nat.div_lt_iff_lt_mul hP).mpr hcLt
  have hr : c.val % P < P := Nat.mod_lt c.val hP
  refine ⟨⟨c.val / P, hq⟩, ⟨c.val % P, hr⟩, Fin.ext ?_⟩
  simp only [colOf]; rw [Nat.mul_comm]; exact (Nat.div_add_mod c.val P).symm

private theorem cntCell_inj {r₁ r₂ : Fin 2} {twoChunks : Bool}
    {ch₁ ch₂ : Fin (chunkCount twoChunks)}
    (h : cntCell r₁.val ch₁.val = cntCell r₂.val ch₂.val) : r₁ = r₂ ∧ ch₁ = ch₂ := by
  unfold cntCell at h; injection h with hsp _ hoff
  exact ⟨Fin.ext (by injection hsp), Fin.ext hoff⟩

private theorem gemmDoneCell_inj {r₁ r₂ : Fin 2} {twoChunks : Bool}
    {ch₁ ch₂ : Fin (chunkCount twoChunks)}
    (h : gemmDoneCell r₁.val ch₁.val = gemmDoneCell r₂.val ch₂.val) : r₁ = r₂ ∧ ch₁ = ch₂ := by
  unfold gemmDoneCell at h; injection h with hsp _ hoff
  exact ⟨Fin.ext (by injection hsp), Fin.ext hoff⟩

private theorem reduceCell_inj {P : Nat} {twoChunks : Bool} {r₁ r₂ : Fin 2}
    {ch₁ ch₂ : Fin (chunkCount twoChunks)} {p₁ p₂ : Fin P}
    (h : reduceCell r₁.val (ch₁.val * P + p₁.val) = reduceCell r₂.val (ch₂.val * P + p₂.val)) :
    r₁ = r₂ ∧ ch₁ = ch₂ ∧ p₁ = p₂ := by
  unfold reduceCell at h; injection h with hsp _ hoff
  have hr : r₁.val = r₂.val := by injection hsp
  have hp1 := p₁.isLt; have hp2 := p₂.isLt
  have hch : ch₁.val = ch₂.val := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ch₁.val + 1) * P ≤ ch₂.val * P := Nat.mul_le_mul_right P hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ch₂.val + 1) * P ≤ ch₁.val * P := Nat.mul_le_mul_right P hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact ⟨Fin.ext hr, Fin.ext hch, Fin.ext (by rw [hch] at hoff; omega)⟩

private theorem list_sum_le_mul_length {α : Type} (l : List α) (f : α → Nat) (k : Nat)
    (hle : ∀ x ∈ l, f x ≤ k) : (l.map f).sum ≤ k * l.length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have ha := hle a (List.mem_cons_self ..)
    have ht := ih (fun x hx => hle x (List.mem_cons_of_mem a hx))
    have hmul : k * (t.length + 1) = k + k * t.length := by ring
    omega

private theorem all_eq_of_list_sum_ge_mul {α : Type} (l : List α) (f : α → Nat) (k : Nat)
    (hle : ∀ x ∈ l, f x ≤ k) (hge : k * l.length ≤ (l.map f).sum) :
    ∀ x ∈ l, f x = k := by
  induction l with
  | nil => intro x hx; cases hx
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons] at hge
    have ha := hle a (List.mem_cons_self ..)
    have htLe := list_sum_le_mul_length t f k (fun x hx => hle x (List.mem_cons_of_mem a hx))
    have hmul : k * (t.length + 1) = k + k * t.length := by ring
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hxt
    · omega
    · exact ih (fun y hy => hle y (List.mem_cons_of_mem a hy)) (by omega) x hxt

private theorem finRange_sum_eq_zero {P : Nat} (f : Fin P → Nat) (h0 : ∀ p, f p = 0) :
    ((List.finRange P).map f).sum = 0 := by
  have go : ∀ (l : List (Fin P)), (l.map f).sum = 0 := by
    intro l; induction l with | nil => rfl | cons a t ih => simp [h0 a, ih]
  exact go (List.finRange P)

private theorem finRange_sum_update_add {P : Nat} (f : Fin P → Nat) (p0 : Fin P) (δ : Nat) :
    ((List.finRange P).map (Function.update f p0 (f p0 + δ))).sum =
      ((List.finRange P).map f).sum + δ := by
  have go : ∀ (l : List (Fin P)), l.Nodup → p0 ∈ l →
      (l.map (Function.update f p0 (f p0 + δ))).sum = (l.map f).sum + δ := by
    intro l hnd hmem; induction l with
    | nil => cases hmem
    | cons a t ih =>
      rcases List.nodup_cons.mp hnd with ⟨hnot, hndt⟩
      simp only [List.map_cons, List.sum_cons]
      by_cases h : a = p0
      · subst h
        have htail : t.map (Function.update f a (f a + δ)) = t.map f := by
          apply List.map_congr_left; intro x hxt
          exact Function.update_of_ne (fun heq => hnot (by subst heq; exact hxt)) _ _
        rw [Function.update_self, htail]; omega
      · have hmemt : p0 ∈ t := (List.mem_cons.mp hmem).resolve_left (Ne.symm h)
        rw [Function.update_of_ne h, ih hndt hmemt]; omega
  exact go (List.finRange P) (List.nodup_finRange P) (List.mem_finRange p0)

private theorem finRange_sum_congr {P : Nat} {f g : Fin P → Nat} (h : ∀ p, f p = g p) :
    ((List.finRange P).map f).sum = ((List.finRange P).map g).sum := by
  congr 1; apply List.map_congr_left; intro p _; exact h p

private theorem chunk_lt_two {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) : ch.val < 2 := by
  have h := ch.isLt; cases twoChunks <;> (simp only [chunkCount, ↓reduceIte, Bool.false_eq_true] at h; omega)

private theorem arrCount_ge_iff {twoChunks : Bool} (st : Nat) (ch : Fin (chunkCount twoChunks)) :
    (2 * ch.val + 1 ≤ arrCount st ↔ 16 * ch.val + 4 ≤ st) ∧
    (2 * ch.val + 2 ≤ arrCount st ↔ 16 * ch.val + 14 ≤ st) := by
  have hlt := chunk_lt_two ch
  have h01 : ch.val = 0 ∨ ch.val = 1 := by omega
  rcases h01 with h | h <;> rw [h] <;> constructor <;> (unfold arrCount; split_ifs <;> omega)

private theorem arrCount_le_of_le (st ch : Nat) :
    (st ≤ 16 * ch + 5 → arrCount st ≤ 2 * ch + 1) ∧
    (st ≤ 16 * ch + 15 → arrCount st ≤ 2 * ch + 2) := by
  constructor <;> intro h <;> unfold arrCount <;> split_ifs <;> omega

private def ch0 (twoChunks : Bool) : Fin (chunkCount twoChunks) :=
  ⟨0, by cases twoChunks <;> simp [chunkCount]⟩

private def ch1 : Fin (chunkCount Bool.true) := ⟨1, by simp [chunkCount]⟩

/-- Expected execution cursor of producer `(r, ch, k)` at stage `st ∈ 0..7`. -/
def expectedProdCursor (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : Nat →
    Option (VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks))
  | 0 => some (.ready (.inl .counter))
  | 1 => some (.waiting ((gProdCounter r ch.val).head.emission (prod P r ch k)) []
          (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))
  | 2 => some (.ready (.inl .afterFirst))
  | 3 => none
  | 4 => some (.ready (.inl .afterLast))
  | 5 => some (.waiting ((gProdBarrier r ch.val).head.emission (prod P r ch k)) []
          (fun _ => .inl .reset))
  | 6 => some (.ready (.inl .reset))
  | _ => none

/-- Lift a `ScaledPC twoChunks` execution cursor to `UnifiedScaledPC twoChunks`. -/
def liftConsCur {twoChunks : Bool} :
    Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) →
    Option (VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks))
  | none => none
  | some (.ready pc) => some (.ready (.inr pc))
  | some (.waiting h t fn) => some (.waiting h t (fun vs => .inr (fn vs)))

/-- Classification of a producer occurrence in the unified history. -/
def IsProdOcc (P : Nat) (twoChunks : Bool) (x : Occurrence) : Prop :=
  ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    x.owner = prod P r ch k ∧
    (x = .segment (prod P r ch k) ∅
          { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks r.val k.val (ch.val * P + p.val) } ∨
     x = .issued (prod P r ch k) ((gProdCounter r ch.val).head.emission (prod P r ch k)) ∨
     x = .segment (prod P r ch k) ∅ ∅ ∨
     x = .issued (prod P r ch k) ((gProdBarrier r ch.val).head.emission (prod P r ch k)) ∨
     x = .segment (prod P r ch k) ∅ {cntCell r.val ch.val})

/-- Classification of consumer occurrences in `fC.history` (used for clean `DirectHB` lifting). -/
def IsConsOccClean (P : Nat) (twoChunks : Bool) (x : Occurrence) : Prop :=
  (∃ (r : Fin 2) (p : Fin P), x.owner = cta r p) ∧
  (∀ q k m, x.access q k m → ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ cntCell r.val ch.val) ∧
  (∀ q k m, x.access q k m → k.writes = Bool.true →
    ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ gemmDoneCell r.val ch.val) ∧
  (∀ q k m, x.access q k m → k.writes = Bool.true →
    ∀ (r k' : Fin 2) (c : Fin (totalCols P twoChunks)), q ≠ gemmCell P twoChunks r.val k'.val c.val) ∧
  (∀ ae b, x.event? = some ae → ae.2.bump? = some b → b.counter.IsBarrier) ∧
  (∀ a t, x.event? ≠ some (a, .initiate t)) ∧
  (∀ a t s, x ≠ .delivered a t s) ∧
  (∀ ae p m, x.event? = some ae → ae.2.releaseOf? = some (.word p, m) →
    ∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), p = topkDoneCell r.val ch.val) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) k m,
    x.access (gemmDoneCell r.val ch.val) k m →
    ∃ p : Fin P, x.owner = cta r p ∧ m = .atomic .gpu .acquire)

theorem isProdOcc_no_bump {P : Nat} {twoChunks : Bool} {x : Occurrence}
    (hp : IsProdOcc P twoChunks x) : ∀ ae b, x.event? = some ae → ae.2.bump? ≠ some b := by
  intro ae b he hb
  rcases hp with ⟨r, ch, k, _, rfl | rfl | rfl | rfl | rfl⟩
  all_goals simp only [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission, Option.some.injEq] at he
  all_goals try cases he
  all_goals simp [Event.bump?] at hb

theorem isProdOcc_no_topk {P : Nat} {twoChunks : Bool} {x : Occurrence}
    (hp : IsProdOcc P twoChunks x) (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)) :
    ∀ k' m, ¬ x.access (topkDoneCell r'.val ch'.val) k' m := by
  rcases hp with ⟨r, ch, k, _, rfl | rfl | rfl | rfl | rfl⟩
  all_goals intro k' m hacc
  · cases k' <;> cases m <;> simp [Occurrence.access, topkDoneCell, gemmCell] at hacc
  · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, topkDoneCell, cntCell] at hacc
  · cases k' <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, Event.accesses, gProdBarrier, SiteEvent.emission, topkDoneCell, gemmDoneCell] at hacc
  · cases k' <;> cases m <;> simp [Occurrence.access, topkDoneCell, cntCell] at hacc

theorem isProdOcc_extendsRelease_topk {P : Nat} {twoChunks : Bool} {x : Occurrence}
    (hp : IsProdOcc P twoChunks x) (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)) :
    x.extendsRelease (.word (topkDoneCell r'.val ch'.val)) :=
  fun k' m hacc _ => False.elim (isProdOcc_no_topk hp r' ch' k' m hacc)

/-! ### Section 3: Compositional ghost state and reachable invariant `UniScaledInv` -/

/-- Ghost state coupling `unifiedScaledLaunch` to the projected `scaledLaunch` run. -/
structure UniScaledGhost (P : Nat) (twoChunks : Bool) where
  pStage : Fin 2 → Fin (chunkCount twoChunks) → Fin 2 → Nat
  cntCount : Fin 2 → Fin (chunkCount twoChunks) → Nat
  firstK : Fin 2 → Fin (chunkCount twoChunks) → Fin 2
  iStore : Fin 2 → Fin (chunkCount twoChunks) → Fin 2 → Nat
  iCnt : Fin 2 → Fin (chunkCount twoChunks) → Fin 2 → Nat
  iBar : Fin 2 → Fin (chunkCount twoChunks) → Nat
  iReset : Fin 2 → Fin (chunkCount twoChunks) → Nat
  schedC : Schedule
  fC : Config (ScaledPC twoChunks)
  cmap : Nat → Nat
  cStage : Fin 2 → Fin P → Nat
  cWaited : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Bool
  cWaitGemm : Fin 2 → Fin P → Fin (chunkCount twoChunks) → Nat

private def initUniScaledGhost (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (inp : Inputs P twoChunks) (init : DistState) : UniScaledGhost P twoChunks where
  pStage := fun _ _ _ => 0
  cntCount := fun _ _ => 0
  firstK := fun _ _ => 0
  iStore := fun _ _ _ => 0
  iCnt := fun _ _ _ => 0
  iBar := fun _ _ => 0
  iReset := fun _ _ => 0
  schedC := []
  fC := (scaledLaunch P hP twoChunks w).initial (scaledConsInit P twoChunks inp init)
  cmap := fun _ => 0
  cStage := fun _ _ => 0
  cWaited := fun _ _ _ => Bool.false
  cWaitGemm := fun _ _ _ => 0

/-- Reachable compositional invariant for `unifiedScaledLaunch P hP twoChunks persistent w`. -/
structure UniScaledInv (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (inp : Inputs P twoChunks) (init : DistState)
    (s : Config (UnifiedScaledPC twoChunks)) (g : UniScaledGhost P twoChunks) : Prop where
  pendingNil : s.pending = []
  consPendingNil : g.fC.pending = []
  runC : Run (scaledLaunch P hP twoChunks w)
    ((scaledLaunch P hP twoChunks w).initial (scaledConsInit P twoChunks inp init)) g.schedC g.fC
  pcDom : ∀ a, (s.pc a).isSome →
    (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
    (∃ (r : Fin 2) (p : Fin P), a = cta r p)
  pcProd : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    s.pc (prod P r ch k) = expectedProdCursor P r ch k (g.pStage r ch k)
  pcCons : ∀ (r : Fin 2) (p : Fin P), s.pc (cta r p) = liftConsCur (g.fC.pc (cta r p))
  prodView : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    (g.pStage r ch k = 0 →
      ProdGuard ch.val (s.mem.view (prod P r ch k)) ∧
      (s.mem.view (prod P r ch k)).regs .nat [] "tile_base" =
        some (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P)) ∧
      (s.mem.view (prod P r ch k)).regs .bf16 [P] "gemm_tile" =
        some (prodGemmTile P twoChunks inp r ch k)) ∧
    (g.pStage r ch k ≠ 3 → g.pStage r ch k ≠ 7 → ProdGuard ch.val (s.mem.view (prod P r ch k)))
  consLocal : ∀ (r : Fin 2) (p : Fin P), DistState.SameLocal (cta r p) s.mem g.fC.mem
  consGemmDoneConst : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    g.fC.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1
  consGemmConst : ∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)),
    g.fC.mem.cell (gemmCell P twoChunks r.val k.val c.val) = .of .bf16 (some (inp r k c))
  -- Consumer stage tracking (just enough to know reduceCell is BF16-ready at allreduce)
  cStageValid : ∀ (r : Fin 2) (p : Fin P), validStage twoChunks p (g.cStage r p)
  cPcEq : ∀ (r : Fin 2) (p : Fin P),
    g.fC.pc (cta r p) = expectedCursor P twoChunks r p (g.cStage r p)
  cGridCounter : ∀ r : Fin 2,
    Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace (RepairedSourceConsumer.gridBar r) =
      ((List.finRange P).map (fun p => arrCount (g.cStage r p))).sum
  cReduceVal : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 3 ≤ g.cStage r p →
    g.fC.mem.cell (reduceCell r.val (ch.val * P + p.val)) =
      .of .bf16 (some (inp r 0 (colOf P twoChunks ch p) + inp r 1 (colOf P twoChunks ch p)))
  cTopkVal : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    g.fC.mem.cell (topkDoneCell r.val ch.val) =
      if 16 * ch.val + 8 ≤ g.cStage r ⟨0, hP⟩ then .of .nat 1 else .of .nat 0
  cPhase1Mono : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (∃ p : Fin P, 16 * ch.val + 6 ≤ g.cStage r p) → ∀ q : Fin P, 16 * ch.val + 4 ≤ g.cStage r q
  cPollMono : ∀ (r src : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (if src.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ g.cStage r ⟨0, hP⟩ →
    16 * ch.val + 8 ≤ g.cStage src ⟨0, hP⟩
  cPhase2Mono : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (∃ p : Fin P, 16 * ch.val + 16 ≤ g.cStage r p) → ∀ q : Fin P, 16 * ch.val + 14 ≤ g.cStage r q
  -- Producer counter / flag / GEMM state
  cntBound : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), g.cntCount r ch ≤ 2
  cntInv : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (g.cntCount r ch = 0 → g.pStage r ch 0 ≤ 1 ∧ g.pStage r ch 1 ≤ 1) ∧
    (g.cntCount r ch = 1 →
      (g.pStage r ch (g.firstK r ch) = 2 ∨ g.pStage r ch (g.firstK r ch) = 3) ∧
      g.pStage r ch (flipFin2 (g.firstK r ch)) ≤ 1) ∧
    (g.cntCount r ch = 2 →
      (g.pStage r ch (g.firstK r ch) = 2 ∨ g.pStage r ch (g.firstK r ch) = 3) ∧
      4 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) ∧
      g.pStage r ch (flipFin2 (g.firstK r ch)) ≤ 7)
  cntCellVal : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    (g.cntCount r ch = 0 → s.mem.cell (cntCell r.val ch.val) = .of .nat 0) ∧
    (g.cntCount r ch = 1 → s.mem.cell (cntCell r.val ch.val) = .of .nat 1) ∧
    (g.cntCount r ch = 2 →
      s.mem.cell (cntCell r.val ch.val) =
        if g.pStage r ch (flipFin2 (g.firstK r ch)) = 7 then .of .int 0 else .of .nat 2)
  gemmDoneVal : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    s.mem.cell (gemmDoneCell r.val ch.val) =
      if g.cntCount r ch = 2 ∧ 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) then .of .nat 1 else .of .nat 0
  gemmCellVal : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    1 ≤ g.pStage r ch k →
    ∀ p : Fin P, s.mem.cell (gemmCell P twoChunks r.val k.val (ch.val * P + p.val)) =
      .of .bf16 (some (inp r k (colOf P twoChunks ch p)))
  cellAgreeOther : ∀ q : Addr,
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ cntCell r.val ch.val) →
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q ≠ gemmDoneCell r.val ch.val) →
    (∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)), q ≠ gemmCell P twoChunks r.val k.val c.val) →
    s.mem.cell q = g.fC.mem.cell q
  -- History embedding and witnesses
  cmapMono : ∀ i j, i < j → j < g.fC.history.length → g.cmap i < g.cmap j
  cmapBound : ∀ j, j < g.fC.history.length → g.cmap j < s.history.length
  cmapEq : ∀ j, j < g.fC.history.length → s.history[g.cmap j]? = g.fC.history[j]?
  histPart : ∀ (u : Nat) x, s.history[u]? = some x →
    (∃ j, j < g.fC.history.length ∧ u = g.cmap j ∧ IsConsOccClean P twoChunks x) ∨
    IsProdOcc P twoChunks x
  consHistClean : ∀ (j : Nat) x, g.fC.history[j]? = some x → IsConsOccClean P twoChunks x
  storeWit : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    1 ≤ g.pStage r ch k →
    g.iStore r ch k < s.history.length ∧
    s.history[g.iStore r ch k]? = some (.segment (prod P r ch k) ∅
      { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks r.val k.val (ch.val * P + p.val) })
  cntWit : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    2 ≤ g.pStage r ch k →
    g.iStore r ch k < g.iCnt r ch k ∧ g.iCnt r ch k < s.history.length ∧
    s.history[g.iCnt r ch k]? = some (.issued (prod P r ch k) ((gProdCounter r ch.val).head.emission (prod P r ch k)))
  cntOrder : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    g.cntCount r ch = 2 →
    g.iCnt r ch (g.firstK r ch) < g.iCnt r ch (flipFin2 (g.firstK r ch))
  barWit : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    g.cntCount r ch = 2 → 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) →
    g.iCnt r ch (flipFin2 (g.firstK r ch)) < g.iBar r ch ∧ g.iBar r ch < s.history.length ∧
    s.history[g.iBar r ch]? = some (.issued (prod P r ch (flipFin2 (g.firstK r ch)))
      ((gProdBarrier r ch.val).head.emission (prod P r ch (flipFin2 (g.firstK r ch)))))
  resetWit : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    g.cntCount r ch = 2 → g.pStage r ch (flipFin2 (g.firstK r ch)) = 7 →
    g.iBar r ch < g.iReset r ch ∧ g.iReset r ch < s.history.length ∧
    s.history[g.iReset r ch]? = some (.segment (prod P r ch (flipFin2 (g.firstK r ch))) ∅ {cntCell r.val ch.val})
  cntAccessOnly : ∀ u x (r : Fin 2) (ch : Fin (chunkCount twoChunks)) k' m,
    s.history[u]? = some x → x.access (cntCell r.val ch.val) k' m →
    (1 ≤ g.cntCount r ch ∧ u = g.iCnt r ch (g.firstK r ch)) ∨
    (g.cntCount r ch = 2 ∧ u = g.iCnt r ch (flipFin2 (g.firstK r ch))) ∨
    (g.cntCount r ch = 2 ∧ g.pStage r ch (flipFin2 (g.firstK r ch)) = 7 ∧ u = g.iReset r ch)
  gemmDoneWriteOnly : ∀ u x (r : Fin 2) (ch : Fin (chunkCount twoChunks)) k' m,
    s.history[u]? = some x → x.access (gemmDoneCell r.val ch.val) k' m → k'.writes = Bool.true →
    g.cntCount r ch = 2 ∧ 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) ∧ u = g.iBar r ch
  gemmWriteOnly : ∀ u x (r k : Fin 2) (ch : Fin (chunkCount twoChunks)) (p : Fin P) k' m,
    s.history[u]? = some x → x.access (gemmCell P twoChunks r.val k.val (ch.val * P + p.val)) k' m →
    k'.writes = Bool.true →
    1 ≤ g.pStage r ch k ∧ u = g.iStore r ch k
  consWaitWit : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    g.cWaited r p ch = Bool.true →
    g.cntCount r ch = 2 ∧ 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) ∧
    g.iBar r ch < g.cWaitGemm r p ch ∧ g.cWaitGemm r p ch < s.history.length ∧
    s.history[g.cWaitGemm r p ch]? = some (.issued (cta r p) ((gWaitGemmS r ch.val).head.emission (cta r p)))
  consLocalReduceReady : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    16 * ch.val + 2 ≤ g.cStage r p → g.cWaited r p ch = Bool.true
  consGemmReadOrdered : ∀ u x (r k : Fin 2) (ch : Fin (chunkCount twoChunks)) (p : Fin P) k' m,
    s.history[u]? = some x → x.access (gemmCell P twoChunks r.val k.val (ch.val * P + p.val)) k' m →
    k'.writes = Bool.false →
    g.cWaited r p ch = Bool.true ∧ g.cWaitGemm r p ch < u ∧ x.program? = some (cta r p)
  consGuardReady : ∀ (r : Fin 2) (p : Fin P) pc,
    g.fC.pc (cta r p) = some (.ready pc) →
    activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (g.fC.mem.view (cta r p))
  consGuardWaiting : ∀ (r : Fin 2) (p : Fin P) h t fn,
    g.fC.pc (cta r p) = some (.waiting h t fn) →
    t = [] ∧
    ∃ pc g0, activePC p pc = Bool.true ∧
      fixedGroup P twoChunks r p pc = some g0 ∧
      h = g0.head.emission (cta r p) ∧
      (∀ vs, fn vs = fixedCont p pc) ∧
      activePC p (fixedCont p pc) = Bool.true ∧
      CutGuard P twoChunks r p (fixedCont p pc) (g.fC.mem.view (cta r p))

theorem prod_both_stored_of_cnt2 {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (hc2 : g.cntCount r ch = 2) (k : Fin 2) :
    2 ≤ g.pStage r ch k := by
  have h2 := (hi.cntInv r ch).2.2 hc2
  rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | rfl <;> omega

private theorem cons_reduce_ready {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks))
    (h16 : 16 * ch.val + 16 ≤ g.cStage r p) (src : Fin 2) :
    g.fC.mem.cell (reduceCell src.val (ch.val * P + p.val)) =
      .of .bf16 (some (inp src 0 (colOf P twoChunks ch p) + inp src 1 (colOf P twoChunks ch p))) := by
  have h0_14 := hi.cPhase2Mono r ch ⟨p, h16⟩ ⟨0, hP⟩
  have hpoll : (if src.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ g.cStage r ⟨0, hP⟩ := by
    fin_cases src <;> simp <;> omega
  have hsrc_8 := hi.cPollMono r src ch hpoll
  have hsrc_p_4 := hi.cPhase1Mono src ch ⟨⟨0, hP⟩, by omega⟩ p
  exact hi.cReduceVal src p ch (by omega)

private theorem uniScaledInv_init {P : Nat} (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init) :
    UniScaledInv P hP twoChunks persistent w inp init
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init)
      (initUniScaledGhost P hP twoChunks w inp init) where
  pendingNil := rfl
  consPendingNil := rfl
  runC := Run.nil _
  pcDom a ha := by
    have hsome : ((unifiedScaledLaunch P hP twoChunks persistent w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (unifiedScaledLaunch P hP twoChunks persistent w).start a <;> simp [hs] at ha ⊢
    exact (unifiedScaledLaunch_start_iff P hP twoChunks persistent w a).mp hsome
  pcProd r ch k := by simp [Launch.initial, unifiedScaledLaunch_start_prod, initUniScaledGhost, expectedProdCursor]
  pcCons r p := by simp [Launch.initial, unifiedScaledLaunch_start_cta, scaledLaunch_start_cta, initUniScaledGhost, liftConsCur]
  prodView r ch k := by
    have h := prodStartGuard_of_validInit hv r ch k
    exact ⟨fun _ => ⟨h.1.1, h.2.1, h.2.2⟩, fun _ _ => h.1.1⟩
  consLocal r p := scaledConsInit_sameLocal P twoChunks inp init (cta r p)
  consGemmDoneConst r ch := scaledConsInit_gemmDone P twoChunks inp init r ch
  consGemmConst r k c := scaledConsInit_gemmCell hP twoChunks inp init r k c
  cStageValid r p := by
    refine ⟨?_, fun _ => ⟨by simp [initUniScaledGhost], by simp [initUniScaledGhost]⟩⟩
    cases twoChunks <;> simp [initUniScaledGhost, finalStage, chunkCount]
  cPcEq r p := by simp [initUniScaledGhost, Launch.initial, scaledLaunch_start_cta, expectedCursor]
  cGridCounter r := by
    have h0 : Counter.value (scaledLaunch P hP twoChunks w).initialCount [] (RepairedSourceConsumer.gridBar r) = 0 := by
      fin_cases r <;> rfl
    change Counter.value (scaledLaunch P hP twoChunks w).initialCount [] (RepairedSourceConsumer.gridBar r) = _
    rw [h0]; exact (finRange_sum_eq_zero _ (fun _ => rfl)).symm
  cReduceVal _ _ _ h := by simp [initUniScaledGhost] at h
  cTopkVal r ch := by
    simp only [initUniScaledGhost, Launch.initial]
    have hneg : ¬ 16 * ch.val + 8 ≤ 0 := by omega
    rw [if_neg hneg]
    exact (scaledConsInit_validInit hP hv).2.2.2.1 r ch
  cPhase1Mono _ _ := by rintro ⟨_, h⟩; simp [initUniScaledGhost] at h
  cPollMono _ src _ h := by simp [initUniScaledGhost] at h; split at h <;> omega
  cPhase2Mono _ _ := by rintro ⟨_, h⟩; simp [initUniScaledGhost] at h
  cntBound _ _ := Nat.zero_le _
  cntInv _ _ := ⟨fun _ => ⟨Nat.zero_le _, Nat.zero_le _⟩, fun h => by simp [initUniScaledGhost] at h,
                 fun h => by simp [initUniScaledGhost] at h⟩
  cntCellVal r ch := ⟨fun _ => hv.2.2.2.1 r ch, fun h => by simp [initUniScaledGhost] at h,
                      fun h => by simp [initUniScaledGhost] at h⟩
  gemmDoneVal r ch := by simp [initUniScaledGhost]; exact hv.2.2.2.2.1 r ch
  gemmCellVal _ _ _ h := by simp [initUniScaledGhost] at h
  cellAgreeOther q h1 h2 h3 := (scaledConsInit_other hP twoChunks inp init h2 h3).symm
  cmapMono _ _ _ h := by simp [initUniScaledGhost, Launch.initial] at h
  cmapBound _ h := by simp [initUniScaledGhost, Launch.initial] at h
  cmapEq _ h := by simp [initUniScaledGhost, Launch.initial] at h
  histPart _ _ h := by simp [Launch.initial] at h
  consHistClean _ _ h := by simp [initUniScaledGhost, Launch.initial] at h
  storeWit _ _ _ h := by simp [initUniScaledGhost] at h
  cntWit _ _ _ h := by simp [initUniScaledGhost] at h
  cntOrder _ _ h := by simp [initUniScaledGhost] at h
  barWit _ _ h _ := by simp [initUniScaledGhost] at h
  resetWit _ _ h _ := by simp [initUniScaledGhost] at h
  cntAccessOnly _ _ _ _ _ _ h := by simp [Launch.initial] at h
  gemmDoneWriteOnly _ _ _ _ _ _ h := by simp [Launch.initial] at h
  gemmWriteOnly _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  consWaitWit _ _ _ h := by simp [initUniScaledGhost] at h
  consLocalReduceReady _ _ _ h := by simp [initUniScaledGhost] at h
  consGemmReadOrdered _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  consGuardReady r p pc h := by
    simp only [initUniScaledGhost, Launch.initial, scaledLaunch_start_cta, Option.some.injEq,
      VeriTile.Dist.Cursor.ready.injEq] at h
    cases h
    exact ⟨rfl, scaled_initView_of_validInit (scaledConsInit_validInit hP hv) r p⟩
  consGuardWaiting r p _ _ _ h := by
    simp [initUniScaledGhost, Launch.initial, scaledLaunch_start_cta] at h

/-! ### Section 4: Step preservation (`uniScaledInv_step`) -/

private theorem cutGuard_of_sameLocal' {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    CutGuard P twoChunks r p pc (σ₁.view (cta r p)) ↔
      CutGuard P twoChunks r p pc (σ₂.view (cta r p)) := by
  cases pc <;> simp only [CutGuard, initView_of_sameLocal hl, coreView_of_sameLocal hl]

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at *
  have h' := congrArg (fun b => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h'; exact h'.symm

private theorem sameLocal_trans' {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  dsimp only at h1'; exact h1'.trans h2

private theorem regs_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : (σ₁.view a).regs = (σ₂.view a).regs := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  simpa using congrArg BlockState.regs hl'

private theorem run_snoc {Q : Type} {l : Launch Q} {s t u : Config Q} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st0 _ ih => exact .cons st0 (ih st)

private theorem initialCount_scaled_eq (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) :
    (unifiedScaledLaunch P hP twoChunks persistent w).initialCount =
      (scaledLaunch P hP twoChunks w).initialCount := by
  funext c; cases c <;> rfl

private theorem fireGroup_singleton' {Q : Type} {l : Launch Q} {a : Agent} {m final : Machine}
    {e : Emission} {vs} (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl, rfl⟩

private theorem list_getElem?_snoc_lt {α : Type} {l : List α} {x : α} {u : Nat} (hu : u < l.length) :
    (l ++ [x])[u]? = l[u]? := List.getElem?_append_left hu

private theorem list_getElem?_snoc_self {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by simp

private theorem list_getElem?_snoc_cases {α : Type} {l : List α} {x y : α} {u : Nat}
    (h : (l ++ [x])[u]? = some y) :
    (u < l.length ∧ l[u]? = some y) ∨ (u = l.length ∧ y = x) := by
  have hlt : u < l.length + 1 := by
    by_contra hge
    rw [List.getElem?_eq_none (by simp; omega)] at h; cases h
  by_cases hu : u < l.length
  · rw [List.getElem?_append_left hu] at h; exact Or.inl ⟨hu, h⟩
  · have heq : u = l.length := by omega
    subst heq; rw [list_getElem?_snoc_self] at h
    exact Or.inr ⟨rfl, (Option.some.inj h).symm⟩

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (e : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [e]) c =
      match e.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value; rw [List.foldl_append]; rfl

private theorem gridBar_ne {r₁ r₂ : Fin 2} (hne : r₁ ≠ r₂) :
    RepairedSourceConsumer.gridBar r₁ ≠ RepairedSourceConsumer.gridBar r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> first | exact False.elim (hne rfl) | decide

theorem counter_value_eq_of_cmap {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g) (r : Fin 2) :
    Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace
      (RepairedSourceConsumer.gridBar r) =
    Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace
      (RepairedSourceConsumer.gridBar r) := by
  have hbarInit : (unifiedScaledLaunch P hP twoChunks persistent w).initialCount (RepairedSourceConsumer.gridBar r) = 0 := by
    fin_cases r <;> rfl
  have hbarInitC : (scaledLaunch P hP twoChunks w).initialCount (RepairedSourceConsumer.gridBar r) = 0 := by
    fin_cases r <;> rfl
  have val_eq_count : ∀ (tr : Trace) (c : Counter),
      (∀ ae ∈ tr, ∀ b, ae.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1) →
      Counter.value (fun _ => 0) tr c = tr.countP (fun ae => decide (ae.2.bump?.map Bump.counter = some c)) := by
    intro tr c hall
    have go : ∀ (l : Trace) (acc : Nat),
        (∀ ae ∈ l, ∀ b, ae.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1) →
        l.foldl (fun n ae => match ae.2.bump? with
          | some b => if b.counter = c then b.op.apply n b.amount else n
          | none => n) acc =
        acc + l.countP (fun ae => decide (ae.2.bump?.map Bump.counter = some c)) := by
      intro l; induction l with
      | nil => intro acc _; simp
      | cons ae tl ih =>
        intro acc hl
        simp only [List.foldl_cons, List.countP_cons]
        rw [ih _ (fun y hy => hl y (List.mem_cons_of_mem ae hy))]
        cases hb : ae.2.bump? with
        | none => simp
        | some b =>
          by_cases hbc : b.counter = c
          · obtain ⟨hop, hamt⟩ := hl ae (List.mem_cons_self ..) b hb hbc
            simp only [hbc, hop, hamt, ↓reduceIte, SignalOp.apply]
            have hdec : decide (Option.map Bump.counter (some b) = some c) = Bool.true := by simp [hbc]
            rw [hdec]; simp only [↓reduceIte, Nat.add_assoc, Nat.add_comm]
          · simp [hbc]
    simpa [Counter.value] using go tr 0 hall
  have hC_bumps : ∀ ae ∈ g.fC.trace, ∀ b, ae.2.bump? = some b → b.counter = RepairedSourceConsumer.gridBar r →
      b.op = .add ∧ b.amount = 1 := by
    intro ae hae b hb hbc
    have hrost := (scaled_sound P hP twoChunks w).rosters _ _ _ hi.runC
    obtain ⟨pre, post, heq⟩ := List.append_of_mem hae
    have hrb := (hrost pre ae post heq (RepairedSourceConsumer.gridBar r) (by fin_cases r <;> trivial)).1 b hb hbc
    rcases hrb with ⟨_, _, _, _, _, _, hbeq, _⟩; cases hbeq; exact ⟨rfl, rfl⟩
  have hS_bumps : ∀ ae ∈ s.trace, ∀ b, ae.2.bump? = some b → b.counter = RepairedSourceConsumer.gridBar r →
      b.op = .add ∧ b.amount = 1 := by
    intro ae hae b hb hbc
    obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
    obtain ⟨u, hu, hxu⟩ := List.getElem_of_mem hx
    rcases hi.histPart u x (by rw [List.getElem?_eq_getElem hu, hxu]) with ⟨j, hj, rfl, _⟩ | hprod
    · have hxj : g.fC.history[j]? = some x := (hi.cmapEq j hj).symm.trans (by rw [List.getElem?_eq_getElem hu, hxu])
      exact hC_bumps ae (List.mem_filterMap.mpr ⟨x, List.mem_of_getElem? hxj, hxe⟩) b hb hbc
    · exact False.elim (isProdOcc_no_bump hprod ae b hxe hb)
  have hvalS : Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace
      (RepairedSourceConsumer.gridBar r) =
      s.trace.countP (fun ae => decide (ae.2.bump?.map Bump.counter = some (RepairedSourceConsumer.gridBar r))) := by
    have hEq : Counter.value (unifiedScaledLaunch P hP twoChunks persistent w).initialCount s.trace (RepairedSourceConsumer.gridBar r) =
        Counter.value (fun _ => 0) s.trace (RepairedSourceConsumer.gridBar r) := by unfold Counter.value; rw [hbarInit]
    rw [hEq]; exact val_eq_count s.trace (RepairedSourceConsumer.gridBar r) hS_bumps
  have hvalC : Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace
      (RepairedSourceConsumer.gridBar r) =
      g.fC.trace.countP (fun ae => decide (ae.2.bump?.map Bump.counter = some (RepairedSourceConsumer.gridBar r))) := by
    have hEq : Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace (RepairedSourceConsumer.gridBar r) =
        Counter.value (fun _ => 0) g.fC.trace (RepairedSourceConsumer.gridBar r) := by unfold Counter.value; rw [hbarInitC]
    rw [hEq]; exact val_eq_count g.fC.trace (RepairedSourceConsumer.gridBar r) hC_bumps
  rw [hvalS, hvalC]
  let pred : Occurrence → Bool := fun x =>
    match x.event? with
    | some ae => decide (ae.2.bump?.map Bump.counter = some (RepairedSourceConsumer.gridBar r))
    | none => Bool.false
  have hcp : ∀ (h : History),
      (h.filterMap Occurrence.event?).countP (fun ae => decide (ae.2.bump?.map Bump.counter = some (RepairedSourceConsumer.gridBar r))) =
      h.countP pred := by
    intro h; induction h with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.filterMap_cons]
      cases hx : x.event? with
      | none =>
        have hp : pred x = Bool.false := by simp [pred, hx]
        simp only [List.countP_cons, hp, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        exact ih
      | some ae =>
        have hp : pred x = decide (ae.2.bump?.map Bump.counter = some (RepairedSourceConsumer.gridBar r)) := by
          simp [pred, hx]
        simp only [List.countP_cons, hp, ih]
  change (s.history.filterMap Occurrence.event?).countP _ = (g.fC.history.filterMap Occurrence.event?).countP _
  rw [hcp, hcp]
  have hcount_fin : ∀ (h : History), h.countP pred =
      ((List.finRange h.length).filter (fun i => pred (h[i.val]))).length := by
    intro h; induction h with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.countP_cons, List.length_cons, List.finRange_succ, List.filter_cons,
        Fin.val_zero, List.getElem_cons_zero]
      have hmap : ((List.finRange xs.length).map Fin.succ).filter (fun i => pred ((x :: xs)[i.val])) =
          ((List.finRange xs.length).filter (fun i => pred (xs[i.val]))).map Fin.succ := by
        rw [List.filter_map]; rfl
      rw [hmap]
      by_cases hpx : pred x = Bool.true <;> simp [hpx, List.length_map, ih]
  rw [hcount_fin s.history, hcount_fin g.fC.history]
  have hcard : ∀ {α : Type} (l : List α) [DecidableEq α], l.Nodup → l.length = l.toFinset.card :=
    fun l _ hnd => (List.toFinset_card_of_nodup hnd).symm
  rw [hcard _ ((List.nodup_finRange _).filter _), hcard _ ((List.nodup_finRange _).filter _)]
  symm
  apply Finset.card_bij (fun (j : Fin g.fC.history.length) _ => ⟨g.cmap j.val, hi.cmapBound j.val j.isLt⟩)
  · intro j hj
    simp only [List.mem_toFinset, List.mem_filter, List.mem_finRange, true_and] at hj ⊢
    have heq := hi.cmapEq j.val j.isLt
    rw [List.getElem?_eq_getElem (hi.cmapBound j.val j.isLt), List.getElem?_eq_getElem j.isLt, Option.some.injEq] at heq
    rw [heq]; exact hj
  · intro j₁ _ j₂ _ heq
    have hval : g.cmap j₁.val = g.cmap j₂.val := congrArg Fin.val heq
    apply Fin.ext; by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · exact Nat.ne_of_lt (hi.cmapMono j₁.val j₂.val hlt j₂.isLt) hval
    · exact Nat.ne_of_gt (hi.cmapMono j₂.val j₁.val hgt j₁.isLt) hval
  · intro u hu
    simp only [List.mem_toFinset, List.mem_filter, List.mem_finRange, true_and] at hu
    rcases hi.histPart u.val (s.history[u.val]) (List.getElem?_eq_getElem u.isLt) with ⟨j, hj, huj, _⟩ | hprod
    · refine ⟨⟨j, hj⟩, ?_, Fin.ext huj.symm⟩
      simp only [List.mem_toFinset, List.mem_filter, List.mem_finRange, true_and]
      have heq := hi.cmapEq j hj
      rw [← huj, List.getElem?_eq_getElem u.isLt, List.getElem?_eq_getElem hj, Option.some.injEq] at heq
      rw [← heq]; exact hu
    · exfalso; simp only [pred] at hu
      cases hxe : (s.history[u.val]).event? with
      | none => rw [hxe] at hu; cases hu
      | some ae =>
        rw [hxe] at hu
        cases hb : ae.2.bump? with
        | none => simp [hb] at hu
        | some b => exact isProdOcc_no_bump hprod ae b hxe hb

private theorem not_inFlight_of_clean {h : History}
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
      rw [heq] at hxe; exact hno x hx ae.1 t hxe
    omega
  omega

private theorem uni_no_initiate {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g) :
    ∀ x ∈ s.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
  intro x hx a t
  obtain ⟨u, hu, rfl⟩ := List.getElem_of_mem hx
  rcases hi.histPart u s.history[u] (List.getElem?_eq_getElem hu) with ⟨_, _, _, hc⟩ | hp
  · exact hc.2.2.2.2.2.1 a t
  · rcases hp with ⟨r, ch, k, _, h | h | h | h | h⟩ <;> rw [h] <;>
      simp [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission]

theorem cons_no_initiate {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g) :
    ∀ x ∈ g.fC.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
  intro x hx a t
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hx
  exact (hi.consHistClean j g.fC.history[j] (List.getElem?_eq_getElem hj)).2.2.2.2.2.1 a t

/-- Classify consumer stage when `g.fC.pc (cta r p) = some (.ready cpc)`. -/
theorem cStage_of_ready {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P} {st : Nat}
    {cpc : ScaledPC twoChunks} (hv : validStage twoChunks p st)
    (heq : expectedCursor P twoChunks r p st = some (.ready cpc)) :
    (st = 0 ∧ cpc = .start) ∨
    (∃ ch : Fin (chunkCount twoChunks),
      (st = 16 * ch.val + 2 ∧ cpc = .inChunk ch .localReduce) ∨
      (st = 16 * ch.val + 4 ∧ cpc = .inChunk ch .preWait) ∨
      (st = 16 * ch.val + 6 ∧ cpc = .inChunk ch .afterPre) ∨
      (st = 16 * ch.val + 8 ∧ cpc = .inChunk ch .poll0 ∧ p.val = 0) ∨
      (st = 16 * ch.val + 10 ∧ cpc = .inChunk ch .poll1 ∧ p.val = 0) ∨
      (st = 16 * ch.val + 12 ∧ cpc = .inChunk ch .postArrive ∧ p.val = 0) ∨
      (st = 16 * ch.val + 14 ∧ cpc = .inChunk ch .postWait) ∨
      (st = 16 * ch.val + 16 ∧ cpc = .inChunk ch .allreduce)) := by
  rcases hv with ⟨hle, hnp⟩
  cases twoChunks
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> simp [expectedCursor] at heq
    all_goals subst heq
    · exact Or.inl ⟨rfl, rfl⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inl ⟨rfl, rfl⟩⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩⟩)))⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩⟩)))))⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩⟩)))))⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))))⟩
    · exact Or.inr ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))))))⟩
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> simp [expectedCursor] at heq
    all_goals subst heq
    · exact Or.inl ⟨rfl, rfl⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inl ⟨rfl, rfl⟩⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩⟩)))⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩⟩)))))⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩⟩)))))⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))))⟩
    · exact Or.inr ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))))))⟩
    · exact Or.inr ⟨ch1, Or.inl ⟨rfl, rfl⟩⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).2 ⟨by omega, by omega⟩⟩)))⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).2 ⟨by omega, by omega⟩⟩)))))⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by by_contra h; exact (hnp h).2 ⟨by omega, by omega⟩⟩)))))⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))))⟩
    · exact Or.inr ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))))))⟩

/-- Classify consumer stage when `g.fC.pc (cta r p) = some (.waiting h t fn)`. -/
theorem cStage_of_waiting {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P} {st : Nat}
    {h : Emission} {t : List Emission} {fn : List (Option MemCell) → ScaledPC twoChunks}
    (hv : validStage twoChunks p st)
    (heq : expectedCursor P twoChunks r p st = some (.waiting h t fn)) :
    ∃ ch : Fin (chunkCount twoChunks),
      (st = 16 * ch.val + 1 ∧ h = (gWaitGemmS r ch.val).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .localReduce) ∨
      (st = 16 * ch.val + 3 ∧ h = (RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .preWait) ∨
      (st = 16 * ch.val + 5 ∧ h = (RepairedSourceConsumer.gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .afterPre) ∨
      (st = 16 * ch.val + 7 ∧ p.val = 0 ∧ h = (gStoreTopkS r ch.val).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .poll0) ∨
      (st = 16 * ch.val + 9 ∧ p.val = 0 ∧ h = (gPollTopkS 0 ch.val).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .poll1) ∨
      (st = 16 * ch.val + 11 ∧ p.val = 0 ∧ h = (gPollTopkS 1 ch.val).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .postArrive) ∨
      (st = 16 * ch.val + 13 ∧ h = (RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .postWait) ∨
      (st = 16 * ch.val + 15 ∧ h = (RepairedSourceConsumer.gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p) ∧ t = [] ∧ ∀ vs, fn vs = .inChunk ch .allreduce) := by
  rcases hv with ⟨hle, hnp⟩
  cases twoChunks
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> simp [expectedCursor] at heq
    all_goals rcases heq with ⟨rfl, rfl, rfl⟩
    · exact ⟨ch0 Bool.false, Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩)⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inl ⟨rfl, by simp [ch0], rfl, fun _ => rfl⟩))⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))))⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))))⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩))))))⟩
    · exact ⟨ch0 Bool.false, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, fun _ => rfl⟩))))))⟩
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> simp [expectedCursor] at heq
    all_goals rcases heq with ⟨rfl, rfl, rfl⟩
    · exact ⟨ch0 Bool.true, Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩)⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inl ⟨rfl, by simp [ch0], rfl, fun _ => rfl⟩))⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))))⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).1 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))))⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩))))))⟩
    · exact ⟨ch0 Bool.true, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, fun _ => rfl⟩))))))⟩
    · exact ⟨ch1, Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩⟩
    · exact ⟨ch1, Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩)⟩
    · exact ⟨ch1, Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩))⟩
    · exact ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).2 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))⟩
    · exact ⟨ch1, Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).2 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))))⟩
    · exact ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, by by_contra h; exact (hnp h).2 ⟨by omega, by omega⟩, rfl, rfl, fun _ => rfl⟩)))))⟩
    · exact ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩))))))⟩
    · exact ⟨ch1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, fun _ => rfl⟩))))))⟩

/-- Helper: consumer segment step from `s.mem` projects cleanly to a consumer step from `g.fC.mem`. -/
theorem cons_segment_project {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {p : Fin P} {cpc : ScaledPC twoChunks} {σ' : DistState}
    (hatC : g.fC.pc (cta r p) = some (.ready cpc))
    (hrunS : (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).run s.mem = some σ') :
    ∃ σC',
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).run g.fC.mem = some σC' ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads s.mem =
        (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads g.fC.mem ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes s.mem =
        (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc s.mem) =
        (((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc g.fC.mem) ∧
      DistState.SameLocal (cta r p) σ' σC' ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a s.mem σ' ∧ DistState.SameLocal a g.fC.mem σC') ∧
      (∀ q, q ∉ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem →
        σ'.cell q = s.mem.cell q ∧ σC'.cell q = g.fC.mem.cell q) ∧
      (∀ q, q ∈ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem →
        σ'.cell q = σC'.cell q) ∧
      (∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), gemmDoneCell r'.val ch'.val ∉ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem) ∧
      (∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), cntCell r'.val ch'.val ∉ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem) ∧
      (∀ (r' k' : Fin 2) (c' : Fin (totalCols P twoChunks)), gemmCell P twoChunks r'.val k'.val c'.val ∉ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem) ∧
      (∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), topkDoneCell r'.val ch'.val ∉ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem) ∧
      (∀ ch, cpc = .inChunk ch .localReduce →
        σC'.cell (reduceCell r.val (ch.val * P + p.val)) =
          .of .bf16 (some (inp r 0 (colOf P twoChunks ch p) + inp r 1 (colOf P twoChunks ch p))) ∧
        ∀ q, q ≠ reduceCell r.val (ch.val * P + p.val) → σC'.cell q = g.fC.mem.cell q) ∧
      ((∀ ch, cpc ≠ .inChunk ch .localReduce) →
        ∀ r' off, σC'.cell (reduceCell r' off) = g.fC.mem.cell (reduceCell r' off)) ∧
      IsConsOccClean P twoChunks (.segment (cta r p)
        ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads g.fC.mem)
        ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem)) ∧
      (∀ (r' k' : Fin 2) (ch' : Fin (chunkCount twoChunks)) (p' : Fin P) k0 m0,
        (Occurrence.segment (cta r p)
          ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads g.fC.mem)
          ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem)).access
          (gemmCell P twoChunks r'.val k'.val (ch'.val * P + p'.val)) k0 m0 →
        k0.writes = Bool.false → r' = r ∧ p' = p ∧ g.cWaited r' p' ch' = Bool.true ∧ g.cWaitGemm r' p' ch' < s.history.length) := by
  obtain ⟨hact, hgC⟩ := hi.consGuardReady r p cpc hatC
  have hgS : CutGuard P twoChunks r p cpc (s.mem.view (cta r p)) :=
    (cutGuard_of_sameLocal' (hi.consLocal r p)).mpr hgC
  have hfs := (scaled_sound P hP twoChunks w).footprints (cta r p) cpc
  have hagent : (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).agent = cta r p := by
    rw [scaledLaunch_program_cta]; rfl
  have hnxEq : ((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc s.mem =
      ((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc g.fC.mem := by
    rw [scaled_prog_next_of_guard (hP := hP) (w := w) hact hgS,
        scaled_prog_next_of_guard (hP := hP) (w := w) hact hgC]
  have hstCase := cStage_of_ready (hi.cStageValid r p) ((hi.cPcEq r p).symm.trans hatC)
  by_cases hloc : ∃ ch : Fin (chunkCount twoChunks), cpc = .inChunk ch .localReduce
  · rcases hloc with ⟨ch, rfl⟩
    have hstEq : g.cStage r p = 16 * ch.val + 2 := by
      rcases hstCase with ⟨_, h⟩ | ⟨ch', h | h | h | h | h | h | h | h⟩
      · cases h
      · cases h.2; exact h.1
      · cases h.2
      · cases h.2
      · cases h.2.1
      · cases h.2.1
      · cases h.2.1
      · cases h.2
      · cases h.2
    have hwait := hi.consLocalReduceReady r p ch (by omega)
    obtain ⟨hc2, _, _, hcwLt, _⟩ := hi.consWaitWit r p ch hwait
    have h0S : s.mem.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) =
        .of .bf16 (some (inp r 0 (colOf P twoChunks ch p))) :=
      hi.gemmCellVal r ch 0 (by have := prod_both_stored_of_cnt2 hi r ch hc2 0; omega) p
    have h1S : s.mem.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) =
        .of .bf16 (some (inp r 1 (colOf P twoChunks ch p))) :=
      hi.gemmCellVal r ch 1 (by have := prod_both_stored_of_cnt2 hi r ch hc2 1; omega) p
    have h0C := hi.consGemmConst r 0 (colOf P twoChunks ch p)
    have h1C := hi.consGemmConst r 1 (colOf P twoChunks ch p)
    obtain ⟨σS1, hrunS1, hreadsS1, hwritesS1, _, _, _, _, _⟩ :=
      scaled_cut_segment_localReduce (hP := hP) (w := w) hgS h0S h1S
    obtain ⟨σC1, hrunC1, hreadsC1, hwritesC1, _, hredValC, hframeC, _, _⟩ :=
      scaled_cut_segment_localReduce (hP := hP) (w := w) hgC h0C h1C
    have hagReads : DistState.AgreesOn
        ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)).reads s.mem)
        s.mem g.fC.mem := by
      rw [hreadsS1]; intro q hq
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with rfl | rfl
      · exact h0S.trans h0C.symm
      · exact h1S.trans h1C.symm
    obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine s.mem g.fC.mem hagReads (by rw [hagent]; exact hi.consLocal r p)
    obtain ⟨σC', hrunC', hagW, hlocW⟩ := hdet σ' hrunS
    have hσCEq : σC' = σC1 := Option.some.inj (hrunC'.symm.trans hrunC1)
    subst hσCEq
    have hlocOtherS := (scaled_segment_preserves_guard (hP := hP) (w := w) hrunS).2.2.2.1
    have hlocOtherC := (scaled_segment_preserves_guard (hP := hP) (w := w) hrunC').2.2.2.1
    refine ⟨σC', hrunC', hrEq.symm, hwEq.symm, hnxEq, by rw [← hagent]; exact hlocW,
      fun a hne => ⟨hlocOtherS a hne, hlocOtherC a hne⟩,
      fun q hq => ⟨hfs.frame s.mem σ' hrunS q (by rw [← hwEq]; exact hq), hfs.frame g.fC.mem σC' hrunC' q hq⟩,
      fun q hq => hagW q (by rw [← hwEq]; exact hq),
      fun _ _ h => (by rw [hwritesC1] at h; simp [reduceCell, gemmDoneCell] at h),
      fun _ _ h => (by rw [hwritesC1] at h; simp [reduceCell, cntCell] at h),
      fun _ _ _ h => (by rw [hwritesC1] at h; simp [reduceCell, gemmCell] at h),
      fun _ _ h => (by rw [hwritesC1] at h; simp [reduceCell, topkDoneCell] at h),
      fun ch' hch' => by cases hch'; exact ⟨hredValC, hframeC⟩,
      fun h => False.elim (h ch rfl), ?_, ?_⟩
    · rw [hreadsC1, hwritesC1]
      refine ⟨⟨r, p, rfl⟩,
        fun q k0 m0 ha r' ch' hq => (by
          subst hq; cases k0 <;> cases m0 <;> simp [Occurrence.access, gemmCell, reduceCell, cntCell] at ha),
        fun q k0 m0 ha hw' r' ch' hq => (by
          subst hq; cases k0 <;> cases m0 <;> simp [Occurrence.access, AccessKind.writes, reduceCell, gemmDoneCell] at ha hw'),
        fun q k0 m0 ha hw' r' k' c' hq => (by
          subst hq; cases k0 <;> cases m0 <;> simp [Occurrence.access, AccessKind.writes, reduceCell, gemmCell] at ha hw'),
        fun ae b he => (by simp [Occurrence.event?] at he),
        fun a t he => (by simp [Occurrence.event?] at he),
        fun a t s0 h => (by cases h),
        fun ae c m he => (by simp [Occurrence.event?] at he),
        fun r' ch' k0 m0 ha => (by cases k0 <;> cases m0 <;> simp [Occurrence.access, gemmCell, reduceCell, gemmDoneCell] at ha)⟩
    · intro r' k' ch' p' k0 m0 ha hnw
      rw [hreadsC1, hwritesC1] at ha
      cases k0 <;> cases m0 <;> simp only [Occurrence.access, AccessKind.writes, Set.mem_insert_iff, Set.mem_singleton_iff] at ha hnw
      · rcases ha with h1 | h2
        · obtain ⟨rfl, _, rfl, rfl⟩ := gemmCell_inj hP (k₁ := 0) h1.symm; exact ⟨rfl, rfl, hwait, hcwLt⟩
        · obtain ⟨rfl, _, rfl, rfl⟩ := gemmCell_inj hP (k₁ := 1) h2.symm; exact ⟨rfl, rfl, hwait, hcwLt⟩
      · exact False.elim (Bool.noConfusion hnw)
  · by_cases hall : ∃ ch : Fin (chunkCount twoChunks), cpc = .inChunk ch .allreduce
    · rcases hall with ⟨ch, rfl⟩
      have hstEq : g.cStage r p = 16 * ch.val + 16 := by
        rcases hstCase with ⟨_, h⟩ | ⟨ch', h | h | h | h | h | h | h | h⟩
        · cases h
        · cases h.2
        · cases h.2
        · cases h.2
        · cases h.2.1
        · cases h.2.1
        · cases h.2.1
        · cases h.2
        · cases h.2; exact h.1
      have h0C := cons_reduce_ready hi r p ch (by omega) 0
      have h1C := cons_reduce_ready hi r p ch (by omega) 1
      have h0S : s.mem.cell (reduceCell 0 (ch.val * P + p.val)) =
          .of .bf16 (some (inp 0 0 (colOf P twoChunks ch p) + inp 0 1 (colOf P twoChunks ch p))) :=
        (hi.cellAgreeOther _ (fun _ _ h => by simp [reduceCell, cntCell] at h)
          (fun _ _ h => by simp [reduceCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [reduceCell, gemmCell] at h)).trans h0C
      have h1S : s.mem.cell (reduceCell 1 (ch.val * P + p.val)) =
          .of .bf16 (some (inp 1 0 (colOf P twoChunks ch p) + inp 1 1 (colOf P twoChunks ch p))) :=
        (hi.cellAgreeOther _ (fun _ _ h => by simp [reduceCell, cntCell] at h)
          (fun _ _ h => by simp [reduceCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [reduceCell, gemmCell] at h)).trans h1C
      obtain ⟨σS1, hrunS1, hreadsS1, hwritesS1, _, _, _, _, _⟩ :=
        scaled_cut_segment_allreduce (hP := hP) (w := w) hgS h0S h1S
      obtain ⟨σC1, hrunC1, hreadsC1, hwritesC1, _, _, hframeC, _, _⟩ :=
        scaled_cut_segment_allreduce (hP := hP) (w := w) hgC h0C h1C
      have hagReads : DistState.AgreesOn
          ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .allreduce)).reads s.mem)
          s.mem g.fC.mem := by
        rw [hreadsS1]; intro q hq
        simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hq
        rcases hq with rfl | rfl
        · exact h0S.trans h0C.symm
        · exact h1S.trans h1C.symm
      obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine s.mem g.fC.mem hagReads (by rw [hagent]; exact hi.consLocal r p)
      obtain ⟨σC', hrunC', hagW, hlocW⟩ := hdet σ' hrunS
      have hσCEq : σC' = σC1 := Option.some.inj (hrunC'.symm.trans hrunC1)
      subst hσCEq
      have hlocOtherS := (scaled_segment_preserves_guard (hP := hP) (w := w) hrunS).2.2.2.1
      have hlocOtherC := (scaled_segment_preserves_guard (hP := hP) (w := w) hrunC').2.2.2.1
      refine ⟨σC', hrunC', hrEq.symm, hwEq.symm, hnxEq, by rw [← hagent]; exact hlocW,
        fun a hne => ⟨hlocOtherS a hne, hlocOtherC a hne⟩,
        fun q hq => ⟨hfs.frame s.mem σ' hrunS q (by rw [← hwEq]; exact hq), hfs.frame g.fC.mem σC' hrunC' q hq⟩,
        fun q hq => hagW q (by rw [← hwEq]; exact hq),
        fun _ _ h => (by rw [hwritesC1] at h; simp [outCell, gemmDoneCell] at h),
        fun _ _ h => (by rw [hwritesC1] at h; simp [outCell, cntCell] at h),
        fun _ _ _ h => (by rw [hwritesC1] at h; simp [outCell, gemmCell] at h),
        fun _ _ h => (by rw [hwritesC1] at h; simp [outCell, topkDoneCell] at h),
        fun _ h => (by cases h),
        fun _ r' off => hframeC _ (by simp [reduceCell, outCell]), ?_, ?_⟩
      · rw [hreadsC1, hwritesC1]
        refine ⟨⟨r, p, rfl⟩,
          fun q k0 m0 ha r' ch' hq => (by
            subst hq; cases k0 <;> cases m0 <;> simp [Occurrence.access, reduceCell, outCell, cntCell] at ha),
          fun q k0 m0 ha hw' r' ch' hq => (by
            subst hq; cases k0 <;> cases m0 <;> simp [Occurrence.access, AccessKind.writes, outCell, gemmDoneCell] at ha hw'),
          fun q k0 m0 ha hw' r' k' c' hq => (by
            subst hq; cases k0 <;> cases m0 <;> simp [Occurrence.access, AccessKind.writes, outCell, gemmCell] at ha hw'),
          fun ae b he => (by simp [Occurrence.event?] at he),
          fun a t he => (by simp [Occurrence.event?] at he),
          fun a t s0 h => (by cases h),
          fun ae c m he => (by simp [Occurrence.event?] at he),
          fun r' ch' k0 m0 ha => (by cases k0 <;> cases m0 <;> simp [Occurrence.access, reduceCell, outCell, gemmDoneCell] at ha)⟩
      · intro r' k' ch' p' k0 m0 ha _
        rw [hreadsC1, hwritesC1] at ha
        cases k0 <;> cases m0 <;> simp [Occurrence.access, gemmCell, reduceCell, outCell] at ha
    · have hpure : ∀ ch, cpc ≠ .inChunk ch .localReduce ∧ cpc ≠ .inChunk ch .allreduce :=
        fun ch => ⟨fun h => hloc ⟨ch, h⟩, fun h => hall ⟨ch, h⟩⟩
      obtain ⟨σS1, hrunS1, hreadsS1, hwritesS1, _, hcellsS1, hlocS1, _⟩ :=
        scaled_cut_segment_pure (hP := hP) (w := w) hact hgS hpure
      obtain ⟨σC1, hrunC1, hreadsC1, hwritesC1, _, hcellsC1, hlocC1, _⟩ :=
        scaled_cut_segment_pure (hP := hP) (w := w) hact hgC hpure
      have hσEq : σ' = σS1 := Option.some.inj (hrunS.symm.trans hrunS1)
      subst hσEq
      have hagReads : DistState.AgreesOn
          ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads s.mem) s.mem g.fC.mem := by
        rw [hreadsS1]; intro q hq; exact False.elim hq
      obtain ⟨_, _, hdet⟩ := hfs.reads_determine s.mem g.fC.mem hagReads (by rw [hagent]; exact hi.consLocal r p)
      obtain ⟨σC2, hrunC2, _, hlocW⟩ := hdet σ' hrunS
      have hσCEq : σC1 = σC2 := Option.some.inj (hrunC1.symm.trans hrunC2)
      subst hσCEq
      refine ⟨σC1, hrunC1, hreadsS1.trans hreadsC1.symm, hwritesS1.trans hwritesC1.symm, hnxEq,
        by rw [← hagent]; exact hlocW, fun a hne => ⟨hlocS1 a hne, hlocC1 a hne⟩,
        fun q _ => ⟨hcellsS1 q, hcellsC1 q⟩,
        fun q hq => by rw [hwritesC1] at hq; exact False.elim hq,
        fun _ _ h => (by rw [hwritesC1] at h; exact h),
        fun _ _ h => (by rw [hwritesC1] at h; exact h),
        fun _ _ _ h => (by rw [hwritesC1] at h; exact h),
        fun _ _ h => (by rw [hwritesC1] at h; exact h),
        fun ch h => False.elim (hloc ⟨ch, h⟩),
        fun _ r' off => hcellsC1 _, ?_, ?_⟩
      · rw [hreadsC1, hwritesC1]
        exact ⟨⟨r, p, rfl⟩,
          fun q k0 m0 ha => (by cases k0 <;> cases m0 <;> simp [Occurrence.access] at ha),
          fun q k0 m0 ha => (by cases k0 <;> cases m0 <;> simp [Occurrence.access] at ha),
          fun q k0 m0 ha => (by cases k0 <;> cases m0 <;> simp [Occurrence.access] at ha),
          fun ae b he => (by simp [Occurrence.event?] at he),
          fun a t he => (by simp [Occurrence.event?] at he),
          fun a t s0 h => (by cases h),
          fun ae c m he => (by simp [Occurrence.event?] at he),
          fun r' ch' k0 m0 ha => (by cases k0 <;> cases m0 <;> simp [Occurrence.access] at ha)⟩
      · intro r' k' ch' p' k0 m0 ha
        rw [hreadsC1, hwritesC1] at ha; cases k0 <;> cases m0 <;> simp [Occurrence.access] at ha

theorem prod_stage_le_of_inv {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    g.pStage r ch k ≤ 7 := by
  have hb := hi.cntBound r ch; have hc := hi.cntInv r ch
  match hcc : g.cntCount r ch with
  | 0 => have := hc.1 hcc; fin_cases k <;> exact Nat.le_trans (by first | exact this.1 | exact this.2) (by decide)
  | 1 => have := hc.2.1 hcc; rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | rfl <;> omega
  | 2 => have := hc.2.2 hcc; rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | rfl <;> omega
  | n + 3 => omega

private theorem prod_cnt2_of_stage456 {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {ch : Fin (chunkCount twoChunks)} {k : Fin 2} (hge : 4 ≤ g.pStage r ch k) :
    g.cntCount r ch = 2 ∧ flipFin2 (g.firstK r ch) = k := by
  have hb := hi.cntBound r ch; have hc := hi.cntInv r ch
  match hcc : g.cntCount r ch with
  | 0 => have := hc.1 hcc; fin_cases k <;> simp_all <;> omega
  | 1 => have := hc.2.1 hcc; rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | hflip <;> simp_all <;> omega
  | 2 =>
    have := hc.2.2 hcc
    rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | hflip
    · omega
    · exact ⟨rfl, hflip.symm⟩
  | n + 3 => omega

private theorem prod_first_of_stage2 {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {ch : Fin (chunkCount twoChunks)} {k : Fin 2} (h2 : g.pStage r ch k = 2) :
    g.firstK r ch = k ∧ 1 ≤ g.cntCount r ch := by
  have hb := hi.cntBound r ch; have hc := hi.cntInv r ch
  match hcc : g.cntCount r ch with
  | 0 => have := hc.1 hcc; fin_cases k <;> simp_all <;> omega
  | 1 =>
    have := hc.2.1 hcc
    rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | hflip
    · exact ⟨rfl, by omega⟩
    · rw [hflip] at h2; omega
  | 2 =>
    have := hc.2.2 hcc
    rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | hflip
    · exact ⟨rfl, by omega⟩
    · rw [hflip] at h2; omega
  | n + 3 => omega

private theorem chunk_eq_zero_or_one' {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) :
    ch.val = 0 ∨ (twoChunks = Bool.true ∧ ch.val = 1) := by
  have h := ch.isLt
  cases twoChunks
  · simp only [chunkCount, ↓reduceIte, Bool.false_eq_true] at h; exact Or.inl (by omega)
  · simp only [chunkCount, ↓reduceIte] at h
    by_cases h0 : ch.val = 0
    · exact Or.inl h0
    · exact Or.inr ⟨rfl, by omega⟩

private def fixedNext (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (pc : ScaledPC twoChunks) : Next (ScaledPC twoChunks) :=
  match fixedGroup P twoChunks r p pc with
  | none => .finish
  | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => fixedCont p pc)

private theorem scaled_next_stage_eq {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {st : Nat} {cpc : ScaledPC twoChunks} (hv : validStage twoChunks p st)
    (heq : expectedCursor P twoChunks r p st = some (.ready cpc)) :
    let st' := if (∃ ch, cpc = .inChunk ch .afterPre) ∧ p.val ≠ 0 then st + 7 else st + 1
    validStage twoChunks p st' ∧
    (fixedNext P twoChunks r p cpc).cursor = expectedCursor P twoChunks r p st' ∧
    arrCount st' = arrCount st ∧
    (∀ ch : Fin (chunkCount twoChunks),
      ((16 * ch.val + 2 ≤ st' ↔ 16 * ch.val + 2 ≤ st)) ∧
      ((16 * ch.val + 3 ≤ st' ↔ 16 * ch.val + 3 ≤ st ∨ cpc = .inChunk ch .localReduce)) ∧
      ((16 * ch.val + 4 ≤ st' ↔ 16 * ch.val + 4 ≤ st)) ∧
      ((16 * ch.val + 6 ≤ st' ↔ 16 * ch.val + 6 ≤ st)) ∧
      ((p.val = 0 → (16 * ch.val + 8 ≤ st' ↔ 16 * ch.val + 8 ≤ st))) ∧
      ((p.val = 0 → (16 * ch.val + 10 ≤ st' ↔ 16 * ch.val + 10 ≤ st))) ∧
      ((p.val = 0 → (16 * ch.val + 12 ≤ st' ↔ 16 * ch.val + 12 ≤ st))) ∧
      ((16 * ch.val + 14 ≤ st' ↔ 16 * ch.val + 14 ≤ st)) ∧
      ((16 * ch.val + 16 ≤ st' ↔ 16 * ch.val + 16 ≤ st))) := by
  have hcase := cStage_of_ready hv heq
  rcases hv with ⟨hle, hnp⟩
  dsimp only
  rcases hcase with ⟨rfl, rfl⟩ | ⟨ch, h | h | h | h | h | h | h | h⟩
  · -- st = 0, cpc = .start
    have hst' : (if (∃ ch : Fin (chunkCount twoChunks), ScaledPC.start = ScaledPC.inChunk ch .afterPre) ∧ p.val ≠ 0 then 0 + 7 else 0 + 1) = 1 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    refine ⟨⟨by cases twoChunks <;> simp [finalStage, chunkCount], fun _ => ⟨by omega, by omega⟩⟩,
      by simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl,
      rfl, fun ch' => ?_⟩
    refine ⟨by omega, ⟨fun h => by omega, fun h => by rcases h with h | h; omega; cases h⟩,
      by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
  · -- st = 16*ch + 2, localReduce
    rcases h with ⟨rfl, rfl⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .localReduce = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 2) + 7 else (16 * ch.val + 2) + 1) = 16 * ch.val + 3 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => ⟨by have := (hnp hp).1; omega, by have := (hnp hp).2; omega⟩⟩, ?_, ?_, fun ch' => ?_⟩
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl
      · have hch : ch = ch1 := Fin.ext h1; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1]; rfl
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => ?_, fun h => ?_⟩, by omega, by omega,
        fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
      · by_cases he : ch' = ch
        · subst he; exact Or.inr rfl
        · have hne : ch'.val ≠ ch.val := fun hv' => he (Fin.ext hv')
          exact Or.inl (by omega)
      · rcases h with h | h
        · omega
        · injection h with hch _; subst hch; omega
  · -- st = 16*ch + 4, preWait
    rcases h with ⟨rfl, rfl⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .preWait = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 4) + 7 else (16 * ch.val + 4) + 1) = 16 * ch.val + 5 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => ⟨by have := (hnp hp).1; omega, by have := (hnp hp).2; omega⟩⟩, ?_, ?_, fun ch' => ?_⟩
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl
      · have hch : ch = ch1 := Fin.ext h1; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1]; rfl
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
        by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
  · -- st = 16*ch + 6, afterPre
    rcases h with ⟨rfl, rfl⟩
    have h01 := chunk_eq_zero_or_one' ch
    by_cases hp0 : p.val = 0
    · have hst' : (if (∃ ch', ScaledPC.inChunk ch .afterPre = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
          then (16 * ch.val + 6) + 7 else (16 * ch.val + 6) + 1) = 16 * ch.val + 7 := by
        rw [if_neg]; rintro ⟨_, hne⟩; exact hne hp0
      rw [hst']
      refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
               fun hp => False.elim (hp hp0)⟩, ?_, ?_, fun ch' => ?_⟩
      · rcases h01 with h0 | ⟨rfl, h1⟩
        · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
          simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0, hp0]; rfl
        · have hch : ch = ch1 := Fin.ext h1; subst hch
          simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1, hp0]; rfl
      · rcases h01 with h0 | ⟨rfl, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
        refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
          by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
    · have hst' : (if (∃ ch', ScaledPC.inChunk ch .afterPre = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
          then (16 * ch.val + 6) + 7 else (16 * ch.val + 6) + 1) = 16 * ch.val + 13 := by
        rw [if_pos ⟨⟨ch, rfl⟩, hp0⟩]
      rw [hst']
      refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
               fun _ => ⟨by omega, by omega⟩⟩, ?_, ?_, fun ch' => ?_⟩
      · rcases h01 with h0 | ⟨rfl, h1⟩
        · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
          simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0, hp0]; rfl
        · have hch : ch = ch1 := Fin.ext h1; subst hch
          simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1, hp0]; rfl
      · rcases h01 with h0 | ⟨rfl, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
        refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
          by omega, by omega, fun h => False.elim (hp0 h), fun h => False.elim (hp0 h),
          fun h => False.elim (hp0 h), by omega, by omega⟩
  · -- st = 16*ch + 8, poll0
    rcases h with ⟨rfl, rfl, hp0⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .poll0 = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 8) + 7 else (16 * ch.val + 8) + 1) = 16 * ch.val + 9 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => False.elim (hp hp0)⟩, ?_, ?_, fun ch' => ?_⟩
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl
      · have hch : ch = ch1 := Fin.ext h1; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1]; rfl
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
        by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
  · -- st = 16*ch + 10, poll1
    rcases h with ⟨rfl, rfl, hp0⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .poll1 = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 10) + 7 else (16 * ch.val + 10) + 1) = 16 * ch.val + 11 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => False.elim (hp hp0)⟩, ?_, ?_, fun ch' => ?_⟩
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl
      · have hch : ch = ch1 := Fin.ext h1; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1]; rfl
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
        by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
  · -- st = 16*ch + 12, postArrive
    rcases h with ⟨rfl, rfl, hp0⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .postArrive = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 12) + 7 else (16 * ch.val + 12) + 1) = 16 * ch.val + 13 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => False.elim (hp hp0)⟩, ?_, ?_, fun ch' => ?_⟩
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl
      · have hch : ch = ch1 := Fin.ext h1; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1]; rfl
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
        by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
  · -- st = 16*ch + 14, postWait
    rcases h with ⟨rfl, rfl⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .postWait = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 14) + 7 else (16 * ch.val + 14) + 1) = 16 * ch.val + 15 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => ⟨by have := (hnp hp).1; omega, by have := (hnp hp).2; omega⟩⟩, ?_, ?_, fun ch' => ?_⟩
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch0]; rfl
      · have hch : ch = ch1 := Fin.ext h1; subst hch
        simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, ch1]; rfl
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
        by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩
  · -- st = 16*ch + 16, allreduce
    rcases h with ⟨rfl, rfl⟩
    have hst' : (if (∃ ch', ScaledPC.inChunk ch .allreduce = ScaledPC.inChunk ch' .afterPre) ∧ p.val ≠ 0
        then (16 * ch.val + 16) + 7 else (16 * ch.val + 16) + 1) = 16 * ch.val + 17 := by
      rw [if_neg]; rintro ⟨⟨_, h⟩, _⟩; cases h
    rw [hst']
    have h01 := chunk_eq_zero_or_one' ch
    refine ⟨⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle ⊢; omega),
             fun hp => ⟨by have := (hnp hp).1; omega, by have := (hnp hp).2; omega⟩⟩, ?_, ?_, fun ch' => ?_⟩
    · cases twoChunks
      · have hch : ch = ch0 Bool.false := Fin.ext (by rcases h01 with h0 | ⟨hf, _⟩; exact h0; cases hf)
        subst hch; simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, chunkCount, ch0]
      · rcases h01 with h0 | ⟨_, h1⟩
        · have hch : ch = ch0 Bool.true := Fin.ext h0; subst hch
          simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, chunkCount, ch0]; rfl
        · have hch : ch = ch1 := Fin.ext h1; subst hch
          simp [fixedNext, fixedGroup, fixedCont, Next.cursor, expectedCursor, chunkCount, ch1]
    · rcases h01 with h0 | ⟨rfl, h1⟩
      · simp [h0, arrCount]
      · simp [h1, arrCount]
    · have hc := chunk_lt_two ch; have hc' := chunk_lt_two ch'
      refine ⟨by omega, ⟨fun h => Or.inl (by omega), fun h => by rcases h with h | h; omega; cases h⟩,
        by omega, by omega, fun _ => by omega, fun _ => by omega, fun _ => by omega, by omega, by omega⟩

private theorem not_access_segment_empty {a : Agent} {q : Addr} {k : AccessKind} {m : Mode} :
    ¬ (Occurrence.segment a ∅ ∅).access q k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem uniScaledInv_step_prod_segment {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {ch : Fin (chunkCount twoChunks)} {k : Fin 2}
    {pc : UnifiedScaledPC twoChunks} {mem : DistState}
    (atPC : s.pc (prod P r ch k) = some (.ready pc))
    (success : (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment pc).run s.mem = some mem) :
    let seg := ((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment pc
    ∃ g', UniScaledInv P hP twoChunks persistent w inp init
      { mem := mem
        history := s.history ++ [.segment (prod P r ch k) (seg.reads s.mem) (seg.writes s.mem)]
        pending := s.pending
        pc := Function.update s.pc (prod P r ch k)
          (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).next pc s.mem).cursor }
      g' := by
  dsimp only
  have hpcEq := (hi.pcProd r ch k).symm.trans atPC
  have hstCases : (g.pStage r ch k = 0 ∧ pc = .inl .counter) ∨
      (g.pStage r ch k = 2 ∧ pc = .inl .afterFirst) ∨
      (g.pStage r ch k = 4 ∧ pc = .inl .afterLast) ∨
      (g.pStage r ch k = 6 ∧ pc = .inl .reset) := by
    match hs : g.pStage r ch k with
    | 0 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl⟩
    | 2 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr (Or.inl ⟨rfl, rfl⟩)
    | 4 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))
    | 6 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))
    | 1 | 3 | 5 | n + 7 => rw [hs] at hpcEq; simp [expectedProdCursor] at hpcEq
  rcases hstCases with ⟨hs0, rfl⟩ | ⟨hs2, rfl⟩ | ⟨hs4, rfl⟩ | ⟨hs6, rfl⟩
  · -- Stage 0 -> 1: GEMM tile store
    obtain ⟨hpg, htb, hgt⟩ := (hi.prodView r ch k).1 hs0
    obtain ⟨σ1, hrun1, hreads1, hwrites1, hpg1, hgemm1, hframe1, hloc1, _⟩ :=
      prod_cut_segment_counter P twoChunks persistent r ch k s.mem hpg htb hgt
    rw [unifiedScaledLaunch_program_prod] at success
    have hσEq : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
    subst hσEq
    have hnx := prodProgram_next_of_guard P persistent r ch k .counter s.mem ⟨hpg, by simp [htb], by simp [hgt]⟩
    let g' : UniScaledGhost P twoChunks :=
      { g with
        pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 1 else g.pStage r' ch' k'
        iStore := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then s.history.length else g.iStore r' ch' k' }
    have hrw : (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .counter)).reads s.mem = ∅ ∧
        (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .counter)).writes s.mem =
          { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks r.val k.val (ch.val * P + p.val) } := by
      rw [unifiedScaledLaunch_program_prod]; exact ⟨hreads1, hwrites1⟩
    refine ⟨g', ?_⟩
    constructor
    · exact hi.pendingNil
    · exact hi.consPendingNil
    · exact hi.runC
    · intro b hb; by_cases hba : b = prod P r ch k
      · exact Or.inl ⟨r, ch, k, hba⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        simp only [g', and_self, ↓reduceIte, Function.update_self, unifiedScaledLaunch_program_prod, liftProd, hnx]
        rfl
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
    · intro r' p'
      simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        exact ⟨fun h0 => by simp [g'] at h0, fun _ _ => hpg1⟩
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        have hsame := hloc1 (prod P r' ch' k') hne
        have hregs := regs_of_sameLocal hsame
        simp only [g', h, ↓reduceIte]
        exact ⟨fun h0 => by
            obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
            exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
          fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
    · intro r' p'; exact sameLocal_trans' (sameLocal_symm (hloc1 (cta r' p') (Ne.symm (prod_ne_cta r ch k r' p')))) (hi.consLocal r' p')
    · exact hi.consGemmDoneConst
    · exact hi.consGemmConst
    · exact hi.cStageValid
    · exact hi.cPcEq
    · exact hi.cGridCounter
    · exact hi.cReduceVal
    · exact hi.cTopkVal
    · exact hi.cPhase1Mono
    · exact hi.cPollMono
    · exact hi.cPhase2Mono
    · exact hi.cntBound
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨h0, h1, h2⟩ := hi.cntInv r ch
        refine ⟨fun hc0 => ?_, fun hc1 => ?_, fun hc2 => ?_⟩
        · have := h0 hc0; constructor <;> (simp only [g']; split_ifs <;> omega)
        · have := h1 hc1
          have hne : g.firstK r ch ≠ k := by intro heq; subst heq; omega
          simp only [g', true_and, hne, ↓reduceIte]
          exact ⟨this.1, by split_ifs <;> omega⟩
        · have := h2 hc2
          exfalso; rcases fin2_eq_or_flip k (g.firstK r ch) with rfl | rfl <;> omega
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntInv r' ch'
    · intro r' ch'
      have hcell := hframe1 (cntCell r'.val ch'.val) (fun p => by simp [cntCell, gemmCell])
      rw [hcell]
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        have hne : g.cntCount r ch ≠ 2 := by
          intro hc2; have := prod_both_stored_of_cnt2 hi r ch hc2 k; omega
        exact ⟨(hi.cntCellVal r ch).1, (hi.cntCellVal r ch).2.1, fun hc2 => False.elim (hne hc2)⟩
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntCellVal r' ch'
    · intro r' ch'
      rw [hframe1 (gemmDoneCell r'.val ch'.val) (fun p => by simp [gemmDoneCell, gemmCell]), hi.gemmDoneVal r' ch']
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        have hne : g.cntCount r ch ≠ 2 := by
          intro hc2; have := prod_both_stored_of_cnt2 hi r ch hc2 k; omega
        simp [g', hne]
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simp [g', hne]
    · intro r' ch' k' h1 p'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hgemm1 p'
      · have hne : ∀ p : Fin P, gemmCell P twoChunks r'.val k'.val (ch'.val * P + p'.val) ≠
            gemmCell P twoChunks r.val k.val (ch.val * P + p.val) := fun p heq => by
          obtain ⟨rfl, rfl, rfl, _⟩ := gemmCell_inj hP heq; exact h ⟨rfl, rfl, rfl⟩
        rw [hframe1 _ hne]; exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
    · intro q h1 h2 h3
      rw [hframe1 q (fun p => h3 r k (colOf P twoChunks ch p))]; exact hi.cellAgreeOther q h1 h2 h3
    · exact hi.cmapMono
    · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
    · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
    · intro u x hx
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.histPart u x hprev
      · exact Or.inr ⟨r, ch, k, rfl, Or.inl (by rw [hrw.1, hrw.2])⟩
    · exact hi.consHistClean
    · intro r' ch' k' h1
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        simp only [g', and_self, ↓reduceIte, List.length_append, List.length_singleton, Nat.lt_add_one, true_and]
        rw [list_getElem?_snoc_self, hrw.1, hrw.2]
      · simp only [g', h, ↓reduceIte] at h1 ⊢
        obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1
        exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' k' h2
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g'] at h2
      · simp only [g', h, ↓reduceIte] at h2 ⊢
        obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.cntOrder
    · intro r' ch' hc2 h6
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, heq⟩; have := prod_both_stored_of_cnt2 hi r' ch' hc2 k; omega
      simp only [g', hne, ↓reduceIte] at h6
      obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' hc2 h7
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, heq⟩; have := prod_both_stored_of_cnt2 hi r' ch' hc2 k; omega
      simp only [g', hne, ↓reduceIte] at h7
      obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro u x r' ch' k' m hx ha
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · rcases hi.cntAccessOnly u x r' ch' k' m hprev ha with h1 | h2 | ⟨hc2, h7, hu⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
            rintro ⟨rfl, rfl, _⟩; have := prod_both_stored_of_cnt2 hi r' ch' hc2 k; omega
          exact Or.inr (Or.inr ⟨hc2, by simpa [g', hne] using h7, hu⟩)
      · rw [hrw.1, hrw.2] at ha; cases k' <;> cases m <;> simp [Occurrence.access, cntCell, gemmCell] at ha
    · intro u x r' ch' k' m hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
        have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
          rintro ⟨rfl, rfl, _⟩; have := prod_both_stored_of_cnt2 hi r' ch' hc2 k; omega
        exact ⟨hc2, by simpa [g', hne] using h6, hu⟩
      · rw [hrw.1, hrw.2] at ha; cases k' <;> cases m <;> simp [Occurrence.access, gemmDoneCell, gemmCell] at ha
    · intro u x r' k' ch' p' k0 m0 hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
        have hne : ¬ (r' = r ∧ ch' = ch ∧ k' = k) := by rintro ⟨rfl, rfl, rfl⟩; omega
        exact ⟨by simpa [g', hne] using h1, by simpa [g', hne] using hu⟩
      · rw [hrw.1, hrw.2] at ha; cases k0 <;> cases m0 <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_setOf_eq] at ha
        rcases ha with ⟨p, heq⟩
        obtain ⟨rfl, rfl, rfl, _⟩ := gemmCell_inj hP heq
        exact ⟨by simp [g'], by simp [g']⟩
    · intro r' p' ch' hw
      obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, _⟩; have := prod_both_stored_of_cnt2 hi r' ch' hc2 k; omega
      exact ⟨hc2, by simpa [g', hne] using h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.consLocalReduceReady
    · intro u x r' k' ch' p' k0 m0 hx ha hnw
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
      · rw [hrw.1, hrw.2] at ha; cases k0 <;> cases m0 <;> simp [Occurrence.access, AccessKind.writes] at ha hnw
    · exact hi.consGuardReady
    · exact hi.consGuardWaiting
  · -- Stage 2 -> 3: afterFirst (pure, finishes!)
    have hpg := (hi.prodView r ch k).2 (by omega) (by omega)
    obtain ⟨σ1, hrun1, hreads1, hwrites1, hcells1, hloc1, _⟩ :=
      prod_cut_segment_afterFirst P persistent r ch k s.mem hpg
    rw [unifiedScaledLaunch_program_prod] at success
    have hσEq : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
    subst hσEq
    have hnx := prodProgram_next_of_guard P persistent r ch k .afterFirst s.mem hpg
    obtain ⟨hfk, hcnt1⟩ := prod_first_of_stage2 hi hs2
    have hneFlip : flipFin2 (g.firstK r ch) ≠ k := by rw [hfk]; exact flipFin2_ne k
    have hrw : (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .afterFirst)).reads s.mem = ∅ ∧
        (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .afterFirst)).writes s.mem = ∅ := by
      rw [unifiedScaledLaunch_program_prod]; exact ⟨hreads1, hwrites1⟩
    let g' : UniScaledGhost P twoChunks :=
      { g with pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 3 else g.pStage r' ch' k' }
    refine ⟨g', ?_⟩
    constructor
    · exact hi.pendingNil
    · exact hi.consPendingNil
    · exact hi.runC
    · intro b hb; by_cases hba : b = prod P r ch k
      · exact Or.inl ⟨r, ch, k, hba⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        simp [g', Function.update_self, unifiedScaledLaunch_program_prod, liftProd, hnx, expectedProdCursor, Next.cursor]
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
    · intro r' p'; simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact ⟨fun h0 => by simp [g'] at h0, fun h3 => by simp [g'] at h3⟩
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        have hsame := hloc1 (prod P r' ch' k') hne
        have hregs := regs_of_sameLocal hsame
        simp only [g', h, ↓reduceIte]
        exact ⟨fun h0 => by
            obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
            exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
          fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
    · intro r' p'; exact sameLocal_trans' (sameLocal_symm (hloc1 (cta r' p') (Ne.symm (prod_ne_cta r ch k r' p')))) (hi.consLocal r' p')
    · exact hi.consGemmDoneConst
    · exact hi.consGemmConst
    · exact hi.cStageValid
    · exact hi.cPcEq
    · exact hi.cGridCounter
    · exact hi.cReduceVal
    · exact hi.cTopkVal
    · exact hi.cPhase1Mono
    · exact hi.cPollMono
    · exact hi.cPhase2Mono
    · exact hi.cntBound
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨h0, h1, h2⟩ := hi.cntInv r ch
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => ?_, fun hc2 => ?_⟩
        · have := h1 hc1; simp only [g', true_and, hneFlip, ↓reduceIte]; exact ⟨by rw [hfk]; simp, this.2⟩
        · have := h2 hc2; simp only [g', true_and, hneFlip, ↓reduceIte]; exact ⟨by rw [hfk]; simp, this.2⟩
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntInv r' ch'
    · intro r' ch'; rw [hcells1]
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, h⟩; exact hneFlip h
      simpa [g', hne] using hi.cntCellVal r' ch'
    · intro r' ch'; rw [hcells1, hi.gemmDoneVal r' ch']
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, h⟩; exact hneFlip h
      simp [g', hne]
    · intro r' ch' k' h1 p'; rw [hcells1]
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hi.gemmCellVal r ch k (by omega) p'
      · exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
    · intro q h1 h2 h3; rw [hcells1]; exact hi.cellAgreeOther q h1 h2 h3
    · exact hi.cmapMono
    · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
    · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
    · intro u x hx
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.histPart u x hprev
      · exact Or.inr ⟨r, ch, k, rfl, Or.inr (Or.inr (Or.inl (by rw [hrw.1, hrw.2])))⟩
    · exact hi.consHistClean
    · intro r' ch' k' h1
      have h1' : 1 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h1
      obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1'
      exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' k' h2
      have h2' : 2 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h2
      obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2'
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.cntOrder
    · intro r' ch' hc2 h6
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, h⟩; exact hneFlip h
      obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 (by simpa [g', hne] using h6)
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' hc2 h7
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, h⟩; exact hneFlip h
      obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 (by simpa [g', hne] using h7)
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro u x r' ch' k' m hx ha
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · rcases hi.cntAccessOnly u x r' ch' k' m hprev ha with h1 | h2 | ⟨hc2, h7, hu⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
            rintro ⟨rfl, rfl, h⟩; exact hneFlip h
          exact Or.inr (Or.inr ⟨hc2, by simpa [g', hne] using h7, hu⟩)
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · intro u x r' ch' k' m hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
        have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
          rintro ⟨rfl, rfl, h⟩; exact hneFlip h
        exact ⟨hc2, by simpa [g', hne] using h6, hu⟩
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · intro u x r' k' ch' p' k0 m0 hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
        refine ⟨?_, hu⟩
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g']
        · simpa [g', h] using h1
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · intro r' p' ch' hw
      obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, h⟩; exact hneFlip h
      exact ⟨hc2, by simpa [g', hne] using h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.consLocalReduceReady
    · intro u x r' k' ch' p' k0 m0 hx ha hnw
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · exact hi.consGuardReady
    · exact hi.consGuardWaiting
  · -- Stage 4 -> 5: afterLast (pure, waits on gProdBarrier)
    have hpg := (hi.prodView r ch k).2 (by omega) (by omega)
    obtain ⟨σ1, hrun1, hreads1, hwrites1, hpg1, hcells1, hloc1, _⟩ :=
      prod_cut_segment_afterLast P persistent r ch k s.mem hpg
    rw [unifiedScaledLaunch_program_prod] at success
    have hσEq : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
    subst hσEq
    have hnx := prodProgram_next_of_guard P persistent r ch k .afterLast s.mem hpg
    obtain ⟨hcnt2, hflip⟩ := prod_cnt2_of_stage456 hi (r := r) (ch := ch) (k := k) (by omega)
    have hneFirst : g.firstK r ch ≠ k := by rw [← hflip]; exact (flipFin2_ne _).symm
    have hrw : (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .afterLast)).reads s.mem = ∅ ∧
        (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .afterLast)).writes s.mem = ∅ := by
      rw [unifiedScaledLaunch_program_prod]; exact ⟨hreads1, hwrites1⟩
    let g' : UniScaledGhost P twoChunks :=
      { g with pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 5 else g.pStage r' ch' k' }
    refine ⟨g', ?_⟩
    constructor
    · exact hi.pendingNil
    · exact hi.consPendingNil
    · exact hi.runC
    · intro b hb; by_cases hba : b = prod P r ch k
      · exact Or.inl ⟨r, ch, k, hba⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        simp only [g', and_self, ↓reduceIte, Function.update_self, unifiedScaledLaunch_program_prod, liftProd, hnx]
        rfl
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
    · intro r' p'; simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact ⟨fun h0 => by simp [g'] at h0, fun _ _ => hpg1⟩
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        have hsame := hloc1 (prod P r' ch' k') hne
        have hregs := regs_of_sameLocal hsame
        simp only [g', h, ↓reduceIte]
        exact ⟨fun h0 => by
            obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
            exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
          fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
    · intro r' p'; exact sameLocal_trans' (sameLocal_symm (hloc1 (cta r' p') (Ne.symm (prod_ne_cta r ch k r' p')))) (hi.consLocal r' p')
    · exact hi.consGemmDoneConst
    · exact hi.consGemmConst
    · exact hi.cStageValid
    · exact hi.cPcEq
    · exact hi.cGridCounter
    · exact hi.cReduceVal
    · exact hi.cTopkVal
    · exact hi.cPhase1Mono
    · exact hi.cPollMono
    · exact hi.cPhase2Mono
    · exact hi.cntBound
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨_, _, h2⟩ := hi.cntInv r ch
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => by simp [g'] at hc1; omega, fun hc2 => ?_⟩
        have := h2 hc2; simp only [g', true_and, hneFirst, hflip, ↓reduceIte]; exact ⟨this.1, by omega, by omega⟩
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntInv r' ch'
    · intro r' ch'; rw [hcells1]
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => by simp [g'] at hc1; omega, fun hc2 => ?_⟩
        have hcv := (hi.cntCellVal r ch).2.2 hc2
        rw [hflip, hs4] at hcv
        simp only [g', true_and, hflip, ↓reduceIte]; simpa using hcv
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntCellVal r' ch'
    · intro r' ch'; rw [hcells1, hi.gemmDoneVal r' ch']
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        simp only [g', true_and, hflip, ↓reduceIte, hs4]; simp
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simp [g', hne]
    · intro r' ch' k' h1 p'; rw [hcells1]
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hi.gemmCellVal r ch k (by omega) p'
      · exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
    · intro q h1 h2 h3; rw [hcells1]; exact hi.cellAgreeOther q h1 h2 h3
    · exact hi.cmapMono
    · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
    · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
    · intro u x hx
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.histPart u x hprev
      · exact Or.inr ⟨r, ch, k, rfl, Or.inr (Or.inr (Or.inl (by rw [hrw.1, hrw.2])))⟩
    · exact hi.consHistClean
    · intro r' ch' k' h1
      have h1' : 1 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h1
      obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1'
      exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' k' h2
      have h2' : 2 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h2
      obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2'
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.cntOrder
    · intro r' ch' hc2 h6
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip] at h6
      · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 (by simpa [g', hne] using h6)
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' hc2 h7
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip] at h7
      · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 (by simpa [g', hne] using h7)
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro u x r' ch' k' m hx ha
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · rcases hi.cntAccessOnly u x r' ch' k' m hprev ha with h1 | h2 | ⟨hc2, h7, hu⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
            rintro ⟨rfl, rfl, _⟩; rw [hflip] at h7; omega
          exact Or.inr (Or.inr ⟨hc2, by simpa [g', hne] using h7, hu⟩)
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · intro u x r' ch' k' m hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
        have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
          rintro ⟨rfl, rfl, _⟩; rw [hflip] at h6; omega
        exact ⟨hc2, by simpa [g', hne] using h6, hu⟩
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · intro u x r' k' ch' p' k0 m0 hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
        refine ⟨?_, hu⟩
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g']
        · simpa [g', h] using h1
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · intro r' p' ch' hw
      obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
      have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
        rintro ⟨rfl, rfl, _⟩; rw [hflip] at h6; omega
      exact ⟨hc2, by simpa [g', hne] using h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.consLocalReduceReady
    · intro u x r' k' ch' p' k0 m0 hx ha hnw
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
      · rw [hrw.1, hrw.2] at ha; exact False.elim (not_access_segment_empty ha)
    · exact hi.consGuardReady
    · exact hi.consGuardWaiting
  · -- Stage 6 -> 7: reset (writes cntCell := .of .int 0, finishes!)
    have hpg := (hi.prodView r ch k).2 (by omega) (by omega)
    obtain ⟨σ1, hrun1, hreads1, hwrites1, hcntVal, hframe1, hloc1, _⟩ :=
      prod_cut_segment_reset P persistent r ch k s.mem hpg
    rw [unifiedScaledLaunch_program_prod] at success
    have hσEq : mem = σ1 := Option.some.inj (success.symm.trans hrun1)
    subst hσEq
    have hnx := prodProgram_next_of_guard P persistent r ch k .reset s.mem hpg
    obtain ⟨hcnt2, hflip⟩ := prod_cnt2_of_stage456 hi (r := r) (ch := ch) (k := k) (by omega)
    have hneFirst : g.firstK r ch ≠ k := by rw [← hflip]; exact (flipFin2_ne _).symm
    have hrw : (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .reset)).reads s.mem = ∅ ∧
        (((unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k)).segment (.inl .reset)).writes s.mem =
          {cntCell r.val ch.val} := by
      rw [unifiedScaledLaunch_program_prod]; exact ⟨hreads1, hwrites1⟩
    let g' : UniScaledGhost P twoChunks :=
      { g with
        pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 7 else g.pStage r' ch' k'
        iReset := fun r' ch' => if r' = r ∧ ch' = ch then s.history.length else g.iReset r' ch' }
    refine ⟨g', ?_⟩
    constructor
    · exact hi.pendingNil
    · exact hi.consPendingNil
    · exact hi.runC
    · intro b hb; by_cases hba : b = prod P r ch k
      · exact Or.inl ⟨r, ch, k, hba⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        simp [g', Function.update_self, unifiedScaledLaunch_program_prod, liftProd, hnx, expectedProdCursor, Next.cursor]
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
    · intro r' p'; simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact ⟨fun h0 => by simp [g'] at h0, fun _ h7 => by simp [g'] at h7⟩
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        have hsame := hloc1 (prod P r' ch' k') hne
        have hregs := regs_of_sameLocal hsame
        simp only [g', h, ↓reduceIte]
        exact ⟨fun h0 => by
            obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
            exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
          fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
    · intro r' p'; exact sameLocal_trans' (sameLocal_symm (hloc1 (cta r' p') (Ne.symm (prod_ne_cta r ch k r' p')))) (hi.consLocal r' p')
    · exact hi.consGemmDoneConst
    · exact hi.consGemmConst
    · exact hi.cStageValid
    · exact hi.cPcEq
    · exact hi.cGridCounter
    · exact hi.cReduceVal
    · exact hi.cTopkVal
    · exact hi.cPhase1Mono
    · exact hi.cPollMono
    · exact hi.cPhase2Mono
    · exact hi.cntBound
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨_, _, h2⟩ := hi.cntInv r ch
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => by simp [g'] at hc1; omega, fun hc2 => ?_⟩
        have := h2 hc2; simp only [g', true_and, hneFirst, hflip, ↓reduceIte]; exact ⟨this.1, by omega, by omega⟩
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntInv r' ch'
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => by simp [g'] at hc1; omega, fun _ => ?_⟩
        simp only [g', true_and, hflip, ↓reduceIte]; exact hcntVal
      · have hneCell : cntCell r'.val ch'.val ≠ cntCell r.val ch.val := fun heq => hrc (cntCell_inj heq)
        have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        rw [hframe1 _ hneCell]; simpa [g', hne] using hi.cntCellVal r' ch'
    · intro r' ch'
      rw [hframe1 (gemmDoneCell r'.val ch'.val) (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r' ch']
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp only [g', true_and, hflip, ↓reduceIte, hs6]; simp
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simp [g', hne]
    · intro r' ch' k' h1 p'
      rw [hframe1 _ (by simp [gemmCell, cntCell])]
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hi.gemmCellVal r ch k (by omega) p'
      · exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
    · intro q h1 h2 h3; rw [hframe1 q (h1 r ch)]; exact hi.cellAgreeOther q h1 h2 h3
    · exact hi.cmapMono
    · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
    · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
    · intro u x hx
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.histPart u x hprev
      · exact Or.inr ⟨r, ch, k, rfl, Or.inr (Or.inr (id (Or.inr (Or.inr (by rw [hrw.1, hrw.2])))))⟩
    · exact hi.consHistClean
    · intro r' ch' k' h1
      have h1' : 1 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h1
      obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1'
      exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' k' h2
      have h2' : 2 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h2
      obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2'
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.cntOrder
    · intro r' ch' hc2 h6
      have h6' : 6 ≤ g.pStage r' ch' (flipFin2 (g.firstK r' ch')) := by
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; rw [hflip]; omega
        · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simpa [g', hne] using h6
      obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6'
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' hc2 h7
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨_, hbarLt, _⟩ := hi.barWit r ch hcnt2 (by rw [hflip]; omega)
        simp only [g', and_self, ↓reduceIte, List.length_append, List.length_singleton, Nat.lt_add_one, true_and]
        exact ⟨hbarLt, by rw [list_getElem?_snoc_self, hrw.1, hrw.2, hflip]⟩
      · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simp only [g', hrc, hne, ↓reduceIte] at h7 ⊢
        obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro u x r' ch' k' m hx ha
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · rcases hi.cntAccessOnly u x r' ch' k' m hprev ha with h1 | h2 | ⟨hc2, h7, hu⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; rw [hflip] at h7; omega
          have hne3 : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
          exact Or.inr (Or.inr ⟨hc2, by simpa [g', hne3] using h7, by simpa [g', hne] using hu⟩)
      · rw [hrw.1, hrw.2] at ha; cases k' <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_singleton_iff] at ha
        obtain ⟨rfl, rfl⟩ := cntCell_inj ha
        exact Or.inr (Or.inr ⟨hcnt2, by simp [g', hflip], by simp [g']⟩)
    · intro u x r' ch' k' m hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
        refine ⟨hc2, ?_, hu⟩
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip]
        · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simpa [g', hne] using h6
      · rw [hrw.1, hrw.2] at ha; cases k' <;> cases m <;> simp [Occurrence.access, cntCell, gemmDoneCell] at ha
    · intro u x r' k' ch' p' k0 m0 hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
        refine ⟨?_, hu⟩
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g']
        · simpa [g', h] using h1
      · rw [hrw.1, hrw.2] at ha; cases k0 <;> cases m0 <;> simp [Occurrence.access, cntCell, gemmCell] at ha
    · intro r' p' ch' hw
      obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
      refine ⟨hc2, ?_, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip]
      · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using h6
    · exact hi.consLocalReduceReady
    · intro u x r' k' ch' p' k0 m0 hx ha hnw
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
      · rw [hrw.1, hrw.2] at ha; cases k0 <;> cases m0 <;> simp [Occurrence.access, cntCell, gemmCell] at ha
    · exact hi.consGuardReady
    · exact hi.consGuardWaiting

private theorem uniScaledInv_step_prod_fire {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {ch : Fin (chunkCount twoChunks)} {k : Fin 2}
    {h : Emission} {t : List Emission} {fn : List (Option MemCell) → UnifiedScaledPC twoChunks}
    {final : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc (prod P r ch k) = some (.waiting h t fn))
    (events : FireGroup (unifiedScaledLaunch P hP twoChunks persistent w) (prod P r ch k)
      s.toMachine (h :: t) final vs) :
    ∃ g', UniScaledInv P hP twoChunks persistent w inp init
      { final with pc := Function.update s.pc (prod P r ch k) (some (.ready (fn vs))) }
      g' := by
  have hpcEq := (hi.pcProd r ch k).symm.trans atPC
  have hstCases :
      (g.pStage r ch k = 1 ∧ h = (gProdCounter r ch.val).head.emission (prod P r ch k) ∧ t = [] ∧
        fn = fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)) ∨
      (g.pStage r ch k = 5 ∧ h = (gProdBarrier r ch.val).head.emission (prod P r ch k) ∧ t = [] ∧
        fn = fun _ => .inl .reset) := by
    match hs : g.pStage r ch k with
    | 1 => rw [hs] at hpcEq; cases hpcEq; exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
    | 5 => rw [hs] at hpcEq; cases hpcEq; exact Or.inr ⟨rfl, rfl, rfl, rfl⟩
    | 0 | 2 | 3 | 4 | 6 | n + 7 => rw [hs] at hpcEq; simp [expectedProdCursor] at hpcEq
  rcases hstCases with ⟨hs1, rfl, rfl, rfl⟩ | ⟨hs5, rfl, rfl, rfl⟩
  · -- Stage 1 -> 2 (cntCount 0 -> 1) or Stage 1 -> 4 (cntCount 1 -> 2): gProdCounter atomic add +1
    obtain ⟨mem', pend', v, hf, hfinEq, hvs⟩ := fireGroup_singleton' events
    subst hvs; subst hfinEq
    cases hf
    dsimp only [unifiedScaledLaunch]
    have hcntNe2 : g.cntCount r ch ≠ 2 := by
      intro hc2; have := prod_both_stored_of_cnt2 hi r ch hc2 k; omega
    have hcntBound := hi.cntBound r ch
    have h01 : g.cntCount r ch = 0 ∨ g.cntCount r ch = 1 := by omega
    have hputSame : ∀ a, DistState.SameLocal a s.mem
        (w.put s.mem (cntCell r.val ch.val) (AtomicOp.toValue (.add .nat 1) |> fun av => match av with
          | .update f => f (s.mem.cell (cntCell r.val ch.val)) | _ => s.mem.cell (cntCell r.val ch.val))) :=
      fun a => w.local_frame s.mem _ _ a
    rcases h01 with hc0 | hc1
    · -- First arriver: cntCount 0 -> 1, stage 1 -> 2
      have hcell0 : s.mem.cell (cntCell r.val ch.val) = .of .nat 0 := (hi.cntCellVal r ch).1 hc0
      have hval1 : ((AtomicOp.add .nat 1).apply (s.mem.cell (cntCell r.val ch.val))) = .of .nat 1 := by
        rw [hcell0]; rfl
      let g' : UniScaledGhost P twoChunks :=
        { g with
          pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 2 else g.pStage r' ch' k'
          cntCount := fun r' ch' => if r' = r ∧ ch' = ch then 1 else g.cntCount r' ch'
          firstK := fun r' ch' => if r' = r ∧ ch' = ch then k else g.firstK r' ch'
          iCnt := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then s.history.length else g.iCnt r' ch' k' }
      refine ⟨g', ?_⟩
      constructor
      · exact hi.pendingNil
      · exact hi.consPendingNil
      · exact hi.runC
      · intro b hb; by_cases hba : b = prod P r ch k
        · exact Or.inl ⟨r, ch, k, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
      · intro r' ch' k'
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
          simp only [g', and_self, ↓reduceIte, Function.update_self, hcell0, expectedProdCursor]; rfl
        · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
      · intro r' p'; simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
      · intro r' ch' k'
        have hsame := w.local_frame s.mem (cntCell r.val ch.val) ((AtomicOp.add .nat 1).apply (s.mem.cell (cntCell r.val ch.val))) (prod P r' ch' k')
        have hregs := regs_of_sameLocal hsame
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
          exact ⟨fun h0 => by simp [g'] at h0, fun _ _ => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r ch k).2 (by omega) (by omega))⟩
        · simp only [g', h, ↓reduceIte]
          exact ⟨fun h0 => by
              obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
              exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
            fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
      · intro r' p'; exact sameLocal_trans' (sameLocal_symm (w.local_frame s.mem _ _ (cta r' p'))) (hi.consLocal r' p')
      · exact hi.consGemmDoneConst
      · exact hi.consGemmConst
      · exact hi.cStageValid
      · exact hi.cPcEq
      · exact hi.cGridCounter
      · exact hi.cReduceVal
      · exact hi.cTopkVal
      · exact hi.cPhase1Mono
      · exact hi.cPollMono
      · exact hi.cPhase2Mono
      · intro r' ch'; by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g']
        · simp [g', hrc]; exact hi.cntBound r' ch'
      · intro r' ch'
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
          have h0 := (hi.cntInv r ch).1 hc0
          refine ⟨fun h => by simp [g'] at h, fun _ => ?_, fun h => by simp [g'] at h⟩
          simp only [g', and_self, true_and, ↓reduceIte, flipFin2_ne k]
          exact ⟨Or.inl trivial, by fin_cases k <;> simp [flipFin2, h0.1, h0.2]⟩
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simpa [g', hrc, hne] using hi.cntInv r' ch'
      · intro r' ch'
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
          refine ⟨fun h => by simp [g'] at h, fun _ => ?_, fun h => by simp [g'] at h⟩
          exact (w.read_same s.mem _ _).trans hval1
        · have hneCell : cntCell r'.val ch'.val ≠ cntCell r.val ch.val := fun heq => hrc (cntCell_inj heq)
          have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          rw [w.read_other s.mem _ _ _ hneCell]; simpa [g', hrc, hne] using hi.cntCellVal r' ch'
      · intro r' ch'
        rw [w.read_other s.mem _ _ _ (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r' ch']
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hc0]
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simp [g', hrc, hne]
      · intro r' ch' k' h1 p'
        rw [w.read_other s.mem _ _ _ (by simp [gemmCell, cntCell])]
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hi.gemmCellVal r ch k (by omega) p'
        · exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
      · intro q h1 h2 h3; rw [w.read_other s.mem _ _ _ (h1 r ch)]; exact hi.cellAgreeOther q h1 h2 h3
      · exact hi.cmapMono
      · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
      · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
      · intro u x hx
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.histPart u x hprev
        · exact Or.inr ⟨r, ch, k, rfl, Or.inr (Or.inl rfl)⟩
      · exact hi.consHistClean
      · intro r' ch' k' h1
        have h1' : 1 ≤ g.pStage r' ch' k' := by
          by_cases h : r' = r ∧ ch' = ch ∧ k' = k
          · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
          · simpa [g', h] using h1
        obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' k' h2
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
          obtain ⟨hstLt, _⟩ := hi.storeWit r ch k (by omega)
          simp only [g', and_self, ↓reduceIte, List.length_append, List.length_singleton, Nat.lt_add_one, true_and]
          exact ⟨hstLt, by rw [list_getElem?_snoc_self]⟩
        · simp only [g', h, ↓reduceIte] at h2 ⊢
          obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' hc2
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g'] at hc2
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simpa [g', hrc, hne] using hi.cntOrder r' ch' (by simpa [g', hrc] using hc2)
      · intro r' ch' hc2 h6
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g'] at hc2
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simp only [g', hrc, hne, ↓reduceIte] at hc2 h6 ⊢
          obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' hc2 h7
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g'] at hc2
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simp only [g', hrc, hne, ↓reduceIte] at hc2 h7 ⊢
          obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro u x r' ch' k' m hx ha
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · have hne : ¬ (r' = r ∧ ch' = ch) := by
            rintro ⟨hr', hch'⟩; subst r'; subst ch'
            rcases hi.cntAccessOnly u x r ch k' m hprev ha with h1 | h2 | h3 <;> omega
          have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
          simpa [g', hne, hne3] using hi.cntAccessOnly u x r' ch' k' m hprev ha
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission] at ha
          obtain ⟨rfl, rfl⟩ := cntCell_inj ha.2.1
          exact Or.inl ⟨by simp [g'], by simp [g']⟩
      · intro u x r' ch' k' m hx ha hw'
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
          have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
          have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
          exact ⟨by simpa [g', hne] using hc2, by simpa [g', hne, hne3] using h6, hu⟩
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, cntCell, gemmDoneCell] at ha
      · intro u x r' k' ch' p' k0 m0 hx ha hw'
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
          refine ⟨?_, hu⟩
          by_cases h : r' = r ∧ ch' = ch ∧ k' = k
          · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g']
          · simpa [g', h] using h1
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, cntCell, gemmCell] at ha
      · intro r' p' ch' hw
        obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
        have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
        have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
        exact ⟨by simpa [g', hne] using hc2, by simpa [g', hne, hne3] using h6, hbar,
          by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · exact hi.consLocalReduceReady
      · intro u x r' k' ch' p' k0 m0 hx ha hnw
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, cntCell, gemmCell] at ha
      · exact hi.consGuardReady
      · exact hi.consGuardWaiting
    · -- Second arriver: cntCount 1 -> 2, stage 1 -> 4
      have hcell1 : s.mem.cell (cntCell r.val ch.val) = .of .nat 1 := (hi.cntCellVal r ch).2.1 hc1
      have hval2 : ((AtomicOp.add .nat 1).apply (s.mem.cell (cntCell r.val ch.val))) = .of .nat 2 := by
        rw [hcell1]; rfl
      have h1inv := (hi.cntInv r ch).2.1 hc1
      have hneFirst : g.firstK r ch ≠ k := by intro heq; subst heq; omega
      have hflip : flipFin2 (g.firstK r ch) = k := by
        rcases fin2_eq_or_flip k (g.firstK r ch) with h | h
        · exact False.elim (hneFirst h.symm)
        · exact h.symm
      let g' : UniScaledGhost P twoChunks :=
        { g with
          pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 4 else g.pStage r' ch' k'
          cntCount := fun r' ch' => if r' = r ∧ ch' = ch then 2 else g.cntCount r' ch'
          iCnt := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then s.history.length else g.iCnt r' ch' k' }
      refine ⟨g', ?_⟩
      constructor
      · exact hi.pendingNil
      · exact hi.consPendingNil
      · exact hi.runC
      · intro b hb; by_cases hba : b = prod P r ch k
        · exact Or.inl ⟨r, ch, k, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
      · intro r' ch' k'
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
          simp only [g', and_self, ↓reduceIte, Function.update_self, hcell1, expectedProdCursor]; rfl
        · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
          simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
      · intro r' p'; simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
      · intro r' ch' k'
        have hsame := w.local_frame s.mem (cntCell r.val ch.val) ((AtomicOp.add .nat 1).apply (s.mem.cell (cntCell r.val ch.val))) (prod P r' ch' k')
        have hregs := regs_of_sameLocal hsame
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
          exact ⟨fun h0 => by simp [g'] at h0, fun _ _ => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r ch k).2 (by omega) (by omega))⟩
        · simp only [g', h, ↓reduceIte]
          exact ⟨fun h0 => by
              obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
              exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
            fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
      · intro r' p'; exact sameLocal_trans' (sameLocal_symm (w.local_frame s.mem _ _ (cta r' p'))) (hi.consLocal r' p')
      · exact hi.consGemmDoneConst
      · exact hi.consGemmConst
      · exact hi.cStageValid
      · exact hi.cPcEq
      · exact hi.cGridCounter
      · exact hi.cReduceVal
      · exact hi.cTopkVal
      · exact hi.cPhase1Mono
      · exact hi.cPollMono
      · exact hi.cPhase2Mono
      · intro r' ch'; by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g']
        · simp [g', hrc]; exact hi.cntBound r' ch'
      · intro r' ch'
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
          refine ⟨fun h => by simp [g'] at h, fun h => by simp [g'] at h, fun _ => ?_⟩
          simp only [g', true_and, hneFirst, hflip, ↓reduceIte]; exact ⟨h1inv.1, by omega, by omega⟩
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simpa [g', hrc, hne] using hi.cntInv r' ch'
      · intro r' ch'
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
          refine ⟨fun h => by simp [g'] at h, fun h => by simp [g'] at h, fun _ => ?_⟩
          simp only [g', true_and, hflip, ↓reduceIte]
          exact (w.read_same s.mem _ _).trans hval2
        · have hneCell : cntCell r'.val ch'.val ≠ cntCell r.val ch.val := fun heq => hrc (cntCell_inj heq)
          have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          rw [w.read_other s.mem _ _ _ hneCell]; simpa [g', hrc, hne] using hi.cntCellVal r' ch'
      · intro r' ch'
        rw [w.read_other s.mem _ _ _ (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r' ch']
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hc1, hflip]
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simp [g', hrc, hne]
      · intro r' ch' k' h1 p'
        rw [w.read_other s.mem _ _ _ (by simp [gemmCell, cntCell])]
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hi.gemmCellVal r ch k (by omega) p'
        · exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
      · intro q h1 h2 h3; rw [w.read_other s.mem _ _ _ (h1 r ch)]; exact hi.cellAgreeOther q h1 h2 h3
      · exact hi.cmapMono
      · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
      · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
      · intro u x hx
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.histPart u x hprev
        · exact Or.inr ⟨r, ch, k, rfl, Or.inr (Or.inl rfl)⟩
      · exact hi.consHistClean
      · intro r' ch' k' h1
        have h1' : 1 ≤ g.pStage r' ch' k' := by
          by_cases h : r' = r ∧ ch' = ch ∧ k' = k
          · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
          · simpa [g', h] using h1
        obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1'
        exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' k' h2
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
          obtain ⟨hstLt, _⟩ := hi.storeWit r ch k (by omega)
          simp only [g', and_self, ↓reduceIte, List.length_append, List.length_singleton, Nat.lt_add_one, true_and]
          exact ⟨hstLt, by rw [list_getElem?_snoc_self]⟩
        · simp only [g', h, ↓reduceIte] at h2 ⊢
          obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' hc2
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
          obtain ⟨_, hcntLt, _⟩ := hi.cntWit r ch (g.firstK r ch) (by omega)
          simp only [g', true_and, hneFirst, hflip, ↓reduceIte]; exact hcntLt
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simpa [g', hrc, hne] using hi.cntOrder r' ch' (by simpa [g', hrc] using hc2)
      · intro r' ch' hc2 h6
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip] at h6
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simp only [g', hrc, hne, ↓reduceIte] at hc2 h6 ⊢
          obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' hc2 h7
        by_cases hrc : r' = r ∧ ch' = ch
        · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip] at h7
        · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
          simp only [g', hrc, hne, ↓reduceIte] at hc2 h7 ⊢
          obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
          exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro u x r' ch' k' m hx ha
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · rcases hi.cntAccessOnly u x r' ch' k' m hprev ha with ⟨h1, hu⟩ | ⟨hc2, hu⟩ | ⟨hc2, h7, hu⟩
          · by_cases hrc : r' = r ∧ ch' = ch
            · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; exact Or.inl ⟨by simp [g'], by simp [g', hneFirst, hu]⟩
            · have hne : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
              exact Or.inl ⟨by simpa [g', hrc] using h1, by simpa [g', hne] using hu⟩
          · have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
            have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
            exact Or.inr (Or.inl ⟨by simpa [g', hne] using hc2, by simpa [g', hne3] using hu⟩)
          · have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
            have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
            exact Or.inr (Or.inr ⟨by simpa [g', hne] using hc2, by simpa [g', hne3] using h7, hu⟩)
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission] at ha
          obtain ⟨rfl, rfl⟩ := cntCell_inj ha.2.1
          exact Or.inr (Or.inl ⟨by simp [g'], by simp [g', hflip]⟩)
      · intro u x r' ch' k' m hx ha hw'
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
          have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
          have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
          exact ⟨by simpa [g', hne] using hc2, by simpa [g', hne3] using h6, hu⟩
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, cntCell, gemmDoneCell] at ha
      · intro u x r' k' ch' p' k0 m0 hx ha hw'
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
          refine ⟨?_, hu⟩
          by_cases h : r' = r ∧ ch' = ch ∧ k' = k
          · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g']
          · simpa [g', h] using h1
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, cntCell, gemmCell] at ha
      · intro r' p' ch' hw
        obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
        have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; omega
        have hne3 : ∀ k'', ¬ (r' = r ∧ ch' = ch ∧ k'' = k) := fun _ ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
        exact ⟨by simpa [g', hne] using hc2, by simpa [g', hne3] using h6, hbar,
          by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · exact hi.consLocalReduceReady
      · intro u x r' k' ch' p' k0 m0 hx ha hnw
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
        · simp [Occurrence.access, Event.accesses, gProdCounter, SiteEvent.emission, cntCell, gemmCell] at ha
      · exact hi.consGuardReady
      · exact hi.consGuardWaiting
  · -- Stage 5 -> 6: gProdBarrier atomic add +1 on gemmDoneCell (0 -> 1)
    obtain ⟨mem', pend', v, hf, hfinEq, hvs⟩ := fireGroup_singleton' events
    subst hvs; subst hfinEq
    cases hf
    dsimp only [unifiedScaledLaunch]
    obtain ⟨hcnt2, hflip⟩ := prod_cnt2_of_stage456 hi (r := r) (ch := ch) (k := k) (by omega)
    have hneFirst : g.firstK r ch ≠ k := by rw [← hflip]; exact (flipFin2_ne _).symm
    have hgd0 : s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0 := by
      have := hi.gemmDoneVal r ch; rw [hflip, hs5] at this; simpa using this
    have hval1 : (AtomicOp.add .nat 1).apply (s.mem.cell (gemmDoneCell r.val ch.val)) = .of .nat 1 := by
      rw [hgd0]; rfl
    let g' : UniScaledGhost P twoChunks :=
      { g with
        pStage := fun r' ch' k' => if r' = r ∧ ch' = ch ∧ k' = k then 6 else g.pStage r' ch' k'
        iBar := fun r' ch' => if r' = r ∧ ch' = ch then s.history.length else g.iBar r' ch' }
    refine ⟨g', ?_⟩
    constructor
    · exact hi.pendingNil
    · exact hi.consPendingNil
    · exact hi.runC
    · intro b hb; by_cases hba : b = prod P r ch k
      · exact Or.inl ⟨r, ch, k, hba⟩
      · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
    · intro r' ch' k'
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g', Function.update_self, expectedProdCursor]
      · have hne : prod P r' ch' k' ≠ prod P r ch k := fun heq => h (prod_inj heq)
        simp only [g', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.pcProd r' ch' k'
    · intro r' p'; simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p'))]; exact hi.pcCons r' p'
    · intro r' ch' k'
      have hsame := w.local_frame s.mem (gemmDoneCell r.val ch.val) ((AtomicOp.add .nat 1).apply (s.mem.cell (gemmDoneCell r.val ch.val))) (prod P r' ch' k')
      have hregs := regs_of_sameLocal hsame
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'
        exact ⟨fun h0 => by simp [g'] at h0, fun _ _ => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r ch k).2 (by omega) (by omega))⟩
      · simp only [g', h, ↓reduceIte]
        exact ⟨fun h0 => by
            obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
            exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
          fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
    · intro r' p'; exact sameLocal_trans' (sameLocal_symm (w.local_frame s.mem _ _ (cta r' p'))) (hi.consLocal r' p')
    · exact hi.consGemmDoneConst
    · exact hi.consGemmConst
    · exact hi.cStageValid
    · exact hi.cPcEq
    · exact hi.cGridCounter
    · exact hi.cReduceVal
    · exact hi.cTopkVal
    · exact hi.cPhase1Mono
    · exact hi.cPollMono
    · exact hi.cPhase2Mono
    · exact hi.cntBound
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨_, _, h2⟩ := hi.cntInv r ch
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => by simp [g'] at hc1; omega, fun hc2 => ?_⟩
        have := h2 hc2; simp only [g', true_and, hneFirst, hflip, ↓reduceIte]; exact ⟨this.1, by omega, by omega⟩
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntInv r' ch'
    · intro r' ch'
      rw [w.read_other s.mem _ _ _ (by simp [cntCell, gemmDoneCell])]
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        refine ⟨fun hc0 => by simp [g'] at hc0; omega, fun hc1 => by simp [g'] at hc1; omega, fun hc2 => ?_⟩
        have hcv := (hi.cntCellVal r ch).2.2 hc2
        rw [hflip, hs5] at hcv
        simp only [g', true_and, hflip, ↓reduceIte]; simpa using hcv
      · have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simpa [g', hne] using hi.cntCellVal r' ch'
    · intro r' ch'
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        simp only [g', true_and, hcnt2, hflip, ↓reduceIte]
        exact (w.read_same s.mem _ _).trans hval1
      · have hneCell : gemmDoneCell r'.val ch'.val ≠ gemmDoneCell r.val ch.val := fun heq => hrc (gemmDoneCell_inj heq)
        have hne : ∀ k', ¬ (r' = r ∧ ch' = ch ∧ k' = k) := fun k' ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        rw [w.read_other s.mem _ _ _ hneCell, hi.gemmDoneVal r' ch']; simp [g', hne]
    · intro r' ch' k' h1 p'
      rw [w.read_other s.mem _ _ _ (by simp [gemmCell, gemmDoneCell])]
      by_cases h : r' = r ∧ ch' = ch ∧ k' = k
      · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; exact hi.gemmCellVal r ch k (by omega) p'
      · exact hi.gemmCellVal r' ch' k' (by simpa [g', h] using h1) p'
    · intro q h1 h2 h3; rw [w.read_other s.mem _ _ _ (h2 r ch)]; exact hi.cellAgreeOther q h1 h2 h3
    · exact hi.cmapMono
    · intro j hj; exact Nat.lt_trans (hi.cmapBound j hj) (by simp)
    · intro j hj; rw [list_getElem?_snoc_lt (hi.cmapBound j hj)]; exact hi.cmapEq j hj
    · intro u x hx
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.histPart u x hprev
      · exact Or.inr ⟨r, ch, k, rfl, Or.inr (Or.inr (Or.inr (Or.inl rfl)))⟩
    · exact hi.consHistClean
    · intro r' ch' k' h1
      have h1' : 1 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h1
      obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1'
      exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' k' h2
      have h2' : 2 ≤ g.pStage r' ch' k' := by
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; omega
        · simpa [g', h] using h2
      obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2'
      exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.cntOrder
    · intro r' ch' hc2 h6
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
        obtain ⟨_, hcntLt, _⟩ := hi.cntWit r ch k (by omega)
        simp only [g', and_self, hflip, ↓reduceIte, List.length_append, List.length_singleton, Nat.lt_add_one, true_and]
        exact ⟨hcntLt, by rw [list_getElem?_snoc_self]⟩
      · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simp only [g', hrc, hne, ↓reduceIte] at h6 ⊢
        obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro r' ch' hc2 h7
      by_cases hrc : r' = r ∧ ch' = ch
      · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'; simp [g', hflip] at h7
      · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
        simp only [g', hrc, hne, ↓reduceIte] at h7 ⊢
        obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · intro u x r' ch' k' m hx ha
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · rcases hi.cntAccessOnly u x r' ch' k' m hprev ha with h1 | h2 | ⟨hc2, h7, hu⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · have hne : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := by
            rintro ⟨rfl, rfl, _⟩; rw [hflip] at h7; omega
          exact Or.inr (Or.inr ⟨hc2, by simpa [g', hne] using h7, hu⟩)
      · simp [Occurrence.access, Event.accesses, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at ha
    · intro u x r' ch' k' m hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨hc2, h6, hu⟩ := hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
        have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; rw [hflip] at h6; omega
        have hne3 : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
        exact ⟨hc2, by simpa [g', hne3] using h6, by simpa [g', hne] using hu⟩
      · simp [Occurrence.access, Event.accesses, gProdBarrier, SiteEvent.emission] at ha
        obtain ⟨rfl, rfl⟩ := gemmDoneCell_inj ha.2.1
        exact ⟨hcnt2, by simp [g', hflip], by simp [g']⟩
    · intro u x r' k' ch' p' k0 m0 hx ha hw'
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · obtain ⟨h1, hu⟩ := hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
        refine ⟨?_, hu⟩
        by_cases h : r' = r ∧ ch' = ch ∧ k' = k
        · rcases h with ⟨hr', hch', hk'⟩; subst r'; subst ch'; subst k'; simp [g']
        · simpa [g', h] using h1
      · simp [Occurrence.access, Event.accesses, gProdBarrier, SiteEvent.emission, gemmDoneCell, gemmCell] at ha
    · intro r' p' ch' hw
      obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
      have hne : ¬ (r' = r ∧ ch' = ch) := by rintro ⟨rfl, rfl⟩; rw [hflip] at h6; omega
      have hne3 : ¬ (r' = r ∧ ch' = ch ∧ flipFin2 (g.firstK r' ch') = k) := fun ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩
      exact ⟨hc2, by simpa [g', hne3] using h6, by simpa [g', hne] using hbar,
        by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
    · exact hi.consLocalReduceReady
    · intro u x r' k' ch' p' k0 m0 hx ha hnw
      rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
      · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
      · simp [Occurrence.access, Event.accesses, gProdBarrier, SiteEvent.emission, gemmDoneCell, gemmCell] at ha
    · exact hi.consGuardReady
    · exact hi.consGuardWaiting

private theorem liftConsCur_next {twoChunks : Bool} (nx : Next (ScaledPC twoChunks)) :
    (match nx with
     | .finish => (Next.finish : Next (UnifiedScaledPC twoChunks))
     | .emitGroup h t k => Next.emitGroup h t (fun vs => .inr (k vs))).cursor = liftConsCur nx.cursor := by
  cases nx <;> rfl

private theorem uniScaledInv_step_cons_segment {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {p : Fin P} {pc : UnifiedScaledPC twoChunks} {mem : DistState}
    (atPC : s.pc (cta r p) = some (.ready pc))
    (access : ∀ q ∈ (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment pc).reads s.mem ∪
        (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment pc).writes s.mem,
      AccessibleAt (unifiedScaledLaunch P hP twoChunks persistent w).symm (cta r p) q ∧ ¬ InFlight s.trace q)
    (success : (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment pc).run s.mem = some mem) :
    let seg := ((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment pc
    ∃ g', UniScaledInv P hP twoChunks persistent w inp init
      { mem := mem
        history := s.history ++ [.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem)]
        pending := s.pending
        pc := Function.update s.pc (cta r p)
          (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).next pc s.mem).cursor }
      g' := by
  dsimp only
  have hpcC : ∃ cpc : ScaledPC twoChunks, pc = .inr cpc ∧ g.fC.pc (cta r p) = some (.ready cpc) := by
    have h := (hi.pcCons r p).symm.trans atPC
    cases hfc : g.fC.pc (cta r p) with
    | none => rw [hfc] at h; cases h
    | some cur =>
      cases cur with
      | ready cpc => rw [hfc] at h; simp [liftConsCur] at h; exact ⟨cpc, h.symm, rfl⟩
      | waiting _ _ _ => rw [hfc] at h; simp [liftConsCur] at h
  rcases hpcC with ⟨cpc, rfl, hatC⟩
  rw [unifiedScaledLaunch_program_cta, liftCons] at success access
  obtain ⟨σC', hrunC', hrEq, hwEq, hnxEq, hlocW, hlocOther, hframe, hagreeW,
    hnoGD, hnoCnt, hnoGemm, hnoTopk, hredHit, hredFrame, hclean, hgemmOrd⟩ :=
    cons_segment_project hi hatC success
  have haccC : ∀ q ∈ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads g.fC.mem ∪
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem,
      AccessibleAt (scaledLaunch P hP twoChunks w).symm (cta r p) q ∧ ¬ InFlight g.fC.trace q := by
    intro q hq; rw [← hrEq, ← hwEq] at hq
    exact ⟨(access q hq).1, not_inFlight_of_clean (cons_no_initiate hi) q⟩
  let fC' : Config (ScaledPC twoChunks) :=
    { mem := σC'
      history := g.fC.history ++ [.segment (cta r p)
        ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads g.fC.mem)
        ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem)]
      pending := g.fC.pending
      pc := Function.update g.fC.pc (cta r p)
        (((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc g.fC.mem).cursor }
  have hstepC : step (scaledLaunch P hP twoChunks w) g.fC (.agent (cta r p)) fC' :=
    .segment hatC rfl (by rw [scaledLaunch_program_cta]; rfl) haccC hrunC'
  have hst := scaled_next_stage_eq (hi.cStageValid r p) ((hi.cPcEq r p).symm.trans hatC)
  let st' := if (∃ ch, cpc = .inChunk ch .afterPre) ∧ p.val ≠ 0 then g.cStage r p + 7 else g.cStage r p + 1
  have hnxVal : ((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc g.fC.mem =
      fixedNext P twoChunks r p cpc := by
    obtain ⟨hact, hgC⟩ := hi.consGuardReady r p cpc hatC
    exact scaled_prog_next_of_guard (hP := hP) (w := w) hact hgC
  have htrC : fC'.trace = g.fC.trace := by
    simp [fC', Machine.trace, List.filterMap_append, Occurrence.event?]
  let g' : UniScaledGhost P twoChunks :=
    { g with
      schedC := g.schedC ++ [.agent (cta r p)]
      fC := fC'
      cmap := fun j => if j = g.fC.history.length then s.history.length else g.cmap j
      cStage := fun r' p' => if r' = r ∧ p' = p then st' else g.cStage r' p' }
  have hpresC := scaled_segment_preserves_guard (hP := hP) (w := w) hrunC'
  have hsegRW : (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).reads s.mem =
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads g.fC.mem ∧
      (((unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p)).segment (.inr cpc)).writes s.mem =
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem := by
    rw [unifiedScaledLaunch_program_cta, liftCons]; exact ⟨hrEq, hwEq⟩
  refine ⟨g', ?_⟩
  constructor
  · exact hi.pendingNil
  · exact hi.consPendingNil
  · exact run_snoc hi.runC hstepC
  · intro b hb; by_cases hba : b = cta r p
    · exact Or.inr ⟨r, p, hba⟩
    · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
  · intro r' ch' k'
    simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]; exact hi.pcProd r' ch' k'
  · intro r' p'
    by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨rfl, rfl⟩
      simp only [g', fC', Function.update_self, unifiedScaledLaunch_program_cta, liftCons, hnxEq]
      exact liftConsCur_next _
    · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
      simp only [g', fC', Function.update_of_ne hne]; exact hi.pcCons r' p'
  · intro r' ch' k'
    have hsame := (hlocOther (prod P r' ch' k') (prod_ne_cta r' ch' k' r p)).1
    have hregs := regs_of_sameLocal hsame
    exact ⟨fun h0 => by
        obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
        exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
      fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
  · intro r' p'
    by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨rfl, rfl⟩; exact hlocW
    · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
      obtain ⟨hlS, hlC⟩ := hlocOther (cta r' p') hne
      exact sameLocal_trans' (sameLocal_symm hlS) (sameLocal_trans' (hi.consLocal r' p') hlC)
  · intro r' ch'; rw [(hframe _ (hnoGD r' ch')).2]; exact hi.consGemmDoneConst r' ch'
  · intro r' k' c'; obtain ⟨ch', p', rfl⟩ := col_decomp hP twoChunks c'
    rw [(hframe _ (hnoGemm r' k' (colOf P twoChunks ch' p'))).2]; exact hi.consGemmConst r' k' _
  · intro r' p'; by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; exact hst.1
    · simp only [g', h, ↓reduceIte]; exact hi.cStageValid r' p'
  · intro r' p'; by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨rfl, rfl⟩
      simp only [g', fC', and_self, ↓reduceIte, Function.update_self, hnxVal]; exact hst.2.1
    · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
      simp only [g', fC', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.cPcEq r' p'
  · intro r'; rw [htrC, hi.cGridCounter r']
    apply finRange_sum_congr; intro p'
    by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; exact hst.2.2.1.symm
    · simp [g', h]
  · intro r' p' ch' hge
    by_cases hloc : ∃ ch, cpc = .inChunk ch .localReduce
    · rcases hloc with ⟨ch, rfl⟩
      by_cases h : r' = r ∧ p' = p ∧ ch' = ch
      · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'; exact (hredHit ch rfl).1
      · have hneCell : reduceCell r'.val (ch'.val * P + p'.val) ≠ reduceCell r.val (ch.val * P + p.val) :=
          fun heq => by obtain ⟨rfl, rfl, rfl⟩ := reduceCell_inj heq; exact h ⟨rfl, rfl, rfl⟩
        rw [(hredHit ch rfl).2 _ hneCell]
        apply hi.cReduceVal r' p' ch'
        by_cases hrp : r' = r ∧ p' = p
        · rcases hrp with ⟨hr', hp'⟩; subst r'; subst p'
          have hchNe : ch' ≠ ch := fun heq => h ⟨rfl, rfl, heq⟩
          have hge' : 16 * ch'.val + 3 ≤ st' := by simpa [g'] using hge
          rcases (hst.2.2.2 ch').2.1.mp hge' with h0 | h0
          · exact h0
          · cases h0; exact False.elim (hchNe rfl)
        · simpa [g', hrp] using hge
    · have hnp : ∀ ch, cpc ≠ .inChunk ch .localReduce := fun ch h => hloc ⟨ch, h⟩
      rw [hredFrame hnp]
      apply hi.cReduceVal r' p' ch'
      by_cases hrp : r' = r ∧ p' = p
      · rcases hrp with ⟨hr', hp'⟩; subst r'; subst p'
        have hge' : 16 * ch'.val + 3 ≤ st' := by simpa [g'] using hge
        rcases (hst.2.2.2 ch').2.1.mp hge' with h0 | h0
        · exact h0
        · exact False.elim (hnp ch' h0)
      · simpa [g', hrp] using hge
  · intro r' ch'
    rw [(hframe _ (hnoTopk r' ch')).2, hi.cTopkVal r' ch']
    by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
    · rcases h with ⟨hr', hp0⟩; subst r'; subst hp0
      have hiff : (16 * ch'.val + 8 ≤ st') ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := (hst.2.2.2 ch').2.2.2.2.1 rfl
      simp only [g', and_self, ↓reduceIte, hiff]
    · simp [g', h]
  · intro r' ch' ⟨q, hq⟩ q'
    have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
      by_cases h : r' = r ∧ q = p
      · rcases h with ⟨rfl, rfl⟩; exact (hst.2.2.2 ch').2.2.2.1.mp (by simpa [g'] using hq)
      · simpa [g', h] using hq
    have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
    by_cases h : r' = r ∧ q' = p
    · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; exact (hst.2.2.2 ch').2.2.1.mpr hold
    · simpa [g', h] using hold
  · intro r' src ch' hge
    have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
      by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
      · rcases h with ⟨rfl, hp0⟩; subst hp0
        simp only [g', and_self, ↓reduceIte] at hge
        split_ifs at hge ⊢
        · exact (hst.2.2.2 ch').2.2.2.2.2.1 rfl |>.mp hge
        · exact (hst.2.2.2 ch').2.2.2.2.2.2.1 rfl |>.mp hge
      · simpa [g', h] using hge
    have hold := hi.cPollMono r' src ch' hgeOld
    by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
    · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]
      exact (hst.2.2.2 ch').2.2.2.2.1 rfl |>.mpr hold
    · simpa [g', h] using hold
  · intro r' ch' ⟨q, hq⟩ q'
    have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
      by_cases h : r' = r ∧ q = p
      · rcases h with ⟨rfl, rfl⟩; exact (hst.2.2.2 ch').2.2.2.2.2.2.2.2.mp (by simpa [g'] using hq)
      · simpa [g', h] using hq
    have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
    by_cases h : r' = r ∧ q' = p
    · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; exact (hst.2.2.2 ch').2.2.2.2.2.2.2.1.mpr hold
    · simpa [g', h] using hold
  · exact hi.cntBound
  · exact hi.cntInv
  · intro r' ch'; rw [(hframe _ (hnoCnt r' ch')).1]; exact hi.cntCellVal r' ch'
  · intro r' ch'; rw [(hframe _ (hnoGD r' ch')).1]; exact hi.gemmDoneVal r' ch'
  · intro r' ch' k' h1 p'
    have hcell := (hframe _ (hnoGemm r' k' (colOf P twoChunks ch' p'))).1
    exact hcell.trans (hi.gemmCellVal r' ch' k' h1 p')
  · intro q h1 h2 h3
    by_cases hw : q ∈ (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes g.fC.mem
    · exact hagreeW q hw
    · rw [(hframe q hw).1, (hframe q hw).2]; exact hi.cellAgreeOther q h1 h2 h3
  · intro i j hij hj
    simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
    by_cases hjEq : j = g.fC.history.length
    · subst hjEq
      have hiNe : i ≠ g.fC.history.length := by omega
      simp only [hiNe, ↓reduceIte]; exact hi.cmapBound i hij
    · have hjLt : j < g.fC.history.length := by omega
      have hiNe : i ≠ g.fC.history.length := by omega
      simp only [hiNe, hjEq, ↓reduceIte]; exact hi.cmapMono i j hij hjLt
  · intro j hj
    simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
    by_cases hjEq : j = g.fC.history.length
    · subst hjEq; simp
    · simp only [hjEq, ↓reduceIte]; exact Nat.lt_trans (hi.cmapBound j (by omega)) (by simp)
  · intro j hj
    simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
    by_cases hjEq : j = g.fC.history.length
    · subst hjEq; simp only [↓reduceIte, list_getElem?_snoc_self, hsegRW.1, hsegRW.2]
    · have hjLt : j < g.fC.history.length := by omega
      simp only [hjEq, ↓reduceIte, list_getElem?_snoc_lt (hi.cmapBound j hjLt), list_getElem?_snoc_lt hjLt]
      exact hi.cmapEq j hjLt
  · intro u x hx
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · rcases hi.histPart u x hprev with ⟨j, hj, rfl, hc⟩ | hp
      · exact Or.inl ⟨j, by simp [g', fC']; omega, by simp [g', Nat.ne_of_lt hj], hc⟩
      · exact Or.inr hp
    · rw [hsegRW.1, hsegRW.2]
      exact Or.inl ⟨g.fC.history.length, by simp [g', fC'], by simp [g'], hclean⟩
  · intro j x hx
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.consHistClean j x hprev
    · exact hclean
  · intro r' ch' k' h1; obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1
    exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro r' ch' k' h2; obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2
    exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · exact hi.cntOrder
  · intro r' ch' hc2 h6; obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
    exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro r' ch' hc2 h7; obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
    exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro u x r' ch' k' m hx ha
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.cntAccessOnly u x r' ch' k' m hprev ha
    · rw [hsegRW.1, hsegRW.2] at ha; exact False.elim (hclean.2.1 _ _ _ ha r' ch' rfl)
  · intro u x r' ch' k' m hx ha hw'
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
    · rw [hsegRW.1, hsegRW.2] at ha; exact False.elim (hclean.2.2.1 _ _ _ ha hw' r' ch' rfl)
  · intro u x r' k' ch' p' k0 m0 hx ha hw'
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
    · rw [hsegRW.1, hsegRW.2] at ha; exact False.elim (hclean.2.2.2.1 _ _ _ ha hw' r' k' (colOf P twoChunks ch' p') rfl)
  · intro r' p' ch' hw; obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
    exact ⟨hc2, h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro r' p' ch' hge
    apply hi.consLocalReduceReady r' p' ch'
    by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨rfl, rfl⟩; exact (hst.2.2.2 ch').1.mp (by simpa [g'] using hge)
    · simpa [g', h] using hge
  · intro u x r' k' ch' p' k0 m0 hx ha hnw
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
    · rw [hsegRW.1, hsegRW.2] at ha
      obtain ⟨rfl, rfl, hwait, hlt⟩ := hgemmOrd r' k' ch' p' k0 m0 ha hnw
      exact ⟨hwait, hlt, rfl⟩
  · intro r' p' pc' hpc'
    by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
      simp only [g', fC', Function.update_self, hnxVal] at hpc'
      cases hf : fixedGroup P twoChunks r p cpc with
      | none => simp [fixedNext, hf, Next.cursor] at hpc'
      | some g0 => simp [fixedNext, hf, Next.cursor] at hpc'
    · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
      simp only [g', fC', Function.update_of_ne hne] at hpc'
      obtain ⟨ha0, hg0⟩ := hi.consGuardReady r' p' pc' hpc'
      exact ⟨ha0, (cutGuard_of_sameLocal' (hlocOther (cta r' p') hne).2).mp hg0⟩
  · intro r' p' h' t' fn' hpc'
    by_cases h : r' = r ∧ p' = p
    · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
      simp only [g', fC', Function.update_self, hnxVal] at hpc'
      cases hf : fixedGroup P twoChunks r p cpc with
      | none => simp [fixedNext, hf, Next.cursor] at hpc'
      | some g0 =>
        simp only [fixedNext, hf, Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpc'
        rcases hpc' with ⟨rfl, rfl, rfl⟩
        obtain ⟨haCont, hgCont⟩ := hpresC.2.2.1 (by simp [hf])
        exact ⟨rfl, cpc, g0, hpresC.1, hf, rfl, fun _ => rfl, haCont, hgCont⟩
    · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
      simp only [g', fC', Function.update_of_ne hne] at hpc'
      obtain ⟨ht0, pc0, g0, ha0, hfg0, hh0, hfn0, haC0, hgC0⟩ := hi.consGuardWaiting r' p' h' t' fn' hpc'
      exact ⟨ht0, pc0, g0, ha0, hfg0, hh0, hfn0, haC0, (cutGuard_of_sameLocal' (hlocOther (cta r' p') hne).2).mp hgC0⟩

private theorem isConsOccClean_waitGemm {P : Nat} {twoChunks : Bool}
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) :
    IsConsOccClean P twoChunks (.issued (cta r p) ((gWaitGemmS r ch.val).head.emission (cta r p))) :=
  ⟨⟨r, p, rfl⟩,
   (fun _ _ _ ha _ _ hq => by subst hq; simp [Occurrence.access, Event.accesses, gWaitGemmS, SiteEvent.emission, gemmDoneCell, cntCell] at ha),
   (fun _ _ _ ha hw _ _ _ => by simp [Occurrence.access, Event.accesses, gWaitGemmS, SiteEvent.emission] at ha; rcases ha with ⟨rfl, _, _⟩; cases hw),
   (fun _ _ _ ha hw _ _ _ => by simp [Occurrence.access, Event.accesses, gWaitGemmS, SiteEvent.emission] at ha; rcases ha with ⟨rfl, _, _⟩; cases hw),
   (fun _ _ he hb => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [gWaitGemmS, SiteEvent.emission, Event.bump?] at hb),
   (fun _ _ he => by simp [Occurrence.event?, gWaitGemmS, SiteEvent.emission] at he),
   (fun _ _ _ h => by cases h),
   (fun _ _ _ he hr => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [gWaitGemmS, SiteEvent.emission, Event.releaseOf?] at hr),
   (fun r' ch' k0 m0 ha => by
     simp [Occurrence.access, Event.accesses, gWaitGemmS, SiteEvent.emission] at ha
     rcases ha with ⟨_, haddr, rfl⟩
     have hrEq : r' = r := Fin.ext (by
       have := congrArg Addr.space haddr; simp [gemmDoneCell] at this; exact this)
     subst hrEq; exact ⟨p, rfl, rfl⟩)⟩

private theorem isConsOccClean_bumpGrid {P : Nat} {twoChunks : Bool}
    (r : Fin 2) (p : Fin P) :
    IsConsOccClean P twoChunks (.issued (cta r p) ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p))) :=
  ⟨⟨r, p, rfl⟩,
   (fun _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, Bump.accesses, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha),
   (fun _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, Bump.accesses, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha),
   (fun _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, Bump.accesses, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha),
   (fun _ _ he hb => by
     simp only [Occurrence.event?, Option.some.injEq] at he; subst he
     simp only [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, Event.bump?, Option.some.injEq] at hb
     subst hb; fin_cases r <;> trivial),
   (fun _ _ he => by simp [Occurrence.event?, RepairedSourceConsumer.gBumpGrid, SiteEvent.emission] at he),
   (fun _ _ _ h => by cases h),
   (fun _ _ _ he hr => by
     simp only [Occurrence.event?, Option.some.injEq] at he; subst he
     fin_cases r <;> simp [RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission, Event.releaseOf?] at hr),
   (fun _ _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, Bump.accesses, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha)⟩

private theorem isConsOccClean_waitGrid {P : Nat} {twoChunks : Bool}
    (r : Fin 2) (p : Fin P) (n : Nat) :
    IsConsOccClean P twoChunks (.issued (cta r p) ((RepairedSourceConsumer.gWaitGrid r n).head.emission (cta r p))) :=
  ⟨⟨r, p, rfl⟩,
   (fun _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha),
   (fun _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha),
   (fun _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha),
   (fun _ _ he hb => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, Event.bump?] at hb),
   (fun _ _ he => by simp [Occurrence.event?, RepairedSourceConsumer.gWaitGrid, SiteEvent.emission] at he),
   (fun _ _ _ h => by cases h),
   (fun _ _ _ he hr => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, Event.releaseOf?] at hr),
   (fun _ _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha)⟩

private theorem isConsOccClean_storeTopk {P : Nat} {twoChunks : Bool}
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) :
    IsConsOccClean P twoChunks (.issued (cta r p) ((gStoreTopkS r ch.val).head.emission (cta r p))) :=
  ⟨⟨r, p, rfl⟩,
   (fun _ _ _ ha _ _ hq => by subst hq; simp [Occurrence.access, Event.accesses, gStoreTopkS, SiteEvent.emission, topkDoneCell, cntCell] at ha),
   (fun _ _ _ ha _ _ _ hq => by subst hq; simp [Occurrence.access, Event.accesses, gStoreTopkS, SiteEvent.emission, topkDoneCell, gemmDoneCell] at ha),
   (fun _ _ _ ha _ _ _ _ hq => by subst hq; simp [Occurrence.access, Event.accesses, gStoreTopkS, SiteEvent.emission, topkDoneCell, gemmCell] at ha),
   (fun _ _ he hb => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [gStoreTopkS, SiteEvent.emission, Event.bump?] at hb),
   (fun _ _ he => by simp [Occurrence.event?, gStoreTopkS, SiteEvent.emission] at he),
   (fun _ _ _ h => by cases h),
   (fun _ _ _ he hr => by
     simp only [Occurrence.event?, Option.some.injEq] at he; subst he
     simp only [gStoreTopkS, SiteEvent.emission, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
       Option.some.injEq, Prod.mk.injEq, Counter.word.injEq] at hr
     exact ⟨r, ch, hr.1.symm⟩),
   (fun _ _ _ _ ha => by simp [Occurrence.access, Event.accesses, gStoreTopkS, SiteEvent.emission, topkDoneCell, gemmDoneCell] at ha)⟩

private theorem isConsOccClean_pollTopk {P : Nat} {twoChunks : Bool}
    (r src : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)) :
    IsConsOccClean P twoChunks (.issued (cta r p) ((gPollTopkS src ch.val).head.emission (cta r p))) :=
  ⟨⟨r, p, rfl⟩,
   (fun _ _ _ ha _ _ hq => by subst hq; simp [Occurrence.access, Event.accesses, gPollTopkS, SiteEvent.emission, topkDoneCell, cntCell] at ha),
   (fun _ _ _ ha hw _ _ _ => by simp [Occurrence.access, Event.accesses, gPollTopkS, SiteEvent.emission] at ha; rcases ha with ⟨rfl, _, _⟩; cases hw),
   (fun _ _ _ ha hw _ _ _ => by simp [Occurrence.access, Event.accesses, gPollTopkS, SiteEvent.emission] at ha; rcases ha with ⟨rfl, _, _⟩; cases hw),
   (fun _ _ he hb => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [gPollTopkS, SiteEvent.emission, Event.bump?] at hb),
   (fun _ _ he => by simp [Occurrence.event?, gPollTopkS, SiteEvent.emission] at he),
   (fun _ _ _ h => by cases h),
   (fun _ _ _ he hr => by simp [Occurrence.event?, Option.some.injEq] at he; subst he; simp [gPollTopkS, SiteEvent.emission, Event.releaseOf?] at hr),
   (fun _ _ _ _ ha => by simp [Occurrence.access, Event.accesses, gPollTopkS, SiteEvent.emission, topkDoneCell, gemmDoneCell] at ha)⟩

private theorem uniScaledInv_step_cons_fire_common {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {p : Fin P} {h : Emission} {fnC : List (Option MemCell) → ScaledPC twoChunks}
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    {pc0 : ScaledPC twoChunks}
    (hatC : g.fC.pc (cta r p) = some (.waiting h [] fnC))
    (owned : ∀ x ∈ [h], x.actor.within (cta r p))
    (haCont : activePC p (fixedCont p pc0) = Bool.true)
    (hgCont : CutGuard P twoChunks r p (fixedCont p pc0) (g.fC.mem.view (cta r p)))
    (hfn0 : ∀ vs, fnC vs = fixedCont p pc0)
    (st' : Nat) (e : Emission) (vC : Option MemCell) (memC' : DistState)
    (hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine e memC' g.fC.pending vC)
    (hclean : IsConsOccClean P twoChunks (.issued (cta r p) e))
    (hvs_eq : fnC [v] = fnC [vC])
    (hval : validStage twoChunks p st')
    (hexp : expectedCursor P twoChunks r p st' = some (.ready (fnC [vC])))
    (hlocS : ∀ a, DistState.SameLocal a s.mem mem')
    (hlocC : ∀ a, DistState.SameLocal a g.fC.mem memC')
    (hmemS_cnt : ∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), mem'.cell (cntCell r'.val ch'.val) = s.mem.cell (cntCell r'.val ch'.val))
    (hmemS_gd : ∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), mem'.cell (gemmDoneCell r'.val ch'.val) = s.mem.cell (gemmDoneCell r'.val ch'.val))
    (hmemS_gm : ∀ (r' k' : Fin 2) (c' : Fin (totalCols P twoChunks)), mem'.cell (gemmCell P twoChunks r'.val k'.val c'.val) = s.mem.cell (gemmCell P twoChunks r'.val k'.val c'.val))
    (hmemC_gd : ∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), memC'.cell (gemmDoneCell r'.val ch'.val) = g.fC.mem.cell (gemmDoneCell r'.val ch'.val))
    (hmemC_gm : ∀ (r' k' : Fin 2) (c' : Fin (totalCols P twoChunks)), memC'.cell (gemmCell P twoChunks r'.val k'.val c'.val) = g.fC.mem.cell (gemmCell P twoChunks r'.val k'.val c'.val))
    (hmemC_red : ∀ r' off, memC'.cell (reduceCell r' off) = g.fC.mem.cell (reduceCell r' off))
    (hmemOther : ∀ q,
      (∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), q ≠ cntCell r'.val ch'.val) →
      (∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), q ≠ gemmDoneCell r'.val ch'.val) →
      (∀ (r' k' : Fin 2) (c' : Fin (totalCols P twoChunks)), q ≠ gemmCell P twoChunks r'.val k'.val c'.val) →
      mem'.cell q = memC'.cell q)
    (hgrid : ∀ r' : Fin 2,
      Counter.value (scaledLaunch P hP twoChunks w).initialCount
        (g.fC.trace ++ [(e.actor, e.event)]) (RepairedSourceConsumer.gridBar r') =
      ((List.finRange P).map (fun p' => arrCount (if r' = r ∧ p' = p then st' else g.cStage r' p'))).sum)
    (hredMono : ∀ ch' : Fin (chunkCount twoChunks), 16 * ch'.val + 3 ≤ st' → 16 * ch'.val + 3 ≤ g.cStage r p)
    (hlrMono : ∀ ch' : Fin (chunkCount twoChunks), 16 * ch'.val + 2 ≤ st' → 16 * ch'.val + 2 ≤ g.cStage r p)
    (htopk : ∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), memC'.cell (topkDoneCell r'.val ch'.val) =
      if 16 * ch'.val + 8 ≤ (if r' = r ∧ (⟨0, hP⟩ : Fin P) = p then st' else g.cStage r' ⟨0, hP⟩)
      then .of .nat 1 else .of .nat 0)
    (hp1 : ∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), (∃ q, 16 * ch'.val + 6 ≤ (if r' = r ∧ q = p then st' else g.cStage r' q)) →
      ∀ q', 16 * ch'.val + 4 ≤ (if r' = r ∧ q' = p then st' else g.cStage r' q'))
    (hpoll : ∀ (r' src : Fin 2) (ch' : Fin (chunkCount twoChunks)),
      (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤
        (if r' = r ∧ (⟨0, hP⟩ : Fin P) = p then st' else g.cStage r' ⟨0, hP⟩) →
      16 * ch'.val + 8 ≤ (if src = r ∧ (⟨0, hP⟩ : Fin P) = p then st' else g.cStage src ⟨0, hP⟩))
    (hp2 : ∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), (∃ q, 16 * ch'.val + 16 ≤ (if r' = r ∧ q = p then st' else g.cStage r' q)) →
      ∀ q', 16 * ch'.val + 14 ≤ (if r' = r ∧ q' = p then st' else g.cStage r' q'))
    (hnoGemmR : ∀ (r' k' : Fin 2) (ch' : Fin (chunkCount twoChunks)) (p' : Fin P) k0 m0,
      ¬ (Occurrence.issued (cta r p) e).access (gemmCell P twoChunks r'.val k'.val (ch'.val * P + p'.val)) k0 m0)
    (hpendEq : pend' = s.pending) (heEq : e = h)
    (haccC : e.event.AccessibleBy (scaledLaunch P hP twoChunks w).symm e.actor) :
    ∃ g', UniScaledInv P hP twoChunks persistent w inp init
      { mem := mem', history := s.history ++ [.issued (cta r p) e], pending := pend',
        pc := Function.update s.pc (cta r p) (some (.ready (.inr (fnC [v])))) } g' := by
  subst heEq; subst hpendEq
  have hnoPF : ¬ PendingFence g.fC.toMachine e := fun hpf => by
    rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [hi.consPendingNil] at hold <;> cases hold
  have hnoIF : ∀ k0 q0 m0, (k0, q0, m0) ∈ e.event.accesses → ¬ InFlight g.fC.trace q0 :=
    fun _ q0 _ _ => not_inFlight_of_clean (cons_no_initiate hi) q0
  let fC' : Config (ScaledPC twoChunks) :=
    { mem := memC', history := g.fC.history ++ [.issued (cta r p) e], pending := g.fC.pending,
      pc := Function.update g.fC.pc (cta r p) (some (.ready (fnC [vC]))) }
  have hstepC : step (scaledLaunch P hP twoChunks w) g.fC (.agent (cta r p)) fC' :=
    .fire hatC owned (FireGroup.cons haccC hnoIF hnoPF hfC (FireGroup.nil _))
  have htrC : fC'.trace = g.fC.trace ++ [(e.actor, e.event)] := by
    simp [fC', Machine.trace, List.filterMap_append, Occurrence.event?]
  let g' : UniScaledGhost P twoChunks :=
    { g with
      schedC := g.schedC ++ [.agent (cta r p)]
      fC := fC'
      cmap := fun j => if j = g.fC.history.length then s.history.length else g.cmap j
      cStage := fun r' p' => if r' = r ∧ p' = p then st' else g.cStage r' p' }
  refine ⟨g', ?_⟩
  constructor
  · exact hi.pendingNil
  · exact hi.consPendingNil
  · exact run_snoc hi.runC hstepC
  · intro b hb; by_cases hba : b = cta r p
    · exact Or.inr ⟨r, p, hba⟩
    · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
  · intro r' ch' k'; simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]; exact hi.pcProd r' ch' k'
  · intro r' p'; by_cases h' : r' = r ∧ p' = p
    · rcases h' with ⟨hr', hp'⟩; subst r'; subst p'; simp [g', fC', Function.update_self, hvs_eq, liftConsCur]
    · have hne : cta r' p' ≠ cta r p := fun heq => h' (cta_inj heq)
      simp only [g', fC', Function.update_of_ne hne]; exact hi.pcCons r' p'
  · intro r' ch' k'
    have hsame := hlocS (prod P r' ch' k')
    have hregs := regs_of_sameLocal hsame
    exact ⟨fun h0 => by
        obtain ⟨hp0, htb0, hgt0⟩ := (hi.prodView r' ch' k').1 h0
        exact ⟨(prodGuard_of_sameLocal hsame).mp hp0, by rw [← hregs]; exact htb0, by rw [← hregs]; exact hgt0⟩,
      fun h3 h7 => (prodGuard_of_sameLocal hsame).mp ((hi.prodView r' ch' k').2 h3 h7)⟩
  · intro r' p'; exact sameLocal_trans' (sameLocal_symm (hlocS (cta r' p'))) (sameLocal_trans' (hi.consLocal r' p') (hlocC (cta r' p')))
  · intro r' ch'; rw [hmemC_gd]; exact hi.consGemmDoneConst r' ch'
  · intro r' k' c'; rw [hmemC_gm]; exact hi.consGemmConst r' k' c'
  · intro r' p'; by_cases h' : r' = r ∧ p' = p
    · rcases h' with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', and_self, ↓reduceIte]; exact hval
    · simp only [g', h', ↓reduceIte]; exact hi.cStageValid r' p'
  · intro r' p'; by_cases h' : r' = r ∧ p' = p
    · rcases h' with ⟨hr', hp'⟩; subst r'; subst p'; simp only [g', fC', and_self, ↓reduceIte, Function.update_self]; exact hexp.symm
    · have hne : cta r' p' ≠ cta r p := fun heq => h' (cta_inj heq)
      simp only [g', fC', h', ↓reduceIte, Function.update_of_ne hne]; exact hi.cPcEq r' p'
  · intro r'; rw [htrC]; exact hgrid r'
  · intro r' p' ch' hge; rw [hmemC_red]; apply hi.cReduceVal r' p' ch'
    by_cases h' : r' = r ∧ p' = p
    · rcases h' with ⟨hr', hp'⟩; subst r'; subst p'; exact hredMono ch' (by simpa [g'] using hge)
    · simpa [g', h'] using hge
  · exact htopk
  · exact hp1
  · exact hpoll
  · exact hp2
  · exact hi.cntBound
  · exact hi.cntInv
  · intro r' ch'; rw [hmemS_cnt]; exact hi.cntCellVal r' ch'
  · intro r' ch'; rw [hmemS_gd]; exact hi.gemmDoneVal r' ch'
  · intro r' ch' k' h1 p'
    exact (hmemS_gm r' k' (colOf P twoChunks ch' p')).trans (hi.gemmCellVal r' ch' k' h1 p')
  · exact hmemOther
  · intro i j hij hj; simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
    by_cases hjEq : j = g.fC.history.length
    · subst hjEq; simp only [Nat.ne_of_lt hij, ↓reduceIte]; exact hi.cmapBound i hij
    · have hiNe : i ≠ g.fC.history.length := by omega
      simp only [hiNe, hjEq, ↓reduceIte]; exact hi.cmapMono i j hij (by omega)
  · intro j hj; simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
    by_cases hjEq : j = g.fC.history.length
    · subst hjEq; simp
    · simp only [hjEq, ↓reduceIte]; exact Nat.lt_trans (hi.cmapBound j (by omega)) (by simp)
  · intro j hj; simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
    by_cases hjEq : j = g.fC.history.length
    · subst hjEq; simp [list_getElem?_snoc_self]
    · have hjLt : j < g.fC.history.length := by omega
      simp only [hjEq, ↓reduceIte, list_getElem?_snoc_lt (hi.cmapBound j hjLt), list_getElem?_snoc_lt hjLt]
      exact hi.cmapEq j hjLt
  · intro u x hx
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · rcases hi.histPart u x hprev with ⟨j, hj, rfl, hc⟩ | hp
      · exact Or.inl ⟨j, by simp [g', fC']; omega, by simp [g', Nat.ne_of_lt hj], hc⟩
      · exact Or.inr hp
    · exact Or.inl ⟨g.fC.history.length, by simp [g', fC'], by simp [g'], hclean⟩
  · intro j x hx
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.consHistClean j x hprev
    · exact hclean
  · intro r' ch' k' h1; obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1
    exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro r' ch' k' h2; obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2
    exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · exact hi.cntOrder
  · intro r' ch' hc2 h6; obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
    exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro r' ch' hc2 h7; obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
    exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro u x r' ch' k' m hx ha
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.cntAccessOnly u x r' ch' k' m hprev ha
    · exact False.elim (hclean.2.1 _ _ _ ha r' ch' rfl)
  · intro u x r' ch' k' m hx ha hw'
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
    · exact False.elim (hclean.2.2.1 _ _ _ ha hw' r' ch' rfl)
  · intro u x r' k' ch' p' k0 m0 hx ha hw'
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
    · exact False.elim (hclean.2.2.2.1 _ _ _ ha hw' r' k' (colOf P twoChunks ch' p') rfl)
  · intro r' p' ch' hw; obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
    exact ⟨hc2, h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
  · intro r' p' ch' hge; apply hi.consLocalReduceReady r' p' ch'
    by_cases h' : r' = r ∧ p' = p
    · rcases h' with ⟨hr', hp'⟩; subst r'; subst p'; exact hlrMono ch' (by simpa [g'] using hge)
    · simpa [g', h'] using hge
  · intro u x r' k' ch' p' k0 m0 hx ha hnw
    rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
    · exact hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
    · exact False.elim (hnoGemmR r' k' ch' p' k0 m0 ha)
  · intro r' p' pc' hpc'
    by_cases h' : r' = r ∧ p' = p
    · rcases h' with ⟨hr', hp'⟩; subst r'; subst p'
      simp only [g', fC', Function.update_self, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hpc'
      subst hpc'; rw [hfn0]; exact ⟨haCont, (cutGuard_of_sameLocal' (hlocC (cta r p))).mp hgCont⟩
    · have hne : cta r' p' ≠ cta r p := fun heq => h' (cta_inj heq)
      simp only [g', fC', Function.update_of_ne hne] at hpc'
      obtain ⟨ha', hg'⟩ := hi.consGuardReady r' p' pc' hpc'
      exact ⟨ha', (cutGuard_of_sameLocal' (hlocC (cta r' p'))).mp hg'⟩
  · intro r' p' h' t' fn' hpc'
    by_cases h'' : r' = r ∧ p' = p
    · rcases h'' with ⟨hr', hp'⟩; subst r'; subst p'; simp [g', fC', Function.update_self] at hpc'
    · have hne : cta r' p' ≠ cta r p := fun heq => h'' (cta_inj heq)
      simp only [g', fC', Function.update_of_ne hne] at hpc'
      obtain ⟨ht0, pc0', g0', ha0', hfg0', hh0', hfn0', haC0', hgC0'⟩ := hi.consGuardWaiting r' p' h' t' fn' hpc'
      exact ⟨ht0, pc0', g0', ha0', hfg0', hh0', hfn0', haC0', (cutGuard_of_sameLocal' (hlocC (cta r' p'))).mp hgC0'⟩

private theorem uniScaledInv_step_cons_fire {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s : Config (UnifiedScaledPC twoChunks)} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    {r : Fin 2} {p : Fin P}
    {h : Emission} {t : List Emission} {fn : List (Option MemCell) → UnifiedScaledPC twoChunks}
    {final : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc (cta r p) = some (.waiting h t fn))
    (owned : ∀ x ∈ h :: t, x.actor.within (cta r p))
    (events : FireGroup (unifiedScaledLaunch P hP twoChunks persistent w) (cta r p)
      s.toMachine (h :: t) final vs) :
    ∃ g', UniScaledInv P hP twoChunks persistent w inp init
      { final with pc := Function.update s.pc (cta r p) (some (.ready (fn vs))) }
      g' := by
  have hpcC : ∃ fnC : List (Option MemCell) → ScaledPC twoChunks,
      g.fC.pc (cta r p) = some (.waiting h t fnC) ∧ fn = fun xs => .inr (fnC xs) := by
    have h0 := (hi.pcCons r p).symm.trans atPC
    cases hfc : g.fC.pc (cta r p) with
    | none => rw [hfc] at h0; cases h0
    | some cur =>
      cases cur with
      | ready _ => rw [hfc] at h0; simp [liftConsCur] at h0
      | waiting h' t' fnC =>
        rw [hfc] at h0; simp only [liftConsCur, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at h0
        rcases h0 with ⟨rfl, rfl, rfl⟩; exact ⟨fnC, rfl, rfl⟩
  rcases hpcC with ⟨fnC, hatC, rfl⟩
  obtain ⟨rfl, pc0, g0, _, _, _, hfn0, haCont, hgCont⟩ := hi.consGuardWaiting r p h t fnC hatC
  obtain ⟨mem', pend', v, hf, hfinEq, hvs⟩ := fireGroup_singleton' events
  have haccE : h.event.AccessibleBy (unifiedScaledLaunch P hP twoChunks persistent w).symm h.actor := by
    cases events with | cons hacc _ _ _ _ => exact hacc
  subst hvs; subst hfinEq
  obtain ⟨ch, hst⟩ := cStage_of_waiting (hi.cStageValid r p) ((hi.cPcEq r p).symm.trans hatC)
  have h01 := chunk_eq_zero_or_one' ch
  have hpcContEq : ∀ st' cpc',
      (∀ xs, fnC xs = cpc') →
      expectedCursor P twoChunks r p st' = some (.ready cpc') →
      Function.update g.fC.pc (cta r p) (some (.ready (fnC [v]))) =
        Function.update g.fC.pc (cta r p) (expectedCursor P twoChunks r p st') := by
    intro st' cpc' hfn hexp; rw [hfn, hexp]
  have hnoPF : ∀ e, ¬ PendingFence g.fC.toMachine e := fun e hpf => by
    rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> rw [hi.consPendingNil] at hold <;> cases hold
  have hnoIF : ∀ (e : Emission) k0 q0 m0, (k0, q0, m0) ∈ e.event.accesses → ¬ InFlight g.fC.trace q0 :=
    fun _ _ q0 _ _ => not_inFlight_of_clean (cons_no_initiate hi) q0
  have hstageValidSucc : ∀ k0, g.cStage r p = 16 * ch.val + k0 →
      (k0 = 1 ∨ k0 = 3 ∨ k0 = 5 ∨ (k0 = 7 ∧ p.val = 0) ∨ (k0 = 9 ∧ p.val = 0) ∨
        (k0 = 11 ∧ p.val = 0) ∨ k0 = 13 ∨ k0 = 15) →
      validStage twoChunks p (16 * ch.val + (k0 + 1)) := by
    intro k0 hstEq hk0
    have hchLt := ch.isLt
    rcases hi.cStageValid r p with ⟨hle, hnp⟩
    refine ⟨by cases twoChunks <;> (simp only [finalStage, chunkCount, ↓reduceIte, Bool.false_eq_true] at hle hchLt ⊢; omega),
            fun hp => ?_⟩
    rcases hk0 with rfl | rfl | rfl | ⟨rfl, hp0⟩ | ⟨rfl, hp0⟩ | ⟨rfl, hp0⟩ | rfl | rfl
    · have := (hnp hp).1; have := (hnp hp).2; exact ⟨by omega, by omega⟩
    · have := (hnp hp).1; have := (hnp hp).2; exact ⟨by omega, by omega⟩
    · have := (hnp hp).1; have := (hnp hp).2; exact ⟨by omega, by omega⟩
    · exact False.elim (hp hp0)
    · exact False.elim (hp hp0)
    · exact False.elim (hp hp0)
    · have := (hnp hp).1; have := (hnp hp).2; exact ⟨by omega, by omega⟩
    · have := (hnp hp).1; have := (hnp hp).2; exact ⟨by omega, by omega⟩
  have hexpReady : ∀ k0 cpc',
      ((k0 = 2 ∧ cpc' = .inChunk ch .localReduce) ∨
       (k0 = 4 ∧ cpc' = .inChunk ch .preWait) ∨
       (k0 = 6 ∧ cpc' = .inChunk ch .afterPre) ∨
       (k0 = 8 ∧ cpc' = .inChunk ch .poll0) ∨
       (k0 = 10 ∧ cpc' = .inChunk ch .poll1) ∨
       (k0 = 12 ∧ cpc' = .inChunk ch .postArrive) ∨
       (k0 = 14 ∧ cpc' = .inChunk ch .postWait) ∨
       (k0 = 16 ∧ cpc' = .inChunk ch .allreduce)) →
      expectedCursor P twoChunks r p (16 * ch.val + k0) = some (.ready cpc') := by
    intro k0 cpc' hk0
    rcases h01 with h0 | ⟨rfl, h1⟩
    · have hch : ch = ch0 twoChunks := Fin.ext h0; subst hch
      rcases hk0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        (simp [expectedCursor, ch0]; rfl)
    · have hch : ch = ch1 := Fin.ext h1; subst hch
      rcases hk0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        (simp [expectedCursor, ch1]; rfl)
  -- Common builder when fire does not touch any cell (`mem' = s.mem`, `fC'.mem = g.fC.mem`)
  -- and does not change topkDoneCell (true for all 7 non-storeTopk cases!)
  rcases hst with ⟨hstEq, rfl, _, hfnC⟩ | ⟨hstEq, rfl, _, hfnC⟩ | ⟨hstEq, rfl, _, hfnC⟩ |
      ⟨hstEq, hp0, rfl, _, hfnC⟩ | ⟨hstEq, hp0, rfl, _, hfnC⟩ | ⟨hstEq, hp0, rfl, _, hfnC⟩ |
      ⟨hstEq, rfl, _, hfnC⟩ | ⟨hstEq, rfl, _, hfnC⟩
  · -- Case 1: 16*ch+1 -> 16*ch+2: gWaitGemmS r ch (wait gemmDoneCell >= 1)
    cases hf with
    | wait _ _ _ _ _ old hread henb =>
      have hgd1 : s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1 ∧
          g.cntCount r ch = 2 ∧ 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch)) := by
        have hgd := hi.gemmDoneVal r ch
        by_cases hcond : g.cntCount r ch = 2 ∧ 6 ≤ g.pStage r ch (flipFin2 (g.firstK r ch))
        · rw [if_pos hcond] at hgd; exact ⟨hgd, hcond.1, hcond.2⟩
        · rw [if_neg hcond] at hgd
          simp [Machine.count?, hgd] at hread
          subst hread; simp [Cmp.holds] at henb
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((gWaitGemmS r ch.val).head.emission (cta r p)) g.fC.mem g.fC.pending (some (.of .nat 1)) :=
        Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hi.consGemmDoneConst r ch]) rfl
      let fC' : Config (ScaledPC twoChunks) :=
        { mem := g.fC.mem
          history := g.fC.history ++ [.issued (cta r p) ((gWaitGemmS r ch.val).head.emission (cta r p))]
          pending := g.fC.pending
          pc := Function.update g.fC.pc (cta r p) (some (.ready (fnC [some (.of .nat 1)]))) }
      have hstepC : step (scaledLaunch P hP twoChunks w) g.fC (.agent (cta r p)) fC' :=
        .fire hatC owned (FireGroup.cons haccE (hnoIF _) (hnoPF _) hfC (FireGroup.nil _))
      have htrC : fC'.trace = g.fC.trace ++ [(((gWaitGemmS r ch.val).head.emission (cta r p)).actor, ((gWaitGemmS r ch.val).head.emission (cta r p)).event)] := by
        simp [fC', Machine.trace, List.filterMap_append, Occurrence.event?]
      have hclean := isConsOccClean_waitGemm (twoChunks := twoChunks) r p ch
      let g' : UniScaledGhost P twoChunks :=
        { g with
          schedC := g.schedC ++ [.agent (cta r p)]
          fC := fC'
          cmap := fun j => if j = g.fC.history.length then s.history.length else g.cmap j
          cStage := fun r' p' => if r' = r ∧ p' = p then 16 * ch.val + 2 else g.cStage r' p'
          cWaited := fun r' p' ch' => if r' = r ∧ p' = p ∧ ch' = ch then Bool.true else g.cWaited r' p' ch'
          cWaitGemm := fun r' p' ch' =>
            if r' = r ∧ p' = p ∧ ch' = ch then
              if g.cWaited r p ch then g.cWaitGemm r p ch else s.history.length
            else g.cWaitGemm r' p' ch' }
      have harrEq : arrCount (16 * ch.val + 2) = arrCount (g.cStage r p) := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine ⟨g', ?_⟩
      constructor
      · exact hi.pendingNil
      · exact hi.consPendingNil
      · exact run_snoc hi.runC hstepC
      · intro b hb; by_cases hba : b = cta r p
        · exact Or.inr ⟨r, p, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hi.pcDom b hb
      · intro r' ch' k'; simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]; exact hi.pcProd r' ch' k'
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨rfl, rfl⟩; simp [g', fC', Function.update_self, hfnC, liftConsCur]
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', fC', Function.update_of_ne hne]; exact hi.pcCons r' p'
      · exact hi.prodView
      · exact hi.consLocal
      · exact hi.consGemmDoneConst
      · exact hi.consGemmConst
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; exact hstageValidSucc 1 hstEq (Or.inl rfl)
        · simp only [g', h, ↓reduceIte]; exact hi.cStageValid r' p'
      · intro r' p'; by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', fC', and_self, ↓reduceIte, Function.update_self, hfnC]
          exact (hexpReady 2 _ (Or.inl ⟨rfl, rfl⟩)).symm
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', fC', h, ↓reduceIte, Function.update_of_ne hne]; exact hi.cPcEq r' p'
      · intro r'
        rw [htrC, counter_value_append_one, hi.cGridCounter r']
        simp only [gWaitGemmS, SiteEvent.emission, Event.bump?]
        apply finRange_sum_congr; intro p'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; exact harrEq.symm
        · simp [g', h]
      · intro r' p' ch' hge; apply hi.cReduceVal r' p' ch'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hge; omega
        · simpa [g', h] using hge
      · intro r' ch'; rw [hi.cTopkVal r' ch']
        by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨hr', hp0⟩; subst r'; subst hp0; simp only [g', and_self, ↓reduceIte]
          have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 2) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
          simp [hiff]
        · simp [g', h]
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' src ch' hge
        have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [g', and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
          · simpa [g', h] using hge
        have hold := hi.cPollMono r' src ch' hgeOld
        by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
        · rcases h with ⟨rfl, hp0⟩; subst hp0; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · intro r' ch' ⟨q, hq⟩ q'
        have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
          by_cases h : r' = r ∧ q = p
          · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte] at hq; omega
          · simpa [g', h] using hq
        have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
        by_cases h : r' = r ∧ q' = p
        · rcases h with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; omega
        · simpa [g', h] using hold
      · exact hi.cntBound
      · exact hi.cntInv
      · exact hi.cntCellVal
      · exact hi.gemmDoneVal
      · exact hi.gemmCellVal
      · exact hi.cellAgreeOther
      · intro i j hij hj; simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
        by_cases hjEq : j = g.fC.history.length
        · subst hjEq; simp only [Nat.ne_of_lt hij, ↓reduceIte]; exact hi.cmapBound i hij
        · have hiNe : i ≠ g.fC.history.length := by omega
          simp only [hiNe, hjEq, ↓reduceIte]; exact hi.cmapMono i j hij (by omega)
      · intro j hj; simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
        by_cases hjEq : j = g.fC.history.length
        · subst hjEq; simp
        · simp only [hjEq, ↓reduceIte]; exact Nat.lt_trans (hi.cmapBound j (by omega)) (by simp)
      · intro j hj; simp only [g', fC', List.length_append, List.length_singleton] at hj ⊢
        by_cases hjEq : j = g.fC.history.length
        · subst hjEq; simp [list_getElem?_snoc_self]
        · have hjLt : j < g.fC.history.length := by omega
          simp only [hjEq, ↓reduceIte, list_getElem?_snoc_lt (hi.cmapBound j hjLt), list_getElem?_snoc_lt hjLt]
          exact hi.cmapEq j hjLt
      · intro u x hx
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · rcases hi.histPart u x hprev with ⟨j, hj, rfl, hc⟩ | hp
          · exact Or.inl ⟨j, by simp [g', fC']; omega, by simp [g', Nat.ne_of_lt hj], hc⟩
          · exact Or.inr hp
        · exact Or.inl ⟨g.fC.history.length, by simp [g', fC'], by simp [g'], hclean⟩
      · intro j x hx
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.consHistClean j x hprev
        · exact hclean
      · intro r' ch' k' h1; obtain ⟨hlt, heq⟩ := hi.storeWit r' ch' k' h1
        exact ⟨by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' k' h2; obtain ⟨h1, hlt, heq⟩ := hi.cntWit r' ch' k' h2
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · exact hi.cntOrder
      · intro r' ch' hc2 h6; obtain ⟨h1, hlt, heq⟩ := hi.barWit r' ch' hc2 h6
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' ch' hc2 h7; obtain ⟨h1, hlt, heq⟩ := hi.resetWit r' ch' hc2 h7
        exact ⟨h1, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro u x r' ch' k' m hx ha
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.cntAccessOnly u x r' ch' k' m hprev ha
        · exact False.elim (hclean.2.1 _ _ _ ha r' ch' rfl)
      · intro u x r' ch' k' m hx ha hw'
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.gemmDoneWriteOnly u x r' ch' k' m hprev ha hw'
        · exact False.elim (hclean.2.2.1 _ _ _ ha hw' r' ch' rfl)
      · intro u x r' k' ch' p' k0 m0 hx ha hw'
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · exact hi.gemmWriteOnly u x r' k' ch' p' k0 m0 hprev ha hw'
        · exact False.elim (hclean.2.2.2.1 _ _ _ ha hw' r' k' (colOf P twoChunks ch' p') rfl)
      · intro r' p' ch' hw
        by_cases h : r' = r ∧ p' = p ∧ ch' = ch
        · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'
          cases hcw : g.cWaited r p ch
          · obtain ⟨_, hbarLt, _⟩ := hi.barWit r ch hgd1.2.1 hgd1.2.2
            simp only [g', and_self, hcw, ↓reduceIte, Bool.false_eq_true, List.length_append, List.length_singleton, Nat.lt_add_one, true_and]
            exact ⟨hgd1.2.1, hgd1.2.2, hbarLt, list_getElem?_snoc_self ..⟩
          · obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r p ch hcw
            simp only [g', and_self, hcw, ↓reduceIte]
            exact ⟨hc2, h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
        · simp only [g', h, ↓reduceIte] at hw ⊢
          obtain ⟨hc2, h6, hbar, hlt, heq⟩ := hi.consWaitWit r' p' ch' hw
          exact ⟨hc2, h6, hbar, by simp [g']; omega, by rw [list_getElem?_snoc_lt hlt]; exact heq⟩
      · intro r' p' ch' hge
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', and_self, ↓reduceIte] at hge
          by_cases hch : ch' = ch
          · subst hch; simp [g']
          · have hchNe : ch'.val ≠ ch.val := fun hv => hch (Fin.ext hv)
            have hgeOld : 16 * ch'.val + 2 ≤ g.cStage r p := by omega
            simp only [g', true_and, hch, ↓reduceIte]; exact hi.consLocalReduceReady r p ch' hgeOld
        · have hne3 : ¬ (r' = r ∧ p' = p ∧ ch' = ch) := fun ⟨h1, h2, _⟩ => h ⟨h1, h2⟩
          simp only [g', h, hne3, ↓reduceIte] at hge ⊢; exact hi.consLocalReduceReady r' p' ch' hge
      · intro u x r' k' ch' p' k0 m0 hx ha hnw
        rcases list_getElem?_snoc_cases hx with ⟨hlt, hprev⟩ | ⟨rfl, rfl⟩
        · obtain ⟨hw0, hlt0, how0⟩ := hi.consGemmReadOrdered u x r' k' ch' p' k0 m0 hprev ha hnw
          by_cases h : r' = r ∧ p' = p ∧ ch' = ch
          · rcases h with ⟨hr', hp', hch'⟩; subst r'; subst p'; subst ch'; simp [g', hw0, hlt0, how0]
          · simp only [g', h, ↓reduceIte]; exact ⟨hw0, hlt0, how0⟩
        · simp [Occurrence.access, Event.accesses, gWaitGemmS, SiteEvent.emission, gemmDoneCell, gemmCell] at ha
      · intro r' p' pc' hpc'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'
          simp only [g', fC', Function.update_self, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hpc'
          subst hpc'; rw [hfn0]; exact ⟨haCont, hgCont⟩
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', fC', Function.update_of_ne hne] at hpc'; exact hi.consGuardReady r' p' pc' hpc'
      · intro r' p' h' t' fn' hpc'
        by_cases h : r' = r ∧ p' = p
        · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp [g', fC', Function.update_self] at hpc'
        · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
          simp only [g', fC', Function.update_of_ne hne] at hpc'; exact hi.consGuardWaiting r' p' h' t' fn' hpc'
  · -- Case 2: 16*ch+3 -> 16*ch+4: gBumpGrid r
    cases hf with
    | bump _ _ old hread =>
      have hcntEq := counter_value_eq_of_cmap hi r
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p)) g.fC.mem g.fC.pending none :=
        Fire.bump _ _ (Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace (RepairedSourceConsumer.gridBar r))
          (fun _ => rfl)
      have hclean := isConsOccClean_bumpGrid (twoChunks := twoChunks) r p
      have harrInc : arrCount (16 * ch.val + 4) = arrCount (g.cStage r p) + 1 := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 4) _ none g.fC.mem hfC hclean
        rfl (hstageValidSucc 3 hstEq (Or.inr (Or.inl rfl)))
        (by rw [hfnC]; exact hexpReady 4 _ (Or.inr (Or.inl ⟨rfl, rfl⟩)))
        (fun a => rfl) (fun a => rfl)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) hi.cellAgreeOther
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, Event.bump?]
          by_cases hr' : r' = r
          · subst r'
            simp only [↓reduceIte, SignalOp.apply]
            have hupd := finRange_sum_update_add (fun p' => arrCount (g.cStage r p')) p 1
            rw [← hupd]; apply finRange_sum_congr; intro p'
            by_cases hp' : p' = p
            · subst p'; simp [Function.update_self, harrInc]
            · simp [Function.update_of_ne hp', hp']
          · rw [if_neg (gridBar_ne (Ne.symm hr'))]
            apply finRange_sum_congr; intro p'; simp [hr'])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          rw [hi.cTopkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte]
            have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 4) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
            simp [hiff]
          · simp [h])
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' src ch' hge => by
          have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [h] using hge
          have hold := hi.cPollMono r' src ch' hgeOld
          by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hsrc, hp0'⟩; subst src; subst hp0'; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, Bump.accesses, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha)
        rfl rfl haccE
  · -- Case 3: 16*ch+5 -> 16*ch+6: gWaitGrid r ((2*ch+1)*P)
    cases hf with
    | wait _ _ _ _ _ old hread henb =>
      have hcntEq := counter_value_eq_of_cmap hi r
      have holdEq : old = Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace (RepairedSourceConsumer.gridBar r) := by
        rw [← hcntEq]
        fin_cases r <;> simp [Machine.count?, RepairedSourceConsumer.gridBar] at hread ⊢ <;> exact hread.symm
      have hgeP : (2 * ch.val + 1) * P ≤ ((List.finRange P).map (fun q => arrCount (g.cStage r q))).sum := by
        rw [← hi.cGridCounter r, ← holdEq]; exact henb
      have hallArrClean : ∀ q : Fin P, 16 * ch.val + 4 ≤ g.cStage r q := by
        by_cases hex : ∃ q' : Fin P, 16 * ch.val + 6 ≤ g.cStage r q'
        · exact hi.cPhase1Mono r ch hex
        · push_neg at hex
          intro q
          have hle : ∀ q' ∈ List.finRange P, arrCount (g.cStage r q') ≤ 2 * ch.val + 1 :=
            fun q' _ => (arrCount_le_of_le (g.cStage r q') ch.val).1 (by have := hex q'; omega)
          have hall := all_eq_of_list_sum_ge_mul (List.finRange P) (fun q' => arrCount (g.cStage r q')) (2 * ch.val + 1) hle
            (by simpa [List.length_finRange] using hgeP) q (List.mem_finRange q)
          exact (arrCount_ge_iff _ ch).1.mp (Nat.le_of_eq hall.symm)
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((RepairedSourceConsumer.gWaitGrid r ((2 * ch.val + 1) * P)).head.emission (cta r p)) g.fC.mem g.fC.pending none :=
        Fire.wait _ _ _ _ _ old (by fin_cases r <;> simp [Machine.count?, RepairedSourceConsumer.gridBar, holdEq]) henb
      have hclean := isConsOccClean_waitGrid (twoChunks := twoChunks) r p ((2 * ch.val + 1) * P)
      have harrEq : arrCount (16 * ch.val + 6) = arrCount (g.cStage r p) := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 6) _ none g.fC.mem hfC hclean
        rfl (hstageValidSucc 5 hstEq (Or.inr (Or.inr (Or.inl rfl))))
        (by rw [hfnC]; exact hexpReady 6 _ (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))
        (fun a => rfl) (fun a => rfl)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) hi.cellAgreeOther
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, Event.bump?]
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact harrEq.symm
          · simp [h])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          rw [hi.cTopkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte]
            have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 6) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
            simp [hiff]
          · simp [h])
        (fun r' ch' ⟨q, hq⟩ q' => by
          by_cases hrc : r' = r ∧ ch' = ch
          · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
            have hq' := hallArrClean q'
            by_cases hp' : q' = p
            · subst hp'; simp only [and_self, ↓reduceIte]; omega
            · simp [hp', hq']
          · have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
              by_cases h : r' = r ∧ q = p
              · rcases h with ⟨rfl, rfl⟩
                have hchNe : ch'.val ≠ ch.val := fun hv => hrc ⟨rfl, Fin.ext hv⟩
                simp only [and_self, ↓reduceIte] at hq; omega
              · simpa [h] using hq
            have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
            by_cases h : r' = r ∧ q' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
            · simpa [h] using hold)
        (fun r' src ch' hge => by
          have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [h] using hge
          have hold := hi.cPollMono r' src ch' hgeOld
          by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hsrc, hp0'⟩; subst src; subst hp0'; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha)
        rfl rfl haccE
  · -- Case 4: 16*ch+7 -> 16*ch+8: gStoreTopkS r ch (writes topkDoneCell r ch := .of .nat 1)
    cases hf with
    | store _ _ _ _ =>
      dsimp only [unifiedScaledLaunch]
      have hpEq0 : p = ⟨0, hP⟩ := Fin.ext hp0
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((gStoreTopkS r ch.val).head.emission (cta r p)) (w.put g.fC.mem (topkDoneCell r.val ch.val) (.of .nat 1)) g.fC.pending none :=
        Fire.store _ _ _ _
      have hclean := isConsOccClean_storeTopk (twoChunks := twoChunks) r p ch
      have harrEq : arrCount (16 * ch.val + 8) = arrCount (g.cStage r p) := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 8) _ none (w.put g.fC.mem (topkDoneCell r.val ch.val) (.of .nat 1)) hfC hclean
        rfl (hstageValidSucc 7 hstEq (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, hp0⟩)))))
        (by rw [hfnC]; exact hexpReady 8 _ (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩)))))
        (fun a => w.local_frame s.mem _ _ a) (fun a => w.local_frame g.fC.mem _ _ a)
        (fun r' ch' => w.read_other s.mem _ _ _ (by simp [topkDoneCell, cntCell]))
        (fun r' ch' => w.read_other s.mem _ _ _ (by simp [topkDoneCell, gemmDoneCell]))
        (fun r' k' c' => w.read_other s.mem _ _ _ (by simp [topkDoneCell, gemmCell]))
        (fun r' ch' => w.read_other g.fC.mem _ _ _ (by simp [topkDoneCell, gemmDoneCell]))
        (fun r' k' c' => w.read_other g.fC.mem _ _ _ (by simp [topkDoneCell, gemmCell]))
        (fun r' off => w.read_other g.fC.mem _ _ _ (by simp [topkDoneCell, reduceCell]))
        (fun q h1 h2 h3 => by
          by_cases hq : q = topkDoneCell r.val ch.val
          · subst hq; rw [w.read_same, w.read_same]
          · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq]; exact hi.cellAgreeOther q h1 h2 h3)
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [gStoreTopkS, SiteEvent.emission, Event.bump?]
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨hr', hp'⟩; subst r'; subst p'; simp only [and_self, ↓reduceIte]; exact harrEq.symm
          · simp [h])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          by_cases hrc : r' = r ∧ ch' = ch
          · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
            rw [w.read_same]; simp [hpEq0]
          · have hneCell : topkDoneCell r'.val ch'.val ≠ topkDoneCell r.val ch.val := by
              intro heq; unfold topkDoneCell at heq; injection heq with hsp _ hoff
              exact hrc ⟨Fin.ext (by injection hsp), Fin.ext hoff⟩
            rw [w.read_other _ _ _ _ hneCell, hi.cTopkVal r' ch']
            by_cases hr' : r' = r
            · subst r'
              have hchNe : ch'.val ≠ ch.val := fun hv => hrc ⟨rfl, Fin.ext hv⟩
              simp only [hpEq0, and_self, ↓reduceIte]
              have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 8) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by
                rw [hpEq0] at hstEq; omega
              simp [hiff]
            · simp [hr'])
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' src ch' hge => by
          have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst r'; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [h] using hge
          have hold := hi.cPollMono r' src ch' hgeOld
          by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst src; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by simp [Occurrence.access, Event.accesses, gStoreTopkS, SiteEvent.emission, topkDoneCell, gemmCell] at ha)
        rfl rfl haccE
  · -- Case 5: 16*ch+9 -> 16*ch+10: gPollTopkS 0 ch
    cases hf with
    | wait _ _ _ _ _ old hread henb =>
      have hpEq0 : p = ⟨0, hP⟩ := Fin.ext hp0
      have htopkEq : s.mem.cell (topkDoneCell 0 ch.val) = g.fC.mem.cell (topkDoneCell 0 ch.val) :=
        hi.cellAgreeOther _ (fun _ _ h => by simp [topkDoneCell, cntCell] at h)
          (fun _ _ h => by simp [topkDoneCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [topkDoneCell, gemmCell] at h)
      have hsrc8 : 16 * ch.val + 8 ≤ g.cStage 0 ⟨0, hP⟩ := by
        have htv := hi.cTopkVal 0 ch
        by_contra hlt
        rw [if_neg hlt] at htv
        have hread' : s.toMachine.count? (unifiedScaledLaunch P hP twoChunks persistent w).initialCount (.word (topkDoneCell (0 : Fin 2).val ch.val)) = some 0 := by
          simp only [Fin.val_zero] at htv ⊢; simp [Machine.count?, htopkEq.trans htv]
        rw [hread'] at hread; cases hread; simp [Cmp.holds] at henb
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((gPollTopkS 0 ch.val).head.emission (cta r p)) g.fC.mem g.fC.pending (some (.of .nat old)) :=
        Fire.wait _ _ _ _ _ old (by simp [Machine.count?, ← htopkEq]; exact hread) henb
      have hclean := isConsOccClean_pollTopk (twoChunks := twoChunks) r 0 p ch
      have harrEq : arrCount (16 * ch.val + 10) = arrCount (g.cStage r p) := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 10) _ (some (.of .nat old)) g.fC.mem hfC hclean
        rfl (hstageValidSucc 9 hstEq (Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, hp0⟩)))))))
        (by rw [hfnC]; exact hexpReady 10 _ (Or.inr (Or.inr (id (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩)))))))
        (fun a => rfl) (fun a => rfl)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) hi.cellAgreeOther
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [gPollTopkS, SiteEvent.emission, Event.bump?]
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact harrEq.symm
          · simp [h])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          rw [hi.cTopkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte]
            have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 10) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
            simp [hiff]
          · simp [h])
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' src ch' hge => by
          by_cases hcase : r' = r ∧ ch' = ch ∧ src = 0
          · rcases hcase with ⟨hr', hch', hsrc⟩; subst r'; subst ch'; subst src
            by_cases hr0 : (0 : Fin 2) = r
            · subst hr0; simp [hpEq0]
            · simp [hr0, hsrc8]
          · have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
              by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
              · rcases h with ⟨hr', hp0'⟩; subst r'; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte] at hge
                fin_cases src
                · simp only [Fin.zero_eta, Fin.isValue, Fin.val_zero, ↓reduceIte] at hge ⊢
                  have hchNe : ch'.val ≠ ch.val := fun hv => hcase ⟨rfl, Fin.ext hv, rfl⟩
                  omega
                · simp only [Fin.mk_one, Fin.isValue, Fin.val_one, one_ne_zero, ↓reduceIte] at hge ⊢; omega
              · simpa [h] using hge
            have hold := hi.cPollMono r' src ch' hgeOld
            by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst src; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte]; omega
            · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by simp [Occurrence.access, Event.accesses, gPollTopkS, SiteEvent.emission, topkDoneCell, gemmCell] at ha)
        rfl rfl haccE
  · -- Case 6: 16*ch+11 -> 16*ch+12: gPollTopkS 1 ch
    cases hf with
    | wait _ _ _ _ _ old hread henb =>
      have hpEq0 : p = ⟨0, hP⟩ := Fin.ext hp0
      have htopkEq : s.mem.cell (topkDoneCell 1 ch.val) = g.fC.mem.cell (topkDoneCell 1 ch.val) :=
        hi.cellAgreeOther _ (fun _ _ h => by simp [topkDoneCell, cntCell] at h)
          (fun _ _ h => by simp [topkDoneCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [topkDoneCell, gemmCell] at h)
      have hsrc8 : 16 * ch.val + 8 ≤ g.cStage 1 ⟨0, hP⟩ := by
        have htv := hi.cTopkVal 1 ch
        by_contra hlt
        rw [if_neg hlt] at htv
        have hread' : s.toMachine.count? (unifiedScaledLaunch P hP twoChunks persistent w).initialCount (.word (topkDoneCell (1 : Fin 2).val ch.val)) = some 0 := by
          simp only [Fin.val_one] at htv ⊢; simp [Machine.count?, htopkEq.trans htv]
        rw [hread'] at hread; cases hread; simp [Cmp.holds] at henb
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((gPollTopkS 1 ch.val).head.emission (cta r p)) g.fC.mem g.fC.pending (some (.of .nat old)) :=
        Fire.wait _ _ _ _ _ old (by simp [Machine.count?, ← htopkEq]; exact hread) henb
      have hclean := isConsOccClean_pollTopk (twoChunks := twoChunks) r 1 p ch
      have harrEq : arrCount (16 * ch.val + 12) = arrCount (g.cStage r p) := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 12) _ (some (.of .nat old)) g.fC.mem hfC hclean
        rfl (hstageValidSucc 11 hstEq (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, hp0⟩)))))))
        (by rw [hfnC]; exact hexpReady 12 _ (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩)))))))
        (fun a => rfl) (fun a => rfl)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) hi.cellAgreeOther
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [gPollTopkS, SiteEvent.emission, Event.bump?]
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact harrEq.symm
          · simp [h])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          rw [hi.cTopkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte]
            have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 12) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
            simp [hiff]
          · simp [h])
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' src ch' hge => by
          by_cases hcase : r' = r ∧ ch' = ch ∧ src = 1
          · rcases hcase with ⟨hr', hch', hsrc⟩; subst r'; subst ch'; subst src
            by_cases hr1 : (1 : Fin 2) = r
            · subst hr1; simp [hpEq0]
            · simp [hr1, hsrc8]
          · have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
              by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
              · rcases h with ⟨hr', hp0'⟩; subst r'; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte] at hge
                fin_cases src
                · simp only [Fin.zero_eta, Fin.isValue, Fin.val_zero, ↓reduceIte] at hge ⊢; omega
                · simp only [Fin.mk_one, Fin.isValue, Fin.val_one, one_ne_zero, ↓reduceIte] at hge ⊢
                  have hchNe : ch'.val ≠ ch.val := fun hv => hcase ⟨rfl, Fin.ext hv, rfl⟩
                  omega
              · simpa [h] using hge
            have hold := hi.cPollMono r' src ch' hgeOld
            by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst src; rw [hpEq0] at hstEq; simp only [hpEq0, and_self, ↓reduceIte]; omega
            · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by simp [Occurrence.access, Event.accesses, gPollTopkS, SiteEvent.emission, topkDoneCell, gemmCell] at ha)
        rfl rfl haccE
  · -- Case 7: 16*ch+13 -> 16*ch+14: gBumpGrid r
    cases hf with
    | bump _ _ old hread =>
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((RepairedSourceConsumer.gBumpGrid r).head.emission (cta r p)) g.fC.mem g.fC.pending none :=
        Fire.bump _ _ (Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace (RepairedSourceConsumer.gridBar r))
          (fun _ => rfl)
      have hclean := isConsOccClean_bumpGrid (twoChunks := twoChunks) r p
      have harrInc : arrCount (16 * ch.val + 14) = arrCount (g.cStage r p) + 1 := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 14) _ none g.fC.mem hfC hclean
        rfl (hstageValidSucc 13 hstEq (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))))
        (by rw [hfnC]; exact hexpReady 14 _ (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))))))
        (fun a => rfl) (fun a => rfl)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) hi.cellAgreeOther
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [RepairedSourceConsumer.gBumpGrid, SiteEvent.emission, Event.bump?]
          by_cases hr' : r' = r
          · subst r'
            simp only [↓reduceIte, SignalOp.apply]
            have hupd := finRange_sum_update_add (fun p' => arrCount (g.cStage r p')) p 1
            rw [← hupd]; apply finRange_sum_congr; intro p'
            by_cases hp' : p' = p
            · subst p'; simp [Function.update_self, harrInc]
            · simp [Function.update_of_ne hp', hp']
          · rw [if_neg (gridBar_ne (Ne.symm hr'))]
            apply finRange_sum_congr; intro p'; simp [hr'])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          rw [hi.cTopkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte]
            have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 14) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
            simp [hiff]
          · simp [h])
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' src ch' hge => by
          have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [h] using hge
          have hold := hi.cPollMono r' src ch' hgeOld
          by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hsrc, hp0'⟩; subst src; subst hp0'; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, Bump.accesses, RepairedSourceConsumer.gBumpGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha)
        rfl rfl haccE
  · -- Case 8: 16*ch+15 -> 16*ch+16: gWaitGrid r ((2*ch+2)*P)
    cases hf with
    | wait _ _ _ _ _ old hread henb =>
      have hcntEq := counter_value_eq_of_cmap hi r
      have holdEq : old = Counter.value (scaledLaunch P hP twoChunks w).initialCount g.fC.trace (RepairedSourceConsumer.gridBar r) := by
        rw [← hcntEq]
        fin_cases r <;> simp [Machine.count?, RepairedSourceConsumer.gridBar] at hread ⊢ <;> exact hread.symm
      have hgeP : (2 * ch.val + 2) * P ≤ ((List.finRange P).map (fun q => arrCount (g.cStage r q))).sum := by
        rw [← hi.cGridCounter r, ← holdEq]; exact henb
      have hallArrClean : ∀ q : Fin P, 16 * ch.val + 14 ≤ g.cStage r q := by
        by_cases hex : ∃ q' : Fin P, 16 * ch.val + 16 ≤ g.cStage r q'
        · exact hi.cPhase2Mono r ch hex
        · push_neg at hex
          intro q
          have hle : ∀ q' ∈ List.finRange P, arrCount (g.cStage r q') ≤ 2 * ch.val + 2 :=
            fun q' _ => (arrCount_le_of_le (g.cStage r q') ch.val).2 (by have := hex q'; omega)
          have hall := all_eq_of_list_sum_ge_mul (List.finRange P) (fun q' => arrCount (g.cStage r q')) (2 * ch.val + 2) hle
            (by simpa [List.length_finRange] using hgeP) q (List.mem_finRange q)
          exact (arrCount_ge_iff _ ch).2.mp (Nat.le_of_eq hall.symm)
      have hfC : Fire (scaledLaunch P hP twoChunks w) g.fC.toMachine
          ((RepairedSourceConsumer.gWaitGrid r ((2 * ch.val + 2) * P)).head.emission (cta r p)) g.fC.mem g.fC.pending none :=
        Fire.wait _ _ _ _ _ old (by fin_cases r <;> simp [Machine.count?, RepairedSourceConsumer.gridBar, holdEq]) henb
      have hclean := isConsOccClean_waitGrid (twoChunks := twoChunks) r p ((2 * ch.val + 2) * P)
      have harrEq : arrCount (16 * ch.val + 16) = arrCount (g.cStage r p) := by
        rw [hstEq]; rcases h01 with h0 | ⟨_, h1⟩
        · simp [h0, arrCount]
        · simp [h1, arrCount]
      refine uniScaledInv_step_cons_fire_common hi hatC owned haCont hgCont hfn0 (16 * ch.val + 16) _ none g.fC.mem hfC hclean
        rfl (hstageValidSucc 15 hstEq (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))))
        (by rw [hfnC]; exact hexpReady 16 _ (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))))))))
        (fun a => rfl) (fun a => rfl)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) hi.cellAgreeOther
        (fun r' => by
          rw [counter_value_append_one, hi.cGridCounter r']
          simp only [RepairedSourceConsumer.gWaitGrid, SiteEvent.emission, Event.bump?]
          apply finRange_sum_congr; intro p'
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact harrEq.symm
          · simp [h])
        (fun ch' hge => by omega) (fun ch' hge => by omega)
        (fun r' ch' => by
          rw [hi.cTopkVal r' ch']
          by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte]
            have hiff : (16 * ch'.val + 8 ≤ 16 * ch.val + 16) ↔ (16 * ch'.val + 8 ≤ g.cStage r ⟨0, hP⟩) := by omega
            simp [hiff]
          · simp [h])
        (fun r' ch' ⟨q, hq⟩ q' => by
          have hqOld : 16 * ch'.val + 6 ≤ g.cStage r' q := by
            by_cases h : r' = r ∧ q = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at hq; omega
            · simpa [h] using hq
          have hold := hi.cPhase1Mono r' ch' ⟨q, hqOld⟩ q'
          by_cases h : r' = r ∧ q' = p
          · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' src ch' hge => by
          have hgeOld : (if src.val = 0 then 16 * ch'.val + 10 else 16 * ch'.val + 12) ≤ g.cStage r' ⟨0, hP⟩ := by
            by_cases h : r' = r ∧ (⟨0, hP⟩ : Fin P) = p
            · rcases h with ⟨hr', hp0'⟩; subst r'; subst hp0'; simp only [and_self, ↓reduceIte] at hge; split_ifs at hge ⊢ <;> omega
            · simpa [h] using hge
          have hold := hi.cPollMono r' src ch' hgeOld
          by_cases h : src = r ∧ (⟨0, hP⟩ : Fin P) = p
          · rcases h with ⟨hsrc, hp0'⟩; subst src; subst hp0'; simp only [and_self, ↓reduceIte]; omega
          · simpa [h] using hold)
        (fun r' ch' ⟨q, hq⟩ q' => by
          by_cases hrc : r' = r ∧ ch' = ch
          · rcases hrc with ⟨hr', hch'⟩; subst r'; subst ch'
            have hq' := hallArrClean q'
            by_cases hp' : q' = p
            · subst hp'; simp only [and_self, ↓reduceIte]; omega
            · simp [hp', hq']
          · have hqOld : 16 * ch'.val + 16 ≤ g.cStage r' q := by
              by_cases h : r' = r ∧ q = p
              · rcases h with ⟨rfl, rfl⟩
                have hchNe : ch'.val ≠ ch.val := fun hv => hrc ⟨rfl, Fin.ext hv⟩
                simp only [and_self, ↓reduceIte] at hq; omega
              · simpa [h] using hq
            have hold := hi.cPhase2Mono r' ch' ⟨q, hqOld⟩ q'
            by_cases h : r' = r ∧ q' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
            · simpa [h] using hold)
        (fun _ _ _ _ _ _ ha => by fin_cases r <;> simp [Occurrence.access, Event.accesses, RepairedSourceConsumer.gWaitGrid, RepairedSourceConsumer.gridBar, SiteEvent.emission] at ha)
        rfl rfl haccE

theorem uniScaledInv_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {inp : Inputs P twoChunks} {init : DistState}
    {s u : Config (UnifiedScaledPC twoChunks)} {chC : Choice} {g : UniScaledGhost P twoChunks}
    (hi : UniScaledInv P hP twoChunks persistent w inp init s g)
    (st : step (unifiedScaledLaunch P hP twoChunks persistent w) s chC u) :
    ∃ g', UniScaledInv P hP twoChunks persistent w inp init u g' := by
  cases st with
  | @deliver _ _ _ _ _ outstanding => rw [hi.pendingNil] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ access success =>
    subst hcode
    rcases hi.pcDom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · exact uniScaledInv_step_prod_segment hi atPC success
    · exact uniScaledInv_step_cons_segment hi atPC access success
  | @fire a h t fn final vs atPC owned events =>
    rcases hi.pcDom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · exact uniScaledInv_step_prod_fire hi atPC events
    · exact uniScaledInv_step_cons_fire hi atPC owned events

theorem uniScaledInv_of_run {P : Nat} (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {cs : Schedule} {s : Config (UnifiedScaledPC twoChunks)}
    (hr : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) cs s) :
    ∃ g, UniScaledInv P hP twoChunks persistent w inp init s g := by
  suffices h : ∀ s0 cs s, Run (unifiedScaledLaunch P hP twoChunks persistent w) s0 cs s →
      (∃ g0, UniScaledInv P hP twoChunks persistent w inp init s0 g0) →
      ∃ g, UniScaledInv P hP twoChunks persistent w inp init s g from
    h _ cs s hr ⟨initUniScaledGhost P hP twoChunks w inp init, uniScaledInv_init hP twoChunks persistent w hv⟩
  intro s0 cs s hr
  induction hr with
  | nil _ => exact id
  | cons st _ ih =>
    rintro ⟨g0, hg0⟩
    exact ih (uniScaledInv_step hg0 st)

/-! ### Section 5: Public reachable guard export for raw `agentProgram` transfer -/

private theorem step_preserves_numRanks {P : Nat} {hP : 0 < P} {twoChunks : Bool}
    {persistent : Bool} {w : CellWrites}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {s u : Config (UnifiedScaledPC twoChunks)} {chC : Choice}
    (hpend : s.pending = [])
    (hdom : ∀ a, (s.pc a).isSome →
      (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
      (∃ (r : Fin 2) (p : Fin P), a = cta r p))
    (st : step (unifiedScaledLaunch P hP twoChunks persistent w) s chC u) :
    u.mem.numRanks = s.mem.numRanks := by
  cases st with
  | @deliver _ _ _ _ _ outstanding => rw [hpend] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · cases pc with
      | inl ppc =>
        rw [unifiedScaledLaunch_program_prod] at success
        exact (prod_segment_preserves_guard P persistent r ch k ppc success).2.2.2
      | inr _ => rw [unifiedScaledLaunch_program_prod] at success; simp [liftProd] at success
    · cases pc with
      | inl _ => rw [unifiedScaledLaunch_program_cta] at success; simp [liftCons] at success
      | inr cpc =>
        rw [unifiedScaledLaunch_program_cta] at success
        exact (scaled_segment_preserves_guard (hP := hP) (w := w) success).2.2.2.2
  | @fire a h t fn final vs atPC _ events =>
    have hfg : ∀ m0 xs m1 vals, FireGroup (unifiedScaledLaunch P hP twoChunks persistent w) a m0 xs m1 vals →
        m1.mem.numRanks = m0.mem.numRanks := by
      intro m0 xs m1 vals fg
      induction fg with
      | nil _ => rfl
      | cons _ _ _ f _ ih =>
        rw [ih]
        cases f with
        | load | fence | wait | initiate => rfl
        | store => exact hw ..
        | update => exact hw ..
        | discardAdd => exact hw ..
        | bump _ b old _ =>
          cases b with
          | mk c op amt mode =>
            cases c with
            | word p => exact hw ..
            | phase _ _ | rendezvous _ | delivered _ => rfl
    exact hfg _ _ _ _ events

/-- Public reachable guard invariant on `unifiedScaledLaunch P hP twoChunks persistent w`,
exporting every precondition needed by lockstep raw `agentProgram` transfer in
`UnifiedScaledRawTransfer.lean`. -/
theorem unifiedScaled_reach_guards {P : Nat} (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : UnifiedScaledValidInit P twoChunks inp init)
    {cs : Schedule} {s : Config (UnifiedScaledPC twoChunks)}
    (hr : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) cs s) :
    s.pending = [] ∧
    s.mem.numRanks = 2 ∧
    (∀ a, (s.pc a).isSome →
      (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
      (∃ (r : Fin 2) (p : Fin P), a = cta r p)) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) pc,
      s.pc (prod P r ch k) = some (.ready pc) →
      ∃ ppc, pc = .inl ppc ∧ ProdPcGuard P ch.val ppc (s.mem.view (prod P r ch k))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) h t fn,
      s.pc (prod P r ch k) = some (.waiting h t fn) →
      t = [] ∧
      ((h = (gProdCounter r ch.val).head.emission (prod P r ch k) ∧
        fn = (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)) ∧
        (s.mem.cell (cntCell r.val ch.val) = .of .nat 0 ∨ s.mem.cell (cntCell r.val ch.val) = .of .nat 1)) ∨
       (h = (gProdBarrier r ch.val).head.emission (prod P r ch k) ∧
        fn = (fun _ => .inl .reset)))) ∧
    (∀ (r : Fin 2) (p : Fin P) pc,
      s.pc (cta r p) = some (.ready pc) →
      ∃ cpc, pc = .inr cpc ∧ activePC p cpc = Bool.true ∧
        CutGuard P twoChunks r p cpc (s.mem.view (cta r p))) ∧
    (∀ (r : Fin 2) (p : Fin P) h t fn,
      s.pc (cta r p) = some (.waiting h t fn) →
      t = [] ∧
      ∃ cpc g0, activePC p cpc = Bool.true ∧
        fixedGroup P twoChunks r p cpc = some g0 ∧
        h = g0.head.emission (cta r p) ∧
        (∀ vs, fn vs = .inr (fixedCont p cpc))) := by
  obtain ⟨g, hi⟩ := uniScaledInv_of_run hP twoChunks persistent w hv hr
  have hnum : s.mem.numRanks = 2 := by
    suffices h : ∀ s0 cs s, Run (unifiedScaledLaunch P hP twoChunks persistent w) s0 cs s →
        (∃ g0, UniScaledInv P hP twoChunks persistent w inp init s0 g0) →
        s0.mem.numRanks = 2 → s.mem.numRanks = 2 from
      h _ cs s hr ⟨initUniScaledGhost P hP twoChunks w inp init, uniScaledInv_init hP twoChunks persistent w hv⟩ hv.1
    intro s0 cs s hr0
    induction hr0 with
    | nil _ => intro _ h2; exact h2
    | cons st _ ih =>
      rintro ⟨g0, hg0⟩ h2
      exact ih (uniScaledInv_step hg0 st) ((step_preserves_numRanks hw hg0.pendingNil hg0.pcDom st).trans h2)
  refine ⟨hi.pendingNil, hnum, hi.pcDom, ?_, ?_, ?_, ?_⟩
  · intro r ch k pc hpc
    have hEq := (hi.pcProd r ch k).symm.trans hpc
    match hs : g.pStage r ch k with
    | 0 =>
      rw [hs] at hEq; cases hEq
      obtain ⟨hpg, htb, hgt⟩ := (hi.prodView r ch k).1 hs
      exact ⟨.counter, rfl, hpg, by simp [htb], by simp [hgt]⟩
    | 2 =>
      rw [hs] at hEq; cases hEq
      exact ⟨.afterFirst, rfl, (hi.prodView r ch k).2 (by omega) (by omega)⟩
    | 4 =>
      rw [hs] at hEq; cases hEq
      exact ⟨.afterLast, rfl, (hi.prodView r ch k).2 (by omega) (by omega)⟩
    | 6 =>
      rw [hs] at hEq; cases hEq
      exact ⟨.reset, rfl, (hi.prodView r ch k).2 (by omega) (by omega)⟩
    | 1 | 3 | 5 | n + 7 => rw [hs] at hEq; simp [expectedProdCursor] at hEq
  · intro r ch k h t fn hpc
    have hEq := (hi.pcProd r ch k).symm.trans hpc
    match hs : g.pStage r ch k with
    | 1 =>
      rw [hs] at hEq; cases hEq
      have hne2 : g.cntCount r ch ≠ 2 := by
        intro hc2; have := prod_both_stored_of_cnt2 hi r ch hc2 k; omega
      have hb := hi.cntBound r ch
      have h01 : g.cntCount r ch = 0 ∨ g.cntCount r ch = 1 := by omega
      exact ⟨rfl, Or.inl ⟨rfl, rfl, h01.elim (fun h0 => Or.inl ((hi.cntCellVal r ch).1 h0))
        (fun h1 => Or.inr ((hi.cntCellVal r ch).2.1 h1))⟩⟩
    | 5 =>
      rw [hs] at hEq; cases hEq; exact ⟨rfl, Or.inr ⟨rfl, rfl⟩⟩
    | 0 | 2 | 3 | 4 | 6 | n + 7 => rw [hs] at hEq; simp [expectedProdCursor] at hEq
  · intro r p pc hpc
    have h0 := (hi.pcCons r p).symm.trans hpc
    cases hfc : g.fC.pc (cta r p) with
    | none => rw [hfc] at h0; cases h0
    | some cur =>
      cases cur with
      | ready cpc =>
        rw [hfc] at h0; simp [liftConsCur] at h0; subst h0
        obtain ⟨hact, hgC⟩ := hi.consGuardReady r p cpc hfc
        exact ⟨cpc, rfl, hact, (cutGuard_of_sameLocal' (hi.consLocal r p)).mpr hgC⟩
      | waiting _ _ _ => rw [hfc] at h0; simp [liftConsCur] at h0
  · intro r p h t fn hpc
    have h0 := (hi.pcCons r p).symm.trans hpc
    cases hfc : g.fC.pc (cta r p) with
    | none => rw [hfc] at h0; cases h0
    | some cur =>
      cases cur with
      | ready _ => rw [hfc] at h0; simp [liftConsCur] at h0
      | waiting h' t' fnC =>
        rw [hfc] at h0; simp only [liftConsCur, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at h0
        rcases h0 with ⟨hh', ht', hfn'⟩; subst h'; subst t'
        obtain ⟨rfl, cpc, g0, hact, hfg, hh, hfn, _, _⟩ := hi.consGuardWaiting r p h t fnC hfc
        exact ⟨rfl, cpc, g0, hact, hfg, hh, fun vs => by rw [← hfn']; simp [hfn]⟩

end
end VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
