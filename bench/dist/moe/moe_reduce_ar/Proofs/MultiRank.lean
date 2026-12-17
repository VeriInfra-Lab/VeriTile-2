import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.moe_reduce_ar.Proofs.Reference

/-! # Parametric Multi-Rank Distributed Proof for MoE D5 (`moe_reduce_ar`, `#1517` Part 6)

A separate parametric hand-written model of the same repaired D5 `moe_reduce_ar`
(`moe_reduce_ar_fixed.py`) synchronization protocol over arbitrary geometry `g : Geo`.
No theorem shows that the signed `num_ranks = 2` rows, the 8-actor `Contract.lean` results,
or the `#1517` Part 1 (`unifiedScaled*`) results are instances of this model, and it does
not imply them. Geometry parameters `g : Geo`:
- `g.R ≥ 2` ranks (`num_ranks`, including `num_ranks > 2` such as `R = 4, 8`),
- `g.C ≥ 1` chunks (`N_CHUNKS`),
- `g.T ≥ 1` tokens (`ntokens`),
- `g.K ≥ 1` expert slots / producer tiles per `(rank, chunk)` (`TOPK`),
- `g.P ≥ 1` consumer CTAs per rank (`NUM_COMM_SM`, with `N_per_chunk = g.P`, `N = g.C * g.P`).

Matches the synchronization protocol of `moe_reduce_ar_fixed.py`:
- **Producers (`prod g r ch k`, `r : Fin g.R`, `ch : Fin g.C`, `k : Fin g.K`):**
  write `grouped_gemm_out[r, (t * K + k) * N + (ch * P + p)]` for all `t : Fin g.T, p : Fin g.P`,
  execute `.atomic .gpu .acqRel` counter increment on `gemm_counter[r, ch]`, and on the last
  arriver (`old = g.K - 1`) publish `.atomic .sys .release` `+1` on `gemm_done_flag[r, ch]`
  and plain-reset `gemm_counter[r, ch] := 0`.
- **Consumers (`cons g r p`, `r : Fin g.R`, `p : Fin g.P`):**
  loop sequentially over every chunk `ch : Fin g.C`:
  - **Phase 1:** wait on `gemm_done_flag[r, ch] == 1` (`.gpu .acquire`), perform local top-k
    reduction across all `k : Fin g.K` into `symm_reduce_buffer[r, t * N + (ch * P + p)]` for
    all `t : Fin g.T`, then execute cooperative grid barrier phase `2 * ch + 1` on `gridBar r`
    (`.gpu .release` `+1`, `.gpu .acquire` `≥ (2 * ch + 1) * g.P`).
  - **Phase 2:** elected CTA `p = 0` publishes `topk_done_ptr[r, ch] := 1` (`.sys .release`)
    and polls `dl.symm_at(topk_done_ptr, peer)[ch] == 1` (`.sys .acquire`) for ALL
    `peer : Fin g.R` (matching `moe_reduce_ar_fixed.py:620-626`), followed by cooperative grid
    barrier phase `2 * ch + 2` on `gridBar r` (`≥ (2 * ch + 2) * g.P`).
  - **Phase 3:** every CTA `p` accumulates `symm_reduce_buffer[peer, t * N + (ch * P + p)]`
    across ALL `peer : Fin g.R` into `symm_output_buffer[r, t * N + (ch * P + p)]`.

## Honest boundaries (`no, abstract model`)
This is a hand-written parametric `Dist.Launch` model (not compiled from Triton-distributed
frontend IR via `agentProgramLocal`). Compiled multi-rank frontend bodies, full GEMM matmul
IR (`#882`/`tl.cdiv`/`#1213`), whole-CTA E4 persistent producer, K-M.8 (`#187`) reduce segment
reuse, fp32-to-bf16 rounding, non-cooperative fallback, repeated-call reuse (`#1274`), and
physical GPU execution remain open at source level.
-/

namespace VeriTile.Bench.MoeReduceAR.MultiRank

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators
open private cell_write_of_visible cell_write_of_not_visible DistState.write from VeriTile.Dist.State

/-! ### Section 1: Parametric geometry, addresses, and S7.3 reference bridge -/

/-- Parametric geometry for multi-rank D5 `moe_reduce_ar`:
- `R ≥ 2`: number of ranks (`num_ranks`),
- `C ≥ 1`: number of chunks (`N_CHUNKS`),
- `T ≥ 1`: number of tokens (`ntokens`),
- `K ≥ 1`: number of expert slots / producer tiles per `(rank, chunk)` (`TOPK`),
- `P ≥ 1`: number of consumer CTAs per rank (`N_per_chunk = P`, `N = C * P`). -/
structure Geo where
  R : Nat
  C : Nat
  T : Nat
  K : Nat
  P : Nat
  hR : 2 ≤ R
  hC : 1 ≤ C
  hT : 1 ≤ T
  hK : 1 ≤ K
  hP : 1 ≤ P

/-- Post-GEMM real input tensor: `inp r t k ch p` is rank `r`, token `t`, expert slot `k`,
chunk `ch`, chunk-local column `p` (global column `ch * g.P + p`). -/
abbrev Inputs (g : Geo) := Fin g.R → Fin g.T → Fin g.K → Fin g.C → Fin g.P → ℝ

/-- Total column count `N = C * P`. -/
def Geo.N (g : Geo) : Nat := g.C * g.P

theorem Geo.N_pos (g : Geo) : 0 < g.N := Nat.mul_pos g.hC g.hP

/-- Linear column index `ch * g.P + p < g.N`. -/
def Geo.colIdx (g : Geo) (ch : Fin g.C) (p : Fin g.P) : Fin g.N :=
  ⟨ch.val * g.P + p.val, by
    unfold Geo.N
    have h1 : (ch.val + 1) * g.P ≤ g.C * g.P := Nat.mul_le_mul_right g.P ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega⟩

/-- Linear `grouped_gemm_out` offset `(t * K + k) * N + (ch * P + p)`. -/
def gemmOff (g : Geo) (t k ch p : Nat) : Nat :=
  (t * g.K + k) * g.N + (ch * g.P + p)

/-- Linear `symm_reduce_buffer` / `symm_output_buffer` offset `t * N + (ch * P + p)`. -/
def tokColOff (g : Geo) (t ch p : Nat) : Nat :=
  t * g.N + (ch * g.P + p)

/-- Producer GEMM output cell `grouped_gemm_out[(t * K + k) * N + (ch * P + p)]` on rank `r`. -/
def gemmCell (g : Geo) (r t k ch p : Nat) : Addr :=
  ⟨.global r, "grouped_gemm_out", gemmOff g t k ch p⟩

/-- Producer arrival counter cell `gemm_counter[ch]` on rank `r`. -/
def cntCell (r ch : Nat) : Addr := ⟨.global r, "gemm_counter", ch⟩

/-- Producer-to-consumer chunk ready flag `gemm_done_flag[ch]` on rank `r`. -/
def gemmDoneCell (r ch : Nat) : Addr := ⟨.global r, "gemm_done_flag", ch⟩

/-- Symmetric local top-k reduced buffer cell `symm_reduce_buffer[t * N + (ch * P + p)]` on rank `r`. -/
def reduceCell (g : Geo) (r t ch p : Nat) : Addr :=
  ⟨.global r, "symm_reduce_buffer", tokColOff g t ch p⟩

/-- Symmetric cross-PE ready flag `topk_done_ptr[ch]` on rank `r`. -/
def topkDoneCell (r ch : Nat) : Addr := ⟨.global r, "topk_done_ptr", ch⟩

/-- Symmetric final allreduce output cell `symm_output_buffer[t * N + (ch * P + p)]` on rank `r`. -/
def outCell (g : Geo) (r t ch p : Nat) : Addr :=
  ⟨.global r, "symm_output_buffer", tokColOff g t ch p⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297-304`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => true
  | _ => false

/-- Consumer CTA `p` on rank `r` (1-D coordinate `[p.val]`). -/
def cons (g : Geo) (r : Fin g.R) (p : Fin g.P) : Agent :=
  .cta ⟨r.val, [p.val]⟩

/-- Producer CTA `(ch, k)` on rank `r` (1-D coordinate `[g.P + ch.val * g.K + k.val]`). -/
def prod (g : Geo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Agent :=
  .cta ⟨r.val, [g.P + ch.val * g.K + k.val]⟩

/-- Single per-rank cooperative grid barrier counter for `barrier_on_this_grid` on rank `r`. -/
def gridBar {g : Geo} (r : Fin g.R) : Counter := .rendezvous r.val

/-- Canonical zero/one rank, chunk, token, slot, and CTA indices. -/
def rZero (g : Geo) : Fin g.R := ⟨0, by have := g.hR; omega⟩
def rOne (g : Geo) : Fin g.R := ⟨1, by have := g.hR; omega⟩
def chZero (g : Geo) : Fin g.C := ⟨0, g.hC⟩
def tZero (g : Geo) : Fin g.T := ⟨0, g.hT⟩
def kZero (g : Geo) : Fin g.K := ⟨0, g.hK⟩
def pZero (g : Geo) : Fin g.P := ⟨0, g.hP⟩

/-! #### Address and actor injectivity lemmas -/

theorem col_lt_N (g : Geo) (ch : Fin g.C) (p : Fin g.P) : ch.val * g.P + p.val < g.N :=
  (g.colIdx ch p).isLt

private theorem mixed_radix_inj {B a₁ b₁ a₂ b₂ : Nat} (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (heq : a₁ * B + b₁ = a₂ * B + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hpos : 0 < B := by omega
  have hdiv : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) heq
  have hmod : (a₁ * B + b₁) % B = (a₂ * B + b₂) % B := congrArg (· % B) heq
  rw [Nat.mul_comm a₁ B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb₁, Nat.add_zero,
      Nat.mul_comm a₂ B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb₂, Nat.add_zero] at hdiv
  rw [Nat.mul_comm a₁ B, Nat.mul_add_mod, Nat.mod_eq_of_lt hb₁,
      Nat.mul_comm a₂ B, Nat.mul_add_mod, Nat.mod_eq_of_lt hb₂] at hmod
  exact ⟨hdiv, hmod⟩

theorem tokColOff_inj {g : Geo} {t₁ t₂ : Fin g.T} {ch₁ ch₂ : Fin g.C} {p₁ p₂ : Fin g.P}
    (h : tokColOff g t₁.val ch₁.val p₁.val = tokColOff g t₂.val ch₂.val p₂.val) :
    t₁ = t₂ ∧ ch₁ = ch₂ ∧ p₁ = p₂ := by
  obtain ⟨ht, hcol⟩ := mixed_radix_inj (col_lt_N g ch₁ p₁) (col_lt_N g ch₂ p₂) h
  obtain ⟨hch, hp⟩ := mixed_radix_inj p₁.isLt p₂.isLt hcol
  exact ⟨Fin.ext ht, Fin.ext hch, Fin.ext hp⟩

theorem gemmOff_inj {g : Geo} {t₁ t₂ : Fin g.T} {k₁ k₂ : Fin g.K}
    {ch₁ ch₂ : Fin g.C} {p₁ p₂ : Fin g.P}
    (h : gemmOff g t₁.val k₁.val ch₁.val p₁.val = gemmOff g t₂.val k₂.val ch₂.val p₂.val) :
    t₁ = t₂ ∧ k₁ = k₂ ∧ ch₁ = ch₂ ∧ p₁ = p₂ := by
  obtain ⟨htk, hcol⟩ := mixed_radix_inj (col_lt_N g ch₁ p₁) (col_lt_N g ch₂ p₂) h
  obtain ⟨ht, hk⟩ := mixed_radix_inj k₁.isLt k₂.isLt htk
  obtain ⟨hch, hp⟩ := mixed_radix_inj p₁.isLt p₂.isLt hcol
  exact ⟨Fin.ext ht, Fin.ext hk, Fin.ext hch, Fin.ext hp⟩

theorem cons_inj {g : Geo} {r₁ r₂ : Fin g.R} {p₁ p₂ : Fin g.P}
    (h : cons g r₁ p₁ = cons g r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [cons, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem prod_inj {g : Geo} {r₁ r₂ : Fin g.R} {ch₁ ch₂ : Fin g.C} {k₁ k₂ : Fin g.K}
    (h : prod g r₁ ch₁ k₁ = prod g r₂ ch₂ k₂) : r₁ = r₂ ∧ ch₁ = ch₂ ∧ k₁ = k₂ := by
  simp only [prod, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  have h1 : ch₁.val * g.K + k₁.val = ch₂.val * g.K + k₂.val := by omega
  obtain ⟨hch, hk⟩ := mixed_radix_inj k₁.isLt k₂.isLt h1
  exact ⟨Fin.ext h.1, Fin.ext hch, Fin.ext hk⟩

theorem prod_ne_cons {g : Geo} (r₁ : Fin g.R) (ch : Fin g.C) (k : Fin g.K)
    (r₂ : Fin g.R) (p : Fin g.P) : prod g r₁ ch k ≠ cons g r₂ p := by
  intro h
  simp only [prod, cons, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  have hp := p.isLt
  omega

theorem gridBar_inj {g : Geo} {r₁ r₂ : Fin g.R} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  simp only [gridBar, Counter.rendezvous.injEq] at h
  exact Fin.ext h

/-- Read a real value from a `MemCell`, defaulting to `0` if absent. -/
noncomputable def readReal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => 0

@[simp] theorem readReal_real (x : ℝ) : readReal (MemCell.real x) = x := by
  simp [readReal, MemCell.real]

/-- Initial flag precondition: `gemm_counter`, `gemm_done_flag`, and `topk_done_ptr` start at `0`
on every rank `r : Fin g.R` and chunk `ch : Fin g.C`. Taken as an unproved precondition matching
the host prologue `D5:674-678`. -/
def ClearedFlags (g : Geo) (s : DistState) : Prop :=
  ∀ (r : Fin g.R) (ch : Fin g.C),
    s.cell (cntCell r.val ch.val) = .of .nat 0 ∧
    s.cell (gemmDoneCell r.val ch.val) = .of .nat 0 ∧
    s.cell (topkDoneCell r.val ch.val) = .of .nat 0

/-- Addresses written by any step of `multiRankLaunch g`. -/
inductive WrittenByMultiRank (g : Geo) : Addr → Prop where
  | gemm (r : Fin g.R) (t : Fin g.T) (k : Fin g.K) (ch : Fin g.C) (p : Fin g.P) :
      WrittenByMultiRank g (gemmCell g r.val t.val k.val ch.val p.val)
  | cnt (r : Fin g.R) (ch : Fin g.C) :
      WrittenByMultiRank g (cntCell r.val ch.val)
  | gemmDone (r : Fin g.R) (ch : Fin g.C) :
      WrittenByMultiRank g (gemmDoneCell r.val ch.val)
  | reduce (r : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P) :
      WrittenByMultiRank g (reduceCell g r.val t.val ch.val p.val)
  | topkDone (r : Fin g.R) (ch : Fin g.C) :
      WrittenByMultiRank g (topkDoneCell r.val ch.val)
  | out (r : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P) :
      WrittenByMultiRank g (outCell g r.val t.val ch.val p.val)

/-! #### S7.3 `Reference.output` bridge for arbitrary `R ≥ 2, C ≥ 1, T ≥ 1, K ≥ 1, P ≥ 1` -/

/-- Canonical left-associated covering reduction order over all `g.R` ranks. -/
def canonOrder (g : Geo) : Fin g.R → Fin g.T × Fin g.N → ReduceOrder (Fin g.R) :=
  fun _ _ => ReduceOrder.ofList (List.finRange g.R)

theorem canonOrder_covers (g : Geo) (dst : Fin g.R) (tc : Fin g.T × Fin g.N) :
    (canonOrder g dst tc).Covers :=
  ReduceOrder.ofList_coversOn (List.nodup_finRange g.R) (by simp)

/-- Unpack a linear column `col : Fin g.N` into `(ch : Fin g.C, p : Fin g.P)`. -/
def Geo.splitCol (g : Geo) (col : Fin g.N) : Fin g.C × Fin g.P :=
  (⟨col.val / g.P, (Nat.div_lt_iff_lt_mul g.hP).mpr col.isLt⟩,
   ⟨col.val % g.P, Nat.mod_lt col.val g.hP⟩)

theorem Geo.splitCol_colIdx (g : Geo) (ch : Fin g.C) (p : Fin g.P) :
    g.splitCol (g.colIdx ch p) = (ch, p) := by
  ext
  · change (ch.val * g.P + p.val) / g.P = ch.val
    rw [Nat.mul_comm, Nat.mul_add_div g.hP, Nat.div_eq_of_lt p.isLt, Nat.add_zero]
  · change (ch.val * g.P + p.val) % g.P = p.val
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt p.isLt]

/-- Embed `Inputs g` into `Reference.output`'s `(ranks=R, tokens=T, slots=K, cols=N)` shape. -/
def toRefRows (g : Geo) (inp : Inputs g) : Fin g.R → Fin g.T → Fin g.K → Fin g.N → ℝ :=
  fun r t k col =>
    let cp := g.splitCol col
    inp r t k cp.1 cp.2

/-- Expected allreduce coordinate at `(dst, t, ch, p)` under signed S7.3 `Reference.output`. -/
noncomputable def expectedOutput (g : Geo) (inp : Inputs g)
    (dst : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P) : ℝ :=
  Reference.output (canonOrder g) (toRefRows g inp) dst (t, g.colIdx ch p)

theorem expectedOutput_eq (g : Geo) (inp : Inputs g)
    (dst : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P) :
    expectedOutput g inp dst t ch p =
      ∑ peer : Fin g.R, ∑ k : Fin g.K, inp peer t k ch p := by
  unfold expectedOutput
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers g dst (t, g.colIdx ch p))]
  simp [toRefRows, Geo.splitCol_colIdx]

/-! ### Section 2: Local-view map writes, segments, and `FootprintSound` -/

/-- Update a map of offsets inside region `reg` of CTA `a`'s local view via one `DistState.setView`. -/
noncomputable def writeLocalMap (σ : DistState) (a : Agent) (reg : RegionName)
    (val? : Nat → Option MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun r' o' =>
      if r' = reg then
        match val? o' with
        | some v => v
        | none => (σ.view a).mem r' o'
      else (σ.view a).mem r' o' }

private theorem writeLocalMap_cell (σ : DistState) (c : Cta) (reg : RegionName)
    (val? : Nat → Option MemCell)
    (hplain : ∀ o, ViewName.address (.cta c) reg o = ⟨.global c.rank, reg, o⟩) (q : Addr) :
    (writeLocalMap σ (.cta c) reg val?).cell q =
      if q.space = .global c.rank ∧ q.region = reg then
        match val? q.offset with
        | some v => v
        | none => σ.cell q
      else σ.cell q := by
  unfold writeLocalMap
  rw [DistState.setView_eq_setSubView]
  change (DistState.write σ (.cta c) _).cell q = _
  have hvis0 : ∀ o, ViewName.Visible (.cta c) ⟨.global c.rank, reg, o⟩ := fun o => by
    have hv := ViewName.visible_address (.cta c) reg o
    rw [hplain o] at hv
    exact hv
  by_cases hvis : ViewName.Visible (.cta c) q
  · rw [cell_write_of_visible σ (.cta c) _ q hvis]
    dsimp only
    have hiff : ViewName.name (.cta c) q hvis = reg ↔ q.space = .global c.rank ∧ q.region = reg := by
      constructor
      · intro hn
        have h1 := ViewName.address_name (.cta c) q hvis
        rw [hn, hplain q.offset] at h1
        rw [← h1]
        exact ⟨rfl, rfl⟩
      · rintro ⟨hs, hr⟩
        have hq : q = ⟨.global c.rank, reg, q.offset⟩ := by cases q; cases hs; cases hr; rfl
        have hna := ViewName.name_address (.cta c) reg q.offset (by rw [hplain]; exact hvis0 q.offset)
        have hq' : ViewName.address (.cta c) reg q.offset = q := (hplain q.offset).trans hq.symm
        revert hvis; rw [← hq']; intro _; exact hna
    by_cases hcond : q.space = .global c.rank ∧ q.region = reg
    · rw [if_pos (hiff.mpr hcond), if_pos hcond]
      cases val? q.offset with
      | some v => rfl
      | none =>
        have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
            σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
        rw [hv, ViewName.address_name]
    · rw [if_neg (mt hiff.mp hcond), if_neg hcond]
      have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
          σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
      rw [hv, ViewName.address_name]
  · rw [cell_write_of_not_visible σ (.cta c) _ q hvis]
    have hnot : ¬ (q.space = .global c.rank ∧ q.region = reg) := by
      rintro ⟨hs, hr⟩
      apply hvis
      cases q; cases hs; cases hr
      exact hvis0 _
    rw [if_neg hnot]

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (mem' : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) := by
  unfold DistState.SameLocal
  have hview : (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }).view (.cta c) =
      { σ.view (.cta c) with mem := mem' } :=
    DistState.view_setView rfl σ _ rfl rfl rfl
  rw [hview]

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : Agent)
    (mem' : RegionName → Nat → MemCell) (h1 : ¬ b.within (.cta c)) :
    DistState.SameLocal b σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) :=
  DistState.sameLocal_setView_ne σ (fun heq => h1 (by subst heq; simp [Agent.within, Agent.cta?])) _

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  dsimp only at h1'
  exact h1'.trans h2

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at *
  have h' := congrArg (fun b => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h'
  exact h'.symm

private theorem writeLocalMap_segment_sound (c : Cta) (reg : RegionName)
    (readsSet writesSet : Set Addr) (val? : DistState → Nat → Option MemCell)
    (hplain : ∀ o, ViewName.address (.cta c) reg o = ⟨.global c.rank, reg, o⟩)
    (hdom : ∀ σ q, q ∈ writesSet ↔ q.space = .global c.rank ∧ q.region = reg ∧ (val? σ q.offset).isSome)
    (hdet : ∀ σ₁ σ₂, (∀ p ∈ readsSet, σ₁.cell p = σ₂.cell p) → ∀ o, val? σ₁ o = val? σ₂ o) :
    ({ agent := .cta c
       reads := fun _ => readsSet
       writes := fun _ => writesSet
       run := fun σ => some (writeLocalMap σ (.cta c) reg (val? σ)) } : Segment).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q hq
    cases Option.some.inj hrun
    rw [writeLocalMap_cell σ c reg (val? σ) hplain q]
    split_ifs with hcond
    · cases hv : val? σ q.offset with
      | none => rfl
      | some v =>
        exact False.elim (hq ((hdom σ q).mpr ⟨hcond.1, hcond.2, by simp [hv]⟩))
    · rfl
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨_, rfl⟩, fun b h1 _ => sameLocal_setView_other σ c b _ h1⟩
  · intro σ₁ σ₂ hEq hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    have hval := hdet σ₁ σ₂ hEq
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      obtain ⟨hs, hr, hsome⟩ := (hdom σ₂ q).mp hq
      rw [writeLocalMap_cell σ₁ c reg (val? σ₁) hplain q,
          writeLocalMap_cell σ₂ c reg (val? σ₂) hplain q, hval q.offset,
          if_pos ⟨hs, hr⟩, if_pos ⟨hs, hr⟩]
      cases hv : val? σ₂ q.offset with
      | some _ => rfl
      | none => simp [hv] at hsome
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ c _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ c _))

private theorem plain_gemm (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "grouped_gemm_out" o = ⟨.global c.rank, "grouped_gemm_out", o⟩ := rfl
private theorem plain_cnt (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "gemm_counter" o = ⟨.global c.rank, "gemm_counter", o⟩ := rfl
private theorem plain_red (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "symm_reduce_buffer" o = ⟨.global c.rank, "symm_reduce_buffer", o⟩ := rfl
private theorem plain_out (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "symm_output_buffer" o = ⟨.global c.rank, "symm_output_buffer", o⟩ := rfl

/-- Empty no-op segment for agent `a`. -/
def emptySeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem emptySeg_sound (a : Agent) : (emptySeg a).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q _; cases Option.some.inj hrun; rfl
  · intro σ σ' hrun
    cases Option.some.inj hrun
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    exact (DistState.setView_view σ a).symm
  · intro σ₁ σ₂ _ hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    exact ⟨σ₂, rfl, fun _ h => False.elim h, hloc⟩

/-- Offset-indexed map written by producer CTA `prod g r ch k`. -/
noncomputable def prodStoreVal (g : Geo) (inp : Inputs g) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) (o : Nat) : Option MemCell :=
  let tk := o / g.N
  let col := o % g.N
  let t := tk / g.K
  let k' := tk % g.K
  let ch' := col / g.P
  let p := col % g.P
  if ht : t < g.T then
    if k' = k.val ∧ ch' = ch.val then
      some (MemCell.real (inp r ⟨t, ht⟩ k ch ⟨p, Nat.mod_lt col g.hP⟩))
    else none
  else none

private theorem prodStoreVal_at (g : Geo) (inp : Inputs g) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) (t : Fin g.T) (p : Fin g.P) :
    prodStoreVal g inp r ch k (gemmOff g t.val k.val ch.val p.val) =
      some (MemCell.real (inp r t k ch p)) := by
  have hcol : ch.val * g.P + p.val < g.N := col_lt_N g ch p
  have hN := g.N_pos
  have htk_div : gemmOff g t.val k.val ch.val p.val / g.N = t.val * g.K + k.val := by
    unfold gemmOff
    rw [Nat.mul_comm (t.val * g.K + k.val) g.N, Nat.mul_add_div hN, Nat.div_eq_of_lt hcol, Nat.add_zero]
  have hcol_mod : gemmOff g t.val k.val ch.val p.val % g.N = ch.val * g.P + p.val := by
    unfold gemmOff
    rw [Nat.mul_comm (t.val * g.K + k.val) g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol]
  have ht_div : (t.val * g.K + k.val) / g.K = t.val := by
    rw [Nat.mul_comm, Nat.mul_add_div g.hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hk_mod : (t.val * g.K + k.val) % g.K = k.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  have hch_div : (ch.val * g.P + p.val) / g.P = ch.val := by
    rw [Nat.mul_comm, Nat.mul_add_div g.hP, Nat.div_eq_of_lt p.isLt, Nat.add_zero]
  have hp_mod : (ch.val * g.P + p.val) % g.P = p.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt p.isLt]
  unfold prodStoreVal
  simp only [htk_div, hcol_mod, ht_div, hk_mod, hch_div, hp_mod, t.isLt, ↓reduceDIte, and_self,
    ↓reduceIte]

private theorem prodStoreVal_isSome_iff (g : Geo) (inp : Inputs g) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) (o : Nat) :
    (prodStoreVal g inp r ch k o).isSome ↔
      ∃ (t : Fin g.T) (p : Fin g.P), o = gemmOff g t.val k.val ch.val p.val := by
  constructor
  · intro hs
    unfold prodStoreVal at hs
    dsimp only at hs
    split_ifs at hs with ht hkc
    · refine ⟨⟨(o / g.N) / g.K, ht⟩, ⟨(o % g.N) % g.P, Nat.mod_lt _ g.hP⟩, ?_⟩
      unfold gemmOff
      have h1 : o = (o / g.N) * g.N + o % g.N := (Nat.div_add_mod' o g.N).symm
      have h2 : o / g.N = ((o / g.N) / g.K) * g.K + (o / g.N) % g.K :=
        (Nat.div_add_mod' (o / g.N) g.K).symm
      have h3 : o % g.N = ((o % g.N) / g.P) * g.P + (o % g.N) % g.P :=
        (Nat.div_add_mod' (o % g.N) g.P).symm
      rw [hkc.1] at h2
      rw [hkc.2] at h3
      calc o = (o / g.N) * g.N + o % g.N := h1
        _ = (((o / g.N) / g.K) * g.K + k.val) * g.N + (ch.val * g.P + (o % g.N) % g.P) := by
            rw [← h2, ← h3]
    · simp at hs
    · simp at hs
  · rintro ⟨t, p, rfl⟩
    rw [prodStoreVal_at]
    rfl

/-- Producer post-GEMM store segment for `(r, ch, k)`: writes all `(t, p)` in chunk `ch`, slot `k`. -/
noncomputable def prodStoreSeg (g : Geo) (inp : Inputs g) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) : Segment where
  agent := prod g r ch k
  reads _ := ∅
  writes _ := { q | ∃ (t : Fin g.T) (p : Fin g.P), q = gemmCell g r.val t.val k.val ch.val p.val }
  run s := some (writeLocalMap s (prod g r ch k) "grouped_gemm_out" (prodStoreVal g inp r ch k))

theorem prodStoreSeg_sound (g : Geo) (inp : Inputs g) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) : (prodStoreSeg g inp r ch k).FootprintSound := by
  refine writeLocalMap_segment_sound ⟨r.val, [g.P + ch.val * g.K + k.val]⟩ "grouped_gemm_out"
    ∅ _ (fun _ => prodStoreVal g inp r ch k) (plain_gemm _) ?_ (fun _ _ _ _ => rfl)
  intro _ q
  constructor
  · rintro ⟨t, p, rfl⟩
    exact ⟨rfl, rfl, (prodStoreVal_isSome_iff g inp r ch k _).mpr ⟨t, p, rfl⟩⟩
  · rintro ⟨hs, hr, hsome⟩
    obtain ⟨t, p, ho⟩ := (prodStoreVal_isSome_iff g inp r ch k q.offset).mp hsome
    refine ⟨t, p, ?_⟩
    cases q; cases hs; cases hr; cases ho; rfl

/-- Plain counter reset segment (`D5:404`): writes `0` to `cntCell r ch`. -/
noncomputable def prodResetSeg (g : Geo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Segment where
  agent := prod g r ch k
  reads _ := ∅
  writes _ := {cntCell r.val ch.val}
  run s := some (writeLocalMap s (prod g r ch k) "gemm_counter"
    (fun o => if o = ch.val then some (.of .nat 0) else none))

theorem prodResetSeg_sound (g : Geo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (prodResetSeg g r ch k).FootprintSound := by
  refine writeLocalMap_segment_sound ⟨r.val, [g.P + ch.val * g.K + k.val]⟩ "gemm_counter"
    ∅ _ (fun _ o => if o = ch.val then some (.of .nat 0) else none)
    (plain_cnt _) ?_ (fun _ _ _ _ => rfl)
  intro _ q
  constructor
  · intro hq
    simp only [Set.mem_singleton_iff] at hq
    subst hq; simp [cntCell]
  · rintro ⟨hs, hr, hsome⟩
    simp only [Set.mem_singleton_iff]
    dsimp only at hsome
    split_ifs at hsome with ho
    · cases q; cases hs; cases hr; cases ho; rfl
    · simp at hsome

/-- Offset-indexed map written by consumer local top-k reduction `consLocalReduceSeg`. -/
noncomputable def consLocalRedVal (g : Geo) (r : Fin g.R) (ch : Fin g.C) (p : Fin g.P)
    (σ : DistState) (o : Nat) : Option MemCell :=
  let t := o / g.N
  let col := o % g.N
  if t < g.T then
    if col = ch.val * g.P + p.val then
      some (MemCell.real (∑ k : Fin g.K, readReal (σ.cell (gemmCell g r.val t k.val ch.val p.val))))
    else none
  else none

private theorem consLocalRedVal_at (g : Geo) (r : Fin g.R) (ch : Fin g.C) (p : Fin g.P)
    (σ : DistState) (t : Fin g.T) :
    consLocalRedVal g r ch p σ (tokColOff g t.val ch.val p.val) =
      some (MemCell.real (∑ k : Fin g.K, readReal (σ.cell (gemmCell g r.val t.val k.val ch.val p.val)))) := by
  have hcol : ch.val * g.P + p.val < g.N := col_lt_N g ch p
  have hN := g.N_pos
  have ht_div : tokColOff g t.val ch.val p.val / g.N = t.val := by
    unfold tokColOff
    rw [Nat.mul_comm t.val g.N, Nat.mul_add_div hN, Nat.div_eq_of_lt hcol, Nat.add_zero]
  have hcol_mod : tokColOff g t.val ch.val p.val % g.N = ch.val * g.P + p.val := by
    unfold tokColOff
    rw [Nat.mul_comm t.val g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol]
  unfold consLocalRedVal
  simp only [ht_div, hcol_mod, t.isLt, ↓reduceIte]

private theorem consLocalRedVal_isSome_iff (g : Geo) (r : Fin g.R) (ch : Fin g.C) (p : Fin g.P)
    (σ : DistState) (o : Nat) :
    (consLocalRedVal g r ch p σ o).isSome ↔
      ∃ t : Fin g.T, o = tokColOff g t.val ch.val p.val := by
  constructor
  · intro hs
    unfold consLocalRedVal at hs
    dsimp only at hs
    split_ifs at hs with ht hcol
    · refine ⟨⟨o / g.N, ht⟩, ?_⟩
      unfold tokColOff
      have h1 := (Nat.div_add_mod' o g.N).symm
      rw [hcol] at h1
      exact h1
    · simp at hs
    · simp at hs
  · rintro ⟨t, rfl⟩
    rw [consLocalRedVal_at]
    rfl

/-- Consumer local top-k reduction segment (`D5:600-617`) for `(r, p, ch)`:
for every `t : Fin g.T`, sums all `k : Fin g.K` slots into `reduceCell g r t ch p`. -/
noncomputable def consLocalReduceSeg (g : Geo) (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) : Segment where
  agent := cons g r p
  reads _ := { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r.val t.val k.val ch.val p.val }
  writes _ := { q | ∃ t : Fin g.T, q = reduceCell g r.val t.val ch.val p.val }
  run s := some (writeLocalMap s (cons g r p) "symm_reduce_buffer" (consLocalRedVal g r ch p s))

theorem consLocalReduceSeg_sound (g : Geo) (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
    (consLocalReduceSeg g r p ch).FootprintSound := by
  refine writeLocalMap_segment_sound ⟨r.val, [p.val]⟩ "symm_reduce_buffer"
    _ _ (consLocalRedVal g r ch p) (plain_red _) ?_ ?_
  · intro σ q
    constructor
    · rintro ⟨t, rfl⟩
      exact ⟨rfl, rfl, (consLocalRedVal_isSome_iff g r ch p σ _).mpr ⟨t, rfl⟩⟩
    · rintro ⟨hs, hr, hsome⟩
      obtain ⟨t, ho⟩ := (consLocalRedVal_isSome_iff g r ch p σ q.offset).mp hsome
      refine ⟨t, ?_⟩
      cases q; cases hs; cases hr; cases ho; rfl
  · intro σ₁ σ₂ hEq o
    unfold consLocalRedVal
    dsimp only
    split_ifs with ht _
    · congr 2
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [hEq _ ⟨⟨o / g.N, ht⟩, k, rfl⟩]
    · rfl
    · rfl

/-- Offset-indexed map written by consumer cross-PE allreduce `consAllReduceSeg`. -/
noncomputable def consAllReduceVal (g : Geo) (ch : Fin g.C) (p : Fin g.P)
    (σ : DistState) (o : Nat) : Option MemCell :=
  let t := o / g.N
  let col := o % g.N
  if t < g.T then
    if col = ch.val * g.P + p.val then
      some (MemCell.real (∑ peer : Fin g.R, readReal (σ.cell (reduceCell g peer.val t ch.val p.val))))
    else none
  else none

private theorem consAllReduceVal_at (g : Geo) (ch : Fin g.C) (p : Fin g.P)
    (σ : DistState) (t : Fin g.T) :
    consAllReduceVal g ch p σ (tokColOff g t.val ch.val p.val) =
      some (MemCell.real (∑ peer : Fin g.R, readReal (σ.cell (reduceCell g peer.val t.val ch.val p.val)))) := by
  have hcol : ch.val * g.P + p.val < g.N := col_lt_N g ch p
  have hN := g.N_pos
  have ht_div : tokColOff g t.val ch.val p.val / g.N = t.val := by
    unfold tokColOff
    rw [Nat.mul_comm t.val g.N, Nat.mul_add_div hN, Nat.div_eq_of_lt hcol, Nat.add_zero]
  have hcol_mod : tokColOff g t.val ch.val p.val % g.N = ch.val * g.P + p.val := by
    unfold tokColOff
    rw [Nat.mul_comm t.val g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol]
  unfold consAllReduceVal
  simp only [ht_div, hcol_mod, t.isLt, ↓reduceIte]

private theorem consAllReduceVal_isSome_iff (g : Geo) (ch : Fin g.C) (p : Fin g.P)
    (σ : DistState) (o : Nat) :
    (consAllReduceVal g ch p σ o).isSome ↔
      ∃ t : Fin g.T, o = tokColOff g t.val ch.val p.val := by
  constructor
  · intro hs
    unfold consAllReduceVal at hs
    dsimp only at hs
    split_ifs at hs with ht hcol
    · refine ⟨⟨o / g.N, ht⟩, ?_⟩
      unfold tokColOff
      have h1 := (Nat.div_add_mod' o g.N).symm
      rw [hcol] at h1
      exact h1
    · simp at hs
    · simp at hs
  · rintro ⟨t, rfl⟩
    rw [consAllReduceVal_at]
    rfl

/-- Consumer cross-PE allreduce segment (`D5:629-646`) for `(r, p, ch)`:
for every `t : Fin g.T`, sums `reduceCell g peer t ch p` across all `peer : Fin g.R`
into `outCell g r t ch p`. -/
noncomputable def consAllReduceSeg (g : Geo) (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) : Segment where
  agent := cons g r p
  reads _ := { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch.val p.val }
  writes _ := { q | ∃ t : Fin g.T, q = outCell g r.val t.val ch.val p.val }
  run s := some (writeLocalMap s (cons g r p) "symm_output_buffer" (consAllReduceVal g ch p s))

theorem consAllReduceSeg_sound (g : Geo) (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
    (consAllReduceSeg g r p ch).FootprintSound := by
  refine writeLocalMap_segment_sound ⟨r.val, [p.val]⟩ "symm_output_buffer"
    _ _ (consAllReduceVal g ch p) (plain_out _) ?_ ?_
  · intro σ q
    constructor
    · rintro ⟨t, rfl⟩
      exact ⟨rfl, rfl, (consAllReduceVal_isSome_iff g ch p σ _).mpr ⟨t, rfl⟩⟩
    · rintro ⟨hs, hr, hsome⟩
      obtain ⟨t, ho⟩ := (consAllReduceVal_isSome_iff g ch p σ q.offset).mp hsome
      refine ⟨t, ?_⟩
      cases q; cases hs; cases hr; cases ho; rfl
  · intro σ₁ σ₂ hEq o
    unfold consAllReduceVal
    dsimp only
    split_ifs with ht _
    · congr 2
      refine Finset.sum_congr rfl fun peer _ => ?_
      rw [hEq _ ⟨peer, ⟨o / g.N, ht⟩, rfl⟩]
    · rfl
    · rfl

/-! ### Section 3: Configuration, emissions, programs, and `Dist.Launch` -/

/-- Toggle configuration for `multiRankLaunch`, allowing exact negative-control mutations
(missing peer wait, omitted pre/post grid barrier, dropped producer publish, or unrepaired
counter) on the same launch definition. -/
structure LaunchCfg where
  repairCounter : Bool := true
  withProdPublish : Bool := true
  withPreBarrier : Bool := true
  withPostBarrier : Bool := true
  /-- Peer poll cap: `none` polls all `g.R` ranks; `some n` polls only `min n g.R` peers. -/
  pollLimit? : Option Nat := none
  deriving DecidableEq

/-- Effective number of peers polled by CTA `0` in Phase 2 (`≤ g.R`). -/
def effPollLimit (g : Geo) (cfg : LaunchCfg) : Nat :=
  match cfg.pollLimit? with
  | none => g.R
  | some n => min n g.R

theorem effPollLimit_le (g : Geo) (cfg : LaunchCfg) : effPollLimit g cfg ≤ g.R := by
  unfold effPollLimit
  cases cfg.pollLimit? with
  | none => exact le_refl _
  | some n => exact Nat.min_le_right n g.R

/-- Repaired configuration: `acqRel` counter, producer publish enabled, both grid barriers
enabled, and full all-to-all polling over all `g.R` peers. -/
def repCfg : LaunchCfg := {}

/-- Program counter for the parametric multi-rank D5 launch. -/
inductive PC (g : Geo) where
  | prodStore (ch : Fin g.C)
  | prodPublish (ch : Fin g.C)
  | prodReset (ch : Fin g.C)
  | prodDone
  | consGemmWait (ch : Fin g.C)
  | consLocalReduce (ch : Fin g.C)
  | consPreWait (ch : Fin g.C)
  | consPublish (ch : Fin g.C)
  | consPoll (ch : Fin g.C) (peer : Fin g.R)
  | consPostArrive (ch : Fin g.C)
  | consPostWait (ch : Fin g.C)
  | consAllReduce (ch : Fin g.C)
  deriving DecidableEq

/-- Counter RMW ordering: `.acqRel` when repaired, `.release` in the unrepaired source. -/
def counterOrder (repairCounter : Bool) : MemOrder :=
  if repairCounter then .acqRel else .release

/-- Producer counter RMW emission (`D5:401`): increments `cntCell r ch` by 1 and returns old value. -/
def prodCounterEmit (repairCounter : Bool) (g : Geo) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) : Emission where
  actor := prod g r ch k
  event := .access .update (cntCell r.val ch.val) (.atomic .gpu (counterOrder repairCounter))
  data := .update fun c =>
    match c.readAs .nat with
    | some n => .of .nat (n + 1)
    | none => .of .nat 1

/-- Producer ready-flag publication emission (`D5:403`): increments `gemmDoneCell r ch` by 1. -/
def prodPublishEmit (g : Geo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Emission where
  actor := prod g r ch k
  event := .access .update (gemmDoneCell r.val ch.val) (.atomic .sys .release)
  data := .update fun c =>
    match c.readAs .nat with
    | some n => .of .nat (n + 1)
    | none => .of .nat 1

/-- Consumer wait on `gemmDoneCell r ch == 1` (`D5:594`). -/
def consGemmWaitEmit (g : Geo) (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) : Emission where
  actor := cons g r p
  event := .wait (.word (gemmDoneCell r.val ch.val)) .eq 1 (.atomic .gpu .acquire)
  data := .noValue

/-- Consumer `barrier_on_this_grid` arrival on `gridBar r` (`.gpu .release` `+1`). -/
def consBarArriveEmit (g : Geo) (r : Fin g.R) (p : Fin g.P) : Emission where
  actor := cons g r p
  event := .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  data := .noValue

/-- Consumer `barrier_on_this_grid` wait on `gridBar r ≥ thresh` (`.gpu .acquire`). -/
def consBarWaitEmit (g : Geo) (r : Fin g.R) (p : Fin g.P) (thresh : Nat) : Emission where
  actor := cons g r p
  event := .wait (gridBar r) .ge thresh (.atomic .gpu .acquire)
  data := .noValue

/-- Consumer `pid == 0` sys/release store `1` to `topkDoneCell r ch` (`D5:621`). -/
def consPublishEmit (g : Geo) (r : Fin g.R) (ch : Fin g.C) : Emission where
  actor := cons g r (pZero g)
  event := .access .store (topkDoneCell r.val ch.val) (.atomic .sys .release)
  data := .store (.of .nat 1)

/-- Consumer `pid == 0` sys/acquire poll `topkDoneCell peer ch == 1` (`D5:623-626`). -/
def consPollEmit (g : Geo) (r : Fin g.R) (ch : Fin g.C) (peer : Fin g.R) : Emission where
  actor := cons g r (pZero g)
  event := .wait (.word (topkDoneCell peer.val ch.val)) .eq 1 (.atomic .sys .acquire)
  data := .noValue

/-- Producer program for CTA `prod g r ch k`. -/
noncomputable def prodProg (g : Geo) (cfg : LaunchCfg) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : AgentProgram (PC g) where
  segment
    | .prodStore ch' => if ch' = ch then prodStoreSeg g inp r ch k else emptySeg (prod g r ch k)
    | .prodReset ch' => if ch' = ch then prodResetSeg g r ch k else emptySeg (prod g r ch k)
    | _ => emptySeg (prod g r ch k)
  next
    | .prodStore ch', _ =>
        if ch' = ch then
          .emitGroup (prodCounterEmit cfg.repairCounter g r ch k) [] fun vs =>
            match vs.head? with
            | some (some c) =>
                if c.readAs .nat = some (g.K - 1) then
                  if cfg.withProdPublish then .prodPublish ch else .prodReset ch
                else .prodDone
            | _ => .prodDone
        else .finish
    | .prodPublish ch', _ =>
        if ch' = ch then
          .emitGroup (prodPublishEmit g r ch k) [] fun _ => .prodReset ch
        else .finish
    | .prodReset _, _ => .finish
    | _, _ => .finish

/-- Consumer program for CTA `cons g r p`, looping sequentially across all `ch : Fin g.C`. -/
noncomputable def consProg (g : Geo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) : AgentProgram (PC g) where
  segment
    | .consLocalReduce ch => consLocalReduceSeg g r p ch
    | .consAllReduce ch => consAllReduceSeg g r p ch
    | _ => emptySeg (cons g r p)
  next
    | .consGemmWait ch, _ =>
        .emitGroup (consGemmWaitEmit g r p ch) [] fun _ => .consLocalReduce ch
    | .consLocalReduce ch, _ =>
        if cfg.withPreBarrier then
          .emitGroup (consBarArriveEmit g r p) [] fun _ => .consPreWait ch
        else if p = pZero g then
          .emitGroup (consPublishEmit g r ch) [] fun _ =>
            if 0 < effPollLimit g cfg then .consPoll ch (rZero g)
            else if cfg.withPostBarrier then .consPostArrive ch
            else .consAllReduce ch
        else if cfg.withPostBarrier then
          .emitGroup (consBarArriveEmit g r p) [] fun _ => .consPostWait ch
        else
          .finish
    | .consPreWait ch, _ =>
        .emitGroup (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)) [] fun _ =>
          if p = pZero g then .consPublish ch
          else if cfg.withPostBarrier then .consPostArrive ch
          else .consAllReduce ch
    | .consPublish ch, _ =>
        if p = pZero g then
          .emitGroup (consPublishEmit g r ch) [] fun _ =>
            if 0 < effPollLimit g cfg then .consPoll ch (rZero g)
            else if cfg.withPostBarrier then .consPostArrive ch
            else .consAllReduce ch
        else .finish
    | .consPoll ch peer, _ =>
        if p = pZero g then
          .emitGroup (consPollEmit g r ch peer) [] fun _ =>
            if h : peer.val + 1 < effPollLimit g cfg then
              .consPoll ch ⟨peer.val + 1, Nat.lt_of_lt_of_le h (effPollLimit_le g cfg)⟩
            else if cfg.withPostBarrier then .consPostArrive ch
            else .consAllReduce ch
        else .finish
    | .consPostArrive ch, _ =>
        .emitGroup (consBarArriveEmit g r p) [] fun _ => .consPostWait ch
    | .consPostWait ch, _ =>
        .emitGroup (consBarWaitEmit g r p
          ((if cfg.withPreBarrier then 2 * ch.val + 2 else ch.val + 1) * g.P)) [] fun _ =>
            .consAllReduce ch
    | .consAllReduce ch, _ =>
        if h : ch.val + 1 < g.C then
          .emitGroup (consGemmWaitEmit g r p ⟨ch.val + 1, h⟩) [] fun _ =>
            .consLocalReduce ⟨ch.val + 1, h⟩
        else .finish
    | _, _ => .finish

/-- Empty program for non-participating agents. -/
def idleProg (g : Geo) (a : Agent) : AgentProgram (PC g) where
  segment _ := emptySeg a
  next _ _ := .finish

/-- Roster of the `g.P` consumer CTAs on rank `r`. -/
def rankRoster (g : Geo) (r : Fin g.R) : List Agent :=
  (List.finRange g.P).map (cons g r)

theorem rankRoster_length (g : Geo) (r : Fin g.R) : (rankRoster g r).length = g.P := by
  simp [rankRoster]

theorem rankRoster_nodup (g : Geo) (r : Fin g.R) : (rankRoster g r).Nodup := by
  unfold rankRoster
  refine (List.nodup_finRange g.P).map ?_
  intro p₁ p₂ h
  exact (cons_inj h).2

theorem mem_rankRoster_iff (g : Geo) (r : Fin g.R) (a : Agent) :
    a ∈ rankRoster g r ↔ ∃ p : Fin g.P, a = cons g r p := by
  simp only [rankRoster, List.mem_map, List.mem_finRange, true_and, eq_comm]

theorem cons_mem_rankRoster (g : Geo) (r : Fin g.R) (p : Fin g.P) :
    cons g r p ∈ rankRoster g r :=
  (mem_rankRoster_iff g r (cons g r p)).mpr ⟨p, rfl⟩

/-- Single-counter grid-barrier roster for each rank `r : Fin g.R`. -/
def gridRoster (g : Geo) : Counter → Option (List Agent)
  | .rendezvous r =>
      if hr : r < g.R then some (rankRoster g ⟨r, hr⟩) else none
  | _ => none

/-- Decode an agent into either a consumer `(r, p)` or a producer `(r, ch, k)`. -/
def decodeAgent (g : Geo) : Agent → Option ((Fin g.R × Fin g.P) ⊕ (Fin g.R × Fin g.C × Fin g.K))
  | .cta ⟨r, [coord]⟩ =>
      if hr : r < g.R then
        if hp : coord < g.P then
          some (.inl (⟨r, hr⟩, ⟨coord, hp⟩))
        else
          let rem := coord - g.P
          if hrem : rem < g.C * g.K then
            some (.inr (⟨r, hr⟩,
              ⟨rem / g.K, (Nat.div_lt_iff_lt_mul g.hK).mpr hrem⟩,
              ⟨rem % g.K, Nat.mod_lt rem g.hK⟩))
          else none
      else none
  | _ => none

theorem decodeAgent_cons (g : Geo) (r : Fin g.R) (p : Fin g.P) :
    decodeAgent g (cons g r p) = some (.inl (r, p)) := by
  simp [decodeAgent, cons, r.isLt, p.isLt]

theorem decodeAgent_prod (g : Geo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    decodeAgent g (prod g r ch k) = some (.inr (r, ch, k)) := by
  have hnotp : ¬ g.P + ch.val * g.K + k.val < g.P := by omega
  have hsub : g.P + ch.val * g.K + k.val - g.P = ch.val * g.K + k.val := by omega
  have hlt : ch.val * g.K + k.val < g.C * g.K := by
    have h1 : (ch.val + 1) * g.K ≤ g.C * g.K := Nat.mul_le_mul_right g.K ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hdiv : (ch.val * g.K + k.val) / g.K = ch.val := by
    rw [Nat.mul_comm, Nat.mul_add_div g.hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hmod : (ch.val * g.K + k.val) % g.K = k.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  unfold decodeAgent prod
  simp only [r.isLt, ↓reduceDIte, hnotp, hsub, hlt, hdiv, hmod]

theorem decodeAgent_eq_inl_iff (g : Geo) (a : Agent) (r : Fin g.R) (p : Fin g.P) :
    decodeAgent g a = some (.inl (r, p)) ↔ a = cons g r p := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [decodeAgent] at h
      | cons coord rest =>
        cases rest with
        | cons _ _ => simp [decodeAgent] at h
        | nil =>
          dsimp only [decodeAgent] at h
          split_ifs at h with hr hp hrem
          · simp only [Option.some.injEq, Sum.inl.injEq, Prod.mk.injEq] at h
            rcases h with ⟨h1, h2⟩
            have hr' : rk = r.val := congrArg Fin.val h1
            have hp' : coord = p.val := congrArg Fin.val h2
            subst hr'; subst hp'; rfl
          · simp at h
    | _ => simp [decodeAgent] at h
  · rintro rfl; exact decodeAgent_cons g r p

theorem decodeAgent_eq_inr_iff (g : Geo) (a : Agent) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    decodeAgent g a = some (.inr (r, ch, k)) ↔ a = prod g r ch k := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [decodeAgent] at h
      | cons coord rest =>
        cases rest with
        | cons _ _ => simp [decodeAgent] at h
        | nil =>
          dsimp only [decodeAgent] at h
          split_ifs at h with hr hp hrem
          · simp at h
          · simp only [Option.some.injEq, Sum.inr.injEq, Prod.mk.injEq] at h
            rcases h with ⟨h1, h2, h3⟩
            have hr' : rk = r.val := congrArg Fin.val h1
            have hch' : (coord - g.P) / g.K = ch.val := congrArg Fin.val h2
            have hk' : (coord - g.P) % g.K = k.val := congrArg Fin.val h3
            have hcoord : coord = g.P + ch.val * g.K + k.val := by
              have hdm := (Nat.div_add_mod' (coord - g.P) g.K).symm
              rw [hch', hk'] at hdm
              omega
            subst hr'; subst hcoord; rfl
    | _ => simp [decodeAgent] at h
  · rintro rfl; exact decodeAgent_prod g r ch k

/-- Parametric multi-rank D5 `Dist.Launch`. -/
noncomputable def multiRankLaunch (g : Geo) (cfg : LaunchCfg) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites) : Launch (PC g) where
  symm := isSymm
  reach := reach
  gridRank _ := 1
  roster := gridRoster g
  abstractInitial _ := 0
  cells := w
  start a :=
    match decodeAgent g a with
    | some (.inl _) => some (.consGemmWait (chZero g))
    | some (.inr (_, ch, _)) => some (.prodStore ch)
    | none => none
  program a :=
    match decodeAgent g a with
    | some (.inl (r, p)) => consProg g cfg r p
    | some (.inr (r, ch, k)) => prodProg g cfg inp r ch k
    | none => idleProg g a

/-- Repaired parametric multi-rank D5 `Dist.Launch`. -/
noncomputable abbrev repMultiRankLaunch (g : Geo) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites) : Launch (PC g) :=
  multiRankLaunch g repCfg inp reach w

@[simp] theorem start_cons (g : Geo) (cfg : LaunchCfg) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites) (r : Fin g.R) (p : Fin g.P) :
    (multiRankLaunch g cfg inp reach w).start (cons g r p) = some (.consGemmWait (chZero g)) := by
  simp [multiRankLaunch, decodeAgent_cons]

@[simp] theorem start_prod (g : Geo) (cfg : LaunchCfg) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (multiRankLaunch g cfg inp reach w).start (prod g r ch k) = some (.prodStore ch) := by
  simp [multiRankLaunch, decodeAgent_prod]

@[simp] theorem program_cons (g : Geo) (cfg : LaunchCfg) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites) (r : Fin g.R) (p : Fin g.P) :
    (multiRankLaunch g cfg inp reach w).program (cons g r p) = consProg g cfg r p := by
  simp [multiRankLaunch, decodeAgent_cons]

@[simp] theorem program_prod (g : Geo) (cfg : LaunchCfg) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (multiRankLaunch g cfg inp reach w).program (prod g r ch k) = prodProg g cfg inp r ch k := by
  simp [multiRankLaunch, decodeAgent_prod]

/-- Full postcondition of the repaired multi-rank D5 launch:
1. Every destination rank, token, chunk, and column matches signed S7.3 `Reference.output`;
2. Every rank's `symm_reduce_buffer` holds the exact local top-k sum;
3. Every rank's `grouped_gemm_out` holds the exact producer input;
4. Every rank and chunk's `gemm_counter` is reset to `0`;
5. Every rank and chunk's `gemm_done_flag` and `topk_done_ptr` equal `1`;
6. Every cell outside `WrittenByMultiRank g` keeps its initial value. -/
def multiRankPost (g : Geo) (inp : Inputs g) (init : DistState) (final : Config (PC g)) : Prop :=
  (∀ r t ch p,
    final.mem.cell (outCell g r.val t.val ch.val p.val) =
      MemCell.real (expectedOutput g inp r t ch p)) ∧
  (∀ r t ch p,
    final.mem.cell (reduceCell g r.val t.val ch.val p.val) =
      MemCell.real (∑ k : Fin g.K, inp r t k ch p)) ∧
  (∀ r t k ch p,
    final.mem.cell (gemmCell g r.val t.val k.val ch.val p.val) =
      MemCell.real (inp r t k ch p)) ∧
  (∀ (r : Fin g.R) (ch : Fin g.C), final.mem.cell (cntCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin g.R) (ch : Fin g.C), final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ (r : Fin g.R) (ch : Fin g.C), final.mem.cell (topkDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ q : Addr, ¬ WrittenByMultiRank g q → final.mem.cell q = init.cell q)

/-! ### Section 4: Unconditional 7-field `SoundLaunch` (`multiRank_sound`) -/

/-- Fine-grained execution stage of a consumer CTA `cons g r p` in the repaired launch. -/
inductive ConsStage (g : Geo) where
  | initReady
  | gemmWaitWait (ch : Fin g.C)
  | localRedReady (ch : Fin g.C)
  | preArrWait (ch : Fin g.C)
  | preWaitReady (ch : Fin g.C)
  | preWaitWait (ch : Fin g.C)
  | pubReady (ch : Fin g.C)
  | pubWait (ch : Fin g.C)
  | pollReady (ch : Fin g.C) (peer : Fin g.R)
  | pollWait (ch : Fin g.C) (peer : Fin g.R)
  | postArrReady (ch : Fin g.C)
  | postArrWait (ch : Fin g.C)
  | postWaitReady (ch : Fin g.C)
  | postWaitWait (ch : Fin g.C)
  | arReady (ch : Fin g.C)
  | done

/-- Chunk stride in the linear rank of `ConsStage g`. -/
def chunkStride (g : Geo) : Nat := 12 + 2 * g.R

/-- Strictly monotone progress rank of a consumer stage (`0 .. 1 + g.C * chunkStride g`). -/
def ConsStage.rank {g : Geo} : ConsStage g → Nat
  | .initReady => 0
  | .gemmWaitWait ch => 1 + ch.val * chunkStride g + 0
  | .localRedReady ch => 1 + ch.val * chunkStride g + 1
  | .preArrWait ch => 1 + ch.val * chunkStride g + 2
  | .preWaitReady ch => 1 + ch.val * chunkStride g + 3
  | .preWaitWait ch => 1 + ch.val * chunkStride g + 4
  | .pubReady ch => 1 + ch.val * chunkStride g + 5
  | .pubWait ch => 1 + ch.val * chunkStride g + 6
  | .pollReady ch peer => 1 + ch.val * chunkStride g + (7 + 2 * peer.val)
  | .pollWait ch peer => 1 + ch.val * chunkStride g + (8 + 2 * peer.val)
  | .postArrReady ch => 1 + ch.val * chunkStride g + (7 + 2 * g.R)
  | .postArrWait ch => 1 + ch.val * chunkStride g + (8 + 2 * g.R)
  | .postWaitReady ch => 1 + ch.val * chunkStride g + (9 + 2 * g.R)
  | .postWaitWait ch => 1 + ch.val * chunkStride g + (10 + 2 * g.R)
  | .arReady ch => 1 + ch.val * chunkStride g + (11 + 2 * g.R)
  | .done => 1 + g.C * chunkStride g

/-- Number of barrier arrivals made by a consumer CTA at stage `st` (`0 .. 2 * g.C`). -/
def ConsStage.arrCount {g : Geo} : ConsStage g → Nat
  | .initReady => 0
  | .gemmWaitWait ch | .localRedReady ch | .preArrWait ch => 2 * ch.val
  | .preWaitReady ch | .preWaitWait ch | .pubReady ch | .pubWait ch
  | .pollReady ch _ | .pollWait ch _ | .postArrReady ch | .postArrWait ch => 2 * ch.val + 1
  | .postWaitReady ch | .postWaitWait ch | .arReady ch => 2 * ch.val + 2
  | .done => 2 * g.C

/-- Expected cursor of `cons g r p` at `st : ConsStage g` in the repaired launch. -/
def ConsAt (g : Geo) (r : Fin g.R) (p : Fin g.P) (cur : Option (Cursor (PC g))) :
    ConsStage g → Prop
  | .initReady => cur = some (.ready (.consGemmWait (chZero g)))
  | .gemmWaitWait ch => cur = some (.waiting (consGemmWaitEmit g r p ch) [] fun _ => .consLocalReduce ch)
  | .localRedReady ch => cur = some (.ready (.consLocalReduce ch))
  | .preArrWait ch => cur = some (.waiting (consBarArriveEmit g r p) [] fun _ => .consPreWait ch)
  | .preWaitReady ch => cur = some (.ready (.consPreWait ch))
  | .preWaitWait ch => cur = some (.waiting (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)) []
      fun _ => if p = pZero g then .consPublish ch else .consPostArrive ch)
  | .pubReady ch => p = pZero g ∧ cur = some (.ready (.consPublish ch))
  | .pubWait ch => p = pZero g ∧ cur = some (.waiting (consPublishEmit g r ch) []
      fun _ => .consPoll ch (rZero g))
  | .pollReady ch peer => p = pZero g ∧ cur = some (.ready (.consPoll ch peer))
  | .pollWait ch peer => p = pZero g ∧ cur = some (.waiting (consPollEmit g r ch peer) [] fun _ =>
      if h : peer.val + 1 < g.R then .consPoll ch ⟨peer.val + 1, h⟩ else .consPostArrive ch)
  | .postArrReady ch => cur = some (.ready (.consPostArrive ch))
  | .postArrWait ch => cur = some (.waiting (consBarArriveEmit g r p) [] fun _ => .consPostWait ch)
  | .postWaitReady ch => cur = some (.ready (.consPostWait ch))
  | .postWaitWait ch => cur = some (.waiting (consBarWaitEmit g r p ((2 * ch.val + 2) * g.P)) []
      fun _ => .consAllReduce ch)
  | .arReady ch => cur = some (.ready (.consAllReduce ch))
  | .done => cur = none

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem roster_append_nonbarrier {P : Type} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (h : RosterDiscipline l tr)
    (hnb : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧
      (∀ cmp n m, x.2 ≠ .wait c cmp n m)) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have hpre : tr = pre ∧ x = y := by simpa using heq
    rcases hpre with ⟨rfl, rfl⟩
    refine ⟨fun b hb hbc => False.elim ((hnb c hc).1 b hb hbc),
            fun cmp n m _ hw _ => False.elim ((hnb c hc).2 cmp n m hw)⟩
  | append_singleton rest last =>
    have hpair : tr = pre ++ y :: rest ∧ x = last := by
      have h1 : tr ++ [x] = (pre ++ y :: rest) ++ [last] := by
        rw [List.append_assoc, List.cons_append]; exact heq
      exact ⟨(List.append_inj_left' h1 rfl), List.singleton_injective (List.append_inj_right' h1 rfl)⟩
    exact h pre y rest hpair.1 c hc

private theorem roster_append_event {P : Type} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (h : RosterDiscipline l tr)
    (hlast : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have hpre : tr = pre ∧ x = y := by simpa using heq
    rcases hpre with ⟨rfl, rfl⟩
    exact hlast c hc
  | append_singleton rest last =>
    have hpair : tr = pre ++ y :: rest ∧ x = last := by
      have h1 : tr ++ [x] = (pre ++ y :: rest) ++ [last] := by
        rw [List.append_assoc, List.cons_append]; exact heq
      exact ⟨(List.append_inj_left' h1 rfl), List.singleton_injective (List.append_inj_right' h1 rfl)⟩
    exact h pre y rest hpair.1 c hc

private theorem arrivals_append_one (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c +
        if decide (x.1 = who ∧ x.2.bump?.map Bump.counter = some c) then 1 else 0 := by
  unfold Trace.arrivals
  rw [List.countP_append, List.countP_cons, List.countP_nil]
  split_ifs <;> omega

private theorem trace_append_seg (h : History) (a : Agent) (rs ws : Set Addr) :
    (h ++ [Occurrence.segment a rs ws]).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  simp [Occurrence.event?]

private theorem trace_append_issued (h : History) (a : Agent) (e : Emission) :
    (h ++ [Occurrence.issued a e]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ [(e.actor, e.event)] := by
  simp [Occurrence.event?]

/-- Memory-independent control invariant proving `RosterDiscipline`, `nestedPath`, and
`uniqueThreadPath` from ANY initial `DistState`. -/
private structure ControlInv (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    (s : Config (PC g)) : Prop where
  pendingNil : s.pending = []
  otherNone : ∀ a, decodeAgent g a = none → s.pc a = none
  prodForm : ∀ (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K),
    s.pc (prod g r ch k) = none ∨
    (∃ pc, s.pc (prod g r ch k) = some (.ready pc)) ∨
    (∃ cont, s.pc (prod g r ch k) = some (.waiting (prodCounterEmit true g r ch k) [] cont)) ∨
    (∃ cont, s.pc (prod g r ch k) = some (.waiting (prodPublishEmit g r ch k) [] cont))
  consStage : ∀ (r : Fin g.R) (p : Fin g.P), ∃ st : ConsStage g,
    ConsAt g r p (s.pc (cons g r p)) st ∧
    Trace.arrivals s.trace (cons g r p) (gridBar r) = st.arrCount ∧
    (∀ k, 1 ≤ k → k < st.arrCount ∨ (k = st.arrCount ∧
        match st with
        | .preWaitReady _ | .preWaitWait _ | .postWaitReady _ | .postWaitWait _ => False
        | _ => True) →
      (cons g r p, .wait (gridBar r) .ge (k * g.P) (.atomic .gpu .acquire)) ∈ s.trace)
  ownCta : ∀ occ ∈ s.history, ∀ a, occ.program? = some a → occ.owner = a ∧ ∃ c, a = .cta c
  roster : RosterDiscipline (repMultiRankLaunch g inp reach w) s.trace

private theorem controlInv_init (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) :
    ControlInv g inp reach w ((repMultiRankLaunch g inp reach w).initial init) where
  pendingNil := rfl
  otherNone a hnone := by
    simp [Launch.initial, repMultiRankLaunch, multiRankLaunch, hnone]
  prodForm r ch k := Or.inr (Or.inl ⟨.prodStore ch, by simp only [Launch.initial, repMultiRankLaunch, start_prod, Option.map_some]⟩)
  consStage r p := by
    refine ⟨.initReady, ?_, by simp [Launch.initial, Machine.trace, Trace.arrivals, ConsStage.arrCount], ?_⟩
    · simp only [ConsAt, Launch.initial, repMultiRankLaunch, start_cons, Option.map_some]
    · intro k hk hlt
      simp only [ConsStage.arrCount] at hlt
      omega
  ownCta _ hmem := by simp [Launch.initial] at hmem
  roster pre x post heq := by simp [Launch.initial, Machine.trace] at heq

private theorem fireGroup_single_inv {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] final vs) :
    ∃ m' pend' v,
      Fire l m e m' pend' v ∧
      final = { mem := m', history := m.history ++ [.issued a e], pending := pend' } ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ hf rest =>
    cases rest with
    | nil => exact ⟨_, _, _, hf, rfl, rfl⟩

private theorem controlInv_step {g : Geo} {inp : Inputs g} {reach : ShmemReach} {w : CellWrites}
    {s u : Config (PC g)} {c : Choice}
    (hi : ControlInv g inp reach w s) (hs : step (repMultiRankLaunch g inp reach w) s c u) :
    ControlInv g inp reach w u := by
  cases hs with
  | deliver hout => simp [hi.pendingNil] at hout
  | @segment a pc seg m' atPC hsegDef hown _ _ =>
    have htr : (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)]).filterMap
        Occurrence.event? = s.trace := trace_append_seg s.history a _ _
    have hownCta : ∀ occ ∈ s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)],
        ∀ a', occ.program? = some a' → occ.owner = a' ∧ ∃ ct, a' = .cta ct := by
      intro occ hmem a' hp
      rcases List.mem_append.mp hmem with h1 | h2
      · exact hi.ownCta occ h1 a' hp
      · simp only [List.mem_singleton] at h2; subst h2
        simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        refine ⟨rfl, ?_⟩
        cases hdec : decodeAgent g a with
        | none => simp [hi.otherNone a hdec] at atPC
        | some res =>
          rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
          · rw [(decodeAgent_eq_inl_iff g a r p).mp hdec]; exact ⟨⟨r.val, [p.val]⟩, rfl⟩
          · rw [(decodeAgent_eq_inr_iff g a r ch k).mp hdec]
            exact ⟨⟨r.val, [g.P + ch.val * g.K + k.val]⟩, rfl⟩
    cases hdec : decodeAgent g a with
    | none => simp [hi.otherNone a hdec] at atPC
    | some res =>
      rcases res with ⟨r₀, p₀⟩ | ⟨r₀, ch₀, k₀⟩
      · have ha : a = cons g r₀ p₀ := (decodeAgent_eq_inl_iff g a r₀ p₀).mp hdec
        subst ha
        obtain ⟨st, hAt, hArr, hWaits⟩ := hi.consStage r₀ p₀
        have hOther : ∀ b, decodeAgent g b = none →
            Function.update s.pc (cons g r₀ p₀)
              (((repMultiRankLaunch g inp reach w).program (cons g r₀ p₀)).next pc s.mem).cursor b = none := by
          intro b hb
          rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
          exact hi.otherNone b hb
        have hProd : ∀ r ch k,
            Function.update s.pc (cons g r₀ p₀)
              (((repMultiRankLaunch g inp reach w).program (cons g r₀ p₀)).next pc s.mem).cursor
                (prod g r ch k) = s.pc (prod g r ch k) := fun r ch k =>
          Function.update_of_ne (prod_ne_cons r ch k r₀ p₀) _ _
        have mk_inv : ∀ st' : ConsStage g,
            ConsAt g r₀ p₀
              (((repMultiRankLaunch g inp reach w).program (cons g r₀ p₀)).next pc s.mem).cursor st' →
            st'.arrCount = st.arrCount →
            (∀ k, 1 ≤ k → k < st'.arrCount ∨ (k = st'.arrCount ∧
                match st' with
                | .preWaitReady _ | .preWaitWait _ | .postWaitReady _ | .postWaitWait _ => False
                | _ => True) →
              (cons g r₀ p₀, .wait (gridBar r₀) .ge (k * g.P) (.atomic .gpu .acquire)) ∈ s.trace) →
            ControlInv g inp reach w
              { s with
                mem := m'
                history := s.history ++ [.segment (cons g r₀ p₀) (seg.reads s.mem) (seg.writes s.mem)]
                pc := Function.update s.pc (cons g r₀ p₀)
                  (((repMultiRankLaunch g inp reach w).program (cons g r₀ p₀)).next pc s.mem).cursor } := by
          intro st' hAt' hArr' hW'
          refine ⟨hi.pendingNil, hOther, fun r ch k => ?_, fun r p => ?_, hownCta, ?_⟩
          · dsimp only; rw [hProd]; exact hi.prodForm r ch k
          · by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              refine ⟨st', by dsimp only; rw [Function.update_self]; exact hAt', ?_, ?_⟩
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, hArr, hArr']
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact hW' k hk hcond
            · have hne : cons g r p ≠ cons g r₀ p₀ := fun h => heq (cons_inj h)
              obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
              refine ⟨st1, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne hne]; exact hAt1
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr]; exact hArr1
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact hW1 k hk hcond
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]; exact hi.roster
        cases st with
        | initReady =>
          rw [hAt] at atPC; cases Option.some.inj atPC
          refine mk_inv (.gemmWaitWait (chZero g)) ?_ rfl (fun k hk hcond => ?_)
          · simp [ConsAt, repMultiRankLaunch, consProg, Next.cursor]
          · simp [ConsStage.arrCount, chZero] at hcond; omega
        | gemmWaitWait ch | preArrWait ch | preWaitWait ch | postArrWait ch | postWaitWait ch =>
          rw [hAt] at atPC; cases atPC
        | pubWait ch | pollWait ch _ =>
          rw [hAt.2] at atPC; cases atPC
        | done => rw [hAt] at atPC; cases atPC
        | localRedReady ch =>
          rw [hAt] at atPC; cases Option.some.inj atPC
          refine mk_inv (.preArrWait ch) ?_ rfl (fun k hk hcond => hWaits k hk hcond)
          simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor]
        | preWaitReady ch =>
          rw [hAt] at atPC; cases Option.some.inj atPC
          refine mk_inv (.preWaitWait ch) ?_ rfl (fun k hk hcond => hWaits k hk hcond)
          simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor]
        | pubReady ch =>
          rw [hAt.2] at atPC; cases Option.some.inj atPC
          refine mk_inv (.pubWait ch) ?_ rfl (fun k hk hcond => hWaits k hk hcond)
          have hRpos : 0 < g.R := by have := g.hR; omega
          simp [ConsAt, repMultiRankLaunch, consProg, repCfg, effPollLimit, hAt.1, hRpos, Next.cursor]
        | pollReady ch peer =>
          rw [hAt.2] at atPC; cases Option.some.inj atPC
          refine mk_inv (.pollWait ch peer) ?_ rfl (fun k hk hcond => hWaits k hk hcond)
          simp [ConsAt, repMultiRankLaunch, consProg, repCfg, effPollLimit, hAt.1, Next.cursor]
        | postArrReady ch =>
          rw [hAt] at atPC; cases Option.some.inj atPC
          refine mk_inv (.postArrWait ch) ?_ rfl (fun k hk hcond => hWaits k hk hcond)
          simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor]
        | postWaitReady ch =>
          rw [hAt] at atPC; cases Option.some.inj atPC
          refine mk_inv (.postWaitWait ch) ?_ rfl (fun k hk hcond => hWaits k hk hcond)
          simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor]
        | arReady ch =>
          rw [hAt] at atPC; cases Option.some.inj atPC
          by_cases hnext : ch.val + 1 < g.C
          · refine mk_inv (.gemmWaitWait ⟨ch.val + 1, hnext⟩) ?_ ?_ (fun k hk hcond => ?_)
            · simp [ConsAt, repMultiRankLaunch, consProg, hnext, Next.cursor]
            · simp [ConsStage.arrCount]; omega
            · apply hWaits k hk
              simp only [ConsStage.arrCount] at hcond ⊢
              rcases hcond with hlt | ⟨heq, _⟩
              · exact Or.inl (by omega)
              · exact Or.inr ⟨by omega, trivial⟩
          · refine mk_inv .done ?_ ?_ (fun k hk hcond => ?_)
            · simp [ConsAt, repMultiRankLaunch, consProg, hnext, Next.cursor]
            · simp [ConsStage.arrCount]; omega
            · apply hWaits k hk
              simp only [ConsStage.arrCount] at hcond ⊢
              rcases hcond with hlt | ⟨heq, _⟩
              · exact Or.inl (by omega)
              · exact Or.inr ⟨by omega, trivial⟩
      · have ha : a = prod g r₀ ch₀ k₀ := (decodeAgent_eq_inr_iff g a r₀ ch₀ k₀).mp hdec
        subst ha
        refine ⟨hi.pendingNil, ?_, ?_, ?_, hownCta, ?_⟩
        · intro b hb
          dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
          exact hi.otherNone b hb
        · intro r ch k
          by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            dsimp only; rw [Function.update_self]
            simp only [repMultiRankLaunch, program_prod]
            cases pc with
            | prodStore ch' =>
              simp only [prodProg, repCfg]
              split_ifs
              · exact Or.inr (Or.inr (Or.inl ⟨_, rfl⟩))
              · exact Or.inl rfl
            | prodPublish ch' =>
              simp only [prodProg]
              split_ifs
              · exact Or.inr (Or.inr (Or.inr ⟨_, rfl⟩))
              · exact Or.inl rfl
            | _ => exact Or.inl rfl
          · have hne : prod g r ch k ≠ prod g r₀ ch₀ k₀ := fun h => heq (prod_inj h)
            dsimp only; rw [Function.update_of_ne hne]; exact hi.prodForm r ch k
        · intro r p
          obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
          refine ⟨st1, ?_, ?_, ?_⟩
          · dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]; exact hAt1
          · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
            rw [htr]; exact hArr1
          · intro k hk hcond
            change _ ∈ (s.history ++ _).filterMap _
            rw [htr]; exact hW1 k hk hcond
        · change RosterDiscipline _ ((s.history ++ _).filterMap _)
          rw [htr]; exact hi.roster
  | @fire a e rest cont final vs atPC _ fg =>
    cases hdec : decodeAgent g a with
    | none => simp [hi.otherNone a hdec] at atPC
    | some res =>
      rcases res with ⟨r₀, p₀⟩ | ⟨r₀, ch₀, k₀⟩
      · have ha : a = cons g r₀ p₀ := (decodeAgent_eq_inl_iff g a r₀ p₀).mp hdec
        subst ha
        obtain ⟨st, hAt, hArr, hWaits⟩ := hi.consStage r₀ p₀
        have mk_fire_nonbar : ∀ (st' : ConsStage g) (m' : DistState) (v : Option MemCell),
            final = { mem := m', history := s.history ++ [.issued (cons g r₀ p₀) e], pending := [] } →
            vs = [v] →
            e.actor = cons g r₀ p₀ →
            (∀ c, c.IsBarrier →
              (∀ b, e.event.bump? = some b → b.counter ≠ c) ∧
              (∀ cmp n m, e.event ≠ .wait c cmp n m)) →
            ConsAt g r₀ p₀ (some (.ready (cont [v]))) st' →
            st'.arrCount = st.arrCount →
            (∀ k, 1 ≤ k → k < st'.arrCount ∨ (k = st'.arrCount ∧
                match st' with
                | .preWaitReady _ | .preWaitWait _ | .postWaitReady _ | .postWaitWait _ => False
                | _ => True) →
              (cons g r₀ p₀, .wait (gridBar r₀) .ge (k * g.P) (.atomic .gpu .acquire)) ∈ s.trace) →
            ControlInv g inp reach w
              { final with pc := Function.update s.pc (cons g r₀ p₀) (some (.ready (cont vs))) } := by
          intro st' m' v hfin hvs hact hnb hAt' hArrEq hW'
          subst hfin; subst hvs
          have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) e]).filterMap Occurrence.event? =
              s.trace ++ [(e.actor, e.event)] := trace_append_issued s.history _ _
          have hZeroBump : ∀ r : Fin g.R, ∀ p : Fin g.P,
              ¬ (e.actor = cons g r p ∧ e.event.bump?.map Bump.counter = some (gridBar r)) := by
            intro r p ⟨_, hb⟩
            cases hbe : e.event.bump? with
            | none => simp [hbe] at hb
            | some b =>
              simp [hbe] at hb
              exact (hnb (gridBar r) trivial).1 b hbe hb
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          · intro r ch k
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]
            exact hi.prodForm r ch k
          · intro r p
            by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              refine ⟨st', by simp [hAt'], ?_, ?_⟩
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one, if_neg (by simpa [decide_eq_true_eq] using hZeroBump r p), Nat.add_zero, hArr, hArrEq]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact List.mem_append_left _ (hW' k hk hcond)
            · have hne : cons g r p ≠ cons g r₀ p₀ := fun h => heq (cons_inj h)
              obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
              refine ⟨st1, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne hne]; exact hAt1
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one, if_neg (by simpa [decide_eq_true_eq] using hZeroBump r p), Nat.add_zero]
                exact hArr1
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨hact, ⟨r₀.val, [p₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]; exact roster_append_nonbarrier hi.roster hnb
        cases st with
        | initReady | localRedReady _ | preWaitReady _ | postArrReady _ | postWaitReady _ | arReady _ =>
          rw [hAt] at atPC; cases atPC
        | pubReady _ | pollReady _ _ => rw [hAt.2] at atPC; cases atPC
        | done => rw [hAt] at atPC; cases atPC
        | gemmWaitWait ch =>
          rw [hAt] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          refine mk_fire_nonbar (.localRedReady ch) s.mem _ (by simpa [hi.pendingNil] using hfin) hvs
            rfl (fun c hc => ⟨fun b hb => by simp [consGemmWaitEmit, Event.bump?] at hb,
              fun cmp n m hw => by
                simp only [consGemmWaitEmit, Event.wait.injEq] at hw
                rcases hw with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hc⟩)
            rfl rfl (fun k hk hcond => hWaits k hk hcond)
        | pubWait ch =>
          rw [hAt.2] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          refine mk_fire_nonbar (.pollReady ch (rZero g)) _ none (by simpa [hi.pendingNil] using hfin) hvs
            (by simp [consPublishEmit, hAt.1])
            (fun c _ => ⟨fun b hb => by simp [consPublishEmit, Event.bump?] at hb,
              fun cmp n m hw => by simp [consPublishEmit] at hw⟩)
            ⟨hAt.1, rfl⟩ rfl (fun k hk hcond => hWaits k hk hcond)
        | pollWait ch peer =>
          rw [hAt.2] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          by_cases hnext : peer.val + 1 < g.R
          · refine mk_fire_nonbar (.pollReady ch ⟨peer.val + 1, hnext⟩) s.mem _
              (by simpa [hi.pendingNil] using hfin) hvs (by simp [consPollEmit, hAt.1])
              (fun c hc => ⟨fun b hb => by simp [consPollEmit, Event.bump?] at hb,
                fun cmp n m hw => by
                  simp only [consPollEmit, Event.wait.injEq] at hw
                  rcases hw with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hc⟩)
              ⟨hAt.1, by simp [hnext]⟩ rfl (fun k hk hcond => hWaits k hk hcond)
          · refine mk_fire_nonbar (.postArrReady ch) s.mem _
              (by simpa [hi.pendingNil] using hfin) hvs (by simp [consPollEmit, hAt.1])
              (fun c hc => ⟨fun b hb => by simp [consPollEmit, Event.bump?] at hb,
                fun cmp n m hw => by
                  simp only [consPollEmit, Event.wait.injEq] at hw
                  rcases hw with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hc⟩)
              (by simp [ConsAt, hnext]) rfl (fun k hk hcond => hWaits k hk hcond)
        | preArrWait ch =>
          rw [hAt] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          have hfin' : final = { mem := s.mem, history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)], pending := [] } := by
            simpa [hi.pendingNil] using hfin
          subst hfin'; subst hvs
          have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).filterMap
              Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)] :=
            trace_append_issued s.history _ _
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          · intro r ch' k
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch' k r₀ p₀)]
            exact hi.prodForm r ch' k
          · intro r p
            by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              refine ⟨.preWaitReady ch, by simp [ConsAt], ?_, ?_⟩
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                simp [consBarArriveEmit, Event.bump?, hArr, ConsStage.arrCount]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]
                simp only [ConsStage.arrCount, and_false, or_false] at hcond
                have hk' : k ≤ 2 * ch.val := by omega
                apply List.mem_append_left
                apply hWaits k hk
                simp only [ConsStage.arrCount]
                by_cases hlt : k < 2 * ch.val
                · exact Or.inl hlt
                · exact Or.inr ⟨by omega, trivial⟩
            · have hne : cons g r p ≠ cons g r₀ p₀ := fun h => heq (cons_inj h)
              obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
              refine ⟨st1, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne hne]; exact hAt1
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                have hne' : cons g r₀ p₀ ≠ cons g r p := hne.symm
                simp [hne', hArr1]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨rfl, ⟨r₀.val, [p₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]
            refine roster_append_event hi.roster fun c _ => ⟨?_, fun _ _ _ _ hw => by simp [consBarArriveEmit] at hw⟩
            intro b hb hbc
            simp only [consBarArriveEmit, Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            refine ⟨rankRoster g r₀, .atomic .gpu .release,
              by simp [repMultiRankLaunch, multiRankLaunch, gridRoster, gridBar, r₀.isLt],
              rankRoster_nodup g r₀, rfl, cons_mem_rankRoster g r₀ p₀, rfl, ?_⟩
            rw [hArr]
            simp only [ConsStage.arrCount]
            by_cases h0 : ch.val = 0
            · left; omega
            · right
              refine ⟨.atomic .gpu .acquire, ?_⟩
              rw [rankRoster_length]
              exact hWaits (2 * ch.val) (by omega) (Or.inr ⟨rfl, trivial⟩)
        | postArrWait ch =>
          rw [hAt] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          have hfin' : final = { mem := s.mem, history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)], pending := [] } := by
            simpa [hi.pendingNil] using hfin
          subst hfin'; subst hvs
          have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).filterMap
              Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)] :=
            trace_append_issued s.history _ _
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          · intro r ch' k
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch' k r₀ p₀)]
            exact hi.prodForm r ch' k
          · intro r p
            by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              refine ⟨.postWaitReady ch, by simp [ConsAt], ?_, ?_⟩
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                simp [consBarArriveEmit, Event.bump?, hArr, ConsStage.arrCount]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]
                simp only [ConsStage.arrCount, and_false, or_false] at hcond
                apply List.mem_append_left
                apply hWaits k hk
                simp only [ConsStage.arrCount]
                by_cases hlt : k < 2 * ch.val + 1
                · exact Or.inl hlt
                · exact Or.inr ⟨by omega, trivial⟩
            · have hne : cons g r p ≠ cons g r₀ p₀ := fun h => heq (cons_inj h)
              obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
              refine ⟨st1, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne hne]; exact hAt1
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                have hne' : cons g r₀ p₀ ≠ cons g r p := hne.symm
                simp [hne', hArr1]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨rfl, ⟨r₀.val, [p₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]
            refine roster_append_event hi.roster fun c _ => ⟨?_, fun _ _ _ _ hw => by simp [consBarArriveEmit] at hw⟩
            intro b hb hbc
            simp only [consBarArriveEmit, Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            refine ⟨rankRoster g r₀, .atomic .gpu .release,
              by simp [repMultiRankLaunch, multiRankLaunch, gridRoster, gridBar, r₀.isLt],
              rankRoster_nodup g r₀, rfl, cons_mem_rankRoster g r₀ p₀, rfl, Or.inr ?_⟩
            refine ⟨.atomic .gpu .acquire, ?_⟩
            rw [hArr, rankRoster_length]
            exact hWaits (2 * ch.val + 1) (by omega) (Or.inr ⟨rfl, trivial⟩)
        | preWaitWait ch =>
          rw [hAt] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          have hfin' : final = { mem := s.mem, history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch.val + 1) * g.P))], pending := [] } := by
            simpa [hi.pendingNil] using hfin
          subst hfin'; subst hvs
          have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch.val + 1) * g.P))]).filterMap
              Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarWaitEmit g r₀ p₀ ((2 * ch.val + 1) * g.P)).event)] :=
            trace_append_issued s.history _ _
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          · intro r ch' k
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch' k r₀ p₀)]
            exact hi.prodForm r ch' k
          · intro r p
            by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              by_cases hp0 : p = pZero g
              · refine ⟨.pubReady ch, ⟨hp0, by simp [hp0]⟩, ?_, ?_⟩
                · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                  rw [htr, arrivals_append_one]
                  simp [consBarWaitEmit, Event.bump?, hArr, ConsStage.arrCount]
                · intro k hk hcond
                  change _ ∈ (s.history ++ _).filterMap _
                  rw [htr]
                  simp only [ConsStage.arrCount] at hcond
                  rcases hcond with hlt | ⟨rfl, _⟩
                  · exact List.mem_append_left _ (hWaits k hk (Or.inl hlt))
                  · exact List.mem_append_right _ (by simp [consBarWaitEmit])
              · refine ⟨.postArrReady ch, by simp [ConsAt, hp0], ?_, ?_⟩
                · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                  rw [htr, arrivals_append_one]
                  simp [consBarWaitEmit, Event.bump?, hArr, ConsStage.arrCount]
                · intro k hk hcond
                  change _ ∈ (s.history ++ _).filterMap _
                  rw [htr]
                  simp only [ConsStage.arrCount] at hcond
                  rcases hcond with hlt | ⟨rfl, _⟩
                  · exact List.mem_append_left _ (hWaits k hk (Or.inl hlt))
                  · exact List.mem_append_right _ (by simp [consBarWaitEmit])
            · have hne : cons g r p ≠ cons g r₀ p₀ := fun h => heq (cons_inj h)
              obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
              refine ⟨st1, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne hne]; exact hAt1
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                simp [consBarWaitEmit, Event.bump?, hArr1]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨rfl, ⟨r₀.val, [p₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]
            refine roster_append_event hi.roster fun c _ =>
              ⟨fun _ hb => by simp [consBarWaitEmit, Event.bump?] at hb, ?_⟩
            intro cmp n m members hw hros
            simp only [consBarWaitEmit, Event.wait.injEq] at hw
            rcases hw with ⟨rfl, rfl, rfl, rfl⟩
            simp only [repMultiRankLaunch, multiRankLaunch, gridRoster, gridBar, r₀.isLt,
              ↓reduceDIte, Option.some.injEq] at hros
            subst hros
            refine ⟨cons_mem_rankRoster g r₀ p₀, rfl, ?_, ?_⟩
            · rw [hArr]; simp [ConsStage.arrCount]
            · rw [hArr, rankRoster_length]; rfl
        | postWaitWait ch =>
          rw [hAt] at atPC
          cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          have hfin' : final = { mem := s.mem, history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch.val + 2) * g.P))], pending := [] } := by
            simpa [hi.pendingNil] using hfin
          subst hfin'; subst hvs
          have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch.val + 2) * g.P))]).filterMap
              Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarWaitEmit g r₀ p₀ ((2 * ch.val + 2) * g.P)).event)] :=
            trace_append_issued s.history _ _
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          · intro r ch' k
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch' k r₀ p₀)]
            exact hi.prodForm r ch' k
          · intro r p
            by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              refine ⟨.arReady ch, by simp [ConsAt], ?_, ?_⟩
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                simp [consBarWaitEmit, Event.bump?, hArr, ConsStage.arrCount]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]
                simp only [ConsStage.arrCount] at hcond
                rcases hcond with hlt | ⟨rfl, _⟩
                · exact List.mem_append_left _ (hWaits k hk (Or.inl hlt))
                · exact List.mem_append_right _ (by simp [consBarWaitEmit])
            · have hne : cons g r p ≠ cons g r₀ p₀ := fun h => heq (cons_inj h)
              obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
              refine ⟨st1, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne hne]; exact hAt1
              · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
                rw [htr, arrivals_append_one]
                simp [consBarWaitEmit, Event.bump?, hArr1]
              · intro k hk hcond
                change _ ∈ (s.history ++ _).filterMap _
                rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨rfl, ⟨r₀.val, [p₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]
            refine roster_append_event hi.roster fun c _ =>
              ⟨fun _ hb => by simp [consBarWaitEmit, Event.bump?] at hb, ?_⟩
            intro cmp n m members hw hros
            simp only [consBarWaitEmit, Event.wait.injEq] at hw
            rcases hw with ⟨rfl, rfl, rfl, rfl⟩
            simp only [repMultiRankLaunch, multiRankLaunch, gridRoster, gridBar, r₀.isLt,
              ↓reduceDIte, Option.some.injEq] at hros
            subst hros
            refine ⟨cons_mem_rankRoster g r₀ p₀, rfl, ?_, ?_⟩
            · rw [hArr]; simp [ConsStage.arrCount]
            · rw [hArr, rankRoster_length]; rfl
      · have ha : a = prod g r₀ ch₀ k₀ := (decodeAgent_eq_inr_iff g a r₀ ch₀ k₀).mp hdec
        subst ha
        rcases hi.prodForm r₀ ch₀ k₀ with hnone | ⟨_, hready⟩ | ⟨cont', hcnt⟩ | ⟨cont', hpub⟩
        · rw [hnone] at atPC; cases atPC
        · rw [hready] at atPC; cases atPC
        · rw [hcnt] at atPC; cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          rw [hi.pendingNil] at hfin; subst hfin; subst hvs
          have htr : (s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) (prodCounterEmit true g r₀ ch₀ k₀)]).filterMap
              Occurrence.event? = s.trace ++ [(prod g r₀ ch₀ k₀, (prodCounterEmit true g r₀ ch₀ k₀).event)] :=
            trace_append_issued s.history _ _
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
            exact hi.otherNone b hb
          · intro r ch k
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              dsimp only; rw [Function.update_self]; exact Or.inr (Or.inl ⟨_, rfl⟩)
            · have hne : prod g r ch k ≠ prod g r₀ ch₀ k₀ := fun h => heq (prod_inj h)
              dsimp only; rw [Function.update_of_ne hne]; exact hi.prodForm r ch k
          · intro r p
            obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
            refine ⟨st1, ?_, ?_, ?_⟩
            · dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]; exact hAt1
            · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
              rw [htr, arrivals_append_one]
              simp [prodCounterEmit, Event.bump?, hArr1]
            · intro k hk hcond
              change _ ∈ (s.history ++ _).filterMap _
              rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨rfl, ⟨r₀.val, [g.P + ch₀.val * g.K + k₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]
            exact roster_append_nonbarrier hi.roster fun _ _ =>
              ⟨fun _ hb => by simp [prodCounterEmit, Event.bump?] at hb,
               fun _ _ _ hw => by simp [prodCounterEmit] at hw⟩
        · rw [hpub] at atPC; cases Option.some.inj atPC
          obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
          cases hf
          rw [hi.pendingNil] at hfin; subst hfin; subst hvs
          have htr : (s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) (prodPublishEmit g r₀ ch₀ k₀)]).filterMap
              Occurrence.event? = s.trace ++ [(prod g r₀ ch₀ k₀, (prodPublishEmit g r₀ ch₀ k₀).event)] :=
            trace_append_issued s.history _ _
          refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
            exact hi.otherNone b hb
          · intro r ch k
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              dsimp only; rw [Function.update_self]; exact Or.inr (Or.inl ⟨_, rfl⟩)
            · have hne : prod g r ch k ≠ prod g r₀ ch₀ k₀ := fun h => heq (prod_inj h)
              dsimp only; rw [Function.update_of_ne hne]; exact hi.prodForm r ch k
          · intro r p
            obtain ⟨st1, hAt1, hArr1, hW1⟩ := hi.consStage r p
            refine ⟨st1, ?_, ?_, ?_⟩
            · dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]; exact hAt1
            · change Trace.arrivals ((s.history ++ _).filterMap _) _ _ = _
              rw [htr, arrivals_append_one]
              simp [prodPublishEmit, Event.bump?, hArr1]
            · intro k hk hcond
              change _ ∈ (s.history ++ _).filterMap _
              rw [htr]; exact List.mem_append_left _ (hW1 k hk hcond)
          · intro occ hmem a' hp
            rcases List.mem_append.mp hmem with h1 | h2
            · exact hi.ownCta occ h1 a' hp
            · simp only [List.mem_singleton] at h2; subst h2
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
              exact ⟨rfl, ⟨r₀.val, [g.P + ch₀.val * g.K + k₀.val]⟩, rfl⟩
          · change RosterDiscipline _ ((s.history ++ _).filterMap _)
            rw [htr]
            exact roster_append_nonbarrier hi.roster fun _ _ =>
              ⟨fun _ hb => by simp [prodPublishEmit, Event.bump?] at hb,
               fun _ _ _ hw => by simp [prodPublishEmit] at hw⟩

private theorem controlInv_run {g : Geo} {inp : Inputs g} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final) :
    ControlInv g inp reach w final := by
  have hgen : ∀ {s u sched}, ControlInv g inp reach w s →
      Run (repMultiRankLaunch g inp reach w) s sched u → ControlInv g inp reach w u := by
    intro s u sched hi hr
    induction hr with
    | nil => exact hi
    | cons hs _ ih => exact ih (controlInv_step hi hs)
  exact hgen (controlInv_init g inp reach w init) hrun

/-- Unconditional 7-field `SoundLaunch` for the repaired parametric multi-rank D5 launch,
including M2 `RosterDiscipline` across all `2 * g.C` cooperative grid barrier phases from
any initial `DistState`. -/
theorem multiRank_sound (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (repMultiRankLaunch g inp reach w) where
  localNext a := by
    intro pc σ τ _ _
    cases hdec : decodeAgent g a with
    | none => simp [repMultiRankLaunch, multiRankLaunch, hdec, idleProg]
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · simp only [repMultiRankLaunch, multiRankLaunch, hdec]
        cases pc <;> rfl
      · simp only [repMultiRankLaunch, multiRankLaunch, hdec]
        cases pc <;> rfl
  footprints a pc := by
    cases hdec : decodeAgent g a with
    | none => simpa [repMultiRankLaunch, multiRankLaunch, hdec, idleProg] using emptySeg_sound a
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · simp only [repMultiRankLaunch, multiRankLaunch, hdec]
        cases pc with
        | consLocalReduce ch' => exact consLocalReduceSeg_sound g r p ch'
        | consAllReduce ch' => exact consAllReduceSeg_sound g r p ch'
        | _ => exact emptySeg_sound (cons g r p)
      · simp only [repMultiRankLaunch, multiRankLaunch, hdec]
        cases pc with
        | prodStore ch' =>
          dsimp only [prodProg]; split_ifs
          · exact prodStoreSeg_sound g inp r ch k
          · exact emptySeg_sound (prod g r ch k)
        | prodReset ch' =>
          dsimp only [prodProg]; split_ifs
          · exact prodResetSeg_sound g r ch k
          · exact emptySeg_sound (prod g r ch k)
        | _ => exact emptySeg_sound (prod g r ch k)
  pidLength a c hstart hcta := by
    cases a with
    | cta ct =>
      simp only [Agent.cta?, Option.some.injEq] at hcta; subst hcta
      cases hdec : decodeAgent g (.cta ct) with
      | none => simp [repMultiRankLaunch, multiRankLaunch, hdec] at hstart
      | some res =>
        rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
        · have h := (decodeAgent_eq_inl_iff g (.cta ct) r p).mp hdec
          simp only [cons, Agent.cta.injEq] at h; rw [h]; rfl
        · have h := (decodeAgent_eq_inr_iff g (.cta ct) r ch k).mp hdec
          simp only [prod, Agent.cta.injEq] at h; rw [h]; rfl
    | group _ _ | thread _ _ _ =>
      simp [repMultiRankLaunch, multiRankLaunch, decodeAgent] at hstart
    | rank _ => simp [Agent.cta?] at hcta
  groups a pc s h t k hnext := by
    cases hdec : decodeAgent g a with
    | none => simp [repMultiRankLaunch, multiRankLaunch, hdec, idleProg] at hnext
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k'⟩
      · have ha : a = cons g r p := (decodeAgent_eq_inl_iff g a r p).mp hdec
        subst ha
        simp only [repMultiRankLaunch, program_cons] at hnext
        cases pc with
        | consGemmWait ch | consPreWait ch | consPostArrive ch | consPostWait ch =>
          simp only [consProg, Next.emitGroup.injEq] at hnext
          rcases hnext with ⟨rfl, rfl, _⟩
          exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
        | consLocalReduce ch =>
          simp only [consProg, repCfg, ↓reduceIte, Next.emitGroup.injEq] at hnext
          rcases hnext with ⟨rfl, rfl, _⟩
          exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
        | consPublish ch =>
          simp only [consProg, repCfg] at hnext
          by_cases hp0 : p = pZero g
          · simp only [hp0, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; simp only [consPublishEmit, hp0]; exact actor_within_self _⟩
          · simp [hp0] at hnext
        | consPoll ch peer =>
          simp only [consProg, repCfg] at hnext
          by_cases hp0 : p = pZero g
          · simp only [hp0, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; simp only [consPollEmit, hp0]; exact actor_within_self _⟩
          · simp [hp0] at hnext
        | consAllReduce ch =>
          simp only [consProg] at hnext
          by_cases hch : ch.val + 1 < g.C
          · simp only [hch, ↓reduceDIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
          · simp [hch] at hnext
        | _ => simp [consProg] at hnext
      · have ha : a = prod g r ch k' := (decodeAgent_eq_inr_iff g a r ch k').mp hdec
        subst ha
        simp only [repMultiRankLaunch, program_prod] at hnext
        cases pc with
        | prodStore ch' =>
          simp only [prodProg, repCfg] at hnext
          by_cases hch : ch' = ch
          · simp only [hch, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
          · simp [hch] at hnext
        | prodPublish ch' =>
          simp only [prodProg] at hnext
          by_cases hch : ch' = ch
          · simp only [hch, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
          · simp [hch] at hnext
        | _ => simp [prodProg] at hnext
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have hci := controlInv_run hrun
    have h1 := (hci.ownCta x hx a hpx).1
    have h2 := (hci.ownCta y hy a hpy).1
    rw [h1, h2]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f hrun x hx _ _ ct grp tid hox _ a _ hpx _ := by
    have hci := controlInv_run hrun
    obtain ⟨h1, ⟨ct', h2⟩⟩ := hci.ownCta x hx a hpx
    rw [h1, h2] at hox
    cases hox
  rosters s sched f hrun := (controlInv_run hrun).roster

/-! ### Section 5: Reachable-state invariant for the repaired multi-rank launch -/

/-- Fine-grained execution stage of producer CTA `prod g r ch k`. -/
inductive ProdStage where
  | storeReady
  | cntWait
  | doneReady
  | doneNonLast
  | pubReady
  | pubWait
  | resetReady
  | doneLast
  deriving DecidableEq

def ProdStage.passedStore : ProdStage → Bool
  | .storeReady => false
  | _ => true

def ProdStage.passedCnt : ProdStage → Bool
  | .storeReady | .cntWait => false
  | _ => true

def ProdStage.isLast : ProdStage → Bool
  | .pubReady | .pubWait | .resetReady | .doneLast => true
  | _ => false

def ProdStage.passedPub : ProdStage → Bool
  | .resetReady | .doneLast => true
  | _ => false

def ProdStage.isDone : ProdStage → Bool
  | .doneNonLast | .doneLast => true
  | _ => false

def ProdStage.rem : ProdStage → Nat
  | .storeReady => 5
  | .cntWait => 4
  | .doneReady => 1
  | .doneNonLast => 0
  | .pubReady => 3
  | .pubWait => 2
  | .resetReady => 1
  | .doneLast => 0

/-- Expected cursor of `prod g r ch k` at `st : ProdStage` in the repaired launch. -/
def ProdAt (g : Geo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K)
    (cur : Option (Cursor (PC g))) : ProdStage → Prop
  | .storeReady => cur = some (.ready (.prodStore ch))
  | .cntWait => cur = some (.waiting (prodCounterEmit true g r ch k) [] fun vs =>
      match vs.head? with
      | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish ch else .prodDone
      | _ => .prodDone)
  | .doneReady => cur = some (.ready .prodDone)
  | .doneNonLast => cur = none
  | .pubReady => cur = some (.ready (.prodPublish ch))
  | .pubWait => cur = some (.waiting (prodPublishEmit g r ch k) [] fun _ => .prodReset ch)
  | .resetReady => cur = some (.ready (.prodReset ch))
  | .doneLast => cur = none

/-- Consumer milestone predicates based on the strictly monotone `ConsStage.rank`. -/
abbrev ConsStage.passedGemmWait {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + 1 ≤ st.rank

abbrev ConsStage.passedLocalRed {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + 2 ≤ st.rank

abbrev ConsStage.passedPreArr {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + 3 ≤ st.rank

abbrev ConsStage.passedPreWait {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + 5 ≤ st.rank

abbrev ConsStage.passedPub {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + 7 ≤ st.rank

abbrev ConsStage.passedPoll {g : Geo} (ch : Fin g.C) (peer : Fin g.R) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + (9 + 2 * peer.val) ≤ st.rank

abbrev ConsStage.passedPostArr {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + (9 + 2 * g.R) ≤ st.rank

abbrev ConsStage.passedPostWait {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + ch.val * chunkStride g + (11 + 2 * g.R) ≤ st.rank

abbrev ConsStage.passedAR {g : Geo} (ch : Fin g.C) (st : ConsStage g) : Prop :=
  1 + (ch.val + 1) * chunkStride g ≤ st.rank

private theorem rank_le_done {g : Geo} (st : ConsStage g) :
    st.rank ≤ 1 + g.C * chunkStride g := by
  cases st with
  | initReady => simp [ConsStage.rank]
  | done => exact le_refl _
  | gemmWaitWait ch | localRedReady ch | preArrWait ch | preWaitReady ch | preWaitWait ch
  | pubReady ch | pubWait ch | postArrReady ch | postArrWait ch | postWaitReady ch
  | postWaitWait ch | arReady ch =>
    have h1 : (ch.val + 1) * chunkStride g ≤ g.C * chunkStride g :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    simp only [ConsStage.rank, chunkStride] at h1 ⊢
    omega
  | pollReady ch peer | pollWait ch peer =>
    have h1 : (ch.val + 1) * chunkStride g ≤ g.C * chunkStride g :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    have hp := peer.isLt
    simp only [ConsStage.rank, chunkStride] at h1 ⊢
    omega

private theorem passedPreArr_iff_arrCount {g : Geo} (ch : Fin g.C) (st : ConsStage g) :
    st.passedPreArr ch ↔ 2 * ch.val + 1 ≤ st.arrCount := by
  cases st with
  | initReady => simp [ConsStage.passedPreArr, ConsStage.rank, ConsStage.arrCount]
  | done =>
    simp only [ConsStage.passedPreArr, ConsStage.rank, ConsStage.arrCount]
    have h1 : (ch.val + 1) * chunkStride g ≤ g.C * chunkStride g := Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    have hch := ch.isLt
    simp only [chunkStride] at h1 ⊢
    constructor <;> intro _ <;> omega
  | gemmWaitWait ch' | localRedReady ch' | preArrWait ch' | preWaitReady ch' | preWaitWait ch'
  | pubReady ch' | pubWait ch' | postArrReady ch' | postArrWait ch' | postWaitReady ch'
  | postWaitWait ch' | arReady ch' =>
    simp only [ConsStage.passedPreArr, ConsStage.rank, ConsStage.arrCount, chunkStride]
    by_cases hlt : ch'.val < ch.val
    · have hmul : (ch'.val + 1) * (12 + 2 * g.R) ≤ ch.val * (12 + 2 * g.R) :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      constructor <;> intro _ <;> omega
    · by_cases hgt : ch.val < ch'.val
      · have hmul : (ch.val + 1) * (12 + 2 * g.R) ≤ ch'.val * (12 + 2 * g.R) :=
          Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at hmul
        constructor <;> intro _ <;> omega
      · have heq : ch'.val = ch.val := by omega
        rw [heq]; constructor <;> intro _ <;> omega
  | pollReady ch' peer | pollWait ch' peer =>
    have hp := peer.isLt
    simp only [ConsStage.passedPreArr, ConsStage.rank, ConsStage.arrCount, chunkStride]
    by_cases hlt : ch'.val < ch.val
    · have hmul : (ch'.val + 1) * (12 + 2 * g.R) ≤ ch.val * (12 + 2 * g.R) :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      constructor <;> intro _ <;> omega
    · by_cases hgt : ch.val < ch'.val
      · have hmul : (ch.val + 1) * (12 + 2 * g.R) ≤ ch'.val * (12 + 2 * g.R) :=
          Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at hmul
        constructor <;> intro _ <;> omega
      · have heq : ch'.val = ch.val := by omega
        rw [heq]; constructor <;> intro _ <;> omega

private theorem passedPostArr_iff_arrCount {g : Geo} (ch : Fin g.C) (st : ConsStage g) :
    st.passedPostArr ch ↔ 2 * ch.val + 2 ≤ st.arrCount := by
  cases st with
  | initReady => simp [ConsStage.passedPostArr, ConsStage.rank, ConsStage.arrCount]
  | done =>
    simp only [ConsStage.passedPostArr, ConsStage.rank, ConsStage.arrCount]
    have h1 : (ch.val + 1) * chunkStride g ≤ g.C * chunkStride g := Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    have hch := ch.isLt
    simp only [chunkStride] at h1 ⊢
    constructor <;> intro _ <;> omega
  | gemmWaitWait ch' | localRedReady ch' | preArrWait ch' | preWaitReady ch' | preWaitWait ch'
  | pubReady ch' | pubWait ch' | postArrReady ch' | postArrWait ch' | postWaitReady ch'
  | postWaitWait ch' | arReady ch' =>
    simp only [ConsStage.passedPostArr, ConsStage.rank, ConsStage.arrCount, chunkStride]
    by_cases hlt : ch'.val < ch.val
    · have hmul : (ch'.val + 1) * (12 + 2 * g.R) ≤ ch.val * (12 + 2 * g.R) :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      constructor <;> intro _ <;> omega
    · by_cases hgt : ch.val < ch'.val
      · have hmul : (ch.val + 1) * (12 + 2 * g.R) ≤ ch'.val * (12 + 2 * g.R) :=
          Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at hmul
        constructor <;> intro _ <;> omega
      · have heq : ch'.val = ch.val := by omega
        rw [heq]; constructor <;> intro _ <;> omega
  | pollReady ch' peer | pollWait ch' peer =>
    have hp := peer.isLt
    simp only [ConsStage.passedPostArr, ConsStage.rank, ConsStage.arrCount, chunkStride]
    by_cases hlt : ch'.val < ch.val
    · have hmul : (ch'.val + 1) * (12 + 2 * g.R) ≤ ch.val * (12 + 2 * g.R) :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      constructor <;> intro _ <;> omega
    · by_cases hgt : ch.val < ch'.val
      · have hmul : (ch.val + 1) * (12 + 2 * g.R) ≤ ch'.val * (12 + 2 * g.R) :=
          Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at hmul
        constructor <;> intro _ <;> omega
      · have heq : ch'.val = ch.val := by omega
        rw [heq]; constructor <;> intro _ <;> omega

private theorem arrCount_le_of_not_passedPreWait {g : Geo} (ch : Fin g.C) (st : ConsStage g)
    (h : ¬ st.passedPreWait ch) : st.arrCount ≤ 2 * ch.val + 1 := by
  by_contra hgt
  push Not at hgt
  have hpa : st.passedPostArr ch := (passedPostArr_iff_arrCount ch st).mpr hgt
  unfold ConsStage.passedPostArr at hpa
  unfold ConsStage.passedPreWait at h
  omega

private theorem arrCount_le_of_not_passedPostWait {g : Geo} (ch : Fin g.C) (st : ConsStage g)
    (h : ¬ st.passedPostWait ch) : st.arrCount ≤ 2 * ch.val + 2 := by
  by_contra hgt
  push Not at hgt
  have hlt : ch.val + 1 < g.C := by
    cases st with
    | initReady => simp [ConsStage.arrCount] at hgt
    | done =>
      simp only [ConsStage.arrCount] at hgt
      omega
    | gemmWaitWait ch' | localRedReady ch' | preArrWait ch' | preWaitReady ch' | preWaitWait ch'
    | pubReady ch' | pubWait ch' | pollReady ch' _ | pollWait ch' _ | postArrReady ch'
    | postArrWait ch' | postWaitReady ch' | postWaitWait ch' | arReady ch' =>
      have := ch'.isLt
      simp only [ConsStage.arrCount] at hgt
      omega
  have hpa : st.passedPreArr ⟨ch.val + 1, hlt⟩ :=
    (passedPreArr_iff_arrCount ⟨ch.val + 1, hlt⟩ st).mpr (by dsimp only; omega)
  unfold ConsStage.passedPreArr at hpa
  unfold ConsStage.passedPostWait at h
  simp only [Nat.add_mul, Nat.one_mul, chunkStride] at hpa h
  omega

private theorem fin_all_eq_of_le_of_sum_ge {n k : Nat} {f : Fin n → Nat}
    (hle : ∀ i : Fin n, f i ≤ k) (hsum : k * n ≤ ∑ i : Fin n, f i) :
    ∀ i : Fin n, f i = k := by
  intro i
  by_contra hne
  have hlt : f i < k := Nat.lt_of_le_of_ne (hle i) hne
  have hstrict : ∑ j : Fin n, f j < ∑ _j : Fin n, k :=
    Finset.sum_lt_sum (fun j _ => hle j) ⟨i, Finset.mem_univ i, hlt⟩
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at hstrict
  rw [Nat.mul_comm] at hstrict
  omega

/-- Number of producers on `(r, ch)` that have fired `prodCounterEmit`. -/
def prodArrCount {g : Geo} (pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage)
    (r : Fin g.R) (ch : Fin g.C) : Nat :=
  (Finset.univ.filter fun k : Fin g.K => (pSt r ch k).passedCnt = true).card

/-- Barrier arrivals by `who` on `gridBar r` in the prefix `h.take n`. -/
def barArrivalsIn (g : Geo) (h : History) (n : Nat) (r : Fin g.R) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩))

private theorem barArrivalsIn_mono {g : Geo} {h : History} {m n : Nat} (hmn : m ≤ n)
    (r : Fin g.R) (who : Agent) :
    barArrivalsIn g h m r who ≤ barArrivalsIn g h n r who := by
  unfold barArrivalsIn
  have hpre : h.take m <+: h.take n := by
    rw [← Nat.min_eq_left hmn, ← List.take_take]
    exact List.take_prefix m (h.take n)
  obtain ⟨rest, hrest⟩ := hpre
  rw [← hrest, List.filterMap_append, List.countP_append]
  omega

private theorem barArrivalsIn_append_of_le {g : Geo} {h : History} {o : Occurrence} {n : Nat}
    (hn : n ≤ h.length) (r : Fin g.R) (who : Agent) :
    barArrivalsIn g (h ++ [o]) n r who = barArrivalsIn g h n r who := by
  unfold barArrivalsIn
  rw [List.take_append_of_le_length hn]

private theorem barArrivalsIn_append_full {g : Geo} {h : History} {o : Occurrence}
    (r : Fin g.R) (who : Agent) :
    barArrivalsIn g (h ++ [o]) (h.length + 1) r who =
      barArrivalsIn g h h.length r who +
        match o.event? with
        | some ae =>
            if decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
            then 1 else 0
        | none => 0 := by
  unfold barArrivalsIn
  have h1 : (h ++ [o]).take (h.length + 1) = h ++ [o] := by
    rw [List.take_of_length_le (by simp)]
  have h2 : h.take h.length = h := List.take_length
  rw [h1, h2, List.filterMap_append, List.countP_append]
  cases ho : o.event? with
  | none => simp [ho]
  | some ae => simp [ho]

/-- Ghost state tracking exact stages and history indices of all actors in `repMultiRankLaunch g`. -/
structure Ghost (g : Geo) where
  pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage
  cSt : Fin g.R → Fin g.P → ConsStage g
  iProdStore : Fin g.R → Fin g.C → Fin g.K → Nat
  iProdCnt : Fin g.R → Fin g.C → Fin g.K → Nat
  iProdPub : Fin g.R → Fin g.C → Nat
  iProdReset : Fin g.R → Fin g.C → Nat
  iConsGemmWait : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsLocalRed : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPreArr : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPreWait : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPub : Fin g.R → Fin g.C → Nat
  iConsPoll : Fin g.R → Fin g.C → Fin g.R → Nat
  iConsPostArr : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPostWait : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsAR : Fin g.R → Fin g.P → Fin g.C → Nat

/-- Initial ghost state before any step runs. -/
def initGhost (g : Geo) : Ghost g where
  pSt _ _ _ := .storeReady
  cSt _ _ := .initReady
  iProdStore _ _ _ := 0
  iProdCnt _ _ _ := 0
  iProdPub _ _ := 0
  iProdReset _ _ := 0
  iConsGemmWait _ _ _ := 0
  iConsLocalRed _ _ _ := 0
  iConsPreArr _ _ _ := 0
  iConsPreWait _ _ _ := 0
  iConsPub _ _ := 0
  iConsPoll _ _ _ := 0
  iConsPostArr _ _ _ := 0
  iConsPostWait _ _ _ := 0
  iConsAR _ _ _ := 0

/-- 14-constructor classification of every occurrence in a reachable repaired multi-rank history. -/
inductive OccClass (g : Geo) (gh : Ghost g) : Nat → Occurrence → Prop where
  | emptySeg (i : Nat) (a : Agent) :
      OccClass g gh i (.segment a ∅ ∅)
  | prodStore (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      (gh.pSt r ch k).passedStore = true →
      OccClass g gh (gh.iProdStore r ch k)
        (.segment (prod g r ch k) ∅
          { q | ∃ (t : Fin g.T) (p : Fin g.P), q = gemmCell g r.val t.val k.val ch.val p.val })
  | prodCnt (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      (gh.pSt r ch k).passedCnt = true →
      OccClass g gh (gh.iProdCnt r ch k)
        (.issued (prod g r ch k) (prodCounterEmit true g r ch k))
  | prodPub (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      (gh.pSt r ch k).passedPub = true →
      OccClass g gh (gh.iProdPub r ch)
        (.issued (prod g r ch k) (prodPublishEmit g r ch k))
  | prodReset (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      gh.pSt r ch k = .doneLast →
      OccClass g gh (gh.iProdReset r ch)
        (.segment (prod g r ch k) ∅ {cntCell r.val ch.val})
  | consGemmWait (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedGemmWait ch →
      OccClass g gh (gh.iConsGemmWait r p ch)
        (.issued (cons g r p) (consGemmWaitEmit g r p ch))
  | consLocalRed (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedLocalRed ch →
      OccClass g gh (gh.iConsLocalRed r p ch)
        (.segment (cons g r p)
          { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r.val t.val k.val ch.val p.val }
          { q | ∃ t : Fin g.T, q = reduceCell g r.val t.val ch.val p.val })
  | consPreArr (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPreArr ch →
      OccClass g gh (gh.iConsPreArr r p ch)
        (.issued (cons g r p) (consBarArriveEmit g r p))
  | consPreWait (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPreWait ch →
      OccClass g gh (gh.iConsPreWait r p ch)
        (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)))
  | consPub (r : Fin g.R) (ch : Fin g.C) :
      (gh.cSt r (pZero g)).passedPub ch →
      OccClass g gh (gh.iConsPub r ch)
        (.issued (cons g r (pZero g)) (consPublishEmit g r ch))
  | consPoll (r : Fin g.R) (ch : Fin g.C) (peer : Fin g.R) :
      (gh.cSt r (pZero g)).passedPoll ch peer →
      OccClass g gh (gh.iConsPoll r ch peer)
        (.issued (cons g r (pZero g)) (consPollEmit g r ch peer))
  | consPostArr (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPostArr ch →
      OccClass g gh (gh.iConsPostArr r p ch)
        (.issued (cons g r p) (consBarArriveEmit g r p))
  | consPostWait (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPostWait ch →
      OccClass g gh (gh.iConsPostWait r p ch)
        (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 2) * g.P)))
  | consAR (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedAR ch →
      OccClass g gh (gh.iConsAR r p ch)
        (.segment (cons g r p)
          { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch.val p.val }
          { q | ∃ t : Fin g.T, q = outCell g r.val t.val ch.val p.val })

/-- Full reachable-state invariant for `repMultiRankLaunch g inp reach w` from `ClearedFlags g init`. -/
private structure MultiRankInv (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (gh : Ghost g) (s : Config (PC g)) : Prop where
  pendingNil : s.pending = []
  otherNone : ∀ a, decodeAgent g a = none → s.pc a = none
  prodAt : ∀ r ch k, ProdAt g r ch k (s.pc (prod g r ch k)) (gh.pSt r ch k)
  consAt : ∀ r p, ConsAt g r p (s.pc (cons g r p)) (gh.cSt r p)
  histClass : ∀ i occ, s.history[i]? = some occ → OccClass g gh i occ
  -- Producer counter invariants
  prodUniqueLast : ∀ r ch k₁ k₂, (gh.pSt r ch k₁).isLast = true →
    (gh.pSt r ch k₂).isLast = true → k₁ = k₂
  prodLastAllArrived : ∀ r ch k, (gh.pSt r ch k).isLast = true →
    ∀ k', (gh.pSt r ch k').passedCnt = true
  prodAllArrivedHasLast : ∀ r ch, (∀ k, (gh.pSt r ch k).passedCnt = true) →
    ∃ k, (gh.pSt r ch k).isLast = true
  -- History-index occurrences & bounds
  atProdStore : ∀ r ch k, (gh.pSt r ch k).passedStore = true →
    gh.iProdStore r ch k < s.history.length ∧
    s.history[gh.iProdStore r ch k]? = some (.segment (prod g r ch k) ∅
      { q | ∃ (t : Fin g.T) (p : Fin g.P), q = gemmCell g r.val t.val k.val ch.val p.val })
  atProdCnt : ∀ r ch k, (gh.pSt r ch k).passedCnt = true →
    gh.iProdCnt r ch k < s.history.length ∧
    s.history[gh.iProdCnt r ch k]? = some (.issued (prod g r ch k) (prodCounterEmit true g r ch k))
  atProdPub : ∀ r ch k, (gh.pSt r ch k).passedPub = true →
    gh.iProdPub r ch < s.history.length ∧
    s.history[gh.iProdPub r ch]? = some (.issued (prod g r ch k) (prodPublishEmit g r ch k))
  atProdReset : ∀ r ch k, gh.pSt r ch k = .doneLast →
    gh.iProdReset r ch < s.history.length ∧
    s.history[gh.iProdReset r ch]? = some (.segment (prod g r ch k) ∅ {cntCell r.val ch.val})
  atConsGemmWait : ∀ r p ch, (gh.cSt r p).passedGemmWait ch →
    gh.iConsGemmWait r p ch < s.history.length ∧
    s.history[gh.iConsGemmWait r p ch]? = some (.issued (cons g r p) (consGemmWaitEmit g r p ch))
  atConsLocalRed : ∀ r p ch, (gh.cSt r p).passedLocalRed ch →
    gh.iConsLocalRed r p ch < s.history.length ∧
    s.history[gh.iConsLocalRed r p ch]? = some (.segment (cons g r p)
      { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r.val t.val k.val ch.val p.val }
      { q | ∃ t : Fin g.T, q = reduceCell g r.val t.val ch.val p.val })
  atConsPreArr : ∀ r p ch, (gh.cSt r p).passedPreArr ch →
    gh.iConsPreArr r p ch < s.history.length ∧
    s.history[gh.iConsPreArr r p ch]? = some (.issued (cons g r p) (consBarArriveEmit g r p)) ∧
    barArrivalsIn g s.history (gh.iConsPreArr r p ch + 1) r (cons g r p) = 2 * ch.val + 1
  atConsPreWait : ∀ r p ch, (gh.cSt r p).passedPreWait ch →
    gh.iConsPreWait r p ch < s.history.length ∧
    s.history[gh.iConsPreWait r p ch]? = some (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)))
  atConsPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch →
    gh.iConsPub r ch < s.history.length ∧
    s.history[gh.iConsPub r ch]? = some (.issued (cons g r (pZero g)) (consPublishEmit g r ch))
  atConsPoll : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer →
    gh.iConsPoll r ch peer < s.history.length ∧
    s.history[gh.iConsPoll r ch peer]? = some (.issued (cons g r (pZero g)) (consPollEmit g r ch peer))
  atConsPostArr : ∀ r p ch, (gh.cSt r p).passedPostArr ch →
    gh.iConsPostArr r p ch < s.history.length ∧
    s.history[gh.iConsPostArr r p ch]? = some (.issued (cons g r p) (consBarArriveEmit g r p)) ∧
    barArrivalsIn g s.history (gh.iConsPostArr r p ch + 1) r (cons g r p) = 2 * ch.val + 2
  atConsPostWait : ∀ r p ch, (gh.cSt r p).passedPostWait ch →
    gh.iConsPostWait r p ch < s.history.length ∧
    s.history[gh.iConsPostWait r p ch]? = some (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 2) * g.P)))
  atConsAR : ∀ r p ch, (gh.cSt r p).passedAR ch →
    gh.iConsAR r p ch < s.history.length ∧
    s.history[gh.iConsAR r p ch]? = some (.segment (cons g r p)
      { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch.val p.val }
      { q | ∃ t : Fin g.T, q = outCell g r.val t.val ch.val p.val })
  -- Strict history-index ordering invariants
  ltStoreToCnt : ∀ r ch k, (gh.pSt r ch k).passedCnt = true →
    gh.iProdStore r ch k < gh.iProdCnt r ch k
  ltCntToLastCnt : ∀ r ch k₁ k₂, (gh.pSt r ch k₁).passedCnt = true →
    (gh.pSt r ch k₂).isLast = true → k₁ ≠ k₂ →
    gh.iProdCnt r ch k₁ < gh.iProdCnt r ch k₂
  ltLastCntToPub : ∀ r ch k, (gh.pSt r ch k).passedPub = true →
    gh.iProdCnt r ch k < gh.iProdPub r ch
  ltPubToReset : ∀ r ch k, gh.pSt r ch k = .doneLast →
    gh.iProdPub r ch < gh.iProdReset r ch
  gemmWaitNeedsPub : ∀ r p ch, (gh.cSt r p).passedGemmWait ch →
    (∃ k, (gh.pSt r ch k).passedPub = true) ∧ gh.iProdPub r ch < gh.iConsGemmWait r p ch
  ltGemmWaitToLocalRed : ∀ r p ch, (gh.cSt r p).passedLocalRed ch →
    gh.iConsGemmWait r p ch < gh.iConsLocalRed r p ch
  ltLocalRedToPreArr : ∀ r p ch, (gh.cSt r p).passedPreArr ch →
    gh.iConsLocalRed r p ch < gh.iConsPreArr r p ch
  preWaitNeedsAllPreArr : ∀ r p ch, (gh.cSt r p).passedPreWait ch →
    ∀ p', (gh.cSt r p').passedPreArr ch ∧ gh.iConsPreArr r p' ch < gh.iConsPreWait r p ch
  ltPreWaitToPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch →
    gh.iConsPreWait r (pZero g) ch < gh.iConsPub r ch
  pollNeedsPeerPub : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer →
    (gh.cSt peer (pZero g)).passedPub ch ∧ gh.iConsPub peer ch < gh.iConsPoll r ch peer
  ltPollToPostArr : ∀ r ch, (gh.cSt r (pZero g)).passedPostArr ch →
    ∀ peer, (gh.cSt r (pZero g)).passedPoll ch peer ∧
      gh.iConsPoll r ch peer < gh.iConsPostArr r (pZero g) ch
  postWaitNeedsAllPostArr : ∀ r p ch, (gh.cSt r p).passedPostWait ch →
    ∀ p', (gh.cSt r p').passedPostArr ch ∧ gh.iConsPostArr r p' ch < gh.iConsPostWait r p ch
  ltPostWaitToAR : ∀ r p ch, (gh.cSt r p).passedAR ch →
    gh.iConsPostWait r p ch < gh.iConsAR r p ch
  -- Barrier counter invariants
  barArrFull : ∀ r p, barArrivalsIn g s.history s.history.length r (cons g r p) = (gh.cSt r p).arrCount
  barVal : ∀ r, Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r) =
    ∑ p : Fin g.P, (gh.cSt r p).arrCount
  -- Memory invariants
  cntVal : ∀ r ch,
    s.mem.cell (cntCell r.val ch.val) =
      if (∃ k, gh.pSt r ch k = .doneLast) then .of .nat 0
      else .of .nat (prodArrCount gh.pSt r ch)
  gemmDoneVal : ∀ r ch,
    s.mem.cell (gemmDoneCell r.val ch.val) =
      if (∃ k, (gh.pSt r ch k).passedPub = true) then .of .nat 1 else .of .nat 0
  topkDoneVal : ∀ r ch,
    s.mem.cell (topkDoneCell r.val ch.val) =
      if (gh.cSt r (pZero g)).passedPub ch then .of .nat 1 else .of .nat 0
  gemmVal : ∀ r t k ch p, (gh.pSt r ch k).passedStore = true →
    s.mem.cell (gemmCell g r.val t.val k.val ch.val p.val) = MemCell.real (inp r t k ch p)
  reduceVal : ∀ r t ch p, (gh.cSt r p).passedLocalRed ch →
    s.mem.cell (reduceCell g r.val t.val ch.val p.val) =
      MemCell.real (∑ k : Fin g.K, inp r t k ch p)
  outVal : ∀ r t ch p, (gh.cSt r p).passedAR ch →
    s.mem.cell (outCell g r.val t.val ch.val p.val) =
      MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K, inp peer t k ch p)
  frame : ∀ q : Addr, ¬ WrittenByMultiRank g q → s.mem.cell q = init.cell q

private theorem multiRankInv_init {g : Geo} (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    MultiRankInv g inp reach w init (initGhost g) ((repMultiRankLaunch g inp reach w).initial init) where
  pendingNil := rfl
  otherNone a hnone := by simp [Launch.initial, repMultiRankLaunch, multiRankLaunch, hnone]
  prodAt r ch k := by
    simp only [ProdAt, initGhost, Launch.initial, repMultiRankLaunch, start_prod, Option.map_some]
  consAt r p := by
    simp only [ConsAt, initGhost, Launch.initial, repMultiRankLaunch, start_cons, Option.map_some]
  histClass i occ hget := by simp [Launch.initial] at hget
  prodUniqueLast r ch k₁ k₂ h1 := by simp [initGhost, ProdStage.isLast] at h1
  prodLastAllArrived r ch k h1 := by simp [initGhost, ProdStage.isLast] at h1
  prodAllArrivedHasLast r ch hall := by
    have h0 := hall (kZero g)
    simp [initGhost, ProdStage.passedCnt] at h0
  atProdStore r ch k h := by simp [initGhost, ProdStage.passedStore] at h
  atProdCnt r ch k h := by simp [initGhost, ProdStage.passedCnt] at h
  atProdPub r ch k h := by simp [initGhost, ProdStage.passedPub] at h
  atProdReset r ch k h := by simp [initGhost] at h
  atConsGemmWait r p ch h := by simp [initGhost, ConsStage.passedGemmWait, ConsStage.rank] at h
  atConsLocalRed r p ch h := by simp [initGhost, ConsStage.passedLocalRed, ConsStage.rank] at h
  atConsPreArr r p ch h := by simp [initGhost, ConsStage.passedPreArr, ConsStage.rank] at h
  atConsPreWait r p ch h := by simp [initGhost, ConsStage.passedPreWait, ConsStage.rank] at h
  atConsPub r ch h := by simp [initGhost, ConsStage.passedPub, ConsStage.rank] at h
  atConsPoll r ch peer h := by simp [initGhost, ConsStage.passedPoll, ConsStage.rank] at h
  atConsPostArr r p ch h := by simp [initGhost, ConsStage.passedPostArr, ConsStage.rank] at h
  atConsPostWait r p ch h := by simp [initGhost, ConsStage.passedPostWait, ConsStage.rank] at h
  atConsAR r p ch h := by
    simp only [initGhost, ConsStage.passedAR, ConsStage.rank, chunkStride] at h
    have : 1 ≤ (ch.val + 1) * (12 + 2 * g.R) := Nat.mul_pos (Nat.succ_pos _) (by omega)
    omega
  ltStoreToCnt r ch k h := by simp [initGhost, ProdStage.passedCnt] at h
  ltCntToLastCnt r ch k₁ k₂ h := by simp [initGhost, ProdStage.passedCnt] at h
  ltLastCntToPub r ch k h := by simp [initGhost, ProdStage.passedPub] at h
  ltPubToReset r ch k h := by simp [initGhost] at h
  gemmWaitNeedsPub r p ch h := by simp [initGhost, ConsStage.passedGemmWait, ConsStage.rank] at h
  ltGemmWaitToLocalRed r p ch h := by simp [initGhost, ConsStage.passedLocalRed, ConsStage.rank] at h
  ltLocalRedToPreArr r p ch h := by simp [initGhost, ConsStage.passedPreArr, ConsStage.rank] at h
  preWaitNeedsAllPreArr r p ch h := by simp [initGhost, ConsStage.passedPreWait, ConsStage.rank] at h
  ltPreWaitToPub r ch h := by simp [initGhost, ConsStage.passedPub, ConsStage.rank] at h
  pollNeedsPeerPub r ch peer h := by simp [initGhost, ConsStage.passedPoll, ConsStage.rank] at h
  ltPollToPostArr r ch h := by simp [initGhost, ConsStage.passedPostArr, ConsStage.rank] at h
  postWaitNeedsAllPostArr r p ch h := by simp [initGhost, ConsStage.passedPostWait, ConsStage.rank] at h
  ltPostWaitToAR r p ch h := by
    simp only [initGhost, ConsStage.passedAR, ConsStage.rank, chunkStride] at h
    have : 1 ≤ (ch.val + 1) * (12 + 2 * g.R) := Nat.mul_pos (Nat.succ_pos _) (by omega)
    omega
  barArrFull r p := by simp [Launch.initial, barArrivalsIn, initGhost, ConsStage.arrCount]
  barVal r := by
    simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, repMultiRankLaunch,
      multiRankLaunch, gridBar, initGhost, ConsStage.arrCount]
  cntVal r ch := by
    simp only [Launch.initial, initGhost, reduceCtorEq, exists_false, ↓reduceIte, prodArrCount,
      ProdStage.passedCnt, Finset.filter_false, Finset.card_empty]
    exact (hclr r ch).1
  gemmDoneVal r ch := by
    simp only [Launch.initial, initGhost, ProdStage.passedPub, Bool.false_eq_true, exists_false,
      ↓reduceIte]
    exact (hclr r ch).2.1
  topkDoneVal r ch := by
    simp only [Launch.initial, initGhost, ConsStage.passedPub, ConsStage.rank]
    rw [if_neg (by omega)]
    exact (hclr r ch).2.2
  gemmVal r t k ch p h := by simp [initGhost, ProdStage.passedStore] at h
  reduceVal r t ch p h := by simp [initGhost, ConsStage.passedLocalRed, ConsStage.rank] at h
  outVal r t ch p h := by
    simp only [initGhost, ConsStage.passedAR, ConsStage.rank, chunkStride] at h
    have : 1 ≤ (ch.val + 1) * (12 + 2 * g.R) := Nat.mul_pos (Nat.succ_pos _) (by omega)
    omega
  frame _ _ := rfl

/-! #### Preservation helpers for `MultiRankInv` -/

private theorem getElem?_append_old {α : Type} {xs : List α} {x : α} {i : Nat}
    (hlt : i < xs.length) : (xs ++ [x])[i]? = xs[i]? :=
  List.getElem?_append_left hlt

private theorem getElem?_append_new {α : Type} (xs : List α) (x : α) :
    (xs ++ [x])[xs.length]? = some x := by
  simp

private theorem counterValue_append_none (init : Counter → Nat) (tr : Trace)
    (x : Agent × Event) (c : Counter) (hb : x.2.bump? = none) :
    Counter.value init (tr ++ [x]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, hb]

private theorem counterValue_append_bar {g : Geo} (init : Counter → Nat) (tr : Trace)
    (r₀ : Fin g.R) (p₀ : Fin g.P) (r : Fin g.R) :
    Counter.value init (tr ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)]) (gridBar r) =
      Counter.value init tr (gridBar r) + if r = r₀ then 1 else 0 := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil,
    consBarArriveEmit, Event.bump?, gridBar]
  by_cases hr : r = r₀
  · subst hr; simp [SignalOp.apply]
  · have hne : Counter.rendezvous r₀.val ≠ Counter.rendezvous r.val := fun h =>
      hr (Fin.ext (Counter.rendezvous.inj h).symm)
    simp [hr, hne]

private theorem barVal_append_seg {P : Type} (l : Launch P) (s : Config P) (a : Agent)
    (rs ws : Set Addr) (c : Counter) :
    Counter.value l.initialCount ((s.history ++ [Occurrence.segment a rs ws]).filterMap Occurrence.event?) c =
      Counter.value l.initialCount s.trace c := by
  rw [trace_append_seg]; rfl

private theorem barVal_append_issued_none {P : Type} (l : Launch P) (s : Config P) (a : Agent)
    (e : Emission) (c : Counter) (hb : e.event.bump? = none) :
    Counter.value l.initialCount ((s.history ++ [Occurrence.issued a e]).filterMap Occurrence.event?) c =
      Counter.value l.initialCount s.trace c := by
  rw [trace_append_issued]; exact counterValue_append_none _ _ _ _ hb

private theorem barVal_append_bar {g : Geo} (l : Launch (PC g)) (s : Config (PC g))
    (r₀ : Fin g.R) (p₀ : Fin g.P) (r : Fin g.R) :
    Counter.value l.initialCount
      ((s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).filterMap Occurrence.event?)
      (gridBar r) =
      Counter.value l.initialCount s.trace (gridBar r) + if r = r₀ then 1 else 0 := by
  rw [trace_append_issued]; exact counterValue_append_bar _ _ r₀ p₀ r

private theorem sum_update_add_one {n : Nat} (f : Fin n → Nat) (p₀ : Fin n) :
    (∑ p : Fin n, if p = p₀ then f p₀ + 1 else f p) = (∑ p : Fin n, f p) + 1 := by
  have h1 : (∑ p : Fin n, if p = p₀ then f p₀ + 1 else f p) =
      (∑ p : Fin n, (f p + if p = p₀ then 1 else 0)) := by
    refine Finset.sum_congr rfl fun p _ => ?_
    split_ifs with h
    · subst h; rfl
    · omega
  rw [h1, Finset.sum_add_distrib]
  simp

private theorem card_filter_insert_fin {n : Nat} (P : Fin n → Bool) (k₀ : Fin n) (h0 : P k₀ = false) :
    (Finset.univ.filter fun k : Fin n => (if k = k₀ then true else P k) = true).card =
      (Finset.univ.filter fun k : Fin n => P k = true).card + 1 := by
  have hset : (Finset.univ.filter fun k : Fin n => (if k = k₀ then true else P k) = true) =
      insert k₀ (Finset.univ.filter fun k : Fin n => P k = true) := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    by_cases hk : k = k₀
    · subst hk; simp [h0]
    · simp [hk]
  rw [hset, Finset.card_insert_of_notMem]
  simp [h0]

private theorem card_filter_lt_of_false {n : Nat} (P : Fin n → Bool) (k₀ : Fin n) (h0 : P k₀ = false) :
    (Finset.univ.filter fun k : Fin n => P k = true).card < n := by
  have hss : Finset.univ.filter (fun k : Fin n => P k = true) ⊂ Finset.univ := by
    rw [Finset.ssubset_iff_of_subset (Finset.filter_subset _ _)]
    exact ⟨k₀, Finset.mem_univ k₀, by simp [h0]⟩
  have hlt := Finset.card_lt_card hss
  simpa using hlt

private theorem all_true_of_card_eq_sub_one {n : Nat} (P : Fin n → Bool) (k₀ : Fin n)
    (h0 : P k₀ = false)
    (hcard : (Finset.univ.filter fun k : Fin n => P k = true).card = n - 1) :
    ∀ k : Fin n, k ≠ k₀ → P k = true := by
  have h1 := card_filter_insert_fin P k₀ h0
  have hpos : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) k₀.isLt
  have heq : (Finset.univ.filter fun k : Fin n => (if k = k₀ then true else P k) = true).card =
      (Finset.univ : Finset (Fin n)).card := by
    rw [h1, hcard, Finset.card_univ, Fintype.card_fin]; omega
  have hfull := Finset.eq_of_subset_of_card_le (Finset.filter_subset _ _) (le_of_eq heq.symm)
  intro k hne
  have hmem : k ∈ Finset.univ.filter (fun j : Fin n => (if j = k₀ then true else P j) = true) := by
    rw [hfull]; exact Finset.mem_univ k
  simp [hne] at hmem
  exact hmem

private theorem occClass_mono_prod {g : Geo} {gh gh' : Ghost g} {i : Nat} {occ : Occurrence}
    (hc : OccClass g gh i occ)
    (hPStore : ∀ r ch k, (gh.pSt r ch k).passedStore = true →
      (gh'.pSt r ch k).passedStore = true ∧ gh'.iProdStore r ch k = gh.iProdStore r ch k)
    (hPCnt : ∀ r ch k, (gh.pSt r ch k).passedCnt = true →
      (gh'.pSt r ch k).passedCnt = true ∧ gh'.iProdCnt r ch k = gh.iProdCnt r ch k)
    (hPPub : ∀ r ch k, (gh.pSt r ch k).passedPub = true →
      (gh'.pSt r ch k).passedPub = true ∧ gh'.iProdPub r ch = gh.iProdPub r ch)
    (hPRes : ∀ r ch k, gh.pSt r ch k = .doneLast →
      gh'.pSt r ch k = .doneLast ∧ gh'.iProdReset r ch = gh.iProdReset r ch)
    (hC : gh'.cSt = gh.cSt)
    (hIC : gh'.iConsGemmWait = gh.iConsGemmWait ∧ gh'.iConsLocalRed = gh.iConsLocalRed ∧
      gh'.iConsPreArr = gh.iConsPreArr ∧ gh'.iConsPreWait = gh.iConsPreWait ∧
      gh'.iConsPub = gh.iConsPub ∧ gh'.iConsPoll = gh.iConsPoll ∧
      gh'.iConsPostArr = gh.iConsPostArr ∧ gh'.iConsPostWait = gh.iConsPostWait ∧
      gh'.iConsAR = gh.iConsAR) :
    OccClass g gh' i occ := by
  rcases hIC with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  cases hc with
  | emptySeg i a => exact .emptySeg i a
  | prodStore r ch k hp =>
    obtain ⟨hp', hi⟩ := hPStore r ch k hp
    rw [← hi]; exact .prodStore r ch k hp'
  | prodCnt r ch k hp =>
    obtain ⟨hp', hi⟩ := hPCnt r ch k hp
    rw [← hi]; exact .prodCnt r ch k hp'
  | prodPub r ch k hp =>
    obtain ⟨hp', hi⟩ := hPPub r ch k hp
    rw [← hi]; exact .prodPub r ch k hp'
  | prodReset r ch k hp =>
    obtain ⟨hp', hi⟩ := hPRes r ch k hp
    rw [← hi]; exact .prodReset r ch k hp'
  | consGemmWait r p ch hp => rw [← h1]; exact .consGemmWait r p ch (hC ▸ hp)
  | consLocalRed r p ch hp => rw [← h2]; exact .consLocalRed r p ch (hC ▸ hp)
  | consPreArr r p ch hp => rw [← h3]; exact .consPreArr r p ch (hC ▸ hp)
  | consPreWait r p ch hp => rw [← h4]; exact .consPreWait r p ch (hC ▸ hp)
  | consPub r ch hp => rw [← h5]; exact .consPub r ch (hC ▸ hp)
  | consPoll r ch peer hp => rw [← h6]; exact .consPoll r ch peer (hC ▸ hp)
  | consPostArr r p ch hp => rw [← h7]; exact .consPostArr r p ch (hC ▸ hp)
  | consPostWait r p ch hp => rw [← h8]; exact .consPostWait r p ch (hC ▸ hp)
  | consAR r p ch hp => rw [← h9]; exact .consAR r p ch (hC ▸ hp)

private theorem occClass_mono_cons {g : Geo} {gh gh' : Ghost g} {i : Nat} {occ : Occurrence}
    (hc : OccClass g gh i occ)
    (hP : gh'.pSt = gh.pSt ∧ gh'.iProdStore = gh.iProdStore ∧ gh'.iProdCnt = gh.iProdCnt ∧
      gh'.iProdPub = gh.iProdPub ∧ gh'.iProdReset = gh.iProdReset)
    (hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank)
    (hIGW : ∀ r p ch, (gh.cSt r p).passedGemmWait ch → gh'.iConsGemmWait r p ch = gh.iConsGemmWait r p ch)
    (hILR : ∀ r p ch, (gh.cSt r p).passedLocalRed ch → gh'.iConsLocalRed r p ch = gh.iConsLocalRed r p ch)
    (hIPA : ∀ r p ch, (gh.cSt r p).passedPreArr ch → gh'.iConsPreArr r p ch = gh.iConsPreArr r p ch)
    (hIPW : ∀ r p ch, (gh.cSt r p).passedPreWait ch → gh'.iConsPreWait r p ch = gh.iConsPreWait r p ch)
    (hIPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch → gh'.iConsPub r ch = gh.iConsPub r ch)
    (hIPoll : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer → gh'.iConsPoll r ch peer = gh.iConsPoll r ch peer)
    (hIPoA : ∀ r p ch, (gh.cSt r p).passedPostArr ch → gh'.iConsPostArr r p ch = gh.iConsPostArr r p ch)
    (hIPoW : ∀ r p ch, (gh.cSt r p).passedPostWait ch → gh'.iConsPostWait r p ch = gh.iConsPostWait r p ch)
    (hIAR : ∀ r p ch, (gh.cSt r p).passedAR ch → gh'.iConsAR r p ch = gh.iConsAR r p ch) :
    OccClass g gh' i occ := by
  rcases hP with ⟨hp1, hp2, hp3, hp4, hp5⟩
  cases hc with
  | emptySeg i a => exact .emptySeg i a
  | prodStore r ch k hp => rw [← hp2]; exact .prodStore r ch k (hp1 ▸ hp)
  | prodCnt r ch k hp => rw [← hp3]; exact .prodCnt r ch k (hp1 ▸ hp)
  | prodPub r ch k hp => rw [← hp4]; exact .prodPub r ch k (hp1 ▸ hp)
  | prodReset r ch k hp => rw [← hp5]; exact .prodReset r ch k (hp1 ▸ hp)
  | consGemmWait r p ch hp =>
    rw [← hIGW r p ch hp]; exact .consGemmWait r p ch (le_trans hp (hRank r p))
  | consLocalRed r p ch hp =>
    rw [← hILR r p ch hp]; exact .consLocalRed r p ch (le_trans hp (hRank r p))
  | consPreArr r p ch hp =>
    rw [← hIPA r p ch hp]; exact .consPreArr r p ch (le_trans hp (hRank r p))
  | consPreWait r p ch hp =>
    rw [← hIPW r p ch hp]; exact .consPreWait r p ch (le_trans hp (hRank r p))
  | consPub r ch hp =>
    rw [← hIPub r ch hp]; exact .consPub r ch (le_trans hp (hRank r (pZero g)))
  | consPoll r ch peer hp =>
    rw [← hIPoll r ch peer hp]; exact .consPoll r ch peer (le_trans hp (hRank r (pZero g)))
  | consPostArr r p ch hp =>
    rw [← hIPoA r p ch hp]; exact .consPostArr r p ch (le_trans hp (hRank r p))
  | consPostWait r p ch hp =>
    rw [← hIPoW r p ch hp]; exact .consPostWait r p ch (le_trans hp (hRank r p))
  | consAR r p ch hp =>
    rw [← hIAR r p ch hp]; exact .consAR r p ch (le_trans hp (hRank r p))

/-- Step preservation for a pure no-op segment (neither memory nor trace changes) of a consumer CTA. -/
private theorem multiRankInv_cons_emptySeg {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    (r₀ : Fin g.R) (p₀ : Fin g.P) (st' : ConsStage g)
    (hnextCur : Option (Cursor (PC g)))
    (hAt' : ConsAt g r₀ p₀ hnextCur st')
    (hRankLt : (gh.cSt r₀ p₀).rank < st'.rank)
    (hArrEq : st'.arrCount = (gh.cSt r₀ p₀).arrCount)
    -- No new milestone passes on this empty segment
    (hGW : ∀ ch, st'.passedGemmWait ch → (gh.cSt r₀ p₀).passedGemmWait ch)
    (hLR : ∀ ch, st'.passedLocalRed ch → (gh.cSt r₀ p₀).passedLocalRed ch)
    (hPA : ∀ ch, st'.passedPreArr ch → (gh.cSt r₀ p₀).passedPreArr ch)
    (hPW : ∀ ch, st'.passedPreWait ch → (gh.cSt r₀ p₀).passedPreWait ch)
    (hPub : ∀ ch, st'.passedPub ch → (gh.cSt r₀ p₀).passedPub ch)
    (hPoll : ∀ ch peer, st'.passedPoll ch peer → (gh.cSt r₀ p₀).passedPoll ch peer)
    (hPoA : ∀ ch, st'.passedPostArr ch → (gh.cSt r₀ p₀).passedPostArr ch)
    (hPoW : ∀ ch, st'.passedPostWait ch → (gh.cSt r₀ p₀).passedPostWait ch)
    (hAR : ∀ ch, st'.passedAR ch → (gh.cSt r₀ p₀).passedAR ch) :
    let gh' : Ghost g := { gh with cSt := fun r p => if r = r₀ ∧ p = p₀ then st' else gh.cSt r p }
    MultiRankInv g inp reach w init gh'
      { s with
        history := s.history ++ [.segment (cons g r₀ p₀) ∅ ∅]
        pc := Function.update s.pc (cons g r₀ p₀) hnextCur } := by
  intro gh'
  have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
    intro r p; dsimp only [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl⟩; exact Nat.le_of_lt hRankLt
    · exact le_refl _
  have htr : (s.history ++ [Occurrence.segment (cons g r₀ p₀) ∅ ∅]).filterMap Occurrence.event? =
      s.trace := trace_append_seg s.history _ _ _
  have hlen : ∀ {n}, n < s.history.length → n < (s.history ++ [Occurrence.segment (cons g r₀ p₀) ∅ ∅]).length := by
    intro n hn; simp; omega
  have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hGW ch h
    · exact h
  have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hLR ch h
    · exact h
  have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hPA ch h
    · exact h
  have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hPW ch h
    · exact h
  have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
    intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, hp0⟩; subst hp0; exact hPub ch h
    · exact h
  have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
    intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, hp0⟩; subst hp0; exact hPoll ch peer h
    · exact h
  have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hPoA ch h
    · exact h
  have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hPoW ch h
    · exact h
  have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
    intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
    · rcases heq with ⟨rfl, rfl⟩; exact hAR ch h
    · exact h
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
        · rcases heq with ⟨rfl, rfl⟩; rw [Function.update_self, if_pos ⟨rfl, rfl⟩]; exact hAt'
        · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
      histClass := fun i occ hget => by
        by_cases hlt : i < s.history.length
        · rw [getElem?_append_old hlt] at hget
          exact occClass_mono_cons (hi.histClass i occ hget)
            ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
            (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
            (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
            (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
        · have hi_eq : i = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
          subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
          exact .emptySeg _ _
      prodUniqueLast := hi.prodUniqueLast
      prodLastAllArrived := hi.prodLastAllArrived
      prodAllArrivedHasLast := hi.prodAllArrivedHasLast
      atProdStore := fun r ch k h =>
        let ⟨hl, hg⟩ := hi.atProdStore r ch k h
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atProdCnt := fun r ch k h =>
        let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atProdPub := fun r ch k h =>
        let ⟨hl, hg⟩ := hi.atProdPub r ch k h
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atProdReset := fun r ch k h =>
        let ⟨hl, hg⟩ := hi.atProdReset r ch k h
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsGemmWait := fun r p ch h =>
        let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsLocalRed := fun r p ch h =>
        let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsPreArr := fun r p ch h =>
        let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
         by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
      atConsPreWait := fun r p ch h =>
        let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsPub := fun r ch h =>
        let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsPoll := fun r ch peer h =>
        let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsPostArr := fun r p ch h =>
        let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
         by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
      atConsPostWait := fun r p ch h =>
        let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      atConsAR := fun r p ch h =>
        let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
        ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
      ltStoreToCnt := hi.ltStoreToCnt
      ltCntToLastCnt := hi.ltCntToLastCnt
      ltLastCntToPub := hi.ltLastCntToPub
      ltPubToReset := hi.ltPubToReset
      gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
      ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
      ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
      preWaitNeedsAllPreArr := fun r p ch h p' =>
        let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
        ⟨le_trans hpa (hRank r p'), hlt⟩
      ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
      pollNeedsPeerPub := fun r ch peer h =>
        let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
        ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
      ltPollToPostArr := fun r ch h peer =>
        let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
        ⟨le_trans hp (hRank r (pZero g)), hlt⟩
      postWaitNeedsAllPostArr := fun r p ch h p' =>
        let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
        ⟨le_trans hpa (hRank r p'), hlt⟩
      ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
      barArrFull := fun r p => by
        dsimp only [gh']
        have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
          (o := Occurrence.segment (cons g r₀ p₀) ∅ ∅) r (cons g r p)
        simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
        rw [h1, hi.barArrFull r p]
        split_ifs with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hArrEq.symm
        · rfl
      barVal := fun r => by
        change Counter.value _ ((s.history ++ _).filterMap _) _ = _
        rw [htr, hi.barVal r]
        refine Finset.sum_congr rfl fun p _ => ?_
        dsimp only [gh']; split_ifs with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hArrEq.symm
        · rfl
      cntVal := hi.cntVal
      gemmDoneVal := hi.gemmDoneVal
      topkDoneVal := fun r ch => by
        rw [hi.topkDoneVal r ch]
        have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
          ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
        simp [hiff]
      gemmVal := hi.gemmVal
      reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
      outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
      frame := hi.frame }

/-- Producer step preservation for `MultiRankInv` (both `.segment` and `.fire`). -/
private theorem multiRankInv_prod_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    (r₀ : Fin g.R) (ch₀ : Fin g.C) (k₀ : Fin g.K)
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent (prod g r₀ ch₀ k₀)) u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u := by
  cases hs with
  | @segment _ pc seg m' atPC hsegDef _ _ hrun =>
    have htr : (s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) (seg.reads s.mem) (seg.writes s.mem)]).filterMap
        Occurrence.event? = s.trace := trace_append_seg s.history _ _ _
    have hlen : ∀ {n}, n < s.history.length →
        n < (s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) (seg.reads s.mem) (seg.writes s.mem)]).length := by
      intro n hn; simp; omega
    have hAt := hi.prodAt r₀ ch₀ k₀
    cases hst : gh.pSt r₀ ch₀ k₀ with
    | cntWait | doneNonLast | pubWait | doneLast =>
      rw [hst] at hAt; rw [hAt] at atPC; cases atPC
    | storeReady =>
      rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
      simp only [repMultiRankLaunch, program_prod, prodProg, ↓reduceIte] at hsegDef
      subst hsegDef
      simp only [prodStoreSeg, Option.some.injEq] at hrun
      subst hrun
      let gh' : Ghost g :=
        { gh with
          pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .cntWait else gh.pSt r ch k
          iProdStore := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then s.history.length else gh.iProdStore r ch k }
      have hCntEq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedCnt]
        · rfl
      have hLastEq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.isLast]
        · rfl
      have hPubEq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedPub]
        · rfl
      have hDoneEq : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst]
        · rfl
      have hCell : ∀ q, (writeLocalMap s.mem (prod g r₀ ch₀ k₀) "grouped_gemm_out"
          (prodStoreVal g inp r₀ ch₀ k₀)).cell q =
          if q.space = .global r₀.val ∧ q.region = "grouped_gemm_out" then
            match prodStoreVal g inp r₀ ch₀ k₀ q.offset with
            | some v => v
            | none => s.mem.cell q
          else s.mem.cell q :=
        writeLocalMap_cell s.mem ⟨r₀.val, [g.P + ch₀.val * g.K + k₀.val]⟩ "grouped_gemm_out" _ (plain_gemm _)
      refine ⟨gh',
        { pendingNil := hi.pendingNil
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]
              simp [ProdAt, repMultiRankLaunch, prodProg, repCfg, Next.cursor]
            · rw [Function.update_of_ne (fun h => heq (prod_inj h)), if_neg heq]
              exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]
            exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_prod (hi.histClass i occ hget)
                (fun r ch k hp => ?_) (fun r ch k hp => ⟨by rw [hCntEq]; exact hp, rfl⟩)
                (fun r ch k hp => ⟨by rw [hPubEq]; exact hp, rfl⟩)
                (fun r ch k hp => ⟨(hDoneEq r ch k).mpr hp, rfl⟩)
                rfl ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
              dsimp only [gh']; split_ifs with heq
              · rcases heq with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedStore] at hp
              · exact ⟨hp, rfl⟩
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iProdStore r₀ ch₀ k₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .prodStore r₀ ch₀ k₀ (by simp [gh', ProdStage.passedStore])
          prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
            hi.prodUniqueLast r ch k₁ k₂ (by rw [← hLastEq]; exact h1) (by rw [← hLastEq]; exact h2)
          prodLastAllArrived := fun r ch k h1 k' => by
            rw [hCntEq]; exact hi.prodLastAllArrived r ch k (by rw [← hLastEq]; exact h1) k'
          prodAllArrivedHasLast := fun r ch hall => by
            obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hCntEq]; exact hall k')
            exact ⟨k, by rw [hLastEq]; exact hk⟩
          atProdStore := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iProdStore r ch k = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, by rw [getElem?_append_new]; rfl⟩
            · have h' : (gh.pSt r ch k).passedStore = true := by simpa [gh', heq] using h
              have hi0 : gh'.iProdStore r ch k = gh.iProdStore r ch k := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atProdStore r ch k h'
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k (by rw [← hCntEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k (by rw [← hPubEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k ((hDoneEq r ch k).mp h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := fun r ch k h => by
            have h' : (gh.pSt r ch k).passedCnt = true := by rw [← hCntEq]; exact h
            have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedCnt] at h'
            dsimp only [gh']; rw [if_neg hne]; exact hi.ltStoreToCnt r ch k h'
          ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne =>
            hi.ltCntToLastCnt r ch k₁ k₂ (by rw [← hCntEq]; exact h1) (by rw [← hLastEq]; exact h2) hne
          ltLastCntToPub := fun r ch k h =>
            hi.ltLastCntToPub r ch k (by rw [← hPubEq]; exact h)
          ltPubToReset := fun r ch k h =>
            hi.ltPubToReset r ch k ((hDoneEq r ch k).mp h)
          gemmWaitNeedsPub := fun r p ch h => by
            obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
            exact ⟨⟨k, by rw [hPubEq]; exact hk⟩, hlt⟩
          ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
          ltLocalRedToPreArr := hi.ltLocalRedToPreArr
          preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
          ltPreWaitToPub := hi.ltPreWaitToPub
          pollNeedsPeerPub := hi.pollNeedsPeerPub
          ltPollToPostArr := hi.ltPollToPostArr
          postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
          ltPostWaitToAR := hi.ltPostWaitToAR
          barArrFull := fun r p => by
            have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
              (o := Occurrence.segment (prod g r₀ ch₀ k₀) ∅
                { q | ∃ (t : Fin g.T) (p : Fin g.P), q = gemmCell g r₀.val t.val k₀.val ch₀.val p.val }) r (cons g r p)
            simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
            change barArrivalsIn g (s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅
              { q | ∃ (t : Fin g.T) (p : Fin g.P), q = gemmCell g r₀.val t.val k₀.val ch₀.val p.val }])
              (s.history.length + 1) r (cons g r p) = _
            rw [h1, hi.barArrFull r p]
          barVal := fun r => by
            change Counter.value _ ((s.history ++ _).filterMap _) _ = _
            rw [htr, hi.barVal r]
          cntVal := fun r ch => by
            dsimp only
            rw [hCell, if_neg (by simp [cntCell]), hi.cntVal r ch]
            have hiff : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
              exists_congr (fun k => hDoneEq r ch k)
            have hcnt : prodArrCount gh'.pSt r ch = prodArrCount gh.pSt r ch := by
              unfold prodArrCount; congr 1; ext k; simp [hCntEq]
            simp [hiff, hcnt]
          gemmDoneVal := fun r ch => by
            dsimp only
            rw [hCell, if_neg (by simp [gemmDoneCell]), hi.gemmDoneVal r ch]
            have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
              exists_congr (fun k => by rw [hPubEq])
            simp [hiff]
          topkDoneVal := fun r ch => by
            dsimp only
            rw [hCell, if_neg (by simp [topkDoneCell]), hi.topkDoneVal r ch]
          gemmVal := fun r t k ch p h => by
            dsimp only
            rw [hCell]
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hcond : (gemmCell g r.val t.val k.val ch.val p.val).space = .global r.val ∧
                  (gemmCell g r.val t.val k.val ch.val p.val).region = "grouped_gemm_out" := ⟨rfl, rfl⟩
              rw [if_pos hcond]
              change (match prodStoreVal g inp r ch k (gemmOff g t.val k.val ch.val p.val) with
                | some v => v | none => _) = _
              rw [prodStoreVal_at]
            · have h' : (gh.pSt r ch k).passedStore = true := by simpa [gh', heq] using h
              split_ifs with hcond
              · change (match prodStoreVal g inp r₀ ch₀ k₀ (gemmOff g t.val k.val ch.val p.val) with
                  | some v => v | none => s.mem.cell (gemmCell g r.val t.val k.val ch.val p.val)) = _
                cases hv : prodStoreVal g inp r₀ ch₀ k₀ (gemmOff g t.val k.val ch.val p.val) with
                | none => exact hi.gemmVal r t k ch p h'
                | some _ =>
                  have hsome : (prodStoreVal g inp r₀ ch₀ k₀ (gemmOff g t.val k.val ch.val p.val)).isSome := by
                    simp [hv]
                  obtain ⟨t', p', hoff⟩ := (prodStoreVal_isSome_iff g inp r₀ ch₀ k₀ _).mp hsome
                  obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hoff
                  have hr : r = r₀ := by
                    have hs := hcond.1; simp [gemmCell] at hs; exact Fin.ext hs
                  exact False.elim (heq ⟨hr, hch, hk⟩)
              · exact hi.gemmVal r t k ch p h'
          reduceVal := fun r t ch p h => by
            dsimp only; rw [hCell, if_neg (by simp [reduceCell])]; exact hi.reduceVal r t ch p h
          outVal := fun r t ch p h => by
            dsimp only; rw [hCell, if_neg (by simp [outCell])]; exact hi.outVal r t ch p h
          frame := fun q hq => by
            dsimp only; rw [hCell]
            split_ifs with hcond
            · cases hv : prodStoreVal g inp r₀ ch₀ k₀ q.offset with
              | none => exact hi.frame q hq
              | some _ =>
                have hsome : (prodStoreVal g inp r₀ ch₀ k₀ q.offset).isSome := by simp [hv]
                obtain ⟨t', p', hoff⟩ := (prodStoreVal_isSome_iff g inp r₀ ch₀ k₀ q.offset).mp hsome
                have hqeq : q = gemmCell g r₀.val t'.val k₀.val ch₀.val p'.val := by
                  cases q; cases hcond.1; cases hcond.2; cases hoff; rfl
                exact False.elim (hq (hqeq.symm ▸ WrittenByMultiRank.gemm r₀ t' k₀ ch₀ p'))
            · exact hi.frame q hq }⟩
    | doneReady | pubReady =>
      have hDoneCase : gh.pSt r₀ ch₀ k₀ = .doneReady ∨ gh.pSt r₀ ch₀ k₀ = .pubReady := by
        rw [hst]; first | exact Or.inl rfl | exact Or.inr rfl
      rcases hDoneCase with hd | hp
      · rw [hd] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
        simp only [repMultiRankLaunch, program_prod, prodProg] at hsegDef; subst hsegDef
        simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
        let gh' : Ghost g :=
          { gh with pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .doneNonLast else gh.pSt r ch k }
        have hStoreEq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hd, ProdStage.passedStore]
          · rfl
        have hCntEq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hd, ProdStage.passedCnt]
          · rfl
        have hLastEq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hd, ProdStage.isLast]
          · rfl
        have hPubEq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hd, ProdStage.passedPub]
          · rfl
        have hDoneEq : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hd]
          · rfl
        refine ⟨gh',
          { pendingNil := hi.pendingNil
            otherNone := fun b hb => by
              dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
              exact hi.otherNone b hb
            prodAt := fun r ch k => by
              dsimp only [gh']; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
              · rcases heq with ⟨rfl, rfl, rfl⟩
                rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]
                simp [ProdAt, repMultiRankLaunch, prodProg, Next.cursor]
              · rw [Function.update_of_ne (fun h => heq (prod_inj h)), if_neg heq]
                exact hi.prodAt r ch k
            consAt := fun r p => by
              dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]
              exact hi.consAt r p
            histClass := fun i occ hget => by
              by_cases hlt : i < s.history.length
              · rw [getElem?_append_old hlt] at hget
                exact occClass_mono_prod (hi.histClass i occ hget)
                  (fun r ch k h => ⟨by rw [hStoreEq]; exact h, rfl⟩)
                  (fun r ch k h => ⟨by rw [hCntEq]; exact h, rfl⟩)
                  (fun r ch k h => ⟨by rw [hPubEq]; exact h, rfl⟩)
                  (fun r ch k h => ⟨(hDoneEq r ch k).mpr h, rfl⟩)
                  rfl ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
              · have hi_eq : i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
                subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
                exact .emptySeg _ _
            prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
              hi.prodUniqueLast r ch k₁ k₂ (by rw [← hLastEq]; exact h1) (by rw [← hLastEq]; exact h2)
            prodLastAllArrived := fun r ch k h1 k' => by
              rw [hCntEq]; exact hi.prodLastAllArrived r ch k (by rw [← hLastEq]; exact h1) k'
            prodAllArrivedHasLast := fun r ch hall => by
              obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hCntEq]; exact hall k')
              exact ⟨k, by rw [hLastEq]; exact hk⟩
            atProdStore := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdStore r ch k (by rw [← hStoreEq]; exact h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atProdCnt := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdCnt r ch k (by rw [← hCntEq]; exact h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atProdPub := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdPub r ch k (by rw [← hPubEq]; exact h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atProdReset := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdReset r ch k ((hDoneEq r ch k).mp h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsGemmWait := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsLocalRed := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPreArr := fun r p ch h =>
              let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
               by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
            atConsPreWait := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsPreWait r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPub := fun r ch h =>
              let ⟨hl, hg⟩ := hi.atConsPub r ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPoll := fun r ch peer h =>
              let ⟨hl, hg⟩ := hi.atConsPoll r ch peer h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPostArr := fun r p ch h =>
              let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
               by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
            atConsPostWait := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsPostWait r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsAR := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsAR r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rw [← hCntEq]; exact h)
            ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne =>
              hi.ltCntToLastCnt r ch k₁ k₂ (by rw [← hCntEq]; exact h1) (by rw [← hLastEq]; exact h2) hne
            ltLastCntToPub := fun r ch k h => hi.ltLastCntToPub r ch k (by rw [← hPubEq]; exact h)
            ltPubToReset := fun r ch k h => hi.ltPubToReset r ch k ((hDoneEq r ch k).mp h)
            gemmWaitNeedsPub := fun r p ch h => by
              obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
              exact ⟨⟨k, by rw [hPubEq]; exact hk⟩, hlt⟩
            ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
            ltLocalRedToPreArr := hi.ltLocalRedToPreArr
            preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
            ltPreWaitToPub := hi.ltPreWaitToPub
            pollNeedsPeerPub := hi.pollNeedsPeerPub
            ltPollToPostArr := hi.ltPollToPostArr
            postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
            ltPostWaitToAR := hi.ltPostWaitToAR
            barArrFull := fun r p => by
              have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
                (o := Occurrence.segment (prod g r₀ ch₀ k₀) ∅ ∅) r (cons g r p)
              simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
              change barArrivalsIn g (s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ ∅]) (s.history.length + 1) r (cons g r p) = _
              rw [h1, hi.barArrFull r p]
            barVal := fun r => by
              change Counter.value _ ((s.history ++ _).filterMap _) _ = _
              rw [htr, hi.barVal r]
            cntVal := fun r ch => by
              rw [hi.cntVal r ch]
              have hiff : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
                exists_congr (fun k => hDoneEq r ch k)
              have hcnt : prodArrCount gh'.pSt r ch = prodArrCount gh.pSt r ch := by
                unfold prodArrCount; congr 1; ext k; simp [hCntEq]
              simp [hiff, hcnt]
            gemmDoneVal := fun r ch => by
              rw [hi.gemmDoneVal r ch]
              have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
                exists_congr (fun k => by rw [hPubEq])
              simp [hiff]
            topkDoneVal := hi.topkDoneVal
            gemmVal := fun r t k ch p h => hi.gemmVal r t k ch p (by rw [← hStoreEq]; exact h)
            reduceVal := hi.reduceVal
            outVal := hi.outVal
            frame := hi.frame }⟩
      · rw [hp] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
        simp only [repMultiRankLaunch, program_prod, prodProg] at hsegDef; subst hsegDef
        simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
        let gh' : Ghost g :=
          { gh with pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .pubWait else gh.pSt r ch k }
        have hStoreEq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp, ProdStage.passedStore]
          · rfl
        have hCntEq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp, ProdStage.passedCnt]
          · rfl
        have hLastEq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp, ProdStage.isLast]
          · rfl
        have hPubEq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp, ProdStage.passedPub]
          · rfl
        have hDoneEq : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := by
          intro r ch k; dsimp only [gh']; split_ifs with h
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp]
          · rfl
        refine ⟨gh',
          { pendingNil := hi.pendingNil
            otherNone := fun b hb => by
              dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
              exact hi.otherNone b hb
            prodAt := fun r ch k => by
              dsimp only [gh']; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
              · rcases heq with ⟨rfl, rfl, rfl⟩
                rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]
                simp [ProdAt, repMultiRankLaunch, prodProg, Next.cursor]
              · rw [Function.update_of_ne (fun h => heq (prod_inj h)), if_neg heq]
                exact hi.prodAt r ch k
            consAt := fun r p => by
              dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]
              exact hi.consAt r p
            histClass := fun i occ hget => by
              by_cases hlt : i < s.history.length
              · rw [getElem?_append_old hlt] at hget
                exact occClass_mono_prod (hi.histClass i occ hget)
                  (fun r ch k h => ⟨by rw [hStoreEq]; exact h, rfl⟩)
                  (fun r ch k h => ⟨by rw [hCntEq]; exact h, rfl⟩)
                  (fun r ch k h => ⟨by rw [hPubEq]; exact h, rfl⟩)
                  (fun r ch k h => ⟨(hDoneEq r ch k).mpr h, rfl⟩)
                  rfl ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
              · have hi_eq : i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
                subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
                exact .emptySeg _ _
            prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
              hi.prodUniqueLast r ch k₁ k₂ (by rw [← hLastEq]; exact h1) (by rw [← hLastEq]; exact h2)
            prodLastAllArrived := fun r ch k h1 k' => by
              rw [hCntEq]; exact hi.prodLastAllArrived r ch k (by rw [← hLastEq]; exact h1) k'
            prodAllArrivedHasLast := fun r ch hall => by
              obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hCntEq]; exact hall k')
              exact ⟨k, by rw [hLastEq]; exact hk⟩
            atProdStore := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdStore r ch k (by rw [← hStoreEq]; exact h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atProdCnt := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdCnt r ch k (by rw [← hCntEq]; exact h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atProdPub := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdPub r ch k (by rw [← hPubEq]; exact h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atProdReset := fun r ch k h =>
              let ⟨hl, hg⟩ := hi.atProdReset r ch k ((hDoneEq r ch k).mp h)
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsGemmWait := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsLocalRed := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPreArr := fun r p ch h =>
              let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
               by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
            atConsPreWait := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsPreWait r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPub := fun r ch h =>
              let ⟨hl, hg⟩ := hi.atConsPub r ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPoll := fun r ch peer h =>
              let ⟨hl, hg⟩ := hi.atConsPoll r ch peer h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsPostArr := fun r p ch h =>
              let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
               by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
            atConsPostWait := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsPostWait r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            atConsAR := fun r p ch h =>
              let ⟨hl, hg⟩ := hi.atConsAR r p ch h
              ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
            ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rw [← hCntEq]; exact h)
            ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne =>
              hi.ltCntToLastCnt r ch k₁ k₂ (by rw [← hCntEq]; exact h1) (by rw [← hLastEq]; exact h2) hne
            ltLastCntToPub := fun r ch k h => hi.ltLastCntToPub r ch k (by rw [← hPubEq]; exact h)
            ltPubToReset := fun r ch k h => hi.ltPubToReset r ch k ((hDoneEq r ch k).mp h)
            gemmWaitNeedsPub := fun r p ch h => by
              obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
              exact ⟨⟨k, by rw [hPubEq]; exact hk⟩, hlt⟩
            ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
            ltLocalRedToPreArr := hi.ltLocalRedToPreArr
            preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
            ltPreWaitToPub := hi.ltPreWaitToPub
            pollNeedsPeerPub := hi.pollNeedsPeerPub
            ltPollToPostArr := hi.ltPollToPostArr
            postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
            ltPostWaitToAR := hi.ltPostWaitToAR
            barArrFull := fun r p => by
              have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
                (o := Occurrence.segment (prod g r₀ ch₀ k₀) ∅ ∅) r (cons g r p)
              simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
              change barArrivalsIn g (s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ ∅]) (s.history.length + 1) r (cons g r p) = _
              rw [h1, hi.barArrFull r p]
            barVal := fun r => by
              change Counter.value _ ((s.history ++ _).filterMap _) _ = _
              rw [htr, hi.barVal r]
            cntVal := fun r ch => by
              rw [hi.cntVal r ch]
              have hiff : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
                exists_congr (fun k => hDoneEq r ch k)
              have hcnt : prodArrCount gh'.pSt r ch = prodArrCount gh.pSt r ch := by
                unfold prodArrCount; congr 1; ext k; simp [hCntEq]
              simp [hiff, hcnt]
            gemmDoneVal := fun r ch => by
              rw [hi.gemmDoneVal r ch]
              have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
                exists_congr (fun k => by rw [hPubEq])
              simp [hiff]
            topkDoneVal := hi.topkDoneVal
            gemmVal := fun r t k ch p h => hi.gemmVal r t k ch p (by rw [← hStoreEq]; exact h)
            reduceVal := hi.reduceVal
            outVal := hi.outVal
            frame := hi.frame }⟩
    | resetReady =>
      rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
      simp only [repMultiRankLaunch, program_prod, prodProg, ↓reduceIte] at hsegDef; subst hsegDef
      simp only [prodResetSeg, Option.some.injEq] at hrun; subst hrun
      have hPub0 : (gh.pSt r₀ ch₀ k₀).passedPub = true := by simp [hst, ProdStage.passedPub]
      have hLast0 : (gh.pSt r₀ ch₀ k₀).isLast = true := by simp [hst, ProdStage.isLast]
      let gh' : Ghost g :=
        { gh with
          pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .doneLast else gh.pSt r ch k
          iProdReset := fun r ch => if r = r₀ ∧ ch = ch₀ then s.history.length else gh.iProdReset r ch }
      have hStoreEq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedStore]
        · rfl
      have hCntEq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedCnt]
        · rfl
      have hLastEq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.isLast]
        · rfl
      have hPubEq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedPub]
        · rfl
      have hNoOldDone : ∀ k, gh.pSt r₀ ch₀ k ≠ .doneLast := by
        intro k hk
        have hkl : (gh.pSt r₀ ch₀ k).isLast = true := by simp [hk, ProdStage.isLast]
        have heq := hi.prodUniqueLast r₀ ch₀ k k₀ hkl hLast0
        subst heq; simp [hst] at hk
      have hCell : ∀ q, (writeLocalMap s.mem (prod g r₀ ch₀ k₀) "gemm_counter"
          (fun o => if o = ch₀.val then some (.of .nat 0) else none)).cell q =
          if q = cntCell r₀.val ch₀.val then .of .nat 0 else s.mem.cell q := by
        intro q
        change (writeLocalMap s.mem (.cta ⟨r₀.val, [g.P + ch₀.val * g.K + k₀.val]⟩) "gemm_counter"
          (fun o => if o = ch₀.val then some (.of .nat 0) else none)).cell q = _
        rw [writeLocalMap_cell s.mem ⟨r₀.val, [g.P + ch₀.val * g.K + k₀.val]⟩ "gemm_counter" _ (plain_cnt _)]
        by_cases hq : q = cntCell r₀.val ch₀.val
        · subst hq; simp [cntCell]
        · rw [if_neg hq]; split_ifs with hcond h1
          · exact False.elim (hq (by cases q; cases hcond.1; cases hcond.2; cases h1; rfl))
          · rfl
          · rfl
      refine ⟨gh',
        { pendingNil := hi.pendingNil
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]
              simp [ProdAt, repMultiRankLaunch, prodProg, Next.cursor]
            · rw [Function.update_of_ne (fun h => heq (prod_inj h)), if_neg heq]
              exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]
            exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_prod (hi.histClass i occ hget)
                (fun r ch k h => ⟨by rw [hStoreEq]; exact h, rfl⟩)
                (fun r ch k h => ⟨by rw [hCntEq]; exact h, rfl⟩)
                (fun r ch k h => ⟨by rw [hPubEq]; exact h, rfl⟩)
                (fun r ch k h => ?_)
                rfl ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
              have hne : ¬ (r = r₀ ∧ ch = ch₀) := by
                rintro ⟨rfl, rfl⟩; exact hNoOldDone k h
              dsimp only [gh']
              refine ⟨?_, by rw [if_neg hne]⟩
              rw [if_neg (fun ⟨h1, h2, _⟩ => hne ⟨h1, h2⟩)]; exact h
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iProdReset r₀ ch₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .prodReset r₀ ch₀ k₀ (by simp [gh'])
          prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
            hi.prodUniqueLast r ch k₁ k₂ (by rw [← hLastEq]; exact h1) (by rw [← hLastEq]; exact h2)
          prodLastAllArrived := fun r ch k h1 k' => by
            rw [hCntEq]; exact hi.prodLastAllArrived r ch k (by rw [← hLastEq]; exact h1) k'
          prodAllArrivedHasLast := fun r ch hall => by
            obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hCntEq]; exact hall k')
            exact ⟨k, by rw [hLastEq]; exact hk⟩
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k (by rw [← hStoreEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k (by rw [← hCntEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k (by rw [← hPubEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              have hk : k = k₀ := by
                by_contra hne
                have h' : gh.pSt r ch k = .doneLast := by simpa [gh', hne] using h
                exact hNoOldDone k h'
              subst hk
              have hi0 : gh'.iProdReset r ch = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, by rw [getElem?_append_new]; rfl⟩
            · have h' : gh.pSt r ch k = .doneLast := by
                have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨h1, h2, _⟩ => heq ⟨h1, h2⟩
                simpa [gh', hne3] using h
              have hi0 : gh'.iProdReset r ch = gh.iProdReset r ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atProdReset r ch k h'
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rw [← hCntEq]; exact h)
          ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne =>
            hi.ltCntToLastCnt r ch k₁ k₂ (by rw [← hCntEq]; exact h1) (by rw [← hLastEq]; exact h2) hne
          ltLastCntToPub := fun r ch k h => hi.ltLastCntToPub r ch k (by rw [← hPubEq]; exact h)
          ltPubToReset := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              have hi0 : gh'.iProdReset r ch = s.history.length := by simp [gh']
              rw [hi0]; exact (hi.atProdPub r ch k₀ hPub0).1
            · have h' : gh.pSt r ch k = .doneLast := by
                have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨h1, h2, _⟩ => heq ⟨h1, h2⟩
                simpa [gh', hne3] using h
              have hi0 : gh'.iProdReset r ch = gh.iProdReset r ch := by simp [gh', heq]
              rw [hi0]; exact hi.ltPubToReset r ch k h'
          gemmWaitNeedsPub := fun r p ch h => by
            obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
            exact ⟨⟨k, by rw [hPubEq]; exact hk⟩, hlt⟩
          ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
          ltLocalRedToPreArr := hi.ltLocalRedToPreArr
          preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
          ltPreWaitToPub := hi.ltPreWaitToPub
          pollNeedsPeerPub := hi.pollNeedsPeerPub
          ltPollToPostArr := hi.ltPollToPostArr
          postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
          ltPostWaitToAR := hi.ltPostWaitToAR
          barArrFull := fun r p => by
            have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
              (o := Occurrence.segment (prod g r₀ ch₀ k₀) ∅ {cntCell r₀.val ch₀.val}) r (cons g r p)
            simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
            change barArrivalsIn g (s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ {cntCell r₀.val ch₀.val}]) (s.history.length + 1) r (cons g r p) = _
            rw [h1, hi.barArrFull r p]
          barVal := fun r => by
            change Counter.value _ ((s.history ++ _).filterMap _) _ = _
            rw [htr, hi.barVal r]
          cntVal := fun r ch => by
            dsimp only; rw [hCell]
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              rw [if_pos rfl, if_pos ⟨k₀, by simp [gh']⟩]
            · have hne : cntCell r.val ch.val ≠ cntCell r₀.val ch₀.val := by
                intro h; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at h
                exact heq ⟨Fin.ext h.1, Fin.ext h.2.2⟩
              rw [if_neg hne, hi.cntVal r ch]
              have hiff : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
                exists_congr (fun k => by
                  have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨h1, h2, _⟩ => heq ⟨h1, h2⟩
                  simp [gh', hne3])
              have hcnt : prodArrCount gh'.pSt r ch = prodArrCount gh.pSt r ch := by
                unfold prodArrCount; congr 1; ext k; simp [hCntEq]
              simp [hiff, hcnt]
          gemmDoneVal := fun r ch => by
            dsimp only; rw [hCell, if_neg (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r ch]
            have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
              exists_congr (fun k => by rw [hPubEq])
            simp [hiff]
          topkDoneVal := fun r ch => by
            dsimp only; rw [hCell, if_neg (by simp [topkDoneCell, cntCell]), hi.topkDoneVal r ch]
          gemmVal := fun r t k ch p h => by
            dsimp only; rw [hCell, if_neg (by simp [gemmCell, cntCell])]
            exact hi.gemmVal r t k ch p (by rw [← hStoreEq]; exact h)
          reduceVal := fun r t ch p h => by
            dsimp only; rw [hCell, if_neg (by simp [reduceCell, cntCell])]
            exact hi.reduceVal r t ch p h
          outVal := fun r t ch p h => by
            dsimp only; rw [hCell, if_neg (by simp [outCell, cntCell])]
            exact hi.outVal r t ch p h
          frame := fun q hq => by
            dsimp only; rw [hCell, if_neg (fun h => by subst h; exact hq (.cnt r₀ ch₀))]; exact hi.frame q hq }⟩
  | @fire _ e rest cont final vs atPC _ fg =>
    have hAt := hi.prodAt r₀ ch₀ k₀
    cases hst : gh.pSt r₀ ch₀ k₀ with
    | storeReady | doneReady | doneNonLast | pubReady | resetReady | doneLast =>
      rw [hst] at hAt; rw [hAt] at atPC; cases atPC
    | cntWait =>
      rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
      obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
      cases hf
      rw [hi.pendingNil] at hfin; subst hfin; subst hvs
      have htr : (s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) (prodCounterEmit true g r₀ ch₀ k₀)]).filterMap
          Occurrence.event? = s.trace ++ [(prod g r₀ ch₀ k₀, (prodCounterEmit true g r₀ ch₀ k₀).event)] :=
        trace_append_issued s.history _ _
      have hNotCnt0 : (gh.pSt r₀ ch₀ k₀).passedCnt = false := by simp [hst, ProdStage.passedCnt]
      have hNoLast0 : ∀ k, (gh.pSt r₀ ch₀ k).isLast = false := by
        intro k; cases hl : (gh.pSt r₀ ch₀ k).isLast with
        | false => rfl
        | true =>
          have hall := hi.prodLastAllArrived r₀ ch₀ k hl k₀
          simp [hNotCnt0] at hall
      have hNoDone0 : ¬ ∃ k, gh.pSt r₀ ch₀ k = .doneLast := by
        rintro ⟨k, hk⟩; have h1 := hNoLast0 k; simp [hk, ProdStage.isLast] at h1
      have hOldCell : s.mem.cell (cntCell r₀.val ch₀.val) = .of .nat (prodArrCount gh.pSt r₀ ch₀) := by
        have hc := hi.cntVal r₀ ch₀; rw [if_neg hNoDone0] at hc; exact hc
      have hCntLt : prodArrCount gh.pSt r₀ ch₀ < g.K :=
        card_filter_lt_of_false (fun k => (gh.pSt r₀ ch₀ k).passedCnt) k₀ hNotCnt0
      have hlen : ∀ {n}, n < s.history.length →
          n < (s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) (prodCounterEmit true g r₀ ch₀ k₀)]).length := by
        intro n hn; simp; omega
      let isFinal : Bool := decide (prodArrCount gh.pSt r₀ ch₀ = g.K - 1)
      let nextSt : ProdStage := if isFinal then .pubReady else .doneReady
      let gh' : Ghost g :=
        { gh with
          pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then nextSt else gh.pSt r ch k
          iProdCnt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then s.history.length else gh.iProdCnt r ch k }
      have hStoreEq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩
          dsimp only [nextSt]; split_ifs <;> simp [hst, ProdStage.passedStore]
        · rfl
      have hPubEq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩
          dsimp only [nextSt]; split_ifs <;> simp [hst, ProdStage.passedPub]
        · rfl
      have hDoneEq : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩
          dsimp only [nextSt]; split_ifs <;> simp [hst]
        · rfl
      have hNextCnt : nextSt.passedCnt = true := by
        dsimp only [nextSt]; split_ifs <;> rfl
      have hNextLast : nextSt.isLast = isFinal := by
        dsimp only [nextSt]; cases isFinal <;> rfl
      have hNewArrCount : prodArrCount gh'.pSt r₀ ch₀ = prodArrCount gh.pSt r₀ ch₀ + 1 := by
        unfold prodArrCount
        have hset : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r₀ ch₀ k).passedCnt = true) =
            (Finset.univ.filter fun k : Fin g.K => (if k = k₀ then true else (gh.pSt r₀ ch₀ k).passedCnt) = true) := by
          ext k; simp only [Finset.mem_filter, Finset.mem_univ, true_and, gh']
          by_cases hk : k = k₀
          · subst hk; simp [hNextCnt]
          · simp [hk]
        rw [hset]
        exact card_filter_insert_fin (fun k => (gh.pSt r₀ ch₀ k).passedCnt) k₀ hNotCnt0
      have hPutVal : w.put s.mem (cntCell r₀.val ch₀.val)
          (match (s.mem.cell (cntCell r₀.val ch₀.val)).readAs .nat with
           | some n => .of .nat (n + 1) | none => .of .nat 1) =
          w.put s.mem (cntCell r₀.val ch₀.val) (.of .nat (prodArrCount gh.pSt r₀ ch₀ + 1)) := by
        rw [hOldCell]; rfl
      refine ⟨gh',
        { pendingNil := rfl
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]
              dsimp only [nextSt, isFinal]
              rw [hOldCell]
              by_cases hf : prodArrCount gh.pSt r ch = g.K - 1
              · simp [ProdAt, hf]
              · simp [ProdAt, hf]
            · rw [Function.update_of_ne (fun h => heq (prod_inj h)), if_neg heq]
              exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]
            exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_prod (hi.histClass i occ hget)
                (fun r ch k h => ⟨by rw [hStoreEq]; exact h, rfl⟩)
                (fun r ch k h => ?_)
                (fun r ch k h => ⟨by rw [hPubEq]; exact h, rfl⟩)
                (fun r ch k h => ⟨(hDoneEq r ch k).mpr h, rfl⟩)
                rfl ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
              have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := by
                rintro ⟨rfl, rfl, rfl⟩; simp [hNotCnt0] at h
              dsimp only [gh']; rw [if_neg hne, if_neg hne]; exact ⟨h, rfl⟩
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iProdCnt r₀ ch₀ k₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .prodCnt r₀ ch₀ k₀ (by simp [gh', hNextCnt])
          prodUniqueLast := fun r ch k₁ k₂ h1 h2 => by
            by_cases hrc : r = r₀ ∧ ch = ch₀
            · rcases hrc with ⟨rfl, rfl⟩
              have hk1 : k₁ = k₀ := by
                by_contra hne
                have h1' : (gh.pSt r ch k₁).isLast = true := by simpa [gh', hne] using h1
                rw [hNoLast0 k₁] at h1'; cases h1'
              have hk2 : k₂ = k₀ := by
                by_contra hne
                have h2' : (gh.pSt r ch k₂).isLast = true := by simpa [gh', hne] using h2
                rw [hNoLast0 k₂] at h2'; cases h2'
              exact hk1.trans hk2.symm
            · have h1' : (gh.pSt r ch k₁).isLast = true := by
                have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k₁ = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
                simpa [gh', hne] using h1
              have h2' : (gh.pSt r ch k₂).isLast = true := by
                have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k₂ = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
                simpa [gh', hne] using h2
              exact hi.prodUniqueLast r ch k₁ k₂ h1' h2'
          prodLastAllArrived := fun r ch k h1 k' => by
            by_cases hrc : r = r₀ ∧ ch = ch₀
            · rcases hrc with ⟨rfl, rfl⟩
              have hk : k = k₀ := by
                by_contra hne
                have h1' : (gh.pSt r ch k).isLast = true := by simpa [gh', hne] using h1
                rw [hNoLast0 k] at h1'; cases h1'
              subst hk
              have hfinEq : prodArrCount gh.pSt r ch = g.K - 1 := by
                have h' : isFinal = true := by simpa [gh', hNextLast] using h1
                exact of_decide_eq_true h'
              dsimp only [gh']
              by_cases hk' : k' = k
              · subst hk'; simp [hNextCnt]
              · simp only [hk', and_false, ↓reduceIte]
                exact all_true_of_card_eq_sub_one (fun j => (gh.pSt r ch j).passedCnt) k hNotCnt0 hfinEq k' hk'
            · have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
              have hne' : ¬ (r = r₀ ∧ ch = ch₀ ∧ k' = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
              dsimp only [gh']; rw [if_neg hne']
              exact hi.prodLastAllArrived r ch k (by simpa [gh', hne] using h1) k'
          prodAllArrivedHasLast := fun r ch hall => by
            by_cases hrc : r = r₀ ∧ ch = ch₀
            · rcases hrc with ⟨rfl, rfl⟩
              have hfull : prodArrCount gh'.pSt r ch = g.K := by
                unfold prodArrCount
                have hf : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) = Finset.univ := by
                  ext k; simp [hall k]
                rw [hf, Finset.card_univ, Fintype.card_fin]
              have heq : prodArrCount gh.pSt r ch = g.K - 1 := by omega
              refine ⟨k₀, ?_⟩
              simp [gh', hNextLast, isFinal, heq]
            · obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by
                have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k' = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
                simpa [gh', hne] using hall k')
              have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
              exact ⟨k, by dsimp only [gh']; rw [if_neg hne]; exact hk⟩
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k (by rw [← hStoreEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iProdCnt r ch k = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, getElem?_append_new _ _⟩
            · have h' : (gh.pSt r ch k).passedCnt = true := by simpa [gh', heq] using h
              have hi0 : gh'.iProdCnt r ch k = gh.iProdCnt r ch k := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atProdCnt r ch k h'
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k (by rw [← hPubEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k ((hDoneEq r ch k).mp h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iProdCnt r ch k = s.history.length := by simp [gh']
              rw [hi0]
              exact (hi.atProdStore r ch k (by simp [hst, ProdStage.passedStore])).1
            · have h' : (gh.pSt r ch k).passedCnt = true := by simpa [gh', heq] using h
              have hi0 : gh'.iProdCnt r ch k = gh.iProdCnt r ch k := by simp [gh', heq]
              rw [hi0]; exact hi.ltStoreToCnt r ch k h'
          ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne => by
            by_cases hrc : r = r₀ ∧ ch = ch₀
            · rcases hrc with ⟨rfl, rfl⟩
              have hk2 : k₂ = k₀ := by
                by_contra hne2
                have h2' : (gh.pSt r ch k₂).isLast = true := by simpa [gh', hne2] using h2
                rw [hNoLast0 k₂] at h2'; cases h2'
              subst hk2
              have h1' : (gh.pSt r ch k₁).passedCnt = true := by simpa [gh', hne] using h1
              have hi1 : gh'.iProdCnt r ch k₁ = gh.iProdCnt r ch k₁ := by simp [gh', hne]
              have hi2 : gh'.iProdCnt r ch k₂ = s.history.length := by simp [gh']
              rw [hi1, hi2]; exact (hi.atProdCnt r ch k₁ h1').1
            · have hne1 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k₁ = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
              have hne2 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k₂ = k₀) := fun ⟨a, b, _⟩ => hrc ⟨a, b⟩
              have h1' : (gh.pSt r ch k₁).passedCnt = true := by simpa [gh', hne1] using h1
              have h2' : (gh.pSt r ch k₂).isLast = true := by simpa [gh', hne2] using h2
              dsimp only [gh']; rw [if_neg hne1, if_neg hne2]
              exact hi.ltCntToLastCnt r ch k₁ k₂ h1' h2' hne
          ltLastCntToPub := fun r ch k h => by
            have h' : (gh.pSt r ch k).passedPub = true := by rw [← hPubEq]; exact h
            have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedPub] at h'
            dsimp only [gh']; rw [if_neg hne]; exact hi.ltLastCntToPub r ch k h'
          ltPubToReset := fun r ch k h => hi.ltPubToReset r ch k ((hDoneEq r ch k).mp h)
          gemmWaitNeedsPub := fun r p ch h => by
            obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
            exact ⟨⟨k, by rw [hPubEq]; exact hk⟩, hlt⟩
          ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
          ltLocalRedToPreArr := hi.ltLocalRedToPreArr
          preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
          ltPreWaitToPub := hi.ltPreWaitToPub
          pollNeedsPeerPub := hi.pollNeedsPeerPub
          ltPollToPostArr := hi.ltPollToPostArr
          postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
          ltPostWaitToAR := hi.ltPostWaitToAR
          barArrFull := fun r p => by
            rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
            simp only [Occurrence.event?, prodCounterEmit, Event.bump?, reduceCtorEq, and_false,
              decide_false, ↓reduceIte, Nat.add_zero]
            rfl
          barVal := fun r => by
            change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
            rw [barVal_append_issued_none _ _ _ _ _ (by simp [prodCounterEmit, Event.bump?]), hi.barVal r]
          cntVal := fun r ch => by
            change (w.put s.mem (cntCell r₀.val ch₀.val)
              (match (s.mem.cell (cntCell r₀.val ch₀.val)).readAs .nat with
               | some n => .of .nat (n + 1) | none => .of .nat 1)).cell (cntCell r.val ch.val) = _
            rw [hPutVal]
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              rw [w.read_same]
              have hNoDone' : ¬ ∃ k, gh'.pSt r ch k = .doneLast := by
                rintro ⟨k, hk⟩; exact hNoDone0 ⟨k, (hDoneEq r ch k).mp hk⟩
              rw [if_neg hNoDone', hNewArrCount]
            · have hne : cntCell r.val ch.val ≠ cntCell r₀.val ch₀.val := by
                intro h; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at h
                exact heq ⟨Fin.ext h.1, Fin.ext h.2.2⟩
              rw [w.read_other _ _ _ _ hne, hi.cntVal r ch]
              have hiff : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
                exists_congr (fun k => hDoneEq r ch k)
              have hcnt : prodArrCount gh'.pSt r ch = prodArrCount gh.pSt r ch := by
                unfold prodArrCount; congr 1; ext k
                have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => heq ⟨a, b⟩
                simp [gh', hne3]
              simp [hiff, hcnt]
          gemmDoneVal := fun r ch => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r ch]
            have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
              exists_congr (fun k => by rw [hPubEq])
            simp [hiff]
          topkDoneVal := fun r ch => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [topkDoneCell, cntCell]), hi.topkDoneVal r ch]
          gemmVal := fun r t k ch p h => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [gemmCell, cntCell])]
            exact hi.gemmVal r t k ch p (by rw [← hStoreEq]; exact h)
          reduceVal := fun r t ch p h => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [reduceCell, cntCell])]
            exact hi.reduceVal r t ch p h
          outVal := fun r t ch p h => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [outCell, cntCell])]
            exact hi.outVal r t ch p h
          frame := fun q hq => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (fun h => by subst h; exact hq (.cnt r₀ ch₀))]
            exact hi.frame q hq }⟩
    | pubWait =>
      rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
      obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
      cases hf
      rw [hi.pendingNil] at hfin; subst hfin; subst hvs
      have htr : (s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) (prodPublishEmit g r₀ ch₀ k₀)]).filterMap
          Occurrence.event? = s.trace ++ [(prod g r₀ ch₀ k₀, (prodPublishEmit g r₀ ch₀ k₀).event)] :=
        trace_append_issued s.history _ _
      have hLast0 : (gh.pSt r₀ ch₀ k₀).isLast = true := by simp [hst, ProdStage.isLast]
      have hNoPub0 : ¬ ∃ k, (gh.pSt r₀ ch₀ k).passedPub = true := by
        rintro ⟨k, hk⟩
        have hkl : (gh.pSt r₀ ch₀ k).isLast = true := by
          cases hsk : gh.pSt r₀ ch₀ k <;> simp [hsk, ProdStage.passedPub, ProdStage.isLast] at hk ⊢
        have heq := hi.prodUniqueLast r₀ ch₀ k k₀ hkl hLast0
        subst heq; simp [hst, ProdStage.passedPub] at hk
      have hOldFlag : s.mem.cell (gemmDoneCell r₀.val ch₀.val) = .of .nat 0 := by
        have hf := hi.gemmDoneVal r₀ ch₀; rw [if_neg hNoPub0] at hf; exact hf
      have hlen : ∀ {n}, n < s.history.length →
          n < (s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) (prodPublishEmit g r₀ ch₀ k₀)]).length := by
        intro n hn; simp; omega
      let gh' : Ghost g :=
        { gh with
          pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .resetReady else gh.pSt r ch k
          iProdPub := fun r ch => if r = r₀ ∧ ch = ch₀ then s.history.length else gh.iProdPub r ch }
      have hStoreEq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedStore]
        · rfl
      have hCntEq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.passedCnt]
        · rfl
      have hLastEq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst, ProdStage.isLast]
        · rfl
      have hDoneEq : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := by
        intro r ch k; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hst]
        · rfl
      have hPutVal : w.put s.mem (gemmDoneCell r₀.val ch₀.val)
          (match (s.mem.cell (gemmDoneCell r₀.val ch₀.val)).readAs .nat with
           | some n => .of .nat (n + 1) | none => .of .nat 1) =
          w.put s.mem (gemmDoneCell r₀.val ch₀.val) (.of .nat 1) := by
        rw [hOldFlag]; rfl
      refine ⟨gh',
        { pendingNil := rfl
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]; simp [ProdAt]
            · rw [Function.update_of_ne (fun h => heq (prod_inj h)), if_neg heq]
              exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r₀ ch₀ k₀ r p).symm]
            exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_prod (hi.histClass i occ hget)
                (fun r ch k h => ⟨by rw [hStoreEq]; exact h, rfl⟩)
                (fun r ch k h => ⟨by rw [hCntEq]; exact h, rfl⟩)
                (fun r ch k h => ?_)
                (fun r ch k h => ⟨(hDoneEq r ch k).mpr h, rfl⟩)
                rfl ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
              have hne : ¬ (r = r₀ ∧ ch = ch₀) := by rintro ⟨rfl, rfl⟩; exact hNoPub0 ⟨k, h⟩
              dsimp only [gh']
              refine ⟨?_, by rw [if_neg hne]⟩
              rw [if_neg (fun ⟨a, b, _⟩ => hne ⟨a, b⟩)]; exact h
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iProdPub r₀ ch₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .prodPub r₀ ch₀ k₀ (by simp [gh', ProdStage.passedPub])
          prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
            hi.prodUniqueLast r ch k₁ k₂ (by rw [← hLastEq]; exact h1) (by rw [← hLastEq]; exact h2)
          prodLastAllArrived := fun r ch k h1 k' => by
            rw [hCntEq]; exact hi.prodLastAllArrived r ch k (by rw [← hLastEq]; exact h1) k'
          prodAllArrivedHasLast := fun r ch hall => by
            obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hCntEq]; exact hall k')
            exact ⟨k, by rw [hLastEq]; exact hk⟩
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k (by rw [← hStoreEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k (by rw [← hCntEq]; exact h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              have hk : k = k₀ := by
                by_contra hne
                have h' : (gh.pSt r ch k).passedPub = true := by simpa [gh', hne] using h
                exact hNoPub0 ⟨k, h'⟩
              subst hk
              have hi0 : gh'.iProdPub r ch = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, getElem?_append_new _ _⟩
            · have h' : (gh.pSt r ch k).passedPub = true := by
                have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => heq ⟨a, b⟩
                simpa [gh', hne3] using h
              have hi0 : gh'.iProdPub r ch = gh.iProdPub r ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atProdPub r ch k h'
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k ((hDoneEq r ch k).mp h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rw [← hCntEq]; exact h)
          ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne =>
            hi.ltCntToLastCnt r ch k₁ k₂ (by rw [← hCntEq]; exact h1) (by rw [← hLastEq]; exact h2) hne
          ltLastCntToPub := fun r ch k h => by
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              have hk : k = k₀ := by
                by_contra hne
                have h' : (gh.pSt r ch k).passedPub = true := by simpa [gh', hne] using h
                exact hNoPub0 ⟨k, h'⟩
              subst hk
              have hi0 : gh'.iProdPub r ch = s.history.length := by simp [gh']
              rw [hi0]; exact (hi.atProdCnt r ch k (by simp [hst, ProdStage.passedCnt])).1
            · have h' : (gh.pSt r ch k).passedPub = true := by
                have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => heq ⟨a, b⟩
                simpa [gh', hne3] using h
              have hi0 : gh'.iProdPub r ch = gh.iProdPub r ch := by simp [gh', heq]
              rw [hi0]; exact hi.ltLastCntToPub r ch k h'
          ltPubToReset := fun r ch k h => by
            have h' := (hDoneEq r ch k).mp h
            have hne : ¬ (r = r₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl⟩; exact hNoPub0 ⟨k, by simp [h', ProdStage.passedPub]⟩
            dsimp only [gh']; rw [if_neg hne]; exact hi.ltPubToReset r ch k h'
          gemmWaitNeedsPub := fun r p ch h => by
            obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
            have hne : ¬ (r = r₀ ∧ ch = ch₀) := by rintro ⟨rfl, rfl⟩; exact hNoPub0 ⟨k, hk⟩
            have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => hne ⟨a, b⟩
            exact ⟨⟨k, by dsimp only [gh']; rw [if_neg hne3]; exact hk⟩,
              by dsimp only [gh']; rw [if_neg hne]; exact hlt⟩
          ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
          ltLocalRedToPreArr := hi.ltLocalRedToPreArr
          preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
          ltPreWaitToPub := hi.ltPreWaitToPub
          pollNeedsPeerPub := hi.pollNeedsPeerPub
          ltPollToPostArr := hi.ltPollToPostArr
          postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
          ltPostWaitToAR := hi.ltPostWaitToAR
          barArrFull := fun r p => by
            rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
            simp only [Occurrence.event?, prodPublishEmit, Event.bump?, reduceCtorEq, and_false,
              decide_false, ↓reduceIte, Nat.add_zero]
            rfl
          barVal := fun r => by
            change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
            rw [barVal_append_issued_none _ _ _ _ _ (by simp [prodPublishEmit, Event.bump?]), hi.barVal r]
          cntVal := fun r ch => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [cntCell, gemmDoneCell]), hi.cntVal r ch]
            have hiff : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
              exists_congr (fun k => hDoneEq r ch k)
            have hcnt : prodArrCount gh'.pSt r ch = prodArrCount gh.pSt r ch := by
              unfold prodArrCount; congr 1; ext k; simp [hCntEq]
            simp [hiff, hcnt]
          gemmDoneVal := fun r ch => by
            change (w.put s.mem (gemmDoneCell r₀.val ch₀.val)
              (match (s.mem.cell (gemmDoneCell r₀.val ch₀.val)).readAs .nat with
               | some n => .of .nat (n + 1) | none => .of .nat 1)).cell (gemmDoneCell r.val ch.val) = _
            rw [hPutVal]
            by_cases heq : r = r₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl⟩
              rw [w.read_same, if_pos ⟨k₀, by simp [gh', ProdStage.passedPub]⟩]
            · have hne : gemmDoneCell r.val ch.val ≠ gemmDoneCell r₀.val ch₀.val := by
                intro h; simp only [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at h
                exact heq ⟨Fin.ext h.1, Fin.ext h.2.2⟩
              rw [w.read_other _ _ _ _ hne, hi.gemmDoneVal r ch]
              have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
                exists_congr (fun k => by
                  have hne3 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := fun ⟨a, b, _⟩ => heq ⟨a, b⟩
                  simp [gh', hne3])
              simp [hiff]
          topkDoneVal := fun r ch => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [topkDoneCell, gemmDoneCell]), hi.topkDoneVal r ch]
          gemmVal := fun r t k ch p h => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [gemmCell, gemmDoneCell])]
            exact hi.gemmVal r t k ch p (by rw [← hStoreEq]; exact h)
          reduceVal := fun r t ch p h => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [reduceCell, gemmDoneCell])]
            exact hi.reduceVal r t ch p h
          outVal := fun r t ch p h => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (by simp [outCell, gemmDoneCell])]
            exact hi.outVal r t ch p h
          frame := fun q hq => by
            dsimp only [repMultiRankLaunch, multiRankLaunch]
            rw [w.read_other _ _ _ _ (fun h => by subst h; exact hq (.gemmDone r₀ ch₀))]
            exact hi.frame q hq }⟩

/-- Helper: strict chunk separation lemma for `ConsStage.rank`. -/
private theorem rank_chunk_sep {g : Geo} {ch₁ ch₂ : Fin g.C} {a b : Nat}
    (hb : b < chunkStride g)
    (h : 1 + ch₁.val * chunkStride g + a ≤ 1 + ch₂.val * chunkStride g + b) :
    ch₁.val < ch₂.val ∨ (ch₁ = ch₂ ∧ a ≤ b) := by
  by_cases hlt : ch₁.val < ch₂.val
  · exact Or.inl hlt
  · by_cases hgt : ch₂.val < ch₁.val
    · have hmul : (ch₂.val + 1) * chunkStride g ≤ ch₁.val * chunkStride g :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    · have heq : ch₁ = ch₂ := Fin.ext (by omega)
      subst heq
      exact Or.inr ⟨rfl, by omega⟩

/-- Consumer `.segment` step preservation for `MultiRankInv`. -/
private theorem multiRankInv_cons_seg_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    (r₀ : Fin g.R) (p₀ : Fin g.P) {pc : PC g} {seg : Segment} {m' : DistState}
    (atPC : s.pc (cons g r₀ p₀) = some (.ready pc))
    (hsegDef : seg = ((repMultiRankLaunch g inp reach w).program (cons g r₀ p₀)).segment pc)
    (hrun : seg.run s.mem = some m') :
    ∃ gh', MultiRankInv g inp reach w init gh'
      { s with
        mem := m'
        history := s.history ++ [.segment (cons g r₀ p₀) (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc (cons g r₀ p₀)
          (((repMultiRankLaunch g inp reach w).program (cons g r₀ p₀)).next pc s.mem).cursor } := by
  have hAt := hi.consAt r₀ p₀
  have hS := chunkStride g
  have hSpos : 12 + 2 * g.R = chunkStride g := rfl
  have hR2 := g.hR
  cases hst : gh.cSt r₀ p₀ with
  | gemmWaitWait _ | preArrWait _ | preWaitWait _ | postArrWait _ | postWaitWait _ | done =>
    rw [hst] at hAt; rw [hAt] at atPC; cases atPC
  | pubWait _ | pollWait _ _ =>
    rw [hst] at hAt; rw [hAt.2] at atPC; cases atPC
  | initReady =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, multiRankInv_cons_emptySeg hi r₀ p₀ (.gemmWaitWait (chZero g)) _
      (by simp [ConsAt, repMultiRankLaunch, consProg, Next.cursor])
      (by simp [hst, ConsStage.rank, chZero])
      (by simp [hst, ConsStage.arrCount, chZero])
      (fun ch h => by simp only [ConsStage.passedGemmWait, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by simp only [ConsStage.passedLocalRed, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by simp only [ConsStage.passedPreArr, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by simp only [ConsStage.passedPreWait, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by simp only [ConsStage.passedPub, ConsStage.rank, chZero] at h; omega)
      (fun ch peer h => by simp only [ConsStage.passedPoll, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by simp only [ConsStage.passedPostArr, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by simp only [ConsStage.passedPostWait, ConsStage.rank, chZero] at h; omega)
      (fun ch h => by
        simp only [ConsStage.passedAR, ConsStage.rank, chZero, chunkStride] at h
        have : 1 ≤ (ch.val + 1) * (12 + 2 * g.R) := Nat.mul_pos (Nat.succ_pos _) (by omega)
        omega)⟩
  | preWaitReady ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), a ≠ 4 → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 4 →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 3 := by
      intro ch a hne ha hle
      rcases rank_chunk_sep (by simp only [chunkStride]; omega) hle with hlt | ⟨rfl, hab⟩
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
      · omega
    refine ⟨_, multiRankInv_cons_emptySeg hi r₀ p₀ (.preWaitWait ch₀) _
      (by simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor])
      (by simp [hst, ConsStage.rank]) (by simp [hst, ConsStage.arrCount])
      (fun ch h => by simpa [hst, ConsStage.passedGemmWait, ConsStage.rank] using hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedLocalRed, ConsStage.rank] using hlt_step ch 2 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPreArr, ConsStage.rank] using hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPreWait, ConsStage.rank] using hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPub, ConsStage.rank] using hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch peer h => by simpa [hst, ConsStage.passedPoll, ConsStage.rank] using hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPostArr, ConsStage.rank] using hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPostWait, ConsStage.rank] using hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by
        simp only [ConsStage.passedAR, ConsStage.rank, hst] at h ⊢
        have hch : ch.val < ch₀.val := by
          by_contra hge
          have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
            rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
          simp only [chunkStride] at hmul h; omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
        omega)⟩
  | pubReady ch₀ =>
    rw [hst] at hAt; rw [hAt.2] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), a ≠ 6 → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 6 →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 5 := by
      intro ch a hne ha hle
      rcases rank_chunk_sep (by simp only [chunkStride]; omega) hle with hlt | ⟨rfl, hab⟩
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
      · omega
    have hRpos : 0 < g.R := by omega
    refine ⟨_, multiRankInv_cons_emptySeg hi r₀ p₀ (.pubWait ch₀) _
      (by simp [ConsAt, repMultiRankLaunch, consProg, repCfg, effPollLimit, hAt.1, hRpos, Next.cursor])
      (by simp [hst, ConsStage.rank]) (by simp [hst, ConsStage.arrCount])
      (fun ch h => by simpa [hst, ConsStage.passedGemmWait, ConsStage.rank] using hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedLocalRed, ConsStage.rank] using hlt_step ch 2 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPreArr, ConsStage.rank] using hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPreWait, ConsStage.rank] using hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPub, ConsStage.rank] using hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch peer h => by simpa [hst, ConsStage.passedPoll, ConsStage.rank] using hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPostArr, ConsStage.rank] using hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by simpa [hst, ConsStage.passedPostWait, ConsStage.rank] using hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h)
      (fun ch h => by
        simp only [ConsStage.passedAR, ConsStage.rank, hst] at h ⊢
        have hch : ch.val < ch₀.val := by
          by_contra hge
          have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
            rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
          simp only [chunkStride] at hmul h; omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
        omega)⟩
  | pollReady ch₀ peer₀ =>
    rw [hst] at hAt; rw [hAt.2] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
    have hp0lt := peer₀.isLt
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), a ≠ 8 + 2 * peer₀.val → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (8 + 2 * peer₀.val) →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (7 + 2 * peer₀.val) := by
      intro ch a hne ha hle
      rcases rank_chunk_sep (by simp only [chunkStride]; omega) hle with hlt | ⟨rfl, hab⟩
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
      · omega
    refine ⟨_, multiRankInv_cons_emptySeg hi r₀ p₀ (.pollWait ch₀ peer₀) _
      (by simp [ConsAt, repMultiRankLaunch, consProg, repCfg, effPollLimit, hAt.1, Next.cursor])
      (by simp [hst, ConsStage.rank]) (by simp [hst, ConsStage.arrCount])
      (fun ch h => by simpa [hst, ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using hlt_step ch 2 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch peer h => by simpa [hst, ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) (by simpa [ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by
        simp only [ConsStage.passedAR, ConsStage.rank, hst] at h ⊢
        have hch : ch.val < ch₀.val := by
          by_contra hge
          have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
            rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
          simp only [chunkStride] at hmul h; omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
        omega)⟩
  | postArrReady ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), a ≠ 8 + 2 * g.R → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (8 + 2 * g.R) →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (7 + 2 * g.R) := by
      intro ch a hne ha hle
      rcases rank_chunk_sep (by simp only [chunkStride]; omega) hle with hlt | ⟨rfl, hab⟩
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
      · omega
    refine ⟨_, multiRankInv_cons_emptySeg hi r₀ p₀ (.postArrWait ch₀) _
      (by simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor])
      (by simp [hst, ConsStage.rank]) (by simp [hst, ConsStage.arrCount])
      (fun ch h => by simpa [hst, ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using hlt_step ch 2 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch peer h => by simpa [hst, ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) (by simpa [ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by
        simp only [ConsStage.passedAR, ConsStage.rank, hst] at h ⊢
        have hch : ch.val < ch₀.val := by
          by_contra hge
          have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
            rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
          simp only [chunkStride] at hmul h; omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
        omega)⟩
  | postWaitReady ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [emptySeg, Option.some.injEq] at hrun; subst hrun
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), a ≠ 10 + 2 * g.R → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (10 + 2 * g.R) →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (9 + 2 * g.R) := by
      intro ch a hne ha hle
      rcases rank_chunk_sep (by simp only [chunkStride]; omega) hle with hlt | ⟨rfl, hab⟩
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
      · omega
    refine ⟨_, multiRankInv_cons_emptySeg hi r₀ p₀ (.postWaitWait ch₀) _
      (by simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor])
      (by simp [hst, ConsStage.rank]) (by simp [hst, ConsStage.arrCount])
      (fun ch h => by simpa [hst, ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using hlt_step ch 2 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch peer h => by simpa [hst, ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) (by simpa [ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by simpa [hst, ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using h))
      (fun ch h => by
        simp only [ConsStage.passedAR, ConsStage.rank, hst] at h ⊢
        have hch : ch.val < ch₀.val := by
          by_contra hge
          have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
            rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
          simp only [chunkStride] at hmul h; omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
        omega)⟩
  | localRedReady ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [consLocalReduceSeg, Option.some.injEq] at hrun; subst hrun
    have htr : (s.history ++ [Occurrence.segment (cons g r₀ p₀)
        { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r₀.val t.val k.val ch₀.val p₀.val }
        { q | ∃ t : Fin g.T, q = reduceCell g r₀.val t.val ch₀.val p₀.val }]).filterMap
        Occurrence.event? = s.trace := trace_append_seg s.history _ _ _
    have hlen : ∀ {n}, n < s.history.length →
        n < (s.history ++ [Occurrence.segment (cons g r₀ p₀)
          { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r₀.val t.val k.val ch₀.val p₀.val }
          { q | ∃ t : Fin g.T, q = reduceCell g r₀.val t.val ch₀.val p₀.val }]).length := by
      intro n hn; simp; omega
    have hGW0 : (gh.cSt r₀ p₀).passedGemmWait ch₀ := by simp [hst, ConsStage.passedGemmWait, ConsStage.rank]
    have hAllStore : ∀ k : Fin g.K, (gh.pSt r₀ ch₀ k).passedStore = true := by
      obtain ⟨⟨kl, hpub⟩, _⟩ := hi.gemmWaitNeedsPub r₀ p₀ ch₀ hGW0
      have hlast : (gh.pSt r₀ ch₀ kl).isLast = true := by
        cases hsk : gh.pSt r₀ ch₀ kl <;> simp [hsk, ProdStage.passedPub, ProdStage.isLast] at hpub ⊢
      intro k
      have hcnt := hi.prodLastAllArrived r₀ ch₀ kl hlast k
      cases hsk : gh.pSt r₀ ch₀ k <;> simp [hsk, ProdStage.passedCnt, ProdStage.passedStore] at hcnt ⊢
    have hCell : ∀ q, (writeLocalMap s.mem (cons g r₀ p₀) "symm_reduce_buffer"
        (consLocalRedVal g r₀ ch₀ p₀ s.mem)).cell q =
        if q.space = .global r₀.val ∧ q.region = "symm_reduce_buffer" then
          match consLocalRedVal g r₀ ch₀ p₀ s.mem q.offset with
          | some v => v
          | none => s.mem.cell q
        else s.mem.cell q :=
      writeLocalMap_cell s.mem ⟨r₀.val, [p₀.val]⟩ "symm_reduce_buffer" _ (plain_red _)
    let gh' : Ghost g :=
      { gh with
        cSt := fun r p => if r = r₀ ∧ p = p₀ then .preArrWait ch₀ else gh.cSt r p
        iConsLocalRed := fun r p ch =>
          if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsLocalRed r p ch }
    have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
      intro r p; dsimp only [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; simp [hst, ConsStage.rank]
      · exact le_refl _
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), a ≠ 2 → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 2 →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 1 := by
      intro ch a hne ha hle
      rcases rank_chunk_sep (by simp only [chunkStride]; omega) hle with hlt | ⟨rfl, hab⟩
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
      · omega
    have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedGemmWait, ConsStage.rank] using hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPreArr, ConsStage.rank] using hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPreWait, ConsStage.rank] using hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
      intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, hp0⟩; subst hp0
        simpa [hst, ConsStage.passedPub, ConsStage.rank] using hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
      intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, hp0⟩; subst hp0
        simpa [hst, ConsStage.passedPoll, ConsStage.rank] using
          hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) h
      · exact h
    have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPostArr, ConsStage.rank] using hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPostWait, ConsStage.rank] using hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simp only [ConsStage.passedAR, ConsStage.rank, hst] at h ⊢
        have hch : ch.val < ch₀.val := by
          by_contra hge
          have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
            rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
          simp only [chunkStride] at hmul h; omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
        omega
      · exact h
    have hLRe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
        (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
      intro r p ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
        rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, _⟩
        · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hmul
          simp only [ConsStage.passedLocalRed, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
        · exact False.elim (hch rfl)
      · exact h
    refine ⟨gh',
      { pendingNil := hi.pendingNil
        otherNone := fun b hb => by
          dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
          exact hi.otherNone b hb
        prodAt := fun r ch k => by
          dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
        consAt := fun r p => by
          dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
          · rcases heq with ⟨rfl, rfl⟩
            rw [Function.update_self, if_pos ⟨rfl, rfl⟩]
            simp [ConsAt, repMultiRankLaunch, consProg, repCfg, Next.cursor]
          · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
        histClass := fun i occ hget => by
          by_cases hlt : i < s.history.length
          · rw [getElem?_append_old hlt] at hget
            refine occClass_mono_cons (hi.histClass i occ hget)
              ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
              (fun _ _ _ _ => rfl) (fun r p ch hp => ?_) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
            have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedLocalRed, ConsStage.rank] at hp
            dsimp only [gh']; rw [if_neg hne]
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
            subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
            have hi0 : gh'.iConsLocalRed r₀ p₀ ch₀ = s.history.length := by simp [gh']
            rw [← hi0]
            exact .consLocalRed r₀ p₀ ch₀ (by simp [gh', ConsStage.passedLocalRed, ConsStage.rank])
        prodUniqueLast := hi.prodUniqueLast
        prodLastAllArrived := hi.prodLastAllArrived
        prodAllArrivedHasLast := hi.prodAllArrivedHasLast
        atProdStore := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdStore r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdCnt := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdPub := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdPub r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdReset := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdReset r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsGemmWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsLocalRed := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsLocalRed r p ch = s.history.length := by simp [gh']
            rw [hi0]; exact ⟨by simp, by rw [getElem?_append_new]; rfl⟩
          · have hi0 : gh'.iConsLocalRed r p ch = gh.iConsLocalRed r p ch := by simp [gh', heq]
            rw [hi0]
            obtain ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe_ne r p ch heq h)
            exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPreArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPreWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPub := fun r ch h =>
          let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPoll := fun r ch peer h =>
          let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPostArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPostWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsAR := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        ltStoreToCnt := hi.ltStoreToCnt
        ltCntToLastCnt := hi.ltCntToLastCnt
        ltLastCntToPub := hi.ltLastCntToPub
        ltPubToReset := hi.ltPubToReset
        gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
        ltGemmWaitToLocalRed := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsLocalRed r p ch = s.history.length := by simp [gh']
            rw [hi0]; exact (hi.atConsGemmWait r p ch hGW0).1
          · have hi0 : gh'.iConsLocalRed r p ch = gh.iConsLocalRed r p ch := by simp [gh', heq]
            rw [hi0]; exact hi.ltGemmWaitToLocalRed r p ch (hLRe_ne r p ch heq h)
        ltLocalRedToPreArr := fun r p ch h => by
          have h' := hPAe r p ch h
          have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
            rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPreArr, ConsStage.rank] at h'
          dsimp only [gh']; rw [if_neg hne]; exact hi.ltLocalRedToPreArr r p ch h'
        preWaitNeedsAllPreArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
        pollNeedsPeerPub := fun r ch peer h =>
          let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
          ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
        ltPollToPostArr := fun r ch h peer =>
          let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
          ⟨le_trans hp (hRank r (pZero g)), hlt⟩
        postWaitNeedsAllPostArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
        barArrFull := fun r p => by
          have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
            (o := Occurrence.segment (cons g r₀ p₀)
              { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r₀.val t.val k.val ch₀.val p₀.val }
              { q | ∃ t : Fin g.T, q = reduceCell g r₀.val t.val ch₀.val p₀.val }) r (cons g r p)
          simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
          change barArrivalsIn g (s.history ++ [Occurrence.segment (cons g r₀ p₀)
            { q | ∃ (t : Fin g.T) (k : Fin g.K), q = gemmCell g r₀.val t.val k.val ch₀.val p₀.val }
            { q | ∃ t : Fin g.T, q = reduceCell g r₀.val t.val ch₀.val p₀.val }]) (s.history.length + 1) r (cons g r p) = _
          rw [h1, hi.barArrFull r p]
          dsimp only [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, rfl⟩; simp [hst, ConsStage.arrCount]
          · rfl
        barVal := fun r => by
          change Counter.value _ ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
          rw [barVal_append_seg, hi.barVal r]
          refine Finset.sum_congr rfl fun p _ => ?_
          dsimp only [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, rfl⟩; simp [hst, ConsStage.arrCount]
          · rfl
        cntVal := fun r ch => by dsimp only; rw [hCell, if_neg (by simp [cntCell])]; exact hi.cntVal r ch
        gemmDoneVal := fun r ch => by dsimp only; rw [hCell, if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneVal r ch
        topkDoneVal := fun r ch => by
          dsimp only; rw [hCell, if_neg (by simp [topkDoneCell]), hi.topkDoneVal r ch]
          have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
            ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
          simp [hiff]
        gemmVal := fun r t k ch p h => by
          dsimp only; rw [hCell, if_neg (by simp [gemmCell])]; exact hi.gemmVal r t k ch p h
        reduceVal := fun r t ch p h => by
          dsimp only; rw [hCell]
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hcond : (reduceCell g r.val t.val ch.val p.val).space = .global r.val ∧
                (reduceCell g r.val t.val ch.val p.val).region = "symm_reduce_buffer" := ⟨rfl, rfl⟩
            rw [if_pos hcond]
            change (match consLocalRedVal g r ch p s.mem (tokColOff g t.val ch.val p.val) with
              | some v => v | none => _) = _
            rw [consLocalRedVal_at]
            dsimp only
            congr 1
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [hi.gemmVal r t k ch p (hAllStore k), readReal_real]
          · split_ifs with hcond
            · change (match consLocalRedVal g r₀ ch₀ p₀ s.mem (tokColOff g t.val ch.val p.val) with
                | some v => v | none => s.mem.cell (reduceCell g r.val t.val ch.val p.val)) = _
              cases hv : consLocalRedVal g r₀ ch₀ p₀ s.mem (tokColOff g t.val ch.val p.val) with
              | none => exact hi.reduceVal r t ch p (hLRe_ne r p ch heq h)
              | some _ =>
                have hsome : (consLocalRedVal g r₀ ch₀ p₀ s.mem (tokColOff g t.val ch.val p.val)).isSome := by
                  simp [hv]
                obtain ⟨t', hoff⟩ := (consLocalRedVal_isSome_iff g r₀ ch₀ p₀ s.mem _).mp hsome
                obtain ⟨_, hch, hp⟩ := tokColOff_inj hoff
                have hr : r = r₀ := by
                  have hs := hcond.1; simp [reduceCell] at hs; exact Fin.ext hs
                exact False.elim (heq ⟨hr, hp, hch⟩)
            · exact hi.reduceVal r t ch p (hLRe_ne r p ch heq h)
        outVal := fun r t ch p h => by
          dsimp only; rw [hCell, if_neg (by simp [outCell])]; exact hi.outVal r t ch p (hARe r p ch h)
        frame := fun q hq => by
          dsimp only; rw [hCell]
          split_ifs with hcond
          · cases hv : consLocalRedVal g r₀ ch₀ p₀ s.mem q.offset with
            | none => exact hi.frame q hq
            | some _ =>
              have hsome : (consLocalRedVal g r₀ ch₀ p₀ s.mem q.offset).isSome := by simp [hv]
              obtain ⟨t', hoff⟩ := (consLocalRedVal_isSome_iff g r₀ ch₀ p₀ s.mem q.offset).mp hsome
              have hqeq : q = reduceCell g r₀.val t'.val ch₀.val p₀.val := by
                cases q; cases hcond.1; cases hcond.2; cases hoff; rfl
              exact False.elim (hq (hqeq.symm ▸ WrittenByMultiRank.reduce r₀ t' ch₀ p₀))
          · exact hi.frame q hq }⟩
  | arReady ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    simp only [repMultiRankLaunch, program_cons, consProg] at hsegDef; subst hsegDef
    simp only [consAllReduceSeg, Option.some.injEq] at hrun; subst hrun
    have htr : (s.history ++ [Occurrence.segment (cons g r₀ p₀)
        { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch₀.val p₀.val }
        { q | ∃ t : Fin g.T, q = outCell g r₀.val t.val ch₀.val p₀.val }]).filterMap
        Occurrence.event? = s.trace := trace_append_seg s.history _ _ _
    have hlen : ∀ {n}, n < s.history.length →
        n < (s.history ++ [Occurrence.segment (cons g r₀ p₀)
          { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch₀.val p₀.val }
          { q | ∃ t : Fin g.T, q = outCell g r₀.val t.val ch₀.val p₀.val }]).length := by
      intro n hn; simp; omega
    have hPW0 : (gh.cSt r₀ p₀).passedPostWait ch₀ := by
      simp [hst, ConsStage.passedPostWait, ConsStage.rank]
    have hAllRed : ∀ peer : Fin g.R, (gh.cSt peer p₀).passedLocalRed ch₀ := by
      intro peer
      have hpo0 := (hi.postWaitNeedsAllPostArr r₀ p₀ ch₀ hPW0 (pZero g)).1
      have hpoll := (hi.ltPollToPostArr r₀ ch₀ hpo0 peer).1
      have hpub := (hi.pollNeedsPeerPub r₀ ch₀ peer hpoll).1
      have hprew : (gh.cSt peer (pZero g)).passedPreWait ch₀ := by
        unfold ConsStage.passedPub at hpub; unfold ConsStage.passedPreWait; omega
      have hprea := (hi.preWaitNeedsAllPreArr peer (pZero g) ch₀ hprew p₀).1
      unfold ConsStage.passedPreArr at hprea; unfold ConsStage.passedLocalRed; omega
    have hCell : ∀ q, (writeLocalMap s.mem (cons g r₀ p₀) "symm_output_buffer"
        (consAllReduceVal g ch₀ p₀ s.mem)).cell q =
        if q.space = .global r₀.val ∧ q.region = "symm_output_buffer" then
          match consAllReduceVal g ch₀ p₀ s.mem q.offset with
          | some v => v
          | none => s.mem.cell q
        else s.mem.cell q :=
      writeLocalMap_cell s.mem ⟨r₀.val, [p₀.val]⟩ "symm_output_buffer" _ (plain_out _)
    let nextSt : ConsStage g :=
      if h : ch₀.val + 1 < g.C then .gemmWaitWait ⟨ch₀.val + 1, h⟩ else .done
    have hNextRank : nextSt.rank = 1 + (ch₀.val + 1) * chunkStride g := by
      dsimp only [nextSt]; split_ifs with h
      · simp [ConsStage.rank]
      · have hch : ch₀.val + 1 = g.C := by have := ch₀.isLt; omega
        simp [ConsStage.rank, hch]
    have hNextArr : nextSt.arrCount = 2 * ch₀.val + 2 := by
      dsimp only [nextSt]; split_ifs with h
      · simp [ConsStage.arrCount]; omega
      · have hch : ch₀.val + 1 = g.C := by have := ch₀.isLt; omega
        simp [ConsStage.arrCount]; omega
    let gh' : Ghost g :=
      { gh with
        cSt := fun r p => if r = r₀ ∧ p = p₀ then nextSt else gh.cSt r p
        iConsAR := fun r p ch =>
          if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsAR r p ch }
    have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
      intro r p; dsimp only [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩
        rw [hNextRank]; simp only [hst, ConsStage.rank, Nat.add_mul, Nat.one_mul, chunkStride]; omega
      · exact le_refl _
    have hlt_step : ∀ (ch : Fin g.C) (a : Nat), 1 ≤ a → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + (ch₀.val + 1) * chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (11 + 2 * g.R) := by
      intro ch a ha1 ha hle
      have hch : ch.val ≤ ch₀.val := by
        by_contra hgt
        have hmul : (ch₀.val + 1) * chunkStride g ≤ ch.val * chunkStride g := Nat.mul_le_mul_right _ (by omega)
        omega
      by_cases heq : ch.val = ch₀.val
      · rw [heq]; simp only [chunkStride] at ha; omega
      · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul] at hmul; omega
    have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
      intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedGemmWait at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch 1 (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
      intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedLocalRed at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch 2 (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
      intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedPreArr at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch 3 (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
      intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedPreWait at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch 5 (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
      intro r ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ pZero g = p₀
      · rcases heq with ⟨rfl, hp0⟩; subst hp0; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedPub at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch 7 (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
      intro r ch peer h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ pZero g = p₀
      · rcases heq with ⟨rfl, hp0⟩; subst hp0; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedPoll at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
      intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedPostArr at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
      intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        unfold ConsStage.passedPostWait at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        exact hlt_step ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
      · rw [if_neg heq] at h; exact h
    have hARe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
        (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
      intro r p ch hne h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
        unfold ConsStage.passedAR at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
        have hle : ch.val + 1 ≤ ch₀.val + 1 :=
          Nat.le_of_mul_le_mul_right (c := chunkStride g) (by omega) (by simp only [chunkStride]; omega)
        have hlt : ch.val < ch₀.val := by have : ch.val ≠ ch₀.val := fun e => hch (Fin.ext e); omega
        have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
        omega
      · rw [if_neg heq] at h; exact h
    refine ⟨gh',
      { pendingNil := hi.pendingNil
        otherNone := fun b hb => by
          dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
          exact hi.otherNone b hb
        prodAt := fun r ch k => by
          dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
        consAt := fun r p => by
          dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
          · rcases heq with ⟨rfl, rfl⟩
            rw [Function.update_self, if_pos ⟨rfl, rfl⟩]
            dsimp only [nextSt]; split_ifs with hnext
            · simp [ConsAt, repMultiRankLaunch, consProg, hnext, Next.cursor]
            · simp [ConsAt, repMultiRankLaunch, consProg, hnext, Next.cursor]
          · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
        histClass := fun i occ hget => by
          by_cases hlt : i < s.history.length
          · rw [getElem?_append_old hlt] at hget
            refine occClass_mono_cons (hi.histClass i occ hget)
              ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun r p ch hp => ?_)
            have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl, rfl⟩
              simp only [hst, ConsStage.passedAR, ConsStage.rank, Nat.add_mul, Nat.one_mul, chunkStride] at hp
              omega
            dsimp only [gh']; rw [if_neg hne]
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
            subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
            have hi0 : gh'.iConsAR r₀ p₀ ch₀ = s.history.length := by simp [gh']
            rw [← hi0]
            exact .consAR r₀ p₀ ch₀ (by simp [gh', ConsStage.passedAR, hNextRank])
        prodUniqueLast := hi.prodUniqueLast
        prodLastAllArrived := hi.prodLastAllArrived
        prodAllArrivedHasLast := hi.prodAllArrivedHasLast
        atProdStore := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdStore r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdCnt := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdPub := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdPub r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdReset := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdReset r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsGemmWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsLocalRed := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPreArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPreWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPub := fun r ch h =>
          let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPoll := fun r ch peer h =>
          let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPostArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPostWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsAR := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsAR r p ch = s.history.length := by simp [gh']
            rw [hi0]; exact ⟨by simp, by rw [getElem?_append_new]; rfl⟩
          · have hi0 : gh'.iConsAR r p ch = gh.iConsAR r p ch := by simp [gh', heq]
            rw [hi0]
            obtain ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe_ne r p ch heq h)
            exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        ltStoreToCnt := hi.ltStoreToCnt
        ltCntToLastCnt := hi.ltCntToLastCnt
        ltLastCntToPub := hi.ltLastCntToPub
        ltPubToReset := hi.ltPubToReset
        gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
        ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
        ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
        preWaitNeedsAllPreArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
        pollNeedsPeerPub := fun r ch peer h =>
          let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
          ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
        ltPollToPostArr := fun r ch h peer =>
          let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
          ⟨le_trans hp (hRank r (pZero g)), hlt⟩
        postWaitNeedsAllPostArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPostWaitToAR := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsAR r p ch = s.history.length := by simp [gh']
            rw [hi0]; exact (hi.atConsPostWait r p ch hPW0).1
          · have hi0 : gh'.iConsAR r p ch = gh.iConsAR r p ch := by simp [gh', heq]
            rw [hi0]; exact hi.ltPostWaitToAR r p ch (hARe_ne r p ch heq h)
        barArrFull := fun r p => by
          have h1 := barArrivalsIn_append_full (g := g) (h := s.history)
            (o := Occurrence.segment (cons g r₀ p₀)
              { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch₀.val p₀.val }
              { q | ∃ t : Fin g.T, q = outCell g r₀.val t.val ch₀.val p₀.val }) r (cons g r p)
          simp only [Occurrence.event?, Nat.add_zero, List.length_append, List.length_singleton] at h1 ⊢
          change barArrivalsIn g (s.history ++ [Occurrence.segment (cons g r₀ p₀)
            { q | ∃ (peer : Fin g.R) (t : Fin g.T), q = reduceCell g peer.val t.val ch₀.val p₀.val }
            { q | ∃ t : Fin g.T, q = outCell g r₀.val t.val ch₀.val p₀.val }]) (s.history.length + 1) r (cons g r p) = _
          rw [h1, hi.barArrFull r p]
          dsimp only [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, rfl⟩; rw [hNextArr]; simp [hst, ConsStage.arrCount]
          · rfl
        barVal := fun r => by
          change Counter.value _ ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
          rw [barVal_append_seg, hi.barVal r]
          refine Finset.sum_congr rfl fun p _ => ?_
          dsimp only [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, rfl⟩; rw [hNextArr]; simp [hst, ConsStage.arrCount]
          · rfl
        cntVal := fun r ch => by dsimp only; rw [hCell, if_neg (by simp [cntCell])]; exact hi.cntVal r ch
        gemmDoneVal := fun r ch => by dsimp only; rw [hCell, if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneVal r ch
        topkDoneVal := fun r ch => by
          dsimp only; rw [hCell, if_neg (by simp [topkDoneCell]), hi.topkDoneVal r ch]
          have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
            ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
          simp [hiff]
        gemmVal := fun r t k ch p h => by
          dsimp only; rw [hCell, if_neg (by simp [gemmCell])]; exact hi.gemmVal r t k ch p h
        reduceVal := fun r t ch p h => by
          dsimp only; rw [hCell, if_neg (by simp [reduceCell])]; exact hi.reduceVal r t ch p (hLRe r p ch h)
        outVal := fun r t ch p h => by
          dsimp only; rw [hCell]
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hcond : (outCell g r.val t.val ch.val p.val).space = .global r.val ∧
                (outCell g r.val t.val ch.val p.val).region = "symm_output_buffer" := ⟨rfl, rfl⟩
            rw [if_pos hcond]
            change (match consAllReduceVal g ch p s.mem (tokColOff g t.val ch.val p.val) with
              | some v => v | none => _) = _
            rw [consAllReduceVal_at]
            dsimp only
            congr 1
            refine Finset.sum_congr rfl fun peer _ => ?_
            rw [hi.reduceVal peer t ch p (hAllRed peer), readReal_real]
          · split_ifs with hcond
            · change (match consAllReduceVal g ch₀ p₀ s.mem (tokColOff g t.val ch.val p.val) with
                | some v => v | none => s.mem.cell (outCell g r.val t.val ch.val p.val)) = _
              cases hv : consAllReduceVal g ch₀ p₀ s.mem (tokColOff g t.val ch.val p.val) with
              | none => exact hi.outVal r t ch p (hARe_ne r p ch heq h)
              | some _ =>
                have hsome : (consAllReduceVal g ch₀ p₀ s.mem (tokColOff g t.val ch.val p.val)).isSome := by
                  simp [hv]
                obtain ⟨t', hoff⟩ := (consAllReduceVal_isSome_iff g ch₀ p₀ s.mem _).mp hsome
                obtain ⟨_, hch, hp⟩ := tokColOff_inj hoff
                have hr : r = r₀ := by
                  have hs := hcond.1; simp [outCell] at hs; exact Fin.ext hs
                exact False.elim (heq ⟨hr, hp, hch⟩)
            · exact hi.outVal r t ch p (hARe_ne r p ch heq h)
        frame := fun q hq => by
          dsimp only; rw [hCell]
          split_ifs with hcond
          · cases hv : consAllReduceVal g ch₀ p₀ s.mem q.offset with
            | none => exact hi.frame q hq
            | some _ =>
              have hsome : (consAllReduceVal g ch₀ p₀ s.mem q.offset).isSome := by simp [hv]
              obtain ⟨t', hoff⟩ := (consAllReduceVal_isSome_iff g ch₀ p₀ s.mem q.offset).mp hsome
              have hqeq : q = outCell g r₀.val t'.val ch₀.val p₀.val := by
                cases q; cases hcond.1; cases hcond.2; cases hoff; rfl
              exact False.elim (hq (hqeq.symm ▸ WrittenByMultiRank.out r₀ t' ch₀ p₀))
          · exact hi.frame q hq }⟩

/-- Helper: strict milestone exclusion when advancing consumer rank from `ch₀ * S + prev` to `ch₀ * S + cur`
(where `prev < cur < S`). Any milestone at offset `a < S` with `a ∉ (prev, cur]` is unchanged. -/
private theorem rank_step_preserve {g : Geo} {ch₀ ch : Fin g.C} {prev cur a : Nat}
    (ha : a < chunkStride g) (hcur : cur < chunkStride g) (hnot : ¬ (prev < a ∧ a ≤ cur))
    (hle : 1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + cur) :
    1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + prev := by
  rcases rank_chunk_sep hcur hle with hlt | ⟨rfl, hab⟩
  · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, Nat.one_mul] at hmul; omega
  · omega

private theorem rank_step_preserve_ar {g : Geo} {ch₀ ch : Fin g.C} {prev cur : Nat}
    (hcur : cur < chunkStride g)
    (hle : 1 + (ch.val + 1) * chunkStride g ≤ 1 + ch₀.val * chunkStride g + cur) :
    1 + (ch.val + 1) * chunkStride g ≤ 1 + ch₀.val * chunkStride g + prev := by
  have hch : ch.val < ch₀.val := by
    by_contra hge
    have hmul : ch₀.val * chunkStride g + chunkStride g ≤ (ch.val + 1) * chunkStride g := by
      rw [← Nat.add_one_mul]; exact Nat.mul_le_mul_right _ (by omega)
    omega
  have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hch
  omega

/-- Consumer `.fire` step preservation for `MultiRankInv`. -/
private theorem multiRankInv_cons_fire_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    (r₀ : Fin g.R) (p₀ : Fin g.P) {e : Emission} {rest : List Emission}
    {cont : List (Option MemCell) → PC g} {final : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc (cons g r₀ p₀) = some (.waiting e rest cont))
    (fg : FireGroup (repMultiRankLaunch g inp reach w) (cons g r₀ p₀) s.toMachine (e :: rest) final vs) :
    ∃ gh', MultiRankInv g inp reach w init gh'
      { final with pc := Function.update s.pc (cons g r₀ p₀) (some (.ready (cont vs))) } := by
  have hAt := hi.consAt r₀ p₀
  have hR2 := g.hR
  cases hst : gh.cSt r₀ p₀ with
  | initReady | localRedReady _ | preWaitReady _ | postArrReady _ | postWaitReady _ | arReady _ | done =>
    rw [hst] at hAt; rw [hAt] at atPC; cases atPC
  | pubReady _ | pollReady _ _ =>
    rw [hst] at hAt; rw [hAt.2] at atPC; cases atPC
  | gemmWaitWait ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf with
    | wait _ _ _ _ _ old hread henab =>
      rw [hi.pendingNil] at hfin; subst hfin; subst hvs
      have hPubExist : ∃ k, (gh.pSt r₀ ch₀ k).passedPub = true := by
        have hgd := hi.gemmDoneVal r₀ ch₀
        simp only [Machine.count?, hgd] at hread
        split_ifs at hread with hex
        · exact hex
        · have h0 : (MemCell.of .nat 0).readAs .nat = some 0 := rfl
          rw [h0, Option.some.injEq] at hread
          rw [← hread] at henab; simp [Cmp.holds] at henab
      have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consGemmWaitEmit g r₀ p₀ ch₀)]).filterMap
          Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consGemmWaitEmit g r₀ p₀ ch₀).event)] :=
        trace_append_issued s.history _ _
      have hlen : ∀ {n}, n < s.history.length →
          n < (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consGemmWaitEmit g r₀ p₀ ch₀)]).length := by
        intro n hn; simp; omega
      let gh' : Ghost g :=
        { gh with
          cSt := fun r p => if r = r₀ ∧ p = p₀ then .localRedReady ch₀ else gh.cSt r p
          iConsGemmWait := fun r p ch =>
            if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsGemmWait r p ch }
      have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
        intro r p; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; simp [hst, ConsStage.rank]
        · exact le_refl _
      have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 1 → a < chunkStride g →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 1 →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 0 :=
        fun ch a hne ha hle => rank_step_preserve ha (by simp only [chunkStride]; omega) (by omega) hle
      have hGWe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
          (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
        intro r p ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
          rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, _⟩
          · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
            rw [Nat.add_mul, Nat.one_mul] at hmul
            simp only [ConsStage.passedGemmWait, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
          · exact False.elim (hch rfl)
        · exact h
      have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedLocalRed, ConsStage.rank] using hPres ch 2 (by omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPreArr, ConsStage.rank] using hPres ch 3 (by omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPreWait, ConsStage.rank] using hPres ch 5 (by omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
        intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; subst hp0
          simpa [hst, ConsStage.passedPub, ConsStage.rank] using hPres ch 7 (by omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
        intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; subst hp0
          simpa [hst, ConsStage.passedPoll, ConsStage.rank] using
            hPres ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) h
        · exact h
      have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPostArr, ConsStage.rank] using hPres ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPostWait, ConsStage.rank] using hPres ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedAR, ConsStage.rank] using rank_step_preserve_ar (prev := 0) (by simp only [chunkStride]; omega) h
        · exact h
      refine ⟨gh',
        { pendingNil := rfl
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩; rw [Function.update_self, if_pos ⟨rfl, rfl⟩]; rfl
            · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_cons (hi.histClass i occ hget)
                ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
                (fun r p ch hp => ?_) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
              have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
                rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedGemmWait, ConsStage.rank] at hp
              dsimp only [gh']; rw [if_neg hne]
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iConsGemmWait r₀ p₀ ch₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .consGemmWait r₀ p₀ ch₀ (by simp [gh', ConsStage.passedGemmWait, ConsStage.rank])
          prodUniqueLast := hi.prodUniqueLast
          prodLastAllArrived := hi.prodLastAllArrived
          prodAllArrivedHasLast := hi.prodAllArrivedHasLast
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h => by
            by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsGemmWait r p ch = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, by simp⟩
            · have hi0 : gh'.iConsGemmWait r p ch = gh.iConsGemmWait r p ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe_ne r p ch heq h)
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := hi.ltStoreToCnt
          ltCntToLastCnt := hi.ltCntToLastCnt
          ltLastCntToPub := hi.ltLastCntToPub
          ltPubToReset := hi.ltPubToReset
          gemmWaitNeedsPub := fun r p ch h => by
            by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              obtain ⟨kl, hkl⟩ := hPubExist
              have hi0 : gh'.iConsGemmWait r p ch = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨⟨kl, hkl⟩, (hi.atProdPub r ch kl hkl).1⟩
            · have hi0 : gh'.iConsGemmWait r p ch = gh.iConsGemmWait r p ch := by simp [gh', heq]
              rw [hi0]; exact hi.gemmWaitNeedsPub r p ch (hGWe_ne r p ch heq h)
          ltGemmWaitToLocalRed := fun r p ch h => by
            have h' := hLRe r p ch h
            have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedLocalRed, ConsStage.rank] at h'
            dsimp only [gh']; rw [if_neg hne]; exact hi.ltGemmWaitToLocalRed r p ch h'
          ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
          preWaitNeedsAllPreArr := fun r p ch h p' =>
            let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
            ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
          pollNeedsPeerPub := fun r ch peer h =>
            let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
            ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
          ltPollToPostArr := fun r ch h peer =>
            let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
            ⟨le_trans hp (hRank r (pZero g)), hlt⟩
          postWaitNeedsAllPostArr := fun r p ch h p' =>
            let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
            ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
          barArrFull := fun r p => by
            rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; simp [Occurrence.event?, consGemmWaitEmit, Event.bump?, hst, ConsStage.arrCount]
            · simp [Occurrence.event?, consGemmWaitEmit, Event.bump?]
          barVal := fun r => by
            change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
            rw [barVal_append_issued_none _ _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?]), hi.barVal r]
            refine Finset.sum_congr rfl fun p _ => ?_
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; simp [hst, ConsStage.arrCount]
            · rfl
          cntVal := hi.cntVal
          gemmDoneVal := hi.gemmDoneVal
          topkDoneVal := fun r ch => by
            rw [hi.topkDoneVal r ch]
            have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
              ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
            simp [hiff]
          gemmVal := hi.gemmVal
          reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
          outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
          frame := hi.frame }⟩
  | preArrWait ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf
    have hfin' : final = { mem := s.mem, history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)], pending := [] } := by
      simpa [hi.pendingNil] using hfin
    subst hfin'; subst hvs
    have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).filterMap
        Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)] :=
      trace_append_issued s.history _ _
    have hlen : ∀ {n}, n < s.history.length →
        n < (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).length := by
      intro n hn; simp; omega
    have hLR0 : (gh.cSt r₀ p₀).passedLocalRed ch₀ := by simp [hst, ConsStage.passedLocalRed, ConsStage.rank]
    let gh' : Ghost g :=
      { gh with
        cSt := fun r p => if r = r₀ ∧ p = p₀ then .preWaitReady ch₀ else gh.cSt r p
        iConsPreArr := fun r p ch =>
          if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPreArr r p ch }
    have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
      intro r p; dsimp only [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; simp [hst, ConsStage.rank]
      · exact le_refl _
    have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 3 → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 3 →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 2 :=
      fun ch a hne ha hle => rank_step_preserve ha (by simp only [chunkStride]; omega) (by omega) hle
    have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedGemmWait, ConsStage.rank] using hPres ch 1 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedLocalRed, ConsStage.rank] using hPres ch 2 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPAe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
        (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
      intro r p ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
        rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, _⟩
        · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hmul
          simp only [ConsStage.passedPreArr, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
        · exact False.elim (hch rfl)
      · exact h
    have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreWait, ConsStage.rank] using hPres ch 5 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
      intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, hp0⟩; subst hp0
        simpa [hst, ConsStage.passedPub, ConsStage.rank] using hPres ch 7 (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
      intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, hp0⟩; subst hp0
        simpa [hst, ConsStage.passedPoll, ConsStage.rank] using
          hPres ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega) h
      · exact h
    have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPostArr, ConsStage.rank] using hPres ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPostWait, ConsStage.rank] using hPres ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
      · exact h
    have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedAR, ConsStage.rank] using rank_step_preserve_ar (prev := 2) (by simp only [chunkStride]; omega) h
      · exact h
    refine ⟨gh',
      { pendingNil := rfl
        otherNone := fun b hb => by
          dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
          exact hi.otherNone b hb
        prodAt := fun r ch k => by
          dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
        consAt := fun r p => by
          dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
          · rcases heq with ⟨rfl, rfl⟩; rw [Function.update_self, if_pos ⟨rfl, rfl⟩]; rfl
          · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
        histClass := fun i occ hget => by
          by_cases hlt : i < s.history.length
          · rw [getElem?_append_old hlt] at hget
            refine occClass_mono_cons (hi.histClass i occ hget)
              ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun r p ch hp => ?_)
              (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
            have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPreArr, ConsStage.rank] at hp
            dsimp only [gh']; rw [if_neg hne]
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
            subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
            have hi0 : gh'.iConsPreArr r₀ p₀ ch₀ = s.history.length := by simp [gh']
            rw [← hi0]
            exact .consPreArr r₀ p₀ ch₀ (by simp [gh', ConsStage.passedPreArr, ConsStage.rank])
        prodUniqueLast := hi.prodUniqueLast
        prodLastAllArrived := hi.prodLastAllArrived
        prodAllArrivedHasLast := hi.prodAllArrivedHasLast
        atProdStore := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdStore r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdCnt := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdPub := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdPub r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdReset := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdReset r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsGemmWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsLocalRed := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPreArr := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsPreArr r p ch = s.history.length := by simp [gh']
            rw [hi0]
            refine ⟨by simp, by simp, ?_⟩
            rw [barArrivalsIn_append_full, hi.barArrFull r p]
            simp [Occurrence.event?, consBarArriveEmit, Event.bump?, hst, ConsStage.arrCount]
          · have hi0 : gh'.iConsPreArr r p ch = gh.iConsPreArr r p ch := by simp [gh', heq]
            rw [hi0]
            obtain ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe_ne r p ch heq h)
            exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
              by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPreWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPub := fun r ch h =>
          let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPoll := fun r ch peer h =>
          let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPostArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPostWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsAR := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        ltStoreToCnt := hi.ltStoreToCnt
        ltCntToLastCnt := hi.ltCntToLastCnt
        ltLastCntToPub := hi.ltLastCntToPub
        ltPubToReset := hi.ltPubToReset
        gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
        ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
        ltLocalRedToPreArr := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsPreArr r p ch = s.history.length := by simp [gh']
            rw [hi0]; exact (hi.atConsLocalRed r p ch hLR0).1
          · have hi0 : gh'.iConsPreArr r p ch = gh.iConsPreArr r p ch := by simp [gh', heq]
            rw [hi0]; exact hi.ltLocalRedToPreArr r p ch (hPAe_ne r p ch heq h)
        preWaitNeedsAllPreArr := fun r p ch h p' => by
          obtain ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
          have hne : ¬ (r = r₀ ∧ p' = p₀ ∧ ch = ch₀) := by
            rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPreArr, ConsStage.rank] at hpa
          exact ⟨le_trans hpa (hRank r p'), by dsimp only [gh']; rw [if_neg hne]; exact hlt⟩
        ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
        pollNeedsPeerPub := fun r ch peer h =>
          let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
          ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
        ltPollToPostArr := fun r ch h peer =>
          let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
          ⟨le_trans hp (hRank r (pZero g)), hlt⟩
        postWaitNeedsAllPostArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
        barArrFull := fun r p => by
          rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
          dsimp only [gh']
          by_cases heq : r = r₀ ∧ p = p₀
          · rcases heq with ⟨rfl, rfl⟩; simp [Occurrence.event?, consBarArriveEmit, Event.bump?, hst, ConsStage.arrCount]
          · have hne : cons g r₀ p₀ ≠ cons g r p := fun h => heq (cons_inj h.symm)
            simp [Occurrence.event?, consBarArriveEmit, Event.bump?, heq, hne]
        barVal := fun r => by
          change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
          rw [barVal_append_bar, hi.barVal r]
          by_cases hr : r = r₀
          · subst hr; rw [if_pos rfl]
            have hsum : (∑ p : Fin g.P, (gh'.cSt r p).arrCount) =
                (∑ p : Fin g.P, if p = p₀ then (gh.cSt r p₀).arrCount + 1 else (gh.cSt r p).arrCount) := by
              refine Finset.sum_congr rfl fun p _ => ?_
              dsimp only [gh']; by_cases hp : p = p₀
              · subst hp; simp [hst, ConsStage.arrCount]
              · simp [hp]
            rw [hsum, sum_update_add_one (fun p => (gh.cSt r p).arrCount) p₀]
          · rw [if_neg hr, Nat.add_zero]
            refine Finset.sum_congr rfl fun p _ => ?_
            simp [gh', hr]
        cntVal := hi.cntVal
        gemmDoneVal := hi.gemmDoneVal
        topkDoneVal := fun r ch => by
          rw [hi.topkDoneVal r ch]
          have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
            ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
          simp [hiff]
        gemmVal := hi.gemmVal
        reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
        outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
        frame := hi.frame }⟩
  | preWaitWait ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf with
    | wait _ _ _ _ _ old hread henab =>
      rw [hi.pendingNil] at hfin; subst hfin; subst hvs
      have hge : (2 * ch₀.val + 1) * g.P ≤ ∑ p : Fin g.P, (gh.cSt r₀ p).arrCount := by
        have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r₀) =
            some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r₀)) := rfl
        rw [hcnt, hi.barVal r₀, Option.some.injEq] at hread
        rw [← hread] at henab; exact henab
      -- Pigeonhole: every CTA on rank r₀ has already made its phase-(2*ch₀ + 1) arrival
      have hAllPreArr : ∀ p' : Fin g.P, (gh.cSt r₀ p').passedPreArr ch₀ := by
        by_cases hSome : ∃ p₁ : Fin g.P, (gh.cSt r₀ p₁).passedPreWait ch₀
        · obtain ⟨p₁, hp₁⟩ := hSome
          exact fun p' => (hi.preWaitNeedsAllPreArr r₀ p₁ ch₀ hp₁ p').1
        · push Not at hSome
          have hle : ∀ p' : Fin g.P, (gh.cSt r₀ p').arrCount ≤ 2 * ch₀.val + 1 :=
            fun p' => arrCount_le_of_not_passedPreWait ch₀ (gh.cSt r₀ p') (Nat.not_le.mpr (hSome p'))
          have heq := fin_all_eq_of_le_of_sum_ge hle hge
          intro p'
          exact (passedPreArr_iff_arrCount ch₀ (gh.cSt r₀ p')).mpr (by rw [heq p'])
      have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 1) * g.P))]).filterMap
          Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 1) * g.P)).event)] :=
        trace_append_issued s.history _ _
      have hlen : ∀ {n}, n < s.history.length →
          n < (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 1) * g.P))]).length := by
        intro n hn; simp; omega
      let nextSt : ConsStage g := if p₀ = pZero g then .pubReady ch₀ else .postArrReady ch₀
      let gh' : Ghost g :=
        { gh with
          cSt := fun r p => if r = r₀ ∧ p = p₀ then nextSt else gh.cSt r p
          iConsPreWait := fun r p ch =>
            if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPreWait r p ch }
      have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
        intro r p; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩
          dsimp only [nextSt]; split_ifs
          · simp [hst, ConsStage.rank]
          · simp [hst, ConsStage.rank]; omega
        · exact le_refl _
      have hNextRankLe : nextSt.rank ≤ 1 + ch₀.val * chunkStride g + (7 + 2 * g.R) := by
        dsimp only [nextSt]; split_ifs
        · simp [ConsStage.rank]; omega
        · simp [ConsStage.rank]
      have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 5 → (p₀ = pZero g → a ≤ 5 ∨ 6 ≤ a) →
          ¬ (4 < a ∧ a ≤ (if p₀ = pZero g then 5 else 7 + 2 * g.R)) → a < chunkStride g →
          1 + ch.val * chunkStride g + a ≤ nextSt.rank →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 4 := by
        intro ch a _ _ hnot ha hle
        have hcur : nextSt.rank = 1 + ch₀.val * chunkStride g + (if p₀ = pZero g then 5 else 7 + 2 * g.R) := by
          dsimp only [nextSt]; split_ifs <;> simp [ConsStage.rank, Nat.add_assoc]
        rw [hcur] at hle
        exact rank_step_preserve ha (by split_ifs <;> (simp only [chunkStride]; omega)) hnot hle
      have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedGemmWait, ConsStage.rank] using
            hPres ch 1 (by omega) (fun _ => by omega) (by split_ifs <;> omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedLocalRed, ConsStage.rank] using
            hPres ch 2 (by omega) (fun _ => by omega) (by split_ifs <;> omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPreArr, ConsStage.rank] using
            hPres ch 3 (by omega) (fun _ => by omega) (by split_ifs <;> omega) (by simp only [chunkStride]; omega) h
        · exact h
      have hPWe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
          (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
        intro r p ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
          have hcur : nextSt.rank = 1 + ch₀.val * chunkStride g + (if p = pZero g then 5 else 7 + 2 * g.R) := by
            dsimp only [nextSt]; split_ifs <;> simp [ConsStage.rank, Nat.add_assoc]
          unfold ConsStage.passedPreWait at h; rw [hcur] at h
          rcases rank_chunk_sep (by split_ifs <;> (simp only [chunkStride]; omega)) h with hlt | ⟨rfl, _⟩
          · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
            rw [Nat.add_mul, Nat.one_mul] at hmul
            simp only [ConsStage.passedPreWait, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
          · exact False.elim (hch rfl)
        · exact h
      have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
        intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩
          have hst0 : nextSt = .pubReady ch₀ := by simp [nextSt, hp0]
          rw [hst0] at h
          subst hp0
          simpa [hst, ConsStage.passedPub, ConsStage.rank] using
            rank_step_preserve (ch₀ := ch₀) (prev := 4) (cur := 5) (a := 7) (by simp only [chunkStride]; omega) (by simp only [chunkStride]; omega) (by omega) h
        · exact h
      have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
        intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩
          have hst0 : nextSt = .pubReady ch₀ := by simp [nextSt, hp0]
          rw [hst0] at h
          subst hp0
          simpa [hst, ConsStage.passedPoll, ConsStage.rank] using
            rank_step_preserve (ch₀ := ch₀) (prev := 4) (cur := 5) (a := 9 + 2 * peer.val)
              (by have := peer.isLt; simp only [chunkStride]; omega) (by simp only [chunkStride]; omega) (by omega) h
        · exact h
      have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using
            hPres ch (9 + 2 * g.R) (by omega) (fun _ => by omega) (by split_ifs <;> omega) (by simp only [chunkStride]; omega)
              (by simpa [ConsStage.passedPostArr, Nat.add_assoc] using h)
        · exact h
      have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using
            hPres ch (11 + 2 * g.R) (by omega) (fun _ => by omega) (by split_ifs <;> omega) (by simp only [chunkStride]; omega)
              (by simpa [ConsStage.passedPostWait, Nat.add_assoc] using h)
        · exact h
      have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          have h1 : 1 + (ch.val + 1) * chunkStride g ≤ 1 + ch₀.val * chunkStride g + (7 + 2 * g.R) :=
            le_trans h hNextRankLe
          simpa [hst, ConsStage.passedAR, ConsStage.rank] using
            rank_step_preserve_ar (prev := 4) (by simp only [chunkStride]; omega) h1
        · exact h
      refine ⟨gh',
        { pendingNil := rfl
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩
              rw [Function.update_self]; simp only [and_self, ↓reduceIte]
              dsimp only [nextSt]; by_cases hp0 : p = pZero g
              · simp [ConsAt, hp0]
              · simp [ConsAt, hp0]
            · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_cons (hi.histClass i occ hget)
                ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
                (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun r p ch hp => ?_) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
              have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
                rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPreWait, ConsStage.rank] at hp
              dsimp only [gh']; rw [if_neg hne]
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iConsPreWait r₀ p₀ ch₀ = s.history.length := by simp [gh']
              rw [← hi0]
              refine .consPreWait r₀ p₀ ch₀ ?_
              dsimp only [gh', nextSt]; rw [if_pos ⟨rfl, rfl⟩]
              split_ifs
              · simp [ConsStage.passedPreWait, ConsStage.rank]
              · simp [ConsStage.passedPreWait, ConsStage.rank]; omega
          prodUniqueLast := hi.prodUniqueLast
          prodLastAllArrived := hi.prodLastAllArrived
          prodAllArrivedHasLast := hi.prodAllArrivedHasLast
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h => by
            by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsPreWait r p ch = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, by simp⟩
            · have hi0 : gh'.iConsPreWait r p ch = gh.iConsPreWait r p ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe_ne r p ch heq h)
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := hi.ltStoreToCnt
          ltCntToLastCnt := hi.ltCntToLastCnt
          ltLastCntToPub := hi.ltLastCntToPub
          ltPubToReset := hi.ltPubToReset
          gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
          ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
          ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
          preWaitNeedsAllPreArr := fun r p ch h p' => by
            by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsPreWait r p ch = s.history.length := by simp [gh']
              rw [hi0]
              exact ⟨le_trans (hAllPreArr p') (hRank r p'), (hi.atConsPreArr r p' ch (hAllPreArr p')).1⟩
            · have hi0 : gh'.iConsPreWait r p ch = gh.iConsPreWait r p ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe_ne r p ch heq h) p'
              exact ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPreWaitToPub := fun r ch h => by
            have h' := hPube r ch h
            have hne : ¬ (r = r₀ ∧ pZero g = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, hp0, rfl⟩; subst hp0
              simp [hst, ConsStage.passedPub, ConsStage.rank] at h'
            dsimp only [gh']; rw [if_neg hne]; exact hi.ltPreWaitToPub r ch h'
          pollNeedsPeerPub := fun r ch peer h =>
            let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
            ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
          ltPollToPostArr := fun r ch h peer =>
            let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
            ⟨le_trans hp (hRank r (pZero g)), hlt⟩
          postWaitNeedsAllPostArr := fun r p ch h p' =>
            let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
            ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
          barArrFull := fun r p => by
            rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; dsimp only [nextSt]; split_ifs <;> simp [Occurrence.event?, consBarWaitEmit, Event.bump?, hst, ConsStage.arrCount]
            · simp [Occurrence.event?, consBarWaitEmit, Event.bump?]
          barVal := fun r => by
            change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
            rw [barVal_append_issued_none _ _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), hi.barVal r]
            refine Finset.sum_congr rfl fun p _ => ?_
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; dsimp only [nextSt]; split_ifs <;> simp [hst, ConsStage.arrCount]
            · rfl
          cntVal := hi.cntVal
          gemmDoneVal := hi.gemmDoneVal
          topkDoneVal := fun r ch => by
            rw [hi.topkDoneVal r ch]
            have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
              ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
            simp [hiff]
          gemmVal := hi.gemmVal
          reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
          outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
          frame := hi.frame }⟩
  | pubWait ch₀ =>
    rw [hst] at hAt; rcases hAt with ⟨hp0, hAtPC⟩
    subst hp0
    rw [hAtPC] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf
    rw [hi.pendingNil] at hfin; subst hfin; subst hvs
    have htr : (s.history ++ [Occurrence.issued (cons g r₀ (pZero g)) (consPublishEmit g r₀ ch₀)]).filterMap
        Occurrence.event? = s.trace ++ [(cons g r₀ (pZero g), (consPublishEmit g r₀ ch₀).event)] :=
      trace_append_issued s.history _ _
    have hlen : ∀ {n}, n < s.history.length →
        n < (s.history ++ [Occurrence.issued (cons g r₀ (pZero g)) (consPublishEmit g r₀ ch₀)]).length := by
      intro n hn; simp; omega
    have hPreW0 : (gh.cSt r₀ (pZero g)).passedPreWait ch₀ := by
      simp [hst, ConsStage.passedPreWait, ConsStage.rank]
    let gh' : Ghost g :=
      { gh with
        cSt := fun r p => if r = r₀ ∧ p = pZero g then .pollReady ch₀ (rZero g) else gh.cSt r p
        iConsPub := fun r ch => if r = r₀ ∧ ch = ch₀ then s.history.length else gh.iConsPub r ch }
    have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
      intro r p; dsimp only [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; simp [hst, ConsStage.rank, rZero]
      · exact le_refl _
    have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 7 → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 7 →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + 6 :=
      fun ch a hne ha hle => rank_step_preserve ha (by simp only [chunkStride]; omega) (by omega) hle
    have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedGemmWait, ConsStage.rank, rZero] using hPres ch 1 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedGemmWait, ConsStage.rank, rZero] using h)
      · exact h
    have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedLocalRed, ConsStage.rank, rZero] using hPres ch 2 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedLocalRed, ConsStage.rank, rZero] using h)
      · exact h
    have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreArr, ConsStage.rank, rZero] using hPres ch 3 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreArr, ConsStage.rank, rZero] using h)
      · exact h
    have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreWait, ConsStage.rank, rZero] using hPres ch 5 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreWait, ConsStage.rank, rZero] using h)
      · exact h
    have hPube_ne : ∀ r ch, ¬ (r = r₀ ∧ ch = ch₀) →
        (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
      intro r ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, _⟩
        have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, hc⟩
        simp only [ConsStage.passedPub, ConsStage.rank, rZero, Nat.mul_zero, Nat.add_zero] at h
        rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, _⟩
        · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hmul
          simp only [ConsStage.passedPub, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
        · exact False.elim (hch rfl)
      · exact h
    have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
      intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, _⟩
        simpa [hst, ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using
          hPres ch (9 + 2 * peer.val) (by omega) (by have := peer.isLt; simp [chunkStride]; omega)
            (by simpa [ConsStage.passedPoll, ConsStage.rank, rZero, Nat.add_assoc] using h)
      · exact h
    have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using
          hPres ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega)
            (by simpa [ConsStage.passedPostArr, ConsStage.rank, rZero, Nat.add_assoc] using h)
      · exact h
    have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using
          hPres ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega)
            (by simpa [ConsStage.passedPostWait, ConsStage.rank, rZero, Nat.add_assoc] using h)
      · exact h
    have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedAR, ConsStage.rank] using
          rank_step_preserve_ar (prev := 6) (cur := 7) (by simp only [chunkStride]; omega)
            (by simpa [ConsStage.passedAR, ConsStage.rank, rZero] using h)
      · exact h
    refine ⟨gh',
      { pendingNil := rfl
        otherNone := fun b hb => by
          dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
          exact hi.otherNone b hb
        prodAt := fun r ch k => by
          dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ (pZero g))]; exact hi.prodAt r ch k
        consAt := fun r p => by
          dsimp only [gh']; by_cases heq : r = r₀ ∧ p = pZero g
          · rcases heq with ⟨rfl, rfl⟩; rw [Function.update_self, if_pos ⟨rfl, rfl⟩]; exact ⟨rfl, rfl⟩
          · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
        histClass := fun i occ hget => by
          by_cases hlt : i < s.history.length
          · rw [getElem?_append_old hlt] at hget
            refine occClass_mono_cons (hi.histClass i occ hget)
              ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun r ch hp => ?_) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
            have hne : ¬ (r = r₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl⟩; simp [hst, ConsStage.passedPub, ConsStage.rank] at hp
            dsimp only [gh']; rw [if_neg hne]
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
            subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
            have hi0 : gh'.iConsPub r₀ ch₀ = s.history.length := by simp [gh']
            rw [← hi0]
            exact .consPub r₀ ch₀ (by simp [gh', ConsStage.passedPub, ConsStage.rank, rZero])
        prodUniqueLast := hi.prodUniqueLast
        prodLastAllArrived := hi.prodLastAllArrived
        prodAllArrivedHasLast := hi.prodAllArrivedHasLast
        atProdStore := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdStore r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdCnt := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdPub := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdPub r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdReset := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdReset r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsGemmWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsLocalRed := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPreArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPreWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPub := fun r ch h => by
          by_cases heq : r = r₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl⟩
            have hi0 : gh'.iConsPub r ch = s.history.length := by simp [gh']
            rw [hi0]; exact ⟨by simp, by simp⟩
          · have hi0 : gh'.iConsPub r ch = gh.iConsPub r ch := by simp [gh', heq]
            rw [hi0]
            obtain ⟨hl, hg⟩ := hi.atConsPub r ch (hPube_ne r ch heq h)
            exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPoll := fun r ch peer h =>
          let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPostArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPostWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsAR := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        ltStoreToCnt := hi.ltStoreToCnt
        ltCntToLastCnt := hi.ltCntToLastCnt
        ltLastCntToPub := hi.ltLastCntToPub
        ltPubToReset := hi.ltPubToReset
        gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
        ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
        ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
        preWaitNeedsAllPreArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPreWaitToPub := fun r ch h => by
          by_cases heq : r = r₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl⟩
            have hi0 : gh'.iConsPub r ch = s.history.length := by simp [gh']
            rw [hi0]; exact (hi.atConsPreWait r (pZero g) ch hPreW0).1
          · have hi0 : gh'.iConsPub r ch = gh.iConsPub r ch := by simp [gh', heq]
            rw [hi0]; exact hi.ltPreWaitToPub r ch (hPube_ne r ch heq h)
        pollNeedsPeerPub := fun r ch peer h => by
          obtain ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
          have hne : ¬ (peer = r₀ ∧ ch = ch₀) := by
            rintro ⟨rfl, rfl⟩; simp [hst, ConsStage.passedPub, ConsStage.rank] at hp
          exact ⟨le_trans hp (hRank peer (pZero g)), by dsimp only [gh']; rw [if_neg hne]; exact hlt⟩
        ltPollToPostArr := fun r ch h peer =>
          let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
          ⟨le_trans hp (hRank r (pZero g)), hlt⟩
        postWaitNeedsAllPostArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
        barArrFull := fun r p => by
          rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
          dsimp only [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, rfl⟩; simp [Occurrence.event?, consPublishEmit, Event.bump?, hst, ConsStage.arrCount]
          · simp [Occurrence.event?, consPublishEmit, Event.bump?]
        barVal := fun r => by
          change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
          rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPublishEmit, Event.bump?]), hi.barVal r]
          refine Finset.sum_congr rfl fun p _ => ?_
          dsimp only [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, rfl⟩; simp [hst, ConsStage.arrCount]
          · rfl
        cntVal := fun r ch => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          rw [w.read_other _ _ _ _ (by simp [cntCell, topkDoneCell])]; exact hi.cntVal r ch
        gemmDoneVal := fun r ch => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]; exact hi.gemmDoneVal r ch
        topkDoneVal := fun r ch => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          by_cases heq : r = r₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl⟩
            rw [w.read_same, if_pos (by simp [gh', ConsStage.passedPub, ConsStage.rank, rZero])]
          · have hne : topkDoneCell r.val ch.val ≠ topkDoneCell r₀.val ch₀.val := by
              intro h; simp only [topkDoneCell, Addr.mk.injEq, Space.global.injEq] at h
              exact heq ⟨Fin.ext h.1, Fin.ext h.2.2⟩
            rw [w.read_other _ _ _ _ hne, hi.topkDoneVal r ch]
            have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
              ⟨hPube_ne r ch heq, fun h => le_trans h (hRank r (pZero g))⟩
            simp [hiff]
        gemmVal := fun r t k ch p h => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          rw [w.read_other _ _ _ _ (by simp [gemmCell, topkDoneCell])]; exact hi.gemmVal r t k ch p h
        reduceVal := fun r t ch p h => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          rw [w.read_other _ _ _ _ (by simp [reduceCell, topkDoneCell])]; exact hi.reduceVal r t ch p (hLRe r p ch h)
        outVal := fun r t ch p h => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          rw [w.read_other _ _ _ _ (by simp [outCell, topkDoneCell])]; exact hi.outVal r t ch p (hARe r p ch h)
        frame := fun q hq => by
          dsimp only [repMultiRankLaunch, multiRankLaunch]
          rw [w.read_other _ _ _ _ (fun h => by subst h; exact hq (.topkDone r₀ ch₀))]; exact hi.frame q hq }⟩
  | pollWait ch₀ peer₀ =>
    rw [hst] at hAt; rcases hAt with ⟨hp0, hAtPC⟩
    subst hp0
    rw [hAtPC] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf with
    | wait _ _ _ _ _ old hread henab =>
      rw [hi.pendingNil] at hfin; subst hfin; subst hvs
      have hPeerPub : (gh.cSt peer₀ (pZero g)).passedPub ch₀ := by
        have htd := hi.topkDoneVal peer₀ ch₀
        simp only [Machine.count?, htd] at hread
        split_ifs at hread with hp
        · exact hp
        · have h0 : (MemCell.of .nat 0).readAs .nat = some 0 := rfl
          rw [h0, Option.some.injEq] at hread
          rw [← hread] at henab; simp [Cmp.holds] at henab
      have htr : (s.history ++ [Occurrence.issued (cons g r₀ (pZero g)) (consPollEmit g r₀ ch₀ peer₀)]).filterMap
          Occurrence.event? = s.trace ++ [(cons g r₀ (pZero g), (consPollEmit g r₀ ch₀ peer₀).event)] :=
        trace_append_issued s.history _ _
      have hlen : ∀ {n}, n < s.history.length →
          n < (s.history ++ [Occurrence.issued (cons g r₀ (pZero g)) (consPollEmit g r₀ ch₀ peer₀)]).length := by
        intro n hn; simp; omega
      let nextSt : ConsStage g :=
        if h : peer₀.val + 1 < g.R then .pollReady ch₀ ⟨peer₀.val + 1, h⟩ else .postArrReady ch₀
      have hp0lt := peer₀.isLt
      have hNextRank : nextSt.rank = 1 + ch₀.val * chunkStride g + (9 + 2 * peer₀.val) := by
        dsimp only [nextSt]; split_ifs with h
        · simp [ConsStage.rank]; omega
        · have heq : peer₀.val + 1 = g.R := by omega
          simp [ConsStage.rank]; omega
      have hNextArr : nextSt.arrCount = 2 * ch₀.val + 1 := by
        dsimp only [nextSt]; split_ifs <;> simp [ConsStage.arrCount]
      let gh' : Ghost g :=
        { gh with
          cSt := fun r p => if r = r₀ ∧ p = pZero g then nextSt else gh.cSt r p
          iConsPoll := fun r ch peer =>
            if r = r₀ ∧ ch = ch₀ ∧ peer = peer₀ then s.history.length else gh.iConsPoll r ch peer }
      have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
        intro r p; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; rw [hNextRank]; simp [hst, ConsStage.rank]
        · exact le_refl _
      have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 9 + 2 * peer₀.val → a < chunkStride g →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (9 + 2 * peer₀.val) →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (8 + 2 * peer₀.val) :=
        fun ch a hne ha hle => rank_step_preserve ha (by simp only [chunkStride]; omega) (by omega) hle
      have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedGemmWait at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch 1 (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedLocalRed at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch 2 (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedPreArr at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch 3 (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedPreWait at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch 5 (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
        intro r ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ pZero g = pZero g
        · rcases heq with ⟨rfl, _⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedPub at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch 7 (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hPolle_ne : ∀ r ch peer, ¬ (r = r₀ ∧ ch = ch₀ ∧ peer = peer₀) →
          (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
        intro r ch peer hne h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ pZero g = pZero g
        · rcases heq with ⟨rfl, _⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedPoll at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, hab⟩
          · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
            rw [Nat.add_mul, Nat.one_mul] at hmul; have := peer.isLt; simp only [chunkStride] at hmul ⊢; omega
          · have hpe : peer ≠ peer₀ := fun hp => hne ⟨rfl, rfl, hp⟩
            have hval : peer.val ≠ peer₀.val := fun e => hpe (Fin.ext e)
            omega
        · rw [if_neg heq] at h; exact h
      have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedPostArr at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedPostWait at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact hPres ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
        intro r p ch h; dsimp only [gh'] at h; by_cases heq : r = r₀ ∧ p = pZero g
        · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
          unfold ConsStage.passedAR at h ⊢; rw [hNextRank] at h; rw [hst]; simp only [ConsStage.rank]
          exact rank_step_preserve_ar (prev := 8 + 2 * peer₀.val) (cur := 9 + 2 * peer₀.val) (by simp only [chunkStride]; omega) h
        · rw [if_neg heq] at h; exact h
      refine ⟨gh',
        { pendingNil := rfl
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ (pZero g))]; exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ p = pZero g
            · rcases heq with ⟨rfl, rfl⟩
              rw [Function.update_self, if_pos ⟨rfl, rfl⟩]
              dsimp only [nextSt]; by_cases hn : peer₀.val + 1 < g.R
              · simp [ConsAt, hn]
              · simp [ConsAt, hn]
            · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_cons (hi.histClass i occ hget)
                ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
                (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun r ch peer hp => ?_)
                (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
              have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ peer = peer₀) := by
                rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPoll, ConsStage.rank] at hp
              dsimp only [gh']; rw [if_neg hne]
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iConsPoll r₀ ch₀ peer₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .consPoll r₀ ch₀ peer₀ (by simp [gh', ConsStage.passedPoll, hNextRank])
          prodUniqueLast := hi.prodUniqueLast
          prodLastAllArrived := hi.prodLastAllArrived
          prodAllArrivedHasLast := hi.prodAllArrivedHasLast
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h => by
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ peer = peer₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsPoll r ch peer = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, by simp⟩
            · have hi0 : gh'.iConsPoll r ch peer = gh.iConsPoll r ch peer := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle_ne r ch peer heq h)
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := hi.ltStoreToCnt
          ltCntToLastCnt := hi.ltCntToLastCnt
          ltLastCntToPub := hi.ltLastCntToPub
          ltPubToReset := hi.ltPubToReset
          gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
          ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
          ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
          preWaitNeedsAllPreArr := fun r p ch h p' =>
            let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
            ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
          pollNeedsPeerPub := fun r ch peer h => by
            by_cases heq : r = r₀ ∧ ch = ch₀ ∧ peer = peer₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsPoll r ch peer = s.history.length := by simp [gh']
              rw [hi0]
              exact ⟨le_trans hPeerPub (hRank peer (pZero g)), (hi.atConsPub peer ch hPeerPub).1⟩
            · have hi0 : gh'.iConsPoll r ch peer = gh.iConsPoll r ch peer := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle_ne r ch peer heq h)
              exact ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
          ltPollToPostArr := fun r ch h peer => by
            obtain ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
            have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ peer = peer₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPoll, ConsStage.rank] at hp
            exact ⟨le_trans hp (hRank r (pZero g)), by dsimp only [gh']; rw [if_neg hne]; exact hlt⟩
          postWaitNeedsAllPostArr := fun r p ch h p' =>
            let ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
            ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
          barArrFull := fun r p => by
            rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; rw [hNextArr]; simp [Occurrence.event?, consPollEmit, Event.bump?, hst, ConsStage.arrCount]
            · simp [Occurrence.event?, consPollEmit, Event.bump?]
          barVal := fun r => by
            change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
            rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPollEmit, Event.bump?]), hi.barVal r]
            refine Finset.sum_congr rfl fun p _ => ?_
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; rw [hNextArr]; simp [hst, ConsStage.arrCount]
            · rfl
          cntVal := hi.cntVal
          gemmDoneVal := hi.gemmDoneVal
          topkDoneVal := fun r ch => by
            rw [hi.topkDoneVal r ch]
            have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
              ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
            simp [hiff]
          gemmVal := hi.gemmVal
          reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
          outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
          frame := hi.frame }⟩
  | postArrWait ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf
    have hfin' : final = { mem := s.mem, history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)], pending := [] } := by
      simpa [hi.pendingNil] using hfin
    subst hfin'; subst hvs
    have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).filterMap
        Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)] :=
      trace_append_issued s.history _ _
    have hlen : ∀ {n}, n < s.history.length →
        n < (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]).length := by
      intro n hn; simp; omega
    let gh' : Ghost g :=
      { gh with
        cSt := fun r p => if r = r₀ ∧ p = p₀ then .postWaitReady ch₀ else gh.cSt r p
        iConsPostArr := fun r p ch =>
          if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPostArr r p ch }
    have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
      intro r p; dsimp only [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; simp [hst, ConsStage.rank]
      · exact le_refl _
    have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 9 + 2 * g.R → a < chunkStride g →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (9 + 2 * g.R) →
        1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (8 + 2 * g.R) :=
      fun ch a hne ha hle => rank_step_preserve ha (by simp only [chunkStride]; omega) (by omega) hle
    have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using hPres ch 1 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using hPres ch 2 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using hPres ch 3 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using hPres ch 5 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
      intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, hp0⟩; subst hp0
        simpa [hst, ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using hPres ch 7 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
      intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, hp0⟩; subst hp0
        have hplt := peer.isLt
        simpa [hst, ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using
          hPres ch (9 + 2 * peer.val) (by omega) (by simp only [chunkStride]; omega)
            (by simpa [ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hPoAe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
        (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
      intro r p ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
        rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, _⟩
        · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hmul
          simp only [ConsStage.passedPostArr, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
        · exact False.elim (hch rfl)
      · exact h
    have hPoWe : ∀ r p ch, (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using
          hPres ch (11 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega)
            (by simpa [ConsStage.passedPostWait, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
      intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
      · rcases heq with ⟨rfl, rfl⟩
        simpa [hst, ConsStage.passedAR, ConsStage.rank, Nat.add_assoc] using
          rank_step_preserve_ar (prev := 8 + 2 * g.R) (cur := 9 + 2 * g.R) (by simp only [chunkStride]; omega)
            (by simpa [ConsStage.passedAR, ConsStage.rank, Nat.add_assoc] using h)
      · exact h
    refine ⟨gh',
      { pendingNil := rfl
        otherNone := fun b hb => by
          dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
          exact hi.otherNone b hb
        prodAt := fun r ch k => by
          dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
        consAt := fun r p => by
          dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
          · rcases heq with ⟨rfl, rfl⟩; rw [Function.update_self, if_pos ⟨rfl, rfl⟩]; rfl
          · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
        histClass := fun i occ hget => by
          by_cases hlt : i < s.history.length
          · rw [getElem?_append_old hlt] at hget
            refine occClass_mono_cons (hi.histClass i occ hget)
              ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
              (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
              (fun r p ch hp => ?_) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
            have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPostArr, ConsStage.rank] at hp
            dsimp only [gh']; rw [if_neg hne]
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
            subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
            have hi0 : gh'.iConsPostArr r₀ p₀ ch₀ = s.history.length := by simp [gh']
            rw [← hi0]
            exact .consPostArr r₀ p₀ ch₀ (by simp [gh', ConsStage.passedPostArr, ConsStage.rank])
        prodUniqueLast := hi.prodUniqueLast
        prodLastAllArrived := hi.prodLastAllArrived
        prodAllArrivedHasLast := hi.prodAllArrivedHasLast
        atProdStore := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdStore r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdCnt := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdPub := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdPub r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atProdReset := fun r ch k h =>
          let ⟨hl, hg⟩ := hi.atProdReset r ch k h
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsGemmWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsLocalRed := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPreArr := fun r p ch h =>
          let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
           by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPreWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPub := fun r ch h =>
          let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPoll := fun r ch peer h =>
          let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsPostArr := fun r p ch h => by
          by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, rfl, rfl⟩
            have hi0 : gh'.iConsPostArr r p ch = s.history.length := by simp [gh']
            rw [hi0]
            refine ⟨by simp, by simp, ?_⟩
            rw [barArrivalsIn_append_full, hi.barArrFull r p]
            simp [Occurrence.event?, consBarArriveEmit, Event.bump?, hst, ConsStage.arrCount]
          · have hi0 : gh'.iConsPostArr r p ch = gh.iConsPostArr r p ch := by simp [gh', heq]
            rw [hi0]
            obtain ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe_ne r p ch heq h)
            exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
              by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
        atConsPostWait := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        atConsAR := fun r p ch h =>
          let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
          ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
        ltStoreToCnt := hi.ltStoreToCnt
        ltCntToLastCnt := hi.ltCntToLastCnt
        ltLastCntToPub := hi.ltLastCntToPub
        ltPubToReset := hi.ltPubToReset
        gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
        ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
        ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
        preWaitNeedsAllPreArr := fun r p ch h p' =>
          let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
          ⟨le_trans hpa (hRank r p'), hlt⟩
        ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
        pollNeedsPeerPub := fun r ch peer h =>
          let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
          ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
        ltPollToPostArr := fun r ch h peer => by
          by_cases heq : r = r₀ ∧ pZero g = p₀ ∧ ch = ch₀
          · rcases heq with ⟨rfl, hp0, rfl⟩
            have hi0 : gh'.iConsPostArr r (pZero g) ch = s.history.length := by simp [gh', hp0]
            rw [hi0]
            have hpp : (gh.cSt r (pZero g)).passedPoll ch peer := by
              rw [hp0, hst]; simp only [ConsStage.passedPoll, ConsStage.rank]
              have := peer.isLt; omega
            exact ⟨le_trans hpp (hRank r (pZero g)), (hi.atConsPoll r ch peer hpp).1⟩
          · have hi0 : gh'.iConsPostArr r (pZero g) ch = gh.iConsPostArr r (pZero g) ch := by simp [gh', heq]
            rw [hi0]
            obtain ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe_ne r (pZero g) ch heq h) peer
            exact ⟨le_trans hp (hRank r (pZero g)), hlt⟩
        postWaitNeedsAllPostArr := fun r p ch h p' => by
          obtain ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe r p ch h) p'
          have hne : ¬ (r = r₀ ∧ p' = p₀ ∧ ch = ch₀) := by
            rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPostArr, ConsStage.rank] at hpa
          exact ⟨le_trans hpa (hRank r p'), by dsimp only [gh']; rw [if_neg hne]; exact hlt⟩
        ltPostWaitToAR := fun r p ch h => hi.ltPostWaitToAR r p ch (hARe r p ch h)
        barArrFull := fun r p => by
          rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
          dsimp only [gh']
          by_cases heq : r = r₀ ∧ p = p₀
          · rcases heq with ⟨rfl, rfl⟩; simp [Occurrence.event?, consBarArriveEmit, Event.bump?, hst, ConsStage.arrCount]
          · have hne : cons g r₀ p₀ ≠ cons g r p := fun h => heq (cons_inj h.symm)
            simp [Occurrence.event?, consBarArriveEmit, Event.bump?, heq, hne]
        barVal := fun r => by
          change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
          rw [barVal_append_bar, hi.barVal r]
          by_cases hr : r = r₀
          · subst hr; rw [if_pos rfl]
            have hsum : (∑ p : Fin g.P, (gh'.cSt r p).arrCount) =
                (∑ p : Fin g.P, if p = p₀ then (gh.cSt r p₀).arrCount + 1 else (gh.cSt r p).arrCount) := by
              refine Finset.sum_congr rfl fun p _ => ?_
              dsimp only [gh']; by_cases hp : p = p₀
              · subst hp; simp [hst, ConsStage.arrCount]
              · simp [hp]
            rw [hsum, sum_update_add_one (fun p => (gh.cSt r p).arrCount) p₀]
          · rw [if_neg hr, Nat.add_zero]
            refine Finset.sum_congr rfl fun p _ => ?_
            simp [gh', hr]
        cntVal := hi.cntVal
        gemmDoneVal := hi.gemmDoneVal
        topkDoneVal := fun r ch => by
          rw [hi.topkDoneVal r ch]
          have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
            ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
          simp [hiff]
        gemmVal := hi.gemmVal
        reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
        outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
        frame := hi.frame }⟩
  | postWaitWait ch₀ =>
    rw [hst] at hAt; rw [hAt] at atPC; cases Option.some.inj atPC
    obtain ⟨m', pend', v, hf, hfin, hvs⟩ := fireGroup_single_inv fg
    cases hf with
    | wait _ _ _ _ _ old hread henab =>
      rw [hi.pendingNil] at hfin; subst hfin; subst hvs
      have hge : (2 * ch₀.val + 2) * g.P ≤ ∑ p : Fin g.P, (gh.cSt r₀ p).arrCount := by
        have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r₀) =
            some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r₀)) := rfl
        rw [hcnt, hi.barVal r₀, Option.some.injEq] at hread
        rw [← hread] at henab; exact henab
      -- Pigeonhole: every CTA on rank r₀ has already made its phase-(2*ch₀ + 2) arrival
      have hAllPostArr : ∀ p' : Fin g.P, (gh.cSt r₀ p').passedPostArr ch₀ := by
        by_cases hSome : ∃ p₁ : Fin g.P, (gh.cSt r₀ p₁).passedPostWait ch₀
        · obtain ⟨p₁, hp₁⟩ := hSome
          exact fun p' => (hi.postWaitNeedsAllPostArr r₀ p₁ ch₀ hp₁ p').1
        · push Not at hSome
          have hle : ∀ p' : Fin g.P, (gh.cSt r₀ p').arrCount ≤ 2 * ch₀.val + 2 :=
            fun p' => arrCount_le_of_not_passedPostWait ch₀ (gh.cSt r₀ p') (Nat.not_le.mpr (hSome p'))
          have heq := fin_all_eq_of_le_of_sum_ge hle hge
          intro p'
          exact (passedPostArr_iff_arrCount ch₀ (gh.cSt r₀ p')).mpr (by rw [heq p'])
      have htr : (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 2) * g.P))]).filterMap
          Occurrence.event? = s.trace ++ [(cons g r₀ p₀, (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 2) * g.P)).event)] :=
        trace_append_issued s.history _ _
      have hlen : ∀ {n}, n < s.history.length →
          n < (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 2) * g.P))]).length := by
        intro n hn; simp; omega
      let gh' : Ghost g :=
        { gh with
          cSt := fun r p => if r = r₀ ∧ p = p₀ then .arReady ch₀ else gh.cSt r p
          iConsPostWait := fun r p ch =>
            if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPostWait r p ch }
      have hRank : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := by
        intro r p; dsimp only [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; simp [hst, ConsStage.rank]
        · exact le_refl _
      have hPres : ∀ (ch : Fin g.C) (a : Nat), a ≠ 11 + 2 * g.R → a < chunkStride g →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (11 + 2 * g.R) →
          1 + ch.val * chunkStride g + a ≤ 1 + ch₀.val * chunkStride g + (10 + 2 * g.R) :=
        fun ch a hne ha hle => rank_step_preserve ha (by simp only [chunkStride]; omega) (by omega) hle
      have hGWe : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch → (gh.cSt r p).passedGemmWait ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using hPres ch 1 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedGemmWait, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hLRe : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → (gh.cSt r p).passedLocalRed ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using hPres ch 2 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedLocalRed, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hPAe : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → (gh.cSt r p).passedPreArr ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using hPres ch 3 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreArr, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hPWe : ∀ r p ch, (gh'.cSt r p).passedPreWait ch → (gh.cSt r p).passedPreWait ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; simpa [hst, ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using hPres ch 5 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPreWait, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hPube : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → (gh.cSt r (pZero g)).passedPub ch := by
        intro r ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; subst hp0
          simpa [hst, ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using hPres ch 7 (by omega) (by simp only [chunkStride]; omega) (by simpa [ConsStage.passedPub, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hPolle : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer → (gh.cSt r (pZero g)).passedPoll ch peer := by
        intro r ch peer h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; subst hp0
          have hplt := peer.isLt
          simpa [hst, ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using
            hPres ch (9 + 2 * peer.val) (by omega) (by simp only [chunkStride]; omega)
              (by simpa [ConsStage.passedPoll, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hPoAe : ∀ r p ch, (gh'.cSt r p).passedPostArr ch → (gh.cSt r p).passedPostArr ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using
            hPres ch (9 + 2 * g.R) (by omega) (by simp only [chunkStride]; omega)
              (by simpa [ConsStage.passedPostArr, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      have hPoWe_ne : ∀ r p ch, ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) →
          (gh'.cSt r p).passedPostWait ch → (gh.cSt r p).passedPostWait ch := by
        intro r p ch hne h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          have hch : ch ≠ ch₀ := fun hc => hne ⟨rfl, rfl, hc⟩
          rcases rank_chunk_sep (by simp only [chunkStride]; omega) h with hlt | ⟨rfl, _⟩
          · have hmul : (ch.val + 1) * chunkStride g ≤ ch₀.val * chunkStride g := Nat.mul_le_mul_right _ hlt
            rw [Nat.add_mul, Nat.one_mul] at hmul
            simp only [ConsStage.passedPostWait, ConsStage.rank, hst, chunkStride] at hmul ⊢; omega
          · exact False.elim (hch rfl)
        · exact h
      have hARe : ∀ r p ch, (gh'.cSt r p).passedAR ch → (gh.cSt r p).passedAR ch := by
        intro r p ch h; dsimp only [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩
          simpa [hst, ConsStage.passedAR, ConsStage.rank, Nat.add_assoc] using
            rank_step_preserve_ar (prev := 10 + 2 * g.R) (cur := 11 + 2 * g.R) (by simp only [chunkStride]; omega)
              (by simpa [ConsStage.passedAR, ConsStage.rank, Nat.add_assoc] using h)
        · exact h
      refine ⟨gh',
        { pendingNil := rfl
          otherNone := fun b hb => by
            dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
            exact hi.otherNone b hb
          prodAt := fun r ch k => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
          consAt := fun r p => by
            dsimp only [gh']; by_cases heq : r = r₀ ∧ p = p₀
            · rcases heq with ⟨rfl, rfl⟩; rw [Function.update_self, if_pos ⟨rfl, rfl⟩]; rfl
            · rw [Function.update_of_ne (fun h => heq (cons_inj h)), if_neg heq]; exact hi.consAt r p
          histClass := fun i occ hget => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hget
              refine occClass_mono_cons (hi.histClass i occ hget)
                ⟨rfl, rfl, rfl, rfl, rfl⟩ hRank
                (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
                (fun _ _ _ _ => rfl) (fun r p ch hp => ?_) (fun _ _ _ _ => rfl)
              have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
                rintro ⟨rfl, rfl, rfl⟩; simp [hst, ConsStage.passedPostWait, ConsStage.rank] at hp
              dsimp only [gh']; rw [if_neg hne]
            · have hi_eq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hi_eq; rw [getElem?_append_new] at hget; cases Option.some.inj hget
              have hi0 : gh'.iConsPostWait r₀ p₀ ch₀ = s.history.length := by simp [gh']
              rw [← hi0]
              exact .consPostWait r₀ p₀ ch₀ (by simp [gh', ConsStage.passedPostWait, ConsStage.rank])
          prodUniqueLast := hi.prodUniqueLast
          prodLastAllArrived := hi.prodLastAllArrived
          prodAllArrivedHasLast := hi.prodAllArrivedHasLast
          atProdStore := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdStore r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdCnt := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdCnt r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdPub := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdPub r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atProdReset := fun r ch k h =>
            let ⟨hl, hg⟩ := hi.atProdReset r ch k h
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsGemmWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsGemmWait r p ch (hGWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsLocalRed := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsLocalRed r p ch (hLRe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPreArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPreArr r p ch (hPAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPreWait := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsPreWait r p ch (hPWe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPub := fun r ch h =>
            let ⟨hl, hg⟩ := hi.atConsPub r ch (hPube r ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPoll := fun r ch peer h =>
            let ⟨hl, hg⟩ := hi.atConsPoll r ch peer (hPolle r ch peer h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsPostArr := fun r p ch h =>
            let ⟨hl, hg, ha⟩ := hi.atConsPostArr r p ch (hPoAe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg,
             by rw [barArrivalsIn_append_of_le (Nat.succ_le_of_lt hl)]; exact ha⟩
          atConsPostWait := fun r p ch h => by
            by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsPostWait r p ch = s.history.length := by simp [gh']
              rw [hi0]; exact ⟨by simp, by simp⟩
            · have hi0 : gh'.iConsPostWait r p ch = gh.iConsPostWait r p ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hl, hg⟩ := hi.atConsPostWait r p ch (hPoWe_ne r p ch heq h)
              exact ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          atConsAR := fun r p ch h =>
            let ⟨hl, hg⟩ := hi.atConsAR r p ch (hARe r p ch h)
            ⟨hlen hl, by rw [getElem?_append_old hl]; exact hg⟩
          ltStoreToCnt := hi.ltStoreToCnt
          ltCntToLastCnt := hi.ltCntToLastCnt
          ltLastCntToPub := hi.ltLastCntToPub
          ltPubToReset := hi.ltPubToReset
          gemmWaitNeedsPub := fun r p ch h => hi.gemmWaitNeedsPub r p ch (hGWe r p ch h)
          ltGemmWaitToLocalRed := fun r p ch h => hi.ltGemmWaitToLocalRed r p ch (hLRe r p ch h)
          ltLocalRedToPreArr := fun r p ch h => hi.ltLocalRedToPreArr r p ch (hPAe r p ch h)
          preWaitNeedsAllPreArr := fun r p ch h p' =>
            let ⟨hpa, hlt⟩ := hi.preWaitNeedsAllPreArr r p ch (hPWe r p ch h) p'
            ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPreWaitToPub := fun r ch h => hi.ltPreWaitToPub r ch (hPube r ch h)
          pollNeedsPeerPub := fun r ch peer h =>
            let ⟨hp, hlt⟩ := hi.pollNeedsPeerPub r ch peer (hPolle r ch peer h)
            ⟨le_trans hp (hRank peer (pZero g)), hlt⟩
          ltPollToPostArr := fun r ch h peer =>
            let ⟨hp, hlt⟩ := hi.ltPollToPostArr r ch (hPoAe r (pZero g) ch h) peer
            ⟨le_trans hp (hRank r (pZero g)), hlt⟩
          postWaitNeedsAllPostArr := fun r p ch h p' => by
            by_cases heq : r = r₀ ∧ p = p₀ ∧ ch = ch₀
            · rcases heq with ⟨rfl, rfl, rfl⟩
              have hi0 : gh'.iConsPostWait r p ch = s.history.length := by simp [gh']
              rw [hi0]
              exact ⟨le_trans (hAllPostArr p') (hRank r p'), (hi.atConsPostArr r p' ch (hAllPostArr p')).1⟩
            · have hi0 : gh'.iConsPostWait r p ch = gh.iConsPostWait r p ch := by simp [gh', heq]
              rw [hi0]
              obtain ⟨hpa, hlt⟩ := hi.postWaitNeedsAllPostArr r p ch (hPoWe_ne r p ch heq h) p'
              exact ⟨le_trans hpa (hRank r p'), hlt⟩
          ltPostWaitToAR := fun r p ch h => by
            have h' := hARe r p ch h
            have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
              rintro ⟨rfl, rfl, rfl⟩
              simp only [hst, ConsStage.passedAR, ConsStage.rank, Nat.add_mul, Nat.one_mul, chunkStride] at h'; omega
            dsimp only [gh']; rw [if_neg hne]; exact hi.ltPostWaitToAR r p ch h'
          barArrFull := fun r p => by
            rw [List.length_append, List.length_singleton, barArrivalsIn_append_full, hi.barArrFull r p]
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; simp [Occurrence.event?, consBarWaitEmit, Event.bump?, hst, ConsStage.arrCount]
            · simp [Occurrence.event?, consBarWaitEmit, Event.bump?]
          barVal := fun r => by
            change Counter.value _ ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
            rw [barVal_append_issued_none _ _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), hi.barVal r]
            refine Finset.sum_congr rfl fun p _ => ?_
            dsimp only [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl⟩; simp [hst, ConsStage.arrCount]
            · rfl
          cntVal := hi.cntVal
          gemmDoneVal := hi.gemmDoneVal
          topkDoneVal := fun r ch => by
            rw [hi.topkDoneVal r ch]
            have hiff : (gh'.cSt r (pZero g)).passedPub ch ↔ (gh.cSt r (pZero g)).passedPub ch :=
              ⟨hPube r ch, fun h => le_trans h (hRank r (pZero g))⟩
            simp [hiff]
          gemmVal := hi.gemmVal
          reduceVal := fun r t ch p h => hi.reduceVal r t ch p (hLRe r p ch h)
          outVal := fun r t ch p h => hi.outVal r t ch p (hARe r p ch h)
          frame := hi.frame }⟩

private theorem multiRankInv_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)} {c : Choice}
    (hi : MultiRankInv g inp reach w init gh s)
    (hs : step (repMultiRankLaunch g inp reach w) s c u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u := by
  cases hs with
  | deliver hout => simp [hi.pendingNil] at hout
  | @segment a pc seg m' atPC hsegDef _ _ hrun =>
    cases hdec : decodeAgent g a with
    | none => simp [hi.otherNone a hdec] at atPC
    | some res =>
      rcases res with ⟨r₀, p₀⟩ | ⟨r₀, ch₀, k₀⟩
      · have ha : a = cons g r₀ p₀ := (decodeAgent_eq_inl_iff g a r₀ p₀).mp hdec
        subst ha
        exact multiRankInv_cons_seg_step hi r₀ p₀ atPC hsegDef hrun
      · have ha : a = prod g r₀ ch₀ k₀ := (decodeAgent_eq_inr_iff g a r₀ ch₀ k₀).mp hdec
        subst ha
        exact multiRankInv_prod_step hi r₀ ch₀ k₀ (step.segment atPC hsegDef ‹_› ‹_› hrun)
  | @fire a e rest cont final vs atPC _ fg =>
    cases hdec : decodeAgent g a with
    | none => simp [hi.otherNone a hdec] at atPC
    | some res =>
      rcases res with ⟨r₀, p₀⟩ | ⟨r₀, ch₀, k₀⟩
      · have ha : a = cons g r₀ p₀ := (decodeAgent_eq_inl_iff g a r₀ p₀).mp hdec
        subst ha
        exact multiRankInv_cons_fire_step hi r₀ p₀ atPC fg
      · have ha : a = prod g r₀ ch₀ k₀ := (decodeAgent_eq_inr_iff g a r₀ ch₀ k₀).mp hdec
        subst ha
        exact multiRankInv_prod_step hi r₀ ch₀ k₀ (step.fire atPC ‹_› fg)

private theorem multiRankInv_run {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final) :
    ∃ gh, MultiRankInv g inp reach w init gh final := by
  have hgen : ∀ {s u sched gh}, MultiRankInv g inp reach w init gh s →
      Run (repMultiRankLaunch g inp reach w) s sched u →
      ∃ gh', MultiRankInv g inp reach w init gh' u := by
    intro s u sched gh hi hr
    induction hr generalizing gh with
    | nil => exact ⟨gh, hi⟩
    | cons hs _ ih =>
      obtain ⟨gh₁, h1⟩ := multiRankInv_step hi hs
      exact ih h1
  exact hgen (multiRankInv_init inp reach w hclr) hrun

/-! ### Section 6: Zero-`CountingEdge` HB, All-Schedules `DRF`, `¬ Fault`, `Safe`, Progress, `Completes`, `ImplementsAll`, and BF16 Exactness -/

private theorem hb_po {g : Geo} {inp : Inputs g} {reach : ShmemReach} {w : CellWrites}
    {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (repMultiRankLaunch g inp reach w) h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

@[local simp] private theorem seg_access_simp (a : Agent) (rs ws : Set Addr)
    (p : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.segment a rs ws).access p k m ↔
      m = .plain ∧ ((k = .load ∧ p ∈ rs) ∨ (k = .store ∧ p ∈ ws)) := by
  cases k <;> cases m <;> simp [Occurrence.access]

@[local simp] private theorem barArrive_access_simp (g : Geo) (r : Fin g.R) (p : Fin g.P)
    (q : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued (cons g r p) (consBarArriveEmit g r p)).access q k m ↔ False := by
  simp [Occurrence.access, consBarArriveEmit, Event.accesses, gridBar, Bump.accesses]

@[local simp] private theorem barWait_access_simp (g : Geo) (r : Fin g.R) (p : Fin g.P)
    (n : Nat) (q : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued (cons g r p) (consBarWaitEmit g r p n)).access q k m ↔ False := by
  simp [Occurrence.access, consBarWaitEmit, Event.accesses, gridBar]

private theorem prodCnt_extendsRelease {g : Geo} {r : Fin g.R} {ch : Fin g.C}
    {occ : Occurrence} {gh : Ghost g} {i : Nat} (hc : OccClass g gh i occ)
    (hnotReset : ∀ k', gh.pSt r ch k' = .doneLast → i ≠ gh.iProdReset r ch) :
    occ.extendsRelease (.word (cntCell r.val ch.val)) := by
  cases hc with
  | emptySeg _ _ => intro _ _ ha _; simp at ha
  | prodStore _ _ _ _ =>
    intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_setOf_eq] at ha
    obtain ⟨_, _, _, h⟩ := ha; simp [cntCell, gemmCell] at h
  | prodCnt _ _ _ _ =>
    intro k m ha _
    simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    rcases ha with ⟨rfl, _, rfl⟩; exact ⟨rfl, .gpu, .acqRel, rfl⟩
  | prodPub _ _ _ _ =>
    intro _ _ ha _
    simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    simp [cntCell, gemmDoneCell] at ha
  | prodReset r' ch' k' hdone =>
    intro _ _ ha _
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_singleton_iff] at ha
    have hcell := ha.2.2
    simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hcell
    have hr : r = r' := Fin.ext hcell.1
    have hch : ch = ch' := Fin.ext hcell.2.2
    subst hr; subst hch
    exact False.elim (hnotReset k' hdone rfl)
  | consGemmWait _ _ _ _ =>
    intro _ _ ha _
    simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    simp [cntCell, gemmDoneCell] at ha
  | consLocalRed _ _ _ _ =>
    intro k _ ha hw
    cases k <;> simp [AccessKind.writes, cntCell, reduceCell] at ha hw
  | consPreArr _ _ _ _ => intro _ _ ha _; simp at ha
  | consPreWait _ _ _ _ => intro _ _ ha _; simp at ha
  | consPub _ _ _ =>
    intro _ _ ha _
    simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    simp [cntCell, topkDoneCell] at ha
  | consPoll _ _ _ _ =>
    intro _ _ ha _
    simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    simp [cntCell, topkDoneCell] at ha
  | consPostArr _ _ _ _ => intro _ _ ha _; simp at ha
  | consPostWait _ _ _ _ => intro _ _ ha _; simp at ha
  | consAR _ _ _ _ =>
    intro k _ ha hw
    cases k <;> simp [AccessKind.writes, cntCell, outCell] at ha hw

private theorem hb_prodCnt_to_lastCnt {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k₁ k₂ : Fin g.K} {q : Addr}
    (h1 : (gh.pSt r ch k₁).passedCnt = true) (h2 : (gh.pSt r ch k₂).isLast = true)
    (hne : k₁ ≠ k₂) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdCnt r ch k₁) (gh.iProdCnt r ch k₂) := by
  have hlt := hi.ltCntToLastCnt r ch k₁ k₂ h1 h2 hne
  have ha1 := (hi.atProdCnt r ch k₁ h1).2
  have h2cnt : (gh.pSt r ch k₂).passedCnt = true := by
    cases h : gh.pSt r ch k₂ <;> simp [h, ProdStage.isLast, ProdStage.passedCnt] at h2 ⊢
  have ha2 := (hi.atProdCnt r ch k₂ h2cnt).2
  have hrf : ReadsFrom s.history (gh.iProdCnt r ch k₁) (gh.iProdCnt r ch k₂)
      (.word (cntCell r.val ch.val)) := by
    refine ⟨hlt, fun m occ _ hm2 hget => ?_, by simp [Counter.IsBarrier]⟩
    refine prodCnt_extendsRelease (hi.histClass m occ hget) fun k' hdone heq => ?_
    have hk' : k' = k₂ := hi.prodUniqueLast r ch k' k₂ (by simp [hdone, ProdStage.isLast]) h2
    subst hk'
    have hlt1 := hi.ltLastCntToPub r ch k' (by simp [hdone, ProdStage.passedPub])
    have hlt2 := hi.ltPubToReset r ch k' hdone
    omega
  have hsync : SyncEdge reach q
      (prod g r ch k₁, (prodCounterEmit true g r ch k₁).event)
      (prod g r ch k₂, (prodCounterEmit true g r ch k₂).event) := by
    refine ⟨.word (cntCell r.val ch.val), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom (l := repMultiRankLaunch g inp reach w) hsync
    (by simp [ha1, Occurrence.event?, prodCounterEmit])
    (by simp [ha2, Occurrence.event?, prodCounterEmit])
    rfl hrf

private theorem hb_prodPub_to_consGemmWait {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K} {p : Fin g.P} {q : Addr}
    (hk : (gh.pSt r ch k).passedPub = true) (hp : (gh.cSt r p).passedGemmWait ch) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdPub r ch) (gh.iConsGemmWait r p ch) := by
  have hlt := (hi.gemmWaitNeedsPub r p ch hp).2
  have ha1 := (hi.atProdPub r ch k hk).2
  have ha2 := (hi.atConsGemmWait r p ch hp).2
  have hrf : ReadsFrom s.history (gh.iProdPub r ch) (gh.iConsGemmWait r p ch)
      (.word (gemmDoneCell r.val ch.val)) := by
    refine ⟨hlt, fun m occ _ _ hget => ?_, by simp [Counter.IsBarrier]⟩
    cases hi.histClass m occ hget with
    | emptySeg _ _ => intro _ _ ha _; simp at ha
    | prodStore _ _ _ _ =>
      intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
        Set.mem_setOf_eq] at ha
      obtain ⟨_, _, _, h⟩ := ha; simp [gemmDoneCell, gemmCell] at h
    | prodCnt _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodCounterEmit, Event.accesses, gemmDoneCell, cntCell] at ha
    | prodPub _ _ _ _ =>
      intro k' m' ha _
      simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, rfl⟩; exact ⟨rfl, .sys, .release, rfl⟩
    | prodReset _ _ _ _ =>
      intro _ _ ha _; simp [gemmDoneCell, cntCell] at ha
    | consGemmWait _ _ _ _ =>
      intro k' _ ha hw
      simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hw
    | consLocalRed _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, gemmDoneCell, reduceCell] at ha hw
    | consPreArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPreWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consPub _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consPublishEmit, Event.accesses, gemmDoneCell, topkDoneCell] at ha
    | consPoll _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consPollEmit, Event.accesses, gemmDoneCell, topkDoneCell] at ha
    | consPostArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPostWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consAR _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, gemmDoneCell, outCell] at ha hw
  have hsync : SyncEdge reach q
      (prod g r ch k, (prodPublishEmit g r ch k).event)
      (cons g r p, (consGemmWaitEmit g r p ch).event) := by
    refine ⟨.word (gemmDoneCell r.val ch.val), .atomic .sys .release, .atomic .gpu .acquire,
      rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, cons, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom (l := repMultiRankLaunch g inp reach w) hsync
    (by simp [ha1, Occurrence.event?, prodPublishEmit])
    (by simp [ha2, Occurrence.event?, consGemmWaitEmit])
    rfl hrf

private theorem bump_in_hist_bar {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {j : Nat} {x : Occurrence} (hx : x ∈ s.history.take j)
    {ae : Agent × Event} (he : x.event? = some ae)
    {bump : Bump} (hb : ae.2.bump? = some bump) (hc : bump.counter = gridBar r) :
    ae.1 ∈ rankRoster g r ∧ ae.2 = .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ := by
  have hx_mem : x ∈ s.history := List.mem_of_mem_take hx
  obtain ⟨m, hm, hget⟩ := List.getElem_of_mem hx_mem
  have hget' : s.history[m]? = some x := by simp [List.getElem?_eq_getElem hm, hget]
  cases hi.histClass m x hget' with
  | emptySeg _ _ | prodStore _ _ _ _ | prodReset _ _ _ _ | consLocalRed _ _ _ _ | consAR _ _ _ _ =>
    simp [Occurrence.event?] at he
  | prodCnt _ _ _ _ =>
    simp [Occurrence.event?, prodCounterEmit] at he; subst he; simp [Event.bump?] at hb
  | prodPub _ _ _ _ =>
    simp [Occurrence.event?, prodPublishEmit] at he; subst he; simp [Event.bump?] at hb
  | consGemmWait _ _ _ _ =>
    simp [Occurrence.event?, consGemmWaitEmit] at he; subst he; simp [Event.bump?] at hb
  | consPreArr r' p' _ _ | consPostArr r' p' _ _ =>
    simp [Occurrence.event?, consBarArriveEmit] at he; subst he
    simp [Event.bump?] at hb; subst hb
    have hr : r' = r := gridBar_inj hc
    subst r'
    exact ⟨cons_mem_rankRoster g r p', rfl⟩
  | consPreWait _ _ _ _ | consPostWait _ _ _ _ =>
    simp [Occurrence.event?, consBarWaitEmit] at he; subst he; simp [Event.bump?] at hb
  | consPub _ _ _ =>
    simp [Occurrence.event?, consPublishEmit] at he; subst he; simp [Event.bump?] at hb
  | consPoll _ _ _ _ =>
    simp [Occurrence.event?, consPollEmit] at he; subst he; simp [Event.bump?] at hb

private theorem hb_round_pre {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {p₁ p₂ : Fin g.P} {ch : Fin g.C} {q : Addr}
    (hpw : (gh.cSt r p₂).passedPreWait ch) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPreArr r p₁ ch) (gh.iConsPreWait r p₂ ch) := by
  have hall := hi.preWaitNeedsAllPreArr r p₂ ch hpw
  have hpa₁ := (hall p₁).1
  have hlt := (hall p₁).2
  have ha1 := hi.atConsPreArr r p₁ ch hpa₁
  have ha2 := hi.atConsPreWait r p₂ ch hpw
  have hround : RoundEdge (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPreArr r p₁ ch) (gh.iConsPreWait r p₂ ch) := by
    refine ⟨gridBar r, cons g r p₁, cons g r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
      rankRoster g r, 2 * ch.val + 1, trivial, ?_, rankRoster_nodup g r,
      cons_mem_rankRoster g r p₁, cons_mem_rankRoster g r p₂, rfl, by omega, hlt, ?_, ?_, ?_, ?_, ?_⟩
    · simp [repMultiRankLaunch, multiRankLaunch, gridRoster, gridBar]
    · simp [ha1.2.1, Occurrence.event?, consBarArriveEmit]
    · simp [ha2.2, Occurrence.event?, consBarWaitEmit, rankRoster_length]
    · intro x hx ae he bump hb hc
      exact bump_in_hist_bar hi hx he hb hc
    · refine ⟨ha1.2.2, fun who hwho => ?_⟩
      simp only [rankRoster, List.mem_map, List.mem_finRange, true_and] at hwho
      obtain ⟨p', rfl⟩ := hwho
      have hp' := hall p'
      have ha' := hi.atConsPreArr r p' ch hp'.1
      have hle : gh.iConsPreArr r p' ch + 1 ≤ gh.iConsPreWait r p₂ ch := Nat.succ_le_of_lt hp'.2
      have hmono := barArrivalsIn_mono (h := s.history) hle r (cons g r p')
      rw [ha'.2.2] at hmono
      exact hmono
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cons, Agent.rankOf]
  exact .single ⟨_, _, ha1.2.1, ha2.2, hlt, Or.inr (Or.inl hround)⟩

private theorem hb_round_post {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {p₁ p₂ : Fin g.P} {ch : Fin g.C} {q : Addr}
    (hpw : (gh.cSt r p₂).passedPostWait ch) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPostArr r p₁ ch) (gh.iConsPostWait r p₂ ch) := by
  have hall := hi.postWaitNeedsAllPostArr r p₂ ch hpw
  have hpa₁ := (hall p₁).1
  have hlt := (hall p₁).2
  have ha1 := hi.atConsPostArr r p₁ ch hpa₁
  have ha2 := hi.atConsPostWait r p₂ ch hpw
  have hround : RoundEdge (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPostArr r p₁ ch) (gh.iConsPostWait r p₂ ch) := by
    refine ⟨gridBar r, cons g r p₁, cons g r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
      rankRoster g r, 2 * ch.val + 2, trivial, ?_, rankRoster_nodup g r,
      cons_mem_rankRoster g r p₁, cons_mem_rankRoster g r p₂, rfl, by omega, hlt, ?_, ?_, ?_, ?_, ?_⟩
    · simp [repMultiRankLaunch, multiRankLaunch, gridRoster, gridBar]
    · simp [ha1.2.1, Occurrence.event?, consBarArriveEmit]
    · simp [ha2.2, Occurrence.event?, consBarWaitEmit, rankRoster_length]
    · intro x hx ae he bump hb hc
      exact bump_in_hist_bar hi hx he hb hc
    · refine ⟨ha1.2.2, fun who hwho => ?_⟩
      simp only [rankRoster, List.mem_map, List.mem_finRange, true_and] at hwho
      obtain ⟨p', rfl⟩ := hwho
      have hp' := hall p'
      have ha' := hi.atConsPostArr r p' ch hp'.1
      have hle : gh.iConsPostArr r p' ch + 1 ≤ gh.iConsPostWait r p₂ ch := Nat.succ_le_of_lt hp'.2
      have hmono := barArrivalsIn_mono (h := s.history) hle r (cons g r p')
      rw [ha'.2.2] at hmono
      exact hmono
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cons, Agent.rankOf]
  exact .single ⟨_, _, ha1.2.1, ha2.2, hlt, Or.inr (Or.inl hround)⟩

private theorem hb_consPub_to_consPoll {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r peer : Fin g.R} {ch : Fin g.C} {q : Addr}
    (hpoll : (gh.cSt r (pZero g)).passedPoll ch peer) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPub peer ch) (gh.iConsPoll r ch peer) := by
  obtain ⟨hpub, hlt⟩ := hi.pollNeedsPeerPub r ch peer hpoll
  have ha1 := (hi.atConsPub peer ch hpub).2
  have ha2 := (hi.atConsPoll r ch peer hpoll).2
  have hrf : ReadsFrom s.history (gh.iConsPub peer ch) (gh.iConsPoll r ch peer)
      (.word (topkDoneCell peer.val ch.val)) := by
    refine ⟨hlt, fun m occ hm1 _ hget => ?_, by simp [Counter.IsBarrier]⟩
    cases hi.histClass m occ hget with
    | emptySeg _ _ => intro _ _ ha _; simp at ha
    | prodStore _ _ _ _ =>
      intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
        Set.mem_setOf_eq] at ha
      obtain ⟨_, _, _, h⟩ := ha; simp [topkDoneCell, gemmCell] at h
    | prodCnt _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodCounterEmit, Event.accesses, topkDoneCell, cntCell] at ha
    | prodPub _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodPublishEmit, Event.accesses, topkDoneCell, gemmDoneCell] at ha
    | prodReset _ _ _ _ =>
      intro _ _ ha _; simp [topkDoneCell, cntCell] at ha
    | consGemmWait _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consGemmWaitEmit, Event.accesses, topkDoneCell, gemmDoneCell] at ha
    | consLocalRed _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, topkDoneCell, reduceCell] at ha hw
    | consPreArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPreWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consPub r' ch' _ =>
      intro k' m' ha _
      simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq, topkDoneCell, Addr.mk.injEq, Space.global.injEq] at ha
      have hr' : r' = peer := Fin.ext ha.2.1.1.symm
      have hch' : ch' = ch := Fin.ext ha.2.1.2.2.symm
      subst hr'; subst hch'; omega
    | consPoll _ _ _ _ =>
      intro k' _ ha hw
      simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hw
    | consPostArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPostWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consAR _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, topkDoneCell, outCell] at ha hw
  have hsync : SyncEdge reach q
      (cons g peer (pZero g), (consPublishEmit g peer ch).event)
      (cons g r (pZero g), (consPollEmit g r ch peer).event) := by
    refine ⟨.word (topkDoneCell peer.val ch.val), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom (l := repMultiRankLaunch g inp reach w) hsync
    (by simp [ha1, Occurrence.event?, consPublishEmit])
    (by simp [ha2, Occurrence.event?, consPollEmit])
    rfl hrf

/-- Composite HB chain: every producer's `grouped_gemm_out` store happens before every consumer's
local reduction on the same `(rank, chunk)`. -/
private theorem hb_prodStore_to_consLocalRed {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K} {p : Fin g.P} {q : Addr}
    (hlr : (gh.cSt r p).passedLocalRed ch) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdStore r ch k) (gh.iConsLocalRed r p ch) := by
  have hgw : (gh.cSt r p).passedGemmWait ch := by
    unfold ConsStage.passedGemmWait ConsStage.passedLocalRed at *; omega
  obtain ⟨⟨k_last, hpub⟩, _⟩ := hi.gemmWaitNeedsPub r p ch hgw
  have hlast : (gh.pSt r ch k_last).isLast = true := by
    cases h : gh.pSt r ch k_last <;> simp [h, ProdStage.passedPub, ProdStage.isLast] at hpub ⊢
  have hk_cnt : (gh.pSt r ch k).passedCnt = true := hi.prodLastAllArrived r ch k_last hlast k
  have hk_store : (gh.pSt r ch k).passedStore = true := by
    cases h : gh.pSt r ch k <;> simp [h, ProdStage.passedCnt, ProdStage.passedStore] at hk_cnt ⊢
  have hkl_cnt : (gh.pSt r ch k_last).passedCnt = true := hi.prodLastAllArrived r ch k_last hlast k_last
  have h1 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdStore r ch k) (gh.iProdCnt r ch k) :=
    hb_po (hi.ltStoreToCnt r ch k hk_cnt) (hi.atProdStore r ch k hk_store).2
      (hi.atProdCnt r ch k hk_cnt).2 rfl rfl
  have h2 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdCnt r ch k_last) (gh.iProdPub r ch) :=
    hb_po (hi.ltLastCntToPub r ch k_last hpub) (hi.atProdCnt r ch k_last hkl_cnt).2
      (hi.atProdPub r ch k_last hpub).2 rfl rfl
  have h3 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdPub r ch) (gh.iConsGemmWait r p ch) :=
    hb_prodPub_to_consGemmWait hi hpub hgw
  have h4 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsGemmWait r p ch) (gh.iConsLocalRed r p ch) :=
    hb_po (hi.ltGemmWaitToLocalRed r p ch hlr) (hi.atConsGemmWait r p ch hgw).2
      (hi.atConsLocalRed r p ch hlr).2 rfl rfl
  by_cases hkeq : k = k_last
  · subst hkeq; exact h1.trans (h2.trans (h3.trans h4))
  · exact h1.trans ((hb_prodCnt_to_lastCnt hi hk_cnt hlast hkeq).trans (h2.trans (h3.trans h4)))

/-- Composite HB chain: every producer's atomic counter bump happens before the last producer's
plain counter reset (`D5:401`) on the same `(rank, chunk)`. -/
private theorem hb_prodCnt_to_prodReset {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k₁ k₂ : Fin g.K} {q : Addr}
    (h1 : (gh.pSt r ch k₁).passedCnt = true) (h2 : gh.pSt r ch k₂ = .doneLast) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdCnt r ch k₁) (gh.iProdReset r ch) := by
  have hlast : (gh.pSt r ch k₂).isLast = true := by simp [h2, ProdStage.isLast]
  have hpub : (gh.pSt r ch k₂).passedPub = true := by simp [h2, ProdStage.passedPub]
  have h2cnt : (gh.pSt r ch k₂).passedCnt = true := by simp [h2, ProdStage.passedCnt]
  have ha : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdCnt r ch k₂) (gh.iProdPub r ch) :=
    hb_po (hi.ltLastCntToPub r ch k₂ hpub) (hi.atProdCnt r ch k₂ h2cnt).2
      (hi.atProdPub r ch k₂ hpub).2 rfl rfl
  have hb : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iProdPub r ch) (gh.iProdReset r ch) :=
    hb_po (hi.ltPubToReset r ch k₂ h2) (hi.atProdPub r ch k₂ hpub).2
      (hi.atProdReset r ch k₂ h2).2 rfl rfl
  by_cases hkeq : k₁ = k₂
  · subst hkeq; exact ha.trans hb
  · exact (hb_prodCnt_to_lastCnt hi h1 hlast hkeq).trans (ha.trans hb)

/-- Cross-rank composite HB chain across arbitrary `R ≥ 2` ranks:
`cons peer p`'s local reduction (`symm_reduce_buffer` write) happens before `cons r p`'s
allreduce (`symm_reduce_buffer` read) for EVERY `peer, r : Fin g.R`, `p : Fin g.P`, `ch : Fin g.C`. -/
private theorem hb_consLocalRed_to_consAR {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {peer r : Fin g.R} {p : Fin g.P} {ch : Fin g.C} {q : Addr}
    (har : (gh.cSt r p).passedAR ch) :
    HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsLocalRed peer p ch) (gh.iConsAR r p ch) := by
  have hpow : (gh.cSt r p).passedPostWait ch := by
    unfold ConsStage.passedPostWait ConsStage.passedAR at *
    have hmul : (ch.val + 1) * chunkStride g = ch.val * chunkStride g + (12 + 2 * g.R) := by
      rw [Nat.add_mul, Nat.one_mul, chunkStride]
    omega
  have hpoa0 : (gh.cSt r (pZero g)).passedPostArr ch :=
    (hi.postWaitNeedsAllPostArr r p ch hpow (pZero g)).1
  have hpoll : (gh.cSt r (pZero g)).passedPoll ch peer :=
    (hi.ltPollToPostArr r ch hpoa0 peer).1
  have hpub : (gh.cSt peer (pZero g)).passedPub ch :=
    (hi.pollNeedsPeerPub r ch peer hpoll).1
  have hprw0 : (gh.cSt peer (pZero g)).passedPreWait ch := by
    unfold ConsStage.passedPreWait ConsStage.passedPub at *; omega
  have hpra : (gh.cSt peer p).passedPreArr ch :=
    (hi.preWaitNeedsAllPreArr peer (pZero g) ch hprw0 p).1
  have hlr : (gh.cSt peer p).passedLocalRed ch := by
    unfold ConsStage.passedLocalRed ConsStage.passedPreArr at *; omega
  have e1 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsLocalRed peer p ch) (gh.iConsPreArr peer p ch) :=
    hb_po (hi.ltLocalRedToPreArr peer p ch hpra) (hi.atConsLocalRed peer p ch hlr).2
      (hi.atConsPreArr peer p ch hpra).2.1 rfl rfl
  have e2 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPreArr peer p ch) (gh.iConsPreWait peer (pZero g) ch) :=
    hb_round_pre hi hprw0
  have e3 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPreWait peer (pZero g) ch) (gh.iConsPub peer ch) :=
    hb_po (hi.ltPreWaitToPub peer ch hpub) (hi.atConsPreWait peer (pZero g) ch hprw0).2
      (hi.atConsPub peer ch hpub).2 rfl rfl
  have e4 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPub peer ch) (gh.iConsPoll r ch peer) :=
    hb_consPub_to_consPoll hi hpoll
  have e5 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPoll r ch peer) (gh.iConsPostArr r (pZero g) ch) :=
    hb_po (hi.ltPollToPostArr r ch hpoa0 peer).2 (hi.atConsPoll r ch peer hpoll).2
      (hi.atConsPostArr r (pZero g) ch hpoa0).2.1 rfl rfl
  have e6 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPostArr r (pZero g) ch) (gh.iConsPostWait r p ch) :=
    hb_round_post hi hpow
  have e7 : HB (repMultiRankLaunch g inp reach w) s.history q
      (gh.iConsPostWait r p ch) (gh.iConsAR r p ch) :=
    hb_po (hi.ltPostWaitToAR r p ch har) (hi.atConsPostWait r p ch hpow).2
      (hi.atConsAR r p ch har).2 rfl rfl
  exact e1.trans (e2.trans (e3.trans (e4.trans (e5.trans (e6.trans e7)))))

/-- Tag for the 6 memory regions accessed by the multi-rank D5 launch. -/
private inductive AccTag where
  | gemm | cnt | gemmDone | reduce | topkDone | out

private def addrTag (q : Addr) : AccTag :=
  if q.region = "grouped_gemm_out" then .gemm
  else if q.region = "gemm_counter" then .cnt
  else if q.region = "gemm_done_flag" then .gemmDone
  else if q.region = "symm_reduce_buffer" then .reduce
  else if q.region = "topk_done_ptr" then .topkDone
  else .out

/-- Region-indexed classification of any single memory access in a reachable history. -/
private inductive AccKind (g : Geo) (gh : Ghost g) (i : Nat) (occ : Occurrence)
    (q : Addr) (k : AccessKind) (m : Mode) : AccTag → Prop where
  | gemmWrite (r : Fin g.R) (t : Fin g.T) (kk : Fin g.K) (ch : Fin g.C) (p : Fin g.P)
      (hq : q = gemmCell g r.val t.val kk.val ch.val p.val)
      (hi_eq : i = gh.iProdStore r ch kk) (hst : (gh.pSt r ch kk).passedStore = true) :
      AccKind g gh i occ q k m .gemm
  | gemmRead (r : Fin g.R) (t : Fin g.T) (kk : Fin g.K) (ch : Fin g.C) (p : Fin g.P)
      (hq : q = gemmCell g r.val t.val kk.val ch.val p.val) (hk : k = .load)
      (hi_eq : i = gh.iConsLocalRed r p ch) (hst : (gh.cSt r p).passedLocalRed ch) :
      AccKind g gh i occ q k m .gemm
  | cntAtomic (r : Fin g.R) (ch : Fin g.C) (kk : Fin g.K)
      (hq : q = cntCell r.val ch.val) (ho : occ.owner = prod g r ch kk)
      (hm : m = .atomic .gpu .acqRel)
      (hi_eq : i = gh.iProdCnt r ch kk) (hst : (gh.pSt r ch kk).passedCnt = true) :
      AccKind g gh i occ q k m .cnt
  | cntReset (r : Fin g.R) (ch : Fin g.C) (kk : Fin g.K)
      (hq : q = cntCell r.val ch.val)
      (hi_eq : i = gh.iProdReset r ch) (hst : gh.pSt r ch kk = .doneLast) :
      AccKind g gh i occ q k m .cnt
  | gemmDone (r : Fin g.R) (ch : Fin g.C)
      (hq : q = gemmDoneCell r.val ch.val) (hr : occ.owner.rankOf = r.val)
      (hm : m = .atomic .sys .release ∨ m = .atomic .gpu .acquire) :
      AccKind g gh i occ q k m .gemmDone
  | reduceWrite (r : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P)
      (hq : q = reduceCell g r.val t.val ch.val p.val)
      (hi_eq : i = gh.iConsLocalRed r p ch) (hst : (gh.cSt r p).passedLocalRed ch) :
      AccKind g gh i occ q k m .reduce
  | reduceRead (r peer : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P)
      (hq : q = reduceCell g peer.val t.val ch.val p.val) (hk : k = .load)
      (hi_eq : i = gh.iConsAR r p ch) (hst : (gh.cSt r p).passedAR ch) :
      AccKind g gh i occ q k m .reduce
  | topkDone (r : Fin g.R) (ch : Fin g.C)
      (hq : q = topkDoneCell r.val ch.val)
      (hm : m = .atomic .sys .release ∨ m = .atomic .sys .acquire) :
      AccKind g gh i occ q k m .topkDone
  | outWrite (r : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P)
      (hq : q = outCell g r.val t.val ch.val p.val)
      (hi_eq : i = gh.iConsAR r p ch) (hst : (gh.cSt r p).passedAR ch) :
      AccKind g gh i occ q k m .out

private theorem classify_access {g : Geo} {gh : Ghost g} {i : Nat} {occ : Occurrence}
    {q : Addr} {k : AccessKind} {m : Mode}
    (hc : OccClass g gh i occ) (hacc : occ.access q k m) :
    AccKind g gh i occ q k m (addrTag q) := by
  cases hc with
  | emptySeg _ _ => simp at hacc
  | prodStore r ch kk hst =>
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_setOf_eq] at hacc
    obtain ⟨_, _, t, p, rfl⟩ := hacc
    exact .gemmWrite r t kk ch p rfl rfl hst
  | prodCnt r ch kk hst =>
    simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .cntAtomic r ch kk rfl (by simp [Occurrence.owner, prodCounterEmit]) rfl rfl hst
  | prodPub r ch kk _ =>
    simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .gemmDone r ch rfl (by simp [Occurrence.owner, prodPublishEmit, prod, Agent.rankOf])
      (Or.inl rfl)
  | prodReset r ch kk hst =>
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_singleton_iff] at hacc
    obtain ⟨_, _, rfl⟩ := hacc
    exact .cntReset r ch kk rfl rfl hst
  | consGemmWait r p ch _ =>
    simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .gemmDone r ch rfl (by simp [Occurrence.owner, consGemmWaitEmit, cons, Agent.rankOf])
      (Or.inr rfl)
  | consLocalRed r p ch hst =>
    simp only [seg_access_simp, Set.mem_setOf_eq] at hacc
    rcases hacc.2 with ⟨rfl, t, kk, rfl⟩ | ⟨_, t, rfl⟩
    · exact .gemmRead r t kk ch p rfl rfl rfl hst
    · exact .reduceWrite r t ch p rfl rfl hst
  | consPreArr _ _ _ _ => simp at hacc
  | consPreWait _ _ _ _ => simp at hacc
  | consPub r ch _ =>
    simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .topkDone r ch rfl (Or.inl rfl)
  | consPoll r ch peer _ =>
    simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .topkDone peer ch rfl (Or.inr rfl)
  | consPostArr _ _ _ _ => simp at hacc
  | consPostWait _ _ _ _ => simp at hacc
  | consAR r p ch hst =>
    simp only [seg_access_simp, Set.mem_setOf_eq] at hacc
    rcases hacc.2 with ⟨rfl, peer, t, rfl⟩ | ⟨_, t, rfl⟩
    · exact .reduceRead r peer t ch p rfl rfl rfl hst
    · exact .outWrite r t ch p rfl rfl hst

/-- Zero-`CountingEdge` all-schedules `DRF` for arbitrary `g : Geo` (`R ≥ 2` ranks, `C ≥ 1`
chunks, `T ≥ 1` tokens, `K ≥ 1` producer tiles, `P ≥ 1` consumer CTAs per rank). -/
theorem multiRank_drf (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    DRF (repMultiRankLaunch g inp reach w) init := by
  intro sched final hrun htax
  obtain ⟨gh, hi⟩ := multiRankInv_run hclr hrun
  obtain ⟨i, j, x, y, q, k₁, k₂, m₁, m₂, hlt, hx, hy, hacc1, hacc2, hwr, hnotAt, hnotHB⟩ := htax
  have ha1 := classify_access (hi.histClass i x hx) hacc1
  have ha2 := classify_access (hi.histClass j y hy) hacc2
  generalize htag : addrTag q = tag at ha1 ha2
  cases ha1 with
  | gemmWrite r₁ t₁ kk₁ ch₁ p₁ hq₁ hi₁ _ =>
    cases ha2 with
    | gemmWrite r₂ t₂ kk₂ ch₂ p₂ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
      subst hr; subst hk; subst hch; omega
    | gemmRead r₂ t₂ kk₂ ch₂ p₂ hq₂ _ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
      subst hr; subst hk; subst hch; subst hi₁; subst hi₂
      exact hnotHB (hb_prodStore_to_consLocalRed hi hst₂)
  | gemmRead r₁ t₁ kk₁ ch₁ p₁ hq₁ hk₁ hi₁ hst₁ =>
    cases ha2 with
    | gemmWrite r₂ t₂ kk₂ ch₂ p₂ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
      subst hr; subst hk; subst hch; subst hi₁; subst hi₂
      have hji := (hb_prodStore_to_consLocalRed (k := kk₁) (q := q) hi hst₁).lt
      omega
    | gemmRead _ _ _ _ _ _ hk₂ _ _ =>
      subst hk₁; subst hk₂; simp [AccessKind.writes] at hwr
  | cntAtomic r₁ ch₁ kk₁ hq₁ ho₁ hm₁ hi₁ hst₁ =>
    cases ha2 with
    | cntAtomic r₂ ch₂ kk₂ hq₂ ho₂ hm₂ _ _ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; subst hr
      exact hnotAt (by rw [ho₁, ho₂, hm₁, hm₂]; simp [Mode.AtomicFor, Scope.covers, prod, Agent.rankOf])
    | cntReset r₂ ch₂ kk₂ hq₂ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; have hch : ch₁ = ch₂ := Fin.ext hq₂.2.2
      subst hr; subst hch; subst hi₁; subst hi₂
      exact hnotHB (hb_prodCnt_to_prodReset hi hst₁ hst₂)
  | cntReset r₁ ch₁ kk₁ hq₁ hi₁ hst₁ =>
    cases ha2 with
    | cntAtomic r₂ ch₂ kk₂ hq₂ _ _ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; have hch : ch₁ = ch₂ := Fin.ext hq₂.2.2
      subst hr; subst hch; subst hi₁; subst hi₂
      have hji := (hb_prodCnt_to_prodReset (q := q) hi hst₂ hst₁).lt
      omega
    | cntReset r₂ ch₂ _ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; have hch : ch₁ = ch₂ := Fin.ext hq₂.2.2
      subst hr; subst hch; omega
  | gemmDone r₁ ch₁ hq₁ hr₁ hm₁ =>
    cases ha2 with
    | gemmDone r₂ ch₂ hq₂ hr₂ hm₂ =>
      rw [hq₁] at hq₂; simp only [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; subst hr
      exact hnotAt (by
        rcases hm₁ with rfl | rfl <;> rcases hm₂ with rfl | rfl <;>
          simp [Mode.AtomicFor, Scope.covers, hr₁, hr₂])
  | reduceWrite r₁ t₁ ch₁ p₁ hq₁ hi₁ _ =>
    cases ha2 with
    | reduceWrite r₂ t₂ ch₂ p₂ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hch, hp⟩ := tokColOff_inj hq₂.2.2
      subst hr; subst hch; subst hp; omega
    | reduceRead r₂ peer₂ t₂ ch₂ p₂ hq₂ _ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = peer₂ := Fin.ext hq₂.1
      obtain ⟨_, hch, hp⟩ := tokColOff_inj hq₂.2.2
      subst hr; subst hch; subst hp; subst hi₁; subst hi₂
      exact hnotHB (hb_consLocalRed_to_consAR hi hst₂)
  | reduceRead r₁ peer₁ t₁ ch₁ p₁ hq₁ hk₁ hi₁ hst₁ =>
    cases ha2 with
    | reduceWrite r₂ t₂ ch₂ p₂ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : peer₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hch, hp⟩ := tokColOff_inj hq₂.2.2
      subst hr; subst hch; subst hp; subst hi₁; subst hi₂
      have hji := (hb_consLocalRed_to_consAR (peer := peer₁) (q := q) hi hst₁).lt
      omega
    | reduceRead _ _ _ _ _ _ hk₂ _ _ =>
      subst hk₁; subst hk₂; simp [AccessKind.writes] at hwr
  | topkDone r₁ ch₁ hq₁ hm₁ =>
    cases ha2 with
    | topkDone _ _ _ hm₂ =>
      exact hnotAt (by
        rcases hm₁ with rfl | rfl <;> rcases hm₂ with rfl | rfl <;>
          simp [Mode.AtomicFor, Scope.covers])
  | outWrite r₁ t₁ ch₁ p₁ hq₁ hi₁ _ =>
    cases ha2 with
    | outWrite r₂ t₂ ch₂ p₂ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [outCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hch, hp⟩ := tokColOff_inj hq₂.2.2
      subst hr; subst hch; subst hp; omega

/-! #### `InFlight` absence, step-enabling helpers, `¬ Fault`, and `Safe` -/

private theorem no_inFlight_of_inv {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s) (q : Addr) :
    ¬ InFlight s.trace q := by
  rintro ⟨t, hpos, _⟩
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    simp only [Machine.trace, List.mem_filterMap] at hae
    obtain ⟨occ, hmem, hev⟩ := hae
    obtain ⟨i, hi_lt, hget⟩ := List.getElem_of_mem hmem
    have hget' : s.history[i]? = some occ := by simp [List.getElem?_eq_getElem hi_lt, hget]
    cases hi.histClass i occ hget' <;>
      simp [Occurrence.event?, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
        consBarArriveEmit, consBarWaitEmit, consPublishEmit, consPollEmit] at hev
    all_goals (subst hev; simp)
  unfold Transfer.pending at hpos
  simp [hzero] at hpos

private theorem not_pendingFence_of_inv {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s) (e : Emission) :
    ¬ PendingFence s.toMachine e := by
  rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [hi.pendingNil] at hm

private theorem accessible_local_global (r : Nat) (pid : List Nat) (reg : RegionName) (off : Nat) :
    AccessibleAt isSymm (.cta ⟨r, pid⟩) ⟨.global r, reg, off⟩ := by
  simp [AccessibleAt, Accessible, Agent.rankOf]

private theorem accessible_symm_global (a : Agent) (r : Nat) (reg : RegionName) (off : Nat)
    (hs : isSymm reg = true) :
    AccessibleAt isSymm a ⟨.global r, reg, off⟩ := by
  simp [AccessibleAt, Accessible, hs]

private theorem mk_seg_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {a : Agent} {pc : PC g}
    (hpc : s.pc a = some (.ready pc))
    (hown : (((repMultiRankLaunch g inp reach w).program a).segment pc).agent = a)
    (hacc : ∀ q, q ∈ (((repMultiRankLaunch g inp reach w).program a).segment pc).reads s.mem ∪
                     (((repMultiRankLaunch g inp reach w).program a).segment pc).writes s.mem →
      AccessibleAt isSymm a q)
    (hrun : ∃ m', (((repMultiRankLaunch g inp reach w).program a).segment pc).run s.mem = some m') :
    ∃ next, step (repMultiRankLaunch g inp reach w) s (.agent a) next := by
  obtain ⟨m', hm'⟩ := hrun
  exact ⟨_, step.segment hpc rfl hown (fun q hq => ⟨hacc q hq, no_inFlight_of_inv hi q⟩) hm'⟩

private theorem mk_update_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {a : Agent} {p : Addr} {m : Mode} {f : MemCell → MemCell} {k : List (Option MemCell) → PC g}
    (hpc : s.pc a = some (.waiting ⟨a, .access .update p m, .update f⟩ [] k))
    (hacc : AccessibleAt isSymm a p) :
    ∃ next, step (repMultiRankLaunch g inp reach w) s (.agent a) next :=
  ⟨_, step.fire hpc
    (fun x hx => by simp at hx; subst hx; exact actor_within_self a)
    (FireGroup.cons
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact hacc)
      (fun _ q _ _ => no_inFlight_of_inv hi q)
      (not_pendingFence_of_inv hi _)
      (Fire.update a p m f)
      (FireGroup.nil _))⟩

private theorem mk_store_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {a : Agent} {p : Addr} {m : Mode} {v : MemCell} {k : List (Option MemCell) → PC g}
    (hpc : s.pc a = some (.waiting ⟨a, .access .store p m, .store v⟩ [] k))
    (hacc : AccessibleAt isSymm a p) :
    ∃ next, step (repMultiRankLaunch g inp reach w) s (.agent a) next :=
  ⟨_, step.fire hpc
    (fun x hx => by simp at hx; subst hx; exact actor_within_self a)
    (FireGroup.cons
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact hacc)
      (fun _ q _ _ => no_inFlight_of_inv hi q)
      (not_pendingFence_of_inv hi _)
      (Fire.store a p m v)
      (FireGroup.nil _))⟩

private theorem mk_bump_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {a : Agent} {b : Bump} {k : List (Option MemCell) → PC g} {old : Nat}
    (hpc : s.pc a = some (.waiting ⟨a, .bump b, .noValue⟩ [] k))
    (hacc : (Event.bump b).AccessibleBy isSymm a)
    (hcnt : b.op = .add → s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount b.counter = some old) :
    ∃ next, step (repMultiRankLaunch g inp reach w) s (.agent a) next :=
  ⟨_, step.fire hpc
    (fun x hx => by simp at hx; subst hx; exact actor_within_self a)
    (FireGroup.cons hacc (fun _ q _ _ => no_inFlight_of_inv hi q)
      (not_pendingFence_of_inv hi _) (Fire.bump a b old hcnt) (FireGroup.nil _))⟩

private theorem mk_wait_step_or_blocked {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat} {mode : Mode} {k : List (Option MemCell) → PC g}
    {old : Nat}
    (hpc : s.pc a = some (.waiting ⟨a, .wait c cmp n mode, .noValue⟩ [] k))
    (hacc : (Event.wait c cmp n mode).AccessibleBy isSymm a)
    (hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount c = some old) :
    (∃ next, step (repMultiRankLaunch g inp reach w) s (.agent a) next) ∨
    ((∀ x ∈ ([Emission.mk a (.wait c cmp n mode) .noValue] : List Emission), x.actor.within a) ∧
     BlockedGroup (repMultiRankLaunch g inp reach w) a s.toMachine [Emission.mk a (.wait c cmp n mode) .noValue]) := by
  by_cases hh : cmp.holds old n
  · left
    exact ⟨_, step.fire hpc
      (fun x hx => by simp at hx; rcases hx with rfl; exact actor_within_self a)
      (FireGroup.cons hacc (fun _ q _ _ => no_inFlight_of_inv hi q)
        (not_pendingFence_of_inv hi _) (Fire.wait a c cmp n mode old hcnt hh) (FireGroup.nil _))⟩
  · right
    refine ⟨fun x hx => by simp at hx; rcases hx with rfl; exact actor_within_self a,
      [], Emission.mk a (.wait c cmp n mode) .noValue, [], s.toMachine, [], rfl, FireGroup.nil _,
      hacc, fun _ q _ _ => no_inFlight_of_inv hi q,
      Or.inr ⟨c, cmp, n, mode, old, rfl, rfl, hcnt, hh⟩⟩

private theorem prod_step_exists {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K)
    (hnotDone : (gh.pSt r ch k).rem > 0) :
    ∃ next, step (repMultiRankLaunch g inp reach w) s (.agent (prod g r ch k)) next := by
  have hAt := hi.prodAt r ch k
  cases hst : gh.pSt r ch k with
  | storeReady =>
    rw [hst] at hAt
    refine mk_seg_step hi hAt (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, prodStoreSeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, prodStoreSeg])
    intro q hq
    simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, ↓reduceIte,
      prodStoreSeg, Set.empty_union, Set.mem_setOf_eq] at hq
    obtain ⟨t, p, rfl⟩ := hq
    exact accessible_local_global r.val [1, ch.val, k.val] "grouped_gemm_out" _
  | cntWait =>
    rw [hst] at hAt
    exact mk_update_step hi hAt (accessible_local_global r.val [1, ch.val, k.val] "gemm_counter" ch.val)
  | doneReady =>
    rw [hst] at hAt
    refine mk_seg_step hi hAt (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, emptySeg] at hq
  | pubReady =>
    rw [hst] at hAt
    refine mk_seg_step hi hAt (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, emptySeg] at hq
  | pubWait =>
    rw [hst] at hAt
    exact mk_update_step hi hAt (accessible_local_global r.val [1, ch.val, k.val] "gemm_done_flag" ch.val)
  | resetReady =>
    rw [hst] at hAt
    refine mk_seg_step hi hAt (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, prodResetSeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, prodResetSeg])
    intro q hq
    simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, ↓reduceIte,
      prodResetSeg, Set.empty_union, Set.mem_singleton_iff] at hq
    subst hq; exact accessible_local_global r.val [1, ch.val, k.val] "gemm_counter" ch.val
  | doneNonLast | doneLast => simp [hst, ProdStage.rem] at hnotDone

/-- Every consumer stage either has an enabled step or is a legal `BlockedGroup` wait. -/
private theorem cons_step_or_blocked {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s) (r : Fin g.R) (p : Fin g.P)
    {cur : Cursor (PC g)} (hcur : s.pc (cons g r p) = some cur) :
    (∃ next, step (repMultiRankLaunch g inp reach w) s (.agent (cons g r p)) next) ∨
    (match cur with
     | .ready _ => False
     | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within (cons g r p)) ∧
         BlockedGroup (repMultiRankLaunch g inp reach w) (cons g r p) s.toMachine (h :: t)) := by
  have hAt := hi.consAt r p
  rw [hcur] at hAt
  cases hst : gh.cSt r p with
  | initReady =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq
  | gemmWaitWait ch =>
    rw [hst] at hAt; cases Option.some.inj hAt
    have hgd := hi.gemmDoneVal r ch
    have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount
        (.word (gemmDoneCell r.val ch.val)) =
        some (if (∃ k', (gh.pSt r ch k').passedPub = true) then 1 else 0) := by
      simp [Machine.count?, hgd]; split_ifs <;> rfl
    exact mk_wait_step_or_blocked hi hcur
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
          exact accessible_local_global r.val [0, p.val] "gemm_done_flag" ch.val) hcnt
  | localRedReady ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
    intro q hq
    simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
      Set.mem_union, Set.mem_setOf_eq] at hq
    rcases hq with ⟨t, k, rfl⟩ | ⟨t, rfl⟩
    · exact accessible_local_global r.val [0, p.val] "grouped_gemm_out" _
    · exact accessible_local_global r.val [0, p.val] "symm_reduce_buffer" _
  | preArrWait ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r) =
        some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r)) := rfl
    exact mk_bump_step hi hcur
      (by intro _ q _ hm; simp [Event.accesses, gridBar, Bump.accesses] at hm)
      (fun _ => hcnt)
  | preWaitReady ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq
  | preWaitWait ch =>
    rw [hst] at hAt; cases Option.some.inj hAt
    have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r) =
        some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r)) := rfl
    exact mk_wait_step_or_blocked hi hcur
      (by intro _ q _ hm; simp [Event.accesses, gridBar] at hm) hcnt
  | pubReady ch =>
    left; rw [hst] at hAt; rcases hAt with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq
  | pubWait ch =>
    left; rw [hst] at hAt; rcases hAt with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
    exact mk_store_step hi hcur (accessible_symm_global _ r.val "topk_done_ptr" ch.val rfl)
  | pollReady ch peer =>
    left; rw [hst] at hAt; rcases hAt with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq
  | pollWait ch peer =>
    rw [hst] at hAt; rcases hAt with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
    have htd := hi.topkDoneVal peer ch
    have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount
        (.word (topkDoneCell peer.val ch.val)) =
        some (if (gh.cSt peer (pZero g)).passedPub ch then 1 else 0) := by
      simp [Machine.count?, htd]; split_ifs <;> rfl
    exact mk_wait_step_or_blocked hi hcur
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
          exact accessible_symm_global _ peer.val "topk_done_ptr" ch.val rfl) hcnt
  | postArrReady ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq
  | postArrWait ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r) =
        some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r)) := rfl
    exact mk_bump_step hi hcur
      (by intro _ q _ hm; simp [Event.accesses, gridBar, Bump.accesses] at hm)
      (fun _ => hcnt)
  | postWaitReady ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    intro q hq; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq
  | postWaitWait ch =>
    rw [hst] at hAt; cases Option.some.inj hAt
    have hcnt : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r) =
        some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r)) := rfl
    exact mk_wait_step_or_blocked hi hcur
      (by intro _ q _ hm; simp [Event.accesses, gridBar] at hm) hcnt
  | arReady ch =>
    left; rw [hst] at hAt; cases Option.some.inj hAt
    refine mk_seg_step hi hcur (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg]) ?_
      (by simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg])
    intro q hq
    simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg,
      Set.mem_union, Set.mem_setOf_eq] at hq
    rcases hq with ⟨peer, t, rfl⟩ | ⟨t, rfl⟩
    · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
    · exact accessible_local_global r.val [0, p.val] "symm_output_buffer" _
  | done => rw [hst] at hAt; simp [ConsAt] at hAt

/-- Absence of `Fault` on every reachable prefix for arbitrary `g : Geo`. -/
theorem multiRank_no_fault (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ∀ sched final, Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final →
      ¬ Fault (repMultiRankLaunch g inp reach w) final := by
  intro sched final hrun hflt
  obtain ⟨gh, hi⟩ := multiRankInv_run hclr hrun
  rcases hflt with ⟨a, cur, hpc, hno, hbad⟩ | ⟨o, ho, _⟩
  · cases hdec : decodeAgent g a with
    | none => simp [hi.otherNone a hdec] at hpc
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · have ha := (decodeAgent_eq_inl_iff g a r p).mp hdec; subst ha
        rcases cons_step_or_blocked hi r p hpc with hstep | hblk
        · exact hno hstep
        · cases cur with
          | ready _ => exact hblk
          | waiting _ _ _ => exact hbad hblk
      · have ha := (decodeAgent_eq_inr_iff g a r ch k).mp hdec; subst ha
        have hrem : (gh.pSt r ch k).rem > 0 := by
          have hAt := hi.prodAt r ch k; rw [hpc] at hAt
          cases hst : gh.pSt r ch k <;> simp [hst, ProdAt, ProdStage.rem] at hAt ⊢
        exact hno (prod_step_exists hi r ch k hrem)
  · simp [hi.pendingNil] at ho

/-- Full `Safe` judgment (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`) for arbitrary `g : Geo`. -/
theorem multiRank_safe (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    Safe (repMultiRankLaunch g inp reach w) init :=
  ⟨multiRank_sound g inp reach w, multiRank_drf g inp reach w hclr,
   multiRank_no_fault g inp reach w hclr⟩

/-! #### Progress from every reachable prefix (`CanCompleteFromEveryPrefix` & `Completes`) -/

private def prodRemSum {g : Geo} (pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage) : Nat :=
  ∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (pSt r ch k).rem

private def consRemSum {g : Geo} (cSt : Fin g.R → Fin g.P → ConsStage g) : Nat :=
  ∑ r : Fin g.R, ∑ p : Fin g.P, (1 + g.C * chunkStride g - (cSt r p).rank)

private def ghostMeasure {g : Geo} (gh : Ghost g) : Nat :=
  prodRemSum gh.pSt + consRemSum gh.cSt

private def prodRemOfCursor {g : Geo} : Option (Cursor (PC g)) → Nat
  | none => 0
  | some (.ready (.prodStore _)) => 5
  | some (.ready (.prodPublish _)) => 3
  | some (.ready (.prodReset _)) => 1
  | some (.ready .prodDone) => 1
  | some (.waiting e _ _) =>
    match e.event with
    | .access .update ⟨_, "gemm_counter", _⟩ _ => 4
    | .access .update ⟨_, "gemm_done_flag", _⟩ _ => 2
    | _ => 0
  | _ => 0

private theorem prodRemOfCursor_eq {g : Geo} {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    {cur : Option (Cursor (PC g))} {st : ProdStage}
    (h : ProdAt g r ch k cur st) :
    prodRemOfCursor cur = st.rem := by
  cases st <;> rw [h] <;> rfl

private def consStageOfCursor (g : Geo) : Option (Cursor (PC g)) → Option (ConsStage g)
  | none => some .done
  | some (.ready (.consGemmWait _)) => some .initReady
  | some (.ready (.consLocalReduce ch)) => some (.localRedReady ch)
  | some (.ready (.consPreWait ch)) => some (.preWaitReady ch)
  | some (.ready (.consPublish ch)) => some (.pubReady ch)
  | some (.ready (.consPoll ch peer)) => some (.pollReady ch peer)
  | some (.ready (.consPostArrive ch)) => some (.postArrReady ch)
  | some (.ready (.consPostWait ch)) => some (.postWaitReady ch)
  | some (.ready (.consAllReduce ch)) => some (.arReady ch)
  | some (.waiting e _ k) =>
    match e.event with
    | .wait (.word ⟨_, "gemm_done_flag", _⟩) _ _ _ =>
      match k [] with
      | .consLocalReduce ch => some (.gemmWaitWait ch)
      | _ => none
    | .bump _ =>
      match k [] with
      | .consPreWait ch => some (.preArrWait ch)
      | .consPostWait ch => some (.postArrWait ch)
      | _ => none
    | .wait (.rendezvous _) _ _ _ =>
      match k [] with
      | .consPublish ch => some (.preWaitWait ch)
      | .consPostArrive ch => some (.preWaitWait ch)
      | .consAllReduce ch => some (.postWaitWait ch)
      | _ => none
    | .access .store ⟨_, "topk_done_ptr", _⟩ _ =>
      match k [] with
      | .consPoll ch _ => some (.pubWait ch)
      | _ => none
    | .wait (.word ⟨.global peer, "topk_done_ptr", ch⟩) _ _ _ =>
      if hch : ch < g.C then
        if hp : peer < g.R then some (.pollWait ⟨ch, hch⟩ ⟨peer, hp⟩) else none
      else none
    | _ => none
  | _ => none

private theorem consStageOfCursor_eq {g : Geo} {r : Fin g.R} {p : Fin g.P}
    {cur : Option (Cursor (PC g))} {st : ConsStage g}
    (h : ConsAt g r p cur st) :
    consStageOfCursor g cur = some st := by
  cases st with
  | initReady | gemmWaitWait _ | localRedReady _ | preArrWait _ | preWaitReady _
  | postArrReady _ | postArrWait _ | postWaitReady _ | postWaitWait _ | arReady _ | done =>
    rw [h]; rfl
  | pubReady _ | pollReady _ _ =>
    rcases h with ⟨_, h⟩; rw [h]; rfl
  | preWaitWait ch =>
    rw [h]; simp only [consStageOfCursor, consBarWaitEmit, gridBar]
    by_cases hp : p = pZero g <;> simp [hp]
  | pubWait ch =>
    rcases h with ⟨_, h⟩; rw [h]; rfl
  | pollWait ch peer =>
    rcases h with ⟨_, h⟩; rw [h]
    simp [consStageOfCursor, consPollEmit, topkDoneCell, ch.isLt, peer.isLt]

private theorem consAt_inj {g : Geo} {r : Fin g.R} {p : Fin g.P}
    {cur : Option (Cursor (PC g))} {st₁ st₂ : ConsStage g}
    (h1 : ConsAt g r p cur st₁) (h2 : ConsAt g r p cur st₂) : st₁ = st₂ :=
  Option.some.inj ((consStageOfCursor_eq h1).symm.trans (consStageOfCursor_eq h2))

private theorem prodAt_rem_inj {g : Geo} {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    {cur : Option (Cursor (PC g))} {st₁ st₂ : ProdStage}
    (h1 : ProdAt g r ch k cur st₁) (h2 : ProdAt g r ch k cur st₂) : st₁.rem = st₂.rem :=
  (prodRemOfCursor_eq h1).symm.trans (prodRemOfCursor_eq h2)

/-- Stepping a single active producer strictly decreases `prodRemSum` and preserves `consRemSum`. -/
private theorem prod_step_measure {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K}
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent (prod g r₀ ch₀ k₀)) u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u ∧ ghostMeasure gh' < ghostMeasure gh := by
  obtain ⟨gh', hi'⟩ := multiRankInv_step hi hs
  have hpc_eq : ∀ a, a ≠ prod g r₀ ch₀ k₀ → u.pc a = s.pc a := by
    intro a hne; cases hs with
    | segment _ _ _ _ _ => exact Function.update_of_ne hne _ _
    | fire _ _ _ => exact Function.update_of_ne hne _ _
  have hcons_eq : ∀ r p, gh'.cSt r p = gh.cSt r p := by
    intro r p
    have hu := hi'.consAt r p; have hs0 := hi.consAt r p
    rw [hpc_eq (cons g r p) (prod_ne_cons r₀ ch₀ k₀ r p).symm] at hu
    exact consAt_inj hu hs0
  have hprod_other : ∀ r ch k, ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) → (gh'.pSt r ch k).rem = (gh.pSt r ch k).rem := by
    intro r ch k hne
    have hu := hi'.prodAt r ch k; have hs0 := hi.prodAt r ch k
    rw [hpc_eq (prod g r ch k) (fun heq => hne (prod_inj heq))] at hu
    exact prodAt_rem_inj hu hs0
  have hprod_dec : (gh'.pSt r₀ ch₀ k₀).rem < (gh.pSt r₀ ch₀ k₀).rem := by
    have hu := hi'.prodAt r₀ ch₀ k₀; have hs0 := hi.prodAt r₀ ch₀ k₀
    have hrem1 := prodRemOfCursor_eq hu
    have hrem0 := prodRemOfCursor_eq hs0
    rw [← hrem1, ← hrem0]
    cases hs with
    | segment atPC _ _ _ _ =>
      dsimp only at hs0 ⊢; rw [Function.update_self]; rw [atPC] at hs0 ⊢
      cases h2 : gh.pSt r₀ ch₀ k₀ <;> rw [h2] at hs0 <;> simp [ProdAt] at hs0
      all_goals (subst hs0; simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg,
        Next.cursor, prodRemOfCursor, prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell])
    | @fire _ _ _ _ _ values atPC _ _ =>
      dsimp only at hs0 ⊢; rw [Function.update_self]; rw [atPC] at hs0 ⊢
      cases h2 : gh.pSt r₀ ch₀ k₀ <;> rw [h2] at hs0 <;> simp [ProdAt] at hs0
      · rcases hs0 with ⟨rfl, rfl, rfl⟩
        simp only [prodRemOfCursor, prodCounterEmit, cntCell]
        cases _hhd : values.head? with
        | none => simp
        | some oc =>
          cases oc with
          | none => simp
          | some c => by_cases h : c.readAs .nat = some (g.K - 1) <;> simp [h]
      · rcases hs0 with ⟨rfl, rfl, rfl⟩
        simp [prodRemOfCursor, prodPublishEmit, gemmDoneCell]
  refine ⟨gh', hi', ?_⟩
  unfold ghostMeasure prodRemSum consRemSum
  have hcEq : (∑ r : Fin g.R, ∑ p : Fin g.P, (1 + g.C * chunkStride g - (gh'.cSt r p).rank)) =
      (∑ r : Fin g.R, ∑ p : Fin g.P, (1 + g.C * chunkStride g - (gh.cSt r p).rank)) := by
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ => ?_
    rw [hcons_eq r p]
  have hpLt : (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh'.pSt r ch k).rem) <
      (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh.pSt r ch k).rem) := by
    refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun ch _ => Finset.sum_le_sum fun k _ => ?_)
      ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun ch _ => Finset.sum_le_sum fun k _ => ?_)
        ⟨ch₀, Finset.mem_univ _, Finset.sum_lt_sum (fun k _ => ?_) ⟨k₀, Finset.mem_univ _, hprod_dec⟩⟩⟩
    · by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
      · rcases heq with ⟨rfl, rfl, rfl⟩; omega
      · rw [hprod_other r ch k heq]
    · by_cases heq : r₀ = r₀ ∧ ch = ch₀ ∧ k = k₀
      · rcases heq with ⟨_, rfl, rfl⟩; omega
      · rw [hprod_other r₀ ch k heq]
    · by_cases heq : r₀ = r₀ ∧ ch₀ = ch₀ ∧ k = k₀
      · rcases heq with ⟨_, _, rfl⟩; omega
      · rw [hprod_other r₀ ch₀ k heq]
  omega

/-- Stepping a single active consumer strictly increases its `rank` and preserves every other
agent's stage, hence strictly decreases `ghostMeasure`. -/
private theorem cons_step_measure {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r₀ : Fin g.R} {p₀ : Fin g.P}
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent (cons g r₀ p₀)) u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u ∧ ghostMeasure gh' < ghostMeasure gh := by
  obtain ⟨gh', hi'⟩ := multiRankInv_step hi hs
  have hpc_eq : ∀ a, a ≠ cons g r₀ p₀ → u.pc a = s.pc a := by
    intro a hne; cases hs with
    | segment _ _ _ _ _ => exact Function.update_of_ne hne _ _
    | fire _ _ _ => exact Function.update_of_ne hne _ _
  have hprod_eq : ∀ r ch k, (gh'.pSt r ch k).rem = (gh.pSt r ch k).rem := by
    intro r ch k
    have hu := hi'.prodAt r ch k; have hs0 := hi.prodAt r ch k
    rw [hpc_eq (prod g r ch k) (prod_ne_cons r ch k r₀ p₀)] at hu
    exact prodAt_rem_inj hu hs0
  have hcons_other : ∀ r p, ¬ (r = r₀ ∧ p = p₀) → gh'.cSt r p = gh.cSt r p := by
    intro r p hne
    have hu := hi'.consAt r p; have hs0 := hi.consAt r p
    rw [hpc_eq (cons g r p) (fun heq => hne (cons_inj heq))] at hu
    exact consAt_inj hu hs0
  have hrank_inc : (gh.cSt r₀ p₀).rank < (gh'.cSt r₀ p₀).rank := by
    have hu := hi'.consAt r₀ p₀; have hs0 := hi.consAt r₀ p₀
    have hR2 := g.hR
    cases hs with
    | segment atPC _ _ _ _ =>
      dsimp only at hu; rw [Function.update_self] at hu; rw [atPC] at hs0
      cases h2 : gh.cSt r₀ p₀ with
      | initReady =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu
        have heq := consAt_inj hu (st₂ := .gemmWaitWait (chZero g)) rfl
        rw [heq]; simp [ConsStage.rank]
      | localRedReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, repCfg] at hu
        have heq := consAt_inj hu (st₂ := .preArrWait ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | preWaitReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu
        have heq := consAt_inj hu (st₂ := .preWaitWait ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | pubReady ch =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor,
          effPollLimit, repCfg, show 0 < g.R by omega] at hu
        have heq := consAt_inj hu (st₂ := .pubWait ch) ⟨rfl, rfl⟩
        rw [heq]; simp [ConsStage.rank]
      | pollReady ch peer =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor,
          effPollLimit, repCfg] at hu
        have heq := consAt_inj hu (st₂ := .pollWait ch peer) ⟨rfl, rfl⟩
        rw [heq]; simp [ConsStage.rank]
      | postArrReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, repCfg] at hu
        have heq := consAt_inj hu (st₂ := .postArrWait ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | postWaitReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu
        have heq := consAt_inj hu (st₂ := .postWaitWait ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | arReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu
        by_cases hn : ch.val + 1 < g.C
        · simp [hn] at hu
          have heq := consAt_inj hu (st₂ := .gemmWaitWait ⟨ch.val + 1, hn⟩) rfl
          rw [heq]; simp [ConsStage.rank, Nat.add_mul, chunkStride]; omega
        · simp [hn] at hu
          have heq := consAt_inj hu (st₂ := .done) rfl
          have hch_eq : ch.val + 1 = g.C := by have := ch.isLt; omega
          rw [heq]; simp [ConsStage.rank, ← hch_eq, Nat.add_mul, chunkStride]; omega
      | gemmWaitWait _ | preArrWait _ | preWaitWait _ | pubWait _ | pollWait _ _
      | postArrWait _ | postWaitWait _ | done =>
        rw [h2] at hs0; simp [ConsAt] at hs0
    | fire atPC _ _ =>
      dsimp only at hu; rw [Function.update_self] at hu; rw [atPC] at hs0
      cases h2 : gh.cSt r₀ p₀ with
      | gemmWaitWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu (st₂ := .localRedReady ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | preArrWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu (st₂ := .preWaitReady ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | preWaitWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        by_cases hp0 : p₀ = pZero g
        · have heq := consAt_inj hu (st₂ := .pubReady ch) (by simp [ConsAt, hp0])
          rw [heq]; simp [ConsStage.rank]
        · have heq := consAt_inj hu (st₂ := .postArrReady ch) (by simp [ConsAt, hp0])
          rw [heq]; simp [ConsStage.rank]; omega
      | pubWait ch =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        have heq := consAt_inj hu (st₂ := .pollReady ch (rZero g)) ⟨rfl, rfl⟩
        rw [heq]; simp [ConsStage.rank, rZero]
      | pollWait ch peer =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        by_cases hn : peer.val + 1 < g.R
        · have heq := consAt_inj hu (st₂ := .pollReady ch ⟨peer.val + 1, hn⟩)
            ⟨rfl, by simp [hn]⟩
          rw [heq]; simp [ConsStage.rank]; omega
        · have heq := consAt_inj hu (st₂ := .postArrReady ch)
            (by simp [ConsAt, hn])
          have hpe : peer.val + 1 = g.R := by have := peer.isLt; omega
          rw [heq]; simp [ConsStage.rank]; omega
      | postArrWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu (st₂ := .postWaitReady ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | postWaitWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu (st₂ := .arReady ch) rfl
        rw [heq]; simp [ConsStage.rank]
      | initReady | localRedReady _ | preWaitReady _ | pubReady _ | pollReady _ _
      | postArrReady _ | postWaitReady _ | arReady _ | done =>
        rw [h2] at hs0; simp [ConsAt] at hs0
  have hle_done : (gh'.cSt r₀ p₀).rank ≤ 1 + g.C * chunkStride g := rank_le_done _
  refine ⟨gh', hi', ?_⟩
  unfold ghostMeasure prodRemSum consRemSum
  have hpEq : (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh'.pSt r ch k).rem) =
      (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh.pSt r ch k).rem) := by
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ =>
      Finset.sum_congr rfl fun k _ => hprod_eq r ch k
  have hcLt : (∑ r : Fin g.R, ∑ p : Fin g.P, (1 + g.C * chunkStride g - (gh'.cSt r p).rank)) <
      (∑ r : Fin g.R, ∑ p : Fin g.P, (1 + g.C * chunkStride g - (gh.cSt r p).rank)) := by
    refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun p _ => ?_)
      ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun p _ => ?_) ⟨p₀, Finset.mem_univ _, by omega⟩⟩
    · by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; omega
      · rw [hcons_other r p heq]
    · by_cases heq : r₀ = r₀ ∧ p = p₀
      · rcases heq with ⟨_, rfl⟩; omega
      · rw [hcons_other r₀ p heq]
  omega

/-- Two-priority global-minimum-rank progress scheduler: from any reachable `MultiRankInv`
configuration, either `Complete s` holds or some agent can take a legal step strictly
decreasing `ghostMeasure`. -/
private theorem progress_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s) :
    Complete s ∨
    ∃ c next gh', step (repMultiRankLaunch g inp reach w) s c next ∧
      MultiRankInv g inp reach w init gh' next ∧ ghostMeasure gh' < ghostMeasure gh := by
  by_cases hprod : ∃ r ch k, (gh.pSt r ch k).rem > 0
  · obtain ⟨r₀, ch₀, k₀, hrem⟩ := hprod
    obtain ⟨next, hstep⟩ := prod_step_exists hi r₀ ch₀ k₀ hrem
    obtain ⟨gh', hi', hlt⟩ := prod_step_measure hi hstep
    exact Or.inr ⟨.agent (prod g r₀ ch₀ k₀), next, gh', hstep, hi', hlt⟩
  · push Not at hprod
    have hProdDone : ∀ r ch k, (gh.pSt r ch k).rem = 0 := fun r ch k => Nat.eq_zero_of_le_zero (hprod r ch k)
    have hAllPub : ∀ r ch, ∃ k, (gh.pSt r ch k).passedPub = true := by
      intro r ch
      have hallCnt : ∀ k, (gh.pSt r ch k).passedCnt = true := by
        intro k; have h0 := hProdDone r ch k
        cases h : gh.pSt r ch k <;> simp [h, ProdStage.rem, ProdStage.passedCnt] at h0 ⊢
      obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch hallCnt
      have h0 := hProdDone r ch k
      refine ⟨k, ?_⟩
      cases h : gh.pSt r ch k <;> simp [h, ProdStage.rem, ProdStage.isLast, ProdStage.passedPub] at h0 hk ⊢
    by_cases hconsDone : ∀ r p, gh.cSt r p = .done
    · left
      refine ⟨fun a => ?_, fun o ho => by simp [hi.pendingNil] at ho⟩
      cases hdec : decodeAgent g a with
      | none => exact hi.otherNone a hdec
      | some res =>
        rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
        · have ha := (decodeAgent_eq_inl_iff g a r p).mp hdec; subst ha
          have hc := hi.consAt r p; rw [hconsDone r p] at hc; exact hc
        · have ha := (decodeAgent_eq_inr_iff g a r ch k).mp hdec; subst ha
          have hp := hi.prodAt r ch k; have h0 := hProdDone r ch k
          cases h : gh.pSt r ch k <;> simp [h, ProdStage.rem, ProdAt] at h0 hp
          all_goals exact hp
    · right
      -- Pick (r₀, p₀) minimizing `(gh.cSt r p).rank` globally across all `Fin g.R × Fin g.P`!
      have hne : (Finset.univ : Finset (Fin g.R × Fin g.P)).Nonempty :=
        ⟨(rZero g, pZero g), Finset.mem_univ _⟩
      obtain ⟨⟨r₀, p₀⟩, _, hmin⟩ :=
        Finset.exists_min_image Finset.univ (fun rp : Fin g.R × Fin g.P => (gh.cSt rp.1 rp.2).rank) hne
      have hmin' : ∀ r p, (gh.cSt r₀ p₀).rank ≤ (gh.cSt r p).rank :=
        fun r p => hmin (r, p) (Finset.mem_univ _)
      have hnotDone0 : gh.cSt r₀ p₀ ≠ .done := by
        intro hd
        apply hconsDone; intro r p
        have h1 := hmin' r p; rw [hd] at h1
        cases h : gh.cSt r p with
        | done => rfl
        | initReady => rw [h] at h1; simp [ConsStage.rank, chunkStride] at h1
        | gemmWaitWait ch | localRedReady ch | preArrWait ch | preWaitReady ch | preWaitWait ch
        | pubReady ch | pubWait ch | postArrReady ch | postArrWait ch | postWaitReady ch
        | postWaitWait ch | arReady ch =>
          rw [h] at h1; simp only [ConsStage.rank] at h1
          have hch : ch.val + 1 ≤ g.C := ch.isLt
          have hmul := Nat.mul_le_mul_right (chunkStride g) hch
          rw [Nat.add_mul, Nat.one_mul] at hmul; simp only [chunkStride] at hmul h1; omega
        | pollReady ch peer | pollWait ch peer =>
          rw [h] at h1; simp only [ConsStage.rank] at h1
          have hch : ch.val + 1 ≤ g.C := ch.isLt
          have hmul := Nat.mul_le_mul_right (chunkStride g) hch
          rw [Nat.add_mul, Nat.one_mul] at hmul; have := peer.isLt; simp only [chunkStride] at hmul h1; omega
      have hpc0 : ∃ cur, s.pc (cons g r₀ p₀) = some cur := by
        have hAt := hi.consAt r₀ p₀
        cases hst : gh.cSt r₀ p₀ with
        | done => exact False.elim (hnotDone0 hst)
        | pubReady _ | pubWait _ | pollReady _ _ | pollWait _ _ => rw [hst] at hAt; exact ⟨_, hAt.2⟩
        | initReady | gemmWaitWait _ | localRedReady _ | preArrWait _ | preWaitReady _
        | preWaitWait _ | postArrReady _ | postArrWait _
        | postWaitReady _ | postWaitWait _ | arReady _ => rw [hst] at hAt; exact ⟨_, hAt⟩
      obtain ⟨cur, hcur⟩ := hpc0
      have hstep : ∃ next, step (repMultiRankLaunch g inp reach w) s (.agent (cons g r₀ p₀)) next := by
        rcases cons_step_or_blocked hi r₀ p₀ hcur with hok | hblk
        · exact hok
        · -- Impossible for the global-minimum-rank consumer to be blocked!
          exfalso
          have hAt := hi.consAt r₀ p₀; rw [hcur] at hAt
          cases hst : gh.cSt r₀ p₀ with
          | initReady | localRedReady _ | preWaitReady _
          | postArrReady _ | postWaitReady _ | arReady _ =>
            rw [hst] at hAt; cases Option.some.inj hAt; exact hblk
          | pubReady _ | pollReady _ _ =>
            rw [hst] at hAt; rcases hAt with ⟨_, hcur_eq⟩; cases Option.some.inj hcur_eq; exact hblk
          | preArrWait _ =>
            rw [hst] at hAt; cases Option.some.inj hAt
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨_, _, _, _, _, _, hev, _, _⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil => simp at hlist; rcases hlist with ⟨rfl, _⟩; simp [consBarArriveEmit] at hev
              | cons _ _ => simp at hlist
          | pubWait _ =>
            rw [hst] at hAt; rcases hAt with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨_, _, _, _, _, _, hev, _, _⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil => simp at hlist; rcases hlist with ⟨rfl, _⟩; simp [consPublishEmit] at hev
              | cons _ _ => simp at hlist
          | postArrWait _ =>
            rw [hst] at hAt; cases Option.some.inj hAt
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨_, _, _, _, _, _, hev, _, _⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil => simp at hlist; rcases hlist with ⟨rfl, _⟩; simp [consBarArriveEmit] at hev
              | cons _ _ => simp at hlist
          | done => rw [hst] at hAt; simp [ConsAt] at hAt
          | gemmWaitWait ch =>
            rw [hst] at hAt; cases Option.some.inj hAt
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨c, cmp, n, m, old, _, hev, hcnt, hnh⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil =>
                simp at hlist; rcases hlist with ⟨rfl, _⟩; cases hfg
                simp [consGemmWaitEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                have hgd := hi.gemmDoneVal r₀ ch
                rw [if_pos (hAllPub r₀ ch)] at hgd
                have h1 : (MemCell.of .nat 1).readAs .nat = some 1 := rfl
                simp only [Machine.count?, hgd, h1, Option.some.injEq] at hcnt
                subst hcnt; exact hnh rfl
              | cons _ _ => simp at hlist
          | preWaitWait ch =>
            rw [hst] at hAt; cases Option.some.inj hAt
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨c, cmp, n, m, old, _, hev, hcnt, hnh⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil =>
                simp at hlist; rcases hlist with ⟨rfl, _⟩; cases hfg
                simp [consBarWaitEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                have hc0 : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r₀) =
                    some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r₀)) := rfl
                rw [hc0, hi.barVal r₀, Option.some.injEq] at hcnt; subst hcnt
                have hge : (2 * ch.val + 1) * g.P ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').arrCount := by
                  calc (2 * ch.val + 1) * g.P
                      = ∑ _p' : Fin g.P, (2 * ch.val + 1) := by simp [Nat.mul_comm]
                    _ ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').arrCount := by
                        refine Finset.sum_le_sum fun p' _ => ?_
                        have hle := hmin' r₀ p'; rw [hst] at hle
                        change 1 + ch.val * chunkStride g + 4 ≤ (gh.cSt r₀ p').rank at hle
                        exact (passedPreArr_iff_arrCount ch (gh.cSt r₀ p')).mp (by
                          dsimp only [ConsStage.passedPreArr]; omega)
                exact hnh hge
              | cons _ _ => simp at hlist
          | pollWait ch peer =>
            rw [hst] at hAt; rcases hAt with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨c, cmp, n, m, old, _, hev, hcnt, hnh⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil =>
                simp at hlist; rcases hlist with ⟨rfl, _⟩; cases hfg
                simp [consPollEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                have hpeerPub : (gh.cSt peer (pZero g)).passedPub ch := by
                  have hle := hmin' peer (pZero g); rw [hst] at hle
                  change 1 + ch.val * chunkStride g + (8 + 2 * peer.val) ≤ (gh.cSt peer (pZero g)).rank at hle
                  dsimp only [ConsStage.passedPub]; omega
                have htd := hi.topkDoneVal peer ch
                rw [if_pos hpeerPub] at htd
                have h1 : (MemCell.of .nat 1).readAs .nat = some 1 := rfl
                simp only [Machine.count?, htd, h1, Option.some.injEq] at hcnt
                subst hcnt; exact hnh rfl
              | cons _ _ => simp at hlist
          | postWaitWait ch =>
            rw [hst] at hAt; cases Option.some.inj hAt
            obtain ⟨pre, x, post, mid, vs, hlist, hfg, _, _, hpf | ⟨c, cmp, n, m, old, _, hev, hcnt, hnh⟩⟩ := hblk.2
            · cases pre with
              | nil => cases hfg; exact not_pendingFence_of_inv hi x hpf
              | cons _ _ => simp at hlist
            · cases pre with
              | nil =>
                simp at hlist; rcases hlist with ⟨rfl, _⟩; cases hfg
                simp [consBarWaitEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                have hc0 : s.toMachine.count? (repMultiRankLaunch g inp reach w).initialCount (gridBar r₀) =
                    some (Counter.value (repMultiRankLaunch g inp reach w).initialCount s.trace (gridBar r₀)) := rfl
                rw [hc0, hi.barVal r₀, Option.some.injEq] at hcnt; subst hcnt
                have hge : (2 * ch.val + 2) * g.P ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').arrCount := by
                  calc (2 * ch.val + 2) * g.P
                      = ∑ _p' : Fin g.P, (2 * ch.val + 2) := by simp [Nat.mul_comm]
                    _ ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').arrCount := by
                        refine Finset.sum_le_sum fun p' _ => ?_
                        have hle := hmin' r₀ p'; rw [hst] at hle
                        change 1 + ch.val * chunkStride g + (10 + 2 * g.R) ≤ (gh.cSt r₀ p').rank at hle
                        exact (passedPostArr_iff_arrCount ch (gh.cSt r₀ p')).mp (by
                          dsimp only [ConsStage.passedPostArr]; omega)
                exact hnh hge
              | cons _ _ => simp at hlist
      obtain ⟨next, hst⟩ := hstep
      obtain ⟨gh', hi', hlt⟩ := cons_step_measure hi hst
      exact ⟨.agent (cons g r₀ p₀), next, gh', hst, hi', hlt⟩

private theorem complete_from_inv {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} :
    ∀ n (gh : Ghost g) (s : Config (PC g)),
      ghostMeasure gh ≤ n → MultiRankInv g inp reach w init gh s →
      ∃ rest final, Run (repMultiRankLaunch g inp reach w) s rest final ∧ Complete final := by
  intro n
  induction n with
  | zero =>
    intro gh s hle hi
    rcases progress_step hi with hcomp | ⟨_, _, _, _, _, hlt⟩
    · exact ⟨[], s, Run.nil s, hcomp⟩
    · omega
  | succ m ih =>
    intro gh s hle hi
    rcases progress_step hi with hcomp | ⟨c, next, gh', hstep, hi', hlt⟩
    · exact ⟨[], s, Run.nil s, hcomp⟩
    · obtain ⟨rest, final, hrun, hcomp⟩ := ih gh' next (by omega) hi'
      exact ⟨c :: rest, final, Run.cons hstep hrun, hcomp⟩

/-- Every finite reachable prefix admits a finite continuation to completion (`#50`). -/
theorem multiRank_can_complete_from_every_prefix (g : Geo) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    CanCompleteFromEveryPrefix (repMultiRankLaunch g inp reach w) init := by
  intro sched f hrun
  obtain ⟨gh, hi⟩ := multiRankInv_run hclr hrun
  exact complete_from_inv (ghostMeasure gh) gh f (le_refl _) hi

/-- Universal postcondition at every completed run: exact multi-rank allreduce matching signed
S7.3 `Reference.output`, `symm_reduce_buffer`, `grouped_gemm_out`, `gemm_counter = 0`,
`gemm_done_flag = 1`, `topk_done_ptr = 1`, and exterior frame preservation. -/
theorem multiRank_post (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final)
    (hcomp : Complete final) :
    multiRankPost g inp init final := by
  obtain ⟨gh, hi⟩ := multiRankInv_run hclr hrun
  have hprod_fin : ∀ r ch k, gh.pSt r ch k = .doneNonLast ∨ gh.pSt r ch k = .doneLast := by
    intro r ch k
    have hnone := hcomp.1 (prod g r ch k)
    have hp := hi.prodAt r ch k; rw [hnone] at hp
    cases h : gh.pSt r ch k <;> simp [h, ProdAt] at hp ⊢
  have hcons_fin : ∀ r p, gh.cSt r p = .done := by
    intro r p
    have hnone := hcomp.1 (cons g r p)
    have hc := hi.consAt r p; rw [hnone] at hc
    cases h : gh.cSt r p <;> simp [h, ConsAt] at hc ⊢
  have hhasLast : ∀ r ch, ∃ k, gh.pSt r ch k = .doneLast := by
    intro r ch
    have hallCnt : ∀ k, (gh.pSt r ch k).passedCnt = true := by
      intro k; rcases hprod_fin r ch k with h | h <;> simp [h, ProdStage.passedCnt]
    obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch hallCnt
    rcases hprod_fin r ch k with h | h
    · simp [h, ProdStage.isLast] at hk
    · exact ⟨k, h⟩
  have hpassedAR : ∀ r p ch, (gh.cSt r p).passedAR ch := by
    intro r p ch; rw [hcons_fin r p]; simp only [ConsStage.passedAR, ConsStage.rank]
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have := Nat.mul_le_mul_right (chunkStride g) hch; omega
  have hpassedLR : ∀ r p ch, (gh.cSt r p).passedLocalRed ch := by
    intro r p ch; rw [hcons_fin r p]; simp only [ConsStage.passedLocalRed, ConsStage.rank]
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hmul := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hmul; simp only [chunkStride] at hmul ⊢; omega
  have hpassedPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch := by
    intro r ch; rw [hcons_fin r (pZero g)]; simp only [ConsStage.passedPub, ConsStage.rank]
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hmul := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hmul; simp only [chunkStride] at hmul ⊢; omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hi.frame⟩
  · intro r t ch p
    rw [expectedOutput_eq g inp r t ch p]
    exact hi.outVal r t ch p (hpassedAR r p ch)
  · intro r t ch p
    exact hi.reduceVal r t ch p (hpassedLR r p ch)
  · intro r t k ch p
    have hs : (gh.pSt r ch k).passedStore = true := by
      rcases hprod_fin r ch k with h | h <;> simp [h, ProdStage.passedStore]
    exact hi.gemmVal r t k ch p hs
  · intro r ch
    have hc := hi.cntVal r ch; rw [if_pos (hhasLast r ch)] at hc; exact hc
  · intro r ch
    obtain ⟨k, hk⟩ := hhasLast r ch
    have hg := hi.gemmDoneVal r ch
    rw [if_pos ⟨k, by simp [hk, ProdStage.passedPub]⟩] at hg; exact hg
  · intro r ch
    have ht := hi.topkDoneVal r ch
    rw [if_pos (hpassedPub r ch)] at ht; exact ht

/-- Full all-schedules `ImplementsAll` judgment for arbitrary `g : Geo`. -/
theorem multiRank_implements_all (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ImplementsAll (repMultiRankLaunch g inp reach w) init (multiRankPost g inp init) :=
  ⟨multiRank_safe g inp reach w hclr, fun _ _ hrun hcomp => multiRank_post g inp reach w hclr hrun hcomp⟩

/-- Existential race-free `Completes` judgment for arbitrary `g : Geo`. -/
theorem multiRank_completes (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    Completes (repMultiRankLaunch g inp reach w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    multiRank_can_complete_from_every_prefix g inp reach w hclr [] _ (Run.nil _)
  exact ⟨sched, final, hrun, hcomp, multiRank_drf g inp reach w hclr sched final hrun⟩

/-- Combined 6-part distributed judgment for the parametric multi-rank D5 model across arbitrary
`g : Geo` (`R ≥ 2` ranks, `C ≥ 1` chunks, `T ≥ 1` tokens, `K ≥ 1` producer tiles, `P ≥ 1`
consumer CTAs per rank), every `reach : ShmemReach`, and every `w : CellWrites`. -/
theorem multiRank_moe_reduce_ar (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ImplementsAll (repMultiRankLaunch g inp reach w) init (multiRankPost g inp init) ∧
    Completes (repMultiRankLaunch g inp reach w) init ∧
    CanCompleteFromEveryPrefix (repMultiRankLaunch g inp reach w) init :=
  ⟨multiRank_implements_all g inp reach w hclr,
   multiRank_completes g inp reach w hclr,
   multiRank_can_complete_from_every_prefix g inp reach w hclr⟩

/-! #### Parametric software nearest-even BF16 exactness for arbitrary `R ≥ 2, K ≥ 1` -/

private theorem foldValues_finRange_eq_sum {n : Nat} (f : Fin n → Rat) :
    VeriTile.Tests.T05Pilot.foldValues f (List.finRange n) = ∑ i : Fin n, f i := by
  have h1 : ∀ (l : List (Fin n)) (acc : Rat),
      l.foldl (fun a i => a + f i) acc = acc + (l.map f).sum := by
    intro l; induction l with
    | nil => intro acc; simp
    | cons x xs ih => intro acc; simp [ih, add_assoc]
  have h2 : VeriTile.Tests.T05Pilot.foldValues f (List.finRange n) = ((List.finRange n).map f).sum := by
    cases h : List.finRange n with
    | nil => simp [VeriTile.Tests.T05Pilot.foldValues]
    | cons x xs => simp [VeriTile.Tests.T05Pilot.foldValues, h1]
  rw [h2, ← Fin.sum_univ_def]

/-- Explicit software nearest-even BF16 exactness at every output coordinate `(dst, t, ch, p)` for
arbitrary `g : Geo` (`R ≥ 2` ranks, `K ≥ 1` expert slots) under intermediate-sum representability.
No hardware floating-point claim. -/
theorem multiRank_bf16_exact (g : Geo)
    (values : Fin g.R → Fin g.T → Fin g.K → Fin g.C → Fin g.P → Rat)
    (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g (fun r t k ch p => (values r t k ch p : ℝ)) reach w)
      ((repMultiRankLaunch g (fun r t k ch p => (values r t k ch p : ℝ)) reach w).initial init)
      sched final)
    (hcomp : Complete final)
    (dst : Fin g.R) (t : Fin g.T) (ch : Fin g.C) (p : Fin g.P)
    (words : Fin g.R → Fin g.K → T05.BF16.Word)
    (hwords : ∀ peer k, (words peer k).toRat? = some (values peer t k ch p))
    (hlocal : ∀ peer, T05.BF16.ExactOrder ((List.finRange g.K).map (fun k => values peer t k ch p)))
    (hrank : T05.BF16.ExactOrder
      ((List.finRange g.R).map (fun peer => ∑ k : Fin g.K, values peer t k ch p))) :
    let localWord := fun peer : Fin g.R =>
      T05.BF16.addWords ((List.finRange g.K).map (words peer))
    let totalWord := T05.BF16.addWords ((List.finRange g.R).map localWord)
    ∃ z : Rat, totalWord.toRat? = some z ∧
      final.mem.cell (outCell g dst.val t.val ch.val p.val) = MemCell.real (z : ℝ) := by
  dsimp only
  have hloc : ∀ peer : Fin g.R,
      (T05.BF16.addWords ((List.finRange g.K).map (words peer))).toRat? =
        some (∑ k : Fin g.K, values peer t k ch p) := by
    intro peer
    rw [T05.BF16.words_exact (words peer) (fun k => values peer t k ch p) (List.finRange g.K)
      (hwords peer) (hlocal peer), foldValues_finRange_eq_sum]
  have htot : (T05.BF16.addWords ((List.finRange g.R).map (fun peer =>
      T05.BF16.addWords ((List.finRange g.K).map (words peer))))).toRat? =
      some (∑ peer : Fin g.R, ∑ k : Fin g.K, values peer t k ch p) := by
    rw [T05.BF16.words_exact _ (fun peer => ∑ k : Fin g.K, values peer t k ch p) (List.finRange g.R)
      hloc hrank, foldValues_finRange_eq_sum]
  refine ⟨∑ peer : Fin g.R, ∑ k : Fin g.K, values peer t k ch p, htot, ?_⟩
  have hpost := multiRank_post g (fun r t k ch p => (values r t k ch p : ℝ)) reach w hclr hrun hcomp
  rw [hpost.1 dst t ch p, expectedOutput_eq]
  push_cast; rfl

/-! ### Section 7: Parametric Must-Fail Negative Controls on `multiRankLaunch` -/

/-- No `DirectHB` edge leaves a `.segment` occurrence `i` of actor `a` to any position `j`
whose `program?` is not `some a`. -/
private theorem no_directHB_from_segment_other_actor {P : Type} {l : Launch P} {h : History}
    {p : Addr} {i j : Nat} {a : Agent} {rs ws : Set Addr}
    (hi : h[i]? = some (.segment a rs ws))
    (hj_ne : ∀ y, h[j]? = some y → y.program? ≠ some a) :
    ¬ DirectHB l h p i j := by
  rintro ⟨x, y, hx, hy, _, hdir⟩
  rw [hi] at hx; cases Option.some.inj hx
  rcases hdir with ⟨a', hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ |
      hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpx; subst hpx
    exact hj_ne y hy hpy
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
    rw [hi] at hsrc; simp [Occurrence.event?] at hsrc
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hcnt
    rw [hi] at hsrc; simp [Occurrence.event?] at hsrc
  · obtain ⟨_, _, _, hdel⟩ := hbar.delivered
    rw [hi] at hdel; cases hdel
  · obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
    rw [hi] at hdel; cases hdel

private theorem hb_closed {P : Type} {l : Launch P} {h : History} {p : Addr} {S : Nat → Prop}
    (hclosed : ∀ i j, S i → DirectHB l h p i j → S j) {i j : Nat}
    (hi : S i) (hhb : HB l h p i j) : S j := by
  induction hhb with
  | single hd => exact hclosed _ _ hi hd
  | tail _ hd ih => exact hclosed _ _ ih hd

/-- If `i` is a `.segment` of actor `a` and no occurrence after `i` has `program? = some a`,
then no `HB` path can leave `i`. -/
private theorem no_hb_from_final_segment {P : Type} {l : Launch P} {h : History}
    {p : Addr} {i j : Nat} {a : Agent} {rs ws : Set Addr}
    (hi : h[i]? = some (.segment a rs ws))
    (hlast : ∀ k y, i < k → h[k]? = some y → y.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hhb
  have hne : i ≠ j := Nat.ne_of_lt hhb.lt
  have heq : j = i := hb_closed (S := fun k => k = i) (fun k₁ k₂ hk₁ hd => by
    subst hk₁
    have hlt : k₁ < k₂ := hd.choose_spec.choose_spec.2.2.1
    exact False.elim (no_directHB_from_segment_other_actor hi (fun y hy => hlast k₂ y hlt hy) hd))
    rfl hhb
  exact hne heq.symm

private def NoInit (h : History) : Prop :=
  ∀ o ∈ h, ∀ ae, o.event? = some ae → ∀ t, ae.2 ≠ .initiate t

private theorem noInit_nil : NoInit [] := fun _ h => by simp at h

private theorem noInit_append_segment {h : History} (hn : NoInit h) (a : Agent) (rs ws : Set Addr) :
    NoInit (h ++ [.segment a rs ws]) := by
  intro o ho ae hev t
  rcases List.mem_append.mp ho with h1 | h2
  · exact hn o h1 ae hev t
  · simp at h2; subst h2; simp [Occurrence.event?] at hev

private theorem noInit_append_issued {h : History} (hn : NoInit h) (a : Agent) (e : Emission)
    (hne : ∀ t, e.event ≠ .initiate t) :
    NoInit (h ++ [.issued a e]) := by
  intro o ho ae hev t
  rcases List.mem_append.mp ho with h1 | h2
  · exact hn o h1 ae hev t
  · simp at h2; subst h2; simp [Occurrence.event?] at hev; subst hev; exact hne t

private theorem not_inFlight_of_noInit {s : Machine} (hn : NoInit s.history) (p : Addr) :
    ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, _⟩
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [Machine.trace, List.mem_filterMap] at hx
    obtain ⟨o, ho, hev⟩ := hx
    simp [hn o ho x hev t]
  unfold Transfer.pending at hpos
  simp [hzero] at hpos

private theorem not_pendingFence_of_nil {s : Machine} (hpen : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [hpen] at hm

private theorem run_append {P : Type} {l : Launch P} {c₁ c₂ c₃ : Config P} {s₁ s₂ : Schedule}
    (h1 : Run l c₁ s₁ c₂) (h2 : Run l c₂ s₂ c₃) :
    Run l c₁ (s₁ ++ s₂) c₃ := by
  induction h1 with
  | nil => exact h2
  | cons hs _ ih => exact Run.cons hs (ih h2)

/-- Generic step helper for negative-control prefixes: a ready segment runs when its reads/writes
are accessible and `NoInit` holds. -/
private theorem neg_step_seg {g : Geo} {cfg : LaunchCfg} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {s : Config (PC g)} {a : Agent} {pc : PC g} {m' : DistState}
    (hn : NoInit s.history)
    (hpc : s.pc a = some (.ready pc))
    (hown : (((multiRankLaunch g cfg inp reach w).program a).segment pc).agent = a)
    (hacc : ∀ q, q ∈ (((multiRankLaunch g cfg inp reach w).program a).segment pc).reads s.mem ∪
                     (((multiRankLaunch g cfg inp reach w).program a).segment pc).writes s.mem →
      AccessibleAt isSymm a q)
    (hrun : (((multiRankLaunch g cfg inp reach w).program a).segment pc).run s.mem = some m') :
    step (multiRankLaunch g cfg inp reach w) s (.agent a)
      { s with
        mem := m'
        history := s.history ++ [.segment a
          ((((multiRankLaunch g cfg inp reach w).program a).segment pc).reads s.mem)
          ((((multiRankLaunch g cfg inp reach w).program a).segment pc).writes s.mem)]
        pc := Function.update s.pc a
          ((((multiRankLaunch g cfg inp reach w).program a).next pc s.mem).cursor) } :=
  step.segment hpc rfl hown (fun q hq => ⟨hacc q hq, not_inFlight_of_noInit hn q⟩) hrun

private theorem neg_step_fire {g : Geo} {cfg : LaunchCfg} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {s : Config (PC g)} {a : Agent} {e : Emission}
    {k : List (Option MemCell) → PC g} {m' : DistState} {v : Option MemCell}
    (hpen : s.pending = []) (hn : NoInit s.history)
    (hpc : s.pc a = some (.waiting e [] k))
    (hact : e.actor = a)
    (hacc : e.event.AccessibleBy isSymm e.actor)
    (hfire : Fire (multiRankLaunch g cfg inp reach w) s.toMachine e m' s.pending v) :
    step (multiRankLaunch g cfg inp reach w) s (.agent a)
      { mem := m'
        history := s.history ++ [.issued a e]
        pending := []
        pc := Function.update s.pc a (some (.ready (k [v]))) } := by
  have hst := step.fire hpc
    (fun x hx => by simp at hx; rcases hx with rfl; rw [hact]; exact actor_within_self a)
    (FireGroup.cons hacc (fun _ q _ _ => not_inFlight_of_noInit hn q)
      (not_pendingFence_of_nil hpen e) hfire (FireGroup.nil _))
  simpa [hpen] using hst

/-- Reusable prefix builder: runs all `g.K` producers on `(r, ch0)` through store, counter bump,
and last-arriver `gemm_done_flag[r, 0] := 1` under any `cfg` with `withProdPublish = true`.
Leaves all non-`(r, ch0)` producer PCs, all consumer PCs, all barrier counters, all `topkDoneCell`,
all `reduceCell`, all `outCell`, and all other `cntCell`/`gemmDoneCell` untouched, and records no
history entry owned by any consumer. -/
private theorem neg_run_rank_producers {g : Geo} {cfg : LaunchCfg} {inp : Inputs g}
    {reach : ShmemReach} {w : CellWrites} (hpub : cfg.withProdPublish = true)
    (r : Fin g.R) (s₀ : Config (PC g))
    (hpen₀ : s₀.pending = []) (hn₀ : NoInit s₀.history)
    (hcnt₀ : s₀.mem.cell (cntCell r.val 0) = .of .nat 0)
    (hgd₀ : s₀.mem.cell (gemmDoneCell r.val 0) = .of .nat 0)
    (hpc₀ : ∀ k : Fin g.K, s₀.pc (prod g r (chZero g) k) = some (.ready (.prodStore (chZero g)))) :
    ∃ sched s₁,
      Run (multiRankLaunch g cfg inp reach w) s₀ sched s₁ ∧
      s₁.pending = [] ∧ NoInit s₁.history ∧
      s₀.history.length ≤ s₁.history.length ∧
      (∀ i < s₀.history.length, s₁.history[i]? = s₀.history[i]?) ∧
      (∀ i occ, s₀.history.length ≤ i → s₁.history[i]? = some occ →
        ∀ r' p', occ.program? ≠ some (cons g r' p')) ∧
      s₁.mem.cell (gemmDoneCell r.val 0) = .of .nat 1 ∧
      (∀ r' ch', ¬ (r' = r.val ∧ ch' = 0) →
        s₁.mem.cell (cntCell r' ch') = s₀.mem.cell (cntCell r' ch') ∧
        s₁.mem.cell (gemmDoneCell r' ch') = s₀.mem.cell (gemmDoneCell r' ch')) ∧
      (∀ r' ch', s₁.mem.cell (topkDoneCell r' ch') = s₀.mem.cell (topkDoneCell r' ch')) ∧
      (∀ r' t' ch' p', s₁.mem.cell (reduceCell g r' t' ch' p') = s₀.mem.cell (reduceCell g r' t' ch' p')) ∧
      (∀ r' : Fin g.R,
        Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₁.trace (gridBar r') =
          Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₀.trace (gridBar r')) ∧
      (∀ a, (∀ k : Fin g.K, a ≠ prod g r (chZero g) k) → s₁.pc a = s₀.pc a) := by
  set L := multiRankLaunch g cfg inp reach w
  -- Step 1: inductively run producers `0 .. n - 1` through `prodStore` + `prodCounterEmit`
  have hloop : ∀ n ≤ g.K,
      ∃ sched s,
        Run L s₀ sched s ∧ s.pending = [] ∧ NoInit s.history ∧
        s₀.history.length ≤ s.history.length ∧
        (∀ i < s₀.history.length, s.history[i]? = s₀.history[i]?) ∧
        (∀ i occ, s₀.history.length ≤ i → s.history[i]? = some occ →
          ∀ r' p', occ.program? ≠ some (cons g r' p')) ∧
        s.mem.cell (cntCell r.val 0) = .of .nat n ∧
        s.mem.cell (gemmDoneCell r.val 0) = .of .nat 0 ∧
        (∀ r' ch', ¬ (r' = r.val ∧ ch' = 0) →
          s.mem.cell (cntCell r' ch') = s₀.mem.cell (cntCell r' ch') ∧
          s.mem.cell (gemmDoneCell r' ch') = s₀.mem.cell (gemmDoneCell r' ch')) ∧
        (∀ r' ch', s.mem.cell (topkDoneCell r' ch') = s₀.mem.cell (topkDoneCell r' ch')) ∧
        (∀ r' t' ch' p', s.mem.cell (reduceCell g r' t' ch' p') = s₀.mem.cell (reduceCell g r' t' ch' p')) ∧
        (∀ r' : Fin g.R, Counter.value L.initialCount s.trace (gridBar r') =
          Counter.value L.initialCount s₀.trace (gridBar r')) ∧
        (∀ a, (∀ k : Fin g.K, a ≠ prod g r (chZero g) k) → s.pc a = s₀.pc a) ∧
        (∀ k : Fin g.K, n ≤ k.val → s.pc (prod g r (chZero g) k) = some (.ready (.prodStore (chZero g)))) ∧
        (∀ hK : n = g.K,
          s.pc (prod g r (chZero g) ⟨g.K - 1, by have := g.hK; omega⟩) =
            some (.ready (.prodPublish (chZero g)))) := by
    intro n hn
    induction n with
    | zero =>
      refine ⟨[], s₀, Run.nil s₀, hpen₀, hn₀, le_refl _, fun _ _ => rfl,
        fun i occ hge hget => by
          have := (List.getElem?_eq_some_iff.mp hget).1; omega,
        hcnt₀, hgd₀, fun _ _ _ => ⟨rfl, rfl⟩, fun _ _ => rfl, fun _ _ _ _ => rfl,
        fun _ => rfl, fun _ _ => rfl, fun k _ => hpc₀ k, fun hK => by have := g.hK; omega⟩
    | succ m ih =>
      obtain ⟨sc, s, hrun, hpen, hnS, hlen, hpre, hnoC, hcnt, hgd, hoth, htd, hred, hbar, hpcO, hpcGe, _⟩ :=
        ih (Nat.le_of_succ_le hn)
      let k₀ : Fin g.K := ⟨m, hn⟩
      have hpcK : s.pc (prod g r (chZero g) k₀) = some (.ready (.prodStore (chZero g))) := hpcGe k₀ (le_refl _)
      -- Segment step: prodStore
      have hs1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hnS hpcK
        (by simp [multiRankLaunch, decodeAgent_prod, prodProg, prodStoreSeg])
        (fun q hq => by
          simp only [multiRankLaunch, decodeAgent_prod, prodProg, ↓reduceIte, prodStoreSeg,
            Set.empty_union, Set.mem_setOf_eq] at hq
          obtain ⟨t, p, rfl⟩ := hq
          exact accessible_local_global r.val [1, 0, m] "grouped_gemm_out" _)
        (by simp [multiRankLaunch, decodeAgent_prod, prodProg, prodStoreSeg]; rfl)
      set sA := ({ s with
        mem := writeLocalMap s.mem (prod g r (chZero g) k₀) "grouped_gemm_out"
          (prodStoreVal g inp r (chZero g) k₀)
        history := s.history ++ [.segment (prod g r (chZero g) k₀)
          (((L.program (prod g r (chZero g) k₀)).segment (.prodStore (chZero g))).reads s.mem)
          (((L.program (prod g r (chZero g) k₀)).segment (.prodStore (chZero g))).writes s.mem)]
        pc := Function.update s.pc (prod g r (chZero g) k₀)
          ((((L.program (prod g r (chZero g) k₀)).next (.prodStore (chZero g)) s.mem).cursor)) } : Config (PC g))
      have hpenA : sA.pending = [] := hpen
      have hnA : NoInit sA.history := noInit_append_segment hnS _ _ _
      have hpcA : sA.pc (prod g r (chZero g) k₀) =
          some (.waiting (prodCounterEmit cfg.repairCounter g r (chZero g) k₀) [] fun vs =>
            match vs.head? with
            | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish (chZero g) else .prodDone
            | _ => .prodDone) := by
        simp [sA, L, multiRankLaunch, decodeAgent_prod, prodProg, hpub, Next.cursor]
      have hcellA : ∀ q : Addr, q.region ≠ "grouped_gemm_out" → sA.mem.cell q = s.mem.cell q := by
        intro q hq; dsimp only [sA]; rw [prod, writeLocalMap_cell _ _ _ _ (plain_gemm _), if_neg (by intro hc; exact hq hc.2)]
      -- Fire step: prodCounterEmit
      have hs2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hpenA hnA hpcA rfl
        (by intro _ q _ hm; simp [prodCounterEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
            exact accessible_local_global r.val [1, 0, m] "gemm_counter" 0)
        (Fire.update _ _ _ _)
      set sB := ({
        mem := L.cells.put sA.mem (cntCell r.val 0)
          ((fun c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
            (sA.mem.cell (cntCell r.val 0)))
        history := sA.history ++ [.issued (prod g r (chZero g) k₀)
          (prodCounterEmit cfg.repairCounter g r (chZero g) k₀)]
        pending := []
        pc := Function.update sA.pc (prod g r (chZero g) k₀)
          (some (.ready (match [some (sA.mem.cell (cntCell r.val 0))].head? with
            | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish (chZero g) else .prodDone
            | _ => .prodDone))) } : Config (PC g))
      have hcntA : sA.mem.cell (cntCell r.val 0) = .of .nat m := by
        rw [hcellA (cntCell r.val 0) (by simp [cntCell]), hcnt]
      have hmRead : (MemCell.of .nat m).readAs .nat = some m := rfl
      refine ⟨sc ++ [.agent (prod g r (chZero g) k₀), .agent (prod g r (chZero g) k₀)], sB,
        run_append hrun (Run.cons hs1 (Run.cons hs2 (Run.nil _))), rfl,
        noInit_append_issued hnA _ _ (by simp [prodCounterEmit]),
        by simp [sB, sA]; omega, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro i hi
        have hiS : i < s.history.length := by omega
        have hiA : i < sA.history.length := by simp [sA]; omega
        dsimp only [sB]; rw [getElem?_append_old hiA]
        dsimp only [sA]; rw [getElem?_append_old hiS]; exact hpre i hi
      · intro i occ hge hget r' p'
        by_cases hi1 : i < s.history.length
        · have hiA : i < sA.history.length := by simp [sA]; omega
          dsimp only [sB] at hget; rw [getElem?_append_old hiA] at hget
          dsimp only [sA] at hget; rw [getElem?_append_old hi1] at hget
          exact hnoC i occ hge hget r' p'
        · by_cases hi2 : i = s.history.length
          · subst hi2
            have hiA : s.history.length < sA.history.length := by simp [sA]
            dsimp only [sB] at hget; rw [getElem?_append_old hiA] at hget
            dsimp only [sA] at hget; rw [getElem?_append_new] at hget
            cases Option.some.inj hget
            simp [Occurrence.program?, prod_ne_cons]
          · have hi3 : i = sA.history.length := by
              have hl := (List.getElem?_eq_some_iff.mp hget).1; simp [sB, sA] at hl ⊢; omega
            subst hi3; dsimp only [sB] at hget; rw [getElem?_append_new] at hget
            cases Option.some.inj hget
            simp [Occurrence.program?, prod_ne_cons]
      · dsimp only [sB]; rw [L.cells.read_same, hcntA, hmRead]
      · dsimp only [sB]; rw [L.cells.read_other _ _ _ _ (by simp [gemmDoneCell, cntCell]),
          hcellA (gemmDoneCell r.val 0) (by simp [gemmDoneCell]), hgd]
      · intro r' ch' hne
        have hnc : cntCell r' ch' ≠ cntCell r.val 0 := by
          intro heq; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at heq
          exact hne ⟨heq.1, heq.2.2⟩
        refine ⟨?_, ?_⟩
        · dsimp only [sB]; rw [L.cells.read_other _ _ _ _ hnc,
            hcellA (cntCell r' ch') (by simp [cntCell]), (hoth r' ch' hne).1]
        · dsimp only [sB]; rw [L.cells.read_other _ _ _ _ (by simp [gemmDoneCell, cntCell]),
            hcellA (gemmDoneCell r' ch') (by simp [gemmDoneCell]), (hoth r' ch' hne).2]
      · intro r' ch'
        dsimp only [sB]; rw [L.cells.read_other _ _ _ _ (by simp [topkDoneCell, cntCell]),
          hcellA (topkDoneCell r' ch') (by simp [topkDoneCell]), htd r' ch']
      · intro r' t' ch' p'
        dsimp only [sB]; rw [L.cells.read_other _ _ _ _ (by simp [reduceCell, cntCell]),
          hcellA (reduceCell g r' t' ch' p') (by simp [reduceCell]), hred r' t' ch' p']
      · intro r'
        change Counter.value L.initialCount ((sA.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r') = _
        rw [barVal_append_issued_none _ _ _ _ _ (by simp [prodCounterEmit, Event.bump?])]
        change Counter.value L.initialCount ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r') = _
        rw [barVal_append_seg, hbar r']
      · intro a ha
        have hne : a ≠ prod g r (chZero g) k₀ := ha k₀
        dsimp only [sB]; rw [Function.update_of_ne hne]
        dsimp only [sA]; rw [Function.update_of_ne hne]; exact hpcO a ha
      · intro k hk
        have hne : prod g r (chZero g) k ≠ prod g r (chZero g) k₀ := by
          intro heq; obtain ⟨_, _, hkeq⟩ := prod_inj heq
          have : k.val = m := congrArg Fin.val hkeq; omega
        dsimp only [sB]; rw [Function.update_of_ne hne]
        dsimp only [sA]; rw [Function.update_of_ne hne]
        exact hpcGe k (Nat.le_of_succ_le hk)
      · intro hK
        have hmEq : m = g.K - 1 := by omega
        have hkEq : (⟨g.K - 1, by have := g.hK; omega⟩ : Fin g.K) = k₀ := Fin.ext hmEq.symm
        rw [hkEq]; dsimp only [sB]; rw [Function.update_self]
        simp [hcntA, hmEq]
  -- Now run `kLast = g.K - 1` through `.prodPublish` (segment + fire) to set `gemmDoneCell r 0 = 1`
  obtain ⟨sc, s, hrun, hpen, hnS, hlen, hpre, hnoC, hcnt, hgd, hoth, htd, hred, hbar, hpcO, _, hpcLast⟩ :=
    hloop g.K (le_refl _)
  let kLast : Fin g.K := ⟨g.K - 1, by have := g.hK; omega⟩
  have hpcL : s.pc (prod g r (chZero g) kLast) = some (.ready (.prodPublish (chZero g))) := hpcLast rfl
  have hsPub1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hnS hpcL
    (by simp [multiRankLaunch, decodeAgent_prod, prodProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_prod, prodProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_prod, prodProg, emptySeg]; rfl)
  set sP1 := ({ s with
    mem := s.mem
    history := s.history ++ [.segment (prod g r (chZero g) kLast)
      (((L.program (prod g r (chZero g) kLast)).segment (.prodPublish (chZero g))).reads s.mem)
      (((L.program (prod g r (chZero g) kLast)).segment (.prodPublish (chZero g))).writes s.mem)]
    pc := Function.update s.pc (prod g r (chZero g) kLast)
      ((((L.program (prod g r (chZero g) kLast)).next (.prodPublish (chZero g)) s.mem).cursor)) } : Config (PC g))
  have hpenP1 : sP1.pending = [] := hpen
  have hnP1 : NoInit sP1.history := noInit_append_segment hnS _ _ _
  have hpcP1 : sP1.pc (prod g r (chZero g) kLast) =
      some (.waiting (prodPublishEmit g r (chZero g) kLast) [] fun _ => .prodReset (chZero g)) := by
    simp [sP1, L, multiRankLaunch, decodeAgent_prod, prodProg, hpub, Next.cursor]
  have hsPub2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hpenP1 hnP1 hpcP1 rfl
    (by intro _ q _ hm; simp [prodPublishEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_local_global r.val [1, 0, kLast.val] "gemm_done_flag" 0)
    (Fire.update _ _ _ _)
  set sP2 := ({
    mem := L.cells.put sP1.mem (gemmDoneCell r.val 0)
      ((fun c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
        (sP1.mem.cell (gemmDoneCell r.val 0)))
    history := sP1.history ++ [.issued (prod g r (chZero g) kLast)
      (prodPublishEmit g r (chZero g) kLast)]
    pending := []
    pc := Function.update sP1.pc (prod g r (chZero g) kLast) (some (.ready (.prodReset (chZero g)))) } : Config (PC g))
  have h0Read : (MemCell.of .nat 0).readAs .nat = some 0 := rfl
  refine ⟨sc ++ [.agent (prod g r (chZero g) kLast), .agent (prod g r (chZero g) kLast)], sP2,
    run_append hrun (Run.cons hsPub1 (Run.cons hsPub2 (Run.nil _))), rfl,
    noInit_append_issued hnP1 _ _ (by simp [prodPublishEmit]),
    by simp [sP2, sP1]; omega, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi
    have hiS : i < s.history.length := by omega
    have hiP1 : i < sP1.history.length := by simp [sP1]; omega
    dsimp only [sP2]; rw [getElem?_append_old hiP1]
    dsimp only [sP1]; rw [getElem?_append_old hiS]; exact hpre i hi
  · intro i occ hge hget r' p'
    by_cases hi1 : i < s.history.length
    · have hiP1 : i < sP1.history.length := by simp [sP1]; omega
      dsimp only [sP2] at hget; rw [getElem?_append_old hiP1] at hget
      dsimp only [sP1] at hget; rw [getElem?_append_old hi1] at hget
      exact hnoC i occ hge hget r' p'
    · by_cases hi2 : i = s.history.length
      · subst hi2
        have hiP1 : s.history.length < sP1.history.length := by simp [sP1]
        dsimp only [sP2] at hget; rw [getElem?_append_old hiP1] at hget
        dsimp only [sP1] at hget; rw [getElem?_append_new] at hget
        cases Option.some.inj hget; simp [Occurrence.program?, prod_ne_cons]
      · have hi3 : i = sP1.history.length := by
          have hl := (List.getElem?_eq_some_iff.mp hget).1; simp [sP2, sP1] at hl ⊢; omega
        subst hi3; dsimp only [sP2] at hget; rw [getElem?_append_new] at hget
        cases Option.some.inj hget; simp [Occurrence.program?, prod_ne_cons]
  · dsimp only [sP2, sP1]; rw [L.cells.read_same, hgd, h0Read]
  · intro r' ch' hne
    have hng : gemmDoneCell r' ch' ≠ gemmDoneCell r.val 0 := by
      intro heq; simp only [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at heq
      exact hne ⟨heq.1, heq.2.2⟩
    refine ⟨?_, ?_⟩
    · dsimp only [sP2, sP1]; rw [L.cells.read_other _ _ _ _ (by simp [cntCell, gemmDoneCell]), (hoth r' ch' hne).1]
    · dsimp only [sP2, sP1]; rw [L.cells.read_other _ _ _ _ hng, (hoth r' ch' hne).2]
  · intro r' ch'
    dsimp only [sP2, sP1]; rw [L.cells.read_other _ _ _ _ (by simp [topkDoneCell, gemmDoneCell]), htd r' ch']
  · intro r' t' ch' p'
    dsimp only [sP2, sP1]; rw [L.cells.read_other _ _ _ _ (by simp [reduceCell, gemmDoneCell]), hred r' t' ch' p']
  · intro r'
    change Counter.value L.initialCount ((sP1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r') = _
    rw [barVal_append_issued_none _ _ _ _ _ (by simp [prodPublishEmit, Event.bump?])]
    change Counter.value L.initialCount ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r') = _
    rw [barVal_append_seg, hbar r']
  · intro a ha
    have hne : a ≠ prod g r (chZero g) kLast := ha kLast
    dsimp only [sP2, sP1]; rw [Function.update_of_ne hne, Function.update_of_ne hne]; exact hpcO a ha

/-- Reusable prefix builder: runs all `g.P` consumers on rank `r` through `gemmWait`,
`localReduce`, and `preArr` (bumping `gridBar r` from `0` to `g.P`) under any `cfg` with
`withPreBarrier = true`. Leaves every other rank's PCs, `gemmDoneCell`, `topkDoneCell`, and
`gridBar` untouched. -/
private theorem neg_run_rank_preArr {g : Geo} {cfg : LaunchCfg} {inp : Inputs g}
    {reach : ShmemReach} {w : CellWrites} (hpreB : cfg.withPreBarrier = true)
    (r : Fin g.R) (s₀ : Config (PC g))
    (hpen₀ : s₀.pending = []) (hn₀ : NoInit s₀.history)
    (hgd₀ : s₀.mem.cell (gemmDoneCell r.val 0) = .of .nat 1)
    (hbar₀ : Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₀.trace (gridBar r) = 0)
    (hpc₀ : ∀ p : Fin g.P, s₀.pc (cons g r p) = some (.ready (.consGemmWait (chZero g)))) :
    ∃ sched s₁,
      Run (multiRankLaunch g cfg inp reach w) s₀ sched s₁ ∧
      s₁.pending = [] ∧ NoInit s₁.history ∧
      Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₁.trace (gridBar r) = g.P ∧
      (∀ r' : Fin g.R, r' ≠ r →
        Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₁.trace (gridBar r') =
          Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₀.trace (gridBar r')) ∧
      (∀ r' ch', s₁.mem.cell (cntCell r' ch') = s₀.mem.cell (cntCell r' ch')) ∧
      (∀ r' ch', s₁.mem.cell (gemmDoneCell r' ch') = s₀.mem.cell (gemmDoneCell r' ch')) ∧
      (∀ r' ch', s₁.mem.cell (topkDoneCell r' ch') = s₀.mem.cell (topkDoneCell r' ch')) ∧
      (∀ r' t' ch' p', r' ≠ r.val →
        s₁.mem.cell (reduceCell g r' t' ch' p') = s₀.mem.cell (reduceCell g r' t' ch' p')) ∧
      (∀ p : Fin g.P, s₁.pc (cons g r p) = some (.ready (.consPreWait (chZero g)))) ∧
      (∀ a, (∀ p : Fin g.P, a ≠ cons g r p) → s₁.pc a = s₀.pc a) := by
  set L := multiRankLaunch g cfg inp reach w
  have hloop : ∀ n ≤ g.P,
      ∃ sched s,
        Run L s₀ sched s ∧ s.pending = [] ∧ NoInit s.history ∧
        Counter.value L.initialCount s.trace (gridBar r) = n ∧
        (∀ r' : Fin g.R, r' ≠ r →
          Counter.value L.initialCount s.trace (gridBar r') =
            Counter.value L.initialCount s₀.trace (gridBar r')) ∧
        (∀ r' ch', s.mem.cell (cntCell r' ch') = s₀.mem.cell (cntCell r' ch')) ∧
        (∀ r' ch', s.mem.cell (gemmDoneCell r' ch') = s₀.mem.cell (gemmDoneCell r' ch')) ∧
        (∀ r' ch', s.mem.cell (topkDoneCell r' ch') = s₀.mem.cell (topkDoneCell r' ch')) ∧
        (∀ r' t' ch' p', r' ≠ r.val →
          s.mem.cell (reduceCell g r' t' ch' p') = s₀.mem.cell (reduceCell g r' t' ch' p')) ∧
        (∀ p : Fin g.P, p.val < n → s.pc (cons g r p) = some (.ready (.consPreWait (chZero g)))) ∧
        (∀ p : Fin g.P, n ≤ p.val → s.pc (cons g r p) = some (.ready (.consGemmWait (chZero g)))) ∧
        (∀ a, (∀ p : Fin g.P, a ≠ cons g r p) → s.pc a = s₀.pc a) := by
    intro n hn
    induction n with
    | zero =>
      refine ⟨[], s₀, Run.nil s₀, hpen₀, hn₀, hbar₀, fun _ _ => rfl, fun _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ _ _ => rfl, fun _ h => by omega,
        fun p _ => hpc₀ p, fun _ _ => rfl⟩
    | succ m ih =>
      obtain ⟨sc, s, hrun, hpen, hnS, hbar, hbarO, hcnt, hgd, htd, hred, hpcLt, hpcGe, hpcO⟩ :=
        ih (Nat.le_of_succ_le hn)
      let p₀ : Fin g.P := ⟨m, hn⟩
      -- 1. consGemmWait seg
      have hs1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hnS (hpcGe p₀ (le_refl _))
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
        (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
      set s1 := ({ s with
        mem := s.mem
        history := s.history ++ [.segment (cons g r p₀)
          (((L.program (cons g r p₀)).segment (.consGemmWait (chZero g))).reads s.mem)
          (((L.program (cons g r p₀)).segment (.consGemmWait (chZero g))).writes s.mem)]
        pc := Function.update s.pc (cons g r p₀)
          ((((L.program (cons g r p₀)).next (.consGemmWait (chZero g)) s.mem).cursor)) } : Config (PC g))
      have hn1 : NoInit s1.history := noInit_append_segment hnS _ _ _
      have hpc1 : s1.pc (cons g r p₀) =
          some (.waiting (consGemmWaitEmit g r p₀ (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
        simp [s1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
      -- 2. consGemmWait fire
      have hgd1 : s1.mem.cell (gemmDoneCell r.val 0) = .of .nat 1 := by
        dsimp only [s1]; rw [hgd r.val 0, hgd₀]
      have h1Read : (MemCell.of .nat 1).readAs .nat = some 1 := rfl
      have hs2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s1)
        hpen hn1 hpc1 rfl
        (by intro _ q _ hm; simp [consGemmWaitEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
            exact accessible_local_global r.val [0, m] "gemm_done_flag" 0)
        (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, chZero, hgd1, h1Read]) rfl)
      set s2 := ({
        mem := s1.mem
        history := s1.history ++ [.issued (cons g r p₀) (consGemmWaitEmit g r p₀ (chZero g))]
        pending := []
        pc := Function.update s1.pc (cons g r p₀) (some (.ready (.consLocalReduce (chZero g)))) } : Config (PC g))
      have hn2 : NoInit s2.history := noInit_append_issued hn1 _ _ (by simp [consGemmWaitEmit])
      have hpc2 : s2.pc (cons g r p₀) = some (.ready (.consLocalReduce (chZero g))) := by
        simp [s2]
      -- 3. consLocalReduce seg
      have hs3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hn2 hpc2
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
        (fun q hq => by
          simp only [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
            Set.mem_union, Set.mem_setOf_eq] at hq
          rcases hq with ⟨_, _, rfl⟩ | ⟨_, rfl⟩
          · exact accessible_local_global r.val [0, m] "grouped_gemm_out" _
          · exact accessible_local_global r.val [0, m] "symm_reduce_buffer" _)
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]; rfl)
      set s3 := ({ s2 with
        mem := writeLocalMap s2.mem (cons g r p₀) "symm_reduce_buffer"
          (consLocalRedVal g r (chZero g) p₀ s2.mem)
        history := s2.history ++ [.segment (cons g r p₀)
          (((L.program (cons g r p₀)).segment (.consLocalReduce (chZero g))).reads s2.mem)
          (((L.program (cons g r p₀)).segment (.consLocalReduce (chZero g))).writes s2.mem)]
        pc := Function.update s2.pc (cons g r p₀)
          ((((L.program (cons g r p₀)).next (.consLocalReduce (chZero g)) s2.mem).cursor)) } : Config (PC g))
      have hn3 : NoInit s3.history := noInit_append_segment hn2 _ _ _
      have hpc3 : s3.pc (cons g r p₀) =
          some (.waiting (consBarArriveEmit g r p₀) [] fun _ => .consPreWait (chZero g)) := by
        simp [s3, L, multiRankLaunch, decodeAgent_cons, consProg, hpreB, Next.cursor]
      -- 4. consBarArriveEmit fire
      have hs4 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        rfl hn3 hpc3 rfl
        (by intro _ q _ hm; simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hm)
        (Fire.bump _ _ (Counter.value L.initialCount s3.trace (gridBar r)) (fun _ => rfl))
      set s4 := ({
        mem := s3.mem
        history := s3.history ++ [.issued (cons g r p₀) (consBarArriveEmit g r p₀)]
        pending := []
        pc := Function.update s3.pc (cons g r p₀) (some (.ready (.consPreWait (chZero g)))) } : Config (PC g))
      have hcell3 : ∀ q : Addr, ¬ (q.space = .global r.val ∧ q.region = "symm_reduce_buffer") →
          s4.mem.cell q = s.mem.cell q := by
        intro q hq; dsimp only [s4, s3, s2, s1]; rw [cons, writeLocalMap_cell _ _ _ _ (plain_red _), if_neg hq]
      have hbar4 : ∀ r' : Fin g.R,
          Counter.value L.initialCount s4.trace (gridBar r') =
            Counter.value L.initialCount s.trace (gridBar r') + if r' = r then 1 else 0 := by
        intro r'
        change Counter.value L.initialCount ((s3.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r') = _
        rw [barVal_append_bar]
        change Counter.value L.initialCount ((s2.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r') + _ = _
        rw [barVal_append_seg]
        change Counter.value L.initialCount ((s1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r') + _ = _
        rw [barVal_append_issued_none _ _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?])]
        change Counter.value L.initialCount ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r') + _ = _
        rw [barVal_append_seg]
      refine ⟨sc ++ [.agent (cons g r p₀), .agent (cons g r p₀), .agent (cons g r p₀), .agent (cons g r p₀)],
        s4, run_append hrun (Run.cons hs1 (Run.cons hs2 (Run.cons hs3 (Run.cons hs4 (Run.nil _))))),
        rfl, noInit_append_issued hn3 _ _ (by simp [consBarArriveEmit]),
        by rw [hbar4 r, if_pos rfl, hbar],
        fun r' hr' => by rw [hbar4 r', if_neg hr', Nat.add_zero, hbarO r' hr'],
        fun r' ch' => by rw [hcell3 _ (by simp [cntCell]), hcnt r' ch'],
        fun r' ch' => by rw [hcell3 _ (by simp [gemmDoneCell]), hgd r' ch'],
        fun r' ch' => by rw [hcell3 _ (by simp [topkDoneCell]), htd r' ch'],
        fun r' t' ch' p' hr' => by
          rw [hcell3 _ (by simp [reduceCell, hr']), hred r' t' ch' p' hr'],
        fun p hp => by
          by_cases hpe : p = p₀
          · subst hpe; simp [s4]
          · have hne : cons g r p ≠ cons g r p₀ := fun heq => hpe (cons_inj heq).2
            dsimp only [s4, s3, s2, s1]
            rw [Function.update_of_ne hne, Function.update_of_ne hne,
              Function.update_of_ne hne, Function.update_of_ne hne]
            have : p.val ≠ m := fun e => hpe (Fin.ext e)
            exact hpcLt p (by omega),
        fun p hp => by
          have hne : cons g r p ≠ cons g r p₀ := fun heq => by
            have : p.val = m := by simpa [p₀] using congrArg Fin.val (cons_inj heq).2
            omega
          dsimp only [s4, s3, s2, s1]
          rw [Function.update_of_ne hne, Function.update_of_ne hne,
            Function.update_of_ne hne, Function.update_of_ne hne]
          exact hpcGe p (Nat.le_of_succ_le hp),
        fun a ha => by
          have hne : a ≠ cons g r p₀ := ha p₀
          dsimp only [s4, s3, s2, s1]
          rw [Function.update_of_ne hne, Function.update_of_ne hne,
            Function.update_of_ne hne, Function.update_of_ne hne]
          exact hpcO a ha⟩
  obtain ⟨sc, s, hrun, hpen, hnS, hbar, hbarO, hcnt, hgd, htd, hred, hpcLt, _, hpcO⟩ :=
    hloop g.P (le_refl _)
  exact ⟨sc, s, hrun, hpen, hnS, hbar, hbarO, hcnt, hgd, htd, hred, fun p => hpcLt p p.isLt, hpcO⟩

/-- Reusable prefix builder: runs CTA `0` on rank `r` from `.consPreWait (chZero g)` through
`preWait` (succeeding since `gridBar r = g.P`) and `consPublish` (`topkDoneCell r 0 := 1`). -/
private theorem neg_run_rank_publish {g : Geo} {cfg : LaunchCfg} {inp : Inputs g}
    {reach : ShmemReach} {w : CellWrites} (r : Fin g.R) (s₀ : Config (PC g))
    (hpen₀ : s₀.pending = []) (hn₀ : NoInit s₀.history)
    (hbar₀ : Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₀.trace (gridBar r) = g.P)
    (hpc₀ : s₀.pc (cons g r (pZero g)) = some (.ready (.consPreWait (chZero g)))) :
    ∃ sched s₁,
      Run (multiRankLaunch g cfg inp reach w) s₀ sched s₁ ∧
      s₁.pending = [] ∧ NoInit s₁.history ∧
      s₁.mem.cell (topkDoneCell r.val 0) = .of .nat 1 ∧
      (∀ r' ch', ¬ (r' = r.val ∧ ch' = 0) →
        s₁.mem.cell (topkDoneCell r' ch') = s₀.mem.cell (topkDoneCell r' ch')) ∧
      (∀ r' ch', s₁.mem.cell (cntCell r' ch') = s₀.mem.cell (cntCell r' ch')) ∧
      (∀ r' ch', s₁.mem.cell (gemmDoneCell r' ch') = s₀.mem.cell (gemmDoneCell r' ch')) ∧
      (∀ r' t' ch' p', s₁.mem.cell (reduceCell g r' t' ch' p') = s₀.mem.cell (reduceCell g r' t' ch' p')) ∧
      (∀ r' : Fin g.R,
        Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₁.trace (gridBar r') =
          Counter.value (multiRankLaunch g cfg inp reach w).initialCount s₀.trace (gridBar r')) ∧
      s₁.pc (cons g r (pZero g)) = some (.ready
        (if 0 < effPollLimit g cfg then .consPoll (chZero g) (rZero g)
         else if cfg.withPostBarrier then .consPostArrive (chZero g)
         else .consAllReduce (chZero g))) ∧
      (∀ a, a ≠ cons g r (pZero g) → s₁.pc a = s₀.pc a) := by
  set L := multiRankLaunch g cfg inp reach w
  -- 1. preWait seg
  have hs1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn₀ hpc₀
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s1 := ({ s₀ with
    mem := s₀.mem
    history := s₀.history ++ [.segment (cons g r (pZero g))
      (((L.program (cons g r (pZero g))).segment (.consPreWait (chZero g))).reads s₀.mem)
      (((L.program (cons g r (pZero g))).segment (.consPreWait (chZero g))).writes s₀.mem)]
    pc := Function.update s₀.pc (cons g r (pZero g))
      ((((L.program (cons g r (pZero g))).next (.consPreWait (chZero g)) s₀.mem).cursor)) } : Config (PC g))
  have hn1 : NoInit s1.history := noInit_append_segment hn₀ _ _ _
  have hpc1 : s1.pc (cons g r (pZero g)) =
      some (.waiting (consBarWaitEmit g r (pZero g) ((2 * 0 + 1) * g.P)) []
        fun _ => .consPublish (chZero g)) := by
    simp [s1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, chZero]
  -- 2. preWait fire
  have hbar1 : Counter.value L.initialCount s1.trace (gridBar r) = g.P := by
    change Counter.value L.initialCount ((s₀.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r) = _
    rw [barVal_append_seg, hbar₀]
  have hs2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s1)
    hpen₀ hn1 hpc1 rfl
    (by intro _ q _ hm; simp [consBarWaitEmit, Event.accesses, gridBar] at hm)
    (Fire.wait _ _ _ _ _ g.P (by change some (Counter.value L.initialCount s1.trace (gridBar r)) = some g.P; rw [hbar1]) (by simp [Cmp.holds]))
  set s2 := ({
    mem := s1.mem
    history := s1.history ++ [.issued (cons g r (pZero g)) (consBarWaitEmit g r (pZero g) ((2 * 0 + 1) * g.P))]
    pending := []
    pc := Function.update s1.pc (cons g r (pZero g)) (some (.ready (.consPublish (chZero g)))) } : Config (PC g))
  have hn2 : NoInit s2.history := noInit_append_issued hn1 _ _ (by simp [consBarWaitEmit])
  have hpc2 : s2.pc (cons g r (pZero g)) = some (.ready (.consPublish (chZero g))) := by simp [s2]
  -- 3. consPublish seg
  have hs3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn2 hpc2
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s3 := ({ s2 with
    mem := s2.mem
    history := s2.history ++ [.segment (cons g r (pZero g))
      (((L.program (cons g r (pZero g))).segment (.consPublish (chZero g))).reads s2.mem)
      (((L.program (cons g r (pZero g))).segment (.consPublish (chZero g))).writes s2.mem)]
    pc := Function.update s2.pc (cons g r (pZero g))
      ((((L.program (cons g r (pZero g))).next (.consPublish (chZero g)) s2.mem).cursor)) } : Config (PC g))
  have hn3 : NoInit s3.history := noInit_append_segment hn2 _ _ _
  have hpc3 : s3.pc (cons g r (pZero g)) =
      some (.waiting (consPublishEmit g r (chZero g)) [] fun _ =>
        if 0 < effPollLimit g cfg then .consPoll (chZero g) (rZero g)
        else if cfg.withPostBarrier then .consPostArrive (chZero g)
        else .consAllReduce (chZero g)) := by
    simp [s3, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
  -- 4. consPublish fire
  have hs4 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    rfl hn3 hpc3 rfl
    (by intro _ q _ hm; simp [consPublishEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_symm_global _ r.val "topk_done_ptr" 0 rfl)
    (Fire.store _ _ _ _)
  set s4 := ({
    mem := L.cells.put s3.mem (topkDoneCell r.val 0) (.of .nat 1)
    history := s3.history ++ [.issued (cons g r (pZero g)) (consPublishEmit g r (chZero g))]
    pending := []
    pc := Function.update s3.pc (cons g r (pZero g)) (some (.ready
      (if 0 < effPollLimit g cfg then .consPoll (chZero g) (rZero g)
       else if cfg.withPostBarrier then .consPostArrive (chZero g)
       else .consAllReduce (chZero g)))) } : Config (PC g))
  refine ⟨[.agent (cons g r (pZero g)), .agent (cons g r (pZero g)),
           .agent (cons g r (pZero g)), .agent (cons g r (pZero g))],
    s4, Run.cons hs1 (Run.cons hs2 (Run.cons hs3 (Run.cons hs4 (Run.nil _)))),
    rfl, noInit_append_issued hn3 _ _ (by simp [consPublishEmit]),
    by dsimp only [s4]; rw [L.cells.read_same], ?_, ?_, ?_, ?_, ?_, by simp [s4], ?_⟩
  · intro r' ch' hne
    have hnt : topkDoneCell r' ch' ≠ topkDoneCell r.val 0 := by
      intro heq; simp only [topkDoneCell, Addr.mk.injEq, Space.global.injEq] at heq
      exact hne ⟨heq.1, heq.2.2⟩
    dsimp only [s4, s3, s2, s1]; rw [L.cells.read_other _ _ _ _ hnt]
  · intro r' ch'; dsimp only [s4, s3, s2, s1]; rw [L.cells.read_other _ _ _ _ (by simp [cntCell, topkDoneCell])]
  · intro r' ch'; dsimp only [s4, s3, s2, s1]; rw [L.cells.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]
  · intro r' t' ch' p'; dsimp only [s4, s3, s2, s1]; rw [L.cells.read_other _ _ _ _ (by simp [reduceCell, topkDoneCell])]
  · intro r'
    change Counter.value L.initialCount ((s3.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r') = _
    rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPublishEmit, Event.bump?])]
    change Counter.value L.initialCount ((s2.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r') = _
    rw [barVal_append_seg]
    change Counter.value L.initialCount ((s1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r') = _
    rw [barVal_append_issued_none _ _ _ _ _ (by simp [consBarWaitEmit, Event.bump?])]
    change Counter.value L.initialCount ((s₀.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r') = _
    rw [barVal_append_seg]
  · intro a hne
    dsimp only [s4, s3, s2, s1]
    rw [Function.update_of_ne hne, Function.update_of_ne hne,
      Function.update_of_ne hne, Function.update_of_ne hne]

/-! #### Negative 1: Missing peer rank wait when `num_ranks > 2` (`pollLimit? = some 2`, `3 ≤ g.R`) -/

/-- **Must-fail multi-rank negative (`3 ≤ g.R`):** polling only the first 2 peers
(`pollLimit? = some 2`, as in a 2-rank-only kernel) is **not** data-race-free for ANY geometry
with `3 ≤ g.R`. Rank `0`'s CTA `0` polls peers `0` and `1`, completes its phase-2 grid barrier,
and executes `consAllReduceSeg` (reading `reduceCell g (g.R - 1) 0 0 0`) before rank `g.R - 1`
has even started; rank `g.R - 1` then runs `consLocalReduceSeg` (writing
`reduceCell g (g.R - 1) 0 0 0`), yielding a signed `DataRace`. -/
theorem missing_peer_wait_not_drf (g : Geo) (hR3 : 3 ≤ g.R) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ¬ DRF (multiRankLaunch g { pollLimit? := some 2 } inp reach w) init := by
  intro hdrf
  let cfg : LaunchCfg := { pollLimit? := some 2 }
  set L := multiRankLaunch g cfg inp reach w
  let r0 := rZero g
  let r1 := rOne g
  let rLast : Fin g.R := ⟨g.R - 1, by omega⟩
  have hLastNe0 : rLast ≠ r0 := fun h => by have := congrArg Fin.val h; simp [rLast, r0, rZero] at this; omega
  have hLastNe1 : rLast ≠ r1 := fun h => by have := congrArg Fin.val h; simp [rLast, r1, rOne] at this; omega
  have h1Ne0 : r1 ≠ r0 := fun h => by have := congrArg Fin.val h; simp [r1, r0, rOne, rZero] at this
  have hEff2 : effPollLimit g cfg = 2 := by simp [effPollLimit, cfg]; omega
  let s0 := L.initial init
  have hpc0_prod : ∀ r ch k, s0.pc (prod g r ch k) = some (.ready (.prodStore ch)) := fun r ch k => by
    simp [s0, Launch.initial, L, multiRankLaunch, decodeAgent_prod]
  have hpc0_cons : ∀ r p, s0.pc (cons g r p) = some (.ready (.consGemmWait (chZero g))) := fun r p => by
    simp [s0, Launch.initial, L, multiRankLaunch, decodeAgent_cons]
  -- 1. Rank 0: producers → preArr → publish (`topkDoneCell 0 0 = 1`)
  obtain ⟨sc1, s1, hr1, hpen1, hn1, _, _, _, hgd1_0, hoth1, htd1, _, hbar1, hpc1⟩ :=
    neg_run_rank_producers (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r0 s0
      rfl noInit_nil (hclr r0 (chZero g)).1 (hclr r0 (chZero g)).2.1 (fun k => hpc0_prod r0 (chZero g) k)
  obtain ⟨sc2, s2, hr2, hpen2, hn2, hbar2_0, hbar2_O, hcnt2, hgd2, htd2, _, hpc2_0, hpc2_O⟩ :=
    neg_run_rank_preArr (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r0 s1
      hpen1 hn1 hgd1_0 (by rw [hbar1 r0]; rfl)
      (fun p => by rw [hpc1 (cons g r0 p) (fun k => (prod_ne_cons r0 (chZero g) k r0 p).symm)]; exact hpc0_cons r0 p)
  obtain ⟨sc3, s3, hr3, hpen3, hn3, htd3_0, htd3_O, hcnt3, hgd3, _, hbar3, hpc3_00, hpc3_O⟩ :=
    neg_run_rank_publish (cfg := cfg) (inp := inp) (reach := reach) (w := w) r0 s2
      hpen2 hn2 hbar2_0 (hpc2_0 (pZero g))
  -- 2. Rank 1: producers → preArr → publish (`topkDoneCell 1 0 = 1`)
  obtain ⟨sc4, s4, hr4, hpen4, hn4, _, _, _, hgd4_1, hoth4, htd4, _, hbar4, hpc4⟩ :=
    neg_run_rank_producers (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r1 s3
      hpen3 hn3
      (by rw [hcnt3, hcnt2, (hoth1 r1.val 0 (by simp [r1, rOne, r0, rZero])).1]; exact (hclr r1 (chZero g)).1)
      (by rw [hgd3, hgd2, (hoth1 r1.val 0 (by simp [r1, rOne, r0, rZero])).2]; exact (hclr r1 (chZero g)).2.1)
      (fun k => by
        rw [hpc3_O _ (prod_ne_cons r1 (chZero g) k r0 (pZero g)),
          hpc2_O _ (fun p => prod_ne_cons r1 (chZero g) k r0 p),
          hpc1 _ (fun k' heq => h1Ne0 (prod_inj heq).1)]
        exact hpc0_prod r1 (chZero g) k)
  obtain ⟨sc5, s5, hr5, hpen5, hn5, hbar5_1, hbar5_O, hcnt5, hgd5, htd5, _, hpc5_1, hpc5_O⟩ :=
    neg_run_rank_preArr (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r1 s4
      hpen4 hn4 hgd4_1 (by rw [hbar4 r1, hbar3 r1, hbar2_O r1 h1Ne0, hbar1 r1]; rfl)
      (fun p => by
        rw [hpc4 _ (fun k => (prod_ne_cons r1 (chZero g) k r1 p).symm),
          hpc3_O _ (fun heq => h1Ne0 (cons_inj heq).1),
          hpc2_O _ (fun p' heq => h1Ne0 (cons_inj heq).1),
          hpc1 _ (fun k => (prod_ne_cons r0 (chZero g) k r1 p).symm)]
        exact hpc0_cons r1 p)
  obtain ⟨sc6, s6, hr6, hpen6, hn6, htd6_1, htd6_O, hcnt6, hgd6, _, hbar6, _, hpc6_O⟩ :=
    neg_run_rank_publish (cfg := cfg) (inp := inp) (reach := reach) (w := w) r1 s5
      hpen5 hn5 hbar5_1 (hpc5_1 (pZero g))
  -- 3. On rank 0, CTA 0 polls peer 0 and peer 1 ONLY (pollLimit? = some 2 → advances to consPostArrive!)
  have hpc6_00 : s6.pc (cons g r0 (pZero g)) = some (.ready (.consPoll (chZero g) r0)) := by
    rw [hpc6_O _ (fun heq => h1Ne0 (cons_inj heq).1.symm),
      hpc5_O _ (fun p' heq => h1Ne0 (cons_inj heq).1.symm),
      hpc4 _ (fun k => (prod_ne_cons r1 (chZero g) k r0 (pZero g)).symm), hpc3_00]
    simp [hEff2, r0]
  have htd6_0 : s6.mem.cell (topkDoneCell 0 0) = .of .nat 1 := by
    rw [htd6_O 0 0 (by simp [r1, rOne]), htd5 0 0, htd4 0 0]; exact htd3_0
  have h1Read : (MemCell.of .nat 1).readAs .nat = some 1 := rfl
  -- Poll peer 0 (seg + fire)
  have hp0_1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn6 hpc6_00 (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s7a := ({ s6 with
    mem := s6.mem
    history := s6.history ++ [.segment (cons g r0 (pZero g))
      (((L.program (cons g r0 (pZero g))).segment (.consPoll (chZero g) r0)).reads s6.mem)
      (((L.program (cons g r0 (pZero g))).segment (.consPoll (chZero g) r0)).writes s6.mem)]
    pc := Function.update s6.pc (cons g r0 (pZero g))
      ((((L.program (cons g r0 (pZero g))).next (.consPoll (chZero g) r0) s6.mem).cursor)) } : Config (PC g))
  have hn7a : NoInit s7a.history := noInit_append_segment hn6 _ _ _
  have hpc7a : s7a.pc (cons g r0 (pZero g)) =
      some (.waiting (consPollEmit g r0 (chZero g) r0) [] fun _ => .consPoll (chZero g) r1) := by
    simp [s7a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, hEff2, r0, r1, rZero, rOne]
  have hp0_2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s7a)
    hpen6 hn7a hpc7a rfl
    (by intro _ q _ hm; simp [consPollEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_symm_global _ 0 "topk_done_ptr" 0 rfl)
    (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, s7a, chZero, htd6_0, h1Read, r0, rZero]) rfl)
  set s7b := ({
    mem := s7a.mem
    history := s7a.history ++ [.issued (cons g r0 (pZero g)) (consPollEmit g r0 (chZero g) r0)]
    pending := []
    pc := Function.update s7a.pc (cons g r0 (pZero g)) (some (.ready (.consPoll (chZero g) r1))) } : Config (PC g))
  have hn7b : NoInit s7b.history := noInit_append_issued hn7a _ _ (by simp [consPollEmit])
  have hpc7b : s7b.pc (cons g r0 (pZero g)) = some (.ready (.consPoll (chZero g) r1)) := by simp [s7b]
  -- Poll peer 1 (seg + fire) → jumps to `.consPostArrive (chZero g)` because `1 + 1 < 2` is FALSE!
  have hp1_1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn7b hpc7b (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s7c := ({ s7b with
    mem := s7b.mem
    history := s7b.history ++ [.segment (cons g r0 (pZero g))
      (((L.program (cons g r0 (pZero g))).segment (.consPoll (chZero g) r1)).reads s7b.mem)
      (((L.program (cons g r0 (pZero g))).segment (.consPoll (chZero g) r1)).writes s7b.mem)]
    pc := Function.update s7b.pc (cons g r0 (pZero g))
      ((((L.program (cons g r0 (pZero g))).next (.consPoll (chZero g) r1) s7b.mem).cursor)) } : Config (PC g))
  have hn7c : NoInit s7c.history := noInit_append_segment hn7b _ _ _
  have hpc7c : s7c.pc (cons g r0 (pZero g)) =
      some (.waiting (consPollEmit g r0 (chZero g) r1) [] fun _ => .consPostArrive (chZero g)) := by
    simp [s7c, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, hEff2, cfg, r1, rOne]
  have hp1_2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    rfl hn7c hpc7c rfl
    (by intro _ q _ hm; simp [consPollEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_symm_global _ 1 "topk_done_ptr" 0 rfl)
    (Fire.wait _ _ _ _ _ 1 (by
      change (s6.mem.cell (topkDoneCell 1 0)).readAs .nat = some 1
      rw [show (1 : Nat) = r1.val from rfl, htd6_1]; exact h1Read) rfl)
  set s7 := ({
    mem := s7c.mem
    history := s7c.history ++ [.issued (cons g r0 (pZero g)) (consPollEmit g r0 (chZero g) r1)]
    pending := []
    pc := Function.update s7c.pc (cons g r0 (pZero g)) (some (.ready (.consPostArrive (chZero g)))) } : Config (PC g))
  have hn7 : NoInit s7.history := noInit_append_issued hn7c _ _ (by simp [consPollEmit])
  have hbar7_0 : Counter.value L.initialCount s7.trace (gridBar r0) = g.P := by
    change Counter.value L.initialCount ((s7c.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r0) = _
    rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPollEmit, Event.bump?])]
    change Counter.value L.initialCount ((s7b.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r0) = _
    rw [barVal_append_seg]
    change Counter.value L.initialCount ((s7a.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r0) = _
    rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPollEmit, Event.bump?])]
    change Counter.value L.initialCount ((s6.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r0) = _
    rw [barVal_append_seg, hbar6 r0, hbar5_O r0 h1Ne0.symm, hbar4 r0, hbar3 r0, hbar2_0]
  -- 4. All CTAs on rank 0 complete phase-2 arrival (`gridBar 0` goes `g.P → 2 * g.P`)
  have hpostLoop : ∀ n ≤ g.P,
      ∃ sc s,
        Run L s7 sc s ∧ s.pending = [] ∧ NoInit s.history ∧
        Counter.value L.initialCount s.trace (gridBar r0) = g.P + n ∧
        (∀ r' ch', s.mem.cell (cntCell r' ch') = s7.mem.cell (cntCell r' ch')) ∧
        (∀ r' ch', s.mem.cell (gemmDoneCell r' ch') = s7.mem.cell (gemmDoneCell r' ch')) ∧
        (∀ p : Fin g.P, p.val < n → s.pc (cons g r0 p) = some (.ready (.consPostWait (chZero g)))) ∧
        (∀ p : Fin g.P, n ≤ p.val →
          s.pc (cons g r0 p) = some (.ready (if p = pZero g then .consPostArrive (chZero g) else .consPreWait (chZero g)))) ∧
        (∀ a, (∀ p : Fin g.P, a ≠ cons g r0 p) → s.pc a = s7.pc a) := by
    intro n hn
    induction n with
    | zero =>
      refine ⟨[], s7, Run.nil s7, rfl, hn7, by simpa using hbar7_0, fun _ _ => rfl, fun _ _ => rfl,
        fun _ h => by omega, fun p _ => ?_, fun _ _ => rfl⟩
      by_cases hp0 : p = pZero g
      · subst hp0; simp [s7]
      · have hne : cons g r0 p ≠ cons g r0 (pZero g) := fun heq => hp0 (cons_inj heq).2
        simp only [if_neg hp0, s7, s7c, s7b, s7a]
        rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne,
          hpc6_O _ (fun heq => h1Ne0 (cons_inj heq).1.symm),
          hpc5_O _ (fun p' heq => h1Ne0 (cons_inj heq).1.symm),
          hpc4 _ (fun k => (prod_ne_cons r1 (chZero g) k r0 p).symm),
          hpc3_O _ hne, hpc2_0 p]
    | succ m ih =>
      obtain ⟨sc, s, hrun, hpen, hnS, hbar, hcnt, hgd, hpcLt, hpcGe, hpcO⟩ := ih (Nat.le_of_succ_le hn)
      let p₀ : Fin g.P := ⟨m, hn⟩
      -- Bring p₀ to `.consPostArrive (chZero g)` (already there if m = 0; else run preWait seg + fire)
      have htoPostArr : ∃ scA sA,
          Run L s scA sA ∧ sA.pending = [] ∧ NoInit sA.history ∧
          Counter.value L.initialCount sA.trace (gridBar r0) = g.P + m ∧
          sA.mem = s.mem ∧
          sA.pc (cons g r0 p₀) = some (.ready (.consPostArrive (chZero g))) ∧
          (∀ a, a ≠ cons g r0 p₀ → sA.pc a = s.pc a) := by
        by_cases hm0 : p₀ = pZero g
        · exact ⟨[], s, Run.nil s, hpen, hnS, hbar, rfl,
            by simpa [hm0] using hpcGe p₀ (le_refl _), fun _ _ => rfl⟩
        · have hpcPre : s.pc (cons g r0 p₀) = some (.ready (.consPreWait (chZero g))) := by
            simpa [hm0] using hpcGe p₀ (le_refl _)
          have ha1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
            hnS hpcPre (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
            (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
            (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
          set sA1 := ({ s with
            mem := s.mem
            history := s.history ++ [.segment (cons g r0 p₀)
              (((L.program (cons g r0 p₀)).segment (.consPreWait (chZero g))).reads s.mem)
              (((L.program (cons g r0 p₀)).segment (.consPreWait (chZero g))).writes s.mem)]
            pc := Function.update s.pc (cons g r0 p₀)
              ((((L.program (cons g r0 p₀)).next (.consPreWait (chZero g)) s.mem).cursor)) } : Config (PC g))
          have hnA1 : NoInit sA1.history := noInit_append_segment hnS _ _ _
          have hpcA1 : sA1.pc (cons g r0 p₀) =
              some (.waiting (consBarWaitEmit g r0 p₀ ((2 * 0 + 1) * g.P)) [] fun _ => .consPostArrive (chZero g)) := by
            simp [sA1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, hm0, cfg, chZero]
          have hbarA1 : Counter.value L.initialCount sA1.trace (gridBar r0) = g.P + m := by
            change Counter.value L.initialCount ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r0) = _
            rw [barVal_append_seg, hbar]
          have ha2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := sA1)
            hpen hnA1 hpcA1 rfl
            (by intro _ q _ hm; simp [consBarWaitEmit, Event.accesses, gridBar] at hm)
            (Fire.wait _ _ _ _ _ (g.P + m)
              (by change some (Counter.value L.initialCount sA1.trace (gridBar r0)) = some (g.P + m); rw [hbarA1])
              (by simp [Cmp.holds]))
          set sA2 := ({
            mem := sA1.mem
            history := sA1.history ++ [.issued (cons g r0 p₀) (consBarWaitEmit g r0 p₀ ((2 * 0 + 1) * g.P))]
            pending := []
            pc := Function.update sA1.pc (cons g r0 p₀) (some (.ready (.consPostArrive (chZero g)))) } : Config (PC g))
          refine ⟨[.agent (cons g r0 p₀), .agent (cons g r0 p₀)], sA2,
            Run.cons ha1 (Run.cons ha2 (Run.nil _)), rfl,
            noInit_append_issued hnA1 _ _ (by simp [consBarWaitEmit]), ?_, rfl, by simp [sA2],
            fun a hne => by dsimp only [sA2, sA1]; rw [Function.update_of_ne hne, Function.update_of_ne hne]⟩
          change Counter.value L.initialCount ((sA1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r0) = _
          rw [barVal_append_issued_none _ _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), hbarA1]
      obtain ⟨scA, sA, hrA, hpenA, hnA, hbarA, hmemA, hpcA, hpcAO⟩ := htoPostArr
      -- Now run consPostArrive (seg + fire)
      have hb1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hnA hpcA (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
        (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
      set sB1 := ({ sA with
        mem := sA.mem
        history := sA.history ++ [.segment (cons g r0 p₀)
          (((L.program (cons g r0 p₀)).segment (.consPostArrive (chZero g))).reads sA.mem)
          (((L.program (cons g r0 p₀)).segment (.consPostArrive (chZero g))).writes sA.mem)]
        pc := Function.update sA.pc (cons g r0 p₀)
          ((((L.program (cons g r0 p₀)).next (.consPostArrive (chZero g)) sA.mem).cursor)) } : Config (PC g))
      have hnB1 : NoInit sB1.history := noInit_append_segment hnA _ _ _
      have hpcB1 : sB1.pc (cons g r0 p₀) =
          some (.waiting (consBarArriveEmit g r0 p₀) [] fun _ => .consPostWait (chZero g)) := by
        simp [sB1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
      have hb2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := sB1)
        hpenA hnB1 hpcB1 rfl
        (by intro _ q _ hm; simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hm)
        (Fire.bump _ _ (Counter.value L.initialCount sB1.trace (gridBar r0)) (fun _ => rfl))
      set sB2 := ({
        mem := sB1.mem
        history := sB1.history ++ [.issued (cons g r0 p₀) (consBarArriveEmit g r0 p₀)]
        pending := []
        pc := Function.update sB1.pc (cons g r0 p₀) (some (.ready (.consPostWait (chZero g)))) } : Config (PC g))
      refine ⟨sc ++ scA ++ [.agent (cons g r0 p₀), .agent (cons g r0 p₀)], sB2,
        run_append (run_append hrun hrA) (Run.cons hb1 (Run.cons hb2 (Run.nil _))), rfl,
        noInit_append_issued hnB1 _ _ (by simp [consBarArriveEmit]), ?_,
        fun r' ch' => by dsimp only [sB2, sB1]; rw [hmemA, hcnt r' ch'],
        fun r' ch' => by dsimp only [sB2, sB1]; rw [hmemA, hgd r' ch'],
        fun p hp => by
          by_cases hpe : p = p₀
          · subst hpe; simp [sB2]
          · have hne : cons g r0 p ≠ cons g r0 p₀ := fun heq => hpe (cons_inj heq).2
            dsimp only [sB2, sB1]; rw [Function.update_of_ne hne, Function.update_of_ne hne, hpcAO _ hne]
            have : p.val ≠ m := fun e => hpe (Fin.ext e); exact hpcLt p (by omega),
        fun p hp => by
          have hne : cons g r0 p ≠ cons g r0 p₀ := fun heq => by
            have : p.val = m := by simpa [p₀] using congrArg Fin.val (cons_inj heq).2
            omega
          dsimp only [sB2, sB1]; rw [Function.update_of_ne hne, Function.update_of_ne hne, hpcAO _ hne]
          exact hpcGe p (Nat.le_of_succ_le hp),
        fun a ha => by
          have hne : a ≠ cons g r0 p₀ := ha p₀
          dsimp only [sB2, sB1]; rw [Function.update_of_ne hne, Function.update_of_ne hne, hpcAO _ hne]
          exact hpcO a ha⟩
      change Counter.value L.initialCount ((sB1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r0) = _
      rw [barVal_append_bar, if_pos rfl]
      change Counter.value L.initialCount ((sA.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r0) + 1 = _
      rw [barVal_append_seg, hbarA]; omega
  obtain ⟨sc8, s8, hr8, hpen8, hn8, hbar8, hcnt8, hgd8, hpc8_0, _, hpc8_O⟩ := hpostLoop g.P (le_refl _)
  -- 5. On rank 0, CTA 0 passes postWait and executes `consAllReduceSeg` at index `iRace`!
  have hpw1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn8 (hpc8_0 (pZero g) g.hP)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s9a := ({ s8 with
    mem := s8.mem
    history := s8.history ++ [.segment (cons g r0 (pZero g))
      (((L.program (cons g r0 (pZero g))).segment (.consPostWait (chZero g))).reads s8.mem)
      (((L.program (cons g r0 (pZero g))).segment (.consPostWait (chZero g))).writes s8.mem)]
    pc := Function.update s8.pc (cons g r0 (pZero g))
      ((((L.program (cons g r0 (pZero g))).next (.consPostWait (chZero g)) s8.mem).cursor)) } : Config (PC g))
  have hn9a : NoInit s9a.history := noInit_append_segment hn8 _ _ _
  have hpc9a : s9a.pc (cons g r0 (pZero g)) =
      some (.waiting (consBarWaitEmit g r0 (pZero g) ((2 * 0 + 2) * g.P)) [] fun _ => .consAllReduce (chZero g)) := by
    simp [s9a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, cfg, chZero]
  have hbar9a : Counter.value L.initialCount s9a.trace (gridBar r0) = g.P + g.P := by
    change Counter.value L.initialCount ((s8.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r0) = _
    rw [barVal_append_seg, hbar8]
  have hpw2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s9a)
    hpen8 hn9a hpc9a rfl
    (by intro _ q _ hm; simp [consBarWaitEmit, Event.accesses, gridBar] at hm)
    (Fire.wait _ _ _ _ _ (g.P + g.P)
      (by change some (Counter.value L.initialCount s9a.trace (gridBar r0)) = some (g.P + g.P); rw [hbar9a])
      (by simp [Cmp.holds]; omega))
  set s9b := ({
    mem := s9a.mem
    history := s9a.history ++ [.issued (cons g r0 (pZero g)) (consBarWaitEmit g r0 (pZero g) ((2 * 0 + 2) * g.P))]
    pending := []
    pc := Function.update s9a.pc (cons g r0 (pZero g)) (some (.ready (.consAllReduce (chZero g)))) } : Config (PC g))
  have hn9b : NoInit s9b.history := noInit_append_issued hn9a _ _ (by simp [consBarWaitEmit])
  have hpc9b : s9b.pc (cons g r0 (pZero g)) = some (.ready (.consAllReduce (chZero g))) := by simp [s9b]
  -- Execute `consAllReduce (chZero g)` on `cons g r0 (pZero g)` at index `iRace = s9b.history.length`!
  have har := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn9b hpc9b
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg])
    (fun q hq => by
      simp only [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨peer, _, rfl⟩ | ⟨_, rfl⟩
      · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
      · exact accessible_local_global 0 [0, 0] "symm_output_buffer" _)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg]; rfl)
  set s9 := ({ s9b with
    mem := writeLocalMap s9b.mem (cons g r0 (pZero g)) "symm_output_buffer"
      (consAllReduceVal g (chZero g) (pZero g) s9b.mem)
    history := s9b.history ++ [.segment (cons g r0 (pZero g))
      (((L.program (cons g r0 (pZero g))).segment (.consAllReduce (chZero g))).reads s9b.mem)
      (((L.program (cons g r0 (pZero g))).segment (.consAllReduce (chZero g))).writes s9b.mem)]
    pc := Function.update s9b.pc (cons g r0 (pZero g))
      ((((L.program (cons g r0 (pZero g))).next (.consAllReduce (chZero g)) s9b.mem).cursor)) } : Config (PC g))
  have hn9 : NoInit s9.history := noInit_append_segment hn9b _ _ _
  let iRace := s9b.history.length
  have hiRace_lt : iRace < s9.history.length := by simp [iRace, s9]
  -- 6. NEVER step `cons g r0 (pZero g)` again! Run rank `rLast` producers + `cons g rLast 0` localReduce!
  have hcell9 : ∀ q : Addr, q.region ≠ "symm_output_buffer" → s9.mem.cell q = s8.mem.cell q := by
    intro q hq; dsimp only [s9, s9b, s9a]; rw [cons, writeLocalMap_cell _ _ _ _ (plain_out _), if_neg (fun hc => hq hc.2)]
  have hpc9_other : ∀ a, (∀ p : Fin g.P, a ≠ cons g r0 p) → s9.pc a = s7.pc a := by
    intro a ha
    have hne : a ≠ cons g r0 (pZero g) := ha (pZero g)
    dsimp only [s9, s9b, s9a]
    rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne, hpc8_O a ha]
  obtain ⟨sc10, s10, hr10, hpen10, hn10, hlen10, hpre10, hnoC10, hgd10_L, _, _, _, _, hpc10⟩ :=
    neg_run_rank_producers (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl rLast s9
      rfl hn9
      (by rw [hcell9 _ (by simp [cntCell]), hcnt8]
          dsimp only [s7, s7c, s7b, s7a]
          rw [hcnt6, hcnt5, (hoth4 rLast.val 0 (by simp [rLast, r1, rOne]; omega)).1, hcnt3, hcnt2,
            (hoth1 rLast.val 0 (by simp [rLast, r0, rZero]; omega)).1]
          exact (hclr rLast (chZero g)).1)
      (by rw [hcell9 _ (by simp [gemmDoneCell]), hgd8]
          dsimp only [s7, s7c, s7b, s7a]
          rw [hgd6, hgd5, (hoth4 rLast.val 0 (by simp [rLast, r1, rOne]; omega)).2, hgd3, hgd2,
            (hoth1 rLast.val 0 (by simp [rLast, r0, rZero]; omega)).2]
          exact (hclr rLast (chZero g)).2.1)
      (fun k => by
        rw [hpc9_other _ (fun p => prod_ne_cons rLast (chZero g) k r0 p)]
        dsimp only [s7, s7c, s7b, s7a]
        have hn00 := prod_ne_cons rLast (chZero g) k r0 (pZero g)
        rw [Function.update_of_ne hn00, Function.update_of_ne hn00, Function.update_of_ne hn00,
          Function.update_of_ne hn00,
          hpc6_O _ (prod_ne_cons rLast (chZero g) k r1 (pZero g)),
          hpc5_O _ (fun p => prod_ne_cons rLast (chZero g) k r1 p),
          hpc4 _ (fun k' heq => hLastNe1 (prod_inj heq).1),
          hpc3_O _ hn00, hpc2_O _ (fun p => prod_ne_cons rLast (chZero g) k r0 p),
          hpc1 _ (fun k' heq => hLastNe0 (prod_inj heq).1)]
        exact hpc0_prod rLast (chZero g) k)
  -- Step `cons g rLast (pZero g)` through gemmWait (seg + fire) → localReduce (seg) at `jRace > iRace`!
  have hpc10_L0 : s10.pc (cons g rLast (pZero g)) = some (.ready (.consGemmWait (chZero g))) := by
    rw [hpc10 _ (fun k => (prod_ne_cons rLast (chZero g) k rLast (pZero g)).symm),
      hpc9_other _ (fun p heq => hLastNe0 (cons_inj heq).1)]
    dsimp only [s7, s7c, s7b, s7a]
    have hne0 : cons g rLast (pZero g) ≠ cons g r0 (pZero g) := fun heq => hLastNe0 (cons_inj heq).1
    rw [Function.update_of_ne hne0, Function.update_of_ne hne0, Function.update_of_ne hne0,
      Function.update_of_ne hne0,
      hpc6_O _ (fun heq => hLastNe1 (cons_inj heq).1),
      hpc5_O _ (fun p heq => hLastNe1 (cons_inj heq).1),
      hpc4 _ (fun k => (prod_ne_cons r1 (chZero g) k rLast (pZero g)).symm),
      hpc3_O _ hne0, hpc2_O _ (fun p heq => hLastNe0 (cons_inj heq).1),
      hpc1 _ (fun k => (prod_ne_cons r0 (chZero g) k rLast (pZero g)).symm)]
    exact hpc0_cons rLast (pZero g)
  have hl1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn10 hpc10_L0 (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s11a := ({ s10 with
    mem := s10.mem
    history := s10.history ++ [.segment (cons g rLast (pZero g))
      (((L.program (cons g rLast (pZero g))).segment (.consGemmWait (chZero g))).reads s10.mem)
      (((L.program (cons g rLast (pZero g))).segment (.consGemmWait (chZero g))).writes s10.mem)]
    pc := Function.update s10.pc (cons g rLast (pZero g))
      ((((L.program (cons g rLast (pZero g))).next (.consGemmWait (chZero g)) s10.mem).cursor)) } : Config (PC g))
  have hn11a : NoInit s11a.history := noInit_append_segment hn10 _ _ _
  have hpc11a : s11a.pc (cons g rLast (pZero g)) =
      some (.waiting (consGemmWaitEmit g rLast (pZero g) (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
    simp [s11a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
  have hl2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s11a)
    hpen10 hn11a hpc11a rfl
    (by intro _ q _ hm; simp [consGemmWaitEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_local_global rLast.val [0, 0] "gemm_done_flag" 0)
    (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, s11a, chZero, hgd10_L, h1Read]) rfl)
  set s11b := ({
    mem := s11a.mem
    history := s11a.history ++ [.issued (cons g rLast (pZero g)) (consGemmWaitEmit g rLast (pZero g) (chZero g))]
    pending := []
    pc := Function.update s11a.pc (cons g rLast (pZero g)) (some (.ready (.consLocalReduce (chZero g)))) } : Config (PC g))
  have hn11b : NoInit s11b.history := noInit_append_issued hn11a _ _ (by simp [consGemmWaitEmit])
  have hpc11b : s11b.pc (cons g rLast (pZero g)) = some (.ready (.consLocalReduce (chZero g))) := by simp [s11b]
  have hl3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn11b hpc11b
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
    (fun q hq => by
      simp only [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨_, _, rfl⟩ | ⟨_, rfl⟩
      · exact accessible_local_global rLast.val [0, 0] "grouped_gemm_out" _
      · exact accessible_local_global rLast.val [0, 0] "symm_reduce_buffer" _)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]; rfl)
  set sFin := ({ s11b with
    mem := writeLocalMap s11b.mem (cons g rLast (pZero g)) "symm_reduce_buffer"
      (consLocalRedVal g rLast (chZero g) (pZero g) s11b.mem)
    history := s11b.history ++ [.segment (cons g rLast (pZero g))
      (((L.program (cons g rLast (pZero g))).segment (.consLocalReduce (chZero g))).reads s11b.mem)
      (((L.program (cons g rLast (pZero g))).segment (.consLocalReduce (chZero g))).writes s11b.mem)]
    pc := Function.update s11b.pc (cons g rLast (pZero g))
      ((((L.program (cons g rLast (pZero g))).next (.consLocalReduce (chZero g)) s11b.mem).cursor)) } : Config (PC g))
  -- Combine full run from `L.initial init` to `sFin`
  have hrunFin : ∃ sched, Run L s0 sched sFin :=
    ⟨_, run_append (run_append (run_append (run_append (run_append (run_append
      (run_append (run_append hr1 hr2) hr3)
      (run_append (run_append hr4 hr5) hr6))
      (Run.cons hp0_1 (Run.cons hp0_2 (Run.cons hp1_1 (Run.cons hp1_2 (Run.nil _))))))
      hr8) (Run.cons hpw1 (Run.cons hpw2 (Run.cons har (Run.nil _)))))
      hr10) (Run.cons hl1 (Run.cons hl2 (Run.cons hl3 (Run.nil _))))⟩
  obtain ⟨schedFin, hRun⟩ := hrunFin
  -- Witness `DataRace L sFin.history` at `(iRace, jRace)` on `reduceCell g rLast.val 0 0 0`!
  let jRace := s11b.history.length
  let qRace := reduceCell g rLast.val 0 0 0
  have hij : iRace < jRace := by simp [iRace, jRace, s11b, s11a]; omega
  have hgetI : sFin.history[iRace]? = some (.segment (cons g r0 (pZero g))
      (((L.program (cons g r0 (pZero g))).segment (.consAllReduce (chZero g))).reads s9b.mem)
      (((L.program (cons g r0 (pZero g))).segment (.consAllReduce (chZero g))).writes s9b.mem)) := by
    have h1 : iRace < s11b.history.length := by simp [iRace, s11b, s11a]; omega
    have h2 : iRace < s11a.history.length := by simp [iRace, s11a]; omega
    have h3 : iRace < s10.history.length := by omega
    dsimp only [sFin]; rw [getElem?_append_old h1]
    dsimp only [s11b]; rw [getElem?_append_old h2]
    dsimp only [s11a]; rw [getElem?_append_old h3, hpre10 iRace hiRace_lt]
    dsimp only [s9]; exact getElem?_append_new s9b.history _
  have hgetJ : sFin.history[jRace]? = some (.segment (cons g rLast (pZero g))
      (((L.program (cons g rLast (pZero g))).segment (.consLocalReduce (chZero g))).reads s11b.mem)
      (((L.program (cons g rLast (pZero g))).segment (.consLocalReduce (chZero g))).writes s11b.mem)) := by
    dsimp only [sFin, jRace]; exact getElem?_append_new s11b.history _
  have hlastI : ∀ k y, iRace < k → sFin.history[k]? = some y → y.program? ≠ some (cons g r0 (pZero g)) := by
    intro k y hk hget
    have hneL : cons g rLast (pZero g) ≠ cons g r0 (pZero g) := fun heq => hLastNe0 (cons_inj heq).1
    by_cases h1 : k < s10.history.length
    · have h2 : k < s11a.history.length := by simp [s11a]; omega
      have h3 : k < s11b.history.length := by simp [s11b, s11a]; omega
      dsimp only [sFin] at hget; rw [getElem?_append_old h3] at hget
      dsimp only [s11b] at hget; rw [getElem?_append_old h2] at hget
      dsimp only [s11a] at hget; rw [getElem?_append_old h1] at hget
      have hge9 : s9.history.length ≤ k := by simp [s9, iRace] at hk ⊢; omega
      exact hnoC10 k y hge9 hget r0 (pZero g)
    · by_cases h2 : k = s10.history.length
      · subst h2
        have h3 : s10.history.length < s11a.history.length := by simp [s11a]
        have h4 : s10.history.length < s11b.history.length := by simp [s11b, s11a]
        dsimp only [sFin] at hget; rw [getElem?_append_old h4] at hget
        dsimp only [s11b] at hget; rw [getElem?_append_old h3] at hget
        dsimp only [s11a] at hget; rw [getElem?_append_new] at hget
        cases Option.some.inj hget; simp [Occurrence.program?, hneL]
      · by_cases h3 : k = s11a.history.length
        · subst h3
          have h4 : s11a.history.length < s11b.history.length := by simp [s11b]
          dsimp only [sFin] at hget; rw [getElem?_append_old h4] at hget
          dsimp only [s11b] at hget; rw [getElem?_append_new] at hget
          cases Option.some.inj hget; simp [Occurrence.program?, hneL]
        · have h4 : k = s11b.history.length := by
            have hl := (List.getElem?_eq_some_iff.mp hget).1
            simp [sFin, s11b, s11a] at hl h1 h2 h3 ⊢; omega
          subst h4; dsimp only [sFin] at hget; rw [getElem?_append_new] at hget
          cases Option.some.inj hget; simp [Occurrence.program?, hneL]
  refine hdrf schedFin sFin hRun
    ⟨iRace, jRace, _, _, qRace, .load, .store, .plain, .plain, hij, hgetI, hgetJ, ?_, ?_,
     Or.inr rfl, by simp [Mode.AtomicFor], no_hb_from_final_segment hgetI hlastI⟩
  · simp only [seg_access_simp, true_and]; left
    simp only [L, multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg, Set.mem_setOf_eq]
    exact ⟨rLast, tZero g, rfl⟩
  · simp only [seg_access_simp, true_and]; right
    simp only [L, multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg, Set.mem_setOf_eq]
    exact ⟨tZero g, rfl⟩

/-! #### Negative 2: Omitted post-poll grid barrier (`withPostBarrier = false`, `2 ≤ g.P`) -/

/-- **Must-fail grid-barrier negative (`2 ≤ g.P`):** omitting the phase-2 cooperative grid barrier
(`withPostBarrier = false`) is **not** data-race-free for ANY geometry with `2 ≤ g.P`. On rank `0`,
CTA `1` passes the phase-1 barrier and jumps directly to `consAllReduceSeg` (reading
`reduceCell g 1 0 0 1`) without waiting for CTA `0`'s cross-rank poll of rank `1`; rank `1`'s
CTA `1` then writes `reduceCell g 1 0 0 1`, yielding a signed `DataRace`. -/
theorem no_post_barrier_not_drf (g : Geo) (hP2 : 2 ≤ g.P) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ¬ DRF (multiRankLaunch g { withPostBarrier := false } inp reach w) init := by
  intro hdrf
  let cfg : LaunchCfg := { withPostBarrier := false }
  set L := multiRankLaunch g cfg inp reach w
  let r0 := rZero g
  let r1 := rOne g
  let p1 : Fin g.P := ⟨1, hP2⟩
  have h1Ne0 : r1 ≠ r0 := fun h => by have := congrArg Fin.val h; simp [r1, r0, rOne, rZero] at this
  have hp1Ne0 : p1 ≠ pZero g := fun h => by have := congrArg Fin.val h; simp [p1, pZero] at this
  let s0 := L.initial init
  have hpc0_prod : ∀ r ch k, s0.pc (prod g r ch k) = some (.ready (.prodStore ch)) := fun r ch k => by
    simp [s0, Launch.initial, L, multiRankLaunch, decodeAgent_prod]
  have hpc0_cons : ∀ r p, s0.pc (cons g r p) = some (.ready (.consGemmWait (chZero g))) := fun r p => by
    simp [s0, Launch.initial, L, multiRankLaunch, decodeAgent_cons]
  -- 1. Rank 0: producers + all CTAs preArr (`gridBar 0 = g.P`)
  obtain ⟨sc1, s1, hr1, hpen1, hn1, _, _, _, hgd1_0, hoth1, _, _, hbar1, hpc1⟩ :=
    neg_run_rank_producers (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r0 s0
      rfl noInit_nil (hclr r0 (chZero g)).1 (hclr r0 (chZero g)).2.1 (fun k => hpc0_prod r0 (chZero g) k)
  obtain ⟨sc2, s2, hr2, hpen2, hn2, hbar2_0, _, hcnt2, hgd2, _, _, hpc2_0, hpc2_O⟩ :=
    neg_run_rank_preArr (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r0 s1
      hpen1 hn1 hgd1_0 (by rw [hbar1 r0]; rfl)
      (fun p => by rw [hpc1 (cons g r0 p) (fun k => (prod_ne_cons r0 (chZero g) k r0 p).symm)]; exact hpc0_cons r0 p)
  -- 2. CTA `p1` on rank 0 passes preWait → jumps DIRECTLY to `consAllReduce` (since `withPostBarrier = false`!)
  have hp1_1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn2 (hpc2_0 p1) (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s3a := ({ s2 with
    mem := s2.mem
    history := s2.history ++ [.segment (cons g r0 p1)
      (((L.program (cons g r0 p1)).segment (.consPreWait (chZero g))).reads s2.mem)
      (((L.program (cons g r0 p1)).segment (.consPreWait (chZero g))).writes s2.mem)]
    pc := Function.update s2.pc (cons g r0 p1)
      ((((L.program (cons g r0 p1)).next (.consPreWait (chZero g)) s2.mem).cursor)) } : Config (PC g))
  have hn3a : NoInit s3a.history := noInit_append_segment hn2 _ _ _
  have hpc3a : s3a.pc (cons g r0 p1) =
      some (.waiting (consBarWaitEmit g r0 p1 ((2 * 0 + 1) * g.P)) [] fun _ => .consAllReduce (chZero g)) := by
    simp [s3a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, hp1Ne0, cfg, chZero]
  have hbar3a : Counter.value L.initialCount s3a.trace (gridBar r0) = g.P := by
    change Counter.value L.initialCount ((s2.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r0) = _
    rw [barVal_append_seg, hbar2_0]
  have hp1_2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s3a)
    hpen2 hn3a hpc3a rfl
    (by intro _ q _ hm; simp [consBarWaitEmit, Event.accesses, gridBar] at hm)
    (Fire.wait _ _ _ _ _ g.P
      (by change some (Counter.value L.initialCount s3a.trace (gridBar r0)) = some g.P; rw [hbar3a])
      (by simp [Cmp.holds]))
  set s3b := ({
    mem := s3a.mem
    history := s3a.history ++ [.issued (cons g r0 p1) (consBarWaitEmit g r0 p1 ((2 * 0 + 1) * g.P))]
    pending := []
    pc := Function.update s3a.pc (cons g r0 p1) (some (.ready (.consAllReduce (chZero g)))) } : Config (PC g))
  have hn3b : NoInit s3b.history := noInit_append_issued hn3a _ _ (by simp [consBarWaitEmit])
  have hpc3b : s3b.pc (cons g r0 p1) = some (.ready (.consAllReduce (chZero g))) := by simp [s3b]
  -- Execute `consAllReduce` on `cons g r0 p1` at `iRace`!
  have har := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn3b hpc3b
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg])
    (fun q hq => by
      simp only [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨peer, _, rfl⟩ | ⟨_, rfl⟩
      · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
      · exact accessible_local_global 0 [0, 1] "symm_output_buffer" _)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg]; rfl)
  set s3 := ({ s3b with
    mem := writeLocalMap s3b.mem (cons g r0 p1) "symm_output_buffer"
      (consAllReduceVal g (chZero g) p1 s3b.mem)
    history := s3b.history ++ [.segment (cons g r0 p1)
      (((L.program (cons g r0 p1)).segment (.consAllReduce (chZero g))).reads s3b.mem)
      (((L.program (cons g r0 p1)).segment (.consAllReduce (chZero g))).writes s3b.mem)]
    pc := Function.update s3b.pc (cons g r0 p1)
      ((((L.program (cons g r0 p1)).next (.consAllReduce (chZero g)) s3b.mem).cursor)) } : Config (PC g))
  have hn3 : NoInit s3.history := noInit_append_segment hn3b _ _ _
  let iRace := s3b.history.length
  have hiRace_lt : iRace < s3.history.length := by simp [iRace, s3]
  -- 3. NEVER step `cons g r0 p1` again! Run rank 1 producers + `cons g r1 p1` localReduce!
  have hcell3 : ∀ q : Addr, q.region ≠ "symm_output_buffer" → s3.mem.cell q = s2.mem.cell q := by
    intro q hq; dsimp only [s3, s3b, s3a]; rw [cons, writeLocalMap_cell _ _ _ _ (plain_out _), if_neg (fun hc => hq hc.2)]
  obtain ⟨sc4, s4, hr4, hpen4, hn4, hlen4, hpre4, hnoC4, hgd4_1, _, _, _, _, hpc4⟩ :=
    neg_run_rank_producers (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r1 s3
      rfl hn3
      (by rw [hcell3 _ (by simp [cntCell]), hcnt2, (hoth1 r1.val 0 (by simp [r1, rOne, r0, rZero])).1]; exact (hclr r1 (chZero g)).1)
      (by rw [hcell3 _ (by simp [gemmDoneCell]), hgd2, (hoth1 r1.val 0 (by simp [r1, rOne, r0, rZero])).2]; exact (hclr r1 (chZero g)).2.1)
      (fun k => by
        dsimp only [s3, s3b, s3a]
        have hn01 := prod_ne_cons r1 (chZero g) k r0 p1
        rw [Function.update_of_ne hn01, Function.update_of_ne hn01, Function.update_of_ne hn01,
          hpc2_O _ (fun p => prod_ne_cons r1 (chZero g) k r0 p),
          hpc1 _ (fun k' heq => h1Ne0 (prod_inj heq).1)]
        exact hpc0_prod r1 (chZero g) k)
  have hpc4_11 : s4.pc (cons g r1 p1) = some (.ready (.consGemmWait (chZero g))) := by
    rw [hpc4 _ (fun k => (prod_ne_cons r1 (chZero g) k r1 p1).symm)]
    dsimp only [s3, s3b, s3a]
    have hne : cons g r1 p1 ≠ cons g r0 p1 := fun heq => h1Ne0 (cons_inj heq).1
    rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne,
      hpc2_O _ (fun p heq => h1Ne0 (cons_inj heq).1),
      hpc1 _ (fun k => (prod_ne_cons r0 (chZero g) k r1 p1).symm)]
    exact hpc0_cons r1 p1
  have h1Read : (MemCell.of .nat 1).readAs .nat = some 1 := rfl
  have hl1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn4 hpc4_11 (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s5a := ({ s4 with
    mem := s4.mem
    history := s4.history ++ [.segment (cons g r1 p1)
      (((L.program (cons g r1 p1)).segment (.consGemmWait (chZero g))).reads s4.mem)
      (((L.program (cons g r1 p1)).segment (.consGemmWait (chZero g))).writes s4.mem)]
    pc := Function.update s4.pc (cons g r1 p1)
      ((((L.program (cons g r1 p1)).next (.consGemmWait (chZero g)) s4.mem).cursor)) } : Config (PC g))
  have hn5a : NoInit s5a.history := noInit_append_segment hn4 _ _ _
  have hpc5a : s5a.pc (cons g r1 p1) =
      some (.waiting (consGemmWaitEmit g r1 p1 (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
    simp [s5a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
  have hl2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s5a)
    hpen4 hn5a hpc5a rfl
    (by intro _ q _ hm; simp [consGemmWaitEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_local_global 1 [0, 1] "gemm_done_flag" 0)
    (Fire.wait _ _ _ _ _ 1 (by
      change (s4.mem.cell (gemmDoneCell 1 0)).readAs .nat = some 1
      rw [show (1 : Nat) = r1.val from rfl, hgd4_1]; exact h1Read) rfl)
  set s5b := ({
    mem := s5a.mem
    history := s5a.history ++ [.issued (cons g r1 p1) (consGemmWaitEmit g r1 p1 (chZero g))]
    pending := []
    pc := Function.update s5a.pc (cons g r1 p1) (some (.ready (.consLocalReduce (chZero g)))) } : Config (PC g))
  have hn5b : NoInit s5b.history := noInit_append_issued hn5a _ _ (by simp [consGemmWaitEmit])
  have hpc5b : s5b.pc (cons g r1 p1) = some (.ready (.consLocalReduce (chZero g))) := by simp [s5b]
  have hl3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn5b hpc5b
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
    (fun q hq => by
      simp only [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨_, _, rfl⟩ | ⟨_, rfl⟩
      · exact accessible_local_global 1 [0, 1] "grouped_gemm_out" _
      · exact accessible_local_global 1 [0, 1] "symm_reduce_buffer" _)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]; rfl)
  set sFin := ({ s5b with
    mem := writeLocalMap s5b.mem (cons g r1 p1) "symm_reduce_buffer"
      (consLocalRedVal g r1 (chZero g) p1 s5b.mem)
    history := s5b.history ++ [.segment (cons g r1 p1)
      (((L.program (cons g r1 p1)).segment (.consLocalReduce (chZero g))).reads s5b.mem)
      (((L.program (cons g r1 p1)).segment (.consLocalReduce (chZero g))).writes s5b.mem)]
    pc := Function.update s5b.pc (cons g r1 p1)
      ((((L.program (cons g r1 p1)).next (.consLocalReduce (chZero g)) s5b.mem).cursor)) } : Config (PC g))
  obtain ⟨schedFin, hRun⟩ : ∃ sched, Run L s0 sched sFin :=
    ⟨_, run_append (run_append (run_append (run_append hr1 hr2)
      (Run.cons hp1_1 (Run.cons hp1_2 (Run.cons har (Run.nil _))))) hr4)
      (Run.cons hl1 (Run.cons hl2 (Run.cons hl3 (Run.nil _))))⟩
  let jRace := s5b.history.length
  let qRace := reduceCell g 1 0 0 1
  have hij : iRace < jRace := by simp [iRace, jRace, s5b, s5a]; omega
  have hgetI : sFin.history[iRace]? = some (.segment (cons g r0 p1)
      (((L.program (cons g r0 p1)).segment (.consAllReduce (chZero g))).reads s3b.mem)
      (((L.program (cons g r0 p1)).segment (.consAllReduce (chZero g))).writes s3b.mem)) := by
    have h1 : iRace < s5b.history.length := by simp [iRace, s5b, s5a]; omega
    have h2 : iRace < s5a.history.length := by simp [iRace, s5a]; omega
    have h3 : iRace < s4.history.length := by omega
    dsimp only [sFin]; rw [getElem?_append_old h1]
    dsimp only [s5b]; rw [getElem?_append_old h2]
    dsimp only [s5a]; rw [getElem?_append_old h3, hpre4 iRace hiRace_lt]
    dsimp only [s3]; exact getElem?_append_new s3b.history _
  have hgetJ : sFin.history[jRace]? = some (.segment (cons g r1 p1)
      (((L.program (cons g r1 p1)).segment (.consLocalReduce (chZero g))).reads s5b.mem)
      (((L.program (cons g r1 p1)).segment (.consLocalReduce (chZero g))).writes s5b.mem)) := by
    dsimp only [sFin, jRace]; exact getElem?_append_new s5b.history _
  have hlastI : ∀ k y, iRace < k → sFin.history[k]? = some y → y.program? ≠ some (cons g r0 p1) := by
    intro k y hk hget
    have hne : cons g r1 p1 ≠ cons g r0 p1 := fun heq => h1Ne0 (cons_inj heq).1
    by_cases h1 : k < s4.history.length
    · have h2 : k < s5a.history.length := by simp [s5a]; omega
      have h3 : k < s5b.history.length := by simp [s5b, s5a]; omega
      dsimp only [sFin] at hget; rw [getElem?_append_old h3] at hget
      dsimp only [s5b] at hget; rw [getElem?_append_old h2] at hget
      dsimp only [s5a] at hget; rw [getElem?_append_old h1] at hget
      have hge3 : s3.history.length ≤ k := by simp [s3, iRace] at hk ⊢; omega
      exact hnoC4 k y hge3 hget r0 p1
    · by_cases h2 : k = s4.history.length
      · subst h2
        have h3 : s4.history.length < s5a.history.length := by simp [s5a]
        have h4 : s4.history.length < s5b.history.length := by simp [s5b, s5a]
        dsimp only [sFin] at hget; rw [getElem?_append_old h4] at hget
        dsimp only [s5b] at hget; rw [getElem?_append_old h3] at hget
        dsimp only [s5a] at hget; rw [getElem?_append_new] at hget
        cases Option.some.inj hget; simp [Occurrence.program?, hne]
      · by_cases h3 : k = s5a.history.length
        · subst h3
          have h4 : s5a.history.length < s5b.history.length := by simp [s5b]
          dsimp only [sFin] at hget; rw [getElem?_append_old h4] at hget
          dsimp only [s5b] at hget; rw [getElem?_append_new] at hget
          cases Option.some.inj hget; simp [Occurrence.program?, hne]
        · have h4 : k = s5b.history.length := by
            have hl := (List.getElem?_eq_some_iff.mp hget).1
            simp [sFin, s5b, s5a] at hl h1 h2 h3 ⊢; omega
          subst h4; dsimp only [sFin] at hget; rw [getElem?_append_new] at hget
          cases Option.some.inj hget; simp [Occurrence.program?, hne]
  refine hdrf schedFin sFin hRun
    ⟨iRace, jRace, _, _, qRace, .load, .store, .plain, .plain, hij, hgetI, hgetJ, ?_, ?_,
     Or.inr rfl, by simp [Mode.AtomicFor], no_hb_from_final_segment hgetI hlastI⟩
  · simp only [seg_access_simp, true_and]; left
    simp only [L, multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg, Set.mem_setOf_eq]
    exact ⟨r1, tZero g, rfl⟩
  · simp only [seg_access_simp, true_and]; right
    simp only [L, multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg, Set.mem_setOf_eq]
    exact ⟨tZero g, rfl⟩

/-! #### Negative 3: Omitted pre-publish grid barrier (`withPreBarrier = false`, `2 ≤ g.P`) -/

/-- **Must-fail grid-barrier negative (`2 ≤ g.P`):** omitting the phase-1 cooperative grid barrier
(`withPreBarrier = false`, matching `D5:616-624` before the barrier fix) is **not** data-race-free
for ANY geometry with `2 ≤ g.P`. Every rank's CTA `0` publishes `topk_done_ptr[r, 0] = 1`
without waiting for CTA `1`; rank `1`'s CTA `1` then executes `consAllReduceSeg` reading
`reduceCell g 0 0 0 1` before rank `0`'s CTA `1` writes it, yielding a signed `DataRace`. -/
theorem no_pre_barrier_not_drf (g : Geo) (hP2 : 2 ≤ g.P) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ¬ DRF (multiRankLaunch g { withPreBarrier := false } inp reach w) init := by
  intro hdrf
  let cfg : LaunchCfg := { withPreBarrier := false }
  set L := multiRankLaunch g cfg inp reach w
  let r0 := rZero g
  let r1 := rOne g
  let p1 : Fin g.P := ⟨1, hP2⟩
  have h1Ne0 : r1 ≠ r0 := fun h => by have := congrArg Fin.val h; simp [r1, r0, rOne, rZero] at this
  have hp1Ne0 : p1 ≠ pZero g := fun h => by have := congrArg Fin.val h; simp [p1, pZero] at this
  have hEffR : effPollLimit g cfg = g.R := by simp [effPollLimit, cfg]
  have hR0 : 0 < g.R := by have := g.hR; omega
  have h1Read : (MemCell.of .nat 1).readAs .nat = some 1 := rfl
  let s0 := L.initial init
  have hpc0_prod : ∀ r ch k, s0.pc (prod g r ch k) = some (.ready (.prodStore ch)) := fun r ch k => by
    simp [s0, Launch.initial, L, multiRankLaunch, decodeAgent_prod]
  have hpc0_cons : ∀ r p, s0.pc (cons g r p) = some (.ready (.consGemmWait (chZero g))) := fun r p => by
    simp [s0, Launch.initial, L, multiRankLaunch, decodeAgent_cons]
  -- 1. For every rank r = 0 .. g.R - 1: run producers (`gemmDoneCell r 0 = 1`) and ONLY CTA 0
  --    through gemmWait → localReduce → publish (`topkDoneCell r 0 = 1`, leaving `cons r 0` at `consPoll 0 0`).
  have hallRanks : ∀ n ≤ g.R,
      ∃ sc s,
        Run L s0 sc s ∧ s.pending = [] ∧ NoInit s.history ∧
        (∀ r : Fin g.R, r.val < n → s.mem.cell (gemmDoneCell r.val 0) = .of .nat 1 ∧
          s.mem.cell (topkDoneCell r.val 0) = .of .nat 1 ∧
          s.pc (cons g r (pZero g)) = some (.ready (.consPoll (chZero g) r0))) ∧
        (∀ r : Fin g.R, n ≤ r.val → s.mem.cell (cntCell r.val 0) = .of .nat 0 ∧
          s.mem.cell (gemmDoneCell r.val 0) = .of .nat 0 ∧
          (∀ k, s.pc (prod g r (chZero g) k) = some (.ready (.prodStore (chZero g)))) ∧
          s.pc (cons g r (pZero g)) = some (.ready (.consGemmWait (chZero g)))) ∧
        (∀ r : Fin g.R, ∀ p : Fin g.P, p ≠ pZero g →
          s.pc (cons g r p) = some (.ready (.consGemmWait (chZero g)))) ∧
        (∀ r : Fin g.R, Counter.value L.initialCount s.trace (gridBar r) = 0) := by
    intro n hn
    induction n with
    | zero =>
      refine ⟨[], s0, Run.nil s0, rfl, noInit_nil, fun _ h => by omega,
        fun r _ => ⟨(hclr r (chZero g)).1, (hclr r (chZero g)).2.1, fun k => hpc0_prod r (chZero g) k,
          hpc0_cons r (pZero g)⟩,
        fun r p _ => hpc0_cons r p, fun _ => rfl⟩
    | succ m ih =>
      obtain ⟨sc, s, hrun, hpen, hnS, hltR, hgeR, hnon0, hbar⟩ := ih (Nat.le_of_succ_le hn)
      let r₀ : Fin g.R := ⟨m, hn⟩
      obtain ⟨hcnt0, hgd0, hprod0, hcons0⟩ := hgeR r₀ (le_refl _)
      obtain ⟨scP, sP, hrP, hpenP, hnP, _, _, _, hgdP, hothP, htdP, _, hbarP, hpcP⟩ :=
        neg_run_rank_producers (cfg := cfg) (inp := inp) (reach := reach) (w := w) rfl r₀ s
          hpen hnS hcnt0 hgd0 hprod0
      have hpcP0 : sP.pc (cons g r₀ (pZero g)) = some (.ready (.consGemmWait (chZero g))) := by
        rw [hpcP _ (fun k => (prod_ne_cons r₀ (chZero g) k r₀ (pZero g)).symm)]; exact hcons0
      -- Step `cons g r₀ (pZero g)`: gemmWait (seg+fire) → localReduce (seg) → publish (fire)
      have ha1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hnP hpcP0 (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
        (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
      set sA1 := ({ sP with
        mem := sP.mem
        history := sP.history ++ [.segment (cons g r₀ (pZero g))
          (((L.program (cons g r₀ (pZero g))).segment (.consGemmWait (chZero g))).reads sP.mem)
          (((L.program (cons g r₀ (pZero g))).segment (.consGemmWait (chZero g))).writes sP.mem)]
        pc := Function.update sP.pc (cons g r₀ (pZero g))
          ((((L.program (cons g r₀ (pZero g))).next (.consGemmWait (chZero g)) sP.mem).cursor)) } : Config (PC g))
      have hnA1 : NoInit sA1.history := noInit_append_segment hnP _ _ _
      have hpcA1 : sA1.pc (cons g r₀ (pZero g)) =
          some (.waiting (consGemmWaitEmit g r₀ (pZero g) (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
        simp [sA1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
      have ha2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := sA1)
        hpenP hnA1 hpcA1 rfl
        (by intro _ q _ hm; simp [consGemmWaitEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
            exact accessible_local_global r₀.val [0, 0] "gemm_done_flag" 0)
        (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, sA1, chZero, hgdP, h1Read]) rfl)
      set sA2 := ({
        mem := sA1.mem
        history := sA1.history ++ [.issued (cons g r₀ (pZero g)) (consGemmWaitEmit g r₀ (pZero g) (chZero g))]
        pending := []
        pc := Function.update sA1.pc (cons g r₀ (pZero g)) (some (.ready (.consLocalReduce (chZero g)))) } : Config (PC g))
      have hnA2 : NoInit sA2.history := noInit_append_issued hnA1 _ _ (by simp [consGemmWaitEmit])
      have hpcA2 : sA2.pc (cons g r₀ (pZero g)) = some (.ready (.consLocalReduce (chZero g))) := by simp [sA2]
      have ha3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hnA2 hpcA2 (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
        (fun q hq => by
          simp only [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
            Set.mem_union, Set.mem_setOf_eq] at hq
          rcases hq with ⟨_, _, rfl⟩ | ⟨_, rfl⟩
          · exact accessible_local_global r₀.val [0, 0] "grouped_gemm_out" _
          · exact accessible_local_global r₀.val [0, 0] "symm_reduce_buffer" _)
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]; rfl)
      set sA3 := ({ sA2 with
        mem := writeLocalMap sA2.mem (cons g r₀ (pZero g)) "symm_reduce_buffer"
          (consLocalRedVal g r₀ (chZero g) (pZero g) sA2.mem)
        history := sA2.history ++ [.segment (cons g r₀ (pZero g))
          (((L.program (cons g r₀ (pZero g))).segment (.consLocalReduce (chZero g))).reads sA2.mem)
          (((L.program (cons g r₀ (pZero g))).segment (.consLocalReduce (chZero g))).writes sA2.mem)]
        pc := Function.update sA2.pc (cons g r₀ (pZero g))
          ((((L.program (cons g r₀ (pZero g))).next (.consLocalReduce (chZero g)) sA2.mem).cursor)) } : Config (PC g))
      have hnA3 : NoInit sA3.history := noInit_append_segment hnA2 _ _ _
      have hpcA3 : sA3.pc (cons g r₀ (pZero g)) =
          some (.waiting (consPublishEmit g r₀ (chZero g)) [] fun _ => .consPoll (chZero g) r0) := by
        simp [sA3, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, cfg, hEffR, hR0, r0]
      have ha4 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        rfl hnA3 hpcA3 rfl
        (by intro _ q _ hm; simp [consPublishEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
            exact accessible_symm_global _ r₀.val "topk_done_ptr" 0 rfl)
        (Fire.store _ _ _ _)
      set sA4 := ({
        mem := L.cells.put sA3.mem (topkDoneCell r₀.val 0) (.of .nat 1)
        history := sA3.history ++ [.issued (cons g r₀ (pZero g)) (consPublishEmit g r₀ (chZero g))]
        pending := []
        pc := Function.update sA3.pc (cons g r₀ (pZero g)) (some (.ready (.consPoll (chZero g) r0))) } : Config (PC g))
      have hcell3 : ∀ q : Addr, q.region ≠ "symm_reduce_buffer" → sA3.mem.cell q = sP.mem.cell q := by
        intro q hq; dsimp only [sA3, sA2, sA1]; rw [cons, writeLocalMap_cell _ _ _ _ (plain_red _), if_neg (fun hc => hq hc.2)]
      refine ⟨sc ++ scP ++ [.agent (cons g r₀ (pZero g)), .agent (cons g r₀ (pZero g)),
              .agent (cons g r₀ (pZero g)), .agent (cons g r₀ (pZero g))],
        sA4, run_append (run_append hrun hrP) (Run.cons ha1 (Run.cons ha2 (Run.cons ha3 (Run.cons ha4 (Run.nil _))))),
        rfl, noInit_append_issued hnA3 _ _ (by simp [consPublishEmit]), ?_, ?_, ?_, ?_⟩
      · intro r hr
        by_cases hre : r = r₀
        · subst hre
          refine ⟨?_, by dsimp only [sA4]; rw [L.cells.read_same], by simp [sA4]⟩
          dsimp only [sA4]; rw [L.cells.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell]),
            hcell3 _ (by simp [gemmDoneCell]), hgdP]
        · have hrLt : r.val < m := by have : r.val ≠ m := fun e => hre (Fin.ext e); omega
          obtain ⟨hgd', htd', hpc'⟩ := hltR r hrLt
          have hne_c : cons g r (pZero g) ≠ cons g r₀ (pZero g) := fun heq => hre (cons_inj heq).1
          have hne_t : topkDoneCell r.val 0 ≠ topkDoneCell r₀.val 0 := fun heq => by
            simp only [topkDoneCell, Addr.mk.injEq, Space.global.injEq] at heq; exact hre (Fin.ext heq.1)
          refine ⟨?_, ?_, ?_⟩
          · dsimp only [sA4]; rw [L.cells.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell]),
              hcell3 _ (by simp [gemmDoneCell]), (hothP r.val 0 (by intro ⟨a, _⟩; exact hre (Fin.ext a))).2, hgd']
          · dsimp only [sA4]; rw [L.cells.read_other _ _ _ _ hne_t,
              hcell3 _ (by simp [topkDoneCell]), htdP, htd']
          · dsimp only [sA4, sA3, sA2, sA1]
            rw [Function.update_of_ne hne_c, Function.update_of_ne hne_c, Function.update_of_ne hne_c,
              Function.update_of_ne hne_c, hpcP _ (fun k => (prod_ne_cons r₀ (chZero g) k r (pZero g)).symm), hpc']
      · intro r hr
        have hne : r ≠ r₀ := fun heq => by have := congrArg Fin.val heq; simp [r₀] at this; omega
        obtain ⟨hc', hg', hp', hcs'⟩ := hgeR r (Nat.le_of_succ_le hr)
        have hne_c : cons g r (pZero g) ≠ cons g r₀ (pZero g) := fun heq => hne (cons_inj heq).1
        refine ⟨?_, ?_, ?_, ?_⟩
        · dsimp only [sA4]; rw [L.cells.read_other _ _ _ _ (by simp [cntCell, topkDoneCell]),
            hcell3 _ (by simp [cntCell]), (hothP r.val 0 (by intro ⟨a, _⟩; exact hne (Fin.ext a))).1, hc']
        · dsimp only [sA4]; rw [L.cells.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell]),
            hcell3 _ (by simp [gemmDoneCell]), (hothP r.val 0 (by intro ⟨a, _⟩; exact hne (Fin.ext a))).2, hg']
        · intro k
          have hne_p := prod_ne_cons r (chZero g) k r₀ (pZero g)
          dsimp only [sA4, sA3, sA2, sA1]
          rw [Function.update_of_ne hne_p, Function.update_of_ne hne_p, Function.update_of_ne hne_p,
            Function.update_of_ne hne_p, hpcP _ (fun k' heq => hne (prod_inj heq).1), hp' k]
        · dsimp only [sA4, sA3, sA2, sA1]
          rw [Function.update_of_ne hne_c, Function.update_of_ne hne_c, Function.update_of_ne hne_c,
            Function.update_of_ne hne_c, hpcP _ (fun k => (prod_ne_cons r₀ (chZero g) k r (pZero g)).symm), hcs']
      · intro r p hp
        have hne_c : cons g r p ≠ cons g r₀ (pZero g) := fun heq => hp (cons_inj heq).2
        dsimp only [sA4, sA3, sA2, sA1]
        rw [Function.update_of_ne hne_c, Function.update_of_ne hne_c, Function.update_of_ne hne_c,
          Function.update_of_ne hne_c, hpcP _ (fun k => (prod_ne_cons r₀ (chZero g) k r p).symm), hnon0 r p hp]
      · intro r
        change Counter.value L.initialCount ((sA3.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r) = _
        rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPublishEmit, Event.bump?])]
        change Counter.value L.initialCount ((sA2.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r) = _
        rw [barVal_append_seg]
        change Counter.value L.initialCount ((sA1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r) = _
        rw [barVal_append_issued_none _ _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?])]
        change Counter.value L.initialCount ((sP.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r) = _
        rw [barVal_append_seg, hbarP r, hbar r]
  obtain ⟨sc1, s1, hr1, hpen1, hn1, hDone1, _, hNon0_1, hbar1⟩ := hallRanks g.R (le_refl _)
  -- 2. On rank 1, CTA 0 polls ALL peers `0 .. g.R - 1` → arrives at `consPostArrive`, bumps `gridBar 1` to 1
  have hpollLoop : ∀ n ≤ g.R,
      ∃ sc s,
        Run L s1 sc s ∧ s.pending = [] ∧ NoInit s.history ∧ s.mem = s1.mem ∧
        Counter.value L.initialCount s.trace (gridBar r1) = 0 ∧
        (∀ hlt : n < g.R, s.pc (cons g r1 (pZero g)) = some (.ready (.consPoll (chZero g) ⟨n, hlt⟩))) ∧
        (n = g.R → s.pc (cons g r1 (pZero g)) = some (.ready (.consPostArrive (chZero g)))) ∧
        (∀ a, a ≠ cons g r1 (pZero g) → s.pc a = s1.pc a) := by
    intro n hn
    induction n with
    | zero =>
      refine ⟨[], s1, Run.nil s1, hpen1, hn1, rfl, hbar1 r1,
        fun _ => (hDone1 r1 r1.isLt).2.2, fun h => by omega, fun _ _ => rfl⟩
    | succ m ih =>
      obtain ⟨sc, s, hrun, hpen, hnS, hmem, hbar, hpcLt, _, hpcO⟩ := ih (Nat.le_of_succ_le hn)
      let peer : Fin g.R := ⟨m, hn⟩
      have ha1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
        hnS (hpcLt hn) (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
        (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
        (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
      set sA1 := ({ s with
        mem := s.mem
        history := s.history ++ [.segment (cons g r1 (pZero g))
          (((L.program (cons g r1 (pZero g))).segment (.consPoll (chZero g) peer)).reads s.mem)
          (((L.program (cons g r1 (pZero g))).segment (.consPoll (chZero g) peer)).writes s.mem)]
        pc := Function.update s.pc (cons g r1 (pZero g))
          ((((L.program (cons g r1 (pZero g))).next (.consPoll (chZero g) peer) s.mem).cursor)) } : Config (PC g))
      have hnA1 : NoInit sA1.history := noInit_append_segment hnS _ _ _
      have hpcA1 : sA1.pc (cons g r1 (pZero g)) =
          some (.waiting (consPollEmit g r1 (chZero g) peer) [] fun _ =>
            if h : m + 1 < g.R then .consPoll (chZero g) ⟨m + 1, h⟩ else .consPostArrive (chZero g)) := by
        simp [sA1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, hEffR, cfg, peer]
      have htdPeer : sA1.mem.cell (topkDoneCell peer.val 0) = .of .nat 1 := by
        dsimp only [sA1]; rw [hmem]; exact (hDone1 peer peer.isLt).2.1
      have ha2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := sA1)
        hpen hnA1 hpcA1 rfl
        (by intro _ q _ hm; simp [consPollEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
            exact accessible_symm_global _ peer.val "topk_done_ptr" 0 rfl)
        (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, chZero, htdPeer, h1Read]) rfl)
      set sA2 := ({
        mem := sA1.mem
        history := sA1.history ++ [.issued (cons g r1 (pZero g)) (consPollEmit g r1 (chZero g) peer)]
        pending := []
        pc := Function.update sA1.pc (cons g r1 (pZero g)) (some (.ready
          (if h : m + 1 < g.R then .consPoll (chZero g) ⟨m + 1, h⟩ else .consPostArrive (chZero g)))) } : Config (PC g))
      refine ⟨sc ++ [.agent (cons g r1 (pZero g)), .agent (cons g r1 (pZero g))], sA2,
        run_append hrun (Run.cons ha1 (Run.cons ha2 (Run.nil _))), rfl,
        noInit_append_issued hnA1 _ _ (by simp [consPollEmit]), by dsimp only [sA2, sA1]; exact hmem, ?_,
        fun hlt => by simp [sA2, hlt], fun heq => by simp [sA2, heq],
        fun a hne => by dsimp only [sA2, sA1]; rw [Function.update_of_ne hne, Function.update_of_ne hne, hpcO a hne]⟩
      change Counter.value L.initialCount ((sA1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r1) = _
      rw [barVal_append_issued_none _ _ _ _ _ (by simp [consPollEmit, Event.bump?])]
      change Counter.value L.initialCount ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r1) = _
      rw [barVal_append_seg, hbar]
  obtain ⟨sc2, s2, hr2, hpen2, hn2, hmem2, hbar2, _, hpc2_10, hpc2_O⟩ := hpollLoop g.R (le_refl _)
  -- Step `cons g r1 (pZero g)` through consPostArrive (seg + fire → `gridBar 1 = 1`)
  have hpa1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn2 (hpc2_10 rfl) (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s3a := ({ s2 with
    mem := s2.mem
    history := s2.history ++ [.segment (cons g r1 (pZero g))
      (((L.program (cons g r1 (pZero g))).segment (.consPostArrive (chZero g))).reads s2.mem)
      (((L.program (cons g r1 (pZero g))).segment (.consPostArrive (chZero g))).writes s2.mem)]
    pc := Function.update s2.pc (cons g r1 (pZero g))
      ((((L.program (cons g r1 (pZero g))).next (.consPostArrive (chZero g)) s2.mem).cursor)) } : Config (PC g))
  have hn3a : NoInit s3a.history := noInit_append_segment hn2 _ _ _
  have hpc3a : s3a.pc (cons g r1 (pZero g)) =
      some (.waiting (consBarArriveEmit g r1 (pZero g)) [] fun _ => .consPostWait (chZero g)) := by
    simp [s3a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
  have hpa2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s3a)
    hpen2 hn3a hpc3a rfl
    (by intro _ q _ hm; simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hm)
    (Fire.bump _ _ (Counter.value L.initialCount s3a.trace (gridBar r1)) (fun _ => rfl))
  set s3 := ({
    mem := s3a.mem
    history := s3a.history ++ [.issued (cons g r1 (pZero g)) (consBarArriveEmit g r1 (pZero g))]
    pending := []
    pc := Function.update s3a.pc (cons g r1 (pZero g)) (some (.ready (.consPostWait (chZero g)))) } : Config (PC g))
  have hn3 : NoInit s3.history := noInit_append_issued hn3a _ _ (by simp [consBarArriveEmit])
  have hbar3 : Counter.value L.initialCount s3.trace (gridBar r1) = 1 := by
    change Counter.value L.initialCount ((s3a.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r1) = _
    rw [barVal_append_bar, if_pos rfl]
    change Counter.value L.initialCount ((s2.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r1) + 1 = _
    rw [barVal_append_seg, hbar2]
  -- 3. Step all `p = 1 .. g.P - 1` on rank 1 through gemmWait → localReduce → postArr (`gridBar 1` goes `1 → g.P`)
  have hrestLoop : ∀ n, 1 ≤ n → n ≤ g.P →
      ∃ sc s,
        Run L s3 sc s ∧ s.pending = [] ∧ NoInit s.history ∧
        Counter.value L.initialCount s.trace (gridBar r1) = n ∧
        s.mem.cell (gemmDoneCell 0 0) = .of .nat 1 ∧
        s.mem.cell (gemmDoneCell 1 0) = .of .nat 1 ∧
        (∀ p : Fin g.P, 1 ≤ p.val → p.val < n → s.pc (cons g r1 p) = some (.ready (.consPostWait (chZero g)))) ∧
        (∀ p : Fin g.P, n ≤ p.val → s.pc (cons g r1 p) = some (.ready (.consGemmWait (chZero g)))) ∧
        s.pc (cons g r0 p1) = some (.ready (.consGemmWait (chZero g))) := by
    intro n hn1_le hnP
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases hm0 : m = 0
      · subst hm0
        refine ⟨[], s3, Run.nil s3, rfl, hn3, hbar3,
          by dsimp only [s3, s3a]; rw [hmem2]; exact (hDone1 r0 r0.isLt).1,
          by dsimp only [s3, s3a]; rw [hmem2]; exact (hDone1 r1 r1.isLt).1,
          fun _ h1 h2 => by omega,
          fun p hp => by
            have hne : cons g r1 p ≠ cons g r1 (pZero g) := fun heq => by
              have := congrArg Fin.val (cons_inj heq).2; simp [pZero] at this; omega
            dsimp only [s3, s3a]
            rw [Function.update_of_ne hne, Function.update_of_ne hne, hpc2_O _ hne]
            exact hNon0_1 r1 p (fun h => by have := congrArg Fin.val h; simp [pZero] at this; omega),
          by have hne : cons g r0 p1 ≠ cons g r1 (pZero g) := fun heq => h1Ne0 (cons_inj heq).1.symm
             dsimp only [s3, s3a]
             rw [Function.update_of_ne hne, Function.update_of_ne hne, hpc2_O _ hne]
             exact hNon0_1 r0 p1 hp1Ne0⟩
      · obtain ⟨sc, s, hrun, hpen, hnS, hbar, hgd0, hgd1, hpcLt, hpcGe, hpc01⟩ :=
          ih (by omega) (Nat.le_of_succ_le hnP)
        let p₀ : Fin g.P := ⟨m, hnP⟩
        have hp₀Ne0 : p₀ ≠ pZero g := fun h => by have := congrArg Fin.val h; simp [p₀, pZero] at this; omega
        have hb1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
          hnS (hpcGe p₀ (le_refl _)) (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
          (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
          (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
        set sB1 := ({ s with
          mem := s.mem
          history := s.history ++ [.segment (cons g r1 p₀)
            (((L.program (cons g r1 p₀)).segment (.consGemmWait (chZero g))).reads s.mem)
            (((L.program (cons g r1 p₀)).segment (.consGemmWait (chZero g))).writes s.mem)]
          pc := Function.update s.pc (cons g r1 p₀)
            ((((L.program (cons g r1 p₀)).next (.consGemmWait (chZero g)) s.mem).cursor)) } : Config (PC g))
        have hnB1 : NoInit sB1.history := noInit_append_segment hnS _ _ _
        have hpcB1 : sB1.pc (cons g r1 p₀) =
            some (.waiting (consGemmWaitEmit g r1 p₀ (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
          simp [sB1, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
        have hb2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := sB1)
          hpen hnB1 hpcB1 rfl
          (by intro _ q _ hm; simp [consGemmWaitEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
              exact accessible_local_global 1 [0, m] "gemm_done_flag" 0)
          (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, sB1, chZero, hgd1, h1Read, r1, rOne]) rfl)
        set sB2 := ({
          mem := sB1.mem
          history := sB1.history ++ [.issued (cons g r1 p₀) (consGemmWaitEmit g r1 p₀ (chZero g))]
          pending := []
          pc := Function.update sB1.pc (cons g r1 p₀) (some (.ready (.consLocalReduce (chZero g)))) } : Config (PC g))
        have hnB2 : NoInit sB2.history := noInit_append_issued hnB1 _ _ (by simp [consGemmWaitEmit])
        have hpcB2 : sB2.pc (cons g r1 p₀) = some (.ready (.consLocalReduce (chZero g))) := by simp [sB2]
        have hb3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
          hnB2 hpcB2 (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
          (fun q hq => by
            simp only [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
              Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨_, _, rfl⟩ | ⟨_, rfl⟩
            · exact accessible_local_global 1 [0, m] "grouped_gemm_out" _
            · exact accessible_local_global 1 [0, m] "symm_reduce_buffer" _)
          (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]; rfl)
        set sB3 := ({ sB2 with
          mem := writeLocalMap sB2.mem (cons g r1 p₀) "symm_reduce_buffer"
            (consLocalRedVal g r1 (chZero g) p₀ sB2.mem)
          history := sB2.history ++ [.segment (cons g r1 p₀)
            (((L.program (cons g r1 p₀)).segment (.consLocalReduce (chZero g))).reads sB2.mem)
            (((L.program (cons g r1 p₀)).segment (.consLocalReduce (chZero g))).writes sB2.mem)]
          pc := Function.update sB2.pc (cons g r1 p₀)
            ((((L.program (cons g r1 p₀)).next (.consLocalReduce (chZero g)) sB2.mem).cursor)) } : Config (PC g))
        have hnB3 : NoInit sB3.history := noInit_append_segment hnB2 _ _ _
        have hpcB3 : sB3.pc (cons g r1 p₀) =
            some (.waiting (consBarArriveEmit g r1 p₀) [] fun _ => .consPostWait (chZero g)) := by
          simp [sB3, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, cfg, hp₀Ne0]
        have hb4 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
          rfl hnB3 hpcB3 rfl
          (by intro _ q _ hm; simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hm)
          (Fire.bump _ _ (Counter.value L.initialCount sB3.trace (gridBar r1)) (fun _ => rfl))
        set sB4 := ({
          mem := sB3.mem
          history := sB3.history ++ [.issued (cons g r1 p₀) (consBarArriveEmit g r1 p₀)]
          pending := []
          pc := Function.update sB3.pc (cons g r1 p₀) (some (.ready (.consPostWait (chZero g)))) } : Config (PC g))
        have hcell3 : ∀ q : Addr, q.region ≠ "symm_reduce_buffer" → sB4.mem.cell q = s.mem.cell q := by
          intro q hq; dsimp only [sB4, sB3, sB2, sB1]; rw [cons, writeLocalMap_cell _ _ _ _ (plain_red _), if_neg (fun hc => hq hc.2)]
        refine ⟨sc ++ [.agent (cons g r1 p₀), .agent (cons g r1 p₀), .agent (cons g r1 p₀), .agent (cons g r1 p₀)],
          sB4, run_append hrun (Run.cons hb1 (Run.cons hb2 (Run.cons hb3 (Run.cons hb4 (Run.nil _))))),
          rfl, noInit_append_issued hnB3 _ _ (by simp [consBarArriveEmit]), ?_,
          by rw [hcell3 _ (by simp [gemmDoneCell]), hgd0],
          by rw [hcell3 _ (by simp [gemmDoneCell]), hgd1],
          fun p h1 hp => by
            by_cases hpe : p = p₀
            · subst hpe; simp [sB4]
            · have hne : cons g r1 p ≠ cons g r1 p₀ := fun heq => hpe (cons_inj heq).2
              dsimp only [sB4, sB3, sB2, sB1]
              rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne,
                Function.update_of_ne hne]
              have : p.val ≠ m := fun e => hpe (Fin.ext e); exact hpcLt p h1 (by omega),
          fun p hp => by
            have hne : cons g r1 p ≠ cons g r1 p₀ := fun heq => by
              have : p.val = m := by simpa [p₀] using congrArg Fin.val (cons_inj heq).2
              omega
            dsimp only [sB4, sB3, sB2, sB1]
            rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne,
              Function.update_of_ne hne]; exact hpcGe p (Nat.le_of_succ_le hp),
          by have hne : cons g r0 p1 ≠ cons g r1 p₀ := fun heq => h1Ne0 (cons_inj heq).1.symm
             dsimp only [sB4, sB3, sB2, sB1]
             rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne,
               Function.update_of_ne hne]; exact hpc01⟩
        change Counter.value L.initialCount ((sB3.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r1) = _
        rw [barVal_append_bar, if_pos rfl]
        change Counter.value L.initialCount ((sB2.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r1) + 1 = _
        rw [barVal_append_seg]
        change Counter.value L.initialCount ((sB1.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (gridBar r1) + 1 = _
        rw [barVal_append_issued_none _ _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?])]
        change Counter.value L.initialCount ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r1) + 1 = _
        rw [barVal_append_seg, hbar]
  obtain ⟨sc4, s4, hr4, hpen4, hn4, hbar4, hgd4_0, _, hpc4_11, _, hpc4_01⟩ := hrestLoop g.P (by omega) (le_refl _)
  -- 4. Step `cons g r1 p1` through postWait (threshold = 1 * g.P since `withPreBarrier = false`!) → `consAllReduce` at `iRace`!
  have hpw1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn4 (hpc4_11 p1 (by simp [p1]) hP2)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s5a := ({ s4 with
    mem := s4.mem
    history := s4.history ++ [.segment (cons g r1 p1)
      (((L.program (cons g r1 p1)).segment (.consPostWait (chZero g))).reads s4.mem)
      (((L.program (cons g r1 p1)).segment (.consPostWait (chZero g))).writes s4.mem)]
    pc := Function.update s4.pc (cons g r1 p1)
      ((((L.program (cons g r1 p1)).next (.consPostWait (chZero g)) s4.mem).cursor)) } : Config (PC g))
  have hn5a : NoInit s5a.history := noInit_append_segment hn4 _ _ _
  have hpc5a : s5a.pc (cons g r1 p1) =
      some (.waiting (consBarWaitEmit g r1 p1 ((0 + 1) * g.P)) [] fun _ => .consAllReduce (chZero g)) := by
    simp [s5a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor, cfg, chZero]
  have hbar5a : Counter.value L.initialCount s5a.trace (gridBar r1) = g.P := by
    change Counter.value L.initialCount ((s4.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (gridBar r1) = _
    rw [barVal_append_seg, hbar4]
  have hpw2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w) (s := s5a)
    hpen4 hn5a hpc5a rfl
    (by intro _ q _ hm; simp [consBarWaitEmit, Event.accesses, gridBar] at hm)
    (Fire.wait _ _ _ _ _ g.P
      (by change some (Counter.value L.initialCount s5a.trace (gridBar r1)) = some g.P; rw [hbar5a])
      (by simp [Cmp.holds]))
  set s5b := ({
    mem := s5a.mem
    history := s5a.history ++ [.issued (cons g r1 p1) (consBarWaitEmit g r1 p1 ((0 + 1) * g.P))]
    pending := []
    pc := Function.update s5a.pc (cons g r1 p1) (some (.ready (.consAllReduce (chZero g)))) } : Config (PC g))
  have hn5b : NoInit s5b.history := noInit_append_issued hn5a _ _ (by simp [consBarWaitEmit])
  have hpc5b : s5b.pc (cons g r1 p1) = some (.ready (.consAllReduce (chZero g))) := by simp [s5b]
  have har := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn5b hpc5b (by simp [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg])
    (fun q hq => by
      simp only [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨peer, _, rfl⟩ | ⟨_, rfl⟩
      · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
      · exact accessible_local_global 1 [0, 1] "symm_output_buffer" _)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg]; rfl)
  set s5 := ({ s5b with
    mem := writeLocalMap s5b.mem (cons g r1 p1) "symm_output_buffer"
      (consAllReduceVal g (chZero g) p1 s5b.mem)
    history := s5b.history ++ [.segment (cons g r1 p1)
      (((L.program (cons g r1 p1)).segment (.consAllReduce (chZero g))).reads s5b.mem)
      (((L.program (cons g r1 p1)).segment (.consAllReduce (chZero g))).writes s5b.mem)]
    pc := Function.update s5b.pc (cons g r1 p1)
      ((((L.program (cons g r1 p1)).next (.consAllReduce (chZero g)) s5b.mem).cursor)) } : Config (PC g))
  have hn5 : NoInit s5.history := noInit_append_segment hn5b _ _ _
  let iRace := s5b.history.length
  -- 5. NEVER step `cons g r1 p1` again! Step `cons g r0 p1` through gemmWait → localReduce at `jRace > iRace`!
  have hpc5_01 : s5.pc (cons g r0 p1) = some (.ready (.consGemmWait (chZero g))) := by
    have hne : cons g r0 p1 ≠ cons g r1 p1 := fun heq => h1Ne0 (cons_inj heq).1.symm
    dsimp only [s5, s5b, s5a]
    rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne, hpc4_01]
  have hgd5_0 : s5.mem.cell (gemmDoneCell 0 0) = .of .nat 1 := by
    dsimp only [s5, s5b, s5a]; rw [cons, writeLocalMap_cell _ _ _ _ (plain_out _), if_neg (by simp [gemmDoneCell]), hgd4_0]
  have hl1 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn5 hpc5_01 (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg])
    (fun q hq => by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg] at hq)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, emptySeg]; rfl)
  set s6a := ({ s5 with
    mem := s5.mem
    history := s5.history ++ [.segment (cons g r0 p1)
      (((L.program (cons g r0 p1)).segment (.consGemmWait (chZero g))).reads s5.mem)
      (((L.program (cons g r0 p1)).segment (.consGemmWait (chZero g))).writes s5.mem)]
    pc := Function.update s5.pc (cons g r0 p1)
      ((((L.program (cons g r0 p1)).next (.consGemmWait (chZero g)) s5.mem).cursor)) } : Config (PC g))
  have hn6a : NoInit s6a.history := noInit_append_segment hn5 _ _ _
  have hpc6a : s6a.pc (cons g r0 p1) =
      some (.waiting (consGemmWaitEmit g r0 p1 (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
    simp [s6a, L, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
  have hl2 := neg_step_fire (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    rfl hn6a hpc6a rfl
    (by intro _ q _ hm; simp [consGemmWaitEmit, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_local_global 0 [0, 1] "gemm_done_flag" 0)
    (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, s6a, chZero, hgd5_0, h1Read, r0, rZero]) rfl)
  set s6b := ({
    mem := s6a.mem
    history := s6a.history ++ [.issued (cons g r0 p1) (consGemmWaitEmit g r0 p1 (chZero g))]
    pending := []
    pc := Function.update s6a.pc (cons g r0 p1) (some (.ready (.consLocalReduce (chZero g)))) } : Config (PC g))
  have hn6b : NoInit s6b.history := noInit_append_issued hn6a _ _ (by simp [consGemmWaitEmit])
  have hpc6b : s6b.pc (cons g r0 p1) = some (.ready (.consLocalReduce (chZero g))) := by simp [s6b]
  have hl3 := neg_step_seg (cfg := cfg) (inp := inp) (reach := reach) (w := w)
    hn6b hpc6b (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg])
    (fun q hq => by
      simp only [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨_, _, rfl⟩ | ⟨_, rfl⟩
      · exact accessible_local_global 0 [0, 1] "grouped_gemm_out" _
      · exact accessible_local_global 0 [0, 1] "symm_reduce_buffer" _)
    (by simp [multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg]; rfl)
  set sFin := ({ s6b with
    mem := writeLocalMap s6b.mem (cons g r0 p1) "symm_reduce_buffer"
      (consLocalRedVal g r0 (chZero g) p1 s6b.mem)
    history := s6b.history ++ [.segment (cons g r0 p1)
      (((L.program (cons g r0 p1)).segment (.consLocalReduce (chZero g))).reads s6b.mem)
      (((L.program (cons g r0 p1)).segment (.consLocalReduce (chZero g))).writes s6b.mem)]
    pc := Function.update s6b.pc (cons g r0 p1)
      ((((L.program (cons g r0 p1)).next (.consLocalReduce (chZero g)) s6b.mem).cursor)) } : Config (PC g))
  obtain ⟨schedFin, hRun⟩ : ∃ sched, Run L s0 sched sFin :=
    ⟨_, run_append (run_append (run_append (run_append hr1 hr2)
      (Run.cons hpa1 (Run.cons hpa2 (Run.nil _))))
      (run_append hr4 (Run.cons hpw1 (Run.cons hpw2 (Run.cons har (Run.nil _))))))
      (Run.cons hl1 (Run.cons hl2 (Run.cons hl3 (Run.nil _))))⟩
  let jRace := s6b.history.length
  let qRace := reduceCell g 0 0 0 1
  have hij : iRace < jRace := by simp [iRace, jRace, s6b, s6a, s5]
  have hgetI : sFin.history[iRace]? = some (.segment (cons g r1 p1)
      (((L.program (cons g r1 p1)).segment (.consAllReduce (chZero g))).reads s5b.mem)
      (((L.program (cons g r1 p1)).segment (.consAllReduce (chZero g))).writes s5b.mem)) := by
    have h1 : iRace < s6b.history.length := by simp [iRace, s6b, s6a, s5]
    have h2 : iRace < s6a.history.length := by simp [iRace, s6a, s5]
    have h3 : iRace < s5.history.length := by simp [iRace, s5]
    dsimp only [sFin]; rw [getElem?_append_old h1]
    dsimp only [s6b]; rw [getElem?_append_old h2]
    dsimp only [s6a]; rw [getElem?_append_old h3]
    dsimp only [s5]; exact getElem?_append_new s5b.history _
  have hgetJ : sFin.history[jRace]? = some (.segment (cons g r0 p1)
      (((L.program (cons g r0 p1)).segment (.consLocalReduce (chZero g))).reads s6b.mem)
      (((L.program (cons g r0 p1)).segment (.consLocalReduce (chZero g))).writes s6b.mem)) := by
    dsimp only [sFin, jRace]; exact getElem?_append_new s6b.history _
  have hlastI : ∀ k y, iRace < k → sFin.history[k]? = some y → y.program? ≠ some (cons g r1 p1) := by
    intro k y hk hget
    have hne : cons g r0 p1 ≠ cons g r1 p1 := fun heq => h1Ne0 (cons_inj heq).1.symm
    by_cases h1 : k = s5.history.length
    · subst h1
      have h2 : s5.history.length < s6a.history.length := by simp [s6a]
      have h3 : s5.history.length < s6b.history.length := by simp [s6b, s6a]
      dsimp only [sFin] at hget; rw [getElem?_append_old h3] at hget
      dsimp only [s6b] at hget; rw [getElem?_append_old h2] at hget
      dsimp only [s6a] at hget; rw [getElem?_append_new] at hget
      cases Option.some.inj hget; simp [Occurrence.program?, hne]
    · by_cases h2 : k = s6a.history.length
      · subst h2
        have h3 : s6a.history.length < s6b.history.length := by simp [s6b]
        dsimp only [sFin] at hget; rw [getElem?_append_old h3] at hget
        dsimp only [s6b] at hget; rw [getElem?_append_new] at hget
        cases Option.some.inj hget; simp [Occurrence.program?, hne]
      · have h3 : k = s6b.history.length := by
          have hl := (List.getElem?_eq_some_iff.mp hget).1
          simp [sFin, s6b, s6a, s5, iRace] at hl hk h1 h2 ⊢; omega
        subst h3; dsimp only [sFin] at hget; rw [getElem?_append_new] at hget
        cases Option.some.inj hget; simp [Occurrence.program?, hne]
  refine hdrf schedFin sFin hRun
    ⟨iRace, jRace, _, _, qRace, .load, .store, .plain, .plain, hij, hgetI, hgetJ, ?_, ?_,
     Or.inr rfl, by simp [Mode.AtomicFor], no_hb_from_final_segment hgetI hlastI⟩
  · simp only [seg_access_simp, true_and]; left
    simp only [L, multiRankLaunch, decodeAgent_cons, consProg, consAllReduceSeg, Set.mem_setOf_eq]
    exact ⟨r0, tZero g, rfl⟩
  · simp only [seg_access_simp, true_and]; right
    simp only [L, multiRankLaunch, decodeAgent_cons, consProg, consLocalReduceSeg, Set.mem_setOf_eq]
    exact ⟨tZero g, rfl⟩

/-! #### Negative 4: Dropped producer `gemm_done_flag` notify (`withProdPublish = false`, all `g : Geo`) -/

private def NoPublishInv (g : Geo) (s : Config (PC g)) : Prop :=
  s.pending = [] ∧
  s.mem.cell (gemmDoneCell 0 0) = .of .nat 0 ∧
  (s.pc (cons g (rZero g) (pZero g)) = some (.ready (.consGemmWait (chZero g))) ∨
   s.pc (cons g (rZero g) (pZero g)) =
     some (.waiting (consGemmWaitEmit g (rZero g) (pZero g) (chZero g)) []
       fun _ => .consLocalReduce (chZero g))) ∧
  (∀ a ch, s.pc a ≠ some (.ready (.prodPublish ch))) ∧
  (∀ a, ∀ e t k, s.pc a = some (.waiting e t k) →
    (∀ q m, e.event = .access .store q m → q ≠ gemmDoneCell 0 0) ∧
    (∀ q m, e.event = .access .update q m → q ≠ gemmDoneCell 0 0) ∧
    (∀ b, e.event = .bump b → b.counter ≠ .word (gemmDoneCell 0 0)) ∧
    t = [] ∧
    (∀ tr, e.event ≠ .initiate tr) ∧
    (∀ vs ch, k vs ≠ .prodPublish ch))

private theorem noPublishInv_step {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {s u : Config (PC g)} {c : Choice}
    (hi : NoPublishInv g s)
    (hs : step (multiRankLaunch g { withProdPublish := false } inp reach w) s c u) :
    NoPublishInv g u := by
  let cfg : LaunchCfg := { withProdPublish := false }
  obtain ⟨hpen, hgd, hcons0, hnoPub, hwait⟩ := hi
  cases hs with
  | deliver hout => simp [hpen] at hout
  | @segment a pc seg m' atPC hsegDef _ _ hrun =>
    have hmem_gd : m'.cell (gemmDoneCell 0 0) = .of .nat 0 := by
      subst hsegDef
      cases hdec : decodeAgent g a with
      | none =>
        simp [multiRankLaunch, hdec, idleProg, emptySeg] at hrun; subst hrun; exact hgd
      | some res =>
        rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
        · simp only [multiRankLaunch, hdec, consProg] at hrun
          cases pc with
          | consLocalReduce ch' =>
            simp only [consLocalReduceSeg, cons] at hrun; cases Option.some.inj hrun
            rw [writeLocalMap_cell _ _ _ _ (plain_red _), if_neg (by simp [gemmDoneCell]), hgd]
          | consAllReduce ch' =>
            simp only [consAllReduceSeg, cons] at hrun; cases Option.some.inj hrun
            rw [writeLocalMap_cell _ _ _ _ (plain_out _), if_neg (by simp [gemmDoneCell]), hgd]
          | prodStore _ | prodPublish _ | prodReset _ | prodDone | consGemmWait _
          | consPreWait _ | consPublish _ | consPoll _ _ | consPostArrive _ | consPostWait _ =>
            simp only [emptySeg] at hrun; cases Option.some.inj hrun; exact hgd
        · simp only [multiRankLaunch, hdec, prodProg] at hrun
          cases pc with
          | prodStore ch' =>
            by_cases hcc : ch' = ch
            · simp only [hcc, ↓reduceIte, prodStoreSeg, prod] at hrun; cases Option.some.inj hrun
              rw [writeLocalMap_cell _ _ _ _ (plain_gemm _), if_neg (by simp [gemmDoneCell]), hgd]
            · simp only [hcc, ↓reduceIte, emptySeg] at hrun; cases Option.some.inj hrun; exact hgd
          | prodReset ch' =>
            by_cases hcc : ch' = ch
            · simp only [hcc, ↓reduceIte, prodResetSeg, prod] at hrun; cases Option.some.inj hrun
              rw [writeLocalMap_cell _ _ _ _ (plain_cnt _), if_neg (by simp [gemmDoneCell]), hgd]
            · simp only [hcc, ↓reduceIte, emptySeg] at hrun; cases Option.some.inj hrun; exact hgd
          | prodPublish _ | prodDone | consGemmWait _ | consLocalReduce _ | consPreWait _
          | consPublish _ | consPoll _ _ | consPostArrive _ | consPostWait _ | consAllReduce _ =>
            simp only [emptySeg] at hrun; cases Option.some.inj hrun; exact hgd
    refine ⟨hpen, hmem_gd, ?_, ?_, ?_⟩
    · by_cases ha0 : a = cons g (rZero g) (pZero g)
      · subst ha0
        rw [atPC] at hcons0
        rcases hcons0 with h | h
        · cases Option.some.inj h; right
          simp [multiRankLaunch, decodeAgent_cons, consProg, Next.cursor]
        · cases h
      · dsimp only; rw [Function.update_of_ne (Ne.symm ha0)]; exact hcons0
    · intro b ch' hpc
      by_cases hba : b = a
      · subst hba; dsimp only at hpc; rw [Function.update_self] at hpc
        cases hnx : ((multiRankLaunch g { withProdPublish := false } inp reach w).program b).next pc s.mem <;>
          simp [hnx, Next.cursor] at hpc
      · dsimp only at hpc; rw [Function.update_of_ne hba] at hpc; exact hnoPub b ch' hpc
    · intro b e t k hpc
      by_cases hba : b = a
      · subst hba; dsimp only at hpc; rw [Function.update_self] at hpc
        cases hdec : decodeAgent g b with
        | none => simp [multiRankLaunch, hdec, idleProg, Next.cursor] at hpc
        | some res =>
          rcases res with ⟨r, p⟩ | ⟨r, ch, kk⟩
          · simp only [multiRankLaunch, hdec, consProg] at hpc
            cases pc with
            | consGemmWait ch' =>
              simp [Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
              simp [consGemmWaitEmit]
            | consLocalReduce ch' =>
              simp [Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
              simp [consBarArriveEmit, gridBar]
            | consPreWait ch' =>
              simp [Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
              refine ⟨by simp [consBarWaitEmit], by simp [consBarWaitEmit], by simp [consBarWaitEmit],
                rfl, by simp [consBarWaitEmit], fun _ _ => by split_ifs <;> simp⟩
            | consPublish ch' =>
              by_cases hp0 : p = pZero g
              · simp [hp0, Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
                refine ⟨by simp [consPublishEmit, topkDoneCell, gemmDoneCell],
                  by simp [consPublishEmit], by simp [consPublishEmit],
                  rfl, by simp [consPublishEmit], fun _ _ => by split_ifs <;> simp⟩
              · simp [hp0, Next.cursor] at hpc
            | consPoll ch' peer' =>
              by_cases hp0 : p = pZero g
              · simp [hp0, Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
                refine ⟨by simp [consPollEmit], by simp [consPollEmit], by simp [consPollEmit],
                  rfl, by simp [consPollEmit], fun _ _ => by split_ifs <;> simp⟩
              · simp [hp0, Next.cursor] at hpc
            | consPostArrive ch' =>
              simp [Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
              simp [consBarArriveEmit, gridBar]
            | consPostWait ch' =>
              simp [Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
              simp [consBarWaitEmit]
            | consAllReduce ch' =>
              by_cases hn : ch'.val + 1 < g.C
              · simp [hn, Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
                simp [consGemmWaitEmit]
              · simp [hn, Next.cursor] at hpc
            | prodStore _ | prodPublish _ | prodReset _ | prodDone =>
              simp [Next.cursor] at hpc
          · simp only [multiRankLaunch, hdec, prodProg] at hpc
            cases pc with
            | prodStore ch' =>
              by_cases hcc : ch' = ch
              · simp [hcc, Next.cursor] at hpc; rcases hpc with ⟨rfl, rfl, rfl⟩
                refine ⟨by simp [prodCounterEmit], by simp [prodCounterEmit, cntCell, gemmDoneCell],
                  by simp [prodCounterEmit], rfl, by simp [prodCounterEmit], fun vs _ => by
                    cases hhd : vs.head? with
                    | none => simp [hhd]
                    | some oc => cases oc with
                      | none => simp [hhd]
                      | some c => by_cases hc : c.readAs .nat = some (g.K - 1) <;> simp [hhd, hc]⟩
              · simp [hcc, Next.cursor] at hpc
            | prodPublish ch' => exact False.elim (hnoPub b ch' atPC)
            | prodReset _ | prodDone | consGemmWait _ | consLocalReduce _
            | consPreWait _ | consPublish _ | consPoll _ _ | consPostArrive _
            | consPostWait _ | consAllReduce _ =>
              simp [Next.cursor] at hpc
      · dsimp only at hpc; rw [Function.update_of_ne hba] at hpc; exact hwait b e t k hpc
  | @fire a e t k final vs atPC _ fg =>
    obtain ⟨hst, hup, hbm, htNil, hnoI, hkNoPub⟩ := hwait a e t k atPC
    subst htNil
    obtain ⟨m', pend', v, hf, hfin, _⟩ := fireGroup_single_inv fg
    have hpen' : pend' = [] ∧ m'.cell (gemmDoneCell 0 0) = .of .nat 0 := by
      cases hf with
      | load => exact ⟨hpen, hgd⟩
      | store _ p m _ =>
        exact ⟨hpen, by rw [(multiRankLaunch g cfg inp reach w).cells.read_other _ _ _ _ (hst p m rfl).symm, hgd]⟩
      | update _ p m _ =>
        exact ⟨hpen, by rw [(multiRankLaunch g cfg inp reach w).cells.read_other _ _ _ _ (hup p m rfl).symm, hgd]⟩
      | fence => exact ⟨hpen, hgd⟩
      | wait => exact ⟨hpen, hgd⟩
      | bump _ b old _ =>
        refine ⟨hpen, ?_⟩
        cases b with
        | mk counter op amount mode =>
          cases counter with
          | word q =>
            have hne : q ≠ gemmDoneCell 0 0 := fun heq => hbm ⟨.word q, op, amount, mode⟩ rfl (by rw [heq])
            change (w.put s.mem q (.of .nat (op.apply old amount))).cell (gemmDoneCell 0 0) = .of .nat 0
            rw [w.read_other _ _ _ _ hne.symm, hgd]
          | phase _ _ | rendezvous _ | delivered _ => exact hgd
      | discardAdd _ p _ _ _ =>
        have hne : p ≠ gemmDoneCell 0 0 := fun heq => hbm _ rfl (by rw [heq])
        exact ⟨hpen, by rw [(multiRankLaunch g cfg inp reach w).cells.read_other _ _ _ _ hne.symm, hgd]⟩
      | initiate _ tr _ => exact False.elim (hnoI tr rfl)
    subst hfin
    refine ⟨hpen'.1, hpen'.2, ?_, ?_, ?_⟩
    · by_cases ha0 : a = cons g (rZero g) (pZero g)
      · subst ha0
        rw [atPC] at hcons0
        rcases hcons0 with h | h
        · cases h
        · cases Option.some.inj h
          cases hf with
          | wait _ _ _ _ _ old hread henab =>
            have h0Read : (MemCell.of .nat 0).readAs .nat = some 0 := rfl
            simp [Machine.count?, hgd, h0Read, rZero, chZero] at hread
            subst hread; cases henab
      · dsimp only; rw [Function.update_of_ne (Ne.symm ha0)]; exact hcons0
    · intro b ch' hpc
      by_cases hba : b = a
      · subst hba; dsimp only at hpc; rw [Function.update_self] at hpc
        exact hkNoPub vs ch' (Cursor.ready.inj (Option.some.inj hpc))
      · dsimp only at hpc; rw [Function.update_of_ne hba] at hpc; exact hnoPub b ch' hpc
    · intro b e' t' k' hpc
      by_cases hba : b = a
      · subst hba; dsimp only at hpc; rw [Function.update_self] at hpc; cases hpc
      · dsimp only at hpc; rw [Function.update_of_ne hba] at hpc; exact hwait b e' t' k' hpc

/-- **Must-fail liveness negative (all `g : Geo`):** dropping producer `gemm_done_flag`
publication (`withProdPublish = false`) leaves `cons g 0 0` permanently blocked at
`gemm_done_flag[0, 0] == 1` on EVERY reachable run, refuting both `Completes` and
`CanCompleteFromEveryPrefix`. -/
theorem dropped_prod_publish_not_completes (g : Geo) (inp : Inputs g)
    (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ¬ Completes (multiRankLaunch g { withProdPublish := false } inp reach w) init ∧
    ¬ CanCompleteFromEveryPrefix (multiRankLaunch g { withProdPublish := false } inp reach w) init := by
  have hInv : ∀ sched f,
      Run (multiRankLaunch g { withProdPublish := false } inp reach w)
        ((multiRankLaunch g { withProdPublish := false } inp reach w).initial init) sched f →
      NoPublishInv g f := by
    intro sched f hrun
    have h0 : NoPublishInv g ((multiRankLaunch g { withProdPublish := false } inp reach w).initial init) :=
      ⟨rfl, (hclr (rZero g) (chZero g)).2.1,
       Or.inl (by simp [Launch.initial, multiRankLaunch, decodeAgent_cons]),
       fun a ch' hpc => by
         simp only [Launch.initial, multiRankLaunch] at hpc
         cases hdec : decodeAgent g a with
         | none => simp [hdec] at hpc
         | some res => rcases res with ⟨_, _⟩ | ⟨_, _, _⟩ <;> simp [hdec] at hpc,
       fun a e t k hpc => by
         simp only [Launch.initial] at hpc
         cases h : (multiRankLaunch g { withProdPublish := false } inp reach w).start a <;> simp [h] at hpc⟩
    have hgen : ∀ {s u sc}, NoPublishInv g s →
        Run (multiRankLaunch g { withProdPublish := false } inp reach w) s sc u → NoPublishInv g u := by
      intro s u sc hi hr
      induction hr with
      | nil => exact hi
      | cons hs _ ih => exact ih (noPublishInv_step hi hs)
    exact hgen h0 hrun
  have hNoComp : ∀ sched f,
      Run (multiRankLaunch g { withProdPublish := false } inp reach w)
        ((multiRankLaunch g { withProdPublish := false } inp reach w).initial init) sched f →
      ¬ Complete f := by
    intro sched f hrun hcomp
    have hpc0 := (hInv sched f hrun).2.2.1
    rw [hcomp.1 (cons g (rZero g) (pZero g))] at hpc0
    rcases hpc0 with h | h <;> cases h
  refine ⟨fun ⟨sched, final, hrun, hcomp, _⟩ => hNoComp sched final hrun hcomp,
    fun hcan => ?_⟩
  obtain ⟨rest, final, hrun, hcomp⟩ := hcan [] _ (Run.nil _)
  exact hNoComp rest final hrun hcomp

/-! ### Section 8: Axiom Hygiene & Pinned Trust Assumptions -/

#axiomsClean multiRank_sound
#axiomsClean multiRank_drf
#axiomsClean multiRank_no_fault
#axiomsClean multiRank_safe
#axiomsClean multiRank_can_complete_from_every_prefix
#axiomsClean multiRank_post
#axiomsClean multiRank_implements_all
#axiomsClean multiRank_completes
#axiomsClean multiRank_moe_reduce_ar
#axiomsClean multiRank_bf16_exact
#axiomsClean missing_peer_wait_not_drf
#axiomsClean no_post_barrier_not_drf
#axiomsClean no_pre_barrier_not_drf
#axiomsClean dropped_prod_publish_not_completes

/--
info: Trust assumptions used by multiRank_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_sound

/--
info: Trust assumptions used by multiRank_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_drf

/--
info: Trust assumptions used by multiRank_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_no_fault

/--
info: Trust assumptions used by multiRank_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_safe

/--
info: Trust assumptions used by multiRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by multiRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_completes

/--
info: Trust assumptions used by multiRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_implements_all

/--
info: Trust assumptions used by multiRank_moe_reduce_ar:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_moe_reduce_ar

/--
info: Trust assumptions used by multiRank_bf16_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_bf16_exact

/--
info: Trust assumptions used by missing_peer_wait_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions missing_peer_wait_not_drf

/--
info: Trust assumptions used by no_post_barrier_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions no_post_barrier_not_drf

/--
info: Trust assumptions used by no_pre_barrier_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions no_pre_barrier_not_drf

/--
info: Trust assumptions used by dropped_prod_publish_not_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions dropped_prod_publish_not_completes

end VeriTile.Bench.MoeReduceAR.MultiRank

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_sound ⊆
  [VeriTile.Bench.MoeReduceAR.MultiRank.Geo, VeriTile.Bench.MoeReduceAR.MultiRank.Inputs,
   VeriTile.Bench.MoeReduceAR.MultiRank.PC,
   VeriTile.Bench.MoeReduceAR.MultiRank.repMultiRankLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.MultiRank.ClearedFlags, VeriTile.Bench.MoeReduceAR.MultiRank.Geo,
   VeriTile.Bench.MoeReduceAR.MultiRank.Inputs, VeriTile.Bench.MoeReduceAR.MultiRank.PC,
   VeriTile.Bench.MoeReduceAR.MultiRank.repMultiRankLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_implements_all ⊆
  [VeriTile.Bench.MoeReduceAR.MultiRank.ClearedFlags, VeriTile.Bench.MoeReduceAR.MultiRank.Geo,
   VeriTile.Bench.MoeReduceAR.MultiRank.Inputs, VeriTile.Bench.MoeReduceAR.MultiRank.PC,
   VeriTile.Bench.MoeReduceAR.MultiRank.multiRankPost,
   VeriTile.Bench.MoeReduceAR.MultiRank.repMultiRankLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_completes ⊆
  [VeriTile.Bench.MoeReduceAR.MultiRank.ClearedFlags, VeriTile.Bench.MoeReduceAR.MultiRank.Geo,
   VeriTile.Bench.MoeReduceAR.MultiRank.Inputs, VeriTile.Bench.MoeReduceAR.MultiRank.PC,
   VeriTile.Bench.MoeReduceAR.MultiRank.repMultiRankLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]
