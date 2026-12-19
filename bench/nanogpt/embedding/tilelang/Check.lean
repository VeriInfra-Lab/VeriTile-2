import bench.nanogpt.embedding.Spec
import bench.nanogpt.embedding.tilelang.Kernels
import bench.nanogpt.embedding.tilelang.Correct
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Concrete, closed, zero-hypothesis witnesses and negative controls for nanoGPT
embedding forward and backward in TileLang (K-N.3, #200).

All fixtures use asymmetric buffer contents keyed by distinct region names (`Idx`, `Wte`,
`Wpe`, `Out`, `dOut`, `dWte`, `dWpe`, `Other`) — no state hypotheses and no `#guard`-only
region-name premises are needed because `Correct.addr_ne_of_simple` proves all buffer
region-name inequalities inside the Lean kernel.

Shared concrete fixture (`N = 3, T_seq = 2, V = 3, C = 2`):
- `raw3 = ![1, 2, 1]` (repeated token ID `1` at `n = 0` and `n = 2`; unvisited token `0`;
  position wrap-around `2 % 2 = 0 = 0 % 2`).
- `wte3 = [[1, 2], [10, 20], [100, 200]]`
- `wpe2 = [[3, 4], [30, 40]]`
- `dout3 = [[3, 5], [7, 11], [13, 17]]`
- `dLmHead3 = [[100, 101], [200, 201], [300, 301]]`
- Unrelated sentinel cell `Other[0] = 777`, out-of-slice guard cell `Out[6] = 999`.

Witnesses proved below (all `#axiomsClean` and `#print_trust_assumptions: none`):
1. `witness_forward_grid`: scrambled covering schedule over all 6 CTAs of `forwardKernel`,
   verifying all 6 outputs (`[13, 24; 130, 240; 13, 24]`) and frame preservation on
   `Out[6] = 999`, `Idx[0] = 1`, and `Other[0] = 777` for every `RoundingModel R`.
2. `witness_backward_repeated_id_tied`: existence of a complete S3 `Run` AND universal
   postcondition over EVERY complete concurrent S3 interleaving of `backwardLaunch` with
   tied weights (`dWte[1, 1] = 201 + 5 + 17 = 223`, `dWte[2, 0] = 300 + 7 = 307`,
   unvisited `dWte[0, 0] = 100`, wrapped `dWpe[0, 0] = 3 + 13 = 16`, `dWpe[1, 1] = 11`,
   and frame preservation on `Idx[0] = 1` and `Other[0] = 777`).
3. `witness_backward_untied`: untied corollary (`dLmHead = 0`, `initWpe = 0`):
   `dWte[1, 1] = 22`, `dWte[2, 0] = 7`, `dWte[0, 0] = 0`, `dWpe[0, 0] = 16`.
4. `witness_storeScatter_fails`: replacing `T.atomic_add` with plain store gives 0 atomic
   ops, an S2 `Conflict` on repeated token `1`, order-dependent results (`17 ≠ 5`), and
   disagreement with `Spec.wteGradTied` (`17 ≠ 223`).
5. `witness_noPos_forward_fails`: omitting `+ Wpe[pos, c]` writes `10 ≠ 13 = Spec.forward`.
6. `witness_outOfRange_id_fails`: `rawOob3 = ![1, 3, 1]` violates `Spec.IdsInRange 3` and
   causes `forwardKernel.evalFloatThread` to return `.error "element index outside region"`. -/
namespace VeriTile.Bench.NanoGPT.Embedding.Tile.Check

open VeriTile VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.Embedding
open VeriTile.Bench.NanoGPT.Embedding.Tile

noncomputable section

/-! ### 1. Shared concrete asymmetric fixture (`N = 3, T_seq = 2, V = 3, C = 2`) -/

private def raw3 : Fin 3 → ℤ := ![1, 2, 1]

private theorem raw3_inRange : Spec.IdsInRange 3 raw3 := by
  intro n
  fin_cases n <;> simp [raw3]

private def rawOob3 : Fin 3 → ℤ := ![1, 3, 1]

private def wte3 : Fin 3 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 10
  | ⟨1, _⟩, ⟨1, _⟩ => 20
  | ⟨2, _⟩, ⟨0, _⟩ => 100
  | ⟨2, _⟩, ⟨1, _⟩ => 200

private def wpe2 : Fin 2 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 3
  | ⟨0, _⟩, ⟨1, _⟩ => 4
  | ⟨1, _⟩, ⟨0, _⟩ => 30
  | ⟨1, _⟩, ⟨1, _⟩ => 40

private def dout3 : Fin 3 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 3
  | ⟨0, _⟩, ⟨1, _⟩ => 5
  | ⟨1, _⟩, ⟨0, _⟩ => 7
  | ⟨1, _⟩, ⟨1, _⟩ => 11
  | ⟨2, _⟩, ⟨0, _⟩ => 13
  | ⟨2, _⟩, ⟨1, _⟩ => 17

private def dLmHead3 : Fin 3 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 100
  | ⟨0, _⟩, ⟨1, _⟩ => 101
  | ⟨1, _⟩, ⟨0, _⟩ => 200
  | ⟨1, _⟩, ⟨1, _⟩ => 201
  | ⟨2, _⟩, ⟨0, _⟩ => 300
  | ⟨2, _⟩, ⟨1, _⟩ => 301

private def zeroWpe2 : Fin 2 → Fin 2 → ℝ := fun _ _ => 0

private def zeroLmHead3 : Fin 3 → Fin 2 → ℝ := fun _ _ => 0

private theorem name_str_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  intro h
  exact addr_ne_of_simple (i := 0) (j := 0) h1 h2 h3 h4
    (congrArg (fun name => Addr.mk (.global 0) ⟨name⟩ 0) h)

/-- Concrete, closed, fully asymmetric forward `DistState` keyed by region name and offset. -/
private def fwdState3 : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 then
        if a.region.name = (`Idx).toString then
          if h : a.offset < 3 then .of .int (raw3 ⟨a.offset, h⟩) else .of .fp32 none
        else if a.region.name = (`Wte).toString then
          if h : a.offset < 6 then
            .of .fp32 (some (wte3 ⟨a.offset / 2, by omega⟩ ⟨a.offset % 2, by omega⟩))
          else .of .fp32 none
        else if a.region.name = (`Wpe).toString then
          if h : a.offset < 4 then
            .of .fp32 (some (wpe2 ⟨a.offset / 2, by omega⟩ ⟨a.offset % 2, by omega⟩))
          else .of .fp32 none
        else if a.region.name = (`Out).toString then
          if a.offset = 6 then .of .fp32 (some 999) else .of .fp32 none
        else if a.region.name = (`Other).toString ∧ a.offset = 0 then
          .of .fp32 (some 777)
        else .of .fp32 none
      else .of .fp32 none }

private theorem fwdState3_idx (n : Fin 3) :
    fwdState3.cell (addr `Idx n.val) = .of .int (raw3 n) := by
  simp only [fwdState3, addr, ↓reduceIte, n.isLt, ↓reduceDIte]

private theorem fwdState3_wte (v : Fin 3) (c : Fin 2) :
    fwdState3.cell (addr `Wte (v.val * 2 + c.val)) = .of .fp32 (some (wte3 v c)) := by
  have hne : (`Wte).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have hlt : v.val * 2 + c.val < 6 := by omega
  have hdiv : (v.val * 2 + c.val) / 2 = v.val := by omega
  have hmod : (v.val * 2 + c.val) % 2 = c.val := by omega
  simp only [fwdState3, addr, hne, ↓reduceIte, hlt, ↓reduceDIte]
  have hv : (⟨(v.val * 2 + c.val) / 2, by omega⟩ : Fin 3) = v := Fin.ext hdiv
  have hc : (⟨(v.val * 2 + c.val) % 2, by omega⟩ : Fin 2) = c := Fin.ext hmod
  rw [hv, hc]

private theorem fwdState3_wpe (t : Fin 2) (c : Fin 2) :
    fwdState3.cell (addr `Wpe (t.val * 2 + c.val)) = .of .fp32 (some (wpe2 t c)) := by
  have hne1 : (`Wpe).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have hne2 : (`Wpe).toString ≠ (`Wte).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have hlt : t.val * 2 + c.val < 4 := by omega
  have hdiv : (t.val * 2 + c.val) / 2 = t.val := by omega
  have hmod : (t.val * 2 + c.val) % 2 = c.val := by omega
  simp only [fwdState3, addr, hne1, hne2, ↓reduceIte, hlt, ↓reduceDIte]
  have ht : (⟨(t.val * 2 + c.val) / 2, by omega⟩ : Fin 2) = t := Fin.ext hdiv
  have hc : (⟨(t.val * 2 + c.val) % 2, by omega⟩ : Fin 2) = c := Fin.ext hmod
  rw [ht, hc]

private theorem fwdState3_out6 :
    fwdState3.cell (addr `Out 6) = .of .fp32 (some 999) := by
  have h1 : (`Out).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`Out).toString ≠ (`Wte).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h3 : (`Out).toString ≠ (`Wpe).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  simp only [fwdState3, addr, h1, h2, h3, ↓reduceIte]

private theorem fwdState3_other0 :
    fwdState3.cell (addr `Other 0) = .of .fp32 (some 777) := by
  have h1 : (`Other).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`Other).toString ≠ (`Wte).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h3 : (`Other).toString ≠ (`Wpe).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h4 : (`Other).toString ≠ (`Out).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  simp only [fwdState3, addr, h1, h2, h3, h4, and_self, ↓reduceIte]

/-- Concrete, closed, fully asymmetric backward `DistState` parameterized by initial `dWte`. -/
private def mkBwdState3 (initWte : Fin 3 → Fin 2 → ℝ) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 then
        if a.region.name = (`Idx).toString then
          if h : a.offset < 3 then .of .int (raw3 ⟨a.offset, h⟩) else .of .fp32 none
        else if a.region.name = (`dOut).toString then
          if h : a.offset < 6 then
            .of .fp32 (some (dout3 ⟨a.offset / 2, by omega⟩ ⟨a.offset % 2, by omega⟩))
          else .of .fp32 none
        else if a.region.name = (`dWte).toString then
          if h : a.offset < 6 then
            .of .fp32 (some (initWte ⟨a.offset / 2, by omega⟩ ⟨a.offset % 2, by omega⟩))
          else .of .fp32 none
        else if a.region.name = (`dWpe).toString then
          if a.offset < 4 then .of .fp32 (some 0) else .of .fp32 none
        else if a.region.name = (`Other).toString ∧ a.offset = 0 then
          .of .fp32 (some 777)
        else .of .fp32 none
      else .of .fp32 none }

private theorem mkBwdState3_idx (initWte : Fin 3 → Fin 2 → ℝ) (n : Fin 3) :
    (mkBwdState3 initWte).cell (addr `Idx n.val) = .of .int (raw3 n) := by
  simp only [mkBwdState3, addr, ↓reduceIte, n.isLt, ↓reduceDIte]

private theorem mkBwdState3_dout (initWte : Fin 3 → Fin 2 → ℝ) (n : Fin 3) (c : Fin 2) :
    (mkBwdState3 initWte).cell (addr `dOut (n.val * 2 + c.val)) = .of .fp32 (some (dout3 n c)) := by
  have h1 : (`dOut).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have hlt : n.val * 2 + c.val < 6 := by omega
  have hdiv : (n.val * 2 + c.val) / 2 = n.val := by omega
  have hmod : (n.val * 2 + c.val) % 2 = c.val := by omega
  simp only [mkBwdState3, addr, h1, ↓reduceIte, hlt, ↓reduceDIte]
  have hn : (⟨(n.val * 2 + c.val) / 2, by omega⟩ : Fin 3) = n := Fin.ext hdiv
  have hc : (⟨(n.val * 2 + c.val) % 2, by omega⟩ : Fin 2) = c := Fin.ext hmod
  rw [hn, hc]

private theorem mkBwdState3_dwte (initWte : Fin 3 → Fin 2 → ℝ) (v : Fin 3) (c : Fin 2) :
    (mkBwdState3 initWte).cell (addr `dWte (v.val * 2 + c.val)) = .of .fp32 (some (initWte v c)) := by
  have h1 : (`dWte).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`dWte).toString ≠ (`dOut).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have hlt : v.val * 2 + c.val < 6 := by omega
  have hdiv : (v.val * 2 + c.val) / 2 = v.val := by omega
  have hmod : (v.val * 2 + c.val) % 2 = c.val := by omega
  simp only [mkBwdState3, addr, h1, h2, ↓reduceIte, hlt, ↓reduceDIte]
  have hv : (⟨(v.val * 2 + c.val) / 2, by omega⟩ : Fin 3) = v := Fin.ext hdiv
  have hc : (⟨(v.val * 2 + c.val) % 2, by omega⟩ : Fin 2) = c := Fin.ext hmod
  rw [hv, hc]

private theorem mkBwdState3_dwpe (initWte : Fin 3 → Fin 2 → ℝ) (t : Fin 2) (c : Fin 2) :
    (mkBwdState3 initWte).cell (addr `dWpe (t.val * 2 + c.val)) = .of .fp32 (some (zeroWpe2 t c)) := by
  have h1 : (`dWpe).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`dWpe).toString ≠ (`dOut).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h3 : (`dWpe).toString ≠ (`dWte).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have hlt : t.val * 2 + c.val < 4 := by omega
  simp only [mkBwdState3, addr, h1, h2, h3, ↓reduceIte, hlt, zeroWpe2]

private theorem mkBwdState3_other0 (initWte : Fin 3 → Fin 2 → ℝ) :
    (mkBwdState3 initWte).cell (addr `Other 0) = .of .fp32 (some 777) := by
  have h1 : (`Other).toString ≠ (`Idx).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`Other).toString ≠ (`dOut).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h3 : (`Other).toString ≠ (`dWte).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  have h4 : (`Other).toString ≠ (`dWpe).toString :=
    name_str_ne (by decide) (by decide) (by decide) (by decide)
  simp only [mkBwdState3, addr, h1, h2, h3, h4, and_self, ↓reduceIte]

/-- Concrete out-of-range forward state with `Idx = [1, 3, 1]` (`3 ≥ V = 3`). -/
private def oobState3 : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region.name = (`Idx).toString then
        if h : a.offset < 3 then .of .int (rawOob3 ⟨a.offset, h⟩) else .of .fp32 none
      else .of .fp32 none }

/-! ### 2. Concrete forward grid witness (scrambled schedule, arbitrary `RoundingModel`) -/

private def scrambledOrder32 : List (Fin 3 × Fin 2) :=
  [(2, 1), (0, 0), (1, 1), (2, 0), (0, 1), (1, 0)]

private theorem scrambledOrder32_nodup : scrambledOrder32.Nodup := by decide

private theorem scrambledOrder32_covers (n : Fin 3) (c : Fin 2) :
    (n, c) ∈ scrambledOrder32 := by
  fin_cases n <;> fin_cases c <;> decide

/-- Closed concrete forward witness (`N = 3, T_seq = 2, V = 3, C = 2`, scrambled CTA order,
zero state hypotheses): verifies all 6 outputs (`13, 24, 130, 240, 13, 24`) and full frame
preservation on `Out[6] = 999`, `Idx[0] = 1`, and `Other[0] = 777` for every `RoundingModel R`. -/
theorem witness_forward_grid (R : RoundingModel) :
    ∃ sFinal, runForwardGrid R 3 2 3 2 scrambledOrder32 fwdState3 = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 13) ∧
      sFinal.cell (addr `Out 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 24) ∧
      sFinal.cell (addr `Out 2) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 130) ∧
      sFinal.cell (addr `Out 3) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 240) ∧
      sFinal.cell (addr `Out 4) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 13) ∧
      sFinal.cell (addr `Out 5) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 24) ∧
      sFinal.cell (addr `Out 6) = .of .fp32 (some 999) ∧
      sFinal.cell (addr `Idx 0) = .of .int 1 ∧
      sFinal.cell (addr `Other 0) = .of .fp32 (some 777) := by
  obtain ⟨sFinal, hRun, hOut, hFrame⟩ :=
    forward_grid R (N := 3) (T_seq := 2) (V := 3) (C := 2)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      raw3 raw3_inRange wte3 wpe2 scrambledOrder32 scrambledOrder32_nodup scrambledOrder32_covers
      fwdState3 (by decide) fwdState3_idx fwdState3_wte fwdState3_wpe
  refine ⟨sFinal, hRun, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hOut ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [show (0 : Nat) = (⟨0, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
    congr 2; simp [Spec.forward, Spec.ids, raw3, wte3, wpe2]; norm_num
  · have h := hOut ⟨0, by decide⟩ ⟨1, by decide⟩
    rw [show (1 : Nat) = (⟨0, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
    congr 2; simp [Spec.forward, Spec.ids, raw3, wte3, wpe2]; norm_num
  · have h := hOut ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [show (2 : Nat) = (⟨1, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
    congr 2; simp [Spec.forward, Spec.ids, raw3, wte3, wpe2]; norm_num
  · have h := hOut ⟨1, by decide⟩ ⟨1, by decide⟩
    rw [show (3 : Nat) = (⟨1, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
    congr 2; simp [Spec.forward, Spec.ids, raw3, wte3, wpe2]; norm_num
  · have h := hOut ⟨2, by decide⟩ ⟨0, by decide⟩
    rw [show (4 : Nat) = (⟨2, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
    congr 2; simp [Spec.forward, Spec.ids, raw3, wte3, wpe2]; norm_num
  · have h := hOut ⟨2, by decide⟩ ⟨1, by decide⟩
    rw [show (5 : Nat) = (⟨2, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
    congr 2; simp [Spec.forward, Spec.ids, raw3, wte3, wpe2]; norm_num
  · rw [hFrame (addr `Out 6) (fun n c h => by
      have hoff := congrArg Addr.offset h
      dsimp [addr] at hoff
      omega)]
    exact fwdState3_out6
  · rw [hFrame (addr `Idx 0) (fun n c => addr_ne_of_simple (by decide) (by decide) (by decide) (by decide))]
    exact fwdState3_idx ⟨0, by decide⟩
  · rw [hFrame (addr `Other 0) (fun n c => addr_ne_of_simple (by decide) (by decide) (by decide) (by decide))]
    exact fwdState3_other0

/-! ### 3. Concrete backward witnesses (repeated token ID, tied & untied, all S3 interleavings) -/

/-- Closed concrete tied-weight backward witness (`N = 3, T_seq = 2, V = 3, C = 2`,
repeated token ID `1` at `n = 0, 2`, position wrap `2 % 2 = 0`, unvisited token `0`):
proves BOTH non-vacuity (`∃ cs f, Run ... ∧ Complete f`) AND exact final values for
EVERY complete concurrent S3 interleaving (including `dWte[1, 1] = 201 + 5 + 17 = 223`,
`dWpe[0, 0] = 3 + 13 = 16`, unvisited `dWte[0, 0] = 100`, and frame preservation). -/
theorem witness_backward_repeated_id_tied (R : RoundingModel) :
    (∃ cs f, Run (backwardLaunch R 3 2 3 2)
        ((backwardLaunch R 3 2 3 2).initial (mkBwdState3 dLmHead3)) cs f ∧
      Complete f) ∧
    (∀ cs f,
      Run (backwardLaunch R 3 2 3 2)
        ((backwardLaunch R 3 2 3 2).initial (mkBwdState3 dLmHead3)) cs f →
      Complete f →
      f.mem.cell (addr `dWte 0) = .of .fp32 (some 100) ∧
      f.mem.cell (addr `dWte 1) = .of .fp32 (some 101) ∧
      f.mem.cell (addr `dWte 2) = .of .fp32 (some 216) ∧
      f.mem.cell (addr `dWte 3) = .of .fp32 (some 223) ∧
      f.mem.cell (addr `dWte 4) = .of .fp32 (some 307) ∧
      f.mem.cell (addr `dWte 5) = .of .fp32 (some 312) ∧
      f.mem.cell (addr `dWpe 0) = .of .fp32 (some 16) ∧
      f.mem.cell (addr `dWpe 1) = .of .fp32 (some 22) ∧
      f.mem.cell (addr `dWpe 2) = .of .fp32 (some 7) ∧
      f.mem.cell (addr `dWpe 3) = .of .fp32 (some 11) ∧
      f.mem.cell (addr `Idx 0) = .of .int 1 ∧
      f.mem.cell (addr `Other 0) = .of .fp32 (some 777)) := by
  constructor
  · exact backward_run_exists R (N := 3) (T_seq := 2) (V := 3) (C := 2)
      (by decide) (by decide) (by decide)
      (mkBwdState3 dLmHead3) raw3 raw3_inRange dout3 dLmHead3 zeroWpe2
      (mkBwdState3_idx dLmHead3) (mkBwdState3_dout dLmHead3)
      (mkBwdState3_dwte dLmHead3) (mkBwdState3_dwpe dLmHead3)
  · intro cs f hRun hComp
    obtain ⟨hWte, hWpe, hFrame⟩ :=
      backward_correct R (N := 3) (T_seq := 2) (V := 3) (C := 2)
        (by decide) (by decide) (by decide)
        (mkBwdState3 dLmHead3) raw3 raw3_inRange dout3 dLmHead3 zeroWpe2
        (mkBwdState3_idx dLmHead3) (mkBwdState3_dout dLmHead3)
        (mkBwdState3_dwte dLmHead3) (mkBwdState3_dwpe dLmHead3) hRun hComp
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · have h := hWte ⟨0, by decide⟩ ⟨0, by decide⟩
      rw [show (0 : Nat) = (⟨0, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
      congr 2; simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
    · have h := hWte ⟨0, by decide⟩ ⟨1, by decide⟩
      rw [show (1 : Nat) = (⟨0, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
      congr 2; simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
    · have h := hWte ⟨1, by decide⟩ ⟨0, by decide⟩
      rw [show (2 : Nat) = (⟨1, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
      norm_num
    · have h := hWte ⟨1, by decide⟩ ⟨1, by decide⟩
      rw [show (3 : Nat) = (⟨1, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
      norm_num
    · have h := hWte ⟨2, by decide⟩ ⟨0, by decide⟩
      rw [show (4 : Nat) = (⟨2, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
      norm_num
    · have h := hWte ⟨2, by decide⟩ ⟨1, by decide⟩
      rw [show (5 : Nat) = (⟨2, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
      norm_num
    · have h := hWpe ⟨0, by decide⟩ ⟨0, by decide⟩
      rw [show (0 : Nat) = (⟨0, by decide⟩ : Fin 2).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wpeGrad, zeroWpe2, Finset.sum_filter, Fin.sum_univ_three, dout3]
      norm_num
    · have h := hWpe ⟨0, by decide⟩ ⟨1, by decide⟩
      rw [show (1 : Nat) = (⟨0, by decide⟩ : Fin 2).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wpeGrad, zeroWpe2, Finset.sum_filter, Fin.sum_univ_three, dout3]
      norm_num
    · have h := hWpe ⟨1, by decide⟩ ⟨0, by decide⟩
      rw [show (2 : Nat) = (⟨1, by decide⟩ : Fin 2).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wpeGrad, zeroWpe2, Finset.sum_filter, Fin.sum_univ_three, dout3]
    · have h := hWpe ⟨1, by decide⟩ ⟨1, by decide⟩
      rw [show (3 : Nat) = (⟨1, by decide⟩ : Fin 2).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
      congr 2
      simp [Spec.wpeGrad, zeroWpe2, Finset.sum_filter, Fin.sum_univ_three, dout3]
    · rw [hFrame (addr `Idx 0)
        (fun v c => addr_ne_of_simple (by decide) (by decide) (by decide) (by decide))
        (fun t c => addr_ne_of_simple (by decide) (by decide) (by decide) (by decide))]
      exact mkBwdState3_idx dLmHead3 ⟨0, by decide⟩
    · rw [hFrame (addr `Other 0)
        (fun v c => addr_ne_of_simple (by decide) (by decide) (by decide) (by decide))
        (fun t c => addr_ne_of_simple (by decide) (by decide) (by decide) (by decide))]
      exact mkBwdState3_other0 dLmHead3

/-- Closed concrete untied backward witness (`dLmHead = 0, initWpe = 0`):
repeated token `1` sums to `dWte[1, 1] = 5 + 17 = 22`, unvisited token `0` stays `0`,
and wrapped position `0` sums to `dWpe[0, 0] = 3 + 13 = 16`. -/
theorem witness_backward_untied (R : RoundingModel) :
    ∀ cs f,
      Run (backwardLaunch R 3 2 3 2)
        ((backwardLaunch R 3 2 3 2).initial (mkBwdState3 zeroLmHead3)) cs f →
      Complete f →
      f.mem.cell (addr `dWte 0) = .of .fp32 (some 0) ∧
      f.mem.cell (addr `dWte 3) = .of .fp32 (some 22) ∧
      f.mem.cell (addr `dWte 4) = .of .fp32 (some 7) ∧
      f.mem.cell (addr `dWpe 0) = .of .fp32 (some 16) := by
  intro cs f hRun hComp
  obtain ⟨hWte, hWpe⟩ :=
    backward_correct_untied R (N := 3) (T_seq := 2) (V := 3) (C := 2)
      (by decide) (by decide) (by decide)
      (mkBwdState3 zeroLmHead3) raw3 raw3_inRange dout3
      (mkBwdState3_idx zeroLmHead3) (mkBwdState3_dout zeroLmHead3)
      (mkBwdState3_dwte zeroLmHead3) (mkBwdState3_dwpe zeroLmHead3) hRun hComp
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h := hWte ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [show (0 : Nat) = (⟨0, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
    congr 2
  · have h := hWte ⟨1, by decide⟩ ⟨1, by decide⟩
    rw [show (3 : Nat) = (⟨1, by decide⟩ : Fin 3).val * 2 + (⟨1, by decide⟩ : Fin 2).val from rfl, h]
    congr 2
    simp [Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dout3]
    norm_num
  · have h := hWte ⟨2, by decide⟩ ⟨0, by decide⟩
    rw [show (4 : Nat) = (⟨2, by decide⟩ : Fin 3).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
    congr 2
    simp [Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dout3]
  · have h := hWpe ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [show (0 : Nat) = (⟨0, by decide⟩ : Fin 2).val * 2 + (⟨0, by decide⟩ : Fin 2).val from rfl, h]
    congr 2
    simp [Spec.wpeGrad, Finset.sum_filter, Fin.sum_univ_three, dout3]
    norm_num

/-! ### 4. Concrete negative-control witnesses -/

/-- Closed negative witness 1: replacing `T.atomic_add` with plain store on `raw3 = [1, 2, 1]`
at repeated token `1` (`n₁ = 0, n₂ = 2, c = 1`) has 0 atomic ops, exhibits an S2 `Conflict`,
produces order-dependent outputs (`17 ≠ 5`), and disagrees with `Spec.wteGradTied` (`17 ≠ 223`). -/
theorem witness_storeScatter_fails :
    (storeScatterBackwardKernel 3 2 3 2).tileOps = .ok [] ∧
    Conflict
      (ctaAgent 0 1, .access .store (addr `dWte 3) .plain)
      (ctaAgent 2 1, .access .store (addr `dWte 3) .plain) ∧
    ∃ s₁₂ s₂₁,
      (evalStoreScatterCTA RoundingModel.triv 3 2 3 2 0 1 (mkBwdState3 dLmHead3) >>=
        evalStoreScatterCTA RoundingModel.triv 3 2 3 2 2 1) = .ok s₁₂ ∧
      (evalStoreScatterCTA RoundingModel.triv 3 2 3 2 2 1 (mkBwdState3 dLmHead3) >>=
        evalStoreScatterCTA RoundingModel.triv 3 2 3 2 0 1) = .ok s₂₁ ∧
      s₁₂.cell (addr `dWte 3) = .of .fp32 (some 17) ∧
      s₂₁.cell (addr `dWte 3) = .of .fp32 (some 5) ∧
      s₁₂.cell (addr `dWte 3) ≠ s₂₁.cell (addr `dWte 3) ∧
      s₁₂.cell (addr `dWte 3) ≠
        .of .fp32 (some (Spec.wteGradTied dLmHead3 (Spec.ids raw3 raw3_inRange) dout3 ⟨1, by decide⟩ ⟨1, by decide⟩)) := by
  have h := storeScatter_backward_fails (N := 3) (T_seq := 2) (V := 3) (C := 2)
    (by decide) (by decide) (by decide)
    (mkBwdState3 dLmHead3) raw3 raw3_inRange dout3 dLmHead3
    ⟨0, by decide⟩ ⟨2, by decide⟩ rfl ⟨1, by decide⟩
    (mkBwdState3_idx dLmHead3) (mkBwdState3_dout dLmHead3)
  rcases h with ⟨htops, hconf, s₁₂, s₂₁, h12, h21, hc12, hc21, hneOrd, hneSpec⟩
  have hspecVal : Spec.wteGradTied dLmHead3 (Spec.ids raw3 raw3_inRange) dout3
      (Spec.ids raw3 raw3_inRange ⟨0, by decide⟩) ⟨1, by decide⟩ = 223 := by
    simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_three, raw3, dLmHead3, dout3]
    norm_num
  have hne1 : dout3 ⟨0, by decide⟩ ⟨1, by decide⟩ ≠ dout3 ⟨2, by decide⟩ ⟨1, by decide⟩ := by
    norm_num [dout3]
  have hne2 : Spec.wteGradTied dLmHead3 (Spec.ids raw3 raw3_inRange) dout3
      (Spec.ids raw3 raw3_inRange ⟨0, by decide⟩) ⟨1, by decide⟩ ≠
      dout3 ⟨2, by decide⟩ ⟨1, by decide⟩ := by
    rw [hspecVal]; norm_num [dout3]
  refine ⟨htops, hconf, s₁₂, s₂₁, h12, h21, ?_, ?_, ?_, ?_⟩
  · simpa [Spec.ids, raw3, dout3] using hc12
  · simpa [Spec.ids, raw3, dout3] using hc21
  · simpa [Spec.ids, raw3] using hneOrd hne1
  · simpa [Spec.ids, raw3] using hneSpec hne2

/-- Closed negative witness 2: omitting `+ Wpe[pos, c]` in `noPosForwardKernel` writes
`Out[0, 0] = 10` instead of `Spec.forward = 13`. -/
theorem witness_noPos_forward_fails :
    ∃ sBad,
      (noPosForwardKernel 3 2 3 2).evalFloatThread RoundingModel.triv ⟨0, [0, 0]⟩ 0 fwdState3 =
        .ok sBad ∧
      sBad.cell (addr `Out 0) = .of .fp32 (some 10) ∧
      sBad.cell (addr `Out 0) ≠
        .of .fp32 (some (Spec.forward (by decide) (Spec.ids raw3 raw3_inRange) wte3 wpe2
          ⟨0, by decide⟩ ⟨0, by decide⟩)) := by
  have h := noPos_forward_fails (N := 3) (T_seq := 2) (V := 3) (C := 2)
    (by decide) (by decide) (by decide) (by decide) (by decide)
    fwdState3 (by decide) raw3 raw3_inRange wte3 wpe2 ⟨0, by decide⟩ ⟨0, by decide⟩
    (by norm_num [wpe2]) (fwdState3_idx ⟨0, by decide⟩)
    (fwdState3_wte (Spec.ids raw3 raw3_inRange ⟨0, by decide⟩) ⟨0, by decide⟩)
  simpa [Spec.ids, raw3, wte3] using h

/-- Closed negative witness 3: out-of-range token ID `rawOob3 1 = 3` (with `V = 3`)
violates `Spec.IdsInRange 3` and causes `forwardKernel` to return
`.error "element index outside region"`. -/
theorem witness_outOfRange_id_fails (R : RoundingModel) :
    ¬ Spec.IdsInRange 3 rawOob3 ∧
    (forwardKernel 3 2 3 2).evalFloatThread R ⟨0, [1, 0]⟩ 0 oobState3 =
      .error "element index outside region" := by
  exact outOfRange_id_fails R (N := 3) (T_seq := 2) (V := 3) (C := 2)
    (by decide) (by decide) (by decide) (by decide)
    oobState3 (by decide) rawOob3 ⟨1, by decide⟩ ⟨0, by decide⟩
    (by norm_num [rawOob3]) (Or.inr (by norm_num [rawOob3]))
    (by simp [oobState3, addr, rawOob3])

/-! ### 5. Axiom and trust-assumption audits -/

#axiomsClean witness_forward_grid
#axiomsClean witness_backward_repeated_id_tied
#axiomsClean witness_backward_untied
#axiomsClean witness_storeScatter_fails
#axiomsClean witness_noPos_forward_fails
#axiomsClean witness_outOfRange_id_fails

/--
info: Trust assumptions used by witness_forward_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_forward_grid

/--
info: Trust assumptions used by witness_backward_repeated_id_tied:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_backward_repeated_id_tied

/--
info: Trust assumptions used by witness_backward_untied:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_backward_untied

/--
info: Trust assumptions used by witness_storeScatter_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_storeScatter_fails

/--
info: Trust assumptions used by witness_noPos_forward_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_noPos_forward_fails

/--
info: Trust assumptions used by witness_outOfRange_id_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_outOfRange_id_fails

end

end VeriTile.Bench.NanoGPT.Embedding.Tile.Check
