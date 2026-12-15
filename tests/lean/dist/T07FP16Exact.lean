import bench.dist.tutorials.T07.FP16Exact
import bench.dist.tutorials.T02.Correct
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Zero-`open private` external client for `VeriTile.Bench.T07.FP16Exact` (#1734):

1. **Binary16 boundary checks:** verifies `FP16Word.toRat?` and `roundFP16` on signed zeros,
   subnormals, normal endpoints, max finite (`65504`), overflow (`65520 → +∞`), and nearest-even
   rounding (`2049 → 2048`).
2. **Positive whole-launch T07 witness (`multiNode_implementsAll_fp16_exact`,
   `multiNode_concrete_cell_two_orders`):** instantiates `t07_implementsAll_fp16_exact` on the
   `2 × 2` multi-node persistent AllGather-GEMM launch (`K = 65`, partial K tail `BK = 64`,
   `sms = 2`, 2 turns/CTA, all four writer paths) with finite FP16 inputs satisfying `ExactDot`,
   and verifies concrete cell `(dst = 1, r = 256, c = 0)` equals `134` under both forward
   (`List.finRange 65`) and reversed (`(List.finRange 65).reverse`) reduction orders.
3. **Positive fractional-dyadic witness (`frac_dot_exact_two_orders`):** exact FP16 fractional
   inputs (`1/2`, `1/4`, `1/8`) yielding `5/8` under two distinct reduction orders.
4. **Negative example 1 — FP32 fold rounding & order dependence on a live T07 launch
   (`neg_not_exactDot`, `neg_order_dependence`, `neg_t07_conclusion_fails_without_exactDot`):**
   exact finite FP16 inputs `[4096, 1, -4096]` × `[4096, 1, 4096]` (products `[2^24, 1, -2^24]`,
   exact mathematical sum `1`, representable in FP16) violate `ExactDot` because `2^24 + 1`
   rounds to `2^24` in FP32; on a completed `1 × 2` T07 launch, signed `t07_implementsAll`
   produces `MemCell.of .fp16 (some 1)` whereas `cellFP16Output` in order `[0, 1, 2]` decodes
   to `some 0 ≠ some 1`, and order `[0, 2, 1]` decodes to `some 1` (order-dependent).
5. **Negative example 2 — FP16 epilogue rounding when FP32 fold is exact
   (`epilogue_rounding_not_exactDot`, `epilogue_rounding_differs`):** exact FP16 inputs
   `[2048, 1]` × `[1, 1]` satisfy `ExactPrefixFP32` in every order yet fail `finalFP16`
   (`2049` rounds to `2048` in FP16).
6. **Closed whole-launch instance (`closed_implementsAll_fp16_exact`, `closed_run_two_orders`):**
   discharges every premise of `t07_implementsAll_fp16_exact` by a closed term on one shape
   (single-node `1 × 2`, `K = 65`, `BK = 64`, `sms = 2`; `RelayStreamOrder` is proved, not
   assumed, because there are no relay hops), and shows the post is reached: a completed run
   exists, and cell `(dst = 1, r = 128, c = 5)` reads `132` and equals `cellFP16Output` under the
   forward and reversed reduction orders. -/

namespace VeriTile.Tests.Dist.T07FP16Exact
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.FP16Exact

/-! ### Suite 1: IEEE 754 binary16 encoding/rounding checks -/

theorem fp16_boundary_checks :
    (roundFP16 0 Bool.false).raw = 0x0000 ∧
    (roundFP16 0 Bool.true).raw = 0x8000 ∧
    (FP16Word.ofBits 0x0001).toRat? = some (FP.pow2 (-24)) ∧
    (FP16Word.ofBits 0x03ff).toRat? = some (1023 * FP.pow2 (-24)) ∧
    (FP16Word.ofBits 0x0400).toRat? = some (FP.pow2 (-14)) ∧
    (roundFP16 1).raw = 0x3c00 ∧
    (roundFP16 4096).raw = 0x6c00 ∧
    (roundFP16 (-4096)).raw = 0xec00 ∧
    (roundFP16 65504).raw = 0x7bff ∧
    (roundFP16 65520).raw = 0x7c00 ∧
    (roundFP16 2049).toRat? = some 2048 := by
  decide +kernel

/-! ### Suite 2: Positive whole-launch T07 witness (2 × 2 multi-node, K = 65) -/

noncomputable section

private abbrev writer : CellWrites := VeriTile.Bench.T02.RouteB.Example.writer

/-- 2-node × 2-PE (4-rank) persistent multi-turn, multi-K-block geometry with partial K tail. -/
def multiNodeShape : GlobalShape where
  n := 2
  l := 2
  rows := 128
  bm := 128
  N := 256
  K := 65
  bn := 256
  bk := 64
  sms := ⟨2, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

def posAVal (r _row k : Nat) : Rat :=
  if k = 0 then ((r + 1 : Nat) : Rat) else 1

def posBVal (d _col _k : Nat) : Rat :=
  ((d + 1 : Nat) : Rat)

def posAWord (r row k : Nat) : FP16Word :=
  roundFP16 (posAVal r row k)

def posBWord (d col k : Nat) : FP16Word :=
  roundFP16 (posBVal d col k)

private theorem posA_finite (r : Fin 4) (row : Nat) (_hrow : row < 128) (k : Fin 65) :
    (posAWord r.val row k.val).toRat? = some (posAVal r.val row k.val) := by
  unfold posAWord posAVal
  by_cases hk : k.val = 0
  · simp only [hk, ↓reduceIte]
    exact representableFP16_int ((r.val + 1 : Nat) : Int) (by omega) Bool.false
  · simp only [hk, ↓reduceIte]
    decide +kernel

private theorem posB_finite (d : Fin 4) (col : Nat) (_hcol : col < 256) (k : Fin 65) :
    (posBWord d.val col k.val).toRat? = some (posBVal d.val col k.val) := by
  unfold posBWord posBVal
  exact representableFP16_int ((d.val + 1 : Nat) : Int) (by omega) Bool.false

private theorem pos_exactDot (dst : Fin 4) (r c : Nat) (hr : r < 512) (_hc : c < 256) :
    ExactDot (fun k : Fin 65 => posAVal (r / 128) (r % 128) k.val)
      (fun k : Fin 65 => posBVal dst.val c k.val) := by
  let p : Fin 65 → Int := fun k =>
    (if k.val = 0 then ((r / 128 + 1 : Nat) : Int) else 1) * ((dst.val + 1 : Nat) : Int)
  have hdiv : r / 128 < 4 := by omega
  have hp_bound : ∀ k : Fin 65, (p k).natAbs ≤ 16 := by
    intro k
    dsimp only [p]
    have hd : dst.val < 4 := dst.isLt
    by_cases hk : k.val = 0
    · simp only [hk, ↓reduceIte]
      have h1 : (r / 128 + 1) * (dst.val + 1) ≤ 4 * 4 := Nat.mul_le_mul (by omega) (by omega)
      have hnat : ((((r / 128 + 1 : Nat) : Int) * ((dst.val + 1 : Nat) : Int))).natAbs =
          (r / 128 + 1) * (dst.val + 1) := by
        rw [← Int.natCast_mul, Int.natAbs_natCast]
      omega
    · simp only [hk, ↓reduceIte, one_mul, Int.natAbs_natCast]
      omega
  have hL1 : (∑ k : Fin 65, (p k).natAbs) ≤ 2 ^ 24 := by
    calc (∑ k : Fin 65, (p k).natAbs)
        ≤ ∑ _k : Fin 65, 16 := Finset.sum_le_sum fun k _ => hp_bound k
      _ = 65 * 16 := by simp [Finset.sum_const]
      _ ≤ 2 ^ 24 := by decide
  have hFinal : (∑ k : Fin 65, p k).natAbs ≤ 2048 := by
    have hnn : ∀ k : Fin 65, (0 : Int) ≤ p k := by
      intro k
      dsimp only [p]
      by_cases hk : k.val = 0 <;> simp only [hk, ↓reduceIte] <;> positivity
    have hle16 : ∀ k : Fin 65, p k ≤ 16 := by
      intro k
      have h1 := hp_bound k
      have h2 := hnn k
      omega
    have hsum_nn : (0 : Int) ≤ ∑ k : Fin 65, p k := Finset.sum_nonneg fun k _ => hnn k
    have hsum_le : (∑ k : Fin 65, p k) ≤ 1040 := by
      calc (∑ k : Fin 65, p k)
          ≤ ∑ _k : Fin 65, (16 : Int) := Finset.sum_le_sum fun k _ => hle16 k
        _ = 1040 := by simp [Finset.sum_const]
    omega
  refine exactDot_of_int _ _ p (fun k => ?_) hL1 hFinal
  dsimp only [p, posAVal, posBVal]
  by_cases hk : k.val = 0
  · simp only [hk, ↓reduceIte]
    push_cast
    rfl
  · simp only [hk, ↓reduceIte]
    push_cast
    rfl

private def k17InitView (g : GlobalShape) (pid : Nat) : BlockState :=
  ({ (default : BlockState) with pids := fun _ => pid } : BlockState)
    |>.setReg "M" .int [] (Tile.scalar (g.M : Int))
    |>.setReg "N" .int [] (Tile.scalar (g.N : Int))
    |>.setReg "K" .int [] (Tile.scalar (g.K : Int))

def makeInit (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) : DistState where
  numRanks := g.w
  context a :=
    match a with
    | .cta ⟨_, [pid, 2]⟩ => (DistState.single (k17InitView g pid)).context a
    | _ => (DistState.single default).context a
  cell p :=
    match p with
    | ⟨.global r, reg, off⟩ =>
      if reg = "ready" then MemCell.of .nat (if off = r then g.value else 0)
      else if reg = "A" then
        let row := off / g.K
        let k := off % g.K
        if row / g.rows = r then MemCell.of .fp16 (some (aIn r (row % g.rows) k))
        else MemCell.of .fp16 (some 55)
      else if reg = "B" then
        MemCell.of .fp16 (some (bIn r (off / g.K) (off % g.K)))
      else if reg = "C" then
        MemCell.of .fp16 (some 73)
      else MemCell.of .nat 0
    | _ => MemCell.of .nat 0

private theorem makeInit_ok (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) :
    g.InitData aIn bIn (makeInit g aIn bIn) where
  numRanks := rfl
  localA := by
    intro r row hrow k hk
    have hdiv : ((r.val * g.rows + row) * g.K + k) / g.K = r.val * g.rows + row := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : ((r.val * g.rows + row) * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    have hdivR : (r.val * g.rows + row) / g.rows = r.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt hrow, Nat.zero_add]
    have hmodR : (r.val * g.rows + row) % g.rows = row := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrow]
    simp [makeInit, GlobalShape.aCell, hdiv, hmod, hdivR, hmodR]
  localB := by
    intro r col _ k hk
    have hdiv : (col * g.K + k) / g.K = col := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : (col * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    simp [makeInit, GlobalShape.bCell, hdiv, hmod]
  readyInit := by
    intro dst src
    by_cases heq : src = dst
    · subst heq; simp [makeInit, GlobalShape.readyCell]
    · have hne : src.val ≠ dst.val := fun h => heq (Fin.ext h)
      simp [makeInit, GlobalShape.readyCell, heq, hne]
  relayMarkInit := by
    intro dst src
    simp [makeInit, GlobalShape.relayMarkWord]
  k17Init := by
    intro dst pid
    refine ⟨rfl, ?_, ?_, ?_⟩
    · change (k17InitView g pid.val).regs .int [] "M" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "N" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "K" = _; simp [k17InitView, BlockState.setReg]

/-- Positive witness instantiating `t07_implementsAll_fp16_exact` on the 2 × 2 multi-node
persistent launch (`K = 65`, partial K tail, overwriting sentinel `C = 73`). -/
theorem multiNode_implementsAll_fp16_exact (order : multiNodeShape.RelayStreamOrder) :
    ImplementsAll (multiNodeShape.t07Launch writer)
      (makeInit multiNodeShape (fun r row k => (posAVal r row k : ℝ))
        (fun d col k => (posBVal d col k : ℝ)))
      (fun final =>
        ∀ (dst : Fin 4) (r c : Nat) (hr : r < 512) (hc : c < 256),
          final.mem.cell (multiNodeShape.cCell dst.val r c) =
            MemCell.of .fp16 (some (allGatherGemm
              (specA multiNodeShape (fun r' row k => (posAVal r' row k : ℝ)))
              (specB multiNodeShape (fun d col k => (posBVal d col k : ℝ))) dst
              (finProdFinEquiv
                (⟨r / 128, (Nat.div_lt_iff_lt_mul multiNodeShape.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
                 ⟨r % 128, Nat.mod_lt r multiNodeShape.posRows⟩),
               ⟨c, hc⟩, PUnit.unit))) ∧
          ∀ (ord : List (Fin 65)), ord.Perm (List.finRange 65) →
            ((cellFP16Output multiNodeShape posAWord posBWord dst r c ord).toRat?).map
              (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) =
              some (final.mem.cell (multiNodeShape.cCell dst.val r c))) :=
  t07_implementsAll_fp16_exact multiNodeShape writer posAWord posBWord posAVal posBVal
    (makeInit_ok multiNodeShape _ _) order posA_finite posB_finite pos_exactDot

/-- Concrete cell readback on a completed schedule of the 2 × 2 multi-node launch:
at `(dst = 1, r = 256, c = 0)`, the output cell equals `MemCell.of .fp16 (some 134)` and
matches `cellFP16Output` under both forward (`List.finRange 65`) and reversed
(`(List.finRange 65).reverse`) reduction orders. -/
theorem multiNode_concrete_cell_two_orders (order : multiNodeShape.RelayStreamOrder) :
    let ordFwd : List (Fin 65) := List.finRange 65
    let ordRev : List (Fin 65) := (List.finRange 65).reverse
    ordFwd ≠ ordRev ∧
    (cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordFwd).toRat? = some 134 ∧
    (cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordRev).toRat? = some 134 ∧
    ∃ sched final,
      Run (multiNodeShape.t07Launch writer)
        ((multiNodeShape.t07Launch writer).initial
          (makeInit multiNodeShape (fun r row k => (posAVal r row k : ℝ))
            (fun d col k => (posBVal d col k : ℝ))))
        sched final ∧
      Complete final ∧
      final.mem.cell (multiNodeShape.cCell 1 256 0) = MemCell.of .fp16 (some (134 : ℝ)) ∧
      ((cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordFwd).toRat?).map
        (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) =
        some (final.mem.cell (multiNodeShape.cCell 1 256 0)) ∧
      ((cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordRev).toRat?).map
        (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) =
        some (final.mem.cell (multiNodeShape.cCell 1 256 0)) := by
  intro ordFwd ordRev
  have hne : ordFwd ≠ ordRev := by decide
  have hfwd_perm : ordFwd.Perm (List.finRange 65) := List.Perm.refl _
  have hrev_perm : ordRev.Perm (List.finRange 65) := List.reverse_perm _
  have hsum134 : (∑ k : Fin 65, posAVal (256 / 128) (256 % 128) k.val * posBVal 1 0 k.val) = 134 := by
    decide +kernel
  have hfwd_val : (cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordFwd).toRat? =
      some 134 := by
    change (fp16Dot (fun k : Fin 65 => posAWord 2 0 k.val)
      (fun k : Fin 65 => posBWord 1 0 k.val) ordFwd).toRat? = some 134
    rw [fp16Dot_exact _ _ (fun k : Fin 65 => posAVal 2 0 k.val)
        (fun k : Fin 65 => posBVal 1 0 k.val)
        (posA_finite ⟨2, by decide⟩ 0 (by decide))
        (posB_finite ⟨1, by decide⟩ 0 (by decide))
        (pos_exactDot ⟨1, by decide⟩ 256 0 (by decide) (by decide)) ordFwd hfwd_perm, hsum134]
  have hrev_val : (cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordRev).toRat? =
      some 134 := by
    change (fp16Dot (fun k : Fin 65 => posAWord 2 0 k.val)
      (fun k : Fin 65 => posBWord 1 0 k.val) ordRev).toRat? = some 134
    rw [fp16Dot_exact _ _ (fun k : Fin 65 => posAVal 2 0 k.val)
        (fun k : Fin 65 => posBVal 1 0 k.val)
        (posA_finite ⟨2, by decide⟩ 0 (by decide))
        (posB_finite ⟨1, by decide⟩ 0 (by decide))
        (pos_exactDot ⟨1, by decide⟩ 256 0 (by decide) (by decide)) ordRev hrev_perm, hsum134]
  obtain ⟨sched, final, hrun, hcomp, _⟩ :=
    multiNodeShape.t07_completes writer
      (makeInit_ok multiNodeShape (fun r row k => (posAVal r row k : ℝ))
        (fun d col k => (posBVal d col k : ℝ))) order
  have ⟨_, hfp⟩ := (multiNode_implementsAll_fp16_exact order).2 sched final hrun hcomp
    ⟨1, by decide⟩ 256 0 (by decide) (by decide)
  have hfwd_cell := hfp ordFwd hfwd_perm
  have hrev_cell := hfp ordRev hrev_perm
  have hcell_val : final.mem.cell (multiNodeShape.cCell 1 256 0) = MemCell.of .fp16 (some (134 : ℝ)) := by
    have hfc : ((cellFP16Output multiNodeShape posAWord posBWord ⟨1, by decide⟩ 256 0 ordFwd).toRat?).map
        (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) =
        some (final.mem.cell (multiNodeShape.cCell 1 256 0)) := hfwd_cell
    rw [hfwd_val] at hfc
    simp only [Option.map_some, Option.some.injEq] at hfc
    simpa using hfc.symm
  exact ⟨hne, hfwd_val, hrev_val, sched, final, hrun, hcomp, hcell_val, hfwd_cell, hrev_cell⟩

/-! ### Suite 3: Exact fractional-dyadic dot product under two orders -/

def fracAVal : Fin 3 → Rat
  | ⟨0, _⟩ => 1 / 2
  | ⟨1, _⟩ => 1 / 4
  | ⟨2, _⟩ => 1 / 2

def fracBVal : Fin 3 → Rat
  | ⟨0, _⟩ => 1 / 2
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 1 / 4

def fracAWord (k : Fin 3) : FP16Word := roundFP16 (fracAVal k)
def fracBWord (k : Fin 3) : FP16Word := roundFP16 (fracBVal k)

theorem frac_dot_exact_two_orders :
    ExactDot fracAVal fracBVal ∧
    (fp16Dot fracAWord fracBWord [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]).toRat? = some (5 / 8) ∧
    (fp16Dot fracAWord fracBWord [⟨2, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩]).toRat? = some (5 / 8) := by
  have hExact : ExactDot fracAVal fracBVal := by
    constructor
    · intro ord hperm
      have hlen : ord.length = 3 := by simpa using hperm.length_eq
      match ord, hlen with
      | [a, b, c], _ =>
        have hmem : ∀ x ∈ [a, b, c], x = ⟨0, by decide⟩ ∨ x = ⟨1, by decide⟩ ∨ x = ⟨2, by decide⟩ := by
          intro x _
          fin_cases x <;> simp
        fin_cases a <;> fin_cases b <;> fin_cases c
        all_goals
          refine ⟨?_, ?_, ?_, trivial⟩
          all_goals intro z; cases z <;> decide +kernel
    · intro z
      cases z <;> decide +kernel
  refine ⟨hExact, ?_, ?_⟩ <;> decide +kernel

/-! ### Suite 4: Negative example 1 — FP32 fold rounding & order dependence on a live T07 launch -/

/-- Single-node `1 × 2` T07 geometry with `K = 3` (zero relay hops). -/
def negShape : GlobalShape where
  n := 1
  l := 2
  rows := 128
  bm := 128
  N := 128
  K := 3
  bn := 128
  bk := 64
  sms := ⟨1, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

private theorem negShape_no_relay : negShape.RelayStreamOrder := by
  intro src dst hnode _
  have hs : src.val < 2 := src.isLt
  have hd : dst.val < 2 := dst.isLt
  exfalso
  apply hnode
  change src.val / 2 = dst.val / 2
  omega

/-- Exact finite FP16 inputs whose products are `[2^24, 1, -2^24]` (mathematical sum `1`). -/
def negAVal (_r _row k : Nat) : Rat :=
  if k = 0 then 4096 else if k = 1 then 1 else -4096

def negBVal (_d _col k : Nat) : Rat :=
  if k = 0 then 4096 else if k = 1 then 1 else 4096

def negAWord (r row k : Nat) : FP16Word := roundFP16 (negAVal r row k)
def negBWord (d col k : Nat) : FP16Word := roundFP16 (negBVal d col k)

theorem neg_inputs_exact_fp16 (r row d col : Nat) (k : Fin 3) :
    (negAWord r row k.val).toRat? = some (negAVal r row k.val) ∧
    (negBWord d col k.val).toRat? = some (negBVal d col k.val) := by
  unfold negAWord negBWord negAVal negBVal
  fin_cases k <;> decide +kernel

/-- The `2^24 + 1 = 16777217` partial sum rounds to `2^24 = 16777216` in FP32, so `ExactDot` fails
even though every input is an exact FP16 word and the final sum `1` is exact in FP16. -/
theorem neg_not_exactDot :
    ¬ ExactDot (fun k : Fin 3 => negAVal 0 0 k.val) (fun k : Fin 3 => negBVal 0 0 k.val) := by
  intro h
  have hord := h.prefixFP32 (List.finRange 3) (List.Perm.refl _)
  have hstep2 : RepresentableFP32 (0 + 4096 * 4096 + 1 * 1) := hord.2.1
  have hbad := hstep2 Bool.false
  have himp : (FP.round .fp32 .ieeeValue (0 + 4096 * 4096 + 1 * 1) Bool.false).toRat? ≠
      some (0 + 4096 * 4096 + 1 * 1) := by decide +kernel
  exact himp hbad

/-- Without `ExactDot`, the FP32 fold followed by FP16 rounding depends on reduction order:
`[0, 1, 2]` folds `((0 + 2^24) + 1) + (-2^24) = 0`, whereas `[0, 2, 1]` folds
`((0 + 2^24) + (-2^24)) + 1 = 1`. -/
theorem neg_order_dependence :
    let ord1 : List (Fin 3) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]
    let ord2 : List (Fin 3) := [⟨0, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩]
    ord1.Perm (List.finRange 3) ∧
    ord2.Perm (List.finRange 3) ∧
    (cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord1).toRat? = some 0 ∧
    (cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord2).toRat? = some 1 ∧
    cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord1 ≠
      cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord2 := by
  refine ⟨by decide, by decide, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- Negative live-launch witness: on a completed run of `negShape.t07Launch writer` with exact
FP16 inputs `[4096, 1, -4096]` × `[4096, 1, 4096]`, signed `t07_implementsAll` produces
`MemCell.of .fp16 (some 1)` at `C[0][0, 0]`, whereas the FP32-folded / FP16-rounded value in
order `[0, 1, 2]` decodes to `0 ≠ 1`. Thus the conclusion of `t07_implementsAll_fp16_exact`
strictly fails without `ExactDot`. -/
theorem neg_t07_conclusion_fails_without_exactDot :
    let ord1 : List (Fin 3) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]
    ∃ sched final,
      Run (negShape.t07Launch writer)
        ((negShape.t07Launch writer).initial
          (makeInit negShape (fun r row k => (negAVal r row k : ℝ))
            (fun d col k => (negBVal d col k : ℝ))))
        sched final ∧
      Complete final ∧
      final.mem.cell (negShape.cCell 0 0 0) = MemCell.of .fp16 (some (1 : ℝ)) ∧
      ((cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord1).toRat?).map
        (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) ≠
        some (final.mem.cell (negShape.cCell 0 0 0)) := by
  intro ord1
  obtain ⟨sched, final, hrun, hcomp, _⟩ :=
    negShape.t07_completes writer
      (makeInit_ok negShape (fun r row k => (negAVal r row k : ℝ))
        (fun d col k => (negBVal d col k : ℝ))) negShape_no_relay
  have hcell := (VeriTile.Bench.T07.t07_implementsAll negShape writer
    (makeInit_ok negShape (fun r row k => (negAVal r row k : ℝ))
      (fun d col k => (negBVal d col k : ℝ))) negShape_no_relay).2 sched final hrun hcomp
    ⟨0, by decide⟩ 0 0 (by decide) (by decide)
  have hsum1 : allGatherGemm
      (specA negShape (fun r row k => (negAVal r row k : ℝ)))
      (specB negShape (fun d col k => (negBVal d col k : ℝ))) ⟨0, by decide⟩
      (finProdFinEquiv
        (⟨0 / negShape.rows, (Nat.div_lt_iff_lt_mul negShape.posRows).mpr (by decide)⟩,
         ⟨0 % negShape.rows, Nat.mod_lt 0 negShape.posRows⟩),
       ⟨0, by decide⟩, PUnit.unit) = (1 : ℝ) := by
    rw [allGatherGemm_apply]
    unfold specA specB
    change ∑ k : Fin 3, (negAVal 0 0 k.val : ℝ) * (negBVal 0 0 k.val : ℝ) = (1 : ℝ)
    rw [Fin.sum_univ_three]
    norm_num [negAVal, negBVal]
  have hcell1 : final.mem.cell (negShape.cCell 0 0 0) = MemCell.of .fp16 (some (1 : ℝ)) := by
    rw [hcell, hsum1]
  have hfp0 : (cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord1).toRat? = some 0 := by
    decide +kernel
  have hne : ((cellFP16Output negShape negAWord negBWord ⟨0, by decide⟩ 0 0 ord1).toRat?).map
      (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) ≠
      some (final.mem.cell (negShape.cCell 0 0 0)) := by
    rw [hfp0, hcell1]
    simp only [Option.map_some, ne_eq, Option.some.injEq]
    intro heq
    have hval := congrArg (fun m => m.readAs .fp16) heq
    simp [MemCell.of, MemCell.readAs] at hval
    have hreal : (0 : ℝ) = (1 : ℝ) := by simpa using WithBot.coe_inj.mp hval
    norm_num at hreal
  exact ⟨sched, final, hrun, hcomp, hcell1, hne⟩

/-! ### Suite 5: Negative example 2 — FP16 epilogue rounding when FP32 fold is exact -/

def epiAVal : Fin 2 → Rat
  | ⟨0, _⟩ => 2048
  | ⟨1, _⟩ => 1

def epiBVal : Fin 2 → Rat
  | _ => 1

def epiAWord (k : Fin 2) : FP16Word := roundFP16 (epiAVal k)
def epiBWord (k : Fin 2) : FP16Word := roundFP16 (epiBVal k)

/-- Every FP32 partial sum is exact in every permutation of `Fin 2`, yet the final sum `2049`
is not representable in IEEE 754 binary16 and rounds to `2048`, so `ExactDot` fails and
`fp16Dot` strictly differs from the exact sum `2049`. -/
theorem epilogue_rounding_differs :
    (∀ ord : List (Fin 2), ord.Perm (List.finRange 2) →
      ExactPrefixFP32 0 (ord.map fun k => epiAVal k * epiBVal k)) ∧
    ¬ ExactDot epiAVal epiBVal ∧
    (∑ k : Fin 2, epiAVal k * epiBVal k) = 2049 ∧
    (fp16Dot epiAWord epiBWord [⟨0, by decide⟩, ⟨1, by decide⟩]).toRat? = some 2048 := by
  have hprefix : ∀ ord : List (Fin 2), ord.Perm (List.finRange 2) →
      ExactPrefixFP32 0 (ord.map fun k => epiAVal k * epiBVal k) := by
    intro ord hperm
    have hlen : ord.length = 2 := by simpa using hperm.length_eq
    match ord, hlen with
    | [a, b], _ =>
      fin_cases a <;> fin_cases b
      all_goals
        refine ⟨?_, ?_, trivial⟩
        all_goals intro z; cases z <;> decide +kernel
  have hnot : ¬ ExactDot epiAVal epiBVal := by
    intro h
    have hfin := h.finalFP16 Bool.false
    have himp : (roundFP16 (∑ k : Fin 2, epiAVal k * epiBVal k) Bool.false).toRat? ≠
        some (∑ k : Fin 2, epiAVal k * epiBVal k) := by decide +kernel
    exact himp hfin
  exact ⟨hprefix, hnot, by decide +kernel, by decide +kernel⟩

/-! ### Suite 6: Closed whole-launch instance (every premise discharged on one shape) -/

/-- Single-node 1 × 2 shape, K = 65, BK = 64 (partial K tail), 2 turns per CTA:
no relay hops, so `RelayStreamOrder` is closed (not assumed). -/
def closedShape : GlobalShape where
  n := 1
  l := 2
  rows := 128
  bm := 128
  N := 128
  K := 65
  bn := 128
  bk := 64
  sms := ⟨2, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

theorem closedShape_order : closedShape.RelayStreamOrder := by
  intro src dst hnode _
  have hs : src.val < 2 := src.isLt
  have hd : dst.val < 2 := dst.isLt
  exfalso; apply hnode
  change src.val / 2 = dst.val / 2
  omega

def closedAVal (r _row k : Nat) : Rat := if k = 0 then ((r + 1 : Nat) : Rat) else 1
def closedBVal (d _col _k : Nat) : Rat := ((d + 1 : Nat) : Rat)
def closedAWord (r row k : Nat) : FP16Word := roundFP16 (closedAVal r row k)
def closedBWord (d col k : Nat) : FP16Word := roundFP16 (closedBVal d col k)

theorem closedA_finite (r : Fin 2) (row : Nat) (_h : row < 128) (k : Fin 65) :
    (closedAWord r.val row k.val).toRat? = some (closedAVal r.val row k.val) := by
  unfold closedAWord closedAVal
  by_cases hk : k.val = 0
  · simp only [hk, ↓reduceIte]
    exact representableFP16_int ((r.val + 1 : Nat) : Int) (by omega) Bool.false
  · simp only [hk, ↓reduceIte]
    decide +kernel

theorem closedB_finite (d : Fin 2) (col : Nat) (_h : col < 128) (k : Fin 65) :
    (closedBWord d.val col k.val).toRat? = some (closedBVal d.val col k.val) := by
  unfold closedBWord closedBVal
  exact representableFP16_int ((d.val + 1 : Nat) : Int) (by omega) Bool.false

/-- `ExactDot` for every in-bounds cell, proved (not assumed) via `exactDot_of_int`,
which covers all 65! reduction orders. -/
theorem closed_exactDot (dst : Fin 2) (r c : Nat) (hr : r < 256) (_hc : c < 128) :
    ExactDot (fun k : Fin 65 => closedAVal (r / 128) (r % 128) k.val)
      (fun k : Fin 65 => closedBVal dst.val c k.val) := by
  let p : Fin 65 → Int := fun k =>
    (if k.val = 0 then ((r / 128 + 1 : Nat) : Int) else 1) * ((dst.val + 1 : Nat) : Int)
  have hp_bound : ∀ k : Fin 65, (p k).natAbs ≤ 4 := by
    intro k
    dsimp only [p]
    have hd : dst.val < 2 := dst.isLt
    by_cases hk : k.val = 0
    · simp only [hk, ↓reduceIte]
      have h1 : (r / 128 + 1) * (dst.val + 1) ≤ 2 * 2 := Nat.mul_le_mul (by omega) (by omega)
      have hnat : ((((r / 128 + 1 : Nat) : Int) * ((dst.val + 1 : Nat) : Int))).natAbs =
          (r / 128 + 1) * (dst.val + 1) := by
        rw [← Int.natCast_mul, Int.natAbs_natCast]
      omega
    · simp only [hk, ↓reduceIte, one_mul, Int.natAbs_natCast]
      omega
  have hL1 : (∑ k : Fin 65, (p k).natAbs) ≤ 2 ^ 24 := by
    calc (∑ k : Fin 65, (p k).natAbs)
        ≤ ∑ _k : Fin 65, 4 := Finset.sum_le_sum fun k _ => hp_bound k
      _ = 65 * 4 := by simp [Finset.sum_const]
      _ ≤ 2 ^ 24 := by decide
  have hFinal : (∑ k : Fin 65, p k).natAbs ≤ 2048 := by
    have hnn : ∀ k : Fin 65, (0 : Int) ≤ p k := by
      intro k
      dsimp only [p]
      by_cases hk : k.val = 0 <;> simp only [hk, ↓reduceIte] <;> positivity
    have hle : ∀ k : Fin 65, p k ≤ 4 := by
      intro k
      have h1 := hp_bound k
      have h2 := hnn k
      omega
    have hsum_nn : (0 : Int) ≤ ∑ k : Fin 65, p k := Finset.sum_nonneg fun k _ => hnn k
    have hsum_le : (∑ k : Fin 65, p k) ≤ 260 := by
      calc (∑ k : Fin 65, p k)
          ≤ ∑ _k : Fin 65, (4 : Int) := Finset.sum_le_sum fun k _ => hle k
        _ = 260 := by simp [Finset.sum_const]
    omega
  refine exactDot_of_int _ _ p (fun k => ?_) hL1 hFinal
  dsimp only [p, closedAVal, closedBVal]
  by_cases hk : k.val = 0
  · simp only [hk, ↓reduceIte]; push_cast; rfl
  · simp only [hk, ↓reduceIte]; push_cast; rfl

abbrev closedInit : DistState :=
  makeInit closedShape (fun r row k => (closedAVal r row k : ℝ)) (fun d col k => (closedBVal d col k : ℝ))

/-- Every premise of `t07_implementsAll_fp16_exact` discharged by a closed term on one shape. -/
noncomputable def closed_implementsAll_fp16_exact :=
  t07_implementsAll_fp16_exact closedShape writer closedAWord closedBWord closedAVal closedBVal
    (makeInit_ok closedShape _ _) closedShape_order closedA_finite closedB_finite closed_exactDot

/-- The post of `closed_implementsAll_fp16_exact` is reached: a completed run exists from the
same launch and init, and the cell `(dst = 1, r = 128, c = 5)` reads `2*2 + 64*2 = 132` and
equals the software reference in two distinct orders. -/
theorem closed_run_two_orders :
    ∃ sched final,
      Run (closedShape.t07Launch writer) ((closedShape.t07Launch writer).initial closedInit) sched final ∧
      Complete final ∧
      final.mem.cell (closedShape.cCell 1 128 5) = MemCell.of .fp16 (some (132 : ℝ)) ∧
      (cellFP16Output closedShape closedAWord closedBWord ⟨1, by decide⟩ 128 5
        (List.finRange 65)).toRat? = some 132 ∧
      (cellFP16Output closedShape closedAWord closedBWord ⟨1, by decide⟩ 128 5
        (List.finRange 65).reverse).toRat? = some 132 := by
  obtain ⟨sched, final, hrun, hcomp, _⟩ :=
    closedShape.t07_completes writer
      (makeInit_ok closedShape
        (fun r row k => (closedAVal r row k : ℝ)) (fun d col k => (closedBVal d col k : ℝ)))
      closedShape_order
  have ⟨_, hfp⟩ := closed_implementsAll_fp16_exact.2 sched final hrun hcomp ⟨1, by decide⟩ 128 5
    (by decide) (by decide)
  have hsum : (∑ k : Fin 65, closedAVal (128 / 128) (128 % 128) k.val * closedBVal 1 5 k.val) = 132 := by
    decide +kernel
  have hv : ∀ ord : List (Fin 65), ord.Perm (List.finRange 65) →
      (cellFP16Output closedShape closedAWord closedBWord ⟨1, by decide⟩ 128 5 ord).toRat? =
        some 132 := by
    intro ord hord
    change (fp16Dot (fun k : Fin 65 => closedAWord 1 0 k.val)
      (fun k : Fin 65 => closedBWord 1 5 k.val) ord).toRat? = some 132
    rw [fp16Dot_exact _ _ (fun k : Fin 65 => closedAVal 1 0 k.val)
      (fun k : Fin 65 => closedBVal 1 5 k.val)
      (closedA_finite ⟨1, by decide⟩ 0 (by decide)) (closedB_finite ⟨1, by decide⟩ 5 (by decide))
      (closed_exactDot ⟨1, by decide⟩ 128 5 (by decide) (by decide)) ord hord, hsum]
  have hc : ((cellFP16Output closedShape closedAWord closedBWord ⟨1, by decide⟩ 128 5
      (List.finRange 65)).toRat?).map (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) =
      some (final.mem.cell (closedShape.cCell 1 128 5)) := hfp _ (List.Perm.refl _)
  rw [hv _ (List.Perm.refl _)] at hc
  simp only [Option.map_some, Option.some.injEq] at hc
  exact ⟨sched, final, hrun, hcomp, by simpa using hc.symm, hv _ (List.Perm.refl _),
    hv _ (List.reverse_perm _)⟩

-- Evaluated (not proved) readback of the same cell in both orders.
#guard (cellFP16Output closedShape closedAWord closedBWord ⟨1, by decide⟩ 128 5
  (List.finRange 65)).toRat? == some 132
#guard (cellFP16Output closedShape closedAWord closedBWord ⟨1, by decide⟩ 128 5
  (List.finRange 65).reverse).toRat? == some 132

#axiomsClean fp16_boundary_checks
#axiomsClean multiNode_implementsAll_fp16_exact
#axiomsClean multiNode_concrete_cell_two_orders
#axiomsClean frac_dot_exact_two_orders
#axiomsClean neg_inputs_exact_fp16
#axiomsClean neg_not_exactDot
#axiomsClean neg_order_dependence
#axiomsClean neg_t07_conclusion_fails_without_exactDot
#axiomsClean epilogue_rounding_differs
#axiomsClean closedShape_order
#axiomsClean closed_exactDot
#axiomsClean closed_implementsAll_fp16_exact
#axiomsClean closed_run_two_orders

/--
info: Trust assumptions used by multiNode_implementsAll_fp16_exact:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions multiNode_implementsAll_fp16_exact

/--
info: Trust assumptions used by multiNode_concrete_cell_two_orders:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions multiNode_concrete_cell_two_orders

/--
info: Trust assumptions used by neg_t07_conclusion_fails_without_exactDot:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions neg_t07_conclusion_fails_without_exactDot

/--
info: Trust assumptions used by neg_not_exactDot:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_not_exactDot

/--
info: Trust assumptions used by neg_order_dependence:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_order_dependence

/--
info: Trust assumptions used by epilogue_rounding_differs:
  none
-/
#guard_msgs in
#print_trust_assumptions epilogue_rounding_differs

/--
info: Trust assumptions used by closed_run_two_orders:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions closed_run_two_orders

end
end VeriTile.Tests.Dist.T07FP16Exact
