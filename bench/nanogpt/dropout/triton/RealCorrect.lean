import bench.nanogpt.dropout.Spec
import bench.nanogpt.dropout.triton.Kernels
import VeriTile.Triton.Semantics
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Per-program real-semantics correctness and negative control for the three
project-authored nanoGPT Triton dropout kernels (`Kernels.lean`, #213):
- `forward_exec`: executes `dropout_forward_kernel` over any power-of-two
  `BLOCK_SIZE` (`ArangeSizeDomain`), any `n`, any `p : ℝ`, and any valid
  `seed : IntegerArgument` (`.i32`, `.i64`, `.u32`, `.u64`), proving exact
  tagged real cell outputs, `readMemValue .real` readbacks, exact `x_keep`
  register tile equality with `Spec.keepMask`, and full frame preservation
  including tail-masked lanes (`offsets ≥ n`).
- `backward_exec`: executes `dropout_backward_kernel` over the same `(seed, offsets)`,
  proving exact agreement with `Spec.backward`, exact `x_keep` register tile
  equality with `Spec.keepMask`, and full frame preservation.
- `forward_backward_kernel_same_mask`: proves directly on executed forward and
  backward kernel states that both kernels compute the exact same `x_keep` mask
  register tile at every lane and that every in-bounds backward output equals
  `dy * deriv (forwardCell p (seedInt seed) offset) x`.
- `backward_shifted_exec` and `shifted_backward_fails_spec`: execute the
  shifted-offset negative control (`dropout_backward_shifted_kernel`, calling
  `tl.rand(seed, offsets + 1)`) and prove strict disagreement with
  `Spec.backward` whenever `keepMask p (seedInt seed) offset ≠
  keepMask p (seedInt seed) (offset + 1)` and `dy ≠ 0`.

Explicit non-claims:
1. Does NOT claim equality with PyTorch's random stream (`torch.nn.Dropout`).
2. Makes NO probabilistic or distributional claim.
3. Claim boundary: exact real-arithmetic (dtype-erased) semantics; no IEEE-754
   floating-point rounding claim. -/
namespace VeriTile.Bench.NanoGPT.Dropout.Triton

open VeriTile VeriTile.Triton
open VeriTile.Bench.NanoGPT.Dropout

/-! ### Register and masked vector-store helpers -/

private theorem stepStmts_cons_some (st : Stmt) (rest : List Stmt) (s s' : BlockState)
    (h : stepStmt st s = some s') :
    stepStmts (st :: rest) s = stepStmts rest s' := by
  simp [stepStmts, h]

private theorem setReg_regs_same (s : BlockState) (name : RegName) (d : TileDType)
    (sh : TileShape) (v : Tile d sh) :
    (s.setReg name d sh v).regs d sh name = some v := by
  simp [BlockState.setReg]

private theorem setReg_regs_ne_name (s : BlockState) (n1 n2 : RegName)
    (d1 d2 : TileDType) (sh1 sh2 : TileShape) (v : Tile d1 sh1) (h : n2 ≠ n1) :
    (s.setReg n1 d1 sh1 v).regs d2 sh2 n2 = s.regs d2 sh2 n2 := by
  simp [BlockState.setReg, h]

private theorem foldl_store_preserve {α : Type} (l : List α) (P : α → Bool)
    (r : RegionName) (f : α → Nat) (v : α → TileCarrier .real)
    (r' : RegionName) (o : Nat)
    (h : ∀ i ∈ l, P i = Bool.true → ¬ (r' = r ∧ o = f i)) (s : BlockState) :
    (l.foldl (fun acc i =>
        if P i then acc.writeMemTyped .real r (f i) (v i) else acc) s).mem r' o = s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
    rw [List.foldl_cons, ih (fun i hi => h i (List.mem_cons_of_mem a hi))]
    cases hP : P a
    · rfl
    · simp only [↓reduceIte, BlockState.writeMemTyped, BlockState.writeMemAs]
      have hne := h a List.mem_cons_self hP
      by_cases hr : r' = r
      · subst hr
        have ho : o ≠ f a := fun heq => hne ⟨rfl, heq⟩
        simp [ho]
      · simp [hr]

private theorem foldl_store_hit {α : Type} (l : List α) (P : α → Bool)
    (r : RegionName) (f : α → Nat) (v : α → TileCarrier .real)
    (i₀ : α) (r₀ : ℝ) (hv : v i₀ = some r₀) (hmem : i₀ ∈ l) (hP : P i₀ = Bool.true)
    (hnd : l.Nodup) (hinj : ∀ i ∈ l, P i = Bool.true → f i = f i₀ → i = i₀) (s : BlockState) :
    (l.foldl (fun acc i =>
        if P i then acc.writeMemTyped .real r (f i) (v i) else acc) s).mem r (f i₀) =
      MemCell.of .real (some r₀) := by
  induction l generalizing s with
  | nil => simp at hmem
  | cons a l ih =>
    rw [List.foldl_cons]
    rcases List.nodup_cons.mp hnd with ⟨ha, hnd'⟩
    by_cases hai : a = i₀
    · subst hai
      rw [foldl_store_preserve l P r f v r (f a) ?_]
      · rw [if_pos hP, hv]
        simp [BlockState.writeMemTyped, BlockState.writeMemAs]
      · intro i hi hPi ⟨_, hfi⟩
        exact ha (hinj i (List.mem_cons_of_mem _ hi) hPi hfi.symm ▸ hi)
    · exact ih ((List.mem_cons.mp hmem).resolve_left (Ne.symm hai)) hnd'
        (fun i hi => hinj i (List.mem_cons_of_mem a hi)) _

private theorem foldl_store_regs {α : Type} (l : List α) (P : α → Bool)
    (r : RegionName) (f : α → Nat) (v : α → TileCarrier .real)
    (s : BlockState) :
    (l.foldl (fun acc i =>
        if P i then acc.writeMemTyped .real r (f i) (v i) else acc) s).regs = s.regs := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
    rw [List.foldl_cons, ih]
    cases P a <;> rfl

/-! ### Comparison and arithmetic helpers -/

private theorem gt_real_some_eq_keepMask (p : ℝ) (seed : Int) (offset : Nat) :
    ComparableDType.gt .real
      (some (Random.randReal seed (offset : Int) .bits32 10)) (some p) =
      keepMask p seed offset := by
  classical
  have hiff : ((p : WithBot ℝ) < (Random.randReal seed (offset : Int) .bits32 10 : WithBot ℝ)) ↔
      (p < Random.randReal seed (offset : Int) .bits32 10) :=
    WithBot.coe_lt_coe
  by_cases h : Random.randReal seed (offset : Int) .bits32 10 > p
  · rw [(keepMask_eq_true_iff p seed offset).mpr h]
    change decide ((p : WithBot ℝ) < (Random.randReal seed (offset : Int) .bits32 10 : WithBot ℝ)) =
      Bool.true
    exact decide_eq_true (hiff.mpr h)
  · rw [(keepMask_eq_false_iff p seed offset).mpr h]
    change decide ((p : WithBot ℝ) < (Random.randReal seed (offset : Int) .bits32 10 : WithBot ℝ)) =
      Bool.false
    exact decide_eq_false (mt hiff.mp h)

private theorem readMemValue_real_of_mem_eq (s : BlockState) (r : RegionName) (o : Nat) (v : ℝ)
    (h : s.mem r o = MemCell.of .real (some v)) :
    s.readMemValue .real r o = some v := by
  rw [BlockState.readMemValue_real]
  congr 1
  unfold BlockState.readMem
  rw [h]
  simp [MemCell.readAs, MemCell.of]

private theorem i32_inRange_nat (k : Nat) (hk : k < 2 ^ 31) :
    Random.IntegerType.i32.inRange (k : Int) = Bool.true := by
  simp only [Random.IntegerType.inRange, decide_eq_true_eq]
  omega

private theorem realDiv_some (a b : ℝ) :
    WithBot.realDiv (some a) (some b) = some (a / b) := rfl

private theorem realSub_some (a b : ℝ) :
    WithBot.realSub (some a) (some b) = some (a - b) := rfl

/-! ### Projection theorems (all 4 `IntegerArgument` seed ABIs) -/

theorem forward_projects (x_ptr out_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) :
    (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgorithm? =
      .ok (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel := by
  cases seed <;> rfl'

theorem backward_projects (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) :
    (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgorithm? =
      .ok (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel := by
  cases seed <;> rfl'

theorem backwardShifted_projects (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) :
    (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgorithm? =
      .ok (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel := by
  cases seed <;> rfl'

/-! ### Shared erased-body execution lemma -/

private def seedStmt : IntegerArgument → Stmt
  | .i32 v => .assign .int [] "seed" (.constInt v)
  | .i64 v => .assign .int [] "seed" (.constInt v)
  | .u32 v => .assign .nat [] "seed" (.constNat v)
  | .u64 v => .assign .nat [] "seed" (.constNat v)

private def seedOp : IntegerArgument → Op .int []
  | .i32 _ | .i64 _ => .ref .int [] "seed"
  | .u32 _ | .u64 _ => .castNatToInt (.ref .nat [] "seed")

private def offIntOp (B shift : Nat) : Op .int [B] :=
  if shift = 0 then
    .castNatToInt (.ref .nat [B] "offsets")
  else
    .add .int .scalarR (.castNatToInt (.ref .nat [B] "offsets")) (.constInt (shift : Int))

private def dropoutBody (src dst : RegionName) (srcReg dstReg : RegName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat) (shift : Nat) : List Stmt :=
  let cfg : Random.SourceProfile := ⟨Source.seedType seed, .i32, 10⟩
  [ .assign .real [] "p" (.const p),
    seedStmt seed,
    .assign .nat [] "pid" (.programId 0),
    .assign .nat [] "block_start" (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)),
    .assign .nat [B] "offsets"
      (.add .nat .scalarL (.ref .nat [] "block_start") (.arange B)),
    .assign .bool [B] "mask"
      (.lt .nat .scalarR (.ref .nat [B] "offsets") (.constNat n)),
    .assign .real [B] srcReg
      (.load .real (.region src (.ref .nat [B] "offsets"))
        (.mask (.ref .bool [B] "mask"))),
    .assign .real [B] "random"
      (.rand cfg (seedOp seed) (offIntOp B shift)),
    .assign .bool [B] "x_keep"
      (.gt .real .scalarR (.ref .real [B] "random") (.ref .real [] "p")),
    .assign .real [B] dstReg
      (.where (.ref .bool [B] "x_keep")
        (.div .real .scalarR (.ref .real [B] srcReg)
          (.sub .real .nil (.const 1) (.ref .real [] "p")))
        (.broadcast (.const 0.0) [B])),
    .store .real [B] (.region dst (.ref .nat [B] "offsets"))
      (.ref .real [B] dstReg) (.mask (.ref .bool [B] "mask")) ]

private theorem forward_body_eq (x_ptr out_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) :
    (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel.body =
      dropoutBody x_ptr out_ptr "x" "output" n p seed B 0 := by
  cases seed <;> rfl'

private theorem backward_body_eq (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) :
    (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel.body =
      dropoutBody dy_ptr dx_ptr "dy" "dx" n p seed B 0 := by
  cases seed <;> rfl'

private theorem backwardShifted_body_eq (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) :
    (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel.body =
      dropoutBody dy_ptr dx_ptr "dy" "dx" n p seed B 1 := by
  cases seed <;> rfl'

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

private def hasSeedReg (s : BlockState) : IntegerArgument → Prop
  | .i32 v | .i64 v => s.regs .int [] "seed" = some (Tile.scalar v)
  | .u32 v | .u64 v => s.regs .nat [] "seed" = some (Tile.scalar v)

private theorem dropoutBody_exec (src dst : RegionName) (srcReg dstReg : RegName)
    (hSrcNe1 : srcReg ≠ "p") (hSrcNe2 : srcReg ≠ "seed")
    (hSrcNe6 : srcReg ≠ "offsets") (hSrcNe7 : srcReg ≠ "mask")
    (hSrcNe8 : srcReg ≠ "random") (hSrcNe9 : srcReg ≠ "x_keep")
    (hDstNe1 : dstReg ≠ "offsets") (hDstNe2 : dstReg ≠ "mask") (hDstNe3 : dstReg ≠ "x_keep")
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (shift : Nat) (hShift : shift = 0 ∨ shift = 1)
    (s : BlockState) (vals : Fin n → ℝ)
    (hSeed : Source.seedValid seed)
    (hOff : s.pids 0 * B + B + shift ≤ 2 ^ 31)
    (hIn : ∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
      s.readMemValue .real src (s.pids 0 * B + j.val) = some (vals ⟨s.pids 0 * B + j.val, h⟩)) :
    ∃ t, stepStmts (dropoutBody src dst srcReg dstReg n p seed B shift) s = some t ∧
      t.regs .bool [B] "x_keep" =
        some ⟨fun i => keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val + shift)⟩ ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.mem dst (s.pids 0 * B + j.val) =
          MemCell.of .real (some (if keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
            then vals ⟨s.pids 0 * B + j.val, h⟩ / (1 - p) else 0))) ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.readMemValue .real dst (s.pids 0 * B + j.val) =
          some (if keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
            then vals ⟨s.pids 0 * B + j.val, h⟩ / (1 - p) else 0)) ∧
      (∀ r o, (r ≠ dst ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ s.pids 0 * B + j.val) →
        t.mem r o = s.mem r o) := by
  let cfg : Random.SourceProfile := ⟨Source.seedType seed, .i32, 10⟩
  let offTile : Tile .nat [B] := ⟨fun i => s.pids 0 * B + i.1.val⟩
  let maskTile : Tile .bool [B] := ⟨fun i => decide (s.pids 0 * B + i.1.val < n)⟩
  let loadTile : Tile .real [B] := ⟨fun i =>
    if decide (s.pids 0 * B + i.1.val < n) then
      s.readMemValue .real src (s.pids 0 * B + i.1.val)
    else
      some (s.undef src (s.pids 0 * B + i.1.val))⟩
  let randTile : Tile .real [B] := ⟨fun i =>
    some (Random.randReal (Source.seedInt seed) ((s.pids 0 * B + i.1.val + shift : Nat) : Int)
      .bits32 10)⟩
  let keepTile : Tile .bool [B] := ⟨fun i =>
    keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val + shift)⟩
  let outTile : Tile .real [B] := ⟨fun i =>
    if keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val + shift) then
      WithBot.realDiv (loadTile.data i) (some (1 - p))
    else
      some 0⟩
  have hvalid : cfg.inputsValid (Source.seedInt seed)
      (fun i : TileIndex [B] => ((s.pids 0 * B + i.1.val + shift : Nat) : Int)) = Bool.true := by
    rw [Random.SourceProfile.inputsValid_iff]
    refine ⟨hSeed, fun i => ?_⟩
    apply i32_inRange_nat
    have hi : i.1.val < B := i.1.isLt
    omega
  -- Common stepping after the first two statements (`p` and `seed`).
  have hstepAfterSeed :
      ∀ (sSeed : BlockState),
        sSeed.mem = s.mem →
        sSeed.pids = s.pids →
        sSeed.undef = s.undef →
        sSeed.regs .real [] "p" = some (Tile.scalar (some p)) →
        hasSeedReg sSeed seed →
        ∃ t, stepStmts ((dropoutBody src dst srcReg dstReg n p seed B shift).drop 2) sSeed = some t ∧
          t.regs .bool [B] "x_keep" = some keepTile ∧
          (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
            t.mem dst (s.pids 0 * B + j.val) =
              MemCell.of .real (some (if keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
                then vals ⟨s.pids 0 * B + j.val, h⟩ / (1 - p) else 0))) ∧
          (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
            t.readMemValue .real dst (s.pids 0 * B + j.val) =
              some (if keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
                then vals ⟨s.pids 0 * B + j.val, h⟩ / (1 - p) else 0)) ∧
          (∀ r o, (r ≠ dst ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ s.pids 0 * B + j.val) →
            t.mem r o = s.mem r o) := by
    intro sSeed hMem hPids hUndef hP hSeedReg
    let s3 := sSeed.setReg "pid" .nat [] (Tile.scalar (s.pids 0))
    let s4 := s3.setReg "block_start" .nat [] (Tile.scalar (s.pids 0 * B))
    let s5 := s4.setReg "offsets" .nat [B] offTile
    let s6 := s5.setReg "mask" .bool [B] maskTile
    let s7 := s6.setReg srcReg .real [B] loadTile
    let s8 := s7.setReg "random" .real [B] randTile
    let s9 := s8.setReg "x_keep" .bool [B] keepTile
    let s10 := s9.setReg dstReg .real [B] outTile
    let t := (TileShape.allIndices [B]).foldl
      (fun acc i =>
        if maskTile.data i then acc.writeMemTyped .real dst (offTile.data i) (outTile.data i)
        else acc) s10
    have hOffReg7 : s7.regs .nat [B] "offsets" = some offTile := by
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe6.symm]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact setReg_regs_same _ _ _ _ _
    have hSeedEval7 : evalOp (seedOp seed) s7 = some (Tile.scalar (Source.seedInt seed)) := by
      cases seed with
      | i32 v | i64 v =>
        simp only [seedOp, evalOp, Source.seedInt]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe2.symm]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact hSeedReg
      | u32 v | u64 v =>
        have hr : s7.regs .nat [] "seed" = some (Tile.scalar v) := by
          rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe2.symm]
          rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
          rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
          rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
          rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
          exact hSeedReg
        simp only [seedOp, evalOp, hr, bind, Option.bind, Tile.scalar, Source.seedInt]
    have hOffEval7 : evalOp (offIntOp B shift) s7 =
        some ⟨fun i : TileIndex [B] => ((s.pids 0 * B + i.1.val + shift : Nat) : Int)⟩ := by
      rcases hShift with rfl | rfl
      · simp only [offIntOp, ↓reduceIte, evalOp, hOffReg7, bind, Option.bind, offTile]
        rfl
      · simp only [offIntOp, show (1 : Nat) ≠ 0 by decide, ↓reduceIte, evalOp, hOffReg7, bind,
          Option.bind, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, offTile]
        congr 1
    have hRandEval7 :
        evalOp (.rand ⟨Source.seedType seed, .i32, 10⟩ (seedOp seed) (offIntOp B shift)) s7 =
          some randTile := by
      rw [evalOp]
      simp only [hSeedEval7, hOffEval7, bind, Option.bind, Tile.scalar]
      rw [if_pos hvalid]
      rfl
    have hPReg8 : s8.regs .real [] "p" = some (Tile.scalar (some p)) := by
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe1.symm]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact hP
    have hKeepEval8 : evalOp (.gt .real .scalarR (.ref .real [B] "random") (.ref .real [] "p")) s8 =
        some keepTile := by
      have hrand8 : s8.regs .real [B] "random" = some randTile := setReg_regs_same _ _ _ _ _
      simp only [evalOp, hrand8, hPReg8, bind, Option.bind, pure]
      congr 1
      apply Tile.ext
      intro i
      simp only [Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, randTile, Tile.scalar,
        keepTile]
      exact gt_real_some_eq_keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val + shift)
    have hOutEval9 : evalOp (.where (.ref .bool [B] "x_keep")
        (.div .real .scalarR (.ref .real [B] srcReg)
          (.sub .real .nil (.const 1) (.ref .real [] "p")))
        (.broadcast (.const 0.0) [B])) s9 = some outTile := by
      have hp9 : s9.regs .real [] "p" = some (Tile.scalar (some p)) := by
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact hPReg8
      have hkeep9 : s9.regs .bool [B] "x_keep" = some keepTile := setReg_regs_same _ _ _ _ _
      have hsrc9 : s9.regs .real [B] srcReg = some loadTile := by
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe9]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe8]
        exact setReg_regs_same _ _ _ _ _
      simp only [evalOp, hkeep9, hp9, hsrc9, bind, Option.bind]
      congr 1
      apply Tile.ext
      intro i
      simp only [Tile.select, Tile.bop, NumericDType.div, NumericDType.sub,
        Broadcast.leftIndex, Broadcast.rightIndex, keepTile, outTile, Tile.scalar]
      have h00 : (0.0 : ℝ) = 0 := by norm_num
      rw [h00, realSub_some]
    have hLoadEval6 : evalOp (.load .real (.region src (.ref .nat [B] "offsets"))
        (.mask (.ref .bool [B] "mask"))) s6 = some loadTile := by
      have hoff6 : s6.regs .nat [B] "offsets" = some offTile := by
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_regs_same _ _ _ _ _
      have hmask6 : s6.regs .bool [B] "mask" = some maskTile := setReg_regs_same _ _ _ _ _
      simp only [evalOp, hoff6, hmask6, bind, Option.bind, offTile, maskTile, Region.cast]
      congr 1
      apply Tile.ext
      intro i
      have hrm : s6.readMemValue .real src (s.pids 0 * B + i.1.val) =
          s.readMemValue .real src (s.pids 0 * B + i.1.val) := by
        simp [s6, s5, s4, s3, BlockState.readMemValue, BlockState.readMem,
          BlockState.setReg, hMem]
      have hu : s6.undef = s.undef := hUndef
      simp only [loadTile, hrm, hu, ↓reduceIte]
    have hExec : stepStmts ((dropoutBody src dst srcReg dstReg n p seed B shift).drop 2) sSeed =
        some t := by
      have hstep_pid : evalOp (.programId 0) sSeed = some (Tile.scalar (s.pids 0)) := by
        simp only [evalOp, hPids]
      have hstep_bs : evalOp (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) s3 =
          some (Tile.scalar (s.pids 0 * B)) := by
        have hpid3 : s3.regs .nat [] "pid" = some (Tile.scalar (s.pids 0)) := setReg_regs_same _ _ _ _ _
        simp only [evalOp, hpid3, bind, Option.bind, Tile.bop, NumericDType.mul, Tile.scalar,
          Broadcast.leftIndex, Broadcast.rightIndex]
      have hstep_off : evalOp (.add .nat .scalarL (.ref .nat [] "block_start") (.arange B)) s4 =
          some offTile := by
        have hbs4 : s4.regs .nat [] "block_start" = some (Tile.scalar (s.pids 0 * B)) :=
          setReg_regs_same _ _ _ _ _
        simp only [evalOp, hbs4, bind, Option.bind]
        congr 1
      have hstep_mask : evalOp (.lt .nat .scalarR (.ref .nat [B] "offsets")
          (.constNat n)) s5 = some maskTile := by
        have hoff5 : s5.regs .nat [B] "offsets" = some offTile := setReg_regs_same _ _ _ _ _
        simp only [evalOp, hoff5, bind, Option.bind, pure]
        congr 1
      have h10_dst : evalOp (.ref .real [B] dstReg) s10 = some outTile := by
        rw [evalOp]
        exact setReg_regs_same _ _ _ _ _
      have h10_mask : evalOp (.ref .bool [B] "mask") s10 = some maskTile := by
        rw [evalOp]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hDstNe2.symm]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hSrcNe7.symm]
        exact setReg_regs_same _ _ _ _ _
      have h10_off : evalOp (.ref .nat [B] "offsets") s10 = some offTile := by
        rw [evalOp]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hDstNe1.symm]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact hOffReg7
      simp only [dropoutBody, List.drop]
      rw [stepStmts_cons_some _ _ _ s3 (by simp only [stepStmt, hstep_pid, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s4 (by simp only [stepStmt, hstep_bs, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s5 (by simp only [stepStmt, hstep_off, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s6 (by simp only [stepStmt, hstep_mask, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s7 (by simp only [stepStmt, hLoadEval6, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s8 (by simp only [stepStmt, hRandEval7, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s9 (by simp only [stepStmt, hKeepEval8, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ s10 (by simp only [stepStmt, hOutEval9, bind, Option.bind]; rfl)]
      rw [stepStmts_cons_some _ _ _ t (by
        simp only [stepStmt, h10_dst, h10_mask, h10_off, bind, Option.bind, Option.map, Region.cast]; rfl)]
      simp
    refine ⟨t, hExec, ?_, ?_, ?_, ?_⟩
    · have hregs := foldl_store_regs (TileShape.allIndices [B]) maskTile.data dst
        offTile.data outTile.data s10
      change t.regs .bool [B] "x_keep" = some keepTile
      rw [show t.regs = s10.regs from hregs]
      rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ hDstNe3.symm]
      exact setReg_regs_same _ _ _ _ _
    · intro j hj
      let idx : TileIndex [B] := (j, PUnit.unit)
      let expectedVal : ℝ :=
        if keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
        then vals ⟨s.pids 0 * B + j.val, hj⟩ / (1 - p) else 0
      have hout : outTile.data idx = some expectedVal := by
        simp only [outTile, loadTile, expectedVal, idx, hj, decide_true, ↓reduceIte, hIn j hj]
        cases keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
        · rfl
        · exact realDiv_some _ _
      have hhit := foldl_store_hit (TileShape.allIndices [B]) maskTile.data dst
        offTile.data outTile.data idx expectedVal hout (TileShape.mem_allIndices [B] idx)
        (by simp [maskTile, idx, hj]) (TileShape.allIndices_nodup [B])
        (fun i _ _ heq => Prod.ext (Fin.ext (Nat.add_left_cancel heq)) rfl) s10
      simpa [t, offTile, idx, expectedVal] using hhit
    · intro j hj
      apply readMemValue_real_of_mem_eq
      let idx : TileIndex [B] := (j, PUnit.unit)
      let expectedVal : ℝ :=
        if keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
        then vals ⟨s.pids 0 * B + j.val, hj⟩ / (1 - p) else 0
      have hout : outTile.data idx = some expectedVal := by
        simp only [outTile, loadTile, expectedVal, idx, hj, decide_true, ↓reduceIte, hIn j hj]
        cases keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + shift)
        · rfl
        · exact realDiv_some _ _
      have hhit := foldl_store_hit (TileShape.allIndices [B]) maskTile.data dst
        offTile.data outTile.data idx expectedVal hout (TileShape.mem_allIndices [B] idx)
        (by simp [maskTile, idx, hj]) (TileShape.allIndices_nodup [B])
        (fun i _ _ heq => Prod.ext (Fin.ext (Nat.add_left_cancel heq)) rfl) s10
      simpa [t, offTile, idx, expectedVal] using hhit
    · intro r o hcond
      have hpres := foldl_store_preserve (TileShape.allIndices [B]) maskTile.data dst
        offTile.data outTile.data r o (fun i _ hPi ⟨hr, ho⟩ => by
          have hlt : s.pids 0 * B + i.1.val < n := by
            simpa [maskTile, decide_eq_true_eq] using hPi
          rcases hcond with hr' | hge | hall
          · exact hr' hr
          · simp only [offTile] at ho; omega
          · exact hall i.1 ho) s10
      have hs10mem : s10.mem r o = s.mem r o := by
        simp [s10, s9, s8, s7, s6, s5, s4, s3, BlockState.setReg, hMem]
      simpa [t, hs10mem] using hpres
  -- Step the first two statements (`p` and `seed`) across all 4 `IntegerArgument` ABIs.
  let s0 := s.setReg "p" .real [] (Tile.scalar (some p))
  cases seed with
  | i32 v | i64 v =>
    let s1 := s0.setReg "seed" .int [] (Tile.scalar v)
    obtain ⟨t, hEx, hRest⟩ := hstepAfterSeed s1 rfl rfl rfl
      (by rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact setReg_regs_same _ _ _ _ _)
      (setReg_regs_same _ _ _ _ _)
    refine ⟨t, ?_, hRest⟩
    simpa only [dropoutBody, seedStmt, List.drop, stepStmts, stepStmt, evalOp, bind, Option.bind, s0, s1] using hEx
  | u32 v | u64 v =>
    let s1 := s0.setReg "seed" .nat [] (Tile.scalar v)
    obtain ⟨t, hEx, hRest⟩ := hstepAfterSeed s1 rfl rfl rfl
      (by rw [setReg_regs_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact setReg_regs_same _ _ _ _ _)
      (setReg_regs_same _ _ _ _ _)
    refine ⟨t, ?_, hRest⟩
    simpa only [dropoutBody, seedStmt, List.drop, stepStmts, stepStmt, evalOp, bind, Option.bind, s0, s1] using hEx

/-! ### Per-program execution theorems -/

/-- Per-program real-semantics correctness of `dropout_forward_kernel`. -/
theorem forward_exec (x_ptr out_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) (s : BlockState) (xs : Fin n → ℝ)
    (hSeed : Source.seedValid seed)
    (hOff : s.pids 0 * B + B ≤ 2 ^ 31)
    (hx : ∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
      s.readMemValue .real x_ptr (s.pids 0 * B + j.val) = some (xs ⟨s.pids 0 * B + j.val, h⟩)) :
    ∃ t, exec (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel s = some t ∧
      t.regs .bool [B] "x_keep" =
        some ⟨fun i => keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val)⟩ ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.mem out_ptr (s.pids 0 * B + j.val) =
          MemCell.of .real (some (forward p (Source.seedInt seed) xs ⟨s.pids 0 * B + j.val, h⟩))) ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.readMemValue .real out_ptr (s.pids 0 * B + j.val) =
          some (forward p (Source.seedInt seed) xs ⟨s.pids 0 * B + j.val, h⟩)) ∧
      (∀ r o, (r ≠ out_ptr ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ s.pids 0 * B + j.val) →
        t.mem r o = s.mem r o) := by
  unfold exec
  rw [forward_body_eq]
  simpa only [Nat.add_zero, forward, forwardCell] using
    dropoutBody_exec x_ptr out_ptr "x" "output"
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      n p seed B 0 (Or.inl rfl) s xs hSeed (by omega) hx

/-- Per-program real-semantics correctness of `dropout_backward_kernel`. -/
theorem backward_exec (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) (s : BlockState) (dys : Fin n → ℝ)
    (hSeed : Source.seedValid seed)
    (hOff : s.pids 0 * B + B ≤ 2 ^ 31)
    (hdy : ∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
      s.readMemValue .real dy_ptr (s.pids 0 * B + j.val) = some (dys ⟨s.pids 0 * B + j.val, h⟩)) :
    ∃ t, exec (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel s = some t ∧
      t.regs .bool [B] "x_keep" =
        some ⟨fun i => keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val)⟩ ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.mem dx_ptr (s.pids 0 * B + j.val) =
          MemCell.of .real (some (backward p (Source.seedInt seed) dys ⟨s.pids 0 * B + j.val, h⟩))) ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.readMemValue .real dx_ptr (s.pids 0 * B + j.val) =
          some (backward p (Source.seedInt seed) dys ⟨s.pids 0 * B + j.val, h⟩)) ∧
      (∀ r o, (r ≠ dx_ptr ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ s.pids 0 * B + j.val) →
        t.mem r o = s.mem r o) := by
  unfold exec
  rw [backward_body_eq]
  simpa only [Nat.add_zero, backward, backwardCell] using
    dropoutBody_exec dy_ptr dx_ptr "dy" "dx"
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      n p seed B 0 (Or.inl rfl) s dys hSeed (by omega) hdy

/-- Direct kernel-level mask equality and exact partial derivative theorem:
for any matching forward and backward program executions with the same
`(n, p, seed, B, pid)`, `dropout_forward_kernel` and `dropout_backward_kernel`
compute the exact same `x_keep` mask register tile at every lane, and every
in-bounds output cell of `dropout_backward_kernel` equals
`dy * deriv (forwardCell p (seedInt seed) offset) x`. -/
theorem forward_backward_kernel_same_mask
    (x_ptr out_ptr dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) (sf sb : BlockState)
    (hpid : sf.pids 0 = sb.pids 0)
    (xs dys : Fin n → ℝ)
    (hSeed : Source.seedValid seed)
    (hOff : sf.pids 0 * B + B ≤ 2 ^ 31)
    (hx : ∀ j : Fin B, (h : sf.pids 0 * B + j.val < n) →
      sf.readMemValue .real x_ptr (sf.pids 0 * B + j.val) = some (xs ⟨sf.pids 0 * B + j.val, h⟩))
    (hdy : ∀ j : Fin B, (h : sb.pids 0 * B + j.val < n) →
      sb.readMemValue .real dy_ptr (sb.pids 0 * B + j.val) = some (dys ⟨sb.pids 0 * B + j.val, h⟩)) :
    ∃ tf tb,
      exec (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel sf = some tf ∧
      exec (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel sb = some tb ∧
      tf.regs .bool [B] "x_keep" = tb.regs .bool [B] "x_keep" ∧
      (∀ j : Fin B, (h : sf.pids 0 * B + j.val < n) →
        tb.readMemValue .real dx_ptr (sf.pids 0 * B + j.val) =
          some (dys ⟨sf.pids 0 * B + j.val, h⟩ *
            deriv (forwardCell p (Source.seedInt seed) (sf.pids 0 * B + j.val))
              (xs ⟨sf.pids 0 * B + j.val, h⟩))) := by
  obtain ⟨tf, hExF, hKeepF, _, _, _⟩ :=
    forward_exec x_ptr out_ptr n p seed B hBlock sf xs hSeed hOff hx
  obtain ⟨tb, hExB, hKeepB, _, hReadB, _⟩ :=
    backward_exec dy_ptr dx_ptr n p seed B hBlock sb dys hSeed (hpid ▸ hOff) hdy
  refine ⟨tf, tb, hExF, hExB, ?_, ?_⟩
  · rw [hKeepF, hKeepB, hpid]
  · intro j hj
    have hjb : sb.pids 0 * B + j.val < n := hpid ▸ hj
    have hrb := hReadB j hjb
    have heq : sb.pids 0 * B + j.val = sf.pids 0 * B + j.val := by rw [hpid]
    simp only [heq, backward] at hrb
    rw [hrb, backwardCell_eq_deriv p (Source.seedInt seed) (sf.pids 0 * B + j.val)
      (xs ⟨sf.pids 0 * B + j.val, hj⟩) (dys ⟨sf.pids 0 * B + j.val, hj⟩)]

/-- Per-program real-semantics execution of the shifted-offset negative control
`dropout_backward_shifted_kernel` (`tl.rand(seed, offsets + 1)`). -/
theorem backward_shifted_exec (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) (s : BlockState) (dys : Fin n → ℝ)
    (hSeed : Source.seedValid seed)
    (hOff : s.pids 0 * B + B + 1 ≤ 2 ^ 31)
    (hdy : ∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
      s.readMemValue .real dy_ptr (s.pids 0 * B + j.val) = some (dys ⟨s.pids 0 * B + j.val, h⟩)) :
    ∃ t, exec (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel s = some t ∧
      t.regs .bool [B] "x_keep" =
        some ⟨fun i => keepMask p (Source.seedInt seed) (s.pids 0 * B + i.1.val + 1)⟩ ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.mem dx_ptr (s.pids 0 * B + j.val) =
          MemCell.of .real (some (backwardCell p (Source.seedInt seed)
            (s.pids 0 * B + j.val + 1) (dys ⟨s.pids 0 * B + j.val, h⟩)))) ∧
      (∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
        t.readMemValue .real dx_ptr (s.pids 0 * B + j.val) =
          some (backwardCell p (Source.seedInt seed)
            (s.pids 0 * B + j.val + 1) (dys ⟨s.pids 0 * B + j.val, h⟩))) ∧
      (∀ r o, (r ≠ dx_ptr ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ s.pids 0 * B + j.val) →
        t.mem r o = s.mem r o) := by
  unfold exec
  rw [backwardShifted_body_eq]
  simpa only [backwardCell] using
    dropoutBody_exec dy_ptr dx_ptr "dy" "dx"
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      n p seed B 1 (Or.inr rfl) s dys hSeed hOff hdy

/-- Kernel-level negative control: whenever an in-bounds lane `j` has
`keepMask p (seedInt seed) (pid * B + j) ≠ keepMask p (seedInt seed) (pid * B + j + 1)`,
`p < 1`, and `dys[pid * B + j] ≠ 0`, `dropout_backward_shifted_kernel` strictly
disagrees with `Spec.backward` (both in `readMemValue .real` and in the physical
`MemCell`). -/
theorem shifted_backward_fails_spec (dy_ptr dx_ptr : RegionName)
    (n : Nat) (p : ℝ) (hp : p < 1) (seed : IntegerArgument) (B : Nat)
    (hBlock : Random.ArangeSizeDomain B) (s : BlockState) (dys : Fin n → ℝ)
    (hSeed : Source.seedValid seed)
    (hOff : s.pids 0 * B + B + 1 ≤ 2 ^ 31)
    (hdy : ∀ j : Fin B, (h : s.pids 0 * B + j.val < n) →
      s.readMemValue .real dy_ptr (s.pids 0 * B + j.val) = some (dys ⟨s.pids 0 * B + j.val, h⟩))
    (j : Fin B) (hj : s.pids 0 * B + j.val < n)
    (hdy_ne : dys ⟨s.pids 0 * B + j.val, hj⟩ ≠ 0)
    (hMaskNe : keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val) ≠
      keepMask p (Source.seedInt seed) (s.pids 0 * B + j.val + 1)) :
    ∃ t, exec (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel s = some t ∧
      t.readMemValue .real dx_ptr (s.pids 0 * B + j.val) ≠
        some (backward p (Source.seedInt seed) dys ⟨s.pids 0 * B + j.val, hj⟩) ∧
      t.mem dx_ptr (s.pids 0 * B + j.val) ≠
        MemCell.of .real (some (backward p (Source.seedInt seed) dys ⟨s.pids 0 * B + j.val, hj⟩)) := by
  obtain ⟨t, hEx, _, hMem, hRead, _⟩ :=
    backward_shifted_exec dy_ptr dx_ptr n p seed B hBlock s dys hSeed hOff hdy
  have hdis := shifted_backward_disagrees_of_mask_ne p hp (Source.seedInt seed)
    dys ⟨s.pids 0 * B + j.val, hj⟩ hdy_ne hMaskNe
  refine ⟨t, hEx, ?_, ?_⟩
  · rw [hRead j hj]
    exact fun h => hdis (Option.some.inj h)
  · rw [hMem j hj]
    intro h
    have hcell := congrArg (fun c => MemCell.readAs c .real) h
    simp [MemCell.readAs, MemCell.of] at hcell
    exact hdis (Option.some.inj hcell)

#axiomsClean forward_projects
#axiomsClean backward_projects
#axiomsClean backwardShifted_projects
#axiomsClean forward_exec
#axiomsClean backward_exec
#axiomsClean forward_backward_kernel_same_mask
#axiomsClean backward_shifted_exec
#axiomsClean shifted_backward_fails_spec

#print_trust_assumptions forward_projects
#print_trust_assumptions backward_projects
#print_trust_assumptions backwardShifted_projects
#print_trust_assumptions forward_exec
#print_trust_assumptions backward_exec
#print_trust_assumptions forward_backward_kernel_same_mask
#print_trust_assumptions backward_shifted_exec
#print_trust_assumptions shifted_backward_fails_spec

end VeriTile.Bench.NanoGPT.Dropout.Triton
