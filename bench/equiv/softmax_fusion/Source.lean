import bench.equiv.softmax_fusion.Equiv

/-! # Softmax fusion: the V3.1 batch source (#2673)

The five JIT entries of `experiments/interp_gpu/batches/v3-agree-001/softmax.py`
(`_max`, `_exp`, `_sum`, `_div`, `_fused`), quoted statement for statement with
their parameter names. `bench/equiv/softmax_fusion/check_source.py` compares each
quotation with the batch file by Python AST.

The hand kernels in `Kernels.lean` use other local names and split nested calls,
so they are not this text. Each quoted entry has the same per-block memory effect
as its hand kernel under every `RoundingModel` (`*_execR_mem`). The whole-grid
result `source_four_pass_equiv_fused` follows: the four batch launches in any
legal block orders and the fused batch launch have the same set of observed
`"y"` rows, and both equal the rounded stable softmax rows.

Scope: the batch's four separate launches (`original`) against its fused launch
(`candidate`), at the abstract rounding model. The host wrapper (`_args`,
`_scratch`) and the GPU run are not modelled here.
-/

namespace VeriTile.Bench.Equiv.SoftmaxFusion.Source
open VeriTile VeriTile.Triton VeriTile.Equiv VeriTile.Dist
open VeriTile.Triton.TiledSoftmax
open VeriTile.Bench.Equiv.SoftmaxFusion
noncomputable section

attribute [local simp] ComputeOp.toAlgorithm? ComputeDType.eraseDType

/-! ## Batch signatures and quotations -/

/-- `_max(x, m, B: tl.constexpr)`. -/
def maxSignature : CallSignature where
  pointers := [("x", .fp32), ("m", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["x"]
  writePorts := ["m"]

/-- `_exp(x, m, e, B: tl.constexpr)`. -/
def expSignature : CallSignature where
  pointers := [("x", .fp32), ("m", .fp32), ("e", .fp16)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["x", "m"]
  writePorts := ["e"]

/-- `_sum(e, s, B: tl.constexpr)`. -/
def sumSignature : CallSignature where
  pointers := [("e", .fp16), ("s", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["e"]
  writePorts := ["s"]

/-- `_div(e, s, y, B: tl.constexpr)`. -/
def divSignature : CallSignature where
  pointers := [("e", .fp16), ("s", .fp32), ("y", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["e", "s"]
  writePorts := ["y"]

/-- `_fused(x, y, B: tl.constexpr)`. -/
def fusedSignature : CallSignature where
  pointers := [("x", .fp32), ("y", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["x"]
  writePorts := ["y"]

/-- Batch entry `_max`. -/
def sourceMax (x m : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature maxSignature in triton {
    row = tl.program_id(0)
    v = tl.load(x + row * B + tl.arange(0, B))
    tl.store(m + row, tl.max(v, axis=0))
  }

/-- Batch entry `_exp`. -/
def sourceExp (x m e : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature expSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    v = tl.load(x + offs)
    maximum = tl.load(m + row)
    tl.store(e + offs, libdevice.exp(v - maximum).to(tl.float16))
  }

/-- Batch entry `_sum`. -/
def sourceSum (e s : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature sumSignature in triton {
    row = tl.program_id(0)
    v = tl.load(e + row * B + tl.arange(0, B)).to(tl.float32)
    tl.store(s + row, tl.sum(v, axis=0))
  }

/-- Batch entry `_div`. -/
def sourceDiv (e s y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature divSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    v = tl.load(e + offs).to(tl.float32)
    tl.store(y + offs, v / tl.load(s + row))
  }

/-- Batch entry `_fused`. -/
def sourceFused (x y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature fusedSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    v = tl.load(x + offs)
    e = libdevice.exp(v - tl.max(v, axis=0)).to(tl.float16)
    wide = e.to(tl.float32)
    tl.store(y + offs, wide / tl.sum(wide, axis=0))
  }

def sourceMaxAlg (x m : RegionName) (B : Nat) : AlgKernel := (sourceMax x m B).toAlgKernel
def sourceExpAlg (x m e : RegionName) (B : Nat) : AlgKernel := (sourceExp x m e B).toAlgKernel
def sourceSumAlg (e s : RegionName) (B : Nat) : AlgKernel := (sourceSum e s B).toAlgKernel
def sourceDivAlg (e s y : RegionName) (B : Nat) : AlgKernel := (sourceDiv e s y B).toAlgKernel
def sourceFusedAlg (x y : RegionName) (B : Nat) : AlgKernel := (sourceFused x y B).toAlgKernel

/-! ## Per-block memory effect

Copies of three private helpers of `Exec.lean`, then the closed forms of the hand
kernels proved again for the quoted entries. -/

private theorem foldl_writeMemAsR_fp16_eq (R : RoundingModel) (s : BlockState)
    (reg : RegionName) (p B : Nat) (vals : Fin B → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (k : TileIndex [B]) =>
        acc.writeMemAsR R .fp16 reg (p * B + k.1.val) (FloatDType.fp16.ofReal (vals k.1))) s).mem =
    wrRowFp16 s.mem reg p B (fun j => R.round .fp16 (vals j)) := by
  funext r o
  by_cases h : r = reg ∧ p * B ≤ o ∧ o < p * B + B
  · obtain ⟨rfl, h1, h2⟩ := h
    let j : Fin B := ⟨o - p * B, Nat.sub_lt_left_of_lt_add h1 h2⟩
    have ho : o = p * B + j.val := (Nat.add_sub_of_le h1).symm
    rw [ho, wrRowFp16_at]
    have hmem : ∀ (l : List (TileIndex [B])) (acc : BlockState),
        ((j, PUnit.unit) ∈ l ∨
          acc.mem r (p * B + j.val) =
            MemCell.of .fp16 (FloatDType.fp16.ofReal (R.round .fp16 (vals j)))) →
        (l.foldl (fun a k =>
            a.writeMemAsR R .fp16 r (p * B + k.1.val) (FloatDType.fp16.ofReal (vals k.1))) acc).mem
          r (p * B + j.val) =
        MemCell.of .fp16 (FloatDType.fp16.ofReal (R.round .fp16 (vals j))) := by
      intro l
      induction l with
      | nil =>
        intro acc hc
        rcases hc with hm | heq
        · cases hm
        · exact heq
      | cons hd tl ih =>
        intro acc hc
        rw [List.foldl_cons]
        apply ih
        by_cases hhd : hd.1 = j
        · right
          simp [BlockState.writeMemAsR, hhd, RoundingModel.storeValue, FloatDType.storeValue,
            FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]
        · rcases hc with hm | heq
          · rcases List.mem_cons.mp hm with rfl | htl
            · exact absurd rfl hhd
            · exact Or.inl htl
          · right
            have hmem' :
                (acc.writeMemAsR R .fp16 r (p * B + hd.1.val)
                  (FloatDType.fp16.ofReal (vals hd.1))).mem r (p * B + j.val) =
                acc.mem r (p * B + j.val) := by
              simp [BlockState.writeMemAsR, show j.val ≠ hd.1.val from fun eq => hhd (Fin.ext eq.symm)]
            rw [hmem', heq]
    exact hmem _ s (Or.inl (TileShape.mem_allIndices [B] (j, PUnit.unit)))
  · rw [wrRowFp16_other s.mem reg p B _ r o (by
      rintro ⟨rfl, j, rfl⟩
      exact h ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left j.isLt _⟩)]
    refine BlockState.foldl_writeMemAsR_preserve_cell R .fp16 _ _ r o _ ?_ s
    rintro k _ ⟨hr, ho⟩
    exact h ⟨hr.symm, by rw [← ho]; exact Nat.le_add_right _ _,
      by rw [← ho]; exact Nat.add_lt_add_left k.1.isLt _⟩

private theorem readMemAs_fp16 (s : BlockState) (r : RegionName) (o : Nat) :
    s.readMemAs .fp16 r o = FloatDType.fp16.ofReal (rdFp16 s.mem r o) := by
  simp only [BlockState.readMemAs, rdFp16, FloatDType.ofReal, FloatDType.ofWithBot,
    FloatDType.storeValue, FloatDType.toWithBot, FloatDType.toTileDType]
  cases (s.mem r o).readAs .fp16 with
  | none => rfl
  | some x =>
    cases x with
    | none => rfl
    | some v => rfl

private theorem foldl_pids' {α : Type} (xs : List α) (g : BlockState → α → BlockState)
    (hg : ∀ st x, (g st x).pids = st.pids) (init : BlockState) :
    (xs.foldl g init).pids = init.pids := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih => rw [List.foldl_cons, ih, hg]

theorem sourceMaxAlg_execR (R : RoundingModel) (x m : RegionName) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    ∃ f, execR R (sourceMaxAlg x m B) s = some f ∧
      f.mem = maxStep x m hB (s.pids 0) s.mem ∧ f.pids = s.pids := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [execR, sourceMaxAlg, sourceMax, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, ComputeExpr.toAlgorithm?,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  funext r k
  simp [maxStep, readRowReal, wrReal, BlockState.writeMem, tileMax, TiledLogSumExp.blockMax,
    BlockState.readMem, rdReal]
  rfl

theorem sourceExpAlg_execR (R : RoundingModel) (x m e : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (sourceExpAlg x m e B) s = some f ∧
      f.mem = expStep R x m e B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, sourceExpAlg, sourceExp, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    ComputeExpr.toAlgorithm?, BlockState.writeMemTypedR]
  refine ⟨?_, ?_⟩
  · have hcast : ∀ v : ℝ,
        R.cast .real .fp16 (some v) = FloatDType.fp16.ofReal (R.round .fp16 v) := fun _ => rfl
    simp only [hcast]
    refine (foldl_writeMemAsR_fp16_eq R _ e (s.pids 0) B
      (fun j : Fin B => R.round .fp16 (Real.exp (s.readMem x (s.pids 0 * B + j.val) - s.readMem m (s.pids 0))))).trans ?_
    simp [expStep, readRowReal, R.round_idem, BlockState.readMem, rdReal]
    rfl
  · apply foldl_pids'; intro _ _; rfl

theorem sourceSumAlg_execR (R : RoundingModel) (e s' : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (sourceSumAlg e s' B) s = some f ∧
      f.mem = sumStep e s' B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, sourceSumAlg, sourceSum, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, ComputeExpr.toAlgorithm?,
    BlockState.readMemValue, readMemAs_fp16, RoundingModel.cast,
    FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  funext r k
  simp [sumStep, readRowFp16, wrReal, BlockState.writeMem]
  rfl

theorem sourceDivAlg_execR (R : RoundingModel) (e s' y : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (sourceDivAlg e s' y B) s = some f ∧
      f.mem = divStep e s' y B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, sourceDivAlg, sourceDiv, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.div,
    ComputeExpr.toAlgorithm?, BlockState.readMemValue, readMemAs_fp16,
    RoundingModel.cast, FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  refine ⟨?_, ?_⟩
  · exact (foldl_writeMem_eq_wrRowReal _ y (s.pids 0) B
      (fun j : Fin B => rdFp16 s.mem e (s.pids 0 * B + j.val) / s.readMem s' (s.pids 0))).trans rfl
  · apply foldl_pids'; intro _ _; rfl

theorem sourceFusedAlg_execR (R : RoundingModel) (x y : RegionName) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    ∃ f, execR R (sourceFusedAlg x y B) s = some f ∧
      f.mem = fusedStep R x y hB (s.pids 0) s.mem ∧ f.pids = s.pids := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [execR, sourceFusedAlg, sourceFused, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, ComputeExpr.toAlgorithm?,
    Tile.reduceMaxDrop, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    RoundingModel.cast, FloatDType.ofWithBot, FloatDType.toWithBot,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  refine ⟨?_, ?_⟩
  · exact (foldl_writeMem_eq_wrRowReal _ y (s.pids 0) (n + 1)
      (roundedStableSoftmaxRow R (Nat.succ_pos n) (readRowReal s.mem x (s.pids 0) (n + 1)))).trans rfl
  · apply foldl_pids'; intro _ _; rfl

/-! ## Memory congruence and the whole-grid result -/

/-- Two kernels with the same per-block memory effect give the same final memory in
every legal order of any partition. -/
theorem runPartition_mem_congr (R : RoundingModel) {a b : AlgKernel}
    (h : ∀ t, (execR R a t).map BlockState.mem = (execR R b t).map BlockState.mem)
    {p : Partition} (o : BlockOrder p) (s : BlockState) :
    (runPartition R a o s).map BlockState.mem = (runPartition R b o s).map BlockState.mem := by
  cases o with
  | single => exact h s
  | grid indices _ _ =>
    simp only [runPartition]
    suffices hl : ∀ (l : List (GridIndex _)) (u v : BlockState), u.mem = v.mem →
        (l.foldlM (m := Option) (fun prev i =>
            execR R a ({ s with mem := prev.mem }.withGridIndex i)) u).map BlockState.mem =
        (l.foldlM (m := Option) (fun prev i =>
            execR R b ({ s with mem := prev.mem }.withGridIndex i)) v).map BlockState.mem from
      hl indices s s rfl
    intro l
    induction l with
    | nil => intro u v huv; simp [huv]
    | cons i l ih =>
      intro u v huv
      simp only [List.foldlM_cons, huv]
      have hi := h ({ s with mem := v.mem }.withGridIndex i)
      cases ha : execR R a ({ s with mem := v.mem }.withGridIndex i) <;>
        cases hb : execR R b ({ s with mem := v.mem }.withGridIndex i) <;>
        simp only [ha, hb, Option.map_none, Option.map_some, reduceCtorEq,
          Option.some.injEq] at hi
      · rfl
      · exact ih _ _ hi

theorem gridOutput_mem_congr (R : RoundingModel) {a b : AlgKernel}
    (h : ∀ t, (execR R a t).map BlockState.mem = (execR R b t).map BlockState.mem)
    (p : Partition) (s : BlockState) (read : Memory → O) (out : O) :
    GridOutput R a p s read out ↔ GridOutput R b p s read out := by
  have key : ∀ {a b : AlgKernel},
      (∀ t, (execR R a t).map BlockState.mem = (execR R b t).map BlockState.mem) →
      GridOutput R a p s read out → GridOutput R b p s read out := by
    rintro a b h ⟨o, f, hf, rfl⟩
    have hm := runPartition_mem_congr R h o s
    rw [hf] at hm
    cases hg : runPartition R b o s with
    | none => rw [hg] at hm; cases hm
    | some g =>
      rw [hg] at hm
      exact ⟨o, g, hg, by simp only [Option.map_some, Option.some.injEq] at hm; rw [hm]⟩
  exact ⟨key h, key (fun t => (h t).symm)⟩

/-- One sequential launch: a successful run of `a` has a run of `b` with the same memory. -/
private theorem run_transfer (R : RoundingModel) {a b : AlgKernel}
    (h : ∀ t, (execR R a t).map BlockState.mem = (execR R b t).map BlockState.mem)
    {p : Partition} (o : BlockOrder p) (s f : BlockState) (hf : runPartition R a o s = some f) :
    ∃ g, runPartition R b o s = some g ∧ g.mem = f.mem := by
  have hm := runPartition_mem_congr R h o s
  rw [hf] at hm
  cases hg : runPartition R b o s with
  | none => rw [hg] at hm; cases hm
  | some g =>
    rw [hg] at hm
    simp only [Option.map_some, Option.some.injEq] at hm
    exact ⟨g, rfl, hm.symm⟩

theorem fourPassOutput_mem_congr (R : RoundingModel) {a1 a2 a3 a4 b1 b2 b3 b4 : AlgKernel}
    (h1 : ∀ t, (execR R a1 t).map BlockState.mem = (execR R b1 t).map BlockState.mem)
    (h2 : ∀ t, (execR R a2 t).map BlockState.mem = (execR R b2 t).map BlockState.mem)
    (h3 : ∀ t, (execR R a3 t).map BlockState.mem = (execR R b3 t).map BlockState.mem)
    (h4 : ∀ t, (execR R a4 t).map BlockState.mem = (execR R b4 t).map BlockState.mem)
    (g : Grid) (s : BlockState) (observe : Memory → O) (out : O) :
    FourPassOutput R a1 a2 a3 a4 g s observe out ↔ FourPassOutput R b1 b2 b3 b4 g s observe out := by
  have key : ∀ {a1 a2 a3 a4 b1 b2 b3 b4 : AlgKernel},
      (∀ t, (execR R a1 t).map BlockState.mem = (execR R b1 t).map BlockState.mem) →
      (∀ t, (execR R a2 t).map BlockState.mem = (execR R b2 t).map BlockState.mem) →
      (∀ t, (execR R a3 t).map BlockState.mem = (execR R b3 t).map BlockState.mem) →
      (∀ t, (execR R a4 t).map BlockState.mem = (execR R b4 t).map BlockState.mem) →
      FourPassOutput R a1 a2 a3 a4 g s observe out → FourPassOutput R b1 b2 b3 b4 g s observe out := by
    rintro a1 a2 a3 a4 b1 b2 b3 b4 h1 h2 h3 h4
      ⟨o1, o2, o3, o4, s1, s2, s3, s4, r1, r2, r3, r4, rfl⟩
    obtain ⟨t1, q1, e1⟩ := run_transfer R h1 o1 _ _ r1
    obtain ⟨t2, q2, e2⟩ := run_transfer R h2 o2 _ _ r2
    obtain ⟨t3, q3, e3⟩ := run_transfer R h3 o3 _ _ r3
    obtain ⟨t4, q4, e4⟩ := run_transfer R h4 o4 _ _ r4
    exact ⟨o1, o2, o3, o4, t1, t2, t3, t4, q1, e1 ▸ q2, e2 ▸ q3, e3 ▸ q4, by rw [e4]⟩
  exact ⟨key h1 h2 h3 h4, key (fun t => (h1 t).symm) (fun t => (h2 t).symm)
    (fun t => (h3 t).symm) (fun t => (h4 t).symm)⟩

/-- Two closed forms with the same memory give the per-block memory congruence. -/
private theorem mem_eq_of_closed {R : RoundingModel} {a b : AlgKernel} {step : BlockState → Memory}
    (ha : ∀ t, ∃ f, execR R a t = some f ∧ f.mem = step t)
    (hb : ∀ t, ∃ f, execR R b t = some f ∧ f.mem = step t) (t : BlockState) :
    (execR R a t).map BlockState.mem = (execR R b t).map BlockState.mem := by
  obtain ⟨f, hf, hfm⟩ := ha t
  obtain ⟨g, hg, hgm⟩ := hb t
  rw [hf, hg]; simp [hfm, hgm]

theorem sourceMax_mem (R : RoundingModel) (x m : RegionName) {B : Nat} (hB : 0 < B) (t : BlockState) :
    (execR R (sourceMaxAlg x m B) t).map BlockState.mem = (execR R (maxAlg x m B) t).map BlockState.mem :=
  mem_eq_of_closed (fun t => (sourceMaxAlg_execR R x m hB t).imp fun _ h => ⟨h.1, h.2.1⟩)
    (fun t => (maxAlg_execR R x m hB t).imp fun _ h => ⟨h.1, h.2.1⟩) t

theorem sourceExp_mem (R : RoundingModel) (x m e : RegionName) (B : Nat) (t : BlockState) :
    (execR R (sourceExpAlg x m e B) t).map BlockState.mem =
      (execR R (expAlg x m e B) t).map BlockState.mem :=
  mem_eq_of_closed (fun t => (sourceExpAlg_execR R x m e B t).imp fun _ h => ⟨h.1, h.2.1⟩)
    (fun t => (expAlg_execR R x m e B t).imp fun _ h => ⟨h.1, h.2.1⟩) t

theorem sourceSum_mem (R : RoundingModel) (e s' : RegionName) (B : Nat) (t : BlockState) :
    (execR R (sourceSumAlg e s' B) t).map BlockState.mem = (execR R (sumAlg e s' B) t).map BlockState.mem :=
  mem_eq_of_closed (fun t => (sourceSumAlg_execR R e s' B t).imp fun _ h => ⟨h.1, h.2.1⟩)
    (fun t => (sumAlg_execR R e s' B t).imp fun _ h => ⟨h.1, h.2.1⟩) t

theorem sourceDiv_mem (R : RoundingModel) (e s' y : RegionName) (B : Nat) (t : BlockState) :
    (execR R (sourceDivAlg e s' y B) t).map BlockState.mem =
      (execR R (divAlg e s' y B) t).map BlockState.mem :=
  mem_eq_of_closed (fun t => (sourceDivAlg_execR R e s' y B t).imp fun _ h => ⟨h.1, h.2.1⟩)
    (fun t => (divAlg_execR R e s' y B t).imp fun _ h => ⟨h.1, h.2.1⟩) t

theorem sourceFused_mem (R : RoundingModel) (x y : RegionName) {B : Nat} (hB : 0 < B) (t : BlockState) :
    (execR R (sourceFusedAlg x y B) t).map BlockState.mem = (execR R (fusedAlg x y B) t).map BlockState.mem :=
  mem_eq_of_closed (fun t => (sourceFusedAlg_execR R x y hB t).imp fun _ h => ⟨h.1, h.2.1⟩)
    (fun t => (fusedAlg_execR R x y hB t).imp fun _ h => ⟨h.1, h.2.1⟩) t

/-- **#2673, Triton softmax fusion cell (unsigned).** For every rounding model, row
count `M` and row width `B > 0`: the four batch launches `_max → _exp → _sum → _div`,
each in any legal block order of `rowGrid M`, observe exactly the rounded stable
softmax rows in `"y"`, and so does the fused batch launch `_fused`. Hence the two
have the same output set. -/
theorem source_four_pass_equiv_fused (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (out : Fin M → Fin B → MemCell) :
    (FourPassOutput R (sourceMaxAlg "x" "m" B) (sourceExpAlg "x" "m" "e" B)
        (sourceSumAlg "e" "s" B) (sourceDivAlg "e" "s" "y" B) (rowGrid M) s
        (observeRows "y" M B) out ↔ out = expectedStableRows R "x" M hB s.mem) ∧
    (GridOutput R (sourceFusedAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out ↔
      out = expectedStableRows R "x" M hB s.mem) ∧
    (FourPassOutput R (sourceMaxAlg "x" "m" B) (sourceExpAlg "x" "m" "e" B)
        (sourceSumAlg "e" "s" B) (sourceDivAlg "e" "s" "y" B) (rowGrid M) s
        (observeRows "y" M B) out ↔
      GridOutput R (sourceFusedAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out) := by
  have h4 : FourPassOutput R (sourceMaxAlg "x" "m" B) (sourceExpAlg "x" "m" "e" B)
        (sourceSumAlg "e" "s" B) (sourceDivAlg "e" "s" "y" B) (rowGrid M) s
        (observeRows "y" M B) out ↔ out = expectedStableRows R "x" M hB s.mem :=
    (fourPassOutput_mem_congr R (sourceMax_mem R "x" "m" hB) (sourceExp_mem R "x" "m" "e" B)
      (sourceSum_mem R "e" "s" B) (sourceDiv_mem R "e" "s" "y" B) _ _ _ _).trans
      (fourPass_output_iff R M hB s out)
  have h1 : GridOutput R (sourceFusedAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out ↔
      out = expectedStableRows R "x" M hB s.mem :=
    (gridOutput_mem_congr R (sourceFused_mem R "x" "y" hB) _ _ _ _).trans
      (fusedAlg_gridOutput_iff R M hB s out)
  exact ⟨h4, h1, h4.trans h1.symm⟩

#axiomsClean sourceMaxAlg_execR
#axiomsClean sourceExpAlg_execR
#axiomsClean sourceSumAlg_execR
#axiomsClean sourceDivAlg_execR
#axiomsClean sourceFusedAlg_execR
#axiomsClean runPartition_mem_congr
#axiomsClean gridOutput_mem_congr
#axiomsClean fourPassOutput_mem_congr
#axiomsClean source_four_pass_equiv_fused

end
end VeriTile.Bench.Equiv.SoftmaxFusion.Source
