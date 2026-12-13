import bench.equiv.softmax_fusion.Kernels
import bench.examples.OnlineSoftmax.Proofs.Real
import bench.examples.SoftmaxStable.Proofs.Real
import VeriTile.Equiv.Grid
import VeriTile.Meta.StatementAudit

/-! # Per-block execution lemmas for softmax fusion (V3.1 / #249)

Provides closed-form `execR R` execution lemmas for the four separate passes
(`max`, `exp`, `sum`, `div`), their staged sequential compositions, the on-chip
`fusedKernel`, and the negative control `fusedNoMaxKernel`, over arbitrary
`RoundingModel R`, arbitrary positive row width `B`, and arbitrary `BlockState`.
-/

namespace VeriTile.Bench.Equiv.SoftmaxFusion
open VeriTile VeriTile.Triton VeriTile.Equiv VeriTile.Dist
open VeriTile.Triton.TiledSoftmax
noncomputable section

attribute [local simp] ComputeOp.toAlgorithm? ComputeDType.eraseDType

/-- Memory type alias matching `VeriTile.Equiv`. -/
abbrev Memory := RegionName → Nat → MemCell

/-- 1D row grid with `M` independent row blocks (`pid ∈ {0, ..., M - 1}`). -/
def rowGrid (M : Nat) : Grid := ⟨[M]⟩

/-- Row index (`program_id(0)`) of a grid index on `rowGrid M`. -/
def rowPid {M : Nat} (i : GridIndex (rowGrid M)) : Nat := i.toPids 0

/-- Construct the grid index for row `r : Fin M`. -/
def rowIdx {M : Nat} (r : Fin M) : GridIndex (rowGrid M) := fun a =>
  ⟨r.val, by
    have h0 : a.val = 0 := by
      have hlt := a.isLt
      change a.val < 1 at hlt
      omega
    simp [Grid.dim, rowGrid, r.isLt]⟩

theorem rowPid_rowIdx {M : Nat} (r : Fin M) : rowPid (rowIdx r) = r.val := by
  simp [rowPid, rowIdx, GridIndex.toPids, rowGrid, Grid.rank]

theorem rowPid_lt {M : Nat} (i : GridIndex (rowGrid M)) : rowPid i < M := by
  have h0 : 0 < (rowGrid M).rank := by simp [rowGrid, Grid.rank]
  simpa [rowPid, GridIndex.toPids, rowGrid, Grid.rank] using (i ⟨0, h0⟩).isLt

theorem rowPid_injective {M : Nat} {i j : GridIndex (rowGrid M)}
    (h : rowPid i = rowPid j) : i = j := by
  funext a
  have h0 : 0 < (rowGrid M).rank := by simp [rowGrid, Grid.rank]
  have ha : a = ⟨0, h0⟩ := by
    apply Fin.ext
    have hlt := a.isLt
    change a.val < 1 at hlt
    change a.val = 0
    omega
  subst a
  apply Fin.ext
  simpa [rowPid, GridIndex.toPids, rowGrid, Grid.rank] using h

theorem rowIdx_rowPid {M : Nat} (i : GridIndex (rowGrid M)) :
    rowIdx ⟨rowPid i, rowPid_lt i⟩ = i :=
  rowPid_injective (rowPid_rowIdx _)

/-- Full-cell observation of an `M × B` row-major region `reg`. -/
def observeRows (reg : RegionName) (M B : Nat) (m : Memory) : Fin M → Fin B → MemCell :=
  fun r c => m reg (r.val * B + c.val)

/-- Cell set of row `i` (length `B`) in region `reg`. -/
def rowCells (reg : RegionName) (B : Nat) {M : Nat} (i : GridIndex (rowGrid M)) :
    Set (RegionName × Nat) :=
  {c | c.1 = reg ∧ ∃ j : Fin B, c.2 = rowPid i * B + j.val}

/-- Singleton cell set `(reg, rowPid i)` for a scalar-per-row buffer. -/
def scalarCell (reg : RegionName) {M : Nat} (i : GridIndex (rowGrid M)) :
    Set (RegionName × Nat) :=
  {(reg, rowPid i)}

/-- All observed cells of an `M × B` row-major region `reg`. -/
def allRowCells (reg : RegionName) (M B : Nat) : Set (RegionName × Nat) :=
  {c | c.1 = reg ∧ ∃ (r : Fin M) (j : Fin B), c.2 = r.val * B + j.val}

theorem rowCells_disjoint {reg : RegionName} {B M : Nat} {i j : GridIndex (rowGrid M)}
    (hne : i ≠ j) : Disjoint (rowCells reg B i) (rowCells reg B j) := by
  apply Set.disjoint_left.mpr
  rintro ⟨r, o⟩ ⟨rfl, ci, hci⟩ ⟨_, cj, hcj⟩
  dsimp only at hci hcj
  have hB : 0 < B := Nat.pos_of_ne_zero (by have := ci.isLt; omega)
  have hpi : rowPid i = rowPid j := by
    have h1 : o / B = rowPid i := by
      rw [hci, Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt ci.isLt, Nat.add_zero]
    have h2 : o / B = rowPid j := by
      rw [hcj, Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt cj.isLt, Nat.add_zero]
    exact h1.symm.trans h2
  exact hne (rowPid_injective hpi)

theorem scalarCell_disjoint {reg : RegionName} {M : Nat} {i j : GridIndex (rowGrid M)}
    (hne : i ≠ j) : Disjoint (scalarCell reg i) (scalarCell reg j) := by
  apply Set.disjoint_left.mpr
  rintro c h1 h2
  simp only [scalarCell, Set.mem_singleton_iff] at h1 h2
  exact hne (rowPid_injective (congrArg Prod.snd (h1.symm.trans h2)))

theorem rowCells_disjoint_region {r1 r2 : RegionName} (hr : r1 ≠ r2) {B1 B2 M : Nat}
    (i j : GridIndex (rowGrid M)) :
    Disjoint (rowCells r1 B1 i) (rowCells r2 B2 j) := by
  apply Set.disjoint_left.mpr
  rintro ⟨r, o⟩ ⟨rfl, _⟩ ⟨h2, _⟩
  exact hr h2

theorem rowCells_disjoint_scalar {r1 r2 : RegionName} (hr : r1 ≠ r2) {B M : Nat}
    (i j : GridIndex (rowGrid M)) :
    Disjoint (rowCells r1 B i) (scalarCell r2 j) := by
  apply Set.disjoint_left.mpr
  rintro ⟨r, o⟩ ⟨rfl, _⟩ h2
  simp only [scalarCell, Set.mem_singleton_iff, Prod.mk.injEq] at h2
  exact hr h2.1

theorem scalarCell_disjoint_region {r1 r2 : RegionName} (hr : r1 ≠ r2) {M : Nat}
    (i j : GridIndex (rowGrid M)) :
    Disjoint (scalarCell r1 i) (scalarCell r2 j) := by
  apply Set.disjoint_left.mpr
  rintro ⟨r, o⟩ h1 h2
  simp only [scalarCell, Set.mem_singleton_iff, Prod.mk.injEq] at h1 h2
  exact hr (h1.1.symm.trans h2.1)

/-! ## Pure memory readers and writers -/

/-- Read a `.real` cell from raw memory, defaulting to `0`. -/
def rdReal (m : Memory) (reg : RegionName) (o : Nat) : ℝ :=
  match (m reg o).readAs .real with
  | some (some v) => v
  | _ => 0

/-- Read an `.fp16` cell from raw memory, defaulting to `0`. -/
def rdFp16 (m : Memory) (reg : RegionName) (o : Nat) : ℝ :=
  match (m reg o).readAs .fp16 with
  | some (some v) => v
  | _ => 0

/-- Write a single `.real` cell into raw memory. -/
def wrReal (m : Memory) (reg : RegionName) (o : Nat) (v : ℝ) : Memory :=
  fun r k => if r = reg ∧ k = o then MemCell.real v else m r k

/-- Write a row of `.real` cells `[p*B, p*B + B)` into raw memory. -/
def wrRowReal (m : Memory) (reg : RegionName) (p B : Nat) (vals : Fin B → ℝ) : Memory :=
  fun r k =>
    if h : r = reg ∧ p * B ≤ k ∧ k < p * B + B then
      MemCell.real (vals ⟨k - p * B, Nat.sub_lt_left_of_lt_add h.2.1 h.2.2⟩)
    else
      m r k

/-- Write a row of `.fp16` cells `[p*B, p*B + B)` into raw memory. -/
def wrRowFp16 (m : Memory) (reg : RegionName) (p B : Nat) (vals : Fin B → ℝ) : Memory :=
  fun r k =>
    if h : r = reg ∧ p * B ≤ k ∧ k < p * B + B then
      MemCell.of .fp16 (FloatDType.fp16.ofReal (vals ⟨k - p * B, Nat.sub_lt_left_of_lt_add h.2.1 h.2.2⟩))
    else
      m r k

@[simp] theorem rdReal_wrReal_same (m : Memory) (reg : RegionName) (o : Nat) (v : ℝ) :
    rdReal (wrReal m reg o v) reg o = v := by
  have hcell : wrReal m reg o v reg o = MemCell.real v := by simp [wrReal]
  unfold rdReal
  rw [hcell]
  rfl

theorem rdReal_wrReal_other (m : Memory) (reg : RegionName) (o : Nat) (v : ℝ)
    (r : RegionName) (k : Nat) (h : r ≠ reg ∨ k ≠ o) :
    rdReal (wrReal m reg o v) r k = rdReal m r k := by
  have hn : ¬ (r = reg ∧ k = o) := by
    rintro ⟨rfl, rfl⟩; exact h.elim (· rfl) (· rfl)
  simp [rdReal, wrReal, hn]

@[simp] theorem wrRowReal_at (m : Memory) (reg : RegionName) (p B : Nat)
    (vals : Fin B → ℝ) (j : Fin B) :
    wrRowReal m reg p B vals reg (p * B + j.val) = MemCell.real (vals j) := by
  have hcond : reg = reg ∧ p * B ≤ p * B + j.val ∧ p * B + j.val < p * B + B :=
    ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left j.isLt _⟩
  dsimp only [wrRowReal]
  rw [dif_pos hcond]
  congr 1
  exact congrArg vals (Fin.ext (Nat.add_sub_cancel_left (p * B) j.val))

@[simp] theorem wrRowFp16_at (m : Memory) (reg : RegionName) (p B : Nat)
    (vals : Fin B → ℝ) (j : Fin B) :
    wrRowFp16 m reg p B vals reg (p * B + j.val) =
      MemCell.of .fp16 (FloatDType.fp16.ofReal (vals j)) := by
  have hcond : reg = reg ∧ p * B ≤ p * B + j.val ∧ p * B + j.val < p * B + B :=
    ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left j.isLt _⟩
  dsimp only [wrRowFp16]
  rw [dif_pos hcond]
  congr 2
  exact congrArg vals (Fin.ext (Nat.add_sub_cancel_left (p * B) j.val))

@[simp] theorem rdFp16_wrRowFp16_same (m : Memory) (reg : RegionName) (p B : Nat)
    (vals : Fin B → ℝ) (j : Fin B) :
    rdFp16 (wrRowFp16 m reg p B vals) reg (p * B + j.val) = vals j := by
  unfold rdFp16
  rw [wrRowFp16_at]
  simp [MemCell.readAs, MemCell.of, FloatDType.ofReal, FloatDType.ofWithBot]

theorem wrRowReal_other (m : Memory) (reg : RegionName) (p B : Nat)
    (vals : Fin B → ℝ) (r : RegionName) (k : Nat)
    (h : ¬ (r = reg ∧ ∃ j : Fin B, k = p * B + j.val)) :
    wrRowReal m reg p B vals r k = m r k := by
  have hn : ¬ (r = reg ∧ p * B ≤ k ∧ k < p * B + B) := by
    rintro ⟨rfl, h1, h2⟩
    exact h ⟨rfl, ⟨k - p * B, Nat.sub_lt_left_of_lt_add h1 h2⟩, (Nat.add_sub_of_le h1).symm⟩
  simp [wrRowReal, hn]

theorem wrRowFp16_other (m : Memory) (reg : RegionName) (p B : Nat)
    (vals : Fin B → ℝ) (r : RegionName) (k : Nat)
    (h : ¬ (r = reg ∧ ∃ j : Fin B, k = p * B + j.val)) :
    wrRowFp16 m reg p B vals r k = m r k := by
  have hn : ¬ (r = reg ∧ p * B ≤ k ∧ k < p * B + B) := by
    rintro ⟨rfl, h1, h2⟩
    exact h ⟨rfl, ⟨k - p * B, Nat.sub_lt_left_of_lt_add h1 h2⟩, (Nat.add_sub_of_le h1).symm⟩
  simp [wrRowFp16, hn]

/-- Row-level scatter helper: folding `writeMem` over `TileShape.allIndices [B]`
produces `wrRowReal`. -/
theorem foldl_writeMem_eq_wrRowReal (s : BlockState) (reg : RegionName)
    (p B : Nat) (vals : Fin B → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (k : TileIndex [B]) => acc.writeMem reg (p * B + k.1.val) (vals k.1)) s).mem =
    wrRowReal s.mem reg p B vals := by
  funext r o
  by_cases h : r = reg ∧ p * B ≤ o ∧ o < p * B + B
  · obtain ⟨rfl, h1, h2⟩ := h
    let j : Fin B := ⟨o - p * B, Nat.sub_lt_left_of_lt_add h1 h2⟩
    have ho : o = p * B + j.val := (Nat.add_sub_of_le h1).symm
    rw [ho, wrRowReal_at]
    have hmem : ∀ (l : List (TileIndex [B])) (acc : BlockState),
        ((j, PUnit.unit) ∈ l ∨ acc.mem r (p * B + j.val) = MemCell.real (vals j)) →
        (l.foldl (fun a k => a.writeMem r (p * B + k.1.val) (vals k.1)) acc).mem
          r (p * B + j.val) = MemCell.real (vals j) := by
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
          simp [BlockState.writeMem, hhd]
        · have hne : p * B + hd.1.val ≠ p * B + j.val := fun eq =>
            hhd (Fin.ext (Nat.add_left_cancel eq))
          rcases hc with hm | heq
          · rcases List.mem_cons.mp hm with rfl | htl
            · exact absurd rfl hhd
            · exact Or.inl htl
          · right
            have hmem' : (acc.writeMem r (p * B + hd.1.val) (vals hd.1)).mem r (p * B + j.val) =
                acc.mem r (p * B + j.val) := by
              simp [BlockState.writeMem, show j.val ≠ hd.1.val from fun eq => hhd (Fin.ext eq.symm)]
            rw [hmem', heq]
    exact hmem _ s (Or.inl (TileShape.mem_allIndices [B] (j, PUnit.unit)))
  · rw [wrRowReal_other s.mem reg p B vals r o (by
      rintro ⟨rfl, j, rfl⟩
      exact h ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left j.isLt _⟩)]
    by_cases hr : r = reg
    · subst r
      exact BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
        (fun k _ heq => h ⟨rfl, by rw [← heq]; exact Nat.le_add_right _ _,
          by rw [← heq]; exact Nat.add_lt_add_left k.1.isLt _⟩) s
    · exact BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o s

/-- Row-level scatter helper for FP16 stores under `RoundingModel R`. -/
private theorem foldl_writeMemAsR_fp16_eq_wrRowFp16 (R : RoundingModel) (s : BlockState)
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
        · have hne : p * B + hd.1.val ≠ p * B + j.val := fun eq =>
            hhd (Fin.ext (Nat.add_left_cancel eq))
          rcases hc with hm | heq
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

/-! ## Pure per-row softmax state transitions -/

/-- Row vector read from `.real` region `reg` at row `p`. -/
def readRowReal (m : Memory) (reg : RegionName) (p B : Nat) : Fin B → ℝ :=
  fun j => rdReal m reg (p * B + j.val)

/-- Row vector read from `.fp16` region `reg` at row `p`. -/
def readRowFp16 (m : Memory) (reg : RegionName) (p B : Nat) : Fin B → ℝ :=
  fun j => rdFp16 m reg (p * B + j.val)

/-- Rounded stable softmax row under rounding model `R` (FP16-quantized `exp(x - m)`). -/
def roundedStableSoftmaxRow (R : RoundingModel) {B : Nat} (hB : 0 < B) (xs : Fin B → ℝ) :
    Fin B → ℝ :=
  let m := tileMax hB xs
  let es := fun j : Fin B => R.round .fp16 (Real.exp (xs j - m))
  let s := ∑ j : Fin B, es j
  fun j => es j / s

/-- Rounded unshifted softmax row under rounding model `R` (FP16-quantized `exp(x)`). -/
def roundedNoMaxSoftmaxRow (R : RoundingModel) {B : Nat} (xs : Fin B → ℝ) :
    Fin B → ℝ :=
  let es := fun j : Fin B => R.round .fp16 (Real.exp (xs j))
  let s := ∑ j : Fin B, es j
  fun j => es j / s

/-- Pure memory transition of pass 1 (`maxKernel`). -/
def maxStep (xReg mReg : RegionName) {B : Nat} (hB : 0 < B) (p : Nat) (m : Memory) : Memory :=
  wrReal m mReg p (tileMax hB (readRowReal m xReg p B))

/-- Pure memory transition of pass 2 (`expKernel`) under rounding model `R`. -/
def expStep (R : RoundingModel) (xReg mReg eReg : RegionName) (B p : Nat) (m : Memory) : Memory :=
  let xs := readRowReal m xReg p B
  let mv := rdReal m mReg p
  wrRowFp16 m eReg p B (fun j => R.round .fp16 (Real.exp (xs j - mv)))

/-- Pure memory transition of pass 3 (`sumKernel`). -/
def sumStep (eReg sReg : RegionName) (B p : Nat) (m : Memory) : Memory :=
  let es := readRowFp16 m eReg p B
  wrReal m sReg p (∑ j : Fin B, es j)

/-- Pure memory transition of pass 4 (`divKernel`). -/
def divStep (eReg sReg yReg : RegionName) (B p : Nat) (m : Memory) : Memory :=
  let es := readRowFp16 m eReg p B
  let sv := rdReal m sReg p
  wrRowReal m yReg p B (fun j => es j / sv)

/-- Pure memory transition of `fusedKernel` under rounding model `R`. -/
def fusedStep (R : RoundingModel) (xReg yReg : RegionName) {B : Nat} (hB : 0 < B)
    (p : Nat) (m : Memory) : Memory :=
  wrRowReal m yReg p B (roundedStableSoftmaxRow R hB (readRowReal m xReg p B))

/-- Pure memory transition of `fusedNoMaxKernel` under rounding model `R`. -/
def fusedNoMaxStep (R : RoundingModel) (xReg yReg : RegionName) (B p : Nat) (m : Memory) : Memory :=
  wrRowReal m yReg p B (roundedNoMaxSoftmaxRow R (readRowReal m xReg p B))

/-! ## Closed-form single-block `execR` theorems -/

private theorem readMemAs_real_eq (s : BlockState) (r : RegionName) (o : Nat) :
    s.readMemAs .real r o = some (rdReal s.mem r o) := by
  simp only [BlockState.readMemAs, rdReal, FloatDType.ofReal, FloatDType.ofWithBot,
    FloatDType.storeValue, FloatDType.toWithBot, FloatDType.toTileDType]
  cases (s.mem r o).readAs .real with
  | none => rfl
  | some x =>
    cases x with
    | none => rfl
    | some v => rfl

private theorem readMemAs_fp16_eq (s : BlockState) (r : RegionName) (o : Nat) :
    s.readMemAs .fp16 r o = FloatDType.fp16.ofReal (rdFp16 s.mem r o) := by
  simp only [BlockState.readMemAs, rdFp16, FloatDType.ofReal, FloatDType.ofWithBot,
    FloatDType.storeValue, FloatDType.toWithBot, FloatDType.toTileDType]
  cases (s.mem r o).readAs .fp16 with
  | none => rfl
  | some x =>
    cases x with
    | none => rfl
    | some v => rfl

private theorem writeMemAs_real_mem (s : BlockState) (reg : RegionName) (o : Nat) (v : ℝ) :
    (s.writeMemAs .real reg o (some v)).mem = wrReal s.mem reg o v := by
  funext r k
  simp [BlockState.writeMemAs, wrReal, MemCell.real, FloatDType.storeValue,
    FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]

private theorem writeMemAs_real_eq_writeMem (s : BlockState) (reg : RegionName) (o : Nat) (v : ℝ) :
    s.writeMemAs .real reg o (some v) = s.writeMem reg o v := by
  cases s
  simp [BlockState.writeMemAs, BlockState.writeMem, MemCell.real, FloatDType.storeValue,
    FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]

private theorem foldl_pids {α : Type} (xs : List α) (g : BlockState → α → BlockState)
    (hg : ∀ st x, (g st x).pids = st.pids) (init : BlockState) :
    (xs.foldl g init).pids = init.pids := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih => rw [List.foldl_cons, ih, hg]

/-- Pass 1 (`maxKernel`) single-block execution under arbitrary `R`. -/
theorem maxAlg_execR (R : RoundingModel) (xReg mReg : RegionName) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    ∃ f, execR R (maxAlg xReg mReg B) s = some f ∧
      f.mem = maxStep xReg mReg hB (s.pids 0) s.mem ∧ f.pids = s.pids := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [execR, maxAlg, maxKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, ComputeExpr.toAlgorithm?,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  funext r k
  simp [maxStep, readRowReal, wrReal, BlockState.writeMem, tileMax, TiledLogSumExp.blockMax,
    BlockState.readMem, rdReal]
  rfl

/-- Pass 2 (`expKernel`) single-block execution under arbitrary `R`. -/
theorem expAlg_execR (R : RoundingModel) (xReg mReg eReg : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (expAlg xReg mReg eReg B) s = some f ∧
      f.mem = expStep R xReg mReg eReg B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, expAlg, expKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    ComputeExpr.toAlgorithm?, BlockState.writeMemTypedR]
  refine ⟨?_, ?_⟩
  · have hcast : ∀ v : ℝ,
        R.cast .real .fp16 (some v) = FloatDType.fp16.ofReal (R.round .fp16 v) := fun _ => rfl
    simp only [hcast]
    refine (foldl_writeMemAsR_fp16_eq_wrRowFp16 R _ eReg (s.pids 0) B
      (fun j : Fin B => R.round .fp16 (Real.exp (s.readMem xReg (s.pids 0 * B + j.val) - s.readMem mReg (s.pids 0))))).trans ?_
    simp [expStep, readRowReal, R.round_idem, BlockState.readMem, rdReal]
    rfl
  · apply foldl_pids; intro _ _; rfl

/-- Pass 3 (`sumKernel`) single-block execution under arbitrary `R`. -/
theorem sumAlg_execR (R : RoundingModel) (eReg sReg : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (sumAlg eReg sReg B) s = some f ∧
      f.mem = sumStep eReg sReg B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, sumAlg, sumKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, ComputeExpr.toAlgorithm?,
    BlockState.readMemValue, readMemAs_fp16_eq, RoundingModel.cast,
    FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  funext r k
  simp [sumStep, readRowFp16, wrReal, BlockState.writeMem]
  rfl

/-- Pass 4 (`divKernel`) single-block execution under arbitrary `R`. -/
theorem divAlg_execR (R : RoundingModel) (eReg sReg yReg : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (divAlg eReg sReg yReg B) s = some f ∧
      f.mem = divStep eReg sReg yReg B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, divAlg, divKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.div,
    ComputeExpr.toAlgorithm?, BlockState.readMemValue, readMemAs_fp16_eq,
    RoundingModel.cast, FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  refine ⟨?_, ?_⟩
  · exact (foldl_writeMem_eq_wrRowReal _ yReg (s.pids 0) B
      (fun j : Fin B => rdFp16 s.mem eReg (s.pids 0 * B + j.val) / s.readMem sReg (s.pids 0))).trans rfl
  · apply foldl_pids; intro _ _; rfl

/-- On-chip `fusedKernel` single-block execution under arbitrary `R`. -/
theorem fusedAlg_execR (R : RoundingModel) (xReg yReg : RegionName) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    ∃ f, execR R (fusedAlg xReg yReg B) s = some f ∧
      f.mem = fusedStep R xReg yReg hB (s.pids 0) s.mem ∧ f.pids = s.pids := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [execR, fusedAlg, fusedKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, ComputeExpr.toAlgorithm?,
    Tile.reduceMaxDrop, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    RoundingModel.cast, FloatDType.ofWithBot, FloatDType.toWithBot,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  refine ⟨?_, ?_⟩
  · exact (foldl_writeMem_eq_wrRowReal _ yReg (s.pids 0) (n + 1)
      (roundedStableSoftmaxRow R (Nat.succ_pos n) (readRowReal s.mem xReg (s.pids 0) (n + 1)))).trans rfl
  · apply foldl_pids; intro _ _; rfl

/-- Negative-control `fusedNoMaxKernel` single-block execution under arbitrary `R`. -/
theorem fusedNoMaxAlg_execR (R : RoundingModel) (xReg yReg : RegionName) (B : Nat)
    (s : BlockState) :
    ∃ f, execR R (fusedNoMaxAlg xReg yReg B) s = some f ∧
      f.mem = fusedNoMaxStep R xReg yReg B (s.pids 0) s.mem ∧ f.pids = s.pids := by
  simp [execR, fusedNoMaxAlg, fusedNoMaxKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
    ComputeExpr.toAlgorithm?,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    RoundingModel.cast, FloatDType.ofWithBot, FloatDType.toWithBot,
    BlockState.writeMemTypedR, BlockState.writeMemTyped]
  refine ⟨?_, ?_⟩
  · exact (foldl_writeMem_eq_wrRowReal _ yReg (s.pids 0) B
      (roundedNoMaxSoftmaxRow R (readRowReal s.mem xReg (s.pids 0) B))).trans rfl
  · apply foldl_pids; intro _ _; rfl

/-- `stepStmtsR` distributes over list append. -/
theorem stepStmtsR_append (R : RoundingModel) (l1 l2 : List Stmt) (s : BlockState) :
    stepStmtsR R (l1 ++ l2) s = (stepStmtsR R l1 s).bind (stepStmtsR R l2) := by
  induction l1 generalizing s with
  | nil => simp [stepStmtsR]
  | cons st rest ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s with
    | none => rfl
    | some s' => exact ih s'

/-- Staged composition of pass 1 + pass 2 (`max` then `exp`). -/
theorem maxExpStagedAlg_execR (R : RoundingModel) (xReg mReg eReg : RegionName)
    {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR R (maxExpStagedAlg xReg mReg eReg B) s = some f ∧
      f.mem = expStep R xReg mReg eReg B (s.pids 0) (maxStep xReg mReg hB (s.pids 0) s.mem) ∧
      f.pids = s.pids := by
  obtain ⟨s1, h1, hm1, hp1⟩ := maxAlg_execR R xReg mReg hB s
  obtain ⟨s2, h2, hm2, hp2⟩ := expAlg_execR R xReg mReg eReg B s1
  refine ⟨s2, ?_, ?_, hp2.trans hp1⟩
  · change stepStmtsR R ((maxAlg xReg mReg B).body ++ (expAlg xReg mReg eReg B).body) s = some s2
    rw [stepStmtsR_append]
    change (execR R (maxAlg xReg mReg B) s).bind (execR R (expAlg xReg mReg eReg B)) = some s2
    rw [h1, Option.bind_some, h2]
  · rw [hm2, hm1, hp1]

/-- Staged composition of passes 1–3 (`max`, `exp`, `sum`). -/
theorem maxExpSumStagedAlg_execR (R : RoundingModel) (xReg mReg eReg sReg : RegionName)
    {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR R (maxExpSumStagedAlg xReg mReg eReg sReg B) s = some f ∧
      f.mem = sumStep eReg sReg B (s.pids 0)
        (expStep R xReg mReg eReg B (s.pids 0) (maxStep xReg mReg hB (s.pids 0) s.mem)) ∧
      f.pids = s.pids := by
  obtain ⟨s1, h1, hm1, hp1⟩ := maxExpStagedAlg_execR R xReg mReg eReg hB s
  obtain ⟨s2, h2, hm2, hp2⟩ := sumAlg_execR R eReg sReg B s1
  refine ⟨s2, ?_, ?_, hp2.trans hp1⟩
  · change stepStmtsR R
      ((maxExpStagedAlg xReg mReg eReg B).body ++ (sumAlg eReg sReg B).body) s = some s2
    rw [stepStmtsR_append]
    change (execR R (maxExpStagedAlg xReg mReg eReg B) s).bind (execR R (sumAlg eReg sReg B)) = some s2
    rw [h1, Option.bind_some, h2]
  · rw [hm2, hm1, hp1]

/-- Staged composition of all 4 passes (`max`, `exp`, `sum`, `div`). -/
theorem fourPassStagedAlg_execR (R : RoundingModel) (xReg mReg eReg sReg yReg : RegionName)
    {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR R (fourPassStagedAlg xReg mReg eReg sReg yReg B) s = some f ∧
      f.mem = divStep eReg sReg yReg B (s.pids 0)
        (sumStep eReg sReg B (s.pids 0)
          (expStep R xReg mReg eReg B (s.pids 0) (maxStep xReg mReg hB (s.pids 0) s.mem))) ∧
      f.pids = s.pids := by
  obtain ⟨s1, h1, hm1, hp1⟩ := maxExpSumStagedAlg_execR R xReg mReg eReg sReg hB s
  obtain ⟨s2, h2, hm2, hp2⟩ := divAlg_execR R eReg sReg yReg B s1
  refine ⟨s2, ?_, ?_, hp2.trans hp1⟩
  · change stepStmtsR R
      ((maxExpSumStagedAlg xReg mReg eReg sReg B).body ++ (divAlg eReg sReg yReg B).body) s = some s2
    rw [stepStmtsR_append]
    change (execR R (maxExpSumStagedAlg xReg mReg eReg sReg B) s).bind
      (execR R (divAlg eReg sReg yReg B)) = some s2
    rw [h1, Option.bind_some, h2]
  · rw [hm2, hm1, hp1]

/-- When the scratch regions `"m"`, `"e"`, `"s"` are pairwise distinct from `"x"` and `"y"`,
the 4-pass staged composition stores the exact same row into `"y"` as `fusedKernel`. -/
theorem fourPassStaged_output_eq_fused (R : RoundingModel) {B : Nat} (hB : 0 < B)
    (p : Nat) (m : Memory) (j : Fin B) :
    (divStep "e" "s" "y" B p (sumStep "e" "s" B p
      (expStep R "x" "m" "e" B p (maxStep "x" "m" hB p m)))) "y" (p * B + j.val) =
    (fusedStep R "x" "y" hB p m) "y" (p * B + j.val) := by
  have hxm : ("x" : RegionName) ≠ "m" := by decide
  have hes : ("e" : RegionName) ≠ "s" := by decide
  have hx : readRowReal (maxStep "x" "m" hB p m) "x" p B = readRowReal m "x" p B := by
    funext k
    simp [readRowReal, maxStep, rdReal_wrReal_other _ _ _ _ _ _ (Or.inl hxm)]
  have hm : rdReal (maxStep "x" "m" hB p m) "m" p = tileMax hB (readRowReal m "x" p B) := by
    simp [maxStep]
  have he1 : readRowFp16 (expStep R "x" "m" "e" B p (maxStep "x" "m" hB p m)) "e" p B =
      fun k : Fin B => R.round .fp16 (Real.exp (readRowReal m "x" p B k - tileMax hB (readRowReal m "x" p B))) := by
    funext k
    simp [readRowFp16, expStep, hx, hm]
  have he2 : readRowFp16 (sumStep "e" "s" B p (expStep R "x" "m" "e" B p (maxStep "x" "m" hB p m))) "e" p B =
      fun k : Fin B => R.round .fp16 (Real.exp (readRowReal m "x" p B k - tileMax hB (readRowReal m "x" p B))) := by
    funext k
    have hne : ¬ (("e" : RegionName) = "s" ∧ p * B + k.val = p) := fun h => hes h.1
    simp only [readRowFp16, sumStep, rdFp16, wrReal, if_neg hne]
    exact congrFun he1 k
  have hs : rdReal (sumStep "e" "s" B p (expStep R "x" "m" "e" B p (maxStep "x" "m" hB p m))) "s" p =
      ∑ k : Fin B, R.round .fp16 (Real.exp (readRowReal m "x" p B k - tileMax hB (readRowReal m "x" p B))) := by
    simp [sumStep, he1]
  simp only [divStep, fusedStep, roundedStableSoftmaxRow, wrRowReal_at, he2, hs]

end
end VeriTile.Bench.Equiv.SoftmaxFusion
