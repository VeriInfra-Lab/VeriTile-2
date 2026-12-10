import bench.dist.tutorials.T04.Proofs.WholePath

/-!
# T04 whole launch: the staging segment's footprint and staged memory

The first code segment of a K6 CTA (local prologue, header staging and the 16 × 128 copy
loop) as a finite footprint and as memory contents, for every CTA, bank, count, return
offset and payload, at most four rows starting at row four or below (`stage_exists`).

The signed footprint `stmtsFoot` is `Set`-valued and the masked copy is not decided by the
kernel. `codeCells` is a finite shadow for the statement forms that occur: loads and stores
whose addresses and masks read only registers, register operands, and a copy loop of at most
one iteration. `codeCells_sound` proves that every cell the signed footprint holds is in the
shadow's lists.

- `stage_cells`: the shadow's read and write lists of the staging segment, in the IR's own
  arithmetic, kernel-compared per case.
- `stage_foot`: the signed footprint of the staging segment is within those lists.
- `stage_frame`: the staging segment leaves every cell outside the write list unchanged.
- `stage_header`: the dispatch staging writes the row count and the start row to the two
  `splits_src` words of the CTA.
- `stage_rows`: the dispatch staging copies each `send` row cell to the `src` cell at the
  same offset.

- `copyFold`, `copyFold_hit`: the combine copy as a store fold, and the value of each copied
  cell in it. The combine copy's `src` base is symbolic in the bank, so the kernel does not
  decide where each lane lands. `WholeStageCopy` compares the combine staging with this fold
  per case and proves the combine copy's cell values (`stage_rows_combine`). -/

namespace VeriTile.Bench.T04.WholeStage
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
open private lazyStep lazyStep_eq atMostOne atMostOne_eq code from bench.dist.tutorials.T04.Proofs.WholePath
open private flatRun flatRun_eq from bench.dist.tutorials.T04.Proofs.RepairedSource
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

set_option maxHeartbeats 4000000 in
/-- Operands that read no memory: `registerOp` plus broadcasts and boolean conjunction. -/
def pureOp : Op d sh → Bool
  | .constNat _ | .constInt _ | .constBool _ | .ref .. | .programId _ | .ptrBase _ | .arange _ => Bool.true
  | .full _ a | .castNatToInt a | .castIntToNat a | .expandDim _ a | .broadcast a _ => pureOp a
  | .ptrAdd _ a b | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .floorDiv _ _ a b | .lt _ _ a b | .mod _ _ a b | .boolAnd _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

set_option maxHeartbeats 4000000 in
theorem pureOp_reads (o : Op d sh) (h : pureOp o = Bool.true) (s : BlockState) :
    opReads o s = ∅ := by
  fun_induction pureOp <;> simp_all [opReads]

/-- The active lanes of a mask, as a list. -/
def activeLanes {d : TileDType} {sh : TileShape} (s : BlockState) : MaskOpt d sh → List (TileIndex sh)
  | .none => sh.allIndices
  | .mask m | .maskOther m _ => match evalOp m s with
    | some ms => sh.allIndices.filter (fun i => ms.data i)
    | none => []

theorem mem_activeLanes {d : TileDType} {sh : TileShape} {s : BlockState} {mask : MaskOpt d sh}
    {i : TileIndex sh} (h : mask.Active s i) : i ∈ activeLanes s mask := by
  cases mask with
  | none => exact TileShape.mem_allIndices sh i
  | mask m =>
    obtain ⟨ms, he, hd⟩ := h
    simp [activeLanes, he, hd, TileShape.mem_allIndices]
  | maskOther m o =>
    obtain ⟨ms, he, hd⟩ := h
    simp [activeLanes, he, hd, TileShape.mem_allIndices]

/-- Masks whose operands read only registers. -/
def maskRegister {d : TileDType} {sh : TileShape} : MaskOpt d sh → Bool
  | .none => Bool.true
  | .mask m => pureOp m
  | .maskOther m o => pureOp m && pureOp o

theorem maskReads_register {d : TileDType} {sh : TileShape} {mask : MaskOpt d sh}
    (h : maskRegister mask = Bool.true) (s : BlockState) : maskReads mask s = ∅ := by
  cases mask <;> simp_all [maskRegister, maskReads, pureOp_reads]

/-- The cells a memory access addresses at the given lanes, when its address reads only
registers. -/
def memCells {d : TileDType} {sh : TileShape} (mem : MemAccess d sh) (s : BlockState)
    (lanes : List (TileIndex sh)) : Option (List BlockCell) :=
  match mem with
  | .region r off => if pureOp off then
      (evalOp off s).map (fun offs => lanes.map (fun i => (Region.cast r, offs.data i))) else none
  | .ptr p => if pureOp p then
      (evalOp p s).map (fun ps => lanes.map (fun i => ((ps.data i).1, (ps.data i).2))) else none
  | .blockPtr _ _ => none

theorem memCells_sound {d : TileDType} {sh : TileShape} {mem : MemAccess d sh} {s : BlockState}
    {mask : MaskOpt d sh} {l : List BlockCell} (h : memCells mem s (activeLanes s mask) = some l) :
    memReads mem s = ∅ ∧ accessCells mem s (mask.Active s) ⊆ {c | c ∈ l} := by
  cases mem with
  | region r off =>
    simp only [memCells] at h
    split at h
    next reg =>
      obtain ⟨offs, he, rfl⟩ := Option.map_eq_some_iff.mp h
      refine ⟨pureOp_reads _ reg s, ?_⟩
      rintro c ⟨offs', he', i, act, rfl⟩
      cases he.symm.trans he'
      exact List.mem_map.mpr ⟨i, mem_activeLanes act, rfl⟩
    next => cases h
  | ptr p =>
    simp only [memCells] at h
    split at h
    next reg =>
      obtain ⟨ps, he, rfl⟩ := Option.map_eq_some_iff.mp h
      refine ⟨pureOp_reads _ reg s, ?_⟩
      rintro c ⟨ps', he', i, act, rfl⟩
      cases he.symm.trans he'
      exact List.mem_map.mpr ⟨i, mem_activeLanes act, rfl⟩
    next => cases h
  | blockPtr p bc => cases h

/-- The cells an operand reads: a load whose address and mask read only registers, or a
register-only operand. -/
def opCells {d : TileDType} {sh : TileShape} (o : Op d sh) (s : BlockState) : Option (List BlockCell) :=
  match o with
  | .load _ mem mask _ => if maskRegister mask then memCells mem s (activeLanes s mask) else none
  | o => if pureOp o then some [] else none

theorem opCells_sound {d : TileDType} {sh : TileShape} {o : Op d sh} {s : BlockState} {l : List BlockCell}
    (h : opCells o s = some l) : opReads o s ⊆ {c | c ∈ l} := by
  unfold opCells at h
  split at h
  next mem mask other =>
    split at h
    next reg =>
      obtain ⟨hm, hc⟩ := memCells_sound h
      have hk := maskReads_register reg s
      intro c hc'
      unfold opReads at hc'
      rcases hc' with r | r | r
      · cases mem <;> simp_all [memReads]
      · cases mask <;> simp_all [maskReads, maskRegister, pureOp_reads]
      · exact hc r
    next => cases h
  next o' _ =>
    split at h
    next reg => rw [pureOp_reads _ reg s]; exact fun _ h => h.elim
    next => cases h

/-- The cells an assignment or a store reads and writes. -/
def stmtCells : Stmt → BlockState → Option (List BlockCell × List BlockCell)
  | .assign _ _ _ e, s => (opCells e s).map (·, [])
  | .store _ _ mem v mask, s => if pureOp v && maskRegister mask then
      (memCells mem s (activeLanes s mask)).map ([], ·) else none
  | _, _ => none

/-- Membership in a foot bound. -/
def Within (f : Foot) (l : List BlockCell × List BlockCell) : Prop :=
  f.1 ⊆ {c | c ∈ l.1} ∧ f.2 ⊆ {c | c ∈ l.2}

theorem stmtCells_sound {st : Stmt} {s : BlockState} {l : List BlockCell × List BlockCell}
    (h : stmtCells st s = some l) : Within (stmtFoot st s) l := by
  cases st with
  | assign d sh r e =>
    simp only [stmtCells] at h
    obtain ⟨l', he, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨by simpa [stmtFoot] using opCells_sound he, by simp [stmtFoot]⟩
  | store d sh mem v mask =>
    simp only [stmtCells] at h
    split at h
    next reg =>
      simp only [Bool.and_eq_true] at reg
      obtain ⟨l', he, rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨hm, hc⟩ := memCells_sound he
      refine ⟨?_, by simpa [stmtFoot] using hc⟩
      simp [stmtFoot, hm, pureOp_reads _ reg.1, maskReads_register reg.2]
    next => cases h
  | _ => cases h

/-- The cells a loop-free statement list reads and writes. -/
def bodyCells : List Stmt → BlockState → Option (List BlockCell × List BlockCell)
  | [], _ => some ([], [])
  | st :: rest, s => do
    let f ← stmtCells st s
    let s' ← lazyStep st s
    let g ← bodyCells rest s'
    return (f.1 ++ g.1, f.2 ++ g.2)

theorem Within.seq {f g : Foot} {a b : List BlockCell × List BlockCell} (hf : Within f a) (hg : Within g b) :
    Within (Foot.seq f g) (a.1 ++ b.1, a.2 ++ b.2) := by
  constructor
  · rintro c (h | h)
    · exact List.mem_append_left _ (hf.1 h)
    · exact List.mem_append_right _ (hg.1 h)
  · rintro c (h | h)
    · exact List.mem_append_left _ (hf.2 h)
    · exact List.mem_append_right _ (hg.2 h)

theorem Within.empty (l : List BlockCell × List BlockCell) : Within (∅, ∅) l :=
  ⟨fun _ h => h.elim, fun _ h => h.elim⟩

theorem bodyCells_sound : ∀ {code : List Stmt} {s : BlockState} {l : List BlockCell × List BlockCell},
    bodyCells code s = some l → Within (stmtsFoot code s) l
  | [], s, l, h => by
    simp only [bodyCells, Option.some.injEq] at h; subst h
    rw [stmtsFoot]; exact Within.empty _
  | st :: rest, s, l, h => by
    simp only [bodyCells, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs, g, hg, rfl⟩ := h
    rw [stmtsFoot, ← lazyStep_eq, hs]
    exact (stmtCells_sound hf).seq (bodyCells_sound hg)

/-- The cells a statement reads and writes, with a loop of at most one iteration over a
loop-free body. -/
def topCells : Stmt → BlockState → Option (List BlockCell × List BlockCell)
  | .forRangeInt i a b u body, s =>
    if pureOp a && pureOp b && pureOp u then do
      let a' ← evalOp a s
      let b' ← evalOp b s
      let u' ← evalOp u s
      let start := a'.data PUnit.unit
      let stop := b'.data PUnit.unit
      let stride := u'.data PUnit.unit
      if stride ≠ 0 ∧ stop ≤ start then some ([], [])
      else if stride ≠ 0 ∧ start < stop ∧ stop ≤ start + stride then
        bodyCells body (s.setReg i .int [] (Tile.scalar start))
      else none
    else none
  | st, s => stmtCells st s

theorem topCells_sound {st : Stmt} {s : BlockState} {l : List BlockCell × List BlockCell}
    (h : topCells st s = some l) : Within (stmtFoot st s) l := by
  unfold topCells at h
  split at h
  next i a b u body =>
    split at h
    next reg =>
      simp only [Bool.and_eq_true] at reg
      obtain ⟨⟨ra, rb⟩, ru⟩ := reg
      simp only [bind, Option.bind_eq_some_iff] at h
      obtain ⟨a', ha, b', hb, u', hu, h⟩ := h
      rw [stmtFoot, pureOp_reads _ ra, pureOp_reads _ rb, pureOp_reads _ ru, ha, hb, hu]
      dsimp only
      have pre : Within ((∅ : Set BlockCell) ∪ (∅ ∪ ∅), (∅ : Set BlockCell)) ([], []) :=
        ⟨fun _ h => by simp at h, fun _ h => h.elim⟩
      split at h
      next none =>
        cases h
        simpa using pre.seq (by rw [rangeIntFoot_ge none.1 (not_lt.mpr none.2)]; exact Within.empty ([], []))
      next =>
        split at h
        next one =>
          obtain ⟨nz, lt, le⟩ := one
          rw [rangeIntFoot_lt nz lt]
          have body_ok := bodyCells_sound h
          have : Within (Foot.seq (stmtsFoot body (s.setReg i .int [] (Tile.scalar (a'.data PUnit.unit))))
              (match stepStmts body (s.setReg i .int [] (Tile.scalar (a'.data PUnit.unit))) with
                | some s' => rangeIntFoot i (a'.data PUnit.unit + ↑(u'.data PUnit.unit)) (b'.data PUnit.unit)
                    (u'.data PUnit.unit) body s'
                | none => (∅, ∅))) (l.1 ++ [], l.2 ++ []) := by
            refine Within.seq (b := ([], [])) body_ok ?_
            split
            · rw [rangeIntFoot_ge nz (not_lt.mpr le)]; exact Within.empty _
            · exact Within.empty _
          simpa using pre.seq this
        next => cases h
    next => cases h
  next => exact stmtCells_sound h

/-- The cells a statement list reads and writes, running each statement with `atMostOne`. -/
def codeCells : List Stmt → BlockState → Option (List BlockCell × List BlockCell)
  | [], _ => some ([], [])
  | st :: rest, s => do
    let f ← topCells st s
    let s' ← atMostOne st s
    let g ← codeCells rest s'
    return (f.1 ++ g.1, f.2 ++ g.2)

/-- **Finite footprint bound.** When `codeCells` succeeds, every cell the code reads or
writes, along its actual execution, is in the corresponding list. -/
theorem codeCells_sound : ∀ {code : List Stmt} {s : BlockState} {l : List BlockCell × List BlockCell},
    codeCells code s = some l → Within (stmtsFoot code s) l
  | [], s, l, h => by
    simp only [codeCells, Option.some.injEq] at h; subst h
    rw [stmtsFoot]; exact Within.empty _
  | st :: rest, s, l, h => by
    simp only [codeCells, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs, g, hg, rfl⟩ := h
    rw [stmtsFoot, ← atMostOne_eq, hs]
    exact (topCells_sound hf).seq (codeCells_sound hg)

/-! ### The staging segment -/

/-- The first code segment of CTA programs of the whole launch. -/
def stageCode (c : Bool) : List Stmt :=
  match (WholeLaunch.body c 2).nodes with
  | .code ss :: _ => ss
  | _ => []

private theorem stageCode_eq (c : Bool) : stageCode c = code c := rfl

/-- `n` consecutive cells of a region from `base`. -/
def rowCells (r : String) (base n : Nat) : List BlockCell := (List.range n).map fun k => (⟨r⟩, base + k)

/-- The `src` offset of the copied rows, in the IR's own arithmetic (as in `dataIR`). -/
def srcBase (c : Bool) (q : Route 2) (bank mst : Nat) : Nat :=
  if c then 0 + ((bank:Int)*2*4*128 + ((q.2.val*4*128 : Nat) : Int)).toNat + 0 else mst*128

/-- The cells the staging segment reads: the cumsum words of the CTA, the return offset
(combine) and the copied `send` rows. -/
def stageReads (c : Bool) (q : Route 2) (mst rows : Nat) : List BlockCell :=
  [(⟨"sum"⟩, q.2.val), (⟨"sum"⟩, q.2.val + 1)] ++
  (if c then [(⟨"recv"⟩, q.2.val)] else [(⟨"sum"⟩, q.2.val), (⟨"sum"⟩, q.2.val + 1)]) ++
  rowCells "send" (mst*128) (rows*128)

/-- The cells the staging segment writes: the two `splits_src` words (dispatch) and the
`src` rows. -/
def stageWrites (c : Bool) (q : Route 2) (bank mst rows : Nat) : List BlockCell :=
  (if c then [] else [(⟨"splits_src"⟩, q.2.val*2), (⟨"splits_src"⟩, q.2.val*2 + 1)]) ++
  rowCells "src" (srcBase c q bank mst) (rows*128)

/-! The per-case kernel comparisons are separate declarations, so that the kernel's caches
stay per case. -/

private theorem cells_f_0_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨0, by decide⟩) bank count 0 rows recv b) =
      some (stageReads Bool.false (r, ⟨0, by decide⟩) 0 rows, stageWrites Bool.false (r, ⟨0, by decide⟩) bank 0 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_0_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨0, by decide⟩) bank count 1 rows recv b) =
      some (stageReads Bool.false (r, ⟨0, by decide⟩) 1 rows, stageWrites Bool.false (r, ⟨0, by decide⟩) bank 1 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨0, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.false (r, ⟨0, by decide⟩) 2 rows, stageWrites Bool.false (r, ⟨0, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_0_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨0, by decide⟩) bank count 3 rows recv b) =
      some (stageReads Bool.false (r, ⟨0, by decide⟩) 3 rows, stageWrites Bool.false (r, ⟨0, by decide⟩) bank 3 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_0_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨0, by decide⟩) bank count 4 rows recv b) =
      some (stageReads Bool.false (r, ⟨0, by decide⟩) 4 rows, stageWrites Bool.false (r, ⟨0, by decide⟩) bank 4 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_1_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨1, by decide⟩) bank count 0 rows recv b) =
      some (stageReads Bool.false (r, ⟨1, by decide⟩) 0 rows, stageWrites Bool.false (r, ⟨1, by decide⟩) bank 0 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_1_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨1, by decide⟩) bank count 1 rows recv b) =
      some (stageReads Bool.false (r, ⟨1, by decide⟩) 1 rows, stageWrites Bool.false (r, ⟨1, by decide⟩) bank 1 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_1_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨1, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.false (r, ⟨1, by decide⟩) 2 rows, stageWrites Bool.false (r, ⟨1, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_1_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨1, by decide⟩) bank count 3 rows recv b) =
      some (stageReads Bool.false (r, ⟨1, by decide⟩) 3 rows, stageWrites Bool.false (r, ⟨1, by decide⟩) bank 3 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_1_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨1, by decide⟩) bank count 4 rows recv b) =
      some (stageReads Bool.false (r, ⟨1, by decide⟩) 4 rows, stageWrites Bool.false (r, ⟨1, by decide⟩) bank 4 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_0_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 0 rows recv b) =
      some (stageReads Bool.true (r, ⟨0, by decide⟩) 0 rows, stageWrites Bool.true (r, ⟨0, by decide⟩) bank 0 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_0_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 1 rows recv b) =
      some (stageReads Bool.true (r, ⟨0, by decide⟩) 1 rows, stageWrites Bool.true (r, ⟨0, by decide⟩) bank 1 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.true (r, ⟨0, by decide⟩) 2 rows, stageWrites Bool.true (r, ⟨0, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_0_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 3 rows recv b) =
      some (stageReads Bool.true (r, ⟨0, by decide⟩) 3 rows, stageWrites Bool.true (r, ⟨0, by decide⟩) bank 3 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_0_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 4 rows recv b) =
      some (stageReads Bool.true (r, ⟨0, by decide⟩) 4 rows, stageWrites Bool.true (r, ⟨0, by decide⟩) bank 4 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_1_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨1, by decide⟩) bank count 0 rows recv b) =
      some (stageReads Bool.true (r, ⟨1, by decide⟩) 0 rows, stageWrites Bool.true (r, ⟨1, by decide⟩) bank 0 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_1_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨1, by decide⟩) bank count 1 rows recv b) =
      some (stageReads Bool.true (r, ⟨1, by decide⟩) 1 rows, stageWrites Bool.true (r, ⟨1, by decide⟩) bank 1 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_1_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨1, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.true (r, ⟨1, by decide⟩) 2 rows, stageWrites Bool.true (r, ⟨1, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_1_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨1, by decide⟩) bank count 3 rows recv b) =
      some (stageReads Bool.true (r, ⟨1, by decide⟩) 3 rows, stageWrites Bool.true (r, ⟨1, by decide⟩) bank 3 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_1_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨1, by decide⟩) bank count 4 rows recv b) =
      some (stageReads Bool.true (r, ⟨1, by decide⟩) 4 rows, stageWrites Bool.true (r, ⟨1, by decide⟩) bank 4 rows) := by
  interval_cases rows <;> kernel_rfl

/-- The finite footprint of the staging segment, kernel-compared per case. -/
theorem stage_cells (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    codeCells (stageCode c) (entry c q bank count mst rows recv b) =
      some (stageReads c q mst rows, stageWrites c q bank mst rows) := by
  obtain ⟨r, ⟨p, hp⟩⟩ := q
  interval_cases p <;> interval_cases mst <;> cases c
  · exact cells_f_0_0 r bank count rows recv b hr
  · exact cells_t_0_0 r bank count rows recv b hr
  · exact cells_f_0_1 r bank count rows recv b hr
  · exact cells_t_0_1 r bank count rows recv b hr
  · exact cells_f_0_2 r bank count rows recv b hr
  · exact cells_t_0_2 r bank count rows recv b hr
  · exact cells_f_0_3 r bank count rows recv b hr
  · exact cells_t_0_3 r bank count rows recv b hr
  · exact cells_f_0_4 r bank count rows recv b hr
  · exact cells_t_0_4 r bank count rows recv b hr
  · exact cells_f_1_0 r bank count rows recv b hr
  · exact cells_t_1_0 r bank count rows recv b hr
  · exact cells_f_1_1 r bank count rows recv b hr
  · exact cells_t_1_1 r bank count rows recv b hr
  · exact cells_f_1_2 r bank count rows recv b hr
  · exact cells_t_1_2 r bank count rows recv b hr
  · exact cells_f_1_3 r bank count rows recv b hr
  · exact cells_t_1_3 r bank count rows recv b hr
  · exact cells_f_1_4 r bank count rows recv b hr
  · exact cells_t_1_4 r bank count rows recv b hr

/-- **Staging footprint.** The signed footprint of the staging segment reads only
`stageReads` and writes only `stageWrites`. -/
theorem stage_foot (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    (stmtsFoot (stageCode c) (entry c q bank count mst rows recv b)).1 ⊆ {x | x ∈ stageReads c q mst rows} ∧
    (stmtsFoot (stageCode c) (entry c q bank count mst rows recv b)).2 ⊆
      {x | x ∈ stageWrites c q bank mst rows} :=
  codeCells_sound (stage_cells c q bank count mst rows recv b hm hr)

/-- **Staging frame.** The staging segment leaves every cell outside `stageWrites`
unchanged. -/
theorem stage_frame {c : Bool} {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4) (ok : stepStmts (stageCode c) (entry c q bank count mst rows recv b) = some s)
    (x : BlockCell) (out : x ∉ stageWrites c q bank mst rows) :
    s.mem x.1 x.2 = (entry c q bank count mst rows recv b).mem x.1 x.2 := by
  have sim := (stmtsFoot_congr (stageCode c) _ _ _
    (BlockState.AgreeOn.refl _ (entry c q bank count mst rows recv b)) (subset_refl _)).2
  rw [ok] at sim
  cases sim with
  | some h => exact h.2.1 x (fun hx => out ((stage_foot c q bank count mst rows recv b hm hr).2 hx))

/-- The dispatch staging's header words and copied rows, as the run computes them. -/
private def dispRun (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState) :=
  (flatRun atMostOne (code Bool.false) (entry Bool.false q bank count mst rows recv b)).map (fun s =>
    ((s.mem ⟨"splits_src"⟩ (q.2.val*2), s.mem ⟨"splits_src"⟩ (q.2.val*2 + 1)),
      (List.range (rows*128)).map (fun k => s.mem ⟨"src"⟩ (mst*128 + k))))

/-- The dispatch staging's header words and copied rows, as specified. -/
private def dispSpec (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState) :
    Option ((MemCell × MemCell) × List MemCell) :=
  some ((stored .int (rows:Int), stored .int (mst:Int)),
    (List.range (rows*128)).map (fun k => stored .bf16
      ((entry Bool.false q bank count mst rows recv b).readMemValue .bf16 ⟨"send"⟩ (mst*128 + k))))

private theorem disp_0_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨0, by decide⟩) bank count 0 rows recv b = dispSpec (r, ⟨0, by decide⟩) bank count 0 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_0_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨0, by decide⟩) bank count 1 rows recv b = dispSpec (r, ⟨0, by decide⟩) bank count 1 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨0, by decide⟩) bank count 2 rows recv b = dispSpec (r, ⟨0, by decide⟩) bank count 2 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_0_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨0, by decide⟩) bank count 3 rows recv b = dispSpec (r, ⟨0, by decide⟩) bank count 3 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_0_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨0, by decide⟩) bank count 4 rows recv b = dispSpec (r, ⟨0, by decide⟩) bank count 4 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_1_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨1, by decide⟩) bank count 0 rows recv b = dispSpec (r, ⟨1, by decide⟩) bank count 0 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_1_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨1, by decide⟩) bank count 1 rows recv b = dispSpec (r, ⟨1, by decide⟩) bank count 1 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_1_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨1, by decide⟩) bank count 2 rows recv b = dispSpec (r, ⟨1, by decide⟩) bank count 2 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_1_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨1, by decide⟩) bank count 3 rows recv b = dispSpec (r, ⟨1, by decide⟩) bank count 3 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_1_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨1, by decide⟩) bank count 4 rows recv b = dispSpec (r, ⟨1, by decide⟩) bank count 4 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem disp_run (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    dispRun q bank count mst rows recv b = dispSpec q bank count mst rows recv b := by
  obtain ⟨r, ⟨p, hp⟩⟩ := q
  interval_cases p <;> interval_cases mst
  · exact disp_0_0 r bank count rows recv b hr
  · exact disp_0_1 r bank count rows recv b hr
  · exact disp_0_2 r bank count rows recv b hr
  · exact disp_0_3 r bank count rows recv b hr
  · exact disp_0_4 r bank count rows recv b hr
  · exact disp_1_0 r bank count rows recv b hr
  · exact disp_1_1 r bank count rows recv b hr
  · exact disp_1_2 r bank count rows recv b hr
  · exact disp_1_3 r bank count rows recv b hr
  · exact disp_1_4 r bank count rows recv b hr

/-- **Staged header.** The dispatch staging writes the row count and the start row to the
two `splits_src` words of the CTA. -/
theorem stage_header {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4)
    (ok : stepStmts (stageCode Bool.false) (entry Bool.false q bank count mst rows recv b) = some s) :
    s.mem ⟨"splits_src"⟩ (q.2.val*2) = stored .int (rows:Int) ∧
    s.mem ⟨"splits_src"⟩ (q.2.val*2 + 1) = stored .int (mst:Int) := by
  have h := disp_run q bank count mst rows recv b hm hr
  unfold dispRun dispSpec at h
  rw [flatRun_eq atMostOne_eq, ← stageCode_eq, ok] at h
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
  exact h.1

/-- **Staged rows.** The dispatch staging copies each `send` row cell of the CTA's rows to
the `src` cell at the same offset. -/
theorem stage_rows {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4)
    (ok : stepStmts (stageCode Bool.false) (entry Bool.false q bank count mst rows recv b) = some s)
    (k : Nat) (hk : k < rows*128) :
    s.mem ⟨"src"⟩ (mst*128 + k) = stored .bf16
      ((entry Bool.false q bank count mst rows recv b).readMemValue .bf16 ⟨"send"⟩ (mst*128 + k)) := by
  have h := disp_run q bank count mst rows recv b hm hr
  unfold dispRun dispSpec at h
  rw [flatRun_eq atMostOne_eq, ← stageCode_eq, ok] at h
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
  have := congrArg (fun l => l[k]?) h.2
  simpa [List.getElem?_map, List.getElem?_range hk] using this

/-! ### The combine copy as a store fold -/

/-- Offset of a lane of the 16 × 128 copy tile within the copied rows. -/
def laneOff (i : TileIndex [16, 128]) : Nat := i.1.val * 128 + i.2.1.val

/-- The masked copy store as a fold over the tile's lanes: each lane of the first `rows`
rows writes the `send` cell at its offset after `mst` rows to the `src` cell at its offset
after `base`. -/
def copyFold (base mst rows : Nat) (e : BlockState) : BlockState :=
  (TileShape.allIndices [16, 128]).foldl (fun t i => if decide (i.1.val < rows) then
    t.writeMemTyped .bf16 ⟨"src"⟩ (base + laneOff i)
      (e.readMemValue .bf16 ⟨"send"⟩ (mst*128 + laneOff i)) else t) e

/-- Distinct lanes of the copy tile have distinct offsets, so `fold_hit` gives each copied
cell its lane's value, whatever the base. -/
theorem copyFold_hit (base mst rows : Nat) (e : BlockState) (k : Nat) (hk : k < rows*128) (hr : rows ≤ 16) :
    (copyFold base mst rows e).mem ⟨"src"⟩ (base + k) =
      stored .bf16 (e.readMemValue .bf16 ⟨"send"⟩ (mst*128 + k)) := by
  let i : TileIndex [16, 128] := (⟨k/128, by omega⟩, ⟨k%128, Nat.mod_lt _ (by decide)⟩, PUnit.unit)
  have off : laneOff i = k := by simp only [laneOff, i]; omega
  have apart : ∀ j ∈ TileShape.allIndices [16, 128], decide (j.1.val < rows) = Bool.true →
      ((⟨"src"⟩, base + laneOff j) : RegionName × Nat) = (⟨"src"⟩, base + laneOff i) → j = i := by
    intro j _ _ h
    simp only [Prod.mk.injEq, Nat.add_left_cancel_iff, true_and] at h
    obtain ⟨⟨a, ha⟩, ⟨⟨c, hc⟩, ⟨⟩⟩⟩ := j
    rw [off] at h
    simp only [laneOff] at h
    have ea : a = k/128 := by omega
    have ec : c = k%128 := by omega
    subst ea ec; rfl
  have h := fold_hit (TileShape.allIndices [16, 128]) e (fun i => decide (i.1.val < rows)) .bf16
    (fun i => (⟨"src"⟩, base + laneOff i)) (fun i => e.readMemValue .bf16 ⟨"send"⟩ (mst*128 + laneOff i)) i
    (TileShape.mem_allIndices _ i) (by simp only [decide_eq_true_eq, i]; omega) apart
  simp only [off] at h
  exact h


/-- The staging hypotheses hold: the segment runs at every case (`stage_exists`), e.g. here. -/
example : ∃ s, stepStmts (stageCode Bool.false) (entry Bool.false ((0 : Fin 2), (1 : Fin 2)) 0 0 2 3 0 default) = some s := by
  have h := stage_exists Bool.false ((0 : Fin 2), (1 : Fin 2)) 0 0 2 3 0 default (by decide) (by decide)
  rw [flatRun_eq atMostOne_eq] at h
  exact Option.isSome_iff_exists.mp h

end

#axiomsClean codeCells_sound
#axiomsClean stage_cells
#axiomsClean stage_foot
#axiomsClean stage_frame
#axiomsClean stage_header
#axiomsClean stage_rows
#axiomsClean copyFold_hit
#print_trust_assumptions stage_frame

end VeriTile.Bench.T04.WholeStage
