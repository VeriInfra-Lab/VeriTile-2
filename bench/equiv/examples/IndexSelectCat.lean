import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.index_select_cat.Kernels

/-! UNSIGNED (#2686). Gather FP32 rows into contiguous output. Repeated nonnegative indices are allowed. The
source reads are total in the model. The host must ensure each requested row exists. -/
namespace VeriTile.Bench.Repairs.IndexSelectCat
open VeriTile.Triton NanoGPT.Embedding
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim (shape := [n]) (1 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private theorem row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim (shape := [n]) (0 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.2.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

def span (p : Layout) (r c : Nat) : WriteFootprint := fun a =>
  a.1 = p.output ∧ ∃ i : Fin p.BI, ∃ j : Fin p.BC,
    r * p.BI + i.val < p.rows ∧ c * p.BC + j.val < p.cols ∧
    a.2 = (r * p.BI + i.val) * p.cols + (c * p.BC + j.val)

def Reads (p : Layout) (s F : BlockState) (ids : Nat → Nat) (r c : Nat) : Prop :=
  (∀ i : Fin p.BI, ∀ j : Fin p.BC, r * p.BI + i.val < p.rows → c * p.BC + j.val < p.cols →
    F.mem p.output ((r * p.BI + i.val) * p.cols + (c * p.BC + j.val)) =
      MemCell.real (s.readMem p.source (ids (r * p.BI + i.val) * p.cols + (c * p.BC + j.val)))) ∧
  ∀ b o, ¬span p r c (b,o) → F.mem b o = s.mem b o

private theorem step (p : Layout) (s : BlockState) (ids : Nat → Nat)
    (sr : p.rowStride = p.cols) (sc : p.colStride = 1)
    (table : ∀ n, n < p.rows → s.readMemValue .int p.index n = (ids n : ℤ)) :
    ∃ F, exec (sourceKernel p).toAlgKernel s = some F ∧ Reads p s F ids (s.pids 0) (s.pids 1) := by
  let x (k : TileIndex [p.BI,p.BC]) := s.pids 0 * p.BI + k.1.val
  let y (k : TileIndex [p.BI,p.BC]) := s.pids 1 * p.BC + k.2.1.val
  let P (k : TileIndex [p.BI,p.BC]) := x k < p.rows ∧ y k < p.cols
  let f (k : TileIndex [p.BI,p.BC]) := x k * p.cols + y k
  simp only [sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, sr, sc, -Nat.cast_mul, -Nat.cast_add, ← Int.natCast_mul, ← Int.natCast_add, NumericDType.mul, ComparableDType.lt,
    col, row, Tile.ptrAdd, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
  constructor
  · intro i j hi hj
    let k : TileIndex [p.BI,p.BC] := (i,j,())
    have unique : ∀ t ∈ TileShape.allIndices [p.BI,p.BC], P t → f t = f k → t = k := by
      intro t _ ht he
      obtain ⟨a,b⟩ := row_eq ht.2 hj he
      exact Prod.ext (Fin.ext (Nat.add_left_cancel a)) (Prod.ext (Fin.ext (Nat.add_left_cancel b)) rfl)
    erw [foldl_store_hit _ P p.output f _ k (TileShape.mem_allIndices _ _) ⟨hi,hj⟩
      (TileShape.allIndices_nodup _) unique]
    simp [k, hi, hj, table _ hi, -Nat.cast_mul, -Nat.cast_add, ← Int.natCast_mul, ← Int.natCast_add]
  · intro b o hn
    erw [foldl_store_preserve _ P p.output f _ b o ?_]
    · rfl
    · exact fun k _ hk he => hn ⟨he.1,k.1,k.2.1,hk.1,hk.2,he.2⟩

abbrev grid (x y : Nat) : Grid := ⟨[x,y]⟩

private def atBlock {x y : Nat} (r : Fin x) (c : Fin y) : GridIndex (grid x y) :=
  fun i => ⟨if i.val = 0 then r.val else c.val, by
    change Fin 2 at i
    fin_cases i
    · exact r.isLt
    · exact c.isLt⟩

private theorem owners {x y : Nat} {p : Layout} {u v : GridIndex (grid x y)} {a : RegionName × Nat}
    (hu : span p (u (0 : Fin 2)) (u (1 : Fin 2)) a) (hv : span p (v (0 : Fin 2)) (v (1 : Fin 2)) a) : u = v := by
  obtain ⟨-,i,j,-,hj,h⟩ := hu
  obtain ⟨-,k,l,-,hl,h'⟩ := hv
  obtain ⟨r,c⟩ := row_eq hj hl (h.symm.trans h')
  funext t
  change Fin 2 at t
  fin_cases t
  · exact Fin.ext (row_eq i.isLt k.isLt r).1
  · exact Fin.ext (row_eq j.isLt l.isLt c).1

/-- The contiguous host layout. Any covering rectangular grid works. Index
entries are nonnegative and repeatable. Source reads use total memory. -/
theorem selected_rows (p : Layout) (s : BlockState) (ids : Nat → Nat) (x y : Nat)
    (sr : p.rowStride = p.cols) (sc : p.colStride = 1)
    (table : ∀ n, n < p.rows → s.readMemValue .int p.index n = (ids n : ℤ))
    (bi : 0 < p.BI) (bc : 0 < p.BC)
    (rows : p.rows ≤ x * p.BI) (cols : p.cols ≤ y * p.BC) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary (sourceKernel p).toAlgKernel (grid x y) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary (sourceKernel p).toAlgKernel (grid x y) s F →
      (∀ i : Fin p.rows, ∀ j : Fin p.cols,
        F.mem p.output (i.val * p.cols + j.val) =
          MemCell.real (s.readMem p.source (ids i * p.cols + j.val))) ∧
      ∀ b o, (b ≠ p.output ∨ p.rows * p.cols ≤ o) → F.mem b o = s.mem b o := by
  have one (k : GridIndex (grid x y)) :
      ∃ f, exec (sourceKernel p).toAlgKernel (s.withGridIndex k) = some f ∧
        Reads p s f ids (k (0 : Fin 2)) (k (1 : Fin 2)) :=
    step p (s.withGridIndex k) ids sr sc table
  let frames : Kernel.GridFrames (sourceKernel p).toAlgKernel (grid x y) s := fun i =>
    { final := (one i).choose
      writes := span p (i (0 : Fin 2)) (i (1 : Fin 2))
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun b o hn => ((one i).choose_spec.2.2 b o hn).symm }
  have disj : Kernel.GridWritesDisjoint frames := fun _ _ h _ hi hj => h (owners hi hj)
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have seen (i : GridIndex (grid x y)) (b : RegionName) (o : Nat)
      (hit : (launch.frames i).writes (b,o)) :
      F.mem b o = (one i).choose.mem b o :=
    (launch.observeOrdinaryCell i b o hit).trans
      (congrArg (fun t : BlockState => t.mem b o)
        (Option.some.inj ((launch.frames i).h_exec.symm.trans (one i).choose_spec.1)))
  constructor
  · intro r c
    let i : Fin p.BI := ⟨r.val % p.BI, Nat.mod_lt _ bi⟩
    let j : Fin p.BC := ⟨c.val % p.BC, Nat.mod_lt _ bc⟩
    let k := atBlock (x := x) (y := y)
      ⟨r.val / p.BI, (Nat.div_lt_iff_lt_mul bi).mpr (r.isLt.trans_le rows)⟩
      ⟨c.val / p.BC, (Nat.div_lt_iff_lt_mul bc).mpr (c.isLt.trans_le cols)⟩
    have er : (k (0 : Fin 2)).val * p.BI + i.val = r.val := Nat.div_add_mod' r.val p.BI
    have ec : (k (1 : Fin 2)).val * p.BC + j.val = c.val := Nat.div_add_mod' c.val p.BC
    have read := (one k).choose_spec.2.1 i j (er.symm ▸ r.isLt) (ec.symm ▸ c.isLt)
    rw [er, ec] at read
    let o := r.val * p.cols + c.val
    by_cases hw : (launch.frames k).writes (p.output,o)
    · exact (seen k _ _ hw).trans read
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes k (launch.frames k) _ _ hw
    have same := Option.some.inj ((launch.frames k).h_exec.symm.trans (one k).choose_spec.1)
    rw [same] at init
    refine Eq.trans ?_ (init.symm.trans read)
    by_cases hs : Kernel.GridWriteFootprint launch.frames (p.output,o)
    · obtain ⟨g,hg⟩ := hs
      refine (seen g _ _ hg).trans ((one g).choose_spec.2.2 _ _ ?_)
      intro hit
      have mine : span p (k (0 : Fin 2)) (k (1 : Fin 2)) (p.output,o) :=
        ⟨rfl,i,j,er.symm ▸ r.isLt,ec.symm ▸ c.isLt,by simp [er,ec,o]⟩
      exact hw (owners hit mine ▸ hg)
    · exact launch.observeUnwrittenCell _ _ hs
  · intro b o out
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b,o)
    · obtain ⟨g,hg⟩ := hs
      refine (seen g _ _ hg).trans ((one g).choose_spec.2.2 _ _ ?_)
      rintro ⟨hb,i,j,hr,hc,ho⟩
      rcases out with ne|ge
      · exact ne hb
      · change o = _ at ho
        rw [ho] at ge
        apply Nat.not_lt_of_le ge
        refine Nat.lt_of_lt_of_le ?_ (Nat.mul_le_mul_right p.cols hr)
        rw [Nat.succ_mul]
        exact Nat.add_lt_add_left hc _
    · exact launch.observeUnwrittenCell _ _ hs

#axiomsClean selected_rows
private def cfg : Layout := ⟨"output","source","ids",2,3,3,1,1,2⟩

private noncomputable def fixture : BlockState :=
  { mem := fun b o =>
      if b = cfg.index then MemCell.of .int 1
      else if b = cfg.source then MemCell.real (if o = 5 then 17 else 23)
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Two output rows gather from row 1. The last column occupies a partial tile. -/
example : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (sourceKernel cfg).toAlgKernel (grid 2 2) fixture F) ∧
    F.mem cfg.output 2 = MemCell.real 17 ∧ F.mem cfg.output 5 = MemCell.real 17 ∧
    F.mem cfg.output 3 = MemCell.real 23 ∧ F.mem cfg.output 6 = MemCell.real 99 := by
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := selected_rows cfg fixture (fun _ => 1) 2 2 rfl rfl
    (by intro n _; rfl') (by decide) (by decide) (by decide) (by decide)
  obtain ⟨hit, off⟩ := every F run
  exact ⟨F, ⟨run⟩, hit ⟨0, by decide⟩ ⟨2, by decide⟩, hit ⟨1, by decide⟩ ⟨2, by decide⟩, hit ⟨1, by decide⟩ ⟨0, by decide⟩, off _ 6 (.inr (by decide))⟩

end VeriTile.Bench.Repairs.IndexSelectCat
