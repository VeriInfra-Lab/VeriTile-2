import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.destindex_copy.Kernels
import bench.tritonbench_g.destindex_copy_kv2.Kernels

/-! UNSIGNED (#2686). Destination-index copy, one ordinary grid per launch.
Read FP32 payloads in the real-memory model without arithmetic. The finite row
map is supplied by the host and agrees with the initial int32 table. Memory
reads are total in this model. These statements do not prove allocation sizes,
int32 arithmetic safety, host checks or execution on a device. -/

namespace VeriTile.Bench.Repairs.DestindexCopyKv1
open VeriTile.Triton NanoGPT.Embedding
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType
-- Match the two explicit singleton-axis insertions in the projected quotations.
private theorem col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim (shape := [n]) (1 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private theorem row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim (shape := [n]) (0 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.2.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private abbrev Lanes (c : Config) := TileIndex [block c.heads, block c.dims]

def addr (c : Config) (r h d : Nat) := r * (c.heads * c.dims) + c.dims * h + d

private theorem inj {c : Config} {r s h i d j : Nat}
    (hh : h < c.heads) (hi : i < c.heads) (hd : d < c.dims) (hj : j < c.dims)
    (he : addr c r h d = addr c s i j) : r = s ∧ h = i ∧ d = j := by
  have e : (r * c.heads + h) * c.dims + d = (s * c.heads + i) * c.dims + j := by
    simpa only [addr, Nat.add_mul, Nat.mul_assoc, Nat.mul_comm h c.dims, Nat.mul_comm i c.dims] using he
  obtain ⟨a, b⟩ := row_eq hd hj e
  exact ⟨(row_eq hh hi a).1, (row_eq hh hi a).2, b⟩

def footprint (c : Config) (r : Nat) : WriteFootprint :=
  fun a => a.1 = outputRegion ∧ ∃ h : Fin c.heads, ∃ d : Fin c.dims, a.2 = addr c r h d

def Copied (c : Config) (s F : BlockState) (r : Nat) : Prop :=
  (∀ h : Fin c.heads, ∀ d : Fin c.dims, F.mem outputRegion (addr c r h d) =
    MemCell.real (s.readMem inputRegion (addr c (s.pids 0) h d))) ∧
  ∀ b o, ¬footprint c r (b,o) → F.mem b o = s.mem b o

private theorem toAddr (r H D h d : Nat) :
    ((r : ℤ) * (H * (D : ℤ)) + (D : ℤ) * h + d).toNat = r * (H * D) + D * h + d := by
  simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]

private theorem exec_copy (c : Config) (s : BlockState) (r : Nat)
    (hid : s.readMemValue .int metadataRegion.cast (s.pids 0) = (r : ℤ))
    (hH : c.heads ≤ block c.heads) (hD : c.dims ≤ block c.dims) :
    ∃ F, exec (kernel (layout c)).toAlgKernel s = some F ∧ Copied c s F r := by
  simp only [kernel, layout, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    col, row, Tile.ptrAdd, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta, hid, toAddr]
  constructor
  · intro h d
    let i : Lanes c := (⟨h, lt_of_lt_of_le h.isLt hH⟩, ⟨d, lt_of_lt_of_le d.isLt hD⟩, ())
    erw [foldl_store_hit _ (fun j : Lanes c => j.1.val < c.heads ∧ j.2.1.val < c.dims)
      outputRegion (fun j => addr c r j.1 j.2.1) _ i (TileShape.mem_allIndices _ _)
      ⟨h.isLt, d.isLt⟩ (TileShape.allIndices_nodup _) ?_]
    · simp [i, h.isLt, d.isLt, addr]
    · intro j _ hj he
      obtain ⟨-, ha, hb⟩ := inj hj.1 h.isLt hj.2 d.isLt he
      exact Prod.ext (Fin.ext ha) (Prod.ext (Fin.ext hb) rfl)
  · intro b o hn
    erw [foldl_store_preserve _ (fun j : Lanes c => j.1.val < c.heads ∧ j.2.1.val < c.dims)
      outputRegion (fun j => addr c r j.1 j.2.1) _ b o ?_]
    · rfl
    · exact fun j _ hj he => hn ⟨he.1, ⟨_, hj.1⟩, ⟨_, hj.2⟩, he.2⟩

/-- Existence, readback of every active store, and preservation outside the image. -/
def Result (c : Config) (dst : Fin c.count → Fin c.rows) (k : ComputeKernel) (s : BlockState) : Prop :=
  (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid c.count) s F)) ∧
  ∀ F, Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid c.count) s F →
    (∀ i : Fin c.count, ∀ h : Fin c.heads, ∀ d : Fin c.dims,
     F.mem outputRegion (addr c (dst i) h d) =
       MemCell.real (s.readMem inputRegion (addr c i h d))) ∧
    ∀ b o, (∀ i, ¬footprint c (dst i) (b,o)) → F.mem b o = s.mem b o

private theorem grid (c : Config) (dst : Fin c.count → Fin c.rows)
    (distinct : Function.Injective dst) (k : ComputeKernel) (s : BlockState)
    (one : ∀ i : GridIndex (tokenGrid c.count),
      ∃ F, exec k.toAlgKernel (s.withGridIndex i) = some F ∧
      Copied c (s.withGridIndex i) F (dst (tokenOf i))) :
    Result c dst k s := by
  let frames : Kernel.GridFrames k.toAlgKernel (tokenGrid c.count) s := fun i =>
    { final := (one i).choose
      writes := footprint c (dst (tokenOf i))
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun b o hn => ((one i).choose_spec.2.2 b o hn).symm }
  have unique : ∀ (i j : Fin c.count) a, footprint c (dst i) a →
      footprint c (dst j) a → i = j := by
    rintro i j a ⟨-, h, d, hh⟩ ⟨-, h', d', hh'⟩
    exact distinct (Fin.ext (inj h.isLt h'.isLt d.isLt d'.isLt (hh.symm.trans hh')).1)
  have disj : Kernel.GridWritesDisjoint frames :=
    fun _ _ h a hi hj => h (tokenOf_inj (unique _ _ a hi hj))
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have atFrame (i : GridIndex (tokenGrid c.count)) :
      Copied c (s.withGridIndex i) (launch.frames i).final (dst (tokenOf i)) := by
    obtain ⟨f, hf, h⟩ := one i
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans hf)]
    exact h
  constructor
  · intro n h d
    let i := (gridEquiv c.count).symm n
    have ti : tokenOf i = n := (gridEquiv c.count).apply_symm_apply n
    let o := addr c (dst n) h d
    have hit := (atFrame i).1 h d
    simp only [withGridIndex_pids_zero, withGridIndex_readMem, ti] at hit
    rw [← hit]
    by_cases hw : (launch.frames i).writes (outputRegion, o)
    · exact launch.observeOrdinaryCell i _ _ hw
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    by_cases hs : Kernel.GridWriteFootprint launch.frames (outputRegion, o)
    · obtain ⟨j, hj⟩ := hs
      rw [launch.observeOrdinaryCell j _ _ hj, (atFrame j).2 _ _ ?_, init]
      · rfl
      · intro hj'
        have ht := unique (tokenOf j) n _ hj' ⟨rfl, h, d, rfl⟩
        exact hw (tokenOf_inj (ht.trans ti.symm) ▸ hj)
    · exact (launch.observeUnwrittenCell _ _ hs).trans init.symm
  · intro b o hn
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨j, hj⟩ := hs
      exact (launch.observeOrdinaryCell j _ _ hj).trans ((atFrame j).2 b o (hn _))
    · exact launch.observeUnwrittenCell _ _ hs

private theorem exec_copy₂ (c : Config) (s : BlockState) (r : Nat)
    (hid : s.readMemValue .int metadataRegion.cast (s.pids 0) = (r : ℤ))
    (hH : c.heads ≤ block c.heads) (hD : block c.dims = c.dims) :
    ∃ F, exec (DestindexCopyKv2.kernel (layout c)).toAlgKernel s = some F ∧ Copied c s F r := by
  simp only [DestindexCopyKv2.kernel, layout, DestindexCopyKv2.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    col, row, Tile.remap, Tile.ptrAdd, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta, hid, toAddr]
  constructor
  · intro h d
    let i : Lanes c := (⟨h, lt_of_lt_of_le h.isLt hH⟩, ⟨d, by rw [hD]; exact d.isLt⟩, ())
    erw [foldl_store_hit _ (fun j : Lanes c => j.1.val < c.heads)
      outputRegion (fun j => addr c r j.1 j.2.1) _ i (TileShape.mem_allIndices _ _)
      h.isLt (TileShape.allIndices_nodup _) ?_]
    · simp [i, h.isLt, addr]
    · intro j _ hj he
      obtain ⟨-, ha, hb⟩ := inj hj h.isLt (lt_of_lt_of_eq j.2.1.isLt hD) d.isLt he
      exact Prod.ext (Fin.ext ha) (Prod.ext (Fin.ext hb) rfl)
  · intro b o hn
    erw [foldl_store_preserve _ (fun j : Lanes c => j.1.val < c.heads)
      outputRegion (fun j => addr c r j.1 j.2.1) _ b o ?_]
    · rfl
    · exact fun j _ hj he => hn ⟨he.1, ⟨_,hj⟩, ⟨_, lt_of_lt_of_eq j.2.1.isLt hD⟩, he.2⟩

/-- A successful algorithm projection and exact final memory on every ordinary
grid launch. Existence rules out a vacuous result on impossible launches. -/
def Correct (c : Config) (k : ComputeKernel) : Prop :=
  k.toAlgorithm? = .ok k.toAlgKernel ∧
  ∀ (dst : Fin c.count → Fin c.rows), Function.Injective dst → ∀ s : BlockState,
    (∀ i : Fin c.count, s.readMemValue .int metadataRegion.cast i = ((dst i).val : ℤ)) →
    Result c dst k s

/-- UNSIGNED. One contiguous FP32 tile per input row. Heads and dimensions are
independently masked. The destination table is in range and injective. -/
theorem kv1_correct (c : Config) : Correct c (kernel (layout c)) := by
  refine ⟨rfl, fun dst distinct s ids => grid c dst distinct _ s ?_⟩
  intro i
  apply exec_copy _ _ _ _ (Nat.le_pow_clog (by decide : 1 < 2) _) (Nat.le_pow_clog (by decide : 1 < 2) _)
  rw [withGridIndex_pids_zero, withGridIndex_readMemValue, ids]

/-- UNSIGNED. The same source body runs once per side of the two-buffer host
wrapper. The result is per call, with its own shape and input memory. -/
theorem copy_heads_correct (c : Config) : Correct c (DestindexCopy.kernel (layout c)) :=
  kv1_correct c

/-- UNSIGNED. KV2 masks only the heads. The repaired host requires the feature
width to equal the unmasked block width on every nonempty launch. -/
theorem kv2_correct (c : Config) (width : block c.dims = c.dims) :
    Correct c (DestindexCopyKv2.kernel (layout c)) := by
  refine ⟨rfl, fun dst distinct s ids => grid c dst distinct _ s ?_⟩
  intro i
  apply exec_copy₂ _ _ _ _ (Nat.le_pow_clog (by decide : 1 < 2) _) width
  rw [withGridIndex_pids_zero, withGridIndex_readMemValue, ids]

#axiomsClean kv1_correct
#axiomsClean copy_heads_correct
#axiomsClean kv2_correct

namespace Witness

private abbrev cfg : Config := ⟨2, 2, 3, 3, 2⟩
private def swap (i : Fin cfg.count) : Fin cfg.rows :=
  if i.val = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩

private noncomputable def initial : BlockState :=
  { mem := fun b o =>
      if b = metadataRegion.cast then MemCell.of .int (if o = 0 then 1 else 0)
      else if b = inputRegion then MemCell.real (if o = 5 then 17 else 23)
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Two rows swap places. Head 2 is live, padded head 3 cannot write the
first cell of the next row, and row 2 retains its sentinel. -/
private theorem swap_cells {k : ComputeKernel} (ok : Correct cfg k) :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid 2) initial F) ∧
      F.mem outputRegion 11 = MemCell.real 17 ∧
      F.mem outputRegion 5 = MemCell.real 23 ∧
      F.mem outputRegion 12 = MemCell.real 99 := by
  have distinct : Function.Injective swap := by
    intro i j
    change Fin 2 at i j
    fin_cases i <;> fin_cases j <;> decide
  have ids : ∀ i : Fin cfg.count,
      initial.readMemValue .int metadataRegion.cast i = ((swap i).val : ℤ) := by
    intro i
    change Fin 2 at i
    fin_cases i <;> rfl
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := ok.2 swap distinct initial ids
  obtain ⟨hit, off⟩ := every F run
  refine ⟨F, ⟨run⟩, hit 0 2 1, hit 1 2 1, off _ _ ?_⟩
  unfold footprint
  decide

example := swap_cells (kv1_correct cfg)
example := swap_cells (copy_heads_correct cfg)
example := swap_cells (kv2_correct cfg (by decide))

end Witness

end VeriTile.Bench.Repairs.DestindexCopyKv1
