import bench.equiv.layernorm_fusion.Exec

/-! # Access certificates for both complete LayerNorm sources

The input regions overapproximate all reads, including the scalar loads in
the online loop. Only the current row's active output cells can be written.
-/

namespace VeriTile.Bench.Equiv.LayerNormFusion
open VeriTile Triton VeriTile.Equiv VeriTile.Examples VeriTile.Dist
open VeriTile.Bench.Examples LayerNorm FusedLayerNorm.Kernels FusedLayerNormCorrect
noncomputable section

open private native_two_algorithm native_fused_algorithm nativeTwoStatements
  nativeFusedStatements nativeStore layernorm_welford_loop
  from bench.examples.FusedLayerNorm.Proofs.LegacyRealEquiv

private def ExactInput (R : RoundingModel) : KernelSite → Prop
  | .expr e => ∀ t, evalOpR R e t = evalOp e t
  | .stmt _ => False

/-- All concrete addresses are either a register, an arange, or
`pid * stride + i`. None can contain a rounded operand. -/
private def addressForm : KernelSite → Bool
  | .expr (.ref ..) | .expr (.arange _) => Bool.true
  | .expr (.add .nat .nil (.mul .nat .nil (.ref ..) (.constNat _)) (.ref ..)) => Bool.true
  | _ => Bool.false

private theorem address_exact (R : RoundingModel) {k : KernelSite}
    (h : addressForm k) : ExactInput R k := by
  unfold addressForm at h
  split at h <;> simp_all [ExactInput, evalOpR.eq_def, evalOp.eq_def]

/-- Depth zero rejects, so the bound cannot skip a nested operand. -/
private def check : Nat → KernelSite → Bool
  | 0, _ => Bool.false
  | d + 1, k => k.footprintInputs.all addressForm && k.children.all (check d)

private theorem checked_inputs (R : RoundingModel) {b : List Stmt}
    (ok : b.all (fun st => check 12 (.stmt st)))
    {ty sh} (e : Op ty sh) (h : KernelSite.FootprintInput b (.expr e)) :
    ∀ t, evalOpR R e t = evalOp e t := by
  obtain ⟨k, inBody, hx⟩ := h
  have hd : ∃ d, check d k := by
    clear hx
    induction inBody with
    | root mem => exact ⟨12, List.all_eq_true.mp ok _ mem⟩
    | child _ mem ih =>
      obtain ⟨_ | d, a⟩ := ih
      · contradiction
      rw [check, Bool.and_eq_true] at a
      exact ⟨d, List.all_eq_true.mp a.2 _ mem⟩
  obtain ⟨_ | d, a⟩ := hd
  · contradiction
  rw [check, Bool.and_eq_true] at a
  exact address_exact R (List.all_eq_true.mp a.1 _ hx)

set_option maxHeartbeats 900000 in
private theorem checked (online : Bool) (N stride : Nat) (ε : ℝ) :
    (algorithm online N stride ε).body.all (fun st => check 12 (.stmt st)) := by
  cases online <;> rfl

def inputs : Set BlockCell := { c | c.1 ≠ ("y" : RegionName) }

def writes {M : Nat} (N stride : Nat) (i : GridIndex (rows M)) : Set BlockCell :=
  {c | ∃ j : Fin N, c = (("y" : RegionName), i.toPids 0 * stride + j.val)}

private theorem read_covered {d : TileDType} {sh : TileShape} {r : RegionName} {off : Op .nat sh}
    {s : BlockState} {p : TileIndex sh → Prop} (h : r ≠ ("y" : RegionName)) :
    accessCells (@MemAccess.region d sh r off) s p ⊆ inputs := by
  rintro _ ⟨_, _, _, _, rfl⟩
  exact h

private theorem list_covered (R : RoundingModel) (l : List Stmt)
    (h : ∀ st ∈ l, ∀ t, (RoundedFootprint.stmtFoot R st t).1 ⊆ inputs ∧
        (RoundedFootprint.stmtFoot R st t).2 = ∅) (s : BlockState) :
    (RoundedFootprint.stmtsFoot R l s).1 ⊆ inputs ∧
      (RoundedFootprint.stmtsFoot R l s).2 = ∅ := by
  induction l generalizing s with
  | nil => simp [RoundedFootprint.stmtsFoot]
  | cons a l ih =>
    have x := h a List.mem_cons_self s
    rw [RoundedFootprint.stmtsFoot]
    split
    next t _ =>
      have y := ih (fun b hb => h b (by simp [hb])) t
      exact ⟨Set.union_subset x.1 y.1, by simp [Foot.seq, x.2, y.2]⟩
    next => simpa [Foot.seq] using x

private theorem loop_foot (N stride : Nat) (R : RoundingModel) (cur : Nat) (s : BlockState) :
    let f := RoundedFootprint.rangeFoot R "i" cur N 1 (onlineWelfordLoopBody "x" stride) s
    f.1 ⊆ inputs ∧ f.2 = ∅ := by
  rw [RoundedFootprint.rangeFoot]
  simp only [one_ne_zero, ↓reduceIte]
  split
  next h =>
    have one :
        let f := RoundedFootprint.stmtsFoot R (onlineWelfordLoopBody "x" stride)
          (s.setReg "i" .nat [] (Tile.scalar cur))
        f.1 ⊆ inputs ∧ f.2 = ∅ := by
      apply list_covered
      simp [onlineWelfordLoopBody, RoundedFootprint.stmtFoot,
        stmtFoot, opReads.eq_def]
      exact fun _ => read_covered (by decide)
    split
    next t _ =>
      have more := loop_foot N stride R (cur + 1) t
      exact ⟨Set.union_subset one.1 more.1, by simp [Foot.seq, one.2, more.2]⟩
    next => simpa [Foot.seq] using one
  next => simp
termination_by N - cur

private theorem store_covered {s : BlockState} {M N stride : Nat} {i : GridIndex (rows M)}
    (h : s.regs .nat [N] "offs" = some ⟨fun k => i.toPids 0 * stride + k.1.val⟩) :
    accessCells (@MemAccess.region .bf16 [N] "y" (.ref .nat [N] "offs")) s
      (MaskOpt.Active s (@MaskOpt.none .bf16 [N])) ⊆ writes N stride i := by
  intro c hc
  simp [accessCells, h, MaskOpt.Active] at hc
  obtain ⟨k, rfl⟩ := hc
  exact ⟨k, rfl⟩

set_option maxHeartbeats 2400000 in
private theorem covers (R : RoundingModel) (online : Bool) (N stride : Nat) (ε : ℝ)
    {M : Nat} (i : GridIndex (rows M)) (s : BlockState) :
    let f := RoundedFootprint.stmtsFoot R (algorithm online N stride ε).body (s.withGridIndex i)
    f.1 ⊆ inputs ∧ f.2 ⊆ writes N stride i := by
  cases online with
  | «false» =>
    simp [algorithm, layerNormTwoPassIO, native_two_algorithm, nativeTwoStatements, nativeStore,
      twoPassStatements, WelfordCorrect.twoPassStatements, affineTail,
      RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq,
      opReads.eq_def, memReads, maskReads, stepStmtR, evalOpR.eq_def, Tile.bop, Tile.uop,
      Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
      Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
      TileShape.insertAxisIndex, WithBot.realMul]
    exact ⟨⟨read_covered (by decide), read_covered (by decide), read_covered (by decide)⟩,
      store_covered (by simp [BlockState.setReg]; rfl)⟩
  | «true» =>
    let t := s.withGridIndex i
    obtain ⟨a, h, hm, hs, hp, _⟩ := layernorm_welford_loop "x" "γ" "β" N stride t
      (fun j => t.readMem "x" (t.pid * stride + j.val))
      (fun j => t.readMem "γ" j.val) (fun j => t.readMem "β" j.val)
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    let u := ((t.setReg "pid" .nat [] (Tile.scalar (t.pids 0))).setReg "M" .real []
      (Tile.scalar (some 0.0))).setReg "S" .real [] (Tile.scalar (some 0.0))
    have step : stepForLoopAuxR R "i" 0 N (onlineWelfordLoopBody "x" stride) u = some a := by
      rw [stepForLoopAuxR_castFree R _ (onlineWelfordLoopBody_castFree R "x" stride)]
      rw [stepForLoopAux.forLoop_unfold] at h
      simpa [u, show (0.0 : ℝ) = 0 by norm_num] using h
    have hf := loop_foot N stride R 0 u
    dsimp only [u, t] at step hf
    simp [algorithm, layerNormFusedIO, native_fused_algorithm, nativeFusedStatements,
      nativeStore, fusedStatements, WelfordCorrect.onlineStatements, affineTail,
      RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq,
      opReads.eq_def, memReads, maskReads, stepStmtR, evalOpR.eq_def, step, hm, hs, hp,
      Tile.bop, Tile.uop, Tile.natToReal, NumericDType.add, NumericDType.mul,
      NumericDType.sub, NumericDType.div, WithBot.realMul]
    refine ⟨⟨hf.1, read_covered (by decide), read_covered (by decide), read_covered (by decide)⟩,
      ⟨?_, store_covered (by simp [BlockState.setReg, t]; rfl)⟩⟩
    rw [hf.2]
    exact Set.empty_subset _

/-- No syntactic write outside the output row and no input read from `y`.
The two directions of the memory contract use the typed cell equation. -/
def frame (R : RoundingModel) (online : Bool) (M : Nat) {N : Nat}
    (hn : 0 < N) (hw : N < 2^64) (stride : Nat) (ε : ℝ) (s : BlockState) :
    GridAccessFrame R (algorithm online N stride ε) (rows M) s where
  reads _ := inputs
  writes := writes N stride
  evalAgrees := checked_inputs R (checked online N stride ε)
  covers i m := covers R online N stride ε i { s with mem := m }
  frame i m f run r n away := by
    obtain ⟨a, ha, _, keep⟩ := run_row R online hn hw stride ε ({s with mem := m}.withGridIndex i)
    rw [ha] at run
    cases run
    exact keep r n fun j hj => away ⟨j, Prod.ext hj.1 hj.2⟩
  determined i m t agree f run := by
    obtain ⟨a, ha, va, _⟩ := run_row R online hn hw stride ε ({s with mem := m}.withGridIndex i)
    obtain ⟨b, hb, vb, _⟩ := run_row R online hn hw stride ε ({s with mem := t}.withGridIndex i)
    rw [ha] at run
    cases run
    refine ⟨b, hb, ?_⟩
    rintro r n ⟨j, eq⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
    have hx (o : Nat) := agree "x" o (show ("x" : RegionName) ≠ "y" by decide)
    have hg (o : Nat) := agree "γ" o (show ("γ" : RegionName) ≠ "y" by decide)
    have hb' (o : Nat) := agree "β" o (show ("β" : RegionName) ≠ "y" by decide)
    exact (va j).trans (Eq.trans (by
      simp [outputCell, BlockState.readMem, BlockState.withGridIndex, BlockState.withPids,
        BlockState.withNumPids, hx, hg, hb']) (vb j).symm)

theorem independent (R : RoundingModel) (online : Bool) (M : Nat) {N : Nat}
    (hn : 0 < N) (hw : N < 2^64) {stride : Nat} (hs : N ≤ stride) (ε : ℝ) (s : BlockState) :
    (frame R online M hn hw stride ε s).Independent := by
  intro i j ne
  apply Set.disjoint_left.mpr
  rintro _ ⟨k, rfl⟩ (read | ⟨l, eq⟩)
  · exact read rfl
  have hit := (Prod.mk.inj eq).2
  apply ne
  have same : i.toPids 0 = j.toPids 0 := by
    rcases lt_trichotomy (i.toPids 0) (j.toPids 0) with lt | heq | gt
    · have := Nat.mul_le_mul_right stride lt
      rw [Nat.succ_mul] at this
      omega
    · exact heq
    · have := Nat.mul_le_mul_right stride gt
      rw [Nat.succ_mul] at this
      omega
  funext a
  have : a = ⟨0, by exact Nat.zero_lt_succ 0⟩ := by
    apply Fin.ext
    have bound := a.isLt
    change a.val < 1 at bound
    exact Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ bound)
  subst a
  exact Fin.ext same

end
end VeriTile.Bench.Equiv.LayerNormFusion
