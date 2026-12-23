import VeriTile.Triton
import VeriTile.Triton.Semantics.Integer
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.chunk_gated_attention.Kernels
import bench.tritonbench_g.chunk_linear_attn.Kernels

/-! # Structural multi-kernel attention Triton proofs (#2693, coordinator batch 5)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

Rows `chunk_gated_attention` (kernels `chunk_gated_abc_fwd_kernel_cum` and
`chunk_gated_abc_fwd_kernel_h`) and `chunk_linear_attn` (kernels
`chunk_linear_attn_fwd_kernel_h`, `_fwd_kernel_o`, `_bwd_kernel_dh` and
`_bwd_kernel_dqkv`). For every kernel, on the quoted `ComputeKernel.toAlgKernel`:
1. a per-program write frame: every successful execution of program `idx`
   changes memory only inside its footprint (one block-pointer tile per store,
   one tile per loop step for stores inside a loop);
2. in-bounds writes: the footprint lies below the region size implied by the
   launch grid;
3. cross-program write-disjointness: distinct programs have disjoint footprints;
4. the whole-grid lift: every ordinary launch leaves cells outside all
   footprints unchanged, and successful programs give an ordinary launch whose
   frames declare exactly these footprints.
For every row, the footprints of distinct kernels are disjoint, so no kernel of
the row overwrites a cell that another kernel of the row writes.

Row `lightning_attention` is not covered here.

The frame proofs track the address registers through the kernel. Every
statement between the address computation and a store is checked by
`keepsStmts`, evaluated by `rfl`, to write no memory and no address register.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnChunk

open VeriTile.Triton

/-! ### Store-free statements that keep a set of address registers -/

mutual
/-- `st` writes no memory and assigns no register (or loop index) named in `X`. -/
def keepsStmt (X : List RegName) : Stmt → Bool
  | .assign _ _ n _ => !X.contains n
  | .forLoop i _ b => !X.contains i && keepsStmts X b
  | .forRange i _ _ _ b => !X.contains i && keepsStmts X b
  | .forRangeDyn i _ _ _ b => !X.contains i && keepsStmts X b
  | .forRangeInt i _ _ _ b => !X.contains i && keepsStmts X b
  | .ifThen _ b => keepsStmts X b
  | .ifThenElse _ t e => keepsStmts X t && keepsStmts X e
  | .store .. => Bool.false
  | .atomicAdd .. => Bool.false
  | .atomicRMW .. => Bool.false
/-- List version of `keepsStmt`. -/
def keepsStmts (X : List RegName) : List Stmt → Bool
  | [] => Bool.true
  | st :: rest => keepsStmt X st && keepsStmts X rest
end

/-- `t` agrees with `s` on memory, program ids, grid sizes, the undefined
channel and every register named in `X`. -/
def Keeps (X : List RegName) (s t : BlockState) : Prop :=
  t.mem = s.mem ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef ∧
    ∀ n ∈ X, ∀ d sh, t.regs d sh n = s.regs d sh n

theorem Keeps.refl (X : List RegName) (s : BlockState) : Keeps X s s :=
  ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl⟩

theorem Keeps.trans {X : List RegName} {a b c : BlockState}
    (h₁ : Keeps X a b) (h₂ : Keeps X b c) : Keeps X a c :=
  ⟨h₂.1.trans h₁.1, h₂.2.1.trans h₁.2.1, h₂.2.2.1.trans h₁.2.2.1,
    h₂.2.2.2.1.trans h₁.2.2.2.1,
    fun n hn d sh => (h₂.2.2.2.2 n hn d sh).trans (h₁.2.2.2.2 n hn d sh)⟩

theorem Keeps.setReg {X : List RegName} {n : RegName} (hn : X.contains n = Bool.false)
    (s : BlockState) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    Keeps X s (s.setReg n d sh v) := by
  refine ⟨rfl, rfl, rfl, rfl, fun m hm d' sh' => ?_⟩
  have hne : m ≠ n := by
    rintro rfl
    simp [hm] at hn
  exact BlockState.setReg_ne_name s n m d d' sh sh' v hne

section Loops

variable {X : List RegName} {body : List Stmt}
  (hbody : ∀ s t, stepStmts body s = some t → Keeps X s t)

include hbody in
theorem keeps_forLoopAux {idx : RegName} (hi : X.contains idx = Bool.false) {n : Nat} :
    ∀ (start : Nat) (s t : BlockState),
      stepForLoopAux idx start n body s = some t → Keeps X s t := by
  intro start s t h
  by_cases hlt : start < n
  · rw [stepForLoopAux.step_lt hlt] at h
    cases hb : stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
    | none => simp [hb] at h
    | some u =>
      simp only [hb, Option.bind_some] at h
      exact ((Keeps.setReg hi s _ _ _).trans (hbody _ _ hb)).trans
        (keeps_forLoopAux hi (start + 1) u t h)
  · rw [stepForLoopAux.step_ge (by omega)] at h
    cases h
    exact Keeps.refl X s
termination_by start => n - start

include hbody in
theorem keeps_forRangeAux {idx : RegName} (hi : X.contains idx = Bool.false) {stop step : Nat} :
    ∀ (cur : Nat) (s t : BlockState),
      stepForRangeAux idx cur stop step body s = some t → Keeps X s t := by
  intro cur s t h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeAux.step_lt hz hlt] at h
      cases hb : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none => simp [hb] at h
      | some u =>
        simp only [hb, Option.bind_some] at h
        exact ((Keeps.setReg hi s _ _ _).trans (hbody _ _ hb)).trans
          (keeps_forRangeAux hi (cur + step) u t h)
    · rw [stepForRangeAux.step_ge hz (by omega)] at h
      cases h
      exact Keeps.refl X s
termination_by cur => stop - cur

include hbody in
theorem keeps_forRangeIntAux {idx : RegName} (hi : X.contains idx = Bool.false)
    {stop : Int} {step : Nat} :
    ∀ (cur : Int) (s t : BlockState),
      stepForRangeIntAux idx cur stop step body s = some t → Keeps X s t := by
  intro cur s t h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeIntAux.step_lt hz hlt] at h
      cases hb : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | none => simp [hb] at h
      | some u =>
        simp only [hb, Option.bind_some] at h
        exact ((Keeps.setReg hi s _ _ _).trans (hbody _ _ hb)).trans
          (keeps_forRangeIntAux hi (cur + step) u t h)
    · rw [stepForRangeIntAux.step_ge hz (by omega)] at h
      cases h
      exact Keeps.refl X s
termination_by cur => (stop - cur).toNat

end Loops

mutual
theorem keeps_stmt (X : List RegName) :
    ∀ (st : Stmt) (s t : BlockState), keepsStmt X st = Bool.true →
      stepStmt st s = some t → Keeps X s t
  | .assign d sh n e, s, t, hk, h => by
    simp only [keepsStmt, Bool.not_eq_true'] at hk
    cases hv : evalOp e s with
    | none => simp [stepStmt, hv] at h
    | some v =>
      simp [stepStmt, hv] at h
      subst h
      exact Keeps.setReg hk s d sh v
  | .forLoop i n b, s, t, hk, h => by
    simp only [keepsStmt, Bool.and_eq_true, Bool.not_eq_true'] at hk
    rw [stepForLoopAux.forLoop_unfold] at h
    exact keeps_forLoopAux (fun s t => keeps_stmts X b s t hk.2) hk.1 0 s t h
  | .forRange i a z c b, s, t, hk, h => by
    simp only [keepsStmt, Bool.and_eq_true, Bool.not_eq_true'] at hk
    rw [stepForRangeAux.forRange_unfold] at h
    exact keeps_forRangeAux (fun s t => keeps_stmts X b s t hk.2) hk.1 a s t h
  | .forRangeDyn i a z c b, s, t, hk, h => by
    simp only [keepsStmt, Bool.and_eq_true, Bool.not_eq_true'] at hk
    rw [stepForRangeAux.forRangeDyn_unfold] at h
    cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
      simp [ha, hz, hc] at h
    exact keeps_forRangeAux (fun s t => keeps_stmts X b s t hk.2) hk.1 _ s t h
  | .forRangeInt i a z c b, s, t, hk, h => by
    simp only [keepsStmt, Bool.and_eq_true, Bool.not_eq_true'] at hk
    rw [stepForRangeIntAux.forRangeInt_unfold] at h
    cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
      simp [ha, hz, hc] at h
    exact keeps_forRangeIntAux (fun s t => keeps_stmts X b s t hk.2) hk.1 _ s t h
  | .ifThen c b, s, t, hk, h => by
    simp only [keepsStmt] at hk
    cases hc : evalOp c s with
    | none => simp [stepStmt, hc] at h
    | some cv =>
      simp [stepStmt, hc] at h
      by_cases hb : cv.data PUnit.unit
      · simp [hb] at h
        exact keeps_stmts X b s t hk h
      · simp [hb] at h
        subst h
        exact Keeps.refl X s
  | .ifThenElse c b e, s, t, hk, h => by
    simp only [keepsStmt, Bool.and_eq_true] at hk
    cases hc : evalOp c s with
    | none => simp [stepStmt, hc] at h
    | some cv =>
      simp [stepStmt, hc] at h
      by_cases hb : cv.data PUnit.unit
      · simp [hb] at h
        exact keeps_stmts X b s t hk.1 h
      · simp [hb] at h
        exact keeps_stmts X e s t hk.2 h
  | .store .., _, _, hk, _ => by simp [keepsStmt] at hk
  | .atomicAdd .., _, _, hk, _ => by simp [keepsStmt] at hk
  | .atomicRMW .., _, _, hk, _ => by simp [keepsStmt] at hk

theorem keeps_stmts (X : List RegName) :
    ∀ (body : List Stmt) (s t : BlockState), keepsStmts X body = Bool.true →
      stepStmts body s = some t → Keeps X s t
  | [], s, t, _, h => by
    simp at h
    subst h
    exact Keeps.refl X s
  | st :: rest, s, t, hk, h => by
    simp only [keepsStmts, Bool.and_eq_true] at hk
    cases hst : stepStmt st s with
    | none =>
      rw [stepStmts] at h
      simp [hst] at h
    | some u =>
      rw [stepStmts.cons_some hst] at h
      exact (keeps_stmt X st s u hk.1 hst).trans (keeps_stmts X rest u t hk.2 h)
end

/-! ### Masked pointer store frame -/

/-- Active lanes of a store mask, exactly as `stepStmt` computes them. -/
noncomputable def storeActive {d : TileDType} {sh : TileShape} (mk : MaskOpt d sh)
    (s : BlockState) : Option (TileIndex sh → Bool) :=
  match mk with
  | .none => some (fun _ => Bool.true)
  | .mask m => (evalOp m s).map fun ms => fun i => ms.data i
  | .maskOther m _ => (evalOp m s).map fun ms => fun i => ms.data i

/-- A pointer store writes only the addresses of its active lanes. -/
theorem store_ptr_writeWithin {d : TileDType} {sh : TileShape} (p : Op .ptr sh)
    (v : Op d sh) (mk : MaskOpt d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.ptr p) v mk) s = some t) :
    ∃ ptrs act, evalOp p s = some ptrs ∧ storeActive mk s = some act ∧
      BlockState.WriteWithin (fun a => ∃ i, act i = Bool.true ∧ ptrs.data i = a) s t := by
  cases hv : evalOp v s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some vals =>
    cases ha : storeActive mk s with
    | none =>
      unfold stepStmt at h
      cases mk <;> simp_all [storeActive]
    | some act =>
      cases hp : evalOp p s with
      | none =>
        unfold stepStmt at h
        cases mk <;> simp_all [storeActive]
      | some ptrs =>
        have ht : t = (TileShape.allIndices sh).foldl (fun acc i =>
            if act i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (vals.data i)
            else acc) s := by
          unfold stepStmt at h
          cases mk <;> simp_all [storeActive] <;>
            (obtain ⟨_, h1, h2⟩ := ha; subst h2; simp_all)
        subst ht
        exact ⟨ptrs, act, rfl, rfl,
          BlockState.foldl_writeMemTypedAt_masked_writeWithin d _ _ _ act _ s
            (fun i _ hi => ⟨i, hi, rfl⟩)⟩

/-- A region store writes only the offsets of its active lanes. -/
theorem store_region_writeWithin {d : TileDType} {sh : TileShape} (r : Region d)
    (off : Op .nat sh) (v : Op d sh) (mk : MaskOpt d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.region r off) v mk) s = some t) :
    ∃ offs act, evalOp off s = some offs ∧ storeActive mk s = some act ∧
      BlockState.WriteWithin
        (fun a => ∃ i, act i = Bool.true ∧ (Region.cast r, offs.data i) = a) s t := by
  cases hv : evalOp v s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some vals =>
    cases ha : storeActive mk s with
    | none =>
      unfold stepStmt at h
      cases mk <;> simp_all [storeActive]
    | some act =>
      cases hp : evalOp off s with
      | none =>
        unfold stepStmt at h
        cases mk <;> simp_all [storeActive]
      | some offs =>
        have ht : t = (TileShape.allIndices sh).foldl (fun acc i =>
            if act i then acc.writeMemTyped d (Region.cast r) (offs.data i) (vals.data i)
            else acc) s := by
          unfold stepStmt at h
          cases mk <;> simp_all [storeActive] <;>
            (obtain ⟨_, h1, h2⟩ := ha; subst h2; simp_all)
        subst ht
        exact ⟨offs, act, rfl, rfl,
          BlockState.foldl_writeMemTypedAt_masked_writeWithin d _ _ _ act _ s
            (fun i _ hi => ⟨i, hi, rfl⟩)⟩

/-! ### Splitting a body into prefix, kept middle and final store -/

theorem split_run {X : List RegName} {pre mid : List Stmt} {st : Stmt} {s t : BlockState}
    (hk : keepsStmts X mid = Bool.true) (h : stepStmts (pre ++ mid ++ [st]) s = some t) :
    ∃ s1 s2, stepStmts pre s = some s1 ∧ Keeps X s1 s2 ∧ stepStmt st s2 = some t := by
  obtain ⟨u, hu, hst⟩ := stepStmts.append_some_iff.mp h
  obtain ⟨s1, h1, h2⟩ := stepStmts.append_some_iff.mp hu
  refine ⟨s1, u, h1, keeps_stmts X mid s1 u hk h2, ?_⟩
  unfold stepStmts at hst
  cases hc : stepStmt st u with
  | none => simp [hc] at hst
  | some w => simp [hc] at hst; rw [hst]

theorem split_run_post {X : List RegName} {pre mid post : List Stmt} {s t : BlockState}
    (hk : keepsStmts X mid = Bool.true) (h : stepStmts (pre ++ mid ++ post) s = some t) :
    ∃ s1 s2, stepStmts pre s = some s1 ∧ Keeps X s1 s2 ∧ stepStmts post s2 = some t := by
  obtain ⟨u, hu, hst⟩ := stepStmts.append_some_iff.mp h
  obtain ⟨s1, h1, h2⟩ := stepStmts.append_some_iff.mp hu
  exact ⟨s1, u, h1, keeps_stmts X mid s1 u hk h2, hst⟩

theorem assign_inv {d sh name} {e : Op d sh} {s t : BlockState}
    (h : stepStmt (.assign d sh name e) s = some t) :
    ∃ v, evalOp e s = some v ∧ t = s.setReg name d sh v := by
  simp only [stepStmt] at h
  cases hv : evalOp e s with
  | none => simp [hv] at h
  | some v => exact ⟨v, rfl, (Option.some.inj (by simpa [hv] using h)).symm⟩

theorem cons_inv {st rest s t} (h : stepStmts (st :: rest) s = some t) :
    ∃ u, stepStmt st s = some u ∧ stepStmts rest u = some t := by
  rw [stepStmts] at h
  cases he : stepStmt st s with
  | none => simp [he] at h
  | some u => exact ⟨u, rfl, by simpa [he] using h⟩

theorem single_run {st : Stmt} {s t : BlockState} (h : stepStmts [st] s = some t) :
    stepStmt st s = some t := by
  unfold stepStmts at h
  cases hc : stepStmt st s with
  | none => simp [hc] at h
  | some w => simp [hc] at h; rw [h]

/-! ### Two-dimensional grids and the whole-grid lift -/

/-- Two-dimensional launch grid `(G0, G1)`. -/
def grid2D (G0 G1 : Nat) : Grid := ⟨[G0, G1]⟩

theorem grid2D_pid0_lt {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) :
    idx.toPids 0 < G0 := by
  have := (idx ⟨0, by simp [grid2D, Grid.rank]⟩).isLt
  simpa [GridIndex.toPids, grid2D, Grid.rank, Grid.dim] using this

theorem grid2D_pid1_lt {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) :
    idx.toPids 1 < G1 := by
  have := (idx ⟨1, by simp [grid2D, Grid.rank]⟩).isLt
  simpa [GridIndex.toPids, grid2D, Grid.rank, Grid.dim] using this

theorem grid2D_ext {G0 G1 : Nat} {i j : GridIndex (grid2D G0 G1)}
    (h0 : i.toPids 0 = j.toPids 0) (h1 : i.toPids 1 = j.toPids 1) : i = j := by
  funext ax
  apply Fin.ext
  rcases ax with ⟨a, ha⟩
  have ha' : a < 2 := by simpa [grid2D, Grid.rank] using ha
  interval_cases a
  · simpa [GridIndex.toPids, grid2D, Grid.rank] using h0
  · simpa [GridIndex.toPids, grid2D, Grid.rank] using h1

/-- Program frames lift to every ordinary whole-grid launch: a cell outside
every program's footprint keeps its initial value. -/
theorem launch_frame {k : Kernel} {g : Grid} {s F : BlockState}
    (Foot : GridIndex g → WriteFootprint)
    (hP : ∀ idx t, exec k (s.withGridIndex idx) = some t →
      ∀ r o, ¬ Foot idx (r, o) → t.mem r o = s.mem r o)
    (hL : Kernel.GridLaunchedOrdinary k g s F) :
    ∀ r o, (∀ idx, ¬ Foot idx (r, o)) → F.mem r o = s.mem r o := by
  intro r o hno
  classical
  by_cases hw : ∃ idx, (hL.frames idx).writes (r, o)
  · obtain ⟨idx, hidx⟩ := hw
    rw [hL.observeOrdinaryCell idx r o hidx]
    exact hP idx _ (hL.frames idx).h_exec r o (hno idx)
  · exact hL.observeUnwrittenCell r o (fun ⟨idx, h⟩ => hw ⟨idx, h⟩)

/-- With pairwise disjoint footprints, successful programs give an ordinary
whole-grid launch whose frames declare exactly those footprints. -/
theorem launch_of_runs {k : Kernel} {g : Grid} {s : BlockState}
    (Foot : GridIndex g → WriteFootprint)
    (hP : ∀ idx t, exec k (s.withGridIndex idx) = some t →
      ∀ r o, ¬ Foot idx (r, o) → t.mem r o = s.mem r o)
    (hD : ∀ i j, i ≠ j → ∀ a, Foot i a → Foot j a → False)
    (hrun : ∀ idx : GridIndex g, ∃ t, exec k (s.withGridIndex idx) = some t) :
    ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary k g s F,
      ∀ idx, (hL.frames idx).writes = Foot idx := by
  classical
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := Classical.choose (hrun idx)
      writes := Foot idx
      h_exec := Classical.choose_spec (hrun idx)
      h_writeWithin := fun r o hno =>
        (hP idx _ (Classical.choose_spec (hrun idx)) r o hno).symm }
  exact ⟨_, ⟨frames, fun i j hij a h1 h2 => hD i j hij a h1 h2, rfl⟩, fun _ => rfl⟩

/-! ### Mixed-radix address injectivity -/

theorem mr_inj {D a i a' i' : Nat} (hi : i < D) (hi' : i' < D)
    (e : a * D + i = a' * D + i') : a = a' ∧ i = i' := by
  have hD : 0 < D := by omega
  have h1 : (a * D + i) / D = a := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hD, Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (a' * D + i') / D = a' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hD, Nat.div_eq_of_lt hi', Nat.zero_add]
  have ha : a = a' := by rw [← h1, ← h2, e]
  subst ha
  exact ⟨rfl, by omega⟩

/-- Offsets `b * (H * D) + h * D + i` with `h < H`, `i < D` determine `(b, h, i)`. -/
theorem bhd_inj {H D b h i b' h' i' : Nat} (hh : h < H) (hi : i < D) (hh' : h' < H)
    (hi' : i' < D) (e : b * (H * D) + h * D + i = b' * (H * D) + h' * D + i') :
    b = b' ∧ h = h' ∧ i = i' := by
  have e' : (b * H + h) * D + i = (b' * H + h') * D + i' := by
    rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc]; exact e
  obtain ⟨e1, rfl⟩ := mr_inj hi hi' e'
  obtain ⟨rfl, rfl⟩ := mr_inj hh hh' e1
  exact ⟨rfl, rfl, rfl⟩

theorem bhd_lt {H D B b h i : Nat} (hb : b < B) (hh : h < H) (hi : i < D) :
    b * (H * D) + h * D + i < B * (H * D) := by
  have h1 : h * D + i < H * D := by
    calc h * D + i < h * D + D := by omega
      _ = (h + 1) * D := by rw [Nat.succ_mul]
      _ ≤ H * D := Nat.mul_le_mul_right D hh
  calc b * (H * D) + h * D + i < b * (H * D) + H * D := by omega
    _ = (b + 1) * (H * D) := by rw [Nat.succ_mul]
    _ ≤ B * (H * D) := Nat.mul_le_mul_right _ hb

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind


open VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource

/-- Body of the `ifThen` statement at position `n`, or `[]`. -/
def ifBodyAt (l : List Stmt) (n : Nat) : List Stmt :=
  match l.drop n with
  | .ifThen _ b :: _ => b
  | _ => []

theorem cum_shape (dtype out_dtype : FloatDType) (s o : RegionName)
    (s_s_h s_s_t s_s_d T S BT BS BH PB : Nat) :
    ∃ ms ps v, (cumOriginal dtype out_dtype s o s_s_h s_s_t s_s_d T S BT BS BH PB).toAlgKernel.body =
    [.assign .int [] "s_s_h" (Op.constInt (Int.ofNat s_s_h)),
     .assign .int [] "s_s_t" (Op.constInt (Int.ofNat s_s_t)),
     .assign .int [] "s_s_d" (Op.constInt (Int.ofNat s_s_d)),
     .assign .int [] "linear"
        (Op.add NumericDType.int Broadcast.nil (Op.programId 0).castNatToInt (Op.constNat PB).castNatToInt),
     .ifThen (Op.lt ComparableDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
          (Op.mul NumericDType.nat Broadcast.nil
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BH) (Op.constNat (T / BT)))
              (Op.constNat (S / BS))).castNatToInt)
      ([.assign TileDType.int [] "i_s"
            (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat (S / BS)).castNatToInt (Op.constInt 0)).intRequire
                  (Op.constNat (S / BS)).castNatToInt)),
        .assign TileDType.int [] "i_t"
              (Op.tritonMod IntegralDType.int Broadcast.nil
                (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
                  ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat (S / BS)).castNatToInt (Op.constInt 0)).intRequire
                    (Op.constNat (S / BS)).castNatToInt))
                ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat (T / BT)).castNatToInt (Op.constInt 0)).intRequire
                  (Op.constNat (T / BT)).castNatToInt)),
        .assign TileDType.int [] "i_bh"
              (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
                ((Op.ne ComparableDType.int Broadcast.nil
                      (Op.mul NumericDType.nat Broadcast.nil (Op.constNat (S / BS)) (Op.constNat (T / BT))).castNatToInt
                      (Op.constInt 0)).intRequire
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat (S / BS)) (Op.constNat (T / BT))).castNatToInt)),
        .assign TileDType.nat [BT] "o_i" (Op.arange BT),
        .assign TileDType.real [BT, BT] "m_s" ms,
        .assign TileDType.int [] "tile_base"
              (Op.add NumericDType.int Broadcast.nil
                (Op.add NumericDType.int Broadcast.nil
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_bh")
                    (Op.ref TileDType.int [] "s_s_h"))
                  (Op.mul NumericDType.int Broadcast.nil
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_t")
                      (Op.constNat BT).castNatToInt)
                    (Op.ref TileDType.int [] "s_s_t")))
                (Op.mul NumericDType.int Broadcast.nil
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_s") (Op.constNat BS).castNatToInt)
                  (Op.ref TileDType.int [] "s_s_d"))),
        .assign TileDType.blockPtr [BT, BS] "p_s" ps,
        .assign TileDType.blockPtr [BT, BS] "p_o"
              (Op.makeBlockPtrDynMetadata o (Op.ref TileDType.int [] "tile_base").castIntToNat [BT, BS] [BT, BS]
                [(Op.ref TileDType.int [] "s_s_t").castIntToNat, (Op.ref TileDType.int [] "s_s_d").castIntToNat]
                [Op.constNat 0, Op.constNat 0])] ++
       ((ifBodyAt (cumOriginal dtype out_dtype s o s_s_h s_s_t s_s_d T S BT BS BH PB).toAlgKernel.body 4).drop 8).dropLast ++
       [.store out_dtype.toTileDType [BT, BS] (.blockPtr (Op.ref TileDType.blockPtr [BT, BS] "p_o") [0, 1]) v .none])] ∧
    keepsStmts ["p_o"] ((ifBodyAt (cumOriginal dtype out_dtype s o s_s_h s_s_t s_s_d T S BT BS BH PB).toAlgKernel.body 4).drop 8).dropLast = Bool.true :=
  ⟨_, _, _, rfl, rfl⟩


/-- A block-pointer store without a mask writes only the in-bounds lanes. -/
theorem store_blockPtr_writeWithin {d : TileDType} {sh : TileShape} (p : Op .blockPtr sh)
    (bc : List Nat) (v : Op d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.blockPtr p bc) v .none) s = some t) :
    ∃ ptrs, evalOp p s = some ptrs ∧
      BlockState.WriteWithin (fun a => ∃ i, (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true ∧
        ((ptrs.data i).region, (ptrs.data i).address (TileShape.indexToList sh i)) = a) s t := by
  cases hp : evalOp p s with
  | none =>
    unfold stepStmt at h
    cases hv : evalOp v s <;> simp_all
  | some ptrs =>
    refine ⟨ptrs, rfl, stepStmt_store_writeWithin h ?_⟩
    intro ptrs' hp' i hin
    rw [hp] at hp'
    cases hp'
    exact ⟨i, hin, rfl⟩

theorem foldl_regs {α : Type} (f : BlockState → α → BlockState)
    (hf : ∀ acc i, (f acc i).regs = acc.regs) :
    ∀ (l : List α) (s : BlockState), (l.foldl f s).regs = s.regs
  | [], _ => rfl
  | i :: l, s => by rw [List.foldl_cons, foldl_regs f hf l (f s i), hf]

theorem writeMemTyped_regs (s : BlockState) (d : TileDType) (r : RegionName) (o : Nat)
    (v : TileCarrier d) : (s.writeMemTyped d r o v).regs = s.regs := by
  cases d <;> rfl

/-- A block-pointer store without a mask changes no register. -/
theorem store_blockPtr_regs {d : TileDType} {sh : TileShape} (p : Op .blockPtr sh)
    (bc : List Nat) (v : Op d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.blockPtr p bc) v .none) s = some t) : t.regs = s.regs := by
  cases hv : evalOp v s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some vals =>
    cases hp : evalOp p s with
    | none => unfold stepStmt at h; simp [hv, hp] at h
    | some ptrs =>
      unfold stepStmt at h
      simp only [hv, hp, Option.bind_eq_bind, Option.bind_some, Option.some.injEq] at h
      subst h
      exact foldl_regs _ (fun acc i => by split <;> simp [writeMemTyped_regs]) _ _


/-- One-dimensional launch grid. -/
def grid1D (G : Nat) : Grid := ⟨[G]⟩

theorem grid1D_pid_lt {G : Nat} (idx : GridIndex (grid1D G)) : idx.toPids 0 < G := by
  simpa [GridIndex.toPids, grid1D, Grid.rank, Grid.dim] using (idx ⟨0, by simp [grid1D, Grid.rank]⟩).isLt

theorem grid1D_ext {G : Nat} {i j : GridIndex (grid1D G)} (h : i.toPids 0 = j.toPids 0) : i = j := by
  funext ax
  apply Fin.ext
  rcases ax with ⟨a, ha⟩
  have ha' : a < 1 := by simpa [grid1D, Grid.rank] using ha
  interval_cases a
  simpa [GridIndex.toPids, grid1D, Grid.rank] using h


/-- The guarded divisor `tl.int64` operand of the source's `//` and `%`. -/
abbrev req (b : Op .int []) : Op .int [] :=
  (Op.ne ComparableDType.int Broadcast.nil b (Op.constInt 0)).intRequire b

theorem eval_req {s : BlockState} {b : Op .int []} {c : Nat}
    (hb : evalOp b s = some (Tile.scalar ((c : Nat) : Int))) (hc : 0 < c) :
    evalOp (req b) s = some (Tile.scalar ((c : Nat) : Int)) := by
  simp [evalOp, hb, ComparableDType.ne, Nat.pos_iff_ne_zero.mp hc]

theorem eval_tdiv {s : BlockState} {a b : Op .int []} {x c : Nat}
    (ha : evalOp a s = some (Tile.scalar ((x : Nat) : Int)))
    (hb : evalOp b s = some (Tile.scalar ((c : Nat) : Int))) (hc : 0 < c) :
    evalOp (Op.tritonDiv IntegralDType.int Broadcast.nil a (req b)) s =
      some (Tile.scalar ((x / c : Nat) : Int)) := by
  rw [Op.tritonDiv, eval_truncDiv_of_eq _ _ _ s _ _ ha (eval_req hb hc)]
  congr 1

theorem eval_tmod {s : BlockState} {a b : Op .int []} {x c : Nat}
    (ha : evalOp a s = some (Tile.scalar ((x : Nat) : Int)))
    (hb : evalOp b s = some (Tile.scalar ((c : Nat) : Int))) (hc : 0 < c) :
    evalOp (Op.tritonMod IntegralDType.int Broadcast.nil a (req b)) s =
      some (Tile.scalar ((x % c : Nat) : Int)) := by
  rw [Op.tritonMod, eval_truncMod_of_eq _ _ _ s _ _ ha (eval_req hb hc)]
  congr 1


theorem ifThen_inv {c : Op .bool []} {b : List Stmt} {s t : BlockState}
    (h : stepStmt (.ifThen c b) s = some t) :
    ∃ cv, evalOp c s = some cv ∧
      ((cv.data PUnit.unit = Bool.true ∧ stepStmts b s = some t) ∨
       (cv.data PUnit.unit = Bool.false ∧ t = s)) := by
  cases hc : evalOp c s with
  | none => simp [stepStmt, hc] at h
  | some cv =>
    refine ⟨cv, rfl, ?_⟩
    simp [stepStmt, hc] at h
    by_cases hb : cv.data PUnit.unit
    · simp [hb] at h; exact Or.inl ⟨hb, h⟩
    · simp [hb] at h; exact Or.inr ⟨by simpa using hb, h.symm⟩

/-- Tile base of linear program `ℓ` in the cumulative-gate kernel. -/
def cumBase (s_h s_t s_d NS NT BT BS ℓ : Nat) : Nat :=
  ℓ / (NS * NT) * s_h + ℓ / NS % NT * BT * s_t + ℓ % NS * BS * s_d

/-- Output footprint of linear program `ℓ` (`ℓ = program id + PROGRAM_BASE`):
the `BT × BS` tile at `cumBase ℓ` in region `o`, only when `ℓ < BH * NT * NS`. -/
def cumFoot (o : RegionName) (s_h s_t s_d T S BT BS BH ℓ : Nat) : WriteFootprint :=
  fun a => a.1 = o ∧ ℓ < BH * (T / BT) * (S / BS) ∧ ∃ r c, r < BT ∧ c < BS ∧
    a.2 = cumBase s_h s_t s_d (S / BS) (T / BT) BT BS ℓ + r * s_t + c * s_d

theorem toNat_of_eq {E : Int} {N : Nat} (h : E = (N : Int)) : E.toNat = N := by
  rw [h, Int.toNat_natCast]

theorem cum_base_int (a b s_h s_t s_d T S BT BS : Nat) :
    Int.toNat (NumericDType.int.add
      (NumericDType.int.add (NumericDType.int.mul ((↑a + ↑b) / (↑S / ↑BS * (↑T / ↑BT))) ↑s_h)
        (NumericDType.int.mul (NumericDType.int.mul ((↑a + ↑b) / (↑S / ↑BS) % (↑T / ↑BT)) ↑BT) ↑s_t))
      (NumericDType.int.mul (NumericDType.int.mul ((↑a + ↑b) % (↑S / ↑BS)) ↑BS) ↑s_d)) =
    cumBase s_h s_t s_d (S / BS) (T / BT) BT BS (a + b) := by
  simp only [NumericDType.add, NumericDType.mul, cumBase]
  apply toNat_of_eq
  push_cast
  ring

theorem cum_frame (dtype out_dtype : FloatDType) (s o : RegionName)
    (s_s_h s_s_t s_s_d T S BT BS BH PB G : Nat) (hNS : 0 < S / BS) (hNT : 0 < T / BT)
    (idx : GridIndex (grid1D G)) (st t : BlockState)
    (h : exec (cumOriginal dtype out_dtype s o s_s_h s_s_t s_s_d T S BT BS BH PB).toAlgKernel
      (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ cumFoot o s_s_h s_s_t s_s_d T S BT BS BH (idx.toPids 0 + PB) (r, o') →
      t.mem r o' = st.mem r o' := by
  obtain ⟨ms, ps, v, hb, hk⟩ := cum_shape dtype out_dtype s o s_s_h s_s_t s_s_d T S BT BS BH PB
  unfold exec at h
  rw [hb] at h
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu2
  obtain ⟨u3, hu3, h3⟩ := cons_inv h2
  obtain ⟨v3, hv3, rfl⟩ := assign_inv hu3
  obtain ⟨u4, hu4, h4⟩ := cons_inv h3
  obtain ⟨v4, hv4, rfl⟩ := assign_inv hu4
  simp [evalOp] at hv1 hv2 hv3 hv4
  subst hv1 hv2 hv3 hv4
  have h5 := single_run h4
  clear h h1 h2 h3 h4 hb hu1 hu2 hu3 hu4
  intro r o' hno
  obtain ⟨cv, hcv, ⟨hct, h6⟩ | ⟨-, rfl⟩⟩ := ifThen_inv h5
  · obtain ⟨s1, s2, h7, hk2, h8⟩ := split_run hk h6
    clear h5 h6
    obtain ⟨w1, hw1, g1⟩ := cons_inv h7
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hw1
    obtain ⟨w2, hw2, g2⟩ := cons_inv g1
    obtain ⟨x2, hx2, rfl⟩ := assign_inv hw2
    obtain ⟨w3, hw3, g3⟩ := cons_inv g2
    obtain ⟨x3, hx3, rfl⟩ := assign_inv hw3
    obtain ⟨w4, hw4, g4⟩ := cons_inv g3
    obtain ⟨x4, hx4, rfl⟩ := assign_inv hw4
    obtain ⟨w5, hw5, g5⟩ := cons_inv g4
    obtain ⟨x5, hx5, rfl⟩ := assign_inv hw5
    obtain ⟨w6, hw6, g6⟩ := cons_inv g5
    obtain ⟨x6, hx6, rfl⟩ := assign_inv hw6
    obtain ⟨w7, hw7, g7⟩ := cons_inv g6
    obtain ⟨x7, hx7, rfl⟩ := assign_inv hw7
    obtain ⟨w8, hw8, g8⟩ := cons_inv g7
    obtain ⟨x8, hx8, rfl⟩ := assign_inv hw8
    simp at g8
    subst g8
    clear h7 g1 g2 g3 g4 g5 g6 g7 hw1 hw2 hw3 hw4 hw5 hw6 hw7 hw8
    have hpid : (st.withGridIndex idx).pids 0 = idx.toPids 0 := by
      simp [BlockState.withGridIndex]
    rw [eval_tmod (x := idx.toPids 0 + PB) (c := S / BS)
      (by simp [BlockState.setReg, hpid]; rfl) (by simp [evalOp]) hNS] at hx1
    rw [eval_tmod (x := (idx.toPids 0 + PB) / (S / BS)) (c := T / BT)
      (eval_tdiv (x := idx.toPids 0 + PB) (c := S / BS)
        (by simp [BlockState.setReg, hpid]; rfl) (by simp [evalOp]) hNS)
      (by simp [evalOp]) hNT] at hx2
    rw [eval_tdiv (x := idx.toPids 0 + PB) (c := S / BS * (T / BT))
      (by simp [BlockState.setReg, hpid]; rfl)
      (by simp [evalOp, NumericDType.mul]) (Nat.mul_pos hNS hNT)] at hx3
    simp only [Option.some.injEq] at hx1 hx2 hx3
    subst hx1 hx2 hx3
    simp [evalOp, BlockState.setReg] at hx6
    subst hx6
    simp [evalOp, BlockState.setReg] at hx8
    subst hx8
    obtain ⟨ptrs, hp, hw⟩ := store_blockPtr_writeWithin _ _ _ h8
    have hpo := hk2.2.2.2.2 "p_o" (by simp) .blockPtr [BT, BS]
    simp only [evalOp] at hp
    rw [hpo] at hp
    simp [BlockState.setReg] at hp
    subst hp
    simp [evalOp, BlockState.setReg, hpid, NumericDType.mul] at hcv
    subst hcv
    rw [← hw r o' ?_, hk2.1]
    · simp [BlockState.setReg]
    · rintro ⟨i, -, he⟩
      apply hno
      simp at he
      obtain ⟨rfl, rfl⟩ := he
      simp only [Tile.cop_data, Tile.bop_data, Tile.scalar, ComparableDType.lt, NumericDType.add,
        decide_eq_true_eq] at hct
      refine ⟨rfl, Int.ofNat_lt.mp (by push_cast; exact hct), i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, ?_⟩
      congr 2
  · simp


/-! ### Loops with an invariant -/

section Framed

variable {Inv : BlockState → Prop} {P : WriteFootprint} {body : List Stmt}

/-- An integer-indexed loop keeps `Inv` and writes within `P` when every
iteration from a state with `Inv` does, for each index in `[lo, stop)`. -/
theorem framed_forRangeIntAux {idx : RegName} {stop : Int} {step : Nat} (lo : Int)
    (hb : ∀ cur : Int, lo ≤ cur → cur < stop → ∀ s t, Inv s →
      stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) = some t →
        Inv t ∧ BlockState.WriteWithin P s t) :
    ∀ (cur : Int), lo ≤ cur → ∀ (s t : BlockState), Inv s →
      stepForRangeIntAux idx cur stop step body s = some t →
        Inv t ∧ BlockState.WriteWithin P s t := by
  intro cur hlo s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeIntAux.step_lt hz hlt] at h
      cases hu : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | none => simp [hu] at h
      | some u =>
        simp only [hu] at h
        obtain ⟨hiu, hwu⟩ := hb cur hlo hlt s u hs hu
        obtain ⟨hit, hwt⟩ := framed_forRangeIntAux lo hb (cur + step) (by omega) u t hiu h
        exact ⟨hit, BlockState.writeWithin_trans hwu hwt⟩
    · rw [stepForRangeIntAux.step_ge hz (by omega)] at h
      cases h
      exact ⟨hs, BlockState.writeWithin_refl P s⟩
termination_by cur => (stop - cur).toNat

end Framed

/-- Body of the loop statement at position `n`, or `[]`. -/
def loopBodyAt (l : List Stmt) (n : Nat) : List Stmt :=
  match l.drop n with
  | .forRangeInt _ _ _ _ b :: _ => b
  | .forRange _ _ _ _ b :: _ => b
  | _ => []

/-! ## Row `chunk_gated_attention`, kernel `chunk_gated_abc_fwd_kernel_h` -/

/-- Address registers of the two history stores. -/
def hX : List RegName := ["i_v", "i_k", "i_bh", "s_h_h", "s_h_t", "s_h_d"]

/-- Base of the per-step history tile of program `ℓ` at step `it`. -/
def hBase (K V BK BV NV NK s_h_h s_h_t s_h_d ℓ it : Nat) : Nat :=
  ℓ / (NV * NK) * s_h_h + it * K * V + ℓ / NV % NK * BK * s_h_t + ℓ % NV * BV * s_h_d

/-- Base of the final-state tile of program `ℓ`. -/
def htBase (K V BK BV NV NK ℓ : Nat) : Nat :=
  ℓ / (NV * NK) * K * V + ℓ / NV % NK * BK * V + ℓ % NV * BV

/-- Write footprint of linear program `ℓ`: one `BK × BV` history tile per step
`it < NT` in region `h`, and, when `STORE_FINAL_STATE`, one final-state tile in
region `ht` (strides `V` and `1`). -/
def hFoot (h ht : RegionName) (s_h_h s_h_t s_h_d K V BK BV NT : Nat) (SFS : Bool) (ℓ : Nat) :
    WriteFootprint :=
  fun a =>
    (a.1 = h ∧ ∃ it r c, it < NT ∧ r < BK ∧ c < BV ∧
      a.2 = hBase K V BK BV (V / BV) (K / BK) s_h_h s_h_t s_h_d ℓ it + r * s_h_t + c * s_h_d) ∨
    (SFS = Bool.true ∧ a.1 = ht ∧ ∃ r c, r < BK ∧ c < BV ∧
      a.2 = htBase K V BK BV (V / BV) (K / BK) ℓ + r * V + c)

open VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource in
/-- The original `chunk_gated_abc_fwd_kernel_h` body: scalar arguments, address
prefix, a store-free initial-state branch, the history loop whose fourth
statement stores the history tile, and the final-state branch. -/
theorem h_shape (dot gate history dtype out_dtype : FloatDType) (k v g h h0 ht : RegionName)
    (s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d s_h_h s_h_t s_h_d T K V BT BK BV NT PB : Nat)
    (GATEK UIS SFS : Bool) :
    ∃ pk pv vh vf,
    (hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d
        s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel.body =
    [.assign .int [] "s_k_h" (Op.constInt (Int.ofNat s_k_h)),
     .assign .int [] "s_k_t" (Op.constInt (Int.ofNat s_k_t)),
     .assign .int [] "s_k_d" (Op.constInt (Int.ofNat s_k_d)),
     .assign .int [] "s_v_h" (Op.constInt (Int.ofNat s_v_h)),
     .assign .int [] "s_v_t" (Op.constInt (Int.ofNat s_v_t)),
     .assign .int [] "s_v_d" (Op.constInt (Int.ofNat s_v_d)),
     .assign .int [] "s_h_h" (Op.constInt (Int.ofNat s_h_h)),
     .assign .int [] "s_h_t" (Op.constInt (Int.ofNat s_h_t)),
     .assign .int [] "s_h_d" (Op.constInt (Int.ofNat s_h_d)),
     .assign .int [] "linear"
        (Op.add NumericDType.int Broadcast.nil (Op.programId 0).castNatToInt (Op.constNat PB).castNatToInt),
     .assign TileDType.int [] "i_v"
          (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
            ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat (V / BV)).castNatToInt (Op.constInt 0)).intRequire
              (Op.constNat (V / BV)).castNatToInt)),
     .assign TileDType.int [] "i_k"
          (Op.tritonMod IntegralDType.int Broadcast.nil
            (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
              ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat (V / BV)).castNatToInt (Op.constInt 0)).intRequire
                (Op.constNat (V / BV)).castNatToInt))
            ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat (K / BK)).castNatToInt (Op.constInt 0)).intRequire
              (Op.constNat (K / BK)).castNatToInt)),
     .assign TileDType.int [] "i_bh"
          (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref TileDType.int [] "linear")
            ((Op.ne ComparableDType.int Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat (V / BV)) (Op.constNat (K / BK))).castNatToInt
                  (Op.constInt 0)).intRequire
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat (V / BV)) (Op.constNat (K / BK))).castNatToInt))] ++
    ((hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d
        s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel.body.drop 13).take 2 ++
    [.forRangeInt "i_t" (Op.constNat 0).castNatToInt (Op.constNat NT).castNatToInt
        (Op.constNat 1).castNatToInt.castIntToNat
      ([.assign TileDType.blockPtr [BK, BT] "p_k" pk,
        .assign TileDType.blockPtr [BT, BV] "p_v" pv,
        .assign TileDType.blockPtr [BK, BV] "p_h"
              (Op.makeBlockPtrDynMetadata h
                (Op.add NumericDType.int Broadcast.nil
                    (Op.add NumericDType.int Broadcast.nil
                      (Op.add NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_bh")
                          (Op.ref TileDType.int [] "s_h_h"))
                        (Op.mul NumericDType.int Broadcast.nil
                          (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_t")
                            (Op.constNat K).castNatToInt)
                          (Op.constNat V).castNatToInt))
                      (Op.mul NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_k")
                          (Op.constNat BK).castNatToInt)
                        (Op.ref TileDType.int [] "s_h_t")))
                    (Op.mul NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_v")
                        (Op.constNat BV).castNatToInt)
                      (Op.ref TileDType.int [] "s_h_d"))).castIntToNat
                [BK, BV] [BK, BV]
                [(Op.ref TileDType.int [] "s_h_t").castIntToNat, (Op.ref TileDType.int [] "s_h_d").castIntToNat]
                [Op.constNat 0, Op.constNat 0]),
        .store history.toTileDType [BK, BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [BK, BV] "p_h") [0, 1]) vh .none] ++
       ((hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d
        s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel.body |> (loopBodyAt · 15)).drop 4),
     .ifThen (Op.constBool SFS)
        [.assign TileDType.blockPtr [BK, BV] "p_h"
              (Op.makeBlockPtrDyn ht
                (Op.add NumericDType.int Broadcast.nil
                    (Op.add NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_bh")
                          (Op.constNat K).castNatToInt)
                        (Op.constNat V).castNatToInt)
                      (Op.mul NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_k")
                          (Op.constNat BK).castNatToInt)
                        (Op.constNat V).castNatToInt))
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_v")
                      (Op.constNat BV).castNatToInt)).castIntToNat
                [BK, BV] [BK, BV] [V, 1] [0, 0]),
          .store out_dtype.toTileDType [BK, BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [BK, BV] "p_h") [0, 1]) vf .none]] ∧
    keepsStmts hX (((hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d
        s_v_h s_v_t s_v_d s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel.body.drop 13).take 2)
      = Bool.true ∧
    keepsStmts hX ((loopBodyAt (hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d
        s_v_h s_v_t s_v_d s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel.body 15).drop 4)
      = Bool.true :=
  ⟨_, _, _, _, rfl, rfl, rfl⟩


/-- Values of the history-store address registers in program `ℓ`. -/
def hInv (NV NK s_h_h s_h_t s_h_d ℓ : Nat) (s : BlockState) : Prop :=
  s.regs .int [] "i_v" = some (Tile.scalar ((ℓ % NV : Nat) : Int)) ∧
  s.regs .int [] "i_k" = some (Tile.scalar ((ℓ / NV % NK : Nat) : Int)) ∧
  s.regs .int [] "i_bh" = some (Tile.scalar ((ℓ / (NV * NK) : Nat) : Int)) ∧
  s.regs .int [] "s_h_h" = some (Tile.scalar ((s_h_h : Nat) : Int)) ∧
  s.regs .int [] "s_h_t" = some (Tile.scalar ((s_h_t : Nat) : Int)) ∧
  s.regs .int [] "s_h_d" = some (Tile.scalar ((s_h_d : Nat) : Int))

theorem hInv_of_keeps {NV NK s_h_h s_h_t s_h_d ℓ : Nat} {s t : BlockState}
    (hk : Keeps hX s t) (hs : hInv NV NK s_h_h s_h_t s_h_d ℓ s) :
    hInv NV NK s_h_h s_h_t s_h_d ℓ t := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hs
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (rw [hk.2.2.2.2 _ (by simp [hX])]; assumption)

theorem hBase_int (K V BK BV NV NK s_h_h s_h_t s_h_d ℓ it : Nat) :
    Int.toNat (NumericDType.int.add
      (NumericDType.int.add
        (NumericDType.int.add (NumericDType.int.mul ((ℓ / (NV * NK) : Nat) : Int) (s_h_h : Int))
          (NumericDType.int.mul (NumericDType.int.mul (it : Int) (K : Int)) (V : Int)))
        (NumericDType.int.mul (NumericDType.int.mul ((ℓ / NV % NK : Nat) : Int) (BK : Int)) (s_h_t : Int)))
      (NumericDType.int.mul (NumericDType.int.mul ((ℓ % NV : Nat) : Int) (BV : Int)) (s_h_d : Int))) =
    hBase K V BK BV NV NK s_h_h s_h_t s_h_d ℓ it := by
  simp only [NumericDType.add, NumericDType.mul, hBase]
  apply toNat_of_eq
  push_cast
  ring

/-- One iteration of the history loop writes one history tile and keeps the
address registers. -/
theorem h_iter {d : FloatDType} (h ht : RegionName) (s_h_h s_h_t s_h_d K V BK BT BV NT : Nat)
    (SFS : Bool) (ℓ : Nat) (pk : Op .blockPtr [BK, BT]) (pv : Op .blockPtr [BT, BV])
    (vh : Op d.toTileDType [BK, BV]) (rest : List Stmt) (hk : keepsStmts hX rest = Bool.true)
    (cur : Int) (h0 : 0 ≤ cur) (hlt : cur < NT) (s t : BlockState)
    (hs : hInv (V / BV) (K / BK) s_h_h s_h_t s_h_d ℓ s)
    (hrun : stepStmts
      ([.assign TileDType.blockPtr [BK, BT] "p_k" pk,
        .assign TileDType.blockPtr [BT, BV] "p_v" pv,
        .assign TileDType.blockPtr [BK, BV] "p_h"
              (Op.makeBlockPtrDynMetadata h
                (Op.add NumericDType.int Broadcast.nil
                    (Op.add NumericDType.int Broadcast.nil
                      (Op.add NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_bh")
                          (Op.ref TileDType.int [] "s_h_h"))
                        (Op.mul NumericDType.int Broadcast.nil
                          (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_t")
                            (Op.constNat K).castNatToInt)
                          (Op.constNat V).castNatToInt))
                      (Op.mul NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_k")
                          (Op.constNat BK).castNatToInt)
                        (Op.ref TileDType.int [] "s_h_t")))
                    (Op.mul NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_v")
                        (Op.constNat BV).castNatToInt)
                      (Op.ref TileDType.int [] "s_h_d"))).castIntToNat
                [BK, BV] [BK, BV]
                [(Op.ref TileDType.int [] "s_h_t").castIntToNat, (Op.ref TileDType.int [] "s_h_d").castIntToNat]
                [Op.constNat 0, Op.constNat 0]),
        .store d.toTileDType [BK, BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [BK, BV] "p_h") [0, 1]) vh .none] ++ rest)
      (s.setReg "i_t" .int [] (Tile.scalar cur)) = some t) :
    hInv (V / BV) (K / BK) s_h_h s_h_t s_h_d ℓ t ∧
      BlockState.WriteWithin (hFoot h ht s_h_h s_h_t s_h_d K V BK BV NT SFS ℓ) s t := by
  obtain ⟨u, hu, hr⟩ := stepStmts.append_some_iff.mp hrun
  have hkr := keeps_stmts hX rest u t hk hr
  obtain ⟨u1, hu1, g1⟩ := cons_inv hu
  obtain ⟨x1, -, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, g2⟩ := cons_inv g1
  obtain ⟨x2, -, rfl⟩ := assign_inv hu2
  obtain ⟨u3, hu3, g3⟩ := cons_inv g2
  obtain ⟨x3, hx3, rfl⟩ := assign_inv hu3
  have h4 := single_run g3
  clear hrun hu hu1 hu2 hu3 g1 g2 g3
  obtain ⟨hv, hkk, hbh, hsh, hst, hsd⟩ := hs
  obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le h0
  simp [evalOp, BlockState.setReg, hv, hkk, hbh, hsh, hst, hsd] at hx3
  subst hx3
  have hreg := store_blockPtr_regs _ _ _ h4
  obtain ⟨ptrs, hp, hw⟩ := store_blockPtr_writeWithin _ _ _ h4
  simp [BlockState.setReg] at hp
  subst hp
  refine ⟨hInv_of_keeps hkr ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [hreg, BlockState.setReg, hv, hkk, hbh, hsh, hst, hsd]
  · intro r o hno
    rw [hkr.1, ← hw r o ?_]
    · simp [BlockState.setReg]
    · rintro ⟨i, -, he⟩
      apply hno
      simp at he
      obtain ⟨rfl, rfl⟩ := he
      left
      refine ⟨rfl, n, i.1.val, i.2.1.val, by omega, i.1.isLt, i.2.1.isLt, ?_⟩
      congr 2


theorem htBase_int (K V BK BV NV NK ℓ : Nat) :
    Int.toNat (NumericDType.int.add
      (NumericDType.int.add
        (NumericDType.int.mul (NumericDType.int.mul ((ℓ / (NV * NK) : Nat) : Int) (K : Int)) (V : Int))
        (NumericDType.int.mul (NumericDType.int.mul ((ℓ / NV % NK : Nat) : Int) (BK : Int)) (V : Int)))
      (NumericDType.int.mul ((ℓ % NV : Nat) : Int) (BV : Int))) =
    htBase K V BK BV NV NK ℓ := by
  simp only [NumericDType.add, NumericDType.mul, htBase]
  apply toNat_of_eq
  push_cast
  ring

/-- The final-state branch writes at most the final-state tile. -/
theorem h_final {d : FloatDType} (h ht : RegionName) (s_h_h s_h_t s_h_d K V BK BV NT : Nat)
    (SFS : Bool) (ℓ : Nat) (vf : Op d.toTileDType [BK, BV]) (s t : BlockState)
    (hs : hInv (V / BV) (K / BK) s_h_h s_h_t s_h_d ℓ s)
    (hrun : stepStmt (.ifThen (Op.constBool SFS)
        [.assign TileDType.blockPtr [BK, BV] "p_h"
              (Op.makeBlockPtrDyn ht
                (Op.add NumericDType.int Broadcast.nil
                    (Op.add NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_bh")
                          (Op.constNat K).castNatToInt)
                        (Op.constNat V).castNatToInt)
                      (Op.mul NumericDType.int Broadcast.nil
                        (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_k")
                          (Op.constNat BK).castNatToInt)
                        (Op.constNat V).castNatToInt))
                    (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_v")
                      (Op.constNat BV).castNatToInt)).castIntToNat
                [BK, BV] [BK, BV] [V, 1] [0, 0]),
          .store d.toTileDType [BK, BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [BK, BV] "p_h") [0, 1]) vf .none]) s = some t) :
    BlockState.WriteWithin (hFoot h ht s_h_h s_h_t s_h_d K V BK BV NT SFS ℓ) s t := by
  obtain ⟨cv, hcv, ⟨hct, h6⟩ | ⟨-, rfl⟩⟩ := ifThen_inv hrun
  · simp [evalOp] at hcv
    subst hcv
    obtain ⟨u1, hu1, g1⟩ := cons_inv h6
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu1
    have h4 := single_run g1
    obtain ⟨hv, hkk, hbh, -, -, -⟩ := hs
    simp [evalOp, hv, hkk, hbh] at hx1
    subst hx1
    obtain ⟨ptrs, hp, hw⟩ := store_blockPtr_writeWithin _ _ _ h4
    simp [BlockState.setReg] at hp
    subst hp
    intro r o hno
    rw [← hw r o ?_]
    · simp [BlockState.setReg]
    · rintro ⟨i, -, he⟩
      apply hno
      simp at he
      obtain ⟨rfl, rfl⟩ := he
      right
      refine ⟨by simpa using hct, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, ?_⟩
      congr 2
  · exact BlockState.writeWithin_refl _ _

open VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource in
/-- Row `chunk_gated_attention`, kernel `chunk_gated_abc_fwd_kernel_h`: a
successful run of program `idx` changes memory only inside `hFoot` of its
linear index `idx + PROGRAM_BASE`. Requires `BV ≤ V` and `BK ≤ K` so that the
`//` and `%` divisors are nonzero. Structural only; no floating-point value is
claimed. -/
theorem h_frame (dot gate history dtype out_dtype : FloatDType) (k v g h h0 ht : RegionName)
    (s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d s_h_h s_h_t s_h_d T K V BT BK BV NT PB G : Nat)
    (GATEK UIS SFS : Bool) (hNV : 0 < V / BV) (hNK : 0 < K / BK)
    (idx : GridIndex (grid1D G)) (st t : BlockState)
    (hx : exec (hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d
        s_v_h s_v_t s_v_d s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel
      (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ hFoot h ht s_h_h s_h_t s_h_d K V BK BV NT SFS (idx.toPids 0 + PB) (r, o) →
      t.mem r o = st.mem r o := by
  obtain ⟨pk, pv, vh, vf, hb, hk1, hk2⟩ := h_shape dot gate history dtype out_dtype
    k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d s_h_h s_h_t s_h_d T K V BT BK BV NT PB GATEK UIS SFS
  unfold exec at hx
  rw [hb] at hx
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post hk1 hx
  clear hx hb
  iterate 10
    obtain ⟨_, hu, h1⟩ := cons_inv h1
    obtain ⟨_, hv, rfl⟩ := assign_inv hu
    simp [evalOp] at hv
    subst hv
    clear hu
  have hpid : (st.withGridIndex idx).pids 0 = idx.toPids 0 := by
    simp [BlockState.withGridIndex]
  obtain ⟨_, hu, h1⟩ := cons_inv h1
  obtain ⟨xv, hxv, rfl⟩ := assign_inv hu
  obtain ⟨_, hu', h1⟩ := cons_inv h1
  obtain ⟨xk, hxk, rfl⟩ := assign_inv hu'
  obtain ⟨_, hu'', h1⟩ := cons_inv h1
  obtain ⟨xb, hxb, rfl⟩ := assign_inv hu''
  simp at h1
  subst h1
  clear hu hu' hu''
  rw [eval_tmod (x := idx.toPids 0 + PB) (c := V / BV)
    (by simp [BlockState.setReg, hpid]; rfl) (by simp [evalOp]) hNV] at hxv
  rw [eval_tmod (x := (idx.toPids 0 + PB) / (V / BV)) (c := K / BK)
    (eval_tdiv (x := idx.toPids 0 + PB) (c := V / BV)
      (by simp [BlockState.setReg, hpid]; rfl) (by simp [evalOp]) hNV)
    (by simp [evalOp]) hNK] at hxk
  rw [eval_tdiv (x := idx.toPids 0 + PB) (c := V / BV * (K / BK))
    (by simp [BlockState.setReg, hpid]; rfl)
    (by simp [evalOp, NumericDType.mul]) (Nat.mul_pos hNV hNK)] at hxb
  simp only [Option.some.injEq] at hxv hxk hxb
  subst hxv hxk hxb
  have hs2 : hInv (V / BV) (K / BK) s_h_h s_h_t s_h_d (idx.toPids 0 + PB) s2 :=
    hInv_of_keeps hk (by refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg])
  obtain ⟨u, hu, hf⟩ := cons_inv h2
  have hf' := single_run hf
  clear h2 hf
  rw [stepForRangeIntAux.forRangeInt_unfold] at hu
  simp [evalOp] at hu
  obtain ⟨hsu, hwu⟩ := framed_forRangeIntAux (Inv := hInv (V / BV) (K / BK) s_h_h s_h_t s_h_d (idx.toPids 0 + PB))
    0 (fun cur h0 hlt s t hs hr => h_iter h ht s_h_h s_h_t s_h_d K V BK BT BV NT SFS _ pk pv vh _ hk2 cur h0 hlt s t hs hr)
    0 le_rfl s2 u hs2 hu
  have hwf := h_final h ht s_h_h s_h_t s_h_d K V BK BV NT SFS _ vf u t hsu hf'
  intro r o hno
  rw [← hwf r o hno, ← hwu r o hno, hk.1]
  simp [BlockState.setReg]


/-! ### Linear-index decomposition -/

/-- `ℓ` is recovered from its three mixed-radix digits. -/
theorem lin3 (ℓ A B : Nat) : ℓ = ℓ / (A * B) * (A * B) + ℓ / A % B * A + ℓ % A := by
  have h1 := Nat.div_add_mod ℓ A
  have h2 := Nat.div_add_mod (ℓ / A) B
  rw [Nat.div_div_eq_div_mul] at h2
  nlinarith [h1, h2]

/-- Digit `j * BT + r` with `j < N`, `r < BT` stays below `N * BT ≤ T`. -/
theorem digit_lt {j r N BT T : Nat} (hj : j < N) (hr : r < BT) (hT : N * BT ≤ T) :
    j * BT + r < T :=
  calc j * BT + r < j * BT + BT := by omega
    _ = (j + 1) * BT := by rw [Nat.succ_mul]
    _ ≤ N * BT := Nat.mul_le_mul_right _ hj
    _ ≤ T := hT

/-! ### Row `chunk_gated_attention`: footprint facts -/

/-- With the caller's contiguous `[BH, T, S]` strides, distinct linear programs
write disjoint tiles of the cumulative-gate output. -/
theorem cum_foot_disjoint {o : RegionName} {T S BT BS BH ℓ ℓ' : Nat} (hne : ℓ ≠ ℓ')
    (a : MemCellAddr) :
    cumFoot o (T * S) S 1 T S BT BS BH ℓ a → cumFoot o (T * S) S 1 T S BT BS BH ℓ' a → False := by
  rintro ⟨-, hl, r, c, hr, hc, ha⟩ ⟨-, hl', r', c', hr', hc', ha'⟩
  have hNS : 0 < S / BS := by
    rcases Nat.eq_zero_or_pos (S / BS) with h | h
    · rw [h, Nat.mul_zero] at hl; omega
    · exact h
  have hNT : 0 < T / BT := by
    rcases Nat.eq_zero_or_pos (T / BT) with h | h
    · rw [h, Nat.mul_zero, Nat.zero_mul] at hl; omega
    · exact h
  have hTT : T / BT * BT ≤ T := Nat.div_mul_le_self T BT
  have hSS : S / BS * BS ≤ S := Nat.div_mul_le_self S BS
  have e : ℓ / (S / BS * (T / BT)) * (T * S) + (ℓ / (S / BS) % (T / BT) * BT + r) * S +
        (ℓ % (S / BS) * BS + c) =
      ℓ' / (S / BS * (T / BT)) * (T * S) + (ℓ' / (S / BS) % (T / BT) * BT + r') * S +
        (ℓ' % (S / BS) * BS + c') := by
    have := ha.symm.trans ha'
    simp only [cumBase] at this
    nlinarith [this]
  obtain ⟨e0, e1, e2⟩ := bhd_inj (H := T) (D := S)
    (digit_lt (Nat.mod_lt _ hNT) hr hTT) (digit_lt (Nat.mod_lt _ hNS) hc hSS)
    (digit_lt (Nat.mod_lt _ hNT) hr' hTT) (digit_lt (Nat.mod_lt _ hNS) hc' hSS) e
  obtain ⟨e1, -⟩ := mr_inj hr hr' e1
  obtain ⟨e2, -⟩ := mr_inj hc hc' e2
  apply hne
  rw [lin3 ℓ (S / BS) (T / BT), lin3 ℓ' (S / BS) (T / BT), e0, e1, e2]

theorem cum_foot_inBounds {o : RegionName} {T S BT BS BH ℓ : Nat} (a : MemCellAddr)
    (ha : cumFoot o (T * S) S 1 T S BT BS BH ℓ a) : a.1 = o ∧ a.2 < BH * (T * S) := by
  obtain ⟨h1, hl, r, c, hr, hc, ha⟩ := ha
  refine ⟨h1, ?_⟩
  have hNS : 0 < S / BS := by
    rcases Nat.eq_zero_or_pos (S / BS) with h | h
    · rw [h, Nat.mul_zero] at hl; omega
    · exact h
  have hNT : 0 < T / BT := by
    rcases Nat.eq_zero_or_pos (T / BT) with h | h
    · rw [h, Nat.mul_zero, Nat.zero_mul] at hl; omega
    · exact h
  have hq : ℓ / (S / BS * (T / BT)) < BH := by
    rw [Nat.div_lt_iff_lt_mul (Nat.mul_pos hNS hNT)]
    calc ℓ < BH * (T / BT) * (S / BS) := hl
      _ = BH * (S / BS * (T / BT)) := by ring
  have e : a.2 = ℓ / (S / BS * (T / BT)) * (T * S) + (ℓ / (S / BS) % (T / BT) * BT + r) * S +
        (ℓ % (S / BS) * BS + c) := by
    rw [ha]; simp only [cumBase]; ring
  rw [e]
  exact bhd_lt hq (digit_lt (Nat.mod_lt _ hNT) hr (Nat.div_mul_le_self T BT))
    (digit_lt (Nat.mod_lt _ hNS) hc (Nat.div_mul_le_self S BS))


theorem rc_lt {row col K V : Nat} (hr : row < K) (hc : col < V) : row * V + col < K * V :=
  calc row * V + col < row * V + V := by omega
    _ = (row + 1) * V := by rw [Nat.succ_mul]
    _ ≤ K * V := Nat.mul_le_mul_right _ hr

/-- Address form of a history cell. -/
theorem hist_addr (K V BK BV NV NK NT ℓ it r c : Nat) :
    hBase K V BK BV NV NK (NT * K * V) V 1 ℓ it + r * V + c * 1 =
      ℓ / (NV * NK) * (NT * (K * V)) + it * (K * V) +
        ((ℓ / NV % NK * BK + r) * V + (ℓ % NV * BV + c)) := by
  simp only [hBase]; ring

/-- Address form of a final-state cell. -/
theorem ht_addr (K V BK BV NV NK ℓ r c : Nat) :
    htBase K V BK BV NV NK ℓ + r * V + c =
      ℓ / (NV * NK) * (K * V) + (ℓ / NV % NK * BK + r) * V + (ℓ % NV * BV + c) := by
  simp only [htBase]; ring

/-- With the caller's contiguous strides (`NT * K * V`, `V`, `1`), distinct linear
programs of `chunk_gated_abc_fwd_kernel_h` write disjoint cells, provided the
history and final-state buffers are distinct. -/
theorem h_foot_disjoint {h ht : RegionName} {K V BK BV NT : Nat} {SFS : Bool} {ℓ ℓ' : Nat}
    (hreg : h ≠ ht) (hNV : 0 < V / BV) (hNK : 0 < K / BK) (hne : ℓ ≠ ℓ') (a : MemCellAddr) :
    hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS ℓ a →
      hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS ℓ' a → False := by
  have hKK : K / BK * BK ≤ K := Nat.div_mul_le_self K BK
  have hVV : V / BV * BV ≤ V := Nat.div_mul_le_self V BV
  rintro (⟨h1, it, r, c, hit, hr, hc, ha⟩ | ⟨-, h1, r, c, hr, hc, ha⟩)
    (⟨h1', it', r', c', hit', hr', hc', ha'⟩ | ⟨-, h1', r', c', hr', hc', ha'⟩)
  · rw [hist_addr] at ha ha'
    obtain ⟨e0, -, e2⟩ := bhd_inj (H := NT) (D := K * V) hit
      (rc_lt (digit_lt (Nat.mod_lt _ hNK) hr hKK) (digit_lt (Nat.mod_lt _ hNV) hc hVV)) hit'
      (rc_lt (digit_lt (Nat.mod_lt _ hNK) hr' hKK) (digit_lt (Nat.mod_lt _ hNV) hc' hVV))
      (ha.symm.trans ha')
    obtain ⟨e3, e4⟩ := mr_inj (digit_lt (Nat.mod_lt _ hNV) hc hVV)
      (digit_lt (Nat.mod_lt _ hNV) hc' hVV) e2
    obtain ⟨e3, -⟩ := mr_inj hr hr' e3
    obtain ⟨e4, -⟩ := mr_inj hc hc' e4
    apply hne
    rw [lin3 ℓ (V / BV) (K / BK), lin3 ℓ' (V / BV) (K / BK), e0, e3, e4]
  · exact hreg (h1.symm.trans h1')
  · exact hreg (h1'.symm.trans h1)
  · rw [ht_addr] at ha ha'
    obtain ⟨e0, e1, e2⟩ := bhd_inj (H := K) (D := V)
      (digit_lt (Nat.mod_lt _ hNK) hr hKK) (digit_lt (Nat.mod_lt _ hNV) hc hVV)
      (digit_lt (Nat.mod_lt _ hNK) hr' hKK) (digit_lt (Nat.mod_lt _ hNV) hc' hVV)
      (ha.symm.trans ha')
    obtain ⟨e1, -⟩ := mr_inj hr hr' e1
    obtain ⟨e2, -⟩ := mr_inj hc hc' e2
    apply hne
    rw [lin3 ℓ (V / BV) (K / BK), lin3 ℓ' (V / BV) (K / BK), e0, e1, e2]

/-- In-bounds writes of `chunk_gated_abc_fwd_kernel_h` for a launched program
`ℓ < BH * NV * NK`: history cells lie below `BH * NT * K * V`, final-state
cells below `BH * K * V`. -/
theorem h_foot_inBounds {h ht : RegionName} {K V BK BV NT BH : Nat} {SFS : Bool} {ℓ : Nat}
    (hNV : 0 < V / BV) (hNK : 0 < K / BK) (hl : ℓ < BH * (V / BV * (K / BK))) (a : MemCellAddr)
    (ha : hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS ℓ a) :
    (a.1 = h ∧ a.2 < BH * (NT * (K * V))) ∨ (a.1 = ht ∧ a.2 < BH * (K * V)) := by
  have hKK : K / BK * BK ≤ K := Nat.div_mul_le_self K BK
  have hVV : V / BV * BV ≤ V := Nat.div_mul_le_self V BV
  have hq : ℓ / (V / BV * (K / BK)) < BH := by
    rw [Nat.div_lt_iff_lt_mul (Nat.mul_pos hNV hNK)]; exact hl
  rcases ha with ⟨h1, it, r, c, hit, hr, hc, ha⟩ | ⟨-, h1, r, c, hr, hc, ha⟩
  · left
    refine ⟨h1, ?_⟩
    rw [ha, hist_addr]
    exact bhd_lt hq hit
      (rc_lt (digit_lt (Nat.mod_lt _ hNK) hr hKK) (digit_lt (Nat.mod_lt _ hNV) hc hVV))
  · right
    refine ⟨h1, ?_⟩
    rw [ha, ht_addr]
    exact bhd_lt hq (digit_lt (Nat.mod_lt _ hNK) hr hKK) (digit_lt (Nat.mod_lt _ hNV) hc hVV)


/-! ### Row `chunk_gated_attention`: structural theorems -/

theorem lin_ne {G PB : Nat} {i j : GridIndex (grid1D G)} (hij : i ≠ j) :
    i.toPids 0 + PB ≠ j.toPids 0 + PB := fun e => hij (grid1D_ext (by omega))

open VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource in
/-- Row `chunk_gated_attention`, kernel `chunk_gated_abc_fwd_kernel_cum`, as the
host launches it (strides `T * S`, `S`, `1`): write-disjointness across the
programs of one launch, in-bounds writes below `BH * T * S`, and the whole-grid
lift. Structural only; FP value waits for upstream. -/
theorem chunk_gated_attention_cum_structural (dtype out_dtype : FloatDType) (s o : RegionName)
    (T S BT BS BH PB G : Nat) (hNS : 0 < S / BS) (hNT : 0 < T / BT) (st : BlockState) :
    (∀ i j : GridIndex (grid1D G), i ≠ j → ∀ a,
      cumFoot o (T * S) S 1 T S BT BS BH (i.toPids 0 + PB) a →
      cumFoot o (T * S) S 1 T S BT BS BH (j.toPids 0 + PB) a → False) ∧
    (∀ (idx : GridIndex (grid1D G)) a, cumFoot o (T * S) S 1 T S BT BS BH (idx.toPids 0 + PB) a →
      a.1 = o ∧ a.2 < BH * (T * S)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
        (cumOriginal dtype out_dtype s o (T * S) S 1 T S BT BS BH PB).toAlgKernel (grid1D G) st F →
      ∀ r o', (∀ idx : GridIndex (grid1D G),
        ¬ cumFoot o (T * S) S 1 T S BT BS BH (idx.toPids 0 + PB) (r, o')) →
        F.mem r o' = st.mem r o') ∧
    ((∀ idx : GridIndex (grid1D G), ∃ t,
        exec (cumOriginal dtype out_dtype s o (T * S) S 1 T S BT BS BH PB).toAlgKernel
          (st.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary
          (cumOriginal dtype out_dtype s o (T * S) S 1 T S BT BS BH PB).toAlgKernel (grid1D G) st F,
        ∀ idx, (hL.frames idx).writes = cumFoot o (T * S) S 1 T S BT BS BH (idx.toPids 0 + PB)) :=
  ⟨fun _ _ hij a => cum_foot_disjoint (lin_ne hij) a,
    fun _ a => cum_foot_inBounds a,
    fun _ hL => launch_frame _
      (fun idx => cum_frame dtype out_dtype s o (T * S) S 1 T S BT BS BH PB G hNS hNT idx st) hL,
    launch_of_runs _ (fun idx => cum_frame dtype out_dtype s o (T * S) S 1 T S BT BS BH PB G hNS hNT idx st)
      (fun _ _ hij a => cum_foot_disjoint (lin_ne hij) a)⟩

open VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource in
/-- Row `chunk_gated_attention`, kernel `chunk_gated_abc_fwd_kernel_h`, as the
host launches it (history strides `NT * K * V`, `V`, `1`; distinct history and
final-state buffers): write-disjointness across the programs of one launch,
in-bounds writes for launched programs, and the whole-grid lift. The history
loop writes one tile per step and the final-state branch one tile. Structural
only; FP value waits for upstream. -/
theorem chunk_gated_attention_h_structural (dot gate history dtype out_dtype : FloatDType)
    (k v g h h0 ht : RegionName) (s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d T K V BT BK BV NT PB BH G : Nat)
    (GATEK UIS SFS : Bool) (hreg : h ≠ ht) (hNV : 0 < V / BV) (hNK : 0 < K / BK)
    (hG : PB + G ≤ BH * (V / BV * (K / BK))) (st : BlockState) :
    (∀ i j : GridIndex (grid1D G), i ≠ j → ∀ a,
      hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS (i.toPids 0 + PB) a →
      hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS (j.toPids 0 + PB) a → False) ∧
    (∀ (idx : GridIndex (grid1D G)) a, hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS (idx.toPids 0 + PB) a →
      (a.1 = h ∧ a.2 < BH * (NT * (K * V))) ∨ (a.1 = ht ∧ a.2 < BH * (K * V))) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
        (hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d
          (NT * K * V) V 1 T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel (grid1D G) st F →
      ∀ r o, (∀ idx : GridIndex (grid1D G),
        ¬ hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS (idx.toPids 0 + PB) (r, o)) →
        F.mem r o = st.mem r o) ∧
    ((∀ idx : GridIndex (grid1D G), ∃ t,
        exec (hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t
          s_v_d (NT * K * V) V 1 T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel
          (st.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary
          (hOriginalTyped dot gate history dtype out_dtype k v g h h0 ht s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d
            (NT * K * V) V 1 T K V BT BK BV NT PB GATEK UIS SFS).toAlgKernel (grid1D G) st F,
        ∀ idx, (hL.frames idx).writes =
          hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS (idx.toPids 0 + PB)) :=
  ⟨fun _ _ hij a => h_foot_disjoint hreg hNV hNK (lin_ne hij) a,
    fun idx a => h_foot_inBounds hNV hNK (by have := grid1D_pid_lt idx; omega) a,
    fun _ hL => launch_frame _ (fun idx => h_frame dot gate history dtype out_dtype k v g h h0 ht
      s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d (NT * K * V) V 1 T K V BT BK BV NT PB G GATEK UIS SFS
      hNV hNK idx st) hL,
    launch_of_runs _ (fun idx => h_frame dot gate history dtype out_dtype k v g h h0 ht
      s_k_h s_k_t s_k_d s_v_h s_v_t s_v_d (NT * K * V) V 1 T K V BT BK BV NT PB G GATEK UIS SFS
      hNV hNK idx st) (fun _ _ hij a => h_foot_disjoint hreg hNV hNK (lin_ne hij) a)⟩

/-- Row `chunk_gated_attention`, between kernels: the cumulative-gate output
and the history and final-state buffers are distinct host allocations, so the
cells the two kernels write are disjoint for every pair of programs. -/
theorem chunk_gated_attention_kernels_disjoint {o h ht : RegionName}
    (ho : o ≠ h) (hot : o ≠ ht) (T S BT BS BH K V BK BV NT : Nat) (SFS : Bool) (ℓ ℓ' : Nat)
    (a : MemCellAddr) :
    cumFoot o (T * S) S 1 T S BT BS BH ℓ a → hFoot h ht (NT * K * V) V 1 K V BK BV NT SFS ℓ' a → False := by
  rintro ⟨h1, -⟩ (⟨h2, -⟩ | ⟨-, h2, -⟩)
  · exact ho (h1.symm.trans h2)
  · exact hot (h1.symm.trans h2)

open VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource in
/-- The row's `hOriginal` is the typed kernel used above. -/
theorem hOriginal_eq (dot gate history : Storage) :
    hOriginal dot gate history = hOriginalTyped dot.dtype gate.dtype history.dtype := rfl


/-! ### Generic block-pointer tile store -/

/-- Cells of a checked 2-D block-pointer tile: lane `(r, c)` with
`o0 + r < K` and `o1 + c < V` at `base + (o0 + r) * s0 + (o1 + c) * s1`. -/
def tileFoot (R : RegionName) (base K V BK BV s0 s1 o0 o1 : Nat) : WriteFootprint :=
  fun a => a.1 = R ∧ ∃ r c, r < BK ∧ c < BV ∧ o0 + r < K ∧ o1 + c < V ∧
    a.2 = base + (o0 + r) * s0 + (o1 + c) * s1

/-- The block-pointer tile value that `tl.make_block_ptr` builds. -/
def bpTile (R : RegionName) (base K V BK BV s0 s1 o0 o1 : Nat) : Tile .blockPtr [BK, BV] :=
  ⟨fun _ => BlockPtr.mk R base [K, V] [BK, BV] [s0, s1] [o0, o1]⟩

/-- A checked store through a register holding `bpTile` writes only `tileFoot`
and changes no register. -/
theorem bp_store {d : TileDType} {BK BV : Nat} (n : RegName) (vv : Op d [BK, BV]) {s t : BlockState}
    {R : RegionName} {base K V s0 s1 o0 o1 : Nat}
    (hr : s.regs .blockPtr [BK, BV] n = some (bpTile R base K V BK BV s0 s1 o0 o1))
    (h : stepStmt (.store d [BK, BV] (.blockPtr (Op.ref .blockPtr [BK, BV] n) [0, 1]) vv .none) s = some t) :
    t.regs = s.regs ∧ BlockState.WriteWithin (tileFoot R base K V BK BV s0 s1 o0 o1) s t := by
  refine ⟨store_blockPtr_regs _ _ _ h, ?_⟩
  obtain ⟨ptrs, hp, hw⟩ := store_blockPtr_writeWithin _ _ _ h
  simp only [evalOp, hr, Option.some.injEq] at hp
  subst hp
  intro r o hno
  rw [← hw r o ?_]
  rintro ⟨i, hin, he⟩
  apply hno
  simp [bpTile] at hin he
  obtain ⟨rfl, rfl⟩ := he
  exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hin.1, hin.2, rfl⟩

theorem writeWithin_mono' {P Q : WriteFootprint} {s t : BlockState} (h : BlockState.WriteWithin P s t)
    (hPQ : ∀ a, P a → Q a) : BlockState.WriteWithin Q s t :=
  BlockState.writeWithin_mono hPQ h

/-! ### Natural-number loops with an invariant -/

theorem framed_forRangeAux {Inv : BlockState → Prop} {P : WriteFootprint} {body : List Stmt}
    {idx : RegName} {stop step : Nat}
    (hb : ∀ cur : Nat, cur < stop → ∀ s t, Inv s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t →
        Inv t ∧ BlockState.WriteWithin P s t) :
    ∀ (cur : Nat) (s t : BlockState), Inv s →
      stepForRangeAux idx cur stop step body s = some t →
        Inv t ∧ BlockState.WriteWithin P s t := by
  intro cur s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeAux.step_lt hz hlt] at h
      cases hu : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none => simp [hu] at h
      | some u =>
        simp only [hu] at h
        obtain ⟨hiu, hwu⟩ := hb cur hlt s u hs hu
        obtain ⟨hit, hwt⟩ := framed_forRangeAux hb (cur + step) u t hiu h
        exact ⟨hit, BlockState.writeWithin_trans hwu hwt⟩
    · rw [stepForRangeAux.step_ge hz (by omega)] at h
      cases h
      exact ⟨hs, BlockState.writeWithin_refl P s⟩
termination_by cur => stop - cur

/-! ### Three-dimensional grids -/

/-- Three-dimensional launch grid `(G0, G1, G2)`. -/
def grid3D (G0 G1 G2 : Nat) : Grid := ⟨[G0, G1, G2]⟩

theorem grid3D_pid_lt {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) :
    idx.toPids 0 < G0 ∧ idx.toPids 1 < G1 ∧ idx.toPids 2 < G2 := by
  refine ⟨?_, ?_, ?_⟩
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using (idx ⟨0, by simp [grid3D, Grid.rank]⟩).isLt
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using (idx ⟨1, by simp [grid3D, Grid.rank]⟩).isLt
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using (idx ⟨2, by simp [grid3D, Grid.rank]⟩).isLt

theorem grid3D_ext {G0 G1 G2 : Nat} {i j : GridIndex (grid3D G0 G1 G2)}
    (h0 : i.toPids 0 = j.toPids 0) (h1 : i.toPids 1 = j.toPids 1) (h2 : i.toPids 2 = j.toPids 2) :
    i = j := by
  funext ax
  apply Fin.ext
  rcases ax with ⟨a, ha⟩
  have ha' : a < 3 := by simpa [grid3D, Grid.rank] using ha
  interval_cases a
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h0
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h1
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h2

theorem grid3D_pids {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st : BlockState) (ax : Nat)
    (_hax : ax < 3) : (st.withGridIndex idx).pids ax = idx.toPids ax := by
  simp [BlockState.withGridIndex]

/-! ### Address injectivity for state-shaped tiles -/

/-- A cell `b * (N * (K * V)) + it * (K * V) + row * V + col` with `it < N`,
`row < K`, `col < V` determines `b`, `it`, `row` and `col`. -/
theorem state_inj {N K V b it row col b' it' row' col' : Nat} (hit : it < N) (hr : row < K)
    (hc : col < V) (hit' : it' < N) (hr' : row' < K) (hc' : col' < V)
    (e : b * (N * (K * V)) + it * (K * V) + (row * V + col) =
      b' * (N * (K * V)) + it' * (K * V) + (row' * V + col')) :
    b = b' ∧ it = it' ∧ row = row' ∧ col = col' := by
  obtain ⟨e0, e1, e2⟩ := bhd_inj (H := N) (D := K * V) hit (rc_lt hr hc) hit' (rc_lt hr' hc') e
  obtain ⟨e3, e4⟩ := mr_inj hc hc' e2
  exact ⟨e0, e1, e3, e4⟩

/-- Block-local coordinates `k * BK + r` with `r < BK` determine `k` and `r`. -/
theorem blk_inj {BK k r k' r' : Nat} (hr : r < BK) (hr' : r' < BK) (e : k * BK + r = k' * BK + r') :
    k = k' := (mr_inj hr hr' e).1


/-! ### Whole-grid structural bundle -/

/-- Write-disjointness across programs and the whole-grid lift for footprint
`Foot` of kernel `k` on grid `g`. -/
def GridStructural (k : Kernel) (g : Grid) (Foot : GridIndex g → WriteFootprint) (s : BlockState) : Prop :=
  (∀ i j : GridIndex g, i ≠ j → ∀ a, Foot i a → Foot j a → False) ∧
  (∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ Foot idx (r, o)) → F.mem r o = s.mem r o) ∧
  ((∀ idx : GridIndex g, ∃ t, exec k (s.withGridIndex idx) = some t) →
    ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary k g s F, ∀ idx, (hL.frames idx).writes = Foot idx)

theorem gridStructural_of {k : Kernel} {g : Grid} {Foot : GridIndex g → WriteFootprint} {s : BlockState}
    (hP : ∀ idx t, exec k (s.withGridIndex idx) = some t → ∀ r o, ¬ Foot idx (r, o) → t.mem r o = s.mem r o)
    (hD : ∀ i j, i ≠ j → ∀ a, Foot i a → Foot j a → False) : GridStructural k g Foot s :=
  ⟨hD, fun _ hL => launch_frame Foot hP hL, launch_of_runs Foot hP hD⟩

/-! ## Row `chunk_linear_attn` -/

section ChunkLinear

open VeriTile.Bench.Repairs.ChunkLinearAttn

/-- Program-id registers of the `chunk_linear_attn` kernels. -/
def clX (a b c : RegName) : List RegName := [a, b, c]

/-- The three program-id registers hold `x`, `y`, `z`. -/
def clInv (a b c : RegName) (x y z : Nat) (s : BlockState) : Prop :=
  s.regs .nat [] a = some (Tile.scalar x) ∧ s.regs .nat [] b = some (Tile.scalar y) ∧
    s.regs .nat [] c = some (Tile.scalar z)

theorem clInv_of_keeps {a b c : RegName} {x y z : Nat} {s t : BlockState}
    (hk : Keeps (clX a b c) s t) (hs : clInv a b c x y z s) : clInv a b c x y z t := by
  obtain ⟨h1, h2, h3⟩ := hs
  refine ⟨?_, ?_, ?_⟩ <;> (rw [hk.2.2.2.2 _ (by simp [clX])]; assumption)

/-- The tuple assignment `a, b, c = tl.program_id(0), tl.program_id(1), tl.program_id(2)`. -/
theorem cl_prefix {G0 G1 G2 : Nat} (a b c : RegName) (idx : GridIndex (grid3D G0 G1 G2)) (st s1 : BlockState)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c)
    (h : stepStmt (.ifThen (Op.constBool Bool.true)
      [.assign .nat [] a (Op.programId 0), .assign .nat [] b (Op.programId 1),
       .assign .nat [] c (Op.programId 2)]) (st.withGridIndex idx) = some s1) :
    s1.mem = st.mem ∧ clInv a b c (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) s1 := by
  obtain ⟨cv, hcv, ⟨-, h6⟩ | ⟨hf, -⟩⟩ := ifThen_inv h
  · obtain ⟨u1, hu1, g1⟩ := cons_inv h6
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu1
    obtain ⟨u2, hu2, g2⟩ := cons_inv g1
    obtain ⟨x2, hx2, rfl⟩ := assign_inv hu2
    have g3 := single_run g2
    obtain ⟨x3, hx3, rfl⟩ := assign_inv g3
    simp at hx1 hx2 hx3
    subst hx1 hx2 hx3
    have p0 := grid3D_pids idx st 0 (by decide)
    have p1 := grid3D_pids idx st 1 (by decide)
    have p2 := grid3D_pids idx st 2 (by decide)
    refine ⟨rfl, ?_, ?_, ?_⟩ <;>
      simp only [BlockState.setReg_same, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hab,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hac, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hbc,
        p0, p1, p2]
  · simp [evalOp] at hcv
    subst hcv
    simp at hf

/-- State-shaped footprint of program `(k, v, b)`: one checked `BK × BV` tile of
region `R` per step `it < NT` (base `b * (NT * K * V) + it * K * V`), and, when
`flag`, one checked tile of region `Rt` (base `b * K * V`). Row stride `V`. -/
def stFoot (R Rt : RegionName) (p : Parameters) (flag : Bool) (k v b : Nat) : WriteFootprint :=
  fun a => (∃ it, it < p.NT ∧ tileFoot R (b * (p.NT * p.K * p.V) + it * p.K * p.V)
      p.K p.V p.BK p.BV p.V 1 (k * p.BK) (v * p.BV) a) ∨
    (flag = Bool.true ∧ tileFoot Rt (b * p.K * p.V) p.K p.V p.BK p.BV p.V 1 (k * p.BK) (v * p.BV) a)

/-- Footprint of `chunk_linear_attn_fwd_kernel_h`: `history` per step, `final`
when `STORE_FINAL_STATE`. -/
abbrev fhFoot (p : Parameters) (SFS : Bool) (k v b : Nat) : WriteFootprint :=
  stFoot "history" "final" p SFS k v b

/-- Footprint of `chunk_linear_attn_bwd_kernel_dh`: `historyGradient` per step,
`initialGradient` when `STORE_INITIAL_GRADIENT`. -/
abbrev bhFoot (p : Parameters) (SIG : Bool) (k v b : Nat) : WriteFootprint :=
  stFoot "historyGradient" "initialGradient" p SIG k v b

theorem fh_shape (p : Parameters) (UIS SFS : Bool) :
    ∃ pk pv vh vf, (forwardH p UIS SFS).toAlgKernel.body =
    [.ifThen (Op.constBool Bool.true)
      [.assign .nat [] "i_k" (Op.programId 0), .assign .nat [] "i_v" (Op.programId 1),
       .assign .nat [] "i_bh" (Op.programId 2)]] ++
    ((forwardH p UIS SFS).toAlgKernel.body.drop 1).take 2 ++
    [.forRange "i_t" 0 p.NT 1
      ([.assign TileDType.blockPtr [p.BK, p.BT] "p_k" pk,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_v" pv,
        .assign TileDType.blockPtr [p.BK, p.BV] "p_h"
              (Op.makeBlockPtrDynOffsets "history"
                (Op.add NumericDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh")
                    (Op.constNat (p.NT * p.K * p.V)))
                  (Op.mul NumericDType.nat Broadcast.nil
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.K))
                    (Op.constNat p.V)))
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
        .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_h") [0, 1]) vh .none] ++
       (loopBodyAt (forwardH p UIS SFS).toAlgKernel.body 3).drop 4),
     .ifThen (Op.constBool SFS)
        [.assign TileDType.blockPtr [p.BK, p.BV] "p_ht"
              (Op.makeBlockPtrDynOffsets "final"
                (Op.mul NumericDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat p.K))
                  (Op.constNat p.V))
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
          .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_ht") [0, 1]) vf .none]] ∧
    keepsStmts (clX "i_k" "i_v" "i_bh") (((forwardH p UIS SFS).toAlgKernel.body.drop 1).take 2) = Bool.true ∧
    keepsStmts (clX "i_k" "i_v" "i_bh") ((loopBodyAt (forwardH p UIS SFS).toAlgKernel.body 3).drop 4)
      = Bool.true :=
  ⟨_, _, _, _, rfl, rfl, rfl⟩


theorem fh_iter (p : Parameters) (SFS : Bool) (k v b : Nat) (pk : Op .blockPtr [p.BK, p.BT])
    (pv : Op .blockPtr [p.BT, p.BV]) (vh : Op .real [p.BK, p.BV]) (rest : List Stmt)
    (hk : keepsStmts (clX "i_k" "i_v" "i_bh") rest = Bool.true)
    (cur : Nat) (hlt : cur < p.NT) (s t : BlockState) (hs : clInv "i_k" "i_v" "i_bh" k v b s)
    (hrun : stepStmts
      ([.assign TileDType.blockPtr [p.BK, p.BT] "p_k" pk,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_v" pv,
        .assign TileDType.blockPtr [p.BK, p.BV] "p_h"
              (Op.makeBlockPtrDynOffsets "history"
                (Op.add NumericDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh")
                    (Op.constNat (p.NT * p.K * p.V)))
                  (Op.mul NumericDType.nat Broadcast.nil
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.K))
                    (Op.constNat p.V)))
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
        .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_h") [0, 1]) vh .none] ++ rest)
      (s.setReg "i_t" .nat [] (Tile.scalar cur)) = some t) :
    clInv "i_k" "i_v" "i_bh" k v b t ∧ BlockState.WriteWithin (fhFoot p SFS k v b) s t := by
  obtain ⟨u, hu, hr⟩ := stepStmts.append_some_iff.mp hrun
  have hkr := keeps_stmts _ rest u t hk hr
  obtain ⟨u1, hu1, g1⟩ := cons_inv hu
  obtain ⟨x1, -, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, g2⟩ := cons_inv g1
  obtain ⟨x2, -, rfl⟩ := assign_inv hu2
  obtain ⟨u3, hu3, g3⟩ := cons_inv g2
  obtain ⟨x3, hx3, rfl⟩ := assign_inv hu3
  have h4 := single_run g3
  clear hrun hu hu1 hu2 hu3 g1 g2 g3
  obtain ⟨h1, h2, h3⟩ := hs
  simp [evalOp, BlockState.setReg, h1, h2, h3, NumericDType.add, NumericDType.mul] at hx3
  subst hx3
  obtain ⟨hreg, hw⟩ := bp_store (R := "history") (base := b * (p.NT * p.K * p.V) + cur * p.K * p.V)
    (K := p.K) (V := p.V) (s0 := p.V) (s1 := 1) (o0 := k * p.BK) (o1 := v * p.BV) "p_h" vh
    (by simp [BlockState.setReg, bpTile]) h4
  refine ⟨clInv_of_keeps hkr ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩ <;> simp [hreg, BlockState.setReg, h1, h2, h3]
  · intro r o hno
    rw [hkr.1, ← hw r o (fun ha => hno (Or.inl ⟨cur, hlt, ha⟩))]
    rfl


theorem fh_final (p : Parameters) (SFS : Bool) (k v b : Nat) (vf : Op .real [p.BK, p.BV]) (s t : BlockState)
    (hs : clInv "i_k" "i_v" "i_bh" k v b s)
    (hrun : stepStmt (.ifThen (Op.constBool SFS)
        [.assign TileDType.blockPtr [p.BK, p.BV] "p_ht"
              (Op.makeBlockPtrDynOffsets "final"
                (Op.mul NumericDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat p.K))
                  (Op.constNat p.V))
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
          .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_ht") [0, 1]) vf .none]) s = some t) :
    BlockState.WriteWithin (fhFoot p SFS k v b) s t := by
  obtain ⟨cv, hcv, ⟨hct, h6⟩ | ⟨-, rfl⟩⟩ := ifThen_inv hrun
  · simp [evalOp] at hcv
    subst hcv
    obtain ⟨u1, hu1, g1⟩ := cons_inv h6
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu1
    have h4 := single_run g1
    obtain ⟨h1, h2, h3⟩ := hs
    simp [evalOp, h1, h2, h3, NumericDType.mul] at hx1
    subst hx1
    obtain ⟨-, hw⟩ := bp_store (R := "final") (base := b * p.K * p.V)
      (K := p.K) (V := p.V) (s0 := p.V) (s1 := 1) (o0 := k * p.BK) (o1 := v * p.BV) "p_ht" vf
      (by simp [BlockState.setReg, bpTile]) h4
    intro r o hno
    rw [← hw r o (fun ha => hno (Or.inr ⟨by simpa using hct, ha⟩))]
    rfl
  · exact BlockState.writeWithin_refl _ _

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_fwd_kernel_h`: a
successful run of program `(k, v, b)` changes memory only inside `fhFoot`.
Structural only; FP value waits for upstream. -/
theorem fh_frame (p : Parameters) (UIS SFS : Bool) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2))
    (st t : BlockState) (hx : exec (forwardH p UIS SFS).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ fhFoot p SFS (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o) →
      t.mem r o = st.mem r o := by
  obtain ⟨pk, pv, vh, vf, hb, hk1, hk2⟩ := fh_shape p UIS SFS
  unfold exec at hx
  rw [hb] at hx
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post hk1 hx
  obtain ⟨hm1, hi1⟩ := cl_prefix "i_k" "i_v" "i_bh" idx st s1 (by decide) (by decide) (by decide)
    (single_run h1)
  obtain ⟨u, hu, hf⟩ := cons_inv h2
  have hf' := single_run hf
  rw [stepForRangeAux.forRange_unfold] at hu
  obtain ⟨hsu, hwu⟩ := framed_forRangeAux
    (fun cur hlt s t hs hr => fh_iter p SFS _ _ _ pk pv vh _ hk2 cur hlt s t hs hr)
    0 s2 u (clInv_of_keeps hk hi1) hu
  have hwf := fh_final p SFS _ _ _ vf u t hsu hf'
  intro r o hno
  rw [← hwf r o hno, ← hwu r o hno, hk.1, hm1]


/-- Footprint of program `(v, t, b)` of `chunk_linear_attn_fwd_kernel_o`: the
checked `BT × BV` tile of `output` at rows `t * BT`, columns `v * BV` of head
`b` (row stride `V`, head stride `T * V`). -/
def foFoot (p : Parameters) (v t b : Nat) : WriteFootprint :=
  tileFoot "output" (b * (p.T * p.V)) p.T p.V p.BT p.BV p.V 1 (t * p.BT) (v * p.BV)

theorem fo_shape (p : Parameters) (scale : ℝ) :
    ∃ vo, (forwardO p scale).toAlgKernel.body =
    [.ifThen (Op.constBool Bool.true)
      [.assign .nat [] "i_v" (Op.programId 0), .assign .nat [] "i_t" (Op.programId 1),
       .assign .nat [] "i_bh" (Op.programId 2)]] ++
    ((forwardO p scale).toAlgKernel.body.drop 1).take 7 ++
    [.assign TileDType.blockPtr [p.BT, p.BV] "p_o"
          (Op.makeBlockPtrDynOffsets "output"
            (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat (p.T * p.V)))
            [p.T, p.V] [p.BT, p.BV] [p.V, 1]
            [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.BT),
              Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)])] ++
    ((forwardO p scale).toAlgKernel.body.drop 9).take 2 ++
    [.store TileDType.real [p.BT, p.BV] (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BT, p.BV] "p_o") [0, 1])
        vo .none] ∧
    keepsStmts (clX "i_v" "i_t" "i_bh") (((forwardO p scale).toAlgKernel.body.drop 1).take 7) = Bool.true ∧
    keepsStmts ["p_o"] (((forwardO p scale).toAlgKernel.body.drop 9).take 2) = Bool.true :=
  ⟨_, rfl, rfl, rfl⟩

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_fwd_kernel_o`: a
successful run of program `(v, t, b)` changes memory only inside `foFoot`.
Structural only; FP value waits for upstream. -/
theorem fo_frame (p : Parameters) (scale : ℝ) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2))
    (st t : BlockState) (hx : exec (forwardO p scale).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ foFoot p (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o) →
      t.mem r o = st.mem r o := by
  obtain ⟨vo, hb, hk1, hk2⟩ := fo_shape p scale
  unfold exec at hx
  rw [hb] at hx
  obtain ⟨s3, s4, h3, hk', h4⟩ := split_run hk2 hx
  obtain ⟨s2, h2, hpo⟩ := stepStmts.append_some_iff.mp h3
  obtain ⟨s1, h1, hmid⟩ := stepStmts.append_some_iff.mp h2
  have hk := keeps_stmts _ _ s1 s2 hk1 hmid
  obtain ⟨hm1, hi1⟩ := cl_prefix "i_v" "i_t" "i_bh" idx st s1 (by decide) (by decide) (by decide)
    (single_run h1)
  obtain ⟨r1, r2, r3⟩ := clInv_of_keeps hk hi1
  obtain ⟨x, hx, rfl⟩ := assign_inv (single_run hpo)
  simp [evalOp, r1, r2, r3, NumericDType.mul] at hx
  subst hx
  obtain ⟨-, hw⟩ := bp_store (R := "output") (base := idx.toPids 2 * (p.T * p.V))
    (K := p.T) (V := p.V) (s0 := p.V) (s1 := 1) (o0 := idx.toPids 1 * p.BT) (o1 := idx.toPids 0 * p.BV)
    "p_o" vo (by rw [hk'.2.2.2.2 "p_o" (by simp)]; simp [BlockState.setReg, bpTile]) h4
  intro r o hno
  rw [← hw r o hno, hk'.1, BlockState.setReg_mem, hk.1, hm1]


theorem bh_shape (p : Parameters) (scale : ℝ) (UFG SIG : Bool) :
    ∃ pq pdo vh vf, (backwardH p scale UFG SIG).toAlgKernel.body =
    [.ifThen (Op.constBool Bool.true)
      [.assign .nat [] "i_k" (Op.programId 0), .assign .nat [] "i_v" (Op.programId 1),
       .assign .nat [] "i_bh" (Op.programId 2)]] ++
    ((backwardH p scale UFG SIG).toAlgKernel.body.drop 1).take 2 ++
    [.forRangeInt "__rev_i_t"
        (Op.sub NumericDType.int Broadcast.nil (Op.constInt 0)
          (Op.sub NumericDType.int Broadcast.nil (Op.constInt (Int.ofNat p.NT)) (Op.constInt 1)))
        (Op.constInt 1) (Op.constNat 1)
      ([.assign TileDType.int [] "i_t"
          (Op.sub NumericDType.int Broadcast.nil (Op.constInt 0) (Op.ref TileDType.int [] "__rev_i_t")),
        .assign TileDType.blockPtr [p.BK, p.BT] "p_q" pq,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_do" pdo,
        .assign TileDType.blockPtr [p.BK, p.BV] "p_dh"
              (Op.makeBlockPtrDynOffsets "historyGradient"
                (Op.add NumericDType.int Broadcast.nil
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh")
                        (Op.constNat (p.NT * p.K * p.V))).castNatToInt
                    (Op.mul NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_t")
                        (Op.constNat p.K).castNatToInt)
                      (Op.constNat p.V).castNatToInt)).castIntToNat
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
        .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_dh") [0, 1]) vh .none] ++
       (loopBodyAt (backwardH p scale UFG SIG).toAlgKernel.body 3).drop 5),
     .ifThen (Op.constBool SIG)
        [.assign TileDType.blockPtr [p.BK, p.BV] "p_dh0"
              (Op.makeBlockPtrDynOffsets "initialGradient"
                (Op.mul NumericDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat p.K))
                  (Op.constNat p.V))
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
          .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_dh0") [0, 1]) vf .none]] ∧
    keepsStmts (clX "i_k" "i_v" "i_bh") (((backwardH p scale UFG SIG).toAlgKernel.body.drop 1).take 2)
      = Bool.true ∧
    keepsStmts (clX "i_k" "i_v" "i_bh") ((loopBodyAt (backwardH p scale UFG SIG).toAlgKernel.body 3).drop 5)
      = Bool.true :=
  ⟨_, _, _, _, rfl, rfl, rfl⟩

theorem bh_iter (p : Parameters) (SIG : Bool) (k v b : Nat) (pq : Op .blockPtr [p.BK, p.BT])
    (pdo : Op .blockPtr [p.BT, p.BV]) (vh : Op .real [p.BK, p.BV]) (rest : List Stmt)
    (hk : keepsStmts (clX "i_k" "i_v" "i_bh") rest = Bool.true)
    (cur : Int) (hlo : 0 - ((p.NT : Int) - 1) ≤ cur) (hlt : cur < 1) (s t : BlockState)
    (hs : clInv "i_k" "i_v" "i_bh" k v b s)
    (hrun : stepStmts
      ([.assign TileDType.int [] "i_t"
          (Op.sub NumericDType.int Broadcast.nil (Op.constInt 0) (Op.ref TileDType.int [] "__rev_i_t")),
        .assign TileDType.blockPtr [p.BK, p.BT] "p_q" pq,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_do" pdo,
        .assign TileDType.blockPtr [p.BK, p.BV] "p_dh"
              (Op.makeBlockPtrDynOffsets "historyGradient"
                (Op.add NumericDType.int Broadcast.nil
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh")
                        (Op.constNat (p.NT * p.K * p.V))).castNatToInt
                    (Op.mul NumericDType.int Broadcast.nil
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "i_t")
                        (Op.constNat p.K).castNatToInt)
                      (Op.constNat p.V).castNatToInt)).castIntToNat
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
        .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_dh") [0, 1]) vh .none] ++ rest)
      (s.setReg "__rev_i_t" .int [] (Tile.scalar cur)) = some t) :
    clInv "i_k" "i_v" "i_bh" k v b t ∧ BlockState.WriteWithin (bhFoot p SIG k v b) s t := by
  obtain ⟨u, hu, hr⟩ := stepStmts.append_some_iff.mp hrun
  have hkr := keeps_stmts _ rest u t hk hr
  obtain ⟨u0, hu0, g0⟩ := cons_inv hu
  obtain ⟨x0, hx0, rfl⟩ := assign_inv hu0
  obtain ⟨u1, hu1, g1⟩ := cons_inv g0
  obtain ⟨x1, -, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, g2⟩ := cons_inv g1
  obtain ⟨x2, -, rfl⟩ := assign_inv hu2
  obtain ⟨u3, hu3, g3⟩ := cons_inv g2
  obtain ⟨x3, hx3, rfl⟩ := assign_inv hu3
  have h4 := single_run g3
  clear hrun hu hu0 hu1 hu2 hu3 g0 g1 g2 g3
  obtain ⟨n, hn⟩ : ∃ n : Nat, -cur = (n : Int) := ⟨(-cur).toNat, by omega⟩
  have hnt : n < p.NT := by omega
  simp [evalOp] at hx0
  subst hx0
  obtain ⟨h1, h2, h3⟩ := hs
  simp [evalOp, BlockState.setReg, h1, h2, h3, NumericDType.add, NumericDType.mul, NumericDType.sub] at hx3
  subst hx3
  obtain ⟨hreg, hw⟩ := bp_store (R := "historyGradient") (base := b * (p.NT * p.K * p.V) + n * p.K * p.V)
    (K := p.K) (V := p.V) (s0 := p.V) (s1 := 1) (o0 := k * p.BK) (o1 := v * p.BV) "p_dh" vh
    (by
      simp [BlockState.setReg, bpTile]
      funext _
      congr 1
      apply toNat_of_eq
      rw [show cur = -(n : Int) by omega]
      push_cast
      ring) h4
  refine ⟨clInv_of_keeps hkr ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩ <;> simp [hreg, BlockState.setReg, h1, h2, h3]
  · intro r o hno
    rw [hkr.1, ← hw r o (fun ha => hno (Or.inl ⟨n, hnt, ha⟩))]
    rfl

theorem bh_final (p : Parameters) (SIG : Bool) (k v b : Nat) (vf : Op .real [p.BK, p.BV]) (s t : BlockState)
    (hs : clInv "i_k" "i_v" "i_bh" k v b s)
    (hrun : stepStmt (.ifThen (Op.constBool SIG)
        [.assign TileDType.blockPtr [p.BK, p.BV] "p_dh0"
              (Op.makeBlockPtrDynOffsets "initialGradient"
                (Op.mul NumericDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat p.K))
                  (Op.constNat p.V))
                [p.K, p.V] [p.BK, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)]),
          .store TileDType.real [p.BK, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BK, p.BV] "p_dh0") [0, 1]) vf .none]) s = some t) :
    BlockState.WriteWithin (bhFoot p SIG k v b) s t := by
  obtain ⟨cv, hcv, ⟨hct, h6⟩ | ⟨-, rfl⟩⟩ := ifThen_inv hrun
  · simp [evalOp] at hcv
    subst hcv
    obtain ⟨u1, hu1, g1⟩ := cons_inv h6
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu1
    have h4 := single_run g1
    obtain ⟨h1, h2, h3⟩ := hs
    simp [evalOp, h1, h2, h3, NumericDType.mul] at hx1
    subst hx1
    obtain ⟨-, hw⟩ := bp_store (R := "initialGradient") (base := b * p.K * p.V)
      (K := p.K) (V := p.V) (s0 := p.V) (s1 := 1) (o0 := k * p.BK) (o1 := v * p.BV) "p_dh0" vf
      (by simp [BlockState.setReg, bpTile]) h4
    intro r o hno
    rw [← hw r o (fun ha => hno (Or.inr ⟨by simpa using hct, ha⟩))]
    rfl
  · exact BlockState.writeWithin_refl _ _

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_bwd_kernel_dh`: a
successful run of program `(k, v, b)` changes memory only inside `bhFoot`; the
descending loop writes one `historyGradient` tile per step. Structural only; FP
value waits for upstream. -/
theorem bh_frame (p : Parameters) (scale : ℝ) (UFG SIG : Bool) {G0 G1 G2 : Nat}
    (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (hx : exec (backwardH p scale UFG SIG).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ bhFoot p SIG (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o) →
      t.mem r o = st.mem r o := by
  obtain ⟨pq, pdo, vh, vf, hb, hk1, hk2⟩ := bh_shape p scale UFG SIG
  unfold exec at hx
  rw [hb] at hx
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post hk1 hx
  obtain ⟨hm1, hi1⟩ := cl_prefix "i_k" "i_v" "i_bh" idx st s1 (by decide) (by decide) (by decide)
    (single_run h1)
  obtain ⟨u, hu, hf⟩ := cons_inv h2
  have hf' := single_run hf
  rw [stepForRangeIntAux.forRangeInt_unfold] at hu
  simp [evalOp, NumericDType.sub] at hu
  obtain ⟨hsu, hwu⟩ := framed_forRangeIntAux (Inv := clInv "i_k" "i_v" "i_bh" _ _ _) (0 - ((p.NT : Int) - 1))
    (fun cur hlo hlt s t hs hr => bh_iter p SIG _ _ _ pq pdo vh _ hk2 cur hlo hlt s t hs hr)
    _ (by simp) s2 u (clInv_of_keeps hk hi1) hu
  have hwf := bh_final p SIG _ _ _ vf u t hsu hf'
  intro r o hno
  rw [← hwf r o hno, ← hwu r o hno, hk.1, hm1]


/-- Registers kept around the `dv` loop of `chunk_linear_attn_bwd_kernel_dqkv`. -/
def qkvX : List RegName := ["i_k", "i_t", "i_bh", "n_bh"]

/-- Footprint of program `(k, t, b)` of `chunk_linear_attn_bwd_kernel_dqkv` in a
grid with `G2` heads: one checked `BT × BV` tile of `valuePartials` per value
block `iv` (base `(k * G2 + b) * T * V`), and one checked `BT × BK` tile each of
`queryGradient` and `keyGradient` (base `b * T * K`). -/
def qkvFoot (p : Parameters) (G2 k t b : Nat) : WriteFootprint :=
  fun a => (∃ iv, iv < (p.V + p.BV - 1) / p.BV ∧
      tileFoot "valuePartials" ((k * G2 + b) * (p.T * p.V)) p.T p.V p.BT p.BV p.V 1 (t * p.BT) (iv * p.BV) a) ∨
    tileFoot "queryGradient" (b * (p.T * p.K)) p.T p.K p.BT p.BK p.K 1 (t * p.BT) (k * p.BK) a ∨
    tileFoot "keyGradient" (b * (p.T * p.K)) p.T p.K p.BT p.BK p.K 1 (t * p.BT) (k * p.BK) a

theorem qkv_shape (p : Parameters) (scale : ℝ) :
    ∃ a1 a2 a3 a4 vdv vdq vdk, (backwardQKV p scale).toAlgKernel.body =
    [.ifThen (Op.constBool Bool.true)
      [.assign .nat [] "i_k" (Op.programId 0), .assign .nat [] "i_t" (Op.programId 1),
       .assign .nat [] "i_bh" (Op.programId 2)],
     .assign .nat [] "n_bh" (Op.numPrograms 2)] ++
    ((backwardQKV p scale).toAlgKernel.body.drop 2).take 10 ++
    [.forRange "i_v" 0 ((p.V + p.BV - 1) / p.BV) 1
      ([.assign TileDType.blockPtr [p.BT, p.BV] "p_v" a1,
        .assign TileDType.blockPtr [p.BV, p.BK] "p_h" a2,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_do" a3,
        .assign TileDType.blockPtr [p.BK, p.BV] "p_dh" a4,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_dv"
              (Op.makeBlockPtrDynOffsets "valuePartials"
                (Op.mul NumericDType.nat Broadcast.nil
                  (Op.add NumericDType.nat Broadcast.nil
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k")
                      (Op.ref TileDType.nat [] "n_bh"))
                    (Op.ref TileDType.nat [] "i_bh"))
                  (Op.constNat (p.T * p.V)))
                [p.T, p.V] [p.BT, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.BT),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)])] ++
       ((loopBodyAt (backwardQKV p scale).toAlgKernel.body 12).drop 5).dropLast ++
       [.store TileDType.real [p.BT, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BT, p.BV] "p_dv") [0, 1]) vdv .none])] ++
    ((backwardQKV p scale).toAlgKernel.body.drop 13).take 3 ++
    [.assign TileDType.blockPtr [p.BT, p.BK] "p_dq"
          (Op.makeBlockPtrDynOffsets "queryGradient"
            (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat (p.T * p.K)))
            [p.T, p.K] [p.BT, p.BK] [p.K, 1]
            [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.BT),
              Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK)]),
     .assign TileDType.blockPtr [p.BT, p.BK] "p_dk"
          (Op.makeBlockPtrDynOffsets "keyGradient"
            (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_bh") (Op.constNat (p.T * p.K)))
            [p.T, p.K] [p.BT, p.BK] [p.K, 1]
            [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.BT),
              Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k") (Op.constNat p.BK)]),
     .store TileDType.real [p.BT, p.BK] (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BT, p.BK] "p_dq") [0, 1])
        vdq .none,
     .store TileDType.real [p.BT, p.BK] (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BT, p.BK] "p_dk") [0, 1])
        vdk .none] ∧
    keepsStmts qkvX (((backwardQKV p scale).toAlgKernel.body.drop 2).take 10) = Bool.true ∧
    keepsStmts (qkvX ++ ["p_dv"]) (((loopBodyAt (backwardQKV p scale).toAlgKernel.body 12).drop 5).dropLast)
      = Bool.true ∧
    keepsStmts qkvX (((backwardQKV p scale).toAlgKernel.body.drop 13).take 3) = Bool.true :=
  ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl⟩


/-- Address registers of the `dqkv` stores. -/
def qkvInv (k t b g : Nat) (s : BlockState) : Prop :=
  clInv "i_k" "i_t" "i_bh" k t b s ∧ s.regs .nat [] "n_bh" = some (Tile.scalar g)

theorem qkvInv_of_keeps {X : List RegName} (hX : ∀ n ∈ qkvX, n ∈ X) {k t b g : Nat} {s s' : BlockState}
    (hk : Keeps X s s') (hs : qkvInv k t b g s) : qkvInv k t b g s' := by
  obtain ⟨⟨h1, h2, h3⟩, h4⟩ := hs
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩ <;> (rw [hk.2.2.2.2 _ (hX _ (by simp [qkvX]))]; assumption)

theorem qkv_iter (p : Parameters) (G2 k t b : Nat) (a1 : Op .blockPtr [p.BT, p.BV])
    (a2 : Op .blockPtr [p.BV, p.BK]) (a3 : Op .blockPtr [p.BT, p.BV]) (a4 : Op .blockPtr [p.BK, p.BV])
    (vdv : Op .real [p.BT, p.BV]) (mid : List Stmt)
    (hk : keepsStmts (qkvX ++ ["p_dv"]) mid = Bool.true)
    (cur : Nat) (hlt : cur < (p.V + p.BV - 1) / p.BV) (s s' : BlockState) (hs : qkvInv k t b G2 s)
    (hrun : stepStmts
      ([.assign TileDType.blockPtr [p.BT, p.BV] "p_v" a1,
        .assign TileDType.blockPtr [p.BV, p.BK] "p_h" a2,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_do" a3,
        .assign TileDType.blockPtr [p.BK, p.BV] "p_dh" a4,
        .assign TileDType.blockPtr [p.BT, p.BV] "p_dv"
              (Op.makeBlockPtrDynOffsets "valuePartials"
                (Op.mul NumericDType.nat Broadcast.nil
                  (Op.add NumericDType.nat Broadcast.nil
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_k")
                      (Op.ref TileDType.nat [] "n_bh"))
                    (Op.ref TileDType.nat [] "i_bh"))
                  (Op.constNat (p.T * p.V)))
                [p.T, p.V] [p.BT, p.BV] [p.V, 1]
                [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_t") (Op.constNat p.BT),
                  Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "i_v") (Op.constNat p.BV)])] ++
       mid ++
       [.store TileDType.real [p.BT, p.BV]
            (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.BT, p.BV] "p_dv") [0, 1]) vdv .none])
      (s.setReg "i_v" .nat [] (Tile.scalar cur)) = some s') :
    qkvInv k t b G2 s' ∧ BlockState.WriteWithin (qkvFoot p G2 k t b) s s' := by
  obtain ⟨u1, u2, hu, hkm, hst⟩ := split_run hk hrun
  obtain ⟨w1, hw1, g1⟩ := cons_inv hu
  obtain ⟨x1, -, rfl⟩ := assign_inv hw1
  obtain ⟨w2, hw2, g2⟩ := cons_inv g1
  obtain ⟨x2, -, rfl⟩ := assign_inv hw2
  obtain ⟨w3, hw3, g3⟩ := cons_inv g2
  obtain ⟨x3, -, rfl⟩ := assign_inv hw3
  obtain ⟨w4, hw4, g4⟩ := cons_inv g3
  obtain ⟨x4, -, rfl⟩ := assign_inv hw4
  obtain ⟨x5, hx5, rfl⟩ := assign_inv (single_run g4)
  clear hrun hu hw1 hw2 hw3 hw4 g1 g2 g3 g4
  obtain ⟨⟨h1, h2, h3⟩, h4⟩ := hs
  simp [evalOp, BlockState.setReg, h1, h2, h3, h4, NumericDType.add, NumericDType.mul] at hx5
  subst hx5
  obtain ⟨hreg, hw⟩ := bp_store (R := "valuePartials") (base := (k * G2 + b) * (p.T * p.V))
    (K := p.T) (V := p.V) (s0 := p.V) (s1 := 1) (o0 := t * p.BT) (o1 := cur * p.BV) "p_dv" vdv
    (by rw [hkm.2.2.2.2 "p_dv" (by simp)]; simp [BlockState.setReg, bpTile]) hst
  have hu2 : qkvInv k t b G2 u2 := qkvInv_of_keeps (X := qkvX ++ ["p_dv"]) (by simp [qkvX]) hkm
    ⟨⟨by simp [BlockState.setReg, h1], by simp [BlockState.setReg, h2],
      by simp [BlockState.setReg, h3]⟩, by simp [BlockState.setReg, h4]⟩
  refine ⟨?_, ?_⟩
  · obtain ⟨⟨r1, r2, r3⟩, r4⟩ := hu2
    exact ⟨⟨by rw [hreg]; exact r1, by rw [hreg]; exact r2, by rw [hreg]; exact r3⟩, by rw [hreg]; exact r4⟩
  · intro r o hno
    rw [← hw r o (fun ha => hno (Or.inl ⟨cur, hlt, ha⟩)), hkm.1]
    rfl


theorem cl_prefix_numPids (a b c : RegName) (s s1 : BlockState)
    (h : stepStmt (.ifThen (Op.constBool Bool.true)
      [.assign .nat [] a (Op.programId 0), .assign .nat [] b (Op.programId 1),
       .assign .nat [] c (Op.programId 2)]) s = some s1) : s1.numPids = s.numPids := by
  obtain ⟨cv, hcv, ⟨-, h6⟩ | ⟨-, rfl⟩⟩ := ifThen_inv h
  · obtain ⟨u1, hu1, g1⟩ := cons_inv h6
    obtain ⟨x1, -, rfl⟩ := assign_inv hu1
    obtain ⟨u2, hu2, g2⟩ := cons_inv g1
    obtain ⟨x2, -, rfl⟩ := assign_inv hu2
    obtain ⟨x3, -, rfl⟩ := assign_inv (single_run g2)
    rfl
  · rfl

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_bwd_kernel_dqkv`: a
successful run of program `(k, t, b)` of a grid with `G2` heads changes memory
only inside `qkvFoot`. Structural only; FP value waits for upstream. -/
theorem qkv_frame (p : Parameters) (scale : ℝ) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2))
    (st t : BlockState) (hx : exec (backwardQKV p scale).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ qkvFoot p G2 (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o) →
      t.mem r o = st.mem r o := by
  obtain ⟨a1, a2, a3, a4, vdv, vdq, vdk, hb, hk1, hk2, hk3⟩ := qkv_shape p scale
  unfold exec at hx
  rw [hb] at hx
  obtain ⟨s4, h4, hF⟩ := stepStmts.append_some_iff.mp hx
  obtain ⟨s3, h3, hM2⟩ := stepStmts.append_some_iff.mp h4
  obtain ⟨s2, h2, hL⟩ := stepStmts.append_some_iff.mp h3
  obtain ⟨s1, h1, hM1⟩ := stepStmts.append_some_iff.mp h2
  have hk := keeps_stmts _ _ _ _ hk1 hM1
  have hk' := keeps_stmts _ _ _ _ hk3 hM2
  obtain ⟨s0, h0, hn⟩ := cons_inv h1
  obtain ⟨hm0, hi0⟩ := cl_prefix "i_k" "i_t" "i_bh" idx st s0 (by decide) (by decide) (by decide) h0
  have hnp := cl_prefix_numPids "i_k" "i_t" "i_bh" _ s0 h0
  obtain ⟨xn, hxn, rfl⟩ := assign_inv (single_run hn)
  simp [hnp, BlockState.withGridIndex, grid3D, Grid.rank, Grid.dim] at hxn
  subst hxn
  obtain ⟨r1, r2, r3⟩ := hi0
  have hi1 : qkvInv (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) G2 s2 :=
    qkvInv_of_keeps (X := qkvX) (fun _ h => h) hk
      ⟨⟨by simp [BlockState.setReg, r1], by simp [BlockState.setReg, r2], by simp [BlockState.setReg, r3]⟩,
        by simp [BlockState.setReg]⟩
  have hL' := single_run hL
  rw [stepForRangeAux.forRange_unfold] at hL'
  obtain ⟨hs2, hw2⟩ := framed_forRangeAux
    (fun cur hlt s t hs hr => qkv_iter p G2 _ _ _ a1 a2 a3 a4 vdv _ hk2 cur hlt s t hs hr)
    0 s2 s3 hi1 hL'
  obtain ⟨⟨q1, q2, q3⟩, q4⟩ := qkvInv_of_keeps (X := qkvX) (fun _ h => h) hk' hs2
  obtain ⟨f1, hf1, g1⟩ := cons_inv hF
  obtain ⟨y1, hy1, rfl⟩ := assign_inv hf1
  obtain ⟨f2, hf2, g2⟩ := cons_inv g1
  obtain ⟨y2, hy2, rfl⟩ := assign_inv hf2
  obtain ⟨f3, hf3, g3⟩ := cons_inv g2
  have hf4 := single_run g3
  simp [evalOp, q1, q2, q3, NumericDType.mul] at hy1
  subst hy1
  simp [evalOp, BlockState.setReg, q1, q2, q3, NumericDType.mul] at hy2
  subst hy2
  obtain ⟨hreg3, hw3⟩ := bp_store (R := "queryGradient") (base := idx.toPids 2 * (p.T * p.K))
    (K := p.T) (V := p.K) (s0 := p.K) (s1 := 1) (o0 := idx.toPids 1 * p.BT) (o1 := idx.toPids 0 * p.BK)
    "p_dq" vdq (by simp [BlockState.setReg, bpTile]) hf3
  obtain ⟨-, hw4⟩ := bp_store (R := "keyGradient") (base := idx.toPids 2 * (p.T * p.K))
    (K := p.T) (V := p.K) (s0 := p.K) (s1 := 1) (o0 := idx.toPids 1 * p.BT) (o1 := idx.toPids 0 * p.BK)
    "p_dk" vdk (by rw [hreg3]; simp [BlockState.setReg, bpTile]) hf4
  intro r o hno
  rw [← hw4 r o (fun ha => hno (Or.inr (Or.inr ha))), ← hw3 r o (fun ha => hno (Or.inr (Or.inl ha))),
    BlockState.setReg_mem, BlockState.setReg_mem, hk'.1, ← hw2 r o hno, hk.1]
  simp [BlockState.setReg, hm0]


/-! ### Row `chunk_linear_attn`: footprint facts -/

theorem stFoot_disjoint {R Rt : RegionName} (hR : R ≠ Rt) (p : Parameters) (f : Bool)
    {k v b k' v' b' : Nat} (hne : ¬ (k = k' ∧ v = v' ∧ b = b')) (a : MemCellAddr) :
    stFoot R Rt p f k v b a → stFoot R Rt p f k' v' b' a → False := by
  rintro (⟨it, hit, h1, r, c, hr, hc, hrk, hcv, ha⟩ | ⟨-, h1, r, c, hr, hc, hrk, hcv, ha⟩)
    (⟨it', hit', h1', r', c', hr', hc', hrk', hcv', ha'⟩ | ⟨-, h1', r', c', hr', hc', hrk', hcv', ha'⟩)
  · have e : b * (p.NT * (p.K * p.V)) + it * (p.K * p.V) + ((k * p.BK + r) * p.V + (v * p.BV + c)) =
        b' * (p.NT * (p.K * p.V)) + it' * (p.K * p.V) + ((k' * p.BK + r') * p.V + (v' * p.BV + c')) := by
      have := ha.symm.trans ha'
      linarith [this]
    obtain ⟨e0, -, e2, e3⟩ := state_inj hit hrk hcv hit' hrk' hcv' e
    exact hne ⟨blk_inj hr hr' e2, blk_inj hc hc' e3, e0⟩
  · exact hR (h1.symm.trans h1')
  · exact hR (h1'.symm.trans h1)
  · have e : b * (p.K * p.V) + (k * p.BK + r) * p.V + (v * p.BV + c) =
        b' * (p.K * p.V) + (k' * p.BK + r') * p.V + (v' * p.BV + c') := by
      have := ha.symm.trans ha'
      linarith [this]
    obtain ⟨e0, e2, e3⟩ := bhd_inj hrk hcv hrk' hcv' e
    exact hne ⟨blk_inj hr hr' e2, blk_inj hc hc' e3, e0⟩

theorem stFoot_inBounds {R Rt : RegionName} (p : Parameters) (f : Bool) {k v b G2 : Nat} (hb : b < G2)
    (a : MemCellAddr) (ha : stFoot R Rt p f k v b a) :
    (a.1 = R ∧ a.2 < G2 * (p.NT * (p.K * p.V))) ∨ (a.1 = Rt ∧ a.2 < G2 * (p.K * p.V)) := by
  rcases ha with ⟨it, hit, h1, r, c, -, -, hrk, hcv, ha⟩ | ⟨-, h1, r, c, -, -, hrk, hcv, ha⟩
  · left
    refine ⟨h1, ?_⟩
    have e : a.2 = b * (p.NT * (p.K * p.V)) + it * (p.K * p.V) + ((k * p.BK + r) * p.V + (v * p.BV + c)) := by
      rw [ha]; ring
    rw [e]
    exact bhd_lt hb hit (rc_lt hrk hcv)
  · right
    refine ⟨h1, ?_⟩
    have e : a.2 = b * (p.K * p.V) + (k * p.BK + r) * p.V + (v * p.BV + c) := by rw [ha]; ring
    rw [e]
    exact bhd_lt hb hrk hcv

theorem foFoot_disjoint (p : Parameters) {v t b v' t' b' : Nat} (hne : ¬ (v = v' ∧ t = t' ∧ b = b'))
    (a : MemCellAddr) : foFoot p v t b a → foFoot p v' t' b' a → False := by
  rintro ⟨-, r, c, hr, hc, hrt, hcv, ha⟩ ⟨-, r', c', hr', hc', hrt', hcv', ha'⟩
  have e : b * (p.T * p.V) + (t * p.BT + r) * p.V + (v * p.BV + c) =
      b' * (p.T * p.V) + (t' * p.BT + r') * p.V + (v' * p.BV + c') := by
    have := ha.symm.trans ha'
    linarith [this]
  obtain ⟨e0, e2, e3⟩ := bhd_inj hrt hcv hrt' hcv' e
  exact hne ⟨blk_inj hc hc' e3, blk_inj hr hr' e2, e0⟩

theorem foFoot_inBounds (p : Parameters) {v t b G2 : Nat} (hb : b < G2) (a : MemCellAddr)
    (ha : foFoot p v t b a) : a.1 = "output" ∧ a.2 < G2 * (p.T * p.V) := by
  obtain ⟨h1, r, c, -, -, hrt, hcv, ha⟩ := ha
  refine ⟨h1, ?_⟩
  have e : a.2 = b * (p.T * p.V) + (t * p.BT + r) * p.V + (v * p.BV + c) := by rw [ha]; ring
  rw [e]
  exact bhd_lt hb hrt hcv

theorem qkvFoot_disjoint (p : Parameters) {G2 k t b k' t' b' : Nat} (hb : b < G2) (hb' : b' < G2)
    (hne : ¬ (k = k' ∧ t = t' ∧ b = b')) (a : MemCellAddr) :
    qkvFoot p G2 k t b a → qkvFoot p G2 k' t' b' a → False := by
  rintro (⟨iv, -, h1, r, c, hr, hc, hrt, hcv, ha⟩ | ⟨h1, r, c, hr, hc, hrt, hck, ha⟩ |
      ⟨h1, r, c, hr, hc, hrt, hck, ha⟩)
    (⟨iv', -, h1', r', c', hr', hc', hrt', hcv', ha'⟩ | ⟨h1', r', c', hr', hc', hrt', hck', ha'⟩ |
      ⟨h1', r', c', hr', hc', hrt', hck', ha'⟩) <;>
    (have := h1.symm.trans h1'; simp at this)
  · have e : (k * G2 + b) * (p.T * p.V) + (t * p.BT + r) * p.V + (iv * p.BV + c) =
        (k' * G2 + b') * (p.T * p.V) + (t' * p.BT + r') * p.V + (iv' * p.BV + c') := by
      have := ha.symm.trans ha'
      linarith [this]
    obtain ⟨e0, e2, -⟩ := bhd_inj hrt hcv hrt' hcv' e
    obtain ⟨e4, e5⟩ := mr_inj hb hb' e0
    exact hne ⟨e4, blk_inj hr hr' e2, e5⟩
  · have e : b * (p.T * p.K) + (t * p.BT + r) * p.K + (k * p.BK + c) =
        b' * (p.T * p.K) + (t' * p.BT + r') * p.K + (k' * p.BK + c') := by
      have := ha.symm.trans ha'
      linarith [this]
    obtain ⟨e0, e2, e3⟩ := bhd_inj hrt hck hrt' hck' e
    exact hne ⟨blk_inj hc hc' e3, blk_inj hr hr' e2, e0⟩
  · have e : b * (p.T * p.K) + (t * p.BT + r) * p.K + (k * p.BK + c) =
        b' * (p.T * p.K) + (t' * p.BT + r') * p.K + (k' * p.BK + c') := by
      have := ha.symm.trans ha'
      linarith [this]
    obtain ⟨e0, e2, e3⟩ := bhd_inj hrt hck hrt' hck' e
    exact hne ⟨blk_inj hc hc' e3, blk_inj hr hr' e2, e0⟩


theorem qkvFoot_inBounds (p : Parameters) {G0 G2 k t b : Nat} (hk : k < G0) (hb : b < G2) (a : MemCellAddr)
    (ha : qkvFoot p G2 k t b a) :
    (a.1 = "valuePartials" ∧ a.2 < G0 * G2 * (p.T * p.V)) ∨
      ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ a.2 < G2 * (p.T * p.K)) := by
  rcases ha with ⟨iv, -, h1, r, c, -, -, hrt, hcv, ha⟩ | ⟨h1, r, c, -, -, hrt, hck, ha⟩ |
      ⟨h1, r, c, -, -, hrt, hck, ha⟩
  · left
    refine ⟨h1, ?_⟩
    have hm : k * G2 + b < G0 * G2 := by
      calc k * G2 + b < k * G2 + G2 := by omega
        _ = (k + 1) * G2 := by rw [Nat.succ_mul]
        _ ≤ G0 * G2 := Nat.mul_le_mul_right _ hk
    have e : a.2 = (k * G2 + b) * (p.T * p.V) + (t * p.BT + r) * p.V + (iv * p.BV + c) := by
      rw [ha]; ring
    rw [e]
    exact bhd_lt hm hrt hcv
  · right
    refine ⟨Or.inl h1, ?_⟩
    have e : a.2 = b * (p.T * p.K) + (t * p.BT + r) * p.K + (k * p.BK + c) := by rw [ha]; ring
    rw [e]
    exact bhd_lt hb hrt hck
  · right
    refine ⟨Or.inr h1, ?_⟩
    have e : a.2 = b * (p.T * p.K) + (t * p.BT + r) * p.K + (k * p.BK + c) := by rw [ha]; ring
    rw [e]
    exact bhd_lt hb hrt hck

/-! ### Row `chunk_linear_attn`: structural theorems -/

theorem g3_ne {G0 G1 G2 : Nat} {i j : GridIndex (grid3D G0 G1 G2)} (h : i ≠ j) :
    ¬ (i.toPids 0 = j.toPids 0 ∧ i.toPids 1 = j.toPids 1 ∧ i.toPids 2 = j.toPids 2) :=
  fun ⟨e0, e1, e2⟩ => h (grid3D_ext e0 e1 e2)

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_fwd_kernel_h`, launched
on grid `(G0, G1, G2)`: write-disjointness across programs, in-bounds writes,
and the whole-grid lift. Structural only; FP value waits for upstream. -/
theorem chunk_linear_attn_fwd_h_structural (p : Parameters) (UIS SFS : Bool) (G0 G1 G2 : Nat)
    (st : BlockState) :
    GridStructural (forwardH p UIS SFS).toAlgKernel (grid3D G0 G1 G2)
      (fun idx => fhFoot p SFS (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)) st ∧
    (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, fhFoot p SFS (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = "history" ∧ a.2 < G2 * (p.NT * (p.K * p.V))) ∨ (a.1 = "final" ∧ a.2 < G2 * (p.K * p.V))) :=
  ⟨gridStructural_of (fun idx => fh_frame p UIS SFS idx st)
      (fun _ _ hij a => stFoot_disjoint (by decide) p SFS (g3_ne hij) a),
    fun idx a => stFoot_inBounds p SFS (grid3D_pid_lt idx).2.2 a⟩

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_fwd_kernel_o`. Structural
only; FP value waits for upstream. -/
theorem chunk_linear_attn_fwd_o_structural (p : Parameters) (scale : ℝ) (G0 G1 G2 : Nat) (st : BlockState) :
    GridStructural (forwardO p scale).toAlgKernel (grid3D G0 G1 G2)
      (fun idx => foFoot p (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)) st ∧
    (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, foFoot p (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = "output" ∧ a.2 < G2 * (p.T * p.V)) :=
  ⟨gridStructural_of (fun idx => fo_frame p scale idx st)
      (fun _ _ hij a => foFoot_disjoint p (g3_ne hij) a),
    fun idx a => foFoot_inBounds p (grid3D_pid_lt idx).2.2 a⟩

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_bwd_kernel_dh`. Structural
only; FP value waits for upstream. -/
theorem chunk_linear_attn_bwd_dh_structural (p : Parameters) (scale : ℝ) (UFG SIG : Bool) (G0 G1 G2 : Nat)
    (st : BlockState) :
    GridStructural (backwardH p scale UFG SIG).toAlgKernel (grid3D G0 G1 G2)
      (fun idx => bhFoot p SIG (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)) st ∧
    (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, bhFoot p SIG (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = "historyGradient" ∧ a.2 < G2 * (p.NT * (p.K * p.V))) ∨
        (a.1 = "initialGradient" ∧ a.2 < G2 * (p.K * p.V))) :=
  ⟨gridStructural_of (fun idx => bh_frame p scale UFG SIG idx st)
      (fun _ _ hij a => stFoot_disjoint (by decide) p SIG (g3_ne hij) a),
    fun idx a => stFoot_inBounds p SIG (grid3D_pid_lt idx).2.2 a⟩

/-- Row `chunk_linear_attn`, kernel `chunk_linear_attn_bwd_kernel_dqkv`.
Structural only; FP value waits for upstream. -/
theorem chunk_linear_attn_bwd_dqkv_structural (p : Parameters) (scale : ℝ) (G0 G1 G2 : Nat) (st : BlockState) :
    GridStructural (backwardQKV p scale).toAlgKernel (grid3D G0 G1 G2)
      (fun idx => qkvFoot p G2 (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)) st ∧
    (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, qkvFoot p G2 (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = "valuePartials" ∧ a.2 < G0 * G2 * (p.T * p.V)) ∨
        ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ a.2 < G2 * (p.T * p.K))) :=
  ⟨gridStructural_of (fun idx => qkv_frame p scale idx st)
    (fun i j hij a => qkvFoot_disjoint p (grid3D_pid_lt i).2.2 (grid3D_pid_lt j).2.2 (g3_ne hij) a),
    fun idx a => qkvFoot_inBounds p (grid3D_pid_lt idx).1 (grid3D_pid_lt idx).2.2 a⟩

/-- Row `chunk_linear_attn`, between kernels: the four kernels write pairwise
distinct regions, so no kernel overwrites a cell that another kernel of the row
writes (in particular the output kernel never writes the `history` it reads). -/
theorem chunk_linear_attn_kernels_disjoint (p : Parameters) (SFS SIG : Bool) (G2 : Nat)
    (k v b k' v' b' k'' t'' b'' : Nat) (a : MemCellAddr) :
    (fhFoot p SFS k v b a → foFoot p v' k' b' a → False) ∧
    (fhFoot p SFS k v b a → bhFoot p SIG k' v' b' a → False) ∧
    (fhFoot p SFS k v b a → qkvFoot p G2 k'' t'' b'' a → False) ∧
    (foFoot p v' k' b' a → bhFoot p SIG k v b a → False) ∧
    (foFoot p v' k' b' a → qkvFoot p G2 k'' t'' b'' a → False) ∧
    (bhFoot p SIG k v b a → qkvFoot p G2 k'' t'' b'' a → False) := by
  have rF : fhFoot p SFS k v b a → a.1 = "history" ∨ a.1 = "final" := by
    rintro (⟨_, _, h, -⟩ | ⟨-, h, -⟩)
    exacts [Or.inl h, Or.inr h]
  have rO : foFoot p v' k' b' a → a.1 = "output" := fun h => h.1
  have rB : ∀ k v b, bhFoot p SIG k v b a → a.1 = "historyGradient" ∨ a.1 = "initialGradient" := by
    rintro _ _ _ (⟨_, _, h, -⟩ | ⟨-, h, -⟩)
    exacts [Or.inl h, Or.inr h]
  have rQ : qkvFoot p G2 k'' t'' b'' a →
      a.1 = "valuePartials" ∨ a.1 = "queryGradient" ∨ a.1 = "keyGradient" := by
    rintro (⟨_, _, h, -⟩ | ⟨h, -⟩ | ⟨h, -⟩)
    exacts [Or.inl h, Or.inr (Or.inl h), Or.inr (Or.inr h)]
  refine ⟨fun h1 h2 => ?_, fun h1 h2 => ?_, fun h1 h2 => ?_, fun h1 h2 => ?_, fun h1 h2 => ?_,
    fun h1 h2 => ?_⟩
  · rcases rF h1 with e | e <;> rw [rO h2] at e <;> simp at e
  · rcases rF h1 with e | e <;> rcases rB _ _ _ h2 with e' | e' <;> rw [e'] at e <;> simp at e
  · rcases rF h1 with e | e <;> rcases rQ h2 with e' | e' | e' <;> rw [e'] at e <;> simp at e
  · rcases rB _ _ _ h2 with e | e <;> rw [rO h1] at e <;> simp at e
  · rcases rQ h2 with e | e | e <;> rw [rO h1] at e <;> simp at e
  · rcases rB _ _ _ h1 with e | e <;> rcases rQ h2 with e' | e' | e' <;> rw [e'] at e <;> simp at e

end ChunkLinear

/-! ## Premise and footprint witnesses

Concrete parameters satisfy every premise above, and each footprint is not
empty: a named program owns a named cell that its neighbour does not. These
witnesses do not show that a program runs; the frame theorems hold for every
successful run. -/

/-- One head, one step, `1 × 1` tiles. -/
def p1 : VeriTile.Bench.Repairs.ChunkLinearAttn.Parameters :=
  ⟨1, 1, 1, 1, 1, 1, 1, 1, 1⟩

theorem witness_footprints :
    -- chunk_gated_attention cum premises at T = S = BT = BS = 1, BH = 2
    (0 < 1 / 1 ∧ 0 < 1 / 1) ∧ cumFoot "o" (1 * 1) 1 1 1 1 1 1 2 1 ("o", 1) ∧
      ¬ cumFoot "o" (1 * 1) 1 1 1 1 1 1 2 0 ("o", 1) ∧
    -- chunk_gated_attention h premises at K = V = BK = BV = NT = 1, BH = 2, PB = 0, G = 2
    (("h" : RegionName) ≠ "ht" ∧ 0 < 1 / 1 ∧ 0 < 1 / 1 ∧ 0 + 2 ≤ 2 * (1 / 1 * (1 / 1))) ∧
      hFoot "h" "ht" (1 * 1 * 1) 1 1 1 1 1 1 1 Bool.true 1 ("h", 1) ∧
      ¬ hFoot "h" "ht" (1 * 1 * 1) 1 1 1 1 1 1 1 Bool.true 0 ("h", 1) ∧
    -- chunk_linear_attn (no premises): heads 1 and 0 at p1
    fhFoot p1 Bool.true 0 0 1 ("history", 1) ∧ ¬ fhFoot p1 Bool.true 0 0 0 ("history", 1) ∧
    foFoot p1 0 0 1 ("output", 1) ∧ ¬ foFoot p1 0 0 0 ("output", 1) ∧
    bhFoot p1 Bool.true 0 0 1 ("initialGradient", 1) ∧ ¬ bhFoot p1 Bool.true 0 0 0 ("initialGradient", 1) ∧
    qkvFoot p1 2 0 0 1 ("keyGradient", 1) ∧ ¬ qkvFoot p1 2 0 0 0 ("keyGradient", 1) := by
  refine ⟨by decide, ⟨rfl, by decide, 0, 0, by decide, by decide, by decide⟩, ?_, by decide,
    Or.inl ⟨rfl, 0, 0, 0, by decide, by decide, by decide, by decide⟩, ?_,
    Or.inl ⟨0, by decide, rfl, 0, 0, by decide, by decide, by decide, by decide, by decide⟩, ?_,
    ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, by decide⟩, ?_,
    Or.inr ⟨rfl, rfl, 0, 0, by decide, by decide, by decide, by decide, by decide⟩, ?_,
    Or.inr (Or.inr ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, by decide⟩), ?_⟩
  · rintro ⟨-, -, r, c, hr, hc, he⟩
    simp [cumBase] at he
    omega
  · rintro (⟨-, it, r, c, hit, hr, hc, he⟩ | ⟨-, h, -⟩)
    · simp [hBase] at he
      omega
    · simp at h
  · rintro (⟨it, hit, -, r, c, hr, hc, -, -, he⟩ | ⟨-, h, -⟩)
    · simp [p1] at he hit hr hc
      omega
    · simp at h
  · rintro ⟨-, r, c, hr, hc, -, -, he⟩
    simp [p1] at he hr hc
    omega
  · rintro (⟨it, hit, h, -⟩ | ⟨-, -, r, c, hr, hc, -, -, he⟩)
    · simp at h
    · simp [p1] at he hr hc
      omega
  · rintro (⟨iv, -, h, -⟩ | ⟨h, -⟩ | ⟨-, r, c, hr, hc, -, -, he⟩)
    · simp at h
    · simp at h
    · simp [p1] at he hr hc
      omega

/-! ## Audits -/

#axiomsClean cum_frame

#axiomsClean chunk_gated_attention_cum_structural

#axiomsClean h_frame

#axiomsClean chunk_gated_attention_h_structural

#axiomsClean chunk_gated_attention_kernels_disjoint

#axiomsClean fh_frame

#axiomsClean chunk_linear_attn_fwd_h_structural

#axiomsClean fo_frame

#axiomsClean chunk_linear_attn_fwd_o_structural

#axiomsClean bh_frame

#axiomsClean chunk_linear_attn_bwd_dh_structural

#axiomsClean qkv_frame

#axiomsClean chunk_linear_attn_bwd_dqkv_structural

#axiomsClean chunk_linear_attn_kernels_disjoint

#axiomsClean witness_footprints

/--
info: Trust assumptions used by cum_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions cum_frame

/--
info: Trust assumptions used by chunk_gated_attention_cum_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_gated_attention_cum_structural

/--
info: Trust assumptions used by h_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions h_frame

/--
info: Trust assumptions used by chunk_gated_attention_h_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_gated_attention_h_structural

/--
info: Trust assumptions used by chunk_gated_attention_kernels_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_gated_attention_kernels_disjoint

/--
info: Trust assumptions used by fh_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions fh_frame

/--
info: Trust assumptions used by chunk_linear_attn_fwd_h_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_linear_attn_fwd_h_structural

/--
info: Trust assumptions used by fo_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions fo_frame

/--
info: Trust assumptions used by chunk_linear_attn_fwd_o_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_linear_attn_fwd_o_structural

/--
info: Trust assumptions used by bh_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions bh_frame

/--
info: Trust assumptions used by chunk_linear_attn_bwd_dh_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_linear_attn_bwd_dh_structural

/--
info: Trust assumptions used by qkv_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions qkv_frame

/--
info: Trust assumptions used by chunk_linear_attn_bwd_dqkv_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_linear_attn_bwd_dqkv_structural

/--
info: Trust assumptions used by chunk_linear_attn_kernels_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions chunk_linear_attn_kernels_disjoint

/--
info: Trust assumptions used by witness_footprints:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_footprints

end VeriTile.Bench.Equiv.Examples.StructuralAttnChunk
