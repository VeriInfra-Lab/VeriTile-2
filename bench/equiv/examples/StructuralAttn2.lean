import VeriTile.Triton
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.flash_decode2_llama.Kernels
import bench.tritonbench_g.flash_decode2_phi.Kernels
import bench.tritonbench_g.token_attn_reduceV.Kernels
import bench.tritonbench_g.token_attn_mistral.Kernels

/-! # Structural attention Triton proofs (#2693, coordinator batch 2)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

For every row, on the quoted original `ComputeKernel.toAlgKernel`:
1. a per-program write frame: every successful execution of program `idx`
   changes memory only inside its active output footprint (masked lanes and
   every other region are untouched);
2. in-bounds writes: the footprint lies in the output region below the output
   size implied by the launch grid;
3. cross-program write-disjointness: distinct programs have disjoint footprints;
4. the whole-grid lift: every ordinary launch leaves cells outside all
   footprints unchanged, and successful programs give an ordinary launch whose
   frames declare exactly these footprints.

The frame proofs track the address registers through the kernel. Every
statement between the address computation and the final store is checked by
`keepsStmts`, evaluated by `rfl`, to write no memory and no address register.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttn2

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

/-! ## Rows `flash_decode2_llama` and `flash_decode2_phi` -/

section FlashDecode2

open VeriTile.Bench.Repairs.FlashDecode2

/-- Address registers of the flash-decode reduction store. -/
def fdX : List RegName := ["cur_batch", "cur_head", "offs_d"]

/-- Output footprint of program `(b, h)`: lanes `i < BD` with `i < M` of row
`(b, h)` in region `O` (row stride `H * D`, head stride `D`). -/
def fdFoot (H D BD M : Nat) {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) : WriteFootprint :=
  fun a => a.1 = "O" ∧ ∃ i, i < BD ∧ i < M ∧
    a.2 = idx.toPids 0 * (H * D) + idx.toPids 1 * D + i

theorem fd_foot_disjoint {H D BD M G0 G1 : Nat} (hM : M ≤ D) (hG1 : G1 ≤ H)
    (i j : GridIndex (grid2D G0 G1)) (hij : i ≠ j) (a : MemCellAddr) :
    fdFoot H D BD M i a → fdFoot H D BD M j a → False := by
  rintro ⟨_, x, _, hx, hax⟩ ⟨_, y, _, hy, hay⟩
  have hi1 := grid2D_pid1_lt i
  have hj1 := grid2D_pid1_lt j
  obtain ⟨e0, e1, -⟩ := bhd_inj (H := H) (D := D) (by omega) (by omega) (by omega) (by omega)
    (hax.symm.trans hay)
  exact hij (grid2D_ext e0 e1)

theorem fd_foot_inBounds {H D BD M G0 G1 : Nat} (hM : M ≤ D) (hG1 : G1 ≤ H)
    (idx : GridIndex (grid2D G0 G1)) (a : MemCellAddr) (ha : fdFoot H D BD M idx a) :
    a.1 = "O" ∧ a.2 < G0 * (H * D) := by
  obtain ⟨h1, x, _, hx, hax⟩ := ha
  rw [hax]
  exact ⟨h1, bhd_lt (grid2D_pid0_lt idx) (by have := grid2D_pid1_lt idx; omega) (by omega)⟩

/-- The original `llamaKernel` body: address prefix, kept middle, final store. -/
theorem llama_split (H S D Q BD : Nat) : (llamaKernel H S D Q BD).toAlgKernel.body =
    [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
     .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
     .assign .nat [BD] "offs_d" (Op.arange BD)] ++
    ((llamaKernel H S D Q BD).toAlgKernel.body.drop 3).dropLast ++
    [.store .real [BD] (.region ⟨"O"⟩ (Op.castIntToNat (Op.add .int .scalarL
          (Op.add .int .nil
            (Op.mul .int .nil (Op.ref .int [] "cur_batch") (Op.constNat (H * D)).castNatToInt)
            (Op.mul .int .nil (Op.ref .int [] "cur_head") (Op.constNat D).castNatToInt))
          (Op.ref .nat [BD] "offs_d").castNatToInt)))
     (Op.div .real .scalarR (Op.ref .real [BD] "acc") (Op.ref .real [] "sum_exp")) .none] := rfl

theorem llama_keeps (H S D Q BD : Nat) :
    keepsStmts fdX ((llamaKernel H S D Q BD).toAlgKernel.body.drop 3).dropLast = Bool.true := rfl

/-- Row `flash_decode2_llama`: per-program write frame of the original kernel. -/
theorem flash_decode2_llama_frame (H S D Q BD G0 G1 : Nat) (idx : GridIndex (grid2D G0 G1))
    (s t : BlockState)
    (h : exec (llamaKernel H S D Q BD).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ fdFoot H D BD BD idx (r, o) → t.mem r o = s.mem r o := by
  unfold exec at h
  rw [llama_split] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run (llama_keeps H S D Q BD) h
  obtain ⟨offs, act, hoff, hact, hw⟩ := store_region_writeWithin _ _ _ _ h2
  simp [stepStmts, stepStmt, evalOp] at h1
  subst h1
  have r1 := hk.2.2.2.2 "cur_batch" (by simp [fdX]) .int []
  have r2 := hk.2.2.2.2 "cur_head" (by simp [fdX]) .int []
  have r3 := hk.2.2.2.2 "offs_d" (by simp [fdX]) .nat [BD]
  simp [BlockState.setReg] at r1 r2 r3
  simp [evalOp, r1, r2, r3, NumericDType.add, NumericDType.mul] at hoff
  subst hoff
  intro r o hno
  rw [← hw r o ?_, hk.1]
  · simp [BlockState.setReg]
  · rintro ⟨i, _, he⟩
    apply hno
    simp only [Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    refine ⟨rfl, i.1.val, i.1.isLt, i.1.isLt, ?_⟩
    simp only [← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast]
    rfl

/-- Row `flash_decode2_llama`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift. Requires `BD ≤ D` (the store has no mask) and
`G1 ≤ H`. Structural only; no floating-point value is claimed. -/
theorem flash_decode2_llama_structural (H S D Q BD G0 G1 : Nat) (hBD : BD ≤ D) (hG1 : G1 ≤ H)
    (s : BlockState) :
    (∀ i j : GridIndex (grid2D G0 G1), i ≠ j → ∀ a,
      fdFoot H D BD BD i a → fdFoot H D BD BD j a → False) ∧
    (∀ (idx : GridIndex (grid2D G0 G1)) a, fdFoot H D BD BD idx a → a.1 = "O" ∧ a.2 < G0 * (H * D)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary (llamaKernel H S D Q BD).toAlgKernel (grid2D G0 G1) s F →
      ∀ r o, (∀ idx : GridIndex (grid2D G0 G1), ¬ fdFoot H D BD BD idx (r, o)) →
        F.mem r o = s.mem r o) ∧
    ((∀ idx : GridIndex (grid2D G0 G1), ∃ t, exec (llamaKernel H S D Q BD).toAlgKernel (s.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary (llamaKernel H S D Q BD).toAlgKernel
        (grid2D G0 G1) s F, ∀ idx, (hL.frames idx).writes = fdFoot H D BD BD idx) :=
  ⟨fd_foot_disjoint hBD hG1, fd_foot_inBounds hBD hG1,
    fun _ hL => launch_frame _ (fun idx => flash_decode2_llama_frame H S D Q BD G0 G1 idx s) hL,
    launch_of_runs _ (fun idx => flash_decode2_llama_frame H S D Q BD G0 G1 idx s) (fd_foot_disjoint hBD hG1)⟩

/-- The original `phiKernel` body: the store is masked by `offs_d < D`. -/
theorem phi_split (H S D Q BD : Nat) : (phiKernel H S D Q BD).toAlgKernel.body =
    [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
     .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
     .assign .nat [BD] "offs_d" (Op.arange BD)] ++
    ((phiKernel H S D Q BD).toAlgKernel.body.drop 3).dropLast ++
    [.store .real [BD] (.region ⟨"O"⟩ (Op.castIntToNat (Op.add .int .scalarL
          (Op.add .int .nil
            (Op.mul .int .nil (Op.ref .int [] "cur_batch") (Op.constNat (H * D)).castNatToInt)
            (Op.mul .int .nil (Op.ref .int [] "cur_head") (Op.constNat D).castNatToInt))
          (Op.ref .nat [BD] "offs_d").castNatToInt)))
     (Op.div .real .scalarR (Op.ref .real [BD] "acc") (Op.ref .real [] "sum_exp"))
     (.mask (Op.lt .nat .scalarR (Op.ref .nat [BD] "offs_d") (Op.constNat D)))] := rfl

theorem phi_keeps (H S D Q BD : Nat) :
    keepsStmts fdX ((phiKernel H S D Q BD).toAlgKernel.body.drop 3).dropLast = Bool.true := rfl

/-- Row `flash_decode2_phi`: per-program write frame of the original kernel;
masked lanes `offs_d ≥ D` write nothing. -/
theorem flash_decode2_phi_frame (H S D Q BD G0 G1 : Nat) (idx : GridIndex (grid2D G0 G1))
    (s t : BlockState)
    (h : exec (phiKernel H S D Q BD).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ fdFoot H D BD D idx (r, o) → t.mem r o = s.mem r o := by
  unfold exec at h
  rw [phi_split] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run (phi_keeps H S D Q BD) h
  obtain ⟨offs, act, hoff, hact, hw⟩ := store_region_writeWithin _ _ _ _ h2
  simp [stepStmts, stepStmt, evalOp] at h1
  subst h1
  have r1 := hk.2.2.2.2 "cur_batch" (by simp [fdX]) .int []
  have r2 := hk.2.2.2.2 "cur_head" (by simp [fdX]) .int []
  have r3 := hk.2.2.2.2 "offs_d" (by simp [fdX]) .nat [BD]
  simp [BlockState.setReg] at r1 r2 r3
  simp [evalOp, r1, r2, r3, NumericDType.add, NumericDType.mul] at hoff
  simp [storeActive, r3] at hact
  subst hoff hact
  intro r o hno
  rw [← hw r o ?_, hk.1]
  · simp [BlockState.setReg]
  · rintro ⟨i, hi, he⟩
    apply hno
    simp only [Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    refine ⟨rfl, i.1.val, i.1.isLt, ?_, ?_⟩
    · simpa [ComparableDType.lt] using hi
    · simp only [← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast]
      rfl

/-- Row `flash_decode2_phi`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift. Requires only `G1 ≤ H`; the mask bounds the lanes.
Structural only; no floating-point value is claimed. -/
theorem flash_decode2_phi_structural (H S D Q BD G0 G1 : Nat) (hG1 : G1 ≤ H)
    (s : BlockState) :
    (∀ i j : GridIndex (grid2D G0 G1), i ≠ j → ∀ a,
      fdFoot H D BD D i a → fdFoot H D BD D j a → False) ∧
    (∀ (idx : GridIndex (grid2D G0 G1)) a, fdFoot H D BD D idx a →
      a.1 = "O" ∧ a.2 < G0 * (H * D)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary (phiKernel H S D Q BD).toAlgKernel (grid2D G0 G1) s F →
      ∀ r o, (∀ idx : GridIndex (grid2D G0 G1), ¬ fdFoot H D BD D idx (r, o)) →
        F.mem r o = s.mem r o) ∧
    ((∀ idx : GridIndex (grid2D G0 G1), ∃ t,
        exec (phiKernel H S D Q BD).toAlgKernel (s.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary (phiKernel H S D Q BD).toAlgKernel
        (grid2D G0 G1) s F, ∀ idx, (hL.frames idx).writes = fdFoot H D BD D idx) :=
  ⟨fd_foot_disjoint (Nat.le_refl D) hG1, fd_foot_inBounds (Nat.le_refl D) hG1,
    fun _ hL => launch_frame _ (fun idx => flash_decode2_phi_frame H S D Q BD G0 G1 idx s) hL,
    launch_of_runs _ (fun idx => flash_decode2_phi_frame H S D Q BD G0 G1 idx s)
      (fd_foot_disjoint (Nat.le_refl D) hG1)⟩

end FlashDecode2

/-! ### Strided three-level address injectivity -/

/-- Offsets `b * so + h * sh + i * sd` with `h < G1`, `i < BD`, `0 < sd`,
`BD * sd ≤ sh` and `G1 * sh ≤ so` determine `(b, h, i)`. -/
theorem strided_inj {so sh sd BD G1 b h i b' h' i' : Nat} (hsd : 0 < sd) (hdh : BD * sd ≤ sh)
    (hho : G1 * sh ≤ so) (hh : h < G1) (hi : i < BD) (hh' : h' < G1) (hi' : i' < BD)
    (e : b * so + h * sh + i * sd = b' * so + h' * sh + i' * sd) :
    b = b' ∧ h = h' ∧ i = i' := by
  have lt_i : ∀ {x}, x < BD → x * sd < sh := fun hx =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hx hsd) hdh
  have lt_h : ∀ (y x : Nat), y < G1 → x < BD → y * sh + x * sd < so := fun y x hy hx =>
    calc y * sh + x * sd < y * sh + sh := by have := lt_i hx; omega
      _ = (y + 1) * sh := by rw [Nat.succ_mul]
      _ ≤ G1 * sh := Nat.mul_le_mul_right _ hy
      _ ≤ so := hho
  have e1 : b * so + (h * sh + i * sd) = b' * so + (h' * sh + i' * sd) := by
    simpa [Nat.add_assoc] using e
  obtain ⟨rfl, e2⟩ := mr_inj (lt_h _ _ hh hi) (lt_h _ _ hh' hi') e1
  obtain ⟨rfl, e3⟩ := mr_inj (lt_i hi) (lt_i hi') e2
  exact ⟨rfl, rfl, Nat.eq_of_mul_eq_mul_right hsd e3⟩

theorem strided_lt {so sh sd BD G0 G1 b h i : Nat} (hsd : 0 < sd) (hdh : BD * sd ≤ sh)
    (hho : G1 * sh ≤ so) (hb : b < G0) (hh : h < G1) (hi : i < BD) :
    b * so + h * sh + i * sd < G0 * so := by
  have h1 : i * sd < sh := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hi hsd) hdh
  have h2 : h * sh + i * sd < so :=
    calc h * sh + i * sd < h * sh + sh := by omega
      _ = (h + 1) * sh := by rw [Nat.succ_mul]
      _ ≤ G1 * sh := Nat.mul_le_mul_right _ hh
      _ ≤ so := hho
  calc b * so + h * sh + i * sd < b * so + so := by omega
    _ = (b + 1) * so := by rw [Nat.succ_mul]
    _ ≤ G0 * so := Nat.mul_le_mul_right _ hb

/-! ## Rows `token_attn_reduceV` and `token_attn_mistral` -/

section TokenAttn

/-- Address registers of the token-attention output store. -/
def tokX : List RegName := ["cur_batch", "cur_head", "offs_d"]

/-- Output footprint of program `(b, h)`: lanes `i < BD` at
`b * so + h * sh + i * sd` in region `Out`. -/
def tokFoot (Out : RegionName) (so sh sd BD : Nat) {G0 G1 : Nat}
    (idx : GridIndex (grid2D G0 G1)) : WriteFootprint :=
  fun a => a.1 = Out ∧ ∃ i, i < BD ∧ a.2 = idx.toPids 0 * so + idx.toPids 1 * sh + i * sd

theorem tok_foot_disjoint {Out : RegionName} {so sh sd BD G0 G1 : Nat} (hsd : 0 < sd)
    (hdh : BD * sd ≤ sh) (hho : G1 * sh ≤ so)
    (i j : GridIndex (grid2D G0 G1)) (hij : i ≠ j) (a : MemCellAddr) :
    tokFoot Out so sh sd BD i a → tokFoot Out so sh sd BD j a → False := by
  rintro ⟨_, x, hx, hax⟩ ⟨_, y, hy, hay⟩
  obtain ⟨e0, e1, -⟩ := strided_inj hsd hdh hho (grid2D_pid1_lt i) hx (grid2D_pid1_lt j) hy
    (hax.symm.trans hay)
  exact hij (grid2D_ext e0 e1)

theorem tok_foot_inBounds {Out : RegionName} {so sh sd BD G0 G1 : Nat} (hsd : 0 < sd)
    (hdh : BD * sd ≤ sh) (hho : G1 * sh ≤ so)
    (idx : GridIndex (grid2D G0 G1)) (a : MemCellAddr) (ha : tokFoot Out so sh sd BD idx a) :
    a.1 = Out ∧ a.2 < G0 * so := by
  obtain ⟨h1, x, hx, hax⟩ := ha
  rw [hax]
  exact ⟨h1, strided_lt hsd hdh hho (grid2D_pid0_lt idx) (grid2D_pid1_lt idx) hx⟩

/-- Shared tail: from the state after the kept middle, the three-statement
output tail writes only `tokFoot`. -/
theorem tok_tail_frame {Out : RegionName} {d : FloatDType} {so sh sd BD G0 G1 : Nat}
    (idx : GridIndex (grid2D G0 G1)) (s s2 t : BlockState)
    (hb : s2.regs .nat [] "cur_batch" = some (Tile.scalar (idx.toPids 0)))
    (hh : s2.regs .nat [] "cur_head" = some (Tile.scalar (idx.toPids 1)))
    (hd : s2.regs .nat [BD] "offs_d" = some (Tile.vec fun i => (i : Nat)))
    (hm : s2.mem = s.mem)
    (h : stepStmts
      [.assign .nat [BD] "off_o" (Op.add .nat .scalarL
          (Op.add .nat .nil (Op.mul .nat .nil (Op.ref .nat [] "cur_batch") (Op.constNat so))
            (Op.mul .nat .nil (Op.ref .nat [] "cur_head") (Op.constNat sh)))
          (Op.mul .nat .scalarR (Op.ref .nat [BD] "offs_d") (Op.constNat sd))),
       .assign .ptr [BD] "out_ptrs" (Op.ptrAdd .scalarL (Op.ptrBase Out) (Op.ref .nat [BD] "off_o")),
       .store d.toTileDType [BD] (.ptr (Op.ref .ptr [BD] "out_ptrs"))
         (Op.ref d.toTileDType [BD] "acc") .none] s2 = some t) :
    ∀ r o, ¬ tokFoot Out so sh sd BD idx (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu2
  obtain ⟨ptrs, act, hp, hact, hw⟩ := store_ptr_writeWithin _ _ _ (single_run h2)
  simp [hb, hh, hd] at hv1
  subst hv1
  simp [evalOp, BlockState.setReg] at hv2
  subst hv2
  simp [BlockState.setReg] at hp
  subst hp
  intro r o hno
  rw [← hw r o ?_]
  · simp [BlockState.setReg, hm]
  · rintro ⟨i, _, he⟩
    apply hno
    simp [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul] at he
    obtain ⟨rfl, rfl⟩ := he
    exact ⟨rfl, i.1.val, i.1.isLt, rfl⟩

/-- Shared prefix: the five address statements leave `cur_batch`, `cur_head`
and `offs_d` at the program ids and the lane range. -/
theorem tok_prefix {G0 G1 kv BN BD : Nat} (idx : GridIndex (grid2D G0 G1)) (s s1 : BlockState)
    (h : stepStmts
      [.assign .nat [] "cur_batch" (Op.programId 0), .assign .nat [] "cur_head" (Op.programId 1),
       .assign .nat [] "cur_kv_head" (Op.floorDiv .nat .nil (Op.ref .nat [] "cur_head")
         ((Op.ne .nat .nil (Op.constNat kv) (Op.constNat 0)).natRequire (Op.constNat kv))),
       .assign .nat [BN] "offs_n" (Op.arange BN), .assign .nat [BD] "offs_d" (Op.arange BD)]
      (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .nat [] "cur_batch" = some (Tile.scalar (idx.toPids 0)) ∧
    s1.regs .nat [] "cur_head" = some (Tile.scalar (idx.toPids 1)) ∧
    s1.regs .nat [BD] "offs_d" = some (Tile.vec fun i => (i : Nat)) := by
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu2
  obtain ⟨u3, hu3, h3⟩ := cons_inv h2
  obtain ⟨v3, -, rfl⟩ := assign_inv hu3
  obtain ⟨u4, hu4, h4⟩ := cons_inv h3
  obtain ⟨v4, -, rfl⟩ := assign_inv hu4
  obtain ⟨u5, hu5, h5⟩ := cons_inv h4
  obtain ⟨v5, hv5, rfl⟩ := assign_inv hu5
  simp at h5
  subst h5
  simp at hv1 hv2 hv5
  subst hv1 hv2 hv5
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg] <;> rfl

open VeriTile.Bench.Repairs.TokenAttnReduceV in
/-- The original `token_attn_reduceV` body: prefix, kept middle, output tail. -/
theorem reduceV_split (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN : Nat) :
    (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body =
    [.assign .nat [] "cur_batch" (Op.programId 0), .assign .nat [] "cur_head" (Op.programId 1),
     .assign .nat [] "cur_kv_head" (Op.floorDiv .nat .nil (Op.ref .nat [] "cur_head")
       ((Op.ne .nat .nil (Op.constNat kv) (Op.constNat 0)).natRequire (Op.constNat kv))),
     .assign .nat [BN] "offs_n" (Op.arange BN), .assign .nat [BD] "offs_d" (Op.arange BD)] ++
    ((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.drop 5).take 10 ++
    [.assign .nat [BD] "off_o" (Op.add .nat .scalarL
        (Op.add .nat .nil (Op.mul .nat .nil (Op.ref .nat [] "cur_batch") (Op.constNat so))
          (Op.mul .nat .nil (Op.ref .nat [] "cur_head") (Op.constNat sh)))
        (Op.mul .nat .scalarR (Op.ref .nat [BD] "offs_d") (Op.constNat sd))),
     .assign .ptr [BD] "out_ptrs" (Op.ptrAdd .scalarL (Op.ptrBase Out) (Op.ref .nat [BD] "off_o")),
     .store dtype.toTileDType [BD] (.ptr (Op.ref .ptr [BD] "out_ptrs"))
       (Op.ref dtype.toTileDType [BD] "acc") .none] := rfl

open VeriTile.Bench.Repairs.TokenAttnReduceV in
theorem reduceV_keeps (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN : Nat) :
    keepsStmts tokX (((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.drop 5).take 10)
      = Bool.true := rfl

open VeriTile.Bench.Repairs.TokenAttnReduceV in
/-- Row `token_attn_reduceV`: per-program write frame of the original kernel. -/
theorem token_attn_reduceV_frame (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s t : BlockState)
    (h : exec (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel
      (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ tokFoot Out so sh sd BD idx (r, o) → t.mem r o = s.mem r o := by
  unfold exec at h
  rw [reduceV_split] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (reduceV_keeps dtype Prob V Out Req_to_tokens
    B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN) h
  obtain ⟨hm, hb, hh, hd⟩ := tok_prefix idx s s1 h1
  exact tok_tail_frame idx s s2 t
    ((hk.2.2.2.2 "cur_batch" (by simp [tokX]) _ _).trans hb)
    ((hk.2.2.2.2 "cur_head" (by simp [tokX]) _ _).trans hh)
    ((hk.2.2.2.2 "offs_d" (by simp [tokX]) _ _).trans hd)
    (hk.1.trans hm) h2

open VeriTile.Bench.Repairs.TokenAttnReduceV in
/-- Row `token_attn_reduceV`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift. Requires `0 < sd`, `BD * sd ≤ sh` and `G1 * sh ≤ so`
(the store has no mask). Structural only; no floating-point value is claimed. -/
theorem token_attn_reduceV_structural (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 : Nat)
    (hsd : 0 < sd) (hdh : BD * sd ≤ sh) (hho : G1 * sh ≤ so) (s : BlockState) :
    (∀ i j : GridIndex (grid2D G0 G1), i ≠ j → ∀ a,
      tokFoot Out so sh sd BD i a → tokFoot Out so sh sd BD j a → False) ∧
    (∀ (idx : GridIndex (grid2D G0 G1)) a, tokFoot Out so sh sd BD idx a →
      a.1 = Out ∧ a.2 < G0 * so) ∧
    (∀ F, Kernel.GridLaunchedOrdinary (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx
        B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel
        (grid2D G0 G1) s F →
      ∀ r o, (∀ idx : GridIndex (grid2D G0 G1), ¬ tokFoot Out so sh sd BD idx (r, o)) →
        F.mem r o = s.mem r o) ∧
    ((∀ idx : GridIndex (grid2D G0 G1), ∃ t, exec (sourceKernel dtype Prob V Out Req_to_tokens
        B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN
        ).toAlgKernel (s.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary (sourceKernel dtype Prob V Out Req_to_tokens
        B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN
        ).toAlgKernel (grid2D G0 G1) s F,
        ∀ idx, (hL.frames idx).writes = tokFoot Out so sh sd BD idx) :=
  ⟨tok_foot_disjoint hsd hdh hho, tok_foot_inBounds hsd hdh hho,
    fun _ hL => launch_frame _ (fun idx => token_attn_reduceV_frame dtype Prob V Out
      Req_to_tokens B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd
      kv BD BN G0 G1 idx s) hL,
    launch_of_runs _ (fun idx => token_attn_reduceV_frame dtype Prob V Out
      Req_to_tokens B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd
      kv BD BN G0 G1 idx s) (tok_foot_disjoint hsd hdh hho)⟩

open VeriTile.Bench.Repairs.TokenAttnMistral in
/-- The original `token_attn_mistral` body: prefix, kept middle, output tail. -/
theorem mistral_split (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN : Nat) :
    (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body =
    [.assign .nat [] "cur_batch" (Op.programId 0), .assign .nat [] "cur_head" (Op.programId 1),
     .assign .nat [] "cur_kv_head" (Op.floorDiv .nat .nil (Op.ref .nat [] "cur_head")
       ((Op.ne .nat .nil (Op.constNat kv) (Op.constNat 0)).natRequire (Op.constNat kv))),
     .assign .nat [BN] "offs_n" (Op.arange BN), .assign .nat [BD] "offs_d" (Op.arange BD)] ++
    ((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.drop 5).take 11 ++
    [.assign .nat [BD] "off_o" (Op.add .nat .scalarL
        (Op.add .nat .nil (Op.mul .nat .nil (Op.ref .nat [] "cur_batch") (Op.constNat so))
          (Op.mul .nat .nil (Op.ref .nat [] "cur_head") (Op.constNat sh)))
        (Op.mul .nat .scalarR (Op.ref .nat [BD] "offs_d") (Op.constNat sd))),
     .assign .ptr [BD] "out_ptrs" (Op.ptrAdd .scalarL (Op.ptrBase Out) (Op.ref .nat [BD] "off_o")),
     .store dtype.toTileDType [BD] (.ptr (Op.ref .ptr [BD] "out_ptrs"))
       (Op.ref dtype.toTileDType [BD] "acc") .none] := rfl

open VeriTile.Bench.Repairs.TokenAttnMistral in
theorem mistral_keeps (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN : Nat) :
    keepsStmts tokX (((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.drop 5).take 11)
      = Bool.true := rfl

open VeriTile.Bench.Repairs.TokenAttnMistral in
/-- Row `token_attn_mistral`: per-program write frame of the original kernel. -/
theorem token_attn_mistral_frame (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s t : BlockState)
    (h : exec (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel
      (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ tokFoot Out so sh sd BD idx (r, o) → t.mem r o = s.mem r o := by
  unfold exec at h
  rw [mistral_split] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (mistral_keeps dtype Prob V Out Req_to_tokens
    B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN) h
  obtain ⟨hm, hb, hh, hd⟩ := tok_prefix idx s s1 h1
  exact tok_tail_frame idx s s2 t
    ((hk.2.2.2.2 "cur_batch" (by simp [tokX]) _ _).trans hb)
    ((hk.2.2.2.2 "cur_head" (by simp [tokX]) _ _).trans hh)
    ((hk.2.2.2.2 "offs_d" (by simp [tokX]) _ _).trans hd)
    (hk.1.trans hm) h2

open VeriTile.Bench.Repairs.TokenAttnMistral in
/-- Row `token_attn_mistral`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift. Requires `0 < sd`, `BD * sd ≤ sh` and `G1 * sh ≤ so`
(the store has no mask). Structural only; no floating-point value is claimed. -/
theorem token_attn_mistral_structural (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1 : Nat)
    (hsd : 0 < sd) (hdh : BD * sd ≤ sh) (hho : G1 * sh ≤ so) (s : BlockState) :
    (∀ i j : GridIndex (grid2D G0 G1), i ≠ j → ∀ a,
      tokFoot Out so sh sd BD i a → tokFoot Out so sh sd BD j a → False) ∧
    (∀ (idx : GridIndex (grid2D G0 G1)) a, tokFoot Out so sh sd BD idx a →
      a.1 = Out ∧ a.2 < G0 * so) ∧
    (∀ F, Kernel.GridLaunchedOrdinary (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx
        B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel
        (grid2D G0 G1) s F →
      ∀ r o, (∀ idx : GridIndex (grid2D G0 G1), ¬ tokFoot Out so sh sd BD idx (r, o)) →
        F.mem r o = s.mem r o) ∧
    ((∀ idx : GridIndex (grid2D G0 G1), ∃ t, exec (sourceKernel dtype Prob V Out Req_to_tokens
        B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN
        ).toAlgKernel (s.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary (sourceKernel dtype Prob V Out Req_to_tokens
        B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN
        ).toAlgKernel (grid2D G0 G1) s F,
        ∀ idx, (hL.frames idx).writes = tokFoot Out so sh sd BD idx) :=
  ⟨tok_foot_disjoint hsd hdh hho, tok_foot_inBounds hsd hdh hho,
    fun _ hL => launch_frame _ (fun idx => token_attn_mistral_frame dtype Prob V Out
      Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd
      kv sw BD BN G0 G1 idx s) hL,
    launch_of_runs _ (fun idx => token_attn_mistral_frame dtype Prob V Out
      Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd
      kv sw BD BN G0 G1 idx s) (tok_foot_disjoint hsd hdh hho)⟩

end TokenAttn

/-! ## Premise and footprint witnesses

Concrete parameters satisfy every premise above, and the footprints are not
empty: program `(0, 1)` of a `(1, 2)` grid owns a named output cell and the
neighbouring program does not. These witnesses do not show that a program
runs; the frame theorems hold for every successful run. -/

/-- Program `(0, 1)` of the `(1, 2)` grid. -/
def idx01 : GridIndex (grid2D 1 2) := fun ax => ⟨ax.val, by fin_cases ax <;> decide⟩

/-- Program `(0, 0)` of the `(1, 2)` grid. -/
def idx00 : GridIndex (grid2D 1 2) := fun ax => ⟨0, by fin_cases ax <;> decide⟩

theorem witness_footprints :
    -- flash_decode2 premises at H = 2, D = 4, BD = 4, grid (1, 2)
    (4 ≤ 4 ∧ 2 ≤ 2) ∧ fdFoot 2 4 4 4 idx01 ("O", 5) ∧ ¬ fdFoot 2 4 4 4 idx00 ("O", 5) ∧
    -- token premises at so = 8, sh = 4, sd = 1, BD = 4, grid (1, 2)
    (0 < 1 ∧ 4 * 1 ≤ 4 ∧ 2 * 4 ≤ 8) ∧ tokFoot "Out" 8 4 1 4 idx01 ("Out", 5) ∧
      ¬ tokFoot "Out" 8 4 1 4 idx00 ("Out", 5) := by
  refine ⟨by decide, ⟨rfl, 1, by decide, by decide, rfl⟩, ?_, by decide, ⟨rfl, 1, by decide, rfl⟩, ?_⟩
  · rintro ⟨-, i, hi, -, he⟩
    change 5 = 0 * (2 * 4) + 0 * 4 + i at he
    omega
  · rintro ⟨-, i, hi, he⟩
    change 5 = 0 * 8 + 0 * 4 + i * 1 at he
    omega

/-! ## Audits -/

#axiomsClean flash_decode2_llama_frame

#axiomsClean flash_decode2_llama_structural

#axiomsClean flash_decode2_phi_frame

#axiomsClean flash_decode2_phi_structural

#axiomsClean token_attn_reduceV_frame

#axiomsClean token_attn_reduceV_structural

#axiomsClean token_attn_mistral_frame

#axiomsClean token_attn_mistral_structural

#axiomsClean witness_footprints

/--
info: Trust assumptions used by flash_decode2_llama_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_llama_frame

/--
info: Trust assumptions used by flash_decode2_llama_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_llama_structural

/--
info: Trust assumptions used by flash_decode2_phi_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_phi_frame

/--
info: Trust assumptions used by flash_decode2_phi_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_phi_structural

/--
info: Trust assumptions used by token_attn_reduceV_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_reduceV_frame

/--
info: Trust assumptions used by token_attn_reduceV_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_reduceV_structural

/--
info: Trust assumptions used by token_attn_mistral_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_mistral_frame

/--
info: Trust assumptions used by token_attn_mistral_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_mistral_structural

/--
info: Trust assumptions used by witness_footprints:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_footprints

end VeriTile.Bench.Equiv.Examples.StructuralAttn2
