import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics
import bench.nanogpt.generate.sample.Spec
import bench.nanogpt.generate.sample.triton.Kernels

namespace VeriTile.Bench.NanoGPT.Generate.Sample

open VeriTile VeriTile.Triton

noncomputable section

set_option maxRecDepth 24000
set_option maxHeartbeats 3000000

/-- Underlying mathematical integer of an explicit Triton integer call argument. -/
def seedInt : IntegerArgument → Int
  | .i32 v | .i64 v => v
  | .u32 v | .u64 v => (v : Int)

/-- Source integer-ABI range condition for `seed` in `tl.rand(seed, pid)`. -/
def seedValid : IntegerArgument → Prop
  | .i32 v => Random.IntegerType.i32.inRange v = Bool.true
  | .i64 v => Random.IntegerType.i64.inRange v = Bool.true
  | .u32 v => Random.IntegerType.u32.inRange (v : Int) = Bool.true
  | .u64 v => Random.IntegerType.u64.inRange (v : Int) = Bool.true

/-- Deterministic Philox uniform draw `u = tl.rand(seed, row)` (default 10 rounds,
int32 offset width) produced by `sample_kernel` for row `row`. -/
def drawUniform (seed : IntegerArgument) (row : Nat) : ℝ :=
  Random.randReal (seedInt seed) (row : Int) .bits32 10

theorem drawUniform_range (seed : IntegerArgument) (row : Nat) :
    0 ≤ drawUniform seed row ∧ drawUniform seed row < 1 := by
  have h := Random.randReal_range (seedInt seed) (row : Int) .bits32 10
  exact ⟨h.1, h.2.2⟩

/-- Erased-dtype Real-semantics kernel of `sample_kernel`. -/
def sampleAlg (Probs Out : RegionName) (seed : IntegerArgument) (V BLOCK_V : Nat) : AlgKernel :=
  (Source.sample_kernel Probs Out seed V BLOCK_V).eraseDType.toAlgKernel

local macro "openSource" : tactic => `(tactic| simp only [
  sampleAlg, Source.sample_kernel,
  ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody,
  ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
  ComputeOp.toAlgorithm?, ComputeKernel.eraseDType, Kernel.eraseDType,
  Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
  MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
  NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType,
  Except.bind, bind, List.map])

private theorem foldl_realAdd_some {α : Type*} (f : α → ℝ) (l : List α) (a : ℝ) :
    (l.map fun x => (some (f x) : WithBot ℝ)).foldl WithBot.realAdd (some a) =
      some (a + (l.map f).sum) := by
  induction l generalizing a with
  | nil => simp [List.foldl]
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.foldl]
    have hadd : WithBot.realAdd (some a) (some (f x)) = some (a + f x) := rfl
    rw [hadd, ih (a + f x), add_assoc]

private theorem list_map_toList_sum {α : Type*} (S : Finset α) (f : α → ℝ) :
    (S.toList.map f).sum = ∑ k ∈ S, f k := by
  rw [Finset.sum_eq_multiset_sum, ← Finset.coe_toList S]
  rfl

private theorem sum_fin_pad {M : Type*} [AddCommMonoid M] {V B : Nat} (hVB : V ≤ B)
    (f : Nat → M) : (∑ j : Fin B, if j.val < V then f j.val else 0) = ∑ c : Fin V, f c.val := by
  rw [Fin.sum_univ_eq_sum_range (fun j => if j < V then f j else 0) B,
    Fin.sum_univ_eq_sum_range f V, ← Finset.sum_filter]
  congr 1
  ext j
  simp only [Finset.mem_filter, Finset.mem_range]
  omega

/-- The masked count of the kernel, as a sum of `some 1` and `some 0` lanes. -/
private theorem sum_indicator {B : Nat} {inst : Fintype (Fin B)} (P : Fin B → Prop)
    {dec : DecidablePred P} :
    (@Finset.sum (Fin B) (TileCarrier .real) _ (@Finset.univ (Fin B) inst) fun j =>
      @ite (TileCarrier .real) (P j) (dec j) (some 1) (some 0)) =
      (some ((@Finset.filter (Fin B) P dec (@Finset.univ (Fin B) inst)).card : ℝ) :
        TileCarrier .real) := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  have hcongr : (@Finset.sum (Fin B) (TileCarrier .real) _ Finset.univ fun j =>
      @ite (TileCarrier .real) (P j) (dec j) (some 1) (some 0)) =
      @Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ fun j =>
        (some (@ite ℝ (P j) (dec j) 1 0) : WithBot ℝ) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h : P j <;> simp [h]
  rw [hcongr, WithBot.sum_someTerm_eq_some]
  congr 1
  rw [Finset.sum_boole]

/-- The lanes below `V` that satisfy `Q`, counted over the padded block. -/
private theorem card_pad {B V : Nat} (hVB : V ≤ B) {inst : Fintype (Fin B)} (Q : Nat → Prop)
    [DecidablePred Q] (P : Fin B → Prop) {decP : DecidablePred P}
    (hP : ∀ j : Fin B, P j ↔ j.val < V ∧ Q j.val) :
    (@Finset.filter (Fin B) P decP (@Finset.univ _ inst)).card =
      (Finset.univ.filter fun i : Fin V => Q i.val).card := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  rw [Finset.card_filter, Finset.card_filter]
  rw [Finset.sum_congr rfl (fun (j : Fin B) _ => (show (@ite Nat (P j) (decP j) 1 0) =
      if j.val < V then (if Q j.val then 1 else 0) else 0 by
    by_cases h1 : j.val < V <;> by_cases h2 : Q j.val <;> simp [hP, h1, h2]))]
  exact sum_fin_pad hVB (fun n => if Q n then 1 else 0)

/-- Inclusive prefix sum on lane `j < V` of the padded 1D tile equals
`cumProb (fun c : Fin V => f c.val) (j + 1)`. -/
private theorem scan_tile_eq_cumProb {V B : Nat} (hVB : V ≤ B) (f : Nat → ℝ)
    (j : Fin B) (hj : j.val < V) :
    (Tile.scan ScanOp.sum 0 ScanDirection.forward
      ({ data := fun i : TileIndex [B] =>
        if i.1.val < V then (some (f i.1.val) : WithBot ℝ) else some 0 } : Tile .real [B])).data
        (j, PUnit.unit) =
      some (cumProb (fun c : Fin V => f c.val) (j.val + 1)) := by
  rw [Tile.scan_data, ScanOp.eval_sum]
  change ((((Finset.univ : Finset (Fin B)).filter fun k => k.val ≤ j.val).toList.map
      fun k => if k.val < V then (some (f k.val) : WithBot ℝ) else some 0).foldl
        WithBot.realAdd (some 0)) = _
  let g : Fin B → ℝ := fun k => if k.val < V then f k.val else 0
  have hmap : (((Finset.univ : Finset (Fin B)).filter fun k => k.val ≤ j.val).toList.map
        fun k => if k.val < V then (some (f k.val) : WithBot ℝ) else some 0) =
      (((Finset.univ : Finset (Fin B)).filter fun k => k.val ≤ j.val).toList.map
        fun k => (some (g k) : WithBot ℝ)) := by
    refine List.map_congr_left fun k _ => ?_
    by_cases hk : k.val < V <;> simp [g, hk]
  rw [hmap, foldl_realAdd_some, zero_add]
  congr 1
  rw [list_map_toList_sum, cumProb_eq_sum_le]
  refine Finset.sum_bij (fun (k : Fin B) hk =>
      ⟨k.val, lt_of_le_of_lt (Finset.mem_filter.mp hk).2 hj⟩) ?_ ?_ ?_ ?_
  · intro k hk
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hk).2⟩
  · intro a _ b _ hab
    exact Fin.ext (by simpa using congrArg Fin.val hab)
  · intro c hc
    have hcle : c.val ≤ j.val := (Finset.mem_filter.mp hc).2
    exact ⟨⟨c.val, lt_of_lt_of_le c.isLt hVB⟩,
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, hcle⟩, rfl⟩
  · intro k hk
    have hlt : k.val < V := lt_of_le_of_lt (Finset.mem_filter.mp hk).2 hj
    simp [g, hlt]

private theorem pid_inRange_i32 {n : Nat} (hn : n < 2 ^ 31) :
    Random.IntegerType.i32.inRange (n : Int) = Bool.true := by
  simp only [Random.IntegerType.inRange, decide_eq_true_eq]
  omega

private theorem count_reduce_eq {V BLOCK_V : Nat} (hVB : V ≤ BLOCK_V) (f : Nat → ℝ) (u : ℝ)
    (hprob : IsProbDist (fun c : Fin V => f c.val)) (hu : u < 1) :
    (@Finset.sum (Fin BLOCK_V) (TileCarrier .real) _ Finset.univ fun j =>
      if j.val < V ∧
          (Tile.scan ScanOp.sum 0 ScanDirection.forward
            ({ data := fun i : TileIndex [BLOCK_V] =>
                if i.1.val < V then (some (f i.1.val) : WithBot ℝ) else some 0 } :
              Tile .real [BLOCK_V])).data (j, PUnit.unit) ≤ some u
      then (some 1 : TileCarrier .real) else some 0) =
    (some (sampleIndex (fun c : Fin V => f c.val) u : ℝ) : TileCarrier .real) := by
  rw [sum_indicator (B := BLOCK_V) (fun j : Fin BLOCK_V =>
    j.val < V ∧
      (Tile.scan ScanOp.sum 0 ScanDirection.forward
        ({ data := fun i : TileIndex [BLOCK_V] =>
            if i.1.val < V then (some (f i.1.val) : WithBot ℝ) else some 0 } :
          Tile .real [BLOCK_V])).data (j, PUnit.unit) ≤ some u)]
  congr 1
  rw [sampleIndex_eq_countCdfLe hprob hu]
  unfold countCdfLe
  congr 1
  refine card_pad hVB (fun n => cumProb (fun c : Fin V => f c.val) (n + 1) ≤ u) _ ?_
  intro j
  by_cases hj : j.val < V
  · have hscan := scan_tile_eq_cumProb hVB f j hj
    simp only [hj, true_and, hscan]
    exact WithBot.coe_le_coe
  · simp [hj]

private theorem finish_write (Probs Out : RegionName) (V BLOCK_V : Nat) (hVB : V ≤ BLOCK_V)
    (s : BlockState) (u : ℝ) (hu : u < 1)
    (hprob : IsProbDist (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))) :
    let v :=
      (@Finset.sum (Fin BLOCK_V) (TileCarrier .real) _ Finset.univ fun j =>
        if j.val < V ∧
            (Tile.scan ScanOp.sum 0 ScanDirection.forward
              ({ data := fun i : TileIndex [BLOCK_V] =>
                  if i.1.val < V then (some (s.readMem Probs (s.pids 0 * V + i.1.val)) : WithBot ℝ)
                  else some 0 } : Tile .real [BLOCK_V])).data (j, PUnit.unit) ≤ some u
        then (some 1 : TileCarrier .real) else some 0)
    (s.writeMem Out (s.pids 0) (WithBot.unbotD 0 v)).mem Out (s.pids 0) =
      MemCell.real (sampleIndex (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val)) u : ℝ) ∧
    ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) →
      (s.writeMem Out (s.pids 0) (WithBot.unbotD 0 v)).mem r o = s.mem r o := by
  intro v
  have hv : v = some (sampleIndex (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val)) u : ℝ) :=
    count_reduce_eq hVB (fun n => s.readMem Probs (s.pids 0 * V + n)) u hprob hu
  refine ⟨?_, fun r o h => ?_⟩
  · rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩, hv]
    rfl
  · rw [BlockState.writeMem_mem, if_neg (fun h' : r = Out ∧ o = s.pids 0 => by
      rcases h with h | h
      · exact h h'.1
      · exact h h'.2)]

private theorem sample_exec_i32 (Probs Out : RegionName) (sv : Int) {V BLOCK_V : Nat}
    (hVB : V ≤ BLOCK_V) (hs : Random.IntegerType.i32.inRange sv = Bool.true) (s : BlockState)
    (hp : Random.IntegerType.i32.inRange (s.pids 0 : Int) = Bool.true)
    (hprob : IsProbDist (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))) :
    ∃ F, exec (sampleAlg Probs Out (.i32 sv) V BLOCK_V) s = some F ∧
      F.mem Out (s.pids 0) =
        MemCell.real (sampleIndex
          (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))
          (drawUniform (.i32 sv) (s.pids 0)) : ℝ) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) → F.mem r o = s.mem r o := by
  openSource
  simp [exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt, ComparableDType.le,
    Option.bind, -Tile.scalar_eta, -Tile.scan_data, -ScanOp.eval_sum,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    Random.IntegerType.offsetWidth,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num, hs, hp]
  have hu := (drawUniform_range (.i32 sv) (s.pids 0)).2
  simpa [drawUniform, seedInt, BlockState.writeMem_mem] using
    finish_write Probs Out V BLOCK_V hVB s (drawUniform (.i32 sv) (s.pids 0)) hu hprob

private theorem sample_exec_i64 (Probs Out : RegionName) (sv : Int) {V BLOCK_V : Nat}
    (hVB : V ≤ BLOCK_V) (hs : Random.IntegerType.i64.inRange sv = Bool.true) (s : BlockState)
    (hp : Random.IntegerType.i32.inRange (s.pids 0 : Int) = Bool.true)
    (hprob : IsProbDist (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))) :
    ∃ F, exec (sampleAlg Probs Out (.i64 sv) V BLOCK_V) s = some F ∧
      F.mem Out (s.pids 0) =
        MemCell.real (sampleIndex
          (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))
          (drawUniform (.i64 sv) (s.pids 0)) : ℝ) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) → F.mem r o = s.mem r o := by
  openSource
  simp [exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt, ComparableDType.le,
    Option.bind, -Tile.scalar_eta, -Tile.scan_data, -ScanOp.eval_sum,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    Random.IntegerType.offsetWidth,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num, hs, hp]
  have hu := (drawUniform_range (.i64 sv) (s.pids 0)).2
  simpa [drawUniform, seedInt, BlockState.writeMem_mem] using
    finish_write Probs Out V BLOCK_V hVB s (drawUniform (.i64 sv) (s.pids 0)) hu hprob

private theorem stepStmts_append (a b : List Stmt) (s : BlockState) :
    stepStmts (a ++ b) s = (stepStmts a s).bind (stepStmts b) := by
  induction a generalizing s with
  | nil => simp
  | cons x xs ih =>
    simp only [List.cons_append, stepStmts]
    cases h : stepStmt x s with
    | none => rfl
    | some s' => simpa [Option.bind] using ih s'

private def uPrefixState (Probs : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) : BlockState :=
  (((((s.setReg "seed" .nat [] (Tile.scalar sv)).setReg
    "pid" .nat [] (Tile.scalar (s.pids 0))).setReg
    "cols" .nat [BLOCK_V] (Tile.vec fun i => i.val)).setReg
    "mask" .bool [BLOCK_V] { data := fun i => decide (i.1.val < V) }).setReg
    "p" .real [BLOCK_V] { data := fun i =>
      if i.1.val < V then some (s.readMem Probs (s.pids 0 * V + i.1.val)) else some 0 }).setReg
    "cdf" .real [BLOCK_V] (Tile.scan ScanOp.sum 0 ScanDirection.forward
      { data := fun i =>
        if i.1.val < V then some (s.readMem Probs (s.pids 0 * V + i.1.val)) else some 0 })

private theorem uPrefixState_seed (Probs : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    (uPrefixState Probs sv V BLOCK_V s).regs .nat [] "seed" = some (Tile.scalar sv) := by
  unfold uPrefixState; simp

private theorem uPrefixState_pid (Probs : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    (uPrefixState Probs sv V BLOCK_V s).regs .nat [] "pid" = some (Tile.scalar (s.pids 0)) := by
  unfold uPrefixState; simp

private theorem uPrefixState_mask (Probs : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    (uPrefixState Probs sv V BLOCK_V s).regs .bool [BLOCK_V] "mask" =
      some { data := fun i => decide (i.1.val < V) } := by
  unfold uPrefixState; simp

private theorem uPrefixState_cdf (Probs : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    (uPrefixState Probs sv V BLOCK_V s).regs .real [BLOCK_V] "cdf" =
      some (Tile.scan ScanOp.sum 0 ScanDirection.forward
        ({ data := fun i : TileIndex [BLOCK_V] =>
          if i.1.val < V then some (s.readMem Probs (s.pids 0 * V + i.1.val)) else some 0 } :
          Tile .real [BLOCK_V])) := by
  unfold uPrefixState; simp

private theorem uPrefixState_mem (Probs : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    (uPrefixState Probs sv V BLOCK_V s).mem = s.mem := rfl

private theorem sample_u32_pre (Probs Out : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    stepStmts ((sampleAlg Probs Out (.u32 sv) V BLOCK_V).body.take 6) s =
      some (uPrefixState Probs sv V BLOCK_V s) := by
  openSource
  unfold uPrefixState
  simp [stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Option.bind, -Tile.scalar_eta, -Tile.scan_data, -ScanOp.eval_sum,
    show (0.0 : ℝ) = 0 by norm_num]
  rfl

private theorem sample_u64_pre (Probs Out : RegionName) (sv V BLOCK_V : Nat) (s : BlockState) :
    stepStmts ((sampleAlg Probs Out (.u64 sv) V BLOCK_V).body.take 6) s =
      some (uPrefixState Probs sv V BLOCK_V s) := by
  openSource
  unfold uPrefixState
  simp [stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Option.bind, -Tile.scalar_eta, -Tile.scan_data, -ScanOp.eval_sum,
    show (0.0 : ℝ) = 0 by norm_num]
  rfl

private theorem step_rand_u (st : Random.IntegerType) (sv : Nat) (s6 : BlockState)
    (hseed : s6.regs .nat [] "seed" = some (Tile.scalar sv))
    (hpid : s6.regs .nat [] "pid" = some (Tile.scalar (s6.pids 0)))
    (hs : st.inRange (sv : Int) = Bool.true)
    (hp : Random.IntegerType.i32.inRange (s6.pids 0 : Int) = Bool.true) :
    stepStmt (Stmt.assign .real [] "u"
      (Op.rand { seedType := st, offsetType := .i32 }
        (Op.ref .nat [] "seed").castNatToInt (Op.ref .nat [] "pid").castNatToInt)) s6 =
    some (s6.setReg "u" .real []
      { data := fun _ => some (Random.randReal (Int.ofNat sv) (Int.ofNat (s6.pids 0)) .bits32 10) }) := by
  have hvalid : ({ seedType := st, offsetType := Random.IntegerType.i32 } :
      Random.SourceProfile).inputsValid (Int.ofNat sv)
        (fun _ : TileIndex [] => Int.ofNat (s6.pids 0)) = Bool.true := by
    rw [Random.SourceProfile.inputsValid_iff]
    exact ⟨by simpa [Int.ofNat_eq_natCast] using hs,
      fun _ => by simpa [Int.ofNat_eq_natCast] using hp⟩
  simp only [stepStmt, evalOp.eq_def, hseed, hpid, Tile.scalar, bind, Option.bind,
    hvalid, ↓reduceIte, Random.IntegerType.offsetWidth]

private theorem sample_exec_u32 (Probs Out : RegionName) (sv : Nat) {V BLOCK_V : Nat}
    (hVB : V ≤ BLOCK_V) (hs : Random.IntegerType.u32.inRange (sv : Int) = Bool.true) (s : BlockState)
    (hp : Random.IntegerType.i32.inRange (s.pids 0 : Int) = Bool.true)
    (hprob : IsProbDist (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))) :
    ∃ F, exec (sampleAlg Probs Out (.u32 sv) V BLOCK_V) s = some F ∧
      F.mem Out (s.pids 0) =
        MemCell.real (sampleIndex
          (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))
          (drawUniform (.u32 sv) (s.pids 0)) : ℝ) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) → F.mem r o = s.mem r o := by
  rw [exec]
  have hsplit : stepStmts (sampleAlg Probs Out (.u32 sv) V BLOCK_V).body s =
      (stepStmts ((sampleAlg Probs Out (.u32 sv) V BLOCK_V).body.take 6) s).bind
        (stepStmts ((sampleAlg Probs Out (.u32 sv) V BLOCK_V).body.drop 6)) := by
    rw [← stepStmts_append, List.take_append_drop]
  rw [hsplit, sample_u32_pre, Option.bind_some]
  have hseedReg := uPrefixState_seed Probs sv V BLOCK_V s
  have hpidReg := uPrefixState_pid Probs sv V BLOCK_V s
  have hmaskReg := uPrefixState_mask Probs sv V BLOCK_V s
  have hcdfReg := uPrefixState_cdf Probs sv V BLOCK_V s
  have hs6_mem := uPrefixState_mem Probs sv V BLOCK_V s
  have hs6_pids : (uPrefixState Probs sv V BLOCK_V s).pids 0 = s.pids 0 := rfl
  generalize hs6 : uPrefixState Probs sv V BLOCK_V s = s6
    at hseedReg hpidReg hmaskReg hcdfReg hs6_mem hs6_pids ⊢
  have hp' : Random.IntegerType.i32.inRange (s6.pids 0 : Int) = Bool.true := by
    rw [hs6_pids]; exact hp
  openSource
  dsimp only [List.drop]
  rw [stepStmts, step_rand_u .u32 sv s6 hseedReg (by rw [hs6_pids]; exact hpidReg) hs hp']
  simp only [hs6_pids]
  simp [stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, ComparableDType.le, Option.bind,
    -Tile.scalar_eta, -Tile.scan_data, -ScanOp.eval_sum,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    hpidReg, hmaskReg, hcdfReg,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num]
  have hu := (drawUniform_range (.u32 sv) (s.pids 0)).2
  simpa [drawUniform, seedInt, BlockState.writeMem_mem, hs6_mem, Int.ofNat_eq_natCast] using
    finish_write Probs Out V BLOCK_V hVB s (drawUniform (.u32 sv) (s.pids 0)) hu hprob

private theorem sample_exec_u64 (Probs Out : RegionName) (sv : Nat) {V BLOCK_V : Nat}
    (hVB : V ≤ BLOCK_V) (hs : Random.IntegerType.u64.inRange (sv : Int) = Bool.true) (s : BlockState)
    (hp : Random.IntegerType.i32.inRange (s.pids 0 : Int) = Bool.true)
    (hprob : IsProbDist (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))) :
    ∃ F, exec (sampleAlg Probs Out (.u64 sv) V BLOCK_V) s = some F ∧
      F.mem Out (s.pids 0) =
        MemCell.real (sampleIndex
          (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))
          (drawUniform (.u64 sv) (s.pids 0)) : ℝ) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) → F.mem r o = s.mem r o := by
  rw [exec]
  have hsplit : stepStmts (sampleAlg Probs Out (.u64 sv) V BLOCK_V).body s =
      (stepStmts ((sampleAlg Probs Out (.u64 sv) V BLOCK_V).body.take 6) s).bind
        (stepStmts ((sampleAlg Probs Out (.u64 sv) V BLOCK_V).body.drop 6)) := by
    rw [← stepStmts_append, List.take_append_drop]
  rw [hsplit, sample_u64_pre, Option.bind_some]
  have hseedReg := uPrefixState_seed Probs sv V BLOCK_V s
  have hpidReg := uPrefixState_pid Probs sv V BLOCK_V s
  have hmaskReg := uPrefixState_mask Probs sv V BLOCK_V s
  have hcdfReg := uPrefixState_cdf Probs sv V BLOCK_V s
  have hs6_mem := uPrefixState_mem Probs sv V BLOCK_V s
  have hs6_pids : (uPrefixState Probs sv V BLOCK_V s).pids 0 = s.pids 0 := rfl
  generalize hs6 : uPrefixState Probs sv V BLOCK_V s = s6
    at hseedReg hpidReg hmaskReg hcdfReg hs6_mem hs6_pids ⊢
  have hp' : Random.IntegerType.i32.inRange (s6.pids 0 : Int) = Bool.true := by
    rw [hs6_pids]; exact hp
  openSource
  dsimp only [List.drop]
  rw [stepStmts, step_rand_u .u64 sv s6 hseedReg (by rw [hs6_pids]; exact hpidReg) hs hp']
  simp only [hs6_pids]
  simp [stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, ComparableDType.le, Option.bind,
    -Tile.scalar_eta, -Tile.scan_data, -ScanOp.eval_sum,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    hpidReg, hmaskReg, hcdfReg,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num]
  have hu := (drawUniform_range (.u64 sv) (s.pids 0)).2
  simpa [drawUniform, seedInt, BlockState.writeMem_mem, hs6_mem, Int.ofNat_eq_natCast] using
    finish_write Probs Out V BLOCK_V hVB s (drawUniform (.u64 sv) (s.pids 0)) hu hprob

/-- Per-program correctness. Program `pid` of `sample_kernel` reads probability
row `pid` (`0 < V ≤ BLOCK_V`), computes its inclusive CDF via `tl.cumsum`, draws
the deterministic Philox uniform scalar `u = drawUniform seed pid ∈ [0, 1)`, and
stores `sampleIndex row u` at `Out[pid]`. It writes no other cell. Real
semantics of the dtype-erased kernel: no floating-point claim. -/
theorem sample_exec (Probs Out : RegionName) (seed : IntegerArgument) {V BLOCK_V : Nat}
    (_hV : 0 < V) (hVB : V ≤ BLOCK_V) (hseed : seedValid seed) (s : BlockState)
    (hpid : s.pids 0 < 2 ^ 31)
    (hprob : IsProbDist (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))) :
    ∃ F, exec (sampleAlg Probs Out seed V BLOCK_V) s = some F ∧
      F.mem Out (s.pids 0) =
        MemCell.real (sampleIndex
          (fun c : Fin V => s.readMem Probs (s.pids 0 * V + c.val))
          (drawUniform seed (s.pids 0)) : ℝ) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) → F.mem r o = s.mem r o := by
  have hp := pid_inRange_i32 hpid
  cases seed with
  | i32 sv => exact sample_exec_i32 Probs Out sv hVB hseed s hp hprob
  | i64 sv => exact sample_exec_i64 Probs Out sv hVB hseed s hp hprob
  | u32 sv => exact sample_exec_u32 Probs Out sv hVB hseed s hp hprob
  | u64 sv => exact sample_exec_u64 Probs Out sv hVB hseed s hp hprob

#axiomsClean sample_exec

end

end VeriTile.Bench.NanoGPT.Generate.Sample
