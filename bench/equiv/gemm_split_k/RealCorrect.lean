import bench.equiv.gemm_split_k.Proofs.Orders

/-! Whole-launch comparison in the signed V0 serial grid judgment.
The FP32 arithmetic here follows the algorithm erasure to exact reals.
See FPEquiv for the distinct conditional numerical comparison. -/
namespace VeriTile.Bench.GemmSplitK
open Triton Equiv
noncomputable section

def exactOps : Ops MemCell ℝ where
  read c := match c.readAs .real with
    | some (some x) => x
    | _ => 0
  pack := MemCell.real
  cancel := fun _ => rfl
  add := (· + ·)
  mul := (· * ·)

def output (size : Nat) (m : Mem MemCell) := fun j : Fin size => exactOps.read (m "C" j.val)

def formula (size N : Nat) (m : Mem MemCell) := fun j : Fin size =>
  exactOps.update m N j.val 1 0 (output size m j)

def Computes (R : RoundingModel) (k : ComputeKernel) (N parts : Nat) :=
  ∀ s, ∃ f, execR R k.toAlgKernel s = some f ∧
    f.mem = exactOps.effect s.mem N (s.pids 0) parts (s.pids 1)

set_option maxHeartbeats 2400000

@[local simp] private theorem eraseAtomic (m : MemAccess .real []) (x : Op .real []) :
    ComputeStmt.listToAlgorithm? [.atomicAdd .real [] m (.compute (.alg .fp32 x)) .none] =
      .ok [.atomicAdd .real [] m x .none] := rfl

theorem eachBlock (R : RoundingModel) (N : Nat) (hN : 0 < N) :
    Computes R (whole N) N 1 ∧ Computes R (splitK N) N 2 ∧ Computes R (nonAtomic N) N 2 := by
  refine ⟨?_,?_,?_⟩
  all_goals
    intro s
    simp [hN.ne', execR, whole, splitK, nonAtomic, gemmKernel, splitKernel, nonAtomicKernel,
      stepStmtsR, stepStmtR, evalOpR.eq_def, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.mod, IntegralDType.floorDiv,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      BlockState.writeMemTypedR, BlockState.writeMemTyped]
    funext r o
    simp [BlockState.writeMem,BlockState.readMem, Ops.effect, Ops.update, Ops.lane,
      exactOps, Nat.add_mul, Nat.add_assoc]
    rfl

variable {R : RoundingModel} {N size parts : Nat} {k : ComputeKernel}

theorem runFormula (h : Computes R k N parts) (partsOk : parts = 1 ∨ parts = 2)
    (s : BlockState) (order : BlockOrder (.grid (grid size parts))) :
    ∃ f, runPartition R k.toAlgKernel order s = some f ∧
      output size f.mem = formula size N s.mem := by
  cases order with
  | grid xs once all =>
    obtain ⟨f,hf,eq⟩ := exactOps.fold BlockState.mem
      (fun t (i : Ix size parts) => execR R k.toAlgKernel ({s with mem := t.mem}.withGridIndex i))
      N (fun t i => h _) xs s
    refine ⟨f,hf,?_⟩
    funext j
    unfold output formula
    rw [eq]
    rcases partsOk with rfl | rfl
    · rw [oneVisit j xs once all]
      rfl
    · rcases twoVisits j xs once all with e|e <;> rw [e] <;>
        simp [List.foldl,index,GridIndex.toPids,grid,Grid.rank,Ops.update,exactOps,output] <;> ring

/-- Every legal order succeeds, and all have the same output. -/
theorem launches (h : Computes R k N parts) (partsOk : parts = 1 ∨ parts = 2)
    (s : BlockState) (size : Nat) :
    AllOrdersSucceed R k.toAlgKernel (.grid (grid size parts)) s ∧
    ∀ y, GridOutput R k.toAlgKernel (.grid (grid size parts)) s (output size) y ↔
      formula size N s.mem = y := by
  constructor
  · intro ord
    obtain ⟨f,done,_⟩ := runFormula h partsOk s ord
    exact ⟨f,done⟩
  · intro y
    constructor
    · rintro ⟨ord,f,done,rfl⟩
      obtain ⟨g,exec,obs⟩ := runFormula h partsOk s ord
      rw [done] at exec
      exact (Option.some.inj exec ▸ obs.symm)
    · rintro rfl
      exact ⟨.canonical _,runFormula h partsOk s (.canonical _)⟩

/-- On positive M,N the grids have M*N and 2*M*N programs. Read the entire
C window after all blocks. Initial C remains in the sum, including C = 0. -/
theorem gemm_grid_equiv (R : RoundingModel) {M N : Nat} (_m : 0 < M) (_n : 0 < N)
    (s : BlockState) :
    AllOrdersSucceed R (whole N).toAlgKernel (.grid (grid (M*N) 1)) s ∧
    AllOrdersSucceed R (splitK N).toAlgKernel (.grid (grid (M*N) 2)) s ∧
    GridEquiv R (whole N).toAlgKernel (splitK N).toAlgKernel
      (.grid (grid (M*N) 1)) (.grid (grid (M*N) 2)) s (output (M*N)) := by
  obtain ⟨ha,hb,_⟩ := eachBlock R N _n
  obtain ⟨left,a⟩ := launches ha (.inl rfl) s (M*N)
  obtain ⟨right,b⟩ := launches hb (.inr rfl) s (M*N)
  exact ⟨left,right,fun y => (a y).trans (b y).symm⟩

/-- The serial judgment cannot witness a lost update, even after replacing
the RMW by a separate load and store. See Proofs.Interleaving. -/
theorem serial_nonAtomic (R : RoundingModel) (M N : Nat) (s : BlockState) :
    GridEquiv R (whole N).toAlgKernel (nonAtomic N).toAlgKernel
      (.grid (grid (M*N) 1)) (.grid (grid (M*N) 2)) s (output (M*N)) := by
  by_cases h : N = 0
  · subst N
    rw [Nat.mul_zero]
    intro y
    have empty (k : AlgKernel) (parts : Nat) :
        GridOutput R k (.grid (grid 0 parts)) s (output 0) y := by
      have noIndex (i : Ix 0 parts) : False := Fin.elim0 (i ⟨0, by change 0 < 2; decide⟩)
      exact ⟨.grid [] .nil (fun i => (noIndex i).elim), s, rfl, funext fun j => Fin.elim0 j⟩
    exact iff_of_true (empty _ _) (empty _ _)
  obtain ⟨ha,_,hc⟩ := eachBlock R N (Nat.pos_of_ne_zero h)
  exact fun y => ((launches ha (.inl rfl) s _).2 y).trans ((launches hc (.inr rfl) s _).2 y).symm

/-- The mathematical row-major C + A B expression, evaluated at every output
of every actual split order. The grid spans the complete M×N result. -/
theorem split_is_gemm (R : RoundingModel) {M N : Nat} (_m : 0 < M) (n : 0 < N)
    (s : BlockState) (order : BlockOrder (.grid (grid (M*N) 2))) :
    ∃ f, runPartition R (splitK N).toAlgKernel order s = some f ∧
      ∀ j : Fin (M*N), j.val / N < M ∧ j.val % N < N ∧
        f.readMem "C" j.val = s.readMem "C" j.val +
          ∑ k : Fin 4, s.readMem "A" (j.val / N * 4 + k.val) *
            s.readMem "B" (j.val % N + k.val * N) := by
  obtain ⟨f,done,e⟩ := runFormula (eachBlock R N n).2.1 (.inr rfl) s order
  refine ⟨f,done,fun j => ⟨(Nat.div_lt_iff_lt_mul n).2 j.isLt, Nat.mod_lt _ n, ?_⟩⟩
  change output (M*N) f.mem j = _
  rw [e, Fin.sum_univ_four]
  simp only [formula,Ops.update,Ops.lane,output,exactOps,if_true,add_assoc]
  rfl

#axiomsClean split_is_gemm
#axiomsClean gemm_grid_equiv
#axiomsClean serial_nonAtomic

end
end VeriTile.Bench.GemmSplitK
