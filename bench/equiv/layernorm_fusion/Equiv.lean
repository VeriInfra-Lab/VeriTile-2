import bench.equiv.layernorm_fusion.Frames
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! # LayerNorm fusion under the whole-grid judgment (#250)

The observation includes every typed output cell. Padding and non-output
cells are framed. The negative control drops ε from the actual fused source.
-/

namespace VeriTile.Bench.Equiv.LayerNormFusion
open VeriTile Triton VeriTile.Equiv
open VeriTile.Triton.TiledReduction.WelfordRec
noncomputable section

def observe (M N stride : Nat) (m : RegionName → Nat → MemCell)
    (i : GridIndex (rows M)) (j : Fin N) : MemCell :=
  m "y" (i.toPids 0 * stride + j.val)

variable {M N stride : Nat}

/-- Full typed readback for either source and every legal order, including
an explicit frame for gaps between the rows. -/
theorem grid_readback (R : RoundingModel) (online : Bool) (hn : 0 < N)
    (hw : N < 2^64) (hs : N ≤ stride) (ε : ℝ) (s : BlockState)
    (o : BlockOrder (.grid (rows M))) {f : BlockState}
    (run : runPartition R (algorithm online N stride ε) o s = some f) :
    (∀ (i : GridIndex (rows M)) (j : Fin N),
      observe M N stride f.mem i j = outputCell R N stride ε (s.withGridIndex i) j) ∧
    ∀ r n, (∀ i : GridIndex (rows M), (r,n) ∉ writes N stride i) → f.mem r n = s.mem r n := by
  have final := (frame R online M hn hw stride ε s).final_cells
    (independent R online M hn hw hs ε s) o run
  refine ⟨fun i j => ?_, final.1⟩
  obtain ⟨a, ha, cell⟩ := final.2 i
  obtain ⟨b, hb, v, _⟩ := run_row R online hn hw stride ε (s.withGridIndex i)
  rw [hb] at ha
  cases ha
  exact (cell "y" _ ⟨j, rfl⟩).trans (v j)

/-- Both complete kernels induce the same set of observations. Every block
order succeeds and both launches satisfy the signed independence predicate. -/
theorem layernorm_grid (R : RoundingModel) (M : Nat) (hn : 0 < N)
    (hw : N < 2^64) (hs : N ≤ stride) (ε : ℝ) (s : BlockState) :
    (∀ online, BlocksIndependent R (algorithm online N stride ε) s (.grid (rows M))) ∧
    (∀ online, AllOrdersSucceed R (algorithm online N stride ε) (.grid (rows M)) s) ∧
    GridEquiv R (algorithm Bool.false N stride ε) (algorithm Bool.true N stride ε)
      (.grid (rows M)) (.grid (rows M)) s (observe M N stride) := by
  have total := fun online => all_orders R online M hn hw stride ε s
  refine ⟨fun online => (independent R online M hn hw hs ε s).blocks, total, ?_⟩
  let out := { c | ∃ i : GridIndex (rows M), c ∈ writes N stride i }
  apply GridEquiv.of_tiles R _ _
    (independent R Bool.false M hn hw hs ε s) (independent R Bool.true M hn hw hs ε s)
    (total _) (total _) out
  · intro m t eq
    funext i j
    exact eq "y" _ ⟨i, j, rfl⟩
  · rintro r n ⟨i, j, eq⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
    refine ⟨i, i, ⟨j, rfl⟩, ⟨j, rfl⟩, ?_⟩
    intro a b ha hb
    obtain ⟨x, hx, vx, _⟩ := run_row R Bool.false hn hw stride ε (s.withGridIndex i)
    obtain ⟨y, hy, vy, _⟩ := run_row R Bool.true hn hw stride ε (s.withGridIndex i)
    rw [hx] at ha
    rw [hy] at hb
    cases ha
    cases hb
    exact (vx j).trans (vy j).symm

/-- Two nonconstant rows with a padding cell between them and non-constant
per-column affine weights `γ = [2, 4]`, `β = [3, 5]`. The initial output and
padding are real-valued sentinels, distinct from BF16 outputs. -/
def fixture : BlockState :=
  { (default : BlockState) with
    mem := fun r n => MemCell.real
      (if r = "x" then
         if n = 0 then -1 else if n = 1 then 1 else if n = 3 then 2 else 0
       else if r = "γ" then
         if n = 0 then 2 else if n = 1 then 4 else 0
       else if r = "β" then
         if n = 0 then 3 else if n = 1 then 5 else 0
       else 9) }

/-- Expected BF16 values for `fixture` at `ε = 3`: row 0 is `[2, 7]`, row 1 is `[4, 3]`. -/
def fixtureExpected (r j : Fin 2) : ℝ :=
  if r.val = 0 then (if j.val = 0 then 2 else 7)
  else (if j.val = 0 then 4 else 3)

def atRow (r : Fin 2) : GridIndex (rows 2) := fun a =>
  ⟨r.val, by
    have bound := a.isLt
    change a.val < 1 at bound
    have : a.val = 0 := by omega
    simpa [rows, Grid.dim, this] using r.isLt⟩

def bf (v : ℝ) : MemCell := MemCell.of .bf16 (FloatDType.bf16.ofReal v)

private theorem fixture_output (ε : ℝ) (r j : Fin 2) :
    outputCell .triv 2 3 ε (fixture.withGridIndex (atRow r)) j =
      bf ((if r = j then -1 else 1) / Real.sqrt (1 + ε) *
        (if j.val = 0 then 2 else 4) + (if j.val = 0 then 3 else 5)) := by
  fin_cases r <;> fin_cases j <;>
    norm_num [outputCell, twoPassS, twoPassMean, Fin.sum_univ_two, BlockState.readMem,
      fixture, BlockState.withGridIndex, BlockState.withNumPids, BlockState.withPids,
      BlockState.pid, atRow, GridIndex.toPids, rows, Grid.rank, Region.mk.injEq,
      show "γ" ≠ "x" by decide, show "β" ≠ "x" by decide, show "β" ≠ "γ" by decide,
      RoundingModel.triv, bf]

/-- With `ε = 3`, `γ = [2, 4]`, and `β = [3, 5]`, the two rows yield `[2, 7]`
and `[4, 3]`. Both kernels actually run in every order and the padding cell
keeps its sentinel. -/
theorem fixture_readback (online : Bool) (o : BlockOrder (.grid (rows 2))) :
    ∃ f, runPartition .triv (algorithm online 2 3 3) o fixture = some f ∧
      (∀ r j : Fin 2, observe 2 2 3 f.mem (atRow r) j = bf (fixtureExpected r j)) ∧
      f.mem "y" 2 = MemCell.real 9 := by
  obtain ⟨f, run⟩ := all_orders .triv online 2 (by decide : 0 < 2) (by decide) 3 3 fixture o
  have cells := grid_readback .triv online (by decide) (by decide) (by decide) 3 fixture o run
  refine ⟨f, run, fun r j => ?_, ?_⟩
  · rw [cells.1, fixture_output]
    have sqrt4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2^2 by norm_num, Real.sqrt_sq (by norm_num)]
    fin_cases r <;> fin_cases j <;> norm_num [fixtureExpected, sqrt4]
  · rw [cells.2]
    · simp [fixture]
    · rintro i ⟨j, eq⟩
      have := (Prod.mk.inj eq).2
      omega

/-- A missing ε is detectable even with exact rounding. The modified
fused program completes but writes 1 where the two-pass program writes 2. -/
theorem missing_epsilon :
    ¬ GridEquiv .triv (algorithm Bool.false 2 3 3) (algorithm Bool.true 2 3 0)
      (.grid (rows 2)) (.grid (rows 2)) fixture (observe 2 2 3) := by
  intro eq
  obtain ⟨a, ha, va, _⟩ := fixture_readback Bool.false (BlockOrder.canonical (rows 2))
  obtain ⟨o, b, hb, same⟩ := (eq _).mp ⟨_, a, ha, rfl⟩
  have wrong := (grid_readback .triv Bool.true (by decide) (by decide) (by decide) 0 fixture o hb).1
    (atRow 0) 0
  rw [fixture_output, same, va] at wrong
  have inj : Function.Injective bf := by
    intro x y h
    have cells := congrArg (fun c : MemCell => c.readAs .bf16) h
    change some (some x) = some (some y) at cells
    exact Option.some.inj (Option.some.inj cells)
  have mismatch := inj wrong
  norm_num [fixtureExpected] at mismatch

#axiomsClean grid_readback
#axiomsClean layernorm_grid
#axiomsClean fixture_readback
#axiomsClean missing_epsilon

/--
info: Trust assumptions used by grid_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions grid_readback

/--
info: Trust assumptions used by layernorm_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions layernorm_grid

/--
info: Trust assumptions used by fixture_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions fixture_readback

/--
info: Trust assumptions used by missing_epsilon:
  none
-/
#guard_msgs in
#print_trust_assumptions missing_epsilon

end
end VeriTile.Bench.Equiv.LayerNormFusion
