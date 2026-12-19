import bench.nanogpt.dropout.triton.RealCorrect
import VeriTile.Triton.Launch.Composition
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Whole-grid real-semantics correctness (`Kernel.GridLaunchedOrdinary`) and
shifted-offset negative control for the nanoGPT Triton dropout kernels (#213).

For any element count `n : Nat`, power-of-two `BLOCK_SIZE` (`ArangeSizeDomain B`),
and grid block count `numBlocks` covering `n` (`n ≤ numBlocks * B`, including
the host's `Source.gridCount n B = cdiv(n, B)` with partial tail blocks):
- Each 1D program `pid : Fin numBlocks` owns the disjoint in-bounds write slice
  `{ (dst, pid * B + j) | j : Fin B ∧ pid * B + j < n }` and leaves every
  tail-masked lane (`pid * B + j ≥ n`) and exterior cell untouched.
- `forward_grid` / `forward_grid_cdiv`: an ordinary grid launch exists, and
  EVERY ordinary grid launch writes `out_ptr[i] = forward p (seedInt seed) xs i`
  (both as a tagged real `MemCell` and via `readMemValue .real`) for all
  `i : Fin n` and preserves every cell outside `out_ptr[0..n-1]`.
- `backward_grid` / `backward_grid_cdiv`: identical whole-grid result for
  `dropout_backward_kernel` against `Spec.backward`.
- `forward_backward_grid_same_mask_and_deriv`: ties forward and backward whole-grid
  launches over the same `(n, p, seed, B, numBlocks)` to the exact same keep mask
  and partial derivative `dy[i] * deriv (forwardCell p (seedInt seed) i) (xs i)`.
- `backward_shifted_grid` and `shifted_backward_grid_fails_spec`: whole-grid
  execution of the negative control (`dropout_backward_shifted_kernel`), proving
  strict disagreement with `Spec.backward` on every ordinary grid launch whenever
  `keepMask p (seedInt seed) i ≠ keepMask p (seedInt seed) (i + 1)` and `dy[i] ≠ 0`.

Explicit non-claims:
1. Does NOT claim equality with PyTorch's random stream (`torch.nn.Dropout`).
2. Makes NO probabilistic or distributional claim.
3. Claim boundary: exact real-arithmetic (dtype-erased) semantics over the
   upstream `GridLaunchedOrdinary` model; no IEEE-754 floating-point claim. -/
namespace VeriTile.Bench.NanoGPT.Dropout.Triton

open VeriTile VeriTile.Triton
open VeriTile.Bench.NanoGPT.Dropout

private def firstAxis (numBlocks : Nat) : Fin (Grid.mk [numBlocks]).rank :=
  ⟨0, Nat.zero_lt_one⟩

private def gridIdx (numBlocks : Nat) (p : Fin numBlocks) : GridIndex ⟨[numBlocks]⟩ := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact p

private theorem gridIdx_firstAxis (numBlocks : Nat) (p : Fin numBlocks) :
    gridIdx numBlocks p (firstAxis numBlocks) = p := rfl

private theorem gridIndex_eq_of_firstAxis {numBlocks : Nat} {p q : GridIndex ⟨[numBlocks]⟩}
    (h : (p (firstAxis numBlocks)).val = (q (firstAxis numBlocks)).val) : p = q := by
  funext ax
  obtain ⟨a, ha⟩ := ax
  have hlt : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact Fin.ext h

private theorem withGridIndex_readMemValue {numBlocks : Nat} (s : BlockState)
    (idx : GridIndex ⟨[numBlocks]⟩) (d : TileDType) (r : RegionName) (i : Nat) :
    (s.withGridIndex idx).readMemValue d r i = s.readMemValue d r i := rfl

private theorem block_tile_disjoint {B : Nat} (hB : 0 < B) {p q : Nat}
    {j₁ j₂ : Fin B} (heq : p * B + j₁.val = q * B + j₂.val) : p = q := by
  have hdiv := congrArg (· / B) heq
  simpa [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt j₁.isLt,
    Nat.div_eq_of_lt j₂.isLt] using hdiv

private theorem gridCount_covers (n B : Nat) (hB : 0 < B) :
    n ≤ Source.gridCount n B * B := by
  unfold Source.gridCount
  have h := Nat.div_add_mod (n + B - 1) B
  have hmod : (n + B - 1) % B < B := Nat.mod_lt _ hB
  rw [Nat.mul_comm] at h
  omega

private theorem grid_of_masked_block_write
    (k : ComputeKernel) (dst : RegionName) (n numBlocks B : Nat)
    (hB : 0 < B) (hCover : n ≤ numBlocks * B)
    (s : BlockState) (expected : Fin n → ℝ)
    (hstep : ∀ p : Fin numBlocks,
      ∃ t, exec k.toAlgKernel (s.withGridIndex (gridIdx numBlocks p)) = some t ∧
        (∀ j : Fin B, (h : p.val * B + j.val < n) →
          t.mem dst (p.val * B + j.val) = MemCell.of .real (some (expected ⟨p.val * B + j.val, h⟩))) ∧
        (∀ r o, (r ≠ dst ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ p.val * B + j.val) →
          t.mem r o = s.mem r o)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k.toAlgKernel ⟨[numBlocks]⟩ s sFinal →
      (∀ i : Fin n, sFinal.mem dst i.val = MemCell.of .real (some (expected i))) ∧
      (∀ i : Fin n, sFinal.readMemValue .real dst i.val = some (expected i)) ∧
      (∀ r o, (r ≠ dst ∨ n ≤ o) → sFinal.mem r o = s.mem r o) := by
  classical
  let grid : Grid := ⟨[numBlocks]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec k.toAlgKernel (s.withGridIndex idx) = some t ∧
        (∀ j : Fin B, (h : (idx (firstAxis numBlocks)).val * B + j.val < n) →
          t.mem dst ((idx (firstAxis numBlocks)).val * B + j.val) =
            MemCell.of .real (some (expected ⟨(idx (firstAxis numBlocks)).val * B + j.val, h⟩))) ∧
        (∀ r o, (r ≠ dst ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ (idx (firstAxis numBlocks)).val * B + j.val) →
          t.mem r o = s.mem r o) := by
    intro idx
    have heq : gridIdx numBlocks (idx (firstAxis numBlocks)) = idx :=
      gridIndex_eq_of_firstAxis rfl
    simpa only [heq] using hstep (idx (firstAxis numBlocks))
  let frames : Kernel.GridFrames k.toAlgKernel grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun a =>
      a.1 = dst ∧ a.2 < n ∧ ∃ j : Fin B, a.2 = (idx (firstAxis numBlocks)).val * B + j.val
    h_writeWithin := by
      intro r o hnot
      refine Eq.symm ((hrun idx).choose_spec.2.2 r o ?_)
      by_cases hr : r = dst
      · by_cases hlt : o < n
        · right; right
          intro j ho
          exact hnot ⟨hr, hlt, ⟨j, ho⟩⟩
        · exact Or.inr (Or.inl (Nat.le_of_not_lt hlt))
      · exact Or.inl hr }
  have disjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    rcases hp with ⟨_, _, j₁, ho₁⟩
    rcases hq with ⟨_, _, j₂, ho₂⟩
    exact hne (gridIndex_eq_of_firstAxis (block_tile_disjoint hB (ho₁.symm.trans ho₂)))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, disjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hFinal_eq : ∀ m : GridIndex grid, (hLaunch.frames m).final = (hrun m).choose := by
    intro m
    have h1 := (hLaunch.frames m).h_exec
    have h2 := (hrun m).choose_spec.1
    rw [h2, Option.some.injEq] at h1
    exact h1.symm
  have hFinal_tile : ∀ (m : GridIndex grid) (j : Fin B)
      (h : (m (firstAxis numBlocks)).val * B + j.val < n),
      (hLaunch.frames m).final.mem dst ((m (firstAxis numBlocks)).val * B + j.val) =
        MemCell.of .real (some (expected ⟨(m (firstAxis numBlocks)).val * B + j.val, h⟩)) := by
    intro m j hj
    rw [hFinal_eq m]
    exact (hrun m).choose_spec.2.1 j hj
  have hFinal_other : ∀ (m : GridIndex grid) (r : RegionName) (o : Nat),
      (r ≠ dst ∨ n ≤ o ∨ ∀ j : Fin B, o ≠ (m (firstAxis numBlocks)).val * B + j.val) →
      (hLaunch.frames m).final.mem r o = s.mem r o := by
    intro m r o hcond
    rw [hFinal_eq m]
    exact (hrun m).choose_spec.2.2 r o hcond
  have hcell_eq : ∀ i : Fin n, sFinal.mem dst i.val = MemCell.of .real (some (expected i)) := by
    intro i
    have hi_mul : i.val < B * numBlocks := by
      rw [Nat.mul_comm]
      exact lt_of_lt_of_le i.isLt hCover
    let p : Fin numBlocks := ⟨i.val / B, Nat.div_lt_of_lt_mul hi_mul⟩
    let j : Fin B := ⟨i.val % B, Nat.mod_lt i.val hB⟩
    let idx : GridIndex grid := gridIdx numBlocks p
    have hdecomp : (idx (firstAxis numBlocks)).val * B + j.val = i.val := by
      simp only [idx, gridIdx_firstAxis, p, j]
      rw [Nat.mul_comm]
      exact Nat.div_add_mod i.val B
    have hidx_val : (hLaunch.frames idx).final.mem dst i.val =
        MemCell.of .real (some (expected i)) := by
      have hj_lt : (idx (firstAxis numBlocks)).val * B + j.val < n := hdecomp ▸ i.isLt
      have h := hFinal_tile idx j hj_lt
      have hfin : (⟨(idx (firstAxis numBlocks)).val * B + j.val, hj_lt⟩ : Fin n) = i :=
        Fin.ext hdecomp
      rw [hfin] at h
      simpa only [hdecomp] using h
    by_cases hw : (hLaunch.frames idx).writes (dst, i.val)
    · rw [hLaunch.observeOrdinaryCell idx dst i.val hw, hidx_val]
    · have hs : s.mem dst i.val = MemCell.of .real (some (expected i)) := by
        rw [← hidx_val]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx) dst i.val hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (dst, i.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : ∀ k : Fin B, i.val ≠ (m (firstAxis numBlocks)).val * B + k.val := by
          intro k hEq
          have hpq := block_tile_disjoint hB (hdecomp.trans hEq)
          exact hmi (gridIndex_eq_of_firstAxis hpq.symm)
        rw [hLaunch.observeOrdinaryCell m dst i.val hm,
          hFinal_other m dst i.val (Or.inr (Or.inr hne)), hs]
      · rw [hLaunch.observeUnwrittenCell dst i.val hfp, hs]
  refine ⟨hcell_eq, ?_, ?_⟩
  · intro i
    rw [BlockState.readMemValue_real]
    congr 1
    unfold BlockState.readMem
    rw [hcell_eq i]
    simp [MemCell.readAs, MemCell.of]
  · intro r o hout
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m r o hm]
      apply hFinal_other m r o
      rcases hout with hr | ho
      · exact Or.inl hr
      · exact Or.inr (Or.inl ho)
    · exact hLaunch.observeUnwrittenCell r o hfp

/-! ### Whole-grid forward and backward correctness -/

/-- Whole-grid real-semantics correctness of `dropout_forward_kernel` over any
1D launch of `numBlocks` programs of width `B` covering `n` elements (including
partial tail blocks). -/
theorem forward_grid (x_ptr out_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (s : BlockState) (xs : Fin n → ℝ)
    (hx : ∀ i : Fin n, s.readMemValue .real x_ptr i.val = some (xs i)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s sFinal →
      (∀ i : Fin n, sFinal.mem out_ptr i.val =
        MemCell.of .real (some (forward p (Source.seedInt seed) xs i))) ∧
      (∀ i : Fin n, sFinal.readMemValue .real out_ptr i.val =
        some (forward p (Source.seedInt seed) xs i)) ∧
      (∀ r o, (r ≠ out_ptr ∨ n ≤ o) → sFinal.mem r o = s.mem r o) := by
  apply grid_of_masked_block_write
    (Source.forwardKernel x_ptr out_ptr n p seed B hBlock)
    out_ptr n numBlocks B hBlock.1 hCover s (forward p (Source.seedInt seed) xs)
  intro pid
  have hpid : (s.withGridIndex (gridIdx numBlocks pid)).pids 0 = pid.val :=
    BlockState.withGridIndex_pids_in_rank s (gridIdx numBlocks pid) (firstAxis numBlocks)
  have hOff : (s.withGridIndex (gridIdx numBlocks pid)).pids 0 * B + B ≤ 2 ^ 31 := by
    rw [hpid]
    have hmul : (pid.val + 1) * B ≤ numBlocks * B := Nat.mul_le_mul_right B pid.isLt
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  obtain ⟨t, hEx, _, hMem, _, hFrame⟩ :=
    forward_exec x_ptr out_ptr n p seed B hBlock
      (s.withGridIndex (gridIdx numBlocks pid)) xs hSeed hOff
      (fun j hj => by
        rw [withGridIndex_readMemValue]
        exact hx ⟨(s.withGridIndex (gridIdx numBlocks pid)).pids 0 * B + j.val, hj⟩)
  refine ⟨t, hEx, ?_, ?_⟩
  · intro j hj
    simpa only [hpid] using hMem j (by simpa only [hpid] using hj)
  · intro r o hcond
    simpa [BlockState.withGridIndex] using hFrame r o (by simpa only [hpid] using hcond)

/-- Whole-grid specialization of `forward_grid` to the host launch grid
`numBlocks = Source.gridCount n B` (`triton.cdiv(n, B)`). -/
theorem forward_grid_cdiv (x_ptr out_ptr : RegionName)
    (n B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hBound : Source.gridCount n B * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (s : BlockState) (xs : Fin n → ℝ)
    (hx : ∀ i : Fin n, s.readMemValue .real x_ptr i.val = some (xs i)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[Source.gridCount n B]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[Source.gridCount n B]⟩ s sFinal →
      (∀ i : Fin n, sFinal.mem out_ptr i.val =
        MemCell.of .real (some (forward p (Source.seedInt seed) xs i))) ∧
      (∀ i : Fin n, sFinal.readMemValue .real out_ptr i.val =
        some (forward p (Source.seedInt seed) xs i)) ∧
      (∀ r o, (r ≠ out_ptr ∨ n ≤ o) → sFinal.mem r o = s.mem r o) :=
  forward_grid x_ptr out_ptr n (Source.gridCount n B) B hBlock
    (gridCount_covers n B hBlock.1) hBound p seed hSeed s xs hx

/-- Whole-grid real-semantics correctness of `dropout_backward_kernel` over any
1D launch of `numBlocks` programs of width `B` covering `n` elements (including
partial tail blocks). -/
theorem backward_grid (dy_ptr dx_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (s : BlockState) (dys : Fin n → ℝ)
    (hdy : ∀ i : Fin n, s.readMemValue .real dy_ptr i.val = some (dys i)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s sFinal →
      (∀ i : Fin n, sFinal.mem dx_ptr i.val =
        MemCell.of .real (some (backward p (Source.seedInt seed) dys i))) ∧
      (∀ i : Fin n, sFinal.readMemValue .real dx_ptr i.val =
        some (backward p (Source.seedInt seed) dys i)) ∧
      (∀ r o, (r ≠ dx_ptr ∨ n ≤ o) → sFinal.mem r o = s.mem r o) := by
  apply grid_of_masked_block_write
    (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock)
    dx_ptr n numBlocks B hBlock.1 hCover s (backward p (Source.seedInt seed) dys)
  intro pid
  have hpid : (s.withGridIndex (gridIdx numBlocks pid)).pids 0 = pid.val :=
    BlockState.withGridIndex_pids_in_rank s (gridIdx numBlocks pid) (firstAxis numBlocks)
  have hOff : (s.withGridIndex (gridIdx numBlocks pid)).pids 0 * B + B ≤ 2 ^ 31 := by
    rw [hpid]
    have hmul : (pid.val + 1) * B ≤ numBlocks * B := Nat.mul_le_mul_right B pid.isLt
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  obtain ⟨t, hEx, _, hMem, _, hFrame⟩ :=
    backward_exec dy_ptr dx_ptr n p seed B hBlock
      (s.withGridIndex (gridIdx numBlocks pid)) dys hSeed hOff
      (fun j hj => by
        rw [withGridIndex_readMemValue]
        exact hdy ⟨(s.withGridIndex (gridIdx numBlocks pid)).pids 0 * B + j.val, hj⟩)
  refine ⟨t, hEx, ?_, ?_⟩
  · intro j hj
    simpa only [hpid] using hMem j (by simpa only [hpid] using hj)
  · intro r o hcond
    simpa [BlockState.withGridIndex] using hFrame r o (by simpa only [hpid] using hcond)

/-- Whole-grid specialization of `backward_grid` to the host launch grid
`numBlocks = Source.gridCount n B` (`triton.cdiv(n, B)`). -/
theorem backward_grid_cdiv (dy_ptr dx_ptr : RegionName)
    (n B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hBound : Source.gridCount n B * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (s : BlockState) (dys : Fin n → ℝ)
    (hdy : ∀ i : Fin n, s.readMemValue .real dy_ptr i.val = some (dys i)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[Source.gridCount n B]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[Source.gridCount n B]⟩ s sFinal →
      (∀ i : Fin n, sFinal.mem dx_ptr i.val =
        MemCell.of .real (some (backward p (Source.seedInt seed) dys i))) ∧
      (∀ i : Fin n, sFinal.readMemValue .real dx_ptr i.val =
        some (backward p (Source.seedInt seed) dys i)) ∧
      (∀ r o, (r ≠ dx_ptr ∨ n ≤ o) → sFinal.mem r o = s.mem r o) :=
  backward_grid dy_ptr dx_ptr n (Source.gridCount n B) B hBlock
    (gridCount_covers n B hBlock.1) hBound p seed hSeed s dys hdy

/-- Whole-grid forward/backward mask identity and exact partial derivative theorem:
for any ordinary forward launch `sFinalF` and ordinary backward launch `sFinalB`
sharing `(n, p, seed, B, numBlocks)`, at every `i : Fin n`:
1. `sFinalB.readMemValue .real dx_ptr i = some (dys i * deriv (forwardCell p (seedInt seed) i) (xs i))`,
2. For `p < 1` and nonzero `xs i`, `dys i`, the forward and backward outputs
   are nonzero on the exact same elements (`sFinalF.readMem out_ptr i ≠ 0 ↔ sFinalB.readMem dx_ptr i ≠ 0`). -/
theorem forward_backward_grid_same_mask_and_deriv
    (x_ptr out_ptr dy_ptr dx_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (sf sb : BlockState) (xs dys : Fin n → ℝ)
    (hx : ∀ i : Fin n, sf.readMemValue .real x_ptr i.val = some (xs i))
    (hdy : ∀ i : Fin n, sb.readMemValue .real dy_ptr i.val = some (dys i))
    (sFinalF sFinalB : BlockState)
    (hLaunchF : Kernel.GridLaunchedOrdinary
      (Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
      ⟨[numBlocks]⟩ sf sFinalF)
    (hLaunchB : Kernel.GridLaunchedOrdinary
      (Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
      ⟨[numBlocks]⟩ sb sFinalB) :
    (∀ i : Fin n,
      sFinalB.readMemValue .real dx_ptr i.val =
        some (dys i * deriv (forwardCell p (Source.seedInt seed) i.val) (xs i))) ∧
    (p < 1 → ∀ i : Fin n, xs i ≠ 0 → dys i ≠ 0 →
      (sFinalF.readMem out_ptr i.val ≠ 0 ↔ sFinalB.readMem dx_ptr i.val ≠ 0)) := by
  have hF := (forward_grid x_ptr out_ptr n numBlocks B hBlock hCover hBound p seed hSeed sf xs hx).2
    sFinalF hLaunchF
  have hB := (backward_grid dy_ptr dx_ptr n numBlocks B hBlock hCover hBound p seed hSeed sb dys hdy).2
    sFinalB hLaunchB
  refine ⟨fun i => ?_, fun hp i hxi hdyi => ?_⟩
  · rw [hB.2.1 i]
    exact congrArg some (backwardCell_eq_deriv p (Source.seedInt seed) i.val (xs i) (dys i))
  · have hrf : sFinalF.readMem out_ptr i.val = forwardCell p (Source.seedInt seed) i.val (xs i) := by
      have h := hF.2.1 i
      rw [BlockState.readMemValue_real] at h
      exact Option.some.inj h
    have hrb : sFinalB.readMem dx_ptr i.val = backwardCell p (Source.seedInt seed) i.val (dys i) := by
      have h := hB.2.1 i
      rw [BlockState.readMemValue_real] at h
      exact Option.some.inj h
    rw [hrf, hrb]
    exact (forward_backward_same_mask p (Source.seedInt seed) i.val).2 hp (xs i) (dys i) hxi hdyi

/-! ### Whole-grid negative control (`dropout_backward_shifted_kernel`) -/

/-- Whole-grid execution of `dropout_backward_shifted_kernel` (`offsets + 1`). -/
theorem backward_shifted_grid (dy_ptr dx_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B + 1 ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (s : BlockState) (dys : Fin n → ℝ)
    (hdy : ∀ i : Fin n, s.readMemValue .real dy_ptr i.val = some (dys i)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s sFinal →
      (∀ i : Fin n, sFinal.mem dx_ptr i.val =
        MemCell.of .real (some (backwardCell p (Source.seedInt seed) (i.val + 1) (dys i)))) ∧
      (∀ i : Fin n, sFinal.readMemValue .real dx_ptr i.val =
        some (backwardCell p (Source.seedInt seed) (i.val + 1) (dys i))) ∧
      (∀ r o, (r ≠ dx_ptr ∨ n ≤ o) → sFinal.mem r o = s.mem r o) := by
  apply grid_of_masked_block_write
    (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock)
    dx_ptr n numBlocks B hBlock.1 hCover s
    (fun i => backwardCell p (Source.seedInt seed) (i.val + 1) (dys i))
  intro pid
  have hpid : (s.withGridIndex (gridIdx numBlocks pid)).pids 0 = pid.val :=
    BlockState.withGridIndex_pids_in_rank s (gridIdx numBlocks pid) (firstAxis numBlocks)
  have hOff : (s.withGridIndex (gridIdx numBlocks pid)).pids 0 * B + B + 1 ≤ 2 ^ 31 := by
    rw [hpid]
    have hmul : (pid.val + 1) * B ≤ numBlocks * B := Nat.mul_le_mul_right B pid.isLt
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  obtain ⟨t, hEx, _, hMem, _, hFrame⟩ :=
    backward_shifted_exec dy_ptr dx_ptr n p seed B hBlock
      (s.withGridIndex (gridIdx numBlocks pid)) dys hSeed hOff
      (fun j hj => by
        rw [withGridIndex_readMemValue]
        exact hdy ⟨(s.withGridIndex (gridIdx numBlocks pid)).pids 0 * B + j.val, hj⟩)
  refine ⟨t, hEx, ?_, ?_⟩
  · intro j hj
    simpa only [hpid] using hMem j (by simpa only [hpid] using hj)
  · intro r o hcond
    simpa [BlockState.withGridIndex] using hFrame r o (by simpa only [hpid] using hcond)

/-- Whole-grid negative control: every ordinary grid launch of
`dropout_backward_shifted_kernel` strictly disagrees with `Spec.backward` at
every index `i : Fin n` whose keep mask flips under `i ↦ i + 1` and where
`dys i ≠ 0` (`p < 1`). -/
theorem shifted_backward_grid_fails_spec (dy_ptr dx_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B + 1 ≤ 2 ^ 31)
    (p : ℝ) (hp : p < 1) (seed : IntegerArgument) (hSeed : Source.seedValid seed)
    (s : BlockState) (dys : Fin n → ℝ)
    (hdy : ∀ i : Fin n, s.readMemValue .real dy_ptr i.val = some (dys i))
    (i : Fin n) (hdy_ne : dys i ≠ 0)
    (hMaskNe : keepMask p (Source.seedInt seed) i.val ≠
      keepMask p (Source.seedInt seed) (i.val + 1)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.backwardShiftedKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ s sFinal →
      sFinal.readMemValue .real dx_ptr i.val ≠
        some (backward p (Source.seedInt seed) dys i) := by
  obtain ⟨hex, hall⟩ :=
    backward_shifted_grid dy_ptr dx_ptr n numBlocks B hBlock hCover hBound p seed hSeed s dys hdy
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  rw [(hall sFinal hLaunch).2.1 i]
  intro h
  exact shifted_backward_disagrees_of_mask_ne p hp (Source.seedInt seed) dys i hdy_ne hMaskNe
    (Option.some.inj h)

#axiomsClean forward_grid
#axiomsClean forward_grid_cdiv
#axiomsClean backward_grid
#axiomsClean backward_grid_cdiv
#axiomsClean forward_backward_grid_same_mask_and_deriv
#axiomsClean backward_shifted_grid
#axiomsClean shifted_backward_grid_fails_spec

#print_trust_assumptions forward_grid
#print_trust_assumptions forward_grid_cdiv
#print_trust_assumptions backward_grid
#print_trust_assumptions backward_grid_cdiv
#print_trust_assumptions forward_backward_grid_same_mask_and_deriv
#print_trust_assumptions backward_shifted_grid
#print_trust_assumptions shifted_backward_grid_fails_spec

end VeriTile.Bench.NanoGPT.Dropout.Triton
