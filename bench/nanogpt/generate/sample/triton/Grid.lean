import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Launch.Composition
import bench.nanogpt.generate.sample.triton.Correct

/-! Whole-grid Real-semantics correctness of `sample_kernel` (#226) over a 1D
launch of `rows` programs, the launch of `multinomial_sample` in `sample.py`.
Program `pid` owns the output cell `Out[pid]` and writes no other cell. -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample

open VeriTile VeriTile.Triton

private def firstAxis (n : Nat) : Fin (Grid.mk [n]).rank := ⟨0, Nat.zero_lt_one⟩

private def gridIdx (n : Nat) (j : Fin n) : GridIndex ⟨[n]⟩ := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact j

private theorem gridIdx_firstAxis (n : Nat) (j : Fin n) :
    gridIdx n j (firstAxis n) = j := rfl

private theorem withGridIndex_readMem {n : Nat} (s : BlockState) (idx : GridIndex ⟨[n]⟩)
    (r : RegionName) (i : Nat) : (s.withGridIndex idx).readMem r i = s.readMem r i := rfl

private theorem gridIndex_eq_of_firstAxis {n : Nat} {p q : GridIndex ⟨[n]⟩}
    (h : (p (firstAxis n)).val = (q (firstAxis n)).val) : p = q := by
  funext ax
  obtain ⟨a, ha⟩ := ax
  have hlt : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact Fin.ext h

/-- A 1D kernel whose program `j` writes exactly `out[j]` with `vals j`
(same pointwise-write grid lemma as `topk/triton/Grid.lean`). -/
private theorem grid_of_pointwise_write (k : AlgKernel) (out : RegionName) (n : Nat)
    (s : BlockState) (vals : Fin n → ℝ)
    (hstep : ∀ j : Fin n,
      ∃ t, exec k (s.withGridIndex (gridIdx n j)) = some t ∧
        t.mem = ((s.withGridIndex (gridIdx n j)).writeMemTyped .real out j.val (some (vals j))).mem) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k ⟨[n]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k ⟨[n]⟩ s sFinal →
      (∀ j : Fin n, sFinal.mem out j.val = MemCell.of .real (some (vals j))) ∧
      (∀ r i, (r ≠ out ∨ n ≤ i) → sFinal.mem r i = s.mem r i) := by
  classical
  let grid : Grid := ⟨[n]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec k (s.withGridIndex idx) = some t ∧
        t.mem = ((s.withGridIndex idx).writeMemTyped .real out
          (idx (firstAxis n)).val (some (vals (idx (firstAxis n))))).mem := by
    intro idx
    have heq : gridIdx n (idx (firstAxis n)) = idx :=
      gridIndex_eq_of_firstAxis rfl
    simpa only [heq] using hstep (idx (firstAxis n))
  let frames : Kernel.GridFrames k grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun a => a = (out, (idx (firstAxis n)).val)
    h_writeWithin := by
      intro r i hnot
      rw [(hrun idx).choose_spec.2]
      have hne : r ≠ out ∨ i ≠ (idx (firstAxis n)).val := by
        by_contra h
        push Not at h
        exact hnot (Prod.ext h.1 h.2)
      rcases hne with hr | hi
      · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hr]
      · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hi] }
  have disjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    exact hne (gridIndex_eq_of_firstAxis (congrArg Prod.snd (hp.symm.trans hq)))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, disjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hFinal_mem : ∀ m : GridIndex grid,
      (hLaunch.frames m).final.mem = ((s.withGridIndex m).writeMemTyped .real out
        (m (firstAxis n)).val (some (vals (m (firstAxis n))))).mem := by
    intro m
    obtain ⟨t, hEx, hMem⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hEx, Option.some.injEq] at h
    rw [← h, hMem]
  have hFinal_other : ∀ (m : GridIndex grid) (r : RegionName) (i : Nat),
      (r ≠ out ∨ i ≠ (m (firstAxis n)).val) → (hLaunch.frames m).final.mem r i = s.mem r i := by
    intro m r i hne
    rw [hFinal_mem m]
    rcases hne with hr | hi
    · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hr]
    · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hi]
  have hcell_eq : ∀ j : Fin n, sFinal.mem out j.val = MemCell.of .real (some (vals j)) := by
    intro j
    let idx := gridIdx n j
    have hidx_val : (hLaunch.frames idx).final.mem out j.val = MemCell.of .real (some (vals j)) := by
      rw [hFinal_mem idx]
      simp [idx, gridIdx_firstAxis, BlockState.writeMemTyped, BlockState.writeMemAs]
    by_cases hw : (hLaunch.frames idx).writes (out, j.val)
    · rw [hLaunch.observeOrdinaryCell idx out j.val hw, hidx_val]
    · have hs : s.mem out j.val = MemCell.of .real (some (vals j)) := by
        rw [← hidx_val]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx) out j.val hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (out, j.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : j.val ≠ (m (firstAxis n)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis h.symm)
        rw [hLaunch.observeOrdinaryCell m out j.val hm,
          hFinal_other m out j.val (Or.inr hne), hs]
      · rw [hLaunch.observeUnwrittenCell out j.val hfp, hs]
  refine ⟨hcell_eq, ?_⟩
  intro r i hout
  by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, i)
  · obtain ⟨m, hm⟩ := hfp
    rw [hLaunch.observeOrdinaryCell m r i hm]
    apply hFinal_other m r i
    rcases hout with hr | hi
    · exact Or.inl hr
    · exact Or.inr (Nat.ne_of_gt (lt_of_lt_of_le (m (firstAxis n)).isLt hi))
  · exact hLaunch.observeUnwrittenCell r i hfp

/-- **Headline (Triton).** Over a 1D launch of `rows` programs (`rows ≤ 2^31`)
with `0 < V ≤ BLOCK_V`, a valid source `seed`, and a valid probability
distribution in every row of `Probs`, an ordinary launch exists, and every
ordinary launch writes `Out[r]` to `sampleIndex (row r) (drawUniform seed r)`
(where `drawUniform seed r = tl.rand(seed, r) ∈ [0, 1)`), satisfying the
inverse-CDF specification `IsInverseCDFSample`, and leaves every cell outside
`Out[0 .. rows)` unchanged. Real semantics of the dtype-erased kernel: no
floating-point claim and no claim of equality with `torch.multinomial`. -/
theorem sample_grid (Probs Out : RegionName) (seed : IntegerArgument) {rows V BLOCK_V : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hrows : rows ≤ 2 ^ 31) (hseed : seedValid seed)
    (s : BlockState)
    (hprobs : ∀ r : Fin rows, IsProbDist (fun c : Fin V => s.readMem Probs (r.val * V + c.val))) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (sampleAlg Probs Out seed V BLOCK_V) ⟨[rows]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (sampleAlg Probs Out seed V BLOCK_V) ⟨[rows]⟩ s sFinal →
      (∀ r : Fin rows,
        let row : Fin V → ℝ := fun c => s.readMem Probs (r.val * V + c.val)
        let u : ℝ := drawUniform seed r.val
        let idx : Nat := sampleIndex row u
        sFinal.mem Out r.val = MemCell.real (idx : ℝ) ∧
        ∃ hlt : idx < V, IsInverseCDFSample row u ⟨idx, hlt⟩) ∧
      (∀ reg i, (reg ≠ Out ∨ rows ≤ i) → sFinal.mem reg i = s.mem reg i) := by
  let vals : Fin rows → ℝ := fun r =>
    (sampleIndex (fun c : Fin V => s.readMem Probs (r.val * V + c.val))
      (drawUniform seed r.val) : ℝ)
  obtain ⟨hex, hall⟩ := grid_of_pointwise_write (sampleAlg Probs Out seed V BLOCK_V)
    Out rows s vals (fun r => by
      have hpid : (s.withGridIndex (gridIdx rows r)).pids 0 = r.val :=
        BlockState.withGridIndex_pids_in_rank s (gridIdx rows r) (firstAxis rows)
      have hpidLt : (s.withGridIndex (gridIdx rows r)).pids 0 < 2 ^ 31 := by
        rw [hpid]; exact lt_of_lt_of_le r.isLt hrows
      have hprobR : IsProbDist (fun c : Fin V =>
          (s.withGridIndex (gridIdx rows r)).readMem Probs
            ((s.withGridIndex (gridIdx rows r)).pids 0 * V + c.val)) := by
        simpa only [hpid, withGridIndex_readMem] using hprobs r
      obtain ⟨F, hEx, hOut, hFrame⟩ :=
        sample_exec Probs Out seed hV hVB hseed (s.withGridIndex (gridIdx rows r)) hpidLt hprobR
      simp only [hpid, withGridIndex_readMem] at hOut hFrame
      refine ⟨F, hEx, funext fun reg => funext fun o => ?_⟩
      by_cases h : reg = Out ∧ o = r.val
      · rcases h with ⟨rfl, rfl⟩
        rw [hOut]
        simp [BlockState.writeMemTyped, BlockState.writeMemAs, MemCell.real, vals]
      · rw [hFrame reg o (by tauto)]
        simp [BlockState.writeMemTyped, BlockState.writeMemAs, h])
  refine ⟨hex, fun sFinal hL => ⟨fun r => ?_, (hall sFinal hL).2⟩⟩
  have hu := (drawUniform_range seed r.val).2
  refine ⟨(hall sFinal hL).1 r, sampleIndex_lt (hprobs r) hu, sampleIndex_spec (hprobs r) hu⟩

#axiomsClean sample_grid

end VeriTile.Bench.NanoGPT.Generate.Sample
