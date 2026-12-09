import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Launch.Composition
import bench.nanogpt.generate.topk.triton.Correct

/-! Whole-grid Real-semantics correctness of `topk_filter_kernel` (#224) over a
1D launch of `rows * V` programs, the launch of `temperature_top_k` in `topk.py`.
Program `pid` owns the output cell `Out[pid]` and writes no other cell. -/
namespace VeriTile.Bench.NanoGPT.Generate.TopK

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

/-- A 1D kernel whose program `j` writes exactly `out[j]` with `vals j` (taken
from the GELU grid lemma of #901, generalised to an arbitrary algorithm kernel). -/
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

/-- **Headline.** Over a 1D launch of `rows * V` programs with `0 < V ≤ BLOCK_V`
(the host picks a power of two) and `1 ≤ k ≤ V`, an ordinary launch exists, and every ordinary
launch writes `Out[r * V + j]` from `temperatureTopK temperature k (row r) j`
and leaves every cell outside `Out[0 .. rows * V)` unchanged.

Removed entries are `⊥` (`-inf`) in the specification; the
model stores `⊥` through its finite fallback, so `Out` holds `unbotD 0` of the
specified value (documents/SemanticCaveats.md, "Storing ⊥"). Triton itself
stores `-inf`. Real semantics: no floating-point claim. -/
theorem filter_grid (Logits Out : RegionName) (temperature : ℝ) {rows V BLOCK_V k : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hk : 1 ≤ k) (hkV : k ≤ V) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (filterAlg Logits Out temperature k V BLOCK_V) ⟨[rows * V]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (filterAlg Logits Out temperature k V BLOCK_V) ⟨[rows * V]⟩ s sFinal →
      (∀ (r : Fin rows) (j : Fin V), sFinal.mem Out (r.val * V + j.val) =
        MemCell.real ((temperatureTopK temperature k
          (fun c : Fin V => s.readMem Logits (r.val * V + c.val)) j).unbotD 0)) ∧
      (∀ reg i, (reg ≠ Out ∨ rows * V ≤ i) → sFinal.mem reg i = s.mem reg i) := by
  let vals : Fin (rows * V) → ℝ := fun p =>
    (temperatureTopK temperature k
      (fun c : Fin V => s.readMem Logits (p.val / V * V + c.val))
      ⟨p.val % V, Nat.mod_lt _ hV⟩).unbotD 0
  obtain ⟨hex, hall⟩ := grid_of_pointwise_write (filterAlg Logits Out temperature k V BLOCK_V)
    Out (rows * V) s vals (fun p => by
      have hpid : (s.withGridIndex (gridIdx (rows * V) p)).pids 0 = p.val :=
        BlockState.withGridIndex_pids_in_rank s (gridIdx (rows * V) p) (firstAxis (rows * V))
      obtain ⟨F, hEx, hOut, hFrame⟩ :=
        filter_exec Logits Out temperature hV hVB hk hkV (s.withGridIndex (gridIdx (rows * V) p))
      simp only [hpid, withGridIndex_readMem] at hOut hFrame
      refine ⟨F, hEx, funext fun r => funext fun o => ?_⟩
      by_cases h : r = Out ∧ o = p.val
      · rcases h with ⟨rfl, rfl⟩
        rw [hOut]
        simp [BlockState.writeMemTyped, BlockState.writeMemAs, MemCell.real, vals]
      · rw [hFrame r o (by tauto)]
        simp [BlockState.writeMemTyped, BlockState.writeMemAs, h])
  refine ⟨hex, fun sFinal hL => ⟨fun r j => ?_, (hall sFinal hL).2⟩⟩
  have hlt : r.val * V + j.val < rows * V := by
    have := r.isLt; have := j.isLt; nlinarith
  have h := (hall sFinal hL).1 ⟨r.val * V + j.val, hlt⟩
  have hdiv : (r.val * V + j.val) / V = r.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hV, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
  have hmod : (r.val * V + j.val) % V = j.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
  rw [h]
  simp only [vals, hdiv, hmod, MemCell.real, Fin.eta]

#axiomsClean filter_grid

end VeriTile.Bench.NanoGPT.Generate.TopK
