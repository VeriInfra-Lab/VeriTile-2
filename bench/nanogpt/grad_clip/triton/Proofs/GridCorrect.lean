import bench.nanogpt.grad_clip.triton.Proofs.TileCorrect
import VeriTile.Triton.Launch.Composition

namespace VeriTile.Bench.NanoGPT.GradClip.TritonSource

open VeriTile.Triton

noncomputable section

private def enter (s : BlockState) (pid : Nat) : BlockState :=
  { s with pids := fun a => if a = 0 then pid else 0
           regs := fun _ _ _ => none }

@[simp] private theorem enter_pid (s : BlockState) (pid : Nat) : (enter s pid).pid = pid := rfl

@[simp] private theorem enter_mem (s : BlockState) (pid : Nat) (r : RegionName) (o : Nat) :
    (enter s pid).mem r o = s.mem r o := rfl

@[simp] private theorem enter_readMem (s : BlockState) (pid : Nat) (r : RegionName) (o : Nat) :
    (enter s pid).readMem r o = s.readMem r o := rfl

theorem readMem_congr {s t : BlockState} {r : RegionName} {o : Nat}
    (h : s.mem r o = t.mem r o) : s.readMem r o = t.readMem r o := by
  simp only [BlockState.readMem, h]

/-- Each program starts with fresh registers and the memory left by the
preceding programs. The correctness lemmas allow every order of the grid. -/
def runGrid (kernel : AlgKernel) : List Nat → BlockState → Option BlockState
  | [], s => some s
  | pid :: tail, s => do
    let next ← exec kernel (enter s pid)
    runGrid kernel tail next

theorem reduce_grid_run_mem (x scratch : RegionName) (separate : x ≠ scratch)
    (n block base : Nat) (square : Bool) (order : List Nat) (s : BlockState) :
    ∃ t, runGrid (reduceMath x scratch n block base square) order s = some t ∧
      (∀ p ∈ order, t.mem scratch (base + p) =
        MemCell.real (tileSum (s.readMem x) n block p square)) ∧
      ∀ r o, (r ≠ scratch ∨ ∀ p ∈ order, o ≠ base + p) → t.mem r o = s.mem r o := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons p tail ih =>
    obtain ⟨middle, hstep, hvalue, hframe⟩ :=
      reduce_tile_mem x scratch n block base square (enter s p)
    obtain ⟨last, htail, values, frame⟩ := ih middle
    have hread : middle.readMem x = s.readMem x := by
      funext o
      exact readMem_congr (hframe x o (Or.inl separate))
    refine ⟨last, by simp only [runGrid, hstep]; exact htail, ?_, ?_⟩
    · intro q hq
      by_cases later : q ∈ tail
      · simpa only [hread] using values q later
      · have eq : q = p := (List.mem_cons.mp hq).resolve_right later
        subst q
        have miss : ∀ q ∈ tail, base + p ≠ base + q := by
          intro q hq eq
          exact later (Nat.add_left_cancel eq ▸ hq)
        exact (frame scratch (base + p) (Or.inr miss)).trans (by
          simpa only [enter_pid, enter_readMem] using hvalue)
    · intro r o h
      exact (frame r o (h.imp_right fun hh q hq => hh q (List.mem_cons_of_mem _ hq))).trans
        (hframe r o (h.imp_right fun hh => by simpa only [enter_pid] using hh p List.mem_cons_self))

theorem reduce_grid_run (x scratch : RegionName) (separate : x ≠ scratch)
    (n block base : Nat) (square : Bool) (order : List Nat) (s : BlockState) :
    ∃ t, runGrid (reduceMath x scratch n block base square) order s = some t ∧
      (∀ p ∈ order, t.readMem scratch (base + p) = tileSum (s.readMem x) n block p square) ∧
      ∀ r o, (r ≠ scratch ∨ ∀ p ∈ order, o ≠ base + p) → t.mem r o = s.mem r o := by
  obtain ⟨t, hrun, hmem, hframe⟩ :=
    reduce_grid_run_mem x scratch separate n block base square order s
  refine ⟨t, hrun, fun p hp => ?_, hframe⟩
  simp [BlockState.readMem, hmem p hp]

private theorem distinct_tile_lanes {block p q : Nat} (different : p ≠ q)
    (i j : Fin block) : p * block + i.val ≠ q * block + j.val := by
  intro h
  have hpos : 0 < block := Nat.zero_lt_of_lt i.isLt
  apply different
  have hd := congrArg (· / block) h
  simpa [Nat.mul_comm _ block, Nat.mul_add_div hpos, Nat.div_eq_of_lt i.isLt,
    Nat.div_eq_of_lt j.isLt] using hd

theorem scale_grid_run_mem (grad coeff : RegionName) (separate : grad ≠ coeff)
    (n block : Nat) (order : List Nat) (distinct : order.Nodup) (s : BlockState) :
    ∃ t, runGrid (scaleMath grad coeff n block) order s = some t ∧
      (∀ p ∈ order, ∀ i : Fin block, p * block + i.val < n →
        t.mem grad (p * block + i.val) =
          MemCell.real (s.readMem coeff 0 * s.readMem grad (p * block + i.val))) ∧
      ∀ r o, (r ≠ grad ∨ ∀ p ∈ order, ∀ i : Fin block, p * block + i.val < n →
        o ≠ p * block + i.val) → t.mem r o = s.mem r o := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons p tail ih =>
    obtain ⟨headNotInTail, tailDistinct⟩ := List.nodup_cons.mp distinct
    obtain ⟨middle, hstep, hvalue, hframe⟩ := scale_tile_mem grad coeff n block (enter s p)
    obtain ⟨last, htail, values, frame⟩ := ih tailDistinct middle
    have hcoeff : middle.readMem coeff 0 = s.readMem coeff 0 :=
      readMem_congr (hframe coeff 0 (Or.inl separate.symm))
    refine ⟨last, by simp only [runGrid, hstep]; exact htail, ?_, ?_⟩
    · intro q hq i hi
      by_cases later : q ∈ tail
      · have hqp : q ≠ p := fun e => headNotInTail (e ▸ later)
        have saved : middle.readMem grad (q * block + i.val) =
            s.readMem grad (q * block + i.val) := readMem_congr (hframe grad _
              (Or.inr fun j _ => by simpa only [enter_pid] using distinct_tile_lanes hqp i j))
        simpa only [hcoeff, saved] using values q later i hi
      · have eq : q = p := (List.mem_cons.mp hq).resolve_right later
        subst q
        have miss : ∀ q ∈ tail, ∀ j : Fin block, q * block + j.val < n →
            p * block + i.val ≠ q * block + j.val := fun q hq j _ =>
          distinct_tile_lanes (p := p) (q := q)
            (fun eq => later (by simpa only [eq] using hq)) i j
        exact (frame grad _ (Or.inr miss)).trans (by
          simpa only [enter_pid, enter_readMem] using hvalue i (by simpa only [enter_pid] using hi))
    · intro r o h
      exact (frame r o (h.imp_right fun hh q hq => hh q (List.mem_cons_of_mem _ hq))).trans
        (hframe r o (h.imp_right fun hh => by simpa only [enter_pid] using hh p List.mem_cons_self))

/-- Starting from one precomputed coefficient, distinct CTAs multiply each
covered live entry exactly once and preserve all other memory. -/
theorem scale_grid_run (grad coeff : RegionName) (separate : grad ≠ coeff)
    (n block : Nat) (order : List Nat) (distinct : order.Nodup) (s : BlockState) :
    ∃ t, runGrid (scaleMath grad coeff n block) order s = some t ∧
      (∀ p ∈ order, ∀ i : Fin block, p * block + i.val < n →
        t.readMem grad (p * block + i.val) =
          s.readMem coeff 0 * s.readMem grad (p * block + i.val)) ∧
      ∀ r o, (r ≠ grad ∨ ∀ p ∈ order, ∀ i : Fin block, p * block + i.val < n →
        o ≠ p * block + i.val) → t.mem r o = s.mem r o := by
  obtain ⟨t, hrun, hmem, hframe⟩ := scale_grid_run_mem grad coeff separate n block order distinct s
  refine ⟨t, hrun, fun p hp i hi => ?_, hframe⟩
  simp [BlockState.readMem, hmem p hp i hi]

private def firstAxis (n : Nat) : Fin (Grid.mk [n]).rank := ⟨0, Nat.zero_lt_one⟩

private def gridIdx (n : Nat) (p : Fin n) : GridIndex ⟨[n]⟩ := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact p

private theorem gridIdx_firstAxis (n : Nat) (p : Fin n) :
    gridIdx n p (firstAxis n) = p := rfl

private theorem gridIndex_eq_of_firstAxis {n : Nat} {p q : GridIndex ⟨[n]⟩}
    (h : (p (firstAxis n)).val = (q (firstAxis n)).val) : p = q := by
  funext ax
  obtain ⟨a, ha⟩ := ax
  have hlt : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact Fin.ext h

private theorem withGridIndex_pid {n : Nat} (s : BlockState) (idx : GridIndex ⟨[n]⟩) :
    (s.withGridIndex idx).pid = (idx (firstAxis n)).val := by
  simpa [BlockState.pid_eq] using BlockState.withGridIndex_pids_in_rank s idx (firstAxis n)

private theorem withGridIndex_readMem {n : Nat} (s : BlockState) (idx : GridIndex ⟨[n]⟩)
    (r : RegionName) (o : Nat) :
    (s.withGridIndex idx).readMem r o = s.readMem r o := rfl

/-- Whole-grid correctness of `reduceMath` over the shared `Kernel.GridLaunchedOrdinary`
surface: an ordinary disjoint launch exists, and every ordinary grid launch writes each
program's tile sum to `(scratch, base + p)` and preserves every other cell. -/
theorem reduce_grid_launched_ordinary (x scratch : RegionName)
    (n block base gridSize : Nat) (square : Bool) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (reduceMath x scratch n block base square) ⟨[gridSize]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (reduceMath x scratch n block base square) ⟨[gridSize]⟩ s sFinal →
        (∀ p : Fin gridSize, sFinal.mem scratch (base + p.val) =
          MemCell.real (tileSum (s.readMem x) n block p.val square)) ∧
        (∀ p : Fin gridSize, sFinal.readMem scratch (base + p.val) =
          tileSum (s.readMem x) n block p.val square) ∧
        (∀ r o, (r ≠ scratch ∨ o < base ∨ base + gridSize ≤ o) →
          sFinal.mem r o = s.mem r o) := by
  classical
  let grid : Grid := ⟨[gridSize]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec (reduceMath x scratch n block base square) (s.withGridIndex idx) = some t ∧
        t.mem scratch (base + (idx (firstAxis gridSize)).val) =
          MemCell.real (tileSum (s.readMem x) n block (idx (firstAxis gridSize)).val square) ∧
        ∀ r o, (r ≠ scratch ∨ o ≠ base + (idx (firstAxis gridSize)).val) →
          t.mem r o = s.mem r o := by
    intro idx
    obtain ⟨t, hExec, hMem, hFrame⟩ :=
      reduce_tile_mem x scratch n block base square (s.withGridIndex idx)
    have hpid := withGridIndex_pid s idx
    have hread : (s.withGridIndex idx).readMem x = s.readMem x := by
      funext o; exact withGridIndex_readMem s idx x o
    refine ⟨t, hExec, ?_, ?_⟩
    · simpa only [hpid, hread] using hMem
    · intro r o hmiss
      exact hFrame r o (by simpa only [hpid] using hmiss)
  let frames : Kernel.GridFrames (reduceMath x scratch n block base square) grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun addr => addr = (scratch, base + (idx (firstAxis gridSize)).val)
    h_writeWithin := by
      intro r o hnot
      have hne : r ≠ scratch ∨ o ≠ base + (idx (firstAxis gridSize)).val := by
        by_contra h
        push Not at h
        exact hnot (Prod.ext h.1 h.2)
      exact ((hrun idx).choose_spec.2.2 r o hne).symm }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    exact hne (gridIndex_eq_of_firstAxis (Nat.add_left_cancel (congrArg Prod.snd (hp.symm.trans hq))))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hDet : ∀ m : GridIndex grid,
      (hLaunch.frames m).final.mem scratch (base + (m (firstAxis gridSize)).val) =
        MemCell.real (tileSum (s.readMem x) n block (m (firstAxis gridSize)).val square) ∧
      ∀ r o, (r ≠ scratch ∨ o ≠ base + (m (firstAxis gridSize)).val) →
        (hLaunch.frames m).final.mem r o = s.mem r o := by
    intro m
    obtain ⟨t, hExec, hMem, hFrame⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hExec, Option.some.injEq] at h
    rw [← h]
    exact ⟨hMem, hFrame⟩
  have hcell : ∀ p : Fin gridSize, sFinal.mem scratch (base + p.val) =
      MemCell.real (tileSum (s.readMem x) n block p.val square) := by
    intro p
    let idx := gridIdx gridSize p
    have hval : (hLaunch.frames idx).final.mem scratch (base + p.val) =
        MemCell.real (tileSum (s.readMem x) n block p.val square) := by
      simpa only [idx, gridIdx_firstAxis] using (hDet idx).1
    by_cases hw : (hLaunch.frames idx).writes (scratch, base + p.val)
    · rw [hLaunch.observeOrdinaryCell idx scratch (base + p.val) hw, hval]
    · have hs : s.mem scratch (base + p.val) =
          MemCell.real (tileSum (s.readMem x) n block p.val square) := by
        rw [← hval]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx)
          scratch (base + p.val) hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (scratch, base + p.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : base + p.val ≠ base + (m (firstAxis gridSize)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis (Nat.add_left_cancel h).symm)
        rw [hLaunch.observeOrdinaryCell m scratch (base + p.val) hm,
          (hDet m).2 scratch (base + p.val) (Or.inr hne), hs]
      · rw [hLaunch.observeUnwrittenCell scratch (base + p.val) hfp, hs]
  refine ⟨hcell, fun p => by simp [BlockState.readMem, hcell p], ?_⟩
  intro r o hout
  by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
  · obtain ⟨m, hm⟩ := hfp
    rw [hLaunch.observeOrdinaryCell m r o hm]
    apply (hDet m).2 r o
    rcases hout with hr | hlo | hhi
    · exact Or.inl hr
    · exact Or.inr (by omega)
    · have hlt : (m (firstAxis gridSize)).val < gridSize := (m (firstAxis gridSize)).isLt
      exact Or.inr (by omega)
  · exact hLaunch.observeUnwrittenCell r o hfp

/-- Every ordinary grid launch of `reduceMath` agrees cell-for-cell with the
sequential `runGrid ... (List.range gridSize)` execution when `x ≠ scratch`. -/
theorem reduce_grid_agrees_ordinary (x scratch : RegionName) (separate : x ≠ scratch)
    (n block base gridSize : Nat) (square : Bool) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (reduceMath x scratch n block base square) ⟨[gridSize]⟩ s final)) ∧
    ∀ t sFinal,
      runGrid (reduceMath x scratch n block base square) (List.range gridSize) s = some t →
      Kernel.GridLaunchedOrdinary
        (reduceMath x scratch n block base square) ⟨[gridSize]⟩ s sFinal →
      sFinal.mem = t.mem := by
  obtain ⟨hex, hall⟩ := reduce_grid_launched_ordinary x scratch n block base gridSize square s
  refine ⟨hex, ?_⟩
  intro t sFinal hRun hLaunch
  obtain ⟨t', hRun', hMem, hFrame⟩ :=
    reduce_grid_run_mem x scratch separate n block base square (List.range gridSize) s
  rw [hRun', Option.some.injEq] at hRun
  subst hRun
  obtain ⟨hOrdMem, _, hOrdFrame⟩ := hall sFinal hLaunch
  funext r o
  by_cases hit : r = scratch ∧ base ≤ o ∧ o < base + gridSize
  · rcases hit with ⟨rfl, hlo, hhi⟩
    let p : Fin gridSize := ⟨o - base, by omega⟩
    have ho : base + p.val = o := by simp [p]; omega
    rw [← ho, hOrdMem p, hMem p.val (List.mem_range.mpr p.isLt)]
  · have hout : r ≠ scratch ∨ o < base ∨ base + gridSize ≤ o := by
      by_contra h
      push Not at h
      exact hit h
    rw [hOrdFrame r o hout]
    exact (hFrame r o (hout.imp_right fun h p hp => by
      have hlt := List.mem_range.mp hp
      omega)).symm

/-- Whole-grid correctness of `scaleMath` over the shared `Kernel.GridLaunchedOrdinary`
surface: an ordinary disjoint launch exists, and every ordinary grid launch scales every
active lane covered by `0..gridSize-1` and preserves every other cell. -/
theorem scale_grid_launched_ordinary (grad coeff : RegionName)
    (n block gridSize : Nat) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (scaleMath grad coeff n block) ⟨[gridSize]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (scaleMath grad coeff n block) ⟨[gridSize]⟩ s sFinal →
        (∀ p : Fin gridSize, ∀ i : Fin block, p.val * block + i.val < n →
          sFinal.mem grad (p.val * block + i.val) =
            MemCell.real (s.readMem coeff 0 * s.readMem grad (p.val * block + i.val))) ∧
        (∀ p : Fin gridSize, ∀ i : Fin block, p.val * block + i.val < n →
          sFinal.readMem grad (p.val * block + i.val) =
            s.readMem coeff 0 * s.readMem grad (p.val * block + i.val)) ∧
        (∀ r o, (r ≠ grad ∨ ∀ p : Fin gridSize, ∀ i : Fin block,
            p.val * block + i.val < n → o ≠ p.val * block + i.val) →
          sFinal.mem r o = s.mem r o) := by
  classical
  let grid : Grid := ⟨[gridSize]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec (scaleMath grad coeff n block) (s.withGridIndex idx) = some t ∧
        (∀ i : Fin block, (idx (firstAxis gridSize)).val * block + i.val < n →
          t.mem grad ((idx (firstAxis gridSize)).val * block + i.val) =
            MemCell.real (s.readMem coeff 0 *
              s.readMem grad ((idx (firstAxis gridSize)).val * block + i.val))) ∧
        ∀ r o, (r ≠ grad ∨ ∀ i : Fin block, (idx (firstAxis gridSize)).val * block + i.val < n →
          o ≠ (idx (firstAxis gridSize)).val * block + i.val) →
          t.mem r o = s.mem r o := by
    intro idx
    obtain ⟨t, hExec, hMem, hFrame⟩ := scale_tile_mem grad coeff n block (s.withGridIndex idx)
    have hpid := withGridIndex_pid s idx
    refine ⟨t, hExec, ?_, ?_⟩
    · intro i hi
      simpa only [hpid, withGridIndex_readMem] using hMem i (by simpa only [hpid] using hi)
    · intro r o hmiss
      exact hFrame r o (by simpa only [hpid] using hmiss)
  let frames : Kernel.GridFrames (scaleMath grad coeff n block) grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun addr =>
      addr.1 = grad ∧ ∃ i : Fin block,
        (idx (firstAxis gridSize)).val * block + i.val < n ∧
        addr.2 = (idx (firstAxis gridSize)).val * block + i.val
    h_writeWithin := by
      intro r o hnot
      have hmiss : r ≠ grad ∨ ∀ i : Fin block,
          (idx (firstAxis gridSize)).val * block + i.val < n →
          o ≠ (idx (firstAxis gridSize)).val * block + i.val := by
        by_contra h
        push Not at h
        rcases h with ⟨hr, i, hi, ho⟩
        exact hnot ⟨hr, i, hi, ho⟩
      exact ((hrun idx).choose_spec.2.2 r o hmiss).symm }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    rcases hp with ⟨_, i, _, hip⟩
    rcases hq with ⟨_, j, _, hjq⟩
    have hdiff : (p (firstAxis gridSize)).val ≠ (q (firstAxis gridSize)).val := fun h =>
      hne (gridIndex_eq_of_firstAxis h)
    exact distinct_tile_lanes hdiff i j (hip.symm.trans hjq)
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hDet : ∀ m : GridIndex grid,
      (∀ i : Fin block, (m (firstAxis gridSize)).val * block + i.val < n →
        (hLaunch.frames m).final.mem grad ((m (firstAxis gridSize)).val * block + i.val) =
          MemCell.real (s.readMem coeff 0 *
            s.readMem grad ((m (firstAxis gridSize)).val * block + i.val))) ∧
      ∀ r o, (r ≠ grad ∨ ∀ i : Fin block, (m (firstAxis gridSize)).val * block + i.val < n →
        o ≠ (m (firstAxis gridSize)).val * block + i.val) →
        (hLaunch.frames m).final.mem r o = s.mem r o := by
    intro m
    obtain ⟨t, hExec, hMem, hFrame⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hExec, Option.some.injEq] at h
    rw [← h]
    exact ⟨hMem, hFrame⟩
  have hcell : ∀ p : Fin gridSize, ∀ i : Fin block, p.val * block + i.val < n →
      sFinal.mem grad (p.val * block + i.val) =
        MemCell.real (s.readMem coeff 0 * s.readMem grad (p.val * block + i.val)) := by
    intro p i hi
    let idx := gridIdx gridSize p
    have hval : (hLaunch.frames idx).final.mem grad (p.val * block + i.val) =
        MemCell.real (s.readMem coeff 0 * s.readMem grad (p.val * block + i.val)) := by
      simpa only [idx, gridIdx_firstAxis] using (hDet idx).1 i hi
    by_cases hw : (hLaunch.frames idx).writes (grad, p.val * block + i.val)
    · rw [hLaunch.observeOrdinaryCell idx grad (p.val * block + i.val) hw, hval]
    · have hs : s.mem grad (p.val * block + i.val) =
          MemCell.real (s.readMem coeff 0 * s.readMem grad (p.val * block + i.val)) := by
        rw [← hval]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx)
          grad (p.val * block + i.val) hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (grad, p.val * block + i.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hdiff : p.val ≠ (m (firstAxis gridSize)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis h.symm)
        rw [hLaunch.observeOrdinaryCell m grad (p.val * block + i.val) hm,
          (hDet m).2 grad (p.val * block + i.val)
            (Or.inr fun j _ => distinct_tile_lanes hdiff i j), hs]
      · rw [hLaunch.observeUnwrittenCell grad (p.val * block + i.val) hfp, hs]
  refine ⟨hcell, fun p i hi => by simp [BlockState.readMem, hcell p i hi], ?_⟩
  intro r o hout
  by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
  · obtain ⟨m, hm⟩ := hfp
    rw [hLaunch.observeOrdinaryCell m r o hm]
    apply (hDet m).2 r o
    exact hout.imp_right fun h i hi => h (m (firstAxis gridSize)) i hi
  · exact hLaunch.observeUnwrittenCell r o hfp

/-- Every ordinary grid launch of `scaleMath` agrees cell-for-cell with the
sequential `runGrid ... (List.range gridSize)` execution when `grad ≠ coeff`. -/
theorem scale_grid_agrees_ordinary (grad coeff : RegionName) (separate : grad ≠ coeff)
    (n block gridSize : Nat) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (scaleMath grad coeff n block) ⟨[gridSize]⟩ s final)) ∧
    ∀ t sFinal,
      runGrid (scaleMath grad coeff n block) (List.range gridSize) s = some t →
      Kernel.GridLaunchedOrdinary
        (scaleMath grad coeff n block) ⟨[gridSize]⟩ s sFinal →
      sFinal.mem = t.mem := by
  obtain ⟨hex, hall⟩ := scale_grid_launched_ordinary grad coeff n block gridSize s
  refine ⟨hex, ?_⟩
  intro t sFinal hRun hLaunch
  obtain ⟨t', hRun', hMem, hFrame⟩ :=
    scale_grid_run_mem grad coeff separate n block (List.range gridSize) List.nodup_range s
  rw [hRun', Option.some.injEq] at hRun
  subst hRun
  obtain ⟨hOrdMem, _, hOrdFrame⟩ := hall sFinal hLaunch
  funext r o
  by_cases hit : r = grad ∧ ∃ p : Fin gridSize, ∃ i : Fin block,
      p.val * block + i.val < n ∧ o = p.val * block + i.val
  · rcases hit with ⟨rfl, p, i, hi, rfl⟩
    rw [hOrdMem p i hi, hMem p.val (List.mem_range.mpr p.isLt) i hi]
  · have hout : r ≠ grad ∨ ∀ p : Fin gridSize, ∀ i : Fin block,
        p.val * block + i.val < n → o ≠ p.val * block + i.val := by
      by_contra h
      push Not at h
      exact hit h
    rw [hOrdFrame r o hout]
    exact (hFrame r o (hout.imp_right fun h p hp i hi =>
      h ⟨p, List.mem_range.mp hp⟩ i hi)).symm

/-- Whole-grid correctness of the 1-CTA scalar `coefficientMath` launch over
`Kernel.GridLaunchedOrdinary`. -/
theorem coefficient_grid_launched_ordinary (total norm coeff : RegionName)
    (m : ℝ) (s : BlockState) (h : norm ≠ coeff) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (coefficientMath total norm coeff m) ⟨[1]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (coefficientMath total norm coeff m) ⟨[1]⟩ s sFinal →
        sFinal.mem norm 0 = MemCell.real (Real.sqrt (s.readMem total 0)) ∧
        sFinal.mem coeff 0 = MemCell.real (coefficient m (Real.sqrt (s.readMem total 0))) ∧
        sFinal.readMem norm 0 = Real.sqrt (s.readMem total 0) ∧
        sFinal.readMem coeff 0 = coefficient m (Real.sqrt (s.readMem total 0)) ∧
        ∀ r o, (r ≠ norm ∨ o ≠ 0) → (r ≠ coeff ∨ o ≠ 0) → sFinal.mem r o = s.mem r o := by
  classical
  let grid : Grid := ⟨[1]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec (coefficientMath total norm coeff m) (s.withGridIndex idx) = some t ∧
        t.mem norm 0 = MemCell.real (Real.sqrt (s.readMem total 0)) ∧
        t.mem coeff 0 = MemCell.real (coefficient m (Real.sqrt (s.readMem total 0))) ∧
        ∀ r o, (r ≠ norm ∨ o ≠ 0) → (r ≠ coeff ∨ o ≠ 0) → t.mem r o = s.mem r o := by
    intro idx
    obtain ⟨t, hExec, hNorm, hCoeff, hFrame⟩ :=
      coefficient_mem total norm coeff m (s.withGridIndex idx) h
    exact ⟨t, hExec, hNorm, hCoeff, hFrame⟩
  let frames : Kernel.GridFrames (coefficientMath total norm coeff m) grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun addr => addr = (norm, 0) ∨ addr = (coeff, 0)
    h_writeWithin := by
      intro r o hnot
      have hneNorm : r ≠ norm ∨ o ≠ 0 := by
        by_contra hc; push Not at hc; exact hnot (Or.inl (Prod.ext hc.1 hc.2))
      have hneCoeff : r ≠ coeff ∨ o ≠ 0 := by
        by_contra hc; push Not at hc; exact hnot (Or.inr (Prod.ext hc.1 hc.2))
      exact ((hrun idx).choose_spec.2.2.2 r o hneNorm hneCoeff).symm }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne _ _ _
    have hp : (p (firstAxis 1)).val = 0 := Nat.lt_one_iff.mp (p (firstAxis 1)).isLt
    have hq : (q (firstAxis 1)).val = 0 := Nat.lt_one_iff.mp (q (firstAxis 1)).isLt
    exact hne (gridIndex_eq_of_firstAxis (hp.trans hq.symm))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  let idx0 : GridIndex grid := gridIdx 1 ⟨0, Nat.zero_lt_one⟩
  have huniq : ∀ m' : GridIndex grid, m' = idx0 := fun m' =>
    gridIndex_eq_of_firstAxis (Nat.lt_one_iff.mp (m' (firstAxis 1)).isLt)
  have hDet :
      (hLaunch.frames idx0).final.mem norm 0 = MemCell.real (Real.sqrt (s.readMem total 0)) ∧
      (hLaunch.frames idx0).final.mem coeff 0 =
        MemCell.real (coefficient m (Real.sqrt (s.readMem total 0))) ∧
      ∀ r o, (r ≠ norm ∨ o ≠ 0) → (r ≠ coeff ∨ o ≠ 0) →
        (hLaunch.frames idx0).final.mem r o = s.mem r o := by
    obtain ⟨t, hExec, hNorm, hCoeff, hFrame⟩ := hrun idx0
    have heq := (hLaunch.frames idx0).h_exec
    rw [hExec, Option.some.injEq] at heq
    rw [← heq]
    exact ⟨hNorm, hCoeff, hFrame⟩
  have hNormCell : sFinal.mem norm 0 = MemCell.real (Real.sqrt (s.readMem total 0)) := by
    by_cases hw : (hLaunch.frames idx0).writes (norm, 0)
    · rw [hLaunch.observeOrdinaryCell idx0 norm 0 hw, hDet.1]
    · have hnotfp : ¬ Kernel.GridWriteFootprint hLaunch.frames (norm, 0) := by
        rintro ⟨m', hm'⟩
        exact hw (huniq m' ▸ hm')
      rw [hLaunch.observeUnwrittenCell norm 0 hnotfp, ← hDet.1]
      exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx0 (hLaunch.frames idx0) norm 0 hw).symm
  have hCoeffCell : sFinal.mem coeff 0 =
      MemCell.real (coefficient m (Real.sqrt (s.readMem total 0))) := by
    by_cases hw : (hLaunch.frames idx0).writes (coeff, 0)
    · rw [hLaunch.observeOrdinaryCell idx0 coeff 0 hw, hDet.2.1]
    · have hnotfp : ¬ Kernel.GridWriteFootprint hLaunch.frames (coeff, 0) := by
        rintro ⟨m', hm'⟩
        exact hw (huniq m' ▸ hm')
      rw [hLaunch.observeUnwrittenCell coeff 0 hnotfp, ← hDet.2.1]
      exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx0 (hLaunch.frames idx0) coeff 0 hw).symm
  refine ⟨hNormCell, hCoeffCell, by simp [BlockState.readMem, hNormCell],
    by simp [BlockState.readMem, hCoeffCell], ?_⟩
  intro r o hneNorm hneCoeff
  by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
  · obtain ⟨m', hm'⟩ := hfp
    rw [huniq m'] at hm'
    rw [hLaunch.observeOrdinaryCell idx0 r o hm']
    exact hDet.2.2 r o hneNorm hneCoeff
  · exact hLaunch.observeUnwrittenCell r o hfp

/-- Every 1-CTA ordinary launch of `coefficientMath` agrees cell-for-cell with
`exec (coefficientMath ...) s`. -/
theorem coefficient_grid_agrees_ordinary (total norm coeff : RegionName)
    (m : ℝ) (s : BlockState) (h : norm ≠ coeff) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (coefficientMath total norm coeff m) ⟨[1]⟩ s final)) ∧
    ∀ t sFinal,
      exec (coefficientMath total norm coeff m) s = some t →
      Kernel.GridLaunchedOrdinary
        (coefficientMath total norm coeff m) ⟨[1]⟩ s sFinal →
      sFinal.mem = t.mem := by
  obtain ⟨hex, hall⟩ := coefficient_grid_launched_ordinary total norm coeff m s h
  refine ⟨hex, ?_⟩
  intro t sFinal hRun hLaunch
  obtain ⟨t', hRun', hNorm, hCoeff, hFrame⟩ := coefficient_mem total norm coeff m s h
  rw [hRun', Option.some.injEq] at hRun
  subst hRun
  obtain ⟨hOrdNorm, hOrdCoeff, _, _, hOrdFrame⟩ := hall sFinal hLaunch
  funext r o
  by_cases hn : r = norm ∧ o = 0
  · rcases hn with ⟨rfl, rfl⟩
    rw [hOrdNorm, hNorm]
  · by_cases hc : r = coeff ∧ o = 0
    · rcases hc with ⟨rfl, rfl⟩
      rw [hOrdCoeff, hCoeff]
    · have hneNorm : r ≠ norm ∨ o ≠ 0 := by
        by_contra h1; push Not at h1; exact hn h1
      have hneCoeff : r ≠ coeff ∨ o ≠ 0 := by
        by_contra h2; push Not at h2; exact hc h2
      rw [hOrdFrame r o hneNorm hneCoeff, hFrame r o hneNorm hneCoeff]

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
