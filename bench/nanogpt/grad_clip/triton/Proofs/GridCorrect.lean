import bench.nanogpt.grad_clip.triton.Proofs.TileCorrect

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

theorem reduce_grid_run (x scratch : RegionName) (separate : x ≠ scratch)
    (n block base : Nat) (square : Bool) (order : List Nat) (s : BlockState) :
    ∃ t, runGrid (reduceMath x scratch n block base square) order s = some t ∧
      (∀ p ∈ order, t.readMem scratch (base + p) = tileSum (s.readMem x) n block p square) ∧
      ∀ r o, (r ≠ scratch ∨ ∀ p ∈ order, o ≠ base + p) → t.mem r o = s.mem r o := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons p tail ih =>
    obtain ⟨middle, hstep, hvalue, hframe⟩ :=
      reduce_tile_run x scratch n block base square (enter s p)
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
        exact (readMem_congr (frame scratch (base + p) (Or.inr miss))).trans (by
          simpa only [enter_pid, enter_readMem] using hvalue)
    · intro r o h
      exact (frame r o (h.imp_right fun hh q hq => hh q (List.mem_cons_of_mem _ hq))).trans
        (hframe r o (h.imp_right fun hh => by simpa only [enter_pid] using hh p List.mem_cons_self))

private theorem distinct_tile_lanes {block p q : Nat} (different : p ≠ q)
    (i j : Fin block) : p * block + i.val ≠ q * block + j.val := by
  intro h
  have hpos : 0 < block := Nat.zero_lt_of_lt i.isLt
  apply different
  have hd := congrArg (· / block) h
  simpa [Nat.mul_comm _ block, Nat.mul_add_div hpos, Nat.div_eq_of_lt i.isLt,
    Nat.div_eq_of_lt j.isLt] using hd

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
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons p tail ih =>
    obtain ⟨headNotInTail, tailDistinct⟩ := List.nodup_cons.mp distinct
    obtain ⟨middle, hstep, hvalue, hframe⟩ := scale_tile_run grad coeff n block (enter s p)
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
        exact (readMem_congr (frame grad _ (Or.inr miss))).trans (by
          simpa only [enter_pid, enter_readMem] using hvalue i (by simpa only [enter_pid] using hi))
    · intro r o h
      exact (frame r o (h.imp_right fun hh q hq => hh q (List.mem_cons_of_mem _ hq))).trans
        (hframe r o (h.imp_right fun hh => by simpa only [enter_pid] using hh p List.mem_cons_self))

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
