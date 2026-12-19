import bench.tilelang.examples.families.Check
import bench.tilelang.examples.families.MaskedAdd

/-! Prove the output and frame for complete schedules. Each transpose
iteration executes the quoted scalar store. Each add window executes the
existing tiled CTA on its active prefix. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.Dist VeriTile.TileLang Elementwise
noncomputable section

def transposeRun {m d : Nat} (order : List (Fin m × Fin d)) (s : DistState) : Option DistState :=
  order.foldlM (fun u rc => do
    let f ← (Expr.step (transposeFrame rc.1 rc.2 u) transposeStore).toOption
    pure f.memory) s

private theorem transpose_partial {m d : Nat} (order : List (Fin m × Fin d)) (s : DistState)
    (x : Nat → ℝ) (hx : ∀ i, i < m*d → s.cell (globalCell "X" i) = .of .fp16 (some (x i))) :
    ∃ t, transposeRun order s = some t ∧
      (∀ rc ∈ order, t.cell (globalCell "Out" (rc.2.val*m+rc.1.val)) =
        .of .fp16 (some (x (rc.1.val*d+rc.2.val)))) ∧
      (∀ p, (∀ rc ∈ order, p ≠ globalCell "Out" (rc.2.val*m+rc.1.val)) → t.cell p = s.cell p) := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons rc rest ih =>
    let u := s.putCell (globalCell "Out" (rc.2.val*m+rc.1.val))
      (.of .fp16 (some (x (rc.1.val*d+rc.2.val))))
    have hu : ∀ i, i < m*d → u.cell (globalCell "X" i) = .of .fp16 (some (x i)) := by
      intro i hi
      exact (s.cell_putCell_ne (by simp [globalCell]) _).trans (hx i hi)
    obtain ⟨t, ht, out, frame⟩ := ih u hu
    refine ⟨t, ?_, ?_, ?_⟩
    · unfold transposeRun
      rw [List.foldlM_cons, transpose_step rc.1 rc.2 s _ (hx _ (flat_bound _ _))]
      exact ht
    · intro v hv
      rcases List.mem_cons.mp hv with rfl | hv
      · by_cases h : v ∈ rest
        · exact out _ h
        rw [frame, DistState.cell_putCell]
        intro w hw he
        have eq := congrArg Addr.offset he
        change v.2.val*m+v.1.val = w.2.val*m+w.1.val at eq
        have pos := Nat.zero_lt_of_lt v.1.isLt
        have inv (p : Fin m × Fin d) : (p.2.val*m+p.1.val)/m = p.2.val := by
          rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt p.1.isLt, zero_add]
        have hc : v.2.val = w.2.val := by rw [← inv v, eq, inv]
        rw [hc] at eq
        exact h ((Prod.ext (Fin.ext (Nat.add_left_cancel eq)) (Fin.ext hc)).symm ▸ hw)
      · exact out _ hv
    · intro p hp
      rw [frame p (fun v hv => hp v (List.mem_cons_of_mem _ hv))]
      exact s.cell_putCell_ne (hp rc (by simp)) _

/-- Any covering schedule of the admitted parallel body gives the same
observations. No particular iteration order is required. -/
theorem transpose_all {m d : Nat} (order : List (Fin m × Fin d))
    (covers : ∀ rc, rc ∈ order) (s : DistState) (x : Nat → ℝ)
    (hx : ∀ i, i < m*d → s.cell (globalCell "X" i) = .of .fp16 (some (x i))) :
    ∃ t, transposeRun order s = some t ∧
      (∀ (c : Fin d) (r : Fin m), t.cell (globalCell "Out" (c.val*m+r.val)) =
        .of .fp16 (some (x (r.val*d+c.val)))) ∧
      (∀ p, (p ≠ globalCell "Out" p.offset ∨ d*m ≤ p.offset) → t.cell p = s.cell p) := by
  obtain ⟨t, ht, out, frame⟩ := transpose_partial order s x hx
  refine ⟨t, ht, fun c r => out (r,c) (covers _), ?_⟩
  intro p hp
  apply frame
  rintro ⟨r,c⟩ _ rfl
  exact hp.elim (fun ne => ne rfl) (fun ge => Nat.not_lt_of_ge ge (flat_bound c r))

def addRun (n : Nat) (pids : List Nat) (assign : Nat → List Nat → Agent)
    (order : Nat → List (List Nat)) (s : DistState) : Option DistState :=
  pids.foldlM (fun u pid => runTiledVectorAddCta .triv Bool.false ⟨0,[pid]⟩
    (pid*1024) (width n pid) (assign pid) (order pid) u) s

private theorem different_region (a b : Lean.Name) {i j : Nat}
    (hne : a.toString ≠ b.toString) : addr a i ≠ addr b j :=
  fun eq => hne (congrArg (fun p => p.region.name) eq)

private theorem add_partial (n : Nat) (pids : List Nat)
    (assign : Nat → List Nat → Agent) (ha : ∀ p is, (assign p is).cta? = some ⟨0,[p]⟩)
    (order : Nat → List (List Nat))
    (ho : ∀ p, (order p).Perm ((List.range (width n p)).map fun j => [j]))
    (xs ys : Nat → ℝ) (s : DistState)
    (hx : ∀ i, i < n → s.cell (addr `X i) = .of .fp32 (some (xs i)))
    (hy : ∀ i, i < n → s.cell (addr `Y i) = .of .fp32 (some (ys i))) :
    ∃ t, addRun n pids assign order s = some t ∧
      (∀ i, i < n → i/1024 ∈ pids → t.cell (addr `Out i) = .of .fp32 (some (xs i + ys i))) ∧
      (∀ (r : Lean.Name) i, (∀ j, j < n → j/1024 ∈ pids → addr r i ≠ addr `Out j) →
        t.cell (addr r i) = s.cell (addr r i)) := by
  induction pids generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons p rest ih =>
    obtain ⟨u, run, out, frame⟩ := masked_add n p ⟨0,[p]⟩ rfl (assign p) (ha p)
      (order p) (ho p) xs ys s hx hy
    obtain ⟨t, ht, tailOut, tailFrame⟩ := ih u
      (fun i hi => (frame `X i (fun _ _ _ =>
        different_region `X `Out DSL.atomicName_toString_ne)).trans (hx i hi))
      (fun i hi => (frame `Y i (fun _ _ _ =>
        different_region `Y `Out DSL.atomicName_toString_ne)).trans (hy i hi))
    refine ⟨t, ?_, ?_, ?_⟩
    · unfold addRun
      rw [List.foldlM_cons, run]
      exact ht
    · intro i hi hp
      by_cases h : i/1024 ∈ rest
      · exact tailOut i hi h
      have he := (List.mem_cons.mp hp).resolve_right h
      rw [tailFrame]
      · have val := out (i%1024) (by omega) (by omega)
        rw [show p*1024+i%1024 = i by omega] at val
        exact val
      · intro j _ hj eq
        have : i = j := congrArg Addr.offset eq
        exact h (this.symm ▸ hj)
    · intro r i h
      rw [tailFrame r i (fun j hj hp => h j hj (List.mem_cons_of_mem _ hp))]
      exact frame r i fun j hj hjn => h _ hjn (List.mem_cons.mpr (Or.inl (by omega)))

/-- Scheduled CTA result for the full input, with the last window truncated
and every other global cell on the rank unchanged. -/
theorem masked_add_all (n : Nat) (pids : List Nat)
    (cover : pids.Perm (List.range ((n+1023)/1024)))
    (assign : Nat → List Nat → Agent) (ha : ∀ p is, (assign p is).cta? = some ⟨0,[p]⟩)
    (order : Nat → List (List Nat))
    (ho : ∀ p, (order p).Perm ((List.range (width n p)).map fun j => [j]))
    (xs ys : Nat → ℝ) (s : DistState)
    (hx : ∀ i, i < n → s.cell (addr `X i) = .of .fp32 (some (xs i)))
    (hy : ∀ i, i < n → s.cell (addr `Y i) = .of .fp32 (some (ys i))) :
    ∃ t, addRun n pids assign order s = some t ∧
      (∀ i, i < n → t.cell (addr `Out i) = .of .fp32 (some (xs i + ys i))) ∧
      (∀ (r : Lean.Name) i, (∀ j, j < n → addr r i ≠ addr `Out j) →
        t.cell (addr r i) = s.cell (addr r i)) := by
  obtain ⟨t, run, out, frame⟩ := add_partial n pids assign ha order ho xs ys s hx hy
  exact ⟨t, run, fun i hi => out i hi (cover.mem_iff.mpr (List.mem_range.mpr (by omega))),
    fun r i h => frame r i fun j hj _ => h j hj⟩

#axiomsClean masked_add_all
#axiomsClean transpose_all
end
end VeriTile.Bench.TileLang.Examples.Families
