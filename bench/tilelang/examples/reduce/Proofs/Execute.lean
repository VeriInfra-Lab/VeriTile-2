import bench.tilelang.examples.reduce.Proofs.Source

/-! Execute the complete row over a strided input. The global frame is independent
of the initial values in both fragments and the old output. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops

private theorem stage_global (rev : Bool) (i N B : Nat) (s : DistState) (n : Nat)
    (p : Addr) (hp : p.space = .global 0) :
    (stage rev i N B s n).cell p = s.cell p := by
  cases n with
  | zero => rfl
  | succ n =>
    rw [stage, DistState.cell_putCell_ne _ (show p ≠ lane i n by
      intro e
      rw [e] at hp
      cases hp)]
    exact stage_global rev i N B s n p hp

private theorem stage_read (rev : Bool) (i N B : Nat) (s : DistState) (j n : Nat) (hj : j < n) :
    (stage rev i N B s n).cell (lane i j) = s.cell (input i N (column rev B j)) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [stage]
    by_cases e : j = n
    · subst j
      rw [DistState.cell_putCell]
      exact stage_global _ _ _ _ _ _ _ rfl
    · rw [DistState.cell_putCell_ne _ (show lane i j ≠ lane i n from
        fun q => e (congrArg Addr.offset q))]
      exact ih (by omega)

/-- Full positive row, CTA in grid, one live rank, int32-compatible extents. -/
def Valid (M N B i : Nat) (s : DistState) : Prop :=
  0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B ≤ N ∧ N < 2^31 ∧ 0 < s.numRanks

/-- In particular an actual run exists and commits the output cell. -/
def Writes (p : Program) (M N B i : Nat) (s : DistState) (z : ℝ) : Prop :=
  ∃ t, runCTA p M N B i s = some t ∧ t.cell (output i) = floatCell .fp32 (some z) ∧ Frame i s t

theorem execute {p : Program} {kind : ReduceKind} {rev : Bool}
    {name op aliasResult axis} (hs : Source p name op rev aliasResult axis) (hc : Calls p kind 1)
    {M N B i : Nat} {s : DistState} (hv : Valid M N B i s)
    (xs : Fin B → ℝ) (hx : Reads i N xs s) (z : ℝ)
    (hz : kind.fold (values (fun j : Fin B => xs (if rev then j.rev else j))) = some z) :
    Writes p M N B i s z := by
  have hstage : ∀ j : Fin B,
      (stage rev i N B s B).cell ((rowFragment (block i) "Row" B).pointAddr [0, j.val]) =
        floatCell .fp32 (some (xs (if rev then j.rev else j))) := by
    intro j
    have q : (rowFragment (block i) "Row" B).pointAddr [0, j.val] = lane i j.val := by
      simp [rowFragment, Expr.Region.pointAddr, lane]
    rw [q, stage_read rev i N B s j.val B j.isLt]
    cases rev
    · exact hx j
    · simpa [column, Nat.sub_sub, Nat.add_comm] using hx j.rev
  obtain ⟨t, hr, hval, hframe⟩ := fragment_run hv.1 _ (block i) "Row" "Acc" kind _ hstage
  rw [hz] at hval
  change t.cell (result i) = _ at hval
  have step := (hc i B _).trans hr
  unfold Writes runCTA
  have hguard : i < M ∧ M ≤ 2^31 ∧ B ≤ N ∧ N < 2^31 ∧ 0 < s.numRanks := hv.2
  simp only [guard, if_pos hguard, hs.2.2.1, if_pos (hs.matchesForm M N B), bind, Option.bind, step, hval]
  refine ⟨_, rfl, ?_, ?_⟩
  · rw [DistState.cell_putCell]
    rfl
  · intro q hg hne
    rw [DistState.cell_putCell_ne _ hne, hframe q (by
      intro e
      rw [e] at hg
      cases hg)]
    exact stage_global rev i N B s B q hg

end VeriTile.Bench.TileLang.Examples.Reduce
