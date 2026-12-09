import VeriTile.Equiv.Judgment
import VeriTile.Meta.StatementAudit

/-! Whole-grid equivalence (#239, V1.3). Two launches, possibly on different grids, have
the same whole-launch outputs when each side's blocks are independent through their
`GridAccessFrame` read and write footprints, every legal block order succeeds on both
sides (user decision q, #236), and the per-block write footprints of both sides cover
the observed cells with pointwise equal values. Each block value is taken from the
block's own run on the initial memory. The negative example with overlapping
non-idempotent writes is in `tests/lean/equiv/GridTiles.lean`. -/

namespace VeriTile.Equiv
open Triton
noncomputable section

/-- Every legal block order of the partition succeeds from `s`. -/
def AllOrdersSucceed (R : RoundingModel) (k : AlgKernel) (p : Partition) (s : BlockState) : Prop :=
  ∀ order : BlockOrder p, ∃ f, runPartition R k order s = some f

/-- A kernel that succeeds from every block state succeeds in every legal order. -/
theorem allOrdersSucceed_of_total (R : RoundingModel) (k : AlgKernel) (p : Partition) (s : BlockState)
    (total : ∀ t, ∃ f, execR R k t = some f) : AllOrdersSucceed R k p s := by
  intro order
  cases order with
  | single => exact total s
  | @grid g l _ _ =>
    have run : ∀ (l : List (GridIndex g)) st, ∃ f, l.foldlM (m := Option)
        (fun prev i => execR R k ({ s with mem := prev.mem }.withGridIndex i)) st = some f := by
      intro l
      induction l with
      | nil => exact fun st => ⟨st, rfl⟩
      | cons i l ih =>
        intro st
        obtain ⟨t, ht⟩ := total ({ s with mem := st.mem }.withGridIndex i)
        obtain ⟨f, hf⟩ := ih t
        exact ⟨f, by simp [ht, hf]⟩
    exact run l s

/-- One legal order of every grid: its finite index set, listed once. -/
def BlockOrder.canonical (g : Grid) : BlockOrder (.grid g) :=
  .grid (Finset.univ : Finset (GridIndex g)).toList (Finset.nodup_toList _)
    (fun i => Finset.mem_toList.mpr (Finset.mem_univ i))

namespace GridAccessFrame
variable {R : RoundingModel} {k : AlgKernel} {g : Grid} {s : BlockState}

/-- No block writes a cell that another block reads or writes. -/
def Independent (F : GridAccessFrame R k g s) : Prop :=
  ∀ i j, i ≠ j → Disjoint (F.writes i) (F.reads j ∪ F.writes j)

/-- An independent frame is the witness of the signed `BlocksIndependent`. -/
theorem Independent.blocks {F : GridAccessFrame R k g s} (h : F.Independent) :
    BlocksIndependent R k s (.grid g) :=
  ⟨F, h⟩

/-- After the blocks in `done` ran, unwritten cells keep the initial memory and each
block's write footprint holds the values of that block's run on the initial memory. -/
private def Tiled (F : GridAccessFrame R k g s) (done : List (GridIndex g)) (m : RegionName → Nat → MemCell) : Prop :=
  (∀ r n, (∀ i ∈ done, (r,n) ∉ F.writes i) → m r n = s.mem r n) ∧
  ∀ i ∈ done, ∃ f, execR R k (s.withGridIndex i) = some f ∧
    ∀ r n, (r,n) ∈ F.writes i → m r n = f.mem r n

private theorem tiled_fold (F : GridAccessFrame R k g s) (indep : F.Independent) :
    ∀ (post pre : List (GridIndex g)) (st fin : BlockState), (pre ++ post).Nodup → F.Tiled pre st.mem →
      post.foldlM (m := Option) (fun prev i => execR R k ({ s with mem := prev.mem }.withGridIndex i)) st = some fin →
      F.Tiled (pre ++ post) fin.mem := by
  intro post
  induction post with
  | nil => intro pre st fin _ inv run; cases run; simpa using inv
  | cons i post ih =>
    intro pre st fin nd inv run
    simp only [List.foldlM_cons] at run
    cases hi : execR R k ({ s with mem := st.mem }.withGridIndex i) with
    | none => rw [hi] at run; cases run
    | some st' =>
      rw [hi] at run
      have fresh : i ∉ pre := fun h => (List.nodup_append.mp nd).2.2 i h i (List.mem_cons_self ..) rfl
      have other : ∀ j ∈ pre, j ≠ i := fun j hj eq => fresh (eq ▸ hj)
      -- Earlier blocks wrote nothing that block `i` reads.
      have agree : ∀ r n, (r,n) ∈ F.reads i → st.mem r n = s.mem r n := fun r n hr =>
        inv.1 r n fun j hj hw => Set.disjoint_left.mp (indep j i (other j hj)) hw (Or.inl hr)
      obtain ⟨f', hf', same⟩ := F.determined i st.mem s.mem agree st' hi
      have keep := F.frame i st.mem st' hi
      have step : F.Tiled (pre ++ [i]) st'.mem := by
        refine ⟨fun r n away => ?_, fun j hj => ?_⟩
        · rw [keep r n (away i (by simp)), inv.1 r n (fun j hj => away j (by simp [hj]))]
        · rcases List.mem_append.mp hj with hj | hj
          · obtain ⟨f, hf, val⟩ := inv.2 j hj
            refine ⟨f, hf, fun r n hw => ?_⟩
            have notI : (r,n) ∉ F.writes i := fun hw' =>
              Set.disjoint_left.mp (indep j i (other j hj)) hw (Or.inr hw')
            rw [keep r n notI, val r n hw]
          · obtain rfl := List.mem_singleton.mp hj
            exact ⟨f', hf', same⟩
      have := ih (pre ++ [i]) st' fin (by simpa using nd) step run
      simpa using this

/-- Every successful legal order ends in the same memory: initial cells outside all
write footprints and, inside block `i`'s footprint, the values of block `i`'s run on
the initial memory. That run succeeds. -/
theorem final_cells (F : GridAccessFrame R k g s) (indep : F.Independent)
    (order : BlockOrder (.grid g)) {fin : BlockState} (run : runPartition R k order s = some fin) :
    (∀ r n, (∀ i, (r,n) ∉ F.writes i) → fin.mem r n = s.mem r n) ∧
    ∀ i, ∃ f, execR R k (s.withGridIndex i) = some f ∧
      ∀ r n, (r,n) ∈ F.writes i → fin.mem r n = f.mem r n := by
  cases order with
  | grid l nd all =>
    have := F.tiled_fold indep l [] s fin (by simpa using nd) ⟨fun _ _ _ => rfl, by simp⟩ run
    exact ⟨fun r n away => this.1 r n (fun i _ => away i), fun i => this.2 i (by simpa using all i)⟩

end GridAccessFrame

/-- #239. Whole-grid equivalence of two launches on possibly different grids. Each side
has an independent access frame and succeeds in every legal order. Every observed cell
lies in a write footprint on each side, and the two blocks' runs on the initial
memory store equal values there. `read` depends only on the observed cells. -/
theorem GridEquiv.of_tiles (R : RoundingModel) {a b : AlgKernel} {ga gb : Grid} {s : BlockState}
    (Fa : GridAccessFrame R a ga s) (Fb : GridAccessFrame R b gb s)
    (indepA : Fa.Independent) (indepB : Fb.Independent)
    (totalA : AllOrdersSucceed R a (.grid ga) s) (totalB : AllOrdersSucceed R b (.grid gb) s)
    (out : Set (RegionName × Nat)) (read : (RegionName → Nat → MemCell) → O)
    (observes : ∀ m t, (∀ r n, (r,n) ∈ out → m r n = t r n) → read m = read t)
    (tile : ∀ r n, (r,n) ∈ out → ∃ i j, (r,n) ∈ Fa.writes i ∧ (r,n) ∈ Fb.writes j ∧
      ∀ fa fb, execR R a (s.withGridIndex i) = some fa → execR R b (s.withGridIndex j) = some fb →
        fa.mem r n = fb.mem r n) :
    GridEquiv R a b (.grid ga) (.grid gb) s read := by
  have same : ∀ {fa fb : BlockState} (oa : BlockOrder (.grid ga)) (ob : BlockOrder (.grid gb)),
      runPartition R a oa s = some fa → runPartition R b ob s = some fb → read fa.mem = read fb.mem := by
    intro fa fb oa ob ha hb
    apply observes
    intro r n hrn
    obtain ⟨i, j, wi, wj, eq⟩ := tile r n hrn
    obtain ⟨xa, hxa, va⟩ := (Fa.final_cells indepA oa ha).2 i
    obtain ⟨xb, hxb, vb⟩ := (Fb.final_cells indepB ob hb).2 j
    rw [va r n wi, vb r n wj, eq xa xb hxa hxb]
  intro o
  constructor
  · rintro ⟨oa, fa, ha, obs⟩
    obtain ⟨fb, hb⟩ := totalB (BlockOrder.canonical gb)
    exact ⟨_, fb, hb, (same oa _ ha hb).symm.trans obs⟩
  · rintro ⟨ob, fb, hb, obs⟩
    obtain ⟨fa, ha⟩ := totalA (BlockOrder.canonical ga)
    exact ⟨_, fa, ha, (same _ ob ha hb).trans obs⟩

#axiomsClean GridEquiv.of_tiles

end
end VeriTile.Equiv
