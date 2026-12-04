import bench.dist.tutorials.T02.Contract

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

private theorem zipped (f : Nat → Addr) (g : Nat → MemCell) (xs : List Nat) :
    (xs.map f).zip (xs.map g) = xs.map (fun i => (f i, g i)) := by
  induction xs with
  | nil => rfl
  | cons i is h => simp [h]

private theorem copy_selected (w : CellWrites) (s : DistState) (xs : List (Addr × MemCell))
    (p : Addr) (v : MemCell) (consistent : ∀ x ∈ xs, x.1 = p → x.2 = v)
    (present : s.cell p = v ∨ ∃ x ∈ xs, x.1 = p) :
    (xs.foldl (fun st x => w.put st x.1 x.2) s).cell p = v := by
  induction xs generalizing s with
  | nil => simpa using present
  | cons x xs ih =>
    apply ih
    · exact fun t ht => consistent t (List.mem_cons_of_mem _ ht)
    · by_cases hit : x.1 = p
      · left
        rw [← hit, w.read_same]
        exact consistent _ (List.mem_cons_self ..) hit
      · rw [w.read_other _ _ _ _ (Ne.symm hit)]
        rcases present with old | ⟨t, ht, htp⟩
        · exact Or.inl old
        · rcases List.mem_cons.mp ht with rfl | h
          · contradiction
          · exact Or.inr ⟨t, h, htp⟩

theorem chunk_separate (p : Fin width) (dst src : Nat) {otherDst otherSrc : Nat}
    (apart : otherDst ≠ dst ∨ otherSrc ≠ src) :
    payload dst (src * width + p) ∉ chunk otherDst otherSrc width := by
  intro h
  obtain ⟨i, hi, eq⟩ := List.mem_map.mp h
  have small := List.mem_range.mp hi
  have rank : otherDst = dst := by simpa [payload] using congrArg Addr.space eq
  have offset : otherSrc * width + i = src * width + p := congrArg Addr.offset eq
  have neq : otherSrc ≠ src := apart.resolve_left (not_not_intro rank)
  rcases Nat.lt_or_gt_of_ne neq with smaller | larger
  · have bound := Nat.mul_le_mul_right width smaller
    rw [Nat.succ_mul] at bound
    omega
  · have bound := Nat.mul_le_mul_right width larger
    rw [Nat.succ_mul] at bound
    omega

theorem copy_outside (w : CellWrites) (s : DistState) (dest : List Addr) (data : List MemCell)
    (p : Addr) (outside : p ∉ dest) :
    ((dest.zip data).foldl (fun st x => w.put st x.1 x.2) s).cell p = s.cell p := by
  apply copy_selected
  · intro x hx hit
    exact (outside (hit ▸ List.of_mem_zip hx |>.1)).elim
  · exact Or.inl rfl

theorem cells_after_copy (w : CellWrites) (s snapshot : DistState) (sender peer width : Nat) (i : Fin width) :
    (((transfer sender peer width).dst.zip ((transfer sender peer width).src.map snapshot.cell)).foldl
      (fun st x => w.put st x.1 x.2) s |>.cell (payload peer (sender*width+i))) =
      snapshot.cell (payload sender (sender*width+i)) := by
  simp only [transfer, chunk, List.map_map]
  rw [zipped]
  apply copy_selected
  · intro x hx eq
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp hx
    change payload peer (sender*width+j) = payload peer (sender*width+i) at eq
    have off := congrArg Addr.offset eq
    change sender*width+j = sender*width+i at off
    have same : j = i := by omega
    subst j
    rfl
  · right
    exact ⟨_, List.mem_map_of_mem (List.mem_range.mpr i.isLt), rfl⟩

/-- At any signed delivery step identified by its actual ticket, every selected
cell receives the captured value and the destination flag becomes one. Other
pending transfers and previous memory contents are unrestricted. -/
theorem delivery_reads_snapshot {l : Launch P} {s f : Config P} {ticket sender peer width : Nat}
    (snapshot : DistState)
    (origin : ∀ o ∈ s.pending, o.start = ticket →
      o.transfer = transfer sender peer width ∧ o.values = some ((transfer sender peer width).src.map snapshot.cell))
    (delivery : step l s (.delivery ticket) f) :
    f.mem.cell (flag peer sender) = .of .nat 1 ∧
      ∀ i : Fin width, f.mem.cell (payload peer (sender*width+i)) =
        snapshot.cell (payload sender (sender*width+i)) := by
  cases delivery with
  | @deliver before after o b old pend bound _ _ _ _ _ =>
    have mem : o ∈ s.pending := by rw [pend]; simp
    obtain ⟨tr, values⟩ := origin o mem rfl
    rw [tr] at bound
    cases bound
    let pairs := o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))
    let copied := pairs.foldl (fun st x => l.cells.put st x.1 x.2) s.mem
    change (l.cells.put copied (flag peer sender) (.of .nat 1)).cell _ = _ ∧ _
    refine ⟨l.cells.read_same .., ?_⟩
    intro i
    change (l.cells.put copied (flag peer sender) (.of .nat 1)).cell _ = _
    rw [l.cells.read_other _ _ _ _ (by simp [payload, flag])]
    dsimp only [copied, pairs]
    rw [values, tr]
    exact cells_after_copy l.cells _ _ _ _ _ _

#axiomsClean chunk_separate
#axiomsClean copy_outside
#axiomsClean cells_after_copy
#axiomsClean delivery_reads_snapshot
end VeriTile.Bench.T02.RouteB
