import VeriTile.Dist.Frontend.TritonDist.Segments

/-! Reading 4 tool check (iii): the warp-strided loops cover the CTA loop.
The front end lowers `for v in range(w, n, K)` with `natBindings` (one binding
of `v` per iteration). For `K > 0`, the loops of `w = 0, …, K − 1` together
bind each `v < n` exactly once (`cover`), which is what lets reading 4 read them
as the CTA loop `for v in range(n)`. That the CTA has exactly `K = num_warps`
warps, so that `w = tid(0) // 32` takes each of those values in one warp, is
the cover condition's launch assumption, not proved here. -/
namespace VeriTile.Dist.Frontend.TritonDist.WarpStride
open VeriTile.Triton
open private natBindings from VeriTile.Dist.Frontend.TritonDist.Segments

/-- The values that the lowering of `range(w, n, K)` binds, in order. -/
def values (w n K : Nat) : List Nat :=
  (List.range ((n - w + K - 1) / K)).map (w + · * K)

theorem natBindings_eq (index : RegName) {w n K : Nat} (hK : 0 < K) :
    natBindings index w n K = (values w n K).map fun v => .assign .nat [] index (.constNat v) := by
  simp [natBindings, values, Nat.pos_iff_ne_zero.mp hK, Function.comp_def]

theorem mem_values {w n K v : Nat} (hK : 0 < K) (hw : w < K) :
    v ∈ values w n K ↔ v < n ∧ v % K = w := by
  simp only [values, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, rfl⟩
    have hlt : (i + 1) * K ≤ n - w + K - 1 := (Nat.le_div_iff_mul_le hK).mp hi
    refine ⟨?_, ?_⟩
    · rw [Nat.add_mul] at hlt; omega
    · rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hw]
  · rintro ⟨hv, rfl⟩
    refine ⟨v / K, ?_, ?_⟩
    · apply (Nat.le_div_iff_mul_le hK).mpr
      have := Nat.div_add_mod v K
      rw [Nat.succ_mul, Nat.mul_comm]; omega
    · have := Nat.div_add_mod v K
      rw [Nat.mul_comm] at this; omega

theorem nodup_values {w n K : Nat} (hK : 0 < K) : (values w n K).Nodup := by
  refine (List.nodup_range).map ?_
  intro a b h
  dsimp only at h
  exact Nat.eq_of_mul_eq_mul_right hK (by omega)

/-- Each `v < n` is bound by exactly one of the `K` warp loops, once. -/
theorem cover {n K : Nat} (hK : 0 < K) :
    ((List.range K).flatMap fun w => values w n K).Perm (List.range n) := by
  have mem : ∀ v, v ∈ (List.range K).flatMap (fun w => values w n K) ↔ v ∈ List.range n := by
    intro v
    simp only [List.mem_flatMap, List.mem_range]
    constructor
    · rintro ⟨w, hw, hv⟩; exact ((mem_values hK hw).mp hv).1
    · intro hv; exact ⟨v % K, Nat.mod_lt _ hK, (mem_values hK (Nat.mod_lt _ hK)).mpr ⟨hv, rfl⟩⟩
  refine (List.perm_ext_iff_of_nodup ?_ List.nodup_range).mpr mem
  refine List.nodup_flatMap.mpr ⟨fun w _ => nodup_values hK, ?_⟩
  refine List.nodup_range.imp_of_mem fun {a b} ma mb hab => ?_
  intro v ha hb
  rw [List.mem_range] at ma mb
  exact hab (((mem_values hK ma).mp ha).2.symm.trans ((mem_values hK mb).mp hb).2)

end VeriTile.Dist.Frontend.TritonDist.WarpStride
