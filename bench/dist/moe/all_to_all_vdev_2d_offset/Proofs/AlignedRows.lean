import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanI32

/-! # D2 aligned scan: the warp-zero row-end loop (#1530)

For one tile per row and one batch, start with the inclusive prefixes of the row
totals. At iteration k the entire warp reads *the current* lane k. The suffix
shift accounts for all preceding padding. This is the value calculation only.
It assumes the input prefixes and local exclusive sums, and does not establish
that the compiled scan runs safely or that any store has been delivered. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedRows
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open OffsetLayout ScanI32

/-- A16 clause 3 at a single dynamic occurrence in warp zero of a 1-D, group-zero
launch. All 32 lanes execute the same full-mask indexed shuffle at the same site,
step and source lane. Only signed i32 operands constrain the oracle. The contract
concerns values alone and provides no memory ordering. -/
def IndexStepI32 (o : WarpPremiseOracle) (site step : Nat) (src : Fin 32)
    (v : WarpVec Int) : Prop :=
  (∀ l, FitsI32 (v l)) → ∀ l : Fin 32, o.shuffle .index site l.val step = v src

/-- Signed A16 indexed shuffle restricted to warp zero. Extend the vector
periodically outside that warp, where this hypothesis makes no demands. -/
theorem index_of_cuda {o : WarpPremiseOracle} {site step : Nat} {src : Fin 32}
    {v : WarpVec Int}
    (h : CudaShflSyncOracleStep 1 site step src
      (fun t => v ⟨t % 32, Nat.mod_lt _ (by decide)⟩) o) :
    IndexStepI32 o site step src v := by
  intro _ l
  simpa [Nat.mod_eq_of_lt src.isLt] using h 0 (by decide) l.val l.isLt

/-- One row per tile. The second scan supplies the inclusive prefixes before padding. -/
def total (width : Nat) (x : Nat → Nat) (r : Nat) : Nat :=
  Route.exclScan (fun c => x (r * width + c)) width

def initial (width : Nat) (x : Nat → Nat) : WarpVec Int :=
  fun l => Route.exclScan (total width x) (l.val + 1)

/-- Update every lane from k onwards. No lane in the warp skips the shuffle. -/
def shift (A : Nat) (o : WarpPremiseOracle) (site step : Nat)
    (k : Fin 32) (v : WarpVec Int) : WarpVec Int :=
  majorAlignShflStep A (fun _ _ l => o.shuffle .index site l.val step)
    (fun _ _ => Bool.true) k v

def rows (A : Nat) (o : WarpPremiseOracle) (site first : Nat)
    (v : WarpVec Int) : Nat → WarpVec Int
  | 0 => v
  | k+1 =>
    let prev := rows A o site first v k
    if h : k < 32 then shift A o site (first + k) ⟨k,h⟩ prev else prev

/-- Side conditions for the k loop, including the signed input bound at each
dynamic occurrence. The index field is the clause-3 value premise, not a
conclusion about arbitrary oracles. -/
structure Valid (A : Nat) (o : WarpPremiseOracle) (site first : Nat)
    (v : WarpVec Int) (n : Nat) : Prop where
  count : n ≤ 32
  range : ∀ k < n, ∀ l, FitsI32 (rows A o site first v k l)
  index : ∀ k (h : k < n), IndexStepI32 o site (first + k)
    ⟨k, Nat.lt_of_lt_of_le h count⟩ (rows A o site first v k)

private theorem align_coe {A : Nat} (ha : 1 < A) (x : Nat) :
    alignRowEnd A x = (Route.alignUp A x : Int) := by
  unfold alignRowEnd Route.alignUp
  rw [Nat.cast_max, Nat.cast_mul, Int.natCast_ediv, Nat.cast_sub (by omega : 1 ≤ x + A)]
  simp

/-- Strictly earlier lanes are aligned. The unprocessed suffix retains its
relative differences and carries the cumulative padding of the prefix. -/
theorem rows_invariant {A width n site first : Nat} {o : WarpPremiseOracle}
    {x : Nat → Nat} (ha : 1 < A)
    (valid : Valid A o site first (initial width x) n) (k : Nat) (hk : k ≤ n)
    (l : Fin 32) :
    rows A o site first (initial width x) k l =
      if l.val < k then (Route.rowStart A width x (l.val+1) : Int)
      else initial width x l + (Route.rowStart A width x k : Int) -
        Route.exclScan (total width x) k := by
  induction k generalizing l with
  | zero => simp [rows, Route.rowStart, Route.exclScan]
  | succ k ih =>
    have bound := valid.count
    have lt : k < 32 := by omega
    have h := ih (by omega)
    have pivot := h ⟨k,lt⟩
    simp only [lt_self_iff_false, if_false, initial, Route.exclScan, Nat.cast_add] at pivot
    have hv : rows A o site first (initial width x) k ⟨k, lt⟩ =
        ((Route.rowStart A width x k + total width x k : Nat) : Int) := by
      rw [Nat.cast_add]
      omega
    rw [rows, dif_pos lt]
    simp only [shift, majorAlignShflStep, if_true]
    rw [valid.index k hk (valid.range k hk) l, hv, align_coe ha, h l]
    have hs : Route.rowStart A width x (k+1) =
        Route.alignUp A (Route.rowStart A width x k + total width x k) := rfl
    rw [hs, Route.exclScan, Nat.cast_add, Nat.cast_add]
    split_ifs <;> try omega
    have hl : l.val = k := by omega
    simp only [initial, hl, hs, Route.exclScan, Nat.cast_add]
    omega

/-- The add-back uses the previous tile's adjusted inclusive prefix. -/
def offset (ends : WarpVec Int) (width : Nat) (x : Nat → Nat) (j : Nat) : Int :=
  let r := j / width
  let carry := if h : 0 < r ∧ r ≤ 32 then ends ⟨r-1, by omega⟩ else 0
  carry + Route.exclScan (fun c => x (r * width + c)) (j % width)

/-- Composition with the aligned layout at each in-range receiver cell. -/
theorem offset_eq_localOffSpec (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {A site first n : Nat} {o : WarpPremiseOracle} (ha : 1 < A)
    (hw : 0 < p.M ∧ p.M ≤ 32)
    (valid : Valid A o site first (initial p.M (p.outSplits input d)) n)
    (j : Nat) (hj : j < n * p.M) :
    offset (rows A o site first (initial p.M (p.outSplits input d)) n)
      p.M (p.outSplits input d) j = (p.localOffSpec A input d j : Int) := by
  have lt := (Nat.div_lt_iff_lt_mul hw.1).mpr hj
  have hn := valid.count
  simp only [Route.localOffSpec, if_neg (not_le.mpr ha), Route.alignedScan, offset, Nat.cast_add]
  congr 1
  split
  · next h =>
    rw [rows_invariant ha valid n le_rfl, if_pos (by simp; omega)]
    simp [Nat.sub_add_cancel h.1]
  · next h =>
    have hz : j / p.M = 0 := Nat.eq_zero_of_not_pos (fun hp => h ⟨hp, lt.le.trans hn⟩)
    simp [hz, Route.rowStart]

/-! ## The two allocation checks for the 32-warp host call

D2:96–106, 139–142 and 562–564. These are mathematical bounds on the
requested element indices. They assume representable dimensions and index
arithmetic. They neither model scheduling nor guard the original source. -/

def tiles (width : Nat) := (width + 31) / 32

def tasks (height width : Nat) := height * tiles width

/-- Every final-store lane admitted by the actual column-only guard fits. -/
def outputFits (height width : Nat) : Prop :=
  ∀ k < tiles (tasks height width) * 32,
    ∀ l < min 32 (width - k % tiles width * 32),
      k / tiles width * width + k % tiles width * 32 + l < height * width

/-- There is a partial-sum slot for each valid tile's last lane. -/
def partialFits (height width : Nat) : Prop :=
  ∀ k < tasks height width, k < 2 * tiles (height * width)

/-- The tail warp with task ID exactly `tasks` would write the first
element past the allocation. Excluding such a warp is also sufficient for
the output address calculation, including a short last column tile. -/
theorem outputFits_iff (height width : Nat) (hw : 0 < width) :
    outputFits height width ↔ tasks height width % 32 = 0 := by
  have ht : 0 < tiles width := by unfold tiles; omega
  constructor
  · intro ok
    by_contra bad
    have hp : tasks height width < tiles (tasks height width) * 32 := by
      unfold tiles
      omega
    have hm : tasks height width % tiles width = 0 := Nat.mul_mod_left _ _
    have hd : tasks height width / tiles width = height := Nat.mul_div_cancel _ ht
    have h := ok (tasks height width) hp 0 (by rw [hm]; omega)
    rw [hd, hm] at h
    omega
  · intro hfull k hk l hl
    have hlt : k < tasks height width := by unfold tiles at hk; omega
    have hr := (Nat.div_lt_iff_lt_mul ht).mpr hlt
    have le := Nat.mul_le_mul_right width hr
    rw [Nat.succ_mul] at le
    omega

theorem partialFits_iff (height width : Nat) :
    partialFits height width ↔ tasks height width ≤ 2 * tiles (height * width) := by
  constructor
  · intro ok
    by_contra! h
    exact (Nat.lt_irrefl _) (ok _ h)
  · intro h k hk
    exact hk.trans_le h

/-- Unsigned original-path arithmetic domain. At 32 rows and 16–32
columns there is one full batch of row tiles. Both host allocations fit.
The row prefixes and the local exclusive sums are still mathematical
inputs. This does not assert a completed GPU or S4 execution. -/
theorem one_batch (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {A site first : Nat} {o : WarpPremiseOracle} (ha : 1 < A)
    (hw : 16 ≤ p.M ∧ p.M ≤ 32)
    (valid : Valid A o site first (initial p.M (p.outSplits input d)) 32) :
    outputFits 32 p.M ∧ partialFits 32 p.M ∧
    ∀ j < 32 * p.M, offset (rows A o site first (initial p.M (p.outSplits input d)) 32)
      p.M (p.outSplits input d) j = (p.localOffSpec A input d j : Int) := by
  rw [outputFits_iff _ _ (by omega), partialFits_iff]
  have ht : tiles p.M = 1 := by unfold tiles; omega
  simp only [tasks, ht, Nat.mul_one]
  refine ⟨by decide, ?_, fun j hj =>
    offset_eq_localOffSpec p input d ha (by omega) valid j hj⟩
  unfold tiles
  omega

#axiomsClean index_of_cuda
#print_trust_assumptions index_of_cuda
#axiomsClean one_batch
#print_trust_assumptions one_batch
#axiomsClean outputFits_iff
#axiomsClean partialFits_iff

#axiomsClean rows_invariant
#axiomsClean offset_eq_localOffSpec
#print_trust_assumptions offset_eq_localOffSpec

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedRows
