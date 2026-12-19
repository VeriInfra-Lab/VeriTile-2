import bench.tilelang.examples.families.Gemm

/-! B1. The signed clear and GEMM contracts for one 32×32 output tile.
The staging function reads immutable logical inputs. It models the two
parallel load loops as pointwise shared-memory updates. -/
namespace VeriTile.Bench.TileLang.Examples.Families.Product
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Dist
noncomputable section

def tile (space : Space) (name : String) : Expr.Region :=
  { base := ⟨space, ⟨name⟩, 0⟩, axes := [⟨32,32⟩, ⟨32,1⟩], dtype := .fp32 }

def lhs (z : Cta) := tile (.shared z) "a"
def rhs (z : Cta) := tile (.shared z) "b"
def acc (z : Cta) := tile (.fragment z) "acc"

def admits (z : Cta) : Bool :=
  gemmAdmits supportConservative (.cta z) (lhs z) (rhs z) (acc z)
    [32,32] [32,32] [32,32] false false

private theorem index_list_unique (ns : List Nat) : (Expr.indices ns).Nodup := by
  induction ns with
  | nil => simp [Expr.indices]
  | cons n ns ih =>
    rw [Expr.indices, List.nodup_flatMap]
    constructor
    · exact fun i _ => ih.map (fun _ _ h => (List.cons.inj h).2)
    · apply List.nodup_range.imp
      intro i j h
      apply List.disjoint_iff_ne.mpr
      intro u hu v hv
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hu
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hv
      exact fun he => h (List.cons.inj he).1

private theorem acc_unique (z : Cta) : (acc z).addrs.Nodup := by
  apply (index_list_unique _).map_on
  intro i hi j hj eq
  have e := congrArg Addr.offset eq
  change i ∈ Expr.indices [32,32] at hi
  change j ∈ Expr.indices [32,32] at hj
  rw [Expr.mem_indices] at hi hj
  rcases i with _|⟨r,_|⟨c,_|_⟩⟩ <;> simp [Expr.inBounds] at hi
  rcases j with _|⟨r',_|⟨c',_|_⟩⟩ <;> simp [Expr.inBounds] at hj
  simp [acc, tile, Expr.Region.addrAt, Expr.offsetOf] at e
  have h : r = r' := by omega
  have g : c = c' := by omega
  rw [h,g]

theorem admitted (z : Cta) : admits z = true := by
  have sep : (acc z).addrs.all (fun p =>
      !(lhs z).addrs.contains p && !(rhs z).addrs.contains p) = true := by
    apply List.all_eq_true.mpr
    intro p hp
    have ha : p ∉ (lhs z).addrs := fun h =>
      by have := (Expr.space_of_mem_addrs hp).symm.trans (Expr.space_of_mem_addrs h)
         cases this
    have hb : p ∉ (rhs z).addrs := fun h =>
      by have := (Expr.space_of_mem_addrs hp).symm.trans (Expr.space_of_mem_addrs h)
         cases this
    simp [ha, hb]
  unfold admits gemmAdmits
  rw [sep, decide_eq_true (acc_unique z)]
  simp [Agent.cta?, ownTile, lhs, rhs, acc, tile, supportConservative, sharedSpace,
    fragmentSpace, tileSpace, gemmDTypes, gemmDims?, Expr.Region.extents, Expr.Region.isFull,
    Expr.Region.layout, Expr.denseAxes]


def stage (z : Cta) (x y : Nat → Nat → ℝ) (m n k r₀ c₀ t : Nat)
    (s : DistState) : DistState :=
  { s with cell := fun p =>
    let i := p.offset / 32
    let j := p.offset % 32
    if p.space = .shared z ∧ p.offset < 1024 then
      if p.region = ⟨"a"⟩ then
        .of .fp32 (some (if r₀ + i < m ∧ t*32+j < k then x (r₀+i) (t*32+j) else 0))
      else if p.region = ⟨"b"⟩ then
        .of .fp32 (some (if c₀ + j < n ∧ t*32+i < k then y (t*32+i) (c₀+j) else 0))
      else s.cell p
    else s.cell p }

def runTile (z : Cta) (x y : Nat → Nat → ℝ) (m n k r₀ c₀ : Nat)
    (s : DistState) : Nat → Option DistState
  | 0 => (clearContract (.cta z) (acc z)).run s
  | t+1 => do
    let before ← runTile z x y m n k r₀ c₀ s t
    (gemmContract supportConservative (.cta z) (lhs z) (rhs z) (acc z)
      [32,32] [32,32] [32,32] false false false).run (stage z x y m n k r₀ c₀ t before)

private theorem clear_zero (z : Cta) (s : DistState) (r c : Nat) (hr : r < 32) (hc : c < 32) :
    ∃ u, (clearContract (.cta z) (acc z)).run s = some u ∧
      u.cell ((acc z).addrAt [r,c]) = .of .fp32 (some 0) := by
  refine ⟨_, Contract.run_eq_some_of_pre _ ?_, ?_⟩
  · exact ⟨rfl, rfl, rfl⟩
  · have h : (acc z).addrAt [r,c] ∈ (acc z).cells := by
      apply Expr.mem_cells.mpr
      exact List.mem_map.mpr ⟨[r,c], Expr.mem_indices.mpr
        (by simp [Expr.inBounds, Expr.Region.extents, acc, tile, hr, hc]), rfl⟩
    unfold clearContract fillContract writeContract
    rw [overlay_cell_of_mem _ _ h]
    rfl

theorem tile_fold (z : Cta) (x y : Nat → Nat → ℝ)
    (m n k r₀ c₀ r c : Nat) (s : DistState) (hr : r < 32) (hc : c < 32)
    (hm : r₀ + r < m) (hn : c₀ + c < n) (t : Nat) :
    ∃ u, runTile z x y m n k r₀ c₀ s t = some u ∧
      u.cell ((acc z).addrAt [r,c]) = .of .fp32
        (some (tiledDot (fun i => x (r₀+r) i * y i (c₀+c)) k t)) := by
  induction t with
  | zero => exact clear_zero z s r c hr hc
  | succ t ih =>
    obtain ⟨u, hu, hval⟩ := ih
    rw [runTile, hu]
    refine gemm_tile_step (lhs z) (rhs z) (acc z) (.cta z)
      (stage z x y m n k r₀ c₀ t u) r c t k (x (r₀+r)) (fun i => y i (c₀+c))
      (admitted z) rfl rfl hr hc ?_ ?_ ?_
    · intro i hi
      simp [gemmA, stage, lhs, tile, Expr.Region.addrAt, Expr.offsetOf, hm,
        show r*32+i < 1024 by omega, show (r*32+i)/32 = r by omega,
        show (r*32+i)%32 = i by omega]
    · intro i hi
      simp [gemmB, stage, rhs, tile, Expr.Region.addrAt, Expr.offsetOf, hn,
        show i*32+c < 1024 by omega, show (i*32+c)/32 = i by omega,
        show (i*32+c)%32 = c by omega]
    · simpa [stage, acc, tile, Expr.Region.addrAt] using hval

/-- Any unmasked store to the same logical output has this same program ID
and the same lane. Physical aliasing of output strides is a host obligation. -/
theorem unique_store (cols pid i j r c : Nat)
    (hi : i < 32) (hj : j < 32)
    (hr : pid / cols * 32 + i = r) (hc : pid % cols * 32 + j = c) :
    pid = r / 32 * cols + c / 32 ∧ i = r % 32 ∧ j = c % 32 := by
  have hd : r / 32 = pid / cols := by omega
  have hm : c / 32 = pid % cols := by omega
  rw [hd, hm, Nat.div_add_mod' _ _]
  exact ⟨rfl, by omega, by omega⟩

/-- Every logical output picks a launched program and a lane within its
tile. The K loop runs from clear, including K = 0 and a partial last tile.
The conclusion is about the accumulator before the final global store. -/
theorem product_accumulator {m n : Nat} (r : Fin m) (c : Fin n)
    (k sx sk sy sn : Nat) (x y : Nat → ℝ) (s : DistState) :
    let cols := (n+31)/32
    let pid := (r.val/32)*cols + c.val/32
    let z : Cta := ⟨0, [pid]⟩
    pid < (m+31)/32 * cols ∧
    ∃ u, runTile z (fun i j => x (i*sx + j*sk)) (fun i j => y (i*sy + j*sn))
      m n k (pid/cols*32) (pid%cols*32) s ((k+31)/32) = some u ∧
      u.cell ((acc z).addrAt [r.val%32, c.val%32]) = .of .fp32
        (some (∑ j : Fin k, x (r.val*sx + j.val*sk) * y (j.val*sy + c.val*sn))) := by
  intro cols pid z
  have hc : c.val / 32 < cols := by unfold cols; omega
  have hr : r.val / 32 < (m+31)/32 := by omega
  have pos := Nat.zero_lt_of_lt hc
  have hp : pid / cols = r.val/32 := by
    unfold pid
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt hc, zero_add]
  have hq : pid % cols = c.val/32 := by
    unfold pid
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
  constructor
  · calc
      pid < r.val/32*cols + cols := Nat.add_lt_add_left hc _
      _ = (r.val/32+1)*cols := (Nat.succ_mul ..).symm
      _ ≤ _ := Nat.mul_le_mul_right cols hr
  rw [hp, hq]
  obtain ⟨u, hu, hv⟩ := tile_fold z (fun i j => x (i*sx + j*sk))
    (fun i j => y (i*sy + j*sn)) m n k (r.val/32*32) (c.val/32*32)
    (r.val%32) (c.val%32) s (by omega) (by omega) (by omega) (by omega) ((k+31)/32)
  refine ⟨u, hu, ?_⟩
  rw [show r.val/32*32+r.val%32 = r.val by omega,
    show c.val/32*32+c.val%32 = c.val by omega, product_correct] at hv
  exact hv

#axiomsClean unique_store
#axiomsClean product_accumulator
end
end VeriTile.Bench.TileLang.Examples.Families.Product
