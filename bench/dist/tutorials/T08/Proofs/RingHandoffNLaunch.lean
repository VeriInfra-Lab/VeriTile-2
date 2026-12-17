import bench.dist.tutorials.T08.K21
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Roster
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Symbolic rank-count (`N : Nat`, `2 ≤ N`) single-node repaired ring launch
for Tutorial 08 (K19 and K21), sitting beside the signed fixed-configuration
`N = 4` launch in `RingHandoffLaunch.lean`.

Uses the approved `putmem_signal_nbi_block` + device-side NVSHMEM acquire wait
and one call starting from cleared flags (repeated calls are outside scope).

Places `2 * N * N + N` actors in one `Dist.Launch`:
- `2 * N * N` repaired K19 producer CTAs (`prod r s q` for rank `r : Fin N`,
  destination segment `s : Fin N`, column contributor `q : Bool`): each stores
  its BF16 word, executes GPU `acq_rel` fetch-add 1 on `cnt[r, s]`, and the
  second arriver (`old = 1`) issues GPU `release` `SET 1` on `in_flag[r, s]`.
- `N` single-node ring consumer CTAs (`ring r` for `r : Fin N`): each executes
  the `N` ring stages `k = 0 .. N - 1` sequentially (`segment = (r + k + 1) % N`),
  waiting with GPU `acquire` on `in_flag[r, seg]`, and for `k > 0` waiting with
  NVSHMEM `acquire` on `red_flag[r, seg]` and running the verbatim K21
  `add_continuous_kernel` S3 segment (`K21.segment`), then for `k + 1 < N`
  issuing `putmem_signal_nbi_block` to `toRank r = (r + N - 1) % N`.

This module defines the symbolic-`N` launch, addresses, ring geometry, and
proves `SoundLaunch` with zero trust assumptions. All-schedule proofs live in
`RingHandoffN.lean`. -/

namespace VeriTile.Bench.T08.RingHandoffN
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T08
noncomputable section

private theorem pos_of_fin {N : Nat} (r : Fin N) : 0 < N :=
  Nat.lt_of_le_of_lt (Nat.zero_le r.val) r.isLt

/-- Next rank in the `N`-rank T08 ring (`to_rank = (rank + N - 1) % N`). -/
def toRank {N : Nat} (r : Fin N) : Fin N :=
  ⟨(r.val + N - 1) % N, Nat.mod_lt _ (pos_of_fin r)⟩

/-- Predecessor rank feeding `r` in the `N`-rank T08 ring (`(rank + 1) % N`). -/
def fromRank {N : Nat} (r : Fin N) : Fin N :=
  ⟨(r.val + 1) % N, Nat.mod_lt _ (pos_of_fin r)⟩

/-- Segment processed by rank `r` at stage `k` (`(r + k + 1) % N`). -/
def segOf {N : Nat} (r k : Fin N) : Fin N :=
  ⟨(r.val + k.val + 1) % N, Nat.mod_lt _ (pos_of_fin r)⟩

/-- The unique rank processing segment `s` at stage `k` (`(s + 2 * N - 1 - k) % N`). -/
def rankOf {N : Nat} (s k : Fin N) : Fin N :=
  ⟨(s.val + 2 * N - 1 - k.val) % N, Nat.mod_lt _ (pos_of_fin s)⟩

/-- Stage index `k : Fin N` at which rank `r` processes segment `s`. -/
def stageOf {N : Nat} (r s : Fin N) : Fin N :=
  ⟨(s.val + 2 * N - 1 - r.val) % N, Nat.mod_lt _ (pos_of_fin r)⟩

private theorem mod_add_cancel {N a b : Nat} (ha : a < N) :
    (a + b * N) % N = a := by
  rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]

theorem toRank_fromRank {N : Nat} (r : Fin N) : toRank (fromRank r) = r := by
  have hr := r.isLt
  apply Fin.ext
  dsimp [toRank, fromRank]
  have h1 : (r.val + 1) % N + N - 1 = (r.val + 1) % N + (N - 1) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h2 : r.val + 1 + (N - 1) = r.val + 1 * N := by omega
  rw [h2, mod_add_cancel hr]

theorem fromRank_toRank {N : Nat} (r : Fin N) : fromRank (toRank r) = r := by
  have hr := r.isLt
  apply Fin.ext
  dsimp [fromRank, toRank]
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : r.val + N - 1 + 1 = r.val + 1 * N := by omega
  rw [h1, mod_add_cancel hr]

theorem segOf_rankOf {N : Nat} (s k : Fin N) : segOf (rankOf s k) k = s := by
  have hs := s.isLt
  have hk := k.isLt
  apply Fin.ext
  dsimp [segOf, rankOf]
  have h1 : (s.val + 2 * N - 1 - k.val) % N + k.val + 1 =
      (s.val + 2 * N - 1 - k.val) % N + (k.val + 1) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h2 : s.val + 2 * N - 1 - k.val + (k.val + 1) = s.val + 2 * N := by omega
  rw [h2, mod_add_cancel hs]

theorem rankOf_segOf {N : Nat} (r k : Fin N) : rankOf (segOf r k) k = r := by
  have hr := r.isLt
  have hk := k.isLt
  apply Fin.ext
  dsimp [rankOf, segOf]
  have h1 : (r.val + k.val + 1) % N + 2 * N - 1 - k.val =
      (r.val + k.val + 1) % N + (2 * N - 1 - k.val) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h2 : r.val + k.val + 1 + (2 * N - 1 - k.val) = r.val + 2 * N := by omega
  rw [h2, mod_add_cancel hr]

theorem segOf_last {N : Nat} (hN : 2 ≤ N) (r : Fin N) :
    segOf r ⟨N - 1, by omega⟩ = r := by
  have hr := r.isLt
  apply Fin.ext
  dsimp [segOf]
  have h1 : r.val + (N - 1) + 1 = r.val + 1 * N := by omega
  rw [h1, mod_add_cancel hr]

theorem toRank_rankOf {N : Nat} (s : Fin N) (h : Fin (N - 1)) :
    toRank (rankOf s ⟨h.val, by omega⟩) = rankOf s ⟨h.val + 1, by omega⟩ := by
  have hh := h.isLt
  apply Fin.ext
  dsimp [toRank, rankOf]
  have h1 : (s.val + 2 * N - 1 - h.val) % N + N - 1 =
      (s.val + 2 * N - 1 - h.val) % N + (N - 1) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h2 : s.val + 2 * N - 1 - h.val + (N - 1) =
      (s.val + 2 * N - 1 - (h.val + 1)) + 1 * N := by omega
  rw [h2, Nat.add_mul_mod_self_right]

theorem fromRank_rankOf {N : Nat} (s : Fin N) (h : Fin (N - 1)) :
    fromRank (rankOf s ⟨h.val + 1, by omega⟩) = rankOf s ⟨h.val, by omega⟩ := by
  rw [← toRank_rankOf s h, fromRank_toRank]

theorem segOf_stageOf {N : Nat} (r s : Fin N) : segOf r (stageOf r s) = s := by
  have hr := r.isLt
  have hs := s.isLt
  apply Fin.ext
  dsimp [segOf, stageOf]
  have h1 : r.val + (s.val + 2 * N - 1 - r.val) % N + 1 =
      (s.val + 2 * N - 1 - r.val) % N + (r.val + 1) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h2 : s.val + 2 * N - 1 - r.val + (r.val + 1) = s.val + 2 * N := by omega
  rw [h2, mod_add_cancel hs]

theorem stageOf_segOf {N : Nat} (r k : Fin N) : stageOf r (segOf r k) = k := by
  have hr := r.isLt
  have hk := k.isLt
  apply Fin.ext
  dsimp [stageOf, segOf]
  have h1 : (r.val + k.val + 1) % N + 2 * N - 1 - r.val =
      (r.val + k.val + 1) % N + (2 * N - 1 - r.val) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h2 : r.val + k.val + 1 + (2 * N - 1 - r.val) = k.val + 2 * N := by omega
  rw [h2, mod_add_cancel hk]

theorem rankOf_stageOf {N : Nat} (r s : Fin N) : rankOf s (stageOf r s) = r := by
  have h := segOf_stageOf r s
  have h2 := congrArg (fun x => rankOf x (stageOf r s)) h
  dsimp only at h2
  rw [rankOf_segOf] at h2
  exact h2.symm

theorem stageOf_rankOf {N : Nat} (s k : Fin N) : stageOf (rankOf s k) s = k := by
  have h := segOf_rankOf s k
  have h2 := congrArg (stageOf (rankOf s k)) h
  rw [stageOf_segOf] at h2
  exact h2.symm

theorem segOf_fromRank {N : Nat} (r : Fin N) (k : Fin (N - 1)) :
    segOf (fromRank r) ⟨k.val, by omega⟩ = segOf r ⟨k.val + 1, by omega⟩ := by
  have hN := pos_of_fin r
  apply Fin.ext
  dsimp [segOf, fromRank]
  have h1 : (r.val + 1) % N + k.val + 1 = (r.val + 1) % N + (k.val + 1) := by omega
  rw [h1, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  congr 1; omega

theorem stageOf_toRank {N : Nat} (r s : Fin N) (k : Fin (N - 1))
    (h : segOf r ⟨k.val, by omega⟩ = s) :
    stageOf (toRank r) s = ⟨k.val + 1, by omega⟩ := by
  have h1 : segOf (toRank r) ⟨k.val + 1, by omega⟩ = s := by
    rw [← segOf_fromRank (toRank r) k, fromRank_toRank, h]
  have h2 := congrArg (stageOf (toRank r)) h1
  rw [stageOf_segOf] at h2
  exact h2.symm

/-- Exact partial reduction tree for segment `s` after ring stage `k < N`. -/
def ringOrderStep {N : Nat} (s : Fin N) : (k : Nat) → k < N → ReduceOrder (Fin N)
  | 0, h0 => .input (rankOf s ⟨0, h0⟩)
  | k + 1, hk => .add (.input (rankOf s ⟨k + 1, hk⟩)) (ringOrderStep s k (by omega))

/-- Exact `N`-stage reduction tree evaluated by rank `r`'s single-node ring. -/
def ringOrder {N : Nat} (hN : 2 ≤ N) (r : Fin N) : ReduceOrder (Fin N) :=
  ringOrderStep r (N - 1) (by omega)

private theorem mem_ringOrderStep_leaves {N : Nat} (s : Fin N) :
    ∀ (k : Nat) (hk : k < N) (q : Fin N),
      q ∈ (ringOrderStep s k hk).leaves ↔ (stageOf q s).val ≤ k := by
  intro k
  induction k with
  | zero =>
    intro hk q
    simp only [ringOrderStep, ReduceOrder.leaves, List.mem_singleton, Nat.le_zero]
    constructor
    · rintro rfl; rw [stageOf_rankOf]
    · intro h0
      have hst : stageOf q s = ⟨0, hk⟩ := Fin.ext h0
      rw [← hst, rankOf_stageOf]
  | succ k ih =>
    intro hk q
    simp only [ringOrderStep, ReduceOrder.leaves, List.mem_append, List.mem_singleton, ih (by omega)]
    constructor
    · rintro (rfl | hle)
      · rw [stageOf_rankOf]
      · omega
    · intro hle
      by_cases heq : (stageOf q s).val = k + 1
      · left
        have hst : stageOf q s = ⟨k + 1, hk⟩ := Fin.ext heq
        rw [← hst, rankOf_stageOf]
      · right; omega

private theorem nodup_ringOrderStep_leaves {N : Nat} (s : Fin N) :
    ∀ (k : Nat) (hk : k < N), (ringOrderStep s k hk).leaves.Nodup := by
  intro k
  induction k with
  | zero =>
    intro hk; simp [ringOrderStep, ReduceOrder.leaves]
  | succ k ih =>
    intro hk
    simp only [ringOrderStep, ReduceOrder.leaves, List.singleton_append, List.nodup_cons]
    refine ⟨?_, ih (by omega)⟩
    intro hmem
    have hle := (mem_ringOrderStep_leaves s k (by omega) _).mp hmem
    rw [stageOf_rankOf] at hle
    dsimp at hle; omega

theorem ringOrder_covers {N : Nat} (hN : 2 ≤ N) (r : Fin N) : (ringOrder hN r).Covers := by
  unfold ReduceOrder.Covers ReduceOrder.CoversOn ringOrder
  refine ⟨nodup_ringOrderStep_leaves r (N - 1) (by omega), fun q => ?_⟩
  rw [mem_ringOrderStep_leaves]
  have hlt := (stageOf q r).isLt
  simp only [Finset.mem_univ, iff_true]
  omega

/-- Compact injective binary character tag for natural numbers (used for region names). -/
def binTag (n : Nat) : List Char :=
  if h : n = 0 then []
  else (if n % 2 = 0 then '0' else '1') :: binTag (n / 2)
termination_by n
decreasing_by omega

theorem binTag_inj {a b : Nat} (h : binTag a = binTag b) : a = b := by
  induction a using Nat.strong_induction_on generalizing b with
  | h a ih =>
    rw [binTag.eq_def a, binTag.eq_def b] at h
    by_cases ha : a = 0
    · by_cases hb : b = 0
      · exact ha.trans hb.symm
      · simp [ha, hb] at h
    · by_cases hb : b = 0
      · simp [ha, hb] at h
      · simp only [ha, hb, ↓reduceDIte, List.cons.injEq] at h
        have hmod : a % 2 = b % 2 := by
          have hc := h.1
          by_cases hm1 : a % 2 = 0 <;> by_cases hm2 : b % 2 = 0 <;> simp [hm1, hm2] at hc <;> omega
        have hdiv : a / 2 = b / 2 := ih (a / 2) (by omega) h.2
        omega

/-- Region name for a rank's input slice for segment `s`. -/
def inReg {N : Nat} (s : Fin N) : RegionName :=
  ⟨String.ofList ('i' :: 'n' :: '#' :: binTag s.val)⟩

/-- Region name for a rank's symmetric reduction buffer for segment `s`. -/
def redReg {N : Nat} (s : Fin N) : RegionName :=
  ⟨String.ofList ('r' :: 'e' :: 'd' :: '#' :: binTag s.val)⟩

/-- Region name for a rank's final reduce-scatter output slice. -/
def outReg : RegionName := "out"

def colOff (q : Bool) : Nat := if q then 1 else 0

def inAddr {N : Nat} (r s : Fin N) (q : Bool) : Addr := ⟨.global r.val, inReg s, colOff q⟩
def redAddr {N : Nat} (r s : Fin N) (q : Bool) : Addr := ⟨.global r.val, redReg s, colOff q⟩
def outAddr {N : Nat} (r : Fin N) (q : Bool) : Addr := ⟨.global r.val, outReg, colOff q⟩
def cntAddr {N : Nat} (r s : Fin N) : Addr := ⟨.global r.val, "cnt", s.val⟩
def inFlagAddr {N : Nat} (r s : Fin N) : Addr := ⟨.global r.val, "in_flag", s.val⟩
def redFlagAddr {N : Nat} (r s : Fin N) : Addr := ⟨.global r.val, "red_flag", s.val⟩

/-- Symmetric allocation predicate: `red#<tag>` (symmetric reduction buffers)
and `red_flag` (symmetric ring flags) are NVSHMEM-allocated; local GEMM outputs,
counters, local K19 ready flags, and final outputs are rank-local. -/
def isSymm (reg : RegionName) : Bool :=
  match reg.name.toList with
  | 'r' :: 'e' :: 'd' :: '#' :: _ => Bool.true
  | _ => reg.name == "red_flag"

theorem redAddr_symm {N : Nat} (r s : Fin N) (q : Bool) :
    isSymm (redAddr r s q).region = Bool.true := by
  simp [isSymm, redAddr, redReg]

theorem redFlagAddr_symm {N : Nat} (r s : Fin N) :
    isSymm (redFlagAddr r s).region = Bool.true := by
  change isSymm "red_flag" = Bool.true
  decide

theorem inReg_inj {N : Nat} {s1 s2 : Fin N} (h : inReg s1 = inReg s2) : s1 = s2 := by
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp only [inReg, String.toList_ofList, List.cons.injEq, true_and] at h1
  exact Fin.ext (binTag_inj h1)

theorem redReg_inj {N : Nat} {s1 s2 : Fin N} (h : redReg s1 = redReg s2) : s1 = s2 := by
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp only [redReg, String.toList_ofList, List.cons.injEq, true_and] at h1
  exact Fin.ext (binTag_inj h1)

private theorem colOff_inj {q1 q2 : Bool} (h : colOff q1 = colOff q2) : q1 = q2 := by
  cases q1 <;> cases q2 <;> simp [colOff] at h ⊢

theorem inAddr_inj {N : Nat} {r1 s1 r2 s2 : Fin N} {q1 q2 : Bool}
    (h : inAddr r1 s1 q1 = inAddr r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  simp only [inAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, inReg_inj h.2.1, colOff_inj h.2.2⟩

theorem redAddr_inj {N : Nat} {r1 s1 r2 s2 : Fin N} {q1 q2 : Bool}
    (h : redAddr r1 s1 q1 = redAddr r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  simp only [redAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, redReg_inj h.2.1, colOff_inj h.2.2⟩

theorem outAddr_inj {N : Nat} {r1 r2 : Fin N} {q1 q2 : Bool}
    (h : outAddr r1 q1 = outAddr r2 q2) : r1 = r2 ∧ q1 = q2 := by
  simp only [outAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, colOff_inj h.2.2⟩

theorem cntAddr_inj {N : Nat} {r1 s1 r2 s2 : Fin N}
    (h : cntAddr r1 s1 = cntAddr r2 s2) : r1 = r2 ∧ s1 = s2 := by
  simp only [cntAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem inFlagAddr_inj {N : Nat} {r1 s1 r2 s2 : Fin N}
    (h : inFlagAddr r1 s1 = inFlagAddr r2 s2) : r1 = r2 ∧ s1 = s2 := by
  simp only [inFlagAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem redFlagAddr_inj {N : Nat} {r1 s1 r2 s2 : Fin N}
    (h : redFlagAddr r1 s1 = redFlagAddr r2 s2) : r1 = r2 ∧ s1 = s2 := by
  simp only [redFlagAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

/-- Producer CTA `prodCta r s q` on rank `r`, segment `s`, column `q`. -/
def prodCta {N : Nat} (r s : Fin N) (q : Bool) : Cta := ⟨r.val, [10 + 2 * s.val + colOff q]⟩

/-- Ring consumer CTA `ringCta r` on rank `r`. -/
def ringCta {N : Nat} (r : Fin N) : Cta := ⟨r.val, [0]⟩

def prod {N : Nat} (r s : Fin N) (q : Bool) : Agent := .cta (prodCta r s q)
def ring {N : Nat} (r : Fin N) : Agent := .cta (ringCta r)

theorem prod_inj {N : Nat} {r1 s1 r2 s2 : Fin N} {q1 q2 : Bool}
    (h : prod r1 s1 q1 = prod r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  simp only [prod, prodCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  refine ⟨Fin.ext h.1, ?_, ?_⟩
  · cases q1 <;> cases q2 <;> simp [colOff] at h <;> exact Fin.ext (by omega)
  · cases q1 <;> cases q2 <;> simp [colOff] at h ⊢ <;> omega

theorem ring_inj {N : Nat} {r1 r2 : Fin N} (h : ring r1 = ring r2) : r1 = r2 := by
  simp only [ring, ringCta, Agent.cta.injEq, Cta.mk.injEq, and_true] at h
  exact Fin.ext h

theorem prod_ne_ring {N : Nat} (r1 s1 r2 : Fin N) (q1 : Bool) : prod r1 s1 q1 ≠ ring r2 := by
  intro h
  simp only [prod, prodCta, ring, ringCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  omega

private theorem viewAddr_plain {a : Agent} {reg : RegionName} (i : Nat)
    (hplain : reg.name.toList.head? ≠ some '@') :
    ViewName.address a reg i = ⟨.global a.rankOf, reg, i⟩ := by
  have hvis := ViewName.visible_global a a.rankOf reg i
  have hnm : ViewName.name a ⟨.global a.rankOf, reg, i⟩ hvis = reg :=
    ViewName.plain_home a reg hplain
  have haddr := ViewName.address_name a ⟨.global a.rankOf, reg, i⟩ hvis
  rw [hnm] at haddr
  exact haddr

theorem viewAddr_inReg {N : Nat} (r s : Fin N) (i : Nat) :
    ViewName.address (ring r) (inReg s) i = ⟨.global r.val, inReg s, i⟩ :=
  viewAddr_plain i (by simp [inReg])

theorem viewAddr_redReg {N : Nat} (r s : Fin N) (i : Nat) :
    ViewName.address (ring r) (redReg s) i = ⟨.global r.val, redReg s, i⟩ :=
  viewAddr_plain i (by simp [redReg])

theorem viewAddr_outReg {N : Nat} (r : Fin N) (i : Nat) :
    ViewName.address (ring r) outReg i = ⟨.global r.val, outReg, i⟩ :=
  viewAddr_plain i (by decide)

theorem viewAddr_prod_inReg {N : Nat} (r s : Fin N) (q : Bool) (i : Nat) :
    ViewName.address (prod r s q) (inReg s) i = ⟨.global r.val, inReg s, i⟩ :=
  viewAddr_plain i (by simp [inReg])

/-- Atomic increment transform for K19's repaired `acq_rel` counter RMW. -/
def addOne : MemCell → MemCell
  | .of .nat n => .of .nat (n + 1)
  | c => c

/-- K19 producer emissions. -/
def prodRmwEmit {N : Nat} (r s : Fin N) (q : Bool) : Emission :=
  ⟨prod r s q, .access .update (cntAddr r s) (.atomic .gpu .acqRel), .update addOne⟩

def prodSetEmit {N : Nat} (r s : Fin N) (q : Bool) : Emission :=
  ⟨prod r s q, .bump ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩, .noValue⟩

/-- Ring consumer emissions. -/
def waitInEmit {N : Nat} (r s : Fin N) : Emission :=
  ⟨ring r, .wait (.word (inFlagAddr r s)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def waitRedEmit {N : Nat} (r s : Fin N) : Emission :=
  ⟨ring r, .wait (.word (redFlagAddr r s)) .eq 1 (.shmem .acquire), .noValue⟩

/-- Approved `putmem_signal_nbi_block` transfer for rank `r` at stage `h : Fin (N - 1)`. -/
def ringTransfer {N : Nat} (r : Fin N) (h : Fin (N - 1)) : Transfer :=
  let s := segOf r ⟨h.val, by omega⟩
  let srcAddrs := if h.val = 0 then [inAddr r s Bool.false, inAddr r s Bool.true]
                  else [redAddr r s Bool.false, redAddr r s Bool.true]
  let dstAddrs := [redAddr (toRank r) s Bool.false, redAddr (toRank r) s Bool.true]
  { src := srcAddrs
    dst := dstAddrs
    completion := some ⟨.word (redFlagAddr (toRank r) s), .set, 1, .shmem .release⟩
    nbi := Bool.true }

def putEmit {N : Nat} (r : Fin N) (h : Fin (N - 1)) : Emission :=
  ⟨ring r, .initiate (ringTransfer r h), .noValue⟩

/-- Program counter across all `2 * N * N + N` actors. Each actor's `(r, s, q)` or `r`
identity lives in its `AgentProgram`, so every `PC` transition emits only events owned
by that actor. -/
inductive PC (N : Nat) where
  | prodStore
  | prodSet
  | prodStop
  | ringWaitIn (k : Fin N)
  | ringPut0
  | ringWaitRed (k : Fin (N - 1)) -- stage k + 1 ∈ {1, ..., N - 1}
  | ringRunK21 (k : Fin (N - 1))  -- stage k + 1 ∈ {1, ..., N - 1}
  deriving DecidableEq

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  cases a with
  | rank _ => rfl
  | cta c => exact σ.setBlock_block c.rank c.pid
  | group c g => exact σ.setSubView_subView (.group c g)
  | thread c g t => exact σ.setSubView_subView (.thread c g t)

/-- Idle (zero-footprint) segment owned by `a`. -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound := by
  refine ⟨fun _ _ h _ _ => by cases h; rfl,
    fun σ _ h => by
      cases h
      exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩,
    fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' h1 => by
      cases h1; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩

/-- Producer single-cell BF16 store S3 segment (`Segment.ofStmts`). -/
def prodStoreSeg {N : Nat} (r s : Fin N) (q : Bool) (v : ℝ) : Segment :=
  Segment.ofStmts (prod r s q)
    [.store .bf16 [] (.region (.cast (inReg s)) (.constNat (colOff q))) (.constFloat .bf16 v) .none]

theorem prodStoreSeg_footprintSound {N : Nat} (r s : Fin N) (q : Bool) (v : ℝ) :
    (prodStoreSeg r s q v).FootprintSound :=
  Segment.ofStmts_footprintSound (prodCta r s q) _

theorem prodStoreSeg_run {N : Nat} (r s : Fin N) (q : Bool) (v : ℝ) (σ : DistState) :
    ∃ σ', (prodStoreSeg r s q v).run σ = some σ' ∧
      (prodStoreSeg r s q v).reads σ = ∅ ∧
      (prodStoreSeg r s q v).writes σ = {inAddr r s q} ∧
      σ'.cell (inAddr r s q) = .of .bf16 (some v) ∧
      (∀ p, p ≠ inAddr r s q → σ'.cell p = σ.cell p) ∧
      (∀ a', a' ≠ prod r s q → DistState.SameLocal a' σ σ') := by
  let st : Stmt := .store .bf16 [] (.region (.cast (inReg s)) (.constNat (colOff q))) (.constFloat .bf16 v) .none
  let s0 := σ.view (prod r s q)
  let s1 := s0.writeMemTyped .bf16 (inReg s) (colOff q) (some v)
  have hcf : evalOp (.constFloat FloatDType.bf16 v) s0 =
      some (Tile.scalar (dtype := .bf16) (some v)) := by
    rw [evalOp]; rfl
  have hst : stepStmt st s0 = some s1 := by
    dsimp only [st]
    unfold stepStmt
    simp only [Bind.bind, Option.bind]
    erw [hcf]
    simp only [evalOp_constNat, TileShape.allIndices, List.foldl]
    rfl
  have hrunStmts : stepStmts [st] s0 = some s1 :=
    (stepStmts.cons_some hst).trans stepStmts.nil
  have hfoot : stmtsFoot [st] s0 = (∅, {(inReg s, colOff q)}) := by
    simp only [stmtsFoot, hst, Foot.seq, Set.union_empty]
    dsimp only [st]
    apply Prod.ext
    · simp [stmtFoot, memReads, opReads, maskReads]; rw [opReads.eq_def]
    · ext ⟨reg, off⟩
      simp only [stmtFoot, accessCells, evalOp_constNat, Option.some.injEq, exists_eq_left',
        Set.mem_setOf_eq, MaskOpt.Active, Set.mem_singleton_iff, Prod.mk.injEq]
      constructor
      · rintro ⟨⟨⟩, _, rfl, rfl⟩; exact ⟨rfl, rfl⟩
      · rintro ⟨rfl, rfl⟩; exact ⟨(), trivial, rfl, rfl⟩
  let σ' := σ.setView (prod r s q) s1
  have hrun : (prodStoreSeg r s q v).run σ = some σ' := by
    rw [prodStoreSeg, Segment.ofStmts_run_view]; exact congrArg (Option.map _) hrunStmts
  have hreads : (prodStoreSeg r s q v).reads σ = ∅ := by
    ext p
    change (∃ c ∈ (stmtsFoot [st] s0).1, ViewName.address (prod r s q) c.1 c.2 = p) ↔ p ∈ (∅ : Set Addr)
    rw [hfoot]; simp
  have hwrites : (prodStoreSeg r s q v).writes σ = {inAddr r s q} := by
    ext p
    change (∃ c ∈ (stmtsFoot [st] s0).2, ViewName.address (prod r s q) c.1 c.2 = p) ↔
      p ∈ ({inAddr r s q} : Set Addr)
    rw [hfoot]
    simp only [Set.mem_singleton_iff]
    constructor
    · rintro ⟨c, hc, rfl⟩; subst hc; exact viewAddr_prod_inReg r s q (colOff q)
    · rintro rfl; exact ⟨(inReg s, colOff q), rfl, viewAddr_prod_inReg r s q (colOff q)⟩
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_⟩
  · have hset := DistState.cell_setSubView_of_visible σ (a := prod r s q) (c := prodCta r s q) rfl s1
      (ViewName.address (prod r s q) (inReg s) (colOff q))
      (ViewName.visible_address (prod r s q) (inReg s) (colOff q))
    dsimp only [σ']
    rw [DistState.setView_eq_setSubView, show inAddr r s q = ViewName.address (prod r s q) (inReg s) (colOff q)
        from (viewAddr_prod_inReg r s q (colOff q)).symm,
      hset, ViewName.name_address, viewAddr_prod_inReg]
    simp [s1, BlockState.writeMemTyped, BlockState.writeMemAs]; rfl
  · intro p hne
    exact (prodStoreSeg_footprintSound r s q v).frame σ σ' hrun p (by rw [hwrites]; simp [hne])
  · intro a' hne
    exact DistState.sameLocal_setView_ne σ hne s1

/-- K21 segment for rank `r` at stage `k + 1` (`k : Fin (N - 1)`). Writes `outReg`
at the final stage `k.val + 2 = N`, and `redReg s` at earlier stages. -/
def ringK21Seg {N : Nat} (r : Fin N) (k : Fin (N - 1)) : Segment :=
  let s := segOf r ⟨k.val + 1, by omega⟩
  let out := if k.val + 2 = N then outReg else redReg s
  K21.segment (ringCta r) (inReg s) (redReg s) out 2

/-- Producer continuation after the `acq_rel` counter RMW. -/
def prodAfterRmw {N : Nat} (vals : List (Option MemCell)) : PC N :=
  match vals with
  | [some (.of .nat 1)] => .prodSet
  | _ => .prodStop

/-- Program for producer CTA `prod r s q`. -/
def prodProg {N : Nat} (vals : Fin N → Fin N → Bool → ℝ) (r s : Fin N) (q : Bool) : AgentProgram (PC N) where
  segment
    | .prodStore => prodStoreSeg r s q (vals r s q)
    | _ => idleSeg (prod r s q)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit r s q) [] prodAfterRmw
    | .prodSet, _ => .emitGroup (prodSetEmit r s q) [] (fun _ => .prodStop)
    | _, _ => .finish

/-- Program for ring consumer CTA `ring r`. -/
def ringProg {N : Nat} (hN : 2 ≤ N) (r : Fin N) : AgentProgram (PC N) where
  segment
    | .ringRunK21 k => ringK21Seg r k
    | _ => idleSeg (ring r)
  next
    | .ringWaitIn k, _ =>
        let s := segOf r k
        .emitGroup (waitInEmit r s) [] (fun _ =>
          if hk : k.val = 0 then .ringPut0
          else .ringWaitRed ⟨k.val - 1, by omega⟩)
    | .ringPut0, _ =>
        .emitGroup (putEmit r ⟨0, by omega⟩) [] (fun _ => .ringWaitIn ⟨1, by omega⟩)
    | .ringWaitRed k, _ =>
        let s := segOf r ⟨k.val + 1, by omega⟩
        .emitGroup (waitRedEmit r s) [] (fun _ => .ringRunK21 k)
    | .ringRunK21 k, _ =>
        if hk : k.val + 2 < N then
          .emitGroup (putEmit r ⟨k.val + 1, by omega⟩) [] (fun _ => .ringWaitIn ⟨k.val + 2, hk⟩)
        else .finish
    | _, _ => .finish

/-- Idle program for any agent outside the `2 * N * N + N` active CTAs. -/
def unusedProg {N : Nat} (a : Agent) : AgentProgram (PC N) where
  segment _ := idleSeg a
  next _ _ := .finish

/-- O(1) lookup decoding an active agent into a producer `(r, s, q)`. -/
def prodLookup (N : Nat) (a : Agent) : Option (Fin N × Fin N × Bool) :=
  match a with
  | .cta ⟨r, [id]⟩ =>
    if hr : r < N then
      if 10 ≤ id then
        let s := (id - 10) / 2
        if hs : s < N then
          some (⟨r, hr⟩, ⟨s, hs⟩, (id - 10) % 2 == 1)
        else none
      else none
    else none
  | _ => none

/-- O(1) lookup decoding an active agent into a ring consumer `r`. -/
def ringLookup (N : Nat) (a : Agent) : Option (Fin N) :=
  match a with
  | .cta ⟨r, [0]⟩ =>
    if hr : r < N then some ⟨r, hr⟩ else none
  | _ => none

theorem prodLookup_prod {N : Nat} (r s : Fin N) (q : Bool) :
    prodLookup N (prod r s q) = some (r, s, q) := by
  have hr := r.isLt
  have hs := s.isLt
  cases q
  · simp [prodLookup, prod, prodCta, colOff, hr, hs]
  · have h10 : 10 ≤ 10 + 2 * s.val + 1 := by omega
    simp [prodLookup, prod, prodCta, colOff, hr, h10]
    exact ⟨⟨by omega, Fin.ext (by dsimp; omega)⟩, by omega⟩

theorem prodLookup_ring {N : Nat} (r : Fin N) : prodLookup N (ring r) = none := by
  simp [prodLookup, ring, ringCta]

theorem ringLookup_ring {N : Nat} (r : Fin N) : ringLookup N (ring r) = some r := by
  simp [ringLookup, ring, ringCta, r.isLt]

theorem ringLookup_prod {N : Nat} (r s : Fin N) (q : Bool) : ringLookup N (prod r s q) = none := by
  cases q <;> simp [ringLookup, prod, prodCta, colOff]

theorem prodLookup_eq_some {N : Nat} {a : Agent} {r s : Fin N} {q : Bool}
    (h : prodLookup N a = some (r, s, q)) : a = prod r s q := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    match pids with
    | [id] =>
      simp only [prodLookup] at h
      split_ifs at h with hr h10 hs
      cases h
      simp only [prod, prodCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and]
      by_cases hm : (id - 10) % 2 = 1
      · simp [hm, colOff]; omega
      · have hm0 : (id - 10) % 2 = 0 := by omega
        simp [hm0, colOff]; omega
    | [] => simp [prodLookup] at h
    | _ :: _ :: _ => simp [prodLookup] at h
  | rank _ => simp [prodLookup] at h
  | group _ _ => simp [prodLookup] at h
  | thread _ _ _ => simp [prodLookup] at h

theorem ringLookup_eq_some {N : Nat} {a : Agent} {r : Fin N}
    (h : ringLookup N a = some r) : a = ring r := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    match pids with
    | [0] =>
      simp only [ringLookup] at h
      split_ifs at h with hr
      cases h; rfl
    | [] => simp [ringLookup] at h
    | (_ + 1) :: [] => simp [ringLookup] at h
    | _ :: _ :: _ => simp [ringLookup] at h
  | rank _ => simp [ringLookup] at h
  | group _ _ => simp [ringLookup] at h
  | thread _ _ _ => simp [ringLookup] at h

/-- The single combined `(2 * N * N + N)`-actor `Dist.Launch` for Tutorial 08's
symbolic-rank-count (`N ≥ 2`) single-node repaired ring. -/
def launch {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) : Launch (PC N) where
  program a :=
    match prodLookup N a with
    | some (r, s, q) => prodProg vals r s q
    | none =>
      match ringLookup N a with
      | some r => ringProg hN r
      | none => unusedProg a
  start a :=
    match prodLookup N a with
    | some _ => some .prodStore
    | none =>
      match ringLookup N a with
      | some _ => some (.ringWaitIn ⟨0, by omega⟩)
      | none => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem launch_start_prod {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (r s : Fin N) (q : Bool) :
    (launch hN w vals).start (prod r s q) = some .prodStore := by
  simp [launch, prodLookup_prod]

theorem launch_start_ring {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (r : Fin N) :
    (launch hN w vals).start (ring r) = some (.ringWaitIn ⟨0, by omega⟩) := by
  simp [launch, prodLookup_ring, ringLookup_ring]

theorem launch_start_other {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (a : Agent)
    (hP : ∀ (r s : Fin N) (q : Bool), a ≠ prod r s q) (hR : ∀ (r : Fin N), a ≠ ring r) :
    (launch hN w vals).start a = none := by
  simp only [launch]
  cases hp : prodLookup N a with
  | some t => exact (hP t.1 t.2.1 t.2.2 (prodLookup_eq_some hp)).elim
  | none =>
    cases hr : ringLookup N a with
    | some r => exact (hR r (ringLookup_eq_some hr)).elim
    | none => rfl

theorem launch_prog_prod {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (r s : Fin N) (q : Bool) :
    (launch hN w vals).program (prod r s q) = prodProg vals r s q := by
  simp [launch, prodLookup_prod]

theorem launch_prog_ring {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (r : Fin N) :
    (launch hN w vals).program (ring r) = ringProg hN r := by
  simp only [launch, prodLookup_ring, ringLookup_ring]

/-- One-call cleared-flags precondition: every K19 counter, local K19 ready word,
and symmetric ring flag starts at 0 across all `N` ranks and `N` segments. -/
structure ClearedRingFlags (N : Nat) (s : DistState) : Prop where
  cntZero : ∀ r s' : Fin N, s.cell (cntAddr r s') = .of .nat 0
  inFlagZero : ∀ r s' : Fin N, s.cell (inFlagAddr r s') = .of .nat 0
  redFlagZero : ∀ r s' : Fin N, s.cell (redFlagAddr r s') = .of .nat 0

/-- K21 CTA launch registers (`pid = 0`, `num_pid = 1`, `N = 2`) for each of the `N` ring consumers. -/
structure RingK21Env (N : Nat) (s : DistState) : Prop where
  pidZero : ∀ r : Fin N, (s.view (ring r)).pids 0 = 0
  numPidOne : ∀ r : Fin N, (s.view (ring r)).numPids 0 = 1
  nTwo : ∀ r : Fin N, (s.view (ring r)).regs .int [] "N" = some (Tile.scalar (2 : Int))

/-- Every occurrence recorded in any reachable history of `launch hN w vals` has
`occ.owner = a` whenever `occ.program? = some a` (all actors emit only self-owned events). -/
private theorem history_owner_eq_program {N : Nat} {hN : 2 ≤ N} {w vals s sched f}
    (run : Run (launch hN w vals) ((launch hN w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go {c1 c2 cs} (h : (∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a))
      (r : Run (launch hN w vals) c1 cs c2) :
      (∀ occ ∈ c2.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c2.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
    induction r with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      cases st with
      | @segment a0 pc0 seg0 mem0 atPC code owner _ _ =>
        refine ⟨fun occ hm a hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases List.mem_append.mp hm with hm | hm
          · exact h.1 occ hm a hp
          · rw [List.mem_singleton.mp hm] at hp ⊢
            simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; rfl
        · by_cases ha : a' = a0
          · subst ha
            simp only [Function.update_self] at hpc
            simp only [launch] at hpc
            cases hp1 : prodLookup N a' with
            | some t =>
              rw [hp1] at hpc
              have hEq := prodLookup_eq_some hp1; subst hEq
              cases pc0 <;> simp [prodProg, Next.cursor] at hpc
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
            | none =>
              rw [hp1] at hpc
              cases hr1 : ringLookup N a' with
              | some r =>
                rw [hr1] at hpc
                have hEq := ringLookup_eq_some hr1; subst hEq
                cases pc0 with
                | ringWaitIn k1 =>
                  simp [ringProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringPut0 =>
                  simp [ringProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringWaitRed k1 =>
                  simp [ringProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringRunK21 k1 =>
                  simp only [ringProg] at hpc
                  split_ifs at hpc
                  · simp [Next.cursor] at hpc
                    obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                  · simp [Next.cursor] at hpc
                | _ => simp [ringProg, Next.cursor] at hpc
              | none => rw [hr1] at hpc; simp [unusedProg, Next.cursor] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | @fire a0 e0 es0 k0 _ _ atPC _ events =>
        have hself := h.2 a0 e0 es0 k0 atPC
        have hfg : ∀ {a0 m0 es0 m1 vs1}, (∀ x ∈ es0, x.actor = a0) →
            FireGroup (launch hN w vals) a0 m0 es0 m1 vs1 →
            ∀ occ ∈ m1.history, occ ∈ m0.history ∨ (∀ a', occ.program? = some a' → occ.owner = a') := by
          intro a0 m0 es0 m1 vs1 hown fg
          induction fg with
          | nil => intro occ hm; exact Or.inl hm
          | cons _ _ _ _ rest ihf =>
            intro occ hm
            rcases ihf (fun x hx => hown x (List.mem_cons_of_mem _ hx)) occ hm with hmid | hnew
            · rcases List.mem_append.mp hmid with hprev | hsing
              · exact Or.inl hprev
              · rw [List.mem_singleton.mp hsing]
                exact Or.inr (fun a' hp => by
                  simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
                  exact hown _ List.mem_cons_self)
            · exact Or.inr hnew
        refine ⟨fun occ hm a' hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases hfg hself events occ hm with hprev | hnew
          · exact h.1 occ hprev a' hp
          · exact hnew a' hp
        · by_cases ha : a' = a0
          · subst ha; simp [Function.update_self] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | deliver _ _ _ _ _ _ _ =>
        refine ⟨fun occ hm a' hp => ?_, h.2⟩
        rcases List.mem_append.mp hm with hprev | hsing
        · exact h.1 occ hprev a' hp
        · rw [List.mem_singleton.mp hsing] at hp; simp [Occurrence.program?] at hp
  exact go ⟨fun _ hm => by simp [Launch.initial] at hm, fun a e es k hpc => by
    simp only [Launch.initial, Option.map_eq_some_iff] at hpc
    obtain ⟨_, _, hEq⟩ := hpc; cases hEq⟩ run

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- `SoundLaunch` for the symbolic-`N` (`N ≥ 2`) single-node ring launch (zero trust assumptions). -/
theorem sound_launch {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) :
    SoundLaunch (launch hN w vals) := by
  refine {
    localNext := fun a pc _ _ _ _ => by
      simp only [launch]
      cases prodLookup N a with
      | some _ => cases pc <;> rfl
      | none =>
        cases ringLookup N a with
        | some _ => cases pc <;> rfl
        | none => rfl
    footprints := fun a pc => by
      simp only [launch]
      cases hp : prodLookup N a with
      | some t =>
        rcases t with ⟨r, s, q⟩
        cases pc with
        | prodStore => exact prodStoreSeg_footprintSound r s q (vals r s q)
        | _ => exact idleSeg_footprintSound (prod r s q)
      | none =>
        cases hr : ringLookup N a with
        | some r =>
          cases pc with
          | ringRunK21 k => exact K21.segment_footprintSound (ringCta r) _ _ _ 2
          | _ => exact idleSeg_footprintSound (ring r)
        | none => exact idleSeg_footprintSound a
    pidLength := fun a c hstart hcta => by
      simp only [launch] at hstart ⊢
      cases hp : prodLookup N a with
      | some t =>
        have hEq := prodLookup_eq_some hp; subst hEq
        simp only [prod, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
      | none =>
        rw [hp] at hstart
        cases hr : ringLookup N a with
        | some r =>
          have hEq := ringLookup_eq_some hr; subst hEq
          simp only [ring, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
        | none => rw [hr] at hstart; cases hstart
    groups := fun a pc _ h t k hnext => by
      simp only [launch] at hnext
      cases hp : prodLookup N a with
      | some u =>
        rw [hp] at hnext
        have hEq := prodLookup_eq_some hp; subst hEq
        cases pc <;> simp [prodProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
      | none =>
        rw [hp] at hnext
        cases hr : ringLookup N a with
        | some r =>
          rw [hr] at hnext
          have hEq := ringLookup_eq_some hr; subst hEq
          cases pc <;> simp [ringProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
          · split at hnext <;> cases hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
        | none => rw [hr] at hnext; cases pc <;> simp [unusedProg] at hnext
    nestedPath := fun _ _ _ run x hx y hy a hpx hpy => by
      have hown := (history_owner_eq_program run).1
      rw [hown x hx a hpx, hown y hy a hpy]; exact Or.inl (agent_within_self a)
    uniqueThreadPath := fun _ _ _ run x hx y hy c g t hox hoy a b hpx hpy => by
      have hown := (history_owner_eq_program run).1
      have h1 := hown x hx a hpx; have h2 := hown y hy b hpy
      rw [hox] at h1; rw [hoy] at h2; exact h1.symm.trans h2
    rosters := fun s sched f run =>
      Launch.BarrierFree.rosters (l := launch hN w vals) (by
        intro e ⟨a, pc, st, h, t, k, hnext, hmem⟩
        simp only [launch] at hnext
        cases hp : prodLookup N a with
        | some u =>
          rw [hp] at hnext
          cases pc <;> simp [prodProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
            refine ⟨?_, ?_, ?_⟩ <;> simp [prodRmwEmit, Event.bump?, Counter.IsBarrier]
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
            refine ⟨?_, ?_, ?_⟩ <;> simp [prodSetEmit, Event.bump?, Counter.IsBarrier]
        | none =>
          rw [hp] at hnext
          cases hr : ringLookup N a with
          | some r =>
            rw [hr] at hnext
            cases pc <;> simp [ringProg] at hnext
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [waitInEmit, Event.bump?],
                by rintro c _ _ _ h1 hbar; simp only [waitInEmit, Event.wait.injEq] at h1
                   obtain ⟨rfl, _, _, _⟩ := h1; exact hbar.elim,
                by simp [waitInEmit]⟩
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [putEmit, Event.bump?],
                by simp [putEmit],
                by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                   subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                   simp [Counter.IsBarrier]⟩
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [waitRedEmit, Event.bump?],
                by rintro c _ _ _ h1 hbar; simp only [waitRedEmit, Event.wait.injEq] at h1
                   obtain ⟨rfl, _, _, _⟩ := h1; exact hbar.elim,
                by simp [waitRedEmit]⟩
            · split at hnext
              · cases hnext; simp at hmem; subst hmem
                refine ⟨by simp [putEmit, Event.bump?], by simp [putEmit],
                  by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                     subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                     simp [Counter.IsBarrier]⟩
              · cases hnext
          | none => rw [hr] at hnext; cases pc <;> simp [unusedProg] at hnext) s sched f run
  }

#axiomsClean ringOrder_covers
#axiomsClean sound_launch
#print_trust_assumptions sound_launch
end
end VeriTile.Bench.T08.RingHandoffN
