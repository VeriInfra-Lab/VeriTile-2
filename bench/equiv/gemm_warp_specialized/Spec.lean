-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/gemm/example_gemm.py:5-26
-- Licence: MIT
-- Changes: transcribed to Lean (census root 8, as in tests/lean/TileLangPinnedRoots.lean)
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import VeriTile.Dist.MbarrierRingS2
import VeriTile.Equiv.Judgment
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! # V3.5 (`#253`): TileLang Sequential GEMM ≡ Warp-Specialized Barrier-Pipe GEMM — Spec & Signed S2 Link

Shared geometry, TileLang source quotations (census root 8 `example_gemm.py` and census root 9
`example_warp_specialize_gemm_barrierpipe_stage2.py`), memory layout, TileLang `Contract`s
(`T.clear`, `T.copy`, `T.gemm`), mathematical GEMM specification (`matmulSpec`), and the signed
S2 link (`TileLangSync.underReading r`, A19 `Assumption.tilelang_barrier_phase_reading`) for
all `num_stages ≥ 1`, arbitrary CTA grid `(numM, numN)`, arbitrary K-tile count `numK`, and
arbitrary tile dimensions `(BM, BN, BK)`. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRing (uses uses_slot uses_succ uses_mono slot_add_div xor_one_mod_two)
open VeriTile.Dist.MbarrierRingS2
  (root9Program root9Program_accepted root9Program_syncSteps
   opProducerEmptyWait opProducerTmaA opProducerTmaB opProducerFullArrive
   opConsumerFullWait opConsumerEmptyArrive
   root9_wsRole_producer root9_wsRole_consumer)
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel)
open VeriTile.TileLang (Program SyncOp Value)
open VeriTile.TileLang.Expr
open VeriTile.TileLang.Ops

/-! ## 1. Census Root 8 (`example_gemm.py`) & Root 9 (`example_warp_specialize_gemm_barrierpipe_stage2.py`) -/

/-- Census root 8: `examples/gemm/example_gemm.py:5-26`
(`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`, MIT), the sequential
TileLang GEMM reference. -/
def root8Program : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3): {
        T.copy(A[by * block_M, k * block_K], A_shared);
        T.copy(B[k * block_K, bx * block_N], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, C[by * block_M, bx * block_N])
    };
    return C
  }
}

/-- Census root 8 is accepted by the TileLang front end. -/
theorem root8Program_accepted : root8Program.accepted = Bool.true := by decide +kernel

/-- Both census roots (sequential root 8 and warp-specialized root 9) are accepted by the
TileLang front end. -/
theorem both_roots_accepted :
    root8Program.accepted = Bool.true ∧ root9Program.accepted = Bool.true :=
  ⟨root8Program_accepted, root9Program_accepted⟩

/-! ## 2. Parametric Tiled GEMM Configuration -/

/-- Parametric configuration for the tiled sequential and warp-specialized GEMM kernels:
- CTA grid `(numN, numM)` (`bx : Fin numN`, `by : Fin numM`),
- tile shape `(BM, BN, BK)` (`M = numM * BM`, `N = numN * BN`, `K = numK * BK`),
- ring stage count `stages ≥ 1` (`num_stages`),
- TMA transfer byte counts `bytesA, bytesB > 0`,
- canonical S4 cell-write interface `cells`. -/
structure GemmConfig where
  numM : Nat
  numM_pos : 0 < numM
  numN : Nat
  numN_pos : 0 < numN
  numK : Nat
  BM : Nat
  BM_pos : 0 < BM
  BN : Nat
  BN_pos : 0 < BN
  BK : Nat
  BK_pos : 0 < BK
  stages : Nat
  stages_pos : 0 < stages
  bytesA : Nat
  bytesA_pos : 0 < bytesA
  bytesB : Nat
  bytesB_pos : 0 < bytesB
  cells : CellWrites

namespace GemmConfig

variable (cfg : GemmConfig)

/-- Global row dimension `M = numM * BM`. -/
def M : Nat := cfg.numM * cfg.BM

/-- Global column dimension `N = numN * BN`. -/
def N : Nat := cfg.numN * cfg.BN

/-- Global reduction dimension `K = numK * BK`. -/
def K : Nat := cfg.numK * cfg.BK

/-- Ring slot `ko % stages` for K-tile iteration `ko`. -/
def slot (ko : Nat) : Fin cfg.stages := ⟨ko % cfg.stages, Nat.mod_lt _ cfg.stages_pos⟩

/-- Counter weight of one full mbarrier phase under warpgroup-as-one arrival (`1 + bytesA + bytesB`). -/
def fullWeight : Nat := 1 + cfg.bytesA + cfg.bytesB

/-- Counter weight of one empty mbarrier phase under warpgroup-as-one arrival (`1`). -/
def emptyWeight (_ : GemmConfig) : Nat := 1

theorem fullWeight_pos : 0 < cfg.fullWeight := by unfold fullWeight; omega
theorem emptyWeight_pos (cfg : GemmConfig) : 0 < cfg.emptyWeight := by unfold emptyWeight; omega

/-! ### CTA Grid & Agents -/

/-- CTA `(bx, by)` on rank 0, matching `T.Kernel(numN, numM) as (bx, by)`. -/
def cta (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Cta := ⟨0, [bx.val, by_.val]⟩

/-- Single CTA actor for sequential `example_gemm.py`. -/
def seqActor (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Agent := .cta (cfg.cta by_ bx)

/-- Producer warpgroup actor (`T.ws(1)`) for warp-specialized GEMM. -/
def prodActor (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Agent := .group (cfg.cta by_ bx) 1

/-- Consumer warpgroup actor (`T.ws(0)`) for warp-specialized GEMM. -/
def consActor (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Agent := .group (cfg.cta by_ bx) 0

/-- Representative producer thread (`tid = 128`, `wsRole 1 128 = some true`) for S2 barrier ops. -/
def prodWaitThread (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Agent :=
  .thread (cfg.cta by_ bx) 1 128

/-- Representative consumer thread (`tid = 0`, `wsRole 0 0 = some true`) for S2 barrier ops. -/
def consWaitThread (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Agent :=
  .thread (cfg.cta by_ bx) 0 0

theorem cta_injective {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    (h : cfg.cta by₁ bx₁ = cfg.cta by₂ bx₂) : by₁ = by₂ ∧ bx₁ = bx₂ := by
  unfold cta at h
  injection h with _ hp
  injection hp with hx htail
  injection htail with hy _
  exact ⟨Fin.ext hy, Fin.ext hx⟩

theorem prodWaitThread_within (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.prodWaitThread by_ bx).within (cfg.prodActor by_ bx) := ⟨rfl, rfl⟩

theorem consWaitThread_within (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.consWaitThread by_ bx).within (cfg.consActor by_ bx) := ⟨rfl, rfl⟩

theorem prodActor_within (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.prodActor by_ bx).within (cfg.prodActor by_ bx) := ⟨rfl, rfl⟩

theorem consActor_within (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.consActor by_ bx).within (cfg.consActor by_ bx) := ⟨rfl, rfl⟩

theorem prodActor_ne_consActor (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) :
    cfg.prodActor by₁ bx₁ ≠ cfg.consActor by₂ bx₂ := by
  intro h; injection h with _ h1; cases h1

/-- Decode a CTA `(by_, bx)` from a `Cta` struct. -/
def findCta (c : Cta) : Option (Fin cfg.numM × Fin cfg.numN) :=
  if c.rank = 0 then
    match c.pid with
    | [x, y] =>
      if h : y < cfg.numM ∧ x < cfg.numN then some (⟨y, h.1⟩, ⟨x, h.2⟩) else none
    | _ => none
  else none

@[simp] theorem findCta_cta (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    cfg.findCta (cfg.cta by_ bx) = some (by_, bx) := by
  simp [findCta, cta, by_.isLt, bx.isLt]

theorem findCta_eq_some_iff {c : Cta} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} :
    cfg.findCta c = some (by_, bx) ↔ c = cfg.cta by_ bx := by
  constructor
  · intro h
    cases c with
    | mk r pid =>
      unfold findCta at h
      split_ifs at h with h0
      subst h0
      cases pid with
      | nil => simp at h
      | cons x rest =>
        cases rest with
        | nil => simp at h
        | cons y rest2 =>
          cases rest2 with
          | nil =>
            dsimp only at h
            split_ifs at h with hb
            injection h with hpair
            have hy : by_ = ⟨y, hb.1⟩ := (congrArg Prod.fst hpair).symm
            have hx : bx = ⟨x, hb.2⟩ := (congrArg Prod.snd hpair).symm
            subst hy; subst hx; rfl
          | cons _ _ => simp at h
  · rintro rfl; exact cfg.findCta_cta by_ bx

/-! ### Global, Shared, Fragment, and Barrier Regions & Addresses -/

/-- Global address of `A[i, k]`. -/
def aGlobalAddr (i k : Nat) : Addr := ⟨.global 0, "A", i * cfg.K + k⟩

/-- Global address of `B[k, j]`. -/
def bGlobalAddr (k j : Nat) : Addr := ⟨.global 0, "B", k * cfg.N + j⟩

/-- Global address of `C[i, j]`. -/
def cGlobalAddr (i j : Nat) : Addr := ⟨.global 0, "C", i * cfg.N + j⟩

/-- Global tile `A[by*BM : (by+1)*BM, ko*BK : (ko+1)*BK]`. -/
def aTileRegion (by_ : Fin cfg.numM) (ko : Nat) : Region where
  base := ⟨.global 0, "A", (by_.val * cfg.BM) * cfg.K + ko * cfg.BK⟩
  axes := [⟨cfg.BM, cfg.K⟩, ⟨cfg.BK, 1⟩]
  dtype := .fp16

/-- Global tile `B[ko*BK : (ko+1)*BK, bx*BN : (bx+1)*BN]`. -/
def bTileRegion (bx : Fin cfg.numN) (ko : Nat) : Region where
  base := ⟨.global 0, "B", (ko * cfg.BK) * cfg.N + bx.val * cfg.BN⟩
  axes := [⟨cfg.BK, cfg.N⟩, ⟨cfg.BN, 1⟩]
  dtype := .fp16

/-- Global output tile `C[by*BM : (by+1)*BM, bx*BN : (bx+1)*BN]`. -/
def cTileRegion (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Region where
  base := ⟨.global 0, "C", (by_.val * cfg.BM) * cfg.N + bx.val * cfg.BN⟩
  axes := [⟨cfg.BM, cfg.N⟩, ⟨cfg.BN, 1⟩]
  dtype := .fp16

/-- Shared-memory A tile slot `s` of CTA `(by_, bx)`: `A_shared[s, :, :]`. -/
def aSharedRegion (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) : Region where
  base := ⟨.shared (cfg.cta by_ bx), "A_shared", s.val * (cfg.BM * cfg.BK)⟩
  axes := denseAxes [cfg.BM, cfg.BK]
  dtype := .fp16

/-- Shared-memory B tile slot `s` of CTA `(by_, bx)`: `B_shared[s, :, :]`. -/
def bSharedRegion (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) : Region where
  base := ⟨.shared (cfg.cta by_ bx), "B_shared", s.val * (cfg.BK * cfg.BN)⟩
  axes := denseAxes [cfg.BK, cfg.BN]
  dtype := .fp16

/-- Single-stage shared-memory A tile of sequential `example_gemm.py` (slot 0, offset 0). -/
def aSharedSeqRegion (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Region :=
  cfg.aSharedRegion by_ bx ⟨0, cfg.stages_pos⟩

/-- Single-stage shared-memory B tile of sequential `example_gemm.py` (slot 0, offset 0). -/
def bSharedSeqRegion (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Region :=
  cfg.bSharedRegion by_ bx ⟨0, cfg.stages_pos⟩

/-- Fragment accumulator `C_local` of CTA `(by_, bx)`. -/
def cLocalRegion (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Region where
  base := ⟨.fragment (cfg.cta by_ bx), "C_local", 0⟩
  axes := denseAxes [cfg.BM, cfg.BN]
  dtype := .fp32

/-- Full mbarrier word `mbars[s]` of CTA `(by_, bx)`. -/
def fullBar (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) : Addr :=
  ⟨.barrier (cfg.cta by_ bx), "mbars", s.val⟩

/-- Empty mbarrier word `mbars[s + stages]` of CTA `(by_, bx)`. -/
def emptyBar (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) : Addr :=
  ⟨.barrier (cfg.cta by_ bx), "mbars", s.val + cfg.stages⟩

/-! ### 2D Region Indexing, Injectivity & Disjointness Lemmas -/

theorem aTileRegion_addrAt (by_ : Fin cfg.numM) (ko m k : Nat) :
    (cfg.aTileRegion by_ ko).addrAt [m, k] =
      cfg.aGlobalAddr (by_.val * cfg.BM + m) (ko * cfg.BK + k) := by
  simp only [aTileRegion, aGlobalAddr, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero,
    Nat.add_mul]
  congr 1; omega

theorem bTileRegion_addrAt (bx : Fin cfg.numN) (ko k n : Nat) :
    (cfg.bTileRegion bx ko).addrAt [k, n] =
      cfg.bGlobalAddr (ko * cfg.BK + k) (bx.val * cfg.BN + n) := by
  simp only [bTileRegion, bGlobalAddr, Region.addrAt, offsetOf, Nat.add_zero, Nat.add_mul]
  congr 1; omega

theorem cTileRegion_addrAt (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (m n : Nat) :
    (cfg.cTileRegion by_ bx).addrAt [m, n] =
      cfg.cGlobalAddr (by_.val * cfg.BM + m) (bx.val * cfg.BN + n) := by
  simp only [cTileRegion, cGlobalAddr, Region.addrAt, offsetOf, Nat.add_zero, Nat.add_mul]
  congr 1; omega

theorem aSharedRegion_addrAt (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages)
    (m k : Nat) :
    (cfg.aSharedRegion by_ bx s).addrAt [m, k] =
      ⟨.shared (cfg.cta by_ bx), "A_shared", s.val * (cfg.BM * cfg.BK) + (m * cfg.BK + k)⟩ := by
  simp [aSharedRegion, Region.addrAt, denseAxes, offsetOf]

theorem bSharedRegion_addrAt (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages)
    (k n : Nat) :
    (cfg.bSharedRegion by_ bx s).addrAt [k, n] =
      ⟨.shared (cfg.cta by_ bx), "B_shared", s.val * (cfg.BK * cfg.BN) + (k * cfg.BN + n)⟩ := by
  simp [bSharedRegion, Region.addrAt, denseAxes, offsetOf]

theorem cLocalRegion_addrAt (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (m n : Nat) :
    (cfg.cLocalRegion by_ bx).addrAt [m, n] =
      ⟨.fragment (cfg.cta by_ bx), "C_local", m * cfg.BN + n⟩ := by
  simp [cLocalRegion, Region.addrAt, denseAxes, offsetOf]

/-- Every `indices ns` list has no duplicates. -/
theorem indices_nodup : ∀ ns : List Nat, (indices ns).Nodup
  | [] => by simp [indices]
  | n :: ns => by
    unfold indices
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => (indices_nodup ns).map (fun _ _ h => (List.cons.inj h).2), ?_⟩
    exact List.nodup_range.pairwise_of_forall_ne fun i _ j _ hij => by
      intro x hx hy
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
      obtain ⟨_, _, heq⟩ := List.mem_map.1 hy
      exact hij (List.cons.inj heq).1.symm

/-- `squeezeIdx` is a left inverse of `expand` on in-bounds squeezed indices. -/
theorem squeezeIdx_expand {ns js : List Nat} (h : inBounds js (squeeze ns) = Bool.true) :
    squeezeIdx ns (expand ns js) = js := by
  induction ns generalizing js with
  | nil => cases js with
    | nil => rfl
    | cons _ _ => simp [squeeze, inBounds] at h
  | cons n ns ih =>
    by_cases hn : n = 1
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h
      simp [expand, squeezeIdx, hn, ih h]
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h
      cases js with
      | nil => simp [inBounds] at h
      | cons j js =>
        simp only [inBounds, Bool.and_eq_true] at h
        simp [expand, squeezeIdx, hn, ih h.2]

/-- Any 2D region with strides `[stride, 1]` and `cols ≤ stride` has injective `addrAt` on
in-bounds indices. -/
theorem region2D_addrAt_inj {r : Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride)
    {idx₁ idx₂ : List Nat}
    (h1 : inBounds idx₁ r.extents = Bool.true) (h2 : inBounds idx₂ r.extents = Bool.true)
    (heq : r.addrAt idx₁ = r.addrAt idx₂) : idx₁ = idx₂ := by
  have hext : r.extents = [rows, cols] := by simp [Region.extents, hax]
  rw [hext] at h1 h2
  rcases idx₁ with _ | ⟨i₁, _ | ⟨j₁, _ | _⟩⟩ <;> simp [inBounds] at h1
  rcases idx₂ with _ | ⟨i₂, _ | ⟨j₂, _ | _⟩⟩ <;> simp [inBounds] at h2
  have hoff := congrArg Addr.offset heq
  simp only [Region.addrAt, hax, offsetOf, Nat.mul_one, Nat.add_zero] at hoff
  have hlin : i₁ * stride + j₁ = i₂ * stride + j₂ := by omega
  have hi : i₁ = i₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (i₁ + 1) * stride ≤ i₂ * stride := Nat.mul_le_mul_right stride hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (i₂ + 1) * stride ≤ i₁ * stride := Nat.mul_le_mul_right stride hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst hi
  have hj : j₁ = j₂ := by omega
  subst hj; rfl

theorem region2D_addrs_nodup {r : Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    r.addrs.Nodup := by
  unfold Region.addrs
  exact (indices_nodup _).map_on fun x hx y hy hxy =>
    region2D_addrAt_inj hax hcs (mem_indices.1 hx) (mem_indices.1 hy) hxy

theorem region2D_copy_nodup {r : Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    ((copyIndices r).map (fun j => r.addrAt (expand r.extents j))).Nodup := by
  unfold copyIndices
  exact (indices_nodup _).map_on fun x hx y hy hxy => by
    have hx' := mem_indices.1 hx
    have hy' := mem_indices.1 hy
    have hex := region2D_addrAt_inj hax hcs (inBounds_expand hx') (inBounds_expand hy') hxy
    have h1 := squeezeIdx_expand hx'
    have h2 := squeezeIdx_expand hy'
    rw [hex] at h1
    exact h1.symm.trans h2

theorem aSharedRegion_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) :
    (cfg.aSharedRegion by_ bx s).addrs.Nodup :=
  region2D_addrs_nodup (rows := cfg.BM) (cols := cfg.BK) (stride := cfg.BK)
    (by simp [aSharedRegion, denseAxes]) (Nat.le_refl _)

theorem bSharedRegion_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) :
    (cfg.bSharedRegion by_ bx s).addrs.Nodup :=
  region2D_addrs_nodup (rows := cfg.BK) (cols := cfg.BN) (stride := cfg.BN)
    (by simp [bSharedRegion, denseAxes]) (Nat.le_refl _)

theorem cLocalRegion_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.cLocalRegion by_ bx).addrs.Nodup :=
  region2D_addrs_nodup (rows := cfg.BM) (cols := cfg.BN) (stride := cfg.BN)
    (by simp [cLocalRegion, denseAxes]) (Nat.le_refl _)

theorem cTileRegion_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.cTileRegion by_ bx).addrs.Nodup :=
  region2D_addrs_nodup (r := cfg.cTileRegion by_ bx) (rows := cfg.BM) (cols := cfg.BN)
    (stride := cfg.N) rfl (by unfold N; exact Nat.le_mul_of_pos_left cfg.BN cfg.numN_pos)

theorem aSharedRegion_copy_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) :
    ((copyIndices (cfg.aSharedRegion by_ bx s)).map
      (fun j => (cfg.aSharedRegion by_ bx s).addrAt
        (expand (cfg.aSharedRegion by_ bx s).extents j))).Nodup :=
  region2D_copy_nodup (rows := cfg.BM) (cols := cfg.BK) (stride := cfg.BK)
    (by simp [aSharedRegion, denseAxes]) (Nat.le_refl _)

theorem bSharedRegion_copy_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) :
    ((copyIndices (cfg.bSharedRegion by_ bx s)).map
      (fun j => (cfg.bSharedRegion by_ bx s).addrAt
        (expand (cfg.bSharedRegion by_ bx s).extents j))).Nodup :=
  region2D_copy_nodup (rows := cfg.BK) (cols := cfg.BN) (stride := cfg.BN)
    (by simp [bSharedRegion, denseAxes]) (Nat.le_refl _)

theorem cTileRegion_copy_nodup (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    ((copyIndices (cfg.cTileRegion by_ bx)).map
      (fun j => (cfg.cTileRegion by_ bx).addrAt
        (expand (cfg.cTileRegion by_ bx).extents j))).Nodup :=
  region2D_copy_nodup (r := cfg.cTileRegion by_ bx) (rows := cfg.BM) (cols := cfg.BN)
    (stride := cfg.N) rfl (by unfold N; exact Nat.le_mul_of_pos_left cfg.BN cfg.numN_pos)

/-- Membership characterization for `aSharedRegion.addrs`. -/
theorem mem_aSharedRegion_addrs {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {s : Fin cfg.stages}
    {p : Addr} :
    p ∈ (cfg.aSharedRegion by_ bx s).addrs ↔
      ∃ m k, m < cfg.BM ∧ k < cfg.BK ∧ p = (cfg.aSharedRegion by_ bx s).addrAt [m, k] := by
  unfold Region.addrs
  constructor
  · intro h
    obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 h
    have hb := mem_indices.1 hidx
    have hext : (cfg.aSharedRegion by_ bx s).extents = [cfg.BM, cfg.BK] := by
      simp [aSharedRegion, Region.extents, denseAxes]
    rw [hext] at hb
    rcases idx with _ | ⟨m, _ | ⟨k, _ | _⟩⟩ <;> simp [inBounds] at hb
    exact ⟨m, k, hb.1, hb.2, rfl⟩
  · rintro ⟨m, k, hm, hk, rfl⟩
    refine List.mem_map.2 ⟨[m, k], mem_indices.2 ?_, rfl⟩
    simp [aSharedRegion, Region.extents, denseAxes, inBounds, hm, hk]

/-- Membership characterization for `bSharedRegion.addrs`. -/
theorem mem_bSharedRegion_addrs {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {s : Fin cfg.stages}
    {p : Addr} :
    p ∈ (cfg.bSharedRegion by_ bx s).addrs ↔
      ∃ k n, k < cfg.BK ∧ n < cfg.BN ∧ p = (cfg.bSharedRegion by_ bx s).addrAt [k, n] := by
  unfold Region.addrs
  constructor
  · intro h
    obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 h
    have hb := mem_indices.1 hidx
    have hext : (cfg.bSharedRegion by_ bx s).extents = [cfg.BK, cfg.BN] := by
      simp [bSharedRegion, Region.extents, denseAxes]
    rw [hext] at hb
    rcases idx with _ | ⟨k, _ | ⟨n, _ | _⟩⟩ <;> simp [inBounds] at hb
    exact ⟨k, n, hb.1, hb.2, rfl⟩
  · rintro ⟨k, n, hk, hn, rfl⟩
    refine List.mem_map.2 ⟨[k, n], mem_indices.2 ?_, rfl⟩
    simp [bSharedRegion, Region.extents, denseAxes, inBounds, hk, hn]

/-- Membership characterization for `cLocalRegion.addrs`. -/
theorem mem_cLocalRegion_addrs {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {p : Addr} :
    p ∈ (cfg.cLocalRegion by_ bx).addrs ↔
      ∃ m n, m < cfg.BM ∧ n < cfg.BN ∧ p = (cfg.cLocalRegion by_ bx).addrAt [m, n] := by
  unfold Region.addrs
  constructor
  · intro h
    obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 h
    have hb := mem_indices.1 hidx
    have hext : (cfg.cLocalRegion by_ bx).extents = [cfg.BM, cfg.BN] := by
      simp [cLocalRegion, Region.extents, denseAxes]
    rw [hext] at hb
    rcases idx with _ | ⟨m, _ | ⟨n, _ | _⟩⟩ <;> simp [inBounds] at hb
    exact ⟨m, n, hb.1, hb.2, rfl⟩
  · rintro ⟨m, n, hm, hn, rfl⟩
    refine List.mem_map.2 ⟨[m, n], mem_indices.2 ?_, rfl⟩
    simp [cLocalRegion, Region.extents, denseAxes, inBounds, hm, hn]

/-- Membership characterization for `cTileRegion.addrs`. -/
theorem mem_cTileRegion_addrs {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {p : Addr} :
    p ∈ (cfg.cTileRegion by_ bx).addrs ↔
      ∃ m n, m < cfg.BM ∧ n < cfg.BN ∧ p = (cfg.cTileRegion by_ bx).addrAt [m, n] := by
  unfold Region.addrs
  constructor
  · intro h
    obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 h
    have hb := mem_indices.1 hidx
    have hext : (cfg.cTileRegion by_ bx).extents = [cfg.BM, cfg.BN] := by
      simp [cTileRegion, Region.extents]
    rw [hext] at hb
    rcases idx with _ | ⟨m, _ | ⟨n, _ | _⟩⟩ <;> simp [inBounds] at hb
    exact ⟨m, n, hb.1, hb.2, rfl⟩
  · rintro ⟨m, n, hm, hn, rfl⟩
    refine List.mem_map.2 ⟨[m, n], mem_indices.2 ?_, rfl⟩
    simp [cTileRegion, Region.extents, inBounds, hm, hn]

/-- Membership characterization for `aTileRegion.addrs`. -/
theorem mem_aTileRegion_addrs {by_ : Fin cfg.numM} {ko : Nat} {p : Addr} :
    p ∈ (cfg.aTileRegion by_ ko).addrs ↔
      ∃ m k, m < cfg.BM ∧ k < cfg.BK ∧ p = (cfg.aTileRegion by_ ko).addrAt [m, k] := by
  unfold Region.addrs
  constructor
  · intro h
    obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 h
    have hb := mem_indices.1 hidx
    have hext : (cfg.aTileRegion by_ ko).extents = [cfg.BM, cfg.BK] := by
      simp [aTileRegion, Region.extents]
    rw [hext] at hb
    rcases idx with _ | ⟨m, _ | ⟨k, _ | _⟩⟩ <;> simp [inBounds] at hb
    exact ⟨m, k, hb.1, hb.2, rfl⟩
  · rintro ⟨m, k, hm, hk, rfl⟩
    refine List.mem_map.2 ⟨[m, k], mem_indices.2 ?_, rfl⟩
    simp [aTileRegion, Region.extents, inBounds, hm, hk]

/-- Membership characterization for `bTileRegion.addrs`. -/
theorem mem_bTileRegion_addrs {bx : Fin cfg.numN} {ko : Nat} {p : Addr} :
    p ∈ (cfg.bTileRegion bx ko).addrs ↔
      ∃ k n, k < cfg.BK ∧ n < cfg.BN ∧ p = (cfg.bTileRegion bx ko).addrAt [k, n] := by
  unfold Region.addrs
  constructor
  · intro h
    obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 h
    have hb := mem_indices.1 hidx
    have hext : (cfg.bTileRegion bx ko).extents = [cfg.BK, cfg.BN] := by
      simp [bTileRegion, Region.extents]
    rw [hext] at hb
    rcases idx with _ | ⟨k, _ | ⟨n, _ | _⟩⟩ <;> simp [inBounds] at hb
    exact ⟨k, n, hb.1, hb.2, rfl⟩
  · rintro ⟨k, n, hk, hn, rfl⟩
    refine List.mem_map.2 ⟨[k, n], mem_indices.2 ?_, rfl⟩
    simp [bTileRegion, Region.extents, inBounds, hk, hn]

/-- Distinct ring slots of `A_shared` are cell-disjoint. -/
theorem aSharedRegion_disjoint {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    {s₁ s₂ : Fin cfg.stages} {p : Addr}
    (h1 : p ∈ (cfg.aSharedRegion by₁ bx₁ s₁).addrs)
    (h2 : p ∈ (cfg.aSharedRegion by₂ bx₂ s₂).addrs) :
    by₁ = by₂ ∧ bx₁ = bx₂ ∧ s₁ = s₂ := by
  obtain ⟨m₁, k₁, hm₁, hk₁, rfl⟩ := cfg.mem_aSharedRegion_addrs.1 h1
  obtain ⟨m₂, k₂, hm₂, hk₂, heq⟩ := cfg.mem_aSharedRegion_addrs.1 h2
  rw [cfg.aSharedRegion_addrAt, cfg.aSharedRegion_addrAt] at heq
  injection heq with hsp _ hoff
  injection hsp with hcta
  obtain ⟨rfl, rfl⟩ := cfg.cta_injective hcta
  refine ⟨rfl, rfl, ?_⟩
  have hlt1 : m₁ * cfg.BK + k₁ < cfg.BM * cfg.BK := by
    have : (m₁ + 1) * cfg.BK ≤ cfg.BM * cfg.BK := Nat.mul_le_mul_right cfg.BK hm₁
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hlt2 : m₂ * cfg.BK + k₂ < cfg.BM * cfg.BK := by
    have : (m₂ + 1) * cfg.BK ≤ cfg.BM * cfg.BK := Nat.mul_le_mul_right cfg.BK hm₂
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  apply Fin.ext
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have : (s₁.val + 1) * (cfg.BM * cfg.BK) ≤ s₂.val * (cfg.BM * cfg.BK) :=
      Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · have : (s₂.val + 1) * (cfg.BM * cfg.BK) ≤ s₁.val * (cfg.BM * cfg.BK) :=
      Nat.mul_le_mul_right _ hgt
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Distinct ring slots of `B_shared` are cell-disjoint. -/
theorem bSharedRegion_disjoint {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    {s₁ s₂ : Fin cfg.stages} {p : Addr}
    (h1 : p ∈ (cfg.bSharedRegion by₁ bx₁ s₁).addrs)
    (h2 : p ∈ (cfg.bSharedRegion by₂ bx₂ s₂).addrs) :
    by₁ = by₂ ∧ bx₁ = bx₂ ∧ s₁ = s₂ := by
  obtain ⟨k₁, n₁, hk₁, hn₁, rfl⟩ := cfg.mem_bSharedRegion_addrs.1 h1
  obtain ⟨k₂, n₂, hk₂, hn₂, heq⟩ := cfg.mem_bSharedRegion_addrs.1 h2
  rw [cfg.bSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq
  injection heq with hsp _ hoff
  injection hsp with hcta
  obtain ⟨rfl, rfl⟩ := cfg.cta_injective hcta
  refine ⟨rfl, rfl, ?_⟩
  have hlt1 : k₁ * cfg.BN + n₁ < cfg.BK * cfg.BN := by
    have : (k₁ + 1) * cfg.BN ≤ cfg.BK * cfg.BN := Nat.mul_le_mul_right cfg.BN hk₁
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hlt2 : k₂ * cfg.BN + n₂ < cfg.BK * cfg.BN := by
    have : (k₂ + 1) * cfg.BN ≤ cfg.BK * cfg.BN := Nat.mul_le_mul_right cfg.BN hk₂
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  apply Fin.ext
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have : (s₁.val + 1) * (cfg.BK * cfg.BN) ≤ s₂.val * (cfg.BK * cfg.BN) :=
      Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · have : (s₂.val + 1) * (cfg.BK * cfg.BN) ≤ s₁.val * (cfg.BK * cfg.BN) :=
      Nat.mul_le_mul_right _ hgt
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Distinct CTAs' output tiles `C[by*BM.., bx*BN..]` are cell-disjoint. -/
theorem cTileRegion_disjoint {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN} {p : Addr}
    (h1 : p ∈ (cfg.cTileRegion by₁ bx₁).addrs)
    (h2 : p ∈ (cfg.cTileRegion by₂ bx₂).addrs) :
    by₁ = by₂ ∧ bx₁ = bx₂ := by
  obtain ⟨m₁, n₁, hm₁, hn₁, rfl⟩ := cfg.mem_cTileRegion_addrs.1 h1
  obtain ⟨m₂, n₂, hm₂, hn₂, heq⟩ := cfg.mem_cTileRegion_addrs.1 h2
  rw [cfg.cTileRegion_addrAt, cfg.cTileRegion_addrAt] at heq
  injection heq with _ _ hoff
  have hj1 : bx₁.val * cfg.BN + n₁ < cfg.N := by
    unfold N
    have : (bx₁.val + 1) * cfg.BN ≤ cfg.numN * cfg.BN := Nat.mul_le_mul_right cfg.BN bx₁.isLt
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hj2 : bx₂.val * cfg.BN + n₂ < cfg.N := by
    unfold N
    have : (bx₂.val + 1) * cfg.BN ≤ cfg.numN * cfg.BN := Nat.mul_le_mul_right cfg.BN bx₂.isLt
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hrow : by₁.val * cfg.BM + m₁ = by₂.val * cfg.BM + m₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (by₁.val * cfg.BM + m₁ + 1) * cfg.N ≤ (by₂.val * cfg.BM + m₂) * cfg.N :=
        Nat.mul_le_mul_right cfg.N hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (by₂.val * cfg.BM + m₂ + 1) * cfg.N ≤ (by₁.val * cfg.BM + m₁) * cfg.N :=
        Nat.mul_le_mul_right cfg.N hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hcol : bx₁.val * cfg.BN + n₁ = bx₂.val * cfg.BN + n₂ := by
    rw [hrow] at hoff; omega
  have hby : by₁ = by₂ := by
    apply Fin.ext
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (by₁.val + 1) * cfg.BM ≤ by₂.val * cfg.BM := Nat.mul_le_mul_right cfg.BM hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (by₂.val + 1) * cfg.BM ≤ by₁.val * cfg.BM := Nat.mul_le_mul_right cfg.BM hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hbx : bx₁ = bx₂ := by
    apply Fin.ext
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (bx₁.val + 1) * cfg.BN ≤ bx₂.val * cfg.BN := Nat.mul_le_mul_right cfg.BN hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (bx₂.val + 1) * cfg.BN ≤ bx₁.val * cfg.BN := Nat.mul_le_mul_right cfg.BN hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact ⟨hby, hbx⟩

theorem cLocalRegion_disjoint {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN} {p : Addr}
    (h1 : p ∈ (cfg.cLocalRegion by₁ bx₁).addrs)
    (h2 : p ∈ (cfg.cLocalRegion by₂ bx₂).addrs) :
    by₁ = by₂ ∧ bx₁ = bx₂ := by
  have hs1 := space_of_mem_addrs h1
  have hs2 := space_of_mem_addrs h2
  rw [hs1] at hs2
  simp only [cLocalRegion] at hs2
  injection hs2 with hcta
  exact cfg.cta_injective hcta

theorem fullBar_ne_emptyBar (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN)
    (s₁ s₂ : Fin cfg.stages) :
    cfg.fullBar by₁ bx₁ s₁ ≠ cfg.emptyBar by₂ bx₂ s₂ := by
  intro h; injection h with _ _ ho; have := s₁.isLt; omega

theorem fullBar_inj {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    {s₁ s₂ : Fin cfg.stages} (h : cfg.fullBar by₁ bx₁ s₁ = cfg.fullBar by₂ bx₂ s₂) :
    by₁ = by₂ ∧ bx₁ = bx₂ ∧ s₁ = s₂ := by
  injection h with hsp _ ho
  injection hsp with hcta
  obtain ⟨rfl, rfl⟩ := cfg.cta_injective hcta
  exact ⟨rfl, rfl, Fin.ext ho⟩

theorem emptyBar_inj {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    {s₁ s₂ : Fin cfg.stages} (h : cfg.emptyBar by₁ bx₁ s₁ = cfg.emptyBar by₂ bx₂ s₂) :
    by₁ = by₂ ∧ bx₁ = bx₂ ∧ s₁ = s₂ := by
  injection h with hsp _ ho
  injection hsp with hcta
  obtain ⟨rfl, rfl⟩ := cfg.cta_injective hcta
  exact ⟨rfl, rfl, Fin.ext (by omega)⟩

/-! ## 3. TileLang Tile Contracts (`T.clear`, `T.copy`, `T.gemm`) -/

/-- `T.clear(C_local)` contract for CTA `(by_, bx)` run by `agent` (e.g. `seqActor` or `consActor`).
Writes `accumCell .fp32 0 = .of .fp32 (some 0)` into every cell of `C_local`. -/
noncomputable def clearContract (agent : Agent) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    Contract :=
  Contract.update agent (agent.cta? = some (cfg.cta by_ bx)) ∅
    (indices (cfg.cLocalRegion by_ bx).extents) (cfg.cLocalRegion by_ bx).addrAt
    (fun _ _ => accumCell .fp32 0)

theorem clearContract_sound (agent : Agent) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (cfg.clearContract agent by_ bx).Sound := by
  refine Contract.update_sound fun h => ?_
  refine ⟨⟨cfg.cta by_ bx, h⟩, ?_, cfg.cLocalRegion_nodup by_ bx, fun _ _ _ _ _ => rfl⟩
  intro j _
  rw [ViewName.visible_iff_accessible]
  cases agent <;> simp_all [Accessible, Agent.within, Agent.cta?, Region.addrAt, cLocalRegion]

theorem clearContract_run_isSome {agent : Agent} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    (ha : agent.cta? = some (cfg.cta by_ bx)) (σ : DistState) :
    ((cfg.clearContract agent by_ bx).run σ).isSome := by
  simp [clearContract, Contract.run, Contract.update, ha]

theorem clearContract_read {agent : Agent} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {σ σ' : DistState} (h : (cfg.clearContract agent by_ bx).run σ = some σ')
    {m n : Nat} (hm : m < cfg.BM) (hn : n < cfg.BN) :
    σ'.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) = accumCell .fp32 0 := by
  have hj : [m, n] ∈ indices (cfg.cLocalRegion by_ bx).extents := by
    rw [mem_indices]; simp [cLocalRegion, Region.extents, denseAxes, inBounds, hm, hn]
  exact Contract.update_read h (cfg.cLocalRegion_nodup by_ bx) hj

theorem clearContract_writes_subset (agent : Agent) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (σ : DistState) :
    (cfg.clearContract agent by_ bx).writes σ ⊆ (cfg.cLocalRegion by_ bx).cells := by
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  exact mem_cells.2 (List.mem_map.2 ⟨j, hj, rfl⟩)

/-- TileLang `T.gemm(A_shared[s], B_shared[s], C_local)` via `VeriTile.TileLang.Ops.gemmContract`. -/
noncomputable def tileGemmContract (agent : Agent) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (s : Fin cfg.stages) : Contract :=
  gemmContract supportConservative agent
    (cfg.aSharedRegion by_ bx s) (cfg.bSharedRegion by_ bx s) (cfg.cLocalRegion by_ bx)
    [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN] Bool.false Bool.false Bool.false

theorem tileGemmContract_dims (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (s : Fin cfg.stages) :
    gemmDims? (cfg.aSharedRegion by_ bx s) (cfg.bSharedRegion by_ bx s) (cfg.cLocalRegion by_ bx)
      Bool.false Bool.false = some (cfg.BM, cfg.BN, cfg.BK) := by
  simp [gemmDims?, aSharedRegion, bSharedRegion, cLocalRegion, Region.extents, denseAxes]

theorem tileGemmContract_admits {agent : Agent} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    (ha : agent.cta? = some (cfg.cta by_ bx)) (s : Fin cfg.stages) :
    gemmAdmits supportConservative agent
      (cfg.aSharedRegion by_ bx s) (cfg.bSharedRegion by_ bx s) (cfg.cLocalRegion by_ bx)
      [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN] Bool.false Bool.false = Bool.true := by
  unfold gemmAdmits
  have hdim := cfg.tileGemmContract_dims by_ bx s
  have hnd : decide (cfg.cLocalRegion by_ bx).addrs.Nodup = Bool.true :=
    decide_eq_true (cfg.cLocalRegion_nodup by_ bx)
  have hdis : (cfg.cLocalRegion by_ bx).addrs.all (fun p =>
      !(cfg.aSharedRegion by_ bx s).addrs.contains p &&
      !(cfg.bSharedRegion by_ bx s).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    have hspC := space_of_mem_addrs hp
    simp only [cLocalRegion] at hspC
    simp only [Bool.and_eq_true, Bool.not_eq_true']
    constructor
    · by_contra hc
      have hm : p ∈ (cfg.aSharedRegion by_ bx s).addrs := by
        cases h : (cfg.aSharedRegion by_ bx s).addrs.contains p
        · exact absurd h hc
        · exact List.mem_of_elem_eq_true h
      have hspA := space_of_mem_addrs hm; simp [aSharedRegion] at hspA; rw [hspC] at hspA; cases hspA
    · by_contra hc
      have hm : p ∈ (cfg.bSharedRegion by_ bx s).addrs := by
        cases h : (cfg.bSharedRegion by_ bx s).addrs.contains p
        · exact absurd h hc
        · exact List.mem_of_elem_eq_true h
      have hspB := space_of_mem_addrs hm; simp [bSharedRegion] at hspB; rw [hspC] at hspB; cases hspB
  rw [hdim, hdis, hnd]
  simp [supportConservative, tileSpace, sharedSpace, fragmentSpace, ownTile, gemmDTypes,
    aSharedRegion, bSharedRegion, cLocalRegion, Region.isFull, Region.layout, ha]

theorem tileGemmContract_sound (agent : Agent) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (s : Fin cfg.stages) : (cfg.tileGemmContract agent by_ bx s).Sound :=
  gemmContract_sound _ _ _ _ _ _ _ _ _ _ _

/-- TileLang `T.copy(A[by*BM.., ko*BK..], A_shared)` for sequential GEMM (`R = .triv`). -/
noncomputable def copyInAContract (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Contract :=
  copyContract .triv (cfg.seqActor by_ bx) (cfg.aTileRegion by_ ko) (cfg.aSharedSeqRegion by_ bx)

/-- TileLang `T.copy(B[ko*BK.., bx*BN..], B_shared)` for sequential GEMM (`R = .triv`). -/
noncomputable def copyInBContract (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Contract :=
  copyContract .triv (cfg.seqActor by_ bx) (cfg.bTileRegion bx ko) (cfg.bSharedSeqRegion by_ bx)

/-- TileLang `T.copy(C_local, C[by*BM.., bx*BN..])` for both sequential and warp-specialized GEMM. -/
noncomputable def copyOutContract (agent : Agent) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    Contract :=
  copyContract .triv agent (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx)

theorem copyInAContract_admits (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    copyAdmits (cfg.seqActor by_ bx) (cfg.aTileRegion by_ ko) (cfg.aSharedSeqRegion by_ bx) = Bool.true := by
  unfold copyAdmits
  have hdis : (cfg.aTileRegion by_ ko).addrs.all
      (fun p => !(cfg.aSharedSeqRegion by_ bx).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    simp only [Bool.not_eq_true']
    by_contra hc
    have hmem : p ∈ (cfg.aSharedSeqRegion by_ bx).addrs := by
      cases h : (cfg.aSharedSeqRegion by_ bx).addrs.contains p
      · exact absurd h hc
      · exact List.mem_of_elem_eq_true h
    have h1 := space_of_mem_addrs hp
    have h2 := space_of_mem_addrs hmem
    simp [aTileRegion, aSharedSeqRegion, aSharedRegion] at h1 h2
    rw [h1] at h2; cases h2
  have hnd : decide ((copyIndices (cfg.aSharedSeqRegion by_ bx)).map
      (fun j => (cfg.aSharedSeqRegion by_ bx).addrAt
        (expand (cfg.aSharedSeqRegion by_ bx).extents j))).Nodup = Bool.true :=
    decide_eq_true (cfg.aSharedRegion_copy_nodup by_ bx ⟨0, cfg.stages_pos⟩)
  rw [hdis, hnd]
  simp [seqActor, Agent.cta?, copySpace, cta, copyDTypes, castDType, isFragment,
    aTileRegion, aSharedSeqRegion, aSharedRegion, Region.extents, denseAxes]

theorem copyInBContract_admits (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    copyAdmits (cfg.seqActor by_ bx) (cfg.bTileRegion bx ko) (cfg.bSharedSeqRegion by_ bx) = Bool.true := by
  unfold copyAdmits
  have hdis : (cfg.bTileRegion bx ko).addrs.all
      (fun p => !(cfg.bSharedSeqRegion by_ bx).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    simp only [Bool.not_eq_true']
    by_contra hc
    have hmem : p ∈ (cfg.bSharedSeqRegion by_ bx).addrs := by
      cases h : (cfg.bSharedSeqRegion by_ bx).addrs.contains p
      · exact absurd h hc
      · exact List.mem_of_elem_eq_true h
    have h1 := space_of_mem_addrs hp
    have h2 := space_of_mem_addrs hmem
    simp [bTileRegion, bSharedSeqRegion, bSharedRegion] at h1 h2
    rw [h1] at h2; cases h2
  have hnd : decide ((copyIndices (cfg.bSharedSeqRegion by_ bx)).map
      (fun j => (cfg.bSharedSeqRegion by_ bx).addrAt
        (expand (cfg.bSharedSeqRegion by_ bx).extents j))).Nodup = Bool.true :=
    decide_eq_true (cfg.bSharedRegion_copy_nodup by_ bx ⟨0, cfg.stages_pos⟩)
  rw [hdis, hnd]
  simp [seqActor, Agent.cta?, copySpace, cta, copyDTypes, castDType, isFragment,
    bTileRegion, bSharedSeqRegion, bSharedRegion, Region.extents, denseAxes]

theorem copyOutContract_admits {agent : Agent} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    (ha : agent.cta? = some (cfg.cta by_ bx)) :
    copyAdmits agent (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) = Bool.true := by
  unfold copyAdmits
  have hdis : (cfg.cLocalRegion by_ bx).addrs.all
      (fun p => !(cfg.cTileRegion by_ bx).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    simp only [Bool.not_eq_true']
    by_contra hc
    have hmem : p ∈ (cfg.cTileRegion by_ bx).addrs := by
      cases h : (cfg.cTileRegion by_ bx).addrs.contains p
      · exact absurd h hc
      · exact List.mem_of_elem_eq_true h
    have h1 := space_of_mem_addrs hp
    have h2 := space_of_mem_addrs hmem
    simp [cLocalRegion, cTileRegion] at h1 h2
    rw [h1] at h2; cases h2
  have hnd : decide ((copyIndices (cfg.cTileRegion by_ bx)).map
      (fun j => (cfg.cTileRegion by_ bx).addrAt
        (expand (cfg.cTileRegion by_ bx).extents j))).Nodup = Bool.true :=
    decide_eq_true (cfg.cTileRegion_copy_nodup by_ bx)
  rw [hdis, hnd]
  simp [ha, copySpace, cta, copyDTypes, castDType, isFragment,
    cLocalRegion, cTileRegion, Region.extents, denseAxes]

/-! ## 4. Exact Signed S2 Link (`TileLangSync.underReading r` on `root9Program.syncSteps`) -/

/-- `TileLangSync.Args` for `opProducerEmptyWait` with `% 2` parity. -/
def prodEmptyWaitArgs (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.Args where
  issuer := cfg.prodWaitThread by_ bx
  barrier := cfg.emptyBar by_ bx (cfg.slot ko)
  parity := ((ko / cfg.stages) % 2) ^^^ 1
  phases := ko / cfg.stages
  weight := cfg.emptyWeight

/-- `TileLangSync.Args` for `opProducerTmaA` (multi-cell `BM × BK` tile TMA load). -/
def prodTmaAArgs (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.Args where
  issuer := cfg.prodActor by_ bx
  barrier := cfg.fullBar by_ bx (cfg.slot ko)
  bytes := cfg.bytesA
  src := (cfg.aTileRegion by_ ko).addrs
  dst := (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs

/-- `TileLangSync.Args` for `opProducerTmaB` (multi-cell `BK × BN` tile TMA load). -/
def prodTmaBArgs (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.Args where
  issuer := cfg.prodActor by_ bx
  barrier := cfg.fullBar by_ bx (cfg.slot ko)
  bytes := cfg.bytesB
  src := (cfg.bTileRegion bx ko).addrs
  dst := (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs

/-- `TileLangSync.Args` for `opProducerFullArrive`. -/
def prodFullArriveArgs (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.Args where
  issuer := cfg.prodWaitThread by_ bx
  barrier := cfg.fullBar by_ bx (cfg.slot ko)

/-- `TileLangSync.Args` for `opConsumerFullWait` with `% 2` parity. -/
def consFullWaitArgs (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.Args where
  issuer := cfg.consWaitThread by_ bx
  barrier := cfg.fullBar by_ bx (cfg.slot ko)
  parity := (ko / cfg.stages) % 2
  phases := ko / cfg.stages + 1
  weight := cfg.fullWeight

/-- `TileLangSync.Args` for `opConsumerEmptyArrive`. -/
def consEmptyArriveArgs (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.Args where
  issuer := cfg.consWaitThread by_ bx
  barrier := cfg.emptyBar by_ bx (cfg.slot ko)

/-- Expected S2 event for producer empty wait. -/
def prodEmptyWaitEvent (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Event :=
  .wait (.word (cfg.emptyBar by_ bx (cfg.slot ko))) .ge ((ko / cfg.stages) * cfg.emptyWeight)
    (.atomic .cta .acquire)

/-- Expected S2 multi-cell TMA A transfer. -/
def tmaATransfer (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Transfer :=
  ⟨(cfg.aTileRegion by_ ko).addrs, (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs, Bool.true,
    some ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩⟩

/-- Expected S2 multi-cell TMA B transfer. -/
def tmaBTransfer (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Transfer :=
  ⟨(cfg.bTileRegion bx ko).addrs, (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs, Bool.true,
    some ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩⟩

/-- Expected S2 event for producer full arrive. -/
def prodFullArriveEvent (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Event :=
  .bump ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, 1, .atomic .cta .release⟩

/-- Expected S2 event for consumer full wait. -/
def consFullWaitEvent (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Event :=
  .wait (.word (cfg.fullBar by_ bx (cfg.slot ko))) .ge ((ko / cfg.stages + 1) * cfg.fullWeight)
    (.atomic .cta .acquire)

/-- Expected S2 event for consumer empty arrive. -/
def consEmptyArriveEvent (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Event :=
  .bump ⟨.word (cfg.emptyBar by_ bx (cfg.slot ko)), .add, 1, .atomic .cta .release⟩

theorem prodEmptyWait_parity_ok (ko : Nat) :
    ((ko / cfg.stages) % 2) ^^^ 1 = (ko / cfg.stages + 1) % 2 := by
  rcases Nat.mod_two_eq_zero_or_one (ko / cfg.stages) with h | h
  · rw [h, (by omega : (ko / cfg.stages + 1) % 2 = 1)]; decide
  · rw [h, (by omega : (ko / cfg.stages + 1) % 2 = 0)]; decide

theorem consFullWait_parity_ok (ko : Nat) :
    (ko / cfg.stages) % 2 = (ko / cfg.stages + 1 + 1) % 2 := by omega

theorem prodEmptyWait_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs by_ bx ko) =
      some (.events [cfg.prodEmptyWaitEvent by_ bx ko]) :=
  TileLangSync.mbarrierWaitParity_eq r _ _ _ rfl rfl cfg.emptyWeight_pos
    (cfg.prodEmptyWait_parity_ok ko)

theorem prodTmaA_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs by_ bx ko) =
      some (.transfer ⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, Bool.false⟩) :=
  TileLangSync.tmaCopy_eq r _ _ _ _ rfl rfl
    (by simp [prodTmaAArgs, Region.addrs, aTileRegion, aSharedRegion, Region.extents, denseAxes])
    cfg.bytesA_pos
    (by
      rw [List.all_eq_true]
      intro p hp
      have hsp := space_of_mem_addrs hp
      simp [aSharedRegion] at hsp
      simp [hsp])

theorem prodTmaB_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs by_ bx ko) =
      some (.transfer ⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, Bool.false⟩) :=
  TileLangSync.tmaCopy_eq r _ _ _ _ rfl rfl
    (by simp [prodTmaBArgs, Region.addrs, bTileRegion, bSharedRegion, Region.extents, denseAxes])
    cfg.bytesB_pos
    (by
      rw [List.all_eq_true]
      intro p hp
      have hsp := space_of_mem_addrs hp
      simp [bSharedRegion] at hsp
      simp [hsp])

theorem prodFullArrive_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs by_ bx ko) =
      some (.events [cfg.prodFullArriveEvent by_ bx ko]) := by
  simp [TileLangSync.underReading, opProducerFullArrive, prodFullArriveArgs, prodWaitThread,
    fullBar, prodFullArriveEvent]

theorem consFullWait_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs by_ bx ko) =
      some (.events [cfg.consFullWaitEvent by_ bx ko]) :=
  TileLangSync.mbarrierWaitParity_eq r _ _ _ rfl rfl cfg.fullWeight_pos
    (cfg.consFullWait_parity_ok ko)

theorem consEmptyArrive_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs by_ bx ko) =
      some (.events [cfg.consEmptyArriveEvent by_ bx ko]) := by
  simp [TileLangSync.underReading, opConsumerEmptyArrive, consEmptyArriveArgs, consWaitThread,
    emptyBar, consEmptyArriveEvent]

/-- Producer empty-barrier wait emission, constructed directly from signed `underReading r`. -/
def prodEmptyWaitEmission (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Emission :=
  ⟨cfg.prodWaitThread by_ bx,
    MbarrierRingS2.RingConfig.eventOfInstance
      (TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs by_ bx ko)),
    .noValue⟩

/-- Producer TMA A load emission, constructed directly from signed `underReading r`. -/
def prodTmaAEmission (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Emission :=
  ⟨cfg.prodActor by_ bx,
    MbarrierRingS2.RingConfig.eventOfInstance
      (TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs by_ bx ko)),
    .noValue⟩

/-- Producer TMA B load emission, constructed directly from signed `underReading r`. -/
def prodTmaBEmission (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Emission :=
  ⟨cfg.prodActor by_ bx,
    MbarrierRingS2.RingConfig.eventOfInstance
      (TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs by_ bx ko)),
    .noValue⟩

/-- Producer full-barrier arrive emission, constructed directly from signed `underReading r`. -/
def prodFullArriveEmission (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Emission :=
  ⟨cfg.prodWaitThread by_ bx,
    MbarrierRingS2.RingConfig.eventOfInstance
      (TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs by_ bx ko)),
    .noValue⟩

/-- Consumer full-barrier wait emission, constructed directly from signed `underReading r`. -/
def consFullWaitEmission (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Emission :=
  ⟨cfg.consWaitThread by_ bx,
    MbarrierRingS2.RingConfig.eventOfInstance
      (TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs by_ bx ko)),
    .noValue⟩

/-- Consumer empty-barrier arrive emission, constructed directly from signed `underReading r`. -/
def consEmptyArriveEmission (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) : Emission :=
  ⟨cfg.consWaitThread by_ bx,
    MbarrierRingS2.RingConfig.eventOfInstance
      (TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs by_ bx ko)),
    .noValue⟩

@[simp] theorem prodEmptyWaitEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    (cfg.prodEmptyWaitEmission r by_ bx ko).event = cfg.prodEmptyWaitEvent by_ bx ko := by
  simp [prodEmptyWaitEmission, cfg.prodEmptyWait_underReading r by_ bx ko,
    MbarrierRingS2.RingConfig.eventOfInstance]

@[simp] theorem prodTmaAEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    (cfg.prodTmaAEmission r by_ bx ko).event = .initiate (cfg.tmaATransfer by_ bx ko) := by
  simp [prodTmaAEmission, cfg.prodTmaA_underReading r by_ bx ko,
    MbarrierRingS2.RingConfig.eventOfInstance]

@[simp] theorem prodTmaBEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    (cfg.prodTmaBEmission r by_ bx ko).event = .initiate (cfg.tmaBTransfer by_ bx ko) := by
  simp [prodTmaBEmission, cfg.prodTmaB_underReading r by_ bx ko,
    MbarrierRingS2.RingConfig.eventOfInstance]

@[simp] theorem prodFullArriveEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    (cfg.prodFullArriveEmission r by_ bx ko).event = cfg.prodFullArriveEvent by_ bx ko := by
  simp [prodFullArriveEmission, cfg.prodFullArrive_underReading r by_ bx ko,
    MbarrierRingS2.RingConfig.eventOfInstance]

@[simp] theorem consFullWaitEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    (cfg.consFullWaitEmission r by_ bx ko).event = cfg.consFullWaitEvent by_ bx ko := by
  simp [consFullWaitEmission, cfg.consFullWait_underReading r by_ bx ko,
    MbarrierRingS2.RingConfig.eventOfInstance]

@[simp] theorem consEmptyArriveEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    (cfg.consEmptyArriveEmission r by_ bx ko).event = cfg.consEmptyArriveEvent by_ bx ko := by
  simp [consEmptyArriveEmission, cfg.consEmptyArrive_underReading r by_ bx ko,
    MbarrierRingS2.RingConfig.eventOfInstance]

/-- Every synchronization emission and multi-cell TMA transfer of the warp-specialized GEMM
launch is literally the image of the corresponding `SyncOp` of `root9Program.syncSteps` under
signed `TileLangSync.underReading r` (`A19`). -/
theorem ws_s2_events_from_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    root9Program.syncSteps = .ok [
      (some (.integer 1), opProducerEmptyWait),
      (some (.integer 1), opProducerTmaA),
      (some (.integer 1), opProducerTmaB),
      (some (.integer 1), opProducerFullArrive),
      (some (.integer 0), opConsumerFullWait),
      (some (.integer 0), opConsumerEmptyArrive)
    ] ∧
    TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs by_ bx ko) =
      some (.events [(cfg.prodEmptyWaitEmission r by_ bx ko).event]) ∧
    TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs by_ bx ko) =
      some (.transfer ⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, Bool.false⟩) ∧
    (cfg.prodTmaAEmission r by_ bx ko).event = .initiate (cfg.tmaATransfer by_ bx ko) ∧
    TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs by_ bx ko) =
      some (.transfer ⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, Bool.false⟩) ∧
    (cfg.prodTmaBEmission r by_ bx ko).event = .initiate (cfg.tmaBTransfer by_ bx ko) ∧
    TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs by_ bx ko) =
      some (.events [(cfg.prodFullArriveEmission r by_ bx ko).event]) ∧
    TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs by_ bx ko) =
      some (.events [(cfg.consFullWaitEmission r by_ bx ko).event]) ∧
    TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs by_ bx ko) =
      some (.events [(cfg.consEmptyArriveEmission r by_ bx ko).event]) := by
  refine ⟨root9Program_syncSteps, ?_, cfg.prodTmaA_underReading r by_ bx ko,
    cfg.prodTmaAEmission_event r by_ bx ko, cfg.prodTmaB_underReading r by_ bx ko,
    cfg.prodTmaBEmission_event r by_ bx ko, ?_, ?_, ?_⟩
  · rw [cfg.prodEmptyWaitEmission_event]; exact cfg.prodEmptyWait_underReading r by_ bx ko
  · rw [cfg.prodFullArriveEmission_event]; exact cfg.prodFullArrive_underReading r by_ bx ko
  · rw [cfg.consFullWaitEmission_event]; exact cfg.consFullWait_underReading r by_ bx ko
  · rw [cfg.consEmptyArriveEmission_event]; exact cfg.consEmptyArrive_underReading r by_ bx ko

/-! ## 5. Mathematical GEMM Specification, Initial State, Frame & Observers -/

/-- Full mathematical matrix product `(A @ B)[i, j] = ∑ k < K, A[i, k] * B[k, j]`. -/
noncomputable def matmulSpec (A : Nat → Nat → ℝ) (B : Nat → Nat → ℝ) (i j : Nat) : ℝ :=
  ∑ k ∈ Finset.range cfg.K, A i k * B k j

/-- One K-tile inner product `∑ k < BK, A[by*BM+m, ko*BK+k] * B[ko*BK+k, bx*BN+n]`. -/
noncomputable def tileDot (A B : Nat → Nat → ℝ) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko m n : Nat) : ℝ :=
  ∑ k ∈ Finset.range cfg.BK,
    A (by_.val * cfg.BM + m) (ko * cfg.BK + k) * B (ko * cfg.BK + k) (bx.val * cfg.BN + n)

/-- Partial tiled sum over the first `kTiles` K-tiles. -/
noncomputable def partialTileSum (A B : Nat → Nat → ℝ) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (m n kTiles : Nat) : ℝ :=
  ∑ ko ∈ Finset.range kTiles, cfg.tileDot A B by_ bx ko m n

theorem partialTileSum_zero (A B : Nat → Nat → ℝ) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (m n : Nat) : cfg.partialTileSum A B by_ bx m n 0 = 0 := by
  simp [partialTileSum]

theorem partialTileSum_succ (A B : Nat → Nat → ℝ) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (m n kTiles : Nat) :
    cfg.partialTileSum A B by_ bx m n (kTiles + 1) =
      cfg.partialTileSum A B by_ bx m n kTiles + cfg.tileDot A B by_ bx kTiles m n := by
  simp [partialTileSum, Finset.sum_range_succ]

/-- Helper: `∑ ko < t, ∑ k < BK, f (ko * BK + k) = ∑ idx < t * BK, f idx`. -/
theorem sum_range_mul (t BK : Nat) (f : Nat → ℝ) :
    ∑ ko ∈ Finset.range t, ∑ k ∈ Finset.range BK, f (ko * BK + k) =
      ∑ idx ∈ Finset.range (t * BK), f idx := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [Finset.sum_range_succ, ih, Nat.succ_mul, Finset.sum_range_add]

theorem partialTileSum_numK_eq_matmulSpec (A B : Nat → Nat → ℝ)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (m n : Nat) :
    cfg.partialTileSum A B by_ bx m n cfg.numK =
      cfg.matmulSpec A B (by_.val * cfg.BM + m) (bx.val * cfg.BN + n) := by
  unfold partialTileSum tileDot matmulSpec K
  exact sum_range_mul cfg.numK cfg.BK
    (fun idx => A (by_.val * cfg.BM + m) idx * B idx (bx.val * cfg.BN + n))

/-- Bridge between `VeriTile.TileLang.Ops.gemmDot` (List sum over `WithBot ℝ`) and `tileDot`. -/
theorem list_sum_withBot_some (l : List ℝ) :
    (l.map WithBot.some).sum = WithBot.some l.sum := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rfl

theorem list_sum_range_eq_finset_sum (n : Nat) (f : Nat → ℝ) :
    ((List.range n).map f).sum = ∑ k ∈ Finset.range n, f k := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
      ih, Finset.sum_range_succ]

theorem gemmDot_eq_tileDot (A B : Nat → Nat → ℝ) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (s : Fin cfg.stages) (ko m n : Nat) (σ : DistState)
    (hA : ∀ k < cfg.BK, σ.cell ((cfg.aSharedRegion by_ bx s).addrAt [m, k]) =
      .of .fp16 (some (A (by_.val * cfg.BM + m) (ko * cfg.BK + k))))
    (hB : ∀ k < cfg.BK, σ.cell ((cfg.bSharedRegion by_ bx s).addrAt [k, n]) =
      .of .fp16 (some (B (ko * cfg.BK + k) (bx.val * cfg.BN + n)))) :
    gemmDot (cfg.aSharedRegion by_ bx s) (cfg.bSharedRegion by_ bx s) Bool.false Bool.false cfg.BK m n σ =
      WithBot.some (cfg.tileDot A B by_ bx ko m n) := by
  unfold gemmDot
  have hmap :
      (List.range cfg.BK).map (fun k =>
        wmul (realValue (σ.cell (gemmA (cfg.aSharedRegion by_ bx s) Bool.false m k)))
             (realValue (σ.cell (gemmB (cfg.bSharedRegion by_ bx s) Bool.false k n)))) =
      ((List.range cfg.BK).map (fun k =>
        A (by_.val * cfg.BM + m) (ko * cfg.BK + k) *
        B (ko * cfg.BK + k) (bx.val * cfg.BN + n))).map WithBot.some := by
    rw [List.map_map]
    refine List.map_congr_left fun k hk => ?_
    have hlt : k < cfg.BK := List.mem_range.1 hk
    simp only [Function.comp_def, gemmA, gemmB, Bool.false_eq_true, ↓reduceIte,
      hA k hlt, hB k hlt, realValue, wmul, MemCell.of, Option.map₂]
    rfl
  rw [hmap, list_sum_withBot_some, list_sum_range_eq_finset_sum]
  rfl

/-- Admissible initial distributed state for GEMM equivalence:
1. All per-CTA mbarrier words start at `.of .nat 0` (fresh barriers).
2. All global `A` cells `[0..M) × [0..K)` hold `.of .fp16 (some (A i k))`.
3. All global `B` cells `[0..K) × [0..N)` hold `.of .fp16 (some (B k j))`. -/
structure ValidGemmInit (A B : Nat → Nat → ℝ) (init : DistState) : Prop where
  fullZero : ∀ by_ bx s, init.cell (cfg.fullBar by_ bx s) = .of .nat 0
  emptyZero : ∀ by_ bx s, init.cell (cfg.emptyBar by_ bx s) = .of .nat 0
  aInit : ∀ i < cfg.M, ∀ k < cfg.K, init.cell (cfg.aGlobalAddr i k) = .of .fp16 (some (A i k))
  bInit : ∀ k < cfg.K, ∀ j < cfg.N, init.cell (cfg.bGlobalAddr k j) = .of .fp16 (some (B k j))

/-- Cells written by either the sequential or warp-specialized GEMM launch:
each CTA's `A_shared`, `B_shared`, `C_local`, `mbars`, and its global output tile of `C`. -/
def WrittenByGemm (p : Addr) : Prop :=
  (∃ by_ bx s, p ∈ (cfg.aSharedRegion by_ bx s).addrs) ∨
  (∃ by_ bx s, p ∈ (cfg.bSharedRegion by_ bx s).addrs) ∨
  (∃ by_ bx, p ∈ (cfg.cLocalRegion by_ bx).addrs) ∨
  (∃ by_ bx s, p = cfg.fullBar by_ bx s ∨ p = cfg.emptyBar by_ bx s) ∨
  (∃ by_ bx, p ∈ (cfg.cTileRegion by_ bx).addrs)

theorem aGlobalAddr_not_written (i k : Nat) : ¬ cfg.WrittenByGemm (cfg.aGlobalAddr i k) := by
  rintro (⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, h | h⟩ | ⟨_, _, h⟩)
  · have := space_of_mem_addrs h; simp [aGlobalAddr, aSharedRegion] at this
  · have := space_of_mem_addrs h; simp [aGlobalAddr, bSharedRegion] at this
  · have := space_of_mem_addrs h; simp [aGlobalAddr, cLocalRegion] at this
  · cases h
  · cases h
  · obtain ⟨m, n, _, _, heq⟩ := cfg.mem_cTileRegion_addrs.1 h
    rw [cfg.cTileRegion_addrAt] at heq
    have hr := congrArg Addr.region heq
    simp [aGlobalAddr, cGlobalAddr] at hr

theorem bGlobalAddr_not_written (k j : Nat) : ¬ cfg.WrittenByGemm (cfg.bGlobalAddr k j) := by
  rintro (⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, h | h⟩ | ⟨_, _, h⟩)
  · have := space_of_mem_addrs h; simp [bGlobalAddr, aSharedRegion] at this
  · have := space_of_mem_addrs h; simp [bGlobalAddr, bSharedRegion] at this
  · have := space_of_mem_addrs h; simp [bGlobalAddr, cLocalRegion] at this
  · cases h
  · cases h
  · obtain ⟨m, n, _, _, heq⟩ := cfg.mem_cTileRegion_addrs.1 h
    rw [cfg.cTileRegion_addrAt] at heq
    have hr := congrArg Addr.region heq
    simp [bGlobalAddr, cGlobalAddr] at hr

/-- Canonical output-matrix observer reading every `(i, j) ∈ [0..M) × [0..N)` cell of `C`. -/
def observeC (m : Addr → MemCell) (i : Fin cfg.M) (j : Fin cfg.N) : MemCell :=
  m (cfg.cGlobalAddr i.val j.val)

/-- Every global output index `(i, j) ∈ [0..M) × [0..N)` decomposes uniquely into CTA `(by_, bx)`
and local offset `(m, n) ∈ [0..BM) × [0..BN)`. -/
theorem decompose_output_idx (i : Fin cfg.M) (j : Fin cfg.N) :
    ∃ (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (m n : Nat),
      m < cfg.BM ∧ n < cfg.BN ∧
      by_.val * cfg.BM + m = i.val ∧ bx.val * cfg.BN + n = j.val := by
  have hi := i.isLt
  have hj := j.isLt
  unfold M at hi
  unfold N at hj
  refine ⟨⟨i.val / cfg.BM, (Nat.div_lt_iff_lt_mul cfg.BM_pos).2 hi⟩,
          ⟨j.val / cfg.BN, (Nat.div_lt_iff_lt_mul cfg.BN_pos).2 hj⟩,
          i.val % cfg.BM, j.val % cfg.BN,
          Nat.mod_lt _ cfg.BM_pos, Nat.mod_lt _ cfg.BN_pos, ?_, ?_⟩
  · have := Nat.div_add_mod i.val cfg.BM; rw [Nat.mul_comm] at this; exact this
  · have := Nat.div_add_mod j.val cfg.BN; rw [Nat.mul_comm] at this; exact this

end GemmConfig
end VeriTile.Bench.Equiv.GemmWarpSpecialized
