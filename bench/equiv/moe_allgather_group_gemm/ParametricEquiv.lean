import VeriTile.Equiv.Judgment
import VeriTile.Equiv.CrossFrontendSegments
import bench.tilelang.moe.allgather_group_gemm_proof.Parametric
import bench.dist.moe.allgather_group_gemm.Proofs.Launch
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Symbolic Triton-distributed D6 ≡ TileScale D6 Cross-Frontend Equivalence (Part of #2601)

Signed FrozenStatements data rows 453–462 (#2601, owner list 78 item 5b, 2026-12-24) are the ten declarations
whose docstrings say "Signed"; every other declaration here is UNSIGNED.
This file adds new symbolic equivalence theorems only; no existing signed or
frozen declaration in `Equiv.lean`, `Correct.lean`, `Kernels.lean`, or
`bench/dist/moe/allgather_group_gemm/` is modified.

## What is proved
For **arbitrary** rank count `W` (`0 < W`, instantiated at both `W = 2` and `W = 3`),
arbitrary `rows`, `K`, `N`, `E`, `topk`, `bk`, arbitrary valid routing `expertOf`,
arbitrary rank `r : Fin W`, arbitrary `CellWrites`, and arbitrary shared initial state `init`
satisfying D6 consumer's premises (`HostLaunch`, `LaunchBuffers`, `hgrid`, `hntp`,
`RoutingTables`, `Gathered`, and registered A20 `d6_fixed_allgather_gathered`), TileScale's
`FreshFlags`, and weight agreement between D6's `"b"` and TileScale's `"W"`:
1. `parametric_rank_cell_equiv`: every complete run of signed Triton-distributed D6
   `Consumer.consumerLaunch` on rank `r` and every complete run of symbolic TileScale
   `Parametric.parametricLaunch` across all `W` ranks agree cell-for-cell (`MemCell` equality)
   on every output cell `⟨.global r.val, "Y", t.val * N + n.val⟩`, and both equal
   `MemCell.of .fp16 (some (MoeAGGroupGemm.expected ...))`.
2. `parametric_rank_distEquiv`: signed V0.1 `DistEquiv` on rank `r`'s full `(Fin M × Fin N)`
   `"Y"` output tensor (and on `rankOutputAddrs p r`).
3. `parametric_rank_crossFrontendEquiv`: V2.2 `DistCrossFrontendEquiv` between
   `tritonDistD6Projection` and `tileScaleD6Projection` on `rankOutputAddrs p r`.
4. `parametric_droppedWait_not_equiv`: single-change negative control showing that dropping
   peer waits (`dropWait := true`) refutes both `DistEquiv` and `DistCrossFrontendEquiv` on
   the 2-rank witness.
5. `equiv_witness_2rank` (`W = 2, rows = 1, K = 2, N = 1, E = 2`, recovering `#288`/`#289`)
   and `equiv_witness_3rank` (`W = 3, rows = 1, K = 2, N = 2, E = 3`, multi-rank &
   multi-column): concrete non-vacuity instantiations discharging EVERY premise other than A20.

## Fixed in this model / scope disclosure
- **No proved link to pinned TileScale source / `#1606`:** `parametricLaunch` is a
  hand-written S4 transcription; no automated TileScale-to-S4 lowering theorem links it to
  `allgather_group_gemm.py`.
- **Adequacy boundary (matching `VeriTile.Equiv.CrossFrontend`):**
  `tritonDistD6Frontend` / `tritonDistD6Projection` and `tileScaleD6Frontend` /
  `tileScaleD6Projection` define their source semantics by their respective S4 launches
  (adequacy by construction), comparing the two S4 distributed launches on rank `r`'s
  declared physical `"Y"` output addresses.
- **Trust assumptions:** `#print_trust_assumptions` explicitly reports ONLY the registered
  §7 A20 premise `d6_fixed_allgather_gathered (semantic source)` inherited from signed
  `Consumer.consumer_launch`. The TileScale side carries zero trust assumptions (`none`).
- **D6 consumer boundary:** signed `Consumer.consumer_launch` launches one rank `r` at a time
  starting from a pre-gathered input buffer `"a"` (`Gathered` + A20), whereas TileScale
  `parametricLaunch` executes all `W` ranks concurrently (gather + release/acquire + grouped
  GEMM). Equivalence therefore compares final `"Y"` outputs on each rank `r : Fin W`, not
  synchronization traces.
- **Carrier change (`int32` → exact real in `.fp16` cells):** the TileScale source uses `int32`
  tensors (`Kernels.lean` uses `.nat` cells), whereas `Parametric.lean` stores
  `MemCell.of .fp16 (some x)` with exact `ℝ` sums so that cross-frontend equivalence with
  `MoeAGGroupGemm.expected` type-checks (`int32` overflow and wrap are not modelled on the
  TileScale side, and hardware FP16 rounding waits for upstream only on the Triton-distributed
  side). -/

namespace VeriTile.Bench.TileScale.GroupGemm.ParametricEquiv

open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm
open VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.TileScale.GroupGemm.Parametric

noncomputable section

/-! ## 1. Rank-`r` observable output addresses and projections -/

/-- Explicit list of all `p.M * p.N` contiguous physical `"Y"` output addresses on rank `r`. -/
def rankOutputAddrs (p : Params) (r : Fin p.W) : List Addr :=
  (List.finRange p.M).flatMap fun t =>
    (List.finRange p.N).map fun n =>
      yAddr r.val (t.val * p.N + n.val)

/-- Observe rank `r`'s full `(Fin p.M × Fin p.N)` output table in `"Y"`. -/
def observeRankOutput (p : Params) (r : Fin p.W) (mem : Addr → MemCell) :
    Fin p.M → Fin p.N → MemCell :=
  fun t n => mem (yAddr r.val (t.val * p.N + n.val))

/-- Observe rank `r`'s output address list `rankOutputAddrs p r` (for `DistCrossFrontendEquiv`). -/
def observeRankOutputList (p : Params) (r : Fin p.W) (mem : Addr → MemCell) :
    Fin (rankOutputAddrs p r).length → MemCell :=
  fun i => mem ((rankOutputAddrs p r).get i)

theorem mem_rankOutputAddrs_iff {p : Params} {r : Fin p.W} {q : Addr} :
    q ∈ rankOutputAddrs p r ↔ ∃ (t : Fin p.M) (n : Fin p.N), q = yAddr r.val (t.val * p.N + n.val) := by
  simp only [rankOutputAddrs, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨t, n, rfl⟩; exact ⟨t, n, rfl⟩
  · rintro ⟨t, n, rfl⟩; exact ⟨t, n, rfl⟩

/-! ## 2. Packaged D6 consumer launch parameters and V2.2 frontend projections -/

/-- Parameters specifying one signed Triton-distributed D6 consumer launch on rank `r` with
contiguous output `"Y"` (`scm = p.N`, `scn = 1`). -/
structure TritonD6Spec where
  p : Params
  bk : Nat
  posBk : 0 < bk
  r : Fin p.W
  a : RegionName
  b : RegionName
  sorted : RegionName
  experts : RegionName
  tiled : RegionName
  ntiles : RegionName
  BM : Nat
  BN : Nat
  G : Nat
  sam : Nat
  sak : Nat
  sbe : Nat
  sbk : Nat
  sbn : Nat
  nbm : Nat
  symm : RegionName → Bool
  reach : ShmemReach
  w : CellWrites

/-- The signed Triton-distributed D6 consumer launch for `spec`. -/
def TritonD6Spec.toLaunch (spec : TritonD6Spec) : Launch Unit :=
  consumerLaunch spec.a spec.b "Y" spec.sorted spec.experts spec.tiled spec.ntiles
    spec.BM spec.BN spec.bk spec.G spec.p.topk spec.p.M spec.p.N spec.p.K
    spec.sam spec.sak spec.sbe spec.sbk spec.sbn spec.p.N 1
    spec.r.val (spec.nbm * ((spec.p.N + spec.BN - 1) / spec.BN))
    spec.symm spec.reach spec.w

/-- Parameters specifying one symbolic TileScale D6 launch observed on rank `r`. -/
structure TileScaleD6Spec where
  p : Params
  r : Fin p.W
  cfg : LaunchCfg
  w : CellWrites

/-- The symbolic TileScale D6 launch for `spec`. -/
def TileScaleD6Spec.toLaunch (spec : TileScaleD6Spec) : Launch PC :=
  parametricLaunch spec.p spec.cfg spec.w

/-- V2.2 distributed frontend semantics for signed Triton-distributed D6 consumer (adequacy by
construction: complete final physical memories of `spec.toLaunch`). -/
def tritonDistD6Frontend : DistFrontendSemantics TritonD6Spec where
  outputs spec := rankOutputAddrs spec.p spec.r
  complete spec init mem :=
    ∃ cs f, Run spec.toLaunch (spec.toLaunch.initial init) cs f ∧ Complete f ∧ f.mem.cell = mem

/-- V2.2 distributed projection for signed Triton-distributed D6 consumer. -/
def tritonDistD6Projection : DistSegmentProjection (P := Unit) tritonDistD6Frontend where
  lower spec := some spec.toLaunch
  adequate _ _ h _ _ := by cases h; exact Iff.rfl

/-- V2.2 distributed frontend semantics for symbolic TileScale D6 (adequacy by construction:
complete final physical memories of `spec.toLaunch`). -/
def tileScaleD6Frontend : DistFrontendSemantics TileScaleD6Spec where
  outputs spec := rankOutputAddrs spec.p spec.r
  complete spec init mem :=
    ∃ cs f, Run spec.toLaunch (spec.toLaunch.initial init) cs f ∧ Complete f ∧ f.mem.cell = mem

/-- V2.2 distributed projection for symbolic TileScale D6. -/
def tileScaleD6Projection : DistSegmentProjection (P := PC) tileScaleD6Frontend where
  lower spec := some spec.toLaunch
  adequate _ _ h _ _ := by cases h; exact Iff.rfl

/-! ## 3. Shared symbolic preconditions and main equivalence theorems -/

/-- Shared symbolic precondition connecting signed Triton-distributed D6 consumer (`spec`) and
symbolic TileScale D6 (`parametricLaunch spec.p repairedCfg wTS`) on rank `spec.r` from `init`. -/
structure SharedPre (spec : TritonD6Spec) (ntp : Nat) (init : DistState) : Prop where
  host : HostLaunch (spec.p.toShape spec.bk spec.posBk) spec.BN spec.G spec.p.N spec.p.N 1
  bufs : LaunchBuffers spec.a spec.b "Y" spec.sorted spec.experts spec.tiled spec.ntiles
  hgrid : ∀ pid < spec.nbm * ((spec.p.N + spec.BN - 1) / spec.BN),
    (init.view (gridAgent spec.r.val pid)).numPids 0 =
      spec.nbm * ((spec.p.N + spec.BN - 1) / spec.BN)
  hntp : tbl (init.view (gridAgent spec.r.val 0)) spec.ntiles 0 = ntp
  hroute : RoutingTables spec.p.M spec.BM ntp spec.nbm
    (tbl (init.view (gridAgent spec.r.val 0)) spec.tiled)
    (tbl (init.view (gridAgent spec.r.val 0)) spec.sorted)
    (tbl (init.view (gridAgent spec.r.val 0)) spec.experts) spec.p.expertOf
  hgather : Gathered (spec.p.toShape spec.bk spec.posBk) (xTensor spec.p init) spec.r
    (bufOf (init.view (gridAgent spec.r.val 0)) spec.a spec.sam spec.sak)
  hweight : ∀ e < spec.p.E, ∀ k < spec.p.K, ∀ n < spec.p.N,
    wOf (init.view (gridAgent spec.r.val 0)) spec.b spec.sbe spec.sbk spec.sbn e k n =
      wTensor spec.p init spec.r e k n
  hfresh : FreshFlags spec.p.W init

private theorem expected_weight_congr (spec : TritonD6Spec) (init : DistState)
    (hweight : ∀ e < spec.p.E, ∀ k < spec.p.K, ∀ n < spec.p.N,
      wOf (init.view (gridAgent spec.r.val 0)) spec.b spec.sbe spec.sbk spec.sbn e k n =
        wTensor spec.p init spec.r e k n)
    (t : Fin spec.p.M) (n : Fin spec.p.N) :
    MoeAGGroupGemm.expected (spec.p.toShape spec.bk spec.posBk) (xTensor spec.p init) spec.r
      (wOf (init.view (gridAgent spec.r.val 0)) spec.b spec.sbe spec.sbk spec.sbn)
      spec.p.expertOf t n.val =
    MoeAGGroupGemm.expected (spec.p.toShape spec.bk spec.posBk) (xTensor spec.p init) spec.r
      (wTensor spec.p init spec.r) spec.p.expertOf t n.val := by
  unfold MoeAGGroupGemm.expected gemmSum
  apply Finset.sum_congr rfl
  intro k hk
  have hk' : k < spec.p.K := Finset.mem_range.mp hk
  have he : spec.p.expertOf t.val < spec.p.E := spec.p.expertOf_lt t.val t.isLt
  dsimp only
  rw [hweight _ he k hk' n.val n.isLt]

/-- UNSIGNED. Cell-for-cell physical output equivalence on rank `spec.r` for arbitrary geometry,
routing, inputs, weights, and schedules. -/
theorem parametric_rank_cell_equiv (spec : TritonD6Spec) (ntp : Nat) (wTS : CellWrites)
    (init : DistState) (pre : SharedPre spec ntp init)
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    {csT : Schedule} {fT : Config Unit} {csS : Schedule} {fS : Config PC}
    (hrunT : Run spec.toLaunch (spec.toLaunch.initial init) csT fT) (hdoneT : Complete fT)
    (hrunS : Run (parametricLaunch spec.p repairedCfg wTS)
      ((parametricLaunch spec.p repairedCfg wTS).initial init) csS fS) (hdoneS : Complete fS) :
    ∀ (t : Fin spec.p.M) (n : Fin spec.p.N),
      fT.mem.cell (yAddr spec.r.val (t.val * spec.p.N + n.val)) =
        fS.mem.cell (yAddr spec.r.val (t.val * spec.p.N + n.val)) ∧
      fS.mem.cell (yAddr spec.r.val (t.val * spec.p.N + n.val)) =
        MemCell.of .fp16 (some (MoeAGGroupGemm.expected (spec.p.toShape spec.bk spec.posBk)
          (xTensor spec.p init) spec.r (wTensor spec.p init spec.r) spec.p.expertOf t n.val)) := by
  obtain ⟨_, _, _, hImplT, _, _⟩ :=
    consumer_launch init spec.r.val (spec.p.toShape spec.bk spec.posBk)
      spec.a spec.b "Y" spec.sorted spec.experts spec.tiled spec.ntiles
      spec.BM spec.BN spec.G spec.p.N spec.sam spec.sak spec.sbe spec.sbk spec.sbn
      spec.p.N 1 spec.nbm ntp (xTensor spec.p init) spec.r spec.p.expertOf
      spec.symm spec.reach spec.w pre.host pre.bufs pre.hgrid pre.hntp pre.hroute pre.hgather gsrc
  have hImplS := parametricLaunch_implementsAll spec.p wTS init pre.hfresh spec.bk spec.posBk
  intro t n
  have hT := (hImplT.2 csT fT hrunT hdoneT).1 t n.val n.isLt
  simp only [Nat.mul_one] at hT
  rw [expected_weight_congr spec init pre.hweight t n] at hT
  have hS := (hImplS.2 csS fS hrunS hdoneS).1 spec.r t n
  exact ⟨hT.trans hS.symm, hS⟩

/-- UNSIGNED. Signed V0.1 `DistEquiv` between signed Triton-distributed D6 consumer (`spec.toLaunch`)
and symbolic TileScale D6 (`parametricLaunch spec.p repairedCfg wTS`) on rank `spec.r`'s full
`(Fin M × Fin N)` `"Y"` output table. -/
theorem parametric_rank_distEquiv (spec : TritonD6Spec) (ntp : Nat) (wTS : CellWrites)
    (init : DistState) (pre : SharedPre spec ntp init)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    DistEquiv spec.toLaunch (parametricLaunch spec.p repairedCfg wTS) init
      (observeRankOutput spec.p spec.r) := by
  obtain ⟨_, _, _, _, _, hCompT⟩ :=
    consumer_launch init spec.r.val (spec.p.toShape spec.bk spec.posBk)
      spec.a spec.b "Y" spec.sorted spec.experts spec.tiled spec.ntiles
      spec.BM spec.BN spec.G spec.p.N spec.sam spec.sak spec.sbe spec.sbk spec.sbn
      spec.p.N 1 spec.nbm ntp (xTensor spec.p init) spec.r spec.p.expertOf
      spec.symm spec.reach spec.w pre.host pre.bufs pre.hgrid pre.hntp pre.hroute pre.hgather gsrc
  have hCompS := parametricLaunch_completes spec.p wTS init pre.hfresh
  intro out
  constructor
  · rintro ⟨csT, fT, hrunT, hdoneT, rfl⟩
    obtain ⟨csS, fS, hrunS, hdoneS, _⟩ := hCompS
    refine ⟨csS, fS, hrunS, hdoneS, ?_⟩
    funext t n
    exact (parametric_rank_cell_equiv spec ntp wTS init pre gsrc hrunT hdoneT hrunS hdoneS t n).1.symm
  · rintro ⟨csS, fS, hrunS, hdoneS, rfl⟩
    obtain ⟨csT, fT, hrunT, hdoneT, _⟩ := hCompT
    refine ⟨csT, fT, hrunT, hdoneT, ?_⟩
    funext t n
    exact (parametric_rank_cell_equiv spec ntp wTS init pre gsrc hrunT hdoneT hrunS hdoneS t n).1

/-- UNSIGNED. V2.2 `DistCrossFrontendEquiv` between `tritonDistD6Projection` and
`tileScaleD6Projection` on rank `spec.r`'s physical output addresses `rankOutputAddrs spec.p spec.r`. -/
theorem parametric_rank_crossFrontendEquiv (spec : TritonD6Spec) (ntp : Nat) (wTS : CellWrites)
    (init : DistState) (pre : SharedPre spec ntp init)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
      spec ⟨spec.p, spec.r, repairedCfg, wTS⟩ init := by
  obtain ⟨_, _, _, _, _, hCompT⟩ :=
    consumer_launch init spec.r.val (spec.p.toShape spec.bk spec.posBk)
      spec.a spec.b "Y" spec.sorted spec.experts spec.tiled spec.ntiles
      spec.BM spec.BN spec.G spec.p.N spec.sam spec.sak spec.sbe spec.sbk spec.sbn
      spec.p.N 1 spec.nbm ntp (xTensor spec.p init) spec.r spec.p.expertOf
      spec.symm spec.reach spec.w pre.host pre.bufs pre.hgrid pre.hntp pre.hroute pre.hgather gsrc
  have hCompS := parametricLaunch_completes spec.p wTS init pre.hfresh
  obtain ⟨csT, fT, hrunT, hdoneT, _⟩ := hCompT
  obtain ⟨csS, fS, hrunS, hdoneS, _⟩ := hCompS
  refine ⟨spec.toLaunch, parametricLaunch spec.p repairedCfg wTS, rfl, rfl, rfl,
    ⟨fT.mem.cell, csT, fT, hrunT, hdoneT, rfl⟩,
    ⟨fS.mem.cell, csS, fS, hrunS, hdoneS, rfl⟩, ?_⟩
  intro out
  constructor
  · rintro ⟨cs1, f1, hr1, hd1, rfl⟩
    refine ⟨csS, fS, hrunS, hdoneS, ?_⟩
    funext i
    obtain ⟨t, n, haddr⟩ := mem_rankOutputAddrs_iff.mp (List.get_mem _ i)
    dsimp only
    rw [haddr]
    exact (parametric_rank_cell_equiv spec ntp wTS init pre gsrc hr1 hd1 hrunS hdoneS t n).1.symm
  · rintro ⟨cs2, f2, hr2, hd2, rfl⟩
    refine ⟨csT, fT, hrunT, hdoneT, ?_⟩
    funext i
    obtain ⟨t, n, haddr⟩ := mem_rankOutputAddrs_iff.mp (List.get_mem _ i)
    dsimp only
    rw [haddr]
    exact (parametric_rank_cell_equiv spec ntp wTS init pre gsrc hrunT hdoneT hr2 hd2 t n).1

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 455).
Headline symbolic equivalence bundle for Triton-distributed D6 ≡ TileScale D6:
both sides satisfy `Safe`, `CanCompleteFromEveryPrefix`, and `Completes`, and satisfy both
signed V0.1 `DistEquiv` and V2.2 `DistCrossFrontendEquiv` on rank `spec.r`'s `"Y"` outputs. -/
theorem parametric_rank_equiv_bundle (spec : TritonD6Spec) (ntp : Nat) (wTS : CellWrites)
    (init : DistState) (pre : SharedPre spec ntp init)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lT := spec.toLaunch
    let lS := parametricLaunch spec.p repairedCfg wTS
    Safe lT init ∧ Safe lS init ∧
    CanCompleteFromEveryPrefix lT init ∧ CanCompleteFromEveryPrefix lS init ∧
    Completes lT init ∧ Completes lS init ∧
    DistEquiv lT lS init (observeRankOutput spec.p spec.r) ∧
    DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
      spec ⟨spec.p, spec.r, repairedCfg, wTS⟩ init := by
  obtain ⟨hST, hDT, hNFT, _, hCanT, hCompT⟩ :=
    consumer_launch init spec.r.val (spec.p.toShape spec.bk spec.posBk)
      spec.a spec.b "Y" spec.sorted spec.experts spec.tiled spec.ntiles
      spec.BM spec.BN spec.G spec.p.N spec.sam spec.sak spec.sbe spec.sbk spec.sbn
      spec.p.N 1 spec.nbm ntp (xTensor spec.p init) spec.r spec.p.expertOf
      spec.symm spec.reach spec.w pre.host pre.bufs pre.hgrid pre.hntp pre.hroute pre.hgather gsrc
  exact ⟨⟨hST, hDT, hNFT⟩,
    parametricLaunch_safe spec.p wTS init pre.hfresh,
    hCanT, parametricLaunch_canCompleteFromEveryPrefix spec.p wTS init pre.hfresh,
    hCompT, parametricLaunch_completes spec.p wTS init pre.hfresh,
    parametric_rank_distEquiv spec ntp wTS init pre gsrc,
    parametric_rank_crossFrontendEquiv spec ntp wTS init pre gsrc⟩

/-! ## 4. Non-vacuity instantiations (`W = 2` and `W = 3`) & negative control -/

/-- Shared initial state for the 2-rank equivalence witness (`W=2, rows=1, K=2, N=1, E=2`):
overlays D6 consumer buffers (`a`, `b`, `sorted`, `experts`, `tiled`, `ntiles`) onto
`fixture2Init` (disjoint region names from TileScale's `X`, `G`, `Ready`, `W`). -/
def sharedInit2 : DistState where
  numRanks := 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 2⟩
  cell q :=
    if q.region = "a" then
      let tok := q.offset / 2
      let k := q.offset % 2
      fixture2Init.cell (xAddr tok k)
    else if q.region = "b" then
      let r := match q.space with | .global r => r | _ => 0
      fixture2Init.cell (wAddr r q.offset)
    else if q.region = ntilesR then MemCell.of .int 2
    else if q.region = tiledR ∨ q.region = sortedR then MemCell.of .int q.offset
    else if q.region = expertsR then MemCell.of .int (1 - (q.offset : Int))
    else fixture2Init.cell q

def spec2 (r : Fin 2) : TritonD6Spec where
  p := fixture2Params
  bk := 2
  posBk := by decide
  r := r
  a := "a"
  b := "b"
  sorted := sortedR
  experts := expertsR
  tiled := tiledR
  ntiles := ntilesR
  BM := 1
  BN := 1
  G := 1
  sam := 2
  sak := 1
  sbe := 2
  sbk := 1
  sbn := 1
  nbm := 2
  symm := fun _ => Bool.false
  reach := .global
  w := stdCells

private theorem sharedPre2 (r : Fin 2) : SharedPre (spec2 r) 2 sharedInit2 := by
  have hplain : ∀ reg ∈ ([("a" : RegionName), "b", "Y", sortedR, expertsR, tiledR, ntilesR] : List RegionName),
      PlainRegion reg := by
    intro reg hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide)
  have hcell : ∀ (reg : RegionName), PlainRegion reg → ∀ o,
      (sharedInit2.view (gridAgent r.val 0)).mem reg o = sharedInit2.cell ⟨.global r.val, reg, o⟩ :=
    fun reg hr o => view_mem_plain sharedInit2 r.val 0 hr o
  have hT : tbl (sharedInit2.view (gridAgent r.val 0)) tiledR = fun (i : Nat) => (i : Int) := by
    funext i; unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell tiledR (by unfold PlainRegion; decide)]; rfl
  have hS : tbl (sharedInit2.view (gridAgent r.val 0)) sortedR = fun (i : Nat) => (i : Int) := by
    funext i; unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell sortedR (by unfold PlainRegion; decide)]; rfl
  have hE : tbl (sharedInit2.view (gridAgent r.val 0)) expertsR = fun (i : Nat) => 1 - (i : Int) := by
    funext i; unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell expertsR (by unfold PlainRegion; decide)]; rfl
  have hN : tbl (sharedInit2.view (gridAgent r.val 0)) ntilesR 0 = 2 := by
    unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell ntilesR (by unfold PlainRegion; decide)]; rfl
  refine
    { host := ⟨by simp [spec2, fixture2Params, Params.toShape],
        by simp [spec2, fixture2Params], by simp [spec2], by simp [spec2],
        by simp [spec2, fixture2Params, Params.toShape],
        ⟨by simp, by simp [spec2, fixture2Params]⟩⟩
      bufs := ⟨hplain, by simp [spec2, sortedR, expertsR, tiledR, ntilesR]⟩
      hgrid := fun _ _ => by fin_cases r <;> rfl
      hntp := hN
      hroute := ?_
      hgather := ?_
      hweight := ?_
      hfresh := ?_ }
  · dsimp only [spec2]
    rw [hT, hS, hE]
    refine ⟨by decide, by intros; omega, by intros; omega, ?_, ?_⟩
    · intro pm hp i hi t _ h; simp [fixture2Params] at *; omega
    · intro t ht'
      change t < 2 at ht'
      refine ⟨(t, 0), by simp [ht'], ?_⟩
      rintro ⟨pm, i⟩ h; simp at h; exact Prod.ext (by omega) (by omega)
  · intro row k
    change Fin 2 at row k
    dsimp only [spec2]
    unfold bufOf memVal BlockState.readMemValue BlockState.readMemAs
    rw [hcell "a" (by unfold PlainRegion; decide)]
    fin_cases row <;> fin_cases k <;>
      simp [sharedInit2, fixture2Init, fixture2Params, Params.toShape, allGather, xTensor, xAddr, cellReal,
        Fin.divNat, Fin.modNat, ntilesR, tiledR, sortedR, expertsR,
        FloatDType.storeValue, FloatDType.ofReal]
  · intro e he k hk n hn
    dsimp only [spec2]
    unfold wOf memVal BlockState.readMemValue BlockState.readMemAs
    rw [hcell "b" (by unfold PlainRegion; decide)]
    have hn0 : n = 0 := by change n < 1 at hn; omega
    subst hn0
    fin_cases r <;>
      simp [sharedInit2, fixture2Init, wTensor, wAddr, cellReal, fixture2Params,
        ntilesR, tiledR, sortedR, expertsR, FloatDType.storeValue, FloatDType.ofReal]
  · intro d s hne
    fin_cases d <;> fin_cases s <;>
      simp [sharedInit2, fixture2Init, readyAddr, ntilesR, tiledR, sortedR, expertsR]

/-- UNSIGNED. Concrete 2-rank non-vacuity instantiation of symbolic `parametric_rank_equiv_bundle`
for EVERY rank `r : Fin 2` (recovering the `#288`/`#289` `[7, 10, 12, 19]` fixture). -/
theorem equiv_witness_2rank (r : Fin 2) (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lT := (spec2 r).toLaunch
    let lS := parametricLaunch fixture2Params repairedCfg stdCells
    Safe lT sharedInit2 ∧ Safe lS sharedInit2 ∧
    Completes lT sharedInit2 ∧ Completes lS sharedInit2 ∧
    DistEquiv lT lS sharedInit2 (observeRankOutput fixture2Params r) ∧
    DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
      (spec2 r) ⟨fixture2Params, r, repairedCfg, stdCells⟩ sharedInit2 := by
  obtain ⟨hST, hSS, _, _, hCT, hCS, hDE, hCF⟩ :=
    parametric_rank_equiv_bundle (spec2 r) 2 stdCells sharedInit2 (sharedPre2 r) gsrc
  exact ⟨hST, hSS, hCT, hCS, hDE, hCF⟩

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 462).
Negative control at the equivalence layer: dropping peer waits (`dropWait := true`)
refutes both `DistEquiv` and `DistCrossFrontendEquiv` against signed D6 consumer on rank 0. -/
theorem parametric_droppedWait_not_equiv (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let badCfg : LaunchCfg := { repairedCfg with dropWait := Bool.true }
    let r0 : Fin fixture2Params.W := ⟨0, by decide⟩
    ¬ DistEquiv (spec2 0).toLaunch (parametricLaunch fixture2Params badCfg stdCells)
        sharedInit2 (observeRankOutput fixture2Params r0) ∧
    ¬ DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
        (spec2 0) ⟨fixture2Params, r0, badCfg, stdCells⟩ sharedInit2 := by
  intro badCfg r0
  obtain ⟨csBad, fBad, hrunBad, hdoneBad, hY01Bad, hY01Ne10⟩ :=
    neg_droppedWait_stale_output_of sharedInit2
      (by simp [sharedInit2, fixture2Init, gAddr, ntilesR, tiledR, sortedR, expertsR])
      (by simp [sharedInit2, fixture2Init, gAddr, ntilesR, tiledR, sortedR, expertsR])
  have hD6Val : ∀ csT fT, Run (spec2 0).toLaunch ((spec2 0).toLaunch.initial sharedInit2) csT fT →
      Complete fT → fT.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 10) := by
    intro csT fT hrunT hdoneT
    obtain ⟨csS, fS, hrunS, hdoneS, _⟩ :=
      parametricLaunch_completes fixture2Params stdCells sharedInit2 (sharedPre2 0).hfresh
    have hcell := (parametric_rank_cell_equiv (spec2 0) 2 stdCells sharedInit2 (sharedPre2 0) gsrc
      hrunT hdoneT hrunS hdoneS ⟨1, by decide⟩ ⟨0, by decide⟩)
    have hcell1 : fT.mem.cell (yAddr 0 1) = fS.mem.cell (yAddr 0 1) := hcell.1
    have hcell2 : fS.mem.cell (yAddr 0 1) =
        MemCell.of .fp16 (some (MoeAGGroupGemm.expected (fixture2Params.toShape 2 (by decide))
          (xTensor fixture2Params sharedInit2) r0 (wTensor fixture2Params sharedInit2 r0)
          fixture2Params.expertOf ⟨1, by decide⟩ 0)) := hcell.2
    rw [hcell1, hcell2]
    have hval := expectedVal_eq_expected fixture2Params sharedInit2 2 (by decide) r0 ⟨1, by decide⟩ 0
    apply congrArg (fun x => MemCell.of .fp16 (some x))
    refine hval.symm.trans ?_
    unfold expectedVal wTensor
    rw [show Finset.range fixture2Params.K = {0, 1} by decide, Finset.sum_pair (by decide : (0:Nat) ≠ 1)]
    simp [r0, fixture2Params, sharedInit2, fixture2Init, xAddr, wAddr, cellReal,
      ntilesR, tiledR, sortedR, expertsR]
    norm_num
  constructor
  · intro heqv
    obtain ⟨csT, fT, hrunT, hdoneT, hobs⟩ :=
      (heqv (observeRankOutput fixture2Params r0 fBad.mem.cell)).mpr ⟨csBad, fBad, hrunBad, hdoneBad, rfl⟩
    have h1 := congrFun (congrFun hobs ⟨1, by decide⟩) ⟨0, by decide⟩
    simp only [observeRankOutput, r0, fixture2Params, Nat.mul_one, Nat.add_zero] at h1
    exact hY01Ne10 ((hD6Val csT fT hrunT hdoneT).symm.trans h1).symm
  · rintro ⟨l1, l2, hl1, hl2, _, _, _, hde⟩
    cases hl1; cases hl2
    obtain ⟨csT, fT, hrunT, hdoneT, hobs⟩ :=
      (hde (fun i => fBad.mem.cell ((rankOutputAddrs fixture2Params r0).get i))).mpr
        ⟨csBad, fBad, hrunBad, hdoneBad, rfl⟩
    have hlen : 1 < (rankOutputAddrs fixture2Params r0).length := by decide
    have h1 := congrFun hobs ⟨1, hlen⟩
    have haddr : (rankOutputAddrs fixture2Params ⟨0, by decide⟩).get ⟨1, by decide⟩ = yAddr 0 1 := by decide
    dsimp only [tritonDistD6Frontend, spec2, r0] at h1
    change fT.mem.cell ((rankOutputAddrs fixture2Params ⟨0, by decide⟩).get ⟨1, by decide⟩) =
        fBad.mem.cell ((rankOutputAddrs fixture2Params ⟨0, by decide⟩).get ⟨1, by decide⟩) at h1
    rw [haddr] at h1
    exact hY01Ne10 ((hD6Val csT fT hrunT hdoneT).symm.trans h1).symm

/-- Shared initial state for the 3-rank, 2-column, 3-expert equivalence witness
(`W = 3, rows = 1, K = 2, N = 2, E = 3, topk = 1`, `expertOf t = (t + 1) % 3`):
overlays D6 consumer buffers (`a`, `b`, `sorted`, `experts`, `tiled`, `ntiles`) onto `fixture3Init`. -/
def sharedInit3 : DistState where
  numRanks := 3
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 3⟩
  cell q :=
    if q.region = "a" then
      let tok := q.offset / 2
      let k := q.offset % 2
      fixture3Init.cell (xAddr tok k)
    else if q.region = "b" then
      let r := match q.space with | .global r => r | _ => 0
      fixture3Init.cell (wAddr r q.offset)
    else if q.region = ntilesR then MemCell.of .int 3
    else if q.region = tiledR ∨ q.region = sortedR then MemCell.of .int q.offset
    else if q.region = expertsR then MemCell.of .int (((q.offset + 1) % 3 : Nat) : Int)
    else fixture3Init.cell q

def spec3 (r : Fin 3) : TritonD6Spec where
  p := fixture3Params
  bk := 2
  posBk := by decide
  r := r
  a := "a"
  b := "b"
  sorted := sortedR
  experts := expertsR
  tiled := tiledR
  ntiles := ntilesR
  BM := 1
  BN := 2
  G := 1
  sam := 2
  sak := 1
  sbe := 4
  sbk := 2
  sbn := 1
  nbm := 3
  symm := fun _ => Bool.false
  reach := .global
  w := stdCells

private theorem sharedPre3 (r : Fin 3) : SharedPre (spec3 r) 3 sharedInit3 := by
  have hplain : ∀ reg ∈ ([("a" : RegionName), "b", "Y", sortedR, expertsR, tiledR, ntilesR] : List RegionName),
      PlainRegion reg := by
    intro reg hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide)
  have hcell : ∀ (reg : RegionName), PlainRegion reg → ∀ o,
      (sharedInit3.view (gridAgent r.val 0)).mem reg o = sharedInit3.cell ⟨.global r.val, reg, o⟩ :=
    fun reg hr o => view_mem_plain sharedInit3 r.val 0 hr o
  have hT : tbl (sharedInit3.view (gridAgent r.val 0)) tiledR = fun (i : Nat) => (i : Int) := by
    funext i; unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell tiledR (by unfold PlainRegion; decide)]; rfl
  have hS : tbl (sharedInit3.view (gridAgent r.val 0)) sortedR = fun (i : Nat) => (i : Int) := by
    funext i; unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell sortedR (by unfold PlainRegion; decide)]; rfl
  have hE : tbl (sharedInit3.view (gridAgent r.val 0)) expertsR = fun (i : Nat) => (((i + 1) % 3 : Nat) : Int) := by
    funext i; unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell expertsR (by unfold PlainRegion; decide)]; rfl
  have hN : tbl (sharedInit3.view (gridAgent r.val 0)) ntilesR 0 = 3 := by
    unfold tbl BlockState.readMemValue BlockState.readMemTyped
    rw [hcell ntilesR (by unfold PlainRegion; decide)]; rfl
  refine
    { host := ⟨by simp [spec3, fixture3Params, Params.toShape],
        by simp [spec3, fixture3Params], by simp [spec3], by simp [spec3],
        by simp [spec3, fixture3Params, Params.toShape],
        ⟨by simp, by simp [spec3, fixture3Params]⟩⟩
      bufs := ⟨hplain, by simp [spec3, sortedR, expertsR, tiledR, ntilesR]⟩
      hgrid := fun _ _ => by fin_cases r <;> rfl
      hntp := hN
      hroute := ?_
      hgather := ?_
      hweight := ?_
      hfresh := ?_ }
  · dsimp only [spec3]
    rw [hT, hS, hE]
    refine ⟨by decide, by intros; omega, by intros; omega, ?_, ?_⟩
    · intro pm hp i hi t _ h
      simp only [Int.toNat_natCast, Nat.mul_one] at *
      have hi0 : i = 0 := by omega
      subst hi0
      have htEq : pm = t := by omega
      subst htEq
      simp [fixture3Params]
    · intro t ht'
      change t < 3 at ht'
      refine ⟨(t, 0), by simp [ht'], ?_⟩
      rintro ⟨pm, i⟩ h; simp at h; exact Prod.ext (by omega) (by omega)
  · intro row k
    change Fin 3 at row; change Fin 2 at k
    dsimp only [spec3]
    unfold bufOf memVal BlockState.readMemValue BlockState.readMemAs
    rw [hcell "a" (by unfold PlainRegion; decide)]
    fin_cases row <;> fin_cases k <;>
      (simp [sharedInit3, fixture3Init, fixture3Params, Params.toShape, allGather, xTensor, xAddr, cellReal,
        Fin.divNat, Fin.modNat, ntilesR, tiledR, sortedR, expertsR,
        FloatDType.storeValue, FloatDType.ofReal]; try norm_num)
  · intro e he k hk n hn
    dsimp only [spec3]
    unfold wOf memVal BlockState.readMemValue BlockState.readMemAs
    rw [hcell "b" (by unfold PlainRegion; decide)]
    have hoff : e * 4 + k * 2 + n = e * 2 * 2 + k * 2 + n := by omega
    fin_cases r <;>
      simp [sharedInit3, fixture3Init, wTensor, wAddr, cellReal, fixture3Params,
        ntilesR, tiledR, sortedR, expertsR, FloatDType.storeValue, FloatDType.ofReal, hoff]
  · intro d s hne
    fin_cases d <;> fin_cases s <;>
      simp [sharedInit3, fixture3Init, readyAddr, ntilesR, tiledR, sortedR, expertsR]

/-- UNSIGNED. Concrete 3-rank, 2-column, 3-expert non-vacuity instantiation of symbolic
`parametric_rank_equiv_bundle` for EVERY rank `r : Fin 3`, proving the symbolic Triton ≡ TileScale
`DistCrossFrontendEquiv` theorem is genuinely inhabited beyond 2 ranks and beyond `N = 1`. -/
theorem equiv_witness_3rank (r : Fin 3) (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lT := (spec3 r).toLaunch
    let lS := parametricLaunch fixture3Params repairedCfg stdCells
    Safe lT sharedInit3 ∧ Safe lS sharedInit3 ∧
    Completes lT sharedInit3 ∧ Completes lS sharedInit3 ∧
    DistEquiv lT lS sharedInit3 (observeRankOutput fixture3Params r) ∧
    DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
      (spec3 r) ⟨fixture3Params, r, repairedCfg, stdCells⟩ sharedInit3 := by
  obtain ⟨hST, hSS, _, _, hCT, hCS, hDE, hCF⟩ :=
    parametric_rank_equiv_bundle (spec3 r) 3 stdCells sharedInit3 (sharedPre3 r) gsrc
  exact ⟨hST, hSS, hCT, hCS, hDE, hCF⟩

/-! ## 5. Axiom and trust-assumption audits -/

#axiomsClean parametric_rank_cell_equiv
#axiomsClean parametric_rank_distEquiv
#axiomsClean parametric_rank_crossFrontendEquiv
#axiomsClean parametric_rank_equiv_bundle
#axiomsClean equiv_witness_2rank
#axiomsClean parametric_droppedWait_not_equiv
#axiomsClean equiv_witness_3rank

/--
info: Trust assumptions used by parametric_rank_cell_equiv:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions parametric_rank_cell_equiv

/--
info: Trust assumptions used by parametric_rank_distEquiv:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions parametric_rank_distEquiv

/--
info: Trust assumptions used by parametric_rank_crossFrontendEquiv:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions parametric_rank_crossFrontendEquiv

/--
info: Trust assumptions used by parametric_rank_equiv_bundle:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions parametric_rank_equiv_bundle

/--
info: Trust assumptions used by equiv_witness_2rank:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions equiv_witness_2rank

/--
info: Trust assumptions used by equiv_witness_3rank:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions equiv_witness_3rank

end
end VeriTile.Bench.TileScale.GroupGemm.ParametricEquiv