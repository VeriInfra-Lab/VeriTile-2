-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351
-- Licence: MIT
-- Changes: transcribed to Lean; S2/S5 primitive lowerings, scope checks, and concrete 2-rank reference
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Interp.Reflect
import VeriTile.Interp.Carrier.Float
import VeriTile.Interp.Run.Grid
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.FinCases

/-!
# K-S.2 (`#291`): TileScale `allgather_gemm` — Hand-Written Transcription, Scope Checks, and Reference (`Kernels.lean`)

**Pinned sources (K-S.1 `bench/tilelang/overlap/SOURCES.md`):**
- `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`:
  - `examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py`
    (verbatim copy in this directory; primary target per `PrimitiveSources.md` §9 item 9);
  - `examples/distributed/allgather_gemm/example_allgather_gemm_specialized.py`
    (audited in `REPORT.md` and Section 1.3 below; out-of-proof-table per §9 item 9).
- Fixed variant: `example_allgather_gemm_overlapped_fixed.py` (original kept unchanged).

**Transcription status (`#1606`):** Because TileScale front-end admission (`#1606`, landed
2026-12-20 via #2375) has no lowering from an admitted program to a `Dist.Launch`, this module is a **hand-written Lean transcription** checked against both
`example_allgather_gemm_overlapped.py` and `example_allgather_gemm_overlapped_fixed.py` by
`check_sources.py`.

Contents:
1. **S2 primitive lowerings and S5 `scopeConsistent` proofs** for:
   - the repaired overlapped pull variant (`T.get_rank`, `T.get_block`, `T.st(sys, release)`,
     `T.wait_eq(sys, acquire)`);
   - the pinned original overlapped variant (`Rows.Host.set_signal` / `cuStreamWriteValue32`,
     E-TS12 / W6 / `LIT-b09`) plus scope/ordering negative controls (`weak`, `relaxed`,
     `volatile`, cross-rank `gpu`, W1 `get_block`);
   - the pinned specialized variant (`T.multimem_signal_add` W2, `T.wait_ge`,
     `T.barrier_blocks` E-TS8/E-TS19 / `LIT-b11`, `T.sync_blocks` E-TS8, `T.fence_sys` W6).
2. **Original geometry & index defect proofs** (straddling-tile missing wait when
   `M_per_rank % block_M ≠ 0`, and `main_persistent` `group_size_m = 0` before bounds guard).
3. **Pure reference (`VeriTile.Dist.allGatherGemm`), BF16 exactness, and reflected
   `VeriTile.Interp.Run.runGrid` tile-GEMM witness** on a concrete 2-rank fixture.
-/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Kernels

open VeriTile VeriTile.Triton VeriTile.Triton.FP
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Frontend.TritonDist
open VeriTile.TileLang.Scale
open VeriTile.Interp VeriTile.Interp.Run VeriTile.Interp.Binary64

/-! ## 1. S2 Primitive Lowerings and S5 `scopeConsistent` Checks -/

/-! ### 1.1 Fixed Overlapped Pull Variant (`example_allgather_gemm_overlapped_fixed.py`) -/

/-- Anchor `ts.ag.rank_query`: `T.get_rank()` in `allgather_pull_producer_kernel.main`,
`gemm_kernel.main`, and `gemm_kernel.main_persistent` emits no distributed event and
matches `dl.rank`. -/
theorem rankQuery_eq_dl (x : Args) :
    Rows.TileScale.«get_rank».instantiate x = some (.events []) ∧
    Rows.TileScale.«get_rank».instantiate x = Rows.DL.«rank».instantiate x := by
  have hr := Comm.get_rank_eq_dl x
  exact ⟨hr.1.trans hr.2, hr.1⟩

/-- Anchor `ts.ag.pull_get_block`: `T.get_block(..., src_pe=src_rank)` in
`allgather_pull_producer_kernel.main` lowers to plain per-cell load + store on remapped
peer/local addresses (W1, E-TS1/E-TS3). -/
theorem pullGetBlock_lower (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«get_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st _ (by simp [Comm.copyRows]) x h).1

/-- Anchor `ts.ag.pull_signal_release`: repaired producer signal publication
`T.st(signal_buffer[src_rank], signal_target, scope="sys", sem="release")` in
`allgather_pull_producer_kernel.main` lowers to `.access .store p (.atomic .sys .release)`. -/
theorem pullSignalRelease_lower (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "sys" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) :=
  rfl

/-- Anchor `ts.ag.gemm_wait_eq`: consumer chunk-ready wait
`T.wait_eq(signal_buffer[owner_rank], 1, scope="sys", semantics="acquire")` in
`gemm_kernel.main` and `gemm_kernel.main_persistent` (matching the `71e71457` default
`scope="sys", semantics="acquire"` of `sync.py:62-71`) lowers to `.atomic .sys .acquire`
and equals `dl.wait(..., scope="sys", semantic="acquire")`. -/
theorem gemmWaitEq_lower (x : Args) (p : Addr) :
    Comm.lowerWait .eq "sys" "acquire" { x with word := p, value := 1 } =
      some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)]) ∧
    Comm.lowerWait .eq "sys" "acquire" { x with word := p, value := 1 } =
      some (.events [(DL.Wait.mk p 1 1 .sys .acquire).event .eq 0]) := by
  have hm : Comm.waitMode "sys" "acquire" = some (.atomic .sys .acquire) := rfl
  exact ⟨Comm.lowerWait_eq hm .eq _, (Comm.wait_eq_dl (rel := .eq) (reading := .eq) rfl hm _).1⟩

/-- S5 `ScopeReliance` for the repaired overlapped allgather-GEMM chunk handoff:
producer `T.st(sys, release)` paired with consumer `T.wait_eq(sys, acquire)` protecting
payload cell `payload`. -/
def fixedPullReliance (writer reader : Agent) (flag payload : Addr) : ScopeReliance :=
  ⟨payload,
    (writer, .access .store flag (.atomic .sys .release)),
    (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩

/-- Positive S2 + S5 check: the repaired `T.st(sys, release)` → `T.wait_eq(sys, acquire)`
handoff satisfies `Mode.Pairs`, `SyncEdge`, and `scopeConsistent` for arbitrary agents
(same-rank or cross-rank) and arbitrary `reach` (`.ownRank` and `.global`). -/
theorem fixed_pull_scopeConsistent (writer reader : Agent) (flag payload : Addr)
    (reach : ShmemReach) :
    Mode.Pairs reach payload writer reader (.atomic .sys .release) (.atomic .sys .acquire) ∧
    SyncEdge reach payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
    scopeConsistent reach [fixedPullReliance writer reader flag payload] = Bool.true := by
  have hp : Mode.Pairs reach payload writer reader
      (.atomic .sys .release) (.atomic .sys .acquire) := by
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  have hs : SyncEdge reach payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
    ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, hp⟩
  refine ⟨hp, hs, (scopeConsistent_iff reach [fixedPullReliance writer reader flag payload]).2 ?_⟩
  intro r hr
  simp only [List.mem_singleton] at hr
  subst hr
  exact hs

/-! ### 1.2 Pinned Original Overlapped Variant (`example_allgather_gemm_overlapped.py`) & Negative Controls -/

/-- Anchor `ts.ag.orig_host_signal`: original `cp_engine_producer_all_gather_full_mesh_pull`
publishes via `cuda.cuStreamWriteValue32` (`Rows.Host.set_signal`, E-TS12, W6, `LIT-b09`),
which lowers to `.bump ⟨.word p, .set, 1, .plain⟩` with no atomic scope or release ordering. -/
theorem origHostSetSignal_lower (x : Args) (p : Addr) :
    Rows.Host.«set_signal».instantiate { x with word := p, value := 1 } =
      some (.events [.bump ⟨.word p, .set, 1, .plain⟩]) :=
  rfl

/-- S5 `ScopeReliance` for the pinned original `example_allgather_gemm_overlapped.py`:
host `cuStreamWriteValue32` (`Rows.Host.set_signal`, `.plain`) paired with consumer
`T.wait_eq(sys, acquire)`. -/
def origHostSignalReliance (writer reader : Agent) (flag payload : Addr) : ScopeReliance :=
  ⟨payload,
    (writer, .bump ⟨.word flag, .set, 1, .plain⟩),
    (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩

/-- Finding O1 (`LIT-b09`, E-TS12, W6): the pinned original's host signal write (`.plain`)
forms NO `SyncEdge` with `T.wait_eq(sys, acquire)` and FAILS S5 `scopeConsistent` for every
`writer`, `reader`, `flag`, `payload`, and `reach`. -/
theorem orig_hostSignal_fails_scopeConsistent (writer reader : Agent) (flag payload : Addr)
    (reach : ShmemReach) :
    ¬ SyncEdge reach payload
        (writer, .bump ⟨.word flag, .set, 1, .plain⟩)
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
    scopeConsistent reach [origHostSignalReliance writer reader flag payload] = Bool.false := by
  have hno : ¬ SyncEdge reach payload
      (writer, .bump ⟨.word flag, .set, 1, .plain⟩)
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
    not_syncEdge_of_plain (c := .word flag) (.inl rfl)
  refine ⟨hno, Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound reach _ hc _ (List.mem_singleton_self _))⟩

/-- Negative control (ordering — `weak` store): downgrading `T.st` from `sem="release"` to
`sem="weak"` lowers to `.plain`, forms no `SyncEdge`, and fails `scopeConsistent`. -/
theorem weak_st_fails_scopeConsistent (x : Args) (writer reader : Agent)
    (flag payload : Addr) (reach : ShmemReach) :
    Mem.lower .tileScale71e7145 .st "sys" "weak" { x with cells := [flag] } =
      some (.lanes [[.access .store flag .plain]]) ∧
    ¬ SyncEdge reach payload
        (writer, .access .store flag .plain)
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
    scopeConsistent reach
      [⟨payload, (writer, .access .store flag .plain),
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.false := by
  have hno : ¬ SyncEdge reach payload
      (writer, .access .store flag .plain)
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
    not_syncEdge_of_plain (c := .word flag) (.inl rfl)
  refine ⟨rfl, hno, Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound reach _ hc _ (List.mem_singleton_self _))⟩

/-- Negative control (ordering — `relaxed` store): downgrading `T.st` from `sem="release"`
to `sem="relaxed"` forms no `SyncEdge` and fails `scopeConsistent`. -/
theorem relaxed_st_fails_scopeConsistent (x : Args) (writer reader : Agent)
    (flag payload : Addr) (reach : ShmemReach) :
    Mem.lower .tileScale71e7145 .st "sys" "relaxed" { x with cells := [flag] } =
      some (.lanes [[.access .store flag (.atomic .sys .relaxed)]]) ∧
    ¬ SyncEdge reach payload
        (writer, .access .store flag (.atomic .sys .relaxed))
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) ∧
    scopeConsistent reach
      [⟨payload, (writer, .access .store flag (.atomic .sys .relaxed)),
        (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire))⟩] = Bool.false := by
  have hno : ¬ SyncEdge reach payload
      (writer, .access .store flag (.atomic .sys .relaxed))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) := by
    rintro ⟨_, _, m2, hr, _, hp⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
    rcases hr with ⟨rfl, rfl⟩
    cases m2 <;> simp [Mode.Pairs, MemOrder.releases] at hp
  refine ⟨rfl, hno, Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound reach _ hc _ (List.mem_singleton_self _))⟩

/-- Negative control (wait semantics — `volatile` wait): downgrading `T.wait_eq` from
`semantics="acquire"` to `semantics="volatile"` lowers to a W1 plain poll, forms no
`SyncEdge`, and fails `scopeConsistent`. -/
theorem volatile_wait_fails_scopeConsistent (x : Args) (writer reader : Agent)
    (flag payload : Addr) (reach : ShmemReach) :
    Comm.lowerWait .eq "sys" "volatile" { x with word := flag, value := 1 } =
      some (.events [.wait (.word flag) .eq 1 .plain]) ∧
    ¬ SyncEdge reach payload
        (writer, .access .store flag (.atomic .sys .release))
        (reader, .wait (.word flag) .eq 1 .plain) ∧
    scopeConsistent reach
      [⟨payload, (writer, .access .store flag (.atomic .sys .release)),
        (reader, .wait (.word flag) .eq 1 .plain)⟩] = Bool.false := by
  have hm : Comm.waitMode "sys" "volatile" = some .plain := rfl
  have hlow := Comm.lowerWait_eq hm .eq { x with word := flag, value := 1 }
  have hno : ¬ SyncEdge reach payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 .plain) :=
    not_syncEdge_of_plain (c := .word flag) (.inr rfl)
  refine ⟨hlow, hno, Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound reach _ hc _ (List.mem_singleton_self _))⟩

/-- Negative control (cross-rank `scope="gpu"` downgrade): if a remote peer publishes and a
different rank waits at `scope="gpu"`, `Mode.Pairs`, `SyncEdge`, and `scopeConsistent` all fail. -/
theorem crossRank_gpu_fails_scopeConsistent {writer reader : Agent}
    (hne : writer.rankOf ≠ reader.rankOf) (flag payload : Addr) (reach : ShmemReach) :
    ¬ Mode.Pairs reach payload writer reader (.atomic .gpu .release) (.atomic .gpu .acquire) ∧
    ¬ SyncEdge reach payload
        (writer, .access .store flag (.atomic .gpu .release))
        (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire)) ∧
    scopeConsistent reach
      [⟨payload, (writer, .access .store flag (.atomic .gpu .release)),
        (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire))⟩] = Bool.false := by
  have hno : ¬ SyncEdge reach payload
      (writer, .access .store flag (.atomic .gpu .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire)) :=
    not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl hne
  refine ⟨by simp [Mode.Pairs, Scope.covers, hne], hno,
    Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound reach _ hc _ (List.mem_singleton_self _))⟩

/-- W1 control: every event emitted by `T.get_block` is a plain load or store and cannot
start a `SyncEdge` on its own. -/
theorem pullGetBlock_no_syncEdge {x : Args} (h : x.src.length = x.dst.length)
    {ls : List (List Event)} {lane : List Event} {e : Event}
    (hl : Rows.TileScale.«get_block».instantiate x = some (.lanes ls))
    (hlane : lane ∈ ls) (he : e ∈ lane)
    (reach : ShmemReach) (p : Addr) (a : Agent) (y : Agent × Event) :
    ¬ SyncEdge reach p (a, e) y := by
  rw [pullGetBlock_lower x h] at hl
  cases hl
  obtain ⟨⟨s, d⟩, _, rfl⟩ := List.mem_map.mp hlane
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · rintro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  · exact not_syncEdge_of_plain (c := .word d) (.inl rfl)

/-! ### 1.3 Out-of-Proof-Table Specialized Variant Audit (`example_allgather_gemm_specialized.py`) -/

/-- Anchor `ts.ag.spec_multimem_signal_add`: `T.multimem_signal_add(mcast_signal[global_comm_by], 1)`
at `example_allgather_gemm_specialized.py:245` lowers under W2 / E-TS9 (`MultimemSources.md:83`,
`PrimitiveSources.md` §5.5 & §9 item 9) to plain per-replica `.bump ⟨.word p, .add, 1, .plain⟩`. -/
theorem spec_multimemSignalAdd_lower (x : Args) (replicas : List Addr) :
    Rows.TileScale.«multimem_signal_add».instantiate { x with cells := replicas, value := 1 } =
      some (.lanes (replicas.map fun p => [.bump ⟨.word p, .add, 1, .plain⟩])) :=
  rfl

/-- Anchor `ts.ag.spec_wait_ge`: `T.wait_ge(local_signal[by_expr // 2], comm_workers_per_signal)`
at `example_allgather_gemm_specialized.py:152` lowers to `.atomic .sys .acquire`. -/
theorem spec_waitGe_lower (x : Args) (p : Addr) (n : Nat) :
    Comm.lowerWait .ge "sys" "acquire" { x with word := p, value := n } =
      some (.events [.wait (.word p) .ge n (.atomic .sys .acquire)]) := by
  have hm : Comm.waitMode "sys" "acquire" = some (.atomic .sys .acquire) := rfl
  exact Comm.lowerWait_eq hm .ge _

/-- Finding S1 (`PrimitiveSources.md` §9 item 9, `MultimemSources.md`, `LIT-c09`):
`T.multimem_signal_add` (W2 `.plain`) forms NO `SyncEdge` with `T.wait_ge(sys, acquire)`
and FAILS S5 `scopeConsistent`. -/
theorem spec_multimemSignalAdd_fails_scopeConsistent (writer reader : Agent)
    (sig payload : Addr) (n : Nat) (reach : ShmemReach) :
    ¬ SyncEdge reach payload
        (writer, .bump ⟨.word sig, .add, 1, .plain⟩)
        (reader, .wait (.word sig) .ge n (.atomic .sys .acquire)) ∧
    scopeConsistent reach
      [⟨payload, (writer, .bump ⟨.word sig, .add, 1, .plain⟩),
        (reader, .wait (.word sig) .ge n (.atomic .sys .acquire))⟩] = Bool.false := by
  have hno : ¬ SyncEdge reach payload
      (writer, .bump ⟨.word sig, .add, 1, .plain⟩)
      (reader, .wait (.word sig) .ge n (.atomic .sys .acquire)) :=
    not_syncEdge_of_plain (c := .word sig) (.inl rfl)
  refine ⟨hno, Bool.eq_false_iff.mpr fun hc => hno (scopeConsistent_sound reach _ hc _ (List.mem_singleton_self _))⟩

/-- Finding S2 (`LIT-b11`, E-TS8 / E-TS14 / E-TS19): in `example_allgather_gemm_specialized.py`
(`L133`, `L267`, `L275–276`), `T.barrier_blocks` has a `.plain` exit wait (no acquire on exit),
`T.sync_blocks` has `.plain` entry and exit, and `T.fence_sys` lowers to `.fence .plain` (W6). -/
theorem spec_barriers_and_fence_boundary (x : Args) (he : 0 < x.epoch) (hc : 0 < x.count)
    (writer reader : Agent) (payload : Addr) (reach : ShmemReach) :
    let c := Counter.rendezvous (4 * x.key + 2)
    Rows.TileScale.«barrier_blocks».instantiate x =
      some (.barrier (.bump ⟨c, .add, 1, .atomic .sys .release⟩)
        (.wait c .ge (x.epoch * x.count) .plain) Bool.false) ∧
    Rows.TileScale.«sync_blocks».instantiate x =
      some (.barrier (.bump ⟨c, .add, 1, .plain⟩)
        (.wait c .ge (x.epoch * x.count) .plain) Bool.false) ∧
    Rows.TileScale.«fence_sys».instantiate x = some (.events [.fence .plain]) ∧
    ¬ SyncEdge reach payload
        (writer, .bump ⟨c, .add, 1, .atomic .sys .release⟩)
        (reader, .wait c .ge (x.epoch * x.count) .plain) ∧
    ¬ SyncEdge reach payload
        (writer, .bump ⟨c, .add, 1, .plain⟩)
        (reader, .wait c .ge (x.epoch * x.count) .plain) := by
  obtain ⟨e, he'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he)
  obtain ⟨k, hk'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hc)
  cases x
  simp only at he' hk'
  subst he'
  subst hk'
  exact ⟨rfl, rfl, rfl,
    not_syncEdge_of_plain (c := Counter.rendezvous (4 * _ + 2)) (.inr rfl),
    not_syncEdge_of_plain (c := Counter.rendezvous (4 * _ + 2)) (.inl rfl)⟩

/-! ## 2. Original Geometry & Index Defect Proofs -/

/-- Original single-row owner calculation (`example_allgather_gemm_overlapped.py:101,146`). -/
def origOwnerRank (pidM blockM mPerRank : Nat) : Nat :=
  (pidM * blockM) / mPerRank

/-- Fixed tile owner-rank interval `[owner_beg, owner_end]` covering every row in
`[pidM * blockM, min((pidM + 1) * blockM, M) - 1]` (`example_allgather_gemm_overlapped_fixed.py`). -/
def fixedOwnerInterval (pidM blockM M mPerRank : Nat) : Nat × Nat :=
  let rowBeg := pidM * blockM
  let rowEnd := min ((pidM + 1) * blockM) M - 1
  (rowBeg / mPerRank, rowEnd / mPerRank)

/-- Finding O3 (straddling-tile missing wait): with `M = 258`, `num_ranks = 2`,
`M_per_rank = 129`, `block_M = 128`, tile `pid_m = 1` covers rows `[128, 255]`, where row
`128` belongs to rank `0` and rows `129..255` belong to rank `1`. For `local_rank = 0`, the
original computes `owner_rank = 0 == local_rank` and skips `T.wait_eq` completely, whereas
the fixed interval `[0, 1]` waits on remote rank `1`. -/
theorem orig_straddling_tile_skips_remote_wait :
    origOwnerRank 1 128 129 = 0 ∧
    fixedOwnerInterval 1 128 258 129 = (0, 1) ∧
    (fixedOwnerInterval 1 128 258 129).2 ≠ 0 := by
  decide

/-- Original `main_persistent` pre-guard `group_size_m` calculation
(`example_allgather_gemm_overlapped.py:128–133`). -/
def origPersistentGroupSizeM (tileId numPidM numPidN groupSizeM : Nat) : Int :=
  let numPidInGroup := groupSizeM * numPidN
  let groupId := tileId / numPidInGroup
  let firstPidM := groupId * groupSizeM
  min ((numPidM : Int) - (firstPidM : Int)) (groupSizeM : Int)

/-- Finding O4 (`main_persistent` division/modulo by zero before bounds check): at
`M = 1024, N = 2048, num_local_ranks = 4, block_M = 128, block_N = 256, GROUP_SIZE_M = 8`
(`num_pid_m = 8, num_pid_n = 2, total_tiles = 16`, `sm_num = 132`), idle CTA `bid = 16`
(`tile_id = 16 ≥ total_tiles`) computes `group_size_m = 0` before the bounds check on line 144,
whereas the fixed guard `tile_id < total_tiles` rejects `tile_id = 16` first. -/
theorem orig_persistent_group_size_zero :
    let numPidM := 1024 / 128
    let numPidN := (2048 / 4) / 256
    let totalTiles := numPidM * numPidN
    totalTiles = 16 ∧
    origPersistentGroupSizeM 16 numPidM numPidN 8 = 0 ∧
    ¬ (16 < totalTiles) := by
  decide

/-! ## 3. Pure Reference (`VeriTile.Dist.allGatherGemm`), BF16 Exactness, and Reflected Tile-GEMM -/

/-- Concrete 2-rank input shards `A[q][0, k]` (`WORLD_SIZE = 2, M_per_rank = 1, K = 2`):
`A[0] = [[1, 2]]`, `A[1] = [[3, 4]]`. -/
def fixtureA (q : Fin 2) (k : Fin 2) : Nat :=
  match q.val, k.val with
  | 0, 0 => 1
  | 0, 1 => 2
  | 1, 0 => 3
  | _, _ => 4

/-- Concrete 2-rank local weights `B[r][k, 0]` (`K = 2, N_per_rank = 1`):
`B[0] = [[5], [7]]`, `B[1] = [[2], [6]]`. -/
def fixtureB (r : Fin 2) (k : Fin 2) : Nat :=
  match r.val, k.val with
  | 0, 0 => 5
  | 0, 1 => 7
  | 1, 0 => 2
  | _, _ => 6

/-- Exact expected allgather-GEMM output `C[r][row, 0]`:
- Rank 0: `C[0][0, 0] = 1*5 + 2*7 = 19`, `C[0][1, 0] = 3*5 + 4*7 = 43`;
- Rank 1: `C[1][0, 0] = 1*2 + 2*6 = 14`, `C[1][1, 0] = 3*2 + 4*6 = 30`. -/
def fixtureExpected (r row : Fin 2) : Nat :=
  match r.val, row.val with
  | 0, 0 => 19
  | 0, 1 => 43
  | 1, 0 => 14
  | _, _ => 30

/-- Signed S7.1 `RankTensor` view of `fixtureA`. -/
noncomputable def fixtureATensor : RankTensor 2 (TileIndex [1, 2]) :=
  fun q idx => (fixtureA q idx.2.1 : ℝ)

/-- Signed S7.1 `RankTensor` view of `fixtureB`. -/
noncomputable def fixtureBTensor : RankTensor 2 (TileIndex [2, 1]) :=
  fun r idx => (fixtureB r idx.1 : ℝ)

/-- Exact agreement between `fixtureExpected` and signed S7.1 `VeriTile.Dist.allGatherGemm`
at every rank `r` and every gathered row `q` (`m = 1, K = 2, N = 1`). -/
theorem fixture_matches_allGatherGemm (r q : Fin 2) :
    VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor r
        (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit) =
      (fixtureExpected r q : ℝ) := by
  rw [allGatherGemm_apply]
  simp only [Fin.sum_univ_two, fixtureATensor, fixtureBTensor]
  fin_cases r <;> fin_cases q <;> norm_num [fixtureA, fixtureB, fixtureExpected]

/-- Software nearest-even BF16 exactness for every input, partial product, and final
allgather-GEMM output of the 2-rank fixture (`decide +kernel`). -/
private def bf16Val (n : Nat) : FP.Value .bf16 :=
  FP.round .bf16 .ieeeValue (n : Rat) Bool.false

private def bf16Dot (a0 a1 b0 b1 : Nat) : FP.Value .bf16 :=
  FP.add .ieeeValue
    (FP.mul .ieeeValue (bf16Val a0) (bf16Val b0))
    (FP.mul .ieeeValue (bf16Val a1) (bf16Val b1))

theorem fixture_bf16_exact : ∀ (r q : Fin 2),
    (bf16Val (fixtureA q 0)).toRat? = some (fixtureA q 0 : Rat) ∧
    (bf16Val (fixtureA q 1)).toRat? = some (fixtureA q 1 : Rat) ∧
    (bf16Val (fixtureB r 0)).toRat? = some (fixtureB r 0 : Rat) ∧
    (bf16Val (fixtureB r 1)).toRat? = some (fixtureB r 1 : Rat) ∧
    (bf16Dot (fixtureA q 0) (fixtureA q 1) (fixtureB r 0) (fixtureB r 1)).toRat? =
      some (fixtureExpected r q : Rat) := by
  decide +kernel

/-! ### 3.1 Hand-Written Reflected Tile-GEMM Kernel (`VeriTile.Interp.Run.runGrid`) -/

/-- Hand-written `ComputeKernel` transcription of `gemm_kernel.main`'s `T.gemm` contraction
for `M = 2, K = 2, N_per_rank = 1, block_M = 1, block_N = 1, block_K = 2`:
given gathered 2×2 matrix `A` (row-major `[A00, A01, A10, A11]`) and 2×1 vector `B`
(`[B0, B1]`), computes both rows `C[0] = A00*B0 + A01*B1` and `C[1] = A10*B0 + A11*B1`
in BF16 → real accumulation → BF16 cast. -/
def gemmTileKernel (rows : Nat) : ComputeKernel :=
  let offs : ComputeStmt := .alg (.assign .nat [rows] "offs" (.arange rows))
  let two : ComputeStmt := .alg (.assign .nat [rows] "two" (.full [rows] (.constNat 2)))
  let one : ComputeStmt := .alg (.assign .nat [rows] "one" (.full [rows] (.constNat 1)))
  let zero : ComputeStmt := .alg (.assign .nat [rows] "zero" (.full [rows] (.constNat 0)))
  let aIdx0 : ComputeStmt := .alg (.assign .nat [rows] "aIdx0"
    (.mul .nat (.consSame .nil) (.ref .nat [rows] "offs") (.ref .nat [rows] "two")))
  let aIdx1 : ComputeStmt := .alg (.assign .nat [rows] "aIdx1"
    (.add .nat (.consSame .nil) (.ref .nat [rows] "aIdx0") (.ref .nat [rows] "one")))
  let a0 : ComputeStmt := .alg (.assign .bf16 [rows] "a0"
    (.load .bf16 (.region ("A" : RegionName) (.ref .nat [rows] "aIdx0")) .none))
  let a1 : ComputeStmt := .alg (.assign .bf16 [rows] "a1"
    (.load .bf16 (.region ("A" : RegionName) (.ref .nat [rows] "aIdx1")) .none))
  let b0 : ComputeStmt := .alg (.assign .bf16 [rows] "b0"
    (.load .bf16 (.region ("B" : RegionName) (.ref .nat [rows] "zero")) .none))
  let b1 : ComputeStmt := .alg (.assign .bf16 [rows] "b1"
    (.load .bf16 (.region ("B" : RegionName) (.ref .nat [rows] "one")) .none))
  let a0r : ComputeStmt := .alg (.assign .real [rows] "a0r" (.castFloat .bf16 .real (.ref .bf16 [rows] "a0")))
  let a1r : ComputeStmt := .alg (.assign .real [rows] "a1r" (.castFloat .bf16 .real (.ref .bf16 [rows] "a1")))
  let b0r : ComputeStmt := .alg (.assign .real [rows] "b0r" (.castFloat .bf16 .real (.ref .bf16 [rows] "b0")))
  let b1r : ComputeStmt := .alg (.assign .real [rows] "b1r" (.castFloat .bf16 .real (.ref .bf16 [rows] "b1")))
  let p0 : ComputeStmt := .alg (.assign .real [rows] "p0"
    (.mul .real (.consSame .nil) (.ref .real [rows] "a0r") (.ref .real [rows] "b0r")))
  let p1 : ComputeStmt := .alg (.assign .real [rows] "p1"
    (.mul .real (.consSame .nil) (.ref .real [rows] "a1r") (.ref .real [rows] "b1r")))
  let acc : ComputeStmt := .alg (.assign .real [rows] "acc"
    (.add .real (.consSame .nil) (.ref .real [rows] "p0") (.ref .real [rows] "p1")))
  let cCast : ComputeStmt := .alg (.assign .bf16 [rows] "cCast" (.castFloat .real .bf16 (.ref .real [rows] "acc")))
  let storeC : ComputeStmt := .alg (.store .bf16 [rows]
    (.region ("C" : RegionName) (.ref .nat [rows] "offs"))
    (.ref .bf16 [rows] "cCast") .none)
  .mk ["A", "B"] ["C"]
    [offs, two, one, zero, aIdx0, aIdx1, a0, a1, b0, b1, a0r, a1r, b0r, b1r, p0, p1, acc, cCast, storeC]

reflect_kernel gemmTileKernel

/-- Execute `gemmTileKernel.mirror 2` on one rank via `VeriTile.Interp.Run.runGrid Binary64.algebra`. -/
def runRankGemmTile (aBuf bBuf : Array Float) : Option (Array Float) := do
  let initMem : RegionName → Nat → Structural.Cell Float := fun reg off =>
    if reg == "A" then .mk .bf16 (aBuf.getD off 0.0)
    else if reg == "B" then .mk .bf16 (bBuf.getD off 0.0)
    else .mk .bf16 0.0
  let s0 : State Float := {
    init := initMem
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d
  }
  let sf ← runGrid Binary64.algebra (gemmTileKernel.mirror 2) [1] s0
  pure #[(sf.read "C" 0).read .bf16, (sf.read "C" 1).read .bf16]

/-- Run reflected `gemmTileKernel` via `VeriTile.Interp.Run.runGrid Binary64.algebra` on
both ranks of the 2-rank fixture (`A_gathered = [1, 2, 3, 4]`, `B_r0 = [5, 7]`, `B_r1 = [2, 6]`),
returning `some #[#[19.0, 43.0], #[14.0, 30.0]]`. -/
def runTwoRankGemmInterp : Option (Array (Array Float)) := do
  let aBuf : Array Float := #[1.0, 2.0, 3.0, 4.0]
  let c0 ← runRankGemmTile aBuf #[5.0, 7.0]
  let c1 ← runRankGemmTile aBuf #[2.0, 6.0]
  pure #[c0, c1]

end VeriTile.Bench.TileScale.AllGatherGemm.Kernels
