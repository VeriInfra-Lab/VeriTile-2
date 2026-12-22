import VeriTile.Equiv.Judgment
import VeriTile.Equiv.CrossFrontendSegments
import bench.dist.moe.all_to_all_single_2d.Contract
import bench.tilelang.moe.all_to_all_single_2d_proof.Correct
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Multi-rank cross-frontend equivalence between Triton-distributed MoE D1
(`bench.dist.moe.all_to_all_single_2d`, `#182`/`#1331`) and TileScale
`all_to_all_single_2d` (`bench.tilelang.moe.all_to_all_single_2d` / `_proof`,
`#193`/`#194`, K-M.15).

Establishes that for **arbitrary** multi-rank variable-length all-to-all geometry
`p : D1Layout.Params` (`p.FitsCapacity`, `0 < p.H`), arbitrary `w : CellWrites`,
arbitrary shared initial state `init : DistState` satisfying `SharedInit p.W init`
(cleared Triton-distributed B3(b) stream markers and cleared TileScale
`sync_flags`/`done_flags`), and D1's B3(b) premise `hOrder`:
1. Both launches satisfy `Safe`, `SoundLaunch`, `DRF`, `CanCompleteFromEveryPrefix`,
   `Completes`, and `ImplementsAll` against the **same** signed S7
   `AllToAllV p.compactLayout` (on `"output"`) and `AllToAllV p.slottedLayout`
   (on `"recv_buf"`).
2. Every pair of completed runs `(schedT, finalT)` of Triton-distributed D1 and
   `(schedS, finalS)` of TileScale agrees cell-for-cell on **every** non-private
   physical address across all `W` ranks (`IsObservableAddr q`: every `"output"`,
   `"recv_buf"`, `"send_buf"`, and external sentinel address; excluding only the
   internal synchronization regions `"sync_flags"`, `"done_flags"`, and
   `"D1.mid.stream"`), and agrees identically on the full S7 `RankTensor`
   projections for `"output"` and `"recv_buf"`.
3. Signed V0.1 `VeriTile.Equiv.DistEquiv` holds between `SingleCallLaunch p w`
   and `TileScaleAllToAllSingle2D.launch (toTSParams p) w` from `init` for every
   observation function respecting `IsObservableAddr` (including
   `observeAllObservable`, `observeSharedCells p`, `observeCoveredOutput p`, and
   `observeS7Tensors p`).
4. V2.2 `VeriTile.Equiv.DistCrossFrontendEquiv` (`VeriTile.Equiv.CrossFrontendSegments`)
   holds between `tritonDistA2AProjection` and `tileScaleA2AProjection` on the
   shared multi-rank observable address list `sharedObservableAddrs p`.

### Honest adequacy, trust, and scope boundaries
- **Adequacy boundary (matching `VeriTile.Equiv.CrossFrontend`):**
  `tritonDistA2AFrontend` / `tritonDistA2AProjection` and
  `tileScaleA2AFrontend` / `tileScaleA2AProjection` define their source semantics
  by their respective S4 launches (adequacy by construction), comparing the two
  lowered S4 distributed launches on shared multi-rank observable addresses. No
  independent unlowered Python/TIR execution semantics is claimed beyond each
  side's source check (`check_sources.py`).
- **Trust assumptions:** `#print_trust_assumptions` explicitly reports the B3(b)
  trust assumptions inherited from signed `MoeAllToAllSingle2D.single_call_correct`
  (`same_rank_current_stream_order (semantic source)` for `D1:184 → D1:188`, and
  `same_rank_stream_join_order (semantic source)` vacuous with `joins = []`).
  The TileScale side adds zero trust assumptions in the Lean model (`none`).
- **Reach & platform boundary:** Triton-distributed D1 runs at `reach = .ownRank`
  (signed §5.9 `HostBarrier`, no claim on `NVSHMEMI_JOB_GPU_LDST` direct
  load/store runs per list `bh` option (ii)); TileScale runs at `reach = .global`
  (single-node CUDA IPC/VMM, E-TS1, requiring A8 for cross-GPU system-scope
  atomics, targeting TileScale pin `71e71457` only).
- **Abstracted launches & single-call scope:** both launches model `num_sm = W`,
  single call from fresh flags/markers, CTA-level granularity (A5(a) on
  TileScale; `copyAllSeg` on Triton-distributed D1), and dtype-erased BF16 cell
  copy (no floating-point arithmetic). GPU: the TileScale D1 port agreed bit for bit with
  Triton-distributed D1 on 2x H800 (`tilescale-moe-004`, #2481; #197); evidence, not a theorem. -/

namespace VeriTile.Bench.Equiv.MoeAllToAll
open VeriTile.Dist VeriTile.Equiv VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.TileScaleAllToAllSingle2DProof

abbrev D1Params := VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params
abbrev TSParams := VeriTile.Bench.TileScaleAllToAllSingle2D.Params
abbrev D1PC := VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.PC
abbrev TSPC := VeriTile.Bench.TileScaleAllToAllSingle2D.PC

/-! ## 1. Parameter, layout, address, and S7 tensor alignment -/

/-- Exact field-for-field conversion from Triton-distributed D1 `Params` to TileScale `Params`. -/
def toTSParams (p : D1Params) : TSParams :=
  ⟨p.W, p.M, p.H, p.count⟩

theorem prefixSum_eq (f : Nat → Nat) (n : Nat) :
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum f n =
      VeriTile.Bench.TileScaleAllToAllSingle2D.prefixSum f n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.TileScaleAllToAllSingle2D.prefixSum, ih]

theorem toTSParams_sendOffset (p : D1Params) (s d : Fin p.W) :
    (toTSParams p).sendOffset s d = p.sendOffset s d :=
  (prefixSum_eq _ d.val).symm

theorem toTSParams_recvOffset (p : D1Params) (d s : Fin p.W) :
    (toTSParams p).recvOffset d s = p.recvOffset d s :=
  (prefixSum_eq _ s.val).symm

theorem toTSParams_fitsCapacity {p : D1Params} (cap : p.FitsCapacity) :
    (toTSParams p).FitsCapacity :=
  cap

theorem toTSParams_slottedLayout (p : D1Params) :
    (toTSParams p).slottedLayout = p.slottedLayout := by
  have hso : (toTSParams p).sendOffset = p.sendOffset := by
    funext s d; exact toTSParams_sendOffset p s d
  unfold VeriTile.Bench.TileScaleAllToAllSingle2D.Params.slottedLayout
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.slottedLayout
  rw [hso]; rfl

theorem toTSParams_compactLayout (p : D1Params) :
    (toTSParams p).compactLayout = p.compactLayout := by
  have hso : (toTSParams p).sendOffset = p.sendOffset := by
    funext s d; exact toTSParams_sendOffset p s d
  have hro : (toTSParams p).recvOffset = p.recvOffset := by
    funext d s; exact toTSParams_recvOffset p d s
  unfold VeriTile.Bench.TileScaleAllToAllSingle2D.Params.compactLayout
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.compactLayout
  rw [hso, hro]; rfl

theorem toTSParams_sendCell (p : D1Params) (s d : Fin p.W) (k : Nat) :
    (toTSParams p).sendCell s d k = p.sendCell s d k := by
  unfold VeriTile.Bench.TileScaleAllToAllSingle2D.Params.sendCell
    VeriTile.Bench.TileScaleAllToAllSingle2D.sendAddr
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendCell
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr
  rw [toTSParams_sendOffset]; rfl

theorem toTSParams_recvCell (p : D1Params) (s d : Fin p.W) (k : Nat) :
    (toTSParams p).recvCell s d k = p.recvCell s d k := rfl

theorem toTSParams_outCell (p : D1Params) (d s : Fin p.W) (k : Nat) :
    (toTSParams p).outCell d s k =
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr d (p.recvOffset d s * p.H + k) := by
  unfold VeriTile.Bench.TileScaleAllToAllSingle2D.Params.outCell
    VeriTile.Bench.TileScaleAllToAllSingle2D.outAddr
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr
  rw [toTSParams_recvOffset]; rfl

/-- The Triton-distributed D1 and TileScale S7 BF16 `RankTensor` projections are equal. -/
theorem tensor_eq {W H : Nat} (σ : DistState) (reg : RegionName) :
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := W) (H := H) σ reg =
      VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := W) (H := H) σ reg := by
  funext r ij
  simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor,
    VeriTile.Bench.TileScaleAllToAllSingle2D.tensor]
  cases (σ.cell ⟨.global r.val, reg, ij.1 * H + ij.2.val⟩).readAs .bf16 with
  | none => rfl
  | some o => cases o <;> rfl

/-! ## 2. Shared initial precondition and multi-rank observable cells -/

/-- Shared initial-state precondition for both Triton-distributed D1 (`D1.mid.stream = 0`)
and TileScale (`sync_flags = 0`, `done_flags = 0`). -/
def SharedInit (W : Nat) (init : DistState) : Prop :=
  SingleCallFreshMidMarkers W init ∧
  VeriTile.Bench.TileScaleAllToAllSingle2D.FreshFlags W init

/-- Internal synchronization / stream-bookkeeping regions private to one frontend. -/
def IsPrivateSyncRegion (reg : RegionName) : Prop :=
  reg = "sync_flags" ∨ reg = "done_flags" ∨ reg = "D1.mid.stream"

/-- Every non-private physical address in distributed memory: includes all `"output"`,
`"recv_buf"`, `"send_buf"`, and external sentinel cells across all ranks. -/
def IsObservableAddr (q : Addr) : Prop :=
  ¬ IsPrivateSyncRegion q.region

/-- Explicit list of all covered compact `"output"` addresses across all `W` ranks. -/
def coveredOutputAddrs (p : D1Params) : List Addr :=
  (List.finRange p.W).flatMap fun d =>
    (List.finRange p.W).flatMap fun s =>
      (List.range (p.count s d)).flatMap fun i =>
        (List.range p.H).map fun j =>
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr d ((p.recvOffset d s + i) * p.H + j)

/-- Explicit list of all covered slotted `"recv_buf"` addresses across all `W` ranks. -/
def coveredRecvAddrs (p : D1Params) : List Addr :=
  (List.finRange p.W).flatMap fun d =>
    (List.finRange p.W).flatMap fun s =>
      (List.range (p.count s d)).flatMap fun i =>
        (List.range p.H).map fun j =>
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr d ((s.val * p.M + i) * p.H + j)

/-- Shared multi-rank observable address list covering every `"output"` and `"recv_buf"`
payload cell across all `W` ranks. -/
def sharedObservableAddrs (p : D1Params) : List Addr :=
  coveredOutputAddrs p ++ coveredRecvAddrs p

theorem mem_coveredOutputAddrs_observable {p : D1Params} {q : Addr}
    (hq : q ∈ coveredOutputAddrs p) : IsObservableAddr q := by
  simp only [coveredOutputAddrs, List.mem_flatMap, List.mem_map, List.mem_range,
    List.mem_finRange, true_and] at hq
  rcases hq with ⟨d, s, i, _, j, _, rfl⟩
  rintro (h | h | h) <;>
    simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr] at h

theorem mem_coveredRecvAddrs_observable {p : D1Params} {q : Addr}
    (hq : q ∈ coveredRecvAddrs p) : IsObservableAddr q := by
  simp only [coveredRecvAddrs, List.mem_flatMap, List.mem_map, List.mem_range,
    List.mem_finRange, true_and] at hq
  rcases hq with ⟨d, s, i, _, j, _, rfl⟩
  rintro (h | h | h) <;>
    simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr] at h

theorem mem_sharedObservableAddrs_observable {p : D1Params} {q : Addr}
    (hq : q ∈ sharedObservableAddrs p) : IsObservableAddr q := by
  simp only [sharedObservableAddrs, List.mem_append] at hq
  rcases hq with h | h
  · exact mem_coveredOutputAddrs_observable h
  · exact mem_coveredRecvAddrs_observable h

/-- Observe every non-private physical address across all ranks. -/
def observeAllObservable (mem : Addr → MemCell) : { q : Addr // IsObservableAddr q } → MemCell :=
  fun q => mem q.1

/-- Observe all covered `"output"` and `"recv_buf"` cells across all `W` ranks. -/
def observeSharedCells (p : D1Params) (mem : Addr → MemCell) :
    Fin (sharedObservableAddrs p).length → MemCell :=
  fun i => mem ((sharedObservableAddrs p).get i)

/-- Observe all covered `"output"` cells across all `W` ranks. -/
def observeCoveredOutput (p : D1Params) (mem : Addr → MemCell) :
    Fin (coveredOutputAddrs p).length → MemCell :=
  fun i => mem ((coveredOutputAddrs p).get i)

/-- Observe the signed S7 `RankTensor` pair `("output", "recv_buf")` across all `W` ranks. -/
noncomputable def observeS7Tensors (p : D1Params) (mem : Addr → MemCell) :
    RankTensor p.W (Nat × Fin p.H) × RankTensor p.W (Nat × Fin p.H) :=
  (fun r pos => ((mem ⟨.global r.val, "output", pos.1 * p.H + pos.2.val⟩).readAs .bf16).join.getD 0,
   fun r pos => ((mem ⟨.global r.val, "recv_buf", pos.1 * p.H + pos.2.val⟩).readAs .bf16).join.getD 0)

/-- An observation function respects `IsObservableAddr` when it depends only on non-private cells. -/
def RespectsObservable {O : Type} (obs : (Addr → MemCell) → O) : Prop :=
  ∀ m₁ m₂, (∀ q, IsObservableAddr q → m₁ q = m₂ q) → obs m₁ = obs m₂

theorem observeAllObservable_respects : RespectsObservable observeAllObservable := by
  intro m₁ m₂ h; funext q; exact h q.1 q.2

theorem observeSharedCells_respects (p : D1Params) : RespectsObservable (observeSharedCells p) := by
  intro m₁ m₂ h; funext i
  exact h _ (mem_sharedObservableAddrs_observable (List.get_mem _ i))

theorem observeCoveredOutput_respects (p : D1Params) : RespectsObservable (observeCoveredOutput p) := by
  intro m₁ m₂ h; funext i
  exact h _ (mem_coveredOutputAddrs_observable (List.get_mem _ i))

theorem observeS7Tensors_respects (p : D1Params) : RespectsObservable (observeS7Tensors p) := by
  intro m₁ m₂ h
  apply Prod.ext
  · funext r pos
    have hobs : IsObservableAddr ⟨.global r.val, "output", pos.1 * p.H + pos.2.val⟩ := by
      rintro (h' | h' | h') <;> simp at h'
    simp only [observeS7Tensors, h _ hobs]
  · funext r pos
    have hobs : IsObservableAddr ⟨.global r.val, "recv_buf", pos.1 * p.H + pos.2.val⟩ := by
      rintro (h' | h' | h') <;> simp at h'
    simp only [observeS7Tensors, h _ hobs]

/-! ## 3. Core cell-by-cell agreement between D1 `SingleCall.Post` and TileScale `Post` -/

/-- Any completed Triton-distributed D1 configuration satisfying `SingleCallPost` and any
completed TileScale configuration satisfying `TileScaleAllToAllSingle2D.Post` from the
same initial state `init` agree on every non-private physical address across all `W` ranks. -/
theorem post_observable_cell_eq {p : D1Params} (hH : 0 < p.H) {init : DistState}
    {fT : Config D1PC} {fS : Config TSPC}
    (hPostT : SingleCallPost p init fT)
    (hPostS : VeriTile.Bench.TileScaleAllToAllSingle2D.Post (toTSParams p) init fS)
    {q : Addr} (hobs : IsObservableAddr q) :
    fT.mem.cell q = fS.mem.cell q := by
  obtain ⟨_, _, hOutT, hRecvT, hFrameT⟩ := hPostT
  obtain ⟨_, _, hRecvS, hOutS, _, hFrameS⟩ := hPostS
  have hNotSync : q.region ≠ "sync_flags" := fun h => hobs (Or.inl h)
  have hNotDone : q.region ≠ "done_flags" := fun h => hobs (Or.inr (Or.inl h))
  have hNotMid : q.region ≠ "D1.mid.stream" := fun h => hobs (Or.inr (Or.inr h))
  by_cases hRecv : ∃ s d : Fin p.W, ∃ k < p.count s d * p.H, q = p.recvCell s d k
  · rcases hRecv with ⟨s, d, k, hk, rfl⟩
    have hi : k / p.H < p.count s d := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hj : k % p.H < p.H := Nat.mod_lt k hH
    have hdivmod : k / p.H * p.H + k % p.H = k := by
      have := Nat.div_add_mod k p.H; rw [Nat.mul_comm] at this; exact this
    have hqRecv : p.recvCell s d k =
        VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr d ((s.val * p.M + k / p.H) * p.H + k % p.H) := by
      simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvCell,
        VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr]
      congr 1
      calc s.val * p.M * p.H + k = s.val * p.M * p.H + (k / p.H * p.H + k % p.H) := by rw [hdivmod]
        _ = (s.val * p.M + k / p.H) * p.H + k % p.H := by ring
    have hqSend : p.sendCell s d k =
        VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr s ((p.sendOffset s d + k / p.H) * p.H + k % p.H) := by
      simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendCell,
        VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr]
      congr 1
      calc p.sendOffset s d * p.H + k = p.sendOffset s d * p.H + (k / p.H * p.H + k % p.H) := by rw [hdivmod]
        _ = (p.sendOffset s d + k / p.H) * p.H + k % p.H := by ring
    rw [hqRecv, hRecvT s d (k / p.H) hi ⟨k % p.H, hj⟩, ← hqSend, ← toTSParams_sendCell,
      ← hqRecv, ← toTSParams_recvCell]
    exact (hRecvS s d k hk).symm
  · by_cases hOut : ∃ d s : Fin p.W, ∃ i < p.count s d, ∃ j < p.H,
        q = VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr d ((p.recvOffset d s + i) * p.H + j)
    · rcases hOut with ⟨d, s, i, hi, j, hj, rfl⟩
      have hk : i * p.H + j < p.count s d * p.H := by
        calc i * p.H + j < i * p.H + p.H := Nat.add_lt_add_left hj _
          _ = (i + 1) * p.H := by ring
          _ ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H hi
      have hqOut : VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr d ((p.recvOffset d s + i) * p.H + j) =
          (toTSParams p).outCell d s (i * p.H + j) := by
        rw [toTSParams_outCell]; congr 1; ring
      have hqSend : VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr s ((p.sendOffset s d + i) * p.H + j) =
          (toTSParams p).sendCell s d (i * p.H + j) := by
        rw [toTSParams_sendCell]
        simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendCell,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr]
        congr 1; ring
      rw [hOutT s d i hi ⟨j, hj⟩, hqOut, hqSend]
      exact (hOutS d s (i * p.H + j) hk).symm
    · have hFrameT_eq : fT.mem.cell q = init.cell q := by
        apply hFrameT q
        · intro s d k hk hq; exact hRecv ⟨s, d, k, hk, hq⟩
        · intro d s i hi j hj hq; exact hOut ⟨d, s, i, hi, j, hj, hq⟩
        · intro r hq; exact hNotMid (by rw [hq]; rfl)
      have hNotTouched : ¬ VeriTile.Bench.TileScaleAllToAllSingle2D.IsTouched (toTSParams p) q := by
        rintro (⟨s, d, k, hk, hq⟩ | ⟨d, s, k, hk, hq⟩ | ⟨d, s, hq⟩ | ⟨d, s, hq⟩)
        · exact hRecv ⟨s, d, k, hk, by simpa [toTSParams_recvCell] using hq⟩
        · have hi : k / p.H < p.count s d := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
          have hj : k % p.H < p.H := Nat.mod_lt k hH
          have hdivmod : k / p.H * p.H + k % p.H = k := by
            have := Nat.div_add_mod k p.H; rw [Nat.mul_comm] at this; exact this
          apply hOut
          refine ⟨d, s, k / p.H, hi, k % p.H, hj, ?_⟩
          rw [hq, toTSParams_outCell]
          congr 1
          calc p.recvOffset d s * p.H + k = p.recvOffset d s * p.H + (k / p.H * p.H + k % p.H) := by rw [hdivmod]
            _ = (p.recvOffset d s + k / p.H) * p.H + k % p.H := by ring
        · exact hNotSync (by rw [hq]; rfl)
        · exact hNotDone (by rw [hq]; rfl)
      rw [hFrameT_eq, hFrameS q hNotTouched]

/-! ## 4. V2.2 `DistFrontendSemantics` and `DistSegmentProjection` adapters -/

/-- Parameterized Triton-distributed D1 source descriptor (`all_to_all_single_2d_fixed.py`). -/
structure TritonDistA2ASource where
  params : D1Params
  writes : CellWrites

/-- Parameterized TileScale `all_to_all_single_2d` source descriptor (`all_to_all_single_2d_tilescale.py`),
parameterized by `SyncConfig` so both the real kernel (`defaultSyncConfig`) and negative
variants (`noWaitSyncConfig`, `gpuScopeSyncConfig`) share the same projection interface. -/
structure TileScaleA2ASource where
  params : D1Params
  cfg : VeriTile.Bench.TileScaleAllToAllSingle2D.SyncConfig :=
    VeriTile.Bench.TileScaleAllToAllSingle2D.defaultSyncConfig
  writes : CellWrites

/-- V2.2 distributed frontend semantics for Triton-distributed D1.
**Adequacy boundary:** complete final memories are defined via `SingleCallLaunch`
(adequacy by construction, matching `VeriTile.Equiv.CrossFrontend`). -/
noncomputable def tritonDistA2AFrontend : DistFrontendSemantics TritonDistA2ASource where
  outputs src := sharedObservableAddrs src.params
  complete src s mem :=
    let l := SingleCallLaunch src.params src.writes
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- V2.2 distributed segment projection for Triton-distributed D1. -/
noncomputable def tritonDistA2AProjection :
    DistSegmentProjection (P := D1PC) tritonDistA2AFrontend where
  lower src := some (SingleCallLaunch src.params src.writes)
  adequate src l hl s mem := by cases hl; exact Iff.rfl

/-- V2.2 distributed frontend semantics for TileScale `all_to_all_single_2d`.
**Adequacy boundary:** complete final memories are defined via `launchCfg`
(adequacy by construction, matching `VeriTile.Equiv.CrossFrontend`). -/
noncomputable def tileScaleA2AFrontend : DistFrontendSemantics TileScaleA2ASource where
  outputs src := sharedObservableAddrs src.params
  complete src s mem :=
    let l := VeriTile.Bench.TileScaleAllToAllSingle2D.launchCfg
      (toTSParams src.params) src.cfg src.writes
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- V2.2 distributed segment projection for TileScale `all_to_all_single_2d`. -/
noncomputable def tileScaleA2AProjection :
    DistSegmentProjection (P := TSPC) tileScaleA2AFrontend where
  lower src := some (VeriTile.Bench.TileScaleAllToAllSingle2D.launchCfg
    (toTSParams src.params) src.cfg src.writes)
  adequate src l hl s mem := by cases hl; exact Iff.rfl

/-! ## 5. Headline symbolic multi-rank equivalence theorems (Triton-distributed ≡ TileScale) -/

/-- Pairwise complete-run agreement across all `W` ranks: every completed run of
Triton-distributed D1 and every completed run of TileScale `all_to_all_single_2d`
from the same `SharedInit` state produce identical physical cells on every
non-private address and identical S7 `"output"` / `"recv_buf"` `RankTensor`s,
both satisfying signed S7 `AllToAllV p.compactLayout` and `AllToAllV p.slottedLayout`. -/
theorem triton_tilescale_all_to_all_cell_equiv
    (p : D1Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hInit : SharedInit p.W init)
    (hOrder : ∀ r : Fin p.W,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val))
    {schedT schedS : Schedule} {fT : Config D1PC} {fS : Config TSPC}
    (hrunT : Run (SingleCallLaunch p w) ((SingleCallLaunch p w).initial init) schedT fT)
    (hdoneT : Complete fT)
    (hrunS : Run (VeriTile.Bench.TileScaleAllToAllSingle2D.launch (toTSParams p) w)
      ((VeriTile.Bench.TileScaleAllToAllSingle2D.launch (toTSParams p) w).initial init) schedS fS)
    (hdoneS : Complete fS) :
    (∀ q, IsObservableAddr q → fT.mem.cell q = fS.mem.cell q) ∧
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) fT.mem "output" =
      VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := p.W) (H := p.H) fS.mem "output" ∧
    VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) fT.mem "recv_buf" =
      VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := p.W) (H := p.H) fS.mem "recv_buf" ∧
    AllToAllV p.compactLayout
      (VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) init "send_buf")
      (VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) fT.mem "output") ∧
    AllToAllV p.compactLayout
      (VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) init "send_buf")
      (VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := p.W) (H := p.H) fS.mem "output") ∧
    AllToAllV p.slottedLayout
      (VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) init "send_buf")
      (VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) fT.mem "recv_buf") ∧
    AllToAllV p.slottedLayout
      (VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) init "send_buf")
      (VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := p.W) (H := p.H) fS.mem "recv_buf") := by
  obtain ⟨_, _, _, _, _, _, _, hImplT⟩ :=
    single_call_correct p cap hH w init hInit.1 hOrder
  obtain ⟨_, _, _, _, _, _, _, hImplS, _⟩ :=
    tilescale_all_to_all_single_2d_correct (toTSParams p) (toTSParams_fitsCapacity cap) hH w init hInit.2
  have hPostT := hImplT.2 schedT fT hrunT hdoneT
  have hPostS := hImplS.2 schedS fS hrunS hdoneS
  have hCell : ∀ q, IsObservableAddr q → fT.mem.cell q = fS.mem.cell q :=
    fun q hobs => post_observable_cell_eq hH hPostT hPostS hobs
  have hOutEq :
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) fT.mem "output" =
      VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := p.W) (H := p.H) fS.mem "output" := by
    rw [← tensor_eq]
    funext r pos
    have hobs : IsObservableAddr ⟨.global r.val, "output", pos.1 * p.H + pos.2.val⟩ := by
      rintro (h | h | h) <;> simp at h
    simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor, hCell _ hobs]
  have hRecvEq :
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor (W := p.W) (H := p.H) fT.mem "recv_buf" =
      VeriTile.Bench.TileScaleAllToAllSingle2D.tensor (W := p.W) (H := p.H) fS.mem "recv_buf" := by
    rw [← tensor_eq]
    funext r pos
    have hobs : IsObservableAddr ⟨.global r.val, "recv_buf", pos.1 * p.H + pos.2.val⟩ := by
      rintro (h | h | h) <;> simp at h
    simp only [VeriTile.Bench.MoeAllToAllSingle2D.Layout.tensor, hCell _ hobs]
  exact ⟨hCell, hOutEq, hRecvEq, hPostT.1, by rw [← hOutEq]; exact hPostT.1,
    hPostT.2.1, by rw [← hRecvEq]; exact hPostT.2.1⟩

/-- Signed V0.1 `DistEquiv` between Triton-distributed D1 and TileScale `all_to_all_single_2d`
for EVERY observation function `obs` that respects `IsObservableAddr`. -/
theorem triton_tilescale_all_to_all_distEquiv_of_respects
    (p : D1Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hInit : SharedInit p.W init)
    (hOrder : ∀ r : Fin p.W,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val))
    {O : Type} (obs : (Addr → MemCell) → O) (hResp : RespectsObservable obs) :
    DistEquiv (SingleCallLaunch p w)
      (VeriTile.Bench.TileScaleAllToAllSingle2D.launch (toTSParams p) w) init obs := by
  obtain ⟨_, _, _, _, _, _, hCompT, _⟩ :=
    single_call_correct p cap hH w init hInit.1 hOrder
  obtain ⟨_, _, _, _, _, _, hCompS, _, _⟩ :=
    tilescale_all_to_all_single_2d_correct (toTSParams p) (toTSParams_fitsCapacity cap) hH w init hInit.2
  intro out
  constructor
  · rintro ⟨schedT, fT, hrunT, hdoneT, rfl⟩
    obtain ⟨schedS, fS, hrunS, hdoneS, _⟩ := hCompS
    have hCell := (triton_tilescale_all_to_all_cell_equiv p cap hH w init hInit hOrder
      hrunT hdoneT hrunS hdoneS).1
    exact ⟨schedS, fS, hrunS, hdoneS, (hResp _ _ hCell).symm⟩
  · rintro ⟨schedS, fS, hrunS, hdoneS, rfl⟩
    obtain ⟨schedT, fT, hrunT, hdoneT, _⟩ := hCompT
    have hCell := (triton_tilescale_all_to_all_cell_equiv p cap hH w init hInit hOrder
      hrunT hdoneT hrunS hdoneS).1
    exact ⟨schedT, fT, hrunT, hdoneT, hResp _ _ hCell⟩

/-- V2.2 `DistCrossFrontendEquiv` between `tritonDistA2AProjection` and
`tileScaleA2AProjection` on the shared multi-rank observable address list
`sharedObservableAddrs p` (all covered `"output"` and `"recv_buf"` cells across all `W` ranks). -/
theorem triton_tilescale_all_to_all_crossFrontendEquiv
    (p : D1Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hInit : SharedInit p.W init)
    (hOrder : ∀ r : Fin p.W,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨p, w⟩ ⟨p, VeriTile.Bench.TileScaleAllToAllSingle2D.defaultSyncConfig, w⟩ init := by
  obtain ⟨_, _, _, _, _, _, hCompT, _⟩ :=
    single_call_correct p cap hH w init hInit.1 hOrder
  obtain ⟨_, _, _, _, _, _, hCompS, _, _⟩ :=
    tilescale_all_to_all_single_2d_correct (toTSParams p) (toTSParams_fitsCapacity cap) hH w init hInit.2
  obtain ⟨schedT, fT, hrunT, hdoneT, _⟩ := hCompT
  obtain ⟨schedS, fS, hrunS, hdoneS, _⟩ := hCompS
  exact ⟨SingleCallLaunch p w,
    VeriTile.Bench.TileScaleAllToAllSingle2D.launch (toTSParams p) w,
    rfl, rfl, rfl,
    ⟨fT.mem.cell, schedT, fT, hrunT, hdoneT, rfl⟩,
    ⟨fS.mem.cell, schedS, fS, hrunS, hdoneS, rfl⟩,
    triton_tilescale_all_to_all_distEquiv_of_respects p cap hH w init hInit hOrder
      (observeSharedCells p) (observeSharedCells_respects p)⟩

/-- Headline symbolic multi-rank equivalence bundle for Triton-distributed D1 ≡ TileScale
`all_to_all_single_2d`: combines `Safe`, `DRF`, `CanCompleteFromEveryPrefix`, `Completes`,
`ImplementsAll`, V0.1 `DistEquiv` (on all non-private physical addresses, shared payload cells,
covered outputs, and S7 `RankTensor`s), and V2.2 `DistCrossFrontendEquiv`. -/
theorem triton_tilescale_all_to_all_equiv_bundle
    (p : D1Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hInit : SharedInit p.W init)
    (hOrder : ∀ r : Fin p.W,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch p w
    let lS := VeriTile.Bench.TileScaleAllToAllSingle2D.launch (toTSParams p) w
    Safe lT init ∧ Safe lS init ∧
    CanCompleteFromEveryPrefix lT init ∧ CanCompleteFromEveryPrefix lS init ∧
    Completes lT init ∧ Completes lS init ∧
    ImplementsAll lT init (SingleCallPost p init) ∧
    ImplementsAll lS init (VeriTile.Bench.TileScaleAllToAllSingle2D.Post (toTSParams p) init) ∧
    DistEquiv lT lS init observeAllObservable ∧
    DistEquiv lT lS init (observeSharedCells p) ∧
    DistEquiv lT lS init (observeCoveredOutput p) ∧
    DistEquiv lT lS init (observeS7Tensors p) ∧
    DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨p, w⟩ ⟨p, VeriTile.Bench.TileScaleAllToAllSingle2D.defaultSyncConfig, w⟩ init := by
  obtain ⟨_, _, _, _, _, hEveryT, hCompT, hImplT⟩ :=
    single_call_correct p cap hH w init hInit.1 hOrder
  obtain ⟨_, hSafeS, _, _, _, hEveryS, hCompS, hImplS, _⟩ :=
    tilescale_all_to_all_single_2d_correct (toTSParams p) (toTSParams_fitsCapacity cap) hH w init hInit.2
  exact ⟨hImplT.1, hSafeS, hEveryT, hEveryS, hCompT, hCompS, hImplT, hImplS,
    triton_tilescale_all_to_all_distEquiv_of_respects p cap hH w init hInit hOrder
      observeAllObservable observeAllObservable_respects,
    triton_tilescale_all_to_all_distEquiv_of_respects p cap hH w init hInit hOrder
      (observeSharedCells p) (observeSharedCells_respects p),
    triton_tilescale_all_to_all_distEquiv_of_respects p cap hH w init hInit hOrder
      (observeCoveredOutput p) (observeCoveredOutput_respects p),
    triton_tilescale_all_to_all_distEquiv_of_respects p cap hH w init hInit hOrder
      (observeS7Tensors p) (observeS7Tensors_respects p),
    triton_tilescale_all_to_all_crossFrontendEquiv p cap hH w init hInit hOrder⟩

/-! ## 6. Axiom and trust-assumption audits -/

#axiomsClean post_observable_cell_eq
#axiomsClean triton_tilescale_all_to_all_cell_equiv
#axiomsClean triton_tilescale_all_to_all_distEquiv_of_respects
#axiomsClean triton_tilescale_all_to_all_crossFrontendEquiv
#axiomsClean triton_tilescale_all_to_all_equiv_bundle

/--
info: Trust assumptions used by post_observable_cell_eq:
  none
-/
#guard_msgs in #print_trust_assumptions post_observable_cell_eq

/--
info: Trust assumptions used by triton_tilescale_all_to_all_crossFrontendEquiv:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions triton_tilescale_all_to_all_crossFrontendEquiv

/--
info: Trust assumptions used by triton_tilescale_all_to_all_equiv_bundle:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions triton_tilescale_all_to_all_equiv_bundle

end VeriTile.Bench.Equiv.MoeAllToAll
