import bench.tilelang.deepep_v1.Kernels
import bench.tilelang.deepep_v1.ParametricRing
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # DeepEP v1 K25/K26 Parametric S4 Link & Relaxed Multi-Channel Chunked Contracts (`#2610`)

This standalone module addresses `#2610` Part 2 for **K25** (`dispatch_main`, `DD:270-516`) and
**K26** (`cached_dispatch_main`, `DD:547-747`) in four parts:

1. **Source-range bounds predicate (`SourceBounded P`):**
   Captures the pinned source domain (`buffer.py:57`, `DD:261`, `DD:377`) where `#2613` is more
   general than the pinned TileScale kernel (`0 < numRanks ≤ 8`, `topK ≤ 32`, and exact block
   expert divisibility `numRanks ∣ numExperts`), and proves unique block expert ownership
   `d.val = e.val / numLocalExperts` for every `e : Fin P.numExperts`.
2. **Proved event-kind / memory-order link from `ParametricRing.ringLaunch` (K25 & K26) to `Kernels.lean`:**
   Proves that for every symbolic `P : DispatchParams` and every `S : RingSchema`, every S4
   `Event` emitted by `ringSenderNext`, `ringRecvNext`, `parametricDispatchLaunch`, and
   `parametricCachedDispatchLaunch` (and every event recorded along any `Run` in `f.history`)
   satisfies `RingEventBackedByKernels`:
   - For every atomic access and blocking wait, the predicate fixes the event's kind and memory
     order against the corresponding `Kernels.lean` primitive-lowering theorems
     (`dispatch_offset_store_lower`, `dispatch_offset_wait_ne_lower`,
     `dispatch_offset_ld_repaired_lower`, `dispatch_tail_release_lower`,
     `dispatch_tail_acquire_lower`, `dispatch_head_wait_ge_lower`,
     `dispatch_head_store_repaired_lower`, plus the negative-control modes
     `dispatch_head_store_unrepaired_lower` for G2(a) and `dispatch_offset_ld_unmodified_lower`
     for A7), while leaving addresses `p` and source call sites unlinked.
   - For plain loads and stores, `plainPutWarpStore` and `plainPutWarpLoad` match only the
     `.plain` access shape of `Rows.TileScale.«put_warp».instantiate` (with `src = dst = p`),
     without tying those accesses to a source call site or distinct `src`/`dst` addresses.
     In particular, `send_head` stores (`sSendHead`, `DD:346-349`), `rank_prefix_matrix` loads
     (`rLdRankPrefix`, `DD:425`), and `recv_channel_offset` stores (`rStRecvChOff`, `DD:437-438`)
     are ordinary tensor accesses in the source (not `T.put_warp` calls), and `Kernels.lean` has
     no separate tensor load/store lowering lemma for them; the same `.plain` shape match applies
     to ring-slot reads/writes (`sWriteField`, `rLdField`, and the corresponding `#2613`
     `ringSenderNext`/`ringRecvNext` slot accesses).
   **Honest transcription boundary:** `RingEventBackedByKernels` checks each event's kind and
   memory order (catching scope/order mismatches on atomic and wait events) while leaving
   addresses, source call sites, and full AST-to-S4 translation of the Python source (`#1606`)
   unlinked.
3. **Relaxing the fixed source parameters of K25 & K26 (`ExtendedDispatchParams`):**
   Generalizes `DispatchParams` with unrestricted symbolic:
   - `numChannels : Nat` (`1 ≤ numChannels`, relaxing `num_sms = 2` / single channel; contiguous
     ceildiv channel slices matching `DD:320-325` and `DD:590-594`),
   - `hidden : Nat` (`1 ≤ hidden`, relaxing `hidden = 1`, with real tensor
     `payloadH : Fin numRanks → Fin numTokens → Fin hidden → ℝ`),
   - `chunk : Nat` (`1 ≤ chunk ∧ chunk ≤ ringCap`, relaxing `num_max_send_tokens = 1` and
     one-token-per-head-update: sender waits for room `(b + 1) * chunk - ringCap` before chunk `b`
     and publishes one release tail per chunk; receiver drains up to `chunk` tokens per tail
     acquire and emits one release head store per chunk),
   - explicit receiver read of `rank_prefix_matrix[s - 1, d]` (`DD:425, 441, 667, 683`, `0` when
     `s = 0`), adding `rank_offset + channel_start_offset` to compute destination output rows,
   - explicit receiver store of `recv_channel_offset[s, c]` (`DD:437-438, 679-680`),
   - explicit sender store of `send_head[t, d]` (`DD:346-349, 615-618`: channel-local routed index
     or `-1` for unrouted tokens).
   Proves unconditional, kernel-checked N-agent S4 `SoundLaunch`, `DRF`, `¬ Fault`,
   `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` (including frozen `MoEDispatch`
   on every hidden coordinate `h : Fin hidden`, `recv_src_idx`, `recv_topk_idx` / `recv_topk_weights`,
   `recv_channel_offset`, `send_head`, and cached-metadata frame preservation for K26), with zero
   `CountingEdge`s, zero `sorry`, and zero custom axioms.
4. **Specialization, single-change negative controls, and non-vacuity witness:**
   - Proves that at `numChannels = 1, hidden = 1, chunk = 1`, `ExtendedDispatchParams` recovers
     `DispatchParams`'s exact `MoEDispatch` and K25/K26 outputs.
   - Proves single-change negative controls for the newly modeled mechanisms: corrupted
     `rank_prefix_matrix` breaks `MoEDispatch` output placement; dropped chunk room wait
     (`roomWait := false`) breaks `DRF` (`¬ DRF`).
   - Exhibits a concrete non-vacuity witness at
     `numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2` (with `numTokens = 6`
     exercising multi-channel partitioning and chunked ring wrap-around), discharging every premise
     and exhibiting complete runs for both extended K25 and extended K26.

## Remaining Fixed / Idealized Aspects (Disclosed Honestly)
Even after relaxing `numChannels`, `hidden`, `chunk`, `rank_prefix_matrix`, `recv_channel_offset`,
and `send_head`, the following aspects of the pinned `9ba8a605` Python source remain idealized:
- One sender warp-group agent and one receiver warp-group agent per `(channel, src, dst)` triple
  (no intra-CTA multi-warp `T.sync_threads` interleaving or K26 `T.shuffle_elect(96)` multi-thread
  duplicate stores at `numRanks ∈ {2, 4}`);
- Receiver drains exact sender chunk boundaries `min ((b + 1) * chunk) rem` per tail acquire rather
  than arbitrary dynamic coalescing across multiple chunks (`tail - head`);
- Monotonic `Nat` counters and `k + 1` offset sentinel encoding instead of `int32` and `-k - 1`;
- Exact real (`ℝ`) payloads rather than BF16 rounding;
- Full AST-to-S4 lowering from admitted TileScale Python IR (`#1606`) remains open. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.ParametricLink

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1
open VeriTile.Bench.TileScaleDeepEPV1.Parametric

local instance (c : Cmp) (v n : Nat) : Decidable (c.holds v n) := by
  cases c <;> simp only [Cmp.holds] <;> infer_instance

/-! ## 1. Source-Range Bounds Predicate (`SourceBounded`) -/

/-- Source-range bounds matching the pinned TileScale DeepEP v1 intranode kernel
(`buffer.py:57`: `num_ranks ≤ 8`; `DD:377`: `lane_id < num_topk` so `top_k ≤ 32`; `DD:261`:
exact block partition `num_local_experts = num_experts // num_ranks`). -/
structure SourceBounded (P : DispatchParams) : Prop where
  numRanksPos : 0 < P.numRanks
  numRanksLe8 : P.numRanks ≤ 8
  topKLe32 : P.topK ≤ 32
  expertsDiv : P.numRanks ∣ P.numExperts

/-- Under `SourceBounded P`, `P.numRanks * P.numLocalExperts = P.numExperts`. -/
theorem SourceBounded.numLocalExperts_mul (P : DispatchParams) (h : SourceBounded P) :
    P.numRanks * P.numLocalExperts = P.numExperts := by
  unfold DispatchParams.numLocalExperts
  exact Nat.mul_div_cancel' h.expertsDiv

/-- Under `SourceBounded P`, any rank `d` owning expert `e` has `d.val = e.val / P.numLocalExperts`. -/
theorem SourceBounded.owner_val_eq_div (P : DispatchParams) (h : SourceBounded P)
    (e : Fin P.numExperts) (d : Fin P.numRanks) (ho : P.ownsExpert d e) :
    d.val = e.val / P.numLocalExperts := by
  have hMul := h.numLocalExperts_mul
  have hLocPos : 0 < P.numLocalExperts := by
    by_contra h0
    have hZ : P.numLocalExperts = 0 := Nat.eq_zero_of_not_pos h0
    rw [hZ, Nat.mul_zero] at hMul
    have := e.isLt
    omega
  rcases ho with ⟨hLo, hHi⟩
  have hDivMod := Nat.div_add_mod e.val P.numLocalExperts
  rw [Nat.mul_comm] at hDivMod
  have hModLt := Nat.mod_lt e.val hLocPos
  have h1 : d.val * P.numLocalExperts ≤ e.val / P.numLocalExperts * P.numLocalExperts + e.val % P.numLocalExperts := by
    omega
  have h2 : e.val / P.numLocalExperts * P.numLocalExperts + e.val % P.numLocalExperts < (d.val + 1) * P.numLocalExperts := by
    omega
  have hLe : d.val ≤ e.val / P.numLocalExperts := by
    by_contra hlt
    have hgt : e.val / P.numLocalExperts + 1 ≤ d.val := by omega
    have hMulLe := Nat.mul_le_mul_right P.numLocalExperts hgt
    rw [Nat.add_mul, Nat.one_mul] at hMulLe
    omega
  have hGe : e.val / P.numLocalExperts ≤ d.val := by
    by_contra hlt
    have hgt : d.val + 1 ≤ e.val / P.numLocalExperts := by omega
    have hMulLe := Nat.mul_le_mul_right P.numLocalExperts hgt
    omega
  omega

/-- Under `SourceBounded P`, every expert `e : Fin P.numExperts` is owned by a **unique** rank
`d : Fin P.numRanks` (namely `⟨e.val / P.numLocalExperts, _⟩`). -/
theorem SourceBounded.existsUnique_owner (P : DispatchParams) (h : SourceBounded P)
    (e : Fin P.numExperts) :
    ∃! d : Fin P.numRanks, P.ownsExpert d e := by
  have hMul := h.numLocalExperts_mul
  have hLocPos : 0 < P.numLocalExperts := by
    by_contra h0
    have hZ : P.numLocalExperts = 0 := Nat.eq_zero_of_not_pos h0
    rw [hZ, Nat.mul_zero] at hMul
    have := e.isLt
    omega
  have hDivLt : e.val / P.numLocalExperts < P.numRanks := by
    rw [Nat.div_lt_iff_lt_mul hLocPos, Nat.mul_comm, Nat.mul_comm P.numLocalExperts, hMul]
    exact e.isLt
  refine ⟨⟨e.val / P.numLocalExperts, hDivLt⟩, ?_, ?_⟩
  · have hDM := Nat.div_add_mod e.val P.numLocalExperts
    have hML := Nat.mod_lt e.val hLocPos
    refine ⟨?_, ?_⟩
    · dsimp only
      rw [Nat.mul_comm]
      omega
    · dsimp only
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (e.val / P.numLocalExperts)]
      omega
  · intro d' ho'
    exact Fin.ext (SourceBounded.owner_val_eq_div P h e d' ho')

/-- The concrete two-rank fixture in `ParametricDispatchContract.lean` satisfies `SourceBounded`. -/
theorem twoRankFixtureParams_sourceBounded : SourceBounded twoRankFixtureParams where
  numRanksPos := by decide
  numRanksLe8 := by decide
  topKLe32 := by decide
  expertsDiv := ⟨1, rfl⟩

/-! ## 2. Event-Level Link from `ParametricRing.ringLaunch` (K25 & K26) to `Kernels.lean` -/

section KernelsLink

open VeriTile.Dist.Primitive VeriTile.TileLang.Scale

/-- Event-kind and memory-order backing predicate linking an S4 `Event` to the primitive-lowering
theorems in `bench/tilelang/deepep_v1/Kernels.lean`. Every constructor quantifies over the address
`p` (leaving addresses and source call sites unlinked). For atomic accesses and waits, each
constructor fixes the event kind and memory order against the corresponding `Mem.lower` or
`Comm.lowerWait` equality (and for the blocking tail-acquire wait, `acquireOf?` agreement and
`SyncEdge` pairing with `dispatch_tail_acquire_lower` / `dispatch_tail_release_lower`). For plain
loads and stores, `plainPutWarpStore` and `plainPutWarpLoad` match only the `.plain` access shape
of `Rows.TileScale.«put_warp».instantiate` (called with `src = dst = p`), including both ring-slot
accesses (`sWriteField`, `rLdField`, `#2613` slot steps) and ordinary tensor accesses in the
source (`sSendHead` at `DD:346-349`, `rLdRankPrefix` at `DD:425`, `rStRecvChOff` at `DD:437-438`,
which are not `T.put_warp` calls and have no separate lowering lemma in `Kernels.lean`). -/
inductive RingEventBackedByKernels (v : RingVariant) : Event → Prop where
  | offsetStore (p : Addr)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed" { args with cells := [p] } =
          some (.lanes [[.access .store p (.atomic .sys .relaxed)]])) :
      RingEventBackedByKernels v (.access .store p (.atomic .sys .relaxed))
  | offsetWaitNe (p : Addr)
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire" { args with word := p, value := 0 } =
          some (.events [.wait (.word p) .ne 0 (.atomic .sys .acquire)])) :
      RingEventBackedByKernels v (.wait (.word p) .ne 0 (.atomic .sys .acquire))
  | offsetLdRepaired (p : Addr)
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile" { args with cells := [p] } =
          some (.lanes [[.access .load p (.atomic .sys .relaxed)]])) :
      RingEventBackedByKernels v (.access .load p (.atomic .sys .relaxed))
  | offsetLdUnmodified (p : Addr)
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile" { args with cells := [p] } =
          some (.lanes [[.access .load p (.atomic .gpu .relaxed)]])) :
      RingEventBackedByKernels v (.access .load p (.atomic .gpu .relaxed))
  | plainPutWarpStore (src p : Addr)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate { args with src := [src], dst := [p] } =
          some (.lanes [[.access .load src .plain, .access .store p .plain]])) :
      RingEventBackedByKernels v (.access .store p .plain)
  | plainPutWarpLoad (p dst : Addr)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate { args with src := [p], dst := [dst] } =
          some (.lanes [[.access .load p .plain, .access .store dst .plain]])) :
      RingEventBackedByKernels v (.access .load p .plain)
  | tailRelease (p : Addr)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release" { args with cells := [p] } =
          some (.lanes [[.access .store p (.atomic .sys .release)]])) :
      RingEventBackedByKernels v (.access .store p (.atomic .sys .release))
  | tailAcquireWait (p : Addr) (n : Nat)
      (hPollLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "acquire" { args with cells := [p] } =
          some (.lanes [[.access .load p (.atomic .sys .acquire)]]))
      (hAcqEq : (Event.wait (.word p) .ge n (.atomic .sys .acquire)).acquireOf? =
        (Event.access .load p (.atomic .sys .acquire)).acquireOf?)
      (hSync : ∀ reach q a b,
        SyncEdge reach q
          (a, .access .store p (.atomic .sys .release))
          (b, .wait (.word p) .ge n (.atomic .sys .acquire)))
      (hWaitLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire" { args with word := p, value := n } =
          some (.events [.wait (.word p) .ge n (.atomic .sys .acquire)])) :
      RingEventBackedByKernels v (.wait (.word p) .ge n (.atomic .sys .acquire))
  | headWaitGe (p : Addr) (n : Nat)
      (hLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire" { args with word := p, value := n } =
          some (.events [.wait (.word p) .ge n (.atomic .sys .acquire)])) :
      RingEventBackedByKernels v (.wait (.word p) .ge n (.atomic .sys .acquire))
  | headStoreRepaired (p : Addr)
      (hMode : v.headMode = .atomic .sys .release)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release" { args with cells := [p] } =
          some (.lanes [[.access .store p (.atomic .sys .release)]])) :
      RingEventBackedByKernels v (.access .store p (.atomic .sys .release))
  | headStoreUnrepaired (p : Addr)
      (hMode : v.headMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed" { args with cells := [p] } =
          some (.lanes [[.access .store p (.atomic .sys .relaxed)]])) :
      RingEventBackedByKernels v (.access .store p (.atomic .sys .relaxed))

/-- Variant admissibility predicate for the `Kernels.lean` lowering link: covers `repairedRingVariant`,
`unrepairedHeadModeRingVariant` (G2(a)), `unmodifiedOffsetLdRingVariant` (A7), and all other
protocol variants in `ParametricRing.lean`. -/
def SupportedRingVariantModes (v : RingVariant) : Prop :=
  (v.headMode = .atomic .sys .release ∨ v.headMode = .atomic .sys .relaxed) ∧
  (v.offsetLdMode = .atomic .sys .relaxed ∨ v.offsetLdMode = .atomic .gpu .relaxed)

theorem repairedRingVariant_supported : SupportedRingVariantModes repairedRingVariant :=
  ⟨Or.inl rfl, Or.inl rfl⟩

theorem unrepairedHeadModeRingVariant_supported :
    SupportedRingVariantModes unrepairedHeadModeRingVariant :=
  ⟨Or.inr rfl, Or.inl rfl⟩

theorem unmodifiedOffsetLdRingVariant_supported :
    SupportedRingVariantModes unmodifiedOffsetLdRingVariant :=
  ⟨Or.inl rfl, Or.inr rfl⟩

private theorem put_warp_singleton_lower (args : Args) (src dst : Addr) :
    Rows.TileScale.«put_warp».instantiate { args with src := [src], dst := [dst] } =
      some (.lanes [[.access .load src .plain, .access .store dst .plain]]) := by
  simpa using dispatch_put_warp_lower { args with src := [src], dst := [dst] } rfl

/-- **Sender event-level link to `Kernels.lean`:** for every `S : RingSchema` and `v : RingVariant`,
every emission of `ringSenderNext S v s d a pc` is singleton and satisfies
`RingEventBackedByKernels v`. For atomic accesses and waits this fixes kind and memory order only
(`dispatch_offset_store_lower`, `dispatch_head_wait_ge_lower`, `dispatch_tail_release_lower`).
Plain slot accesses are matched only by the `.plain` shape of `dispatch_put_warp_lower`. -/
theorem ringSenderNext_backed_by_kernels (S : RingSchema) (v : RingVariant)
    (s d : Fin S.numRanks) (a : Agent) (pc : RingPC)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → RingPC)
    (heq : ringSenderNext S v s d a pc = .emitGroup h t k) :
    t = [] ∧ RingEventBackedByKernels v h.event := by
  cases pc with
  | sStartOff =>
    simp [ringSenderNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .offsetStore (startOff s.val d.val) (fun args => dispatch_offset_store_lower args _)⟩
  | sEndOff =>
    simp [ringSenderNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .offsetStore (endOff s.val d.val) (fun args => dispatch_offset_store_lower args _)⟩
  | sWaitHead rnd =>
    simp [ringSenderNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .headWaitGe (headAddr s.val d.val) (rnd + 1 - S.ringCap)
      (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | sWriteField rnd f =>
    simp only [ringSenderNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .plainPutWarpStore (S.slotAddr s.val d.val (rnd % S.ringCap) ⟨f, hf⟩)
        (S.slotAddr s.val d.val (rnd % S.ringCap) ⟨f, hf⟩)
        (fun args => put_warp_singleton_lower args _ _)⟩
    · simp only [dif_neg hf] at heq; cases heq
  | sTail rnd =>
    simp only [ringSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .tailRelease (tailAddr s.val d.val) (fun args => dispatch_tail_release_lower args _)⟩
  | _ => simp [ringSenderNext] at heq

/-- **Receiver event-level link to `Kernels.lean`:** for every `S : RingSchema` and supported
`v : RingVariant`, every emission of `ringRecvNext S v s d a pc` is singleton and satisfies
`RingEventBackedByKernels v`. For atomic accesses and waits this fixes kind and memory order only
(`dispatch_offset_wait_ne_lower`, `dispatch_offset_ld_repaired_lower` /
`dispatch_offset_ld_unmodified_lower`, `dispatch_tail_acquire_lower` + `dispatch_tail_wait_syncEdge`,
`dispatch_head_store_repaired_lower` / `dispatch_head_store_unrepaired_lower`). Plain slot accesses
are matched only by the `.plain` shape of `dispatch_put_warp_lower`. -/
theorem ringRecvNext_backed_by_kernels (S : RingSchema) (v : RingVariant)
    (hv : SupportedRingVariantModes v)
    (s d : Fin S.numRanks) (a : Agent) (pc : RingPC)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → RingPC)
    (heq : ringRecvNext S v s d a pc = .emitGroup h t k) :
    t = [] ∧ RingEventBackedByKernels v h.event := by
  cases pc with
  | rWaitStart =>
    simp [ringRecvNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .offsetWaitNe (startOff s.val d.val) (fun args => dispatch_offset_wait_ne_lower args _)⟩
  | rLdStart =>
    simp [ringRecvNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.2 with hRep | hUnmod
    · refine ⟨rfl, ?_⟩
      change RingEventBackedByKernels v (.access .load (startOff s.val d.val) v.offsetLdMode)
      rw [hRep]
      exact .offsetLdRepaired (startOff s.val d.val) hRep
        (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨rfl, ?_⟩
      change RingEventBackedByKernels v (.access .load (startOff s.val d.val) v.offsetLdMode)
      rw [hUnmod]
      exact .offsetLdUnmodified (startOff s.val d.val) hUnmod
        (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rWaitEnd off =>
    simp [ringRecvNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .offsetWaitNe (endOff s.val d.val) (fun args => dispatch_offset_wait_ne_lower args _)⟩
  | rLdEnd off =>
    simp [ringRecvNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.2 with hRep | hUnmod
    · refine ⟨rfl, ?_⟩
      change RingEventBackedByKernels v (.access .load (endOff s.val d.val) v.offsetLdMode)
      rw [hRep]
      exact .offsetLdRepaired (endOff s.val d.val) hRep
        (fun args => dispatch_offset_ld_repaired_lower args _)
    · refine ⟨rfl, ?_⟩
      change RingEventBackedByKernels v (.access .load (endOff s.val d.val) v.offsetLdMode)
      rw [hUnmod]
      exact .offsetLdUnmodified (endOff s.val d.val) hUnmod
        (fun args => dispatch_offset_ld_unmodified_lower args _)
  | rWaitTail off rem rnd =>
    simp [ringRecvNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    exact ⟨rfl, .tailAcquireWait (tailAddr s.val d.val) (rnd + 1)
      (fun args => dispatch_tail_acquire_lower args _)
      rfl
      (fun reach q a' b' => dispatch_tail_wait_syncEdge reach (tailAddr s.val d.val) q (rnd + 1) a' b')
      (fun args => dispatch_head_wait_ge_lower args _ _)⟩
  | rLdField off rem rnd f =>
    simp only [ringRecvNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .plainPutWarpLoad (S.slotAddr s.val d.val (rnd % S.ringCap) ⟨f, hf⟩)
        (S.outAddr d.val (off + rnd) ⟨f, hf⟩)
        (fun args => put_warp_singleton_lower args _ _)⟩
    · simp only [dif_neg hf] at heq; cases heq
  | rStOut off rem rnd f val =>
    simp only [ringRecvNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      exact ⟨rfl, .plainPutWarpStore (S.slotAddr s.val d.val (rnd % S.ringCap) ⟨f, hf⟩)
        (S.outAddr d.val (off + rnd) ⟨f, hf⟩)
        (fun args => put_warp_singleton_lower args _ _)⟩
    · simp only [dif_neg hf] at heq; cases heq
  | rStHead off rem rnd =>
    simp [ringRecvNext] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    rcases hv.1 with hRep | hUnrep
    · refine ⟨rfl, ?_⟩
      change RingEventBackedByKernels v (.access .store (headAddr s.val d.val) v.headMode)
      rw [hRep]
      exact .headStoreRepaired (headAddr s.val d.val) hRep
        (fun args => dispatch_head_store_repaired_lower args _)
    · refine ⟨rfl, ?_⟩
      change RingEventBackedByKernels v (.access .store (headAddr s.val d.val) v.headMode)
      rw [hUnrep]
      exact .headStoreUnrepaired (headAddr s.val d.val) hUnrep
        (fun args => dispatch_head_store_unrepaired_lower args _)
  | _ => simp [ringRecvNext] at heq

/-- **Whole-launch event-level link to `Kernels.lean`:** every emission of `(ringLaunch S v).program`
for any `S : RingSchema` and supported `v : RingVariant` is singleton and backed by `Kernels.lean`. -/
theorem ringLaunch_emit_backed_by_kernels (S : RingSchema) (v : RingVariant)
    (hv : SupportedRingVariantModes v) (a : Agent) (pc : RingPC) (σ : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → RingPC)
    (heq : ((ringLaunch S v).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧ RingEventBackedByKernels v h.event := by
  dsimp [ringLaunch, ringProgram] at heq
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at heq
  | group c g =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp at heq
    | cons x xs =>
      cases xs with
      | cons _ _ => simp at heq
      | nil =>
        cases x with
        | zero =>
          by_cases hr : r < S.numRanks
          · by_cases hg : g < S.numRanks
            · simp [hr, hg] at heq
              exact ringSenderNext_backed_by_kernels S v ⟨r, hr⟩ ⟨g, hg⟩ _ pc h t k heq
            · simp [hr, hg] at heq
          · simp [hr] at heq
        | succ x' =>
          cases x' with
          | zero =>
            by_cases hr : r < S.numRanks
            · by_cases hg : g < S.numRanks
              · simp [hr, hg] at heq
                exact ringRecvNext_backed_by_kernels S v hv ⟨g, hg⟩ ⟨r, hr⟩ _ pc h t k heq
              · simp [hr, hg] at heq
            · simp [hr] at heq
          | succ _ => simp at heq

/-- **Run-level history link to `Kernels.lean`:** along EVERY reachable `Run` of `ringLaunch S v`
(for arbitrary `S : RingSchema`, supported `v : RingVariant`, and initial state `σ₀`), every event
occurring in `f.history` satisfies `RingEventBackedByKernels v`. -/
theorem ringLaunch_run_history_backed_by_kernels (S : RingSchema) (v : RingVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config RingPC)
    (hRun : Run (ringLaunch S v) ((ringLaunch S v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) → RingEventBackedByKernels v e := by
  let Inv (c : Config RingPC) : Prop :=
    c.pending = [] ∧
    (∀ b h t k, c.pc b = some (.waiting h t k) → t = [] ∧ RingEventBackedByKernels v h.event) ∧
    (∀ x ∈ c.history, ∀ a e, x.event? = some (a, e) → RingEventBackedByKernels v e)
  have hInit : Inv ((ringLaunch S v).initial σ₀) := by
    refine ⟨rfl, ?_, fun x hx => by cases hx⟩
    intro b h t k hp
    simp only [Launch.initial, ringLaunch] at hp
    match b with
    | .group ⟨s, [0]⟩ d => simp at hp
    | .group ⟨d, [1]⟩ s => simp at hp
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ | .group ⟨_, (_ + 2) :: []⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp
  have hStep : ∀ {u w : Config RingPC} {ch : Choice}, Inv u → step (ringLaunch S v) u ch w → Inv w := by
    intro u w ch ⟨hPend, hWait, hHist⟩ hst
    cases hst with
    | @segment a pc seg mem atPC =>
      refine ⟨hPend, ?_, ?_⟩
      · intro b h t k hp
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hp
          cases hn : ((ringLaunch S v).program b).next pc u.mem with
          | finish => simp [hn, Next.cursor] at hp
          | emitGroup h' t' k' =>
            simp [hn, Next.cursor] at hp
            rcases hp with ⟨rfl, rfl, _⟩
            exact ringLaunch_emit_backed_by_kernels S v hv b pc u.mem h' t' k' hn
        · simp only [Function.update_of_ne hb] at hp
          exact hWait b h t k hp
      · intro x hx a' e' he
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx a' e' he
        · cases he
    | @fire a h t k final values atPC owned events =>
      obtain ⟨rfl, hBack⟩ := hWait a h t k atPC
      cases events with
      | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
        cases frest
        have hPend' : pend = [] := by
          cases f1 with
          | initiate _ _ _ => cases hBack
          | _ => exact hPend
        refine ⟨hPend', ?_, ?_⟩
        · intro b h' t' k' hp
          by_cases hb : b = a
          · subst hb; simp at hp
          · simp only [Function.update_of_ne hb] at hp; exact hWait b h' t' k' hp
        · intro x hx a' e' he
          rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hHist x hx a' e' he
          · simp [Occurrence.event?] at he
            rcases he with ⟨_, rfl⟩
            exact hBack
    | @deliver pre post o _ _ hEq =>
      rw [hPend] at hEq; cases pre <;> cases hEq
  have hGo : ∀ {u w : Config RingPC} {cs : Schedule},
      Run (ringLaunch S v) u cs w → Inv u → Inv w := by
    intro u w cs hr hu
    induction hr with
    | nil => exact hu
    | cons st _ ih => exact ih (hStep hu st)
  exact (hGo hRun hInit).2.2

/-- **K25 (`parametricDispatchLaunch`) repaired event-level link to `Kernels.lean`.** -/
theorem parametricDispatch_repaired_backed_by_kernels (P : DispatchParams) (σ₀ : DistState)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      RingEventBackedByKernels repairedRingVariant e :=
  ringLaunch_run_history_backed_by_kernels (k25Schema P) repairedRingVariant
    repairedRingVariant_supported σ₀ sched f hRun

/-- **K26 (`parametricCachedDispatchLaunch`) repaired event-level link to `Kernels.lean`.** -/
theorem parametricCachedDispatch_repaired_backed_by_kernels (P : DispatchParams) (σ₀ : DistState)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (parametricCachedDispatchLaunch P repairedRingVariant)
      ((parametricCachedDispatchLaunch P repairedRingVariant).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      RingEventBackedByKernels repairedRingVariant e :=
  ringLaunch_run_history_backed_by_kernels (k26Schema P) repairedRingVariant
    repairedRingVariant_supported σ₀ sched f hRun

/-- **K25 G2(a) negative-control (`unrepairedHeadModeRingVariant`) event-level link to `Kernels.lean`.** -/
theorem parametricDispatch_unrepairedHead_backed_by_kernels (P : DispatchParams) (σ₀ : DistState)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (parametricDispatchLaunch P unrepairedHeadModeRingVariant)
      ((parametricDispatchLaunch P unrepairedHeadModeRingVariant).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      RingEventBackedByKernels unrepairedHeadModeRingVariant e :=
  ringLaunch_run_history_backed_by_kernels (k25Schema P) unrepairedHeadModeRingVariant
    unrepairedHeadModeRingVariant_supported σ₀ sched f hRun

/-- **K26 G2(a) negative-control (`unrepairedHeadModeRingVariant`) event-level link to `Kernels.lean`.** -/
theorem parametricCachedDispatch_unrepairedHead_backed_by_kernels (P : DispatchParams) (σ₀ : DistState)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (parametricCachedDispatchLaunch P unrepairedHeadModeRingVariant)
      ((parametricCachedDispatchLaunch P unrepairedHeadModeRingVariant).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      RingEventBackedByKernels unrepairedHeadModeRingVariant e :=
  ringLaunch_run_history_backed_by_kernels (k26Schema P) unrepairedHeadModeRingVariant
    unrepairedHeadModeRingVariant_supported σ₀ sched f hRun

/-- **K25 A7 negative-control (`unmodifiedOffsetLdRingVariant`) event-level link to `Kernels.lean`.** -/
theorem parametricDispatch_unmodifiedOffsetLd_backed_by_kernels (P : DispatchParams) (σ₀ : DistState)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (parametricDispatchLaunch P unmodifiedOffsetLdRingVariant)
      ((parametricDispatchLaunch P unmodifiedOffsetLdRingVariant).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      RingEventBackedByKernels unmodifiedOffsetLdRingVariant e :=
  ringLaunch_run_history_backed_by_kernels (k25Schema P) unmodifiedOffsetLdRingVariant
    unmodifiedOffsetLdRingVariant_supported σ₀ sched f hRun

/-- **K26 A7 negative-control (`unmodifiedOffsetLdRingVariant`) event-level link to `Kernels.lean`.** -/
theorem parametricCachedDispatch_unmodifiedOffsetLd_backed_by_kernels (P : DispatchParams) (σ₀ : DistState)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (parametricCachedDispatchLaunch P unmodifiedOffsetLdRingVariant)
      ((parametricCachedDispatchLaunch P unmodifiedOffsetLdRingVariant).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      RingEventBackedByKernels unmodifiedOffsetLdRingVariant e :=
  ringLaunch_run_history_backed_by_kernels (k26Schema P) unmodifiedOffsetLdRingVariant
    unmodifiedOffsetLdRingVariant_supported σ₀ sched f hRun

end KernelsLink

/-! ## 3. Extended Parametric Dispatch (`numChannels ≥ 1`, `hidden ≥ 1`, `1 ≤ chunk ≤ ringCap`) -/

/-- Extended symbolic parameter bundle for DeepEP v1 intranode dispatch (K25 & K26), relaxing the
fixed single-channel, `hidden = 1`, and `chunk = 1` assumptions of `DispatchParams`. -/
structure ExtendedDispatchParams where
  numRanks : Nat
  numChannels : Nat
  hChannels : 1 ≤ numChannels
  numTokens : Nat
  hidden : Nat
  hHidden : 1 ≤ hidden
  numExperts : Nat
  topK : Nat
  ringCap : Nat
  hCap : 1 ≤ ringCap
  chunk : Nat
  hChunkPos : 1 ≤ chunk
  hChunkLeCap : chunk ≤ ringCap
  topkIdx : Fin numRanks → Fin numTokens → Fin topK → Option (Fin numExperts)
  topkWeight : Fin numRanks → Fin numTokens → Fin topK → ℝ
  payloadH : Fin numRanks → Fin numTokens → Fin hidden → ℝ

namespace ExtendedDispatchParams

/-- Underlying `DispatchParams` projection (using hidden coordinate `0` for scalar payload). -/
def toDispatchParams (E : ExtendedDispatchParams) : DispatchParams where
  numRanks := E.numRanks
  numTokens := E.numTokens
  numExperts := E.numExperts
  topK := E.topK
  ringCap := E.ringCap
  hCap := E.hCap
  topkIdx := E.topkIdx
  topkWeight := E.topkWeight
  payload s t := E.payloadH s t ⟨0, E.hHidden⟩

/-- Embed any `DispatchParams` into `ExtendedDispatchParams` at `numChannels = 1`, `hidden = 1`,
`chunk = 1`. -/
def ofDispatchParams (P : DispatchParams) : ExtendedDispatchParams where
  numRanks := P.numRanks
  numChannels := 1
  hChannels := Nat.le_refl 1
  numTokens := P.numTokens
  hidden := 1
  hHidden := Nat.le_refl 1
  numExperts := P.numExperts
  topK := P.topK
  ringCap := P.ringCap
  hCap := P.hCap
  chunk := 1
  hChunkPos := Nat.le_refl 1
  hChunkLeCap := P.hCap
  topkIdx := P.topkIdx
  topkWeight := P.topkWeight
  payloadH s t _ := P.payload s t

@[simp] theorem ofDispatchParams_toDispatchParams (P : DispatchParams) :
    (ofDispatchParams P).toDispatchParams = P := rfl

/-- Replace only the hidden-dimension real payloads while holding routing, channels, and ring
configuration fixed (K26 cached-dispatch reuse pattern). -/
abbrev withPayloadH (E : ExtendedDispatchParams)
    (newPayloadH : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    ExtendedDispatchParams :=
  { E with payloadH := newPayloadH }

/-- Multi-coordinate input token tensor `RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden)`. -/
def tokensH (E : ExtendedDispatchParams) :
    RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
  fun s i => E.payloadH s i.1 i.2

/-- Ceildiv tokens per channel matching `DD:320` (`T.truncdiv(num_tokens + num_channels - 1, num_channels)`)
and `DD:590` (`T.ceildiv(num_tokens, num_channels)`). -/
def tokensPerChannel (E : ExtendedDispatchParams) : Nat :=
  (E.numTokens + E.numChannels - 1) / E.numChannels

/-- Start token index of channel `c` (`DD:323`, `DD:592`). -/
def tokenStart (E : ExtendedDispatchParams) (c : Fin E.numChannels) : Nat :=
  min (E.tokensPerChannel * c.val) E.numTokens

/-- Exclusive end token index of channel `c` (`DD:325`, `DD:594`). -/
def tokenEnd (E : ExtendedDispatchParams) (c : Fin E.numChannels) : Nat :=
  min (E.tokenStart c + E.tokensPerChannel) E.numTokens

theorem tokenEnd_eq_min_mul_succ (E : ExtendedDispatchParams) (c : Fin E.numChannels) :
    E.tokenEnd c = min (E.tokensPerChannel * (c.val + 1)) E.numTokens := by
  unfold tokenEnd tokenStart
  rw [Nat.mul_add, Nat.mul_one]
  omega

theorem tokensPerChannel_mul_ge (E : ExtendedDispatchParams) :
    E.numTokens ≤ E.tokensPerChannel * E.numChannels := by
  unfold tokensPerChannel
  have hC : 0 < E.numChannels := E.hChannels
  have hDM := Nat.div_add_mod (E.numTokens + E.numChannels - 1) E.numChannels
  have hML := Nat.mod_lt (E.numTokens + E.numChannels - 1) hC
  rw [Nat.mul_comm] at hDM
  omega

theorem tokensPerChannel_pos (E : ExtendedDispatchParams) (hT : 0 < E.numTokens) :
    0 < E.tokensPerChannel := by
  have hGe := E.tokensPerChannel_mul_ge
  by_contra h0
  have hZ : E.tokensPerChannel = 0 := Nat.eq_zero_of_not_pos h0
  rw [hZ, Nat.zero_mul] at hGe
  omega

/-- Every token `t : Fin E.numTokens` belongs to a unique channel slice `[tokenStart c, tokenEnd c)`. -/
def tokenChannel (E : ExtendedDispatchParams) (t : Fin E.numTokens) : Fin E.numChannels :=
  ⟨t.val / E.tokensPerChannel, by
    have hPos := E.tokensPerChannel_pos (Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt)
    rw [Nat.div_lt_iff_lt_mul hPos]
    exact Nat.lt_of_lt_of_le t.isLt (by rw [Nat.mul_comm]; exact E.tokensPerChannel_mul_ge)⟩

theorem token_mem_own_channel (E : ExtendedDispatchParams) (t : Fin E.numTokens) :
    E.tokenStart (E.tokenChannel t) ≤ t.val ∧ t.val < E.tokenEnd (E.tokenChannel t) := by
  have hPos := E.tokensPerChannel_pos (Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt)
  rw [E.tokenEnd_eq_min_mul_succ]
  unfold tokenStart tokenChannel
  dsimp only
  have hDM := Nat.div_add_mod t.val E.tokensPerChannel
  have hML := Nat.mod_lt t.val hPos
  have hLt := t.isLt
  rw [Nat.mul_add, Nat.mul_one]
  omega

theorem token_channel_unique (E : ExtendedDispatchParams) (t : Fin E.numTokens)
    (c : Fin E.numChannels) (hLo : E.tokenStart c ≤ t.val) (hHi : t.val < E.tokenEnd c) :
    c = E.tokenChannel t := by
  rw [E.tokenEnd_eq_min_mul_succ] at hHi
  unfold tokenStart at hLo
  have hPos := E.tokensPerChannel_pos (Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt)
  have hLo' : E.tokensPerChannel * c.val ≤ t.val := by omega
  have hHi' : t.val < E.tokensPerChannel * (c.val + 1) := by omega
  have hDM := Nat.div_add_mod t.val E.tokensPerChannel
  have hML := Nat.mod_lt t.val hPos
  have h1 : c.val ≤ t.val / E.tokensPerChannel := by
    by_contra hlt
    have hgt : t.val / E.tokensPerChannel + 1 ≤ c.val := by omega
    have := Nat.mul_le_mul_left E.tokensPerChannel hgt
    rw [Nat.mul_add, Nat.mul_one] at this
    omega
  have h2 : t.val / E.tokensPerChannel ≤ c.val := by
    by_contra hlt
    have hgt : c.val + 1 ≤ t.val / E.tokensPerChannel := by omega
    have := Nat.mul_le_mul_left E.tokensPerChannel hgt
    omega
  exact Fin.ext (by unfold tokenChannel; dsimp only; omega)

/-- Ordered list of input tokens owned by channel `c` (`DD:323-325`). -/
def chSliceTokens (E : ExtendedDispatchParams) (c : Fin E.numChannels) : List (Fin E.numTokens) :=
  (List.finRange E.numTokens).filter fun t => decide (E.tokenStart c ≤ t.val ∧ t.val < E.tokenEnd c)

theorem chSliceTokens_nodup (E : ExtendedDispatchParams) (c : Fin E.numChannels) :
    (E.chSliceTokens c).Nodup :=
  (List.nodup_finRange E.numTokens).filter _

theorem mem_chSliceTokens_iff (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (t : Fin E.numTokens) :
    t ∈ E.chSliceTokens c ↔ c = E.tokenChannel t := by
  simp only [chSliceTokens, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq]
  constructor
  · rintro ⟨hLo, hHi⟩; exact E.token_channel_unique t c hLo hHi
  · rintro rfl; exact E.token_mem_own_channel t

theorem chSliceTokens_disjoint (E : ExtendedDispatchParams) (c₁ c₂ : Fin E.numChannels)
    (t : Fin E.numTokens) (h1 : t ∈ E.chSliceTokens c₁) (h2 : t ∈ E.chSliceTokens c₂) :
    c₁ = c₂ := by
  rw [(E.mem_chSliceTokens_iff c₁ t).mp h1, (E.mem_chSliceTokens_iff c₂ t).mp h2]

/-- Ordered list of tokens on rank `s` owned by channel `c` and routed to rank `d`. -/
def chRouteTokens (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) : List (Fin E.numTokens) :=
  (E.chSliceTokens c).filter fun t => E.toDispatchParams.tokenToRank s t d

theorem chRouteTokens_nodup (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) :
    (E.chRouteTokens c s d).Nodup :=
  (E.chSliceTokens_nodup c).filter _

/-- Number of routed tokens sent on channel `c` from rank `s` to rank `d`. -/
def chRouteLen (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) : Nat :=
  (E.chRouteTokens c s d).length

/-- The `k`-th routed token sent on channel `c` from rank `s` to rank `d`. -/
def chRouteToken (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) : Fin E.numTokens :=
  (E.chRouteTokens c s d)[k]'hk

/-- Exclusive channel prefix offset (`channel_prefix_matrix[d, c - 1]` or `0` when `c = 0`, `DD:313`). -/
def chStartOffset (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) : Nat :=
  ∑ c' ∈ Finset.univ.filter (fun c' : Fin E.numChannels => c' < c), E.chRouteLen c' s d

/-- Inclusive channel prefix offset (`channel_prefix_matrix[d, c]`, `DD:315`). -/
def chEndOffset (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) : Nat :=
  E.chStartOffset c s d + E.chRouteLen c s d

/-- Exclusive source-rank prefix offset (`rank_prefix_matrix[s - 1, d]` or `0` when `s = 0`, `DD:425`). -/
def rankOffset (E : ExtendedDispatchParams) (s d : Fin E.numRanks) : Nat :=
  E.toDispatchParams.startOffset s d

theorem rankOffset_eq_rankPrefix (E : ExtendedDispatchParams) (s d : Fin E.numRanks) :
    E.rankOffset s d =
      if 0 < s.val then E.toDispatchParams.endOffset ⟨s.val - 1, by have := s.isLt; exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) this⟩ d else 0 := by
  unfold rankOffset
  split_ifs with hPos
  · unfold DispatchParams.startOffset DispatchParams.endOffset
    let prev : Fin E.numRanks := ⟨s.val - 1, by have := s.isLt; exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) this⟩
    have hSet : Finset.univ.filter (fun s' : Fin E.numRanks => s' < s) =
        insert prev (Finset.univ.filter (fun s' : Fin E.numRanks => s' < prev)) := by
      ext x
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
        Fin.lt_def, Fin.ext_iff, prev]
      omega
    have hNotMem : prev ∉ Finset.univ.filter (fun s' : Fin E.numRanks => s' < prev) := by simp
    change ∑ s' ∈ Finset.univ.filter (fun s' : Fin E.numRanks => s' < s), E.toDispatchParams.routeLen s' d =
      (∑ s' ∈ Finset.univ.filter (fun s' : Fin E.numRanks => s' < prev), E.toDispatchParams.routeLen s' d) +
      E.toDispatchParams.routeLen prev d
    rw [hSet, Finset.sum_insert hNotMem, Nat.add_comm]
  · unfold DispatchParams.startOffset
    have hEmpty : Finset.univ.filter (fun s' : Fin E.numRanks => s' < s) = ∅ := by
      ext x
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false,
        Fin.lt_def]
      omega
    change ∑ s' ∈ Finset.univ.filter (fun s' : Fin E.numRanks => s' < s), E.toDispatchParams.routeLen s' d = 0
    rw [hEmpty, Finset.sum_empty]

/-- Exact `send_head[t, d]` value written by sender `(c, s, d)` for token `t` (`DD:347-349, 616-618`):
channel-local routed index `k : Int` when `t` is routed to `d`, and `-1` otherwise. -/
def sendHeadVal (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) : Int :=
  if E.toDispatchParams.tokenToRank s t d then
    ((E.chRouteTokens c s d).idxOf t : Int)
  else
    -1

theorem sendHeadVal_of_routed (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) :
    E.sendHeadVal c s (E.chRouteToken c s d k hk) d = (k : Int) := by
  unfold sendHeadVal chRouteToken
  have hMem : (E.chRouteTokens c s d)[k]'hk ∈ E.chRouteTokens c s d := List.getElem_mem hk
  have hRouted : E.toDispatchParams.tokenToRank s ((E.chRouteTokens c s d)[k]'hk) d = Bool.true := by
    simp only [chRouteTokens, List.mem_filter] at hMem
    exact hMem.2
  rw [if_pos hRouted]
  congr 1
  exact List.Nodup.idxOf_getElem (E.chRouteTokens_nodup c s d) k hk

theorem sendHeadVal_of_unrouted (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks)
    (hNo : E.toDispatchParams.tokenToRank s t d = Bool.false) :
    E.sendHeadVal c s t d = -1 := by
  simp [sendHeadVal, hNo]

-- Algebraic equivalence between channel-partitioned routes and flat `toDispatchParams.routeTokens`

private theorem filter_finRange_eq_flatten (E : ExtendedDispatchParams)
    (p : Fin E.numTokens → Bool) :
    ∀ n (hn : n ≤ E.numChannels),
      ((List.finRange E.numTokens).filter fun t =>
        decide (t.val < min (E.tokensPerChannel * n) E.numTokens) && p t) =
      ((List.finRange n).map fun c =>
        ((List.finRange E.numTokens).filter fun t =>
          decide (E.tokenStart ⟨c.val, by omega⟩ ≤ t.val ∧ t.val < E.tokenEnd ⟨c.val, by omega⟩) && p t)).flatten := by
  intro n
  induction n with
  | zero =>
    intro _
    simp [List.finRange]
  | succ m ih =>
    intro hSm
    have hRange : List.finRange (m + 1) =
        (List.finRange m).map (Fin.castLE (Nat.le_succ m)) ++ [⟨m, Nat.lt_succ_self m⟩] := by
      apply List.ext_getElem
      · simp
      · intro i h1 h2
        by_cases hi : i < m
        · rw [List.getElem_append_left (by simpa using hi)]
          simp
        · have heq : i = m := by simp at h1; omega
          subst heq
          rw [List.getElem_append_right (by simp)]
          simp
    rw [hRange, List.map_append, List.flatten_append, List.map_singleton, List.flatten_singleton]
    have hMapEq : ((List.finRange m).map (Fin.castLE (Nat.le_succ m))).map (fun c : Fin (m + 1) =>
        ((List.finRange E.numTokens).filter fun t =>
          decide (E.tokenStart ⟨c.val, by omega⟩ ≤ t.val ∧ t.val < E.tokenEnd ⟨c.val, by omega⟩) && p t)) =
      (List.finRange m).map (fun c : Fin m =>
        ((List.finRange E.numTokens).filter fun t =>
          decide (E.tokenStart ⟨c.val, by omega⟩ ≤ t.val ∧ t.val < E.tokenEnd ⟨c.val, by omega⟩) && p t)) := by
      rw [List.map_map]; rfl
    rw [hMapEq, ← ih (by omega)]
    -- Prove split of `(List.finRange N).filter (t < hi && p t)` at `mid ≤ hi`
    let mid := min (E.tokensPerChannel * m) E.numTokens
    let hi := min (E.tokensPerChannel * (m + 1)) E.numTokens
    have hMidLe : mid ≤ hi := by
      dsimp only [mid, hi]; rw [Nat.mul_add, Nat.mul_one]; omega
    have hStartEq : E.tokenStart ⟨m, by omega⟩ = mid := rfl
    have hEndEq : E.tokenEnd ⟨m, by omega⟩ = hi := by
      simpa [hi] using E.tokenEnd_eq_min_mul_succ ⟨m, by omega⟩
    rw [hStartEq, hEndEq]
    -- General helper on `List.finRange N`
    have hSplit : ∀ (l : List (Fin E.numTokens)),
        l.Pairwise (fun a b : Fin E.numTokens => a.val < b.val) →
        (l.filter fun t => decide (t.val < hi) && p t) =
        (l.filter fun t => decide (t.val < mid) && p t) ++
        (l.filter fun t => decide (mid ≤ t.val ∧ t.val < hi) && p t) := by
      intro l hPw
      induction l with
      | nil => rfl
      | cons x xs ihL =>
        rw [List.pairwise_cons] at hPw
        rcases hPw with ⟨hAllGt, hPwXs⟩
        have hIH := ihL hPwXs
        by_cases hxMid : x.val < mid
        · have hxHi : x.val < hi := by omega
          simp [List.filter_cons, hxMid, hxHi, show ¬ (mid ≤ x.val) by omega, hIH]
          cases p x <;> simp
        · have hXsNoMid : (xs.filter fun t => decide (t.val < mid) && p t) = [] := by
            rw [List.filter_eq_nil_iff]
            intro y hy
            have := hAllGt y hy
            simp [show ¬ (y.val < mid) by omega]
          rw [hXsNoMid] at hIH
          by_cases hxHi : x.val < hi
          · have hxIn : mid ≤ x.val ∧ x.val < hi := ⟨by omega, hxHi⟩
            simp [List.filter_cons, hxMid, hxHi, hxIn, hXsNoMid]
            cases p x <;> simpa using hIH
          · simp [hxMid, hxHi, hXsNoMid]
            simpa using hIH
    have hPwRange : (List.finRange E.numTokens).Pairwise (fun a b : Fin E.numTokens => a.val < b.val) := by
      rw [List.pairwise_iff_getElem]
      intro i j hi' hj' hlt
      simpa using hlt
    exact hSplit (List.finRange E.numTokens) hPwRange

/-- Concatenating per-channel routed token lists across `c : Fin E.numChannels` reproduces
`E.toDispatchParams.routeTokens s d` verbatim! -/
theorem flatten_chRouteTokens_eq_routeTokens (E : ExtendedDispatchParams) (s d : Fin E.numRanks) :
    ((List.finRange E.numChannels).map fun c => E.chRouteTokens c s d).flatten =
      E.toDispatchParams.routeTokens s d := by
  have hFull := E.filter_finRange_eq_flatten (fun t => E.toDispatchParams.tokenToRank s t d)
    E.numChannels (Nat.le_refl _)
  have hMinEq : min (E.tokensPerChannel * E.numChannels) E.numTokens = E.numTokens :=
    Nat.min_eq_right E.tokensPerChannel_mul_ge
  rw [hMinEq] at hFull
  have hLhs : ((List.finRange E.numTokens).filter fun t =>
      decide (t.val < E.numTokens) && E.toDispatchParams.tokenToRank s t d) =
      E.toDispatchParams.routeTokens s d := by
    unfold DispatchParams.routeTokens
    apply List.filter_congr
    intro t _
    have ht : t.val < E.numTokens := t.isLt
    simp [ht]
  refine Eq.trans ?_ (hFull.symm.trans hLhs)
  congr 1
  apply List.map_congr_left
  intro c _
  unfold chRouteTokens chSliceTokens
  rw [List.filter_filter]
  apply List.filter_congr
  intro t _
  simp [Bool.and_comm]

private theorem list_sum_map_eq_finset_sum {α : Type} [DecidableEq α] (f : α → Nat) :
    ∀ (l : List α), l.Nodup → (l.map f).sum = ∑ x ∈ l.toFinset, f x
  | [], _ => by simp
  | x :: xs, hnd => by
    rw [List.nodup_cons] at hnd
    have hnm : x ∉ xs.toFinset := by simpa using hnd.1
    rw [List.map_cons, List.sum_cons, List.toFinset_cons, Finset.sum_insert hnm,
      list_sum_map_eq_finset_sum f xs hnd.2]

private theorem flatten_take_length_eq_chStartOffset (E : ExtendedDispatchParams)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) :
    (((List.finRange E.numChannels).take c.val).map fun c' => E.chRouteTokens c' s d).flatten.length =
      E.chStartOffset c s d := by
  rw [List.length_flatten, List.map_map]
  have hMap : (List.length ∘ fun c' => E.chRouteTokens c' s d) = fun c' => E.chRouteLen c' s d := rfl
  rw [hMap]
  unfold chStartOffset
  have hNodup : ((List.finRange E.numChannels).take c.val).Nodup :=
    (List.nodup_finRange E.numChannels).take
  rw [list_sum_map_eq_finset_sum _ _ hNodup]
  congr 1
  ext x
  simp only [List.mem_toFinset, Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def]
  constructor
  · intro hx
    obtain ⟨i, hi, hGet⟩ := List.mem_iff_getElem.mp hx
    rw [List.length_take, List.length_finRange] at hi
    rw [List.getElem_take, List.getElem_finRange] at hGet
    have hValEq : x.val = i := by simpa using congrArg Fin.val hGet.symm
    omega
  · intro hx
    refine List.mem_iff_getElem.mpr ⟨x.val, ?_, ?_⟩
    · rw [List.length_take, List.length_finRange]; omega
    · rw [List.getElem_take, List.getElem_finRange]; exact Fin.ext rfl

/-- Exact index correspondence: the `k`-th routed token in channel `c` is the
`(chStartOffset c s d + k)`-th routed token in `E.toDispatchParams.routeTokens s d`. -/
theorem chRouteToken_eq_global (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) :
    ∃ hGlob : E.chStartOffset c s d + k < E.toDispatchParams.routeLen s d,
      E.toDispatchParams.routeToken s d (E.chStartOffset c s d + k) hGlob =
        E.chRouteToken c s d k hk := by
  have hFlat := E.flatten_chRouteTokens_eq_routeTokens s d
  have hSplit : List.finRange E.numChannels =
      (List.finRange E.numChannels).take c.val ++ c :: (List.finRange E.numChannels).drop (c.val + 1) := by
    have h1 := (List.take_append_drop c.val (List.finRange E.numChannels)).symm
    have h2 : (List.finRange E.numChannels).drop c.val =
        c :: (List.finRange E.numChannels).drop (c.val + 1) := by
      have hLt : c.val < (List.finRange E.numChannels).length := by simp [c.isLt]
      rw [← List.cons_getElem_drop_succ (h := hLt)]
      simp
    rw [← h2]; exact h1
  have hRouteEq : E.toDispatchParams.routeTokens s d =
      (((List.finRange E.numChannels).take c.val).map fun c' => E.chRouteTokens c' s d).flatten ++
      E.chRouteTokens c s d ++
      (((List.finRange E.numChannels).drop (c.val + 1)).map fun c' => E.chRouteTokens c' s d).flatten := by
    rw [← hFlat]
    conv_lhs => rw [hSplit]
    rw [List.map_append, List.map_cons, List.flatten_append, List.flatten_cons, List.append_assoc]
  have hPreLen := E.flatten_take_length_eq_chStartOffset c s d
  have hGlob : E.chStartOffset c s d + k < E.toDispatchParams.routeLen s d := by
    have hLen : (E.toDispatchParams.routeTokens s d).length =
        ((((List.finRange E.numChannels).take c.val).map fun c' => E.chRouteTokens c' s d).flatten ++
          E.chRouteTokens c s d ++
          (((List.finRange E.numChannels).drop (c.val + 1)).map fun c' => E.chRouteTokens c' s d).flatten).length :=
      congrArg List.length hRouteEq
    rw [List.length_append, List.length_append, hPreLen] at hLen
    unfold DispatchParams.routeLen chRouteLen at *
    omega
  refine ⟨hGlob, ?_⟩
  have hOpt : (E.toDispatchParams.routeTokens s d)[E.chStartOffset c s d + k]? =
      some (E.chRouteToken c s d k hk) := by
    have hGet : (E.toDispatchParams.routeTokens s d)[E.chStartOffset c s d + k]? =
        ((((List.finRange E.numChannels).take c.val).map fun c' => E.chRouteTokens c' s d).flatten ++
          E.chRouteTokens c s d ++
          (((List.finRange E.numChannels).drop (c.val + 1)).map fun c' => E.chRouteTokens c' s d).flatten)[E.chStartOffset c s d + k]? :=
      congrArg (fun l => l[E.chStartOffset c s d + k]?) hRouteEq
    rw [hGet]
    have hL1 : E.chStartOffset c s d + k <
        ((((List.finRange E.numChannels).take c.val).map fun c' => E.chRouteTokens c' s d).flatten ++
          E.chRouteTokens c s d).length := by
      rw [List.length_append, hPreLen]; unfold chRouteLen at hk; omega
    rw [List.getElem?_append_left hL1,
      List.getElem?_append_right (by rw [hPreLen]; omega), hPreLen, Nat.add_sub_cancel_left]
    exact List.getElem?_eq_getElem hk
  rw [List.getElem?_eq_getElem hGlob] at hOpt
  exact Option.some.inj hOpt

/-- Pairwise disjointness of output rows `[rankOffset s d + chStartOffset c s d, ...)` across all
`(c, s)` pairs for each destination rank `d`. -/
theorem chRow_range_disjoint (E : ExtendedDispatchParams) (d : Fin E.numRanks)
    (c₁ c₂ : Fin E.numChannels) (s₁ s₂ : Fin E.numRanks) {k₁ k₂ : Nat}
    (hk₁ : k₁ < E.chRouteLen c₁ s₁ d) (hk₂ : k₂ < E.chRouteLen c₂ s₂ d)
    (hEq : E.rankOffset s₁ d + E.chStartOffset c₁ s₁ d + k₁ =
           E.rankOffset s₂ d + E.chStartOffset c₂ s₂ d + k₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ k₁ = k₂ := by
  obtain ⟨hg₁, hTok₁⟩ := E.chRouteToken_eq_global c₁ s₁ d k₁ hk₁
  obtain ⟨hg₂, hTok₂⟩ := E.chRouteToken_eq_global c₂ s₂ d k₂ hk₂
  have hDisj := E.toDispatchParams.row_range_disjoint d s₁ s₂ hg₁ hg₂ (by
    unfold rankOffset at hEq; omega)
  rcases hDisj with ⟨rfl, hGlobEq⟩
  have hTokEq : E.chRouteToken c₁ s₁ d k₁ hk₁ = E.chRouteToken c₂ s₁ d k₂ hk₂ := by
    rw [← hTok₁, ← hTok₂]; congr 1
  have hMem1 : E.chRouteToken c₁ s₁ d k₁ hk₁ ∈ E.chSliceTokens c₁ := by
    have := List.getElem_mem hk₁
    simp only [chRouteTokens, List.mem_filter] at this
    exact this.1
  have hMem2 : E.chRouteToken c₂ s₁ d k₂ hk₂ ∈ E.chSliceTokens c₂ := by
    have := List.getElem_mem hk₂
    simp only [chRouteTokens, List.mem_filter] at this
    exact this.1
  have hcEq : c₁ = c₂ := E.chSliceTokens_disjoint c₁ c₂ _ hMem1 (hTokEq ▸ hMem2)
  subst hcEq
  exact ⟨rfl, rfl, by omega⟩

/-- Converse row decomposition: every assigned row `(d, row) ↦ some (s, t)` in
`E.toDispatchParams.rows` comes from a unique channel `c` and channel-local index `k`. -/
theorem rows_eq_some_ch (E : ExtendedDispatchParams) (d : Fin E.numRanks) (row : Nat)
    (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) :
    ∃ (c : Fin E.numChannels) (k : Nat) (hk : k < E.chRouteLen c s d),
      row = E.rankOffset s d + E.chStartOffset c s d + k ∧
      E.chRouteToken c s d k hk = t := by
  obtain ⟨g, hg, rfl, hTokG⟩ := (E.toDispatchParams.rows_eq_some_iff d row s t).mp hRow
  let c := E.tokenChannel t
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr rfl
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true := by
    have hMemR : t ∈ E.toDispatchParams.routeTokens s d := hTokG ▸ List.getElem_mem hg
    exact (List.mem_filter.mp hMemR).2
  have hMemCh : t ∈ E.chRouteTokens c s d := by
    simp only [chRouteTokens, List.mem_filter]; exact ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  obtain ⟨hg', hTokEq⟩ := E.chRouteToken_eq_global c s d k hk
  have hEqTok : (E.toDispatchParams.routeTokens s d)[E.chStartOffset c s d + k]'hg' =
      (E.toDispatchParams.routeTokens s d)[g]'hg := by
    change E.toDispatchParams.routeToken s d (E.chStartOffset c s d + k) hg' =
      E.toDispatchParams.routeToken s d g hg
    rw [hTokEq, hTokG]; exact hGet
  have hIdxEq : E.chStartOffset c s d + k = g :=
    (List.Nodup.getElem_inj_iff (E.toDispatchParams.routeTokens_nodup s d)).mp hEqTok
  refine ⟨c, k, hk, ?_, hGet⟩
  unfold rankOffset; omega

/-- Specialization at `numChannels = 1` (`ofDispatchParams P`): channel `0` owns all tokens and
`chStartOffset 0 s d = 0`, `chRouteTokens 0 s d = P.routeTokens s d`. -/
theorem ofDispatchParams_chRouteTokens (P : DispatchParams) (s d : Fin P.numRanks) :
    (ofDispatchParams P).chRouteTokens ⟨0, Nat.zero_lt_one⟩ s d = P.routeTokens s d := by
  have hFlat := (ofDispatchParams P).flatten_chRouteTokens_eq_routeTokens s d
  have hR1 : List.finRange 1 = [⟨0, Nat.zero_lt_one⟩] := by decide
  change ((List.finRange 1).map fun c => (ofDispatchParams P).chRouteTokens c s d).flatten =
    P.routeTokens s d at hFlat
  rw [hR1] at hFlat
  simpa only [List.map, List.flatten, List.append_eq, List.append_nil] using hFlat

theorem ofDispatchParams_chRouteLen (P : DispatchParams) (s d : Fin P.numRanks) :
    (ofDispatchParams P).chRouteLen ⟨0, Nat.zero_lt_one⟩ s d = P.routeLen s d :=
  congrArg List.length (ofDispatchParams_chRouteTokens P s d)

theorem ofDispatchParams_chStartOffset (P : DispatchParams) (s d : Fin P.numRanks) :
    (ofDispatchParams P).chStartOffset ⟨0, Nat.zero_lt_one⟩ s d = 0 := by
  unfold chStartOffset
  have hEmpty : Finset.univ.filter (fun c' : Fin 1 => c' < ⟨0, Nat.zero_lt_one⟩) = ∅ := by
    ext x; simp [Fin.lt_def]
  change ∑ c' ∈ Finset.univ.filter (fun c' : Fin 1 => c' < ⟨0, Nat.zero_lt_one⟩),
    (ofDispatchParams P).chRouteLen c' s d = 0
  rw [hEmpty, Finset.sum_empty]

end ExtendedDispatchParams

/-! ## 4. Extended Multi-Channel Chunked Ring S4 Engine -/

/-- Per-channel sender warp group: even CTA `2 * c` on rank `s`, warp group `d` (`DD:304, 306`). -/
def extSenderGroup (c s d : Nat) : Agent := .group ⟨s, [2 * c]⟩ d

/-- Per-channel receiver warp group: odd CTA `2 * c + 1` on rank `d`, warp group `s` (`DD:304, 420`). -/
def extRecvGroup (c d s : Nat) : Agent := .group ⟨d, [2 * c + 1]⟩ s

theorem extSenderGroup_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (h : extSenderGroup c₁ s₁ d₁ = extSenderGroup c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp [extSenderGroup] at h
  exact ⟨by omega, h.1.1, h.2⟩

theorem extRecvGroup_inj {c₁ d₁ s₁ c₂ d₂ s₂ : Nat}
    (h : extRecvGroup c₁ d₁ s₁ = extRecvGroup c₂ d₂ s₂) :
    c₁ = c₂ ∧ d₁ = d₂ ∧ s₁ = s₂ := by
  simp [extRecvGroup] at h
  exact ⟨by omega, h.1.1, h.2⟩

theorem extSenderGroup_ne_extRecvGroup (c₁ s₁ d₁ c₂ d₂ s₂ : Nat) :
    extSenderGroup c₁ s₁ d₁ ≠ extRecvGroup c₂ d₂ s₂ := by
  intro h
  simp [extSenderGroup, extRecvGroup] at h
  omega

-- Per-channel metadata addresses (matching DeepEP v1 tensor names)
def chStartOff (c s d : Nat) : Addr := ⟨.global d, "channel_start_offset", Nat.pair c s⟩
def chEndOff (c s d : Nat) : Addr := ⟨.global d, "channel_end_offset", Nat.pair c s⟩
def chTailAddr (c s d : Nat) : Addr := ⟨.global d, "channel_tail_idx", Nat.pair c s⟩
def chHeadAddr (c s d : Nat) : Addr := ⟨.global d, "channel_head_idx", Nat.pair c s⟩
def chRecvOffsetAddr (c s d : Nat) : Addr := ⟨.global d, "recv_channel_offset", Nat.pair s c⟩
def chSendHeadAddr (s t d : Nat) : Addr := ⟨.global s, "send_head", Nat.pair t d⟩

-- Per-channel ring-buffer slot addresses
def chSlotXAddr (c s d slot h : Nat) : Addr :=
  ⟨.global d, "channel_x_buffers", Nat.pair c (Nat.pair s (Nat.pair slot h))⟩
def chSlotSrcIdxAddr (c s d slot : Nat) : Addr :=
  ⟨.global d, "channel_src_idx_buffers", Nat.pair c (Nat.pair s slot)⟩
def chSlotTopkIdxAddr (c s d slot j : Nat) : Addr :=
  ⟨.global d, "channel_topk_idx_buffers", Nat.pair c (Nat.pair s (Nat.pair slot j))⟩
def chSlotTopkWeightAddr (c s d slot j : Nat) : Addr :=
  ⟨.global d, "channel_topk_weights_buffers", Nat.pair c (Nat.pair s (Nat.pair slot j))⟩

-- Multi-coordinate receive payload address (`recv_x[row, h]` on rank `d`)
def extRecvXAddr (d row h : Nat) : Addr :=
  ⟨.global d, "recv_x", Nat.pair row h⟩

/-- Read multi-coordinate `recv_x` out of a `DistState` as `RankTensor numRanks (Nat × Fin hidden)`. -/
noncomputable def extRecvXOfState (numRanks hidden : Nat) (σ : DistState) :
    RankTensor numRanks (Nat × Fin hidden) :=
  fun d i => readRealCell (σ.cell (extRecvXAddr d.val i.1 i.2.val))

theorem chStartOff_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat} (h : chStartOff c₁ s₁ d₁ = chStartOff c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp [chStartOff, Nat.pair_eq_pair] at h; exact ⟨h.2.1, h.2.2, h.1⟩

theorem chEndOff_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat} (h : chEndOff c₁ s₁ d₁ = chEndOff c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp [chEndOff, Nat.pair_eq_pair] at h; exact ⟨h.2.1, h.2.2, h.1⟩

theorem chTailAddr_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat} (h : chTailAddr c₁ s₁ d₁ = chTailAddr c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp [chTailAddr, Nat.pair_eq_pair] at h; exact ⟨h.2.1, h.2.2, h.1⟩

theorem chHeadAddr_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat} (h : chHeadAddr c₁ s₁ d₁ = chHeadAddr c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp [chHeadAddr, Nat.pair_eq_pair] at h; exact ⟨h.2.1, h.2.2, h.1⟩

theorem chRecvOffsetAddr_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (h : chRecvOffsetAddr c₁ s₁ d₁ = chRecvOffsetAddr c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp [chRecvOffsetAddr, Nat.pair_eq_pair] at h; exact ⟨h.2.2, h.2.1, h.1⟩

theorem chSendHeadAddr_inj {s₁ t₁ d₁ s₂ t₂ d₂ : Nat}
    (h : chSendHeadAddr s₁ t₁ d₁ = chSendHeadAddr s₂ t₂ d₂) :
    s₁ = s₂ ∧ t₁ = t₂ ∧ d₁ = d₂ := by
  simp [chSendHeadAddr, Nat.pair_eq_pair] at h; exact ⟨h.1, h.2.1, h.2.2⟩

/-- Metadata address predicate covering all 7 dispatch metadata regions. -/
def IsExtMetaAddr (p : Addr) : Prop :=
  p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
  p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx" ∨
  p.region = "rank_prefix_matrix" ∨ p.region = "recv_channel_offset" ∨
  p.region = "send_head"

/-- Control-only address predicate covering the 4 atomic channel handshake words. -/
def IsExtCtrlAddr (p : Addr) : Prop :=
  p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
  p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx"

private theorem or_skip2' {A B C : Prop} (h : C) : A ∨ B ∨ C :=
  Or.inr (Or.inr h)

private theorem isExtMeta_startOff (c s d : Nat) : IsExtMetaAddr (chStartOff c s d) :=
  Or.inl rfl

private theorem isExtMeta_endOff (c s d : Nat) : IsExtMetaAddr (chEndOff c s d) :=
  Or.inr (Or.inl rfl)

private theorem isExtMeta_tail (c s d : Nat) : IsExtMetaAddr (chTailAddr c s d) :=
  or_skip2' (Or.inl rfl)

private theorem isExtMeta_head (c s d : Nat) : IsExtMetaAddr (chHeadAddr c s d) :=
  or_skip2' (Or.inr (Or.inl rfl))

private theorem isExtMeta_rankPrefix (s d : Nat) : IsExtMetaAddr (rankPrefixAddr s d) :=
  or_skip2' (or_skip2' (Or.inl rfl))

private theorem isExtMeta_rankPrefix_of_reg {p : Addr} (h : p.region = "rank_prefix_matrix") :
    IsExtMetaAddr p :=
  or_skip2' (or_skip2' (Or.inl h))

private theorem isExtMeta_recvChOff (c s d : Nat) : IsExtMetaAddr (chRecvOffsetAddr c s d) :=
  or_skip2' (or_skip2' (Or.inr (Or.inl rfl)))

private theorem isExtMeta_sendHead (s t d : Nat) : IsExtMetaAddr (chSendHeadAddr s t d) :=
  or_skip2' (or_skip2' (Or.inr (Or.inr rfl)))

/-- Schema for the extended multi-channel chunked ring-buffer engine (instantiated for both
extended K25 and extended K26). -/
structure ExtRingSchema where
  numRanks : Nat
  numChannels : Nat
  hChannels : 1 ≤ numChannels
  numTokens : Nat
  ringCap : Nat
  hCap : 1 ≤ ringCap
  chunk : Nat
  hChunkPos : 1 ≤ chunk
  hChunkLeCap : chunk ≤ ringCap
  numFields : Nat
  chSliceTokens : Fin numChannels → List (Fin numTokens)
  chSlice_nodup : ∀ c, (chSliceTokens c).Nodup
  chSlice_disjoint : ∀ c₁ c₂ t, t ∈ chSliceTokens c₁ → t ∈ chSliceTokens c₂ → c₁ = c₂
  sendHeadVal : Fin numChannels → Fin numRanks → Fin numTokens → Fin numRanks → Int
  chRouteLen : Fin numChannels → Fin numRanks → Fin numRanks → Nat
  chStartVal : Fin numChannels → Fin numRanks → Fin numRanks → Nat
  rankPrefixVal : Fin numRanks → Fin numRanks → Nat
  rankOffsetVal : Fin numRanks → Fin numRanks → Nat
  rankOffset_eq : ∀ s d : Fin numRanks,
    rankOffsetVal s d = if h : 0 < s.val then rankPrefixVal ⟨s.val - 1, by omega⟩ d else 0
  slotAddr : Nat → Nat → Nat → Nat → Fin numFields → Addr
  outAddr : Nat → Nat → Fin numFields → Addr
  itemVal : Fin numChannels → Fin numRanks → Fin numRanks → Nat → Fin numFields → MemCell
  rowDisjoint : ∀ (d : Fin numRanks) (c₁ c₂ : Fin numChannels) (s₁ s₂ : Fin numRanks) {k₁ k₂ : Nat},
    k₁ < chRouteLen c₁ s₁ d → k₂ < chRouteLen c₂ s₂ d →
    rankOffsetVal s₁ d + chStartVal c₁ s₁ d + k₁ = rankOffsetVal s₂ d + chStartVal c₂ s₂ d + k₂ →
    c₁ = c₂ ∧ s₁ = s₂ ∧ k₁ = k₂
  slotAddr_space : ∀ c s d slot f, (slotAddr c s d slot f).space = .global d
  outAddr_space : ∀ d row f, (outAddr d row f).space = .global d
  slotAddr_not_meta : ∀ c s d slot f, ¬ IsExtMetaAddr (slotAddr c s d slot f)
  outAddr_not_meta : ∀ d row f, ¬ IsExtMetaAddr (outAddr d row f)
  slotAddr_ne_outAddr : ∀ c s d slot f d' row f', slotAddr c s d slot f ≠ outAddr d' row f'
  slotAddr_inj : ∀ {c₁ s₁ d₁ slot₁ f₁ c₂ s₂ d₂ slot₂ f₂},
    slotAddr c₁ s₁ d₁ slot₁ f₁ = slotAddr c₂ s₂ d₂ slot₂ f₂ →
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ ∧ f₁ = f₂
  outAddr_inj : ∀ {d₁ row₁ f₁ d₂ row₂ f₂},
    outAddr d₁ row₁ f₁ = outAddr d₂ row₂ f₂ →
    d₁ = d₂ ∧ row₁ = row₂ ∧ f₁ = f₂

def ExtRingSchema.chEndVal (S : ExtRingSchema) (c : Fin S.numChannels)
    (s d : Fin S.numRanks) : Nat :=
  S.chStartVal c s d + S.chRouteLen c s d

def ExtRingSchema.chunkEnd (S : ExtRingSchema) (len b : Nat) : Nat :=
  min ((b + 1) * S.chunk) len

/-- Protocol variant knobs for the extended multi-channel chunked ring engine. -/
abbrev ExtVariant := RingVariant

def repairedExtVariant : ExtVariant := repairedRingVariant
def droppedRoomWaitExtVariant : ExtVariant := droppedRoomWaitRingVariant
def unrepairedHeadModeExtVariant : ExtVariant := unrepairedHeadModeRingVariant

/-- Program counter for sender and receiver warp groups in the extended multi-channel chunked
ring engine. -/
inductive ExtPC where
  | sStartOff
  | sEndOff
  | sSendHead (idx : Nat)
  | sWaitHead (b : Nat)
  | sWriteField (b k f : Nat)
  | sTail (b : Nat)
  | rLdRankPrefix
  | rWaitStart (rankOff : Nat)
  | rLdStart (rankOff : Nat)
  | rStRecvChOff (rankOff chStart : Nat)
  | rWaitEnd (rankOff chStart : Nat)
  | rLdEnd (rankOff chStart : Nat)
  | rWaitTail (baseOff rem b : Nat)
  | rLdField (baseOff rem b k f : Nat)
  | rStOut (baseOff rem b k f : Nat) (val : MemCell)
  | rStHead (baseOff rem b : Nat)
  | done

private def readNatD' (v : Option MemCell) : Nat :=
  match v with
  | some c => (c.readAs .nat).getD 0
  | none => 0

private def eSysRlx : Mode := .atomic .sys .relaxed
private def eSysRel : Mode := .atomic .sys .release
private def eSysAcq : Mode := .atomic .sys .acquire

private def eStNat (a : Agent) (p : Addr) (m : Mode) (n : Nat) : Emission :=
  ⟨a, .access .store p m, .store (.of .nat n)⟩

private def eStInt (a : Agent) (p : Addr) (m : Mode) (z : Int) : Emission :=
  ⟨a, .access .store p m, .store (.of .int z)⟩

private def eStCell (a : Agent) (p : Addr) (m : Mode) (v : MemCell) : Emission :=
  ⟨a, .access .store p m, .store v⟩

private def eLdCell (a : Agent) (p : Addr) (m : Mode) : Emission :=
  ⟨a, .access .load p m, .noValue⟩

private def eWaitNeZero (a : Agent) (p : Addr) : Emission :=
  ⟨a, .wait (.word p) .ne 0 eSysAcq, .noValue⟩

private def eWaitGe (a : Agent) (p : Addr) (n : Nat) : Emission :=
  ⟨a, .wait (.word p) .ge n eSysAcq, .noValue⟩

/-- Sender chunk entry helper: enters chunk `b` if `b * chunk < len`, inserting `sWaitHead b` when
`v.roomWait && ringCap < (b + 1) * chunk`. -/
def extSenderEnterChunk (S : ExtRingSchema) (v : ExtVariant) (len b : Nat) : ExtPC :=
  if b * S.chunk < len then
    if v.roomWait && decide (S.ringCap < (b + 1) * S.chunk) then
      .sWaitHead b
    else if 0 < S.numFields then
      .sWriteField b (b * S.chunk) 0
    else
      .sTail b
  else
    .done

/-- Singleton-event transitions for extended sender warp group `extSenderGroup c.val s.val d.val`. -/
def extSenderNext (S : ExtRingSchema) (v : ExtVariant) (c : Fin S.numChannels)
    (s d : Fin S.numRanks) (a : Agent) : ExtPC → Next ExtPC
  | .sStartOff =>
    .emitGroup (eStNat a (chStartOff c.val s.val d.val) eSysRlx (encodeOffset (S.chStartVal c s d))) []
      (fun _ => .sEndOff)
  | .sEndOff =>
    .emitGroup (eStNat a (chEndOff c.val s.val d.val) eSysRlx (encodeOffset (S.chEndVal c s d))) []
      (fun _ =>
        if 0 < (S.chSliceTokens c).length then .sSendHead 0
        else extSenderEnterChunk S v (S.chRouteLen c s d) 0)
  | .sSendHead idx =>
    if hIdx : idx < (S.chSliceTokens c).length then
      let tok := (S.chSliceTokens c)[idx]'hIdx
      .emitGroup (eStInt a (chSendHeadAddr s.val tok.val d.val) .plain (S.sendHeadVal c s tok d)) []
        (fun _ =>
          if idx + 1 < (S.chSliceTokens c).length then .sSendHead (idx + 1)
          else extSenderEnterChunk S v (S.chRouteLen c s d) 0)
    else .finish
  | .sWaitHead b =>
    .emitGroup (eWaitGe a (chHeadAddr c.val s.val d.val) ((b + 1) * S.chunk - S.ringCap)) []
      (fun _ =>
        if 0 < S.numFields then .sWriteField b (b * S.chunk) 0
        else .sTail b)
  | .sWriteField b k f =>
    if hf : f < S.numFields then
      .emitGroup
        (eStCell a (S.slotAddr c.val s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain
          (S.itemVal c s d k ⟨f, hf⟩)) []
        (fun _ =>
          if f + 1 < S.numFields then .sWriteField b k (f + 1)
          else if k + 1 < S.chunkEnd (S.chRouteLen c s d) b then .sWriteField b (k + 1) 0
          else .sTail b)
    else .finish
  | .sTail b =>
    if v.tailLeader then
      .emitGroup (eStNat a (chTailAddr c.val s.val d.val) eSysRel (S.chunkEnd (S.chRouteLen c s d) b)) []
        (fun _ => extSenderEnterChunk S v (S.chRouteLen c s d) (b + 1))
    else .finish
  | _ => .finish

/-- Singleton-event transitions for extended receiver warp group `extRecvGroup c.val d.val s.val`. -/
def extRecvNext (S : ExtRingSchema) (v : ExtVariant) (c : Fin S.numChannels)
    (s d : Fin S.numRanks) (a : Agent) : ExtPC → Next ExtPC
  | .rLdRankPrefix =>
    .emitGroup (eLdCell a (rankPrefixAddr (s.val - 1) d.val) .plain) []
      (fun vs =>
        let rOff := readNatD' (vs[0]?.join)
        if v.offsetWait then .rWaitStart rOff else .rLdStart rOff)
  | .rWaitStart rOff =>
    .emitGroup (eWaitNeZero a (chStartOff c.val s.val d.val)) []
      (fun _ => .rLdStart rOff)
  | .rLdStart rOff =>
    .emitGroup (eLdCell a (chStartOff c.val s.val d.val) v.offsetLdMode) []
      (fun vs =>
        let chSt := decodeOffset (readNatD' (vs[0]?.join))
        .rStRecvChOff rOff chSt)
  | .rStRecvChOff rOff chSt =>
    .emitGroup (eStNat a (chRecvOffsetAddr c.val s.val d.val) .plain chSt) []
      (fun _ => if v.offsetWait then .rWaitEnd rOff chSt else .rLdEnd rOff chSt)
  | .rWaitEnd rOff chSt =>
    .emitGroup (eWaitNeZero a (chEndOff c.val s.val d.val)) []
      (fun _ => .rLdEnd rOff chSt)
  | .rLdEnd rOff chSt =>
    .emitGroup (eLdCell a (chEndOff c.val s.val d.val) v.offsetLdMode) []
      (fun vs =>
        let chEn := decodeOffset (readNatD' (vs[0]?.join))
        let rem := chEn - chSt
        let baseOff := rOff + chSt
        if 0 < rem then .rWaitTail baseOff rem 0 else .done)
  | .rWaitTail baseOff rem b =>
    .emitGroup (eWaitGe a (chTailAddr c.val s.val d.val) (S.chunkEnd rem b)) []
      (fun _ =>
        if 0 < S.numFields then .rLdField baseOff rem b (b * S.chunk) 0
        else .rStHead baseOff rem b)
  | .rLdField baseOff rem b k f =>
    if hf : f < S.numFields then
      .emitGroup (eLdCell a (S.slotAddr c.val s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain) []
        (fun vs => .rStOut baseOff rem b k f ((vs[0]?.join).getD (.of .nat 0)))
    else .finish
  | .rStOut baseOff rem b k f val =>
    if hf : f < S.numFields then
      .emitGroup (eStCell a (S.outAddr d.val (baseOff + k) ⟨f, hf⟩) .plain val) []
        (fun _ =>
          if f + 1 < S.numFields then .rLdField baseOff rem b k (f + 1)
          else if k + 1 < S.chunkEnd rem b then .rLdField baseOff rem b (k + 1) 0
          else .rStHead baseOff rem b)
    else .finish
  | .rStHead baseOff rem b =>
    .emitGroup (eStNat a (chHeadAddr c.val s.val d.val) v.headMode (S.chunkEnd rem b)) []
      (fun _ =>
        if (b + 1) * S.chunk < rem then .rWaitTail baseOff rem (b + 1) else .done)
  | _ => .finish

def extRingProgram (S : ExtRingSchema) (v : ExtVariant) (a : Agent) : AgentProgram ExtPC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match a with
    | .group ⟨r, [bx]⟩ g =>
      let ch := bx / 2
      if hCh : ch < S.numChannels then
        if bx % 2 = 0 then
          if hr : r < S.numRanks then
            if hg : g < S.numRanks then extSenderNext S v ⟨ch, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ a pc else .finish
          else .finish
        else
          if hr : r < S.numRanks then
            if hg : g < S.numRanks then extRecvNext S v ⟨ch, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ a pc else .finish
          else .finish
      else .finish
    | _ => .finish

/-- Extended multi-channel chunked S4 launch: `2 * numChannels * numRanks^2` concurrent warp-group
agents (`extSenderGroup c s d`, `extRecvGroup c d s`), `gridRank := 1`, singleton event groups,
`reach := .global`, zero `Transfer`s, zero `CountingEdge`s. -/
def extRingLaunch (S : ExtRingSchema) (v : ExtVariant) : Launch ExtPC where
  program := extRingProgram S v
  start a :=
    match a with
    | .group ⟨r, [bx]⟩ g =>
      let ch := bx / 2
      if ch < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks then
        if bx % 2 = 0 then some .sStartOff
        else some (if 0 < g then .rLdRankPrefix else if v.offsetWait then .rWaitStart 0 else .rLdStart 0)
      else none
    | _ => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-- **Extended launch event-level link to `Kernels.lean`:** every emission of
`(extRingLaunch S v).program` (for arbitrary `S : ExtRingSchema` and supported `v`) is singleton
and matches `RingEventBackedByKernels v`. -/
theorem extRingLaunch_emit_backed_by_kernels (S : ExtRingSchema) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (a : Agent) (pc : ExtPC) (σ : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : ((extRingLaunch S v).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧ RingEventBackedByKernels v h.event := by
  dsimp [extRingLaunch, extRingProgram] at heq
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at heq
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at heq
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at heq
      | nil =>
        dsimp only at heq
        by_cases hCh : bx / 2 < S.numChannels
        · simp only [dif_pos hCh] at heq
          by_cases hEven : bx % 2 = 0
          · simp only [if_pos hEven] at heq
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at heq
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at heq
                cases pc with
                | sStartOff =>
                  simp [extSenderNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, .offsetStore _ (fun args => dispatch_offset_store_lower args _)⟩
                | sEndOff =>
                  simp [extSenderNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, .offsetStore _ (fun args => dispatch_offset_store_lower args _)⟩
                | sSendHead idx =>
                  simp only [extSenderNext] at heq
                  by_cases hi : idx < (S.chSliceTokens ⟨bx / 2, hCh⟩).length
                  · simp only [dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    let p := chSendHeadAddr r ((S.chSliceTokens ⟨bx / 2, hCh⟩)[idx]'hi).val g
                    exact ⟨rfl, .plainPutWarpStore p p (fun args => put_warp_singleton_lower args p p)⟩
                  · simp only [dif_neg hi] at heq; cases heq
                | sWaitHead b =>
                  simp [extSenderNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, .headWaitGe _ _ (fun args => dispatch_head_wait_ge_lower args _ _)⟩
                | sWriteField b rnd f =>
                  simp only [extSenderNext] at heq
                  by_cases hf : f < S.numFields
                  · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    let p := S.slotAddr (bx / 2) r g (rnd % S.ringCap) ⟨f, hf⟩
                    exact ⟨rfl, .plainPutWarpStore p p (fun args => put_warp_singleton_lower args p p)⟩
                  · simp only [dif_neg hf] at heq; cases heq
                | sTail b =>
                  simp only [extSenderNext] at heq
                  cases ht : v.tailLeader
                  · simp [ht] at heq
                  · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, .tailRelease _ (fun args => dispatch_tail_release_lower args _)⟩
                | _ => simp [extSenderNext] at heq
              · simp only [dif_neg hg] at heq; cases heq
            · simp only [dif_neg hr] at heq; cases heq
          · simp only [if_neg hEven] at heq
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at heq
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at heq
                cases pc with
                | rLdRankPrefix =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  let p := rankPrefixAddr (g - 1) r
                  exact ⟨rfl, .plainPutWarpLoad p p (fun args => put_warp_singleton_lower args p p)⟩
                | rWaitStart _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, .offsetWaitNe _ (fun args => dispatch_offset_wait_ne_lower args _)⟩
                | rLdStart _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  rcases hv.2 with hRep | hUnmod
                  · refine ⟨rfl, ?_⟩
                    change RingEventBackedByKernels v (.access .load _ v.offsetLdMode)
                    rw [hRep]
                    exact .offsetLdRepaired _ hRep (fun args => dispatch_offset_ld_repaired_lower args _)
                  · refine ⟨rfl, ?_⟩
                    change RingEventBackedByKernels v (.access .load _ v.offsetLdMode)
                    rw [hUnmod]
                    exact .offsetLdUnmodified _ hUnmod (fun args => dispatch_offset_ld_unmodified_lower args _)
                | rStRecvChOff _ _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  let p := chRecvOffsetAddr (bx / 2) g r
                  exact ⟨rfl, .plainPutWarpStore p p (fun args => put_warp_singleton_lower args p p)⟩
                | rWaitEnd _ _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, .offsetWaitNe _ (fun args => dispatch_offset_wait_ne_lower args _)⟩
                | rLdEnd _ _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  rcases hv.2 with hRep | hUnmod
                  · refine ⟨rfl, ?_⟩
                    change RingEventBackedByKernels v (.access .load _ v.offsetLdMode)
                    rw [hRep]
                    exact .offsetLdRepaired _ hRep (fun args => dispatch_offset_ld_repaired_lower args _)
                  · refine ⟨rfl, ?_⟩
                    change RingEventBackedByKernels v (.access .load _ v.offsetLdMode)
                    rw [hUnmod]
                    exact .offsetLdUnmodified _ hUnmod (fun args => dispatch_offset_ld_unmodified_lower args _)
                | rWaitTail _ _ _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, .tailAcquireWait _ _
                    (fun args => dispatch_tail_acquire_lower args _) rfl
                    (fun reach q a' b' => dispatch_tail_wait_syncEdge reach _ q _ a' b')
                    (fun args => dispatch_head_wait_ge_lower args _ _)⟩
                | rLdField _ _ _ rnd f =>
                  simp only [extRecvNext] at heq
                  by_cases hf : f < S.numFields
                  · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    let p := S.slotAddr (bx / 2) g r (rnd % S.ringCap) ⟨f, hf⟩
                    exact ⟨rfl, .plainPutWarpLoad p p (fun args => put_warp_singleton_lower args p p)⟩
                  · simp only [dif_neg hf] at heq; cases heq
                | rStOut baseOff _ _ rnd f _ =>
                  simp only [extRecvNext] at heq
                  by_cases hf : f < S.numFields
                  · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    let p := S.outAddr r (baseOff + rnd) ⟨f, hf⟩
                    exact ⟨rfl, .plainPutWarpStore p p (fun args => put_warp_singleton_lower args p p)⟩
                  · simp only [dif_neg hf] at heq; cases heq
                | rStHead _ _ _ =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  rcases hv.1 with hRep | hUnrep
                  · refine ⟨rfl, ?_⟩
                    change RingEventBackedByKernels v (.access .store _ v.headMode)
                    rw [hRep]
                    exact .headStoreRepaired _ hRep (fun args => dispatch_head_store_repaired_lower args _)
                  · refine ⟨rfl, ?_⟩
                    change RingEventBackedByKernels v (.access .store _ v.headMode)
                    rw [hUnrep]
                    exact .headStoreUnrepaired _ hUnrep (fun args => dispatch_head_store_unrepaired_lower args _)
                | _ => simp [extRecvNext] at heq
              · simp only [dif_neg hg] at heq; cases heq
            · simp only [dif_neg hr] at heq; cases heq
        · simp only [dif_neg hCh] at heq; cases heq

/-! ## 5. Unconditional `SoundLaunch` for `extRingLaunch` -/

private theorem ext_agent_within_refl : ∀ a : Agent, a.within a
  | .rank _ => rfl
  | .cta _ => rfl
  | .group _ _ => ⟨rfl, rfl⟩
  | .thread _ _ _ => rfl

private theorem extSenderNext_singleton (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (a : Agent) (pc : ExtPC)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extSenderNext S v ch s d a pc = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ ctr cmp n m, h.event = .wait ctr cmp n m ∧ ctr.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  cases pc with
  | sStartOff | sEndOff | sWaitHead _ =>
    simp [extSenderNext, eStNat, eWaitGe] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rintro ⟨b, hb, _⟩; simp [Event.bump?] at hb
    · rintro ⟨ctr, cmp, n, m, hw, hbar⟩; simp at hw
      try (rcases hw with ⟨rfl, _⟩; simp [Counter.IsBarrier] at hbar)
    · rintro ⟨tr, ht⟩; simp at ht
  | sSendHead idx =>
    simp only [extSenderNext] at heq
    by_cases hi : idx < (S.chSliceTokens ch).length
    · simp only [dif_pos hi, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [eStInt, Event.bump?] at hb
      · rintro ⟨ctr, cmp, n, m, hw, _⟩; simp [eStInt] at hw
      · rintro ⟨tr, ht⟩; simp [eStInt] at ht
    · simp only [dif_neg hi] at heq; cases heq
  | sWriteField _ _ f =>
    simp only [extSenderNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [eStCell, Event.bump?] at hb
      · rintro ⟨ctr, cmp, n, m, hw, _⟩; simp [eStCell] at hw
      · rintro ⟨tr, ht⟩; simp [eStCell] at ht
    · simp only [dif_neg hf] at heq; cases heq
  | sTail _ =>
    simp only [extSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [eStNat, Event.bump?] at hb
      · rintro ⟨ctr, cmp, n, m, hw, _⟩; simp [eStNat] at hw
      · rintro ⟨tr, htr⟩; simp [eStNat] at htr
  | _ => simp [extSenderNext] at heq

private theorem extRecvNext_singleton (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (a : Agent) (pc : ExtPC)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : extRecvNext S v ch s d a pc = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ ctr cmp n m, h.event = .wait ctr cmp n m ∧ ctr.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  cases pc with
  | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
  | rLdEnd _ _ | rWaitTail _ _ _ | rStHead _ _ _ =>
    simp [extRecvNext, eStNat, eLdCell, eWaitNeZero, eWaitGe] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rintro ⟨b, hb, _⟩; simp [Event.bump?] at hb
    · rintro ⟨ctr, cmp, n, m, hw, hbar⟩; simp at hw
      try (rcases hw with ⟨rfl, _⟩; simp [Counter.IsBarrier] at hbar)
    · rintro ⟨tr, ht⟩; simp at ht
  | rLdField _ _ _ _ f | rStOut _ _ _ _ f _ =>
    simp only [extRecvNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [eLdCell, eStCell, Event.bump?] at hb
      · rintro ⟨ctr, cmp, n, m, hw, _⟩; simp [eLdCell, eStCell] at hw
      · rintro ⟨tr, ht⟩; simp [eLdCell, eStCell] at ht
    · simp only [dif_neg hf] at heq; cases heq
  | _ => simp [extRecvNext] at heq

private theorem extRingProgram_singleton (S : ExtRingSchema) (v : ExtVariant) (a : Agent)
    (pc : ExtPC) (s : DistState) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → ExtPC)
    (heq : (extRingProgram S v a).next pc s = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ (∃ ct g, a = .group ct g) ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ ctr cmp n m, h.event = .wait ctr cmp n m ∧ ctr.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  dsimp [extRingProgram] at heq
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at heq
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at heq
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at heq
      | nil =>
        dsimp only at heq
        by_cases hCh : bx / 2 < S.numChannels
        · simp only [dif_pos hCh] at heq
          by_cases hEven : bx % 2 = 0
          · simp only [if_pos hEven] at heq
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at heq
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at heq
                obtain ⟨ht, ha, hb, hw, hi⟩ :=
                  extSenderNext_singleton S v ⟨bx / 2, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ _ pc h t k heq
                exact ⟨ht, ha, ⟨⟨r, [bx]⟩, g, rfl⟩, hb, hw, hi⟩
              · simp only [dif_neg hg] at heq; cases heq
            · simp only [dif_neg hr] at heq; cases heq
          · simp only [if_neg hEven] at heq
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at heq
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at heq
                obtain ⟨ht, ha, hb, hw, hi⟩ :=
                  extRecvNext_singleton S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ _ pc h t k heq
                exact ⟨ht, ha, ⟨⟨r, [bx]⟩, g, rfl⟩, hb, hw, hi⟩
              · simp only [dif_neg hg] at heq; cases heq
            · simp only [dif_neg hr] at heq; cases heq
        · simp only [dif_neg hCh] at heq; cases heq

private def ExtSoundInv (_S : ExtRingSchema) (_v : ExtVariant) (c : Config ExtPC) : Prop :=
  c.pending = [] ∧
  (∀ a h t k, c.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ (∃ ct g, a = .group ct g) ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ ctr cmp n m, h.event = .wait ctr cmp n m ∧ ctr.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr)) ∧
  (∀ a pc, c.pc a = some (.ready pc) → ∃ ct g, a = .group ct g) ∧
  (∀ x ∈ c.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ ct g t, x.owner ≠ .thread ct g t) ∧
    (∀ e, x.event? = some e →
      (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ ctr cmp n m, e.2 = .wait ctr cmp n m → ¬ ctr.IsBarrier)))

private theorem extSoundInv_init (S : ExtRingSchema) (v : ExtVariant) (σ : DistState) :
    ExtSoundInv S v ((extRingLaunch S v).initial σ) := by
  refine ⟨rfl, ?_, ?_, fun _ hx => by cases hx⟩
  · intro a h t k hp
    simp only [Launch.initial, extRingLaunch] at hp
    match a with
    | .group ⟨r, [bx]⟩ g =>
      dsimp only at hp
      split_ifs at hp <;> simp at hp
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp
  · intro a pc hp
    simp only [Launch.initial, extRingLaunch] at hp
    match a with
    | .group ct g => exact ⟨ct, g, rfl⟩
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp

private theorem extSoundInv_step {S : ExtRingSchema} {v : ExtVariant}
    {c c' : Config ExtPC} {ch : Choice}
    (hi : ExtSoundInv S v c) (hs : step (extRingLaunch S v) c ch c') : ExtSoundInv S v c' := by
  rcases hi with ⟨hPend, hWait, hReady, hHist⟩
  cases hs with
  | @segment a pc seg mem atPC =>
    obtain ⟨ct, g, rfl⟩ := hReady a pc atPC
    refine ⟨hPend, ?_, ?_, ?_⟩
    · intro b h t k hp
      by_cases hb : b = .group ct g
      · subst hb
        simp only [Function.update_self] at hp
        cases hn : (extRingProgram S v (.group ct g)).next pc c.mem with
        | finish => simp [extRingLaunch, hn, Next.cursor] at hp
        | emitGroup h' t' k' =>
          simp [extRingLaunch, hn, Next.cursor] at hp
          rcases hp with ⟨rfl, rfl, _⟩
          exact extRingProgram_singleton S v (.group ct g) pc c.mem _ _ _ hn
      · simp only [Function.update_of_ne hb] at hp; exact hWait b h t k hp
    · intro b pc' hp
      by_cases hb : b = .group ct g
      · subst hb; exact ⟨ct, g, rfl⟩
      · simp only [Function.update_of_ne hb] at hp; exact hReady b pc' hp
    · intro x hx
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hHist x hx
      · refine ⟨fun b hb => by simp [Occurrence.program?, Occurrence.owner] at hb ⊢; exact hb,
          fun _ _ _ hne => by simp [Occurrence.owner] at hne,
          fun _ he => by cases he⟩
  | @fire a h t k final values atPC owned events =>
    obtain ⟨rfl, hAct, ⟨ct, g, rfl⟩, hNoBar, hNoWaitBar, hNoInit⟩ := hWait a h t k atPC
    cases events with
    | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
      cases frest
      have hPend' : pend = [] := by
        cases f1 with
        | initiate _ _ _ => exact absurd ⟨_, rfl⟩ hNoInit
        | _ => exact hPend
      refine ⟨hPend', ?_, ?_, ?_⟩
      · intro b h' t' k' hp
        by_cases hb : b = .group ct g
        · subst hb; simp at hp
        · simp only [Function.update_of_ne hb] at hp; exact hWait b h' t' k' hp
      · intro b pc' hp
        by_cases hb : b = .group ct g
        · subst hb; exact ⟨ct, g, rfl⟩
        · simp only [Function.update_of_ne hb] at hp; exact hReady b pc' hp
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx
        · refine ⟨fun b hb => by simp [Occurrence.program?, Occurrence.owner, hAct] at hb ⊢; exact hb,
            fun _ _ _ hne => by simp [Occurrence.owner, hAct] at hne,
            fun e he => by
              simp [Occurrence.event?] at he; rcases he with rfl
              exact ⟨fun b hb hbar => hNoBar ⟨b, hb, hbar⟩,
                     fun ctr cmp n m hw hbar => hNoWaitBar ⟨ctr, cmp, n, m, hw, hbar⟩⟩⟩
  | @deliver pre post o _ _ hEq =>
    rw [hPend] at hEq; cases pre <;> cases hEq

private theorem extSoundInv_run {S : ExtRingSchema} {v : ExtVariant} {σ : DistState}
    {sched : Schedule} {f : Config ExtPC}
    (hRun : Run (extRingLaunch S v) ((extRingLaunch S v).initial σ) sched f) :
    ExtSoundInv S v f := by
  have hGo : ∀ {u w : Config ExtPC} {cs : Schedule},
      Run (extRingLaunch S v) u cs w → ExtSoundInv S v u → ExtSoundInv S v w := by
    intro u w cs hr hu
    induction hr with
    | nil => exact hu
    | cons st _ ih => exact ih (extSoundInv_step hu st)
  exact hGo hRun (extSoundInv_init S v σ)

/-- **Unconditional `SoundLaunch` for `extRingLaunch S v`** (all schemas and variants). -/
theorem extRingLaunch_soundLaunch (S : ExtRingSchema) (v : ExtVariant) :
    SoundLaunch (extRingLaunch S v) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  pidLength a c hStart hCta := by
    simp only [extRingLaunch] at hStart ⊢
    match a with
    | .group ⟨r, [bx]⟩ g =>
      simp [Agent.cta?] at hCta; subst hCta; rfl
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hStart
  groups a pc s h t k heq := by
    obtain ⟨rfl, hAct, -, -, -, -⟩ := extRingProgram_singleton S v a pc s h t k heq
    refine ⟨Or.inl rfl, ?_⟩
    intro x hx
    simp only [List.mem_singleton] at hx
    subst hx
    rw [hAct]
    exact ext_agent_within_refl a
  nestedPath s sched f hRun x hx y hy a hpx hpy := by
    have ⟨_, _, _, hHist⟩ := extSoundInv_run hRun
    have hox := (hHist x hx).1 a hpx
    have hoy := (hHist y hy).1 a hpy
    rw [hox, hoy]
    exact Or.inl (ext_agent_within_refl a)
  uniqueThreadPath s sched f hRun x hx _ _ ct g t hox := by
    have ⟨_, _, _, hHist⟩ := extSoundInv_run hRun
    exact absurd hox ((hHist x hx).2.1 ct g t)
  rosters s sched f hRun := by
    have ⟨_, _, _, hHist⟩ := extSoundInv_run hRun
    intro pre x post hTr c hBar
    have hMem : x ∈ f.history.filterMap Occurrence.event? := by
      change x ∈ f.trace; rw [hTr]; simp
    obtain ⟨occ, hOcc, hEv⟩ := List.mem_filterMap.mp hMem
    have hBarFree := (hHist occ hOcc).2.2 x hEv
    refine ⟨fun b hb hbc => ?_, fun cmp n m _ hw _ => ?_⟩
    · subst hbc; exact absurd hBar (hBarFree.1 b hb)
    · exact absurd hBar (hBarFree.2 c cmp n m hw)

/-! ## 6. Compact Inductive Invariant, `DRF`, `¬ Fault`, Liveness & `ImplementsAll` -/

/-- Minimal post-notify initial state required by the extended multi-channel chunked ring engine:
all `numChannels × numRanks × numRanks` channel metadata words start at `0`, and
`rank_prefix_matrix[s, d]` holds `S.rankPrefixVal s d`. -/
structure ExtRingInit (S : ExtRingSchema) (σ : DistState) : Prop where
  startOffZero : ∀ c : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    σ.cell (chStartOff c.val s.val d.val) = .of .nat 0
  endOffZero : ∀ c : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    σ.cell (chEndOff c.val s.val d.val) = .of .nat 0
  tailZero : ∀ c : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    σ.cell (chTailAddr c.val s.val d.val) = .of .nat 0
  headZero : ∀ c : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    σ.cell (chHeadAddr c.val s.val d.val) = .of .nat 0
  rankPrefix : ∀ s d : Fin S.numRanks,
    σ.cell (rankPrefixAddr s.val d.val) = .of .nat (S.rankPrefixVal s d)

/-- Program-order + `ReadsFrom`/`SyncEdge` sub-relation of `HB` (zero `CountingEdge`s,
monotone under history append). -/
private def SimpleDirectHB {P : Type} (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
     (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c, m) ∧
       ReadsFrom h i j c ∧ SyncEdge l.reach p a b))

private def SimpleHB {P : Type} (l : Launch P) (h : History) (p : Addr) : Nat → Nat → Prop :=
  Relation.TransGen (SimpleDirectHB l h p)

private def SimpleDRF {P : Type} (l : Launch P) (h : History) : Prop :=
  ∀ i j x y p k k' m m', i < j → h[i]? = some x → h[j]? = some y →
    x.access p k m → y.access p k' m' → (k.writes = Bool.true ∨ k'.writes = Bool.true) →
    ¬ Mode.AtomicFor x.owner y.owner m m' → SimpleHB l h p i j

private theorem simpleHB_to_hb {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hs : SimpleHB l h p i j) : HB l h p i j := by
  induction hs with
  | single e =>
    rcases e with ⟨x, y, hx, hy, hlt, hpo | hsync⟩
    · exact .single ⟨x, y, hx, hy, hlt, Or.inl hpo⟩
    · exact .single ⟨x, y, hx, hy, hlt, Or.inr (Or.inr (Or.inr (Or.inl hsync)))⟩
  | tail _ e ih =>
    rcases e with ⟨x, y, hx, hy, hlt, hpo | hsync⟩
    · exact .tail ih ⟨x, y, hx, hy, hlt, Or.inl hpo⟩
    · exact .tail ih ⟨x, y, hx, hy, hlt, Or.inr (Or.inr (Or.inr (Or.inl hsync)))⟩

private theorem simpleDirectHB_append {P : Type} {l : Launch P} {h ext : History} {p : Addr}
    {i j : Nat} (hd : SimpleDirectHB l h p i j) : SimpleDirectHB l (h ++ ext) p i j := by
  rcases hd with ⟨x, y, hx, hy, hlt, hbody⟩
  have hi : i < h.length := by
    by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hx; cases hx
  have hj : j < h.length := by
    by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
  refine ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx,
    by rw [List.getElem?_append_left hj]; exact hy, hlt, ?_⟩
  rcases hbody with hpo | ⟨a, b, c, m, ex, ey, hrel, hrf, hsync⟩
  · exact Or.inl hpo
  · exact Or.inr ⟨a, b, c, m, ex, ey, hrel,
      ⟨hrf.1, fun k z hki hkj hkz =>
        hrf.2.1 k z hki hkj (by rw [List.getElem?_append_left (by omega)] at hkz; exact hkz),
        hrf.2.2⟩,
      hsync⟩

private theorem simpleHB_append {P : Type} {l : Launch P} {h ext : History} {p : Addr}
    {i j : Nat} (hs : SimpleHB l h p i j) : SimpleHB l (h ++ ext) p i j := by
  induction hs with
  | single e => exact .single (simpleDirectHB_append e)
  | tail _ e ih => exact .tail ih (simpleDirectHB_append e)

private theorem mod_ne_of_lt_add {R k₁ k₂ : Nat} (hLt : k₁ < k₂) (hClose : k₂ < k₁ + R) :
    k₁ % R ≠ k₂ % R := by
  intro hEq
  have h1 := Nat.div_add_mod k₁ R
  have h2 := Nat.div_add_mod k₂ R
  have hD1 : k₁ / R < k₂ / R := by
    by_contra hGe
    have : R * (k₂ / R) ≤ R * (k₁ / R) := Nat.mul_le_mul_left R (Nat.le_of_not_lt hGe)
    omega
  have hStep : R * (k₁ / R + 1) ≤ R * (k₂ / R) := Nat.mul_le_mul_left R hD1
  rw [Nat.mul_add, Nat.mul_one] at hStep
  omega

/-- Sender phase in `extRingLaunch S repairedExtVariant`. -/
inductive ExtSPhase where
  | startOff (w : Bool)
  | endOff (w : Bool)
  | sendHead (idx : Nat) (w : Bool)
  | waitHead (b : Nat) (w : Bool)
  | writeField (b k f : Nat) (w : Bool)
  | writeTail (b : Nat) (w : Bool)
  | done (fin : Bool)
  deriving DecidableEq

/-- Receiver phase in `extRingLaunch S repairedExtVariant`. -/
inductive ExtRPhase where
  | ldRankPrefix (w : Bool)
  | waitStart (w : Bool)
  | ldStart (w : Bool)
  | stRecvChOff (w : Bool)
  | waitEnd (w : Bool)
  | ldEnd (w : Bool)
  | waitTail (b : Nat) (w : Bool)
  | ldField (b k f : Nat) (w : Bool)
  | stOut (b k f : Nat) (w : Bool)
  | stHead (b : Nat) (w : Bool)
  | done (fin : Bool)
  deriving DecidableEq

def ExtSPhase.Valid (sliceLen len chunk ringCap numFields : Nat) : ExtSPhase → Prop
  | .startOff _ => True
  | .endOff _ => True
  | .sendHead idx _ => idx < sliceLen
  | .waitHead b _ => b * chunk < len ∧ ringCap < (b + 1) * chunk
  | .writeField b k f _ => b * chunk ≤ k ∧ k < min ((b + 1) * chunk) len ∧ f < numFields
  | .writeTail b _ => b * chunk < len
  | .done _ => True

def ExtRPhase.Valid (hasPrev : Bool) (len chunk numFields : Nat) : ExtRPhase → Prop
  | .ldRankPrefix _ => hasPrev = Bool.true
  | .waitStart _ => True
  | .ldStart _ => True
  | .stRecvChOff _ => True
  | .waitEnd _ => True
  | .ldEnd _ => True
  | .waitTail b _ => b * chunk < len
  | .ldField b k f _ => b * chunk ≤ k ∧ k < min ((b + 1) * chunk) len ∧ f < numFields
  | .stOut b k f _ => b * chunk ≤ k ∧ k < min ((b + 1) * chunk) len ∧ f < numFields
  | .stHead b _ => b * chunk < len
  | .done _ => True

def ExtSPhase.startDone : ExtSPhase → Bool
  | .startOff _ => Bool.false
  | _ => Bool.true

def ExtSPhase.endDone : ExtSPhase → Bool
  | .startOff _ | .endOff _ => Bool.false
  | _ => Bool.true

def ExtSPhase.sendHeadWritten (sliceLen : Nat) : ExtSPhase → Nat
  | .startOff _ | .endOff _ => 0
  | .sendHead idx _ => idx
  | _ => sliceLen

def ExtSPhase.tailCount (len chunk : Nat) : ExtSPhase → Nat
  | .startOff _ | .endOff _ | .sendHead _ _ => 0
  | .waitHead b _ | .writeField b _ _ _ | .writeTail b _ => b * chunk
  | .done _ => len

def ExtSPhase.slotWritten (len chunk f : Nat) : ExtSPhase → Nat
  | .startOff _ | .endOff _ | .sendHead _ _ => 0
  | .waitHead b _ => b * chunk
  | .writeField _ k f' _ => if f < f' then k + 1 else k
  | .writeTail b _ => min ((b + 1) * chunk) len
  | .done _ => len

def ExtSPhase.slotCeiling (len chunk : Nat) : ExtSPhase → Nat
  | .startOff _ | .endOff _ | .sendHead _ _ => 0
  | .waitHead b _ => b * chunk
  | .writeField b _ _ _ | .writeTail b _ => min ((b + 1) * chunk) len
  | .done _ => len

def ExtRPhase.startWaited : ExtRPhase → Bool
  | .ldRankPrefix _ | .waitStart _ => Bool.false
  | _ => Bool.true

def ExtRPhase.endWaited : ExtRPhase → Bool
  | .ldRankPrefix _ | .waitStart _ | .ldStart _ | .stRecvChOff _ | .waitEnd _ => Bool.false
  | _ => Bool.true

def ExtRPhase.recvChOffDone : ExtRPhase → Bool
  | .ldRankPrefix _ | .waitStart _ | .ldStart _ | .stRecvChOff _ => Bool.false
  | _ => Bool.true

def ExtRPhase.headCount (len chunk : Nat) : ExtRPhase → Nat
  | .ldRankPrefix _ | .waitStart _ | .ldStart _ | .stRecvChOff _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail b _ | .ldField b _ _ _ | .stOut b _ _ _ | .stHead b _ => b * chunk
  | .done _ => len

def ExtRPhase.tailWaited (len chunk : Nat) : ExtRPhase → Nat
  | .ldRankPrefix _ | .waitStart _ | .ldStart _ | .stRecvChOff _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail b _ => b * chunk
  | .ldField b _ _ _ | .stOut b _ _ _ | .stHead b _ => min ((b + 1) * chunk) len
  | .done _ => len

def ExtRPhase.slotRead (len chunk f : Nat) : ExtRPhase → Nat
  | .ldRankPrefix _ | .waitStart _ | .ldStart _ | .stRecvChOff _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail b _ => b * chunk
  | .ldField _ k f' _ => if f < f' then k + 1 else k
  | .stOut _ k f' _ => if f ≤ f' then k + 1 else k
  | .stHead b _ => min ((b + 1) * chunk) len
  | .done _ => len

def ExtRPhase.outWritten (len chunk f : Nat) : ExtRPhase → Nat
  | .ldRankPrefix _ | .waitStart _ | .ldStart _ | .stRecvChOff _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail b _ => b * chunk
  | .ldField _ k f' _ => if f < f' then k + 1 else k
  | .stOut _ k f' _ => if f < f' then k + 1 else k
  | .stHead b _ => min ((b + 1) * chunk) len
  | .done _ => len

private theorem extSPhase_bounds {sliceLen len chunk ringCap numFields : Nat} {ph : ExtSPhase}
    (hv : ph.Valid sliceLen len chunk ringCap numFields) (f : Nat) :
    ph.tailCount len chunk ≤ ph.slotWritten len chunk f ∧
    ph.slotWritten len chunk f ≤ ph.slotCeiling len chunk ∧
    ph.slotCeiling len chunk ≤ len := by
  cases ph with
  | startOff _ | endOff _ | sendHead _ _ =>
    simp [ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling]
  | waitHead b _ =>
    rcases hv with ⟨hb, _⟩
    simp [ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling]; omega
  | writeField b k f' _ =>
    rcases hv with ⟨h1, h2, _⟩
    simp only [ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling]
    exact ⟨by split_ifs <;> omega, by split_ifs <;> omega, by omega⟩
  | writeTail b _ =>
    simp [ExtSPhase.Valid] at hv
    simp [ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling]
    rw [Nat.add_mul, Nat.one_mul]; omega
  | done _ =>
    simp [ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling]

private theorem extRPhase_bounds {hasPrev : Bool} {len chunk numFields : Nat} {ph : ExtRPhase}
    (hv : ph.Valid hasPrev len chunk numFields) (f : Nat) :
    ph.headCount len chunk ≤ ph.outWritten len chunk f ∧
    ph.outWritten len chunk f ≤ ph.slotRead len chunk f ∧
    ph.slotRead len chunk f ≤ ph.tailWaited len chunk ∧
    ph.tailWaited len chunk ≤ len := by
  cases ph with
  | ldRankPrefix _ | waitStart _ | ldStart _ | stRecvChOff _ | waitEnd _ | ldEnd _ =>
    simp [ExtRPhase.headCount, ExtRPhase.outWritten, ExtRPhase.slotRead, ExtRPhase.tailWaited]
  | waitTail b _ =>
    simp [ExtRPhase.Valid] at hv
    simp [ExtRPhase.headCount, ExtRPhase.outWritten, ExtRPhase.slotRead, ExtRPhase.tailWaited]; omega
  | ldField b k f' _ | stOut b k f' _ =>
    rcases hv with ⟨h1, h2, _⟩
    simp only [ExtRPhase.headCount, ExtRPhase.outWritten, ExtRPhase.slotRead, ExtRPhase.tailWaited]
    exact ⟨by split_ifs <;> omega, by split_ifs <;> omega, by split_ifs <;> omega, by omega⟩
  | stHead b _ =>
    simp [ExtRPhase.Valid] at hv
    simp [ExtRPhase.headCount, ExtRPhase.outWritten, ExtRPhase.slotRead, ExtRPhase.tailWaited]
    rw [Nat.add_mul, Nat.one_mul]; omega
  | done _ =>
    simp [ExtRPhase.headCount, ExtRPhase.outWritten, ExtRPhase.slotRead, ExtRPhase.tailWaited]

/-- Exact S4 cursor for sender phase in `extRingLaunch S repairedExtVariant`. -/
def extSenderPhaseCursor (S : ExtRingSchema) (ch : Fin S.numChannels)
    (s d : Fin S.numRanks) : ExtSPhase → Option (Cursor ExtPC)
  | .startOff Bool.false => some (.ready .sStartOff)
  | .startOff Bool.true =>
    let a := extSenderGroup ch.val s.val d.val
    some (.waiting (eStNat a (chStartOff ch.val s.val d.val) eSysRlx (encodeOffset (S.chStartVal ch s d))) []
      (fun _ => .sEndOff))
  | .endOff Bool.false => some (.ready .sEndOff)
  | .endOff Bool.true =>
    let a := extSenderGroup ch.val s.val d.val
    some (.waiting (eStNat a (chEndOff ch.val s.val d.val) eSysRlx (encodeOffset (S.chEndVal ch s d))) []
      (fun _ =>
        if 0 < (S.chSliceTokens ch).length then .sSendHead 0
        else extSenderEnterChunk S repairedExtVariant (S.chRouteLen ch s d) 0))
  | .sendHead idx Bool.false => some (.ready (.sSendHead idx))
  | .sendHead idx Bool.true =>
    if hIdx : idx < (S.chSliceTokens ch).length then
      let a := extSenderGroup ch.val s.val d.val
      let tok := (S.chSliceTokens ch)[idx]'hIdx
      some (.waiting (eStInt a (chSendHeadAddr s.val tok.val d.val) .plain (S.sendHeadVal ch s tok d)) []
        (fun _ =>
          if idx + 1 < (S.chSliceTokens ch).length then .sSendHead (idx + 1)
          else extSenderEnterChunk S repairedExtVariant (S.chRouteLen ch s d) 0))
    else none
  | .waitHead b Bool.false => some (.ready (.sWaitHead b))
  | .waitHead b Bool.true =>
    let a := extSenderGroup ch.val s.val d.val
    some (.waiting (eWaitGe a (chHeadAddr ch.val s.val d.val) ((b + 1) * S.chunk - S.ringCap)) []
      (fun _ => if 0 < S.numFields then .sWriteField b (b * S.chunk) 0 else .sTail b))
  | .writeField b k f Bool.false => some (.ready (.sWriteField b k f))
  | .writeField b k f Bool.true =>
    if hf : f < S.numFields then
      let a := extSenderGroup ch.val s.val d.val
      some (.waiting
        (eStCell a (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain
          (S.itemVal ch s d k ⟨f, hf⟩)) []
        (fun _ =>
          if f + 1 < S.numFields then .sWriteField b k (f + 1)
          else if k + 1 < S.chunkEnd (S.chRouteLen ch s d) b then .sWriteField b (k + 1) 0
          else .sTail b))
    else none
  | .writeTail b Bool.false => some (.ready (.sTail b))
  | .writeTail b Bool.true =>
    let a := extSenderGroup ch.val s.val d.val
    some (.waiting (eStNat a (chTailAddr ch.val s.val d.val) eSysRel (S.chunkEnd (S.chRouteLen ch s d) b)) []
      (fun _ => extSenderEnterChunk S repairedExtVariant (S.chRouteLen ch s d) (b + 1)))
  | .done Bool.false => some (.ready .done)
  | .done Bool.true => none

/-- Exact S4 cursor for receiver phase in `extRingLaunch S repairedExtVariant`. -/
def extRecvPhaseCursor (S : ExtRingSchema) (ch : Fin S.numChannels)
    (s d : Fin S.numRanks) : ExtRPhase → Option (Cursor ExtPC)
  | .ldRankPrefix Bool.false => some (.ready .rLdRankPrefix)
  | .ldRankPrefix Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    some (.waiting (eLdCell a (rankPrefixAddr (s.val - 1) d.val) .plain) []
      (fun vs => .rWaitStart (readNatD' (vs[0]?.join))))
  | .waitStart Bool.false => some (.ready (.rWaitStart (S.rankOffsetVal s d)))
  | .waitStart Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    some (.waiting (eWaitNeZero a (chStartOff ch.val s.val d.val)) []
      (fun _ => .rLdStart (S.rankOffsetVal s d)))
  | .ldStart Bool.false => some (.ready (.rLdStart (S.rankOffsetVal s d)))
  | .ldStart Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    some (.waiting (eLdCell a (chStartOff ch.val s.val d.val) eSysRlx) []
      (fun vs => .rStRecvChOff (S.rankOffsetVal s d) (decodeOffset (readNatD' (vs[0]?.join)))))
  | .stRecvChOff Bool.false => some (.ready (.rStRecvChOff (S.rankOffsetVal s d) (S.chStartVal ch s d)))
  | .stRecvChOff Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    some (.waiting (eStNat a (chRecvOffsetAddr ch.val s.val d.val) .plain (S.chStartVal ch s d)) []
      (fun _ => .rWaitEnd (S.rankOffsetVal s d) (S.chStartVal ch s d)))
  | .waitEnd Bool.false => some (.ready (.rWaitEnd (S.rankOffsetVal s d) (S.chStartVal ch s d)))
  | .waitEnd Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    some (.waiting (eWaitNeZero a (chEndOff ch.val s.val d.val)) []
      (fun _ => .rLdEnd (S.rankOffsetVal s d) (S.chStartVal ch s d)))
  | .ldEnd Bool.false => some (.ready (.rLdEnd (S.rankOffsetVal s d) (S.chStartVal ch s d)))
  | .ldEnd Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    some (.waiting (eLdCell a (chEndOff ch.val s.val d.val) eSysRlx) []
      (fun vs =>
        let chEn := decodeOffset (readNatD' (vs[0]?.join))
        let rem := chEn - S.chStartVal ch s d
        let baseOff := S.rankOffsetVal s d + S.chStartVal ch s d
        if 0 < rem then .rWaitTail baseOff rem 0 else .done))
  | .waitTail b Bool.false =>
    some (.ready (.rWaitTail (S.rankOffsetVal s d + S.chStartVal ch s d) (S.chRouteLen ch s d) b))
  | .waitTail b Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    let baseOff := S.rankOffsetVal s d + S.chStartVal ch s d
    let rem := S.chRouteLen ch s d
    some (.waiting (eWaitGe a (chTailAddr ch.val s.val d.val) (S.chunkEnd rem b)) []
      (fun _ => if 0 < S.numFields then .rLdField baseOff rem b (b * S.chunk) 0 else .rStHead baseOff rem b))
  | .ldField b k f Bool.false =>
    some (.ready (.rLdField (S.rankOffsetVal s d + S.chStartVal ch s d) (S.chRouteLen ch s d) b k f))
  | .ldField b k f Bool.true =>
    if hf : f < S.numFields then
      let a := extRecvGroup ch.val d.val s.val
      let baseOff := S.rankOffsetVal s d + S.chStartVal ch s d
      let rem := S.chRouteLen ch s d
      some (.waiting (eLdCell a (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain) []
        (fun vs => .rStOut baseOff rem b k f ((vs[0]?.join).getD (.of .nat 0))))
    else none
  | .stOut b k f Bool.false =>
    if hf : f < S.numFields then
      some (.ready (.rStOut (S.rankOffsetVal s d + S.chStartVal ch s d) (S.chRouteLen ch s d) b k f
        (S.itemVal ch s d k ⟨f, hf⟩)))
    else none
  | .stOut b k f Bool.true =>
    if hf : f < S.numFields then
      let a := extRecvGroup ch.val d.val s.val
      let baseOff := S.rankOffsetVal s d + S.chStartVal ch s d
      let rem := S.chRouteLen ch s d
      some (.waiting
        (eStCell a (S.outAddr d.val (baseOff + k) ⟨f, hf⟩) .plain (S.itemVal ch s d k ⟨f, hf⟩)) []
        (fun _ =>
          if f + 1 < S.numFields then .rLdField baseOff rem b k (f + 1)
          else if k + 1 < S.chunkEnd rem b then .rLdField baseOff rem b (k + 1) 0
          else .rStHead baseOff rem b))
    else none
  | .stHead b Bool.false =>
    some (.ready (.rStHead (S.rankOffsetVal s d + S.chStartVal ch s d) (S.chRouteLen ch s d) b))
  | .stHead b Bool.true =>
    let a := extRecvGroup ch.val d.val s.val
    let baseOff := S.rankOffsetVal s d + S.chStartVal ch s d
    let rem := S.chRouteLen ch s d
    some (.waiting (eStNat a (chHeadAddr ch.val s.val d.val) eSysRel (S.chunkEnd rem b)) []
      (fun _ => if (b + 1) * S.chunk < rem then .rWaitTail baseOff rem (b + 1) else .done))
  | .done Bool.false => some (.ready .done)
  | .done Bool.true => none

/-- Access discipline invariant for every occurrence recorded in `c.history`. -/
private def ExtOccAccessOk (S : ExtRingSchema)
    (sPh : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtSPhase)
    (rPh : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtRPhase)
    (slotRound : Nat → Nat) (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop :=
  (IsExtCtrlAddr p ∧ ∃ o, m = .atomic .sys o) ∨
  (p.region = "rank_prefix_matrix" ∧ k = .load) ∨
  (∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks, ∃ t ∈ S.chSliceTokens ch,
    p = chSendHeadAddr s.val t.val d.val ∧ x.program? = some (extSenderGroup ch.val s.val d.val)) ∨
  (∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks,
    p = chRecvOffsetAddr ch.val s.val d.val ∧ x.program? = some (extRecvGroup ch.val d.val s.val)) ∨
  (∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks, ∃ r < S.chRouteLen ch s d, ∃ fld : Fin S.numFields,
    p = S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + r) fld ∧
    x.program? = some (extRecvGroup ch.val d.val s.val)) ∨
  (∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks, ∃ fld : Fin S.numFields,
    p = S.slotAddr ch.val s.val d.val (slotRound i % S.ringCap) fld ∧
    ((x.program? = some (extSenderGroup ch.val s.val d.val) ∧
      slotRound i < (sPh ch s d).slotWritten (S.chRouteLen ch s d) S.chunk fld.val) ∨
     (x.program? = some (extRecvGroup ch.val d.val s.val) ∧
      slotRound i < (rPh ch s d).slotRead (S.chRouteLen ch s d) S.chunk fld.val)))

/-- Compact inductive invariant for `extRingLaunch S repairedExtVariant`. -/
private structure ExtInv (S : ExtRingSchema) (σ₀ : DistState) (c : Config ExtPC) where
  sPh : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtSPhase
  rPh : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtRPhase
  slotRound : Nat → Nat
  pending : c.pending = []
  validS : ∀ ch s d, (sPh ch s d).Valid (S.chSliceTokens ch).length (S.chRouteLen ch s d) S.chunk S.ringCap S.numFields
  validR : ∀ ch s d, (rPh ch s d).Valid (decide (0 < s.val)) (S.chRouteLen ch s d) S.chunk S.numFields
  pcS : ∀ ch s d, c.pc (extSenderGroup ch.val s.val d.val) = extSenderPhaseCursor S ch s d (sPh ch s d)
  pcR : ∀ ch s d, c.pc (extRecvGroup ch.val d.val s.val) = extRecvPhaseCursor S ch s d (rPh ch s d)
  pcOther : ∀ a,
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, a ≠ extSenderGroup ch.val s.val d.val) →
    (∀ ch : Fin S.numChannels, ∀ d s : Fin S.numRanks, a ≠ extRecvGroup ch.val d.val s.val) →
    c.pc a = none
  coupled : ∀ ch s d,
    ((rPh ch s d).startWaited = Bool.true → (sPh ch s d).startDone = Bool.true) ∧
    ((rPh ch s d).endWaited = Bool.true → (sPh ch s d).endDone = Bool.true) ∧
    (rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk ≤ (sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk ∧
    (sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk ≤ (rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk + S.ringCap
  memStart : ∀ ch s d,
    c.mem.cell (chStartOff ch.val s.val d.val) =
      .of .nat (if (sPh ch s d).startDone then encodeOffset (S.chStartVal ch s d) else 0)
  memEnd : ∀ ch s d,
    c.mem.cell (chEndOff ch.val s.val d.val) =
      .of .nat (if (sPh ch s d).endDone then encodeOffset (S.chEndVal ch s d) else 0)
  memTail : ∀ ch s d,
    c.mem.cell (chTailAddr ch.val s.val d.val) =
      .of .nat ((sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk)
  memHead : ∀ ch s d,
    c.mem.cell (chHeadAddr ch.val s.val d.val) =
      .of .nat ((rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk)
  memRankPrefix : ∀ s d,
    c.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (S.rankPrefixVal s d)
  memRecvChOff : ∀ ch s d, (rPh ch s d).recvChOffDone = Bool.true →
    c.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (S.chStartVal ch s d)
  memSendHead : ∀ ch s d idx (hIdx : idx < (S.chSliceTokens ch).length),
    idx < (sPh ch s d).sendHeadWritten (S.chSliceTokens ch).length →
    c.mem.cell (chSendHeadAddr s.val ((S.chSliceTokens ch)[idx]'hIdx).val d.val) =
      .of .int (S.sendHeadVal ch s ((S.chSliceTokens ch)[idx]'hIdx) d)
  memSlot : ∀ ch s d (f : Fin S.numFields) k,
    (rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk ≤ k →
    k < (sPh ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f.val →
    c.mem.cell (S.slotAddr ch.val s.val d.val (k % S.ringCap) f) = S.itemVal ch s d k f
  memOut : ∀ ch s d (f : Fin S.numFields) k,
    k < (rPh ch s d).outWritten (S.chRouteLen ch s d) S.chunk f.val →
    c.mem.cell (S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + k) f) = S.itemVal ch s d k f
  memFrame : ∀ p, ¬ IsExtMetaAddr p →
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ sl fld, p ≠ S.slotAddr ch.val s.val d.val sl fld) →
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ r (_ : r < S.chRouteLen ch s d) fld,
      p ≠ S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + r) fld) →
    c.mem.cell p = σ₀.cell p
  occClean : ∀ i x, c.history[i]? = some x →
    (∀ p k m, x.access p k m → ExtOccAccessOk S sPh rPh slotRound i x p k m)
  tailMilestone : ∀ ch s d,
    0 < (sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk →
    ∃ tIdx < c.history.length,
      (c.history[tIdx]? >>= Occurrence.event?) =
        some (extSenderGroup ch.val s.val d.val, .access .store (chTailAddr ch.val s.val d.val) eSysRel) ∧
      (c.history[tIdx]? >>= Occurrence.program?) = some (extSenderGroup ch.val s.val d.val) ∧
      (∀ j y, tIdx < j → j < c.history.length → c.history[j]? = some y →
        ∀ k m, y.access (chTailAddr ch.val s.val d.val) k m → k.writes = Bool.false) ∧
      (∀ i y sl fld k m, i < c.history.length → c.history[i]? = some y →
        y.program? = some (extSenderGroup ch.val s.val d.val) →
        y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        slotRound i < (sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk → i < tIdx)
  headMilestone : ∀ ch s d,
    0 < (rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk →
    ∃ hIdx < c.history.length,
      (c.history[hIdx]? >>= Occurrence.event?) =
        some (extRecvGroup ch.val d.val s.val, .access .store (chHeadAddr ch.val s.val d.val) eSysRel) ∧
      (c.history[hIdx]? >>= Occurrence.program?) = some (extRecvGroup ch.val d.val s.val) ∧
      (∀ j y, hIdx < j → j < c.history.length → c.history[j]? = some y →
        ∀ k m, y.access (chHeadAddr ch.val s.val d.val) k m → k.writes = Bool.false) ∧
      (∀ i y sl fld k m, i < c.history.length → c.history[i]? = some y →
        y.program? = some (extRecvGroup ch.val d.val s.val) →
        y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        slotRound i < (rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk → i < hIdx)
  waitTailHB : ∀ ch s d,
    0 < (rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk →
    ∃ wtIdx < c.history.length,
      (c.history[wtIdx]? >>= Occurrence.program?) = some (extRecvGroup ch.val d.val s.val) ∧
      (∀ i y sl fld k m, i < c.history.length → c.history[i]? = some y →
        y.program? = some (extSenderGroup ch.val s.val d.val) →
        y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        slotRound i < (rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk →
        SimpleHB (extRingLaunch S repairedExtVariant) c.history (S.slotAddr ch.val s.val d.val sl fld) i wtIdx)
  waitHeadHB : ∀ ch s d,
    S.ringCap < (sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk →
    ∃ whIdx < c.history.length,
      (c.history[whIdx]? >>= Occurrence.program?) = some (extSenderGroup ch.val s.val d.val) ∧
      (∀ i y sl fld k m, i < c.history.length → c.history[i]? = some y →
        y.program? = some (extRecvGroup ch.val d.val s.val) →
        y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        slotRound i + S.ringCap < (sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk →
        SimpleHB (extRingLaunch S repairedExtVariant) c.history (S.slotAddr ch.val s.val d.val sl fld) i whIdx)
  noRace : SimpleDRF (extRingLaunch S repairedExtVariant) c.history

private theorem noRace_append {P : Type} {l : Launch P} {h : History} {y : Occurrence}
    (hOld : SimpleDRF l h)
    (hNew : ∀ i x p k k' m m', i < h.length → h[i]? = some x →
      x.access p k m → y.access p k' m' → (k.writes = Bool.true ∨ k'.writes = Bool.true) →
      ¬ Mode.AtomicFor x.owner y.owner m m' → SimpleHB l (h ++ [y]) p i h.length) :
    SimpleDRF l (h ++ [y]) := by
  intro i j x z p k k' m m' hij hi hj hx hz hwr hna
  have hjLe : j ≤ h.length := by
    by_contra hgt
    rw [List.getElem?_eq_none (by simp; omega)] at hj; cases hj
  by_cases hjLt : j < h.length
  · rw [List.getElem?_append_left (by omega)] at hi
    rw [List.getElem?_append_left hjLt] at hj
    exact simpleHB_append (hOld i j x z p k k' m m' hij hi hj hx hz hwr hna)
  · have hEq : j = h.length := by omega
    subst hEq
    rw [List.getElem?_append_left hij] at hi
    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
    simp at hj; subst hj
    exact hNew i x p k k' m m' hij hi hx hz hwr hna

private def upd3 {α : Type} {nC nR : Nat}
    (f : Fin nC → Fin nR → Fin nR → α) (c₀ : Fin nC) (s₀ d₀ : Fin nR) (v : α) :
    Fin nC → Fin nR → Fin nR → α :=
  fun ch s d => if ch = c₀ ∧ s = s₀ ∧ d = d₀ then v else f ch s d

@[simp] private theorem upd3_self {α : Type} {nC nR : Nat}
    (f : Fin nC → Fin nR → Fin nR → α) (c₀ : Fin nC) (s₀ d₀ : Fin nR) (v : α) :
    upd3 f c₀ s₀ d₀ v c₀ s₀ d₀ = v := by simp [upd3]

private theorem upd3_ne {α : Type} {nC nR : Nat}
    (f : Fin nC → Fin nR → Fin nR → α) {c₀ ch : Fin nC} {s₀ d₀ s d : Fin nR} (v : α)
    (h : ¬ (ch = c₀ ∧ s = s₀ ∧ d = d₀)) : upd3 f c₀ s₀ d₀ v ch s d = f ch s d := by
  simp [upd3, h]

private theorem extInv_init (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀) :
    Nonempty (ExtInv S σ₀ ((extRingLaunch S repairedExtVariant).initial σ₀)) := by
  refine ⟨{
    sPh := fun _ _ _ => .startOff Bool.false
    rPh := fun _ s _ => if 0 < s.val then .ldRankPrefix Bool.false else .waitStart Bool.false
    slotRound := fun _ => 0
    pending := rfl
    validS := fun _ _ _ => trivial
    validR := fun _ s _ => by split_ifs with hs <;> simp [ExtRPhase.Valid, hs]
    pcS := fun ch s d => by
      simp [Launch.initial, extRingLaunch, extSenderGroup, extSenderPhaseCursor, ch.isLt, s.isLt, d.isLt]
    pcR := fun ch s d => by
      have hDiv : (2 * ch.val + 1) / 2 = ch.val := by omega
      have hMod : (2 * ch.val + 1) % 2 ≠ 0 := by omega
      simp only [Launch.initial, extRingLaunch, extRecvGroup, hDiv, ch.isLt, s.isLt, d.isLt,
        and_self, ↓reduceIte, hMod, repairedExtVariant, repairedRingVariant]
      split_ifs with hs
      · rfl
      · have hR0 : S.rankOffsetVal s d = 0 := by rw [S.rankOffset_eq, dif_neg hs]
        simp [extRecvPhaseCursor, hR0]
    pcOther := fun a hS hR => by
      simp only [Launch.initial, extRingLaunch]
      match a with
      | .rank _ | .cta _ | .thread _ _ _ | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ => rfl
      | .group ⟨r, [bx]⟩ g =>
        dsimp only
        by_cases hB : bx / 2 < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks
        · rw [if_pos hB]
          by_cases hE : bx % 2 = 0
          · exfalso
            have hBx : bx = 2 * (bx / 2) := by omega
            exact hS ⟨bx / 2, hB.1⟩ ⟨r, hB.2.1⟩ ⟨g, hB.2.2⟩ (by simp [extSenderGroup, ← hBx])
          · exfalso
            have hBx : bx = 2 * (bx / 2) + 1 := by omega
            exact hR ⟨bx / 2, hB.1⟩ ⟨r, hB.2.1⟩ ⟨g, hB.2.2⟩ (by simp [extRecvGroup, ← hBx])
        · rw [if_neg hB]; rfl
    coupled := fun ch s d => by
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro h; split_ifs at h <;> simp [ExtRPhase.startWaited] at h
      · intro h; split_ifs at h <;> simp [ExtRPhase.endWaited] at h
      · split_ifs <;> simp [ExtRPhase.tailWaited, ExtSPhase.tailCount]
      · split_ifs <;> simp [ExtSPhase.slotCeiling, ExtRPhase.headCount]
    memStart := fun ch s d => by simpa [Launch.initial, ExtSPhase.startDone] using hInit.startOffZero ch s d
    memEnd := fun ch s d => by simpa [Launch.initial, ExtSPhase.endDone] using hInit.endOffZero ch s d
    memTail := fun ch s d => by simpa [Launch.initial, ExtSPhase.tailCount] using hInit.tailZero ch s d
    memHead := fun ch s d => by
      split_ifs <;> simpa [Launch.initial, ExtRPhase.headCount] using hInit.headZero ch s d
    memRankPrefix := fun s d => hInit.rankPrefix s d
    memRecvChOff := fun ch s d hDone => by split_ifs at hDone <;> simp [ExtRPhase.recvChOffDone] at hDone
    memSendHead := fun _ _ _ _ _ hLt => by simp [ExtSPhase.sendHeadWritten] at hLt
    memSlot := fun _ _ _ _ _ _ hLt => by simp [ExtSPhase.slotWritten] at hLt
    memOut := fun _ s _ _ _ hLt => by split_ifs at hLt <;> simp [ExtRPhase.outWritten] at hLt
    memFrame := fun _ _ _ _ => rfl
    occClean := fun _ _ h => by simp [Launch.initial] at h
    tailMilestone := fun _ _ _ h => by simp [ExtSPhase.tailCount] at h
    headMilestone := fun _ s _ h => by split_ifs at h <;> simp [ExtRPhase.headCount] at h
    waitTailHB := fun _ s _ h => by split_ifs at h <;> simp [ExtRPhase.tailWaited] at h
    waitHeadHB := fun _ _ _ h => by simp [ExtSPhase.slotCeiling] at h
    noRace := fun _ _ _ _ _ _ _ _ _ _ hi => by simp [Launch.initial] at hi
  }⟩

-- Helper: monotone phase update preserves `ExtOccAccessOk`
private theorem extOccAccessOk_mono {S : ExtRingSchema}
    {sPh sPh' : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtSPhase}
    {rPh rPh' : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtRPhase}
    {sr : Nat → Nat} {i : Nat} {x : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hS : ∀ ch s d f, (sPh ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f ≤
      (sPh' ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f)
    (hR : ∀ ch s d f, (rPh ch s d).slotRead (S.chRouteLen ch s d) S.chunk f ≤
      (rPh' ch s d).slotRead (S.chRouteLen ch s d) S.chunk f)
    (hok : ExtOccAccessOk S sPh rPh sr i x p k m) :
    ExtOccAccessOk S sPh' rPh' sr i x p k m := by
  rcases hok with h1 | h2 | h3 | h4 | h5 | ⟨ch, s, d, fld, hp, ⟨hpS, hlt⟩ | ⟨hpR, hlt⟩⟩
  · exact Or.inl h1
  · exact Or.inr (Or.inl h2)
  · exact or_skip2' (Or.inl h3)
  · exact or_skip2' (Or.inr (Or.inl h4))
  · exact or_skip2' (or_skip2' (Or.inl h5))
  · exact or_skip2' (or_skip2' (Or.inr ⟨ch, s, d, fld, hp,
      Or.inl ⟨hpS, Nat.lt_of_lt_of_le hlt (hS ch s d fld.val)⟩⟩))
  · exact or_skip2' (or_skip2' (Or.inr ⟨ch, s, d, fld, hp,
      Or.inr ⟨hpR, Nat.lt_of_lt_of_le hlt (hR ch s d fld.val)⟩⟩))

private theorem extClassifyAgent {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) {a : Agent} {cur : Cursor ExtPC} (hAt : c.pc a = some cur) :
    (∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks, a = extSenderGroup ch.val s.val d.val) ∨
    (∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks, a = extRecvGroup ch.val d.val s.val) := by
  by_contra hN
  push Not at hN
  have hNone := inv.pcOther a hN.1 (fun ch d s => hN.2 ch s d)
  rw [hNone] at hAt; cases hAt

-- Helper: `segment` step preserves `ExtInv` (both sender and receiver in one unified proof!)
private theorem extInv_step_segment {S : ExtRingSchema} {σ₀ : DistState}
    {c : Config ExtPC} (inv : ExtInv S σ₀ c) {a : Agent} {pc : ExtPC} {mem : DistState}
    (hAt : c.pc a = some (.ready pc))
    (hRun : (((extRingLaunch S repairedExtVariant).program a).segment pc).run c.mem = some mem) :
    Nonempty (ExtInv S σ₀
      { c with
        mem := mem
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((extRingLaunch S repairedExtVariant).program a).next pc c.mem).cursor }) := by
  have hMem : mem = c.mem := by
    simp [extRingLaunch, extRingProgram] at hRun
    exact hRun.symm
  subst hMem
  have hNoSegAcc : ∀ p k m, ¬ (Occurrence.segment a ∅ ∅).access p k m := by
    intro p k m h; cases k <;> cases m <;> simp [Occurrence.access] at h
  have hNoRace' : SimpleDRF (extRingLaunch S repairedExtVariant) (c.history ++ [.segment a ∅ ∅]) :=
    noRace_append inv.noRace (fun _ _ p _ k' _ m' _ _ _ hy => absurd hy (hNoSegAcc p k' m'))
  have hExtClean : ∀ sPh' rPh',
      (∀ ch s d f, (inv.sPh ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f ≤
        (sPh' ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f) →
      (∀ ch s d f, (inv.rPh ch s d).slotRead (S.chRouteLen ch s d) S.chunk f ≤
        (rPh' ch s d).slotRead (S.chRouteLen ch s d) S.chunk f) →
      ∀ i x, (c.history ++ [.segment a ∅ ∅])[i]? = some x →
        ∀ p k m, x.access p k m → ExtOccAccessOk S sPh' rPh' inv.slotRound i x p k m := by
    intro sPh' rPh' hSm hRm i x hi p k m hacc
    by_cases hlt : i < c.history.length
    · rw [List.getElem?_append_left hlt] at hi
      exact extOccAccessOk_mono hSm hRm (inv.occClean i x hi p k m hacc)
    · have hEq : i = c.history.length := by
        by_contra hne
        rw [List.getElem?_eq_none (by simp; omega)] at hi; cases hi
      subst hEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hi
      simp at hi; subst hi
      exact absurd hacc (hNoSegAcc p k m)
  -- Segment preserves all milestones and HB witnesses identically whenever phase projections are unchanged
  have hLift : ∀ (sPh' : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtSPhase)
      (rPh' : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtRPhase),
      (∀ ch s d, (sPh' ch s d).Valid (S.chSliceTokens ch).length (S.chRouteLen ch s d) S.chunk S.ringCap S.numFields) →
      (∀ ch s d, (rPh' ch s d).Valid (decide (0 < s.val)) (S.chRouteLen ch s d) S.chunk S.numFields) →
      (∀ ch s d, Function.update c.pc a (((extRingLaunch S repairedExtVariant).program a).next pc c.mem).cursor
        (extSenderGroup ch.val s.val d.val) = extSenderPhaseCursor S ch s d (sPh' ch s d)) →
      (∀ ch s d, Function.update c.pc a (((extRingLaunch S repairedExtVariant).program a).next pc c.mem).cursor
        (extRecvGroup ch.val d.val s.val) = extRecvPhaseCursor S ch s d (rPh' ch s d)) →
      (∀ ch s d, (sPh' ch s d).startDone = (inv.sPh ch s d).startDone ∧
        (sPh' ch s d).endDone = (inv.sPh ch s d).endDone ∧
        (sPh' ch s d).sendHeadWritten (S.chSliceTokens ch).length = (inv.sPh ch s d).sendHeadWritten (S.chSliceTokens ch).length ∧
        (sPh' ch s d).tailCount (S.chRouteLen ch s d) S.chunk = (inv.sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk ∧
        (∀ f, (sPh' ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f = (inv.sPh ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f) ∧
        (sPh' ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk = (inv.sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk) →
      (∀ ch s d, (rPh' ch s d).startWaited = (inv.rPh ch s d).startWaited ∧
        (rPh' ch s d).endWaited = (inv.rPh ch s d).endWaited ∧
        (rPh' ch s d).recvChOffDone = (inv.rPh ch s d).recvChOffDone ∧
        (rPh' ch s d).headCount (S.chRouteLen ch s d) S.chunk = (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk ∧
        (rPh' ch s d).tailWaited (S.chRouteLen ch s d) S.chunk = (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk ∧
        (∀ f, (rPh' ch s d).slotRead (S.chRouteLen ch s d) S.chunk f = (inv.rPh ch s d).slotRead (S.chRouteLen ch s d) S.chunk f) ∧
        (∀ f, (rPh' ch s d).outWritten (S.chRouteLen ch s d) S.chunk f = (inv.rPh ch s d).outWritten (S.chRouteLen ch s d) S.chunk f)) →
      Nonempty (ExtInv S σ₀
        { c with
          history := c.history ++ [.segment a ∅ ∅]
          pc := Function.update c.pc a (((extRingLaunch S repairedExtVariant).program a).next pc c.mem).cursor }) := by
    intro sPh' rPh' hvS hvR hpcS hpcR hSEq hREq
    refine ⟨{
      sPh := sPh', rPh := rPh', slotRound := inv.slotRound, pending := inv.pending
      validS := hvS, validR := hvR, pcS := hpcS, pcR := hpcR
      pcOther := fun b hbS hbR => by
        dsimp only
        have hba : b ≠ a := by
          rintro rfl
          rcases extClassifyAgent inv hAt with ⟨ch, s, d, rfl⟩ | ⟨ch, s, d, rfl⟩
          · exact hbS ch s d rfl
          · exact hbR ch d s rfl
        rw [Function.update_of_ne hba]; exact inv.pcOther b hbS hbR
      coupled := fun ch s d => by
        rw [(hREq ch s d).1, (hSEq ch s d).1, (hREq ch s d).2.1, (hSEq ch s d).2.1,
          (hREq ch s d).2.2.2.2.1, (hSEq ch s d).2.2.2.1, (hSEq ch s d).2.2.2.2.2, (hREq ch s d).2.2.2.1]
        exact inv.coupled ch s d
      memStart := fun ch s d => by rw [(hSEq ch s d).1]; exact inv.memStart ch s d
      memEnd := fun ch s d => by rw [(hSEq ch s d).2.1]; exact inv.memEnd ch s d
      memTail := fun ch s d => by rw [(hSEq ch s d).2.2.2.1]; exact inv.memTail ch s d
      memHead := fun ch s d => by rw [(hREq ch s d).2.2.2.1]; exact inv.memHead ch s d
      memRankPrefix := inv.memRankPrefix
      memRecvChOff := fun ch s d hd => inv.memRecvChOff ch s d ((hREq ch s d).2.2.1 ▸ hd)
      memSendHead := fun ch s d idx hi hl => inv.memSendHead ch s d idx hi ((hSEq ch s d).2.2.1 ▸ hl)
      memSlot := fun ch s d f k h1 h2 =>
        inv.memSlot ch s d f k ((hREq ch s d).2.2.2.1 ▸ h1) ((hSEq ch s d).2.2.2.2.1 f.val ▸ h2)
      memOut := fun ch s d f k h1 => inv.memOut ch s d f k ((hREq ch s d).2.2.2.2.2.2 f.val ▸ h1)
      memFrame := inv.memFrame
      occClean := hExtClean sPh' rPh'
        (fun ch s d f => Nat.le_of_eq ((hSEq ch s d).2.2.2.2.1 f).symm)
        (fun ch s d f => Nat.le_of_eq ((hREq ch s d).2.2.2.2.2.1 f).symm)
      tailMilestone := fun ch s d hPos => by
        rw [(hSEq ch s d).2.2.2.1] at hPos ⊢
        obtain ⟨tIdx, htLt, htEv, htPr, htNoW, htBef⟩ := inv.tailMilestone ch s d hPos
        refine ⟨tIdx, by simp; omega, by rw [List.getElem?_append_left htLt]; exact htEv,
          by rw [List.getElem?_append_left htLt]; exact htPr, ?_, ?_⟩
        · intro j y hgt hjLt hj k m hacc
          by_cases hOld : j < c.history.length
          · rw [List.getElem?_append_left hOld] at hj; exact htNoW j y hgt hOld hj k m hacc
          · simp at hjLt; have rflJ : j = c.history.length := by omega
            subst rflJ; rw [List.getElem?_append_right (Nat.le_refl _)] at hj
            simp at hj; subst hj; exact absurd hacc (hNoSegAcc _ k m)
        · intro i y sl fld k m hiLt hi hp hacc hsr
          by_cases hOld : i < c.history.length
          · rw [List.getElem?_append_left hOld] at hi; exact htBef i y sl fld k m hOld hi hp hacc hsr
          · simp at hiLt; have rflI : i = c.history.length := by omega
            subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
            simp at hi; subst hi; exact absurd hacc (hNoSegAcc _ k m)
      headMilestone := fun ch s d hPos => by
        rw [(hREq ch s d).2.2.2.1] at hPos ⊢
        obtain ⟨hIdx, hhLt, hhEv, hhPr, hhNoW, hhBef⟩ := inv.headMilestone ch s d hPos
        refine ⟨hIdx, by simp; omega, by rw [List.getElem?_append_left hhLt]; exact hhEv,
          by rw [List.getElem?_append_left hhLt]; exact hhPr, ?_, ?_⟩
        · intro j y hgt hjLt hj k m hacc
          by_cases hOld : j < c.history.length
          · rw [List.getElem?_append_left hOld] at hj; exact hhNoW j y hgt hOld hj k m hacc
          · simp at hjLt; have rflJ : j = c.history.length := by omega
            subst rflJ; rw [List.getElem?_append_right (Nat.le_refl _)] at hj
            simp at hj; subst hj; exact absurd hacc (hNoSegAcc _ k m)
        · intro i y sl fld k m hiLt hi hp hacc hsr
          by_cases hOld : i < c.history.length
          · rw [List.getElem?_append_left hOld] at hi; exact hhBef i y sl fld k m hOld hi hp hacc hsr
          · simp at hiLt; have rflI : i = c.history.length := by omega
            subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
            simp at hi; subst hi; exact absurd hacc (hNoSegAcc _ k m)
      waitTailHB := fun ch s d hPos => by
        rw [(hREq ch s d).2.2.2.2.1] at hPos ⊢
        obtain ⟨wtIdx, hwtLt, hwtPr, hwtHB⟩ := inv.waitTailHB ch s d hPos
        refine ⟨wtIdx, by simp; omega, by rw [List.getElem?_append_left hwtLt]; exact hwtPr, ?_⟩
        intro i y sl fld k m hiLt hi hp hacc hsr
        by_cases hOld : i < c.history.length
        · rw [List.getElem?_append_left hOld] at hi
          exact simpleHB_append (hwtHB i y sl fld k m hOld hi hp hacc hsr)
        · simp at hiLt; have rflI : i = c.history.length := by omega
          subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
          simp at hi; subst hi; exact absurd hacc (hNoSegAcc _ k m)
      waitHeadHB := fun ch s d hPos => by
        rw [(hSEq ch s d).2.2.2.2.2] at hPos ⊢
        obtain ⟨whIdx, hwhLt, hwhPr, hwhHB⟩ := inv.waitHeadHB ch s d hPos
        refine ⟨whIdx, by simp; omega, by rw [List.getElem?_append_left hwhLt]; exact hwhPr, ?_⟩
        intro i y sl fld k m hiLt hi hp hacc hsr
        by_cases hOld : i < c.history.length
        · rw [List.getElem?_append_left hOld] at hi
          exact simpleHB_append (hwhHB i y sl fld k m hOld hi hp hacc hsr)
        · simp at hiLt; have rflI : i = c.history.length := by omega
          subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
          simp at hi; subst hi; exact absurd hacc (hNoSegAcc _ k m)
      noRace := hNoRace'
    }⟩
  -- Dispatch by sender vs receiver agent
  rcases extClassifyAgent inv hAt with ⟨c₀, s₀, d₀, rfl⟩ | ⟨c₀, s₀, d₀, rfl⟩
  · -- Sender segment step
    have hPC : extSenderPhaseCursor S c₀ s₀ d₀ (inv.sPh c₀ s₀ d₀) = some (.ready pc) := by
      rw [← inv.pcS c₀ s₀ d₀]; exact hAt
    have hVal := inv.validS c₀ s₀ d₀
    let ph' : ExtSPhase :=
      match inv.sPh c₀ s₀ d₀ with
      | .startOff Bool.false => .startOff Bool.true
      | .endOff Bool.false => .endOff Bool.true
      | .sendHead idx Bool.false => .sendHead idx Bool.true
      | .waitHead b Bool.false => .waitHead b Bool.true
      | .writeField b k f Bool.false => .writeField b k f Bool.true
      | .writeTail b Bool.false => .writeTail b Bool.true
      | .done Bool.false => .done Bool.true
      | p => p
    have hStep : ph'.Valid (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.ringCap S.numFields ∧
        extSenderPhaseCursor S c₀ s₀ d₀ ph' =
          (((extRingLaunch S repairedExtVariant).program (extSenderGroup c₀.val s₀.val d₀.val)).next pc c.mem).cursor ∧
        ph'.startDone = (inv.sPh c₀ s₀ d₀).startDone ∧
        ph'.endDone = (inv.sPh c₀ s₀ d₀).endDone ∧
        ph'.sendHeadWritten (S.chSliceTokens c₀).length = (inv.sPh c₀ s₀ d₀).sendHeadWritten (S.chSliceTokens c₀).length ∧
        ph'.tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk = (inv.sPh c₀ s₀ d₀).tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk ∧
        (∀ f, ph'.slotWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f = (inv.sPh c₀ s₀ d₀).slotWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f) ∧
        ph'.slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk = (inv.sPh c₀ s₀ d₀).slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk := by
      cases hS : inv.sPh c₀ s₀ d₀ with
      | startOff w | endOff w | waitHead b w | writeTail b w | done w =>
        cases w
        · simp [hS, extSenderPhaseCursor] at hPC; subst hPC
          rw [hS] at hVal
          dsimp only [ph']; rw [hS]; dsimp only
          refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
          simp [extSenderPhaseCursor, extRingLaunch, extRingProgram, extSenderGroup,
            c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, repairedExtVariant, repairedRingVariant, Next.cursor]
        · simp [hS, extSenderPhaseCursor] at hPC
      | sendHead idx w =>
        cases w
        · simp [hS, extSenderPhaseCursor] at hPC; subst hPC
          rw [hS] at hVal
          dsimp only [ExtSPhase.Valid] at hVal
          dsimp only [ph']; rw [hS]; dsimp only
          refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
          simp [extSenderPhaseCursor, extRingLaunch, extRingProgram, extSenderGroup,
            c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, hVal, Next.cursor]
        · rw [hS] at hVal; simp [hS, extSenderPhaseCursor] at hPC
      | writeField b k f w =>
        cases w
        · simp [hS, extSenderPhaseCursor] at hPC; subst hPC
          rw [hS] at hVal
          dsimp only [ph']; rw [hS]; dsimp only
          refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
          simp [extSenderPhaseCursor, extRingLaunch, extRingProgram, extSenderGroup,
            c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, hVal.2.2, Next.cursor]
        · rw [hS] at hVal; simp [hS, extSenderPhaseCursor, hVal.2.2] at hPC
    refine hLift (upd3 inv.sPh c₀ s₀ d₀ ph') inv.rPh
      (fun ch s d => by
        by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simpa using hStep.1
        · rw [upd3_ne _ _ h]; exact inv.validS ch s d)
      inv.validR
      (fun ch s d => by
        by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hStep.2.1]
        · rw [upd3_ne _ _ h, Function.update_of_ne (fun heq => by
            obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj heq
            exact h ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
          exact inv.pcS ch s d)
      (fun ch s d => by
        rw [Function.update_of_ne (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _).symm]
        exact inv.pcR ch s d)
      (fun ch s d => by
        by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simpa using hStep.2.2
        · rw [upd3_ne _ _ h]; exact ⟨rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩)
      (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩)
  · -- Receiver segment step
    have hPC : extRecvPhaseCursor S c₀ s₀ d₀ (inv.rPh c₀ s₀ d₀) = some (.ready pc) := by
      rw [← inv.pcR c₀ s₀ d₀]; exact hAt
    have hVal := inv.validR c₀ s₀ d₀
    let ph' : ExtRPhase :=
      match inv.rPh c₀ s₀ d₀ with
      | .ldRankPrefix Bool.false => .ldRankPrefix Bool.true
      | .waitStart Bool.false => .waitStart Bool.true
      | .ldStart Bool.false => .ldStart Bool.true
      | .stRecvChOff Bool.false => .stRecvChOff Bool.true
      | .waitEnd Bool.false => .waitEnd Bool.true
      | .ldEnd Bool.false => .ldEnd Bool.true
      | .waitTail b Bool.false => .waitTail b Bool.true
      | .ldField b k f Bool.false => .ldField b k f Bool.true
      | .stOut b k f Bool.false => .stOut b k f Bool.true
      | .stHead b Bool.false => .stHead b Bool.true
      | .done Bool.false => .done Bool.true
      | p => p
    have hDiv : (2 * c₀.val + 1) / 2 = c₀.val := by omega
    have hStep : ph'.Valid (decide (0 < s₀.val)) (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields ∧
        extRecvPhaseCursor S c₀ s₀ d₀ ph' =
          (((extRingLaunch S repairedExtVariant).program (extRecvGroup c₀.val d₀.val s₀.val)).next pc c.mem).cursor ∧
        ph'.startWaited = (inv.rPh c₀ s₀ d₀).startWaited ∧
        ph'.endWaited = (inv.rPh c₀ s₀ d₀).endWaited ∧
        ph'.recvChOffDone = (inv.rPh c₀ s₀ d₀).recvChOffDone ∧
        ph'.headCount (S.chRouteLen c₀ s₀ d₀) S.chunk = (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk ∧
        ph'.tailWaited (S.chRouteLen c₀ s₀ d₀) S.chunk = (inv.rPh c₀ s₀ d₀).tailWaited (S.chRouteLen c₀ s₀ d₀) S.chunk ∧
        (∀ f, ph'.slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f = (inv.rPh c₀ s₀ d₀).slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f) ∧
        (∀ f, ph'.outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f = (inv.rPh c₀ s₀ d₀).outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f) := by
      cases hR : inv.rPh c₀ s₀ d₀ with
      | ldRankPrefix w | waitStart w | ldStart w | stRecvChOff w | waitEnd w | ldEnd w
      | waitTail b w | stHead b w | done w =>
        cases w
        · simp [hR, extRecvPhaseCursor] at hPC; subst hPC
          rw [hR] at hVal
          dsimp only [ph']; rw [hR]; dsimp only
          refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
          simp [extRecvPhaseCursor, extRingLaunch, extRingProgram, extRecvGroup,
            hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, repairedExtVariant,
            repairedRingVariant, eSysRlx, eSysRel, Next.cursor]
        · simp [hR, extRecvPhaseCursor] at hPC
      | ldField b k f w =>
        cases w
        · simp [hR, extRecvPhaseCursor] at hPC; subst hPC
          rw [hR] at hVal
          dsimp only [ph']; rw [hR]; dsimp only
          refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
          simp [extRecvPhaseCursor, extRingLaunch, extRingProgram, extRecvGroup,
            hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, hVal.2.2, Next.cursor]
        · rw [hR] at hVal; simp [hR, extRecvPhaseCursor, hVal.2.2] at hPC
      | stOut b k f w =>
        cases w
        · rw [hR] at hVal
          simp [hR, extRecvPhaseCursor, hVal.2.2] at hPC; subst hPC
          dsimp only [ph']; rw [hR]; dsimp only
          refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
          simp [extRecvPhaseCursor, extRingLaunch, extRingProgram, extRecvGroup,
            hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, hVal.2.2, Next.cursor]
        · rw [hR] at hVal; simp [hR, extRecvPhaseCursor, hVal.2.2] at hPC
    refine hLift inv.sPh (upd3 inv.rPh c₀ s₀ d₀ ph')
      inv.validS
      (fun ch s d => by
        by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simpa using hStep.1
        · rw [upd3_ne _ _ h]; exact inv.validR ch s d)
      (fun ch s d => by
        rw [Function.update_of_ne (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _)]
        exact inv.pcS ch s d)
      (fun ch s d => by
        by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hStep.2.1]
        · rw [upd3_ne _ _ h, Function.update_of_ne (fun heq => by
            obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj heq
            exact h ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
          exact inv.pcR ch s d)
      (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩)
      (fun ch s d => by
        by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simpa using hStep.2.2
        · rw [upd3_ne _ _ h]; exact ⟨rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩)

-- Helper: `extSenderEnterChunk` phase conversion for `repairedExtVariant`
private def enterChunkSPhase (S : ExtRingSchema) (len b : Nat) : ExtSPhase :=
  if b * S.chunk < len then
    if S.ringCap < (b + 1) * S.chunk then .waitHead b Bool.false
    else if 0 < S.numFields then .writeField b (b * S.chunk) 0 Bool.false
    else .writeTail b Bool.false
  else .done Bool.false

private theorem enterChunkSPhase_props (S : ExtRingSchema) (sliceLen : Nat)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (b : Nat) :
    let len := S.chRouteLen ch s d
    let ph := enterChunkSPhase S len b
    ph.Valid sliceLen len S.chunk S.ringCap S.numFields ∧
    extSenderPhaseCursor S ch s d ph = some (.ready (extSenderEnterChunk S repairedExtVariant len b)) ∧
    ph.startDone = Bool.true ∧ ph.endDone = Bool.true ∧
    ph.sendHeadWritten sliceLen = sliceLen ∧
    ph.tailCount len S.chunk = min (b * S.chunk) len ∧
    (∀ f : Fin S.numFields, ph.slotWritten len S.chunk f.val = min (b * S.chunk) len) ∧
    ph.slotCeiling len S.chunk =
      if b * S.chunk < len then
        if S.ringCap < (b + 1) * S.chunk then b * S.chunk else min ((b + 1) * S.chunk) len
      else len := by
  dsimp only [enterChunkSPhase, extSenderEnterChunk, repairedExtVariant, repairedRingVariant]
  have hChPos := S.hChunkPos
  by_cases hb : b * S.chunk < S.chRouteLen ch s d
  · simp only [if_pos hb]
    by_cases hCap : S.ringCap < (b + 1) * S.chunk
    · simp [hCap, ExtSPhase.Valid, hb, extSenderPhaseCursor, ExtSPhase.startDone, ExtSPhase.endDone,
        ExtSPhase.sendHeadWritten, ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling,
        Nat.min_eq_left (Nat.le_of_lt hb)]
    · by_cases hF : 0 < S.numFields
      · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ => ?_, ?_⟩
        · simp [hCap, hF, ExtSPhase.Valid, hb]
          rw [Nat.add_mul, Nat.one_mul]; omega
        · simp [hCap, hF, extSenderPhaseCursor]
        · simp [hCap, hF, ExtSPhase.startDone]
        · simp [hCap, hF, ExtSPhase.endDone]
        · simp [hCap, hF, ExtSPhase.sendHeadWritten]
        · simp [hCap, hF, ExtSPhase.tailCount, Nat.min_eq_left (Nat.le_of_lt hb)]
        · simp [hCap, hF, ExtSPhase.slotWritten, Nat.min_eq_left (Nat.le_of_lt hb)]
        · simp [hCap, hF, ExtSPhase.slotCeiling]
      · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun f => absurd f.isLt (by omega), ?_⟩
        all_goals simp [hCap, hF, ExtSPhase.Valid, hb, extSenderPhaseCursor, ExtSPhase.startDone,
          ExtSPhase.endDone, ExtSPhase.sendHeadWritten, ExtSPhase.tailCount,
          ExtSPhase.slotCeiling, Nat.min_eq_left (Nat.le_of_lt hb)]
  · simp [hb, ExtSPhase.Valid, extSenderPhaseCursor, ExtSPhase.startDone, ExtSPhase.endDone,
      ExtSPhase.sendHeadWritten, ExtSPhase.tailCount, ExtSPhase.slotWritten, ExtSPhase.slotCeiling,
      Nat.min_eq_right (Nat.le_of_not_lt hb)]

-- Universal history-preservation lemmas for appending a single fired occurrence `y`
private theorem preserve_tailMilestone {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) (ch : Fin S.numChannels) (s d : Fin S.numRanks)
    {y : Occurrence} {sr' : Nat → Nat}
    (hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i)
    (hNoTailW : ∀ k m, y.access (chTailAddr ch.val s.val d.val) k m → k.writes = Bool.false)
    (hNoEarlySlot : ∀ sl fld k m, y.program? = some (extSenderGroup ch.val s.val d.val) →
      y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
      sr' c.history.length < (inv.sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk → False)
    (hPos : 0 < (inv.sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk) :
    ∃ tIdx < (c.history ++ [y]).length,
      ((c.history ++ [y])[tIdx]? >>= Occurrence.event?) =
        some (extSenderGroup ch.val s.val d.val, .access .store (chTailAddr ch.val s.val d.val) eSysRel) ∧
      ((c.history ++ [y])[tIdx]? >>= Occurrence.program?) = some (extSenderGroup ch.val s.val d.val) ∧
      (∀ j z, tIdx < j → j < (c.history ++ [y]).length → (c.history ++ [y])[j]? = some z →
        ∀ k m, z.access (chTailAddr ch.val s.val d.val) k m → k.writes = Bool.false) ∧
      (∀ i z sl fld k m, i < (c.history ++ [y]).length → (c.history ++ [y])[i]? = some z →
        z.program? = some (extSenderGroup ch.val s.val d.val) →
        z.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        sr' i < (inv.sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk → i < tIdx) := by
  obtain ⟨tIdx, htLt, htEv, htPr, htNoW, htBef⟩ := inv.tailMilestone ch s d hPos
  refine ⟨tIdx, by simp; omega, by rw [List.getElem?_append_left htLt]; exact htEv,
    by rw [List.getElem?_append_left htLt]; exact htPr, ?_, ?_⟩
  · intro j z hgt hjLt hj k m hacc
    by_cases hOld : j < c.history.length
    · rw [List.getElem?_append_left hOld] at hj; exact htNoW j z hgt hOld hj k m hacc
    · simp at hjLt; have rflJ : j = c.history.length := by omega
      subst rflJ; rw [List.getElem?_append_right (Nat.le_refl _)] at hj
      simp at hj; subst hj; exact hNoTailW k m hacc
  · intro i z sl fld k m hiLt hi hp hacc hsr
    by_cases hOld : i < c.history.length
    · rw [List.getElem?_append_left hOld] at hi
      rw [hSrOld i hOld] at hsr
      exact htBef i z sl fld k m hOld hi hp hacc hsr
    · simp at hiLt; have rflI : i = c.history.length := by omega
      subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
      simp at hi; subst hi
      exact absurd hsr (fun h => hNoEarlySlot sl fld k m hp hacc h)

private theorem preserve_headMilestone {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) (ch : Fin S.numChannels) (s d : Fin S.numRanks)
    {y : Occurrence} {sr' : Nat → Nat}
    (hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i)
    (hNoHeadW : ∀ k m, y.access (chHeadAddr ch.val s.val d.val) k m → k.writes = Bool.false)
    (hNoEarlySlot : ∀ sl fld k m, y.program? = some (extRecvGroup ch.val d.val s.val) →
      y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
      sr' c.history.length < (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk → False)
    (hPos : 0 < (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk) :
    ∃ hIdx < (c.history ++ [y]).length,
      ((c.history ++ [y])[hIdx]? >>= Occurrence.event?) =
        some (extRecvGroup ch.val d.val s.val, .access .store (chHeadAddr ch.val s.val d.val) eSysRel) ∧
      ((c.history ++ [y])[hIdx]? >>= Occurrence.program?) = some (extRecvGroup ch.val d.val s.val) ∧
      (∀ j z, hIdx < j → j < (c.history ++ [y]).length → (c.history ++ [y])[j]? = some z →
        ∀ k m, z.access (chHeadAddr ch.val s.val d.val) k m → k.writes = Bool.false) ∧
      (∀ i z sl fld k m, i < (c.history ++ [y]).length → (c.history ++ [y])[i]? = some z →
        z.program? = some (extRecvGroup ch.val d.val s.val) →
        z.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        sr' i < (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk → i < hIdx) := by
  obtain ⟨hIdx, hhLt, hhEv, hhPr, hhNoW, hhBef⟩ := inv.headMilestone ch s d hPos
  refine ⟨hIdx, by simp; omega, by rw [List.getElem?_append_left hhLt]; exact hhEv,
    by rw [List.getElem?_append_left hhLt]; exact hhPr, ?_, ?_⟩
  · intro j z hgt hjLt hj k m hacc
    by_cases hOld : j < c.history.length
    · rw [List.getElem?_append_left hOld] at hj; exact hhNoW j z hgt hOld hj k m hacc
    · simp at hjLt; have rflJ : j = c.history.length := by omega
      subst rflJ; rw [List.getElem?_append_right (Nat.le_refl _)] at hj
      simp at hj; subst hj; exact hNoHeadW k m hacc
  · intro i z sl fld k m hiLt hi hp hacc hsr
    by_cases hOld : i < c.history.length
    · rw [List.getElem?_append_left hOld] at hi
      rw [hSrOld i hOld] at hsr
      exact hhBef i z sl fld k m hOld hi hp hacc hsr
    · simp at hiLt; have rflI : i = c.history.length := by omega
      subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
      simp at hi; subst hi
      exact absurd hsr (fun h => hNoEarlySlot sl fld k m hp hacc h)

private theorem preserve_waitTailHB {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) (ch : Fin S.numChannels) (s d : Fin S.numRanks)
    {y : Occurrence} {sr' : Nat → Nat}
    (hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i)
    (hNoEarlySlot : ∀ sl fld k m, y.program? = some (extSenderGroup ch.val s.val d.val) →
      y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
      sr' c.history.length < (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk → False)
    (hPos : 0 < (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk) :
    ∃ wtIdx < (c.history ++ [y]).length,
      ((c.history ++ [y])[wtIdx]? >>= Occurrence.program?) = some (extRecvGroup ch.val d.val s.val) ∧
      (∀ i z sl fld k m, i < (c.history ++ [y]).length → (c.history ++ [y])[i]? = some z →
        z.program? = some (extSenderGroup ch.val s.val d.val) →
        z.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        sr' i < (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk →
        SimpleHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
          (S.slotAddr ch.val s.val d.val sl fld) i wtIdx) := by
  obtain ⟨wtIdx, hwtLt, hwtPr, hwtHB⟩ := inv.waitTailHB ch s d hPos
  refine ⟨wtIdx, by simp; omega, by rw [List.getElem?_append_left hwtLt]; exact hwtPr, ?_⟩
  intro i z sl fld k m hiLt hi hp hacc hsr
  by_cases hOld : i < c.history.length
  · rw [List.getElem?_append_left hOld] at hi
    rw [hSrOld i hOld] at hsr
    exact simpleHB_append (hwtHB i z sl fld k m hOld hi hp hacc hsr)
  · simp at hiLt; have rflI : i = c.history.length := by omega
    subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
    simp at hi; subst hi
    exact absurd hsr (fun h => hNoEarlySlot sl fld k m hp hacc h)

private theorem preserve_waitHeadHB {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) (ch : Fin S.numChannels) (s d : Fin S.numRanks)
    {y : Occurrence} {sr' : Nat → Nat}
    (hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i)
    (hNoEarlySlot : ∀ sl fld k m, y.program? = some (extRecvGroup ch.val d.val s.val) →
      y.access (S.slotAddr ch.val s.val d.val sl fld) k m →
      sr' c.history.length + S.ringCap < (inv.sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk → False)
    (hPos : S.ringCap < (inv.sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk) :
    ∃ whIdx < (c.history ++ [y]).length,
      ((c.history ++ [y])[whIdx]? >>= Occurrence.program?) = some (extSenderGroup ch.val s.val d.val) ∧
      (∀ i z sl fld k m, i < (c.history ++ [y]).length → (c.history ++ [y])[i]? = some z →
        z.program? = some (extRecvGroup ch.val d.val s.val) →
        z.access (S.slotAddr ch.val s.val d.val sl fld) k m →
        sr' i + S.ringCap < (inv.sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk →
        SimpleHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
          (S.slotAddr ch.val s.val d.val sl fld) i whIdx) := by
  obtain ⟨whIdx, hwhLt, hwhPr, hwhHB⟩ := inv.waitHeadHB ch s d hPos
  refine ⟨whIdx, by simp; omega, by rw [List.getElem?_append_left hwhLt]; exact hwhPr, ?_⟩
  intro i z sl fld k m hiLt hi hp hacc hsr
  by_cases hOld : i < c.history.length
  · rw [List.getElem?_append_left hOld] at hi
    rw [hSrOld i hOld] at hsr
    exact simpleHB_append (hwhHB i z sl fld k m hOld hi hp hacc hsr)
  · simp at hiLt; have rflI : i = c.history.length := by omega
    subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
    simp at hi; subst hi
    exact absurd hsr (fun h => hNoEarlySlot sl fld k m hp hacc h)

private theorem extOccClean_append {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c)
    {sPh' : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtSPhase}
    {rPh' : Fin S.numChannels → Fin S.numRanks → Fin S.numRanks → ExtRPhase}
    {sr' : Nat → Nat} {y : Occurrence}
    (hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i)
    (hSm : ∀ ch s d f, (inv.sPh ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f ≤
      (sPh' ch s d).slotWritten (S.chRouteLen ch s d) S.chunk f)
    (hRm : ∀ ch s d f, (inv.rPh ch s d).slotRead (S.chRouteLen ch s d) S.chunk f ≤
      (rPh' ch s d).slotRead (S.chRouteLen ch s d) S.chunk f)
    (hNewOk : ∀ p k m, y.access p k m → ExtOccAccessOk S sPh' rPh' sr' c.history.length y p k m) :
    ∀ i x, (c.history ++ [y])[i]? = some x →
      ∀ p k m, x.access p k m → ExtOccAccessOk S sPh' rPh' sr' i x p k m := by
  intro i x hi p k m hacc
  by_cases hOld : i < c.history.length
  · rw [List.getElem?_append_left hOld] at hi
    have hOk := extOccAccessOk_mono hSm hRm (inv.occClean i x hi p k m hacc)
    rcases hOk with h1 | h2 | h3 | h4 | h5 | ⟨ch, s, d, fld, hp, hbr⟩
    · exact Or.inl h1
    · exact Or.inr (Or.inl h2)
    · exact or_skip2' (Or.inl h3)
    · exact or_skip2' (Or.inr (Or.inl h4))
    · exact or_skip2' (or_skip2' (Or.inl h5))
    · exact or_skip2' (or_skip2' (Or.inr ⟨ch, s, d, fld,
        by rw [hSrOld i hOld]; exact hp,
        by rw [hSrOld i hOld]; exact hbr⟩))
  · have rflI : i = c.history.length := by
      by_contra hne; rw [List.getElem?_eq_none (by simp; omega)] at hi; cases hi
    subst rflI
    rw [List.getElem?_append_right (Nat.le_refl _)] at hi
    simp at hi; subst hi
    exact hNewOk p k m hacc

-- Small helper: `IsExtCtrlAddr` is disjoint from non-control regions
private theorem not_isExtCtrl_of_ne {p : Addr}
    (h1 : p.region ≠ "channel_start_offset") (h2 : p.region ≠ "channel_end_offset")
    (h3 : p.region ≠ "channel_tail_idx") (h4 : p.region ≠ "channel_head_idx") :
    ¬ IsExtCtrlAddr p := by
  rintro (h | h | h | h) <;> contradiction

private theorem isExtMeta_of_ctrl {p : Addr} (h : IsExtCtrlAddr p) : IsExtMetaAddr p := by
  rcases h with h | h | h | h
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr (Or.inl h))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h)))

-- Helper: `noRace` for any `.atomic .sys _` access to a control address
private theorem noRace_append_sysCtrl {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) {a : Agent} {ak : AccessKind} {p : Addr} {o : MemOrder} {dat : AccessValue}
    (hCtrl : IsExtCtrlAddr p) :
    SimpleDRF (extRingLaunch S repairedExtVariant)
      (c.history ++ [.issued a ⟨a, .access ak p (.atomic .sys o), dat⟩]) := by
  refine noRace_append inv.noRace (fun i x q k k' m m' hiLt hi hx hy _ hna => ?_)
  simp [Occurrence.access, Event.accesses] at hy
  rcases hy with ⟨rfl, rfl, rfl⟩
  have hOk := inv.occClean i x hi q k m hx
  rcases hOk with ⟨_, o', rfl⟩ | ⟨hReg, _⟩ | ⟨_, _, _, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
    ⟨_, _, _, _, _, _, rfl, _⟩ | ⟨_, _, _, _, rfl, _⟩
  · exfalso; apply hna; simp [Mode.AtomicFor, Scope.covers]
  · exfalso; rcases hCtrl with h | h | h | h <;> simp [hReg] at h
  · exfalso; rcases hCtrl with h | h | h | h <;> simp [chSendHeadAddr] at h
  · exfalso; rcases hCtrl with h | h | h | h <;> simp [chRecvOffsetAddr] at h
  · exact absurd (isExtMeta_of_ctrl hCtrl) (S.outAddr_not_meta _ _ _)
  · exact absurd (isExtMeta_of_ctrl hCtrl) (S.slotAddr_not_meta _ _ _ _ _)

-- Helper: `noRace` for any `.wait` event on a control address with `.atomic .sys o`!
private theorem noRace_append_wait {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) {a : Agent} {p : Addr} {cmp : Cmp} {n : Nat} {o : MemOrder}
    (hCtrl : IsExtCtrlAddr p) :
    SimpleDRF (extRingLaunch S repairedExtVariant)
      (c.history ++ [.issued a ⟨a, .wait (.word p) cmp n (.atomic .sys o), .noValue⟩]) := by
  refine noRace_append inv.noRace (fun i x q k k' m m' hiLt hi hx hy _ hna => ?_)
  simp [Occurrence.access, Event.accesses] at hy
  rcases hy with ⟨rfl, rfl, rfl⟩
  have hOk := inv.occClean i x hi q k m hx
  rcases hOk with ⟨_, o', rfl⟩ | ⟨hReg, _⟩ | ⟨_, _, _, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
    ⟨_, _, _, _, _, _, rfl, _⟩ | ⟨_, _, _, _, rfl, _⟩
  · exfalso; apply hna; simp [Mode.AtomicFor, Scope.covers]
  · exfalso; rcases hCtrl with h | h | h | h <;> simp [hReg] at h
  · exfalso; rcases hCtrl with h | h | h | h <;> simp [chSendHeadAddr] at h
  · exfalso; rcases hCtrl with h | h | h | h <;> simp [chRecvOffsetAddr] at h
  · exact absurd (isExtMeta_of_ctrl hCtrl) (S.outAddr_not_meta _ _ _)
  · exact absurd (isExtMeta_of_ctrl hCtrl) (S.slotAddr_not_meta _ _ _ _ _)

/-- Sender fire step preserves `ExtInv`. -/
private theorem extInv_step_sender_fire {S : ExtRingSchema} {σ₀ : DistState}
    {c : Config ExtPC} (inv : ExtInv S σ₀ c)
    (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtPC}
    {final : Machine} {values : List (Option MemCell)}
    (hAt : c.pc (extSenderGroup c₀.val s₀.val d₀.val) = some (.waiting h t k))
    (hEvents : FireGroup (extRingLaunch S repairedExtVariant)
      (extSenderGroup c₀.val s₀.val d₀.val) c.toMachine (h :: t) final values) :
    Nonempty (ExtInv S σ₀ { final with pc := Function.update c.pc (extSenderGroup c₀.val s₀.val d₀.val) (some (.ready (k values))) }) := by
  let sA := extSenderGroup c₀.val s₀.val d₀.val
  have hPC : extSenderPhaseCursor S c₀ s₀ d₀ (inv.sPh c₀ s₀ d₀) = some (.waiting h t k) := by
    rw [← inv.pcS c₀ s₀ d₀]; exact hAt
  have hVal := inv.validS c₀ s₀ d₀
  have hPcOther : ∀ a,
      (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, a ≠ extSenderGroup ch.val s.val d.val) →
      (∀ ch : Fin S.numChannels, ∀ d s : Fin S.numRanks, a ≠ extRecvGroup ch.val d.val s.val) →
      Function.update c.pc sA (some (.ready (k values))) a = none := fun a hS hR => by
    rw [Function.update_of_ne (hS c₀ s₀ d₀)]; exact inv.pcOther a hS hR
  have hPcR : ∀ ch s d,
      Function.update c.pc sA (some (.ready (k values))) (extRecvGroup ch.val d.val s.val) =
        extRecvPhaseCursor S ch s d (inv.rPh ch s d) := fun ch s d => by
    rw [Function.update_of_ne (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _).symm]; exact inv.pcR ch s d
  cases hS : inv.sPh c₀ s₀ d₀ with
  | done w =>
    cases w <;> simp [hS, extSenderPhaseCursor] at hPC
  | startOff w =>
    cases w
    · simp [hS, extSenderPhaseCursor] at hPC
    · simp [hS, extSenderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let y := Occurrence.issued sA (eStNat sA (chStartOff c₀.val s₀.val d₀.val) eSysRlx (encodeOffset (S.chStartVal c₀ s₀ d₀)))
        have hNoW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chStartOff, chTailAddr] at ha
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chStartOff, chHeadAddr] at ha
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := by
          intro ch s d sl fld km m ha; simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_startOff _ _ _)
        refine ⟨{
          sPh := upd3 inv.sPh c₀ s₀ d₀ (.endOff Bool.false), rPh := inv.rPh, slotRound := inv.slotRound, pending := inv.pending
          validS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtSPhase.Valid]
            · simp [upd3_ne _ _ he, inv.validS ch s d]
          validR := inv.validR
          pcS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [extSenderPhaseCursor]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.pcS ch s d
          pcR := hPcR, pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have hC := inv.coupled ch s d; rw [hS] at hC
              rw [upd3_self]; exact ⟨fun _ => rfl, hC.2.1, hC.2.2⟩
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtSPhase.startDone, DistState.cell_putCell]
            · rw [upd3_ne _ _ he, DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨h1, h2, h3⟩ := chStartOff_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chEndOff, chStartOff])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; have := inv.memEnd ch s d; rwa [hS] at this
            · rw [upd3_ne _ _ he]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, chStartOff])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; have := inv.memTail ch s d; rwa [hS] at this
            · rw [upd3_ne _ _ he]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, chStartOff])]; exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chStartOff])]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chRecvOffsetAddr, chStartOff])]; exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chSendHeadAddr, chStartOff])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtSPhase.sendHeadWritten] at hl
            · rw [upd3_ne _ _ he] at hl; exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f rnd h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq ▸ isExtMeta_startOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtSPhase.slotWritten] at h2
            · rw [upd3_ne _ _ he] at h2; exact inv.memSlot ch s d f rnd h1 h2
          memOut := fun ch s d f rnd h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq ▸ isExtMeta_startOff _ _ _))]
            exact inv.memOut ch s d f rnd h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => hnm (by rw [hq]; exact isExtMeta_startOff _ _ _))]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl)
            (fun ch s d f => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simp [hS, ExtSPhase.slotWritten]
              · simp [upd3_ne _ _ he])
            (fun _ _ _ _ => Nat.le_refl _)
            (fun p km m ha => by
              simp [Occurrence.access, eStNat, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact Or.inl ⟨Or.inl rfl, .relaxed, rfl⟩)
          tailMilestone := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtSPhase.tailCount] at hPos
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoW ch s d)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          headMilestone := fun ch s d hPos =>
            preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHW ch s d)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitTailHB := fun ch s d hPos =>
            preserve_waitTailHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitHeadHB := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtSPhase.slotCeiling] at hPos
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          noRace := noRace_append_sysCtrl inv (Or.inl rfl)
        }⟩
  | endOff w =>
    cases w
    · simp [hS, extSenderPhaseCursor] at hPC
    · simp [hS, extSenderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let y := Occurrence.issued sA (eStNat sA (chEndOff c₀.val s₀.val d₀.val) eSysRlx (encodeOffset (S.chEndVal c₀ s₀ d₀)))
        let nextPh : ExtSPhase :=
          if 0 < (S.chSliceTokens c₀).length then .sendHead 0 Bool.false
          else enterChunkSPhase S (S.chRouteLen c₀ s₀ d₀) 0
        have hEC := enterChunkSPhase_props S (S.chSliceTokens c₀).length c₀ s₀ d₀ 0
        have hNextVal : nextPh.Valid (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.ringCap S.numFields := by
          dsimp only [nextPh]; split_ifs with hSl
          · exact hSl
          · exact hEC.1
        have hNextCur : extSenderPhaseCursor S c₀ s₀ d₀ nextPh =
            some (.ready (if 0 < (S.chSliceTokens c₀).length then .sSendHead 0
              else extSenderEnterChunk S repairedExtVariant (S.chRouteLen c₀ s₀ d₀) 0)) := by
          dsimp only [nextPh]; split_ifs with hSl
          · rfl
          · exact hEC.2.1
        have hNextSD : nextPh.startDone = Bool.true := by 
          dsimp only [nextPh]; split_ifs
          · rfl
          · exact hEC.2.2.1
        have hNextED : nextPh.endDone = Bool.true := by 
          dsimp only [nextPh]; split_ifs
          · rfl
          · exact hEC.2.2.2.1
        have hNextSH : nextPh.sendHeadWritten (S.chSliceTokens c₀).length = 0 := by
          dsimp only [nextPh]; split_ifs with hSl
          · rfl
          · rw [hEC.2.2.2.2.1]; omega
        have hNextTail : nextPh.tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk = 0 := by
          dsimp only [nextPh]; split_ifs
          · rfl
          · simpa using hEC.2.2.2.2.2.1
        have hNextCeilLe : nextPh.slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk ≤ S.ringCap := by
          dsimp only [nextPh]; split_ifs
          · simp [ExtSPhase.slotCeiling]
          · rw [hEC.2.2.2.2.2.2.2]
            have := S.hChunkLeCap
            split_ifs <;> omega
        have hNoW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chEndOff, chTailAddr] at ha
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chEndOff, chHeadAddr] at ha
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := by
          intro ch s d sl fld km m ha; simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_endOff _ _ _)
        refine ⟨{
          sPh := upd3 inv.sPh c₀ s₀ d₀ nextPh, rPh := inv.rPh, slotRound := inv.slotRound, pending := inv.pending
          validS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
            · simp [upd3_ne _ _ he, inv.validS ch s d]
          validR := inv.validR
          pcS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.pcS ch s d
          pcR := hPcR, pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have hC := inv.coupled ch s d; rw [hS] at hC
              exact ⟨fun _ => by rw [upd3_self]; exact hNextSD,
                fun _ => by rw [upd3_self]; exact hNextED,
                by rw [upd3_self, hNextTail]; exact hC.2.2.1,
                by rw [upd3_self]; omega⟩
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chStartOff, chEndOff])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memStart ch s d; rw [hS] at this; simpa [hNextSD] using this
            · rw [upd3_ne _ _ he]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextED, DistState.cell_putCell]
            · rw [upd3_ne _ _ he, DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨h1, h2, h3⟩ := chEndOff_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, chEndOff])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memTail ch s d; rw [hS] at this; simpa [hNextTail] using this
            · rw [upd3_ne _ _ he]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, chEndOff])]; exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chEndOff])]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chRecvOffsetAddr, chEndOff])]; exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chSendHeadAddr, chEndOff])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hNextSH] at hl; omega
            · rw [upd3_ne _ _ he] at hl; exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f rnd h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq ▸ isExtMeta_endOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self] at h2
              have hZ : nextPh.slotWritten (S.chRouteLen ch s d) S.chunk f.val = 0 := by
                dsimp only [nextPh]; split_ifs
                · rfl
                · simpa using hEC.2.2.2.2.2.2.1 f
              omega
            · rw [upd3_ne _ _ he] at h2; exact inv.memSlot ch s d f rnd h1 h2
          memOut := fun ch s d f rnd h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq ▸ isExtMeta_endOff _ _ _))]
            exact inv.memOut ch s d f rnd h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => hnm (by rw [hq]; exact isExtMeta_endOff _ _ _))]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl)
            (fun ch s d f => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simp [hS, ExtSPhase.slotWritten]
              · simp [upd3_ne _ _ he])
            (fun _ _ _ _ => Nat.le_refl _)
            (fun p km m ha => by
              simp [Occurrence.access, eStNat, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact Or.inl ⟨Or.inr (Or.inl rfl), .relaxed, rfl⟩)
          tailMilestone := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hNextTail] at hPos; omega
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoW ch s d)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          headMilestone := fun ch s d hPos =>
            preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHW ch s d)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitTailHB := fun ch s d hPos =>
            preserve_waitTailHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitHeadHB := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self] at hPos; omega
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          noRace := noRace_append_sysCtrl inv (Or.inr (Or.inl rfl))
        }⟩
  | sendHead idx w =>
    rw [hS] at hVal
    dsimp only [ExtSPhase.Valid] at hVal
    cases w
    · simp [hS, extSenderPhaseCursor] at hPC
    · simp [hS, extSenderPhaseCursor, hVal] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let tok := (S.chSliceTokens c₀)[idx]'hVal
        let y := Occurrence.issued sA (eStInt sA (chSendHeadAddr s₀.val tok.val d₀.val) .plain (S.sendHeadVal c₀ s₀ tok d₀))
        let nextPh : ExtSPhase :=
          if idx + 1 < (S.chSliceTokens c₀).length then .sendHead (idx + 1) Bool.false
          else enterChunkSPhase S (S.chRouteLen c₀ s₀ d₀) 0
        have hEC := enterChunkSPhase_props S (S.chSliceTokens c₀).length c₀ s₀ d₀ 0
        have hNextVal : nextPh.Valid (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.ringCap S.numFields := by
          dsimp only [nextPh]; split_ifs with hSl
          · exact hSl
          · exact hEC.1
        have hNextCur : extSenderPhaseCursor S c₀ s₀ d₀ nextPh =
            some (.ready (if idx + 1 < (S.chSliceTokens c₀).length then .sSendHead (idx + 1)
              else extSenderEnterChunk S repairedExtVariant (S.chRouteLen c₀ s₀ d₀) 0)) := by
          dsimp only [nextPh]; split_ifs with hSl
          · rfl
          · exact hEC.2.1
        have hNextSD : nextPh.startDone = Bool.true := by 
          dsimp only [nextPh]; split_ifs
          · rfl
          · exact hEC.2.2.1
        have hNextED : nextPh.endDone = Bool.true := by 
          dsimp only [nextPh]; split_ifs
          · rfl
          · exact hEC.2.2.2.1
        have hNextSH : nextPh.sendHeadWritten (S.chSliceTokens c₀).length = idx + 1 := by
          dsimp only [nextPh]; split_ifs with hSl
          · rfl
          · rw [hEC.2.2.2.2.1]; omega
        have hNextTail : nextPh.tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk = 0 := by
          dsimp only [nextPh]; split_ifs
          · rfl
          · simpa using hEC.2.2.2.2.2.1
        have hNextCeilLe : nextPh.slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk ≤ S.ringCap := by
          dsimp only [nextPh]; split_ifs
          · simp [ExtSPhase.slotCeiling]
          · rw [hEC.2.2.2.2.2.2.2]; have := S.hChunkLeCap; split_ifs <;> omega
        have hNoW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStInt, Event.accesses, chSendHeadAddr, chTailAddr] at ha
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStInt, Event.accesses, chSendHeadAddr, chHeadAddr] at ha
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := by
          intro ch s d sl fld km m ha; simp [y, Occurrence.access, eStInt, Event.accesses] at ha
          exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_sendHead _ _ _)
        have hNoRace' : SimpleDRF (extRingLaunch S repairedExtVariant) (c.history ++ [y]) := by
          refine noRace_append inv.noRace (fun i x q km km' m m' hiLt hi hx hy _ _ => ?_)
          simp [y, Occurrence.access, eStInt, Event.accesses] at hy
          rcases hy with ⟨rfl, rfl, rfl⟩
          have hOk := inv.occClean i x hi _ km m hx
          rcases hOk with ⟨hCtrl, _⟩ | ⟨hReg, _⟩ | ⟨ch', s', d', t', htMem, hEq, hPr⟩ |
            ⟨_, _, _, hEq, _⟩ | ⟨_, _, _, _, _, _, hEq, _⟩ | ⟨_, _, _, _, hEq, _⟩
          · exfalso; rcases hCtrl with h | h | h | h <;> simp [chSendHeadAddr] at h
          · exfalso; simp [chSendHeadAddr] at hReg
          · obtain ⟨hsEq, htEq, hdEq⟩ := chSendHeadAddr_inj hEq
            have htEq' : tok = t' := Fin.ext htEq
            have hcEq : c₀ = ch' := S.chSlice_disjoint c₀ ch' tok (List.getElem_mem hVal) (htEq' ▸ htMem)
            have hs' : s₀ = s' := Fin.ext hsEq
            have hd' : d₀ = d' := Fin.ext hdEq
            subst hcEq; subst hs'; subst hd'
            exact .single ⟨x, y, by rw [List.getElem?_append_left hiLt]; exact hi,
              by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hiLt,
              Or.inl ⟨sA, hPr, rfl⟩⟩
          · exfalso; simp [chSendHeadAddr, chRecvOffsetAddr] at hEq
          · exact absurd (hEq ▸ isExtMeta_sendHead _ _ _) (S.outAddr_not_meta _ _ _)
          · exact absurd (hEq ▸ isExtMeta_sendHead _ _ _) (S.slotAddr_not_meta _ _ _ _ _)
        refine ⟨{
          sPh := upd3 inv.sPh c₀ s₀ d₀ nextPh, rPh := inv.rPh, slotRound := inv.slotRound, pending := inv.pending
          validS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
            · simp [upd3_ne _ _ he, inv.validS ch s d]
          validR := inv.validR
          pcS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.pcS ch s d
          pcR := hPcR, pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have hC := inv.coupled ch s d; rw [hS] at hC
              exact ⟨fun _ => by rw [upd3_self]; exact hNextSD,
                fun _ => by rw [upd3_self]; exact hNextED,
                by rw [upd3_self, hNextTail]; exact hC.2.2.1,
                by rw [upd3_self]; omega⟩
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chStartOff, chSendHeadAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memStart ch s d; rw [hS] at this; simpa [hNextSD] using this
            · rw [upd3_ne _ _ he]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chEndOff, chSendHeadAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memEnd ch s d; rw [hS] at this; simpa [hNextED] using this
            · rw [upd3_ne _ _ he]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, chSendHeadAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memTail ch s d; rw [hS] at this; simpa [hNextTail] using this
            · rw [upd3_ne _ _ he]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, chSendHeadAddr])]; exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chSendHeadAddr])]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chRecvOffsetAddr, chSendHeadAddr])]; exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d j hj hlt => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self, hNextSH] at hlt
              by_cases hjEq : j = idx
              · subst hjEq; simp [DistState.cell_putCell]
              · have hNeTok : (S.chSliceTokens ch)[j]'hj ≠ tok := fun hEq =>
                  hjEq ((List.Nodup.getElem_inj_iff (S.chSlice_nodup ch)).mp hEq)
                rw [DistState.cell_putCell_ne _ (fun hq => by
                  obtain ⟨_, htEq, _⟩ := chSendHeadAddr_inj hq; exact hNeTok (Fin.ext htEq))]
                exact inv.memSendHead ch s d j hj (by rw [hS]; simp [ExtSPhase.sendHeadWritten]; omega)
            · rw [upd3_ne _ _ he] at hlt
              rw [DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨hsEq, htEq, hdEq⟩ := chSendHeadAddr_inj hq
                have hcEq := S.chSlice_disjoint ch c₀ _ (List.getElem_mem hj) (Fin.ext htEq ▸ List.getElem_mem hVal)
                exact he ⟨hcEq, Fin.ext hsEq, Fin.ext hdEq⟩)]
              exact inv.memSendHead ch s d j hj hlt
          memSlot := fun ch s d f rnd h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq ▸ isExtMeta_sendHead _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self] at h2
              have hZ : nextPh.slotWritten (S.chRouteLen ch s d) S.chunk f.val = 0 := by
                dsimp only [nextPh]; split_ifs
                · rfl
                · simpa using hEC.2.2.2.2.2.2.1 f
              omega
            · rw [upd3_ne _ _ he] at h2; exact inv.memSlot ch s d f rnd h1 h2
          memOut := fun ch s d f rnd h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq ▸ isExtMeta_sendHead _ _ _))]
            exact inv.memOut ch s d f rnd h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => hnm (by rw [hq]; exact isExtMeta_sendHead _ _ _))]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl)
            (fun ch s d f => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simp [hS, ExtSPhase.slotWritten]
              · simp [upd3_ne _ _ he])
            (fun _ _ _ _ => Nat.le_refl _)
            (fun p km m ha => by
              simp [Occurrence.access, eStInt, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact Or.inr (Or.inr (Or.inl ⟨c₀, s₀, d₀, tok, List.getElem_mem hVal, rfl, rfl⟩)))
          tailMilestone := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hNextTail] at hPos; omega
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoW ch s d)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          headMilestone := fun ch s d hPos =>
            preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHW ch s d)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitTailHB := fun ch s d hPos =>
            preserve_waitTailHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitHeadHB := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self] at hPos; omega
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          noRace := hNoRace'
        }⟩
  | waitHead b w =>
    rw [hS] at hVal
    rcases hVal with ⟨hbLt, hCapLt⟩
    cases w
    · simp [hS, extSenderPhaseCursor] at hPC
    · simp [hS, extSenderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with | wait _ _ _ _ _ old hRead hHolds =>
          have hHeadVal : old = (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk := by
            simp [Machine.count?, inv.memHead c₀ s₀ d₀] at hRead; exact hRead.symm
          subst hHeadVal
          simp only [Cmp.holds] at hHolds
          let y := Occurrence.issued sA (eWaitGe sA (chHeadAddr c₀.val s₀.val d₀.val) ((b + 1) * S.chunk - S.ringCap))
          let nextPh : ExtSPhase :=
            if 0 < S.numFields then .writeField b (b * S.chunk) 0 Bool.false else .writeTail b Bool.false
          have hNextVal : nextPh.Valid (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.ringCap S.numFields := by
            dsimp only [nextPh]; split_ifs with hF
            · refine ⟨Nat.le_refl _, ?_, hF⟩
              have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
            · exact hbLt
          have hNextCur : extSenderPhaseCursor S c₀ s₀ d₀ nextPh =
              some (.ready (if 0 < S.numFields then .sWriteField b (b * S.chunk) 0 else .sTail b)) := by
            dsimp only [nextPh]; split_ifs <;> rfl
          have hNoW : ∀ q km m, y.access q km m → km.writes = Bool.false := fun q km m ha => by
            simp [y, Occurrence.access, eWaitGe, Event.accesses] at ha; rcases ha with ⟨rfl, _, _⟩; rfl
          have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := fun ch s d sl fld km m ha => by
            simp [y, Occurrence.access, eWaitGe, Event.accesses] at ha
            exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_head _ _ _)
          -- Establish `waitHeadHB` at `whIdx = c.history.length`!
          have hHeadPos : 0 < (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk := by omega
          obtain ⟨hIdx, hhLt, hhEv, hhPr, hhNoW, hhBef⟩ := inv.headMilestone c₀ s₀ d₀ hHeadPos
          have hWaitHeadNew : ∀ i z sl fld km m, i < (c.history ++ [y]).length →
              (c.history ++ [y])[i]? = some z →
              z.program? = some (extRecvGroup c₀.val d₀.val s₀.val) →
              z.access (S.slotAddr c₀.val s₀.val d₀.val sl fld) km m →
              inv.slotRound i + S.ringCap < min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) →
              SimpleHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                (S.slotAddr c₀.val s₀.val d₀.val sl fld) i c.history.length := by
            intro i z sl fld km m hiLt hi hp hacc hsr
            by_cases hOld : i < c.history.length
            · rw [List.getElem?_append_left hOld] at hi
              have hSrLt : inv.slotRound i < (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk := by omega
              have hiLtH : i < hIdx := hhBef i z sl fld km m hOld hi hp hacc hSrLt
              obtain ⟨hx, hxAt, hxPr⟩ := Option.bind_eq_some_iff.mp hhPr
              have hxEv : hx.event? = some (extRecvGroup c₀.val d₀.val s₀.val, .access .store (chHeadAddr c₀.val s₀.val d₀.val) eSysRel) := by
                rw [hxAt] at hhEv; exact hhEv
              have hRF : ReadsFrom (c.history ++ [y]) hIdx c.history.length (.word (chHeadAddr c₀.val s₀.val d₀.val)) := by
                refine ⟨hhLt, ?_, by simp [Counter.IsBarrier]⟩
                intro j u hj1 hj2 hjAt
                rw [List.getElem?_append_left hj2] at hjAt
                intro k' m' hacc' hwr'
                exact absurd (hhNoW j u hj1 hj2 hjAt k' m' hacc') (by simp [hwr'])
              have hSync : SyncEdge .global (S.slotAddr c₀.val s₀.val d₀.val sl fld)
                  (extRecvGroup c₀.val d₀.val s₀.val, .access .store (chHeadAddr c₀.val s₀.val d₀.val) eSysRel)
                  (sA, .wait (.word (chHeadAddr c₀.val s₀.val d₀.val)) .ge ((b + 1) * S.chunk - S.ringCap) eSysAcq) :=
                dispatch_head_repaired_syncEdge .global _ _ _ _ _
              have hPO : SimpleDirectHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                  (S.slotAddr c₀.val s₀.val d₀.val sl fld) i hIdx :=
                ⟨z, hx, by rw [List.getElem?_append_left hOld]; exact hi,
                 by rw [List.getElem?_append_left hhLt]; exact hxAt, hiLtH,
                 Or.inl ⟨extRecvGroup c₀.val d₀.val s₀.val, hp, hxPr⟩⟩
              have hRelAcq : SimpleDirectHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                  (S.slotAddr c₀.val s₀.val d₀.val sl fld) hIdx c.history.length :=
                ⟨hx, y, by rw [List.getElem?_append_left hhLt]; exact hxAt,
                 by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hhLt,
                 Or.inr ⟨_, _, .word (chHeadAddr c₀.val s₀.val d₀.val), eSysRel, hxEv, rfl, rfl, hRF, hSync⟩⟩
              exact .tail (.single hPO) hRelAcq
            · simp at hiLt; have rflI : i = c.history.length := by omega
              subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
              simp at hi; subst hi; exact absurd hacc (hNoSl c₀ s₀ d₀ sl fld km m)
          refine ⟨{
            sPh := upd3 inv.sPh c₀ s₀ d₀ nextPh, rPh := inv.rPh, slotRound := inv.slotRound, pending := inv.pending
            validS := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
              · simp [upd3_ne _ _ he, inv.validS ch s d]
            validR := inv.validR
            pcS := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
              · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                  obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
                exact inv.pcS ch s d
            pcR := hPcR, pcOther := hPcOther
            coupled := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have hC := inv.coupled ch s d; rw [hS] at hC
                refine ⟨fun _ => by rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> rfl,
                  fun _ => by rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> rfl, ?_, ?_⟩
                · rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact hC.2.2.1
                · rw [upd3_self]; dsimp only [nextPh]; split_ifs <;>
                    (simp [ExtSPhase.slotCeiling]; omega)
              · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
            memStart := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have := inv.memStart ch s d; rw [hS] at this
                have hSD : nextPh.startDone = Bool.true := by dsimp only [nextPh]; split_ifs <;> rfl
                rw [upd3_self]; simpa [hSD] using this
              · rw [upd3_ne _ _ he]; exact inv.memStart ch s d
            memEnd := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have := inv.memEnd ch s d; rw [hS] at this
                have hED : nextPh.endDone = Bool.true := by dsimp only [nextPh]; split_ifs <;> rfl
                rw [upd3_self]; simpa [hED] using this
              · rw [upd3_ne _ _ he]; exact inv.memEnd ch s d
            memTail := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have := inv.memTail ch s d; rw [hS] at this
                rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact this
              · rw [upd3_ne _ _ he]; exact inv.memTail ch s d
            memHead := inv.memHead
            memRankPrefix := inv.memRankPrefix
            memRecvChOff := inv.memRecvChOff
            memSendHead := fun ch s d idx hi hl => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self] at hl; dsimp only [nextPh] at hl
                apply inv.memSendHead ch s d idx hi; rw [hS]
                split_ifs at hl <;> exact hl
              · rw [upd3_ne _ _ he] at hl; exact inv.memSendHead ch s d idx hi hl
            memSlot := fun ch s d f rnd h1 h2 => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self] at h2; dsimp only [nextPh] at h2
                split_ifs at h2 with hF
                · apply inv.memSlot ch s d f rnd h1; rw [hS]; simpa [ExtSPhase.slotWritten] using h2
                · exact absurd f.isLt (by omega)
              · rw [upd3_ne _ _ he] at h2; exact inv.memSlot ch s d f rnd h1 h2
            memOut := inv.memOut
            memFrame := inv.memFrame
            occClean := extOccClean_append inv (fun _ _ => rfl)
              (fun ch s d f => by
                by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
                · rcases he with ⟨rfl, rfl, rfl⟩
                  rw [upd3_self, hS]; dsimp only [nextPh]; split_ifs
                  · simp [ExtSPhase.slotWritten]
                  · simp [ExtSPhase.slotWritten]; have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
                · rw [upd3_ne _ _ he])
              (fun _ _ _ _ => Nat.le_refl _)
              (fun p km m ha => by
                simp [Occurrence.access, eWaitGe, Event.accesses] at ha
                rcases ha with ⟨rfl, rfl, rfl⟩
                exact Or.inl ⟨Or.inr (Or.inr (Or.inr rfl)), .acquire, rfl⟩)
            tailMilestone := fun ch s d hPos => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have hTEq : nextPh.tailCount (S.chRouteLen ch s d) S.chunk =
                    (inv.sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk := by
                  rw [hS]; dsimp only [nextPh]; split_ifs <;> rfl
                rw [upd3_self, hTEq] at hPos ⊢
                exact preserve_tailMilestone inv ch s d (fun _ _ => rfl)
                  (fun km m ha => hNoW _ km m ha)
                  (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
              · rw [upd3_ne _ _ he] at hPos ⊢
                exact preserve_tailMilestone inv ch s d (fun _ _ => rfl)
                  (fun km m ha => hNoW _ km m ha)
                  (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            headMilestone := fun ch s d hPos =>
              preserve_headMilestone inv ch s d (fun _ _ => rfl)
                (fun km m ha => hNoW _ km m ha)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            waitTailHB := fun ch s d hPos =>
              preserve_waitTailHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            waitHeadHB := fun ch s d hPos => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have hCeilEq : nextPh.slotCeiling (S.chRouteLen ch s d) S.chunk =
                    min ((b + 1) * S.chunk) (S.chRouteLen ch s d) := by
                  dsimp only [nextPh]; split_ifs <;> rfl
                rw [upd3_self, hCeilEq] at hPos ⊢
                refine ⟨c.history.length, by simp,
                  by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [Occurrence.program?],
                  hWaitHeadNew⟩
              · rw [upd3_ne _ _ he] at hPos ⊢
                exact preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                  (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            noRace := noRace_append_wait inv (Or.inr (Or.inr (Or.inr rfl)))
          }⟩
  | writeField b rnd f w =>
    rw [hS] at hVal
    rcases hVal with ⟨hRndGe, hRndLt, hFLt⟩
    cases w
    · simp [hS, extSenderPhaseCursor] at hPC
    · simp [hS, extSenderPhaseCursor, hFLt] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let fld : Fin S.numFields := ⟨f, hFLt⟩
        let y := Occurrence.issued sA (eStCell sA (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) .plain (S.itemVal c₀ s₀ d₀ rnd fld))
        let nextPh : ExtSPhase :=
          if f + 1 < S.numFields then .writeField b rnd (f + 1) Bool.false
          else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .writeField b (rnd + 1) 0 Bool.false
          else .writeTail b Bool.false
        have hNextVal : nextPh.Valid (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.ringCap S.numFields := by
          dsimp only [nextPh, ExtRingSchema.chunkEnd]; split_ifs with h1 h2
          · exact ⟨hRndGe, hRndLt, h1⟩
          · exact ⟨by omega, h2, by omega⟩
          · dsimp only [ExtSPhase.Valid]; omega
        have hNextCur : extSenderPhaseCursor S c₀ s₀ d₀ nextPh =
            some (.ready (if f + 1 < S.numFields then .sWriteField b rnd (f + 1)
              else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .sWriteField b (rnd + 1) 0
              else .sTail b)) := by
          dsimp only [nextPh]; split_ifs <;> rfl
        have hNextSW : ∀ f' : Nat, f' < S.numFields → nextPh.slotWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f' =
            if f' = f then rnd + 1 else (inv.sPh c₀ s₀ d₀).slotWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f' := by
          intro f' hf'
          rw [hS]; dsimp only [nextPh, ExtRingSchema.chunkEnd]
          split_ifs <;> simp only [ExtSPhase.slotWritten] <;> (try split_ifs) <;> omega
        have hNextSWMono : ∀ f' : Nat,
            (inv.sPh c₀ s₀ d₀).slotWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f' ≤
              nextPh.slotWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f' := by
          intro f'
          rw [hS]; dsimp only [nextPh, ExtRingSchema.chunkEnd]
          split_ifs <;> simp only [ExtSPhase.slotWritten] <;> (try split_ifs) <;> omega
        let sr' := Function.update inv.slotRound c.history.length rnd
        have hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i := fun i hi =>
          Function.update_of_ne (Nat.ne_of_lt hi) _ _
        have hCoup := inv.coupled c₀ s₀ d₀; rw [hS] at hCoup
        -- DRF on slot write: any prior access to `S.slotAddr c₀ s₀ d₀ (rnd % R) fld` is HB-before!
        have hNoRace' : SimpleDRF (extRingLaunch S repairedExtVariant) (c.history ++ [y]) := by
          refine noRace_append inv.noRace (fun i x q km km' m m' hiLt hi hx hy _ _ => ?_)
          simp [y, Occurrence.access, eStCell, Event.accesses] at hy
          rcases hy with ⟨rfl, rfl, rfl⟩
          have hOk := inv.occClean i x hi _ km m hx
          rcases hOk with ⟨hCtrl, _⟩ | ⟨hReg, _⟩ | ⟨_, _, _, _, _, hEq, _⟩ |
            ⟨_, _, _, hEq, _⟩ | ⟨_, _, _, _, _, _, hEq, _⟩ | ⟨ch', s', d', fld', hEq, hbr⟩
          · exact absurd (isExtMeta_of_ctrl hCtrl) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd (or_skip2' (or_skip2' (Or.inl hReg))) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd (hEq.symm ▸ isExtMeta_sendHead _ _ _) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd (hEq.symm ▸ isExtMeta_recvChOff _ _ _) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd hEq (S.slotAddr_ne_outAddr _ _ _ _ _ _ _ _)
          · obtain ⟨hcEq, hsEq, hdEq, hModEq, hfEq⟩ := S.slotAddr_inj hEq
            have hc' : c₀ = ch' := Fin.ext hcEq
            have hs' : s₀ = s' := Fin.ext hsEq
            have hd' : d₀ = d' := Fin.ext hdEq
            subst hc'; subst hs'; subst hd'; subst hfEq
            rcases hbr with ⟨hPrS, _⟩ | ⟨hPrR, hReadLt⟩
            · exact .single ⟨x, y, by rw [List.getElem?_append_left hiLt]; exact hi,
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hiLt,
                Or.inl ⟨sA, hPrS, rfl⟩⟩
            · -- Receiver previously read `inv.slotRound i < slotRead ≤ tailWaited ≤ tailCount = b * C ≤ rnd`
              have hRB := extRPhase_bounds (inv.validR c₀ s₀ d₀) fld.val
              have hk'Lt : inv.slotRound i < rnd := by
                have := hCoup.2.2.1; simp [ExtSPhase.tailCount] at this; omega
              have hk'Add : inv.slotRound i + S.ringCap ≤ rnd := by
                by_contra hNot
                exact mod_ne_of_lt_add hk'Lt (by omega) hModEq.symm
              have hCeilGt : S.ringCap < (inv.sPh c₀ s₀ d₀).slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk := by
                rw [hS]; simp [ExtSPhase.slotCeiling]; omega
              obtain ⟨whIdx, hwhLt, hwhPr, hwhHB⟩ := inv.waitHeadHB c₀ s₀ d₀ hCeilGt
              have h1 := hwhHB i x (rnd % S.ringCap) fld km m hiLt hi hPrR hx
                (by rw [hS]; simp [ExtSPhase.slotCeiling]; omega)
              obtain ⟨z, hzAt, hzPr⟩ := Option.bind_eq_some_iff.mp hwhPr
              have h2 : SimpleDirectHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                  (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) whIdx c.history.length :=
                ⟨z, y, by rw [List.getElem?_append_left hwhLt]; exact hzAt,
                 by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hwhLt,
                 Or.inl ⟨sA, hzPr, rfl⟩⟩
              exact .tail (simpleHB_append h1) h2
        refine ⟨{
          sPh := upd3 inv.sPh c₀ s₀ d₀ nextPh, rPh := inv.rPh, slotRound := sr', pending := inv.pending
          validS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
            · simp [upd3_ne _ _ he, inv.validS ch s d]
          validR := inv.validR
          pcS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.pcS ch s d
          pcR := hPcR, pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact hCoup
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_startOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have hEqSD : nextPh.startDone = (inv.sPh ch s d).startDone := by
                rw [hS]; dsimp only [nextPh]; split_ifs <;> rfl
              rw [upd3_self, hEqSD]; exact inv.memStart ch s d
            · rw [upd3_ne _ _ he]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_endOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have hEqED : nextPh.endDone = (inv.sPh ch s d).endDone := by
                rw [hS]; dsimp only [nextPh]; split_ifs <;> rfl
              rw [upd3_self, hEqED]; exact inv.memEnd ch s d
            · rw [upd3_ne _ _ he]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_tail _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memTail ch s d; rw [hS] at this
              rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact this
            · rw [upd3_ne _ _ he]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_head _ _ _))]
            exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_rankPrefix _ _))]
            exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_recvChOff _ _ _))]
            exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq.symm ▸ isExtMeta_sendHead _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self] at hl; dsimp only [nextPh] at hl
              apply inv.memSendHead ch s d idx hi; rw [hS]; split_ifs at hl <;> exact hl
            · rw [upd3_ne _ _ he] at hl; exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f' k' h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self, hNextSW f'.val f'.isLt] at h2
              by_cases hfEq : f'.val = f
              · have hFEq : f' = fld := Fin.ext hfEq
                subst hFEq
                rw [if_pos rfl] at h2
                by_cases hkEq : k' = rnd
                · subst hkEq; exact DistState.cell_putCell _ _ _
                · have hkLt : k' < rnd := by omega
                  have hkClose : rnd < k' + S.ringCap := by
                    have := hCoup.2.2.2; simp [ExtSPhase.slotCeiling] at this; omega
                  rw [DistState.cell_putCell_ne _ (fun hq => by
                    obtain ⟨_, _, _, hM, _⟩ := S.slotAddr_inj hq
                    exact mod_ne_of_lt_add hkLt hkClose hM)]
                  exact inv.memSlot ch s d fld k' h1 (by rw [hS]; simp [ExtSPhase.slotWritten, fld]; omega)
              · rw [if_neg hfEq] at h2
                rw [DistState.cell_putCell_ne _ (fun hq => by
                  obtain ⟨_, _, _, _, hF⟩ := S.slotAddr_inj hq
                  exact hfEq (congrArg Fin.val hF))]
                exact inv.memSlot ch s d f' k' h1 h2
            · rw [upd3_ne _ _ he] at h2
              rw [DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨h1', h2', h3', _, _⟩ := S.slotAddr_inj hq
                exact he ⟨Fin.ext h1', Fin.ext h2', Fin.ext h3'⟩)]
              exact inv.memSlot ch s d f' k' h1 h2
          memOut := fun ch s d f' k' h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (S.slotAddr_ne_outAddr _ _ _ _ _ _ _ _).symm]
            exact inv.memOut ch s d f' k' h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (hsl c₀ s₀ d₀ (rnd % S.ringCap) fld)]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv hSrOld
            (fun ch s d f' => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self]; exact hNextSWMono f'
              · rw [upd3_ne _ _ he])
            (fun _ _ _ _ => Nat.le_refl _)
            (fun p km m ha => by
              simp [Occurrence.access, eStCell, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              refine or_skip2' (or_skip2' (Or.inr ⟨c₀, s₀, d₀, fld,
                by simp [sr', fld],
                Or.inl ⟨rfl, by rw [upd3_self, hNextSW fld.val fld.isLt, if_pos rfl]; simp [sr']⟩⟩)))
          tailMilestone := fun ch s d hPos => by
            have hTUnch : (upd3 inv.sPh c₀ s₀ d₀ nextPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk =
                (inv.sPh ch s d).tailCount (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self, hS]; dsimp only [nextPh]; split_ifs <;> rfl
              · rw [upd3_ne _ _ he]
            rw [hTUnch] at hPos ⊢
            refine preserve_tailMilestone inv ch s d hSrOld
              (fun km m ha => by
                simp [Occurrence.access, eStCell, Event.accesses] at ha
                exact absurd (ha.2.1.symm ▸ isExtMeta_tail _ _ _) (S.slotAddr_not_meta _ _ _ _ _))
              (fun sl fld' km m hp ha hlt => ?_) hPos
            simp [Occurrence.program?] at hp
            obtain ⟨hcEq, hsEq, hdEq⟩ := extSenderGroup_inj hp
            have hc' : c₀ = ch := Fin.ext hcEq; have hs' : s₀ = s := Fin.ext hsEq; have hd' : d₀ = d := Fin.ext hdEq
            subst hc'; subst hs'; subst hd'
            simp [sr', hS, ExtSPhase.tailCount] at hlt
            omega
          headMilestone := fun ch s d hPos =>
            preserve_headMilestone inv ch s d hSrOld
              (fun km m ha => by
                simp [Occurrence.access, eStCell, Event.accesses] at ha
                exact absurd (ha.2.1.symm ▸ isExtMeta_head _ _ _) (S.slotAddr_not_meta _ _ _ _ _))
              (fun sl fld' km m hp _ _ => by
                simp [Occurrence.program?] at hp
                exact extSenderGroup_ne_extRecvGroup _ _ _ _ _ _ hp) hPos
          waitTailHB := fun ch s d hPos =>
            preserve_waitTailHB inv ch s d hSrOld
              (fun sl fld' km m hp _ hlt => by
                simp [Occurrence.program?] at hp
                obtain ⟨hcEq, hsEq, hdEq⟩ := extSenderGroup_inj hp
                have hc' : c₀ = ch := Fin.ext hcEq; have hs' : s₀ = s := Fin.ext hsEq; have hd' : d₀ = d := Fin.ext hdEq
                subst hc'; subst hs'; subst hd'
                have hTW := hCoup.2.2.1; simp [sr', ExtSPhase.tailCount] at hlt hTW
                omega) hPos
          waitHeadHB := fun ch s d hPos => by
            have hCUnch : (upd3 inv.sPh c₀ s₀ d₀ nextPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk =
                (inv.sPh ch s d).slotCeiling (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self, hS]; dsimp only [nextPh]; split_ifs <;> rfl
              · rw [upd3_ne _ _ he]
            rw [hCUnch] at hPos ⊢
            exact preserve_waitHeadHB inv ch s d hSrOld
              (fun sl fld' km m hp _ _ => by
                simp [Occurrence.program?] at hp
                exact extSenderGroup_ne_extRecvGroup _ _ _ _ _ _ hp) hPos
          noRace := hNoRace'
        }⟩
  | writeTail b w =>
    rw [hS] at hVal
    dsimp only [ExtSPhase.Valid] at hVal
    cases w
    · simp [hS, extSenderPhaseCursor] at hPC
    · simp [hS, extSenderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let y := Occurrence.issued sA (eStNat sA (chTailAddr c₀.val s₀.val d₀.val) eSysRel (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b))
        let nextPh := enterChunkSPhase S (S.chRouteLen c₀ s₀ d₀) (b + 1)
        have hEC := enterChunkSPhase_props S (S.chSliceTokens c₀).length c₀ s₀ d₀ (b + 1)
        have hCoup := inv.coupled c₀ s₀ d₀; rw [hS] at hCoup
        have hNoW : ∀ ch s d km m, (ch ≠ c₀ ∨ s ≠ s₀ ∨ d ≠ d₀) →
            y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m hne ha
          simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          obtain ⟨h1, h2, h3⟩ := chTailAddr_inj ha.2.1
          rcases hne with h | h | h
          · exact absurd (Fin.ext h1) h
          · exact absurd (Fin.ext h2) h
          · exact absurd (Fin.ext h3) h
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chTailAddr, chHeadAddr] at ha
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := by
          intro ch s d sl fld km m ha; simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_tail _ _ _)
        have hCeilCases : (nextPh.slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk =
              (inv.sPh c₀ s₀ d₀).slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk) ∨
            nextPh.slotCeiling (S.chRouteLen c₀ s₀ d₀) S.chunk ≤ S.ringCap := by
          rw [hS, hEC.2.2.2.2.2.2.2]
          simp only [ExtSPhase.slotCeiling]
          split_ifs with h1 h2
          · left; exact (Nat.min_eq_left (Nat.le_of_lt h1)).symm
          · right; omega
          · left; exact (Nat.min_eq_right (Nat.le_of_not_lt h1)).symm
        refine ⟨{
          sPh := upd3 inv.sPh c₀ s₀ d₀ nextPh, rPh := inv.rPh, slotRound := inv.slotRound, pending := inv.pending
          validS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hEC.1
            · simp [upd3_ne _ _ he, inv.validS ch s d]
          validR := inv.validR
          pcS := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; dsimp only [nextPh]; simp [hEC.2.1]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.pcS ch s d
          pcR := hPcR, pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              refine ⟨fun _ => by rw [upd3_self]; exact hEC.2.2.1,
                fun _ => by rw [upd3_self]; exact hEC.2.2.2.1, ?_, ?_⟩
              · rw [upd3_self, hEC.2.2.2.2.2.1]
                have := hCoup.2.2.1; simp [ExtSPhase.tailCount] at this
                have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
              · rw [upd3_self]
                rcases hCeilCases with hEq | hLe
                · rw [hEq, hS]; exact hCoup.2.2.2
                · omega
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chStartOff, chTailAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self]
              have := inv.memStart ch s d; rw [hS] at this; simpa [nextPh, hEC.2.2.1] using this
            · rw [upd3_ne _ _ he]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chEndOff, chTailAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self]
              have := inv.memEnd ch s d; rw [hS] at this; simpa [nextPh, hEC.2.2.2.1] using this
            · rw [upd3_ne _ _ he]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self]; dsimp only [nextPh]
              simp [hEC.2.2.2.2.2.1, ExtRingSchema.chunkEnd, DistState.cell_putCell]
            · rw [upd3_ne _ _ he, DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨h1, h2, h3⟩ := chTailAddr_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, chTailAddr])]; exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chTailAddr])]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chRecvOffsetAddr, chTailAddr])]; exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chSendHeadAddr, chTailAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self] at hl
              apply inv.memSendHead ch s d idx hi; rw [hS]; simpa [nextPh, hEC.2.2.2.2.1] using hl
            · rw [upd3_ne _ _ he] at hl; exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f rnd h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq ▸ isExtMeta_tail _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self, hEC.2.2.2.2.2.2.1 f] at h2
              exact inv.memSlot ch s d f rnd h1 (by rw [hS]; exact h2)
            · rw [upd3_ne _ _ he] at h2; exact inv.memSlot ch s d f rnd h1 h2
          memOut := fun ch s d f rnd h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq ▸ isExtMeta_tail _ _ _))]
            exact inv.memOut ch s d f rnd h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => hnm (by rw [hq]; exact isExtMeta_tail _ _ _))]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl)
            (fun ch s d f => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self, hS]
                by_cases hf : f < S.numFields
                · rw [hEC.2.2.2.2.2.2.1 ⟨f, hf⟩]; exact Nat.le_refl _
                · have hMono : (b + 1) * S.chunk ≤ (b + 1 + 1) * S.chunk := Nat.mul_le_mul_right _ (by omega)
                  dsimp only [nextPh, enterChunkSPhase]
                  split_ifs
                  all_goals (simp [ExtSPhase.slotWritten]; try omega)
              · rw [upd3_ne _ _ he])
            (fun _ _ _ _ => Nat.le_refl _)
            (fun p km m ha => by
              simp [Occurrence.access, eStNat, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact Or.inl ⟨Or.inr (Or.inr (Or.inl rfl)), .release, rfl⟩)
          tailMilestone := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              refine ⟨c.history.length, by simp,
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [Occurrence.event?, eStNat],
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [Occurrence.program?],
                fun j _ hgt hjLt => by simp at hjLt; omega,
                fun i z sl fld km m hiLt hi _ hacc _ => by
                  by_cases hOld : i < c.history.length
                  · exact hOld
                  · simp at hiLt; have rflI : i = c.history.length := by omega
                    subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp at hi; subst hi; exact absurd hacc (hNoSl ch s d sl fld km m)⟩
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_tailMilestone inv ch s d (fun _ _ => rfl)
                (fun km m => hNoW ch s d km m (by by_contra h'; push Not at h'; exact he h'))
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          headMilestone := fun ch s d hPos =>
            preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHW ch s d)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitTailHB := fun ch s d hPos =>
            preserve_waitTailHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitHeadHB := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self] at hPos ⊢
              rcases hCeilCases with hEq | hLe
              · rw [hEq] at hPos ⊢
                exact preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                  (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
              · omega
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          noRace := noRace_append_sysCtrl inv (Or.inr (Or.inr (Or.inl rfl)))
        }⟩

-- Shared helper for receiver fire steps that do not mutate memory and keep `headCount`,
-- `tailWaited`, `slotRead`, `outWritten`, and `recvChOffDone` unchanged (all 5 header load/wait steps!).
private theorem extInv_recv_noop_fire {S : ExtRingSchema} {σ₀ : DistState}
    {c : Config ExtPC} (inv : ExtInv S σ₀ c)
    (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    {e : Emission} {nextPC : ExtPC} {nextPh : ExtRPhase}
    (hVal : nextPh.Valid (decide (0 < s₀.val)) (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields)
    (hCur : extRecvPhaseCursor S c₀ s₀ d₀ nextPh = some (.ready nextPC))
    (hSW : nextPh.startWaited = Bool.true → (inv.sPh c₀ s₀ d₀).startDone = Bool.true)
    (hEW : nextPh.endWaited = Bool.true → (inv.sPh c₀ s₀ d₀).endDone = Bool.true)
    (hEqRCO : nextPh.recvChOffDone = (inv.rPh c₀ s₀ d₀).recvChOffDone)
    (hEqH : nextPh.headCount (S.chRouteLen c₀ s₀ d₀) S.chunk = (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk)
    (hEqTW : nextPh.tailWaited (S.chRouteLen c₀ s₀ d₀) S.chunk = (inv.rPh c₀ s₀ d₀).tailWaited (S.chRouteLen c₀ s₀ d₀) S.chunk)
    (hEqSR : ∀ f, nextPh.slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f = (inv.rPh c₀ s₀ d₀).slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f)
    (hEqOW : ∀ f, nextPh.outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f = (inv.rPh c₀ s₀ d₀).outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f)
    (hNoTailW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, (Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e).access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false)
    (hNoHeadW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, (Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e).access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false)
    (hNoSlot : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ (Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e).access (S.slotAddr ch.val s.val d.val sl fld) km m)
    (hNewOk : ∀ p km m, (Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e).access p km m →
      ExtOccAccessOk S inv.sPh (upd3 inv.rPh c₀ s₀ d₀ nextPh) inv.slotRound c.history.length
        (Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e) p km m)
    (hNoRace : SimpleDRF (extRingLaunch S repairedExtVariant)
      (c.history ++ [Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e])) :
    Nonempty (ExtInv S σ₀ { c with
      history := c.history ++ [Occurrence.issued (extRecvGroup c₀.val d₀.val s₀.val) e]
      pc := Function.update c.pc (extRecvGroup c₀.val d₀.val s₀.val) (some (.ready nextPC)) }) :=
  ⟨{ sPh := inv.sPh, rPh := upd3 inv.rPh c₀ s₀ d₀ nextPh, slotRound := inv.slotRound, pending := inv.pending
     validS := inv.validS
     validR := fun ch s d => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hVal
       · simp [upd3_ne _ _ he, inv.validR ch s d]
     pcS := fun ch s d => by
       dsimp only; rw [Function.update_of_ne (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _)]; exact inv.pcS ch s d
     pcR := fun ch s d => by
       dsimp only
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩; simp [hCur]
       · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
           obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
         exact inv.pcR ch s d
     pcOther := fun a hS hR => by
       dsimp only; rw [Function.update_of_ne (hR c₀ d₀ s₀)]; exact inv.pcOther a hS hR
     coupled := fun ch s d => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩
         have hC := inv.coupled ch s d
         exact ⟨by rw [upd3_self]; exact hSW, by rw [upd3_self]; exact hEW,
           by rw [upd3_self, hEqTW]; exact hC.2.2.1, by rw [upd3_self, hEqH]; exact hC.2.2.2⟩
       · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
     memStart := inv.memStart, memEnd := inv.memEnd, memTail := inv.memTail
     memHead := fun ch s d => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hEqH]; exact inv.memHead ch s d
       · rw [upd3_ne _ _ he]; exact inv.memHead ch s d
     memRankPrefix := inv.memRankPrefix
     memRecvChOff := fun ch s d hd => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hEqRCO] at hd; exact inv.memRecvChOff ch s d hd
       · rw [upd3_ne _ _ he] at hd; exact inv.memRecvChOff ch s d hd
     memSendHead := inv.memSendHead
     memSlot := fun ch s d f rnd h1 h2 => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hEqH] at h1; exact inv.memSlot ch s d f rnd h1 h2
       · rw [upd3_ne _ _ he] at h1; exact inv.memSlot ch s d f rnd h1 h2
     memOut := fun ch s d f rnd h1 => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hEqOW f.val] at h1; exact inv.memOut ch s d f rnd h1
       · rw [upd3_ne _ _ he] at h1; exact inv.memOut ch s d f rnd h1
     memFrame := inv.memFrame
     occClean := extOccClean_append inv (fun _ _ => rfl) (fun _ _ _ _ => Nat.le_refl _)
       (fun ch s d f => by
         by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
         · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hEqSR f]
         · rw [upd3_ne _ _ he])
       hNewOk
     tailMilestone := fun ch s d hPos =>
       preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoTailW ch s d)
         (fun sl fld km m _ ha _ => hNoSlot ch s d sl fld km m ha) hPos
     headMilestone := fun ch s d hPos => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩
         rw [upd3_self, hEqH] at hPos ⊢
         exact preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHeadW ch s d)
           (fun sl fld km m _ ha _ => hNoSlot ch s d sl fld km m ha) hPos
       · rw [upd3_ne _ _ he] at hPos ⊢
         exact preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHeadW ch s d)
           (fun sl fld km m _ ha _ => hNoSlot ch s d sl fld km m ha) hPos
     waitTailHB := fun ch s d hPos => by
       by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
       · rcases he with ⟨rfl, rfl, rfl⟩
         rw [upd3_self, hEqTW] at hPos ⊢
         exact preserve_waitTailHB inv ch s d (fun _ _ => rfl)
           (fun sl fld km m _ ha _ => hNoSlot ch s d sl fld km m ha) hPos
       · rw [upd3_ne _ _ he] at hPos ⊢
         exact preserve_waitTailHB inv ch s d (fun _ _ => rfl)
           (fun sl fld km m _ ha _ => hNoSlot ch s d sl fld km m ha) hPos
     waitHeadHB := fun ch s d hPos =>
       preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
         (fun sl fld km m _ ha _ => hNoSlot ch s d sl fld km m ha) hPos
     noRace := hNoRace }⟩

/-- Receiver fire step preserves `ExtInv`. -/
private theorem extInv_step_recv_fire {S : ExtRingSchema} {σ₀ : DistState}
    {c : Config ExtPC} (inv : ExtInv S σ₀ c)
    (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtPC}
    {final : Machine} {values : List (Option MemCell)}
    (hAt : c.pc (extRecvGroup c₀.val d₀.val s₀.val) = some (.waiting h t k))
    (hEvents : FireGroup (extRingLaunch S repairedExtVariant)
      (extRecvGroup c₀.val d₀.val s₀.val) c.toMachine (h :: t) final values) :
    Nonempty (ExtInv S σ₀ { final with pc := Function.update c.pc (extRecvGroup c₀.val d₀.val s₀.val) (some (.ready (k values))) }) := by
  let rA := extRecvGroup c₀.val d₀.val s₀.val
  have hPC : extRecvPhaseCursor S c₀ s₀ d₀ (inv.rPh c₀ s₀ d₀) = some (.waiting h t k) := by
    rw [← inv.pcR c₀ s₀ d₀]; exact hAt
  have hVal := inv.validR c₀ s₀ d₀
  have hCoup := inv.coupled c₀ s₀ d₀
  have hPcOther : ∀ a,
      (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, a ≠ extSenderGroup ch.val s.val d.val) →
      (∀ ch : Fin S.numChannels, ∀ d s : Fin S.numRanks, a ≠ extRecvGroup ch.val d.val s.val) →
      Function.update c.pc rA (some (.ready (k values))) a = none := fun a hS hR => by
    rw [Function.update_of_ne (hR c₀ d₀ s₀)]; exact inv.pcOther a hS hR
  have hPcS : ∀ ch s d,
      Function.update c.pc rA (some (.ready (k values))) (extSenderGroup ch.val s.val d.val) =
        extSenderPhaseCursor S ch s d (inv.sPh ch s d) := fun ch s d => by
    rw [Function.update_of_ne (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _)]; exact inv.pcS ch s d
  cases hR : inv.rPh c₀ s₀ d₀ with
  | done w => cases w <;> simp [hR, extRecvPhaseCursor] at hPC
  | ldRankPrefix w =>
    rw [hR] at hVal
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        have hSPos : 0 < s₀.val := by simpa [ExtRPhase.Valid] using hVal
        have hRP : c.mem.cell (rankPrefixAddr (s₀.val - 1) d₀.val) = .of .nat (S.rankOffsetVal s₀ d₀) := by
          have := inv.memRankPrefix ⟨s₀.val - 1, by omega⟩ d₀
          rw [S.rankOffset_eq, dif_pos hSPos]; exact this
        have hRead : readNatD' (some (c.mem.cell (rankPrefixAddr (s₀.val - 1) d₀.val))) = S.rankOffsetVal s₀ d₀ := by
          simp [hRP, readNatD']
        refine extInv_recv_noop_fire inv c₀ s₀ d₀ (nextPh := .waitStart Bool.false)
          trivial (by simp [extRecvPhaseCursor, hRead])
          (fun h => by simp [ExtRPhase.startWaited] at h)
          (fun h => by simp [ExtRPhase.endWaited] at h)
          (by rw [hR]; rfl) (by rw [hR]; rfl) (by rw [hR]; rfl)
          (fun _ => by rw [hR]; rfl) (fun _ => by rw [hR]; rfl)
          (fun _ _ _ _ _ ha => by simp [Occurrence.access, eLdCell, Event.accesses, rankPrefixAddr, chTailAddr] at ha)
          (fun _ _ _ _ _ ha => by simp [Occurrence.access, eLdCell, Event.accesses, rankPrefixAddr, chHeadAddr] at ha)
          (fun _ _ _ _ _ _ _ ha => by
            simp [Occurrence.access, eLdCell, Event.accesses] at ha
            exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_rankPrefix _ _))
          (fun p km m ha => by
            simp [Occurrence.access, eLdCell, Event.accesses] at ha
            rcases ha with ⟨rfl, rfl, rfl⟩
            exact Or.inr (Or.inl ⟨rfl, rfl⟩))
          (by
            refine noRace_append inv.noRace (fun i x q km km' m m' hiLt hi hx hy hwr _ => ?_)
            simp [Occurrence.access, eLdCell, Event.accesses] at hy
            rcases hy with ⟨rfl, rfl, rfl⟩
            have hOk := inv.occClean i x hi _ km m hx
            rcases hOk with ⟨hCtrl, _⟩ | ⟨_, rfl⟩ | ⟨_, _, _, _, _, hEq, _⟩ |
              ⟨_, _, _, hEq, _⟩ | ⟨_, _, _, _, _, _, hEq, _⟩ | ⟨_, _, _, _, hEq, _⟩
            · exfalso; rcases hCtrl with h | h | h | h <;> simp [rankPrefixAddr] at h
            · simp [AccessKind.writes] at hwr
            · exfalso; simp [rankPrefixAddr, chSendHeadAddr] at hEq
            · exfalso; simp [rankPrefixAddr, chRecvOffsetAddr] at hEq
            · exact absurd (hEq ▸ isExtMeta_rankPrefix _ _) (S.outAddr_not_meta _ _ _)
            · exact absurd (hEq ▸ isExtMeta_rankPrefix _ _) (S.slotAddr_not_meta _ _ _ _ _))
  | waitStart w =>
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with | wait _ _ _ _ _ old hRead hHolds =>
          have hSD : (inv.sPh c₀ s₀ d₀).startDone = Bool.true := by
            have hM := inv.memStart c₀ s₀ d₀
            simp [Machine.count?, hM] at hRead
            cases hsd : (inv.sPh c₀ s₀ d₀).startDone
            · simp [hsd] at hRead; subst hRead; simp [Cmp.holds] at hHolds
            · rfl
          refine extInv_recv_noop_fire inv c₀ s₀ d₀ (nextPh := .ldStart Bool.false)
            trivial (by simp [extRecvPhaseCursor])
            (fun _ => hSD) (fun h => by simp [ExtRPhase.endWaited] at h)
            (by rw [hR]; rfl) (by rw [hR]; rfl) (by rw [hR]; rfl)
            (fun _ => by rw [hR]; rfl) (fun _ => by rw [hR]; rfl)
            (fun _ _ _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; rcases ha with ⟨rfl, _, _⟩; rfl)
            (fun _ _ _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; rcases ha with ⟨rfl, _, _⟩; rfl)
            (fun _ _ _ _ _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_startOff _ _ _))
            (fun _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨Or.inl rfl, .acquire, rfl⟩)
            (noRace_append_wait inv (Or.inl rfl))
  | ldStart w =>
    rw [hR] at hCoup
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        have hSD : (inv.sPh c₀ s₀ d₀).startDone = Bool.true := hCoup.1 rfl
        have hRead : decodeOffset (readNatD' (some (c.mem.cell (chStartOff c₀.val s₀.val d₀.val)))) =
            S.chStartVal c₀ s₀ d₀ := by
          simp [inv.memStart c₀ s₀ d₀, hSD, readNatD']
        refine extInv_recv_noop_fire inv c₀ s₀ d₀ (nextPh := .stRecvChOff Bool.false)
          trivial (by simp [extRecvPhaseCursor, hRead])
          (fun _ => hSD) (fun h => by simp [ExtRPhase.endWaited] at h)
          (by rw [hR]; rfl) (by rw [hR]; rfl) (by rw [hR]; rfl)
          (fun _ => by rw [hR]; rfl) (fun _ => by rw [hR]; rfl)
          (fun _ _ _ _ _ ha => by simp [Occurrence.access, eLdCell, Event.accesses, chStartOff, chTailAddr] at ha)
          (fun _ _ _ _ _ ha => by simp [Occurrence.access, eLdCell, Event.accesses, chStartOff, chHeadAddr] at ha)
          (fun _ _ _ _ _ _ _ ha => by
            simp [Occurrence.access, eLdCell, Event.accesses] at ha
            exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_startOff _ _ _))
          (fun p km m ha => by
            simp [Occurrence.access, eLdCell, Event.accesses] at ha
            rcases ha with ⟨rfl, rfl, rfl⟩
            exact Or.inl ⟨Or.inl rfl, .relaxed, rfl⟩)
          (noRace_append_sysCtrl inv (Or.inl rfl))
  | stRecvChOff w =>
    rw [hR] at hCoup
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let y := Occurrence.issued rA (eStNat rA (chRecvOffsetAddr c₀.val s₀.val d₀.val) .plain (S.chStartVal c₀ s₀ d₀))
        have hNoW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chRecvOffsetAddr, chTailAddr] at ha
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chRecvOffsetAddr, chHeadAddr] at ha
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := by
          intro ch s d sl fld km m ha; simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_recvChOff _ _ _)
        have hNoRace' : SimpleDRF (extRingLaunch S repairedExtVariant) (c.history ++ [y]) := by
          refine noRace_append inv.noRace (fun i x q km km' m m' hiLt hi hx hy _ _ => ?_)
          simp [y, Occurrence.access, eStNat, Event.accesses] at hy
          rcases hy with ⟨rfl, rfl, rfl⟩
          have hOk := inv.occClean i x hi _ km m hx
          rcases hOk with ⟨hCtrl, _⟩ | ⟨hReg, _⟩ | ⟨_, _, _, _, _, hEq, _⟩ |
            ⟨ch', s', d', hEq, hPr⟩ | ⟨_, _, _, _, _, _, hEq, _⟩ | ⟨_, _, _, _, hEq, _⟩
          · exfalso; rcases hCtrl with h | h | h | h <;> simp [chRecvOffsetAddr] at h
          · exfalso; simp [chRecvOffsetAddr] at hReg
          · exfalso; simp [chRecvOffsetAddr, chSendHeadAddr] at hEq
          · obtain ⟨hcEq, hsEq, hdEq⟩ := chRecvOffsetAddr_inj hEq
            have hc' : c₀ = ch' := Fin.ext hcEq; have hs' : s₀ = s' := Fin.ext hsEq; have hd' : d₀ = d' := Fin.ext hdEq
            subst hc'; subst hs'; subst hd'
            exact .single ⟨x, y, by rw [List.getElem?_append_left hiLt]; exact hi,
              by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hiLt, Or.inl ⟨rA, hPr, rfl⟩⟩
          · exact absurd (hEq ▸ isExtMeta_recvChOff _ _ _) (S.outAddr_not_meta _ _ _)
          · exact absurd (hEq ▸ isExtMeta_recvChOff _ _ _) (S.slotAddr_not_meta _ _ _ _ _)
        refine ⟨{
          sPh := inv.sPh, rPh := upd3 inv.rPh c₀ s₀ d₀ (.waitEnd Bool.false), slotRound := inv.slotRound, pending := inv.pending
          validS := inv.validS
          validR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtRPhase.Valid]
            · simp [upd3_ne _ _ he, inv.validR ch s d]
          pcS := hPcS
          pcR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [extRecvPhaseCursor]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
              exact inv.pcR ch s d
          pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; exact hCoup
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chStartOff, chRecvOffsetAddr])]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chEndOff, chRecvOffsetAddr])]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, chRecvOffsetAddr])]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, chRecvOffsetAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; have := inv.memHead ch s d; rwa [hR] at this
            · rw [upd3_ne _ _ he]; exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chRecvOffsetAddr])]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; exact DistState.cell_putCell _ _ _
            · rw [upd3_ne _ _ he] at hd
              rw [DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨h1, h2, h3⟩ := chRecvOffsetAddr_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chSendHeadAddr, chRecvOffsetAddr])]
            exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f rnd h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq ▸ isExtMeta_recvChOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self] at h1; exact inv.memSlot ch s d f rnd (by rw [hR]; exact h1) h2
            · rw [upd3_ne _ _ he] at h1; exact inv.memSlot ch s d f rnd h1 h2
          memOut := fun ch s d f rnd h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq ▸ isExtMeta_recvChOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtRPhase.outWritten] at h1
            · rw [upd3_ne _ _ he] at h1; exact inv.memOut ch s d f rnd h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => hnm (by rw [hq]; exact isExtMeta_recvChOff _ _ _))]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl) (fun _ _ _ _ => Nat.le_refl _)
            (fun ch s d f => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simp [hR, ExtRPhase.slotRead]
              · simp [upd3_ne _ _ he])
            (fun p km m ha => by
              simp [Occurrence.access, eStNat, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact Or.inr (Or.inr (Or.inr (Or.inl ⟨c₀, s₀, d₀, rfl, rfl⟩))))
          tailMilestone := fun ch s d hPos =>
            preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoW ch s d)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          headMilestone := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtRPhase.headCount] at hPos
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHW ch s d)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitTailHB := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [ExtRPhase.tailWaited] at hPos
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_waitTailHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitHeadHB := fun ch s d hPos =>
            preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          noRace := hNoRace'
        }⟩
  | waitEnd w =>
    rw [hR] at hCoup
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with | wait _ _ _ _ _ old hRead hHolds =>
          have hED : (inv.sPh c₀ s₀ d₀).endDone = Bool.true := by
            have hM := inv.memEnd c₀ s₀ d₀
            simp [Machine.count?, hM] at hRead
            cases hed : (inv.sPh c₀ s₀ d₀).endDone
            · simp [hed] at hRead; subst hRead; simp [Cmp.holds] at hHolds
            · rfl
          refine extInv_recv_noop_fire inv c₀ s₀ d₀ (nextPh := .ldEnd Bool.false)
            trivial (by simp [extRecvPhaseCursor])
            (fun _ => hCoup.1 rfl) (fun _ => hED)
            (by rw [hR]; rfl) (by rw [hR]; rfl) (by rw [hR]; rfl)
            (fun _ => by rw [hR]; rfl) (fun _ => by rw [hR]; rfl)
            (fun _ _ _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; rcases ha with ⟨rfl, _, _⟩; rfl)
            (fun _ _ _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; rcases ha with ⟨rfl, _, _⟩; rfl)
            (fun _ _ _ _ _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_endOff _ _ _))
            (fun _ _ _ ha => by simp [Occurrence.access, eWaitNeZero, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨Or.inr (Or.inl rfl), .acquire, rfl⟩)
            (noRace_append_wait inv (Or.inr (Or.inl rfl)))
  | ldEnd w =>
    rw [hR] at hCoup
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        have hED : (inv.sPh c₀ s₀ d₀).endDone = Bool.true := hCoup.2.1 rfl
        have hRead : decodeOffset (readNatD' (some (c.mem.cell (chEndOff c₀.val s₀.val d₀.val)))) =
            S.chEndVal c₀ s₀ d₀ := by
          simp [inv.memEnd c₀ s₀ d₀, hED, readNatD']
        have hRem : S.chEndVal c₀ s₀ d₀ - S.chStartVal c₀ s₀ d₀ = S.chRouteLen c₀ s₀ d₀ := by
          unfold ExtRingSchema.chEndVal; omega
        let nextPh : ExtRPhase := if 0 < S.chRouteLen c₀ s₀ d₀ then .waitTail 0 Bool.false else .done Bool.false
        refine extInv_recv_noop_fire inv c₀ s₀ d₀ (nextPh := nextPh)
          (by 
            dsimp only [nextPh]; split_ifs with hL
            · simpa [ExtRPhase.Valid] using hL
            · trivial)
          (by
            have hLt : S.chStartVal c₀ s₀ d₀ < S.chEndVal c₀ s₀ d₀ ↔ 0 < S.chRouteLen c₀ s₀ d₀ := by
              unfold ExtRingSchema.chEndVal; omega
            dsimp only [nextPh]
            by_cases hL : 0 < S.chRouteLen c₀ s₀ d₀
            · rw [if_pos hL]
              simp only [extRecvPhaseCursor, List.getElem?_cons_zero, Option.join_some, hRead, hRem, hLt, hL, ↓reduceIte]
            · rw [if_neg hL]
              simp only [extRecvPhaseCursor, List.getElem?_cons_zero, Option.join_some, hRead, hLt, hL, ↓reduceIte])
          (fun _ => hCoup.1 rfl) (fun _ => hED)
          (by rw [hR]; dsimp only [nextPh]; split_ifs <;> rfl)
          (by rw [hR]; dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.headCount]; omega)
          (by rw [hR]; dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.tailWaited]; omega)
          (fun _ => by rw [hR]; dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.slotRead]; omega)
          (fun _ => by rw [hR]; dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.outWritten]; omega)
          (fun _ _ _ _ _ ha => by simp [Occurrence.access, eLdCell, Event.accesses, chEndOff, chTailAddr] at ha)
          (fun _ _ _ _ _ ha => by simp [Occurrence.access, eLdCell, Event.accesses, chEndOff, chHeadAddr] at ha)
          (fun _ _ _ _ _ _ _ ha => by
            simp [Occurrence.access, eLdCell, Event.accesses] at ha
            exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_endOff _ _ _))
          (fun p km m ha => by
            simp [Occurrence.access, eLdCell, Event.accesses] at ha
            rcases ha with ⟨rfl, rfl, rfl⟩
            exact Or.inl ⟨Or.inr (Or.inl rfl), .relaxed, rfl⟩)
          (noRace_append_sysCtrl inv (Or.inr (Or.inl rfl)))
  | waitTail b w =>
    rw [hR] at hVal hCoup
    dsimp only [ExtRPhase.Valid] at hVal
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with | wait _ _ _ _ _ old hRead hHolds =>
          have hTailVal : old = (inv.sPh c₀ s₀ d₀).tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk := by
            simp [Machine.count?, inv.memTail c₀ s₀ d₀] at hRead; exact hRead.symm
          subst hTailVal
          simp only [Cmp.holds, ExtRingSchema.chunkEnd] at hHolds
          let y := Occurrence.issued rA (eWaitGe rA (chTailAddr c₀.val s₀.val d₀.val) (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b))
          let nextPh : ExtRPhase :=
            if 0 < S.numFields then .ldField b (b * S.chunk) 0 Bool.false else .stHead b Bool.false
          have hNextVal : nextPh.Valid (decide (0 < s₀.val)) (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields := by
            dsimp only [nextPh]; split_ifs with hF
            · refine ⟨Nat.le_refl _, ?_, hF⟩
              have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
            · exact hVal
          have hNextCur : extRecvPhaseCursor S c₀ s₀ d₀ nextPh =
              some (.ready (if 0 < S.numFields then .rLdField (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b (b * S.chunk) 0
                else .rStHead (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b)) := by
            dsimp only [nextPh]; split_ifs <;> rfl
          have hNoW : ∀ q km m, y.access q km m → km.writes = Bool.false := fun q km m ha => by
            simp [y, Occurrence.access, eWaitGe, Event.accesses] at ha; rcases ha with ⟨rfl, _, _⟩; rfl
          have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := fun ch s d sl fld km m ha => by
            simp [y, Occurrence.access, eWaitGe, Event.accesses] at ha
            exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_tail _ _ _)
          have hTailPos : 0 < (inv.sPh c₀ s₀ d₀).tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk := by
            have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul] at hHolds; omega
          obtain ⟨tIdx, htLt, htEv, htPr, htNoW, htBef⟩ := inv.tailMilestone c₀ s₀ d₀ hTailPos
          have hWaitTailNew : ∀ i z sl fld km m, i < (c.history ++ [y]).length →
              (c.history ++ [y])[i]? = some z →
              z.program? = some (extSenderGroup c₀.val s₀.val d₀.val) →
              z.access (S.slotAddr c₀.val s₀.val d₀.val sl fld) km m →
              inv.slotRound i < min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) →
              SimpleHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                (S.slotAddr c₀.val s₀.val d₀.val sl fld) i c.history.length := by
            intro i z sl fld km m hiLt hi hp hacc hsr
            by_cases hOld : i < c.history.length
            · rw [List.getElem?_append_left hOld] at hi
              have hiLtT : i < tIdx := htBef i z sl fld km m hOld hi hp hacc (by omega)
              obtain ⟨hx, hxAt, hxPr⟩ := Option.bind_eq_some_iff.mp htPr
              have hxEv : hx.event? = some (extSenderGroup c₀.val s₀.val d₀.val, .access .store (chTailAddr c₀.val s₀.val d₀.val) eSysRel) := by
                rw [hxAt] at htEv; exact htEv
              have hRF : ReadsFrom (c.history ++ [y]) tIdx c.history.length (.word (chTailAddr c₀.val s₀.val d₀.val)) := by
                refine ⟨htLt, ?_, by simp [Counter.IsBarrier]⟩
                intro j u hj1 hj2 hjAt
                rw [List.getElem?_append_left hj2] at hjAt
                intro k' m' hacc' hwr'
                exact absurd (htNoW j u hj1 hj2 hjAt k' m' hacc') (by simp [hwr'])
              have hSync : SyncEdge .global (S.slotAddr c₀.val s₀.val d₀.val sl fld)
                  (extSenderGroup c₀.val s₀.val d₀.val, .access .store (chTailAddr c₀.val s₀.val d₀.val) eSysRel)
                  (rA, .wait (.word (chTailAddr c₀.val s₀.val d₀.val)) .ge (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b) eSysAcq) :=
                dispatch_tail_wait_syncEdge .global _ _ _ _ _
              have hPO : SimpleDirectHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                  (S.slotAddr c₀.val s₀.val d₀.val sl fld) i tIdx :=
                ⟨z, hx, by rw [List.getElem?_append_left hOld]; exact hi,
                 by rw [List.getElem?_append_left htLt]; exact hxAt, hiLtT,
                 Or.inl ⟨extSenderGroup c₀.val s₀.val d₀.val, hp, hxPr⟩⟩
              have hRelAcq : SimpleDirectHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                  (S.slotAddr c₀.val s₀.val d₀.val sl fld) tIdx c.history.length :=
                ⟨hx, y, by rw [List.getElem?_append_left htLt]; exact hxAt,
                 by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, htLt,
                 Or.inr ⟨_, _, .word (chTailAddr c₀.val s₀.val d₀.val), eSysRel, hxEv, rfl, rfl, hRF, hSync⟩⟩
              exact .tail (.single hPO) hRelAcq
            · simp at hiLt; have rflI : i = c.history.length := by omega
              subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
              simp at hi; subst hi; exact absurd hacc (hNoSl c₀ s₀ d₀ sl fld km m)
          refine ⟨{
            sPh := inv.sPh, rPh := upd3 inv.rPh c₀ s₀ d₀ nextPh, slotRound := inv.slotRound, pending := inv.pending
            validS := inv.validS
            validR := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
              · simp [upd3_ne _ _ he, inv.validR ch s d]
            pcS := hPcS
            pcR := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
              · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                  obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
                exact inv.pcR ch s d
            pcOther := hPcOther
            coupled := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                refine ⟨fun _ => hCoup.1 rfl, fun _ => hCoup.2.1 rfl, ?_, ?_⟩
                · rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> simpa [ExtRPhase.tailWaited] using hHolds
                · rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact hCoup.2.2.2
              · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
            memStart := inv.memStart, memEnd := inv.memEnd, memTail := inv.memTail
            memHead := fun ch s d => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have := inv.memHead ch s d; rw [hR] at this
                rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact this
              · rw [upd3_ne _ _ he]; exact inv.memHead ch s d
            memRankPrefix := inv.memRankPrefix
            memRecvChOff := fun ch s d hd => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                exact inv.memRecvChOff ch s d (by rw [hR]; rfl)
              · rw [upd3_ne _ _ he] at hd; exact inv.memRecvChOff ch s d hd
            memSendHead := inv.memSendHead
            memSlot := fun ch s d f rnd h1 h2 => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self] at h1; dsimp only [nextPh] at h1
                apply inv.memSlot ch s d f rnd _ h2; rw [hR]; split_ifs at h1 <;> exact h1
              · rw [upd3_ne _ _ he] at h1; exact inv.memSlot ch s d f rnd h1 h2
            memOut := fun ch s d f rnd h1 => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self] at h1; dsimp only [nextPh] at h1
                split_ifs at h1 with hF
                · exact inv.memOut ch s d f rnd (by rw [hR]; simpa [ExtRPhase.outWritten] using h1)
                · exact absurd f.isLt (by omega)
              · rw [upd3_ne _ _ he] at h1; exact inv.memOut ch s d f rnd h1
            memFrame := inv.memFrame
            occClean := extOccClean_append inv (fun _ _ => rfl) (fun _ _ _ _ => Nat.le_refl _)
              (fun ch s d f => by
                by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
                · rcases he with ⟨rfl, rfl, rfl⟩
                  rw [upd3_self, hR]; dsimp only [nextPh]; split_ifs
                  · simp [ExtRPhase.slotRead]
                  · simp [ExtRPhase.slotRead]; have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
                · rw [upd3_ne _ _ he])
              (fun p km m ha => by
                simp [Occurrence.access, eWaitGe, Event.accesses] at ha
                rcases ha with ⟨rfl, rfl, rfl⟩
                exact Or.inl ⟨Or.inr (Or.inr (Or.inl rfl)), .acquire, rfl⟩)
            tailMilestone := fun ch s d hPos =>
              preserve_tailMilestone inv ch s d (fun _ _ => rfl)
                (fun km m ha => hNoW _ km m ha)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            headMilestone := fun ch s d hPos => by
              have hHUnch : (upd3 inv.rPh c₀ s₀ d₀ nextPh ch s d).headCount (S.chRouteLen ch s d) S.chunk =
                  (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk := by
                by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
                · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR]; dsimp only [nextPh]; split_ifs <;> rfl
                · rw [upd3_ne _ _ he]
              rw [hHUnch] at hPos ⊢
              exact preserve_headMilestone inv ch s d (fun _ _ => rfl)
                (fun km m ha => hNoW _ km m ha)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            waitTailHB := fun ch s d hPos => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                have hTW : nextPh.tailWaited (S.chRouteLen ch s d) S.chunk =
                    min ((b + 1) * S.chunk) (S.chRouteLen ch s d) := by
                  dsimp only [nextPh]; split_ifs <;> rfl
                rw [upd3_self, hTW] at hPos ⊢
                refine ⟨c.history.length, by simp,
                  by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [Occurrence.program?],
                  hWaitTailNew⟩
              · rw [upd3_ne _ _ he] at hPos ⊢
                exact preserve_waitTailHB inv ch s d (fun _ _ => rfl)
                  (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            waitHeadHB := fun ch s d hPos =>
              preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
            noRace := noRace_append_wait inv (Or.inr (Or.inr (Or.inl rfl)))
          }⟩
  | ldField b rnd f w =>
    rw [hR] at hVal hCoup
    rcases hVal with ⟨hRndGe, hRndLt, hFLt⟩
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor, hFLt] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let fld : Fin S.numFields := ⟨f, hFLt⟩
        let y := Occurrence.issued rA (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) .plain)
        have hSB := extSPhase_bounds (inv.validS c₀ s₀ d₀) fld.val
        have hSlotVal : c.mem.cell (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) =
            S.itemVal c₀ s₀ d₀ rnd fld :=
          inv.memSlot c₀ s₀ d₀ fld rnd (by rw [hR]; exact hRndGe)
            (by have hT := hCoup.2.2.1; simp only [ExtRPhase.tailWaited] at hT; have := hSB.1; omega)
        let sr' := Function.update inv.slotRound c.history.length rnd
        have hSrOld : ∀ i < c.history.length, sr' i = inv.slotRound i := fun i hi =>
          Function.update_of_ne (Nat.ne_of_lt hi) _ _
        have hNoRace' : SimpleDRF (extRingLaunch S repairedExtVariant) (c.history ++ [y]) := by
          refine noRace_append inv.noRace (fun i x q km km' m m' hiLt hi hx hy _ _ => ?_)
          simp [y, Occurrence.access, eLdCell, Event.accesses] at hy
          rcases hy with ⟨rfl, rfl, rfl⟩
          have hOk := inv.occClean i x hi _ km m hx
          rcases hOk with ⟨hCtrl, _⟩ | ⟨hReg, _⟩ | ⟨_, _, _, _, _, hEq, _⟩ |
            ⟨_, _, _, hEq, _⟩ | ⟨_, _, _, _, _, _, hEq, _⟩ | ⟨ch', s', d', fld', hEq, hbr⟩
          · exact absurd (isExtMeta_of_ctrl hCtrl) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd (or_skip2' (or_skip2' (Or.inl hReg))) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd (hEq.symm ▸ isExtMeta_sendHead _ _ _) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd (hEq.symm ▸ isExtMeta_recvChOff _ _ _) (S.slotAddr_not_meta _ _ _ _ _)
          · exact absurd hEq (S.slotAddr_ne_outAddr _ _ _ _ _ _ _ _)
          · obtain ⟨hcEq, hsEq, hdEq, hModEq, hfEq⟩ := S.slotAddr_inj hEq
            have hc' : c₀ = ch' := Fin.ext hcEq; have hs' : s₀ = s' := Fin.ext hsEq; have hd' : d₀ = d' := Fin.ext hdEq
            subst hc'; subst hs'; subst hd'; subst hfEq
            rcases hbr with ⟨hPrS, hWrLt⟩ | ⟨hPrR, _⟩
            · -- Sender previously wrote `inv.slotRound i < slotWritten ≤ slotCeiling ≤ headCount + R ≤ rnd + R`
              have hSrLtAdd : inv.slotRound i < rnd + S.ringCap := by
                have hC := hCoup.2.2.2; simp only [ExtRPhase.headCount] at hC; have := hSB.2.1; omega
              have hSrLe : inv.slotRound i ≤ rnd := by
                by_contra hgt
                exact mod_ne_of_lt_add (Nat.lt_of_not_le hgt) hSrLtAdd hModEq
              have hTWPos : 0 < (inv.rPh c₀ s₀ d₀).tailWaited (S.chRouteLen c₀ s₀ d₀) S.chunk := by
                rw [hR]; simp only [ExtRPhase.tailWaited]; omega
              obtain ⟨wtIdx, hwtLt, hwtPr, hwtHB⟩ := inv.waitTailHB c₀ s₀ d₀ hTWPos
              have h1 := hwtHB i x (rnd % S.ringCap) fld km m hiLt hi hPrS hx
                (by rw [hR]; simp only [ExtRPhase.tailWaited]; omega)
              obtain ⟨z, hzAt, hzPr⟩ := Option.bind_eq_some_iff.mp hwtPr
              have h2 : SimpleDirectHB (extRingLaunch S repairedExtVariant) (c.history ++ [y])
                  (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) wtIdx c.history.length :=
                ⟨z, y, by rw [List.getElem?_append_left hwtLt]; exact hzAt,
                 by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hwtLt,
                 Or.inl ⟨rA, hzPr, rfl⟩⟩
              exact .tail (simpleHB_append h1) h2
            · exact .single ⟨x, y, by rw [List.getElem?_append_left hiLt]; exact hi,
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hiLt, Or.inl ⟨rA, hPrR, rfl⟩⟩
        refine ⟨{
          sPh := inv.sPh, rPh := upd3 inv.rPh c₀ s₀ d₀ (.stOut b rnd f Bool.false), slotRound := sr', pending := inv.pending
          validS := inv.validS
          validR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; exact ⟨hRndGe, hRndLt, hFLt⟩
            · simp [upd3_ne _ _ he, inv.validR ch s d]
          pcS := hPcS
          pcR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              simp [extRecvPhaseCursor, hFLt, hSlotVal, fld]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
              exact inv.pcR ch s d
          pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; exact hCoup
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := inv.memStart, memEnd := inv.memEnd, memTail := inv.memTail
          memHead := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; have := inv.memHead ch s d; rwa [hR] at this
            · rw [upd3_ne _ _ he]; exact inv.memHead ch s d
          memRankPrefix := inv.memRankPrefix
          memRecvChOff := fun ch s d hd => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; exact inv.memRecvChOff ch s d (by rw [hR]; rfl)
            · rw [upd3_ne _ _ he] at hd; exact inv.memRecvChOff ch s d hd
          memSendHead := inv.memSendHead
          memSlot := fun ch s d f' k' h1 h2 => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self] at h1; exact inv.memSlot ch s d f' k' (by rw [hR]; exact h1) h2
            · rw [upd3_ne _ _ he] at h1; exact inv.memSlot ch s d f' k' h1 h2
          memOut := fun ch s d f' k' h1 => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self] at h1; exact inv.memOut ch s d f' k' (by rw [hR]; exact h1)
            · rw [upd3_ne _ _ he] at h1; exact inv.memOut ch s d f' k' h1
          memFrame := inv.memFrame
          occClean := extOccClean_append inv hSrOld (fun _ _ _ _ => Nat.le_refl _)
            (fun ch s d f' => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩
                rw [upd3_self, hR]; simp only [ExtRPhase.slotRead]; split_ifs <;> omega
              · rw [upd3_ne _ _ he])
            (fun p km m ha => by
              simp [Occurrence.access, eLdCell, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact or_skip2' (or_skip2' (Or.inr ⟨c₀, s₀, d₀, fld,
                by simp [sr', fld],
                Or.inr ⟨rfl, by rw [upd3_self]; simp [sr', ExtRPhase.slotRead, fld]⟩⟩)))
          tailMilestone := fun ch s d hPos =>
            preserve_tailMilestone inv ch s d hSrOld
              (fun km m ha => by
                simp [Occurrence.access, eLdCell, Event.accesses] at ha
                exact absurd (ha.2.1.symm ▸ isExtMeta_tail _ _ _) (S.slotAddr_not_meta _ _ _ _ _))
              (fun sl fld' km m hp _ _ => by
                simp [Occurrence.program?] at hp
                exact (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _).symm hp) hPos
          headMilestone := fun ch s d hPos => by
            have hHUnch : (upd3 inv.rPh c₀ s₀ d₀ (.stOut b rnd f Bool.false) ch s d).headCount (S.chRouteLen ch s d) S.chunk =
                (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR]; rfl
              · rw [upd3_ne _ _ he]
            rw [hHUnch] at hPos ⊢
            refine preserve_headMilestone inv ch s d hSrOld
              (fun km m ha => by
                simp [Occurrence.access, eLdCell, Event.accesses] at ha
                exact absurd (ha.2.1.symm ▸ isExtMeta_head _ _ _) (S.slotAddr_not_meta _ _ _ _ _))
              (fun sl fld' km m hp _ hlt => ?_) hPos
            simp [Occurrence.program?] at hp
            obtain ⟨hcEq, hdEq, hsEq⟩ := extRecvGroup_inj hp
            have hc' : c₀ = ch := Fin.ext hcEq; have hs' : s₀ = s := Fin.ext hsEq; have hd' : d₀ = d := Fin.ext hdEq
            subst hc'; subst hs'; subst hd'
            simp [sr', hR, ExtRPhase.headCount] at hlt; omega
          waitTailHB := fun ch s d hPos => by
            have hTWUnch : (upd3 inv.rPh c₀ s₀ d₀ (.stOut b rnd f Bool.false) ch s d).tailWaited (S.chRouteLen ch s d) S.chunk =
                (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR]; rfl
              · rw [upd3_ne _ _ he]
            rw [hTWUnch] at hPos ⊢
            exact preserve_waitTailHB inv ch s d hSrOld
              (fun sl fld' km m hp _ _ => by
                simp [Occurrence.program?] at hp
                exact (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _).symm hp) hPos
          waitHeadHB := fun ch s d hPos =>
            preserve_waitHeadHB inv ch s d hSrOld
              (fun sl fld' km m hp _ hlt => by
                simp [Occurrence.program?] at hp
                obtain ⟨hcEq, hdEq, hsEq⟩ := extRecvGroup_inj hp
                have hc' : c₀ = ch := Fin.ext hcEq; have hs' : s₀ = s := Fin.ext hsEq; have hd' : d₀ = d := Fin.ext hdEq
                subst hc'; subst hs'; subst hd'
                have hCL := hCoup.2.2.2; simp [sr', ExtRPhase.headCount] at hlt hCL; omega) hPos
          noRace := hNoRace'
        }⟩
  | stOut b rnd f w =>
    rw [hR] at hVal hCoup
    rcases hVal with ⟨hRndGe, hRndLt, hFLt⟩
    cases w
    · simp [hR, extRecvPhaseCursor, hFLt] at hPC
    · simp [hR, extRecvPhaseCursor, hFLt] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let fld : Fin S.numFields := ⟨f, hFLt⟩
        let y := Occurrence.issued rA (eStCell rA (S.outAddr d₀.val (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀ + rnd) fld) .plain (S.itemVal c₀ s₀ d₀ rnd fld))
        let nextPh : ExtRPhase :=
          if f + 1 < S.numFields then .ldField b rnd (f + 1) Bool.false
          else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .ldField b (rnd + 1) 0 Bool.false
          else .stHead b Bool.false
        have hNextVal : nextPh.Valid (decide (0 < s₀.val)) (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields := by
          dsimp only [nextPh, ExtRingSchema.chunkEnd]; split_ifs with h1 h2
          · exact ⟨hRndGe, hRndLt, h1⟩
          · exact ⟨by omega, h2, by omega⟩
          · dsimp only [ExtRPhase.Valid]; omega
        have hNextCur : extRecvPhaseCursor S c₀ s₀ d₀ nextPh =
            some (.ready (if f + 1 < S.numFields then .rLdField (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b rnd (f + 1)
              else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .rLdField (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b (rnd + 1) 0
              else .rStHead (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b)) := by
          dsimp only [nextPh]; split_ifs <;> rfl
        have hNextOW : ∀ f' : Nat, f' < S.numFields → nextPh.outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f' =
            if f' = f then rnd + 1 else (inv.rPh c₀ s₀ d₀).outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f' := by
          intro f' hf'; rw [hR]; dsimp only [nextPh, ExtRingSchema.chunkEnd]
          split_ifs <;> simp only [ExtRPhase.outWritten] <;> (try split_ifs) <;> omega
        have hNextSR : ∀ f' : Nat,
            (inv.rPh c₀ s₀ d₀).slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f' ≤
              nextPh.slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f' := by
          intro f'; rw [hR]; dsimp only [nextPh, ExtRingSchema.chunkEnd]
          split_ifs <;> simp only [ExtRPhase.slotRead] <;> (try split_ifs) <;> omega
        have hNoW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStCell, Event.accesses] at ha
          exact absurd (ha.2.1.symm ▸ isExtMeta_tail _ _ _) (S.outAddr_not_meta _ _ _)
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStCell, Event.accesses] at ha
          exact absurd (ha.2.1.symm ▸ isExtMeta_head _ _ _) (S.outAddr_not_meta _ _ _)
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld' km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld') km m := by
          intro ch s d sl fld' km m ha; simp [y, Occurrence.access, eStCell, Event.accesses] at ha
          exact S.slotAddr_ne_outAddr _ _ _ _ _ _ _ _ ha.2.1
        have hNoRace' : SimpleDRF (extRingLaunch S repairedExtVariant) (c.history ++ [y]) := by
          refine noRace_append inv.noRace (fun i x q km km' m m' hiLt hi hx hy _ _ => ?_)
          simp [y, Occurrence.access, eStCell, Event.accesses] at hy
          rcases hy with ⟨rfl, rfl, rfl⟩
          have hOk := inv.occClean i x hi _ km m hx
          rcases hOk with ⟨hCtrl, _⟩ | ⟨hReg, _⟩ | ⟨_, _, _, _, _, hEq, _⟩ |
            ⟨_, _, _, hEq, _⟩ | ⟨ch', s', d', r', hr', fld', hEq, hPr⟩ | ⟨_, _, _, _, hEq, _⟩
          · exact absurd (isExtMeta_of_ctrl hCtrl) (S.outAddr_not_meta _ _ _)
          · exact absurd (or_skip2' (or_skip2' (Or.inl hReg))) (S.outAddr_not_meta _ _ _)
          · exact absurd (hEq.symm ▸ isExtMeta_sendHead _ _ _) (S.outAddr_not_meta _ _ _)
          · exact absurd (hEq.symm ▸ isExtMeta_recvChOff _ _ _) (S.outAddr_not_meta _ _ _)
          · obtain ⟨hdEq, hRowEq, _⟩ := S.outAddr_inj hEq
            have hd' : d₀ = d' := Fin.ext hdEq
            subst hd'
            have hDisj := S.rowDisjoint d₀ c₀ ch' s₀ s' (by omega) hr' hRowEq
            rcases hDisj with ⟨rfl, rfl, _⟩
            exact .single ⟨x, y, by rw [List.getElem?_append_left hiLt]; exact hi,
              by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hiLt, Or.inl ⟨rA, hPr, rfl⟩⟩
          · exact absurd hEq (S.slotAddr_ne_outAddr _ _ _ _ _ _ _ _).symm
        refine ⟨{
          sPh := inv.sPh, rPh := upd3 inv.rPh c₀ s₀ d₀ nextPh, slotRound := inv.slotRound, pending := inv.pending
          validS := inv.validS
          validR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
            · simp [upd3_ne _ _ he, inv.validR ch s d]
          pcS := hPcS
          pcR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
              exact inv.pcR ch s d
          pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact hCoup
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_startOff _ _ _))]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_endOff _ _ _))]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_tail _ _ _))]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_head _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              have := inv.memHead ch s d; rw [hR] at this
              rw [upd3_self]; dsimp only [nextPh]; split_ifs <;> exact this
            · rw [upd3_ne _ _ he]; exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_rankPrefix _ _))]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_recvChOff _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; exact inv.memRecvChOff ch s d (by rw [hR]; rfl)
            · rw [upd3_ne _ _ he] at hd; exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq.symm ▸ isExtMeta_sendHead _ _ _))]
            exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f' k' h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (S.slotAddr_ne_outAddr _ _ _ _ _ _ _ _)]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self] at h1; dsimp only [nextPh] at h1
              apply inv.memSlot ch s d f' k' _ h2; rw [hR]; split_ifs at h1 <;> exact h1
            · rw [upd3_ne _ _ he] at h1; exact inv.memSlot ch s d f' k' h1 h2
          memOut := fun ch s d f' k' h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self, hNextOW f'.val f'.isLt] at h1
              by_cases hfEq : f'.val = f
              · have hFEq : f' = fld := Fin.ext hfEq; subst hFEq
                rw [if_pos rfl] at h1
                by_cases hkEq : k' = rnd
                · subst hkEq; exact DistState.cell_putCell _ _ _
                · rw [DistState.cell_putCell_ne _ (fun hq => by
                    obtain ⟨_, hRow, _⟩ := S.outAddr_inj hq; omega)]
                  exact inv.memOut ch s d fld k' (by rw [hR]; simp [ExtRPhase.outWritten, fld]; omega)
              · rw [if_neg hfEq] at h1
                rw [DistState.cell_putCell_ne _ (fun hq => by
                  obtain ⟨_, _, hF⟩ := S.outAddr_inj hq; exact hfEq (congrArg Fin.val hF))]
                exact inv.memOut ch s d f' k' h1
            · rw [upd3_ne _ _ he] at h1
              have hRB := extRPhase_bounds (inv.validR ch s d) f'.val
              rw [DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨hdEq, hRow, _⟩ := S.outAddr_inj hq
                have hd' : d = d₀ := Fin.ext hdEq; subst hd'
                have hDisj := S.rowDisjoint d ch c₀ s s₀ (by have := hRB.2.1; have := hRB.2.2.1; have := hRB.2.2.2; omega) (by omega) hRow
                exact he ⟨hDisj.1, hDisj.2.1, rfl⟩)]
              exact inv.memOut ch s d f' k' h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (hout c₀ s₀ d₀ rnd (by omega) fld)]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl) (fun _ _ _ _ => Nat.le_refl _)
            (fun ch s d f' => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self]; exact hNextSR f'
              · rw [upd3_ne _ _ he])
            (fun p km m ha => by
              simp [Occurrence.access, eStCell, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact or_skip2' (or_skip2' (Or.inl ⟨c₀, s₀, d₀, rnd, by omega, fld, rfl, rfl⟩)))
          tailMilestone := fun ch s d hPos =>
            preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoW ch s d)
              (fun sl fld' km m _ ha _ => hNoSl ch s d sl fld' km m ha) hPos
          headMilestone := fun ch s d hPos => by
            have hHUnch : (upd3 inv.rPh c₀ s₀ d₀ nextPh ch s d).headCount (S.chRouteLen ch s d) S.chunk =
                (inv.rPh ch s d).headCount (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR]; dsimp only [nextPh]; split_ifs <;> rfl
              · rw [upd3_ne _ _ he]
            rw [hHUnch] at hPos ⊢
            exact preserve_headMilestone inv ch s d (fun _ _ => rfl) (hNoHW ch s d)
              (fun sl fld' km m _ ha _ => hNoSl ch s d sl fld' km m ha) hPos
          waitTailHB := fun ch s d hPos => by
            have hTWUnch : (upd3 inv.rPh c₀ s₀ d₀ nextPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk =
                (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR]; dsimp only [nextPh]; split_ifs <;> rfl
              · rw [upd3_ne _ _ he]
            rw [hTWUnch] at hPos ⊢
            exact preserve_waitTailHB inv ch s d (fun _ _ => rfl)
              (fun sl fld' km m _ ha _ => hNoSl ch s d sl fld' km m ha) hPos
          waitHeadHB := fun ch s d hPos =>
            preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
              (fun sl fld' km m _ ha _ => hNoSl ch s d sl fld' km m ha) hPos
          noRace := hNoRace'
        }⟩
  | stHead b w =>
    rw [hR] at hVal hCoup
    dsimp only [ExtRPhase.Valid] at hVal
    cases w
    · simp [hR, extRecvPhaseCursor] at hPC
    · simp [hR, extRecvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hEvents with | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let y := Occurrence.issued rA (eStNat rA (chHeadAddr c₀.val s₀.val d₀.val) eSysRel (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b))
        let nextPh : ExtRPhase :=
          if (b + 1) * S.chunk < S.chRouteLen c₀ s₀ d₀ then .waitTail (b + 1) Bool.false else .done Bool.false
        have hNextVal : nextPh.Valid (decide (0 < s₀.val)) (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields := by
          dsimp only [nextPh]; split_ifs with hL
          · exact hL
          · trivial
        have hNextCur : extRecvPhaseCursor S c₀ s₀ d₀ nextPh =
            some (.ready (if (b + 1) * S.chunk < S.chRouteLen c₀ s₀ d₀ then
              .rWaitTail (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) (b + 1)
              else .done)) := by
          dsimp only [nextPh]; split_ifs <;> rfl
        have hNextH : nextPh.headCount (S.chRouteLen c₀ s₀ d₀) S.chunk = min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) := by
          dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.headCount] <;> omega
        have hNextTW : nextPh.tailWaited (S.chRouteLen c₀ s₀ d₀) S.chunk = min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) := by
          dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.tailWaited] <;> omega
        have hNextSR : ∀ f, nextPh.slotRead (S.chRouteLen c₀ s₀ d₀) S.chunk f = min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) := by
          intro f; dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.slotRead] <;> omega
        have hNextOW : ∀ f, nextPh.outWritten (S.chRouteLen c₀ s₀ d₀) S.chunk f = min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) := by
          intro f; dsimp only [nextPh]; split_ifs with hL <;> simp [ExtRPhase.outWritten] <;> omega
        have hNoW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, y.access (chTailAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m ha; simp [y, Occurrence.access, eStNat, Event.accesses, chHeadAddr, chTailAddr] at ha
        have hNoHW : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) km m, (ch ≠ c₀ ∨ s ≠ s₀ ∨ d ≠ d₀) →
            y.access (chHeadAddr ch.val s.val d.val) km m → km.writes = Bool.false := by
          intro ch s d km m hne ha
          simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          obtain ⟨h1, h2, h3⟩ := chHeadAddr_inj ha.2.1
          rcases hne with h | h | h
          · exact absurd (Fin.ext h1) h
          · exact absurd (Fin.ext h2) h
          · exact absurd (Fin.ext h3) h
        have hNoSl : ∀ (ch : Fin S.numChannels) (s d : Fin S.numRanks) sl fld km m, ¬ y.access (S.slotAddr ch.val s.val d.val sl fld) km m := by
          intro ch s d sl fld km m ha; simp [y, Occurrence.access, eStNat, Event.accesses] at ha
          exact S.slotAddr_not_meta _ _ _ _ _ (ha.2.1 ▸ isExtMeta_head _ _ _)
        refine ⟨{
          sPh := inv.sPh, rPh := upd3 inv.rPh c₀ s₀ d₀ nextPh, slotRound := inv.slotRound, pending := inv.pending
          validS := inv.validS
          validR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simpa using hNextVal
            · simp [upd3_ne _ _ he, inv.validR ch s d]
          pcS := hPcS
          pcR := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; simp [hNextCur]
            · dsimp only; rw [upd3_ne _ _ he, Function.update_of_ne (fun hq => by
                obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact he ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩)]
              exact inv.pcR ch s d
          pcOther := hPcOther
          coupled := fun ch s d => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              refine ⟨fun _ => hCoup.1 rfl, fun _ => hCoup.2.1 rfl, ?_, ?_⟩
              · rw [upd3_self, hNextTW]; exact hCoup.2.2.1
              · rw [upd3_self, hNextH]
                have := hCoup.2.2.2; simp [ExtRPhase.headCount] at this
                have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
            · rw [upd3_ne _ _ he]; exact inv.coupled ch s d
          memStart := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chStartOff, chHeadAddr])]; exact inv.memStart ch s d
          memEnd := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chEndOff, chHeadAddr])]; exact inv.memEnd ch s d
          memTail := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, chHeadAddr])]; exact inv.memTail ch s d
          memHead := fun ch s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              simp [hNextH, ExtRingSchema.chunkEnd, DistState.cell_putCell]
            · rw [upd3_ne _ _ he, DistState.cell_putCell_ne _ (fun hq => by
                obtain ⟨h1, h2, h3⟩ := chHeadAddr_inj hq; exact he ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)]
              exact inv.memHead ch s d
          memRankPrefix := fun s d => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chHeadAddr])]; exact inv.memRankPrefix s d
          memRecvChOff := fun ch s d hd => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chRecvOffsetAddr, chHeadAddr])]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩; exact inv.memRecvChOff ch s d (by rw [hR]; rfl)
            · rw [upd3_ne _ _ he] at hd; exact inv.memRecvChOff ch s d hd
          memSendHead := fun ch s d idx hi hl => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (by simp [chSendHeadAddr, chHeadAddr])]
            exact inv.memSendHead ch s d idx hi hl
          memSlot := fun ch s d f rnd h1 h2 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta _ _ _ _ _ (hq ▸ isExtMeta_head _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self, hNextH] at h1
              exact inv.memSlot ch s d f rnd (by rw [hR]; simp [ExtRPhase.headCount]; have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul] at h1; omega) h2
            · rw [upd3_ne _ _ he] at h1; exact inv.memSlot ch s d f rnd h1 h2
          memOut := fun ch s d f rnd h1 => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => S.outAddr_not_meta _ _ _ (hq ▸ isExtMeta_head _ _ _))]
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              rw [upd3_self, hNextOW f.val] at h1
              exact inv.memOut ch s d f rnd (by rw [hR]; exact h1)
            · rw [upd3_ne _ _ he] at h1; exact inv.memOut ch s d f rnd h1
          memFrame := fun p hnm hsl hout => by
            dsimp only [extRingLaunch, canonicalCellWrites]
            rw [DistState.cell_putCell_ne _ (fun hq => hnm (by rw [hq]; exact isExtMeta_head _ _ _))]
            exact inv.memFrame p hnm hsl hout
          occClean := extOccClean_append inv (fun _ _ => rfl) (fun _ _ _ _ => Nat.le_refl _)
            (fun ch s d f => by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR, hNextSR f]; exact Nat.le_refl _
              · rw [upd3_ne _ _ he])
            (fun p km m ha => by
              simp [Occurrence.access, eStNat, Event.accesses] at ha
              rcases ha with ⟨rfl, rfl, rfl⟩
              exact Or.inl ⟨Or.inr (Or.inr (Or.inr rfl)), .release, rfl⟩)
          tailMilestone := fun ch s d hPos =>
            preserve_tailMilestone inv ch s d (fun _ _ => rfl) (hNoW ch s d)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          headMilestone := fun ch s d hPos => by
            by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
            · rcases he with ⟨rfl, rfl, rfl⟩
              refine ⟨c.history.length, by simp,
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [Occurrence.event?, eStNat],
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [Occurrence.program?],
                fun j _ hgt hjLt => by simp at hjLt; omega,
                fun i z sl fld km m hiLt hi _ hacc _ => by
                  by_cases hOld : i < c.history.length
                  · exact hOld
                  · simp at hiLt; have rflI : i = c.history.length := by omega
                    subst rflI; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp at hi; subst hi; exact absurd hacc (hNoSl ch s d sl fld km m)⟩
            · rw [upd3_ne _ _ he] at hPos ⊢
              exact preserve_headMilestone inv ch s d (fun _ _ => rfl)
                (fun km m => hNoHW ch s d km m (by by_contra h'; push Not at h'; exact he h'))
                (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitTailHB := fun ch s d hPos => by
            have hTWUnch : (upd3 inv.rPh c₀ s₀ d₀ nextPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk =
                (inv.rPh ch s d).tailWaited (S.chRouteLen ch s d) S.chunk := by
              by_cases he : ch = c₀ ∧ s = s₀ ∧ d = d₀
              · rcases he with ⟨rfl, rfl, rfl⟩; rw [upd3_self, hR, hNextTW]; rfl
              · rw [upd3_ne _ _ he]
            rw [hTWUnch] at hPos ⊢
            exact preserve_waitTailHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          waitHeadHB := fun ch s d hPos =>
            preserve_waitHeadHB inv ch s d (fun _ _ => rfl)
              (fun sl fld km m _ ha _ => hNoSl ch s d sl fld km m ha) hPos
          noRace := noRace_append_sysCtrl inv (Or.inr (Or.inr (Or.inr rfl)))
        }⟩

private theorem extInv_step {S : ExtRingSchema} {σ₀ : DistState} {c c' : Config ExtPC} {ch : Choice}
    (inv : ExtInv S σ₀ c) (hs : step (extRingLaunch S repairedExtVariant) c ch c') :
    Nonempty (ExtInv S σ₀ c') := by
  cases hs with
  | @segment a pc seg mem atPC hCode _ _ hRun =>
    subst hCode
    exact extInv_step_segment inv atPC hRun
  | @fire a h t k final values atPC owned events =>
    rcases extClassifyAgent inv atPC with ⟨c₀, s₀, d₀, rfl⟩ | ⟨c₀, s₀, d₀, rfl⟩
    · exact extInv_step_sender_fire inv c₀ s₀ d₀ atPC events
    · exact extInv_step_recv_fire inv c₀ s₀ d₀ atPC events
  | @deliver pre post o _ _ hEq =>
    rw [inv.pending] at hEq; cases pre <;> cases hEq

private theorem extInv_run {S : ExtRingSchema} {σ₀ : DistState} (hInit : ExtRingInit S σ₀)
    {sched : Schedule} {f : Config ExtPC}
    (hRun : Run (extRingLaunch S repairedExtVariant)
      ((extRingLaunch S repairedExtVariant).initial σ₀) sched f) :
    Nonempty (ExtInv S σ₀ f) := by
  have hGo : ∀ {u w : Config ExtPC} {cs : Schedule},
      Run (extRingLaunch S repairedExtVariant) u cs w →
      Nonempty (ExtInv S σ₀ u) → Nonempty (ExtInv S σ₀ w) := by
    intro u w cs hr
    induction hr with
    | nil => exact id
    | cons st _ ih => intro ⟨hu⟩; exact ih (extInv_step hu st)
  exact hGo hRun (extInv_init S σ₀ hInit)

/-- **Unconditional `DRF` for `extRingLaunch S repairedExtVariant`.** -/
theorem extRingLaunch_drf (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀) :
    DRF (extRingLaunch S repairedExtVariant) σ₀ := by
  intro sched f hRun
  obtain ⟨inv⟩ := extInv_run hInit hRun
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hi, hj, hx, hy, hwr, hna, hnhb⟩
  exact hnhb (simpleHB_to_hb (inv.noRace i j x y p k k' m m' hij hi hj hx hy hwr hna))

-- Step-construction helpers for `¬ Fault` and `CanCompleteFromEveryPrefix`
private theorem ext_not_inFlight_of_noInit {c : Config ExtPC}
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight c.trace q := by
  rintro ⟨tr, hPos, _⟩
  unfold Transfer.pending at hPos
  have hPos' : 0 < c.trace.countP (fun x => decide (x.2 = .initiate tr)) := by omega
  rw [List.countP_pos_iff] at hPos'
  obtain ⟨⟨a, ev⟩, hMem, hEq⟩ := hPos'
  simp only [decide_eq_true_eq] at hEq
  subst hEq
  unfold Machine.trace at hMem
  rw [List.mem_filterMap] at hMem
  obtain ⟨x, hx, hEv⟩ := hMem
  exact hNoInit x hx a tr hEv

private theorem ext_step_segment {S : ExtRingSchema} {v : ExtVariant} {c : Config ExtPC}
    {a : Agent} {pc : ExtPC} (hAt : c.pc a = some (.ready pc)) :
    step (extRingLaunch S v) c (.agent a)
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((extRingLaunch S v).program a).next pc c.mem).cursor } :=
  .segment hAt rfl rfl (fun _ hp => by simp [extRingLaunch, extRingProgram] at hp) rfl

private theorem ext_step_fire_store {S : ExtRingSchema} {v : ExtVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config ExtPC} {a : Agent} {p : Addr} {m : Mode} {val : MemCell}
    {k : List (Option MemCell) → ExtPC}
    (hAt : c.pc a = some (.waiting (eStCell a p m val) [] k))
    (hGlob : ∃ r, p.space = .global r)
    (hNoInit : ∀ x ∈ c.history, ∀ b tr, x.event? ≠ some (b, .initiate tr)) :
    step (extRingLaunch S v) c (.agent a)
      { mem := c.mem.putCell p val
        history := c.history ++ [.issued a (eStCell a p m val)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [none]))) } := by
  refine .fire hAt (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a) ?_
  refine .cons ?_ ?_ ?_ (.store a p m val) (.nil _)
  · intro _ q _ hq
    simp [eStCell, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    obtain ⟨r, hr⟩ := hGlob
    simp [AccessibleAt, extRingLaunch, hSymm, hr, Accessible]
  · intro _ q _ hq
    simp [eStCell, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    exact ext_not_inFlight_of_noInit hNoInit q
  · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, he, _⟩ | ⟨⟨_, _, he⟩, _⟩) <;> simp [eStCell] at he

private theorem ext_step_fire_load {S : ExtRingSchema} {v : ExtVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config ExtPC} {a : Agent} {p : Addr} {m : Mode}
    {k : List (Option MemCell) → ExtPC}
    (hAt : c.pc a = some (.waiting (eLdCell a p m) [] k))
    (hGlob : ∃ r, p.space = .global r)
    (hNoInit : ∀ x ∈ c.history, ∀ b tr, x.event? ≠ some (b, .initiate tr)) :
    step (extRingLaunch S v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a (eLdCell a p m)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) } := by
  refine .fire hAt (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a) ?_
  refine .cons ?_ ?_ ?_ (.load a p m) (.nil _)
  · intro _ q _ hq
    simp [eLdCell, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    obtain ⟨r, hr⟩ := hGlob
    simp [AccessibleAt, extRingLaunch, hSymm, hr, Accessible]
  · intro _ q _ hq
    simp [eLdCell, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    exact ext_not_inFlight_of_noInit hNoInit q
  · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, he, _⟩ | ⟨⟨_, _, he⟩, _⟩) <;> simp [eLdCell] at he

private theorem ext_step_fire_wait {S : ExtRingSchema} {v : ExtVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config ExtPC} {a : Agent} {p : Addr} {cmp : Cmp} {n : Nat} {m : Mode}
    {k : List (Option MemCell) → ExtPC} {old : Nat}
    (hAt : c.pc a = some (.waiting ⟨a, .wait (.word p) cmp n m, .noValue⟩ [] k))
    (hGlob : ∃ r, p.space = .global r)
    (hCell : c.mem.cell p = .of .nat old)
    (hHolds : cmp.holds old n)
    (hNoInit : ∀ x ∈ c.history, ∀ b tr, x.event? ≠ some (b, .initiate tr)) :
    step (extRingLaunch S v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a ⟨a, .wait (.word p) cmp n m, .noValue⟩]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (.of .nat old)]))) } := by
  refine .fire hAt (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a) ?_
  refine .cons ?_ ?_ ?_ (.wait a (.word p) cmp n m old (by simp [Machine.count?, hCell]) hHolds) (.nil _)
  · intro _ q _ hq
    simp [Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    obtain ⟨r, hr⟩ := hGlob
    simp [AccessibleAt, extRingLaunch, hSymm, hr, Accessible]
  · intro _ q _ hq
    simp [Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    exact ext_not_inFlight_of_noInit hNoInit q
  · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, he, _⟩ | ⟨⟨_, _, he⟩, _⟩) <;> simp at he

private theorem ext_blocked_wait {S : ExtRingSchema} {v : ExtVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config ExtPC} {a : Agent} {p : Addr} {cmp : Cmp} {n : Nat} {m : Mode} {old : Nat}
    (hGlob : ∃ r, p.space = .global r) (hCell : c.mem.cell p = .of .nat old) (hNot : ¬ cmp.holds old n)
    (hNoInit : ∀ x ∈ c.history, ∀ b tr, x.event? ≠ some (b, .initiate tr)) :
    BlockedGroup (extRingLaunch S v) a c.toMachine [⟨a, .wait (.word p) cmp n m, .noValue⟩] := by
  refine ⟨[], ⟨a, .wait (.word p) cmp n m, .noValue⟩, [], c.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
  · intro _ q _ hq
    simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
    obtain ⟨r, hr⟩ := hGlob
    simp [AccessibleAt, extRingLaunch, hSymm, hr, Accessible]
  · intro _ q _ hq
    simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
    exact ext_not_inFlight_of_noInit hNoInit q
  · exact Or.inr ⟨.word p, cmp, n, m, old, rfl, rfl, by simp [Machine.count?, hCell], hNot⟩

private theorem ext_noInit_of_run {S : ExtRingSchema} {v : ExtVariant} {σ₀ : DistState}
    {sched : Schedule} {f : Config ExtPC}
    (hRun : Run (extRingLaunch S v) ((extRingLaunch S v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ b tr, x.event? ≠ some (b, .initiate tr) := by
  have hGo : ∀ {u w : Config ExtPC} {cs : Schedule},
      Run (extRingLaunch S v) u cs w →
      (u.pending = [] ∧ (∀ a h t k, u.pc a = some (.waiting h t k) → t = [] ∧ ∀ tr, h.event ≠ .initiate tr) ∧
        (∀ x ∈ u.history, ∀ b tr, x.event? ≠ some (b, .initiate tr))) →
      (w.pending = [] ∧ (∀ a h t k, w.pc a = some (.waiting h t k) → t = [] ∧ ∀ tr, h.event ≠ .initiate tr) ∧
        (∀ x ∈ w.history, ∀ b tr, x.event? ≠ some (b, .initiate tr))) := by
    intro u w cs hr hu
    induction hr with
    | nil => exact hu
    | cons st _ ih =>
      apply ih
      rcases hu with ⟨hP, hW, hH⟩
      cases st with
      | @segment a pc seg mem atPC =>
        refine ⟨hP, ?_, ?_⟩
        · intro b h t k hp
          dsimp only at hp
          by_cases hb : b = a
          · subst hb; simp only [Function.update_self, extRingLaunch] at hp
            cases hn : (extRingProgram S v b).next pc _ with
            | finish => rw [hn] at hp; simp [Next.cursor] at hp
            | emitGroup h' t' k' =>
              rw [hn] at hp; simp [Next.cursor] at hp
              rcases hp with ⟨rfl, rfl, _⟩
              obtain ⟨ht, -, -, -, -, hni⟩ := extRingProgram_singleton S v b pc _ h' t' k' hn
              exact ⟨ht, fun tr htr => hni ⟨tr, htr⟩⟩
          · rw [Function.update_of_ne hb] at hp; exact hW b h t k hp
        · intro x hx b tr he
          rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl; exact hH x hx b tr he; cases he
      | @fire a h t k final values atPC owned events =>
        obtain ⟨rfl, hni⟩ := hW a h t k atPC
        cases events with | cons _ _ _ f1 frest =>
          cases frest
          refine ⟨by cases f1 with | initiate _ tr _ => exact absurd rfl (hni tr) | _ => exact hP, ?_, ?_⟩
          · intro b h' t' k' hp
            dsimp only at hp
            by_cases hb : b = a
            · subst hb; simp at hp
            · rw [Function.update_of_ne hb] at hp; exact hW b h' t' k' hp
          · intro x hx b tr he
            rw [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl; exact hH x hx b tr he
            simp [Occurrence.event?] at he; exact hni tr he.2
      | @deliver pre post o _ _ hEq => rw [hP] at hEq; cases pre <;> cases hEq
  refine (hGo hRun ⟨rfl, ?_, fun _ hx => by cases hx⟩).2.2
  intro a h t k hp
  simp only [Launch.initial, extRingLaunch] at hp
  match a with
  | .group ⟨r, [bx]⟩ g => dsimp only at hp; split_ifs at hp <;> simp at hp
  | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ | .rank _ | .cta _ | .thread _ _ _ => simp at hp

/-- **Unconditional `¬ Fault` for `extRingLaunch S repairedExtVariant`.** -/
theorem extRingLaunch_noFault (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀) :
    ∀ sched f,
      Run (extRingLaunch S repairedExtVariant)
        ((extRingLaunch S repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (extRingLaunch S repairedExtVariant) f := by
  intro sched f hRun hFault
  obtain ⟨inv⟩ := extInv_run hInit hRun
  have hNI := ext_noInit_of_run hRun
  rcases hFault with ⟨a, cur, hAt, hNoStep, hNotBlk⟩ | ⟨o, ho, _⟩
  · cases cur with
    | ready pc => exact hNoStep ⟨_, ext_step_segment hAt⟩
    | waiting h t k =>
      rcases extClassifyAgent inv hAt with ⟨c₀, s₀, d₀, rfl⟩ | ⟨c₀, s₀, d₀, rfl⟩
      · have hPC : extSenderPhaseCursor S c₀ s₀ d₀ (inv.sPh c₀ s₀ d₀) = some (.waiting h t k) := by
          rw [← inv.pcS c₀ s₀ d₀]; exact hAt
        have hVal := inv.validS c₀ s₀ d₀
        cases hS : inv.sPh c₀ s₀ d₀ with
        | done w => cases w <;> simp [hS, extSenderPhaseCursor] at hPC
        | startOff w =>
          cases w; · simp [hS, extSenderPhaseCursor] at hPC
          · simp [hS, extSenderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
        | endOff w =>
          cases w; · simp [hS, extSenderPhaseCursor] at hPC
          · simp [hS, extSenderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
        | sendHead idx w =>
          rw [hS] at hVal; dsimp only [ExtSPhase.Valid] at hVal; cases w; · simp [hS, extSenderPhaseCursor] at hPC
          · simp [hS, extSenderPhaseCursor, hVal] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨s₀.val, rfl⟩ hNI⟩
        | waitHead b w =>
          cases w; · simp [hS, extSenderPhaseCursor] at hPC
          · simp [hS, extSenderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            by_cases hh : Cmp.ge.holds ((inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk) ((b + 1) * S.chunk - S.ringCap)
            · exact hNoStep ⟨_, ext_step_fire_wait rfl hAt ⟨d₀.val, rfl⟩ (inv.memHead c₀ s₀ d₀) hh hNI⟩
            · exact hNotBlk ⟨fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl _,
                ext_blocked_wait rfl ⟨d₀.val, rfl⟩ (inv.memHead c₀ s₀ d₀) hh hNI⟩
        | writeField b rnd f w =>
          rw [hS] at hVal; cases w; · simp [hS, extSenderPhaseCursor] at hPC
          · simp [hS, extSenderPhaseCursor, hVal.2.2] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, S.slotAddr_space _ _ _ _ _⟩ hNI⟩
        | writeTail b w =>
          cases w; · simp [hS, extSenderPhaseCursor] at hPC
          · simp [hS, extSenderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
      · have hPC : extRecvPhaseCursor S c₀ s₀ d₀ (inv.rPh c₀ s₀ d₀) = some (.waiting h t k) := by
          rw [← inv.pcR c₀ s₀ d₀]; exact hAt
        have hVal := inv.validR c₀ s₀ d₀
        cases hR : inv.rPh c₀ s₀ d₀ with
        | done w => cases w <;> simp [hR, extRecvPhaseCursor] at hPC
        | ldRankPrefix w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_load rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
        | waitStart w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            by_cases hh : Cmp.ne.holds (if (inv.sPh c₀ s₀ d₀).startDone then encodeOffset (S.chStartVal c₀ s₀ d₀) else 0) 0
            · exact hNoStep ⟨_, ext_step_fire_wait rfl hAt ⟨d₀.val, rfl⟩ (inv.memStart c₀ s₀ d₀) hh hNI⟩
            · exact hNotBlk ⟨fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl _,
                ext_blocked_wait rfl ⟨d₀.val, rfl⟩ (inv.memStart c₀ s₀ d₀) hh hNI⟩
        | ldStart w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_load rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
        | stRecvChOff w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
        | waitEnd w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            by_cases hh : Cmp.ne.holds (if (inv.sPh c₀ s₀ d₀).endDone then encodeOffset (S.chEndVal c₀ s₀ d₀) else 0) 0
            · exact hNoStep ⟨_, ext_step_fire_wait rfl hAt ⟨d₀.val, rfl⟩ (inv.memEnd c₀ s₀ d₀) hh hNI⟩
            · exact hNotBlk ⟨fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl _,
                ext_blocked_wait rfl ⟨d₀.val, rfl⟩ (inv.memEnd c₀ s₀ d₀) hh hNI⟩
        | ldEnd w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_load rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
        | waitTail b w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            by_cases hh : Cmp.ge.holds ((inv.sPh c₀ s₀ d₀).tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk) (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b)
            · exact hNoStep ⟨_, ext_step_fire_wait rfl hAt ⟨d₀.val, rfl⟩ (inv.memTail c₀ s₀ d₀) hh hNI⟩
            · exact hNotBlk ⟨fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl _,
                ext_blocked_wait rfl ⟨d₀.val, rfl⟩ (inv.memTail c₀ s₀ d₀) hh hNI⟩
        | ldField b rnd f w =>
          rw [hR] at hVal; cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor, hVal.2.2] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_load rfl hAt ⟨d₀.val, S.slotAddr_space _ _ _ _ _⟩ hNI⟩
        | stOut b rnd f w =>
          rw [hR] at hVal; cases w; · simp [hR, extRecvPhaseCursor, hVal.2.2] at hPC
          · simp [hR, extRecvPhaseCursor, hVal.2.2] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, S.outAddr_space _ _ _⟩ hNI⟩
        | stHead b w =>
          cases w; · simp [hR, extRecvPhaseCursor] at hPC
          · simp [hR, extRecvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, ext_step_fire_store rfl hAt ⟨d₀.val, rfl⟩ hNI⟩
  · rw [inv.pending] at ho; cases ho

/-! ### Progress Measure, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` -/

private def extSPhaseRem (sliceLen len chunk numFields : Nat) : ExtSPhase → Nat
  | .startOff Bool.false => 2 * sliceLen + len * (2 * numFields + 4) + 5
  | .startOff Bool.true => 2 * sliceLen + len * (2 * numFields + 4) + 4
  | .endOff Bool.false => 2 * sliceLen + len * (2 * numFields + 4) + 3
  | .endOff Bool.true => 2 * sliceLen + len * (2 * numFields + 4) + 2
  | .sendHead idx Bool.false => 2 * (sliceLen - idx) + len * (2 * numFields + 4) + 1
  | .sendHead idx Bool.true => 2 * (sliceLen - idx) + len * (2 * numFields + 4)
  | .waitHead b Bool.false => (len - b * chunk) * (2 * numFields + 4) + 1
  | .waitHead b Bool.true => (len - b * chunk) * (2 * numFields + 4)
  | .writeField _ k f Bool.false => (len - k) * (2 * numFields + 4) - (2 * f + 1)
  | .writeField _ k f Bool.true => (len - k) * (2 * numFields + 4) - (2 * f + 2)
  | .writeTail b Bool.false => (len - min ((b + 1) * chunk) len) * (2 * numFields + 4) + 3
  | .writeTail b Bool.true => (len - min ((b + 1) * chunk) len) * (2 * numFields + 4) + 2
  | .done Bool.false => 1
  | .done Bool.true => 0

private def extRPhaseRem (len chunk numFields : Nat) : ExtRPhase → Nat
  | .ldRankPrefix Bool.false => len * (4 * numFields + 4) + 13
  | .ldRankPrefix Bool.true => len * (4 * numFields + 4) + 12
  | .waitStart Bool.false => len * (4 * numFields + 4) + 11
  | .waitStart Bool.true => len * (4 * numFields + 4) + 10
  | .ldStart Bool.false => len * (4 * numFields + 4) + 9
  | .ldStart Bool.true => len * (4 * numFields + 4) + 8
  | .stRecvChOff Bool.false => len * (4 * numFields + 4) + 7
  | .stRecvChOff Bool.true => len * (4 * numFields + 4) + 6
  | .waitEnd Bool.false => len * (4 * numFields + 4) + 5
  | .waitEnd Bool.true => len * (4 * numFields + 4) + 4
  | .ldEnd Bool.false => len * (4 * numFields + 4) + 3
  | .ldEnd Bool.true => len * (4 * numFields + 4) + 2
  | .waitTail b Bool.false => (len - b * chunk) * (4 * numFields + 4) + 1
  | .waitTail b Bool.true => (len - b * chunk) * (4 * numFields + 4)
  | .ldField _ k f Bool.false => (len - k) * (4 * numFields + 4) - (4 * f + 1)
  | .ldField _ k f Bool.true => (len - k) * (4 * numFields + 4) - (4 * f + 2)
  | .stOut _ k f Bool.false => (len - k) * (4 * numFields + 4) - (4 * f + 3)
  | .stOut _ k f Bool.true => (len - k) * (4 * numFields + 4) - (4 * f + 4)
  | .stHead b Bool.false => (len - min ((b + 1) * chunk) len) * (4 * numFields + 4) + 3
  | .stHead b Bool.true => (len - min ((b + 1) * chunk) len) * (4 * numFields + 4) + 2
  | .done Bool.false => 1
  | .done Bool.true => 0

private def extRouteWork {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) (ch : Fin S.numChannels) (s d : Fin S.numRanks) : Nat :=
  extSPhaseRem (S.chSliceTokens ch).length (S.chRouteLen ch s d) S.chunk S.numFields (inv.sPh ch s d) +
  extRPhaseRem (S.chRouteLen ch s d) S.chunk S.numFields (inv.rPh ch s d)

private def extRemWork {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) : Nat :=
  ∑ ch : Fin S.numChannels, ∑ s : Fin S.numRanks, ∑ d : Fin S.numRanks, extRouteWork inv ch s d

private theorem extSPhaseRem_eq_zero {sliceLen len chunk ringCap numFields : Nat} {ph : ExtSPhase}
    (hv : ph.Valid sliceLen len chunk ringCap numFields)
    (h0 : extSPhaseRem sliceLen len chunk numFields ph = 0) : ph = .done Bool.true := by
  cases ph with
  | done fin =>
    cases fin
    · simp [extSPhaseRem] at h0
    · rfl
  | startOff w | endOff w | writeTail _ w =>
    cases w <;> simp [extSPhaseRem] at h0
  | sendHead idx w =>
    dsimp only [ExtSPhase.Valid] at hv
    cases w
    · simp [extSPhaseRem] at h0
    · simp [extSPhaseRem] at h0; omega
  | waitHead b w =>
    rcases hv with ⟨hb, _⟩
    have hPos : 1 ≤ len - b * chunk := by omega
    have hMul : 2 * numFields + 4 ≤ (len - b * chunk) * (2 * numFields + 4) := by
      calc 2 * numFields + 4 = 1 * (2 * numFields + 4) := (Nat.one_mul _).symm
        _ ≤ (len - b * chunk) * (2 * numFields + 4) := Nat.mul_le_mul_right _ hPos
    cases w
    · simp [extSPhaseRem] at h0
    · simp [extSPhaseRem] at h0; omega
  | writeField b k f w =>
    rcases hv with ⟨_, hk, hf⟩
    have hPos : 1 ≤ len - k := by omega
    have hMul : 2 * numFields + 4 ≤ (len - k) * (2 * numFields + 4) := by
      calc 2 * numFields + 4 = 1 * (2 * numFields + 4) := (Nat.one_mul _).symm
        _ ≤ (len - k) * (2 * numFields + 4) := Nat.mul_le_mul_right _ hPos
    cases w <;> (simp [extSPhaseRem] at h0; omega)

private theorem extRPhaseRem_eq_zero {hasPrev : Bool} {len chunk numFields : Nat} {ph : ExtRPhase}
    (hv : ph.Valid hasPrev len chunk numFields)
    (h0 : extRPhaseRem len chunk numFields ph = 0) : ph = .done Bool.true := by
  cases ph with
  | done fin =>
    cases fin
    · simp [extRPhaseRem] at h0
    · rfl
  | ldRankPrefix w | waitStart w | ldStart w | stRecvChOff w | waitEnd w | ldEnd w | stHead _ w =>
    cases w <;> simp [extRPhaseRem] at h0
  | waitTail b w =>
    dsimp only [ExtRPhase.Valid] at hv
    have hPos : 1 ≤ len - b * chunk := by omega
    have hMul : 4 * numFields + 4 ≤ (len - b * chunk) * (4 * numFields + 4) := by
      calc 4 * numFields + 4 = 1 * (4 * numFields + 4) := (Nat.one_mul _).symm
        _ ≤ (len - b * chunk) * (4 * numFields + 4) := Nat.mul_le_mul_right _ hPos
    cases w
    · simp [extRPhaseRem] at h0
    · simp [extRPhaseRem] at h0; omega
  | ldField b k f w | stOut b k f w =>
    rcases hv with ⟨_, hk, hf⟩
    have hPos : 1 ≤ len - k := by omega
    have hMul : 4 * numFields + 4 ≤ (len - k) * (4 * numFields + 4) := by
      calc 4 * numFields + 4 = 1 * (4 * numFields + 4) := (Nat.one_mul _).symm
        _ ≤ (len - k) * (4 * numFields + 4) := Nat.mul_le_mul_right _ hPos
    cases w <;> (simp [extRPhaseRem] at h0; omega)

private theorem extChunkEnd_inj (S : ExtRingSchema) {len b₁ b₂ : Nat}
    (h1 : b₁ * S.chunk < len) (h2 : b₂ * S.chunk < len)
    (hEq : S.chunkEnd len b₁ = S.chunkEnd len b₂) : b₁ = b₂ := by
  have hPos := S.hChunkPos
  unfold ExtRingSchema.chunkEnd at hEq
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have hle : (b₁ + 1) * S.chunk ≤ b₂ * S.chunk := Nat.mul_le_mul_right _ hlt
    have hlt2 : (b₁ + 1) * S.chunk < (b₂ + 1) * S.chunk := by rw [Nat.add_mul b₂ 1, Nat.one_mul]; omega
    omega
  · have hle : (b₂ + 1) * S.chunk ≤ b₁ * S.chunk := Nat.mul_le_mul_right _ hgt
    have hlt1 : (b₂ + 1) * S.chunk < (b₁ + 1) * S.chunk := by rw [Nat.add_mul b₁ 1, Nat.one_mul]; omega
    omega

private def extSenderCursorTag : Option (Cursor ExtPC) → Nat
  | none => 0
  | some (.ready .sStartOff) => 1
  | some (.ready .sEndOff) => 2
  | some (.ready (.sSendHead _)) => 3
  | some (.ready (.sWaitHead _)) => 4
  | some (.ready (.sWriteField _ _ _)) => 5
  | some (.ready (.sTail _)) => 6
  | some (.ready .done) => 7
  | some (.waiting e _ _) =>
    match e.event with
    | .access .store p _ =>
      if p.region = "channel_start_offset" then 8
      else if p.region = "channel_end_offset" then 9
      else if p.region = "send_head" then 10
      else if p.region = "channel_tail_idx" then 13
      else 12
    | .wait _ _ _ _ => 11
    | _ => 99
  | _ => 99

private def extSenderPhaseTag : ExtSPhase → Nat
  | .done Bool.true => 0
  | .startOff Bool.false => 1
  | .endOff Bool.false => 2
  | .sendHead _ Bool.false => 3
  | .waitHead _ Bool.false => 4
  | .writeField _ _ _ Bool.false => 5
  | .writeTail _ Bool.false => 6
  | .done Bool.false => 7
  | .startOff Bool.true => 8
  | .endOff Bool.true => 9
  | .sendHead _ Bool.true => 10
  | .waitHead _ Bool.true => 11
  | .writeField _ _ _ Bool.true => 12
  | .writeTail _ Bool.true => 13

private theorem extSenderCursorTag_eq (S : ExtRingSchema) (ch : Fin S.numChannels)
    (s d : Fin S.numRanks) (p : ExtSPhase)
    (hv : p.Valid (S.chSliceTokens ch).length (S.chRouteLen ch s d) S.chunk S.ringCap S.numFields) :
    extSenderCursorTag (extSenderPhaseCursor S ch s d p) = extSenderPhaseTag p := by
  cases p with
  | startOff w | endOff w | waitHead _ w | writeTail _ w | done w =>
    cases w <;> rfl
  | sendHead idx w =>
    dsimp only [ExtSPhase.Valid] at hv
    cases w
    · rfl
    · simp [extSenderPhaseCursor, hv, extSenderCursorTag, extSenderPhaseTag, eStInt, chSendHeadAddr]
  | writeField b k f w =>
    rcases hv with ⟨_, _, hf⟩
    cases w
    · rfl
    · simp only [extSenderPhaseCursor, hf, dite_true, extSenderCursorTag, extSenderPhaseTag, eStCell]
      have hnm := S.slotAddr_not_meta ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩
      have h1 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "channel_start_offset" := fun h => hnm (Or.inl h)
      have h2 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "channel_end_offset" := fun h => hnm (Or.inr (Or.inl h))
      have h3 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "send_head" := fun h => hnm (or_skip2' (or_skip2' (Or.inr (Or.inr h))))
      have h4 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "channel_tail_idx" := fun h => hnm (Or.inr (Or.inr (Or.inl h)))
      simp [h1, h2, h3, h4]

private theorem extSenderPhaseCursor_inj {S : ExtRingSchema} {ch : Fin S.numChannels}
    {s d : Fin S.numRanks} {p₁ p₂ : ExtSPhase}
    (hv₁ : p₁.Valid (S.chSliceTokens ch).length (S.chRouteLen ch s d) S.chunk S.ringCap S.numFields)
    (hv₂ : p₂.Valid (S.chSliceTokens ch).length (S.chRouteLen ch s d) S.chunk S.ringCap S.numFields)
    (hEq : extSenderPhaseCursor S ch s d p₁ = extSenderPhaseCursor S ch s d p₂) : p₁ = p₂ := by
  have hTag : extSenderPhaseTag p₁ = extSenderPhaseTag p₂ := by
    rw [← extSenderCursorTag_eq S ch s d p₁ hv₁, ← extSenderCursorTag_eq S ch s d p₂ hv₂, hEq]
  cases p₁ with
  | startOff w₁ => cases w₁ <;> (cases p₂ with | startOff w₂ => cases w₂ <;> (first | rfl | simp [extSenderPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag)
  | endOff w₁ => cases w₁ <;> (cases p₂ with | endOff w₂ => cases w₂ <;> (first | rfl | simp [extSenderPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag)
  | done w₁ => cases w₁ <;> (cases p₂ with | done w₂ => cases w₂ <;> (first | rfl | simp [extSenderPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag)
  | sendHead i₁ w₁ =>
    cases p₂ with
    | sendHead i₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extSenderPhaseCursor] at hEq; subst hEq; rfl
      · simp [extSenderPhaseTag] at hTag
      · simp [extSenderPhaseTag] at hTag
      · dsimp only [ExtSPhase.Valid] at hv₁ hv₂
        simp [extSenderPhaseCursor, hv₁, hv₂, eStInt] at hEq
        obtain ⟨_, hTok, _⟩ := chSendHeadAddr_inj hEq.1.1
        have hI := (List.Nodup.getElem_inj_iff (S.chSlice_nodup ch)).mp (Fin.ext hTok)
        subst hI; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag
  | waitHead b₁ w₁ =>
    cases p₂ with
    | waitHead b₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extSenderPhaseCursor] at hEq; subst hEq; rfl
      · simp [extSenderPhaseTag] at hTag
      · simp [extSenderPhaseTag] at hTag
      · simp [extSenderPhaseCursor] at hEq
        have hK := congrFun hEq.2 []
        by_cases hF : 0 < S.numFields
        · simp [hF] at hK; rcases hK with ⟨rfl, _⟩; rfl
        · simp [hF] at hK; subst hK; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag
  | writeField b₁ k₁ f₁ w₁ =>
    cases p₂ with
    | writeField b₂ k₂ f₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extSenderPhaseCursor] at hEq; rcases hEq with ⟨rfl, rfl, rfl⟩; rfl
      · simp [extSenderPhaseTag] at hTag
      · simp [extSenderPhaseTag] at hTag
      · rcases hv₁ with ⟨hb1, hk1, hf1⟩; rcases hv₂ with ⟨hb2, hk2, hf2⟩
        simp only [extSenderPhaseCursor, hf1, hf2, dite_true, Option.some.injEq, Cursor.waiting.injEq] at hEq
        have hK := congrFun hEq.2.2 []
        dsimp only [ExtRingSchema.chunkEnd] at hK
        by_cases h1 : f₁ + 1 < S.numFields <;> by_cases h2 : f₂ + 1 < S.numFields
        · simp only [h1, h2, ↓reduceIte] at hK
          injection hK with hbE hkE hfE
          have hFEq : f₁ = f₂ := by omega
          subst hbE; subst hkE; subst hFEq; rfl
        · simp only [h1, h2, ↓reduceIte] at hK
          by_cases hk2' : k₂ + 1 < min ((b₂ + 1) * S.chunk) (S.chRouteLen ch s d)
          · rw [if_pos hk2'] at hK; injection hK with _ _ hfE; omega
          · rw [if_neg hk2'] at hK; cases hK
        · simp only [h1, h2, ↓reduceIte] at hK
          by_cases hk1' : k₁ + 1 < min ((b₁ + 1) * S.chunk) (S.chRouteLen ch s d)
          · rw [if_pos hk1'] at hK; injection hK with _ _ hfE; omega
          · rw [if_neg hk1'] at hK; cases hK
        · simp only [h1, h2, ↓reduceIte] at hK
          have hFEq : f₁ = f₂ := by omega
          by_cases hk1' : k₁ + 1 < min ((b₁ + 1) * S.chunk) (S.chRouteLen ch s d) <;>
            by_cases hk2' : k₂ + 1 < min ((b₂ + 1) * S.chunk) (S.chRouteLen ch s d)
          · simp only [hk1', hk2', ↓reduceIte] at hK
            injection hK with hbE hkE
            have hKEq : k₁ = k₂ := by omega
            subst hbE; subst hKEq; subst hFEq; rfl
          · simp only [hk1', hk2', ↓reduceIte] at hK; cases hK
          · simp only [hk1', hk2', ↓reduceIte] at hK; cases hK
          · simp only [hk1', hk2', ↓reduceIte] at hK
            injection hK with hbE; subst hbE
            have hKEq : k₁ = k₂ := by omega
            subst hKEq; subst hFEq; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag
  | writeTail b₁ w₁ =>
    cases p₂ with
    | writeTail b₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extSenderPhaseCursor] at hEq; subst hEq; rfl
      · simp [extSenderPhaseTag] at hTag
      · simp [extSenderPhaseTag] at hTag
      · dsimp only [ExtSPhase.Valid] at hv₁ hv₂
        simp [extSenderPhaseCursor, eStNat] at hEq
        have hCE : S.chunkEnd (S.chRouteLen ch s d) b₁ = S.chunkEnd (S.chRouteLen ch s d) b₂ := by
          have hR := congrArg (fun m => readNatD' (some m)) hEq.1
          simpa [readNatD'] using hR
        have hB := extChunkEnd_inj S hv₁ hv₂ hCE
        subst hB; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extSenderPhaseTag] at hTag

private def extRecvCursorTag : Option (Cursor ExtPC) → Nat
  | none => 0
  | some (.ready .rLdRankPrefix) => 1
  | some (.ready (.rWaitStart _)) => 2
  | some (.ready (.rLdStart _)) => 3
  | some (.ready (.rStRecvChOff _ _)) => 4
  | some (.ready (.rWaitEnd _ _)) => 5
  | some (.ready (.rLdEnd _ _)) => 6
  | some (.ready (.rWaitTail _ _ _)) => 7
  | some (.ready (.rLdField _ _ _ _ _)) => 8
  | some (.ready (.rStOut _ _ _ _ _ _)) => 9
  | some (.ready (.rStHead _ _ _)) => 10
  | some (.ready .done) => 11
  | some (.waiting e _ _) =>
    match e.event with
    | .access .load p _ =>
      if p.region = "rank_prefix_matrix" then 12
      else if p.region = "channel_start_offset" then 14
      else if p.region = "channel_end_offset" then 17
      else 19
    | .access .store p _ =>
      if p.region = "recv_channel_offset" then 15
      else if p.region = "channel_head_idx" then 21
      else 20
    | .wait (.word p) _ _ _ =>
      if p.region = "channel_start_offset" then 13
      else if p.region = "channel_end_offset" then 16
      else 18
    | _ => 99
  | _ => 99

private def extRecvPhaseTag : ExtRPhase → Nat
  | .done Bool.true => 0
  | .ldRankPrefix Bool.false => 1
  | .waitStart Bool.false => 2
  | .ldStart Bool.false => 3
  | .stRecvChOff Bool.false => 4
  | .waitEnd Bool.false => 5
  | .ldEnd Bool.false => 6
  | .waitTail _ Bool.false => 7
  | .ldField _ _ _ Bool.false => 8
  | .stOut _ _ _ Bool.false => 9
  | .stHead _ Bool.false => 10
  | .done Bool.false => 11
  | .ldRankPrefix Bool.true => 12
  | .waitStart Bool.true => 13
  | .ldStart Bool.true => 14
  | .stRecvChOff Bool.true => 15
  | .waitEnd Bool.true => 16
  | .ldEnd Bool.true => 17
  | .waitTail _ Bool.true => 18
  | .ldField _ _ _ Bool.true => 19
  | .stOut _ _ _ Bool.true => 20
  | .stHead _ Bool.true => 21

private theorem extRecvCursorTag_eq (S : ExtRingSchema) (ch : Fin S.numChannels)
    (s d : Fin S.numRanks) (p : ExtRPhase)
    (hv : p.Valid (decide (0 < s.val)) (S.chRouteLen ch s d) S.chunk S.numFields) :
    extRecvCursorTag (extRecvPhaseCursor S ch s d p) = extRecvPhaseTag p := by
  cases p with
  | ldRankPrefix w | waitStart w | ldStart w | stRecvChOff w | waitEnd w | ldEnd w
  | waitTail _ w | stHead _ w | done w =>
    cases w <;> rfl
  | ldField b k f w =>
    rcases hv with ⟨_, _, hf⟩
    cases w
    · rfl
    · simp only [extRecvPhaseCursor, hf, dite_true, extRecvCursorTag, extRecvPhaseTag, eLdCell]
      have hnm := S.slotAddr_not_meta ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩
      have h1 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "rank_prefix_matrix" := fun h => hnm (or_skip2' (or_skip2' (Or.inl h)))
      have h2 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "channel_start_offset" := fun h => hnm (Or.inl h)
      have h3 : (S.slotAddr ch.val s.val d.val (k % S.ringCap) ⟨f, hf⟩).region ≠ "channel_end_offset" := fun h => hnm (Or.inr (Or.inl h))
      simp [h1, h2, h3]
  | stOut b k f w =>
    rcases hv with ⟨_, _, hf⟩
    cases w
    · simp [extRecvPhaseCursor, hf, extRecvCursorTag, extRecvPhaseTag]
    · simp only [extRecvPhaseCursor, hf, dite_true, extRecvCursorTag, extRecvPhaseTag, eStCell]
      have hnm := S.outAddr_not_meta d.val (S.rankOffsetVal s d + S.chStartVal ch s d + k) ⟨f, hf⟩
      have h1 : (S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + k) ⟨f, hf⟩).region ≠ "recv_channel_offset" := fun h => hnm (or_skip2' (or_skip2' (Or.inr (Or.inl h))))
      have h2 : (S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + k) ⟨f, hf⟩).region ≠ "channel_head_idx" := fun h => hnm (Or.inr (Or.inr (Or.inr (Or.inl h))))
      simp [h1, h2]

private theorem extRecvPhaseCursor_inj {S : ExtRingSchema} {ch : Fin S.numChannels}
    {s d : Fin S.numRanks} {p₁ p₂ : ExtRPhase}
    (hv₁ : p₁.Valid (decide (0 < s.val)) (S.chRouteLen ch s d) S.chunk S.numFields)
    (hv₂ : p₂.Valid (decide (0 < s.val)) (S.chRouteLen ch s d) S.chunk S.numFields)
    (hEq : extRecvPhaseCursor S ch s d p₁ = extRecvPhaseCursor S ch s d p₂) : p₁ = p₂ := by
  have hTag : extRecvPhaseTag p₁ = extRecvPhaseTag p₂ := by
    rw [← extRecvCursorTag_eq S ch s d p₁ hv₁, ← extRecvCursorTag_eq S ch s d p₂ hv₂, hEq]
  cases p₁ with
  | ldRankPrefix w₁ => cases w₁ <;> (cases p₂ with | ldRankPrefix w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | waitStart w₁ => cases w₁ <;> (cases p₂ with | waitStart w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | ldStart w₁ => cases w₁ <;> (cases p₂ with | ldStart w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | stRecvChOff w₁ => cases w₁ <;> (cases p₂ with | stRecvChOff w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | waitEnd w₁ => cases w₁ <;> (cases p₂ with | waitEnd w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | ldEnd w₁ => cases w₁ <;> (cases p₂ with | ldEnd w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | done w₁ => cases w₁ <;> (cases p₂ with | done w₂ => cases w₂ <;> (first | rfl | simp [extRecvPhaseTag] at hTag) | _ => cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag)
  | waitTail b₁ w₁ =>
    cases p₂ with
    | waitTail b₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extRecvPhaseCursor] at hEq; subst hEq; rfl
      · simp [extRecvPhaseTag] at hTag
      · simp [extRecvPhaseTag] at hTag
      · simp [extRecvPhaseCursor] at hEq
        have hK := congrFun hEq.2 []
        by_cases hF : 0 < S.numFields
        · simp [hF] at hK; rcases hK with ⟨rfl, _⟩; rfl
        · simp [hF] at hK; subst hK; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag
  | ldField b₁ k₁ f₁ w₁ =>
    cases p₂ with
    | ldField b₂ k₂ f₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extRecvPhaseCursor] at hEq; rcases hEq with ⟨rfl, rfl, rfl⟩; rfl
      · simp [extRecvPhaseTag] at hTag
      · simp [extRecvPhaseTag] at hTag
      · rcases hv₁ with ⟨_, _, hf1⟩; rcases hv₂ with ⟨_, _, hf2⟩
        simp only [extRecvPhaseCursor, hf1, hf2, dite_true, Option.some.injEq, Cursor.waiting.injEq] at hEq
        have hK := congrFun hEq.2.2 []
        simp at hK
        rcases hK with ⟨rfl, rfl, rfl⟩; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag
  | stOut b₁ k₁ f₁ w₁ =>
    cases p₂ with
    | stOut b₂ k₂ f₂ w₂ =>
      cases w₁ <;> cases w₂
      · rcases hv₁ with ⟨_, _, hf1⟩; rcases hv₂ with ⟨_, _, hf2⟩
        simp [extRecvPhaseCursor, hf1, hf2] at hEq; rcases hEq with ⟨rfl, rfl, rfl, _⟩; rfl
      · simp [extRecvPhaseTag] at hTag
      · simp [extRecvPhaseTag] at hTag
      · rcases hv₁ with ⟨hb1, hk1, hf1⟩; rcases hv₂ with ⟨hb2, hk2, hf2⟩
        simp only [extRecvPhaseCursor, hf1, hf2, dite_true, Option.some.injEq, Cursor.waiting.injEq] at hEq
        have hE := hEq.1
        simp [eStCell] at hE
        obtain ⟨_, hRow, hFld⟩ := S.outAddr_inj hE.1
        have hK : k₁ = k₂ := by omega
        have hF : f₁ = f₂ := Fin.ext_iff.mp hFld
        have hChPos := S.hChunkPos
        have hB : b₁ = b₂ := by
          by_contra hne
          rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
          · have : (b₁ + 1) * S.chunk ≤ b₂ * S.chunk := Nat.mul_le_mul_right _ hlt
            omega
          · have : (b₂ + 1) * S.chunk ≤ b₁ * S.chunk := Nat.mul_le_mul_right _ hgt
            omega
        subst hB; subst hK; subst hF; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag
  | stHead b₁ w₁ =>
    cases p₂ with
    | stHead b₂ w₂ =>
      cases w₁ <;> cases w₂
      · simp [extRecvPhaseCursor] at hEq; subst hEq; rfl
      · simp [extRecvPhaseTag] at hTag
      · simp [extRecvPhaseTag] at hTag
      · dsimp only [ExtRPhase.Valid] at hv₁ hv₂
        simp [extRecvPhaseCursor, eStNat] at hEq
        have hCE : S.chunkEnd (S.chRouteLen ch s d) b₁ = S.chunkEnd (S.chRouteLen ch s d) b₂ := by
          have hR := congrArg (fun m => readNatD' (some m)) hEq.1
          simpa [readNatD'] using hR
        have hB := extChunkEnd_inj S hv₁ hv₂ hCE
        subst hB; rfl
    | _ => cases w₁ <;> cases ‹Bool› <;> simp [extRecvPhaseTag] at hTag

-- Helper: any single step of agent `a` yields an `ExtInv` whose `sPh`/`rPh` are unchanged on every other agent!
private theorem extInv_step_phase_eq {S : ExtRingSchema} {σ₀ : DistState} {c c' : Config ExtPC}
    {a : Agent} (inv : ExtInv S σ₀ c)
    (_st : step (extRingLaunch S repairedExtVariant) c (.agent a) c')
    (inv' : ExtInv S σ₀ c')
    (hPcOther : ∀ b, b ≠ a → c'.pc b = c.pc b) :
    (∀ ch s d, extSenderGroup ch.val s.val d.val ≠ a → inv'.sPh ch s d = inv.sPh ch s d) ∧
    (∀ ch s d, extRecvGroup ch.val d.val s.val ≠ a → inv'.rPh ch s d = inv.rPh ch s d) :=
  ⟨fun ch s d hne => extSenderPhaseCursor_inj (inv'.validS ch s d) (inv.validS ch s d)
     (by rw [← inv'.pcS, hPcOther _ hne, inv.pcS]),
   fun ch s d hne => extRecvPhaseCursor_inj (inv'.validR ch s d) (inv.validR ch s d)
     (by rw [← inv'.pcR, hPcOther _ hne, inv.pcR])⟩

-- Progress step on a single route `(c₀, s₀, d₀)` with `extRouteWork inv c₀ s₀ d₀ > 0`
private theorem ext_progress_route {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c)
    (hNI : ∀ x ∈ c.history, ∀ b tr, x.event? ≠ some (b, .initiate tr))
    (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    (hPos : 0 < extRouteWork inv c₀ s₀ d₀) :
    ∃ ch c', step (extRingLaunch S repairedExtVariant) c ch c' ∧
      ∃ inv' : ExtInv S σ₀ c', extRemWork inv' < extRemWork inv := by
  let sA := extSenderGroup c₀.val s₀.val d₀.val
  let rA := extRecvGroup c₀.val d₀.val s₀.val
  have hSumDec : ∀ {c' : Config ExtPC} (inv' : ExtInv S σ₀ c'),
      (∀ ch s d, ¬ (ch = c₀ ∧ s = s₀ ∧ d = d₀) → extRouteWork inv' ch s d = extRouteWork inv ch s d) →
      extRouteWork inv' c₀ s₀ d₀ < extRouteWork inv c₀ s₀ d₀ →
      extRemWork inv' < extRemWork inv := by
    intro c' inv' hOther hLt
    unfold extRemWork
    have hCh : ∀ ch : Fin S.numChannels,
        (∑ s : Fin S.numRanks, ∑ d : Fin S.numRanks, extRouteWork inv' ch s d) ≤
        (∑ s : Fin S.numRanks, ∑ d : Fin S.numRanks, extRouteWork inv ch s d) := by
      intro ch
      apply Finset.sum_le_sum; intro s _; apply Finset.sum_le_sum; intro d _
      by_cases h : ch = c₀ ∧ s = s₀ ∧ d = d₀
      · rcases h with ⟨rfl, rfl, rfl⟩; exact Nat.le_of_lt hLt
      · exact Nat.le_of_eq (hOther ch s d h)
    have hC0 : (∑ s : Fin S.numRanks, ∑ d : Fin S.numRanks, extRouteWork inv' c₀ s d) <
        (∑ s : Fin S.numRanks, ∑ d : Fin S.numRanks, extRouteWork inv c₀ s d) := by
      apply Finset.sum_lt_sum
      · intro s _; apply Finset.sum_le_sum; intro d _
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; exact Nat.le_of_lt hLt
        · exact Nat.le_of_eq (hOther c₀ s d (by tauto))
      · refine ⟨s₀, Finset.mem_univ _, ?_⟩
        apply Finset.sum_lt_sum
        · intro d _
          by_cases hd : d = d₀
          · subst hd; exact Nat.le_of_lt hLt
          · exact Nat.le_of_eq (hOther c₀ s₀ d (by tauto))
        · exact ⟨d₀, Finset.mem_univ _, hLt⟩
    exact Finset.sum_lt_sum (fun ch _ => hCh ch) ⟨c₀, Finset.mem_univ _, hC0⟩
  have hCommitS : ∀ {c' : Config ExtPC} (st : step (extRingLaunch S repairedExtVariant) c (.agent sA) c')
      (nextPh : ExtSPhase)
      (hPcOther : ∀ b, b ≠ sA → c'.pc b = c.pc b)
      (hCur' : c'.pc sA = extSenderPhaseCursor S c₀ s₀ d₀ nextPh)
      (hVal' : nextPh.Valid (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.ringCap S.numFields)
      (hDec : extSPhaseRem (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields nextPh <
              extSPhaseRem (S.chSliceTokens c₀).length (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields (inv.sPh c₀ s₀ d₀)),
      ∃ ch c'', step (extRingLaunch S repairedExtVariant) c ch c'' ∧
        ∃ inv'' : ExtInv S σ₀ c'', extRemWork inv'' < extRemWork inv := by
    intro c' st nextPh hPcO hCur' hVal' hDec
    obtain ⟨inv'⟩ := extInv_step inv st
    obtain ⟨hOS, hOR⟩ := extInv_step_phase_eq inv st inv' hPcO
    have hEqS : inv'.sPh c₀ s₀ d₀ = nextPh :=
      extSenderPhaseCursor_inj (inv'.validS c₀ s₀ d₀) hVal' (by rw [← inv'.pcS, hCur'])
    have hEqR : ∀ ch s d, inv'.rPh ch s d = inv.rPh ch s d := fun ch s d =>
      hOR ch s d (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _).symm
    refine ⟨.agent sA, c', st, inv', hSumDec inv' ?_ ?_⟩
    · intro ch s d hne
      have hneA : extSenderGroup ch.val s.val d.val ≠ sA := fun hq => by
        obtain ⟨h1, h2, h3⟩ := extSenderGroup_inj hq; exact hne ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩
      simp [extRouteWork, hOS ch s d hneA, hEqR ch s d]
    · simp only [extRouteWork, hEqS, hEqR c₀ s₀ d₀]; omega
  have hCommitR : ∀ {c' : Config ExtPC} (st : step (extRingLaunch S repairedExtVariant) c (.agent rA) c')
      (nextPh : ExtRPhase)
      (hPcOther : ∀ b, b ≠ rA → c'.pc b = c.pc b)
      (hCur' : c'.pc rA = extRecvPhaseCursor S c₀ s₀ d₀ nextPh)
      (hVal' : nextPh.Valid (decide (0 < s₀.val)) (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields)
      (hDec : extRPhaseRem (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields nextPh <
              extRPhaseRem (S.chRouteLen c₀ s₀ d₀) S.chunk S.numFields (inv.rPh c₀ s₀ d₀)),
      ∃ ch c'', step (extRingLaunch S repairedExtVariant) c ch c'' ∧
        ∃ inv'' : ExtInv S σ₀ c'', extRemWork inv'' < extRemWork inv := by
    intro c' st nextPh hPcO hCur' hVal' hDec
    obtain ⟨inv'⟩ := extInv_step inv st
    obtain ⟨hOS, hOR⟩ := extInv_step_phase_eq inv st inv' hPcO
    have hEqR : inv'.rPh c₀ s₀ d₀ = nextPh :=
      extRecvPhaseCursor_inj (inv'.validR c₀ s₀ d₀) hVal' (by rw [← inv'.pcR, hCur'])
    have hEqS : ∀ ch s d, inv'.sPh ch s d = inv.sPh ch s d := fun ch s d =>
      hOS ch s d (extSenderGroup_ne_extRecvGroup _ _ _ _ _ _)
    refine ⟨.agent rA, c', st, inv', hSumDec inv' ?_ ?_⟩
    · intro ch s d hne
      have hneA : extRecvGroup ch.val d.val s.val ≠ rA := fun hq => by
        obtain ⟨h1, h2, h3⟩ := extRecvGroup_inj hq; exact hne ⟨Fin.ext h1, Fin.ext h3, Fin.ext h2⟩
      simp [extRouteWork, hEqS ch s d, hOR ch s d hneA]
    · simp only [extRouteWork, hEqR, hEqS c₀ s₀ d₀]; omega
  have hValS := inv.validS c₀ s₀ d₀
  have hValR := inv.validR c₀ s₀ d₀
  have hCoup := inv.coupled c₀ s₀ d₀
  have hDiv : (2 * c₀.val + 1) / 2 = c₀.val := by omega
  have hMod : (2 * c₀.val + 1) % 2 ≠ 0 := by omega
  -- Helper: step receiver whenever receiver is not `.done true` and all waits are satisfied
  have hStepR : (inv.rPh c₀ s₀ d₀ ≠ .done Bool.true) →
      (inv.rPh c₀ s₀ d₀ = .waitStart Bool.true → (inv.sPh c₀ s₀ d₀).startDone = Bool.true) →
      (inv.rPh c₀ s₀ d₀ = .waitEnd Bool.true → (inv.sPh c₀ s₀ d₀).endDone = Bool.true) →
      (∀ b, inv.rPh c₀ s₀ d₀ = .waitTail b Bool.true →
        S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b ≤ (inv.sPh c₀ s₀ d₀).tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk) →
      ∃ ch c', step (extRingLaunch S repairedExtVariant) c ch c' ∧
        ∃ inv' : ExtInv S σ₀ c', extRemWork inv' < extRemWork inv := by
    intro hNotDone hWS hWE hWT
    have hAtR := inv.pcR c₀ s₀ d₀
    cases hR : inv.rPh c₀ s₀ d₀ with
    | done fin =>
      cases fin
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.done Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, Next.cursor, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
      · exact absurd hR hNotDone
    | ldRankPrefix w =>
      rw [hR] at hValR
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.ldRankPrefix Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, repairedExtVariant, repairedRingVariant, Next.cursor, extRecvPhaseCursor])
          hValR (by rw [hR]; simp [extRPhaseRem])
      · have hSPos : 0 < s₀.val := by simpa [ExtRPhase.Valid] using hValR
        have hRP : c.mem.cell (rankPrefixAddr (s₀.val - 1) d₀.val) = .of .nat (S.rankOffsetVal s₀ d₀) := by
          rw [S.rankOffset_eq, dif_pos hSPos]; exact inv.memRankPrefix ⟨s₀.val - 1, by omega⟩ d₀
        exact hCommitR (ext_step_fire_load rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩ hNI) (.waitStart Bool.false)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, hRP, readNatD', extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
    | waitStart w =>
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.waitStart Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, Next.cursor, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
      · have hSD := hWS hR
        exact hCommitR (ext_step_fire_wait rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩
            (inv.memStart c₀ s₀ d₀) (by simp [hSD, Cmp.holds, encodeOffset]) hNI) (.ldStart Bool.false)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
    | ldStart w =>
      rw [hR] at hCoup
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.ldStart Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, repairedExtVariant, repairedRingVariant, eSysRlx, Next.cursor, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
      · have hSD : (inv.sPh c₀ s₀ d₀).startDone = Bool.true := hCoup.1 rfl
        exact hCommitR (ext_step_fire_load rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩ hNI) (.stRecvChOff Bool.false)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, inv.memStart c₀ s₀ d₀, hSD, readNatD', extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
    | stRecvChOff w =>
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.stRecvChOff Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, repairedExtVariant, repairedRingVariant, Next.cursor, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
      · exact hCommitR (ext_step_fire_store rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩ hNI) (.waitEnd Bool.false)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
    | waitEnd w =>
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.waitEnd Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, Next.cursor, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
      · have hED := hWE hR
        exact hCommitR (ext_step_fire_wait rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩
            (inv.memEnd c₀ s₀ d₀) (by simp [hED, Cmp.holds, encodeOffset]) hNI) (.ldEnd Bool.false)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
    | ldEnd w =>
      rw [hR] at hCoup
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.ldEnd Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, repairedExtVariant, repairedRingVariant, eSysRlx, Next.cursor, extRecvPhaseCursor])
          trivial (by rw [hR]; simp [extRPhaseRem])
      · have hED : (inv.sPh c₀ s₀ d₀).endDone = Bool.true := hCoup.2.1 rfl
        have hRem : S.chEndVal c₀ s₀ d₀ - S.chStartVal c₀ s₀ d₀ = S.chRouteLen c₀ s₀ d₀ := by
          unfold ExtRingSchema.chEndVal; omega
        let nextPh : ExtRPhase := if 0 < S.chRouteLen c₀ s₀ d₀ then .waitTail 0 Bool.false else .done Bool.false
        exact hCommitR (ext_step_fire_load rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩ hNI) nextPh
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, nextPh, inv.memEnd c₀ s₀ d₀, hED, readNatD', hRem]; split_ifs <;> rfl)
          (by
            dsimp only [nextPh]; split_ifs with hL
            · simpa [ExtRPhase.Valid] using hL
            · trivial)
          (by rw [hR]; dsimp only [nextPh]; split_ifs <;> simp [extRPhaseRem])
    | waitTail b w =>
      rw [hR] at hValR
      dsimp only [ExtRPhase.Valid] at hValR
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.waitTail b Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, Next.cursor, extRecvPhaseCursor])
          hValR (by rw [hR]; simp [extRPhaseRem])
      · have hReady : Cmp.ge.holds ((inv.sPh c₀ s₀ d₀).tailCount (S.chRouteLen c₀ s₀ d₀) S.chunk) (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b) :=
          hWT b hR
        let nextPh : ExtRPhase := if 0 < S.numFields then .ldField b (b * S.chunk) 0 Bool.false else .stHead b Bool.false
        exact hCommitR (ext_step_fire_wait rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩
            (inv.memTail c₀ s₀ d₀) hReady hNI) nextPh
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, nextPh]; split_ifs <;> rfl)
          (by dsimp only [nextPh]; split_ifs with hF
              · refine ⟨Nat.le_refl _, ?_, hF⟩; have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
              · exact hValR)
          (by rw [hR]; dsimp only [nextPh]; split_ifs with hF
              · simp [extRPhaseRem]; have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - b * S.chunk := by omega
                have hM : 4 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - b * S.chunk) * (4 * S.numFields + 4) := by
                  calc 4 * S.numFields + 4 = 1 * (4 * S.numFields + 4) := (Nat.one_mul _).symm
                    _ ≤ _ := Nat.mul_le_mul_right _ hPos1
                omega
              · simp [extRPhaseRem]; have hChPos := S.hChunkPos
                have hN0 : S.numFields = 0 := by omega
                rw [hN0]; simp; rw [Nat.add_mul, Nat.one_mul]; omega)
    | ldField b rnd f w =>
      rw [hR] at hValR hCoup
      rcases hValR with ⟨hRndGe, hRndLt, hFLt⟩
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.ldField b rnd f Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, hFLt, Next.cursor, extRecvPhaseCursor])
          ⟨hRndGe, hRndLt, hFLt⟩ (by
            rw [hR]; simp [extRPhaseRem]
            have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - rnd := by omega
            have hM : 4 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - rnd) * (4 * S.numFields + 4) := by
              calc 4 * S.numFields + 4 = 1 * (4 * S.numFields + 4) := (Nat.one_mul _).symm
                _ ≤ _ := Nat.mul_le_mul_right _ hPos1
            omega)
      · let fld : Fin S.numFields := ⟨f, hFLt⟩
        have hSB := extSPhase_bounds (inv.validS c₀ s₀ d₀) fld.val
        have hSlotVal : c.mem.cell (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) =
            S.itemVal c₀ s₀ d₀ rnd fld :=
          inv.memSlot c₀ s₀ d₀ fld rnd (by rw [hR]; exact hRndGe)
            (by have hT := hCoup.2.2.1; simp only [ExtRPhase.tailWaited] at hT; have := hSB.1; omega)
        have hAtW : c.pc rA = some (.waiting (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) .plain) []
            (fun vs => .rStOut (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b rnd f ((vs[0]?.join).getD (.of .nat 0)))) := by
          rw [hAtR, hR]; simp [rA, extRecvPhaseCursor, hFLt, fld]
        exact hCommitR (ext_step_fire_load rfl hAtW ⟨d₀.val, S.slotAddr_space _ _ _ _ _⟩ hNI) (.stOut b rnd f Bool.false)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, hSlotVal, extRecvPhaseCursor, hFLt, fld])
          ⟨hRndGe, hRndLt, hFLt⟩ (by
            rw [hR]; simp [extRPhaseRem]
            have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - rnd := by omega
            have hM : 4 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - rnd) * (4 * S.numFields + 4) := by
              calc 4 * S.numFields + 4 = 1 * (4 * S.numFields + 4) := (Nat.one_mul _).symm
                _ ≤ _ := Nat.mul_le_mul_right _ hPos1
            omega)
    | stOut b rnd f w =>
      rw [hR] at hValR
      rcases hValR with ⟨hRndGe, hRndLt, hFLt⟩
      cases w
      · have hAtRd : c.pc rA = some (.ready (.rStOut (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b rnd f (S.itemVal c₀ s₀ d₀ rnd ⟨f, hFLt⟩))) := by
          rw [hAtR, hR]; simp [extRecvPhaseCursor, hFLt]
        exact hCommitR (ext_step_segment hAtRd) (.stOut b rnd f Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, hFLt, Next.cursor, extRecvPhaseCursor])
          ⟨hRndGe, hRndLt, hFLt⟩ (by
            rw [hR]; simp [extRPhaseRem]
            have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - rnd := by omega
            have hM : 4 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - rnd) * (4 * S.numFields + 4) := by
              calc 4 * S.numFields + 4 = 1 * (4 * S.numFields + 4) := (Nat.one_mul _).symm
                _ ≤ _ := Nat.mul_le_mul_right _ hPos1
            omega)
      · let fld : Fin S.numFields := ⟨f, hFLt⟩
        let nextPh : ExtRPhase :=
          if f + 1 < S.numFields then .ldField b rnd (f + 1) Bool.false
          else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .ldField b (rnd + 1) 0 Bool.false
          else .stHead b Bool.false
        have hAtW : c.pc rA = some (.waiting (eStCell rA (S.outAddr d₀.val (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀ + rnd) fld) .plain (S.itemVal c₀ s₀ d₀ rnd fld)) []
            (fun _ =>
              if f + 1 < S.numFields then .rLdField (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b rnd (f + 1)
              else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .rLdField (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b (rnd + 1) 0
              else .rStHead (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) (S.chRouteLen c₀ s₀ d₀) b)) := by
          rw [hAtR, hR]; simp [rA, extRecvPhaseCursor, hFLt, fld]
        exact hCommitR (ext_step_fire_store rfl hAtW ⟨d₀.val, S.outAddr_space _ _ _⟩ hNI) nextPh
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, nextPh]; split_ifs <;> rfl)
          (by dsimp only [nextPh, ExtRingSchema.chunkEnd]; split_ifs with h1 h2
              · exact ⟨hRndGe, hRndLt, h1⟩
              · exact ⟨by omega, h2, by omega⟩
              · dsimp only [ExtRPhase.Valid]; omega)
          (by rw [hR]; dsimp only [nextPh, ExtRingSchema.chunkEnd]
              have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - rnd := by omega
              have hM : 4 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - rnd) * (4 * S.numFields + 4) := by
                calc 4 * S.numFields + 4 = 1 * (4 * S.numFields + 4) := (Nat.one_mul _).symm
                  _ ≤ _ := Nat.mul_le_mul_right _ hPos1
              have hStep : (S.chRouteLen c₀ s₀ d₀ - rnd) * (4 * S.numFields + 4) =
                  (S.chRouteLen c₀ s₀ d₀ - (rnd + 1)) * (4 * S.numFields + 4) + (4 * S.numFields + 4) := by
                have : S.chRouteLen c₀ s₀ d₀ - rnd = (S.chRouteLen c₀ s₀ d₀ - (rnd + 1)) + 1 := by omega
                rw [this, Nat.add_mul, Nat.one_mul]
              split_ifs with h1 h2 <;> simp only [extRPhaseRem]
              · omega
              · have hF : f + 1 = S.numFields := by omega
                have hPos2 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - (rnd + 1) := by omega
                have hM2 : 4 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - (rnd + 1)) * (4 * S.numFields + 4) := by
                  calc 4 * S.numFields + 4 = 1 * (4 * S.numFields + 4) := (Nat.one_mul _).symm
                    _ ≤ _ := Nat.mul_le_mul_right _ hPos2
                omega
              · have hEnd : rnd + 1 = min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) := by omega
                rw [← hEnd]; omega)
    | stHead b w =>
      rw [hR] at hValR
      cases w
      · exact hCommitR (ext_step_segment (by rw [hAtR, hR]; rfl)) (.stHead b Bool.true)
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, extRingLaunch, extRingProgram, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, repairedExtVariant, repairedRingVariant, eSysRel, Next.cursor, extRecvPhaseCursor])
          hValR (by rw [hR]; simp [extRPhaseRem])
      · let nextPh : ExtRPhase :=
          if (b + 1) * S.chunk < S.chRouteLen c₀ s₀ d₀ then .waitTail (b + 1) Bool.false else .done Bool.false
        exact hCommitR (ext_step_fire_store rfl (by rw [hAtR, hR]; rfl) ⟨d₀.val, rfl⟩ hNI) nextPh
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [rA, nextPh]; split_ifs <;> rfl)
          (by
            dsimp only [nextPh]; split_ifs with hL
            · exact hL
            · trivial)
          (by
            rw [hR]; dsimp only [nextPh]; split_ifs with hL
            · simp [extRPhaseRem]; omega
            · simp [extRPhaseRem])
  -- Now try to step sender; only when sender is `.done true` or blocked on `waitHead b true` do we step receiver!
  have hAtS := inv.pcS c₀ s₀ d₀
  cases hS : inv.sPh c₀ s₀ d₀ with
  | done fin =>
    cases fin
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.done Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, Next.cursor, extSenderPhaseCursor])
        trivial (by rw [hS]; simp [extSPhaseRem])
    · -- Sender is done (`tailCount = len`, `startDone = true`, `endDone = true`), so receiver cannot be done and all waits pass!
      apply hStepR
      · intro hRD; simp [extRouteWork, hS, hRD, extSPhaseRem, extRPhaseRem] at hPos
      · intro _; rw [hS]; rfl
      · intro _; rw [hS]; rfl
      · intro b _; rw [hS]; simp [ExtSPhase.tailCount, ExtRingSchema.chunkEnd]
  | startOff w =>
    cases w
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.startOff Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, Next.cursor, extSenderPhaseCursor])
        trivial (by rw [hS]; simp [extSPhaseRem])
    · exact hCommitS (ext_step_fire_store rfl (by rw [hAtS, hS]; rfl) ⟨d₀.val, rfl⟩ hNI) (.endOff Bool.false)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extSenderPhaseCursor])
        trivial (by rw [hS]; simp [extSPhaseRem])
  | endOff w =>
    cases w
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.endOff Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, Next.cursor, extSenderPhaseCursor])
        trivial (by rw [hS]; simp [extSPhaseRem])
    · let nextPh : ExtSPhase :=
        if 0 < (S.chSliceTokens c₀).length then .sendHead 0 Bool.false
        else enterChunkSPhase S (S.chRouteLen c₀ s₀ d₀) 0
      have hEC := enterChunkSPhase_props S (S.chSliceTokens c₀).length c₀ s₀ d₀ 0
      exact hCommitS (ext_step_fire_store rfl (by rw [hAtS, hS]; rfl) ⟨d₀.val, rfl⟩ hNI) nextPh
        (fun b hb => Function.update_of_ne hb _ _)
        (by
          simp [sA, nextPh]; split_ifs
          · rfl
          · exact hEC.2.1.symm)
        (by
          dsimp only [nextPh]; split_ifs with hSl
          · exact hSl
          · exact hEC.1)
        (by rw [hS]; dsimp only [nextPh, enterChunkSPhase]
            split_ifs with hSl hLen hCap hF <;> simp only [extSPhaseRem, Nat.zero_mul, Nat.sub_zero]
            · omega
            · have := S.hChunkPos; have := S.hChunkLeCap; omega
            · have : 1 ≤ S.chRouteLen c₀ s₀ d₀ * (2 * S.numFields + 4) := Nat.mul_pos (by simpa using hLen) (by omega)
              omega
            · have hN0 : S.numFields = 0 := by omega
              have hChPos := S.hChunkPos
              rw [hN0]; simp; omega
            · omega)
  | sendHead idx w =>
    rw [hS] at hValS
    dsimp only [ExtSPhase.Valid] at hValS
    cases w
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.sendHead idx Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, hValS, Next.cursor, extSenderPhaseCursor])
        hValS (by rw [hS]; simp [extSPhaseRem])
    · let tok := (S.chSliceTokens c₀)[idx]'hValS
      let nextPh : ExtSPhase :=
        if idx + 1 < (S.chSliceTokens c₀).length then .sendHead (idx + 1) Bool.false
        else enterChunkSPhase S (S.chRouteLen c₀ s₀ d₀) 0
      have hEC := enterChunkSPhase_props S (S.chSliceTokens c₀).length c₀ s₀ d₀ 0
      have hAtW : c.pc sA = some (.waiting (eStInt sA (chSendHeadAddr s₀.val tok.val d₀.val) .plain (S.sendHeadVal c₀ s₀ tok d₀)) []
          (fun _ => if idx + 1 < (S.chSliceTokens c₀).length then .sSendHead (idx + 1)
            else extSenderEnterChunk S repairedExtVariant (S.chRouteLen c₀ s₀ d₀) 0)) := by
        rw [hAtS, hS]; simp [sA, extSenderPhaseCursor, hValS, tok]
      exact hCommitS (ext_step_fire_store rfl hAtW ⟨s₀.val, rfl⟩ hNI) nextPh
        (fun b hb => Function.update_of_ne hb _ _)
        (by
          simp [sA, nextPh]; split_ifs
          · rfl
          · exact hEC.2.1.symm)
        (by
          dsimp only [nextPh]; split_ifs with hSl
          · exact hSl
          · exact hEC.1)
        (by rw [hS]; dsimp only [nextPh, enterChunkSPhase]
            split_ifs with hSl hLen hCap hF <;> simp only [extSPhaseRem, Nat.zero_mul, Nat.sub_zero]
            · omega
            · have := S.hChunkPos; have := S.hChunkLeCap; omega
            · have : 1 ≤ S.chRouteLen c₀ s₀ d₀ * (2 * S.numFields + 4) := Nat.mul_pos (by simpa using hLen) (by omega)
              omega
            · have hN0 : S.numFields = 0 := by omega
              have hChPos := S.hChunkPos
              rw [hN0]; simp; omega
            · omega)
  | waitHead b w =>
    rw [hS] at hValS
    rcases hValS with ⟨hbLt, hCapLt⟩
    cases w
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.waitHead b Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, Next.cursor, extSenderPhaseCursor])
        ⟨hbLt, hCapLt⟩ (by rw [hS]; simp [extSPhaseRem])
    · by_cases hReady : (b + 1) * S.chunk - S.ringCap ≤ (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk
      · let nextPh : ExtSPhase := if 0 < S.numFields then .writeField b (b * S.chunk) 0 Bool.false else .writeTail b Bool.false
        exact hCommitS (ext_step_fire_wait rfl (by rw [hAtS, hS]; rfl) ⟨d₀.val, rfl⟩ (inv.memHead c₀ s₀ d₀)
            (show Cmp.ge.holds _ _ from hReady) hNI) nextPh
          (fun b hb => Function.update_of_ne hb _ _)
          (by simp [sA, nextPh]; split_ifs <;> rfl)
          (by dsimp only [nextPh]; split_ifs with hF
              · refine ⟨Nat.le_refl _, ?_, hF⟩; have := S.hChunkPos; rw [Nat.add_mul, Nat.one_mul]; omega
              · exact hbLt)
          (by rw [hS]; dsimp only [nextPh]; split_ifs with hF
              · simp [extSPhaseRem]
                have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - b * S.chunk := by omega
                have hM : 2 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - b * S.chunk) * (2 * S.numFields + 4) := by
                  calc 2 * S.numFields + 4 = 1 * (2 * S.numFields + 4) := (Nat.one_mul _).symm
                    _ ≤ _ := Nat.mul_le_mul_right _ hPos1
                omega
              · simp [extSPhaseRem]; have hChPos := S.hChunkPos
                have hN0 : S.numFields = 0 := by omega
                rw [hN0]; simp; rw [Nat.add_mul, Nat.one_mul]; omega)
      · -- Sender is blocked on `waitHead b`: since `chunk ≤ ringCap`, `head < (b+1)*chunk - ringCap ≤ b*chunk = tailCount`!
        -- So receiver is NOT done and if receiver is at `waitTail b' true`, `b' * chunk = head < b * chunk`, so `b' < b`,
        -- hence `(b' + 1) * chunk ≤ b * chunk = tailCount`! Receiver ALWAYS makes progress!
        have hHeadLtBC : (inv.rPh c₀ s₀ d₀).headCount (S.chRouteLen c₀ s₀ d₀) S.chunk < b * S.chunk := by
          have := S.hChunkLeCap; rw [Nat.add_mul, Nat.one_mul] at hReady; omega
        apply hStepR
        · intro hRD; rw [hRD] at hHeadLtBC; simp [ExtRPhase.headCount] at hHeadLtBC; omega
        · intro _; rw [hS]; rfl
        · intro _; rw [hS]; rfl
        · intro b' hRWT
          rw [hRWT] at hHeadLtBC; simp [ExtRPhase.headCount] at hHeadLtBC
          have hChPos := S.hChunkPos
          have hbLt' : b' < b := by
            by_contra hge
            have := Nat.mul_le_mul_right S.chunk (Nat.le_of_not_lt hge)
            omega
          have hLe : (b' + 1) * S.chunk ≤ b * S.chunk := Nat.mul_le_mul_right S.chunk hbLt'
          rw [hS]; simp [ExtSPhase.tailCount, ExtRingSchema.chunkEnd]; omega
  | writeField b rnd f w =>
    rw [hS] at hValS
    rcases hValS with ⟨hRndGe, hRndLt, hFLt⟩
    cases w
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.writeField b rnd f Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, hFLt, Next.cursor, extSenderPhaseCursor])
        ⟨hRndGe, hRndLt, hFLt⟩ (by
          rw [hS]; simp [extSPhaseRem]
          have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - rnd := by omega
          have hM : 2 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - rnd) * (2 * S.numFields + 4) := by
            calc 2 * S.numFields + 4 = 1 * (2 * S.numFields + 4) := (Nat.one_mul _).symm
              _ ≤ _ := Nat.mul_le_mul_right _ hPos1
          omega)
    · let fld : Fin S.numFields := ⟨f, hFLt⟩
      let nextPh : ExtSPhase :=
        if f + 1 < S.numFields then .writeField b rnd (f + 1) Bool.false
        else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .writeField b (rnd + 1) 0 Bool.false
        else .writeTail b Bool.false
      have hAtW : c.pc sA = some (.waiting (eStCell sA (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) .plain (S.itemVal c₀ s₀ d₀ rnd fld)) []
          (fun _ =>
            if f + 1 < S.numFields then .sWriteField b rnd (f + 1)
            else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .sWriteField b (rnd + 1) 0
            else .sTail b)) := by
        rw [hAtS, hS]; simp [sA, extSenderPhaseCursor, hFLt, fld]
      exact hCommitS (ext_step_fire_store rfl hAtW ⟨d₀.val, S.slotAddr_space _ _ _ _ _⟩ hNI) nextPh
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, nextPh]; split_ifs <;> rfl)
        (by dsimp only [nextPh, ExtRingSchema.chunkEnd]; split_ifs with h1 h2
            · exact ⟨hRndGe, hRndLt, h1⟩
            · exact ⟨by omega, h2, by omega⟩
            · dsimp only [ExtSPhase.Valid]; omega)
        (by rw [hS]; dsimp only [nextPh, ExtRingSchema.chunkEnd]
            have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - rnd := by omega
            have hM : 2 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - rnd) * (2 * S.numFields + 4) := by
              calc 2 * S.numFields + 4 = 1 * (2 * S.numFields + 4) := (Nat.one_mul _).symm
                _ ≤ _ := Nat.mul_le_mul_right _ hPos1
            have hStep : (S.chRouteLen c₀ s₀ d₀ - rnd) * (2 * S.numFields + 4) =
                (S.chRouteLen c₀ s₀ d₀ - (rnd + 1)) * (2 * S.numFields + 4) + (2 * S.numFields + 4) := by
              have : S.chRouteLen c₀ s₀ d₀ - rnd = (S.chRouteLen c₀ s₀ d₀ - (rnd + 1)) + 1 := by omega
              rw [this, Nat.add_mul, Nat.one_mul]
            split_ifs with h1 h2 <;> simp only [extSPhaseRem]
            · omega
            · have hF : f + 1 = S.numFields := by omega
              have hPos2 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - (rnd + 1) := by omega
              have hM2 : 2 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - (rnd + 1)) * (2 * S.numFields + 4) := by
                calc 2 * S.numFields + 4 = 1 * (2 * S.numFields + 4) := (Nat.one_mul _).symm
                  _ ≤ _ := Nat.mul_le_mul_right _ hPos2
              omega
            · have hEnd : rnd + 1 = min ((b + 1) * S.chunk) (S.chRouteLen c₀ s₀ d₀) := by omega
              rw [← hEnd]; omega)
  | writeTail b w =>
    rw [hS] at hValS
    dsimp only [ExtSPhase.Valid] at hValS
    cases w
    · exact hCommitS (ext_step_segment (by rw [hAtS, hS]; rfl)) (.writeTail b Bool.true)
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, extRingLaunch, extRingProgram, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, repairedExtVariant, repairedRingVariant, Next.cursor, extSenderPhaseCursor])
        hValS (by rw [hS]; simp [extSPhaseRem])
    · let nextPh := enterChunkSPhase S (S.chRouteLen c₀ s₀ d₀) (b + 1)
      have hEC := enterChunkSPhase_props S (S.chSliceTokens c₀).length c₀ s₀ d₀ (b + 1)
      exact hCommitS (ext_step_fire_store rfl (by rw [hAtS, hS]; rfl) ⟨d₀.val, rfl⟩ hNI) nextPh
        (fun b hb => Function.update_of_ne hb _ _)
        (by simp [sA, nextPh]; exact hEC.2.1.symm)
        hEC.1
        (by rw [hS]; dsimp only [nextPh, enterChunkSPhase]
            split_ifs with hL hCap hF <;> simp only [extSPhaseRem]
            · rw [Nat.min_eq_left (Nat.le_of_lt hL)]; omega
            · rw [Nat.min_eq_left (Nat.le_of_lt hL)]
              have hPos1 : 1 ≤ S.chRouteLen c₀ s₀ d₀ - (b + 1) * S.chunk := by omega
              have hM : 2 * S.numFields + 4 ≤ (S.chRouteLen c₀ s₀ d₀ - (b + 1) * S.chunk) * (2 * S.numFields + 4) := by
                calc 2 * S.numFields + 4 = 1 * (2 * S.numFields + 4) := (Nat.one_mul _).symm
                  _ ≤ _ := Nat.mul_le_mul_right _ hPos1
              omega
            · have hN0 : S.numFields = 0 := by omega
              have hChPos := S.hChunkPos
              rw [hN0, Nat.min_eq_left (Nat.le_of_lt hL)]; simp
              rw [Nat.add_mul, Nat.one_mul]; omega
            · rw [Nat.min_eq_right (Nat.le_of_not_lt hL)]; omega)

private theorem ext_complete_of_remWork_zero {S : ExtRingSchema} {σ₀ : DistState} {c : Config ExtPC}
    (inv : ExtInv S σ₀ c) (h0 : extRemWork inv = 0) : Complete c := by
  have hEach : ∀ ch s d, extRouteWork inv ch s d = 0 := by
    intro ch s d
    have h1 := Finset.sum_eq_zero_iff.mp h0 ch (Finset.mem_univ ch)
    have h2 := Finset.sum_eq_zero_iff.mp h1 s (Finset.mem_univ s)
    exact Finset.sum_eq_zero_iff.mp h2 d (Finset.mem_univ d)
  refine ⟨?_, fun o ho => by rw [inv.pending] at ho; cases ho⟩
  intro a
  by_cases hS : ∃ ch : Fin S.numChannels, ∃ s d : Fin S.numRanks, a = extSenderGroup ch.val s.val d.val
  · rcases hS with ⟨ch, s, d, rfl⟩
    have hZ := hEach ch s d; unfold extRouteWork at hZ
    have hSD : inv.sPh ch s d = .done Bool.true := extSPhaseRem_eq_zero (inv.validS ch s d) (by omega)
    rw [inv.pcS ch s d, hSD]; rfl
  · by_cases hR : ∃ ch : Fin S.numChannels, ∃ d s : Fin S.numRanks, a = extRecvGroup ch.val d.val s.val
    · rcases hR with ⟨ch, d, s, rfl⟩
      have hZ := hEach ch s d; unfold extRouteWork at hZ
      have hRD : inv.rPh ch s d = .done Bool.true := extRPhaseRem_eq_zero (inv.validR ch s d) (by omega)
      rw [inv.pcR ch s d, hRD]; rfl
    · push Not at hS hR
      exact inv.pcOther a hS hR

private theorem ext_run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- **Unconditional `CanCompleteFromEveryPrefix` for `extRingLaunch S repairedExtVariant`.** -/
theorem extRingLaunch_canComplete (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀) :
    CanCompleteFromEveryPrefix (extRingLaunch S repairedExtVariant) σ₀ := by
  suffices hAux : ∀ n (sched : Schedule) (c : Config ExtPC)
      (hRun : Run (extRingLaunch S repairedExtVariant)
        ((extRingLaunch S repairedExtVariant).initial σ₀) sched c)
      (inv : ExtInv S σ₀ c), extRemWork inv ≤ n →
      ∃ rest g, Run (extRingLaunch S repairedExtVariant) c rest g ∧ Complete g by
    intro sched c hRun
    obtain ⟨inv⟩ := extInv_run hInit hRun
    exact hAux (extRemWork inv) sched c hRun inv (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro _ c _ inv hle
    exact ⟨[], c, .nil c, ext_complete_of_remWork_zero inv (Nat.eq_zero_of_le_zero hle)⟩
  | succ m ih =>
    intro sched c hRun inv hle
    by_cases h0 : extRemWork inv = 0
    · exact ⟨[], c, .nil c, ext_complete_of_remWork_zero inv h0⟩
    · -- Find a route `(c₀, s₀, d₀)` with positive remaining work
      have hExists : ∃ (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks), 0 < extRouteWork inv c₀ s₀ d₀ := by
        by_contra hAll0
        push Not at hAll0
        apply h0; unfold extRemWork
        apply Finset.sum_eq_zero; intro ch _
        apply Finset.sum_eq_zero; intro s _
        apply Finset.sum_eq_zero; intro d _
        exact Nat.eq_zero_of_le_zero (hAll0 ch s d)
      obtain ⟨c₀, s₀, d₀, hPos⟩ := hExists
      obtain ⟨ch, c', st, inv', hLt⟩ := ext_progress_route inv (ext_noInit_of_run hRun) c₀ s₀ d₀ hPos
      have hRun' : Run (extRingLaunch S repairedExtVariant)
          ((extRingLaunch S repairedExtVariant).initial σ₀) (sched ++ [ch]) c' :=
        ext_run_trans hRun (.cons st (.nil c'))
      obtain ⟨rest, g, hRest, hComp⟩ := ih (sched ++ [ch]) c' hRun' inv' (by omega)
      exact ⟨ch :: rest, g, .cons st hRest, hComp⟩

/-- **Unconditional `Completes` for `extRingLaunch S repairedExtVariant`.** -/
theorem extRingLaunch_completes (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀) :
    Completes (extRingLaunch S repairedExtVariant) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ := extRingLaunch_canComplete S σ₀ hInit [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, extRingLaunch_drf S σ₀ hInit sched f hRun⟩

/-- Exact postcondition of every complete run of `extRingLaunch S repairedExtVariant`. -/
def ExtRingPost (S : ExtRingSchema) (σ₀ : DistState) (f : Config ExtPC) : Prop :=
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ k, k < S.chRouteLen ch s d → ∀ fld : Fin S.numFields,
    f.mem.cell (S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + k) fld) = S.itemVal ch s d k fld) ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (S.chStartVal ch s d)) ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ t ∈ S.chSliceTokens ch,
    f.mem.cell (chSendHeadAddr s.val t.val d.val) = .of .int (S.sendHeadVal ch s t d)) ∧
  (∀ s d : Fin S.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (S.rankPrefixVal s d)) ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    f.mem.cell (chTailAddr ch.val s.val d.val) = .of .nat (S.chRouteLen ch s d) ∧
    f.mem.cell (chHeadAddr ch.val s.val d.val) = .of .nat (S.chRouteLen ch s d)) ∧
  (∀ p, ¬ IsExtMetaAddr p →
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ sl fld, p ≠ S.slotAddr ch.val s.val d.val sl fld) →
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ r (_ : r < S.chRouteLen ch s d) fld,
      p ≠ S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + r) fld) →
    f.mem.cell p = σ₀.cell p)

theorem extRingLaunch_complete_post (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀)
    {sched : Schedule} {f : Config ExtPC}
    (hRun : Run (extRingLaunch S repairedExtVariant)
      ((extRingLaunch S repairedExtVariant).initial σ₀) sched f)
    (hComp : Complete f) :
    ExtRingPost S σ₀ f := by
  obtain ⟨inv⟩ := extInv_run hInit hRun
  have hSD : ∀ ch s d, inv.sPh ch s d = .done Bool.true := fun ch s d => by
    have hpc := hComp.1 (extSenderGroup ch.val s.val d.val)
    rw [inv.pcS ch s d] at hpc
    exact extSenderPhaseCursor_inj (inv.validS ch s d) trivial hpc
  have hRD : ∀ ch s d, inv.rPh ch s d = .done Bool.true := fun ch s d => by
    have hpc := hComp.1 (extRecvGroup ch.val d.val s.val)
    rw [inv.pcR ch s d] at hpc
    exact extRecvPhaseCursor_inj (inv.validR ch s d) trivial hpc
  refine ⟨fun ch s d k hk fld => ?_, fun ch s d => ?_, fun ch s d t ht => ?_,
    fun s d => ⟨(inv.memRankPrefix s d).trans (hInit.rankPrefix s d).symm, inv.memRankPrefix s d⟩,
    fun ch s d => ⟨?_, ?_⟩, inv.memFrame⟩
  · have := inv.memOut ch s d fld k; rw [hRD ch s d] at this; exact this hk
  · exact inv.memRecvChOff ch s d (by rw [hRD ch s d]; rfl)
  · obtain ⟨idx, hIdx, hGet⟩ := List.mem_iff_getElem.mp ht
    subst hGet
    exact inv.memSendHead ch s d idx hIdx (by rw [hSD ch s d]; exact hIdx)
  · have := inv.memTail ch s d; rw [hSD ch s d] at this; exact this
  · have := inv.memHead ch s d; rw [hRD ch s d] at this; exact this

/-- **Unconditional `ImplementsAll` for `extRingLaunch S repairedExtVariant`.** -/
theorem extRingLaunch_implementsAll (S : ExtRingSchema) (σ₀ : DistState) (hInit : ExtRingInit S σ₀) :
    ImplementsAll (extRingLaunch S repairedExtVariant) σ₀ (ExtRingPost S σ₀) :=
  ⟨⟨extRingLaunch_soundLaunch S repairedExtVariant,
    extRingLaunch_drf S σ₀ hInit,
    extRingLaunch_noFault S σ₀ hInit⟩,
   fun _ _ hRun hComp => extRingLaunch_complete_post S σ₀ hInit hRun hComp⟩

/-! ## 7. Extended K25 (`dispatch_main`) & Extended K26 (`cached_dispatch_main`) S4 Contracts -/

/-- Slot address for extended K25 (`hidden + 1 + 2 * topK` fields per routed token). -/
def extK25SlotAddr (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : Addr :=
  if f.val < E.hidden then chSlotXAddr c s d slot f.val
  else if f.val = E.hidden then chSlotSrcIdxAddr c s d slot
  else
    let n := f.val - (E.hidden + 1)
    if n % 2 = 0 then chSlotTopkIdxAddr c s d slot (n / 2)
    else chSlotTopkWeightAddr c s d slot (n / 2)

/-- Output address for extended K25 (`hidden + 1 + 2 * topK` fields per output row). -/
def extK25OutAddr (E : ExtendedDispatchParams) (d row : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : Addr :=
  if f.val < E.hidden then extRecvXAddr d row f.val
  else if f.val = E.hidden then recvSrcIdxAddr d row
  else
    let n := f.val - (E.hidden + 1)
    if n % 2 = 0 then recvTopkIdxAddr d row (n / 2)
    else recvTopkWeightAddr d row (n / 2)

/-- Exact `MemCell` payload transferred by extended K25 for channel `c`, route `(s, d)`, round `k`,
field `f`. -/
noncomputable def extK25ItemVal (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) (k : Nat) (f : Fin (E.hidden + 1 + 2 * E.topK)) : MemCell :=
  if hk : k < E.chRouteLen c s d then
    let tok := E.chRouteToken c s d k hk
    if hf : f.val < E.hidden then MemCell.real (E.payloadH s tok ⟨f.val, hf⟩)
    else if hf2 : f.val = E.hidden then .of .nat tok.val
    else
      let n := f.val - (E.hidden + 1)
      let j : Fin E.topK := ⟨n / 2, by dsimp only [n]; have := f.isLt; omega⟩
      if n % 2 = 0 then .of .int (E.toDispatchParams.localExpertIdx s tok d j)
      else MemCell.real (E.toDispatchParams.localExpertWeight s tok d j)
  else .of .nat 0

private theorem extK25SlotAddr_space (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : (extK25SlotAddr E c s d slot f).space = .global d := by
  unfold extK25SlotAddr; dsimp only; split_ifs <;> rfl

private theorem extK25OutAddr_space (E : ExtendedDispatchParams) (d row : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : (extK25OutAddr E d row f).space = .global d := by
  unfold extK25OutAddr; dsimp only; split_ifs <;> rfl

private theorem extK25SlotAddr_not_meta (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : ¬ IsExtMetaAddr (extK25SlotAddr E c s d slot f) := by
  unfold extK25SlotAddr IsExtMetaAddr; dsimp only
  split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, chSlotTopkIdxAddr, chSlotTopkWeightAddr]

private theorem extK25OutAddr_not_meta (E : ExtendedDispatchParams) (d row : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : ¬ IsExtMetaAddr (extK25OutAddr E d row f) := by
  unfold extK25OutAddr IsExtMetaAddr; dsimp only
  split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr]

private theorem extK25SlotAddr_ne_outAddr (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) (d' row : Nat) (f' : Fin (E.hidden + 1 + 2 * E.topK)) :
    extK25SlotAddr E c s d slot f ≠ extK25OutAddr E d' row f' := by
  unfold extK25SlotAddr extK25OutAddr; dsimp only
  split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, chSlotTopkIdxAddr, chSlotTopkWeightAddr,
    extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr]

private theorem extK25SlotAddr_inj (E : ExtendedDispatchParams)
    {c₁ s₁ d₁ slot₁ : Nat} {f₁ : Fin (E.hidden + 1 + 2 * E.topK)}
    {c₂ s₂ d₂ slot₂ : Nat} {f₂ : Fin (E.hidden + 1 + 2 * E.topK)}
    (h : extK25SlotAddr E c₁ s₁ d₁ slot₁ f₁ = extK25SlotAddr E c₂ s₂ d₂ slot₂ f₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ ∧ f₁ = f₂ := by
  unfold extK25SlotAddr at h; dsimp only at h
  split_ifs at h
  all_goals
    try simp [chSlotXAddr, chSlotSrcIdxAddr, chSlotTopkIdxAddr, chSlotTopkWeightAddr, Nat.pair_eq_pair] at h
  · exact ⟨h.2.1, h.2.2.1, h.1, h.2.2.2.1, Fin.ext h.2.2.2.2⟩
  · exact ⟨h.2.1, h.2.2.1, h.1, h.2.2.2, Fin.ext (by omega)⟩
  · exact ⟨h.2.1, h.2.2.1, h.1, h.2.2.2.1, Fin.ext (by omega)⟩
  · exact ⟨h.2.1, h.2.2.1, h.1, h.2.2.2.1, Fin.ext (by omega)⟩

private theorem extK25OutAddr_inj (E : ExtendedDispatchParams)
    {d₁ row₁ : Nat} {f₁ : Fin (E.hidden + 1 + 2 * E.topK)}
    {d₂ row₂ : Nat} {f₂ : Fin (E.hidden + 1 + 2 * E.topK)}
    (h : extK25OutAddr E d₁ row₁ f₁ = extK25OutAddr E d₂ row₂ f₂) :
    d₁ = d₂ ∧ row₁ = row₂ ∧ f₁ = f₂ := by
  unfold extK25OutAddr at h; dsimp only at h
  split_ifs at h
  all_goals
    try simp [extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr, Nat.pair_eq_pair] at h
  · exact ⟨h.1, h.2.1, Fin.ext h.2.2⟩
  · exact ⟨h.1, h.2, Fin.ext (by omega)⟩
  · exact ⟨h.1, h.2.1, Fin.ext (by omega)⟩
  · exact ⟨h.1, h.2.1, Fin.ext (by omega)⟩

/-- Extended K25 (`dispatch_main`) instantiation of the multi-channel chunked ring schema. -/
noncomputable def extK25Schema (E : ExtendedDispatchParams) : ExtRingSchema where
  numRanks := E.numRanks
  numChannels := E.numChannels
  hChannels := E.hChannels
  numTokens := E.numTokens
  ringCap := E.ringCap
  hCap := E.hCap
  chunk := E.chunk
  hChunkPos := E.hChunkPos
  hChunkLeCap := E.hChunkLeCap
  numFields := E.hidden + 1 + 2 * E.topK
  chSliceTokens := E.chSliceTokens
  chSlice_nodup := E.chSliceTokens_nodup
  chSlice_disjoint := E.chSliceTokens_disjoint
  sendHeadVal := E.sendHeadVal
  chRouteLen := E.chRouteLen
  chStartVal := E.chStartOffset
  rankPrefixVal := E.toDispatchParams.endOffset
  rankOffsetVal := E.rankOffset
  rankOffset_eq := E.rankOffset_eq_rankPrefix
  slotAddr := extK25SlotAddr E
  outAddr := extK25OutAddr E
  itemVal := extK25ItemVal E
  rowDisjoint := E.chRow_range_disjoint
  slotAddr_space := extK25SlotAddr_space E
  outAddr_space := extK25OutAddr_space E
  slotAddr_not_meta := extK25SlotAddr_not_meta E
  outAddr_not_meta := extK25OutAddr_not_meta E
  slotAddr_ne_outAddr := extK25SlotAddr_ne_outAddr E
  slotAddr_inj := extK25SlotAddr_inj E
  outAddr_inj := extK25OutAddr_inj E

/-- Extended parametric S4 launch for K25 (`dispatch_main`, `DD:270-516`) with multi-channel,
`hidden ≥ 1`, `1 ≤ chunk ≤ ringCap`, `rank_prefix_matrix` read, `recv_channel_offset`, and
`send_head`. -/
noncomputable def extendedDispatchLaunch (E : ExtendedDispatchParams) (v : ExtVariant) :
    Launch ExtPC :=
  extRingLaunch (extK25Schema E) v

/-- Post-K23 initial-state precondition for extended K25 (`dispatch_main`). -/
structure AfterNotifyExtDispatchState (E : ExtendedDispatchParams) (σ : DistState) : Prop where
  numRanksEq : σ.numRanks = E.numRanks
  ringInit : ExtRingInit (extK25Schema E) σ

/-- Concrete witness `DistState` satisfying `AfterNotifyExtDispatchState E`. -/
def witnessExtDispatchState (E : ExtendedDispatchParams) (σ' : DistState) : DistState where
  numRanks := E.numRanks
  cell p :=
    if p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
        p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx" then
      .of .nat 0
    else if p.region = "rank_prefix_matrix" then
      match p.space with
      | .global d =>
        if hd : d < E.numRanks then
          if hs : p.offset < E.numRanks then
            .of .nat (E.toDispatchParams.endOffset ⟨p.offset, hs⟩ ⟨d, hd⟩)
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else σ'.cell p
  context := σ'.context

theorem afterNotifyExtDispatch_satisfiable (E : ExtendedDispatchParams) (σ' : DistState) :
    AfterNotifyExtDispatchState E (witnessExtDispatchState E σ') where
  numRanksEq := rfl
  ringInit :=
    { startOffZero := fun _ _ _ => by simp [witnessExtDispatchState, chStartOff]
      endOffZero := fun _ _ _ => by simp [witnessExtDispatchState, chEndOff]
      tailZero := fun _ _ _ => by simp [witnessExtDispatchState, chTailAddr]
      headZero := fun _ _ _ => by simp [witnessExtDispatchState, chHeadAddr]
      rankPrefix := fun s d => by simp [witnessExtDispatchState, rankPrefixAddr, extK25Schema] }

/-- Exact postcondition of extended K25 (`dispatch_main`) for all complete runs:
1. Frozen `MoEDispatch` holds on `recv_x` across **every hidden coordinate `h : Fin E.hidden`**;
2. `recv_src_idx` carries the exact source token index on every routed row;
3. `recv_topk_idx` and `recv_topk_weights` carry destination-filtered local expert indices/weights;
4. `recv_channel_offset[s, c]` on rank `d` holds `E.chStartOffset c s d`;
5. `send_head[t, d]` on rank `s` holds `E.sendHeadVal (E.tokenChannel t) s t d` (channel-local
   routed index or `-1` for unrouted tokens);
6. `rank_prefix_matrix` is preserved unchanged from `σ₀` (and equals `E.toDispatchParams.endOffset s d`);
7. Every channel `(c, s, d)` has fully drained (`tail = head = E.chRouteLen c s d`). -/
def ExtK25DispatchPost (E : ExtendedDispatchParams) (σ₀ : DistState) (f : Config ExtPC) : Prop :=
  MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
    (extRecvXOfState E.numRanks E.hidden f.mem) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d),
    f.mem.cell (recvSrcIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k)) =
      .of .nat (E.chRouteToken ch s d k hk).val) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (E.chStartOffset ch s d)) ∧
  (∀ s d : Fin E.numRanks, ∀ t : Fin E.numTokens,
    f.mem.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) ∧
  (∀ s d : Fin E.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chTailAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d) ∧
    f.mem.cell (chHeadAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d))

private theorem extK25Post_of_extRingPost (E : ExtendedDispatchParams) (σ₀ : DistState)
    {f : Config ExtPC} (hPost : ExtRingPost (extK25Schema E) σ₀ f) :
    ExtK25DispatchPost E σ₀ f := by
  rcases hPost with ⟨hOut, hRCO, hSH, hRP, hDrain, _⟩
  refine ⟨⟨E.toDispatchParams.rows_assigns, ?_⟩, ?_, ?_, ?_, hRCO, ?_, hRP, hDrain⟩
  · intro d row s t hRow h
    obtain ⟨ch, k, hk, rfl, hTok⟩ := E.rows_eq_some_ch d row s t hRow
    have hCell := hOut ch s d k hk ⟨h.val, by dsimp only [extK25Schema]; omega⟩
    simp only [extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk, dif_pos h.isLt, if_pos h.isLt] at hCell
    simp only [extRecvXOfState, ExtendedDispatchParams.tokensH, hCell, readRealCell_real, hTok]
  · intro ch s d k hk
    have hCell := hOut ch s d k hk ⟨E.hidden, by dsimp only [extK25Schema]; omega⟩
    simp only [extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk, lt_irrefl, ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro ch s d k hk j
    have hCell := hOut ch s d k hk ⟨E.hidden + 1 + 2 * j.val, by dsimp only [extK25Schema]; omega⟩
    have hN1 : ¬ (E.hidden + 1 + 2 * j.val < E.hidden) := by omega
    have hN2 : ¬ (E.hidden + 1 + 2 * j.val = E.hidden) := by omega
    have hSub : E.hidden + 1 + 2 * j.val - (E.hidden + 1) = 2 * j.val := by omega
    have hEv : (2 * j.val) % 2 = 0 := by omega
    have hDv : (2 * j.val) / 2 = j.val := by omega
    simp only [extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk, hN1, hN2, hSub, hEv, hDv,
      ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro ch s d k hk j
    have hCell := hOut ch s d k hk ⟨E.hidden + 1 + (2 * j.val + 1), by dsimp only [extK25Schema]; omega⟩
    have hN1 : ¬ (E.hidden + 1 + (2 * j.val + 1) < E.hidden) := by omega
    have hN2 : ¬ (E.hidden + 1 + (2 * j.val + 1) = E.hidden) := by omega
    have hSub : E.hidden + 1 + (2 * j.val + 1) - (E.hidden + 1) = 2 * j.val + 1 := by omega
    have hOd : ¬ ((2 * j.val + 1) % 2 = 0) := by omega
    have hDv : (2 * j.val + 1) / 2 = j.val := by omega
    simp only [extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk, hN1, hN2, hSub, hOd, hDv,
      ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro s d t
    exact hSH (E.tokenChannel t) s d t ((E.mem_chSliceTokens_iff _ t).mpr rfl)

theorem extendedDispatch_soundLaunch (E : ExtendedDispatchParams) (v : ExtVariant) :
    SoundLaunch (extendedDispatchLaunch E v) :=
  extRingLaunch_soundLaunch (extK25Schema E) v

theorem extendedDispatch_drf (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀) :
    DRF (extendedDispatchLaunch E repairedExtVariant) σ₀ :=
  extRingLaunch_drf (extK25Schema E) σ₀ hAfter.ringInit

theorem extendedDispatch_noFault (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀) :
    ∀ sched f,
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (extendedDispatchLaunch E repairedExtVariant) f :=
  extRingLaunch_noFault (extK25Schema E) σ₀ hAfter.ringInit

theorem extendedDispatch_canComplete (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀) :
    CanCompleteFromEveryPrefix (extendedDispatchLaunch E repairedExtVariant) σ₀ :=
  extRingLaunch_canComplete (extK25Schema E) σ₀ hAfter.ringInit

theorem extendedDispatch_completes (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀) :
    Completes (extendedDispatchLaunch E repairedExtVariant) σ₀ :=
  extRingLaunch_completes (extK25Schema E) σ₀ hAfter.ringInit

theorem extendedDispatch_implementsAll (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀) :
    ImplementsAll (extendedDispatchLaunch E repairedExtVariant) σ₀ (ExtK25DispatchPost E σ₀) := by
  have hBase := extRingLaunch_implementsAll (extK25Schema E) σ₀ hAfter.ringInit
  exact ⟨hBase.1, fun sched f hRun hComp => extK25Post_of_extRingPost E σ₀ (hBase.2 sched f hRun hComp)⟩

/-- **Full extended K25 (`dispatch_main`, `DD:270-516`) S4 correctness theorem.**
Unconditional for all symbolic `numRanks, numChannels ≥ 1, numTokens, hidden ≥ 1, numExperts, topK,
1 ≤ chunk ≤ ringCap, payloadH`. -/
theorem extendedDispatch_correct (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀) :
    SoundLaunch (extendedDispatchLaunch E repairedExtVariant) ∧
    DRF (extendedDispatchLaunch E repairedExtVariant) σ₀ ∧
    (∀ sched f,
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (extendedDispatchLaunch E repairedExtVariant) f) ∧
    CanCompleteFromEveryPrefix (extendedDispatchLaunch E repairedExtVariant) σ₀ ∧
    Completes (extendedDispatchLaunch E repairedExtVariant) σ₀ ∧
    ImplementsAll (extendedDispatchLaunch E repairedExtVariant) σ₀ (ExtK25DispatchPost E σ₀) :=
  ⟨extendedDispatch_soundLaunch E repairedExtVariant,
   extendedDispatch_drf E σ₀ hAfter,
   extendedDispatch_noFault E σ₀ hAfter,
   extendedDispatch_canComplete E σ₀ hAfter,
   extendedDispatch_completes E σ₀ hAfter,
   extendedDispatch_implementsAll E σ₀ hAfter⟩

/-! ### Extended K26 (`cached_dispatch_main`, `DD:547-747`) -/

/-- Slot address for extended K26 (`hidden + 1` fields only: `recv_x` and `recv_src_idx`). -/
def extK26SlotAddr (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1)) : Addr :=
  if f.val < E.hidden then chSlotXAddr c s d slot f.val
  else chSlotSrcIdxAddr c s d slot

/-- Output address for extended K26 (`hidden + 1` fields only: `recv_x` and `recv_src_idx`). -/
def extK26OutAddr (E : ExtendedDispatchParams) (d row : Nat)
    (f : Fin (E.hidden + 1)) : Addr :=
  if f.val < E.hidden then extRecvXAddr d row f.val
  else recvSrcIdxAddr d row

noncomputable def extK26ItemVal (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) (k : Nat) (f : Fin (E.hidden + 1)) : MemCell :=
  if hk : k < E.chRouteLen c s d then
    let tok := E.chRouteToken c s d k hk
    if hf : f.val < E.hidden then MemCell.real (E.payloadH s tok ⟨f.val, hf⟩)
    else .of .nat tok.val
  else .of .nat 0

private theorem extK26SlotAddr_space (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1)) : (extK26SlotAddr E c s d slot f).space = .global d := by
  unfold extK26SlotAddr; split_ifs <;> rfl

private theorem extK26OutAddr_space (E : ExtendedDispatchParams) (d row : Nat)
    (f : Fin (E.hidden + 1)) : (extK26OutAddr E d row f).space = .global d := by
  unfold extK26OutAddr; split_ifs <;> rfl

private theorem extK26SlotAddr_not_meta (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1)) : ¬ IsExtMetaAddr (extK26SlotAddr E c s d slot f) := by
  unfold extK26SlotAddr IsExtMetaAddr; split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr]

private theorem extK26OutAddr_not_meta (E : ExtendedDispatchParams) (d row : Nat)
    (f : Fin (E.hidden + 1)) : ¬ IsExtMetaAddr (extK26OutAddr E d row f) := by
  unfold extK26OutAddr IsExtMetaAddr; split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr]

private theorem extK26SlotAddr_ne_outAddr (E : ExtendedDispatchParams) (c s d slot : Nat)
    (f : Fin (E.hidden + 1)) (d' row : Nat) (f' : Fin (E.hidden + 1)) :
    extK26SlotAddr E c s d slot f ≠ extK26OutAddr E d' row f' := by
  unfold extK26SlotAddr extK26OutAddr
  split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, extRecvXAddr, recvSrcIdxAddr]

private theorem extK26SlotAddr_inj (E : ExtendedDispatchParams)
    {c₁ s₁ d₁ slot₁ : Nat} {f₁ : Fin (E.hidden + 1)}
    {c₂ s₂ d₂ slot₂ : Nat} {f₂ : Fin (E.hidden + 1)}
    (h : extK26SlotAddr E c₁ s₁ d₁ slot₁ f₁ = extK26SlotAddr E c₂ s₂ d₂ slot₂ f₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ ∧ f₁ = f₂ := by
  unfold extK26SlotAddr at h
  split_ifs at h with h1 h2 h3
  all_goals try simp [chSlotXAddr, chSlotSrcIdxAddr, Nat.pair_eq_pair] at h
  · exact ⟨h.2.1, h.2.2.1, h.1, h.2.2.2.1, Fin.ext h.2.2.2.2⟩
  · exact ⟨h.2.1, h.2.2.1, h.1, h.2.2.2, Fin.ext (by have := f₁.isLt; have := f₂.isLt; omega)⟩

private theorem extK26OutAddr_inj (E : ExtendedDispatchParams)
    {d₁ row₁ : Nat} {f₁ : Fin (E.hidden + 1)}
    {d₂ row₂ : Nat} {f₂ : Fin (E.hidden + 1)}
    (h : extK26OutAddr E d₁ row₁ f₁ = extK26OutAddr E d₂ row₂ f₂) :
    d₁ = d₂ ∧ row₁ = row₂ ∧ f₁ = f₂ := by
  unfold extK26OutAddr at h
  split_ifs at h with h1 h2 h3
  all_goals try simp [extRecvXAddr, recvSrcIdxAddr, Nat.pair_eq_pair] at h
  · exact ⟨h.1, h.2.1, Fin.ext h.2.2⟩
  · exact ⟨h.1, h.2, Fin.ext (by have := f₁.isLt; have := f₂.isLt; omega)⟩

/-- Extended K26 (`cached_dispatch_main`) instantiation of the multi-channel chunked ring schema. -/
noncomputable def extK26Schema (E : ExtendedDispatchParams) : ExtRingSchema where
  numRanks := E.numRanks
  numChannels := E.numChannels
  hChannels := E.hChannels
  numTokens := E.numTokens
  ringCap := E.ringCap
  hCap := E.hCap
  chunk := E.chunk
  hChunkPos := E.hChunkPos
  hChunkLeCap := E.hChunkLeCap
  numFields := E.hidden + 1
  chSliceTokens := E.chSliceTokens
  chSlice_nodup := E.chSliceTokens_nodup
  chSlice_disjoint := E.chSliceTokens_disjoint
  sendHeadVal := E.sendHeadVal
  chRouteLen := E.chRouteLen
  chStartVal := E.chStartOffset
  rankPrefixVal := E.toDispatchParams.endOffset
  rankOffsetVal := E.rankOffset
  rankOffset_eq := E.rankOffset_eq_rankPrefix
  slotAddr := extK26SlotAddr E
  outAddr := extK26OutAddr E
  itemVal := extK26ItemVal E
  rowDisjoint := E.chRow_range_disjoint
  slotAddr_space := extK26SlotAddr_space E
  outAddr_space := extK26OutAddr_space E
  slotAddr_not_meta := extK26SlotAddr_not_meta E
  outAddr_not_meta := extK26OutAddr_not_meta E
  slotAddr_ne_outAddr := extK26SlotAddr_ne_outAddr E
  slotAddr_inj := extK26SlotAddr_inj E
  outAddr_inj := extK26OutAddr_inj E

/-- Extended parametric S4 launch for K26 (`cached_dispatch_main`, `DD:547-747`). -/
noncomputable def extendedCachedDispatchLaunch (E : ExtendedDispatchParams) (v : ExtVariant) :
    Launch ExtPC :=
  extRingLaunch (extK26Schema E) v

/-- Post-K24 cached initial-state precondition for extended K26 (`cached_dispatch_main`). -/
structure AfterNotifyExtCachedDispatchState (E : ExtendedDispatchParams) (σ : DistState) : Prop where
  numRanksEq : σ.numRanks = E.numRanks
  ringInit : ExtRingInit (extK26Schema E) σ
  cachedRecvTopkIdx : ∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    σ.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)
  cachedRecvTopkWeight : ∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    σ.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)

/-- Concrete witness `DistState` satisfying `AfterNotifyExtCachedDispatchState E`. -/
noncomputable def witnessExtCachedDispatchState (E : ExtendedDispatchParams) (σ' : DistState) :
    DistState where
  numRanks := E.numRanks
  cell p :=
    if p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
        p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx" then
      .of .nat 0
    else if p.region = "rank_prefix_matrix" then
      match p.space with
      | .global d =>
        if hd : d < E.numRanks then
          if hs : p.offset < E.numRanks then
            .of .nat (E.toDispatchParams.endOffset ⟨p.offset, hs⟩ ⟨d, hd⟩)
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else if p.region = "recv_topk_idx" then
      match p.space with
      | .global d =>
        if hd : d < E.numRanks then
          let rj := Nat.unpair p.offset
          if hj : rj.2 < E.topK then
            match E.toDispatchParams.rows ⟨d, hd⟩ rj.1 with
            | some (s, t) => .of .int (E.toDispatchParams.localExpertIdx s t ⟨d, hd⟩ ⟨rj.2, hj⟩)
            | none => σ'.cell p
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else if p.region = "recv_topk_weights" then
      match p.space with
      | .global d =>
        if hd : d < E.numRanks then
          let rj := Nat.unpair p.offset
          if hj : rj.2 < E.topK then
            match E.toDispatchParams.rows ⟨d, hd⟩ rj.1 with
            | some (s, t) => MemCell.real (E.toDispatchParams.localExpertWeight s t ⟨d, hd⟩ ⟨rj.2, hj⟩)
            | none => σ'.cell p
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else σ'.cell p
  context := σ'.context

theorem afterNotifyExtCachedDispatch_satisfiable (E : ExtendedDispatchParams) (σ' : DistState) :
    AfterNotifyExtCachedDispatchState E (witnessExtCachedDispatchState E σ') where
  numRanksEq := rfl
  ringInit :=
    { startOffZero := fun _ _ _ => by simp [witnessExtCachedDispatchState, chStartOff]
      endOffZero := fun _ _ _ => by simp [witnessExtCachedDispatchState, chEndOff]
      tailZero := fun _ _ _ => by simp [witnessExtCachedDispatchState, chTailAddr]
      headZero := fun _ _ _ => by simp [witnessExtCachedDispatchState, chHeadAddr]
      rankPrefix := fun s d => by simp [witnessExtCachedDispatchState, rankPrefixAddr, extK26Schema] }
  cachedRecvTopkIdx ch s d k hk j := by
    obtain ⟨hG, hTok⟩ := E.chRouteToken_eq_global ch s d k hk
    have hRow := E.toDispatchParams.rows_at s d (E.chStartOffset ch s d + k) hG
    rw [hTok] at hRow
    have hAdd : E.rankOffset s d + E.chStartOffset ch s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset ch s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    simp [witnessExtCachedDispatchState, recvTopkIdxAddr, d.isLt, j.isLt, Nat.unpair_pair, hAdd, hRow]
  cachedRecvTopkWeight ch s d k hk j := by
    obtain ⟨hG, hTok⟩ := E.chRouteToken_eq_global ch s d k hk
    have hRow := E.toDispatchParams.rows_at s d (E.chStartOffset ch s d + k) hG
    rw [hTok] at hRow
    have hAdd : E.rankOffset s d + E.chStartOffset ch s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset ch s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    simp [witnessExtCachedDispatchState, recvTopkWeightAddr, d.isLt, j.isLt, Nat.unpair_pair, hAdd, hRow]

/-- Exact postcondition of extended K26 (`cached_dispatch_main`) for all complete runs:
fresh `MoEDispatch` across every hidden coordinate `h : Fin E.hidden`, exact `recv_src_idx`,
`recv_channel_offset`, `send_head`, drained channels, AND explicit frame preservation of cached
`recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix`. -/
def ExtK26CachedDispatchPost (E : ExtendedDispatchParams) (σ₀ : DistState) (f : Config ExtPC) : Prop :=
  MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
    (extRecvXOfState E.numRanks E.hidden f.mem) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d),
    f.mem.cell (recvSrcIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k)) =
      .of .nat (E.chRouteToken ch s d k hk).val) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      σ₀.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) ∧
    f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      σ₀.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) ∧
    f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (E.chStartOffset ch s d)) ∧
  (∀ s d : Fin E.numRanks, ∀ t : Fin E.numTokens,
    f.mem.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) ∧
  (∀ s d : Fin E.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chTailAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d) ∧
    f.mem.cell (chHeadAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d))

private theorem extK26Post_of_extRingPost (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) {f : Config ExtPC}
    (hPost : ExtRingPost (extK26Schema E) σ₀ f) :
    ExtK26CachedDispatchPost E σ₀ f := by
  rcases hPost with ⟨hOut, hRCO, hSH, hRP, hDrain, hFrame⟩
  refine ⟨⟨E.toDispatchParams.rows_assigns, ?_⟩, ?_, ?_, ?_, hRCO, ?_, hRP, hDrain⟩
  · intro d row s t hRow h
    obtain ⟨ch, k, hk, rfl, hTok⟩ := E.rows_eq_some_ch d row s t hRow
    have hCell := hOut ch s d k hk ⟨h.val, by dsimp only [extK26Schema]; omega⟩
    simp only [extK26Schema, extK26OutAddr, extK26ItemVal, dif_pos hk, dif_pos h.isLt, if_pos h.isLt] at hCell
    simp only [extRecvXOfState, ExtendedDispatchParams.tokensH, hCell, readRealCell_real, hTok]
  · intro ch s d k hk
    have hCell := hOut ch s d k hk ⟨E.hidden, by dsimp only [extK26Schema]; omega⟩
    simp only [extK26Schema, extK26OutAddr, extK26ItemVal, dif_pos hk, lt_irrefl, ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro ch s d k hk j
    have hEq : f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        σ₀.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) := by
      apply hFrame
      · simp [IsExtMetaAddr, recvTopkIdxAddr]
      · intro c' s' d' sl fld
        unfold extK26Schema extK26SlotAddr; dsimp only; split_ifs <;> simp [recvTopkIdxAddr, chSlotXAddr, chSlotSrcIdxAddr]
      · intro c' s' d' r _ fld
        unfold extK26Schema extK26OutAddr; dsimp only; split_ifs <;> simp [recvTopkIdxAddr, extRecvXAddr, recvSrcIdxAddr]
    exact ⟨hEq, hEq.trans (hAfter.cachedRecvTopkIdx ch s d k hk j)⟩
  · intro ch s d k hk j
    have hEq : f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        σ₀.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) := by
      apply hFrame
      · simp [IsExtMetaAddr, recvTopkWeightAddr]
      · intro c' s' d' sl fld
        unfold extK26Schema extK26SlotAddr; dsimp only; split_ifs <;> simp [recvTopkWeightAddr, chSlotXAddr, chSlotSrcIdxAddr]
      · intro c' s' d' r _ fld
        unfold extK26Schema extK26OutAddr; dsimp only; split_ifs <;> simp [recvTopkWeightAddr, extRecvXAddr, recvSrcIdxAddr]
    exact ⟨hEq, hEq.trans (hAfter.cachedRecvTopkWeight ch s d k hk j)⟩
  · intro s d t
    exact hSH (E.tokenChannel t) s d t ((E.mem_chSliceTokens_iff _ t).mpr rfl)

theorem extendedCachedDispatch_soundLaunch (E : ExtendedDispatchParams) (v : ExtVariant) :
    SoundLaunch (extendedCachedDispatchLaunch E v) :=
  extRingLaunch_soundLaunch (extK26Schema E) v

theorem extendedCachedDispatch_drf (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) :
    DRF (extendedCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  extRingLaunch_drf (extK26Schema E) σ₀ hAfter.ringInit

theorem extendedCachedDispatch_noFault (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) :
    ∀ sched f,
      Run (extendedCachedDispatchLaunch E repairedExtVariant)
        ((extendedCachedDispatchLaunch E repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (extendedCachedDispatchLaunch E repairedExtVariant) f :=
  extRingLaunch_noFault (extK26Schema E) σ₀ hAfter.ringInit

theorem extendedCachedDispatch_canComplete (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) :
    CanCompleteFromEveryPrefix (extendedCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  extRingLaunch_canComplete (extK26Schema E) σ₀ hAfter.ringInit

theorem extendedCachedDispatch_completes (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) :
    Completes (extendedCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  extRingLaunch_completes (extK26Schema E) σ₀ hAfter.ringInit

theorem extendedCachedDispatch_implementsAll (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) :
    ImplementsAll (extendedCachedDispatchLaunch E repairedExtVariant) σ₀
      (ExtK26CachedDispatchPost E σ₀) := by
  have hBase := extRingLaunch_implementsAll (extK26Schema E) σ₀ hAfter.ringInit
  exact ⟨hBase.1, fun sched f hRun hComp => extK26Post_of_extRingPost E σ₀ hAfter (hBase.2 sched f hRun hComp)⟩

/-- **Full extended K26 (`cached_dispatch_main`, `DD:547-747`) S4 correctness theorem.** -/
theorem extendedCachedDispatch_correct (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀) :
    SoundLaunch (extendedCachedDispatchLaunch E repairedExtVariant) ∧
    DRF (extendedCachedDispatchLaunch E repairedExtVariant) σ₀ ∧
    (∀ sched f,
      Run (extendedCachedDispatchLaunch E repairedExtVariant)
        ((extendedCachedDispatchLaunch E repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (extendedCachedDispatchLaunch E repairedExtVariant) f) ∧
    CanCompleteFromEveryPrefix (extendedCachedDispatchLaunch E repairedExtVariant) σ₀ ∧
    Completes (extendedCachedDispatchLaunch E repairedExtVariant) σ₀ ∧
    ImplementsAll (extendedCachedDispatchLaunch E repairedExtVariant) σ₀
      (ExtK26CachedDispatchPost E σ₀) :=
  ⟨extendedCachedDispatch_soundLaunch E repairedExtVariant,
   extendedCachedDispatch_drf E σ₀ hAfter,
   extendedCachedDispatch_noFault E σ₀ hAfter,
   extendedCachedDispatch_canComplete E σ₀ hAfter,
   extendedCachedDispatch_completes E σ₀ hAfter,
   extendedCachedDispatch_implementsAll E σ₀ hAfter⟩

/-! ## 8. Specialization Theorems (`numChannels = 1`, `hidden = 1`, `chunk = 1`) -/

/-- **Specialization theorem (K25):** at `numChannels = 1, hidden = 1, chunk = 1`
(`E = ExtendedDispatchParams.ofDispatchParams P`), every complete run of `extendedDispatchLaunch`
recovers `DispatchParams`'s exact frozen `MoEDispatch` and all K25 output buffers (`recv_src_idx`,
`recv_topk_idx`, `recv_topk_weights`, `rank_prefix_matrix`), plus channel-0 drain and `send_head`. -/
theorem extK25_specialization_recovers_dispatch (P : DispatchParams) (σ₀ : DistState)
    {f : Config ExtPC}
    (hPost : ExtK25DispatchPost (ExtendedDispatchParams.ofDispatchParams P) σ₀ f) :
    MoEDispatch P.routing P.rows P.tokens
      (fun d i => readRealCell (f.mem.cell (extRecvXAddr d.val i.1 0))) ∧
    (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d),
      f.mem.cell (recvSrcIdxAddr d.val (P.startOffset s d + k)) = .of .nat (P.routeToken s d k hk).val) ∧
    (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
        .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j)) ∧
    (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
        MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)) ∧
    (∀ s d : Fin P.numRanks,
      f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
      f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d)) ∧
    (∀ s d : Fin P.numRanks,
      f.mem.cell (chTailAddr 0 s.val d.val) = .of .nat (P.routeLen s d) ∧
      f.mem.cell (chHeadAddr 0 s.val d.val) = .of .nat (P.routeLen s d)) := by
  let E := ExtendedDispatchParams.ofDispatchParams P
  let c0 : Fin E.numChannels := ⟨0, Nat.zero_lt_one⟩
  have hLen := ExtendedDispatchParams.ofDispatchParams_chRouteLen P
  have hSt0 := ExtendedDispatchParams.ofDispatchParams_chStartOffset P
  have hTokEq : ∀ (s d : Fin P.numRanks) (k : Nat) (hk : k < P.routeLen s d)
      (hk' : k < E.chRouteLen c0 s d), E.chRouteToken c0 s d k hk' = P.routeToken s d k hk := by
    intro s d k hk hk'
    obtain ⟨hG, hEq⟩ := E.chRouteToken_eq_global c0 s d k hk'
    rw [← hEq]; unfold DispatchParams.routeToken; congr 1
    rw [hSt0 s d, Nat.zero_add]
  rcases hPost with ⟨hMoE, hSrc, hIdx, hW, _, _, hRP, hDr⟩
  refine ⟨⟨hMoE.1, fun d row s t hr _ => hMoE.2 d row s t hr ⟨0, Nat.zero_lt_one⟩⟩,
    ?_, ?_, ?_, hRP, ?_⟩
  · intro s d k hk
    have hk' : k < E.chRouteLen c0 s d := (hLen s d).symm ▸ hk
    have h := hSrc c0 s d k hk'
    simpa [E, ExtendedDispatchParams.rankOffset, hSt0 s d, hTokEq s d k hk hk'] using h
  · intro s d k hk j
    have hk' : k < E.chRouteLen c0 s d := (hLen s d).symm ▸ hk
    have h := hIdx c0 s d k hk' j
    simpa [E, ExtendedDispatchParams.rankOffset, hSt0 s d, hTokEq s d k hk hk'] using h
  · intro s d k hk j
    have hk' : k < E.chRouteLen c0 s d := (hLen s d).symm ▸ hk
    have h := hW c0 s d k hk' j
    simpa [E, ExtendedDispatchParams.rankOffset, hSt0 s d, hTokEq s d k hk hk'] using h
  · intro s d
    have h := hDr c0 s d
    exact ⟨h.1.trans (congrArg (MemCell.of .nat) (hLen s d)), h.2.trans (congrArg (MemCell.of .nat) (hLen s d))⟩

/-- **Specialization theorem (K26):** at `numChannels = 1, hidden = 1, chunk = 1`, every complete
run of `extendedCachedDispatchLaunch` recovers `DispatchParams`'s exact frozen `MoEDispatch`,
`recv_src_idx`, and cached `recv_topk_idx` / `recv_topk_weights` / `rank_prefix_matrix` frame
preservation. -/
theorem extK26_specialization_recovers_cachedDispatch (P : DispatchParams) (σ₀ : DistState)
    {f : Config ExtPC}
    (hPost : ExtK26CachedDispatchPost (ExtendedDispatchParams.ofDispatchParams P) σ₀ f) :
    MoEDispatch P.routing P.rows P.tokens
      (fun d i => readRealCell (f.mem.cell (extRecvXAddr d.val i.1 0))) ∧
    (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d),
      f.mem.cell (recvSrcIdxAddr d.val (P.startOffset s d + k)) = .of .nat (P.routeToken s d k hk).val) ∧
    (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
        σ₀.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) ∧
      f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
        .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j)) ∧
    (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
        σ₀.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) ∧
      f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
        MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)) ∧
    (∀ s d : Fin P.numRanks,
      f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
      f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d)) ∧
    (∀ s d : Fin P.numRanks,
      f.mem.cell (chTailAddr 0 s.val d.val) = .of .nat (P.routeLen s d) ∧
      f.mem.cell (chHeadAddr 0 s.val d.val) = .of .nat (P.routeLen s d)) := by
  let E := ExtendedDispatchParams.ofDispatchParams P
  let c0 : Fin E.numChannels := ⟨0, Nat.zero_lt_one⟩
  have hLen := ExtendedDispatchParams.ofDispatchParams_chRouteLen P
  have hSt0 := ExtendedDispatchParams.ofDispatchParams_chStartOffset P
  have hTokEq : ∀ (s d : Fin P.numRanks) (k : Nat) (hk : k < P.routeLen s d)
      (hk' : k < E.chRouteLen c0 s d), E.chRouteToken c0 s d k hk' = P.routeToken s d k hk := by
    intro s d k hk hk'
    obtain ⟨hG, hEq⟩ := E.chRouteToken_eq_global c0 s d k hk'
    rw [← hEq]; unfold DispatchParams.routeToken; congr 1
    rw [hSt0 s d, Nat.zero_add]
  rcases hPost with ⟨hMoE, hSrc, hIdx, hW, _, _, hRP, hDr⟩
  refine ⟨⟨hMoE.1, fun d row s t hr _ => hMoE.2 d row s t hr ⟨0, Nat.zero_lt_one⟩⟩,
    ?_, ?_, ?_, hRP, ?_⟩
  · intro s d k hk
    have hk' : k < E.chRouteLen c0 s d := (hLen s d).symm ▸ hk
    have h := hSrc c0 s d k hk'
    simpa [E, ExtendedDispatchParams.rankOffset, hSt0 s d, hTokEq s d k hk hk'] using h
  · intro s d k hk j
    have hk' : k < E.chRouteLen c0 s d := (hLen s d).symm ▸ hk
    have h := hIdx c0 s d k hk' j
    simpa [E, ExtendedDispatchParams.rankOffset, hSt0 s d, hTokEq s d k hk hk'] using h
  · intro s d k hk j
    have hk' : k < E.chRouteLen c0 s d := (hLen s d).symm ▸ hk
    have h := hW c0 s d k hk' j
    simpa [E, ExtendedDispatchParams.rankOffset, hSt0 s d, hTokEq s d k hk hk'] using h
  · intro s d
    have h := hDr c0 s d
    exact ⟨h.1.trans (congrArg (MemCell.of .nat) (hLen s d)), h.2.trans (congrArg (MemCell.of .nat) (hLen s d))⟩

/-! ## 9. Single-Change Negative Controls for Newly Modeled Mechanisms -/

/-- Helper: corrupting `rank_prefix_matrix[s₀ - 1, d₀]` to `badOff` above all valid destination rows
produces an `ExtRingSchema` with the **identical** S4 `Launch` (`rfl`) whose output rows shift
rank `s₀`'s rows to `badOff + chStart + k`, leaving `trueRow = rankOffset s₀ d₀ + chStart c₀ s₀ d₀`
untouched and directly breaking `ImplementsAll` against frozen `MoEDispatch`. -/
private def corruptRankPrefixSchema (S : ExtRingSchema) (s₀ d₀ : Fin S.numRanks)
    (hs₀ : 0 < s₀.val) (badOff : Nat)
    (hDisjBad : ∀ (c₁ c₂ : Fin S.numChannels) (s₁ : Fin S.numRanks) {k₁ k₂ : Nat},
      s₁ ≠ s₀ → k₁ < S.chRouteLen c₁ s₁ d₀ → k₂ < S.chRouteLen c₂ s₀ d₀ →
      S.rankOffsetVal s₁ d₀ + S.chStartVal c₁ s₁ d₀ + k₁ < badOff) : ExtRingSchema where
  numRanks := S.numRanks
  numChannels := S.numChannels
  hChannels := S.hChannels
  numTokens := S.numTokens
  ringCap := S.ringCap
  hCap := S.hCap
  chunk := S.chunk
  hChunkPos := S.hChunkPos
  hChunkLeCap := S.hChunkLeCap
  numFields := S.numFields
  chSliceTokens := S.chSliceTokens
  chSlice_nodup := S.chSlice_nodup
  chSlice_disjoint := S.chSlice_disjoint
  sendHeadVal := S.sendHeadVal
  chRouteLen := S.chRouteLen
  chStartVal := S.chStartVal
  rankPrefixVal s d := if s.val = s₀.val - 1 ∧ d = d₀ then badOff else S.rankPrefixVal s d
  rankOffsetVal s d := if s = s₀ ∧ d = d₀ then badOff else S.rankOffsetVal s d
  rankOffset_eq s d := by
    by_cases hsd : s = s₀ ∧ d = d₀
    · rcases hsd with ⟨rfl, rfl⟩
      simp [hs₀]
    · rw [if_neg hsd, S.rankOffset_eq s d]
      split_ifs with hs hprev
      · exfalso
        have hp1 : s.val - 1 = s₀.val - 1 := hprev.1
        have hSEq : s = s₀ := Fin.ext (by omega)
        exact hsd ⟨hSEq, hprev.2⟩
      · rfl
      · rfl
  slotAddr := S.slotAddr
  outAddr := S.outAddr
  itemVal := S.itemVal
  rowDisjoint d c₁ c₂ s₁ s₂ k₁ k₂ hk₁ hk₂ hEq := by
    by_cases hd : d = d₀
    · subst hd
      by_cases hs1 : s₁ = s₀ <;> by_cases hs2 : s₂ = s₀
      · simp only [hs1, hs2, and_self, ↓reduceIte] at hEq
        have h0 := S.rowDisjoint d c₁ c₂ s₁ s₂ hk₁ hk₂ (by rw [hs1, hs2]; omega)
        exact ⟨h0.1, by rw [hs1, hs2], h0.2.2⟩
      · subst hs1; simp only [hs2, and_self, false_and, ↓reduceIte] at hEq
        have hLt := hDisjBad c₂ c₁ s₂ hs2 hk₂ hk₁
        omega
      · subst hs2; simp only [hs1, and_self, false_and, ↓reduceIte] at hEq
        have hLt := hDisjBad c₁ c₂ s₁ hs1 hk₁ hk₂
        omega
      · simp only [hs1, hs2, false_and, ↓reduceIte] at hEq
        exact S.rowDisjoint d c₁ c₂ s₁ s₂ hk₁ hk₂ hEq
    · simp only [hd, and_false, ↓reduceIte] at hEq
      exact S.rowDisjoint d c₁ c₂ s₁ s₂ hk₁ hk₂ hEq
  slotAddr_space := S.slotAddr_space
  outAddr_space := S.outAddr_space
  slotAddr_not_meta := S.slotAddr_not_meta
  outAddr_not_meta := S.outAddr_not_meta
  slotAddr_ne_outAddr := S.slotAddr_ne_outAddr
  slotAddr_inj := S.slotAddr_inj
  outAddr_inj := S.outAddr_inj

private theorem corruptRankPrefixSchema_launch_eq (S : ExtRingSchema) (s₀ d₀ : Fin S.numRanks)
    (hs₀ : 0 < s₀.val) (badOff : Nat) (hDisjBad) (v : ExtVariant) :
    extRingLaunch (corruptRankPrefixSchema S s₀ d₀ hs₀ badOff hDisjBad) v = extRingLaunch S v :=
  rfl

/-- **Negative control (extended K25) — corrupted `rank_prefix_matrix` breaks `MoEDispatch`:**
mutating ONLY `rank_prefix_matrix[s₀ - 1, d₀]` (for any `s₀ > 0` with a routed token on channel
`c₀`) to a value `badOff` strictly above `d₀`'s total valid row range causes `extendedDispatchLaunch`
to write `s₀`'s rows to the shifted addresses while leaving the expected row untouched at its
sentinel value, breaking `ImplementsAll` against frozen `MoEDispatch`. -/
theorem neg_ext_k25_corruptRankPrefix_breaks_moeDispatch (E : ExtendedDispatchParams)
    (σ₀ : DistState) (hAfter : AfterNotifyExtDispatchState E σ₀)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks) (hs₀ : 0 < s₀.val)
    (hPos : 0 < E.chRouteLen c₀ s₀ d₀) (badOff : Nat)
    (hBadHi : ∀ (c₁ : Fin E.numChannels) (s₁ : Fin E.numRanks) {k₁ : Nat},
      k₁ < E.chRouteLen c₁ s₁ d₀ → E.rankOffset s₁ d₀ + E.chStartOffset c₁ s₁ d₀ + k₁ < badOff)
    (hSent : readRealCell (σ₀.cell (extRecvXAddr d₀.val (E.rankOffset s₀ d₀ + E.chStartOffset c₀ s₀ d₀) 0)) ≠
      E.payloadH s₀ (E.chRouteToken c₀ s₀ d₀ 0 hPos) ⟨0, E.hHidden⟩) :
    ¬ ImplementsAll (extendedDispatchLaunch E repairedExtVariant)
        (σ₀.putCell (rankPrefixAddr (s₀.val - 1) d₀.val) (.of .nat badOff))
        (fun f => MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
          (extRecvXOfState E.numRanks E.hidden f.mem)) := by
  intro hImpl
  let S := extK25Schema E
  let σBad := σ₀.putCell (rankPrefixAddr (s₀.val - 1) d₀.val) (.of .nat badOff)
  let SBad := corruptRankPrefixSchema S s₀ d₀ hs₀ badOff (fun c₁ _ s₁ _ _ _ hk₁ _ => hBadHi c₁ s₁ hk₁)
  have hInitBad : ExtRingInit SBad σBad :=
    { startOffZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chStartOff, rankPrefixAddr])]
        exact hAfter.ringInit.startOffZero c s d
      endOffZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chEndOff, rankPrefixAddr])]
        exact hAfter.ringInit.endOffZero c s d
      tailZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, rankPrefixAddr])]
        exact hAfter.ringInit.tailZero c s d
      headZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, rankPrefixAddr])]
        exact hAfter.ringInit.headZero c s d
      rankPrefix := fun s d => by
        dsimp only [SBad, corruptRankPrefixSchema, σBad]
        split_ifs with h
        · rcases h with ⟨hsEq, hdEq⟩
          rw [hsEq, hdEq]; exact DistState.cell_putCell _ _ _
        · rw [DistState.cell_putCell_ne _ (fun hq => by
            simp [rankPrefixAddr] at hq; exact h ⟨hq.2, Fin.ext hq.1⟩)]
          exact hAfter.ringInit.rankPrefix s d }
  obtain ⟨sched, f, hRunBad, hComp, _⟩ := extRingLaunch_completes SBad σBad hInitBad
  have hPostBad := extRingLaunch_complete_post SBad σBad hInitBad hRunBad hComp
  have hRunOrig : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial σBad) sched f := hRunBad
  have hMoE := hImpl.2 sched f hRunOrig hComp
  let trueRow := E.rankOffset s₀ d₀ + E.chStartOffset c₀ s₀ d₀
  have hOut0 : extRecvXAddr d₀.val trueRow 0 = extK25OutAddr E d₀.val trueRow ⟨0, by have := E.hHidden; omega⟩ := by
    simp [extK25OutAddr, show 0 < E.hidden by have := E.hHidden; omega]
  have hFrameCell : f.mem.cell (extRecvXAddr d₀.val trueRow 0) = σBad.cell (extRecvXAddr d₀.val trueRow 0) := by
    apply hPostBad.2.2.2.2.2
    · simp [IsExtMetaAddr, extRecvXAddr]
    · intro c s d sl fld
      rw [hOut0]; exact (extK25SlotAddr_ne_outAddr E c s d sl fld d₀.val trueRow ⟨0, by have := E.hHidden; omega⟩).symm
    · intro c s d r hr fld hEq
      rw [hOut0] at hEq
      obtain ⟨hdEq, hRowEq, _⟩ := extK25OutAddr_inj E hEq
      have hd' : d = d₀ := Fin.ext hdEq.symm
      dsimp only [SBad, corruptRankPrefixSchema, S, extK25Schema] at hRowEq hr
      rw [hd'] at hRowEq hr
      by_cases hs : s = s₀
      · rw [if_pos ⟨hs, rfl⟩] at hRowEq
        have hLt := hBadHi c₀ s₀ hPos
        dsimp only [trueRow] at hRowEq; omega
      · rw [if_neg (fun h' => hs h'.1)] at hRowEq
        have hDisj := E.chRow_range_disjoint d₀ c₀ c s₀ s hPos hr (by dsimp only [trueRow] at hRowEq; omega)
        exact hs hDisj.2.1.symm
  have hBadCell : σBad.cell (extRecvXAddr d₀.val trueRow 0) = σ₀.cell (extRecvXAddr d₀.val trueRow 0) :=
    DistState.cell_putCell_ne _ (by simp [extRecvXAddr, rankPrefixAddr]) _
  obtain ⟨hG, hTokG⟩ := E.chRouteToken_eq_global c₀ s₀ d₀ 0 hPos
  have hRowAssign : E.toDispatchParams.rows d₀ trueRow = some (s₀, E.chRouteToken c₀ s₀ d₀ 0 hPos) := by
    have hAt := E.toDispatchParams.rows_at s₀ d₀ (E.chStartOffset c₀ s₀ d₀ + 0) hG
    rw [hTokG] at hAt
    have hAdd : trueRow = E.toDispatchParams.startOffset s₀ d₀ + (E.chStartOffset c₀ s₀ d₀ + 0) := by
      dsimp only [trueRow, ExtendedDispatchParams.rankOffset]; omega
    rwa [hAdd]
  have hEqVal := hMoE.2 d₀ trueRow s₀ (E.chRouteToken c₀ s₀ d₀ 0 hPos) hRowAssign ⟨0, E.hHidden⟩
  simp only [extRecvXOfState, ExtendedDispatchParams.tokensH, hFrameCell, hBadCell] at hEqVal
  exact hSent hEqVal

/-- **Negative control (extended K26) — corrupted `rank_prefix_matrix` breaks `MoEDispatch`.** -/
theorem neg_ext_k26_corruptRankPrefix_breaks_moeDispatch (E : ExtendedDispatchParams)
    (σ₀ : DistState) (hAfter : AfterNotifyExtCachedDispatchState E σ₀)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks) (hs₀ : 0 < s₀.val)
    (hPos : 0 < E.chRouteLen c₀ s₀ d₀) (badOff : Nat)
    (hBadHi : ∀ (c₁ : Fin E.numChannels) (s₁ : Fin E.numRanks) {k₁ : Nat},
      k₁ < E.chRouteLen c₁ s₁ d₀ → E.rankOffset s₁ d₀ + E.chStartOffset c₁ s₁ d₀ + k₁ < badOff)
    (hSent : readRealCell (σ₀.cell (extRecvXAddr d₀.val (E.rankOffset s₀ d₀ + E.chStartOffset c₀ s₀ d₀) 0)) ≠
      E.payloadH s₀ (E.chRouteToken c₀ s₀ d₀ 0 hPos) ⟨0, E.hHidden⟩) :
    ¬ ImplementsAll (extendedCachedDispatchLaunch E repairedExtVariant)
        (σ₀.putCell (rankPrefixAddr (s₀.val - 1) d₀.val) (.of .nat badOff))
        (fun f => MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
          (extRecvXOfState E.numRanks E.hidden f.mem)) := by
  intro hImpl
  let S := extK26Schema E
  let σBad := σ₀.putCell (rankPrefixAddr (s₀.val - 1) d₀.val) (.of .nat badOff)
  let SBad := corruptRankPrefixSchema S s₀ d₀ hs₀ badOff (fun c₁ _ s₁ _ _ _ hk₁ _ => hBadHi c₁ s₁ hk₁)
  have hInitBad : ExtRingInit SBad σBad :=
    { startOffZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chStartOff, rankPrefixAddr])]
        exact hAfter.ringInit.startOffZero c s d
      endOffZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chEndOff, rankPrefixAddr])]
        exact hAfter.ringInit.endOffZero c s d
      tailZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, rankPrefixAddr])]
        exact hAfter.ringInit.tailZero c s d
      headZero := fun c s d => by
        rw [DistState.cell_putCell_ne _ (by simp [chHeadAddr, rankPrefixAddr])]
        exact hAfter.ringInit.headZero c s d
      rankPrefix := fun s d => by
        dsimp only [SBad, corruptRankPrefixSchema, σBad]
        split_ifs with h
        · rcases h with ⟨hsEq, hdEq⟩
          rw [hsEq, hdEq]; exact DistState.cell_putCell _ _ _
        · rw [DistState.cell_putCell_ne _ (fun hq => by
            simp [rankPrefixAddr] at hq; exact h ⟨hq.2, Fin.ext hq.1⟩)]
          exact hAfter.ringInit.rankPrefix s d }
  obtain ⟨sched, f, hRunBad, hComp, _⟩ := extRingLaunch_completes SBad σBad hInitBad
  have hPostBad := extRingLaunch_complete_post SBad σBad hInitBad hRunBad hComp
  have hMoE := hImpl.2 sched f hRunBad hComp
  let trueRow := E.rankOffset s₀ d₀ + E.chStartOffset c₀ s₀ d₀
  have hOut0 : extRecvXAddr d₀.val trueRow 0 = extK26OutAddr E d₀.val trueRow ⟨0, by have := E.hHidden; omega⟩ := by
    simp [extK26OutAddr, show 0 < E.hidden by have := E.hHidden; omega]
  have hFrameCell : f.mem.cell (extRecvXAddr d₀.val trueRow 0) = σBad.cell (extRecvXAddr d₀.val trueRow 0) := by
    apply hPostBad.2.2.2.2.2
    · simp [IsExtMetaAddr, extRecvXAddr]
    · intro c s d sl fld
      rw [hOut0]; exact (extK26SlotAddr_ne_outAddr E c s d sl fld d₀.val trueRow ⟨0, by have := E.hHidden; omega⟩).symm
    · intro c s d r hr fld hEq
      rw [hOut0] at hEq
      obtain ⟨hdEq, hRowEq, _⟩ := extK26OutAddr_inj E hEq
      have hd' : d = d₀ := Fin.ext hdEq.symm
      dsimp only [SBad, corruptRankPrefixSchema, S, extK26Schema] at hRowEq hr
      rw [hd'] at hRowEq hr
      by_cases hs : s = s₀
      · rw [if_pos ⟨hs, rfl⟩] at hRowEq
        have hLt := hBadHi c₀ s₀ hPos
        dsimp only [trueRow] at hRowEq; omega
      · rw [if_neg (fun h' => hs h'.1)] at hRowEq
        have hDisj := E.chRow_range_disjoint d₀ c₀ c s₀ s hPos hr (by dsimp only [trueRow] at hRowEq; omega)
        exact hs hDisj.2.1.symm
  have hBadCell : σBad.cell (extRecvXAddr d₀.val trueRow 0) = σ₀.cell (extRecvXAddr d₀.val trueRow 0) :=
    DistState.cell_putCell_ne _ (by simp [extRecvXAddr, rankPrefixAddr]) _
  obtain ⟨hG, hTokG⟩ := E.chRouteToken_eq_global c₀ s₀ d₀ 0 hPos
  have hRowAssign : E.toDispatchParams.rows d₀ trueRow = some (s₀, E.chRouteToken c₀ s₀ d₀ 0 hPos) := by
    have hAt := E.toDispatchParams.rows_at s₀ d₀ (E.chStartOffset c₀ s₀ d₀ + 0) hG
    rw [hTokG] at hAt
    have hAdd : trueRow = E.toDispatchParams.startOffset s₀ d₀ + (E.chStartOffset c₀ s₀ d₀ + 0) := by
      dsimp only [trueRow, ExtendedDispatchParams.rankOffset]; omega
    rwa [hAdd]
  have hEqVal := hMoE.2 d₀ trueRow s₀ (E.chRouteToken c₀ s₀ d₀ 0 hPos) hRowAssign ⟨0, E.hHidden⟩
  simp only [extRecvXOfState, ExtendedDispatchParams.tokensH, hFrameCell, hBadCell] at hEqVal
  exact hSent hEqVal

-- Helper: `¬ HB` out of an agent with zero releasing/bump/initiate/delivered occurrences
private def extModeNoRel : Mode → Bool
  | .plain => Bool.true
  | .atomic _ o => !o.releases
  | .shmem o => !o.releases

private def extEventNoRel (e : Event) : Bool :=
  match e.releaseOf? with
  | none => Bool.true
  | some (_, m) => extModeNoRel m

private theorem ext_no_hb_out_of_agent {l : Launch ExtPC} {h : History} {p : Addr} {a : Agent}
    (hNoRel : ∀ (k : Nat) (x : Occurrence), h[k]? = some x → x.program? = some a →
      (∀ e, x.event? = some e →
        extEventNoRel e.2 = Bool.true ∧ e.2.bump? = none ∧ (∀ tr, e.2 ≠ .initiate tr)) ∧
      (∀ b tr st, x ≠ .delivered b tr st))
    {i j : Nat} {xi xj : Occurrence}
    (hi : h[i]? = some xi) (hpi : xi.program? = some a)
    (hj : h[j]? = some xj) (hHB : HB l h p i j) :
    xj.program? = some a := by
  have hStep : ∀ {u v : Nat} {xu xv : Occurrence},
      h[u]? = some xu → xu.program? = some a → h[v]? = some xv →
      DirectHB l h p u v → xv.program? = some a := by
    intro u v xu xv hu hpu hv hd
    rcases hd with ⟨x, y, hx, hy, _, hbody⟩
    rw [hu] at hx; cases hx; rw [hv] at hy; cases hy
    rcases hbody with ⟨a', ha1, ha2⟩ | hR | ⟨b, tr, hI, _⟩ |
      ⟨ea, eb, c, m, ex, _, hrel, _, hsync⟩ | hC | hB | hQ
    · rw [hpu] at ha1; cases ha1; exact ha2
    · rcases hR with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hBump, _⟩
      obtain ⟨z, hz, hzEv⟩ := Option.bind_eq_some_iff.mp hBump
      rw [hu] at hz; cases hz
      have hBumpNone := ((hNoRel u xu hu hpu).1 _ hzEv).2.1
      simp [Event.bump?] at hBumpNone
    · exact absurd rfl (((hNoRel u xu hu hpu).1 _ hI).2.2 tr)
    · have hNR := ((hNoRel u xu hu hpu).1 _ ex).1
      simp only [extEventNoRel, hrel] at hNR
      obtain ⟨_, mr, ma, hrel', _, hpairs⟩ := hsync
      rw [hrel] at hrel'; cases hrel'
      cases m with
      | plain => cases ma <;> simp [Mode.Pairs] at hpairs
      | atomic _ o => cases ma <;> simp [Mode.Pairs] at hpairs; simp [extModeNoRel, hpairs.1] at hNR
      | shmem o => cases ma <;> simp [Mode.Pairs] at hpairs; simp [extModeNoRel, hpairs.1] at hNR
    · rcases hC with ⟨_, _, _, _, _, _, _, _, _, _, hSrc, hBump, _⟩
      obtain ⟨z, hz, hzEv⟩ := Option.bind_eq_some_iff.mp hSrc
      rw [hu] at hz; cases hz
      rw [((hNoRel u xu hu hpu).1 _ hzEv).2.1] at hBump; cases hBump
    · rcases hB with ⟨b, tr, st, _, _, _, hDel, _⟩
      have hND := (hNoRel u xu hu hpu).2 b tr st
      rw [hu] at hDel; cases hDel; exact absurd rfl hND
    · rcases hQ with ⟨b, tr, st, _, _, _, _, _, hDel, _⟩
      have hND := (hNoRel u xu hu hpu).2 b tr st
      rw [hu] at hDel; cases hDel; exact absurd rfl hND
  have hGo : ∀ {v : Nat}, HB l h p i v → ∀ {xv : Occurrence}, h[v]? = some xv → xv.program? = some a := by
    intro v hhb
    induction hhb with
    | single hd => intro xv hxv; exact hStep hi hpi hxv hd
    | @tail w v _ hd ih =>
      intro xv hxv
      have ⟨xw, yv, hxw, hyv, _, _⟩ := hd
      exact hStep hxw (ih hxw) hxv hd
  exact hGo hHB hj

-- Compact single-route execution helpers for dropped chunk room-wait negative control
private theorem ext_sender_run_sendHead_loop {S : ExtRingSchema} {v : ExtVariant}
    (hSymm : v.symmetric = Bool.true) (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks) :
    ∀ n idx, idx + n = (S.chSliceTokens c₀).length →
    ∀ {c : Config ExtPC},
      (∀ x ∈ c.history, ∀ b tr, x.event? ≠ some (b, .initiate tr)) →
      (0 < n → c.pc (extSenderGroup c₀.val s₀.val d₀.val) = some (.ready (.sSendHead idx))) →
      ∃ cs c', Run (extRingLaunch S v) c cs c' ∧
        (∀ x ∈ c'.history, ∀ b tr, x.event? ≠ some (b, .initiate tr)) ∧
        (0 < n → c'.pc = Function.update c.pc (extSenderGroup c₀.val s₀.val d₀.val)
          (some (.ready (extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) 0)))) ∧
        (n = 0 → c' = c) ∧
        (∀ p : Addr, p.region ≠ "send_head" → c'.mem.cell p = c.mem.cell p) ∧
        (∀ j x, c.history.length ≤ j → c'.history[j]? = some x →
          x.program? = some (extSenderGroup c₀.val s₀.val d₀.val)) := by
  intro n
  induction n with
  | zero =>
    intro idx _ c hNI _
    exact ⟨[], c, .nil c, hNI, fun h => by omega, fun _ => rfl, fun _ _ => rfl,
      fun j x hj hAt => by rw [List.getElem?_eq_none hj] at hAt; cases hAt⟩
  | succ m ih =>
    intro idx hEq c hNI hAt
    have hIdx : idx < (S.chSliceTokens c₀).length := by omega
    let sA := extSenderGroup c₀.val s₀.val d₀.val
    have hAt0 := hAt (Nat.succ_pos m)
    have hSt1 := ext_step_segment (S := S) (v := v) hAt0
    let c1 : Config ExtPC :=
      { c with
        history := c.history ++ [.segment sA ∅ ∅]
        pc := Function.update c.pc sA (((extRingLaunch S v).program sA).next (.sSendHead idx) c.mem).cursor }
    have hNI1 : ∀ x ∈ c1.history, ∀ b tr, x.event? ≠ some (b, .initiate tr) := by
      intro x hx b tr; simp [c1] at hx; rcases hx with hx | rfl; exact hNI x hx b tr; simp [Occurrence.event?]
    have hAt1 : c1.pc sA = some (.waiting
        (eStInt sA (chSendHeadAddr s₀.val ((S.chSliceTokens c₀)[idx]'hIdx).val d₀.val) .plain
          (S.sendHeadVal c₀ s₀ ((S.chSliceTokens c₀)[idx]'hIdx) d₀)) []
        (fun _ => if idx + 1 < (S.chSliceTokens c₀).length then .sSendHead (idx + 1)
          else extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) 0)) := by
      simp [c1, extRingLaunch, extRingProgram, sA, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt,
        extSenderNext, hIdx, Next.cursor]
    have hSt2 := ext_step_fire_store (S := S) (v := v) hSymm hAt1 ⟨s₀.val, rfl⟩ hNI1
    let c2 : Config ExtPC :=
      { mem := c1.mem.putCell (chSendHeadAddr s₀.val ((S.chSliceTokens c₀)[idx]'hIdx).val d₀.val)
          (.of .int (S.sendHeadVal c₀ s₀ ((S.chSliceTokens c₀)[idx]'hIdx) d₀))
        history := c1.history ++ [.issued sA (eStInt sA (chSendHeadAddr s₀.val ((S.chSliceTokens c₀)[idx]'hIdx).val d₀.val) .plain
          (S.sendHeadVal c₀ s₀ ((S.chSliceTokens c₀)[idx]'hIdx) d₀))]
        pending := c1.pending
        pc := Function.update c1.pc sA (some (.ready (if idx + 1 < (S.chSliceTokens c₀).length then .sSendHead (idx + 1)
          else extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) 0))) }
    have hNI2 : ∀ x ∈ c2.history, ∀ b tr, x.event? ≠ some (b, .initiate tr) := by
      intro x hx b tr; simp [c2] at hx; rcases hx with hx | rfl; exact hNI1 x hx b tr
      simp [Occurrence.event?, eStInt]
    obtain ⟨cs3, c3, hR3, hNI3, hPc3, hEq3, hMem3, hHist3⟩ :=
      ih (idx + 1) (by omega) (c := c2) hNI2 (fun hm => by simp [c2, sA, show idx + 1 < (S.chSliceTokens c₀).length by omega])
    refine ⟨.agent sA :: .agent sA :: cs3, c3, .cons hSt1 (.cons hSt2 hR3), hNI3, ?_, fun h => by omega, ?_, ?_⟩
    · intro _
      by_cases hm : 0 < m
      · rw [hPc3 hm]; funext b; by_cases hb : b = sA <;> simp [c2, c1, sA, Function.update, hb]
      · rw [hEq3 (by omega)]; funext b
        by_cases hb : b = sA
        · subst hb; simp [c2, c1, sA, show ¬ (idx + 1 < (S.chSliceTokens c₀).length) by omega]
        · simp [c2, c1, sA, Function.update, hb]
    · intro p hp
      rw [hMem3 p hp]
      dsimp only [c2, c1]
      exact DistState.cell_putCell_ne _ (fun hq => hp (by rw [hq]; rfl)) _
    · intro j x hj hAtJ
      by_cases hj2 : c2.history.length ≤ j
      · exact hHist3 j x hj2 hAtJ
      · have hLen2 : c2.history.length = c.history.length + 2 := by simp [c2, c1]
        have hSub : c2.history[j]? = some x := by
          obtain ⟨ext, hext⟩ := hR3.history_ext
          rw [hext, List.getElem?_append_left (by omega)] at hAtJ; exact hAtJ
        by_cases hj0 : j = c.history.length
        · subst hj0; simp [c2, c1] at hSub; subst hSub; rfl
        · have hj1 : j = c.history.length + 1 := by omega
          subst hj1; simp [c2, c1, List.append_assoc] at hSub; subst hSub; rfl

private theorem ext_sender_write_token_fields {S : ExtRingSchema} {v : ExtVariant}
    (hSymm : v.symmetric = Bool.true) (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    (b rnd : Nat) :
    ∀ n f0, f0 + n = S.numFields →
    ∀ {c : Config ExtPC},
      (∀ x ∈ c.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) →
      (0 < n → c.pc (extSenderGroup c₀.val s₀.val d₀.val) = some (.ready (.sWriteField b rnd f0))) →
      ∃ cs c', Run (extRingLaunch S v) c cs c' ∧
        (∀ x ∈ c'.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) ∧
        (0 < n → c'.pc = Function.update c.pc (extSenderGroup c₀.val s₀.val d₀.val)
          (some (.ready (if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .sWriteField b (rnd + 1) 0 else .sTail b)))) ∧
        (n = 0 → c' = c) ∧
        (∀ p, IsExtMetaAddr p → c'.mem.cell p = c.mem.cell p) ∧
        (∀ j x, c.history.length ≤ j → c'.history[j]? = some x →
          x.program? = some (extSenderGroup c₀.val s₀.val d₀.val)) ∧
        (∀ fld : Fin S.numFields, f0 ≤ fld.val →
          ∃ wIdx, c.history.length ≤ wIdx ∧ wIdx < c'.history.length ∧
            c'.history[wIdx]? = some (.issued (extSenderGroup c₀.val s₀.val d₀.val)
              (eStCell (extSenderGroup c₀.val s₀.val d₀.val)
                (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) .plain
                (S.itemVal c₀ s₀ d₀ rnd fld)))) := by
  intro n
  induction n with
  | zero =>
    intro f0 hEq c hNI _
    exact ⟨[], c, .nil c, hNI, fun h => by omega, fun _ => rfl, fun _ _ => rfl,
      fun j x hj hAt => (by rw [List.getElem?_eq_none hj] at hAt; cases hAt),
      fun fld hf => by omega⟩
  | succ m ih =>
    intro f0 hEq c hNI hAt
    have hf0 : f0 < S.numFields := by omega
    let sA := extSenderGroup c₀.val s₀.val d₀.val
    let fld0 : Fin S.numFields := ⟨f0, hf0⟩
    have hSt1 := ext_step_segment (S := S) (v := v) (hAt (Nat.succ_pos m))
    let c1 : Config ExtPC :=
      { c with
        history := c.history ++ [.segment sA ∅ ∅]
        pc := Function.update c.pc sA (((extRingLaunch S v).program sA).next (.sWriteField b rnd f0) c.mem).cursor }
    have hNI1 : ∀ x ∈ c1.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
      intro x hx a' tr; simp [c1] at hx; rcases hx with hx | rfl; exact hNI x hx a' tr; simp [Occurrence.event?]
    have hAt1 : c1.pc sA = some (.waiting
        (eStCell sA (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld0) .plain (S.itemVal c₀ s₀ d₀ rnd fld0)) []
        (fun _ => if f0 + 1 < S.numFields then .sWriteField b rnd (f0 + 1)
          else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .sWriteField b (rnd + 1) 0
          else .sTail b)) := by
      simp [c1, extRingLaunch, extRingProgram, sA, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt,
        extSenderNext, hf0, fld0, Next.cursor]
    have hSt2 := ext_step_fire_store (S := S) (v := v) hSymm hAt1 ⟨d₀.val, S.slotAddr_space _ _ _ _ _⟩ hNI1
    let c2 : Config ExtPC :=
      { mem := c1.mem.putCell (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld0) (S.itemVal c₀ s₀ d₀ rnd fld0)
        history := c1.history ++ [.issued sA (eStCell sA (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld0) .plain (S.itemVal c₀ s₀ d₀ rnd fld0))]
        pending := c1.pending
        pc := Function.update c1.pc sA (some (.ready
          (if f0 + 1 < S.numFields then .sWriteField b rnd (f0 + 1)
           else if rnd + 1 < S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b then .sWriteField b (rnd + 1) 0
           else .sTail b))) }
    have hNI2 : ∀ x ∈ c2.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
      intro x hx a' tr; simp [c2] at hx; rcases hx with hx | rfl; exact hNI1 x hx a' tr
      simp [Occurrence.event?, eStCell]
    obtain ⟨cs3, c3, hR3, hNI3, hPc3, hEq3, hMem3, hHist3, hOcc3⟩ :=
      ih (f0 + 1) (by omega) (c := c2) hNI2 (fun hm => by simp [c2, sA, show f0 + 1 < S.numFields by omega])
    obtain ⟨ext3, hExt3⟩ := hR3.history_ext
    refine ⟨.agent sA :: .agent sA :: cs3, c3, .cons hSt1 (.cons hSt2 hR3), hNI3, ?_, fun h => by omega, ?_, ?_, ?_⟩
    · intro _
      by_cases hm : 0 < m
      · rw [hPc3 hm]; funext a'; by_cases hb : a' = sA <;> simp [c2, c1, sA, Function.update, hb]
      · rw [hEq3 (by omega)]; funext a'
        by_cases hb : a' = sA
        · subst hb; simp [c2, c1, sA, show ¬ (f0 + 1 < S.numFields) by omega]
        · simp [c2, c1, sA, Function.update, hb]
    · intro p hp
      rw [hMem3 p hp]
      dsimp only [c2, c1]
      exact DistState.cell_putCell_ne _ (fun hq => S.slotAddr_not_meta c₀.val s₀.val d₀.val (rnd % S.ringCap) fld0 (by rw [← hq]; exact hp)) _
    · intro j x hj hAtJ
      by_cases hj2 : c2.history.length ≤ j
      · exact hHist3 j x hj2 hAtJ
      · have hLen2 : c2.history.length = c.history.length + 2 := by simp [c2, c1]
        have hSub : c2.history[j]? = some x := by rw [hExt3, List.getElem?_append_left (by omega)] at hAtJ; exact hAtJ
        by_cases hj0 : j = c.history.length
        · subst hj0; simp [c2, c1] at hSub; subst hSub; rfl
        · have hj1 : j = c.history.length + 1 := by omega
          subst hj1; simp [c2, c1, List.append_assoc] at hSub; subst hSub; rfl
    · intro fld hf
      by_cases hfEq : fld.val = f0
      · have hFE : fld = fld0 := Fin.ext hfEq; subst hFE
        refine ⟨c.history.length + 1, by omega, by rw [hExt3]; simp [c2, c1], ?_⟩
        rw [hExt3, List.getElem?_append_left (by simp [c2, c1])]
        simp [c2, c1, sA, List.append_assoc]
      · obtain ⟨wIdx, hwGe, hwLt, hwAt⟩ := hOcc3 fld (by omega)
        exact ⟨wIdx, by simp [c2, c1] at hwGe; omega, hwLt, hwAt⟩

private theorem ext_sender_run_chunk_tokens {S : ExtRingSchema} {v : ExtVariant}
    (hSymm : v.symmetric = Bool.true) (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    (b : Nat) (hNf : 0 < S.numFields) :
    ∀ n k0, k0 + n = S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b →
    ∀ {c : Config ExtPC},
      (∀ x ∈ c.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) →
      (0 < n → c.pc (extSenderGroup c₀.val s₀.val d₀.val) = some (.ready (.sWriteField b k0 0))) →
      ∃ cs c', Run (extRingLaunch S v) c cs c' ∧
        (∀ x ∈ c'.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) ∧
        (0 < n → c'.pc = Function.update c.pc (extSenderGroup c₀.val s₀.val d₀.val) (some (.ready (.sTail b)))) ∧
        (n = 0 → c' = c) ∧
        (∀ p, IsExtMetaAddr p → c'.mem.cell p = c.mem.cell p) ∧
        (∀ j x, c.history.length ≤ j → c'.history[j]? = some x →
          x.program? = some (extSenderGroup c₀.val s₀.val d₀.val)) ∧
        (∀ rnd, k0 ≤ rnd → rnd < k0 + n → ∀ fld : Fin S.numFields,
          ∃ wIdx, c.history.length ≤ wIdx ∧ wIdx < c'.history.length ∧
            c'.history[wIdx]? = some (.issued (extSenderGroup c₀.val s₀.val d₀.val)
              (eStCell (extSenderGroup c₀.val s₀.val d₀.val)
                (S.slotAddr c₀.val s₀.val d₀.val (rnd % S.ringCap) fld) .plain
                (S.itemVal c₀ s₀ d₀ rnd fld)))) := by
  intro n
  induction n with
  | zero =>
    intro k0 _ c hNI _
    exact ⟨[], c, .nil c, hNI, fun h => by omega, fun _ => rfl, fun _ _ => rfl,
      fun j x hj hAt => (by rw [List.getElem?_eq_none hj] at hAt; cases hAt),
      fun _ h1 h2 => by omega⟩
  | succ m ih =>
    intro k0 hEq c hNI hAt
    let sA := extSenderGroup c₀.val s₀.val d₀.val
    obtain ⟨cs1, c1, hR1, hNI1, hPc1, _, hMem1, hHist1, hOcc1⟩ :=
      ext_sender_write_token_fields hSymm c₀ s₀ d₀ b k0 S.numFields 0 (Nat.zero_add _) hNI
        (fun _ => hAt (Nat.succ_pos m))
    obtain ⟨cs2, c2, hR2, hNI2, hPc2, hEq2, hMem2, hHist2, hOcc2⟩ :=
      ih (k0 + 1) (by omega) (c := c1) hNI1
        (fun hm => by rw [hPc1 hNf, Function.update_self, if_pos (by omega)])
    obtain ⟨ext1, hExt1⟩ := hR1.history_ext
    obtain ⟨ext2, hExt2⟩ := hR2.history_ext
    refine ⟨cs1 ++ cs2, c2, ext_run_trans hR1 hR2, hNI2, ?_, fun h => by omega,
      fun p hp => (hMem2 p hp).trans (hMem1 p hp), ?_, ?_⟩
    · intro _
      by_cases hm : 0 < m
      · rw [hPc2 hm, hPc1 hNf]; funext a'; by_cases hb : a' = sA <;> simp [sA, Function.update, hb]
      · rw [hEq2 (by omega), hPc1 hNf, if_neg (by omega)]
    · intro j x hj hAtJ
      by_cases hj1 : c1.history.length ≤ j
      · exact hHist2 j x hj1 hAtJ
      · exact hHist1 j x hj (by rw [hExt2, List.getElem?_append_left (by omega)] at hAtJ; exact hAtJ)
    · intro rnd h1 h2 fld
      by_cases hrEq : rnd = k0
      · subst hrEq
        obtain ⟨wIdx, hwGe, hwLt, hwAt⟩ := hOcc1 fld (Nat.zero_le _)
        refine ⟨wIdx, hwGe, by rw [hExt2]; simp; omega, by rw [hExt2, List.getElem?_append_left hwLt]; exact hwAt⟩
      · obtain ⟨wIdx, hwGe, hwLt, hwAt⟩ := hOcc2 rnd (by omega) (by omega) fld
        exact ⟨wIdx, by rw [hExt1] at hwGe; simp at hwGe; omega, hwLt, hwAt⟩

private theorem ext_sender_run_chunks_noHead {S : ExtRingSchema} {v : ExtVariant}
    (hSymm : v.symmetric = Bool.true) (hTail : v.tailLeader = Bool.true)
    (hNoWait : v.roomWait = Bool.false)
    (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks) (hNf : 0 < S.numFields) :
    ∀ n b0, (b0 + n) * S.chunk ≤ S.chRouteLen c₀ s₀ d₀ →
    ∀ {c : Config ExtPC},
      (∀ x ∈ c.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) →
      (0 < n → c.pc (extSenderGroup c₀.val s₀.val d₀.val) = some (.ready (extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) b0))) →
      ∃ cs c', Run (extRingLaunch S v) c cs c' ∧
        (∀ x ∈ c'.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) ∧
        (0 < n → c'.pc = Function.update c.pc (extSenderGroup c₀.val s₀.val d₀.val)
          (some (.ready (extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) (b0 + n))))) ∧
        (n = 0 → c' = c) ∧
        (0 < n → c'.mem.cell (chTailAddr c₀.val s₀.val d₀.val) = .of .nat ((b0 + n) * S.chunk)) ∧
        (∀ p, IsExtMetaAddr p → p ≠ chTailAddr c₀.val s₀.val d₀.val → c'.mem.cell p = c.mem.cell p) ∧
        (∀ j x, c.history.length ≤ j → c'.history[j]? = some x →
          x.program? = some (extSenderGroup c₀.val s₀.val d₀.val)) := by
  intro n
  induction n with
  | zero =>
    intro b0 _ c hNI _
    exact ⟨[], c, .nil c, hNI, fun h => by omega, fun _ => rfl, fun h => by omega,
      fun _ _ _ => rfl, fun j x hj hAt => by rw [List.getElem?_eq_none hj] at hAt; cases hAt⟩
  | succ m ih =>
    intro b0 hLe c hNI hAt
    let sA := extSenderGroup c₀.val s₀.val d₀.val
    have hChPos := S.hChunkPos
    have hb0Lt : b0 * S.chunk < S.chRouteLen c₀ s₀ d₀ := by
      have : (b0 + 1) * S.chunk ≤ (b0 + (m + 1)) * S.chunk := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hChunkEndEq : S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b0 = (b0 + 1) * S.chunk := by
      unfold ExtRingSchema.chunkEnd
      have : (b0 + 1) * S.chunk ≤ (b0 + (m + 1)) * S.chunk := Nat.mul_le_mul_right _ (by omega)
      exact Nat.min_eq_left (by omega)
    have hAt0 : c.pc sA = some (.ready (.sWriteField b0 (b0 * S.chunk) 0)) := by
      have := hAt (Nat.succ_pos m)
      simpa [extSenderEnterChunk, hb0Lt, hNoWait, hNf] using this
    obtain ⟨cs1, c1, hR1, hNI1, hPc1, _, hMem1, hHist1, _⟩ :=
      ext_sender_run_chunk_tokens hSymm c₀ s₀ d₀ b0 hNf S.chunk (b0 * S.chunk)
        (by rw [hChunkEndEq, Nat.add_mul, Nat.one_mul]) hNI (fun _ => hAt0)
    have hAtTail : c1.pc sA = some (.ready (.sTail b0)) := by rw [hPc1 hChPos, Function.update_self]
    have hStT1 := ext_step_segment (S := S) (v := v) hAtTail
    let c2 : Config ExtPC :=
      { c1 with
        history := c1.history ++ [.segment sA ∅ ∅]
        pc := Function.update c1.pc sA (((extRingLaunch S v).program sA).next (.sTail b0) c1.mem).cursor }
    have hNI2 : ∀ x ∈ c2.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
      intro x hx a' tr; simp [c2] at hx; rcases hx with hx | rfl; exact hNI1 x hx a' tr; simp [Occurrence.event?]
    have hAt2 : c2.pc sA = some (.waiting (eStNat sA (chTailAddr c₀.val s₀.val d₀.val) eSysRel ((b0 + 1) * S.chunk)) []
        (fun _ => extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) (b0 + 1))) := by
      simp [c2, extRingLaunch, extRingProgram, sA, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt,
        extSenderNext, hTail, hChunkEndEq, Next.cursor]
    have hStT2 := ext_step_fire_store (S := S) (v := v) hSymm hAt2 ⟨d₀.val, rfl⟩ hNI2
    let c3 : Config ExtPC :=
      { mem := c2.mem.putCell (chTailAddr c₀.val s₀.val d₀.val) (.of .nat ((b0 + 1) * S.chunk))
        history := c2.history ++ [.issued sA (eStNat sA (chTailAddr c₀.val s₀.val d₀.val) eSysRel ((b0 + 1) * S.chunk))]
        pending := c2.pending
        pc := Function.update c2.pc sA (some (.ready (extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) (b0 + 1)))) }
    have hNI3 : ∀ x ∈ c3.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
      intro x hx a' tr; simp [c3] at hx; rcases hx with hx | rfl; exact hNI2 x hx a' tr; simp [Occurrence.event?, eStNat]
    obtain ⟨cs4, c4, hR4, hNI4, hPc4, hEq4, hTail4, hMem4, hHist4⟩ :=
      ih (b0 + 1) (by rw [show b0 + 1 + m = b0 + (m + 1) by omega]; exact hLe) (c := c3) hNI3
        (fun _ => by simp [c3, sA])
    obtain ⟨ext1, hExt1⟩ := hR1.history_ext
    obtain ⟨ext4, hExt4⟩ := hR4.history_ext
    refine ⟨cs1 ++ [.agent sA, .agent sA] ++ cs4, c4,
      ext_run_trans (ext_run_trans hR1 (.cons hStT1 (.cons hStT2 (.nil c3)))) hR4, hNI4, ?_, fun h => by omega, ?_, ?_, ?_⟩
    · intro _
      rw [show b0 + (m + 1) = b0 + 1 + m by omega]
      by_cases hm : 0 < m
      · rw [hPc4 hm]; funext a'; by_cases hb : a' = sA <;> simp [c3, c2, sA, hPc1 hChPos, Function.update, hb]
      · rw [hEq4 (by omega)]; funext a'
        by_cases hb : a' = sA
        · subst hb; simp [c3, c2, sA, hPc1 hChPos, show m = 0 by omega]
        · simp [c3, c2, sA, hPc1 hChPos, Function.update, hb]
    · intro _
      by_cases hm : 0 < m
      · rw [show b0 + (m + 1) = b0 + 1 + m by omega]; exact hTail4 hm
      · rw [hEq4 (by omega), show m = 0 by omega]; simp [c3, DistState.cell_putCell]
    · intro p hp hneT
      rw [hMem4 p hp hneT]; dsimp only [c3, c2]
      rw [DistState.cell_putCell_ne _ hneT]; exact hMem1 p hp
    · intro j x hj hAtJ
      by_cases hj3 : c3.history.length ≤ j
      · exact hHist4 j x hj3 hAtJ
      · have hSub3 : c3.history[j]? = some x := by rw [hExt4, List.getElem?_append_left (by omega)] at hAtJ; exact hAtJ
        by_cases hj1 : c1.history.length ≤ j
        · by_cases hje : j = c1.history.length
          · subst hje; simp [c3, c2] at hSub3; subst hSub3; rfl
          · have hje2 : j = c1.history.length + 1 := by simp [c3, c2] at hj3; omega
            subst hje2; simp [c3, c2, List.append_assoc] at hSub3; subst hSub3; rfl
        · exact hHist1 j x hj (by simp [c3, c2, List.append_assoc] at hSub3; rw [List.getElem?_append_left (by omega)] at hSub3; exact hSub3)

/-- **Generic negative control (extended ring) — dropped chunk room wait (`roomWait := false`) breaks `DRF`:**
for ANY `S : ExtRingSchema` with a route `(c₀, s₀, d₀)` wrapping the ring
(`S.ringCap < S.chRouteLen c₀ s₀ d₀`) and ANY field `f₀ : Fin S.numFields`, dropping `T.wait_ge`
on `channel_head_idx` exhibits an explicit `DataRace` (`¬ DRF`) on ring slot `0` between receiver's
plain load of token `0` (before any head publication) and sender's plain overwrite at token
`S.ringCap`! -/
theorem neg_ext_droppedRoomWait_not_drf (S : ExtRingSchema) (σ₀ : DistState)
    (hInit : ExtRingInit S σ₀) (c₀ : Fin S.numChannels) (s₀ d₀ : Fin S.numRanks)
    (hWrap : S.ringCap < S.chRouteLen c₀ s₀ d₀) (f₀ : Fin S.numFields) :
    ¬ DRF (extRingLaunch S droppedRoomWaitExtVariant) σ₀ := by
  intro hDRF
  let v := droppedRoomWaitExtVariant
  let l := extRingLaunch S v
  let sA := extSenderGroup c₀.val s₀.val d₀.val
  let rA := extRecvGroup c₀.val d₀.val s₀.val
  have hSR : sA ≠ rA := extSenderGroup_ne_extRecvGroup _ _ _ _ _ _
  have hNf : 0 < S.numFields := Nat.lt_of_le_of_lt (Nat.zero_le _) f₀.isLt
  have hChPos := S.hChunkPos
  have hCapPos := S.hCap
  let b1 := S.ringCap / S.chunk
  have hb1Pos : 0 < b1 := Nat.div_pos S.hChunkLeCap hChPos
  have hb1MulLe : b1 * S.chunk ≤ S.ringCap := by
    rw [Nat.mul_comm]; exact Nat.mul_div_le S.ringCap S.chunk
  have hb1SuccGt : S.ringCap < (b1 + 1) * S.chunk := by
    dsimp only [b1]
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (S.ringCap / S.chunk)]
    have := Nat.div_add_mod S.ringCap S.chunk
    have := Nat.mod_lt S.ringCap hChPos
    omega
  let c0 := l.initial σ₀
  have hNI0 : ∀ x ∈ c0.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun _ hx => by cases hx
  -- 1. Sender header (`sStartOff`, `sEndOff`)
  have hAtS0 : c0.pc sA = some (.ready .sStartOff) := by
    simp [c0, l, Launch.initial, extRingLaunch, sA, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt]
  have hStS1 := ext_step_segment (S := S) (v := v) hAtS0
  let c1 : Config ExtPC :=
    { c0 with
      history := c0.history ++ [.segment sA ∅ ∅]
      pc := Function.update c0.pc sA (((extRingLaunch S v).program sA).next .sStartOff c0.mem).cursor }
  have hAtS1 : c1.pc sA = some (.waiting (eStNat sA (chStartOff c₀.val s₀.val d₀.val) eSysRlx (encodeOffset (S.chStartVal c₀ s₀ d₀))) [] (fun _ => .sEndOff)) := by
    simp [c1, extRingLaunch, extRingProgram, sA, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, Next.cursor]
  have hNI1 : ∀ x ∈ c1.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
    intro x hx a' tr; simp [c1, c0, Launch.initial] at hx; subst hx; simp [Occurrence.event?]
  have hStS2 := ext_step_fire_store (S := S) (v := v) rfl hAtS1 ⟨d₀.val, rfl⟩ hNI1
  let c2 : Config ExtPC :=
    { mem := c1.mem.putCell (chStartOff c₀.val s₀.val d₀.val) (.of .nat (encodeOffset (S.chStartVal c₀ s₀ d₀)))
      history := c1.history ++ [.issued sA (eStNat sA (chStartOff c₀.val s₀.val d₀.val) eSysRlx (encodeOffset (S.chStartVal c₀ s₀ d₀)))]
      pending := c1.pending
      pc := Function.update c1.pc sA (some (.ready .sEndOff)) }
  have hNI2 : ∀ x ∈ c2.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
    intro x hx a' tr; simp [c2] at hx; rcases hx with hx | rfl; exact hNI1 x hx a' tr; simp [Occurrence.event?, eStNat]
  have hStS3 := ext_step_segment (S := S) (v := v) (show c2.pc sA = some (.ready .sEndOff) by simp [c2])
  let c3 : Config ExtPC :=
    { c2 with
      history := c2.history ++ [.segment sA ∅ ∅]
      pc := Function.update c2.pc sA (((extRingLaunch S v).program sA).next .sEndOff c2.mem).cursor }
  have hNI3 : ∀ x ∈ c3.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
    intro x hx a' tr; simp [c3] at hx; rcases hx with hx | rfl; exact hNI2 x hx a' tr; simp [Occurrence.event?]
  have hAtS3 : c3.pc sA = some (.waiting (eStNat sA (chEndOff c₀.val s₀.val d₀.val) eSysRlx (encodeOffset (S.chEndVal c₀ s₀ d₀))) []
      (fun _ => if 0 < (S.chSliceTokens c₀).length then .sSendHead 0 else extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) 0)) := by
    simp [c3, extRingLaunch, extRingProgram, sA, extSenderGroup, c₀.isLt, s₀.isLt, d₀.isLt, extSenderNext, Next.cursor]
  have hStS4 := ext_step_fire_store (S := S) (v := v) rfl hAtS3 ⟨d₀.val, rfl⟩ hNI3
  let c4 : Config ExtPC :=
    { mem := c3.mem.putCell (chEndOff c₀.val s₀.val d₀.val) (.of .nat (encodeOffset (S.chEndVal c₀ s₀ d₀)))
      history := c3.history ++ [.issued sA (eStNat sA (chEndOff c₀.val s₀.val d₀.val) eSysRlx (encodeOffset (S.chEndVal c₀ s₀ d₀)))]
      pending := c3.pending
      pc := Function.update c3.pc sA (some (.ready (if 0 < (S.chSliceTokens c₀).length then .sSendHead 0 else extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) 0))) }
  have hNI4 : ∀ x ∈ c4.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
    intro x hx a' tr; simp [c4] at hx; rcases hx with hx | rfl; exact hNI3 x hx a' tr; simp [Occurrence.event?, eStNat]
  -- 2. Sender `send_head` loop + chunks `0 .. b1 - 1`
  obtain ⟨cs5, c5, hR5, hNI5, hPc5, hEq5, hMem5, hHist5⟩ :=
    ext_sender_run_sendHead_loop (v := v) rfl c₀ s₀ d₀ (S.chSliceTokens c₀).length 0 (Nat.zero_add _) hNI4
      (fun hSl => by simp [c4, sA, hSl])
  have hAtS5 : c5.pc sA = some (.ready (extSenderEnterChunk S v (S.chRouteLen c₀ s₀ d₀) 0)) := by
    by_cases hSl : 0 < (S.chSliceTokens c₀).length
    · rw [hPc5 hSl, Function.update_self]
    · rw [hEq5 (by omega)]; simp [c4, hSl]
  obtain ⟨cs6, c6, hR6, hNI6, hPc6, _, hTail6, hMem6, hHist6⟩ :=
    ext_sender_run_chunks_noHead (v := v) rfl rfl rfl c₀ s₀ d₀ hNf b1 0 (by simp; omega) hNI5 (fun _ => hAtS5)
  -- Every occurrence in `c6.history` has `program? = some sA`!
  have hAllS6 : ∀ (j : Nat) (x : Occurrence), c6.history[j]? = some x → x.program? = some sA := by
    intro j x hAt
    by_cases hj5 : c5.history.length ≤ j
    · exact hHist6 j x hj5 hAt
    · obtain ⟨ext6, hExt6⟩ := hR6.history_ext
      have hAt5 : c5.history[j]? = some x := by rw [hExt6, List.getElem?_append_left (by omega)] at hAt; exact hAt
      by_cases hj4 : c4.history.length ≤ j
      · exact hHist5 j x hj4 hAt5
      · obtain ⟨ext5, hExt5⟩ := hR5.history_ext
        have hAt4 : c4.history[j]? = some x := by rw [hExt5, List.getElem?_append_left (by omega)] at hAt5; exact hAt5
        have hLen4 : c4.history.length = 4 := by simp [c4, c3, c2, c1, c0, Launch.initial]
        rcases (show j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 by omega) with rfl | rfl | rfl | rfl
        all_goals (simp [c4, c3, c2, c1, c0, Launch.initial] at hAt4; subst hAt4; rfl)
  have hPcR6 : c6.pc rA = c0.pc rA := by
    rw [hPc6 hb1Pos, Function.update_of_ne hSR.symm]
    by_cases hSl : 0 < (S.chSliceTokens c₀).length
    · rw [hPc5 hSl, Function.update_of_ne hSR.symm]; simp [c4, c3, c2, c1, Function.update_of_ne hSR.symm]
    · rw [hEq5 (by omega)]; simp [c4, c3, c2, c1, Function.update_of_ne hSR.symm]
  have hMemSt6 : c6.mem.cell (chStartOff c₀.val s₀.val d₀.val) = .of .nat (encodeOffset (S.chStartVal c₀ s₀ d₀)) := by
    rw [hMem6 _ (Or.inl rfl) (by simp [chStartOff, chTailAddr]), hMem5 _ (by simp [chStartOff])]
    dsimp only [c4, c3, c2, c1]
    rw [DistState.cell_putCell_ne _ (by simp [chStartOff, chEndOff]), DistState.cell_putCell]
  have hMemEn6 : c6.mem.cell (chEndOff c₀.val s₀.val d₀.val) = .of .nat (encodeOffset (S.chEndVal c₀ s₀ d₀)) := by
    rw [hMem6 _ (Or.inr (Or.inl rfl)) (by simp [chEndOff, chTailAddr]), hMem5 _ (by simp [chEndOff])]
    dsimp only [c4, c3, c2, c1]; exact DistState.cell_putCell _ _ _
  have hMemRP6 : ∀ s d : Fin S.numRanks, c6.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (S.rankPrefixVal s d) := fun s d => by
    rw [hMem6 _ (or_skip2' (or_skip2' (Or.inl rfl))) (by simp [rankPrefixAddr, chTailAddr]),
      hMem5 _ (by simp [rankPrefixAddr])]
    dsimp only [c4, c3, c2, c1, c0, Launch.initial]
    rw [DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chEndOff]),
      DistState.cell_putCell_ne _ (by simp [rankPrefixAddr, chStartOff])]
    exact hInit.rankPrefix s d
  -- 3. Receiver runs header + `waitTail 0` + loads slot `0` for `f = 0 .. f₀` (NO `rStHead` ever!)
  have hDiv : (2 * c₀.val + 1) / 2 = c₀.val := by omega
  -- Helper: advance receiver from initial PC to `.rWaitStart (S.rankOffsetVal s₀ d₀)`
  have hRecvToWS : ∃ csR0 c7, Run l c6 csR0 c7 ∧
      (∀ x ∈ c7.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr)) ∧
      c7.pc = Function.update c6.pc rA (some (.ready (.rWaitStart (S.rankOffsetVal s₀ d₀)))) ∧
      c7.mem = c6.mem ∧
      (∀ (j : Nat) (x : Occurrence), c6.history.length ≤ j → c7.history[j]? = some x →
        x.program? = some rA ∧ (∀ e, x.event? = some e → extEventNoRel e.2 = Bool.true ∧ e.2.bump? = none ∧ ∀ tr, e.2 ≠ .initiate tr) ∧
        ∀ b tr st, x ≠ .delivered b tr st) := by
    by_cases hs : 0 < s₀.val
    · have hAtR0 : c6.pc rA = some (.ready .rLdRankPrefix) := by
        rw [hPcR6]; simp [c0, l, Launch.initial, extRingLaunch, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, hs]
      have hSt1 := ext_step_segment (S := S) (v := v) hAtR0
      let ca : Config ExtPC :=
        { c6 with
          history := c6.history ++ [.segment rA ∅ ∅]
          pc := Function.update c6.pc rA (((extRingLaunch S v).program rA).next .rLdRankPrefix c6.mem).cursor }
      have hNIa : ∀ x ∈ ca.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
        intro x hx a' tr; simp [ca] at hx; rcases hx with hx | rfl; exact hNI6 x hx a' tr; simp [Occurrence.event?]
      have hAta : ca.pc rA = some (.waiting (eLdCell rA (rankPrefixAddr (s₀.val - 1) d₀.val) .plain) []
          (fun vs => .rWaitStart (readNatD' (vs[0]?.join)))) := by
        simp [ca, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt,
          extRecvNext, v, droppedRoomWaitExtVariant, droppedRoomWaitRingVariant, Next.cursor]
      have hSt2 := ext_step_fire_load (S := S) (v := v) rfl hAta ⟨d₀.val, rfl⟩ hNIa
      let cb : Config ExtPC :=
        { mem := ca.mem
          history := ca.history ++ [.issued rA (eLdCell rA (rankPrefixAddr (s₀.val - 1) d₀.val) .plain)]
          pending := ca.pending
          pc := Function.update ca.pc rA (some (.ready (.rWaitStart (readNatD' (some (ca.mem.cell (rankPrefixAddr (s₀.val - 1) d₀.val))))))) }
      have hReadRP : readNatD' (some (ca.mem.cell (rankPrefixAddr (s₀.val - 1) d₀.val))) = S.rankOffsetVal s₀ d₀ := by
        rw [S.rankOffset_eq, dif_pos hs]; simp [ca, hMemRP6 ⟨s₀.val - 1, by omega⟩ d₀, readNatD']
      refine ⟨[.agent rA, .agent rA], cb, .cons hSt1 (.cons hSt2 (.nil cb)), ?_, ?_, rfl, ?_⟩
      · intro x hx a' tr; simp [cb] at hx; rcases hx with hx | rfl; exact hNIa x hx a' tr; simp [Occurrence.event?, eLdCell]
      · funext a'; by_cases hb : a' = rA <;> simp [cb, ca, hReadRP, Function.update, hb]
      · intro j x hj hAtJ
        by_cases hj0 : j = c6.history.length
        · subst hj0; simp [cb, ca, List.append_assoc] at hAtJ; subst hAtJ; exact ⟨rfl, (fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
        · have hj1 : j = c6.history.length + 1 := by
            by_contra hne; have hL : cb.history.length = c6.history.length + 2 := by simp [cb, ca]
            rw [List.getElem?_eq_none (by omega)] at hAtJ; cases hAtJ
          subst hj1; simp [cb, ca, List.append_assoc] at hAtJ; subst hAtJ
          refine ⟨rfl, fun e he => ?_, fun _ _ _ h => by cases h⟩
          simp [Occurrence.event?, eLdCell] at he; rcases he with rfl
          exact ⟨by simp [extEventNoRel, Event.releaseOf?, AccessKind.writes], rfl, fun _ h => by cases h⟩
    · have hR0 : S.rankOffsetVal s₀ d₀ = 0 := by rw [S.rankOffset_eq, dif_neg hs]
      have hAtR0 : c6.pc rA = some (.ready (.rWaitStart (S.rankOffsetVal s₀ d₀))) := by
        rw [hPcR6, hR0]; simp [c0, l, Launch.initial, extRingLaunch, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, hs, v, droppedRoomWaitExtVariant, droppedRoomWaitRingVariant]
      refine ⟨[], c6, .nil c6, hNI6, ?_, rfl, fun j x hj hAt => by rw [List.getElem?_eq_none hj] at hAt; cases hAt⟩
      funext a'; by_cases hb : a' = rA
      · subst hb; simp [hAtR0]
      · simp [Function.update_of_ne hb]
  obtain ⟨csR0, c7, hR7, hNI7, hPc7, hMem7, hNR7⟩ := hRecvToWS
  -- Receiver steps: `waitStart` -> `ldStart` -> `stRecvChOff` -> `waitEnd` -> `ldEnd` -> `waitTail 0`
  have hAt7 : c7.pc rA = some (.ready (.rWaitStart (S.rankOffsetVal s₀ d₀))) := by rw [hPc7, Function.update_self]
  -- 6-step macro helper for receiver single-event fire
  let mkRStep := fun {u : Config ExtPC} (pc0 : ExtPC) => ext_step_segment (S := S) (v := v) (c := u) (a := rA) (pc := pc0)
  have hS7a := mkRStep _ hAt7
  let c7a : Config ExtPC := { c7 with history := c7.history ++ [.segment rA ∅ ∅], pc := Function.update c7.pc rA (((extRingLaunch S v).program rA).next (.rWaitStart (S.rankOffsetVal s₀ d₀)) c7.mem).cursor }
  have hNI7a : ∀ x ∈ c7a.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7a] at hx; rcases hx with hx | rfl; exact hNI7 x hx a' tr; simp [Occurrence.event?]
  have hS7b := ext_step_fire_wait (S := S) (v := v) (a := rA) (p := chStartOff c₀.val s₀.val d₀.val) (cmp := .ne) (n := 0) (m := eSysAcq) (k := fun _ => .rLdStart (S.rankOffsetVal s₀ d₀)) rfl (c := c7a)
    (by simp [c7a, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, eWaitNeZero, Next.cursor])
    ⟨d₀.val, rfl⟩ (by simpa [c7a, hMem7] using hMemSt6) (by simp [Cmp.holds, encodeOffset]) hNI7a
  let c7b : Config ExtPC := { mem := c7a.mem, history := c7a.history ++ [.issued rA (eWaitNeZero rA (chStartOff c₀.val s₀.val d₀.val))], pending := c7a.pending, pc := Function.update c7a.pc rA (some (.ready (.rLdStart (S.rankOffsetVal s₀ d₀)))) }
  have hNI7b : ∀ x ∈ c7b.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7b] at hx; rcases hx with hx | rfl; exact hNI7a x hx a' tr; simp [Occurrence.event?, eWaitNeZero]
  have hS7c := mkRStep _ (show c7b.pc rA = some (.ready (.rLdStart (S.rankOffsetVal s₀ d₀))) by simp [c7b])
  let c7c : Config ExtPC := { c7b with history := c7b.history ++ [.segment rA ∅ ∅], pc := Function.update c7b.pc rA (((extRingLaunch S v).program rA).next (.rLdStart (S.rankOffsetVal s₀ d₀)) c7b.mem).cursor }
  have hNI7c : ∀ x ∈ c7c.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7c] at hx; rcases hx with hx | rfl; exact hNI7b x hx a' tr; simp [Occurrence.event?]
  have hS7d := ext_step_fire_load (S := S) (v := v) (a := rA) (p := chStartOff c₀.val s₀.val d₀.val) (m := v.offsetLdMode) (k := fun vs => .rStRecvChOff (S.rankOffsetVal s₀ d₀) (decodeOffset (readNatD' (vs[0]?.join)))) rfl (c := c7c)
    (by simp [c7c, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, Next.cursor])
    ⟨d₀.val, rfl⟩ hNI7c
  let c7d : Config ExtPC := { mem := c7c.mem, history := c7c.history ++ [.issued rA (eLdCell rA (chStartOff c₀.val s₀.val d₀.val) v.offsetLdMode)], pending := c7c.pending, pc := Function.update c7c.pc rA (some (.ready (.rStRecvChOff (S.rankOffsetVal s₀ d₀) (decodeOffset (readNatD' (some (c7c.mem.cell (chStartOff c₀.val s₀.val d₀.val)))))))) }
  have hNI7d : ∀ x ∈ c7d.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7d] at hx; rcases hx with hx | rfl; exact hNI7c x hx a' tr; simp [Occurrence.event?, eLdCell]
  have hReadSt : decodeOffset (readNatD' (some (c7c.mem.cell (chStartOff c₀.val s₀.val d₀.val)))) = S.chStartVal c₀ s₀ d₀ := by
    simp [c7c, c7b, c7a, hMem7, hMemSt6, readNatD']
  have hS7e := mkRStep _ (show c7d.pc rA = some (.ready (.rStRecvChOff (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀))) by simp [c7d, hReadSt])
  let c7e : Config ExtPC := { c7d with history := c7d.history ++ [.segment rA ∅ ∅], pc := Function.update c7d.pc rA (((extRingLaunch S v).program rA).next (.rStRecvChOff (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)) c7d.mem).cursor }
  have hNI7e : ∀ x ∈ c7e.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7e] at hx; rcases hx with hx | rfl; exact hNI7d x hx a' tr; simp [Occurrence.event?]
  have hS7f := ext_step_fire_store (S := S) (v := v) (a := rA) (p := chRecvOffsetAddr c₀.val s₀.val d₀.val) (m := .plain) (val := .of .nat (S.chStartVal c₀ s₀ d₀)) (k := fun _ => .rWaitEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)) rfl (c := c7e)
    (by simp [c7e, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, eStNat, eStCell, v, droppedRoomWaitExtVariant, droppedRoomWaitRingVariant, Next.cursor])
    ⟨d₀.val, rfl⟩ hNI7e
  let c7f : Config ExtPC := { mem := c7e.mem.putCell (chRecvOffsetAddr c₀.val s₀.val d₀.val) (.of .nat (S.chStartVal c₀ s₀ d₀)), history := c7e.history ++ [.issued rA (eStNat rA (chRecvOffsetAddr c₀.val s₀.val d₀.val) .plain (S.chStartVal c₀ s₀ d₀))], pending := c7e.pending, pc := Function.update c7e.pc rA (some (.ready (.rWaitEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)))) }
  have hNI7f : ∀ x ∈ c7f.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7f] at hx; rcases hx with hx | rfl; exact hNI7e x hx a' tr; simp [Occurrence.event?, eStNat]
  have hS7g := mkRStep _ (show c7f.pc rA = some (.ready (.rWaitEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀))) by simp [c7f])
  let c7g : Config ExtPC := { c7f with history := c7f.history ++ [.segment rA ∅ ∅], pc := Function.update c7f.pc rA (((extRingLaunch S v).program rA).next (.rWaitEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)) c7f.mem).cursor }
  have hNI7g : ∀ x ∈ c7g.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7g] at hx; rcases hx with hx | rfl; exact hNI7f x hx a' tr; simp [Occurrence.event?]
  have hMemEn7g : c7g.mem.cell (chEndOff c₀.val s₀.val d₀.val) = .of .nat (encodeOffset (S.chEndVal c₀ s₀ d₀)) := by
    dsimp only [c7g, c7f, c7e, c7d, c7c, c7b, c7a]
    rw [DistState.cell_putCell_ne _ (by simp [chEndOff, chRecvOffsetAddr]), hMem7]; exact hMemEn6
  have hS7h := ext_step_fire_wait (S := S) (v := v) (a := rA) (p := chEndOff c₀.val s₀.val d₀.val) (cmp := .ne) (n := 0) (m := eSysAcq) (k := fun _ => .rLdEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)) rfl (c := c7g)
    (by simp [c7g, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, eWaitNeZero, Next.cursor])
    ⟨d₀.val, rfl⟩ hMemEn7g (by simp [Cmp.holds, encodeOffset]) hNI7g
  let c7h : Config ExtPC := { mem := c7g.mem, history := c7g.history ++ [.issued rA (eWaitNeZero rA (chEndOff c₀.val s₀.val d₀.val))], pending := c7g.pending, pc := Function.update c7g.pc rA (some (.ready (.rLdEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)))) }
  have hNI7h : ∀ x ∈ c7h.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7h] at hx; rcases hx with hx | rfl; exact hNI7g x hx a' tr; simp [Occurrence.event?, eWaitNeZero]
  have hS7i := mkRStep _ (show c7h.pc rA = some (.ready (.rLdEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀))) by simp [c7h])
  let c7i : Config ExtPC := { c7h with history := c7h.history ++ [.segment rA ∅ ∅], pc := Function.update c7h.pc rA (((extRingLaunch S v).program rA).next (.rLdEnd (S.rankOffsetVal s₀ d₀) (S.chStartVal c₀ s₀ d₀)) c7h.mem).cursor }
  have hNI7i : ∀ x ∈ c7i.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7i] at hx; rcases hx with hx | rfl; exact hNI7h x hx a' tr; simp [Occurrence.event?]
  have hS7j := ext_step_fire_load (S := S) (v := v) (a := rA) (p := chEndOff c₀.val s₀.val d₀.val) (m := v.offsetLdMode)
    (k := fun vs =>
      let rem := decodeOffset (readNatD' (vs[0]?.join)) - S.chStartVal c₀ s₀ d₀
      if 0 < rem then .rWaitTail (S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀) rem 0 else .done) rfl (c := c7i)
    (by simp [c7i, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, Next.cursor])
    ⟨d₀.val, rfl⟩ hNI7i
  have hReadEn : decodeOffset (readNatD' (some (c7i.mem.cell (chEndOff c₀.val s₀.val d₀.val)))) = S.chEndVal c₀ s₀ d₀ := by
    simp [c7i, c7h, hMemEn7g, readNatD']
  have hRemEq : S.chEndVal c₀ s₀ d₀ - S.chStartVal c₀ s₀ d₀ = S.chRouteLen c₀ s₀ d₀ := by
    unfold ExtRingSchema.chEndVal; omega
  have hLenPos : 0 < S.chRouteLen c₀ s₀ d₀ := by omega
  let baseOff := S.rankOffsetVal s₀ d₀ + S.chStartVal c₀ s₀ d₀
  let c7j : Config ExtPC := { mem := c7i.mem, history := c7i.history ++ [.issued rA (eLdCell rA (chEndOff c₀.val s₀.val d₀.val) v.offsetLdMode)], pending := c7i.pending, pc := Function.update c7i.pc rA (some (.ready (.rWaitTail baseOff (S.chRouteLen c₀ s₀ d₀) 0))) }
  have hS7j' : step l c7i (.agent rA) c7j := by simpa [l, c7j, hReadEn, hRemEq, hLenPos, baseOff] using hS7j
  have hNI7j : ∀ x ∈ c7j.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7j] at hx; rcases hx with hx | rfl; exact hNI7i x hx a' tr; simp [Occurrence.event?, eLdCell]
  -- Now `rWaitTail baseOff len 0` fires (since `tail = b1 * chunk ≥ chunk = chunkEnd len 0`)!
  have hS7k := mkRStep _ (show c7j.pc rA = some (.ready (.rWaitTail baseOff (S.chRouteLen c₀ s₀ d₀) 0)) by simp [c7j])
  let c7k : Config ExtPC := { c7j with history := c7j.history ++ [.segment rA ∅ ∅], pc := Function.update c7j.pc rA (((extRingLaunch S v).program rA).next (.rWaitTail baseOff (S.chRouteLen c₀ s₀ d₀) 0) c7j.mem).cursor }
  have hNI7k : ∀ x ∈ c7k.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7k] at hx; rcases hx with hx | rfl; exact hNI7j x hx a' tr; simp [Occurrence.event?]
  have hTail7k : c7k.mem.cell (chTailAddr c₀.val s₀.val d₀.val) = .of .nat (b1 * S.chunk) := by
    dsimp only [c7k, c7j, c7i, c7h, c7g, c7f, c7e, c7d, c7c, c7b, c7a]
    rw [DistState.cell_putCell_ne _ (by simp [chTailAddr, chRecvOffsetAddr]), hMem7]
    simpa using hTail6 hb1Pos
  have hTailGe : S.chunkEnd (S.chRouteLen c₀ s₀ d₀) 0 ≤ b1 * S.chunk := by
    unfold ExtRingSchema.chunkEnd
    have : 1 * S.chunk ≤ b1 * S.chunk := Nat.mul_le_mul_right _ hb1Pos
    omega
  have hS7l := ext_step_fire_wait (S := S) (v := v) (a := rA) (p := chTailAddr c₀.val s₀.val d₀.val) (cmp := .ge) (n := S.chunkEnd (S.chRouteLen c₀ s₀ d₀) 0) (m := eSysAcq)
    (k := fun _ => if 0 < S.numFields then .rLdField baseOff (S.chRouteLen c₀ s₀ d₀) 0 (0 * S.chunk) 0 else .rStHead baseOff (S.chRouteLen c₀ s₀ d₀) 0) rfl (c := c7k)
    (by simp [c7k, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, eWaitGe, Next.cursor])
    ⟨d₀.val, rfl⟩ hTail7k hTailGe hNI7k
  let c7l : Config ExtPC := { mem := c7k.mem, history := c7k.history ++ [.issued rA (eWaitGe rA (chTailAddr c₀.val s₀.val d₀.val) (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) 0))], pending := c7k.pending, pc := Function.update c7k.pc rA (some (.ready (.rLdField baseOff (S.chRouteLen c₀ s₀ d₀) 0 0 0))) }
  have hS7l' : step l c7k (.agent rA) c7l := by simpa [l, c7l, hNf, eWaitGe] using hS7l
  have hNI7l : ∀ x ∈ c7l.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7l] at hx; rcases hx with hx | rfl; exact hNI7k x hx a' tr; simp [Occurrence.event?, eWaitGe]
  -- Receiver loads field `0` of token `0` (plain load of `slot 0, field 0`!) — STOP receiver before `rStHead`!
  let fZero : Fin S.numFields := ⟨0, hNf⟩
  have hS7m := mkRStep _ (show c7l.pc rA = some (.ready (.rLdField baseOff (S.chRouteLen c₀ s₀ d₀) 0 0 0)) by simp [c7l])
  let c7m : Config ExtPC := { c7l with history := c7l.history ++ [.segment rA ∅ ∅], pc := Function.update c7l.pc rA (((extRingLaunch S v).program rA).next (.rLdField baseOff (S.chRouteLen c₀ s₀ d₀) 0 0 0) c7l.mem).cursor }
  have hNI7m : ∀ x ∈ c7m.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c7m] at hx; rcases hx with hx | rfl; exact hNI7l x hx a' tr; simp [Occurrence.event?]
  have hS7n := ext_step_fire_load (S := S) (v := v) (a := rA) (p := S.slotAddr c₀.val s₀.val d₀.val (0 % S.ringCap) fZero) (m := .plain)
    (k := fun vs => .rStOut baseOff (S.chRouteLen c₀ s₀ d₀) 0 0 0 ((vs[0]?.join).getD (.of .nat 0))) rfl (c := c7m)
    (by simp [c7m, extRingLaunch, extRingProgram, rA, extRecvGroup, hDiv, c₀.isLt, s₀.isLt, d₀.isLt, extRecvNext, hNf, fZero, Next.cursor])
    ⟨d₀.val, S.slotAddr_space _ _ _ _ _⟩ hNI7m
  let c8 : Config ExtPC :=
    { mem := c7m.mem
      history := c7m.history ++ [.issued rA (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val (0 % S.ringCap) fZero) .plain)]
      pending := c7m.pending
      pc := Function.update c7m.pc rA (some (.ready (.rStOut baseOff (S.chRouteLen c₀ s₀ d₀) 0 0 0 (c7m.mem.cell (S.slotAddr c₀.val s₀.val d₀.val (0 % S.ringCap) fZero))))) }
  have hNI8 : ∀ x ∈ c8.history, ∀ a' tr, x.event? ≠ some (a', .initiate tr) := fun x hx a' tr => by
    simp [c8] at hx; rcases hx with hx | rfl; exact hNI7m x hx a' tr; simp [Occurrence.event?, eLdCell]
  -- 4. Now sender enters chunk `b1` (with `roomWait = false`, NO `waitHead`!) and overwrites `slot 0` (`S.ringCap % S.ringCap = 0`)!
  have hAtS8 : c8.pc sA = some (.ready (.sWriteField b1 (b1 * S.chunk) 0)) := by
    have hEq6 : c8.pc sA = c6.pc sA := by
      simp [c8, c7m, c7l, c7k, c7j, c7i, c7h, c7g, c7f, c7e, c7d, c7c, c7b, c7a, hPc7, Function.update_of_ne hSR]
    rw [hEq6, hPc6 hb1Pos, Function.update_self]
    simp [extSenderEnterChunk, show b1 * S.chunk < S.chRouteLen c₀ s₀ d₀ by omega, v, droppedRoomWaitExtVariant, droppedRoomWaitRingVariant, hNf]
  let remChunk := S.chunkEnd (S.chRouteLen c₀ s₀ d₀) b1 - b1 * S.chunk
  obtain ⟨cs9, c9, hR9, _, _, _, _, hHist9, hOcc9⟩ :=
    ext_sender_run_chunk_tokens (v := v) rfl c₀ s₀ d₀ b1 hNf remChunk (b1 * S.chunk)
      (by dsimp only [remChunk, ExtRingSchema.chunkEnd]; omega) hNI8 (fun _ => hAtS8)
  have hCapIn : S.ringCap < b1 * S.chunk + remChunk := by
    dsimp only [remChunk, ExtRingSchema.chunkEnd]; omega
  obtain ⟨wIdx, hwGe, hwLt, hwAt⟩ := hOcc9 S.ringCap hb1MulLe hCapIn fZero
  obtain ⟨ext9, hExt9⟩ := hR9.history_ext
  let rIdx := c7m.history.length
  have hrLtW : rIdx < wIdx := by dsimp only [rIdx]; simp [c8] at hwGe; omega
  have hrAt9 : c9.history[rIdx]? = some (.issued rA (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val 0 fZero) .plain)) := by
    rw [hExt9, List.getElem?_append_left (by simp [c8, rIdx])]
    simp [c8, rIdx]
  have hwAt9 : c9.history[wIdx]? = some (.issued sA (eStCell sA (S.slotAddr c₀.val s₀.val d₀.val 0 fZero) .plain (S.itemVal c₀ s₀ d₀ S.ringCap fZero))) := by
    simpa [Nat.mod_self] using hwAt
  -- Assemble full run `c0 → c9`
  have hRun04 : Run l c0 _ c4 := .cons hStS1 (.cons hStS2 (.cons hStS3 (.cons hStS4 (.nil c4))))
  have hRun78 : Run l c7 _ c8 :=
    .cons hS7a (.cons hS7b (.cons hS7c (.cons hS7d (.cons hS7e (.cons hS7f (.cons hS7g (.cons hS7h (.cons hS7i (.cons hS7j' (.cons hS7k (.cons hS7l' (.cons hS7m (.cons hS7n (.nil c8))))))))))))))
  have hRunAll : Run l c0 _ c9 :=
    ext_run_trans (ext_run_trans (ext_run_trans (ext_run_trans (ext_run_trans hRun04 hR5) hR6) hR7) hRun78) hR9
  -- Every occurrence by `rA` in `c9.history` has ZERO releases/bumps/initiations/deliveries!
  have hNoRelR : ∀ (j : Nat) (x : Occurrence), c9.history[j]? = some x → x.program? = some rA →
      (∀ e, x.event? = some e → extEventNoRel e.2 = Bool.true ∧ e.2.bump? = none ∧ ∀ tr, e.2 ≠ .initiate tr) ∧
      (∀ b tr st, x ≠ .delivered b tr st) := by
    intro j x hAt hPr
    by_cases hj8 : c8.history.length ≤ j
    · have hS := hHist9 j x hj8 hAt; rw [hPr] at hS; exact absurd (Option.some.inj hS).symm hSR
    · have hAt8 : c8.history[j]? = some x := by rw [hExt9, List.getElem?_append_left (by omega)] at hAt; exact hAt
      by_cases hj7 : c7.history.length ≤ j
      · -- `j` is in the 14 steps `c7 → c8` (none is a release/bump/initiate/delivered!)
        have hCheck14 : ∀ (z : Occurrence),
            z ∈ [.segment rA ∅ ∅, .issued rA (eWaitNeZero rA (chStartOff c₀.val s₀.val d₀.val)),
              .segment rA ∅ ∅, .issued rA (eLdCell rA (chStartOff c₀.val s₀.val d₀.val) v.offsetLdMode),
              .segment rA ∅ ∅, .issued rA (eStNat rA (chRecvOffsetAddr c₀.val s₀.val d₀.val) .plain (S.chStartVal c₀ s₀ d₀)),
              .segment rA ∅ ∅, .issued rA (eWaitNeZero rA (chEndOff c₀.val s₀.val d₀.val)),
              .segment rA ∅ ∅, .issued rA (eLdCell rA (chEndOff c₀.val s₀.val d₀.val) v.offsetLdMode),
              .segment rA ∅ ∅, .issued rA (eWaitGe rA (chTailAddr c₀.val s₀.val d₀.val) (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) 0)),
              .segment rA ∅ ∅, .issued rA (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val (0 % S.ringCap) fZero) .plain)] →
            (∀ e, z.event? = some e → extEventNoRel e.2 = Bool.true ∧ e.2.bump? = none ∧ ∀ tr, e.2 ≠ .initiate tr) ∧
            (∀ b tr st, z ≠ .delivered b tr st) := by
          intro z hz
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hz
          rcases hz with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals
            refine ⟨fun e he => ?_, fun _ _ _ h => by cases h⟩
            first
            | (cases he; done)
            | (cases he
               exact ⟨rfl, rfl, fun _ h => by dsimp only [eWaitNeZero, eLdCell, eStNat, eStCell, eWaitGe] at h; cases h⟩)
        have hEq8 : c8.history = c7.history ++
            [.segment rA ∅ ∅, .issued rA (eWaitNeZero rA (chStartOff c₀.val s₀.val d₀.val)),
             .segment rA ∅ ∅, .issued rA (eLdCell rA (chStartOff c₀.val s₀.val d₀.val) v.offsetLdMode),
             .segment rA ∅ ∅, .issued rA (eStNat rA (chRecvOffsetAddr c₀.val s₀.val d₀.val) .plain (S.chStartVal c₀ s₀ d₀)),
             .segment rA ∅ ∅, .issued rA (eWaitNeZero rA (chEndOff c₀.val s₀.val d₀.val)),
             .segment rA ∅ ∅, .issued rA (eLdCell rA (chEndOff c₀.val s₀.val d₀.val) v.offsetLdMode),
             .segment rA ∅ ∅, .issued rA (eWaitGe rA (chTailAddr c₀.val s₀.val d₀.val) (S.chunkEnd (S.chRouteLen c₀ s₀ d₀) 0)),
             .segment rA ∅ ∅, .issued rA (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val (0 % S.ringCap) fZero) .plain)] := by
          simp [c8, c7m, c7l, c7k, c7j, c7i, c7h, c7g, c7f, c7e, c7d, c7c, c7b, c7a, List.append_assoc]
        rw [hEq8, List.getElem?_append_right hj7] at hAt8
        exact hCheck14 x (List.mem_of_getElem? hAt8)
      · obtain ⟨ext7, hExt7⟩ := hR7.history_ext
        have hAt7' : c7.history[j]? = some x := by
          obtain ⟨e, he⟩ := hRun78.history_ext
          rw [he, List.getElem?_append_left (by omega)] at hAt8; exact hAt8
        by_cases hj6 : c6.history.length ≤ j
        · exact (hNR7 j x hj6 hAt7').2
        · have hAt6 : c6.history[j]? = some x := by rw [hExt7, List.getElem?_append_left (by omega)] at hAt7'; exact hAt7'
          have hS := hAllS6 j x hAt6; rw [hPr] at hS; exact absurd (Option.some.inj hS).symm hSR
  -- Apply `¬ DataRace` to get contradiction!
  apply hDRF _ _ hRunAll
  refine ⟨rIdx, wIdx,
    .issued rA (eLdCell rA (S.slotAddr c₀.val s₀.val d₀.val 0 fZero) .plain),
    .issued sA (eStCell sA (S.slotAddr c₀.val s₀.val d₀.val 0 fZero) .plain (S.itemVal c₀ s₀ d₀ S.ringCap fZero)),
    S.slotAddr c₀.val s₀.val d₀.val 0 fZero, .load, .store, .plain, .plain,
    hrLtW, hrAt9, hwAt9,
    by simp [Occurrence.access, eLdCell, Event.accesses],
    by simp [Occurrence.access, eStCell, Event.accesses],
    Or.inr rfl,
    by simp [Mode.AtomicFor],
    fun hHB => ?_⟩
  have hProg := ext_no_hb_out_of_agent hNoRelR hrAt9 rfl hwAt9 hHB
  simp [Occurrence.program?] at hProg
  exact hSR hProg

/-- **Negative control (extended K25) — dropped chunk room wait (`roomWait := false`) breaks `DRF`.** -/
theorem neg_ext_k25_droppedRoomWait_not_drf (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchState E σ₀)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks)
    (hWrap : E.ringCap < E.chRouteLen c₀ s₀ d₀) :
    ¬ DRF (extendedDispatchLaunch E droppedRoomWaitExtVariant) σ₀ :=
  neg_ext_droppedRoomWait_not_drf (extK25Schema E) σ₀ hAfter.ringInit c₀ s₀ d₀ hWrap
    ⟨0, by dsimp only [extK25Schema]; have := E.hHidden; omega⟩

/-- **Negative control (extended K26) — dropped chunk room wait (`roomWait := false`) breaks `DRF`.** -/
theorem neg_ext_k26_droppedRoomWait_not_drf (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchState E σ₀)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks)
    (hWrap : E.ringCap < E.chRouteLen c₀ s₀ d₀) :
    ¬ DRF (extendedCachedDispatchLaunch E droppedRoomWaitExtVariant) σ₀ :=
  neg_ext_droppedRoomWait_not_drf (extK26Schema E) σ₀ hAfter.ringInit c₀ s₀ d₀ hWrap
    ⟨0, by dsimp only [extK26Schema]; have := E.hHidden; omega⟩

/-! ## 10. Concrete Non-Vacuity Witness (`numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`) -/

/-- Concrete multi-channel, multi-hidden, chunked wrap-around witness:
- `numRanks = 2`, `numChannels = 2`, `hidden = 2`, `chunk = 2`, `ringCap = 2`,
- `numTokens = 6` (3 tokens per channel: channel 0 owns `{0, 1, 2}`, channel 1 owns `{3, 4, 5}`),
- `numExperts = 4` (`{0, 1}` on rank 0, `{2, 3}` on rank 1), `topK = 2`,
- On rank 0, tokens `0, 1, 2` all route to both rank 0 and rank 1 (`chRouteLen 0 0 1 = 3 > ringCap = 2`),
  directly exercising chunked ring wrap-around (`chunk = 2, ringCap = 2`) and multi-channel slicing! -/
noncomputable def concreteExtWitnessParams : ExtendedDispatchParams where
  numRanks := 2
  numChannels := 2
  hChannels := by decide
  numTokens := 6
  hidden := 2
  hHidden := by decide
  numExperts := 4
  topK := 2
  ringCap := 2
  hCap := by decide
  chunk := 2
  hChunkPos := by decide
  hChunkLeCap := by decide
  topkIdx s t k :=
    match s.val, t.val, k.val with
    | 0, 0, 0 | 0, 1, 0 | 0, 2, 0 => some ⟨0, by decide⟩
    | 0, 0, 1 | 0, 1, 1 | 0, 2, 1 => some ⟨2, by decide⟩
    | 0, 3, 0 | 0, 4, 0 | 0, 5, 0 => some ⟨2, by decide⟩
    | 0, 3, 1 | 0, 4, 1 | 0, 5, 1 => some ⟨3, by decide⟩
    | 1, 0, 0 | 1, 1, 0 | 1, 2, 0 => some ⟨0, by decide⟩
    | 1, 0, 1 | 1, 1, 1 | 1, 2, 1 => some ⟨1, by decide⟩
    | 1, 3, 0 | 1, 4, 0 | 1, 5, 0 => some ⟨1, by decide⟩
    | 1, 3, 1 | 1, 4, 1 | 1, 5, 1 => some ⟨3, by decide⟩
    | _, _, _ => none
  topkWeight _ _ _ := 1 / 2
  payloadH s t h := (100 * s.val + 10 * t.val + h.val + 1 : Nat)

/-- The concrete witness satisfies `SourceBounded` (`0 < 2 ≤ 8`, `topK = 2 ≤ 32`, `2 ∣ 4`). -/
theorem concreteExtWitness_sourceBounded :
    SourceBounded concreteExtWitnessParams.toDispatchParams where
  numRanksPos := by decide
  numRanksLe8 := by decide
  topKLe32 := by decide
  expertsDiv := ⟨2, rfl⟩

/-- Concrete non-vacuity witness for **extended K25**: discharges `AfterNotifyExtDispatchState`
and exhibits a complete, race-free run satisfying `ExtK25DispatchPost` (including `MoEDispatch`
across both hidden coordinates `h ∈ {0, 1}`, both channels `c ∈ {0, 1}`, `chunk = 2`, `ringCap = 2`,
`recv_channel_offset`, and `send_head`). -/
theorem concreteExtWitness_k25_nonVacuous (σ' : DistState) :
    let σ₀ := witnessExtDispatchState concreteExtWitnessParams σ'
    AfterNotifyExtDispatchState concreteExtWitnessParams σ₀ ∧
    ∃ sched f,
      Run (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial σ₀) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      ExtK25DispatchPost concreteExtWitnessParams σ₀ f := by
  intro σ₀
  have hAfter := afterNotifyExtDispatch_satisfiable concreteExtWitnessParams σ'
  obtain ⟨hSnd, hDrf, hNF, hCan, hComp, hImpl⟩ :=
    extendedDispatch_correct concreteExtWitnessParams σ₀ hAfter
  obtain ⟨sched, f, hRun, hDone, hNoRace⟩ := hComp
  exact ⟨hAfter, sched, f, hRun, hDone, hNoRace, hImpl.2 sched f hRun hDone⟩

/-- Concrete non-vacuity witness for **extended K26**: discharges `AfterNotifyExtCachedDispatchState`
and exhibits a complete, race-free run satisfying `ExtK26CachedDispatchPost` (including fresh
`MoEDispatch` across both hidden coordinates and cached-metadata frame preservation). -/
theorem concreteExtWitness_k26_nonVacuous (σ' : DistState) :
    let σ₀ := witnessExtCachedDispatchState concreteExtWitnessParams σ'
    AfterNotifyExtCachedDispatchState concreteExtWitnessParams σ₀ ∧
    ∃ sched f,
      Run (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial σ₀) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      ExtK26CachedDispatchPost concreteExtWitnessParams σ₀ f := by
  intro σ₀
  have hAfter := afterNotifyExtCachedDispatch_satisfiable concreteExtWitnessParams σ'
  obtain ⟨hSnd, hDrf, hNF, hCan, hComp, hImpl⟩ :=
    extendedCachedDispatch_correct concreteExtWitnessParams σ₀ hAfter
  obtain ⟨sched, f, hRun, hDone, hNoRace⟩ := hComp
  exact ⟨hAfter, sched, f, hRun, hDone, hNoRace, hImpl.2 sched f hRun hDone⟩

/-- Concrete non-vacuity check on the dropped chunk room-wait negative control:
channel `0` route `0 → 1` carries `3 > ringCap = 2` tokens, so `droppedRoomWaitExtVariant` fails
`DRF` on `concreteExtWitnessParams`. -/
theorem concreteExtWitness_neg_droppedRoomWait (σ' : DistState) :
    ¬ DRF (extendedDispatchLaunch concreteExtWitnessParams droppedRoomWaitExtVariant)
        (witnessExtDispatchState concreteExtWitnessParams σ') := by
  apply neg_ext_k25_droppedRoomWait_not_drf concreteExtWitnessParams _
    (afterNotifyExtDispatch_satisfiable concreteExtWitnessParams σ')
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
  unfold ExtendedDispatchParams.chRouteLen ExtendedDispatchParams.chRouteTokens
    ExtendedDispatchParams.chSliceTokens ExtendedDispatchParams.tokenStart
    ExtendedDispatchParams.tokenEnd ExtendedDispatchParams.tokensPerChannel
    ExtendedDispatchParams.toDispatchParams DispatchParams.tokenToRank
    DispatchParams.numLocalExperts concreteExtWitnessParams
  decide

/-! ## 11. Axiom Cleanliness & Zero-Trust-Assumption Audits -/

#axiomsClean SourceBounded.numLocalExperts_mul
#axiomsClean SourceBounded.owner_val_eq_div
#axiomsClean SourceBounded.existsUnique_owner
#axiomsClean twoRankFixtureParams_sourceBounded
#axiomsClean ringSenderNext_backed_by_kernels
#axiomsClean ringRecvNext_backed_by_kernels
#axiomsClean ringLaunch_emit_backed_by_kernels
#axiomsClean ringLaunch_run_history_backed_by_kernels
#axiomsClean parametricDispatch_repaired_backed_by_kernels
#axiomsClean parametricCachedDispatch_repaired_backed_by_kernels
#axiomsClean parametricDispatch_unrepairedHead_backed_by_kernels
#axiomsClean parametricCachedDispatch_unrepairedHead_backed_by_kernels
#axiomsClean parametricDispatch_unmodifiedOffsetLd_backed_by_kernels
#axiomsClean parametricCachedDispatch_unmodifiedOffsetLd_backed_by_kernels
#axiomsClean extRingLaunch_emit_backed_by_kernels
#axiomsClean extRingLaunch_soundLaunch
#axiomsClean extRingLaunch_drf
#axiomsClean extRingLaunch_noFault
#axiomsClean extRingLaunch_canComplete
#axiomsClean extRingLaunch_completes
#axiomsClean extRingLaunch_complete_post
#axiomsClean extRingLaunch_implementsAll
#axiomsClean afterNotifyExtDispatch_satisfiable
#axiomsClean extendedDispatch_soundLaunch
#axiomsClean extendedDispatch_drf
#axiomsClean extendedDispatch_noFault
#axiomsClean extendedDispatch_canComplete
#axiomsClean extendedDispatch_completes
#axiomsClean extendedDispatch_implementsAll
#axiomsClean extendedDispatch_correct
#axiomsClean afterNotifyExtCachedDispatch_satisfiable
#axiomsClean extendedCachedDispatch_soundLaunch
#axiomsClean extendedCachedDispatch_drf
#axiomsClean extendedCachedDispatch_noFault
#axiomsClean extendedCachedDispatch_canComplete
#axiomsClean extendedCachedDispatch_completes
#axiomsClean extendedCachedDispatch_implementsAll
#axiomsClean extendedCachedDispatch_correct
#axiomsClean extK25_specialization_recovers_dispatch
#axiomsClean extK26_specialization_recovers_cachedDispatch
#axiomsClean neg_ext_k25_corruptRankPrefix_breaks_moeDispatch
#axiomsClean neg_ext_k26_corruptRankPrefix_breaks_moeDispatch
#axiomsClean neg_ext_droppedRoomWait_not_drf
#axiomsClean neg_ext_k25_droppedRoomWait_not_drf
#axiomsClean neg_ext_k26_droppedRoomWait_not_drf
#axiomsClean concreteExtWitness_sourceBounded
#axiomsClean concreteExtWitness_k25_nonVacuous
#axiomsClean concreteExtWitness_k26_nonVacuous
#axiomsClean concreteExtWitness_neg_droppedRoomWait

/--
info: Trust assumptions used by SourceBounded.existsUnique_owner:
  none
-/
#guard_msgs in #print_trust_assumptions SourceBounded.existsUnique_owner

/--
info: Trust assumptions used by twoRankFixtureParams_sourceBounded:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankFixtureParams_sourceBounded

/--
info: Trust assumptions used by ringSenderNext_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions ringSenderNext_backed_by_kernels

/--
info: Trust assumptions used by ringRecvNext_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions ringRecvNext_backed_by_kernels

/--
info: Trust assumptions used by ringLaunch_run_history_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions ringLaunch_run_history_backed_by_kernels

/--
info: Trust assumptions used by parametricDispatch_repaired_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_repaired_backed_by_kernels

/--
info: Trust assumptions used by parametricCachedDispatch_repaired_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_repaired_backed_by_kernels

/--
info: Trust assumptions used by parametricDispatch_unrepairedHead_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_unrepairedHead_backed_by_kernels

/--
info: Trust assumptions used by parametricCachedDispatch_unrepairedHead_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_unrepairedHead_backed_by_kernels

/--
info: Trust assumptions used by parametricDispatch_unmodifiedOffsetLd_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_unmodifiedOffsetLd_backed_by_kernels

/--
info: Trust assumptions used by parametricCachedDispatch_unmodifiedOffsetLd_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_unmodifiedOffsetLd_backed_by_kernels

/--
info: Trust assumptions used by extRingLaunch_emit_backed_by_kernels:
  none
-/
#guard_msgs in #print_trust_assumptions extRingLaunch_emit_backed_by_kernels

/--
info: Trust assumptions used by extendedDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions extendedDispatch_correct

/--
info: Trust assumptions used by extendedCachedDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCachedDispatch_correct

/--
info: Trust assumptions used by extK25_specialization_recovers_dispatch:
  none
-/
#guard_msgs in #print_trust_assumptions extK25_specialization_recovers_dispatch

/--
info: Trust assumptions used by extK26_specialization_recovers_cachedDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions extK26_specialization_recovers_cachedDispatch

/--
info: Trust assumptions used by neg_ext_k25_corruptRankPrefix_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_ext_k25_corruptRankPrefix_breaks_moeDispatch

/--
info: Trust assumptions used by neg_ext_k26_corruptRankPrefix_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_ext_k26_corruptRankPrefix_breaks_moeDispatch

/--
info: Trust assumptions used by neg_ext_k25_droppedRoomWait_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_ext_k25_droppedRoomWait_not_drf

/--
info: Trust assumptions used by neg_ext_k26_droppedRoomWait_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_ext_k26_droppedRoomWait_not_drf

/--
info: Trust assumptions used by concreteExtWitness_sourceBounded:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtWitness_sourceBounded

/--
info: Trust assumptions used by concreteExtWitness_k25_nonVacuous:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtWitness_k25_nonVacuous

/--
info: Trust assumptions used by concreteExtWitness_k26_nonVacuous:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtWitness_k26_nonVacuous

/--
info: Trust assumptions used by concreteExtWitness_neg_droppedRoomWait:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtWitness_neg_droppedRoomWait

end VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
