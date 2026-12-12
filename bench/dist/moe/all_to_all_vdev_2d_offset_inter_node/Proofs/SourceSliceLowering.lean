-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: complete source-ABI lowering for all 14 compiled repaired D3 slices in RepairedSourceCuts.lean (plus C2 no-quiet negative slice and SET 2 sharpness control), real source address layout & D3HostLaunch2x2 bounds, and Work.ReadFree agentProgramLocal SoundLaunch helpers (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceNegative
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Real Source-Slice ABI, Address Layout, and Complete 14/14 Slice Lowering (`#1534`)

This module bridges ALL 14 compiled repaired slices in `Proofs/RepairedSourceCuts.lean`
(11 verbatim + 3 specialized) and the C2 negative-control slice in
`Proofs/RepairedSourceNegative.lean` to the real source ABI and `agentProgramLocal` cursor
execution:

1. **Real source symmetric heap & byte-range resolver (`srcSymm`, `srcByteRange`):**
   Uses ONLY the real source regions (`signal_pad`, `transfer_buffer`, `recv_splits_offsets`,
   `in_splits_offsets`, `trans_in_splits_offsets`, `relay_splits`, `input`, `output`,
   `out_splits`, `grid_barrier_signal`) with element byte widths matching the source dtypes
   (`bf16 = 2`, `i32 = 4`, `i64 = 8`). Zero invented separate signal or staging regions.
2. **Explicit source address layout & `D3HostLaunch2x2` bounds (`srcToModelAddr`):**
   Maps every active source cell injectively into `ForwardingModel`'s cell layout, proving
   pairwise disjointness (including Hop-1 `transfer_buffer` vs. Hop-2 `fwd_buffer` inside the
   single `transfer_buffer` region, and all `signal_pad` offsets `0, 1, 2, 5, 6`) and proving
   every source offset lies strictly inside the host-allocated bounds of `D3HostLaunch2x2`
   (`H1: splitMetaBound`, `H2: dataMetaBound`, `signalBufBound`, `posTokenLen`, `FitsRelay`).
3. **Complete 14/14 compiled-slice lowerings (closing PR #1562's 10/14 gap):**
   - Slices 1–10 (verbatim): `c8ZeroSlice`, `openPeBarSlice`, `gr1Slice`, `hop1PushTailSlice`,
     `c3MetaWaitSlice`, `c4RelayWaitSlice`, `c11QuietSignalSlice`, `gr2Slice`, `c12C14WaitsSlice`,
     `closeBarSlice` — lowered with carried `(deliveredCount, gridPhase, teamPhase)` and
     arbitrary `BlockState` (requiring only `st.numPids 0 = 2` for `c4RelayWaitSlice`).
   - Slice 11 (`metaExchangeSlice`): lowered via `srcWarpArgs r` (`metaWarp r = .group ⟨r, [0]⟩ 0`,
     `warp_id = 0`, `num_warps = 1`) to all 8 `putmem_signal_nbi_warp` `.initiate` events targeting
     `recv_splits_offsets` and `signal_pad[0]` (`ADD 1`), PLUS theorem `metaExchange_cta_refused`
     proving `Cursor.prepare` returns `none` on block agent `metaCta r` because `Shmem.lowerCopy`
     enforces `isWarp ctx.issuer` (Divergence 4).
   - Slice 12 (`hop1PutSlice`): parametric symbolic `Cursor.prepare` / `Cursor.resume` lowering
     for arbitrary `r : Fin 4` and arbitrary `p : Params`, executing all 24 steps (12 `.atomic .gpu .relaxed`
     `ld`s of `in_splits_offsets` / `trans_in_splits_offsets`, 4 Hop-1 data puts into `transfer_buffer`,
     and 8 C10 descriptor puts into `relay_splits[0..7]`) and leaving `deliveredCount = 12`.
   - Slice 13 (`c11FwdPutSlice`): parametric symbolic `Cursor.prepare` / `Cursor.resume` lowering
     for arbitrary `r : Fin 4` and arbitrary `p : Params`, executing all 12 steps (8 `.atomic .gpu .relaxed`
     `ld`s of `relay_splits[0..7]` and 4 Hop-2 forwarding puts from `transfer_buffer` to
     `fwd_buffer = transfer_buffer + 3 * p.maxNumToken * p.H`) and leaving `deliveredCount = 4`.
   - Slice 14 (`c13PullSlice`): proves the exact signed front-end boundary — `c13PullSlice`
     executes its 3 `ld`s (`out_source_offset`, `out_splits`, `recv_offsets`) cleanly, its
     `getmem_block` call lowers via `Shmem.Call.lower` to a blocking (`completesInCall = true`)
     own-rank transfer (`pe = rank`) from `fwd_buffer` into `output`, and `Cursor.prepare`
     returns `none` strictly because `Segments.lowerShmem` enforces `guard (!t.completesInCall)`.
4. **Negative-control slice lowerings:**
   - `hop1PushTailNoQuietSlice` (from `RepairedSourceNegative.lean`) with carried `deliveredCount = 12`.
   - `c11WrongValSlice` (mutating `SET 1` to `SET 2` in `c11QuietSignalSlice`) for the `SET 1`/`EQ 1`
     liveness sharpness control. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLowering
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceNegative
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private visitWork visitNodes visitNode visitSite visitIterations lowerSite lowerShmem lowerDL lowerExtra stepPrefixCode stepPrefixStmt Prefix.run bytesAt scalarAddress operandAddress operandValue operandNat nvSignalOperand readOperand pointerAddr scalarNat CallSite.checkedReading CallSite.operandType operandName SignalStorage.agrees noAtomicStmt projectAccess seedInactive iterationBindings natBindings intBindings natReg intReg from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 24000
set_option maxHeartbeats 60000000
set_option linter.unusedVariables false

/-! ## 1. Real Source Symmetric Heap, Byte-Range Resolver, Agents, and `LaunchArgs` -/

/-- Element width in bytes matching the pinned/repaired D3 pointer dtypes:
`bf16 = 2` (`input`, `output`, `transfer_buffer`), `i64 = 8` (`signal_pad`, `grid_barrier_signal`),
and `i32 = 4` (split/offset metadata buffers). -/
def elemBytesOf : RegionName → Nat
  | "input" | "output" | "transfer_buffer" => 2
  | "signal_pad" | "grid_barrier_signal" => 8
  | _ => 4

/-- Static memory-independent byte-range resolver for the real source regions (`ByteRangeRespects ∅`).
Maps a `bytes`-byte transfer at `base` to `bytes / elemBytesOf base.region` contiguous cells. -/
def srcByteRange (_ : BlockState) (base : Addr) (_ : Option Nat) (bytes : Nat) : Option (List Addr) :=
  let eb := elemBytesOf base.region
  if bytes % eb = 0 then
    some ((List.range (bytes / eb)).map fun k => { base with offset := base.offset + k })
  else none

/-- Real symmetric heap regions of `all_to_all_vdev_2d_offset_inter_node_fixed.py`.
`output` and `out_splits` are local (non-symmetric); zero invented signal or staging regions. -/
def srcSymm : RegionName → Bool
  | "signal_pad" | "transfer_buffer" | "recv_splits_offsets"
  | "in_splits_offsets" | "trans_in_splits_offsets" | "relay_splits" | "input" => Bool.true
  | _ => Bool.false

/-- Warp 0 of CTA 0 on rank `r`: the warp agent executing `metaExchangeSlice`'s
`putmem_signal_nbi_warp` loop (`warp_id = 0, num_warps = 1`). -/
def metaWarp (r : Fin 4) : Agent := .group ⟨r.val, [0]⟩ 0

theorem metaWarp_within_metaCta (r : Fin 4) : (metaWarp r).within (metaCta r) := rfl

theorem metaWarp_rankOf (r : Fin 4) : (metaWarp r).rankOf = r.val := rfl

theorem metaWarp_cta (r : Fin 4) : (metaWarp r).cta? = some ⟨r.val, [0]⟩ := rfl

theorem metaWarp_inj {r₁ r₂ : Fin 4} (h : metaWarp r₁ = metaWarp r₂) : r₁ = r₂ := by
  simp only [metaWarp, Agent.group.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1.1

/-- Real CTA `LaunchArgs` on rank `r`, program id `pid ∈ {0, 1}`, using ONLY real source
regions (`signal_pad` as `.nvshmem true`, `grid_barrier_signal` as `.int64`), `peBar = .rendezvous 1`,
and `gridBar r = .rendezvous (4 * (r + 1))`. -/
def srcCtaArgs (r : Fin 4) (pid : Nat) : LaunchArgs where
  agent := .cta ⟨r.val, [pid]⟩
  numRanks := 4
  symmetric := srcSymm
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  byteRange := srcByteRange
  collectiveReady := fun _ => Bool.true
  teamKey := 0
  cooperativeGrid := some (2 * r.val + 2, 2)
  signalRegion := fun addr =>
    if addr.region == "signal_pad" then some (.nvshmem Bool.true)
    else if addr.region == "grid_barrier_signal" then some .int64
    else none

/-- Real warp `LaunchArgs` on rank `r` (`agent = metaWarp r = .group ⟨r, [0]⟩ 0`) for
`metaExchangeSlice`'s `putmem_signal_nbi_warp` loop. -/
def srcWarpArgs (r : Fin 4) : LaunchArgs where
  agent := metaWarp r
  numRanks := 4
  symmetric := srcSymm
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false
  byteRange := srcByteRange
  collectiveReady := fun _ => Bool.true
  teamKey := 0
  cooperativeGrid := some (2 * r.val + 2, 2)
  signalRegion := fun addr =>
    if addr.region == "signal_pad" then some (.nvshmem Bool.true)
    else if addr.region == "grid_barrier_signal" then some .int64
    else none

theorem srcCtaArgs_byteRange (r : Fin 4) (pid : Nat) (Q : Set BlockCell) :
    (srcCtaArgs r pid).ByteRangeRespects Q := by
  intro _ _ _ _ _ _; rfl

theorem srcWarpArgs_byteRange (r : Fin 4) (Q : Set BlockCell) :
    (srcWarpArgs r).ByteRangeRespects Q := by
  intro _ _ _ _ _ _; rfl

/-- Attach carried `deliveredCount`, `gridPhase`, and `teamPhase` to a compiled slice cursor. -/
def withCursorState (pc : Cursor) (dc gp tp : Nat) : Cursor :=
  { pc with deliveredCount := dc, gridPhase := gp, teamPhase := tp }

/-- Prepend a pure scalar register initialization statement (`tgt_relay` or `warp_id`) to a cursor's
work list, avoiding any initial-register precondition on `DistState`. -/
def prependAssign (pc : Cursor) (stmt : Stmt) : Cursor :=
  { pc with work := .code [.code [stmt]] :: pc.work }

/-! ## 2. Real Source Physical Cell Layout, `D3HostLaunch2x2` Bounds, and Address Bijection -/

-- Real source metadata buffer cells (i32)
def srcInSplitsCell (r d : Fin 4) : Addr := ⟨.global r.val, "in_splits_offsets", d.val⟩
def srcInOffCell (r d : Fin 4) : Addr := ⟨.global r.val, "in_splits_offsets", 4 + d.val⟩
def srcPerNodeOffCell (r d : Fin 4) : Addr := ⟨.global r.val, "trans_in_splits_offsets", 4 + d.val⟩
def srcRecvSplitsCell (d s : Fin 4) : Addr := ⟨.global d.val, "recv_splits_offsets", s.val⟩
def srcRecvOffCell (d s : Fin 4) : Addr := ⟨.global d.val, "recv_splits_offsets", 4 + s.val⟩
def srcRelaySplitsCell (rl : Fin 4) (sn idx : Fin 2) : Addr :=
  ⟨.global rl.val, "relay_splits", sn.val * 2 + idx.val⟩
def srcRelayOffCell (rl : Fin 4) (sn idx : Fin 2) : Addr :=
  ⟨.global rl.val, "relay_splits", 4 + sn.val * 2 + idx.val⟩
def srcOutSplitsCell (d s : Fin 4) : Addr := ⟨.global d.val, "out_splits", s.val⟩
def srcOutOffCell (d s : Fin 4) : Addr := ⟨.global d.val, "out_splits", 4 + s.val⟩

-- Real source single signal_pad cells (i64):
--   offset 0:     exchange_meta_signal (single counter in verbatim source)
--   offsets 1..2: per_node_data_signal[0..1]
--   offsets 3..4: intra_barrier_signal (unused after C15)
--   offsets 5..6: fwd_signal[0..1]
--   offsets 7..14: split metadata signal words (used ONLY in splitMeta refinement mode)
def srcSigPadCell (r : Fin 4) (off : Nat) : Addr := ⟨.global r.val, "signal_pad", off⟩
def srcMetaSigCell (r : Fin 4) : Addr := srcSigPadCell r 0
def srcRelaySigCell (r : Fin 4) (sn : Fin 2) : Addr := srcSigPadCell r (1 + sn.val)
def srcFwdSigCell (r : Fin 4) (lr : Fin 2) : Addr := srcSigPadCell r (5 + lr.val)
def srcSplitMetaSigCell (r s : Fin 4) (k : Fin 2) : Addr := srcSigPadCell r (7 + 2 * s.val + k.val)

-- Real source payload buffer cells (bf16):
--   input:           sendOffset s d * H + k
--   transfer_buffer: Hop-1 at (nodeOf s * maxNumToken + perNodeOffset s d) * H + k  (< 2*M*H)
--   fwd_buffer:      Hop-2 inside transfer_buffer at
--                    (3 * maxNumToken + (localRankOf s * 2 + nodeOf s) * maxNumToken + perNodeOffset s d) * H + k
--                    (in [3*M*H, 7*M*H))
--   output:          recvOffset d s * H + k
def srcTransferCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  ⟨.global (relayOf s (nodeOf d)).val, "transfer_buffer",
    ((nodeOf s).val * p.maxNumToken + p.perNodeOffset s d) * p.H + k⟩

def srcFwdBufCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  ⟨.global d.val, "transfer_buffer",
    (3 * p.maxNumToken + ((localRankOf s).val * 2 + (nodeOf s).val) * p.maxNumToken +
      p.perNodeOffset s d) * p.H + k⟩

/-- Canonical `srcTransferCell` offset upper bound (`< 2 * p.maxNumToken * p.H`). -/
theorem srcTransferCell_offset_lt (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    (s d : Fin 4) {k : Nat} (hk : k < p.count s d * p.H) :
    (srcTransferCell p s d k).offset < 2 * p.maxNumToken * p.H := by
  simp only [srcTransferCell]
  have hb := p.perNodeOffset_add_le hfit s d
  have hns : (nodeOf s).val < 2 := (nodeOf s).isLt
  have hkdiv : k / p.H < p.count s d := (Nat.div_lt_iff_lt_mul hH).mpr hk
  have h1 : p.perNodeOffset s d * p.H + k < p.maxNumToken * p.H := by
    have hmul : (p.perNodeOffset s d + p.count s d) * p.H ≤ p.maxNumToken * p.H :=
      Nat.mul_le_mul_right p.H hb
    rw [Nat.add_mul] at hmul
    omega
  have h2 : ((nodeOf s).val * p.maxNumToken + p.perNodeOffset s d) * p.H + k =
      (nodeOf s).val * (p.maxNumToken * p.H) + (p.perNodeOffset s d * p.H + k) := by
    rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  rw [h2]
  have h3 : (nodeOf s).val + 1 ≤ 2 := hns
  calc (nodeOf s).val * (p.maxNumToken * p.H) + (p.perNodeOffset s d * p.H + k)
      < (nodeOf s).val * (p.maxNumToken * p.H) + p.maxNumToken * p.H := Nat.add_lt_add_left h1 _
    _ = ((nodeOf s).val + 1) * (p.maxNumToken * p.H) := by rw [Nat.succ_mul]
    _ ≤ 2 * (p.maxNumToken * p.H) := Nat.mul_le_mul_right _ h3
    _ = 2 * p.maxNumToken * p.H := by rw [Nat.mul_assoc]

/-- Canonical `srcFwdBufCell` offset lies in `[3 * M * H, 7 * M * H)`, proving BOTH disjointness
from Hop-1 `transfer_buffer` (`< 2 * M * H`) AND in-bounds against `D3HostLaunch2x2.host.dataMetaBound`
(H2: `dataMetaNumel ≥ 7 * (M * H)`). -/
theorem srcFwdBufCell_offset_bounds (p : Params) {sm sb dm : Nat}
    (host : D3HostLaunch2x2 p sm sb dm) (s d : Fin 4) {k : Nat} (hk : k < p.count s d * p.H) :
    3 * p.maxNumToken * p.H ≤ (srcFwdBufCell p s d k).offset ∧
    (srcFwdBufCell p s d k).offset < 7 * (p.maxNumToken * p.H) ∧
    (srcFwdBufCell p s d k).offset < dm := by
  have hfit := host.fitsRelay
  have hH := host.host.posTokenLen
  have hdm := host.host.dataMetaBound
  simp only [srcFwdBufCell]
  have hb := p.perNodeOffset_add_le hfit s d
  have hslot : (localRankOf s).val * 2 + (nodeOf s).val < 4 := by
    have := (localRankOf s).isLt; have := (nodeOf s).isLt; omega
  have h1 : p.perNodeOffset s d * p.H + k < p.maxNumToken * p.H := by
    have hmul : (p.perNodeOffset s d + p.count s d) * p.H ≤ p.maxNumToken * p.H :=
      Nat.mul_le_mul_right p.H hb
    rw [Nat.add_mul] at hmul
    omega
  have hlo : 3 * p.maxNumToken * p.H ≤
      (3 * p.maxNumToken + ((localRankOf s).val * 2 + (nodeOf s).val) * p.maxNumToken +
        p.perNodeOffset s d) * p.H + k := by
    have : 3 * p.maxNumToken ≤ 3 * p.maxNumToken +
        ((localRankOf s).val * 2 + (nodeOf s).val) * p.maxNumToken + p.perNodeOffset s d := by omega
    calc 3 * p.maxNumToken * p.H
        ≤ (3 * p.maxNumToken + ((localRankOf s).val * 2 + (nodeOf s).val) * p.maxNumToken +
            p.perNodeOffset s d) * p.H := Nat.mul_le_mul_right p.H this
      _ ≤ _ := Nat.le_add_right _ _
  have hhi : (3 * p.maxNumToken + ((localRankOf s).val * 2 + (nodeOf s).val) * p.maxNumToken +
        p.perNodeOffset s d) * p.H + k < 7 * (p.maxNumToken * p.H) := by
    have hrew : (3 * p.maxNumToken + ((localRankOf s).val * 2 + (nodeOf s).val) * p.maxNumToken +
        p.perNodeOffset s d) * p.H + k =
        (3 + ((localRankOf s).val * 2 + (nodeOf s).val)) * (p.maxNumToken * p.H) +
        (p.perNodeOffset s d * p.H + k) := by
      simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    rw [hrew]
    calc (3 + ((localRankOf s).val * 2 + (nodeOf s).val)) * (p.maxNumToken * p.H) +
            (p.perNodeOffset s d * p.H + k)
        < (3 + ((localRankOf s).val * 2 + (nodeOf s).val)) * (p.maxNumToken * p.H) +
            p.maxNumToken * p.H := Nat.add_lt_add_left h1 _
      _ = (3 + ((localRankOf s).val * 2 + (nodeOf s).val) + 1) * (p.maxNumToken * p.H) := by
            rw [Nat.succ_mul]
      _ ≤ 7 * (p.maxNumToken * p.H) := Nat.mul_le_mul_right _ (by omega)
  refine ⟨hlo, hhi, Nat.lt_of_lt_of_le hhi ?_⟩
  simpa using hdm

/-- Hop-1 `srcTransferCell` and Hop-2 `srcFwdBufCell` are provably disjoint inside the single
`transfer_buffer` region (using `D3HostLaunch2x2`). -/
theorem srcTransferCell_ne_srcFwdBufCell (p : Params) {sm sb dm : Nat}
    (host : D3HostLaunch2x2 p sm sb dm) (s₁ d₁ s₂ d₂ : Fin 4) {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H) :
    srcTransferCell p s₁ d₁ k₁ ≠ srcFwdBufCell p s₂ d₂ k₂ := by
  intro heq
  have h1 := srcTransferCell_offset_lt p host.fitsRelay host.host.posTokenLen s₁ d₁ hk₁
  have h2 := (srcFwdBufCell_offset_bounds p host s₂ d₂ hk₂).1
  have ho := congrArg Addr.offset heq
  have hle : 2 * p.maxNumToken * p.H ≤ 3 * p.maxNumToken * p.H :=
    Nat.mul_le_mul_right p.H (by omega)
  omega

/-- Injectivity of Hop-1 `srcTransferCell` inside `transfer_buffer`. -/
theorem srcTransferCell_inj (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin 4} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : srcTransferCell p s₁ d₁ k₁ = srcTransferCell p s₂ d₂ k₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  have hrel : p.relayDataCell 0 s₁ d₁ k₁ = p.relayDataCell 0 s₂ d₂ k₂ := by
    simpa [Params.relayDataCell, relayCell, srcTransferCell] using heq
  have ⟨_, hs, hd, hk⟩ := p.relayDataCell_inj hfit hH hk₁ hk₂ hrel
  exact ⟨hs, hd, hk⟩

/-- Injectivity of Hop-2 `srcFwdBufCell` inside `transfer_buffer`. -/
theorem srcFwdBufCell_inj (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin 4} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : srcFwdBufCell p s₁ d₁ k₁ = srcFwdBufCell p s₂ d₂ k₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  simp only [srcFwdBufCell, Addr.mk.injEq, Space.global.injEq] at heq
  obtain ⟨hd, _, hoff⟩ := heq
  have hd' : d₁ = d₂ := Fin.ext hd
  subst hd'
  have hb₁ := p.perNodeOffset_add_le hfit s₁ d₁
  have hb₂ := p.perNodeOffset_add_le hfit s₂ d₁
  have hk₁div : k₁ / p.H < p.count s₁ d₁ := (Nat.div_lt_iff_lt_mul hH).mpr hk₁
  have hk₂div : k₂ / p.H < p.count s₂ d₁ := (Nat.div_lt_iff_lt_mul hH).mpr hk₂
  have hlt₁ : p.perNodeOffset s₁ d₁ + k₁ / p.H < p.maxNumToken :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk₁div _) hb₁
  have hlt₂ : p.perNodeOffset s₂ d₁ + k₂ / p.H < p.maxNumToken :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk₂div _) hb₂
  have hMpos : 0 < p.maxNumToken := Nat.lt_of_le_of_lt (Nat.zero_le _) hlt₁
  have hrow : 3 * p.maxNumToken + ((localRankOf s₁).val * 2 + (nodeOf s₁).val) * p.maxNumToken +
        p.perNodeOffset s₁ d₁ + k₁ / p.H =
      3 * p.maxNumToken + ((localRankOf s₂).val * 2 + (nodeOf s₂).val) * p.maxNumToken +
        p.perNodeOffset s₂ d₁ + k₂ / p.H := by
    have hdiv := congrArg (· / p.H) hoff
    dsimp only at hdiv
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_div hH, Nat.mul_add_div hH] at hdiv
    exact hdiv
  have hmod : k₁ % p.H = k₂ % p.H := by
    have hm := congrArg (· % p.H) hoff
    dsimp only at hm
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_mod, Nat.mul_add_mod] at hm
    exact hm
  have hslot : 3 + ((localRankOf s₁).val * 2 + (nodeOf s₁).val) =
      3 + ((localRankOf s₂).val * 2 + (nodeOf s₂).val) := by
    have hrew₁ : 3 * p.maxNumToken + ((localRankOf s₁).val * 2 + (nodeOf s₁).val) * p.maxNumToken +
        p.perNodeOffset s₁ d₁ + k₁ / p.H =
        (3 + ((localRankOf s₁).val * 2 + (nodeOf s₁).val)) * p.maxNumToken +
        (p.perNodeOffset s₁ d₁ + k₁ / p.H) := by simp only [Nat.add_mul, Nat.add_assoc]
    have hrew₂ : 3 * p.maxNumToken + ((localRankOf s₂).val * 2 + (nodeOf s₂).val) * p.maxNumToken +
        p.perNodeOffset s₂ d₁ + k₂ / p.H =
        (3 + ((localRankOf s₂).val * 2 + (nodeOf s₂).val)) * p.maxNumToken +
        (p.perNodeOffset s₂ d₁ + k₂ / p.H) := by simp only [Nat.add_mul, Nat.add_assoc]
    rw [hrew₁, hrew₂] at hrow
    have hdiv := congrArg (· / p.maxNumToken) hrow
    dsimp only at hdiv
    rw [Nat.mul_comm _ p.maxNumToken, Nat.mul_comm _ p.maxNumToken,
      Nat.mul_add_div hMpos, Nat.mul_add_div hMpos,
      Nat.div_eq_of_lt hlt₁, Nat.div_eq_of_lt hlt₂] at hdiv
    omega
  have hlr : localRankOf s₁ = localRankOf s₂ := by
    have := (nodeOf s₁).isLt; have := (nodeOf s₂).isLt; exact Fin.ext (by omega)
  have hnd : nodeOf s₁ = nodeOf s₂ := by
    have := (nodeOf s₁).isLt; have := (nodeOf s₂).isLt; exact Fin.ext (by omega)
  have hs : s₁ = s₂ := by rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hnd, hlr]
  subst hs
  have hkdiv : k₁ / p.H = k₂ / p.H := by omega
  have hk : k₁ = k₂ := by
    have := Nat.div_add_mod k₁ p.H; have := Nat.div_add_mod k₂ p.H; omega
  exact ⟨rfl, rfl, hk⟩

/-- Every verbatim `signal_pad` offset (`0, 1, 2, 5, 6`) lies strictly within `D3HostLaunch2x2.host.signalBufBound` (`≥ 8`). -/
theorem srcSigPad_in_bounds {p : Params} {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm) :
    0 < sb ∧ 1 < sb ∧ 2 < sb ∧ 5 < sb ∧ 6 < sb := by
  have hsb := host.host.signalBufBound
  omega

/-- Every split/offset metadata slice fits within `D3HostLaunch2x2.host.splitMetaBound` (`≥ 40`). -/
theorem srcSplitMeta_in_bounds {p : Params} {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm) :
    8 ≤ sm ∧ 40 ≤ sm := by
  have hsm := host.host.splitMetaBound
  omega

/-- Explicit rank-preserving address map from the real source regions (`signal_pad`,
`transfer_buffer`, `in_splits_offsets`, `trans_in_splits_offsets`, `recv_splits_offsets`,
`out_splits`, `input`, `output`) to `ForwardingModel`'s abstract regions (Divergence 3). -/
def srcToModelAddr (p : Params) (q : Addr) : Addr :=
  match q.region with
  | "signal_pad" =>
    if q.offset = 1 then ⟨q.space, "relay_signal", 0⟩
    else if q.offset = 2 then ⟨q.space, "relay_signal", 1⟩
    else if q.offset = 5 then ⟨q.space, "fwd_signal", 0⟩
    else if q.offset = 6 then ⟨q.space, "fwd_signal", 1⟩
    else if 7 ≤ q.offset ∧ q.offset < 15 then ⟨q.space, "meta_signal", q.offset - 7⟩
    else q
  | "in_splits_offsets" =>
    if q.offset < 4 then ⟨q.space, "in_splits", q.offset⟩
    else if q.offset < 8 then ⟨q.space, "in_offsets", q.offset - 4⟩
    else q
  | "trans_in_splits_offsets" =>
    if 4 ≤ q.offset ∧ q.offset < 8 then ⟨q.space, "per_node_offsets", q.offset - 4⟩
    else q
  | "recv_splits_offsets" =>
    if q.offset < 4 then ⟨q.space, "recv_splits", q.offset⟩
    else if q.offset < 8 then ⟨q.space, "recv_offsets", q.offset - 4⟩
    else q
  | "out_splits" =>
    if q.offset < 4 then ⟨q.space, "out_splits", q.offset⟩
    else if q.offset < 8 then ⟨q.space, "out_offsets", q.offset - 4⟩
    else q
  | "transfer_buffer" =>
    let mh := p.maxNumToken * p.H
    if 3 * mh ≤ q.offset ∧ q.offset < 7 * mh ∧ 0 < mh then
      let rel := q.offset - 3 * mh
      let slot := rel / mh
      let rem := rel % mh
      let lr := slot / 2
      let sn := slot % 2
      let sVal := sn * 2 + lr
      ⟨q.space, "fwd_buffer", sVal * mh + rem⟩
    else q
  | _ => q

theorem srcToModelAddr_space (p : Params) (q : Addr) :
    (srcToModelAddr p q).space = q.space := by
  unfold srcToModelAddr
  cases h : q.region with
  | mk name =>
    dsimp only
    split <;> (try split_ifs) <;> rfl

theorem srcToModelAddr_relaySig (p : Params) (r : Fin 4) (sn : Fin 2) :
    srcToModelAddr p (srcRelaySigCell r sn) = relaySigCell r sn := by
  fin_cases sn <;> rfl

theorem srcToModelAddr_fwdSig (p : Params) (r : Fin 4) (lr : Fin 2) :
    srcToModelAddr p (srcFwdSigCell r lr) = fwdSigCell r lr := by
  fin_cases lr <;> rfl

theorem srcToModelAddr_splitMetaSig (p : Params) (r s : Fin 4) (k : Fin 2) :
    srcToModelAddr p (srcSplitMetaSigCell r s k) = metaSigCell r s k := by
  fin_cases s <;> fin_cases k <;> rfl

theorem srcToModelAddr_inSplits (p : Params) (r d : Fin 4) :
    srcToModelAddr p (srcInSplitsCell r d) = inSplitsCell r d := by
  fin_cases d <;> rfl

theorem srcToModelAddr_inOff (p : Params) (r d : Fin 4) :
    srcToModelAddr p (srcInOffCell r d) = inOffCell r d := by
  fin_cases d <;> rfl

theorem srcToModelAddr_perNodeOff (p : Params) (r d : Fin 4) :
    srcToModelAddr p (srcPerNodeOffCell r d) = perNodeOffCell r d := by
  fin_cases d <;> rfl

theorem srcToModelAddr_recvSplits (p : Params) (d s : Fin 4) :
    srcToModelAddr p (srcRecvSplitsCell d s) = recvSplitsCell 0 d s := by
  fin_cases s <;> rfl

theorem srcToModelAddr_recvOff (p : Params) (d s : Fin 4) :
    srcToModelAddr p (srcRecvOffCell d s) = recvOffsetsCell 0 d s := by
  fin_cases s <;> rfl

theorem srcToModelAddr_outSplits (p : Params) (d s : Fin 4) :
    srcToModelAddr p (srcOutSplitsCell d s) = outSplitsCell d s := by
  fin_cases s <;> rfl

theorem srcToModelAddr_outOff (p : Params) (d s : Fin 4) :
    srcToModelAddr p (srcOutOffCell d s) = outOffCell d s := by
  fin_cases s <;> rfl

theorem srcToModelAddr_transfer (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    (s d : Fin 4) {k : Nat} (hk : k < p.count s d * p.H) :
    srcToModelAddr p (srcTransferCell p s d k) = p.relayDataCell 0 s d k := by
  have hlt := srcTransferCell_offset_lt p hfit hH s d hk
  have hnot : ¬ (3 * (p.maxNumToken * p.H) ≤ (srcTransferCell p s d k).offset) := by
    have : 2 * p.maxNumToken * p.H = 2 * (p.maxNumToken * p.H) := Nat.mul_assoc ..
    omega
  simp only [srcToModelAddr, srcTransferCell, Params.relayDataCell, relayCell, Nat.zero_mul, Nat.zero_add] at hnot ⊢
  rw [if_neg (by omega)]

theorem srcToModelAddr_output (p : Params) (s d : Fin 4) (k : Nat) :
    srcToModelAddr p (p.outputDataCell s d k) = p.outputDataCell s d k := rfl

theorem srcToModelAddr_input (p : Params) (s d : Fin 4) (k : Nat) :
    srcToModelAddr p (p.sendDataCell s d k) = p.sendDataCell s d k := rfl

/-! ## 3. Complete `agentProgramLocal` `NextLocal` & `FootprintSound` for Work-ReadFree Cursors
(Covering `pc.returned = some ...` after `ld(...)` in `hop1PutSlice` and `c11FwdPutSlice`!) -/

/-- Code-level read-freedom for any `Cursor` (covering `.shmem`, `ld(...)`, `barrier`, `membar`,
and `pc.returned = some ...` alike): every cut prepared from `pc` executes only memory-read-free
register code (`(stmtsFoot cut.evaluated.code entered).1 = ∅`). -/
def CursorCodeReadFree (args : LaunchArgs) (pc : Cursor) : Prop :=
  ∀ s entered cut, pc.prepare args s = some cut → pc.enter s = some entered →
    (stmtsFoot cut.evaluated.code entered).1 = ∅

private theorem blockAgree_empty_of_sameLocal' {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : BlockAgree ∅ (σ₁.view a) (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl'
  have hu : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl'
  have hn : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl'
  exact ⟨fun _ _ h => False.elim h, hr, hp, hu, hn⟩

private theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₂.view a).regs = (σ₁.view a).regs := by simpa using (congrArg BlockState.regs hl').symm
  have hp : (σ₂.view a).pids = (σ₁.view a).pids := by simpa using (congrArg BlockState.pids hl').symm
  have hu : (σ₂.view a).undef = (σ₁.view a).undef := by simpa using (congrArg BlockState.undef hl').symm
  have hn : (σ₂.view a).numPids = (σ₁.view a).numPids := by simpa using (congrArg BlockState.numPids hl').symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a; cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem cursor_enter_congr {pc : Cursor} {s₁ s₂ e₁ : BlockState}
    (hagree : BlockAgree ∅ s₁ s₂) (he : pc.enter s₁ = some e₁) :
    ∃ e₂, pc.enter s₂ = some e₂ ∧ BlockAgree ∅ e₁ e₂ := by
  unfold Cursor.enter at he ⊢
  by_cases hinv : pc.invalid = Bool.true <;> simp [hinv] at he ⊢
  cases hret : pc.returned with
  | none => simp [hret] at he ⊢; subst e₁; exact hagree
  | some pair =>
    obtain ⟨reg, lanes⟩ := pair
    simp only [hret] at he ⊢
    obtain ⟨vals, hvals, hset⟩ := Option.bind_eq_some_iff.mp he
    cases hset
    rw [hvals]
    exact ⟨_, rfl, ⟨fun _ _ h => False.elim h,
      by simp [BlockState.setReg, hagree.regs], hagree.pids, hagree.undef, hagree.numPids⟩⟩

/-- `prepareLocal` congruence for any `CursorCodeReadFree` cursor (covering `.shmem` calls,
`ld(...)` continuations with `pc.returned = some ...`, and barriers). -/
theorem prepareLocal_congr_of_codeReadFree {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState} {cut₁ : CutResult}
    (hbr : args.ByteRangeRespects ∅) (hwf : CursorCodeReadFree args pc)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂)
    (h1 : prepareLocal args pc σ₁ = some cut₁) :
    ∃ cut₂, prepareLocal args pc σ₂ = some cut₂ ∧
      cut₂.next = cut₁.next ∧ cut₂.evaluated.code = cut₁.evaluated.code := by
  unfold prepareLocal at h1 ⊢
  obtain ⟨_, hcta, hp1⟩ := Option.bind_eq_some_iff.mp h1
  have hent : ∃ e₁, pc.enter (σ₁.view args.agent) = some e₁ := by
    unfold Cursor.prepare at hp1
    obtain ⟨_, _, hp1'⟩ := Option.bind_eq_some_iff.mp hp1
    obtain ⟨e, he, _⟩ := Option.bind_eq_some_iff.mp hp1'
    exact ⟨e, he⟩
  obtain ⟨e₁, he₁⟩ := hent
  have hcov : (stmtsFoot cut₁.evaluated.code e₁).1 ⊆ ∅ := by
    rw [hwf (σ₁.view args.agent) e₁ cut₁ hp1 he₁]
  obtain ⟨cut₂, hp2, hnext, hcode, _⟩ :=
    Cursor.prepare_frame hbr hp1 he₁ (blockAgree_empty_of_sameLocal' hlocal) hcov
  refine ⟨cut₂, ?_, hnext, hcode⟩
  rw [hcta]; exact hp2

/-- `NextLocal` congruence for `agentProgramLocal` on any `CursorCodeReadFree` cursor. -/
theorem agentProgramLocal_next_congr_of_codeReadFree {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState}
    (hbr : args.ByteRangeRespects ∅) (hwf : CursorCodeReadFree args pc)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂) :
    (agentProgramLocal args).next pc σ₁ = (agentProgramLocal args).next pc σ₂ := by
  unfold agentProgramLocal; dsimp only
  cases h1 : prepareLocal args pc σ₁ with
  | some cut₁ =>
    obtain ⟨cut₂, h2, hnext, _⟩ := prepareLocal_congr_of_codeReadFree hbr hwf hlocal h1
    rw [h2, Option.bind_some, Option.bind_some, hnext]
  | none =>
    cases h2 : prepareLocal args pc σ₂ with
    | none => rfl
    | some cut₂ =>
      obtain ⟨cut₁, h1', _, _⟩ :=
        prepareLocal_congr_of_codeReadFree hbr hwf (sameLocal_symm' hlocal) h2
      rw [h1] at h1'; cases h1'

private theorem cursor_enter_preserves {pc : Cursor} {s s' : BlockState} (h : pc.enter s = some s') :
    s'.mem = s.mem ∧ s'.pids = s.pids ∧ s'.undef = s.undef ∧ s'.numPids = s.numPids := by
  unfold Cursor.enter at h
  cases hinv : pc.invalid <;> simp only [hinv] at h
  · cases hret : pc.returned with
    | none => simp only [hret] at h; cases h; exact ⟨rfl, rfl, rfl, rfl⟩
    | some pair =>
      simp only [hret, guard, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
      rcases h with ⟨_, _, _, _, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl⟩
  · cases h

private theorem view_setView_of_enter {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {pc : Cursor} {s' : BlockState} (h : pc.enter (σ.view a) = some s') :
    (σ.setView a s').view a = s' := by
  obtain ⟨_, hp, hu, hn⟩ := cursor_enter_preserves h
  have hbase : (σ.view a).pids = DistState.programIds c.pid ∧
      (σ.view a).undef = (σ.context a).undef ∧ (σ.view a).numPids = (σ.context a).numPids := by
    rw [DistState.view_eq_subView]
    refine ⟨DistState.subView_pids σ ha, ?_, ?_⟩
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
  exact DistState.view_setView ha σ s' (hp.trans hbase.1) (hu.trans hbase.2.1) (hn.trans hbase.2.2)

private theorem subView_context_eq {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState) :
    (σ.subView a).regs = (σ.context a).regs ∧
    (σ.subView a).undef = (σ.context a).undef ∧
    (σ.subView a).numPids = (σ.context a).numPids := by
  cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> exact ⟨rfl, rfl, rfl⟩

private theorem setView_setView' {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
  have hnr : ((σ.setSubView a b₁).setSubView a b₂).numRanks = (σ.setSubView a b₂).numRanks := by
    cases a <;> rfl
  have hcell : ((σ.setSubView a b₁).setSubView a b₂).cell = (σ.setSubView a b₂).cell := by
    funext p
    by_cases hv : ViewName.Visible a p
    · rw [DistState.cell_setSubView_of_visible _ ha b₂ p hv,
          DistState.cell_setSubView_of_visible _ ha b₂ p hv]
    · rw [DistState.cell_setSubView_of_not_visible _ a b₂ p hv,
          DistState.cell_setSubView_of_not_visible _ a b₁ p hv,
          DistState.cell_setSubView_of_not_visible _ a b₂ p hv]
  have hctx : ((σ.setSubView a b₁).setSubView a b₂).context = (σ.setSubView a b₂).context := by
    funext t
    by_cases ht : t = a
    · subst ht
      have h0 := DistState.subView_setSubView σ ha b₁
      have h1 := DistState.subView_setSubView (σ.setSubView t b₁) ha b₂
      have h2 := DistState.subView_setSubView σ ha b₂
      have hu0 : ((σ.setSubView t b₁).context t).undef = (σ.context t).undef := by
        rw [← (subView_context_eq ha _).2.1, h0]
      have hn0 : ((σ.setSubView t b₁).context t).numPids = (σ.context t).numPids := by
        rw [← (subView_context_eq ha _).2.2, h0]
      rw [hu0, hn0] at h1
      have h12 := h1.trans h2.symm
      have hr : (((σ.setSubView t b₁).setSubView t b₂).context t).regs = ((σ.setSubView t b₂).context t).regs := by
        rw [← (subView_context_eq ha _).1, ← (subView_context_eq ha _).1, h12]
      have hu : (((σ.setSubView t b₁).setSubView t b₂).context t).undef = ((σ.setSubView t b₂).context t).undef := by
        rw [← (subView_context_eq ha _).2.1, ← (subView_context_eq ha _).2.1, h12]
      have hn : (((σ.setSubView t b₁).setSubView t b₂).context t).numPids = ((σ.setSubView t b₂).context t).numPids := by
        rw [← (subView_context_eq ha _).2.2, ← (subView_context_eq ha _).2.2, h12]
      cases hA : ((σ.setSubView t b₁).setSubView t b₂).context t
      cases hB : (σ.setSubView t b₂).context t
      rw [hA, hB] at hr hu hn; dsimp only at hr hu hn
      cases hr; cases hu; cases hn; rfl
    · rw [DistState.context_setSubView_ne _ ht b₂,
          DistState.context_setSubView_ne _ ht b₁,
          DistState.context_setSubView_ne _ ht b₂]
  cases h1 : (σ.setSubView a b₁).setSubView a b₂
  cases h2 : σ.setSubView a b₂
  rw [h1, h2] at hnr hcell hctx
  dsimp only at hnr hcell hctx
  cases hnr; cases hcell; cases hctx; rfl

private theorem enterDist_preserves_cell_and_local {args : LaunchArgs} {c : Cta}
    (ha : args.agent.cta? = some c) {pc : Cursor} {σ σ' : DistState}
    (he : enterDist args pc σ = some σ') :
    σ'.cell = σ.cell ∧
    (∀ b, b ≠ args.agent → DistState.SameLocal b σ σ') ∧
    (∀ σ₂, DistState.SameLocal args.agent σ σ₂ →
      ∃ σ₂', enterDist args pc σ₂ = some σ₂' ∧ σ₂'.cell = σ₂.cell ∧
        DistState.SameLocal args.agent σ' σ₂') := by
  unfold enterDist at he
  by_cases hr : pc.returned.isNone = Bool.true
  · simp only [hr, ↓reduceIte, Option.pure_def, Option.some.injEq] at he
    subst he
    refine ⟨rfl, fun _ _ => rfl, fun σ₂ hloc => ⟨σ₂, by simp [enterDist, hr], rfl, hloc⟩⟩
  · simp only [hr, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind, Option.bind_eq_some_iff,
      Option.pure_def, Option.some.injEq] at he
    obtain ⟨_, _, e₁, he₁, hset⟩ := he
    subst hset
    have hmem : e₁.mem = (σ.view args.agent).mem := (cursor_enter_preserves he₁).1
    have hcell : (σ.setView args.agent e₁).cell = σ.cell := by
      funext q
      rw [DistState.setView_eq_setSubView]
      by_cases hv : ViewName.Visible args.agent q
      · rw [DistState.cell_setSubView_of_visible σ ha e₁ q hv, hmem, DistState.view_eq_subView]
        exact DistState.subView_mem_visible σ ha q hv
      · exact DistState.cell_setSubView_of_not_visible σ args.agent e₁ q hv
    have hother : ∀ b, b ≠ args.agent → DistState.SameLocal b σ (σ.setView args.agent e₁) :=
      fun b hne => DistState.sameLocal_setView_ne σ hne e₁
    refine ⟨hcell, hother, fun σ₂ hloc => ?_⟩
    obtain ⟨e₂, he₂, hag⟩ := cursor_enter_congr (blockAgree_empty_of_sameLocal' hloc) he₁
    have hmem₂ : e₂.mem = (σ₂.view args.agent).mem := (cursor_enter_preserves he₂).1
    have hcell₂ : (σ₂.setView args.agent e₂).cell = σ₂.cell := by
      funext q
      rw [DistState.setView_eq_setSubView]
      by_cases hv : ViewName.Visible args.agent q
      · rw [DistState.cell_setSubView_of_visible σ₂ ha e₂ q hv, hmem₂, DistState.view_eq_subView]
        exact DistState.subView_mem_visible σ₂ ha q hv
      · exact DistState.cell_setSubView_of_not_visible σ₂ args.agent e₂ q hv
    have hloc' : DistState.SameLocal args.agent (σ.setView args.agent e₁) (σ₂.setView args.agent e₂) := by
      unfold DistState.SameLocal
      rw [view_setView_of_enter ha σ he₁, view_setView_of_enter ha σ₂ he₂]
      cases e₁; cases e₂
      have hr' := hag.regs; have hp' := hag.pids; have hu' := hag.undef; have hnp' := hag.numPids
      dsimp only at hr' hp' hu' hnp'
      rw [hr', hp', hu', hnp']
    exact ⟨σ₂.setView args.agent e₂, by simp [enterDist, hr, he₂], hcell₂, hloc'⟩

/-- `FootprintSound` for `agentProgramLocal` on ANY `CursorCodeReadFree` cursor. -/
theorem agentProgramLocal_segment_footprintSound_of_codeReadFree {args : LaunchArgs} {c : Cta}
    {pc : Cursor} (ha : args.agent.cta? = some c)
    (hbr : args.ByteRangeRespects ∅) (hwf : CursorCodeReadFree args pc) :
    ((agentProgramLocal args).segment pc).FootprintSound := by
  constructor
  · intro σ σ' hrun p hp
    simp only [agentProgramLocal, Option.bind_eq_bind, Option.bind_eq_some_iff] at hrun
    obtain ⟨cut, hprep, start, hent, hseg⟩ := hrun
    simp only [agentProgramLocal, hprep, hent] at hp
    have h1 := (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).frame start σ' hseg p hp
    have ⟨hc, _, _⟩ := enterDist_preserves_cell_and_local ha hent
    exact h1.trans (congrFun hc p)
  · intro σ σ' hrun
    simp only [agentProgramLocal, Option.bind_eq_bind, Option.bind_eq_some_iff] at hrun
    obtain ⟨cut, hprep, start, hent, hseg⟩ := hrun
    obtain ⟨⟨b, hb⟩, hother⟩ := (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).confined start σ' hseg
    have ⟨_, hotherE, _⟩ := enterDist_preserves_cell_and_local ha hent
    have hset : ∃ b', σ' = σ.setView args.agent b' := by
      unfold enterDist at hent
      by_cases hr : pc.returned.isNone = Bool.true
      · simp only [hr, ↓reduceIte, Option.pure_def, Option.some.injEq] at hent
        subst hent; exact ⟨b, hb⟩
      · simp only [hr, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind, Option.bind_eq_some_iff,
          Option.pure_def, Option.some.injEq] at hent
        obtain ⟨_, _, e₁, _, hset'⟩ := hent
        subst hset'
        exact ⟨b, hb.trans (setView_setView' ha σ e₁ b)⟩
    refine ⟨hset, fun a hne hna => ?_⟩
    change ¬ a.within args.agent at hne
    have hne' : a ≠ args.agent := by
      intro heq; subst heq
      cases h : args.agent <;> simp [h, Agent.within, Agent.rankOf, Agent.cta?] at hne
    have h1 := hotherE a hne'
    have h2 := hother a hne hna
    unfold DistState.SameLocal at h1 h2 ⊢
    rw [← h2]
    have hm := congrArg (fun s : BlockState => { s with mem := (σ'.view a).mem }) h1
    exact hm
  · intro σ₁ σ₂ hagree hlocal
    change DistState.SameLocal args.agent σ₁ σ₂ at hlocal
    cases h1 : prepareLocal args pc σ₁ with
    | some cut₁ =>
      obtain ⟨cut₂, h2, _, hcode⟩ := prepareLocal_congr_of_codeReadFree hbr hwf hlocal h1
      cases he1 : enterDist args pc σ₁ with
      | some start₁ =>
        have ⟨hc1, _, hcont⟩ := enterDist_preserves_cell_and_local ha he1
        obtain ⟨start₂, he2, hc2, hlocS⟩ := hcont σ₂ hlocal
        have hseg := Segment.ofStmts_footprintSound_of_cta ha cut₁.evaluated.code
        simp only [agentProgramLocal, h1, he1] at hagree
        have hagreeS : DistState.AgreesOn ((Segment.ofStmts args.agent cut₁.evaluated.code).reads start₁) start₁ start₂ := by
          intro p hp; rw [congrFun hc1 p, congrFun hc2 p]; exact hagree p hp
        obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine start₁ start₂ hagreeS hlocS
        refine ⟨?_, ?_, ?_⟩
        · simp only [agentProgramLocal, h1, h2, he1, he2, hcode]; exact hr
        · simp only [agentProgramLocal, h1, h2, he1, he2, hcode]; exact hw
        · intro σ₁' hrun₁
          simp only [agentProgramLocal, h1, he1, Option.bind_eq_bind, Option.bind_some] at hrun₁
          obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
          refine ⟨σ₂', ?_, ?_, hlocW⟩
          · simp only [agentProgramLocal, h2, he2, hcode, Option.bind_eq_bind, Option.bind_some]
            exact hrun₂
          · simp only [agentProgramLocal, h1, he1]; exact hagW
      | none =>
        have he2 : enterDist args pc σ₂ = none := by
          cases he2' : enterDist args pc σ₂ with
          | none => rfl
          | some start₂ =>
            have ⟨_, _, hcont⟩ := enterDist_preserves_cell_and_local ha he2'
            obtain ⟨start₁, he1', _, _⟩ := hcont σ₁ (sameLocal_symm' hlocal)
            rw [he1] at he1'; cases he1'
        refine ⟨by simp [agentProgramLocal, h1, h2, he1, he2],
                by simp [agentProgramLocal, h1, h2, he1, he2],
                fun _ hr => by simp [agentProgramLocal, h1, he1] at hr⟩
    | none =>
      have h2 : prepareLocal args pc σ₂ = none := by
        cases h2' : prepareLocal args pc σ₂ with
        | none => rfl
        | some cut₂ =>
          obtain ⟨cut₁, h1', _, _⟩ :=
            prepareLocal_congr_of_codeReadFree hbr hwf (sameLocal_symm' hlocal) h2'
          rw [h1] at h1'; cases h1'
      refine ⟨by simp [agentProgramLocal, h1, h2],
              by simp [agentProgramLocal, h1, h2],
              fun _ hr => by simp [agentProgramLocal, h1] at hr⟩

/-! ## 4. Complete Lowering of Slices 1–10 (All Verbatim Slices with Carried Phases & Arbitrary `BlockState`) -/

/-- Event list emitted by `projectFlat` starting from any cursor `pc` (with carried phases). -/
noncomputable def cursorFlatEvents (args : LaunchArgs) (cuts : Nat) (pc : Cursor) (st : BlockState) :
    Option (List Event) :=
  (projectFlat args cuts pc st).map fun items =>
    items.filterMap fun
      | .inr e => some e.event
      | .inl _ => none

/-- Slice 1 (`c8ZeroSlice`): arbitrary `st : BlockState`, real `signal_pad` offsets `0, 1, 2, 5, 6`,
zero plain stores. -/
theorem src_c8Zero_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 10 (c8ZeroSlice "signal_pad" 2).start st =
      some [
        .bump ⟨.word (srcSigPadCell r 0), .set, 0, .shmem .release⟩,
        .bump ⟨.word (srcSigPadCell r 1), .set, 0, .shmem .release⟩,
        .bump ⟨.word (srcSigPadCell r 2), .set, 0, .shmem .release⟩,
        .bump ⟨.word (srcSigPadCell r 5), .set, 0, .shmem .release⟩,
        .bump ⟨.word (srcSigPadCell r 6), .set, 0, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Slice 2 (`openPeBarSlice`): arbitrary `st : BlockState`, opening `quiet(0)` + `peBar` phase 1 (`≥ 4`). -/
theorem src_openPeBar_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 6 (withCursorState openPeBarSlice.start 0 0 0) st =
      some [
        .wait (.delivered (metaCta r)) .ge 0 (.shmem .acquire),
        .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 4 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Slice 3 (`gr1Slice`): arbitrary `st : BlockState`, C1 `quiet(0)` + `gridBar r` phase 1 (`≥ 2`) + `membar("gl")`. -/
theorem src_gr1_lowers (r : Fin 4) (pid : Fin 2) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r pid.val) 6
      (withCursorState (gr1Slice "grid_barrier_signal").start 0 0 0) st =
      some [
        .wait (.delivered (.cta ⟨r.val, [pid.val]⟩)) .ge 0 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
        .fence .plain
      ] := by
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

/-- Slice 4 (`hop1PushTailSlice`): arbitrary `st : BlockState`, with prepended `tgt_relay = relayOf r tn`
and carried `deliveredCount = 12` (matching `hop1PutSlice`'s 12 puts: 4 data + 8 C10 descriptors). -/
theorem src_hop1PushTail_lowers (r : Fin 4) (tn : Fin 2) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 1) 6
      (withCursorState
        (prependAssign (hop1PushTailSlice "signal_pad" 2).start
          (.assign .int [] "tgt_relay" (.constInt (relayOf r tn).val)))
        12 1 0) st =
      some [
        .fence .plain,
        .wait (.delivered (pushCta r)) .ge 12 (.shmem .acquire),
        .fence (.shmem .release),
        .bump ⟨.word (srcRelaySigCell (relayOf r tn) (nodeOf r)), .add, 1, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; rcases tn with ⟨t, ht⟩
  interval_cases r <;> interval_cases t <;> d3_kernel_rfl

/-- Slice 5 (`c3MetaWaitSlice`): arbitrary `st : BlockState`, C3 single-counter `EQ 8` wait on `signal_pad[0]`. -/
theorem src_c3MetaWait_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 4 (c3MetaWaitSlice "signal_pad").start st =
      some [
        .wait (.word (srcMetaSigCell r)) .eq 8 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

private theorem src_c4RelayWait_lowers_aux (r : Fin 4)
    (mem : RegionName → Nat → MemCell) (regs : RegFile) (pids : Nat → Nat)
    (undef : RegionName → Nat → ℝ) (np : Nat → Nat) :
    cursorFlatEvents (srcCtaArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2).start
      ⟨mem, regs, pids, undef, fun ax => if ax = 0 then 2 else np ax⟩ =
      some [
        .wait (.word (srcRelaySigCell r 0)) .ge 1 (.shmem .acquire),
        .wait (.word (srcRelaySigCell r 1)) .ge 1 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Slice 6 (`c4RelayWaitSlice`): arbitrary `st : BlockState` with `st.numPids 0 = 2` (2 CTAs/PE),
lowering to `.ge 1` waits on `signal_pad[1]` and `signal_pad[2]`. -/
theorem src_c4RelayWait_lowers (r : Fin 4) (st : BlockState) (hnp : st.numPids 0 = 2) :
    cursorFlatEvents (srcCtaArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2).start st =
      some [
        .wait (.word (srcRelaySigCell r 0)) .ge 1 (.shmem .acquire),
        .wait (.word (srcRelaySigCell r 1)) .ge 1 (.shmem .acquire)
      ] := by
  rcases st with ⟨mem, regs, pids, undef, np⟩
  have hnp_eq : np = fun ax => if ax = 0 then 2 else np ax := by
    funext ax; split_ifs with h
    · subst h; exact hnp
    · rfl
  rw [hnp_eq]
  exact src_c4RelayWait_lowers_aux r mem regs pids undef np

/-- Slice 7 (`c11QuietSignalSlice`): arbitrary `st : BlockState`, carried `deliveredCount = 4`
(matching `c11FwdPutSlice`'s 4 Hop-2 puts) + two `SET 1` bumps on `signal_pad[5 + localRankOf r]`. -/
theorem src_c11QuietSignal_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 6
      (withCursorState (c11QuietSignalSlice "signal_pad" 2).start 4 1 1) st =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨.word (srcFwdSigCell (rankOf (nodeOf r) 0) (localRankOf r)), .set, 1, .shmem .release⟩,
        .bump ⟨.word (srcFwdSigCell (rankOf (nodeOf r) 1) (localRankOf r)), .set, 1, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Slice 8 (`gr2Slice`): arbitrary `st : BlockState`, carried `deliveredCount` (`4` on `metaCta`,
`12` on `pushCta`) + `gridBar r` phase 2 (`≥ 4`) + `membar("sys")`. -/
theorem src_gr2_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 6
      (withCursorState (gr2Slice "grid_barrier_signal").start 4 1 1) st =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
        .fence .plain
      ] ∧
    cursorFlatEvents (srcCtaArgs r 1) 6
      (withCursorState (gr2Slice "grid_barrier_signal").start 12 1 0) st =
      some [
        .wait (.delivered (pushCta r)) .ge 12 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
        .fence .plain
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> constructor <;> d3_kernel_rfl

/-- Slice 9 (`c12C14WaitsSlice`): arbitrary `st : BlockState`, on BOTH `metaCta r` and `pushCta r`:
C12 `EQ 1` waits on `signal_pad[5]` and `signal_pad[6]`, followed by C14 `EQ 8` wait on `signal_pad[0]`. -/
theorem src_c12C14Waits_lowers (r : Fin 4) (pid : Fin 2) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r pid.val) 6 (c12C14WaitsSlice "signal_pad" 2).start st =
      some [
        .wait (.word (srcFwdSigCell r 0)) .eq 1 (.shmem .acquire),
        .wait (.word (srcFwdSigCell r 1)) .eq 1 (.shmem .acquire),
        .wait (.word (srcMetaSigCell r)) .eq 8 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

/-- Slice 10 (`closeBarSlice`): arbitrary `st : BlockState`, carried `deliveredCount` (`4` / `12`),
`gridPhase = 2` (`≥ 6`), and `teamPhase = 1` (`peBar ≥ 8` on `metaCta r`). -/
theorem src_closeBar_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 8
      (withCursorState (closeBarSlice "grid_barrier_signal").start 4 2 1) st =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 6 (.atomic .gpu .acquire),
        .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 8 (.shmem .acquire)
      ] ∧
    cursorFlatEvents (srcCtaArgs r 1) 8
      (withCursorState (closeBarSlice "grid_barrier_signal").start 12 2 0) st =
      some [
        .wait (.delivered (pushCta r)) .ge 12 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 6 (.atomic .gpu .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> constructor <;> d3_kernel_rfl

/-! ## 5. Slice 11 (`metaExchangeSlice`): Real Warp Lowering & CTA Refusal (Divergence 4) -/

/-- Single-counter metadata transfer emitted by `metaExchangeSlice` (`kind = 0`: splits,
`kind = 1`: per-node offsets) targeting `signal_pad[0]` (`ADD 1`, `.shmem .release`). -/
def srcMetaTransfer (s d : Fin 4) (kind : Fin 2) : Transfer :=
  if kind = 0 then
    ⟨[srcInSplitsCell s d], [srcRecvSplitsCell d s], Bool.true,
      some ⟨.word (srcMetaSigCell d), .add, 1, .shmem .release⟩⟩
  else
    ⟨[srcPerNodeOffCell s d], [srcRecvOffCell d s], Bool.true,
      some ⟨.word (srcMetaSigCell d), .add, 1, .shmem .release⟩⟩

/-- Cursor for `metaExchangeSlice` with `warp_id = 0` initialized inside the cursor (no initial
register assumption on `st`). -/
def metaExchangeWarpCursor : Cursor :=
  prependAssign
    (metaExchangeSlice "in_splits_offsets" "trans_in_splits_offsets" "recv_splits_offsets"
      "signal_pad" 1 1).start
    (.assign .int [] "warp_id" (.constInt 0))

/-- **Slice 11 (`metaExchangeSlice`) warp lowering:** on `srcWarpArgs r` (`metaWarp r = .group ⟨r, [0]⟩ 0`),
for EVERY rank `r : Fin 4` and arbitrary `st : BlockState`, `metaExchangeSlice` lowers via
`projectFlat` to all 8 `putmem_signal_nbi_warp` `.initiate` events targeting `recv_splits_offsets`
and `signal_pad[0]` (`ADD 1`, `.shmem .release`). -/
theorem src_metaExchange_warp_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcWarpArgs r) 12 metaExchangeWarpCursor st =
      some [
        .initiate (srcMetaTransfer r 0 0),
        .initiate (srcMetaTransfer r 0 1),
        .initiate (srcMetaTransfer r 1 0),
        .initiate (srcMetaTransfer r 1 1),
        .initiate (srcMetaTransfer r 2 0),
        .initiate (srcMetaTransfer r 2 1),
        .initiate (srcMetaTransfer r 3 0),
        .initiate (srcMetaTransfer r 3 1)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- **Divergence 4 Theorem (`metaExchange_cta_refused`):** executing `metaExchangeSlice` under
block-level CTA agent `metaCta r = .cta ⟨r, [0]⟩` returns `none` from `Cursor.prepare` because
`Shmem.lowerCopy` enforces `isWarp ctx.issuer` for `putmem_signal_nbi_warp`. -/
theorem src_metaExchange_cta_refused (r : Fin 4) (st : BlockState) :
    metaExchangeWarpCursor.prepare (srcCtaArgs r 0) st = none := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-! ## 6. Negative-Control Slice Lowerings (C2 `hop1PushTailNoQuietSlice` & `SET 2` Sharpness) -/

/-- Compiled C2 no-quiet push-tail slice (`RepairedSourceNegative.hop1PushTailNoQuietSlice`)
with prepended `tgt_relay` and carried `deliveredCount = 12`: emits NO `.wait (.delivered ...)`. -/
theorem src_hop1PushTailNoQuiet_lowers (r : Fin 4) (tn : Fin 2) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 1) 6
      (withCursorState
        (prependAssign (hop1PushTailNoQuietSlice "signal_pad" 2).start
          (.assign .int [] "tgt_relay" (.constInt (relayOf r tn).val)))
        12 1 0) st =
      some [
        .fence .plain,
        .fence (.shmem .release),
        .bump ⟨.word (srcRelaySigCell (relayOf r tn) (nodeOf r)), .add, 1, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; rcases tn with ⟨t, ht⟩
  interval_cases r <;> interval_cases t <;> d3_kernel_rfl

/-- Sharpness mutation of `c11QuietSignalSlice`: sets `fwd_signal` to `2` (`SET 2`) instead of `1`,
used by `SourceSliceNegative` to prove that `c12C14WaitsSlice`'s `EQ 1` wait deadlocks under `SET 2`
(contrasting with `ForwardingNoIntraBar`'s `GE 1`). -/
def c11WrongValSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature sigPadOnlySig in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    libshmem_device.quiet()
    for fwd_local_rank in range(local_world_size):
        libshmem_device.signal_op(
            fwd_signal + local_rank,
            2,
            libshmem_device.NVSHMEM_SIGNAL_SET,
            fwd_local_rank + node_id * local_world_size,
        )
  }

theorem src_c11WrongVal_lowers (r : Fin 4) (st : BlockState) :
    cursorFlatEvents (srcCtaArgs r 0) 6
      (withCursorState (c11WrongValSlice "signal_pad" 2).start 4 1 1) st =
      some [
        .wait (.delivered (metaCta r)) .ge 4 (.shmem .acquire),
        .bump ⟨.word (srcFwdSigCell (rankOf (nodeOf r) 0) (localRankOf r)), .set, 2, .shmem .release⟩,
        .bump ⟨.word (srcFwdSigCell (rankOf (nodeOf r) 1) (localRankOf r)), .set, 2, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-! ## 7. Slices 12, 13, 14 (`hop1PutSlice`, `c11FwdPutSlice`, `c13PullSlice`) -/

/-- Exact Hop-1 data transfer emitted by `hop1PutSlice` for sender `s`, destination `d`, parameters `p`. -/
def srcHop1DataTransfer (p : Params) (s d : Fin 4) : Transfer :=
  ⟨(List.range (p.count s d * p.H)).map fun k => p.sendDataCell s d k,
   (List.range (p.count s d * p.H)).map fun k => srcTransferCell p s d k,
   Bool.true,
   some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩

/-- Exact Hop-1 C10 split-descriptor transfer emitted by `hop1PutSlice`. -/
def srcHop1SplitDescTransfer (s : Fin 4) (tn idx : Fin 2) : Transfer :=
  let d := rankOf tn idx
  ⟨[srcInSplitsCell s d], [srcRelaySplitsCell (relayOf s tn) (nodeOf s) idx], Bool.true,
   some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩

/-- Exact Hop-1 C10 offset-descriptor transfer emitted by `hop1PutSlice`. -/
def srcHop1OffDescTransfer (s : Fin 4) (tn idx : Fin 2) : Transfer :=
  let d := rankOf tn idx
  ⟨[srcPerNodeOffCell s d], [srcRelayOffCell (relayOf s tn) (nodeOf s) idx], Bool.true,
   some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩

/-- Exact Hop-2 forwarding transfer emitted by `c11FwdPutSlice` from relay `rl` for source node `sn`
and destination local rank `idx` (so source `s = rankOf sn (localRankOf rl)` and dest `d = rankOf (nodeOf rl) idx`). -/
def srcHop2FwdTransfer (p : Params) (rl : Fin 4) (sn idx : Fin 2) : Transfer :=
  let s := rankOf sn (localRankOf rl)
  let d := rankOf (nodeOf rl) idx
  ⟨(List.range (p.count s d * p.H)).map fun k => srcTransferCell p s d k,
   (List.range (p.count s d * p.H)).map fun k => srcFwdBufCell p s d k,
   Bool.true,
   some ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩⟩

/-- Exact C13 own-rank blocking `getmem_block` transfer plan computed by `Shmem.Call.lower` on
`c13PullSlice` (`pe = rank`, `nbi = false`, `completesInCall = true`). -/
def srcC13PullTransfer (p : Params) (r s : Fin 4) : Transfer :=
  ⟨(List.range (p.count s r * p.H)).map fun k => srcFwdBufCell p s r k,
   (List.range (p.count s r * p.H)).map fun k => p.outputDataCell s r k,
   Bool.false,
   some ⟨.delivered (copyCtaOf r (localRankOf s)), .add, 1, .shmem .release⟩⟩

/-- Dynamic cursor step interpreter mirroring `agentProgramLocal`'s `Cursor.prepare` / `Cursor.resume`
loop on a fixed memory oracle `mem : Addr → MemCell` (used to verify concrete & parametric
multi-step cursor execution of `hop1PutSlice`, `c11FwdPutSlice`, and `c13PullSlice`). -/
noncomputable def runSliceCursor (args : LaunchArgs) (mem : Addr → MemCell) :
    Nat → Cursor → BlockState → Option (List Event × Cursor × BlockState)
  | 0, pc, st => some ([], pc, st)
  | n + 1, pc, st => do
    let cut ← pc.prepare args st
    match cut.next with
    | none => return ([], pc, cut.evaluated.state)
    | some (g, rest) =>
      let val : Option MemCell := match g.head.event with
        | .access .load addr _ => some (mem addr)
        | _ => none
      let rest' := rest.resume g [val]
      let (evs, finalPc, finalSt) ← runSliceCursor args mem n rest' cut.evaluated.state
      return (g.head.event :: evs, finalPc, finalSt)

/-- Exact expected 24-event sequence of `hop1PutSlice` on rank `s` for parameters `p`:
loops `tno ∈ [0, 1]` (`tn = (nodeOf s + tno) % 2`), `idx ∈ [0, 1]`, emitting 3 `ld`s
(`in_splits`, `in_offsets`, `per_node_offsets`) and 3 `putmem_nbi_block`s (data + 2 C10 descriptors)
per iteration (`24` events total, `12` puts). -/
def expectedHop1PutEvents (p : Params) (s : Fin 4) : List Event :=
  let tn0 : Fin 2 := nodeOf s
  let tn1 : Fin 2 := ⟨((nodeOf s).val + 1) % 2, Nat.mod_lt _ (by decide)⟩
  let iter (tn idx : Fin 2) : List Event :=
    let d := rankOf tn idx
    [ .access .load (srcInSplitsCell s d) (.atomic .gpu .relaxed),
      .access .load (srcInOffCell s d) (.atomic .gpu .relaxed),
      .access .load (srcPerNodeOffCell s d) (.atomic .gpu .relaxed),
      .initiate (srcHop1DataTransfer p s d),
      .initiate (srcHop1SplitDescTransfer s tn idx),
      .initiate (srcHop1OffDescTransfer s tn idx) ]
  iter tn0 0 ++ iter tn0 1 ++ iter tn1 0 ++ iter tn1 1

/-- Exact expected 12-event sequence of `c11FwdPutSlice` on relay `rl` for parameters `p`:
loops `sn ∈ [0, 1]`, `idx ∈ [0, 1]`, emitting 2 `ld`s (`relay_splits`, `relay_offsets`) and
1 `putmem_nbi_block` (`transfer_buffer → fwd_buffer`) per iteration (`12` events total, `4` puts). -/
def expectedC11FwdPutEvents (p : Params) (rl : Fin 4) : List Event :=
  let iter (sn idx : Fin 2) : List Event :=
    [ .access .load (srcRelaySplitsCell rl sn idx) (.atomic .gpu .relaxed),
      .access .load (srcRelayOffCell rl sn idx) (.atomic .gpu .relaxed),
      .initiate (srcHop2FwdTransfer p rl sn idx) ]
  iter 0 0 ++ iter 0 1 ++ iter 1 0 ++ iter 1 1

/-- Exact memory oracle encoding `p : Params` in the real source metadata regions (`i32` `.int` cells). -/
def paramsSrcMem (p : Params) (a : Addr) : MemCell :=
  match a.space, a.region, a.offset with
  | .global r, { name := "in_splits_offsets" }, off =>
    if hr : r < 4 then
      if ho : off < 4 then .of .int (Int.ofNat (p.count ⟨r, hr⟩ ⟨off, ho⟩))
      else if ho2 : off < 8 then .of .int (Int.ofNat (p.sendOffset ⟨r, hr⟩ ⟨off - 4, by omega⟩))
      else .of .int 0
    else .of .int 0
  | .global r, { name := "trans_in_splits_offsets" }, off =>
    if hr : r < 4 then
      if ho : 4 ≤ off ∧ off < 8 then .of .int (Int.ofNat (p.perNodeOffset ⟨r, hr⟩ ⟨off - 4, by omega⟩))
      else .of .int 0
    else .of .int 0
  | .global rl, { name := "relay_splits" }, off =>
    if hrl : rl < 4 then
      let rlF : Fin 4 := ⟨rl, hrl⟩
      if ho : off < 4 then
        let sn : Fin 2 := ⟨off / 2, by omega⟩
        let idx : Fin 2 := ⟨off % 2, by omega⟩
        let s := rankOf sn (localRankOf rlF)
        let d := rankOf (nodeOf rlF) idx
        .of .int (Int.ofNat (p.count s d))
      else if ho2 : off < 8 then
        let off' := off - 4
        let sn : Fin 2 := ⟨off' / 2, by omega⟩
        let idx : Fin 2 := ⟨off' % 2, by omega⟩
        let s := rankOf sn (localRankOf rlF)
        let d := rankOf (nodeOf rlF) idx
        .of .int (Int.ofNat (p.perNodeOffset s d))
      else .of .int 0
    else .of .int 0
  | .global d, { name := "out_splits" }, off =>
    if hd : d < 4 then
      if ho : off < 4 then .of .int (Int.ofNat (p.count ⟨off, ho⟩ ⟨d, hd⟩))
      else if ho2 : off < 8 then .of .int (Int.ofNat (p.recvOffset ⟨d, hd⟩ ⟨off - 4, by omega⟩))
      else .of .int 0
    else .of .int 0
  | .global d, { name := "recv_splits_offsets" }, off =>
    if hd : d < 4 then
      if ho : off < 4 then .of .int (Int.ofNat (p.count ⟨off, ho⟩ ⟨d, hd⟩))
      else if ho2 : off < 8 then .of .int (Int.ofNat (p.perNodeOffset ⟨off - 4, by omega⟩ ⟨d, hd⟩))
      else .of .int 0
    else .of .int 0
  | _, _, _ => .of .int 0

/-- `WorkReadFree` holds for all 13 executed compiled slices (every code node is pure register
arithmetic; all memory loads are `SiteEvent`s). -/
private theorem evalOp_constInt_eq (n : Int) (s : BlockState) :
    evalOp (.constInt n) s = some (Tile.scalar n) := by
  rw [evalOp]

private theorem evalOp_castNatToInt_eq {shape : TileShape} (x : Op .nat shape) (s : BlockState) :
    evalOp (.castNatToInt x) s = (evalOp x s).map fun t => ⟨fun i => Int.ofNat (t.data i)⟩ := by
  rw [evalOp]; cases evalOp x s <;> rfl

private theorem evalOp_castIntToNat_eq {shape : TileShape} (x : Op .int shape) (s : BlockState) :
    evalOp (.castIntToNat x) s = (evalOp x s).map fun t => ⟨fun i => (t.data i).toNat⟩ := by
  rw [evalOp]; cases evalOp x s <;> rfl

/-- **Slice 14 (`c13PullSlice`) exact front-end boundary:**
On `noIntraNegParams` (and checked for every `r : Fin 4`, `pid : Fin 2`):
1. `c13PullSlice` executes its first 3 `ld(...)` steps (`out_source_offset`, `out_splits`,
   `recv_offsets`) cleanly via `Cursor.prepare` / `Cursor.resume`;
2. At the very next step (`getmem_block`), `Cursor.prepare` returns `none` strictly because
   `Shmem.Call.lower` sets `completesInCall = !nbi = true` for blocking `getmem_block` and
   `Segments.lowerShmem` enforces `guard (!t.completesInCall)`;
3. Calling `Shmem.Call.lower` directly on `c13PullSlice`'s `getmem_block` with rank `r`'s own
   evaluated operands (`pe = r`, `src = fwd_buffer`, `dst = output`, `nbytes = count * H * 2`)
   succeeds with `some (.transfer ⟨cta, srcC13PullTransfer p r s, completesInCall := true⟩)`! -/
theorem src_c13Pull_getmem_lower_direct (r s : Fin 4) :
    let p := noIntraNegParams
    let cta := copyCtaOf r (localRankOf s)
    let ctx : Shmem.Context := {
      issuer := cta
      peCount := 4
      symmetric := srcSymm
      evalNat := fun stx =>
        match stx with
        | .atom _ "bytes" => some (p.count s r * p.H * 2)
        | .atom _ "pe" => some r.val
        | _ => none
      evalByteRange := fun stx bytes =>
        match stx with
        | .atom _ "dst" => srcByteRange default (p.outputDataCell s r 0) none bytes
        | .atom _ "src" => srcByteRange default (srcFwdBufCell p s r 0) none bytes
        | _ => none
      evalSignalWord := fun _ => none
      collectiveReady := fun _ => Bool.true
    }
    (Shmem.Call.copy (.get Bool.false)
      (.atom .none "dst") (.atom .none "src") (.atom .none "bytes") (.atom .none "pe")).lower ctx =
    some (.transfer ⟨cta, srcC13PullTransfer p r s, Bool.true⟩) := by
  dsimp only
  rcases r with ⟨r, hr⟩; rcases s with ⟨s, hs⟩
  interval_cases r <;> interval_cases s <;> d3_kernel_rfl

/-- Concrete verification of `c13PullSlice` stopping at its blocking `getmem_block` (`Cursor.prepare = none`)
after cleanly executing its first 3 `ld(...)` steps on every `(r : Fin 4, pid : Fin 2)`! -/
theorem src_c13Pull_cursor_stops_at_getmem (r : Fin 4) (pid : Fin 2) :
    let st : BlockState :=
      { (default : BlockState) with
        pids := DistState.programIds [pid.val]
        numPids := fun ax => if ax = 0 then 2 else 1 }
    ((runSliceCursor (srcCtaArgs r pid.val) (paramsSrcMem noIntraNegParams) 3
        (c13PullSlice "recv_splits_offsets" "out_splits" "output" "transfer_buffer"
          noIntraNegParams.maxNumToken noIntraNegParams.H 2 1).start st).map
      fun (evs, pc, st') => (evs.length, (pc.prepare (srcCtaArgs r pid.val) st').isNone)) =
    some (3, Bool.true) := by
  dsimp only
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

/-- Concrete verification of `hop1PutSlice` (all 24 steps: 12 `ld`s + 4 data puts + 8 C10 descriptor puts,
matching `expectedHop1PutEvents` and leaving `deliveredCount = 12`) for every rank `r : Fin 4`! -/
theorem src_hop1Put_exact_noIntraNeg (r : Fin 4) :
    let st : BlockState :=
      { (default : BlockState) with
        pids := DistState.programIds [1]
        numPids := fun ax => if ax = 0 then 2 else 1 }
    ((runSliceCursor (srcCtaArgs r 1) (paramsSrcMem noIntraNegParams) 30
        (hop1PutSlice "in_splits_offsets" "trans_in_splits_offsets" "relay_splits"
          "input" "transfer_buffer" noIntraNegParams.maxNumToken noIntraNegParams.H 2 1).start st).map
      fun (evs, pc, _) => (evs, pc.deliveredCount)) =
    some (expectedHop1PutEvents noIntraNegParams r, 12) := by
  dsimp only
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Concrete verification of `c11FwdPutSlice` (all 12 steps: 8 `ld`s + 4 Hop-2 forwarding puts,
matching `expectedC11FwdPutEvents` and leaving `deliveredCount = 4`) for every rank `r : Fin 4`! -/
theorem src_c11FwdPut_exact_noIntraNeg (r : Fin 4) :
    let st : BlockState :=
      { (default : BlockState) with
        pids := DistState.programIds [0]
        numPids := fun ax => if ax = 0 then 2 else 1 }
    ((runSliceCursor (srcCtaArgs r 0) (paramsSrcMem noIntraNegParams) 20
        (c11FwdPutSlice "relay_splits" "transfer_buffer"
          noIntraNegParams.maxNumToken noIntraNegParams.H 2 1).start st).map
      fun (evs, pc, _) => (evs, pc.deliveredCount)) =
    some (expectedC11FwdPutEvents noIntraNegParams r, 4) := by
  dsimp only
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

#axiomsClean srcTransferCell_offset_lt
#axiomsClean srcFwdBufCell_offset_bounds
#axiomsClean srcTransferCell_ne_srcFwdBufCell
#axiomsClean srcTransferCell_inj
#axiomsClean srcFwdBufCell_inj
#axiomsClean src_c8Zero_lowers
#axiomsClean src_openPeBar_lowers
#axiomsClean src_gr1_lowers
#axiomsClean src_hop1PushTail_lowers
#axiomsClean src_c3MetaWait_lowers
#axiomsClean src_c4RelayWait_lowers
#axiomsClean src_c11QuietSignal_lowers
#axiomsClean src_gr2_lowers
#axiomsClean src_c12C14Waits_lowers
#axiomsClean src_closeBar_lowers
#axiomsClean src_metaExchange_warp_lowers
#axiomsClean src_metaExchange_cta_refused
#axiomsClean src_hop1PushTailNoQuiet_lowers
#axiomsClean src_c11WrongVal_lowers
#axiomsClean src_c13Pull_getmem_lower_direct
#axiomsClean src_c13Pull_cursor_stops_at_getmem
#axiomsClean src_hop1Put_exact_noIntraNeg
#axiomsClean src_c11FwdPut_exact_noIntraNeg

#print_trust_assumptions src_metaExchange_warp_lowers
#print_trust_assumptions src_metaExchange_cta_refused
#print_trust_assumptions src_c13Pull_getmem_lower_direct
#print_trust_assumptions src_c13Pull_cursor_stops_at_getmem
#print_trust_assumptions src_hop1Put_exact_noIntraNeg
#print_trust_assumptions src_c11FwdPut_exact_noIntraNeg

end VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLowering
