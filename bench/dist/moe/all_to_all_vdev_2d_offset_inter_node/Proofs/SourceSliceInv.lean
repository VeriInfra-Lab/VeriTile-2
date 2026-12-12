-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: unified single-launch execution invariant (SrcInv), ¬Fault, CanCompleteFromEveryPrefix, and SrcPostcondition (including signed S7 AllToAllV, P8 metadata, C10 descriptors, and framing) for the real source-slice-derived launch sourceSliceLaunch (.verbatim and .splitMeta) (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceSliceLaunch
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Real Source-Slice Launch: Execution Invariant, Progress, Safety & Postcondition (`#1534`)

This module establishes the unified execution invariant `SrcInv` for `sourceSliceLaunch mode reach p w`
in both positive modes (`mode = .verbatim` and `mode = .splitMeta`), for arbitrary `reach : ShmemReach`
(including `.ownRank`), arbitrary `p : Params` satisfying `D3HostLaunch2x2 p sm sb dm`, arbitrary
`w : CellWrites`, and arbitrary `init : DistState` satisfying `SrcValidInit p init` (with **no** initial
`signal_pad` assumption — dirty initial `signal_pad` words are cleared by compiled `c8ZeroSlice`).

From `SrcInv`, we prove unconditionally (with zero `CountingEdge` constructions):
- `sourceSlice_no_fault`: `∀ sched f, Run ... → ¬ Fault l f` (both `.verbatim` and `.splitMeta`)
- `sourceSlice_can_complete`: `CanCompleteFromEveryPrefix` (both `.verbatim` and `.splitMeta`)
- `sourceSlice_post`: every completed run satisfies `SrcPostcondition mode p init final`, including
  signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`, P8
  int-encoded metadata (`recv_splits_offsets`, `out_splits`), C10 relay descriptors (`relay_splits`),
  Hop-1/Hop-2 staging buffers, final `signal_pad` values, and exterior memory framing. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceSliceInv
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLowering
open VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLaunch
open private bumpMem deliverMemory from VeriTile.Dist.Exec

/-! ## 1. Positive Modes, Step-Index Milestones, Precondition & Postcondition -/

/-- Positive modes of `sourceSliceLaunch`: `.verbatim` (single `signal_pad[0]` counter `EQ 8`)
and `.splitMeta` (same compiled slices except split meta words `signal_pad[7..14]`). -/
def isPosMode : SourceLaunchMode → Bool
  | .verbatim | .splitMeta => Bool.true
  | _ => Bool.false

def dC8 (mode : SourceLaunchMode) : Nat := if mode = .splitMeta then 9 else 0
def dC3 (mode : SourceLaunchMode) : Nat := dC8 mode + if mode = .splitMeta then 7 else 0
def dC14 (mode : SourceLaunchMode) : Nat := dC3 mode + if mode = .splitMeta then 7 else 0
def dPush (mode : SourceLaunchMode) : Nat := if mode = .splitMeta then 7 else 0

def metaLen (mode : SourceLaunchMode) : Nat := 53 + dC14 mode
def pushLen (mode : SourceLaunchMode) : Nat := 47 + dPush mode

def metaPeBar1BumpIdx (mode : SourceLaunchMode) : Nat := 6 + dC8 mode
def metaPeBar1WaitIdx (mode : SourceLaunchMode) : Nat := 7 + dC8 mode
def metaBuildIdx (mode : SourceLaunchMode) : Nat := 8 + dC8 mode
def metaGr1BumpIdx (mode : SourceLaunchMode) : Nat := 10 + dC8 mode
def metaGr1WaitIdx (mode : SourceLaunchMode) : Nat := 11 + dC8 mode
def metaExIdx (mode : SourceLaunchMode) (d : Fin 4) (k : Fin 2) : Nat :=
  13 + dC8 mode + 2 * d.val + k.val
def metaC3VerIdx : Nat := 21
def metaC3SplitIdx (s : Fin 4) (k : Fin 2) : Nat := 30 + 2 * s.val + k.val
def metaComputeOutIdx (mode : SourceLaunchMode) : Nat := 22 + dC3 mode
def metaC4WaitIdx (mode : SourceLaunchMode) (sn : Fin 2) : Nat := 23 + dC3 mode + sn.val
def metaC11LoadSplitIdx (mode : SourceLaunchMode) (sn idx : Fin 2) : Nat :=
  25 + dC3 mode + 3 * (2 * sn.val + idx.val)
def metaC11LoadOffIdx (mode : SourceLaunchMode) (sn idx : Fin 2) : Nat :=
  25 + dC3 mode + 3 * (2 * sn.val + idx.val) + 1
def metaC11FwdIdx (mode : SourceLaunchMode) (sn idx : Fin 2) : Nat :=
  25 + dC3 mode + 3 * (2 * sn.val + idx.val) + 2
def metaC11QuietIdx (mode : SourceLaunchMode) : Nat := 37 + dC3 mode
def metaC11SigIdx (mode : SourceLaunchMode) (lr : Fin 2) : Nat := 38 + dC3 mode + lr.val
def metaGr2BumpIdx (mode : SourceLaunchMode) : Nat := 41 + dC3 mode
def metaGr2WaitIdx (mode : SourceLaunchMode) : Nat := 42 + dC3 mode
def metaC12WaitIdx (mode : SourceLaunchMode) (lr : Fin 2) : Nat := 44 + dC3 mode + lr.val
def metaC14VerIdx : Nat := 46
def metaC14SplitIdx (s : Fin 4) (k : Fin 2) : Nat := 62 + 2 * s.val + k.val
def metaLocalCopyIdx (mode : SourceLaunchMode) : Nat := 47 + dC14 mode
def metaGr3BumpIdx (mode : SourceLaunchMode) : Nat := 49 + dC14 mode
def metaGr3WaitIdx (mode : SourceLaunchMode) : Nat := 50 + dC14 mode
def metaPeBar2BumpIdx (mode : SourceLaunchMode) : Nat := 51 + dC14 mode
def metaPeBar2WaitIdx (mode : SourceLaunchMode) : Nat := 52 + dC14 mode

def pushGr1BumpIdx : Nat := 1
def pushGr1WaitIdx : Nat := 2
/-- Target node index (`0` if `tn = nodeOf s`, `1` if `tn ≠ nodeOf s`) in `expectedHop1PutEvents`. -/
def hop1NodeSlot (s : Fin 4) (tn : Fin 2) : Fin 2 :=
  if tn = nodeOf s then 0 else 1
def hop1IterSlot (s : Fin 4) (tn idx : Fin 2) : Fin 4 :=
  ⟨2 * (hop1NodeSlot s tn).val + idx.val, by omega⟩
def pushHop1DataIdx (s d : Fin 4) : Nat :=
  4 + 6 * (hop1IterSlot s (nodeOf d) (localRankOf d)).val + 3
def pushHop1SplitIdx (s : Fin 4) (tn idx : Fin 2) : Nat :=
  4 + 6 * (hop1IterSlot s tn idx).val + 4
def pushHop1OffIdx (s : Fin 4) (tn idx : Fin 2) : Nat :=
  4 + 6 * (hop1IterSlot s tn idx).val + 5
def pushTailQuietIdx (tn : Fin 2) : Nat := 29 + 4 * tn.val
def pushTailSigIdx (tn : Fin 2) : Nat := 31 + 4 * tn.val
def pushGr2BumpIdx : Nat := 37
def pushGr2WaitIdx : Nat := 38
def pushC12WaitIdx (lr : Fin 2) : Nat := 40 + lr.val
def pushC14VerIdx : Nat := 42
def pushC14SplitIdx (s : Fin 4) (k : Fin 2) : Nat := 42 + 2 * s.val + k.val
def pushLocalCopyIdx (mode : SourceLaunchMode) : Nat := 43 + dPush mode
def pushGr3BumpIdx (mode : SourceLaunchMode) : Nat := 45 + dPush mode
def pushGr3WaitIdx (mode : SourceLaunchMode) : Nat := 46 + dPush mode

theorem srcMetaExplicitPlan_length_pos {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) :
    (srcMetaExplicitPlan mode p r).length = metaLen mode := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    simp [srcMetaExplicitPlan, eventsToSteps, splitMetaC8Steps, splitMetaExSteps,
      splitMetaWaitSteps, expectedC11FwdPutEvents, metaLen, dC14, dC3, dC8]

theorem srcPushExplicitPlan_length_pos {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) :
    (srcPushExplicitPlan mode p r).length = pushLen mode := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    simp [srcPushExplicitPlan, eventsToSteps, splitMetaWaitSteps, expectedHop1PutEvents,
      pushLen, dPush]

/-- Valid initial state before `sourceSliceLaunch` runs:
1. Grid dimension 0 has `numPids 0 = 2` on each rank's `metaCta r` (the 2-CTA grid `{pid 0, pid 1}`
   assumed by `c4RelayWaitSlice`'s `tl.num_programs(0) - 1 = 1`);
2. `in_splits_offsets[0..3]` holds the int-encoded split counts `p.count s d`.
**No assumption is placed on initial `signal_pad`, staging buffers, or `output`** — dirty initial
`signal_pad` words are cleared by compiled `c8ZeroSlice` before `openPeBarSlice`. -/
def SrcValidInit (p : Params) (init : DistState) : Prop :=
  (∀ r : Fin 4, (init.view (metaCta r)).numPids 0 = 2) ∧
  (∀ s d : Fin 4, init.cell (srcInSplitsCell s d) = .of .int (Int.ofNat (p.count s d)))

/-- Cells written during a positive run of `sourceSliceLaunch` (used for exterior memory framing). -/
def SrcWrittenCell (mode : SourceLaunchMode) (p : Params) (q : Addr) : Prop :=
  (∃ r d : Fin 4, q = srcInOffCell r d ∨ q = srcPerNodeOffCell r d ∨
    q = srcRecvSplitsCell r d ∨ q = srcRecvOffCell r d ∨
    q = srcOutSplitsCell r d ∨ q = srcOutOffCell r d) ∨
  (∃ rl : Fin 4, ∃ sn idx : Fin 2, q = srcRelaySplitsCell rl sn idx ∨ q = srcRelayOffCell rl sn idx) ∨
  (∃ r : Fin 4, q = srcMetaSigCell r ∨ (∃ sn : Fin 2, q = srcRelaySigCell r sn) ∨
    (∃ lr : Fin 2, q = srcFwdSigCell r lr) ∨
    (mode = .splitMeta ∧ ∃ s : Fin 4, ∃ k : Fin 2, q = srcSplitMetaSigCell r s k)) ∨
  (∃ s d : Fin 4, ∃ k < p.count s d * p.H,
    q = srcTransferCell p s d k ∨ q = srcFwdBufCell p s d k ∨ q = p.outputDataCell s d k)

/-- Exact postcondition on completed runs of `sourceSliceLaunch mode reach p w`
(`mode ∈ {.verbatim, .splitMeta}`):
1. Signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)` and
   exact physical `output` cell equality `final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)`;
2. P8 int-encoded metadata agreement on `recv_splits_offsets` and `out_splits`;
3. C10 int-encoded relay descriptor agreement on `relay_splits`;
4. Exact Hop-1 (`transfer_buffer`) and Hop-2 (`fwd_buffer`) physical cell delivery;
5. Exact final `signal_pad` values (`relay_signal = 1`, `fwd_signal = 1`, `meta_signal = 8` in
   `.verbatim`, `split_meta_signal = 1` in `.splitMeta`);
6. Exterior memory framing (`¬ SrcWrittenCell mode p q → final.mem.cell q = init.cell q`). -/
def SrcPostcondition (mode : SourceLaunchMode) (p : Params) (init : DistState)
    (final : Config Nat) : Prop :=
  AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) ∧
  (∀ s d : Fin 4, ∀ k < p.count s d * p.H,
    final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)) ∧
  (∀ d s : Fin 4,
    final.mem.cell (srcRecvSplitsCell d s) = .of .int (Int.ofNat (p.count s d)) ∧
    final.mem.cell (srcRecvOffCell d s) = .of .int (Int.ofNat (p.perNodeOffset s d)) ∧
    final.mem.cell (srcOutSplitsCell d s) = .of .int (Int.ofNat (p.count s d)) ∧
    final.mem.cell (srcOutOffCell d s) = .of .int (Int.ofNat (p.recvOffset d s))) ∧
  (∀ s d : Fin 4,
    final.mem.cell (srcRelaySplitsCell (relayOf s (nodeOf d)) (nodeOf s) (localRankOf d)) =
      .of .int (Int.ofNat (p.count s d)) ∧
    final.mem.cell (srcRelayOffCell (relayOf s (nodeOf d)) (nodeOf s) (localRankOf d)) =
      .of .int (Int.ofNat (p.perNodeOffset s d))) ∧
  (∀ s d : Fin 4, ∀ k < p.count s d * p.H,
    final.mem.cell (srcTransferCell p s d k) = init.cell (p.sendDataCell s d k) ∧
    final.mem.cell (srcFwdBufCell p s d k) = init.cell (p.sendDataCell s d k)) ∧
  (∀ r : Fin 4,
    (∀ sn : Fin 2, final.mem.cell (srcRelaySigCell r sn) = .of .nat 1) ∧
    (∀ lr : Fin 2, final.mem.cell (srcFwdSigCell r lr) = .of .nat 1) ∧
    (mode = .verbatim → final.mem.cell (srcMetaSigCell r) = .of .nat 8) ∧
    (mode = .splitMeta → ∀ s : Fin 4, ∀ k : Fin 2,
      final.mem.cell (srcSplitMetaSigCell r s k) = .of .nat 1)) ∧
  (∀ q, ¬ SrcWrittenCell mode p q → final.mem.cell q = init.cell q)

/-! ## 2. Finite Transfer Tags (`SrcTxTag`) & History Classification (`SrcHistTag`) -/

/-- The 96 distinct asynchronous transfers initiated during one launch of `sourceSliceLaunch`. -/
inductive SrcTxTag where
  | metaTx (s d : Fin 4) (k : Fin 2)
  | hop1Data (s d : Fin 4)
  | hop1Split (s : Fin 4) (tn idx : Fin 2)
  | hop1Off (s : Fin 4) (tn idx : Fin 2)
  | hop2Fwd (rl : Fin 4) (sn idx : Fin 2)
deriving DecidableEq

def SrcTxTag.owner : SrcTxTag → Agent
  | .metaTx s _ _ => metaWarp s
  | .hop1Data s _ | .hop1Split s _ _ | .hop1Off s _ _ => pushCta s
  | .hop2Fwd rl _ _ => metaCta rl

def SrcTxTag.program : SrcTxTag → Agent
  | .metaTx s _ _ => metaCta s
  | .hop1Data s _ | .hop1Split s _ _ | .hop1Off s _ _ => pushCta s
  | .hop2Fwd rl _ _ => metaCta rl

def SrcTxTag.stepIdx (mode : SourceLaunchMode) : SrcTxTag → Nat
  | .metaTx _ d k => metaExIdx mode d k
  | .hop1Data s d => pushHop1DataIdx s d
  | .hop1Split s tn idx => pushHop1SplitIdx s tn idx
  | .hop1Off s tn idx => pushHop1OffIdx s tn idx
  | .hop2Fwd _ sn idx => metaC11FwdIdx mode sn idx

def SrcTxTag.transfer (mode : SourceLaunchMode) (p : Params) : SrcTxTag → Transfer
  | .metaTx s d k => if mode = .splitMeta then srcSplitMetaTransfer s d k else srcMetaTransfer s d k
  | .hop1Data s d => srcHop1DataTransfer p s d
  | .hop1Split s tn idx => srcHop1SplitDescTransfer s tn idx
  | .hop1Off s tn idx => srcHop1OffDescTransfer s tn idx
  | .hop2Fwd rl sn idx => srcHop2FwdTransfer p rl sn idx

theorem SrcTxTag.transfer_nbi (mode : SourceLaunchMode) (p : Params) (t : SrcTxTag) :
    (t.transfer mode p).nbi = Bool.true := by
  cases t with
  | metaTx s d k =>
    unfold SrcTxTag.transfer
    split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer] <;> split_ifs <;> rfl
  | hop1Data s d => rfl
  | hop1Split s tn idx => rfl
  | hop1Off s tn idx => rfl
  | hop2Fwd rl sn idx => rfl

theorem SrcTxTag.transfer_src_dst_len (mode : SourceLaunchMode) (p : Params) (t : SrcTxTag) :
    (t.transfer mode p).src.length = (t.transfer mode p).dst.length := by
  cases t with
  | metaTx s d k =>
    unfold SrcTxTag.transfer
    split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer] <;> split_ifs <;> rfl
  | hop1Data s d => simp [SrcTxTag.transfer, srcHop1DataTransfer]
  | hop1Split s tn idx => rfl
  | hop1Off s tn idx => rfl
  | hop2Fwd rl sn idx => simp [SrcTxTag.transfer, srcHop2FwdTransfer]

theorem SrcTxTag.transfer_completion_some (mode : SourceLaunchMode) (p : Params) (t : SrcTxTag) :
    (t.transfer mode p).completion.isSome = Bool.true := by
  cases t with
  | metaTx s d k =>
    unfold SrcTxTag.transfer
    split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer] <;> split_ifs <;> rfl
  | hop1Data s d => rfl
  | hop1Split s tn idx => rfl
  | hop1Off s tn idx => rfl
  | hop2Fwd rl sn idx => rfl

/-- Unique ghost classification of every occurrence in `cfg.history`. -/
inductive SrcHistTag where
  | metaSeg (r : Fin 4) (n : Nat)
  | metaFire (r : Fin 4) (n : Nat)
  | pushSeg (r : Fin 4) (n : Nat)
  | pushFire (r : Fin 4) (n : Nat)
  | deliv (t : SrcTxTag)
deriving DecidableEq

def SrcTxTag.fireTag (mode : SourceLaunchMode) : SrcTxTag → SrcHistTag
  | .metaTx s d k => .metaFire s (metaExIdx mode d k)
  | .hop1Data s d => .pushFire s (pushHop1DataIdx s d)
  | .hop1Split s tn idx => .pushFire s (pushHop1SplitIdx s tn idx)
  | .hop1Off s tn idx => .pushFire s (pushHop1OffIdx s tn idx)
  | .hop2Fwd rl sn idx => .metaFire rl (metaC11FwdIdx mode sn idx)

theorem SrcTxTag.fireTag_inj (mode : SourceLaunchMode) {t₁ t₂ : SrcTxTag}
    (h : t₁.fireTag mode = t₂.fireTag mode) : t₁ = t₂ := by
  cases t₁ with
  | metaTx s₁ d₁ k₁ =>
    cases t₂ with
    | metaTx s₂ d₂ k₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.metaFire.injEq, metaExIdx] at h
      obtain ⟨rfl, h⟩ := h
      have hd : d₁ = d₂ := Fin.ext (by omega)
      have hk : k₁ = k₂ := Fin.ext (by omega)
      subst hd; subst hk; rfl
    | hop2Fwd rl sn idx =>
      simp only [SrcTxTag.fireTag, SrcHistTag.metaFire.injEq, metaExIdx, metaC11FwdIdx, dC8, dC3] at h
      obtain ⟨_, h⟩ := h; split_ifs at h <;> omega
    | _ => simp [SrcTxTag.fireTag] at h
  | hop1Data s₁ d₁ =>
    cases t₂ with
    | hop1Data s₂ d₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1DataIdx, hop1IterSlot, hop1NodeSlot] at h
      obtain ⟨rfl, h⟩ := h
      fin_cases s₁ <;> fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at h ⊢
    | hop1Split s₂ tn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1DataIdx, pushHop1SplitIdx] at h
      omega
    | hop1Off s₂ tn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1DataIdx, pushHop1OffIdx] at h
      omega
    | _ => simp [SrcTxTag.fireTag] at h
  | hop1Split s₁ tn₁ idx₁ =>
    cases t₂ with
    | hop1Data s₂ d₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1SplitIdx, pushHop1DataIdx] at h
      omega
    | hop1Split s₂ tn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1SplitIdx, hop1IterSlot, hop1NodeSlot] at h
      obtain ⟨rfl, h⟩ := h
      fin_cases s₁ <;> fin_cases tn₁ <;> fin_cases idx₁ <;> fin_cases tn₂ <;> fin_cases idx₂ <;>
        simp [nodeOf] at h ⊢
    | hop1Off s₂ tn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1SplitIdx, pushHop1OffIdx] at h
      omega
    | _ => simp [SrcTxTag.fireTag] at h
  | hop1Off s₁ tn₁ idx₁ =>
    cases t₂ with
    | hop1Data s₂ d₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1OffIdx, pushHop1DataIdx] at h
      omega
    | hop1Split s₂ tn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1OffIdx, pushHop1SplitIdx] at h
      omega
    | hop1Off s₂ tn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.pushFire.injEq, pushHop1OffIdx, hop1IterSlot, hop1NodeSlot] at h
      obtain ⟨rfl, h⟩ := h
      fin_cases s₁ <;> fin_cases tn₁ <;> fin_cases idx₁ <;> fin_cases tn₂ <;> fin_cases idx₂ <;>
        simp [nodeOf] at h ⊢
    | _ => simp [SrcTxTag.fireTag] at h
  | hop2Fwd rl₁ sn₁ idx₁ =>
    cases t₂ with
    | metaTx s₂ d₂ k₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.metaFire.injEq, metaExIdx, metaC11FwdIdx, dC8, dC3] at h
      obtain ⟨_, h⟩ := h; split_ifs at h <;> omega
    | hop2Fwd rl₂ sn₂ idx₂ =>
      simp only [SrcTxTag.fireTag, SrcHistTag.metaFire.injEq, metaC11FwdIdx] at h
      obtain ⟨rfl, h⟩ := h
      have hsn : sn₁ = sn₂ := Fin.ext (by omega)
      have hidx : idx₁ = idx₂ := Fin.ext (by omega)
      subst hsn; subst hidx; rfl
    | _ => simp [SrcTxTag.fireTag] at h

/-- Helper: exact equality of `hop1IterSlot` inverse mapping. -/
theorem rankOf_nodeOf_localRankOf (d : Fin 4) : rankOf (nodeOf d) (localRankOf d) = d := by
  fin_cases d <;> rfl

theorem nodeOf_rankOf (n lr : Fin 2) : nodeOf (rankOf n lr) = n := by
  fin_cases n <;> fin_cases lr <;> rfl

theorem localRankOf_rankOf (n lr : Fin 2) : localRankOf (rankOf n lr) = lr := by
  fin_cases n <;> fin_cases lr <;> rfl

theorem relayOf_eq (s : Fin 4) (tn : Fin 2) : relayOf s tn = rankOf tn (localRankOf s) := by
  fin_cases s <;> fin_cases tn <;> rfl

theorem relayOf_inv (rl : Fin 4) (sn : Fin 2) :
    relayOf (rankOf sn (localRankOf rl)) (nodeOf rl) = rl := by
  fin_cases rl <;> fin_cases sn <;> rfl

theorem relay_inj {s₁ s₂ : Fin 4} {tn₁ tn₂ idx₁ idx₂ : Fin 2}
    (hr : relayOf s₁ tn₁ = relayOf s₂ tn₂) (hsn : nodeOf s₁ = nodeOf s₂) (hidx : idx₁ = idx₂) :
    s₁ = s₂ ∧ tn₁ = tn₂ ∧ idx₁ = idx₂ := by
  subst hidx
  have hs : s₁ = s₂ := by
    fin_cases s₁ <;> fin_cases s₂ <;> fin_cases tn₁ <;> fin_cases tn₂ <;>
      simp [relayOf, nodeOf, localRankOf, rankOf] at hr hsn ⊢
  subst hs
  have htn : tn₁ = tn₂ := by
    fin_cases s₁ <;> fin_cases tn₁ <;> fin_cases tn₂ <;>
      simp [relayOf, nodeOf, localRankOf, rankOf] at hr ⊢
  exact ⟨rfl, htn, rfl⟩

/-! ## 3. Exact Step-Lookup Lemmas for `srcMetaExplicitPlan` & `srcPushExplicitPlan` -/

/-- Exact emission of `srcMetaExplicitPlan` at every transfer initiation step. -/
theorem metaExplicit_metaEx {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r d : Fin 4) (k : Fin 2) :
    (srcMetaExplicitPlan mode p r)[metaExIdx mode d k]? =
      some ⟨srcNoopSeg (metaCta r),
        ⟨metaWarp r, .initiate ((SrcTxTag.metaTx r d k).transfer mode p), .noValue⟩⟩ := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    fin_cases d <;> fin_cases k <;>
      simp [srcMetaExplicitPlan, eventsToSteps, splitMetaC8Steps, splitMetaExSteps,
        metaExIdx, dC8, SrcTxTag.transfer]

theorem metaExplicit_c11Fwd {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (rl : Fin 4) (sn idx : Fin 2) :
    (srcMetaExplicitPlan mode p rl)[metaC11FwdIdx mode sn idx]? =
      some ⟨srcNoopSeg (metaCta rl),
        ⟨metaCta rl, .initiate ((SrcTxTag.hop2Fwd rl sn idx).transfer mode p), .noValue⟩⟩ := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    fin_cases sn <;> fin_cases idx <;>
      simp [srcMetaExplicitPlan, eventsToSteps, splitMetaC8Steps, splitMetaExSteps,
        splitMetaWaitSteps, expectedC11FwdPutEvents, metaC11FwdIdx, dC8, dC3, SrcTxTag.transfer]

theorem pushExplicit_hop1Data {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (s d : Fin 4) :
    (srcPushExplicitPlan mode p s)[pushHop1DataIdx s d]? =
      some ⟨srcNoopSeg (pushCta s),
        ⟨pushCta s, .initiate ((SrcTxTag.hop1Data s d).transfer mode p), .noValue⟩⟩ := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    fin_cases s <;> fin_cases d <;>
      simp [srcPushExplicitPlan, eventsToSteps, expectedHop1PutEvents, pushHop1DataIdx,
        hop1IterSlot, hop1NodeSlot, nodeOf, localRankOf, rankOf, SrcTxTag.transfer]

theorem pushExplicit_hop1Split {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (s : Fin 4) (tn idx : Fin 2) :
    (srcPushExplicitPlan mode p s)[pushHop1SplitIdx s tn idx]? =
      some ⟨srcNoopSeg (pushCta s),
        ⟨pushCta s, .initiate ((SrcTxTag.hop1Split s tn idx).transfer mode p), .noValue⟩⟩ := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    fin_cases s <;> fin_cases tn <;> fin_cases idx <;>
      simp [srcPushExplicitPlan, eventsToSteps, expectedHop1PutEvents, pushHop1SplitIdx,
        hop1IterSlot, hop1NodeSlot, nodeOf, localRankOf, rankOf, SrcTxTag.transfer]

theorem pushExplicit_hop1Off {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (s : Fin 4) (tn idx : Fin 2) :
    (srcPushExplicitPlan mode p s)[pushHop1OffIdx s tn idx]? =
      some ⟨srcNoopSeg (pushCta s),
        ⟨pushCta s, .initiate ((SrcTxTag.hop1Off s tn idx).transfer mode p), .noValue⟩⟩ := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    fin_cases s <;> fin_cases tn <;> fin_cases idx <;>
      simp [srcPushExplicitPlan, eventsToSteps, expectedHop1PutEvents, pushHop1OffIdx,
        hop1IterSlot, hop1NodeSlot, nodeOf, localRankOf, rankOf, SrcTxTag.transfer]

private theorem getElem?_append_cases {α : Type} {xs ys : List α} {n : Nat} {x : α}
    (h : (xs ++ ys)[n]? = some x) :
    (n < xs.length ∧ xs[n]? = some x) ∨ (xs.length ≤ n ∧ ys[n - xs.length]? = some x) := by
  by_cases hlt : n < xs.length
  · left; rw [List.getElem?_append_left hlt] at h; exact ⟨hlt, h⟩
  · right; rw [List.getElem?_append_right (by omega)] at h; exact ⟨by omega, h⟩

/-- Converse classification of EVERY `.initiate` emission in `srcMetaExplicitPlan`. -/
theorem metaExplicit_initiate_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcMetaExplicitPlan mode p r)[n]? = some st) {tr : Transfer}
    (hev : st.emit.event = .initiate tr) :
    ∃ tag : SrcTxTag, tag.fireTag mode = .metaFire r n ∧
      st.emit = ⟨tag.owner, .initiate (tag.transfer mode p), .noValue⟩ := by
  have hno_evs : ∀ (a : Agent) (seg : Segment) (evs : List Event) (k : Nat),
      (∀ e ∈ evs, ∀ t, e ≠ .initiate t) →
      (eventsToSteps a seg evs)[k]? = some st → False := by
    intro a seg evs k hall hg
    have hm := List.mem_of_getElem? hg
    simp only [eventsToSteps, List.mem_map] at hm
    obtain ⟨e, he, rfl⟩ := hm
    exact hall e he tr hev
  unfold srcMetaExplicitPlan at hget
  simp only [List.append_assoc] at hget
  -- Split off each block using getElem?_append_cases
  have hmode : mode = .verbatim ∨ mode = .splitMeta := by
    cases mode <;> simp [isPosMode] at hpos ⊢
  -- Helper: check the 8 metaEx steps (starting at 13 + dC8 mode) and 12 C11 steps (starting at 25 + dC3 mode)
  have hmetaEx_check : ∀ m,
      (if mode = .splitMeta then splitMetaExSteps r
       else eventsToSteps (metaWarp r) (srcNoopSeg (metaCta r))
         [ .initiate (srcMetaTransfer r 0 0), .initiate (srcMetaTransfer r 0 1),
           .initiate (srcMetaTransfer r 1 0), .initiate (srcMetaTransfer r 1 1),
           .initiate (srcMetaTransfer r 2 0), .initiate (srcMetaTransfer r 2 1),
           .initiate (srcMetaTransfer r 3 0), .initiate (srcMetaTransfer r 3 1) ])[m]? = some st →
      n = 13 + dC8 mode + m →
      ∃ tag : SrcTxTag, tag.fireTag mode = .metaFire r n ∧
        st.emit = ⟨tag.owner, .initiate (tag.transfer mode p), .noValue⟩ := by
    intro m hg hn
    have hmlt : m < 8 := by
      have := (List.getElem?_eq_some_iff.mp hg).1
      rcases hmode with rfl | rfl <;>
        simpa [splitMetaExSteps, eventsToSteps] using this
    rcases hmode with rfl | rfl <;>
      (interval_cases m <;>
       simp only [splitMetaExSteps, eventsToSteps, List.map_cons, List.map_nil,
         List.getElem?_cons_zero, List.getElem?_cons_succ, ↓reduceIte, reduceCtorEq,
         Option.some.injEq] at hg <;>
       subst hg <;> subst hn)
    · exact ⟨.metaTx r 0 0, rfl, rfl⟩
    · exact ⟨.metaTx r 0 1, rfl, rfl⟩
    · exact ⟨.metaTx r 1 0, rfl, rfl⟩
    · exact ⟨.metaTx r 1 1, rfl, rfl⟩
    · exact ⟨.metaTx r 2 0, rfl, rfl⟩
    · exact ⟨.metaTx r 2 1, rfl, rfl⟩
    · exact ⟨.metaTx r 3 0, rfl, rfl⟩
    · exact ⟨.metaTx r 3 1, rfl, rfl⟩
    · exact ⟨.metaTx r 0 0, rfl, rfl⟩
    · exact ⟨.metaTx r 0 1, rfl, rfl⟩
    · exact ⟨.metaTx r 1 0, rfl, rfl⟩
    · exact ⟨.metaTx r 1 1, rfl, rfl⟩
    · exact ⟨.metaTx r 2 0, rfl, rfl⟩
    · exact ⟨.metaTx r 2 1, rfl, rfl⟩
    · exact ⟨.metaTx r 3 0, rfl, rfl⟩
    · exact ⟨.metaTx r 3 1, rfl, rfl⟩
  have hc11_check : ∀ m,
      (eventsToSteps (metaCta r) (srcNoopSeg (metaCta r)) (expectedC11FwdPutEvents p r))[m]? = some st →
      n = 25 + dC3 mode + m →
      ∃ tag : SrcTxTag, tag.fireTag mode = .metaFire r n ∧
        st.emit = ⟨tag.owner, .initiate (tag.transfer mode p), .noValue⟩ := by
    intro m hg hn
    have hmlt : m < 12 := by
      have := (List.getElem?_eq_some_iff.mp hg).1
      simpa [eventsToSteps, expectedC11FwdPutEvents] using this
    interval_cases m
    all_goals
      simp only [eventsToSteps, expectedC11FwdPutEvents, List.cons_append, List.nil_append,
        List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hg
      subst hg
      first
      | (cases hev; done)
      | (subst hn; first
          | exact ⟨.hop2Fwd r 0 0, (by simp [SrcTxTag.fireTag, metaC11FwdIdx]), rfl⟩
          | exact ⟨.hop2Fwd r 0 1, (by simp [SrcTxTag.fireTag, metaC11FwdIdx]), rfl⟩
          | exact ⟨.hop2Fwd r 1 0, (by simp [SrcTxTag.fireTag, metaC11FwdIdx]), rfl⟩
          | exact ⟨.hop2Fwd r 1 1, (by simp [SrcTxTag.fireTag, metaC11FwdIdx]), rfl⟩)
  -- Walk the append spine
  rcases getElem?_append_cases hget with ⟨_, h0⟩ | ⟨hge0, hget⟩
  · exfalso; exact hno_evs _ _ _ _ (by intro e he t h; simp at he; rcases he with rfl|rfl|rfl|rfl|rfl <;> cases h) h0
  simp only [eventsToSteps, List.length_map, List.length_cons, List.length_nil] at hge0 hget
  rcases getElem?_append_cases hget with ⟨_, h1⟩ | ⟨hge1, hget⟩
  · exfalso
    rcases hmode with rfl | rfl
    · simp at h1
    · simp only [↓reduceIte, splitMetaC8Steps] at h1
      exact hno_evs _ _ _ _ (by intro e he t h; simp at he; rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> cases h) h1
  have hlen1 : (if mode = .splitMeta then splitMetaC8Steps r else []).length = dC8 mode := by
    rcases hmode with rfl | rfl <;> rfl
  rw [hlen1] at hge1 hget
  rcases getElem?_append_cases hget with ⟨_, h2⟩ | ⟨hge2, hget⟩
  · exfalso; exact hno_evs _ _ _ _ (by intro e he t h; simp at he; rcases he with rfl|rfl|rfl <;> cases h) h2
  simp only [eventsToSteps, List.length_map, List.length_cons, List.length_nil] at hge2 hget
  rcases getElem?_append_cases hget with ⟨_, h3⟩ | ⟨hge3, hget⟩
  · exfalso; have hm := List.mem_of_getElem? h3; simp at hm; subst hm; simp at hev
  simp only [List.length_cons, List.length_nil] at hge3 hget
  rcases getElem?_append_cases hget with ⟨_, h4⟩ | ⟨hge4, hget⟩
  · exfalso; exact hno_evs _ _ _ _ (by intro e he t h; simp at he; rcases he with rfl|rfl|rfl|rfl <;> cases h) h4
  simp only [eventsToSteps, List.length_map, List.length_cons, List.length_nil] at hge4 hget
  rcases getElem?_append_cases hget with ⟨_, h5⟩ | ⟨hge5, hget⟩
  · exact hmetaEx_check _ h5 (by omega)
  have hlen5 : (if mode = .splitMeta then splitMetaExSteps r
      else List.map (fun e => ({ seg := srcNoopSeg (metaCta r), emit := ⟨metaWarp r, e, .noValue⟩ } : SrcPlanStep))
        [ .initiate (srcMetaTransfer r 0 0), .initiate (srcMetaTransfer r 0 1),
          .initiate (srcMetaTransfer r 1 0), .initiate (srcMetaTransfer r 1 1),
          .initiate (srcMetaTransfer r 2 0), .initiate (srcMetaTransfer r 2 1),
          .initiate (srcMetaTransfer r 3 0), .initiate (srcMetaTransfer r 3 1) ]).length = 8 := by
    rcases hmode with rfl | rfl <;> rfl
  rw [hlen5] at hge5 hget
  rcases getElem?_append_cases hget with ⟨_, h6⟩ | ⟨hge6, hget⟩
  · exfalso
    rcases hmode with rfl | rfl
    · simp only [reduceCtorEq, ↓reduceIte] at h6
      have hm := List.mem_of_getElem? h6; simp at hm; subst hm; simp at hev
    · simp only [↓reduceIte, splitMetaWaitSteps] at h6
      exact hno_evs _ _ _ _ (by intro e he t h; simp at he; rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> cases h) h6
  have hlen6 : (if mode = .splitMeta then splitMetaWaitSteps (metaCta r) r
      else List.map (fun e => ({ seg := srcNoopSeg (metaCta r), emit := ⟨metaCta r, e, .noValue⟩ } : SrcPlanStep))
        [.wait (.word (srcMetaSigCell r)) .eq 8 (.shmem .acquire)]).length =
      1 + (dC3 mode - dC8 mode) := by
    rcases hmode with rfl | rfl <;> rfl
  rw [hlen6] at hge6 hget
  rcases getElem?_append_cases hget with ⟨_, h7⟩ | ⟨hge7, hget⟩
  · exfalso; have hm := List.mem_of_getElem? h7; simp at hm; subst hm; simp at hev
  simp only [List.length_cons, List.length_nil] at hge7 hget
  rcases getElem?_append_cases hget with ⟨_, h8⟩ | ⟨hge8, hget⟩
  · exfalso
    have hnd : mode ≠ .dropC4 := by rcases hmode with rfl | rfl <;> decide
    simp only [hnd, ↓reduceIte] at h8
    have hm := List.mem_of_getElem? h8; simp at hm; rcases hm with rfl | rfl <;> simp at hev
  have hlen8 : (if mode = .dropC4 then [] else List.map (fun e => ({ seg := srcNoopSeg (metaCta r), emit := ⟨metaCta r, e, .noValue⟩ } : SrcPlanStep))
      [ .wait (.word (srcRelaySigCell r 0)) .ge 1 (.shmem .acquire),
        .wait (.word (srcRelaySigCell r 1)) .ge 1 (.shmem .acquire) ]).length = 2 := by
    rcases hmode with rfl | rfl <;> rfl
  rw [hlen8] at hge8 hget
  rcases getElem?_append_cases hget with ⟨_, h9⟩ | ⟨_, hget⟩
  · have h_off : n = 25 + dC3 mode +
        (n - 5 - dC8 mode - 3 - 1 - 4 - 8 - (1 + (dC3 mode - dC8 mode)) - 1 - 2) := by
      rcases hmode with rfl | rfl <;> simp only [dC8, dC3, ↓reduceIte, reduceCtorEq] at hge1 hge2 hge3 hge4 hge5 hge6 hge7 hge8 ⊢ <;> omega
    exact hc11_check _ h9 h_off
  -- Remaining blocks (C11 quiet/sig, GR2, C12/C14, localCopy, closeBar) contain NO .initiate!
  exfalso
  have hm := List.mem_of_getElem? hget
  simp only [List.mem_append] at hm
  rcases hm with hm | hm | hm | hm | hm
  · simp only [eventsToSteps, List.mem_map] at hm
    obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl <;> cases hev
  · simp only [eventsToSteps, List.mem_map] at hm
    obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl|rfl <;> cases hev
  · rcases hmode with rfl | rfl
    · simp only [reduceCtorEq, ↓reduceIte, eventsToSteps, List.mem_map] at hm
      obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl <;> cases hev
    · simp only [↓reduceIte, List.mem_append, splitMetaWaitSteps, eventsToSteps, List.mem_map] at hm
      rcases hm with ⟨e, he, rfl⟩ | ⟨e, he, rfl⟩
      · simp at he; rcases he with rfl|rfl <;> cases hev
      · simp at he; rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> cases hev
  · simp at hm; subst hm; simp at hev
  · simp only [eventsToSteps, List.mem_map] at hm
    obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl|rfl|rfl <;> cases hev

/-- Converse classification of EVERY `.initiate` emission in `srcPushExplicitPlan`. -/
theorem pushExplicit_initiate_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcPushExplicitPlan mode p r)[n]? = some st) {tr : Transfer}
    (hev : st.emit.event = .initiate tr) :
    ∃ tag : SrcTxTag, tag.fireTag mode = .pushFire r n ∧
      st.emit = ⟨tag.owner, .initiate (tag.transfer mode p), .noValue⟩ := by
  have hmode : mode = .verbatim ∨ mode = .splitMeta := by
    cases mode <;> simp [isPosMode] at hpos ⊢
  let tn0 : Fin 2 := nodeOf r
  let tn1 : Fin 2 := ⟨((nodeOf r).val + 1) % 2, Nat.mod_lt _ (by decide)⟩
  have hslot0 : hop1NodeSlot r tn0 = 0 := by simp [hop1NodeSlot, tn0]
  have hslot1 : hop1NodeSlot r tn1 = 1 := by fin_cases r <;> decide
  unfold srcPushExplicitPlan at hget
  simp only [List.append_assoc] at hget
  rcases getElem?_append_cases hget with ⟨_, h0⟩ | ⟨hge0, hget⟩
  · exfalso; have hm := List.mem_of_getElem? h0
    simp only [eventsToSteps, List.mem_map] at hm
    obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl|rfl <;> cases hev
  simp only [eventsToSteps, List.length_map, List.length_cons, List.length_nil] at hge0 hget
  rcases getElem?_append_cases hget with ⟨hlt1, h1⟩ | ⟨_, hget⟩
  · have hmlt : n - 4 < 24 := by
      simpa [expectedHop1PutEvents] using hlt1
    change (List.map _ (expectedHop1PutEvents p r))[n - 4]? = some st at h1
    generalize hm : n - 4 = m at hmlt h1
    have hn : n = 4 + m := by omega
    interval_cases m
    all_goals
      simp only [expectedHop1PutEvents, List.cons_append, List.nil_append,
        List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at h1
      subst h1
      first
      | (cases hev; done)
      | (subst hn; first
          | exact ⟨.hop1Data r (rankOf tn0 0), (by simp [SrcTxTag.fireTag, pushHop1DataIdx, hop1IterSlot, nodeOf_rankOf, localRankOf_rankOf, hslot0]), rfl⟩
          | exact ⟨.hop1Split r tn0 0, (by simp [SrcTxTag.fireTag, pushHop1SplitIdx, hop1IterSlot, hslot0]), rfl⟩
          | exact ⟨.hop1Off r tn0 0, (by simp [SrcTxTag.fireTag, pushHop1OffIdx, hop1IterSlot, hslot0]), rfl⟩
          | exact ⟨.hop1Data r (rankOf tn0 1), (by simp [SrcTxTag.fireTag, pushHop1DataIdx, hop1IterSlot, nodeOf_rankOf, localRankOf_rankOf, hslot0]), rfl⟩
          | exact ⟨.hop1Split r tn0 1, (by simp [SrcTxTag.fireTag, pushHop1SplitIdx, hop1IterSlot, hslot0]), rfl⟩
          | exact ⟨.hop1Off r tn0 1, (by simp [SrcTxTag.fireTag, pushHop1OffIdx, hop1IterSlot, hslot0]), rfl⟩
          | exact ⟨.hop1Data r (rankOf tn1 0), (by simp [SrcTxTag.fireTag, pushHop1DataIdx, hop1IterSlot, nodeOf_rankOf, localRankOf_rankOf, hslot1]), rfl⟩
          | exact ⟨.hop1Split r tn1 0, (by simp [SrcTxTag.fireTag, pushHop1SplitIdx, hop1IterSlot, hslot1]), rfl⟩
          | exact ⟨.hop1Off r tn1 0, (by simp [SrcTxTag.fireTag, pushHop1OffIdx, hop1IterSlot, hslot1]), rfl⟩
          | exact ⟨.hop1Data r (rankOf tn1 1), (by simp [SrcTxTag.fireTag, pushHop1DataIdx, hop1IterSlot, nodeOf_rankOf, localRankOf_rankOf, hslot1]), rfl⟩
          | exact ⟨.hop1Split r tn1 1, (by simp [SrcTxTag.fireTag, pushHop1SplitIdx, hop1IterSlot, hslot1]), rfl⟩
          | exact ⟨.hop1Off r tn1 1, (by simp [SrcTxTag.fireTag, pushHop1OffIdx, hop1IterSlot, hslot1]), rfl⟩)
  · exfalso
    have hm := List.mem_of_getElem? hget
    simp only [List.mem_append] at hm
    rcases hm with hm | hm | hm | hm | hm
    · have hnc : mode ≠ .noC2Quiet := by rcases hmode with rfl | rfl <;> decide
      simp only [hnc, ↓reduceIte, List.mem_append, List.mem_map] at hm
      rcases hm with ⟨e, he, rfl⟩ | ⟨e, he, rfl⟩ <;> (simp at he; rcases he with rfl|rfl|rfl|rfl <;> cases hev)
    · simp only [List.mem_map] at hm
      obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl|rfl <;> cases hev
    · rcases hmode with rfl | rfl
      · simp only [reduceCtorEq, ↓reduceIte, List.mem_map] at hm
        obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl <;> cases hev
      · simp only [↓reduceIte, List.mem_append, splitMetaWaitSteps, eventsToSteps, List.mem_map] at hm
        rcases hm with ⟨e, he, rfl⟩ | ⟨e, he, rfl⟩
        · simp at he; rcases he with rfl|rfl <;> cases hev
        · simp at he; rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> cases hev
    · simp at hm; subst hm; simp at hev
    · simp only [List.mem_map] at hm
      obtain ⟨e, he, rfl⟩ := hm; simp at he; rcases he with rfl|rfl|rfl <;> cases hev

/-! ## 4. `bumpMem` / `deliverMemory` / Segment Memory Helpers -/

theorem numPids_of_sameLocal {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    (τ.view a).numPids = (σ.view a).numPids := by
  unfold DistState.SameLocal at h
  exact (congrArg BlockState.numPids h).symm

theorem foldl_put_numPids (w : CellWrites) (xs : List (Addr × MemCell)) (σ : DistState) (a : Agent) :
    ((xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ).view a).numPids = (σ.view a).numPids := by
  induction xs generalizing σ with
  | nil => rfl
  | cons pv rest ih =>
    rw [List.foldl_cons, ih (w.put σ pv.1 pv.2)]
    exact numPids_of_sameLocal (w.local_frame σ pv.1 pv.2 a)

theorem bumpMem_numPids (w : CellWrites) (σ : DistState) (b : Bump) (old : Nat) (a : Agent) :
    ((bumpMem w σ b old).view a).numPids = (σ.view a).numPids := by
  unfold bumpMem
  cases b.counter with
  | word p => exact numPids_of_sameLocal (w.local_frame σ p _ a)
  | _ => rfl

theorem deliverMemory_numPids (w : CellWrites) (s : Machine) (o : Outstanding) (b : Bump)
    (old : Nat) (a : Agent) :
    ((deliverMemory w s o b old).view a).numPids = (s.mem.view a).numPids := by
  unfold deliverMemory
  rw [bumpMem_numPids, foldl_put_numPids]

theorem bumpMem_cell_word_same (w : CellWrites) (σ : DistState) (p : Addr) (op : SignalOp)
    (amt : Nat) (m : Mode) (old : Nat) :
    (bumpMem w σ ⟨.word p, op, amt, m⟩ old).cell p = .of .nat (op.apply old amt) := by
  simp [bumpMem, w.read_same]

theorem bumpMem_cell_other (w : CellWrites) (σ : DistState) (b : Bump) (old : Nat) (q : Addr)
    (hne : b.counter ≠ .word q) :
    (bumpMem w σ b old).cell q = σ.cell q := by
  unfold bumpMem
  cases hc : b.counter with
  | word p =>
    have hpq : q ≠ p := fun h => hne (by rw [hc, h])
    exact w.read_other σ p q _ hpq
  | _ => rfl

theorem foldl_put_cell_other (w : CellWrites) (xs : List (Addr × MemCell)) (σ : DistState) (q : Addr)
    (hnot : ∀ pv ∈ xs, pv.1 ≠ q) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ).cell q = σ.cell q := by
  induction xs generalizing σ with
  | nil => rfl
  | cons pv rest ih =>
    rw [List.foldl_cons, ih (w.put σ pv.1 pv.2) (fun x hx => hnot x (List.mem_cons_of_mem _ hx))]
    exact w.read_other σ pv.1 q pv.2 (Ne.symm (hnot pv (List.mem_cons_self ..)))

theorem foldl_put_cell_mem_nodup (w : CellWrites) (dst : List Addr) (vals : List MemCell)
    (σ : DistState) (hlen : dst.length = vals.length) (hnd : dst.Nodup)
    (k : Nat) (hk : k < dst.length) :
    ((dst.zip vals).foldl (fun acc pv => w.put acc pv.1 pv.2) σ).cell dst[k] =
      vals[k]'(by omega) := by
  induction dst generalizing vals σ k with
  | nil => simp at hk
  | cons p ps ih =>
    cases vals with
    | nil => simp at hlen
    | cons v vs =>
      simp only [List.zip_cons_cons, List.foldl_cons]
      simp only [List.nodup_cons] at hnd
      cases k with
      | zero =>
        simp only [List.getElem_cons_zero]
        rw [foldl_put_cell_other w (ps.zip vs) _ p]
        · exact w.read_same σ p v
        · intro pv hpv heq
          exact hnd.1 (heq ▸ (List.of_mem_zip hpv).1)
      | succ k' =>
        simp only [List.getElem_cons_succ]
        exact ih vs (w.put σ p v) (by simpa using hlen) hnd.2 k' (by simpa using hk)

theorem srcBuildMetaState_numPids (r : Fin 4) (σ : DistState) (a : Agent) :
    ((srcBuildMetaState r σ).view a).numPids = (σ.view a).numPids := by
  unfold srcBuildMetaState
  by_cases ha : a = metaCta r
  · subst ha
    rw [DistState.setView_eq_setSubView, DistState.view_eq_subView,
        DistState.subView_setSubView σ (c := ⟨r.val, [0]⟩) rfl]; rfl
  · exact numPids_of_sameLocal (DistState.sameLocal_setView_ne σ ha _)

theorem srcComputeOutMetaState_numPids (r : Fin 4) (σ : DistState) (a : Agent) :
    ((srcComputeOutMetaState r σ).view a).numPids = (σ.view a).numPids := by
  unfold srcComputeOutMetaState
  by_cases ha : a = metaCta r
  · subst ha
    rw [DistState.setView_eq_setSubView, DistState.view_eq_subView,
        DistState.subView_setSubView σ (c := ⟨r.val, [0]⟩) rfl]; rfl
  · exact numPids_of_sameLocal (DistState.sameLocal_setView_ne σ ha _)

theorem srcLocalCopyState_numPids (p : Params) (d : Fin 4) (lr : Fin 2) (σ : DistState) (a : Agent) :
    ((srcLocalCopyState p d lr σ).view a).numPids = (σ.view a).numPids := by
  unfold srcLocalCopyState
  by_cases ha : a = copyCtaOf d lr
  · subst ha
    fin_cases lr <;>
      (rw [DistState.setView_eq_setSubView, DistState.view_eq_subView,
          DistState.subView_setSubView σ (c := ⟨d.val, _⟩) rfl]; rfl)
  · exact numPids_of_sameLocal (DistState.sameLocal_setView_ne σ ha _)

/-! ## 5. Exact Transfer & Segment Disjointness Lemmas -/

theorem srcMetaTransfer_dst_nodup (mode : SourceLaunchMode) (s d : Fin 4) (k : Fin 2) :
    ((SrcTxTag.metaTx s d k).transfer mode p).dst.Nodup := by
  unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer] <;> split_ifs <;> simp

theorem srcHop1DataTransfer_dst_nodup {p : Params} {sm sb dm : Nat}
    (host : D3HostLaunch2x2 p sm sb dm) (s d : Fin 4) :
    (srcHop1DataTransfer p s d).dst.Nodup := by
  unfold srcHop1DataTransfer
  simp only [List.nodup_map_iff_inj_on List.nodup_range]
  intro k₁ hk₁ k₂ hk₂ heq
  simp only [List.mem_range] at hk₁ hk₂
  have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hk₁)
  exact (srcTransferCell_inj p host.fitsRelay hH hk₁ hk₂ heq).2.2

theorem srcHop2FwdTransfer_dst_nodup {p : Params} {sm sb dm : Nat}
    (host : D3HostLaunch2x2 p sm sb dm) (rl : Fin 4) (sn idx : Fin 2) :
    (srcHop2FwdTransfer p rl sn idx).dst.Nodup := by
  unfold srcHop2FwdTransfer
  simp only [List.nodup_map_iff_inj_on List.nodup_range]
  intro k₁ hk₁ k₂ hk₂ heq
  simp only [List.mem_range] at hk₁ hk₂
  have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hk₁)
  exact (srcFwdBufCell_inj p host.fitsRelay hH hk₁ hk₂ heq).2.2

theorem srcTxTag_dst_nodup {p : Params} {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    (mode : SourceLaunchMode) (t : SrcTxTag) :
    (t.transfer mode p).dst.Nodup := by
  cases t with
  | metaTx s d k => exact srcMetaTransfer_dst_nodup mode s d k
  | hop1Data s d => exact srcHop1DataTransfer_dst_nodup host s d
  | hop1Split s tn idx => simp [SrcTxTag.transfer, srcHop1SplitDescTransfer]
  | hop1Off s tn idx => simp [SrcTxTag.transfer, srcHop1OffDescTransfer]
  | hop2Fwd rl sn idx => exact srcHop2FwdTransfer_dst_nodup host rl sn idx

/-- Distinct transfer tags have strictly disjoint `dst` cell lists under `D3HostLaunch2x2`. -/
theorem srcTxTag_dst_disjoint {p : Params} {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    (mode : SourceLaunchMode) {t₁ t₂ : SrcTxTag} (hne : t₁ ≠ t₂) {q : Addr}
    (h1 : q ∈ (t₁.transfer mode p).dst) (h2 : q ∈ (t₂.transfer mode p).dst) : False := by
  have hreg_meta : ∀ s d k, q ∈ ((SrcTxTag.metaTx s d k).transfer mode p).dst →
      q = (if k = 0 then srcRecvSplitsCell d s else srcRecvOffCell d s) ∧ q.region = "recv_splits_offsets" := by
    intro s d k hq
    unfold SrcTxTag.transfer at hq
    split_ifs at hq <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hq <;>
      (try split_ifs at hq) <;> simp only [List.mem_singleton] at hq
    all_goals exact ⟨by simp_all, by rw [hq]; rfl⟩
  have hreg_h1d : ∀ s d, q ∈ (srcHop1DataTransfer p s d).dst →
      (∃ k < p.count s d * p.H, q = srcTransferCell p s d k) ∧ q.region = "transfer_buffer" := by
    intro s d hq
    simp only [srcHop1DataTransfer, List.mem_map, List.mem_range] at hq
    obtain ⟨k, hk, rfl⟩ := hq
    exact ⟨⟨k, hk, rfl⟩, rfl⟩
  have hreg_h1s : ∀ s tn idx, q ∈ (srcHop1SplitDescTransfer s tn idx).dst →
      q = srcRelaySplitsCell (relayOf s tn) (nodeOf s) idx ∧ q.region = "relay_splits" := by
    intro s tn idx hq; simp only [srcHop1SplitDescTransfer, List.mem_singleton] at hq
    exact ⟨hq, by rw [hq]; rfl⟩
  have hreg_h1o : ∀ s tn idx, q ∈ (srcHop1OffDescTransfer s tn idx).dst →
      q = srcRelayOffCell (relayOf s tn) (nodeOf s) idx ∧ q.region = "relay_splits" := by
    intro s tn idx hq; simp only [srcHop1OffDescTransfer, List.mem_singleton] at hq
    exact ⟨hq, by rw [hq]; rfl⟩
  have hreg_h2 : ∀ rl sn idx, q ∈ (srcHop2FwdTransfer p rl sn idx).dst →
      (∃ k < p.count (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) * p.H,
        q = srcFwdBufCell p (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) k) ∧
      q.region = "transfer_buffer" := by
    intro rl sn idx hq
    simp only [srcHop2FwdTransfer, List.mem_map, List.mem_range] at hq
    obtain ⟨k, hk, rfl⟩ := hq
    exact ⟨⟨k, hk, rfl⟩, rfl⟩
  cases t₁ with
  | metaTx s₁ d₁ k₁ =>
    obtain ⟨hq1, hr1⟩ := hreg_meta s₁ d₁ k₁ h1
    cases t₂ with
    | metaTx s₂ d₂ k₂ =>
      obtain ⟨hq2, _⟩ := hreg_meta s₂ d₂ k₂ h2
      rw [hq1] at hq2
      fin_cases k₁ <;> fin_cases k₂ <;> simp [srcRecvSplitsCell, srcRecvOffCell] at hq2
      · obtain ⟨hd, hs⟩ := hq2; exact hne (by rw [Fin.ext hs, Fin.ext hd])
      · omega
      · omega
      · obtain ⟨hd, hs⟩ := hq2; exact hne (by rw [Fin.ext hs, Fin.ext hd])
    | hop1Data s₂ d₂ => have := (hreg_h1d s₂ d₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Split s₂ tn₂ idx₂ => have := (hreg_h1s s₂ tn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Off s₂ tn₂ idx₂ => have := (hreg_h1o s₂ tn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop2Fwd rl₂ sn₂ idx₂ => have := (hreg_h2 rl₂ sn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
  | hop1Data s₁ d₁ =>
    obtain ⟨⟨k₁, hk₁, rfl⟩, hr1⟩ := hreg_h1d s₁ d₁ h1
    cases t₂ with
    | metaTx s₂ d₂ k₂ => have := (hreg_meta s₂ d₂ k₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Data s₂ d₂ =>
      obtain ⟨⟨k₂, hk₂, heq⟩, _⟩ := hreg_h1d s₂ d₂ h2
      have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hk₁)
      obtain ⟨rfl, rfl, _⟩ := srcTransferCell_inj p host.fitsRelay hH hk₁ hk₂ heq
      exact hne rfl
    | hop1Split s₂ tn₂ idx₂ => have := (hreg_h1s s₂ tn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Off s₂ tn₂ idx₂ => have := (hreg_h1o s₂ tn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop2Fwd rl₂ sn₂ idx₂ =>
      obtain ⟨⟨k₂, hk₂, heq⟩, _⟩ := hreg_h2 rl₂ sn₂ idx₂ h2
      exact srcTransferCell_ne_srcFwdBufCell p host s₁ d₁ _ _ hk₁ hk₂ heq
  | hop1Split s₁ tn₁ idx₁ =>
    obtain ⟨hq1, hr1⟩ := hreg_h1s s₁ tn₁ idx₁ h1
    cases t₂ with
    | metaTx s₂ d₂ k₂ => have := (hreg_meta s₂ d₂ k₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Data s₂ d₂ => have := (hreg_h1d s₂ d₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Split s₂ tn₂ idx₂ =>
      obtain ⟨hq2, _⟩ := hreg_h1s s₂ tn₂ idx₂ h2
      rw [hq1] at hq2
      simp only [srcRelaySplitsCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at hq2
      obtain ⟨hr, hoff⟩ := hq2
      have hsn : nodeOf s₁ = nodeOf s₂ := Fin.ext (by omega)
      have hidx : idx₁ = idx₂ := Fin.ext (by omega)
      obtain ⟨rfl, rfl, rfl⟩ := relay_inj (Fin.ext hr) hsn hidx
      exact hne rfl
    | hop1Off s₂ tn₂ idx₂ =>
      obtain ⟨hq2, _⟩ := hreg_h1o s₂ tn₂ idx₂ h2
      rw [hq1] at hq2
      simp only [srcRelaySplitsCell, srcRelayOffCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at hq2
      omega
    | hop2Fwd rl₂ sn₂ idx₂ => have := (hreg_h2 rl₂ sn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
  | hop1Off s₁ tn₁ idx₁ =>
    obtain ⟨hq1, hr1⟩ := hreg_h1o s₁ tn₁ idx₁ h1
    cases t₂ with
    | metaTx s₂ d₂ k₂ => have := (hreg_meta s₂ d₂ k₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Data s₂ d₂ => have := (hreg_h1d s₂ d₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Split s₂ tn₂ idx₂ =>
      obtain ⟨hq2, _⟩ := hreg_h1s s₂ tn₂ idx₂ h2
      rw [hq1] at hq2
      simp only [srcRelaySplitsCell, srcRelayOffCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at hq2
      omega
    | hop1Off s₂ tn₂ idx₂ =>
      obtain ⟨hq2, _⟩ := hreg_h1o s₂ tn₂ idx₂ h2
      rw [hq1] at hq2
      simp only [srcRelayOffCell, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at hq2
      obtain ⟨hr, hoff⟩ := hq2
      have hsn : nodeOf s₁ = nodeOf s₂ := Fin.ext (by omega)
      have hidx : idx₁ = idx₂ := Fin.ext (by omega)
      obtain ⟨rfl, rfl, rfl⟩ := relay_inj (Fin.ext hr) hsn hidx
      exact hne rfl
    | hop2Fwd rl₂ sn₂ idx₂ => have := (hreg_h2 rl₂ sn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
  | hop2Fwd rl₁ sn₁ idx₁ =>
    obtain ⟨⟨k₁, hk₁, rfl⟩, hr1⟩ := hreg_h2 rl₁ sn₁ idx₁ h1
    cases t₂ with
    | metaTx s₂ d₂ k₂ => have := (hreg_meta s₂ d₂ k₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Data s₂ d₂ =>
      obtain ⟨⟨k₂, hk₂, heq⟩, _⟩ := hreg_h1d s₂ d₂ h2
      exact srcTransferCell_ne_srcFwdBufCell p host s₂ d₂ _ _ hk₂ hk₁ heq.symm
    | hop1Split s₂ tn₂ idx₂ => have := (hreg_h1s s₂ tn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop1Off s₂ tn₂ idx₂ => have := (hreg_h1o s₂ tn₂ idx₂ h2).2; rw [hr1] at this; exact absurd this (by decide)
    | hop2Fwd rl₂ sn₂ idx₂ =>
      obtain ⟨⟨k₂, hk₂, heq⟩, _⟩ := hreg_h2 rl₂ sn₂ idx₂ h2
      have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hk₁)
      obtain ⟨hs, hd, _⟩ := srcFwdBufCell_inj p host.fitsRelay hH hk₁ hk₂ heq
      have hsn : sn₁ = sn₂ := by have := congrArg nodeOf hs; simpa [nodeOf_rankOf] using this
      have hlr : localRankOf rl₁ = localRankOf rl₂ := by have := congrArg localRankOf hs; simpa [localRankOf_rankOf] using this
      have hnd : nodeOf rl₁ = nodeOf rl₂ := by have := congrArg nodeOf hd; simpa [nodeOf_rankOf] using this
      have hidx : idx₁ = idx₂ := by have := congrArg localRankOf hd; simpa [localRankOf_rankOf] using this
      have hrl : rl₁ = rl₂ := by rw [← rankOf_nodeOf_localRankOf rl₁, hnd, hlr, rankOf_nodeOf_localRankOf]
      subst hsn; subst hidx; subst hrl; exact hne rfl

/-- Helper: every access of `Event.complete t` (with `t.nbi = true`) comes from `t.src`, `t.dst`, or `t.completion`. -/
private theorem complete_accesses_cases {t : Transfer} (hnbi : t.nbi = Bool.true)
    {k : AccessKind} {q : Addr} {m : Mode} (hmem : (k, q, m) ∈ (Event.complete t).accesses) :
    q ∈ t.src ∨ q ∈ t.dst ∨ ∃ b, t.completion = some b ∧ b.counter = .word q := by
  simp only [Event.accesses, hnbi, ↓reduceIte, List.mem_append, List.mem_map] at hmem
  rcases hmem with (⟨p, hp, heq⟩ | ⟨p, hp, heq⟩) | hb
  · cases heq; exact Or.inr (Or.inl hp)
  · cases heq; exact Or.inl hp
  · cases hc : t.completion with
    | none => simp [hc] at hb
    | some b =>
      simp only [hc, Option.map_some, Option.getD_some, Bump.accesses] at hb
      cases hbc : b.counter with
      | word p =>
        simp only [hbc, List.mem_singleton, Prod.mk.injEq] at hb
        exact Or.inr (Or.inr ⟨b, rfl, by rw [hbc, hb.2.1]⟩)
      | _ => simp [hbc] at hb

/-- Every transfer's completion is accessible and disjoint from its own `dst`. -/
theorem srcTxTag_complete_accessible (mode : SourceLaunchMode) (p : Params) (t : SrcTxTag) :
    (Event.complete (t.transfer mode p)).AccessibleBy srcSymm t.owner := by
  intro k q m hmem
  rcases complete_accesses_cases (t.transfer_nbi mode p) hmem with hq | hq | ⟨b, hb, hbc⟩
  · cases t with
    | metaTx s d kind =>
      unfold SrcTxTag.transfer at hq
      split_ifs at hq <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hq <;>
        (try split_ifs at hq) <;> simp only [List.mem_singleton] at hq <;> subst hq <;>
        simp [AccessibleAt, Accessible, srcSymm, srcInSplitsCell, srcPerNodeOffCell]
    | hop1Data s d =>
      simp only [SrcTxTag.transfer, srcHop1DataTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; simp [AccessibleAt, Accessible, srcSymm, Params.sendDataCell, inputCell]
    | hop1Split s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1SplitDescTransfer, List.mem_singleton] at hq; subst hq
      simp [AccessibleAt, Accessible, srcSymm, srcInSplitsCell]
    | hop1Off s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1OffDescTransfer, List.mem_singleton] at hq; subst hq
      simp [AccessibleAt, Accessible, srcSymm, srcPerNodeOffCell]
    | hop2Fwd rl sn idx =>
      simp only [SrcTxTag.transfer, srcHop2FwdTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; simp [AccessibleAt, Accessible, srcSymm, srcTransferCell]
  · cases t with
    | metaTx s d kind =>
      unfold SrcTxTag.transfer at hq
      split_ifs at hq <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hq <;>
        (try split_ifs at hq) <;> simp only [List.mem_singleton] at hq <;> subst hq <;>
        simp [AccessibleAt, Accessible, srcSymm, srcRecvSplitsCell, srcRecvOffCell]
    | hop1Data s d =>
      simp only [SrcTxTag.transfer, srcHop1DataTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; simp [AccessibleAt, Accessible, srcSymm, srcTransferCell]
    | hop1Split s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1SplitDescTransfer, List.mem_singleton] at hq; subst hq
      simp [AccessibleAt, Accessible, srcSymm, srcRelaySplitsCell]
    | hop1Off s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1OffDescTransfer, List.mem_singleton] at hq; subst hq
      simp [AccessibleAt, Accessible, srcSymm, srcRelayOffCell]
    | hop2Fwd rl sn idx =>
      simp only [SrcTxTag.transfer, srcHop2FwdTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; simp [AccessibleAt, Accessible, srcSymm, srcFwdBufCell]
  · cases t with
    | metaTx s d kind =>
      unfold SrcTxTag.transfer at hb
      split_ifs at hb <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hb <;>
        (try split_ifs at hb) <;>
        (cases hb; cases hbc;
         simp [AccessibleAt, Accessible, srcSymm, srcMetaSigCell, srcSplitMetaSigCell, srcSigPadCell])
    | hop1Data s d => cases hb; cases hbc
    | hop1Split s tn idx => cases hb; cases hbc
    | hop1Off s tn idx => cases hb; cases hbc
    | hop2Fwd rl sn idx => cases hb; cases hbc

theorem srcTxTag_disjointSignal (mode : SourceLaunchMode) (p : Params) (t : SrcTxTag)
    {b : Bump} (hb : (t.transfer mode p).completion = some b) {q : Addr} (hq : b.counter = .word q) :
    q ∉ (t.transfer mode p).dst := by
  cases t with
  | metaTx s d kind =>
    unfold SrcTxTag.transfer at hb ⊢
    split_ifs at hb ⊢ <;> simp [srcSplitMetaTransfer, srcMetaTransfer] at hb ⊢ <;>
      split_ifs at hb ⊢ <;>
      (cases hb; cases hq; intro hm; simp [srcMetaSigCell, srcSplitMetaSigCell, srcSigPadCell,
        srcRecvSplitsCell, srcRecvOffCell] at hm)
  | hop1Data s d => cases hb; cases hq
  | hop1Split s tn idx => cases hb; cases hq
  | hop1Off s tn idx => cases hb; cases hq
  | hop2Fwd rl sn idx => cases hb; cases hq

theorem srcTxTag_complete_global (mode : SourceLaunchMode) (p : Params) (t : SrcTxTag)
    {k : AccessKind} {q : Addr} {m : Mode}
    (hmem : (k, q, m) ∈ (Event.complete (t.transfer mode p)).accesses) :
    ∃ r, q.space = .global r := by
  rcases complete_accesses_cases (t.transfer_nbi mode p) hmem with hq | hq | ⟨b, hb, hbc⟩
  · cases t with
    | metaTx s d kind =>
      unfold SrcTxTag.transfer at hq
      split_ifs at hq <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hq <;>
        (try split_ifs at hq) <;> simp only [List.mem_singleton] at hq <;> subst hq <;> exact ⟨_, rfl⟩
    | hop1Data s d =>
      simp only [SrcTxTag.transfer, srcHop1DataTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; exact ⟨_, rfl⟩
    | hop1Split s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1SplitDescTransfer, List.mem_singleton] at hq; subst hq; exact ⟨_, rfl⟩
    | hop1Off s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1OffDescTransfer, List.mem_singleton] at hq; subst hq; exact ⟨_, rfl⟩
    | hop2Fwd rl sn idx =>
      simp only [SrcTxTag.transfer, srcHop2FwdTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; exact ⟨_, rfl⟩
  · cases t with
    | metaTx s d kind =>
      unfold SrcTxTag.transfer at hq
      split_ifs at hq <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hq <;>
        (try split_ifs at hq) <;> simp only [List.mem_singleton] at hq <;> subst hq <;> exact ⟨_, rfl⟩
    | hop1Data s d =>
      simp only [SrcTxTag.transfer, srcHop1DataTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; exact ⟨_, rfl⟩
    | hop1Split s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1SplitDescTransfer, List.mem_singleton] at hq; subst hq; exact ⟨_, rfl⟩
    | hop1Off s tn idx =>
      simp only [SrcTxTag.transfer, srcHop1OffDescTransfer, List.mem_singleton] at hq; subst hq; exact ⟨_, rfl⟩
    | hop2Fwd rl sn idx =>
      simp only [SrcTxTag.transfer, srcHop2FwdTransfer, List.mem_map, List.mem_range] at hq
      obtain ⟨_, _, rfl⟩ := hq; exact ⟨_, rfl⟩
  · cases t with
    | metaTx s d kind =>
      unfold SrcTxTag.transfer at hb
      split_ifs at hb <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hb <;>
        (try split_ifs at hb) <;> (cases hb; cases hbc; exact ⟨_, rfl⟩)
    | hop1Data s d => cases hb; cases hbc
    | hop1Split s tn idx => cases hb; cases hbc
    | hop1Off s tn idx => cases hb; cases hbc
    | hop2Fwd rl sn idx => cases hb; cases hbc

/-- Every cell in any transfer's `dst` is in `SrcWrittenCell`. -/
theorem srcTxTag_dst_written {mode : SourceLaunchMode} (p : Params) (t : SrcTxTag) {q : Addr}
    (hq : q ∈ (t.transfer mode p).dst) : SrcWrittenCell mode p q := by
  cases t with
  | metaTx s d kind =>
    unfold SrcTxTag.transfer at hq
    split_ifs at hq <;> simp only [srcSplitMetaTransfer, srcMetaTransfer] at hq <;>
      (try split_ifs at hq) <;> simp only [List.mem_singleton] at hq <;> subst hq
    · exact Or.inl ⟨d, s, Or.inr (Or.inr (Or.inl rfl))⟩
    · exact Or.inl ⟨d, s, Or.inr (Or.inr (Or.inr (Or.inl rfl)))⟩
    · exact Or.inl ⟨d, s, Or.inr (Or.inr (Or.inl rfl))⟩
    · exact Or.inl ⟨d, s, Or.inr (Or.inr (Or.inr (Or.inl rfl)))⟩
  | hop1Data s d =>
    simp [SrcTxTag.transfer, srcHop1DataTransfer] at hq
    rcases hq with ⟨k, hk, rfl⟩
    exact Or.inr (Or.inr (Or.inr ⟨s, d, k, hk, Or.inl rfl⟩))
  | hop1Split s tn idx =>
    simp [SrcTxTag.transfer, srcHop1SplitDescTransfer] at hq; subst hq
    exact Or.inr (Or.inl ⟨relayOf s tn, nodeOf s, idx, Or.inl rfl⟩)
  | hop1Off s tn idx =>
    simp [SrcTxTag.transfer, srcHop1OffDescTransfer] at hq; subst hq
    exact Or.inr (Or.inl ⟨relayOf s tn, nodeOf s, idx, Or.inr rfl⟩)
  | hop2Fwd rl sn idx =>
    simp [SrcTxTag.transfer, srcHop2FwdTransfer] at hq
    rcases hq with ⟨k, hk, rfl⟩
    exact Or.inr (Or.inr (Or.inr ⟨rankOf sn (localRankOf rl), rankOf (nodeOf rl) idx, k, hk, Or.inr (Or.inl rfl)⟩))

/-! ## 6. Ghost History Tag Matching & Counter Counting -/

/-- Exact correspondence between a ghost tag `tag : SrcHistTag` and an `Occurrence` at index `i`. -/
def tagMatchesOcc (mode : SourceLaunchMode) (p : Params) (tags : List SrcHistTag)
    (tag : SrcHistTag) (occ : Occurrence) : Prop :=
  match tag with
  | .metaSeg r n =>
    let seg := ((srcMetaExplicitPlan mode p r)[n]?.map (·.seg)).getD (srcNoopSeg (metaCta r))
    ∃ rds wrs, occ = .segment (metaCta r) rds wrs ∧
      (seg = srcNoopSeg (metaCta r) → rds = ∅ ∧ wrs = ∅) ∧
      (n = metaBuildIdx mode →
        ∀ σ, rds = (srcBuildMetaSeg r).reads σ ∧ wrs = (srcBuildMetaSeg r).writes σ) ∧
      (n = metaComputeOutIdx mode →
        ∀ σ, rds = (srcComputeOutMetaSeg r).reads σ ∧ wrs = (srcComputeOutMetaSeg r).writes σ) ∧
      (n = metaLocalCopyIdx mode →
        ∀ σ, rds = (srcLocalCopySeg p r 0).reads σ ∧ wrs = (srcLocalCopySeg p r 0).writes σ)
  | .metaFire r n =>
    ∃ st, (srcMetaExplicitPlan mode p r)[n]? = some st ∧ occ = .issued (metaCta r) st.emit
  | .pushSeg r n =>
    let seg := ((srcPushExplicitPlan mode p r)[n]?.map (·.seg)).getD (srcNoopSeg (pushCta r))
    ∃ rds wrs, occ = .segment (pushCta r) rds wrs ∧
      (seg = srcNoopSeg (pushCta r) → rds = ∅ ∧ wrs = ∅) ∧
      (n = pushLocalCopyIdx mode →
        ∀ σ, rds = (srcLocalCopySeg p r 1).reads σ ∧ wrs = (srcLocalCopySeg p r 1).writes σ)
  | .pushFire r n =>
    ∃ st, (srcPushExplicitPlan mode p r)[n]? = some st ∧ occ = .issued (pushCta r) st.emit
  | .deliv t =>
    ∃ start, tags[start]? = some (t.fireTag mode) ∧ occ = .delivered t.owner (t.transfer mode p) start

/-- Every active step's `reads` and `writes` are state-independent! -/
theorem srcBuildMetaSeg_reads_indep (r : Fin 4) (σ τ : DistState) :
    (srcBuildMetaSeg r).reads σ = (srcBuildMetaSeg r).reads τ := rfl
theorem srcBuildMetaSeg_writes_indep (r : Fin 4) (σ τ : DistState) :
    (srcBuildMetaSeg r).writes σ = (srcBuildMetaSeg r).writes τ := rfl
theorem srcComputeOutMetaSeg_reads_indep (r : Fin 4) (σ τ : DistState) :
    (srcComputeOutMetaSeg r).reads σ = (srcComputeOutMetaSeg r).reads τ := rfl
theorem srcComputeOutMetaSeg_writes_indep (r : Fin 4) (σ τ : DistState) :
    (srcComputeOutMetaSeg r).writes σ = (srcComputeOutMetaSeg r).writes τ := rfl
theorem srcLocalCopySeg_reads_indep (p : Params) (d : Fin 4) (lr : Fin 2) (σ τ : DistState) :
    (srcLocalCopySeg p d lr).reads σ = (srcLocalCopySeg p d lr).reads τ := rfl
theorem srcLocalCopySeg_writes_indep (p : Params) (d : Fin 4) (lr : Fin 2) (σ τ : DistState) :
    (srcLocalCopySeg p d lr).writes σ = (srcLocalCopySeg p d lr).writes τ := rfl

theorem tagMatchesOcc_append {mode p tags tag occ extra}
    (h : tagMatchesOcc mode p tags tag occ) :
    tagMatchesOcc mode p (tags ++ extra) tag occ := by
  cases tag with
  | deliv t =>
    rcases h with ⟨start, hs, hocc⟩
    have hlt := (List.getElem?_eq_some_iff.mp hs).1
    exact ⟨start, by rw [List.getElem?_append_left hlt]; exact hs, hocc⟩
  | _ => exact h

/-- Count of delivered metadata transfers to destination rank `d` in `tags`. -/
def delivMetaCount (tags : List SrcHistTag) (d : Fin 4) : Nat :=
  tags.countP fun t => match t with
    | .deliv (.metaTx _ d' _) => decide (d' = d)
    | _ => Bool.false

/-- Count of delivered Hop-1 transfers owned by `pushCta s` in `tags`. -/
def delivPushCount (tags : List SrcHistTag) (s : Fin 4) : Nat :=
  tags.countP fun t => match t with
    | .deliv (.hop1Data s' _) | .deliv (.hop1Split s' _ _) | .deliv (.hop1Off s' _ _) => decide (s' = s)
    | _ => Bool.false

/-- Count of delivered Hop-2 transfers owned by `metaCta rl` in `tags`. -/
def delivMetaHop2Count (tags : List SrcHistTag) (rl : Fin 4) : Nat :=
  tags.countP fun t => match t with
    | .deliv (.hop2Fwd rl' _ _) => decide (rl' = rl)
    | _ => Bool.false

theorem nodup_subset_length_le {α : Type} [DecidableEq α] {xs ys : List α}
    (hx : xs.Nodup) (hsub : ∀ a ∈ xs, a ∈ ys) :
    xs.length ≤ ys.length ∧ (xs.length = ys.length → ys.Nodup → ∀ y ∈ ys, y ∈ xs) := by
  induction xs generalizing ys with
  | nil =>
    refine ⟨Nat.zero_le _, fun hlen _ y hy => ?_⟩
    cases ys with
    | nil => simp at hy
    | cons _ _ => simp at hlen
  | cons a rest ih =>
    simp only [List.nodup_cons] at hx
    have ha : a ∈ ys := hsub a (List.mem_cons_self ..)
    have hsub' : ∀ b ∈ rest, b ∈ ys.erase a := fun b hb =>
      (List.mem_erase_of_ne (fun h => hx.1 (by subst h; exact hb))).mpr (hsub b (List.mem_cons_of_mem _ hb))
    have ⟨hle, heq⟩ := ih hx.2 hsub'
    have hpos : 0 < ys.length := List.length_pos_of_mem ha
    have hlen_er : (ys.erase a).length + 1 = ys.length := by
      have := List.length_erase_of_mem ha; omega
    refine ⟨by simp; omega, fun hlen hnd y hy => ?_⟩
    by_cases hya : y = a
    · subst hya; exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (heq (by simp at hlen; omega) (hnd.erase a) y
        ((List.mem_erase_of_ne hya).mpr hy))

/-- Generic pigeonhole on a nodup list: if a finite list `all` is `Nodup` and every element
matching `P` lies in `all`, then `tags.countP P ≤ all.length`, with equality iff `∀ x ∈ all, x ∈ tags`. -/
theorem countP_le_of_subset_nodup {α : Type} [DecidableEq α] {tags all : List α} {P : α → Bool}
    (ht : tags.Nodup) (hnd_all : all.Nodup)
    (hsub : ∀ x ∈ tags, P x = Bool.true → x ∈ all) :
    tags.countP P ≤ all.length ∧ (tags.countP P = all.length → ∀ x ∈ all, x ∈ tags) := by
  have hcp : tags.countP P = (tags.filter P).length := List.countP_eq_length_filter ..
  rw [hcp]
  have h1 : ∀ x ∈ tags.filter P, x ∈ all := fun x hx => by
    have ⟨hxm, hxp⟩ := List.mem_filter.mp hx
    exact hsub x hxm hxp
  have ⟨hle, heq⟩ := nodup_subset_length_le (ht.filter P) h1
  exact ⟨hle, fun hlen y hy => (List.mem_filter.mp (heq hlen hnd_all y hy)).1⟩

/-! ## 6.5. Program-Order Index, Step Classifiers, Counter & Pigeonhole Lemmas -/

/-- Monotone program-order position of a ghost tag (`none` for asynchronous deliveries). -/
def SrcHistTag.progOrd : SrcHistTag → Option (Agent × Nat)
  | .metaSeg r n => some (metaCta r, 2 * n)
  | .metaFire r n => some (metaCta r, 2 * n + 1)
  | .pushSeg r n => some (pushCta r, 2 * n)
  | .pushFire r n => some (pushCta r, 2 * n + 1)
  | .deliv _ => none

/-- Predicate identifying `peBar` arrival bumps in `tags`. -/
def isPeBarBump (mode : SourceLaunchMode) : SrcHistTag → Bool
  | .metaFire _ n => decide (n = metaPeBar1BumpIdx mode ∨ n = metaPeBar2BumpIdx mode)
  | _ => Bool.false

/-- Predicate identifying `gridBar r` arrival bumps in `tags`. -/
def isGridBarBump (mode : SourceLaunchMode) (r : Fin 4) : SrcHistTag → Bool
  | .metaFire r' n =>
      decide (r' = r ∧ (n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode))
  | .pushFire r' n =>
      decide (r' = r ∧ (n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode))
  | _ => Bool.false

theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
                  else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

theorem countP_append_singleton {α : Type} (xs : List α) (x : α) (P : α → Bool) :
    (xs ++ [x]).countP P = xs.countP P + if P x then 1 else 0 := by
  rw [List.countP_append, List.countP_singleton]

/-- Exact segment classification for `srcMetaExplicitPlan` in positive modes. -/
theorem metaExplicit_seg_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcMetaExplicitPlan mode p r)[n]? = some st) :
    (n = metaBuildIdx mode → st.seg = srcBuildMetaSeg r) ∧
    (n = metaComputeOutIdx mode → st.seg = srcComputeOutMetaSeg r) ∧
    (n = metaLocalCopyIdx mode → st.seg = srcLocalCopySeg p r 0) ∧
    (n ≠ metaBuildIdx mode → n ≠ metaComputeOutIdx mode → n ≠ metaLocalCopyIdx mode →
      st.seg = srcNoopSeg (metaCta r)) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcMetaExplicitPlan at hget
    simp only [eventsToSteps, splitMetaC8Steps, splitMetaExSteps, splitMetaWaitSteps,
      expectedC11FwdPutEvents, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;>
      simp [metaBuildIdx, metaComputeOutIdx, metaLocalCopyIdx, dC14, dC3, dC8]

/-- Exact segment classification for `srcPushExplicitPlan` in positive modes. -/
theorem pushExplicit_seg_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcPushExplicitPlan mode p r)[n]? = some st) :
    (n = pushLocalCopyIdx mode → st.seg = srcLocalCopySeg p r 1) ∧
    (n ≠ pushLocalCopyIdx mode → st.seg = srcNoopSeg (pushCta r)) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcPushExplicitPlan at hget
    simp only [eventsToSteps, splitMetaWaitSteps, expectedHop1PutEvents,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;>
      simp [pushLocalCopyIdx, dPush]

private theorem accessible_global_symm {a : Agent} {r : Rank} {reg : VeriTile.Triton.RegionName} {off : Nat}
    (hsym : srcSymm reg = Bool.true) :
    AccessibleAt srcSymm a ⟨.global r, reg, off⟩ := by
  exact ⟨trivial, Or.inr hsym⟩

private theorem accessible_global_own {a : Agent} {reg : VeriTile.Triton.RegionName} {off : Nat} :
    AccessibleAt srcSymm a ⟨.global a.rankOf, reg, off⟩ := by
  exact ⟨trivial, Or.inl rfl⟩

/-- Every emission in `srcMetaExplicitPlan` has `.noValue` data, actor within `metaCta r`,
and is `AccessibleBy srcSymm`. -/
theorem metaExplicit_emit_wellformed {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcMetaExplicitPlan mode p r)[n]? = some st) :
    st.emit.data = .noValue ∧ st.emit.actor.within (metaCta r) ∧
      st.emit.event.AccessibleBy srcSymm st.emit.actor := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcMetaExplicitPlan at hget
    simp only [eventsToSteps, splitMetaC8Steps, splitMetaExSteps, splitMetaWaitSteps,
      expectedC11FwdPutEvents, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;>
      refine ⟨rfl, by simp [Agent.within, Agent.cta?, metaCta, metaWarp], ?_⟩
    all_goals
      intro k q m hq
      first
      | (simp [Event.accesses, Bump.accesses, peBar, gridBar] at hq; done)
      | (simp [Event.accesses, Bump.accesses, srcMetaSigCell, srcRelaySigCell, srcFwdSigCell,
          srcSplitMetaSigCell, srcSigPadCell, srcRelaySplitsCell, srcRelayOffCell] at hq;
          rcases hq with ⟨_, rfl, _⟩; exact accessible_global_symm (by decide))
      | (simp [Event.accesses, srcHop2FwdTransfer, srcMetaTransfer, srcSplitMetaTransfer] at hq; done)

/-- Every emission in `srcPushExplicitPlan` has `.noValue` data, actor `pushCta r`,
and is `AccessibleBy srcSymm`. -/
theorem pushExplicit_emit_wellformed {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcPushExplicitPlan mode p r)[n]? = some st) :
    st.emit.data = .noValue ∧ st.emit.actor = pushCta r ∧
      st.emit.event.AccessibleBy srcSymm st.emit.actor := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcPushExplicitPlan at hget
    simp only [eventsToSteps, splitMetaWaitSteps, expectedHop1PutEvents,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;>
      refine ⟨rfl, rfl, ?_⟩
    all_goals
      intro k q m hq
      first
      | (simp [Event.accesses, Bump.accesses, gridBar] at hq; done)
      | (simp [Event.accesses, Bump.accesses, srcMetaSigCell, srcRelaySigCell, srcFwdSigCell,
          srcSplitMetaSigCell, srcSigPadCell] at hq;
          rcases hq with ⟨_, rfl, _⟩; exact accessible_global_symm (by decide))
      | (simp [Event.accesses, srcInSplitsCell, srcInOffCell, srcPerNodeOffCell] at hq;
          rcases hq with ⟨_, rfl, _⟩; exact accessible_global_own)
      | (simp [Event.accesses, srcHop1DataTransfer, srcHop1SplitDescTransfer,
          srcHop1OffDescTransfer] at hq; done)

/-- Exact classification of every `Event.bump` in `srcMetaExplicitPlan` (positive modes). -/
theorem metaExplicit_bump_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcMetaExplicitPlan mode p r)[n]? = some st) {b : Bump}
    (hb : st.emit.event = .bump b) :
    (n = 0 ∧ b = ⟨.word (srcMetaSigCell r), .set, 0, .shmem .release⟩) ∨
    (∃ sn : Fin 2, n = 1 + sn.val ∧ b = ⟨.word (srcRelaySigCell r sn), .set, 0, .shmem .release⟩) ∨
    (∃ lr : Fin 2, n = 3 + lr.val ∧ b = ⟨.word (srcFwdSigCell r lr), .set, 0, .shmem .release⟩) ∨
    (mode = .splitMeta ∧ ∃ s : Fin 4, ∃ k : Fin 2, n = 5 + 2 * s.val + k.val ∧
      b = ⟨.word (srcSplitMetaSigCell r s k), .set, 0, .shmem .release⟩) ∨
    ((n = metaPeBar1BumpIdx mode ∨ n = metaPeBar2BumpIdx mode) ∧
      b = ⟨peBar, .add, 1, .shmem .release⟩) ∨
    ((n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode) ∧
      b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
    (∃ lr : Fin 2, n = metaC11SigIdx mode lr ∧
      b = ⟨.word (srcFwdSigCell (rankOf (nodeOf r) lr) (localRankOf r)), .set, 1, .shmem .release⟩) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcMetaExplicitPlan at hget
    simp only [eventsToSteps, splitMetaC8Steps, splitMetaExSteps, splitMetaWaitSteps,
      expectedC11FwdPutEvents, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;> simp at hb
    all_goals
      subst hb
      first
      | exact Or.inl ⟨rfl, rfl⟩
      | exact Or.inr (Or.inl ⟨0, rfl, rfl⟩)
      | exact Or.inr (Or.inl ⟨1, rfl, rfl⟩)
      | exact Or.inr (Or.inr (Or.inl ⟨0, rfl, rfl⟩))
      | exact Or.inr (Or.inr (Or.inl ⟨1, rfl, rfl⟩))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 0, 0, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 0, 1, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 1, 0, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 1, 1, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 2, 0, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 2, 1, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 3, 0, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 3, 1, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inl rfl, rfl⟩))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr rfl, rfl⟩))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inl rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr (Or.inl rfl), rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr (Or.inr rfl), rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨0, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨1, rfl, rfl⟩)))))

/-- Exact classification of every `Event.bump` in `srcPushExplicitPlan` (positive modes). -/
theorem pushExplicit_bump_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcPushExplicitPlan mode p r)[n]? = some st) {b : Bump}
    (hb : st.emit.event = .bump b) :
    ((n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode) ∧
      b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
    (∃ tn : Fin 2, n = pushTailSigIdx tn ∧
      b = ⟨.word (srcRelaySigCell (relayOf r tn) (nodeOf r)), .add, 1, .shmem .release⟩) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcPushExplicitPlan at hget
    simp only [eventsToSteps, splitMetaWaitSteps, expectedHop1PutEvents,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;> simp at hb
    all_goals
      subst hb
      first
      | exact Or.inl ⟨Or.inl rfl, rfl⟩
      | exact Or.inl ⟨Or.inr (Or.inl rfl), rfl⟩
      | exact Or.inl ⟨Or.inr (Or.inr rfl), rfl⟩
      | exact Or.inr ⟨0, rfl, rfl⟩
      | exact Or.inr ⟨1, rfl, rfl⟩

/-- Exact classification of every `Event.wait` in `srcMetaExplicitPlan` (positive modes). -/
theorem metaExplicit_wait_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcMetaExplicitPlan mode p r)[n]? = some st) {c cmp val m}
    (hw : st.emit.event = .wait c cmp val m) :
    (c = .delivered (metaCta r) ∧ cmp = .ge ∧
      ((val = 0 ∧ n < metaBuildIdx mode + 2) ∨ (val = 4 ∧ metaC11QuietIdx mode ≤ n))) ∨
    (n = metaPeBar1WaitIdx mode ∧ c = peBar ∧ cmp = .ge ∧ val = 4) ∨
    (n = metaPeBar2WaitIdx mode ∧ c = peBar ∧ cmp = .ge ∧ val = 8) ∨
    (n = metaGr1WaitIdx mode ∧ c = gridBar r ∧ cmp = .ge ∧ val = 2) ∨
    (n = metaGr2WaitIdx mode ∧ c = gridBar r ∧ cmp = .ge ∧ val = 4) ∨
    (n = metaGr3WaitIdx mode ∧ c = gridBar r ∧ cmp = .ge ∧ val = 6) ∨
    (mode = .verbatim ∧ (n = metaC3VerIdx ∨ n = metaC14VerIdx) ∧
      c = .word (srcMetaSigCell r) ∧ cmp = .eq ∧ val = 8) ∨
    (mode = .splitMeta ∧ ∃ s : Fin 4, ∃ k : Fin 2,
      (n = metaC3SplitIdx s k ∨ n = metaC14SplitIdx s k) ∧
      c = .word (srcSplitMetaSigCell r s k) ∧ cmp = .ge ∧ val = 1) ∨
    (∃ sn : Fin 2, n = metaC4WaitIdx mode sn ∧
      c = .word (srcRelaySigCell r sn) ∧ cmp = .ge ∧ val = 1) ∨
    (∃ lr : Fin 2, n = metaC12WaitIdx mode lr ∧
      c = .word (srcFwdSigCell r lr) ∧ cmp = .eq ∧ val = 1) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcMetaExplicitPlan at hget
    simp only [eventsToSteps, splitMetaC8Steps, splitMetaExSteps, splitMetaWaitSteps,
      expectedC11FwdPutEvents, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;> simp at hw
    all_goals
      rcases hw with ⟨rfl, rfl, rfl, rfl⟩
      first
      | exact Or.inl ⟨rfl, rfl, Or.inl ⟨rfl, by simp [metaBuildIdx, dC8]⟩⟩
      | exact Or.inl ⟨rfl, rfl, Or.inr ⟨rfl, by simp [metaC11QuietIdx, dC3, dC8]⟩⟩
      | exact Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩)
      | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, Or.inl rfl, rfl, rfl, rfl⟩))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, Or.inr rfl, rfl, rfl, rfl⟩))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 0, 0, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 0, 1, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 1, 0, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 1, 1, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 2, 0, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 2, 1, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 3, 0, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 3, 1, Or.inl rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 0, 0, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 0, 1, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 1, 0, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 1, 1, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 2, 0, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 2, 1, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 3, 0, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, 3, 1, Or.inr rfl, rfl, rfl, rfl⟩)))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨0, rfl, rfl, rfl, rfl⟩))))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨1, rfl, rfl, rfl, rfl⟩))))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨0, rfl, rfl, rfl, rfl⟩))))))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨1, rfl, rfl, rfl, rfl⟩))))))))

/-- Exact classification of every `Event.wait` in `srcPushExplicitPlan` (positive modes). -/
theorem pushExplicit_wait_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcPushExplicitPlan mode p r)[n]? = some st) {c cmp val m}
    (hw : st.emit.event = .wait c cmp val m) :
    (c = .delivered (pushCta r) ∧ cmp = .ge ∧
      ((val = 0 ∧ n = 0) ∨ (val = 12 ∧ pushTailQuietIdx 0 ≤ n))) ∨
    (n = pushGr1WaitIdx ∧ c = gridBar r ∧ cmp = .ge ∧ val = 2) ∨
    (n = pushGr2WaitIdx ∧ c = gridBar r ∧ cmp = .ge ∧ val = 4) ∨
    (n = pushGr3WaitIdx mode ∧ c = gridBar r ∧ cmp = .ge ∧ val = 6) ∨
    (∃ lr : Fin 2, n = pushC12WaitIdx lr ∧
      c = .word (srcFwdSigCell r lr) ∧ cmp = .eq ∧ val = 1) ∨
    (mode = .verbatim ∧ n = pushC14VerIdx ∧
      c = .word (srcMetaSigCell r) ∧ cmp = .eq ∧ val = 8) ∨
    (mode = .splitMeta ∧ ∃ s : Fin 4, ∃ k : Fin 2, n = pushC14SplitIdx s k ∧
      c = .word (srcSplitMetaSigCell r s k) ∧ cmp = .ge ∧ val = 1) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcPushExplicitPlan at hget
    simp only [eventsToSteps, splitMetaWaitSteps, expectedHop1PutEvents,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;> simp at hw
    all_goals
      rcases hw with ⟨rfl, rfl, rfl, rfl⟩
      first
      | exact Or.inl ⟨rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
      | exact Or.inl ⟨rfl, rfl, Or.inr ⟨rfl, by simp [pushTailQuietIdx]⟩⟩
      | exact Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩)
      | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))
      | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩)))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨0, rfl, rfl, rfl, rfl⟩))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨1, rfl, rfl, rfl, rfl⟩))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 0, 0, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 0, 1, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 1, 0, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 1, 1, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 2, 0, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 2, 1, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 3, 0, rfl, rfl, rfl, rfl⟩)))))
      | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 3, 1, rfl, rfl, rfl, rfl⟩)))))

/-- Exact classification of every `Event.access` in `srcMetaExplicitPlan` (positive modes):
ONLY C11 loads of `relay_splits` and `relay_off` (no stores or updates!). -/
theorem metaExplicit_access_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcMetaExplicitPlan mode p r)[n]? = some st) {k q m}
    (ha : st.emit.event = .access k q m) :
    k = .load ∧ m = .atomic .gpu .relaxed ∧
    ∃ sn idx : Fin 2,
      (n = metaC11LoadSplitIdx mode sn idx ∧ q = srcRelaySplitsCell r sn idx) ∨
      (n = metaC11LoadOffIdx mode sn idx ∧ q = srcRelayOffCell r sn idx) := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcMetaExplicitPlan at hget
    simp only [eventsToSteps, splitMetaC8Steps, splitMetaExSteps, splitMetaWaitSteps,
      expectedC11FwdPutEvents, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;> simp at ha
    all_goals
      rcases ha with ⟨rfl, rfl, rfl⟩
      refine ⟨rfl, rfl, ?_⟩
      first
      | exact ⟨0, 0, Or.inl ⟨rfl, rfl⟩⟩
      | exact ⟨0, 0, Or.inr ⟨rfl, rfl⟩⟩
      | exact ⟨0, 1, Or.inl ⟨rfl, rfl⟩⟩
      | exact ⟨0, 1, Or.inr ⟨rfl, rfl⟩⟩
      | exact ⟨1, 0, Or.inl ⟨rfl, rfl⟩⟩
      | exact ⟨1, 0, Or.inr ⟨rfl, rfl⟩⟩
      | exact ⟨1, 1, Or.inl ⟨rfl, rfl⟩⟩
      | exact ⟨1, 1, Or.inr ⟨rfl, rfl⟩⟩

/-- Exact classification of every `Event.access` in `srcPushExplicitPlan` (positive modes):
ONLY Hop-1 loads of `in_splits`, `in_off`, and `per_node_off` (no stores or updates!). -/
theorem pushExplicit_access_classify {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (p : Params) (r : Fin 4) {n : Nat} {st : SrcPlanStep}
    (hget : (srcPushExplicitPlan mode p r)[n]? = some st) {k q m}
    (ha : st.emit.event = .access k q m) :
    k = .load ∧ m = .atomic .gpu .relaxed ∧ pushGr1WaitIdx < n ∧
    ∃ d : Fin 4, q = srcInSplitsCell r d ∨ q = srcInOffCell r d ∨ q = srcPerNodeOffCell r d := by
  cases mode <;> simp [isPosMode] at hpos
  all_goals
    unfold srcPushExplicitPlan at hget
    simp only [eventsToSteps, splitMetaWaitSteps, expectedHop1PutEvents,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      reduceCtorEq, ↓reduceIte] at hget
    have hlt := (List.getElem?_eq_some_iff.mp hget).1
    simp only [List.length_cons, List.length_nil] at hlt
    interval_cases n <;> simp at hget <;> subst hget <;> simp at ha
    all_goals
      rcases ha with ⟨rfl, rfl, rfl⟩
      refine ⟨rfl, rfl, by simp [pushGr1WaitIdx], ?_⟩
      first
      | exact ⟨_, Or.inl rfl⟩
      | exact ⟨_, Or.inr (Or.inl rfl)⟩
      | exact ⟨_, Or.inr (Or.inr rfl)⟩

/-- Exhaustive finite list of all 8 metadata delivery tags to destination `d`. -/
def allMetaDelivTags (d : Fin 4) : List SrcHistTag :=
  [ .deliv (.metaTx 0 d 0), .deliv (.metaTx 0 d 1),
    .deliv (.metaTx 1 d 0), .deliv (.metaTx 1 d 1),
    .deliv (.metaTx 2 d 0), .deliv (.metaTx 2 d 1),
    .deliv (.metaTx 3 d 0), .deliv (.metaTx 3 d 1) ]

theorem allMetaDelivTags_nodup (d : Fin 4) : (allMetaDelivTags d).Nodup := by
  fin_cases d <;> decide

theorem delivMetaCount_le_8 {tags : List SrcHistTag} (hnd : tags.Nodup) (d : Fin 4) :
    delivMetaCount tags d ≤ 8 ∧
    (delivMetaCount tags d = 8 → ∀ s : Fin 4, ∀ k : Fin 2, .deliv (.metaTx s d k) ∈ tags) := by
  have h := countP_le_of_subset_nodup (all := allMetaDelivTags d) hnd (allMetaDelivTags_nodup d)
    (P := fun t => match t with | .deliv (.metaTx _ d' _) => decide (d' = d) | _ => Bool.false)
    (by
      intro x _ hx
      cases x with
      | deliv t =>
        cases t with
        | metaTx s d' k =>
          simp only [decide_eq_true_eq] at hx; subst hx
          fin_cases s <;> fin_cases k <;> simp [allMetaDelivTags]
        | _ => simp at hx
      | _ => simp at hx)
  refine ⟨by simpa [delivMetaCount, allMetaDelivTags] using h.1, fun heq s k => ?_⟩
  exact h.2 (by simpa [delivMetaCount, allMetaDelivTags] using heq) _ (by fin_cases s <;> fin_cases k <;> simp [allMetaDelivTags])

/-- Exhaustive finite list of all 12 Hop-1 delivery tags owned by `pushCta s`. -/
def allPushDelivTags (s : Fin 4) : List SrcHistTag :=
  [ .deliv (.hop1Data s 0), .deliv (.hop1Data s 1), .deliv (.hop1Data s 2), .deliv (.hop1Data s 3),
    .deliv (.hop1Split s 0 0), .deliv (.hop1Split s 0 1), .deliv (.hop1Split s 1 0), .deliv (.hop1Split s 1 1),
    .deliv (.hop1Off s 0 0), .deliv (.hop1Off s 0 1), .deliv (.hop1Off s 1 0), .deliv (.hop1Off s 1 1) ]

theorem allPushDelivTags_nodup (s : Fin 4) : (allPushDelivTags s).Nodup := by
  fin_cases s <;> decide

theorem delivPushCount_le_12 {tags : List SrcHistTag} (hnd : tags.Nodup) (s : Fin 4) :
    delivPushCount tags s ≤ 12 ∧
    (delivPushCount tags s = 12 →
      (∀ d : Fin 4, .deliv (.hop1Data s d) ∈ tags) ∧
      (∀ tn idx : Fin 2, .deliv (.hop1Split s tn idx) ∈ tags ∧ .deliv (.hop1Off s tn idx) ∈ tags)) := by
  have h := countP_le_of_subset_nodup (all := allPushDelivTags s) hnd (allPushDelivTags_nodup s)
    (P := fun t => match t with
      | .deliv (.hop1Data s' _) | .deliv (.hop1Split s' _ _) | .deliv (.hop1Off s' _ _) => decide (s' = s)
      | _ => Bool.false)
    (by
      intro x _ hx
      cases x with
      | deliv t =>
        cases t with
        | hop1Data s' d =>
          simp only [decide_eq_true_eq] at hx; subst hx
          fin_cases d <;> simp [allPushDelivTags]
        | hop1Split s' tn idx =>
          simp only [decide_eq_true_eq] at hx; subst hx
          fin_cases tn <;> fin_cases idx <;> simp [allPushDelivTags]
        | hop1Off s' tn idx =>
          simp only [decide_eq_true_eq] at hx; subst hx
          fin_cases tn <;> fin_cases idx <;> simp [allPushDelivTags]
        | _ => simp at hx
      | _ => simp at hx)
  refine ⟨by simpa [delivPushCount, allPushDelivTags] using h.1, fun heq => ?_⟩
  have hall := h.2 (by simpa [delivPushCount, allPushDelivTags] using heq)
  refine ⟨fun d => hall _ (by fin_cases d <;> simp [allPushDelivTags]),
    fun tn idx => ⟨hall _ (by fin_cases tn <;> fin_cases idx <;> simp [allPushDelivTags]),
                   hall _ (by fin_cases tn <;> fin_cases idx <;> simp [allPushDelivTags])⟩⟩

/-- Exhaustive finite list of all 4 Hop-2 delivery tags owned by `metaCta rl`. -/
def allMetaHop2DelivTags (rl : Fin 4) : List SrcHistTag :=
  [ .deliv (.hop2Fwd rl 0 0), .deliv (.hop2Fwd rl 0 1),
    .deliv (.hop2Fwd rl 1 0), .deliv (.hop2Fwd rl 1 1) ]

theorem allMetaHop2DelivTags_nodup (rl : Fin 4) : (allMetaHop2DelivTags rl).Nodup := by
  fin_cases rl <;> decide

theorem delivMetaHop2Count_le_4 {tags : List SrcHistTag} (hnd : tags.Nodup) (rl : Fin 4) :
    delivMetaHop2Count tags rl ≤ 4 ∧
    (delivMetaHop2Count tags rl = 4 → ∀ sn idx : Fin 2, .deliv (.hop2Fwd rl sn idx) ∈ tags) := by
  have h := countP_le_of_subset_nodup (all := allMetaHop2DelivTags rl) hnd (allMetaHop2DelivTags_nodup rl)
    (P := fun t => match t with | .deliv (.hop2Fwd rl' _ _) => decide (rl' = rl) | _ => Bool.false)
    (by
      intro x _ hx
      cases x with
      | deliv t =>
        cases t with
        | hop2Fwd rl' sn idx =>
          simp only [decide_eq_true_eq] at hx; subst hx
          fin_cases sn <;> fin_cases idx <;> simp [allMetaHop2DelivTags]
        | _ => simp at hx
      | _ => simp at hx)
  refine ⟨by simpa [delivMetaHop2Count, allMetaHop2DelivTags] using h.1, fun heq sn idx => ?_⟩
  exact h.2 (by simpa [delivMetaHop2Count, allMetaHop2DelivTags] using heq) _
    (by fin_cases sn <;> fin_cases idx <;> simp [allMetaHop2DelivTags])

/-- Round-1 `peBar` pigeonhole: if no `metaPeBar2BumpIdx` is in `tags`, then
`tags.countP (isPeBarBump mode) ≥ 4` implies ALL 4 `metaPeBar1BumpIdx` are in `tags`. -/
theorem peBar1_pigeonhole {mode : SourceLaunchMode} {tags : List SrcHistTag} (hnd : tags.Nodup)
    (hno2 : ∀ r : Fin 4, .metaFire r (metaPeBar2BumpIdx mode) ∉ tags)
    (hge : 4 ≤ tags.countP (isPeBarBump mode)) :
    ∀ s : Fin 4, .metaFire s (metaPeBar1BumpIdx mode) ∈ tags := by
  let all : List SrcHistTag :=
    [ .metaFire 0 (metaPeBar1BumpIdx mode), .metaFire 1 (metaPeBar1BumpIdx mode),
      .metaFire 2 (metaPeBar1BumpIdx mode), .metaFire 3 (metaPeBar1BumpIdx mode) ]
  have hnd_all : all.Nodup := by simp [all]
  have h := countP_le_of_subset_nodup (all := all) hnd hnd_all (P := isPeBarBump mode) (by
    intro x hx hp
    cases x with
    | metaFire s n =>
      simp only [isPeBarBump, decide_eq_true_eq] at hp
      rcases hp with rfl | rfl
      · fin_cases s <;> simp [all]
      · exact absurd hx (hno2 s)
    | _ => simp [isPeBarBump] at hp)
  have heq : tags.countP (isPeBarBump mode) = 4 := by
    have hle : tags.countP (isPeBarBump mode) ≤ 4 := by simpa [all] using h.1
    omega
  intro s
  exact h.2 (by simpa [all] using heq) _ (by fin_cases s <;> simp [all])

/-- Round-1 `gridBar r` pigeonhole: if neither round-2 nor round-3 bumps of `gridBar r` are in
`tags`, then `tags.countP (isGridBarBump mode r) ≥ 2` implies BOTH round-1 bumps are in `tags`. -/
theorem gr1_pigeonhole {mode : SourceLaunchMode} {tags : List SrcHistTag} (hnd : tags.Nodup) (r : Fin 4)
    (hno2m : .metaFire r (metaGr2BumpIdx mode) ∉ tags)
    (hno3m : .metaFire r (metaGr3BumpIdx mode) ∉ tags)
    (hno2p : .pushFire r pushGr2BumpIdx ∉ tags)
    (hno3p : .pushFire r (pushGr3BumpIdx mode) ∉ tags)
    (hge : 2 ≤ tags.countP (isGridBarBump mode r)) :
    .metaFire r (metaGr1BumpIdx mode) ∈ tags ∧ .pushFire r pushGr1BumpIdx ∈ tags := by
  let all : List SrcHistTag := [.metaFire r (metaGr1BumpIdx mode), .pushFire r pushGr1BumpIdx]
  have hnd_all : all.Nodup := by simp [all]
  have h := countP_le_of_subset_nodup (all := all) hnd hnd_all (P := isGridBarBump mode r) (by
    intro x hx hp
    cases x with
    | metaFire r' n =>
      simp only [isGridBarBump, decide_eq_true_eq] at hp
      rcases hp with ⟨rfl, rfl | rfl | rfl⟩
      · simp [all]
      · exact absurd hx hno2m
      · exact absurd hx hno3m
    | pushFire r' n =>
      simp only [isGridBarBump, decide_eq_true_eq] at hp
      rcases hp with ⟨rfl, rfl | rfl | rfl⟩
      · simp [all]
      · exact absurd hx hno2p
      · exact absurd hx hno3p
    | _ => simp [isGridBarBump] at hp)
  have heq : tags.countP (isGridBarBump mode r) = 2 := by
    have hle : tags.countP (isGridBarBump mode r) ≤ 2 := by simpa [all] using h.1
    omega
  have hall := h.2 (by simpa [all] using heq)
  exact ⟨hall _ (by simp [all]), hall _ (by simp [all])⟩

/-- Round-2 `gridBar r` pigeonhole: if neither round-3 bump of `gridBar r` is in `tags`, then
`tags.countP (isGridBarBump mode r) ≥ 4` implies `metaGr2BumpIdx` is in `tags`. -/
theorem gr2_pigeonhole {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    {tags : List SrcHistTag} (hnd : tags.Nodup) (r : Fin 4)
    (hno3m : .metaFire r (metaGr3BumpIdx mode) ∉ tags)
    (hno3p : .pushFire r (pushGr3BumpIdx mode) ∉ tags)
    (hge : 4 ≤ tags.countP (isGridBarBump mode r)) :
    .metaFire r (metaGr2BumpIdx mode) ∈ tags := by
  let all : List SrcHistTag :=
    [ .metaFire r (metaGr1BumpIdx mode), .metaFire r (metaGr2BumpIdx mode),
      .pushFire r pushGr1BumpIdx, .pushFire r pushGr2BumpIdx ]
  have hnd_all : all.Nodup := by
    cases mode <;> simp [isPosMode] at hpos
    all_goals simp [all, metaGr1BumpIdx, metaGr2BumpIdx, pushGr1BumpIdx, pushGr2BumpIdx, dC3, dC8]
  have h := countP_le_of_subset_nodup (all := all) hnd hnd_all (P := isGridBarBump mode r) (by
    intro x hx hp
    cases x with
    | metaFire r' n =>
      simp only [isGridBarBump, decide_eq_true_eq] at hp
      rcases hp with ⟨rfl, rfl | rfl | rfl⟩
      · simp [all]
      · simp [all]
      · exact absurd hx hno3m
    | pushFire r' n =>
      simp only [isGridBarBump, decide_eq_true_eq] at hp
      rcases hp with ⟨rfl, rfl | rfl | rfl⟩
      · simp [all]
      · simp [all]
      · exact absurd hx hno3p
    | _ => simp [isGridBarBump] at hp)
  have heq : tags.countP (isGridBarBump mode r) = 4 := by
    have hle : tags.countP (isGridBarBump mode r) ≤ 4 := by simpa [all] using h.1
    omega
  exact h.2 (by simpa [all] using heq) _ (by simp [all])

/-! ## 7. Unified Execution Invariant (`SrcInv`) & Inductive Preservation (`srcInv_run`) -/

private theorem causal_append_of_ne {α : Type} {tags : List α} {x A B : α}
    (hcomp : B ∈ tags → A ∈ tags)
    (hcaus : ∀ i j : Nat, tags[i]? = some A → tags[j]? = some B → i < j)
    (hfresh : x ∉ tags) (hneqB : x ≠ B) :
    (B ∈ tags ++ [x] → A ∈ tags ++ [x]) ∧
    (∀ i j : Nat, (tags ++ [x])[i]? = some A → (tags ++ [x])[j]? = some B → i < j) := by
  constructor
  · intro hB
    have hB' : B ∈ tags := by
      simp only [List.mem_append, List.mem_singleton] at hB
      exact hB.resolve_right (fun h => hneqB h.symm)
    exact List.mem_append_left _ (hcomp hB')
  · intro i j hi hj
    have hj_lt : j < tags.length := by
      have hlt := (List.getElem?_eq_some_iff.mp hj).1
      simp only [List.length_append, List.length_singleton] at hlt
      by_contra hge
      have hjeq : j = tags.length := by omega
      subst hjeq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
      simp at hj
      exact hneqB hj
    rw [List.getElem?_append_left hj_lt] at hj
    have hB_in : B ∈ tags := List.mem_of_getElem? hj
    have hA_in : A ∈ tags := hcomp hB_in
    have hi_lt : i < tags.length := by
      have hlt := (List.getElem?_eq_some_iff.mp hi).1
      simp only [List.length_append, List.length_singleton] at hlt
      by_contra hge
      have hieq : i = tags.length := by omega
      subst hieq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hi
      simp at hi
      exact hfresh (hi ▸ hA_in)
    rw [List.getElem?_append_left hi_lt] at hi
    exact hcaus i j hi hj

private theorem causal_append_of_eq {α : Type} {tags : List α} {A B : α}
    (hA : A ∈ tags)
    (hcaus : ∀ i j : Nat, tags[i]? = some A → tags[j]? = some B → i < j)
    (hfresh : B ∉ tags) :
    (B ∈ tags ++ [B] → A ∈ tags ++ [B]) ∧
    (∀ i j : Nat, (tags ++ [B])[i]? = some A → (tags ++ [B])[j]? = some B → i < j) := by
  constructor
  · intro _; exact List.mem_append_left _ hA
  · intro i j hi hj
    have hi_lt : i < tags.length := by
      have hlt := (List.getElem?_eq_some_iff.mp hi).1
      simp only [List.length_append, List.length_singleton] at hlt
      by_contra hge
      have hieq : i = tags.length := by omega
      subst hieq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hi
      simp at hi
      exact hfresh (hi ▸ hA)
    have hj_eq : j = tags.length := by
      have hlt := (List.getElem?_eq_some_iff.mp hj).1
      simp only [List.length_append, List.length_singleton] at hlt
      by_contra hne
      have hj_lt : j < tags.length := by omega
      rw [List.getElem?_append_left hj_lt] at hj
      exact hfresh (List.mem_of_getElem? hj)
    omega

private theorem po_order_append_nonprog {tags : List SrcHistTag} {x : SrcHistTag}
    (hpo : ∀ (i j : Nat) (ti tj : SrcHistTag) (a : Agent) (k₁ k₂ : Nat),
      tags[i]? = some ti → tags[j]? = some tj →
      ti.progOrd = some (a, k₁) → tj.progOrd = some (a, k₂) → (i < j ↔ k₁ < k₂))
    (hx : x.progOrd = none) :
    ∀ (i j : Nat) (ti tj : SrcHistTag) (a : Agent) (k₁ k₂ : Nat),
      (tags ++ [x])[i]? = some ti → (tags ++ [x])[j]? = some tj →
      ti.progOrd = some (a, k₁) → tj.progOrd = some (a, k₂) → (i < j ↔ k₁ < k₂) := by
  intro i j ti tj a k₁ k₂ hi hj h1 h2
  have hi_lt : i < tags.length := by
    have hlt := (List.getElem?_eq_some_iff.mp hi).1
    simp only [List.length_append, List.length_singleton] at hlt
    by_contra hge
    have hieq : i = tags.length := by omega
    subst hieq
    rw [List.getElem?_append_right (Nat.le_refl _)] at hi
    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi
    subst hi; rw [hx] at h1; cases h1
  have hj_lt : j < tags.length := by
    have hlt := (List.getElem?_eq_some_iff.mp hj).1
    simp only [List.length_append, List.length_singleton] at hlt
    by_contra hge
    have hjeq : j = tags.length := by omega
    subst hjeq
    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
    subst hj; rw [hx] at h2; cases h2
  rw [List.getElem?_append_left hi_lt] at hi
  rw [List.getElem?_append_left hj_lt] at hj
  exact hpo i j ti tj a k₁ k₂ hi hj h1 h2

private theorem po_order_append_prog {tags : List SrcHistTag} {x : SrcHistTag} {a₀ : Agent} {k₀ : Nat}
    (hpo : ∀ (i j : Nat) (ti tj : SrcHistTag) (a : Agent) (k₁ k₂ : Nat),
      tags[i]? = some ti → tags[j]? = some tj →
      ti.progOrd = some (a, k₁) → tj.progOrd = some (a, k₂) → (i < j ↔ k₁ < k₂))
    (hx : x.progOrd = some (a₀, k₀))
    (hgt : ∀ t ∈ tags, ∀ k, t.progOrd = some (a₀, k) → k < k₀) :
    ∀ (i j : Nat) (ti tj : SrcHistTag) (a : Agent) (k₁ k₂ : Nat),
      (tags ++ [x])[i]? = some ti → (tags ++ [x])[j]? = some tj →
      ti.progOrd = some (a, k₁) → tj.progOrd = some (a, k₂) → (i < j ↔ k₁ < k₂) := by
  intro i j ti tj a k₁ k₂ hi hj h1 h2
  have hli := (List.getElem?_eq_some_iff.mp hi).1
  have hlj := (List.getElem?_eq_some_iff.mp hj).1
  simp only [List.length_append, List.length_singleton] at hli hlj
  by_cases hi_lt : i < tags.length
  · rw [List.getElem?_append_left hi_lt] at hi
    by_cases hj_lt : j < tags.length
    · rw [List.getElem?_append_left hj_lt] at hj
      exact hpo i j ti tj a k₁ k₂ hi hj h1 h2
    · have hjeq : j = tags.length := by omega
      subst hjeq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hj; simp at hj; subst hj
      rw [hx] at h2; cases h2
      have hk : k₁ < k₀ := hgt ti (List.mem_of_getElem? hi) k₁ h1
      exact ⟨fun _ => hk, fun _ => hi_lt⟩
  · have hieq : i = tags.length := by omega
    subst hieq
    rw [List.getElem?_append_right (Nat.le_refl _)] at hi; simp at hi; subst hi
    rw [hx] at h1; cases h1
    by_cases hj_lt : j < tags.length
    · rw [List.getElem?_append_left hj_lt] at hj
      have hk : k₂ < k₀ := hgt tj (List.mem_of_getElem? hj) k₂ h2
      exact ⟨fun hlt => by omega, fun hlt => by omega⟩
    · have hjeq : j = tags.length := by omega
      subst hjeq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hj; simp at hj; subst hj
      rw [hx] at h2; cases h2
      exact ⟨fun h => absurd h (Nat.lt_irrefl _), fun h => absurd h (Nat.lt_irrefl _)⟩

private theorem getElem?_append_cases' {α : Type} {xs : List α} {x : α} {i : Nat} {v : α}
    (h : (xs ++ [x])[i]? = some v) :
    (i < xs.length ∧ xs[i]? = some v) ∨ (i = xs.length ∧ v = x) := by
  have hlt := (List.getElem?_eq_some_iff.mp h).1
  simp only [List.length_append, List.length_singleton] at hlt
  by_cases hi : i < xs.length
  · rw [List.getElem?_append_left hi] at h; exact Or.inl ⟨hi, h⟩
  · have heq : i = xs.length := by omega
    subst heq
    rw [List.getElem?_append_right (Nat.le_refl _)] at h
    simp at h; exact Or.inr ⟨rfl, h.symm⟩

private theorem nodup_append_singleton {α : Type} {xs : List α} {x : α}
    (hnd : xs.Nodup) (hfresh : x ∉ xs) : (xs ++ [x]).Nodup := by
  rw [List.nodup_append]
  refine ⟨hnd, List.nodup_singleton x, fun a ha b hb hab => ?_⟩
  simp at hb; subst hb; subst hab; exact hfresh ha

/-- Unified inductive execution invariant for `sourceSliceLaunch mode reach p w`
(`mode ∈ {.verbatim, .splitMeta}`). -/
structure SrcInv (mode : SourceLaunchMode) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (init : DistState) (tags : List SrcHistTag) (cfg : Config Nat) : Prop where
  numPids_ok : ∀ r : Fin 4, (cfg.mem.view (metaCta r)).numPids 0 = 2
  tags_len : tags.length = cfg.history.length
  tags_nodup : tags.Nodup
  tags_match : ∀ (i : Nat) tag occ, tags[i]? = some tag → cfg.history[i]? = some occ →
    tagMatchesOcc mode p tags tag occ
  pc_inactive : ∀ a, agentRole a = none → cfg.pc a = none
  pc_meta : ∀ r : Fin 4,
    (∃ n ≤ metaLen mode, cfg.pc (metaCta r) = some (.ready n) ∧
      (∀ m, .metaSeg r m ∈ tags ↔ m < n) ∧
      (∀ m, .metaFire r m ∈ tags ↔ m < n)) ∨
    (∃ n < metaLen mode, ∃ st, (srcMetaExplicitPlan mode p r)[n]? = some st ∧
      cfg.pc (metaCta r) = some (.waiting st.emit [] (fun _ => n + 1)) ∧
      (∀ m, .metaSeg r m ∈ tags ↔ m ≤ n) ∧
      (∀ m, .metaFire r m ∈ tags ↔ m < n)) ∨
    (cfg.pc (metaCta r) = none ∧
      (∀ m, .metaSeg r m ∈ tags ↔ m ≤ metaLen mode) ∧
      (∀ m, .metaFire r m ∈ tags ↔ m < metaLen mode))
  pc_push : ∀ r : Fin 4,
    (∃ n ≤ pushLen mode, cfg.pc (pushCta r) = some (.ready n) ∧
      (∀ m, .pushSeg r m ∈ tags ↔ m < n) ∧
      (∀ m, .pushFire r m ∈ tags ↔ m < n)) ∨
    (∃ n < pushLen mode, ∃ st, (srcPushExplicitPlan mode p r)[n]? = some st ∧
      cfg.pc (pushCta r) = some (.waiting st.emit [] (fun _ => n + 1)) ∧
      (∀ m, .pushSeg r m ∈ tags ↔ m ≤ n) ∧
      (∀ m, .pushFire r m ∈ tags ↔ m < n)) ∨
    (cfg.pc (pushCta r) = none ∧
      (∀ m, .pushSeg r m ∈ tags ↔ m ≤ pushLen mode) ∧
      (∀ m, .pushFire r m ∈ tags ↔ m < pushLen mode))
  po_order : ∀ (i j : Nat) (ti tj : SrcHistTag) (a : Agent) (k₁ k₂ : Nat),
    tags[i]? = some ti → tags[j]? = some tj →
    ti.progOrd = some (a, k₁) → tj.progOrd = some (a, k₂) →
    (i < j ↔ k₁ < k₂)
  pending_ok : ∀ o ∈ cfg.pending, ∃ t : SrcTxTag,
    o.owner = t.owner ∧ o.transfer = t.transfer mode p ∧ o.values = none ∧
    tags[o.start]? = some (t.fireTag mode) ∧ .deliv t ∉ tags
  pending_nodup_start : (cfg.pending.map Outstanding.start).Nodup
  pending_balance : ∀ trf : Transfer,
    cfg.trace.countP (fun x => decide (x.2 = .complete trf)) +
      cfg.pending.countP (fun o => decide (o.transfer = trf)) =
    cfg.trace.countP (fun x => decide (x.2 = .initiate trf))
  fire_implies_pending_or_deliv : ∀ (t : SrcTxTag) (i : Nat),
    tags[i]? = some (t.fireTag mode) →
    (∃ o ∈ cfg.pending, o.start = i) ∨ .deliv t ∈ tags
  deliv_after_fire : ∀ (t : SrcTxTag) (i j : Nat),
    tags[i]? = some (t.fireTag mode) → tags[j]? = some (.deliv t) → i < j
  deliv_implies_fire : ∀ t : SrcTxTag, .deliv t ∈ tags → t.fireTag mode ∈ tags
  cnt_peBar : Counter.value (sourceSliceLaunch mode reach p w).initialCount cfg.trace peBar =
    tags.countP (isPeBarBump mode)
  cnt_gridBar : ∀ r : Fin 4,
    Counter.value (sourceSliceLaunch mode reach p w).initialCount cfg.trace (gridBar r) =
      tags.countP (isGridBarBump mode r)
  cnt_delivPush : ∀ r : Fin 4,
    Counter.value (sourceSliceLaunch mode reach p w).initialCount cfg.trace (.delivered (pushCta r)) =
      delivPushCount tags r
  cnt_delivMeta : ∀ r : Fin 4,
    Counter.value (sourceSliceLaunch mode reach p w).initialCount cfg.trace (.delivered (metaCta r)) =
      delivMetaHop2Count tags r
  peBar1_complete : ∀ r : Fin 4,
    .metaFire r (metaPeBar1WaitIdx mode) ∈ tags →
    ∀ s : Fin 4, .metaFire s (metaPeBar1BumpIdx mode) ∈ tags
  peBar1_causal : ∀ r s : Fin 4, ∀ i j : Nat,
    tags[i]? = some (.metaFire s (metaPeBar1BumpIdx mode)) →
    tags[j]? = some (.metaFire r (metaPeBar1WaitIdx mode)) → i < j
  gr1_complete_meta : ∀ r : Fin 4,
    .metaFire r (metaGr1WaitIdx mode) ∈ tags → .pushFire r pushGr1BumpIdx ∈ tags
  gr1_causal_meta : ∀ r : Fin 4, ∀ i j : Nat,
    tags[i]? = some (.pushFire r pushGr1BumpIdx) →
    tags[j]? = some (.metaFire r (metaGr1WaitIdx mode)) → i < j
  gr1_complete_push : ∀ r : Fin 4,
    .pushFire r pushGr1WaitIdx ∈ tags → .metaFire r (metaGr1BumpIdx mode) ∈ tags
  gr1_causal_push : ∀ r : Fin 4, ∀ i j : Nat,
    tags[i]? = some (.metaFire r (metaGr1BumpIdx mode)) →
    tags[j]? = some (.pushFire r pushGr1WaitIdx) → i < j
  c3_ver_complete : mode = .verbatim → ∀ d : Fin 4,
    .metaFire d metaC3VerIdx ∈ tags → ∀ s : Fin 4, ∀ k : Fin 2, .deliv (.metaTx s d k) ∈ tags
  c3_ver_causal : mode = .verbatim → ∀ d s : Fin 4, ∀ k : Fin 2, ∀ i j : Nat,
    tags[i]? = some (.deliv (.metaTx s d k)) →
    tags[j]? = some (.metaFire d metaC3VerIdx) → i < j
  c3_split_complete : mode = .splitMeta → ∀ d s : Fin 4, ∀ k : Fin 2,
    .metaFire d (metaC3SplitIdx s k) ∈ tags → .deliv (.metaTx s d k) ∈ tags
  c3_split_causal : mode = .splitMeta → ∀ d s : Fin 4, ∀ k : Fin 2, ∀ i j : Nat,
    tags[i]? = some (.deliv (.metaTx s d k)) →
    tags[j]? = some (.metaFire d (metaC3SplitIdx s k)) → i < j
  hop1_quiet_complete : ∀ s : Fin 4, ∀ tn : Fin 2,
    .pushFire s (pushTailQuietIdx tn) ∈ tags →
    (∀ d : Fin 4, .deliv (.hop1Data s d) ∈ tags) ∧
    (∀ tn' idx : Fin 2, .deliv (.hop1Split s tn' idx) ∈ tags ∧ .deliv (.hop1Off s tn' idx) ∈ tags)
  hop1_quiet_causal : ∀ s : Fin 4, ∀ tn : Fin 2, ∀ t : SrcTxTag, ∀ i j : Nat,
    t.owner = pushCta s →
    tags[i]? = some (.deliv t) →
    tags[j]? = some (.pushFire s (pushTailQuietIdx tn)) → i < j
  c4_complete : ∀ rl : Fin 4, ∀ sn : Fin 2,
    .metaFire rl (metaC4WaitIdx mode sn) ∈ tags →
    .pushFire (rankOf sn (localRankOf rl)) (pushTailSigIdx (nodeOf rl)) ∈ tags
  c4_causal : ∀ rl : Fin 4, ∀ sn : Fin 2, ∀ i j : Nat,
    tags[i]? = some (.pushFire (rankOf sn (localRankOf rl)) (pushTailSigIdx (nodeOf rl))) →
    tags[j]? = some (.metaFire rl (metaC4WaitIdx mode sn)) → i < j
  hop2_quiet_complete : ∀ rl : Fin 4,
    .metaFire rl (metaC11QuietIdx mode) ∈ tags →
    ∀ sn idx : Fin 2, .deliv (.hop2Fwd rl sn idx) ∈ tags
  hop2_quiet_causal : ∀ rl : Fin 4, ∀ sn idx : Fin 2, ∀ i j : Nat,
    tags[i]? = some (.deliv (.hop2Fwd rl sn idx)) →
    tags[j]? = some (.metaFire rl (metaC11QuietIdx mode)) → i < j
  gr2_complete_push : ∀ r : Fin 4,
    .pushFire r pushGr2WaitIdx ∈ tags → .metaFire r (metaGr2BumpIdx mode) ∈ tags
  gr2_causal_push : ∀ r : Fin 4, ∀ i j : Nat,
    tags[i]? = some (.metaFire r (metaGr2BumpIdx mode)) →
    tags[j]? = some (.pushFire r pushGr2WaitIdx) → i < j
  c12_complete_meta : ∀ d : Fin 4, ∀ lr : Fin 2,
    .metaFire d (metaC12WaitIdx mode lr) ∈ tags →
    .metaFire (rankOf (nodeOf d) lr) (metaC11SigIdx mode (localRankOf d)) ∈ tags
  c12_causal_meta : ∀ d : Fin 4, ∀ lr : Fin 2, ∀ i j : Nat,
    tags[i]? = some (.metaFire (rankOf (nodeOf d) lr) (metaC11SigIdx mode (localRankOf d))) →
    tags[j]? = some (.metaFire d (metaC12WaitIdx mode lr)) → i < j
  c12_complete_push : ∀ d : Fin 4, ∀ lr : Fin 2,
    .pushFire d (pushC12WaitIdx lr) ∈ tags →
    .metaFire (rankOf (nodeOf d) lr) (metaC11SigIdx mode (localRankOf d)) ∈ tags
  c12_causal_push : ∀ d : Fin 4, ∀ lr : Fin 2, ∀ i j : Nat,
    tags[i]? = some (.metaFire (rankOf (nodeOf d) lr) (metaC11SigIdx mode (localRankOf d))) →
    tags[j]? = some (.pushFire d (pushC12WaitIdx lr)) → i < j
  mem_inSplits : ∀ s d : Fin 4,
    cfg.mem.cell (srcInSplitsCell s d) = .of .int (Int.ofNat (p.count s d))
  mem_input : ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
    cfg.mem.cell (p.sendDataCell s d k) = init.cell (p.sendDataCell s d k)
  mem_buildMeta : ∀ r d : Fin 4,
    .metaSeg r (metaBuildIdx mode) ∈ tags →
    cfg.mem.cell (srcInOffCell r d) = .of .int (Int.ofNat (p.sendOffset r d)) ∧
    cfg.mem.cell (srcPerNodeOffCell r d) = .of .int (Int.ofNat (p.perNodeOffset r d))
  mem_recvSplits : ∀ s d : Fin 4,
    .deliv (.metaTx s d 0) ∈ tags →
    cfg.mem.cell (srcRecvSplitsCell d s) = .of .int (Int.ofNat (p.count s d))
  mem_recvOff : ∀ s d : Fin 4,
    .deliv (.metaTx s d 1) ∈ tags →
    cfg.mem.cell (srcRecvOffCell d s) = .of .int (Int.ofNat (p.perNodeOffset s d))
  mem_outMeta : ∀ d s : Fin 4,
    .metaSeg d (metaComputeOutIdx mode) ∈ tags →
    cfg.mem.cell (srcOutSplitsCell d s) = .of .int (Int.ofNat (p.count s d)) ∧
    cfg.mem.cell (srcOutOffCell d s) = .of .int (Int.ofNat (p.recvOffset d s))
  mem_hop1Data : ∀ s d : Fin 4,
    .deliv (.hop1Data s d) ∈ tags →
    ∀ k < p.count s d * p.H,
      cfg.mem.cell (srcTransferCell p s d k) = init.cell (p.sendDataCell s d k)
  mem_hop1Split : ∀ s : Fin 4, ∀ tn idx : Fin 2,
    .deliv (.hop1Split s tn idx) ∈ tags →
    cfg.mem.cell (srcRelaySplitsCell (relayOf s tn) (nodeOf s) idx) =
      .of .int (Int.ofNat (p.count s (rankOf tn idx)))
  mem_hop1Off : ∀ s : Fin 4, ∀ tn idx : Fin 2,
    .deliv (.hop1Off s tn idx) ∈ tags →
    cfg.mem.cell (srcRelayOffCell (relayOf s tn) (nodeOf s) idx) =
      .of .int (Int.ofNat (p.perNodeOffset s (rankOf tn idx)))
  mem_hop2Fwd : ∀ rl : Fin 4, ∀ sn idx : Fin 2,
    .deliv (.hop2Fwd rl sn idx) ∈ tags →
    ∀ k < p.count (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) * p.H,
      cfg.mem.cell (srcFwdBufCell p (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) k) =
        init.cell (p.sendDataCell (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) k)
  mem_output_meta : ∀ d : Fin 4,
    .metaSeg d (metaLocalCopyIdx mode) ∈ tags →
    ∀ s : Fin 4, localRankOf s = 0 → ∀ k < p.count s d * p.H,
      cfg.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)
  mem_output_push : ∀ d : Fin 4,
    .pushSeg d (pushLocalCopyIdx mode) ∈ tags →
    ∀ s : Fin 4, localRankOf s = 1 → ∀ k < p.count s d * p.H,
      cfg.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)
  mem_sig_meta : ∀ d : Fin 4,
    .metaFire d 0 ∈ tags →
    cfg.mem.cell (srcMetaSigCell d) =
      .of .nat (if mode = .verbatim then delivMetaCount tags d else 0)
  mem_sig_relay : ∀ rl : Fin 4, ∀ sn : Fin 2,
    .metaFire rl (1 + sn.val) ∈ tags →
    cfg.mem.cell (srcRelaySigCell rl sn) =
      .of .nat (if .pushFire (rankOf sn (localRankOf rl)) (pushTailSigIdx (nodeOf rl)) ∈ tags then 1 else 0)
  mem_sig_fwd : ∀ d : Fin 4, ∀ lr : Fin 2,
    .metaFire d (3 + lr.val) ∈ tags →
    cfg.mem.cell (srcFwdSigCell d lr) =
      .of .nat (if .metaFire (rankOf (nodeOf d) lr) (metaC11SigIdx mode (localRankOf d)) ∈ tags then 1 else 0)
  mem_sig_splitMeta : mode = .splitMeta → ∀ d s : Fin 4, ∀ k : Fin 2,
    .metaFire d (5 + 2 * s.val + k.val) ∈ tags →
    cfg.mem.cell (srcSplitMetaSigCell d s k) =
      .of .nat (if .deliv (.metaTx s d k) ∈ tags then 1 else 0)
  mem_frame : ∀ q, ¬ SrcWrittenCell mode p q → cfg.mem.cell q = init.cell q

/-- Derived helper: `metaFire r n ∈ tags → metaFire r m ∈ tags` for `m ≤ n`. -/
theorem SrcInv.metaFire_mono {mode reach p w init tags cfg}
    (h : SrcInv mode reach p w init tags cfg) {r : Fin 4} {m n : Nat}
    (hmn : m ≤ n) (hn : .metaFire r n ∈ tags) : .metaFire r m ∈ tags := by
  rcases h.pc_meta r with ⟨k, _, _, _, hmf⟩ | ⟨k, _, _, _, _, _, hmf⟩ | ⟨_, _, hmf⟩
  · exact (hmf m).mpr (Nat.lt_of_le_of_lt hmn ((hmf n).mp hn))
  · exact (hmf m).mpr (Nat.lt_of_le_of_lt hmn ((hmf n).mp hn))
  · exact (hmf m).mpr (Nat.lt_of_le_of_lt hmn ((hmf n).mp hn))

/-- Derived helper: `metaFire r n ∈ tags → metaSeg r m ∈ tags` for `m ≤ n`. -/
theorem SrcInv.metaSeg_of_fire {mode reach p w init tags cfg}
    (h : SrcInv mode reach p w init tags cfg) {r : Fin 4} {m n : Nat}
    (hmn : m ≤ n) (hn : .metaFire r n ∈ tags) : .metaSeg r m ∈ tags := by
  rcases h.pc_meta r with ⟨k, _, _, hms, hmf⟩ | ⟨k, _, _, _, _, hms, hmf⟩ | ⟨_, hms, hmf⟩
  · exact (hms m).mpr (Nat.lt_of_le_of_lt hmn ((hmf n).mp hn))
  · exact (hms m).mpr (Nat.le_trans hmn (Nat.le_of_lt ((hmf n).mp hn)))
  · exact (hms m).mpr (Nat.le_trans hmn (Nat.le_of_lt ((hmf n).mp hn)))

/-- Derived helper: `pushFire r n ∈ tags → pushFire r m ∈ tags` for `m ≤ n`. -/
theorem SrcInv.pushFire_mono {mode reach p w init tags cfg}
    (h : SrcInv mode reach p w init tags cfg) {r : Fin 4} {m n : Nat}
    (hmn : m ≤ n) (hn : .pushFire r n ∈ tags) : .pushFire r m ∈ tags := by
  rcases h.pc_push r with ⟨k, _, _, _, hpf⟩ | ⟨k, _, _, _, _, _, hpf⟩ | ⟨_, _, hpf⟩
  · exact (hpf m).mpr (Nat.lt_of_le_of_lt hmn ((hpf n).mp hn))
  · exact (hpf m).mpr (Nat.lt_of_le_of_lt hmn ((hpf n).mp hn))
  · exact (hpf m).mpr (Nat.lt_of_le_of_lt hmn ((hpf n).mp hn))

/-- Derived helper: `metaSeg r n ∈ tags → metaFire r m ∈ tags` for `m < n`. -/
theorem SrcInv.metaFire_of_seg {mode reach p w init tags cfg}
    (h : SrcInv mode reach p w init tags cfg) {r : Fin 4} {m n : Nat}
    (hmn : m < n) (hn : .metaSeg r n ∈ tags) : .metaFire r m ∈ tags := by
  rcases h.pc_meta r with ⟨k, _, _, hms, hmf⟩ | ⟨k, _, _, _, _, hms, hmf⟩ | ⟨_, hms, hmf⟩
  · exact (hmf m).mpr (Nat.lt_trans hmn ((hms n).mp hn))
  · exact (hmf m).mpr (Nat.lt_of_lt_of_le hmn ((hms n).mp hn))
  · exact (hmf m).mpr (Nat.lt_of_lt_of_le hmn ((hms n).mp hn))

/-- Derived helper: `pushSeg r n ∈ tags → pushFire r m ∈ tags` for `m < n`. -/
theorem SrcInv.pushFire_of_seg {mode reach p w init tags cfg}
    (h : SrcInv mode reach p w init tags cfg) {r : Fin 4} {m n : Nat}
    (hmn : m < n) (hn : .pushSeg r n ∈ tags) : .pushFire r m ∈ tags := by
  rcases h.pc_push r with ⟨k, _, _, hps, hpf⟩ | ⟨k, _, _, _, _, hps, hpf⟩ | ⟨_, hps, hpf⟩
  · exact (hpf m).mpr (Nat.lt_trans hmn ((hps n).mp hn))
  · exact (hpf m).mpr (Nat.lt_of_lt_of_le hmn ((hps n).mp hn))
  · exact (hpf m).mpr (Nat.lt_of_lt_of_le hmn ((hps n).mp hn))

/-- Derived helper: `InFlight cfg.trace q ↔ ∃ o ∈ cfg.pending, q ∈ o.transfer.dst`. -/
theorem SrcInv.inFlight_iff {mode reach p w init tags cfg}
    (h : SrcInv mode reach p w init tags cfg) (q : Addr) :
    InFlight cfg.trace q ↔ ∃ o ∈ cfg.pending, q ∈ o.transfer.dst := by
  constructor
  · rintro ⟨trf, hpos, hq⟩
    have hbal := h.pending_balance trf
    have hpend_pos : 0 < cfg.pending.countP (fun o => decide (o.transfer = trf)) := by
      unfold Transfer.pending at hpos
      have : cfg.trace.countP (fun x => x.2 = .initiate trf) =
          cfg.trace.countP (fun x => decide (x.2 = .initiate trf)) := rfl
      have : cfg.trace.countP (fun x => x.2 = .complete trf) =
          cfg.trace.countP (fun x => decide (x.2 = .complete trf)) := rfl
      omega
    obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hpend_pos
    simp only [decide_eq_true_eq] at heq
    exact ⟨o, ho, heq ▸ hq⟩
  · rintro ⟨o, ho, hq⟩
    refine ⟨o.transfer, ?_, hq⟩
    have hbal := h.pending_balance o.transfer
    have hpend_pos : 0 < cfg.pending.countP (fun o' => decide (o'.transfer = o.transfer)) :=
      List.countP_pos_iff.mpr ⟨o, ho, by simp⟩
    unfold Transfer.pending
    have : cfg.trace.countP (fun x => x.2 = .initiate o.transfer) =
        cfg.trace.countP (fun x => decide (x.2 = .initiate o.transfer)) := rfl
    have : cfg.trace.countP (fun x => x.2 = .complete o.transfer) =
        cfg.trace.countP (fun x => decide (x.2 = .complete o.transfer)) := rfl
    omega

/-- Derived helper: once ANY rank `r` passes `metaPeBar1WaitIdx`, EVERY rank `d` has passed all C8
zeroing steps (`0..4` and, in `.splitMeta`, `5..12`). -/
theorem SrcInv.c8_done_of_peBar1 {mode reach p w init tags cfg}
    (hpos : isPosMode mode = Bool.true)
    (h : SrcInv mode reach p w init tags cfg) {r : Fin 4}
    (hp1 : .metaFire r (metaPeBar1WaitIdx mode) ∈ tags) (d : Fin 4) :
    .metaFire d 0 ∈ tags ∧
    (∀ sn : Fin 2, .metaFire d (1 + sn.val) ∈ tags) ∧
    (∀ lr : Fin 2, .metaFire d (3 + lr.val) ∈ tags) ∧
    (mode = .splitMeta → ∀ s : Fin 4, ∀ k : Fin 2, .metaFire d (5 + 2 * s.val + k.val) ∈ tags) := by
  have hb := h.peBar1_complete r hp1 d
  refine ⟨h.metaFire_mono (by cases mode <;> simp [isPosMode] at hpos <;> simp [metaPeBar1BumpIdx, dC8]) hb,
    fun sn => h.metaFire_mono (by have := sn.isLt; cases mode <;> simp [isPosMode] at hpos <;> simp [metaPeBar1BumpIdx, dC8] <;> omega) hb,
    fun lr => h.metaFire_mono (by have := lr.isLt; cases mode <;> simp [isPosMode] at hpos <;> simp [metaPeBar1BumpIdx, dC8] <;> omega) hb,
    fun hsm s k => h.metaFire_mono (by subst hsm; have := s.isLt; have := k.isLt; simp [metaPeBar1BumpIdx, dC8]; omega) hb⟩

/-- Derived helper: no metadata delivery happens before `metaFire d 0` (C8 zeroing). -/
theorem SrcInv.delivMetaCount_zero_of_not_c8 {mode reach p w init tags cfg}
    (hpos : isPosMode mode = Bool.true)
    (h : SrcInv mode reach p w init tags cfg) {d : Fin 4}
    (hnot : .metaFire d 0 ∉ tags) :
    delivMetaCount tags d = 0 := by
  rw [delivMetaCount, List.countP_eq_zero]
  intro x hx
  cases x with
  | deliv t =>
    cases t with
    | metaTx s d' k =>
      simp only [decide_eq_true_eq]
      intro hd'; subst d'
      have hf : .metaFire s (metaExIdx mode d k) ∈ tags := h.deliv_implies_fire (.metaTx s d k) hx
      have hp1 : .metaFire s (metaPeBar1WaitIdx mode) ∈ tags :=
        h.metaFire_mono (by cases mode <;> simp [isPosMode] at hpos <;> simp [metaExIdx, metaPeBar1WaitIdx, dC8] <;> omega) hf
      exact hnot (h.c8_done_of_peBar1 hpos hp1 d).1
    | _ => simp
  | _ => simp

/-- Derived helper: `srcInv_init` holds on the initial configuration with `tags = []`. -/
theorem srcInv_init {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    (reach : ShmemReach) (p : Params) (w : CellWrites) {init : DistState}
    (hinit : SrcValidInit p init) :
    SrcInv mode reach p w init [] ((sourceSliceLaunch mode reach p w).initial init) where
  numPids_ok := hinit.1
  tags_len := rfl
  tags_nodup := List.nodup_nil
  tags_match := fun i _ _ h => by simp at h
  pc_inactive := fun a ha => by simp [Launch.initial, sourceSliceLaunch, ha]
  pc_meta := fun r => Or.inl ⟨0, Nat.zero_le _, by simp [Launch.initial, sourceSliceLaunch, agentRole_metaCta],
    fun _ => by simp, fun _ => by simp⟩
  pc_push := fun r => Or.inl ⟨0, Nat.zero_le _, by simp [Launch.initial, sourceSliceLaunch, agentRole_pushCta],
    fun _ => by simp, fun _ => by simp⟩
  po_order := fun _ _ _ _ _ _ _ h => by simp at h
  pending_ok := fun _ h => by simp [Launch.initial] at h
  pending_nodup_start := by simp [Launch.initial]
  pending_balance := fun _ => by simp [Launch.initial, Machine.trace]
  fire_implies_pending_or_deliv := fun _ _ h => by simp at h
  deliv_after_fire := fun _ _ _ h => by simp at h
  deliv_implies_fire := fun _ h => by simp at h
  cnt_peBar := by simp [Launch.initial, Machine.trace, Counter.value, sourceSliceLaunch, Launch.initialCount, peBar]
  cnt_gridBar := fun r => by simp [Launch.initial, Machine.trace, Counter.value, sourceSliceLaunch, Launch.initialCount, gridBar]
  cnt_delivPush := fun r => by simp [Launch.initial, Machine.trace, Counter.value, sourceSliceLaunch, Launch.initialCount, delivPushCount]
  cnt_delivMeta := fun r => by simp [Launch.initial, Machine.trace, Counter.value, sourceSliceLaunch, Launch.initialCount, delivMetaHop2Count]
  peBar1_complete := fun _ h => by simp at h
  peBar1_causal := fun _ _ _ _ h => by simp at h
  gr1_complete_meta := fun _ h => by simp at h
  gr1_causal_meta := fun _ _ _ h => by simp at h
  gr1_complete_push := fun _ h => by simp at h
  gr1_causal_push := fun _ _ _ h => by simp at h
  c3_ver_complete := fun _ _ h => by simp at h
  c3_ver_causal := fun _ _ _ _ _ _ h => by simp at h
  c3_split_complete := fun _ _ _ _ h => by simp at h
  c3_split_causal := fun _ _ _ _ _ _ h => by simp at h
  hop1_quiet_complete := fun _ _ h => by simp at h
  hop1_quiet_causal := fun _ _ _ _ _ _ h => by simp at h
  c4_complete := fun _ _ h => by simp at h
  c4_causal := fun _ _ _ _ h => by simp at h
  hop2_quiet_complete := fun _ h => by simp at h
  hop2_quiet_causal := fun _ _ _ _ _ h => by simp at h
  gr2_complete_push := fun _ h => by simp at h
  gr2_causal_push := fun _ _ _ h => by simp at h
  c12_complete_meta := fun _ _ h => by simp at h
  c12_causal_meta := fun _ _ _ _ h => by simp at h
  c12_complete_push := fun _ _ h => by simp at h
  c12_causal_push := fun _ _ _ _ h => by simp at h
  mem_inSplits := hinit.2
  mem_input := fun _ _ _ _ => rfl
  mem_buildMeta := fun _ _ h => by simp at h
  mem_recvSplits := fun _ _ h => by simp at h
  mem_recvOff := fun _ _ h => by simp at h
  mem_outMeta := fun _ _ h => by simp at h
  mem_hop1Data := fun _ _ h => by simp at h
  mem_hop1Split := fun _ _ _ h => by simp at h
  mem_hop1Off := fun _ _ _ h => by simp at h
  mem_hop2Fwd := fun _ _ _ h => by simp at h
  mem_output_meta := fun _ h => by simp at h
  mem_output_push := fun _ h => by simp at h
  mem_sig_meta := fun _ h => by simp at h
  mem_sig_relay := fun _ _ h => by simp at h
  mem_sig_fwd := fun _ _ h => by simp at h
  mem_sig_splitMeta := fun _ _ _ _ h => by simp at h
  mem_frame := fun _ _ => rfl

/-- Helper: `srcBuildMetaState r` leaves every cell outside `srcInOffCell r _` and
`srcPerNodeOffCell r _` unchanged. -/
private theorem srcBuildMetaState_cell_of_ne {r : Fin 4} {σ : DistState} {q : Addr}
    (h1 : ∀ d : Fin 4, q ≠ srcInOffCell r d)
    (h2 : ∀ d : Fin 4, q ≠ srcPerNodeOffCell r d) :
    (srcBuildMetaState r σ).cell q = σ.cell q := by
  apply (srcBuildMetaSeg_footprintSound r).frame σ (srcBuildMetaState r σ) rfl q
  intro hw
  simp only [srcBuildMetaSeg, Set.mem_union, Set.mem_setOf_eq] at hw
  rcases hw with ⟨d, hd⟩ | ⟨d, hd⟩
  · exact h1 d hd
  · exact h2 d hd

/-- Helper: `srcComputeOutMetaState r` leaves every cell outside `srcOutSplitsCell r _` and
`srcOutOffCell r _` unchanged. -/
private theorem srcComputeOutMetaState_cell_of_ne {r : Fin 4} {σ : DistState} {q : Addr}
    (h1 : ∀ s : Fin 4, q ≠ srcOutSplitsCell r s)
    (h2 : ∀ s : Fin 4, q ≠ srcOutOffCell r s) :
    (srcComputeOutMetaState r σ).cell q = σ.cell q := by
  apply (srcComputeOutMetaSeg_footprintSound r).frame σ (srcComputeOutMetaState r σ) rfl q
  intro hw
  simp only [srcComputeOutMetaSeg, Set.mem_union, Set.mem_setOf_eq] at hw
  rcases hw with ⟨s, hs⟩ | ⟨s, hs⟩
  · exact h1 s hs
  · exact h2 s hs

/-- Helper: `srcLocalCopyState p d lr` leaves every cell outside
`{ p.outputDataCell s d k | localRankOf s = lr ∧ k < p.count s d * p.H }` unchanged. -/
private theorem srcLocalCopyState_cell_of_ne {p : Params} {d : Fin 4} {lr : Fin 2}
    {σ : DistState} {q : Addr}
    (hne : ∀ s : Fin 4, localRankOf s = lr → ∀ k < p.count s d * p.H, q ≠ p.outputDataCell s d k) :
    (srcLocalCopyState p d lr σ).cell q = σ.cell q := by
  apply (srcLocalCopySeg_footprintSound p d lr).frame σ (srcLocalCopyState p d lr σ) rfl q
  intro hw
  simp only [srcLocalCopySeg, Set.mem_setOf_eq] at hw
  rcases hw with ⟨sn, k, hk, rfl⟩
  exact hne (rankOf sn lr) (localRankOf_rankOf sn lr) k hk rfl

private theorem pushCta_ne_metaCta (r₁ r₂ : Fin 4) : pushCta r₁ ≠ metaCta r₂ := by
  simp [pushCta, metaCta]

private theorem prefixSum_mono (f : Nat → Nat) {a b : Nat} (h : a ≤ b) :
    prefixSum f a ≤ prefixSum f b := by
  induction b with
  | zero =>
    have : a = 0 := by omega
    subst this; exact Nat.le_refl _
  | succ b ih =>
    by_cases hab : a = b + 1
    · subst hab; exact Nat.le_refl _
    · exact Nat.le_trans (ih (by omega)) (by simp [prefixSum])

private theorem recvOffset_add_count_le (p : Params) (d s₁ s₂ : Fin 4) (hlt : s₁.val < s₂.val) :
    p.recvOffset d s₁ + p.count s₁ d ≤ p.recvOffset d s₂ := by
  have hstep : p.recvOffset d s₁ + p.count s₁ d =
      prefixSum (fun k => if h : k < 4 then p.count ⟨k, h⟩ d else 0) (s₁.val + 1) := by
    simp [Params.recvOffset, prefixSum, s₁.isLt]
  rw [hstep]
  exact prefixSum_mono _ (Nat.succ_le_of_lt hlt)

private theorem outputDataCell_disjoint_lr {p : Params} {s₁ s₂ d : Fin 4}
    {k₁ k₂ : Nat} (hk₁ : k₁ < p.count s₁ d * p.H) (hk₂ : k₂ < p.count s₂ d * p.H)
    (hne : localRankOf s₁ ≠ localRankOf s₂) :
    p.outputDataCell s₁ d k₁ ≠ p.outputDataCell s₂ d k₂ := by
  intro heq
  have hoff : p.recvOffset d s₁ * p.H + k₁ = p.recvOffset d s₂ * p.H + k₂ := by
    simpa [Params.outputDataCell, outputCell] using congrArg Addr.offset heq
  have hne_s : s₁.val ≠ s₂.val := fun h => hne (congrArg localRankOf (Fin.ext h))
  rcases Nat.lt_or_gt_of_ne hne_s with hlt | hgt
  · have h12 := recvOffset_add_count_le p d s₁ s₂ hlt
    have := Nat.mul_le_mul_right p.H h12; rw [Nat.add_mul] at this; omega
  · have h21 := recvOffset_add_count_le p d s₂ s₁ hgt
    have := Nat.mul_le_mul_right p.H h21; rw [Nat.add_mul] at this; omega

/-- Helper: `step.segment` preserves `SrcInv` (appending `.metaSeg r n` or `.pushSeg r n`). -/
theorem srcInv_step_segment {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    {reach : ShmemReach} {p : Params} {w : CellWrites} {init : DistState}
    {tags : List SrcHistTag} {cfg : Config Nat}
    (hinv : SrcInv mode reach p w init tags cfg)
    {a : Agent} {pc : Nat} {seg : Segment} {mem : DistState}
    (hatPC : cfg.pc a = some (.ready pc))
    (hcode : seg = ((sourceSliceLaunch mode reach p w).program a).segment pc)
    (hrun : seg.run cfg.mem = some mem) :
    let cfg' : Config Nat :=
      { cfg with
        mem := mem
        history := cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]
        pc := Function.update cfg.pc a ((((sourceSliceLaunch mode reach p w).program a).next pc cfg.mem).cursor) }
    ∃ newTag, SrcInv mode reach p w init (tags ++ [newTag]) cfg' := by
  have htr_eq : ({ cfg with
        mem := mem
        history := cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]
        pc := Function.update cfg.pc a ((((sourceSliceLaunch mode reach p w).program a).next pc cfg.mem).cursor) } : Config Nat).trace =
      cfg.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  cases hrole : agentRole a with
  | none => exact absurd (hinv.pc_inactive a hrole ▸ hatPC) (by simp)
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    cases isMeta; swap
    · -- metaCta r
      have ha : a = metaCta r := agentRole_eq_true hrole
      subst ha
      have hplan_def : srcMetaPlan mode p r srcDefaultBlockState = srcMetaExplicitPlan mode p r :=
        srcMetaPlan_eq_explicit mode p r srcDefaultBlockState (by simp [srcDefaultBlockState])
      have hplan_mem : srcMetaPlan mode p r (cfg.mem.view (metaCta r)) = srcMetaExplicitPlan mode p r :=
        srcMetaPlan_eq_explicit mode p r (cfg.mem.view (metaCta r)) (hinv.numPids_ok r)
      have hseg_eq : seg = ((srcMetaExplicitPlan mode p r)[pc]?.map (·.seg)).getD (srcNoopSeg (metaCta r)) := by
        simpa [sourceSliceLaunch, hrole, hplan_def] using hcode
      have hpc_r : pc ≤ metaLen mode ∧
          (∀ m, .metaSeg r m ∈ tags ↔ m < pc) ∧ (∀ m, .metaFire r m ∈ tags ↔ m < pc) := by
        rcases hinv.pc_meta r with ⟨n, hn, hpc, hms, hmf⟩ | ⟨_, _, _, _, hpc, _, _⟩ | ⟨hpc, _, _⟩
        · rw [hatPC] at hpc; cases hpc; exact ⟨hn, hms, hmf⟩
        · rw [hatPC] at hpc; cases hpc
        · rw [hatPC] at hpc; cases hpc
      have hfresh : .metaSeg r pc ∉ tags := fun hm => Nat.lt_irrefl pc ((hpc_r.2.1 pc).mp hm)
      have hnext_eq : ((sourceSliceLaunch mode reach p w).program (metaCta r)).next pc cfg.mem =
          match (srcMetaExplicitPlan mode p r)[pc]? with
          | some st => .emitGroup st.emit [] (fun _ => pc + 1)
          | none => .finish := by
        simp only [sourceSliceLaunch, hrole, hinv.numPids_ok r, ↓reduceIte, hplan_mem]; rfl
      -- Classify `seg` and `mem`
      have hseg_cases :
          (pc = metaBuildIdx mode ∧ seg = srcBuildMetaSeg r ∧ mem = srcBuildMetaState r cfg.mem) ∨
          (pc = metaComputeOutIdx mode ∧ seg = srcComputeOutMetaSeg r ∧ mem = srcComputeOutMetaState r cfg.mem) ∨
          (pc = metaLocalCopyIdx mode ∧ seg = srcLocalCopySeg p r 0 ∧ mem = srcLocalCopyState p r 0 cfg.mem) ∨
          (pc ≠ metaBuildIdx mode ∧ pc ≠ metaComputeOutIdx mode ∧ pc ≠ metaLocalCopyIdx mode ∧
            seg = srcNoopSeg (metaCta r) ∧ mem = cfg.mem) := by
        cases hget : (srcMetaExplicitPlan mode p r)[pc]? with
        | none =>
          have hlen : (srcMetaExplicitPlan mode p r).length = metaLen mode := srcMetaExplicitPlan_length_pos hpos p r
          have hpc_ge : metaLen mode ≤ pc := by
            have := List.getElem?_eq_none_iff.mp hget; omega
          have hne1 : pc ≠ metaBuildIdx mode := by cases mode <;> simp [isPosMode] at hpos <;> simp [metaLen, metaBuildIdx, dC14, dC3, dC8] at hpc_ge ⊢ <;> omega
          have hne2 : pc ≠ metaComputeOutIdx mode := by cases mode <;> simp [isPosMode] at hpos <;> simp [metaLen, metaComputeOutIdx, dC14, dC3, dC8] at hpc_ge ⊢ <;> omega
          have hne3 : pc ≠ metaLocalCopyIdx mode := by cases mode <;> simp [isPosMode] at hpos <;> simp [metaLen, metaLocalCopyIdx, dC14, dC3, dC8] at hpc_ge ⊢ <;> omega
          have hs : seg = srcNoopSeg (metaCta r) := by simpa [hget] using hseg_eq
          have hm : mem = cfg.mem := by rw [hs] at hrun; simp [srcNoopSeg] at hrun; exact hrun.symm
          exact Or.inr (Or.inr (Or.inr ⟨hne1, hne2, hne3, hs, hm⟩))
        | some st =>
          have hs : seg = st.seg := by simpa [hget] using hseg_eq
          have hcl := metaExplicit_seg_classify hpos p r hget
          by_cases h1 : pc = metaBuildIdx mode
          · have hst := hcl.1 h1
            have hm : mem = srcBuildMetaState r cfg.mem := by rw [hs, hst] at hrun; simp [srcBuildMetaSeg] at hrun; exact hrun.symm
            exact Or.inl ⟨h1, hs.trans hst, hm⟩
          · by_cases h2 : pc = metaComputeOutIdx mode
            · have hst := hcl.2.1 h2
              have hm : mem = srcComputeOutMetaState r cfg.mem := by rw [hs, hst] at hrun; simp [srcComputeOutMetaSeg] at hrun; exact hrun.symm
              exact Or.inr (Or.inl ⟨h2, hs.trans hst, hm⟩)
            · by_cases h3 : pc = metaLocalCopyIdx mode
              · have hst := hcl.2.2.1 h3
                have hm : mem = srcLocalCopyState p r 0 cfg.mem := by rw [hs, hst] at hrun; simp [srcLocalCopySeg] at hrun; exact hrun.symm
                exact Or.inr (Or.inr (Or.inl ⟨h3, hs.trans hst, hm⟩))
              · have hst := hcl.2.2.2 h1 h2 h3
                have hm : mem = cfg.mem := by rw [hs, hst] at hrun; simp [srcNoopSeg] at hrun; exact hrun.symm
                exact Or.inr (Or.inr (Or.inr ⟨h1, h2, h3, hs.trans hst, hm⟩))
      -- Helper: cell preservation for cells outside the 3 active write footprints
      have hcell_other : ∀ q,
          (∀ d, q ≠ srcInOffCell r d) → (∀ d, q ≠ srcPerNodeOffCell r d) →
          (∀ s, q ≠ srcOutSplitsCell r s) → (∀ s, q ≠ srcOutOffCell r s) →
          (∀ s, localRankOf s = 0 → ∀ k < p.count s r * p.H, q ≠ p.outputDataCell s r k) →
          mem.cell q = cfg.mem.cell q := by
        intro q h1 h2 h3 h4 h5
        rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
        · exact srcBuildMetaState_cell_of_ne h1 h2
        · exact srcComputeOutMetaState_cell_of_ne h3 h4
        · exact srcLocalCopyState_cell_of_ne h5
        · rfl
      refine ⟨.metaSeg r pc, ?_⟩
      refine
        { numPids_ok := fun r' => by
            rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
            · rw [srcBuildMetaState_numPids]; exact hinv.numPids_ok r'
            · rw [srcComputeOutMetaState_numPids]; exact hinv.numPids_ok r'
            · rw [srcLocalCopyState_numPids]; exact hinv.numPids_ok r'
            · exact hinv.numPids_ok r'
          tags_len := by simp [hinv.tags_len]
          tags_nodup := nodup_append_singleton hinv.tags_nodup hfresh
          tags_match := fun i tag occ hti hhi => by
            rcases getElem?_append_cases' hti with ⟨hi, hti'⟩ | ⟨rfl, rfl⟩
            · have hi' : i < cfg.history.length := hinv.tags_len ▸ hi
              rw [List.getElem?_append_left hi'] at hhi
              exact tagMatchesOcc_append (hinv.tags_match i tag occ hti' hhi)
            · rw [hinv.tags_len, List.getElem?_append_right (Nat.le_refl _)] at hhi
              simp at hhi; subst hhi
              refine ⟨seg.reads cfg.mem, seg.writes cfg.mem, rfl, ?_, ?_, ?_, ?_⟩
              · intro hnop
                have hs : seg = srcNoopSeg (metaCta r) := hseg_eq.trans hnop
                rw [hs]; exact ⟨rfl, rfl⟩
              · intro h1 σ
                rcases hseg_cases with ⟨_, hs, _⟩ | ⟨h2, _, _⟩ | ⟨h3, _, _⟩ | ⟨hne1, _, _, _, _⟩
                · rw [hs]; exact ⟨rfl, rfl⟩
                · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaComputeOutIdx, dC3, dC8] at h1 h2 <;> omega
                · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaLocalCopyIdx, dC14, dC3, dC8] at h1 h3 <;> omega
                · exact absurd h1 hne1
              · intro h2 σ
                rcases hseg_cases with ⟨h1, _, _⟩ | ⟨_, hs, _⟩ | ⟨h3, _, _⟩ | ⟨_, hne2, _, _, _⟩
                · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaComputeOutIdx, dC3, dC8] at h1 h2 <;> omega
                · rw [hs]; exact ⟨rfl, rfl⟩
                · cases mode <;> simp [isPosMode] at hpos <;> simp [metaComputeOutIdx, metaLocalCopyIdx, dC14, dC3, dC8] at h2 h3 <;> omega
                · exact absurd h2 hne2
              · intro h3 σ
                rcases hseg_cases with ⟨h1, _, _⟩ | ⟨h2, _, _⟩ | ⟨_, hs, _⟩ | ⟨_, _, hne3, _, _⟩
                · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaLocalCopyIdx, dC14, dC3, dC8] at h1 h3 <;> omega
                · cases mode <;> simp [isPosMode] at hpos <;> simp [metaComputeOutIdx, metaLocalCopyIdx, dC14, dC3, dC8] at h2 h3 <;> omega
                · rw [hs]; exact ⟨rfl, rfl⟩
                · exact absurd h3 hne3
          pc_inactive := fun b hb => by
            have hne : b ≠ metaCta r := fun h => by subst h; simp [agentRole_metaCta] at hb
            simp [Function.update_of_ne hne, hinv.pc_inactive b hb]
          pc_meta := fun r' => by
            dsimp only
            by_cases hrr : r' = r
            · subst hrr
              rw [Function.update_self, hnext_eq]
              cases hget : (srcMetaExplicitPlan mode p r')[pc]? with
              | some st =>
                have hlt : pc < metaLen mode := by
                  have := (List.getElem?_eq_some_iff.mp hget).1
                  rwa [srcMetaExplicitPlan_length_pos hpos p r'] at this
                exact Or.inr (Or.inl ⟨pc, hlt, st, hget, rfl,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.1 m, SrcHistTag.metaSeg.injEq, true_and]; omega,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.2 m, reduceCtorEq, or_false]⟩)
              | none =>
                have hpc_eq : pc = metaLen mode := by
                  have := List.getElem?_eq_none_iff.mp hget
                  rw [srcMetaExplicitPlan_length_pos hpos p r'] at this
                  omega
                exact Or.inr (Or.inr ⟨rfl,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.1 m, SrcHistTag.metaSeg.injEq, true_and]; omega,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.2 m, reduceCtorEq, or_false]; omega⟩)
            · have hne : metaCta r' ≠ metaCta r := fun h => hrr (metaCta_inj h)
              rw [Function.update_of_ne hne]
              rcases hinv.pc_meta r' with ⟨n, hn, hpc, hms, hmf⟩ | ⟨n, hn, st, hst, hpc, hms, hmf⟩ | ⟨hpc, hms, hmf⟩
              · exact Or.inl ⟨n, hn, hpc, fun m => by simp [hms m, hrr], fun m => by simp [hmf m]⟩
              · exact Or.inr (Or.inl ⟨n, hn, st, hst, hpc, fun m => by simp [hms m, hrr], fun m => by simp [hmf m]⟩)
              · exact Or.inr (Or.inr ⟨hpc, fun m => by simp [hms m, hrr], fun m => by simp [hmf m]⟩)
          pc_push := fun r' => by
            dsimp only
            have hne : pushCta r' ≠ metaCta r := pushCta_ne_metaCta r' r
            rw [Function.update_of_ne hne]
            rcases hinv.pc_push r' with ⟨n, hn, hpc, hps, hpf⟩ | ⟨n, hn, st, hst, hpc, hps, hpf⟩ | ⟨hpc, hps, hpf⟩
            · exact Or.inl ⟨n, hn, hpc, fun m => by simp [hps m], fun m => by simp [hpf m]⟩
            · exact Or.inr (Or.inl ⟨n, hn, st, hst, hpc, fun m => by simp [hps m], fun m => by simp [hpf m]⟩)
            · exact Or.inr (Or.inr ⟨hpc, fun m => by simp [hps m], fun m => by simp [hpf m]⟩)
          po_order := po_order_append_prog hinv.po_order (a₀ := metaCta r) (k₀ := 2 * pc) rfl (by
            intro t ht k hk
            cases t with
            | metaSeg r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              rcases hk with ⟨heq, rfl⟩
              have := metaCta_inj heq; subst this
              have := (hpc_r.2.1 m).mp ht; omega
            | metaFire r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              rcases hk with ⟨heq, rfl⟩
              have := metaCta_inj heq; subst this
              have := (hpc_r.2.2 m).mp ht; omega
            | pushSeg r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              exact absurd hk.1 (pushCta_ne_metaCta r' r)
            | pushFire r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              exact absurd hk.1 (pushCta_ne_metaCta r' r)
            | deliv _ => simp [SrcHistTag.progOrd] at hk)
          pending_ok := fun o ho => by
            obtain ⟨t, h1, h2, h3, h4, h5⟩ := hinv.pending_ok o ho
            have hlt := (List.getElem?_eq_some_iff.mp h4).1
            exact ⟨t, h1, h2, h3, by rw [List.getElem?_append_left hlt]; exact h4, by simp [h5]⟩
          pending_nodup_start := hinv.pending_nodup_start
          pending_balance := fun trf => by rw [htr_eq]; exact hinv.pending_balance trf
          fire_implies_pending_or_deliv := fun t i hi => by
            rcases getElem?_append_cases' hi with ⟨_, hi'⟩ | ⟨_, heq⟩
            · rcases hinv.fire_implies_pending_or_deliv t i hi' with hp | hd
              · exact Or.inl hp
              · exact Or.inr (List.mem_append_left _ hd)
            · cases t <;> simp [SrcTxTag.fireTag] at heq
          deliv_after_fire := fun t i j hi hj => by
            rcases getElem?_append_cases' hi with ⟨_, hi'⟩ | ⟨_, heq⟩
            · rcases getElem?_append_cases' hj with ⟨_, hj'⟩ | ⟨_, heq'⟩
              · exact hinv.deliv_after_fire t i j hi' hj'
              · simp at heq'
            · cases t <;> simp [SrcTxTag.fireTag] at heq
          deliv_implies_fire := fun t ht => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at ht
            exact List.mem_append_left _ (hinv.deliv_implies_fire t ht)
          cnt_peBar := by rw [htr_eq, countP_append_singleton]; simp [isPeBarBump, hinv.cnt_peBar]
          cnt_gridBar := fun r' => by rw [htr_eq, countP_append_singleton]; simp [isGridBarBump, hinv.cnt_gridBar r']
          cnt_delivPush := fun r' => by rw [htr_eq, delivPushCount, countP_append_singleton]; simpa [delivPushCount] using hinv.cnt_delivPush r'
          cnt_delivMeta := fun r' => by rw [htr_eq, delivMetaHop2Count, countP_append_singleton]; simpa [delivMetaHop2Count] using hinv.cnt_delivMeta r'
          peBar1_complete := fun r' h s => (causal_append_of_ne (fun hm => hinv.peBar1_complete r' hm s) (hinv.peBar1_causal r' s) hfresh (by simp)).1 h
          peBar1_causal := fun r' s i j hi hj => (causal_append_of_ne (fun hm => hinv.peBar1_complete r' hm s) (hinv.peBar1_causal r' s) hfresh (by simp)).2 i j hi hj
          gr1_complete_meta := fun r' h => (causal_append_of_ne (hinv.gr1_complete_meta r') (hinv.gr1_causal_meta r') hfresh (by simp)).1 h
          gr1_causal_meta := fun r' i j hi hj => (causal_append_of_ne (hinv.gr1_complete_meta r') (hinv.gr1_causal_meta r') hfresh (by simp)).2 i j hi hj
          gr1_complete_push := fun r' h => (causal_append_of_ne (hinv.gr1_complete_push r') (hinv.gr1_causal_push r') hfresh (by simp)).1 h
          gr1_causal_push := fun r' i j hi hj => (causal_append_of_ne (hinv.gr1_complete_push r') (hinv.gr1_causal_push r') hfresh (by simp)).2 i j hi hj
          c3_ver_complete := fun hm d h s k => (causal_append_of_ne (fun h' => hinv.c3_ver_complete hm d h' s k) (hinv.c3_ver_causal hm d s k) hfresh (by simp)).1 h
          c3_ver_causal := fun hm d s k i j hi hj => (causal_append_of_ne (fun h' => hinv.c3_ver_complete hm d h' s k) (hinv.c3_ver_causal hm d s k) hfresh (by simp)).2 i j hi hj
          c3_split_complete := fun hm d s k h => (causal_append_of_ne (hinv.c3_split_complete hm d s k) (hinv.c3_split_causal hm d s k) hfresh (by simp)).1 h
          c3_split_causal := fun hm d s k i j hi hj => (causal_append_of_ne (hinv.c3_split_complete hm d s k) (hinv.c3_split_causal hm d s k) hfresh (by simp)).2 i j hi hj
          hop1_quiet_complete := fun s tn h => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at h
            have hc := hinv.hop1_quiet_complete s tn h
            exact ⟨fun d => List.mem_append_left _ (hc.1 d),
              fun tn' idx => ⟨List.mem_append_left _ (hc.2 tn' idx).1, List.mem_append_left _ (hc.2 tn' idx).2⟩⟩
          hop1_quiet_causal := fun s tn t i j hown hi hj => by
            have hcomp : .pushFire s (pushTailQuietIdx tn) ∈ tags → .deliv t ∈ tags := fun hq => by
              cases t with
              | hop1Data s' d =>
                have : s' = s := pushCta_inj hown; subst s'; exact (hinv.hop1_quiet_complete s tn hq).1 d
              | hop1Split s' tn' idx =>
                have : s' = s := pushCta_inj hown; subst s'; exact ((hinv.hop1_quiet_complete s tn hq).2 tn' idx).1
              | hop1Off s' tn' idx =>
                have : s' = s := pushCta_inj hown; subst s'; exact ((hinv.hop1_quiet_complete s tn hq).2 tn' idx).2
              | metaTx s' _ _ => exact absurd hown (by simp [SrcTxTag.owner, metaWarp, pushCta])
              | hop2Fwd rl _ _ => exact absurd hown (by simp [SrcTxTag.owner, metaCta, pushCta])
            exact (causal_append_of_ne hcomp (fun i' j' => hinv.hop1_quiet_causal s tn t i' j' hown) hfresh (by simp)).2 i j hi hj
          c4_complete := fun rl sn h => (causal_append_of_ne (hinv.c4_complete rl sn) (hinv.c4_causal rl sn) hfresh (by simp)).1 h
          c4_causal := fun rl sn i j hi hj => (causal_append_of_ne (hinv.c4_complete rl sn) (hinv.c4_causal rl sn) hfresh (by simp)).2 i j hi hj
          hop2_quiet_complete := fun rl h sn idx => (causal_append_of_ne (fun h' => hinv.hop2_quiet_complete rl h' sn idx) (hinv.hop2_quiet_causal rl sn idx) hfresh (by simp)).1 h
          hop2_quiet_causal := fun rl sn idx i j hi hj => (causal_append_of_ne (fun h' => hinv.hop2_quiet_complete rl h' sn idx) (hinv.hop2_quiet_causal rl sn idx) hfresh (by simp)).2 i j hi hj
          gr2_complete_push := fun r' h => (causal_append_of_ne (hinv.gr2_complete_push r') (hinv.gr2_causal_push r') hfresh (by simp)).1 h
          gr2_causal_push := fun r' i j hi hj => (causal_append_of_ne (hinv.gr2_complete_push r') (hinv.gr2_causal_push r') hfresh (by simp)).2 i j hi hj
          c12_complete_meta := fun d lr h => (causal_append_of_ne (hinv.c12_complete_meta d lr) (hinv.c12_causal_meta d lr) hfresh (by simp)).1 h
          c12_causal_meta := fun d lr i j hi hj => (causal_append_of_ne (hinv.c12_complete_meta d lr) (hinv.c12_causal_meta d lr) hfresh (by simp)).2 i j hi hj
          c12_complete_push := fun d lr h => (causal_append_of_ne (hinv.c12_complete_push d lr) (hinv.c12_causal_push d lr) hfresh (by simp)).1 h
          c12_causal_push := fun d lr i j hi hj => (causal_append_of_ne (hinv.c12_complete_push d lr) (hinv.c12_causal_push d lr) hfresh (by simp)).2 i j hi hj
          mem_inSplits := fun s d => by
            rw [hcell_other _ (fun d' h => by simp [srcInSplitsCell, srcInOffCell] at h; omega)
              (fun _ h => by simp [srcInSplitsCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcInSplitsCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcInSplitsCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcInSplitsCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_inSplits s d
          mem_input := fun s d k hk => by
            rw [hcell_other _ (fun _ h => by simp [Params.sendDataCell, inputCell, srcInOffCell] at h)
              (fun _ h => by simp [Params.sendDataCell, inputCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [Params.sendDataCell, inputCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [Params.sendDataCell, inputCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_input s d k hk
          mem_buildMeta := fun r' d hm => by
            simp only [List.mem_append, List.mem_singleton, SrcHistTag.metaSeg.injEq] at hm
            rcases hm with hm | ⟨rfl, hpc_eq⟩
            · have hne_r : r' ≠ r ∨ pc ≠ metaBuildIdx mode := by
                by_contra hcon; push Not at hcon; rcases hcon with ⟨rfl, rfl⟩; exact hfresh hm
              have hcell_eq : ∀ q, (q = srcInOffCell r' d ∨ q = srcPerNodeOffCell r' d) → mem.cell q = cfg.mem.cell q := by
                intro q hq
                rcases hseg_cases with ⟨hb, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
                · have hne : r' ≠ r := hne_r.resolve_right (fun h => h hb)
                  apply srcBuildMetaState_cell_of_ne
                  · intro d' h; rcases hq with rfl | rfl <;> simp [srcInOffCell, srcPerNodeOffCell] at h
                    exact hne (Fin.ext h.1)
                  · intro d' h; rcases hq with rfl | rfl <;> simp [srcInOffCell, srcPerNodeOffCell] at h
                    exact hne (Fin.ext h.1)
                · apply srcComputeOutMetaState_cell_of_ne <;> (intro _ h; rcases hq with rfl | rfl <;> simp [srcInOffCell, srcPerNodeOffCell, srcOutSplitsCell, srcOutOffCell] at h)
                · apply srcLocalCopyState_cell_of_ne; intro _ _ _ _ h; rcases hq with rfl | rfl <;> simp [srcInOffCell, srcPerNodeOffCell, Params.outputDataCell, outputCell] at h
                · rfl
              rw [hcell_eq _ (Or.inl rfl), hcell_eq _ (Or.inr rfl)]
              exact hinv.mem_buildMeta r' d hm
            · rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨h2, _, _⟩ | ⟨h3, _, _⟩ | ⟨hne1, _, _, _, _⟩
              · exact ⟨srcBuildMetaState_inOff p r' d cfg.mem (fun k => hinv.mem_inSplits r' k),
                       srcBuildMetaState_perNodeOff p r' d cfg.mem (fun k => hinv.mem_inSplits r' k)⟩
              · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaComputeOutIdx, dC3, dC8] at hpc_eq h2 <;> omega
              · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaLocalCopyIdx, dC14, dC3, dC8] at hpc_eq h3 <;> omega
              · exact absurd hpc_eq.symm hne1
          mem_recvSplits := fun s d hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ h => by simp [srcRecvSplitsCell, srcInOffCell] at h)
              (fun _ h => by simp [srcRecvSplitsCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcRecvSplitsCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcRecvSplitsCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcRecvSplitsCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_recvSplits s d hd
          mem_recvOff := fun s d hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ h => by simp [srcRecvOffCell, srcInOffCell] at h)
              (fun _ h => by simp [srcRecvOffCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcRecvOffCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcRecvOffCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcRecvOffCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_recvOff s d hd
          mem_outMeta := fun d s hm => by
            simp only [List.mem_append, List.mem_singleton, SrcHistTag.metaSeg.injEq] at hm
            rcases hm with hm | ⟨rfl, hpc_eq⟩
            · have hne_r : d ≠ r ∨ pc ≠ metaComputeOutIdx mode := by
                by_contra hcon; push Not at hcon; rcases hcon with ⟨rfl, rfl⟩; exact hfresh hm
              have hcell_eq : ∀ q, (q = srcOutSplitsCell d s ∨ q = srcOutOffCell d s) → mem.cell q = cfg.mem.cell q := by
                intro q hq
                rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨hc, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
                · apply srcBuildMetaState_cell_of_ne <;> (intro _ h; rcases hq with rfl | rfl <;> simp [srcOutSplitsCell, srcOutOffCell, srcInOffCell, srcPerNodeOffCell] at h)
                · have hne : d ≠ r := hne_r.resolve_right (fun h => h hc)
                  apply srcComputeOutMetaState_cell_of_ne
                  · intro s' h; rcases hq with rfl | rfl <;>
                      (simp [srcOutSplitsCell, srcOutOffCell] at h; exact hne (Fin.ext h.1))
                  · intro s' h; rcases hq with rfl | rfl <;>
                      (simp [srcOutSplitsCell, srcOutOffCell] at h; exact hne (Fin.ext h.1))
                · apply srcLocalCopyState_cell_of_ne; intro _ _ _ _ h; rcases hq with rfl | rfl <;> simp [srcOutSplitsCell, srcOutOffCell, Params.outputDataCell, outputCell] at h
                · rfl
              rw [hcell_eq _ (Or.inl rfl), hcell_eq _ (Or.inr rfl)]
              exact hinv.mem_outMeta d s hm
            · rcases hseg_cases with ⟨h1, _, _⟩ | ⟨_, _, rfl⟩ | ⟨h3, _, _⟩ | ⟨_, hne2, _, _, _⟩
              · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaComputeOutIdx, dC3, dC8] at hpc_eq h1 <;> omega
              · have hrecv : ∀ k : Fin 4, cfg.mem.cell (srcRecvSplitsCell d k) = .of .int (Int.ofNat (p.count k d)) := by
                  intro k
                  apply hinv.mem_recvSplits k d
                  cases mode <;> simp [isPosMode] at hpos
                  · have hc3 : .metaFire d metaC3VerIdx ∈ tags := (hpc_r.2.2 metaC3VerIdx).mpr (by rw [← hpc_eq]; simp [metaComputeOutIdx, metaC3VerIdx, dC3, dC8])
                    exact hinv.c3_ver_complete rfl d hc3 k 0
                  · have hc3 : .metaFire d (metaC3SplitIdx k 0) ∈ tags := (hpc_r.2.2 (metaC3SplitIdx k 0)).mpr (by have := k.isLt; rw [← hpc_eq]; simp [metaComputeOutIdx, metaC3SplitIdx, dC3, dC8]; omega)
                    exact hinv.c3_split_complete rfl d k 0 hc3
                exact ⟨srcComputeOutMetaState_outSplits p d s cfg.mem hrecv,
                       srcComputeOutMetaState_outOff p d s cfg.mem hrecv⟩
              · cases mode <;> simp [isPosMode] at hpos <;> simp [metaComputeOutIdx, metaLocalCopyIdx, dC14, dC3, dC8] at hpc_eq h3 <;> omega
              · exact absurd hpc_eq.symm hne2
          mem_hop1Data := fun s d hd k hk => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ h => by simp [srcTransferCell, srcInOffCell] at h)
              (fun _ h => by simp [srcTransferCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcTransferCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcTransferCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcTransferCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop1Data s d hd k hk
          mem_hop1Split := fun s tn idx hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ h => by simp [srcRelaySplitsCell, srcInOffCell] at h)
              (fun _ h => by simp [srcRelaySplitsCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcRelaySplitsCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcRelaySplitsCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcRelaySplitsCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop1Split s tn idx hd
          mem_hop1Off := fun s tn idx hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ h => by simp [srcRelayOffCell, srcInOffCell] at h)
              (fun _ h => by simp [srcRelayOffCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcRelayOffCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcRelayOffCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcRelayOffCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop1Off s tn idx hd
          mem_hop2Fwd := fun rl sn idx hd k hk => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ h => by simp [srcFwdBufCell, srcInOffCell] at h)
              (fun _ h => by simp [srcFwdBufCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcFwdBufCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcFwdBufCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcFwdBufCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop2Fwd rl sn idx hd k hk
          mem_output_meta := fun d hm s hlr k hk => by
            simp only [List.mem_append, List.mem_singleton, SrcHistTag.metaSeg.injEq] at hm
            rcases hm with hm | ⟨rfl, hpc_eq⟩
            · have hne_r : d ≠ r ∨ pc ≠ metaLocalCopyIdx mode := by
                by_contra hcon; push Not at hcon; rcases hcon with ⟨rfl, rfl⟩; exact hfresh hm
              have hcell_eq : mem.cell (p.outputDataCell s d k) = cfg.mem.cell (p.outputDataCell s d k) := by
                rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨hl, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
                · apply srcBuildMetaState_cell_of_ne <;> (intro _ h; simp [Params.outputDataCell, outputCell, srcInOffCell, srcPerNodeOffCell] at h)
                · apply srcComputeOutMetaState_cell_of_ne <;> (intro _ h; simp [Params.outputDataCell, outputCell, srcOutSplitsCell, srcOutOffCell] at h)
                · have hne : d ≠ r := hne_r.resolve_right (fun h => h hl)
                  apply srcLocalCopyState_cell_of_ne; intro _ _ _ _ h
                  simp [Params.outputDataCell, outputCell] at h
                  exact hne (Fin.ext h.1)
                · rfl
              rw [hcell_eq]; exact hinv.mem_output_meta d hm s hlr k hk
            · rcases hseg_cases with ⟨h1, _, _⟩ | ⟨h2, _, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, hne3, _, _⟩
              · cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaLocalCopyIdx, dC14, dC3, dC8] at hpc_eq h1 <;> omega
              · cases mode <;> simp [isPosMode] at hpos <;> simp [metaComputeOutIdx, metaLocalCopyIdx, dC14, dC3, dC8] at hpc_eq h2 <;> omega
              · have hs_eq : s = rankOf (nodeOf s) 0 := by rw [← hlr, rankOf_nodeOf_localRankOf]
                rw [hs_eq] at hk ⊢
                rw [srcLocalCopyState_output p d (nodeOf s) 0 k hk cfg.mem]
                have hc12 : .metaFire d (metaC12WaitIdx mode 0) ∈ tags :=
                  (hpc_r.2.2 (metaC12WaitIdx mode 0)).mpr (by rw [← hpc_eq]; cases mode <;> simp [isPosMode] at hpos <;> simp [metaLocalCopyIdx, metaC12WaitIdx, dC14, dC3, dC8])
                have hsig := hinv.c12_complete_meta d 0 hc12
                have hq : .metaFire (rankOf (nodeOf d) 0) (metaC11QuietIdx mode) ∈ tags :=
                  hinv.metaFire_mono (by have := (localRankOf d).isLt; cases mode <;> simp [isPosMode] at hpos <;> simp [metaC11QuietIdx, metaC11SigIdx, dC3, dC8] <;> omega) hsig
                have hdel := hinv.hop2_quiet_complete (rankOf (nodeOf d) 0) hq (nodeOf s) (localRankOf d)
                have hfwd := hinv.mem_hop2Fwd (rankOf (nodeOf d) 0) (nodeOf s) (localRankOf d) hdel k
                simpa [nodeOf_rankOf, localRankOf_rankOf, rankOf_nodeOf_localRankOf] using hfwd (by simpa [nodeOf_rankOf, localRankOf_rankOf, rankOf_nodeOf_localRankOf] using hk)
              · exact absurd hpc_eq.symm hne3
          mem_output_push := fun d hm s hlr k hk => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ h => by simp [Params.outputDataCell, outputCell, srcInOffCell] at h)
              (fun _ h => by simp [Params.outputDataCell, outputCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [Params.outputDataCell, outputCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [Params.outputDataCell, outputCell, srcOutOffCell] at h)
              (fun s' hlr' k' hk' => by
                by_cases hdr : d = r
                · subst hdr; exact outputDataCell_disjoint_lr hk hk' (by rw [hlr, hlr']; decide)
                · intro h; simp [Params.outputDataCell, outputCell] at h; exact hdr (Fin.ext h.1))]
            exact hinv.mem_output_push d hm s hlr k hk
          mem_sig_meta := fun d hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ h => by simp [srcMetaSigCell, srcSigPadCell, srcInOffCell] at h)
              (fun _ h => by simp [srcMetaSigCell, srcSigPadCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcMetaSigCell, srcSigPadCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcMetaSigCell, srcSigPadCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcMetaSigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            have hdc : delivMetaCount (tags ++ [.metaSeg r pc]) d = delivMetaCount tags d := by
              rw [delivMetaCount, countP_append_singleton]; rfl
            rw [hdc]; exact hinv.mem_sig_meta d hm
          mem_sig_relay := fun rl sn hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ h => by simp [srcRelaySigCell, srcSigPadCell, srcInOffCell] at h)
              (fun _ h => by simp [srcRelaySigCell, srcSigPadCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcRelaySigCell, srcSigPadCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcRelaySigCell, srcSigPadCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcRelaySigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_relay rl sn hm
          mem_sig_fwd := fun d lr hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ h => by simp [srcFwdSigCell, srcSigPadCell, srcInOffCell] at h)
              (fun _ h => by simp [srcFwdSigCell, srcSigPadCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcFwdSigCell, srcSigPadCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcFwdSigCell, srcSigPadCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcFwdSigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_fwd d lr hm
          mem_sig_splitMeta := fun hsm d s k hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ h => by simp [srcSplitMetaSigCell, srcSigPadCell, srcInOffCell] at h)
              (fun _ h => by simp [srcSplitMetaSigCell, srcSigPadCell, srcPerNodeOffCell] at h)
              (fun _ h => by simp [srcSplitMetaSigCell, srcSigPadCell, srcOutSplitsCell] at h)
              (fun _ h => by simp [srcSplitMetaSigCell, srcSigPadCell, srcOutOffCell] at h)
              (fun _ _ _ _ h => by simp [srcSplitMetaSigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_splitMeta hsm d s k hm
          mem_frame := fun q hnw => by
            rw [hcell_other q
              (fun d h => hnw (Or.inl ⟨r, d, Or.inl h⟩))
              (fun d h => hnw (Or.inl ⟨r, d, Or.inr (Or.inl h)⟩))
              (fun s h => hnw (Or.inl ⟨r, s, Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))⟩))
              (fun s h => hnw (Or.inl ⟨r, s, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))⟩))
              (fun s _ k hk h => hnw (Or.inr (Or.inr (Or.inr ⟨s, r, k, hk, Or.inr (Or.inr h)⟩))))]
            exact hinv.mem_frame q hnw }
    · -- pushCta r
      have ha : a = pushCta r := agentRole_eq_false hrole
      subst ha
      have hplan_def : srcPushPlan mode p r srcDefaultBlockState = srcPushExplicitPlan mode p r :=
        srcPushPlan_eq_explicit mode p r srcDefaultBlockState
      have hplan_mem : srcPushPlan mode p r (cfg.mem.view (pushCta r)) = srcPushExplicitPlan mode p r :=
        srcPushPlan_eq_explicit mode p r (cfg.mem.view (pushCta r))
      have hseg_eq : seg = ((srcPushExplicitPlan mode p r)[pc]?.map (·.seg)).getD (srcNoopSeg (pushCta r)) := by
        simpa [sourceSliceLaunch, hrole, hplan_def] using hcode
      have hpc_r : pc ≤ pushLen mode ∧
          (∀ m, .pushSeg r m ∈ tags ↔ m < pc) ∧ (∀ m, .pushFire r m ∈ tags ↔ m < pc) := by
        rcases hinv.pc_push r with ⟨n, hn, hpc, hps, hpf⟩ | ⟨_, _, _, _, hpc, _, _⟩ | ⟨hpc, _, _⟩
        · rw [hatPC] at hpc; cases hpc; exact ⟨hn, hps, hpf⟩
        · rw [hatPC] at hpc; cases hpc
        · rw [hatPC] at hpc; cases hpc
      have hfresh : .pushSeg r pc ∉ tags := fun hm => Nat.lt_irrefl pc ((hpc_r.2.1 pc).mp hm)
      have hnext_eq : ((sourceSliceLaunch mode reach p w).program (pushCta r)).next pc cfg.mem =
          match (srcPushExplicitPlan mode p r)[pc]? with
          | some st => .emitGroup st.emit [] (fun _ => pc + 1)
          | none => .finish := by
        simp only [sourceSliceLaunch, hrole, hplan_mem]; rfl
      have hseg_cases :
          (pc = pushLocalCopyIdx mode ∧ seg = srcLocalCopySeg p r 1 ∧ mem = srcLocalCopyState p r 1 cfg.mem) ∨
          (pc ≠ pushLocalCopyIdx mode ∧ seg = srcNoopSeg (pushCta r) ∧ mem = cfg.mem) := by
        cases hget : (srcPushExplicitPlan mode p r)[pc]? with
        | none =>
          have hlen := srcPushExplicitPlan_length_pos hpos p r
          have hpc_ge : pushLen mode ≤ pc := by have := List.getElem?_eq_none_iff.mp hget; omega
          have hne : pc ≠ pushLocalCopyIdx mode := by cases mode <;> simp [isPosMode] at hpos <;> simp [pushLen, pushLocalCopyIdx, dPush] at hpc_ge ⊢ <;> omega
          have hs : seg = srcNoopSeg (pushCta r) := by simpa [hget] using hseg_eq
          have hm : mem = cfg.mem := by rw [hs] at hrun; simp [srcNoopSeg] at hrun; exact hrun.symm
          exact Or.inr ⟨hne, hs, hm⟩
        | some st =>
          have hs : seg = st.seg := by simpa [hget] using hseg_eq
          have hcl := pushExplicit_seg_classify hpos p r hget
          by_cases h1 : pc = pushLocalCopyIdx mode
          · have hst := hcl.1 h1
            have hm : mem = srcLocalCopyState p r 1 cfg.mem := by rw [hs, hst] at hrun; simp [srcLocalCopySeg] at hrun; exact hrun.symm
            exact Or.inl ⟨h1, hs.trans hst, hm⟩
          · have hst := hcl.2 h1
            have hm : mem = cfg.mem := by rw [hs, hst] at hrun; simp [srcNoopSeg] at hrun; exact hrun.symm
            exact Or.inr ⟨h1, hs.trans hst, hm⟩
      have hcell_other : ∀ q,
          (∀ s, localRankOf s = 1 → ∀ k < p.count s r * p.H, q ≠ p.outputDataCell s r k) →
          mem.cell q = cfg.mem.cell q := by
        intro q h5
        rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩
        · exact srcLocalCopyState_cell_of_ne h5
        · rfl
      refine ⟨.pushSeg r pc, ?_⟩
      refine
        { numPids_ok := fun r' => by
            rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩
            · rw [srcLocalCopyState_numPids]; exact hinv.numPids_ok r'
            · exact hinv.numPids_ok r'
          tags_len := by simp [hinv.tags_len]
          tags_nodup := nodup_append_singleton hinv.tags_nodup hfresh
          tags_match := fun i tag occ hti hhi => by
            rcases getElem?_append_cases' hti with ⟨hi, hti'⟩ | ⟨rfl, rfl⟩
            · have hi' : i < cfg.history.length := hinv.tags_len ▸ hi
              rw [List.getElem?_append_left hi'] at hhi
              exact tagMatchesOcc_append (hinv.tags_match i tag occ hti' hhi)
            · rw [hinv.tags_len, List.getElem?_append_right (Nat.le_refl _)] at hhi
              simp at hhi; subst hhi
              refine ⟨seg.reads cfg.mem, seg.writes cfg.mem, rfl, ?_, ?_⟩
              · intro hnop; rw [hseg_eq.trans hnop]; exact ⟨rfl, rfl⟩
              · intro h1 σ
                rcases hseg_cases with ⟨_, hs, _⟩ | ⟨hne, _, _⟩
                · rw [hs]; exact ⟨rfl, rfl⟩
                · exact absurd h1 hne
          pc_inactive := fun b hb => by
            have hne : b ≠ pushCta r := fun h => by subst h; simp [agentRole_pushCta] at hb
            simp [Function.update_of_ne hne, hinv.pc_inactive b hb]
          pc_meta := fun r' => by
            dsimp only
            have hne : metaCta r' ≠ pushCta r := (pushCta_ne_metaCta r r').symm
            rw [Function.update_of_ne hne]
            rcases hinv.pc_meta r' with ⟨n, hn, hpc, hms, hmf⟩ | ⟨n, hn, st, hst, hpc, hms, hmf⟩ | ⟨hpc, hms, hmf⟩
            · exact Or.inl ⟨n, hn, hpc, fun m => by simp [hms m], fun m => by simp [hmf m]⟩
            · exact Or.inr (Or.inl ⟨n, hn, st, hst, hpc, fun m => by simp [hms m], fun m => by simp [hmf m]⟩)
            · exact Or.inr (Or.inr ⟨hpc, fun m => by simp [hms m], fun m => by simp [hmf m]⟩)
          pc_push := fun r' => by
            dsimp only
            by_cases hrr : r' = r
            · subst hrr
              rw [Function.update_self, hnext_eq]
              cases hget : (srcPushExplicitPlan mode p r')[pc]? with
              | some st =>
                have hlt : pc < pushLen mode := by
                  have := (List.getElem?_eq_some_iff.mp hget).1
                  rwa [srcPushExplicitPlan_length_pos hpos p r'] at this
                exact Or.inr (Or.inl ⟨pc, hlt, st, hget, rfl,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.1 m, SrcHistTag.pushSeg.injEq, true_and]; omega,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.2 m, reduceCtorEq, or_false]⟩)
              | none =>
                have hpc_eq : pc = pushLen mode := by
                  have := List.getElem?_eq_none_iff.mp hget
                  rw [srcPushExplicitPlan_length_pos hpos p r'] at this
                  omega
                exact Or.inr (Or.inr ⟨rfl,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.1 m, SrcHistTag.pushSeg.injEq, true_and]; omega,
                  fun m => by simp only [List.mem_append, List.mem_singleton, hpc_r.2.2 m, reduceCtorEq, or_false]; omega⟩)
            · have hne : pushCta r' ≠ pushCta r := fun h => hrr (pushCta_inj h)
              rw [Function.update_of_ne hne]
              rcases hinv.pc_push r' with ⟨n, hn, hpc, hps, hpf⟩ | ⟨n, hn, st, hst, hpc, hps, hpf⟩ | ⟨hpc, hps, hpf⟩
              · exact Or.inl ⟨n, hn, hpc, fun m => by simp [hps m, hrr], fun m => by simp [hpf m]⟩
              · exact Or.inr (Or.inl ⟨n, hn, st, hst, hpc, fun m => by simp [hps m, hrr], fun m => by simp [hpf m]⟩)
              · exact Or.inr (Or.inr ⟨hpc, fun m => by simp [hps m, hrr], fun m => by simp [hpf m]⟩)
          po_order := po_order_append_prog hinv.po_order (a₀ := pushCta r) (k₀ := 2 * pc) rfl (by
            intro t ht k hk
            cases t with
            | pushSeg r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              rcases hk with ⟨heq, rfl⟩
              have := pushCta_inj heq; subst this
              have := (hpc_r.2.1 m).mp ht; omega
            | pushFire r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              rcases hk with ⟨heq, rfl⟩
              have := pushCta_inj heq; subst this
              have := (hpc_r.2.2 m).mp ht; omega
            | metaSeg r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              exact absurd hk.1.symm (pushCta_ne_metaCta r r')
            | metaFire r' m =>
              simp only [SrcHistTag.progOrd, Option.some.injEq, Prod.mk.injEq] at hk
              exact absurd hk.1.symm (pushCta_ne_metaCta r r')
            | deliv _ => simp [SrcHistTag.progOrd] at hk)
          pending_ok := fun o ho => by
            obtain ⟨t, h1, h2, h3, h4, h5⟩ := hinv.pending_ok o ho
            have hlt := (List.getElem?_eq_some_iff.mp h4).1
            exact ⟨t, h1, h2, h3, by rw [List.getElem?_append_left hlt]; exact h4, by simp [h5]⟩
          pending_nodup_start := hinv.pending_nodup_start
          pending_balance := fun trf => by rw [htr_eq]; exact hinv.pending_balance trf
          fire_implies_pending_or_deliv := fun t i hi => by
            rcases getElem?_append_cases' hi with ⟨_, hi'⟩ | ⟨_, heq⟩
            · rcases hinv.fire_implies_pending_or_deliv t i hi' with hp | hd
              · exact Or.inl hp
              · exact Or.inr (List.mem_append_left _ hd)
            · cases t <;> simp [SrcTxTag.fireTag] at heq
          deliv_after_fire := fun t i j hi hj => by
            rcases getElem?_append_cases' hi with ⟨_, hi'⟩ | ⟨_, heq⟩
            · rcases getElem?_append_cases' hj with ⟨_, hj'⟩ | ⟨_, heq'⟩
              · exact hinv.deliv_after_fire t i j hi' hj'
              · simp at heq'
            · cases t <;> simp [SrcTxTag.fireTag] at heq
          deliv_implies_fire := fun t ht => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at ht
            exact List.mem_append_left _ (hinv.deliv_implies_fire t ht)
          cnt_peBar := by rw [htr_eq, countP_append_singleton]; simp [isPeBarBump, hinv.cnt_peBar]
          cnt_gridBar := fun r' => by rw [htr_eq, countP_append_singleton]; simp [isGridBarBump, hinv.cnt_gridBar r']
          cnt_delivPush := fun r' => by rw [htr_eq, delivPushCount, countP_append_singleton]; simpa [delivPushCount] using hinv.cnt_delivPush r'
          cnt_delivMeta := fun r' => by rw [htr_eq, delivMetaHop2Count, countP_append_singleton]; simpa [delivMetaHop2Count] using hinv.cnt_delivMeta r'
          peBar1_complete := fun r' h s => (causal_append_of_ne (fun hm => hinv.peBar1_complete r' hm s) (hinv.peBar1_causal r' s) hfresh (by simp)).1 h
          peBar1_causal := fun r' s i j hi hj => (causal_append_of_ne (fun hm => hinv.peBar1_complete r' hm s) (hinv.peBar1_causal r' s) hfresh (by simp)).2 i j hi hj
          gr1_complete_meta := fun r' h => (causal_append_of_ne (hinv.gr1_complete_meta r') (hinv.gr1_causal_meta r') hfresh (by simp)).1 h
          gr1_causal_meta := fun r' i j hi hj => (causal_append_of_ne (hinv.gr1_complete_meta r') (hinv.gr1_causal_meta r') hfresh (by simp)).2 i j hi hj
          gr1_complete_push := fun r' h => (causal_append_of_ne (hinv.gr1_complete_push r') (hinv.gr1_causal_push r') hfresh (by simp)).1 h
          gr1_causal_push := fun r' i j hi hj => (causal_append_of_ne (hinv.gr1_complete_push r') (hinv.gr1_causal_push r') hfresh (by simp)).2 i j hi hj
          c3_ver_complete := fun hm d h s k => (causal_append_of_ne (fun h' => hinv.c3_ver_complete hm d h' s k) (hinv.c3_ver_causal hm d s k) hfresh (by simp)).1 h
          c3_ver_causal := fun hm d s k i j hi hj => (causal_append_of_ne (fun h' => hinv.c3_ver_complete hm d h' s k) (hinv.c3_ver_causal hm d s k) hfresh (by simp)).2 i j hi hj
          c3_split_complete := fun hm d s k h => (causal_append_of_ne (hinv.c3_split_complete hm d s k) (hinv.c3_split_causal hm d s k) hfresh (by simp)).1 h
          c3_split_causal := fun hm d s k i j hi hj => (causal_append_of_ne (hinv.c3_split_complete hm d s k) (hinv.c3_split_causal hm d s k) hfresh (by simp)).2 i j hi hj
          hop1_quiet_complete := fun s tn h => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at h
            have hc := hinv.hop1_quiet_complete s tn h
            exact ⟨fun d => List.mem_append_left _ (hc.1 d),
              fun tn' idx => ⟨List.mem_append_left _ (hc.2 tn' idx).1, List.mem_append_left _ (hc.2 tn' idx).2⟩⟩
          hop1_quiet_causal := fun s tn t i j hown hi hj => by
            have hcomp : .pushFire s (pushTailQuietIdx tn) ∈ tags → .deliv t ∈ tags := fun hq => by
              cases t with
              | hop1Data s' d =>
                have : s' = s := pushCta_inj hown; subst s'; exact (hinv.hop1_quiet_complete s tn hq).1 d
              | hop1Split s' tn' idx =>
                have : s' = s := pushCta_inj hown; subst s'; exact ((hinv.hop1_quiet_complete s tn hq).2 tn' idx).1
              | hop1Off s' tn' idx =>
                have : s' = s := pushCta_inj hown; subst s'; exact ((hinv.hop1_quiet_complete s tn hq).2 tn' idx).2
              | metaTx s' _ _ => exact absurd hown (by simp [SrcTxTag.owner, metaWarp, pushCta])
              | hop2Fwd rl _ _ => exact absurd hown (by simp [SrcTxTag.owner, metaCta, pushCta])
            exact (causal_append_of_ne hcomp (fun i' j' => hinv.hop1_quiet_causal s tn t i' j' hown) hfresh (by simp)).2 i j hi hj
          c4_complete := fun rl sn h => (causal_append_of_ne (hinv.c4_complete rl sn) (hinv.c4_causal rl sn) hfresh (by simp)).1 h
          c4_causal := fun rl sn i j hi hj => (causal_append_of_ne (hinv.c4_complete rl sn) (hinv.c4_causal rl sn) hfresh (by simp)).2 i j hi hj
          hop2_quiet_complete := fun rl h sn idx => (causal_append_of_ne (fun h' => hinv.hop2_quiet_complete rl h' sn idx) (hinv.hop2_quiet_causal rl sn idx) hfresh (by simp)).1 h
          hop2_quiet_causal := fun rl sn idx i j hi hj => (causal_append_of_ne (fun h' => hinv.hop2_quiet_complete rl h' sn idx) (hinv.hop2_quiet_causal rl sn idx) hfresh (by simp)).2 i j hi hj
          gr2_complete_push := fun r' h => (causal_append_of_ne (hinv.gr2_complete_push r') (hinv.gr2_causal_push r') hfresh (by simp)).1 h
          gr2_causal_push := fun r' i j hi hj => (causal_append_of_ne (hinv.gr2_complete_push r') (hinv.gr2_causal_push r') hfresh (by simp)).2 i j hi hj
          c12_complete_meta := fun d lr h => (causal_append_of_ne (hinv.c12_complete_meta d lr) (hinv.c12_causal_meta d lr) hfresh (by simp)).1 h
          c12_causal_meta := fun d lr i j hi hj => (causal_append_of_ne (hinv.c12_complete_meta d lr) (hinv.c12_causal_meta d lr) hfresh (by simp)).2 i j hi hj
          c12_complete_push := fun d lr h => (causal_append_of_ne (hinv.c12_complete_push d lr) (hinv.c12_causal_push d lr) hfresh (by simp)).1 h
          c12_causal_push := fun d lr i j hi hj => (causal_append_of_ne (hinv.c12_complete_push d lr) (hinv.c12_causal_push d lr) hfresh (by simp)).2 i j hi hj
          mem_inSplits := fun s d => by
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcInSplitsCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_inSplits s d
          mem_input := fun s d k hk => by
            rw [hcell_other _ (fun _ _ _ _ h => by simp [Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_input s d k hk
          mem_buildMeta := fun r' d hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcInOffCell, Params.outputDataCell, outputCell] at h),
                hcell_other _ (fun _ _ _ _ h => by simp [srcPerNodeOffCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_buildMeta r' d hm
          mem_recvSplits := fun s d hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcRecvSplitsCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_recvSplits s d hd
          mem_recvOff := fun s d hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcRecvOffCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_recvOff s d hd
          mem_outMeta := fun d s hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcOutSplitsCell, Params.outputDataCell, outputCell] at h),
                hcell_other _ (fun _ _ _ _ h => by simp [srcOutOffCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_outMeta d s hm
          mem_hop1Data := fun s d hd k hk => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcTransferCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop1Data s d hd k hk
          mem_hop1Split := fun s tn idx hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcRelaySplitsCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop1Split s tn idx hd
          mem_hop1Off := fun s tn idx hd => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcRelayOffCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop1Off s tn idx hd
          mem_hop2Fwd := fun rl sn idx hd k hk => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hd
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcFwdBufCell, Params.outputDataCell, outputCell] at h)]
            exact hinv.mem_hop2Fwd rl sn idx hd k hk
          mem_output_meta := fun d hm s hlr k hk => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun s' hlr' k' hk' => by
              by_cases hdr : d = r
              · subst hdr; exact outputDataCell_disjoint_lr hk hk' (by rw [hlr, hlr']; decide)
              · intro h; simp [Params.outputDataCell, outputCell] at h; exact hdr (Fin.ext h.1))]
            exact hinv.mem_output_meta d hm s hlr k hk
          mem_output_push := fun d hm s hlr k hk => by
            simp only [List.mem_append, List.mem_singleton, SrcHistTag.pushSeg.injEq] at hm
            rcases hm with hm | ⟨rfl, hpc_eq⟩
            · have hne_r : d ≠ r ∨ pc ≠ pushLocalCopyIdx mode := by
                by_contra hcon; push Not at hcon; rcases hcon with ⟨rfl, rfl⟩; exact hfresh hm
              have hcell_eq : mem.cell (p.outputDataCell s d k) = cfg.mem.cell (p.outputDataCell s d k) := by
                rcases hseg_cases with ⟨hl, _, rfl⟩ | ⟨_, _, rfl⟩
                · have hne : d ≠ r := hne_r.resolve_right (fun h => h hl)
                  apply srcLocalCopyState_cell_of_ne; intro _ _ _ _ h
                  simp [Params.outputDataCell, outputCell] at h
                  exact hne (Fin.ext h.1)
                · rfl
              rw [hcell_eq]; exact hinv.mem_output_push d hm s hlr k hk
            · rcases hseg_cases with ⟨_, _, rfl⟩ | ⟨hne, _, _⟩
              · have hs_eq : s = rankOf (nodeOf s) 1 := by rw [← hlr, rankOf_nodeOf_localRankOf]
                rw [hs_eq] at hk ⊢
                rw [srcLocalCopyState_output p d (nodeOf s) 1 k hk cfg.mem]
                have hc12 : .pushFire d (pushC12WaitIdx 1) ∈ tags :=
                  (hpc_r.2.2 (pushC12WaitIdx 1)).mpr (by rw [← hpc_eq]; cases mode <;> simp [isPosMode] at hpos <;> simp [pushLocalCopyIdx, pushC12WaitIdx, dPush])
                have hsig := hinv.c12_complete_push d 1 hc12
                have hq : .metaFire (rankOf (nodeOf d) 1) (metaC11QuietIdx mode) ∈ tags :=
                  hinv.metaFire_mono (by have := (localRankOf d).isLt; cases mode <;> simp [isPosMode] at hpos <;> simp [metaC11QuietIdx, metaC11SigIdx, dC3, dC8] <;> omega) hsig
                have hdel := hinv.hop2_quiet_complete (rankOf (nodeOf d) 1) hq (nodeOf s) (localRankOf d)
                have hfwd := hinv.mem_hop2Fwd (rankOf (nodeOf d) 1) (nodeOf s) (localRankOf d) hdel k
                simpa [nodeOf_rankOf, localRankOf_rankOf, rankOf_nodeOf_localRankOf] using hfwd (by simpa [nodeOf_rankOf, localRankOf_rankOf, rankOf_nodeOf_localRankOf] using hk)
              · exact absurd hpc_eq.symm hne
          mem_sig_meta := fun d hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcMetaSigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            have hdc : delivMetaCount (tags ++ [.pushSeg r pc]) d = delivMetaCount tags d := by
              rw [delivMetaCount, countP_append_singleton]; rfl
            rw [hdc]; exact hinv.mem_sig_meta d hm
          mem_sig_relay := fun rl sn hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcRelaySigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_relay rl sn hm
          mem_sig_fwd := fun d lr hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcFwdSigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_fwd d lr hm
          mem_sig_splitMeta := fun hsm d s k hm => by
            simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
            rw [hcell_other _ (fun _ _ _ _ h => by simp [srcSplitMetaSigCell, srcSigPadCell, Params.outputDataCell, outputCell] at h)]
            simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_splitMeta hsm d s k hm
          mem_frame := fun q hnw => by
            rw [hcell_other q (fun s _ k hk h => hnw (Or.inr (Or.inr (Or.inr ⟨s, r, k, hk, Or.inr (Or.inr h)⟩))))]
            exact hinv.mem_frame q hnw }

/-- Split `isGridBarBump` count into `metaCta r` and `pushCta r` contributions (allows the
sibling CTA to advance into round 2 while the current CTA is still at round 1!). -/
private theorem gridBar_count_split {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    {tags : List SrcHistTag} (hnd : tags.Nodup) (r : Fin 4) :
    let mCnt := tags.countP fun t => match t with
      | .metaFire r' n => decide (r' = r ∧ (n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode))
      | _ => Bool.false
    let pCnt := tags.countP fun t => match t with
      | .pushFire r' n => decide (r' = r ∧ (n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode))
      | _ => Bool.false
    tags.countP (isGridBarBump mode r) = mCnt + pCnt ∧
    (.metaFire r (metaGr2BumpIdx mode) ∉ tags → .metaFire r (metaGr3BumpIdx mode) ∉ tags → mCnt ≤ 1) ∧
    (.pushFire r pushGr2BumpIdx ∉ tags → .pushFire r (pushGr3BumpIdx mode) ∉ tags → pCnt ≤ 1) ∧
    (.pushFire r (pushGr3BumpIdx mode) ∉ tags → pCnt ≤ 2) ∧
    (0 < pCnt → .pushFire r pushGr1BumpIdx ∈ tags ∨ .pushFire r pushGr2BumpIdx ∈ tags ∨ .pushFire r (pushGr3BumpIdx mode) ∈ tags) ∧
    (0 < mCnt → .metaFire r (metaGr1BumpIdx mode) ∈ tags ∨ .metaFire r (metaGr2BumpIdx mode) ∈ tags ∨ .metaFire r (metaGr3BumpIdx mode) ∈ tags) ∧
    (2 ≤ mCnt → .metaFire r (metaGr2BumpIdx mode) ∈ tags ∨ .metaFire r (metaGr3BumpIdx mode) ∈ tags) := by
  dsimp only
  have hadd : ∀ xs : List SrcHistTag,
      xs.countP (isGridBarBump mode r) =
      (xs.countP fun t => match t with
        | .metaFire r' n => decide (r' = r ∧ (n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode))
        | _ => Bool.false) +
      (xs.countP fun t => match t with
        | .pushFire r' n => decide (r' = r ∧ (n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode))
        | _ => Bool.false) := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x rest ih =>
      simp only [List.countP_cons, ih]
      cases x with
      | metaFire r' n =>
        simp only [isGridBarBump, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        by_cases hcond : r' = r ∧ (n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode)
        · simp [hcond]; omega
        · simp [hcond]
      | pushFire r' n =>
        simp only [isGridBarBump, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        by_cases hcond : r' = r ∧ (n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode)
        · simp [hcond]; omega
        · simp [hcond]
      | _ => simp [isGridBarBump]
  refine ⟨hadd tags, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro hm2 hm3
    have h := countP_le_of_subset_nodup (all := [.metaFire r (metaGr1BumpIdx mode)]) hnd (List.nodup_singleton _)
      (P := fun t => match t with
        | .metaFire r' n => decide (r' = r ∧ (n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode))
        | _ => Bool.false)
      (by
        intro x hx hp
        cases x with
        | metaFire r' n =>
          simp only [decide_eq_true_eq] at hp
          rcases hp with ⟨rfl, rfl | rfl | rfl⟩
          · simp
          · exact absurd hx hm2
          · exact absurd hx hm3
        | _ => simp at hp)
    exact h.1
  · intro hp2 hp3
    have h := countP_le_of_subset_nodup (all := [.pushFire r pushGr1BumpIdx]) hnd (List.nodup_singleton _)
      (P := fun t => match t with
        | .pushFire r' n => decide (r' = r ∧ (n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode))
        | _ => Bool.false)
      (by
        intro x hx hp
        cases x with
        | pushFire r' n =>
          simp only [decide_eq_true_eq] at hp
          rcases hp with ⟨rfl, rfl | rfl | rfl⟩
          · simp
          · exact absurd hx hp2
          · exact absurd hx hp3
        | _ => simp at hp)
    exact h.1
  · intro hp3
    have h := countP_le_of_subset_nodup (all := [.pushFire r pushGr1BumpIdx, .pushFire r pushGr2BumpIdx]) hnd
      (by simp [pushGr1BumpIdx, pushGr2BumpIdx])
      (P := fun t => match t with
        | .pushFire r' n => decide (r' = r ∧ (n = pushGr1BumpIdx ∨ n = pushGr2BumpIdx ∨ n = pushGr3BumpIdx mode))
        | _ => Bool.false)
      (by
        intro x hx hp
        cases x with
        | pushFire r' n =>
          simp only [decide_eq_true_eq] at hp
          rcases hp with ⟨rfl, rfl | rfl | rfl⟩
          · simp
          · simp
          · exact absurd hx hp3
        | _ => simp at hp)
    exact h.1
  · intro hpos_p
    obtain ⟨x, hx, hp⟩ := List.countP_pos_iff.mp hpos_p
    cases x with
    | pushFire r' n =>
      simp only [decide_eq_true_eq] at hp
      rcases hp with ⟨rfl, rfl | rfl | rfl⟩
      · exact Or.inl hx
      · exact Or.inr (Or.inl hx)
      · exact Or.inr (Or.inr hx)
    | _ => simp at hp
  · intro hpos_m
    obtain ⟨x, hx, hp⟩ := List.countP_pos_iff.mp hpos_m
    cases x with
    | metaFire r' n =>
      simp only [decide_eq_true_eq] at hp
      rcases hp with ⟨rfl, rfl | rfl | rfl⟩
      · exact Or.inl hx
      · exact Or.inr (Or.inl hx)
      · exact Or.inr (Or.inr hx)
    | _ => simp at hp
  · intro hge2
    by_contra hcon
    push Not at hcon
    have h := countP_le_of_subset_nodup (all := [.metaFire r (metaGr1BumpIdx mode)]) hnd (List.nodup_singleton _)
      (P := fun t => match t with
        | .metaFire r' n => decide (r' = r ∧ (n = metaGr1BumpIdx mode ∨ n = metaGr2BumpIdx mode ∨ n = metaGr3BumpIdx mode))
        | _ => Bool.false)
      (by
        intro x hx hp
        cases x with
        | metaFire r' n =>
          simp only [decide_eq_true_eq] at hp
          rcases hp with ⟨rfl, rfl | rfl | rfl⟩
          · simp
          · exact absurd hx hcon.1
          · exact absurd hx hcon.2
        | _ => simp at hp)
    have hle : _ ≤ 1 := h.1
    omega

/-- Helper: `step.deliver` preserves `SrcInv` (appending `.deliv t`). -/
theorem srcInv_step_deliver {mode : SourceLaunchMode} (hpos : isPosMode mode = Bool.true)
    {reach : ShmemReach} {p : Params} {sm sb dm : Nat} (host : D3HostLaunch2x2 p sm sb dm)
    {w : CellWrites} {init : DistState} {tags : List SrcHistTag} {cfg : Config Nat}
    (hinv : SrcInv mode reach p w init tags cfg)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (hout : cfg.pending = pre ++ o :: post)
    (hbound : o.transfer.completion = some b)
    (hcnt : b.op = .add → cfg.count? (sourceSliceLaunch mode reach p w).initialCount b.counter = some old) :
    let cfg' : Config Nat :=
      { cfg with
        mem := deliverMemory w cfg.toMachine o b old
        pending := pre ++ post
        history := cfg.history ++ [.delivered o.owner o.transfer o.start] }
    ∃ t : SrcTxTag, SrcInv mode reach p w init (tags ++ [.deliv t]) cfg' := by
  have ho_mem : o ∈ cfg.pending := by rw [hout]; simp
  obtain ⟨t, hown, htrf, hval, hstart, hfresh⟩ := hinv.pending_ok o ho_mem
  have htr_eq : ({ cfg with
        mem := deliverMemory w cfg.toMachine o b old
        pending := pre ++ post
        history := cfg.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      cfg.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hnodup_rest : ((pre ++ post).map Outstanding.start).Nodup := by
    have hnd := hinv.pending_nodup_start
    rw [hout, List.map_append, List.map_cons, List.nodup_append] at hnd
    rw [List.map_append, List.nodup_append]
    refine ⟨hnd.1, (List.nodup_cons.mp hnd.2.1).2, fun a ha b hb => hnd.2.2 a ha b (List.mem_cons_of_mem _ hb)⟩
  have ho_not_in_rest : ∀ o' ∈ pre ++ post, o'.start ≠ o.start := by
    intro o' ho' heq
    have hnd := hinv.pending_nodup_start
    rw [hout, List.map_append, List.map_cons] at hnd
    simp only [List.mem_append] at ho'
    rcases ho' with hpre | hpost
    · have hmem : o.start ∈ pre.map Outstanding.start := heq ▸ List.mem_map_of_mem hpre
      exact (List.nodup_append.mp hnd).2.2 o.start hmem o.start (List.mem_cons_self ..) rfl
    · have hmem : o.start ∈ post.map Outstanding.start := heq ▸ List.mem_map_of_mem hpost
      exact (List.nodup_cons.mp (List.nodup_append.mp hnd).2.1).1 hmem
  have hfire_in : t.fireTag mode ∈ tags := List.mem_of_getElem? hstart
  -- Characterize `deliverMemory`
  let copied : DistState :=
    ((t.transfer mode p).dst.zip ((t.transfer mode p).src.map cfg.mem.cell)).foldl
      (fun acc (q, v) => w.put acc q v) cfg.mem
  have hmem_eq : deliverMemory w cfg.toMachine o b old = bumpMem w copied b old := by
    simp [deliverMemory, hval, htrf, copied]
  have hcopied_other : ∀ q, q ∉ (t.transfer mode p).dst → copied.cell q = cfg.mem.cell q :=
    fun q hq => foldl_put_cell_other w _ cfg.mem q (fun pv hpv heq => hq (heq ▸ (List.of_mem_zip hpv).1))
  -- Exact signal-word effect of `b`
  have hb_cases :
      (∃ s d k, t = .metaTx s d k ∧
        ((mode = .verbatim ∧ b = ⟨.word (srcMetaSigCell d), .add, 1, .shmem .release⟩ ∧
          old = delivMetaCount tags d) ∨
         (mode = .splitMeta ∧ b = ⟨.word (srcSplitMetaSigCell d s k), .add, 1, .shmem .release⟩ ∧
          old = 0))) ∨
      ((∃ s d, t = .hop1Data s d) ∨ (∃ s tn idx, t = .hop1Split s tn idx) ∨
        (∃ s tn idx, t = .hop1Off s tn idx) ∨ (∃ rl sn idx, t = .hop2Fwd rl sn idx)) ∧
      (∀ q, b.counter ≠ .word q) := by
    cases t with
    | metaTx s d k =>
      have hp1 : .metaFire s (metaPeBar1WaitIdx mode) ∈ tags :=
        hinv.metaFire_mono (by cases mode <;> simp [isPosMode] at hpos <;> simp [SrcTxTag.fireTag, metaExIdx, metaPeBar1WaitIdx, dC8] <;> omega) hfire_in
      have hc8 := hinv.c8_done_of_peBar1 hpos hp1 d
      left; refine ⟨s, d, k, rfl, ?_⟩
      cases mode <;> simp [isPosMode] at hpos
      · left
        have hbeq : b = ⟨.word (srcMetaSigCell d), .add, 1, .shmem .release⟩ := by
          rw [htrf] at hbound; simp only [SrcTxTag.transfer, srcMetaTransfer, reduceCtorEq, ↓reduceIte] at hbound
          split_ifs at hbound <;> cases hbound <;> rfl
        have hold : old = delivMetaCount tags d := by
          have hc := hcnt (by rw [hbeq])
          rw [hbeq] at hc
          simp only [Machine.count?, hinv.mem_sig_meta d hc8.1, ↓reduceIte] at hc
          simp only [MemCell.readAs, Option.some.injEq] at hc
          exact hc.symm
        exact ⟨rfl, hbeq, hold⟩
      · right
        have hbeq : b = ⟨.word (srcSplitMetaSigCell d s k), .add, 1, .shmem .release⟩ := by
          rw [htrf] at hbound; simp only [SrcTxTag.transfer, srcSplitMetaTransfer, ↓reduceIte] at hbound
          fin_cases k <;> simp at hbound <;> cases hbound <;> rfl
        have hold : old = 0 := by
          have hc := hcnt (by rw [hbeq])
          rw [hbeq] at hc
          have hsig := hinv.mem_sig_splitMeta rfl d s k (hc8.2.2.2 rfl s k)
          simp only [hfresh, ↓reduceIte] at hsig
          simp only [Machine.count?, hsig] at hc
          simp only [MemCell.readAs, Option.some.injEq] at hc
          exact hc.symm
        exact ⟨rfl, hbeq, hold⟩
    | hop1Data s d =>
      right; refine ⟨Or.inl ⟨s, d, rfl⟩, fun q => ?_⟩
      rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1DataTransfer] at hbound; subst hbound; simp
    | hop1Split s tn idx =>
      right; refine ⟨Or.inr (Or.inl ⟨s, tn, idx, rfl⟩), fun q => ?_⟩
      rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1SplitDescTransfer] at hbound; subst hbound; simp
    | hop1Off s tn idx =>
      right; refine ⟨Or.inr (Or.inr (Or.inl ⟨s, tn, idx, rfl⟩)), fun q => ?_⟩
      rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1OffDescTransfer] at hbound; subst hbound; simp
    | hop2Fwd rl sn idx =>
      right; refine ⟨Or.inr (Or.inr (Or.inr ⟨rl, sn, idx, rfl⟩)), fun q => ?_⟩
      rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop2FwdTransfer] at hbound; subst hbound; simp
  -- Non-signal cell preservation: any cell not in `t.dst` and not `b.counter` keeps its old value
  have hcell_other_nonSig : ∀ q, q ∉ (t.transfer mode p).dst → q.region ≠ "signal_pad" →
      (deliverMemory w cfg.toMachine o b old).cell q = cfg.mem.cell q := by
    intro q hq hreg
    rw [hmem_eq]
    rcases hb_cases with ⟨s, d, k, _, ⟨_, hbeq, _⟩ | ⟨_, hbeq, _⟩⟩ | ⟨_, hnw⟩
    · rw [bumpMem_cell_other w copied b old q (by rw [hbeq]; intro h; cases h; exact hreg rfl)]
      exact hcopied_other q hq
    · rw [bumpMem_cell_other w copied b old q (by rw [hbeq]; intro h; cases h; exact hreg rfl)]
      exact hcopied_other q hq
    · rw [bumpMem_cell_other w copied b old q (fun h => hnw q h)]
      exact hcopied_other q hq
  -- Signal cell preservation: `copied` NEVER touches `signal_pad`!
  have hcopied_sig : ∀ q, q.region = ({ name := "signal_pad" } : RegionName) → copied.cell q = cfg.mem.cell q := by
    intro q hreg
    apply hcopied_other q
    intro hmem
    cases t with
    | metaTx s d k =>
      unfold SrcTxTag.transfer at hmem; split_ifs at hmem <;>
        simp [srcSplitMetaTransfer, srcMetaTransfer] at hmem <;>
        (try split_ifs at hmem) <;> simp [srcRecvSplitsCell, srcRecvOffCell] at hmem <;>
        (subst hmem; cases hreg)
    | hop1Data s d =>
      simp [SrcTxTag.transfer, srcHop1DataTransfer, srcTransferCell] at hmem
      rcases hmem with ⟨_, _, rfl⟩; cases hreg
    | hop1Split s tn idx =>
      simp [SrcTxTag.transfer, srcHop1SplitDescTransfer, srcRelaySplitsCell] at hmem
      subst hmem; cases hreg
    | hop1Off s tn idx =>
      simp [SrcTxTag.transfer, srcHop1OffDescTransfer, srcRelayOffCell] at hmem
      subst hmem; cases hreg
    | hop2Fwd rl sn idx =>
      simp [SrcTxTag.transfer, srcHop2FwdTransfer, srcFwdBufCell] at hmem
      rcases hmem with ⟨_, _, rfl⟩; cases hreg
  refine ⟨t, ?_⟩
  refine
    { numPids_ok := fun r' => by rw [deliverMemory_numPids]; exact hinv.numPids_ok r'
      tags_len := by simp [hinv.tags_len]
      tags_nodup := nodup_append_singleton hinv.tags_nodup hfresh
      tags_match := fun i tag occ hti hhi => by
        rcases getElem?_append_cases' hti with ⟨hi, hti'⟩ | ⟨rfl, rfl⟩
        · have hi' : i < cfg.history.length := hinv.tags_len ▸ hi
          rw [List.getElem?_append_left hi'] at hhi
          exact tagMatchesOcc_append (hinv.tags_match i tag occ hti' hhi)
        · rw [hinv.tags_len, List.getElem?_append_right (Nat.le_refl _)] at hhi
          simp at hhi; subst hhi
          have hlt := (List.getElem?_eq_some_iff.mp hstart).1
          exact ⟨o.start, by rw [List.getElem?_append_left hlt]; exact hstart, by rw [hown, htrf]⟩
      pc_inactive := hinv.pc_inactive
      pc_meta := fun r' => by
        rcases hinv.pc_meta r' with ⟨n, hn, hpc, hms, hmf⟩ | ⟨n, hn, st, hst, hpc, hms, hmf⟩ | ⟨hpc, hms, hmf⟩
        · exact Or.inl ⟨n, hn, hpc, fun m => by simp [hms m], fun m => by simp [hmf m]⟩
        · exact Or.inr (Or.inl ⟨n, hn, st, hst, hpc, fun m => by simp [hms m], fun m => by simp [hmf m]⟩)
        · exact Or.inr (Or.inr ⟨hpc, fun m => by simp [hms m], fun m => by simp [hmf m]⟩)
      pc_push := fun r' => by
        rcases hinv.pc_push r' with ⟨n, hn, hpc, hps, hpf⟩ | ⟨n, hn, st, hst, hpc, hps, hpf⟩ | ⟨hpc, hps, hpf⟩
        · exact Or.inl ⟨n, hn, hpc, fun m => by simp [hps m], fun m => by simp [hpf m]⟩
        · exact Or.inr (Or.inl ⟨n, hn, st, hst, hpc, fun m => by simp [hps m], fun m => by simp [hpf m]⟩)
        · exact Or.inr (Or.inr ⟨hpc, fun m => by simp [hps m], fun m => by simp [hpf m]⟩)
      po_order := po_order_append_nonprog hinv.po_order rfl
      pending_ok := fun o' ho' => by
        have ho'_old : o' ∈ cfg.pending := by
          rw [hout]; simp only [List.mem_append, List.mem_cons] at ho' ⊢
          rcases ho' with h1 | h2
          · exact Or.inl h1
          · exact Or.inr (Or.inr h2)
        obtain ⟨t', h1, h2, h3, h4, h5⟩ := hinv.pending_ok o' ho'_old
        have hlt := (List.getElem?_eq_some_iff.mp h4).1
        have hne : t' ≠ t := by
          intro heq; subst heq
          have hst_eq : o'.start = o.start := by
            have := List.nodup_iff_injective_getElem.mp hinv.tags_nodup
            have hlt1 := (List.getElem?_eq_some_iff.mp h4).1
            have hlt2 := (List.getElem?_eq_some_iff.mp hstart).1
            have hget1 := (List.getElem?_eq_some_iff.mp h4).2
            have hget2 := (List.getElem?_eq_some_iff.mp hstart).2
            exact congrArg Fin.val (this (by show tags[o'.start] = tags[o.start]; rw [hget1, hget2]))
          exact ho_not_in_rest o' ho' hst_eq
        exact ⟨t', h1, h2, h3, by rw [List.getElem?_append_left hlt]; exact h4, by simp [h5, hne]⟩
      pending_nodup_start := hnodup_rest
      pending_balance := fun trf => by
        rw [htr_eq, countP_append_singleton, countP_append_singleton]
        have hbal := hinv.pending_balance trf
        rw [hout, List.countP_append, List.countP_cons, ← List.countP_append] at hbal
        simp only [List.countP_append] at hbal ⊢
        by_cases hteq : o.transfer = trf
        · subst hteq; simp only [decide_true, ↓reduceIte, reduceCtorEq, decide_false] at hbal ⊢; omega
        · simp only [hteq, decide_false, ↓reduceIte, reduceCtorEq] at hbal ⊢; omega
      fire_implies_pending_or_deliv := fun t' i hi => by
        rcases getElem?_append_cases' hi with ⟨_, hi'⟩ | ⟨_, heq⟩
        · rcases hinv.fire_implies_pending_or_deliv t' i hi' with ⟨o', ho', hist⟩ | hd
          · rw [hout, List.mem_append, List.mem_cons] at ho'
            rcases ho' with hpre | rfl | hpost
            · exact Or.inl ⟨o', List.mem_append_left _ hpre, hist⟩
            · subst hist
              rw [hstart] at hi'; simp only [Option.some.injEq] at hi'
              have := SrcTxTag.fireTag_inj hpos hi'.symm; subst this
              exact Or.inr (by simp)
            · exact Or.inl ⟨o', List.mem_append_right _ hpost, hist⟩
          · exact Or.inr (List.mem_append_left _ hd)
        · cases t' <;> simp [SrcTxTag.fireTag] at heq
      deliv_after_fire := fun t' i j hi hj => by
        rcases getElem?_append_cases' hi with ⟨hi_lt, hi'⟩ | ⟨_, heq⟩
        · rcases getElem?_append_cases' hj with ⟨_, hj'⟩ | ⟨rfl, heq'⟩
          · exact hinv.deliv_after_fire t' i j hi' hj'
          · exact hi_lt
        · cases t' <;> simp [SrcTxTag.fireTag] at heq
      deliv_implies_fire := fun t' ht' => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at ht'
        rcases ht' with h1 | rfl
        · exact List.mem_append_left _ (hinv.deliv_implies_fire t' h1)
        · exact List.mem_append_left _ hfire_in
      cnt_peBar := by
        rw [htr_eq, counter_value_append_one, countP_append_singleton]
        simp only [Event.bump?, hbound, isPeBarBump, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        have hne : b.counter ≠ peBar := by
          rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨hcases, _⟩
          · simp [peBar]
          · simp [peBar]
          · rcases hcases with ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
              (rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1DataTransfer,
                srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer] at hbound;
                subst hbound; simp [peBar])
        simp [hne, hinv.cnt_peBar]
      cnt_gridBar := fun r' => by
        rw [htr_eq, counter_value_append_one, countP_append_singleton]
        simp only [Event.bump?, hbound, isGridBarBump, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        have hne : b.counter ≠ gridBar r' := by
          rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨hcases, _⟩
          · simp [gridBar]
          · simp [gridBar]
          · rcases hcases with ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
              (rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1DataTransfer,
                srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer] at hbound;
                subst hbound; simp [gridBar])
        simp [hne, hinv.cnt_gridBar r']
      cnt_delivPush := fun r' => by
        rw [htr_eq, counter_value_append_one, delivPushCount, countP_append_singleton]
        simp only [Event.bump?, hbound]
        cases t with
        | metaTx s d k =>
          have hne : b.counter ≠ .delivered (pushCta r') := by
            rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨hcases, _⟩
            · simp
            · simp
            · rcases hcases with ⟨_, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> cases h
          simp [hne, ← delivPushCount, hinv.cnt_delivPush r']
        | hop1Data s d =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1DataTransfer] at hbound; subst hbound
          by_cases hsr : s = r'
          · subst hsr; simp [SignalOp.apply, ← delivPushCount, hinv.cnt_delivPush s]
          · have hne : Counter.delivered (pushCta s) ≠ Counter.delivered (pushCta r') := fun h => hsr (pushCta_inj (Counter.delivered.inj h))
            simp [hne, hsr, ← delivPushCount, hinv.cnt_delivPush r']
        | hop1Split s tn idx =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1SplitDescTransfer] at hbound; subst hbound
          by_cases hsr : s = r'
          · subst hsr; simp [SignalOp.apply, ← delivPushCount, hinv.cnt_delivPush s]
          · have hne : Counter.delivered (pushCta s) ≠ Counter.delivered (pushCta r') := fun h => hsr (pushCta_inj (Counter.delivered.inj h))
            simp [hne, hsr, ← delivPushCount, hinv.cnt_delivPush r']
        | hop1Off s tn idx =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1OffDescTransfer] at hbound; subst hbound
          by_cases hsr : s = r'
          · subst hsr; simp [SignalOp.apply, ← delivPushCount, hinv.cnt_delivPush s]
          · have hne : Counter.delivered (pushCta s) ≠ Counter.delivered (pushCta r') := fun h => hsr (pushCta_inj (Counter.delivered.inj h))
            simp [hne, hsr, ← delivPushCount, hinv.cnt_delivPush r']
        | hop2Fwd rl sn idx =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop2FwdTransfer] at hbound; subst hbound
          have hne : Counter.delivered (metaCta rl) ≠ Counter.delivered (pushCta r') := fun h => (pushCta_ne_metaCta r' rl) (Counter.delivered.inj h).symm
          simp [hne, ← delivPushCount, hinv.cnt_delivPush r']
      cnt_delivMeta := fun r' => by
        rw [htr_eq, counter_value_append_one, delivMetaHop2Count, countP_append_singleton]
        simp only [Event.bump?, hbound]
        cases t with
        | metaTx s d k =>
          have hne : b.counter ≠ .delivered (metaCta r') := by
            rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨hcases, _⟩
            · simp
            · simp
            · rcases hcases with ⟨_, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> cases h
          simp [hne, ← delivMetaHop2Count, hinv.cnt_delivMeta r']
        | hop1Data s d =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1DataTransfer] at hbound; subst hbound
          have hne : Counter.delivered (pushCta s) ≠ Counter.delivered (metaCta r') := fun h => pushCta_ne_metaCta s r' (Counter.delivered.inj h)
          simp [hne, ← delivMetaHop2Count, hinv.cnt_delivMeta r']
        | hop1Split s tn idx =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1SplitDescTransfer] at hbound; subst hbound
          have hne : Counter.delivered (pushCta s) ≠ Counter.delivered (metaCta r') := fun h => pushCta_ne_metaCta s r' (Counter.delivered.inj h)
          simp [hne, ← delivMetaHop2Count, hinv.cnt_delivMeta r']
        | hop1Off s tn idx =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop1OffDescTransfer] at hbound; subst hbound
          have hne : Counter.delivered (pushCta s) ≠ Counter.delivered (metaCta r') := fun h => pushCta_ne_metaCta s r' (Counter.delivered.inj h)
          simp [hne, ← delivMetaHop2Count, hinv.cnt_delivMeta r']
        | hop2Fwd rl sn idx =>
          rw [htrf] at hbound; simp [SrcTxTag.transfer, srcHop2FwdTransfer] at hbound; subst hbound
          by_cases hrr : rl = r'
          · subst hrr; simp [SignalOp.apply, ← delivMetaHop2Count, hinv.cnt_delivMeta rl]
          · have hne : Counter.delivered (metaCta rl) ≠ Counter.delivered (metaCta r') := fun h => hrr (metaCta_inj (Counter.delivered.inj h))
            simp [hne, hrr, ← delivMetaHop2Count, hinv.cnt_delivMeta r']
      peBar1_complete := fun r' h s => (causal_append_of_ne (fun hm => hinv.peBar1_complete r' hm s) (hinv.peBar1_causal r' s) hfresh (by simp)).1 h
      peBar1_causal := fun r' s i j hi hj => (causal_append_of_ne (fun hm => hinv.peBar1_complete r' hm s) (hinv.peBar1_causal r' s) hfresh (by simp)).2 i j hi hj
      gr1_complete_meta := fun r' h => (causal_append_of_ne (hinv.gr1_complete_meta r') (hinv.gr1_causal_meta r') hfresh (by simp)).1 h
      gr1_causal_meta := fun r' i j hi hj => (causal_append_of_ne (hinv.gr1_complete_meta r') (hinv.gr1_causal_meta r') hfresh (by simp)).2 i j hi hj
      gr1_complete_push := fun r' h => (causal_append_of_ne (hinv.gr1_complete_push r') (hinv.gr1_causal_push r') hfresh (by simp)).1 h
      gr1_causal_push := fun r' i j hi hj => (causal_append_of_ne (hinv.gr1_complete_push r') (hinv.gr1_causal_push r') hfresh (by simp)).2 i j hi hj
      c3_ver_complete := fun hm d h s k => (causal_append_of_ne (fun h' => hinv.c3_ver_complete hm d h' s k) (hinv.c3_ver_causal hm d s k) hfresh (by simp)).1 h
      c3_ver_causal := fun hm d s k i j hi hj => (causal_append_of_ne (fun h' => hinv.c3_ver_complete hm d h' s k) (hinv.c3_ver_causal hm d s k) hfresh (by simp)).2 i j hi hj
      c3_split_complete := fun hm d s k h => (causal_append_of_ne (hinv.c3_split_complete hm d s k) (hinv.c3_split_causal hm d s k) hfresh (by simp)).1 h
      c3_split_causal := fun hm d s k i j hi hj => (causal_append_of_ne (hinv.c3_split_complete hm d s k) (hinv.c3_split_causal hm d s k) hfresh (by simp)).2 i j hi hj
      hop1_quiet_complete := fun s tn h => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at h
        have hc := hinv.hop1_quiet_complete s tn h
        exact ⟨fun d => List.mem_append_left _ (hc.1 d),
          fun tn' idx => ⟨List.mem_append_left _ (hc.2 tn' idx).1, List.mem_append_left _ (hc.2 tn' idx).2⟩⟩
      hop1_quiet_causal := fun s tn t' i j hown' hi hj => by
        have hcomp : .pushFire s (pushTailQuietIdx tn) ∈ tags → .deliv t' ∈ tags := fun hq => by
          cases t' with
          | hop1Data s' d =>
            have : s' = s := pushCta_inj hown'; subst s'; exact (hinv.hop1_quiet_complete s tn hq).1 d
          | hop1Split s' tn' idx =>
            have : s' = s := pushCta_inj hown'; subst s'; exact ((hinv.hop1_quiet_complete s tn hq).2 tn' idx).1
          | hop1Off s' tn' idx =>
            have : s' = s := pushCta_inj hown'; subst s'; exact ((hinv.hop1_quiet_complete s tn hq).2 tn' idx).2
          | metaTx _ _ _ => exact absurd hown' (by simp [SrcTxTag.owner, metaWarp, pushCta])
          | hop2Fwd _ _ _ => exact absurd hown' (by simp [SrcTxTag.owner, metaCta, pushCta])
        exact (causal_append_of_ne hcomp (fun i' j' => hinv.hop1_quiet_causal s tn t' i' j' hown') hfresh (by simp)).2 i j hi hj
      c4_complete := fun rl sn h => (causal_append_of_ne (hinv.c4_complete rl sn) (hinv.c4_causal rl sn) hfresh (by simp)).1 h
      c4_causal := fun rl sn i j hi hj => (causal_append_of_ne (hinv.c4_complete rl sn) (hinv.c4_causal rl sn) hfresh (by simp)).2 i j hi hj
      hop2_quiet_complete := fun rl h sn idx => (causal_append_of_ne (fun h' => hinv.hop2_quiet_complete rl h' sn idx) (hinv.hop2_quiet_causal rl sn idx) hfresh (by simp)).1 h
      hop2_quiet_causal := fun rl sn idx i j hi hj => (causal_append_of_ne (fun h' => hinv.hop2_quiet_complete rl h' sn idx) (hinv.hop2_quiet_causal rl sn idx) hfresh (by simp)).2 i j hi hj
      gr2_complete_push := fun r' h => (causal_append_of_ne (hinv.gr2_complete_push r') (hinv.gr2_causal_push r') hfresh (by simp)).1 h
      gr2_causal_push := fun r' i j hi hj => (causal_append_of_ne (hinv.gr2_complete_push r') (hinv.gr2_causal_push r') hfresh (by simp)).2 i j hi hj
      c12_complete_meta := fun d lr h => (causal_append_of_ne (hinv.c12_complete_meta d lr) (hinv.c12_causal_meta d lr) hfresh (by simp)).1 h
      c12_causal_meta := fun d lr i j hi hj => (causal_append_of_ne (hinv.c12_complete_meta d lr) (hinv.c12_causal_meta d lr) hfresh (by simp)).2 i j hi hj
      c12_complete_push := fun d lr h => (causal_append_of_ne (hinv.c12_complete_push d lr) (hinv.c12_causal_push d lr) hfresh (by simp)).1 h
      c12_causal_push := fun d lr i j hi hj => (causal_append_of_ne (hinv.c12_complete_push d lr) (hinv.c12_causal_push d lr) hfresh (by simp)).2 i j hi hj
      mem_inSplits := fun s d => by
        rw [hcell_other_nonSig _ (fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              srcInSplitsCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h) (by simp [srcInSplitsCell])]
        exact hinv.mem_inSplits s d
      mem_input := fun s d k hk => by
        rw [hcell_other_nonSig _ (fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              Params.sendDataCell, inputCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h) (by simp [Params.sendDataCell, inputCell])]
        exact hinv.mem_input s d k hk
      mem_buildMeta := fun r' d hm => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        have hnot1 : srcInOffCell r' d ∉ (t.transfer mode p).dst := fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              srcInOffCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h
        have hnot2 : srcPerNodeOffCell r' d ∉ (t.transfer mode p).dst := fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              srcPerNodeOffCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h
        rw [hcell_other_nonSig _ hnot1 (by simp [srcInOffCell]),
            hcell_other_nonSig _ hnot2 (by simp [srcPerNodeOffCell])]
        exact hinv.mem_buildMeta r' d hm
      mem_recvSplits := fun s d hm => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at hm
        rcases hm with hm | heq
        · have hne : t ≠ .metaTx s d 0 := fun h => hfresh (h ▸ hm)
          rw [hcell_other_nonSig _ (fun h => srcTxTag_dst_disjoint host hne h (by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer])) (by simp [srcRecvSplitsCell])]
          exact hinv.mem_recvSplits s d hm
        · subst heq
          rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
            rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨_, hnw⟩
            · simp [srcMetaSigCell, srcSigPadCell, srcRecvSplitsCell]
            · simp [srcSplitMetaSigCell, srcSigPadCell, srcRecvSplitsCell]
            · exact hnw _)]
          have htrf0 : (SrcTxTag.metaTx s d 0).transfer mode p =
              ⟨[srcInSplitsCell s d], [srcRecvSplitsCell d s], Bool.true, (SrcTxTag.metaTx s d 0 |>.transfer mode p).completion⟩ := by
            unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]
          have hcell : copied.cell (srcRecvSplitsCell d s) = cfg.mem.cell (srcInSplitsCell s d) := by
            have h := foldl_put_cell_mem_nodup w cfg.mem
              (dst := ((SrcTxTag.metaTx s d 0).transfer mode p).dst)
              (vals := ((SrcTxTag.metaTx s d 0).transfer mode p).src.map cfg.mem.cell)
              (srcTxTag_dst_nodup host _) (by simp [SrcTxTag.transfer_src_dst_len])
              (i := 0) (by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer])
            have hdst0 : ((SrcTxTag.metaTx s d 0).transfer mode p).dst[0]'(by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]) =
                srcRecvSplitsCell d s := by
              unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]
            have hsrc0 : (((SrcTxTag.metaTx s d 0).transfer mode p).src.map cfg.mem.cell)[0]'(by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]) =
                cfg.mem.cell (srcInSplitsCell s d) := by
              unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]
            simpa [copied, hdst0, hsrc0] using h
          rw [hcell]; exact hinv.mem_inSplits s d
      mem_recvOff := fun s d hm => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at hm
        rcases hm with hm | heq
        · have hne : t ≠ .metaTx s d 1 := fun h => hfresh (h ▸ hm)
          rw [hcell_other_nonSig _ (fun h => srcTxTag_dst_disjoint host hne h (by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer])) (by simp [srcRecvOffCell])]
          exact hinv.mem_recvOff s d hm
        · subst heq
          rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
            rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨_, hnw⟩
            · simp [srcMetaSigCell, srcSigPadCell, srcRecvOffCell]
            · simp [srcSplitMetaSigCell, srcSigPadCell, srcRecvOffCell]
            · exact hnw _)]
          have hcell : copied.cell (srcRecvOffCell d s) = cfg.mem.cell (srcPerNodeOffCell s d) := by
            have h := foldl_put_cell_mem_nodup w cfg.mem
              (dst := ((SrcTxTag.metaTx s d 1).transfer mode p).dst)
              (vals := ((SrcTxTag.metaTx s d 1).transfer mode p).src.map cfg.mem.cell)
              (srcTxTag_dst_nodup host _) (by simp [SrcTxTag.transfer_src_dst_len])
              (i := 0) (by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer])
            have hdst0 : ((SrcTxTag.metaTx s d 1).transfer mode p).dst[0]'(by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]) =
                srcRecvOffCell d s := by
              unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]
            have hsrc0 : (((SrcTxTag.metaTx s d 1).transfer mode p).src.map cfg.mem.cell)[0]'(by unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]) =
                cfg.mem.cell (srcPerNodeOffCell s d) := by
              unfold SrcTxTag.transfer; split_ifs <;> simp [srcSplitMetaTransfer, srcMetaTransfer]
            simpa [copied, hdst0, hsrc0] using h
          rw [hcell]
          have hbm : .metaSeg s (metaBuildIdx mode) ∈ tags :=
            hinv.metaSeg_of_fire (by cases mode <;> simp [isPosMode] at hpos <;> simp [SrcTxTag.fireTag, metaExIdx, metaBuildIdx, dC8] <;> omega) hfire_in
          exact (hinv.mem_buildMeta s d hbm).2
      mem_outMeta := fun d s hm => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        have hnot1 : srcOutSplitsCell d s ∉ (t.transfer mode p).dst := fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              srcOutSplitsCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h
        have hnot2 : srcOutOffCell d s ∉ (t.transfer mode p).dst := fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              srcOutOffCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h
        rw [hcell_other_nonSig _ hnot1 (by simp [srcOutSplitsCell]),
            hcell_other_nonSig _ hnot2 (by simp [srcOutOffCell])]
        exact hinv.mem_outMeta d s hm
      mem_hop1Data := fun s d hm k hk => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at hm
        rcases hm with hm | heq
        · have hne : t ≠ .hop1Data s d := fun h => hfresh (h ▸ hm)
          rw [hcell_other_nonSig _ (fun h => srcTxTag_dst_disjoint host hne h (by simp [SrcTxTag.transfer, srcHop1DataTransfer]; exact ⟨k, hk, rfl⟩)) (by simp [srcTransferCell])]
          exact hinv.mem_hop1Data s d hm k hk
        · subst heq
          rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
            rcases hb_cases with ⟨_, _, _, h, _⟩ | ⟨_, hnw⟩
            · cases h
            · exact hnw _)]
          have h := foldl_put_cell_mem_nodup w cfg.mem
            (dst := ((SrcTxTag.hop1Data s d).transfer mode p).dst)
            (vals := ((SrcTxTag.hop1Data s d).transfer mode p).src.map cfg.mem.cell)
            (srcTxTag_dst_nodup host _) (by simp [SrcTxTag.transfer_src_dst_len])
            (i := k) (by simpa [SrcTxTag.transfer, srcHop1DataTransfer] using hk)
          have hcell : copied.cell (srcTransferCell p s d k) = cfg.mem.cell (p.sendDataCell s d k) := by
            simpa [copied, SrcTxTag.transfer, srcHop1DataTransfer] using h
          rw [hcell]; exact hinv.mem_input s d k hk
      mem_hop1Split := fun s tn idx hm => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at hm
        rcases hm with hm | heq
        · have hne : t ≠ .hop1Split s tn idx := fun h => hfresh (h ▸ hm)
          rw [hcell_other_nonSig _ (fun h => srcTxTag_dst_disjoint host hne h (by simp [SrcTxTag.transfer, srcHop1SplitDescTransfer])) (by simp [srcRelaySplitsCell])]
          exact hinv.mem_hop1Split s tn idx hm
        · subst heq
          rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
            rcases hb_cases with ⟨_, _, _, h, _⟩ | ⟨_, hnw⟩
            · cases h
            · exact hnw _)]
          have h := foldl_put_cell_mem_nodup w cfg.mem
            (dst := ((SrcTxTag.hop1Split s tn idx).transfer mode p).dst)
            (vals := ((SrcTxTag.hop1Split s tn idx).transfer mode p).src.map cfg.mem.cell)
            (srcTxTag_dst_nodup host _) (by simp [SrcTxTag.transfer_src_dst_len])
            (i := 0) (by simp [SrcTxTag.transfer, srcHop1SplitDescTransfer])
          have hcell : copied.cell (srcRelaySplitsCell (relayOf s tn) (nodeOf s) idx) =
              cfg.mem.cell (srcInSplitsCell s (rankOf tn idx)) := by
            simpa [copied, SrcTxTag.transfer, srcHop1SplitDescTransfer] using h
          rw [hcell]; exact hinv.mem_inSplits s (rankOf tn idx)
      mem_hop1Off := fun s tn idx hm => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at hm
        rcases hm with hm | heq
        · have hne : t ≠ .hop1Off s tn idx := fun h => hfresh (h ▸ hm)
          rw [hcell_other_nonSig _ (fun h => srcTxTag_dst_disjoint host hne h (by simp [SrcTxTag.transfer, srcHop1OffDescTransfer])) (by simp [srcRelayOffCell])]
          exact hinv.mem_hop1Off s tn idx hm
        · subst heq
          rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
            rcases hb_cases with ⟨_, _, _, h, _⟩ | ⟨_, hnw⟩
            · cases h
            · exact hnw _)]
          have h := foldl_put_cell_mem_nodup w cfg.mem
            (dst := ((SrcTxTag.hop1Off s tn idx).transfer mode p).dst)
            (vals := ((SrcTxTag.hop1Off s tn idx).transfer mode p).src.map cfg.mem.cell)
            (srcTxTag_dst_nodup host _) (by simp [SrcTxTag.transfer_src_dst_len])
            (i := 0) (by simp [SrcTxTag.transfer, srcHop1OffDescTransfer])
          have hcell : copied.cell (srcRelayOffCell (relayOf s tn) (nodeOf s) idx) =
              cfg.mem.cell (srcPerNodeOffCell s (rankOf tn idx)) := by
            simpa [copied, SrcTxTag.transfer, srcHop1OffDescTransfer] using h
          rw [hcell]
          have hgr1p : .pushFire s pushGr1WaitIdx ∈ tags :=
            hinv.pushFire_mono (by simp [SrcTxTag.fireTag, pushHop1OffIdx, pushGr1WaitIdx]) hfire_in
          have hgr1m := hinv.gr1_complete_push s hgr1p
          have hbm : .metaSeg s (metaBuildIdx mode) ∈ tags :=
            hinv.metaSeg_of_fire (by cases mode <;> simp [isPosMode] at hpos <;> simp [metaBuildIdx, metaGr1BumpIdx, dC8]) hgr1m
          exact (hinv.mem_buildMeta s (rankOf tn idx) hbm).2
      mem_hop2Fwd := fun rl sn idx hm k hk => by
        simp only [List.mem_append, List.mem_singleton, SrcHistTag.deliv.injEq] at hm
        rcases hm with hm | heq
        · have hne : t ≠ .hop2Fwd rl sn idx := fun h => hfresh (h ▸ hm)
          rw [hcell_other_nonSig _ (fun h => srcTxTag_dst_disjoint host hne h (by simp [SrcTxTag.transfer, srcHop2FwdTransfer]; exact ⟨k, hk, rfl⟩)) (by simp [srcFwdBufCell])]
          exact hinv.mem_hop2Fwd rl sn idx hm k hk
        · subst heq
          rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
            rcases hb_cases with ⟨_, _, _, h, _⟩ | ⟨_, hnw⟩
            · cases h
            · exact hnw _)]
          have h := foldl_put_cell_mem_nodup w cfg.mem
            (dst := ((SrcTxTag.hop2Fwd rl sn idx).transfer mode p).dst)
            (vals := ((SrcTxTag.hop2Fwd rl sn idx).transfer mode p).src.map cfg.mem.cell)
            (srcTxTag_dst_nodup host _) (by simp [SrcTxTag.transfer_src_dst_len])
            (i := k) (by simpa [SrcTxTag.transfer, srcHop2FwdTransfer] using hk)
          have hcell : copied.cell (srcFwdBufCell p (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) k) =
              cfg.mem.cell (srcTransferCell p (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) k) := by
            simpa [copied, SrcTxTag.transfer, srcHop2FwdTransfer] using h
          rw [hcell]
          have hc4 : .metaFire rl (metaC4WaitIdx mode sn) ∈ tags :=
            hinv.metaFire_mono (by have := sn.isLt; have := idx.isLt; cases mode <;> simp [isPosMode] at hpos <;> simp [SrcTxTag.fireTag, metaC11FwdIdx, metaC4WaitIdx, dC3, dC8] <;> omega) hfire_in
          have hsig := hinv.c4_complete rl sn hc4
          have hq : .pushFire (rankOf sn (localRankOf rl)) (pushTailQuietIdx 0) ∈ tags :=
            hinv.pushFire_mono (by have := (nodeOf rl).isLt; simp [pushTailQuietIdx, pushTailSigIdx]; omega) hsig
          have hd1 := (hinv.hop1_quiet_complete (rankOf sn (localRankOf rl)) 0 hq).1 (rankOf (nodeOf rl) idx)
          exact hinv.mem_hop1Data (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) idx) hd1 k hk
      mem_output_meta := fun d hm s hlr k hk => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        rw [hcell_other_nonSig _ (fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              Params.outputDataCell, outputCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h) (by simp [Params.outputDataCell, outputCell])]
        exact hinv.mem_output_meta d hm s hlr k hk
      mem_output_push := fun d hm s hlr k hk => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        rw [hcell_other_nonSig _ (fun h => by
          cases t <;> unfold SrcTxTag.transfer at h <;> (try split_ifs at h) <;>
            simp [srcSplitMetaTransfer, srcMetaTransfer, srcHop1DataTransfer,
              srcHop1SplitDescTransfer, srcHop1OffDescTransfer, srcHop2FwdTransfer,
              Params.outputDataCell, outputCell, srcRecvSplitsCell, srcRecvOffCell, srcTransferCell,
              srcRelaySplitsCell, srcRelayOffCell, srcFwdBufCell] at h) (by simp [Params.outputDataCell, outputCell])]
        exact hinv.mem_output_push d hm s hlr k hk
      mem_sig_meta := fun d hm => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        rw [hmem_eq]
        rcases hb_cases with ⟨s, d', k, rfl, ⟨rfl, rfl, hold⟩ | ⟨rfl, rfl, _⟩⟩ | ⟨_, hnw⟩
        · by_cases hdd : d' = d
          · subst hdd
            rw [bumpMem_cell_word_same, delivMetaCount, countP_append_singleton]
            simp [SignalOp.apply, hold, ← delivMetaCount]
          · rw [bumpMem_cell_other w copied _ _ _ (by simp [srcMetaSigCell, srcSigPadCell]; intro h; exact hdd (Fin.ext h.symm)),
                hcopied_sig _ (by simp [srcMetaSigCell, srcSigPadCell]), delivMetaCount, countP_append_singleton]
            have hne' : d' ≠ d := hdd
            simpa [hne', ← delivMetaCount] using hinv.mem_sig_meta d hm
        · rw [bumpMem_cell_other w copied _ _ _ (by simp [srcMetaSigCell, srcSplitMetaSigCell, srcSigPadCell]; omega),
              hcopied_sig _ (by simp [srcMetaSigCell, srcSigPadCell])]
          simpa using hinv.mem_sig_meta d hm
        · rw [bumpMem_cell_other w copied _ _ _ (fun h => hnw _ h),
              hcopied_sig _ (by simp [srcMetaSigCell, srcSigPadCell]), delivMetaCount, countP_append_singleton]
          have : (match SrcHistTag.deliv t with | .deliv (.metaTx _ d' _) => decide (d' = d) | _ => Bool.false) = Bool.false := by
            rcases ‹(∃ s d, t = .hop1Data s d) ∨ _› with ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;> rfl
          simpa [this, ← delivMetaCount] using hinv.mem_sig_meta d hm
      mem_sig_relay := fun rl sn hm => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
          rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨_, hnw⟩
          · simp [srcMetaSigCell, srcRelaySigCell, srcSigPadCell]
          · simp [srcSplitMetaSigCell, srcRelaySigCell, srcSigPadCell]; have := sn.isLt; omega
          · exact hnw _),
          hcopied_sig _ (by simp [srcRelaySigCell, srcSigPadCell])]
        simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_relay rl sn hm
      mem_sig_fwd := fun d lr hm => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        rw [hmem_eq, bumpMem_cell_other w copied b old _ (by
          rcases hb_cases with ⟨_, _, _, _, ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩⟩ | ⟨_, hnw⟩
          · simp [srcMetaSigCell, srcFwdSigCell, srcSigPadCell]
          · simp [srcSplitMetaSigCell, srcFwdSigCell, srcSigPadCell]; have := lr.isLt; omega
          · exact hnw _),
          hcopied_sig _ (by simp [srcFwdSigCell, srcSigPadCell])]
        simpa only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] using hinv.mem_sig_fwd d lr hm
      mem_sig_splitMeta := fun hsm d s k hm => by
        simp only [List.mem_append, List.mem_singleton, reduceCtorEq, or_false] at hm
        rw [hmem_eq]
        rcases hb_cases with ⟨s', d', k', rfl, ⟨hv, _, _⟩ | ⟨_, rfl, hold⟩⟩ | ⟨hcases, hnw⟩
        · rw [hsm] at hv; cases hv
        · by_cases hsame : d' = d ∧ s' = s ∧ k' = k
          · rcases hsame with ⟨rfl, rfl, rfl⟩
            rw [bumpMem_cell_word_same]
            simp [SignalOp.apply, hold]
          · have hne_cell : srcSplitMetaSigCell d' s' k' ≠ srcSplitMetaSigCell d s k := by
              intro h; simp [srcSplitMetaSigCell, srcSigPadCell] at h
              have hd : d' = d := Fin.ext h.1
              have hs' : s' = s := Fin.ext (by have := k'.isLt; have := k.isLt; omega)
              have hk' : k' = k := Fin.ext (by have := k'.isLt; have := k.isLt; omega)
              exact hsame ⟨hd, hs', hk'⟩
            have hne_tag : SrcTxTag.metaTx s' d' k' ≠ SrcTxTag.metaTx s d k := fun h => by
              cases h; exact hsame ⟨rfl, rfl, rfl⟩
            rw [bumpMem_cell_other w copied _ _ _ (by intro h; cases h; exact hne_cell rfl),
                hcopied_sig _ (by simp [srcSplitMetaSigCell, srcSigPadCell])]
            have hmem_iff : (.deliv (.metaTx s d k) ∈ tags ++ [.deliv (.metaTx s' d' k')]) ↔
                (.deliv (.metaTx s d k) ∈ tags) := by
              simp [hne_tag.symm]
            rw [hmem_iff]; exact hinv.mem_sig_splitMeta hsm d s k hm
        · rw [bumpMem_cell_other w copied _ _ _ (fun h => hnw _ h),
              hcopied_sig _ (by simp [srcSplitMetaSigCell, srcSigPadCell])]
          have hne_tag : t ≠ .metaTx s d k := by
            rcases hcases with ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;> simp
          have hmem_iff : (.deliv (.metaTx s d k) ∈ tags ++ [.deliv t]) ↔ (.deliv (.metaTx s d k) ∈ tags) := by
            simp [hne_tag.symm]
          rw [hmem_iff]; exact hinv.mem_sig_splitMeta hsm d s k hm
      mem_frame := fun q hnw => by
        rw [hmem_eq]
        have hnot_dst : q ∉ (t.transfer mode p).dst := fun h => hnw (srcTxTag_dst_written p t h)
        rw [bumpMem_cell_other w copied b old q (by
          rcases hb_cases with ⟨s, d, k, _, ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, _⟩⟩ | ⟨_, hnw'⟩
          · intro h; cases h; exact hnw (Or.inr (Or.inr (Or.inl ⟨d, Or.inl rfl⟩)))
          · intro h; cases h; exact hnw (Or.inr (Or.inr (Or.inl ⟨d, Or.inr (Or.inr (Or.inr ⟨rfl, s, k, rfl⟩))⟩)))
          · exact hnw' q),
          hcopied_other q hnot_dst]
        exact hinv.mem_frame q hnw }

end VeriTile.Bench.MoeAllToAllInterNode.SourceSliceInv
