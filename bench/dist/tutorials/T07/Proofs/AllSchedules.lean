import bench.dist.tutorials.T07.Proofs.PersistentTurns
import bench.dist.tutorials.T07.Proofs.RelayOrder
import bench.dist.tutorials.T04.Proofs.Delivered
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Whole-launch all-schedules verification for T07 (repaired NVSHMEM-only `putmem_signal_block` variant).

Over any host-accepted `n × l` multi-node or single-node geometry satisfying the
named host-domain swizzle bound `Geometry.swizzleShapeBound`, this module builds
`t07Launch`:
- K18 inter-node producers (`nvshmem_device_producer_p2p_put_block_kernel`, E-NV8),
- Intra-node direct producers (`put_segment_signal` in `cp_engine_producer_all_gather_put`
  loop 1, E-NV8 `putmem_signal_block`, lowered verbatim in `RelayOrder.put_segment_signal_prepare`;
  the client `tests/lean/dist/T07AllSchedules.lean` proves `putSegmentTransfer_eq_copyTransfer`,
  equating that lowering with the launch's `copyTransfer`),
- Intra-node two-hop relay waiters (`await_forward` in loop 2, E-NV11, lowered verbatim in
  `RelayOrder.await_forward_prepare`) and separate relay putters (`put_segment_signal` in
  loop 2, E-NV8 `putmem_signal_block`), connected on rank `relay`'s `intranode_ag_stream`
  by signed B3(b) `same_rank_current_stream_order` (`CurrentStreamOrder.sourceCompletion`), and
- K17 repaired persistent GEMM consumer CTAs executing the quoted `repairedConsumer`
  body through `agentProgramLocal` and `PersistentTurns`'s `visitNode` per-turn cuts.

**Modelling premises & trust assumptions:**
- Intra-node and relay data+signal transfers are single E-NV8 `putmem_signal_block` operations
  (no undocumented cross-engine visibility premise for a `cudaMemcpyAsync` followed by a
  separate signal: host `set_signal` in the pinned original, `nvshmemx_signal_op` in the
  earlier repaired listing).
- The remaining same-rank, same-stream relay ordering (`await_forward` → `put_segment_signal`
  on `intranode_ag_stream`, registered as `t07AwaitToPut_checked` in
  `documents/dist/PrimitiveSources.md` B3(b)) is wired explicitly through signed B3(b)
  `same_rank_current_stream_order` (`CurrentStreamOrder.GuardedHistory` + `sourceCompletion`)
  so `#print_trust_assumptions` faithfully reports `same_rank_current_stream_order (semantic source)`
  on `t07_drf`, `t07_implementsAll`, `t07_relay_hb`, and `t07_completes`.
- The local-only bootstrap copy + signal (`07-overlapping-allgather-gemm-fixed.py:544–545`,
  same rank `r` to rank `r`) is folded into `InitData`.
- Each rank's sequential intra-node stream is represented as independent per-pair agents.

Proves `SoundLaunch`, `DRF`, `¬ Fault`, all-schedules AllGather-GEMM output (`ImplementsAll`,
S3 real arithmetic, no rounding; tied to signed S7.1 `allGatherGemm` in `T07/Correct.lean`),
all-schedules 6-hop B3(b)-wired relay happens-before ordering (`t07_relay_hb`), per-tile int32
swizzle agreement (`t07_swizzle32_exact`), `CanCompleteFromEveryPrefix`, `Completes`, and a
missing-wait negative witness (`t07_skipWait_fails`). -/

namespace VeriTile.Bench.T07.AllSchedules
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.PersistentTurns
open VeriTile.Bench.T07.RelayOrder

open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private validResultWord from VeriTile.Dist.Frontend.TritonDist.Segments
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private write from VeriTile.Dist.State
open private zipKeys writes_frame writes_hit from bench.dist.tutorials.T04.Proofs.Delivered

noncomputable section
open scoped Classical
set_option maxRecDepth 8000
set_option maxHeartbeats 4000000

/-! ### Section 1: Global geometry, addresses, transfers, and unique writers -/

/-- Host-accepted multi-node or single-node T07 launch geometry with the named
host-domain swizzle shape bound. -/
structure GlobalShape where
  n : Nat
  l : Nat
  rows : Nat
  bm : Nat
  N : Nat
  K : Nat
  bn : Nat
  bk : Nat
  sms : Fin (2^31)
  value : Nat
  posNodes : 0 < n
  posL : 0 < l
  posRows : 0 < rows
  posN : 0 < N
  posK : 0 < K
  valPos : 0 < value
  valFits : value < 2^64
  accepts : ∀ r < n * l, Geometry.launchAccepts (n * l) l rows bm r N K bn bk sms = Bool.true
  swizzleFit : Geometry.swizzleShapeBound (n * l) l rows bm

namespace GlobalShape
variable (g : GlobalShape)

def w : Nat := g.n * g.l
def M : Nat := g.w * g.rows
def sliceSize : Nat := g.rows * g.K
def nr : Nat := Geometry.cdiv g.M g.bm
def nc : Nat := Geometry.cdiv g.N g.bn
def nk : Nat := Geometry.cdiv g.K g.bk
def total : Nat := g.nr * g.nc
def activeCtas : Nat := min g.sms.val g.total

theorem posW : 0 < g.w := Nat.mul_pos g.posNodes g.posL
theorem posSlice : 0 < g.sliceSize := Nat.mul_pos g.posRows g.posK

/-- Per-rank `PersistentTurns.Shape` for destination rank `dst`. -/
def shape (dst : Fin g.w) : PersistentTurns.Shape where
  w := g.w
  l := g.l
  rows := g.rows
  bm := g.bm
  rank := dst.val
  N := g.N
  K := g.K
  bn := g.bn
  bk := g.bk
  sms := g.sms
  value := g.value
  accepted := g.accepts dst.val dst.isLt
  posN := g.posN
  posK := g.posK
  valFits := g.valFits

theorem shape_M (dst : Fin g.w) : (g.shape dst).M = g.M := rfl
theorem shape_nr (dst : Fin g.w) : (g.shape dst).nr = g.nr := rfl
theorem shape_nc (dst : Fin g.w) : (g.shape dst).nc = g.nc := rfl
theorem shape_nk (dst : Fin g.w) : (g.shape dst).nk = g.nk := rfl
theorem shape_total (dst : Fin g.w) : (g.shape dst).total = g.total := rfl
theorem shape_activeCtas (dst : Fin g.w) : (g.shape dst).activeCtas = g.activeCtas := rfl

theorem posBM : 0 < g.bm := (g.shape ⟨0, g.posW⟩).posBM
theorem posBN : 0 < g.bn := (g.shape ⟨0, g.posW⟩).posBN
theorem posBK : 0 < g.bk := (g.shape ⟨0, g.posW⟩).posBK
theorem posSMS : 0 < g.sms.val := (g.shape ⟨0, g.posW⟩).posSMS

def aCell (r row k : Nat) : Addr := ⟨.global r, "A", row * g.K + k⟩
def bCell (r col k : Nat) : Addr := ⟨.global r, "B", col * g.K + k⟩
def cCell (r row col : Nat) : Addr := ⟨.global r, "C", row * g.N + col⟩
def readyCell (r src : Nat) : Addr := let _ := g; ⟨.global r, "ready", src⟩

def sliceCells (r src : Nat) : List Addr :=
  (List.range g.sliceSize).map fun off => ⟨.global r, "A", src * g.sliceSize + off⟩

def copyTransfer (fromR src dst : Nat) : Transfer where
  src := g.sliceCells fromR src
  dst := g.sliceCells dst src
  nbi := Bool.false
  completion := some ⟨.word (g.readyCell dst src), .set, g.value, .shmem .release⟩

theorem sliceCells_mem_iff (r src : Nat) (p : Addr) :
    p ∈ g.sliceCells r src ↔
      p.space = .global r ∧ p.region = "A" ∧
      src * g.sliceSize ≤ p.offset ∧ p.offset < (src + 1) * g.sliceSize := by
  unfold sliceCells
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨off, hoff, rfl⟩
    refine ⟨rfl, rfl, Nat.le_add_right .., ?_⟩
    dsimp only; rw [Nat.add_mul, one_mul]; omega
  · rintro ⟨hs, hr, hlo, hhi⟩
    refine ⟨p.offset - src * g.sliceSize, ?_, ?_⟩
    · rw [Nat.add_mul, one_mul] at hhi; omega
    · cases p with | mk sp reg off =>
      simp only at hs hr hlo hhi ⊢
      subst hs; subst hr
      congr 1; omega

theorem sliceCells_disjoint {r₁ r₂ src₁ src₂ : Nat} (hne : r₁ ≠ r₂ ∨ src₁ ≠ src₂)
    {p : Addr} (h1 : p ∈ g.sliceCells r₁ src₁) (h2 : p ∈ g.sliceCells r₂ src₂) : False := by
  rw [g.sliceCells_mem_iff] at h1 h2
  have hr : r₁ = r₂ := by
    have := h1.1.symm.trans h2.1
    cases this; rfl
  have hs : src₁ = src₂ := by
    have hq1 : p.offset / g.sliceSize = src₁ := by
      have hlo := h1.2.2.1; have hhi := h1.2.2.2
      rw [Nat.add_mul, one_mul] at hhi
      have h1' : src₁ ≤ p.offset / g.sliceSize := (Nat.le_div_iff_mul_le g.posSlice).mpr hlo
      have h2' : p.offset / g.sliceSize < src₁ + 1 := (Nat.div_lt_iff_lt_mul g.posSlice).mpr (by rw [Nat.add_mul, one_mul]; exact hhi)
      omega
    have hq2 : p.offset / g.sliceSize = src₂ := by
      have hlo := h2.2.2.1; have hhi := h2.2.2.2
      rw [Nat.add_mul, one_mul] at hhi
      have h1' : src₂ ≤ p.offset / g.sliceSize := (Nat.le_div_iff_mul_le g.posSlice).mpr hlo
      have h2' : p.offset / g.sliceSize < src₂ + 1 := (Nat.div_lt_iff_lt_mul g.posSlice).mpr (by rw [Nat.add_mul, one_mul]; exact hhi)
      omega
    exact hq1.symm.trans hq2
  exact hne.elim (fun h => h hr) (fun h => h hs)

theorem aCell_mem_sliceCells (r src row k : Nat) (hrow : row < g.rows) (hk : k < g.K) :
    g.aCell r (src * g.rows + row) k ∈ g.sliceCells r src := by
  rw [g.sliceCells_mem_iff]
  refine ⟨rfl, rfl, ?_, ?_⟩
  · unfold aCell sliceSize
    have hmul : (src * g.rows + row) * g.K = src * (g.rows * g.K) + row * g.K := by
      rw [Nat.add_mul, Nat.mul_assoc]
    dsimp only; rw [hmul]; omega
  · unfold aCell sliceSize
    have hmul : (src * g.rows + row) * g.K = src * (g.rows * g.K) + row * g.K := by
      rw [Nat.add_mul, Nat.mul_assoc]
    have hrow_le : (row + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hrow
    rw [Nat.add_mul, one_mul] at hrow_le
    dsimp only; rw [hmul, Nat.add_mul, one_mul]; omega

/-- The unique transfer delivering source slice `src` to destination `dst` (for `src ≠ dst`). -/
def sliceTransfer (dst src : Fin g.w) : Transfer :=
  match RelayOrder.writerPath g.n g.l g.posL dst src with
  | .relayed relay => g.copyTransfer relay.val src.val dst.val
  | _ => g.copyTransfer src.val src.val dst.val

theorem sliceTransfer_dst (dst src : Fin g.w) :
    (g.sliceTransfer dst src).dst = g.sliceCells dst.val src.val := by
  unfold sliceTransfer; split <;> rfl

theorem sliceTransfer_completion (dst src : Fin g.w) :
    (g.sliceTransfer dst src).completion =
      some ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ := by
  unfold sliceTransfer; split <;> rfl

theorem sliceTransfer_nbi (dst src : Fin g.w) :
    (g.sliceTransfer dst src).nbi = Bool.false := by
  unfold sliceTransfer; split <;> rfl

theorem sliceTransfer_len (dst src : Fin g.w) :
    (g.sliceTransfer dst src).src.length = (g.sliceTransfer dst src).dst.length := by
  unfold sliceTransfer; split <;> simp [copyTransfer, sliceCells]

/-! ### Five-role agent layout (`gridRank _ = 2`) and B3(b) relay stream handoff -/

def k18Agent (src : Fin g.w) (i : Fin (g.n - 1)) : Agent := .cta ⟨src.val, [i.val, 0]⟩
def intraAgent (src dst : Fin g.w) : Agent := .cta ⟨src.val, [dst.val, 1]⟩
def k17Agent (dst : Fin g.w) (pid : Fin g.activeCtas) : Agent := .cta ⟨dst.val, [pid.val, 2]⟩
/-- Separate CTA for `await_forward` on rank `relay` (tag 3). -/
def relayWaitAgent (src dst : Fin g.w) : Agent :=
  .cta ⟨(RelayOrder.relayRank g.n g.l g.posL dst src).val, [src.val * g.w + dst.val, 3]⟩
/-- Separate CTA for `put_segment_signal` on rank `relay` (tag 4). -/
def relayPutAgent (src dst : Fin g.w) : Agent :=
  .cta ⟨(RelayOrder.relayRank g.n g.l g.posL dst src).val, [src.val * g.w + dst.val, 4]⟩

/-- Fresh model-private B3(b) stream-order bookkeeping word on rank `relay` for `(dst, src)`. -/
def relayMarkWord (dst src : Fin g.w) : Addr :=
  ⟨.global (RelayOrder.relayRank g.n g.l g.posL dst src).val, "t07_relay_stream", src.val * g.w + dst.val⟩

/-- Signed B3(b) `CurrentStreamOrder.Use` for the same-rank, same-stream relay handoff
`await_forward` (line 372) → `put_segment_signal` (lines 379–387) on `intranode_ag_stream`. -/
def relayStreamUse (src dst : Fin g.w) : CurrentStreamOrder.Use :=
  let relay := RelayOrder.relayRank g.n g.l g.posL dst src
  let s : CurrentStreamOrder.StreamId := ⟨relay.val, 0⟩
  ⟨s,
   ⟨g.relayWaitAgent src dst, "07-overlapping-allgather-gemm-fixed.py:372", src.val * g.w + dst.val⟩,
   ⟨g.relayPutAgent src dst, "07-overlapping-allgather-gemm-fixed.py:379-387", src.val * g.w + dst.val⟩,
   0, .queued s 1⟩

/-- B3(b) bookkeeping record for the relay stream handoff `(src, dst)` on rank `relay`. -/
def relayBook (src dst : Fin g.w) : CurrentStreamOrder.Bookkeeping :=
  ⟨g.relayMarkWord dst src, {p | p ≠ g.relayMarkWord dst src}, [g.relayWaitAgent src dst]⟩

/-- Named B3(b) stream-order assumption for every relayed pair `(src, dst)` in `g`. -/
def RelayStreamOrder (g : GlobalShape) : Prop :=
  ∀ (src dst : Fin g.w), src.val / g.l ≠ dst.val / g.l → src.val % g.l ≠ dst.val % g.l →
    Assumption.same_rank_current_stream_order (g.relayStreamUse src dst)

theorem relayStreamUse_admitted (src dst : Fin g.w) :
    (g.relayStreamUse src dst).Admitted := by
  refine ⟨rfl, rfl, ?_, rfl, Nat.zero_lt_one⟩
  intro h
  have := congrArg Prod.fst h
  exact (by decide : "07-overlapping-allgather-gemm-fixed.py:372" ≠ "07-overlapping-allgather-gemm-fixed.py:379-387") this

theorem relayBook_valid (src dst : Fin g.w) :
    (g.relayBook src dst).Valid (g.relayStreamUse src dst) := by
  refine ⟨rfl, fun h => h rfl, by simp [relayBook], by simp [relayBook], ?_⟩
  intro a ha
  simp [relayBook] at ha
  subst ha; rfl

theorem relayMarkWord_inj {d₁ s₁ d₂ s₂ : Fin g.w}
    (heq : g.relayMarkWord d₁ s₁ = g.relayMarkWord d₂ s₂) :
    d₁ = d₂ ∧ s₁ = s₂ := by
  have hoff := congrArg Addr.offset heq
  dsimp only [relayMarkWord] at hoff
  have hs : s₁.val = s₂.val := by
    have hq1 : (s₁.val * g.w + d₁.val) / g.w = s₁.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d₁.isLt, Nat.zero_add]
    have hq2 : (s₂.val * g.w + d₂.val) / g.w = s₂.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d₂.isLt, Nat.zero_add]
    have h := congrArg (· / g.w) hoff; dsimp only at h; rw [hq1, hq2] at h; exact h
  have hd : d₁.val = d₂.val := by
    have hm1 : (s₁.val * g.w + d₁.val) % g.w = d₁.val := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d₁.isLt]
    have hm2 : (s₂.val * g.w + d₂.val) % g.w = d₂.val := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d₂.isLt]
    have h := congrArg (· % g.w) hoff; dsimp only at h; rw [hm1, hm2] at h; exact h
  exact ⟨Fin.ext hd, Fin.ext hs⟩

/-- Unique K18 CTA index for a `directK18` pair `(dst, src)`. -/
def k18Idx (dst src : Fin g.w) (hnode : src.val / g.l ≠ dst.val / g.l)
    (hloc : src.val % g.l = dst.val % g.l) : Fin (g.n - 1) :=
  Classical.choose (Routing.unique_direct g.posL src dst hloc.symm (Ne.symm hnode) g.sliceSize)

theorem k18Idx_peer (dst src : Fin g.w) (hnode : src.val / g.l ≠ dst.val / g.l)
    (hloc : src.val % g.l = dst.val % g.l) :
    Routing.peer g.w g.l src.val (g.k18Idx dst src hnode hloc).val = dst.val := by
  have hspec := (Classical.choose_spec (Routing.unique_direct g.posL src dst hloc.symm (Ne.symm hnode) g.sliceSize)).1
  have hdiv : g.w / g.l = g.n := Nat.mul_div_cancel g.n g.posL
  have hvalid : (g.k18Idx dst src hnode hloc).val < g.w / g.l - 1 := by
    rw [hdiv]; exact (g.k18Idx dst src hnode hloc).isLt
  have hsp := Routing.source_peer (w := g.w) (l := g.l) (count := g.sliceSize) (src := src.val) hvalid
  unfold k18Idx at hsp
  change Routing.sourcePeer Publication.wrBody (Publication.registers g.w g.l g.sliceSize src.val _) = _ at hspec
  rw [hsp] at hspec
  exact Int.natCast_inj.mp (Option.some.inj hspec)

theorem peer_lt_w (src : Fin g.w) (i : Fin (g.n - 1)) :
    Routing.peer g.w g.l src.val i.val < g.w := by
  unfold Routing.peer w
  rw [Nat.mul_div_cancel g.n g.posL]
  have hmod1 : src.val % g.l < g.l := Nat.mod_lt _ g.posL
  have hmod2 : (src.val / g.l + i.val + 1) % g.n < g.n := Nat.mod_lt _ g.posNodes
  have h1 : ((src.val / g.l + i.val + 1) % g.n + 1) * g.l ≤ g.n * g.l := Nat.mul_le_mul_right g.l hmod2
  rw [Nat.add_mul, one_mul] at h1
  omega

/-- Destination rank selected by K18 CTA `(src, i)`. -/
def k18Dst (src : Fin g.w) (i : Fin (g.n - 1)) : Fin g.w :=
  ⟨Routing.peer g.w g.l src.val i.val, g.peer_lt_w src i⟩

theorem k18Dst_path (src : Fin g.w) (i : Fin (g.n - 1)) :
    RelayOrder.writerPath g.n g.l g.posL (g.k18Dst src i) src = .directK18 := by
  have hav := Routing.avoids_home_node g.posL src i
  unfold RelayOrder.writerPath k18Dst
  split_ifs with h1 h2 h3
  · exact absurd (congrArg (fun x : Fin (g.n * g.l) => x.val / g.l) h1.symm) hav.1
  · exact absurd h2.symm hav.1
  · rfl
  · exact absurd hav.2.symm h3

theorem k18Idx_of_k18Dst (src : Fin g.w) (i : Fin (g.n - 1)) :
    let dst := g.k18Dst src i
    have hav := Routing.avoids_home_node g.posL src i
    g.k18Idx dst src (Ne.symm hav.1) hav.2.symm = i := by
  intro dst hav
  have huniq := (Classical.choose_spec (Routing.unique_direct g.posL src dst hav.2 hav.1 g.sliceSize)).2
  have hdiv : g.w / g.l = g.n := Nat.mul_div_cancel g.n g.posL
  have hvalid : i.val < g.w / g.l - 1 := by rw [hdiv]; exact i.isLt
  have hsp := Routing.source_peer (w := g.w) (l := g.l) (count := g.sliceSize) (src := src.val) hvalid
  exact (huniq i hsp).symm

/-- Unique producer agent responsible for delivering `(dst, src)` (for `src ≠ dst`). -/
def sliceWriter (dst src : Fin g.w) : Agent :=
  match h : RelayOrder.writerPath g.n g.l g.posL dst src with
  | .localBootstrap => g.intraAgent src dst
  | .directIntra => g.intraAgent src dst
  | .directK18 =>
      have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
      have h' : src.val / g.l ≠ dst.val / g.l ∧ src.val % g.l = dst.val % g.l := by
        rw [h] at hspec; exact ⟨hspec.1, hspec.2.1⟩
      g.k18Agent src (g.k18Idx dst src h'.1 h'.2)
  | .relayed _ => g.relayPutAgent src dst

theorem sliceWriter_k18 (src : Fin g.w) (i : Fin (g.n - 1)) :
    g.sliceWriter (g.k18Dst src i) src = g.k18Agent src i := by
  have hp := g.k18Dst_path src i
  unfold sliceWriter
  split <;> rename_i h
  · rw [hp] at h; cases h
  · rw [hp] at h; cases h
  · dsimp only; congr 1; exact g.k18Idx_of_k18Dst src i
  · rw [hp] at h; cases h

theorem sliceWriter_directIntra {dst src : Fin g.w} (hnode : src.val / g.l = dst.val / g.l) (hne : src ≠ dst) :
    g.sliceWriter dst src = g.intraAgent src dst := by
  have hp : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra := by
    simp [RelayOrder.writerPath, hnode]; exact hne
  unfold sliceWriter
  split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h

theorem sliceWriter_relayed {dst src : Fin g.w} (hnode : src.val / g.l ≠ dst.val / g.l)
    (hloc : src.val % g.l ≠ dst.val % g.l) :
    g.sliceWriter dst src = g.relayPutAgent src dst := by
  have hp : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed (RelayOrder.relayRank g.n g.l g.posL dst src) := by
    simp [RelayOrder.writerPath, hnode, hloc]; exact fun h => hnode (by rw [h])
  unfold sliceWriter
  split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h

private theorem tileCoordEquiv (dst : Fin g.w) :
    ∃ perm : Fin g.total ≃ Fin g.nr × Fin g.nc,
      ∀ t : Fin g.total, (perm t).1.val = (g.shape dst).physRow t.val ∧
        (perm t).2.val = (g.shape dst).colTile t.val := by
  have hhost : Geometry.hostAccepts g.w g.l g.rows g.bm dst.val = Bool.true := by
    have ha := g.accepts dst.val dst.isLt
    unfold Geometry.launchAccepts at ha
    exact (Bool.and_eq_true _ _ |>.mp ha).1
  have hacc := (Geometry.hostAccepts_iff ..).mp hhost
  obtain ⟨sw, hSw⟩ := Geometry.swizzle_permutation hacc.2.2.2.2 g.posW g.posL g.posRows g.posBM dst
  obtain ⟨grid, hGrid⟩ := Grouped.permutation (rows := g.nr) (g.shape dst).posNC (by decide : 0 < 8)
  refine ⟨grid.trans (sw.prodCongr (Equiv.refl _)), fun t => ?_⟩
  have hg := hGrid t
  have h1 : (grid t).1.val = (g.shape dst).rawRow t.val := by
    have := congrArg Prod.fst hg; simpa [Shape.rawRow, Grouped.coords] using this
  have h2 : (grid t).2.val = (g.shape dst).colTile t.val := by
    have := congrArg Prod.snd hg; simpa [Shape.colTile, Grouped.coords] using this
  refine ⟨?_, h2⟩
  change (sw (grid t).1).val = (g.shape dst).physRow t.val
  rw [hSw, h1]; rfl

/-- Disjointness of `tileWriteSet` across distinct tiles `t₁ ≠ t₂` on rank `dst`. -/
theorem tileWriteSet_disjoint (dst : Fin g.w) {t₁ t₂ : Nat}
    (ht1 : t₁ < g.total) (ht2 : t₂ < g.total) (hne : t₁ ≠ t₂)
    {c : BlockCell} (h1 : c ∈ (g.shape dst).tileWriteSet t₁)
    (h2 : c ∈ (g.shape dst).tileWriteSet t₂) : False := by
  rcases c with ⟨reg, off⟩
  obtain ⟨rfl, row1, col1, hoff1, hrm1, hrm2, _, hcn1, hcn2, hc1lt⟩ := h1
  obtain ⟨_, row2, col2, hoff2, hrm1', hrm2', _, hcn1', hcn2', hc2lt⟩ := h2
  have hc1lt' : col1 < g.N := hc1lt
  have hc2lt' : col2 < g.N := hc2lt
  have hoff1' : off = row1 * g.N + col1 := hoff1
  have hoff2' : off = row2 * g.N + col2 := hoff2
  have hrow_eq : row1 = row2 := by
    have hq1 : (row1 * g.N + col1) / g.N = row1 := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hc1lt', Nat.zero_add]
    have hq2 : (row2 * g.N + col2) / g.N = row2 := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hc2lt', Nat.zero_add]
    have hdiv := congrArg (· / g.N) (hoff1'.symm.trans hoff2')
    dsimp only at hdiv; rw [hq1, hq2] at hdiv; exact hdiv
  have hcol_eq : col1 = col2 := by
    have hm1 : (row1 * g.N + col1) % g.N = col1 := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc1lt']
    have hm2 : (row2 * g.N + col2) % g.N = col2 := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc2lt']
    have hmod := congrArg (· % g.N) (hoff1'.symm.trans hoff2')
    dsimp only at hmod; rw [hm1, hm2] at hmod; exact hmod
  subst hrow_eq; subst hcol_eq
  have hpr : (g.shape dst).physRow t₁ = (g.shape dst).physRow t₂ := by
    unfold Shape.offM at hrm1 hrm2 hrm1' hrm2'
    have h1' : row1 / g.bm = (g.shape dst).physRow t₁ := by
      have hlo : (g.shape dst).physRow t₁ * g.bm ≤ row1 := hrm1
      have hhi : row1 < ((g.shape dst).physRow t₁ + 1) * g.bm := by rw [Nat.add_mul, one_mul]; exact hrm2
      have ha := (Nat.le_div_iff_mul_le g.posBM).mpr hlo
      have hb := (Nat.div_lt_iff_lt_mul g.posBM).mpr hhi
      omega
    have h2' : row1 / g.bm = (g.shape dst).physRow t₂ := by
      have hlo : (g.shape dst).physRow t₂ * g.bm ≤ row1 := hrm1'
      have hhi : row1 < ((g.shape dst).physRow t₂ + 1) * g.bm := by rw [Nat.add_mul, one_mul]; exact hrm2'
      have ha := (Nat.le_div_iff_mul_le g.posBM).mpr hlo
      have hb := (Nat.div_lt_iff_lt_mul g.posBM).mpr hhi
      omega
    exact h1'.symm.trans h2'
  have hpc : (g.shape dst).colTile t₁ = (g.shape dst).colTile t₂ := by
    unfold Shape.offN at hcn1 hcn2 hcn1' hcn2'
    have h1' : col1 / g.bn = (g.shape dst).colTile t₁ := by
      have hlo : (g.shape dst).colTile t₁ * g.bn ≤ col1 := hcn1
      have hhi : col1 < ((g.shape dst).colTile t₁ + 1) * g.bn := by rw [Nat.add_mul, one_mul]; exact hcn2
      have ha := (Nat.le_div_iff_mul_le g.posBN).mpr hlo
      have hb := (Nat.div_lt_iff_lt_mul g.posBN).mpr hhi
      omega
    have h2' : col1 / g.bn = (g.shape dst).colTile t₂ := by
      have hlo : (g.shape dst).colTile t₂ * g.bn ≤ col1 := hcn1'
      have hhi : col1 < ((g.shape dst).colTile t₂ + 1) * g.bn := by rw [Nat.add_mul, one_mul]; exact hcn2'
      have ha := (Nat.le_div_iff_mul_le g.posBN).mpr hlo
      have hb := (Nat.div_lt_iff_lt_mul g.posBN).mpr hhi
      omega
    exact h1'.symm.trans h2'
  obtain ⟨perm, hperm⟩ := tileCoordEquiv g dst
  have he1 := hperm ⟨t₁, ht1⟩
  have he2 := hperm ⟨t₂, ht2⟩
  have hpeq : perm ⟨t₁, ht1⟩ = perm ⟨t₂, ht2⟩ := by
    apply Prod.ext
    · exact Fin.ext (by rw [he1.1, he2.1, hpr])
    · exact Fin.ext (by rw [he1.2, he2.2, hpc])
  have hfin := perm.injective hpeq
  exact hne (congrArg Fin.val hfin)

/-- Every matrix coordinate `(r, c) ∈ [0, M) × [0, N)` on rank `dst` is covered by a
K17 CTA `pid < activeCtas`, turn `turn < ctaTurns pid`, and lane `(i, j)`. -/
theorem tile_covers_coord (dst : Fin g.w) {r c : Nat} (hr : r < g.M) (hc : c < g.N) :
    ∃ (pid : Fin g.activeCtas) (turn : Nat) (i : Fin g.bm) (j : Fin g.bn),
      turn < (g.shape dst).ctaTurns pid.val ∧
      (g.shape dst).offM ((g.shape dst).tileId pid.val turn) + i.val = r ∧
      (g.shape dst).offN ((g.shape dst).tileId pid.val turn) + j.val = c := by
  have hrb : r / g.bm < g.nr := by
    unfold nr Geometry.cdiv
    have h1 := Nat.div_le_div_right (show r + g.bm ≤ g.M + g.bm - 1 by omega) (c := g.bm)
    rw [Nat.add_div_right _ g.posBM] at h1; omega
  have hcb : c / g.bn < g.nc := by
    unfold nc Geometry.cdiv
    have h1 := Nat.div_le_div_right (show c + g.bn ≤ g.N + g.bn - 1 by omega) (c := g.bn)
    rw [Nat.add_div_right _ g.posBN] at h1; omega
  obtain ⟨perm, hperm⟩ := tileCoordEquiv g dst
  let tFin : Fin g.total := perm.symm (⟨r / g.bm, hrb⟩, ⟨c / g.bn, hcb⟩)
  have htSpec := hperm tFin
  simp only [tFin, Equiv.apply_symm_apply] at htSpec
  have hpr : (g.shape dst).physRow tFin.val = r / g.bm := htSpec.1.symm
  have hpc : (g.shape dst).colTile tFin.val = c / g.bn := htSpec.2.symm
  let pidVal := tFin.val % g.sms.val
  let turnVal := tFin.val / g.sms.val
  have hpidLt : pidVal < g.activeCtas := by
    unfold activeCtas
    exact lt_min (Nat.mod_lt _ g.posSMS) (lt_of_le_of_lt (Nat.mod_le _ _) tFin.isLt)
  have htid : (g.shape dst).tileId pidVal turnVal = tFin.val := by
    unfold Shape.tileId
    change tFin.val % g.sms.val + tFin.val / g.sms.val * g.sms.val = tFin.val
    rw [Nat.mul_comm, Nat.mod_add_div]
  have hturnLt : turnVal < (g.shape dst).ctaTurns pidVal := by
    change turnVal < g.total / g.sms.val + if pidVal < g.total % g.sms.val then 1 else 0
    have hdiv := Nat.div_add_mod g.total g.sms.val
    have hdivT := Nat.div_add_mod tFin.val g.sms.val
    have htlt := tFin.isLt
    have hpLt : pidVal < g.sms.val := Nat.mod_lt _ g.posSMS
    have hmodLt : g.total % g.sms.val < g.sms.val := Nat.mod_lt _ g.posSMS
    have hsmsPos := g.posSMS
    split
    · rename_i hrem
      by_contra hge
      have hge' : g.total / g.sms.val + 1 ≤ turnVal := by omega
      have hm := Nat.mul_le_mul_left g.sms.val hge'
      rw [Nat.mul_add, Nat.mul_one] at hm
      dsimp only [turnVal, pidVal] at hm hrem ⊢
      omega
    · rename_i hrem
      by_contra hge
      have hge' : g.total / g.sms.val ≤ turnVal := by omega
      have hm := Nat.mul_le_mul_left g.sms.val hge'
      dsimp only [turnVal, pidVal] at hm hrem ⊢
      omega
  refine ⟨⟨pidVal, hpidLt⟩, turnVal, ⟨r % g.bm, Nat.mod_lt _ g.posBM⟩, ⟨c % g.bn, Nat.mod_lt _ g.posBN⟩,
    hturnLt, ?_, ?_⟩
  · change (g.shape dst).physRow ((g.shape dst).tileId pidVal turnVal) * g.bm + r % g.bm = r
    rw [htid, hpr, Nat.mul_comm, Nat.div_add_mod]
  · change (g.shape dst).colTile ((g.shape dst).tileId pidVal turnVal) * g.bn + c % g.bn = c
    rw [htid, hpc, Nat.mul_comm, Nat.div_add_mod]

/-! ### Section 2: `T07PC`, 4-role programs (with quoted `repairedConsumer` via `agentProgramLocal`), and `SoundLaunch` -/

/-- Program counter for the whole-launch T07 model. -/
inductive T07PC where
  | k18Start
  | k18Done
  | intraStart
  | intraDone
  | relayWait
  | relayMark
  | relayWaitDone
  | relayPutWait
  | relayPut
  | relayPutDone
  | k17Start
  | k17Wait (turn q : Nat) (ret : Option MemCell)

/-- Purely empty, non-failing segment used by communication stream roles. -/
def noopSegment (a : Agent) : Segment where
  agent := a
  run := some
  reads := fun _ => ∅
  writes := fun _ => ∅

theorem noopSegment_footprintSound (a : Agent) : (noopSegment a).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by cases h; exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ _ _ hl := ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => False.elim hp, hl⟩⟩

def failSegment (a : Agent) : Segment where
  agent := a
  run := fun _ => none
  reads := fun _ => ∅
  writes := fun _ => ∅

/-- Purely local entry guard for K17 CTA `pid` on rank `dst`. -/
def k17StartGuard (_dst : Fin g.w) (pid : Nat) (s : BlockState) : Prop :=
  s.pids 0 = pid ∧
  s.regs .int [] "M" = some (Tile.scalar (g.M : Int)) ∧
  s.regs .int [] "N" = some (Tile.scalar (g.N : Int)) ∧
  s.regs .int [] "K" = some (Tile.scalar (g.K : Int))

/-- Purely local wait-continuation guard for K17 CTA `pid` on rank `dst`. -/
def k17WaitGuard (dst : Fin g.w) (pid turn q : Nat) (ret : Option MemCell) (s : BlockState) : Prop :=
  turn < (g.shape dst).ctaTurns pid ∧
  q ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid turn) ∧
  ret = some (MemCell.of .nat g.value) ∧
  (g.shape dst).WaitReady pid turn s

private theorem sameLocal_regs {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    (σ₁.view a).regs = (σ₂.view a).regs := by
  unfold DistState.SameLocal at hl; simpa using congrArg BlockState.regs hl

private theorem sameLocal_pids {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    (σ₁.view a).pids = (σ₂.view a).pids := by
  unfold DistState.SameLocal at hl; simpa using congrArg BlockState.pids hl

private theorem k17StartGuard_of_sameLocal {dst : Fin g.w} {pid : Nat} {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    g.k17StartGuard dst pid (σ₁.view a) ↔ g.k17StartGuard dst pid (σ₂.view a) := by
  unfold k17StartGuard
  rw [sameLocal_pids hl, sameLocal_regs hl]

private theorem k17WaitGuard_of_sameLocal {dst : Fin g.w} {pid turn q : Nat} {ret : Option MemCell}
    {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    g.k17WaitGuard dst pid turn q ret (σ₁.view a) ↔ g.k17WaitGuard dst pid turn q ret (σ₂.view a) := by
  have hr := sameLocal_regs hl
  have hwr : (g.shape dst).WaitReady pid turn (σ₁.view a) ↔ (g.shape dst).WaitReady pid turn (σ₂.view a) := by
    constructor <;> intro h
    · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        rw [← hr]
      · exact h.stat.regM
      · exact h.stat.regN
      · exact h.stat.regK
      · exact h.stat.numM
      · exact h.stat.numN
      · exact h.stat.kTiles
      · exact h.stat.numTiles
      · exact h.stat.nodeId
      · exact h.stat.nnodes
      · exact h.stat.descA
      · exact h.stat.descB
      · exact h.stat.descC
      · exact h.stat.mPerRank
      · exact h.stat.perRankReg
      · exact h.stat.groupSpan
      · exact h.tileIdReg
      · exact h.kiReg
      · exact h.offMReg
      · exact h.offNReg
      · exact h.readyReg
      · exact h.accReg
    · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        rw [hr]
      · exact h.stat.regM
      · exact h.stat.regN
      · exact h.stat.regK
      · exact h.stat.numM
      · exact h.stat.numN
      · exact h.stat.kTiles
      · exact h.stat.numTiles
      · exact h.stat.nodeId
      · exact h.stat.nnodes
      · exact h.stat.descA
      · exact h.stat.descB
      · exact h.stat.descC
      · exact h.stat.mPerRank
      · exact h.stat.perRankReg
      · exact h.stat.groupSpan
      · exact h.tileIdReg
      · exact h.kiReg
      · exact h.offMReg
      · exact h.offNReg
      · exact h.readyReg
      · exact h.accReg
  unfold k17WaitGuard; rw [hwr]

/-- K17 consumer CTA program: executes the literal quoted `repairedConsumer` body via
`agentProgramLocal` on every reachable cut (`body.start` and `resumedCursor pid turn q`). -/
def k17Program (dst : Fin g.w) (pid : Fin g.activeCtas) : AgentProgram T07PC :=
  let cfg := g.shape dst
  let a := g.k17Agent dst pid
  let ap := agentProgramLocal (cfg.k17Args a)
  { segment := fun pc =>
      match pc with
      | .k17Start =>
          { agent := a
            run := fun σ => if g.k17StartGuard dst pid.val (σ.view a) then (ap.segment cfg.body.start).run σ else none
            reads := fun σ => if g.k17StartGuard dst pid.val (σ.view a) then (ap.segment cfg.body.start).reads σ else ∅
            writes := fun σ => if g.k17StartGuard dst pid.val (σ.view a) then (ap.segment cfg.body.start).writes σ else ∅ }
      | .k17Wait turn q ret =>
          { agent := a
            run := fun σ => if g.k17WaitGuard dst pid.val turn q ret (σ.view a) then (ap.segment (cfg.resumedCursor pid.val turn q)).run σ else none
            reads := fun σ => if g.k17WaitGuard dst pid.val turn q ret (σ.view a) then (ap.segment (cfg.resumedCursor pid.val turn q)).reads σ else ∅
            writes := fun σ => if g.k17WaitGuard dst pid.val turn q ret (σ.view a) then (ap.segment (cfg.resumedCursor pid.val turn q)).writes σ else ∅ }
      | _ => failSegment a
    next := fun pc σ =>
      match pc with
      | .k17Start =>
          if g.k17StartGuard dst pid.val (σ.view a) then
            .emitGroup ⟨a, cfg.waitEvent (cfg.rankBeg pid.val), .noValue⟩ []
              (fun vs => .k17Wait 0 (cfg.rankBeg pid.val) (vs.head?.join))
          else .finish
      | .k17Wait turn q ret =>
          if g.k17WaitGuard dst pid.val turn q ret (σ.view a) then
            if q < cfg.rankEnd (cfg.tileId pid.val turn) then
              .emitGroup ⟨a, cfg.waitEvent (q + 1), .noValue⟩ []
                (fun vs => .k17Wait turn (q + 1) (vs.head?.join))
            else if turn + 1 < cfg.ctaTurns pid.val then
              let nb := cfg.rankBeg (cfg.tileId pid.val (turn + 1))
              .emitGroup ⟨a, cfg.waitEvent nb, .noValue⟩ []
                (fun vs => .k17Wait (turn + 1) nb (vs.head?.join))
            else .finish
          else .finish
      | _ => .finish }

/-- K18 inter-node producer CTA program (emitting the blocking put-with-signal for `(src, i)`). -/
def k18Program (src : Fin g.w) (i : Fin (g.n - 1)) : AgentProgram T07PC :=
  let a := g.k18Agent src i
  let peer := Routing.peer g.w g.l src.val i.val
  { segment := fun pc => match pc with | .k18Start | .k18Done => noopSegment a | _ => failSegment a
    next := fun pc _ =>
      match pc with
      | .k18Start => .emitGroup ⟨a, .initiate (g.copyTransfer src.val src.val peer), .noValue⟩ [] (fun _ => .k18Done)
      | _ => .finish }

/-- Direct intra-node producer CTA program (`put_segment_signal` in
`cp_engine_producer_all_gather_put` loop 1, lines 358–366): a single E-NV8
`putmem_signal_block` transfer bundling payload delivery and `.shmem .release` signal
(lowered verbatim from the quoted kernel in `RelayOrder.put_segment_signal_prepare`; equated
with `g.copyTransfer` by `putSegmentTransfer_eq_copyTransfer` in the `T07AllSchedules` client). -/
def intraProgram (src dst : Fin g.w) : AgentProgram T07PC :=
  let a := g.intraAgent src dst
  { segment := fun pc => match pc with | .intraStart | .intraDone => noopSegment a | _ => failSegment a
    next := fun pc _ =>
      match pc with
      | .intraStart => .emitGroup ⟨a, .initiate (g.copyTransfer src.val src.val dst.val), .noValue⟩ [] (fun _ => .intraDone)
      | _ => .finish }

/-- Two-hop intra-node relay waiter CTA program (`await_forward` in
`cp_engine_producer_all_gather_put` loop 2, line 372): issues the NVSHMEM `.shmem .acquire`
wait matching `RelayOrder.await_forward_prepare`, then emits the B3(b) completion marker
`(g.relayBook src dst).release` on rank `relay`'s private stream-order word. -/
def relayWaitProgram (src dst : Fin g.w) : AgentProgram T07PC :=
  let relay := RelayOrder.relayRank g.n g.l g.posL dst src
  let a := g.relayWaitAgent src dst
  { segment := fun pc => match pc with | .relayWait | .relayMark | .relayWaitDone => noopSegment a | _ => failSegment a
    next := fun pc _ =>
      match pc with
      | .relayWait => .emitGroup ⟨a, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ [] (fun _ => .relayMark)
      | .relayMark => .emitGroup ⟨a, (g.relayBook src dst).release, .noValue⟩ [] (fun _ => .relayWaitDone)
      | _ => .finish }

/-- Two-hop intra-node relay putter CTA program (`put_segment_signal` in
`cp_engine_producer_all_gather_put` loop 2, lines 379–387): acquires the B3(b) start marker
`(g.relayBook src dst).acquire` on rank `relay`, then issues the single E-NV8
`putmem_signal_block` transfer matching `RelayOrder.put_segment_signal_prepare`. -/
def relayPutProgram (src dst : Fin g.w) : AgentProgram T07PC :=
  let relay := RelayOrder.relayRank g.n g.l g.posL dst src
  let a := g.relayPutAgent src dst
  { segment := fun pc => match pc with | .relayPutWait | .relayPut | .relayPutDone => noopSegment a | _ => failSegment a
    next := fun pc _ =>
      match pc with
      | .relayPutWait => .emitGroup ⟨a, (g.relayBook src dst).acquire, .noValue⟩ [] (fun _ => .relayPut)
      | .relayPut => .emitGroup ⟨a, .initiate (g.copyTransfer relay.val src.val dst.val), .noValue⟩ [] (fun _ => .relayPutDone)
      | _ => .finish }

/-- Inactive fallback program for unlaunched agents. -/
def idleProgram (a : Agent) : AgentProgram T07PC where
  segment _ := failSegment a
  next _ _ := .finish

/-- Classify an arbitrary `Agent` into its unique active role (if any). -/
inductive AgentRole (g : GlobalShape) where
  | k18 (src : Fin g.w) (i : Fin (g.n - 1))
  | intra (src dst : Fin g.w) (hnode : src.val / g.l = dst.val / g.l) (hne : src ≠ dst)
  | k17 (dst : Fin g.w) (pid : Fin g.activeCtas)
  | relayWait (src dst : Fin g.w) (hnode : src.val / g.l ≠ dst.val / g.l) (hloc : src.val % g.l ≠ dst.val % g.l)
  | relayPut (src dst : Fin g.w) (hnode : src.val / g.l ≠ dst.val / g.l) (hloc : src.val % g.l ≠ dst.val % g.l)
  | idle

/-- Decode an `Agent` into its unique `AgentRole`. -/
def classifyAgent (a : Agent) : AgentRole g :=
  match a with
  | .cta ⟨r, [p0, 0]⟩ =>
      if hr : r < g.w then
        if hi : p0 < g.n - 1 then .k18 ⟨r, hr⟩ ⟨p0, hi⟩ else .idle
      else .idle
  | .cta ⟨r, [p0, 1]⟩ =>
      if hr : r < g.w then
        if hd : p0 < g.w then
          if hnode : r / g.l = p0 / g.l then
            if hne : (⟨r, hr⟩ : Fin g.w) ≠ ⟨p0, hd⟩ then .intra ⟨r, hr⟩ ⟨p0, hd⟩ hnode hne else .idle
          else .idle
        else .idle
      else .idle
  | .cta ⟨r, [p0, 2]⟩ =>
      if hr : r < g.w then
        if hp : p0 < g.activeCtas then .k17 ⟨r, hr⟩ ⟨p0, hp⟩ else .idle
      else .idle
  | .cta ⟨r, [p0, 3]⟩ =>
      let srcV := p0 / g.w
      let dstV := p0 % g.w
      if hs : srcV < g.w then
        if hd : dstV < g.w then
          if hnode : srcV / g.l ≠ dstV / g.l then
            if hloc : srcV % g.l ≠ dstV % g.l then
              if r = (RelayOrder.relayRank g.n g.l g.posL ⟨dstV, hd⟩ ⟨srcV, hs⟩).val then
                .relayWait ⟨srcV, hs⟩ ⟨dstV, hd⟩ hnode hloc
              else .idle
            else .idle
          else .idle
        else .idle
      else .idle
  | .cta ⟨r, [p0, 4]⟩ =>
      let srcV := p0 / g.w
      let dstV := p0 % g.w
      if hs : srcV < g.w then
        if hd : dstV < g.w then
          if hnode : srcV / g.l ≠ dstV / g.l then
            if hloc : srcV % g.l ≠ dstV % g.l then
              if r = (RelayOrder.relayRank g.n g.l g.posL ⟨dstV, hd⟩ ⟨srcV, hs⟩).val then
                .relayPut ⟨srcV, hs⟩ ⟨dstV, hd⟩ hnode hloc
              else .idle
            else .idle
          else .idle
        else .idle
      else .idle
  | _ => .idle

theorem classify_k18 (src : Fin g.w) (i : Fin (g.n - 1)) :
    g.classifyAgent (g.k18Agent src i) = .k18 src i := by
  simp [classifyAgent, k18Agent, src.isLt, i.isLt]

theorem classify_intra (src dst : Fin g.w) (hnode : src.val / g.l = dst.val / g.l) (hne : src ≠ dst) :
    g.classifyAgent (g.intraAgent src dst) = .intra src dst hnode hne := by
  simp [classifyAgent, intraAgent, src.isLt, dst.isLt, hnode, hne]

theorem classify_k17 (dst : Fin g.w) (pid : Fin g.activeCtas) :
    g.classifyAgent (g.k17Agent dst pid) = .k17 dst pid := by
  simp [classifyAgent, k17Agent, dst.isLt, pid.isLt]

theorem classify_relayWait (src dst : Fin g.w) (hnode : src.val / g.l ≠ dst.val / g.l)
    (hloc : src.val % g.l ≠ dst.val % g.l) :
    g.classifyAgent (g.relayWaitAgent src dst) = .relayWait src dst hnode hloc := by
  have hdiv : (src.val * g.w + dst.val) / g.w = src.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt dst.isLt, Nat.zero_add]
  have hmod : (src.val * g.w + dst.val) % g.w = dst.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt dst.isLt]
  unfold classifyAgent relayWaitAgent
  simp only [hdiv, hmod, src.isLt, dst.isLt, dite_true, Fin.eta]
  rw [dif_pos hnode, dif_pos hloc]; simp

theorem classify_relayPut (src dst : Fin g.w) (hnode : src.val / g.l ≠ dst.val / g.l)
    (hloc : src.val % g.l ≠ dst.val % g.l) :
    g.classifyAgent (g.relayPutAgent src dst) = .relayPut src dst hnode hloc := by
  have hdiv : (src.val * g.w + dst.val) / g.w = src.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt dst.isLt, Nat.zero_add]
  have hmod : (src.val * g.w + dst.val) % g.w = dst.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt dst.isLt]
  unfold classifyAgent relayPutAgent
  simp only [hdiv, hmod, src.isLt, dst.isLt, dite_true, Fin.eta]
  rw [dif_pos hnode, dif_pos hloc]; simp

private theorem classifyAgent_eq_k18 {a : Agent} {src : Fin g.w} {i : Fin (g.n - 1)}
    (hcls : g.classifyAgent a = .k18 src i) : a = g.k18Agent src i := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 0] =>
      dsimp only [classifyAgent] at hcls
      split_ifs at hcls
      cases hcls; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [classifyAgent] at hcls; cases hcls
    | [_, 1] | [_, 2] | [_, 3] | [_, 4] => dsimp only [classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [classifyAgent] at hcls; cases hcls

private theorem classifyAgent_eq_intra {a : Agent} {src dst : Fin g.w} {hn : src.val / g.l = dst.val / g.l} {hne : src ≠ dst}
    (hcls : g.classifyAgent a = .intra src dst hn hne) : a = g.intraAgent src dst := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 1] =>
      dsimp only [classifyAgent] at hcls
      split_ifs at hcls
      cases hcls; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 2] | [_, 3] | [_, 4] => dsimp only [classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [classifyAgent] at hcls; cases hcls

private theorem classifyAgent_eq_k17 {a : Agent} {dst : Fin g.w} {pid : Fin g.activeCtas}
    (hcls : g.classifyAgent a = .k17 dst pid) : a = g.k17Agent dst pid := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 2] =>
      dsimp only [classifyAgent] at hcls
      split_ifs at hcls
      cases hcls; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 1] | [_, 3] | [_, 4] => dsimp only [classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [classifyAgent] at hcls; cases hcls

private theorem classifyAgent_eq_relayWait {a : Agent} {src dst : Fin g.w} {hn : src.val / g.l ≠ dst.val / g.l} {hl : src.val % g.l ≠ dst.val % g.l}
    (hcls : g.classifyAgent a = .relayWait src dst hn hl) : a = g.relayWaitAgent src dst := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 3] =>
      dsimp only [classifyAgent] at hcls
      split_ifs at hcls with hs hd hnode hloc hr
      cases hcls
      unfold relayWaitAgent
      have hp0 : p0 = p0 / g.w * g.w + p0 % g.w := by rw [Nat.mul_comm]; exact (Nat.div_add_mod p0 g.w).symm
      cases hr; simp only [← hp0]; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 1] | [_, 2] | [_, 4] => dsimp only [classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [classifyAgent] at hcls; cases hcls

private theorem classifyAgent_eq_relayPut {a : Agent} {src dst : Fin g.w} {hn : src.val / g.l ≠ dst.val / g.l} {hl : src.val % g.l ≠ dst.val % g.l}
    (hcls : g.classifyAgent a = .relayPut src dst hn hl) : a = g.relayPutAgent src dst := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 4] =>
      dsimp only [classifyAgent] at hcls
      split_ifs at hcls with hs hd hnode hloc hr
      cases hcls
      unfold relayPutAgent
      have hp0 : p0 = p0 / g.w * g.w + p0 % g.w := by rw [Nat.mul_comm]; exact (Nat.div_add_mod p0 g.w).symm
      cases hr; simp only [← hp0]; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 1] | [_, 2] | [_, 3] => dsimp only [classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [classifyAgent] at hcls; cases hcls

/-- The whole-launch T07 `Launch` combining K18, direct intra-node `put_segment_signal`,
separate 2-hop relay `await_forward` and `put_segment_signal` agents (ordered by signed
B3(b) `same_rank_current_stream_order`), and quoted K17 persistent GEMM consumers across
all `n * l` ranks. -/
def t07Launch (w : CellWrites) : Launch T07PC where
  program a :=
    match g.classifyAgent a with
    | .k18 src i => g.k18Program src i
    | .intra src dst _ _ => g.intraProgram src dst
    | .k17 dst pid => g.k17Program dst pid
    | .relayWait src dst _ _ => g.relayWaitProgram src dst
    | .relayPut src dst _ _ => g.relayPutProgram src dst
    | .idle => idleProgram a
  start a :=
    match g.classifyAgent a with
    | .k18 _ _ => some .k18Start
    | .intra _ _ _ _ => some .intraStart
    | .k17 _ _ => some .k17Start
    | .relayWait _ _ _ _ => some .relayWait
    | .relayPut _ _ _ _ => some .relayPutWait
    | .idle => none
  symm := fun name => name == "A" || name == "ready"
  reach := .global
  gridRank := fun _ => 2
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private theorem k17Args_byteRangeRespects (dst : Fin g.w) (a : Agent) (Q : Set BlockCell) :
    ((g.shape dst).k17Args a).ByteRangeRespects Q := by
  intro s t _ p off n; rfl

private theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₂ σ₁ := by
  have hr := (congrArg BlockState.regs hl).symm
  have hp := (congrArg BlockState.pids hl).symm
  have hu := (congrArg BlockState.undef hl).symm
  have hn := (congrArg BlockState.numPids hl).symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a; cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem blockAgree_of_agreesOn {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {Q : Set BlockCell} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn ((fun x : BlockCell => ViewName.address a x.1 x.2) '' Q) σ₁ σ₂)
    (hl : DistState.SameLocal a σ₁ σ₂) :
    BlockAgree Q (σ₁.view a) (σ₂.view a) := by
  unfold DistState.SameLocal at hl
  refine ⟨?_, by simpa using congrArg BlockState.regs hl, by simpa using congrArg BlockState.pids hl,
    by simpa using congrArg BlockState.undef hl, by simpa using congrArg BlockState.numPids hl⟩
  intro r off hmem
  have h1 := hag (ViewName.address a r off) ⟨(r, off), hmem, rfl⟩
  have hv := ViewName.visible_address a r off
  have hn := ViewName.name_address a r off hv
  rw [DistState.view_eq_subView, DistState.view_eq_subView]
  have hm1 := DistState.subView_mem_visible σ₁ ha (ViewName.address a r off) hv
  have hm2 := DistState.subView_mem_visible σ₂ ha (ViewName.address a r off) hv
  rw [hn] at hm1 hm2
  exact hm1.trans (h1.trans hm2.symm)

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have hr12 : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs h12
  have hr23 : (σ₂.view a).regs = (σ₃.view a).regs := by simpa using congrArg BlockState.regs h23
  have hp12 : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids h12
  have hp23 : (σ₂.view a).pids = (σ₃.view a).pids := by simpa using congrArg BlockState.pids h23
  have hu12 : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef h12
  have hu23 : (σ₂.view a).undef = (σ₃.view a).undef := by simpa using congrArg BlockState.undef h23
  have hn12 : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids h12
  have hn23 : (σ₂.view a).numPids = (σ₃.view a).numPids := by simpa using congrArg BlockState.numPids h23
  have hr := hr12.trans hr23
  have hp := hp12.trans hp23
  have hu := hu12.trans hu23
  have hn := hn12.trans hn23
  cases h1 : σ₁.view a; cases h3 : σ₃.view a
  rw [h1, h3] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem setView_setView (σ : DistState) (a : Agent) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
  cases a with
  | rank _ => rfl
  | cta c =>
    change write (write σ (.cta c) b₁) (.cta c) b₂ = write σ (.cta c) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.cta c) p <;> simp [hv]
    · funext t; by_cases ht : t = .cta c <;> simp [Function.update, ht]
  | group c g0 =>
    change write (write σ (.group c g0) b₁) (.group c g0) b₂ = write σ (.group c g0) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.group c g0) p <;> simp [hv]
    · funext t; by_cases ht : t = .group c g0 <;> simp [Function.update, ht]
  | thread c g0 t0 =>
    change write (write σ (.thread c g0 t0) b₁) (.thread c g0 t0) b₂ = write σ (.thread c g0 t0) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.thread c g0 t0) p <;> simp [hv]
    · funext t; by_cases ht : t = .thread c g0 t0 <;> simp [Function.update, ht]

private theorem resumedCursor_eq (g : GlobalShape) (dst : Fin g.w) (pid turn q : Nat) :
    (g.shape dst).resumedCursor pid turn q =
      { (g.shape dst).waitCursor pid turn q with
        readLanes := [],
        returned := some (⟨"__triton_dist_site0_result", .nat, []⟩, [(0, MemCell.of .nat g.value)]) } := by
  have hlt : (g.shape dst).value < 18446744073709551616 := by
    change g.value < 18446744073709551616; have := g.valFits; omega
  simp [Shape.resumedCursor, Shape.waitCursor, Shape.waitSiteGroup, Shape.waitEvent,
    Cursor.resume, validResultWord, Option.filter, hlt]
  exact ⟨rfl, rfl⟩

private theorem viewName_address_plain (a : Agent) (reg : RegionName) (off : Nat)
    (hreg : reg.name.toList.head? ≠ some '@') :
    ViewName.address a reg off = ⟨.global a.rankOf, reg, off⟩ := by
  have h1 : ViewName.ofSpace a (.global a.rankOf) reg = reg := ViewName.plain_home a reg hreg
  have h2 := ViewName.address_name a ⟨.global a.rankOf, reg, off⟩ (ViewName.visible_global a a.rankOf reg off)
  change ViewName.address a (ViewName.ofSpace a (.global a.rankOf) reg) off = ⟨.global a.rankOf, reg, off⟩ at h2
  rwa [h1] at h2

private theorem cell_setView_plain {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {r : Rank} (hr : a.rankOf = r) (σ : DistState) (b : BlockState)
    (reg : RegionName) (off : Nat) (hreg : reg.name.toList.head? ≠ some '@') :
    (σ.setView a b).cell ⟨.global r, reg, off⟩ = b.mem reg off := by
  rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_global a r reg off)]
  have h1 : ViewName.ofSpace a (.global a.rankOf) reg = reg := ViewName.plain_home a reg hreg
  have hname : ViewName.name a ⟨.global r, reg, off⟩ (ViewName.visible_global a r reg off) = reg := by
    subst hr; exact h1
  rw [hname]

private theorem cell_setView_of_same_mem {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {s' : BlockState} (hmem : s'.mem = (σ.view a).mem) (p : Addr) :
    (σ.setView a s').cell p = σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha s' p hv, hmem, DistState.view_eq_subView,
      DistState.subView_mem_visible σ ha p hv]
  · exact DistState.cell_setSubView_of_not_visible σ a s' p hv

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

/-- `FootprintSound` for a locally guarded `agentProgramLocal` cursor whose `prepare`
and `enter` succeed on every state satisfying the purely local guard `G`. -/
private theorem guarded_agentProgramLocal_footprintSound {args : LaunchArgs} {c : Cta}
    {pc : Cursor} {G : BlockState → Prop}
    (ha : args.agent.cta? = some c)
    (hbr : ∀ Q, args.ByteRangeRespects Q)
    (hG : ∀ σ₁ σ₂, DistState.SameLocal args.agent σ₁ σ₂ → (G (σ₁.view args.agent) ↔ G (σ₂.view args.agent)))
    (hprep : ∀ σ : DistState, G (σ.view args.agent) → ∃ cut, pc.prepare args (σ.view args.agent) = some cut)
    (hent : ∀ σ : DistState, G (σ.view args.agent) → ∃ s', pc.enter (σ.view args.agent) = some s' ∧
      enterDist args pc σ = some (σ.setView args.agent s')) :
    ({ agent := args.agent
       run := fun σ => if G (σ.view args.agent) then ((agentProgramLocal args).segment pc).run σ else none
       reads := fun σ => if G (σ.view args.agent) then ((agentProgramLocal args).segment pc).reads σ else ∅
       writes := fun σ => if G (σ.view args.agent) then ((agentProgramLocal args).segment pc).writes σ else ∅ } : Segment).FootprintSound := by
  have hprepLoc : ∀ σ : DistState, G (σ.view args.agent) → ∃ cut, prepareLocal args pc σ = some cut := by
    intro σ hg
    obtain ⟨cut, hc⟩ := hprep σ hg
    refine ⟨cut, ?_⟩
    simp [prepareLocal, ha, hc]
  constructor
  · intro σ σ' hrun p hp
    dsimp only at hrun hp
    by_cases hg : G (σ.view args.agent)
    · rw [if_pos hg] at hrun hp
      obtain ⟨cut, hpc⟩ := hprepLoc σ hg
      obtain ⟨s', hs', hed⟩ := hent σ hg
      simp only [agentProgramLocal, hpc, hed, bind, Option.bind_some] at hrun hp
      have hfr := (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).frame _ _ hrun p hp
      have hcell : (σ.setView args.agent s').cell p = σ.cell p :=
        cell_setView_of_same_mem ha σ (cursor_enter_preserves hs').1 p
      exact hfr.trans hcell
    · rw [if_neg hg] at hrun; cases hrun
  · intro σ σ' hrun
    dsimp only at hrun
    by_cases hg : G (σ.view args.agent)
    · rw [if_pos hg] at hrun
      obtain ⟨cut, hpc⟩ := hprepLoc σ hg
      obtain ⟨s', _, hed⟩ := hent σ hg
      simp only [agentProgramLocal, hpc, hed, bind, Option.bind_some] at hrun
      obtain ⟨⟨b, hb⟩, hconf⟩ := (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).confined _ _ hrun
      refine ⟨⟨b, ?_⟩, ?_⟩
      · exact hb.trans (setView_setView σ args.agent s' b)
      · intro a hna hnb
        have hne : a ≠ args.agent := fun heq => hna (heq ▸ agent_within_refl a)
        exact sameLocal_trans (DistState.sameLocal_setView_ne σ hne s') (hconf a hna hnb)
    · rw [if_neg hg] at hrun; cases hrun
  · intro σ₁ σ₂ hag hl
    change DistState.SameLocal args.agent σ₁ σ₂ at hl
    by_cases hg1 : G (σ₁.view args.agent)
    · have hg2 : G (σ₂.view args.agent) := (hG σ₁ σ₂ hl).mp hg1
      dsimp only at hag ⊢
      rw [if_pos hg1] at hag
      simp only [hg1, hg2, ite_true]
      obtain ⟨cut₁, hpc₁⟩ := hprepLoc σ₁ hg1
      obtain ⟨s₁', hs₁', hed₁⟩ := hent σ₁ hg1
      obtain ⟨s₂', hs₂', hed₂⟩ := hent σ₂ hg2
      have hvs1 : (σ₁.setView args.agent s₁').view args.agent = s₁' := view_setView_of_enter ha σ₁ hs₁'
      have hvs2 : (σ₂.setView args.agent s₂').view args.agent = s₂' := view_setView_of_enter ha σ₂ hs₂'
      have hp₁ : pc.prepare args (σ₁.view args.agent) = some cut₁ := by
        simp [prepareLocal, ha] at hpc₁; exact hpc₁
      let Q := (stmtsFoot cut₁.evaluated.code s₁').1
      have hreads1 : ((agentProgramLocal args).segment pc).reads σ₁ = (fun x : BlockCell => ViewName.address args.agent x.1 x.2) '' Q := by
        simp only [agentProgramLocal, hpc₁, hed₁, Segment.ofStmts, hvs1]
        rfl
      rw [hreads1] at hag
      have hba : BlockAgree Q (σ₁.view args.agent) (σ₂.view args.agent) :=
        blockAgree_of_agreesOn ha hag hl
      obtain ⟨cut₂, hp₂, _, hcode, _⟩ := Cursor.prepare_frame (hbr Q) hp₁ hs₁' hba (Set.Subset.refl Q)
      have hpc₂ : prepareLocal args pc σ₂ = some cut₂ := by simp [prepareLocal, ha, hp₂]
      have hed_sameLocal : DistState.SameLocal args.agent (σ₁.setView args.agent s₁') (σ₂.setView args.agent s₂') := by
        unfold Cursor.enter at hs₁' hs₂'
        cases hinv : pc.invalid <;> simp only [hinv] at hs₁' hs₂'
        · cases hret : pc.returned with
          | none =>
            simp only [hret] at hs₁' hs₂'
            rcases Option.some.inj hs₁' with rfl; rcases Option.some.inj hs₂' with rfl
            simpa only [DistState.SameLocal, hvs1, hvs2] using hl
          | some pair =>
            simp only [hret, guard, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at hs₁' hs₂'
            rcases hs₁' with ⟨_, _, v1, hv1, rfl⟩
            rcases hs₂' with ⟨_, _, v2, hv2, rfl⟩
            rw [hv1] at hv2; cases Option.some.inj hv2
            simp only [DistState.SameLocal, hvs1, hvs2]
            unfold DistState.SameLocal at hl
            have hr : (σ₁.view args.agent).regs = (σ₂.view args.agent).regs := by simpa using congrArg BlockState.regs hl
            have hp : (σ₁.view args.agent).pids = (σ₂.view args.agent).pids := by simpa using congrArg BlockState.pids hl
            have hu : (σ₁.view args.agent).undef = (σ₂.view args.agent).undef := by simpa using congrArg BlockState.undef hl
            have hn : (σ₁.view args.agent).numPids = (σ₂.view args.agent).numPids := by simpa using congrArg BlockState.numPids hl
            cases h1 : σ₁.view args.agent; cases h2 : σ₂.view args.agent
            rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
            cases hr; cases hp; cases hu; cases hn; rfl
        · cases hs₁'
      have hed_agrees : DistState.AgreesOn ((Segment.ofStmts args.agent cut₁.evaluated.code).reads (σ₁.setView args.agent s₁'))
          (σ₁.setView args.agent s₁') (σ₂.setView args.agent s₂') := by
        intro p hp
        rw [cell_setView_of_same_mem ha σ₁ (cursor_enter_preserves hs₁').1 p,
            cell_setView_of_same_mem ha σ₂ (cursor_enter_preserves hs₂').1 p]
        apply hag
        simpa [Segment.ofStmts, hvs1, Q] using hp
      have hseg := Segment.ofStmts_footprintSound_of_cta ha cut₁.evaluated.code
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine _ _ hed_agrees hed_sameLocal
      refine ⟨?_, ?_, ?_⟩
      · simp only [agentProgramLocal, hpc₁, hpc₂, hed₁, hed₂, hcode]; exact hr
      · simp only [agentProgramLocal, hpc₁, hpc₂, hed₁, hed₂, hcode]; exact hw
      · intro σ₁' hrun₁
        simp only [agentProgramLocal, hpc₁, hed₁, bind, Option.bind_some] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        refine ⟨σ₂', ?_, ?_, hlocW⟩
        · simp only [agentProgramLocal, hpc₂, hed₂, hcode, bind, Option.bind_some]; exact hrun₂
        · simp only [agentProgramLocal, hpc₁, hed₁]; exact hagW
    · have hg2 : ¬ G (σ₂.view args.agent) := fun h => hg1 ((hG σ₁ σ₂ hl).mpr h)
      refine ⟨by simp [hg1, hg2], by simp [hg1, hg2], fun _ h => by simp [hg1] at h⟩

/-- Unconditional `SoundLaunch` for `t07Launch g w`. -/
theorem t07_soundLaunch (w : CellWrites) : SoundLaunch (g.t07Launch w) where
  localNext := by
    intro a pc σ₁ σ₂ _ hl
    dsimp only [t07Launch]
    cases hcls : g.classifyAgent a with
    | k18 src i => cases pc <;> rfl
    | intra src dst _ _ => cases pc <;> rfl
    | relayWait src dst _ _ => cases pc <;> rfl
    | relayPut src dst _ _ => cases pc <;> rfl
    | idle => rfl
    | k17 dst pid =>
      have ha : a = g.k17Agent dst pid := classifyAgent_eq_k17 g hcls
      subst ha
      cases pc with
      | k17Start =>
        dsimp only [k17Program]
        have hl' : DistState.SameLocal (g.k17Agent dst pid) σ₁ σ₂ := by
          simpa [t07Launch, hcls, k17Program] using hl
        have hiff := g.k17StartGuard_of_sameLocal (dst := dst) (pid := pid.val) hl'
        by_cases h1 : g.k17StartGuard dst pid.val (σ₁.view (g.k17Agent dst pid))
        · rw [if_pos h1, if_pos (hiff.mp h1)]
        · rw [if_neg h1, if_neg (fun h2 => h1 (hiff.mpr h2))]
      | k17Wait turn q ret =>
        dsimp only [k17Program]
        have hl' : DistState.SameLocal (g.k17Agent dst pid) σ₁ σ₂ := by
          simpa [t07Launch, hcls, k17Program] using hl
        have hiff := g.k17WaitGuard_of_sameLocal (dst := dst) (pid := pid.val) (turn := turn) (q := q) (ret := ret) hl'
        by_cases h1 : g.k17WaitGuard dst pid.val turn q ret (σ₁.view (g.k17Agent dst pid))
        · rw [if_pos h1, if_pos (hiff.mp h1)]
        · rw [if_neg h1, if_neg (fun h2 => h1 (hiff.mpr h2))]
      | _ => rfl
  footprints := by
    intro a pc
    dsimp only [t07Launch]
    cases hcls : g.classifyAgent a with
    | k18 src i =>
      cases pc <;> first | exact noopSegment_footprintSound _ | exact emptySegment_footprintSound _
    | intra src dst _ _ =>
      cases pc <;> first | exact noopSegment_footprintSound _ | exact emptySegment_footprintSound _
    | relayWait src dst _ _ =>
      cases pc <;> first | exact noopSegment_footprintSound _ | exact emptySegment_footprintSound _
    | relayPut src dst _ _ =>
      cases pc <;> first | exact noopSegment_footprintSound _ | exact emptySegment_footprintSound _
    | idle => exact emptySegment_footprintSound _
    | k17 dst pid =>
      cases pc with
      | k17Start =>
        apply guarded_agentProgramLocal_footprintSound (c := ⟨dst.val, [pid.val, 2]⟩) rfl
          (g.k17Args_byteRangeRespects dst _)
          (fun σ₁ σ₂ hl => g.k17StartGuard_of_sameLocal hl)
        · intro σ hg
          obtain ⟨cut, hprep, _⟩ := (g.shape dst).prepare_start (a := g.k17Agent dst pid) rfl rfl
            (σ.view (g.k17Agent dst pid)) pid.val hg.1 pid.isLt hg.2.1 hg.2.2.1 hg.2.2.2
          exact ⟨cut, hprep⟩
        · intro σ _
          refine ⟨σ.view (g.k17Agent dst pid), rfl, ?_⟩
          have hret : (g.shape dst).body.start.returned = none := rfl
          simp [enterDist, Shape.k17Args, k17Agent, hret, DistState.setView_view]
      | k17Wait turn q ret =>
        apply guarded_agentProgramLocal_footprintSound (c := ⟨dst.val, [pid.val, 2]⟩) rfl
          (g.k17Args_byteRangeRespects dst _)
          (fun σ₁ σ₂ hl => g.k17WaitGuard_of_sameLocal hl)
        · intro σ hg
          obtain ⟨hturn, hqle, rfl, hwr⟩ := hg
          by_cases hlt : q < (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)
          · obtain ⟨cut, hprep, _⟩ := (g.shape dst).prepare_next_wait (a := g.k17Agent dst pid) rfl rfl
              (σ.view (g.k17Agent dst pid)) pid.val turn q pid.isLt hturn hlt hwr
            exact ⟨cut, hprep⟩
          · have heq : q = (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn) := by omega
            subst heq
            obtain ⟨cut, hprep, _⟩ := (g.shape dst).prepare_turn_finish (a := g.k17Agent dst pid) rfl rfl
              (σ.view (g.k17Agent dst pid)) pid.val turn pid.isLt hturn hwr
            exact ⟨cut, hprep⟩
        · intro σ hg
          obtain ⟨hturn, hqle, rfl, hwr⟩ := hg
          let cfg := g.shape dst
          let a := g.k17Agent dst pid
          have hent : (cfg.resumedCursor pid.val turn q).enter (σ.view a) =
              some ((σ.view a).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)) := by
            have hres := resumedCursor_eq g dst pid.val turn q
            rw [hres]; unfold Cursor.enter
            simp only [Shape.waitCursor, TileShape.product, List.range_one, List.mapM_cons, List.mapM_nil,
              List.lookup, beq_self_eq_true]
            rfl
          refine ⟨_, hent, ?_⟩
          have hnone : (cfg.resumedCursor pid.val turn q).returned.isNone = Bool.false := by
            rw [resumedCursor_eq g dst pid.val turn q]; rfl
          dsimp only [enterDist, Shape.k17Args]
          dsimp only [cfg, a, k17Agent] at hnone hent
          rw [hnone]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent, Option.bind_some, pure]; rfl
      | _ => exact emptySegment_footprintSound _
  pidLength := by
    intro a c hsome hcta
    cases a with
    | cta c' =>
      cases Option.some.inj hcta
      rcases c with ⟨r, pids⟩
      match pids with
      | [_, 0] | [_, 1] | [_, 2] | [_, 3] | [_, 4] => rfl
      | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ =>
        simp [t07Launch, classifyAgent] at hsome
    | rank _ | group _ _ | thread _ _ _ =>
      simp [t07Launch, classifyAgent] at hsome
  groups := by
    intro a pc σ h t k hnext
    dsimp only [t07Launch] at hnext
    cases hcls : g.classifyAgent a with
    | idle => simp only [hcls, idleProgram] at hnext; cases hnext
    | k18 src i =>
      have ha : a = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
      subst ha
      simp only [hcls] at hnext
      cases pc <;> simp [k18Program] at hnext
      rcases hnext with ⟨rfl, rfl, _⟩
      exact ⟨Or.inl rfl, by intro x hx; rcases List.mem_singleton.mp hx with rfl; rfl⟩
    | intra src dst hnode hne =>
      have ha : a = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
      subst ha
      simp only [hcls] at hnext
      cases pc <;> simp [intraProgram] at hnext
      rcases hnext with ⟨rfl, rfl, _⟩
      exact ⟨Or.inl rfl, by intro x hx; rcases List.mem_singleton.mp hx with rfl; rfl⟩
    | relayWait src dst hnode hloc =>
      have ha : a = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
      subst ha
      simp only [hcls] at hnext
      cases pc <;> simp [relayWaitProgram] at hnext <;>
        (rcases hnext with ⟨rfl, rfl, _⟩; exact ⟨Or.inl rfl, by intro x hx; rcases List.mem_singleton.mp hx with rfl; rfl⟩)
    | relayPut src dst hnode hloc =>
      have ha : a = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
      subst ha
      simp only [hcls] at hnext
      cases pc <;> simp [relayPutProgram] at hnext <;>
        (rcases hnext with ⟨rfl, rfl, _⟩; exact ⟨Or.inl rfl, by intro x hx; rcases List.mem_singleton.mp hx with rfl; rfl⟩)
    | k17 dst pid =>
      have ha : a = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
      subst ha
      simp only [hcls] at hnext
      cases pc with
      | k17Start =>
        dsimp only [k17Program] at hnext
        split_ifs at hnext
        cases hnext
        exact ⟨Or.inl rfl, by intro x hx; rcases List.mem_singleton.mp hx with rfl; rfl⟩
      | k17Wait turn q ret =>
        dsimp only [k17Program] at hnext
        split_ifs at hnext <;> cases hnext
        all_goals exact ⟨Or.inl rfl, by intro x hx; rcases List.mem_singleton.mp hx with rfl; rfl⟩
      | _ => simp [k17Program] at hnext
  nestedPath := by
    intro s sched f hrun x hx y hy a hpx hpy
    -- Every launched agent is a CTA, and every emission's actor equals its program agent.
    have hown : ∀ {u : Config T07PC} {cs}, Run (g.t07Launch w) ((g.t07Launch w).initial s) cs u →
        ∀ z ∈ u.history, ∀ b, z.program? = some b → z.owner = b := by
      intro u cs hr
      have go : ∀ {s0 s1 : Config T07PC} {ds}, Run (g.t07Launch w) s0 ds s1 →
          (∀ z ∈ s0.history, ∀ b, z.program? = some b → z.owner = b) →
          (∀ b h0 t0 k0, s0.pc b = some (.waiting h0 t0 k0) → h0.actor = b ∧ t0 = []) →
          (∀ z ∈ s1.history, ∀ b, z.program? = some b → z.owner = b) := by
        intro s0 s1 ds r
        induction r with
        | nil _ => intro h1 _; exact h1
        | @cons s0 _ _ _ _ st _ ih =>
          intro h1 h2
          apply ih
          · intro z hz b hzb
            cases st with
            | segment atPC code owner _ _ =>
              simp only [List.mem_append, List.mem_singleton] at hz
              rcases hz with hz | rfl
              · exact h1 z hz b hzb
              · simp [Occurrence.program?, Occurrence.owner] at hzb ⊢; exact hzb
            | @fire a0 h0 t0 k0 fin vs atPC owned fg =>
              obtain ⟨hact, rfl⟩ := h2 a0 h0 t0 k0 atPC
              cases fg with
              | cons _ _ _ f0 fg1 =>
                cases fg1
                simp only [List.mem_append, List.mem_singleton] at hz
                rcases hz with hz | rfl
                · exact h1 z hz b hzb
                · simp [Occurrence.program?, Occurrence.owner] at hzb ⊢; subst hzb; exact hact
            | deliver _ _ _ _ _ _ _ =>
              simp only [List.mem_append, List.mem_singleton] at hz
              rcases hz with hz | rfl
              · exact h1 z hz b hzb
              · simp [Occurrence.program?] at hzb
          · intro b h0 t0 k0 hpc
            cases st with
            | @segment a0 pc0 _ _ atPC _ _ _ _ =>
              by_cases hba : b = a0
              · subst hba
                simp only [Function.update_self] at hpc
                cases hnx : ((g.t07Launch w).program b).next pc0 s0.mem with
                | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
                | emitGroup h1 t1 k1 =>
                  rw [hnx] at hpc
                  simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                  obtain ⟨rfl, rfl, rfl⟩ := hpc
                  dsimp only [t07Launch] at hnx
                  cases hcls : g.classifyAgent b with
                  | idle => simp only [hcls, idleProgram] at hnx; cases hnx
                  | k18 src i =>
                    simp only [hcls] at hnx
                    cases pc0 <;> simp [k18Program] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    have hb : b = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
                    exact ⟨hb.symm, rfl⟩
                  | intra src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc0 <;> simp [intraProgram] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    have hb : b = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
                    exact ⟨hb.symm, rfl⟩
                  | relayWait src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc0 <;> simp [relayWaitProgram] at hnx <;>
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      have hb : b = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
                      exact ⟨hb.symm, rfl⟩
                  | relayPut src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc0 <;> simp [relayPutProgram] at hnx <;>
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      have hb : b = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
                      exact ⟨hb.symm, rfl⟩
                  | k17 dst pid =>
                    simp only [hcls] at hnx
                    have hb : b = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
                    cases pc0 with
                    | k17Start =>
                      dsimp only [k17Program] at hnx; split_ifs at hnx; cases hnx; exact ⟨hb.symm, rfl⟩
                    | k17Wait _ _ _ =>
                      dsimp only [k17Program] at hnx; split_ifs at hnx <;> cases hnx; all_goals exact ⟨hb.symm, rfl⟩
                    | _ => simp [k17Program] at hnx
              · simp only [Function.update_of_ne hba] at hpc; exact h2 b h0 t0 k0 hpc
            | @fire a0 _ _ _ _ _ _ _ _ =>
              by_cases hba : b = a0
              · subst hba; simp at hpc
              · simp only [Function.update_of_ne hba] at hpc; exact h2 b h0 t0 k0 hpc
            | deliver _ _ _ _ _ _ _ => exact h2 b h0 t0 k0 hpc
      exact go hr (fun z hz => by simp [Launch.initial] at hz) (fun b _ _ _ hpc => by
        simp [Launch.initial] at hpc)
    rw [hown hrun x hx a hpx, hown hrun y hy a hpy]
    exact Or.inl (agent_within_refl a)
  uniqueThreadPath := by
    intro s sched f hrun x hx y hy c g0 t hox hoy a b hpx hpy
    -- Every occurrence's `owner` in `t07Launch` is a CTA, never a `.thread`.
    have hnot : ∀ {u : Config T07PC} {cs}, Run (g.t07Launch w) ((g.t07Launch w).initial s) cs u →
        ∀ z ∈ u.history, ∀ a0, z.program? = some a0 → z.owner.cta?.isSome = Bool.true ∧ z.owner ≠ .thread c g0 t := by
      intro u cs hr
      have go : ∀ {s0 s1 : Config T07PC} {ds}, Run (g.t07Launch w) s0 ds s1 →
          (∀ z ∈ s0.history, ∀ a0, z.program? = some a0 → z.owner.cta?.isSome = Bool.true ∧ z.owner ≠ .thread c g0 t) →
          (∀ a0 cur, s0.pc a0 = some cur → ∃ ct, a0 = .cta ct) →
          (∀ a0 h0 t0 k0, s0.pc a0 = some (.waiting h0 t0 k0) → h0.actor = a0 ∧ t0 = []) →
          (∀ z ∈ s1.history, ∀ a0, z.program? = some a0 → z.owner.cta?.isSome = Bool.true ∧ z.owner ≠ .thread c g0 t) := by
        intro s0 s1 ds r
        induction r with
        | nil _ => intro h1 _ _; exact h1
        | @cons s0 _ _ _ _ st _ ih =>
          intro h1 h2 h3
          apply ih
          · intro z hz a0 hza
            cases st with
            | @segment a1 _ _ _ atPC _ _ _ _ =>
              simp only [List.mem_append, List.mem_singleton] at hz
              rcases hz with hz | rfl
              · exact h1 z hz a0 hza
              · obtain ⟨ct, hct⟩ := h2 a1 _ atPC
                simp [Occurrence.owner, Agent.cta?, hct]
            | @fire a1 h0 t0 k0 fin vs atPC owned fg =>
              obtain ⟨ct, hct⟩ := h2 a1 _ atPC
              obtain ⟨hact, rfl⟩ := h3 _ h0 t0 k0 atPC
              cases fg with
              | cons _ _ _ f0 fg1 =>
                cases fg1
                simp only [List.mem_append, List.mem_singleton] at hz
                rcases hz with hz | rfl
                · exact h1 z hz a0 hza
                · simp [Occurrence.owner, Agent.cta?, hact, hct]
            | deliver _ _ _ _ _ _ _ =>
              simp only [List.mem_append, List.mem_singleton] at hz
              rcases hz with hz | rfl
              · exact h1 z hz a0 hza
              · simp [Occurrence.program?] at hza
          · intro a0 cur hpc
            cases st with
            | @segment a1 _ _ _ atPC _ _ _ _ =>
              by_cases ha : a0 = a1
              · subst ha; exact h2 a0 _ atPC
              · simp [Function.update_of_ne ha] at hpc; exact h2 a0 cur hpc
            | @fire a1 _ _ _ _ _ atPC _ _ =>
              by_cases ha : a0 = a1
              · subst ha; exact h2 a0 _ atPC
              · simp [Function.update_of_ne ha] at hpc; exact h2 a0 cur hpc
            | deliver _ _ _ _ _ _ _ => exact h2 a0 cur hpc
          · intro a0 h0 t0 k0 hpc
            cases st with
            | @segment a1 pc1 _ _ atPC _ _ _ _ =>
              by_cases ha : a0 = a1
              · subst ha
                simp only [Function.update_self] at hpc
                cases hnx : ((g.t07Launch w).program a0).next pc1 s0.mem with
                | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
                | emitGroup h1 t1 k1 =>
                  rw [hnx] at hpc
                  simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                  obtain ⟨rfl, rfl, rfl⟩ := hpc
                  dsimp only [t07Launch] at hnx
                  cases hcls : g.classifyAgent a0 with
                  | idle => simp only [hcls, idleProgram] at hnx; cases hnx
                  | k18 src i =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [k18Program] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    have hb : a0 = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
                    exact ⟨hb.symm, rfl⟩
                  | intra src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [intraProgram] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    have hb : a0 = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
                    exact ⟨hb.symm, rfl⟩
                  | relayWait src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [relayWaitProgram] at hnx <;>
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      have hb : a0 = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
                      exact ⟨hb.symm, rfl⟩
                  | relayPut src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [relayPutProgram] at hnx <;>
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      have hb : a0 = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
                      exact ⟨hb.symm, rfl⟩
                  | k17 dst pid =>
                    simp only [hcls] at hnx
                    have hb : a0 = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
                    cases pc1 with
                    | k17Start =>
                      dsimp only [k17Program] at hnx; split_ifs at hnx; cases hnx; exact ⟨hb.symm, rfl⟩
                    | k17Wait _ _ _ =>
                      dsimp only [k17Program] at hnx; split_ifs at hnx <;> cases hnx; all_goals exact ⟨hb.symm, rfl⟩
                    | _ => simp [k17Program] at hnx
              · simp only [Function.update_of_ne ha] at hpc; exact h3 a0 h0 t0 k0 hpc
            | @fire a1 _ _ _ _ _ _ _ _ =>
              by_cases ha : a0 = a1
              · subst ha; simp at hpc
              · simp only [Function.update_of_ne ha] at hpc; exact h3 a0 h0 t0 k0 hpc
            | deliver _ _ _ _ _ _ _ => exact h3 a0 h0 t0 k0 hpc
      exact go hr (fun _ hz => by simp [Launch.initial] at hz)
        (fun a0 cur hpc => by
          cases a0 with
          | cta ct => exact ⟨ct, rfl⟩
          | rank _ | group _ _ | thread _ _ _ => simp [Launch.initial, t07Launch, classifyAgent] at hpc)
        (fun a0 _ _ _ hpc => by simp [Launch.initial] at hpc)
    exact False.elim ((hnot hrun x hx a hpx).2 hox)
  rosters := by
    intro s sched f hrun pre x post htr c hbar
    -- No event in `t07Launch` ever bumps or waits on a barrier counter (`phase`/`rendezvous`);
    -- every bump and wait targets a `.word` counter.
    have hnoBar : ∀ {u : Config T07PC} {cs}, Run (g.t07Launch w) ((g.t07Launch w).initial s) cs u →
        ∀ e ∈ u.trace, (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ cmp n m, e.2 = .wait c cmp n m → False) := by
      intro u cs hr
      have go : ∀ {s0 s1 : Config T07PC} {ds}, Run (g.t07Launch w) s0 ds s1 →
          (∀ e ∈ s0.trace, (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
            (∀ cmp n m, e.2 = .wait c cmp n m → False)) →
          (∀ a0 h0 t0 k0, s0.pc a0 = some (.waiting h0 t0 k0) →
            t0 = [] ∧ (∀ b, h0.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
            (∀ cmp n m, h0.event = .wait c cmp n m → False) ∧
            (∀ tr, h0.event = .initiate tr → ∀ b ∈ tr.completion, ¬ b.counter.IsBarrier)) →
          (∀ o ∈ s0.pending, ∀ b ∈ o.transfer.completion, ¬ b.counter.IsBarrier) →
          (∀ e ∈ s1.trace, (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
            (∀ cmp n m, e.2 = .wait c cmp n m → False)) := by
        intro s0 s1 ds r
        induction r with
        | nil _ => intro h1 _ _; exact h1
        | @cons s0 _ _ _ _ st _ ih =>
          intro h1 h2 h3
          apply ih
          · intro e he
            cases st with
            | segment _ _ _ _ _ =>
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                List.filterMap_nil, Occurrence.event?, List.append_nil] at he
              exact h1 e he
            | @fire a0 h0 t0 k0 fin vs atPC _ fg =>
              obtain ⟨rfl, hb0, hw0, _⟩ := h2 a0 h0 t0 k0 atPC
              cases fg with
              | cons _ _ _ f0 fg1 =>
                cases fg1
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                  List.filterMap_nil, Occurrence.event?, List.mem_append, List.mem_singleton] at he
                rcases he with he | rfl
                · exact h1 e he
                · exact ⟨hb0, hw0⟩
            | @deliver pre0 post0 o0 b0 _ hpend hcomp _ _ _ _ _ =>
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                List.filterMap_nil, Occurrence.event?, List.mem_append, List.mem_singleton] at he
              rcases he with he | rfl
              · exact h1 e he
              · refine ⟨fun b hb => ?_, fun _ _ _ h => by cases h⟩
                simp [Event.bump?, hcomp] at hb; subst hb
                exact h3 o0 (by rw [hpend]; simp) b0 hcomp
          · intro a0 h0 t0 k0 hpc
            cases st with
            | @segment a1 pc1 _ _ _ _ _ _ _ =>
              by_cases ha : a0 = a1
              · subst ha
                simp only [Function.update_self] at hpc
                cases hnx : ((g.t07Launch w).program a0).next pc1 s0.mem with
                | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
                | emitGroup h1' t1' k1' =>
                  rw [hnx] at hpc
                  simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                  obtain ⟨rfl, rfl, rfl⟩ := hpc
                  dsimp only [t07Launch] at hnx
                  cases hcls : g.classifyAgent a0 with
                  | idle => simp only [hcls, idleProgram] at hnx; cases hnx
                  | k18 src i =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [k18Program] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ h => by cases h),
                      (fun tr htr b hb => by cases htr; simp [copyTransfer] at hb; subst hb; simp [Counter.IsBarrier])⟩
                  | intra src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [intraProgram] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ h => by cases h),
                      (fun tr htr b hb => by cases htr; simp [copyTransfer] at hb; subst hb; simp [Counter.IsBarrier])⟩
                  | relayWait src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [relayWaitProgram] at hnx
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb),
                        (fun _ _ _ h => by cases h; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar),
                        (fun _ h => by cases h)⟩
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?, relayBook, CurrentStreamOrder.Bookkeeping.release] at hb; subst hb; simp [Counter.IsBarrier]),
                        (fun _ _ _ h => by simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at h),
                        (fun _ h => by simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at h)⟩
                  | relayPut src dst _ _ =>
                    simp only [hcls] at hnx
                    cases pc1 <;> simp [relayPutProgram] at hnx
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hb),
                        (fun _ _ _ h => by simp [relayBook, CurrentStreamOrder.Bookkeeping.acquire] at h; cases h.1; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar),
                        (fun _ h => by simp [relayBook, CurrentStreamOrder.Bookkeeping.acquire] at h)⟩
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ h => by cases h),
                        (fun tr htr b hb => by cases htr; simp [copyTransfer] at hb; subst hb; simp [Counter.IsBarrier])⟩
                  | k17 dst pid =>
                    simp only [hcls] at hnx
                    cases pc1 with
                    | k17Start =>
                      dsimp only [k17Program] at hnx; split_ifs at hnx; cases hnx
                      exact ⟨rfl, fun b hb => by simp [Event.bump?, Shape.waitEvent] at hb,
                        fun _ _ _ h => by simp [Shape.waitEvent] at h; cases h.1; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar,
                        fun _ h => by simp [Shape.waitEvent] at h⟩
                    | k17Wait _ _ _ =>
                      dsimp only [k17Program] at hnx; split_ifs at hnx <;> cases hnx
                      all_goals
                        exact ⟨rfl, fun b hb => by simp [Event.bump?, Shape.waitEvent] at hb,
                          fun _ _ _ h => by simp [Shape.waitEvent] at h; cases h.1; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar,
                          fun _ h => by simp [Shape.waitEvent] at h⟩
                    | _ => simp [k17Program] at hnx
              · simp [Function.update_of_ne ha] at hpc; exact h2 a0 h0 t0 k0 hpc
            | @fire a1 _ _ _ _ _ _ _ _ =>
              by_cases ha : a0 = a1
              · subst ha; simp at hpc
              · simp [Function.update_of_ne ha] at hpc; exact h2 a0 h0 t0 k0 hpc
            | deliver _ _ _ _ _ _ _ => exact h2 a0 h0 t0 k0 hpc
          · intro o ho b hb
            cases st with
            | segment _ _ _ _ _ => exact h3 o ho b hb
            | @fire a0 h0 t0 k0 fin vs atPC _ fg =>
              obtain ⟨rfl, _, _, htr0⟩ := h2 a0 h0 t0 k0 atPC
              cases fg with
              | cons _ _ _ f0 fg1 =>
                cases fg1
                cases f0 with
                | initiate _ tr _ =>
                  rcases List.mem_cons.mp ho with rfl | ho'
                  · exact htr0 tr rfl b hb
                  · exact h3 o ho' b hb
                | _ => exact h3 o ho b hb
            | deliver hpend _ _ _ _ _ _ =>
              exact h3 o (by rw [hpend]; simp at ho ⊢; tauto) b hb
      exact go hr (fun _ h => by simp [Launch.initial, Machine.trace] at h)
        (fun _ _ _ _ hpc => by simp [Launch.initial] at hpc)
        (fun _ h => by simp [Launch.initial] at h)
    have hxMem : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨hb, hw⟩ := hnoBar hrun x hxMem
    exact ⟨fun b hbm hbc => False.elim (hb b hbm (hbc ▸ hbar)),
      fun cmp n m _ hwait _ => False.elim (hw cmp n m hwait)⟩

/-! ### Section 3: Initial data contract and global inductive invariant -/

/-- Host-prepared initial memory and CTA register state for `t07Launch`.
The local-only bootstrap copy + signal (`07-overlapping-allgather-gemm-fixed.py:544–545`,
same rank `r` to rank `r`) is folded into `InitData`; no theorem instantiates a B3(b) use for it
(`t07LocalCopyToSignal_checked` registers the pinned original's `T07:507 → 508–509` host
`set_signal` site, not this one): local `A` shards, local `B` matrices, initial `ready` words
(`value` on self, `0` on peers), fresh B3(b) relay stream-order bookkeeping words (`0`), and
K17 CTA ABI registers (`M, N, K, pid`) are constrained; `C` and non-local `A` shards may hold
arbitrary sentinel values. -/
structure InitData (aIn bIn : Nat → Nat → Nat → ℝ) (init : DistState) : Prop where
  numRanks : init.numRanks = g.w
  localA : ∀ (r : Fin g.w) (row : Nat), row < g.rows → ∀ (k : Nat), k < g.K →
    init.cell (g.aCell r.val (r.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn r.val row k))
  localB : ∀ (r : Fin g.w) (col : Nat), col < g.N → ∀ (k : Nat), k < g.K →
    init.cell (g.bCell r.val col k) = MemCell.of .fp16 (some (bIn r.val col k))
  readyInit : ∀ (dst src : Fin g.w),
    init.cell (g.readyCell dst.val src.val) = MemCell.of .nat (if src = dst then g.value else 0)
  relayMarkInit : ∀ (dst src : Fin g.w),
    init.cell (g.relayMarkWord dst src) = MemCell.of .nat 0
  k17Init : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas),
    g.k17StartGuard dst pid.val (init.view (g.k17Agent dst pid))

/-- Expected FP16 AllGather-GEMM value at global coordinate `(r, c)` on rank `dst`. -/
def expectedC (aIn bIn : Nat → Nat → Nat → ℝ) (dst r c : Nat) : MemCell :=
  MemCell.of .fp16 (some (gemmSum (fun k => aIn (r / g.rows) (r % g.rows) k) (bIn dst c) g.K))

/-- Exact snapshotted payload cells for source shard `src`. -/
def slicePayload (aIn : Nat → Nat → Nat → ℝ) (src : Nat) : List MemCell :=
  (List.range g.sliceSize).map fun off => MemCell.of .fp16 (some (aIn src (off / g.K) (off % g.K)))

/-- History predicate: transfer for `(dst, src)` (`src ≠ dst`) has been delivered at index `i`. -/
def DeliveredAt (dst src : Fin g.w) (h : History) (i : Nat) : Prop :=
  ∃ initIdx, h[i]? = some (.delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initIdx)

def SliceDelivered (dst src : Fin g.w) (h : History) : Prop :=
  ∃ i, g.DeliveredAt dst src h i

def SlicePublished (dst src : Fin g.w) (h : History) : Prop :=
  src = dst ∨ g.SliceDelivered dst src h

/-- History predicate: K17 CTA `(dst, pid)` has executed its wait for source PE `q`. -/
def K17Waited (dst : Fin g.w) (pid : Fin g.activeCtas) (q : Nat) (h : History) : Prop :=
  ∃ i : Nat, h[i]? = some (Occurrence.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩)

/-- History predicate: K17 CTA `(dst, pid)` has executed turn `turn`'s GEMM segment at index `i`. -/
def K17TurnDoneAt (dst : Fin g.w) (pid : Fin g.activeCtas) (turn : Nat) (h : History) (i : Nat) : Prop :=
  ∃ rd wr, h[i]? = some (Occurrence.segment (g.k17Agent dst pid) rd wr) ∧
    (∀ p ∈ rd, p.space = .global dst.val ∧ (p.region, p.offset) ∈ (g.shape dst).tileReadSet ((g.shape dst).tileId pid.val turn)) ∧
    (∀ p ∈ wr, p.space = .global dst.val ∧ (p.region, p.offset) ∈ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val turn)) ∧
    (∀ q, (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q →
      q ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn) →
      ∃ iw < i, h[iw]? = some (Occurrence.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩))

/-- Classification of every single occurrence recorded in `s.history` (using a named
inductive rather than nested disjunctions so case analysis in the invariant and DRF
proofs stays readable and self-documenting). Purely monotone under history extension
(`HistKind.mono`). -/
private inductive HistKind (g : GlobalShape) (h : History) (i : Nat) : Occurrence → Prop where
  | emptySeg (a : Agent) : HistKind g h i (.segment a ∅ ∅)
  | k17Gemm (dst : Fin g.w) (pid : Fin g.activeCtas) (turn : Nat) (rd wr : Set Addr)
      (hturn : turn < (g.shape dst).ctaTurns pid.val)
      (hrd : ∀ p ∈ rd, p.space = .global dst.val ∧ (p.region, p.offset) ∈ (g.shape dst).tileReadSet ((g.shape dst).tileId pid.val turn))
      (hwr : ∀ p ∈ wr, p.space = .global dst.val ∧ (p.region, p.offset) ∈ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val turn))
      (hwaits : ∀ q, (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q →
        q ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn) →
        ∃ iw < i, h[iw]? = some (Occurrence.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩)) :
      HistKind g h i (.segment (g.k17Agent dst pid) rd wr)
  | initSlice (dst src : Fin g.w) (hne : src ≠ dst)
      (hrelayWait : ∀ relay, RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay →
        ∃ irw irm irs, irw < irm ∧ irm < irs ∧ irs < i ∧
          h[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
            ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
          h[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
            ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩) ∧
          h[irs]? = some (Occurrence.issued (g.relayPutAgent src dst)
            ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩)) :
      HistKind g h i (.issued (g.sliceWriter dst src) ⟨g.sliceWriter dst src, .initiate (g.sliceTransfer dst src), .noValue⟩)
  | relayWaitEv (dst src : Fin g.w) (relay : Fin g.w)
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
      (hdeliv : ∃ idel < i, g.DeliveredAt relay src h idel) :
      HistKind g h i (.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩)
  | relayMarkEv (dst src : Fin g.w) (relay : Fin g.w)
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
      (hrwait : ∃ irw < i, h[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩)) :
      HistKind g h i (.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩)
  | relayPutWaitEv (dst src : Fin g.w) (relay : Fin g.w)
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
      (hprev : ∃ irw irm, irw < irm ∧ irm < i ∧
        h[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
          ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
        h[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
          ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩)) :
      HistKind g h i (.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩)
  | k17WaitEv (dst : Fin g.w) (pid : Fin g.activeCtas) (q : Fin g.w)
      (hpub : q ≠ dst → ∃ idel < i, g.DeliveredAt dst q h idel) :
      HistKind g h i (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q.val, .noValue⟩)
  | delivSlice (dst src : Fin g.w) (hne : src ≠ dst) (initIdx : Nat)
      (hlt : initIdx < i)
      (hinit : h[initIdx]? = some (Occurrence.issued (g.sliceWriter dst src) ⟨g.sliceWriter dst src, .initiate (g.sliceTransfer dst src), .noValue⟩)) :
      HistKind g h i (.delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initIdx)

/-- Control-state predicate for a relay waiter CTA `relayWaitAgent src dst` (`await_forward` +
B3(b) completion marker on `relayMarkWord dst src`). -/
private inductive RelayWaitCtrl (g : GlobalShape) (dst src relay : Fin g.w) (s : Config T07PC) : Prop where
  | beforeWait
      (hpc : s.pc (g.relayWaitAgent src dst) = some (.ready .relayWait) ∨
        s.pc (g.relayWaitAgent src dst) = some (.waiting ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ [] (fun _ => .relayMark)))
      (hmark : s.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat 0) :
      RelayWaitCtrl g dst src relay s
  | beforeMark
      (hpc : s.pc (g.relayWaitAgent src dst) = some (.ready .relayMark) ∨
        s.pc (g.relayWaitAgent src dst) = some (.waiting ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩ [] (fun _ => .relayWaitDone)))
      (hwaited : ∃ irw < s.history.length, s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩))
      (hrelDeliv : g.SliceDelivered relay src s.history)
      (hmark : s.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat 0) :
      RelayWaitCtrl g dst src relay s
  | afterMark
      (hpc : s.pc (g.relayWaitAgent src dst) = some (.ready .relayWaitDone) ∨
        s.pc (g.relayWaitAgent src dst) = none)
      (hmarked : ∃ irw irm, irw < irm ∧ irm < s.history.length ∧
        s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
          ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
        s.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
          ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩))
      (hrelDeliv : g.SliceDelivered relay src s.history)
      (hmark : s.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat 1) :
      RelayWaitCtrl g dst src relay s

/-- Control-state predicate for a non-local slice writer `(dst, src)` (`src ≠ dst`). -/
private inductive WriterCtrl (g : GlobalShape) (dst src : Fin g.w) (s : Config T07PC) : Prop where
  | k18Before (i : Fin (g.n - 1))
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directK18)
      (hw : g.sliceWriter dst src = g.k18Agent src i)
      (hpc : s.pc (g.k18Agent src i) = some (.ready .k18Start) ∨
        s.pc (g.k18Agent src i) = some (.waiting ⟨g.k18Agent src i, .initiate (g.sliceTransfer dst src), .noValue⟩ [] (fun _ => .k18Done)))
      (hnop : ∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer dst src)
      (hnod : ¬ g.SliceDelivered dst src s.history) :
      WriterCtrl g dst src s
  | intraBefore
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra)
      (hpc : s.pc (g.intraAgent src dst) = some (.ready .intraStart) ∨
        s.pc (g.intraAgent src dst) = some (.waiting ⟨g.intraAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩ [] (fun _ => .intraDone)))
      (hnop : ∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer dst src)
      (hnod : ¬ g.SliceDelivered dst src s.history) :
      WriterCtrl g dst src s
  | relayBeforePutWait (relay : Fin g.w)
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
      (hpc : s.pc (g.relayPutAgent src dst) = some (.ready .relayPutWait) ∨
        s.pc (g.relayPutAgent src dst) = some (.waiting ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩ [] (fun _ => .relayPut)))
      (hnop : ∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer dst src)
      (hnod : ¬ g.SliceDelivered dst src s.history) :
      WriterCtrl g dst src s
  | relayBeforePut (relay : Fin g.w)
      (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
      (hpc : s.pc (g.relayPutAgent src dst) = some (.ready .relayPut) ∨
        s.pc (g.relayPutAgent src dst) = some (.waiting ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩ [] (fun _ => .relayPutDone)))
      (hprev : ∃ irw irm irs, irw < irm ∧ irm < irs ∧ irs < s.history.length ∧
        s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
          ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
        s.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
          ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩) ∧
        s.history[irs]? = some (Occurrence.issued (g.relayPutAgent src dst)
          ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩))
      (hrelDeliv : g.SliceDelivered relay src s.history)
      (hnop : ∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer dst src)
      (hnod : ¬ g.SliceDelivered dst src s.history) :
      WriterCtrl g dst src s
  | afterInit
      (hvalidPc : match RelayOrder.writerPath g.n g.l g.posL dst src with
        | .directK18 => s.pc (g.sliceWriter dst src) = some (.ready .k18Done) ∨ s.pc (g.sliceWriter dst src) = none
        | .directIntra => s.pc (g.sliceWriter dst src) = some (.ready .intraDone) ∨ s.pc (g.sliceWriter dst src) = none
        | .relayed _ => s.pc (g.sliceWriter dst src) = some (.ready .relayPutDone) ∨ s.pc (g.sliceWriter dst src) = none
        | .localBootstrap => True)
      (hstate : (∃ o ∈ s.pending, o.owner = g.sliceWriter dst src ∧ o.transfer = g.sliceTransfer dst src) ∧ ¬ g.SliceDelivered dst src s.history ∨
        (∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer dst src) ∧ g.SliceDelivered dst src s.history) :
      WriterCtrl g dst src s

/-- Control-state predicate for a K17 consumer CTA `(dst, pid)`. -/
private inductive K17Ctrl (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (s : Config T07PC) : Prop where
  | atStart
      (hpc : s.pc (g.k17Agent dst pid) = some (.ready .k17Start))
      (hguard : g.k17StartGuard dst pid.val (s.mem.view (g.k17Agent dst pid)))
      (hnotWr : ∀ t' < (g.shape dst).ctaTurns pid.val, ∀ (i : Nat) (rd wr : Set Addr), s.history[i]? = some (Occurrence.segment (g.k17Agent dst pid) rd wr) →
        ∀ p : Addr, p ∈ wr → (p.region, p.offset) ∉ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val t')) :
      K17Ctrl g aIn bIn dst pid s
  | waitingAt (turn q : Nat)
      (hturn : turn < (g.shape dst).ctaTurns pid.val)
      (hqLo : (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q)
      (hqHi : q ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))
      (hpc : s.pc (g.k17Agent dst pid) = some (.waiting ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ []
        (fun vs => .k17Wait turn q (vs.head?.join))))
      (hwr : (g.shape dst).WaitReady pid.val turn (s.mem.view (g.k17Agent dst pid)))
      (hpriorWaits : ∀ q', (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q' → q' < q →
        g.K17Waited dst pid q' s.history)
      (hpriorTurns : ∀ t' < turn, (∃ i, g.K17TurnDoneAt dst pid t' s.history i) ∧
        ∀ (i : Fin g.bm) (j : Fin g.bn),
          (g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val < g.M →
          (g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val < g.N →
          s.mem.cell (g.cCell dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
            ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val)) =
            g.expectedC aIn bIn dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
              ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val))
      (hnotWr : ∀ t', turn ≤ t' → t' < (g.shape dst).ctaTurns pid.val → ∀ (i : Nat) (rd wr : Set Addr), s.history[i]? = some (Occurrence.segment (g.k17Agent dst pid) rd wr) →
        ∀ p : Addr, p ∈ wr → (p.region, p.offset) ∉ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val t')) :
      K17Ctrl g aIn bIn dst pid s
  | readyAfterWait (turn q : Nat)
      (hturn : turn < (g.shape dst).ctaTurns pid.val)
      (hqLo : (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q)
      (hqHi : q ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))
      (hpc : s.pc (g.k17Agent dst pid) = some (.ready (.k17Wait turn q (some (MemCell.of .nat g.value)))))
      (hwr : (g.shape dst).WaitReady pid.val turn (s.mem.view (g.k17Agent dst pid)))
      (hpriorWaits : ∀ q', (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q' → q' ≤ q →
        g.K17Waited dst pid q' s.history)
      (hpriorTurns : ∀ t' < turn, (∃ i, g.K17TurnDoneAt dst pid t' s.history i) ∧
        ∀ (i : Fin g.bm) (j : Fin g.bn),
          (g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val < g.M →
          (g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val < g.N →
          s.mem.cell (g.cCell dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
            ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val)) =
            g.expectedC aIn bIn dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
              ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val))
      (hnotWr : ∀ t', turn ≤ t' → t' < (g.shape dst).ctaTurns pid.val → ∀ (i : Nat) (rd wr : Set Addr), s.history[i]? = some (Occurrence.segment (g.k17Agent dst pid) rd wr) →
        ∀ p : Addr, p ∈ wr → (p.region, p.offset) ∉ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val t')) :
      K17Ctrl g aIn bIn dst pid s
  | retired
      (hpc : s.pc (g.k17Agent dst pid) = none)
      (hallTurns : ∀ t' < (g.shape dst).ctaTurns pid.val, (∃ i, g.K17TurnDoneAt dst pid t' s.history i) ∧
        ∀ (i : Fin g.bm) (j : Fin g.bn),
          (g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val < g.M →
          (g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val < g.N →
          s.mem.cell (g.cCell dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
            ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val)) =
            g.expectedC aIn bIn dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
              ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val)) :
      K17Ctrl g aIn bIn dst pid s

/-- Global inductive invariant preserved across every step of every schedule of `t07Launch`. -/
private structure Inv (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) (s : Config T07PC) : Prop where
  localA : ∀ (r : Fin g.w), ∀ row < g.rows, ∀ k < g.K,
    s.mem.cell (g.aCell r.val (r.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn r.val row k))
  localB : ∀ (r : Fin g.w), ∀ col < g.N, ∀ k < g.K,
    s.mem.cell (g.bCell r.val col k) = MemCell.of .fp16 (some (bIn r.val col k))
  readySelf : ∀ (r : Fin g.w), s.mem.cell (g.readyCell r.val r.val) = MemCell.of .nat g.value
  sliceMem : ∀ (dst src : Fin g.w), src ≠ dst →
    (g.SliceDelivered dst src s.history →
      s.mem.cell (g.readyCell dst.val src.val) = MemCell.of .nat g.value ∧
      ∀ row < g.rows, ∀ k < g.K,
        s.mem.cell (g.aCell dst.val (src.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn src.val row k))) ∧
    (¬ g.SliceDelivered dst src s.history →
      s.mem.cell (g.readyCell dst.val src.val) = MemCell.of .nat 0)
  pendingSpec : ∀ o ∈ s.pending,
    ∃ (dst src : Fin g.w), src ≠ dst ∧
      o.owner = g.sliceWriter dst src ∧
      o.transfer = g.sliceTransfer dst src ∧
      o.values = some (g.slicePayload aIn src.val) ∧
      o.start < s.history.length ∧
      s.history[o.start]? = some (Occurrence.issued o.owner ⟨o.owner, .initiate o.transfer, .noValue⟩) ∧
      ¬ g.SliceDelivered dst src s.history
  pendingNodup : (s.pending.map Outstanding.transfer).Nodup
  histSpec : ∀ i x, s.history[i]? = some x → HistKind g s.history i x
  delivUnique : ∀ (dst src : Fin g.w) i j,
    g.DeliveredAt dst src s.history i → g.DeliveredAt dst src s.history j → i = j
  k17WriteUnique : ∀ (dst : Fin g.w) (pid₁ pid₂ : Fin g.activeCtas) (t₁ t₂ i₁ i₂ : Nat) (rd₁ wr₁ rd₂ wr₂ : Set Addr) (p : Addr),
    s.history[i₁]? = some (Occurrence.segment (g.k17Agent dst pid₁) rd₁ wr₁) →
    s.history[i₂]? = some (Occurrence.segment (g.k17Agent dst pid₂) rd₂ wr₂) →
    p ∈ wr₁ → p ∈ wr₂ →
    (∀ q ∈ wr₁, q.space = .global dst.val ∧ (q.region, q.offset) ∈ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid₁.val t₁)) →
    (∀ q ∈ wr₂, q.space = .global dst.val ∧ (q.region, q.offset) ∈ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid₂.val t₂)) →
    t₁ < (g.shape dst).ctaTurns pid₁.val → t₂ < (g.shape dst).ctaTurns pid₂.val →
    i₁ = i₂
  pendingCount : ∀ tr : Transfer,
    s.trace.countP (fun e => decide (e.2 = .initiate tr)) =
    s.trace.countP (fun e => decide (e.2 = .complete tr)) +
    s.pending.countP (fun o => decide (o.transfer = tr))
  relayWaitCtrl : ∀ (dst src relay : Fin g.w),
    RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay →
    RelayWaitCtrl g dst src relay s
  writerCtrl : ∀ (dst src : Fin g.w), src ≠ dst → WriterCtrl g dst src s
  k17Ctrl : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas), K17Ctrl g aIn bIn dst pid s
  idlePC : ∀ a, g.classifyAgent a = .idle → s.pc a = none

/-! ### Helper lemmas for history monotonicity, transfer injectivity, and memory updates -/

private theorem getElem?_append_left_of_some {α : Type*} {xs ys : List α} {i : Nat} {x : α}
    (h : xs[i]? = some x) : (xs ++ ys)[i]? = some x := by
  have hlt : i < xs.length := by
    by_contra hge
    rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at h; cases h
  rw [List.getElem?_append_left hlt]; exact h

private theorem getElem?_append_lt {α : Type*} {xs : List α} {i : Nat} {x : α}
    (h : xs[i]? = some x) : i < xs.length := by
  by_contra hge
  rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at h; cases h

private theorem deliveredAt_mono {dst src : Fin g.w} {h ys : History} {i : Nat}
    (hd : g.DeliveredAt dst src h i) : g.DeliveredAt dst src (h ++ ys) i := by
  obtain ⟨initIdx, hi⟩ := hd
  exact ⟨initIdx, getElem?_append_left_of_some hi⟩

private theorem sliceDelivered_mono {dst src : Fin g.w} {h ys : History}
    (hd : g.SliceDelivered dst src h) : g.SliceDelivered dst src (h ++ ys) := by
  obtain ⟨i, hi⟩ := hd; exact ⟨i, g.deliveredAt_mono hi⟩

private theorem k17Waited_mono {dst : Fin g.w} {pid : Fin g.activeCtas} {q : Nat} {h ys : History}
    (hw : g.K17Waited dst pid q h) : g.K17Waited dst pid q (h ++ ys) := by
  obtain ⟨i, hi⟩ := hw; exact ⟨i, getElem?_append_left_of_some hi⟩

private theorem k17TurnDoneAt_mono {dst : Fin g.w} {pid : Fin g.activeCtas} {turn : Nat} {h ys : History} {i : Nat}
    (ht : g.K17TurnDoneAt dst pid turn h i) : g.K17TurnDoneAt dst pid turn (h ++ ys) i := by
  obtain ⟨rd, wr, hi, hrd, hwr, hwaits⟩ := ht
  exact ⟨rd, wr, getElem?_append_left_of_some hi, hrd, hwr, fun q h1 h2 =>
    let ⟨iw, hlt, hiw⟩ := hwaits q h1 h2
    ⟨iw, hlt, getElem?_append_left_of_some hiw⟩⟩

private theorem histKind_mono {h ys : History} {i : Nat} {x : Occurrence}
    (hk : HistKind g h i x) : HistKind g (h ++ ys) i x := by
  cases hk with
  | emptySeg a => exact .emptySeg a
  | k17Gemm dst pid turn rd wr ht hrd hwr hwaits =>
    exact .k17Gemm dst pid turn rd wr ht hrd hwr fun q h1 h2 =>
      let ⟨iw, hlt, hiw⟩ := hwaits q h1 h2
      ⟨iw, hlt, getElem?_append_left_of_some hiw⟩
  | initSlice dst src hne hrw =>
    exact .initSlice dst src hne fun relay hp =>
      let ⟨irw, irm, irs, h1, h2, h3, hirw, hirm, hirs⟩ := hrw relay hp
      ⟨irw, irm, irs, h1, h2, h3, getElem?_append_left_of_some hirw,
        getElem?_append_left_of_some hirm, getElem?_append_left_of_some hirs⟩
  | relayWaitEv dst src relay hp hd =>
    obtain ⟨idel, hlt, hdel⟩ := hd
    exact .relayWaitEv dst src relay hp ⟨idel, hlt, g.deliveredAt_mono hdel⟩
  | relayMarkEv dst src relay hp hrw =>
    obtain ⟨irw, hlt, hirw⟩ := hrw
    exact .relayMarkEv dst src relay hp ⟨irw, hlt, getElem?_append_left_of_some hirw⟩
  | relayPutWaitEv dst src relay hp hprev =>
    obtain ⟨irw, irm, h1, h2, hirw, hirm⟩ := hprev
    exact .relayPutWaitEv dst src relay hp
      ⟨irw, irm, h1, h2, getElem?_append_left_of_some hirw, getElem?_append_left_of_some hirm⟩
  | k17WaitEv dst pid q hpub =>
    exact .k17WaitEv dst pid q fun hne =>
      let ⟨idel, hlt, hdel⟩ := hpub hne
      ⟨idel, hlt, g.deliveredAt_mono hdel⟩
  | delivSlice dst src hne initIdx hlt hinit =>
    exact .delivSlice dst src hne initIdx hlt (getElem?_append_left_of_some hinit)

private theorem sliceTransfer_inj {dst₁ src₁ dst₂ src₂ : Fin g.w}
    (heq : g.sliceTransfer dst₁ src₁ = g.sliceTransfer dst₂ src₂) :
    dst₁ = dst₂ ∧ src₁ = src₂ := by
  have hc := congrArg Transfer.completion heq
  rw [g.sliceTransfer_completion, g.sliceTransfer_completion] at hc
  simp only [Option.some.injEq, Bump.mk.injEq, Counter.word.injEq, readyCell, Addr.mk.injEq, Space.global.injEq] at hc
  exact ⟨Fin.ext hc.1.1, Fin.ext hc.1.2.2⟩

private theorem sliceWriter_inj {dst₁ src₁ dst₂ src₂ : Fin g.w}
    (hne₁ : src₁ ≠ dst₁) (hne₂ : src₂ ≠ dst₂)
    (heq : g.sliceWriter dst₁ src₁ = g.sliceWriter dst₂ src₂) :
    dst₁ = dst₂ ∧ src₁ = src₂ := by
  have hspec1 := RelayOrder.writerPath_spec g.posL dst₁ src₁ g.sliceSize
  have hspec2 := RelayOrder.writerPath_spec g.posL dst₂ src₂ g.sliceSize
  unfold sliceWriter at heq
  split at heq <;> rename_i hp1 <;> rw [hp1] at hspec1
  · exact False.elim (hne₁ hspec1)
  · split at heq <;> rename_i hp2 <;> rw [hp2] at hspec2
    · exact False.elim (hne₂ hspec2)
    · simp only [intraAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at heq
      exact ⟨Fin.ext heq.2.1, Fin.ext heq.1⟩
    · simp [intraAgent, k18Agent] at heq
    · simp [intraAgent, relayPutAgent] at heq
  · split at heq <;> rename_i hp2 <;> rw [hp2] at hspec2
    · exact False.elim (hne₂ hspec2)
    · simp [k18Agent, intraAgent] at heq
    · simp only [k18Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at heq
      have hsrc : src₁ = src₂ := Fin.ext heq.1
      subst hsrc
      have hidx := heq.2.1
      have hd1 := g.k18Idx_peer dst₁ src₁ hspec1.1 hspec1.2.1
      have hd2 := g.k18Idx_peer dst₂ src₁ hspec2.1 hspec2.2.1
      rw [hidx] at hd1
      exact ⟨Fin.ext (hd1.symm.trans hd2), rfl⟩
    · simp [k18Agent, relayPutAgent] at heq
  · split at heq <;> rename_i hp2 <;> rw [hp2] at hspec2
    · exact False.elim (hne₂ hspec2)
    · simp [relayPutAgent, intraAgent] at heq
    · simp [relayPutAgent, k18Agent] at heq
    · simp only [relayPutAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at heq
      have hcode := heq.2.1
      have hs : src₁.val = src₂.val := by
        have hq1 : (src₁.val * g.w + dst₁.val) / g.w = src₁.val := by
          rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt dst₁.isLt, Nat.zero_add]
        have hq2 : (src₂.val * g.w + dst₂.val) / g.w = src₂.val := by
          rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt dst₂.isLt, Nat.zero_add]
        have hdiv := congrArg (· / g.w) hcode; dsimp only at hdiv; rw [hq1, hq2] at hdiv; exact hdiv
      have hd : dst₁.val = dst₂.val := by
        have hm1 : (src₁.val * g.w + dst₁.val) % g.w = dst₁.val := by
          rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt dst₁.isLt]
        have hm2 : (src₂.val * g.w + dst₂.val) % g.w = dst₂.val := by
          rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt dst₂.isLt]
        have hmod := congrArg (· % g.w) hcode; dsimp only at hmod; rw [hm1, hm2] at hmod; exact hmod
      exact ⟨Fin.ext hd, Fin.ext hs⟩

private theorem sliceWriter_ne_k17 {dst src dst' : Fin g.w} {pid : Fin g.activeCtas} (hne : src ≠ dst) :
    g.sliceWriter dst src ≠ g.k17Agent dst' pid := by
  intro heq
  have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
  unfold sliceWriter at heq
  split at heq <;> rename_i hp <;> rw [hp] at hspec
  · exact hne hspec
  · simp [intraAgent, k17Agent] at heq
  · simp [k18Agent, k17Agent] at heq
  · simp [relayPutAgent, k17Agent] at heq

private theorem sliceWriter_ne_relayWait {dst src d' s' : Fin g.w} (hne : src ≠ dst) :
    g.sliceWriter dst src ≠ g.relayWaitAgent s' d' := by
  intro heq
  have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
  unfold sliceWriter at heq
  split at heq <;> rename_i hp <;> rw [hp] at hspec
  · exact hne hspec
  · simp [intraAgent, relayWaitAgent] at heq
  · simp [k18Agent, relayWaitAgent] at heq
  · simp [relayPutAgent, relayWaitAgent] at heq

private theorem relayWaitAgent_inj {s₁ d₁ s₂ d₂ : Fin g.w}
    (heq : g.relayWaitAgent s₁ d₁ = g.relayWaitAgent s₂ d₂) :
    d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [relayWaitAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at heq
  have hcode := heq.2.1
  have hs : s₁.val = s₂.val := by
    have hq1 : (s₁.val * g.w + d₁.val) / g.w = s₁.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d₁.isLt, Nat.zero_add]
    have hq2 : (s₂.val * g.w + d₂.val) / g.w = s₂.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d₂.isLt, Nat.zero_add]
    have hdiv := congrArg (· / g.w) hcode; dsimp only at hdiv; rw [hq1, hq2] at hdiv; exact hdiv
  have hd : d₁.val = d₂.val := by
    have hm1 : (s₁.val * g.w + d₁.val) % g.w = d₁.val := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d₁.isLt]
    have hm2 : (s₂.val * g.w + d₂.val) % g.w = d₂.val := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d₂.isLt]
    have hmod := congrArg (· % g.w) hcode; dsimp only at hmod; rw [hm1, hm2] at hmod; exact hmod
  exact ⟨Fin.ext hd, Fin.ext hs⟩

private theorem tileId_inj {dst : Fin g.w} {pid₁ pid₂ : Fin g.activeCtas} {t₁ t₂ : Nat}
    (heq : (g.shape dst).tileId pid₁.val t₁ = (g.shape dst).tileId pid₂.val t₂) :
    pid₁ = pid₂ ∧ t₁ = t₂ := by
  have hp1 : pid₁.val < g.sms.val := lt_of_lt_of_le pid₁.isLt (min_le_left ..)
  have hp2 : pid₂.val < g.sms.val := lt_of_lt_of_le pid₂.isLt (min_le_left ..)
  dsimp only [Shape.tileId, shape] at heq
  have hmod1 : (pid₁.val + t₁ * g.sms.val) % g.sms.val = pid₁.val := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp1]
  have hmod2 : (pid₂.val + t₂ * g.sms.val) % g.sms.val = pid₂.val := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp2]
  have hpEq : pid₁.val = pid₂.val := by
    have h := congrArg (· % g.sms.val) heq; dsimp only at h; rw [hmod1, hmod2] at h; exact h
  have htEq : t₁ = t₂ := by
    have hq1 : (pid₁.val + t₁ * g.sms.val) / g.sms.val = t₁ := by
      rw [Nat.add_mul_div_right _ _ g.posSMS, Nat.div_eq_of_lt hp1, Nat.zero_add]
    have hq2 : (pid₂.val + t₂ * g.sms.val) / g.sms.val = t₂ := by
      rw [Nat.add_mul_div_right _ _ g.posSMS, Nat.div_eq_of_lt hp2, Nat.zero_add]
    have h := congrArg (· / g.sms.val) heq; dsimp only at h; rw [hq1, hq2] at h; exact h
  exact ⟨Fin.ext hpEq, htEq⟩

/-- Derived from `pendingCount` + `pendingSpec`: every in-flight transfer is in `s.pending`. -/
private theorem inFlight_mem_pending {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) {tr : Transfer} (h : 0 < tr.pending s.trace) :
    ∃ o ∈ s.pending, o.transfer = tr := by
  have hc := inv.pendingCount tr
  unfold Transfer.pending at h
  have hpos : 0 < s.pending.countP (fun o => decide (o.transfer = tr)) := by omega
  obtain ⟨o, ho, hdec⟩ := List.countP_pos_iff.mp hpos
  exact ⟨o, ho, of_decide_eq_true hdec⟩

/-- Under `Inv`, every cell in `A[dst][src_slice]` is NOT in flight once `SlicePublished dst src` holds. -/
private theorem not_inFlight_of_delivered {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) {dst src : Fin g.w} (hpub : g.SlicePublished dst src s.history)
    {p : Addr} (hp : p ∈ g.sliceCells dst.val src.val) : ¬ InFlight s.trace p := by
  rintro ⟨t, hpend, hmem⟩
  obtain ⟨o, hop, rfl⟩ := g.inFlight_mem_pending inv hpend
  obtain ⟨dst', src', hne', _, htr, _, _, _, hnod⟩ := inv.pendingSpec o hop
  rw [htr, g.sliceTransfer_dst] at hmem
  by_cases heq : dst' = dst ∧ src' = src
  · obtain ⟨rfl, rfl⟩ := heq
    rcases hpub with rfl | hdel
    · exact hne' rfl
    · exact hnod hdel
  · have hne : dst'.val ≠ dst.val ∨ src'.val ≠ src.val := by
      by_contra h; push Not at h; exact heq ⟨Fin.ext h.1, Fin.ext h.2⟩
    exact g.sliceCells_disjoint hne hmem hp

/-- Under `Inv`, no `"ready"`, `"B"`, or `"C"` cell is ever in flight. -/
private theorem not_inFlight_of_region_ne_A {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) {p : Addr} (hne : p.region ≠ "A") : ¬ InFlight s.trace p := by
  rintro ⟨t, hpend, hmem⟩
  obtain ⟨o, hop, rfl⟩ := g.inFlight_mem_pending inv hpend
  obtain ⟨dst', src', _, _, htr, _, _, _, _⟩ := inv.pendingSpec o hop
  rw [htr, g.sliceTransfer_dst, g.sliceCells_mem_iff] at hmem
  exact hne hmem.2.1

/-- Under `Inv`, no fence occurrence exists in `s.history`, so `FencedBefore` and `PendingFence`
are always false. -/
private theorem no_fence_in_trace {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) : ∀ e ∈ s.trace, ∀ m, e.2 ≠ .fence m := by
  intro e he m hfe
  simp only [Machine.trace, List.mem_filterMap] at he
  obtain ⟨x, hx, hex⟩ := he
  obtain ⟨i, hi⟩ := List.getElem?_of_mem hx
  have hk := inv.histSpec i x hi
  cases hk <;> simp [Occurrence.event?] at hex
  · obtain ⟨_, rfl⟩ := hex; cases hfe
  · obtain ⟨_, rfl⟩ := hex; cases hfe
  · obtain ⟨_, rfl⟩ := hex; simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at hfe
  · obtain ⟨_, rfl⟩ := hex; simp [relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hfe
  · obtain ⟨_, rfl⟩ := hex; simp [Shape.waitEvent] at hfe
  · obtain ⟨_, rfl⟩ := hex; cases hfe

private theorem not_pendingFence_of_initiate {s : Machine} {x : Emission} {tr : Transfer}
    (hev : x.event = .initiate tr) : ¬ PendingFence s x := by
  simp [PendingFence, hev]

private theorem not_pendingFence_of_wait {s : Machine} {x : Emission}
    {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode}
    (hev : x.event = .wait c cmp n m) : ¬ PendingFence s x := by
  simp [PendingFence, hev]

private theorem not_fencedBefore {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) (prior o : Outstanding) : ¬ FencedBefore s.toMachine prior o := by
  intro hf
  unfold FencedBefore at hf
  obtain ⟨_, _, ⟨caller, idx, m, _, _, _, _, hget⟩, _⟩ := hf
  have hmem : (caller, Event.fence (.shmem m)) ∈ s.trace := by
    obtain ⟨x, hx, hex⟩ := Option.bind_eq_some_iff.mp hget
    exact List.mem_filterMap.mpr ⟨x, List.mem_of_getElem? hx, hex⟩
  exact g.no_fence_in_trace inv _ hmem (.shmem m) rfl

/-! ### Initial configuration satisfies `Inv` -/

private theorem init_inv (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) : Inv g aIn bIn ((g.t07Launch w).initial init) where
  localA := hinit.localA
  localB := hinit.localB
  readySelf := fun r => by simpa using hinit.readyInit r r
  sliceMem := fun dst src hne =>
    ⟨fun hdel => by obtain ⟨i, _, hi⟩ := hdel; simp [Launch.initial] at hi,
     fun _ => by have h := hinit.readyInit dst src; rw [if_neg hne] at h; exact h⟩
  pendingSpec := fun _ h => by simp [Launch.initial] at h
  pendingNodup := by simp [Launch.initial]
  histSpec := fun _ _ h => by simp [Launch.initial] at h
  delivUnique := fun _ _ _ _ h => by obtain ⟨_, hi⟩ := h; simp [Launch.initial] at hi
  k17WriteUnique := fun _ _ _ _ _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h
  pendingCount := fun _ => by simp [Launch.initial, Machine.trace]
  relayWaitCtrl := fun dst src relay hpath => by
    have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
    rw [hpath] at hspec
    obtain ⟨hnode, hloc, rfl, _⟩ := hspec
    exact .beforeWait
      (Or.inl (by simp [Launch.initial, t07Launch, g.classify_relayWait src dst hnode hloc]))
      (hinit.relayMarkInit dst src)
  writerCtrl := fun dst src hne => by
    have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
    generalize hp : RelayOrder.writerPath g.n g.l g.posL dst src = p at hspec
    cases p with
    | localBootstrap => exact False.elim (hne hspec)
    | directIntra =>
      apply WriterCtrl.intraBefore hp
      · left; simp [Launch.initial, t07Launch, g.classify_intra src dst hspec.1 hne]
      · simp [Launch.initial]
      · rintro ⟨i, _, hi⟩; simp [Launch.initial] at hi
    | directK18 =>
      let idx := g.k18Idx dst src hspec.1 hspec.2.1
      have hw : g.sliceWriter dst src = g.k18Agent src idx := by
        unfold sliceWriter; split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h
      apply WriterCtrl.k18Before idx hp hw
      · left; simp [Launch.initial, t07Launch, g.classify_k18 src idx]
      · simp [Launch.initial]
      · rintro ⟨i, _, hi⟩; simp [Launch.initial] at hi
    | relayed relay =>
      obtain ⟨hnode, hloc, rfl, _⟩ := hspec
      apply WriterCtrl.relayBeforePutWait (RelayOrder.relayRank g.n g.l g.posL dst src) hp
      · left; simp [Launch.initial, t07Launch, g.classify_relayPut src dst hnode hloc]
      · simp [Launch.initial]
      · rintro ⟨i, _, hi⟩; simp [Launch.initial] at hi
  k17Ctrl := fun dst pid =>
    K17Ctrl.atStart
      (by simp [Launch.initial, t07Launch, g.classify_k17 dst pid])
      (hinit.k17Init dst pid)
      (fun _ _ _ _ _ hi => by simp [Launch.initial] at hi)
  idlePC := fun a hcls => by simp [Launch.initial, t07Launch, hcls]

/-! ### Preservation helpers for `step.segment`, `step.fire`, `step.deliver` -/

private theorem relayWaitCtrl_frame {dst src relay : Fin g.w} {s s' : Config T07PC}
    (hrw : RelayWaitCtrl g dst src relay s)
    (hpc : s'.pc (g.relayWaitAgent src dst) = s.pc (g.relayWaitAgent src dst))
    (hmark : s'.mem.cell (g.relayMarkWord dst src) = s.mem.cell (g.relayMarkWord dst src))
    (hhist : ∃ ys, s'.history = s.history ++ ys) :
    RelayWaitCtrl g dst src relay s' := by
  obtain ⟨ys, hheq⟩ := hhist
  cases hrw with
  | beforeWait hp0 hm0 =>
    exact .beforeWait (hp0.imp hpc.trans hpc.trans) (hmark.trans hm0)
  | beforeMark hp0 hwaited hrel hm0 =>
    obtain ⟨irw, hlt, hirw⟩ := hwaited
    exact .beforeMark (hp0.imp hpc.trans hpc.trans)
      ⟨irw, by rw [hheq, List.length_append]; omega, by rw [hheq]; exact getElem?_append_left_of_some hirw⟩
      (by rw [hheq]; exact g.sliceDelivered_mono hrel) (hmark.trans hm0)
  | afterMark hp0 hmarked hrel hm0 =>
    obtain ⟨irw, irm, h1, h2, hirw, hirm⟩ := hmarked
    exact .afterMark (hp0.imp hpc.trans hpc.trans)
      ⟨irw, irm, h1, by rw [hheq, List.length_append]; omega,
        by rw [hheq]; exact getElem?_append_left_of_some hirw,
        by rw [hheq]; exact getElem?_append_left_of_some hirm⟩
      (by rw [hheq]; exact g.sliceDelivered_mono hrel) (hmark.trans hm0)

private theorem writerCtrl_frame {dst src : Fin g.w} {s s' : Config T07PC}
    (hwc : WriterCtrl g dst src s)
    (hpc : s'.pc (g.sliceWriter dst src) = s.pc (g.sliceWriter dst src))
    (hpend : s'.pending = s.pending)
    (hhist : ∃ ys, s'.history = s.history ++ ys ∧
      (∀ y ∈ ys, ∀ a t st, y = .delivered a t st → t ≠ g.sliceTransfer dst src)) :
    WriterCtrl g dst src s' := by
  obtain ⟨ys, hheq, hnodel⟩ := hhist
  have hnod_preserve : ¬ g.SliceDelivered dst src s.history → ¬ g.SliceDelivered dst src s'.history := by
    intro hnod ⟨i, initIdx, hi⟩
    rw [hheq] at hi
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hi
      exact hnod ⟨i, initIdx, hi⟩
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
      exact hnodel _ (List.mem_of_getElem? hi) _ _ _ rfl rfl
  cases hwc with
  | k18Before i hp hw hp0 hnop hnod =>
    rw [hw] at hpc
    exact .k18Before i hp hw (hp0.imp hpc.trans hpc.trans) (by rw [hpend]; exact hnop) (hnod_preserve hnod)
  | intraBefore hp hp0 hnop hnod =>
    have hw : g.sliceWriter dst src = g.intraAgent src dst := by
      unfold sliceWriter; split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h
    rw [hw] at hpc
    exact .intraBefore hp (hp0.imp hpc.trans hpc.trans) (by rw [hpend]; exact hnop) (hnod_preserve hnod)
  | relayBeforePutWait relay hp hp0 hnop hnod =>
    have hw : g.sliceWriter dst src = g.relayPutAgent src dst := by
      unfold sliceWriter; split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h
    rw [hw] at hpc
    exact .relayBeforePutWait relay hp (hp0.imp hpc.trans hpc.trans) (by rw [hpend]; exact hnop) (hnod_preserve hnod)
  | relayBeforePut relay hp hp0 hprev hrel hnop hnod =>
    have hw : g.sliceWriter dst src = g.relayPutAgent src dst := by
      unfold sliceWriter; split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h
    rw [hw] at hpc
    obtain ⟨irw, irm, irs, h1, h2, h3, hirw, hirm, hirs⟩ := hprev
    exact .relayBeforePut relay hp (hp0.imp hpc.trans hpc.trans)
      ⟨irw, irm, irs, h1, h2, by rw [hheq, List.length_append]; omega,
        by rw [hheq]; exact getElem?_append_left_of_some hirw,
        by rw [hheq]; exact getElem?_append_left_of_some hirm,
        by rw [hheq]; exact getElem?_append_left_of_some hirs⟩
      (by rw [hheq]; exact g.sliceDelivered_mono hrel)
      (by rw [hpend]; exact hnop) (hnod_preserve hnod)
  | afterInit hvp hst =>
    refine .afterInit (by revert hvp; cases hp : RelayOrder.writerPath g.n g.l g.posL dst src <;> simp [hpc]) ?_
    rcases hst with ⟨⟨o, ho, h1, h2⟩, hnod⟩ | ⟨hnop, hdel⟩
    · exact Or.inl ⟨⟨o, by rw [hpend]; exact ho, h1, h2⟩, hnod_preserve hnod⟩
    · exact Or.inr ⟨by rw [hpend]; exact hnop, by rw [hheq]; exact g.sliceDelivered_mono hdel⟩

private theorem k17Ctrl_frame {aIn bIn : Nat → Nat → Nat → ℝ} {dst : Fin g.w} {pid : Fin g.activeCtas}
    {s s' : Config T07PC} (hkc : K17Ctrl g aIn bIn dst pid s)
    (hpc : s'.pc (g.k17Agent dst pid) = s.pc (g.k17Agent dst pid))
    (hlocal : DistState.SameLocal (g.k17Agent dst pid) s.mem s'.mem)
    (hcCell : ∀ (t' : Nat) (i : Fin g.bm) (j : Fin g.bn),
      t' < (g.shape dst).ctaTurns pid.val →
      (g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val < g.M →
      (g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val < g.N →
      s'.mem.cell (g.cCell dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
        ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val)) =
        s.mem.cell (g.cCell dst.val ((g.shape dst).offM ((g.shape dst).tileId pid.val t') + i.val)
          ((g.shape dst).offN ((g.shape dst).tileId pid.val t') + j.val)))
    (hhist : ∃ ys, s'.history = s.history ++ ys ∧
      ∀ y ∈ ys, ∀ rd wr, y = .segment (g.k17Agent dst pid) rd wr → False) :
    K17Ctrl g aIn bIn dst pid s' := by
  obtain ⟨ys, hheq, hnoseg⟩ := hhist
  have hnot_preserve : ∀ t',
      (∀ (i : Nat) (rd wr : Set Addr), s.history[i]? = some (Occurrence.segment (g.k17Agent dst pid) rd wr) →
        ∀ p : Addr, p ∈ wr → (p.region, p.offset) ∉ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val t')) →
      (∀ (i : Nat) (rd wr : Set Addr), s'.history[i]? = some (Occurrence.segment (g.k17Agent dst pid) rd wr) →
        ∀ p : Addr, p ∈ wr → (p.region, p.offset) ∉ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val t')) := by
    intro t' hno i rd wr hi p hp
    rw [hheq] at hi
    by_cases hlt : i < s.history.length
    · rw [List.getElem?_append_left hlt] at hi
      exact hno i rd wr hi p hp
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
      exact False.elim (hnoseg _ (List.mem_of_getElem? hi) rd wr rfl)
  have hwr_iff : ∀ turn, (g.shape dst).WaitReady pid.val turn (s.mem.view (g.k17Agent dst pid)) →
      (g.shape dst).WaitReady pid.val turn (s'.mem.view (g.k17Agent dst pid)) := by
    intro turn hw
    have hr := sameLocal_regs hlocal
    exact ⟨⟨hr ▸ hw.stat.regM, hr ▸ hw.stat.regN, hr ▸ hw.stat.regK, hr ▸ hw.stat.numM,
      hr ▸ hw.stat.numN, hr ▸ hw.stat.kTiles, hr ▸ hw.stat.numTiles, hr ▸ hw.stat.nodeId,
      hr ▸ hw.stat.nnodes, hr ▸ hw.stat.descA, hr ▸ hw.stat.descB, hr ▸ hw.stat.descC,
      hr ▸ hw.stat.mPerRank, hr ▸ hw.stat.perRankReg, hr ▸ hw.stat.groupSpan⟩,
      hr ▸ hw.tileIdReg, hr ▸ hw.kiReg, hr ▸ hw.offMReg, hr ▸ hw.offNReg, hr ▸ hw.readyReg, hr ▸ hw.accReg⟩
  cases hkc with
  | atStart hp0 hgd hno =>
    exact .atStart (hpc.trans hp0) ((g.k17StartGuard_of_sameLocal hlocal).mp hgd) (fun t' ht' => hnot_preserve t' (hno t' ht'))
  | waitingAt turn q ht hlo hhi hp0 hwr hpw hpt hno =>
    refine .waitingAt turn q ht hlo hhi (hpc.trans hp0) (hwr_iff turn hwr)
      (fun q' h1 h2 => by rw [hheq]; exact g.k17Waited_mono (hpw q' h1 h2))
      (fun t' hlt => ?_) (fun t' hge ht' => hnot_preserve t' (hno t' hge ht'))
    obtain ⟨⟨idx, htd⟩, hmem⟩ := hpt t' hlt
    exact ⟨⟨idx, by rw [hheq]; exact g.k17TurnDoneAt_mono htd⟩, fun i j hi hj =>
      (hcCell t' i j (lt_trans hlt ht) hi hj).trans (hmem i j hi hj)⟩
  | readyAfterWait turn q ht hlo hhi hp0 hwr hpw hpt hno =>
    refine .readyAfterWait turn q ht hlo hhi (hpc.trans hp0) (hwr_iff turn hwr)
      (fun q' h1 h2 => by rw [hheq]; exact g.k17Waited_mono (hpw q' h1 h2))
      (fun t' hlt => ?_) (fun t' hge ht' => hnot_preserve t' (hno t' hge ht'))
    obtain ⟨⟨idx, htd⟩, hmem⟩ := hpt t' hlt
    exact ⟨⟨idx, by rw [hheq]; exact g.k17TurnDoneAt_mono htd⟩, fun i j hi hj =>
      (hcCell t' i j (lt_trans hlt ht) hi hj).trans (hmem i j hi hj)⟩
  | retired hp0 hall =>
    refine .retired (hpc.trans hp0) (fun t' hlt => ?_)
    obtain ⟨⟨idx, htd⟩, hmem⟩ := hall t' hlt
    exact ⟨⟨idx, by rw [hheq]; exact g.k17TurnDoneAt_mono htd⟩, fun i j hi hj =>
      (hcCell t' i j hlt hi hj).trans (hmem i j hi hj)⟩

private theorem view_mem_plain {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {r : Rank} (hr : a.rankOf = r) (σ : DistState) (reg : RegionName) (off : Nat)
    (hreg : reg.name.toList.head? ≠ some '@') :
    (σ.view a).mem reg off = σ.cell ⟨.global r, reg, off⟩ := by
  rw [DistState.view_eq_subView]
  have hv := ViewName.visible_global a r reg off
  have h := DistState.subView_mem_visible σ ha ⟨.global r, reg, off⟩ hv
  have hname : ViewName.name a ⟨.global r, reg, off⟩ hv = reg := by
    subst hr; exact ViewName.plain_home a reg hreg
  rw [hname] at h; exact h

/-- Helper: build `Shape.TileBacked` for a K17 tile `t` once every rank `q ∈ [rankBeg t, rankEnd t]`
has been published in `s.history`. -/
private theorem tileBacked_of_published {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) (dst : Fin g.w) (pid : Fin g.activeCtas) (turn : Nat)
    (hturn : turn < (g.shape dst).ctaTurns pid.val)
    (hpub : ∀ q, (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ q →
      q ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn) →
      ∃ hq : q < g.w, g.SlicePublished dst ⟨q, hq⟩ s.history) :
    (g.shape dst).TileBacked ((g.shape dst).tileId pid.val turn) (s.mem.view (g.k17Agent dst pid))
      (fun r k => aIn (r / g.rows) (r % g.rows) k) (bIn dst.val) := by
  let cfg := g.shape dst
  let t := cfg.tileId pid.val turn
  have htLt : t < cfg.total := cfg.tile_lt_total pid.isLt hturn
  have hcov := cfg.tile_coverage htLt
  constructor
  · intro r hlo hhi hrM k hkK
    have hqLt : r / g.rows < g.w := (Nat.div_lt_iff_lt_mul g.posRows).mpr hrM
    have hqBounds := hcov.2.2.2.2.2.2 r hlo hhi hrM
    obtain ⟨_, hpubQ⟩ := hpub (r / g.rows) hqBounds.1 hqBounds.2
    have hcell : s.mem.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)) := by
      have hrm : (r / g.rows) * g.rows + r % g.rows = r := by rw [Nat.mul_comm, Nat.div_add_mod]
      have hmodLt : r % g.rows < g.rows := Nat.mod_lt _ g.posRows
      rcases hpubQ with hself | hdel
      · have hval : (⟨r / g.rows, hqLt⟩ : Fin g.w) = dst := hself
        have heq := inv.localA dst (r % g.rows) hmodLt k hkK
        have hqeq : r / g.rows = dst.val := congrArg Fin.val hval
        have hr_eq : dst.val * g.rows + r % g.rows = r := by rw [← hqeq, hrm]
        rw [hr_eq] at heq
        simpa only [hqeq] using heq
      · by_cases hne : (⟨r / g.rows, hqLt⟩ : Fin g.w) = dst
        · have heq := inv.localA dst (r % g.rows) hmodLt k hkK
          have hqeq : r / g.rows = dst.val := congrArg Fin.val hne
          have hr_eq : dst.val * g.rows + r % g.rows = r := by rw [← hqeq, hrm]
          rw [hr_eq] at heq
          simpa only [hqeq] using heq
        · have heq := ((inv.sliceMem dst ⟨r / g.rows, hqLt⟩ hne).1 hdel).2 (r % g.rows) hmodLt k hkK
          dsimp only at heq; rw [hrm] at heq; exact heq
    rw [view_mem_plain (c := ⟨dst.val, [pid.val, 2]⟩) rfl rfl s.mem "A" _ (by decide)]
    change (s.mem.cell (g.aCell dst.val r k)).readAs .fp16 = some (some (aIn (r / g.rows) (r % g.rows) k))
    rw [hcell]; rfl
  · intro c _ _ hcN k hkK
    rw [view_mem_plain (c := ⟨dst.val, [pid.val, 2]⟩) rfl rfl s.mem "B" _ (by decide)]
    change (s.mem.cell (g.bCell dst.val c k)).readAs .fp16 = some (some (bIn dst.val c k))
    rw [inv.localB dst c hcN k hkK]; rfl

/-- Helper: under `Inv`, any issued K17 wait on `q < g.w` implies `SlicePublished dst q`. -/
private theorem k17Waited_implies_published {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) {dst : Fin g.w} {pid : Fin g.activeCtas} {q : Fin g.w}
    (hw : g.K17Waited dst pid q.val s.history) : g.SlicePublished dst q s.history := by
  obtain ⟨i, hi⟩ := hw
  generalize he : Occurrence.issued (g.k17Agent dst pid)
    ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q.val, .noValue⟩ = occ at hi
  have hk := inv.histSpec i occ hi
  cases hk with
  | emptySeg _ => cases he
  | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
  | delivSlice _ _ _ _ _ _ => cases he
  | initSlice _ _ hne _ =>
    have ha : g.sliceWriter _ _ = g.k17Agent dst pid := (Occurrence.issued.inj he).1.symm
    exact False.elim (g.sliceWriter_ne_k17 hne ha)
  | relayWaitEv _ _ _ _ _ =>
    have ha := (Occurrence.issued.inj he).1
    simp [relayWaitAgent, k17Agent] at ha
  | relayMarkEv _ _ _ _ _ =>
    have ha := (Occurrence.issued.inj he).1
    simp [relayWaitAgent, k17Agent] at ha
  | relayPutWaitEv _ _ _ _ _ =>
    have ha := (Occurrence.issued.inj he).1
    simp [relayPutAgent, k17Agent] at ha
  | k17WaitEv dst' pid' q' hpub =>
    have ⟨ha, hev⟩ := Occurrence.issued.inj he
    have hdst : dst' = dst := by
      simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq] at ha
      exact Fin.ext ha.1.symm
    subst hdst
    have hqeq : q' = q := by
      have hwe := congrArg Emission.event hev
      simp only [Shape.waitEvent, Event.wait.injEq, Counter.word.injEq, Addr.mk.injEq] at hwe
      exact Fin.ext hwe.1.2.2.symm
    subst hqeq
    by_cases hne : q' = dst'
    · exact Or.inl hne
    · obtain ⟨idel, _, hdel⟩ := hpub hne
      exact Or.inr ⟨idel, hdel⟩

/-- Helper: `step.segment` preserves `Inv`. -/
private theorem step_segment_inv (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s : Config T07PC} (inv : Inv g aIn bIn s) {a : Agent} {pc : T07PC} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc)) (code : seg = ((g.t07Launch w).program a).segment pc)
    (owner : seg.agent = a)
    (access : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt (g.t07Launch w).symm a p ∧ ¬ InFlight s.trace p)
    (success : seg.run s.mem = some mem) :
    Inv g aIn bIn { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((g.t07Launch w).program a).next pc s.mem).cursor } := by
  let s' : Config T07PC := { s with
    mem := mem
    history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc a (((g.t07Launch w).program a).next pc s.mem).cursor }
  have htr_eq : s'.trace = s.trace := by
    simp [s', Machine.trace, List.filterMap_append, Occurrence.event?]
  have hdeliv_iff : ∀ dst src, g.SliceDelivered dst src s'.history ↔ g.SliceDelivered dst src s.history := by
    intro dst src
    constructor
    · rintro ⟨i, initIdx, hi⟩
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi; exact ⟨i, initIdx, hi⟩
      · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
        have hlen : i - s.history.length = 0 := by
          cases h : i - s.history.length with | zero => rfl | succ m => simp [h] at hi
        simp [hlen] at hi
    · exact g.sliceDelivered_mono
  have hdelivAt_iff : ∀ dst src i, g.DeliveredAt dst src s'.history i ↔ g.DeliveredAt dst src s.history i := by
    intro dst src i
    constructor
    · rintro ⟨initIdx, hi⟩
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi; exact ⟨initIdx, hi⟩
      · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
        cases h : i - s.history.length <;> simp [h] at hi
    · exact g.deliveredAt_mono
  -- Helper for empty-segment steps (k18, intra, relayWait, relayPut, k17Start, k17Wait mid-loop):
  have hempty_case : ∀ (hcell : ∀ p, mem.cell p = s.mem.cell p)
      (hrd : seg.reads s.mem = ∅) (hwr : seg.writes s.mem = ∅)
      (hrwctrl : ∀ dst src relay, RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay →
        RelayWaitCtrl g dst src relay s')
      (hwctrl : ∀ dst src, src ≠ dst → WriterCtrl g dst src s')
      (hkctrl : ∀ dst pid, K17Ctrl g aIn bIn dst pid s')
      (hidle : ∀ b, g.classifyAgent b = .idle → s'.pc b = none),
      Inv g aIn bIn s' := by
    intro hcell hrd hwr hrwctrl hwctrl hkctrl hidle
    refine ⟨fun r row hr k hk => (hcell _).trans (inv.localA r row hr k hk),
      fun r col hc k hk => (hcell _).trans (inv.localB r col hc k hk),
      fun r => (hcell _).trans (inv.readySelf r),
      fun dst src hne => ⟨fun hd => by
          have hd0 := (hdeliv_iff dst src).mp hd
          have hm := (inv.sliceMem dst src hne).1 hd0
          exact ⟨(hcell _).trans hm.1, fun row hr k hk => (hcell _).trans (hm.2 row hr k hk)⟩,
        fun hnd => (hcell _).trans ((inv.sliceMem dst src hne).2 (fun hd => hnd ((hdeliv_iff dst src).mpr hd)))⟩,
      fun o ho => by
        obtain ⟨dst, src, hne, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho
        exact ⟨dst, src, hne, h1, h2, h3,
          by dsimp only [s']; rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt h4,
          getElem?_append_left_of_some h5, fun hd => h6 ((hdeliv_iff dst src).mp hd)⟩,
      inv.pendingNodup,
      fun i x hi => by
        by_cases hlt : i < s.history.length
        · rw [List.getElem?_append_left hlt] at hi
          exact g.histKind_mono (inv.histSpec i x hi)
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
          have h0 : i - s.history.length = 0 := by
            cases h : i - s.history.length with | zero => rfl | succ _ => simp [h] at hi
          simp [h0] at hi; subst hi; rw [hrd, hwr]; exact .emptySeg a,
      fun dst src i j h1 h2 => inv.delivUnique dst src i j ((hdelivAt_iff dst src i).mp h1) ((hdelivAt_iff dst src j).mp h2),
      fun dst pid₁ pid₂ t₁ t₂ i₁ i₂ rd₁ wr₁ rd₂ wr₂ p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
        have hlt1 : i₁ < s.history.length := by
          by_contra hge
          rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
          cases h : i₁ - s.history.length <;> simp [h] at h1
          obtain ⟨_, _, rfl⟩ := h1; rw [hwr] at hp1; exact hp1
        have hlt2 : i₂ < s.history.length := by
          by_contra hge
          rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
          cases h : i₂ - s.history.length <;> simp [h] at h2
          obtain ⟨_, _, rfl⟩ := h2; rw [hwr] at hp2; exact hp2
        rw [List.getElem?_append_left hlt1] at h1
        rw [List.getElem?_append_left hlt2] at h2
        exact inv.k17WriteUnique dst pid₁ pid₂ t₁ t₂ i₁ i₂ rd₁ wr₁ rd₂ wr₂ p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
      fun tr => by rw [htr_eq]; exact inv.pendingCount tr,
      hrwctrl, hwctrl, hkctrl, hidle⟩
  cases hcls : g.classifyAgent a with
  | idle =>
    rw [inv.idlePC a hcls] at atPC; cases atPC
  | k18 src i =>
    have ha : a = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
    subst ha
    let dst := g.k18Dst src i
    have hne : src ≠ dst := by
      have hav := Routing.avoids_home_node g.posL src i
      intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
    have hpath := g.k18Dst_path src i
    have hw_eq := g.sliceWriter_k18 src i
    have htr_eq' : g.sliceTransfer dst src = g.copyTransfer src.val src.val (Routing.peer g.w g.l src.val i.val) := by
      unfold sliceTransfer; rw [hpath]; rfl
    have hwc := inv.writerCtrl dst src hne
    have hrun_noop : mem = s.mem ∧ seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
      rw [code] at success ⊢; simp only [t07Launch, hcls] at success ⊢
      cases pc <;> simp [k18Program, noopSegment, failSegment] at success ⊢
      all_goals exact success.symm
    obtain ⟨rfl, hrd, hwr⟩ := hrun_noop
    apply hempty_case (fun _ => rfl) hrd hwr
    · intro dst' src' rel' hp'
      have hneRW : g.relayWaitAgent src' dst' ≠ g.k18Agent src i := by simp [relayWaitAgent, k18Agent]
      exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
        (Function.update_of_ne hneRW _ _) rfl ⟨[_], rfl⟩
    · intro dst' src' hne'
      by_cases hsame : dst' = dst ∧ src' = src
      · obtain ⟨rfl, rfl⟩ := hsame
        cases hwc with
        | k18Before i' hp' hw' hpc' hnop' hnod' =>
          have hi_eq : i' = i := by
            have := hw'.symm.trans hw_eq
            simp only [k18Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at this
            exact Fin.ext this.2.1
          subst hi_eq
          rcases hpc' with hst | hwt
          · rw [hst] at atPC; cases Option.some.inj atPC
            apply WriterCtrl.k18Before i' hp' hw'
            · right; simp [s', Function.update_self, t07Launch, hcls, k18Program, Next.cursor, htr_eq']
            · exact hnop'
            · exact fun hd => hnod' ((hdeliv_iff dst src').mp hd)
          · rw [hwt] at atPC; cases atPC
        | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
        | afterInit hvp hst =>
          rw [hpath] at hvp
          rw [hw_eq] at hvp
          rcases hvp with hdone | hnone
          · rw [hdone] at atPC; cases Option.some.inj atPC
            refine WriterCtrl.afterInit ?_ ?_
            · rw [hpath, hw_eq]; right; simp [s', Function.update_self, t07Launch, hcls, k18Program, Next.cursor]
            · rcases hst with ⟨h1, hnod⟩ | ⟨h1, hdel⟩
              · exact Or.inl ⟨h1, fun hd => hnod ((hdeliv_iff dst src').mp hd)⟩
              · exact Or.inr ⟨h1, g.sliceDelivered_mono hdel⟩
          · rw [hnone] at atPC; cases atPC
      · have hneW : g.sliceWriter dst' src' ≠ g.k18Agent src i := by
          intro heq
          rw [← hw_eq] at heq
          exact hsame (g.sliceWriter_inj hne' hne heq)
        exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
          (Function.update_of_ne hneW _ _) rfl
          ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩
    · intro dst' pid'
      have hneK : g.k17Agent dst' pid' ≠ g.k18Agent src i := by simp [k17Agent, k18Agent]
      exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
        (by unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => rfl)
        ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩
    · intro b hb
      have hneb : b ≠ g.k18Agent src i := fun h => by rw [h, hcls] at hb; cases hb
      dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb
  | intra src dst hnode hne =>
    have ha : a = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
    subst ha
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra := by
      simp [RelayOrder.writerPath, hnode]; exact hne
    have hw_eq := g.sliceWriter_directIntra hnode hne
    have htr_eq' : g.sliceTransfer dst src = g.copyTransfer src.val src.val dst.val := by
      unfold sliceTransfer; rw [hpath]
    have hwc := inv.writerCtrl dst src hne
    have hrun_noop : mem = s.mem ∧ seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
      subst code; simp only [t07Launch, hcls] at success ⊢
      cases pc <;> simp [intraProgram, noopSegment, failSegment] at success ⊢
      all_goals exact success.symm
    obtain ⟨rfl, hrd, hwr⟩ := hrun_noop
    apply hempty_case (fun _ => rfl) hrd hwr
    · intro dst' src' rel' hp'
      have hneRW : g.relayWaitAgent src' dst' ≠ g.intraAgent src dst := by simp [relayWaitAgent, intraAgent]
      exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
        (Function.update_of_ne hneRW _ _) rfl ⟨[_], rfl⟩
    · intro dst' src' hne'
      by_cases hsame : dst' = dst ∧ src' = src
      · obtain ⟨rfl, rfl⟩ := hsame
        cases hwc with
        | intraBefore hp' hpc' hnop' hnod' =>
          rcases hpc' with hst | hwt
          · rw [hst] at atPC; cases Option.some.inj atPC
            apply WriterCtrl.intraBefore hp'
            · right; simp [s', Function.update_self, t07Launch, hcls, intraProgram, Next.cursor, htr_eq']
            · exact hnop'
            · exact fun hd => hnod' ((hdeliv_iff dst' src').mp hd)
          · rw [hwt] at atPC; cases atPC
        | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
        | afterInit hvp hst =>
          rw [hpath, hw_eq] at hvp
          rcases hvp with hdone | hnone
          · rw [hdone] at atPC; cases Option.some.inj atPC
            refine WriterCtrl.afterInit ?_ ?_
            · rw [hpath, hw_eq]; right; simp [s', Function.update_self, t07Launch, hcls, intraProgram, Next.cursor]
            · rcases hst with ⟨h1, hnod⟩ | ⟨h1, hdel⟩
              · exact Or.inl ⟨h1, fun hd => hnod ((hdeliv_iff dst' src').mp hd)⟩
              · exact Or.inr ⟨h1, g.sliceDelivered_mono hdel⟩
          · rw [hnone] at atPC; cases atPC
      · have hneW : g.sliceWriter dst' src' ≠ g.intraAgent src dst := by
          intro heq; rw [← hw_eq] at heq; exact hsame (g.sliceWriter_inj hne' hne heq)
        exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
          (Function.update_of_ne hneW _ _) rfl
          ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩
    · intro dst' pid'
      have hneK : g.k17Agent dst' pid' ≠ g.intraAgent src dst := by simp [k17Agent, intraAgent]
      exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
        (by unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => rfl)
        ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩
    · intro b hb
      have hneb : b ≠ g.intraAgent src dst := fun h => by rw [h, hcls] at hb; cases hb
      dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb
  | relayWait src dst hnode hloc =>
    have ha : a = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
    subst ha
    have hne : src ≠ dst := fun h => hnode (by rw [h])
    let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
      simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
    have hrwc := inv.relayWaitCtrl dst src relay hpath
    have hrun_noop : mem = s.mem ∧ seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
      subst code; simp only [t07Launch, hcls] at success ⊢
      cases pc <;> simp [relayWaitProgram, noopSegment, failSegment] at success ⊢
      all_goals exact success.symm
    obtain ⟨rfl, hrd, hwr⟩ := hrun_noop
    apply hempty_case (fun _ => rfl) hrd hwr
    · intro dst' src' rel' hp'
      by_cases hsame : dst' = dst ∧ src' = src
      · obtain ⟨rfl, rfl⟩ := hsame
        have hrel' : rel' = relay := (RelayOrder.WriterPath.relayed.inj (hpath.symm.trans hp')).symm
        rw [hrel']
        cases hrwc with
        | beforeWait hpc' hm0 =>
          rcases hpc' with hst | hwt
          · rw [hst] at atPC; cases Option.some.inj atPC
            exact .beforeWait
              (Or.inr (by simp [s', Function.update_self, t07Launch, hcls, relayWaitProgram, Next.cursor, relay]))
              hm0
          · rw [hwt] at atPC; cases atPC
        | beforeMark hpc' hwaited hrel hm0 =>
          rcases hpc' with hst | hwt
          · rw [hst] at atPC; cases Option.some.inj atPC
            obtain ⟨irw, hlt, hirw⟩ := hwaited
            exact .beforeMark
              (Or.inr (by simp [s', Function.update_self, t07Launch, hcls, relayWaitProgram, Next.cursor]))
              ⟨irw, by dsimp only [s']; rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt,
                getElem?_append_left_of_some hirw⟩
              (g.sliceDelivered_mono hrel) hm0
          · rw [hwt] at atPC; cases atPC
        | afterMark hpc' hmarked hrel hm0 =>
          rcases hpc' with hdone | hnone
          · rw [hdone] at atPC; cases Option.some.inj atPC
            obtain ⟨irw, irm, h1, h2, hirw, hirm⟩ := hmarked
            exact .afterMark
              (Or.inr (by simp [s', Function.update_self, t07Launch, hcls, relayWaitProgram, Next.cursor]))
              ⟨irw, irm, h1, by dsimp only [s']; rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt h2,
                getElem?_append_left_of_some hirw, getElem?_append_left_of_some hirm⟩
              (g.sliceDelivered_mono hrel) hm0
          · rw [hnone] at atPC; cases atPC
      · have hneRW : g.relayWaitAgent src' dst' ≠ g.relayWaitAgent src dst := by
          intro heq; exact hsame (g.relayWaitAgent_inj heq)
        exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
          (Function.update_of_ne hneRW _ _) rfl ⟨[_], rfl⟩
    · intro dst' src' hne'
      have hneW := g.sliceWriter_ne_relayWait (d' := dst) (s' := src) hne'
      exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
        (Function.update_of_ne hneW _ _) rfl
        ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩
    · intro dst' pid'
      have hneK : g.k17Agent dst' pid' ≠ g.relayWaitAgent src dst := by simp [k17Agent, relayWaitAgent]
      exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
        (by unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => rfl)
        ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩
    · intro b hb
      have hneb : b ≠ g.relayWaitAgent src dst := fun h => by rw [h, hcls] at hb; cases hb
      dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb
  | relayPut src dst hnode hloc =>
    have ha : a = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
    subst ha
    have hne : src ≠ dst := fun h => hnode (by rw [h])
    let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
      simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
    have hw_eq := g.sliceWriter_relayed hnode hloc
    have htr_eq' : g.sliceTransfer dst src = g.copyTransfer relay.val src.val dst.val := by
      unfold sliceTransfer; rw [hpath]
    have hwc := inv.writerCtrl dst src hne
    have hrun_noop : mem = s.mem ∧ seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
      subst code; simp only [t07Launch, hcls] at success ⊢
      cases pc <;> simp [relayPutProgram, noopSegment, failSegment] at success ⊢
      all_goals exact success.symm
    obtain ⟨rfl, hrd, hwr⟩ := hrun_noop
    apply hempty_case (fun _ => rfl) hrd hwr
    · intro dst' src' rel' hp'
      have hneRW : g.relayWaitAgent src' dst' ≠ g.relayPutAgent src dst := by simp [relayWaitAgent, relayPutAgent]
      exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
        (Function.update_of_ne hneRW _ _) rfl ⟨[_], rfl⟩
    · intro dst' src' hne'
      by_cases hsame : dst' = dst ∧ src' = src
      · obtain ⟨rfl, rfl⟩ := hsame
        cases hwc with
        | relayBeforePutWait r' hp' hpc' hnop' hnod' =>
          have hr' : r' = relay := by rw [hpath] at hp'; cases hp'; rfl
          subst hr'
          rcases hpc' with hst | hwt
          · rw [hst] at atPC; cases Option.some.inj atPC
            apply WriterCtrl.relayBeforePutWait relay hp'
            · right; simp [s', Function.update_self, t07Launch, hcls, relayPutProgram, Next.cursor]
            · exact hnop'
            · exact fun hd => hnod' ((hdeliv_iff dst' src').mp hd)
          · rw [hwt] at atPC; cases atPC
        | relayBeforePut r' hp' hpc' hprev hrel hnop' hnod' =>
          have hr' : r' = relay := by rw [hpath] at hp'; cases hp'; rfl
          subst hr'
          rcases hpc' with hst | hwt
          · rw [hst] at atPC; cases Option.some.inj atPC
            obtain ⟨irw, irm, irs, h1, h2, h3, hirw, hirm, hirs⟩ := hprev
            apply WriterCtrl.relayBeforePut relay hp'
            · right; simp [s', Function.update_self, t07Launch, hcls, relayPutProgram, Next.cursor, htr_eq', relay]
            · exact ⟨irw, irm, irs, h1, h2, by dsimp only [s']; rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt h3,
                getElem?_append_left_of_some hirw, getElem?_append_left_of_some hirm, getElem?_append_left_of_some hirs⟩
            · exact g.sliceDelivered_mono hrel
            · exact hnop'
            · exact fun hd => hnod' ((hdeliv_iff dst' src').mp hd)
          · rw [hwt] at atPC; cases atPC
        | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
        | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | afterInit hvp hst =>
          rw [hpath, hw_eq] at hvp
          rcases hvp with hdone | hnone
          · rw [hdone] at atPC; cases Option.some.inj atPC
            refine WriterCtrl.afterInit ?_ ?_
            · rw [hpath, hw_eq]; right; simp [s', Function.update_self, t07Launch, hcls, relayPutProgram, Next.cursor]
            · rcases hst with ⟨h1, hnod⟩ | ⟨h1, hdel⟩
              · exact Or.inl ⟨h1, fun hd => hnod ((hdeliv_iff dst' src').mp hd)⟩
              · exact Or.inr ⟨h1, g.sliceDelivered_mono hdel⟩
          · rw [hnone] at atPC; cases atPC
      · have hneW : g.sliceWriter dst' src' ≠ g.relayPutAgent src dst := by
          intro heq; rw [← hw_eq] at heq; exact hsame (g.sliceWriter_inj hne' hne heq)
        exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
          (Function.update_of_ne hneW _ _) rfl
          ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩
    · intro dst' pid'
      have hneK : g.k17Agent dst' pid' ≠ g.relayPutAgent src dst := by simp [k17Agent, relayPutAgent]
      exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
        (by unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => rfl)
        ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩
    · intro b hb
      have hneb : b ≠ g.relayPutAgent src dst := fun h => by rw [h, hcls] at hb; cases hb
      dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb
  | k17 dst pid =>
    have ha : a = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
    subst ha
    let cfg := g.shape dst
    have hkc := inv.k17Ctrl dst pid
    cases hkc with
    | atStart hp0 hgd hno =>
      rw [hp0] at atPC; cases Option.some.inj atPC
      obtain ⟨cut, hprep, hcut_mem, hcut_empty, hcut_wr, _⟩ :=
        cfg.prepare_start (a := g.k17Agent dst pid) rfl rfl (s.mem.view (g.k17Agent dst pid))
          pid.val hgd.1 pid.isLt hgd.2.1 hgd.2.2.1 hgd.2.2.2
      have hprepLoc : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start s.mem = some cut := by
        dsimp only [cfg] at hprep
        simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
        exact hprep
      have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start s.mem = some s.mem := rfl
      have harg : ((g.shape dst).k17Args (g.k17Agent dst pid)).agent = g.k17Agent dst pid := rfl
      have hcode_runs := Cursor.prepare_code_runs hprep (show cfg.body.start.enter _ = some _ by rfl)
      have hmem_eq : mem = s.mem.setView (g.k17Agent dst pid) cut.evaluated.state := by
        subst code
        simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
          bind, Option.bind_some] at success
        rw [Segment.ofStmts_run_view, hcode_runs] at success
        exact (Option.some.inj success).symm
      have hrd : seg.reads s.mem = ∅ := by
        subst code; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
        have hf := hcut_empty (s.mem.view (g.k17Agent dst pid))
        ext p; simp [Segment.ofStmts, hf]
      have hwr : seg.writes s.mem = ∅ := by
        subst code; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
        have hf := hcut_empty (s.mem.view (g.k17Agent dst pid))
        ext p; simp [Segment.ofStmts, hf]
      have hcell : ∀ p, mem.cell p = s.mem.cell p := by
        rw [hmem_eq]; intro p; exact cell_setView_of_same_mem (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem hcut_mem p
      apply hempty_case hcell hrd hwr
      · intro dst' src' rel' hp'
        have hneRW : g.relayWaitAgent src' dst' ≠ g.k17Agent dst pid := by simp [relayWaitAgent, k17Agent]
        exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
          (Function.update_of_ne hneRW _ _) (hcell _) ⟨[_], rfl⟩
      · intro dst' src' hne'
        have hneW := g.sliceWriter_ne_k17 (dst' := dst) (pid := pid) hne'
        exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
          (Function.update_of_ne hneW _ _) rfl
          ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩
      · intro dst' pid'
        by_cases hsame : dst' = dst ∧ pid' = pid
        · obtain ⟨rfl, rfl⟩ := hsame
          have ht0 : 0 < (g.shape dst').ctaTurns pid'.val := (g.shape dst').ctaTurns_pos pid'.isLt
          have hcov0 := (g.shape dst').tile_coverage ((g.shape dst').tile_lt_total pid'.isLt ht0)
          have htid0 : (g.shape dst').tileId pid'.val 0 = pid'.val := by simp [Shape.tileId]
          refine K17Ctrl.waitingAt 0 ((g.shape dst').rankBeg pid'.val) ht0 (by rw [htid0]) (by rw [htid0]; exact (by rw [htid0] at hcov0; exact hcov0.2.2.2.2.1))
            (by simp [s', Function.update_self, t07Launch, hcls, k17Program, if_pos hgd, Next.cursor])
            (by dsimp only [s']; rw [hmem_eq, DistState.view_setView_after_stepStmts (c := ⟨dst'.val, [pid'.val, 2]⟩) rfl s.mem _ hcode_runs]; exact hcut_wr)
            (fun q' h1 h2 => by rw [htid0] at h1; omega)
            (fun t' hlt => by omega)
            (fun t' _ ht' idx rd' wr' hi p hp => by
              by_cases hlt : idx < s.history.length
              · rw [List.getElem?_append_left hlt] at hi
                exact hno t' ht' idx rd' wr' hi p hp
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                cases h : idx - s.history.length <;> simp [h] at hi
                obtain ⟨_, rfl⟩ := hi; rw [hwr] at hp; exact False.elim hp)
        · have hneK : g.k17Agent dst' pid' ≠ g.k17Agent dst pid := by
            intro h; simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
            exact hsame ⟨Fin.ext h.1, Fin.ext h.2.1⟩
          exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
            (by dsimp only [s']; rw [hmem_eq]; exact DistState.sameLocal_setView_ne s.mem hneK _)
            (fun _ _ _ _ _ _ => hcell _)
            ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩
      · intro b hb
        have hneb : b ≠ g.k17Agent dst pid := fun h => by rw [h, hcls] at hb; cases hb
        dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb
    | waitingAt _ _ _ _ _ hp0 _ _ _ _ =>
      rw [hp0] at atPC; cases atPC
    | retired hp0 _ =>
      rw [hp0] at atPC; cases atPC
    | readyAfterWait turn q ht hlo hhi hp0 hwr hpw hpt hno =>
      rw [hp0] at atPC; cases Option.some.inj atPC
      have hgd : g.k17WaitGuard dst pid.val turn q (some (MemCell.of .nat g.value)) (s.mem.view (g.k17Agent dst pid)) :=
        ⟨ht, hhi, rfl, hwr⟩
      by_cases hqLt : q < cfg.rankEnd (cfg.tileId pid.val turn)
      · -- Intermediate wait: `prepare_next_wait` has empty footprint, preserves mem!
        obtain ⟨cut, hprep, hcut_mem, hcut_empty, hcut_wr, _⟩ :=
          cfg.prepare_next_wait (a := g.k17Agent dst pid) rfl rfl (s.mem.view (g.k17Agent dst pid))
            pid.val turn q pid.isLt ht hqLt hwr
        have hprepLoc : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn q) s.mem = some cut := by
          dsimp only [cfg] at hprep
          simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
          exact hprep
        have hres_eq := resumedCursor_eq g dst pid.val turn q
        let sEnt := (s.mem.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
        have hent : ((g.shape dst).resumedCursor pid.val turn q).enter (s.mem.view (g.k17Agent dst pid)) = some sEnt := by
          rw [hres_eq]; unfold Cursor.enter
          simp only [Shape.waitCursor, TileShape.product, List.range_one, List.mapM_cons, List.mapM_nil,
            List.lookup, beq_self_eq_true, sEnt]; rfl
        have harg : ((g.shape dst).k17Args (g.k17Agent dst pid)).agent = g.k17Agent dst pid := rfl
        have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn q) s.mem =
            some (s.mem.setView (g.k17Agent dst pid) sEnt) := by
          have hretSome : ((g.shape dst).resumedCursor pid.val turn q).returned.isNone = Bool.false := by rw [hres_eq]; rfl
          dsimp only [enterDist, Shape.k17Args]
          rw [hretSome]; simp [hent]
        have hvs : (s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid) = sEnt :=
          view_setView_of_enter (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem hent
        have hcode_runs := Cursor.prepare_code_runs hprep hent
        have hmem_eq : mem = (s.mem.setView (g.k17Agent dst pid) sEnt).setView (g.k17Agent dst pid) cut.evaluated.state := by
          subst code
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            bind, Option.bind_some] at success
          rw [Segment.ofStmts_run_view, hvs, hcode_runs] at success
          exact (Option.some.inj success).symm
        have hrd : seg.reads s.mem = ∅ := by
          subst code; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
          have hf := hcut_empty ((s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid))
          ext p; simp [Segment.ofStmts, hf]
        have hwr_s : seg.writes s.mem = ∅ := by
          subst code; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
          have hf := hcut_empty ((s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid))
          ext p; simp [Segment.ofStmts, hf]
        have hcell : ∀ p, mem.cell p = s.mem.cell p := by
          intro p; rw [hmem_eq]
          have hm1 : cut.evaluated.state.mem = ((s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid)).mem := by
            rw [hvs]; exact hcut_mem.trans (cursor_enter_preserves hent).1.symm
          exact (cell_setView_of_same_mem (c := ⟨dst.val, [pid.val, 2]⟩) rfl _ hm1 p).trans
            (cell_setView_of_same_mem (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem (cursor_enter_preserves hent).1 p)
        apply hempty_case hcell hrd hwr_s
        · intro dst' src' rel' hp'
          have hneRW : g.relayWaitAgent src' dst' ≠ g.k17Agent dst pid := by simp [relayWaitAgent, k17Agent]
          exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
            (Function.update_of_ne hneRW _ _) (hcell _) ⟨[_], rfl⟩
        · intro dst' src' hne'
          have hneW := g.sliceWriter_ne_k17 (dst' := dst) (pid := pid) hne'
          exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
            (Function.update_of_ne hneW _ _) rfl
            ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩
        · intro dst' pid'
          by_cases hsame : dst' = dst ∧ pid' = pid
          · obtain ⟨rfl, rfl⟩ := hsame
            refine K17Ctrl.waitingAt turn (q + 1) ht (by dsimp only [cfg] at *; omega) (by dsimp only [cfg] at *; omega)
              (by simp [s', Function.update_self, t07Launch, hcls, k17Program, if_pos hgd, if_pos hqLt, Next.cursor, cfg])
              (by dsimp only [s']; rw [hmem_eq, DistState.view_setView_after_stepStmts (c := ⟨dst'.val, [pid'.val, 2]⟩) rfl _ _ (by rw [hvs]; exact hcode_runs)]; exact hcut_wr)
              (fun q' h1 h2 => g.k17Waited_mono (hpw q' h1 (by omega)))
              (fun t' hlt => let ⟨⟨idx, htd⟩, hm⟩ := hpt t' hlt; ⟨⟨idx, g.k17TurnDoneAt_mono htd⟩, fun i j hi hj => (hcell _).trans (hm i j hi hj)⟩)
              (fun t' hge ht' idx rd' wr' hi p hp => by
                by_cases hlt : idx < s.history.length
                · rw [List.getElem?_append_left hlt] at hi
                  exact hno t' hge ht' idx rd' wr' hi p hp
                · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                  cases h : idx - s.history.length <;> simp [h] at hi
                  obtain ⟨_, rfl⟩ := hi; rw [hwr_s] at hp; exact False.elim hp)
          · have hneK : g.k17Agent dst' pid' ≠ g.k17Agent dst pid := by
              intro h; simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
              exact hsame ⟨Fin.ext h.1, Fin.ext h.2.1⟩
            exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
              (by
                dsimp only [s']; rw [hmem_eq]
                exact sameLocal_trans (DistState.sameLocal_setView_ne s.mem hneK sEnt)
                  (DistState.sameLocal_setView_ne (s.mem.setView _ sEnt) hneK _))
              (fun _ _ _ _ _ _ => hcell _)
              ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩
        · intro b hb
          have hneb : b ≠ g.k17Agent dst pid := fun h => by rw [h, hcls] at hb; cases hb
          dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb
      · -- Final wait of turn `turn`: `prepare_turn_finish` computes the full FP16 GEMM tile!
        have hqEq : q = cfg.rankEnd (cfg.tileId pid.val turn) := by dsimp only [cfg] at *; omega
        subst hqEq
        let t := cfg.tileId pid.val turn
        have htLt : t < g.total := cfg.tile_lt_total pid.isLt ht
        have hcov := cfg.tile_coverage htLt
        obtain ⟨cut, hprep, hent, hfoot_rd, hfoot_wr, hcut_frame, hcut_gemm, hcut_next⟩ :=
          cfg.prepare_turn_finish (a := g.k17Agent dst pid) rfl rfl (s.mem.view (g.k17Agent dst pid))
            pid.val turn pid.isLt ht hwr
        have hprepLoc : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))) s.mem = some cut := by
          dsimp only [cfg] at hprep ⊢
          simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
          exact hprep
        let sEnt := (s.mem.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
        have hres_eq := resumedCursor_eq g dst pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))
        have harg : ((g.shape dst).k17Args (g.k17Agent dst pid)).agent = g.k17Agent dst pid := rfl
        have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))) s.mem =
            some (s.mem.setView (g.k17Agent dst pid) sEnt) := by
          have hretSome : ((g.shape dst).resumedCursor pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))).returned.isNone = Bool.false := by
            rw [hres_eq]; rfl
          dsimp only [enterDist, Shape.k17Args]
          dsimp only [t, cfg] at hretSome hent ⊢
          rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent, Option.bind_some, pure, sEnt]; rfl
        have hvs : (s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid) = sEnt :=
          view_setView_of_enter (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem hent
        have hcode_runs : stepStmts cut.evaluated.code sEnt = some cut.evaluated.state :=
          Cursor.prepare_code_runs hprep hent
        have hmem_eq : mem = (s.mem.setView (g.k17Agent dst pid) sEnt).setView (g.k17Agent dst pid) cut.evaluated.state := by
          subst code
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            bind, Option.bind_some] at success
          rw [Segment.ofStmts_run_view, hvs, hcode_runs] at success
          exact (Option.some.inj success).symm
        have hseg_rd : ∀ p ∈ seg.reads s.mem, p.space = .global dst.val ∧ (p.region, p.offset) ∈ cfg.tileReadSet t := by
          intro p hp
          subst code
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            Segment.ofStmts, hvs] at hp
          obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
          have htr := hfoot_rd hmem
          have hplain : reg.name.toList.head? ≠ some '@' := by
            rcases htr with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
          rw [viewName_address_plain (g.k17Agent dst pid) reg off hplain]
          exact ⟨rfl, htr⟩
        have hseg_wr : ∀ p ∈ seg.writes s.mem, p.space = .global dst.val ∧ (p.region, p.offset) ∈ cfg.tileWriteSet t := by
          intro p hp
          subst code
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            Segment.ofStmts, hvs] at hp
          obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
          have htw := hfoot_wr hmem
          have hregC : reg = "C" := htw.1
          have hplain : reg.name.toList.head? ≠ some '@' := by
            rw [hregC]; decide
          rw [viewName_address_plain (g.k17Agent dst pid) reg off hplain]
          exact ⟨rfl, htw⟩
        have hcell_frame : ∀ p : Addr, (p.space ≠ .global dst.val ∨ (p.region, p.offset) ∉ cfg.tileWriteSet t) →
            mem.cell p = s.mem.cell p := by
          intro p hout
          have hnotWr : p ∉ (Segment.ofStmts (g.k17Agent dst pid) cut.evaluated.code).writes (s.mem.setView (g.k17Agent dst pid) sEnt) := by
            intro hin
            have hin' : p ∈ seg.writes s.mem := by
              subst code; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
              exact hin
            have ⟨h1, h2⟩ := hseg_wr p hin'
            exact hout.elim (fun h => h h1) (fun h => h h2)
          have hrunStmts : (Segment.ofStmts (g.k17Agent dst pid) cut.evaluated.code).run (s.mem.setView (g.k17Agent dst pid) sEnt) = some mem := by
            rw [Segment.ofStmts_run_view, hvs, hcode_runs, hmem_eq]; rfl
          exact ((Segment.ofStmts_footprintSound_of_cta (c := ⟨dst.val, [pid.val, 2]⟩) rfl cut.evaluated.code).frame _ _ hrunStmts p hnotWr).trans
            (cell_setView_of_same_mem (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem (cursor_enter_preserves hent).1 p)
        have hcell_neC : ∀ p : Addr, p.region ≠ "C" → mem.cell p = s.mem.cell p := by
          intro p hne
          exact hcell_frame p (Or.inr fun hm => hne hm.1)
        have htb : cfg.TileBacked t (s.mem.view (g.k17Agent dst pid))
            (fun r k => aIn (r / g.rows) (r % g.rows) k) (bIn dst.val) := by
          apply g.tileBacked_of_published inv dst pid turn ht
          intro q' hq1 hq2
          have hqLt' : q' < g.w := lt_of_le_of_lt hq2 hcov.2.2.2.2.2.1
          exact ⟨hqLt', g.k17Waited_implies_published inv (hpw q' hq1 hq2)⟩
        have hcell_gemm : ∀ (i : Fin g.bm) (j : Fin g.bn),
            cfg.offM t + i.val < g.M → cfg.offN t + j.val < g.N →
            mem.cell (g.cCell dst.val (cfg.offM t + i.val) (cfg.offN t + j.val)) =
              g.expectedC aIn bIn dst.val (cfg.offM t + i.val) (cfg.offN t + j.val) := by
          intro i j hi hj
          rw [hmem_eq, cCell, cell_setView_plain (c := ⟨dst.val, [pid.val, 2]⟩) rfl (r := dst.val) rfl _ _ "C" _ (by decide)]
          exact hcut_gemm (fun r k => aIn (r / g.rows) (r % g.rows) k) (bIn dst.val) htb i j hi hj
        have hturn_done_now : g.K17TurnDoneAt dst pid turn s'.history s.history.length := by
          refine ⟨seg.reads s.mem, seg.writes s.mem, ?_, hseg_rd, hseg_wr, ?_⟩
          · simp [s']
          · intro q' hq1 hq2
            obtain ⟨iw, hiw⟩ := hpw q' hq1 hq2
            exact ⟨iw, getElem?_append_lt hiw, getElem?_append_left_of_some hiw⟩
        refine ⟨fun r row hr k hk => (hcell_neC _ (by simp [aCell])).trans (inv.localA r row hr k hk),
          fun r col hc k hk => (hcell_neC _ (by simp [bCell])).trans (inv.localB r col hc k hk),
          fun r => (hcell_neC _ (by simp [readyCell])).trans (inv.readySelf r),
          fun dst' src' hne' => ⟨fun hd => by
              have hd0 := (hdeliv_iff dst' src').mp hd
              have hm := (inv.sliceMem dst' src' hne').1 hd0
              exact ⟨(hcell_neC _ (by simp [readyCell])).trans hm.1, fun row hr k hk => (hcell_neC _ (by simp [aCell])).trans (hm.2 row hr k hk)⟩,
            fun hnd => (hcell_neC _ (by simp [readyCell])).trans ((inv.sliceMem dst' src' hne').2 (fun hd => hnd ((hdeliv_iff dst' src').mpr hd)))⟩,
          fun o ho => by
            obtain ⟨dst', src', hne', h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho
            exact ⟨dst', src', hne', h1, h2, h3,
              by dsimp only [s']; rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt h4,
              getElem?_append_left_of_some h5, fun hd => h6 ((hdeliv_iff dst' src').mp hd)⟩,
          inv.pendingNodup,
          fun i x hi => by
            by_cases hlt : i < s.history.length
            · rw [List.getElem?_append_left hlt] at hi
              exact g.histKind_mono (inv.histSpec i x hi)
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
              have h0 : i - s.history.length = 0 := by
                cases h : i - s.history.length with | zero => rfl | succ _ => simp [h] at hi
              have hieq : i = s.history.length := by omega
              simp [h0] at hi; subst hi; subst hieq
              exact .k17Gemm dst pid turn (seg.reads s.mem) (seg.writes s.mem) ht hseg_rd hseg_wr
                (fun q' hq1 hq2 => let ⟨iw, hiw⟩ := hpw q' hq1 hq2; ⟨iw, getElem?_append_lt hiw, getElem?_append_left_of_some hiw⟩),
          fun dst' src' i j h1 h2 => inv.delivUnique dst' src' i j ((hdelivAt_iff dst' src' i).mp h1) ((hdelivAt_iff dst' src' j).mp h2),
          ?_, -- k17WriteUnique
          fun tr => by rw [htr_eq]; exact inv.pendingCount tr,
          fun dst' src' rel' hp' => by
            have hneRW : g.relayWaitAgent src' dst' ≠ g.k17Agent dst pid := by simp [relayWaitAgent, k17Agent]
            exact g.relayWaitCtrl_frame (inv.relayWaitCtrl dst' src' rel' hp')
              (Function.update_of_ne hneRW _ _) (hcell_neC _ (by simp [relayMarkWord])) ⟨[_], rfl⟩,
          fun dst' src' hne' => by
            have hneW := g.sliceWriter_ne_k17 (dst' := dst) (pid := pid) hne'
            exact g.writerCtrl_frame (inv.writerCtrl dst' src' hne')
              (Function.update_of_ne hneW _ _) rfl
              ⟨[_], rfl, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
          ?_, -- k17Ctrl
          fun b hb => by
            have hneb : b ≠ g.k17Agent dst pid := fun h => by rw [h, hcls] at hb; cases hb
            dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb⟩
        · -- `k17WriteUnique`
          intro dst' pid₁ pid₂ t₁ t₂ i₁ i₂ rd₁ wr₁ rd₂ wr₂ p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2
          have hno_old : ∀ (idx : Nat) (rd0 wr0 : Set Addr) (pid0 : Fin g.activeCtas) (t0 : Nat),
              idx < s.history.length →
              s.history[idx]? = some (Occurrence.segment (g.k17Agent dst' pid0) rd0 wr0) →
              p ∈ wr0 →
              (∀ q0 ∈ wr0, q0.space = .global dst'.val ∧ (q0.region, q0.offset) ∈ (g.shape dst').tileWriteSet ((g.shape dst').tileId pid0.val t0)) →
              t0 < (g.shape dst').ctaTurns pid0.val →
              dst' = dst → p ∈ seg.writes s.mem → False := by
            intro idx rd0 wr0 pid0 t0 _ hidx hp0' hw0 ht0 hdeq hps
            subst hdeq
            have hp_in_t := (hseg_wr p hps).2
            have hp_in_t0 := (hw0 p hp0').2
            have hteq : (g.shape dst').tileId pid0.val t0 = (g.shape dst').tileId pid.val turn := by
              by_contra hne
              exact g.tileWriteSet_disjoint dst' ((g.shape dst').tile_lt_total pid0.isLt ht0) htLt hne hp_in_t0 hp_in_t
            obtain ⟨rfl, rfl⟩ := g.tileId_inj hteq
            exact hno t0 (le_refl _) ht0 idx rd0 wr0 hidx p hp0' hp_in_t0
          by_cases hlt1 : i₁ < s.history.length <;> by_cases hlt2 : i₂ < s.history.length
          · rw [List.getElem?_append_left hlt1] at h1
            rw [List.getElem?_append_left hlt2] at h2
            exact inv.k17WriteUnique dst' pid₁ pid₂ t₁ t₂ i₁ i₂ rd₁ wr₁ rd₂ wr₂ p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2
          · rw [List.getElem?_append_left hlt1] at h1
            rw [List.getElem?_append_right (Nat.le_of_not_lt hlt2)] at h2
            cases h : i₂ - s.history.length <;> simp [h] at h2
            obtain ⟨haeq, _, rfl⟩ := h2
            have hdeq : dst' = dst := by
              simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq] at haeq; exact Fin.ext haeq.1.symm
            exact False.elim (hno_old i₁ rd₁ wr₁ pid₁ t₁ hlt1 h1 hp1 hw1 ht1 hdeq hp2)
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt1)] at h1
            rw [List.getElem?_append_left hlt2] at h2
            cases h : i₁ - s.history.length <;> simp [h] at h1
            obtain ⟨haeq, _, rfl⟩ := h1
            have hdeq : dst' = dst := by
              simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq] at haeq; exact Fin.ext haeq.1.symm
            exact False.elim (hno_old i₂ rd₂ wr₂ pid₂ t₂ hlt2 h2 hp2 hw2 ht2 hdeq hp1)
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt1)] at h1
            rw [List.getElem?_append_right (Nat.le_of_not_lt hlt2)] at h2
            have h01 : i₁ - s.history.length = 0 := by cases h : i₁ - s.history.length with | zero => rfl | succ _ => simp [h] at h1
            have h02 : i₂ - s.history.length = 0 := by cases h : i₂ - s.history.length with | zero => rfl | succ _ => simp [h] at h2
            omega
        · -- `k17Ctrl`
          intro dst' pid'
          by_cases hsame : dst = dst' ∧ pid = pid'
          · obtain ⟨rfl, rfl⟩ := hsame
            have hprior_new : ∀ t' < turn + 1, (∃ i, g.K17TurnDoneAt dst pid t' s'.history i) ∧
                ∀ (i : Fin g.bm) (j : Fin g.bn),
                  cfg.offM (cfg.tileId pid.val t') + i.val < g.M →
                  cfg.offN (cfg.tileId pid.val t') + j.val < g.N →
                  mem.cell (g.cCell dst.val (cfg.offM (cfg.tileId pid.val t') + i.val) (cfg.offN (cfg.tileId pid.val t') + j.val)) =
                    g.expectedC aIn bIn dst.val (cfg.offM (cfg.tileId pid.val t') + i.val) (cfg.offN (cfg.tileId pid.val t') + j.val) := by
              intro t' ht'
              by_cases heq : t' = turn
              · subst heq; exact ⟨⟨s.history.length, hturn_done_now⟩, hcell_gemm⟩
              · have hlt' : t' < turn := by omega
                obtain ⟨⟨idx, htd⟩, hcm⟩ := hpt t' hlt'
                refine ⟨⟨idx, g.k17TurnDoneAt_mono htd⟩, fun i j hi hj => ?_⟩
                have hnotW : (("C" : RegionName), (cfg.offM (cfg.tileId pid.val t') + i.val) * g.N + (cfg.offN (cfg.tileId pid.val t') + j.val)) ∉ cfg.tileWriteSet t := by
                  intro hin
                  have hin' : (("C" : RegionName), (cfg.offM (cfg.tileId pid.val t') + i.val) * g.N + (cfg.offN (cfg.tileId pid.val t') + j.val)) ∈ cfg.tileWriteSet (cfg.tileId pid.val t') :=
                    ⟨rfl, cfg.offM (cfg.tileId pid.val t') + i.val, cfg.offN (cfg.tileId pid.val t') + j.val, rfl,
                      Nat.le_add_right .., Nat.add_lt_add_left i.isLt _, hi, Nat.le_add_right .., Nat.add_lt_add_left j.isLt _, hj⟩
                  have hne_t : cfg.tileId pid.val t' ≠ t := fun h => heq (g.tileId_inj h).2
                  exact g.tileWriteSet_disjoint dst (cfg.tile_lt_total pid.isLt (lt_trans hlt' ht)) htLt hne_t hin' hin
                exact (hcell_frame _ (Or.inr hnotW)).trans (hcm i j hi hj)
            by_cases hnext : turn + 1 < cfg.ctaTurns pid.val
            · rw [dif_pos hnext] at hcut_next
              have hcovN := cfg.tile_coverage (cfg.tile_lt_total pid.isLt hnext)
              refine K17Ctrl.waitingAt (turn + 1) (cfg.rankBeg (cfg.tileId pid.val (turn + 1))) hnext
                (le_refl _) hcovN.2.2.2.2.1
                (by dsimp only [cfg] at hgd hnext ⊢
                    simp [Function.update_self, t07Launch, hcls, k17Program, hgd, hnext, Next.cursor])
                (by rw [hmem_eq, DistState.view_setView_after_stepStmts (c := ⟨dst.val, [pid.val, 2]⟩) rfl _ _ (by rw [hvs]; exact hcode_runs)]; exact hcut_next.1)
                (fun q' h1 h2 => by dsimp only [cfg] at h1 h2; omega)
                hprior_new
                (fun t' hge ht' idx rd' wr' hi p hp => by
                  by_cases hlt : idx < s.history.length
                  · rw [List.getElem?_append_left hlt] at hi
                    exact hno t' (by omega) ht' idx rd' wr' hi p hp
                  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                    cases h : idx - s.history.length <;> simp [h] at hi
                    obtain ⟨_, rfl⟩ := hi
                    intro hin
                    have hne_t : cfg.tileId pid.val t' ≠ t := fun heq => by have := (g.tileId_inj heq).2; omega
                    exact g.tileWriteSet_disjoint dst (cfg.tile_lt_total pid.isLt ht') htLt hne_t hin (hseg_wr p hp).2)
            · have heqTurns : turn + 1 = cfg.ctaTurns pid.val := by dsimp only [cfg] at hnext ⊢; omega
              have hnext' : ¬ turn + 1 < (g.shape dst).ctaTurns pid.val := hnext
              refine K17Ctrl.retired
                (by dsimp only [cfg]
                    simp [Function.update_self, t07Launch, hcls, k17Program, hnext', Next.cursor])
                (fun t' ht' => hprior_new t' (by omega))
          · have hneK : g.k17Agent dst' pid' ≠ g.k17Agent dst pid := by
              intro h; simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
              exact hsame ⟨Fin.ext h.1.symm, Fin.ext h.2.1.symm⟩
            apply g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
              (by
                dsimp only [s']; rw [hmem_eq]
                exact sameLocal_trans (DistState.sameLocal_setView_ne s.mem hneK sEnt)
                  (DistState.sameLocal_setView_ne (s.mem.setView _ sEnt) hneK _))
            · intro t' i j ht' hi hj
              apply hcell_frame
              by_cases hdEq : dst' = dst
              · subst hdEq; right; intro hin
                have hin' : (("C" : RegionName), ((g.shape dst').offM ((g.shape dst').tileId pid'.val t') + i.val) * g.N +
                    ((g.shape dst').offN ((g.shape dst').tileId pid'.val t') + j.val)) ∈ cfg.tileWriteSet (cfg.tileId pid'.val t') :=
                  ⟨rfl, cfg.offM (cfg.tileId pid'.val t') + i.val, cfg.offN (cfg.tileId pid'.val t') + j.val, rfl,
                    Nat.le_add_right .., Nat.add_lt_add_left i.isLt _, hi, Nat.le_add_right .., Nat.add_lt_add_left j.isLt _, hj⟩
                have hne_t : cfg.tileId pid'.val t' ≠ t := fun h => hsame ⟨rfl, (g.tileId_inj h).1.symm⟩
                exact g.tileWriteSet_disjoint dst' (cfg.tile_lt_total pid'.isLt ht') htLt hne_t hin' hin
              · left; intro h; exact hdEq (Fin.ext (Space.global.inj h))
            · exact ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; exact hneK (Occurrence.segment.inj heq).1.symm⟩

/-- Helper: `step.fire` preserves `Inv`. -/
private theorem step_fire_inv (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s : Config T07PC} (inv : Inv g aIn bIn s) {a : Agent} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → T07PC} {fin : Machine} {vals : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k)) (owned : ∀ x ∈ h :: t, x.actor.within a)
    (fg : FireGroup (g.t07Launch w) a s.toMachine (h :: t) fin vals) :
    Inv g aIn bIn { fin with pc := Function.update s.pc a (some (.ready (k vals))) } := by
  -- Helper: extract single-element `FireGroup` when `t = []`
  have hsingle : ∀ (h_eq : t = []), ∃ (m' : DistState) (pend' : List Outstanding) (v : Option MemCell),
      Fire (g.t07Launch w) s.toMachine h m' pend' v ∧
      fin = ⟨m', s.history ++ [.issued a h], pend'⟩ ∧
      vals = [v] := by
    intro ht; subst ht
    cases fg with
    | cons _ _ _ f0 fg1 =>
      cases fg1
      exact ⟨_, _, _, f0, rfl, rfl⟩
  -- Helper for preserving `k17WriteUnique` and `delivUnique` when appending an `.issued` occurrence
  have hdeliv_issued : ∀ (h0 : Emission) (dst src : Fin g.w) (i : Nat),
      g.DeliveredAt dst src (s.history ++ [.issued a h0]) i ↔ g.DeliveredAt dst src s.history i := by
    intro h0 dst src i
    constructor
    · rintro ⟨initIdx, hi⟩
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi; exact ⟨initIdx, hi⟩
      · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
        cases h' : i - s.history.length <;> simp [h'] at hi
    · exact g.deliveredAt_mono
  have hsdeliv_issued : ∀ (h0 : Emission) (dst src : Fin g.w),
      g.SliceDelivered dst src (s.history ++ [.issued a h0]) ↔ g.SliceDelivered dst src s.history := by
    intro h0 dst src
    exact ⟨fun ⟨i, hi⟩ => ⟨i, (hdeliv_issued h0 dst src i).mp hi⟩, g.sliceDelivered_mono⟩
  -- Helper for initiating a slice transfer `(dst, src)` by `a = g.sliceWriter dst src`
  have hinit_case : ∀ (dst src : Fin g.w) (hne : src ≠ dst)
      (ha : a = g.sliceWriter dst src) (ht_nil : t = [])
      (hh_eq : h = ⟨g.sliceWriter dst src, .initiate (g.sliceTransfer dst src), .noValue⟩)
      (hdonePC : match RelayOrder.writerPath g.n g.l g.posL dst src with
        | .directK18 => k [none] = .k18Done
        | .directIntra => k [none] = .intraDone
        | .relayed _ => k [none] = .relayPutDone
        | .localBootstrap => True)
      (hsnap : ∀ off < g.sliceSize,
        s.mem.cell ((g.sliceTransfer dst src).src[off]?.getD ⟨.global 0, "A", 0⟩) =
          MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))
      (hnop : ∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer dst src)
      (hnod : ¬ g.SliceDelivered dst src s.history)
      (hrelW : ∀ relay, RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay →
        ∃ irw irm irs, irw < irm ∧ irm < irs ∧ irs < s.history.length ∧
          s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
            ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
          s.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
            ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩) ∧
          s.history[irs]? = some (Occurrence.issued (g.relayPutAgent src dst)
            ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩)),
      Inv g aIn bIn { fin with pc := Function.update s.pc a (some (.ready (k vals))) } := by
    intro dst src hne ha ht_nil hh_eq hdonePC hsnap hnop hnod hrelW
    subst ha
    obtain ⟨m', pend', v, f0, hfin, hvals⟩ := hsingle ht_nil
    rw [hh_eq] at f0
    cases f0 with
    | initiate _ _ hnbi =>
      -- `m' = s.mem`, `v = none`, `pend' = [⟨g.sliceWriter dst src, g.sliceTransfer dst src, s.history.length, some ...⟩]`
      have hnbiF : (g.sliceTransfer dst src).nbi = Bool.false := g.sliceTransfer_nbi dst src
      have hmap : (g.sliceTransfer dst src).src.map s.mem.cell = g.slicePayload aIn src.val := by
        have hlen : (g.sliceTransfer dst src).src.length = g.sliceSize := by
          unfold sliceTransfer; split <;> simp [copyTransfer, sliceCells]
        apply List.ext_getElem
        · simp [slicePayload, hlen]
        · intro idx hi1 hi2
          have hi1' : idx < (g.sliceTransfer dst src).src.length := by simpa using hi1
          simp only [List.getElem_map, slicePayload, List.getElem_range]
          have hget : (g.sliceTransfer dst src).src[idx]? = some (g.sliceTransfer dst src).src[idx] :=
            List.getElem?_eq_getElem hi1'
          have hs := hsnap idx (by rw [← hlen]; exact hi1')
          rw [hget] at hs; exact hs
      let oNew : Outstanding :=
        ⟨g.sliceWriter dst src, g.sliceTransfer dst src, s.history.length,
          if (g.sliceTransfer dst src).nbi then none else some ((g.sliceTransfer dst src).src.map s.mem.cell)⟩
      have hoNew_vals : oNew.values = some (g.slicePayload aIn src.val) := by
        simp [oNew, hnbiF, hmap]
      let s' : Config T07PC := { fin with pc := Function.update s.pc (g.sliceWriter dst src) (some (.ready (k vals))) }
      have hs'_mem : s'.mem = s.mem := by dsimp only [s']; rw [hfin]
      have hs'_hist : s'.history = s.history ++ [.issued (g.sliceWriter dst src) ⟨g.sliceWriter dst src, .initiate (g.sliceTransfer dst src), .noValue⟩] := by
        dsimp only [s']; rw [hfin, hh_eq]
      have hs'_pend : s'.pending = oNew :: s.pending := by dsimp only [s']; rw [hfin]
      have htr_eq : s'.trace = s.trace ++ [(g.sliceWriter dst src, .initiate (g.sliceTransfer dst src))] := by
        simp [Machine.trace, hs'_hist, List.filterMap_append, Occurrence.event?]
      refine ⟨fun r row hr k hk => by rw [hs'_mem]; exact inv.localA r row hr k hk,
        fun r col hc k hk => by rw [hs'_mem]; exact inv.localB r col hc k hk,
        fun r => by rw [hs'_mem]; exact inv.readySelf r,
        fun d' s0 hne0 => by
          rw [hs'_mem, hs'_hist, hsdeliv_issued]; exact inv.sliceMem d' s0 hne0,
        fun o ho => by
          rw [hs'_pend] at ho
          rcases List.mem_cons.mp ho with rfl | ho'
          · exact ⟨dst, src, hne, rfl, rfl, hoNew_vals,
              by rw [hs'_hist]; simp [oNew],
              by rw [hs'_hist, List.getElem?_append_right (Nat.le_refl _)]; simp [oNew],
              by rw [hs'_hist, hsdeliv_issued]; exact hnod⟩
          · obtain ⟨d0, s0, hne0, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho'
            exact ⟨d0, s0, hne0, h1, h2, h3, by rw [hs'_hist]; simp; omega,
              by rw [hs'_hist]; exact getElem?_append_left_of_some h5,
              by rw [hs'_hist, hsdeliv_issued]; exact h6⟩,
        by rw [hs'_pend]; simp only [List.map_cons, List.nodup_cons, List.mem_map]
           exact ⟨fun ⟨o, ho, heq⟩ => hnop o ho heq, inv.pendingNodup⟩,
        fun i x hi => by
          rw [hs'_hist] at hi
          by_cases hlt : i < s.history.length
          · rw [List.getElem?_append_left hlt] at hi
            rw [hs'_hist]; exact g.histKind_mono (inv.histSpec i x hi)
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
            have h0 : i - s.history.length = 0 := by
              cases h' : i - s.history.length with | zero => rfl | succ _ => simp [h'] at hi
            have hieq : i = s.history.length := by omega
            simp [h0] at hi; subst hi; subst hieq
            rw [hs'_hist]
            exact .initSlice dst src hne fun relay hp =>
              let ⟨irw, irm, irs, h1, h2, h3, hirw, hirm, hirs⟩ := hrelW relay hp
              ⟨irw, irm, irs, h1, h2, h3, getElem?_append_left_of_some hirw, getElem?_append_left_of_some hirm, getElem?_append_left_of_some hirs⟩,
        fun d0 s0 i j h1 h2 => by
          rw [hs'_hist] at h1 h2
          exact inv.delivUnique d0 s0 i j ((hdeliv_issued _ d0 s0 i).mp h1) ((hdeliv_issued _ d0 s0 j).mp h2),
        fun d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
          rw [hs'_hist] at h1 h2
          have hlt1 : i1 < s.history.length := by
            by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
            cases h' : i1 - s.history.length <;> simp [h'] at h1
          have hlt2 : i2 < s.history.length := by
            by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
            cases h' : i2 - s.history.length <;> simp [h'] at h2
          rw [List.getElem?_append_left hlt1] at h1
          rw [List.getElem?_append_left hlt2] at h2
          exact inv.k17WriteUnique d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
        fun tr => by
          rw [htr_eq, hs'_pend]
          have hprev := inv.pendingCount tr
          by_cases hsame : g.sliceTransfer dst src = tr
          · subst hsame
            simp [oNew, List.countP_append] at hprev ⊢
            omega
          · simp [oNew, List.countP_append, hsame] at hprev ⊢
            exact hprev,
        fun d0 s0 rel0 hp0 => by
          have hneRW : g.relayWaitAgent s0 d0 ≠ g.sliceWriter dst src := (g.sliceWriter_ne_relayWait hne).symm
          exact g.relayWaitCtrl_frame (inv.relayWaitCtrl d0 s0 rel0 hp0)
            (Function.update_of_ne hneRW _ _) (by rw [hs'_mem]) ⟨[_], hs'_hist⟩,
        fun d0 s0 hne0 => by
          by_cases hsame : d0 = dst ∧ s0 = src
          · obtain ⟨rfl, rfl⟩ := hsame
            refine WriterCtrl.afterInit ?_ ?_
            · revert hdonePC; cases hp : RelayOrder.writerPath g.n g.l g.posL d0 s0 with
              | localBootstrap => intro _; trivial
              | directIntra | directK18 | relayed _ => intro hdonePC; simp [Function.update_self, hvals, hdonePC]
            · left
              exact ⟨⟨oNew, by rw [hs'_pend]; exact List.mem_cons_self .., rfl, rfl⟩,
                by rw [hs'_hist, hsdeliv_issued]; exact hnod⟩
          · have hneW : g.sliceWriter d0 s0 ≠ g.sliceWriter dst src := fun heq => hsame (g.sliceWriter_inj hne0 hne heq)
            have hneT : g.sliceTransfer dst src ≠ g.sliceTransfer d0 s0 := fun heq =>
              hsame (let ⟨hd, hs⟩ := g.sliceTransfer_inj heq; ⟨hd.symm, hs.symm⟩)
            have hwc0 := inv.writerCtrl d0 s0 hne0
            have hpc_eq : s'.pc (g.sliceWriter d0 s0) = s.pc (g.sliceWriter d0 s0) := Function.update_of_ne hneW _ _
            have hnop_cons : ∀ (h0 : ∀ o ∈ s.pending, o.transfer ≠ g.sliceTransfer d0 s0),
                ∀ o ∈ s'.pending, o.transfer ≠ g.sliceTransfer d0 s0 := by
              intro h0 o ho
              rw [hs'_pend] at ho
              rcases List.mem_cons.mp ho with rfl | ho'
              · exact hneT
              · exact h0 o ho'
            cases hwc0 with
            | k18Before i hp hw hpc hnop0 hnod0 =>
              rw [hw] at hpc_eq
              exact .k18Before i hp hw (hpc.imp hpc_eq.trans hpc_eq.trans) (hnop_cons hnop0) (by rw [hs'_hist, hsdeliv_issued]; exact hnod0)
            | intraBefore hp hpc hnop0 hnod0 =>
              have hw : g.sliceWriter d0 s0 = g.intraAgent s0 d0 := by
                unfold sliceWriter; split <;> rename_i h' <;> rw [hp] at h' <;> first | rfl | cases h'
              rw [hw] at hpc_eq
              exact .intraBefore hp (hpc.imp hpc_eq.trans hpc_eq.trans) (hnop_cons hnop0) (by rw [hs'_hist, hsdeliv_issued]; exact hnod0)
            | relayBeforePutWait rel hp hpc hnop0 hnod0 =>
              have hw : g.sliceWriter d0 s0 = g.relayPutAgent s0 d0 := by
                unfold sliceWriter; split <;> rename_i h' <;> rw [hp] at h' <;> first | rfl | cases h'
              rw [hw] at hpc_eq
              exact .relayBeforePutWait rel hp (hpc.imp hpc_eq.trans hpc_eq.trans) (hnop_cons hnop0) (by rw [hs'_hist, hsdeliv_issued]; exact hnod0)
            | relayBeforePut rel hp hpc hprev hrel hnop0 hnod0 =>
              have hw : g.sliceWriter d0 s0 = g.relayPutAgent s0 d0 := by
                unfold sliceWriter; split <;> rename_i h' <;> rw [hp] at h' <;> first | rfl | cases h'
              rw [hw] at hpc_eq
              obtain ⟨irw, irm, irs, h1, h2, h3, hirw, hirm, hirs⟩ := hprev
              exact .relayBeforePut rel hp (hpc.imp hpc_eq.trans hpc_eq.trans)
                ⟨irw, irm, irs, h1, h2, by rw [hs'_hist, List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt h3,
                  by rw [hs'_hist]; exact getElem?_append_left_of_some hirw,
                  by rw [hs'_hist]; exact getElem?_append_left_of_some hirm,
                  by rw [hs'_hist]; exact getElem?_append_left_of_some hirs⟩
                (by rw [hs'_hist]; exact g.sliceDelivered_mono hrel)
                (hnop_cons hnop0) (by rw [hs'_hist, hsdeliv_issued]; exact hnod0)
            | afterInit hvp hst =>
              dsimp only [s'] at hpc_eq
              refine .afterInit (by revert hvp; cases hp : RelayOrder.writerPath g.n g.l g.posL d0 s0 <;> simp [hpc_eq]) ?_
              rcases hst with ⟨⟨o, ho, h1, h2⟩, hnod0⟩ | ⟨hnop0, hdel0⟩
              · exact Or.inl ⟨⟨o, by rw [hs'_pend]; exact List.mem_cons_of_mem _ ho, h1, h2⟩,
                  by rw [hs'_hist, hsdeliv_issued]; exact hnod0⟩
              · exact Or.inr ⟨hnop_cons hnop0, by rw [hs'_hist]; exact g.sliceDelivered_mono hdel0⟩,
        fun dst' pid' => by
          have hneK : g.k17Agent dst' pid' ≠ g.sliceWriter dst src := (g.sliceWriter_ne_k17 hne).symm
          exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
            (by rw [hs'_mem]; unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => by rw [hs'_mem])
            ⟨[_], hs'_hist, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
        fun b hb => by
          have hneb : b ≠ g.sliceWriter dst src := by
            intro heq; subst heq; rw [inv.idlePC _ hb] at atPC; cases atPC
          dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb⟩
  cases hcls : g.classifyAgent a with
  | idle => rw [inv.idlePC a hcls] at atPC; cases atPC
  | k18 src i =>
    have ha : a = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
    let dst := g.k18Dst src i
    have hne : src ≠ dst := by
      have hav := Routing.avoids_home_node g.posL src i
      intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
    have hpath := g.k18Dst_path src i
    have hw_eq := g.sliceWriter_k18 src i
    have hwc := inv.writerCtrl dst src hne
    cases hwc with
    | k18Before i' hp' hw' hpc' hnop' hnod' =>
      have hi_eq : i' = i := by
        have := hw'.symm.trans hw_eq
        simp only [k18Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at this
        exact Fin.ext this.2.1
      subst hi_eq
      rcases hpc' with hst | hwt
      · rw [ha, hst] at atPC; cases atPC
      · rw [ha, hwt] at atPC
        cases Option.some.inj atPC
        apply hinit_case dst src hne (ha.trans hw_eq.symm) rfl (by rw [hw_eq]) (by rw [hpath]) _ hnop' hnod'
          (fun _ hp => by rw [hpath] at hp; cases hp)
        intro off hoff
        have hsrc_eq : (g.sliceTransfer dst src).src = g.sliceCells src.val src.val := by
          unfold sliceTransfer; rw [hpath]; rfl
        rw [hsrc_eq]
        simp only [sliceCells, List.getElem?_map, List.getElem?_range hoff, Option.map_some, Option.getD_some]
        have hrow_lt : off / g.K < g.rows := (Nat.div_lt_iff_lt_mul g.posK).mpr hoff
        have hcol_lt : off % g.K < g.K := Nat.mod_lt _ g.posK
        have haddr : (⟨.global src.val, "A", src.val * g.sliceSize + off⟩ : Addr) =
            g.aCell src.val (src.val * g.rows + off / g.K) (off % g.K) := by
          unfold aCell sliceSize; congr 1
          have hdiv := Nat.div_add_mod off g.K
          rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (off / g.K) g.K]; omega
        rw [haddr]; exact inv.localA src (off / g.K) hrow_lt (off % g.K) hcol_lt
    | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
    | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
    | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
    | afterInit hvp _ =>
      rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
      · rw [ha, h1] at atPC; cases atPC
      · rw [ha, h2] at atPC; cases atPC
  | intra src dst hnode hne =>
    have ha : a = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra := by
      simp [RelayOrder.writerPath, hnode]; exact hne
    have hw_eq := g.sliceWriter_directIntra hnode hne
    have hwc := inv.writerCtrl dst src hne
    cases hwc with
    | intraBefore hp' hpc' hnop' hnod' =>
      rcases hpc' with hst | hwt
      · rw [ha, hst] at atPC; cases atPC
      · rw [ha, hwt] at atPC; cases Option.some.inj atPC
        apply hinit_case dst src hne (ha.trans hw_eq.symm) rfl (by rw [hw_eq]) (by rw [hpath]) _ hnop' hnod'
          (fun _ hp => by rw [hpath] at hp; cases hp)
        intro off hoff
        have hsrc_eq : (g.sliceTransfer dst src).src = g.sliceCells src.val src.val := by
          unfold sliceTransfer; rw [hpath]; rfl
        rw [hsrc_eq]
        simp only [sliceCells, List.getElem?_map, List.getElem?_range hoff, Option.map_some, Option.getD_some]
        have hrow_lt : off / g.K < g.rows := (Nat.div_lt_iff_lt_mul g.posK).mpr hoff
        have hcol_lt : off % g.K < g.K := Nat.mod_lt _ g.posK
        have haddr : (⟨.global src.val, "A", src.val * g.sliceSize + off⟩ : Addr) =
            g.aCell src.val (src.val * g.rows + off / g.K) (off % g.K) := by
          unfold aCell sliceSize; congr 1
          have hdiv := Nat.div_add_mod off g.K
          rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (off / g.K) g.K]; omega
        rw [haddr]; exact inv.localA src (off / g.K) hrow_lt (off % g.K) hcol_lt
    | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
    | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
    | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
    | afterInit hvp _ =>
      rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
      · rw [ha, h1] at atPC; cases atPC
      · rw [ha, h2] at atPC; cases atPC
  | relayWait src dst hnode hloc =>
    have ha : a = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
    have hne : src ≠ dst := fun h => hnode (by rw [h])
    let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
      simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
    have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
    rw [hpath] at hspec
    have hrel_ne_src : src ≠ relay := Ne.symm hspec.2.2.2.2.2.1
    cases inv.relayWaitCtrl dst src relay hpath with
    | beforeWait hpc' hm0 =>
      rcases hpc' with hst | hwt
      · rw [ha, hst] at atPC; cases atPC
      · rw [ha, hwt] at atPC; cases Option.some.inj atPC
        obtain ⟨m', pend', v, f0, hfin, hvals⟩ := hsingle rfl
        cases f0 with
        | wait _ _ _ _ _ old hread hholds =>
          have hval_eq : old = g.value := hholds
          subst hval_eq
          have hrel_deliv : g.SliceDelivered relay src s.history := by
            by_contra hnd
            have hzero := (inv.sliceMem relay src hrel_ne_src).2 hnd
            change (s.mem.cell (g.readyCell relay.val src.val)).readAs .nat = some g.value at hread
            rw [hzero] at hread
            have : (0 : Nat) = g.value := Option.some.inj hread
            have := g.valPos; omega
          obtain ⟨idel, hidel⟩ := hrel_deliv
          have hidel_lt : idel < s.history.length := by
            obtain ⟨_, hi⟩ := hidel; exact getElem?_append_lt hi
          let s' : Config T07PC := { fin with pc := Function.update s.pc a (some (.ready .relayMark)) }
          have hs'_mem : s'.mem = s.mem := by dsimp only [s']; rw [hfin]
          have hs'_pend : s'.pending = s.pending := by dsimp only [s']; rw [hfin]
          have hs'_hist : s'.history = s.history ++ [.issued (g.relayWaitAgent src dst)
              ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩] := by
            dsimp only [s']; rw [hfin, ha]
          have htr_eq : s'.trace = s.trace ++ [(g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire))] := by
            simp [Machine.trace, hs'_hist, List.filterMap_append, Occurrence.event?]
          refine ⟨fun r row hr k hk => by rw [hs'_mem]; exact inv.localA r row hr k hk,
            fun r col hc k hk => by rw [hs'_mem]; exact inv.localB r col hc k hk,
            fun r => by rw [hs'_mem]; exact inv.readySelf r,
            fun d0 s0 hne0 => by
              rw [hs'_mem, hs'_hist, ← ha, hsdeliv_issued]; exact inv.sliceMem d0 s0 hne0,
            fun o ho => by
              rw [hs'_pend] at ho
              obtain ⟨d0, s0, hne0, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho
              exact ⟨d0, s0, hne0, h1, h2, h3, by rw [hs'_hist]; simp; omega,
                by rw [hs'_hist]; exact getElem?_append_left_of_some h5,
                by rw [hs'_hist, ← ha, hsdeliv_issued]; exact h6⟩,
            by rw [hs'_pend]; exact inv.pendingNodup,
            fun i x hi => by
              rw [hs'_hist] at hi
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi
                rw [hs'_hist]; exact g.histKind_mono (inv.histSpec i x hi)
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                have h0 : i - s.history.length = 0 := by cases h' : i - s.history.length with | zero => rfl | succ _ => simp [h'] at hi
                have hieq : i = s.history.length := by omega
                simp [h0] at hi; subst hi; subst hieq
                rw [hs'_hist]
                exact .relayWaitEv dst src relay hpath ⟨idel, hidel_lt, g.deliveredAt_mono hidel⟩,
            fun d0 s0 i j h1 h2 => by
              rw [hs'_hist, ← ha] at h1 h2
              exact inv.delivUnique d0 s0 i j ((hdeliv_issued _ d0 s0 i).mp h1) ((hdeliv_issued _ d0 s0 j).mp h2),
            fun d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
              rw [hs'_hist] at h1 h2
              have hlt1 : i1 < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
                cases h' : i1 - s.history.length <;> simp [h'] at h1
              have hlt2 : i2 < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
                cases h' : i2 - s.history.length <;> simp [h'] at h2
              rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
              exact inv.k17WriteUnique d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
            fun tr => by
              rw [htr_eq, hs'_pend]; simp only [List.countP_append, List.countP_cons, List.countP_nil]
              exact inv.pendingCount tr,
            fun d0 s0 rel0 hp0 => by
              by_cases hsame : d0 = dst ∧ s0 = src
              · obtain ⟨rfl, rfl⟩ := hsame
                have hrel0 : rel0 = relay := (RelayOrder.WriterPath.relayed.inj (hpath.symm.trans hp0)).symm
                rw [hrel0]
                exact .beforeMark
                  (Or.inl (by dsimp only [s']; rw [ha, Function.update_self]))
                  ⟨s.history.length, by rw [hs'_hist]; simp,
                    by rw [hs'_hist, List.getElem?_append_right (Nat.le_refl _)]; simp⟩
                  (by rw [hs'_hist]; exact g.sliceDelivered_mono ⟨idel, hidel⟩)
                  (by rw [hs'_mem]; exact hm0)
              · have hneRW : g.relayWaitAgent s0 d0 ≠ a := by
                  rw [ha]; intro heq; exact hsame (g.relayWaitAgent_inj heq)
                exact g.relayWaitCtrl_frame (inv.relayWaitCtrl d0 s0 rel0 hp0)
                  (Function.update_of_ne hneRW _ _) (by rw [hs'_mem]) ⟨[_], hs'_hist⟩,
            fun d0 s0 hne0 => by
              have hneW : g.sliceWriter d0 s0 ≠ a := by rw [ha]; exact g.sliceWriter_ne_relayWait hne0
              exact g.writerCtrl_frame (inv.writerCtrl d0 s0 hne0)
                (Function.update_of_ne hneW _ _) hs'_pend
                ⟨[_], hs'_hist, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
            fun dst' pid' => by
              have hneK : g.k17Agent dst' pid' ≠ a := by rw [ha]; simp [k17Agent, relayWaitAgent]
              exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
                (by rw [hs'_mem]; unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => by rw [hs'_mem])
                ⟨[_], hs'_hist, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
            fun b hb => by
              have hneb : b ≠ a := fun h => by rw [h, hcls] at hb; cases hb
              dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb⟩
    | beforeMark hpc' hwaited hrel hm0 =>
      rcases hpc' with hst | hwt
      · rw [ha, hst] at atPC; cases atPC
      · rw [ha, hwt] at atPC; cases Option.some.inj atPC
        obtain ⟨m', pend', v, f0, hfin, hvals⟩ := hsingle rfl
        cases f0 with
        | bump _ b0 old hread =>
          have hread0 : (s.mem.cell (g.relayMarkWord dst src)).readAs .nat = some old := hread rfl
          rw [hm0] at hread0
          have hold0 : old = 0 := (Option.some.inj hread0).symm
          subst hold0
          let s' : Config T07PC := { fin with pc := Function.update s.pc a (some (.ready .relayWaitDone)) }
          have hs'_mem : s'.mem = w.put s.mem (g.relayMarkWord dst src) (MemCell.of .nat 1) := by
            dsimp only [s']; rw [hfin]; rfl
          have hs'_pend : s'.pending = s.pending := by dsimp only [s']; rw [hfin]
          have hs'_hist : s'.history = s.history ++ [.issued (g.relayWaitAgent src dst)
              ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩] := by
            dsimp only [s']; rw [hfin, ha]
          have htr_eq : s'.trace = s.trace ++ [(g.relayWaitAgent src dst, (g.relayBook src dst).release)] := by
            simp [Machine.trace, hs'_hist, List.filterMap_append, Occurrence.event?]
          have hcell_other : ∀ p : Addr, p ≠ g.relayMarkWord dst src → s'.mem.cell p = s.mem.cell p := fun p hnep => by
            rw [hs'_mem]; exact w.read_other s.mem (g.relayMarkWord dst src) p (MemCell.of .nat 1) hnep
          have hcell_neMark : ∀ p : Addr, p.region ≠ "t07_relay_stream" → s'.mem.cell p = s.mem.cell p := fun p hreg =>
            hcell_other p (fun heq => hreg (by rw [heq]; rfl))
          obtain ⟨irw, hirw_lt, hirw⟩ := hwaited
          refine ⟨fun r row hr k hk => (hcell_neMark _ (by simp [aCell])).trans (inv.localA r row hr k hk),
            fun r col hc k hk => (hcell_neMark _ (by simp [bCell])).trans (inv.localB r col hc k hk),
            fun r => (hcell_neMark _ (by simp [readyCell])).trans (inv.readySelf r),
            fun d0 s0 hne0 => by
              rw [hs'_hist, ← ha, hsdeliv_issued]
              exact ⟨fun hd =>
                  let hm := (inv.sliceMem d0 s0 hne0).1 hd
                  ⟨(hcell_neMark _ (by simp [readyCell])).trans hm.1,
                   fun row hr k hk => (hcell_neMark _ (by simp [aCell])).trans (hm.2 row hr k hk)⟩,
                fun hnd => (hcell_neMark _ (by simp [readyCell])).trans ((inv.sliceMem d0 s0 hne0).2 hnd)⟩,
            fun o ho => by
              rw [hs'_pend] at ho
              obtain ⟨d0, s0, hne0, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho
              exact ⟨d0, s0, hne0, h1, h2, h3, by rw [hs'_hist]; simp; omega,
                by rw [hs'_hist]; exact getElem?_append_left_of_some h5,
                by rw [hs'_hist, ← ha, hsdeliv_issued]; exact h6⟩,
            by rw [hs'_pend]; exact inv.pendingNodup,
            fun i x hi => by
              rw [hs'_hist] at hi
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi
                rw [hs'_hist]; exact g.histKind_mono (inv.histSpec i x hi)
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                have h0 : i - s.history.length = 0 := by cases h' : i - s.history.length with | zero => rfl | succ _ => simp [h'] at hi
                have hieq : i = s.history.length := by omega
                simp [h0] at hi; subst hi; subst hieq
                rw [hs'_hist]
                exact .relayMarkEv dst src relay hpath ⟨irw, hirw_lt, getElem?_append_left_of_some hirw⟩,
            fun d0 s0 i j h1 h2 => by
              rw [hs'_hist, ← ha] at h1 h2
              exact inv.delivUnique d0 s0 i j ((hdeliv_issued _ d0 s0 i).mp h1) ((hdeliv_issued _ d0 s0 j).mp h2),
            fun d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
              rw [hs'_hist] at h1 h2
              have hlt1 : i1 < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
                cases h' : i1 - s.history.length <;> simp [h'] at h1
              have hlt2 : i2 < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
                cases h' : i2 - s.history.length <;> simp [h'] at h2
              rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
              exact inv.k17WriteUnique d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
            fun tr => by
              rw [htr_eq, hs'_pend]; simp only [List.countP_append, List.countP_cons, List.countP_nil,
                relayBook, CurrentStreamOrder.Bookkeeping.release]
              exact inv.pendingCount tr,
            fun d0 s0 rel0 hp0 => by
              by_cases hsame : d0 = dst ∧ s0 = src
              · obtain ⟨rfl, rfl⟩ := hsame
                have hrel0 : rel0 = relay := (RelayOrder.WriterPath.relayed.inj (hpath.symm.trans hp0)).symm
                rw [hrel0]
                exact .afterMark
                  (Or.inl (by dsimp only [s']; rw [ha, Function.update_self]))
                  ⟨irw, s.history.length, hirw_lt, by rw [hs'_hist]; simp,
                    by rw [hs'_hist]; exact getElem?_append_left_of_some hirw,
                    by rw [hs'_hist, List.getElem?_append_right (Nat.le_refl _)]; simp⟩
                  (by rw [hs'_hist]; exact g.sliceDelivered_mono hrel)
                  (by rw [hs'_mem]; exact w.read_same ..)
              · have hneRW : g.relayWaitAgent s0 d0 ≠ a := by
                  rw [ha]; intro heq; exact hsame (g.relayWaitAgent_inj heq)
                have hneMW : g.relayMarkWord d0 s0 ≠ g.relayMarkWord dst src := fun heq =>
                  hsame (g.relayMarkWord_inj heq)
                exact g.relayWaitCtrl_frame (inv.relayWaitCtrl d0 s0 rel0 hp0)
                  (Function.update_of_ne hneRW _ _) (hcell_other _ hneMW) ⟨[_], hs'_hist⟩,
            fun d0 s0 hne0 => by
              have hneW : g.sliceWriter d0 s0 ≠ a := by rw [ha]; exact g.sliceWriter_ne_relayWait hne0
              exact g.writerCtrl_frame (inv.writerCtrl d0 s0 hne0)
                (Function.update_of_ne hneW _ _) hs'_pend
                ⟨[_], hs'_hist, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
            fun dst' pid' => by
              have hneK : g.k17Agent dst' pid' ≠ a := by rw [ha]; simp [k17Agent, relayWaitAgent]
              exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
                (by rw [hs'_mem]; exact w.local_frame s.mem _ _ _)
                (fun _ _ _ _ _ _ => hcell_neMark _ (by simp [cCell]))
                ⟨[_], hs'_hist, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
            fun b hb => by
              have hneb : b ≠ a := fun h => by rw [h, hcls] at hb; cases hb
              dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb⟩
    | afterMark hpc' _ _ _ =>
      rcases hpc' with h1 | h2
      · rw [ha, h1] at atPC; cases atPC
      · rw [ha, h2] at atPC; cases atPC
  | relayPut src dst hnode hloc =>
    have ha : a = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
    have hne : src ≠ dst := fun h => hnode (by rw [h])
    let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
      simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
    have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
    rw [hpath] at hspec
    have hrel_ne_src : src ≠ relay := Ne.symm hspec.2.2.2.2.2.1
    have hw_eq := g.sliceWriter_relayed hnode hloc
    have hwc := inv.writerCtrl dst src hne
    cases hwc with
    | relayBeforePutWait r' hp' hpc' hnop' hnod' =>
      have hr' : r' = relay := by rw [hpath] at hp'; cases hp'; rfl
      subst hr'
      rcases hpc' with hst | hwt
      · rw [ha, hst] at atPC; cases atPC
      · rw [ha, hwt] at atPC; cases Option.some.inj atPC
        obtain ⟨m', pend', v, f0, hfin, hvals⟩ := hsingle rfl
        cases f0 with
        | wait _ _ _ _ _ old hread hholds =>
          have hge1 : 1 ≤ old := hholds
          have hrwc := inv.relayWaitCtrl dst src relay hpath
          have hmarked_and_rel : (∃ irw irm, irw < irm ∧ irm < s.history.length ∧
              s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
                ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
              s.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
                ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩)) ∧
              g.SliceDelivered relay src s.history := by
            cases hrwc with
            | beforeWait _ hm0 =>
              change (s.mem.cell (g.relayMarkWord dst src)).readAs .nat = some old at hread
              rw [hm0] at hread; have : (0 : Nat) = old := Option.some.inj hread; omega
            | beforeMark _ _ _ hm0 =>
              change (s.mem.cell (g.relayMarkWord dst src)).readAs .nat = some old at hread
              rw [hm0] at hread; have : (0 : Nat) = old := Option.some.inj hread; omega
            | afterMark _ hmarked hrel _ => exact ⟨hmarked, hrel⟩
          obtain ⟨⟨irw, irm, hirw_lt, hirm_lt, hirw, hirm⟩, hrel_deliv⟩ := hmarked_and_rel
          let s' : Config T07PC := { fin with pc := Function.update s.pc a (some (.ready .relayPut)) }
          have hs'_mem : s'.mem = s.mem := by dsimp only [s']; rw [hfin]
          have hs'_pend : s'.pending = s.pending := by dsimp only [s']; rw [hfin]
          have hs'_hist : s'.history = s.history ++ [.issued (g.relayPutAgent src dst)
              ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩] := by
            dsimp only [s']; rw [hfin, ha]
          have htr_eq : s'.trace = s.trace ++ [(g.relayPutAgent src dst, (g.relayBook src dst).acquire)] := by
            simp [Machine.trace, hs'_hist, List.filterMap_append, Occurrence.event?]
          refine ⟨fun r row hr k hk => by rw [hs'_mem]; exact inv.localA r row hr k hk,
            fun r col hc k hk => by rw [hs'_mem]; exact inv.localB r col hc k hk,
            fun r => by rw [hs'_mem]; exact inv.readySelf r,
            fun d0 s0 hne0 => by
              rw [hs'_mem, hs'_hist, ← ha, hsdeliv_issued]; exact inv.sliceMem d0 s0 hne0,
            fun o ho => by
              rw [hs'_pend] at ho
              obtain ⟨d0, s0, hne0, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho
              exact ⟨d0, s0, hne0, h1, h2, h3, by rw [hs'_hist]; simp; omega,
                by rw [hs'_hist]; exact getElem?_append_left_of_some h5,
                by rw [hs'_hist, ← ha, hsdeliv_issued]; exact h6⟩,
            by rw [hs'_pend]; exact inv.pendingNodup,
            fun i x hi => by
              rw [hs'_hist] at hi
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi
                rw [hs'_hist]; exact g.histKind_mono (inv.histSpec i x hi)
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                have h0 : i - s.history.length = 0 := by cases h' : i - s.history.length with | zero => rfl | succ _ => simp [h'] at hi
                have hieq : i = s.history.length := by omega
                simp [h0] at hi; subst hi; subst hieq
                rw [hs'_hist]
                exact .relayPutWaitEv dst src relay hpath
                  ⟨irw, irm, hirw_lt, hirm_lt, getElem?_append_left_of_some hirw, getElem?_append_left_of_some hirm⟩,
            fun d0 s0 i j h1 h2 => by
              rw [hs'_hist, ← ha] at h1 h2
              exact inv.delivUnique d0 s0 i j ((hdeliv_issued _ d0 s0 i).mp h1) ((hdeliv_issued _ d0 s0 j).mp h2),
            fun d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
              rw [hs'_hist] at h1 h2
              have hlt1 : i1 < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
                cases h' : i1 - s.history.length <;> simp [h'] at h1
              have hlt2 : i2 < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
                cases h' : i2 - s.history.length <;> simp [h'] at h2
              rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
              exact inv.k17WriteUnique d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
            fun tr => by
              rw [htr_eq, hs'_pend]; simp only [List.countP_append, List.countP_cons, List.countP_nil,
                relayBook, CurrentStreamOrder.Bookkeeping.acquire]
              exact inv.pendingCount tr,
            fun d0 s0 rel0 hp0 => by
              have hneRW : g.relayWaitAgent s0 d0 ≠ a := by rw [ha]; simp [relayWaitAgent, relayPutAgent]
              exact g.relayWaitCtrl_frame (inv.relayWaitCtrl d0 s0 rel0 hp0)
                (Function.update_of_ne hneRW _ _) (by rw [hs'_mem]) ⟨[_], hs'_hist⟩,
            fun d0 s0 hne0 => by
              by_cases hsame : d0 = dst ∧ s0 = src
              · obtain ⟨rfl, rfl⟩ := hsame
                exact WriterCtrl.relayBeforePut relay hpath
                  (Or.inl (by dsimp only [s']; rw [ha, Function.update_self]))
                  ⟨irw, irm, s.history.length, hirw_lt, hirm_lt, by rw [hs'_hist]; simp,
                    by rw [hs'_hist]; exact getElem?_append_left_of_some hirw,
                    by rw [hs'_hist]; exact getElem?_append_left_of_some hirm,
                    by rw [hs'_hist, List.getElem?_append_right (Nat.le_refl _)]; simp⟩
                  (by rw [hs'_hist]; exact g.sliceDelivered_mono hrel_deliv)
                  (by rw [hs'_pend]; exact hnop')
                  (by rw [hs'_hist, ← ha, hsdeliv_issued]; exact hnod')
              · have hneW : g.sliceWriter d0 s0 ≠ a := by
                  rw [ha, ← hw_eq]; intro heq; exact hsame (g.sliceWriter_inj hne0 hne heq)
                exact g.writerCtrl_frame (inv.writerCtrl d0 s0 hne0)
                  (Function.update_of_ne hneW _ _) hs'_pend
                  ⟨[_], hs'_hist, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
            fun dst' pid' => by
              have hneK : g.k17Agent dst' pid' ≠ a := by rw [ha]; simp [k17Agent, relayPutAgent]
              exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
                (by rw [hs'_mem]; unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => by rw [hs'_mem])
                ⟨[_], hs'_hist, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
            fun b hb => by
              have hneb : b ≠ a := fun h => by rw [h, hcls] at hb; cases hb
              dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb⟩
    | relayBeforePut r' hp' hpc' hprev hrelDeliv hnop' hnod' =>
      have hr' : r' = relay := by rw [hpath] at hp'; cases hp'; rfl
      subst hr'
      rcases hpc' with hst | hwt
      · rw [ha, hst] at atPC; cases atPC
      · rw [ha, hwt] at atPC; cases Option.some.inj atPC
        apply hinit_case dst src hne (ha.trans hw_eq.symm) rfl (by rw [hw_eq]) (by rw [hpath]) _ hnop' hnod'
          (fun r0 hp0 => by rw [hpath] at hp0; cases hp0; exact hprev)
        intro off hoff
        have hsrc_eq : (g.sliceTransfer dst src).src = g.sliceCells relay.val src.val := by
          unfold sliceTransfer; rw [hpath]; rfl
        rw [hsrc_eq]
        simp only [sliceCells, List.getElem?_map, List.getElem?_range hoff, Option.map_some, Option.getD_some]
        have hrow_lt : off / g.K < g.rows := (Nat.div_lt_iff_lt_mul g.posK).mpr hoff
        have hcol_lt : off % g.K < g.K := Nat.mod_lt _ g.posK
        have haddr : (⟨.global relay.val, "A", src.val * g.sliceSize + off⟩ : Addr) =
            g.aCell relay.val (src.val * g.rows + off / g.K) (off % g.K) := by
          unfold aCell sliceSize; congr 1
          have hdiv := Nat.div_add_mod off g.K
          rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (off / g.K) g.K]; omega
        rw [haddr]
        exact ((inv.sliceMem relay src hrel_ne_src).1 hrelDeliv).2 (off / g.K) hrow_lt (off % g.K) hcol_lt
    | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
    | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
    | afterInit hvp _ =>
      rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
      · rw [ha, h1] at atPC; cases atPC
      · rw [ha, h2] at atPC; cases atPC
  | k17 dst pid =>
    have ha : a = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
    let cfg := g.shape dst
    have hkc := inv.k17Ctrl dst pid
    cases hkc with
    | atStart hp0 _ _ => rw [ha, hp0] at atPC; cases atPC
    | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [ha, hp0] at atPC; cases atPC
    | retired hp0 _ => rw [ha, hp0] at atPC; cases atPC
    | waitingAt turn q ht hlo hhi hp0 hwr hpw hpt hno =>
      rw [ha, hp0] at atPC; cases Option.some.inj atPC
      obtain ⟨m', pend', v, f0, hfin, hvals⟩ := hsingle rfl
      cases f0 with
      | wait _ _ _ _ _ old hread hholds =>
        have hval_eq : old = g.value := hholds
        subst hval_eq
        have hcov := cfg.tile_coverage (cfg.tile_lt_total pid.isLt ht)
        have hqLt : q < g.w := lt_of_le_of_lt hhi hcov.2.2.2.2.2.1
        have hpubQ : (⟨q, hqLt⟩ : Fin g.w) ≠ dst → ∃ idel < s.history.length, g.DeliveredAt dst ⟨q, hqLt⟩ s.history idel := by
          intro hneQ
          have hdel : g.SliceDelivered dst ⟨q, hqLt⟩ s.history := by
            by_contra hnd
            have hzero := (inv.sliceMem dst ⟨q, hqLt⟩ hneQ).2 hnd
            change (s.mem.cell (g.readyCell dst.val q)).readAs .nat = some g.value at hread
            rw [hzero] at hread
            have : (0 : Nat) = g.value := Option.some.inj hread
            have := g.valPos; omega
          obtain ⟨idel, hidel⟩ := hdel
          obtain ⟨initIdx, hi⟩ := hidel
          exact ⟨idel, getElem?_append_lt hi, ⟨initIdx, hi⟩⟩
        let s' : Config T07PC :=
          { fin with pc := Function.update s.pc a (some (.ready (.k17Wait turn q (some (MemCell.of .nat g.value))))) }
        have hs'_mem : s'.mem = s.mem := by dsimp only [s']; rw [hfin]
        have hs'_pend : s'.pending = s.pending := by dsimp only [s']; rw [hfin]
        have hs'_hist : s'.history = s.history ++ [.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, cfg.waitEvent q, .noValue⟩] := by
          dsimp only [s']; rw [hfin, ha]
        have htr_eq : s'.trace = s.trace ++ [(g.k17Agent dst pid, cfg.waitEvent q)] := by
          simp [Machine.trace, hs'_hist, List.filterMap_append, Occurrence.event?]
        have hvals_eq : [some (MemCell.of .nat g.value)].head?.join = some (MemCell.of .nat g.value) := rfl
        have hpc_eq : { fin with pc := Function.update s.pc a (some (.ready ((fun vs => T07PC.k17Wait turn q vs.head?.join) vals))) } = s' := by
          simp [s', hvals]
        rw [hpc_eq]
        refine ⟨fun r row hr k hk => by rw [hs'_mem]; exact inv.localA r row hr k hk,
          fun r col hc k hk => by rw [hs'_mem]; exact inv.localB r col hc k hk,
          fun r => by rw [hs'_mem]; exact inv.readySelf r,
          fun d0 s0 hne0 => by rw [hs'_mem, hs'_hist, ← ha, hsdeliv_issued]; exact inv.sliceMem d0 s0 hne0,
          fun o ho => by
            rw [hs'_pend] at ho
            obtain ⟨d0, s0, hne0, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o ho
            exact ⟨d0, s0, hne0, h1, h2, h3, by rw [hs'_hist]; simp; omega,
              by rw [hs'_hist]; exact getElem?_append_left_of_some h5,
              by rw [hs'_hist, ← ha, hsdeliv_issued]; exact h6⟩,
          by rw [hs'_pend]; exact inv.pendingNodup,
          fun i x hi => by
            rw [hs'_hist] at hi
            by_cases hlt : i < s.history.length
            · rw [List.getElem?_append_left hlt] at hi
              rw [hs'_hist]; exact g.histKind_mono (inv.histSpec i x hi)
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
              have h0 : i - s.history.length = 0 := by cases h' : i - s.history.length with | zero => rfl | succ _ => simp [h'] at hi
              have hieq : i = s.history.length := by omega
              simp [h0] at hi; subst hi; subst hieq
              rw [hs'_hist]
              exact .k17WaitEv dst pid ⟨q, hqLt⟩ fun hneQ =>
                let ⟨idel, hlt', hdel⟩ := hpubQ hneQ
                ⟨idel, hlt', g.deliveredAt_mono hdel⟩,
          fun d0 s0 i j h1 h2 => by
            rw [hs'_hist, ← ha] at h1 h2
            exact inv.delivUnique d0 s0 i j ((hdeliv_issued _ d0 s0 i).mp h1) ((hdeliv_issued _ d0 s0 j).mp h2),
          fun d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
            rw [hs'_hist] at h1 h2
            have hlt1 : i1 < s.history.length := by
              by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
              cases h' : i1 - s.history.length <;> simp [h'] at h1
            have hlt2 : i2 < s.history.length := by
              by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
              cases h' : i2 - s.history.length <;> simp [h'] at h2
            rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
            exact inv.k17WriteUnique d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
          fun tr => by
            rw [htr_eq, hs'_pend]; simp only [List.countP_append, List.countP_cons, List.countP_nil,
              Shape.waitEvent]
            exact inv.pendingCount tr,
          fun d0 s0 rel0 hp0 => by
            have hneRW : g.relayWaitAgent s0 d0 ≠ a := by rw [ha]; simp [relayWaitAgent, k17Agent]
            exact g.relayWaitCtrl_frame (inv.relayWaitCtrl d0 s0 rel0 hp0)
              (Function.update_of_ne hneRW _ _) (by rw [hs'_mem]) ⟨[_], hs'_hist⟩,
          fun d0 s0 hne0 => by
            have hneW : g.sliceWriter d0 s0 ≠ a := by rw [ha]; exact g.sliceWriter_ne_k17 hne0
            exact g.writerCtrl_frame (inv.writerCtrl d0 s0 hne0)
              (Function.update_of_ne hneW _ _) hs'_pend
              ⟨[_], hs'_hist, fun y hy _ _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
          fun dst' pid' => by
            by_cases hsame : dst' = dst ∧ pid' = pid
            · obtain ⟨rfl, rfl⟩ := hsame
              refine K17Ctrl.readyAfterWait turn q ht hlo hhi
                (by dsimp only [s']; rw [ha, Function.update_self])
                (by rw [hs'_mem]; exact hwr)
                (fun q' h1 h2 => by
                  by_cases heq : q' = q
                  · subst heq; exact ⟨s.history.length, by rw [hs'_hist, List.getElem?_append_right (Nat.le_refl _)]; simp [cfg]⟩
                  · rw [hs'_hist]; exact g.k17Waited_mono (hpw q' h1 (by omega)))
                (fun t' hlt => let ⟨⟨idx, htd⟩, hm⟩ := hpt t' hlt;
                  ⟨⟨idx, by rw [hs'_hist]; exact g.k17TurnDoneAt_mono htd⟩, fun i j hi hj => by rw [hs'_mem]; exact hm i j hi hj⟩)
                (fun t' hge ht' idx rd' wr' hi p hp => by
                  rw [hs'_hist] at hi
                  by_cases hlt : idx < s.history.length
                  · rw [List.getElem?_append_left hlt] at hi; exact hno t' hge ht' idx rd' wr' hi p hp
                  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                    cases h' : idx - s.history.length <;> simp [h'] at hi)
            · have hneK : g.k17Agent dst' pid' ≠ a := by
                rw [ha]; intro h; simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
                exact hsame ⟨Fin.ext h.1, Fin.ext h.2.1⟩
              exact g.k17Ctrl_frame (inv.k17Ctrl dst' pid') (Function.update_of_ne hneK _ _)
                (by rw [hs'_mem]; unfold DistState.SameLocal; rfl) (fun _ _ _ _ _ _ => by rw [hs'_mem])
                ⟨[_], hs'_hist, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
          fun b hb => by
            have hneb : b ≠ a := fun h => by rw [h, hcls] at hb; cases hb
            dsimp only [s']; rw [Function.update_of_ne hneb]; exact inv.idlePC b hb⟩

/-- Helper: `step.deliver` preserves `Inv`. -/
private theorem step_deliver_inv (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s : Config T07PC} (inv : Inv g aIn bIn s) {pre post : List Outstanding} {o : Outstanding}
    {b : Bump} {old : Nat}
    (hpend : s.pending = pre ++ o :: post) (hcomp : o.transfer.completion = some b) :
    Inv g aIn bIn { s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have ho_mem : o ∈ s.pending := by rw [hpend]; simp
  obtain ⟨dst, src, hne, hown, htr, hvals, hst_lt, hst_eq, hnod⟩ := inv.pendingSpec o ho_mem
  have hb_eq : b = ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ := by
    rw [htr, g.sliceTransfer_completion] at hcomp
    exact (Option.some.inj hcomp).symm
  subst hb_eq
  let s' : Config T07PC := { s with
    mem := deliverMemory w s.toMachine o ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old
    pending := pre ++ post
    history := s.history ++ [.delivered o.owner o.transfer o.start] }
  let copied := (List.range g.sliceSize).foldl
    (fun (st : DistState) j => w.put st ⟨.global dst.val, "A", src.val * g.sliceSize + j⟩
      (MemCell.of .fp16 (some (aIn src.val (j / g.K) (j % g.K))))) s.mem
  have hmem_eq : s'.mem = w.put copied (g.readyCell dst.val src.val) (MemCell.of .nat g.value) := by
    have hdst : o.transfer.dst = g.sliceCells dst.val src.val := by rw [htr, g.sliceTransfer_dst]
    simp only [s', deliverMemory, hvals, hdst, sliceCells, slicePayload, bumpMem, SignalOp.apply,
      Option.getD_some, copied, zipKeys, List.foldl_map]
  have hready_hit : s'.mem.cell (g.readyCell dst.val src.val) = MemCell.of .nat g.value := by
    rw [hmem_eq]; exact w.read_same ..
  have hslice_hit : ∀ row < g.rows, ∀ k < g.K,
      s'.mem.cell (g.aCell dst.val (src.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn src.val row k)) := by
    intro row hrow k hk
    rw [hmem_eq, w.read_other _ _ _ _ (fun h => (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region h))]
    have hj : row * g.K + k < g.sliceSize := by
      unfold sliceSize
      have h1 : (row + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hrow
      rw [Nat.add_mul, one_mul] at h1; omega
    have haddr : g.aCell dst.val (src.val * g.rows + row) k = ⟨.global dst.val, "A", src.val * g.sliceSize + (row * g.K + k)⟩ := by
      unfold aCell sliceSize; congr 1; rw [Nat.add_mul, Nat.mul_assoc]; omega
    rw [haddr]
    apply writes_hit (p := ⟨.global dst.val, "A", src.val * g.sliceSize + (row * g.K + k)⟩)
    · intro m _ heq
      have hoff := congrArg Addr.offset heq; dsimp only at hoff
      have hm : m = row * g.K + k := by omega
      subst hm
      have hdiv : (row * g.K + k) / g.K = row := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
      have hmod : (row * g.K + k) % g.K = k := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
      rw [hdiv, hmod]
    · exact Or.inl ⟨row * g.K + k, List.mem_range.mpr hj, rfl⟩
  have hcell_other : ∀ p : Addr, p ≠ g.readyCell dst.val src.val → p ∉ g.sliceCells dst.val src.val →
      s'.mem.cell p = s.mem.cell p := by
    intro p hner hnes
    rw [hmem_eq, w.read_other _ _ _ _ hner]
    apply writes_frame w
    intro j hj heq
    apply hnes
    unfold sliceCells; exact List.mem_map.mpr ⟨j, hj, heq.symm⟩
  have hlocal_frame : ∀ a, DistState.SameLocal a s.mem s'.mem := by
    intro a
    rw [hmem_eq]
    have hfold : ∀ (l : List Nat) (st : DistState),
        DistState.SameLocal a st
          (l.foldl (fun st j => w.put st ⟨.global dst.val, "A", src.val * g.sliceSize + j⟩
            (MemCell.of .fp16 (some (aIn src.val (j / g.K) (j % g.K))))) st) := by
      intro l; induction l with
      | nil => intro _; unfold DistState.SameLocal; rfl
      | cons x xs ih =>
        intro st; rw [List.foldl_cons]
        exact sameLocal_trans (w.local_frame st _ _ a) (ih _)
    exact sameLocal_trans (hfold _ s.mem) (w.local_frame _ _ _ a)
  have hdeliv_other : ∀ d0 s0, (d0 ≠ dst ∨ s0 ≠ src) →
      (g.SliceDelivered d0 s0 s'.history ↔ g.SliceDelivered d0 s0 s.history) := by
    intro d0 s0 hne0
    constructor
    · rintro ⟨i, initIdx, hi⟩
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi; exact ⟨i, initIdx, hi⟩
      · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
        cases h' : i - s.history.length <;> simp [h'] at hi
        obtain ⟨_, hteq, _⟩ := hi
        rw [htr] at hteq
        obtain ⟨rfl, rfl⟩ := g.sliceTransfer_inj hteq
        exact hne0.elim (fun h => False.elim (h rfl)) (fun h => False.elim (h rfl))
    · exact g.sliceDelivered_mono
  have htr_eq : s'.trace = s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [s', Machine.trace, List.filterMap_append, Occurrence.event?]
  have hnop_o : ∀ o' ∈ pre ++ post, o'.transfer ≠ g.sliceTransfer dst src := by
    have hnd := inv.pendingNodup
    rw [hpend, List.map_append, List.map_cons, List.nodup_append, List.nodup_cons] at hnd
    intro o' ho' heq
    rw [← htr] at heq
    rcases List.mem_append.mp ho' with h1 | h2
    · exact hnd.2.2 _ (List.mem_map_of_mem h1) _ (List.mem_cons_self ..) heq
    · exact hnd.2.1.1 (heq ▸ List.mem_map_of_mem h2)
  refine ⟨fun r row hr k hk => hcell_other _ (fun h => by simp [aCell, readyCell] at h) (fun hin => by
      have hm := g.aCell_mem_sliceCells r.val r.val row k hr hk
      by_cases hsame : r.val = dst.val ∧ r.val = src.val
      · exact hne (Fin.ext (hsame.2.symm.trans hsame.1))
      · exact g.sliceCells_disjoint (by by_contra h; push Not at h; exact hsame ⟨h.1.symm, h.2.symm⟩) hin hm) |>.trans (inv.localA r row hr k hk),
    fun r col hc k hk => hcell_other _ (fun h => by simp [bCell, readyCell] at h) (fun hin => by
      rw [g.sliceCells_mem_iff] at hin; exact (by decide : ("B" : RegionName) ≠ "A") hin.2.1) |>.trans (inv.localB r col hc k hk),
    fun r => hcell_other _ (fun h => by
      simp only [readyCell, Addr.mk.injEq, Space.global.injEq] at h
      exact hne (Fin.ext (h.2.2.symm.trans h.1))) (fun hin => by
      rw [g.sliceCells_mem_iff] at hin; exact (by decide : ("ready" : RegionName) ≠ "A") hin.2.1) |>.trans (inv.readySelf r),
    fun d0 s0 hne0 => by
      by_cases hsame : d0 = dst ∧ s0 = src
      · obtain ⟨rfl, rfl⟩ := hsame
        refine ⟨fun _ => ⟨hready_hit, hslice_hit⟩, fun hnd => False.elim (hnd ⟨s.history.length, o.start, by simp [hown, htr]⟩)⟩
      · have hneDS : d0 ≠ dst ∨ s0 ≠ src := by by_contra h; push Not at h; exact hsame h
        have hneReady : g.readyCell d0.val s0.val ≠ g.readyCell dst.val src.val := by
          intro h; simp only [readyCell, Addr.mk.injEq, Space.global.injEq] at h
          exact hsame ⟨Fin.ext h.1, Fin.ext h.2.2⟩
        have hneA : ∀ row < g.rows, ∀ k < g.K, g.aCell d0.val (s0.val * g.rows + row) k ∉ g.sliceCells dst.val src.val := by
          intro row hr k hk hin
          exact g.sliceCells_disjoint (by by_contra h; push Not at h; exact hsame ⟨Fin.ext h.1.symm, Fin.ext h.2.symm⟩)
            hin (g.aCell_mem_sliceCells d0.val s0.val row k hr hk)
        have hready_neA : g.readyCell d0.val s0.val ∉ g.sliceCells dst.val src.val := by
          intro hin; rw [g.sliceCells_mem_iff] at hin; exact (by decide : ("ready" : RegionName) ≠ "A") hin.2.1
        rw [hdeliv_other d0 s0 hneDS]
        exact ⟨fun hd => ⟨(hcell_other _ hneReady hready_neA).trans ((inv.sliceMem d0 s0 hne0).1 hd).1,
            fun row hr k hk => (hcell_other _ (fun h => by simp [aCell, readyCell] at h) (hneA row hr k hk)).trans (((inv.sliceMem d0 s0 hne0).1 hd).2 row hr k hk)⟩,
          fun hnd => (hcell_other _ hneReady hready_neA).trans ((inv.sliceMem d0 s0 hne0).2 hnd)⟩,
    fun o' ho' => by
      have ho'_old : o' ∈ s.pending := by rw [hpend]; simp at ho' ⊢; tauto
      obtain ⟨d0, s0, hne0, h1, h2, h3, h4, h5, h6⟩ := inv.pendingSpec o' ho'_old
      have hneDS : d0 ≠ dst ∨ s0 ≠ src := by
        by_contra h; push Not at h; obtain ⟨rfl, rfl⟩ := h
        exact hnop_o o' ho' h2
      exact ⟨d0, s0, hne0, h1, h2, h3, by simp; omega,
        getElem?_append_left_of_some h5, by rw [hdeliv_other d0 s0 hneDS]; exact h6⟩,
    by have hnd := inv.pendingNodup
       rw [hpend, List.map_append, List.map_cons] at hnd
       exact hnd.sublist (by rw [List.map_append]; exact List.Sublist.append (List.Sublist.refl _) (List.sublist_cons_self _ _)),
    fun i x hi => by
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi; exact g.histKind_mono (inv.histSpec i x hi)
      · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
        have h0 : i - s.history.length = 0 := by cases h' : i - s.history.length with | zero => rfl | succ _ => simp [h'] at hi
        have hieq : i = s.history.length := by omega
        simp [h0] at hi; subst hi; subst hieq
        rw [hown, htr]
        exact .delivSlice dst src hne o.start hst_lt (by rw [← hown, ← htr]; exact getElem?_append_left_of_some hst_eq),
    fun d0 s0 i j h1 h2 => by
      by_cases hsame : d0 = dst ∧ s0 = src
      · obtain ⟨rfl, rfl⟩ := hsame
        have hge : ∀ k, g.DeliveredAt d0 s0 s'.history k → k = s.history.length := by
          intro k ⟨initIdx, hk⟩
          by_cases hlt : k < s.history.length
          · rw [List.getElem?_append_left hlt] at hk; exact False.elim (hnod ⟨k, initIdx, hk⟩)
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hk
            have h0 : k - s.history.length = 0 := by cases h' : k - s.history.length with | zero => rfl | succ _ => simp [h'] at hk
            omega
        exact (hge i h1).trans (hge j h2).symm
      · have hneDS : d0 ≠ dst ∨ s0 ≠ src := by by_contra h; push Not at h; exact hsame h
        have hlt_of : ∀ k, g.DeliveredAt d0 s0 s'.history k → g.DeliveredAt d0 s0 s.history k := by
          intro k ⟨initIdx, hk⟩
          by_cases hlt : k < s.history.length
          · rw [List.getElem?_append_left hlt] at hk; exact ⟨initIdx, hk⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hk
            cases h' : k - s.history.length <;> simp [h'] at hk
            obtain ⟨_, hteq, _⟩ := hk; rw [htr] at hteq
            obtain ⟨rfl, rfl⟩ := g.sliceTransfer_inj hteq; exact False.elim (hsame ⟨rfl, rfl⟩)
        exact inv.delivUnique d0 s0 i j (hlt_of i h1) (hlt_of j h2),
    fun d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2 => by
      have hlt1 : i1 < s.history.length := by
        by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h1
        cases h' : i1 - s.history.length <;> simp [h'] at h1
      have hlt2 : i2 < s.history.length := by
        by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h2
        cases h' : i2 - s.history.length <;> simp [h'] at h2
      rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
      exact inv.k17WriteUnique d0 p1 p2 t1 t2 i1 i2 rd1 wr1 rd2 wr2 p h1 h2 hp1 hp2 hw1 hw2 ht1 ht2,
    fun tr => by
      have hprev := inv.pendingCount tr
      rw [hpend, List.countP_append, List.countP_cons] at hprev
      rw [htr_eq]
      dsimp only [s']
      rw [List.countP_append]
      by_cases hsame : o.transfer = tr
      · subst hsame
        simp [List.countP_append] at hprev ⊢
        omega
      · simp [List.countP_append, hsame] at hprev ⊢
        exact hprev,
    fun d0 s0 rel0 hp0 =>
      g.relayWaitCtrl_frame (inv.relayWaitCtrl d0 s0 rel0 hp0) rfl
        (hcell_other _ (fun h => by simp [relayMarkWord, readyCell] at h)
          (fun hin => by rw [g.sliceCells_mem_iff] at hin; exact (by decide : ("t07_relay_stream" : RegionName) ≠ "A") hin.2.1))
        ⟨[_], rfl⟩,
    fun d0 s0 hne0 => by
      by_cases hsame : d0 = dst ∧ s0 = src
      · obtain ⟨rfl, rfl⟩ := hsame
        have hwc := inv.writerCtrl d0 s0 hne0
        cases hwc with
        | k18Before _ _ _ _ hnop0 _ => exact False.elim (hnop0 o ho_mem htr)
        | intraBefore _ _ hnop0 _ => exact False.elim (hnop0 o ho_mem htr)
        | relayBeforePutWait _ _ _ hnop0 _ => exact False.elim (hnop0 o ho_mem htr)
        | relayBeforePut _ _ _ _ _ hnop0 _ => exact False.elim (hnop0 o ho_mem htr)
        | afterInit hvp _ =>
          exact .afterInit hvp (Or.inr ⟨hnop_o, ⟨s.history.length, o.start, by simp [hown, htr]⟩⟩)
      · have hneDS : d0 ≠ dst ∨ s0 ≠ src := by by_contra h; push Not at h; exact hsame h
        have hwc := inv.writerCtrl d0 s0 hne0
        have hnop_sub : ∀ (h0 : ∀ o' ∈ s.pending, o'.transfer ≠ g.sliceTransfer d0 s0),
            ∀ o' ∈ pre ++ post, o'.transfer ≠ g.sliceTransfer d0 s0 := fun h0 o' ho' =>
          h0 o' (by rw [hpend]; simp at ho' ⊢; tauto)
        cases hwc with
        | k18Before i hp hw hpc hnop0 hnod0 =>
          exact .k18Before i hp hw hpc (hnop_sub hnop0) (by rw [hdeliv_other d0 s0 hneDS]; exact hnod0)
        | intraBefore hp hpc hnop0 hnod0 =>
          exact .intraBefore hp hpc (hnop_sub hnop0) (by rw [hdeliv_other d0 s0 hneDS]; exact hnod0)
        | relayBeforePutWait rel hp hpc hnop0 hnod0 =>
          exact .relayBeforePutWait rel hp hpc (hnop_sub hnop0) (by rw [hdeliv_other d0 s0 hneDS]; exact hnod0)
        | relayBeforePut rel hp hpc hprev hrel hnop0 hnod0 =>
          obtain ⟨irw, irm, irs, h1, h2, h3, hirw, hirm, hirs⟩ := hprev
          exact .relayBeforePut rel hp hpc
            ⟨irw, irm, irs, h1, h2, by dsimp only [s']; rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt h3,
              getElem?_append_left_of_some hirw, getElem?_append_left_of_some hirm, getElem?_append_left_of_some hirs⟩
            (g.sliceDelivered_mono hrel) (hnop_sub hnop0) (by rw [hdeliv_other d0 s0 hneDS]; exact hnod0)
        | afterInit hvp hst =>
          refine .afterInit hvp ?_
          rcases hst with ⟨⟨o', ho', h1, h2⟩, hnod0⟩ | ⟨hnop0, hdel0⟩
          · rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
            rcases ho' with ha | rfl | hb
            · exact Or.inl ⟨⟨o', List.mem_append_left _ ha, h1, h2⟩, by rw [hdeliv_other d0 s0 hneDS]; exact hnod0⟩
            · exact False.elim (hsame (g.sliceTransfer_inj (h2.symm.trans htr)))
            · exact Or.inl ⟨⟨o', List.mem_append_right _ hb, h1, h2⟩, by rw [hdeliv_other d0 s0 hneDS]; exact hnod0⟩
          · exact Or.inr ⟨hnop_sub hnop0, g.sliceDelivered_mono hdel0⟩,
    fun dst' pid' =>
      g.k17Ctrl_frame (inv.k17Ctrl dst' pid') rfl (hlocal_frame _)
        (fun _ _ _ _ _ _ => hcell_other _ (fun h => by simp [cCell, readyCell] at h) (fun hin => by rw [g.sliceCells_mem_iff] at hin; exact (by decide : ("C" : RegionName) ≠ "A") hin.2.1))
        ⟨[_], rfl, fun y hy _ _ heq => by simp at hy; rw [hy] at heq; cases heq⟩,
    inv.idlePC⟩

private theorem step_inv (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s s' : Config T07PC} {c : Choice} (inv : Inv g aIn bIn s) (hst : step (g.t07Launch w) s c s') :
    Inv g aIn bIn s' := by
  cases hst with
  | segment atPC code owner access success =>
    exact g.step_segment_inv w inv atPC code owner access success
  | fire atPC owned fg =>
    exact g.step_fire_inv w inv atPC owned fg
  | deliver hpend hcomp _ _ _ _ _ =>
    exact g.step_deliver_inv w inv hpend hcomp

private theorem run_inv (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s f : Config T07PC} {sched : Schedule} (inv : Inv g aIn bIn s) (hrun : Run (g.t07Launch w) s sched f) :
    Inv g aIn bIn f := by
  induction hrun with
  | nil _ => exact inv
  | cons hst _ ih => exact ih (g.step_inv w inv hst)

/-! ### Section 4: `DRF`, `¬ Fault`, `ImplementsAll`, `t07_relay_hb`, `CanCompleteFromEveryPrefix`, `Completes` -/

private theorem access_segment_iff {a : Agent} {r w : Set Addr} {p : Addr} {k : AccessKind} {m : Mode} :
    Occurrence.access p (.segment a r w) k m ↔
      (k = .load ∧ m = .plain ∧ p ∈ r) ∨ (k = .store ∧ m = .plain ∧ p ∈ w) := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem access_init_sliceTransfer_iff {dst src : Fin g.w} {a : Agent} {p : Addr}
    {k : AccessKind} {m : Mode} :
    Occurrence.access p (.issued a ⟨a, .initiate (g.sliceTransfer dst src), .noValue⟩) k m ↔
      (k = .load ∧ p ∈ (g.sliceTransfer dst src).src ∧ m = .plain) := by
  simp only [Occurrence.access, Event.accesses, g.sliceTransfer_nbi, Bool.false_eq_true, ↓reduceIte,
    List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨q, hq, rfl, rfl, rfl⟩; exact ⟨rfl, hq, rfl⟩
  · rintro ⟨rfl, hp, rfl⟩; exact ⟨p, hp, rfl, rfl, rfl⟩

private theorem access_delivered_sliceTransfer_iff {dst src : Fin g.w} {a : Agent} {st : Nat}
    {p : Addr} {k : AccessKind} {m : Mode} :
    Occurrence.access p (.delivered a (g.sliceTransfer dst src) st) k m ↔
      (k = .store ∧ p ∈ g.sliceCells dst.val src.val ∧ m = .plain) ∨
      (k = .store ∧ p = g.readyCell dst.val src.val ∧ m = .shmem .release) := by
  simp only [Occurrence.access, Event.accesses, g.sliceTransfer_dst, g.sliceTransfer_completion,
    g.sliceTransfer_nbi, Bool.false_eq_true, ↓reduceIte, List.append_nil, Option.map_some,
    Option.getD_some, Bump.accesses, List.mem_append, List.mem_map, List.mem_singleton, Prod.mk.injEq]
  constructor
  · rintro (⟨q, hq, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩)
    · exact Or.inl ⟨rfl, hq, rfl⟩
    · exact Or.inr ⟨rfl, rfl, rfl⟩
  · rintro (⟨rfl, hp, rfl⟩ | ⟨rfl, rfl, rfl⟩)
    · exact Or.inl ⟨p, hp, rfl, rfl, rfl⟩
    · exact Or.inr ⟨rfl, rfl, rfl⟩

private theorem sliceTransfer_src_region {dst src : Fin g.w} {p : Addr}
    (hp : p ∈ (g.sliceTransfer dst src).src) : p.region = "A" := by
  unfold sliceTransfer at hp
  split at hp <;> (dsimp only [copyTransfer] at hp; rw [g.sliceCells_mem_iff] at hp; exact hp.2.1)

/-- Helper: under `Inv`, no occurrence strictly between delivery `idel` and any later index `j`
ever writes to `readyCell dst src`. -/
private theorem no_write_ready_after_deliv {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) {dst src : Fin g.w} {idel j : Nat}
    (hdel : g.DeliveredAt dst src s.history idel) :
    ∀ k x, idel < k → k < j → s.history[k]? = some x →
      ∀ kind mode, x.access (g.readyCell dst.val src.val) kind mode → kind.writes = Bool.false := by
  intro k x hlt1 _ hkx kind mode hacc
  have hk := inv.histSpec k x hkx
  cases hk with
  | emptySeg _ => rw [access_segment_iff] at hacc; simp at hacc
  | k17Gemm dst' pid' turn' rd' wr' _ hrd hwr _ =>
    rw [access_segment_iff] at hacc
    rcases hacc with ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, hmem⟩
    · rfl
    · have hc := (hwr _ hmem).2.1
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "C") hc)
  | initSlice dst' src' _ _ =>
    rw [g.access_init_sliceTransfer_iff] at hacc
    exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (g.sliceTransfer_src_region hacc.2.1))
  | relayWaitEv _ _ _ _ _ =>
    simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, rfl⟩ := hacc; rfl
  | relayMarkEv _ _ _ _ _ =>
    simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release,
      Bump.accesses, relayMarkWord, readyCell] at hacc
  | relayPutWaitEv _ _ _ _ _ =>
    simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire,
      relayMarkWord, readyCell] at hacc
  | k17WaitEv _ _ _ _ =>
    simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; obtain ⟨rfl, _, rfl⟩ := hacc; rfl
  | delivSlice dst' src' _ initIdx _ _ =>
    rw [g.access_delivered_sliceTransfer_iff] at hacc
    rcases hacc with ⟨rfl, hmem, rfl⟩ | ⟨rfl, heq, rfl⟩
    · rw [g.sliceCells_mem_iff] at hmem
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") hmem.2.1)
    · simp only [readyCell, Addr.mk.injEq, Space.global.injEq] at heq
      have hd : dst' = dst := Fin.ext heq.1.symm
      have hs : src' = src := Fin.ext heq.2.2.symm
      subst hd; subst hs
      have hsame := inv.delivUnique dst' src' idel k hdel ⟨initIdx, hkx⟩
      omega

/-- Helper: under `Inv`, every occurrence in `s.history` is add-only with respect to any
relay stream-order bookkeeping word `relayMarkWord dst src`. -/
private theorem hist_onlyAdds_relayMark {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) (dst src : Fin g.w) (j : Nat) :
    ∀ x ∈ s.history.take j, x.onlyAddsTo (.word (g.relayMarkWord dst src)) := by
  intro x hx
  have hxMem : x ∈ s.history := List.mem_of_mem_take hx
  obtain ⟨k, hk⟩ := List.getElem?_of_mem hxMem
  cases inv.histSpec k x hk with
  | emptySeg _ => intro q _ hmem; cases hmem
  | k17Gemm _ _ _ _ _ _ _ hwr _ =>
    intro q hq hmem
    cases Counter.word.inj hq
    exact (by decide : ("t07_relay_stream" : RegionName) ≠ "C") (hwr _ hmem).2.1
  | initSlice _ _ _ _ => trivial
  | relayWaitEv _ _ _ _ _ => trivial
  | relayMarkEv _ _ _ _ _ =>
    intro _; exact ⟨rfl, by intro h; cases h⟩
  | relayPutWaitEv _ _ _ _ _ => trivial
  | k17WaitEv _ _ _ _ => trivial
  | delivSlice d0 s0 _ _ _ _ =>
    refine ⟨fun b hb hcb => ?_, fun q hq heq => ?_⟩
    · rw [g.sliceTransfer_completion] at hb
      simp only [Option.mem_def, Option.some.injEq] at hb
      subst hb
      simp [relayMarkWord, readyCell] at hcb
    · rw [g.sliceTransfer_dst, g.sliceCells_mem_iff] at hq
      cases Counter.word.inj heq
      exact (by decide : ("t07_relay_stream" : RegionName) ≠ "A") hq.2.1

/-- Helper: build the signed B3(b) `CurrentStreamOrder.GuardedHistory` witnessing that
`await_forward` (`irw`) precedes `put_segment_signal` (`irs`) on `intranode_ag_stream`. -/
private def build_relay_guardedHistory (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {init : DistState} {sched : Schedule} {s : Config T07PC}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (hrun : Run (g.t07Launch w) ((g.t07Launch w).initial init) sched s)
    {dst src relay : Fin g.w} (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
    {irw irm irs : Nat} (h1 : irw < irm) (h2 : irm < irs)
    (hirw : s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
      ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩))
    (hirm : s.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
      ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩))
    (hirs : s.history[irs]? = some (Occurrence.issued (g.relayPutAgent src dst)
      ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩)) :
    CurrentStreamOrder.GuardedHistory (g.t07Launch w) (g.relayStreamUse src dst) (g.relayBook src dst)
      ((g.relayBook src dst).plan (g.relayStreamUse src dst)) s irs where
  source :=
    have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
    have hspec' := hpath ▸ hspec
    .pinned (order src dst hspec'.1 hspec'.2.1) (g.relayBook_valid src dst)
  initial := init
  schedule := sched
  run := hrun
  initialZero := by
    change (init.cell (g.relayMarkWord dst src)).readAs .nat = some 0
    rw [hinit.relayMarkInit dst src]; rfl
  completionAt := fun _ => irw
  releaseAt := fun _ => irm
  beforeRelease := fun _ _ => h1
  atCompletion := fun entry hentry => by
    simp only [CurrentStreamOrder.Bookkeeping.plan, relayBook, List.map_cons, List.map_nil,
      List.mem_singleton] at hentry
    subst hentry
    exact ⟨_, hirw, rfl⟩
  beforeWait := fun _ _ => h2
  atRelease := fun entry hentry => by
    simp only [CurrentStreamOrder.Bookkeeping.plan, relayBook, List.map_cons, List.map_nil,
      List.mem_singleton] at hentry
    subst hentry
    exact hirm
  atWait := hirs

/-- Data-race freedom from `Inv`: every conflicting pair is either on `.shmem` ready words
(`Mode.AtomicFor`), on same-rank GPU-atomic relay bookkeeping words (`Mode.AtomicFor`),
on unique disjoint `C` tiles (impossible), or ordered by `HB` via `hb_shmem_handoff`,
signed B3(b) `CurrentStreamOrder.sourceCompletion` (`same_rank_current_stream_order`),
and `hb_po`. -/
private theorem inv_drf (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {init : DistState} {sched : Schedule} {s : Config T07PC}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (hrun : Run (g.t07Launch w) ((g.t07Launch w).initial init) sched s)
    (inv : Inv g aIn bIn s) : ¬ DataRace (g.t07Launch w) s.history := by
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hi, hj, hax, hay, hwr, hnotAtom, hnoHB⟩
  have hready_shmem : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → p.region = "ready" →
      ∃ sm, mode = .shmem sm := by
    intro idx occ kind mode hidx hacc hreg
    cases inv.histSpec idx occ hidx with
    | emptySeg _ => rw [access_segment_iff] at hacc; simp at hacc
    | k17Gemm _ _ _ _ _ _ hrd hwr' _ =>
      rw [access_segment_iff] at hacc
      rcases hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · rcases (hrd p hm).2 with hA | hB
        · exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (hreg.symm.trans hA.1))
        · exact False.elim ((by decide : ("ready" : RegionName) ≠ "B") (hreg.symm.trans hB.1))
      · exact False.elim ((by decide : ("ready" : RegionName) ≠ "C") (hreg.symm.trans (hwr' p hm).2.1))
    | initSlice d0 s0 _ _ =>
      rw [g.access_init_sliceTransfer_iff] at hacc
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (hreg.symm.trans (g.sliceTransfer_src_region hacc.2.1)))
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc; exact ⟨.acquire, hacc.2.2⟩
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release,
        Bump.accesses, relayMarkWord] at hacc
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "t07_relay_stream") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire,
        relayMarkWord] at hacc
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "t07_relay_stream") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; exact ⟨.acquire, hacc.2.2⟩
    | delivSlice d0 s0 _ _ _ _ =>
      rw [g.access_delivered_sliceTransfer_iff] at hacc
      rcases hacc with ⟨_, hm, _⟩ | ⟨_, _, rfl⟩
      · rw [g.sliceCells_mem_iff] at hm
        exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (hreg.symm.trans hm.2.1))
      · exact ⟨.release, rfl⟩
  by_cases hpReady : p.region = "ready"
  · obtain ⟨sm1, rfl⟩ := hready_shmem hi hax hpReady
    obtain ⟨sm2, rfl⟩ := hready_shmem hj hay hpReady
    exact hnotAtom trivial
  have hmark_gpu : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → p.region = "t07_relay_stream" →
      (∃ mo, mode = .atomic .gpu mo) ∧ p.space = .global occ.owner.rankOf := by
    intro idx occ kind mode hidx hacc hreg
    cases inv.histSpec idx occ hidx with
    | emptySeg _ => rw [access_segment_iff] at hacc; simp at hacc
    | k17Gemm _ _ _ _ _ _ hrd hwr' _ =>
      rw [access_segment_iff] at hacc
      rcases hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · rcases (hrd p hm).2 with hA | hB
        · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "A") (hreg.symm.trans hA.1))
        · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "B") (hreg.symm.trans hB.1))
      · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "C") (hreg.symm.trans (hwr' p hm).2.1))
    | initSlice d0 s0 _ _ =>
      rw [g.access_init_sliceTransfer_iff] at hacc
      exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "A") (hreg.symm.trans (g.sliceTransfer_src_region hacc.2.1)))
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc
      exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | relayMarkEv d0 s0 _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release,
        Bump.accesses, relayMarkWord] at hacc
      exact ⟨⟨.release, hacc.2.2⟩, by rw [hacc.2.1]; rfl⟩
    | relayPutWaitEv d0 s0 _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire,
        relayMarkWord] at hacc
      exact ⟨⟨.acquire, hacc.2.2⟩, by rw [hacc.2.1]; rfl⟩
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc
      exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | delivSlice d0 s0 _ _ _ _ =>
      rw [g.access_delivered_sliceTransfer_iff] at hacc
      rcases hacc with ⟨_, hm, _⟩ | ⟨_, heq, _⟩
      · rw [g.sliceCells_mem_iff] at hm
        exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "A") (hreg.symm.trans hm.2.1))
      · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (hreg.symm.trans (congrArg Addr.region heq)))
  by_cases hpMark : p.region = "t07_relay_stream"
  · obtain ⟨⟨mo1, rfl⟩, hsp1⟩ := hmark_gpu hi hax hpMark
    obtain ⟨⟨mo2, rfl⟩, hsp2⟩ := hmark_gpu hj hay hpMark
    have hrank : x.owner.rankOf = y.owner.rankOf := Space.global.inj (hsp1.symm.trans hsp2)
    exact hnotAtom ⟨hrank, hrank⟩
  -- Now `p.region ≠ "ready"` and `p.region ≠ "t07_relay_stream"`. Any write to `p` is either `k17Gemm` (`p.region = "C"`) or `delivSlice` (`p ∈ sliceCells dst src`, `src ≠ dst`).
  have hwrite_class : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → kind.writes = Bool.true →
      (∃ dst pid turn rd wr, occ = .segment (g.k17Agent dst pid) rd wr ∧ p ∈ wr ∧
        turn < (g.shape dst).ctaTurns pid.val ∧
        (∀ q ∈ wr, q.space = .global dst.val ∧ (q.region, q.offset) ∈ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val turn))) ∨
      (∃ dst src initIdx, src ≠ dst ∧ occ = .delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initIdx ∧
        p ∈ g.sliceCells dst.val src.val) := by
    intro idx occ kind mode hidx hacc hkw
    cases inv.histSpec idx occ hidx with
    | emptySeg _ => rw [access_segment_iff] at hacc; simp at hacc
    | k17Gemm dst pid turn rd wr ht hrd hwr' _ =>
      rw [access_segment_iff] at hacc
      rcases hacc with ⟨rfl, _, _⟩ | ⟨rfl, _, hm⟩
      · cases hkw
      · exact Or.inl ⟨dst, pid, turn, rd, wr, rfl, hm, ht, hwr'⟩
    | initSlice _ _ _ _ =>
      rw [g.access_init_sliceTransfer_iff] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release,
        Bump.accesses, relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire,
        relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
    | delivSlice dst src hne initIdx _ _ =>
      rw [g.access_delivered_sliceTransfer_iff] at hacc
      rcases hacc with ⟨rfl, hm, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact Or.inr ⟨dst, src, initIdx, hne, rfl, hm⟩
      · exact False.elim (hpReady rfl)
  -- No occurrence ever READS `"C"`:
  have hno_read_C : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → p.region = "C" → kind.writes = Bool.true := by
    intro idx occ kind mode hidx hacc hregC
    cases inv.histSpec idx occ hidx with
    | emptySeg _ => rw [access_segment_iff] at hacc; simp at hacc
    | k17Gemm _ _ _ _ _ _ hrd _ _ =>
      rw [access_segment_iff] at hacc
      rcases hacc with ⟨rfl, _, hm⟩ | ⟨rfl, _, _⟩
      · rcases (hrd p hm).2 with hA | hB
        · exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hregC.symm.trans hA.1))
        · exact False.elim ((by decide : ("C" : RegionName) ≠ "B") (hregC.symm.trans hB.1))
      · rfl
    | initSlice d0 s0 _ _ =>
      rw [g.access_init_sliceTransfer_iff] at hacc
      exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hregC.symm.trans (g.sliceTransfer_src_region hacc.2.1)))
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨_, rfl, _⟩ := hacc; exact False.elim (hpReady rfl)
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release,
        Bump.accesses, relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire,
        relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; obtain ⟨_, rfl, _⟩ := hacc; exact False.elim (hpReady rfl)
    | delivSlice _ _ _ _ _ _ =>
      rw [g.access_delivered_sliceTransfer_iff] at hacc
      rcases hacc with ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ <;> rfl
  -- Helper: handle a delivery at `idxD` writing `p ∈ sliceCells dst src` (`src ≠ dst`) paired with any other occurrence `idxO` accessing `p`
  have hdeliv_pair : ∀ {idxD idxO : Nat} {occO : Occurrence} {kO : AccessKind} {mO : Mode}
      {dst src : Fin g.w} {initIdx : Nat},
      src ≠ dst →
      s.history[idxD]? = some (.delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initIdx) →
      p ∈ g.sliceCells dst.val src.val →
      s.history[idxO]? = some occO → occO.access p kO mO → idxD ≠ idxO →
      idxD < idxO ∧ HB (g.t07Launch w) s.history p idxD idxO := by
    intro idxD idxO occO kO mO dst src initIdx hne hD hpD hO haccO hneIdx
    have hD_at : g.DeliveredAt dst src s.history idxD := ⟨initIdx, hD⟩
    cases inv.histSpec idxO occO hO with
    | emptySeg _ => rw [access_segment_iff] at haccO; simp at haccO
    | k17Gemm dst' pid' turn' rd' wr' ht' hrd' hwr' hwaits' =>
      rw [access_segment_iff] at haccO
      rcases haccO with ⟨rfl, rfl, hm⟩ | ⟨rfl, rfl, hm⟩
      · have ⟨hsp, htrd⟩ := hrd' p hm
        rw [g.sliceCells_mem_iff] at hpD
        have hdEq : dst' = dst := Fin.ext (Space.global.inj (hsp.symm.trans hpD.1))
        subst hdEq
        rcases htrd with ⟨_, row, col, hoff, hlo, hhi, hM, hkK⟩ | hB
        · dsimp only [shape] at hoff hlo hhi hM hkK
          have hsrcEq : row / g.rows = src.val := by
            have hq : (row * g.K + col) / g.sliceSize = row / g.rows := by
              unfold sliceSize
              have hdiv1 : (row * g.K + col) / g.K = row := by
                rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hkK, Nat.zero_add]
              rw [Nat.mul_comm g.rows g.K, ← Nat.div_div_eq_div_mul, hdiv1]
            have hlo' := hpD.2.2.1; have hhi' := hpD.2.2.2
            rw [Nat.add_mul, one_mul] at hhi'
            rw [hoff] at hlo' hhi'
            have h1 : src.val ≤ (row * g.K + col) / g.sliceSize := (Nat.le_div_iff_mul_le g.posSlice).mpr hlo'
            have h2 : (row * g.K + col) / g.sliceSize < src.val + 1 := (Nat.div_lt_iff_lt_mul g.posSlice).mpr (by rw [Nat.add_mul, one_mul]; exact hhi')
            omega
          have htLt' := (g.shape dst').tile_lt_total pid'.isLt ht'
          have hcov' := (g.shape dst').tile_coverage htLt'
          have hqB := hcov'.2.2.2.2.2.2 row hlo hhi hM
          dsimp only [shape] at hqB
          rw [hsrcEq] at hqB
          obtain ⟨iw, hiw_lt, hiw⟩ := hwaits' src.val hqB.1 hqB.2
          generalize hew : Occurrence.issued (g.k17Agent dst' pid')
            ⟨g.k17Agent dst' pid', (g.shape dst').waitEvent src.val, .noValue⟩ = occW at hiw
          have hkw := inv.histSpec iw occW hiw
          cases hkw with
          | emptySeg _ => cases hew
          | k17Gemm _ _ _ _ _ _ _ _ _ => cases hew
          | delivSlice _ _ _ _ _ _ => cases hew
          | initSlice _ _ hne' _ =>
            exact False.elim (g.sliceWriter_ne_k17 hne' (Occurrence.issued.inj hew).1.symm)
          | relayWaitEv _ _ _ _ _ =>
            have ha := (Occurrence.issued.inj hew).1; simp [relayWaitAgent, k17Agent] at ha
          | relayMarkEv _ _ _ _ _ =>
            have ha := (Occurrence.issued.inj hew).1; simp [relayWaitAgent, k17Agent] at ha
          | relayPutWaitEv _ _ _ _ _ =>
            have ha := (Occurrence.issued.inj hew).1; simp [relayPutAgent, k17Agent] at ha
          | k17WaitEv d2 p2 q' hpub' =>
            have ⟨ha, hev⟩ := Occurrence.issued.inj hew
            have hd2 : d2 = dst' := Fin.ext (by simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq] at ha; exact ha.1.symm)
            subst hd2
            have hq' : q' = src := by
              have hwe := congrArg Emission.event hev
              simp only [Shape.waitEvent, Event.wait.injEq, Counter.word.injEq, Addr.mk.injEq] at hwe
              exact Fin.ext hwe.1.2.2.symm
            subst hq'
            obtain ⟨idel, hidel_lt, hidel⟩ := hpub' hne
            have hsame : idel = idxD := inv.delivUnique d2 q' idel idxD hidel hD_at
            subst hsame
            have hhb1 : HB (g.t07Launch w) s.history p idel iw :=
              RelayOrder.hb_shmem_handoff rfl hD (g.sliceTransfer_completion d2 q') (hew ▸ hiw) hidel_lt
                (g.no_write_ready_after_deliv inv hD_at)
            have hhb2 : HB (g.t07Launch w) s.history p iw idxO :=
              RelayOrder.hb_po (hew ▸ hiw) hO hiw_lt rfl rfl
            exact ⟨lt_trans hidel_lt hiw_lt, hhb1.trans hhb2⟩
        · exact False.elim ((by decide : ("A" : RegionName) ≠ "B") (hpD.2.1.symm.trans hB.1))
      · rw [g.sliceCells_mem_iff] at hpD
        exact False.elim ((by decide : ("A" : RegionName) ≠ "C") (hpD.2.1.symm.trans (hwr' p hm).2.1))
    | initSlice d0 s0 hne0 hrelW =>
      rw [g.access_init_sliceTransfer_iff] at haccO
      obtain ⟨rfl, hm, rfl⟩ := haccO
      unfold sliceTransfer at hm
      split at hm <;> rename_i hp0
      · rename_i relay
        have heq : dst = relay ∧ src = s0 := by
          by_contra hne'
          have hne'' : dst.val ≠ relay.val ∨ src.val ≠ s0.val := by
            by_contra h; push Not at h; exact hne' ⟨Fin.ext h.1, Fin.ext h.2⟩
          exact g.sliceCells_disjoint hne'' hpD hm
        obtain ⟨rfl, rfl⟩ := heq
        obtain ⟨irw, irm, irs, hlt_wm, hlt_ms, hlt_so, hirw, hirm, hirs⟩ := hrelW dst hp0
        generalize herw : Occurrence.issued (g.relayWaitAgent src d0)
          ⟨g.relayWaitAgent src d0, .wait (.word (g.readyCell dst.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ = occRW at hirw
        have hkrw := inv.histSpec irw occRW hirw
        cases hkrw with
        | emptySeg _ => cases herw
        | k17Gemm _ _ _ _ _ _ _ _ _ => cases herw
        | delivSlice _ _ _ _ _ _ => cases herw
        | initSlice _ _ _ _ =>
          have hev := congrArg Emission.event (Occurrence.issued.inj herw).2
          cases hev
        | relayMarkEv _ _ _ _ _ =>
          have hev := congrArg Emission.event (Occurrence.issued.inj herw).2
          simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at hev
        | relayPutWaitEv _ _ _ _ _ =>
          have ha := (Occurrence.issued.inj herw).1; simp [relayWaitAgent, relayPutAgent] at ha
        | k17WaitEv _ _ _ _ =>
          have ha := (Occurrence.issued.inj herw).1; simp [relayWaitAgent, k17Agent] at ha
        | relayWaitEv d1 s1 rel1 hp1 hdel1 =>
          have hev := congrArg Emission.event (Occurrence.issued.inj herw).2
          simp only [Event.wait.injEq, Counter.word.injEq, readyCell, Addr.mk.injEq, Space.global.injEq] at hev
          have hrel_eq : rel1 = dst ∧ s1 = src := ⟨Fin.ext hev.1.1.symm, Fin.ext hev.1.2.2.symm⟩
          obtain ⟨rfl, rfl⟩ := hrel_eq
          obtain ⟨idel, hidel_lt, hidel⟩ := hdel1
          have hsame : idel = idxD := inv.delivUnique rel1 s1 idel idxD hidel hD_at
          subst hsame
          have hhb1 : HB (g.t07Launch w) s.history p idel irw :=
            RelayOrder.hb_shmem_handoff rfl hD (g.sliceTransfer_completion rel1 s1) (herw ▸ hirw) hidel_lt
              (g.no_write_ready_after_deliv inv hD_at)
          let hgh := g.build_relay_guardedHistory w hinit order hrun hp0 hlt_wm hlt_ms (herw ▸ hirw) hirm hirs
          have hhb2 : HB (g.t07Launch w) s.history p irw irs :=
            CurrentStreamOrder.sourceCompletion (g.relayStreamUse s1 d0) (g.relayBook s1 d0)
              ((g.relayBook s1 d0).plan (g.relayStreamUse s1 d0)) hgh
              (g.hist_onlyAdds_relayMark inv d0 s1 irs) p (g.relayWaitAgent s1 d0) (by simp [relayBook])
          have hhb3 : HB (g.t07Launch w) s.history p irs idxO :=
            RelayOrder.hb_po hirs hO hlt_so rfl
              (by have hspec := RelayOrder.writerPath_spec g.posL d0 s1 g.sliceSize; rw [hp0] at hspec
                  rw [g.sliceWriter_relayed hspec.1 hspec.2.1]; rfl)
          exact ⟨lt_trans (lt_trans (lt_trans hidel_lt hlt_wm) hlt_ms) hlt_so, (hhb1.trans hhb2).trans hhb3⟩
      · have hne' : dst.val ≠ s0.val ∨ src.val ≠ s0.val := by
          by_contra h; push Not at h; exact hne (Fin.ext (h.2.trans h.1.symm))
        exact False.elim (g.sliceCells_disjoint hne' hpD hm)
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "ready") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release,
        Bump.accesses, relayMarkWord] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "t07_relay_stream") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire,
        relayMarkWord] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "t07_relay_stream") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "ready") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | delivSlice d0 s0 hne0 initIdx0 _ _ =>
      rw [g.access_delivered_sliceTransfer_iff] at haccO
      rcases haccO with ⟨_, hm, _⟩ | ⟨_, heq, _⟩
      · have heqDS : d0 = dst ∧ s0 = src := by
          by_contra hne'
          have hne'' : d0.val ≠ dst.val ∨ s0.val ≠ src.val := by
            by_contra h; push Not at h; exact hne' ⟨Fin.ext h.1, Fin.ext h.2⟩
          exact g.sliceCells_disjoint hne'' hm hpD
        obtain ⟨rfl, rfl⟩ := heqDS
        exact False.elim (hneIdx (inv.delivUnique d0 s0 idxD idxO hD_at ⟨initIdx0, hO⟩))
      · rw [g.sliceCells_mem_iff] at hpD
        exact False.elim ((by decide : ("A" : RegionName) ≠ "ready") (hpD.2.1.symm.trans (congrArg Addr.region heq)))
  -- Dispatch on which side (`i` or `j`) writes `p`:
  rcases hwr with hkw | hkw'
  · rcases hwrite_class hi hax hkw with ⟨dst1, pid1, t1, rd1, wr1, rfl, hp1, ht1, hw1⟩ | ⟨dst1, src1, init1, hne1, rfl, hp1⟩
    · have hpC : p.region = "C" := (hw1 p hp1).2.1
      have hkw2 := hno_read_C hj hay hpC
      rcases hwrite_class hj hay hkw2 with ⟨dst2, pid2, t2, rd2, wr2, rfl, hp2, ht2, hw2⟩ | ⟨dst2, src2, _, _, _, hp2⟩
      · have hdEq : dst1 = dst2 := Fin.ext (Space.global.inj ((hw1 p hp1).1.symm.trans (hw2 p hp2).1))
        subst hdEq
        have heq := inv.k17WriteUnique dst1 pid1 pid2 t1 t2 i j rd1 wr1 rd2 wr2 p hi hj hp1 hp2 hw1 hw2 ht1 ht2
        omega
      · rw [g.sliceCells_mem_iff] at hp2
        exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hpC.symm.trans hp2.2.1))
    · obtain ⟨_, hhb⟩ := hdeliv_pair hne1 hi hp1 hj hay (Nat.ne_of_lt hij)
      exact hnoHB hhb
  · rcases hwrite_class hj hay hkw' with ⟨dst2, pid2, t2, rd2, wr2, rfl, hp2, ht2, hw2⟩ | ⟨dst2, src2, init2, hne2, rfl, hp2⟩
    · have hpC : p.region = "C" := (hw2 p hp2).2.1
      have hkw1 := hno_read_C hi hax hpC
      rcases hwrite_class hi hax hkw1 with ⟨dst1, pid1, t1, rd1, wr1, rfl, hp1, ht1, hw1⟩ | ⟨dst1, src1, _, _, _, hp1⟩
      · have hdEq : dst1 = dst2 := Fin.ext (Space.global.inj ((hw1 p hp1).1.symm.trans (hw2 p hp2).1))
        subst hdEq
        have heq := inv.k17WriteUnique dst1 pid1 pid2 t1 t2 i j rd1 wr1 rd2 wr2 p hi hj hp1 hp2 hw1 hw2 ht1 ht2
        omega
      · rw [g.sliceCells_mem_iff] at hp1
        exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hpC.symm.trans hp1.2.1))
    · obtain ⟨hlt, _⟩ := hdeliv_pair hne2 hj hp2 hi hax (Nat.ne_of_gt hij)
      omega

/-- Data-race freedom across all schedules from any `InitData` state, given signed B3(b)
`RelayStreamOrder` (`same_rank_current_stream_order`) for `await_forward` → `put_segment_signal`
on `intranode_ag_stream`. -/
theorem t07_drf (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) : DRF (g.t07Launch w) init := by
  intro sched final hrun
  exact g.inv_drf w hinit order hrun (g.run_inv w (g.init_inv w hinit) hrun)

/-- Helper: any `Inv` configuration has no `Fault`. -/
private theorem inv_no_fault (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) : ¬ Fault (g.t07Launch w) s := by
  rintro (⟨a, cur, hpc, hnostep, hcur⟩ | ⟨o, ho, hpf⟩)
  · -- Case 1: agent `a` has cursor `cur` with no step
    have hacc_global : ∀ p : Addr, (∃ r, p.space = .global r) →
        (p.space = .global a.rankOf ∨ p.region = "A" ∨ p.region = "ready") →
        AccessibleAt (g.t07Launch w).symm a p := by
      intro p ⟨r, hr⟩ hloc
      cases p with | mk sp reg off =>
      dsimp only at hr hloc; subst hr
      rcases hloc with hsp | hA | hR
      · cases Space.global.inj hsp; simp [AccessibleAt, Accessible, t07Launch]
      · simp [AccessibleAt, Accessible, t07Launch, hA]
      · simp [AccessibleAt, Accessible, t07Launch, hR]
    -- Helper: stepping a noopSegment always succeeds!
    have hnoop_step : ∀ (pc0 : T07PC), cur = .ready pc0 →
        ((g.t07Launch w).program a).segment pc0 = noopSegment a → False := by
      intro pc0 rfl hseg
      apply hnostep
      refine ⟨_, step.segment hpc hseg.symm rfl ?_ rfl⟩
      intro p hp; simp [noopSegment] at hp
    -- Helper: firing a blocking initiate always succeeds when src is not in flight!
    have hinit_step : ∀ (tr : Transfer) (k : List (Option MemCell) → T07PC),
        cur = .waiting ⟨a, .initiate tr, .noValue⟩ [] k →
        tr.nbi = Bool.false →
        tr.src.length = tr.dst.length →
        (∀ p ∈ tr.src, (∃ r, p.space = .global r) ∧ p.region = "A" ∧ ¬ InFlight s.trace p) → False := by
      intro tr k rfl hnbi hlen hsrc
      have hfg : FireGroup (g.t07Launch w) a s.toMachine [⟨a, .initiate tr, .noValue⟩]
          ⟨s.mem, s.history ++ [.issued a ⟨a, .initiate tr, .noValue⟩],
            ⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending⟩
          [none] := by
        refine FireGroup.cons ?_ ?_ (not_pendingFence_of_initiate rfl) (Fire.initiate a tr hlen) (FireGroup.nil _)
        · intro _ p _ hm; simp only [Event.accesses, hnbi, Bool.false_eq_true, ↓reduceIte, List.mem_map, Prod.mk.injEq] at hm
          obtain ⟨q, hq, _, rfl, _⟩ := hm
          obtain ⟨⟨r, hr⟩, hreg, _⟩ := hsrc q hq
          simp only [AccessibleAt, Accessible, hr, t07Launch, hreg]; exact ⟨trivial, Or.inr rfl⟩
        · intro _ p _ hm; simp only [Event.accesses, hnbi, Bool.false_eq_true, ↓reduceIte, List.mem_map, Prod.mk.injEq] at hm
          obtain ⟨q, hq, _, rfl, _⟩ := hm
          exact (hsrc q hq).2.2
      exact hnostep ⟨_, step.fire hpc (by intro x hx; simp at hx; subst hx; exact agent_within_refl a) hfg⟩
    -- Helper: waiting on `readyCell r src` either fires (if `= value`) or is `BlockedGroup` (if `= 0`)!
    have hwait_ok : ∀ (r src : Nat) (k : List (Option MemCell) → T07PC),
        cur = .waiting ⟨a, .wait (.word (g.readyCell r src)) .eq g.value (.shmem .acquire), .noValue⟩ [] k →
        (s.mem.cell (g.readyCell r src) = MemCell.of .nat g.value ∨
         s.mem.cell (g.readyCell r src) = MemCell.of .nat 0) → False := by
      intro r src k hcurEq hcell
      subst hcurEq
      rcases hcell with hval | hzero
      · have hfg : FireGroup (g.t07Launch w) a s.toMachine
            [⟨a, .wait (.word (g.readyCell r src)) .eq g.value (.shmem .acquire), .noValue⟩]
            ⟨s.mem, s.history ++ [.issued a ⟨a, .wait (.word (g.readyCell r src)) .eq g.value (.shmem .acquire), .noValue⟩], s.pending⟩
            [some (MemCell.of .nat g.value)] := by
          refine FireGroup.cons ?_ ?_ (not_pendingFence_of_wait rfl)
            (Fire.wait a (.word (g.readyCell r src)) .eq g.value (.shmem .acquire) g.value
              (by change (s.mem.cell (g.readyCell r src)).readAs .nat = some g.value; rw [hval]; rfl) rfl)
            (FireGroup.nil _)
          · intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
            exact ⟨trivial, Or.inr (by simp [t07Launch, readyCell])⟩
          · intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
            exact g.not_inFlight_of_region_ne_A inv (by simp [readyCell])
        exact hnostep ⟨_, step.fire hpc (by intro x hx; simp at hx; subst hx; exact agent_within_refl a) hfg⟩
      · apply hcur
        refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_refl a,
          [], _, [], s.toMachine, [], rfl, FireGroup.nil _, ?_, ?_, Or.inr ⟨.word (g.readyCell r src), .eq, g.value, .shmem .acquire, 0, rfl, rfl, ?_, ?_⟩⟩
        · intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨trivial, Or.inr (by simp [t07Launch, readyCell])⟩
        · intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact g.not_inFlight_of_region_ne_A inv (by simp [readyCell])
        · change (s.mem.cell (g.readyCell r src)).readAs .nat = some 0; rw [hzero]; rfl
        · have := g.valPos; simp [Cmp.holds]; omega
    cases hcls : g.classifyAgent a with
    | idle => rw [inv.idlePC a hcls] at hpc; cases hpc
    | k18 src i =>
      have ha : a = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
      subst ha
      let dst := g.k18Dst src i
      have hne : src ≠ dst := by
        have hav := Routing.avoids_home_node g.posL src i
        intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
      have hpath := g.k18Dst_path src i
      have hw_eq := g.sliceWriter_k18 src i
      have hwc := inv.writerCtrl dst src hne
      cases hwc with
      | k18Before i' hp' hw' hpc' _ _ =>
        have hi_eq : i' = i := by
          have := hw'.symm.trans hw_eq
          simp only [k18Agent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at this
          exact Fin.ext this.2.1
        subst hi_eq
        rcases hpc' with hst | hwt
        · rw [hst] at hpc; exact hnoop_step .k18Start (Option.some.inj hpc).symm (by simp [t07Launch, hcls, k18Program])
        · rw [hwt] at hpc
          apply hinit_step (g.sliceTransfer dst src) _ (Option.some.inj hpc).symm (g.sliceTransfer_nbi dst src) (g.sliceTransfer_len dst src)
          intro p hp
          have hsrc_eq : (g.sliceTransfer dst src).src = g.sliceCells src.val src.val := by
            unfold sliceTransfer; rw [hpath]; rfl
          rw [hsrc_eq] at hp
          have hmem := (g.sliceCells_mem_iff src.val src.val p).mp hp
          exact ⟨⟨src.val, hmem.1⟩, hmem.2.1, g.not_inFlight_of_delivered inv (Or.inl rfl) hp⟩
      | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
      | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
      | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
      | afterInit hvp _ =>
        rw [hpath, hw_eq] at hvp
        rcases hvp with hdone | hnone
        · rw [hdone] at hpc; exact hnoop_step .k18Done (Option.some.inj hpc).symm (by simp [t07Launch, hcls, k18Program])
        · rw [hnone] at hpc; cases hpc
    | intra src dst hnode hne =>
      have ha : a = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
      subst ha
      have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra := by
        simp [RelayOrder.writerPath, hnode]; exact hne
      have hw_eq := g.sliceWriter_directIntra hnode hne
      cases inv.writerCtrl dst src hne with
      | intraBefore hp' hpc' _ _ =>
        rcases hpc' with hst | hwt
        · rw [hst] at hpc; exact hnoop_step .intraStart (Option.some.inj hpc).symm (by simp [t07Launch, hcls, intraProgram])
        · rw [hwt] at hpc
          apply hinit_step (g.sliceTransfer dst src) _ (Option.some.inj hpc).symm (g.sliceTransfer_nbi dst src) (g.sliceTransfer_len dst src)
          intro p hp
          have hsrc_eq : (g.sliceTransfer dst src).src = g.sliceCells src.val src.val := by
            unfold sliceTransfer; rw [hpath]; rfl
          rw [hsrc_eq] at hp
          have hmem := (g.sliceCells_mem_iff src.val src.val p).mp hp
          exact ⟨⟨src.val, hmem.1⟩, hmem.2.1, g.not_inFlight_of_delivered inv (Or.inl rfl) hp⟩
      | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
      | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
      | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
      | afterInit hvp _ =>
        rw [hpath, hw_eq] at hvp
        rcases hvp with hdone | hnone
        · rw [hdone] at hpc; exact hnoop_step .intraDone (Option.some.inj hpc).symm (by simp [t07Launch, hcls, intraProgram])
        · rw [hnone] at hpc; cases hpc
    | relayWait src dst hnode hloc =>
      have ha : a = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
      subst ha
      have hne : src ≠ dst := fun h => hnode (by rw [h])
      let relay := RelayOrder.relayRank g.n g.l g.posL dst src
      have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
        simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
      have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
      rw [hpath] at hspec
      have hrel_ne_src : src ≠ relay := Ne.symm hspec.2.2.2.2.2.1
      cases inv.relayWaitCtrl dst src relay hpath with
      | beforeWait hpc' _ =>
        rcases hpc' with hst | hwt
        · rw [hst] at hpc; exact hnoop_step .relayWait (Option.some.inj hpc).symm (by simp [t07Launch, hcls, relayWaitProgram])
        · rw [hwt] at hpc
          apply hwait_ok relay.val src.val _ (Option.some.inj hpc).symm
          by_cases hd : g.SliceDelivered relay src s.history
          · exact Or.inl ((inv.sliceMem relay src hrel_ne_src).1 hd).1
          · exact Or.inr ((inv.sliceMem relay src hrel_ne_src).2 hd)
      | beforeMark hpc' _ _ hm0 =>
        rcases hpc' with hst | hwt
        · rw [hst] at hpc; exact hnoop_step .relayMark (Option.some.inj hpc).symm (by simp [t07Launch, hcls, relayWaitProgram])
        · rw [hwt] at hpc; cases Option.some.inj hpc
          have hfg : FireGroup (g.t07Launch w) (g.relayWaitAgent src dst) s.toMachine
              [⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩]
              ⟨w.put s.mem (g.relayMarkWord dst src) (MemCell.of .nat 1),
                s.history ++ [.issued (g.relayWaitAgent src dst) ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩],
                s.pending⟩
              [some (MemCell.of .nat 0)] := by
            refine FireGroup.cons ?_ ?_ (by simp [PendingFence, relayBook, CurrentStreamOrder.Bookkeeping.release])
              (Fire.bump (g.relayWaitAgent src dst) ⟨.word (g.relayMarkWord dst src), .add, 1, .atomic .gpu .release⟩ 0
                (fun _ => by change (s.mem.cell (g.relayMarkWord dst src)).readAs .nat = some 0; rw [hm0]; rfl))
              (FireGroup.nil _)
            · intro _ p _ hm; simp [Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release, Bump.accesses] at hm
              obtain ⟨_, rfl, _⟩ := hm; exact ⟨trivial, Or.inl rfl⟩
            · intro _ p _ hm; simp [Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.release, Bump.accesses] at hm
              obtain ⟨_, rfl, _⟩ := hm; exact g.not_inFlight_of_region_ne_A inv (by simp [relayMarkWord])
          exact hnostep ⟨_, step.fire hwt (by intro x hx; simp at hx; subst hx; exact agent_within_refl _) hfg⟩
      | afterMark hpc' _ _ _ =>
        rcases hpc' with hdone | hnone
        · rw [hdone] at hpc; exact hnoop_step .relayWaitDone (Option.some.inj hpc).symm (by simp [t07Launch, hcls, relayWaitProgram])
        · rw [hnone] at hpc; cases hpc
    | relayPut src dst hnode hloc =>
      have ha : a = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
      subst ha
      have hne : src ≠ dst := fun h => hnode (by rw [h])
      let relay := RelayOrder.relayRank g.n g.l g.posL dst src
      have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
        simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
      have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
      rw [hpath] at hspec
      have hw_eq := g.sliceWriter_relayed hnode hloc
      cases inv.writerCtrl dst src hne with
      | relayBeforePutWait r' hp' hpc' _ _ =>
        have hr' : r' = relay := by rw [hpath] at hp'; cases hp'; rfl
        subst hr'
        rcases hpc' with hst | hwt
        · rw [hst] at hpc; exact hnoop_step .relayPutWait (Option.some.inj hpc).symm (by simp [t07Launch, hcls, relayPutProgram])
        · rw [hwt] at hpc; cases Option.some.inj hpc
          have hmarkVal : s.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat 1 ∨
              s.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat 0 := by
            cases inv.relayWaitCtrl dst src relay hpath with
            | beforeWait _ hm0 => exact Or.inr hm0
            | beforeMark _ _ _ hm0 => exact Or.inr hm0
            | afterMark _ _ _ hm1 => exact Or.inl hm1
          rcases hmarkVal with hm1 | hm0
          · have hfg : FireGroup (g.t07Launch w) (g.relayPutAgent src dst) s.toMachine
                [⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩]
                ⟨s.mem, s.history ++ [.issued (g.relayPutAgent src dst) ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩], s.pending⟩
                [some (MemCell.of .nat 1)] := by
              refine FireGroup.cons ?_ ?_ (by simp [PendingFence, relayBook, CurrentStreamOrder.Bookkeeping.acquire])
                (Fire.wait (g.relayPutAgent src dst) (.word (g.relayMarkWord dst src)) .ge 1 (.atomic .gpu .acquire) 1
                  (by change (s.mem.cell (g.relayMarkWord dst src)).readAs .nat = some 1; rw [hm1]; rfl) (le_refl _))
                (FireGroup.nil _)
              · intro _ p _ hm; simp [Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hm
                obtain ⟨_, rfl, _⟩ := hm; exact ⟨trivial, Or.inl rfl⟩
              · intro _ p _ hm; simp [Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hm
                obtain ⟨_, rfl, _⟩ := hm; exact g.not_inFlight_of_region_ne_A inv (by simp [relayMarkWord])
            exact hnostep ⟨_, step.fire hwt (by intro x hx; simp at hx; subst hx; exact agent_within_refl _) hfg⟩
          · apply hcur
            refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_refl _,
              [], _, [], s.toMachine, [], rfl, FireGroup.nil _, ?_, ?_,
              Or.inr ⟨.word (g.relayMarkWord dst src), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, ?_, ?_⟩⟩
            · intro _ p _ hm; simp [Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hm
              obtain ⟨_, rfl, _⟩ := hm; exact ⟨trivial, Or.inl rfl⟩
            · intro _ p _ hm; simp [Event.accesses, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hm
              obtain ⟨_, rfl, _⟩ := hm; exact g.not_inFlight_of_region_ne_A inv (by simp [relayMarkWord])
            · change (s.mem.cell (g.relayMarkWord dst src)).readAs .nat = some 0; rw [hm0]; rfl
            · simp [Cmp.holds]
      | relayBeforePut r' hp' hpc' _ hrelDeliv _ _ =>
        have hr' : r' = relay := by rw [hpath] at hp'; cases hp'; rfl
        subst hr'
        rcases hpc' with hst | hwt
        · rw [hst] at hpc; exact hnoop_step .relayPut (Option.some.inj hpc).symm (by simp [t07Launch, hcls, relayPutProgram])
        · rw [hwt] at hpc
          apply hinit_step (g.sliceTransfer dst src) _ (Option.some.inj hpc).symm (g.sliceTransfer_nbi dst src) (g.sliceTransfer_len dst src)
          intro p hp
          have hsrc_eq : (g.sliceTransfer dst src).src = g.sliceCells relay.val src.val := by
            unfold sliceTransfer; rw [hpath]; rfl
          rw [hsrc_eq] at hp
          have hmem := (g.sliceCells_mem_iff relay.val src.val p).mp hp
          exact ⟨⟨relay.val, hmem.1⟩, hmem.2.1, g.not_inFlight_of_delivered inv (Or.inr hrelDeliv) hp⟩
      | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
      | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
      | afterInit hvp _ =>
        rw [hpath, hw_eq] at hvp
        rcases hvp with hdone | hnone
        · rw [hdone] at hpc; exact hnoop_step .relayPutDone (Option.some.inj hpc).symm (by simp [t07Launch, hcls, relayPutProgram])
        · rw [hnone] at hpc; cases hpc
    | k17 dst pid =>
      have ha : a = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
      subst ha
      let cfg := g.shape dst
      cases inv.k17Ctrl dst pid with
      | atStart hp0 hgd _ =>
        rw [hp0] at hpc; cases Option.some.inj hpc
        obtain ⟨cut, hprep, _, hcut_empty, _, _⟩ :=
          cfg.prepare_start (a := g.k17Agent dst pid) rfl rfl (s.mem.view (g.k17Agent dst pid))
            pid.val hgd.1 pid.isLt hgd.2.1 hgd.2.2.1 hgd.2.2.2
        have hprepLoc : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start s.mem = some cut := by
          dsimp only [cfg] at hprep
          simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
          exact hprep
        have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start s.mem = some s.mem := rfl
        have harg : ((g.shape dst).k17Args (g.k17Agent dst pid)).agent = g.k17Agent dst pid := rfl
        have hrun : (((g.t07Launch w).program (g.k17Agent dst pid)).segment .k17Start).run s.mem =
            some (s.mem.setView (g.k17Agent dst pid) cut.evaluated.state) := by
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            bind, Option.bind_some]
          rw [Segment.ofStmts_run_view, Cursor.prepare_code_runs hprep (show cfg.body.start.enter _ = some _ by rfl)]
          rfl
        apply hnostep
        refine ⟨_, step.segment hp0 rfl (by simp [t07Launch, hcls, k17Program]) ?_ hrun⟩
        intro p hp
        have hf := hcut_empty (s.mem.view (g.k17Agent dst pid))
        simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
          Segment.ofStmts, hf, Set.mem_empty_iff_false] at hp
        simp at hp
      | waitingAt turn q ht _ hhi hp0 _ _ _ _ =>
        rw [hp0] at hpc
        have hcov := cfg.tile_coverage (cfg.tile_lt_total pid.isLt ht)
        have hqLt : q < g.w := lt_of_le_of_lt hhi hcov.2.2.2.2.2.1
        apply hwait_ok dst.val q _ (Option.some.inj hpc).symm
        by_cases heq : (⟨q, hqLt⟩ : Fin g.w) = dst
        · left; have : q = dst.val := congrArg Fin.val heq; subst this; exact inv.readySelf dst
        · by_cases hd : g.SliceDelivered dst ⟨q, hqLt⟩ s.history
          · exact Or.inl ((inv.sliceMem dst ⟨q, hqLt⟩ heq).1 hd).1
          · exact Or.inr ((inv.sliceMem dst ⟨q, hqLt⟩ heq).2 hd)
      | readyAfterWait turn q ht hlo hhi hp0 hwr hpw _ _ =>
        rw [hp0] at hpc; cases Option.some.inj hpc
        have hgd : g.k17WaitGuard dst pid.val turn q (some (MemCell.of .nat g.value)) (s.mem.view (g.k17Agent dst pid)) :=
          ⟨ht, hhi, rfl, hwr⟩
        by_cases hqLt : q < cfg.rankEnd (cfg.tileId pid.val turn)
        · obtain ⟨cut, hprep, _, hcut_empty, _, _⟩ :=
            cfg.prepare_next_wait (a := g.k17Agent dst pid) rfl rfl (s.mem.view (g.k17Agent dst pid))
              pid.val turn q pid.isLt ht hqLt hwr
          have hprepLoc : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn q) s.mem = some cut := by
            dsimp only [cfg] at hprep
            simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
            exact hprep
          let sEnt := (s.mem.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
          have hres_eq := resumedCursor_eq g dst pid.val turn q
          have hent : ((g.shape dst).resumedCursor pid.val turn q).enter (s.mem.view (g.k17Agent dst pid)) = some sEnt := by
            rw [hres_eq]; unfold Cursor.enter
            simp only [Shape.waitCursor, TileShape.product, List.range_one, List.mapM_cons, List.mapM_nil,
              List.lookup, beq_self_eq_true, sEnt]; rfl
          have harg : ((g.shape dst).k17Args (g.k17Agent dst pid)).agent = g.k17Agent dst pid := rfl
          have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn q) s.mem =
              some (s.mem.setView (g.k17Agent dst pid) sEnt) := by
            have hretSome : ((g.shape dst).resumedCursor pid.val turn q).returned.isNone = Bool.false := by rw [hres_eq]; rfl
            dsimp only [enterDist, Shape.k17Args]
            rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent, Option.bind_some, pure]
          have hvs : (s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid) = sEnt :=
            view_setView_of_enter (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem hent
          have hrun : (((g.t07Launch w).program (g.k17Agent dst pid)).segment (.k17Wait turn q (some (MemCell.of .nat g.value)))).run s.mem =
              some ((s.mem.setView (g.k17Agent dst pid) sEnt).setView (g.k17Agent dst pid) cut.evaluated.state) := by
            simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
              bind, Option.bind_some]
            rw [Segment.ofStmts_run_view, hvs, Cursor.prepare_code_runs hprep hent]
            rfl
          apply hnostep
          refine ⟨_, step.segment hp0 rfl (by simp [t07Launch, hcls, k17Program]) ?_ hrun⟩
          intro p hp
          have hf := hcut_empty ((s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid))
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            Segment.ofStmts, hf, Set.mem_empty_iff_false] at hp
          simp at hp
        · have hqEq : q = cfg.rankEnd (cfg.tileId pid.val turn) := by dsimp only [cfg] at *; omega
          subst hqEq
          let t := cfg.tileId pid.val turn
          have htLt : t < g.total := cfg.tile_lt_total pid.isLt ht
          have hcov := cfg.tile_coverage htLt
          obtain ⟨cut, hprep, hent, hfoot_rd, hfoot_wr, _, _, _⟩ :=
            cfg.prepare_turn_finish (a := g.k17Agent dst pid) rfl rfl (s.mem.view (g.k17Agent dst pid))
              pid.val turn pid.isLt ht hwr
          have hprepLoc : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))) s.mem = some cut := by
            dsimp only [cfg] at hprep ⊢
            simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
            exact hprep
          let sEnt := (s.mem.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
          have hres_eq := resumedCursor_eq g dst pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))
          have harg : ((g.shape dst).k17Args (g.k17Agent dst pid)).agent = g.k17Agent dst pid := rfl
          have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) ((g.shape dst).resumedCursor pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))) s.mem =
              some (s.mem.setView (g.k17Agent dst pid) sEnt) := by
            have hretSome : ((g.shape dst).resumedCursor pid.val turn (cfg.rankEnd (cfg.tileId pid.val turn))).returned.isNone = Bool.false := by rw [hres_eq]; rfl
            dsimp only [enterDist, Shape.k17Args]
            dsimp only [t, cfg] at hretSome hent ⊢
            rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent, Option.bind_some, pure, sEnt]; rfl
          have hvs : (s.mem.setView (g.k17Agent dst pid) sEnt).view (g.k17Agent dst pid) = sEnt :=
            view_setView_of_enter (c := ⟨dst.val, [pid.val, 2]⟩) rfl s.mem hent
          have hcode_runs : stepStmts cut.evaluated.code sEnt = some cut.evaluated.state :=
            Cursor.prepare_code_runs hprep hent
          have hrun : (((g.t07Launch w).program (g.k17Agent dst pid)).segment (.k17Wait turn (cfg.rankEnd (cfg.tileId pid.val turn)) (some (MemCell.of .nat g.value)))).run s.mem =
              some ((s.mem.setView (g.k17Agent dst pid) sEnt).setView (g.k17Agent dst pid) cut.evaluated.state) := by
            simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
              bind, Option.bind_some]
            rw [Segment.ofStmts_run_view, hvs, hcode_runs]
            rfl
          apply hnostep
          refine ⟨_, step.segment hp0 rfl (by simp [t07Launch, hcls, k17Program]) ?_ hrun⟩
          intro p hp
          simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
            Segment.ofStmts, hvs, Set.mem_union] at hp
          rcases hp with ⟨⟨reg, off⟩, hmem, rfl⟩ | ⟨⟨reg, off⟩, hmem, rfl⟩
          · rcases hfoot_rd hmem with ⟨rfl, row, col, hoff, hlo, hhi, hM, hkK⟩ | ⟨rfl, _⟩
            · dsimp only [cfg, shape] at hoff hlo hhi hM hkK
              rw [viewName_address_plain (g.k17Agent dst pid) "A" off (by decide)]
              refine ⟨by simp [AccessibleAt, Accessible, t07Launch, k17Agent], ?_⟩
              have hqLt : row / g.rows < g.w := (Nat.div_lt_iff_lt_mul g.posRows).mpr hM
              have hqB := hcov.2.2.2.2.2.2 row hlo hhi hM
              have hpubQ := g.k17Waited_implies_published inv (q := ⟨row / g.rows, hqLt⟩) (hpw (row / g.rows) hqB.1 hqB.2)
              have hcell : ({ space := .global (g.k17Agent dst pid).rankOf, region := "A", offset := off } : Addr) =
                  g.aCell dst.val ((row / g.rows) * g.rows + row % g.rows) col := by
                have hrm : (row / g.rows) * g.rows + row % g.rows = row := by rw [Nat.mul_comm, Nat.div_add_mod]
                unfold aCell; rw [hrm, ← hoff]; rfl
              rw [hcell]
              exact g.not_inFlight_of_delivered inv hpubQ (g.aCell_mem_sliceCells dst.val (row / g.rows) (row % g.rows) col (Nat.mod_lt _ g.posRows) hkK)
            · rw [viewName_address_plain (g.k17Agent dst pid) "B" off (by decide)]
              exact ⟨by simp [AccessibleAt, Accessible, t07Launch, k17Agent],
                g.not_inFlight_of_region_ne_A inv (by simp)⟩
          · have hregC : reg = "C" := (hfoot_wr hmem).1
            subst hregC
            rw [viewName_address_plain (g.k17Agent dst pid) "C" off (by decide)]
            exact ⟨by simp [AccessibleAt, Accessible, t07Launch, k17Agent],
              g.not_inFlight_of_region_ne_A inv (by simp)⟩
      | retired hp0 _ => rw [hp0] at hpc; cases hpc
  · -- Case 2: pending transfer `o` has `PendingFault`
    obtain ⟨dst, src, _, _, htr, _, _, _, _⟩ := inv.pendingSpec o ho
    unfold PendingFault at hpf
    rw [htr] at hpf
    rcases hpf with hacc | ⟨k, p, m, hm, hdead⟩ | ⟨b, hcomp, hop, _⟩ | ⟨b, p, hcomp, hcw, hmem⟩
    · apply hacc
      intro k p m hm
      have hm' : Occurrence.access p (.delivered o.owner (g.sliceTransfer dst src) 0) k m := hm
      rw [g.access_delivered_sliceTransfer_iff] at hm'
      rcases hm' with ⟨_, hmem, _⟩ | ⟨_, rfl, _⟩
      · rw [g.sliceCells_mem_iff] at hmem
        simp only [AccessibleAt, Accessible, hmem.1, t07Launch, hmem.2.1]; exact ⟨trivial, Or.inr rfl⟩
      · exact ⟨trivial, Or.inr (by simp [t07Launch, readyCell])⟩
    · have hm' : Occurrence.access p (.delivered o.owner (g.sliceTransfer dst src) 0) k m := hm
      rw [g.access_delivered_sliceTransfer_iff] at hm'
      rcases hm' with ⟨_, hmem, _⟩ | ⟨_, rfl, _⟩
      · rw [g.sliceCells_mem_iff] at hmem
        exact hdead (by rw [hmem.1]; trivial)
      · exact hdead trivial
    · rw [g.sliceTransfer_completion] at hcomp; cases Option.some.inj hcomp; cases hop
    · rw [g.sliceTransfer_completion] at hcomp; cases Option.some.inj hcomp; cases hcw
      rw [g.sliceTransfer_dst, g.sliceCells_mem_iff] at hmem
      exact (by decide : ("ready" : RegionName) ≠ "A") hmem.2.1

/-- No reachable configuration of `t07Launch` ever faults. -/
theorem t07_no_fault (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) :
    ∀ sched final, Run (g.t07Launch w) ((g.t07Launch w).initial init) sched final → ¬ Fault (g.t07Launch w) final := by
  intro sched final hrun
  exact g.inv_no_fault w (g.run_inv w (g.init_inv w hinit) hrun)

/-- **Whole-launch all-schedules AllGather-GEMM output theorem (`ImplementsAll`)**:
on every completed schedule of `t07Launch` from any `InitData` state, for every destination
rank `dst` and every matrix coordinate `(r, c) ∈ [0, M) × [0, N)`, `C[dst][r, c]` holds
`expectedC aIn bIn dst r c`, i.e., `∑_{k=0}^{K-1} aIn (r / rows) (r % rows) k * bIn dst c k`
in an FP16-tagged cell (S3 real arithmetic, no rounding; restated through signed S7.1
`allGatherGemm` in `bench/dist/tutorials/T07/Correct.lean`).

Every intra-node and relay hop in the repaired Python (`07-overlapping-allgather-gemm-fixed.py`)
is a single `put_segment_signal` (`libshmem_device.putmem_signal_block`, signed E-NV8), so no
undocumented cross-engine visibility premise for a `cudaMemcpyAsync` followed by a separate
signal (host `set_signal` in the pinned original, `nvshmemx_signal_op` in the earlier repaired
listing) is needed.
The remaining same-rank stream ordering (`await_forward` → `put_segment_signal` on
`intranode_ag_stream`, `07-overlapping-allgather-gemm-fixed.py:372 → 379–387`, registered as
`t07AwaitToPut_checked` in `PrimitiveSources.md` B3(b)) is wired directly through the signed
`order : g.RelayStreamOrder` (`Assumption.same_rank_current_stream_order`) hypothesis and
reported by `#print_trust_assumptions`. -/
theorem t07_implementsAll (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    ImplementsAll (g.t07Launch w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat), r < g.M → c < g.N →
        final.mem.cell (g.cCell dst.val r c) = g.expectedC aIn bIn dst.val r c) := by
  refine ⟨⟨g.t07_soundLaunch w, g.t07_drf w hinit order, g.t07_no_fault w hinit⟩, ?_⟩
  intro sched final hrun hcomp dst r c hr hc
  have inv := g.run_inv w (g.init_inv w hinit) hrun
  obtain ⟨pid, turn, i, j, hturn, hrEq, hcEq⟩ := g.tile_covers_coord dst hr hc
  have hpcNone := hcomp.1 (g.k17Agent dst pid)
  cases inv.k17Ctrl dst pid with
  | atStart hp0 _ _ => rw [hpcNone] at hp0; cases hp0
  | waitingAt _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
  | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
  | retired _ hall =>
    have hcell := (hall turn hturn).2 i j (hrEq ▸ hr) (hcEq ▸ hc)
    rw [hrEq, hcEq] at hcell
    exact hcell

/-- **Whole-launch all-schedules 6-hop B3(b)-wired relay happens-before theorem**:
on every completed schedule of `t07Launch`, for every relayed pair `(dst, src)`
(`src/l ≠ dst/l ∧ src%l ≠ dst%l`, relay rank `relay = relayRank n l posL dst src`) and
every K17 tile `(pid, turn)` on `dst` that covers `src`, the full 6-hop relay chain
`K18 delivery (src → relay) → await_forward acquire → (B3(b) same_rank_current_stream_order) → put_segment_signal start → put_segment_signal initiate → put_segment_signal delivery (relay → dst) → K17 acquire → K17 GEMM segment`
is ordered in `HB` for every address `p`. -/
theorem t07_relay_hb (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    {sched : Schedule} {final : Config T07PC}
    (hrun : Run (g.t07Launch w) ((g.t07Launch w).initial init) sched final) (hcomp : Complete final)
    {dst src : Fin g.w} (hnode : src.val / g.l ≠ dst.val / g.l) (hloc : src.val % g.l ≠ dst.val % g.l)
    {pid : Fin g.activeCtas} {turn : Nat} (hturn : turn < (g.shape dst).ctaTurns pid.val)
    (hlo : (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ src.val)
    (hhi : src.val ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)) :
    let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    ∃ i_k18 i_rwait i_rstart i_rinit i_rdeliv i_cwait i_cread,
      g.DeliveredAt relay src final.history i_k18 ∧
      final.history[i_rwait]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
      final.history[i_rstart]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩) ∧
      final.history[i_rinit]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩) ∧
      g.DeliveredAt dst src final.history i_rdeliv ∧
      final.history[i_cwait]? = some (Occurrence.issued (g.k17Agent dst pid)
        ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩) ∧
      g.K17TurnDoneAt dst pid turn final.history i_cread ∧
      ∀ p : Addr,
        HB (g.t07Launch w) final.history p i_k18 i_rwait ∧
        HB (g.t07Launch w) final.history p i_rwait i_rstart ∧
        HB (g.t07Launch w) final.history p i_k18 i_rinit ∧
        HB (g.t07Launch w) final.history p i_rdeliv i_cwait ∧
        HB (g.t07Launch w) final.history p i_rdeliv i_cread ∧
        HB (g.t07Launch w) final.history p i_k18 i_cread := by
  intro relay
  have inv := g.run_inv w (g.init_inv w hinit) hrun
  have hne : src ≠ dst := fun h => hnode (by rw [h])
  have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
    simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
  have hw_eq := g.sliceWriter_relayed hnode hloc
  -- 1. Extract K17 GEMM segment `i_cread` and K17 wait `i_cwait < i_cread`
  have hpcNone := hcomp.1 (g.k17Agent dst pid)
  have htd : ∃ i_cread, g.K17TurnDoneAt dst pid turn final.history i_cread := by
    cases inv.k17Ctrl dst pid with
    | atStart hp0 _ _ => rw [hpcNone] at hp0; cases hp0
    | waitingAt _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
    | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
    | retired _ hall => exact (hall turn hturn).1
  obtain ⟨i_cread, hcread⟩ := htd
  obtain ⟨rdC, wrC, hsegC, hrdC, hwrC, hwaitsC⟩ := hcread
  obtain ⟨i_cwait, hlt56, hcwait⟩ := hwaitsC src.val hlo hhi
  -- 2. Extract relay delivery `i_rdeliv < i_cwait`
  have hdeliv_dst : ∃ i_rdeliv < i_cwait, g.DeliveredAt dst src final.history i_rdeliv := by
    generalize he : Occurrence.issued (g.k17Agent dst pid)
      ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩ = occ at hcwait
    cases inv.histSpec i_cwait occ hcwait with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | delivSlice _ _ _ _ _ _ => cases he
    | initSlice _ _ hne' _ => exact False.elim (g.sliceWriter_ne_k17 hne' (Occurrence.issued.inj he).1.symm)
    | relayWaitEv _ _ _ _ _ =>
      have ha := (Occurrence.issued.inj he).1; simp [relayWaitAgent, k17Agent] at ha
    | relayMarkEv _ _ _ _ _ =>
      have ha := (Occurrence.issued.inj he).1; simp [relayWaitAgent, k17Agent] at ha
    | relayPutWaitEv _ _ _ _ _ =>
      have ha := (Occurrence.issued.inj he).1; simp [relayPutAgent, k17Agent] at ha
    | k17WaitEv d2 p2 q' hpub' =>
      have ⟨ha, hev⟩ := Occurrence.issued.inj he
      have hd2 : d2 = dst := Fin.ext (by simp only [k17Agent, Agent.cta.injEq, Cta.mk.injEq] at ha; exact ha.1.symm)
      subst hd2
      have hq' : q' = src := by
        have hwe := congrArg Emission.event hev
        simp only [Shape.waitEvent, Event.wait.injEq, Counter.word.injEq, Addr.mk.injEq] at hwe
        exact Fin.ext hwe.1.2.2.symm
      subst hq'; exact hpub' hne
  obtain ⟨i_rdeliv, hlt45, hrdeliv⟩ := hdeliv_dst
  obtain ⟨i_rinit, hrdeliv_get⟩ := hrdeliv
  -- 3. Extract relay put initiate `i_rinit < i_rdeliv`
  have hinit_dst : i_rinit < i_rdeliv ∧
      final.history[i_rinit]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩) := by
    generalize he : Occurrence.delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) i_rinit = occ at hrdeliv_get
    cases inv.histSpec i_rdeliv occ hrdeliv_get with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | initSlice _ _ _ _ => cases he
    | relayWaitEv _ _ _ _ _ => cases he
    | relayMarkEv _ _ _ _ _ => cases he
    | relayPutWaitEv _ _ _ _ _ => cases he
    | k17WaitEv _ _ _ _ => cases he
    | delivSlice d0 s0 hne0 _ hlt hinit0 =>
      have ⟨_, htr, hst⟩ := Occurrence.delivered.inj he
      obtain ⟨rfl, rfl⟩ := g.sliceTransfer_inj htr.symm
      subst hst
      rw [hw_eq] at hinit0
      exact ⟨hlt, hinit0⟩
  obtain ⟨hlt34, hrinit⟩ := hinit_dst
  -- 4. Extract `await_forward` (`i_rwait`), B3(b) release (`i_rmark`), and `put_segment_signal` start (`i_rstart`)
  have hrwait_ex : ∃ i_rwait i_rmark i_rstart, i_rwait < i_rmark ∧ i_rmark < i_rstart ∧ i_rstart < i_rinit ∧
      final.history[i_rwait]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
      final.history[i_rmark]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩) ∧
      final.history[i_rstart]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩) := by
    generalize he : Occurrence.issued (g.relayPutAgent src dst)
      ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩ = occ at hrinit
    cases inv.histSpec i_rinit occ hrinit with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | delivSlice _ _ _ _ _ _ => cases he
    | relayWaitEv _ _ _ _ _ => cases congrArg Emission.event (Occurrence.issued.inj he).2
    | relayMarkEv _ _ _ _ _ =>
      have hev := congrArg Emission.event (Occurrence.issued.inj he).2
      simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at hev
    | relayPutWaitEv _ _ _ _ _ =>
      have hev := congrArg Emission.event (Occurrence.issued.inj he).2
      simp [relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hev
    | k17WaitEv _ _ _ _ =>
      have ha := (Occurrence.issued.inj he).1; simp [relayPutAgent, k17Agent] at ha
    | initSlice d0 s0 hne0 hrw =>
      have hev := congrArg Emission.event (Occurrence.issued.inj he).2
      obtain ⟨rfl, rfl⟩ := g.sliceTransfer_inj (Event.initiate.inj hev).symm
      exact hrw relay hpath
  obtain ⟨i_rwait, i_rmark, i_rstart, hlt_wm, hlt_ms, hlt2s, hrwait, hrmark, hrstart⟩ := hrwait_ex
  -- 5. Extract K18 delivery `i_k18 < i_rwait`
  have hk18_ex : ∃ i_k18 < i_rwait, g.DeliveredAt relay src final.history i_k18 := by
    generalize he : Occurrence.issued (g.relayWaitAgent src dst)
      ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ = occ at hrwait
    cases inv.histSpec i_rwait occ hrwait with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | delivSlice _ _ _ _ _ _ => cases he
    | initSlice _ _ _ _ => cases congrArg Emission.event (Occurrence.issued.inj he).2
    | relayMarkEv _ _ _ _ _ =>
      have hev := congrArg Emission.event (Occurrence.issued.inj he).2
      simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at hev
    | relayPutWaitEv _ _ _ _ _ =>
      have ha := (Occurrence.issued.inj he).1; simp [relayWaitAgent, relayPutAgent] at ha
    | k17WaitEv _ _ _ _ =>
      have ha := (Occurrence.issued.inj he).1; simp [relayWaitAgent, k17Agent] at ha
    | relayWaitEv d1 s1 rel1 hp1 hdel1 =>
      have hev := congrArg Emission.event (Occurrence.issued.inj he).2
      simp only [Event.wait.injEq, Counter.word.injEq, readyCell, Addr.mk.injEq, Space.global.injEq] at hev
      have hrel_eq : rel1 = relay ∧ s1 = src := ⟨Fin.ext hev.1.1.symm, Fin.ext hev.1.2.2.symm⟩
      obtain ⟨rfl, rfl⟩ := hrel_eq
      exact hdel1
  obtain ⟨i_k18, hlt12, hk18⟩ := hk18_ex
  obtain ⟨init1, hk18_get⟩ := hk18
  refine ⟨i_k18, i_rwait, i_rstart, i_rinit, i_rdeliv, i_cwait, i_cread, ⟨init1, hk18_get⟩, hrwait,
    hrstart, hrinit, ⟨i_rinit, hrdeliv_get⟩, hcwait, ⟨rdC, wrC, hsegC, hrdC, hwrC, hwaitsC⟩, fun p => ?_⟩
  let hgh := g.build_relay_guardedHistory w hinit order hrun hpath hlt_wm hlt_ms hrwait hrmark hrstart
  exact RelayOrder.relay_hb_chain rfl
    hk18_get (g.sliceTransfer_completion relay src)
    hrwait hgh (by simp [relayBook]) rfl (g.hist_onlyAdds_relayMark inv dst src i_rstart)
    hrstart hrinit (by rw [hw_eq] at hrdeliv_get; exact hrdeliv_get) (g.sliceTransfer_completion dst src)
    hcwait hsegC hlt12 hlt2s hlt34 hlt45 hlt56
    (g.no_write_ready_after_deliv inv ⟨init1, hk18_get⟩)
    (g.no_write_ready_after_deliv inv ⟨i_rinit, hrdeliv_get⟩)

/-! ### `CanCompleteFromEveryPrefix` and `Completes` -/

private theorem catRun {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (h1 : Run l s cs t) (h2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction h1 with
  | nil _ => exact h2
  | cons st _ ih => exact .cons st (ih h2)

/-- Helper: under `Inv`, any pending transfer `o` can be delivered immediately in one step. -/
private theorem deliver_head (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {s : Config T07PC}
    (inv : Inv g aIn bIn s) {o : Outstanding} {rest : List Outstanding}
    (hpend : s.pending = o :: rest) :
    ∃ s', step (g.t07Launch w) s (.delivery o.start) s' ∧ s'.pending = rest := by
  obtain ⟨dst, src, _, _, htr, _, _, _, _⟩ := inv.pendingSpec o (by rw [hpend]; simp)
  have hnd := inv.pendingNodup
  rw [hpend, List.map_cons, List.nodup_cons] at hnd
  refine ⟨_, step.deliver (pre := []) (post := rest) (o := o)
    (b := ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩) (old := 0)
    hpend (by rw [htr, g.sliceTransfer_completion]) (fun h => by cases h)
    (fun prior _ => g.not_fencedBefore inv prior o)
    (fun p hcw hmem => by
      cases hcw; rw [htr, g.sliceTransfer_dst, g.sliceCells_mem_iff] at hmem
      exact (by decide : ("ready" : RegionName) ≠ "A") hmem.2.1)
    (by
      intro k p m hm
      rw [htr] at hm
      have hm' : Occurrence.access p (.delivered o.owner (g.sliceTransfer dst src) 0) k m := hm
      rw [g.access_delivered_sliceTransfer_iff] at hm'
      rcases hm' with ⟨_, hmem, _⟩ | ⟨_, rfl, _⟩
      · rw [g.sliceCells_mem_iff] at hmem
        simp only [AccessibleAt, Accessible, hmem.1, t07Launch, hmem.2.1]; exact ⟨trivial, Or.inr rfl⟩
      · exact ⟨trivial, Or.inr (by simp [t07Launch, readyCell])⟩)
    (by
      intro k p m hm other hother hmemO
      obtain ⟨d2, s2, _, _, htr2, _, _, _, _⟩ := inv.pendingSpec other (by rw [hpend]; exact List.mem_cons_of_mem _ hother)
      have hneTr : other.transfer ≠ o.transfer := fun heq => hnd.1 (heq ▸ List.mem_map_of_mem hother)
      rw [htr2, g.sliceTransfer_dst] at hmemO
      rw [htr] at hm
      have hm' : Occurrence.access p (.delivered o.owner (g.sliceTransfer dst src) 0) k m := hm
      rw [g.access_delivered_sliceTransfer_iff] at hm'
      rcases hm' with ⟨_, hmem1, _⟩ | ⟨_, rfl, _⟩
      · have hneDS : dst.val ≠ d2.val ∨ src.val ≠ s2.val := by
          by_contra h; push Not at h
          have : d2 = dst ∧ s2 = src := ⟨Fin.ext h.1.symm, Fin.ext h.2.symm⟩
          obtain ⟨rfl, rfl⟩ := this
          exact hneTr (htr2.trans htr.symm)
        exact g.sliceCells_disjoint hneDS hmem1 hmemO
      · rw [g.sliceCells_mem_iff] at hmemO
        exact (by decide : ("ready" : RegionName) ≠ "A") hmemO.2.1),
    rfl⟩

/-- Drain all currently pending transfers from any `Inv` state. -/
private theorem drain_pending (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} :
    ∀ (n : Nat) (s : Config T07PC), Inv g aIn bIn s → s.pending.length = n →
      ∃ sched f, Run (g.t07Launch w) s sched f ∧ Inv g aIn bIn f ∧ f.pending = [] ∧
        ∀ c ∈ sched, ∃ t, c = .delivery t := by
  intro n; induction n with
  | zero =>
    intro s inv hlen
    exact ⟨[], s, .nil s, inv, List.eq_nil_of_length_eq_zero hlen, fun _ h => nomatch h⟩
  | succ m ih =>
    intro s inv hlen
    cases hp : s.pending with
    | nil => simp [hp] at hlen
    | cons o rest =>
      obtain ⟨s1, hst, hpend1⟩ := g.deliver_head w inv hp
      have inv1 := g.step_inv w inv hst
      have hlen1 : s1.pending.length = m := by rw [hpend1]; simp [hp] at hlen; exact hlen
      obtain ⟨sched, f, hrun, invf, hf, hch⟩ := ih s1 inv1 hlen1
      exact ⟨.delivery o.start :: sched, f, .cons hst hrun, invf, hf, fun c hc => by
        rcases List.mem_cons.mp hc with rfl | hm
        · exact ⟨o.start, rfl⟩
        · exact hch c hm⟩

private theorem sliceWriter_of_directIntra {dst src : Fin g.w}
    (hp : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra) :
    g.sliceWriter dst src = g.intraAgent src dst := by
  unfold sliceWriter; split <;> rename_i h <;> rw [hp] at h <;> first | rfl | cases h

private theorem sliceWriter_of_directK18 {dst src : Fin g.w}
    (hp : RelayOrder.writerPath g.n g.l g.posL dst src = .directK18) :
    ∃ i, g.sliceWriter dst src = g.k18Agent src i := by
  unfold sliceWriter; split <;> rename_i h <;> rw [hp] at h <;> first | exact ⟨_, rfl⟩ | cases h

/-- Helper: step a single `directK18` or `directIntra` writer to `pc = none` and deliver its transfer. -/
private theorem finish_direct_writer (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s : Config T07PC} (inv : Inv g aIn bIn s) {dst src : Fin g.w} (hne : src ≠ dst)
    (hdirect : RelayOrder.writerPath g.n g.l g.posL dst src = .directK18 ∨
      RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra) :
    ∃ sched f, Run (g.t07Launch w) s sched f ∧ Inv g aIn bIn f ∧
      f.pc (g.sliceWriter dst src) = none ∧ g.SliceDelivered dst src f.history ∧
      ∀ c ∈ sched, c = .agent (g.sliceWriter dst src) ∨ ∃ t, c = .delivery t := by
  -- Every non-`none` state of a direct writer is IMMEDIATELY enabled (no wait!), and takes ≤ 4 steps!
  have hstep_direct : ∀ (k : Nat) (u : Config T07PC), Inv g aIn bIn u →
      (match u.pc (g.sliceWriter dst src) with
        | none => 0
        | some (.ready .k18Done) | some (.ready .intraDone) => 1
        | some (.waiting ..) => 2
        | some (.ready .k18Start) | some (.ready .intraStart) => 3
        | _ => 0) ≤ k →
      ∃ sched f, Run (g.t07Launch w) u sched f ∧ Inv g aIn bIn f ∧
        f.pc (g.sliceWriter dst src) = none ∧ ∀ c ∈ sched, c = .agent (g.sliceWriter dst src) := by
    intro k; induction k with
    | zero =>
      intro u invu hk
      have hwc := invu.writerCtrl dst src hne
      rcases hdirect with hp | hp
      · cases hwc with
        | k18Before i hp' hw' hpc' _ _ =>
          rw [hw'] at hk; rcases hpc' with h1 | h1 <;> simp [h1] at hk
        | intraBefore hp' _ _ _ => rw [hp] at hp'; cases hp'
        | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
        | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
        | afterInit hvp _ =>
          rw [hp] at hvp; rcases hvp with h1 | h2
          · simp [h1] at hk
          · exact ⟨[], u, .nil u, invu, h2, fun _ h => nomatch h⟩
      · cases hwc with
        | intraBefore hp' hpc' _ _ =>
          have hw := g.sliceWriter_of_directIntra hp
          rw [hw] at hk; rcases hpc' with h1 | h1 <;> simp [h1] at hk
        | k18Before _ hp' _ _ _ _ => rw [hp] at hp'; cases hp'
        | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
        | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
        | afterInit hvp _ =>
          rw [hp] at hvp; rcases hvp with h1 | h2
          · simp [h1] at hk
          · exact ⟨[], u, .nil u, invu, h2, fun _ h => nomatch h⟩
    | succ m ih =>
      intro u invu hk
      by_cases hdone : u.pc (g.sliceWriter dst src) = none
      · exact ⟨[], u, .nil u, invu, hdone, fun _ h => nomatch h⟩
      · -- Not `none` → by `inv_no_fault` and the fact that direct writers never emit `.wait`, a step MUST exist!
        have hex : ∃ u1, step (g.t07Launch w) u (.agent (g.sliceWriter dst src)) u1 := by
          by_contra hno
          have hnf := g.inv_no_fault w invu
          apply hnf; left
          cases hpc : u.pc (g.sliceWriter dst src) with
          | none => exact False.elim (hdone hpc)
          | some cur =>
            refine ⟨g.sliceWriter dst src, cur, hpc, hno, ?_⟩
            cases cur with
            | ready _ => trivial
            | waiting h0 t0 k0 =>
              rintro ⟨_, pre, x, post, mid, vs, hlist, hfg, _, _, hblk⟩
              -- `h0` is `.initiate` (never `.wait`), and `not_pendingFence` rules out `PendingFence`!
              have hwc := invu.writerCtrl dst src hne
              have hev : h0.event = .initiate (g.sliceTransfer dst src) ∧ t0 = [] := by
                rcases hdirect with hp | hp
                · cases hwc with
                  | k18Before i hp' hw' hpc' _ _ =>
                    rw [hw'] at hpc; rcases hpc' with h1 | h2
                    · rw [h1] at hpc; cases hpc
                    · rw [h2] at hpc; cases Option.some.inj hpc; exact ⟨rfl, rfl⟩
                  | intraBefore hp' _ _ _ => rw [hp] at hp'; cases hp'
                  | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
                  | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
                  | afterInit hvp _ =>
                    rw [hp] at hvp; rcases hvp with h1 | h2
                    · rw [h1] at hpc; cases hpc
                    · rw [h2] at hpc; cases hpc
                · cases hwc with
                  | intraBefore hp' hpc' _ _ =>
                    have hw := g.sliceWriter_of_directIntra hp
                    rw [hw] at hpc; rcases hpc' with h1 | h2
                    · rw [h1] at hpc; cases hpc
                    · rw [h2] at hpc; cases Option.some.inj hpc; exact ⟨rfl, rfl⟩
                  | k18Before _ hp' _ _ _ _ => rw [hp] at hp'; cases hp'
                  | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
                  | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
                  | afterInit hvp _ =>
                    rw [hp] at hvp; rcases hvp with h1 | h2
                    · rw [h1] at hpc; cases hpc
                    · rw [h2] at hpc; cases hpc
              obtain ⟨heqE, rfl⟩ := hev
              cases pre with
              | nil =>
                simp only [List.nil_append, List.cons.injEq] at hlist
                obtain ⟨rfl, rfl⟩ := hlist
                cases hfg
                rcases hblk with hpf | ⟨_, _, _, _, _, _, hwE, _, _⟩
                · exact not_pendingFence_of_initiate heqE hpf
                · rw [heqE] at hwE; cases hwE
              | cons _ pre' =>
                simp only [List.cons_append, List.cons.injEq] at hlist
                cases pre' <;> simp at hlist
        obtain ⟨u1, hst⟩ := hex
        have inv1 := g.step_inv w invu hst
        -- Measure strictly drops by 1!
        have hm1 : (match u1.pc (g.sliceWriter dst src) with
            | none => 0
            | some (.ready .k18Done) | some (.ready .intraDone) => 1
            | some (.waiting ..) => 2
            | some (.ready .k18Start) | some (.ready .intraStart) => 3
            | _ => 0) ≤ m := by
          have hwc := invu.writerCtrl dst src hne
          cases hst with
          | @segment a0 pc0 _ _ atPC _ _ _ _ =>
            rcases hdirect with hp | hp
            · cases hwc with
              | k18Before i hp' hw' hpc' _ _ =>
                rw [hw'] at atPC hk ⊢
                rcases hpc' with h1 | h2
                · rw [h1] at atPC hk; cases Option.some.inj atPC
                  simp [Function.update_self, t07Launch, g.classify_k18, k18Program, Next.cursor] at hk ⊢; omega
                · rw [h2] at atPC; cases atPC
              | intraBefore hp' _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
              | afterInit hvp _ =>
                rw [hp] at hvp; rcases hvp with h1 | h2
                · rw [h1] at atPC hk; cases Option.some.inj atPC
                  obtain ⟨i, hwi⟩ := g.sliceWriter_of_directK18 hp
                  rw [hwi]
                  simp [Function.update_self, t07Launch, g.classify_k18, k18Program, Next.cursor]
                · rw [h2] at atPC; cases atPC
            · have hw := g.sliceWriter_of_directIntra hp
              have hsp := RelayOrder.writerPath_spec g.posL dst src g.sliceSize; rw [hp] at hsp
              cases hwc with
              | intraBefore hp' hpc' _ _ =>
                rw [hw] at atPC hk ⊢
                rcases hpc' with h1 | h2
                · rw [h1] at atPC hk; cases Option.some.inj atPC
                  simp [Function.update_self, t07Launch, g.classify_intra src dst hsp.1 hne, intraProgram, Next.cursor] at hk ⊢; omega
                · rw [h2] at atPC; cases atPC
              | k18Before _ hp' _ _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
              | afterInit hvp _ =>
                rw [hp, hw] at hvp; rcases hvp with h1 | h2
                · rw [hw, h1] at atPC hk; cases Option.some.inj atPC
                  rw [hw]; simp [Function.update_self, t07Launch, g.classify_intra src dst hsp.1 hne, intraProgram, Next.cursor]
                · rw [hw, h2] at atPC; cases atPC
          | @fire a0 h0 t0 k0 fin0 vs0 atPC _ _ =>
            rcases hdirect with hp | hp
            · cases hwc with
              | k18Before i hp' hw' hpc' _ _ =>
                rw [hw'] at atPC hk ⊢
                rcases hpc' with h1 | h2
                · rw [h1] at atPC; cases atPC
                · rw [h2] at atPC hk; cases Option.some.inj atPC
                  simp [Function.update_self] at hk ⊢; omega
              | intraBefore hp' _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
              | afterInit hvp _ =>
                rw [hp] at hvp; rcases hvp with h1 | h2
                · rw [h1] at atPC; cases atPC
                · rw [h2] at atPC; cases atPC
            · have hw := g.sliceWriter_of_directIntra hp
              cases hwc with
              | intraBefore hp' hpc' _ _ =>
                rw [hw] at atPC hk ⊢
                rcases hpc' with h1 | h2
                · rw [h1] at atPC; cases atPC
                · rw [h2] at atPC hk; cases Option.some.inj atPC
                  simp [Function.update_self] at hk ⊢; omega
              | k18Before _ hp' _ _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePutWait _ hp' _ _ _ => rw [hp] at hp'; cases hp'
              | relayBeforePut _ hp' _ _ _ _ _ => rw [hp] at hp'; cases hp'
              | afterInit hvp _ =>
                rw [hp, hw] at hvp; rcases hvp with h1 | h2
                · rw [hw, h1] at atPC; cases atPC
                · rw [hw, h2] at atPC; cases atPC
        obtain ⟨sched', f, hrun', invf, hdonef, hch'⟩ := ih u1 inv1 hm1
        exact ⟨.agent (g.sliceWriter dst src) :: sched', f, .cons hst hrun', invf, hdonef, fun c hc => by
          rcases List.mem_cons.mp hc with rfl | hm
          · rfl
          · exact hch' c hm⟩
  obtain ⟨sched1, u1, hrun1, inv1, hpc1, hch1⟩ := hstep_direct 3 s inv (by split <;> omega)
  obtain ⟨sched2, f, hrun2, inv2, hpend2, hch2⟩ := g.drain_pending w u1.pending.length u1 inv1 rfl
  have hpc2 : f.pc (g.sliceWriter dst src) = none := by
    have go : ∀ {x y : Config T07PC} {cs}, Run (g.t07Launch w) x cs y → x.pc (g.sliceWriter dst src) = none →
        y.pc (g.sliceWriter dst src) = none := by
      intro x y cs hr h0; induction hr with
      | nil _ => exact h0
      | cons st _ ih =>
        apply ih
        cases st with
        | @segment a0 _ _ _ atPC _ _ _ _ =>
          by_cases heq : g.sliceWriter dst src = a0
          · subst heq; rw [h0] at atPC; cases atPC
          · dsimp only; rw [Function.update_of_ne heq]; exact h0
        | @fire a0 _ _ _ _ _ atPC _ _ =>
          by_cases heq : g.sliceWriter dst src = a0
          · subst heq; rw [h0] at atPC; cases atPC
          · dsimp only; rw [Function.update_of_ne heq]; exact h0
        | deliver _ _ _ _ _ _ _ => exact h0
    exact go hrun2 hpc1
  have hdeliv : g.SliceDelivered dst src f.history := by
    cases inv2.writerCtrl dst src hne with
    | k18Before i _ hw' hpc' _ _ =>
      rw [hw'] at hpc2; rcases hpc' with h1 | h2
      · rw [hpc2] at h1; cases h1
      · rw [hpc2] at h2; cases h2
    | intraBefore hp' hpc' _ _ =>
      have hw := g.sliceWriter_of_directIntra hp'
      rw [hw] at hpc2; rcases hpc' with h1 | h2
      · rw [hpc2] at h1; cases h1
      · rw [hpc2] at h2; cases h2
    | relayBeforePutWait _ hp' _ _ _ => rcases hdirect with hp | hp <;> (rw [hp] at hp'; cases hp')
    | relayBeforePut _ hp' _ _ _ _ _ => rcases hdirect with hp | hp <;> (rw [hp] at hp'; cases hp')
    | afterInit _ hst =>
      rcases hst with ⟨⟨o, ho, _⟩, _⟩ | ⟨_, hdel⟩
      · rw [hpend2] at ho; cases ho
      · exact hdel
  exact ⟨sched1 ++ sched2, f, catRun hrun1 hrun2, inv2, hpc2, hdeliv, fun c hc => by
    rcases List.mem_append.mp hc with h1 | h2
    · exact Or.inl (hch1 c h1)
    · exact Or.inr (hch2 c h2)⟩

/-- Helper: `FireGroup` only appends entries to `Machine.history`. -/
private theorem fireGroup_history_append {l : Launch T07PC} {a : Agent} {s fin : Machine}
    {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a s es fin vs) : ∃ ys, fin.history = s.history ++ ys := by
  induction fg with
  | nil _ => exact ⟨[], (List.append_nil _).symm⟩
  | cons _ _ _ _ _ ih =>
    obtain ⟨ys, hys⟩ := ih
    exact ⟨_ :: ys, by rw [hys, List.append_assoc]; rfl⟩

/-- Helper: preserve `SliceDelivered` across any single `step`. -/
private theorem step_preserves_deliv {w : CellWrites} {s s' : Config T07PC} {c : Choice}
    {dst src : Fin g.w} (hst : step (g.t07Launch w) s c s')
    (h0 : g.SliceDelivered dst src s.history) :
    g.SliceDelivered dst src s'.history := by
  cases hst with
  | segment _ _ _ _ _ => exact g.sliceDelivered_mono h0
  | fire _ _ fg =>
    obtain ⟨ys, hys⟩ := fireGroup_history_append fg
    dsimp only; rw [hys]; exact g.sliceDelivered_mono h0
  | deliver _ _ _ _ _ _ _ => exact g.sliceDelivered_mono h0

/-- Helper: step a single `relayed` pair's waiter (`relayWaitAgent src dst`) and putter
(`relayPutAgent src dst`) to `pc = none` and deliver its transfer, once its K18 hop
`(relay, src)` is already delivered! -/
private theorem finish_relay_writer (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s : Config T07PC} (inv : Inv g aIn bIn s) {dst src relay : Fin g.w} (hne : src ≠ dst)
    (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
    (hhop1 : g.SliceDelivered relay src s.history) :
    ∃ sched f, Run (g.t07Launch w) s sched f ∧ Inv g aIn bIn f ∧
      f.pc (g.relayWaitAgent src dst) = none ∧ f.pc (g.sliceWriter dst src) = none ∧
      g.SliceDelivered dst src f.history ∧
      ∀ c ∈ sched, c = .agent (g.relayWaitAgent src dst) ∨ c = .agent (g.relayPutAgent src dst) ∨ ∃ t, c = .delivery t := by
  have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize; rw [hpath] at hspec
  have hrel_ne_src : src ≠ relay := Ne.symm hspec.2.2.2.2.2.1
  have hw_eq : g.sliceWriter dst src = g.relayPutAgent src dst := g.sliceWriter_relayed hspec.1 hspec.2.1
  -- Sub-step A: drain `relayWaitAgent src dst` to `pc = none` (which sets `relayMarkWord dst src = 1`)
  have hstep_wait : ∀ (k : Nat) (u : Config T07PC), Inv g aIn bIn u →
      g.SliceDelivered relay src u.history →
      (match u.pc (g.relayWaitAgent src dst) with
        | none => 0
        | some (.ready .relayWaitDone) => 1
        | some (.waiting ⟨_, .bump _, _⟩ _ _) => 2
        | some (.ready .relayMark) => 3
        | some (.waiting ⟨_, .wait .., _⟩ _ _) => 4
        | some (.ready .relayWait) => 5
        | _ => 0) ≤ k →
      ∃ sched f, Run (g.t07Launch w) u sched f ∧ Inv g aIn bIn f ∧
        f.pc (g.relayWaitAgent src dst) = none ∧ ∀ c ∈ sched, c = .agent (g.relayWaitAgent src dst) := by
    intro k; induction k with
    | zero =>
      intro u invu _ hk
      cases invu.relayWaitCtrl dst src relay hpath with
      | beforeWait hpc' _ => rcases hpc' with h1 | h1 <;> simp [h1] at hk
      | beforeMark hpc' _ _ _ => rcases hpc' with h1 | h1 <;> simp [h1, relayBook, CurrentStreamOrder.Bookkeeping.release] at hk
      | afterMark hpc' _ _ _ =>
        rcases hpc' with h1 | h2
        · simp [h1] at hk
        · exact ⟨[], u, .nil u, invu, h2, fun _ h => nomatch h⟩
    | succ m ih =>
      intro u invu hdel1 hk
      by_cases hdone : u.pc (g.relayWaitAgent src dst) = none
      · exact ⟨[], u, .nil u, invu, hdone, fun _ h => nomatch h⟩
      · have hex : ∃ u1, step (g.t07Launch w) u (.agent (g.relayWaitAgent src dst)) u1 := by
          by_contra hno
          apply g.inv_no_fault w invu; left
          cases hpc : u.pc (g.relayWaitAgent src dst) with
          | none => exact False.elim (hdone hpc)
          | some cur =>
            refine ⟨g.relayWaitAgent src dst, cur, hpc, hno, ?_⟩
            cases cur with
            | ready _ => trivial
            | waiting h0 t0 k0 =>
              rintro ⟨_, pre, x, post, mid, vs, hlist, hfg, _, _, hblk⟩
              have hready_val := ((invu.sliceMem relay src hrel_ne_src).1 hdel1).1
              cases invu.relayWaitCtrl dst src relay hpath with
              | beforeWait hpc' _ =>
                rcases hpc' with h1 | h2
                · rw [h1] at hpc; cases hpc
                · rw [h2] at hpc; cases Option.some.inj hpc
                  cases pre with
                  | nil =>
                    simp only [List.nil_append, List.cons.injEq] at hlist
                    obtain ⟨rfl, rfl⟩ := hlist; cases hfg
                    rcases hblk with hpf | ⟨_, _, _, _, actual, _, hwE, hcnt, hnh⟩
                    · exact not_pendingFence_of_wait rfl hpf
                    · cases hwE
                      change (u.mem.cell (g.readyCell relay.val src.val)).readAs .nat = some actual at hcnt
                      rw [hready_val] at hcnt
                      have := Option.some.inj hcnt; subst this; exact hnh rfl
                  | cons _ pre' => cases pre' <;> simp at hlist
              | beforeMark hpc' _ _ _ =>
                rcases hpc' with h1 | h2
                · rw [h1] at hpc; cases hpc
                · rw [h2] at hpc; cases Option.some.inj hpc
                  cases pre with
                  | nil =>
                    simp only [List.nil_append, List.cons.injEq] at hlist
                    obtain ⟨rfl, rfl⟩ := hlist; cases hfg
                    rcases hblk with hpf | ⟨_, _, _, _, _, _, hwE, _, _⟩
                    · simp [PendingFence, relayBook, CurrentStreamOrder.Bookkeeping.release] at hpf
                    · simp [relayBook, CurrentStreamOrder.Bookkeeping.release] at hwE
                  | cons _ pre' => cases pre' <;> simp at hlist
              | afterMark hpc' _ _ _ =>
                rcases hpc' with h1 | h2
                · rw [h1] at hpc; cases hpc
                · rw [h2] at hpc; cases hpc
        obtain ⟨u1, hst⟩ := hex
        have inv1 := g.step_inv w invu hst
        have hdel1' : g.SliceDelivered relay src u1.history := g.step_preserves_deliv hst hdel1
        have hm1 : (match u1.pc (g.relayWaitAgent src dst) with
            | none => 0
            | some (.ready .relayWaitDone) => 1
            | some (.waiting ⟨_, .bump _, _⟩ _ _) => 2
            | some (.ready .relayMark) => 3
            | some (.waiting ⟨_, .wait .., _⟩ _ _) => 4
            | some (.ready .relayWait) => 5
            | _ => 0) ≤ m := by
          cases hst with
          | @segment _ pc0 _ _ atPC _ _ _ _ =>
            cases invu.relayWaitCtrl dst src relay hpath with
            | beforeWait hpc' _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC hk; cases Option.some.inj atPC
                simp [Function.update_self, t07Launch, g.classify_relayWait src dst hspec.1 hspec.2.1, relayWaitProgram, Next.cursor] at hk ⊢; omega
              · rw [h2] at atPC; cases atPC
            | beforeMark hpc' _ _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC hk; cases Option.some.inj atPC
                simp [Function.update_self, t07Launch, g.classify_relayWait src dst hspec.1 hspec.2.1, relayWaitProgram, Next.cursor, relayBook, CurrentStreamOrder.Bookkeeping.release] at hk ⊢; omega
              · rw [h2] at atPC; cases atPC
            | afterMark hpc' _ _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC hk; cases Option.some.inj atPC
                simp [Function.update_self, t07Launch, g.classify_relayWait src dst hspec.1 hspec.2.1, relayWaitProgram, Next.cursor]
              · rw [h2] at atPC; cases atPC
          | @fire _ _ _ _ _ _ atPC _ _ =>
            cases invu.relayWaitCtrl dst src relay hpath with
            | beforeWait hpc' _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC; cases atPC
              · rw [h2] at atPC hk; cases Option.some.inj atPC; simp [Function.update_self] at hk ⊢; omega
            | beforeMark hpc' _ _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC; cases atPC
              · rw [h2] at atPC hk; cases Option.some.inj atPC; simp [Function.update_self, relayBook, CurrentStreamOrder.Bookkeeping.release] at hk ⊢; omega
            | afterMark hpc' _ _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC; cases atPC
              · rw [h2] at atPC; cases atPC
        obtain ⟨sched', f, hrun', invf, hdonef, hch'⟩ := ih u1 inv1 hdel1' hm1
        exact ⟨.agent (g.relayWaitAgent src dst) :: sched', f, .cons hst hrun', invf, hdonef, fun c hc => by
          rcases List.mem_cons.mp hc with rfl | hm
          · rfl
          · exact hch' c hm⟩
  -- Sub-step B: once `relayWaitAgent src dst` is retired (`relayMarkWord dst src = 1`),
  -- drain `relayPutAgent src dst` to `pc = none`!
  have hstep_put : ∀ (k : Nat) (u : Config T07PC), Inv g aIn bIn u →
      u.pc (g.relayWaitAgent src dst) = none →
      (match u.pc (g.relayPutAgent src dst) with
        | none => 0
        | some (.ready .relayPutDone) => 1
        | some (.waiting ⟨_, .initiate _, _⟩ _ _) => 2
        | some (.ready .relayPut) => 3
        | some (.waiting ⟨_, .wait .., _⟩ _ _) => 4
        | some (.ready .relayPutWait) => 5
        | _ => 0) ≤ k →
      ∃ sched f, Run (g.t07Launch w) u sched f ∧ Inv g aIn bIn f ∧
        f.pc (g.relayWaitAgent src dst) = none ∧ f.pc (g.relayPutAgent src dst) = none ∧
        ∀ c ∈ sched, c = .agent (g.relayPutAgent src dst) := by
    intro k; induction k with
    | zero =>
      intro u invu hwNone hk
      cases invu.writerCtrl dst src hne with
      | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
      | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
      | relayBeforePutWait _ _ hpc' _ _ => rcases hpc' with h1 | h1 <;> simp [h1, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hk
      | relayBeforePut _ _ hpc' _ _ _ _ => rcases hpc' with h1 | h1 <;> simp [h1] at hk
      | afterInit hvp _ =>
        rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
        · simp [h1] at hk
        · exact ⟨[], u, .nil u, invu, hwNone, h2, fun _ h => nomatch h⟩
    | succ m ih =>
      intro u invu hwNone hk
      by_cases hdone : u.pc (g.relayPutAgent src dst) = none
      · exact ⟨[], u, .nil u, invu, hwNone, hdone, fun _ h => nomatch h⟩
      · have hmark1 : u.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat 1 := by
          cases invu.relayWaitCtrl dst src relay hpath with
          | beforeWait hpc' _ => rcases hpc' with h1 | h1 <;> (rw [hwNone] at h1; cases h1)
          | beforeMark hpc' _ _ _ => rcases hpc' with h1 | h1 <;> (rw [hwNone] at h1; cases h1)
          | afterMark _ _ _ hm1 => exact hm1
        have hex : ∃ u1, step (g.t07Launch w) u (.agent (g.relayPutAgent src dst)) u1 := by
          by_contra hno
          apply g.inv_no_fault w invu; left
          cases hpc : u.pc (g.relayPutAgent src dst) with
          | none => exact False.elim (hdone hpc)
          | some cur =>
            refine ⟨g.relayPutAgent src dst, cur, hpc, hno, ?_⟩
            cases cur with
            | ready _ => trivial
            | waiting h0 t0 k0 =>
              rintro ⟨_, pre, x, post, mid, vs, hlist, hfg, _, _, hblk⟩
              cases invu.writerCtrl dst src hne with
              | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
              | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
              | afterInit hvp _ =>
                rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
                · rw [h1] at hpc; cases hpc
                · rw [h2] at hpc; cases hpc
              | relayBeforePutWait r' hp' hpc' _ _ =>
                rcases hpc' with h1 | h2
                · rw [h1] at hpc; cases hpc
                · rw [h2] at hpc; cases Option.some.inj hpc
                  cases pre with
                  | nil =>
                    simp only [List.nil_append, List.cons.injEq] at hlist
                    obtain ⟨rfl, rfl⟩ := hlist; cases hfg
                    rcases hblk with hpf | ⟨_, _, _, _, actual, _, hwE, hcnt, hnh⟩
                    · simp [PendingFence, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hpf
                    · simp only [relayBook, CurrentStreamOrder.Bookkeeping.acquire, Event.wait.injEq] at hwE
                      obtain ⟨rfl, rfl, rfl, rfl⟩ := hwE
                      change (u.mem.cell (g.relayMarkWord dst src)).readAs .nat = some actual at hcnt
                      rw [hmark1] at hcnt
                      have := Option.some.inj hcnt; subst this; exact hnh (le_refl _)
                  | cons _ pre' => cases pre' <;> simp at hlist
              | relayBeforePut r' hp' hpc' _ _ _ _ =>
                rcases hpc' with h1 | h2
                · rw [h1] at hpc; cases hpc
                · rw [h2] at hpc; cases Option.some.inj hpc
                  cases pre with
                  | nil =>
                    simp only [List.nil_append, List.cons.injEq] at hlist
                    obtain ⟨rfl, rfl⟩ := hlist; cases hfg
                    rcases hblk with hpf | ⟨_, _, _, _, _, _, hwE, _, _⟩
                    · exact not_pendingFence_of_initiate rfl hpf
                    · cases hwE
                  | cons _ pre' => cases pre' <;> simp at hlist
        obtain ⟨u1, hst⟩ := hex
        have inv1 := g.step_inv w invu hst
        have hwNone1 : u1.pc (g.relayWaitAgent src dst) = none := by
          have hneWP : g.relayWaitAgent src dst ≠ g.relayPutAgent src dst := by simp [relayWaitAgent, relayPutAgent]
          cases hst with
          | segment _ _ _ _ _ => dsimp only; rw [Function.update_of_ne hneWP]; exact hwNone
          | fire _ _ _ => dsimp only; rw [Function.update_of_ne hneWP]; exact hwNone
        have hm1 : (match u1.pc (g.relayPutAgent src dst) with
            | none => 0
            | some (.ready .relayPutDone) => 1
            | some (.waiting ⟨_, .initiate _, _⟩ _ _) => 2
            | some (.ready .relayPut) => 3
            | some (.waiting ⟨_, .wait .., _⟩ _ _) => 4
            | some (.ready .relayPutWait) => 5
            | _ => 0) ≤ m := by
          cases hst with
          | @segment _ pc0 _ _ atPC _ _ _ _ =>
            cases invu.writerCtrl dst src hne with
            | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
            | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
            | relayBeforePutWait _ _ hpc' _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC hk; cases Option.some.inj atPC
                simp [Function.update_self, t07Launch, g.classify_relayPut src dst hspec.1 hspec.2.1, relayPutProgram, Next.cursor, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hk ⊢; omega
              · rw [h2] at atPC; cases atPC
            | relayBeforePut _ _ hpc' _ _ _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC hk; cases Option.some.inj atPC
                simp [Function.update_self, t07Launch, g.classify_relayPut src dst hspec.1 hspec.2.1, relayPutProgram, Next.cursor] at hk ⊢; omega
              · rw [h2] at atPC; cases atPC
            | afterInit hvp _ =>
              rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
              · rw [h1] at atPC hk; cases Option.some.inj atPC
                simp [Function.update_self, t07Launch, g.classify_relayPut src dst hspec.1 hspec.2.1, relayPutProgram, Next.cursor]
              · rw [h2] at atPC; cases atPC
          | @fire _ _ _ _ _ _ atPC _ _ =>
            cases invu.writerCtrl dst src hne with
            | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
            | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
            | relayBeforePutWait _ _ hpc' _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC; cases atPC
              · rw [h2] at atPC hk; cases Option.some.inj atPC; simp [Function.update_self, relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hk ⊢; omega
            | relayBeforePut _ _ hpc' _ _ _ _ =>
              rcases hpc' with h1 | h2
              · rw [h1] at atPC; cases atPC
              · rw [h2] at atPC hk; cases Option.some.inj atPC; simp [Function.update_self] at hk ⊢; omega
            | afterInit hvp _ =>
              rw [hpath, hw_eq] at hvp; rcases hvp with h1 | h2
              · rw [h1] at atPC; cases atPC
              · rw [h2] at atPC; cases atPC
        obtain ⟨sched', f, hrun', invf, hwf, hpf, hch'⟩ := ih u1 inv1 hwNone1 hm1
        exact ⟨.agent (g.relayPutAgent src dst) :: sched', f, .cons hst hrun', invf, hwf, hpf, fun c hc => by
          rcases List.mem_cons.mp hc with rfl | hm
          · rfl
          · exact hch' c hm⟩
  obtain ⟨sched1, u1, hrun1, inv1, hpcW1, hch1⟩ := hstep_wait 5 s inv hhop1 (by split <;> omega)
  obtain ⟨sched2, u2, hrun2, inv2, hpcW2, hpcP2, hch2⟩ := hstep_put 5 u1 inv1 hpcW1 (by split <;> omega)
  obtain ⟨sched3, f, hrun3, inv3, hpend3, hch3⟩ := g.drain_pending w u2.pending.length u2 inv2 rfl
  have hkeep_none : ∀ {a0 : Agent} {x y : Config T07PC} {cs}, Run (g.t07Launch w) x cs y →
      x.pc a0 = none → y.pc a0 = none := by
    intro a0 x y cs hr h0; induction hr with
    | nil _ => exact h0
    | cons st _ ih =>
      apply ih; cases st with
      | @segment a1 _ _ _ atPC _ _ _ _ =>
        by_cases heq : a0 = a1
        · subst heq; rw [h0] at atPC; cases atPC
        · dsimp only; rw [Function.update_of_ne heq]; exact h0
      | @fire a1 _ _ _ _ _ atPC _ _ =>
        by_cases heq : a0 = a1
        · subst heq; rw [h0] at atPC; cases atPC
        · dsimp only; rw [Function.update_of_ne heq]; exact h0
      | deliver _ _ _ _ _ _ _ => exact h0
  have hpcW3 : f.pc (g.relayWaitAgent src dst) = none := hkeep_none hrun3 hpcW2
  have hpcP3 : f.pc (g.sliceWriter dst src) = none := by rw [hw_eq]; exact hkeep_none hrun3 hpcP2
  have hdeliv : g.SliceDelivered dst src f.history := by
    cases inv3.writerCtrl dst src hne with
    | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
    | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
    | relayBeforePutWait _ _ hpc' _ _ =>
      rw [hw_eq] at hpcP3; rcases hpc' with h1 | h2
      · rw [hpcP3] at h1; cases h1
      · rw [hpcP3] at h2; cases h2
    | relayBeforePut _ _ hpc' _ _ _ _ =>
      rw [hw_eq] at hpcP3; rcases hpc' with h1 | h2
      · rw [hpcP3] at h1; cases h1
      · rw [hpcP3] at h2; cases h2
    | afterInit _ hst =>
      rcases hst with ⟨⟨o, ho, _⟩, _⟩ | ⟨_, hdel⟩
      · rw [hpend3] at ho; cases ho
      · exact hdel
  exact ⟨sched1 ++ sched2 ++ sched3, f, catRun (catRun hrun1 hrun2) hrun3, inv3, hpcW3, hpcP3, hdeliv, fun c hc => by
    rcases List.mem_append.mp hc with h12 | h3
    · rcases List.mem_append.mp h12 with h1 | h2
      · exact Or.inl (hch1 c h1)
      · exact Or.inr (Or.inl (hch2 c h2))
    · exact Or.inr (Or.inr (hch3 c h3))⟩

/-- Helper: step a single K17 consumer CTA `(dst, pid)` to `pc = none`, once every
slice `(dst, src)` is already published! -/
private theorem finish_k17_cta (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {s : Config T07PC} (inv : Inv g aIn bIn s) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (hallPub : ∀ src : Fin g.w, g.SlicePublished dst src s.history) :
    ∃ sched f, Run (g.t07Launch w) s sched f ∧ Inv g aIn bIn f ∧
      f.pc (g.k17Agent dst pid) = none ∧ ∀ c ∈ sched, c = .agent (g.k17Agent dst pid) := by
  let cfg := g.shape dst
  let fuel : Config T07PC → Nat := fun u =>
    match u.pc (g.k17Agent dst pid) with
    | none => 0
    | some (.ready .k17Start) => cfg.ctaTurns pid.val * (2 * g.w + 4) + 2 * g.w + 5
    | some (.waiting ⟨_, .wait (.word ⟨_, _, q⟩) .., _⟩ _ _) =>
        match u.pc (g.k17Agent dst pid) with
        | some (.waiting _ _ k) =>
            match k [] with
            | .k17Wait turn _ _ => (cfg.ctaTurns pid.val - turn) * (2 * g.w + 4) + 2 * (g.w - q) + 2
            | _ => 0
        | _ => 0
    | some (.ready (.k17Wait turn q _)) =>
        (cfg.ctaTurns pid.val - turn) * (2 * g.w + 4) + 2 * (g.w - q) + 1
    | _ => 0
  have go : ∀ (k : Nat) (u : Config T07PC), Inv g aIn bIn u →
      (∀ src : Fin g.w, g.SlicePublished dst src u.history) →
      fuel u ≤ k →
      ∃ sched f, Run (g.t07Launch w) u sched f ∧ Inv g aIn bIn f ∧ f.pc (g.k17Agent dst pid) = none ∧
        ∀ c ∈ sched, c = .agent (g.k17Agent dst pid) := by
    intro k; induction k with
    | zero =>
      intro u invu _ hk
      cases invu.k17Ctrl dst pid with
      | atStart hp0 _ _ => simp [fuel, hp0] at hk
      | waitingAt _ _ _ _ _ hp0 _ _ _ _ => simp [fuel, hp0, Shape.waitEvent] at hk
      | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => simp [fuel, hp0] at hk
      | retired hp0 _ => exact ⟨[], u, .nil u, invu, hp0, fun _ h => nomatch h⟩
    | succ m ih =>
      intro u invu hpub hk
      by_cases hdone : u.pc (g.k17Agent dst pid) = none
      · exact ⟨[], u, .nil u, invu, hdone, fun _ h => nomatch h⟩
      · have hex : ∃ u1, step (g.t07Launch w) u (.agent (g.k17Agent dst pid)) u1 := by
          by_contra hno
          apply g.inv_no_fault w invu; left
          cases hpc : u.pc (g.k17Agent dst pid) with
          | none => exact False.elim (hdone hpc)
          | some cur =>
            refine ⟨g.k17Agent dst pid, cur, hpc, hno, ?_⟩
            cases cur with
            | ready _ => trivial
            | waiting h0 t0 k0 =>
              rintro ⟨_, pre, x, post, mid, vs, hlist, hfg, _, _, hblk⟩
              cases invu.k17Ctrl dst pid with
              | atStart hp0 _ _ => rw [hp0] at hpc; cases hpc
              | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hp0] at hpc; cases hpc
              | retired hp0 _ => rw [hp0] at hpc; cases hpc
              | waitingAt turn q ht _ hhi hp0 _ _ _ _ =>
                rw [hp0] at hpc; cases Option.some.inj hpc
                have hcov := cfg.tile_coverage (cfg.tile_lt_total pid.isLt ht)
                have hqLt : q < g.w := lt_of_le_of_lt hhi hcov.2.2.2.2.2.1
                have hready_val : u.mem.cell (g.readyCell dst.val q) = MemCell.of .nat g.value := by
                  rcases hpub ⟨q, hqLt⟩ with heq | hdel
                  · have : q = dst.val := congrArg Fin.val heq; subst this; exact invu.readySelf dst
                  · by_cases heq : (⟨q, hqLt⟩ : Fin g.w) = dst
                    · have : q = dst.val := congrArg Fin.val heq; subst this; exact invu.readySelf dst
                    · exact ((invu.sliceMem dst ⟨q, hqLt⟩ heq).1 hdel).1
                cases pre with
                | nil =>
                  simp only [List.nil_append, List.cons.injEq] at hlist
                  obtain ⟨rfl, rfl⟩ := hlist; cases hfg
                  rcases hblk with hpf | ⟨_, _, _, _, actual, _, hwE, hcnt, hnh⟩
                  · exact not_pendingFence_of_wait rfl hpf
                  · simp only [Shape.waitEvent, Event.wait.injEq] at hwE
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hwE
                    change (u.mem.cell (g.readyCell dst.val q)).readAs .nat = some actual at hcnt
                    rw [hready_val] at hcnt
                    have := Option.some.inj hcnt; subst this; exact hnh rfl
                | cons _ pre' => cases pre' <;> simp at hlist
        obtain ⟨u1, hst⟩ := hex
        have inv1 := g.step_inv w invu hst
        have hpub1 : ∀ src : Fin g.w, g.SlicePublished dst src u1.history := by
          intro src
          rcases hpub src with rfl | hd
          · exact Or.inl rfl
          · exact Or.inr (g.step_preserves_deliv hst hd)
        have hdrop : fuel u1 ≤ m := by
          cases hst with
          | @segment _ pc0 _ _ atPC _ _ _ _ =>
            cases invu.k17Ctrl dst pid with
            | atStart hp0 hgd _ =>
              dsimp only [fuel] at hk
              rw [hp0] at atPC hk; cases Option.some.inj atPC
              simp only [fuel, Function.update_self, t07Launch, g.classify_k17, k17Program, if_pos hgd,
                Next.cursor, Shape.waitEvent, Nat.sub_zero] at hk ⊢
              omega
            | waitingAt _ _ _ _ _ hp0 _ _ _ _ => rw [hp0] at atPC; cases atPC
            | retired hp0 _ => rw [hp0] at atPC; cases atPC
            | readyAfterWait turn q ht _ hhi hp0 hwr _ _ _ =>
              dsimp only [fuel] at hk
              rw [hp0] at atPC hk; cases Option.some.inj atPC
              have hgd : g.k17WaitGuard dst pid.val turn q (some (MemCell.of .nat g.value)) (u.mem.view (g.k17Agent dst pid)) :=
                ⟨ht, hhi, rfl, hwr⟩
              have hcov := cfg.tile_coverage (cfg.tile_lt_total pid.isLt ht)
              have hqLtW : q < g.w := lt_of_le_of_lt hhi hcov.2.2.2.2.2.1
              by_cases hqLt : q < (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)
              · simp only [fuel, Function.update_self, t07Launch, g.classify_k17, k17Program, if_pos hgd,
                  if_pos hqLt, Next.cursor, Shape.waitEvent] at hk ⊢
                omega
              · by_cases hnext : turn + 1 < (g.shape dst).ctaTurns pid.val
                · simp only [fuel, Function.update_self, t07Launch, g.classify_k17, k17Program, if_pos hgd,
                    if_neg hqLt, if_pos hnext, Next.cursor, Shape.waitEvent] at hk ⊢
                  have hnext' : turn + 1 < cfg.ctaTurns pid.val := hnext
                  have hsub : (cfg.ctaTurns pid.val - turn) * (2 * g.w + 4) =
                      (cfg.ctaTurns pid.val - (turn + 1)) * (2 * g.w + 4) + (2 * g.w + 4) := by
                    have : cfg.ctaTurns pid.val - turn = (cfg.ctaTurns pid.val - (turn + 1)) + 1 := by omega
                    rw [this, Nat.add_mul, one_mul]
                  omega
                · simp only [fuel, Function.update_self, t07Launch, g.classify_k17, k17Program, if_pos hgd,
                    if_neg hqLt, if_neg hnext, Next.cursor]
                  exact Nat.zero_le _
          | @fire _ _ _ _ _ vs0 atPC _ _ =>
            cases invu.k17Ctrl dst pid with
            | atStart hp0 _ _ => rw [hp0] at atPC; cases atPC
            | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hp0] at atPC; cases atPC
            | retired hp0 _ => rw [hp0] at atPC; cases atPC
            | waitingAt turn q ht _ _ hp0 _ _ _ _ =>
              dsimp only [fuel] at hk
              rw [hp0] at atPC hk; cases Option.some.inj atPC
              simp only [fuel, Function.update_self, Shape.waitEvent] at hk ⊢
              omega
        obtain ⟨sched', f, hrun', invf, hdonef, hch'⟩ := ih u1 inv1 hpub1 hdrop
        exact ⟨.agent (g.k17Agent dst pid) :: sched', f, .cons hst hrun', invf, hdonef, fun c hc => by
          rcases List.mem_cons.mp hc with rfl | hm
          · rfl
          · exact hch' c hm⟩
  exact go (fuel s) s inv hallPub (le_refl _)

/-- Helper: preserve `pc a = none` across any `Run` once `a` has retired. -/
private theorem run_preserves_none {w : CellWrites} {s f : Config T07PC} {cs : Schedule} {a : Agent}
    (hr : Run (g.t07Launch w) s cs f) (h0 : s.pc a = none) : f.pc a = none := by
  induction hr with
  | nil _ => exact h0
  | cons st _ ih =>
    apply ih; cases st with
    | @segment a0 _ _ _ atPC _ _ _ _ =>
      by_cases heq : a = a0
      · subst heq; rw [h0] at atPC; cases atPC
      · dsimp only; rw [Function.update_of_ne heq]; exact h0
    | @fire a0 _ _ _ _ _ atPC _ _ =>
      by_cases heq : a = a0
      · subst heq; rw [h0] at atPC; cases atPC
      · dsimp only; rw [Function.update_of_ne heq]; exact h0
    | deliver _ _ _ _ _ _ _ => exact h0

/-- Helper: preserve `SliceDelivered` across any `Run`. -/
private theorem run_preserves_deliv {w : CellWrites} {s f : Config T07PC} {cs : Schedule} {dst src : Fin g.w}
    (hr : Run (g.t07Launch w) s cs f) (h0 : g.SliceDelivered dst src s.history) :
    g.SliceDelivered dst src f.history := by
  induction hr with
  | nil _ => exact h0
  | cons st _ ih => exact ih (g.step_preserves_deliv st h0)

/-- Helper: fold a list of tasks over `Run` while preserving `Inv`, a choice predicate `Allow`,
and an extra monotone invariant `J`, accumulating a monotone property `P`. -/
private theorem run_for_all {α : Type*} (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    (Allow : Choice → Prop) (J : Config T07PC → Prop) (P : α → Config T07PC → Prop)
    (hJ : ∀ s f cs, Run (g.t07Launch w) s cs f → J s → J f)
    (hmono : ∀ x s f cs, Run (g.t07Launch w) s cs f → P x s → P x f)
    (hstep : ∀ x s, Inv g aIn bIn s → J s →
      ∃ cs f, Run (g.t07Launch w) s cs f ∧ Inv g aIn bIn f ∧ P x f ∧ ∀ c ∈ cs, Allow c) :
    ∀ (xs : List α) (s : Config T07PC), Inv g aIn bIn s → J s →
      ∃ cs f, Run (g.t07Launch w) s cs f ∧ Inv g aIn bIn f ∧ J f ∧ (∀ x ∈ xs, P x f) ∧
        ∀ c ∈ cs, Allow c := by
  intro xs; induction xs with
  | nil => intro s inv hj; exact ⟨[], s, .nil s, inv, hj, (fun _ h => nomatch h), (fun _ h => nomatch h)⟩
  | cons a rest ih =>
    intro s inv hj
    obtain ⟨cs1, s1, hr1, inv1, hpa, ha1⟩ := hstep a s inv hj
    have hj1 := hJ s s1 cs1 hr1 hj
    obtain ⟨cs2, f, hr2, invf, hjf, hprest, ha2⟩ := ih s1 inv1 hj1
    refine ⟨cs1 ++ cs2, f, catRun hr1 hr2, invf, hjf, ?_, fun c hc => by
      rcases List.mem_append.mp hc with h1 | h2
      · exact ha1 c h1
      · exact ha2 c h2⟩
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hmem
    · exact hmono x s1 f cs2 hr2 hpa
    · exact hprest x hmem

/-- Signed (K-T07.3, #163). **Every reachable finite prefix of `t07Launch` admits a finite continuation to completion**
(`CanCompleteFromEveryPrefix`):
1. Drain all direct writers (K18 + intra-node direct) and deliver their transfers;
2. Drain all relay writers (whose K18 hops are now delivered) and deliver their transfers;
3. Drain all K17 consumer CTAs (every slice is now published);
4. Drain any remaining pending transfers. -/
theorem t07_canCompleteFromEveryPrefix (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) : CanCompleteFromEveryPrefix (g.t07Launch w) init := by
  intro sched s hrun0
  have inv0 := g.run_inv w (g.init_inv w hinit) hrun0
  let allPairs : List (Fin g.w × Fin g.w) :=
    (List.finRange g.w).flatMap fun d => (List.finRange g.w).map fun sr => (d, sr)
  have hallPairs : ∀ d sr : Fin g.w, (d, sr) ∈ allPairs := fun d sr =>
    List.mem_flatMap.mpr ⟨d, List.mem_finRange d, List.mem_map.mpr ⟨sr, List.mem_finRange sr, rfl⟩⟩
  let allK17 : List (Fin g.w × Fin g.activeCtas) :=
    (List.finRange g.w).flatMap fun d => (List.finRange g.activeCtas).map fun p => (d, p)
  have hallK17 : ∀ (d : Fin g.w) (p : Fin g.activeCtas), (d, p) ∈ allK17 := fun d p =>
    List.mem_flatMap.mpr ⟨d, List.mem_finRange d, List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩⟩
  -- Phase 1: finish all directK18 and directIntra pairs
  let P1 : (Fin g.w × Fin g.w) → Config T07PC → Prop := fun p u =>
    (RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directK18 ∨
     RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directIntra) →
    u.pc (g.sliceWriter p.1 p.2) = none ∧ g.SliceDelivered p.1 p.2 u.history
  obtain ⟨cs1, s1, hr1, inv1, _, hp1, _⟩ := g.run_for_all w (fun _ => True) (fun _ => True) P1
    (fun _ _ _ _ _ => trivial)
    (fun p x y cs hr hpx hd => ⟨g.run_preserves_none hr (hpx hd).1, g.run_preserves_deliv hr (hpx hd).2⟩)
    (fun p u invu _ => by
      by_cases hd : RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directK18 ∨
          RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directIntra
      · have hne : p.2 ≠ p.1 := by
          intro h; rcases hd with h1 | h1 <;> (simp [RelayOrder.writerPath, h] at h1)
        obtain ⟨cs, f, hr, invf, hpc, hdel, _⟩ := g.finish_direct_writer w invu hne hd
        exact ⟨cs, f, hr, invf, fun _ => ⟨hpc, hdel⟩, fun _ _ => trivial⟩
      · exact ⟨[], u, .nil u, invu, fun h => False.elim (hd h), fun _ _ => trivial⟩)
    allPairs s inv0 trivial
  -- Phase 2: finish all relayed pairs (every K18 hop is delivered in `s1`, preserved monotonically)
  let J2 : Config T07PC → Prop := fun u =>
    ∀ d sr : Fin g.w, P1 (d, sr) u
  have hJ2_s1 : J2 s1 := fun d sr => hp1 (d, sr) (hallPairs d sr)
  let P2 : (Fin g.w × Fin g.w) → Config T07PC → Prop := fun p u =>
    ∀ rel, RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .relayed rel →
      u.pc (g.relayWaitAgent p.2 p.1) = none ∧ u.pc (g.sliceWriter p.1 p.2) = none ∧ g.SliceDelivered p.1 p.2 u.history
  obtain ⟨cs2, s2, hr2, inv2, hJ2_s2, hp2, _⟩ := g.run_for_all w (fun _ => True) J2 P2
    (fun x y cs hr hj d sr hd => ⟨g.run_preserves_none hr (hj d sr hd).1, g.run_preserves_deliv hr (hj d sr hd).2⟩)
    (fun p x y cs hr hpx rel hpath => ⟨g.run_preserves_none hr (hpx rel hpath).1, g.run_preserves_none hr (hpx rel hpath).2.1, g.run_preserves_deliv hr (hpx rel hpath).2.2⟩)
    (fun p u invu hj => by
      cases hpath : RelayOrder.writerPath g.n g.l g.posL p.1 p.2 with
      | localBootstrap | directIntra | directK18 =>
        exact ⟨[], u, .nil u, invu, (fun _ h => by rw [hpath] at h; cases h), (fun _ _ => trivial)⟩
      | relayed rel =>
        have hsp := RelayOrder.writerPath_spec g.posL p.1 p.2 g.sliceSize; rw [hpath] at hsp
        have hne : p.2 ≠ p.1 := fun h => hsp.1 (by rw [h])
        have hrel_path : RelayOrder.writerPath g.n g.l g.posL rel p.2 = .directK18 := by
          have hne1 : p.2 ≠ rel := Ne.symm hsp.2.2.2.2.2.1
          have hnd1 : p.2.val / g.l ≠ rel.val / g.l := by rw [hsp.2.2.2.1]; exact hsp.1
          have hlc1 : p.2.val % g.l = rel.val % g.l := hsp.2.2.2.2.1.symm
          simp [RelayOrder.writerPath, hnd1, hlc1]; exact hne1
        have hhop1 : g.SliceDelivered rel p.2 u.history := (hj rel p.2 (Or.inl hrel_path)).2
        obtain ⟨cs, f, hr, invf, hpcW, hpcP, hdel, _⟩ := g.finish_relay_writer w invu hne hpath hhop1
        exact ⟨cs, f, hr, invf, fun r' hr' => by rw [hpath] at hr'; cases hr'; exact ⟨hpcW, hpcP, hdel⟩, fun _ _ => trivial⟩)
    allPairs s1 inv1 hJ2_s1
  -- Now EVERY slice `(dst, src)` is published AND every non-local slice writer + relay waiter has `pc = none`!
  let J3 : Config T07PC → Prop := fun u =>
    (∀ d sr : Fin g.w, sr ≠ d → u.pc (g.sliceWriter d sr) = none ∧ g.SliceDelivered d sr u.history) ∧
    (∀ d sr rel : Fin g.w, RelayOrder.writerPath g.n g.l g.posL d sr = .relayed rel → u.pc (g.relayWaitAgent sr d) = none)
  have hJ3_s2 : J3 s2 := by
    refine ⟨fun d sr hne => ?_, fun d sr rel hpath => (hp2 (d, sr) (hallPairs d sr) rel hpath).1⟩
    cases hpath : RelayOrder.writerPath g.n g.l g.posL d sr with
    | localBootstrap =>
      have hsp := RelayOrder.writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
      exact False.elim (hne hsp)
    | directIntra => exact hJ2_s2 d sr (Or.inr hpath)
    | directK18 => exact hJ2_s2 d sr (Or.inl hpath)
    | relayed rel => exact (hp2 (d, sr) (hallPairs d sr) rel hpath).2
  -- Phase 3: finish all K17 consumer CTAs
  let P3 : (Fin g.w × Fin g.activeCtas) → Config T07PC → Prop := fun dp u =>
    u.pc (g.k17Agent dp.1 dp.2) = none
  obtain ⟨cs3, s3, hr3, inv3, hJ3_s3, hp3, _⟩ := g.run_for_all w (fun _ => True) J3 P3
    (fun x y cs hr hj => ⟨fun d sr hne => ⟨g.run_preserves_none hr (hj.1 d sr hne).1, g.run_preserves_deliv hr (hj.1 d sr hne).2⟩,
      fun d sr rel hp => g.run_preserves_none hr (hj.2 d sr rel hp)⟩)
    (fun dp x y cs hr hpc => g.run_preserves_none hr hpc)
    (fun dp u invu hj => by
      have hallPub : ∀ sr : Fin g.w, g.SlicePublished dp.1 sr u.history := fun sr =>
        if heq : sr = dp.1 then Or.inl heq else Or.inr (hj.1 dp.1 sr heq).2
      obtain ⟨cs, f, hr, invf, hpc, _⟩ := g.finish_k17_cta w invu dp.1 dp.2 hallPub
      exact ⟨cs, f, hr, invf, hpc, fun _ _ => trivial⟩)
    allK17 s2 inv2 hJ3_s2
  -- Phase 4: drain any remaining pending transfers (already empty, since every slice is delivered,
  -- but `drain_pending` handles it unconditionally!)
  obtain ⟨cs4, final, hr4, inv4, hpend4, _⟩ := g.drain_pending w s3.pending.length s3 inv3 rfl
  have hrTotal : Run (g.t07Launch w) s (cs1 ++ cs2 ++ cs3 ++ cs4) final :=
    catRun (catRun (catRun hr1 hr2) hr3) hr4
  refine ⟨cs1 ++ cs2 ++ cs3 ++ cs4, final, hrTotal, ?_, fun o ho => by rw [hpend4] at ho; cases ho⟩
  intro a
  cases hcls : g.classifyAgent a with
  | idle => exact inv4.idlePC a hcls
  | k18 src i =>
    have ha : a = g.k18Agent src i := g.classifyAgent_eq_k18 hcls
    subst ha
    let dst := g.k18Dst src i
    have hne : src ≠ dst := by
      have hav := Routing.avoids_home_node g.posL src i
      intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
    rw [← g.sliceWriter_k18 src i]
    exact g.run_preserves_none hr4 (hJ3_s3.1 dst src hne).1
  | intra src dst hnode hne =>
    have ha : a = g.intraAgent src dst := g.classifyAgent_eq_intra hcls
    subst ha
    rw [← g.sliceWriter_directIntra hnode hne]
    exact g.run_preserves_none hr4 (hJ3_s3.1 dst src hne).1
  | relayWait src dst hnode hloc =>
    have ha : a = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls
    subst ha
    have hne : src ≠ dst := fun h => hnode (by rw [h])
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed (RelayOrder.relayRank g.n g.l g.posL dst src) := by
      simp [RelayOrder.writerPath, hnode, hloc]; exact hne
    exact g.run_preserves_none hr4 (hJ3_s3.2 dst src _ hpath)
  | relayPut src dst hnode hloc =>
    have ha : a = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls
    subst ha
    have hne : src ≠ dst := fun h => hnode (by rw [h])
    rw [← g.sliceWriter_relayed hnode hloc]
    exact g.run_preserves_none hr4 (hJ3_s3.1 dst src hne).1
  | k17 dst pid =>
    have ha : a = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls
    subst ha
    exact g.run_preserves_none hr4 (hp3 (dst, pid) (hallK17 dst pid))

/-- Signed (K-T07.3, #163). **Existence of a completing race-free schedule** (`Completes`). -/
theorem t07_completes (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) : Completes (g.t07Launch w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    g.t07_canCompleteFromEveryPrefix w hinit [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, g.t07_drf w hinit order sched final hrun⟩

/-- **Int32 swizzle fit for every executed tile of `t07Launch`**:
consumes `g.swizzleFit` (`Geometry.swizzleShapeBound`) and `g.accepts` (`Geometry.launchAccepts`)
to prove that for every destination rank `dst`, every active CTA `pid < g.activeCtas`, and
every assigned turn `turn < (g.shape dst).ctaTurns pid`, signed-width `Persistent.swizzle32`
on the tile's pre-swizzle raw row equals the S3 unbounded-integer physical row
`(g.shape dst).physRow ((g.shape dst).tileId pid turn)`. -/
theorem t07_swizzle32_exact (dst : Fin g.w) (pid : Fin g.activeCtas) (turn : Nat)
    (hturn : turn < (g.shape dst).ctaTurns pid.val) :
    Persistent.swizzle32 g.w g.l g.rows g.bm dst.val
        ((g.shape dst).rawRow ((g.shape dst).tileId pid.val turn)) =
      ((g.shape dst).physRow ((g.shape dst).tileId pid.val turn) : Int) := by
  have hlt : (g.shape dst).tileId pid.val turn < (g.shape dst).total :=
    (g.shape dst).tile_lt_total pid.isLt hturn
  have hraw : (g.shape dst).rawRow ((g.shape dst).tileId pid.val turn) < Geometry.cdiv (g.w * g.rows) g.bm :=
    ((g.shape dst).tile_coverage hlt).1
  exact Persistent.swizzle32_exact (g.accepts dst.val dst.isLt) g.swizzleFit hraw

#axiomsClean t07_soundLaunch
#axiomsClean t07_drf
#axiomsClean t07_no_fault
#axiomsClean t07_implementsAll
#axiomsClean t07_relay_hb
#axiomsClean t07_canCompleteFromEveryPrefix
#axiomsClean t07_completes
#axiomsClean t07_swizzle32_exact
#print_trust_assumptions t07_implementsAll
#print_trust_assumptions t07_relay_hb
#print_trust_assumptions t07_swizzle32_exact

/-! ### Section 7: Negative example — skipping a tile's `source_pe` wait fails (#163) -/

/-- Negative K17 program variant for CTA `(dst0, pid0)`: identical to `k17Program` on every
non-initial PC, but on `.k17Start` it skips waiting on its turn-0 `source_pe` ready word(s)
and executes the quoted prologue + turn-0 GEMM segment directly (with `tile_ready = True`),
advancing straight to turn 1's wait (or finishing if `ctaTurns pid0 ≤ 1`). -/
def k17SkipFirstWaitProgram (dst0 : Fin g.w) (pid0 : Fin g.activeCtas) : AgentProgram T07PC :=
  let cfg := g.shape dst0
  let a := g.k17Agent dst0 pid0
  let ap := agentProgramLocal (cfg.k17Args a)
  let q0 := cfg.rankEnd (cfg.tileId pid0.val 0)
  { segment := fun pc =>
      match pc with
      | .k17Start =>
          { agent := a
            run := fun σ =>
              if g.k17StartGuard dst0 pid0.val (σ.view a) then
                match (ap.segment cfg.body.start).run σ with
                | some σ₁ => (ap.segment (cfg.resumedCursor pid0.val 0 q0)).run σ₁
                | none => none
              else none
            reads := fun σ =>
              if g.k17StartGuard dst0 pid0.val (σ.view a) then
                match (ap.segment cfg.body.start).run σ with
                | some σ₁ => (ap.segment (cfg.resumedCursor pid0.val 0 q0)).reads σ₁
                | none => ∅
              else ∅
            writes := fun σ =>
              if g.k17StartGuard dst0 pid0.val (σ.view a) then
                match (ap.segment cfg.body.start).run σ with
                | some σ₁ => (ap.segment (cfg.resumedCursor pid0.val 0 q0)).writes σ₁
                | none => ∅
              else ∅ }
      | other => (g.k17Program dst0 pid0).segment other
    next := fun pc σ =>
      match pc with
      | .k17Start =>
          if g.k17StartGuard dst0 pid0.val (σ.view a) then
            if 1 < cfg.ctaTurns pid0.val then
              let nb := cfg.rankBeg (cfg.tileId pid0.val 1)
              .emitGroup ⟨a, cfg.waitEvent nb, .noValue⟩ []
                (fun vs => .k17Wait 1 nb (vs.head?.join))
            else .finish
          else .finish
      | other => (g.k17Program dst0 pid0).next other σ }

/-- Negative launch variant identical to `t07Launch` except that K17 CTA `(dst0, pid0)` skips
its turn-0 `source_pe` wait (`k17SkipFirstWaitProgram`). -/
def t07SkipWaitLaunch (w : CellWrites) (dst0 : Fin g.w) (pid0 : Fin g.activeCtas) : Launch T07PC :=
  { g.t07Launch w with
    program := fun a =>
      if a = g.k17Agent dst0 pid0 then g.k17SkipFirstWaitProgram dst0 pid0
      else (g.t07Launch w).program a }

private def badTileSet (dst0 : Fin g.w) (pid0 : Fin g.activeCtas) : Set Addr :=
  { p | p.space = .global dst0.val ∧ (p.region, p.offset) ∈ (g.shape dst0).tileWriteSet pid0.val }

private def outProj (o : Outstanding) : Agent × Transfer × Option (List MemCell) :=
  (o.owner, o.transfer, o.values)

private theorem list_map_append_cons {α β : Type*} (f : α → β) {xs : List α} {pre post : List β} {b : β}
    (h : xs.map f = pre ++ b :: post) :
    ∃ pre' a' post', xs = pre' ++ a' :: post' ∧ pre'.map f = pre ∧ f a' = b ∧ post'.map f = post := by
  induction pre generalizing xs with
  | nil =>
    cases xs with
    | nil => simp at h
    | cons a rest =>
      simp only [List.map_cons, List.nil_append, List.cons.injEq] at h
      exact ⟨[], a, rest, rfl, rfl, h.1, h.2⟩
  | cons p ps ih =>
    cases xs with
    | nil => simp at h
    | cons a rest =>
      simp only [List.map_cons, List.cons_append, List.cons.injEq] at h
      obtain ⟨pre', a', post', hxs, hpre, ha, hpost⟩ := ih h.2
      exact ⟨a :: pre', a', post', by rw [hxs]; rfl, by simp [h.1, hpre], ha, hpost⟩

private structure SimBad (g : GlobalShape) (dst0 : Fin g.w) (pid0 : Fin g.activeCtas)
    (badCell : MemCell) (s1 u u' : Config T07PC) : Prop where
  cells : ∀ p, p ∉ g.badTileSet dst0 pid0 → u'.mem.cell p = u.mem.cell p
  sameLocal : ∀ c : Cta, Agent.cta c ≠ g.k17Agent dst0 pid0 → DistState.SameLocal (.cta c) u.mem u'.mem
  pc : ∀ a, a ≠ g.k17Agent dst0 pid0 → u'.pc a = u.pc a
  trace : u'.trace = u.trace
  pending : u'.pending.map outProj = u.pending.map outProj
  noFence : ∀ o ∈ u'.history, ∀ a m, o.event? ≠ some (a, .fence m)
  cVal : u'.mem.cell (g.cCell dst0.val ((g.shape dst0).offM pid0.val) ((g.shape dst0).offN pid0.val)) = badCell
  badLocal : DistState.SameLocal (g.k17Agent dst0 pid0) s1.mem u'.mem
  badPC : u'.pc (g.k17Agent dst0 pid0) = s1.pc (g.k17Agent dst0 pid0)

private theorem deliverMemory_sameLocal (w : CellWrites) (s : Machine) (o : Outstanding)
    (b : Bump) (old : Nat) (a : Agent) :
    DistState.SameLocal a s.mem (deliverMemory w s o b old) := by
  have fold_sl : ∀ (xs : List (Addr × MemCell)) (st : DistState),
      DistState.SameLocal a st (xs.foldl (fun acc (p, v) => w.put acc p v) st) := by
    intro xs; induction xs with
    | nil => intro st; rfl
    | cons x rest ih =>
      intro st; exact sameLocal_trans (w.local_frame st x.1 x.2 a) (ih (w.put st x.1 x.2))
  unfold deliverMemory bumpMem
  split
  · exact sameLocal_trans (fold_sl _ s.mem) (w.local_frame _ _ _ a)
  · exact fold_sl _ s.mem

private theorem cta_not_within_of_ne {c₁ c₂ : Cta} (hne : Agent.cta c₁ ≠ Agent.cta c₂) :
    ¬ Agent.within (.cta c₁) (.cta c₂) := by
  intro h; simp [Agent.within, Agent.cta?] at h; exact hne (by rw [h])

private theorem offN_lt_N (dst : Fin g.w) {t : Nat} (ht : t < g.total) :
    (g.shape dst).offN t < g.N := by
  have hcov := (g.shape dst).tile_coverage ht
  have h1 : (g.shape dst).colTile t < Geometry.cdiv g.N g.bn := hcov.2.1
  unfold Geometry.cdiv at h1
  have h2 := (Nat.lt_div_iff_mul_lt g.posBN).mp h1
  change (g.shape dst).colTile t * g.bn < g.N
  have := g.posN; have := g.posBN; omega

/-- Every step of `t07Launch` that does not step `badCta` simulates in `t07SkipWaitLaunch`. -/
private theorem simBad_step (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {dst0 : Fin g.w} {pid0 : Fin g.activeCtas} {badCell : MemCell} {s1 u u' v : Config T07PC}
    {c : Choice} (inv : Inv g aIn bIn u) (hsim : SimBad g dst0 pid0 badCell s1 u u')
    (hneC : c ≠ .agent (g.k17Agent dst0 pid0)) (hst : step (g.t07Launch w) u c v) :
    ∃ c' v', step (g.t07SkipWaitLaunch w dst0 pid0) u' c' v' ∧
      SimBad g dst0 pid0 badCell s1 v v' := by
  let L := g.t07Launch w
  let L' := g.t07SkipWaitLaunch w dst0 pid0
  let badCta := g.k17Agent dst0 pid0
  let r0 := (g.shape dst0).offM pid0.val
  let c0 := (g.shape dst0).offN pid0.val
  have hsymm : L'.symm = L.symm := rfl
  have hinitCnt : L'.initialCount = L.initialCount := rfl
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    have hnea : a ≠ badCta := fun h => hneC (by rw [h])
    have hprog : L'.program a = L.program a := by simp [L', L, t07SkipWaitLaunch, hnea, badCta]
    -- Also note `a` must be a `.cta cA` (non-CTAs are idle and have `pc = none`),
    -- and `seg.reads u.mem`, `seg.writes u.mem` are disjoint from `badTileSet dst0 pid0`.
    have hctaAndDisj : (∃ cA : Cta, a = .cta cA) ∧
        (∀ p ∈ seg.reads u.mem, p ∉ g.badTileSet dst0 pid0) ∧
        (∀ p ∈ seg.writes u.mem, p ∉ g.badTileSet dst0 pid0) := by
      cases hcls : g.classifyAgent a with
      | idle =>
        have hnone := inv.idlePC a hcls
        rw [hnone] at atPC; cases atPC
      | k18 src i =>
        have ha := g.classifyAgent_eq_k18 hcls
        refine ⟨⟨_, ha⟩, ?_, ?_⟩ <;> (
          rw [code]; simp only [t07Launch, hcls, k18Program]
          cases pc <;> simp [noopSegment, failSegment])
      | intra src dst _ _ =>
        have ha := g.classifyAgent_eq_intra hcls
        refine ⟨⟨_, ha⟩, ?_, ?_⟩ <;> (
          rw [code]; simp only [t07Launch, hcls, intraProgram]
          cases pc <;> simp [noopSegment, failSegment])
      | relayWait src dst _ _ =>
        have ha := g.classifyAgent_eq_relayWait hcls
        refine ⟨⟨_, ha⟩, ?_, ?_⟩ <;> (
          rw [code]; simp only [t07Launch, hcls, relayWaitProgram]
          cases pc <;> simp [noopSegment, failSegment])
      | relayPut src dst _ _ =>
        have ha := g.classifyAgent_eq_relayPut hcls
        refine ⟨⟨_, ha⟩, ?_, ?_⟩ <;> (
          rw [code]; simp only [t07Launch, hcls, relayPutProgram]
          cases pc <;> simp [noopSegment, failSegment])
      | k17 dst' pid' =>
        have ha : a = g.k17Agent dst' pid' := g.classifyAgent_eq_k17 hcls
        subst ha
        refine ⟨⟨_, rfl⟩, ?_⟩
        cases inv.k17Ctrl dst' pid' with
        | waitingAt _ _ _ _ _ hp0 _ _ _ _ => rw [hp0] at atPC; cases atPC
        | retired hp0 _ => rw [hp0] at atPC; cases atPC
        | atStart hp0 hgd _ =>
          rw [hp0] at atPC; cases Option.some.inj atPC
          obtain ⟨cut, hprep, _, hcut_empty, _, _⟩ :=
            (g.shape dst').prepare_start (a := g.k17Agent dst' pid') rfl rfl
              (u.mem.view (g.k17Agent dst' pid')) pid'.val hgd.1 pid'.isLt hgd.2.1 hgd.2.2.1 hgd.2.2.2
          have hprepLoc : prepareLocal ((g.shape dst').k17Args (g.k17Agent dst' pid')) (g.shape dst').body.start u.mem = some cut := by
            simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
            exact hprep
          have hed : enterDist ((g.shape dst').k17Args (g.k17Agent dst' pid')) (g.shape dst').body.start u.mem = some u.mem := rfl
          have harg : ((g.shape dst').k17Args (g.k17Agent dst' pid')).agent = g.k17Agent dst' pid' := rfl
          have hf := hcut_empty (u.mem.view (g.k17Agent dst' pid'))
          have hrd : seg.reads u.mem = ∅ := by
            rw [code]; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
            ext p; simp [Segment.ofStmts, hf]
          have hwr : seg.writes u.mem = ∅ := by
            rw [code]; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
            ext p; simp [Segment.ofStmts, hf]
          rw [hrd, hwr]; exact ⟨(fun _ h => nomatch h), (fun _ h => nomatch h)⟩
        | readyAfterWait turn' q' ht' _ hhi' hp0 hwr' _ _ _ =>
          rw [hp0] at atPC; cases Option.some.inj atPC
          have hgd : g.k17WaitGuard dst' pid'.val turn' q' (some (MemCell.of .nat g.value)) (u.mem.view (g.k17Agent dst' pid')) :=
            ⟨ht', hhi', rfl, hwr'⟩
          have harg : ((g.shape dst').k17Args (g.k17Agent dst' pid')).agent = g.k17Agent dst' pid' := rfl
          by_cases hlt : q' < (g.shape dst').rankEnd ((g.shape dst').tileId pid'.val turn')
          · obtain ⟨cut, hprep, _, hcut_empty, _, _⟩ :=
              (g.shape dst').prepare_next_wait (a := g.k17Agent dst' pid') rfl rfl
                (u.mem.view (g.k17Agent dst' pid')) pid'.val turn' q' pid'.isLt ht' hlt hwr'
            have hprepLoc : prepareLocal ((g.shape dst').k17Args (g.k17Agent dst' pid'))
                ((g.shape dst').resumedCursor pid'.val turn' q') u.mem = some cut := by
              simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
              exact hprep
            let sEnt := (u.mem.view (g.k17Agent dst' pid')).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
            have hres_eq := resumedCursor_eq g dst' pid'.val turn' q'
            have hent : ((g.shape dst').resumedCursor pid'.val turn' q').enter (u.mem.view (g.k17Agent dst' pid')) = some sEnt := by
              rw [hres_eq]; unfold Cursor.enter
              simp only [Shape.waitCursor, TileShape.product, List.range_one, List.mapM_cons, List.mapM_nil,
                List.lookup, beq_self_eq_true, sEnt]; rfl
            have hed : enterDist ((g.shape dst').k17Args (g.k17Agent dst' pid'))
                ((g.shape dst').resumedCursor pid'.val turn' q') u.mem =
                some (u.mem.setView (g.k17Agent dst' pid') sEnt) := by
              have hretSome : ((g.shape dst').resumedCursor pid'.val turn' q').returned.isNone = Bool.false := by
                rw [hres_eq]; rfl
              dsimp only [enterDist, Shape.k17Args]
              rw [hretSome]; simp [hent]
            have hvs : (u.mem.setView (g.k17Agent dst' pid') sEnt).view (g.k17Agent dst' pid') = sEnt :=
              view_setView_of_enter (c := ⟨dst'.val, [pid'.val, 2]⟩) rfl u.mem hent
            have hf := hcut_empty sEnt
            have hrd : seg.reads u.mem = ∅ := by
              rw [code]; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
              ext p; simp [Segment.ofStmts, hvs, hf]
            have hwr : seg.writes u.mem = ∅ := by
              rw [code]; simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg]
              ext p; simp [Segment.ofStmts, hvs, hf]
            rw [hrd, hwr]; exact ⟨(fun _ h => nomatch h), (fun _ h => nomatch h)⟩
          · have hqEq : q' = (g.shape dst').rankEnd ((g.shape dst').tileId pid'.val turn') := by omega
            subst hqEq
            obtain ⟨cut, hprep, hent, hfoot_rd, hfoot_wr, _, _, _⟩ :=
              (g.shape dst').prepare_turn_finish (a := g.k17Agent dst' pid') rfl rfl
                (u.mem.view (g.k17Agent dst' pid')) pid'.val turn' pid'.isLt ht' hwr'
            have hprepLoc : prepareLocal ((g.shape dst').k17Args (g.k17Agent dst' pid'))
                ((g.shape dst').resumedCursor pid'.val turn' ((g.shape dst').rankEnd ((g.shape dst').tileId pid'.val turn'))) u.mem = some cut := by
              simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
              exact hprep
            let sEnt := (u.mem.view (g.k17Agent dst' pid')).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
            have hres_eq := resumedCursor_eq g dst' pid'.val turn' ((g.shape dst').rankEnd ((g.shape dst').tileId pid'.val turn'))
            have hed : enterDist ((g.shape dst').k17Args (g.k17Agent dst' pid'))
                ((g.shape dst').resumedCursor pid'.val turn' ((g.shape dst').rankEnd ((g.shape dst').tileId pid'.val turn'))) u.mem =
                some (u.mem.setView (g.k17Agent dst' pid') sEnt) := by
              have hretSome : ((g.shape dst').resumedCursor pid'.val turn' ((g.shape dst').rankEnd ((g.shape dst').tileId pid'.val turn'))).returned.isNone = Bool.false := by
                rw [hres_eq]; rfl
              dsimp only [enterDist, Shape.k17Args]
              rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent, Option.bind_some, pure, sEnt]; rfl
            have hvs : (u.mem.setView (g.k17Agent dst' pid') sEnt).view (g.k17Agent dst' pid') = sEnt :=
              view_setView_of_enter (c := ⟨dst'.val, [pid'.val, 2]⟩) rfl u.mem hent
            constructor
            · intro p hp hbad
              rw [code] at hp
              simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
                Segment.ofStmts, hvs] at hp
              obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
              have htrd := hfoot_rd hmem
              have hplain : reg.name.toList.head? ≠ some '@' := by
                rcases htrd with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
              rw [viewName_address_plain (g.k17Agent dst' pid') reg off hplain] at hbad
              rcases htrd with ⟨hreg, _⟩ | ⟨hreg, _⟩
              · exact (by decide : ("A" : RegionName) ≠ "C") (hreg.symm.trans hbad.2.1)
              · exact (by decide : ("B" : RegionName) ≠ "C") (hreg.symm.trans hbad.2.1)
            · intro p hp hbad
              rw [code] at hp
              simp only [t07Launch, hcls, k17Program, if_pos hgd, agentProgramLocal, hprepLoc, hed, harg,
                Segment.ofStmts, hvs] at hp
              obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
              have htwr := hfoot_wr hmem
              have hregC : reg = "C" := htwr.1
              have hplain : reg.name.toList.head? ≠ some '@' := by rw [hregC]; decide
              rw [viewName_address_plain (g.k17Agent dst' pid') reg off hplain] at hbad
              have hdstEq : dst' = dst0 := Fin.ext (by have := hbad.1; simp [k17Agent, Agent.rankOf] at this; exact this)
              subst hdstEq
              have hpidNe : pid' ≠ pid0 := fun heq => hnea (by rw [heq])
              have htNe : (g.shape dst').tileId pid'.val turn' ≠ pid0.val := by
                intro heq
                have hmod := congrArg (· % g.sms.val) heq
                unfold Shape.tileId at hmod
                have h1 : pid'.val < g.sms.val := lt_of_lt_of_le pid'.isLt (min_le_left ..)
                have h2 : pid0.val < g.sms.val := lt_of_lt_of_le pid0.isLt (min_le_left ..)
                change (pid'.val + turn' * g.sms.val) % g.sms.val = pid0.val % g.sms.val at hmod
                rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2] at hmod
                exact hpidNe (Fin.ext hmod)
              have ht1Lt : (g.shape dst').tileId pid'.val turn' < g.total :=
                (g.shape dst').tile_lt_total pid'.isLt ht'
              have ht0Lt : pid0.val < g.total := lt_of_lt_of_le pid0.isLt (min_le_right ..)
              exact g.tileWriteSet_disjoint dst' ht1Lt ht0Lt htNe htwr hbad.2
    obtain ⟨⟨cA, rfl⟩, hdisjR, hdisjW⟩ := hctaAndDisj
    have hsound := (g.t07_soundLaunch w).footprints (.cta cA) pc
    rw [← code] at hsound
    have hag : DistState.AgreesOn (seg.reads u.mem) u.mem u'.mem := fun p hp =>
      (hsim.cells p (hdisjR p hp)).symm
    have hsl : DistState.SameLocal seg.agent u.mem u'.mem := by
      rw [owner]; exact hsim.sameLocal cA hnea
    obtain ⟨hrdEq, hwrEq, hrunDet⟩ := hsound.reads_determine u.mem u'.mem hag hsl
    obtain ⟨mem', hrun', hagW, hsl'⟩ := hrunDet mem success
    have hnextEq : (L'.program (.cta cA)).next pc u'.mem = (L.program (.cta cA)).next pc u.mem := by
      rw [hprog]
      have hnl := (g.t07_soundLaunch w).localNext (.cta cA) pc u.mem u'.mem
      rw [← code] at hnl
      exact (hnl hag hsl).symm
    have hst' : step L' u' (.agent (.cta cA)) { u' with
        mem := mem'
        history := u'.history ++ [.segment (.cta cA) (seg.reads u'.mem) (seg.writes u'.mem)]
        pc := Function.update u'.pc (.cta cA) (((L'.program (.cta cA)).next pc u'.mem).cursor) } :=
      step.segment (by rw [hsim.pc (.cta cA) hnea]; exact atPC) (by rw [hprog, code]) owner
        (fun p hp => by
          rw [hrdEq, hwrEq] at hp
          have ha0 := access p hp
          rw [hsymm, hsim.trace]
          exact ha0)
        hrun'
    refine ⟨.agent (.cta cA), _, hst', ?_⟩
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro p hnot
      by_cases hpw : p ∈ seg.writes u.mem
      · exact (hagW p hpw).symm
      · rw [hsound.frame u'.mem mem' hrun' p (by rw [hwrEq]; exact hpw),
            hsound.frame u.mem mem success p hpw, hsim.cells p hnot]
    · intro cB hneb
      by_cases hba : Agent.cta cB = Agent.cta cA
      · rw [hba]; rw [owner] at hsl'; exact hsl'
      · have hnw1 : ¬ Agent.within (.cta cB) seg.agent := by rw [owner]; exact cta_not_within_of_ne hba
        have hnw2 : ¬ Agent.within seg.agent (.cta cB) := by rw [owner]; exact cta_not_within_of_ne (Ne.symm hba)
        have h1 := (hsound.confined u.mem mem success).2 (.cta cB) hnw1 hnw2
        have h2 := (hsound.confined u'.mem mem' hrun').2 (.cta cB) hnw1 hnw2
        exact sameLocal_trans (sameLocal_symm' h1) (sameLocal_trans (hsim.sameLocal cB hneb) h2)
    · intro b hneb
      by_cases hba : b = .cta cA
      · subst hba; dsimp only; rw [Function.update_self, Function.update_self, hnextEq]
      · dsimp only; rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hsim.pc b hneb
    · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.append_nil]
      exact hsim.trace
    · exact hsim.pending
    · intro o ho a0 m0
      rcases List.mem_append.mp ho with h1 | h2
      · exact hsim.noFence o h1 a0 m0
      · simp only [List.mem_singleton] at h2; subst h2; simp [Occurrence.event?]
    · have hnotin : g.cCell dst0.val r0 c0 ∉ seg.writes u'.mem := by
        rw [hwrEq]
        intro hmem
        apply hdisjW _ hmem
        have ht0Lt : pid0.val < g.total := lt_of_lt_of_le pid0.isLt (min_le_right ..)
        have hcov0 := (g.shape dst0).tile_coverage ht0Lt
        exact ⟨rfl, rfl, r0, c0, rfl, le_rfl, Nat.lt_add_of_pos_right g.posBM, hcov0.2.2.2.1, le_rfl,
          Nat.lt_add_of_pos_right g.posBN, g.offN_lt_N dst0 ht0Lt⟩
      rw [hsound.frame u'.mem mem' hrun' _ hnotin]
      exact hsim.cVal
    · have hnw1 : ¬ Agent.within badCta seg.agent := by rw [owner]; exact cta_not_within_of_ne (Ne.symm hnea)
      have hnw2 : ¬ Agent.within seg.agent badCta := by rw [owner]; exact cta_not_within_of_ne hnea
      have hconf := (hsound.confined u'.mem mem' hrun').2 badCta hnw1 hnw2
      exact sameLocal_trans hsim.badLocal hconf
    · dsimp only; rw [Function.update_of_ne (Ne.symm hnea)]; exact hsim.badPC
  | @fire a h t k final0 values atPC owned events =>
    have hnea : a ≠ badCta := fun h => hneC (by rw [h])
    have hsingle : t = [] ∧
        ((∃ p cmp n m, h.event = .wait (.word p) cmp n m ∧ (p.region = "ready" ∨ p.region = "t07_relay_stream")) ∨
         (∃ p n, h.event = .bump ⟨.word p, .add, n, .atomic .gpu .release⟩ ∧ h.data = .noValue ∧ p.region = "t07_relay_stream") ∨
         (∃ tr, h.event = .initiate tr ∧ ∀ p ∈ tr.src, p.region = "A")) := by
      cases hcls : g.classifyAgent a with
      | idle => rw [inv.idlePC a hcls] at atPC; cases atPC
      | k18 src i =>
        have ha := g.classifyAgent_eq_k18 hcls; subst ha
        let dst := g.k18Dst src i
        have hne : src ≠ dst := by
          have hav := Routing.avoids_home_node g.posL src i
          intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
        have hpath := g.k18Dst_path src i
        have hw := g.sliceWriter_k18 src i
        cases inv.writerCtrl dst src hne with
        | k18Before i' hp' hw' hpc' _ _ =>
          have hi' : i' = i := by
            have := hw'.symm.trans hw
            simp [k18Agent] at this; exact Fin.ext this
          subst hi'
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases Option.some.inj atPC
            refine ⟨rfl, Or.inr (Or.inr ⟨_, rfl, fun p hp => ?_⟩)⟩
            have htr : g.sliceTransfer dst src = g.copyTransfer src.val src.val dst.val := by
              unfold sliceTransfer; rw [hpath]
            rw [htr] at hp; exact ((g.sliceCells_mem_iff ..).mp hp).2.1
        | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
        | afterInit hvp _ =>
          rw [hpath, hw] at hvp; rcases hvp with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases atPC
      | intra src dst hnode hne =>
        have ha := g.classifyAgent_eq_intra hcls; subst ha
        have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra := by
          simp [RelayOrder.writerPath, hnode]; exact hne
        have hw := g.sliceWriter_directIntra hnode hne
        cases inv.writerCtrl dst src hne with
        | intraBefore _ hpc' _ _ =>
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases Option.some.inj atPC
            refine ⟨rfl, Or.inr (Or.inr ⟨_, rfl, fun p hp => ?_⟩)⟩
            have htr : g.sliceTransfer dst src = g.copyTransfer src.val src.val dst.val := by
              unfold sliceTransfer; rw [hpath]
            rw [htr] at hp; exact ((g.sliceCells_mem_iff ..).mp hp).2.1
        | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePutWait _ hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | relayBeforePut _ hp' _ _ _ _ _ => rw [hpath] at hp'; cases hp'
        | afterInit hvp _ =>
          rw [hpath, hw] at hvp; rcases hvp with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases atPC
      | relayWait src dst hnode hloc =>
        have ha := g.classifyAgent_eq_relayWait hcls; subst ha
        have hne : src ≠ dst := fun heq => hnode (by rw [heq])
        have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed (RelayOrder.relayRank g.n g.l g.posL dst src) := by
          simp [RelayOrder.writerPath, hnode, hloc]; exact hne
        cases inv.relayWaitCtrl dst src _ hpath with
        | beforeWait hpc' _ =>
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases Option.some.inj atPC
            exact ⟨rfl, Or.inl ⟨_, _, _, _, rfl, Or.inl rfl⟩⟩
        | beforeMark hpc' _ _ _ =>
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases Option.some.inj atPC
            exact ⟨rfl, Or.inr (Or.inl ⟨_, _, rfl, rfl, rfl⟩)⟩
        | afterMark hpc' _ _ _ =>
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases atPC
      | relayPut src dst hnode hloc =>
        have ha := g.classifyAgent_eq_relayPut hcls; subst ha
        have hne : src ≠ dst := fun heq => hnode (by rw [heq])
        have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed (RelayOrder.relayRank g.n g.l g.posL dst src) := by
          simp [RelayOrder.writerPath, hnode, hloc]; exact hne
        have hw := g.sliceWriter_relayed hnode hloc
        cases inv.writerCtrl dst src hne with
        | relayBeforePutWait r' hp' hpc' _ _ =>
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases Option.some.inj atPC
            exact ⟨rfl, Or.inl ⟨_, _, _, _, rfl, Or.inr rfl⟩⟩
        | relayBeforePut r' hp' hpc' _ _ _ _ =>
          rcases hpc' with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases Option.some.inj atPC
            refine ⟨rfl, Or.inr (Or.inr ⟨_, rfl, fun p hp => ?_⟩)⟩
            have htr : g.sliceTransfer dst src = g.copyTransfer (RelayOrder.relayRank g.n g.l g.posL dst src).val src.val dst.val := by
              unfold sliceTransfer; rw [hpath]
            rw [htr] at hp; exact ((g.sliceCells_mem_iff ..).mp hp).2.1
        | k18Before _ hp' _ _ _ _ => rw [hpath] at hp'; cases hp'
        | intraBefore hp' _ _ _ => rw [hpath] at hp'; cases hp'
        | afterInit hvp _ =>
          rw [hpath, hw] at hvp; rcases hvp with h1 | h2
          · rw [h1] at atPC; cases atPC
          · rw [h2] at atPC; cases atPC
      | k17 dst' pid' =>
        have ha := g.classifyAgent_eq_k17 hcls; subst ha
        cases inv.k17Ctrl dst' pid' with
        | atStart hp0 _ _ => rw [hp0] at atPC; cases atPC
        | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hp0] at atPC; cases atPC
        | retired hp0 _ => rw [hp0] at atPC; cases atPC
        | waitingAt _ q' _ _ _ hp0 _ _ _ _ =>
          rw [hp0] at atPC; cases Option.some.inj atPC
          exact ⟨rfl, Or.inl ⟨_, _, _, _, rfl, Or.inl rfl⟩⟩
    obtain ⟨rfl, hkind⟩ := hsingle
    cases events with
    | cons hacc havail hord hfire hrest =>
      cases hrest
      rcases hkind with ⟨p, cmp, n, m, hev, hreg⟩ | ⟨p, n, hev, hdata, hreg⟩ | ⟨tr, hev, hsrc⟩
      · cases hfire with
        | wait a0 c0 cmp0 n0 m0 old0 hread henab =>
          simp only [Event.wait.injEq] at hev
          obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
          have hnotBad : p ∉ g.badTileSet dst0 pid0 := fun hb =>
            hreg.elim (fun hr => (by decide : ("ready" : RegionName) ≠ "C") (hr.symm.trans hb.2.1))
              (fun hm => (by decide : ("t07_relay_stream" : RegionName) ≠ "C") (hm.symm.trans hb.2.1))
          have hread' : u'.toMachine.count? L'.initialCount (.word p) = some old0 := by
            change (u'.mem.cell p).readAs .nat = some old0
            rw [hsim.cells p hnotBad]; exact hread
          have hfg' : FireGroup L' a u'.toMachine [⟨a0, .wait (.word p) cmp0 n0 m0, .noValue⟩]
              ⟨u'.mem, u'.history ++ [.issued a ⟨a0, .wait (.word p) cmp0 n0 m0, .noValue⟩], u'.pending⟩
              [some (.of .nat old0)] :=
            FireGroup.cons (by rw [hsymm]; exact hacc) (by rw [hsim.trace]; exact havail)
              (not_pendingFence_of_wait rfl) (Fire.wait a0 (.word p) cmp0 n0 m0 old0 hread' henab)
              (FireGroup.nil _)
          refine ⟨.agent a, _, step.fire (by rw [hsim.pc a hnea]; exact atPC) owned hfg', ?_⟩
          refine ⟨hsim.cells, hsim.sameLocal, fun b hneb => ?_, ?_, hsim.pending, ?_, hsim.cVal, hsim.badLocal, ?_⟩
          · by_cases hba : b = a
            · subst hba; simp [Function.update_self]
            · simp [Function.update_of_ne hba, hsim.pc b hneb]
          · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
              Occurrence.event?]
            exact congrArg (· ++ _) hsim.trace
          · intro o ho a1 m1
            rcases List.mem_append.mp ho with h1 | h2
            · exact hsim.noFence o h1 a1 m1
            · simp only [List.mem_singleton] at h2; subst h2; simp [Occurrence.event?]
          · dsimp only; rw [Function.update_of_ne (Ne.symm hnea)]; exact hsim.badPC
        | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ | initiate _ _ _ =>
          simp at hev
      · cases hfire with
        | bump a0 b0 old0 hread =>
          simp only [Event.bump.injEq] at hev; subst hev
          have hnotBad : p ∉ g.badTileSet dst0 pid0 := fun hb =>
            (by decide : ("t07_relay_stream" : RegionName) ≠ "C") (hreg.symm.trans hb.2.1)
          have hread' : SignalOp.add = .add → u'.toMachine.count? L'.initialCount (.word p) = some old0 := fun hadd => by
            change (u'.mem.cell p).readAs .nat = some old0
            rw [hsim.cells p hnotBad]; exact hread hadd
          have hfg' : FireGroup L' a u'.toMachine [⟨a0, .bump ⟨.word p, .add, n, .atomic .gpu .release⟩, .noValue⟩]
              ⟨w.put u'.mem p (.of .nat (old0 + n)),
                u'.history ++ [.issued a ⟨a0, .bump ⟨.word p, .add, n, .atomic .gpu .release⟩, .noValue⟩], u'.pending⟩
              [some (.of .nat old0)] :=
            FireGroup.cons (by rw [hsymm]; exact hacc) (by rw [hsim.trace]; exact havail)
              (by simp [PendingFence])
              (Fire.bump a0 ⟨.word p, .add, n, .atomic .gpu .release⟩ old0 hread')
              (FireGroup.nil _)
          refine ⟨.agent a, _, step.fire (by rw [hsim.pc a hnea]; exact atPC) owned hfg', ?_⟩
          refine ⟨?_, ?_, fun b hneb => ?_, ?_, hsim.pending, ?_, ?_, ?_, ?_⟩
          · intro q hnot
            change (w.put u'.mem p (.of .nat (old0 + n))).cell q = (w.put u.mem p (.of .nat (old0 + n))).cell q
            by_cases hqp : q = p
            · subst hqp; rw [w.read_same, w.read_same]
            · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hsim.cells q hnot]
          · intro cA hneA
            exact sameLocal_trans (sameLocal_symm' (w.local_frame u.mem p _ (.cta cA)))
              (sameLocal_trans (hsim.sameLocal cA hneA) (w.local_frame u'.mem p _ (.cta cA)))
          · by_cases hba : b = a
            · subst hba; simp [Function.update_self]
            · simp [Function.update_of_ne hba, hsim.pc b hneb]
          · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
              Occurrence.event?]
            exact congrArg (· ++ _) hsim.trace
          · intro o ho a1 m1
            rcases List.mem_append.mp ho with h1 | h2
            · exact hsim.noFence o h1 a1 m1
            · simp only [List.mem_singleton] at h2; subst h2; simp [Occurrence.event?]
          · change (w.put u'.mem p (.of .nat (old0 + n))).cell (g.cCell dst0.val r0 c0) = badCell
            have hneC : g.cCell dst0.val r0 c0 ≠ p := fun h =>
              (by decide : ("C" : RegionName) ≠ "t07_relay_stream") ((congrArg Addr.region h).trans hreg)
            rw [w.read_other _ _ _ _ hneC]; exact hsim.cVal
          · exact sameLocal_trans hsim.badLocal (w.local_frame u'.mem p _ badCta)
          · dsimp only; rw [Function.update_of_ne (Ne.symm hnea)]; exact hsim.badPC
        | discardAdd _ _ _ _ _ _ => cases hdata
        | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _ | wait _ _ _ _ _ _ _ _ | initiate _ _ _ =>
          simp at hev
      · cases hfire with
        | initiate a0 tr0 hsz =>
          simp only [Event.initiate.injEq] at hev; subst hev
          have hmapEq : tr0.src.map u'.mem.cell = tr0.src.map u.mem.cell := by
            apply List.map_congr_left
            intro p hp
            exact hsim.cells p (fun hb => (by decide : ("A" : RegionName) ≠ "C") ((hsrc p hp).symm.trans hb.2.1))
          have hfg' : FireGroup L' a u'.toMachine [⟨a0, .initiate tr0, .noValue⟩]
              ⟨u'.mem, u'.history ++ [.issued a ⟨a0, .initiate tr0, .noValue⟩],
                ⟨a0, tr0, u'.history.length, if tr0.nbi then none else some (tr0.src.map u'.mem.cell)⟩ :: u'.pending⟩
              [none] :=
            FireGroup.cons (by rw [hsymm]; exact hacc) (by rw [hsim.trace]; exact havail)
              (not_pendingFence_of_initiate rfl) (Fire.initiate a0 tr0 hsz)
              (FireGroup.nil _)
          refine ⟨.agent a, _, step.fire (by rw [hsim.pc a hnea]; exact atPC) owned hfg', ?_⟩
          refine ⟨hsim.cells, hsim.sameLocal, fun b hneb => ?_, ?_, ?_, ?_, hsim.cVal, hsim.badLocal, ?_⟩
          · by_cases hba : b = a
            · subst hba; simp [Function.update_self]
            · simp [Function.update_of_ne hba, hsim.pc b hneb]
          · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
              Occurrence.event?]
            exact congrArg (· ++ _) hsim.trace
          · simp only [List.map_cons, outProj, hmapEq, hsim.pending]
          · intro o ho a1 m1
            rcases List.mem_append.mp ho with h1 | h2
            · exact hsim.noFence o h1 a1 m1
            · simp only [List.mem_singleton] at h2; subst h2; simp [Occurrence.event?]
          · dsimp only; rw [Function.update_of_ne (Ne.symm hnea)]; exact hsim.badPC
        | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _ | wait _ _ _ _ _ _ _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ =>
          simp at hev
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have ho_mem : o ∈ u.pending := by rw [outstanding]; simp
    obtain ⟨dst, src, hne, hown, htr, hvals, _, _, _⟩ := inv.pendingSpec o ho_mem
    have hb_eq : b = ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ := by
      rw [htr, g.sliceTransfer_completion] at bound
      exact (Option.some.inj bound).symm
    subst hb_eq
    have hpendMap : u'.pending.map outProj = pre.map outProj ++ outProj o :: post.map outProj := by
      rw [hsim.pending, outstanding, List.map_append, List.map_cons]
    obtain ⟨pre', o', post', hpend', hpreM, ho'M, hpostM⟩ := list_map_append_cons outProj hpendMap
    have ho'Eq : o'.owner = o.owner ∧ o'.transfer = o.transfer ∧ o'.values = o.values := by
      simp only [outProj, Prod.mk.injEq] at ho'M; exact ⟨ho'M.1, ho'M.2.1, ho'M.2.2⟩
    have htr' : o'.transfer = g.sliceTransfer dst src := ho'Eq.2.1.trans htr
    have hvals' : o'.values = some (g.slicePayload aIn src.val) := ho'Eq.2.2.trans hvals
    have hord' : ∀ prior ∈ pre' ++ post', ¬ FencedBefore u'.toMachine prior o' := by
      intro prior _ hfb
      obtain ⟨_, _, ⟨caller, i, mode, _, _, _, _, hfi⟩, _⟩ := hfb
      cases hget : u'.history[i]? with
      | none => rw [hget] at hfi; cases hfi
      | some occ =>
        rw [hget] at hfi
        exact hsim.noFence occ (List.mem_of_getElem? hget) caller (.shmem mode) hfi
    have hfree' : ∀ k p m, (k, p, m) ∈ (Event.complete o'.transfer).accesses →
        ∀ other ∈ pre' ++ post', p ∉ other.transfer.dst := by
      intro k p m hm other hother
      rw [ho'Eq.2.1] at hm
      have hotherM : outProj other ∈ (pre ++ post).map outProj := by
        rw [List.map_append, ← hpreM, ← hpostM, ← List.map_append]
        exact List.mem_map_of_mem hother
      obtain ⟨other0, ho0, heq0⟩ := List.mem_map.mp hotherM
      have htr0 : other.transfer = other0.transfer := by
        simp only [outProj, Prod.mk.injEq] at heq0; exact heq0.2.1.symm
      rw [htr0]; exact free k p m hm other0 ho0
    have hst' : step L' u' (.delivery o'.start) { u' with
        mem := deliverMemory w u'.toMachine o' ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old
        pending := pre' ++ post'
        history := u'.history ++ [.delivered o'.owner o'.transfer o'.start] } :=
      step.deliver hpend' (by rw [ho'Eq.2.1]; exact bound) (fun h => by cases h) hord'
        (by rw [ho'Eq.2.1]; exact disjointSignal)
        (by rw [hsymm, ho'Eq.1, ho'Eq.2.1]; exact access) hfree'
    have hmemU' : ∀ p, (deliverMemory w u'.toMachine o' ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old).cell p =
        if p = g.readyCell dst.val src.val then MemCell.of .nat g.value
        else if p ∈ g.sliceCells dst.val src.val then
          MemCell.of .fp16 (some (aIn src.val ((p.offset - src.val * g.sliceSize) / g.K) ((p.offset - src.val * g.sliceSize) % g.K)))
        else u'.mem.cell p := by
      intro p
      have hdst : o'.transfer.dst = g.sliceCells dst.val src.val := by rw [htr', g.sliceTransfer_dst]
      let copied := (List.range g.sliceSize).foldl
        (fun (st : DistState) j => w.put st ⟨.global dst.val, "A", src.val * g.sliceSize + j⟩
          (MemCell.of .fp16 (some (aIn src.val (j / g.K) (j % g.K))))) u'.mem
      have hmeq : deliverMemory w u'.toMachine o' ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old =
          w.put copied (g.readyCell dst.val src.val) (MemCell.of .nat g.value) := by
        simp only [deliverMemory, hvals', hdst, sliceCells, slicePayload, bumpMem, SignalOp.apply,
          Option.getD_some, copied, zipKeys, List.foldl_map]
      rw [hmeq]
      by_cases hpr : p = g.readyCell dst.val src.val
      · subst hpr; simp [w.read_same]
      · simp only [hpr, ite_false]
        rw [w.read_other _ _ _ _ hpr]
        by_cases hps : p ∈ g.sliceCells dst.val src.val
        · simp only [hps, ite_true]
          have hm := (g.sliceCells_mem_iff dst.val src.val p).mp hps
          let j := p.offset - src.val * g.sliceSize
          have hjLt : j < g.sliceSize := by
            have hlo := hm.2.2.1; have hhi := hm.2.2.2; rw [Nat.add_mul, one_mul] at hhi; omega
          have hpEq : p = ⟨.global dst.val, "A", src.val * g.sliceSize + j⟩ := by
            dsimp only [j]
            cases p with | mk sp reg off =>
            simp only at hm ⊢
            obtain ⟨rfl, rfl, hlo, _⟩ := hm; congr 1; omega
          apply writes_hit (p := p)
          · intro m _ heq
            have hoff := congrArg Addr.offset heq; dsimp only at hoff
            have hmEq : m = j := by
              rw [hpEq] at hoff; dsimp only at hoff; omega
            subst hmEq; rfl
          · exact Or.inl ⟨j, List.mem_range.mpr hjLt, hpEq.symm⟩
        · simp only [hps, ite_false]
          apply writes_frame
          intro j hj heq
          apply hps
          rw [heq]
          exact (g.sliceCells_mem_iff dst.val src.val _).mpr ⟨rfl, rfl, Nat.le_add_right .., by
            rw [Nat.add_mul, one_mul]; exact Nat.add_lt_add_left (List.mem_range.mp hj) _⟩
    have hmemU : ∀ p, (deliverMemory w u.toMachine o ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old).cell p =
        if p = g.readyCell dst.val src.val then MemCell.of .nat g.value
        else if p ∈ g.sliceCells dst.val src.val then
          MemCell.of .fp16 (some (aIn src.val ((p.offset - src.val * g.sliceSize) / g.K) ((p.offset - src.val * g.sliceSize) % g.K)))
        else u.mem.cell p := by
      intro p
      have hdst : o.transfer.dst = g.sliceCells dst.val src.val := by rw [htr, g.sliceTransfer_dst]
      let copied := (List.range g.sliceSize).foldl
        (fun (st : DistState) j => w.put st ⟨.global dst.val, "A", src.val * g.sliceSize + j⟩
          (MemCell.of .fp16 (some (aIn src.val (j / g.K) (j % g.K))))) u.mem
      have hmeq : deliverMemory w u.toMachine o ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old =
          w.put copied (g.readyCell dst.val src.val) (MemCell.of .nat g.value) := by
        simp only [deliverMemory, hvals, hdst, sliceCells, slicePayload, bumpMem, SignalOp.apply,
          Option.getD_some, copied, zipKeys, List.foldl_map]
      rw [hmeq]
      by_cases hpr : p = g.readyCell dst.val src.val
      · subst hpr; simp [w.read_same]
      · simp only [hpr, ite_false]
        rw [w.read_other _ _ _ _ hpr]
        by_cases hps : p ∈ g.sliceCells dst.val src.val
        · simp only [hps, ite_true]
          have hm := (g.sliceCells_mem_iff dst.val src.val p).mp hps
          let j := p.offset - src.val * g.sliceSize
          have hjLt : j < g.sliceSize := by
            have hlo := hm.2.2.1; have hhi := hm.2.2.2; rw [Nat.add_mul, one_mul] at hhi; omega
          have hpEq : p = ⟨.global dst.val, "A", src.val * g.sliceSize + j⟩ := by
            dsimp only [j]
            cases p with | mk sp reg off =>
            simp only at hm ⊢
            obtain ⟨rfl, rfl, hlo, _⟩ := hm; congr 1; omega
          apply writes_hit (p := p)
          · intro m _ heq
            have hoff := congrArg Addr.offset heq; dsimp only at hoff
            have hmEq : m = j := by
              rw [hpEq] at hoff; dsimp only at hoff; omega
            subst hmEq; rfl
          · exact Or.inl ⟨j, List.mem_range.mpr hjLt, hpEq.symm⟩
        · simp only [hps, ite_false]
          apply writes_frame
          intro j hj heq
          apply hps
          rw [heq]
          exact (g.sliceCells_mem_iff dst.val src.val _).mpr ⟨rfl, rfl, Nat.le_add_right .., by
            rw [Nat.add_mul, one_mul]; exact Nat.add_lt_add_left (List.mem_range.mp hj) _⟩
    refine ⟨.delivery o'.start, _, hst', ?_⟩
    refine ⟨?_, ?_, hsim.pc, ?_, ?_, ?_, ?_, ?_, hsim.badPC⟩
    · intro p hnot
      change (deliverMemory w u'.toMachine o' _ old).cell p = (deliverMemory w u.toMachine o _ old).cell p
      rw [hmemU' p, hmemU p]
      split_ifs <;> first | rfl | exact hsim.cells p hnot
    · intro cA hnea
      exact sameLocal_trans (sameLocal_symm' (deliverMemory_sameLocal w u.toMachine o _ old (.cta cA)))
        (sameLocal_trans (hsim.sameLocal cA hnea) (deliverMemory_sameLocal w u'.toMachine o' _ old (.cta cA)))
    · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, ho'Eq.1, ho'Eq.2.1]
      exact congrArg (· ++ _) hsim.trace
    · rw [List.map_append, hpreM, hpostM, List.map_append]
    · intro occ hocc a1 m1
      rcases List.mem_append.mp hocc with h1 | h2
      · exact hsim.noFence occ h1 a1 m1
      · simp only [List.mem_singleton] at h2; subst h2; simp [Occurrence.event?]
    · change (deliverMemory w u'.toMachine o' _ old).cell (g.cCell dst0.val r0 c0) = badCell
      rw [hmemU']
      have hneR : g.cCell dst0.val r0 c0 ≠ g.readyCell dst.val src.val := by
        intro h; exact (by decide : ("C" : RegionName) ≠ "ready") (congrArg Addr.region h)
      have hnotS : g.cCell dst0.val r0 c0 ∉ g.sliceCells dst.val src.val := by
        intro h; exact (by decide : ("C" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp h).2.1
      rw [if_neg hneR, if_neg hnotS]; exact hsim.cVal
    · exact sameLocal_trans hsim.badLocal (deliverMemory_sameLocal w u'.toMachine o' _ old badCta)

private theorem simBad_run (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {dst0 : Fin g.w} {pid0 : Fin g.activeCtas} {badCell : MemCell} {s1 : Config T07PC} :
    ∀ {u u' v : Config T07PC} {cs : Schedule},
      Inv g aIn bIn u → SimBad g dst0 pid0 badCell s1 u u' →
      (∀ c ∈ cs, c ≠ .agent (g.k17Agent dst0 pid0)) →
      Run (g.t07Launch w) u cs v →
      ∃ cs' v', Run (g.t07SkipWaitLaunch w dst0 pid0) u' cs' v' ∧
        SimBad g dst0 pid0 badCell s1 v v' := by
  intro u u' v cs inv hsim hall hrun
  induction hrun generalizing u' with
  | nil _ => exact ⟨[], u', .nil u', hsim⟩
  | cons st rest ih =>
    have inv1 := g.step_inv w inv st
    obtain ⟨c', u1', st', hsim1⟩ := g.simBad_step w inv hsim (hall _ (List.mem_cons_self ..)) st
    obtain ⟨cs', v', hrun', hsimf⟩ := ih inv1 hsim1 (fun c hc => hall c (List.mem_cons_of_mem _ hc))
    exact ⟨c' :: cs', v', .cons st' hrun', hsimf⟩

/-- Signed (K-T07.3, #163). **Missing-wait negative theorem (#163 acceptance / B3)**:
on `t07SkipWaitLaunch` (where K17 CTA `(dst0, pid0)` skips its turn-0 `source_pe` wait),
starting from any valid `InitData` state whose initial `A` slice for turn 0 is backed by
`aBad` (for instance, the non-local sentinel `55` before delivery), there exists a concrete
**completed** schedule (`Complete final`) in which `C[dst0][offM pid0, offN pid0]` holds
`gemmSum (aBad (offM pid0)) (bIn dst0 (offN pid0)) K` — which differs from
`expectedC aIn bIn dst0 (offM pid0) (offN pid0)` whenever `aBad` differs from the true
allgathered `aIn`! -/
theorem t07_skipWait_fails (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (dst0 : Fin g.w) (pid0 : Fin g.activeCtas)
    (aBad : Nat → Nat → ℝ)
    (hbacked : (g.shape dst0).TileBacked pid0.val (init.view (g.k17Agent dst0 pid0)) aBad (bIn dst0.val)) :
    ∃ sched final,
      Run (g.t07SkipWaitLaunch w dst0 pid0) ((g.t07SkipWaitLaunch w dst0 pid0).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (g.cCell dst0.val ((g.shape dst0).offM pid0.val) ((g.shape dst0).offN pid0.val)) =
        MemCell.of .fp16 (some (gemmSum (aBad ((g.shape dst0).offM pid0.val))
          (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K)) := by
  let L := g.t07Launch w
  let L' := g.t07SkipWaitLaunch w dst0 pid0
  let badCta := g.k17Agent dst0 pid0
  let cfg := g.shape dst0
  let q0 := cfg.rankEnd (cfg.tileId pid0.val 0)
  let r0 := cfg.offM pid0.val
  let c0 := cfg.offN pid0.val
  let badCell := MemCell.of .fp16 (some (gemmSum (aBad r0) (bIn dst0.val c0) g.K))
  have ht0 : 0 < cfg.ctaTurns pid0.val := cfg.ctaTurns_pos pid0.isLt
  have ht0Lt : pid0.val < g.total := lt_of_lt_of_le pid0.isLt (min_le_right ..)
  have hcov0 := cfg.tile_coverage ht0Lt
  have harg : ((g.shape dst0).k17Args (g.k17Agent dst0 pid0)).agent = g.k17Agent dst0 pid0 := rfl
  -- Step 1: `badCta` skips turn 0's wait and executes turn 0's GEMM directly on `init` (reading `aBad`!)
  have hgd0 : g.k17StartGuard dst0 pid0.val (init.view badCta) := hinit.k17Init dst0 pid0
  obtain ⟨cut0, hprep0, hcut0_mem, _, hcut0_wr, _⟩ :=
    cfg.prepare_start (a := badCta) rfl rfl (init.view badCta) pid0.val hgd0.1 pid0.isLt hgd0.2.1 hgd0.2.2.1 hgd0.2.2.2
  have hprepLoc0 : prepareLocal ((g.shape dst0).k17Args (g.k17Agent dst0 pid0)) (g.shape dst0).body.start init = some cut0 := by
    simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
    exact hprep0
  have hed0 : enterDist ((g.shape dst0).k17Args (g.k17Agent dst0 pid0)) (g.shape dst0).body.start init = some init := rfl
  have hcode0 := Cursor.prepare_code_runs hprep0 (show cfg.body.start.enter _ = some _ by rfl)
  let σ₁ := init.setView badCta cut0.evaluated.state
  have hseg0_run : ((agentProgramLocal ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))).segment (g.shape dst0).body.start).run init = some σ₁ := by
    simp only [agentProgramLocal, hprepLoc0, hed0, harg, bind, Option.bind_some]
    rw [Segment.ofStmts_run_view, hcode0]
    rfl
  have hσ1_cell : ∀ p, σ₁.cell p = init.cell p := fun p =>
    cell_setView_of_same_mem (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl init hcut0_mem p
  have hσ1_vw : σ₁.view badCta = cut0.evaluated.state :=
    DistState.view_setView_after_stepStmts (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl init _ hcode0
  have hσ1_sl : ∀ c : Cta, Agent.cta c ≠ badCta → DistState.SameLocal (.cta c) init σ₁ := fun c hne =>
    DistState.sameLocal_setView_ne init hne _
  obtain ⟨cut1, hprep1, hent1, hfoot1_rd, hfoot1_wr, _, hcut1_gemm, hcut1_next⟩ :=
    cfg.prepare_turn_finish (a := badCta) rfl rfl (σ₁.view badCta) pid0.val 0 pid0.isLt ht0 (hσ1_vw ▸ hcut0_wr)
  have hprepLoc1 : prepareLocal ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))
      ((g.shape dst0).resumedCursor pid0.val 0 ((g.shape dst0).rankEnd ((g.shape dst0).tileId pid0.val 0))) σ₁ = some cut1 := by
    simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
    exact hprep1
  have ht0Eq : cfg.tileId pid0.val 0 = pid0.val := by simp [Shape.tileId]
  let sEnt1 := (σ₁.view badCta).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
  have hres1_eq := resumedCursor_eq g dst0 pid0.val 0 q0
  have hed1 : enterDist ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))
      ((g.shape dst0).resumedCursor pid0.val 0 ((g.shape dst0).rankEnd ((g.shape dst0).tileId pid0.val 0))) σ₁ =
      some (σ₁.setView badCta sEnt1) := by
    have hretSome : (cfg.resumedCursor pid0.val 0 q0).returned.isNone = Bool.false := by rw [hres1_eq]; rfl
    dsimp only [enterDist, Shape.k17Args]
    dsimp only [q0, cfg, badCta] at hretSome hent1 ⊢
    rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent1, Option.bind_some, pure, sEnt1, badCta]; rfl
  have hvs1 : (σ₁.setView badCta sEnt1).view (g.k17Agent dst0 pid0) = sEnt1 :=
    view_setView_of_enter (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl σ₁ hent1
  have hcode1 : stepStmts cut1.evaluated.code sEnt1 = some cut1.evaluated.state :=
    Cursor.prepare_code_runs hprep1 hent1
  let σ₂ := (σ₁.setView badCta sEnt1).setView badCta cut1.evaluated.state
  have hseg1_run : ((agentProgramLocal ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))).segment
      ((g.shape dst0).resumedCursor pid0.val 0 ((g.shape dst0).rankEnd ((g.shape dst0).tileId pid0.val 0)))).run σ₁ = some σ₂ := by
    simp only [agentProgramLocal, hprepLoc1, hed1, harg, bind, Option.bind_some]
    rw [Segment.ofStmts_run_view, hvs1, hcode1]
    rfl
  have hσ2_vw : σ₂.view badCta = cut1.evaluated.state :=
    DistState.view_setView_after_stepStmts (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl _ _ (by rw [hvs1]; exact hcode1)
  have hseg1_wr_sub : ∀ p ∈ (Segment.ofStmts badCta cut1.evaluated.code).writes (σ₁.setView badCta sEnt1),
      p ∈ g.badTileSet dst0 pid0 := by
    intro p hp
    simp only [Segment.ofStmts] at hp
    obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hp
    have hmem' : (reg, off) ∈ (stmtsFoot cut1.evaluated.code sEnt1).2 := by
      change (reg, off) ∈ (stmtsFoot cut1.evaluated.code ((σ₁.setView badCta sEnt1).view (g.k17Agent dst0 pid0))).2 at hmem
      rwa [hvs1] at hmem
    have htw := hfoot1_wr hmem'
    rw [ht0Eq] at htw
    have hregC : reg = "C" := htw.1
    have hplain : reg.name.toList.head? ≠ some '@' := by rw [hregC]; decide
    rw [viewName_address_plain badCta reg off hplain]
    exact ⟨rfl, htw⟩
  have hσ2_cell : ∀ p, p ∉ g.badTileSet dst0 pid0 → σ₂.cell p = init.cell p := by
    intro p hnot
    have hnotWr : p ∉ (Segment.ofStmts badCta cut1.evaluated.code).writes (σ₁.setView badCta sEnt1) :=
      fun hin => hnot (hseg1_wr_sub p hin)
    have hrunStmts : (Segment.ofStmts badCta cut1.evaluated.code).run (σ₁.setView badCta sEnt1) = some σ₂ := by
      rw [Segment.ofStmts_run_view, hvs1, hcode1]; rfl
    exact ((Segment.ofStmts_footprintSound_of_cta (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl cut1.evaluated.code).frame _ _ hrunStmts p hnotWr).trans
      ((cell_setView_of_same_mem (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl σ₁ (cursor_enter_preserves hent1).1 p).trans (hσ1_cell p))
  have hσ2_cVal : σ₂.cell (g.cCell dst0.val r0 c0) = badCell := by
    rw [cCell, cell_setView_plain (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl (r := dst0.val) rfl _ _ "C" _ (by decide)]
    have htb : cfg.TileBacked (cfg.tileId pid0.val 0) (σ₁.view badCta) aBad (bIn dst0.val) := by
      rw [ht0Eq]
      have hmemEq : (σ₁.view badCta).mem = (init.view badCta).mem := by rw [hσ1_vw, hcut0_mem]
      exact ⟨fun r hr1 hr2 hr3 k hk => by rw [hmemEq]; exact hbacked.1 r hr1 hr2 hr3 k hk,
             fun c hc1 hc2 hc3 k hk => by rw [hmemEq]; exact hbacked.2 c hc1 hc2 hc3 k hk⟩
    have hgemm := hcut1_gemm aBad (bIn dst0.val) htb ⟨0, g.posBM⟩ ⟨0, g.posBN⟩
      (by rw [ht0Eq]; simpa [r0] using hcov0.2.2.2.1) (by rw [ht0Eq]; simpa [c0] using g.offN_lt_N dst0 ht0Lt)
    simpa [r0, c0, badCell, ht0Eq] using hgemm
  have hσ2_sl : ∀ c : Cta, Agent.cta c ≠ badCta → DistState.SameLocal (.cta c) init σ₂ := fun c hne =>
    sameLocal_trans (hσ1_sl c hne)
      (sameLocal_trans (DistState.sameLocal_setView_ne σ₁ hne sEnt1)
        (DistState.sameLocal_setView_ne (σ₁.setView badCta sEnt1) hne cut1.evaluated.state))
  have hacc1 : ∀ p, p ∈ ((L'.program badCta).segment .k17Start).reads init ∪ ((L'.program badCta).segment .k17Start).writes init →
      AccessibleAt L'.symm badCta p ∧ ¬ InFlight (L'.initial init).trace p := by
    intro p hp
    have hnoInf : ¬ InFlight (L'.initial init).trace p := by
      rintro ⟨t, ht, _⟩; simp [Launch.initial, Machine.trace, Transfer.pending] at ht
    refine ⟨?_, hnoInf⟩
    have hsegEq : (L'.program badCta).segment .k17Start = (g.k17SkipFirstWaitProgram dst0 pid0).segment .k17Start := by
      simp [L', t07SkipWaitLaunch, badCta]
    rw [hsegEq] at hp
    rcases hp with hpr | hpw
    · dsimp only [k17SkipFirstWaitProgram] at hpr
      rw [if_pos hgd0, hseg0_run] at hpr
      simp only [agentProgramLocal, hprepLoc1, hed1, harg, Segment.ofStmts, hvs1] at hpr
      obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hpr
      have htrd := hfoot1_rd hmem
      have hplain : reg.name.toList.head? ≠ some '@' := by rcases htrd with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
      rw [viewName_address_plain badCta reg off hplain]
      exact ⟨trivial, Or.inl rfl⟩
    · dsimp only [k17SkipFirstWaitProgram] at hpw
      rw [if_pos hgd0, hseg0_run] at hpw
      simp only [agentProgramLocal, hprepLoc1, hed1, harg, Segment.ofStmts, hvs1] at hpw
      obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hpw
      have htwr := hfoot1_wr hmem
      have hregC : reg = "C" := htwr.1
      have hplain : reg.name.toList.head? ≠ some '@' := by rw [hregC]; decide
      rw [viewName_address_plain badCta reg off hplain]
      exact ⟨trivial, Or.inl rfl⟩
  let s1 : Config T07PC :=
    { (L'.initial init) with
      mem := σ₂
      history := [.segment badCta (((L'.program badCta).segment .k17Start).reads init)
                    (((L'.program badCta).segment .k17Start).writes init)]
      pc := Function.update (L'.initial init).pc badCta (((L'.program badCta).next .k17Start init).cursor) }
  have hstep1_run : ((L'.program badCta).segment .k17Start).run init = some σ₂ := by
    have hsegEq : (L'.program badCta).segment .k17Start = (g.k17SkipFirstWaitProgram dst0 pid0).segment .k17Start := by
      simp [L', t07SkipWaitLaunch, badCta]
    rw [hsegEq]
    dsimp only [k17SkipFirstWaitProgram]
    rw [if_pos hgd0, hseg0_run]
    exact hseg1_run
  have hstep1 : step L' (L'.initial init) (.agent badCta) s1 :=
    step.segment (by simp [Launch.initial, L', t07SkipWaitLaunch, t07Launch, g.classify_k17, badCta])
      rfl (by simp [L', t07SkipWaitLaunch, k17SkipFirstWaitProgram, badCta]) hacc1 hstep1_run
  -- Step 2: Run all producers and all OTHER K17 CTAs in `t07Launch` (never stepping `badCta`!),
  -- then lift that run into `t07SkipWaitLaunch` via `simBad_run`!
  have inv0 := g.init_inv w hinit
  have hsim0 : SimBad g dst0 pid0 badCell s1 (L.initial init) s1 := by
    refine ⟨hσ2_cell, hσ2_sl, ?_, ?_, rfl, ?_, hσ2_cVal, rfl, rfl⟩
    · intro a hnea
      change Function.update (L'.initial init).pc badCta _ a = (L.initial init).pc a
      rw [Function.update_of_ne hnea]; rfl
    · simp [s1, Launch.initial, Machine.trace, Occurrence.event?]
    · intro o ho a1 m1; simp only [s1, List.mem_singleton] at ho; subst ho; simp [Occurrence.event?]
  let allPairs : List (Fin g.w × Fin g.w) :=
    (List.finRange g.w).flatMap fun d => (List.finRange g.w).map fun sr => (d, sr)
  have hallPairs : ∀ d sr : Fin g.w, (d, sr) ∈ allPairs := fun d sr =>
    List.mem_flatMap.mpr ⟨d, List.mem_finRange d, List.mem_map.mpr ⟨sr, List.mem_finRange sr, rfl⟩⟩
  let otherK17 : List (Fin g.w × Fin g.activeCtas) :=
    ((List.finRange g.w).flatMap fun d => (List.finRange g.activeCtas).map fun p => (d, p)).filter
      (fun dp => decide (dp ≠ (dst0, pid0)))
  have hotherK17 : ∀ (d : Fin g.w) (p : Fin g.activeCtas), (d, p) ≠ (dst0, pid0) → (d, p) ∈ otherK17 := fun d p hne =>
    List.mem_filter.mpr ⟨List.mem_flatMap.mpr ⟨d, List.mem_finRange d, List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩⟩,
      decide_eq_true hne⟩
  let Allow : Choice → Prop := fun c => c ≠ .agent badCta
  -- Phase 1: direct writers
  let P1 : (Fin g.w × Fin g.w) → Config T07PC → Prop := fun p u =>
    (RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directK18 ∨
     RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directIntra) →
    u.pc (g.sliceWriter p.1 p.2) = none ∧ g.SliceDelivered p.1 p.2 u.history
  obtain ⟨cs1, u1, hr1, inv1, _, hp1, ha1⟩ := g.run_for_all w Allow (fun _ => True) P1
    (fun _ _ _ _ _ => trivial)
    (fun p x y cs hr hpx hd => ⟨g.run_preserves_none hr (hpx hd).1, g.run_preserves_deliv hr (hpx hd).2⟩)
    (fun p u invu _ => by
      by_cases hd : RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directK18 ∨
          RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .directIntra
      · have hne : p.2 ≠ p.1 := by
          intro h; rcases hd with h1 | h1 <;> (simp [RelayOrder.writerPath, h] at h1)
        obtain ⟨cs, f, hr, invf, hpc, hdel, hch⟩ := g.finish_direct_writer w invu hne hd
        refine ⟨cs, f, hr, invf, fun _ => ⟨hpc, hdel⟩, fun c hc => ?_⟩
        rcases hch c hc with rfl | ⟨t, rfl⟩
        · intro heq; have hsw := Choice.agent.inj heq
          rcases hd with h1 | h1
          · obtain ⟨i, hi⟩ := g.sliceWriter_of_directK18 h1
            rw [hi] at hsw; simp [k18Agent, badCta, k17Agent] at hsw
          · rw [g.sliceWriter_of_directIntra h1] at hsw; simp [intraAgent, badCta, k17Agent] at hsw
        · intro heq; cases heq
      · exact ⟨[], u, .nil u, invu, (fun h => False.elim (hd h)), (fun _ h => nomatch h)⟩)
    allPairs (L.initial init) inv0 trivial
  -- Phase 2: relay writers
  let J2 : Config T07PC → Prop := fun u => ∀ d sr : Fin g.w, P1 (d, sr) u
  have hJ2_u1 : J2 u1 := fun d sr => hp1 (d, sr) (hallPairs d sr)
  let P2 : (Fin g.w × Fin g.w) → Config T07PC → Prop := fun p u =>
    ∀ rel, RelayOrder.writerPath g.n g.l g.posL p.1 p.2 = .relayed rel →
      u.pc (g.relayWaitAgent p.2 p.1) = none ∧ u.pc (g.sliceWriter p.1 p.2) = none ∧ g.SliceDelivered p.1 p.2 u.history
  obtain ⟨cs2, u2, hr2, inv2, hJ2_u2, hp2, ha2⟩ := g.run_for_all w Allow J2 P2
    (fun x y cs hr hj d sr hd => ⟨g.run_preserves_none hr (hj d sr hd).1, g.run_preserves_deliv hr (hj d sr hd).2⟩)
    (fun p x y cs hr hpx rel hpath => ⟨g.run_preserves_none hr (hpx rel hpath).1, g.run_preserves_none hr (hpx rel hpath).2.1, g.run_preserves_deliv hr (hpx rel hpath).2.2⟩)
    (fun p u invu hj => by
      cases hpath : RelayOrder.writerPath g.n g.l g.posL p.1 p.2 with
      | localBootstrap | directIntra | directK18 =>
        exact ⟨[], u, .nil u, invu, (fun _ h => by rw [hpath] at h; cases h), (fun _ h => nomatch h)⟩
      | relayed rel =>
        have hsp := RelayOrder.writerPath_spec g.posL p.1 p.2 g.sliceSize; rw [hpath] at hsp
        have hne : p.2 ≠ p.1 := fun h => hsp.1 (by rw [h])
        have hrel_path : RelayOrder.writerPath g.n g.l g.posL rel p.2 = .directK18 := by
          have hne1 : p.2 ≠ rel := Ne.symm hsp.2.2.2.2.2.1
          have hnd1 : p.2.val / g.l ≠ rel.val / g.l := by rw [hsp.2.2.2.1]; exact hsp.1
          have hlc1 : p.2.val % g.l = rel.val % g.l := hsp.2.2.2.2.1.symm
          simp [RelayOrder.writerPath, hnd1, hlc1]; exact hne1
        have hhop1 : g.SliceDelivered rel p.2 u.history := (hj rel p.2 (Or.inl hrel_path)).2
        obtain ⟨cs, f, hr, invf, hpcW, hpcP, hdel, hch⟩ := g.finish_relay_writer w invu hne hpath hhop1
        refine ⟨cs, f, hr, invf, fun r' hr' => by rw [hpath] at hr'; cases hr'; exact ⟨hpcW, hpcP, hdel⟩, fun c hc => ?_⟩
        rcases hch c hc with rfl | rfl | ⟨t, rfl⟩
        · intro heq; have := Choice.agent.inj heq; simp [relayWaitAgent, badCta, k17Agent] at this
        · intro heq; have := Choice.agent.inj heq; simp [relayPutAgent, badCta, k17Agent] at this
        · intro heq; cases heq)
    allPairs u1 inv1 hJ2_u1
  let J3 : Config T07PC → Prop := fun u =>
    (∀ d sr : Fin g.w, sr ≠ d → u.pc (g.sliceWriter d sr) = none ∧ g.SliceDelivered d sr u.history) ∧
    (∀ d sr rel : Fin g.w, RelayOrder.writerPath g.n g.l g.posL d sr = .relayed rel → u.pc (g.relayWaitAgent sr d) = none)
  have hJ3_u2 : J3 u2 := by
    refine ⟨fun d sr hne => ?_, fun d sr rel hpath => (hp2 (d, sr) (hallPairs d sr) rel hpath).1⟩
    cases hpath : RelayOrder.writerPath g.n g.l g.posL d sr with
    | localBootstrap =>
      have hsp := RelayOrder.writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
      exact False.elim (hne hsp)
    | directIntra => exact hJ2_u2 d sr (Or.inr hpath)
    | directK18 => exact hJ2_u2 d sr (Or.inl hpath)
    | relayed rel => exact (hp2 (d, sr) (hallPairs d sr) rel hpath).2
  -- Phase 3: finish all K17 CTAs OTHER than `(dst0, pid0)`
  let P3 : (Fin g.w × Fin g.activeCtas) → Config T07PC → Prop := fun dp u =>
    dp ≠ (dst0, pid0) → u.pc (g.k17Agent dp.1 dp.2) = none
  obtain ⟨cs3, u3, hr3, inv3, hJ3_u3, hp3, ha3⟩ := g.run_for_all w Allow J3 P3
    (fun x y cs hr hj => ⟨fun d sr hne => ⟨g.run_preserves_none hr (hj.1 d sr hne).1, g.run_preserves_deliv hr (hj.1 d sr hne).2⟩,
      fun d sr rel hp => g.run_preserves_none hr (hj.2 d sr rel hp)⟩)
    (fun dp x y cs hr hpc hne => g.run_preserves_none hr (hpc hne))
    (fun dp u invu hj => by
      by_cases heqDP : dp = (dst0, pid0)
      · exact ⟨[], u, .nil u, invu, (fun h => False.elim (h heqDP)), (fun _ h => nomatch h)⟩
      · have hallPub : ∀ sr : Fin g.w, g.SlicePublished dp.1 sr u.history := fun sr =>
          if heq : sr = dp.1 then Or.inl heq else Or.inr (hj.1 dp.1 sr heq).2
        obtain ⟨cs, f, hr, invf, hpc, hch⟩ := g.finish_k17_cta w invu dp.1 dp.2 hallPub
        refine ⟨cs, f, hr, invf, (fun _ => hpc), fun c hc => ?_⟩
        rw [hch c hc]; intro h; have := Choice.agent.inj h
        simp [k17Agent, badCta] at this
        exact heqDP (Prod.ext (Fin.ext this.1) (Fin.ext this.2)))
    otherK17 u2 inv2 hJ3_u2
  -- Phase 4: drain any pending transfers
  obtain ⟨cs4, u4, hr4, inv4, hpend4, ha4⟩ := g.drain_pending w u3.pending.length u3 inv3 rfl
  have hrRest : Run L (L.initial init) (cs1 ++ cs2 ++ cs3 ++ cs4) u4 :=
    catRun (catRun (catRun hr1 hr2) hr3) hr4
  have haRest : ∀ c ∈ cs1 ++ cs2 ++ cs3 ++ cs4, c ≠ .agent badCta := by
    intro c hc
    rcases List.mem_append.mp hc with h123 | h4
    · rcases List.mem_append.mp h123 with h12 | h3
      · rcases List.mem_append.mp h12 with h1 | h2
        · exact ha1 c h1
        · exact ha2 c h2
      · exact ha3 c h3
    · obtain ⟨t, rfl⟩ := ha4 c h4; intro h; cases h
  obtain ⟨csRest', u4', hrRest', hsim4⟩ := g.simBad_run w inv0 hsim0 haRest hrRest
  have hpend4' : u4'.pending = [] := by
    have := hsim4.pending; rw [hpend4] at this; exact List.map_eq_nil_iff.mp this
  have hothersNone : ∀ a ≠ badCta, u4'.pc a = none := by
    intro a hnea
    rw [hsim4.pc a hnea]
    cases hcls : g.classifyAgent a with
    | idle => exact inv4.idlePC a hcls
    | k18 src i =>
      have ha : a = g.k18Agent src i := g.classifyAgent_eq_k18 hcls; subst ha
      let dst := g.k18Dst src i
      have hne : src ≠ dst := by
        have hav := Routing.avoids_home_node g.posL src i
        intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
      rw [← g.sliceWriter_k18 src i]
      exact g.run_preserves_none hr4 (hJ3_u3.1 dst src hne).1
    | intra src dst hnode hne =>
      have ha : a = g.intraAgent src dst := g.classifyAgent_eq_intra hcls; subst ha
      rw [← g.sliceWriter_directIntra hnode hne]
      exact g.run_preserves_none hr4 (hJ3_u3.1 dst src hne).1
    | relayWait src dst hnode hloc =>
      have ha : a = g.relayWaitAgent src dst := g.classifyAgent_eq_relayWait hcls; subst ha
      have hne : src ≠ dst := fun h => hnode (by rw [h])
      have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed (RelayOrder.relayRank g.n g.l g.posL dst src) := by
        simp [RelayOrder.writerPath, hnode, hloc]; exact hne
      exact g.run_preserves_none hr4 (hJ3_u3.2 dst src _ hpath)
    | relayPut src dst hnode hloc =>
      have ha : a = g.relayPutAgent src dst := g.classifyAgent_eq_relayPut hcls; subst ha
      have hne : src ≠ dst := fun h => hnode (by rw [h])
      rw [← g.sliceWriter_relayed hnode hloc]
      exact g.run_preserves_none hr4 (hJ3_u3.1 dst src hne).1
    | k17 dst pid =>
      have ha : a = g.k17Agent dst pid := g.classifyAgent_eq_k17 hcls; subst ha
      have hneDP : (dst, pid) ≠ (dst0, pid0) := fun h => hnea (by cases h; rfl)
      exact g.run_preserves_none hr4 (hp3 (dst, pid) (hotherK17 dst pid hneDP) hneDP)
  have hreadyAll : ∀ q : Fin g.w, u4'.mem.cell (g.readyCell dst0.val q.val) = MemCell.of .nat g.value := by
    intro q
    have hnotB : g.readyCell dst0.val q.val ∉ g.badTileSet dst0 pid0 := fun hb =>
      (by decide : ("ready" : RegionName) ≠ "C") hb.2.1
    rw [hsim4.cells _ hnotB]
    by_cases heq : q = dst0
    · subst heq; exact inv4.readySelf q
    · exact ((inv4.sliceMem dst0 q heq).1 (g.run_preserves_deliv hr4 (hJ3_u3.1 dst0 q heq).2)).1
  -- Step 3: Finish `badCta`'s remaining turns `1 .. cfg.ctaTurns pid0.val - 1` (if any),
  -- preserving `cVal` because every remaining turn has `tileId pid0 turn ≠ pid0`!
  have hfinishBad : ∀ (rem : Nat) (turn q : Nat) (st : Config T07PC),
      1 ≤ turn → turn < cfg.ctaTurns pid0.val →
      q ≤ cfg.rankEnd (cfg.tileId pid0.val turn) →
      (cfg.ctaTurns pid0.val - turn) * (g.w + 2) + (g.w - q) ≤ rem →
      st.pending = [] →
      (∀ a ≠ badCta, st.pc a = none) →
      (∀ q' : Fin g.w, st.mem.cell (g.readyCell dst0.val q'.val) = MemCell.of .nat g.value) →
      (∀ p, ¬ InFlight st.trace p) →
      st.mem.cell (g.cCell dst0.val r0 c0) = badCell →
      cfg.WaitReady pid0.val turn (st.mem.view badCta) →
      st.pc badCta = some (.waiting ⟨badCta, cfg.waitEvent q, .noValue⟩ []
        (fun vs => .k17Wait turn q (vs.head?.join))) →
      ∃ csF fin, Run L' st csF fin ∧ Complete fin ∧ fin.mem.cell (g.cCell dst0.val r0 c0) = badCell := by
    intro rem; induction rem with
    | zero =>
      intro turn q st _ hturn _ hrem _ _ _ _ _ _ _
      have : 0 < (cfg.ctaTurns pid0.val - turn) * (g.w + 2) := Nat.mul_pos (by omega) (by omega)
      omega
    | succ m ih =>
      intro turn q st h1le hturn hqle hrem hpend hoth hrdy hnoInf hcV hwr hpc
      have htLt : cfg.tileId pid0.val turn < g.total := cfg.tile_lt_total pid0.isLt hturn
      have hcov := cfg.tile_coverage htLt
      have hqLtW : q < g.w := lt_of_le_of_lt hqle hcov.2.2.2.2.2.1
      have haccW : (cfg.waitEvent q).AccessibleBy L'.symm badCta := by
        intro k p mode hm
        simp only [Shape.waitEvent, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨_, rfl, _⟩ := hm
        exact ⟨trivial, Or.inl rfl⟩
      have hfgW : FireGroup L' badCta st.toMachine [⟨badCta, cfg.waitEvent q, .noValue⟩]
          ⟨st.mem, st.history ++ [.issued badCta ⟨badCta, cfg.waitEvent q, .noValue⟩], st.pending⟩
          [some (.of .nat g.value)] :=
        FireGroup.cons haccW (fun _ p _ _ => hnoInf p)
          (not_pendingFence_of_wait rfl)
          (Fire.wait badCta (.word (g.readyCell dst0.val q)) .eq g.value (.shmem .acquire) g.value
            (by change (st.mem.cell (g.readyCell dst0.val q)).readAs .nat = some g.value
                rw [hrdy ⟨q, hqLtW⟩]; rfl)
            rfl)
          (FireGroup.nil _)
      let st1 : Config T07PC :=
        { st with
          history := st.history ++ [.issued badCta ⟨badCta, cfg.waitEvent q, .noValue⟩]
          pc := Function.update st.pc badCta (some (.ready (.k17Wait turn q (some (.of .nat g.value))))) }
      have hstW : step L' st (.agent badCta) st1 :=
        step.fire hpc (fun x hx => by simp at hx; subst hx; simp [Agent.within, badCta, k17Agent, Agent.cta?]) hfgW
      have hnoInf1 : ∀ p, ¬ InFlight st1.trace p := by
        intro p
        have htr1 : st1.trace = st.trace ++ [(badCta, cfg.waitEvent q)] := by
          simp [st1, Machine.trace, Occurrence.event?]
        rintro ⟨tr, htrP, hp⟩
        apply hnoInf p
        refine ⟨tr, ?_, hp⟩
        unfold Transfer.pending at htrP ⊢
        rw [htr1, List.countP_append, List.countP_append] at htrP
        simp only [List.countP_cons, List.countP_nil, Shape.waitEvent] at htrP
        simpa using htrP
      have hgdW : g.k17WaitGuard dst0 pid0.val turn q (some (.of .nat g.value)) (st1.mem.view badCta) :=
        ⟨hturn, hqle, rfl, hwr⟩
      have hseg_eq : (L'.program badCta).segment (.k17Wait turn q (some (.of .nat g.value))) =
          (g.k17Program dst0 pid0).segment (.k17Wait turn q (some (.of .nat g.value))) := by
        simp [L', t07SkipWaitLaunch, k17SkipFirstWaitProgram, badCta]
      by_cases hqLt : q < cfg.rankEnd (cfg.tileId pid0.val turn)
      · obtain ⟨cut, hprep, hcut_mem, hcut_empty, hcut_wr, _⟩ :=
          cfg.prepare_next_wait (a := badCta) rfl rfl (st1.mem.view badCta) pid0.val turn q pid0.isLt hturn hqLt hwr
        have hprepLoc : prepareLocal ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))
            ((g.shape dst0).resumedCursor pid0.val turn q) st1.mem = some cut := by
          simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
          exact hprep
        let sEnt := (st1.mem.view badCta).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
        have hres_eq := resumedCursor_eq g dst0 pid0.val turn q
        have hent : ((g.shape dst0).resumedCursor pid0.val turn q).enter (st1.mem.view badCta) = some sEnt := by
          rw [hres_eq]; unfold Cursor.enter
          simp only [Shape.waitCursor, TileShape.product, List.range_one, List.mapM_cons, List.mapM_nil,
            List.lookup, beq_self_eq_true, sEnt]; rfl
        have hed : enterDist ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))
            ((g.shape dst0).resumedCursor pid0.val turn q) st1.mem = some (st1.mem.setView badCta sEnt) := by
          have hretSome : ((g.shape dst0).resumedCursor pid0.val turn q).returned.isNone = Bool.false := by rw [hres_eq]; rfl
          dsimp only [enterDist, Shape.k17Args]
          rw [hretSome]; simp [hent, badCta]
        have hvs : (st1.mem.setView badCta sEnt).view (g.k17Agent dst0 pid0) = sEnt :=
          view_setView_of_enter (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl st1.mem hent
        have hcode := Cursor.prepare_code_runs hprep hent
        let mem2 := (st1.mem.setView badCta sEnt).setView badCta cut.evaluated.state
        have hrun2 : ((L'.program badCta).segment (.k17Wait turn q (some (.of .nat g.value)))).run st1.mem = some mem2 := by
          rw [hseg_eq]; dsimp only [k17Program]; rw [if_pos hgdW]
          simp only [agentProgramLocal, hprepLoc, hed, harg, bind, Option.bind_some]
          rw [Segment.ofStmts_run_view, hvs, hcode]; rfl
        have hf := hcut_empty sEnt
        have hrd2 : ((L'.program badCta).segment (.k17Wait turn q (some (.of .nat g.value)))).reads st1.mem = ∅ := by
          rw [hseg_eq]; dsimp only [k17Program]; rw [if_pos hgdW]
          simp only [agentProgramLocal, hprepLoc, hed, harg]
          ext p; simp [Segment.ofStmts, hvs, hf]
        have hwr2 : ((L'.program badCta).segment (.k17Wait turn q (some (.of .nat g.value)))).writes st1.mem = ∅ := by
          rw [hseg_eq]; dsimp only [k17Program]; rw [if_pos hgdW]
          simp only [agentProgramLocal, hprepLoc, hed, harg]
          ext p; simp [Segment.ofStmts, hvs, hf]
        have hmem2_cell : ∀ p, mem2.cell p = st1.mem.cell p := fun p =>
          (cell_setView_of_same_mem (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl _
            (by rw [hvs, hcut_mem]; exact (cursor_enter_preserves hent).1.symm) p).trans
            (cell_setView_of_same_mem (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl st1.mem (cursor_enter_preserves hent).1 p)
        have hnxt : ((L'.program badCta).next (.k17Wait turn q (some (.of .nat g.value))) st1.mem).cursor =
            some (.waiting ⟨badCta, cfg.waitEvent (q + 1), .noValue⟩ [] (fun vs => .k17Wait turn (q + 1) (vs.head?.join))) := by
          have hpEq : L'.program badCta = g.k17SkipFirstWaitProgram dst0 pid0 := by simp [L', t07SkipWaitLaunch, badCta]
          rw [hpEq]; dsimp only [k17SkipFirstWaitProgram, k17Program]
          rw [if_pos hgdW, if_pos hqLt]; rfl
        let st2 : Config T07PC :=
          { st1 with
            mem := mem2
            history := st1.history ++ [.segment badCta
              (((L'.program badCta).segment (.k17Wait turn q (some (.of .nat g.value)))).reads st1.mem)
              (((L'.program badCta).segment (.k17Wait turn q (some (.of .nat g.value)))).writes st1.mem)]
            pc := Function.update st1.pc badCta
              (((L'.program badCta).next (.k17Wait turn q (some (.of .nat g.value))) st1.mem).cursor) }
        have hstep : step L' st1 (.agent badCta) st2 :=
          step.segment (by simp [st1, Function.update_self]) rfl (by rw [hseg_eq]; rfl)
            (fun p hp => by rw [hrd2, hwr2] at hp; simp at hp) hrun2
        have hwrNext : cfg.WaitReady pid0.val turn (mem2.view badCta) := by
          rw [DistState.view_setView_after_stepStmts (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl _ _ (by rw [hvs]; exact hcode)]
          exact hcut_wr
        obtain ⟨csF, fin, hrunF, hcompF, hcVF⟩ := ih turn (q + 1) st2 h1le hturn (by omega)
          (by omega) hpend
          (fun a hnea => by
            change Function.update (Function.update st.pc badCta _) badCta _ a = none
            rw [Function.update_of_ne hnea, Function.update_of_ne hnea]; exact hoth a hnea)
          (fun q' => by change mem2.cell _ = _; rw [hmem2_cell]; exact hrdy q')
          (fun p => by
            have htr2 : st2.trace = st1.trace := by simp [st2, Machine.trace, Occurrence.event?]
            rw [htr2]; exact hnoInf1 p)
          (by change mem2.cell _ = _; rw [hmem2_cell]; exact hcV) hwrNext
          (by change Function.update st1.pc badCta _ badCta = _; rw [Function.update_self, hnxt])
        exact ⟨.agent badCta :: .agent badCta :: csF, fin, .cons hstW (.cons hstep hrunF), hcompF, hcVF⟩
      · have hqEq : q = cfg.rankEnd (cfg.tileId pid0.val turn) := by omega
        subst hqEq
        obtain ⟨cut, hprep, hent, hfoot_rd, hfoot_wr, _, _, hcut_next⟩ :=
          cfg.prepare_turn_finish (a := badCta) rfl rfl (st1.mem.view badCta) pid0.val turn pid0.isLt hturn hwr
        have hprepLoc : prepareLocal ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))
            ((g.shape dst0).resumedCursor pid0.val turn ((g.shape dst0).rankEnd ((g.shape dst0).tileId pid0.val turn))) st1.mem = some cut := by
          simp only [prepareLocal, Shape.k17Args, k17Agent, Agent.cta?, Option.isSome_some, guard, ite_true, bind]
          exact hprep
        let sEnt := (st1.mem.view badCta).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
        have hres_eq := resumedCursor_eq g dst0 pid0.val turn (cfg.rankEnd (cfg.tileId pid0.val turn))
        have hed : enterDist ((g.shape dst0).k17Args (g.k17Agent dst0 pid0))
            ((g.shape dst0).resumedCursor pid0.val turn ((g.shape dst0).rankEnd ((g.shape dst0).tileId pid0.val turn))) st1.mem =
            some (st1.mem.setView badCta sEnt) := by
          have hretSome : (cfg.resumedCursor pid0.val turn (cfg.rankEnd (cfg.tileId pid0.val turn))).returned.isNone = Bool.false := by
            rw [hres_eq]; rfl
          dsimp only [enterDist, Shape.k17Args]
          dsimp only [cfg, badCta] at hretSome hent ⊢
          rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, bind, hent, Option.bind_some, pure, sEnt, badCta]; rfl
        have hvs : (st1.mem.setView badCta sEnt).view (g.k17Agent dst0 pid0) = sEnt :=
          view_setView_of_enter (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl st1.mem hent
        have hcode : stepStmts cut.evaluated.code sEnt = some cut.evaluated.state :=
          Cursor.prepare_code_runs hprep hent
        let mem2 := (st1.mem.setView badCta sEnt).setView badCta cut.evaluated.state
        have hrun2 : ((L'.program badCta).segment (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value)))).run st1.mem = some mem2 := by
          rw [hseg_eq]; dsimp only [k17Program, cfg]; rw [if_pos hgdW]
          simp only [agentProgramLocal, hprepLoc, hed, harg, bind, Option.bind_some]
          rw [Segment.ofStmts_run_view, hvs, hcode]; rfl
        have hacc2 : ∀ p, p ∈ ((L'.program badCta).segment (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value)))).reads st1.mem ∪
            ((L'.program badCta).segment (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value)))).writes st1.mem →
            AccessibleAt L'.symm badCta p ∧ ¬ InFlight st1.trace p := by
          intro p hp
          refine ⟨?_, hnoInf1 p⟩
          rw [hseg_eq] at hp
          rcases hp with hpr | hpw
          · dsimp only [k17Program, cfg] at hpr; rw [if_pos hgdW] at hpr
            simp only [agentProgramLocal, hprepLoc, hed, harg, Segment.ofStmts, hvs] at hpr
            obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hpr
            have htrd := hfoot_rd hmem
            have hplain : reg.name.toList.head? ≠ some '@' := by rcases htrd with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
            rw [viewName_address_plain badCta reg off hplain]; exact ⟨trivial, Or.inl rfl⟩
          · dsimp only [k17Program, cfg] at hpw; rw [if_pos hgdW] at hpw
            simp only [agentProgramLocal, hprepLoc, hed, harg, Segment.ofStmts, hvs] at hpw
            obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hpw
            have htwr := hfoot_wr hmem
            have hregC : reg = "C" := htwr.1
            have hplain : reg.name.toList.head? ≠ some '@' := by rw [hregC]; decide
            rw [viewName_address_plain badCta reg off hplain]; exact ⟨trivial, Or.inl rfl⟩
        have hmem2_other : ∀ p, ¬ (p.space = .global dst0.val ∧ (p.region, p.offset) ∈ cfg.tileWriteSet (cfg.tileId pid0.val turn)) →
            mem2.cell p = st1.mem.cell p := by
          intro p hnot
          have hnotWr : p ∉ (Segment.ofStmts badCta cut.evaluated.code).writes (st1.mem.setView badCta sEnt) := by
            intro hin
            simp only [Segment.ofStmts] at hin
            obtain ⟨⟨reg, off⟩, hmem, rfl⟩ := hin
            have hmem' : (reg, off) ∈ (stmtsFoot cut.evaluated.code sEnt).2 := by
              change (reg, off) ∈ (stmtsFoot cut.evaluated.code ((st1.mem.setView badCta sEnt).view (g.k17Agent dst0 pid0))).2 at hmem
              rwa [hvs] at hmem
            have htw := hfoot_wr hmem'
            have hregC : reg = "C" := htw.1
            have hplain : reg.name.toList.head? ≠ some '@' := by rw [hregC]; decide
            rw [viewName_address_plain badCta reg off hplain] at hnot
            exact hnot ⟨rfl, htw⟩
          have hrunStmts : (Segment.ofStmts badCta cut.evaluated.code).run (st1.mem.setView badCta sEnt) = some mem2 := by
            rw [Segment.ofStmts_run_view, hvs, hcode]; rfl
          exact ((Segment.ofStmts_footprintSound_of_cta (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl cut.evaluated.code).frame _ _ hrunStmts p hnotWr).trans
            (cell_setView_of_same_mem (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl st1.mem (cursor_enter_preserves hent).1 p)
        have hcV2 : mem2.cell (g.cCell dst0.val r0 c0) = badCell := by
          rw [hmem2_other]; exact hcV
          intro hmem
          have htNe : cfg.tileId pid0.val turn ≠ pid0.val := by
            unfold Shape.tileId
            have h1 : 1 * cfg.sms.val ≤ turn * cfg.sms.val := Nat.mul_le_mul_right _ h1le
            have h2 : 0 < cfg.sms.val := g.posSMS
            omega
          exact g.tileWriteSet_disjoint dst0 htLt ht0Lt htNe hmem.2
            ⟨rfl, r0, c0, rfl, le_rfl, Nat.lt_add_of_pos_right g.posBM, hcov0.2.2.2.1, le_rfl,
              Nat.lt_add_of_pos_right g.posBN, g.offN_lt_N dst0 ht0Lt⟩
        have hrdy2 : ∀ q' : Fin g.w, mem2.cell (g.readyCell dst0.val q'.val) = MemCell.of .nat g.value := by
          intro q'
          rw [hmem2_other]; exact hrdy q'
          intro hmem; exact (by decide : ("ready" : RegionName) ≠ "C") hmem.2.1
        let st2 : Config T07PC :=
          { st1 with
            mem := mem2
            history := st1.history ++ [.segment badCta
              (((L'.program badCta).segment (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value)))).reads st1.mem)
              (((L'.program badCta).segment (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value)))).writes st1.mem)]
            pc := Function.update st1.pc badCta
              (((L'.program badCta).next (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value))) st1.mem).cursor) }
        have hstep : step L' st1 (.agent badCta) st2 :=
          step.segment (by simp [st1, Function.update_self]) rfl (by rw [hseg_eq]; rfl) hacc2 hrun2
        by_cases hnext : turn + 1 < cfg.ctaTurns pid0.val
        · let nb := cfg.rankBeg (cfg.tileId pid0.val (turn + 1))
          have hnxt : ((L'.program badCta).next (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value))) st1.mem).cursor =
              some (.waiting ⟨badCta, cfg.waitEvent nb, .noValue⟩ [] (fun vs => .k17Wait (turn + 1) nb (vs.head?.join))) := by
            have hpEq : L'.program badCta = g.k17SkipFirstWaitProgram dst0 pid0 := by simp [L', t07SkipWaitLaunch, badCta]
            rw [hpEq]; dsimp only [k17SkipFirstWaitProgram, k17Program]
            rw [if_pos hgdW, if_neg hqLt, if_pos hnext]; rfl
          have hcn : cfg.WaitReady pid0.val (turn + 1) cut.evaluated.state ∧
              cut.next = some (cfg.waitSiteGroup (cfg.rankBeg (cfg.tileId pid0.val (turn + 1))),
                cfg.waitCursor pid0.val (turn + 1) (cfg.rankBeg (cfg.tileId pid0.val (turn + 1)))) := by
            simpa [hnext] using hcut_next
          have hwrNext : cfg.WaitReady pid0.val (turn + 1) (mem2.view badCta) := by
            rw [DistState.view_setView_after_stepStmts (c := ⟨dst0.val, [pid0.val, 2]⟩) rfl _ _ (by rw [hvs]; exact hcode)]
            exact hcn.1
          have hcovN := cfg.tile_coverage (cfg.tile_lt_total pid0.isLt hnext)
          have hsub : (cfg.ctaTurns pid0.val - turn) * (g.w + 2) =
              (cfg.ctaTurns pid0.val - (turn + 1)) * (g.w + 2) + (g.w + 2) := by
            have : cfg.ctaTurns pid0.val - turn = (cfg.ctaTurns pid0.val - (turn + 1)) + 1 := by omega
            rw [this, Nat.add_mul, one_mul]
          obtain ⟨csF, fin, hrunF, hcompF, hcVF⟩ := ih (turn + 1) nb st2 (by omega) hnext hcovN.2.2.2.2.1
            (by omega) hpend
            (fun a hnea => by
              change Function.update (Function.update st.pc badCta _) badCta _ a = none
              rw [Function.update_of_ne hnea, Function.update_of_ne hnea]; exact hoth a hnea)
            hrdy2
            (fun p => by
              have htr2 : st2.trace = st1.trace := by simp [st2, Machine.trace, Occurrence.event?]
              rw [htr2]; exact hnoInf1 p)
            hcV2 hwrNext (by change Function.update st1.pc badCta _ badCta = _; rw [Function.update_self, hnxt])
          exact ⟨.agent badCta :: .agent badCta :: csF, fin, .cons hstW (.cons hstep hrunF), hcompF, hcVF⟩
        · have hnxt : ((L'.program badCta).next (.k17Wait turn (cfg.rankEnd (cfg.tileId pid0.val turn)) (some (.of .nat g.value))) st1.mem).cursor = none := by
            have hpEq : L'.program badCta = g.k17SkipFirstWaitProgram dst0 pid0 := by simp [L', t07SkipWaitLaunch, badCta]
            rw [hpEq]; dsimp only [k17SkipFirstWaitProgram, k17Program]
            rw [if_pos hgdW, if_neg hqLt, if_neg hnext]; rfl
          refine ⟨[.agent badCta, .agent badCta], st2, .cons hstW (.cons hstep (.nil _)), ?_, hcV2⟩
          refine ⟨fun a => ?_, fun o ho => by rw [hpend] at ho; cases ho⟩
          by_cases hba : a = badCta
          · subst hba; change Function.update st1.pc badCta _ badCta = none; rw [Function.update_self, hnxt]
          · change Function.update (Function.update st.pc badCta _) badCta _ a = none
            rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hoth a hba
  -- Dispatch on whether `badCta` has a turn 1 (`1 < cfg.ctaTurns pid0.val`) or already retired at Step 1!
  by_cases hmore : 1 < cfg.ctaTurns pid0.val
  · have hcov1 := cfg.tile_coverage (cfg.tile_lt_total pid0.isLt hmore)
    have hcn1 : cfg.WaitReady pid0.val 1 cut1.evaluated.state ∧
        cut1.next = some (cfg.waitSiteGroup (cfg.rankBeg (cfg.tileId pid0.val 1)),
          cfg.waitCursor pid0.val 1 (cfg.rankBeg (cfg.tileId pid0.val 1))) := by
      simpa [hmore] using hcut1_next
    have hwr1 : cfg.WaitReady pid0.val 1 (u4'.mem.view badCta) := by
      have h1 : cfg.WaitReady pid0.val 1 (s1.mem.view badCta) := by
        change cfg.WaitReady pid0.val 1 (σ₂.view badCta)
        rw [hσ2_vw]; exact hcn1.1
      have hguard := (g.k17WaitGuard_of_sameLocal (dst := dst0) (pid := pid0.val) (turn := 1)
        (q := cfg.rankBeg (cfg.tileId pid0.val 1)) (ret := some (.of .nat g.value)) hsim4.badLocal).mp
        ⟨hmore, hcov1.2.2.2.2.1, rfl, h1⟩
      exact hguard.2.2.2
    have hpc1 : u4'.pc badCta = some (.waiting ⟨badCta, cfg.waitEvent (cfg.rankBeg (cfg.tileId pid0.val 1)), .noValue⟩ []
        (fun vs => .k17Wait 1 (cfg.rankBeg (cfg.tileId pid0.val 1)) (vs.head?.join))) := by
      rw [hsim4.badPC]
      change Function.update (L'.initial init).pc badCta _ badCta = _
      rw [Function.update_self]
      have hpEq : L'.program badCta = g.k17SkipFirstWaitProgram dst0 pid0 := by simp [L', t07SkipWaitLaunch, badCta]
      rw [hpEq]; dsimp only [k17SkipFirstWaitProgram]
      rw [if_pos hgd0, if_pos hmore]; rfl
    have hnoInf4 : ∀ p, ¬ InFlight u4'.trace p := by
      intro p hinf
      rw [hsim4.trace] at hinf
      obtain ⟨tr, htrP, _⟩ := hinf
      obtain ⟨o, ho, _⟩ := g.inFlight_mem_pending inv4 htrP
      rw [hpend4] at ho; cases ho
    obtain ⟨csF, fin, hrunF, hcompF, hcVF⟩ :=
      hfinishBad ((cfg.ctaTurns pid0.val - 1) * (g.w + 2) + g.w) 1 (cfg.rankBeg (cfg.tileId pid0.val 1)) u4'
        le_rfl hmore hcov1.2.2.2.2.1 (by omega) hpend4' hothersNone hreadyAll hnoInf4 hsim4.cVal hwr1 hpc1
    exact ⟨.agent badCta :: (csRest' ++ csF), fin, .cons hstep1 (catRun hrRest' hrunF), hcompF, hcVF⟩
  · refine ⟨.agent badCta :: csRest', u4', .cons hstep1 hrRest', ?_, hsim4.cVal⟩
    refine ⟨fun a => ?_, fun o ho => by rw [hpend4'] at ho; cases ho⟩
    by_cases hba : a = badCta
    · subst hba
      rw [hsim4.badPC]
      change Function.update (L'.initial init).pc badCta _ badCta = none
      rw [Function.update_self]
      have hpEq : L'.program badCta = g.k17SkipFirstWaitProgram dst0 pid0 := by simp [L', t07SkipWaitLaunch, badCta]
      rw [hpEq]; dsimp only [k17SkipFirstWaitProgram]
      rw [if_pos hgd0, if_neg hmore]; rfl
    · exact hothersNone a hba

#axiomsClean t07_skipWait_fails
#print_trust_assumptions t07_skipWait_fails

end GlobalShape
end
end VeriTile.Bench.T07.AllSchedules
