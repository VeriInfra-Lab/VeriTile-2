import VeriTile.Dist.Judgment
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D3 (`all_to_all_vdev_2d_offset_inter_node`) Forwarding Protocol Abstract Model (P5 + P8 + C8 Reuse)

Abstract event-level model (**no source connection** to `all_to_all_vdev_2d_offset_inter_node.py`)
of the **forwarding-protocol** inter-node All-to-AllV (`#185` P5 redo, owner 2026-12-10 decisions
9.6 / 9.7 Q4 (b) / 9.8 Q2 (c)), aligned to `#1451` (`db071a9c8`) C1–C14 / H1–H2 and superseding
the `#1454` C4/C6 pull model's `.ownRank` theorems.

## Why the Forwarding Protocol (LIT-c10 Option (d), Pure LIT-c06 Shape)

LIT-c10 (`#1462`/`#1463`) marked third-rank NVLink reads of an InfiniBand-delivered relay buffer
across a CUDA `.sys` barrier (`intraBar`, L272 / K11) as **N** (not guaranteed by documentation).
This model eliminates every third-rank buffer read and proves zero payload/metadata/signal
dependence on the L272 `intraBar` (K11) (which remains modelled as present per `#1451` `db071a9c8`,
pending the owner's decision on deleting it):

- **Geometry**: `2` nodes × `2` local ranks per node = `4` PEs (`Fin 4`), `2` CTAs per PE
  (`metaCta r = .cta ⟨r, [0]⟩` and `pushCta r = .cta ⟨r, [1]⟩`, `8` CTAs total, `gridRank _ := 1`).
- **Strictly `reach = .ownRank` (and arbitrary `reach : ShmemReach`)**:
  - **Zero payload/metadata/signal dependence on `intraBar` (L272 / repaired L313 / K11)**:
    per `#1451` (`db071a9c8`), the intra-node barrier `intraBar` (`.atomic .sys`) is modelled as
    **present** in `metaPlan` after C11's `fwd_signal` SETs and before GR2 (pinned L272 / repaired
    L313), with full M2 `RosterDiscipline` and liveness, while **zero** payload, metadata, or
    signal `HB` edges use `intraBar` (no `ordIntraBar` field even exists in `FwdInv`!). Every
    cross-rank transfer delivery is observed **solely** by the destination rank itself via
    `SyncEdge` (`metaSigCell` on `metaCta d`) or `QuietCompletionEdge` (`relaySigCell` on
    `metaCta rl` for Hop-1 `transfer_buffer`, and `fwdSigCell` on **both** `metaCta d` and
    `pushCta d` for Hop-2 `fwd_buffer`, matching C12), with `p.space = .global o.rankOf`
    (`Or.inr rfl`) — pure LIT-c06 shape!
- **Exact 12-step event sequence per launch `l` (`0 ≤ l < K`, `#1451` `db071a9c8` C1–C14, pinned + repaired lines):**
  1. **Setup & C8 Signal Zeroing (pinned L139–142 / repaired L146–155):**
     `metaCta r` zeroes all 12 of rank `r`'s own signal words (`metaSigCell r s k`,
     `relaySigCell r sn`, `fwdSigCell r srcLr`) via NVSHMEM `.shmem` `signal_op SET 0`
     (`Event.bump ⟨.word sig, .set, 0, .shmem .release⟩`; zero plain stores on signal words),
     then enters opening `peBar` (pinned L142 / repaired L155).
  2. **Build local metadata & GR1 (pinned L154–178 / repaired L167–192):**
     `metaCta r` computes `per_node_offsets` and `in_offsets` (`buildMetaSeg`) and joins
     `pushCta r` at GR1 (`gridBar r` round `3*l + 1`, `.atomic .gpu`).
  3. **Metadata exchange (pinned L183–202, C1):** `metaCta s` issues `splitPut`/`offsetPut`
     signalling NBI puts into every target `d`'s `recv_splits`/`recv_offsets` + `metaSigCell`.
  4. **Hop-1 push to relay (pinned L215–226 / repaired L229–250, C2/C10):** `pushCta s` issues
     Hop-1 `dataPut`s into each target node's relay `rl = relayOf s tn`, calls `quiet` (C2),
     and signals `relaySigCell rl (nodeOf s)`.
  5. **Metadata wait & P8 output metadata (pinned L236–265 / repaired L255, C3):** `metaCta d`
     waits `.shmem .acquire` on its own `metaSigCell`s (C3) and runs `computeOutMetaSeg` from
     memory (proving P8 `CountsAgree` & `OffsetsAgree`).
  6. **Relay own-rank wait (repaired L290–291, C4):** `metaCta rl` waits `.shmem .acquire` on its
     own `relaySigCell rl 0` and `relaySigCell rl 1` (observing Hop-1 `transfer_buffer` strictly
     on rank `rl` via `QuietCompletionEdge`).
  7. **Hop-2 forwarding (`put` + `quiet` + `signal`, repaired L292–312, C9/C11):** for each
     same-node destination `d`, `metaCta rl` forwards `d`'s rows from `transfer_buffer` into
     `d`'s **own** symmetric `fwd_buffer` (C9) via `fwdPut`, calls `quiet`, and signals `d`'s
     **own** `fwdSigCell d (localRankOf rl)` (C11).
  8. **Intra-node barrier (pinned L272 / repaired L313, K11 — carries no payload):** `metaCta r`
     enters `intraBar (nodeOf r)` (`.atomic .sys`); modelled as present per `#1451`, unused for
     any data/metadata/signal visibility.
  9. **Intra-rank GR2 (pinned L273 / repaired L314–316, C5):** `metaCta d` and `pushCta d`
     synchronize at GR2 (`gridBar d` round `3*l + 2`, `.atomic .gpu`), ordering `metaCta d`'s
     P8 `out_splits`/`out_offsets` before `pushCta d`.
  10. **Per-CTA own-rank waits (repaired L320–322, C12 + C14):** **both** `metaCta d` and
      `pushCta d` wait `.shmem .acquire` on rank `d`'s **own** `fwdSigCell d 0` and `fwdSigCell d 1`
      (C12, direct `QuietCompletionEdge` on `d`'s own `fwd_buffer` strictly at `reach = .ownRank`!)
      and on rank `d`'s **own** `metaSigCell d s k` (C14, matching `#1451` `db071a9c8`).
  11. **Local read/copy (repaired L325–342, C13):** both CTAs on rank `d` read solely from rank
      `d`'s own `fwd_buffer` into rank `d`'s own local `output` (`localCopySeg`).
  12. **Closing C7 quiet + GR3 + closing PE barrier (pinned L308–310 / repaired L346–349):**
      C7 `quiet`, GR3 (`gridBar d` round `3*l + 3`), and closing `peBar` (pinned L310 / repaired L349).

## Multi-Launch C8 Signal Reuse (`K ≥ 1`, Owner 9.7 Q4 (b) + Owner 9.8 Q2 (c))

`fwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach) (p : Params) (w : CellWrites)` runs
`K` consecutive forwarding launches in a single `History` sharing the **same** 12 signal words per
rank (`metaSigCell`, `relaySigCell`, `fwdSigCell`), the **same** barrier counters (`peBar`,
`gridBar`), and the **same** local metadata/output buffers (`per_node_offsets`, `in_offsets`,
`out_splits`, `out_offsets`, `output`), while indexing the four remote-put staging regions
(`recv_splits`, `recv_offsets`, `transfer_buffer`, `fwd_buffer`) by launch stage `l < K`. The per-launch staging buffers are a modelling device: the source
reuses these buffers in place on every call (its `stage` indexes only the host-pinned
`send_recv_num_tokens`). They are needed in a single-`History` `.ownRank` run because `.ownRank` `.shmem` edges cannot carry a local-read → remote-put anti-dependence out
of rank `d` to a remote writer `s ≠ d`). Arbitrary dirty initial signal values are permitted before
launch `0` (`ValidInit` constrains only `in_splits`). In addition, `forwarding_sequential_two_launch_reuse`
composes two `K = 1` runs sequentially, reusing every single buffer and signal word from dirty
post-launch-0 signals (`= 1`). It is the only in-place buffer reuse covered here, and it assumes
launch 1 is `Complete` on every rank before launch 2 starts (premise; the source's L310 closing
barrier and stream order are not modelled across that boundary).

## Model-vs-Source Deviations (`#1451` `db071a9c8`)

- **No source connection**: this is an abstract event-level model, not lowered from Python/Triton.
- **L146 CAS-word store & L313 `intraBar`**: `#1451` L313 (pinned L272) keeps the CUDA CAS
  intra-node barrier in place while an owner question decides whether to delete it. This model
  includes `intraBar` as a `.rendezvous` barrier (`.atomic .sys`) at step 8 (abstracting away
  L146's masked plain store 0 to CAS words), and proves that **no payload, metadata, or signal
  visibility relies on `intraBar`**. No launch without `intraBar` is built here; whether L272 is
  deleted is `#1451` Q-a.
- **C8 `quiet()` before L142 (repaired L154)**: in `#1451`, CTA 0 calls `quiet()` between L147–151
  `signal_op SET 0` and L155 `barrier_all_block`; in `VeriTile.Dist`, `Event.bump` on a signal word
  takes effect synchronously at fire time (`Fire.bump`), so a `quiet()` on `.delivered` is a no-op
  for bumps. Similarly, L191/L314 `quiet`s and L240/L316 `membar`s with no unquieted puts/payload
  are omitted from the minimal abstract step sequence.
- **C10 `relay_splits`/`relay_offsets` descriptors**: `#1451` puts split/offset descriptors to the
  relay before C2 `quiet()`; this model parameterizes relay copy bounds by `p.count`/`p.perNodeOffset`.
- **C11 `signal_op` / C12 `EQ 1`**: C11 sets `fwd_signal` to `1` (`SET 1`) and C12 waits `EQ 1`;
  since C8 zeroes `fwd_signal` to `0` before L142 and each relay bumps it once per launch, our
  model's `.add 1` + `.ge 1` reaches the exact same `{0, 1}` lockstep state (`memSig`).
- **Fixed `2 × 2` geometry & `2` CTAs/PE**: models 2 nodes × 2 local ranks (`4` PEs) and `2` CTAs/PE.

All headline theorems use **zero direct `CountingEdge`s**, `#axiomsClean`, and
`#print_trust_assumptions: none`.
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## 1. Multi-node × multi-PE × multi-CTA geometry & signed S7 `AllToAllLayout` -/

/-- Node index (`0` or `1`) of rank `r : Fin 4` (`local_world_size = 2`). -/
def nodeOf (r : Fin 4) : Fin 2 := ⟨r.val / 2, by omega⟩

/-- Intra-node local rank (`0` or `1`) of rank `r : Fin 4`. -/
def localRankOf (r : Fin 4) : Fin 2 := ⟨r.val % 2, by omega⟩

/-- Global rank `node * 2 + localRank`. -/
def rankOf (n lr : Fin 2) : Fin 4 := ⟨n.val * 2 + lr.val, by omega⟩

/-- D3 relay rank on `tgtNode` for sender `s`: same local rank on destination node. -/
def relayOf (s : Fin 4) (tgtNode : Fin 2) : Fin 4 := rankOf tgtNode (localRankOf s)

@[simp] theorem nodeOf_rankOf (n lr : Fin 2) : nodeOf (rankOf n lr) = n := by
  fin_cases n <;> fin_cases lr <;> rfl

@[simp] theorem localRankOf_rankOf (n lr : Fin 2) : localRankOf (rankOf n lr) = lr := by
  fin_cases n <;> fin_cases lr <;> rfl

@[simp] theorem rankOf_node_local (r : Fin 4) : rankOf (nodeOf r) (localRankOf r) = r := by
  fin_cases r <;> rfl

theorem rankOf_inj {n₁ lr₁ n₂ lr₂ : Fin 2} (h : rankOf n₁ lr₁ = rankOf n₂ lr₂) :
    n₁ = n₂ ∧ lr₁ = lr₂ := by
  fin_cases n₁ <;> fin_cases lr₁ <;> fin_cases n₂ <;> fin_cases lr₂ <;> simp_all [rankOf]

theorem relayOf_eq_iff {s₁ s₂ : Fin 4} {tn₁ tn₂ : Fin 2} :
    relayOf s₁ tn₁ = relayOf s₂ tn₂ ↔ tn₁ = tn₂ ∧ localRankOf s₁ = localRankOf s₂ := by
  unfold relayOf
  constructor
  · exact rankOf_inj
  · rintro ⟨rfl, h⟩; rw [h]

theorem sender_eq_of_relay_and_node {s₁ s₂ : Fin 4} {tn : Fin 2}
    (hr : relayOf s₁ tn = relayOf s₂ tn) (hn : nodeOf s₁ = nodeOf s₂) : s₁ = s₂ := by
  have hlr := (relayOf_eq_iff.mp hr).2
  rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hn, hlr]

theorem fin2_cases (x : Fin 2) : x = 0 ∨ x = 1 := by
  fin_cases x <;> simp

/-- Exclusive prefix sum `∑_{k < n} f k`. -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixSum f n + f n

theorem prefixSum_mono (f : Nat → Nat) : Monotone (prefixSum f) := by
  intro a b hab
  induction hab with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)

/-- Variable-length split parameters for one 2-node × 2-local-rank D3 call. -/
structure Params where
  /-- Elements per token row (`0 < H`). -/
  H : Nat
  /-- Per-source-node relay capacity (`max_num_token`). -/
  maxNumToken : Nat
  /-- `count s d` = number of token rows rank `s` sends to rank `d`. -/
  count : Fin 4 → Fin 4 → Nat

/-- Each sender's outgoing tokens to any target node fit in one `maxNumToken` relay slot. -/
def Params.FitsRelay (p : Params) : Prop :=
  ∀ (s : Fin 4) (tn : Fin 2), p.count s (rankOf tn 0) + p.count s (rankOf tn 1) ≤ p.maxNumToken

/-- Exclusive row offset of rank `s`'s chunk for `d` in `s`'s `input` buffer (L169 `in_offsets`). -/
def Params.sendOffset (p : Params) (s d : Fin 4) : Nat :=
  prefixSum (fun k => if h : k < 4 then p.count s ⟨k, h⟩ else 0) d.val

/-- Exclusive row offset of `(s, d)` inside `relayOf s (nodeOf d)`'s slot for `nodeOf s`
(L158 `per_node_offsets`). -/
def Params.perNodeOffset (p : Params) (s d : Fin 4) : Nat :=
  if localRankOf d = 0 then 0 else p.count s (rankOf (nodeOf d) 0)

/-- Exclusive row offset of source `s`'s chunk in destination `d`'s `output` buffer
(L256 `out_source_offset`). -/
def Params.recvOffset (p : Params) (d s : Fin 4) : Nat :=
  prefixSum (fun k => if h : k < 4 then p.count ⟨k, h⟩ d else 0) s.val

/-- Signed S7 `AllToAllLayout 4` for D3's compact output buffer. -/
def Params.compactLayout (p : Params) : AllToAllLayout 4 where
  count := p.count
  sendOffset := p.sendOffset
  recvOffset := p.recvOffset

theorem Params.compactLayout_wellFormed (p : Params) : p.compactLayout.WellFormed := by
  let boundary : Fin 4 → Fin 5 → Nat := fun d k =>
    prefixSum (fun i => if h : i < 4 then p.count ⟨i, h⟩ d else 0) k.val
  refine AllToAllLayout.prefix_wellFormed p.compactLayout boundary ?_ ?_ ?_
  · intro d a b hab
    exact prefixSum_mono _ (Fin.le_iff_val_le_val.mp hab)
  · intro d s; rfl
  · intro s d
    change p.count s d ≤
      prefixSum (fun i => if h : i < 4 then p.count ⟨i, h⟩ d else 0) (s.val + 1) -
      prefixSum (fun i => if h : i < 4 then p.count ⟨i, h⟩ d else 0) s.val
    rw [prefixSum, dif_pos s.isLt]
    exact Nat.le_of_eq (Nat.add_sub_cancel_left _ _).symm

theorem Params.perNodeOffset_add_le (p : Params) (hfit : p.FitsRelay) (s d : Fin 4) :
    p.perNodeOffset s d + p.count s d ≤ p.maxNumToken := by
  have hf := hfit s (nodeOf d)
  unfold perNodeOffset
  fin_cases d <;> simp [localRankOf, nodeOf, rankOf] at hf ⊢ <;> omega

theorem Params.count_le_maxNumToken (p : Params) (hfit : p.FitsRelay) (s d : Fin 4) :
    p.count s d ≤ p.maxNumToken := by
  have := p.perNodeOffset_add_le hfit s d; omega

/-! ## 2. Agents, memory addresses, symmetric heap, and barrier counters -/

/-- CTA 0 on rank `r`: C8 signal zeroing, PE barriers, metadata, relay Hop-2 forwarding,
own-rank waits, and `src_lr = 0` local copy. -/
def metaCta (r : Fin 4) : Agent := .cta ⟨r.val, [0]⟩

/-- CTA 1 on rank `r`: Hop-1 data pushes to relays and `src_lr = 1` local copy. -/
def pushCta (r : Fin 4) : Agent := .cta ⟨r.val, [1]⟩

/-- Local-copy CTA on destination rank `d` for source `s` (partitioned by `localRankOf s`). -/
def copyCtaOf (d : Fin 4) (srcLr : Fin 2) : Agent :=
  if srcLr = 0 then metaCta d else pushCta d

theorem metaCta_inj {r₁ r₂ : Fin 4} (h : metaCta r₁ = metaCta r₂) : r₁ = r₂ := by
  simp only [metaCta, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

theorem pushCta_inj {r₁ r₂ : Fin 4} (h : pushCta r₁ = pushCta r₂) : r₁ = r₂ := by
  simp only [pushCta, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

theorem metaCta_ne_pushCta (r₁ r₂ : Fin 4) : metaCta r₁ ≠ pushCta r₂ := by
  intro h; simp [metaCta, pushCta] at h

/-- Symmetric heap regions for the forwarding protocol (`output` is local / non-symmetric). -/
def isSymm : RegionName → Bool
  | "in_splits" | "per_node_offsets" | "in_offsets"
  | "recv_splits" | "recv_offsets" | "out_splits" | "out_offsets"
  | "input" | "transfer_buffer" | "fwd_buffer"
  | "meta_signal" | "relay_signal" | "fwd_signal" => true
  | _ => false

/-! ### Physical cell addresses -/

-- Read-only inputs and rank-local metadata / output (shared across all launches)
def inSplitsCell (r d : Fin 4) : Addr := ⟨.global r.val, "in_splits", d.val⟩
def perNodeOffCell (r d : Fin 4) : Addr := ⟨.global r.val, "per_node_offsets", d.val⟩
def inOffCell (r d : Fin 4) : Addr := ⟨.global r.val, "in_offsets", d.val⟩
def outSplitsCell (d s : Fin 4) : Addr := ⟨.global d.val, "out_splits", s.val⟩
def outOffCell (d s : Fin 4) : Addr := ⟨.global d.val, "out_offsets", s.val⟩
def inputCell (s : Fin 4) (idx : Nat) : Addr := ⟨.global s.val, "input", idx⟩
def outputCell (d : Fin 4) (idx : Nat) : Addr := ⟨.global d.val, "output", idx⟩

-- Shared reused signal pad words (12 words per rank, zeroed at L139 by C8 signal_op SET)
def metaSigCell (d s : Fin 4) (kind : Fin 2) : Addr :=
  ⟨.global d.val, "meta_signal", s.val * 2 + kind.val⟩
def relaySigCell (relay : Fin 4) (srcNode : Fin 2) : Addr :=
  ⟨.global relay.val, "relay_signal", srcNode.val⟩
def fwdSigCell (d : Fin 4) (srcLr : Fin 2) : Addr :=
  ⟨.global d.val, "fwd_signal", srcLr.val⟩

/-- Uniform index over all 12 signal words owned by rank `r` (zeroed at L139 by C8 `signal_op SET`). -/
def sigCellOf (r : Fin 4) (idx : Fin 12) : Addr :=
  if h : idx.val < 8 then
    metaSigCell r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩
  else if h2 : idx.val < 10 then
    relaySigCell r ⟨idx.val - 8, by omega⟩
  else
    fwdSigCell r ⟨idx.val - 10, by omega⟩

theorem sigCellOf_space (r : Fin 4) (idx : Fin 12) :
    (sigCellOf r idx).space = .global r.val := by
  unfold sigCellOf
  split_ifs <;> rfl

theorem sigCellOf_symm (r : Fin 4) (idx : Fin 12) :
    isSymm (sigCellOf r idx).region = true := by
  unfold sigCellOf
  split_ifs <;> rfl

theorem sigCellOf_meta (r s : Fin 4) (k : Fin 2) :
    sigCellOf r ⟨s.val * 2 + k.val, by omega⟩ = metaSigCell r s k := by
  unfold sigCellOf
  have h8 : s.val * 2 + k.val < 8 := by omega
  rw [dif_pos h8]
  have hd : (s.val * 2 + k.val) / 2 = s.val := by omega
  have hm : (s.val * 2 + k.val) % 2 = k.val := by omega
  simp [metaSigCell, hd, hm]

theorem sigCellOf_relay (r : Fin 4) (sn : Fin 2) :
    sigCellOf r ⟨8 + sn.val, by omega⟩ = relaySigCell r sn := by
  unfold sigCellOf
  have h1 : ¬ (8 + sn.val < 8) := by omega
  have h2 : 8 + sn.val < 10 := by omega
  rw [dif_neg h1, dif_pos h2]
  simp [relaySigCell]

theorem sigCellOf_fwd (r : Fin 4) (lr : Fin 2) :
    sigCellOf r ⟨10 + lr.val, by omega⟩ = fwdSigCell r lr := by
  unfold sigCellOf
  have h1 : ¬ (10 + lr.val < 8) := by omega
  have h2 : ¬ (10 + lr.val < 10) := by omega
  rw [dif_neg h1, dif_neg h2]
  simp [fwdSigCell]

theorem sigCellOf_inj {r₁ r₂ : Fin 4} {i₁ i₂ : Fin 12}
    (h : sigCellOf r₁ i₁ = sigCellOf r₂ i₂) : r₁ = r₂ ∧ i₁ = i₂ := by
  have hr : r₁ = r₂ := by
    have hs := congrArg Addr.space h
    rw [sigCellOf_space, sigCellOf_space] at hs
    exact Fin.ext (Space.global.inj hs)
  subst hr
  fin_cases i₁ <;> fin_cases i₂ <;>
    simp [sigCellOf, metaSigCell, relaySigCell, fwdSigCell] at h ⊢

-- Stage-indexed remote-put staging buffers (stage = 0 for single-launch K = 1)
def recvSplitsCell (stage : Nat) (d s : Fin 4) : Addr :=
  ⟨.global d.val, "recv_splits", stage * 4 + s.val⟩
def recvOffsetsCell (stage : Nat) (d s : Fin 4) : Addr :=
  ⟨.global d.val, "recv_offsets", stage * 4 + s.val⟩
def relayCell (relay : Fin 4) (idx : Nat) : Addr :=
  ⟨.global relay.val, "transfer_buffer", idx⟩
def recvCell (d : Fin 4) (idx : Nat) : Addr :=
  ⟨.global d.val, "fwd_buffer", idx⟩

/-- Source element cell `(s, d, k)` in sender `s`'s `input` buffer. -/
def Params.sendDataCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  inputCell s (p.sendOffset s d * p.H + k)

/-- Hop-1 staging cell `(stage, s, d, k)` in `relayOf s (nodeOf d)`'s `transfer_buffer`. -/
def Params.relayDataCell (p : Params) (stage : Nat) (s d : Fin 4) (k : Nat) : Addr :=
  relayCell (relayOf s (nodeOf d))
    (((stage * 2 + (nodeOf s).val) * p.maxNumToken + p.perNodeOffset s d) * p.H + k)

/-- Hop-2 staging cell `(stage, s, d, k)` in destination `d`'s **own** symmetric `fwd_buffer` (C9). -/
def Params.recvDataCell (p : Params) (stage : Nat) (s d : Fin 4) (k : Nat) : Addr :=
  recvCell d (((stage * 4 + s.val) * p.maxNumToken) * p.H + k)

/-- Destination element cell `(s, d, k)` in destination `d`'s local `output` buffer. -/
def Params.outputDataCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  outputCell d (p.recvOffset d s * p.H + k)

theorem recvSplitsCell_inj {l₁ l₂ : Nat} {d₁ s₁ d₂ s₂ : Fin 4}
    (h : recvSplitsCell l₁ d₁ s₁ = recvSplitsCell l₂ d₂ s₂) :
    l₁ = l₂ ∧ d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hd, _, ho⟩ := h
  exact ⟨by omega, Fin.ext hd, Fin.ext (by omega)⟩

theorem recvOffsetsCell_inj {l₁ l₂ : Nat} {d₁ s₁ d₂ s₂ : Fin 4}
    (h : recvOffsetsCell l₁ d₁ s₁ = recvOffsetsCell l₂ d₂ s₂) :
    l₁ = l₂ ∧ d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hd, _, ho⟩ := h
  exact ⟨by omega, Fin.ext hd, Fin.ext (by omega)⟩

theorem metaSigCell_inj {d₁ s₁ d₂ s₂ : Fin 4} {k₁ k₂ : Fin 2}
    (h : metaSigCell d₁ s₁ k₁ = metaSigCell d₂ s₂ k₂) :
    d₁ = d₂ ∧ s₁ = s₂ ∧ k₁ = k₂ := by
  simp only [metaSigCell, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hd, _, ho⟩ := h
  exact ⟨Fin.ext hd, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem relaySigCell_inj {r₁ r₂ : Fin 4} {sn₁ sn₂ : Fin 2}
    (h : relaySigCell r₁ sn₁ = relaySigCell r₂ sn₂) : r₁ = r₂ ∧ sn₁ = sn₂ := by
  simp only [relaySigCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem fwdSigCell_inj {d₁ d₂ : Fin 4} {lr₁ lr₂ : Fin 2}
    (h : fwdSigCell d₁ lr₁ = fwdSigCell d₂ lr₂) : d₁ = d₂ ∧ lr₁ = lr₂ := by
  simp only [fwdSigCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem Params.relayDataCell_inj (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    {l₁ l₂ : Nat} {s₁ d₁ s₂ d₂ : Fin 4} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.relayDataCell l₁ s₁ d₁ k₁ = p.relayDataCell l₂ s₂ d₂ k₂) :
    l₁ = l₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  simp only [relayDataCell, relayCell, Addr.mk.injEq, Space.global.injEq] at heq
  obtain ⟨hrel, _, hoff⟩ := heq
  have hrel' : relayOf s₁ (nodeOf d₁) = relayOf s₂ (nodeOf d₂) := Fin.ext hrel
  obtain ⟨hnd, hlrs⟩ := relayOf_eq_iff.mp hrel'
  have hb₁ := p.perNodeOffset_add_le hfit s₁ d₁
  have hb₂ := p.perNodeOffset_add_le hfit s₂ d₂
  have hrow : (l₁ * 2 + (nodeOf s₁).val) * p.maxNumToken + p.perNodeOffset s₁ d₁ + k₁ / p.H =
              (l₂ * 2 + (nodeOf s₂).val) * p.maxNumToken + p.perNodeOffset s₂ d₂ + k₂ / p.H := by
    have hdiv := congrArg (· / p.H) hoff
    dsimp only at hdiv
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_div hH, Nat.mul_add_div hH] at hdiv
    exact hdiv
  have hmod : k₁ % p.H = k₂ % p.H := by
    have hm := congrArg (· % p.H) hoff
    dsimp only at hm
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_mod, Nat.mul_add_mod] at hm
    exact hm
  have hk₁div : k₁ / p.H < p.count s₁ d₁ := (Nat.div_lt_iff_lt_mul hH).mpr hk₁
  have hk₂div : k₂ / p.H < p.count s₂ d₂ := (Nat.div_lt_iff_lt_mul hH).mpr hk₂
  have hlt₁ : p.perNodeOffset s₁ d₁ + k₁ / p.H < p.maxNumToken :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk₁div _) hb₁
  have hlt₂ : p.perNodeOffset s₂ d₂ + k₂ / p.H < p.maxNumToken :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk₂div _) hb₂
  have hMpos : 0 < p.maxNumToken := Nat.lt_of_le_of_lt (Nat.zero_le _) hlt₁
  have hslot : l₁ * 2 + (nodeOf s₁).val = l₂ * 2 + (nodeOf s₂).val := by
    have hd := congrArg (· / p.maxNumToken) hrow
    dsimp only at hd
    rw [Nat.add_assoc, Nat.add_assoc, Nat.mul_comm _ p.maxNumToken, Nat.mul_comm _ p.maxNumToken,
      Nat.mul_add_div hMpos, Nat.mul_add_div hMpos,
      Nat.div_eq_of_lt hlt₁, Nat.div_eq_of_lt hlt₂] at hd
    omega
  have hl : l₁ = l₂ := by have := (nodeOf s₁).isLt; have := (nodeOf s₂).isLt; omega
  have hns : nodeOf s₁ = nodeOf s₂ := Fin.ext (by omega)
  have hs : s₁ = s₂ := by rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hns, hlrs]
  subst hl; subst hs
  have hrow' : p.perNodeOffset s₁ d₁ + k₁ / p.H = p.perNodeOffset s₁ d₂ + k₂ / p.H := by
    omega
  have hd : d₁ = d₂ := by
    by_contra hne
    have : (localRankOf d₁ = 0 ∧ localRankOf d₂ = 1) ∨ (localRankOf d₁ = 1 ∧ localRankOf d₂ = 0) := by
      fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hnd hne ⊢
    rcases this with ⟨h0, h1⟩ | ⟨h1, h0⟩
    · have ha0 : d₁ = rankOf (nodeOf d₂) 0 := by
        calc d₁ = rankOf (nodeOf d₁) (localRankOf d₁) := (rankOf_node_local d₁).symm
          _ = rankOf (nodeOf d₂) 0 := by rw [hnd, h0]
      have hpo1 : p.perNodeOffset s₁ d₁ = 0 := by simp [Params.perNodeOffset, h0]
      have hpo2 : p.perNodeOffset s₁ d₂ = p.count s₁ d₁ := by
        simp [Params.perNodeOffset, h1, ha0]
      rw [hpo1, hpo2, Nat.zero_add] at hrow'
      have hge : p.count s₁ d₁ ≤ k₁ / p.H := by rw [hrow']; exact Nat.le_add_right _ _
      exact Nat.not_lt_of_ge hge hk₁div
    · have hb0 : d₂ = rankOf (nodeOf d₁) 0 := by
        calc d₂ = rankOf (nodeOf d₂) (localRankOf d₂) := (rankOf_node_local d₂).symm
          _ = rankOf (nodeOf d₁) 0 := by rw [← hnd, h0]
      have hpo1 : p.perNodeOffset s₁ d₁ = p.count s₁ d₂ := by
        simp [Params.perNodeOffset, h1, hb0]
      have hpo2 : p.perNodeOffset s₁ d₂ = 0 := by simp [Params.perNodeOffset, h0]
      rw [hpo1, hpo2, Nat.zero_add] at hrow'
      have hge : p.count s₁ d₂ ≤ k₂ / p.H := by rw [← hrow']; exact Nat.le_add_right _ _
      exact Nat.not_lt_of_ge hge hk₂div
  subst hd
  have hkdiv : k₁ / p.H = k₂ / p.H := by omega
  have hk : k₁ = k₂ := by
    have := Nat.div_add_mod k₁ p.H; have := Nat.div_add_mod k₂ p.H; omega
  exact ⟨rfl, rfl, rfl, hk⟩

theorem Params.recvDataCell_inj (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    {l₁ l₂ : Nat} {s₁ d₁ s₂ d₂ : Fin 4} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.recvDataCell l₁ s₁ d₁ k₁ = p.recvDataCell l₂ s₂ d₂ k₂) :
    l₁ = l₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  simp only [recvDataCell, recvCell, Addr.mk.injEq, Space.global.injEq] at heq
  obtain ⟨hd, _, hoff⟩ := heq
  have hd' : d₁ = d₂ := Fin.ext hd
  subst hd'
  have hrow : (l₁ * 4 + s₁.val) * p.maxNumToken + k₁ / p.H =
              (l₂ * 4 + s₂.val) * p.maxNumToken + k₂ / p.H := by
    have hdiv := congrArg (· / p.H) hoff
    dsimp only at hdiv
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_div hH, Nat.mul_add_div hH] at hdiv
    exact hdiv
  have hmod : k₁ % p.H = k₂ % p.H := by
    have hm := congrArg (· % p.H) hoff
    dsimp only at hm
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_mod, Nat.mul_add_mod] at hm
    exact hm
  have hk₁div : k₁ / p.H < p.maxNumToken :=
    Nat.lt_of_lt_of_le ((Nat.div_lt_iff_lt_mul hH).mpr hk₁) (p.count_le_maxNumToken hfit s₁ d₁)
  have hk₂div : k₂ / p.H < p.maxNumToken :=
    Nat.lt_of_lt_of_le ((Nat.div_lt_iff_lt_mul hH).mpr hk₂) (p.count_le_maxNumToken hfit s₂ d₁)
  have hMpos : 0 < p.maxNumToken := Nat.lt_of_le_of_lt (Nat.zero_le _) hk₁div
  have hslot : l₁ * 4 + s₁.val = l₂ * 4 + s₂.val := by
    have hdiv := congrArg (· / p.maxNumToken) hrow
    dsimp only at hdiv
    rw [Nat.mul_comm _ p.maxNumToken, Nat.mul_comm _ p.maxNumToken,
      Nat.mul_add_div hMpos, Nat.mul_add_div hMpos,
      Nat.div_eq_of_lt hk₁div, Nat.div_eq_of_lt hk₂div] at hdiv
    omega
  have hl : l₁ = l₂ := by have := s₁.isLt; have := s₂.isLt; omega
  have hs : s₁ = s₂ := Fin.ext (by omega)
  subst hl; subst hs
  have hkdiv : k₁ / p.H = k₂ / p.H := by omega
  have hk : k₁ = k₂ := by
    have := Nat.div_add_mod k₁ p.H; have := Nat.div_add_mod k₂ p.H; omega
  exact ⟨rfl, rfl, rfl, hk⟩

theorem Params.outputDataCell_inj (p : Params) (hH : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin 4} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.outputDataCell s₁ d₁ k₁ = p.outputDataCell s₂ d₂ k₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  simp only [outputDataCell, outputCell, Addr.mk.injEq, Space.global.injEq] at heq
  obtain ⟨hd, _, hoff⟩ := heq
  have hd' : d₁ = d₂ := Fin.ext hd
  subst hd'
  have hrow : p.recvOffset d₁ s₁ + k₁ / p.H = p.recvOffset d₁ s₂ + k₂ / p.H := by
    have hdiv := congrArg (· / p.H) hoff
    dsimp only at hdiv
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_div hH, Nat.mul_add_div hH] at hdiv
    exact hdiv
  have hmod : k₁ % p.H = k₂ % p.H := by
    have hm := congrArg (· % p.H) hoff
    dsimp only at hm
    rw [Nat.mul_comm _ p.H, Nat.mul_comm _ p.H, Nat.mul_add_mod, Nat.mul_add_mod] at hm
    exact hm
  have hk₁div : k₁ / p.H < p.count s₁ d₁ := (Nat.div_lt_iff_lt_mul hH).mpr hk₁
  have hk₂div : k₂ / p.H < p.count s₂ d₁ := (Nat.div_lt_iff_lt_mul hH).mpr hk₂
  have hrec₁ : p.compactLayout.Receives d₁ s₁ (p.recvOffset d₁ s₁ + k₁ / p.H) :=
    ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hk₁div _⟩
  have hrec₂ : p.compactLayout.Receives d₁ s₂ (p.recvOffset d₁ s₁ + k₁ / p.H) := by
    rw [hrow]; exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hk₂div _⟩
  have hs : s₁ = s₂ := p.compactLayout_wellFormed d₁ s₁ s₂ _ hrec₁ hrec₂
  subst hs
  have hkdiv : k₁ / p.H = k₂ / p.H := by omega
  have hk : k₁ = k₂ := by
    have := Nat.div_add_mod k₁ p.H; have := Nat.div_add_mod k₂ p.H; omega
  exact ⟨rfl, rfl, hk⟩

/-! ### Barrier counters & rosters (M2; `intraBar` L272/L313 present per `#1451`, unused for payload!) -/

/-- All-PE NVSHMEM barrier counter (pinned L142 opening & L310 closing; repaired L155 & L349). -/
def peBar : Counter := .rendezvous 1

/-- Per-node intra-node barrier counter (pinned L272 / repaired L313, `.atomic .sys`; modelled as
present per `#1451` `db071a9c8`, while ZERO payload/metadata/signal visibility relies on it!). -/
def intraBar (n : Fin 2) : Counter := .rendezvous (2 + n.val)

/-- Per-rank cooperative grid barrier counter (L178 GR1, L273 GR2, L308 GR3; purely intra-rank). -/
def gridBar (r : Fin 4) : Counter := .rendezvous (4 * (r.val + 1))

def peRoster : List Agent := [metaCta 0, metaCta 1, metaCta 2, metaCta 3]
def intraRoster (n : Fin 2) : List Agent := [metaCta (rankOf n 0), metaCta (rankOf n 1)]
def gridRoster (r : Fin 4) : List Agent := [metaCta r, pushCta r]

/-- Barrier roster for the forwarding protocol: `peBar`, `intraBar 0..1` (carries no payload),
and `gridBar 0..3`. -/
def fwdRoster : Counter → Option (List Agent)
  | .rendezvous 1 => some peRoster
  | .rendezvous 2 => some (intraRoster 0)
  | .rendezvous 3 => some (intraRoster 1)
  | .rendezvous 4 => some (gridRoster 0)
  | .rendezvous 8 => some (gridRoster 1)
  | .rendezvous 12 => some (gridRoster 2)
  | .rendezvous 16 => some (gridRoster 3)
  | _ => none

theorem fwdRoster_peBar : fwdRoster peBar = some peRoster := rfl
theorem fwdRoster_intraBar (n : Fin 2) : fwdRoster (intraBar n) = some (intraRoster n) := by
  fin_cases n <;> rfl
theorem fwdRoster_gridBar (r : Fin 4) : fwdRoster (gridBar r) = some (gridRoster r) := by
  fin_cases r <;> rfl
theorem peRoster_nodup : peRoster.Nodup := by decide
theorem intraRoster_nodup (n : Fin 2) : (intraRoster n).Nodup := by fin_cases n <;> decide
theorem gridRoster_nodup (r : Fin 4) : (gridRoster r).Nodup := by fin_cases r <;> decide

/-! ## 3. Footprint-sound segments (`buildMetaSeg`, `computeOutMetaSeg`, `localCopySeg`) -/

def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

def readOnlySeg (a : Agent) (R : Set Addr) : Segment where
  agent := a
  run := some
  reads _ := R
  writes _ := ∅

theorem readOnlySeg_footprintSound (a : Agent) (R : Set Addr) :
    (readOnlySeg a R).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block σ c.rank c.pid).symm
    | group c g => exact (DistState.setSubView_subView σ (.group c g)).symm
    | thread c g t => exact (DistState.setSubView_subView σ (.thread c g t)).symm
  reads_determine σ₁ σ₂ _ hloc :=
    ⟨rfl, rfl, fun _ h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound :=
  readOnlySeg_footprintSound a ∅

noncomputable def readNatOr0 (c : MemCell) : Nat := (c.readAs .nat).getD 0
@[simp] theorem readNatOr0_of_nat (n : Nat) : readNatOr0 (.of .nat n) = n := rfl

private theorem plain_addr_cta (r : Fin 4) (pid : Nat) (reg : RegionName) (off : Nat)
    (h : reg = "in_splits" ∨ reg = "per_node_offsets" ∨ reg = "in_offsets" ∨
         reg = "recv_splits" ∨ reg = "recv_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets" ∨
         reg = "fwd_buffer" ∨ reg = "output") :
    ViewName.address (.cta ⟨r.val, [pid]⟩) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

private theorem visible_cta (r : Fin 4) (pid : Nat) (reg : RegionName) (off : Nat)
    (h : reg = "in_splits" ∨ reg = "per_node_offsets" ∨ reg = "in_offsets" ∨
         reg = "recv_splits" ∨ reg = "recv_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets" ∨
         reg = "fwd_buffer" ∨ reg = "output") :
    ViewName.Visible (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, reg, off⟩ := by
  rw [← plain_addr_cta r pid reg off h]
  exact ViewName.visible_address (.cta ⟨r.val, [pid]⟩) reg off

private theorem name_eq_cta_iff (r : Fin 4) (pid : Nat) (reg : RegionName)
    (h : reg = "in_splits" ∨ reg = "per_node_offsets" ∨ reg = "in_offsets" ∨
         reg = "recv_splits" ∨ reg = "recv_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets" ∨
         reg = "fwd_buffer" ∨ reg = "output")
    (q : Addr) (hvis : ViewName.Visible (.cta ⟨r.val, [pid]⟩) q) :
    ViewName.name (.cta ⟨r.val, [pid]⟩) q hvis = reg ↔ q.space = .global r.val ∧ q.region = reg := by
  constructor
  · intro hn
    have h1 := ViewName.address_name (.cta ⟨r.val, [pid]⟩) q hvis
    rw [hn, plain_addr_cta r pid reg q.offset h] at h1
    exact ⟨congrArg Addr.space h1.symm, congrArg Addr.region h1.symm⟩
  · rintro ⟨hsp, hreg⟩
    cases q with | mk sp rn off =>
    dsimp only at hsp hreg; subst hsp; cases hreg
    have hEq : (⟨.global r.val, reg, off⟩ : Addr) = ViewName.address (.cta ⟨r.val, [pid]⟩) reg off :=
      (plain_addr_cta r pid reg off h).symm
    have hna := ViewName.name_address (.cta ⟨r.val, [pid]⟩) reg off
      (ViewName.visible_address (.cta ⟨r.val, [pid]⟩) reg off)
    have hdep : ∀ (q' : Addr) (hv' : ViewName.Visible (.cta ⟨r.val, [pid]⟩) q'),
        q' = ViewName.address (.cta ⟨r.val, [pid]⟩) reg off →
        ViewName.name (.cta ⟨r.val, [pid]⟩) q' hv' = reg := by
      intro q' hv' heq; subst heq; exact hna
    exact hdep _ hvis hEq

private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem sameLocal_setView_self (σ : DistState) (r : Fin 4) (pid : Nat)
    (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta ⟨r.val, [pid]⟩) σ
      (σ.setView (.cta ⟨r.val, [pid]⟩) { σ.view (.cta ⟨r.val, [pid]⟩) with mem := m }) := by
  let a : Agent := .cta ⟨r.val, [pid]⟩
  let b : BlockState := { σ.view a with mem := m }
  change { σ.subView a with mem := ((σ.setSubView a b).subView a).mem } =
    (σ.setSubView a b).subView a
  rw [DistState.subView_setSubView σ (a := a) (c := ⟨r.val, [pid]⟩) rfl b]
  have hpids : (σ.subView a).pids = DistState.programIds [pid] :=
    DistState.subView_pids σ (a := a) (c := ⟨r.val, [pid]⟩) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem sameLocal_setView_other (σ : DistState) (r : Fin 4) (pid : Nat) (b : BlockState)
    (a : Agent) (hne : a ≠ .cta ⟨r.val, [pid]⟩) :
    DistState.SameLocal a σ (σ.setView (.cta ⟨r.val, [pid]⟩) b) := by
  let owner : Agent := .cta ⟨r.val, [pid]⟩
  have hctx : (σ.setSubView owner b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := owner) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c =>
    change { σ.subView (.cta c) with mem := ((σ.setSubView owner b).subView (.cta c)).mem } =
      (σ.setSubView owner b).subView (.cta c)
    have hp1 := DistState.subView_pids σ (a := .cta c) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView owner b) (a := .cta c) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c g =>
    change { σ.subView (.group c g) with mem := ((σ.setSubView owner b).subView (.group c g)).mem } =
      (σ.setSubView owner b).subView (.group c g)
    have hp1 := DistState.subView_pids σ (a := .group c g) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView owner b) (a := .group c g) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c g t =>
    change { σ.subView (.thread c g t) with mem := ((σ.setSubView owner b).subView (.thread c g t)).mem } =
      (σ.setSubView owner b).subView (.thread c g t)
    have hp1 := DistState.subView_pids σ (a := .thread c g t) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView owner b) (a := .thread c g t) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

private theorem sameLocal_setView_pair (σ₁ σ₂ : DistState) (r : Fin 4) (pid : Nat)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (.cta ⟨r.val, [pid]⟩) σ₁ σ₂) :
    DistState.SameLocal (.cta ⟨r.val, [pid]⟩)
      (σ₁.setView (.cta ⟨r.val, [pid]⟩) { σ₁.view (.cta ⟨r.val, [pid]⟩) with mem := m₁ })
      (σ₂.setView (.cta ⟨r.val, [pid]⟩) { σ₂.view (.cta ⟨r.val, [pid]⟩) with mem := m₂ }) := by
  let a : Agent := .cta ⟨r.val, [pid]⟩
  have h1 := sameLocal_setView_self σ₁ r pid m₁
  have h2 := sameLocal_setView_self σ₂ r pid m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with mem := ((σ₂.setView a { σ₂.view a with mem := m₂ }).view a).mem }) h1
  have hml := congrArg (fun b => { b with mem := ((σ₂.setView a { σ₂.view a with mem := m₂ }).view a).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

private theorem write_two_regions_cell (σ : DistState) (r : Fin 4)
    {r₁ r₂ : RegionName}
    (h₁ : r₁ = "in_splits" ∨ r₁ = "per_node_offsets" ∨ r₁ = "in_offsets" ∨
          r₁ = "recv_splits" ∨ r₁ = "recv_offsets" ∨ r₁ = "out_splits" ∨ r₁ = "out_offsets" ∨
          r₁ = "fwd_buffer" ∨ r₁ = "output")
    (h₂ : r₂ = "in_splits" ∨ r₂ = "per_node_offsets" ∨ r₂ = "in_offsets" ∨
          r₂ = "recv_splits" ∨ r₂ = "recv_offsets" ∨ r₂ = "out_splits" ∨ r₂ = "out_offsets" ∨
          r₂ = "fwd_buffer" ∨ r₂ = "output")
    (f₁ f₂ : Nat → MemCell) (q : Addr) :
    (σ.setView (metaCta r) { σ.view (metaCta r) with
      mem := fun reg off =>
        if reg = r₁ ∧ off < 4 then f₁ off
        else if reg = r₂ ∧ off < 4 then f₂ off
        else (σ.view (metaCta r)).mem reg off }).cell q =
      if q.space = .global r.val ∧ q.region = r₁ ∧ q.offset < 4 then f₁ q.offset
      else if q.space = .global r.val ∧ q.region = r₂ ∧ q.offset < 4 then f₂ q.offset
      else σ.cell q := by
  change (σ.setSubView (metaCta r) _).cell q = _
  by_cases hvis : ViewName.Visible (metaCta r) q
  · rw [DistState.cell_setSubView_of_visible σ rfl _ q hvis]
    dsimp only
    have hi₁ := name_eq_cta_iff r 0 r₁ h₁ q hvis
    have hi₂ := name_eq_cta_iff r 0 r₂ h₂ q hvis
    by_cases c₁ : q.space = .global r.val ∧ q.region = r₁ ∧ q.offset < 4
    · have c₁' : ViewName.name (metaCta r) q hvis = r₁ ∧ q.offset < 4 :=
        ⟨hi₁.mpr ⟨c₁.1, c₁.2.1⟩, c₁.2.2⟩
      rw [if_pos c₁', if_pos c₁]
    · have nc₁' : ¬ (ViewName.name (metaCta r) q hvis = r₁ ∧ q.offset < 4) := fun h =>
        c₁ ⟨(hi₁.mp h.1).1, (hi₁.mp h.1).2, h.2⟩
      rw [if_neg nc₁', if_neg c₁]
      by_cases c₂ : q.space = .global r.val ∧ q.region = r₂ ∧ q.offset < 4
      · have c₂' : ViewName.name (metaCta r) q hvis = r₂ ∧ q.offset < 4 :=
          ⟨hi₂.mpr ⟨c₂.1, c₂.2.1⟩, c₂.2.2⟩
        rw [if_pos c₂', if_pos c₂]
      · have nc₂' : ¬ (ViewName.name (metaCta r) q hvis = r₂ ∧ q.offset < 4) := fun h =>
          c₂ ⟨(hi₂.mp h.1).1, (hi₂.mp h.1).2, h.2⟩
        rw [if_neg nc₂', if_neg c₂]
        exact DistState.subView_mem_visible σ rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (metaCta r) _ q hvis]
    have nc₁ : ¬ (q.space = .global r.val ∧ q.region = r₁ ∧ q.offset < 4) := by
      rintro ⟨hsp, hreg, _⟩; apply hvis
      cases q with | mk sp rn off =>
      dsimp only at hsp hreg; subst hsp; subst hreg; exact visible_cta r 0 _ off h₁
    have nc₂ : ¬ (q.space = .global r.val ∧ q.region = r₂ ∧ q.offset < 4) := by
      rintro ⟨hsp, hreg, _⟩; apply hvis
      cases q with | mk sp rn off =>
      dsimp only at hsp hreg; subst hsp; subst hreg; exact visible_cta r 0 _ off h₂
    simp [nc₁, nc₂]

/-! ### Phase 1 segment `buildMetaSeg` (L154–174) -/

noncomputable def buildMetaState (r : Fin 4) (σ : DistState) : DistState :=
  let cnt : Nat → Nat := fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0
  σ.setView (metaCta r) { σ.view (metaCta r) with
    mem := fun reg off =>
      if reg = "per_node_offsets" ∧ off < 4 then
        .of .nat (if off % 2 = 0 then 0 else cnt (off - 1))
      else if reg = "in_offsets" ∧ off < 4 then
        .of .nat (prefixSum cnt off)
      else (σ.view (metaCta r)).mem reg off }

def buildMetaReads (r : Fin 4) : Set Addr := { q | ∃ d : Fin 4, q = inSplitsCell r d }
def buildMetaWrites (r : Fin 4) : Set Addr := { q | ∃ d : Fin 4, q = perNodeOffCell r d ∨ q = inOffCell r d }

noncomputable def buildMetaSeg (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (buildMetaState r σ)
  reads _ := buildMetaReads r
  writes _ := buildMetaWrites r

theorem buildMetaState_cell (r : Fin 4) (σ : DistState) (q : Addr) :
    (buildMetaState r σ).cell q =
      let cnt : Nat → Nat := fun k => if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0
      if q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4 then
        .of .nat (if q.offset % 2 = 0 then 0 else cnt (q.offset - 1))
      else if q.space = .global r.val ∧ q.region = "in_offsets" ∧ q.offset < 4 then
        .of .nat (prefixSum cnt q.offset)
      else σ.cell q := by
  unfold buildMetaState
  have hfn : (fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0) =
      (fun k => if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0) := by
    funext k
    by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readNatOr0 (σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "in_splits" k)) = _
      rw [plain_addr_cta r 0 "in_splits" k (Or.inl rfl)]; rfl
    · simp [hk]
  simpa only [hfn] using
    write_two_regions_cell σ r (Or.inr (Or.inl rfl)) (Or.inr (Or.inr (Or.inl rfl))) _ _ q

theorem buildMetaState_perNodeOff (p : Params) (r d : Fin 4) (σ : DistState)
    (hin : ∀ k : Fin 4, σ.cell (inSplitsCell r k) = .of .nat (p.count r k)) :
    (buildMetaState r σ).cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d) := by
  rw [buildMetaState_cell]
  simp only [perNodeOffCell, d.isLt, and_self, ↓reduceIte]
  congr 1
  fin_cases d <;> simp [Params.perNodeOffset, localRankOf, nodeOf, rankOf, hin]

theorem buildMetaState_inOff (p : Params) (r d : Fin 4) (σ : DistState)
    (hin : ∀ k : Fin 4, σ.cell (inSplitsCell r k) = .of .nat (p.count r k)) :
    (buildMetaState r σ).cell (inOffCell r d) = .of .nat (p.sendOffset r d) := by
  rw [buildMetaState_cell]
  simp only [inOffCell, d.isLt, and_self, ↓reduceIte,
    show ("in_offsets" : RegionName) ≠ "per_node_offsets" by decide, false_and, and_false]
  have hfn : (fun k => if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0) =
      (fun k => if h : k < 4 then p.count r ⟨k, h⟩ else 0) := by
    funext k; by_cases hk : k < 4 <;> simp [hk, hin]
  rw [hfn]; rfl

theorem buildMetaState_frame (r : Fin 4) (σ : DistState) {q : Addr} (hq : q ∉ buildMetaWrites r) :
    (buildMetaState r σ).cell q = σ.cell q := by
  rw [buildMetaState_cell]; dsimp only
  by_cases c₁ : q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4
  · exfalso; apply hq; refine ⟨⟨q.offset, c₁.2.2⟩, Or.inl ?_⟩
    cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₁.1, c₁.2.1, rfl⟩
  · rw [if_neg c₁]
    by_cases c₂ : q.space = .global r.val ∧ q.region = "in_offsets" ∧ q.offset < 4
    · exfalso; apply hq; refine ⟨⟨q.offset, c₂.2.2⟩, Or.inr ?_⟩
      cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₂.1, c₂.2.1, rfl⟩
    · rw [if_neg c₂]

theorem buildMetaSeg_footprintSound (r : Fin 4) : (buildMetaSeg r).FootprintSound where
  frame σ σ' hrun q hq := by cases hrun; exact buildMetaState_frame r σ hq
  confined σ σ' hrun := by
    cases hrun
    exact ⟨⟨_, rfl⟩, fun a hna _ => sameLocal_setView_other σ r 0 _ a (fun heq => hna (heq ▸ rfl))⟩
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩; cases hrun
    refine ⟨buildMetaState r σ₂, rfl, ?_, sameLocal_setView_pair σ₁ σ₂ r 0 _ _ hloc⟩
    intro q hq
    have hcnt : (fun k => if h : k < 4 then readNatOr0 (σ₁.cell (inSplitsCell r ⟨k, h⟩)) else 0) =
                (fun k => if h : k < 4 then readNatOr0 (σ₂.cell (inSplitsCell r ⟨k, h⟩)) else 0) := by
      funext k; by_cases hk : k < 4
      · simp only [hk, ↓reduceDIte]; rw [hag (inSplitsCell r ⟨k, hk⟩) ⟨⟨k, hk⟩, rfl⟩]
      · simp [hk]
    rw [buildMetaState_cell, buildMetaState_cell]; dsimp only
    rcases hq with ⟨d, rfl | rfl⟩
    · simp only [perNodeOffCell, d.isLt, and_self, ↓reduceIte]
      have h1 := congrFun hcnt (d.val - 1); simp only [h1]
    · simp only [inOffCell, d.isLt, and_self, ↓reduceIte,
        show ("in_offsets" : RegionName) ≠ "per_node_offsets" by decide, false_and, and_false]
      rw [hcnt]

/-! ### Phase 2 segment `computeOutMetaSeg` (L241–265; stage-indexed recv tables) -/

noncomputable def computeOutMetaState (stage : Nat) (r : Fin 4) (σ : DistState) : DistState :=
  let rcnt : Nat → Nat := fun k =>
    if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits" (stage * 4 + k)) else 0
  σ.setView (metaCta r) { σ.view (metaCta r) with
    mem := fun reg off =>
      if reg = "out_splits" ∧ off < 4 then
        (σ.view (metaCta r)).mem "recv_splits" (stage * 4 + off)
      else if reg = "out_offsets" ∧ off < 4 then
        .of .nat (prefixSum rcnt off)
      else (σ.view (metaCta r)).mem reg off }

def computeOutMetaReads (stage : Nat) (r : Fin 4) : Set Addr :=
  { q | ∃ s : Fin 4, q = recvSplitsCell stage r s ∨ q = recvOffsetsCell stage r s }

def computeOutMetaWrites (r : Fin 4) : Set Addr :=
  { q | ∃ s : Fin 4, q = outSplitsCell r s ∨ q = outOffCell r s }

noncomputable def computeOutMetaSeg (stage : Nat) (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (computeOutMetaState stage r σ)
  reads _ := computeOutMetaReads stage r
  writes _ := computeOutMetaWrites r

theorem computeOutMetaState_cell (stage : Nat) (r : Fin 4) (σ : DistState) (q : Addr) :
    (computeOutMetaState stage r σ).cell q =
      let rcnt : Nat → Nat := fun k =>
        if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell stage r ⟨k, h⟩)) else 0
      if h₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4 then
        σ.cell (recvSplitsCell stage r ⟨q.offset, h₁.2.2⟩)
      else if q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4 then
        .of .nat (prefixSum rcnt q.offset)
      else σ.cell q := by
  unfold computeOutMetaState
  have hfn : (fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits" (stage * 4 + k)) else 0) =
      (fun k => if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell stage r ⟨k, h⟩)) else 0) := by
    funext k; by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readNatOr0 (σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "recv_splits" (stage * 4 + k))) = _
      rw [plain_addr_cta r 0 "recv_splits" (stage * 4 + k) (Or.inr (Or.inr (Or.inr (Or.inl rfl))))]; rfl
    · simp [hk]
  rw [write_two_regions_cell σ r
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))))]
  simp only [hfn]
  split_ifs with h₁ h₂
  · change σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "recv_splits" (stage * 4 + q.offset)) = _
    rw [plain_addr_cta r 0 "recv_splits" (stage * 4 + q.offset) (Or.inr (Or.inr (Or.inr (Or.inl rfl))))]; rfl
  · rfl
  · rfl

theorem computeOutMetaState_outSplits (stage : Nat) (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (recvSplitsCell stage r k) = .of .nat (p.count k r)) :
    (computeOutMetaState stage r σ).cell (outSplitsCell r s) = .of .nat (p.count s r) := by
  rw [computeOutMetaState_cell]
  simp only [outSplitsCell, s.isLt, and_self, ↓reduceDIte]
  exact hrecv s

theorem computeOutMetaState_outOff (stage : Nat) (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (recvSplitsCell stage r k) = .of .nat (p.count k r)) :
    (computeOutMetaState stage r σ).cell (outOffCell r s) = .of .nat (p.recvOffset r s) := by
  rw [computeOutMetaState_cell]
  simp only [outOffCell, s.isLt, and_self, ↓reduceIte,
    show ("out_offsets" : RegionName) ≠ "out_splits" by decide, false_and, and_false, ↓reduceDIte]
  have hfn : (fun k => if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell stage r ⟨k, h⟩)) else 0) =
      (fun k => if h : k < 4 then p.count ⟨k, h⟩ r else 0) := by
    funext k; by_cases hk : k < 4 <;> simp [hk, hrecv]
  rw [hfn]; rfl

theorem computeOutMetaState_frame (stage : Nat) (r : Fin 4) (σ : DistState) {q : Addr}
    (hq : q ∉ computeOutMetaWrites r) :
    (computeOutMetaState stage r σ).cell q = σ.cell q := by
  rw [computeOutMetaState_cell]; dsimp only
  by_cases c₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4
  · exfalso; apply hq; refine ⟨⟨q.offset, c₁.2.2⟩, Or.inl ?_⟩
    cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₁.1, c₁.2.1, rfl⟩
  · rw [dif_neg c₁]
    by_cases c₂ : q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4
    · exfalso; apply hq; refine ⟨⟨q.offset, c₂.2.2⟩, Or.inr ?_⟩
      cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₂.1, c₂.2.1, rfl⟩
    · rw [if_neg c₂]

theorem computeOutMetaSeg_footprintSound (stage : Nat) (r : Fin 4) :
    (computeOutMetaSeg stage r).FootprintSound where
  frame σ σ' hrun q hq := by cases hrun; exact computeOutMetaState_frame stage r σ hq
  confined σ σ' hrun := by
    cases hrun
    exact ⟨⟨_, rfl⟩, fun a hna _ => sameLocal_setView_other σ r 0 _ a (fun heq => hna (heq ▸ rfl))⟩
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩; cases hrun
    refine ⟨computeOutMetaState stage r σ₂, rfl, ?_, sameLocal_setView_pair σ₁ σ₂ r 0 _ _ hloc⟩
    intro q hq
    have hcnt : (fun k => if h : k < 4 then readNatOr0 (σ₁.cell (recvSplitsCell stage r ⟨k, h⟩)) else 0) =
                (fun k => if h : k < 4 then readNatOr0 (σ₂.cell (recvSplitsCell stage r ⟨k, h⟩)) else 0) := by
      funext k; by_cases hk : k < 4
      · simp only [hk, ↓reduceDIte]; rw [hag (recvSplitsCell stage r ⟨k, hk⟩) ⟨⟨k, hk⟩, Or.inl rfl⟩]
      · simp [hk]
    rw [computeOutMetaState_cell, computeOutMetaState_cell]; dsimp only
    rcases hq with ⟨s, rfl | rfl⟩
    · simp only [outSplitsCell, s.isLt, and_self, ↓reduceDIte]
      exact hag (recvSplitsCell stage r s) ⟨s, Or.inl rfl⟩
    · simp only [outOffCell, s.isLt, and_self, ↓reduceIte,
        show ("out_offsets" : RegionName) ≠ "out_splits" by decide, false_and, and_false, ↓reduceDIte]
      rw [hcnt]

/-! ### Phase 4 local-copy segment `localCopySeg` (purely intra-rank on rank `d`, ZERO cross-rank reads!) -/

/-- Read footprint of `localCopySeg stage p d srcLr`: rank `d`'s own output metadata and
rank `d`'s own `fwd_buffer` cells (C9/C13) for sources `s` with `localRankOf s = srcLr`. -/
def localCopyReads (stage : Nat) (p : Params) (d : Fin 4) (srcLr : Fin 2) : Set Addr :=
  { q | ∃ sn : Fin 2,
      let s := rankOf sn srcLr
      q = outSplitsCell d s ∨ q = outOffCell d s ∨
      ∃ k < p.count s d * p.H, q = p.recvDataCell stage s d k }

/-- Write footprint of `localCopySeg stage p d srcLr`: rank `d`'s own local `output` cells for
sources `s` with `localRankOf s = srcLr`. -/
def localCopyWrites (p : Params) (d : Fin 4) (srcLr : Fin 2) : Set Addr :=
  { q | ∃ sn : Fin 2, ∃ k < p.count (rankOf sn srcLr) d * p.H,
      q = p.outputDataCell (rankOf sn srcLr) d k }

/-- Purely local copy on rank `d`: copies `d`'s own `fwd_buffer` segments for `s₀ = rankOf 0 srcLr`
and `s₁ = rankOf 1 srcLr` into `d`'s own `output` buffer at `p.recvOffset d s * p.H + k` (C13). -/
noncomputable def localCopyState (stage : Nat) (p : Params) (d : Fin 4) (srcLr : Fin 2)
    (σ : DistState) : DistState :=
  let a := copyCtaOf d srcLr
  let s0 := rankOf 0 srcLr
  let s1 := rankOf 1 srcLr
  let off0 := p.recvOffset d s0 * p.H
  let len0 := p.count s0 d * p.H
  let off1 := p.recvOffset d s1 * p.H
  let len1 := p.count s1 d * p.H
  σ.setView a { σ.view a with
    mem := fun reg off =>
      if reg = "output" then
        if off0 ≤ off ∧ off < off0 + len0 then
          (σ.view a).mem "fwd_buffer" (((stage * 4 + s0.val) * p.maxNumToken) * p.H + (off - off0))
        else if off1 ≤ off ∧ off < off1 + len1 then
          (σ.view a).mem "fwd_buffer" (((stage * 4 + s1.val) * p.maxNumToken) * p.H + (off - off1))
        else (σ.view a).mem reg off
      else (σ.view a).mem reg off }

noncomputable def localCopySeg (stage : Nat) (p : Params) (d : Fin 4) (srcLr : Fin 2) : Segment where
  agent := copyCtaOf d srcLr
  run σ := some (localCopyState stage p d srcLr σ)
  reads _ := localCopyReads stage p d srcLr
  writes _ := localCopyWrites p d srcLr

private theorem copyCtaOf_eq_cta (d : Fin 4) (srcLr : Fin 2) :
    copyCtaOf d srcLr = .cta ⟨d.val, [srcLr.val]⟩ := by
  fin_cases srcLr <;> rfl

theorem localCopyState_cell (stage : Nat) (p : Params) (d : Fin 4) (srcLr : Fin 2)
    (σ : DistState) (q : Addr) :
    (localCopyState stage p d srcLr σ).cell q =
      let s0 := rankOf 0 srcLr
      let s1 := rankOf 1 srcLr
      let off0 := p.recvOffset d s0 * p.H
      let len0 := p.count s0 d * p.H
      let off1 := p.recvOffset d s1 * p.H
      let len1 := p.count s1 d * p.H
      if q.space = .global d.val ∧ q.region = "output" then
        if off0 ≤ q.offset ∧ q.offset < off0 + len0 then
          σ.cell (p.recvDataCell stage s0 d (q.offset - off0))
        else if off1 ≤ q.offset ∧ q.offset < off1 + len1 then
          σ.cell (p.recvDataCell stage s1 d (q.offset - off1))
        else σ.cell q
      else σ.cell q := by
  unfold localCopyState
  rw [copyCtaOf_eq_cta]
  change (σ.setSubView (.cta ⟨d.val, [srcLr.val]⟩) _).cell q = _
  have hrb : ∀ off, (σ.view (.cta ⟨d.val, [srcLr.val]⟩)).mem "fwd_buffer" off =
      σ.cell (recvCell d off) := by
    intro off
    change σ.cell (ViewName.address (.cta ⟨d.val, [srcLr.val]⟩) "fwd_buffer" off) = _
    rw [plain_addr_cta d srcLr.val "fwd_buffer" off
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))))]; rfl
  by_cases hvis : ViewName.Visible (.cta ⟨d.val, [srcLr.val]⟩) q
  · rw [DistState.cell_setSubView_of_visible σ rfl _ q hvis]
    dsimp only
    have hi := name_eq_cta_iff d srcLr.val "output"
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))))) q hvis
    by_cases hq : q.space = .global d.val ∧ q.region = "output"
    · rw [if_pos (hi.mpr hq), if_pos hq]
      split_ifs with h0 h1
      · exact hrb _
      · exact hrb _
      · exact DistState.subView_mem_visible σ rfl q hvis
    · rw [if_neg (fun h => hq (hi.mp h)), if_neg hq]
      exact DistState.subView_mem_visible σ rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (.cta ⟨d.val, [srcLr.val]⟩) _ q hvis]
    have nhq : ¬ (q.space = .global d.val ∧ q.region = "output") := by
      rintro ⟨hsp, hreg⟩; apply hvis
      cases q with | mk sp rn off =>
      dsimp only at hsp hreg; subst hsp; subst hreg
      exact visible_cta d srcLr.val "output" off
        (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))))
    rw [if_neg nhq]

private theorem recvOffset_s0_le_s1 (p : Params) (d : Fin 4) (srcLr : Fin 2) :
    p.recvOffset d (rankOf 0 srcLr) + p.count (rankOf 0 srcLr) d ≤
      p.recvOffset d (rankOf 1 srcLr) := by
  fin_cases srcLr <;> simp [Params.recvOffset, rankOf, prefixSum]

theorem localCopyState_output (stage : Nat) (p : Params) (d : Fin 4) (sn srcLr : Fin 2)
    (σ : DistState) {k : Nat} (hk : k < p.count (rankOf sn srcLr) d * p.H) :
    (localCopyState stage p d srcLr σ).cell (p.outputDataCell (rankOf sn srcLr) d k) =
      σ.cell (p.recvDataCell stage (rankOf sn srcLr) d k) := by
  rw [localCopyState_cell]
  simp only [Params.outputDataCell, outputCell, and_self, ↓reduceIte]
  rcases fin2_cases sn with rfl | rfl
  · have hcond : p.recvOffset d (rankOf 0 srcLr) * p.H ≤ p.recvOffset d (rankOf 0 srcLr) * p.H + k ∧
        p.recvOffset d (rankOf 0 srcLr) * p.H + k <
          p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H :=
      ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hk _⟩
    rw [if_pos hcond, Nat.add_sub_cancel_left]
  · have hsep := recvOffset_s0_le_s1 p d srcLr
    have hmul : (p.recvOffset d (rankOf 0 srcLr) + p.count (rankOf 0 srcLr) d) * p.H ≤
        p.recvOffset d (rankOf 1 srcLr) * p.H := Nat.mul_le_mul_right p.H hsep
    rw [Nat.add_mul] at hmul
    have hnot0 : ¬ (p.recvOffset d (rankOf 0 srcLr) * p.H ≤ p.recvOffset d (rankOf 1 srcLr) * p.H + k ∧
        p.recvOffset d (rankOf 1 srcLr) * p.H + k <
          p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H) := by omega
    have hcond1 : p.recvOffset d (rankOf 1 srcLr) * p.H ≤ p.recvOffset d (rankOf 1 srcLr) * p.H + k ∧
        p.recvOffset d (rankOf 1 srcLr) * p.H + k <
          p.recvOffset d (rankOf 1 srcLr) * p.H + p.count (rankOf 1 srcLr) d * p.H :=
      ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hk _⟩
    rw [if_neg hnot0, if_pos hcond1, Nat.add_sub_cancel_left]

theorem localCopyState_frame (stage : Nat) (p : Params) (d : Fin 4) (srcLr : Fin 2)
    (σ : DistState) {q : Addr} (hq : q ∉ localCopyWrites p d srcLr) :
    (localCopyState stage p d srcLr σ).cell q = σ.cell q := by
  rw [localCopyState_cell]; dsimp only
  by_cases c : q.space = .global d.val ∧ q.region = "output"
  · rw [if_pos c]
    by_cases c0 : p.recvOffset d (rankOf 0 srcLr) * p.H ≤ q.offset ∧
        q.offset < p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H
    · exfalso; apply hq
      refine ⟨0, q.offset - p.recvOffset d (rankOf 0 srcLr) * p.H, by omega, ?_⟩
      cases q with | mk sp rn off =>
      dsimp only at c c0 ⊢
      simp only [Params.outputDataCell, outputCell, Addr.mk.injEq]
      exact ⟨c.1, c.2, by omega⟩
    · rw [if_neg c0]
      by_cases c1 : p.recvOffset d (rankOf 1 srcLr) * p.H ≤ q.offset ∧
          q.offset < p.recvOffset d (rankOf 1 srcLr) * p.H + p.count (rankOf 1 srcLr) d * p.H
      · exfalso; apply hq
        refine ⟨1, q.offset - p.recvOffset d (rankOf 1 srcLr) * p.H, by omega, ?_⟩
        cases q with | mk sp rn off =>
        dsimp only at c c1 ⊢
        simp only [Params.outputDataCell, outputCell, Addr.mk.injEq]
        exact ⟨c.1, c.2, by omega⟩
      · rw [if_neg c1]
  · rw [if_neg c]

theorem localCopySeg_footprintSound (stage : Nat) (p : Params) (d : Fin 4) (srcLr : Fin 2) :
    (localCopySeg stage p d srcLr).FootprintSound where
  frame σ σ' hrun q hq := by cases hrun; exact localCopyState_frame stage p d srcLr σ hq
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    rw [localCopyState, copyCtaOf_eq_cta]
    apply sameLocal_setView_other σ d srcLr.val _ a
    intro heq; apply hna
    change a.within (copyCtaOf d srcLr)
    rw [heq, copyCtaOf_eq_cta]; simp [Agent.within, Agent.cta?]
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩; cases hrun
    refine ⟨localCopyState stage p d srcLr σ₂, rfl, ?_, ?_⟩
    · intro q hq
      rcases hq with ⟨sn, k, hk, rfl⟩
      rw [localCopyState_output stage p d sn srcLr σ₁ hk,
          localCopyState_output stage p d sn srcLr σ₂ hk]
      exact hag _ ⟨sn, Or.inr (Or.inr ⟨k, hk, rfl⟩)⟩
    · change DistState.SameLocal (copyCtaOf d srcLr) _ _ at hloc ⊢
      simp only [localCopyState, copyCtaOf_eq_cta] at hloc ⊢
      exact sameLocal_setView_pair σ₁ σ₂ d srcLr.val _ _ hloc

/-- Read-only metadata segment before `pushCta r` issues Hop-1 `dataPut` (L215–217). -/
def readMetaForPushSeg (r d : Fin 4) : Segment :=
  readOnlySeg (pushCta r) { inSplitsCell r d, inOffCell r d, perNodeOffCell r d }

/-! ## 4. Transfers, `FwdFlags`, `K`-launch plans, and `fwdLaunch` -/

/-- Signalling NBI put of `in_splits[d]` from `metaCta s` to `d`'s `recv_splits` (L185). -/
def splitPut (stage : Nat) (s d : Fin 4) : Transfer :=
  ⟨[inSplitsCell s d], [recvSplitsCell stage d s], true,
   some ⟨.word (metaSigCell d s 0), .add, 1, .shmem .release⟩⟩

/-- Signalling NBI put of `per_node_offsets[d]` from `metaCta s` to `d`'s `recv_offsets` (L194). -/
def offsetPut (stage : Nat) (s d : Fin 4) : Transfer :=
  ⟨[perNodeOffCell s d], [recvOffsetsCell stage d s], true,
   some ⟨.word (metaSigCell d s 1), .add, 1, .shmem .release⟩⟩

/-- Hop-1 unsignalled NBI put from `pushCta s` to `relayOf s (nodeOf d)`'s `transfer_buffer` (L215). -/
def dataPut (stage : Nat) (p : Params) (s d : Fin 4) : Transfer :=
  let ks := List.range (p.count s d * p.H)
  ⟨ks.map (p.sendDataCell s d), ks.map (p.relayDataCell stage s d), true,
   some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩

/-- Hop-2 forwarding NBI put from relay `metaCta (relayOf s (nodeOf d))`'s `transfer_buffer`
into destination `d`'s **own** symmetric `fwd_buffer` (C9/C11, LIT-c06 shape, strictly `.ownRank`!). -/
def fwdPut (stage : Nat) (p : Params) (s d : Fin 4) : Transfer :=
  let ks := List.range (p.count s d * p.H)
  ⟨ks.map (p.relayDataCell stage s d), ks.map (p.recvDataCell stage s d), true,
   some ⟨.delivered (metaCta (relayOf s (nodeOf d))), .add, 1, .shmem .release⟩⟩

/-- Parameter toggles for the forwarding protocol and its negative controls. A flag can switch
more than one step; each field says which. -/
structure FwdFlags where
  /-- C2 (L222–226): `pushCta` `quiet` before Hop-1 `relaySigCell` `signal_op`. `false` also turns
  `pushCta`'s C7 closing `quiet` (`localCopy1C7Quiet`) into a plain fence. -/
  withHop1Quiet : Bool := true
  /-- Hop-2: `metaCta` `quiet` before `fwdSigCell` `signal_op`. `false` also turns `metaCta`'s C7
  closing `quiet` (`localCopy0C7Quiet`) into a plain fence. -/
  withHop2Quiet : Bool := true
  /-- C3 (L236–237): `.shmem .acquire` waits (`false` = plain CUDA `.atomic .sys .acquire`). It
  switches every signal wait: C3, C4, C12 and C14. -/
  shmemWaits : Bool := true
  /-- C8 (L139): `signal_op SET 0` (`.shmem`) zeroing on own signal words at launch start. -/
  withC8Zero : Bool := true
  /-- L142: opening all-PE NVSHMEM barrier after L139 C8 signal zeroing. -/
  withOpenPeBar : Bool := true
  deriving DecidableEq

/-- All repairs enabled (the forwarding protocol). -/
def FwdFlags.repaired : FwdFlags := {}

def waitMode (shmemWaits : Bool) : Mode :=
  if shmemWaits then .shmem .acquire else .atomic .sys .acquire

def peCloseThresh (withOpenPeBar : Bool) (l : Nat) : Nat :=
  if withOpenPeBar then (2 * l + 2) * 4 else (l + 1) * 4

/-- One linear step of a CTA's program: a sequential segment followed by one emitted event. -/
structure PlanStep where
  seg : Segment
  emit : Emission

def mkStep (a : Agent) (ev : Event) : PlanStep :=
  ⟨idleSeg a, ⟨a, ev, .noValue⟩⟩

/-- Logical classification of the 61 per-launch steps of `metaCta r` (23 flat constructors;
includes L272/L313 `intraBarBump`/`intraBarWait` present per `#1451` and unused for payload). -/
inductive MetaStepKind where
  | c8Zero (idx : Fin 12)
  | peOpenBump
  | peOpenWait
  | buildMetaGr1Bump
  | gr1Wait
  | metaPut (d : Fin 4) (k : Fin 2)
  | metaWait (src : Fin 4) (k : Fin 2)
  | computeOutRelayWait0
  | relayWait1
  | fwdPut (sn dLr : Fin 2)
  | fwdQuiet (dLr : Fin 2)
  | fwdSig (dLr : Fin 2)
  | intraBarBump
  | intraBarWait
  | gr2Bump
  | gr2Wait
  | fwdWait (srcLr : Fin 2)
  | c14MetaWait (src : Fin 4) (k : Fin 2)
  | localCopy0C7Quiet
  | gr3Bump
  | gr3Wait
  | peCloseBump
  | peCloseWait
  deriving DecidableEq

/-- Logical classification of the 27 per-launch steps of `pushCta r` (13 flat constructors;
includes C12/C14 per-CTA `fwdWait` and `c14MetaWait` after L273 GR2). -/
inductive PushStepKind where
  | gr1Bump
  | gr1Wait
  | dataPut (tn dLr : Fin 2)
  | fence (tn : Fin 2)
  | hop1Quiet (tn : Fin 2)
  | relaySig (tn : Fin 2)
  | gr2Bump
  | gr2Wait
  | fwdWait (srcLr : Fin 2)
  | c14MetaWait (src : Fin 4) (k : Fin 2)
  | localCopy1C7Quiet
  | gr3Bump
  | gr3Wait
  deriving DecidableEq

/-- Map step index `s : Fin 61` to its `MetaStepKind`. -/
def metaStepKind (s : Fin 61) : MetaStepKind :=
  if h12 : s.val < 12 then .c8Zero ⟨s.val, h12⟩
  else if h24 : 16 ≤ s.val ∧ s.val < 24 then
    .metaPut ⟨(s.val - 16) / 2, by omega⟩ ⟨(s.val - 16) % 2, by omega⟩
  else if h32 : 24 ≤ s.val ∧ s.val < 32 then
    .metaWait ⟨(s.val - 24) / 2, by omega⟩ ⟨(s.val - 24) % 2, by omega⟩
  else if h56 : 48 ≤ s.val ∧ s.val < 56 then
    .c14MetaWait ⟨(s.val - 48) / 2, by omega⟩ ⟨(s.val - 48) % 2, by omega⟩
  else match s.val with
  | 12 => .peOpenBump
  | 13 => .peOpenWait
  | 14 => .buildMetaGr1Bump
  | 15 => .gr1Wait
  | 32 => .computeOutRelayWait0
  | 33 => .relayWait1
  | 34 => .fwdPut 0 0
  | 35 => .fwdPut 1 0
  | 36 => .fwdQuiet 0
  | 37 => .fwdSig 0
  | 38 => .fwdPut 0 1
  | 39 => .fwdPut 1 1
  | 40 => .fwdQuiet 1
  | 41 => .fwdSig 1
  | 42 => .intraBarBump
  | 43 => .intraBarWait
  | 44 => .gr2Bump
  | 45 => .gr2Wait
  | 46 => .fwdWait 0
  | 47 => .fwdWait 1
  | 56 => .localCopy0C7Quiet
  | 57 => .gr3Bump
  | 58 => .gr3Wait
  | 59 => .peCloseBump
  | _  => .peCloseWait

/-- Map step index `s : Fin 27` to its `PushStepKind`. -/
def pushStepKind (s : Fin 27) : PushStepKind :=
  if h24 : 16 ≤ s.val ∧ s.val < 24 then
    .c14MetaWait ⟨(s.val - 16) / 2, by omega⟩ ⟨(s.val - 16) % 2, by omega⟩
  else match s.val with
  | 0 => .gr1Bump
  | 1 => .gr1Wait
  | 2 => .dataPut 0 0
  | 3 => .dataPut 0 1
  | 4 => .fence 0
  | 5 => .hop1Quiet 0
  | 6 => .relaySig 0
  | 7 => .dataPut 1 0
  | 8 => .dataPut 1 1
  | 9 => .fence 1
  | 10 => .hop1Quiet 1
  | 11 => .relaySig 1
  | 12 => .gr2Bump
  | 13 => .gr2Wait
  | 14 => .fwdWait 0
  | 15 => .fwdWait 1
  | 24 => .localCopy1C7Quiet
  | 25 => .gr3Bump
  | _  => .gr3Wait

/-- Exact step index of each `MetaStepKind`. -/
def MetaStepKind.stepVal : MetaStepKind → Nat
  | .c8Zero idx => idx.val
  | .peOpenBump => 12
  | .peOpenWait => 13
  | .buildMetaGr1Bump => 14
  | .gr1Wait => 15
  | .metaPut d k => 16 + 2 * d.val + k.val
  | .metaWait src k => 24 + 2 * src.val + k.val
  | .computeOutRelayWait0 => 32
  | .relayWait1 => 33
  | .fwdPut sn dLr => (if dLr = 0 then 34 else 38) + sn.val
  | .fwdQuiet dLr => if dLr = 0 then 36 else 40
  | .fwdSig dLr => if dLr = 0 then 37 else 41
  | .intraBarBump => 42
  | .intraBarWait => 43
  | .gr2Bump => 44
  | .gr2Wait => 45
  | .fwdWait srcLr => 46 + srcLr.val
  | .c14MetaWait src k => 48 + 2 * src.val + k.val
  | .localCopy0C7Quiet => 56
  | .gr3Bump => 57
  | .gr3Wait => 58
  | .peCloseBump => 59
  | .peCloseWait => 60

/-- Exact step index of each `PushStepKind`. -/
def PushStepKind.stepVal : PushStepKind → Nat
  | .gr1Bump => 0
  | .gr1Wait => 1
  | .dataPut tn dLr => (if tn = 0 then 2 else 7) + dLr.val
  | .fence tn => if tn = 0 then 4 else 9
  | .hop1Quiet tn => if tn = 0 then 5 else 10
  | .relaySig tn => if tn = 0 then 6 else 11
  | .gr2Bump => 12
  | .gr2Wait => 13
  | .fwdWait srcLr => 14 + srcLr.val
  | .c14MetaWait src k => 16 + 2 * src.val + k.val
  | .localCopy1C7Quiet => 24
  | .gr3Bump => 25
  | .gr3Wait => 26

theorem metaStepKind_stepVal (s : Fin 61) : (metaStepKind s).stepVal = s.val := by
  have hs := s.isLt
  unfold metaStepKind
  split_ifs with h12 h24 h32 h56
  · rfl
  · simp [MetaStepKind.stepVal]; omega
  · simp [MetaStepKind.stepVal]; omega
  · simp [MetaStepKind.stepVal]; omega
  · rcases s with ⟨v, hv⟩
    dsimp only at h12 h24 h32 h56 ⊢
    interval_cases v <;> first | rfl | omega

theorem pushStepKind_stepVal (s : Fin 27) : (pushStepKind s).stepVal = s.val := by
  have hs := s.isLt
  unfold pushStepKind
  split_ifs with h24
  · simp [PushStepKind.stepVal]; omega
  · rcases s with ⟨v, hv⟩
    dsimp only at h24 ⊢
    interval_cases v <;> first | rfl | omega

/-- Parameterized single-launch step for `metaCta r` under arbitrary `flags : FwdFlags`
(replaces disabled C8/L142/Hop-2-quiet steps with no-op `.fence .plain` so step indices stay
uniform across all negative controls, while keeping `RosterDiscipline` valid!). -/
noncomputable def metaFlagStep (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 61) : PlanStep :=
  let a := metaCta r
  let wm := waitMode flags.shmemWaits
  match metaStepKind s with
  | .c8Zero idx =>
    if flags.withC8Zero then
      mkStep a (.bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩)
    else mkStep a (.fence .plain)
  | .peOpenBump =>
    if flags.withOpenPeBar then mkStep a (.bump ⟨peBar, .add, 1, .shmem .release⟩)
    else mkStep a (.fence .plain)
  | .peOpenWait =>
    if flags.withOpenPeBar then mkStep a (.wait peBar .ge ((2 * l + 1) * 4) (.shmem .acquire))
    else mkStep a (.fence .plain)
  | .buildMetaGr1Bump =>
    ⟨buildMetaSeg r, ⟨a, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩
  | .gr1Wait =>
    mkStep a (.wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire))
  | .metaPut d k =>
    if k = 0 then mkStep a (.initiate (splitPut l r d))
    else mkStep a (.initiate (offsetPut l r d))
  | .metaWait src k =>
    mkStep a (.wait (.word (metaSigCell r src k)) .ge 1 wm)
  | .computeOutRelayWait0 =>
    ⟨computeOutMetaSeg l r, ⟨a, .wait (.word (relaySigCell r 0)) .ge 1 wm, .noValue⟩⟩
  | .relayWait1 =>
    mkStep a (.wait (.word (relaySigCell r 1)) .ge 1 wm)
  | .fwdPut sn dLr =>
    mkStep a (.initiate (fwdPut l p (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)))
  | .fwdQuiet dLr =>
    if flags.withHop2Quiet then
      mkStep a (.wait (.delivered a) .ge (4 * l + (if dLr = 0 then 2 else 4)) (.shmem .acquire))
    else mkStep a (.fence .plain)
  | .fwdSig dLr =>
    mkStep a (.bump ⟨.word (fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r)), .add, 1, .shmem .release⟩)
  | .intraBarBump =>
    mkStep a (.bump ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩)
  | .intraBarWait =>
    mkStep a (.wait (intraBar (nodeOf r)) .ge ((l + 1) * 2) (.atomic .sys .acquire))
  | .gr2Bump =>
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr2Wait =>
    mkStep a (.wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire))
  | .fwdWait srcLr =>
    mkStep a (.wait (.word (fwdSigCell r srcLr)) .ge 1 wm)
  | .c14MetaWait src k =>
    mkStep a (.wait (.word (metaSigCell r src k)) .ge 1 wm)
  | .localCopy0C7Quiet =>
    ⟨localCopySeg l p r 0,
      ⟨a, if flags.withHop2Quiet then .wait (.delivered a) .ge (4 * l + 4) (.shmem .acquire)
          else .fence .plain, .noValue⟩⟩
  | .gr3Bump =>
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr3Wait =>
    mkStep a (.wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire))
  | .peCloseBump =>
    mkStep a (.bump ⟨peBar, .add, 1, .shmem .release⟩)
  | .peCloseWait =>
    mkStep a (.wait peBar .ge (peCloseThresh flags.withOpenPeBar l) (.shmem .acquire))

/-- Parameterized single-launch step for `pushCta r` under arbitrary `flags : FwdFlags`
(includes C12 own-rank `fwdWait` at steps `14..15` after L273 GR2). -/
noncomputable def pushFlagStep (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 27) : PlanStep :=
  let a := pushCta r
  let wm := waitMode flags.shmemWaits
  match pushStepKind s with
  | .gr1Bump =>
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr1Wait =>
    mkStep a (.wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire))
  | .dataPut tn dLr =>
    ⟨readMetaForPushSeg r (rankOf tn dLr), ⟨a, .initiate (dataPut l p r (rankOf tn dLr)), .noValue⟩⟩
  | .fence _ =>
    mkStep a (.fence (.shmem .release))
  | .hop1Quiet tn =>
    if flags.withHop1Quiet then
      mkStep a (.wait (.delivered a) .ge (4 * l + (if tn = 0 then 2 else 4)) (.shmem .acquire))
    else mkStep a (.fence .plain)
  | .relaySig tn =>
    mkStep a (.bump ⟨.word (relaySigCell (relayOf r tn) (nodeOf r)), .add, 1, .shmem .release⟩)
  | .gr2Bump =>
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr2Wait =>
    mkStep a (.wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire))
  | .fwdWait srcLr =>
    mkStep a (.wait (.word (fwdSigCell r srcLr)) .ge 1 wm)
  | .c14MetaWait src k =>
    mkStep a (.wait (.word (metaSigCell r src k)) .ge 1 wm)
  | .localCopy1C7Quiet =>
    ⟨localCopySeg l p r 1,
      ⟨a, if flags.withHop1Quiet then .wait (.delivered a) .ge (4 * l + 4) (.shmem .acquire)
          else .fence .plain, .noValue⟩⟩
  | .gr3Bump =>
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr3Wait =>
    mkStep a (.wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire))

/-- Repaired single-launch step for `metaCta r`. -/
noncomputable abbrev metaRepStep (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61) : PlanStep :=
  metaFlagStep .repaired p r l s

/-- Repaired single-launch step for `pushCta r`. -/
noncomputable abbrev pushRepStep (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) : PlanStep :=
  pushFlagStep .repaired p r l s

theorem metaFlagStep_repaired (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61) :
    metaFlagStep .repaired p r l s = metaRepStep p r l s := rfl

theorem pushFlagStep_repaired (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    pushFlagStep .repaired p r l s = pushRepStep p r l s := rfl

/-- Decode an agent into its role (`metaCta r` or `pushCta r`). -/
def agentRole : Agent → Option (Bool × Fin 4)
  | .cta ⟨r, [0]⟩ => if h : r < 4 then some (true, ⟨r, h⟩) else none
  | .cta ⟨r, [1]⟩ => if h : r < 4 then some (false, ⟨r, h⟩) else none
  | _ => none

@[simp] theorem agentRole_metaCta (r : Fin 4) : agentRole (metaCta r) = some (true, r) := by
  simp [agentRole, metaCta, r.isLt]

@[simp] theorem agentRole_pushCta (r : Fin 4) : agentRole (pushCta r) = some (false, r) := by
  simp [agentRole, pushCta, r.isLt]

theorem agentRole_eq_some_iff {a : Agent} {isMeta : Bool} {r : Fin 4} :
    agentRole a = some (isMeta, r) ↔ a = (if isMeta then metaCta r else pushCta r) := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [agentRole] at h
      | cons p0 rest =>
        cases rest with
        | nil =>
          cases p0 with
          | zero =>
            simp only [agentRole] at h
            split_ifs at h with hr
            · simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, rfl⟩ := h; rfl
          | succ p1 =>
            cases p1 with
            | zero =>
              simp only [agentRole] at h
              split_ifs at h with hr
              · simp only [Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨rfl, rfl⟩ := h; rfl
            | succ _ => simp [agentRole] at h
        | cons _ _ => simp [agentRole] at h
    | rank _ | group _ _ | thread _ _ _ => simp [agentRole] at h
  · rintro rfl; cases isMeta <;> simp

/-- Complete `K`-launch plan of `metaCta r` (`K * 61` steps). -/
noncomputable def metaPlan (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) : List PlanStep :=
  (List.range (K * 61)).map fun k =>
    metaFlagStep flags p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩

/-- Complete `K`-launch plan of `pushCta r` (`K * 27` steps). -/
noncomputable def pushPlan (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) : List PlanStep :=
  (List.range (K * 27)).map fun k =>
    pushFlagStep flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩

@[simp] theorem metaPlan_length (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    (metaPlan K flags p r).length = K * 61 := by simp [metaPlan]

@[simp] theorem pushPlan_length (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    (pushPlan K flags p r).length = K * 27 := by simp [pushPlan]

theorem metaPlan_getElem? (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (metaPlan K flags p r)[k]? =
      if k < K * 61 then some (metaFlagStep flags p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩)
      else none := by
  by_cases hk : k < K * 61 <;> simp [metaPlan, hk]

theorem pushPlan_getElem? (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (pushPlan K flags p r)[k]? =
      if k < K * 27 then some (pushFlagStep flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩)
      else none := by
  by_cases hk : k < K * 27 <;> simp [pushPlan, hk]

/-- Program step list for agent `a`. Inactive agents have empty plans. -/
noncomputable def planOf (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) : List PlanStep :=
  match agentRole a with
  | some (true, r) => metaPlan K flags p r
  | some (false, r) => pushPlan K flags p r
  | none => []

/-! ## 5. Initial-state precondition (dirty signals allowed!), P8 agreement, and S7 output views -/

/-- Valid initial state before D3 runs: **only** `in_splits` is initialized with `p.count`.
**All signal pad words (`meta_signal`, `relay_signal`, `fwd_signal`) and all staging/output buffers
may hold arbitrary dirty initial values** — L139 C8 `signal_op SET 0` + L142 `peBar` cleans them
before any launch uses them! -/
def ValidInit (p : Params) (init : DistState) : Prop :=
  ∀ s d : Fin 4, init.cell (inSplitsCell s d) = .of .nat (p.count s d)

/-- **P8 (`CountsAgree`)**: for stage `stage`, every receiver's `recv_splits` and `out_splits`
agree with every sender's transmitted split counts. -/
def CountsAgree (stage : Nat) (p : Params) (m : DistState) : Prop :=
  ∀ d s : Fin 4,
    m.cell (recvSplitsCell stage d s) = .of .nat (p.count s d) ∧
    m.cell (outSplitsCell d s) = .of .nat (p.count s d)

/-- **P8 (`OffsetsAgree`)**: for stage `stage`, every receiver's `recv_offsets` agree with every
sender's `per_node_offsets`, and its computed `out_offsets` equal the exclusive prefix sum
`p.recvOffset`. -/
def OffsetsAgree (stage : Nat) (p : Params) (m : DistState) : Prop :=
  ∀ d s : Fin 4,
    m.cell (recvOffsetsCell stage d s) = .of .nat (p.perNodeOffset s d) ∧
    m.cell (outOffCell d s) = .of .nat (p.recvOffset d s)

/-- Decode a `MemCell` as a real scalar for S7 `RankTensor` (`AllToAllV` works over `ℝ`). -/
noncomputable def cellReal (c : MemCell) : ℝ :=
  (c.readAs .bf16).join.getD 0

/-- S7 `RankTensor 4 (Nat × Fin p.H)` view of sender `input` buffers. -/
noncomputable def inputTensor (p : Params) (m : DistState) : RankTensor 4 (Nat × Fin p.H) :=
  fun s ij => cellReal (m.cell (inputCell s (ij.1 * p.H + ij.2.val)))

/-- S7 `RankTensor 4 (Nat × Fin p.H)` view of destination `output` buffers. -/
noncomputable def outputTensor (p : Params) (m : DistState) : RankTensor 4 (Nat × Fin p.H) :=
  fun d ij => cellReal (m.cell (outputCell d (ij.1 * p.H + ij.2.val)))

/-- Cells written during a `K`-launch D3 forwarding run (used for exterior memory framing). -/
def WrittenCell (K : Nat) (p : Params) (q : Addr) : Prop :=
  (∃ r d : Fin 4, q = perNodeOffCell r d ∨ q = inOffCell r d ∨
    q = outSplitsCell r d ∨ q = outOffCell r d) ∨
  (∃ l < K, ∃ d s : Fin 4, q = recvSplitsCell l d s ∨ q = recvOffsetsCell l d s) ∨
  (∃ r : Fin 4, ∃ idx : Fin 12, q = sigCellOf r idx) ∨
  (∃ l < K, ∃ s d : Fin 4, ∃ k < p.count s d * p.H,
    q = p.relayDataCell l s d k ∨ q = p.recvDataCell l s d k) ∨
  (∃ s d : Fin 4, ∃ k < p.count s d * p.H, q = p.outputDataCell s d k)

/-- Exact physical postcondition on completed `K`-launch runs (`0 < K`):
- P8 `CountsAgree l` and `OffsetsAgree l` for **every** launch `l < K`;
- exact Hop-1 and Hop-2 physical `MemCell` delivery for every launch `l < K`;
- exact local `output` physical `MemCell` delivery and signed S7 `AllToAllV p.compactLayout`;
- reused signal pad cleanly finishes at `.of .nat 1` on every signal word (ready for next launch's L139 C8 zeroing);
- exterior memory framing (`¬ WrittenCell K p q`). -/
def Postcondition (K : Nat) (p : Params) (init : DistState) (final : Config Nat) : Prop :=
  (∀ l < K, CountsAgree l p final.mem ∧ OffsetsAgree l p final.mem) ∧
  (∀ l < K, ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
    final.mem.cell (p.relayDataCell l s d k) = init.cell (p.sendDataCell s d k) ∧
    final.mem.cell (p.recvDataCell l s d k) = init.cell (p.sendDataCell s d k)) ∧
  (∀ s d : Fin 4, ∀ k < p.count s d * p.H,
    final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)) ∧
  AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) ∧
  (∀ r : Fin 4, ∀ idx : Fin 12, final.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
  (∀ q, ¬ WrittenCell K p q → final.mem.cell q = init.cell q)

/-! ## 6. Parameterized round infrastructure (`w : Bool`, `dropRelay : Bool`) & unconditional 7-field `SoundLaunch` -/

/-- Emissions issued by program `a` in `h`, in order. -/
def progEmits (h : History) (a : Agent) : List Emission :=
  h.filterMap fun
    | .issued b x => if b = a then some x else none
    | _ => none

@[simp] theorem progEmits_nil (a : Agent) : progEmits [] a = [] := rfl
theorem progEmits_append (h₁ h₂ : History) (a : Agent) :
    progEmits (h₁ ++ h₂) a = progEmits h₁ a ++ progEmits h₂ a := by
  simp [progEmits, List.filterMap_append]

namespace Core

/-- Number of `metaCta` steps per launch round: `61` when `w = true` (`fwdLaunch`, with L272/L313
`intraBar`), `59` when `w = false` (`fwdNoIntraBarLaunch`, with `intraBar` erased). -/
def metaSteps (w : Bool) : Nat := if w then 61 else 59

/-- Step-index offset for `MetaStepKind`s after `intraBar` (`2` when `w = true`, `0` when `w = false`). -/
def intraShift (w : Bool) : Nat := if w then 2 else 0

@[simp] theorem metaSteps_true : metaSteps true = 61 := rfl
@[simp] theorem metaSteps_false : metaSteps false = 59 := rfl
@[simp] theorem intraShift_true : intraShift true = 2 := rfl
@[simp] theorem intraShift_false : intraShift false = 0 := rfl

theorem metaSteps_pos (w : Bool) : 0 < metaSteps w := by cases w <;> decide
theorem metaSteps_eq (w : Bool) : metaSteps w = 59 + intraShift w := by cases w <;> rfl

/-- Embed a round step index `Fin (metaSteps w)` into `Fin 61`: identity for `w = true`,
skipping `42` (`intraBarBump`) and `43` (`intraBarWait`) for `w = false`. -/
def metaEmbed : (w : Bool) → Fin (metaSteps w) → Fin 61
  | true, s => s
  | false, s => if h : s.val < 42 then ⟨s.val, by omega⟩ else ⟨s.val + 2, by have hlt : s.val < 59 := s.isLt; omega⟩

/-- Logical step kind at round index `s : Fin (metaSteps w)`. -/
def metaStepKindAt (w : Bool) (s : Fin (metaSteps w)) : MetaStepKind :=
  metaStepKind (metaEmbed w s)

/-- Exact step index of each `MetaStepKind` in a round of length `metaSteps w`. -/
def stepValAt (w : Bool) : MetaStepKind → Nat
  | .c8Zero idx => idx.val
  | .peOpenBump => 12
  | .peOpenWait => 13
  | .buildMetaGr1Bump => 14
  | .gr1Wait => 15
  | .metaPut d k => 16 + 2 * d.val + k.val
  | .metaWait src k => 24 + 2 * src.val + k.val
  | .computeOutRelayWait0 => 32
  | .relayWait1 => 33
  | .fwdPut sn dLr => (if dLr = 0 then 34 else 38) + sn.val
  | .fwdQuiet dLr => if dLr = 0 then 36 else 40
  | .fwdSig dLr => if dLr = 0 then 37 else 41
  | .intraBarBump => 42
  | .intraBarWait => 43
  | .gr2Bump => 42 + intraShift w
  | .gr2Wait => 43 + intraShift w
  | .fwdWait srcLr => 44 + intraShift w + srcLr.val
  | .c14MetaWait src k => 46 + intraShift w + 2 * src.val + k.val
  | .localCopy0C7Quiet => 54 + intraShift w
  | .gr3Bump => 55 + intraShift w
  | .gr3Wait => 56 + intraShift w
  | .peCloseBump => 57 + intraShift w
  | .peCloseWait => 58 + intraShift w

theorem metaStepKindAt_stepValAt (w : Bool) (s : Fin (metaSteps w)) :
    stepValAt w (metaStepKindAt w s) = s.val := by
  cases w
  · fin_cases s <;> decide
  · simpa [metaStepKindAt, metaEmbed, stepValAt, intraShift] using metaStepKind_stepVal s

theorem metaStepKindAt_ne_intraBar_of_false (s : Fin (metaSteps false)) :
    metaStepKindAt false s ≠ .intraBarBump ∧ metaStepKindAt false s ≠ .intraBarWait := by
  fin_cases s <;> decide

theorem metaStepKindAt_eq_intraBarBump_imp {w : Bool} {s : Fin (metaSteps w)}
    (h : metaStepKindAt w s = .intraBarBump) : w = true := by
  cases w
  · exact absurd h (metaStepKindAt_ne_intraBar_of_false s).1
  · rfl

theorem metaStepKindAt_eq_intraBarWait_imp {w : Bool} {s : Fin (metaSteps w)}
    (h : metaStepKindAt w s = .intraBarWait) : w = true := by
  cases w
  · exact absurd h (metaStepKindAt_ne_intraBar_of_false s).2
  · rfl

/-- Parameterized barrier roster: `fwdRoster` when `w = true`, without `intraBar` when `w = false`. -/
def fwdRosterAt : Bool → Counter → Option (List Agent)
  | true => fwdRoster
  | false => fun
    | .rendezvous 1 => some peRoster
    | .rendezvous 4 => some (gridRoster 0)
    | .rendezvous 8 => some (gridRoster 1)
    | .rendezvous 12 => some (gridRoster 2)
    | .rendezvous 16 => some (gridRoster 3)
    | _ => none

theorem fwdRosterAt_peBar (w : Bool) : fwdRosterAt w peBar = some peRoster := by
  cases w <;> rfl
theorem fwdRosterAt_intraBar_true (n : Fin 2) : fwdRosterAt true (intraBar n) = some (intraRoster n) :=
  fwdRoster_intraBar n
theorem fwdRosterAt_intraBar_false (n : Fin 2) : fwdRosterAt false (intraBar n) = none := by
  fin_cases n <;> rfl
theorem fwdRosterAt_gridBar (w : Bool) (r : Fin 4) : fwdRosterAt w (gridBar r) = some (gridRoster r) := by
  cases w <;> (fin_cases r <;> rfl)

/-- Parameterized single-launch step for `metaCta r` covering `fwdLaunch` (`w = true, dropRelay = false`),
`fwdNoIntraBarLaunch` (`w = false, dropRelay = false`), and `fwdNoIntraBarDropRelayWaitLaunch`
(`w = false, dropRelay = true`). -/
noncomputable def metaStepAt (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4)
    (l : Nat) (s : Fin (metaSteps w)) : PlanStep :=
  if dropRelay then
    match metaStepKindAt w s with
    | .computeOutRelayWait0 => ⟨computeOutMetaSeg l r, ⟨metaCta r, .fence .plain, .noValue⟩⟩
    | .relayWait1 => mkStep (metaCta r) (.fence .plain)
    | _ => metaFlagStep flags p r l (metaEmbed w s)
  else
    metaFlagStep flags p r l (metaEmbed w s)

/-- Repaired single-launch step for `metaCta r` at `w` (`dropRelay = false`). -/
noncomputable abbrev metaRepStepAt (w : Bool) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin (metaSteps w)) : PlanStep :=
  metaStepAt w false .repaired p r l s

theorem metaStepAt_false_eq (w : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4)
    (l : Nat) (s : Fin (metaSteps w)) :
    metaStepAt w false flags p r l s = metaFlagStep flags p r l (metaEmbed w s) := rfl

/-- Complete `K`-launch plan of `metaCta r` parameterized by `(w, dropRelay)`. -/
noncomputable def metaPlanAt (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (r : Fin 4) : List PlanStep :=
  (List.range (K * metaSteps w)).map fun k =>
    metaStepAt w dropRelay flags p r (k / metaSteps w) ⟨k % metaSteps w, Nat.mod_lt _ (metaSteps_pos w)⟩

@[simp] theorem metaPlanAt_length (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (r : Fin 4) :
    (metaPlanAt w dropRelay K flags p r).length = K * metaSteps w := by
  simp [metaPlanAt]

theorem metaPlanAt_getElem? (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (r : Fin 4) (k : Nat) :
    (metaPlanAt w dropRelay K flags p r)[k]? =
      if k < K * metaSteps w then
        some (metaStepAt w dropRelay flags p r (k / metaSteps w) ⟨k % metaSteps w, Nat.mod_lt _ (metaSteps_pos w)⟩)
      else none := by
  unfold metaPlanAt
  by_cases hk : k < K * metaSteps w
  · simp [hk]
  · simp [hk]

/-- Program step list for agent `a` parameterized by `(w, dropRelay)`. -/
noncomputable def planOfAt (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (a : Agent) : List PlanStep :=
  match agentRole a with
  | some (true, r) => metaPlanAt w dropRelay K flags p r
  | some (false, r) => pushPlan K flags p r
  | none => []

theorem metaPlanAt_true_false_eq (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    metaPlanAt true false K flags p r = metaPlan K flags p r := rfl

theorem planOfAt_true_false_eq (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) :
    planOfAt true false K flags p a = planOf K flags p a := rfl

/-- Specification predicate tying an externally constructed `Launch Nat` (defined at its allowlisted
site in `ForwardingModel.lean` or `ForwardingNoIntraBar.lean`) to the parameterized forwarding plan. -/
structure IsFwdLaunch (w dropRelay : Bool) (K : Nat) (flags : FwdFlags)
    (reach : ShmemReach) (p : Params) (cw : CellWrites) (L : Launch Nat) : Prop where
  program_eq : L.program = fun a =>
    { segment := fun pc => match (planOfAt w dropRelay K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (planOfAt w dropRelay K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start_eq : L.start = fun a => if (agentRole a).isSome then some 0 else none
  symm_eq : L.symm = isSymm
  reach_eq : L.reach = reach
  gridRank_eq : L.gridRank = fun _ => 1
  abstractInitial_eq : L.abstractInitial = fun _ => 0
  roster_eq : L.roster = fwdRosterAt w
  cells_eq : L.cells = cw

theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem metaStepAt_props (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin (metaSteps w)) :
    (metaStepAt w dropRelay flags p r l s).seg.FootprintSound ∧
    (metaStepAt w dropRelay flags p r l s).seg.agent = metaCta r ∧
    (metaStepAt w dropRelay flags p r l s).emit.actor = metaCta r := by
  generalize hst : metaStepAt w dropRelay flags p r l s = st
  unfold metaStepAt at hst
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at hst
    unfold metaFlagStep at hst
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at hst <;> dsimp only at hst
    case buildMetaGr1Bump => subst hst; exact ⟨buildMetaSeg_footprintSound r, rfl, rfl⟩
    case computeOutRelayWait0 => subst hst; exact ⟨computeOutMetaSeg_footprintSound l r, rfl, rfl⟩
    case localCopy0C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 0, rfl, rfl⟩
    all_goals (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩
  · simp only [↓reduceIte] at hst
    unfold metaStepKindAt metaFlagStep at hst
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at hst <;> dsimp only at hst
    case buildMetaGr1Bump => subst hst; exact ⟨buildMetaSeg_footprintSound r, rfl, rfl⟩
    case computeOutRelayWait0 => subst hst; exact ⟨computeOutMetaSeg_footprintSound l r, rfl, rfl⟩
    case localCopy0C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 0, rfl, rfl⟩
    all_goals (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩

theorem pushFlagStep_props (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushFlagStep flags p r l s).seg.FootprintSound ∧
    (pushFlagStep flags p r l s).seg.agent = pushCta r ∧
    (pushFlagStep flags p r l s).emit.actor = pushCta r := by
  generalize hst : pushFlagStep flags p r l s = st
  unfold pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst <;> dsimp only at hst
  case dataPut tn dLr => subst hst; exact ⟨readOnlySeg_footprintSound _ _, rfl, rfl⟩
  case localCopy1C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 1, rfl, rfl⟩
  all_goals (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩

theorem planOfAt_step_props (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (a : Agent) {st : PlanStep} (hst : st ∈ planOfAt w dropRelay K flags p a) :
    st.seg.FootprintSound ∧ st.seg.agent = a ∧ st.emit.actor = a := by
  unfold planOfAt at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; simp at hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact pushFlagStep_props flags p r _ _
    · simp only [↓reduceIte] at ha; subst ha
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact metaStepAt_props w dropRelay flags p r _ _

theorem metaStepAt_noComplete (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4)
    (l : Nat) (s : Fin (metaSteps w)) (t : Transfer) :
    (metaStepAt w dropRelay flags p r l s).emit.event ≠ .complete t := by
  unfold metaStepAt
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte]
    unfold metaFlagStep; generalize metaStepKind (metaEmbed w s) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]
  · simp only [↓reduceIte]
    unfold metaStepKindAt metaFlagStep; generalize metaStepKind (metaEmbed w s) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]

theorem pushFlagStep_noComplete (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    (t : Transfer) : (pushFlagStep flags p r l s).emit.event ≠ .complete t := by
  unfold pushFlagStep; generalize pushStepKind s = kind
  cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]

theorem metaStepAt_transfer_noBar (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4)
    (l : Nat) (s : Fin (metaSteps w)) {t : Transfer}
    (ht : (metaStepAt w dropRelay flags p r l s).emit.event = .initiate t)
    {b : Bump} (hb : t.completion = some b) : ¬ b.counter.IsBarrier := by
  unfold metaStepAt at ht
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at ht
    unfold metaFlagStep at ht
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at ht <;> dsimp only at ht <;>
      (try split_ifs at ht) <;> simp [mkStep] at ht
    all_goals subst ht; simp [splitPut, offsetPut, fwdPut] at hb; subst hb; exact id
  · simp only [↓reduceIte] at ht
    unfold metaStepKindAt metaFlagStep at ht
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at ht <;> dsimp only at ht <;>
      (try split_ifs at ht) <;> simp [mkStep] at ht
    all_goals subst ht; simp [splitPut, offsetPut, fwdPut] at hb; subst hb; exact id

theorem pushFlagStep_transfer_noBar (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    {t : Transfer} (ht : (pushFlagStep flags p r l s).emit.event = .initiate t)
    {b : Bump} (hb : t.completion = some b) : ¬ b.counter.IsBarrier := by
  unfold pushFlagStep at ht
  cases hk : pushStepKind s <;> rw [hk] at ht <;> dsimp only at ht <;> (try split_ifs at ht) <;> simp [mkStep] at ht
  all_goals subst ht; simp [dataPut] at hb; subst hb; exact id

theorem planOfAt_transfer_not_barrier (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (a : Agent) {st : PlanStep} (hst : st ∈ planOfAt w dropRelay K flags p a) {t : Transfer}
    (ht : st.emit.event = .initiate t) {b : Bump} (hb : t.completion = some b) :
    ¬ b.counter.IsBarrier := by
  unfold planOfAt at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; simp at hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact pushFlagStep_transfer_noBar flags p r _ _ ht hb
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact metaStepAt_transfer_noBar w dropRelay flags p r _ _ ht hb

/-- Lightweight cursor/prefix invariant holding for EVERY `(w, dropRelay, K, flags)`. -/
def PlanPosInvAt (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (s : Config Nat) : Prop :=
  (∀ a, match s.pc a with
    | none =>
      (agentRole a = none ∧ progEmits s.history a = []) ∨
      ((agentRole a).isSome ∧ progEmits s.history a = (planOfAt w dropRelay K flags p a).map PlanStep.emit)
    | some (.ready k) =>
      (agentRole a).isSome ∧ k ≤ (planOfAt w dropRelay K flags p a).length ∧
      progEmits s.history a = ((planOfAt w dropRelay K flags p a).map PlanStep.emit).take k
    | some (.waiting h t cont) =>
      (agentRole a).isSome ∧ ∃ k st, (planOfAt w dropRelay K flags p a)[k]? = some st ∧
        h = st.emit ∧ t = [] ∧ cont = (fun _ => k + 1) ∧
        progEmits s.history a = ((planOfAt w dropRelay K flags p a).map PlanStep.emit).take k) ∧
  (∀ o ∈ s.history, ∀ a, o.program? = some a → (agentRole a).isSome ∧ o.owner = a) ∧
  (∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier)

/-- Closed-form `peBar` arrival count in the first `k` steps of `metaPlanAt w dropRelay K flags p r`. -/
def metaPeArrAt (w : Bool) (withOpen : Bool) (k : Nat) : Nat :=
  if withOpen then
    2 * (k / metaSteps w) + (if 12 < k % metaSteps w then 1 else 0) +
      (if 57 + intraShift w < k % metaSteps w then 1 else 0)
  else
    k / metaSteps w + (if 57 + intraShift w < k % metaSteps w then 1 else 0)

/-- Closed-form `intraBar (nodeOf r)` arrival count in the first `k` steps of `metaPlanAt w ...`.
When `w = false`, `intraBar` is never bumped so the count is identically `0`. -/
def metaIntraArrAt (w : Bool) (k : Nat) : Nat :=
  if w then k / 61 + (if 42 < k % 61 then 1 else 0) else 0

/-- Closed-form `gridBar r` arrival count in the first `k` steps of `metaPlanAt w ...`. -/
def metaGridArrAt (w : Bool) (k : Nat) : Nat :=
  3 * (k / metaSteps w) + (if 14 < k % metaSteps w then 1 else 0) +
    (if 42 + intraShift w < k % metaSteps w then 1 else 0) +
    (if 55 + intraShift w < k % metaSteps w then 1 else 0)

/-- Closed-form `gridBar r` arrival count in the first `k` steps of `pushPlan K flags p r`. -/
def pushGridArrCore (k : Nat) : Nat :=
  3 * (k / 27) + (if 0 < k % 27 then 1 else 0) +
    (if 12 < k % 27 then 1 else 0) + (if 25 < k % 27 then 1 else 0)

theorem metaStepAt_bar_bump (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin (metaSteps w)) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (metaStepAt w dropRelay flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    (c = peBar ∧ b = ⟨peBar, .add, 1, .shmem .release⟩ ∧
      ((flags.withOpenPeBar = true ∧ s.val = 12) ∨ s.val = 57 + intraShift w)) ∨
    (w = true ∧ c = intraBar (nodeOf r) ∧ b = ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩ ∧ s.val = 42) ∨
    (c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧
      (s.val = 14 ∨ s.val = 42 + intraShift w ∨ s.val = 55 + intraShift w)) := by
  have hval := metaStepKindAt_stepValAt w s
  unfold metaStepAt at hb
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at hb
    unfold metaStepKindAt at hval
    unfold metaFlagStep at hb
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at hb hval <;> dsimp only at hb <;>
      (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
    all_goals
      subst hb; subst hbc
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval;
         first | (left; exact ⟨by assumption, hval.symm⟩) | (right; exact hval.symm))
      | (right; left; have hw : w = true := metaStepKindAt_eq_intraBarBump_imp hk;
         refine ⟨hw, rfl, rfl, ?_⟩; simp [stepValAt] at hval; exact hval.symm)
      | (right; right; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval; omega)
  · simp only [↓reduceIte] at hb
    unfold metaStepKindAt at hb hval
    unfold metaFlagStep at hb
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at hb hval <;> dsimp only at hb <;>
      (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
    all_goals
      subst hb; subst hbc
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval;
         first | (left; exact ⟨by assumption, hval.symm⟩) | (right; exact hval.symm))
      | (right; left; have hw : w = true := metaStepKindAt_eq_intraBarBump_imp hk;
         refine ⟨hw, rfl, rfl, ?_⟩; simp [stepValAt] at hval; exact hval.symm)
      | (right; right; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval; omega)

theorem pushFlagStep_bar_bump (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 27) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (pushFlagStep flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧
      (s.val = 0 ∨ s.val = 12 ∨ s.val = 25) := by
  have hval := pushStepKind_stepVal s
  unfold pushFlagStep at hb
  cases hk : pushStepKind s <;> rw [hk] at hb hval <;> dsimp only at hb <;>
    (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
  all_goals
    subst hb; subst hbc
    first
    | (simp [Counter.IsBarrier] at hc; done)
    | (refine ⟨rfl, rfl, ?_⟩; simp [PushStepKind.stepVal] at hval; omega)

theorem metaStepAt_bar_wait (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin (metaSteps w)) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (metaStepAt w dropRelay flags p r l s).emit.event = .wait c cmp n m) :
    (c = peBar ∧ cmp = .ge ∧
      ((flags.withOpenPeBar = true ∧ s.val = 13 ∧ n = (2 * l + 1) * 4) ∨
       (s.val = 58 + intraShift w ∧ n = peCloseThresh flags.withOpenPeBar l))) ∨
    (w = true ∧ c = intraBar (nodeOf r) ∧ cmp = .ge ∧ s.val = 43 ∧ n = (l + 1) * 2) ∨
    (c = gridBar r ∧ cmp = .ge ∧
      ((s.val = 15 ∧ n = (3 * l + 1) * 2) ∨
       (s.val = 43 + intraShift w ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 56 + intraShift w ∧ n = (3 * l + 3) * 2))) := by
  have hval := metaStepKindAt_stepValAt w s
  unfold metaStepAt at hw
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at hw
    unfold metaStepKindAt at hval
    unfold metaFlagStep at hw
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at hw hval <;> dsimp only at hw <;>
      (try split_ifs at hw) <;> simp [mkStep] at hw
    all_goals
      rcases hw with ⟨rfl, rfl, rfl, rfl⟩
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval;
         first | (left; exact ⟨by assumption, hval.symm, rfl⟩) | (right; exact ⟨hval.symm, rfl⟩))
      | (right; left; have hwt : w = true := metaStepKindAt_eq_intraBarWait_imp hk;
         refine ⟨hwt, rfl, rfl, ?_, rfl⟩; simp [stepValAt] at hval; exact hval.symm)
      | (right; right; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval;
         first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))
  · simp only [↓reduceIte] at hw
    unfold metaStepKindAt at hw hval
    unfold metaFlagStep at hw
    cases hk : metaStepKind (metaEmbed w s) <;> rw [hk] at hw hval <;> dsimp only at hw <;>
      (try split_ifs at hw) <;> simp [mkStep] at hw
    all_goals
      rcases hw with ⟨rfl, rfl, rfl, rfl⟩
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval;
         first | (left; exact ⟨by assumption, hval.symm, rfl⟩) | (right; exact ⟨hval.symm, rfl⟩))
      | (right; left; have hwt : w = true := metaStepKindAt_eq_intraBarWait_imp hk;
         refine ⟨hwt, rfl, rfl, ?_, rfl⟩; simp [stepValAt] at hval; exact hval.symm)
      | (right; right; refine ⟨rfl, rfl, ?_⟩; simp [stepValAt] at hval;
         first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))

theorem pushFlagStep_bar_wait (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 27) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (pushFlagStep flags p r l s).emit.event = .wait c cmp n m) :
    c = gridBar r ∧ cmp = .ge ∧
      ((s.val = 1 ∧ n = (3 * l + 1) * 2) ∨
       (s.val = 13 ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 26 ∧ n = (3 * l + 3) * 2)) := by
  have hval := pushStepKind_stepVal s
  unfold pushFlagStep at hw
  cases hk : pushStepKind s <;> rw [hk] at hw hval <;> dsimp only at hw <;>
    (try split_ifs at hw) <;> simp [mkStep] at hw
  all_goals
    rcases hw with ⟨rfl, rfl, rfl, rfl⟩
    first
    | (simp [Counter.IsBarrier] at hc; done)
    | (refine ⟨rfl, rfl, ?_⟩; simp [PushStepKind.stepVal] at hval;
       first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))

theorem peBar_ne_gridBar (r : Fin 4) : peBar ≠ gridBar r := by
  fin_cases r <;> decide

theorem peBar_ne_intraBar (n : Fin 2) : peBar ≠ intraBar n := by
  fin_cases n <;> decide

theorem intraBar_ne_gridBar (n : Fin 2) (r : Fin 4) : intraBar n ≠ gridBar r := by
  fin_cases n <;> fin_cases r <;> decide

theorem intraBar_inj {n₁ n₂ : Fin 2} (h : intraBar n₁ = intraBar n₂) : n₁ = n₂ := by
  fin_cases n₁ <;> fin_cases n₂ <;> simp_all [intraBar]

theorem gridBar_inj {r₁ r₂ : Fin 4} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> simp_all [gridBar]

theorem metaPeArrAt_succ (w : Bool) (withOpen : Bool) (em : Nat) :
    metaPeArrAt w withOpen (em + 1) = metaPeArrAt w withOpen em +
      (if (withOpen = true ∧ em % metaSteps w = 12) ∨ em % metaSteps w = 57 + intraShift w then 1 else 0) := by
  cases w <;> cases withOpen <;> unfold metaPeArrAt metaSteps intraShift
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    simp only [Bool.false_eq_true, ↓reduceIte, false_and, false_or, hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    simp only [Bool.false_eq_true, ↓reduceIte, true_and, hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [Bool.false_eq_true, ↓reduceIte, false_and, false_or, hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [↓reduceIte, true_and, hdiv, hmod]; split_ifs <;> omega

theorem metaIntraArrAt_succ (w : Bool) (em : Nat) :
    metaIntraArrAt w (em + 1) = metaIntraArrAt w em + (if w = true ∧ em % metaSteps w = 42 then 1 else 0) := by
  cases w <;> unfold metaIntraArrAt
  · simp
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [↓reduceIte, true_and, metaSteps, hdiv, hmod]; split_ifs <;> omega

theorem metaGridArrAt_succ_early (w : Bool) (em : Nat) :
    metaGridArrAt w (em + 1) = metaGridArrAt w em +
      (if em % metaSteps w = 14 ∨ em % metaSteps w = 42 + intraShift w ∨ em % metaSteps w = 55 + intraShift w then 1 else 0) := by
  cases w <;> unfold metaGridArrAt metaSteps intraShift
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    simp only [Bool.false_eq_true, ↓reduceIte, hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [↓reduceIte, hdiv, hmod]; split_ifs <;> omega

theorem pushGridArrCore_succ_early (em : Nat) :
    pushGridArrCore (em + 1) = pushGridArrCore em + (if em % 27 = 0 ∨ em % 27 = 12 ∨ em % 27 = 25 then 1 else 0) := by
  unfold pushGridArrCore
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

theorem countP_metaPlanAt_bar (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} (hk : k ≤ K * metaSteps w) {c : Counter} (hc : c.IsBarrier) :
    (((metaPlanAt w dropRelay K flags p r).take k).map (fun s => (metaCta r, s.emit.event))).countP
      (fun x => decide (x.1 = metaCta r ∧ x.2.bump?.map Bump.counter = some c)) =
      if c = peBar then metaPeArrAt w flags.withOpenPeBar k
      else if c = intraBar (nodeOf r) then metaIntraArrAt w k
      else if c = gridBar r then metaGridArrAt w k
      else 0 := by
  induction k with
  | zero =>
    cases w <;> simp [metaPeArrAt, metaIntraArrAt, metaGridArrAt]
  | succ k ih =>
    have hkLt : k < K * metaSteps w := by omega
    have htake : (metaPlanAt w dropRelay K flags p r).take (k + 1) =
        (metaPlanAt w dropRelay K flags p r).take k ++
          [metaStepAt w dropRelay flags p r (k / metaSteps w) ⟨k % metaSteps w, Nat.mod_lt _ (metaSteps_pos w)⟩] := by
      rw [List.take_add_one, metaPlanAt_getElem?, if_pos hkLt]; rfl
    rw [htake, List.map_append, List.countP_append, ih (by omega)]
    simp only [List.map_cons, List.map_nil, List.countP_cons, List.countP_nil, true_and]
    set s : Fin (metaSteps w) := ⟨k % metaSteps w, Nat.mod_lt _ (metaSteps_pos w)⟩
    by_cases hpe : c = peBar
    · subst hpe
      simp only [↓reduceIte, metaPeArrAt_succ]
      by_cases hb : (metaStepAt w dropRelay flags p r (k / metaSteps w) s).emit.event.bump?.map Bump.counter = some peBar
      · rw [if_pos (by simp [hb])]
        obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
        rcases metaStepAt_bar_bump w dropRelay flags p r (k / metaSteps w) s hc hb' hbc with
          ⟨_, _, hcond⟩ | ⟨_, hne, _⟩ | ⟨hne, _⟩
        · have hcond' : (flags.withOpenPeBar = true ∧ k % metaSteps w = 12) ∨ k % metaSteps w = 57 + intraShift w := hcond
          rw [if_pos hcond']
        · exact absurd hne (peBar_ne_intraBar (nodeOf r))
        · exact absurd hne (peBar_ne_gridBar r)
      · rw [if_neg (by simp [hb])]
        have hnc : ¬ ((flags.withOpenPeBar = true ∧ k % metaSteps w = 12) ∨ k % metaSteps w = 57 + intraShift w) := by
          rintro (⟨ho, h12⟩ | h51) <;> apply hb
          · cases w <;> cases dropRelay <;>
            · have hsEq : s = ⟨12, by decide⟩ := Fin.ext h12
              rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, ho, mkStep, Event.bump?]
          · cases w <;> cases dropRelay
            · have hsEq : s = ⟨57, by decide⟩ := Fin.ext h51
              rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
            · have hsEq : s = ⟨57, by decide⟩ := Fin.ext h51
              rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
            · have hsEq : s = ⟨59, by decide⟩ := Fin.ext h51
              rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
            · have hsEq : s = ⟨59, by decide⟩ := Fin.ext h51
              rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
        rw [if_neg hnc]
    · simp only [hpe, ↓reduceIte]
      by_cases hintra : c = intraBar (nodeOf r)
      · subst hintra
        simp only [↓reduceIte, metaIntraArrAt_succ]
        by_cases hb : (metaStepAt w dropRelay flags p r (k / metaSteps w) s).emit.event.bump?.map Bump.counter = some (intraBar (nodeOf r))
        · rw [if_pos (by simp [hb])]
          obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
          rcases metaStepAt_bar_bump w dropRelay flags p r (k / metaSteps w) s hc hb' hbc with
            ⟨hne, _⟩ | ⟨hwt, _, _, h42⟩ | ⟨hne, _⟩
          · exact absurd hne.symm (peBar_ne_intraBar (nodeOf r))
          · have h42' : w = true ∧ k % metaSteps w = 42 := ⟨hwt, h42⟩
            rw [if_pos h42']
          · exact absurd hne (intraBar_ne_gridBar (nodeOf r) r)
        · rw [if_neg (by simp [hb])]
          have hnc : ¬ (w = true ∧ k % metaSteps w = 42) := by
            rintro ⟨rfl, h42⟩; apply hb
            cases dropRelay <;>
            · have hsEq : s = ⟨42, by decide⟩ := Fin.ext h42
              rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
          rw [if_neg hnc]
      · simp only [hintra, ↓reduceIte]
        by_cases hgr : c = gridBar r
        · subst hgr
          simp only [↓reduceIte, metaGridArrAt_succ_early]
          by_cases hb : (metaStepAt w dropRelay flags p r (k / metaSteps w) s).emit.event.bump?.map Bump.counter = some (gridBar r)
          · rw [if_pos (by simp [hb])]
            obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
            rcases metaStepAt_bar_bump w dropRelay flags p r (k / metaSteps w) s hc hb' hbc with
              ⟨hne, _⟩ | ⟨_, hne, _⟩ | ⟨_, _, hs⟩
            · exact absurd hne.symm (peBar_ne_gridBar r)
            · exact absurd hne.symm (intraBar_ne_gridBar (nodeOf r) r)
            · have hs' : k % metaSteps w = 14 ∨ k % metaSteps w = 42 + intraShift w ∨ k % metaSteps w = 55 + intraShift w := hs
              rw [if_pos hs']
          · rw [if_neg (by simp [hb])]
            have hnc : ¬ (k % metaSteps w = 14 ∨ k % metaSteps w = 42 + intraShift w ∨ k % metaSteps w = 55 + intraShift w) := by
              rintro (h | h | h) <;> apply hb
              · cases w <;> cases dropRelay <;>
                · have hsEq : s = ⟨14, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, Event.bump?]
              · cases w <;> cases dropRelay
                · have hsEq : s = ⟨42, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
                · have hsEq : s = ⟨42, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
                · have hsEq : s = ⟨44, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
                · have hsEq : s = ⟨44, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
              · cases w <;> cases dropRelay
                · have hsEq : s = ⟨55, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
                · have hsEq : s = ⟨55, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
                · have hsEq : s = ⟨57, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
                · have hsEq : s = ⟨57, by decide⟩ := Fin.ext h
                  rw [hsEq]; simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?]
            rw [if_neg hnc]
        · simp only [hgr, ↓reduceIte]
          have hnb : ¬ ((metaStepAt w dropRelay flags p r (k / metaSteps w) s).emit.event.bump?.map Bump.counter = some c) := by
            intro hb
            obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
            rcases metaStepAt_bar_bump w dropRelay flags p r (k / metaSteps w) s hc hb' hbc with
              ⟨h1, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _⟩
            · exact hpe h1
            · exact hintra h1
            · exact hgr h1
          simp [hnb]

theorem countP_pushPlan_bar (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} (hk : k ≤ K * 27) {c : Counter} (hc : c.IsBarrier) :
    (((pushPlan K flags p r).take k).map (fun s => (pushCta r, s.emit.event))).countP
      (fun x => decide (x.1 = pushCta r ∧ x.2.bump?.map Bump.counter = some c)) =
      if c = gridBar r then pushGridArrCore k else 0 := by
  induction k with
  | zero => simp [pushGridArrCore]
  | succ k ih =>
    have hkLt : k < K * 27 := by omega
    have htake : (pushPlan K flags p r).take (k + 1) =
        (pushPlan K flags p r).take k ++ [pushFlagStep flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩] := by
      rw [List.take_add_one, pushPlan_getElem?, if_pos hkLt]; rfl
    rw [htake, List.map_append, List.countP_append, ih (by omega)]
    simp only [List.map_cons, List.map_nil, List.countP_cons, List.countP_nil, true_and]
    set s : Fin 27 := ⟨k % 27, Nat.mod_lt _ (by decide)⟩
    by_cases hgr : c = gridBar r
    · subst hgr
      simp only [↓reduceIte, pushGridArrCore_succ_early]
      by_cases hb : (pushFlagStep flags p r (k / 27) s).emit.event.bump?.map Bump.counter = some (gridBar r)
      · rw [if_pos (by simp [hb])]
        obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
        obtain ⟨_, _, hs⟩ := pushFlagStep_bar_bump flags p r (k / 27) s hc hb' hbc
        have hs' : k % 27 = 0 ∨ k % 27 = 12 ∨ k % 27 = 25 := hs
        rw [if_pos hs']
      · rw [if_neg (by simp [hb])]
        have hnc : ¬ (k % 27 = 0 ∨ k % 27 = 12 ∨ k % 27 = 25) := by
          rintro (h | h | h) <;> apply hb
          · have hsEq : s = ⟨0, by decide⟩ := Fin.ext h
            rw [hsEq]; simp [pushFlagStep, pushStepKind, mkStep, Event.bump?]
          · have hsEq : s = ⟨12, by decide⟩ := Fin.ext h
            rw [hsEq]; simp [pushFlagStep, pushStepKind, mkStep, Event.bump?]
          · have hsEq : s = ⟨25, by decide⟩ := Fin.ext h
            rw [hsEq]; simp [pushFlagStep, pushStepKind, mkStep, Event.bump?]
        rw [if_neg hnc]
    · simp only [hgr, ↓reduceIte]
      have hnb : ¬ ((pushFlagStep flags p r (k / 27) s).emit.event.bump?.map Bump.counter = some c) := by
        intro hb
        obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
        exact hgr (pushFlagStep_bar_bump flags p r (k / 27) s hc hb' hbc).1
      simp [hnb]

theorem mem_take_of_lt {α : Type _} {xs : List α} {j k : Nat} {x : α}
    (hjk : j < k) (hj : xs[j]? = some x) : x ∈ xs.take k := by
  have hjLt : j < xs.length := (List.getElem?_eq_some_iff.mp hj).1
  have hlt : j < (xs.take k).length := by simp; omega
  have heq : (xs.take k)[j] = x := by
    rw [List.getElem_take]
    exact Option.some.inj ((List.getElem?_eq_getElem hjLt).symm.trans hj)
  exact heq ▸ List.getElem_mem hlt

/-- Static M2 barrier discipline of one step `k` in `steps` with respect to its prefix `steps.take k`. -/
def StepBarrierOkAt (w : Bool) (a : Agent) (steps : List PlanStep) (k : Nat) (st : PlanStep) : Prop :=
  ∀ c, c.IsBarrier →
    (∀ b, st.emit.event.bump? = some b → b.counter = c →
      ∃ members m, fwdRosterAt w c = some members ∧ members.Nodup ∧ a ∈ members ∧
        b = ⟨c, .add, 1, m⟩ ∧
        let arr := ((steps.take k).map (fun s => (a, s.emit.event))).countP
          (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
        arr = 0 ∨ ∃ m', (a, .wait c .ge (arr * members.length) m') ∈
          (steps.take k).map (fun s => (a, s.emit.event))) ∧
    (∀ cmp n m members, st.emit.event = .wait c cmp n m → fwdRosterAt w c = some members →
      let arr := ((steps.take k).map (fun s => (a, s.emit.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
      a ∈ members ∧ cmp = .ge ∧ 0 < arr ∧ n = arr * members.length)

private theorem metaStepAt_wait_peOpen (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (ho : flags.withOpenPeBar = true) :
    (metaStepAt w dropRelay flags p r l ⟨13, by cases w <;> decide⟩).emit.event =
      .wait peBar .ge ((2 * l + 1) * 4) (.shmem .acquire) := by
  cases w <;> cases dropRelay <;> simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, ho, mkStep]

private theorem metaStepAt_wait_peClose (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) :
    (metaStepAt w dropRelay flags p r l ⟨58 + intraShift w, by cases w <;> decide⟩).emit.event =
      .wait peBar .ge (peCloseThresh flags.withOpenPeBar l) (.shmem .acquire) := by
  cases w <;> cases dropRelay <;>
    simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep]

private theorem metaStepAt_wait_gr1 (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) :
    (metaStepAt w dropRelay flags p r l ⟨15, by cases w <;> decide⟩).emit.event =
      .wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire) := by
  cases w <;> cases dropRelay <;> simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep]

private theorem metaStepAt_wait_gr2 (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) :
    (metaStepAt w dropRelay flags p r l ⟨43 + intraShift w, by cases w <;> decide⟩).emit.event =
      .wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire) := by
  cases w <;> cases dropRelay <;>
    simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep]

private theorem metaStepAt_wait_gr3 (w dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) :
    (metaStepAt w dropRelay flags p r l ⟨56 + intraShift w, by cases w <;> decide⟩).emit.event =
      .wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire) := by
  cases w <;> cases dropRelay <;>
    simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep]

private theorem metaStepAt_wait_intra (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) :
    (metaStepAt true dropRelay flags p r l ⟨43, by decide⟩).emit.event =
      .wait (intraBar (nodeOf r)) .ge ((l + 1) * 2) (.atomic .sys .acquire) := by
  cases dropRelay <;> simp [metaStepAt, metaStepKindAt, metaEmbed, metaFlagStep, metaStepKind, mkStep]

private theorem metaPlanAt_getElem?_of_pair (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (r : Fin 4) {l s : Nat} (hs : s < metaSteps w) (hlt : l * metaSteps w + s < K * metaSteps w) :
    (metaPlanAt w dropRelay K flags p r)[l * metaSteps w + s]? =
      some (metaStepAt w dropRelay flags p r l ⟨s, hs⟩) := by
  have hMpos : 0 < metaSteps w := metaSteps_pos w
  rw [metaPlanAt_getElem?, if_pos hlt]
  have hd : (l * metaSteps w + s) / metaSteps w = l := by
    rw [Nat.mul_comm, Nat.mul_add_div hMpos, Nat.div_eq_of_lt hs, Nat.add_zero]
  have hm : (l * metaSteps w + s) % metaSteps w = s := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
  congr 1; simp [hd, hm]

theorem metaPlanAt_barrierOk (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (metaPlanAt w dropRelay K flags p r)[k]? = some st) :
    StepBarrierOkAt w (metaCta r) (metaPlanAt w dropRelay K flags p r) k st := by
  rw [metaPlanAt_getElem?] at hget
  split_ifs at hget with hkLt
  cases hget
  intro c hc
  rw [countP_metaPlanAt_bar w dropRelay K flags p r (Nat.le_of_lt hkLt) hc]
  have hrMemPe : metaCta r ∈ peRoster := by fin_cases r <;> decide
  have hrMemIntra : metaCta r ∈ intraRoster (nodeOf r) := by fin_cases r <;> decide
  have hrMemGr : metaCta r ∈ gridRoster r := by simp [gridRoster]
  have hM : metaSteps w = 59 + intraShift w := metaSteps_eq w
  have hD : intraShift w ≤ 2 := by cases w <;> decide
  have hMpos : 0 < metaSteps w := metaSteps_pos w
  have hkEq : (k / metaSteps w) * metaSteps w + k % metaSteps w = k := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod k (metaSteps w)
  constructor
  · intro b hb hbc
    rcases metaStepAt_bar_bump w dropRelay flags p r (k / metaSteps w) ⟨k % metaSteps w, Nat.mod_lt _ hMpos⟩ hc hb hbc with
      ⟨rfl, rfl, ⟨ho, h12⟩ | h51⟩ | ⟨hwt, rfl, rfl, h42⟩ | ⟨rfl, rfl, h14 | h44 | h49⟩
    · have h12' : k % metaSteps w = 12 := h12
      refine ⟨peRoster, .shmem .release, fwdRosterAt_peBar w, peRoster_nodup, hrMemPe, rfl, ?_⟩
      simp only [↓reduceIte, metaPeArrAt, ho, h12', show ¬ (12 < 12) by omega,
        show ¬ (57 + intraShift w < 12) by omega, Nat.add_zero]
      cases hq : k / metaSteps w with
      | zero => left; simp
      | succ l' =>
        have hltK : l' * metaSteps w + (58 + intraShift w) < k := by rw [hq] at hkEq; nlinarith
        right
        refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaStepAt w dropRelay flags p r l' ⟨58 + intraShift w, by omega⟩,
          mem_take_of_lt (j := l' * metaSteps w + (58 + intraShift w)) hltK
            (metaPlanAt_getElem?_of_pair w dropRelay K flags p r (by omega) (by omega)), ?_⟩⟩
        refine Prod.ext rfl ?_
        rw [metaStepAt_wait_peClose]
        simp [peCloseThresh, ho, peRoster]; omega
    · have h51' : k % metaSteps w = 57 + intraShift w := h51
      refine ⟨peRoster, .shmem .release, fwdRosterAt_peBar w, peRoster_nodup, hrMemPe, rfl, ?_⟩
      simp only [↓reduceIte, metaPeArrAt, h51']
      cases ho : flags.withOpenPeBar with
      | true =>
        have hltK : (k / metaSteps w) * metaSteps w + 13 < k := by nlinarith
        right
        refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaStepAt w dropRelay flags p r (k / metaSteps w) ⟨13, by omega⟩,
          mem_take_of_lt (j := (k / metaSteps w) * metaSteps w + 13) hltK
            (metaPlanAt_getElem?_of_pair w dropRelay K flags p r (by omega) (by omega)), ?_⟩⟩
        refine Prod.ext rfl ?_
        rw [metaStepAt_wait_peOpen w dropRelay flags p r (k / metaSteps w) ho]
        simp only [↓reduceIte, show 12 < 57 + intraShift w by omega,
          show ¬ (57 + intraShift w < 57 + intraShift w) by omega, Nat.add_zero, peRoster, List.length_cons, List.length_nil]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, show ¬ (57 + intraShift w < 57 + intraShift w) by omega, Nat.add_zero]
        cases hq : k / metaSteps w with
        | zero => left; simp
        | succ l' =>
          have hltK : l' * metaSteps w + (58 + intraShift w) < k := by rw [hq] at hkEq; nlinarith
          right
          refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaStepAt w dropRelay flags p r l' ⟨58 + intraShift w, by omega⟩,
            mem_take_of_lt (j := l' * metaSteps w + (58 + intraShift w)) hltK
              (metaPlanAt_getElem?_of_pair w dropRelay K flags p r (by omega) (by omega)), ?_⟩⟩
          refine Prod.ext rfl ?_
          rw [metaStepAt_wait_peClose]
          simp [peCloseThresh, ho, peRoster]
    · subst hwt
      have h42' : k % 61 = 42 := h42
      refine ⟨intraRoster (nodeOf r), .atomic .sys .release, fwdRosterAt_intraBar_true (nodeOf r),
        intraRoster_nodup (nodeOf r), hrMemIntra, rfl, ?_⟩
      rw [if_neg (peBar_ne_intraBar (nodeOf r)).symm, if_pos rfl]
      simp only [metaIntraArrAt, ↓reduceIte, h42', show ¬ (42 < 42) by omega, Nat.add_zero]
      cases hq : k / 61 with
      | zero => left; simp
      | succ l' =>
        have hltK : l' * 61 + 43 < k := by simp only [metaSteps, ↓reduceIte] at hkEq; rw [hq] at hkEq; omega
        right
        refine ⟨.atomic .sys .acquire, List.mem_map.mpr ⟨metaStepAt true dropRelay flags p r l' ⟨43, by decide⟩,
          mem_take_of_lt (j := l' * 61 + 43) hltK
            (metaPlanAt_getElem?_of_pair true dropRelay K flags p r (by decide) (by simp only [metaSteps, ↓reduceIte] at hkLt ⊢; omega)), ?_⟩⟩
        refine Prod.ext rfl ?_
        rw [metaStepAt_wait_intra]
        simp [intraRoster]
    · have h14' : k % metaSteps w = 14 := h14
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRosterAt_gridBar w r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      simp only [metaGridArrAt, h14', show ¬ (14 < 14) by omega,
        show ¬ (42 + intraShift w < 14) by omega, show ¬ (55 + intraShift w < 14) by omega, Nat.add_zero]
      cases hq : k / metaSteps w with
      | zero => left; simp
      | succ l' =>
        have hltK : l' * metaSteps w + (56 + intraShift w) < k := by rw [hq] at hkEq; nlinarith
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaStepAt w dropRelay flags p r l' ⟨56 + intraShift w, by omega⟩,
          mem_take_of_lt (j := l' * metaSteps w + (56 + intraShift w)) hltK
            (metaPlanAt_getElem?_of_pair w dropRelay K flags p r (by omega) (by omega)), ?_⟩⟩
        refine Prod.ext rfl ?_
        rw [metaStepAt_wait_gr3]
        simp [gridRoster]; omega
    · have h44' : k % metaSteps w = 42 + intraShift w := h44
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRosterAt_gridBar w r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      have hltK : (k / metaSteps w) * metaSteps w + 15 < k := by nlinarith
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaStepAt w dropRelay flags p r (k / metaSteps w) ⟨15, by omega⟩,
        mem_take_of_lt (j := (k / metaSteps w) * metaSteps w + 15) hltK
          (metaPlanAt_getElem?_of_pair w dropRelay K flags p r (by omega) (by omega)), ?_⟩⟩
      refine Prod.ext rfl ?_
      rw [metaStepAt_wait_gr1]
      simp only [metaGridArrAt, h44', show 14 < 42 + intraShift w by omega,
        show ¬ (42 + intraShift w < 42 + intraShift w) by omega,
        show ¬ (55 + intraShift w < 42 + intraShift w) by omega, ↓reduceIte, Nat.add_zero,
        gridRoster, List.length_cons, List.length_nil]
    · have h49' : k % metaSteps w = 55 + intraShift w := h49
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRosterAt_gridBar w r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      have hltK : (k / metaSteps w) * metaSteps w + (43 + intraShift w) < k := by nlinarith
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaStepAt w dropRelay flags p r (k / metaSteps w) ⟨43 + intraShift w, by omega⟩,
        mem_take_of_lt (j := (k / metaSteps w) * metaSteps w + (43 + intraShift w)) hltK
          (metaPlanAt_getElem?_of_pair w dropRelay K flags p r (by omega) (by omega)), ?_⟩⟩
      refine Prod.ext rfl ?_
      rw [metaStepAt_wait_gr2]
      simp only [metaGridArrAt, h49', show 14 < 55 + intraShift w by omega,
        show 42 + intraShift w < 55 + intraShift w by omega,
        show ¬ (55 + intraShift w < 55 + intraShift w) by omega, ↓reduceIte, Nat.add_zero,
        gridRoster, List.length_cons, List.length_nil]
  · intro cmp n m members hw hros
    rcases metaStepAt_bar_wait w dropRelay flags p r (k / metaSteps w) ⟨k % metaSteps w, Nat.mod_lt _ hMpos⟩ hc hw with
      ⟨rfl, rfl, ⟨ho, h13, rfl⟩ | ⟨h52, rfl⟩⟩ | ⟨hwt, rfl, rfl, h43, rfl⟩ | ⟨rfl, rfl, ⟨h15, rfl⟩ | ⟨h45, rfl⟩ | ⟨h50, rfl⟩⟩
    · have h13' : k % metaSteps w = 13 := h13
      rw [fwdRosterAt_peBar] at hros; cases hros
      refine ⟨hrMemPe, rfl, ?_, ?_⟩ <;>
        (simp only [↓reduceIte, metaPeArrAt, ho, h13', peRoster, List.length_cons, List.length_nil];
         split_ifs <;> omega)
    · have h52' : k % metaSteps w = 58 + intraShift w := h52
      rw [fwdRosterAt_peBar] at hros; cases hros
      cases ho : flags.withOpenPeBar <;>
        (refine ⟨hrMemPe, rfl, ?_, ?_⟩ <;>
         (simp only [Bool.false_eq_true, ↓reduceIte, metaPeArrAt, peCloseThresh, h52', peRoster, List.length_cons, List.length_nil];
          have _ : 0 ≤ k / metaSteps w := Nat.zero_le _;
          split_ifs <;> omega))
    · subst hwt
      have h43' : k % 61 = 43 := h43
      rw [fwdRosterAt_intraBar_true] at hros; cases hros
      rw [if_neg (peBar_ne_intraBar (nodeOf r)).symm, if_pos rfl]
      refine ⟨hrMemIntra, rfl, ?_, ?_⟩ <;> simp [metaIntraArrAt, h43', intraRoster]
    · have h15' : k % metaSteps w = 15 := h15
      rw [fwdRosterAt_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;>
        (simp only [metaGridArrAt, h15', gridRoster, List.length_cons, List.length_nil]; split_ifs <;> omega)
    · have h45' : k % metaSteps w = 43 + intraShift w := h45
      rw [fwdRosterAt_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;>
        (simp only [metaGridArrAt, h45', gridRoster, List.length_cons, List.length_nil]; split_ifs <;> omega)
    · have h50' : k % metaSteps w = 56 + intraShift w := h50
      rw [fwdRosterAt_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;>
        (simp only [metaGridArrAt, h50', gridRoster, List.length_cons, List.length_nil]; split_ifs <;> omega)

theorem pushPlanAt_barrierOk (w : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (pushPlan K flags p r)[k]? = some st) :
    StepBarrierOkAt w (pushCta r) (pushPlan K flags p r) k st := by
  rw [pushPlan_getElem?] at hget
  split_ifs at hget with hkLt
  cases hget
  intro c hc
  rw [countP_pushPlan_bar K flags p r (Nat.le_of_lt hkLt) hc]
  have hrMemGr : pushCta r ∈ gridRoster r := by simp [gridRoster]
  constructor
  · intro b hb hbc
    obtain ⟨rfl, rfl, h0 | h12 | h17⟩ :=
      pushFlagStep_bar_bump flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩ hc hb hbc
    · have h0' : k % 27 = 0 := h0
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRosterAt_gridBar w r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      simp only [↓reduceIte, pushGridArrCore, h0', show ¬ (0 < 0) by omega, show ¬ (12 < 0) by omega,
        show ¬ (25 < 0) by omega, Nat.add_zero]
      cases hq : k / 27 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r l' ⟨26, by decide⟩,
          mem_take_of_lt (j := l' * 27 + 26) (by omega) ?_, ?_⟩⟩
        · rw [pushPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 27 + 26) / 27 = l' := by omega
          have hm : (l' * 27 + 26) % 27 = 26 := by omega
          simp [hd, hm]
        · simp [pushFlagStep, pushStepKind, mkStep, gridRoster]; omega
    · have h12' : k % 27 = 12 := h12
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRosterAt_gridBar w r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_pos rfl]; right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r (k / 27) ⟨1, by decide⟩,
        mem_take_of_lt (j := (k / 27) * 27 + 1) (by omega) ?_, ?_⟩⟩
      · rw [pushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 27) * 27 + 1) / 27 = k / 27 := by omega
        have hm : ((k / 27) * 27 + 1) % 27 = 1 := by omega
        simp [hd, hm]
      · simp [pushFlagStep, pushStepKind, mkStep, gridRoster, pushGridArrCore, h12']
    · have h17' : k % 27 = 25 := h17
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRosterAt_gridBar w r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_pos rfl]; right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r (k / 27) ⟨13, by decide⟩,
        mem_take_of_lt (j := (k / 27) * 27 + 13) (by omega) ?_, ?_⟩⟩
      · rw [pushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 27) * 27 + 13) / 27 = k / 27 := by omega
        have hm : ((k / 27) * 27 + 13) % 27 = 13 := by omega
        simp [hd, hm]
      · simp [pushFlagStep, pushStepKind, mkStep, gridRoster, pushGridArrCore, h17']
  · intro cmp n m members hw hros
    obtain ⟨rfl, rfl, ⟨h1, rfl⟩ | ⟨h13, rfl⟩ | ⟨h18, rfl⟩⟩ :=
      pushFlagStep_bar_wait flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩ hc hw
    · have h1' : k % 27 = 1 := h1
      rw [fwdRosterAt_gridBar] at hros; cases hros
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArrCore, h1', gridRoster]
    · have h13' : k % 27 = 13 := h13
      rw [fwdRosterAt_gridBar] at hros; cases hros
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArrCore, h13', gridRoster]
    · have h18' : k % 27 = 26 := h18
      rw [fwdRosterAt_gridBar] at hros; cases hros
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArrCore, h18', gridRoster]

theorem planOfAt_barrierOk (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent)
    {k : Nat} {st : PlanStep} (hget : (planOfAt w dropRelay K flags p a)[k]? = some st) :
    StepBarrierOkAt w a (planOfAt w dropRelay K flags p a) k st := by
  unfold planOfAt at hget ⊢
  cases hr : agentRole a with
  | none => rw [hr] at hget; simp at hget
  | some pair =>
    rw [hr] at hget; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      exact pushPlanAt_barrierOk w K flags p r hget
    · simp only [↓reduceIte] at ha; subst ha
      exact metaPlanAt_barrierOk w dropRelay K flags p r hget

theorem rosterDiscipline_append_one {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hpre : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := by simpa using heq
    have htr : tr = pre := List.append_inj_left' heq' rfl
    have hxy : x = y := (List.cons.inj (List.append_inj_right' heq' rfl)).1
    subst htr; subst hxy; exact hnew c hc
  | append_singleton post' z =>
    have heq' : tr ++ [x] = (pre ++ y :: post') ++ [z] := by simpa [List.append_assoc] using heq
    exact hpre pre y post' (List.append_inj_left' heq' rfl) c hc

theorem trace_arrivals_eq_progEmits {w dropRelay K flags p s a c}
    (hinv : PlanPosInvAt w dropRelay K flags p s) (hc : c.IsBarrier)
    (hdeliv : ∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) :
    Trace.arrivals s.trace a c =
      ((progEmits s.history a).map (fun e => (a, e.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
  unfold Trace.arrivals Machine.trace progEmits
  have hown := hinv.2.1; clear hinv
  generalize s.history = hist at hown hdeliv ⊢
  induction hist with
  | nil => rfl
  | cons o os ih =>
    specialize ih (fun o' ho' => hown o' (List.mem_cons_of_mem _ ho'))
      (fun o' ho' => hdeliv o' (List.mem_cons_of_mem _ ho'))
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a' t st =>
      have hnb : ¬ (a' = a ∧ (Event.complete t).bump?.map Bump.counter = some c) := by
        rintro ⟨_, hb⟩
        simp only [Event.bump?, Option.map_eq_some_iff] at hb
        obtain ⟨b, htb, rfl⟩ := hb
        exact hdeliv (.delivered a' t st) List.mem_cons_self a' t st b rfl htb hc
      simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
      rw [if_neg (by simpa using hnb)]; exact ih
    | issued prog e =>
      have heqActor : e.actor = prog := (hown (.issued prog e) List.mem_cons_self prog rfl).2
      by_cases hp : prog = a
      · subst hp
        simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.map_cons,
          List.countP_cons, heqActor]
        exact congrArg (· + _) ih
      · simp only [List.filterMap_cons, Occurrence.event?, hp, ↓reduceIte, List.countP_cons, heqActor]
        rw [if_neg (by simp)]; exact ih

theorem mem_trace_of_mem_progEmits {w dropRelay K flags p s a e}
    (hinv : PlanPosInvAt w dropRelay K flags p s) (he : e ∈ progEmits s.history a) :
    (a, e.event) ∈ s.trace := by
  unfold progEmits at he
  obtain ⟨o, ho, hsome⟩ := List.mem_filterMap.mp he
  cases o with
  | segment _ _ _ | delivered _ _ _ => simp at hsome
  | issued prog x =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hsome
    obtain ⟨rfl, rfl⟩ := hsome
    have hact : x.actor = prog := (hinv.2.1 _ ho prog rfl).2
    exact List.mem_filterMap.mpr ⟨.issued prog x, ho, by simp [Occurrence.event?, hact]⟩

theorem planPos_and_roster_run_at (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (cw : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch w dropRelay K flags reach p cw L)
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run L (L.initial init) sched f) :
    PlanPosInvAt w dropRelay K flags p f ∧
    (∀ o ∈ f.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    RosterDiscipline L f.trace := by
  rcases L with ⟨prog, st0, sy, re, gr, ai, ro, ce⟩
  rcases hL with ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  set L : Launch Nat := ⟨_, _, _, _, _, _, _, _⟩
  suffices h : ∀ {s t : Config Nat} {cs}, Run L s cs t →
      (PlanPosInvAt w dropRelay K flags p s ∧
       (∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline L s.trace) →
      (PlanPosInvAt w dropRelay K flags p t ∧
       (∀ o ∈ t.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline L t.trace) by
    refine h run ⟨⟨?_, by simp [Launch.initial], by simp [Launch.initial]⟩,
      by simp [Launch.initial], fun pre x post heq => by simp [Launch.initial, Machine.trace] at heq⟩
    intro a; simp only [Launch.initial, L]
    cases hr : agentRole a <;> simp
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    intro ⟨hpos, hdel, hros⟩
    apply ih
    cases stp with
    | @segment a pc seg mem atPC hcode hown _ _ =>
      have hpa := hpos.1 a; rw [atPC] at hpa
      obtain ⟨hact, hle, hpref⟩ := hpa
      refine ⟨⟨?_, ?_, hpos.2.2⟩, ?_, ?_⟩
      · intro b
        by_cases hba : b = a
        · subst hba; simp only [Function.update_self, L]
          cases hget : (planOfAt w dropRelay K flags p b)[pc]? with
          | none =>
            simp only [Next.cursor]; right
            have heqLen : pc = (planOfAt w dropRelay K flags p b).length := by
              have := List.getElem?_eq_none_iff.mp hget; omega
            refine ⟨hact, ?_⟩; rw [progEmits_append, hpref, heqLen]; simp [progEmits]
          | some st =>
            simp only [Next.cursor]
            exact ⟨hact, pc, st, hget, rfl, trivial, rfl, by rw [progEmits_append, hpref]; simp [progEmits]⟩
        · simp only [Function.update_of_ne hba]
          have hpb := hpos.1 b
          cases hpc : s.pc b with
          | none => rw [hpc] at hpb; simpa [progEmits_append, progEmits] using hpb
          | some cur => rw [hpc] at hpb; cases cur <;> simpa [progEmits_append, progEmits] using hpb
      · intro o ho b hprog
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hpos.2.1 o ho b hprog
        · simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog
          exact ⟨hact, rfl⟩
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hdel o ho
        · intro _ _ _ _ h; cases h
      · simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hros
    | @fire a h tl k final values atPC owned events =>
      have hpa := hpos.1 a; rw [atPC] at hpa
      obtain ⟨hact, idx, st, hget, rfl, rfl, rfl, hpref⟩ := hpa
      cases events with
      | cons _ _ _ fire_ rest =>
        cases rest
        have hstProp := planOfAt_step_props w dropRelay K flags p a (List.mem_of_getElem? hget)
        have hidxLt : idx < (planOfAt w dropRelay K flags p a).length := (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
        · intro b
          by_cases hba : b = a
          · subst hba; simp only [Function.update_self]
            refine ⟨hact, hidxLt, ?_⟩
            rw [progEmits_append, hpref]
            simp only [progEmits, List.filterMap_cons, List.filterMap_nil, ↓reduceIte]
            rw [List.take_add_one, List.getElem?_map, hget]; rfl
          · simp only [Function.update_of_ne hba]
            have hpb := hpos.1 b
            have hneProg : progEmits (s.history ++ [.issued a st.emit]) b = progEmits s.history b := by
              rw [progEmits_append]; simp [progEmits, Ne.symm hba]
            cases hpc : s.pc b with
            | none => rw [hpc] at hpb; simpa [hneProg] using hpb
            | some cur => rw [hpc] at hpb; cases cur <;> simpa [hneProg] using hpb
        · intro o ho b hprog
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hpos.2.1 o ho b hprog
          · simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog
            exact ⟨hact, hstProp.2.2⟩
        · intro o ho b' hb'
          generalize hEm : st.emit = em at fire_
          cases fire_ with
          | initiate act t _ =>
            simp only [List.mem_cons] at ho
            rcases ho with rfl | ho
            · exact planOfAt_transfer_not_barrier w dropRelay K flags p a (List.mem_of_getElem? hget) (by rw [hEm]) hb'
            · exact hpos.2.2 o ho b' hb'
          | load | store | update | fence | wait | bump | discardAdd =>
            exact hpos.2.2 o ho b' hb'
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hdel o ho
          · intro _ _ _ _ h; cases h
        · have htr : ∀ (m' : DistState) (pend' : List Outstanding),
              ({ mem := m', history := s.history ++ [.issued a st.emit], pending := pend' } : Machine).trace =
              s.trace ++ [(a, st.emit.event)] := fun _ _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, hstProp.2.2]
          rw [htr]
          apply rosterDiscipline_append_one hros
          intro c hc
          have hbar := planOfAt_barrierOk w dropRelay K flags p a hget c hc
          have harrEq : Trace.arrivals s.trace a c =
              (((planOfAt w dropRelay K flags p a).take idx).map (fun s => (a, s.emit.event))).countP
                (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
            rw [trace_arrivals_eq_progEmits hpos hc hdel, hpref, ← List.map_take, List.map_map]; rfl
          have hinit0 : L.initialCount c = 0 := by
            cases c <;> simp [Counter.IsBarrier, Launch.initialCount, L] at hc ⊢
          constructor
          · intro b hb hbc
            obtain ⟨members, m, hrm, hnd, ham, hbeq, hprev⟩ := hbar.1 b hb hbc
            refine ⟨members, m, hrm, hnd, hinit0, ham, hbeq, ?_⟩
            rw [harrEq]
            rcases hprev with h0 | ⟨m', hm'⟩
            · exact Or.inl h0
            · right; refine ⟨m', ?_⟩
              obtain ⟨st', hst', hpair⟩ := List.mem_map.mp hm'
              have hEm : st'.emit ∈ progEmits s.history a := by
                rw [hpref, ← List.map_take]; exact List.mem_map.mpr ⟨st', hst', rfl⟩
              have htrMem := mem_trace_of_mem_progEmits hpos hEm
              have heqEv : st'.emit.event = .wait c .ge _ m' := congrArg Prod.snd hpair
              simpa [heqEv] using htrMem
          · intro cmp n m members hw hrm
            rw [harrEq]; exact hbar.2 cmp n m members hw hrm
    | @deliver pre post o b old hout hbound _ _ _ _ _ =>
      have hnb : ¬ b.counter.IsBarrier := hpos.2.2 o (by rw [hout]; simp) b hbound
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro a'
        have hpa := hpos.1 a'
        have hpeq : progEmits (s.history ++ [.delivered o.owner o.transfer o.start]) a' = progEmits s.history a' := by
          rw [progEmits_append]; simp [progEmits]
        cases hpc : s.pc a' with
        | none => rw [hpc] at hpa; simpa [hpeq] using hpa
        | some cur => rw [hpc] at hpa; cases cur <;> simpa [hpeq] using hpa
      · intro x hx a' hprog
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hpos.2.1 x hx a' hprog
        · simp [Occurrence.program?] at hprog
      · intro x hx b' hb'
        exact hpos.2.2 x (by rw [hout]; simp at hx ⊢; tauto) b' hb'
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hdel x hx
        · intro a' t st b' heq htb; cases heq; rw [hbound] at htb; cases htb; exact hnb
      · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?]
        apply rosterDiscipline_append_one hros
        intro c hc
        constructor
        · intro b' hb' hbc
          simp only [Event.bump?, hbound, Option.some.injEq] at hb'
          subst hb'; subst hbc; exact absurd hc hnb
        · intro _ _ _ _ hw; cases hw

/-- Unconditional 7-field `SoundLaunch` for any launch satisfying `IsFwdLaunch w dropRelay ...`
(covers `fwdLaunch`, `fwdNoIntraBarLaunch`, and `fwdNoIntraBarDropRelayWaitLaunch`). -/
theorem fwdLaunchAt_sound (w dropRelay : Bool) (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (cw : CellWrites) {L : Launch Nat}
    (hL : IsFwdLaunch w dropRelay K flags reach p cw L) :
    SoundLaunch L := by
  exact
    { localNext := fun _ _ _ _ _ _ => by rw [hL.program_eq]
      footprints := fun a pc => by
        rw [hL.program_eq]; dsimp
        cases hget : (planOfAt w dropRelay K flags p a)[pc]? with
        | none => exact idleSeg_footprintSound a
        | some st => exact (planOfAt_step_props w dropRelay K flags p a (List.mem_of_getElem? hget)).1
      pidLength := fun a c hstart hcta => by
        rw [hL.start_eq] at hstart; rw [hL.gridRank_eq]; dsimp at hstart ⊢
        split_ifs at hstart with hr
        · obtain ⟨⟨isMeta, r⟩, hrole⟩ := Option.isSome_iff_exists.mp hr
          have ha := agentRole_eq_some_iff.mp hrole
          cases isMeta <;> simp [metaCta, pushCta] at ha <;> subst ha <;> simp [Agent.cta?] at hcta <;> subst hcta <;> rfl
        · cases hstart
      groups := fun a pc _ h t k hnext => by
        rw [hL.program_eq] at hnext; dsimp at hnext
        cases hg : (planOfAt w dropRelay K flags p a)[pc]? with
        | none => simp [hg] at hnext
        | some st =>
          simp only [hg, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          refine ⟨Or.inl rfl, fun x hx => ?_⟩
          simp only [List.mem_singleton] at hx; subst hx
          rw [(planOfAt_step_props w dropRelay K flags p a (List.mem_of_getElem? hg)).2.2]
          exact agent_within_refl a
      nestedPath := fun _ _ _ run x hx y hy a hpx hpy => by
        have hinv := (planPos_and_roster_run_at w dropRelay K flags reach p cw hL run).1
        have hx' := (hinv.2.1 x hx a hpx).2
        have hy' := (hinv.2.1 y hy a hpy).2
        rw [hx', hy']; exact Or.inl (agent_within_refl a)
      uniqueThreadPath := fun _ _ _ run x hx _ _ c g t hxo _ a _ hpx _ => by
        have hinv := (planPos_and_roster_run_at w dropRelay K flags reach p cw hL run).1
        obtain ⟨hact, hown⟩ := hinv.2.1 x hx a hpx
        rw [hxo] at hown; subst hown
        simp [agentRole] at hact
      rosters := fun _ _ _ run => (planPos_and_roster_run_at w dropRelay K flags reach p cw hL run).2.2 }

end Core

/-! ### Backward-compatible public `ForwardingModel` aliases (`w = true, dropRelay = false`) -/

theorem planOf_step_props (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) {st : PlanStep}
    (hst : st ∈ planOf K flags p a) :
    st.seg.FootprintSound ∧ st.seg.agent = a ∧ st.emit.actor = a :=
  Core.planOfAt_step_props true false K flags p a hst

abbrev PlanPosInv (K : Nat) (flags : FwdFlags) (p : Params) (s : Config Nat) : Prop :=
  Core.PlanPosInvAt true false K flags p s

abbrev metaPeArr (withOpen : Bool) (k : Nat) : Nat :=
  Core.metaPeArrAt true withOpen k

abbrev metaIntraArr (k : Nat) : Nat :=
  Core.metaIntraArrAt true k

abbrev metaGridArr (k : Nat) : Nat :=
  Core.metaGridArrAt true k

abbrev pushGridArr (k : Nat) : Nat :=
  Core.pushGridArrCore k

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
