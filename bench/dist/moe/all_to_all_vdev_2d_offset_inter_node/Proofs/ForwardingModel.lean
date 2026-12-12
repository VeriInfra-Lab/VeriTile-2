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

/-- Parameterized `K`-launch D3 forwarding protocol (`FwdFlags.repaired` enables all repairs;
works for arbitrary `K : Nat` and arbitrary `reach : ShmemReach`, with `.ownRank` as headline). -/
noncomputable def fwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc => match (planOf K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (planOf K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fwdRoster
  cells := w

/-- Single-launch (`K = 1`) repaired forwarding launch. -/
noncomputable abbrev forwardingLaunch (reach : ShmemReach) (p : Params) (w : CellWrites) : Launch Nat :=
  fwdLaunch 1 .repaired reach p w

/-- Multi-launch (`K` consecutive launches in one `History`) repaired forwarding launch. -/
noncomputable abbrev multiForwardingLaunch (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    Launch Nat :=
  fwdLaunch K .repaired reach p w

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

/-! ## 6. Generic plan invariants and unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`) -/

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem metaFlagStep_props (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61) :
    (metaFlagStep flags p r l s).seg.FootprintSound ∧
    (metaFlagStep flags p r l s).seg.agent = metaCta r ∧
    (metaFlagStep flags p r l s).emit.actor = metaCta r := by
  generalize hst : metaFlagStep flags p r l s = st
  unfold metaFlagStep at hst
  cases hk : metaStepKind s <;> rw [hk] at hst <;> dsimp only at hst
  case buildMetaGr1Bump => subst hst; exact ⟨buildMetaSeg_footprintSound r, rfl, rfl⟩
  case computeOutRelayWait0 => subst hst; exact ⟨computeOutMetaSeg_footprintSound l r, rfl, rfl⟩
  case localCopy0C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 0, rfl, rfl⟩
  all_goals
    (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩

private theorem pushFlagStep_props (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushFlagStep flags p r l s).seg.FootprintSound ∧
    (pushFlagStep flags p r l s).seg.agent = pushCta r ∧
    (pushFlagStep flags p r l s).emit.actor = pushCta r := by
  generalize hst : pushFlagStep flags p r l s = st
  unfold pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst <;> dsimp only at hst
  case dataPut tn dLr => subst hst; exact ⟨readOnlySeg_footprintSound _ _, rfl, rfl⟩
  case localCopy1C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 1, rfl, rfl⟩
  all_goals
    (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩

theorem planOf_step_props (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) {st : PlanStep}
    (hst : st ∈ planOf K flags p a) :
    st.seg.FootprintSound ∧ st.seg.agent = a ∧ st.emit.actor = a := by
  unfold planOf at hst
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
      exact metaFlagStep_props flags p r _ _

private theorem metaFlagStep_noComplete (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61)
    (t : Transfer) : (metaFlagStep flags p r l s).emit.event ≠ .complete t := by
  unfold metaFlagStep; generalize metaStepKind s = kind
  cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]

private theorem pushFlagStep_noComplete (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    (t : Transfer) : (pushFlagStep flags p r l s).emit.event ≠ .complete t := by
  unfold pushFlagStep; generalize pushStepKind s = kind
  cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]

private theorem metaFlagStep_transfer_noBar (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61)
    {t : Transfer} (ht : (metaFlagStep flags p r l s).emit.event = .initiate t)
    {b : Bump} (hb : t.completion = some b) : ¬ b.counter.IsBarrier := by
  unfold metaFlagStep at ht
  cases hk : metaStepKind s <;> rw [hk] at ht <;> dsimp only at ht <;> (try split_ifs at ht) <;> simp [mkStep] at ht
  all_goals subst ht; simp [splitPut, offsetPut, fwdPut] at hb; subst hb; exact id

private theorem pushFlagStep_transfer_noBar (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    {t : Transfer} (ht : (pushFlagStep flags p r l s).emit.event = .initiate t)
    {b : Bump} (hb : t.completion = some b) : ¬ b.counter.IsBarrier := by
  unfold pushFlagStep at ht
  cases hk : pushStepKind s <;> rw [hk] at ht <;> dsimp only at ht <;> (try split_ifs at ht) <;> simp [mkStep] at ht
  all_goals subst ht; simp [dataPut] at hb; subst hb; exact id

private theorem planOf_transfer_not_barrier (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent)
    {st : PlanStep} (hst : st ∈ planOf K flags p a) {t : Transfer}
    (ht : st.emit.event = .initiate t) {b : Bump} (hb : t.completion = some b) :
    ¬ b.counter.IsBarrier := by
  unfold planOf at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; simp at hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact pushFlagStep_transfer_noBar flags p r _ _ ht hb
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact metaFlagStep_transfer_noBar flags p r _ _ ht hb

/-- Emissions issued by program `a` in `h`, in order. -/
def progEmits (h : History) (a : Agent) : List Emission :=
  h.filterMap fun
    | .issued b x => if b = a then some x else none
    | _ => none

@[simp] theorem progEmits_nil (a : Agent) : progEmits [] a = [] := rfl
theorem progEmits_append (h₁ h₂ : History) (a : Agent) :
    progEmits (h₁ ++ h₂) a = progEmits h₁ a ++ progEmits h₂ a := by
  simp [progEmits, List.filterMap_append]

/-- Lightweight cursor/prefix invariant holding for EVERY `K` and `flags : FwdFlags`. -/
def PlanPosInv (K : Nat) (flags : FwdFlags) (p : Params) (s : Config Nat) : Prop :=
  (∀ a, match s.pc a with
    | none =>
      (agentRole a = none ∧ progEmits s.history a = []) ∨
      ((agentRole a).isSome ∧ progEmits s.history a = (planOf K flags p a).map PlanStep.emit)
    | some (.ready k) =>
      (agentRole a).isSome ∧ k ≤ (planOf K flags p a).length ∧
      progEmits s.history a = ((planOf K flags p a).map PlanStep.emit).take k
    | some (.waiting h t cont) =>
      (agentRole a).isSome ∧ ∃ k st, (planOf K flags p a)[k]? = some st ∧
        h = st.emit ∧ t = [] ∧ cont = (fun _ => k + 1) ∧
        progEmits s.history a = ((planOf K flags p a).map PlanStep.emit).take k) ∧
  (∀ o ∈ s.history, ∀ a, o.program? = some a → (agentRole a).isSome ∧ o.owner = a) ∧
  (∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier)

/-- Closed-form `peBar` arrival count in the first `k` steps of `metaPlan K flags p r`. -/
def metaPeArr (withOpen : Bool) (k : Nat) : Nat :=
  if withOpen then
    2 * (k / 61) + (if 12 < k % 61 then 1 else 0) + (if 59 < k % 61 then 1 else 0)
  else
    k / 61 + (if 59 < k % 61 then 1 else 0)

/-- Closed-form `intraBar (nodeOf r)` arrival count in the first `k` steps of `metaPlan K flags p r`. -/
def metaIntraArr (k : Nat) : Nat :=
  k / 61 + (if 42 < k % 61 then 1 else 0)

/-- Closed-form `gridBar r` arrival count in the first `k` steps of `metaPlan K flags p r`. -/
def metaGridArr (k : Nat) : Nat :=
  3 * (k / 61) + (if 14 < k % 61 then 1 else 0) +
    (if 44 < k % 61 then 1 else 0) + (if 57 < k % 61 then 1 else 0)

/-- Closed-form `gridBar r` arrival count in the first `k` steps of `pushPlan K flags p r`. -/
def pushGridArr (k : Nat) : Nat :=
  3 * (k / 27) + (if 0 < k % 27 then 1 else 0) +
    (if 12 < k % 27 then 1 else 0) + (if 25 < k % 27 then 1 else 0)

private theorem metaFlagStep_bar_bump (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 61) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (metaFlagStep flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    (c = peBar ∧ b = ⟨peBar, .add, 1, .shmem .release⟩ ∧
      ((flags.withOpenPeBar = true ∧ s.val = 12) ∨ s.val = 59)) ∨
    (c = intraBar (nodeOf r) ∧ b = ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩ ∧ s.val = 42) ∨
    (c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧
      (s.val = 14 ∨ s.val = 44 ∨ s.val = 57)) := by
  have hval := metaStepKind_stepVal s
  unfold metaFlagStep at hb
  cases hk : metaStepKind s <;> rw [hk] at hb hval <;> dsimp only at hb <;>
    (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
  all_goals
    subst hb; subst hbc
    first
    | (simp [Counter.IsBarrier] at hc; done)
    | (left; refine ⟨rfl, rfl, ?_⟩; simp [MetaStepKind.stepVal] at hval; first | (left; exact ⟨by assumption, hval.symm⟩) | (right; exact hval.symm))
    | (right; left; refine ⟨rfl, rfl, ?_⟩; simp [MetaStepKind.stepVal] at hval; exact hval.symm)
    | (right; right; refine ⟨rfl, rfl, ?_⟩; simp [MetaStepKind.stepVal] at hval; omega)

private theorem pushFlagStep_bar_bump (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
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

private theorem metaFlagStep_bar_wait (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 61) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (metaFlagStep flags p r l s).emit.event = .wait c cmp n m) :
    (c = peBar ∧ cmp = .ge ∧
      ((flags.withOpenPeBar = true ∧ s.val = 13 ∧ n = (2 * l + 1) * 4) ∨
       (s.val = 60 ∧ n = peCloseThresh flags.withOpenPeBar l))) ∨
    (c = intraBar (nodeOf r) ∧ cmp = .ge ∧ s.val = 43 ∧ n = (l + 1) * 2) ∨
    (c = gridBar r ∧ cmp = .ge ∧
      ((s.val = 15 ∧ n = (3 * l + 1) * 2) ∨
       (s.val = 45 ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 58 ∧ n = (3 * l + 3) * 2))) := by
  have hval := metaStepKind_stepVal s
  unfold metaFlagStep at hw
  cases hk : metaStepKind s <;> rw [hk] at hw hval <;> dsimp only at hw <;>
    (try split_ifs at hw) <;> simp [mkStep] at hw
  all_goals
    rcases hw with ⟨rfl, rfl, rfl, rfl⟩
    first
    | (simp [Counter.IsBarrier] at hc; done)
    | (left; refine ⟨rfl, rfl, ?_⟩; simp [MetaStepKind.stepVal] at hval;
       first | (left; exact ⟨by assumption, hval.symm, rfl⟩) | (right; exact ⟨hval.symm, rfl⟩))
    | (right; left; refine ⟨rfl, rfl, ?_, rfl⟩; simp [MetaStepKind.stepVal] at hval; exact hval.symm)
    | (right; right; refine ⟨rfl, rfl, ?_⟩; simp [MetaStepKind.stepVal] at hval;
       first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))

private theorem pushFlagStep_bar_wait (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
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

private theorem peBar_ne_gridBar (r : Fin 4) : peBar ≠ gridBar r := by
  fin_cases r <;> decide

private theorem peBar_ne_intraBar (n : Fin 2) : peBar ≠ intraBar n := by
  fin_cases n <;> decide

private theorem intraBar_ne_gridBar (n : Fin 2) (r : Fin 4) : intraBar n ≠ gridBar r := by
  fin_cases n <;> fin_cases r <;> decide

private theorem intraBar_inj {n₁ n₂ : Fin 2} (h : intraBar n₁ = intraBar n₂) : n₁ = n₂ := by
  fin_cases n₁ <;> fin_cases n₂ <;> simp_all [intraBar]

private theorem gridBar_inj {r₁ r₂ : Fin 4} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> simp_all [gridBar]

private theorem metaPeArr_succ (withOpen : Bool) (em : Nat) :
    metaPeArr withOpen (em + 1) = metaPeArr withOpen em +
      (if (withOpen = true ∧ em % 61 = 12) ∨ em % 61 = 59 then 1 else 0) := by
  cases withOpen <;> unfold metaPeArr
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [Bool.false_eq_true, ↓reduceIte, false_and, false_or, hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [↓reduceIte, true_and, hdiv, hmod]; split_ifs <;> omega

private theorem metaIntraArr_succ (em : Nat) :
    metaIntraArr (em + 1) = metaIntraArr em + (if em % 61 = 42 then 1 else 0) := by
  unfold metaIntraArr
  have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
  have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem metaGridArr_succ_early (em : Nat) :
    metaGridArr (em + 1) = metaGridArr em + (if em % 61 = 14 ∨ em % 61 = 44 ∨ em % 61 = 57 then 1 else 0) := by
  unfold metaGridArr
  have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
  have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem pushGridArr_succ_early (em : Nat) :
    pushGridArr (em + 1) = pushGridArr em + (if em % 27 = 0 ∨ em % 27 = 12 ∨ em % 27 = 25 then 1 else 0) := by
  unfold pushGridArr
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem countP_metaPlan_bar (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} (hk : k ≤ K * 61) {c : Counter} (hc : c.IsBarrier) :
    (((metaPlan K flags p r).take k).map (fun s => (metaCta r, s.emit.event))).countP
      (fun x => decide (x.1 = metaCta r ∧ x.2.bump?.map Bump.counter = some c)) =
      if c = peBar then metaPeArr flags.withOpenPeBar k
      else if c = intraBar (nodeOf r) then metaIntraArr k
      else if c = gridBar r then metaGridArr k
      else 0 := by
  induction k with
  | zero =>
    simp [metaPeArr, metaIntraArr, metaGridArr]
  | succ k ih =>
    have hkLt : k < K * 61 := by omega
    have htake : (metaPlan K flags p r).take (k + 1) =
        (metaPlan K flags p r).take k ++ [metaFlagStep flags p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩] := by
      rw [List.take_add_one, metaPlan_getElem?, if_pos hkLt]; rfl
    rw [htake, List.map_append, List.countP_append, ih (by omega)]
    simp only [List.map_cons, List.map_nil, List.countP_cons, List.countP_nil, true_and]
    set s : Fin 61 := ⟨k % 61, Nat.mod_lt _ (by decide)⟩
    by_cases hpe : c = peBar
    · subst hpe
      simp only [↓reduceIte, metaPeArr_succ]
      by_cases hb : (metaFlagStep flags p r (k / 61) s).emit.event.bump?.map Bump.counter = some peBar
      · rw [if_pos (by simp [hb])]
        obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
        rcases metaFlagStep_bar_bump flags p r (k / 61) s hc hb' hbc with ⟨_, _, hcond⟩ | ⟨hne, _⟩ | ⟨hne, _⟩
        · have hcond' : (flags.withOpenPeBar = true ∧ k % 61 = 12) ∨ k % 61 = 59 := hcond
          rw [if_pos hcond']
        · exact absurd hne (peBar_ne_intraBar (nodeOf r))
        · exact absurd hne (peBar_ne_gridBar r)
      · rw [if_neg (by simp [hb])]
        have hnc : ¬ ((flags.withOpenPeBar = true ∧ k % 61 = 12) ∨ k % 61 = 59) := by
          rintro (⟨ho, h12⟩ | h51) <;> apply hb
          · have hsEq : s = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq]; simp [metaFlagStep, metaStepKind, ho, mkStep, Event.bump?]
          · have hsEq : s = ⟨59, by decide⟩ := Fin.ext h51
            rw [hsEq]; simp [metaFlagStep, metaStepKind, mkStep, Event.bump?]
        rw [if_neg hnc]
    · simp only [hpe, ↓reduceIte]
      by_cases hintra : c = intraBar (nodeOf r)
      · subst hintra
        simp only [↓reduceIte, metaIntraArr_succ]
        by_cases hb : (metaFlagStep flags p r (k / 61) s).emit.event.bump?.map Bump.counter = some (intraBar (nodeOf r))
        · rw [if_pos (by simp [hb])]
          obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
          rcases metaFlagStep_bar_bump flags p r (k / 61) s hc hb' hbc with ⟨hne, _⟩ | ⟨_, _, h42⟩ | ⟨hne, _⟩
          · exact absurd hne.symm (peBar_ne_intraBar (nodeOf r))
          · have h42' : k % 61 = 42 := h42; rw [if_pos h42']
          · exact absurd hne (intraBar_ne_gridBar (nodeOf r) r)
        · rw [if_neg (by simp [hb])]
          have hnc : ¬ (k % 61 = 42) := by
            intro h42; apply hb
            have hsEq : s = ⟨42, by decide⟩ := Fin.ext h42
            rw [hsEq]; simp [metaFlagStep, metaStepKind, mkStep, Event.bump?]
          rw [if_neg hnc]
      · simp only [hintra, ↓reduceIte]
        by_cases hgr : c = gridBar r
        · subst hgr
          simp only [↓reduceIte, metaGridArr_succ_early]
          by_cases hb : (metaFlagStep flags p r (k / 61) s).emit.event.bump?.map Bump.counter = some (gridBar r)
          · rw [if_pos (by simp [hb])]
            obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
            rcases metaFlagStep_bar_bump flags p r (k / 61) s hc hb' hbc with ⟨hne, _⟩ | ⟨hne, _⟩ | ⟨_, _, hs⟩
            · exact absurd hne.symm (peBar_ne_gridBar r)
            · exact absurd hne.symm (intraBar_ne_gridBar (nodeOf r) r)
            · have hs' : k % 61 = 14 ∨ k % 61 = 44 ∨ k % 61 = 57 := hs
              rw [if_pos hs']
          · rw [if_neg (by simp [hb])]
            have hnc : ¬ (k % 61 = 14 ∨ k % 61 = 44 ∨ k % 61 = 57) := by
              rintro (h | h | h) <;> apply hb
              · have hsEq : s = ⟨14, by decide⟩ := Fin.ext h
                rw [hsEq]; simp [metaFlagStep, metaStepKind, Event.bump?]
              · have hsEq : s = ⟨44, by decide⟩ := Fin.ext h
                rw [hsEq]; simp [metaFlagStep, metaStepKind, mkStep, Event.bump?]
              · have hsEq : s = ⟨57, by decide⟩ := Fin.ext h
                rw [hsEq]; simp [metaFlagStep, metaStepKind, mkStep, Event.bump?]
            rw [if_neg hnc]
        · simp only [hgr, ↓reduceIte]
          have hnb : ¬ ((metaFlagStep flags p r (k / 61) s).emit.event.bump?.map Bump.counter = some c) := by
            intro hb
            obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.mp hb
            rcases metaFlagStep_bar_bump flags p r (k / 61) s hc hb' hbc with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
            · exact hpe h1
            · exact hintra h1
            · exact hgr h1
          simp [hnb]

private theorem countP_pushPlan_bar (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} (hk : k ≤ K * 27) {c : Counter} (hc : c.IsBarrier) :
    (((pushPlan K flags p r).take k).map (fun s => (pushCta r, s.emit.event))).countP
      (fun x => decide (x.1 = pushCta r ∧ x.2.bump?.map Bump.counter = some c)) =
      if c = gridBar r then pushGridArr k else 0 := by
  induction k with
  | zero => simp [pushGridArr]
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
      simp only [↓reduceIte, pushGridArr_succ_early]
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

private theorem mem_take_of_lt {α : Type _} {xs : List α} {j k : Nat} {x : α}
    (hjk : j < k) (hj : xs[j]? = some x) : x ∈ xs.take k := by
  have hjLt : j < xs.length := (List.getElem?_eq_some_iff.mp hj).1
  have hlt : j < (xs.take k).length := by simp; omega
  have heq : (xs.take k)[j] = x := by
    rw [List.getElem_take]
    exact Option.some.inj ((List.getElem?_eq_getElem hjLt).symm.trans hj)
  exact heq ▸ List.getElem_mem hlt

/-- Static M2 barrier discipline of one step `k` in `steps` with respect to its prefix `steps.take k`. -/
private def StepBarrierOk (a : Agent) (steps : List PlanStep) (k : Nat) (st : PlanStep) : Prop :=
  ∀ c, c.IsBarrier →
    (∀ b, st.emit.event.bump? = some b → b.counter = c →
      ∃ members m, fwdRoster c = some members ∧ members.Nodup ∧ a ∈ members ∧
        b = ⟨c, .add, 1, m⟩ ∧
        let arr := ((steps.take k).map (fun s => (a, s.emit.event))).countP
          (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
        arr = 0 ∨ ∃ m', (a, .wait c .ge (arr * members.length) m') ∈
          (steps.take k).map (fun s => (a, s.emit.event))) ∧
    (∀ cmp n m members, st.emit.event = .wait c cmp n m → fwdRoster c = some members →
      let arr := ((steps.take k).map (fun s => (a, s.emit.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
      a ∈ members ∧ cmp = .ge ∧ 0 < arr ∧ n = arr * members.length)

private theorem metaPlan_barrierOk (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (metaPlan K flags p r)[k]? = some st) :
    StepBarrierOk (metaCta r) (metaPlan K flags p r) k st := by
  rw [metaPlan_getElem?] at hget
  split_ifs at hget with hkLt
  cases hget
  intro c hc
  rw [countP_metaPlan_bar K flags p r (Nat.le_of_lt hkLt) hc]
  have hrMemPe : metaCta r ∈ peRoster := by fin_cases r <;> decide
  have hrMemIntra : metaCta r ∈ intraRoster (nodeOf r) := by fin_cases r <;> decide
  have hrMemGr : metaCta r ∈ gridRoster r := by simp [gridRoster]
  constructor
  · intro b hb hbc
    rcases metaFlagStep_bar_bump flags p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩ hc hb hbc with
      ⟨rfl, rfl, ⟨ho, h12⟩ | h51⟩ | ⟨rfl, rfl, h42⟩ | ⟨rfl, rfl, h14 | h44 | h49⟩
    · have h12' : k % 61 = 12 := h12
      refine ⟨peRoster, .shmem .release, fwdRoster_peBar, peRoster_nodup, hrMemPe, rfl, ?_⟩
      simp only [↓reduceIte, metaPeArr, ho, h12', show ¬ (12 < 12) by omega, show ¬ (59 < 12) by omega,
        Nat.add_zero]
      cases hq : k / 61 with
      | zero => left; simp
      | succ l' =>
        right; refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r l' ⟨60, by decide⟩, mem_take_of_lt (j := l' * 61 + 60) (by omega) ?_, ?_⟩⟩
        · rw [metaPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 61 + 60) / 61 = l' := by omega
          have hm : (l' * 61 + 60) % 61 = 60 := by omega
          simp [hd, hm]
        · simp [metaFlagStep, metaStepKind, peCloseThresh, ho, mkStep, peRoster]; omega
    · have h51' : k % 61 = 59 := h51
      refine ⟨peRoster, .shmem .release, fwdRoster_peBar, peRoster_nodup, hrMemPe, rfl, ?_⟩
      simp only [↓reduceIte, metaPeArr, h51']
      cases ho : flags.withOpenPeBar with
      | true =>
        right
        refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r (k / 61) ⟨13, by decide⟩, mem_take_of_lt (j := (k / 61) * 61 + 13) (by omega) ?_, ?_⟩⟩
        · rw [metaPlan_getElem?, if_pos (by omega)]
          have hd : ((k / 61) * 61 + 13) / 61 = k / 61 := by omega
          have hm : ((k / 61) * 61 + 13) % 61 = 13 := by omega
          simp [hd, hm]
        · simp [metaFlagStep, metaStepKind, ho, mkStep, peRoster]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, show ¬ (59 < 59) by omega, Nat.add_zero]
        cases hq : k / 61 with
        | zero => left; simp
        | succ l' =>
          right
          refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r l' ⟨60, by decide⟩, mem_take_of_lt (j := l' * 61 + 60) (by omega) ?_, ?_⟩⟩
          · rw [metaPlan_getElem?, if_pos (by omega)]
            have hd : (l' * 61 + 60) / 61 = l' := by omega
            have hm : (l' * 61 + 60) % 61 = 60 := by omega
            simp [hd, hm]
          · simp [metaFlagStep, metaStepKind, peCloseThresh, ho, mkStep, peRoster]
    · have h42' : k % 61 = 42 := h42
      refine ⟨intraRoster (nodeOf r), .atomic .sys .release, fwdRoster_intraBar (nodeOf r), intraRoster_nodup (nodeOf r), hrMemIntra, rfl, ?_⟩
      rw [if_neg (peBar_ne_intraBar (nodeOf r)).symm, if_pos rfl]
      simp only [metaIntraArr, h42', show ¬ (42 < 42) by omega, Nat.add_zero]
      cases hq : k / 61 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.atomic .sys .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r l' ⟨43, by decide⟩, mem_take_of_lt (j := l' * 61 + 43) (by omega) ?_, ?_⟩⟩
        · rw [metaPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 61 + 43) / 61 = l' := by omega
          have hm : (l' * 61 + 43) % 61 = 43 := by omega
          simp [hd, hm]
        · simp [metaFlagStep, metaStepKind, mkStep, intraRoster]
    · have h14' : k % 61 = 14 := h14
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRoster_gridBar r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      simp only [metaGridArr, h14', show ¬ (14 < 14) by omega, show ¬ (44 < 14) by omega,
        show ¬ (57 < 14) by omega, Nat.add_zero]
      cases hq : k / 61 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r l' ⟨58, by decide⟩, mem_take_of_lt (j := l' * 61 + 58) (by omega) ?_, ?_⟩⟩
        · rw [metaPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 61 + 58) / 61 = l' := by omega
          have hm : (l' * 61 + 58) % 61 = 58 := by omega
          simp [hd, hm]
        · simp [metaFlagStep, metaStepKind, mkStep, gridRoster]; omega
    · have h44' : k % 61 = 44 := h44
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRoster_gridBar r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r (k / 61) ⟨15, by decide⟩, mem_take_of_lt (j := (k / 61) * 61 + 15) (by omega) ?_, ?_⟩⟩
      · rw [metaPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 61) * 61 + 15) / 61 = k / 61 := by omega
        have hm : ((k / 61) * 61 + 15) % 61 = 15 := by omega
        simp [hd, hm]
      · simp [metaFlagStep, metaStepKind, mkStep, gridRoster, metaGridArr, h44']
    · have h49' : k % 61 = 57 := h49
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRoster_gridBar r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaFlagStep flags p r (k / 61) ⟨45, by decide⟩, mem_take_of_lt (j := (k / 61) * 61 + 45) (by omega) ?_, ?_⟩⟩
      · rw [metaPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 61) * 61 + 45) / 61 = k / 61 := by omega
        have hm : ((k / 61) * 61 + 45) % 61 = 45 := by omega
        simp [hd, hm]
      · simp [metaFlagStep, metaStepKind, mkStep, gridRoster, metaGridArr, h49']
  · intro cmp n m members hw hros
    rcases metaFlagStep_bar_wait flags p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩ hc hw with
      ⟨rfl, rfl, ⟨ho, h13, rfl⟩ | ⟨h52, rfl⟩⟩ | ⟨rfl, rfl, h43, rfl⟩ | ⟨rfl, rfl, ⟨h15, rfl⟩ | ⟨h45, rfl⟩ | ⟨h50, rfl⟩⟩
    · have h13' : k % 61 = 13 := h13
      rw [fwdRoster_peBar] at hros; cases hros
      refine ⟨hrMemPe, rfl, ?_, ?_⟩ <;> simp [metaPeArr, ho, h13', peRoster]
    · have h52' : k % 61 = 60 := h52
      rw [fwdRoster_peBar] at hros; cases hros
      cases ho : flags.withOpenPeBar <;>
        (refine ⟨hrMemPe, rfl, ?_, ?_⟩ <;> simp [metaPeArr, peCloseThresh, ho, h52', peRoster])
    · have h43' : k % 61 = 43 := h43
      rw [fwdRoster_intraBar] at hros; cases hros
      rw [if_neg (peBar_ne_intraBar (nodeOf r)).symm, if_pos rfl]
      refine ⟨hrMemIntra, rfl, ?_, ?_⟩ <;> simp [metaIntraArr, h43', intraRoster]
    · have h15' : k % 61 = 15 := h15
      rw [fwdRoster_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [metaGridArr, h15', gridRoster]
    · have h45' : k % 61 = 45 := h45
      rw [fwdRoster_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [metaGridArr, h45', gridRoster]
    · have h50' : k % 61 = 58 := h50
      rw [fwdRoster_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar r).symm, if_neg (intraBar_ne_gridBar (nodeOf r) r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [metaGridArr, h50', gridRoster]

private theorem pushPlan_barrierOk (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (pushPlan K flags p r)[k]? = some st) :
    StepBarrierOk (pushCta r) (pushPlan K flags p r) k st := by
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
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRoster_gridBar r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      simp only [↓reduceIte, pushGridArr, h0', show ¬ (0 < 0) by omega, show ¬ (12 < 0) by omega,
        show ¬ (25 < 0) by omega, Nat.add_zero]
      cases hq : k / 27 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r l' ⟨26, by decide⟩, mem_take_of_lt (j := l' * 27 + 26) (by omega) ?_, ?_⟩⟩
        · rw [pushPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 27 + 26) / 27 = l' := by omega
          have hm : (l' * 27 + 26) % 27 = 26 := by omega
          simp [hd, hm]
        · simp [pushFlagStep, pushStepKind, mkStep, gridRoster]; omega
    · have h12' : k % 27 = 12 := h12
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRoster_gridBar r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_pos rfl]; right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r (k / 27) ⟨1, by decide⟩, mem_take_of_lt (j := (k / 27) * 27 + 1) (by omega) ?_, ?_⟩⟩
      · rw [pushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 27) * 27 + 1) / 27 = k / 27 := by omega
        have hm : ((k / 27) * 27 + 1) % 27 = 1 := by omega
        simp [hd, hm]
      · simp [pushFlagStep, pushStepKind, mkStep, gridRoster, pushGridArr, h12']
    · have h17' : k % 27 = 25 := h17
      refine ⟨gridRoster r, .atomic .gpu .release, fwdRoster_gridBar r, gridRoster_nodup r, hrMemGr, rfl, ?_⟩
      rw [if_pos rfl]; right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r (k / 27) ⟨13, by decide⟩, mem_take_of_lt (j := (k / 27) * 27 + 13) (by omega) ?_, ?_⟩⟩
      · rw [pushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 27) * 27 + 13) / 27 = k / 27 := by omega
        have hm : ((k / 27) * 27 + 13) % 27 = 13 := by omega
        simp [hd, hm]
      · simp [pushFlagStep, pushStepKind, mkStep, gridRoster, pushGridArr, h17']
  · intro cmp n m members hw hros
    obtain ⟨rfl, rfl, ⟨h1, rfl⟩ | ⟨h13, rfl⟩ | ⟨h18, rfl⟩⟩ :=
      pushFlagStep_bar_wait flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩ hc hw
    · have h1' : k % 27 = 1 := h1
      rw [fwdRoster_gridBar] at hros; cases hros
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArr, h1', gridRoster]
    · have h13' : k % 27 = 13 := h13
      rw [fwdRoster_gridBar] at hros; cases hros
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArr, h13', gridRoster]
    · have h18' : k % 27 = 26 := h18
      rw [fwdRoster_gridBar] at hros; cases hros
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArr, h18', gridRoster]

private theorem planOf_barrierOk (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent)
    {k : Nat} {st : PlanStep} (hget : (planOf K flags p a)[k]? = some st) :
    StepBarrierOk a (planOf K flags p a) k st := by
  unfold planOf at hget ⊢
  cases hr : agentRole a with
  | none => rw [hr] at hget; simp at hget
  | some pair =>
    rw [hr] at hget; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      simp only [agentRole_pushCta] at hget ⊢
      exact pushPlan_barrierOk K flags p r hget
    · simp only [↓reduceIte] at ha; subst ha
      simp only [agentRole_metaCta] at hget ⊢
      exact metaPlan_barrierOk K flags p r hget

private theorem rosterDiscipline_append_one {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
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

private theorem trace_arrivals_eq_progEmits {K flags p s a c}
    (hinv : PlanPosInv K flags p s) (hc : c.IsBarrier)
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

private theorem mem_trace_of_mem_progEmits {K flags p s a e}
    (hinv : PlanPosInv K flags p s) (he : e ∈ progEmits s.history a) :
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

private theorem planPos_and_roster_run (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (fwdLaunch K flags reach p w) ((fwdLaunch K flags reach p w).initial init) sched f) :
    PlanPosInv K flags p f ∧
    (∀ o ∈ f.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    RosterDiscipline (fwdLaunch K flags reach p w) f.trace := by
  suffices h : ∀ {s t : Config Nat} {cs}, Run (fwdLaunch K flags reach p w) s cs t →
      (PlanPosInv K flags p s ∧
       (∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline (fwdLaunch K flags reach p w) s.trace) →
      (PlanPosInv K flags p t ∧
       (∀ o ∈ t.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline (fwdLaunch K flags reach p w) t.trace) by
    refine h run ⟨⟨?_, by simp [Launch.initial], by simp [Launch.initial]⟩,
      by simp [Launch.initial], fun pre x post heq => by simp [Launch.initial, Machine.trace] at heq⟩
    intro a; simp only [Launch.initial, fwdLaunch]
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
        · subst hba; simp only [Function.update_self, fwdLaunch]
          cases hget : (planOf K flags p b)[pc]? with
          | none =>
            simp only [Next.cursor]; right
            have heqLen : pc = (planOf K flags p b).length := by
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
        · simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog; exact ⟨hact, rfl⟩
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
        have hstProp := planOf_step_props K flags p a (List.mem_of_getElem? hget)
        have hidxLt : idx < (planOf K flags p a).length := (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
        · intro b
          by_cases hba : b = a
          · subst hba; simp only [Function.update_self]
            refine ⟨hact, hidxLt, ?_⟩
            rw [progEmits_append, hpref]
            simp only [progEmits, List.filterMap_cons, List.filterMap_nil, ↓reduceIte]
            rw [List.take_succ, List.getElem?_map, hget]; rfl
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
            · exact planOf_transfer_not_barrier K flags p a (List.mem_of_getElem? hget) (by rw [hEm]) hb'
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
          have hbar := planOf_barrierOk K flags p a hget c hc
          have harrEq : Trace.arrivals s.trace a c =
              (((planOf K flags p a).take idx).map (fun s => (a, s.emit.event))).countP
                (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
            rw [trace_arrivals_eq_progEmits hpos hc hdel, hpref, ← List.map_take, List.map_map]; rfl
          have hinit0 : (fwdLaunch K flags reach p w).initialCount c = 0 := by
            cases c <;> simp [Counter.IsBarrier, Launch.initialCount, fwdLaunch] at hc ⊢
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

/-- Unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline` on `peBar` and `gridBar`,
zero `intraBar`!) for every `K`, every `flags : FwdFlags`, and every `reach : ShmemReach`. -/
theorem fwdLaunch_sound (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (fwdLaunch K flags reach p w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    dsimp [fwdLaunch]
    cases hget : (planOf K flags p a)[pc]? with
    | none => exact idleSeg_footprintSound a
    | some st => exact (planOf_step_props K flags p a (List.mem_of_getElem? hget)).1
  pidLength a c hstart hcta := by
    dsimp [fwdLaunch] at hstart ⊢
    split_ifs at hstart with hr
    · obtain ⟨⟨isMeta, r⟩, hrole⟩ := Option.isSome_iff_exists.mp hr
      have ha := agentRole_eq_some_iff.mp hrole
      cases isMeta <;> simp [metaCta, pushCta] at ha <;> subst ha <;> simp [Agent.cta?] at hcta <;> subst hcta <;> rfl
    · cases hstart
  groups a pc _ h t k hnext := by
    dsimp [fwdLaunch] at hnext
    cases hg : (planOf K flags p a)[pc]? with
    | none => simp [hg] at hnext
    | some st =>
      simp only [hg, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, fun x hx => ?_⟩
      simp only [List.mem_singleton] at hx; subst hx
      rw [(planOf_step_props K flags p a (List.mem_of_getElem? hg)).2.2]
      exact agent_within_refl a
  nestedPath _ _ _ run x hx y hy a hpx hpy := by
    have hinv := (planPos_and_roster_run K flags reach p w run).1
    have hx' := (hinv.2.1 x hx a hpx).2
    have hy' := (hinv.2.1 y hy a hpy).2
    rw [hx', hy']; exact Or.inl (agent_within_refl a)
  uniqueThreadPath _ _ _ run x hx _ _ c g t hxo _ a _ hpx _ := by
    have hinv := (planPos_and_roster_run K flags reach p w run).1
    obtain ⟨hact, hown⟩ := hinv.2.1 x hx a hpx
    rw [hxo] at hown; subst hown
    simp [agentRole] at hact
  rosters _ _ _ run := (planPos_and_roster_run K flags reach p w run).2.2

theorem forwarding_sound (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (forwardingLaunch reach p w) :=
  fwdLaunch_sound 1 .repaired reach p w

theorem multiForwarding_sound (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (multiForwardingLaunch K reach p w) :=
  fwdLaunch_sound K .repaired reach p w

/-! ## 7. Transfer tags, ghost state, and step-by-step invariant `FwdInv` (`K ≥ 1`, arbitrary `reach`) -/

/-- Unique tag for every transfer initiated across all `K` launches (`4` kinds, zero `get`!). -/
inductive TxTag where
  | split (l : Nat) (s d : Fin 4)
  | offset (l : Nat) (s d : Fin 4)
  | data (l : Nat) (s d : Fin 4)
  | fwd (l : Nat) (s d : Fin 4)
  deriving DecidableEq

def metaTag (l : Nat) (s d : Fin 4) (k : Fin 2) : TxTag :=
  if k = 0 then .split l s d else .offset l s d

def TxTag.launch : TxTag → Nat
  | .split l _ _ | .offset l _ _ | .data l _ _ | .fwd l _ _ => l

def TxTag.isMeta : TxTag → Bool
  | .split _ _ _ | .offset _ _ _ | .fwd _ _ _ => true
  | .data _ _ _ => false

def TxTag.rank : TxTag → Fin 4
  | .split _ s _ | .offset _ s _ | .data _ s _ => s
  | .fwd _ s d => relayOf s (nodeOf d)

def TxTag.owner (tag : TxTag) : Agent :=
  if tag.isMeta then metaCta tag.rank else pushCta tag.rank

def TxTag.initStep : TxTag → Nat
  | .split l _ d => l * 61 + 16 + 2 * d.val
  | .offset l _ d => l * 61 + 17 + 2 * d.val
  | .data l _ d => l * 27 + (if nodeOf d = 0 then 2 else 7) + (localRankOf d).val
  | .fwd l s d => l * 61 + (if localRankOf d = 0 then 34 else 38) + (nodeOf s).val

def TxTag.transfer (p : Params) : TxTag → Transfer
  | .split l s d => splitPut l s d
  | .offset l s d => offsetPut l s d
  | .data l s d => dataPut l p s d
  | .fwd l s d => fwdPut l p s d

private theorem TxTag.initStep_div_mod (tag : TxTag) :
    (tag.isMeta = true → tag.initStep / 61 = tag.launch) ∧
    (tag.isMeta = false → tag.initStep / 27 = tag.launch) := by
  cases tag with
  | split l s d => simp [isMeta, initStep, launch]; omega
  | offset l s d => simp [isMeta, initStep, launch]; omega
  | data l s d =>
    simp only [isMeta, initStep, launch, Bool.false_eq_true, false_implies, true_implies, true_and]
    fin_cases d <;> simp [nodeOf, localRankOf] <;> omega
  | fwd l s d =>
    simp only [isMeta, initStep, launch, true_implies, Bool.true_eq_false, false_implies, and_true]
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> omega

private theorem TxTag.initStep_lt {K : Nat} (tag : TxTag) (hl : tag.launch < K) :
    (tag.isMeta = true → tag.initStep < K * 61) ∧
    (tag.isMeta = false → tag.initStep < K * 27) := by
  cases tag with
  | split l s d => simp [isMeta, initStep, launch] at hl ⊢; omega
  | offset l s d => simp [isMeta, initStep, launch] at hl ⊢; omega
  | data l s d =>
    simp only [isMeta, initStep, launch, Bool.false_eq_true, false_implies, true_implies, true_and] at hl ⊢
    fin_cases d <;> simp [nodeOf, localRankOf] <;> omega
  | fwd l s d =>
    simp only [isMeta, initStep, launch, true_implies, Bool.true_eq_false, false_implies, and_true] at hl ⊢
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> omega

private theorem TxTag.inj_of_owner_step {t₁ t₂ : TxTag}
    (hm : t₁.isMeta = t₂.isMeta) (hr : t₁.rank = t₂.rank) (hs : t₁.initStep = t₂.initStep) :
    t₁ = t₂ := by
  have hl : t₁.launch = t₂.launch := by
    cases h : t₁.isMeta
    · rw [← t₁.initStep_div_mod.2 h, ← t₂.initStep_div_mod.2 (hm.symm.trans h), hs]
    · rw [← t₁.initStep_div_mod.1 h, ← t₂.initStep_div_mod.1 (hm.symm.trans h), hs]
  cases t₁ with
  | split l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [launch, rank, initStep] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.split l₁ s₁) (Fin.ext (by omega))
    | offset l₂ s₂ d₂ =>
      simp only [launch, initStep] at hl hs; omega
    | data _ _ _ => simp [isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [launch, initStep] at hl hs
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> omega
  | offset l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ => simp only [launch, initStep] at hl hs; omega
    | offset l₂ s₂ d₂ =>
      simp only [launch, rank, initStep] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.offset l₁ s₁) (Fin.ext (by omega))
    | data _ _ _ => simp [isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [launch, initStep] at hl hs
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> omega
  | data l₁ s₁ d₁ =>
    cases t₂ with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [isMeta] at hm
    | data l₂ s₂ d₂ =>
      simp only [launch, rank, initStep] at hl hr hs
      subst hl; subst hr
      have hd : d₁ = d₂ := by
        fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> try rfl
        all_goals omega
      subst hd; rfl
  | fwd l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [launch, initStep] at hl hs
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> omega
    | offset l₂ s₂ d₂ =>
      simp only [launch, initStep] at hl hs
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> omega
    | data _ _ _ => simp [isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [launch, rank, initStep] at hl hr hs
      subst hl
      obtain ⟨hnd, hlrs⟩ := relayOf_eq_iff.mp hr
      have hpair : nodeOf s₁ = nodeOf s₂ ∧ localRankOf d₁ = localRankOf d₂ := by
        fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
          simp [nodeOf, localRankOf] at hs ⊢ <;> omega
      have hsEq : s₁ = s₂ := by rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hpair.1, hlrs]
      have hdEq : d₁ = d₂ := by rw [← rankOf_node_local d₁, ← rankOf_node_local d₂, hnd, hpair.2]
      subst hsEq; subst hdEq; rfl

private theorem TxTag.step_emit (p : Params) (tag : TxTag) :
    (tag.isMeta = true →
      (metaRepStep p tag.rank tag.launch ⟨tag.initStep % 61, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) ∧
    (tag.isMeta = false →
      (pushRepStep p tag.rank tag.launch ⟨tag.initStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
  cases tag with
  | split l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * 61 + 16 + 2 * d.val) % 61 = 16 + 2 * d.val := by omega
    simp only [TxTag.rank, TxTag.launch, TxTag.initStep, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      hm, ↓reduceIte]
    fin_cases d <;> simp [metaRepStep, metaFlagStep, metaStepKind, mkStep]
  | offset l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * 61 + 17 + 2 * d.val) % 61 = 17 + 2 * d.val := by omega
    simp only [TxTag.rank, TxTag.launch, TxTag.initStep, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      hm, ↓reduceIte]
    fin_cases d <;> simp [metaRepStep, metaFlagStep, metaStepKind, mkStep]
  | data l s d =>
    refine ⟨(fun h => by cases h), fun _ => ?_⟩
    simp only [TxTag.rank, TxTag.launch, TxTag.initStep, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      Bool.false_eq_true, ↓reduceIte]
    have hmod : ∀ b : Nat, b < 27 → (l * 27 + b) % 27 = b := fun b hb => by omega
    fin_cases d <;> simp [nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod, pushRepStep, pushFlagStep, pushStepKind, mkStep]
  | fwd l s d =>
    refine ⟨fun _ => ?_, (fun h => by cases h)⟩
    simp only [TxTag.rank, TxTag.launch, TxTag.initStep, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      ↓reduceIte]
    have hmod : ∀ b : Nat, b < 61 → (l * 61 + b) % 61 = b := fun b hb => by omega
    fin_cases s <;> fin_cases d <;>
      simp [relayOf, nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod, metaRepStep, metaFlagStep, metaStepKind, mkStep]

private def b2n (b : Bool) : Nat := if b then 1 else 0

/-- Ghost state tracking exact step progress, history positions, transfer deliveries, and
per-launch/per-signal counts for `multiForwardingLaunch K reach p w`. -/
structure Ghost where
  mSeg : Fin 4 → Nat
  mEmit : Fin 4 → Nat
  pSeg : Fin 4 → Nat
  pEmit : Fin 4 → Nat
  mSegIdx : Fin 4 → Nat → Nat
  mEmitIdx : Fin 4 → Nat → Nat
  pSegIdx : Fin 4 → Nat → Nat
  pEmitIdx : Fin 4 → Nat → Nat
  deliv : TxTag → Bool
  delivIdx : TxTag → Nat
  metaDelivCnt : Fin 4 → Fin 4 → Fin 2 → Nat
  pushDelivCnt : Fin 4 → Nat
  fwdDelivCnt : Fin 4 → Nat

def Ghost.init : Ghost where
  mSeg := fun _ => 0
  mEmit := fun _ => 0
  pSeg := fun _ => 0
  pEmit := fun _ => 0
  mSegIdx := fun _ _ => 0
  mEmitIdx := fun _ _ => 0
  pSegIdx := fun _ _ => 0
  pEmitIdx := fun _ _ => 0
  deliv := fun _ => false
  delivIdx := fun _ => 0
  metaDelivCnt := fun _ _ _ => 0
  pushDelivCnt := fun _ => 0
  fwdDelivCnt := fun _ => 0

def Ghost.tagInit (g : Ghost) (tag : TxTag) : Bool :=
  if tag.isMeta then decide (tag.initStep < g.mEmit tag.rank)
  else decide (tag.initStep < g.pEmit tag.rank)

def Ghost.tagInitIdx (g : Ghost) (tag : TxTag) : Nat :=
  if tag.isMeta then g.mEmitIdx tag.rank tag.initStep
  else g.pEmitIdx tag.rank tag.initStep

def Ghost.peBarCount (g : Ghost) : Nat :=
  metaPeArr true (g.mEmit 0) + metaPeArr true (g.mEmit 1) +
  metaPeArr true (g.mEmit 2) + metaPeArr true (g.mEmit 3)

def Ghost.intraBarCount (g : Ghost) (n : Fin 2) : Nat :=
  metaIntraArr (g.mEmit (rankOf n 0)) + metaIntraArr (g.mEmit (rankOf n 1))

def Ghost.gridBarCount (g : Ghost) (r : Fin 4) : Nat :=
  metaGridArr (g.mEmit r) + pushGridArr (g.pEmit r)

/-- Number of times `metaCta r` has fired L139 C8 `SET 0` on `sigCellOf r idx`. -/
def sigZeroCnt (em : Nat) (idx : Fin 12) : Nat :=
  em / 61 + if idx.val < em % 61 then 1 else 0

/-- Number of times `pushCta s` has bumped `relaySigCell (relayOf s tn) (nodeOf s)`. -/
def relayBumpCnt (em : Nat) (tn : Fin 2) : Nat :=
  em / 27 + if (if tn = 0 then 6 else 11) < em % 27 then 1 else 0

/-- Number of times `metaCta rl` has bumped `fwdSigCell (rankOf (nodeOf rl) dLr) (localRankOf rl)`. -/
def fwdBumpCnt (em : Nat) (dLr : Fin 2) : Nat :=
  em / 61 + if (if dLr = 0 then 37 else 41) < em % 61 then 1 else 0

/-- Number of times rank `r`'s signal word `sigCellOf r idx` has been written by its peer producer. -/
def sigWriteCnt (g : Ghost) (r : Fin 4) (idx : Fin 12) : Nat :=
  if h8 : idx.val < 8 then
    g.metaDelivCnt r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩
  else if h10 : idx.val < 10 then
    relayBumpCnt (g.pEmit (rankOf ⟨idx.val - 8, by omega⟩ (localRankOf r))) (nodeOf r)
  else
    fwdBumpCnt (g.mEmit (rankOf (nodeOf r) ⟨idx.val - 10, by omega⟩)) (localRankOf r)

private def pushDelivSum (K : Nat) (g : Ghost) (s : Fin 4) : Nat :=
  ((List.range K).map fun l =>
    b2n (g.deliv (.data l s 0)) + b2n (g.deliv (.data l s 1)) +
    b2n (g.deliv (.data l s 2)) + b2n (g.deliv (.data l s 3))).sum

private def fwdDelivSum (K : Nat) (g : Ghost) (rl : Fin 4) : Nat :=
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  ((List.range K).map fun l =>
    b2n (g.deliv (.fwd l s0 d0)) + b2n (g.deliv (.fwd l s1 d0)) +
    b2n (g.deliv (.fwd l s0 d1)) + b2n (g.deliv (.fwd l s1 d1))).sum

/-- Master step-by-step invariant for `multiForwardingLaunch K reach p w` (`K ≥ 1`, arbitrary
`reach : ShmemReach`, arbitrary dirty initial signals!). -/
private structure FwdInv (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (init : DistState) (g : Ghost) (s : Config Nat) : Prop where
  mBounds : ∀ r : Fin 4, g.mEmit r ≤ g.mSeg r ∧ g.mSeg r ≤ g.mEmit r + 1 ∧ g.mEmit r ≤ K * 61
  pBounds : ∀ r : Fin 4, g.pEmit r ≤ g.pSeg r ∧ g.pSeg r ≤ g.pEmit r + 1 ∧ g.pEmit r ≤ K * 27
  pcMeta : ∀ r : Fin 4,
    (g.mSeg r = g.mEmit r ∧ s.pc (metaCta r) = some (.ready (g.mEmit r))) ∨
    (g.mEmit r < K * 61 ∧ g.mSeg r = g.mEmit r + 1 ∧
      s.pc (metaCta r) = some (.waiting
        (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.mEmit r + 1))) ∨
    (g.mEmit r = K * 61 ∧ g.mSeg r = K * 61 + 1 ∧ s.pc (metaCta r) = none)
  pcPush : ∀ r : Fin 4,
    (g.pSeg r = g.pEmit r ∧ s.pc (pushCta r) = some (.ready (g.pEmit r))) ∨
    (g.pEmit r < K * 27 ∧ g.pSeg r = g.pEmit r + 1 ∧
      s.pc (pushCta r) = some (.waiting
        (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.pEmit r + 1))) ∨
    (g.pEmit r = K * 27 ∧ g.pSeg r = K * 27 + 1 ∧ s.pc (pushCta r) = none)
  pcNone : ∀ a, agentRole a = none → s.pc a = none
  mSegAt : ∀ (r : Fin 4) (k : Nat), k < g.mSeg r →
    g.mSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.mSegIdx r k]? = some (.segment (metaCta r) R W) ∧
      ((k < K * 61 ∧
        R = (metaRepStep p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (metaRepStep p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 61 ∧ R = ∅ ∧ W = ∅))
  mEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.mEmit r →
    g.mEmitIdx r k < s.history.length ∧
    s.history[g.mEmitIdx r k]? =
      some (.issued (metaCta r) (metaRepStep p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩).emit)
  pSegAt : ∀ (r : Fin 4) (k : Nat), k < g.pSeg r →
    g.pSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.pSegIdx r k]? = some (.segment (pushCta r) R W) ∧
      ((k < K * 27 ∧
        R = (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 27 ∧ R = ∅ ∧ W = ∅))
  pEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.pEmit r →
    g.pEmitIdx r k < s.history.length ∧
    s.history[g.pEmitIdx r k]? =
      some (.issued (pushCta r) (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).emit)
  delivAt : ∀ tag : TxTag, g.deliv tag = true →
    tag.launch < K ∧ g.tagInit tag = true ∧
    g.delivIdx tag < s.history.length ∧ g.tagInitIdx tag < g.delivIdx tag ∧
    s.history[g.delivIdx tag]? = some (.delivered tag.owner (tag.transfer p) (g.tagInitIdx tag))
  mMono : ∀ r : Fin 4,
    (∀ k, k < g.mEmit r → g.mSegIdx r k < g.mEmitIdx r k) ∧
    (∀ k, k + 1 < g.mSeg r → g.mEmitIdx r k < g.mSegIdx r (k + 1))
  pMono : ∀ r : Fin 4,
    (∀ k, k < g.pEmit r → g.pSegIdx r k < g.pEmitIdx r k) ∧
    (∀ k, k + 1 < g.pSeg r → g.pEmitIdx r k < g.pSegIdx r (k + 1))
  histExhaust : ∀ idx x, s.history[idx]? = some x →
    (∃ r k, k < g.mSeg r ∧ idx = g.mSegIdx r k) ∨
    (∃ r k, k < g.mEmit r ∧ idx = g.mEmitIdx r k) ∨
    (∃ r k, k < g.pSeg r ∧ idx = g.pSegIdx r k) ∨
    (∃ r k, k < g.pEmit r ∧ idx = g.pEmitIdx r k) ∨
    (∃ tag, g.deliv tag = true ∧ idx = g.delivIdx tag)
  pendingAll : ∀ o ∈ s.pending,
    ∃ tag : TxTag, tag.launch < K ∧ g.tagInit tag = true ∧ g.deliv tag = false ∧
      o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = g.tagInitIdx tag ∧ o.values = none
  pendingOfTag : ∀ tag : TxTag, tag.launch < K → g.tagInit tag = true → g.deliv tag = false →
    ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧ o.start = g.tagInitIdx tag
  pendingNodup : ∀ pre o mid o' post,
    s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start
  cntPeBar : Counter.value (multiForwardingLaunch K reach p w).initialCount s.trace peBar = g.peBarCount
  cntIntraBar : ∀ n : Fin 2,
    Counter.value (multiForwardingLaunch K reach p w).initialCount s.trace (intraBar n) = g.intraBarCount n
  cntGridBar : ∀ r : Fin 4,
    Counter.value (multiForwardingLaunch K reach p w).initialCount s.trace (gridBar r) = g.gridBarCount r
  cntPushDeliv : ∀ r : Fin 4,
    Counter.value (multiForwardingLaunch K reach p w).initialCount s.trace (.delivered (pushCta r)) = g.pushDelivCnt r
  cntFwdDeliv : ∀ r : Fin 4,
    Counter.value (multiForwardingLaunch K reach p w).initialCount s.trace (.delivered (metaCta r)) = g.fwdDelivCnt r
  metaDelivEq : ∀ d s0 : Fin 4, ∀ k : Fin 2,
    g.metaDelivCnt d s0 k ≤ K ∧
    ∀ l < K, g.deliv (metaTag l s0 d k) = true ↔ l < g.metaDelivCnt d s0 k
  pushDelivEq : ∀ r : Fin 4, g.pushDelivCnt r = pushDelivSum K g r
  fwdDelivEq : ∀ r : Fin 4, g.fwdDelivCnt r = fwdDelivSum K g r
  -- Barrier & synchronization ordering (NOTE: ZERO `ordIntraBar` — `intraBar` carries NO payload!)
  ordPeOpen : ∀ l r₁ r₂, l * 61 + 13 < g.mEmit r₁ →
    l * 61 + 12 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * 61 + 12) < g.mEmitIdx r₁ (l * 61 + 13)
  ordPeClose : ∀ l r₁ r₂, l * 61 + 60 < g.mEmit r₁ →
    l * 61 + 59 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * 61 + 59) < g.mEmitIdx r₁ (l * 61 + 60)
  ordGr1M : ∀ l r, l * 61 + 15 < g.mEmit r →
    l * 27 + 0 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 0) < g.mEmitIdx r (l * 61 + 15)
  ordGr1P : ∀ l r, l * 27 + 1 < g.pEmit r →
    l * 61 + 14 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + 14) < g.pEmitIdx r (l * 27 + 1)
  ordGr2M : ∀ l r, l * 61 + 45 < g.mEmit r →
    l * 27 + 12 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 12) < g.mEmitIdx r (l * 61 + 45)
  ordGr2P : ∀ l r, l * 27 + 13 < g.pEmit r →
    l * 61 + 44 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + 44) < g.pEmitIdx r (l * 27 + 13)
  ordGr3M : ∀ l r, l * 61 + 58 < g.mEmit r →
    l * 27 + 25 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 25) < g.mEmitIdx r (l * 61 + 58)
  ordGr3P : ∀ l r, l * 27 + 26 < g.pEmit r →
    l * 61 + 57 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + 57) < g.pEmitIdx r (l * 27 + 26)
  ordMetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 61 + 24 + 2 * s0.val + k.val < g.mEmit d →
    g.deliv (metaTag l s0 d k) = true ∧
    g.delivIdx (metaTag l s0 d k) < g.mEmitIdx d (l * 61 + 24 + 2 * s0.val + k.val)
  ordPushQuiet0 : ∀ l (s0 d : Fin 4), nodeOf d = 0 → l * 27 + 5 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 27 + 5)
  ordPushQuiet1 : ∀ l (s0 d : Fin 4), nodeOf d = 1 → l * 27 + 10 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 27 + 10)
  ordRelayWait : ∀ l (rl : Fin 4) (sn : Fin 2),
    l * 61 + 32 + sn.val < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 27 + (if nodeOf rl = 0 then 6 else 11)
    st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g.mEmitIdx rl (l * 61 + 32 + sn.val)
  ordFwdQuiet0 : ∀ l (rl : Fin 4) (sn : Fin 2), l * 61 + 36 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d0 := rankOf (nodeOf rl) 0
    g.deliv (.fwd l s0 d0) = true ∧ g.delivIdx (.fwd l s0 d0) < g.mEmitIdx rl (l * 61 + 36)
  ordFwdQuiet1 : ∀ l (rl : Fin 4) (sn : Fin 2), l * 61 + 40 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d1 := rankOf (nodeOf rl) 1
    g.deliv (.fwd l s0 d1) = true ∧ g.delivIdx (.fwd l s0 d1) < g.mEmitIdx rl (l * 61 + 40)
  ordFwdWait : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 61 + 46 + srcLr.val < g.mEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 61 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.mEmitIdx d (l * 61 + 46 + srcLr.val)
  ordPushFwdWait : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 27 + 14 + srcLr.val < g.pEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 61 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.pEmitIdx d (l * 27 + 14 + srcLr.val)
  ordPushMetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 27 + 16 + 2 * s0.val + k.val < g.pEmit d →
    g.deliv (metaTag l s0 d k) = true ∧
    g.delivIdx (metaTag l s0 d k) < g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)
  -- Lockstep C8 signal invariant + memory invariants
  sigLockstep : ∀ (r : Fin 4) (idx : Fin 12),
    sigWriteCnt g r idx ≤ sigZeroCnt (g.mEmit r) idx ∧
    sigZeroCnt (g.mEmit r) idx ≤ sigWriteCnt g r idx + 1
  memSig : ∀ (r : Fin 4) (idx : Fin 12),
    s.mem.cell (sigCellOf r idx) =
      if sigZeroCnt (g.mEmit r) idx = 0 then init.cell (sigCellOf r idx)
      else .of .nat (if sigWriteCnt g r idx = sigZeroCnt (g.mEmit r) idx then 1 else 0)
  memInSplits : ∀ s0 d : Fin 4, s.mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)
  memInput : ∀ s0 : Fin 4, ∀ idx : Nat, s.mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)
  memPerNodeOff : ∀ r d : Fin 4, 14 < g.mSeg r → s.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d)
  memInOff : ∀ r d : Fin 4, 14 < g.mSeg r → s.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)
  memRecvSplits : ∀ l (d s0 : Fin 4), g.deliv (.split l s0 d) = true →
    s.mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)
  memRecvOffsets : ∀ l (d s0 : Fin 4), g.deliv (.offset l s0 d) = true →
    s.mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)
  memOutSplits : ∀ d s0 : Fin 4, 32 < g.mSeg d → s.mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)
  memOutOff : ∀ d s0 : Fin 4, 32 < g.mSeg d → s.mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)
  memRelayData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.data l s0 d) = true → s.mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memRecvData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.fwd l s0 d) = true → s.mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memOutputData : ∀ (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    ((localRankOf s0 = 0 ∧ 56 < g.mSeg d) ∨ (localRankOf s0 = 1 ∧ 24 < g.pSeg d)) →
    s.mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memFrame : ∀ q, ¬ WrittenCell K p q → s.mem.cell q = init.cell q

/-! ### Helper arithmetic & list lemmas for `FwdInv` -/

private theorem mEmitIdx_mono {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ n ih =>
    have hns : n + 1 < g.mSeg r := by have := (inv.mBounds r).1; omega
    have hstep : g.mEmitIdx r n < g.mEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.mMono r).2 n hns) ((inv.mMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem pEmitIdx_mono {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ n ih =>
    have hns : n + 1 < g.pSeg r := by have := (inv.pBounds r).1; omega
    have hstep : g.pEmitIdx r n < g.pEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.pMono r).2 n hns) ((inv.pMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem mSegIdx_lt_mEmitIdx {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mSegIdx r k₁ < g.mEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.mMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.mMono r).1 k₁ (by omega)) (mEmitIdx_mono inv (by omega) hk₂)

private theorem mEmitIdx_lt_mSegIdx {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mSeg r) :
    g.mEmitIdx r k₁ < g.mSegIdx r k₂ := by
  cases k₂ with
  | zero => omega
  | succ n =>
    by_cases heq : k₁ = n
    · subst k₁; exact (inv.mMono r).2 n hk₂
    · exact Nat.lt_trans (mEmitIdx_mono inv (by omega) (by have := (inv.mBounds r).2.1; omega)) ((inv.mMono r).2 n hk₂)

private theorem pSegIdx_lt_pEmitIdx {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pSegIdx r k₁ < g.pEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.pMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.pMono r).1 k₁ (by omega)) (pEmitIdx_mono inv (by omega) hk₂)

private theorem pEmitIdx_lt_pSegIdx {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pSeg r) :
    g.pEmitIdx r k₁ < g.pSegIdx r k₂ := by
  cases k₂ with
  | zero => omega
  | succ n =>
    by_cases heq : k₁ = n
    · subst k₁; exact (inv.pMono r).2 n hk₂
    · exact Nat.lt_trans (pEmitIdx_mono inv (by omega) (by have := (inv.pBounds r).2.1; omega)) ((inv.pMono r).2 n hk₂)

private theorem hist_getElem?_append_left {h : History} {o : Occurrence} {idx : Nat}
    (hlt : idx < h.length) : (h ++ [o])[idx]? = h[idx]? :=
  List.getElem?_append_left hlt

private theorem hist_getElem?_append_self {h : History} {o : Occurrence} :
    (h ++ [o])[h.length]? = some o := by
  rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl

private theorem sigZeroCnt_succ (em : Nat) (idx : Fin 12) :
    sigZeroCnt (em + 1) idx = sigZeroCnt em idx + (if em % 61 = idx.val then 1 else 0) := by
  unfold sigZeroCnt
  have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
  have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
  have h12 := idx.isLt
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem relayBumpCnt_succ (em : Nat) (tn : Fin 2) :
    relayBumpCnt (em + 1) tn =
      relayBumpCnt em tn + (if em % 27 = (if tn = 0 then 6 else 11) then 1 else 0) := by
  unfold relayBumpCnt
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; rcases fin2_cases tn with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)

private theorem fwdBumpCnt_succ (em : Nat) (dLr : Fin 2) :
    fwdBumpCnt (em + 1) dLr =
      fwdBumpCnt em dLr + (if em % 61 = (if dLr = 0 then 37 else 41) then 1 else 0) := by
  unfold fwdBumpCnt
  have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
  have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; rcases fin2_cases dLr with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)

private theorem metaPeArr_succ_true (em : Nat) :
    metaPeArr true (em + 1) = metaPeArr true em + (if em % 61 = 12 ∨ em % 61 = 59 then 1 else 0) := by
  unfold metaPeArr
  have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
  have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
  simp only [↓reduceIte, hdiv, hmod]; split_ifs <;> omega

private theorem metaGridArr_succ (em : Nat) :
    metaGridArr (em + 1) = metaGridArr em + (if em % 61 = 14 ∨ em % 61 = 44 ∨ em % 61 = 57 then 1 else 0) := by
  unfold metaGridArr
  have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
  have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem pushGridArr_succ (em : Nat) :
    pushGridArr (em + 1) = pushGridArr em + (if em % 27 = 0 ∨ em % 27 = 12 ∨ em % 27 = 25 then 1 else 0) := by
  unfold pushGridArr
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem list_sum_map_update {K l : Nat} (hl : l < K) (f g : Nat → Nat)
    (hother : ∀ j < K, j ≠ l → g j = f j) (hat : g l = f l + 1) :
    ((List.range K).map g).sum = ((List.range K).map f).sum + 1 := by
  induction K with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    by_cases heq : l = n
    · subst heq
      have hmap : (List.range l).map g = (List.range l).map f :=
        List.map_congr_left fun j hj => hother j (by have := List.mem_range.mp hj; omega) (by have := List.mem_range.mp hj; omega)
      rw [hmap, hat]; omega
    · rw [ih (by omega) (fun j hj hne => hother j (by omega) hne), hother n (by omega) (Ne.symm heq)]
      omega

private theorem list_sum_map_le_bound {K : Nat} (f g : Nat → Nat) (h : ∀ j < K, f j ≤ g j) :
    ((List.range K).map f).sum ≤ ((List.range K).map g).sum := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    exact Nat.add_le_add (ih fun j hj => h j (by omega)) (h n (by omega))

private theorem list_sum_range_const (K c : Nat) :
    ((List.range K).map fun _ => c).sum = K * c := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp [Nat.succ_mul]

private theorem list_sum_split_at {K l : Nat} (hl : l < K) (f : Nat → Nat)
    (hbefore : ∀ j < l, f j ≤ 4) (hafter : ∀ j, l < j → j < K → f j = 0) :
    ((List.range K).map f).sum ≤ 4 * l + f l := by
  have h1 : ∀ j < K, f j ≤ (if j < l then 4 else if j = l then f l else 0) := by
    intro j hj
    split_ifs with hlt heq
    · exact hbefore j hlt
    · subst heq; exact Nat.le_refl _
    · rw [hafter j (by omega) hj]
  have hle := list_sum_map_le_bound f _ h1
  have hval : ∀ n, l < n → ((List.range n).map (fun j => if j < l then 4 else if j = l then f l else 0)).sum = 4 * l + f l := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      by_cases hlm : l < m
      · rw [ih hlm, if_neg (by omega), if_neg (by omega), Nat.add_zero]
      · have heq : m = l := by omega
        subst heq
        rw [if_neg (by omega), if_pos rfl]
        have hpre : (List.range m).map (fun j => if j < m then 4 else if j = m then f m else 0) =
            (List.range m).map (fun _ => 4) :=
          List.map_congr_left fun j hj => by simp [List.mem_range.mp hj]
        rw [hpre, list_sum_range_const]; omega
  rw [hval K hl] at hle; exact hle

private theorem pushDelivSum_le_at {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {l : Nat} (hl : l < K) (hle : g.pEmit r ≤ l * 27 + 10) :
    g.pushDelivCnt r ≤ 4 * l +
      b2n (g.deliv (.data l r 0)) + b2n (g.deliv (.data l r 1)) +
      b2n (g.deliv (.data l r 2)) + b2n (g.deliv (.data l r 3)) := by
  rw [inv.pushDelivEq r]
  have h := list_sum_split_at (K := K) (l := l) hl
    (fun j => b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
              b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3)))
    (fun j _ => by simp [b2n]; split_ifs <;> omega)
    (fun j hlj hjK => by
      have hnd : ∀ d : Fin 4, g.deliv (.data j r d) = false := fun d => by
        cases hd : g.deliv (.data j r d) with
        | false => rfl
        | true =>
          have hi := (inv.delivAt (.data j r d) hd).2.1
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep,
            Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi
          fin_cases d <;> simp [nodeOf, localRankOf] at hi <;> omega
      simp [hnd, b2n])
  dsimp only [pushDelivSum] at h ⊢
  omega

private theorem fwdDelivSum_le_at {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {rl : Fin 4} {l : Nat} (hl : l < K) (hle : g.mEmit rl ≤ l * 61 + 40) :
    let s0 := rankOf 0 (localRankOf rl)
    let s1 := rankOf 1 (localRankOf rl)
    let d0 := rankOf (nodeOf rl) 0
    let d1 := rankOf (nodeOf rl) 1
    g.fwdDelivCnt rl ≤ 4 * l +
      b2n (g.deliv (.fwd l s0 d0)) + b2n (g.deliv (.fwd l s1 d0)) +
      b2n (g.deliv (.fwd l s0 d1)) + b2n (g.deliv (.fwd l s1 d1)) := by
  rw [inv.fwdDelivEq rl]
  have h := list_sum_split_at (K := K) (l := l) hl
    (fun j => b2n (g.deliv (.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
              b2n (g.deliv (.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
              b2n (g.deliv (.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1))) +
              b2n (g.deliv (.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1))))
    (fun j _ => by simp [b2n]; split_ifs <;> omega)
    (fun j hlj hjK => by
      have hnd : ∀ sn dLr : Fin 2, g.deliv (.fwd j (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = false := by
        intro sn dLr
        cases hd : g.deliv (.fwd j (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) with
        | false => rfl
        | true =>
          have hi := (inv.delivAt _ hd).2.1
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, relayOf,
            nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ↓reduceIte, decide_eq_true_eq] at hi
          fin_cases sn <;> fin_cases dLr <;> simp at hi <;> omega
      simp [hnd, b2n])
  dsimp only [fwdDelivSum] at h ⊢
  omega

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (a : Agent) (e : Event)
    (c : Counter) :
    Counter.value init (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem foldl_put_other (w : CellWrites) (xs : List (Addr × MemCell)) (m : DistState)
    {q : Addr} (hnot : ∀ pair ∈ xs, pair.1 ≠ q) :
    (xs.foldl (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) m).cell q = m.cell q := by
  induction xs generalizing m with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [ih (w.put m hd.1 hd.2) (fun pair hp => hnot pair (List.mem_cons_of_mem _ hp))]
    exact w.read_other m hd.1 q hd.2 (Ne.symm (hnot hd List.mem_cons_self))

private theorem foldl_put_mem_nodup (w : CellWrites) (xs : List (Addr × MemCell)) (m : DistState)
    (hnd : (xs.map Prod.fst).Nodup) {p0 : Addr} {v0 : MemCell} (hmem : (p0, v0) ∈ xs) :
    (xs.foldl (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) m).cell p0 = v0 := by
  induction xs generalizing m with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with rfl | htl
    · rw [foldl_put_other w tl _ (fun pair hp heq => hnd.1 (by rw [← heq]; exact List.mem_map.mpr ⟨pair, hp, rfl⟩))]
      exact w.read_same m p0 v0
    · exact ih (w.put m hd.1 hd.2) hnd.2 htl

private theorem zip_map_mem {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α) {a : α}
    (ha : a ∈ xs) : (f a, g a) ∈ (xs.map f).zip (xs.map g) := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    rcases List.mem_cons.mp ha with rfl | htl
    · simp
    · exact List.mem_cons_of_mem _ (ih htl)

private theorem zip_map_fst {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α) :
    ((xs.map f).zip (xs.map g)).map Prod.fst = xs.map f := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem zip_map_mem_elim {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α)
    {pair : β × γ} (hp : pair ∈ (xs.map f).zip (xs.map g)) :
    ∃ a ∈ xs, pair = (f a, g a) := by
  induction xs with
  | nil => simp at hp
  | cons x xs ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
    rcases hp with rfl | htl
    · exact ⟨x, List.mem_cons_self, rfl⟩
    · obtain ⟨a, ha, rfl⟩ := ih htl
      exact ⟨a, List.mem_cons_of_mem _ ha, rfl⟩

/-! ### Step-by-step preservation of `FwdInv` (`fwdInv_run`) -/

private theorem fwdInv_init (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {init : DistState} (hinit : ValidInit p init) :
    FwdInv K reach p w init Ghost.init ((multiForwardingLaunch K reach p w).initial init) where
  mBounds _ := by simp [Ghost.init]
  pBounds _ := by simp [Ghost.init]
  pcMeta r := Or.inl ⟨rfl, by simp [Launch.initial, fwdLaunch, Ghost.init]⟩
  pcPush r := Or.inl ⟨rfl, by simp [Launch.initial, fwdLaunch, Ghost.init]⟩
  pcNone a ha := by simp [Launch.initial, fwdLaunch, ha]
  mSegAt _ _ hk := by simp [Ghost.init] at hk
  mEmitAt _ _ hk := by simp [Ghost.init] at hk
  pSegAt _ _ hk := by simp [Ghost.init] at hk
  pEmitAt _ _ hk := by simp [Ghost.init] at hk
  delivAt _ hd := by simp [Ghost.init] at hd
  mMono _ := ⟨fun _ hk => by simp [Ghost.init] at hk, fun _ hk => by simp [Ghost.init] at hk⟩
  pMono _ := ⟨fun _ hk => by simp [Ghost.init] at hk, fun _ hk => by simp [Ghost.init] at hk⟩
  histExhaust _ _ hx := by simp [Launch.initial] at hx
  pendingAll _ ho := by simp [Launch.initial] at ho
  pendingOfTag tag _ hi _ := by
    simp [Ghost.tagInit, Ghost.init] at hi
  pendingNodup _ _ _ _ _ h := by simp [Launch.initial] at h
  cntPeBar := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdLaunch, peBar, Ghost.peBarCount, Ghost.init, metaPeArr]
  cntIntraBar _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdLaunch, intraBar, Ghost.intraBarCount, Ghost.init, metaIntraArr]
  cntGridBar _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdLaunch, gridBar, Ghost.gridBarCount, Ghost.init, metaGridArr, pushGridArr]
  cntPushDeliv _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdLaunch, Ghost.init]
  cntFwdDeliv _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdLaunch, Ghost.init]
  metaDelivEq _ _ _ := ⟨Nat.zero_le _, fun _ _ => by simp [Ghost.init]⟩
  pushDelivEq _ := by
    simp only [Ghost.init, pushDelivSum, b2n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [list_sum_range_const]; simp
  fwdDelivEq _ := by
    simp only [Ghost.init, fwdDelivSum, b2n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [list_sum_range_const]; simp
  ordPeOpen _ _ _ h := by simp [Ghost.init] at h
  ordPeClose _ _ _ h := by simp [Ghost.init] at h
  ordGr1M _ _ h := by simp [Ghost.init] at h
  ordGr1P _ _ h := by simp [Ghost.init] at h
  ordGr2M _ _ h := by simp [Ghost.init] at h
  ordGr2P _ _ h := by simp [Ghost.init] at h
  ordGr3M _ _ h := by simp [Ghost.init] at h
  ordGr3P _ _ h := by simp [Ghost.init] at h
  ordMetaWait _ _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet0 _ _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet1 _ _ _ _ h := by simp [Ghost.init] at h
  ordRelayWait _ _ _ h := by simp [Ghost.init] at h
  ordFwdQuiet0 _ _ _ h := by simp [Ghost.init] at h
  ordFwdQuiet1 _ _ _ h := by simp [Ghost.init] at h
  ordFwdWait _ _ _ h := by simp [Ghost.init] at h
  ordPushFwdWait _ _ _ h := by simp [Ghost.init] at h
  ordPushMetaWait _ _ _ _ h := by simp [Ghost.init] at h
  sigLockstep r idx := by
    unfold sigWriteCnt sigZeroCnt
    simp only [Ghost.init, Nat.zero_div, Nat.zero_mod, Nat.not_lt_zero, ↓reduceIte, Nat.add_zero,
      relayBumpCnt, fwdBumpCnt]
    split_ifs <;> omega
  memSig r idx := by simp [Launch.initial, Ghost.init, sigZeroCnt]
  memInSplits s0 d := hinit s0 d
  memInput _ _ := rfl
  memPerNodeOff _ _ h := by simp [Ghost.init] at h
  memInOff _ _ h := by simp [Ghost.init] at h
  memRecvSplits _ _ _ h := by simp [Ghost.init] at h
  memRecvOffsets _ _ _ h := by simp [Ghost.init] at h
  memOutSplits _ _ h := by simp [Ghost.init] at h
  memOutOff _ _ h := by simp [Ghost.init] at h
  memRelayData _ _ _ _ _ h := by simp [Ghost.init] at h
  memRecvData _ _ _ _ _ h := by simp [Ghost.init] at h
  memOutputData _ _ _ _ h := by rcases h with ⟨_, h⟩ | ⟨_, h⟩ <;> simp [Ghost.init] at h
  memFrame _ _ := rfl

private theorem metaRepStep_seg_reads_writes_const (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61)
    (σ₁ σ₂ : DistState) :
    (metaRepStep p r l s).seg.reads σ₁ = (metaRepStep p r l s).seg.reads σ₂ ∧
    (metaRepStep p r l s).seg.writes σ₁ = (metaRepStep p r l s).seg.writes σ₂ := by
  generalize hst : metaRepStep p r l s = st
  unfold metaRepStep metaFlagStep at hst
  cases hk : metaStepKind s <;> rw [hk] at hst <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp [mkStep, idleSeg, buildMetaSeg, computeOutMetaSeg, localCopySeg]

private theorem pushRepStep_seg_reads_writes_const (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    (σ₁ σ₂ : DistState) :
    (pushRepStep p r l s).seg.reads σ₁ = (pushRepStep p r l s).seg.reads σ₂ ∧
    (pushRepStep p r l s).seg.writes σ₁ = (pushRepStep p r l s).seg.writes σ₂ := by
  generalize hst : pushRepStep p r l s = st
  unfold pushRepStep pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp [mkStep, idleSeg, readMetaForPushSeg, readOnlySeg, localCopySeg]

private theorem metaRepStep_seg_eq (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61) :
    (metaRepStep p r l s).seg =
      if s.val = 14 then buildMetaSeg r
      else if s.val = 32 then computeOutMetaSeg l r
      else if s.val = 56 then localCopySeg l p r 0
      else idleSeg (metaCta r) := by
  have hval := metaStepKind_stepVal s
  generalize hst : metaRepStep p r l s = st
  unfold metaRepStep metaFlagStep at hst
  cases hk : metaStepKind s <;> rw [hk] at hst hval <;>
    simp only [MetaStepKind.stepVal] at hval <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp only [mkStep, FwdFlags.repaired] <;>
    (try split_ifs at hval) <;>
    split_ifs <;> first | omega | rfl

private theorem pushRepStep_seg_eq (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushRepStep p r l s).seg =
      if s.val = 2 then readMetaForPushSeg r (rankOf 0 0)
      else if s.val = 3 then readMetaForPushSeg r (rankOf 0 1)
      else if s.val = 7 then readMetaForPushSeg r (rankOf 1 0)
      else if s.val = 8 then readMetaForPushSeg r (rankOf 1 1)
      else if s.val = 24 then localCopySeg l p r 1
      else idleSeg (pushCta r) := by
  have hval := pushStepKind_stepVal s
  generalize hst : pushRepStep p r l s = st
  unfold pushRepStep pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst hval <;>
    simp only [PushStepKind.stepVal] at hval <;> dsimp only at hst
  case dataPut tn dLr =>
    subst hst; fin_cases tn <;> fin_cases dLr <;> simp at hval ⊢ <;> split_ifs <;> first | omega | rfl
  all_goals
    (try split_ifs at hst) <;> subst hst <;>
    simp only [mkStep, FwdFlags.repaired] <;>
    (try split_ifs at hval) <;>
    split_ifs <;> first | omega | rfl

private theorem or5_last {A B C D E : Prop} (e : E) : A ∨ B ∨ C ∨ D ∨ E := by
  tauto

private theorem mem_frame_preserve_meta {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (pc : Nat) (hseg : (metaRepStep p r (pc / 61) ⟨pc % 61, Nat.mod_lt _ (by decide)⟩).seg.run s.mem = some mem)
    (hpc : pc < K * 61) (hemEq : g.mEmit r = pc) :
    (∀ r' idx, mem.cell (sigCellOf r' idx) = s.mem.cell (sigCellOf r' idx)) ∧
    (∀ s0 d, mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)) ∧
    (∀ s0 idx, mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)) ∧
    (∀ r' d, (r' = r ∧ pc % 61 = 14) ∨ 14 < g.mSeg r' →
      mem.cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d)) ∧
    (∀ r' d, (r' = r ∧ pc % 61 = 14) ∨ 14 < g.mSeg r' →
      mem.cell (inOffCell r' d) = .of .nat (p.sendOffset r' d)) ∧
    (∀ l d s0, g.deliv (.split l s0 d) = true → mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)) ∧
    (∀ l d s0, g.deliv (.offset l s0 d) = true → mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)) ∧
    (∀ d s0, (d = r ∧ pc % 61 = 32 ∧ g.mEmit r = pc) ∨ 32 < g.mSeg d →
      mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)) ∧
    (∀ d s0, (d = r ∧ pc % 61 = 32 ∧ g.mEmit r = pc) ∨ 32 < g.mSeg d →
      mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.data l s0 d) = true →
      mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.fwd l s0 d) = true →
      mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ s0 d k, k < p.count s0 d * p.H →
      ((localRankOf s0 = 0 ∧ ((d = r ∧ pc % 61 = 56 ∧ g.mEmit r = pc) ∨ 56 < g.mSeg d)) ∨
       (localRankOf s0 = 1 ∧ 24 < g.pSeg d)) →
      mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ q, ¬ WrittenCell K p q → mem.cell q = init.cell q) := by
  rw [metaRepStep_seg_eq] at hseg
  by_cases h14 : pc % 61 = 14
  · simp only [h14, ↓reduceIte, buildMetaSeg, Option.some.injEq] at hseg; subst hseg
    have hnf : ∀ q, q ∉ buildMetaWrites r → (buildMetaState r s.mem).cell q = s.mem.cell q :=
      fun q hq => buildMetaState_frame r s.mem hq
    refine ⟨fun r' idx => hnf _ (by rintro ⟨d, h | h⟩ <;> (unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, perNodeOffCell, inOffCell] at h)),
      fun s0 d => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inSplitsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memInSplits s0 d,
      fun s0 idx => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inputCell, perNodeOffCell, inOffCell] at h)]; exact inv.memInput s0 idx,
      fun r' d h => by
        by_cases hr : r' = r
        · subst hr; exact buildMetaState_perNodeOff p r' d s.mem (inv.memInSplits r')
        · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, inOffCell] at h'; exact hr (Fin.ext h'.1))]
          rcases h with ⟨h1, _⟩ | h2
          · exact absurd h1 hr
          · exact inv.memPerNodeOff r' d h2,
      fun r' d h => by
        by_cases hr : r' = r
        · subst hr; exact buildMetaState_inOff p r' d s.mem (inv.memInSplits r')
        · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, inOffCell] at h'; exact hr (Fin.ext h'.1))]
          rcases h with ⟨h1, _⟩ | h2
          · exact absurd h1 hr
          · exact inv.memInOff r' d h2,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvSplitsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvSplits l d s0 hd,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvOffsetsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
      fun d s0 h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, perNodeOffCell, inOffCell] at h')]
        rcases h with ⟨_, h32, _⟩ | h2
        · omega
        · exact inv.memOutSplits d s0 h2,
      fun d s0 h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outOffCell, perNodeOffCell, inOffCell] at h')]
        rcases h with ⟨_, h32, _⟩ | h2
        · omega
        · exact inv.memOutOff d s0 h2,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.relayDataCell, relayCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.recvDataCell, recvCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
      fun s0 d k hk h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [Params.outputDataCell, outputCell, perNodeOffCell, inOffCell] at h')]
        apply inv.memOutputData s0 d k hk
        rcases h with ⟨h0, ⟨_, h46, _⟩ | h2⟩ | h1
        · omega
        · exact Or.inl ⟨h0, h2⟩
        · exact Or.inr h1,
      fun q hq => by
        rw [hnf _ (by rintro ⟨d, h | h⟩ <;> exact hq (Or.inl ⟨r, d, by simp [h]⟩))]
        exact inv.memFrame q hq⟩
  · by_cases h32 : pc % 61 = 32
    · rw [if_neg h14, if_pos h32] at hseg
      simp only [computeOutMetaSeg, Option.some.injEq] at hseg; subst hseg
      have hnf : ∀ q, q ∉ computeOutMetaWrites r → (computeOutMetaState (pc / 61) r s.mem).cell q = s.mem.cell q :=
        fun q hq => computeOutMetaState_frame (pc / 61) r s.mem hq
      have hrecv : g.mEmit r = pc → ∀ s0 : Fin 4, s.mem.cell (recvSplitsCell (pc / 61) r s0) = .of .nat (p.count s0 r) := by
        intro hem s0
        have hlt : (pc / 61) * 61 + 24 + 2 * s0.val + (0 : Fin 2).val < g.mEmit r := by omega
        have hd := (inv.ordMetaWait (pc / 61) r s0 0 hlt).1
        exact inv.memRecvSplits (pc / 61) r s0 (by simpa [metaTag] using hd)
      refine ⟨fun r' idx => hnf _ (by rintro ⟨d, h | h⟩ <;> (unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, outSplitsCell, outOffCell] at h)),
        fun s0 d => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inSplitsCell, outSplitsCell, outOffCell] at h)]; exact inv.memInSplits s0 d,
        fun s0 idx => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inputCell, outSplitsCell, outOffCell] at h)]; exact inv.memInput s0 idx,
        fun r' d h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, outSplitsCell, outOffCell] at h')]
          rcases h with ⟨_, h14'⟩ | h2
          · omega
          · exact inv.memPerNodeOff r' d h2,
        fun r' d h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [inOffCell, outSplitsCell, outOffCell] at h')]
          rcases h with ⟨_, h14'⟩ | h2
          · omega
          · exact inv.memInOff r' d h2,
        fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvSplitsCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvSplits l d s0 hd,
        fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvOffsetsCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
        fun d s0 h => by
          by_cases hd : d = r
          · subst hd
            rcases h with ⟨_, _, hem⟩ | h32'
            · exact computeOutMetaState_outSplits (pc / 61) p d s0 s.mem (hrecv hem)
            · have hrec : ∀ k : Fin 4, s.mem.cell (recvSplitsCell (pc / 61) d k) = .of .nat (p.count k d) :=
                fun k => hrecv hemEq k
              exact computeOutMetaState_outSplits (pc / 61) p d s0 s.mem hrec
          · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, outOffCell] at h'; exact hd (Fin.ext h'.1))]
            rcases h with ⟨h1, _⟩ | h2
            · exact absurd h1 hd
            · exact inv.memOutSplits d s0 h2,
        fun d s0 h => by
          by_cases hd : d = r
          · subst hd
            rcases h with ⟨_, _, hem⟩ | h32'
            · exact computeOutMetaState_outOff (pc / 61) p d s0 s.mem (hrecv hem)
            · have hrec : ∀ k : Fin 4, s.mem.cell (recvSplitsCell (pc / 61) d k) = .of .nat (p.count k d) :=
                fun k => hrecv hemEq k
              exact computeOutMetaState_outOff (pc / 61) p d s0 s.mem hrec
          · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, outOffCell] at h'; exact hd (Fin.ext h'.1))]
            rcases h with ⟨h1, _⟩ | h2
            · exact absurd h1 hd
            · exact inv.memOutOff d s0 h2,
        fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
        fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.recvDataCell, recvCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
        fun s0 d k hk h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [Params.outputDataCell, outputCell, outSplitsCell, outOffCell] at h')]
          apply inv.memOutputData s0 d k hk
          rcases h with ⟨h0, ⟨_, h48, _⟩ | h2⟩ | h1
          · omega
          · exact Or.inl ⟨h0, h2⟩
          · exact Or.inr h1,
        fun q hq => by
          rw [hnf _ (by rintro ⟨d, h | h⟩ <;> exact hq (Or.inl ⟨r, d, by simp [h]⟩))]
          exact inv.memFrame q hq⟩
    · by_cases h48 : pc % 61 = 56
      · rw [if_neg h14, if_neg h32, if_pos h48] at hseg
        simp only [localCopySeg, Option.some.injEq] at hseg; subst hseg
        have hnf : ∀ q, q ∉ localCopyWrites p r 0 → (localCopyState (pc / 61) p r 0 s.mem).cell q = s.mem.cell q :=
          fun q hq => localCopyState_frame (pc / 61) p r 0 s.mem hq
        have hfwd0 : g.mEmit r = pc → ∀ sn : Fin 2, g.deliv (.fwd (pc / 61) (rankOf sn 0) r) = true := by
          intro hem sn
          have hw : (pc / 61) * 61 + 46 + (0 : Fin 2).val < g.mEmit r := by omega
          have hrl := inv.ordFwdWait (pc / 61) r 0 hw
          dsimp only at hrl
          have hrlEq : rankOf (nodeOf r) 0 = relayOf (rankOf sn 0) (nodeOf r) := by simp [relayOf]
          rcases fin2_cases (localRankOf r) with hlr | hlr
          · simp only [hlr, ↓reduceIte] at hrl
            have hq := (inv.ordFwdQuiet0 (pc / 61) (rankOf (nodeOf r) 0) sn (by omega)).1
            simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
          · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrl
            have hq := (inv.ordFwdQuiet1 (pc / 61) (rankOf (nodeOf r) 0) sn (by omega)).1
            simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
        refine ⟨fun r' idx => hnf _ (by rintro ⟨sn, k, _, h⟩; unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, Params.outputDataCell, outputCell] at h),
          fun s0 d => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInSplits s0 d,
          fun s0 idx => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inputCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInput s0 idx,
          fun r' d h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [perNodeOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h14'⟩ | h2
            · omega
            · exact inv.memPerNodeOff r' d h2,
          fun r' d h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [inOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h14'⟩ | h2
            · omega
            · exact inv.memInOff r' d h2,
          fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvSplits l d s0 hd,
          fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
          fun d s0 h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outSplitsCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h32', _⟩ | h2
            · omega
            · exact inv.memOutSplits d s0 h2,
          fun d s0 h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h32', _⟩ | h2
            · omega
            · exact inv.memOutOff d s0 h2,
          fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
          fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
          fun s0 d k hk h => by
            by_cases hmem : p.outputDataCell s0 d k ∈ localCopyWrites p r 0
            · rcases hmem with ⟨sn, k', hk', heq⟩
              have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk | succ _ => omega
              obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk' heq
              rw [localCopyState_output (pc / 61) p d sn 0 s.mem hk]
              exact inv.memRecvData (pc / 61) (rankOf sn 0) d k hk (hfwd0 hemEq sn)
            · rw [hnf _ hmem]
              apply inv.memOutputData s0 d k hk
              rcases h with ⟨h0, ⟨rfl, _, hem⟩ | h2⟩ | h1
              · exfalso; apply hmem
                refine ⟨nodeOf s0, k, ?_, ?_⟩
                · simpa [← h0, rankOf_node_local] using hk
                · simp [← h0, rankOf_node_local]
              · exact Or.inl ⟨h0, h2⟩
              · exact Or.inr h1,
          fun q hq => by
            rw [hnf _ (by rintro ⟨sn, k, hk, rfl⟩; exact hq (or5_last ⟨rankOf sn 0, r, k, hk, rfl⟩))]
            exact inv.memFrame q hq⟩
      · rw [if_neg h14, if_neg h32, if_neg h48] at hseg
        simp only [idleSeg, Option.some.injEq] at hseg; subst hseg
        refine ⟨fun _ _ => rfl, inv.memInSplits, inv.memInput,
          fun r' d h => inv.memPerNodeOff r' d (h.elim (fun ⟨_, h'⟩ => absurd h' h14) id),
          fun r' d h => inv.memInOff r' d (h.elim (fun ⟨_, h'⟩ => absurd h' h14) id),
          inv.memRecvSplits, inv.memRecvOffsets,
          fun d s0 h => inv.memOutSplits d s0 (h.elim (fun ⟨_, h', _⟩ => absurd h' h32) id),
          fun d s0 h => inv.memOutOff d s0 (h.elim (fun ⟨_, h', _⟩ => absurd h' h32) id),
          inv.memRelayData, inv.memRecvData,
          fun s0 d k hk h => inv.memOutputData s0 d k hk (by
            rcases h with ⟨h0, ⟨_, h', _⟩ | h2⟩ | h1
            · exact absurd h' h48
            · exact Or.inl ⟨h0, h2⟩
            · exact Or.inr h1),
          inv.memFrame⟩

private theorem mem_frame_preserve_push {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (pc : Nat) (hseg : (pushRepStep p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩).seg.run s.mem = some mem)
    (hpc : pc < K * 27) (hem : g.pEmit r = pc) :
    (∀ r' idx, mem.cell (sigCellOf r' idx) = s.mem.cell (sigCellOf r' idx)) ∧
    (∀ s0 d, mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)) ∧
    (∀ s0 idx, mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)) ∧
    (∀ r' d, 14 < g.mSeg r' → mem.cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d)) ∧
    (∀ r' d, 14 < g.mSeg r' → mem.cell (inOffCell r' d) = .of .nat (p.sendOffset r' d)) ∧
    (∀ l d s0, g.deliv (.split l s0 d) = true → mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)) ∧
    (∀ l d s0, g.deliv (.offset l s0 d) = true → mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)) ∧
    (∀ d s0, 32 < g.mSeg d → mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)) ∧
    (∀ d s0, 32 < g.mSeg d → mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.data l s0 d) = true →
      mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.fwd l s0 d) = true →
      mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ s0 d k, k < p.count s0 d * p.H →
      ((localRankOf s0 = 0 ∧ 56 < g.mSeg d) ∨
       (localRankOf s0 = 1 ∧ ((d = r ∧ pc % 27 = 24) ∨ 24 < g.pSeg d))) →
      mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ q, ¬ WrittenCell K p q → mem.cell q = init.cell q) := by
  rw [pushRepStep_seg_eq] at hseg
  by_cases h16 : pc % 27 = 24
  · simp only [h16, ↓reduceIte, show (24 : Nat) ≠ 2 by decide, show (24 : Nat) ≠ 3 by decide,
      show (24 : Nat) ≠ 7 by decide, show (24 : Nat) ≠ 8 by decide, localCopySeg, Option.some.injEq] at hseg
    subst hseg
    have hnf : ∀ q, q ∉ localCopyWrites p r 1 → (localCopyState (pc / 27) p r 1 s.mem).cell q = s.mem.cell q :=
      fun q hq => localCopyState_frame (pc / 27) p r 1 s.mem hq
    have hfwd1 : ∀ sn : Fin 2, g.deliv (.fwd (pc / 27) (rankOf sn 1) r) = true := by
      intro sn
      have hw : (pc / 27) * 27 + 14 + (1 : Fin 2).val < g.pEmit r := by omega
      have hrl := inv.ordPushFwdWait (pc / 27) r 1 hw
      dsimp only at hrl
      rcases fin2_cases (localRankOf r) with hlr | hlr
      · simp only [hlr, ↓reduceIte] at hrl
        have hq := (inv.ordFwdQuiet0 (pc / 27) (rankOf (nodeOf r) 1) sn (by omega)).1
        simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
      · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrl
        have hq := (inv.ordFwdQuiet1 (pc / 27) (rankOf (nodeOf r) 1) sn (by omega)).1
        simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
    refine ⟨fun r' idx => hnf _ (by rintro ⟨sn, k, _, h⟩; unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, Params.outputDataCell, outputCell] at h),
      fun s0 d => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInSplits s0 d,
      fun s0 idx => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inputCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInput s0 idx,
      fun r' d h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [perNodeOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memPerNodeOff r' d h,
      fun r' d h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [inOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memInOff r' d h,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvSplits l d s0 hd,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
      fun d s0 h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outSplitsCell, Params.outputDataCell, outputCell] at h')]; exact inv.memOutSplits d s0 h,
      fun d s0 h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memOutOff d s0 h,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
      fun s0 d k hk h => by
        by_cases hmem : p.outputDataCell s0 d k ∈ localCopyWrites p r 1
        · rcases hmem with ⟨sn, k', hk', heq⟩
          have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk | succ _ => omega
          obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk' heq
          rw [localCopyState_output (pc / 27) p d sn 1 s.mem hk]
          exact inv.memRecvData (pc / 27) (rankOf sn 1) d k hk (hfwd1 sn)
        · rw [hnf _ hmem]
          apply inv.memOutputData s0 d k hk
          rcases h with h0 | ⟨h1, ⟨rfl, _⟩ | h2⟩
          · exact Or.inl h0
          · exfalso; apply hmem
            refine ⟨nodeOf s0, k, ?_, ?_⟩
            · simpa [← h1, rankOf_node_local] using hk
            · simp [← h1, rankOf_node_local]
          · exact Or.inr ⟨h1, h2⟩,
      fun q hq => by
        rw [hnf _ (by rintro ⟨sn, k, hk, rfl⟩; exact hq (or5_last ⟨rankOf sn 1, r, k, hk, rfl⟩))]
        exact inv.memFrame q hq⟩
  · have hmemEq : mem = s.mem := by
      split_ifs at hseg <;> simp [readMetaForPushSeg, readOnlySeg, idleSeg] at hseg <;> exact hseg.symm
    subst hmemEq
    refine ⟨fun _ _ => rfl, inv.memInSplits, inv.memInput, inv.memPerNodeOff, inv.memInOff,
      inv.memRecvSplits, inv.memRecvOffsets, inv.memOutSplits, inv.memOutOff,
      inv.memRelayData, inv.memRecvData,
      fun s0 d k hk h => inv.memOutputData s0 d k hk (by
        rcases h with h0 | ⟨h1, ⟨_, h'⟩ | h2⟩
        · exact Or.inl h0
        · exact absurd h' h16
        · exact Or.inr ⟨h1, h2⟩),
      inv.memFrame⟩

private theorem fwdInv_step_segment {K reach p w init g s u a pc seg mem}
    (inv : FwdInv K reach p w init g s)
    (atPC : s.pc a = some (.ready pc))
    (hcode : seg = ((multiForwardingLaunch K reach p w).program a).segment pc)
    (hrun : seg.run s.mem = some mem)
    (hu : u = { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((multiForwardingLaunch K reach p w).program a).next pc s.mem).cursor }) :
    ∃ g', FwdInv K reach p w init g' u := by
  subst hu
  cases hr : agentRole a with
  | none => rw [inv.pcNone a hr] at atPC; cases atPC
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hpcEq : pc = g.mEmit r ∧ g.mSeg r = g.mEmit r := by
        rcases inv.pcMeta r with ⟨h1, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩
        · rw [h2] at atPC; cases atPC; exact ⟨rfl, h1⟩
        · rw [h2] at atPC; cases atPC
        · rw [h2] at atPC; cases atPC
      obtain ⟨rfl, hsegEq⟩ := hpcEq
      have htrEq : ({ s with
          mem := mem
          history := s.history ++ [.segment (metaCta r) (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc (metaCta r) (((multiForwardingLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      let g' : Ghost := { g with
        mSeg := Function.update g.mSeg r (g.mSeg r + 1)
        mSegIdx := Function.update g.mSegIdx r (Function.update (g.mSegIdx r) (g.mSeg r) s.history.length) }
      refine ⟨g', ?_⟩
      by_cases hlt : g.mEmit r < K * 61
      · have hplanAt : (planOf K .repaired p (metaCta r))[g.mEmit r]? =
            some (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩) := by
          simp only [planOf, agentRole_metaCta, metaPlan_getElem?, hlt, ↓reduceIte, metaFlagStep_repaired]
        have hsegDef : seg = (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).seg := by
          simpa [fwdLaunch, hplanAt] using hcode
        subst hsegDef
        have hmemP := mem_frame_preserve_meta inv r (g.mEmit r) hrun hlt rfl
        refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, ?_, hmemP.2.1, hmemP.2.2.1, ?_, ?_, hmemP.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.1, ?_, ?_, hmemP.2.2.2.2.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.2.2.2.2.1, ?_, hmemP.2.2.2.2.2.2.2.2.2.2.2.2⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; have := inv.mBounds r'; omega
          · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
        · intro r'; by_cases h : r' = r
          · subst h; right; left
            refine ⟨hlt, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
            exact inv.pcMeta r'
        · intro r'; simp only [g', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'
            simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.mSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              refine ⟨by omega, _, _, hist_getElem?_append_self, Or.inl ⟨by omega, ?_, ?_⟩⟩
              · rw [hsegEq]; exact (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1
              · rw [hsegEq]; exact (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k (by omega)
              refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
              rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
              · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                  (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
              · exact Or.inr hEnd
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
            refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
            rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
            · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
            · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
          refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], ?_⟩
          rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
          · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
              (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
          · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.mSeg r'
              · rw [hkn, Function.update_self]; exact (inv.mEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.mMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
        · exact inv.pMono
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | h | h | h | h
            · left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.mSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; left; refine ⟨r, g.mSeg r, by simp [g'], by simp [g']⟩
        · exact inv.pendingAll
        · exact inv.pendingOfTag
        · exact inv.pendingNodup
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' idx; rw [hmemP.1]; exact inv.memSig r' idx
        · intro r' d h
          apply hmemP.2.2.2.1 r' d
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg r' = 14
            · left; exact ⟨rfl, by omega⟩
            · right; omega
          · simp only [g', Function.update_of_ne hr'] at h; exact Or.inr h
        · intro r' d h
          apply hmemP.2.2.2.2.1 r' d
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg r' = 14
            · left; exact ⟨rfl, by omega⟩
            · right; omega
          · simp only [g', Function.update_of_ne hr'] at h; exact Or.inr h
        · intro d s0 h
          apply hmemP.2.2.2.2.2.2.2.1 d s0
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg d = 32
            · left; exact ⟨rfl, by omega, rfl⟩
            · right; omega
          · simp only [g', Function.update_of_ne hd] at h; exact Or.inr h
        · intro d s0 h
          apply hmemP.2.2.2.2.2.2.2.2.1 d s0
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg d = 32
            · left; exact ⟨rfl, by omega, rfl⟩
            · right; omega
          · simp only [g', Function.update_of_ne hd] at h; exact Or.inr h
        · intro s0 d k hk h
          apply hmemP.2.2.2.2.2.2.2.2.2.2.2.1 s0 d k hk
          rcases h with ⟨h0, hm⟩ | h1
          · left; refine ⟨h0, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hm
              by_cases heq : g.mSeg d = 56
              · left; exact ⟨rfl, by omega, rfl⟩
              · right; omega
            · simp only [g', Function.update_of_ne hd] at hm; exact Or.inr hm
          · exact Or.inr h1
      · -- Final finish segment (`g.mEmit r = K * 61`, `seg = idleSeg`)
        have heqK : g.mEmit r = K * 61 := by have := (inv.mBounds r).2.2; omega
        have hplanAt : (planOf K .repaired p (metaCta r))[g.mEmit r]? = none := by
          simp [planOf, metaPlan_getElem?, heqK]
        have hsegDef : seg = idleSeg (metaCta r) := by simpa [fwdLaunch, hplanAt] using hcode
        subst hsegDef
        simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
        refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, inv.memSig, inv.memInSplits, inv.memInput, ?_, ?_,
          inv.memRecvSplits, inv.memRecvOffsets, ?_, ?_,
          inv.memRelayData, inv.memRecvData, ?_, inv.memFrame⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; omega
          · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
        · intro r'; by_cases h : r' = r
          · subst h; right; right
            refine ⟨heqK, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
            exact inv.pcMeta r'
        · intro r'; simp only [g', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.mSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              exact ⟨by omega, ∅, ∅, hist_getElem?_append_self, Or.inr ⟨by omega, rfl, rfl⟩⟩
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k (by omega)
              exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
            exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.mSeg r'
              · rw [hkn, Function.update_self]; exact (inv.mEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.mMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
        · exact inv.pMono
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | h | h | h | h
            · left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.mSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; left; refine ⟨r, g.mSeg r, by simp [g'], by simp [g']⟩
        · exact inv.pendingAll
        · exact inv.pendingOfTag
        · exact inv.pendingNodup
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' d h
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memPerNodeOff r' d (by omega)
          · simp only [g', Function.update_of_ne hr'] at h; exact inv.memPerNodeOff r' d h
        · intro r' d h
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memInOff r' d (by omega)
          · simp only [g', Function.update_of_ne hr'] at h; exact inv.memInOff r' d h
        · intro d s0 h
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memOutSplits d s0 (by omega)
          · simp only [g', Function.update_of_ne hd] at h; exact inv.memOutSplits d s0 h
        · intro d s0 h
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memOutOff d s0 (by omega)
          · simp only [g', Function.update_of_ne hd] at h; exact inv.memOutOff d s0 h
        · intro s0 d k hk h
          apply inv.memOutputData s0 d k hk
          rcases h with ⟨h0, hm⟩ | h1
          · left; refine ⟨h0, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hm
              have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
              omega
            · simp only [g', Function.update_of_ne hd] at hm; exact hm
          · exact Or.inr h1
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hpcEq : pc = g.pEmit r ∧ g.pSeg r = g.pEmit r := by
        rcases inv.pcPush r with ⟨h1, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩
        · rw [h2] at atPC; cases atPC; exact ⟨rfl, h1⟩
        · rw [h2] at atPC; cases atPC
        · rw [h2] at atPC; cases atPC
      obtain ⟨rfl, hsegEq⟩ := hpcEq
      have htrEq : ({ s with
          mem := mem
          history := s.history ++ [.segment (pushCta r) (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc (pushCta r) (((multiForwardingLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      let g' : Ghost := { g with
        pSeg := Function.update g.pSeg r (g.pSeg r + 1)
        pSegIdx := Function.update g.pSegIdx r (Function.update (g.pSegIdx r) (g.pSeg r) s.history.length) }
      refine ⟨g', ?_⟩
      by_cases hlt : g.pEmit r < K * 27
      · have hplanAt : (planOf K .repaired p (pushCta r))[g.pEmit r]? =
            some (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩) := by
          simp only [planOf, agentRole_pushCta, pushPlan_getElem?, hlt, ↓reduceIte, pushFlagStep_repaired]
        have hsegDef : seg = (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).seg := by
          simpa [fwdLaunch, hplanAt] using hcode
        subst hsegDef
        have hmemP := mem_frame_preserve_push inv r (g.pEmit r) hrun hlt rfl
        refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
          inv.pendingAll, inv.pendingOfTag, inv.pendingNodup,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, ?_, hmemP.2.1, hmemP.2.2.1, hmemP.2.2.2.1, hmemP.2.2.2.2.1,
          hmemP.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.2.2.2.1,
          ?_, hmemP.2.2.2.2.2.2.2.2.2.2.2.2⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; have := inv.pBounds r'; omega
          · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
        · intro r'; simp only [g', Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
        · intro r'; by_cases h : r' = r
          · subst h; right; left
            refine ⟨hlt, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
            exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
          refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], ?_⟩
          rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
          · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
              (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
          · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.pSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              refine ⟨by omega, _, _, hist_getElem?_append_self, Or.inl ⟨by omega, ?_, ?_⟩⟩
              · rw [hsegEq]; exact (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1
              · rw [hsegEq]; exact (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k (by omega)
              refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
              rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
              · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                  (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
              · exact Or.inr hEnd
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
            refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
            rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
            · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
            · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.pSeg r'
              · rw [hkn, Function.update_self]; exact (inv.pEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.pMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with h | h | ⟨r', k, hk, rfl⟩ | h | h
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · right; right; left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.pSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; right; right; left; refine ⟨r, g.pSeg r, by simp [g'], by simp [g']⟩
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' idx; rw [hmemP.1]; exact inv.memSig r' idx
        · intro s0 d k hk h
          apply hmemP.2.2.2.2.2.2.2.2.2.2.2.1 s0 d k hk
          rcases h with h0 | ⟨h1, hp⟩
          · exact Or.inl h0
          · right; refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hp
              by_cases heq : g.pSeg d = 24
              · left; exact ⟨rfl, by omega⟩
              · right; omega
            · simp only [g', Function.update_of_ne hd] at hp; exact Or.inr hp
      · -- Final finish segment on `pushCta r` (`g.pEmit r = K * 27`)
        have heqK : g.pEmit r = K * 27 := by have := (inv.pBounds r).2.2; omega
        have hplanAt : (planOf K .repaired p (pushCta r))[g.pEmit r]? = none := by
          simp [planOf, pushPlan_getElem?, heqK]
        have hsegDef : seg = idleSeg (pushCta r) := by simpa [fwdLaunch, hplanAt] using hcode
        subst hsegDef
        simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
        refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
          inv.pendingAll, inv.pendingOfTag, inv.pendingNodup,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, inv.memSig, inv.memInSplits, inv.memInput, inv.memPerNodeOff, inv.memInOff,
          inv.memRecvSplits, inv.memRecvOffsets, inv.memOutSplits, inv.memOutOff,
          inv.memRelayData, inv.memRecvData, ?_, inv.memFrame⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; omega
          · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
        · intro r'; simp only [g', Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
        · intro r'; by_cases h : r' = r
          · subst h; right; right
            refine ⟨heqK, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
            exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.pSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              exact ⟨by omega, ∅, ∅, hist_getElem?_append_self, Or.inr ⟨by omega, rfl, rfl⟩⟩
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k (by omega)
              exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
            exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.pSeg r'
              · rw [hkn, Function.update_self]; exact (inv.pEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.pMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with h | h | ⟨r', k, hk, rfl⟩ | h | h
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · right; right; left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.pSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; right; right; left; refine ⟨r, g.pSeg r, by simp [g'], by simp [g']⟩
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro s0 d k hk h
          apply inv.memOutputData s0 d k hk
          rcases h with h0 | ⟨h1, hp⟩
          · exact Or.inl h0
          · right; refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hp
              have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
              omega
            · simp only [g', Function.update_of_ne hd] at hp; exact hp

private def metaGhostNext (g : Ghost) (r : Fin 4) (histLen : Nat) : Ghost :=
  { g with
    mEmit := Function.update g.mEmit r (g.mEmit r + 1)
    mEmitIdx := Function.update g.mEmitIdx r (Function.update (g.mEmitIdx r) (g.mEmit r) histLen) }

private theorem mEmit_lt_metaGhostNext {g : Ghost} {r r' : Fin 4} {n k : Nat} (h : k < g.mEmit r') :
    k < (metaGhostNext g r n).mEmit r' := by
  by_cases hr : r' = r
  · subst hr; simp only [metaGhostNext, Function.update_self]; omega
  · simp only [metaGhostNext, Function.update_of_ne hr]; exact h

private def pushGhostNext (g : Ghost) (r : Fin 4) (histLen : Nat) : Ghost :=
  { g with
    pEmit := Function.update g.pEmit r (g.pEmit r + 1)
    pEmitIdx := Function.update g.pEmitIdx r (Function.update (g.pEmitIdx r) (g.pEmit r) histLen) }

private theorem meta_fire_cnts {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4) :
    let l := g.mEmit r / 61
    let sm : Fin 61 := ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
    let g' := metaGhostNext g r s.history.length
    Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaRepStep p r l sm).emit.event)]) peBar = g'.peBarCount ∧
    (∀ n : Fin 2, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaRepStep p r l sm).emit.event)]) (intraBar n) = g'.intraBarCount n) ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaRepStep p r l sm).emit.event)]) (gridBar r') = g'.gridBarCount r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaRepStep p r l sm).emit.event)]) (.delivered (pushCta r')) = g'.pushDelivCnt r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaRepStep p r l sm).emit.event)]) (.delivered (metaCta r')) = g'.fwdDelivCnt r') := by
  dsimp only
  set em := g.mEmit r
  set l := em / 61
  set sm : Fin 61 := ⟨em % 61, Nat.mod_lt _ (by decide)⟩
  set g' := metaGhostNext g r s.history.length
  have hpeUpd : g'.peBarCount = g.peBarCount + (if sm.val = 12 ∨ sm.val = 59 then 1 else 0) := by
    unfold Ghost.peBarCount
    have hstep : ∀ q : Fin 4, metaPeArr true (g'.mEmit q) =
        metaPeArr true (g.mEmit q) + (if q = r ∧ (sm.val = 12 ∨ sm.val = 59) then 1 else 0) := by
      intro q; by_cases h : q = r
      · subst h; simp only [g', metaGhostNext, Function.update_self, true_and]; exact metaPeArr_succ_true em
      · simp only [g', metaGhostNext, Function.update_of_ne h, h, false_and, ↓reduceIte, Nat.add_zero]
    rw [hstep 0, hstep 1, hstep 2, hstep 3]; fin_cases r <;> simp <;> omega
  have hintraUpd : ∀ n : Fin 2, g'.intraBarCount n = g.intraBarCount n +
      (if n = nodeOf r ∧ sm.val = 42 then 1 else 0) := by
    intro n; unfold Ghost.intraBarCount
    have hstep : ∀ q : Fin 4, metaIntraArr (g'.mEmit q) =
        metaIntraArr (g.mEmit q) + (if q = r ∧ sm.val = 42 then 1 else 0) := by
      intro q; by_cases h : q = r
      · subst h; simp only [g', metaGhostNext, Function.update_self, true_and]; exact metaIntraArr_succ em
      · simp only [g', metaGhostNext, Function.update_of_ne h, h, false_and, ↓reduceIte, Nat.add_zero]
    rw [hstep (rankOf n 0), hstep (rankOf n 1)]
    fin_cases n <;> fin_cases r <;> simp [rankOf, nodeOf] <;> omega
  have hgrUpd : ∀ r', g'.gridBarCount r' = g.gridBarCount r' +
      (if r' = r ∧ (sm.val = 14 ∨ sm.val = 44 ∨ sm.val = 57) then 1 else 0) := by
    intro r'; unfold Ghost.gridBarCount
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self, true_and]
      change metaGridArr (em + 1) + pushGridArr (g.pEmit r') = metaGridArr em + pushGridArr (g.pEmit r') + _
      rw [metaGridArr_succ em]; dsimp only [sm]; omega
    · simp only [g', metaGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [counter_value_append_one, inv.cntPeBar, hpeUpd]
    cases hb : (metaRepStep p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (sm.val = 12 ∨ sm.val = 59) := by
        rintro (h12 | h51)
        · have hsEq : sm = ⟨12, by decide⟩ := Fin.ext h12
          rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sm = ⟨59, by decide⟩ := Fin.ext h51
          rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp [hne]
    | some b =>
      by_cases hbc : b.counter = peBar
      · have hbar := metaFlagStep_bar_bump .repaired p r l sm (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨_, rfl, ⟨_, h12⟩ | h51⟩ | ⟨hne, _⟩ | ⟨hne, _⟩
        · simp [SignalOp.apply, h12]
        · simp [SignalOp.apply, h51]
        · exact absurd hne (peBar_ne_intraBar _)
        · exact absurd hne (peBar_ne_gridBar _)
      · have hne : ¬ (sm.val = 12 ∨ sm.val = 59) := by
          rintro (h12 | h51)
          · have hsEq : sm = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sm = ⟨59, by decide⟩ := Fin.ext h51
            rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp [hbc, hne]
  · intro n; rw [counter_value_append_one, inv.cntIntraBar n, hintraUpd n]
    cases hb : (metaRepStep p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (n = nodeOf r ∧ sm.val = 42) := by
        rintro ⟨_, h42⟩
        have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h42
        rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp [hne]
    | some b =>
      by_cases hbc : b.counter = intraBar n
      · have hbar := metaFlagStep_bar_bump .repaired p r l sm (c := intraBar n) (by simp [intraBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hne, _⟩ | ⟨hnEq, rfl, h42⟩ | ⟨hne, _⟩
        · exact absurd hne (peBar_ne_intraBar n).symm
        · have hn : n = nodeOf r := intraBar_inj hnEq
          simp [SignalOp.apply, hn, h42]
        · exact absurd hne (intraBar_ne_gridBar n r)
      · have hne : ¬ (n = nodeOf r ∧ sm.val = 42) := by
          rintro ⟨rfl, h42⟩
          have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h42
          rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
          subst hb; exact hbc rfl
        simp [hbc, hne]
  · intro r'; rw [counter_value_append_one, inv.cntGridBar r', hgrUpd r']
    cases hb : (metaRepStep p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (r' = r ∧ (sm.val = 14 ∨ sm.val = 44 ∨ sm.val = 57)) := by
        rintro ⟨_, h14 | h44 | h49⟩
        · have hsEq : sm = ⟨14, by decide⟩ := Fin.ext h14
          rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sm = ⟨44, by decide⟩ := Fin.ext h44
          rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h49
          rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp only [hne, ↓reduceIte, Nat.add_zero]
    | some b =>
      by_cases hbc : b.counter = gridBar r'
      · have hbar := metaFlagStep_bar_bump .repaired p r l sm (c := gridBar r') (by simp [gridBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hne, _⟩ | ⟨hne, _⟩ | ⟨hrEq, rfl, h14 | h44 | h49⟩
        · exact absurd hne (peBar_ne_gridBar r').symm
        · exact absurd hne (intraBar_ne_gridBar (nodeOf r) r').symm
        · simp [SignalOp.apply, gridBar_inj hrEq, h14]
        · simp [SignalOp.apply, gridBar_inj hrEq, h44]
        · simp [SignalOp.apply, gridBar_inj hrEq, h49]
      · have hne : ¬ (r' = r ∧ (sm.val = 14 ∨ sm.val = 44 ∨ sm.val = 57)) := by
          rintro ⟨rfl, h14 | h44 | h49⟩
          · have hsEq : sm = ⟨14, by decide⟩ := Fin.ext h14
            rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sm = ⟨44, by decide⟩ := Fin.ext h44
            rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h49
            rw [hsEq] at hb; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp only [hbc, ↓reduceIte, hne, Nat.add_zero]
  · intro r'; rw [counter_value_append_one, inv.cntPushDeliv r']
    unfold metaRepStep metaFlagStep; generalize metaStepKind sm = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', metaGhostNext]
  · intro r'; rw [counter_value_append_one, inv.cntFwdDeliv r']
    unfold metaRepStep metaFlagStep; generalize metaStepKind sm = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', metaGhostNext]

private theorem push_fire_cnts {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4) :
    let l := g.pEmit r / 27
    let sp : Fin 27 := ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
    let g' := pushGhostNext g r s.history.length
    Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) peBar = g'.peBarCount ∧
    (∀ n : Fin 2, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (intraBar n) = g'.intraBarCount n) ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (gridBar r') = g'.gridBarCount r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (.delivered (pushCta r')) = g'.pushDelivCnt r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (.delivered (metaCta r')) = g'.fwdDelivCnt r') := by
  dsimp only
  set em := g.pEmit r
  set l := em / 27
  set sp : Fin 27 := ⟨em % 27, Nat.mod_lt _ (by decide)⟩
  set g' := pushGhostNext g r s.history.length
  have hgrUpd : ∀ r', g'.gridBarCount r' = g.gridBarCount r' +
      (if r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25) then 1 else 0) := by
    intro r'; unfold Ghost.gridBarCount
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self, true_and]
      change metaGridArr (g.mEmit r') + pushGridArr (em + 1) = metaGridArr (g.mEmit r') + pushGridArr em + _
      rw [pushGridArr_succ em]; dsimp only [sp]; omega
    · simp only [g', pushGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [counter_value_append_one, inv.cntPeBar]
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none => simp [g', pushGhostNext, Ghost.peBarCount]
    | some b =>
      by_cases hbc : b.counter = peBar
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
        exact absurd hbar.1 (peBar_ne_gridBar r)
      · simp [hbc, g', pushGhostNext, Ghost.peBarCount]
  · intro n; rw [counter_value_append_one, inv.cntIntraBar n]
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none => simp [g', pushGhostNext, Ghost.intraBarCount]
    | some b =>
      by_cases hbc : b.counter = intraBar n
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := intraBar n) (by simp [intraBar, Counter.IsBarrier]) hb hbc
        exact absurd hbar.1 (intraBar_ne_gridBar n r)
      · simp [hbc, g', pushGhostNext, Ghost.intraBarCount]
  · intro r'; rw [counter_value_append_one, inv.cntGridBar r', hgrUpd r']
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none =>
      have hne : ¬ (r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25)) := by
        rintro ⟨_, h0 | h12 | h17⟩
        · have hsEq : sp = ⟨0, by decide⟩ := Fin.ext h0
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sp = ⟨12, by decide⟩ := Fin.ext h12
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sp = ⟨25, by decide⟩ := Fin.ext h17
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp only [hne, ↓reduceIte, Nat.add_zero]
    | some b =>
      by_cases hbc : b.counter = gridBar r'
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := gridBar r') (by simp [gridBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hrEq, rfl, h0 | h12 | h17⟩
        · simp [SignalOp.apply, gridBar_inj hrEq, h0]
        · simp [SignalOp.apply, gridBar_inj hrEq, h12]
        · simp [SignalOp.apply, gridBar_inj hrEq, h17]
      · have hne : ¬ (r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25)) := by
          rintro ⟨rfl, h0 | h12 | h17⟩
          · have hsEq : sp = ⟨0, by decide⟩ := Fin.ext h0
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sp = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sp = ⟨25, by decide⟩ := Fin.ext h17
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp only [hbc, ↓reduceIte, hne, Nat.add_zero]
  · intro r'; rw [counter_value_append_one, inv.cntPushDeliv r']
    unfold pushRepStep pushFlagStep; generalize pushStepKind sp = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', pushGhostNext]
  · intro r'; rw [counter_value_append_one, inv.cntFwdDeliv r']
    unfold pushRepStep pushFlagStep; generalize pushStepKind sp = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', pushGhostNext]

private theorem fwdInv_meta_step_lift {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {mem' : DistState} {pend' : List Outstanding}
    (hltK : g.mEmit r < K * 61) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hpendAll : ∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ (metaGhostNext g r s.history.length).tagInit tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (metaGhostNext g r s.history.length).tagInitIdx tag ∧ o.values = none)
    (hpendTag : ∀ tag : TxTag, tag.launch < K → (metaGhostNext g r s.history.length).tagInit tag = true →
      g.deliv tag = false →
      ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (metaGhostNext g r s.history.length).tagInitIdx tag)
    (hpendNd : ∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start)
    (hordPeOpen : ∀ l' r₁ r₂, l' * 61 + 13 < (metaGhostNext g r s.history.length).mEmit r₁ →
      l' * 61 + 12 < (metaGhostNext g r s.history.length).mEmit r₂ ∧
      (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 61 + 12) <
        (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 61 + 13))
    (hordPeClose : ∀ l' r₁ r₂, l' * 61 + 60 < (metaGhostNext g r s.history.length).mEmit r₁ →
      l' * 61 + 59 < (metaGhostNext g r s.history.length).mEmit r₂ ∧
      (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 61 + 59) <
        (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 61 + 60))
    (hordGr1M : ∀ l' r', l' * 61 + 15 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 0 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 0) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * 61 + 15))
    (hordGr2M : ∀ l' r', l' * 61 + 45 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 12 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 12) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * 61 + 45))
    (hordGr3M : ∀ l' r', l' * 61 + 58 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 25 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 25) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * 61 + 58))
    (hordMetaWait : ∀ l' (d s0 : Fin 4) (k' : Fin 2), l' * 61 + 24 + 2 * s0.val + k'.val < (metaGhostNext g r s.history.length).mEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < (metaGhostNext g r s.history.length).mEmitIdx d (l' * 61 + 24 + 2 * s0.val + k'.val))
    (hordRelayWait : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 61 + 32 + sn.val < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let st := l' * 27 + (if nodeOf rl = 0 then 6 else 11)
      st < g.pEmit s0 ∧ g.pEmitIdx s0 st < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * 61 + 32 + sn.val))
    (hordFwdQuiet0 : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 61 + 36 < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d0 := rankOf (nodeOf rl) 0
      g.deliv (.fwd l' s0 d0) = true ∧ g.delivIdx (.fwd l' s0 d0) < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * 61 + 36))
    (hordFwdQuiet1 : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 61 + 40 < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d1 := rankOf (nodeOf rl) 1
      g.deliv (.fwd l' s0 d1) = true ∧ g.delivIdx (.fwd l' s0 d1) < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * 61 + 40))
    (hordFwdWait : ∀ l' (d : Fin 4) (srcLr : Fin 2), l' * 61 + 46 + srcLr.val < (metaGhostNext g r s.history.length).mEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 61 + (if localRankOf d = 0 then 37 else 41)
      st < (metaGhostNext g r s.history.length).mEmit rl ∧
      (metaGhostNext g r s.history.length).mEmitIdx rl st < (metaGhostNext g r s.history.length).mEmitIdx d (l' * 61 + 46 + srcLr.val))
    (hsigLock : ∀ (r' : Fin 4) (idx : Fin 12),
      sigWriteCnt (metaGhostNext g r s.history.length) r' idx ≤ sigZeroCnt ((metaGhostNext g r s.history.length).mEmit r') idx ∧
      sigZeroCnt ((metaGhostNext g r s.history.length).mEmit r') idx ≤ sigWriteCnt (metaGhostNext g r s.history.length) r' idx + 1)
    (hmemSig : ∀ (r' : Fin 4) (idx : Fin 12), mem'.cell (sigCellOf r' idx) =
      if sigZeroCnt ((metaGhostNext g r s.history.length).mEmit r') idx = 0 then init.cell (sigCellOf r' idx)
      else .of .nat (if sigWriteCnt (metaGhostNext g r s.history.length) r' idx = sigZeroCnt ((metaGhostNext g r s.history.length).mEmit r') idx then 1 else 0))
    (hmemNonSig : ∀ q, (∀ r' idx, q ≠ sigCellOf r' idx) → mem'.cell q = s.mem.cell q) :
    FwdInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem'
        history := s.history ++ [.issued (metaCta r)
          (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pend'
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  let g' := metaGhostNext g r s.history.length
  let u : Config Nat :=
    { mem := mem'
      history := s.history ++ [.issued (metaCta r)
        (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit]
      pending := pend'
      pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) }
  have hact : (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit.actor = metaCta r :=
    (metaFlagStep_props .repaired p r _ _).2.2
  have htr : u.trace = s.trace ++ [(metaCta r, (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit.event)] := by
    simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, hact]
  have hcnts := meta_fire_cnts inv r
  have hmEmit_mono : ∀ r' k', k' < g.mEmit r' → k' < g'.mEmit r' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; omega
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact hk'
  have hmEmitIdx_of_lt : ∀ r' k', k' < g.mEmit r' → g'.mEmitIdx r' k' = g.mEmitIdx r' k' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self, Function.update_of_ne (show k' ≠ g.mEmit r' by omega)]
    · simp only [g', metaGhostNext, Function.update_of_ne hr']
  have hdisj : ∀ q, q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
      q.region ≠ ("fwd_signal" : RegionName) → mem'.cell q = s.mem.cell q := fun q ⟨h1, h2, h3⟩ =>
    hmemNonSig q fun r' idx heq => by
      have := congrArg Addr.region heq
      unfold sigCellOf at this; split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell] at this <;> contradiction
  refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.pMono, ?_,
    hpendAll, hpendTag, hpendNd,
    by rw [htr]; exact hcnts.1, fun n => by rw [htr]; exact hcnts.2.1 n,
    fun r' => by rw [htr]; exact hcnts.2.2.1 r', fun r' => by rw [htr]; exact hcnts.2.2.2.1 r',
    fun r' => by rw [htr]; exact hcnts.2.2.2.2 r',
    inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
    hordPeOpen, hordPeClose, hordGr1M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr2M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr3M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1, hordRelayWait,
    hordFwdQuiet0, hordFwdQuiet1, hordFwdWait,
    fun l' d lr hlt => by obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr hlt; exact ⟨hmEmit_mono _ _ h1, by rw [hmEmitIdx_of_lt _ _ h1]; exact h2⟩,
    inv.ordPushMetaWait,
    hsigLock, hmemSig,
    fun s0 d => by rw [hdisj _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d,
    fun s0 idx => by rw [hdisj _ (by simp [inputCell])]; exact inv.memInput s0 idx,
    fun r' d h => by rw [hdisj _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h,
    fun r' d h => by rw [hdisj _ (by simp [inOffCell])]; exact inv.memInOff r' d h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvSplitsCell])]; exact inv.memRecvSplits l' d s0 h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvOffsetsCell])]; exact inv.memRecvOffsets l' d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l' s0 d k' hk' hd,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l' s0 d k' hk' hd,
    fun s0 d k' hk' h => by rw [hdisj _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s0 d k' hk' h,
    fun q hq => by rw [hmemNonSig q (fun r' idx heq => hq (Or.inr (Or.inr (Or.inl ⟨r', idx, heq⟩))))]; exact inv.memFrame q hq⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; omega
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact inv.mBounds r'
  · intro r'; by_cases hr' : r' = r
    · subst hr'; left; simp [g', metaGhostNext, hsegEq]
    · simp only [g', metaGhostNext, Function.update_of_ne hr', Function.update_of_ne (fun heq => hr' (metaCta_inj heq))]
      exact inv.pcMeta r'
  · intro r'; simp only [g', metaGhostNext, Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
  · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self] at hk' ⊢
      by_cases heq : k' = g.mEmit r'
      · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
        exact ⟨by omega, hist_getElem?_append_self⟩
      · simp only [Function.update_of_ne heq, List.length_append, List.length_singleton]
        obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' (by omega)
        exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
    · simp only [g', metaGhostNext, Function.update_of_ne hr', List.length_append, List.length_singleton] at hk' ⊢
      obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'
      exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'
    exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
    have hti : g'.tagInit tag = true := by
      unfold Ghost.tagInit at h2 ⊢; cases hm : tag.isMeta with
      | false => simpa [hm, g', metaGhostNext] using h2
      | true => simp only [hm, ↓reduceIte, decide_eq_true_eq] at h2 ⊢; exact hmEmit_mono _ _ h2
    have htii : g'.tagInitIdx tag = g.tagInitIdx tag := by
      unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
      | false => simp [hm, g', metaGhostNext]
      | true =>
        simp only [hm, ↓reduceIte]
        simp only [Ghost.tagInit, hm, ↓reduceIte, decide_eq_true_eq] at h2
        exact hmEmitIdx_of_lt _ _ h2
    exact ⟨h1, hti, by dsimp only [g', metaGhostNext]; simp; omega, by rw [htii]; exact h4, by rw [htii]; dsimp only [g', metaGhostNext]; rw [hist_getElem?_append_left h3, h5]⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; constructor
      · intro k' hk'; by_cases heq : k' = g.mEmit r'
        · subst heq; rw [Function.update_self]; exact (inv.mSegAt r' (g.mEmit r') (by omega)).1
        · rw [Function.update_of_ne heq]; exact (inv.mMono r').1 k' (by omega)
      · intro k' hk'; rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').2 k' hk'
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact inv.mMono r'
  · intro idx x hx; by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | ⟨r', k', hk', rfl⟩ | h | h | h
      · exact Or.inl h
      · right; left; refine ⟨r', k', hmEmit_mono r' k' hk', (hmEmitIdx_of_lt r' k' hk').symm⟩
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
      · exact or5_last h
    · have heq : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
      subst heq; right; left; exact ⟨r, g.mEmit r, by simp [g', metaGhostNext], by simp [g', metaGhostNext]⟩

private theorem fwdInv_push_step_lift {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {mem' : DistState} {pend' : List Outstanding}
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hpendAll : ∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ (pushGhostNext g r s.history.length).tagInit tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (pushGhostNext g r s.history.length).tagInitIdx tag ∧ o.values = none)
    (hpendTag : ∀ tag : TxTag, tag.launch < K → (pushGhostNext g r s.history.length).tagInit tag = true →
      g.deliv tag = false →
      ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (pushGhostNext g r s.history.length).tagInitIdx tag)
    (hpendNd : ∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start)
    (hordGr1P : ∀ l' r', l' * 27 + 1 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * 61 + 14 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 61 + 14) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 1))
    (hordGr2P : ∀ l' r', l' * 27 + 13 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * 61 + 44 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 61 + 44) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 13))
    (hordGr3P : ∀ l' r', l' * 27 + 26 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * 61 + 57 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 61 + 57) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 26))
    (hordPushQuiet0 : ∀ l' (s0 d : Fin 4), nodeOf d = 0 → l' * 27 + 5 < (pushGhostNext g r s.history.length).pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < (pushGhostNext g r s.history.length).pEmitIdx s0 (l' * 27 + 5))
    (hordPushQuiet1 : ∀ l' (s0 d : Fin 4), nodeOf d = 1 → l' * 27 + 10 < (pushGhostNext g r s.history.length).pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < (pushGhostNext g r s.history.length).pEmitIdx s0 (l' * 27 + 10))
    (hordPushFwdWait : ∀ l' (d : Fin 4) (srcLr : Fin 2), l' * 27 + 14 + srcLr.val < (pushGhostNext g r s.history.length).pEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 61 + (if localRankOf d = 0 then 37 else 41)
      st < g.mEmit rl ∧ g.mEmitIdx rl st < (pushGhostNext g r s.history.length).pEmitIdx d (l' * 27 + 14 + srcLr.val))
    (hordPushMetaWait : ∀ l' (d s0 : Fin 4) (k' : Fin 2), l' * 27 + 16 + 2 * s0.val + k'.val < (pushGhostNext g r s.history.length).pEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < (pushGhostNext g r s.history.length).pEmitIdx d (l' * 27 + 16 + 2 * s0.val + k'.val))
    (hsigLock : ∀ (r' : Fin 4) (idx : Fin 12),
      sigWriteCnt (pushGhostNext g r s.history.length) r' idx ≤ sigZeroCnt (g.mEmit r') idx ∧
      sigZeroCnt (g.mEmit r') idx ≤ sigWriteCnt (pushGhostNext g r s.history.length) r' idx + 1)
    (hmemSig : ∀ (r' : Fin 4) (idx : Fin 12), mem'.cell (sigCellOf r' idx) =
      if sigZeroCnt (g.mEmit r') idx = 0 then init.cell (sigCellOf r' idx)
      else .of .nat (if sigWriteCnt (pushGhostNext g r s.history.length) r' idx = sigZeroCnt (g.mEmit r') idx then 1 else 0))
    (hmemNonSig : ∀ q, (∀ r' idx, q ≠ sigCellOf r' idx) → mem'.cell q = s.mem.cell q) :
    FwdInv K reach p w init (pushGhostNext g r s.history.length)
      { mem := mem'
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pend'
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  let g' := pushGhostNext g r s.history.length
  let u : Config Nat :=
    { mem := mem'
      history := s.history ++ [.issued (pushCta r)
        (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
      pending := pend'
      pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) }
  have hact : (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.actor = pushCta r :=
    (pushFlagStep_props .repaired p r _ _).2.2
  have htr : u.trace = s.trace ++ [(pushCta r, (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.event)] := by
    simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, hact]
  have hcnts := push_fire_cnts inv r
  have hpEmit_mono : ∀ r' k', k' < g.pEmit r' → k' < g'.pEmit r' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; omega
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact hk'
  have hpEmitIdx_of_lt : ∀ r' k', k' < g.pEmit r' → g'.pEmitIdx r' k' = g.pEmitIdx r' k' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self, Function.update_of_ne (show k' ≠ g.pEmit r' by omega)]
    · simp only [g', pushGhostNext, Function.update_of_ne hr']
  have hdisj : ∀ q, q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
      q.region ≠ ("fwd_signal" : RegionName) → mem'.cell q = s.mem.cell q := fun q ⟨h1, h2, h3⟩ =>
    hmemNonSig q fun r' idx heq => by
      have := congrArg Addr.region heq
      unfold sigCellOf at this; split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell] at this <;> contradiction
  refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
    hpendAll, hpendTag, hpendNd,
    by rw [htr]; exact hcnts.1, fun n => by rw [htr]; exact hcnts.2.1 n,
    fun r' => by rw [htr]; exact hcnts.2.2.1 r', fun r' => by rw [htr]; exact hcnts.2.2.2.1 r',
    fun r' => by rw [htr]; exact hcnts.2.2.2.2 r',
    inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
    inv.ordPeOpen, inv.ordPeClose,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr1P,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr2P,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr3P,
    inv.ordMetaWait, hordPushQuiet0, hordPushQuiet1,
    fun l' rl sn hlt => by obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt; exact ⟨hpEmit_mono _ _ h1, by rw [hpEmitIdx_of_lt _ _ h1]; exact h2⟩,
    inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, hordPushFwdWait, hordPushMetaWait,
    hsigLock, hmemSig,
    fun s0 d => by rw [hdisj _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d,
    fun s0 idx => by rw [hdisj _ (by simp [inputCell])]; exact inv.memInput s0 idx,
    fun r' d h => by rw [hdisj _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h,
    fun r' d h => by rw [hdisj _ (by simp [inOffCell])]; exact inv.memInOff r' d h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvSplitsCell])]; exact inv.memRecvSplits l' d s0 h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvOffsetsCell])]; exact inv.memRecvOffsets l' d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l' s0 d k' hk' hd,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l' s0 d k' hk' hd,
    fun s0 d k' hk' h => by rw [hdisj _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s0 d k' hk' h,
    fun q hq => by rw [hmemNonSig q (fun r' idx heq => hq (Or.inr (Or.inr (Or.inl ⟨r', idx, heq⟩))))]; exact inv.memFrame q hq⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; omega
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact inv.pBounds r'
  · intro r'; simp only [g', pushGhostNext, Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
  · intro r'; by_cases hr' : r' = r
    · subst hr'; left; simp [g', pushGhostNext, hsegEq]
    · simp only [g', pushGhostNext, Function.update_of_ne hr', Function.update_of_ne (fun heq => hr' (pushCta_inj heq))]
      exact inv.pcPush r'
  · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'
    exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self] at hk' ⊢
      by_cases heq : k' = g.pEmit r'
      · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
        exact ⟨by omega, hist_getElem?_append_self⟩
      · simp only [Function.update_of_ne heq, List.length_append, List.length_singleton]
        obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' (by omega)
        exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
    · simp only [g', pushGhostNext, Function.update_of_ne hr', List.length_append, List.length_singleton] at hk' ⊢
      obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'
      exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
    have hti : g'.tagInit tag = true := by
      unfold Ghost.tagInit at h2 ⊢; cases hm : tag.isMeta with
      | true => simpa [hm, g', pushGhostNext] using h2
      | false => simp only [hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 ⊢; exact hpEmit_mono _ _ h2
    have htii : g'.tagInitIdx tag = g.tagInitIdx tag := by
      unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
      | true => simp [hm, g', pushGhostNext]
      | false =>
        simp only [hm, Bool.false_eq_true, ↓reduceIte]
        simp only [Ghost.tagInit, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
        exact hpEmitIdx_of_lt _ _ h2
    exact ⟨h1, hti, by dsimp only [g', pushGhostNext]; simp; omega, by rw [htii]; exact h4, by rw [htii]; dsimp only [g', pushGhostNext]; rw [hist_getElem?_append_left h3, h5]⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; constructor
      · intro k' hk'; by_cases heq : k' = g.pEmit r'
        · subst heq; rw [Function.update_self]; exact (inv.pSegAt r' (g.pEmit r') (by omega)).1
        · rw [Function.update_of_ne heq]; exact (inv.pMono r').1 k' (by omega)
      · intro k' hk'; rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').2 k' hk'
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact inv.pMono r'
  · intro idx x hx; by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | h | h | ⟨r', k', hk', rfl⟩ | h
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · right; right; right; left; refine ⟨r', k', hpEmit_mono r' k' hk', (hpEmitIdx_of_lt r' k' hk').symm⟩
      · exact or5_last h
    · have heq : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
      subst heq; right; right; right; left; exact ⟨r, g.pEmit r, by simp [g', pushGhostNext], by simp [g', pushGhostNext]⟩

/-! ### Reusable non-triggering step helpers for `metaCta` and `pushCta` -/

private theorem meta_tagInit_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hni : ¬ (16 ≤ g.mEmit r % 61 ∧ g.mEmit r % 61 < 24) ∧
           g.mEmit r % 61 ≠ 34 ∧ g.mEmit r % 61 ≠ 35 ∧ g.mEmit r % 61 ≠ 38 ∧ g.mEmit r % 61 ≠ 39)
    (tag : TxTag) :
    (metaGhostNext g r n).tagInit tag = g.tagInit tag ∧
    (g.tagInit tag = true → (metaGhostNext g r n).tagInitIdx tag = g.tagInitIdx tag) := by
  have hne : tag.isMeta = true → tag.rank = r → tag.initStep ≠ g.mEmit r := by
    intro hm _ heq
    have hmod : tag.initStep % 61 = g.mEmit r % 61 := congrArg (· % 61) heq
    cases tag with
    | split l _ d => simp only [TxTag.initStep] at hmod; have := d.isLt; have hmd : (l * 61 + 16 + 2 * d.val) % 61 = 16 + 2 * d.val := (by omega); omega
    | offset l _ d => simp only [TxTag.initStep] at hmod; have := d.isLt; have hmd : (l * 61 + 17 + 2 * d.val) % 61 = 17 + 2 * d.val := (by omega); omega
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd _ s d =>
      simp only [TxTag.initStep] at hmod
      rcases fin2_cases (localRankOf d) with h1 | h1 <;> rcases fin2_cases (nodeOf s) with h2 | h2 <;>
        simp [h1, h2] at hmod <;> omega
  constructor
  · unfold Ghost.tagInit; cases hm : tag.isMeta with
    | false => simp [hm, metaGhostNext]
    | true =>
      simp only [hm, ↓reduceIte, metaGhostNext]
      by_cases hrk : tag.rank = r
      · rw [decide_eq_decide]
        have hup : Function.update g.mEmit r (g.mEmit r + 1) tag.rank = g.mEmit r + 1 := by rw [hrk, Function.update_self]
        rw [hup, hrk]; have := hne hm hrk; omega
      · simp only [Function.update_of_ne hrk]
  · intro hti; unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
    | false => simp [hm, metaGhostNext]
    | true =>
      simp only [hm, ↓reduceIte, metaGhostNext]
      by_cases hrk : tag.rank = r
      · simp only [Ghost.tagInit, hm, hrk, ↓reduceIte, decide_eq_true_eq] at hti
        rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
      · rw [Function.update_of_ne hrk]

private theorem meta_pend_same {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hni : ¬ (16 ≤ g.mEmit r % 61 ∧ g.mEmit r % 61 < 24) ∧
           g.mEmit r % 61 ≠ 34 ∧ g.mEmit r % 61 ≠ 35 ∧ g.mEmit r % 61 ≠ 38 ∧ g.mEmit r % 61 ≠ 39) :
    (∀ o ∈ s.pending, ∃ tag : TxTag, tag.launch < K ∧ (metaGhostNext g r s.history.length).tagInit tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (metaGhostNext g r s.history.length).tagInitIdx tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → (metaGhostNext g r s.history.length).tagInit tag = true →
      g.deliv tag = false →
      ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (metaGhostNext g r s.history.length).tagInitIdx tag) := by
  have h := meta_tagInit_same g r s.history.length hni
  exact ⟨fun o ho => by
      obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
      exact ⟨tag, h1, by rw [(h tag).1]; exact h2, h3, h4, h5, by rw [(h tag).2 h2]; exact h6, h7⟩,
    fun tag h1 h2 h3 => by
      rw [(h tag).1] at h2
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 h2 h3
      exact ⟨o, ho, h4, h5, by rw [(h tag).2 h2]; exact h6⟩⟩

private theorem meta_pend_init {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4)
    {tag0 : TxTag} (hK0 : tag0.launch < K) (hm0 : tag0.isMeta = true)
    (hr0 : tag0.rank = r) (hs0 : tag0.initStep = g.mEmit r) :
    let o0 : Outstanding := ⟨metaCta r, tag0.transfer p, s.history.length, none⟩
    (∀ o ∈ o0 :: s.pending, ∃ tag : TxTag, tag.launch < K ∧ (metaGhostNext g r s.history.length).tagInit tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (metaGhostNext g r s.history.length).tagInitIdx tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → (metaGhostNext g r s.history.length).tagInit tag = true →
      g.deliv tag = false →
      ∃ o ∈ o0 :: s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (metaGhostNext g r s.history.length).tagInitIdx tag) ∧
    (∀ pre o mid o' post, o0 :: s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start) := by
  have hnotDel0 : g.deliv tag0 = false := by
    cases hd : g.deliv tag0 with
    | false => rfl
    | true =>
      have hi := (inv.delivAt tag0 hd).2.1
      simp only [Ghost.tagInit, hm0, hr0, hs0, ↓reduceIte, decide_eq_true_eq] at hi; omega
  have hti0 : (metaGhostNext g r s.history.length).tagInit tag0 = true := by
    simp only [Ghost.tagInit, metaGhostNext, hm0, hr0, hs0, Function.update_self, ↓reduceIte, decide_eq_true_eq]; omega
  have htii0 : (metaGhostNext g r s.history.length).tagInitIdx tag0 = s.history.length := by
    simp only [Ghost.tagInitIdx, metaGhostNext, hm0, hr0, hs0, Function.update_self, ↓reduceIte]
  have hown0 : tag0.owner = metaCta r := by simp [TxTag.owner, hm0, hr0]
  refine ⟨?_, ?_, ?_⟩
  · intro o ho; rcases List.mem_cons.mp ho with rfl | htl
    · exact ⟨tag0, hK0, hti0, hnotDel0, hown0.symm, rfl, htii0.symm, rfl⟩
    · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o htl
      have hti' : (metaGhostNext g r s.history.length).tagInit tag = true := by
        unfold Ghost.tagInit at h2 ⊢; cases hm : tag.isMeta with
        | false => simpa [hm, metaGhostNext] using h2
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext, decide_eq_true_eq] at h2 ⊢
          by_cases hrk : tag.rank = r
          · rw [hrk, Function.update_self]; rw [hrk] at h2; omega
          · rw [Function.update_of_ne hrk]; exact h2
      have htii' : (metaGhostNext g r s.history.length).tagInitIdx tag = g.tagInitIdx tag := by
        unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
        | false => simp [hm, metaGhostNext]
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext]
          by_cases hrk : tag.rank = r
          · simp only [Ghost.tagInit, hm, hrk, ↓reduceIte, decide_eq_true_eq] at h2
            rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
          · rw [Function.update_of_ne hrk]
      exact ⟨tag, h1, hti', h3, h4, h5, by rw [htii']; exact h6, h7⟩
  · intro tag h1 h2 h3
    by_cases heq : tag = tag0
    · subst heq; exact ⟨_, List.mem_cons_self, hown0.symm, rfl, htii0.symm⟩
    · have hti0' : g.tagInit tag = true := by
        unfold Ghost.tagInit at h2 ⊢; cases hm : tag.isMeta with
        | false => simpa [hm, metaGhostNext] using h2
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext, decide_eq_true_eq] at h2 ⊢
          by_cases hrk : tag.rank = r
          · rw [hrk, Function.update_self] at h2
            have hneS : tag.initStep ≠ g.mEmit r := fun hs =>
              heq (TxTag.inj_of_owner_step (hm.trans hm0.symm) (hrk.trans hr0.symm) (hs.trans hs0.symm))
            rw [hrk]; omega
          · rwa [Function.update_of_ne hrk] at h2
      have htii' : (metaGhostNext g r s.history.length).tagInitIdx tag = g.tagInitIdx tag := by
        unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
        | false => simp [hm, metaGhostNext]
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext]
          by_cases hrk : tag.rank = r
          · simp only [Ghost.tagInit, hm, hrk, ↓reduceIte, decide_eq_true_eq] at hti0'
            rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
          · rw [Function.update_of_ne hrk]
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 hti0' h3
      exact ⟨o, List.mem_cons_of_mem _ ho, h4, h5, by rw [htii']; exact h6⟩
  · intro pre o mid o' post heq
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
      obtain ⟨rfl, htail⟩ := heq
      obtain ⟨tag, _, hti, _, _, _, hst, _⟩ := inv.pendingAll o' (by rw [htail]; simp)
      have hlt : o'.start < s.history.length := by
        rw [hst]; unfold Ghost.tagInitIdx
        cases hm : tag.isMeta with
        | false =>
          simp only [Ghost.tagInit, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
          exact (inv.pEmitAt tag.rank tag.initStep hti).1
        | true =>
          simp only [Ghost.tagInit, hm, ↓reduceIte, decide_eq_true_eq] at hti
          exact (inv.mEmitAt tag.rank tag.initStep hti).1
      dsimp only; omega
    | cons _ tl =>
      simp only [List.cons_append, List.cons.injEq] at heq
      exact inv.pendingNodup tl o mid o' post heq.2

private theorem meta_sigZero_same (g : Ghost) (r : Fin 4) (n : Nat) (h12 : 12 ≤ g.mEmit r % 61)
    (r' : Fin 4) (idx : Fin 12) :
    sigZeroCnt ((metaGhostNext g r n).mEmit r') idx = sigZeroCnt (g.mEmit r') idx := by
  by_cases hr' : r' = r
  · subst hr'; simp only [metaGhostNext, Function.update_self, sigZeroCnt_succ]
    have := idx.isLt; rw [if_neg (by omega), Nat.add_zero]
  · simp only [metaGhostNext, Function.update_of_ne hr']

private theorem meta_sigWrite_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hne : g.mEmit r % 61 ≠ 37 ∧ g.mEmit r % 61 ≠ 41) (r' : Fin 4) (idx : Fin 12) :
    sigWriteCnt (metaGhostNext g r n) r' idx = sigWriteCnt g r' idx := by
  unfold sigWriteCnt
  by_cases c8 : idx.val < 8
  · rw [dif_pos c8, dif_pos c8]; rfl
  · rw [dif_neg c8, dif_neg c8]
    by_cases c10 : idx.val < 10
    · rw [dif_pos c10, dif_pos c10]; rfl
    · rw [dif_neg c10, dif_neg c10]
      by_cases hr' : rankOf (nodeOf r') ⟨idx.val - 10, by omega⟩ = r
      · simp only [metaGhostNext, hr', Function.update_self, fwdBumpCnt_succ]
        have : ¬ (g.mEmit r % 61 = (if localRankOf r' = 0 then 37 else 41)) := by
          rcases fin2_cases (localRankOf r') with h | h <;> simp [h] <;> omega
        rw [if_neg this, Nat.add_zero]
      · simp only [metaGhostNext, Function.update_of_ne hr']

private theorem meta_ord_noTrigger {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4) :
    let g' := metaGhostNext g r s.history.length
    (g.mEmit r % 61 ≠ 13 → ∀ l' r₁ r₂, l' * 61 + 13 < g'.mEmit r₁ →
      l' * 61 + 12 < g'.mEmit r₂ ∧ g'.mEmitIdx r₂ (l' * 61 + 12) < g'.mEmitIdx r₁ (l' * 61 + 13)) ∧
    (g.mEmit r % 61 ≠ 60 → ∀ l' r₁ r₂, l' * 61 + 60 < g'.mEmit r₁ →
      l' * 61 + 59 < g'.mEmit r₂ ∧ g'.mEmitIdx r₂ (l' * 61 + 59) < g'.mEmitIdx r₁ (l' * 61 + 60)) ∧
    (g.mEmit r % 61 ≠ 15 → ∀ l' r', l' * 61 + 15 < g'.mEmit r' →
      l' * 27 + 0 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 0) < g'.mEmitIdx r' (l' * 61 + 15)) ∧
    (g.mEmit r % 61 ≠ 45 → ∀ l' r', l' * 61 + 45 < g'.mEmit r' →
      l' * 27 + 12 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 12) < g'.mEmitIdx r' (l' * 61 + 45)) ∧
    (g.mEmit r % 61 ≠ 58 → ∀ l' r', l' * 61 + 58 < g'.mEmit r' →
      l' * 27 + 25 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 25) < g'.mEmitIdx r' (l' * 61 + 58)) ∧
    ((g.mEmit r % 61 < 24 ∨ 32 ≤ g.mEmit r % 61) → ∀ l' (d s0 : Fin 4) (k' : Fin 2),
      l' * 61 + 24 + 2 * s0.val + k'.val < g'.mEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧ g.delivIdx (metaTag l' s0 d k') < g'.mEmitIdx d (l' * 61 + 24 + 2 * s0.val + k'.val)) ∧
    ((g.mEmit r % 61 ≠ 32 ∧ g.mEmit r % 61 ≠ 33) → ∀ l' (rl : Fin 4) (sn : Fin 2),
      l' * 61 + 32 + sn.val < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let st := l' * 27 + (if nodeOf rl = 0 then 6 else 11)
      st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g'.mEmitIdx rl (l' * 61 + 32 + sn.val)) ∧
    (g.mEmit r % 61 ≠ 36 → ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 61 + 36 < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d0 := rankOf (nodeOf rl) 0
      g.deliv (.fwd l' s0 d0) = true ∧ g.delivIdx (.fwd l' s0 d0) < g'.mEmitIdx rl (l' * 61 + 36)) ∧
    (g.mEmit r % 61 ≠ 40 → ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 61 + 40 < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d1 := rankOf (nodeOf rl) 1
      g.deliv (.fwd l' s0 d1) = true ∧ g.delivIdx (.fwd l' s0 d1) < g'.mEmitIdx rl (l' * 61 + 40)) ∧
    ((g.mEmit r % 61 ≠ 46 ∧ g.mEmit r % 61 ≠ 47) → ∀ l' (d : Fin 4) (srcLr : Fin 2),
      l' * 61 + 46 + srcLr.val < g'.mEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 61 + (if localRankOf d = 0 then 37 else 41)
      st < g'.mEmit rl ∧ g'.mEmitIdx rl st < g'.mEmitIdx d (l' * 61 + 46 + srcLr.val)) := by
  dsimp only
  have hm_mono : ∀ r' k', k' < g.mEmit r' → k' < (metaGhostNext g r s.history.length).mEmit r' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp only [metaGhostNext, Function.update_self]; omega
    · simp only [metaGhostNext, Function.update_of_ne h]; exact hk'
  have hm_idx : ∀ r' k', k' < g.mEmit r' → (metaGhostNext g r s.history.length).mEmitIdx r' k' = g.mEmitIdx r' k' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp [metaGhostNext, Function.update_of_ne (show k' ≠ g.mEmit r' by omega)]
    · simp [metaGhostNext, h]
  have hlt_prev : ∀ r' k', k' < (metaGhostNext g r s.history.length).mEmit r' →
      (r' = r → k' % 61 ≠ g.mEmit r % 61) → k' < g.mEmit r' := by
    intro r' k' hk' hne; by_cases h : r' = r
    · subst h; simp only [metaGhostNext, Function.update_self] at hk'
      have := hne rfl; omega
    · simpa [metaGhostNext, h] using hk'
  refine ⟨fun hne l' r₁ r₂ hlt => ?_, fun hne l' r₁ r₂ hlt => ?_,
    fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_,
    fun hne l' d s0 k' hlt => ?_, fun hne l' rl sn hlt => ?_,
    fun hne l' rl sn hlt => ?_, fun hne l' rl sn hlt => ?_, fun hne l' d lr hlt => ?_⟩
  · have h0 := hlt_prev r₁ _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPeOpen l' r₁ r₂ h0
    exact ⟨hm_mono r₂ _ h1, by rw [hm_idx r₂ _ h1, hm_idx r₁ _ h0]; exact h2⟩
  · have h0 := hlt_prev r₁ _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPeClose l' r₁ r₂ h0
    exact ⟨hm_mono r₂ _ h1, by rw [hm_idx r₂ _ h1, hm_idx r₁ _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by
      have hs0 := s0.isLt; have hk0 := k'.isLt
      have hmod : (l' * 61 + 24 + 2 * s0.val + k'.val) % 61 = 24 + 2 * s0.val + k'.val := by omega
      omega)
    obtain ⟨h1, h2⟩ := inv.ordMetaWait l' d s0 k' h0
    exact ⟨h1, by rw [hm_idx d _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by have := sn.isLt; omega)
    obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordFwdQuiet0 l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordFwdQuiet1 l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by have := lr.isLt; omega)
    obtain ⟨h1, h2⟩ := inv.ordFwdWait l' d lr h0
    exact ⟨hm_mono _ _ h1, by rw [hm_idx _ _ h1, hm_idx d _ h0]; exact h2⟩

private theorem push_tagInit_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hni : g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8)
    (tag : TxTag) :
    (pushGhostNext g r n).tagInit tag = g.tagInit tag ∧
    (g.tagInit tag = true → (pushGhostNext g r n).tagInitIdx tag = g.tagInitIdx tag) := by
  have hne : tag.isMeta = false → tag.rank = r → tag.initStep ≠ g.pEmit r := by
    intro hm _ heq
    have hmod : tag.initStep % 27 = g.pEmit r % 27 := congrArg (· % 27) heq
    cases tag with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [TxTag.isMeta] at hm
    | data _ _ d =>
      simp only [TxTag.initStep] at hmod
      rcases fin2_cases (nodeOf d) with h1 | h1 <;> rcases fin2_cases (localRankOf d) with h2 | h2 <;>
        simp [h1, h2] at hmod <;> omega
  constructor
  · unfold Ghost.tagInit; cases hm : tag.isMeta with
    | true => simp [hm, pushGhostNext]
    | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
      by_cases hrk : tag.rank = r
      · rw [decide_eq_decide]
        have hup : Function.update g.pEmit r (g.pEmit r + 1) tag.rank = g.pEmit r + 1 := by rw [hrk, Function.update_self]
        rw [hup, hrk]; have := hne hm hrk; omega
      · simp only [Function.update_of_ne hrk]
  · intro hti; unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
    | true => simp [hm, pushGhostNext]
    | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
      by_cases hrk : tag.rank = r
      · simp only [Ghost.tagInit, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
        rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
      · rw [Function.update_of_ne hrk]

private theorem push_pend_same {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hni : g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8) :
    (∀ o ∈ s.pending, ∃ tag : TxTag, tag.launch < K ∧ (pushGhostNext g r s.history.length).tagInit tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (pushGhostNext g r s.history.length).tagInitIdx tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → (pushGhostNext g r s.history.length).tagInit tag = true →
      g.deliv tag = false →
      ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (pushGhostNext g r s.history.length).tagInitIdx tag) := by
  have h := push_tagInit_same g r s.history.length hni
  exact ⟨fun o ho => by
      obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
      exact ⟨tag, h1, by rw [(h tag).1]; exact h2, h3, h4, h5, by rw [(h tag).2 h2]; exact h6, h7⟩,
    fun tag h1 h2 h3 => by
      rw [(h tag).1] at h2
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 h2 h3
      exact ⟨o, ho, h4, h5, by rw [(h tag).2 h2]; exact h6⟩⟩

private theorem push_sigWrite_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hne : g.pEmit r % 27 ≠ 6 ∧ g.pEmit r % 27 ≠ 11) (r' : Fin 4) (idx : Fin 12) :
    sigWriteCnt (pushGhostNext g r n) r' idx = sigWriteCnt g r' idx := by
  unfold sigWriteCnt
  by_cases c8 : idx.val < 8
  · rw [dif_pos c8, dif_pos c8]; rfl
  · rw [dif_neg c8, dif_neg c8]
    by_cases c10 : idx.val < 10
    · rw [dif_pos c10, dif_pos c10]
      by_cases hr' : rankOf ⟨idx.val - 8, by omega⟩ (localRankOf r') = r
      · simp only [pushGhostNext, hr', Function.update_self, relayBumpCnt_succ]
        have : ¬ (g.pEmit r % 27 = (if nodeOf r' = 0 then 6 else 11)) := by
          rcases fin2_cases (nodeOf r') with h | h <;> simp [h] <;> omega
        rw [if_neg this, Nat.add_zero]
      · simp only [pushGhostNext, Function.update_of_ne hr']
    · rw [dif_neg c10, dif_neg c10]; rfl

private theorem push_ord_noTrigger {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4) :
    let g' := pushGhostNext g r s.history.length
    (g.pEmit r % 27 ≠ 1 → ∀ l' r', l' * 27 + 1 < g'.pEmit r' →
      l' * 61 + 14 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 61 + 14) < g'.pEmitIdx r' (l' * 27 + 1)) ∧
    (g.pEmit r % 27 ≠ 13 → ∀ l' r', l' * 27 + 13 < g'.pEmit r' →
      l' * 61 + 44 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 61 + 44) < g'.pEmitIdx r' (l' * 27 + 13)) ∧
    (g.pEmit r % 27 ≠ 26 → ∀ l' r', l' * 27 + 26 < g'.pEmit r' →
      l' * 61 + 57 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 61 + 57) < g'.pEmitIdx r' (l' * 27 + 26)) ∧
    (g.pEmit r % 27 ≠ 5 → ∀ l' (s0 d : Fin 4), nodeOf d = 0 → l' * 27 + 5 < g'.pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < g'.pEmitIdx s0 (l' * 27 + 5)) ∧
    (g.pEmit r % 27 ≠ 10 → ∀ l' (s0 d : Fin 4), nodeOf d = 1 → l' * 27 + 10 < g'.pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < g'.pEmitIdx s0 (l' * 27 + 10)) ∧
    ((g.pEmit r % 27 ≠ 14 ∧ g.pEmit r % 27 ≠ 15) → ∀ l' (d : Fin 4) (srcLr : Fin 2),
      l' * 27 + 14 + srcLr.val < g'.pEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 61 + (if localRankOf d = 0 then 37 else 41)
      st < g.mEmit rl ∧ g.mEmitIdx rl st < g'.pEmitIdx d (l' * 27 + 14 + srcLr.val)) ∧
    ((g.pEmit r % 27 < 16 ∨ 24 ≤ g.pEmit r % 27) → ∀ l' (d s0 : Fin 4) (k' : Fin 2),
      l' * 27 + 16 + 2 * s0.val + k'.val < g'.pEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < g'.pEmitIdx d (l' * 27 + 16 + 2 * s0.val + k'.val)) := by
  dsimp only
  have hp_idx : ∀ r' k', k' < g.pEmit r' → (pushGhostNext g r s.history.length).pEmitIdx r' k' = g.pEmitIdx r' k' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp [pushGhostNext, Function.update_of_ne (show k' ≠ g.pEmit r' by omega)]
    · simp [pushGhostNext, h]
  have hlt_prev : ∀ r' k', k' < (pushGhostNext g r s.history.length).pEmit r' →
      (r' = r → k' % 27 ≠ g.pEmit r % 27) → k' < g.pEmit r' := by
    intro r' k' hk' hne; by_cases h : r' = r
    · subst h; simp only [pushGhostNext, Function.update_self] at hk'
      have := hne rfl; omega
    · simpa [pushGhostNext, h] using hk'
  refine ⟨fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_,
    fun hne l' s0 d hnd hlt => ?_, fun hne l' s0 d hnd hlt => ?_, fun hne l' d lr hlt => ?_,
    fun hne l' d s0 k' hlt => ?_⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev s0 _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPushQuiet0 l' s0 d hnd h0; exact ⟨h1, by rw [hp_idx s0 _ h0]; exact h2⟩
  · have h0 := hlt_prev s0 _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPushQuiet1 l' s0 d hnd h0; exact ⟨h1, by rw [hp_idx s0 _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by have := lr.isLt; omega)
    obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr h0; exact ⟨h1, by rw [hp_idx d _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by
      have hs0 := s0.isLt; have hk0 := k'.isLt
      have hmd : (l' * 27 + 16 + 2 * s0.val + k'.val) % 27 = 16 + 2 * s0.val + k'.val := by omega
      omega)
    obtain ⟨h1, h2⟩ := inv.ordPushMetaWait l' d s0 k' h0; exact ⟨h1, by rw [hp_idx d _ h0]; exact h2⟩

/-! ### Phase-split `metaCta` and `pushCta` fire step preservation -/

private theorem meta_fire_p0 {K reach p w init g s mem pending v}
    (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 61) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : g.mEmit r % 61 < 16)
    (fire_ : Fire (multiForwardingLaunch K reach p w) s.toMachine
      (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hpnd := meta_pend_same inv r (by omega)
  have hval := metaStepKind_stepVal ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaRepStep metaFlagStep at hfire
  cases hk : metaStepKind ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [MetaStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case c8Zero idx =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire
    have hzeroUpd : ∀ r' idx', sigZeroCnt ((metaGhostNext g r s.history.length).mEmit r') idx' =
        sigZeroCnt (g.mEmit r') idx' + (if r' = r ∧ idx' = idx then 1 else 0) := by
      intro r' idx'; by_cases hr' : r' = r
      · subst hr'; simp only [metaGhostNext, Function.update_self, sigZeroCnt_succ, true_and]
        by_cases hi : idx' = idx
        · subst hi; rw [if_pos rfl, if_pos (by omega)]
        · rw [if_neg hi, if_neg (fun heq => hi (Fin.ext (by omega)))]
      · simp only [metaGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
    have hwrSame := meta_sigWrite_same g r s.history.length (by have := idx.isLt; omega)
    have hwrGe : g.mEmit r / 61 ≤ sigWriteCnt g r idx := by
      cases hl0 : g.mEmit r / 61 with
      | zero => exact Nat.zero_le _
      | succ l0 =>
        have hltK' : l0 < K := by omega
        unfold sigWriteCnt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8]
          have hd := (inv.ordMetaWait l0 r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩ (by omega)).1
          have hlt0 := ((inv.metaDelivEq r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩).2 l0 hltK').mp hd
          omega
        · rw [dif_neg c8]
          by_cases c10 : idx.val < 10
          · rw [dif_pos c10]
            have hrw := (inv.ordRelayWait l0 r ⟨idx.val - 8, by omega⟩ (by omega)).1
            unfold relayBumpCnt
            rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hrw ⊢ <;> split_ifs <;> omega
          · rw [dif_neg c10]
            have hfw := (inv.ordFwdWait l0 r ⟨idx.val - 10, by omega⟩ (by omega)).1
            unfold fwdBumpCnt
            rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hfw ⊢ <;> split_ifs <;> omega
    have hz0 : sigZeroCnt (g.mEmit r) idx = g.mEmit r / 61 := by
      unfold sigZeroCnt; rw [if_neg (by omega), Nat.add_zero]
    have hwrEq : sigWriteCnt g r idx = g.mEmit r / 61 := by have := inv.sigLockstep r idx; omega
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by have := idx.isLt; omega)) (hord.2.1 (by have := idx.isLt; omega))
      (hord.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.1 (by have := idx.isLt; omega))
      (hord.2.2.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.2.2.1 (by have := idx.isLt; omega))
      (hord.2.2.2.2.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.2.2.2.2.1 (by have := idx.isLt; omega))
      (hord.2.2.2.2.2.2.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.2.2.2.2.2.2 (by have := idx.isLt; omega))
      (fun r' idx' => by
        rw [hwrSame, hzeroUpd]; by_cases heq : r' = r ∧ idx' = idx
        · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
        · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
      (fun r' idx' => by
        rw [hwrSame, hzeroUpd]; dsimp only [multiForwardingLaunch, fwdLaunch]
        by_cases heq : r' = r ∧ idx' = idx
        · rcases heq with ⟨rfl, rfl⟩
          simp only [bumpMem, SignalOp.apply, w.read_same, and_self, ↓reduceIte, hz0, hwrEq]
          rw [if_neg (by omega), if_neg (by omega)]
        · have hne : sigCellOf r' idx' ≠ sigCellOf r idx := fun h => heq (sigCellOf_inj h)
          simp only [bumpMem, SignalOp.apply, w.read_other _ _ _ _ hne, if_neg heq, Nat.add_zero]
          exact inv.memSig r' idx')
      (fun q hq => by dsimp only [multiForwardingLaunch, fwdLaunch]; simp only [bumpMem, SignalOp.apply, w.read_other _ _ _ _ (hq r idx)])
  case peOpenBump | buildMetaGr1Bump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case peOpenWait =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (2 * (g.mEmit r / 61) + 1) * 4 ≤ g.peBarCount := by
        simp only [Machine.count?, peBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace peBar = _ at hcnt'
        rw [inv.cntPeBar] at hcnt'; subst hcnt'; exact hsat
      have hall12 : ∀ r₂ : Fin 4, (g.mEmit r / 61) * 61 + 12 < g.mEmit r₂ := by
        intro r₂; by_contra hle
        have hboundAll : ∀ r' : Fin 4, metaPeArr true (g.mEmit r') ≤ 2 * (g.mEmit r / 61) + 1 := by
          intro r'
          have hle13 : g.mEmit r' ≤ (g.mEmit r / 61) * 61 + 13 := by
            by_contra hgt; exact hle (inv.ordPeOpen (g.mEmit r / 61) r' r₂ (by omega)).1
          unfold metaPeArr; split_ifs <;> omega
        have hboundR2 : metaPeArr true (g.mEmit r₂) ≤ 2 * (g.mEmit r / 61) := by
          unfold metaPeArr; split_ifs <;> omega
        have h0 := hboundAll 0; have h1 := hboundAll 1; have h2 := hboundAll 2; have h3 := hboundAll 3
        unfold Ghost.peBarCount at hge
        fin_cases r₂ <;> (try change metaPeArr true (g.mEmit 0) ≤ _ at hboundR2) <;>
          (try change metaPeArr true (g.mEmit 1) ≤ _ at hboundR2) <;>
          (try change metaPeArr true (g.mEmit 2) ≤ _ at hboundR2) <;>
          (try change metaPeArr true (g.mEmit 3) ≤ _ at hboundR2) <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (fun l' r₁ r₂ hlt => by
          by_cases hnew : r₁ = r ∧ l' = g.mEmit r / 61
          · rcases hnew with ⟨rfl, rfl⟩
            have h12 := hall12 r₂
            refine ⟨mEmit_lt_metaGhostNext h12, ?_⟩
            have hidx2 : (metaGhostNext g r₁ s.history.length).mEmitIdx r₂ ((g.mEmit r₁ / 61) * 61 + 12) =
                g.mEmitIdx r₂ ((g.mEmit r₁ / 61) * 61 + 12) := by
              by_cases h : r₂ = r₁
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hidx2, show (g.mEmit r₁ / 61) * 61 + 13 = g.mEmit r₁ by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt r₂ _ h12).1
          · have hlt0 : l' * 61 + 13 < g.mEmit r₁ := by
              by_cases hr1 : r₁ = r
              · subst hr1; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r₁ / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr1] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPeOpen l' r₁ r₂ hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 61 + 13) = g.mEmitIdx r₁ (l' * 61 + 13) := by
              by_cases h : r₁ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 61 + 12) = g.mEmitIdx r₂ (l' * 61 + 12) := by
              by_cases h : r₂ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr1Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / 61) + 1) * 2 ≤ g.gridBarCount r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp0 : (g.mEmit r / 61) * 27 + 0 < g.pEmit r := by
        unfold Ghost.gridBarCount metaGridArr pushGridArr at hge
        rw [show g.mEmit r % 61 = 15 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / 61
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp0, ?_⟩
            rw [show (g.mEmit r' / 61) * 61 + 15 = g.mEmit r' by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp0).1
          · have hlt0 : l' * 61 + 15 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem meta_fire_p12 {K reach p w init g s mem pending v}
    (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 61) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 16 ≤ g.mEmit r % 61 ∧ g.mEmit r % 61 < 34)
    (fire_ : Fire (multiForwardingLaunch K reach p w) s.toMachine
      (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hlLt : g.mEmit r / 61 < K := by omega
  have hval := metaStepKind_stepVal ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaRepStep metaFlagStep at hfire
  cases hk : metaStepKind ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [MetaStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case metaPut d k' =>
    rcases fin2_cases k' with rfl | rfl
    · simp only [↓reduceIte, mkStep] at hfire; cases hfire
      have hp := meta_pend_init inv r (tag0 := .split (g.mEmit r / 61) r d) hlLt rfl rfl (by simp only [TxTag.initStep]; omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by have := d.isLt; omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
    · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, mkStep] at hfire; cases hfire
      have hp := meta_pend_init inv r (tag0 := .offset (g.mEmit r / 61) r d) hlLt rfl rfl (by simp only [TxTag.initStep]; omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by have := d.isLt; omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case metaWait src k' =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨src.val * 2 + k'.val, by omega⟩
      have hsc : sigCellOf r idx12 = metaSigCell r src k' := sigCellOf_meta r src k'
      have hzEq : sigZeroCnt (g.mEmit r) idx12 = g.mEmit r / 61 + 1 := by
        unfold sigZeroCnt; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt g r idx12 = g.mEmit r / 61 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 61 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (metaSigCell r src k')).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hcntEq : g.metaDelivCnt r src k' = g.mEmit r / 61 + 1 := by
        unfold sigWriteCnt at hwr; dsimp only [idx12] at hwr; rw [dif_pos (by omega)] at hwr
        have h1 : (src.val * 2 + k'.val) / 2 = src.val := by omega
        have h2 : (src.val * 2 + k'.val) % 2 = k'.val := by omega
        simpa [h1, h2] using hwr
      have hdel : g.deliv (metaTag (g.mEmit r / 61) src r k') = true :=
        ((inv.metaDelivEq r src k').2 (g.mEmit r / 61) hlLt).mpr (by omega)
      have hpnd := meta_pend_same inv r (by have := src.isLt; have := k'.isLt; omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega))
        (fun l' d s0 k0 hlt => by
          by_cases hnew : d = r ∧ l' = g.mEmit r / 61 ∧ s0 = src ∧ k0 = k'
          · rcases hnew with ⟨rfl, rfl, rfl, rfl⟩
            refine ⟨hdel, ?_⟩
            rw [show (g.mEmit d / 61) * 61 + 24 + 2 * s0.val + k0.val = g.mEmit d by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ hdel).2.2.1
          · have hlt0 : l' * 61 + 24 + 2 * s0.val + k0.val < g.mEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 61 + 24 + 2 * s0.val + k0.val ≠ g.mEmit d := by
                  intro heq; apply hnew
                  have := s0.isLt; have := k0.isLt; have := src.isLt; have := k'.isLt
                  have hm1 : (l' * 61 + 24 + 2 * s0.val + k0.val) % 61 = 24 + 2 * s0.val + k0.val := by omega
                  exact ⟨rfl, by omega, Fin.ext (by omega), Fin.ext (by omega)⟩
                omega
              · simpa [metaGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordMetaWait l' d s0 k0 hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hd]; exact h2)
        (hord.2.2.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case computeOutRelayWait0 =>
    simp only [waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨8, by decide⟩
      have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
      have hzEq : sigZeroCnt (g.mEmit r) idx12 = g.mEmit r / 61 + 1 := by
        unfold sigZeroCnt; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt g r idx12 = g.mEmit r / 61 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 61 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (relaySigCell r 0)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hpLt : (g.mEmit r / 61) * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit (rankOf 0 (localRankOf r)) := by
        unfold sigWriteCnt relayBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_pos (by omega)] at hwr
        rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hwr ⊢ <;> split_ifs at hwr <;> omega
      have hpnd := meta_pend_same inv r (by omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (fun l' rl sn hlt => by
          by_cases hnew : rl = r ∧ l' = g.mEmit r / 61 ∧ sn = 0
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hpLt, ?_⟩
            rw [show (g.mEmit rl / 61) * 61 + 32 + (0 : Fin 2).val = g.mEmit rl by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt _ _ hpLt).1
          · have hlt0 : l' * 61 + 32 + sn.val < g.mEmit rl := by
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 61 + 32 + sn.val ≠ g.mEmit rl := by
                  intro heq; apply hnew; exact ⟨rfl, by omega, Fin.ext (by have := sn.isLt; omega)⟩
                omega
              · simpa [metaGhostNext, hrl] using hlt
            obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt0
            refine ⟨h1, ?_⟩
            by_cases hrl : rl = r
            · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hrl]; exact h2)
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case relayWait1 =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨9, by decide⟩
      have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
      have hzEq : sigZeroCnt (g.mEmit r) idx12 = g.mEmit r / 61 + 1 := by
        unfold sigZeroCnt; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt g r idx12 = g.mEmit r / 61 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 61 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (relaySigCell r 1)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hpLt : (g.mEmit r / 61) * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit (rankOf 1 (localRankOf r)) := by
        unfold sigWriteCnt relayBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_pos (by omega)] at hwr
        rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hwr ⊢ <;> split_ifs at hwr <;> omega
      have hpnd := meta_pend_same inv r (by omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (fun l' rl sn hlt => by
          by_cases hnew : rl = r ∧ l' = g.mEmit r / 61 ∧ sn = 1
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hpLt, ?_⟩
            rw [show (g.mEmit rl / 61) * 61 + 32 + (1 : Fin 2).val = g.mEmit rl by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt _ _ hpLt).1
          · have hlt0 : l' * 61 + 32 + sn.val < g.mEmit rl := by
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 61 + 32 + sn.val ≠ g.mEmit rl := by
                  intro heq; apply hnew; exact ⟨rfl, by omega, Fin.ext (by have := sn.isLt; omega)⟩
                omega
              · simpa [metaGhostNext, hrl] using hlt
            obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt0
            refine ⟨h1, ?_⟩
            by_cases hrl : rl = r
            · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hrl]; exact h2)
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem meta_fire_p3 {K reach p w init g s mem pending v}
    (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 61) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 34 ≤ g.mEmit r % 61 ∧ g.mEmit r % 61 < 42)
    (fire_ : Fire (multiForwardingLaunch K reach p w) s.toMachine
      (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hlLt : g.mEmit r / 61 < K := by omega
  have hval := metaStepKind_stepVal ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaRepStep metaFlagStep at hfire
  cases hk : metaStepKind ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [MetaStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case fwdPut sn dLr =>
    simp only [mkStep] at hfire; cases hfire
    have hmodNe : g.mEmit r % 61 ≠ 36 ∧ g.mEmit r % 61 ≠ 37 ∧ g.mEmit r % 61 ≠ 40 ∧ g.mEmit r % 61 ≠ 41 := by
      rcases fin2_cases dLr with rfl | rfl <;> rcases fin2_cases sn with rfl | rfl <;> simp at hval <;> omega
    have htagRank : (TxTag.fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)).rank = r := by
      simp [TxTag.rank, relayOf]
    have htagStep : (TxTag.fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)).initStep = g.mEmit r := by
      simp only [TxTag.initStep, localRankOf_rankOf, nodeOf_rankOf]
      rcases fin2_cases dLr with rfl | rfl <;> simp at hval ⊢ <;> omega
    have hp := meta_pend_init inv r (tag0 := .fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) hlLt rfl htagRank htagStep
    exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 hmodNe.1) (hord.2.2.2.2.2.2.2.2.1 hmodNe.2.2.1) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same g r _ ⟨hmodNe.2.1, hmodNe.2.2.2⟩, meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same g r _ ⟨hmodNe.2.1, hmodNe.2.2.2⟩, meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case fwdQuiet dLr =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : 4 * (g.mEmit r / 61) + (if dLr = 0 then 2 else 4) ≤ g.fwdDelivCnt r := by
        simp only [Machine.count?, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (.delivered (metaCta r)) = _ at hcnt'
        rw [inv.cntFwdDeliv r] at hcnt'; subst hcnt'; exact hsat
      rcases fin2_cases dLr with rfl | rfl
      · simp only [↓reduceIte] at hval hge
        have hle := fwdDelivSum_le_at inv (rl := r) hlLt (by omega)
        dsimp only at hle
        have hnotD1 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) = false := by
          intro sn; cases hd : g.deliv (.fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, relayOf,
              nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, show (1 : Fin 2) ≠ 0 by decide,
              ↓reduceIte, decide_eq_true_eq] at hi; omega
        rw [hnotD1 0, hnotD1 1] at hle
        have hdel0 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 0)) = true := by
          intro sn; rcases fin2_cases sn with rfl | rfl <;>
            (cases h0 : g.deliv (.fwd (g.mEmit r / 61) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h1 : g.deliv (.fwd (g.mEmit r / 61) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             simp [h0, h1, b2n] at hle ⊢ <;> omega)
        have hpnd := meta_pend_same inv r (by omega)
        exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
          (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
          (fun l' rl sn hlt => by
            by_cases hnew : rl = r ∧ l' = g.mEmit r / 61
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel0 sn, ?_⟩
              rw [show (g.mEmit rl / 61) * 61 + 36 = g.mEmit rl by omega]
              simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel0 sn)).2.2.1
            · have hlt0 : l' * 61 + 36 < g.mEmit rl := by
                by_cases hrl : rl = r
                · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.mEmit rl / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [metaGhostNext, hrl] using hlt
              obtain ⟨h1, h2⟩ := inv.ordFwdQuiet0 l' rl sn hlt0
              refine ⟨h1, ?_⟩
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [metaGhostNext, hrl]; exact h2)
          (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
      · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hval hge
        have hle := fwdDelivSum_le_at inv (rl := r) hlLt (by omega)
        dsimp only at hle
        have hdel1 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / 61) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) = true := by
          intro sn; rcases fin2_cases sn with rfl | rfl <;>
            (cases h0 : g.deliv (.fwd (g.mEmit r / 61) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h1 : g.deliv (.fwd (g.mEmit r / 61) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h2 : g.deliv (.fwd (g.mEmit r / 61) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
             cases h3 : g.deliv (.fwd (g.mEmit r / 61) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
             simp [h0, h1, h2, h3, b2n] at hle ⊢ <;> omega)
        have hpnd := meta_pend_same inv r (by omega)
        exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
          (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
          (hord.2.2.2.2.2.2.2.1 (by omega))
          (fun l' rl sn hlt => by
            by_cases hnew : rl = r ∧ l' = g.mEmit r / 61
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel1 sn, ?_⟩
              rw [show (g.mEmit rl / 61) * 61 + 40 = g.mEmit rl by omega]
              simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel1 sn)).2.2.1
            · have hlt0 : l' * 61 + 40 < g.mEmit rl := by
                by_cases hrl : rl = r
                · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.mEmit rl / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [metaGhostNext, hrl] using hlt
              obtain ⟨h1, h2⟩ := inv.ordFwdQuiet1 l' rl sn hlt0
              refine ⟨h1, ?_⟩
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [metaGhostNext, hrl]; exact h2)
          (hord.2.2.2.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
  case fwdSig dLr =>
    simp only [mkStep] at hfire
    cases hfire with
    | bump _ _ old hcnt' =>
      let d := rankOf (nodeOf r) dLr
      let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by omega⟩
      have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
      have hmodVal : g.mEmit r % 61 = if dLr = 0 then 37 else 41 := hval.symm
      have hmodNe : g.mEmit r % 61 ≠ 34 ∧ g.mEmit r % 61 ≠ 35 ∧ g.mEmit r % 61 ≠ 36 ∧
          g.mEmit r % 61 ≠ 38 ∧ g.mEmit r % 61 ≠ 39 ∧ g.mEmit r % 61 ≠ 40 := by
        rcases fin2_cases dLr with rfl | rfl <;> simp at hmodVal <;> omega
      have hpe : (g.mEmit r / 61) * 61 + 12 < g.mEmit d := (inv.ordPeOpen (g.mEmit r / 61) r d (by omega)).1
      have hwr0 : sigWriteCnt g d idx12 = g.mEmit r / 61 := by
        unfold sigWriteCnt fwdBumpCnt; dsimp only [idx12]
        rw [dif_neg (by omega), dif_neg (by omega)]
        have h1 : (⟨10 + (localRankOf r).val - 10, by omega⟩ : Fin 2) = localRankOf r := Fin.ext (by dsimp only; omega)
        have h2 : rankOf (nodeOf d) ⟨10 + (localRankOf r).val - 10, by omega⟩ = r := by rw [h1]; simp [d]
        have h3 : localRankOf d = dLr := by simp [d]
        rw [h2, h3]; rcases fin2_cases dLr with rfl | rfl <;> simp at hmodVal ⊢ <;> omega
      have hzGe : g.mEmit r / 61 + 1 ≤ sigZeroCnt (g.mEmit d) idx12 := by
        unfold sigZeroCnt; dsimp only [idx12]; split_ifs <;> omega
      have hzEq : sigZeroCnt (g.mEmit d) idx12 = g.mEmit r / 61 + 1 := by
        have := inv.sigLockstep d idx12; omega
      have hcell := inv.memSig d idx12; rw [hsc, hzEq, hwr0] at hcell
      simp only [show g.mEmit r / 61 + 1 ≠ 0 by omega, show g.mEmit r / 61 ≠ g.mEmit r / 61 + 1 by omega, ↓reduceIte] at hcell
      have hold0 : old = 0 := by
        have hr0 := hcnt' rfl
        change (s.mem.cell (fwdSigCell d (localRankOf r))).readAs .nat = some _ at hr0
        rw [hcell] at hr0; cases hr0; rfl
      have hzeroSame := meta_sigZero_same g r s.history.length (by omega)
      have hwrUpd : ∀ r' idx', sigWriteCnt (metaGhostNext g r s.history.length) r' idx' =
          sigWriteCnt g r' idx' + (if r' = d ∧ idx' = idx12 then 1 else 0) := by
        intro r' idx'; unfold sigWriteCnt
        by_cases c8 : idx'.val < 8
        · rw [dif_pos c8, dif_pos c8]
          have hne : ¬ (r' = d ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]; rfl
        · rw [dif_neg c8, dif_neg c8]
          by_cases c10 : idx'.val < 10
          · rw [dif_pos c10, dif_pos c10]
            have hne : ¬ (r' = d ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c10; omega
            rw [if_neg hne, Nat.add_zero]; rfl
          · rw [dif_neg c10, dif_neg c10]
            by_cases hr' : rankOf (nodeOf r') ⟨idx'.val - 10, by omega⟩ = r
            · simp only [metaGhostNext, hr', Function.update_self, fwdBumpCnt_succ]
              by_cases heq : r' = d ∧ idx' = idx12
              · rcases heq with ⟨rfl, rfl⟩
                have h3 : localRankOf d = dLr := by simp [d]
                rw [h3, if_pos hmodVal, if_pos ⟨rfl, rfl⟩]
              · rw [if_neg heq, Nat.add_zero, if_neg (by
                  intro hmatch; apply heq
                  have hnr : nodeOf r' = nodeOf r := by have := congrArg nodeOf hr'; simpa using this
                  have hlr : (⟨idx'.val - 10, by omega⟩ : Fin 2) = localRankOf r := by have := congrArg localRankOf hr'; simpa using this
                  have hdlr : localRankOf r' = dLr := by
                    rcases fin2_cases dLr with rfl | rfl <;> rcases fin2_cases (localRankOf r') with hlr' | hlr' <;>
                      simp [hlr'] at hmodVal hmatch ⊢ <;> omega
                  exact ⟨by rw [← rankOf_node_local r', hnr, hdlr], Fin.ext (by have := congrArg Fin.val hlr; simp [idx12] at this ⊢; omega)⟩), Nat.add_zero]
            · simp only [metaGhostNext, Function.update_of_ne hr']
              rw [if_neg (by
                rintro ⟨rfl, rfl⟩; apply hr'
                have h1 : (⟨idx12.val - 10, by omega⟩ : Fin 2) = localRankOf r := Fin.ext (by simp [idx12])
                rw [h1]; simp [d]), Nat.add_zero]
      have hpnd := meta_pend_same inv r (by omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 hmodNe.2.2.1) (hord.2.2.2.2.2.2.2.2.1 hmodNe.2.2.2.2.2) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx' => by
          rw [hzeroSame, hwrUpd]; by_cases heq : r' = d ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
          · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
        (fun r' idx' => by
          rw [hzeroSame, hwrUpd]; dsimp only [multiForwardingLaunch, fwdLaunch]
          by_cases heq : r' = d ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩
            rw [hsc]; simp [bumpMem, hold0, SignalOp.apply, w.read_same, hzEq, hwr0, d]
          · have hne : sigCellOf r' idx' ≠ fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r) := by
              change sigCellOf r' idx' ≠ fwdSigCell d (localRankOf r)
              rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
            simp only [bumpMem, SignalOp.apply, if_neg heq, Nat.add_zero]
            rw [w.read_other _ _ _ _ hne]
            exact inv.memSig r' idx')
        (fun q hq => by
          dsimp only [multiForwardingLaunch, fwdLaunch]; simp only [bumpMem, SignalOp.apply]
          have hne : q ≠ fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r) := by
            change q ≠ fwdSigCell d (localRankOf r); rw [← hsc]; exact hq d idx12
          rw [w.read_other _ _ _ _ hne])
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem meta_fire_p4 {K reach p w init g s mem pending v}
    (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 61) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 42 ≤ g.mEmit r % 61)
    (fire_ : Fire (multiForwardingLaunch K reach p w) s.toMachine
      (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hpnd := meta_pend_same inv r (by omega)
  have hval := metaStepKind_stepVal ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaRepStep metaFlagStep at hfire
  cases hk : metaStepKind ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [MetaStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case intraBarBump | intraBarWait | c14MetaWait | gr2Bump | localCopy0C7Quiet | gr3Bump | peCloseBump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr2Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / 61) + 2) * 2 ≤ g.gridBarCount r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp12 : (g.mEmit r / 61) * 27 + 12 < g.pEmit r := by
        unfold Ghost.gridBarCount metaGridArr pushGridArr at hge
        rw [show g.mEmit r % 61 = 45 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / 61
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp12, ?_⟩
            rw [show (g.mEmit r' / 61) * 61 + 45 = g.mEmit r' by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp12).1
          · have hlt0 : l' * 61 + 45 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case fwdWait srcLr =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨10 + srcLr.val, by omega⟩
      have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
      have hzEq : sigZeroCnt (g.mEmit r) idx12 = g.mEmit r / 61 + 1 := by
        unfold sigZeroCnt; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt g r idx12 = g.mEmit r / 61 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 61 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (fwdSigCell r srcLr)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hmLt : (g.mEmit r / 61) * 61 + (if localRankOf r = 0 then 37 else 41) < g.mEmit (rankOf (nodeOf r) srcLr) := by
        unfold sigWriteCnt fwdBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_neg (by omega)] at hwr
        have h1 : (⟨10 + srcLr.val - 10, by omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only; omega)
        rw [h1] at hwr
        rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hwr ⊢ <;> split_ifs at hwr <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega))
        (fun l' d lr hlt => by
          by_cases hnew : d = r ∧ l' = g.mEmit r / 61 ∧ lr = srcLr
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨mEmit_lt_metaGhostNext hmLt, ?_⟩
            have hi : (metaGhostNext g d s.history.length).mEmitIdx (rankOf (nodeOf d) lr)
                ((g.mEmit d / 61) * 61 + (if localRankOf d = 0 then 37 else 41)) =
                g.mEmitIdx (rankOf (nodeOf d) lr) ((g.mEmit d / 61) * 61 + (if localRankOf d = 0 then 37 else 41)) := by
              by_cases h : rankOf (nodeOf d) lr = d
              · rw [h]; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by rcases fin2_cases (localRankOf d) with hlr | hlr <;> simp [hlr] <;> omega)]
              · simp [metaGhostNext, h]
            rw [hi, show (g.mEmit d / 61) * 61 + 46 + lr.val = g.mEmit d by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt _ _ hmLt).1
          · have hlt0 : l' * 61 + 46 + lr.val < g.mEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 61 + 46 + lr.val ≠ g.mEmit d := by
                  intro heq; apply hnew; have := lr.isLt; have := srcLr.isLt
                  exact ⟨rfl, by omega, Fin.ext (by omega)⟩
                omega
              · simpa [metaGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordFwdWait l' d lr hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx (rankOf (nodeOf d) lr) (l' * 61 + (if localRankOf d = 0 then 37 else 41)) =
                g.mEmitIdx (rankOf (nodeOf d) lr) (l' * 61 + (if localRankOf d = 0 then 37 else 41)) := by
              by_cases h : rankOf (nodeOf d) lr = r
              · rw [h]; rw [h] at h1; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx d (l' * 61 + 46 + lr.val) =
                g.mEmitIdx d (l' * 61 + 46 + lr.val) := by
              by_cases h : d = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr3Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / 61) + 3) * 2 ≤ g.gridBarCount r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp17 : (g.mEmit r / 61) * 27 + 25 < g.pEmit r := by
        unfold Ghost.gridBarCount metaGridArr pushGridArr at hge
        rw [show g.mEmit r % 61 = 58 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / 61
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp17, ?_⟩
            rw [show (g.mEmit r' / 61) * 61 + 58 = g.mEmit r' by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp17).1
          · have hlt0 : l' * 61 + 58 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case peCloseWait =>
    simp only [mkStep, peCloseThresh, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (2 * (g.mEmit r / 61) + 2) * 4 ≤ g.peBarCount := by
        simp only [Machine.count?, peBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace peBar = _ at hcnt'
        rw [inv.cntPeBar] at hcnt'; subst hcnt'; exact hsat
      have hall49 : ∀ r₂ : Fin 4, (g.mEmit r / 61) * 61 + 59 < g.mEmit r₂ := by
        intro r₂; by_contra hle
        have hboundAll : ∀ r' : Fin 4, metaPeArr true (g.mEmit r') ≤ 2 * (g.mEmit r / 61) + 2 := by
          intro r'
          have hle50 : g.mEmit r' ≤ (g.mEmit r / 61) * 61 + 60 := by
            by_contra hgt; exact hle (inv.ordPeClose (g.mEmit r / 61) r' r₂ (by omega)).1
          unfold metaPeArr; split_ifs <;> omega
        have hboundR2 : metaPeArr true (g.mEmit r₂) ≤ 2 * (g.mEmit r / 61) + 1 := by
          unfold metaPeArr; split_ifs <;> omega
        have h0 := hboundAll 0; have h1 := hboundAll 1; have h2 := hboundAll 2; have h3 := hboundAll 3
        unfold Ghost.peBarCount at hge
        fin_cases r₂ <;> (try change metaPeArr true (g.mEmit 0) ≤ _ at hboundR2) <;>
          (try change metaPeArr true (g.mEmit 1) ≤ _ at hboundR2) <;>
          (try change metaPeArr true (g.mEmit 2) ≤ _ at hboundR2) <;>
          (try change metaPeArr true (g.mEmit 3) ≤ _ at hboundR2) <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega))
        (fun l' r₁ r₂ hlt => by
          by_cases hnew : r₁ = r ∧ l' = g.mEmit r / 61
          · rcases hnew with ⟨rfl, rfl⟩
            have h49 := hall49 r₂
            refine ⟨mEmit_lt_metaGhostNext h49, ?_⟩
            have hi2 : (metaGhostNext g r₁ s.history.length).mEmitIdx r₂ ((g.mEmit r₁ / 61) * 61 + 59) =
                g.mEmitIdx r₂ ((g.mEmit r₁ / 61) * 61 + 59) := by
              by_cases h : r₂ = r₁
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi2, show (g.mEmit r₁ / 61) * 61 + 60 = g.mEmit r₁ by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt r₂ _ h49).1
          · have hlt0 : l' * 61 + 60 < g.mEmit r₁ := by
              by_cases hr1 : r₁ = r
              · subst hr1; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r₁ / 61 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr1] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPeClose l' r₁ r₂ hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 61 + 60) = g.mEmitIdx r₁ (l' * 61 + 60) := by
              by_cases h : r₁ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 61 + 59) = g.mEmitIdx r₂ (l' * 61 + 59) := by
              by_cases h : r₂ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem push_fire_p1 {K reach p w init g s mem pending v}
    (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hstep : g.pEmit r % 27 < 12)
    (fire_ : Fire (multiForwardingLaunch K reach p w) s.toMachine
      (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInv K reach p w init (pushGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  have hord := push_ord_noTrigger inv r
  have hlLt : g.pEmit r / 27 < K := by omega
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold pushRepStep pushFlagStep at hfire
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [PushStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case gr1Bump | fence =>
    simp only [mkStep] at hfire; cases hfire
    have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 5 ∧
        g.pEmit r % 27 ≠ 6 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8 ∧ g.pEmit r % 27 ≠ 10 ∧ g.pEmit r % 27 ≠ 11 := by
      (try split_ifs at hval) <;> omega
    have hpnd := push_pend_same inv r ⟨hmodNe.2.1, hmodNe.2.2.1, hmodNe.2.2.2.2.2.1, hmodNe.2.2.2.2.2.2.1⟩
    exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 hmodNe.1) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
      (hord.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.2.2.2.2.1) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.2.2.2⟩]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.2.2.2⟩]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr1Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 1) * 2 ≤ g.gridBarCount r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm14 : (g.pEmit r / 27) * 61 + 14 < g.mEmit r := by
        unfold Ghost.gridBarCount metaGridArr pushGridArr at hge
        rw [show g.pEmit r % 27 = 1 by omega] at hge; split_ifs at hge <;> omega
      have hpnd := push_pend_same inv r (by omega)
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm14, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 1 = g.pEmit r' by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm14).1
          · have hlt0 : l' * 27 + 1 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case dataPut tn dLr =>
    cases hfire
    have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 5 ∧ g.pEmit r % 27 ≠ 6 ∧
        g.pEmit r % 27 ≠ 10 ∧ g.pEmit r % 27 ≠ 11 := by
      rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases dLr with rfl | rfl <;> simp at hval <;> omega
    let tag0 : TxTag := .data (g.pEmit r / 27) r (rankOf tn dLr)
    have hs0 : tag0.initStep = g.pEmit r := by
      simp only [tag0, TxTag.initStep, nodeOf_rankOf, localRankOf_rankOf]
      rcases fin2_cases tn with rfl | rfl <;> simp at hval ⊢ <;> omega
    have hnotDel0 : g.deliv tag0 = false := by
      cases hd : g.deliv tag0 with
      | false => rfl
      | true =>
        have hi := (inv.delivAt tag0 hd).2.1
        simp only [Ghost.tagInit, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi
        rw [show (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)).initStep = g.pEmit r from hs0] at hi; omega
    have hti0 : (pushGhostNext g r s.history.length).tagInit tag0 = true := by
      simp only [Ghost.tagInit, pushGhostNext, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [show (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)).initStep = g.pEmit r from hs0, Function.update_self]; omega
    have htii0 : (pushGhostNext g r s.history.length).tagInitIdx tag0 = s.history.length := by
      simp only [Ghost.tagInitIdx, pushGhostNext, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte]
      rw [show (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)).initStep = g.pEmit r from hs0, Function.update_self, Function.update_self]
    exact fwdInv_push_step_lift inv hltK hsegEq
      (fun o ho => by
        rcases List.mem_cons.mp ho with rfl | htl
        · exact ⟨tag0, hlLt, hti0, hnotDel0, rfl, rfl, htii0.symm, rfl⟩
        · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o htl
          have hti' : (pushGhostNext g r s.history.length).tagInit tag = true := by
            unfold Ghost.tagInit at h2 ⊢; cases hm : tag.isMeta with
            | true => simpa [hm, pushGhostNext] using h2
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext, decide_eq_true_eq] at h2 ⊢
              by_cases hrk : tag.rank = r
              · rw [hrk, Function.update_self]; rw [hrk] at h2; omega
              · rw [Function.update_of_ne hrk]; exact h2
          have htii' : (pushGhostNext g r s.history.length).tagInitIdx tag = g.tagInitIdx tag := by
            unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
            | true => simp [hm, pushGhostNext]
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
              by_cases hrk : tag.rank = r
              · simp only [Ghost.tagInit, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
                rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
              · rw [Function.update_of_ne hrk]
          exact ⟨tag, h1, hti', h3, h4, h5, by rw [htii']; exact h6, h7⟩)
      (fun tag h1 h2 h3 => by
        by_cases heq : tag = tag0
        · subst heq; exact ⟨_, List.mem_cons_self, rfl, rfl, htii0.symm⟩
        · have hti0' : g.tagInit tag = true := by
            unfold Ghost.tagInit at h2 ⊢; cases hm : tag.isMeta with
            | true => simpa [hm, pushGhostNext] using h2
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext, decide_eq_true_eq] at h2 ⊢
              by_cases hrk : tag.rank = r
              · rw [hrk, Function.update_self] at h2
                have hneS : tag.initStep ≠ g.pEmit r := fun hs =>
                  heq (TxTag.inj_of_owner_step hm hrk (hs.trans hs0.symm))
                rw [hrk]; omega
              · rwa [Function.update_of_ne hrk] at h2
          have htii' : (pushGhostNext g r s.history.length).tagInitIdx tag = g.tagInitIdx tag := by
            unfold Ghost.tagInitIdx; cases hm : tag.isMeta with
            | true => simp [hm, pushGhostNext]
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
              by_cases hrk : tag.rank = r
              · simp only [Ghost.tagInit, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti0'
                rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
              · rw [Function.update_of_ne hrk]
          obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 hti0' h3
          exact ⟨o, List.mem_cons_of_mem _ ho, h4, h5, by rw [htii']; exact h6⟩)
      (fun pre o mid o' post heq => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
          obtain ⟨rfl, htail⟩ := heq
          obtain ⟨tag, _, hti, _, _, _, hst, _⟩ := inv.pendingAll o' (by rw [htail]; simp)
          have hlt : o'.start < s.history.length := by
            rw [hst]; unfold Ghost.tagInitIdx
            cases hm : tag.isMeta with
            | false =>
              simp only [Ghost.tagInit, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
              exact (inv.pEmitAt tag.rank tag.initStep hti).1
            | true =>
              simp only [Ghost.tagInit, hm, ↓reduceIte, decide_eq_true_eq] at hti
              exact (inv.mEmitAt tag.rank tag.initStep hti).1
          dsimp only; omega
        | cons _ tl =>
          simp only [List.cons_append, List.cons.injEq] at heq
          exact inv.pendingNodup tl o mid o' post heq.2)
      (hord.1 hmodNe.1) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
      (hord.2.2.2.1 hmodNe.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.1, hmodNe.2.2.2.2⟩]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.1, hmodNe.2.2.2.2⟩]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case hop1Quiet tn =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : 4 * (g.pEmit r / 27) + (if tn = 0 then 2 else 4) ≤ g.pushDelivCnt r := by
        simp only [Machine.count?, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (.delivered (pushCta r)) = _ at hcnt'
        rw [inv.cntPushDeliv r] at hcnt'; subst hcnt'; exact hsat
      rcases fin2_cases tn with rfl | rfl
      · simp only [↓reduceIte] at hval hge
        have hle := pushDelivSum_le_at inv (r := r) hlLt (by omega)
        have hnot2 : g.deliv (.data (g.pEmit r / 27) r 2) = false := by
          cases hd : g.deliv (.data (g.pEmit r / 27) r 2) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep,
              show nodeOf 2 = 1 by decide, show nodeOf 3 = 1 by decide,
              show localRankOf 2 = 0 by decide, show localRankOf 3 = 1 by decide,
              show (1 : Fin 2) ≠ 0 by decide, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi; omega
        have hnot3 : g.deliv (.data (g.pEmit r / 27) r 3) = false := by
          cases hd : g.deliv (.data (g.pEmit r / 27) r 3) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep,
              show nodeOf 2 = 1 by decide, show nodeOf 3 = 1 by decide,
              show localRankOf 2 = 0 by decide, show localRankOf 3 = 1 by decide,
              show (1 : Fin 2) ≠ 0 by decide, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi; omega
        rw [hnot2, hnot3] at hle
        have hdel0 : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data (g.pEmit r / 27) r d) = true := by
          intro d hnd; fin_cases d <;> simp [nodeOf] at hnd <;>
            (cases h0 : g.deliv (.data (g.pEmit r / 27) r 0) <;> cases h1 : g.deliv (.data (g.pEmit r / 27) r 1) <;> simp [h0, h1, b2n] at hle ⊢ <;> omega)
        have hpnd := push_pend_same inv r (by omega)
        exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
          (fun l' s0 d hnd hlt => by
            by_cases hnew : s0 = r ∧ l' = g.pEmit r / 27
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel0 d hnd, ?_⟩
              rw [show (g.pEmit s0 / 27) * 27 + 5 = g.pEmit s0 by omega]
              simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel0 d hnd)).2.2.1
            · have hlt0 : l' * 27 + 5 < g.pEmit s0 := by
                by_cases hs : s0 = r
                · subst hs; simp only [pushGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.pEmit s0 / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [pushGhostNext, hs] using hlt
              obtain ⟨h1, h2⟩ := inv.ordPushQuiet0 l' s0 d hnd hlt0
              refine ⟨h1, ?_⟩
              by_cases hs : s0 = r
              · subst hs; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [pushGhostNext, hs]; exact h2)
          (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
      · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hval hge
        have hle := pushDelivSum_le_at inv (r := r) hlLt (by omega)
        have hdel1 : ∀ d : Fin 4, nodeOf d = 1 → g.deliv (.data (g.pEmit r / 27) r d) = true := by
          intro d hnd; fin_cases d <;> simp [nodeOf] at hnd <;>
            (cases h0 : g.deliv (.data (g.pEmit r / 27) r 0) <;> cases h1 : g.deliv (.data (g.pEmit r / 27) r 1) <;>
             cases h2 : g.deliv (.data (g.pEmit r / 27) r 2) <;> cases h3 : g.deliv (.data (g.pEmit r / 27) r 3) <;>
             simp [h0, h1, h2, h3, b2n] at hle ⊢ <;> omega)
        have hpnd := push_pend_same inv r (by omega)
        exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
          (hord.2.2.2.1 (by omega))
          (fun l' s0 d hnd hlt => by
            by_cases hnew : s0 = r ∧ l' = g.pEmit r / 27
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel1 d hnd, ?_⟩
              rw [show (g.pEmit s0 / 27) * 27 + 10 = g.pEmit s0 by omega]
              simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel1 d hnd)).2.2.1
            · have hlt0 : l' * 27 + 10 < g.pEmit s0 := by
                by_cases hs : s0 = r
                · subst hs; simp only [pushGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.pEmit s0 / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [pushGhostNext, hs] using hlt
              obtain ⟨h1, h2⟩ := inv.ordPushQuiet1 l' s0 d hnd hlt0
              refine ⟨h1, ?_⟩
              by_cases hs : s0 = r
              · subst hs; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [pushGhostNext, hs]; exact h2)
          (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
  case relaySig tn =>
    simp only [mkStep] at hfire
    cases hfire with
    | bump _ _ old hcnt' =>
      let rl := relayOf r tn
      let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
      have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r) := sigCellOf_relay rl (nodeOf r)
      have hmodVal : g.pEmit r % 27 = if tn = 0 then 6 else 11 := hval.symm
      have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧
          g.pEmit r % 27 ≠ 5 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8 ∧ g.pEmit r % 27 ≠ 10 := by
        rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal <;> omega
      have hm14 : (g.pEmit r / 27) * 61 + 14 < g.mEmit r :=
        (inv.ordGr1P (g.pEmit r / 27) r (by rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal <;> omega)).1
      have hpe : (g.pEmit r / 27) * 61 + 12 < g.mEmit rl := (inv.ordPeOpen (g.pEmit r / 27) r rl (by omega)).1
      have hwr0 : sigWriteCnt g rl idx12 = g.pEmit r / 27 := by
        unfold sigWriteCnt relayBumpCnt; dsimp only [idx12]
        rw [dif_neg (by omega), dif_pos (by omega)]
        have h1 : (⟨8 + (nodeOf r).val - 8, by omega⟩ : Fin 2) = nodeOf r := Fin.ext (by dsimp only; omega)
        have h2 : rankOf ⟨8 + (nodeOf r).val - 8, by omega⟩ (localRankOf rl) = r := by rw [h1]; simp [rl, relayOf]
        have h3 : nodeOf rl = tn := by simp [rl, relayOf]
        rw [h2, h3]; rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal ⊢ <;> omega
      have hzGe : g.pEmit r / 27 + 1 ≤ sigZeroCnt (g.mEmit rl) idx12 := by
        unfold sigZeroCnt; dsimp only [idx12]; split_ifs <;> omega
      have hzEq : sigZeroCnt (g.mEmit rl) idx12 = g.pEmit r / 27 + 1 := by
        have := inv.sigLockstep rl idx12; omega
      have hcell := inv.memSig rl idx12; rw [hsc, hzEq, hwr0] at hcell
      simp only [show g.pEmit r / 27 + 1 ≠ 0 by omega, show g.pEmit r / 27 ≠ g.pEmit r / 27 + 1 by omega, ↓reduceIte] at hcell
      have hold0 : old = 0 := by
        have hr0 := hcnt' rfl
        change (s.mem.cell (relaySigCell rl (nodeOf r))).readAs .nat = some _ at hr0
        rw [hcell] at hr0; cases hr0; rfl
      have hwrUpd : ∀ r' idx', sigWriteCnt (pushGhostNext g r s.history.length) r' idx' =
          sigWriteCnt g r' idx' + (if r' = rl ∧ idx' = idx12 then 1 else 0) := by
        intro r' idx'; unfold sigWriteCnt
        by_cases c8 : idx'.val < 8
        · rw [dif_pos c8, dif_pos c8]
          have hne : ¬ (r' = rl ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]; rfl
        · rw [dif_neg c8, dif_neg c8]
          by_cases c10 : idx'.val < 10
          · rw [dif_pos c10, dif_pos c10]
            by_cases hr' : rankOf ⟨idx'.val - 8, by omega⟩ (localRankOf r') = r
            · simp only [pushGhostNext, hr', Function.update_self, relayBumpCnt_succ]
              by_cases heq : r' = rl ∧ idx' = idx12
              · rcases heq with ⟨rfl, rfl⟩
                have h3 : nodeOf rl = tn := by simp [rl, relayOf]
                rw [h3, if_pos hmodVal, if_pos ⟨rfl, rfl⟩]
              · rw [if_neg heq, Nat.add_zero, if_neg (by
                  intro hmatch; apply heq
                  have hlr : localRankOf r' = localRankOf r := by have := congrArg localRankOf hr'; simpa using this
                  have hnr : (⟨idx'.val - 8, by omega⟩ : Fin 2) = nodeOf r := by have := congrArg nodeOf hr'; simpa using this
                  have htn : nodeOf r' = tn := by
                    rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases (nodeOf r') with hn' | hn' <;>
                      simp [hn'] at hmodVal hmatch ⊢ <;> omega
                  exact ⟨by rw [← rankOf_node_local r', htn, hlr]; rfl, Fin.ext (by have := congrArg Fin.val hnr; simp [idx12] at this ⊢; omega)⟩), Nat.add_zero]
            · simp only [pushGhostNext, Function.update_of_ne hr']
              rw [if_neg (by
                rintro ⟨rfl, rfl⟩; apply hr'
                have h1 : (⟨idx12.val - 8, by omega⟩ : Fin 2) = nodeOf r := Fin.ext (by simp [idx12])
                rw [h1]; simp [rl, relayOf]), Nat.add_zero]
          · rw [dif_neg c10, dif_neg c10]
            have hne : ¬ (r' = rl ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c10; omega
            rw [if_neg hne, Nat.add_zero]; rfl
      have hpnd := push_pend_same inv r ⟨hmodNe.2.1, hmodNe.2.2.1, hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.1⟩
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 hmodNe.1) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (hord.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.2.2.2) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx' => by
          rw [hwrUpd]; by_cases heq : r' = rl ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
          · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
        (fun r' idx' => by
          rw [hwrUpd]; dsimp only [multiForwardingLaunch, fwdLaunch]
          by_cases heq : r' = rl ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩
            rw [hsc]; simp [bumpMem, hold0, SignalOp.apply, w.read_same, hzEq, hwr0, rl]
          · have hne : sigCellOf r' idx' ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
              change sigCellOf r' idx' ≠ relaySigCell rl (nodeOf r)
              rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
            simp only [bumpMem, SignalOp.apply, if_neg heq, Nat.add_zero]
            rw [w.read_other _ _ _ _ hne]
            exact inv.memSig r' idx')
        (fun q hq => by
          dsimp only [multiForwardingLaunch, fwdLaunch]; simp only [bumpMem, SignalOp.apply]
          have hne : q ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
            change q ≠ relaySigCell rl (nodeOf r); rw [← hsc]; exact hq rl idx12
          rw [w.read_other _ _ _ _ hne])
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem push_fire_p2 {K reach p w init g s mem pending v}
    (inv : FwdInv K reach p w init g s) (r : Fin 4)
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hstep : 12 ≤ g.pEmit r % 27)
    (fire_ : Fire (multiForwardingLaunch K reach p w) s.toMachine
      (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInv K reach p w init (pushGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  have hord := push_ord_noTrigger inv r
  have hpnd := push_pend_same inv r (by omega)
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold pushRepStep pushFlagStep at hfire
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [PushStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case gr2Bump | localCopy1C7Quiet | gr3Bump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
      (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr2Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 2) * 2 ≤ g.gridBarCount r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm42 : (g.pEmit r / 27) * 61 + 44 < g.mEmit r := by
        unfold Ghost.gridBarCount metaGridArr pushGridArr at hge
        rw [show g.pEmit r % 27 = 13 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm42, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 13 = g.pEmit r' by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm42).1
          · have hlt0 : l' * 27 + 13 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case fwdWait srcLr =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨10 + srcLr.val, by omega⟩
      have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
      have hm42 : (g.pEmit r / 27) * 61 + 44 < g.mEmit r :=
        (inv.ordGr2P (g.pEmit r / 27) r (by omega)).1
      have hmLe48 : g.mEmit r ≤ (g.pEmit r / 27) * 61 + 58 := by
        by_contra hgt
        have hp17 := (inv.ordGr3M (g.pEmit r / 27) r (by omega)).1; omega
      have hzEq : sigZeroCnt (g.mEmit r) idx12 = g.pEmit r / 27 + 1 := by
        unfold sigZeroCnt; dsimp only [idx12]; split_ifs <;> omega
      have hwr : sigWriteCnt g r idx12 = g.pEmit r / 27 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.pEmit r / 27 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (fwdSigCell r srcLr)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hmLt : (g.pEmit r / 27) * 61 + (if localRankOf r = 0 then 37 else 41) < g.mEmit (rankOf (nodeOf r) srcLr) := by
        unfold sigWriteCnt fwdBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_neg (by omega)] at hwr
        have h1 : (⟨10 + srcLr.val - 10, by omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only; omega)
        rw [h1] at hwr
        rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hwr ⊢ <;> split_ifs at hwr <;> omega
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega))
        (fun l' d lr hlt => by
          by_cases hnew : d = r ∧ l' = g.pEmit r / 27 ∧ lr = srcLr
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hmLt, ?_⟩
            rw [show (g.pEmit d / 27) * 27 + 14 + lr.val = g.pEmit d by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt _ _ hmLt).1
          · have hlt0 : l' * 27 + 14 + lr.val < g.pEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [pushGhostNext, Function.update_self] at hlt
                have hne : l' * 27 + 14 + lr.val ≠ g.pEmit d := by
                  intro heq; apply hnew; have := lr.isLt; have := srcLr.isLt
                  exact ⟨rfl, by omega, Fin.ext (by omega)⟩
                omega
              · simpa [pushGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hd]; exact h2)
        (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case c14MetaWait src k' =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨src.val * 2 + k'.val, by have := src.isLt; have := k'.isLt; omega⟩
      have hsc : sigCellOf r idx12 = metaSigCell r src k' := sigCellOf_meta r src k'
      have hm44 : (g.pEmit r / 27) * 61 + 44 < g.mEmit r :=
        (inv.ordGr2P (g.pEmit r / 27) r (by have := src.isLt; have := k'.isLt; omega)).1
      have hmLe58 : g.mEmit r ≤ (g.pEmit r / 27) * 61 + 58 := by
        by_contra hgt
        have hp25 := (inv.ordGr3M (g.pEmit r / 27) r (by omega)).1
        have := src.isLt; have := k'.isLt; omega
      have hzEq : sigZeroCnt (g.mEmit r) idx12 = g.pEmit r / 27 + 1 := by
        unfold sigZeroCnt; dsimp only [idx12]; split_ifs <;> omega
      have hwr : sigWriteCnt g r idx12 = g.pEmit r / 27 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.pEmit r / 27 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (metaSigCell r src k')).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hdel : g.deliv (metaTag (g.pEmit r / 27) src r k') = true := by
        unfold sigWriteCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_pos (by have := src.isLt; have := k'.isLt; omega)] at hwr
        have h1 : (⟨(src.val * 2 + k'.val) / 2, by have := src.isLt; have := k'.isLt; omega⟩ : Fin 4) = src :=
          Fin.ext (by dsimp only; have := src.isLt; have := k'.isLt; omega)
        have h2 : (⟨(src.val * 2 + k'.val) % 2, by omega⟩ : Fin 2) = k' :=
          Fin.ext (by dsimp only; have := k'.isLt; omega)
        rw [h1, h2] at hwr
        exact ((inv.metaDelivEq r src k').2 (g.pEmit r / 27) (by omega)).mpr (by omega)
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (fun l' d s0 k0 hlt => by
          by_cases hnew : d = r ∧ l' = g.pEmit r / 27 ∧ s0 = src ∧ k0 = k'
          · rcases hnew with ⟨rfl, rfl, rfl, rfl⟩
            refine ⟨hdel, ?_⟩
            rw [show (g.pEmit d / 27) * 27 + 16 + 2 * s0.val + k0.val = g.pEmit d by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ hdel).2.2.1
          · have hlt0 : l' * 27 + 16 + 2 * s0.val + k0.val < g.pEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [pushGhostNext, Function.update_self] at hlt
                have hne : l' * 27 + 16 + 2 * s0.val + k0.val ≠ g.pEmit d := by
                  intro heq; apply hnew
                  have := s0.isLt; have := k0.isLt; have := src.isLt; have := k'.isLt
                  have hm1 : (l' * 27 + 16 + 2 * s0.val + k0.val) % 27 = 16 + 2 * s0.val + k0.val := by omega
                  exact ⟨rfl, by omega, Fin.ext (by omega), Fin.ext (by omega)⟩
                omega
              · simpa [pushGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPushMetaWait l' d s0 k0 hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hd]; exact h2)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by have := src.isLt; have := k'.isLt; omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by have := src.isLt; have := k'.isLt; omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr3Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 3) * 2 ≤ g.gridBarCount r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm47 : (g.pEmit r / 27) * 61 + 57 < g.mEmit r := by
        unfold Ghost.gridBarCount metaGridArr pushGridArr at hge
        rw [show g.pEmit r % 27 = 26 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm47, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 26 = g.pEmit r' by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm47).1
          · have hlt0 : l' * 27 + 26 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem fwdInv_step_fire {K reach p w init g s u a h tl k final values}
    (inv : FwdInv K reach p w init g s)
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (multiForwardingLaunch K reach p w) a s.toMachine (h :: tl) final values)
    (hu : u = { final with pc := Function.update s.pc a (some (.ready (k values))) }) :
    ∃ g', FwdInv K reach p w init g' u := by
  subst hu
  cases events with
  | @cons _ _ mem pending v _ _ _ _ _ _ fire_ rest =>
    cases hr : agentRole a with
    | none => rw [inv.pcNone a hr] at atPC; cases atPC
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hltK, hsegEq, hpc⟩ | ⟨_, _, hpc⟩
        · rw [hpc] at atPC; cases atPC
        · rw [hpc] at atPC; cases atPC; cases rest
          refine ⟨metaGhostNext g r s.history.length, ?_⟩
          by_cases h16 : g.mEmit r % 61 < 16
          · exact meta_fire_p0 inv r hltK hsegEq h16 fire_
          · by_cases h34 : g.mEmit r % 61 < 34
            · exact meta_fire_p12 inv r hltK hsegEq ⟨by omega, h34⟩ fire_
            · by_cases h42 : g.mEmit r % 61 < 42
              · exact meta_fire_p3 inv r hltK hsegEq ⟨by omega, h42⟩ fire_
              · exact meta_fire_p4 inv r hltK hsegEq (by omega) fire_
        · rw [hpc] at atPC; cases atPC
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hltK, hsegEq, hpc⟩ | ⟨_, _, hpc⟩
        · rw [hpc] at atPC; cases atPC
        · rw [hpc] at atPC; cases atPC; cases rest
          refine ⟨pushGhostNext g r s.history.length, ?_⟩
          by_cases h12 : g.pEmit r % 27 < 12
          · exact push_fire_p1 inv r hltK hsegEq h12 fire_
          · exact push_fire_p2 inv r hltK hsegEq (by omega) fire_
        · rw [hpc] at atPC; cases atPC

private theorem fwdInv_step_deliver {K reach p w init g s u pre post o b old}
    (hfits : p.FitsRelay)
    (inv : FwdInv K reach p w init g s)
    (hout : s.pending = pre ++ o :: post)
    (hbound : o.transfer.completion = some b)
    (hcnt : b.op = .add → s.toMachine.count? (multiForwardingLaunch K reach p w).initialCount b.counter = some old)
    (hu : u = { s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }) :
    ∃ g', FwdInv K reach p w init g' u := by
  subst hu
  obtain ⟨tag, htagK, htagInit, htagNotDeliv, hown, htr, hstart, hvals⟩ :=
    inv.pendingAll o (by rw [hout]; simp)
  have htrApp : ({ s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hstartLt : o.start < s.history.length := by
    rw [hstart]; unfold Ghost.tagInitIdx
    cases hm : tag.isMeta
    · simp only [Ghost.tagInit, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at htagInit
      exact (inv.pEmitAt tag.rank tag.initStep htagInit).1
    · simp only [Ghost.tagInit, hm, ↓reduceIte, decide_eq_true_eq] at htagInit
      exact (inv.mEmitAt tag.rank tag.initStep htagInit).1
  -- Update ghost depending on `tag`
  let g' : Ghost :=
    match tag with
    | .split _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        metaDelivCnt := fun d' s' k' => if d' = d ∧ s' = s0 ∧ k' = 0 then g.metaDelivCnt d' s' k' + 1 else g.metaDelivCnt d' s' k' }
    | .offset _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        metaDelivCnt := fun d' s' k' => if d' = d ∧ s' = s0 ∧ k' = 1 then g.metaDelivCnt d' s' k' + 1 else g.metaDelivCnt d' s' k' }
    | .data _ s0 _ =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        pushDelivCnt := Function.update g.pushDelivCnt s0 (g.pushDelivCnt s0 + 1) }
    | .fwd _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        fwdDelivCnt := Function.update g.fwdDelivCnt (relayOf s0 (nodeOf d)) (g.fwdDelivCnt (relayOf s0 (nodeOf d)) + 1) }
  have hdelivEq : g'.deliv = Function.update g.deliv tag true := by cases tag <;> rfl
  have hdelivIdxEq : g'.delivIdx = Function.update g.delivIdx tag s.history.length := by cases tag <;> rfl
  have hmSegEq : g'.mSeg = g.mSeg := by cases tag <;> rfl
  have hmEmitEq : g'.mEmit = g.mEmit := by cases tag <;> rfl
  have hpSegEq : g'.pSeg = g.pSeg := by cases tag <;> rfl
  have hpEmitEq : g'.pEmit = g.pEmit := by cases tag <;> rfl
  have hmSegIdxEq : g'.mSegIdx = g.mSegIdx := by cases tag <;> rfl
  have hmEmitIdxEq : g'.mEmitIdx = g.mEmitIdx := by cases tag <;> rfl
  have hpSegIdxEq : g'.pSegIdx = g.pSegIdx := by cases tag <;> rfl
  have hpEmitIdxEq : g'.pEmitIdx = g.pEmitIdx := by cases tag <;> rfl
  have htagInitEq : ∀ t, g'.tagInit t = g.tagInit t := fun t => by simp [Ghost.tagInit, hmEmitEq, hpEmitEq]
  have htagInitIdxEq : ∀ t, g'.tagInitIdx t = g.tagInitIdx t := fun t => by simp [Ghost.tagInitIdx, hmEmitIdxEq, hpEmitIdxEq]
  have hpeEq : g'.peBarCount = g.peBarCount := by simp [Ghost.peBarCount, hmEmitEq]
  have hgrEq : ∀ r', g'.gridBarCount r' = g.gridBarCount r' := fun r' => by simp [Ghost.gridBarCount, hmEmitEq, hpEmitEq]
  -- Pending preservation (exact nodup elimination)
  have hpAll' : ∀ o' ∈ pre ++ post, ∃ t : TxTag, t.launch < K ∧ g'.tagInit t = true ∧ g'.deliv t = false ∧
      o'.owner = t.owner ∧ o'.transfer = t.transfer p ∧ o'.start = g'.tagInitIdx t ∧ o'.values = none := by
    intro o' ho'
    have hmem : o' ∈ s.pending := by
      rw [hout]
      rcases List.mem_append.mp ho' with hpre | hpost
      · exact List.mem_append_left _ hpre
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ hpost)
    obtain ⟨t, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o' hmem
    have hneStart : o'.start ≠ o.start := by
      rcases List.mem_append.mp ho' with hpre | hpost
      · obtain ⟨a1, a2, rfl⟩ := List.append_of_mem hpre
        exact inv.pendingNodup a1 o' a2 o post (by simpa [List.append_assoc] using hout)
      · obtain ⟨a1, a2, rfl⟩ := List.append_of_mem hpost
        exact (inv.pendingNodup pre o a1 o' a2 (by simpa [List.append_assoc] using hout)).symm
    have hneT : t ≠ tag := fun heq => hneStart (by rw [h6, hstart, heq])
    refine ⟨t, h1, by rw [htagInitEq]; exact h2, by rw [hdelivEq, Function.update_of_ne hneT]; exact h3,
      h4, h5, by rw [htagInitIdxEq]; exact h6, h7⟩
  have hpTag' : ∀ t : TxTag, t.launch < K → g'.tagInit t = true → g'.deliv t = false →
      ∃ o' ∈ pre ++ post, o'.owner = t.owner ∧ o'.transfer = t.transfer p ∧ o'.start = g'.tagInitIdx t := by
    intro t h1 h2 h3
    rw [htagInitEq] at h2
    have hneT : t ≠ tag := fun heq => by rw [hdelivEq, heq, Function.update_self] at h3; cases h3
    rw [hdelivEq, Function.update_of_ne hneT] at h3
    obtain ⟨o', ho', h4, h5, h6⟩ := inv.pendingOfTag t h1 h2 h3
    rw [hout] at ho'
    rcases List.mem_append.mp ho' with hpre | hpost
    · exact ⟨o', List.mem_append_left _ hpre, h4, h5, by rw [htagInitIdxEq]; exact h6⟩
    · rcases List.mem_cons.mp hpost with rfl | htl
      · exfalso; apply hneT
        have hstartEq : g.tagInitIdx t = g.tagInitIdx tag := h6.symm.trans hstart
        -- Distinct tags have distinct history initiation indices!
        cases hm1 : t.isMeta <;> cases hm2 : tag.isMeta
        · simp only [Ghost.tagInit, Ghost.tagInitIdx, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.pEmitAt t.rank t.initStep h2).2
          have h2' := (inv.pEmitAt tag.rank tag.initStep htagInit).2
          rw [hstartEq, h2'] at h1'
          have hrk : t.rank = tag.rank :=
            pushCta_inj (Occurrence.issued.inj (Option.some.inj h1')).1.symm
          have hst : t.initStep = tag.initStep := by
            by_contra hne
            have hlt : t.initStep < tag.initStep ∨ tag.initStep < t.initStep := by omega
            rcases hlt with hlt | hlt
            · have hm := pEmitIdx_mono inv hlt (hrk ▸ htagInit); rw [hrk] at hstartEq hm; omega
            · have hm := pEmitIdx_mono inv hlt (hrk ▸ h2); rw [hrk] at hstartEq; omega
          exact TxTag.inj_of_owner_step (hm1.trans hm2.symm) hrk hst
        · simp only [Ghost.tagInit, Ghost.tagInitIdx, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.pEmitAt t.rank t.initStep h2).2
          have h2' := (inv.mEmitAt tag.rank tag.initStep htagInit).2
          rw [hstartEq, h2'] at h1'
          exact absurd (Occurrence.issued.inj (Option.some.inj h1')).1 (metaCta_ne_pushCta tag.rank t.rank)
        · simp only [Ghost.tagInit, Ghost.tagInitIdx, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.mEmitAt t.rank t.initStep h2).2
          have h2' := (inv.pEmitAt tag.rank tag.initStep htagInit).2
          rw [hstartEq, h2'] at h1'
          exact absurd (Occurrence.issued.inj (Option.some.inj h1')).1.symm (metaCta_ne_pushCta t.rank tag.rank)
        · simp only [Ghost.tagInit, Ghost.tagInitIdx, hm1, hm2, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.mEmitAt t.rank t.initStep h2).2
          have h2' := (inv.mEmitAt tag.rank tag.initStep htagInit).2
          rw [hstartEq, h2'] at h1'
          have hrk : t.rank = tag.rank :=
            metaCta_inj (Occurrence.issued.inj (Option.some.inj h1')).1.symm
          have hst : t.initStep = tag.initStep := by
            by_contra hne
            have hlt : t.initStep < tag.initStep ∨ tag.initStep < t.initStep := by omega
            rcases hlt with hlt | hlt
            · have hm := mEmitIdx_mono inv hlt (hrk ▸ htagInit); rw [hrk] at hstartEq hm; omega
            · have hm := mEmitIdx_mono inv hlt (hrk ▸ h2); rw [hrk] at hstartEq; omega
          exact TxTag.inj_of_owner_step (hm1.trans hm2.symm) hrk hst
      · exact ⟨o', List.mem_append_right _ htl, h4, h5, by rw [htagInitIdxEq]; exact h6⟩
  have hpNd' : ∀ pre' o₁ mid o₂ post', pre ++ post = pre' ++ o₁ :: mid ++ o₂ :: post' → o₁.start ≠ o₂.start := by
    intro pre' o₁ mid o₂ post' heq
    have heqR : pre ++ post = pre' ++ (o₁ :: mid ++ o₂ :: post') := by simpa [List.append_assoc] using heq
    have hsplit : ∃ a b c, pre ++ o :: post = a ++ o₁ :: b ++ o₂ :: c := by
      have hlen : pre.length ≤ pre'.length ∨ pre'.length < pre.length ∧ pre.length ≤ pre'.length + 1 + mid.length ∨ pre'.length + 1 + mid.length < pre.length := by omega
      rcases hlen with h1 | ⟨h1, h2⟩ | h3
      · have hpostEq : post = pre'.drop pre.length ++ o₁ :: mid ++ o₂ :: post' := by
          have := congrArg (List.drop pre.length) heqR
          rw [List.drop_left, List.drop_append_of_le_length h1] at this
          simpa [List.append_assoc] using this
        refine ⟨pre ++ o :: pre'.drop pre.length, mid, post', ?_⟩
        rw [hpostEq]; simp [List.append_assoc]
      · have h1' : pre' = pre.take pre'.length := by
          have := congrArg (List.take pre'.length) heqR
          rw [List.take_append_of_le_length (Nat.le_of_lt h1), List.take_left] at this; exact this.symm
        have hd1 : pre.drop pre'.length ++ post = o₁ :: mid ++ o₂ :: post' := by
          have := congrArg (List.drop pre'.length) heqR
          rw [List.drop_append_of_le_length (Nat.le_of_lt h1), List.drop_left] at this; exact this
        have hne : pre.drop pre'.length ≠ [] := by simp; omega
        obtain ⟨x, xs, hxs⟩ := List.exists_cons_of_ne_nil hne
        rw [hxs] at hd1; simp only [List.cons_append, List.cons.injEq] at hd1
        obtain ⟨rfl, hmidEq⟩ := hd1
        have hxsl : xs.length ≤ mid.length := by
          have := congrArg List.length hxs; simp at this; omega
        have hpostEq : post = mid.drop xs.length ++ o₂ :: post' := by
          have := congrArg (List.drop xs.length) hmidEq
          rw [List.drop_left, List.drop_append_of_le_length hxsl] at this; exact this
        refine ⟨pre', xs ++ o :: mid.drop xs.length, post', ?_⟩
        conv_lhs => rw [← List.take_append_drop pre'.length pre, ← h1', hxs, hpostEq]
        simp [List.append_assoc]
      · have hpreEq : pre' ++ o₁ :: mid ++ [o₂] = pre.take (pre'.length + 1 + mid.length + 1) := by
          have hle : pre'.length + 1 + mid.length + 1 ≤ pre.length := by omega
          have := congrArg (List.take (pre'.length + 1 + mid.length + 1)) heq
          rw [List.take_append_of_le_length hle] at this
          have htakeR : (pre' ++ o₁ :: mid ++ o₂ :: post').take (pre'.length + 1 + mid.length + 1) = pre' ++ o₁ :: mid ++ [o₂] := by
            have heqA : pre' ++ o₁ :: mid ++ o₂ :: post' = (pre' ++ o₁ :: mid ++ [o₂]) ++ post' := by simp [List.append_assoc]
            rw [heqA, List.take_left' (by simp; omega)]
          rw [htakeR] at this; exact this.symm
        refine ⟨pre', mid, pre.drop (pre'.length + 1 + mid.length + 1) ++ o :: post, ?_⟩
        conv_lhs => rw [← List.take_append_drop (pre'.length + 1 + mid.length + 1) pre, ← hpreEq]
        simp [List.append_assoc]
    obtain ⟨a, b', c, hfull⟩ := hsplit
    exact inv.pendingNodup a o₁ b' o₂ c (hout.trans hfull)
  -- Helper: lift deliv-based ordering lemmas
  have hdelivAt' : ∀ t : TxTag, g'.deliv t = true →
      t.launch < K ∧ g'.tagInit t = true ∧
      g'.delivIdx t < (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).length ∧
      g'.tagInitIdx t < g'.delivIdx t ∧
      (s.history ++ [Occurrence.delivered o.owner o.transfer o.start])[g'.delivIdx t]? =
        some (Occurrence.delivered t.owner (t.transfer p) (g'.tagInitIdx t)) := by
    intro t ht
    rw [hdelivEq] at ht; rw [hdelivIdxEq, htagInitEq, htagInitIdxEq]
    by_cases heq : t = tag
    · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
      exact ⟨htagK, htagInit, by omega, hstart ▸ hstartLt, by rw [hist_getElem?_append_self, hown, htr, hstart]⟩
    · rw [Function.update_of_ne heq] at ht ⊢
      obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt t ht
      exact ⟨h1, h2, by simp; omega, h4, by rw [hist_getElem?_append_left h3, h5]⟩
  have hhistEx' : ∀ idx x, (s.history ++ [.delivered o.owner o.transfer o.start])[idx]? = some x →
      (∃ r' k', k' < g'.mSeg r' ∧ idx = g'.mSegIdx r' k') ∨
      (∃ r' k', k' < g'.mEmit r' ∧ idx = g'.mEmitIdx r' k') ∨
      (∃ r' k', k' < g'.pSeg r' ∧ idx = g'.pSegIdx r' k') ∨
      (∃ r' k', k' < g'.pEmit r' ∧ idx = g'.pEmitIdx r' k') ∨
      (∃ t, g'.deliv t = true ∧ idx = g'.delivIdx t) := by
    intro idx x hx
    by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | h | h | h | ⟨t, hd, rfl⟩
      · exact Or.inl (by simpa [hmSegEq, hmSegIdxEq] using h)
      · exact Or.inr (Or.inl (by simpa [hmEmitEq, hmEmitIdxEq] using h))
      · exact Or.inr (Or.inr (Or.inl (by simpa [hpSegEq, hpSegIdxEq] using h)))
      · exact Or.inr (Or.inr (Or.inr (Or.inl (by simpa [hpEmitEq, hpEmitIdxEq] using h))))
      · have hne : t ≠ tag := fun heq => by rw [heq, htagNotDeliv] at hd; cases hd
        have h5 : ∃ t', g'.deliv t' = true ∧ g.delivIdx t = g'.delivIdx t' :=
          ⟨t, by rw [hdelivEq, Function.update_of_ne hne]; exact hd,
           by rw [hdelivIdxEq, Function.update_of_ne hne]⟩
        simp [h5]
    · have heq : idx = s.history.length := by
        have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
      subst heq
      have h5 : ∃ t', g'.deliv t' = true ∧ s.history.length = g'.delivIdx t' :=
        ⟨tag, by rw [hdelivEq, Function.update_self], by rw [hdelivIdxEq, Function.update_self]⟩
      simp [h5]
  -- Helper: existing deliv order invariants only consult tags with `g.deliv t = true`, so `t ≠ tag`!
  have hdelivOld : ∀ t, g.deliv t = true → g'.deliv t = true ∧ g'.delivIdx t = g.delivIdx t := by
    intro t hd
    have hne : t ≠ tag := fun heq => by rw [heq, htagNotDeliv] at hd; cases hd
    rw [hdelivEq, hdelivIdxEq, Function.update_of_ne hne, Function.update_of_ne hne]; exact ⟨hd, rfl⟩
  -- Now handle each of the 4 `tag` constructors for counts, signals, and memory!
  cases tag with
  | split l s0 d =>
    simp only [TxTag.transfer, splitPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    -- Prove `g.metaDelivCnt d s0 0 = l` and `sigZeroCnt (g.mEmit d) idx = l + 1`!
    have hcntEq : g.metaDelivCnt d s0 0 = l := by
      have hnotLt : ¬ (l < g.metaDelivCnt d s0 0) := fun hlt => by
        have hd := ((inv.metaDelivEq d s0 0).2 l htagK).mpr hlt
        simp [metaTag] at hd; rw [hd] at htagNotDeliv; cases htagNotDeliv
      have hle : l ≤ g.metaDelivCnt d s0 0 := by
        cases l with
        | zero => exact Nat.zero_le _
        | succ l0 =>
          have hinit' : (l0 + 1) * 61 + 16 + 2 * d.val < g.mEmit s0 := by
            simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using htagInit
          have hdClose : l0 * 61 + 59 < g.mEmit d := (inv.ordPeClose l0 s0 d (by omega)).1
          have hd0 := (inv.ordMetaWait l0 d s0 0 (by omega)).1
          have hlK : l0 + 1 < K := htagK
          have hlt0 := ((inv.metaDelivEq d s0 0).2 l0 (by omega)).mp hd0
          omega
      omega
    let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by omega⟩
    have hpe : l * 61 + 12 < g.mEmit d := by
      have hinit' : l * 61 + 16 + 2 * d.val < g.mEmit s0 := by
        simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using htagInit
      exact (inv.ordPeOpen l s0 d (by omega)).1
    have hwr0 : sigWriteCnt g d idx12 = l := by
      unfold sigWriteCnt; dsimp only [idx12]; rw [dif_pos (by omega)]
      have h1 : (s0.val * 2 + 0) / 2 = s0.val := by omega
      have h2 : (s0.val * 2 + 0) % 2 = 0 := by omega
      simp [h1, h2, hcntEq]
    have hzEq : sigZeroCnt (g.mEmit d) idx12 = l + 1 := by
      have hls := inv.sigLockstep d idx12
      have hzGe : l + 1 ≤ sigZeroCnt (g.mEmit d) idx12 := by
        unfold sigZeroCnt; dsimp only [idx12]; have := s0.isLt; split_ifs <;> omega
      omega
    have hcell := inv.memSig d idx12
    have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
    rw [hsc, hzEq, hwr0] at hcell
    simp only [show l + 1 ≠ 0 by omega, show l ≠ l + 1 by omega, ↓reduceIte] at hcell
    have hold0 : old = 0 := by
      have hr0 := hcnt rfl
      change (s.mem.cell (metaSigCell d s0 0)).readAs .nat = some old at hr0
      rw [hcell] at hr0; cases hr0; rfl
    subst hold0
    have hdm : deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 0), .add, 1, .shmem .release⟩ 0 =
        w.put (w.put s.mem (recvSplitsCell l d s0) (.of .nat (p.count s0 d))) (metaSigCell d s0 0) (.of .nat 1) := by
      unfold deliverMemory; rw [hvals, htr]
      simp [splitPut, bumpMem, SignalOp.apply, inv.memInSplits s0 d]
    have hdmCell : ∀ q, (deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 0), .add, 1, .shmem .release⟩ 0).cell q =
        if q = metaSigCell d s0 0 then .of .nat 1
        else if q = recvSplitsCell l d s0 then .of .nat (p.count s0 d)
        else s.mem.cell q := by
      intro q; rw [hdm]
      by_cases h1 : q = metaSigCell d s0 0
      · subst h1; rw [w.read_same, if_pos rfl]
      · rw [if_neg h1, w.read_other _ _ _ _ h1]
        by_cases h2 : q = recvSplitsCell l d s0
        · subst h2; rw [w.read_same, if_pos rfl]
        · rw [if_neg h2, w.read_other _ _ _ _ h2]
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, splitPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, splitPut, intraBar, Ghost.intraBarCount, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, splitPut, gridBar, hgrEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]; simp [Event.bump?, splitPut, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]; simp [Event.bump?, splitPut, g'],
      ?_, ?_, ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      ?_, ?_,
      fun s' d' => by rw [hdmCell, if_neg (by simp [inSplitsCell, metaSigCell]), if_neg (by simp [inSplitsCell, recvSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmCell, if_neg (by simp [inputCell, metaSigCell]), if_neg (by simp [inputCell, recvSplitsCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [perNodeOffCell, metaSigCell]), if_neg (by simp [perNodeOffCell, recvSplitsCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [inOffCell, metaSigCell]), if_neg (by simp [inOffCell, recvSplitsCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmCell]
        by_cases heq : l' = l ∧ d' = d ∧ s' = s0
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [recvSplitsCell, metaSigCell]
        · have hneT : TxTag.split l' s' d' ≠ .split l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          have hneR : recvSplitsCell l' d' s' ≠ recvSplitsCell l d s0 := fun h => heq (by obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h; exact ⟨rfl, rfl, rfl⟩)
          rw [if_neg (by simp [recvSplitsCell, metaSigCell]), if_neg hneR]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmCell]; simp only [recvOffsetsCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("recv_offsets" : RegionName) ≠ "meta_signal" by decide,
          show ("recv_offsets" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outSplitsCell, metaSigCell]), if_neg (by simp [outSplitsCell, recvSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outOffCell, metaSigCell]), if_neg (by simp [outOffCell, recvSplitsCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.relayDataCell, relayCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("transfer_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("transfer_buffer" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.recvDataCell, recvCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("fwd_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("fwd_buffer" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmCell, if_neg (by simp [Params.outputDataCell, outputCell, metaSigCell]), if_neg (by simp [Params.outputDataCell, outputCell, recvSplitsCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmCell, if_neg (fun heq => hq (Or.inr (Or.inr (Or.inl ⟨d, idx12, by rw [hsc]; exact heq⟩)))),
          if_neg (fun heq => hq (Or.inr (Or.inl ⟨l, htagK, d, s0, Or.inl heq⟩)))]
        exact inv.memFrame q hq⟩
    · intro d' s' k'
      by_cases heq : d' = d ∧ s' = s0 ∧ k' = 0
      · rcases heq with ⟨rfl, rfl, rfl⟩
        have hlK : l < K := htagK
        simp only [g', metaTag, and_self, ↓reduceIte]
        refine ⟨by omega, fun l' hl' => ?_⟩
        by_cases hll : l' = l
        · subst hll; simp [hcntEq]
        · rw [Function.update_of_ne (by intro h; cases h; exact hll rfl)]
          have h0 := (inv.metaDelivEq d' s' 0).2 l' hl'
          simp only [metaTag, ↓reduceIte] at h0 ⊢
          rw [h0, hcntEq]; omega
      · simp only [g', heq, ↓reduceIte]
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .split l s0 d := by
          unfold metaTag; split_ifs with hk0
          · intro h; cases h; exact heq ⟨rfl, rfl, hk0⟩
          · intro h; cases h
        rw [Function.update_of_ne hne]; exact (inv.metaDelivEq d' s' k').2 l' hl'
    · intro r'; simpa [g', pushDelivSum] using inv.pushDelivEq r'
    · intro r'; simpa [g', fwdDelivSum] using inv.fwdDelivEq r'
    · intro r' idx
      have hwrUpd : sigWriteCnt g' r' idx = sigWriteCnt g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 0 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hwrUpd]; by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
      · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx
    · intro r' idx
      have hwrUpd : sigWriteCnt g' r' idx = sigWriteCnt g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 0 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hdmCell, hwrUpd]
      by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩
        rw [hsc]; simp [g', hzEq, hwr0]
      · have hne : sigCellOf r' idx ≠ metaSigCell d s0 0 := by
          rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
        have hne2 : sigCellOf r' idx ≠ recvSplitsCell l d s0 := by
          intro h; have := congrArg Addr.region h; unfold sigCellOf at this
          split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell, recvSplitsCell] at this
        rw [if_neg hne, if_neg hne2, if_neg heq, Nat.add_zero]; exact inv.memSig r' idx
  | offset l s0 d =>
    simp only [TxTag.transfer, offsetPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    have hcntEq : g.metaDelivCnt d s0 1 = l := by
      have hnotLt : ¬ (l < g.metaDelivCnt d s0 1) := fun hlt => by
        have hd := ((inv.metaDelivEq d s0 1).2 l htagK).mpr hlt
        simp [metaTag] at hd; rw [hd] at htagNotDeliv; cases htagNotDeliv
      have hle : l ≤ g.metaDelivCnt d s0 1 := by
        cases l with
        | zero => exact Nat.zero_le _
        | succ l0 =>
          have hinit' : (l0 + 1) * 61 + 17 + 2 * d.val < g.mEmit s0 := by
            simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using htagInit
          have hdClose : l0 * 61 + 59 < g.mEmit d := (inv.ordPeClose l0 s0 d (by omega)).1
          have hd0 := (inv.ordMetaWait l0 d s0 1 (by omega)).1
          have hlK : l0 + 1 < K := htagK
          have hlt0 := ((inv.metaDelivEq d s0 1).2 l0 (by omega)).mp hd0
          omega
      omega
    let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by omega⟩
    have hinit' : l * 61 + 17 + 2 * d.val < g.mEmit s0 := by
      simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using htagInit
    have hpe : l * 61 + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    have hwr0 : sigWriteCnt g d idx12 = l := by
      unfold sigWriteCnt; dsimp only [idx12]; rw [dif_pos (by omega)]
      have h1 : (s0.val * 2 + 1) / 2 = s0.val := by omega
      have h2 : (s0.val * 2 + 1) % 2 = 1 := by omega
      simp [h1, h2, hcntEq]
    have hzEq : sigZeroCnt (g.mEmit d) idx12 = l + 1 := by
      have hls := inv.sigLockstep d idx12
      have hzGe : l + 1 ≤ sigZeroCnt (g.mEmit d) idx12 := by
        unfold sigZeroCnt; dsimp only [idx12]; have := s0.isLt; split_ifs <;> omega
      omega
    have hcell := inv.memSig d idx12
    have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
    rw [hsc, hzEq, hwr0] at hcell
    simp only [show l + 1 ≠ 0 by omega, show l ≠ l + 1 by omega, ↓reduceIte] at hcell
    have hold0 : old = 0 := by
      have hr0 := hcnt rfl
      change (s.mem.cell (metaSigCell d s0 1)).readAs .nat = some old at hr0
      rw [hcell] at hr0; cases hr0; rfl
    subst hold0
    have hperNode := inv.memPerNodeOff s0 d (by have := (inv.mBounds s0).1; omega)
    have hdm : deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 1), .add, 1, .shmem .release⟩ 0 =
        w.put (w.put s.mem (recvOffsetsCell l d s0) (.of .nat (p.perNodeOffset s0 d))) (metaSigCell d s0 1) (.of .nat 1) := by
      unfold deliverMemory; rw [hvals, htr]
      simp [offsetPut, bumpMem, SignalOp.apply, hperNode]
    have hdmCell : ∀ q, (deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 1), .add, 1, .shmem .release⟩ 0).cell q =
        if q = metaSigCell d s0 1 then .of .nat 1
        else if q = recvOffsetsCell l d s0 then .of .nat (p.perNodeOffset s0 d)
        else s.mem.cell q := by
      intro q; rw [hdm]
      by_cases h1 : q = metaSigCell d s0 1
      · subst h1; rw [w.read_same, if_pos rfl]
      · rw [if_neg h1, w.read_other _ _ _ _ h1]
        by_cases h2 : q = recvOffsetsCell l d s0
        · subst h2; rw [w.read_same, if_pos rfl]
        · rw [if_neg h2, w.read_other _ _ _ _ h2]
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, offsetPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, offsetPut, intraBar, Ghost.intraBarCount, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, offsetPut, gridBar, hgrEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]; simp [Event.bump?, offsetPut, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]; simp [Event.bump?, offsetPut, g'],
      ?_, ?_, ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      ?_, ?_,
      fun s' d' => by rw [hdmCell, if_neg (by simp [inSplitsCell, metaSigCell]), if_neg (by simp [inSplitsCell, recvOffsetsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmCell, if_neg (by simp [inputCell, metaSigCell]), if_neg (by simp [inputCell, recvOffsetsCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [perNodeOffCell, metaSigCell]), if_neg (by simp [perNodeOffCell, recvOffsetsCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [inOffCell, metaSigCell]), if_neg (by simp [inOffCell, recvOffsetsCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmCell]; simp only [recvSplitsCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("recv_splits" : RegionName) ≠ "meta_signal" by decide,
          show ("recv_splits" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmCell]
        by_cases heq : l' = l ∧ d' = d ∧ s' = s0
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [recvOffsetsCell, metaSigCell]
        · have hneT : TxTag.offset l' s' d' ≠ .offset l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          have hneR : recvOffsetsCell l' d' s' ≠ recvOffsetsCell l d s0 := fun h => heq (by obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h; exact ⟨rfl, rfl, rfl⟩)
          rw [if_neg (by simp [recvOffsetsCell, metaSigCell]), if_neg hneR]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outSplitsCell, metaSigCell]), if_neg (by simp [outSplitsCell, recvOffsetsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outOffCell, metaSigCell]), if_neg (by simp [outOffCell, recvOffsetsCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.relayDataCell, relayCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("transfer_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("transfer_buffer" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.recvDataCell, recvCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("fwd_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("fwd_buffer" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmCell, if_neg (by simp [Params.outputDataCell, outputCell, metaSigCell]), if_neg (by simp [Params.outputDataCell, outputCell, recvOffsetsCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmCell, if_neg (fun heq => hq (Or.inr (Or.inr (Or.inl ⟨d, idx12, by rw [hsc]; exact heq⟩)))),
          if_neg (fun heq => hq (Or.inr (Or.inl ⟨l, htagK, d, s0, Or.inr heq⟩)))]
        exact inv.memFrame q hq⟩
    · intro d' s' k'
      by_cases heq : d' = d ∧ s' = s0 ∧ k' = 1
      · rcases heq with ⟨rfl, rfl, rfl⟩
        have hlK : l < K := htagK
        simp only [g', metaTag, and_self, ↓reduceIte]
        refine ⟨by omega, fun l' hl' => ?_⟩
        by_cases hll : l' = l
        · subst hll; simp [hcntEq]
        · rw [Function.update_of_ne (by intro h; cases h; exact hll rfl)]
          have h0 := (inv.metaDelivEq d' s' 1).2 l' hl'
          simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at h0 ⊢
          rw [h0, hcntEq]; omega
      · simp only [g', heq, ↓reduceIte]
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .offset l s0 d := by
          unfold metaTag; split_ifs with hk0
          · intro h; cases h
          · intro h; cases h; apply heq; refine ⟨rfl, rfl, ?_⟩; fin_cases k' <;> simp at hk0 ⊢
        rw [Function.update_of_ne hne]; exact (inv.metaDelivEq d' s' k').2 l' hl'
    · intro r'; simpa [g', pushDelivSum] using inv.pushDelivEq r'
    · intro r'; simpa [g', fwdDelivSum] using inv.fwdDelivEq r'
    · intro r' idx
      have hwrUpd : sigWriteCnt g' r' idx = sigWriteCnt g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 1 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hwrUpd]; by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
      · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx
    · intro r' idx
      have hwrUpd : sigWriteCnt g' r' idx = sigWriteCnt g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 1 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hdmCell, hwrUpd]
      by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩
        rw [hsc]; simp [g', hzEq, hwr0]
      · have hne : sigCellOf r' idx ≠ metaSigCell d s0 1 := by
          rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
        have hne2 : sigCellOf r' idx ≠ recvOffsetsCell l d s0 := by
          intro h; have := congrArg Addr.region h; unfold sigCellOf at this
          split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell, recvOffsetsCell] at this
        rw [if_neg hne, if_neg hne2, if_neg heq, Nat.add_zero]; exact inv.memSig r' idx
  | data l s0 d =>
    simp only [TxTag.transfer, dataPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    have hndDst : ((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).Nodup := by
      rw [List.nodup_map_iff_inj_on List.nodup_range]
      intro k₁ hk₁ k₂ hk₂ heq
      rw [List.mem_range] at hk₁ hk₂
      have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk₁ | succ _ => omega
      exact (p.relayDataCell_inj hfits hH hk₁ hk₂ heq).2.2.2
    have hdm : deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old =
        (((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).zip
          ((List.range (p.count s0 d * p.H)).map (fun k => init.cell (p.sendDataCell s0 d k)))).foldl
          (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) s.mem := by
      unfold deliverMemory; rw [hvals, htr]
      simp only [dataPut, Option.getD_none, bumpMem, List.map_map]
      congr 2; exact List.map_congr_left fun k _ => inv.memInput s0 _
    have hdmOther : ∀ q, (∀ k < p.count s0 d * p.H, q ≠ p.relayDataCell l s0 d k) →
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hne; rw [hdm]
      apply foldl_put_other w _ s.mem
      intro pair hp
      obtain ⟨k, hk, rfl⟩ := zip_map_mem_elim _ _ _ hp
      exact (hne k (List.mem_range.mp hk)).symm
    have hdmAt : ∀ k < p.count s0 d * p.H,
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell (p.relayDataCell l s0 d k) =
          init.cell (p.sendDataCell s0 d k) := by
      intro k hk; rw [hdm]
      exact foldl_put_mem_nodup w _ s.mem (by rw [zip_map_fst]; exact hndDst)
        (zip_map_mem _ _ _ (List.mem_range.mpr hk))
    have hdmNonRel : ∀ q, q.region ≠ ("transfer_buffer" : RegionName) →
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q :=
      fun q hreg => hdmOther q (fun k _ heq => hreg (by rw [heq]; rfl))
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, dataPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, dataPut, intraBar, Ghost.intraBarCount, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, dataPut, gridBar, hgrEq],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]
        by_cases hr' : r' = s0
        · subst hr'; simp [g', Event.bump?, dataPut, SignalOp.apply]
        · have hne : pushCta s0 ≠ pushCta r' := fun h => hr' (pushCta_inj h).symm
          simp [g', Function.update_of_ne hr', Event.bump?, dataPut, hne],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]
        simp [g', Event.bump?, dataPut, Ne.symm (metaCta_ne_pushCta r' s0)],
      fun d' s' k' => by
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .data l s0 d := by unfold metaTag; split_ifs <;> simp
        simpa [g', Function.update_of_ne hne] using (inv.metaDelivEq d' s' k').2 l' hl',
      ?_,
      fun r' => by simpa [g', fwdDelivSum] using inv.fwdDelivEq r',
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.sigLockstep,
      fun r' idx => by
        rw [hdmNonRel _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]
        exact inv.memSig r' idx,
      fun s' d' => by rw [hdmNonRel _ (by simp [inSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmNonRel _ (by simp [inputCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmNonRel _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmNonRel _ (by simp [inOffCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmNonRel _ (by simp [recvSplitsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmNonRel _ (by simp [recvOffsetsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmNonRel _ (by simp [outSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmNonRel _ (by simp [outOffCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        by_cases heq : l' = l ∧ s' = s0 ∧ d' = d
        · rcases heq with ⟨rfl, rfl, rfl⟩; exact hdmAt k' hk'
        · have hneT : TxTag.data l' s' d' ≠ .data l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          rw [hdmOther _ (fun k'' hk'' hcell => by
            have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk' | succ _ => omega
            obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hk' hk'' hcell
            exact heq ⟨rfl, rfl, rfl⟩)]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmNonRel _ (by simp [Params.recvDataCell, recvCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmNonRel _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmOther q (fun k hk heq => hq (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, htagK, s0, d, k, hk, Or.inl heq⟩)))))]
        exact inv.memFrame q hq⟩
    · intro r'; by_cases hr' : r' = s0
      · subst hr'; simp only [g', Function.update_self, inv.pushDelivEq r', pushDelivSum]
        symm; apply list_sum_map_update (l := l) htagK
        · intro j _ hne
          simp [Function.update_of_ne (show TxTag.data j r' 0 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 1 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 2 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 3 ≠ .data l r' d by intro h; cases h; exact hne rfl)]
        · obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by fin_cases d <;> simp
          all_goals (simp [Function.update, htagNotDeliv, b2n]; try omega)
      · simp only [g', Function.update_of_ne hr', inv.pushDelivEq r', pushDelivSum]
        congr 1; exact List.map_congr_left fun j _ => by
          simp [Function.update_of_ne (show TxTag.data j r' 0 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 1 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 2 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 3 ≠ .data l s0 d by intro h; cases h; exact hr' rfl)]
  | fwd l s0 d =>
    simp only [TxTag.transfer, fwdPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    set rl := relayOf s0 (nodeOf d)
    -- Prove Hop-1 `dataPut l s0 d` ALREADY delivered before `metaCta rl` initiated `fwdPut l s0 d`!
    have hdataDeliv : g.deliv (.data l s0 d) = true := by
      have hinit' : l * 61 + (if localRankOf d = 0 then 34 else 38) + (nodeOf s0).val < g.mEmit rl := by
        simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using htagInit
      have hrw : l * 61 + 32 + (nodeOf s0).val < g.mEmit rl := by
        rcases fin2_cases (localRankOf d) with hlr | hlr <;> simp [hlr] at hinit' <;> omega
      have hrlW := (inv.ordRelayWait l rl (nodeOf s0) hrw).1
      have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
      have hndEq : nodeOf rl = nodeOf d := by simp [rl, relayOf]
      rw [hsEq, hndEq] at hrlW
      rcases fin2_cases (nodeOf d) with hnd | hnd
      · simp only [hnd, ↓reduceIte] at hrlW
        exact (inv.ordPushQuiet0 l s0 d hnd (by omega)).1
      · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrlW
        exact (inv.ordPushQuiet1 l s0 d hnd (by omega)).1
    have hndDst : ((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).Nodup := by
      rw [List.nodup_map_iff_inj_on List.nodup_range]
      intro k₁ hk₁ k₂ hk₂ heq
      rw [List.mem_range] at hk₁ hk₂
      have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk₁ | succ _ => omega
      exact (p.recvDataCell_inj hfits hH hk₁ hk₂ heq).2.2.2
    have hdm : deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old =
        (((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).zip
          ((List.range (p.count s0 d * p.H)).map (fun k => init.cell (p.sendDataCell s0 d k)))).foldl
          (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) s.mem := by
      unfold deliverMemory; rw [hvals, htr]
      simp only [fwdPut, Option.getD_none, bumpMem, List.map_map]
      congr 2; exact List.map_congr_left fun k hk => inv.memRelayData l s0 d k (List.mem_range.mp hk) hdataDeliv
    have hdmOther : ∀ q, (∀ k < p.count s0 d * p.H, q ≠ p.recvDataCell l s0 d k) →
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hne; rw [hdm]
      apply foldl_put_other w _ s.mem
      intro pair hp
      obtain ⟨k, hk, rfl⟩ := zip_map_mem_elim _ _ _ hp
      exact (hne k (List.mem_range.mp hk)).symm
    have hdmAt : ∀ k < p.count s0 d * p.H,
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell (p.recvDataCell l s0 d k) =
          init.cell (p.sendDataCell s0 d k) := by
      intro k hk; rw [hdm]
      exact foldl_put_mem_nodup w _ s.mem (by rw [zip_map_fst]; exact hndDst)
        (zip_map_mem _ _ _ (List.mem_range.mpr hk))
    have hdmNonRecv : ∀ q, q.region ≠ ("fwd_buffer" : RegionName) →
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q :=
      fun q hreg => hdmOther q (fun k _ heq => hreg (by rw [heq]; rfl))
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, fwdPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, fwdPut, intraBar, Ghost.intraBarCount, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, fwdPut, gridBar, hgrEq],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]
        simp [g', Event.bump?, fwdPut, metaCta_ne_pushCta rl r'],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]
        by_cases hr' : r' = rl
        · subst hr'; simp [g', Event.bump?, fwdPut, SignalOp.apply, rl]
        · have hne : metaCta rl ≠ metaCta r' := fun h => hr' (metaCta_inj h).symm
          simp [g', Function.update_of_ne hr', Event.bump?, fwdPut, hne, rl],
      fun d' s' k' => by
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .fwd l s0 d := by unfold metaTag; split_ifs <;> simp
        simpa [g', Function.update_of_ne hne] using (inv.metaDelivEq d' s' k').2 l' hl',
      fun r' => by simpa [g', pushDelivSum] using inv.pushDelivEq r',
      ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl' sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl' sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl' sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl' sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.sigLockstep,
      fun r' idx => by
        rw [hdmNonRecv _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]
        exact inv.memSig r' idx,
      fun s' d' => by rw [hdmNonRecv _ (by simp [inSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmNonRecv _ (by simp [inputCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmNonRecv _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmNonRecv _ (by simp [inOffCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmNonRecv _ (by simp [recvSplitsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmNonRecv _ (by simp [recvOffsetsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmNonRecv _ (by simp [outSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmNonRecv _ (by simp [outOffCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmNonRecv _ (by simp [Params.relayDataCell, relayCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        by_cases heq : l' = l ∧ s' = s0 ∧ d' = d
        · rcases heq with ⟨rfl, rfl, rfl⟩; exact hdmAt k' hk'
        · have hneT : TxTag.fwd l' s' d' ≠ .fwd l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          rw [hdmOther _ (fun k'' hk'' hcell => by
            have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk' | succ _ => omega
            obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hk' hk'' hcell
            exact heq ⟨rfl, rfl, rfl⟩)]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmNonRecv _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmOther q (fun k hk heq => hq (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, htagK, s0, d, k, hk, Or.inr heq⟩)))))]
        exact inv.memFrame q hq⟩
    · intro r'; by_cases hr' : r' = rl
      · subst hr'; simp only [g', fwdDelivSum]
        rw [show relayOf s0 (nodeOf d) = rl from rfl, Function.update_self, inv.fwdDelivEq rl]
        symm; apply list_sum_map_update (l := l) htagK
        · intro j _ hne
          have hne00 : TxTag.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne10 : TxTag.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne01 : TxTag.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne11 : TxTag.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          rw [Function.update_of_ne hne00, Function.update_of_ne hne10, Function.update_of_ne hne01, Function.update_of_ne hne11]
        · have hpair : (s0 = rankOf 0 (localRankOf rl) ∨ s0 = rankOf 1 (localRankOf rl)) ∧
              (d = rankOf (nodeOf rl) 0 ∨ d = rankOf (nodeOf rl) 1) := by
            constructor
            · rcases fin2_cases (nodeOf s0) with h | h
              · left; rw [← h]; simp [rl, relayOf]
              · right; rw [← h]; simp [rl, relayOf]
            · rcases fin2_cases (localRankOf d) with h | h
              · left; rw [← h]; simp [rl, relayOf]
              · right; rw [← h]; simp [rl, relayOf]
          have hneS : rankOf 0 (localRankOf rl) ≠ rankOf 1 (localRankOf rl) := fun h => by have := (rankOf_inj h).1; cases this
          have hneD : rankOf (nodeOf rl) 0 ≠ rankOf (nodeOf rl) 1 := fun h => by have := (rankOf_inj h).2; cases this
          rcases hpair with ⟨hs | hs, hd | hd⟩
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
      · simp only [g']
        rw [Function.update_of_ne (show r' ≠ relayOf s0 (nodeOf d) from hr'), inv.fwdDelivEq r']
        unfold fwdDelivSum; dsimp only
        congr 1; apply List.map_congr_left; intro j _; dsimp only
        have hne : ∀ sn dLr : Fin 2, TxTag.fwd j (rankOf sn (localRankOf r')) (rankOf (nodeOf r') dLr) ≠ .fwd l s0 d := by
          intro sn dLr h; cases h; apply hr'
          simp [rl, relayOf]
        rw [Function.update_of_ne (hne 0 0), Function.update_of_ne (hne 1 0),
          Function.update_of_ne (hne 0 1), Function.update_of_ne (hne 1 1)]

private theorem fwdInv_run (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w) ((multiForwardingLaunch K reach p w).initial init) sched f) :
    ∃ g, FwdInv K reach p w init g f := by
  suffices h : ∀ {s t : Config Nat} {cs},
      Run (multiForwardingLaunch K reach p w) s cs t →
      (∃ g, FwdInv K reach p w init g s) →
      ∃ g', FwdInv K reach p w init g' t from
    h run ⟨Ghost.init, fwdInv_init K reach p w hinit⟩
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    rintro ⟨g, inv⟩
    apply ih
    cases stp with
    | segment atPC hcode _ _ hrun => exact fwdInv_step_segment inv atPC hcode hrun rfl
    | fire atPC _ events => exact fwdInv_step_fire inv atPC events rfl
    | deliver hout hbound hcnt _ _ _ _ => exact fwdInv_step_deliver hfits inv hout hbound hcnt rfl

/-! ## 8. C8 Signal Reuse, P8 Agreement, HB Builders & Zero-`CountingEdge` DRF (`.ownRank` & arbitrary `reach`) -/

private theorem occ_access_segment {a R W p k m}
    (h : (Occurrence.segment a R W).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ R) ∨ (k = .store ∧ m = .plain ∧ p ∈ W) := by
  cases k <;> cases m <;> simp [Occurrence.access] at h <;> simp [h]

private theorem hb_po {K reach p w} {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB (multiForwardingLaunch K reach p w) h q i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

private theorem hb_init_deliv {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {tag : TxTag} (hd : g.deliv tag = true) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.tagInitIdx tag) (g.delivIdx tag) := by
  obtain ⟨_, hti, _, hlt, hdel⟩ := inv.delivAt tag hd
  have hinitAt : s.history[g.tagInitIdx tag]? =
      some (.issued tag.owner ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
    cases hm : tag.isMeta with
    | true =>
      have hltM : tag.initStep < g.mEmit tag.rank := by
        simpa [Ghost.tagInit, hm] using hti
      obtain ⟨_, hat⟩ := inv.mEmitAt tag.rank tag.initStep hltM
      have hdiv := tag.initStep_div_mod.1 hm
      have hst : (metaRepStep p tag.rank (tag.initStep / 61) ⟨tag.initStep % 61, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩ := by
        rw [hdiv]; exact (tag.step_emit p).1 hm
      simpa [Ghost.tagInitIdx, hm, TxTag.owner, hst] using hat
    | false =>
      have hltP : tag.initStep < g.pEmit tag.rank := by
        simpa [Ghost.tagInit, hm] using hti
      obtain ⟨_, hat⟩ := inv.pEmitAt tag.rank tag.initStep hltP
      have hdiv := tag.initStep_div_mod.2 hm
      have hst : (pushRepStep p tag.rank (tag.initStep / 27) ⟨tag.initStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩ := by
        rw [hdiv]; exact (tag.step_emit p).2 hm
      simpa [Ghost.tagInitIdx, hm, TxTag.owner, hst] using hat
  exact .single ⟨_, _, hinitAt, hdel, hlt,
    Or.inr (Or.inr (Or.inl ⟨tag.owner, tag.transfer p, rfl, rfl⟩))⟩

private theorem mEmitIdx_lt_of_lt {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ :=
  mEmitIdx_mono inv hlt hb

private theorem pEmitIdx_lt_of_lt {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ :=
  pEmitIdx_mono inv hlt hb

private theorem hb_po_meta_emits {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.mEmitIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact hb_po hat1 hat2 (mEmitIdx_lt_of_lt inv hlt hb) rfl rfl

private theorem hb_po_push_emits {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.pEmitIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact hb_po hat1 hat2 (pEmitIdx_lt_of_lt inv hlt hb) rfl rfl

private theorem hb_po_meta_seg_emit {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.mEmit r) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.mSegIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.mSegAt r k₁ (by have := (inv.mBounds r).1; omega)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact hb_po hat1 hat2 (mSegIdx_lt_mEmitIdx inv hle hb) rfl rfl

private theorem hb_po_meta_emit_seg {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mSeg r) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.mEmitIdx r k₁) (g.mSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (by have := (inv.mBounds r).2.1; omega)
  obtain ⟨_, _, _, hat2, _⟩ := inv.mSegAt r k₂ hb
  exact hb_po hat1 hat2 (mEmitIdx_lt_mSegIdx inv hlt hb) rfl rfl

private theorem hb_po_push_seg_emit {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.pEmit r) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.pSegIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.pSegAt r k₁ (by have := (inv.pBounds r).1; omega)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact hb_po hat1 hat2 (pSegIdx_lt_pEmitIdx inv hle hb) rfl rfl

private theorem hb_po_push_emit_seg {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pSeg r) :
    HB (multiForwardingLaunch K reach p w) s.history q (g.pEmitIdx r k₁) (g.pSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (by have := (inv.pBounds r).2.1; omega)
  obtain ⟨_, _, _, hat2, _⟩ := inv.pSegAt r k₂ hb
  exact hb_po hat1 hat2 (pEmitIdx_lt_pSegIdx inv hlt hb) rfl rfl

/-! ### Generic `countP` helpers for multi-launch `RoundEdge`s -/

private theorem countP_filterMap_take_eq (h : History) (n : Nat) (P : Agent × Event → Bool)
    (hn : n ≤ h.length) :
    ((h.take n).filterMap Occurrence.event?).countP P =
      (List.range n).countP (fun idx =>
        match h[idx]? >>= Occurrence.event? with
        | some ae => P ae
        | none => false) := by
  induction n with
  | zero => simp
  | succ k ih =>
    have hlt : k < h.length := by omega
    have htake : h.take (k + 1) = h.take k ++ [h[k]] := by
      rw [List.take_add_one, List.getElem?_eq_getElem hlt]; simp
    rw [htake, List.filterMap_append, List.countP_append, ih (by omega),
      List.range_succ, List.countP_append]
    congr 1
    simp only [List.countP_cons, List.countP_nil, List.getElem?_eq_getElem hlt, Option.bind_some]
    cases he : (h[k]).event? with
    | none => simp [List.filterMap_cons, he]
    | some ae => simp [List.filterMap_cons, he]

private theorem pairwise_lt_sublist_of_mem : ∀ {L₁ L₂ : List Nat},
    L₁.Pairwise (· < ·) → L₂.Pairwise (· < ·) → (∀ x ∈ L₁, x ∈ L₂) → L₁.Sublist L₂
  | [], _, _, _, _ => List.nil_sublist _
  | a :: as, [], _, _, hsub => absurd (hsub a (by simp)) (by simp)
  | a :: as, b :: bs, hp1, hp2, hsub => by
    rw [List.pairwise_cons] at hp1 hp2
    have haMem : a ∈ b :: bs := hsub a (by simp)
    rcases List.mem_cons.mp haMem with rfl | haBs
    · exact .cons₂ _ (pairwise_lt_sublist_of_mem hp1.2 hp2.2 fun x hx => by
        rcases List.mem_cons.mp (hsub x (by simp [hx])) with hxa | hxBs
        · subst hxa; exact absurd (hp1.1 x hx) (Nat.lt_irrefl _)
        · exact hxBs)
    · have hba : b < a := hp2.1 a haBs
      exact .cons _ (pairwise_lt_sublist_of_mem (List.pairwise_cons.mpr hp1) hp2.2 fun x hx => by
        rcases List.mem_cons.mp (hsub x hx) with hxb | hxBs
        · rcases List.mem_cons.mp hx with hxa | hxin
          · subst hxb; subst hxa; exact absurd hba (Nat.lt_irrefl _)
          · subst hxb; exact absurd (Nat.lt_trans hba (hp1.1 x hxin)) (Nat.lt_irrefl _)
        · exact hxBs)

private theorem pairwise_lt_eq_of_iff {L₁ L₂ : List Nat}
    (hp1 : L₁.Pairwise (· < ·)) (hp2 : L₂.Pairwise (· < ·))
    (hiff : ∀ x, x ∈ L₁ ↔ x ∈ L₂) : L₁ = L₂ := by
  have h12 := pairwise_lt_sublist_of_mem hp1 hp2 fun x hx => (hiff x).mp hx
  have h21 := pairwise_lt_sublist_of_mem hp2 hp1 fun x hx => (hiff x).mpr hx
  exact h12.eq_of_length (Nat.le_antisymm h12.length_le h21.length_le)

private theorem pairwise_range (n : Nat) : (List.range n).Pairwise (· < ·) := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.pairwise_append]
    exact ⟨ih, List.pairwise_singleton _ _, fun a ha b hb => by simp at ha hb; omega⟩

private theorem countP_range_ge_of_inc {n : Nat} {P : Nat → Bool} (L : List Nat)
    (hp : L.Pairwise (· < ·)) (hmem : ∀ x ∈ L, x < n ∧ P x = true) :
    L.length ≤ (List.range n).countP P := by
  rw [List.countP_eq_length_filter]
  have hsub : L.Sublist ((List.range n).filter P) :=
    pairwise_lt_sublist_of_mem hp ((pairwise_range n).filter P) fun x hx => by
      obtain ⟨hlt, hp'⟩ := hmem x hx
      simp [List.mem_filter, List.mem_range, hlt, hp']
  exact hsub.length_le

private theorem countP_range_eq_of_inc {n : Nat} {P : Nat → Bool} (L : List Nat)
    (hp : L.Pairwise (· < ·))
    (hiff : ∀ x, x ∈ L ↔ x < n ∧ P x = true) :
    (List.range n).countP P = L.length := by
  rw [List.countP_eq_length_filter]
  have heq : L = (List.range n).filter P :=
    pairwise_lt_eq_of_iff hp ((pairwise_range n).filter P) fun x => by
      simp [List.mem_filter, List.mem_range, hiff x]
  rw [← heq]

private theorem pairwise_map_lt {n : Nat} {f : Nat → Nat}
    (hmono : ∀ i j, i < j → j < n → f i < f j) :
    ((List.range n).map f).Pairwise (· < ·) := by
  rw [List.pairwise_map]
  exact (pairwise_range n).imp_of_mem fun {i j} _ hj hlt =>
    hmono i j hlt (List.mem_range.mp hj)

private theorem mem_iff_exists_getElem? {α : Type _} {xs : List α} {x : α} (hx : x ∈ xs) :
    ∃ idx < xs.length, xs[idx]? = some x := by
  obtain ⟨idx, hlt, rfl⟩ := List.mem_iff_getElem.mp hx
  exact ⟨idx, hlt, List.getElem?_eq_getElem hlt⟩

/-! ### `gridBar r` `RoundEdge` across all `K` launches and all 3 rounds (`.atomic .gpu`, same rank) -/

private def gridMetaStep (j : Nat) : Nat :=
  (j / 3) * 61 + match j % 3 with | 0 => 14 | 1 => 44 | _ => 57

private def gridPushStep (j : Nat) : Nat :=
  (j / 3) * 27 + match j % 3 with | 0 => 0 | 1 => 12 | _ => 25

private theorem gridMetaStep_strictMono {i j : Nat} (h : i < j) :
    gridMetaStep i < gridMetaStep j := by
  unfold gridMetaStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem gridPushStep_strictMono {i j : Nat} (h : i < j) :
    gridPushStep i < gridPushStep j := by
  unfold gridPushStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem gridMetaStep_le_of_le {i j : Nat} (h : i ≤ j) : gridMetaStep i ≤ gridMetaStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (gridMetaStep_strictMono hlt)

private theorem gridPushStep_le_of_le {i j : Nat} (h : i ≤ j) : gridPushStep i ≤ gridPushStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (gridPushStep_strictMono hlt)

private theorem gridMetaStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (metaRepStep p r (gridMetaStep j / 61) ⟨gridMetaStep j % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold gridMetaStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 61 + 14) % 61 = 14 := by omega
    simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 61 + 44) % 61 = 44 := by omega
    simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 61 + 57) % 61 = 57 := by omega
    simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, hmod]

private theorem gridPushStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (pushRepStep p r (gridPushStep j / 27) ⟨gridPushStep j % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold gridPushStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 27 + 0) % 27 = 0 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 27 + 12) % 27 = 12 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 27 + 25) % 27 = 25 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]

private theorem gridBar_bumps_classify {K reach p w init g s} (inv : FwdInv K reach p w init g s) (r : Fin 4)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = gridBar r) :
    (ae = (metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, gridMetaStep j < g.mEmit r ∧ i = g.mEmitIdx r (gridMetaStep j)) ∨
    (ae = (pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, gridPushStep j < g.pEmit r ∧ i = g.pEmitIdx r (gridPushStep j)) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := metaFlagStep_bar_bump .repaired p r' (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hne, _⟩ | ⟨hne, _⟩ | ⟨hrEq, rfl, h14 | h44 | h57⟩
    · exact absurd hne (peBar_ne_gridBar r).symm
    · exact absurd hne (intraBar_ne_gridBar (nodeOf r') r).symm
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm14 : k % 61 = 14 := h14
      have hj : gridMetaStep (3 * (k / 61) + 0) = k := by unfold gridMetaStep; simp; omega
      have hev := gridMetaStep_emit p r' (3 * (k / 61) + 0); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 61) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm44 : k % 61 = 44 := h44
      have hj : gridMetaStep (3 * (k / 61) + 1) = k := by
        unfold gridMetaStep
        have h1 : (3 * (k / 61) + 1) / 3 = k / 61 := by omega
        have h2 : (3 * (k / 61) + 1) % 3 = 1 := by omega
        simp [h1, h2]; omega
      have hev := gridMetaStep_emit p r' (3 * (k / 61) + 1); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 61) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm57 : k % 61 = 57 := h57
      have hj : gridMetaStep (3 * (k / 61) + 2) = k := by
        unfold gridMetaStep
        have h1 : (3 * (k / 61) + 2) / 3 = k / 61 := by omega
        have h2 : (3 * (k / 61) + 2) % 3 = 2 := by omega
        simp [h1, h2]; omega
      have hev := gridMetaStep_emit p r' (3 * (k / 61) + 2); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 61) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := pushFlagStep_bar_bump .repaired p r' (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hrEq, rfl, h0 | h12 | h25⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm0 : k % 27 = 0 := h0
      have hj : gridPushStep (3 * (k / 27) + 0) = k := by unfold gridPushStep; simp; omega
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 0); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm12 : k % 27 = 12 := h12
      have hj : gridPushStep (3 * (k / 27) + 1) = k := by
        unfold gridPushStep
        have h1 : (3 * (k / 27) + 1) / 3 = k / 27 := by omega
        have h2 : (3 * (k / 27) + 1) % 3 = 1 := by omega
        simp [h1, h2]; omega
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 1); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm25 : k % 27 = 25 := h25
      have hj : gridPushStep (3 * (k / 27) + 2) = k := by
        unfold gridPushStep
        have h1 : (3 * (k / 27) + 2) / 3 = k / 27 := by omega
        have h2 : (3 * (k / 27) + 2) % 3 = 2 := by omega
        simp [h1, h2]; omega
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 2); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [gridBar] at hbc)

private theorem hb_gridBar_m2p {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 27 + (match rd.val with | 0 => 1 | 1 => 13 | _ => 26) < g.pEmit r) :
    HB (multiForwardingLaunch K reach p w) s.history q
      (g.mEmitIdx r (gridMetaStep (3 * l + rd.val)))
      (g.pEmitIdx r (l * 27 + match rd.val with | 0 => 1 | 1 => 13 | _ => 26)) := by
  let k := 3 * l + rd.val + 1
  let mStep := gridMetaStep (3 * l + rd.val)
  let pStep := gridPushStep (3 * l + rd.val)
  let wStep := l * 27 + match rd.val with | 0 => 1 | 1 => 13 | _ => 26
  have hord : mStep < g.mEmit r ∧ g.mEmitIdx r mStep < g.pEmitIdx r wStep := by
    fin_cases rd
    · simpa [mStep, gridMetaStep, wStep] using inv.ordGr1P l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by omega
      have h2 : (3 * l + 1) % 3 = 1 := by omega
      simpa [mStep, gridMetaStep, h1, h2, wStep] using inv.ordGr2P l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by omega
      have h2 : (3 * l + 2) % 3 = 2 := by omega
      simpa [mStep, gridMetaStep, h1, h2, wStep] using inv.ordGr3P l r hwLt
  have hpStepLt : pStep < wStep := by
    fin_cases rd <;> (unfold pStep gridPushStep wStep; simp [show (3 * l + 1) / 3 = l by omega,
      show (3 * l + 1) % 3 = 1 by omega, show (3 * l + 2) / 3 = l by omega, show (3 * l + 2) % 3 = 2 by omega])
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r mStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.pEmitAt r wStep hwLt
  have hevI := gridMetaStep_emit p r (3 * l + rd.val)
  have hevJ : (pushRepStep p r (wStep / 27) ⟨wStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 27 + 1) / 27 = l := by omega
      have h2 : (l * 27 + 1) % 27 = 1 := by omega
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
    · have h1 : (l * 27 + 13) / 27 = l := by omega
      have h2 : (l * 27 + 13) % 27 = 13 := by omega
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
    · have h1 : (l * 27 + 26) / 27 = l := by omega
      have h2 : (l * 27 + 26) % 27 = 26 := by omega
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridMetaStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      pEmitIdx_lt_of_lt inv (gridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hpStepLt hwLt))
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, metaCta r, pushCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, fwdRoster_gridBar r, gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    rfl, by omega, hord.2, by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.pEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwM
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep j ≤ mStep := gridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (gridMetaStep j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', gridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨_, j, hjLt, rfl⟩ | ⟨heq, _⟩
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono (show 3 * l + rd.val < j by omega)) hjLt
                change g.mEmitIdx r mStep < g.mEmitIdx r (gridMetaStep j) at this
                omega
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (Ne.symm (metaCta_ne_pushCta r r))
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep j ≤ mStep := gridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (gridMetaStep j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', gridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : gridPushStep j < wStep := Nat.lt_of_le_of_lt hstepLe hpStepLt
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨pEmitIdx_lt_of_lt inv hstepLt hwLt, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

private theorem hb_gridBar_p2m {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 61 + (match rd.val with | 0 => 15 | 1 => 45 | _ => 58) < g.mEmit r) :
    HB (multiForwardingLaunch K reach p w) s.history q
      (g.pEmitIdx r (gridPushStep (3 * l + rd.val)))
      (g.mEmitIdx r (l * 61 + match rd.val with | 0 => 15 | 1 => 45 | _ => 58)) := by
  let k := 3 * l + rd.val + 1
  let mStep := gridMetaStep (3 * l + rd.val)
  let pStep := gridPushStep (3 * l + rd.val)
  let wStep := l * 61 + match rd.val with | 0 => 15 | 1 => 45 | _ => 58
  have hord : pStep < g.pEmit r ∧ g.pEmitIdx r pStep < g.mEmitIdx r wStep := by
    fin_cases rd
    · simpa [pStep, gridPushStep, wStep] using inv.ordGr1M l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by omega
      have h2 : (3 * l + 1) % 3 = 1 := by omega
      simpa [pStep, gridPushStep, h1, h2, wStep] using inv.ordGr2M l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by omega
      have h2 : (3 * l + 2) % 3 = 2 := by omega
      simpa [pStep, gridPushStep, h1, h2, wStep] using inv.ordGr3M l r hwLt
  have hmStepLt : mStep < wStep := by
    fin_cases rd <;> (unfold mStep gridMetaStep wStep; simp [show (3 * l + 1) / 3 = l by omega,
      show (3 * l + 1) % 3 = 1 by omega, show (3 * l + 2) / 3 = l by omega, show (3 * l + 2) % 3 = 2 by omega])
  obtain ⟨hlti, hati⟩ := inv.pEmitAt r pStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r wStep hwLt
  have hevI := gridPushStep_emit p r (3 * l + rd.val)
  have hevJ : (metaRepStep p r (wStep / 61) ⟨wStep % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 61 + 15) / 61 = l := by omega
      have h2 : (l * 61 + 15) % 61 = 15 := by omega
      simp [wStep, k, h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep]
    · have h1 : (l * 61 + 45) / 61 = l := by omega
      have h2 : (l * 61 + 45) % 61 = 45 := by omega
      simp [wStep, k, h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep]
    · have h1 : (l * 61 + 58) / 61 = l := by omega
      have h2 : (l * 61 + 58) % 61 = 58 := by omega
      simp [wStep, k, h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridMetaStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hmStepLt hwLt))
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      pEmitIdx_lt_of_lt inv (gridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, pushCta r, metaCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, fwdRoster_gridBar r, gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    rfl, by omega, hord.2, by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwP
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (gridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (pEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨heq, _⟩ | ⟨_, j, hjLt, rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (metaCta_ne_pushCta r r)
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := pEmitIdx_lt_of_lt inv (gridPushStep_strictMono (show 3 * l + rd.val < j by omega)) hjLt
                change g.pEmitIdx r pStep < g.pEmitIdx r (gridPushStep j) at this
                omega
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep j ≤ mStep := gridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : gridMetaStep j < wStep := Nat.lt_of_le_of_lt hstepLe hmStepLt
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨mEmitIdx_lt_of_lt inv hstepLt hwLt, ?_⟩
        rw [hatj', gridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (gridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (pEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

/-! ### `peBar` `RoundEdge` & M6 `BarrierCompletionEdge` (strictly `.ownRank` for `inOffCell`) -/

private def peStep (j : Nat) : Nat :=
  (j / 2) * 61 + if j % 2 = 0 then 12 else 59

private theorem peStep_strictMono {i j : Nat} (h : i < j) : peStep i < peStep j := by
  unfold peStep; split_ifs <;> omega

private theorem peStep_le_of_le {i j : Nat} (h : i ≤ j) : peStep i ≤ peStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (peStep_strictMono hlt)

private theorem peStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (metaRepStep p r (peStep j / 61) ⟨peStep j % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
  unfold peStep
  by_cases hm : j % 2 = 0
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * 61 + 12) % 61 = 12 := by omega
    simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, hmod, FwdFlags.repaired]
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * 61 + 59) % 61 = 59 := by omega
    simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, hmod, FwdFlags.repaired]

private theorem peBar_bumps_classify {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = peBar) :
    ∃ r : Fin 4, ae = (metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩) ∧
      ∃ j, peStep j < g.mEmit r ∧ i = g.mEmitIdx r (peStep j) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := metaFlagStep_bar_bump .repaired p r' (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨_, rfl, ⟨_, h12⟩ | h59⟩ | ⟨hne, _⟩ | ⟨hne, _⟩
    · have hm12 : k % 61 = 12 := h12
      have hj : peStep (2 * (k / 61)) = k := by unfold peStep; simp; omega
      have hev := peStep_emit p r' (2 * (k / 61)); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / 61), by rw [hj]; exact hk, by rw [hj]⟩
    · have hm59 : k % 61 = 59 := h59
      have hj : peStep (2 * (k / 61) + 1) = k := by
        unfold peStep
        have h1 : (2 * (k / 61) + 1) / 2 = k / 61 := by omega
        have h2 : (2 * (k / 61) + 1) % 2 = 1 := by omega
        simp [h1, h2]; omega
      have hev := peStep_emit p r' (2 * (k / 61) + 1); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / 61) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · exact absurd hne (peBar_ne_intraBar _)
    · exact absurd hne (peBar_ne_gridBar _)
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := pushFlagStep_bar_bump .repaired p r' (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    exact absurd hbar.1 (peBar_ne_gridBar r')
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [peBar] at hbc)

private theorem roundEdge_peBar_close_self {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (hq : q.space = .global r.val) (l : Nat)
    (hwLt : l * 61 + 60 < g.mEmit r) :
    RoundEdge (multiForwardingLaunch K reach p w) s.history q
      (g.mEmitIdx r (l * 61 + 59)) (g.mEmitIdx r (l * 61 + 60)) := by
  have hlt : g.mEmitIdx r (l * 61 + 59) < g.mEmitIdx r (l * 61 + 60) :=
    mEmitIdx_lt_of_lt inv (by omega) hwLt
  have h59Eq : peStep (2 * l + 1) = l * 61 + 59 := by
    unfold peStep; simp [show (2 * l + 1) / 2 = l by omega, show (2 * l + 1) % 2 = 1 by omega]
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r (l * 61 + 59) (by omega)
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r (l * 61 + 60) hwLt
  have hevI : (metaRepStep p r ((l * 61 + 59) / 61) ⟨(l * 61 + 59) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have := peStep_emit p r (2 * l + 1); rwa [h59Eq] at this
  have hevJ : (metaRepStep p r ((l * 61 + 60) / 61) ⟨(l * 61 + 60) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .wait peBar .ge ((2 * l + 2) * 4) (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * 61 + 60) / 61 = l := by omega
    have h2 : (l * 61 + 60) % 61 = 60 := by omega
    simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, peCloseThresh, FwdFlags.repaired]
  have hpwPe : ∀ r' : Fin 4, l * 61 + 59 < g.mEmit r' →
      ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (peStep j))).Pairwise (· < ·) :=
    fun r' hr59 => pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (peStep_strictMono hij)
        (Nat.lt_of_le_of_lt (h59Eq ▸ peStep_le_of_le (Nat.lt_succ_iff.mp hj)) hr59)
  refine ⟨peBar, metaCta r, metaCta r, .shmem .release, .shmem .acquire, peRoster, 2 * l + 2,
    trivial, fwdRoster_peBar, peRoster_nodup, by fin_cases r <;> simp [peRoster],
    by fin_cases r <;> simp [peRoster], rfl, by omega, hlt,
    by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, Or.inr hq⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r (l * 61 + 60) := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    obtain ⟨r', heq, _⟩ := peBar_bumps_classify inv hgetH hae hb hbc
    rw [heq]; exact ⟨by fin_cases r' <;> simp [peRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r (peStep j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ (hpwPe r (by omega))
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : peStep j ≤ l * 61 + 59 := h59Eq ▸ peStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (peStep j) ≤ g.mEmitIdx r (l * 61 + 59) := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' (by omega))
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (peStep j) (by omega)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', peStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            obtain ⟨r', heq, j, hjLt, rfl⟩ := peBar_bumps_classify inv hget hev hP.2 rfl
            rw [heq] at hP
            have hr' : r' = r := metaCta_inj hP.1
            subst hr'
            have hjLe : j ≤ 2 * l + 1 := by
              by_contra hgt
              have := mEmitIdx_lt_of_lt inv (h59Eq ▸ peStep_strictMono (show 2 * l + 1 < j by omega)) hjLt
              omega
            exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      have hex : ∃ r' : Fin 4, who = metaCta r' := by
        simp only [peRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
        rcases hwho with rfl | rfl | rfl | rfl
        · exact ⟨0, rfl⟩
        · exact ⟨1, rfl⟩
        · exact ⟨2, rfl⟩
        · exact ⟨3, rfl⟩
      obtain ⟨r', rfl⟩ := hex
      obtain ⟨hr59, hordR'⟩ := inv.ordPeClose l r r' hwLt
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (peStep j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_ge_of_inc _ (hpwPe r' hr59)
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
      have hstepLe : peStep j ≤ l * 61 + 59 := h59Eq ▸ peStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
      have hidxLe : g.mEmitIdx r' (peStep j) ≤ g.mEmitIdx r' (l * 61 + 59) := by
        rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
        · rw [heq]
        · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hr59)
      obtain ⟨_, hatj'⟩ := inv.mEmitAt r' (peStep j) (by omega)
      refine ⟨Nat.lt_of_le_of_lt hidxLe hordR', ?_⟩
      rw [hatj', peStep_emit]; simp [Occurrence.event?, Event.bump?]

/-- Signed M6 `BarrierCompletionEdge` (strictly `.ownRank`!): delivery of `offsetPut l s0 d`
(owned by `metaCta s0`) happens-before `metaCta s0`'s closing PE barrier return `l * 61 + 60`
at `inOffCell s0 d` (`space = .global (metaCta s0).rankOf`). -/
private theorem hb_peBar_completion_offset {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) (hwLt : l * 61 + 60 < g.mEmit s0) :
    g.deliv (.offset l s0 d) = true ∧
    HB (multiForwardingLaunch K reach p w) s.history (perNodeOffCell s0 d)
      (g.delivIdx (.offset l s0 d)) (g.mEmitIdx s0 (l * 61 + 60)) := by
  have hdClose : l * 61 + 59 < g.mEmit d := (inv.ordPeClose l s0 d hwLt).1
  have hmw : l * 61 + 24 + 2 * s0.val + (1 : Fin 2).val < g.mEmit d := by have := s0.isLt; omega
  have hdel : g.deliv (.offset l s0 d) = true := by
    have h0 := (inv.ordMetaWait l d s0 1 hmw).1
    simpa [metaTag, show (1 : Fin 2) ≠ 0 by decide] using h0
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.offset l s0 d) hdel
  obtain ⟨_, hat59⟩ := inv.mEmitAt s0 (l * 61 + 59) (by omega)
  obtain ⟨_, hat60⟩ := inv.mEmitAt s0 (l * 61 + 60) hwLt
  have hinitLt : g.tagInitIdx (.offset l s0 d) < g.mEmitIdx s0 (l * 61 + 59) := by
    simp only [Ghost.tagInitIdx, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte]
    exact mEmitIdx_lt_of_lt inv (by have := d.isLt; omega) (by omega)
  have hdelLt60 : g.delivIdx (.offset l s0 d) < g.mEmitIdx s0 (l * 61 + 60) := by
    have hmwIdx := (inv.ordMetaWait l d s0 1 hmw).2
    simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, Fin.val_one] at hmwIdx
    have hmw59 : g.mEmitIdx d (l * 61 + 24 + 2 * s0.val + 1) < g.mEmitIdx d (l * 61 + 59) :=
      mEmitIdx_lt_of_lt inv (by have := s0.isLt; omega) hdClose
    have h5960 := (inv.ordPeClose l s0 d hwLt).2
    omega
  have hev59 : (metaRepStep p s0 ((l * 61 + 59) / 61) ⟨(l * 61 + 59) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta s0, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have h59Eq : peStep (2 * l + 1) = l * 61 + 59 := by
      unfold peStep; simp [show (2 * l + 1) / 2 = l by omega, show (2 * l + 1) % 2 = 1 by omega]
    have := peStep_emit p s0 (2 * l + 1); rwa [h59Eq] at this
  refine ⟨hdel, .single ⟨_, _, hdelAt, hat60, hdelLt60, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_)))))⟩⟩
  exact ⟨metaCta s0, offsetPut l s0 d, g.tagInitIdx (.offset l s0 d), g.mEmitIdx s0 (l * 61 + 59), 1, .release,
    hdelAt, hinitLt, by rw [hat59, hev59]; simp [peBar, Occurrence.event?],
    roundEdge_peBar_close_self inv (perNodeOffCell s0 d) s0 rfl l hwLt⟩

/-! ### Signal-word write classification, `ReadsFrom`, and `QuietCompletionEdge` (strictly `.ownRank`) -/

private theorem addr_ne_sig {q : Addr} {r : Fin 4} {idx : Fin 12}
    (h : q = sigCellOf r idx)
    (hns : q.region ≠ ("meta_signal" : RegionName) ∧
           q.region ≠ ("relay_signal" : RegionName) ∧
           q.region ≠ ("fwd_signal" : RegionName)) : False := by
  have hreg : (sigCellOf r idx).region = ("meta_signal" : RegionName) ∨
      (sigCellOf r idx).region = ("relay_signal" : RegionName) ∨
      (sigCellOf r idx).region = ("fwd_signal" : RegionName) := by
    unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]
  have hqr := congrArg Addr.region h
  rcases hreg with hr | hr | hr
  · exact hns.1 (hqr.trans hr)
  · exact hns.2.1 (hqr.trans hr)
  · exact hns.2.2 (hqr.trans hr)

private theorem no_plain_access_sig {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 12) {k : AccessKind} {m : Mode}
    (hacc : x.access (sigCellOf r idx) k m) :
    ∃ o, m = .shmem o := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
      · simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_sig h.symm (by simp [recvSplitsCell])
        · exact addr_ne_sig h.symm (by simp [recvOffsetsCell])
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
        · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_sig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaRepStep metaFlagStep at hacc
    generalize metaStepKind ⟨k' % 61, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
        · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_sig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc
    generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
      · exact ⟨_, rfl⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
      · exact ⟨_, rfl⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- Classify every history write to `sigCellOf r idx`: it is either
- `metaCta r`'s L139 C8 `SET 0` at `l * 61 + idx`,
- (`idx < 8`) `metaTag l (idx/2) r (idx%2)` delivery,
- (`8 ≤ idx < 10`) `pushCta (rankOf (idx-8) (localRankOf r))`'s `relaySig` at `l * 27 + (6 or 11)`, or
- (`10 ≤ idx < 12`) `metaCta (rankOf (nodeOf r) (idx-10))`'s `fwdSig` at `l * 61 + (37 or 41)`. -/
private theorem classify_sig_write {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 12) {k : AccessKind} {m : Mode}
    (hacc : x.access (sigCellOf r idx) k m) (hwr : k.writes = true) :
    (∃ l, l * 61 + idx.val < g.mEmit r ∧ i = g.mEmitIdx r (l * 61 + idx.val)) ∨
    (∃ (h8 : idx.val < 8) (l : Nat),
      let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
      let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      g.deliv (metaTag l s0 r kk) = true ∧ i = g.delivIdx (metaTag l s0 r kk)) ∨
    (∃ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10) (l : Nat),
      let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l * 27 + stOff < g.pEmit s0 ∧ i = g.pEmitIdx s0 (l * 27 + stOff)) ∨
    (∃ (h10 : 10 ≤ idx.val) (l : Nat),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l * 61 + stOff < g.mEmit rl ∧ i = g.mEmitIdx rl (l * 61 + stOff)) := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := metaStepKind_stepVal ⟨k' % 61, Nat.mod_lt _ (by decide)⟩
    unfold metaRepStep metaFlagStep at hacc
    cases hkind : metaStepKind ⟨k' % 61, Nat.mod_lt _ (by decide)⟩ <;>
      rw [hkind] at hval hacc <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc
    case metaPut => split_ifs at hacc <;> simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc
    all_goals simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    case c8Zero idx' =>
      rcases hacc with ⟨_, hcell, _⟩
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      have hkEq : (k' / 61) * 61 + idx.val = k' := by simp [MetaStepKind.stepVal] at hval; omega
      exact Or.inl ⟨k' / 61, by rw [hkEq]; exact hk', by rw [hkEq]⟩
    case fwdSig dLr =>
      rcases hacc with ⟨_, hcell, _⟩
      let d := rankOf (nodeOf r') dLr
      let idx12 : Fin 12 := ⟨10 + (localRankOf r').val, by omega⟩
      have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r') := sigCellOf_fwd d (localRankOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      right; right; right
      have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; omega
      have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ : Fin 2) = localRankOf r' := Fin.ext (by dsimp only [idx12]; omega)
      have hrlEq : rankOf (nodeOf d) ⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ = r' := by rw [hlr]; simp [d]
      have hdlr : localRankOf d = dLr := by simp [d]
      have hkEq : (k' / 61) * 61 + (if localRankOf d = 0 then 37 else 41) = k' := by
        rw [hdlr]; simp only [MetaStepKind.stepVal] at hval
        rcases fin2_cases dLr with rfl | rfl <;> simp at hval ⊢ <;> omega
      exact ⟨h10, k' / 61, by rw [hrlEq, hkEq]; exact hk', by rw [hrlEq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := pushStepKind_stepVal ⟨k' % 27, Nat.mod_lt _ (by decide)⟩
    unfold pushRepStep pushFlagStep at hacc
    cases hkind : pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ <;>
      rw [hkind] at hval hacc <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    case relaySig tn =>
      rcases hacc with ⟨_, hcell, _⟩
      let rl := relayOf r' tn
      let idx12 : Fin 12 := ⟨8 + (nodeOf r').val, by omega⟩
      have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r') := sigCellOf_relay rl (nodeOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      right; right; left
      have h8 : 8 ≤ idx12.val := by dsimp only [idx12]; omega
      have h10 : idx12.val < 10 := by dsimp only [idx12]; omega
      have hsn : (⟨idx12.val - 8, by dsimp only [idx12]; omega⟩ : Fin 2) = nodeOf r' := Fin.ext (by dsimp only [idx12]; omega)
      have hs0Eq : rankOf ⟨idx12.val - 8, by dsimp only [idx12]; omega⟩ (localRankOf rl) = r' := by
        rw [hsn]; simp [rl, relayOf]
      have htn : nodeOf rl = tn := by simp [rl, relayOf]
      have hkEq : (k' / 27) * 27 + (if nodeOf rl = 0 then 6 else 11) = k' := by
        rw [htn]; simp only [PushStepKind.stepVal] at hval
        rcases fin2_cases tn with rfl | rfl <;> simp at hval ⊢ <;> omega
      exact ⟨h8, h10, k' / 27, by rw [hs0Eq, hkEq]; exact hk', by rw [hs0Eq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
      · let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by have := s0.isLt; omega⟩
        have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
        right; left
        have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; omega
        have hs0 : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; omega)
        have hkk : (⟨idx12.val % 2, by omega⟩ : Fin 2) = 0 := Fin.ext (by dsimp only [idx12]; omega)
        exact ⟨h8, l, by rw [hs0, hkk]; exact hd, by rw [hs0, hkk]; rfl⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
      · let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by have := s0.isLt; omega⟩
        have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
        right; left
        have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; omega
        have hs0 : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; omega)
        have hkk : (⟨idx12.val % 2, by omega⟩ : Fin 2) = 1 := Fin.ext (by dsimp only [idx12]; omega)
        exact ⟨h8, l, by rw [hs0, hkk]; exact hd, by rw [hs0, hkk]; rfl⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- History-order separation (an earlier history index, not `HB`) of launch `l`'s L139 C8 `SET 0`
and launch `l`'s peer signal write, obtained through the L142 opening PE barrier field `ordPeOpen`. -/
private theorem sig_zero_lt_write {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) (l : Nat) :
    (∀ (h8 : idx.val < 8),
      let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
      let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      g.deliv (metaTag l s0 r kk) = true →
      l * 61 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + idx.val) < g.mEmitIdx r (l * 61 + 12) ∧
      g.mEmitIdx r (l * 61 + 12) < g.delivIdx (metaTag l s0 r kk)) ∧
    (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10),
      let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l * 27 + stOff < g.pEmit s0 →
      l * 61 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + idx.val) < g.mEmitIdx r (l * 61 + 12) ∧
      g.mEmitIdx r (l * 61 + 12) < g.pEmitIdx s0 (l * 27 + stOff)) ∧
    (∀ (h10 : 10 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l * 61 + stOff < g.mEmit rl →
      l * 61 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + idx.val) < g.mEmitIdx r (l * 61 + 12) ∧
      g.mEmitIdx r (l * 61 + 12) < g.mEmitIdx rl (l * 61 + stOff)) := by
  refine ⟨fun h8 hd => ?_, fun h8 h10 hp => ?_, fun h10 hm => ?_⟩
  · let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
    let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
    obtain ⟨_, hti, _, hltD, _⟩ := inv.delivAt (metaTag l s0 r kk) hd
    have hinitLt : l * 61 + 16 + 2 * r.val + kk.val < g.mEmit s0 := by
      unfold metaTag at hti; split_ifs at hti with hk0
      · have h0 : kk.val = 0 := by rw [hk0]; rfl
        have : l * 61 + 16 + 2 * r.val < g.mEmit s0 := by simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using hti
        omega
      · have h1 : kk.val = 1 := by rcases fin2_cases kk with h | h <;> [exact absurd h hk0; (rw [h]; rfl)]
        have : l * 61 + 17 + 2 * r.val < g.mEmit s0 := by simpa [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep] using hti
        omega
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l s0 r (by omega)
    have h13Init : g.mEmitIdx s0 (l * 61 + 13) < g.tagInitIdx (metaTag l s0 r kk) := by
      unfold metaTag; split_ifs <;> simp only [Ghost.tagInitIdx, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte] <;>
        exact mEmitIdx_lt_of_lt inv (by omega) (by omega)
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by omega) hr12, Nat.lt_trans h1213 (Nat.lt_trans h13Init hltD)⟩
  · let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
    let s0 := rankOf sn (localRankOf r)
    have hp' : l * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit s0 := hp
    have hp1 : l * 27 + 1 < g.pEmit s0 := by split_ifs at hp' <;> omega
    obtain ⟨hm14, h141⟩ := inv.ordGr1P l s0 hp1
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l s0 r (by omega)
    have h1314 := mEmitIdx_lt_of_lt inv (by omega : l * 61 + 13 < l * 61 + 14) hm14
    have h1st := pEmitIdx_lt_of_lt inv (show l * 27 + 1 < l * 27 + (if nodeOf r = 0 then 6 else 11) by split_ifs <;> omega) hp'
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by omega) hr12, Nat.lt_trans h1213 (Nat.lt_trans h1314 (Nat.lt_trans h141 h1st))⟩
  · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
    let rl := rankOf (nodeOf r) srcLr
    have hm' : l * 61 + (if localRankOf r = 0 then 37 else 41) < g.mEmit rl := hm
    have hm13 : l * 61 + 13 < g.mEmit rl := by split_ifs at hm' <;> omega
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l rl r hm13
    have h13st := mEmitIdx_lt_of_lt inv (show l * 61 + 13 < l * 61 + (if localRankOf r = 0 then 37 else 41) by split_ifs <;> omega) hm'
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by have := idx.isLt; omega) hr12, Nat.lt_trans h1213 h13st⟩

/-- Helper: launch `l' < l`'s signal write strictly precedes `metaCta r`'s `l * 61 + 12`. -/
private theorem prev_sig_write_lt_open {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) {l' l : Nat} (hlt : l' < l) (h12 : l * 61 + 12 < g.mEmit r) :
    (∀ (h8 : idx.val < 8),
      let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩; let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      g.deliv (metaTag l' s0 r kk) = true → g.delivIdx (metaTag l' s0 r kk) < g.mEmitIdx r (l * 61 + 12)) ∧
    (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10),
      let sn : Fin 2 := ⟨idx.val - 8, by omega⟩; let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l' * 27 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l' * 27 + stOff) < g.mEmitIdx r (l * 61 + 12)) ∧
    (∀ (h10 : 10 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩; let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l' * 61 + stOff < g.mEmit rl → g.mEmitIdx rl (l' * 61 + stOff) < g.mEmitIdx r (l * 61 + 12)) := by
  refine ⟨fun h8 _ => ?_, fun h8 h10 _ => ?_, fun h10 _ => ?_⟩
  · let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩; let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
    have hmw : l' * 61 + 24 + 2 * s0.val + kk.val < g.mEmit r := by have := s0.isLt; have := kk.isLt; omega
    have h1 := (inv.ordMetaWait l' r s0 kk hmw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * 61 + 24 + 2 * s0.val + kk.val < l * 61 + 12 by have := s0.isLt; have := kk.isLt; omega) h12
    exact Nat.lt_trans h1 h2
  · let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
    have hrw : l' * 61 + 32 + sn.val < g.mEmit r := by have := sn.isLt; omega
    have h1 := (inv.ordRelayWait l' r sn hrw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * 61 + 32 + sn.val < l * 61 + 12 by have := sn.isLt; omega) h12
    exact Nat.lt_trans h1 h2
  · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
    have hfw : l' * 61 + 46 + srcLr.val < g.mEmit r := by have := srcLr.isLt; omega
    have h1 := (inv.ordFwdWait l' r srcLr hfw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * 61 + 46 + srcLr.val < l * 61 + 12 by have := srcLr.isLt; omega) h12
    exact Nat.lt_trans h1 h2

/-- No occurrence strictly between launch `l`'s signal write and any launch-`l` wait on
`sigCellOf r idx` (by `metaCta r` or `pushCta r`) writes `sigCellOf r idx`, establishing
`ReadsFrom` for C3, C4, C12 (`metaCta` and `pushCta`), and C14 (`pushCta`) across all `K` launches! -/
private theorem no_sig_write_between {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) (l : Nat) {i j : Nat}
    (hwrAfterOpen : l * 61 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 61 + 12) < i)
    (hwtBeforeClose : l * 61 + 59 < g.mEmit r → j < g.mEmitIdx r (l * 61 + 59))
    (hsameLaunch :
      (∀ (h8 : idx.val < 8), let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩; let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
        g.deliv (metaTag l s0 r kk) = true → g.delivIdx (metaTag l s0 r kk) = i) ∧
      (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10), let sn : Fin 2 := ⟨idx.val - 8, by omega⟩; let s0 := rankOf sn (localRankOf r)
        let stOff := if nodeOf r = 0 then 6 else 11
        l * 27 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l * 27 + stOff) = i) ∧
      (∀ (h10 : 10 ≤ idx.val), let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩; let rl := rankOf (nodeOf r) srcLr
        let stOff := if localRankOf r = 0 then 37 else 41
        l * 61 + stOff < g.mEmit rl → g.mEmitIdx rl (l * 61 + stOff) = i))
    {mid : Nat} {x : Occurrence} (h1 : i < mid) (h2 : mid < j) (hmid : s.history[mid]? = some x) :
    x.extendsRelease (.word (sigCellOf r idx)) := by
  intro k m hacc hwr
  exfalso
  rcases classify_sig_write inv hmid r idx hacc hwr with
    ⟨l', hlt', rfl⟩ | ⟨h8, l', hd', rfl⟩ | ⟨h8, h10, l', hp', rfl⟩ | ⟨h10, l', hm', rfl⟩
  · by_cases hle : l' ≤ l
    · have := mEmitIdx_lt_of_lt inv (show l' * 61 + idx.val < l * 61 + 12 by have := idx.isLt; omega) hwrAfterOpen.1
      omega
    · have h59 : l * 61 + 59 < g.mEmit r := by omega
      have h59lt := mEmitIdx_lt_of_lt inv (show l * 61 + 59 < l' * 61 + idx.val by omega) hlt'
      have := hwtBeforeClose h59; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).1 h8 hd'; omega
    · have := hsameLaunch.1 h8 hd'; omega
    · have hopen := (sig_zero_lt_write inv r idx l').1 h8 hd'
      have h59 : l * 61 + 59 < g.mEmit r := by omega
      have h5912 := mEmitIdx_lt_of_lt inv (show l * 61 + 59 < l' * 61 + 12 by omega) hopen.1
      have := hwtBeforeClose h59; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.1 h8 h10 hp'; omega
    · have := hsameLaunch.2.1 h8 h10 hp'; omega
    · have hopen := (sig_zero_lt_write inv r idx l').2.1 h8 h10 hp'
      have h59 : l * 61 + 59 < g.mEmit r := by omega
      have h5912 := mEmitIdx_lt_of_lt inv (show l * 61 + 59 < l' * 61 + 12 by omega) hopen.1
      have := hwtBeforeClose h59; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.2 h10 hm'; omega
    · have := hsameLaunch.2.2 h10 hm'; omega
    · have hopen := (sig_zero_lt_write inv r idx l').2.2 h10 hm'
      have h59 : l * 61 + 59 < g.mEmit r := by omega
      have h5912 := mEmitIdx_lt_of_lt inv (show l * 61 + 59 < l' * 61 + 12 by omega) hopen.1
      have := hwtBeforeClose h59; omega

/-- Helper: `pushCta r`'s launch `l` step `< 25` strictly precedes `metaCta r`'s `l * 61 + 59` whenever `l * 61 + 59 < g.mEmit r`. -/
private theorem push_lt25_lt_meta59 {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (l st : Nat) (hst : st < 25) (h59 : l * 61 + 59 < g.mEmit r) :
    g.pEmitIdx r (l * 27 + st) < g.mEmitIdx r (l * 61 + 59) := by
  obtain ⟨hp25, h2558⟩ := inv.ordGr3M l r (by omega)
  have h1 := pEmitIdx_lt_of_lt inv (show l * 27 + st < l * 27 + 25 by omega) hp25
  have h2 := mEmitIdx_lt_of_lt inv (show l * 61 + 58 < l * 61 + 59 by omega) h59
  omega

/-- C3 own-rank metadata signal HB (`metaCta d` waits on own `metaSigCell d s0 k`). -/
private theorem hb_metaSig_meta {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (d s0 : Fin 4) (k : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * 61 + 24 + 2 * s0.val + k.val < g.mEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧
    HB (multiForwardingLaunch K reach p w) s.history q
      (g.delivIdx (metaTag l s0 d k)) (g.mEmitIdx d (l * 61 + 24 + 2 * s0.val + k.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordMetaWait l d s0 k hwLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d k) hd
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * 61 + 24 + 2 * s0.val + k.val) hwLt
  let idx12 : Fin 12 := ⟨s0.val * 2 + k.val, by have := s0.isLt; have := k.isLt; omega⟩
  have hsc : sigCellOf d idx12 = metaSigCell d s0 k := sigCellOf_meta d s0 k
  have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; have := k.isLt; omega
  have hs0Eq : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hkEq : (⟨idx12.val % 2, by omega⟩ : Fin 2) = k := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).1 h8
  have hopen' : l * 61 + 12 < g.mEmit d ∧ g.mEmitIdx d (l * 61 + 12) < g.delivIdx (metaTag l s0 d k) := by
    dsimp only at hopen; rw [hs0Eq, hkEq] at hopen; exact ⟨(hopen hd).1, (hopen hd).2.2⟩
  have hrf : ReadsFrom s.history (g.delivIdx (metaTag l s0 d k))
      (g.mEmitIdx d (l * 61 + 24 + 2 * s0.val + k.val)) (.word (metaSigCell d s0 k)) := by
    rw [← hsc]
    refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
      (fun h59 => mEmitIdx_lt_of_lt inv (by have := s0.isLt; have := k.isLt; omega) h59)
      ⟨fun _ _ => by simp [hs0Eq, hkEq], fun hge _ _ => by omega, fun hge _ => by omega⟩ h1 h2 hmid, fun h => h⟩
  have hevW : (metaRepStep p d ((l * 61 + 24 + 2 * s0.val + k.val) / 61)
      ⟨(l * 61 + 24 + 2 * s0.val + k.val) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta d, .wait (.word (metaSigCell d s0 k)) .ge 1 (.shmem .acquire), .noValue⟩ := by
    have hmod : (l * 61 + 24 + 2 * s0.val + k.val) % 61 = 24 + 2 * s0.val + k.val := by have := s0.isLt; have := k.isLt; omega
    simp only [hmod]
    fin_cases s0 <;> fin_cases k <;> simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
  have hrel : (Event.complete ((metaTag l s0 d k).transfer p)).releaseOf? =
      some (.word (metaSigCell d s0 k), .shmem .release) := by
    rcases fin2_cases k with rfl | rfl <;> simp [metaTag, TxTag.transfer, splitPut, offsetPut, Event.releaseOf?]
  refine ⟨hd, ?_⟩
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 k)) (m := .shmem .release) _
    (by rw [hdelAt]; rfl) (by rw [hatW, hevW]; rfl) hrel hrf
  exact ⟨.word (metaSigCell d s0 k), .shmem .release, .shmem .acquire, hrel, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩

/-- **C14 (`#1451` `db071a9c8`, pinned L278 / repaired L322)**: direct own-rank `.shmem` HB from
`metaTag l s0 d k` delivery directly to `pushCta d`'s OWN C14 wait (`l * 27 + 16 + 2 * s0 + k`) —
strictly `.ownRank`, zero CUDA barrier used for `recv_offsets`! -/
private theorem hb_metaSig_push {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (d s0 : Fin 4) (k : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * 27 + 16 + 2 * s0.val + k.val < g.pEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧
    HB (multiForwardingLaunch K reach p w) s.history q
      (g.delivIdx (metaTag l s0 d k)) (g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordPushMetaWait l d s0 k hwLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d k) hd
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 27 + 16 + 2 * s0.val + k.val) hwLt
  let idx12 : Fin 12 := ⟨s0.val * 2 + k.val, by have := s0.isLt; have := k.isLt; omega⟩
  have hsc : sigCellOf d idx12 = metaSigCell d s0 k := sigCellOf_meta d s0 k
  have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; have := k.isLt; omega
  have hs0Eq : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hkEq : (⟨idx12.val % 2, by omega⟩ : Fin 2) = k := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).1 h8
  have hopen' : l * 61 + 12 < g.mEmit d ∧ g.mEmitIdx d (l * 61 + 12) < g.delivIdx (metaTag l s0 d k) := by
    dsimp only at hopen; rw [hs0Eq, hkEq] at hopen; exact ⟨(hopen hd).1, (hopen hd).2.2⟩
  have hrf : ReadsFrom s.history (g.delivIdx (metaTag l s0 d k))
      (g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)) (.word (metaSigCell d s0 k)) := by
    rw [← hsc]
    refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
      (fun h59 => by
        have := push_lt25_lt_meta59 inv d l (16 + 2 * s0.val + k.val) (by have := s0.isLt; have := k.isLt; omega) h59
        simpa [Nat.add_assoc] using this)
      ⟨fun _ _ => by simp [hs0Eq, hkEq], fun hge _ _ => by omega, fun hge _ => by omega⟩ h1 h2 hmid, fun h => h⟩
  have hevW : (pushRepStep p d ((l * 27 + 16 + 2 * s0.val + k.val) / 27)
      ⟨(l * 27 + 16 + 2 * s0.val + k.val) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (metaSigCell d s0 k)) .ge 1 (.shmem .acquire), .noValue⟩ := by
    have hmod : (l * 27 + 16 + 2 * s0.val + k.val) % 27 = 16 + 2 * s0.val + k.val := by have := s0.isLt; have := k.isLt; omega
    simp only [hmod]
    fin_cases s0 <;> fin_cases k <;> simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
  have hrel : (Event.complete ((metaTag l s0 d k).transfer p)).releaseOf? =
      some (.word (metaSigCell d s0 k), .shmem .release) := by
    rcases fin2_cases k with rfl | rfl <;> simp [metaTag, TxTag.transfer, splitPut, offsetPut, Event.releaseOf?]
  refine ⟨hd, ?_⟩
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 k)) (m := .shmem .release) _
    (by rw [hdelAt]; rfl) (by rw [hatW, hevW]; rfl) hrel hrf
  exact ⟨.word (metaSigCell d s0 k), .shmem .release, .shmem .acquire, hrel, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩

/-- Own-rank `relaySig` → `relayWait` `ReadsFrom` (used both for C8 reuse and `hb_quiet_hop1`). -/
private theorem readsFrom_relaySig {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (rl : Fin 4) (sn : Fin 2) (hwLt : l * 61 + 32 + sn.val < g.mEmit rl) :
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 27 + (if nodeOf rl = 0 then 6 else 11)
    st < g.pEmit s0 ∧
    ReadsFrom s.history (g.pEmitIdx s0 st) (g.mEmitIdx rl (l * 61 + 32 + sn.val))
      (.word (relaySigCell rl sn)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordRelayWait l rl sn hwLt
  let idx12 : Fin 12 := ⟨8 + sn.val, by have := sn.isLt; omega⟩
  have hsc : sigCellOf rl idx12 = relaySigCell rl sn := sigCellOf_relay rl sn
  have h8 : 8 ≤ idx12.val := by dsimp only [idx12]; omega
  have h10 : idx12.val < 10 := by dsimp only [idx12]; have := sn.isLt; omega
  have hsnEq : (⟨idx12.val - 8, by omega⟩ : Fin 2) = sn := Fin.ext (by dsimp only [idx12]; omega)
  have hopen := (sig_zero_lt_write inv rl idx12 l).2.1 h8 h10
  dsimp only at hopen; rw [hsnEq] at hopen
  have hopen' : l * 61 + 12 < g.mEmit rl ∧
      g.mEmitIdx rl (l * 61 + 12) < g.pEmitIdx (rankOf sn (localRankOf rl)) (l * 27 + if nodeOf rl = 0 then 6 else 11) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv rl idx12 l hopen'
    (fun h59 => mEmitIdx_lt_of_lt inv (by have := sn.isLt; omega) h59)
    ⟨fun hlt8 _ => by omega, fun _ _ _ => by simp [hsnEq], fun hge10 _ => by omega⟩ h1 h2 hmid, fun h => h⟩

/-- Own-rank `fwdSig` → `metaCta d` `fwdWait` `ReadsFrom`. -/
private theorem readsFrom_fwdSig_meta {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 61 + 46 + srcLr.val < g.mEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 61 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.mEmitIdx d (l * 61 + 46 + srcLr.val))
      (.word (fwdSigCell d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordFwdWait l d srcLr hwLt
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
  have hsc : sigCellOf d idx12 = fwdSigCell d srcLr := sigCellOf_fwd d srcLr
  have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; omega
  have hlrEq : (⟨idx12.val - 10, by dsimp only [idx12]; have := srcLr.isLt; omega⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx12]; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).2.2 h10
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * 61 + 12 < g.mEmit d ∧
      g.mEmitIdx d (l * 61 + 12) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * 61 + if localRankOf d = 0 then 37 else 41) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
    (fun h59 => mEmitIdx_lt_of_lt inv (by have := srcLr.isLt; omega) h59)
    ⟨fun hlt8 _ => by omega, fun _ hlt10 _ => by omega, fun _ _ => by simp [hlrEq]⟩ h1 h2 hmid, fun h => h⟩

/-- Own-rank `fwdSig` → `pushCta d` C12 `fwdWait` `ReadsFrom`. -/
private theorem readsFrom_fwdSig_push {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 27 + 14 + srcLr.val < g.pEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 61 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.pEmitIdx d (l * 27 + 14 + srcLr.val))
      (.word (fwdSigCell d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordPushFwdWait l d srcLr hwLt
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
  have hsc : sigCellOf d idx12 = fwdSigCell d srcLr := sigCellOf_fwd d srcLr
  have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; omega
  have hlrEq : (⟨idx12.val - 10, by dsimp only [idx12]; have := srcLr.isLt; omega⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx12]; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).2.2 h10
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * 61 + 12 < g.mEmit d ∧
      g.mEmitIdx d (l * 61 + 12) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * 61 + if localRankOf d = 0 then 37 else 41) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
    (fun h59 => by
      have := push_lt25_lt_meta59 inv d l (14 + srcLr.val) (by have := srcLr.isLt; omega) h59
      simpa [Nat.add_assoc] using this)
    ⟨fun hlt8 _ => by omega, fun _ hlt10 _ => by omega, fun _ _ => by simp [hlrEq]⟩ h1 h2 hmid, fun h => h⟩

private theorem all_onlyAddsTo_delivered {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (a : Agent) {idx : Nat} {x : Occurrence} (hidx : s.history[idx]? = some x) :
    x.onlyAddsTo (.delivered a) := by
  rcases inv.histExhaust idx x hidx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold metaRepStep metaFlagStep; generalize metaStepKind ⟨k % 61, Nat.mod_lt _ (by decide)⟩ = kind
    cases kind <;> dsimp only [FwdFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, intraBar, gridBar]
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold pushRepStep pushFlagStep; generalize pushStepKind ⟨k % 27, Nat.mod_lt _ (by decide)⟩ = kind
    cases kind <;> dsimp only [FwdFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, intraBar, gridBar]
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    refine ⟨?_, fun q _ h => by cases h⟩
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut]

/-- Signed Hop-1 `QuietCompletionEdge` (`Or.inr rfl`, strictly `.ownRank`!):
delivery of `dataPut l p s0 d` into `rl := relayOf s0 (nodeOf d)` happens-before `metaCta rl`'s
C4 own-rank wait `l * 61 + 32 + (nodeOf s0).val` at `p.relayDataCell l s0 d k`. -/
private theorem hb_quiet_hop1 {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 61 + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d))) :
    g.deliv (.data l s0 d) = true ∧
    HB (multiForwardingLaunch K reach p w) s.history (p.relayDataCell l s0 d k)
      (g.delivIdx (.data l s0 d)) (g.mEmitIdx (relayOf s0 (nodeOf d)) (l * 61 + 32 + (nodeOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hndRl : nodeOf rl = nodeOf d := by simp [rl, relayOf]
  have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  obtain ⟨hsigLt, hrf⟩ := readsFrom_relaySig inv l rl (nodeOf s0) hwLt
  rw [hsEq, hndRl] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt rl (l * 61 + 32 + (nodeOf s0).val) hwLt
  have hevW : (metaRepStep p rl ((l * 61 + 32 + (nodeOf s0).val) / 61)
      ⟨(l * 61 + 32 + (nodeOf s0).val) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf s0) with hns | hns
    · simp only [hns, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 61 + 32) / 61 = l := by omega
      have h2 : (l * 61 + 32) % 61 = 32 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hns, Fin.val_one]
      have h1 : (l * 61 + 32 + 1) / 61 = l := by omega
      have h2 : (l * 61 + 32 + 1) % 61 = 33 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * 27 + (if nodeOf d = 0 then 5 else 10)
  let qN := 4 * l + (if nodeOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.pEmit s0 ∧ g.deliv (.data l s0 d) = true ∧
      g.delivIdx (.data l s0 d) < g.pEmitIdx s0 qStep ∧
      g.pEmitIdx s0 qStep < g.pEmitIdx s0 (l * 27 + if nodeOf d = 0 then 6 else 11) := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, hnd, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet0 l s0 d hnd (by omega)
      exact ⟨by omega, hd, hlt, pEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
    · simp only [qStep, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet1 l s0 d hnd (by omega)
      exact ⟨by omega, hd, hlt, pEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.data l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.pEmitAt s0 qStep hqLt
  obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (l * 27 + if nodeOf d = 0 then 6 else 11) hsigLt
  have hevQ : (pushRepStep p s0 (qStep / 27) ⟨qStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .wait (.delivered (pushCta s0)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, qN, hnd, ↓reduceIte]
      have h1 : (l * 27 + 5) / 27 = l := by omega
      have h2 : (l * 27 + 5) % 27 = 5 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 27 + 10) / 27 = l := by omega
      have h2 : (l * 27 + 10) % 27 = 10 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired]
  have hevR : (pushRepStep p s0 ((l * 27 + if nodeOf d = 0 then 6 else 11) / 27)
      ⟨(l * 27 + if nodeOf d = 0 then 6 else 11) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte]
      have h1 : (l * 27 + 6) / 27 = l := by omega
      have h2 : (l * 27 + 6) % 27 = 6 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, rl, hnd]
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 27 + 11) / 27 = l := by omega
      have h2 : (l * 27 + 11) % 27 = 11 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, rl, hnd]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨pushCta s0, dataPut l p s0 d, g.tagInitIdx (.data l s0 d), g.pEmitIdx s0 qStep,
    g.pEmitIdx s0 (l * 27 + if nodeOf d = 0 then 6 else 11), pushCta s0, metaCta rl,
    .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [dataPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨pushCta s0, .complete (dataPut l p s0 d), pushCta s0, .delivered (pushCta s0), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (pushCta s0) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩),
      .word (relaySigCell rl (nodeOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (relaySigCell rl (nodeOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Signed Hop-2 `QuietCompletionEdge` for `metaCta d` (C11 + C12, `Or.inr rfl`, strictly `.ownRank`!). -/
private theorem hb_quiet_hop2_meta {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 61 + 46 + (localRankOf s0).val < g.mEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB (multiForwardingLaunch K reach p w) s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.mEmitIdx d (l * 61 + 46 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := readsFrom_fwdSig_meta inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * 61 + 46 + (localRankOf s0).val) hwLt
  have hevW : (metaRepStep p d ((l * 61 + 46 + (localRankOf s0).val) / 61)
      ⟨(l * 61 + 46 + (localRankOf s0).val) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta d, .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 61 + 46) / 61 = l := by omega
      have h2 : (l * 61 + 46) % 61 = 46 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 61 + 46 + 1) / 61 = l := by omega
      have h2 : (l * 61 + 46 + 1) % 61 = 47 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * 61 + (if localRankOf d = 0 then 36 else 40)
  let qN := 4 * l + (if localRankOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.mEmit rl ∧ g.deliv (.fwd l s0 d) = true ∧
      g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl qStep ∧
      g.mEmitIdx rl qStep < g.mEmitIdx rl (l * 61 + if localRankOf d = 0 then 37 else 41) := by
    have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, hld, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 0 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet0 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
    · simp only [qStep, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 1 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet1 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl qStep hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * 61 + if localRankOf d = 0 then 37 else 41) hsigLt
  have hevQ : (metaRepStep p rl (qStep / 61) ⟨qStep % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, qN, hld, ↓reduceIte]
      have h1 : (l * 61 + 36) / 61 = l := by omega
      have h2 : (l * 61 + 36) % 61 = 36 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 61 + 40) / 61 = l := by omega
      have h2 : (l * 61 + 40) % 61 = 40 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired]
  have hevR : (metaRepStep p rl ((l * 61 + if localRankOf d = 0 then 37 else 41) / 61)
      ⟨(l * 61 + if localRankOf d = 0 then 37 else 41) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, ↓reduceIte]
      have h1 : (l * 61 + 37) / 61 = l := by omega
      have h2 : (l * 61 + 37) % 61 = 37 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
    · simp only [hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 61 + 41) / 61 = l := by omega
      have h2 : (l * 61 + 41) % 61 = 41 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, g.tagInitIdx (.fwd l s0 d), g.mEmitIdx rl qStep,
    g.mEmitIdx rl (l * 61 + if localRankOf d = 0 then 37 else 41), metaCta rl, metaCta d,
    .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩),
      .word (fwdSigCell d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigCell d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Signed Hop-2 `QuietCompletionEdge` for `pushCta d` (C11 + C12, `Or.inr rfl`, strictly `.ownRank`!). -/
private theorem hb_quiet_hop2_push {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 27 + 14 + (localRankOf s0).val < g.pEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB (multiForwardingLaunch K reach p w) s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.pEmitIdx d (l * 27 + 14 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := readsFrom_fwdSig_push inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 27 + 14 + (localRankOf s0).val) hwLt
  have hevW : (pushRepStep p d ((l * 27 + 14 + (localRankOf s0).val) / 27)
      ⟨(l * 27 + 14 + (localRankOf s0).val) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 27 + 14) / 27 = l := by omega
      have h2 : (l * 27 + 14) % 27 = 14 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 27 + 14 + 1) / 27 = l := by omega
      have h2 : (l * 27 + 14 + 1) % 27 = 15 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * 61 + (if localRankOf d = 0 then 36 else 40)
  let qN := 4 * l + (if localRankOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.mEmit rl ∧ g.deliv (.fwd l s0 d) = true ∧
      g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl qStep ∧
      g.mEmitIdx rl qStep < g.mEmitIdx rl (l * 61 + if localRankOf d = 0 then 37 else 41) := by
    have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, hld, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 0 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet0 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
    · simp only [qStep, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 1 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet1 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl qStep hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * 61 + if localRankOf d = 0 then 37 else 41) hsigLt
  have hevQ : (metaRepStep p rl (qStep / 61) ⟨qStep % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, qN, hld, ↓reduceIte]
      have h1 : (l * 61 + 36) / 61 = l := by omega
      have h2 : (l * 61 + 36) % 61 = 36 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 61 + 40) / 61 = l := by omega
      have h2 : (l * 61 + 40) % 61 = 40 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired]
  have hevR : (metaRepStep p rl ((l * 61 + if localRankOf d = 0 then 37 else 41) / 61)
      ⟨(l * 61 + if localRankOf d = 0 then 37 else 41) % 61, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, ↓reduceIte]
      have h1 : (l * 61 + 37) / 61 = l := by omega
      have h2 : (l * 61 + 37) % 61 = 37 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
    · simp only [hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 61 + 41) / 61 = l := by omega
      have h2 : (l * 61 + 41) % 61 = 41 := by omega
      simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, g.tagInitIdx (.fwd l s0 d), g.mEmitIdx rl qStep,
    g.mEmitIdx rl (l * 61 + if localRankOf d = 0 then 37 else 41), metaCta rl, pushCta d,
    .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩),
      .word (fwdSigCell d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigCell d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-! ### Public C8 Signal Reuse Theorems (Owner 9.7 Q4 (b) & 9.8 Q2 (c), strictly `.ownRank`) -/

/-- **C8 Zeroing Mode Discipline (Owner 9.7 Q4 (b)):**
1. Every L139 zeroing step emits `.bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩`, and
2. In every reachable run of `multiForwardingLaunch K reach p w`, every occurrence accessing any
   signal word `sigCellOf r idx` uses a `.shmem` mode (zero plain stores or loads on signal words). -/
theorem multiForwarding_c8_zeroing_shmem_only (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaRepStep p r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final, Run (multiForwardingLaunch K reach p w)
        ((multiForwardingLaunch K reach p w).initial init) sched final →
      ∀ (i : Nat) (x : Occurrence), final.history[i]? = some x → ∀ r idx k m,
        x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) := by
  refine ⟨fun r l idx => ?_, fun sched final run i x hi r idx k m hacc => ?_⟩
  · simp [metaRepStep, metaFlagStep, metaStepKind, idx.isLt, mkStep, FwdFlags.repaired]
  · obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
    exact no_plain_access_sig inv hi r idx hacc

/-- **C8 Cross-Launch Signal Reuse Ordering (`HB` at `reach = .ownRank` and arbitrary `reach`,
Owner 9.7 Q4 (b) + 9.8 Q2 (c)):**
In every reachable run of `multiForwardingLaunch K reach p w`, for ANY two history occurrences
`i < j` touching `sigCellOf r idx` where `j` is `metaCta r`'s L139 C8 `SET 0` on `sigCellOf r idx`,
EVERY prior occurrence `i` touching `sigCellOf r idx` — whether a prior launch's L139 `SET 0`,
a prior launch's peer signal write (`splitPut`/`offsetPut` delivery, `relaySig`, or `fwdSig`),
or a prior launch's signal wait (by `metaCta r` C3/C4/C12/C14 OR `pushCta r` C12/C14!) —
strictly happens-before `j` at `reach` (including `.ownRank`), using ZERO `CountingEdge`s and
ZERO `intraBar` edges! -/
theorem multiForwarding_c8_prior_access_hb_next_zero (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {i j : Nat} {xi xj : Occurrence} {k : AccessKind} {m : Mode}
    (hlt : i < j)
    (hi : final.history[i]? = some xi)
    (hj : final.history[j]? = some xj)
    (haccI : xi.access (sigCellOf r idx) k m)
    (hzeroJ : xj = .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    HB (multiForwardingLaunch K reach p w) final.history (sigCellOf r idx) i j := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hjId : ∃ lJ, lJ * 61 + idx.val < g.mEmit r ∧ j = g.mEmitIdx r (lJ * 61 + idx.val) := by
    have haccJ : xj.access (sigCellOf r idx) .store (.shmem .release) := by
      rw [hzeroJ]; simp [Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]
    rcases classify_sig_write inv hj r idx haccJ rfl with
      ⟨lJ, hltJ, rfl⟩ | ⟨_, l', hd', rfl⟩ | ⟨_, _, l', hp', rfl⟩ | ⟨_, l', hm', rfl⟩
    · exact ⟨lJ, hltJ, rfl⟩
    · exfalso; obtain ⟨_, _, _, _, hdel⟩ := inv.delivAt _ hd'; rw [hdel] at hj; cases hj; cases hzeroJ
    · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt _ _ hp'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq] at hzeroJ
      exact absurd hzeroJ.1 (Ne.symm (metaCta_ne_pushCta _ _))
    · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt _ _ hm'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq, Emission.mk.injEq] at hzeroJ
      rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hzeroJ <;>
        (have hmod : (l' * 61 + 37) % 61 = 37 := by omega
         have hmod2 : (l' * 61 + 41) % 61 = 41 := by omega
         simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, hmod, hmod2] at hzeroJ)
  obtain ⟨lJ, hltJ, rfl⟩ := hjId
  have hsp : (sigCellOf r idx).space = .global r.val := sigCellOf_space r idx
  by_cases hwr : k.writes = true
  · rcases classify_sig_write inv hi r idx haccI hwr with
      ⟨lI, hltI, rfl⟩ | ⟨h8, lI, hdI, rfl⟩ | ⟨h8, h10, lI, hpI, rfl⟩ | ⟨h10, lI, hmI, rfl⟩
    · have hstLt : lI * 61 + idx.val < lJ * 61 + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; omega
        · have := mEmitIdx_lt_of_lt inv hgt hltI; omega
      exact hb_po_meta_emits inv _ hstLt hltJ
    · let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
      let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).1 h8 hdI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * 61 + idx.val < lI * 61 + 12 by have := idx.isLt; omega) hopen.1
        omega
      have hmwLt : lI * 61 + 24 + 2 * s0.val + kk.val < lJ * 61 + idx.val := by
        have := s0.isLt; have := kk.isLt; omega
      have h1 := (hb_metaSig_meta inv lI r s0 kk (sigCellOf r idx) hsp (Nat.lt_trans hmwLt hltJ)).2
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hmwLt hltJ)
    · let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).2.1 h8 h10 hpI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * 61 + idx.val < lI * 61 + 12 by have := idx.isLt; omega) hopen.1
        omega
      have hrwLt : lI * 61 + 32 + sn.val < lJ * 61 + idx.val := by have := sn.isLt; omega
      obtain ⟨_, hrf⟩ := readsFrom_relaySig inv lI r sn (Nat.lt_trans hrwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (lI * 27 + if nodeOf r = 0 then 6 else 11) hpI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * 61 + 32 + sn.val) (Nat.lt_trans hrwLt hltJ)
      have hevR : (pushRepStep p s0 ((lI * 27 + if nodeOf r = 0 then 6 else 11) / 27)
          ⟨(lI * 27 + if nodeOf r = 0 then 6 else 11) % 27, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨pushCta s0, .bump ⟨.word (relaySigCell r sn), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (nodeOf r) with hnr | hnr
        · simp only [hnr, ↓reduceIte]
          have h1 : (lI * 27 + 6) / 27 = lI := by omega
          have h2 : (lI * 27 + 6) % 27 = 6 := by omega
          simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, s0, relayOf, ← hnr]
        · simp only [hnr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1 : (lI * 27 + 11) / 27 = lI := by omega
          have h2 : (lI * 27 + 11) % 27 = 11 := by omega
          simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, s0, relayOf, ← hnr]
      have hevW : (metaRepStep p r ((lI * 61 + 32 + sn.val) / 61)
          ⟨(lI * 61 + 32 + sn.val) % 61, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta r, .wait (.word (relaySigCell r sn)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases sn with hsn | hsn
        · simp only [hsn, Fin.val_zero, Nat.add_zero]
          have h1 : (lI * 61 + 32) / 61 = lI := by omega
          have h2 : (lI * 61 + 32) % 61 = 32 := by omega
          simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
        · simp only [hsn, Fin.val_one]
          have h1 : (lI * 61 + 32 + 1) / 61 = lI := by omega
          have h2 : (lI * 61 + 32 + 1) % 61 = 33 := by omega
          simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
      have h1 : HB (multiForwardingLaunch K reach p w) final.history (sigCellOf r idx)
          (g.pEmitIdx s0 (lI * 27 + if nodeOf r = 0 then 6 else 11)) (g.mEmitIdx r (lI * 61 + 32 + sn.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (relaySigCell r sn)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (relaySigCell r sn), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hrwLt hltJ)
    · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).2.2 h10 hmI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * 61 + idx.val < lI * 61 + 12 by have := idx.isLt; omega) hopen.1
        omega
      have hfwLt : lI * 61 + 46 + srcLr.val < lJ * 61 + idx.val := by have := srcLr.isLt; omega
      obtain ⟨_, hrf⟩ := readsFrom_fwdSig_meta inv lI r srcLr (Nat.lt_trans hfwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.mEmitAt rl (lI * 61 + if localRankOf r = 0 then 37 else 41) hmI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * 61 + 46 + srcLr.val) (Nat.lt_trans hfwLt hltJ)
      have hevR : (metaRepStep p rl ((lI * 61 + if localRankOf r = 0 then 37 else 41) / 61)
          ⟨(lI * 61 + if localRankOf r = 0 then 37 else 41) % 61, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta rl, .bump ⟨.word (fwdSigCell r srcLr), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (localRankOf r) with hlr | hlr
        · simp only [hlr, ↓reduceIte]
          have h1 : (lI * 61 + 37) / 61 = lI := by omega
          have h2 : (lI * 61 + 37) % 61 = 37 := by omega
          simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, rl, ← hlr]
        · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1 : (lI * 61 + 41) / 61 = lI := by omega
          have h2 : (lI * 61 + 41) % 61 = 41 := by omega
          simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, rl, ← hlr]
      have hevW : (metaRepStep p r ((lI * 61 + 46 + srcLr.val) / 61)
          ⟨(lI * 61 + 46 + srcLr.val) % 61, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta r, .wait (.word (fwdSigCell r srcLr)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases srcLr with hlr | hlr
        · simp only [hlr, Fin.val_zero, Nat.add_zero]
          have h1 : (lI * 61 + 46) / 61 = lI := by omega
          have h2 : (lI * 61 + 46) % 61 = 46 := by omega
          simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
        · simp only [hlr, Fin.val_one]
          have h1 : (lI * 61 + 46 + 1) / 61 = lI := by omega
          have h2 : (lI * 61 + 46 + 1) % 61 = 47 := by omega
          simp [h1, h2, metaRepStep, metaFlagStep, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
      have h1 : HB (multiForwardingLaunch K reach p w) final.history (sigCellOf r idx)
          (g.mEmitIdx rl (lI * 61 + if localRankOf r = 0 then 37 else 41)) (g.mEmitIdx r (lI * 61 + 46 + srcLr.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (fwdSigCell r srcLr)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (fwdSigCell r srcLr), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hfwLt hltJ)
  · rcases inv.histExhaust i xi hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hrEq : r' = r := by
        simp only [Occurrence.access] at haccI
        unfold metaRepStep metaFlagStep at haccI
        generalize metaStepKind ⟨k' % 61, Nat.mod_lt _ (by decide)⟩ = kind at haccI
        cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at haccI <;> (try split_ifs at haccI) <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at haccI
        all_goals
          first
          | (rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr)
          | (rcases haccI with ⟨_, hcell, _⟩
             have hsp' := congrArg Addr.space hcell
             simp [sigCellOf_space, metaSigCell, relaySigCell, fwdSigCell] at hsp'
             exact Fin.ext hsp'.symm)
      subst hrEq
      have hstLt : k' < lJ * 61 + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; omega
        · have := mEmitIdx_lt_of_lt inv hgt hk'; omega
      exact hb_po_meta_emits inv _ hstLt hltJ
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hval := pushStepKind_stepVal ⟨k' % 27, Nat.mod_lt _ (by decide)⟩
      simp only [Occurrence.access] at haccI
      unfold pushRepStep pushFlagStep at haccI
      have hPushInfo : r' = r ∧ 14 ≤ k' % 27 ∧ k' % 27 < 24 := by
        cases hkind : pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ <;>
          rw [hkind] at hval haccI <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at haccI <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, gridBar, dataPut] at haccI
        · rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr
        · rename_i srcLr
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [sigCellOf_space, fwdSigCell] at hsp'
          simp [PushStepKind.stepVal] at hval; have := srcLr.isLt
          exact ⟨Fin.ext hsp'.symm, by omega, by omega⟩
        · rename_i src kk
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [sigCellOf_space, metaSigCell] at hsp'
          simp [PushStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt
          exact ⟨Fin.ext hsp'.symm, by omega, by omega⟩
      obtain ⟨rfl, h14, h24⟩ := hPushInfo
      have hlLt : k' / 27 < lJ := by
        by_contra hge
        have hm44 := (inv.ordGr2P (k' / 27) r' (by omega)).1
        have h4413 := (inv.ordGr2P (k' / 27) r' (by omega)).2
        have h13k' := pEmitIdx_lt_of_lt inv (show (k' / 27) * 27 + 13 < k' by omega) hk'
        have hj44 := mEmitIdx_lt_of_lt inv (show lJ * 61 + idx.val < (k' / 27) * 61 + 44 by have := idx.isLt; omega) hm44
        omega
      have h58Lt : (k' / 27) * 61 + 58 < lJ * 61 + idx.val := by omega
      have hgr3 := hb_gridBar_p2m inv (sigCellOf r' idx) r' (k' / 27) 2 (Nat.lt_trans h58Lt hltJ)
      have h25Eq : gridPushStep (3 * (k' / 27) + (2 : Fin 3).val) = (k' / 27) * 27 + 25 := by
        unfold gridPushStep; simp [show (3 * (k' / 27) + 2) / 3 = k' / 27 by omega, show (3 * (k' / 27) + 2) % 3 = 2 by omega]
      rw [h25Eq] at hgr3
      have hp25 : (k' / 27) * 27 + 25 < g.pEmit r' := (inv.ordGr3M (k' / 27) r' (Nat.lt_trans h58Lt hltJ)).1
      have hpo1 := hb_po_push_emits inv (sigCellOf r' idx) (show k' < (k' / 27) * 27 + 25 by omega) hp25
      have hpo2 := hb_po_meta_emits inv (sigCellOf r' idx) h58Lt hltJ
      exact Relation.TransGen.trans (Relation.TransGen.trans hpo1 hgr3) hpo2
    · exfalso; obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
      simp only [Occurrence.access] at haccI
      cases tag with
      | split _ _ _ =>
        simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
        · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | offset _ _ _ =>
        simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
        · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | data _ _ _ =>
        simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
        · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
      | fwd _ _ _ =>
        simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
        · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- **C8 Same-Launch Opening-Barrier Ordering (Owner 9.7 Q4 (b)):**
In every reachable run of `multiForwardingLaunch K reach p w`, for every launch `l` and every
peer signal write `j` on `sigCellOf r idx`, `metaCta r`'s L139 C8 `SET 0` on `sigCellOf r idx`
occurs at an earlier history index `i < j`. This is history order, not happens-before; the proof
gets it through the L142 opening PE barrier. Signal words therefore start at `0` in every launch
even from arbitrary dirty initial values. -/
theorem multiForwarding_c8_zero_before_peer_write (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {j : Nat} {xj : Occurrence} {k : AccessKind} {m : Mode}
    (hj : final.history[j]? = some xj)
    (haccJ : xj.access (sigCellOf r idx) k m) (hwr : k.writes = true)
    (hnotZero : xj ≠ .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    ∃ i < j, final.history[i]? = some (.issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hzeroAt : ∀ l, l * 61 + 12 < g.mEmit r →
      final.history[g.mEmitIdx r (l * 61 + idx.val)]? = some (.issued (metaCta r)
        ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
    intro l h12
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * 61 + idx.val) (by have := idx.isLt; omega)
    have hmod : (l * 61 + idx.val) % 61 = idx.val := by have := idx.isLt; omega
    rw [hat]; simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, hmod, idx.isLt]
  rcases classify_sig_write inv hj r idx haccJ hwr with
    ⟨l, hlt, rfl⟩ | ⟨h8, l, hd, rfl⟩ | ⟨h8, h10, l, hp, rfl⟩ | ⟨h10, l, hm, rfl⟩
  · exfalso; apply hnotZero
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * 61 + idx.val) hlt
    rw [hat] at hj; cases hj
    have hmod : (l * 61 + idx.val) % 61 = idx.val := by have := idx.isLt; omega
    simp [metaRepStep, metaFlagStep, metaStepKind, mkStep, FwdFlags.repaired, hmod, idx.isLt]
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).1 h8 hd
    exact ⟨g.mEmitIdx r (l * 61 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).2.1 h8 h10 hp
    exact ⟨g.mEmitIdx r (l * 61 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).2.2 h10 hm
    exact ⟨g.mEmitIdx r (l * 61 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩

/-! ### Public Event-Level P8 Metadata Agreement Theorems -/

/-- P8 metadata agreement at completion of `multiForwardingLaunch K reach` (`0 < K`):
both `CountsAgree (K - 1) p final.mem` and `OffsetsAgree (K - 1) p final.mem` hold. -/
theorem multiForwarding_p8_complete (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree (K - 1) p final.mem ∧ OffsetsAgree (K - 1) p final.mem := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hmDone : ∀ d : Fin 4, g.mSeg d = K * 61 + 1 ∧ g.mEmit d = K * 61 := fun d => by
    rcases inv.pcMeta d with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hseg, _⟩
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · exact ⟨hseg, he⟩
  refine ⟨fun d s0 => ?_, fun d s0 => ?_⟩
  · have hd : g.deliv (.split (K - 1) s0 d) = true :=
      (inv.ordMetaWait (K - 1) d s0 0 (by have := (hmDone d).2; have := s0.isLt; omega)).1
    have h32 : 32 < g.mSeg d := by have := (hmDone d).1; omega
    exact ⟨inv.memRecvSplits (K - 1) d s0 hd, inv.memOutSplits d s0 h32⟩
  · have hd : g.deliv (.offset (K - 1) s0 d) = true :=
      (inv.ordMetaWait (K - 1) d s0 1 (by have := (hmDone d).2; have := s0.isLt; omega)).1
    have h32 : 32 < g.mSeg d := by have := (hmDone d).1; omega
    exact ⟨inv.memRecvOffsets (K - 1) d s0 hd, inv.memOutOff d s0 h32⟩

theorem forwarding_p8_complete (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree 0 p final.mem ∧ OffsetsAgree 0 p final.mem :=
  multiForwarding_p8_complete 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

/-! ### Zero-`CountingEdge`, Zero-`intraBar` DRF (`multiForwarding_drf` & `forwarding_drf`) -/

private inductive PlainWriteKind (p : Params) (g : Ghost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r d : Fin 4) (hm : l * 61 + 14 < g.mSeg r) (hi : i = g.mSegIdx r (l * 61 + 14))
      (hq : q = perNodeOffCell r d ∨ q = inOffCell r d)
  | computeOut (l : Nat) (d s0 : Fin 4) (hm : l * 61 + 32 < g.mSeg d) (hi : i = g.mSegIdx d (l * 61 + 32))
      (hq : q = outSplitsCell d s0 ∨ q = outOffCell d s0)
  | localCopy0 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 0) (hkk : kk < p.count s0 d * p.H)
      (hm : l * 61 + 56 < g.mSeg d) (hi : i = g.mSegIdx d (l * 61 + 56)) (hq : q = p.outputDataCell s0 d kk)
  | localCopy1 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 1) (hkk : kk < p.count s0 d * p.H)
      (hp : l * 27 + 24 < g.pSeg d) (hi : i = g.pSegIdx d (l * 27 + 24)) (hq : q = p.outputDataCell s0 d kk)
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = recvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = recvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d)) (hq : q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d)) (hq : q = p.recvDataCell l s0 d kk)

private inductive PlainAccessKind (p : Params) (g : Ghost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r : Fin 4) (hm : l * 61 + 14 < g.mSeg r) (hi : i = g.mSegIdx r (l * 61 + 14))
      (hq : (∃ d, q = inSplitsCell r d) ∨ (∃ d, q = perNodeOffCell r d) ∨ (∃ d, q = inOffCell r d))
  | computeOut (l : Nat) (d : Fin 4) (hm : l * 61 + 32 < g.mSeg d) (hi : i = g.mSegIdx d (l * 61 + 32))
      (hq : (∃ s0, q = recvSplitsCell l d s0) ∨ (∃ s0, q = recvOffsetsCell l d s0) ∨
            (∃ s0, q = outSplitsCell d s0) ∨ (∃ s0, q = outOffCell d s0))
  | localCopy0 (l : Nat) (d : Fin 4) (hm : l * 61 + 56 < g.mSeg d) (hi : i = g.mSegIdx d (l * 61 + 56))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 0)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 0)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.recvDataCell l (rankOf sn 0) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.outputDataCell (rankOf sn 0) d kk))
  | readMetaPush (l : Nat) (r d : Fin 4) (stOff : Nat) (hst : 2 ≤ stOff ∧ stOff ≤ 8)
      (hp : l * 27 + stOff < g.pSeg r) (hi : i = g.pSegIdx r (l * 27 + stOff))
      (hq : q = inSplitsCell r d ∨ q = inOffCell r d ∨ q = perNodeOffCell r d)
  | localCopy1 (l : Nat) (d : Fin 4) (hp : l * 27 + 24 < g.pSeg d) (hi : i = g.pSegIdx d (l * 27 + 24))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 1)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 1)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.recvDataCell l (rankOf sn 1) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.outputDataCell (rankOf sn 1) d kk))
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = inSplitsCell s0 d ∨ q = recvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = perNodeOffCell s0 d ∨ q = recvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d))
      (hq : q = p.sendDataCell s0 d kk ∨ q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d))
      (hq : q = p.relayDataCell l s0 d kk ∨ q = p.recvDataCell l s0 d kk)

private theorem classify_plain_write {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m) (hwr : k.writes = true) :
    PlainWriteKind p g i q ∨ (∃ r idx, q = sigCellOf r idx) := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStep_seg_eq] at hseg
      split_ifs at hseg with h14 h32 h56
      · dsimp only at h14
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 61; have hkEq : l * 61 + 14 = k' := by omega
          simp only [buildMetaSeg, buildMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨d, rfl | rfl⟩
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h32
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 61; have hkEq : l * 61 + 32 = k' := by omega
          simp only [computeOutMetaSeg, computeOutMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨s0, rfl | rfl⟩
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h56
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 61; have hkEq : l * 61 + 56 = k' := by omega
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy0 l r (rankOf sn 0) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaRepStep metaFlagStep at hacc
    generalize metaStepKind ⟨k' % 61, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩; exact Or.inr ⟨r, _, rfl⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨10 + (localRankOf r).val, by omega⟩, (sigCellOf_fwd _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg with h2 h3 h7 h8 h24
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · dsimp only at h24
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 27; have hkEq : l * 27 + 24 = k' := by omega
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy1 l r (rankOf sn 1) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc
    generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨8 + (nodeOf r).val, by omega⟩, (sigCellOf_relay _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.splitDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, ⟨s0.val * 2 + 0, by have := s0.isLt; omega⟩, (sigCellOf_meta d s0 0).symm⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.offsetDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, ⟨s0.val * 2 + 1, by have := s0.isLt; omega⟩, (sigCellOf_meta d s0 1).symm⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.dataDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.fwdDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr

private theorem classify_access_nonSig {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m)
    (hns : q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
           q.region ≠ ("fwd_signal" : RegionName)) :
    PlainAccessKind p g i q := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStep_seg_eq] at hseg
      split_ifs at hseg with h14 h32 h56
      · dsimp only at h14
        let l := k' / 61; have hkEq : l * 61 + 14 = k' := by omega
        refine .buildMeta l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨d, rfl⟩⟩ | ⟨_, _, ⟨d, rfl | rfl⟩⟩
        · exact Or.inl ⟨d, rfl⟩
        · exact Or.inr (Or.inl ⟨d, rfl⟩)
        · exact Or.inr (Or.inr ⟨d, rfl⟩)
      · dsimp only at h32
        let l := k' / 61; have hkEq : l * 61 + 32 = k' := by omega
        refine .computeOut l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨s0, rfl | rfl⟩⟩ | ⟨_, _, ⟨s0, rfl | rfl⟩⟩
        · exact Or.inl ⟨s0, rfl⟩
        · exact Or.inr (Or.inl ⟨s0, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨s0, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨s0, rfl⟩))
      · dsimp only at h56
        let l := k' / 61; have hkEq : l * 61 + 56 = k' := by omega
        refine .localCopy0 l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩⟩ | ⟨_, _, ⟨sn, kk, hkk, rfl⟩⟩
        · exact Or.inl ⟨sn, rfl⟩
        · exact Or.inr (Or.inl ⟨sn, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨sn, kk, hkk, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨sn, kk, hkk, rfl⟩))
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaRepStep metaFlagStep at hacc; generalize metaStepKind ⟨k' % 61, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩
    all_goals (try unfold sigCellOf at hns; split_ifs at hns) <;>
      simp [metaSigCell, relaySigCell, fwdSigCell] at hns
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg with h2 h3 h7 h8 h24
      · dsimp only at h2; let l := k' / 27; have hkEq : l * 27 + 2 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 0) 2 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h3; let l := k' / 27; have hkEq : l * 27 + 3 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 1) 3 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h7; let l := k' / 27; have hkEq : l * 27 + 7 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 0) 7 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h8; let l := k' / 27; have hkEq : l * 27 + 8 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 1) 8 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h24; let l := k' / 27; have hkEq : l * 27 + 24 = k' := by omega
        refine .localCopy1 l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩⟩ | ⟨_, _, ⟨sn, kk, hkk, rfl⟩⟩
        · exact Or.inl ⟨sn, rfl⟩
        · exact Or.inr (Or.inl ⟨sn, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨sn, kk, hkk, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨sn, kk, hkk, rfl⟩))
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc; generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩; simp [metaSigCell, relaySigCell, fwdSigCell] at hns
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .splitDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .splitDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigCell] at hns
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .offsetDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .offsetDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigCell] at hns
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inl rfl)
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inl rfl)

private theorem addr_region_ne {q₁ q₂ : Addr} (h : q₁ = q₂) (hne : q₁.region ≠ q₂.region) : False :=
  hne (congrArg Addr.region h)

private theorem ordered_plain_write_access {K reach p w init g s} (hfits : p.FitsRelay)
    (inv : FwdInv K reach p w init g s)
    {i j : Nat} {x y : Occurrence} {q : Addr} {k₁ k₂ : AccessKind} {m₁ m₂ : Mode}
    (hne : i ≠ j) (hi : s.history[i]? = some x) (hj : s.history[j]? = some y)
    (hacc1 : x.access q k₁ m₁) (hacc2 : y.access q k₂ m₂)
    (hwr1 : PlainWriteKind p g i q) :
    HB (multiForwardingLaunch K reach p w) s.history q i j ∨
    HB (multiForwardingLaunch K reach p w) s.history q j i := by
  have hb_mseg : ∀ {r a b}, a < b → b < g.mSeg r →
      HB (multiForwardingLaunch K reach p w) s.history q (g.mSegIdx r a) (g.mSegIdx r b) := by
    intro r a b hab hb
    have hlt := mEmitIdx_lt_mSegIdx inv hab hb
    have h1 := mSegIdx_lt_mEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.mBounds r).2.1; omega)
    obtain ⟨_, _, _, ha, _⟩ := inv.mSegAt r a (by omega)
    obtain ⟨_, _, _, hb', _⟩ := inv.mSegAt r b hb
    exact hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hb_pseg : ∀ {r a b}, a < b → b < g.pSeg r →
      HB (multiForwardingLaunch K reach p w) s.history q (g.pSegIdx r a) (g.pSegIdx r b) := by
    intro r a b hab hb
    have hlt := pEmitIdx_lt_pSegIdx inv hab hb
    have h1 := pSegIdx_lt_pEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.pBounds r).2.1; omega)
    obtain ⟨_, _, _, ha, _⟩ := inv.pSegAt r a (by omega)
    obtain ⟨_, _, _, hb', _⟩ := inv.pSegAt r b hb
    exact hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hgm0 : ∀ l', gridMetaStep (3 * l' + (0 : Fin 3).val) = l' * 61 + 14 := fun l' => by
    unfold gridMetaStep; simp
  have hgm1 : ∀ l', gridMetaStep (3 * l' + (1 : Fin 3).val) = l' * 61 + 44 := fun l' => by
    unfold gridMetaStep; simp [show (3 * l' + 1) / 3 = l' by omega, show (3 * l' + 1) % 3 = 1 by omega]
  have hgp2 : ∀ l', gridPushStep (3 * l' + (2 : Fin 3).val) = l' * 27 + 25 := fun l' => by
    unfold gridPushStep; simp [show (3 * l' + 2) / 3 = l' by omega, show (3 * l' + 2) % 3 = 2 by omega]
  have hb_buildMeta_readPush : ∀ (l l' : Nat) (r : Fin 4) (stOff : Nat),
      2 ≤ stOff → stOff ≤ 8 → l * 61 + 14 < g.mSeg r → l' * 27 + stOff < g.pSeg r →
      HB (multiForwardingLaunch K reach p w) s.history q (g.mSegIdx r (l * 61 + 14)) (g.pSegIdx r (l' * 27 + stOff)) ∨
      HB (multiForwardingLaunch K reach p w) s.history q (g.pSegIdx r (l' * 27 + stOff)) (g.mSegIdx r (l * 61 + 14)) := by
    intro l l' r stOff hst1 hst2 hm14 hp'
    by_cases hle : l ≤ l'
    · have hw1 : l' * 27 + 1 < g.pEmit r := by have := (inv.pBounds r).2.1; omega
      have hgr1 := hb_gridBar_m2p inv q r l' 0 hw1
      rw [hgm0 l'] at hgr1
      have hpo1 := hb_po_meta_seg_emit inv q (show l * 61 + 14 ≤ l' * 61 + 14 by omega) (inv.ordGr1P l' r hw1).1
      have hpo2 := hb_po_push_emit_seg inv q (show l' * 27 + 1 < l' * 27 + stOff by omega) hp'
      exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr1 hpo2))
    · have hw58 : l' * 61 + 58 < g.mEmit r := by have := (inv.mBounds r).2.1; omega
      have hgr3 := hb_gridBar_p2m inv q r l' 2 hw58
      rw [hgp2 l'] at hgr3
      have hpo1 := hb_po_push_seg_emit inv q (show l' * 27 + stOff ≤ l' * 27 + 25 by omega) (inv.ordGr3M l' r hw58).1
      have hpo2 := hb_po_meta_emit_seg inv q (show l' * 61 + 58 < l * 61 + 14 by omega) hm14
      exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
  cases hwr1 with
  | buildMeta l r d hm14 hiEq hq =>
    subst hiEq
    rcases hq with rfl | rfl
    · cases classify_access_nonSig inv hj hacc2 (by simp [perNodeOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by omega) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by omega) hm14)
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm14 hp'
      | offsetDeliv l' s0 d' hd' heq hq' =>
        subst heq
        rcases hq' with h | h
        · have hs : s0 = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hs
          have hdd : d' = d := Fin.ext (by have := congrArg Addr.offset h; simp [perNodeOffCell] at this; exact this.symm); subst hdd
          by_cases hle : l ≤ l'
          · obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.offset l' s0 d') hd'
            simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq] at hti
            have hpo := hb_po_meta_seg_emit inv (perNodeOffCell s0 d') (show l * 61 + 14 ≤ l' * 61 + 17 + 2 * d'.val by omega) hti
            have hdel := hb_init_deliv inv (perNodeOffCell s0 d') hd'
            simp only [Ghost.tagInitIdx, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte] at hdel
            exact Or.inl (Relation.TransGen.trans hpo hdel)
          · have h60 : l' * 61 + 60 < g.mEmit s0 := by have := (inv.mBounds s0).2.1; omega
            have hbar := (hb_peBar_completion_offset inv l' s0 d' h60).2
            have hpo := hb_po_meta_emit_seg inv (perNodeOffCell s0 d') (show l' * 61 + 60 < l * 61 + 14 by omega) hm14
            exact Or.inr (Relation.TransGen.trans hbar hpo)
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, recvOffsetsCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, inSplitsCell, recvSplitsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
    · cases classify_access_nonSig inv hj hacc2 (by simp [inOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · exact False.elim (addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by omega) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by omega) hm14)
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm14 hp'
        · exact False.elim (addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, inSplitsCell, recvSplitsCell])
      | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, perNodeOffCell, recvOffsetsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | computeOut l d s0 hm32 hiEq hq =>
    subst hiEq
    have hns : q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
        q.region ≠ ("fwd_signal" : RegionName) := by
      rcases hq with rfl | rfl <;> simp [outSplitsCell, outOffCell]
    cases classify_access_nonSig inv hj hacc2 hns with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, recvSplitsCell, recvOffsetsCell]))
      subst hd
      rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
      · exact Or.inl (hb_mseg (by omega) hm')
      · exact absurd rfl hne
      · exact Or.inr (hb_mseg (by omega) hm32)
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
      subst hd
      by_cases hle : l ≤ l'
      · exact Or.inl (hb_mseg (by omega) hm')
      · exact Or.inr (hb_mseg (by omega) hm32)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
      subst hd
      by_cases hle : l ≤ l'
      · have hw13 : l' * 27 + 13 < g.pEmit d' := by have := (inv.pBounds d').2.1; omega
        have hgr2 := hb_gridBar_m2p inv q d' l' 1 hw13
        rw [hgm1 l'] at hgr2
        have hpo1 := hb_po_meta_seg_emit inv q (show l * 61 + 32 ≤ l' * 61 + 44 by omega) (inv.ordGr2P l' d' hw13).1
        have hpo2 := hb_po_push_emit_seg inv q (show l' * 27 + 13 < l' * 27 + 24 by omega) hp'
        exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr2 hpo2))
      · have hw58 : l' * 61 + 58 < g.mEmit d' := by have := (inv.mBounds d').2.1; omega
        have hgr3 := hb_gridBar_p2m inv q d' l' 2 hw58
        rw [hgp2 l'] at hgr3
        have hpo1 := hb_po_push_seg_emit inv q (show l' * 27 + 24 ≤ l' * 27 + 25 by omega) (inv.ordGr3M l' d' hw58).1
        have hpo2 := hb_po_meta_emit_seg inv q (show l' * 61 + 58 < l * 61 + 32 by omega) hm32
        exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, perNodeOffCell, inOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy0 l d s0 kk hlr hkk hm56 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_mseg (by omega) hm')
        · exact absurd rfl hne
        · exact Or.inr (hb_mseg (by omega) hm56)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy1 l d s0 kk hlr hkk hp24 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_pseg (by omega) hp')
        · exact absurd rfl hne
        · exact Or.inr (hb_pseg (by omega) hp24)
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | splitDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_access_nonSig inv hj hacc2 (by simp [recvSplitsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h
        have hwLt : l * 61 + 24 + 2 * s0.val + 0 < g.mEmit d := by have := (inv.mBounds d).2.1; have := s0.isLt; omega
        have h1 := (hb_metaSig_meta inv l d s0 0 (recvSplitsCell l d s0) rfl hwLt).2
        have hpo := hb_po_meta_emit_seg inv (recvSplitsCell l d s0) (show l * 61 + 24 + 2 * s0.val + 0 < l * 61 + 32 by have := s0.isLt; omega) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, recvOffsetsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, outOffCell]))
    | splitDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, inSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | offsetDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_access_nonSig inv hj hacc2 (by simp [recvOffsetsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, recvSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h
        have hwLt : l * 61 + 24 + 2 * s0.val + 1 < g.mEmit d := by have := (inv.mBounds d).2.1; have := s0.isLt; omega
        have h1 := (hb_metaSig_meta inv l d s0 1 (recvOffsetsCell l d s0) rfl hwLt).2
        have hpo := hb_po_meta_emit_seg inv (recvOffsetsCell l d s0) (show l * 61 + 24 + 2 * s0.val + 1 < l * 61 + 32 by have := s0.isLt; omega) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, outOffCell]))
    | offsetDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, perNodeOffCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, recvSplitsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | dataDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.relayDataCell, relayCell]) with
    | dataDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h
        obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.fwd l s0 d) hd'
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * 61 + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d)) := by
          have := (nodeOf s0).isLt
          rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] at hti <;> omega
        have h1 := (hb_quiet_hop1 inv l s0 d hkk hwLt).2
        have hpo := hb_po_meta_emits inv (p.relayDataCell l s0 d kk)
          (show l * 61 + 32 + (nodeOf s0).val < l * 61 + (if localRankOf d = 0 then 34 else 38) + (nodeOf s0).val by
            rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] <;> omega) hti
        have h2 := hb_init_deliv inv (p.relayDataCell l s0 d kk) hd'
        simp only [Ghost.tagInitIdx, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte] at h2
        exact Or.inl (Relation.TransGen.trans h1 (Relation.TransGen.trans hpo h2))
      · exact False.elim (addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, perNodeOffCell, recvOffsetsCell])
  | fwdDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.recvDataCell, recvCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, hsEq, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; subst hsEq
        have hwLt : l * 61 + 46 + (localRankOf (rankOf sn 0)).val < g.mEmit d := by have := (inv.mBounds d).2.1; simp; omega
        have h1 := (hb_quiet_hop2_meta inv l (rankOf sn 0) d hkk hwLt).2
        have hpo := hb_po_meta_emit_seg inv (p.recvDataCell l (rankOf sn 0) d kk) (show l * 61 + 46 + (localRankOf (rankOf sn 0)).val < l * 61 + 56 by simp) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, hsEq, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; subst hsEq
        have hwLt : l * 27 + 14 + (localRankOf (rankOf sn 1)).val < g.pEmit d := by have := (inv.pBounds d).2.1; simp; omega
        have h1 := (hb_quiet_hop2_push inv l (rankOf sn 1) d hkk hwLt).2
        have hpo := hb_po_push_emit_seg inv (p.recvDataCell l (rankOf sn 1) d kk) (show l * 27 + 14 + (localRankOf (rankOf sn 1)).val < l * 27 + 24 by simp) hp'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])

/-- **Zero-`CountingEdge`, Zero-`intraBar` Data-Race Freedom** for `multiForwardingLaunch K reach`
at EVERY `reach : ShmemReach` (including headline `reach = .ownRank`). -/
theorem multiForwarding_drf (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (multiForwardingLaunch K reach p w) init := by
  intro sched final run hrace
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  obtain ⟨i, j, x, y, q, k₁, k₂, m₁, m₂, hij, hi, hj, hacc1, hacc2, hwr, hna, hnhb⟩ := hrace
  have hne : i ≠ j := Nat.ne_of_lt hij
  have hord : HB (multiForwardingLaunch K reach p w) final.history q i j ∨
      HB (multiForwardingLaunch K reach p w) final.history q j i := by
    rcases hwr with hwr1 | hwr2
    · rcases classify_plain_write inv hi hacc1 hwr1 with hpw | ⟨r, idx, rfl⟩
      · exact ordered_plain_write_access hfits inv hne hi hj hacc1 hacc2 hpw
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_sig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_sig inv hj r idx hacc2
        exact hna trivial
    · rcases classify_plain_write inv hj hacc2 hwr2 with hpw | ⟨r, idx, rfl⟩
      · exact (ordered_plain_write_access hfits inv hne.symm hj hi hacc2 hacc1 hpw).symm
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_sig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_sig inv hj r idx hacc2
        exact hna trivial
  rcases hord with h1 | h2
  · exact hnhb h1
  · exact Nat.lt_asymm hij h2.lt

theorem forwarding_drf (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (forwardingLaunch reach p w) init :=
  multiForwarding_drf 1 reach p w hfits hinit

/-! ## 9. Fault freedom (`¬ Fault`, `Safe`), drainability, and liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private theorem fireGroup_pending_balance {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs vs} (fg : FireGroup l a m xs final vs) (t : Transfer) :
    (m.trace.countP (fun x => decide (x.2 = .initiate t)) =
      m.trace.countP (fun x => decide (x.2 = .complete t)) +
      m.pending.countP (fun o => decide (o.transfer = t))) →
    (final.trace.countP (fun x => decide (x.2 = .initiate t)) =
      final.trace.countP (fun x => decide (x.2 = .complete t)) +
      final.pending.countP (fun o => decide (o.transfer = t))) := by
  induction fg with
  | nil => exact id
  | @cons s0 x mem pending v xs final vs _ _ _ fire _ ih =>
    intro hbal
    apply ih
    have htr : ({ mem := mem, history := s0.history ++ [Occurrence.issued a x], pending := pending } : Machine).trace =
        s0.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, List.countP_append, List.countP_append]
    cases fire with
    | initiate act t' _ =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      by_cases hEq : t' = t
      · subst hEq; simp only [Event.initiate.injEq, decide_true, ↓reduceIte]; omega
      · simp only [Event.initiate.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
    | load | store | update | fence | wait | bump | discardAdd =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      exact hbal

private theorem trace_pending_balance {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) (t : Transfer) :
    s.trace.countP (fun x => decide (x.2 = .initiate t)) =
      s.trace.countP (fun x => decide (x.2 = .complete t)) +
      s.pending.countP (fun o => decide (o.transfer = t)) := by
  have hgen : ∀ {s0 s1 : Config P} {cs : Schedule}, Run l s0 cs s1 →
      (s0.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s0.trace.countP (fun x => decide (x.2 = .complete t)) +
        s0.pending.countP (fun o => decide (o.transfer = t))) →
      (s1.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s1.trace.countP (fun x => decide (x.2 = .complete t)) +
        s1.pending.countP (fun o => decide (o.transfer = t))) := by
    intro s0 s1 cs r
    induction r with
    | nil => exact id
    | @cons s0 s1 s2 c cs st _ ih =>
      intro hbal
      apply ih
      cases st with
      | @segment a pc seg mem _ _ _ _ _ =>
        have htr : ({ s0 with
            mem := mem
            history := s0.history ++ [Occurrence.segment a (seg.reads s0.mem) (seg.writes s0.mem)]
            pc := Function.update s0.pc a (((l.program a).next pc s0.mem).cursor) } : Config P).trace = s0.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        simpa [htr] using hbal
      | fire _ _ fg =>
        exact fireGroup_pending_balance fg t hbal
      | @deliver pre post o b old hout _ _ _ _ _ _ =>
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil,
          reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hbal ⊢
        rw [hout, List.countP_append, List.countP_cons] at hbal
        by_cases hEq : o.transfer = t
        · subst hEq; simp only [decide_true, ↓reduceIte] at hbal ⊢; omega
        · simp only [Event.complete.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hbal ⊢; omega
  exact hgen run (by simp [Launch.initial, Machine.trace])

private theorem inFlight_implies_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {q : Addr} (hif : InFlight s.trace q) :
    ∃ o ∈ s.pending, q ∈ o.transfer.dst := by
  obtain ⟨t, hpos, hq⟩ := hif
  have hbal := trace_pending_balance run t
  have hcnt : 0 < s.pending.countP (fun o => decide (o.transfer = t)) := by
    unfold Transfer.pending at hpos
    have h1 : s.trace.countP (fun x => x.2 = .initiate t) =
        s.trace.countP (fun x => decide (x.2 = .initiate t)) := rfl
    have h2 : s.trace.countP (fun x => x.2 = .complete t) =
        s.trace.countP (fun x => decide (x.2 = .complete t)) := rfl
    omega
  obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hcnt
  rw [decide_eq_true_eq] at heq
  exact ⟨o, ho, heq ▸ hq⟩

private theorem pending_dst_classify {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {o : Outstanding} (ho : o ∈ s.pending) {q : Addr} (hq : q ∈ o.transfer.dst) :
    (∃ l s0 d, g.deliv (.split l s0 d) = false ∧ q = recvSplitsCell l d s0) ∨
    (∃ l s0 d, g.deliv (.offset l s0 d) = false ∧ q = recvOffsetsCell l d s0) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.data l s0 d) = false ∧ q = p.relayDataCell l s0 d kk) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.fwd l s0 d) = false ∧ q = p.recvDataCell l s0 d kk) := by
  obtain ⟨tag, _, _, hd, _, htr, _, _⟩ := inv.pendingAll o ho
  rw [htr] at hq
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut] at hq; subst hq; exact Or.inl ⟨l, s0, d, hd, rfl⟩
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut] at hq; subst hq; exact Or.inr (Or.inl ⟨l, s0, d, hd, rfl⟩)
  | data l s0 d =>
    simp [TxTag.transfer, dataPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inl ⟨l, s0, d, kk, hkk, hd, rfl⟩))
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inr ⟨l, s0, d, kk, hkk, hd, rfl⟩))

private theorem tag_complete_accessible (p : Params) (tag : TxTag) :
    (Event.complete (tag.transfer p)).AccessibleBy isSymm tag.owner := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvSplitsCell, inSplitsCell, metaSigCell, isSymm]
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvOffsetsCell, perNodeOffCell, metaSigCell, isSymm]
  | data l s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, isSymm]
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell, isSymm]

private theorem tag_complete_live {P : Type} (p : Params) (s : Config P) (tag : TxTag) :
    ∀ k q m, (k, q, m) ∈ (Event.complete (tag.transfer p)).accesses → q.space.live s.Running := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvSplitsCell, inSplitsCell, metaSigCell]
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvOffsetsCell, perNodeOffCell, metaSigCell]
  | data l s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]

private theorem sigZeroCnt_pos_of_ge12 {em : Nat} (h12 : 12 ≤ em) (idx : Fin 12) :
    0 < sigZeroCnt em idx := by
  unfold sigZeroCnt
  have hlt := idx.isLt
  split_ifs <;> omega

private theorem sigCell_count_some {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) (hpos : 0 < sigZeroCnt (g.mEmit r) idx) :
    ∃ old, s.count? (multiForwardingLaunch K reach p w).initialCount (.word (sigCellOf r idx)) = some old := by
  have hne0 : sigZeroCnt (g.mEmit r) idx ≠ 0 := by omega
  refine ⟨if sigWriteCnt g r idx = sigZeroCnt (g.mEmit r) idx then 1 else 0, ?_⟩
  simp [Machine.count?, inv.memSig r idx, hne0]

private theorem tag_completion_counter {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (tag : TxTag) (hti : g.tagInit tag = true) :
    ∃ b, (tag.transfer p).completion = some b ∧
      (∃ old, s.count? (multiForwardingLaunch K reach p w).initialCount b.counter = some old) ∧
      (∀ q, b.counter = .word q → q ∉ (tag.transfer p).dst) := by
  cases tag with
  | split l s0 d =>
    simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq] at hti
    have hd12 : l * 61 + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by have := s0.isLt; omega⟩
    obtain ⟨old, hold⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
    have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
    rw [hsc] at hold
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [TxTag.transfer, splitPut, metaSigCell, recvSplitsCell]⟩
  | offset l s0 d =>
    simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq] at hti
    have hd12 : l * 61 + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by have := s0.isLt; omega⟩
    obtain ⟨old, hold⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
    have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
    rw [hsc] at hold
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [TxTag.transfer, offsetPut, metaSigCell, recvOffsetsCell]⟩
  | data l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩
  | fwd l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩

private theorem metaSeg_at (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((multiForwardingLaunch K reach p w).program (metaCta r)).segment k =
      if k < K * 61 then
        if k % 61 = 14 then buildMetaSeg r
        else if k % 61 = 32 then computeOutMetaSeg (k / 61) r
        else if k % 61 = 56 then localCopySeg (k / 61) p r 0
        else idleSeg (metaCta r)
      else idleSeg (metaCta r) := by
  change (match (planOf K FwdFlags.repaired p (metaCta r))[k]? with | some st => st.seg | none => idleSeg (metaCta r)) = _
  simp only [planOf, agentRole_metaCta, ↓reduceIte, metaPlan_getElem?]
  by_cases hlt : k < K * 61
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using metaRepStep_seg_eq p r (k / 61) ⟨k % 61, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem pushSeg_at (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((multiForwardingLaunch K reach p w).program (pushCta r)).segment k =
      if k < K * 27 then
        if k % 27 = 2 then readMetaForPushSeg r (rankOf 0 0)
        else if k % 27 = 3 then readMetaForPushSeg r (rankOf 0 1)
        else if k % 27 = 7 then readMetaForPushSeg r (rankOf 1 0)
        else if k % 27 = 8 then readMetaForPushSeg r (rankOf 1 1)
        else if k % 27 = 24 then localCopySeg (k / 27) p r 1
        else idleSeg (pushCta r)
      else idleSeg (pushCta r) := by
  change (match (planOf K FwdFlags.repaired p (pushCta r))[k]? with | some st => st.seg | none => idleSeg (pushCta r)) = _
  simp only [planOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?]
  by_cases hlt : k < K * 27
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using pushRepStep_seg_eq p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem ready_agent_can_step {K reach p w init g s sched}
    (hfits : p.FitsRelay)
    (run : Run (multiForwardingLaunch K reach p w) ((multiForwardingLaunch K reach p w).initial init) sched s)
    (inv : FwdInv K reach p w init g s) {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step (multiForwardingLaunch K reach p w) s (.agent a) next := by
  have hnotIF_reg : ∀ q : Addr,
      q.region ≠ "recv_splits" → q.region ≠ "recv_offsets" →
      q.region ≠ "transfer_buffer" → q.region ≠ "fwd_buffer" → ¬ InFlight s.trace q := by
    intro q h1 h2 h3 h4 hif
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with
      ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩
    · exact h1 (by simp [recvSplitsCell])
    · exact h2 (by simp [recvOffsetsCell])
    · exact h3 (by simp [Params.relayDataCell, relayCell])
    · exact h4 (by simp [Params.recvDataCell, recvCell])
  cases hr : agentRole a with
  | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := pushSeg_at K reach p w r (g.pEmit r)
        by_cases hlt : g.pEmit r < K * 27
        · rw [if_pos hlt] at hsegEq
          by_cases c2 : g.pEmit r % 27 = 2
          · rw [if_pos c2] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c3 : g.pEmit r % 27 = 3
          · rw [if_neg c2, if_pos c3] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c7 : g.pEmit r % 27 = 7
          · rw [if_neg c2, if_neg c3, if_pos c7] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c8 : g.pEmit r % 27 = 8
          · rw [if_neg c2, if_neg c3, if_neg c7, if_pos c8] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c24 : g.pEmit r % 27 = 24
          · rw [if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_pos c24] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
                obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.pEmit r / 27
                have hfw : l * 27 + 14 + (1 : Fin 2).val < g.pEmit r := by omega
                have hsig := (inv.ordPushFwdWait l r 1 hfw).1
                have hqdel : g.deliv (.fwd l (rankOf sn 1) r) = true := by
                  rcases fin2_cases (localRankOf r) with hlr | hlr
                  · have h36 : l * 61 + 36 < g.mEmit (rankOf (nodeOf r) 1) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet0 l (rankOf (nodeOf r) 1) sn h36).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 0 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                  · have h40 : l * 61 + 40 < g.mEmit (rankOf (nodeOf r) 1) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet1 l (rankOf (nodeOf r) 1) sn h40).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 1 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_neg c24] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := metaSeg_at K reach p w r (g.mEmit r)
        by_cases hlt : g.mEmit r < K * 61
        · rw [if_pos hlt] at hsegEq
          by_cases c14 : g.mEmit r % 61 = 14
          · rw [if_pos c14] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨_, rfl⟩ | ⟨_, rfl | rfl⟩
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell])⟩
          by_cases c32 : g.mEmit r % 61 = 32
          · rw [if_neg c14, if_pos c32] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h
                have hdel := (inv.ordMetaWait (g.mEmit r / 61) r s0 0 (by have := s0.isLt; omega)).1
                simp only [metaTag, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact addr_region_ne h (by simp [recvSplitsCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [recvSplitsCell, Params.relayDataCell, relayCell])
              · exact addr_region_ne h (by simp [recvSplitsCell, Params.recvDataCell, recvCell])
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · exact addr_region_ne h (by simp [recvOffsetsCell, recvSplitsCell])
              · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h
                have hdel := (inv.ordMetaWait (g.mEmit r / 61) r s0 1 (by have := s0.isLt; omega)).1
                simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact addr_region_ne h (by simp [recvOffsetsCell, Params.relayDataCell, relayCell])
              · exact addr_region_ne h (by simp [recvOffsetsCell, Params.recvDataCell, recvCell])
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          by_cases c56 : g.mEmit r % 61 = 56
          · rw [if_neg c14, if_neg c32, if_pos c56] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
                obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.mEmit r / 61
                have hfw : l * 61 + 46 + (0 : Fin 2).val < g.mEmit r := by omega
                have hsig := (inv.ordFwdWait l r 0 hfw).1
                have hqdel : g.deliv (.fwd l (rankOf sn 0) r) = true := by
                  rcases fin2_cases (localRankOf r) with hlr | hlr
                  · have h36 : l * 61 + 36 < g.mEmit (rankOf (nodeOf r) 0) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet0 l (rankOf (nodeOf r) 0) sn h36).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 0 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                  · have h40 : l * 61 + 40 < g.mEmit (rankOf (nodeOf r) 0) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet1 l (rankOf (nodeOf r) 0) sn h40).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 1 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c14, if_neg c32, if_neg c56] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc

private theorem waiting_agent_step_or_blocked {K reach p w init g s sched}
    (run : Run (multiForwardingLaunch K reach p w) ((multiForwardingLaunch K reach p w).initial init) sched s)
    (inv : FwdInv K reach p w init g s) {a : Agent} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : s.pc a = some (.waiting h tl k)) :
    (∃ next, step (multiForwardingLaunch K reach p w) s (.agent a) next) ∨
      ((∀ x ∈ h :: tl, x.actor.within a) ∧ BlockedGroup (multiForwardingLaunch K reach p w) a s.toMachine (h :: tl)) := by
  have hnotIF_sig : ∀ r idx, ¬ InFlight s.trace (sigCellOf r idx) := fun r idx hif => by
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with
      ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
    · exact addr_ne_sig h.symm (by simp [recvSplitsCell])
    · exact addr_ne_sig h.symm (by simp [recvOffsetsCell])
    · exact addr_ne_sig h.symm (by simp [Params.relayDataCell, relayCell])
    · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
  have hinfo : h.actor = a ∧ tl = [] ∧ h.data = .noValue ∧
      h.event.AccessibleBy isSymm a ∧
      (∀ ak q m, (ak, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ actual, s.count? (multiForwardingLaunch K reach p w).initialCount c = some actual) ∧
      (∀ b, h.event = .bump b → b.op = .add → ∃ old, s.count? (multiForwardingLaunch K reach p w).initialCount b.counter = some old) ∧
      (∀ tr, h.event = .initiate tr → tr.src.length = tr.dst.length) ∧
      (∀ ak q m, h.event ≠ .access ak q m) ∧
      (∀ tr, h.event ≠ .complete tr) := by
    cases hr : agentRole a with
    | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
          unfold pushRepStep pushFlagStep
          cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
            rw [hk] at hval <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte]
          all_goals
            refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], ?_, ?_, ?_, ?_, ?_, by simp [mkStep], by simp [mkStep]⟩
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he; subst he; simp [dataPut]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · rename_i tn; intro b he _; simp [mkStep] at he; subst he
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by
              simp only [PushStepKind.stepVal] at hval
              rcases fin2_cases tn with rfl | rfl <;> simp at hval <;> omega
            have hm14 : l * 61 + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            have hrl12 : l * 61 + 12 < g.mEmit (relayOf r tn) := (inv.ordPeOpen l r (relayOf r tn) (by omega)).1
            let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv (relayOf r tn) idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf (relayOf r tn) idx12 = relaySigCell (relayOf r tn) (nodeOf r) := sigCellOf_relay _ _
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · rename_i srcLr; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by simp [PushStepKind.stepVal] at hval; have := srcLr.isLt; omega
            have hm14 : l * 61 + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by simp [PushStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt; omega
            have hm14 : l * 61 + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
        · rw [atPC] at hpc; cases hpc
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          have hval := metaStepKind_stepVal ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
          unfold metaRepStep metaFlagStep
          cases hk : metaStepKind ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩ <;>
            rw [hk] at hval <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte]
          case metaPut d kk =>
            split_ifs
            all_goals
              refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], fun _ _ _ hacc => by simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc,
                fun _ _ _ hacc => by simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc,
                by simp [mkStep], by simp [mkStep],
                fun tr he => by simp [mkStep] at he; subst he; simp [splitPut, offsetPut],
                by simp [mkStep], by simp [mkStep]⟩
          all_goals
            refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], ?_, ?_, ?_, ?_, ?_, by simp [mkStep], by simp [mkStep]⟩
          -- c8Zero
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; unfold sigCellOf; split_ifs <;> simp [AccessibleAt, Accessible, metaSigCell, relaySigCell, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he hadd; simp [mkStep] at he; subst he; simp at hadd
          · intro tr he; simp [mkStep] at he
          -- peOpenBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- peOpenWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- buildMetaGr1Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr1Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- metaWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
            have h12 : 12 ≤ g.mEmit r := by simp [MetaStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- computeOutRelayWait0
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨8, by decide⟩
            have h12 : 12 ≤ g.mEmit r := by simp [MetaStepKind.stepVal] at hval; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- relayWait1
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨9, by decide⟩
            have h12 : 12 ≤ g.mEmit r := by simp [MetaStepKind.stepVal] at hval; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdPut
          · intro _ q _ hacc; simp [mkStep, Event.accesses, fwdPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, fwdPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he; subst he; simp [fwdPut]
          -- fwdQuiet
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdSig
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · rename_i dLr; intro b he _; simp [mkStep] at he; subst he
            let l := g.mEmit r / 61
            have h13 : l * 61 + 13 < g.mEmit r := by
              simp only [MetaStepKind.stepVal] at hval
              rcases fin2_cases dLr with rfl | rfl <;> simp at hval <;> omega
            let d := rankOf (nodeOf r) dLr
            have hd12 : l * 61 + 12 < g.mEmit d := (inv.ordPeOpen l r d h13).1
            let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro tr he; simp [mkStep] at he
          -- intraBarBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, intraBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, intraBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- intraBarWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, intraBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, intraBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- gr2Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr2Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · rename_i srcLr; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
            have h12 : 12 ≤ g.mEmit r := by simp [MetaStepKind.stepVal] at hval; have := srcLr.isLt; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- c14MetaWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
            have h12 : 12 ≤ g.mEmit r := by simp [MetaStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- localCopy0C7Quiet
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- gr3Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr3Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- peCloseBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- peCloseWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
        · rw [atPC] at hpc; cases hpc
  obtain ⟨hact, rfl, hdata, hacc, hfree, hwaitCnt, hbumpCnt, hinitLen, hnoAcc, hnoComp⟩ := hinfo
  have hown : ∀ x ∈ [h], x.actor.within a := by
    intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a
  by_cases hpf : PendingFence s.toMachine h
  · right
    exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _, ⟨hact ▸ hacc, hfree, Or.inl hpf⟩⟩
  · cases hev : h.event with
    | access ak q m => exact absurd hev (hnoAcc ak q m)
    | complete tr => exact absurd hev (hnoComp tr)
    | fence m =>
      left
      have hfire : Fire (multiForwardingLaunch K reach p w) s.toMachine h s.mem s.pending none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .fence act m
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | wait c cmp n m =>
      obtain ⟨actual, hread⟩ := hwaitCnt c cmp n m hev
      by_cases hena : cmp.holds actual n
      · left
        obtain ⟨_, hfire⟩ : ∃ v, Fire (multiForwardingLaunch K reach p w) s.toMachine h s.mem s.pending v := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact ⟨_, .wait act c cmp n m actual hread hena⟩
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · right
        exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _,
          ⟨hact ▸ hacc, hfree, Or.inr ⟨c, cmp, n, m, actual, hdata, hev, hread, hena⟩⟩⟩
    | bump b =>
      left
      by_cases hadd : b.op = .add
      · obtain ⟨old, hold⟩ := hbumpCnt b hev hadd
        have hfire : Fire (multiForwardingLaunch K reach p w) s.toMachine h
            (bumpMem (multiForwardingLaunch K reach p w).cells s.mem b old) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat old) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b old (fun _ => hold)
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · have hfire : Fire (multiForwardingLaunch K reach p w) s.toMachine h
            (bumpMem (multiForwardingLaunch K reach p w).cells s.mem b 0) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat 0) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b 0 (fun ha => absurd ha hadd)
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | initiate tr =>
      left
      have hlen := hinitLen tr hev
      have hfire : Fire (multiForwardingLaunch K reach p w) s.toMachine h s.mem
          (⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending) none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .initiate act tr hlen
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩

/-- Unconditional fault freedom (`¬ Fault`) on every reachable configuration of
`multiForwardingLaunch K reach`. -/
theorem multiForwarding_no_fault (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final →
      ¬ Fault (multiForwardingLaunch K reach p w) final := by
  intro sched final run hfault
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  rcases hfault with ⟨a, cursor, atPC, hnoStep, hnotBlk⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact hnoStep (ready_agent_can_step hfits run inv atPC)
    | waiting h t k =>
      rcases waiting_agent_step_or_blocked run inv atPC with hstep | hblk
      · exact hnoStep hstep
      · exact hnotBlk hblk
  · obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
    obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag hti
    rcases hpf with hacc | ⟨k, q, m, hacc, hdead⟩ | ⟨b', hb', _, hnone⟩ | ⟨b', q, hb', hcw, hmem⟩
    · exact hacc (hown ▸ htr ▸ tag_complete_accessible p tag)
    · exact hdead (tag_complete_live p final tag k q m (htr ▸ hacc))
    · rw [htr, hcomp] at hb'; cases hb'; rw [hcnt] at hnone; cases hnone
    · rw [htr, hcomp] at hb'; cases hb'; exact hdisj q hcw (htr ▸ hmem)

/-- Full safety (`Safe = SoundLaunch ∧ DRF ∧ ¬ Fault`) for `multiForwardingLaunch K reach`. -/
theorem multiForwarding_safe (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (multiForwardingLaunch K reach p w) init :=
  ⟨multiForwarding_sound K reach p w,
   multiForwarding_drf K reach p w hfits hinit,
   multiForwarding_no_fault K reach p w hfits hinit⟩

theorem forwarding_no_fault (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init) sched final →
      ¬ Fault (forwardingLaunch reach p w) final :=
  multiForwarding_no_fault 1 reach p w hfits hinit

theorem forwarding_safe (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (forwardingLaunch reach p w) init :=
  multiForwarding_safe 1 reach p w hfits hinit

/-! ### Pending drainability and 16-level DAG liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private theorem no_fencedBefore {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    {prior o : Outstanding} (hpr : prior ∈ s.pending) :
    ¬ FencedBefore s.toMachine prior o := by
  intro ⟨hnbi, _⟩
  obtain ⟨tag, _, _, _, _, htr, _, _⟩ := inv.pendingAll prior hpr
  rw [htr] at hnbi
  cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut] at hnbi

private theorem pending_complete_free {K reach p w init g s} (hfits : p.FitsRelay)
    (inv : FwdInv K reach p w init g s)
    {o other : Outstanding} (ho : o ∈ s.pending) (hoth : other ∈ s.pending) (hne : o.start ≠ other.start) :
    ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → q ∉ other.transfer.dst := by
  intro k q m hacc hq
  obtain ⟨tag, _, hti, hd, _, htr, hst, _⟩ := inv.pendingAll o ho
  obtain ⟨tag', _, hti', hd', _, htr', hst', _⟩ := inv.pendingAll other hoth
  have hneTag : tag ≠ tag' := fun h => hne (by rw [hst, hst', h])
  rw [htr] at hacc; rw [htr'] at hq
  cases tag with
  | split l s0 d0 =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 =>
        simp [TxTag.transfer, splitPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj hq; exact hneTag rfl)
              | exact addr_region_ne hq (by simp [inSplitsCell, metaSigCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [recvSplitsCell, inSplitsCell, metaSigCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvSplitsCell, inSplitsCell, metaSigCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell, inSplitsCell, metaSigCell])
  | offset l s0 d0 =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [recvOffsetsCell, perNodeOffCell, metaSigCell, recvSplitsCell])
      | offset l1 s1 d1 =>
        simp [TxTag.transfer, offsetPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj hq; exact hneTag rfl)
              | exact addr_region_ne hq (by simp [perNodeOffCell, metaSigCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvOffsetsCell, perNodeOffCell, metaSigCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell, perNodeOffCell, metaSigCell])
  | data l s0 d0 =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvOffsetsCell])
      | data l1 s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.sendDataCell, inputCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.sendDataCell, inputCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell])
  | fwd l s0 d0 =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
      | fwd l1 s1 d1 =>
        simp [TxTag.transfer, fwdPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
        obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvOffsetsCell])
      | data l1 s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * 61 + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d0)) := by
          have := (nodeOf s0).isLt
          rcases fin2_cases (localRankOf d0) with hld | hld <;> simp [hld] at hti <;> omega
        have hsig := (inv.ordRelayWait l (relayOf s0 (nodeOf d0)) (nodeOf s0) hwLt).1
        simp only [relayOf, localRankOf_rankOf, rankOf_node_local, nodeOf_rankOf] at hsig
        have hdel : g.deliv (.data l s0 d0) = true := by
          rcases fin2_cases (nodeOf d0) with hnd | hnd
          · simp only [hnd, ↓reduceIte] at hsig
            exact (inv.ordPushQuiet0 l s0 d0 hnd (by omega)).1
          · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsig
            exact (inv.ordPushQuiet1 l s0 d0 hnd (by omega)).1
        rw [hdel] at hd'; cases hd'
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])

private def remRank (K : Nat) (g : Ghost) (r : Fin 4) : Nat :=
  (K * 61 + 1 - g.mSeg r) + (K * 61 - g.mEmit r) + (K * 27 + 1 - g.pSeg r) + (K * 27 - g.pEmit r)

private def remSteps (K : Nat) (g : Ghost) : Nat :=
  remRank K g 0 + remRank K g 1 + remRank K g 2 + remRank K g 3

private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by
  match r with
  | ⟨0, _⟩ => exact Or.inl rfl
  | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
  | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
  | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr rfl))

private theorem remSteps_zero_meta {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (h0 : remSteps K g = 0) (r : Fin 4) :
    g.mSeg r = K * 61 + 1 ∧ g.mEmit r = K * 61 := by
  have hb := inv.mBounds r
  have hr : remRank K g r = 0 := by
    unfold remSteps at h0
    rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
  unfold remRank at hr; omega

private theorem remSteps_zero_push {K reach p w init g s} (inv : FwdInv K reach p w init g s)
    (h0 : remSteps K g = 0) (r : Fin 4) :
    g.pSeg r = K * 27 + 1 ∧ g.pEmit r = K * 27 := by
  have hb := inv.pBounds r
  have hr : remRank K g r = 0 := by
    unfold remSteps at h0
    rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
  unfold remRank at hr; omega

private theorem ghost_meta_eq_of_pc_eq {K reach p w init g1 g2 s1 s2}
    (inv1 : FwdInv K reach p w init g1 s1) (inv2 : FwdInv K reach p w init g2 s2)
    (r : Fin 4) (hpc : s1.pc (metaCta r) = s2.pc (metaCta r)) :
    g1.mSeg r = g2.mSeg r ∧ g1.mEmit r = g2.mEmit r := by
  rcases inv1.pcMeta r with ⟨hse1, h1⟩ | ⟨_, hse1, h1⟩ | ⟨he1, hs1, h1⟩ <;>
    rcases inv2.pcMeta r with ⟨hse2, h2⟩ | ⟨_, hse2, h2⟩ | ⟨he2, hs2, h2⟩
  all_goals rw [h1, h2] at hpc
  · injection hpc with h1'; injection h1' with h2'; exact ⟨by omega, h2'⟩
  · cases hpc
  · cases hpc
  · cases hpc
  · injection hpc with h1'; injection h1' with _ _ hk; have h0 := congrFun hk []; omega
  · cases hpc
  · cases hpc
  · cases hpc
  · exact ⟨by omega, by omega⟩

private theorem ghost_push_eq_of_pc_eq {K reach p w init g1 g2 s1 s2}
    (inv1 : FwdInv K reach p w init g1 s1) (inv2 : FwdInv K reach p w init g2 s2)
    (r : Fin 4) (hpc : s1.pc (pushCta r) = s2.pc (pushCta r)) :
    g1.pSeg r = g2.pSeg r ∧ g1.pEmit r = g2.pEmit r := by
  rcases inv1.pcPush r with ⟨hse1, h1⟩ | ⟨_, hse1, h1⟩ | ⟨he1, hs1, h1⟩ <;>
    rcases inv2.pcPush r with ⟨hse2, h2⟩ | ⟨_, hse2, h2⟩ | ⟨he2, hs2, h2⟩
  all_goals rw [h1, h2] at hpc
  · injection hpc with h1'; injection h1' with h2'; exact ⟨by omega, h2'⟩
  · cases hpc
  · cases hpc
  · cases hpc
  · injection hpc with h1'; injection h1' with _ _ hk; have h0 := congrFun hk []; omega
  · cases hpc
  · cases hpc
  · cases hpc
  · exact ⟨by omega, by omega⟩

private theorem drainPending {K reach p w init} (hfits : p.FitsRelay) :
    ∀ (n : Nat) {g s}, FwdInv K reach p w init g s → s.pending.length = n →
      ∃ rest s' g', Run (multiForwardingLaunch K reach p w) s rest s' ∧ FwdInv K reach p w init g' s' ∧
        s'.pending = [] ∧ remSteps K g' = remSteps K g := by
  intro n
  induction n with
  | zero =>
    intro g s inv hlen
    exact ⟨[], s, g, .nil _, inv, List.eq_nil_of_length_eq_zero hlen, rfl⟩
  | succ m ih =>
    intro g s inv hlen
    cases hp : s.pending with
    | nil => simp [hp] at hlen
    | cons o rest =>
      have ho : o ∈ s.pending := by rw [hp]; simp
      obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
      obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag hti
      have hstep : step (multiForwardingLaunch K reach p w) s (.delivery o.start) _ :=
        step.deliver (l := multiForwardingLaunch K reach p w) (pre := []) (post := rest) (o := o) (b := b) (old := old)
          (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt)
          (fun prior hpr => no_fencedBefore inv (by rw [hp]; exact List.mem_cons_of_mem _ hpr))
          (htr ▸ hdisj) (hown ▸ htr ▸ tag_complete_accessible p tag)
          (fun k q m hacc other hoth => by
            have hne : o.start ≠ other.start := by
              obtain ⟨pre', post', heq⟩ := List.append_of_mem hoth
              exact inv.pendingNodup [] o pre' other post' (by rw [hp]; simpa using congrArg (o :: ·) heq)
            exact pending_complete_free hfits inv ho (by rw [hp]; exact List.mem_cons_of_mem _ hoth) hne k q m hacc)
      obtain ⟨g1, inv1⟩ := fwdInv_step_deliver hfits inv (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt) rfl
      have hlen1 : rest.length = m := by simp [hp] at hlen; exact hlen
      have hpcM : ∀ r : Fin 4, g1.mSeg r = g.mSeg r ∧ g1.mEmit r = g.mEmit r :=
        fun r => ghost_meta_eq_of_pc_eq inv1 inv r rfl
      have hpcP : ∀ r : Fin 4, g1.pSeg r = g.pSeg r ∧ g1.pEmit r = g.pEmit r :=
        fun r => ghost_push_eq_of_pc_eq inv1 inv r rfl
      have hrem1 : remSteps K g1 = remSteps K g := by
        simp only [remSteps, remRank, (hpcM 0).1, (hpcM 0).2, (hpcM 1).1, (hpcM 1).2,
          (hpcM 2).1, (hpcM 2).2, (hpcM 3).1, (hpcM 3).2,
          (hpcP 0).1, (hpcP 0).2, (hpcP 1).1, (hpcP 1).2,
          (hpcP 2).1, (hpcP 2).2, (hpcP 3).1, (hpcP 3).2]
      obtain ⟨tail, s', g', rtail, inv', hnil', hrem'⟩ := ih inv1 (by simpa using hlen1)
      exact ⟨.delivery o.start :: tail, s', g', .cons hstep rtail, inv', hnil', hrem'.trans hrem1⟩

private def metaInLaunchPhase (s : Nat) : Nat :=
  if s < 12 then 0
  else if s = 12 then 1
  else if s = 13 then 2
  else if s = 14 then 3
  else if s = 15 then 4
  else if s < 24 then 5
  else if s < 42 then 6
  else if s = 42 then 7
  else if s = 43 then 8
  else if s = 44 then 9
  else if s = 45 then 10
  else if s < 57 then 11
  else if s = 57 then 12
  else if s = 58 then 13
  else if s = 59 then 14
  else 15

private def pushInLaunchPhase (s : Nat) : Nat :=
  if s = 0 then 3
  else if s = 1 then 4
  else if s < 12 then 5
  else if s = 12 then 9
  else if s = 13 then 10
  else if s < 25 then 11
  else if s = 25 then 12
  else 13

private theorem metaInLaunchPhase_lt16 (s : Nat) : metaInLaunchPhase s < 16 := by
  unfold metaInLaunchPhase
  by_cases h0 : s < 12; · rw [if_pos h0]; omega
  rw [if_neg h0]; by_cases h1 : s = 12; · rw [if_pos h1]; omega
  rw [if_neg h1]; by_cases h2 : s = 13; · rw [if_pos h2]; omega
  rw [if_neg h2]; by_cases h3 : s = 14; · rw [if_pos h3]; omega
  rw [if_neg h3]; by_cases h4 : s = 15; · rw [if_pos h4]; omega
  rw [if_neg h4]; by_cases h5 : s < 24; · rw [if_pos h5]; omega
  rw [if_neg h5]; by_cases h6 : s < 42; · rw [if_pos h6]; omega
  rw [if_neg h6]; by_cases h7 : s = 42; · rw [if_pos h7]; omega
  rw [if_neg h7]; by_cases h8 : s = 43; · rw [if_pos h8]; omega
  rw [if_neg h8]; by_cases h9 : s = 44; · rw [if_pos h9]; omega
  rw [if_neg h9]; by_cases h10 : s = 45; · rw [if_pos h10]; omega
  rw [if_neg h10]; by_cases h11 : s < 57; · rw [if_pos h11]; omega
  rw [if_neg h11]; by_cases h12 : s = 57; · rw [if_pos h12]; omega
  rw [if_neg h12]; by_cases h13 : s = 58; · rw [if_pos h13]; omega
  rw [if_neg h13]; by_cases h14 : s = 59; · rw [if_pos h14]; omega
  rw [if_neg h14]; omega

private theorem pushInLaunchPhase_lt16 (s : Nat) : pushInLaunchPhase s < 16 := by
  unfold pushInLaunchPhase
  by_cases h0 : s = 0; · rw [if_pos h0]; omega
  rw [if_neg h0]; by_cases h1 : s = 1; · rw [if_pos h1]; omega
  rw [if_neg h1]; by_cases h2 : s < 12; · rw [if_pos h2]; omega
  rw [if_neg h2]; by_cases h3 : s = 12; · rw [if_pos h3]; omega
  rw [if_neg h3]; by_cases h4 : s = 13; · rw [if_pos h4]; omega
  rw [if_neg h4]; by_cases h5 : s < 25; · rw [if_pos h5]; omega
  rw [if_neg h5]; by_cases h6 : s = 25; · rw [if_pos h6]; omega
  rw [if_neg h6]; omega

private theorem metaInLaunchPhase_eq6 {s : Nat} (h1 : 24 ≤ s) (h2 : s < 42) :
    metaInLaunchPhase s = 6 := by
  unfold metaInLaunchPhase
  simp only [show ¬(s < 12) by omega, show s ≠ 12 by omega, show s ≠ 13 by omega,
    show s ≠ 14 by omega, show s ≠ 15 by omega, show ¬(s < 24) by omega, h2, ↓reduceIte]

private theorem metaInLaunchPhase_eq11 {s : Nat} (h1 : 46 ≤ s) (h2 : s < 57) :
    metaInLaunchPhase s = 11 := by
  unfold metaInLaunchPhase
  simp only [show ¬(s < 12) by omega, show s ≠ 12 by omega, show s ≠ 13 by omega,
    show s ≠ 14 by omega, show s ≠ 15 by omega, show ¬(s < 24) by omega,
    show ¬(s < 42) by omega, show s ≠ 42 by omega, show s ≠ 43 by omega,
    show s ≠ 44 by omega, show s ≠ 45 by omega, h2, ↓reduceIte]

private theorem pushInLaunchPhase_eq11 {s : Nat} (h1 : 14 ≤ s) (h2 : s < 25) :
    pushInLaunchPhase s = 11 := by
  unfold pushInLaunchPhase
  simp only [show s ≠ 0 by omega, show s ≠ 1 by omega, show ¬(s < 12) by omega,
    show s ≠ 12 by omega, show s ≠ 13 by omega, h2, ↓reduceIte]

private theorem metaInLaunchPhase_ge_elim {s ph th : Nat}
    (hs : ph ≤ metaInLaunchPhase s)
    (h : (ph ≤ 0 → th ≤ s) ∧ (s = 12 → ph ≤ 1 → th ≤ 12) ∧ (s = 13 → ph ≤ 2 → th ≤ 13) ∧
      (s = 14 → ph ≤ 3 → th ≤ 14) ∧ (s = 15 → ph ≤ 4 → th ≤ 15) ∧
      (16 ≤ s → s < 24 → ph ≤ 5 → th ≤ s) ∧ (24 ≤ s → s < 42 → ph ≤ 6 → th ≤ s) ∧
      (s = 42 → ph ≤ 7 → th ≤ 42) ∧ (s = 43 → ph ≤ 8 → th ≤ 43) ∧
      (s = 44 → ph ≤ 9 → th ≤ 44) ∧ (s = 45 → ph ≤ 10 → th ≤ 45) ∧
      (46 ≤ s → s < 57 → ph ≤ 11 → th ≤ s) ∧ (s = 57 → ph ≤ 12 → th ≤ 57) ∧
      (s = 58 → ph ≤ 13 → th ≤ 58) ∧ (s = 59 → ph ≤ 14 → th ≤ 59) ∧ (60 ≤ s → th ≤ s)) :
    th ≤ s := by
  unfold metaInLaunchPhase at hs
  by_cases h0 : s < 12; · rw [if_pos h0] at hs; exact h.1 hs
  rw [if_neg h0] at hs
  by_cases h1 : s = 12; · rw [if_pos h1] at hs; subst h1; exact h.2.1 rfl hs
  rw [if_neg h1] at hs
  by_cases h2 : s = 13; · rw [if_pos h2] at hs; subst h2; exact h.2.2.1 rfl hs
  rw [if_neg h2] at hs
  by_cases h3 : s = 14; · rw [if_pos h3] at hs; subst h3; exact h.2.2.2.1 rfl hs
  rw [if_neg h3] at hs
  by_cases h4 : s = 15; · rw [if_pos h4] at hs; subst h4; exact h.2.2.2.2.1 rfl hs
  rw [if_neg h4] at hs
  by_cases h5 : s < 24; · rw [if_pos h5] at hs; exact h.2.2.2.2.2.1 (by omega) h5 hs
  rw [if_neg h5] at hs
  by_cases h6 : s < 42; · rw [if_pos h6] at hs; exact h.2.2.2.2.2.2.1 (by omega) h6 hs
  rw [if_neg h6] at hs
  by_cases h7 : s = 42; · rw [if_pos h7] at hs; subst h7; exact h.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h7] at hs
  by_cases h8 : s = 43; · rw [if_pos h8] at hs; subst h8; exact h.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h8] at hs
  by_cases h9 : s = 44; · rw [if_pos h9] at hs; subst h9; exact h.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h9] at hs
  by_cases h10 : s = 45; · rw [if_pos h10] at hs; subst h10; exact h.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h10] at hs
  by_cases h11 : s < 57; · rw [if_pos h11] at hs; exact h.2.2.2.2.2.2.2.2.2.2.2.1 (by omega) h11 hs
  rw [if_neg h11] at hs
  by_cases h12 : s = 57; · rw [if_pos h12] at hs; subst h12; exact h.2.2.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h12] at hs
  by_cases h13 : s = 58; · rw [if_pos h13] at hs; subst h13; exact h.2.2.2.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h13] at hs
  by_cases h14 : s = 59; · rw [if_pos h14] at hs; subst h14; exact h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h14] at hs
  exact h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 (by omega)

private theorem pushInLaunchPhase_ge_elim {s ph th : Nat}
    (hs : ph ≤ pushInLaunchPhase s)
    (h : (s = 0 → ph ≤ 3 → th ≤ 0) ∧ (s = 1 → ph ≤ 4 → th ≤ 1) ∧
      (2 ≤ s → s < 12 → ph ≤ 5 → th ≤ s) ∧ (s = 12 → ph ≤ 9 → th ≤ 12) ∧
      (s = 13 → ph ≤ 10 → th ≤ 13) ∧ (14 ≤ s → s < 25 → ph ≤ 11 → th ≤ s) ∧
      (s = 25 → ph ≤ 12 → th ≤ 25) ∧ (26 ≤ s → th ≤ s)) :
    th ≤ s := by
  unfold pushInLaunchPhase at hs
  by_cases h0 : s = 0; · rw [if_pos h0] at hs; subst h0; exact h.1 rfl hs
  rw [if_neg h0] at hs
  by_cases h1 : s = 1; · rw [if_pos h1] at hs; subst h1; exact h.2.1 rfl hs
  rw [if_neg h1] at hs
  by_cases h2 : s < 12; · rw [if_pos h2] at hs; exact h.2.2.1 (by omega) h2 hs
  rw [if_neg h2] at hs
  by_cases h3 : s = 12; · rw [if_pos h3] at hs; subst h3; exact h.2.2.2.1 rfl hs
  rw [if_neg h3] at hs
  by_cases h4 : s = 13; · rw [if_pos h4] at hs; subst h4; exact h.2.2.2.2.1 rfl hs
  rw [if_neg h4] at hs
  by_cases h5 : s < 25; · rw [if_pos h5] at hs; exact h.2.2.2.2.2.1 (by omega) h5 hs
  rw [if_neg h5] at hs
  by_cases h6 : s = 25; · rw [if_pos h6] at hs; subst h6; exact h.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h6] at hs
  exact h.2.2.2.2.2.2.2 (by omega)

private def metaPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 61 then K * 16 else (k / 61) * 16 + metaInLaunchPhase (k % 61)

private def pushPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 27 then K * 16 else (k / 27) * 16 + pushInLaunchPhase (k % 27)

private theorem metaPhaseRank_lt (K k : Nat) (hk : k < K * 61) : metaPhaseRank K k < K * 16 := by
  unfold metaPhaseRank; rw [if_neg (by omega)]
  have h1 := metaInLaunchPhase_lt16 (k % 61); omega

private theorem pushPhaseRank_lt (K k : Nat) (hk : k < K * 27) : pushPhaseRank K k < K * 16 := by
  unfold pushPhaseRank; rw [if_neg (by omega)]
  have h1 := pushInLaunchPhase_lt16 (k % 27); omega

private theorem metaPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 16 + ph ≤ metaPhaseRank K k) (hph : ph < 16) (hth : th < 61)
    (hstep : ∀ s < 61, ph ≤ metaInLaunchPhase s → th ≤ s) :
    l * 61 + th ≤ k := by
  unfold metaPhaseRank at hle
  by_cases hge : k ≥ K * 61
  · rw [if_pos hge] at hle; omega
  · rw [if_neg hge] at hle
    have hlt16 := metaInLaunchPhase_lt16 (k % 61)
    have hdm := Nat.div_add_mod k 61
    by_cases hdiv : k / 61 = l
    · have hphle : ph ≤ metaInLaunchPhase (k % 61) := by omega
      have := hstep (k % 61) (Nat.mod_lt _ (by decide)) hphle; omega
    · omega

private theorem pushPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 16 + ph ≤ pushPhaseRank K k) (hph : ph < 16) (hth : th < 27)
    (hstep : ∀ s < 27, ph ≤ pushInLaunchPhase s → th ≤ s) :
    l * 27 + th ≤ k := by
  unfold pushPhaseRank at hle
  by_cases hge : k ≥ K * 27
  · rw [if_pos hge] at hle; omega
  · rw [if_neg hge] at hle
    have hlt16 := pushInLaunchPhase_lt16 (k % 27)
    have hdm := Nat.div_add_mod k 27
    by_cases hdiv : k / 27 = l
    · have hphle : ph ≤ pushInLaunchPhase (k % 27) := by omega
      have := hstep (k % 27) (Nat.mod_lt _ (by decide)) hphle; omega
    · omega

private theorem remSteps_after_step_lt {K reach p w init g s g' s' a}
    (inv : FwdInv K reach p w init g s) (inv' : FwdInv K reach p w init g' s')
    (hstep : step (multiForwardingLaunch K reach p w) s (.agent a) s') :
    remSteps K g' < remSteps K g := by
  have hpcOther : ∀ a', a' ≠ a → s'.pc a' = s.pc a' := fun a' hne => by
    cases hstep with
    | segment _ _ _ _ _ => simp [Function.update_of_ne hne]
    | fire _ _ _ => simp [Function.update_of_ne hne]
  have hstepAdv : ∀ r : Fin 4,
      (a = metaCta r → remRank K g' r < remRank K g r) ∧
      (a = pushCta r → remRank K g' r < remRank K g r) ∧
      (a ≠ metaCta r ∧ a ≠ pushCta r → remRank K g' r = remRank K g r) := by
    intro r
    refine ⟨fun ha => ?_, fun ha => ?_, fun ⟨h1, h2⟩ => ?_⟩
    · subst ha
      have hpEq := ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm (metaCta_ne_pushCta r r)))
      have hb := inv.mBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          have hupd : Function.update s.pc (metaCta r)
              (((multiForwardingLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor (metaCta r) =
              (((multiForwardingLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor :=
            Function.update_self _ _ _
          by_cases hlt : g.mEmit r < K * 61
          · have hnext : (((multiForwardingLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor =
                some (.waiting (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.mEmit r + 1)) := by
              change (match (planOf K FwdFlags.repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = _
              simp only [planOf, agentRole_metaCta, ↓reduceIte, metaPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []
              unfold remRank; rw [hpEq.1, hpEq.2]; omega
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : (((multiForwardingLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor = none := by
              change (match (planOf K FwdFlags.repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = none
              simp only [planOf, agentRole_metaCta, ↓reduceIte, metaPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold remRank; rw [hpEq.1, hpEq.2]; omega
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with _ _ hk; subst hk
          have hupd : Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) (metaCta r) =
              some (.ready (g.mEmit r + 1)) := Function.update_self _ _ _
          rcases inv'.pcMeta r with ⟨hse', hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨_, _, hpc'⟩
          · dsimp only at hpc'; rw [hupd] at hpc'; injection hpc' with h2'; injection h2' with h3'
            unfold remRank; rw [hpEq.1, hpEq.2]; omega
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · subst ha
      have hmEq := ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (metaCta_ne_pushCta r r))
      have hb := inv.pBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          have hupd : Function.update s.pc (pushCta r)
              (((multiForwardingLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor (pushCta r) =
              (((multiForwardingLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor :=
            Function.update_self _ _ _
          by_cases hlt : g.pEmit r < K * 27
          · have hnext : (((multiForwardingLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor =
                some (.waiting (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1)) := by
              change (match (planOf K FwdFlags.repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = _
              simp only [planOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []
              unfold remRank; rw [hmEq.1, hmEq.2]; omega
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : (((multiForwardingLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor = none := by
              change (match (planOf K FwdFlags.repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = none
              simp only [planOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold remRank; rw [hmEq.1, hmEq.2]; omega
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with _ _ hk; subst hk
          have hupd : Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) (pushCta r) =
              some (.ready (g.pEmit r + 1)) := Function.update_self _ _ _
          rcases inv'.pcPush r with ⟨hse', hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨_, _, hpc'⟩
          · dsimp only at hpc'; rw [hupd] at hpc'; injection hpc' with h2'; injection h2' with h3'
            unfold remRank; rw [hmEq.1, hmEq.2]; omega
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · have hmEq := ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (Ne.symm h1))
      have hpEq := ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm h2))
      unfold remRank; rw [hmEq.1, hmEq.2, hpEq.1, hpEq.2]
  cases hr : agentRole a with
  | none =>
    have hnone := inv.pcNone a hr
    cases hstep with
    | segment atPC _ _ _ _ => rw [hnone] at atPC; cases atPC
    | fire atPC _ _ => rw [hnone] at atPC; cases atPC
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).2.1 rfl
      have hne : ∀ r', r' ≠ r → remRank K g' r' = remRank K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨Ne.symm (metaCta_ne_pushCta r' r), fun h => hne (pushCta_inj h).symm⟩
      rcases fin4_cases r with rfl | rfl | rfl | rfl <;> unfold remSteps <;>
        (try rw [hne 0 (by decide)]) <;> (try rw [hne 1 (by decide)]) <;>
        (try rw [hne 2 (by decide)]) <;> (try rw [hne 3 (by decide)]) <;> omega
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).1 rfl
      have hne : ∀ r', r' ≠ r → remRank K g' r' = remRank K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨fun h => hne (metaCta_inj h).symm, metaCta_ne_pushCta r r'⟩
      rcases fin4_cases r with rfl | rfl | rfl | rfl <;> unfold remSteps <;>
        (try rw [hne 0 (by decide)]) <;> (try rw [hne 1 (by decide)]) <;>
        (try rw [hne 2 (by decide)]) <;> (try rw [hne 3 (by decide)]) <;> omega

private theorem pushDelivSum_ge {K : Nat} {g : Ghost} (r : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' < l, ∀ d : Fin 4, g.deliv (.data l' r d) = true)
    (hcur0 : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data l r d) = true) :
    4 * l + 2 ≤ pushDelivSum K g r := by
  have hprev_sum : ∀ k ≤ l,
      ((List.range k).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [hprev j (by omega) 0, hprev j (by omega) 1, hprev j (by omega) 2, hprev j (by omega) 3, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * l + 2 ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases heq : m = l
      · subst heq
        rw [hprev_sum m (Nat.le_refl _)]
        simp only [hcur0 0 (by decide), hcur0 1 (by decide), b2n, ↓reduceIte]; omega
      · have := ih (by omega); omega
  exact hmono K (by omega)

private theorem pushDelivSum_ge4 {K : Nat} {g : Ghost} (r : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' ≤ l, ∀ d : Fin 4, g.deliv (.data l' r d) = true) :
    4 * l + 4 ≤ pushDelivSum K g r := by
  have hprev_sum : ∀ k ≤ l + 1,
      ((List.range k).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [hprev j (by omega) 0, hprev j (by omega) 1, hprev j (by omega) 2, hprev j (by omega) 3, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * (l + 1) ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases heq : m = l
      · subst heq; rw [hprev_sum (m + 1) (Nat.le_refl _)]
      · rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
        have := ih (by omega); omega
  unfold pushDelivSum
  have := hmono K (by omega); omega

private theorem fwdDelivSum_ge2 {K : Nat} {g : Ghost} (rl : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' < l, ∀ sn dLr : Fin 2, g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true)
    (hcur0 : ∀ sn : Fin 2, g.deliv (.fwd l (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) 0)) = true) :
    4 * l + 2 ≤ fwdDelivSum K g rl := by
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  have hprev_sum : ∀ k ≤ l,
      ((List.range k).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [s0, s1, d0, d1, hprev j (by omega) 0 0, hprev j (by omega) 1 0,
            hprev j (by omega) 0 1, hprev j (by omega) 1 1, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * l + 2 ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases heq : m = l
      · subst heq
        rw [hprev_sum m (Nat.le_refl _)]
        simp only [s0, s1, d0, hcur0 0, hcur0 1, b2n, ↓reduceIte]; omega
      · have := ih (by omega); omega
  exact hmono K (by omega)

private theorem fwdDelivSum_ge4 {K : Nat} {g : Ghost} (rl : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' ≤ l, ∀ sn dLr : Fin 2, g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true) :
    4 * l + 4 ≤ fwdDelivSum K g rl := by
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  have hprev_sum : ∀ k ≤ l + 1,
      ((List.range k).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [s0, s1, d0, d1, hprev j (by omega) 0 0, hprev j (by omega) 1 0,
            hprev j (by omega) 0 1, hprev j (by omega) 1 1, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * (l + 1) ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases heq : m = l
      · subst heq; rw [hprev_sum (m + 1) (Nat.le_refl _)]
      · rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
        have := ih (by omega); omega
  unfold fwdDelivSum; dsimp only
  have := hmono K (by omega); omega

private theorem meta_wait_enabled_at_min {K reach p w init g s}
    (inv : FwdInv K reach p w init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = metaPhaseRank K (g.mEmit r)) (hMlt : M < K * 16)
    (hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? (multiForwardingLaunch K reach p w).initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDelivOfInit : ∀ tag : TxTag, tag.launch < K → g.tagInit tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.mEmit r < K * 61 := by
    by_contra hge; unfold metaPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
  let l := g.mEmit r / 61
  have hlK : l < K := by omega
  have hMr' : M = l * 16 + metaInLaunchPhase (g.mEmit r % 61) := by
    unfold metaPhaseRank at hMr; rw [if_neg (by omega)] at hMr; exact hMr
  have hval := metaStepKind_stepVal ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩
  unfold metaRepStep metaFlagStep at hev
  cases hk : metaStepKind ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hev <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hev
  case metaPut => split_ifs at hev <;> simp [mkStep] at hev
  all_goals simp [mkStep] at hev
  case peOpenWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.peBarCount := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 61 = 13 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM2 : M = l * 16 + 2 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 1 ≤ metaPeArr true (g.mEmit r') := fun r' => by
      have h13 : l * 61 + 13 ≤ g.mEmit r' := metaPhaseRank_ge_bound hlK (hM2 ▸ hMetaGe r') (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
      unfold metaPeArr; simp only [↓reduceIte]; have := Nat.div_add_mod (g.mEmit r') 61; split_ifs <;> omega
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, Ghost.peBarCount]; omega
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.gridBarCount r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 61 = 15 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM4 : M = l * 16 + 4 := by rw [hMr', hph]; rfl
    have hm15 : l * 61 + 15 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp1 : l * 27 + 1 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.gridBarCount, metaGridArr, pushGridArr]; split_ifs <;> omega
  case metaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 61 = 24 + 2 * src.val + kk.val := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM6 : M = l * 16 + 6 := by
      rw [hMr', hph, metaInLaunchPhase_eq6 (by omega) (by have := src.isLt; have := kk.isLt; omega)]
    have hsrc24 : l * 61 + 24 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM6 ▸ hMetaGe src) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hti : g.tagInit (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> omega
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; omega
        unfold sigWriteCnt; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by omega⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        have hk' : (⟨idx12.val % 2, by omega⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        rw [hs, hk']; exact hmdc
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case computeOutRelayWait0 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 61 = 32 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM6 : M = l * 16 + 6 := by rw [hMr', hph]; rfl
    have hp12 : l * 27 + 12 ≤ g.pEmit (rankOf 0 (localRankOf r)) := pushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe (rankOf 0 (localRankOf r))) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    let idx12 : Fin 12 := ⟨8, by decide⟩
    have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by unfold sigZeroCnt; dsimp only [idx12]; split_ifs <;> omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        unfold sigWriteCnt; rw [dif_neg (by decide), dif_pos (by decide)]
        dsimp only [idx12]; change l + 1 ≤ relayBumpCnt (g.pEmit (rankOf 0 (localRankOf r))) (nodeOf r); unfold relayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 0 (localRankOf r))) 27; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case relayWait1 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 61 = 33 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM6 : M = l * 16 + 6 := by rw [hMr', hph]; rfl
    have hp12 : l * 27 + 12 ≤ g.pEmit (rankOf 1 (localRankOf r)) := pushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe (rankOf 1 (localRankOf r))) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    let idx12 : Fin 12 := ⟨9, by decide⟩
    have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by unfold sigZeroCnt; dsimp only [idx12]; split_ifs <;> omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        unfold sigWriteCnt; rw [dif_neg (by decide), dif_pos (by decide)]
        dsimp only [idx12]; change l + 1 ≤ relayBumpCnt (g.pEmit (rankOf 1 (localRankOf r))) (nodeOf r); unfold relayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 1 (localRankOf r))) 27; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case fwdQuiet dLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.fwdDelivEq r]
    rcases fin2_cases dLr with rfl | rfl
    · have hph : g.mEmit r % 61 = 36 := by simpa [MetaStepKind.stepVal] using hval.symm
      have hge := fwdDelivSum_ge2 r l hlK
        (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> omega))
        (fun sn => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          have := sn.isLt; omega))
      simp only [Cmp.holds, ↓reduceIte]; omega
    · have hph : g.mEmit r % 61 = 40 := by simpa [MetaStepKind.stepVal] using hval.symm
      have hge := fwdDelivSum_ge4 r l hlK
        (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> omega))
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; omega
  case intraBarWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.intraBarCount (nodeOf r) := by rw [← inv.cntIntraBar (nodeOf r)]; simpa [Machine.count?, intraBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 61 = 43 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM8 : M = l * 16 + 8 := by rw [hMr', hph]; rfl
    have h0 : l * 61 + 43 ≤ g.mEmit (rankOf (nodeOf r) 0) := metaPhaseRank_ge_bound hlK (hM8 ▸ hMetaGe (rankOf (nodeOf r) 0)) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have h1 : l * 61 + 43 ≤ g.mEmit (rankOf (nodeOf r) 1) := metaPhaseRank_ge_bound hlK (hM8 ▸ hMetaGe (rankOf (nodeOf r) 1)) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.intraBarCount, metaIntraArr]; split_ifs <;> omega
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.gridBarCount r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 61 = 45 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM10 : M = l * 16 + 10 := by rw [hMr', hph]; rfl
    have hm45 : l * 61 + 45 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM10 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp13 : l * 27 + 13 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM10 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.gridBarCount, metaGridArr, pushGridArr]; split_ifs <;> omega
  case fwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 61 = 46 + srcLr.val := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, metaInLaunchPhase_eq11 (by omega) (by have := srcLr.isLt; omega)]
    let rl := rankOf (nodeOf r) srcLr
    have hrl46 : l * 61 + 46 ≤ g.mEmit rl := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe rl) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
    have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt; dsimp only [idx12]; have := srcLr.isLt; split_ifs <;> omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        unfold sigWriteCnt; rw [dif_neg (by dsimp only [idx12]; omega), dif_neg (by dsimp only [idx12]; omega)]
        have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only [idx12]; omega)
        rw [hlr]; unfold fwdBumpCnt; dsimp only [rl] at hrl46; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case c14MetaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 61 = 48 + 2 * src.val + kk.val := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, metaInLaunchPhase_eq11 (by omega) (by have := src.isLt; have := kk.isLt; omega)]
    have hsrc46 : l * 61 + 46 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe src) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hti : g.tagInit (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> omega
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; omega
        unfold sigWriteCnt; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by omega⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        have hk' : (⟨idx12.val % 2, by omega⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        rw [hs, hk']; exact hmdc
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case localCopy0C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.fwdDelivEq r]
    have hph : g.mEmit r % 61 = 56 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hge := fwdDelivSum_ge4 r l hlK
      (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> omega))
    simp only [Cmp.holds]; omega
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.gridBarCount r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 61 = 58 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM13 : M = l * 16 + 13 := by rw [hMr', hph]; rfl
    have hm58 : l * 61 + 58 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp26 : l * 27 + 26 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM13 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.gridBarCount, metaGridArr, pushGridArr]; split_ifs <;> omega
  case peCloseWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.peBarCount := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 61 = 60 := by simpa [MetaStepKind.stepVal] using hval.symm
    have hM15 : M = l * 16 + 15 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 2 ≤ metaPeArr true (g.mEmit r') := fun r' => by
      have h60 : l * 61 + 60 ≤ g.mEmit r' := metaPhaseRank_ge_bound hlK (hM15 ▸ hMetaGe r') (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
      unfold metaPeArr; simp only [↓reduceIte]; have := Nat.div_add_mod (g.mEmit r') 61; split_ifs <;> omega
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, Ghost.peBarCount, peCloseThresh, ↓reduceIte]; omega

private theorem push_wait_enabled_at_min {K reach p w init g s}
    (inv : FwdInv K reach p w init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = pushPhaseRank K (g.pEmit r)) (hMlt : M < K * 16)
    (hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? (multiForwardingLaunch K reach p w).initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDelivOfInit : ∀ tag : TxTag, tag.launch < K → g.tagInit tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.pEmit r < K * 27 := by
    by_contra hge; unfold pushPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
  let l := g.pEmit r / 27
  have hlK : l < K := by omega
  have hMr' : M = l * 16 + pushInLaunchPhase (g.pEmit r % 27) := by
    unfold pushPhaseRank at hMr; rw [if_neg (by omega)] at hMr; exact hMr
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  unfold pushRepStep pushFlagStep at hev
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hev <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hev <;>
    simp [mkStep] at hev
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.gridBarCount r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 1 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM4 : M = l * 16 + 4 := by rw [hMr', hph]; rfl
    have hm15 : l * 61 + 15 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp1 : l * 27 + 1 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.gridBarCount, metaGridArr, pushGridArr]; split_ifs <;> omega
  case hop1Quiet tn =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.pushDelivEq r]
    rcases fin2_cases tn with rfl | rfl
    · have hph : g.pEmit r % 27 = 5 := by simpa [PushStepKind.stepVal] using hval.symm
      have hge := pushDelivSum_ge r l hlK
        (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
        (fun d hnd => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, hnd, ↓reduceIte]
          have := (localRankOf d).isLt; omega))
      simp only [Cmp.holds, ↓reduceIte]; omega
    · have hph : g.pEmit r % 27 = 10 := by simpa [PushStepKind.stepVal] using hval.symm
      have hge := pushDelivSum_ge4 r l hlK
        (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; omega
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.gridBarCount r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 13 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM10 : M = l * 16 + 10 := by rw [hMr', hph]; rfl
    have hm45 : l * 61 + 45 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM10 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp13 : l * 27 + 13 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM10 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.gridBarCount, metaGridArr, pushGridArr]; split_ifs <;> omega
  case fwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 27 = 14 + srcLr.val := by simpa [PushStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, pushInLaunchPhase_eq11 (by omega) (by have := srcLr.isLt; omega)]
    let rl := rankOf (nodeOf r) srcLr
    have hrl46 : l * 61 + 46 ≤ g.mEmit rl := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe rl) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hm44 : l * 61 + 44 < g.mEmit r := (inv.ordGr2P l r (by have := srcLr.isLt; omega)).1
    have hm58 : g.mEmit r ≤ l * 61 + 58 := by
      by_contra hgt
      have hp25 := (inv.ordGr3M l r (by omega)).1
      have := srcLr.isLt; omega
    let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
    have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt; dsimp only [idx12]; have := srcLr.isLt; split_ifs <;> omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        unfold sigWriteCnt; rw [dif_neg (by dsimp only [idx12]; omega), dif_neg (by dsimp only [idx12]; omega)]
        have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only [idx12]; omega)
        rw [hlr]; unfold fwdBumpCnt; dsimp only [rl] at hrl46; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case c14MetaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 27 = 16 + 2 * src.val + kk.val := by simpa [PushStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, pushInLaunchPhase_eq11 (by omega) (by have := src.isLt; have := kk.isLt; omega)]
    have hsrc46 : l * 61 + 46 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe src) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hti : g.tagInit (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    have hm44 : l * 61 + 44 < g.mEmit r := (inv.ordGr2P l r (by have := src.isLt; have := kk.isLt; omega)).1
    have hm58 : g.mEmit r ≤ l * 61 + 58 := by
      by_contra hgt
      have hp25 := (inv.ordGr3M l r (by omega)).1
      have := src.isLt; have := kk.isLt; omega
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCnt (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> omega
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; omega
    have hw : sigWriteCnt g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; omega
        unfold sigWriteCnt; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by omega⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        have hk' : (⟨idx12.val % 2, by omega⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        rw [hs, hk']; exact hmdc
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case localCopy1C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.pushDelivEq r]
    have hph : g.pEmit r % 27 = 24 := by simpa [PushStepKind.stepVal] using hval.symm
    have hge := pushDelivSum_ge4 r l hlK
      (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq]
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
    simp only [Cmp.holds]; omega
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.gridBarCount r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 26 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM13 : M = l * 16 + 13 := by rw [hMr', hph]; rfl
    have hm58 : l * 61 + 58 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp26 : l * 27 + 26 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM13 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, Ghost.gridBarCount, metaGridArr, pushGridArr]; split_ifs <;> omega

private theorem step_when_no_pending {K reach p w init g s sched} (hfits : p.FitsRelay)
    (run : Run (multiForwardingLaunch K reach p w) ((multiForwardingLaunch K reach p w).initial init) sched s)
    (inv : FwdInv K reach p w init g s) (hnil : s.pending = []) (hrem : 0 < remSteps K g) :
    ∃ a next, step (multiForwardingLaunch K reach p w) s (.agent a) next := by
  have hreadyOr : (∃ a pc, s.pc a = some (.ready pc)) ∨
      (∀ r : Fin 4, s.pc (metaCta r) ≠ none → g.mEmit r < K * 61 ∧ g.mSeg r = g.mEmit r + 1 ∧
        s.pc (metaCta r) = some (.waiting (metaRepStep p r (g.mEmit r / 61) ⟨g.mEmit r % 61, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.mEmit r + 1))) ∧
      (∀ r : Fin 4, s.pc (pushCta r) ≠ none → g.pEmit r < K * 27 ∧ g.pSeg r = g.pEmit r + 1 ∧
        s.pc (pushCta r) = some (.waiting (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1))) := by
    by_cases hex : ∃ a pc, s.pc a = some (.ready pc)
    · exact Or.inl hex
    · right
      refine ⟨fun r hne => ?_, fun r hne => ?_⟩
      · rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · exact absurd ⟨metaCta r, g.mEmit r, hpc⟩ hex
        · exact ⟨hlt, hse, hpc⟩
        · exact absurd hpc hne
      · rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · exact absurd ⟨pushCta r, g.pEmit r, hpc⟩ hex
        · exact ⟨hlt, hse, hpc⟩
        · exact absurd hpc hne
  rcases hreadyOr with ⟨a, pc, atPC⟩ | ⟨hMwait, hPwait⟩
  · obtain ⟨next, hst⟩ := ready_agent_can_step hfits run inv atPC
    exact ⟨a, next, hst⟩
  have hNotAllDone : (∃ r : Fin 4, g.mEmit r < K * 61) ∨ (∃ r : Fin 4, g.pEmit r < K * 27) := by
    by_contra hall
    have hallM : ∀ r : Fin 4, K * 61 ≤ g.mEmit r := fun r => by by_contra h; exact hall (Or.inl ⟨r, by omega⟩)
    have hallP : ∀ r : Fin 4, K * 27 ≤ g.pEmit r := fun r => by by_contra h; exact hall (Or.inr ⟨r, by omega⟩)
    have hr0 : ∀ r : Fin 4, remRank K g r = 0 := fun r => by
      have hm := hallM r; have hp := hallP r
      have hmb := inv.mBounds r; have hpb := inv.pBounds r
      have hms : g.mSeg r = K * 61 + 1 := by
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (metaCta r) ≠ none := by rw [hpc]; simp
          have := (hMwait r hne).1; omega
        · omega
        · exact hse
      have hps : g.pSeg r = K * 27 + 1 := by
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (pushCta r) ≠ none := by rw [hpc]; simp
          have := (hPwait r hne).1; omega
        · omega
        · exact hse
      unfold remRank; omega
    have hrem0 : remSteps K g = 0 := by unfold remSteps; rw [hr0 0, hr0 1, hr0 2, hr0 3]
    omega
  let ranks : List Nat :=
    [metaPhaseRank K (g.mEmit 0), metaPhaseRank K (g.mEmit 1), metaPhaseRank K (g.mEmit 2), metaPhaseRank K (g.mEmit 3),
     pushPhaseRank K (g.pEmit 0), pushPhaseRank K (g.pEmit 1), pushPhaseRank K (g.pEmit 2), pushPhaseRank K (g.pEmit 3)]
  let M : Nat := ranks.foldl Nat.min (K * 16)
  have hMle : ∀ x ∈ ranks, M ≤ x := by
    have hfold : ∀ (l : List Nat) (acc : Nat), (l.foldl Nat.min acc ≤ acc) ∧ ∀ x ∈ l, l.foldl Nat.min acc ≤ x := by
      intro l
      induction l with
      | nil => intro acc; exact ⟨Nat.le_refl _, fun _ hx => by cases hx⟩
      | cons a as ih =>
        intro acc
        obtain ⟨h1, h2⟩ := ih (Nat.min acc a)
        refine ⟨Nat.le_trans h1 (Nat.min_le_left _ _), fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact Nat.le_trans h1 (Nat.min_le_right _ _)
        · exact h2 x hx'
    exact (hfold ranks (K * 16)).2
  have hMlt : M < K * 16 := by
    rcases hNotAllDone with ⟨r, hr⟩ | ⟨r, hr⟩
    · have hmem : metaPhaseRank K (g.mEmit r) ∈ ranks := by fin_cases r <;> simp [ranks]
      exact Nat.lt_of_le_of_lt (hMle _ hmem) (metaPhaseRank_lt K _ hr)
    · have hmem : pushPhaseRank K (g.pEmit r) ∈ ranks := by fin_cases r <;> simp [ranks]
      exact Nat.lt_of_le_of_lt (hMle _ hmem) (pushPhaseRank_lt K _ hr)
  have hMmem : M ∈ ranks := by
    have hfold : ∀ (l : List Nat) (acc : Nat), l.foldl Nat.min acc = acc ∨ l.foldl Nat.min acc ∈ l := by
      intro l
      induction l with
      | nil => intro acc; exact Or.inl rfl
      | cons a as ih =>
        intro acc
        simp only [List.foldl_cons]
        rcases ih (Nat.min acc a) with h | h
        · rw [h]
          rcases Nat.le_total acc a with hle | hle
          · left; exact Nat.min_eq_left hle
          · right; have hm : acc.min a = a := Nat.min_eq_right hle; rw [hm]; simp
        · exact Or.inr (List.mem_cons_of_mem _ h)
    rcases hfold ranks (K * 16) with h | h
    · omega
    · exact h
  have hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank K (g.mEmit r') := fun r' =>
    hMle _ (by fin_cases r' <;> simp [ranks])
  have hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r') := fun r' =>
    hMle _ (by fin_cases r' <;> simp [ranks])
  have hStepIfEnabled : ∀ (a : Agent) (ev : Emission) (kfn : List (Option MemCell) → Nat),
      s.pc a = some (.waiting ev [] kfn) →
      (∀ c cmp n m actual, ev.event = .wait c cmp n m →
        s.count? (multiForwardingLaunch K reach p w).initialCount c = some actual → cmp.holds actual n) →
      ∃ next, step (multiForwardingLaunch K reach p w) s (.agent a) next := by
    intro a ev kfn atPC hena
    rcases waiting_agent_step_or_blocked run inv atPC with hst | hblk
    · exact hst
    · exfalso
      obtain ⟨_, pre, head, post, m', vs, hcons, fg, _, _, hreason⟩ := hblk
      have hpre : pre = [] := by cases pre with | nil => rfl | cons _ _ => simp at hcons
      subst hpre; simp at hcons; rcases hcons with ⟨rfl, rfl⟩
      cases fg
      rcases hreason with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hnot⟩
      · rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
      · exact hnot (hena c cmp n m actual hev hread)
  have hAttain : (∃ r : Fin 4, M = metaPhaseRank K (g.mEmit r)) ∨ (∃ r : Fin 4, M = pushPhaseRank K (g.pEmit r)) := by
    simp only [ranks, List.mem_cons, List.not_mem_nil, or_false] at hMmem
    rcases hMmem with h | h | h | h | h | h | h | h
    · exact Or.inl ⟨0, h⟩
    · exact Or.inl ⟨1, h⟩
    · exact Or.inl ⟨2, h⟩
    · exact Or.inl ⟨3, h⟩
    · exact Or.inr ⟨0, h⟩
    · exact Or.inr ⟨1, h⟩
    · exact Or.inr ⟨2, h⟩
    · exact Or.inr ⟨3, h⟩
  rcases hAttain with ⟨r, hMr⟩ | ⟨r, hMr⟩
  · have hltK : g.mEmit r < K * 61 := by
      by_contra hge; unfold metaPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
    have hneNone : s.pc (metaCta r) ≠ none := by
      rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · omega
    obtain ⟨_, _, atPC⟩ := hMwait r hneNone
    exact ⟨metaCta r, hStepIfEnabled (metaCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => meta_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩
  · have hltK : g.pEmit r < K * 27 := by
      by_contra hge; unfold pushPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
    have hneNone : s.pc (pushCta r) ≠ none := by
      rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · omega
    obtain ⟨_, _, atPC⟩ := hPwait r hneNone
    exact ⟨pushCta r, hStepIfEnabled (pushCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => push_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Every reachable prefix of `multiForwardingLaunch K reach` can be extended to a complete run
(`CanCompleteFromEveryPrefix`, proving deadlock freedom from EVERY interleaving!). -/
theorem multiForwarding_can_complete_from_every_prefix (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (multiForwardingLaunch K reach p w) init := by
  have hstrong : ∀ (n : Nat) {sched : Schedule} {s : Config Nat} {g : Ghost},
      Run (multiForwardingLaunch K reach p w) ((multiForwardingLaunch K reach p w).initial init) sched s →
      FwdInv K reach p w init g s → remSteps K g ≤ n →
      ∃ rest final, Run (multiForwardingLaunch K reach p w) s rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro sched s g _ inv hle
      have h0 : remSteps K g = 0 := by omega
      obtain ⟨rest, s', g', rdrain, inv', hnil', hrem'⟩ := drainPending hfits s.pending.length inv rfl
      have h0' : remSteps K g' = 0 := by omega
      refine ⟨rest, s', rdrain, fun a => ?_, fun o ho => by rw [hnil'] at ho; cases ho⟩
      cases hr : agentRole a with
      | none => exact inv'.pcNone a hr
      | some pair =>
        rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        cases isMeta with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          have hdone := remSteps_zero_push inv' h0' r
          rcases inv'.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · omega
          · omega
          · exact hpc
        | true =>
          simp only [↓reduceIte] at ha; subst ha
          have hdone := remSteps_zero_meta inv' h0' r
          rcases inv'.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · omega
          · omega
          · exact hpc
    | succ m ih =>
      intro sched s g run inv hle
      obtain ⟨rest1, s1, g1, rdrain, inv1, hnil1, hrem1⟩ := drainPending hfits s.pending.length inv rfl
      have run1 : Run (multiForwardingLaunch K reach p w)
          ((multiForwardingLaunch K reach p w).initial init) (sched ++ rest1) s1 := run_append run rdrain
      by_cases h0 : remSteps K g1 = 0
      · refine ⟨rest1, s1, rdrain, fun a => ?_, fun o ho => by rw [hnil1] at ho; cases ho⟩
        cases hr : agentRole a with
        | none => exact inv1.pcNone a hr
        | some pair =>
          rcases pair with ⟨isMeta, r⟩
          have ha := agentRole_eq_some_iff.mp hr
          cases isMeta with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
            have hdone := remSteps_zero_push inv1 h0 r
            rcases inv1.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
            · omega
            · omega
            · exact hpc
          | true =>
            simp only [↓reduceIte] at ha; subst ha
            have hdone := remSteps_zero_meta inv1 h0 r
            rcases inv1.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
            · omega
            · omega
            · exact hpc
      · obtain ⟨a, s2, hstep⟩ := step_when_no_pending hfits run1 inv1 hnil1 (by omega)
        have run2 : Run (multiForwardingLaunch K reach p w)
            ((multiForwardingLaunch K reach p w).initial init) ((sched ++ rest1) ++ [.agent a]) s2 :=
          run_append run1 (.cons hstep (.nil _))
        obtain ⟨g2, inv2⟩ := fwdInv_run K reach p w hfits hinit run2
        have hlt := remSteps_after_step_lt inv1 inv2 hstep
        obtain ⟨rest2, final, rtail, hfinal⟩ := ih run2 inv2 (by omega)
        exact ⟨rest1 ++ .agent a :: rest2, final, run_append rdrain (.cons hstep rtail), hfinal⟩
  intro sched f run
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  exact hstrong (remSteps K g) run inv (Nat.le_refl _)

/-- Existential completion (`Completes`) for `multiForwardingLaunch K reach`. -/
theorem multiForwarding_completes (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (multiForwardingLaunch K reach p w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    multiForwarding_can_complete_from_every_prefix K reach p w hfits hinit [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, multiForwarding_drf K reach p w hfits hinit sched final run⟩

theorem forwarding_can_complete_from_every_prefix (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (forwardingLaunch reach p w) init :=
  multiForwarding_can_complete_from_every_prefix 1 reach p w hfits hinit

theorem forwarding_completes (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (forwardingLaunch reach p w) init :=
  multiForwarding_completes 1 reach p w hfits hinit

/-! ## 10. Full postcondition (`Postcondition`, signed S7 `AllToAllV`), `ImplementsAll`, and sequential 2-launch physical reuse -/

/-- Every completed run of `multiForwardingLaunch K reach` (`0 < K`) satisfies
`Postcondition K p init final`:
- P8 `CountsAgree l` and `OffsetsAgree l` for every launch `l < K`,
- Exact physical cell delivery in Hop-1 `transfer_buffer` and Hop-2 `fwd_buffer` for every `l < K`,
- Exact physical cell delivery in `output` (`final.mem.cell (outputDataCell s d k) = init.cell (sendDataCell s d k)`),
- Signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`,
- Every signal word finishes at `1` (dirty post-launch state ready for the next launch's C8 zeroing!),
- Exterior memory framing (`¬ WrittenCell K p q → final.mem.cell q = init.cell q`). -/
theorem multiForwarding_post (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition K p init final := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hMDone : ∀ r : Fin 4, g.mSeg r = K * 61 + 1 ∧ g.mEmit r = K * 61 := fun r => by
    rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · exact ⟨hs, he⟩
  have hPDone : ∀ r : Fin 4, g.pSeg r = K * 27 + 1 ∧ g.pEmit r = K * 27 := fun r => by
    rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · exact ⟨hs, he⟩
  have hAllDeliv : ∀ tag : TxTag, tag.launch < K → g.deliv tag = true := fun tag hlK => by
    have hti : g.tagInit tag = true := by
      cases tag with
      | split l s d =>
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq, (hMDone s).2]
        dsimp only [TxTag.launch] at hlK; have := d.isLt; omega
      | offset l s d =>
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq, (hMDone s).2]
        dsimp only [TxTag.launch] at hlK; have := d.isLt; omega
      | data l s d =>
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, (hPDone s).2]
        dsimp only [TxTag.launch] at hlK
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega
      | fwd l s d =>
        simp only [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, ↓reduceIte, decide_eq_true_eq, (hMDone _).2]
        dsimp only [TxTag.launch] at hlK
        rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] <;> have := (nodeOf s).isLt <;> omega
    have hne : g.deliv tag ≠ false := fun hd => by
      obtain ⟨o, ho, _, htr, _⟩ := inv.pendingOfTag tag hlK hti hd
      have hnone := hcomp.2 o ho
      obtain ⟨b, hb, _, _⟩ := tag_completion_counter inv tag hti
      rw [htr, hb] at hnone; simp at hnone
    exact Bool.eq_true_of_not_eq_false hne
  have hp8 : ∀ l < K, CountsAgree l p final.mem ∧ OffsetsAgree l p final.mem := fun l hl =>
    ⟨fun d s0 => ⟨inv.memRecvSplits l d s0 (hAllDeliv (.split l s0 d) hl),
                  inv.memOutSplits d s0 (by have := (hMDone d).1; omega)⟩,
     fun d s0 => ⟨inv.memRecvOffsets l d s0 (hAllDeliv (.offset l s0 d) hl),
                  inv.memOutOff d s0 (by have := (hMDone d).1; omega)⟩⟩
  have hstage : ∀ l < K, ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.relayDataCell l s d k) = init.cell (p.sendDataCell s d k) ∧
      final.mem.cell (p.recvDataCell l s d k) = init.cell (p.sendDataCell s d k) :=
    fun l hl s d k hk =>
      ⟨inv.memRelayData l s d k hk (hAllDeliv (.data l s d) hl),
       inv.memRecvData l s d k hk (hAllDeliv (.fwd l s d) hl)⟩
  have hphys : ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k) := by
    intro s d k hk
    apply inv.memOutputData s d k hk
    rcases fin2_cases (localRankOf s) with hlr | hlr
    · exact Or.inl ⟨hlr, by have := (hMDone d).1; omega⟩
    · exact Or.inr ⟨hlr, by have := (hPDone d).1; omega⟩
  have ha2a : AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) := by
    intro s d i hi j
    unfold outputTensor inputTensor Params.compactLayout
    dsimp only
    have hk : i * p.H + j.val < p.count s d * p.H := by
      have h1 : (i + 1) * p.H ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H (Nat.succ_le_of_lt hi)
      have hj := j.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    have hcell := hphys s d (i * p.H + j.val) hk
    have h1 : outputCell d ((p.recvOffset d s + i) * p.H + j.val) = p.outputDataCell s d (i * p.H + j.val) := by
      simp only [Params.outputDataCell, Nat.add_mul, Nat.add_assoc]
    have h2 : inputCell s ((p.sendOffset s d + i) * p.H + j.val) = p.sendDataCell s d (i * p.H + j.val) := by
      simp only [Params.sendDataCell, Nat.add_mul, Nat.add_assoc]
    rw [h1, h2, hcell]
  have hsigEnd : ∀ r : Fin 4, ∀ idx : Fin 12, final.mem.cell (sigCellOf r idx) = .of .nat 1 := by
    intro r idx
    have hz : sigZeroCnt (g.mEmit r) idx = K := by
      unfold sigZeroCnt; rw [(hMDone r).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 61)]
    have hw : sigWriteCnt g r idx = K := by
      have hlock := inv.sigLockstep r idx
      have hge : K ≤ sigWriteCnt g r idx := by
        unfold sigWriteCnt
        split_ifs with h8 h10
        · have hdel := hAllDeliv (metaTag (K - 1) ⟨idx.val / 2, by omega⟩ r ⟨idx.val % 2, by omega⟩)
            (by unfold metaTag; split_ifs <;> dsimp only [TxTag.launch] <;> omega)
          have hmdc := ((inv.metaDelivEq r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩).2 (K - 1) (by omega)).mp hdel
          omega
        · unfold relayBumpCnt; rw [(hPDone _).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 27)]
        · unfold fwdBumpCnt; rw [(hMDone _).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 61)]
      omega
    have hne0 : K ≠ 0 := by omega
    simp [inv.memSig r idx, hz, hw, hne0]
  exact ⟨hp8, hstage, hphys, ha2a, hsigEnd, inv.memFrame⟩

/-- Signed `ImplementsAll` against `Postcondition K p init` (`0 < K`), at EVERY `reach : ShmemReach`
(including headline `reach = .ownRank`), even from arbitrary dirty initial signal values! -/
theorem multiForwarding_implements_all (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (multiForwardingLaunch K reach p w) init (Postcondition K p init) :=
  ⟨multiForwarding_safe K reach p w hfits hinit,
   fun _ _ run hcomp => multiForwarding_post K hK reach p w hfits hinit run hcomp⟩

theorem forwarding_post (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition 1 p init final :=
  multiForwarding_post 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

theorem forwarding_implements_all (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (forwardingLaunch reach p w) init (Postcondition 1 p init) :=
  multiForwarding_implements_all 1 Nat.zero_lt_one reach p w hfits hinit

/-- **Sequential Two-Launch Physical In-Place Reuse (at `reach = .ownRank` and arbitrary `reach`):**
Starting from ANY `init₀` with `ValidInit p init₀` (even arbitrary dirty initial signal words!) and
completing launch 0 (`forwardingLaunch reach p w` → `f₀`, where ALL 48 signal words are dirty `= 1`
and ALL physical `stage = 0` buffers `recv_splits`, `recv_offsets`, `transfer_buffer`, `fwd_buffer`,
`output` hold launch-0 data), a SECOND launch of the EXACT SAME `forwardingLaunch reach p w` starting
from `f₀.mem` (reusing the EXACT SAME physical `stage = 0` buffers AND dirty signals in-place!):
1. satisfies `ValidInit p f₀.mem`,
2. has all 48 signal words dirty (`= 1`) entering launch 1,
3. satisfies `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against
   `Postcondition 1 p init₀` (same `inputTensor p init₀`, P8 `CountsAgree`/`OffsetsAgree`, signed S7
   `AllToAllV`, and exterior framing against `init₀`)! -/
theorem forwarding_sequential_two_launch_reuse (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init₀ : DistState} (hinit₀ : ValidInit p init₀)
    {sched₀ : Schedule} {f₀ : Config Nat}
    (run₀ : Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init₀) sched₀ f₀)
    (hcomp₀ : Complete f₀) :
    ValidInit p f₀.mem ∧
    (∀ r : Fin 4, ∀ idx : Fin 12, f₀.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
    Safe (forwardingLaunch reach p w) f₀.mem ∧
    CanCompleteFromEveryPrefix (forwardingLaunch reach p w) f₀.mem ∧
    Completes (forwardingLaunch reach p w) f₀.mem ∧
    ImplementsAll (forwardingLaunch reach p w) f₀.mem (Postcondition 1 p init₀) := by
  obtain ⟨g₀, inv₀⟩ := fwdInv_run 1 reach p w hfits hinit₀ run₀
  have hpost₀ := forwarding_post reach p w hfits hinit₀ run₀ hcomp₀
  have hvalid₁ : ValidInit p f₀.mem := fun s d => inv₀.memInSplits s d
  have hsafe₁ := forwarding_safe reach p w hfits hvalid₁
  have hlive₁ := forwarding_can_complete_from_every_prefix reach p w hfits hvalid₁
  have hcomp₁ := forwarding_completes reach p w hfits hvalid₁
  refine ⟨hvalid₁, hpost₀.2.2.2.2.1, hsafe₁, hlive₁, hcomp₁, hsafe₁, ?_⟩
  intro sched₁ f₁ run₁ hc₁
  have hpost₁ := forwarding_post reach p w hfits hvalid₁ run₁ hc₁
  have hinEq : inputTensor p f₀.mem = inputTensor p init₀ := by
    funext s ij; unfold inputTensor; rw [inv₀.memInput s _]
  refine ⟨hpost₁.1, fun l hl s d k hk => ?_, fun s d k hk => ?_, ?_, hpost₁.2.2.2.2.1, fun q hnw => ?_⟩
  · have h := hpost₁.2.1 l hl s d k hk
    simp only [Params.sendDataCell, inv₀.memInput] at h; exact h
  · have h := hpost₁.2.2.1 s d k hk
    simp only [Params.sendDataCell, inv₀.memInput] at h; exact h
  · rw [← hinEq]; exact hpost₁.2.2.2.1
  · rw [hpost₁.2.2.2.2.2 q hnw, hpost₀.2.2.2.2.2 q hnw]

/-! ### Axiom and trust-assumption verification on all headline theorems -/

#axiomsClean fwdLaunch_sound
#axiomsClean multiForwarding_sound
#axiomsClean forwarding_sound
#axiomsClean multiForwarding_c8_zeroing_shmem_only
#axiomsClean multiForwarding_c8_prior_access_hb_next_zero
#axiomsClean multiForwarding_c8_zero_before_peer_write
#axiomsClean multiForwarding_p8_complete
#axiomsClean forwarding_p8_complete
#axiomsClean multiForwarding_drf
#axiomsClean forwarding_drf
#axiomsClean multiForwarding_no_fault
#axiomsClean multiForwarding_safe
#axiomsClean forwarding_no_fault
#axiomsClean forwarding_safe
#axiomsClean multiForwarding_can_complete_from_every_prefix
#axiomsClean multiForwarding_completes
#axiomsClean forwarding_can_complete_from_every_prefix
#axiomsClean forwarding_completes
#axiomsClean multiForwarding_post
#axiomsClean multiForwarding_implements_all
#axiomsClean forwarding_post
#axiomsClean forwarding_implements_all
#axiomsClean forwarding_sequential_two_launch_reuse

#print_trust_assumptions fwdLaunch_sound
#print_trust_assumptions multiForwarding_sound
#print_trust_assumptions forwarding_sound
#print_trust_assumptions multiForwarding_c8_zeroing_shmem_only
#print_trust_assumptions multiForwarding_c8_prior_access_hb_next_zero
#print_trust_assumptions multiForwarding_c8_zero_before_peer_write
#print_trust_assumptions multiForwarding_p8_complete
#print_trust_assumptions forwarding_p8_complete
#print_trust_assumptions multiForwarding_drf
#print_trust_assumptions forwarding_drf
#print_trust_assumptions multiForwarding_no_fault
#print_trust_assumptions multiForwarding_safe
#print_trust_assumptions forwarding_no_fault
#print_trust_assumptions forwarding_safe
#print_trust_assumptions multiForwarding_can_complete_from_every_prefix
#print_trust_assumptions multiForwarding_completes
#print_trust_assumptions forwarding_can_complete_from_every_prefix
#print_trust_assumptions forwarding_completes
#print_trust_assumptions multiForwarding_post
#print_trust_assumptions multiForwarding_implements_all
#print_trust_assumptions forwarding_post
#print_trust_assumptions forwarding_implements_all
#print_trust_assumptions forwarding_sequential_two_launch_reuse

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
