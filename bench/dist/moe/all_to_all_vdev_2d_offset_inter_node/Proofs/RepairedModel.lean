import VeriTile.Dist.Judgment
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D3 (`all_to_all_vdev_2d_offset_inter_node`) Repaired Event-Level Abstract Model (P5 + P8)

> **Superseded notice (owner 2026-12-10 decision 9.6, LIT-c10 option (d)):**
> Under LIT-c10 (`#1462`/`#1463`), third-rank NVLink reads of an InfiniBand-delivered relay buffer
> across a CUDA `.sys` barrier are **not** guaranteed by documentation (litmus verdict **N**).
> Accordingly, the `#1454` `.ownRank` theorems in this file (which model the pre-forwarding C4/C6
> pull-from-relay protocol where third-rank readers pull from `relay`'s `transfer_buffer` after
> the L272 intra-node `.atomic .sys` barrier) are **superseded** by
> `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/ForwardingModel.lean` (aligned to
> `#1451` `db071a9c8`, C1–C14 / H1–H2, pure LIT-c06 own-rank forwarding with zero third-rank reads
> through any CUDA barrier). All existing `#1454` theorems in this file are retained intact for
> historical traceability and regression coverage.

Abstract event-level model (**no source connection** to `all_to_all_vdev_2d_offset_inter_node.py`)
of the repaired inter-node two-stage relay All-to-AllV protocol (`#1451` C2/C3/C4/C6/C7) on a
multi-node × multi-PE × multi-CTA geometry:

- **Geometry**: `numNodes = 2` nodes × `localWorldSize = 2` local ranks per node = `4` PEs
  (`Fin 4`), with `2` CTAs per PE (`metaCta r = .cta ⟨r, [0]⟩` metadata leader +
  `pushCta r = .cta ⟨r, [1]⟩` data-push CTA, total `8` CTAs, `gridRank _ := 1`).
  Both same-node (`srcNode = dstNode`, including `s = d` and `s ≠ d`) and cross-node relay paths
  (`srcNode ≠ dstNode`, including both `d = relay` and cross-rank intra-node pull `d ≠ relay`) are
  exercised in every run.
- **Parameterized launch**
  `d3Launch (withQuiet shmemWaits : Bool) (reach : ShmemReach) (p : Params) (w : CellWrites) (waitSameNode : Bool := true)`:
  - `repairedLaunch reach p w := d3Launch true true reach p w true` (`#1451` C2, C3, C4, C6, C7
    enabled).
  - Setting `withQuiet = false` reverts C2 (missing `quiet` before `signal_op` at L222–226) and C7;
    setting `shmemWaits = false` reverts C3 (plain CUDA `.atomic .sys .acquire` metadata wait at
    L236–237); setting `waitSameNode = false` omits C4's own-node relay wait on
    `relaySigCell rl (nodeOf rl)` (modelling the original's `src_node == node_id` skip at L288).
    All three negative controls live on the exact same launch structure in `OriginalRace.lean`.
- **Four protocol phases (pinned upstream line numbers)**:
  1. **Phase 1 (L139–178)**: opening all-PE barrier (`peBar` round 1, `metaCta`, L142), metadata
     prefix computation (`buildMetaSeg`: reads `in_splits`, writes `per_node_offsets` and
     `in_offsets`, L154–174), Grid Rendezvous 1 (`gridBar r` round 1, L178).
  2. **Phase 2 (L183–231)**: `metaCta s` issues `2 * 4` signalling NBI puts for `splits` (L185) and
     `per_node_offsets` (L194) targeting per-(sender, kind) SHMEM signal words `metaSigCell d s k`;
     `pushCta s` reads metadata and issues unsignalled NBI puts (L215) to each target node's
     same-local-rank relay buffer `relayOf s tgtNode`, fences (L224), calls `quiet` (**C2**,
     L222–226: `Event.wait (.delivered (pushCta s)) ...`) before signalling
     `relaySigCell relay (nodeOf s)` (L226).
  3. **Phase 3 (L234–273)**: `metaCta d` waits with SHMEM-family acquire waits (**C3**, L236–237)
     on all `2 * 4` metadata signals, computes `out_splits` and `out_offsets` (`computeOutMetaSeg`,
     establishing **P8** `CountsAgree` / `OffsetsAgree`), waits with SHMEM-family acquire waits
     (**C4**, before L272) on its **own rank's** relay signals `relaySigCell d 0` and
     `relaySigCell d 1`, enters the intra-node barrier (`intraBar (nodeOf d)`, L272,
     `.atomic .sys`), and all CTAs enter Grid Rendezvous 2 (`gridBar d` round 2, L273,
     `.atomic .gpu`).
  4. **Phase 4 (L278–310)**: pulling CTAs (`metaCta d` for `src_lr = 0`, `pushCta d` for
     `src_lr = 1`) read received metadata and—with the Phase 4 remote-signal reader poll deleted
     (**C6**, L288–294, poll L291)—execute blocking gets (`getTransfer`, L299) from `relay`'s
     `transfer_buffer` into `d`'s non-symmetric `output`, call `quiet` (**C7**, L308) before Grid
     Rendezvous 3 (`gridBar d` round 3, L308), and `metaCta d` enters the closing all-PE barrier
     (`peBar` round 2, L310).

### `ShmemReach` (`.ownRank` and `.global`) and D2 / LIT-c08 Honesty

Under the signed VeriTile model (`Mode.Pairs` + `QuietCompletionEdge`), this C4/C6 repaired model
proves all P5 and P8 headline theorems for **arbitrary `reach : ShmemReach`** (both
`reach = .ownRank`, E-NV15/E-NV26, and `reach = .global`):
- Every `.shmem` wait (`metaSigCell` on `metaCta d` at C3, and `relaySigCell` on `metaCta rl` at
  C4) observes cells on the waiter's **own rank** (`p.space = .global o.rankOf`).
- Cross-rank visibility from relay `metaCta rl` to same-node peer `d` (`d ≠ rl`) is carried in the
  model by `HB` transitivity through the CUDA `.atomic .sys` `RoundEdge` of the L272 intra-node
  barrier (and, when `pushCta d` pulls, the same-rank CUDA `.atomic .gpu` `RoundEdge` of the L273
  grid barrier), whose `Mode.Pairs` clauses hold for all `reach : ShmemReach`.
- **Open hardware/semantic obligation (D2 / LIT-c08):** Whether mixed-fabric InfiniBand + NVLink
  hardware actually guarantees that an IB-delivered payload observed via NVSHMEM
  `signal_wait_until` at relay `rl` is visible to a third rank `d` across intra-node CUDA `.sys`
  synchronization remains an open hardware/semantic obligation outside what this abstract model
  proves.

### Source-Connection Deviations (Open Obligations for Source-Level P4/P8)

This file is an unsigned abstract event-level model with six explicit deviations from the pinned
source `all_to_all_vdev_2d_offset_inter_node.py`:
1. `exchange_meta_signal` is split into 8 per-`(sender, kind)` signal words `metaSigCell d s k`
   rather than a single aggregated counter waited to `2 * world_size`; this avoids a counting
   argument on the metadata signal (explaining why zero direct `CountingEdge`s appear here; a
   source-level P8 proof must supply that counting argument).
2. One pushing CTA (`pushCta r`) per PE: the C4 relay wait `≥ num_pid - 1 = 1` is a single
   reads-from; multi-CTA pushing requires a counting argument.
3. Metadata puts are issued by `metaCta s` as a block agent rather than by warps issuing
   `putmem_signal_nbi_warp` (D7).
4. `per_node_offsets` is specialized to `local_world_size = 2` and `MAJOR_ALIGN = 1`.
5. `#1451` C1 (L178 quiet before GR1) and C5 (L273 quiet before GR2) are not modelled (harmless in
   this model: nothing is outstanding at L178, and metadata puts complete through the receivers' C3
   waits).
6. C4 waits on both `relay_src_node = 0` and `relay_src_node = 1` (covering same-node as well as
   cross-node paths, whereas the original skips `src_node == node_id` at L288).

All headline theorems use **zero direct `CountingEdge`s** (`scripts/check_counting_edges.py` stays
clean), `#axiomsClean`, and `#print_trust_assumptions: none`.
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedModel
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

/-- Exclusive prefix sum `∑_{k < n} f k`. -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixSum f n + f n

theorem prefixSum_mono (f : Nat → Nat) : Monotone (prefixSum f) := by
  intro a b hab
  induction hab with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)

theorem prefixSum_add_le {f : Nat → Nat} {a b : Nat} (hab : a < b) :
    prefixSum f a + f a ≤ prefixSum f b :=
  prefixSum_mono f hab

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

/-! ## 2. Agents, memory addresses, symmetric heap, and barrier counters -/

/-- CTA 0 on rank `r`: metadata leader, intra-node & all-PE barriers, and `src_lr = 0` pulls. -/
def metaCta (r : Fin 4) : Agent := .cta ⟨r.val, [0]⟩

/-- CTA 1 on rank `r`: data-push CTA to same-node and cross-node relays, and `src_lr = 1` pulls. -/
def pushCta (r : Fin 4) : Agent := .cta ⟨r.val, [1]⟩

/-- Pulling CTA on destination rank `d` for source `s` (partitioned by `localRankOf s`). -/
def pullCtaOf (d s : Fin 4) : Agent :=
  if localRankOf s = 0 then metaCta d else pushCta d

theorem metaCta_inj {r₁ r₂ : Fin 4} (h : metaCta r₁ = metaCta r₂) : r₁ = r₂ := by
  simp only [metaCta, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

theorem pushCta_inj {r₁ r₂ : Fin 4} (h : pushCta r₁ = pushCta r₂) : r₁ = r₂ := by
  simp only [pushCta, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

theorem metaCta_ne_pushCta (r₁ r₂ : Fin 4) : metaCta r₁ ≠ pushCta r₂ := by
  intro h; simp [metaCta, pushCta] at h

/-- Symmetric regions matching `AllToAllContext` (`output` is local / non-symmetric). -/
def isSymm : RegionName → Bool
  | "in_splits" | "per_node_offsets" | "in_offsets"
  | "recv_splits" | "recv_offsets" | "out_splits" | "out_offsets"
  | "input" | "transfer_buffer" | "meta_signal" | "relay_signal" => true
  | _ => false

def inSplitsCell (r d : Fin 4) : Addr := ⟨.global r.val, "in_splits", d.val⟩
def perNodeOffCell (r d : Fin 4) : Addr := ⟨.global r.val, "per_node_offsets", d.val⟩
def inOffCell (r d : Fin 4) : Addr := ⟨.global r.val, "in_offsets", d.val⟩
def recvSplitsCell (d s : Fin 4) : Addr := ⟨.global d.val, "recv_splits", s.val⟩
def recvOffsetsCell (d s : Fin 4) : Addr := ⟨.global d.val, "recv_offsets", s.val⟩
def outSplitsCell (d s : Fin 4) : Addr := ⟨.global d.val, "out_splits", s.val⟩
def outOffCell (d s : Fin 4) : Addr := ⟨.global d.val, "out_offsets", s.val⟩
def metaSigCell (d s : Fin 4) (kind : Fin 2) : Addr := ⟨.global d.val, "meta_signal", s.val * 2 + kind.val⟩
def relaySigCell (relay : Fin 4) (srcNode : Fin 2) : Addr := ⟨.global relay.val, "relay_signal", srcNode.val⟩
def inputCell (s : Fin 4) (idx : Nat) : Addr := ⟨.global s.val, "input", idx⟩
def relayCell (relay : Fin 4) (idx : Nat) : Addr := ⟨.global relay.val, "transfer_buffer", idx⟩
def outputCell (d : Fin 4) (idx : Nat) : Addr := ⟨.global d.val, "output", idx⟩

/-- Source element cell `(s, d, k)` in sender `s`'s `input` buffer. -/
def Params.sendDataCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  inputCell s (p.sendOffset s d * p.H + k)

/-- Staging element cell `(s, d, k)` in `relayOf s (nodeOf d)`'s `transfer_buffer`. -/
def Params.relayDataCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  relayCell (relayOf s (nodeOf d)) (((nodeOf s).val * p.maxNumToken + p.perNodeOffset s d) * p.H + k)

/-- Destination element cell `(s, d, k)` in destination `d`'s `output` buffer. -/
def Params.outputDataCell (p : Params) (s d : Fin 4) (k : Nat) : Addr :=
  outputCell d (p.recvOffset d s * p.H + k)

theorem Params.relayDataCell_inj (p : Params) (hfit : p.FitsRelay) (hH : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin 4} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.relayDataCell s₁ d₁ k₁ = p.relayDataCell s₂ d₂ k₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  simp only [relayDataCell, relayCell, Addr.mk.injEq, Space.global.injEq] at heq
  obtain ⟨hrel, _, hoff⟩ := heq
  have hrel' : relayOf s₁ (nodeOf d₁) = relayOf s₂ (nodeOf d₂) := Fin.ext hrel
  obtain ⟨hnd, hlrs⟩ := relayOf_eq_iff.mp hrel'
  have hb₁ := p.perNodeOffset_add_le hfit s₁ d₁
  have hb₂ := p.perNodeOffset_add_le hfit s₂ d₂
  -- Compare row indices `off / p.H`
  have hrow : (nodeOf s₁).val * p.maxNumToken + p.perNodeOffset s₁ d₁ + k₁ / p.H =
              (nodeOf s₂).val * p.maxNumToken + p.perNodeOffset s₂ d₂ + k₂ / p.H := by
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
  have hns : nodeOf s₁ = nodeOf s₂ := by
    apply Fin.ext
    have h1 : p.perNodeOffset s₁ d₁ + k₁ / p.H < p.maxNumToken :=
      Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk₁div _) hb₁
    have h2 : p.perNodeOffset s₂ d₂ + k₂ / p.H < p.maxNumToken :=
      Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk₂div _) hb₂
    have hn1 : (nodeOf s₁).val = 0 ∨ (nodeOf s₁).val = 1 := by have := (nodeOf s₁).isLt; omega
    have hn2 : (nodeOf s₂).val = 0 ∨ (nodeOf s₂).val = 1 := by have := (nodeOf s₂).isLt; omega
    rcases hn1 with e1 | e1 <;> rcases hn2 with e2 | e2
    · rw [e1, e2]
    · rw [e1, e2] at hrow
      simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add] at hrow
      exact False.elim (Nat.not_lt.mpr (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _)) (hrow ▸ h1))
    · rw [e1, e2] at hrow
      simp only [Nat.zero_mul, Nat.one_mul, Nat.zero_add] at hrow
      exact False.elim (Nat.not_lt.mpr (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _)) (hrow.symm ▸ h2))
    · rw [e1, e2]
  have hs : s₁ = s₂ := by
    rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hns, hlrs]
  subst hs
  have hrow' : p.perNodeOffset s₁ d₁ + k₁ / p.H = p.perNodeOffset s₁ d₂ + k₂ / p.H := by
    simpa [Nat.add_assoc] using hrow
  have hd : d₁ = d₂ := by
    have aux : ∀ a b : Fin 4, nodeOf a = nodeOf b →
        p.perNodeOffset s₁ a + k₁ / p.H = p.perNodeOffset s₁ b + k₂ / p.H →
        k₁ / p.H < p.count s₁ a → k₂ / p.H < p.count s₁ b → a = b := by
      intro a b hnab hsum ha hb
      by_contra hne
      have : (localRankOf a = 0 ∧ localRankOf b = 1) ∨ (localRankOf a = 1 ∧ localRankOf b = 0) := by
        fin_cases a <;> fin_cases b <;> simp [nodeOf, localRankOf] at hnab hne ⊢
      rcases this with ⟨h0, h1⟩ | ⟨h1, h0⟩
      · have ha0 : a = rankOf (nodeOf b) 0 := by
          calc a = rankOf (nodeOf a) (localRankOf a) := (rankOf_node_local a).symm
            _ = rankOf (nodeOf b) 0 := by rw [hnab, h0]
        rw [ha0] at ha
        unfold Params.perNodeOffset at hsum
        rw [if_pos h0, if_neg (by rw [h1]; decide), Nat.zero_add] at hsum
        exact Nat.not_lt.mpr (Nat.le_add_right _ _) (hsum ▸ ha)
      · have hb0 : b = rankOf (nodeOf a) 0 := by
          calc b = rankOf (nodeOf b) (localRankOf b) := (rankOf_node_local b).symm
            _ = rankOf (nodeOf a) 0 := by rw [hnab, h0]
        rw [hb0] at hb
        unfold Params.perNodeOffset at hsum
        rw [if_neg (by rw [h1]; decide), if_pos h0, Nat.zero_add] at hsum
        exact Nat.not_lt.mpr (Nat.le_add_right _ _) (hsum.symm ▸ hb)
    exact aux d₁ d₂ hnd hrow' hk₁div hk₂div
  subst hd
  have hkdiv : k₁ / p.H = k₂ / p.H := Nat.add_left_cancel hrow'
  have hk : k₁ = k₂ := by
    have h1 := Nat.div_add_mod k₁ p.H
    have h2 := Nat.div_add_mod k₂ p.H
    rw [hkdiv, hmod] at h1
    exact h1.symm.trans h2
  exact ⟨rfl, rfl, hk⟩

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
    have h1 := Nat.div_add_mod k₁ p.H
    have h2 := Nat.div_add_mod k₂ p.H
    omega
  exact ⟨rfl, rfl, hk⟩

/-! ### Barrier counters & rosters (M2) -/

/-- All-PE NVSHMEM barrier counter (L142 round 1, L310 round 2). -/
def peBar : Counter := .rendezvous 1

/-- Per-rank cooperative grid barrier counter (L178 round 1, L273 round 2, L308 round 3). -/
def gridBar (r : Fin 4) : Counter := .rendezvous (4 * (r.val + 1))

/-- Per-node intra-node barrier counter (L272 round 1). -/
def intraBar (n : Fin 2) : Counter := .rendezvous (4 * n.val + 2)

def peRoster : List Agent := [metaCta 0, metaCta 1, metaCta 2, metaCta 3]
def gridRoster (r : Fin 4) : List Agent := [metaCta r, pushCta r]
def intraRoster (n : Fin 2) : List Agent := [metaCta (rankOf n 0), metaCta (rankOf n 1)]

def d3Roster : Counter → Option (List Agent)
  | .rendezvous 1 => some peRoster
  | .rendezvous 4 => some (gridRoster 0)
  | .rendezvous 8 => some (gridRoster 1)
  | .rendezvous 12 => some (gridRoster 2)
  | .rendezvous 16 => some (gridRoster 3)
  | .rendezvous 2 => some (intraRoster 0)
  | .rendezvous 6 => some (intraRoster 1)
  | _ => none

theorem d3Roster_peBar : d3Roster peBar = some peRoster := rfl
theorem d3Roster_gridBar (r : Fin 4) : d3Roster (gridBar r) = some (gridRoster r) := by
  fin_cases r <;> rfl
theorem d3Roster_intraBar (n : Fin 2) : d3Roster (intraBar n) = some (intraRoster n) := by
  fin_cases n <;> rfl

theorem peRoster_nodup : peRoster.Nodup := by decide
theorem gridRoster_nodup (r : Fin 4) : (gridRoster r).Nodup := by fin_cases r <;> decide
theorem intraRoster_nodup (n : Fin 2) : (intraRoster n).Nodup := by fin_cases n <;> decide

/-! ## 3. Footprint-sound segments (metadata computation & metadata reads) -/

/-- Idle segment on `a` (empty reads/writes, identity state transition). -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

/-- Read-only segment on `a` (declares read footprint `R`, empty writes, identity transition). -/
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

/-- Decode a natural number from a `MemCell`, defaulting to `0`. -/
noncomputable def readNatOr0 (c : MemCell) : Nat := (c.readAs .nat).getD 0

@[simp] theorem readNatOr0_of_nat (n : Nat) : readNatOr0 (.of .nat n) = n := rfl

private theorem plain_addr_meta (r : Fin 4) (reg : RegionName) (off : Nat)
    (h : reg = "in_splits" ∨ reg = "per_node_offsets" ∨ reg = "in_offsets" ∨
         reg = "recv_splits" ∨ reg = "recv_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets") :
    ViewName.address (metaCta r) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

private theorem visible_meta (r : Fin 4) (reg : RegionName) (off : Nat)
    (h : reg = "in_splits" ∨ reg = "per_node_offsets" ∨ reg = "in_offsets" ∨
         reg = "recv_splits" ∨ reg = "recv_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets") :
    ViewName.Visible (metaCta r) ⟨.global r.val, reg, off⟩ := by
  rw [← plain_addr_meta r reg off h]
  exact ViewName.visible_address (metaCta r) reg off

private theorem name_eq_meta_iff (r : Fin 4) (reg : RegionName)
    (h : reg = "in_splits" ∨ reg = "per_node_offsets" ∨ reg = "in_offsets" ∨
         reg = "recv_splits" ∨ reg = "recv_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets")
    (q : Addr) (hvis : ViewName.Visible (metaCta r) q) :
    ViewName.name (metaCta r) q hvis = reg ↔ q.space = .global r.val ∧ q.region = reg := by
  constructor
  · intro hn
    have h1 := ViewName.address_name (metaCta r) q hvis
    rw [hn, plain_addr_meta r reg q.offset h] at h1
    exact ⟨congrArg Addr.space h1.symm, congrArg Addr.region h1.symm⟩
  · rintro ⟨hsp, hreg⟩
    cases q with | mk sp rn off =>
    dsimp only at hsp hreg; subst hsp; cases hreg
    have hEq : (⟨.global r.val, reg, off⟩ : Addr) = ViewName.address (metaCta r) reg off :=
      (plain_addr_meta r reg off h).symm
    have hna := ViewName.name_address (metaCta r) reg off (ViewName.visible_address (metaCta r) reg off)
    have hdep : ∀ (q' : Addr) (hv' : ViewName.Visible (metaCta r) q'),
        q' = ViewName.address (metaCta r) reg off → ViewName.name (metaCta r) q' hv' = reg := by
      intro q' hv' heq; subst heq; exact hna
    exact hdep _ hvis hEq

private theorem write_two_regions_cell (σ : DistState) (r : Fin 4)
    {r₁ r₂ : RegionName} (hne : r₁ ≠ r₂)
    (h₁ : r₁ = "in_splits" ∨ r₁ = "per_node_offsets" ∨ r₁ = "in_offsets" ∨
          r₁ = "recv_splits" ∨ r₁ = "recv_offsets" ∨ r₁ = "out_splits" ∨ r₁ = "out_offsets")
    (h₂ : r₂ = "in_splits" ∨ r₂ = "per_node_offsets" ∨ r₂ = "in_offsets" ∨
          r₂ = "recv_splits" ∨ r₂ = "recv_offsets" ∨ r₂ = "out_splits" ∨ r₂ = "out_offsets")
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
    have hi₁ := name_eq_meta_iff r r₁ h₁ q hvis
    have hi₂ := name_eq_meta_iff r r₂ h₂ q hvis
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
      dsimp only at hsp hreg; subst hsp; subst hreg
      exact visible_meta r _ off h₁
    have nc₂ : ¬ (q.space = .global r.val ∧ q.region = r₂ ∧ q.offset < 4) := by
      rintro ⟨hsp, hreg, _⟩; apply hvis
      cases q with | mk sp rn off =>
      dsimp only at hsp hreg; subst hsp; subst hreg
      exact visible_meta r _ off h₂
    simp [nc₁, nc₂]

private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem sameLocal_setView_self (σ : DistState) (r : Fin 4) (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (metaCta r) σ
      (σ.setView (metaCta r) { σ.view (metaCta r) with mem := m }) := by
  let b : BlockState := { σ.view (metaCta r) with mem := m }
  change { σ.subView (metaCta r) with mem := ((σ.setSubView (metaCta r) b).subView (metaCta r)).mem } =
    (σ.setSubView (metaCta r) b).subView (metaCta r)
  rw [DistState.subView_setSubView σ (a := metaCta r) (c := ⟨r.val, [0]⟩) rfl b]
  have hpids : (σ.subView (metaCta r)).pids = DistState.programIds [0] :=
    DistState.subView_pids σ (a := metaCta r) (c := ⟨r.val, [0]⟩) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem sameLocal_setView_other (σ : DistState) (r : Fin 4) (b : BlockState)
    (a : Agent) (hne : a ≠ metaCta r) :
    DistState.SameLocal a σ (σ.setView (metaCta r) b) := by
  have hctx : (σ.setSubView (metaCta r) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := metaCta r) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c =>
    change { σ.subView (.cta c) with mem := ((σ.setSubView (metaCta r) b).subView (.cta c)).mem } =
      (σ.setSubView (metaCta r) b).subView (.cta c)
    have hp1 := DistState.subView_pids σ (a := .cta c) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (metaCta r) b) (a := .cta c) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c g =>
    change { σ.subView (.group c g) with mem := ((σ.setSubView (metaCta r) b).subView (.group c g)).mem } =
      (σ.setSubView (metaCta r) b).subView (.group c g)
    have hp1 := DistState.subView_pids σ (a := .group c g) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (metaCta r) b) (a := .group c g) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c g t =>
    change { σ.subView (.thread c g t) with mem := ((σ.setSubView (metaCta r) b).subView (.thread c g t)).mem } =
      (σ.setSubView (metaCta r) b).subView (.thread c g t)
    have hp1 := DistState.subView_pids σ (a := .thread c g t) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (metaCta r) b) (a := .thread c g t) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

private theorem sameLocal_setView_pair (σ₁ σ₂ : DistState) (r : Fin 4)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (metaCta r) σ₁ σ₂) :
    DistState.SameLocal (metaCta r)
      (σ₁.setView (metaCta r) { σ₁.view (metaCta r) with mem := m₁ })
      (σ₂.setView (metaCta r) { σ₂.view (metaCta r) with mem := m₂ }) := by
  have h1 := sameLocal_setView_self σ₁ r m₁
  have h2 := sameLocal_setView_self σ₂ r m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with mem := ((σ₂.setView (metaCta r) { σ₂.view (metaCta r) with mem := m₂ }).view (metaCta r)).mem }) h1
  have hml := congrArg (fun b => { b with mem := ((σ₂.setView (metaCta r) { σ₂.view (metaCta r) with mem := m₂ }).view (metaCta r)).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

/-! ### Phase 1 segment `buildMetaSeg` (L154–174): reads `in_splits`, writes `per_node_offsets` & `in_offsets` -/

noncomputable def buildMetaState (r : Fin 4) (σ : DistState) : DistState :=
  let cnt : Nat → Nat := fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0
  σ.setView (metaCta r) { σ.view (metaCta r) with
    mem := fun reg off =>
      if reg = "per_node_offsets" ∧ off < 4 then
        .of .nat (if off % 2 = 0 then 0 else cnt (off - 1))
      else if reg = "in_offsets" ∧ off < 4 then
        .of .nat (prefixSum cnt off)
      else (σ.view (metaCta r)).mem reg off }

def buildMetaReads (r : Fin 4) : Set Addr :=
  { q | ∃ d : Fin 4, q = inSplitsCell r d }

def buildMetaWrites (r : Fin 4) : Set Addr :=
  { q | ∃ d : Fin 4, q = perNodeOffCell r d ∨ q = inOffCell r d }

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
  have hmem : ∀ k, (if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0) =
      (if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0) := by
    intro k
    by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readNatOr0 (σ.cell (ViewName.address (metaCta r) "in_splits" k)) = _
      rw [plain_addr_meta r "in_splits" k (Or.inl rfl)]; rfl
    · simp [hk]
  have hfn : (fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "in_splits" k) else 0) =
      (fun k => if h : k < 4 then readNatOr0 (σ.cell (inSplitsCell r ⟨k, h⟩)) else 0) :=
    funext hmem
  simpa only [hfn] using
    write_two_regions_cell σ r (by decide : ("per_node_offsets" : RegionName) ≠ "in_offsets")
      (Or.inr (Or.inl rfl)) (Or.inr (Or.inr (Or.inl rfl))) _ _ q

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
  rw [buildMetaState_cell]
  dsimp only
  by_cases c₁ : q.space = .global r.val ∧ q.region = "per_node_offsets" ∧ q.offset < 4
  · exfalso; apply hq
    refine ⟨⟨q.offset, c₁.2.2⟩, Or.inl ?_⟩
    cases q with | mk sp rn off =>
    simp only [perNodeOffCell, Addr.mk.injEq]
    exact ⟨c₁.1, c₁.2.1, trivial⟩
  · rw [if_neg c₁]
    by_cases c₂ : q.space = .global r.val ∧ q.region = "in_offsets" ∧ q.offset < 4
    · exfalso; apply hq
      refine ⟨⟨q.offset, c₂.2.2⟩, Or.inr ?_⟩
      cases q with | mk sp rn off =>
      simp only [inOffCell, Addr.mk.injEq]
      exact ⟨c₂.1, c₂.2.1, trivial⟩
    · rw [if_neg c₂]

theorem buildMetaSeg_footprintSound (r : Fin 4) : (buildMetaSeg r).FootprintSound where
  frame σ σ' hrun q hq := by cases hrun; exact buildMetaState_frame r σ hq
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    exact sameLocal_setView_other σ r _ a (fun heq => hna (heq ▸ rfl))
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨buildMetaState r σ₂, rfl, ?_, ?_⟩
    · intro q hq
      have hcnt : (fun k => if h : k < 4 then readNatOr0 (σ₁.cell (inSplitsCell r ⟨k, h⟩)) else 0) =
                  (fun k => if h : k < 4 then readNatOr0 (σ₂.cell (inSplitsCell r ⟨k, h⟩)) else 0) := by
        funext k; by_cases hk : k < 4
        · simp only [hk, ↓reduceDIte]
          rw [hag (inSplitsCell r ⟨k, hk⟩) ⟨⟨k, hk⟩, rfl⟩]
        · simp [hk]
      rw [buildMetaState_cell, buildMetaState_cell]
      dsimp only
      rcases hq with ⟨d, rfl | rfl⟩
      · simp only [perNodeOffCell, d.isLt, and_self, ↓reduceIte]
        have h1 := congrFun hcnt (d.val - 1)
        simp only [h1]
      · simp only [inOffCell, d.isLt, and_self, ↓reduceIte,
          show ("in_offsets" : RegionName) ≠ "per_node_offsets" by decide, false_and, and_false]
        rw [hcnt]
    · exact sameLocal_setView_pair σ₁ σ₂ r _ _ hloc

/-! ### Phase 3 segment `computeOutMetaSeg` (L241–265): reads `recv_splits`/`recv_offsets`, writes `out_splits`/`out_offsets` -/

noncomputable def computeOutMetaState (r : Fin 4) (σ : DistState) : DistState :=
  let rcnt : Nat → Nat := fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits" k) else 0
  σ.setView (metaCta r) { σ.view (metaCta r) with
    mem := fun reg off =>
      if reg = "out_splits" ∧ off < 4 then
        (σ.view (metaCta r)).mem "recv_splits" off
      else if reg = "out_offsets" ∧ off < 4 then
        .of .nat (prefixSum rcnt off)
      else (σ.view (metaCta r)).mem reg off }

def computeOutMetaReads (r : Fin 4) : Set Addr :=
  { q | ∃ s : Fin 4, q = recvSplitsCell r s ∨ q = recvOffsetsCell r s }

def computeOutMetaWrites (r : Fin 4) : Set Addr :=
  { q | ∃ s : Fin 4, q = outSplitsCell r s ∨ q = outOffCell r s }

noncomputable def computeOutMetaSeg (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (computeOutMetaState r σ)
  reads _ := computeOutMetaReads r
  writes _ := computeOutMetaWrites r

theorem computeOutMetaState_cell (r : Fin 4) (σ : DistState) (q : Addr) :
    (computeOutMetaState r σ).cell q =
      let rcnt : Nat → Nat := fun k => if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell r ⟨k, h⟩)) else 0
      if h₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4 then
        σ.cell (recvSplitsCell r ⟨q.offset, h₁.2.2⟩)
      else if q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4 then
        .of .nat (prefixSum rcnt q.offset)
      else σ.cell q := by
  unfold computeOutMetaState
  have hmem : ∀ k, (if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits" k) else 0) =
      (if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell r ⟨k, h⟩)) else 0) := by
    intro k
    by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readNatOr0 (σ.cell (ViewName.address (metaCta r) "recv_splits" k)) = _
      rw [plain_addr_meta r "recv_splits" k (Or.inr (Or.inr (Or.inr (Or.inl rfl))))]; rfl
    · simp [hk]
  have hfn : (fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits" k) else 0) =
      (fun k => if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell r ⟨k, h⟩)) else 0) :=
    funext hmem
  rw [write_two_regions_cell σ r (by decide : ("out_splits" : RegionName) ≠ "out_offsets")
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))]
  simp only [hfn]
  split_ifs with h₁ h₂
  · change σ.cell (ViewName.address (metaCta r) "recv_splits" q.offset) = _
    rw [plain_addr_meta r "recv_splits" q.offset (Or.inr (Or.inr (Or.inr (Or.inl rfl))))]; rfl
  · rfl
  · rfl

theorem computeOutMetaState_outSplits (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (recvSplitsCell r k) = .of .nat (p.count k r)) :
    (computeOutMetaState r σ).cell (outSplitsCell r s) = .of .nat (p.count s r) := by
  rw [computeOutMetaState_cell]
  simp only [outSplitsCell, s.isLt, and_self, ↓reduceDIte]
  exact hrecv s

theorem computeOutMetaState_outOff (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (recvSplitsCell r k) = .of .nat (p.count k r)) :
    (computeOutMetaState r σ).cell (outOffCell r s) = .of .nat (p.recvOffset r s) := by
  rw [computeOutMetaState_cell]
  simp only [outOffCell, s.isLt, and_self, ↓reduceIte,
    show ("out_offsets" : RegionName) ≠ "out_splits" by decide, false_and, and_false, ↓reduceDIte]
  have hfn : (fun k => if h : k < 4 then readNatOr0 (σ.cell (recvSplitsCell r ⟨k, h⟩)) else 0) =
      (fun k => if h : k < 4 then p.count ⟨k, h⟩ r else 0) := by
    funext k; by_cases hk : k < 4 <;> simp [hk, hrecv]
  rw [hfn]; rfl

theorem computeOutMetaState_frame (r : Fin 4) (σ : DistState) {q : Addr}
    (hq : q ∉ computeOutMetaWrites r) :
    (computeOutMetaState r σ).cell q = σ.cell q := by
  rw [computeOutMetaState_cell]
  dsimp only
  by_cases c₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4
  · exfalso; apply hq
    refine ⟨⟨q.offset, c₁.2.2⟩, Or.inl ?_⟩
    cases q with | mk sp rn off =>
    simp only [outSplitsCell, Addr.mk.injEq]
    exact ⟨c₁.1, c₁.2.1, trivial⟩
  · rw [dif_neg c₁]
    by_cases c₂ : q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4
    · exfalso; apply hq
      refine ⟨⟨q.offset, c₂.2.2⟩, Or.inr ?_⟩
      cases q with | mk sp rn off =>
      simp only [outOffCell, Addr.mk.injEq]
      exact ⟨c₂.1, c₂.2.1, trivial⟩
    · rw [if_neg c₂]

theorem computeOutMetaSeg_footprintSound (r : Fin 4) : (computeOutMetaSeg r).FootprintSound where
  frame σ σ' hrun q hq := by cases hrun; exact computeOutMetaState_frame r σ hq
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    exact sameLocal_setView_other σ r _ a (fun heq => hna (heq ▸ rfl))
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨computeOutMetaState r σ₂, rfl, ?_, ?_⟩
    · intro q hq
      have hcnt : (fun k => if h : k < 4 then readNatOr0 (σ₁.cell (recvSplitsCell r ⟨k, h⟩)) else 0) =
                  (fun k => if h : k < 4 then readNatOr0 (σ₂.cell (recvSplitsCell r ⟨k, h⟩)) else 0) := by
        funext k; by_cases hk : k < 4
        · simp only [hk, ↓reduceDIte]
          rw [hag (recvSplitsCell r ⟨k, hk⟩) ⟨⟨k, hk⟩, Or.inl rfl⟩]
        · simp [hk]
      rw [computeOutMetaState_cell, computeOutMetaState_cell]
      dsimp only
      rcases hq with ⟨s, rfl | rfl⟩
      · simp only [outSplitsCell, s.isLt, and_self, ↓reduceDIte]
        exact hag (recvSplitsCell r s) ⟨s, Or.inl rfl⟩
      · simp only [outOffCell, s.isLt, and_self, ↓reduceIte,
          show ("out_offsets" : RegionName) ≠ "out_splits" by decide, false_and, and_false, ↓reduceDIte]
        rw [hcnt]
    · exact sameLocal_setView_pair σ₁ σ₂ r _ _ hloc

/-- Read-only metadata segment before `pushCta r` issues `dataPut r d` (L215–217). -/
def readMetaForPushSeg (r d : Fin 4) : Segment :=
  readOnlySeg (pushCta r) { inSplitsCell r d, inOffCell r d, perNodeOffCell r d }

/-- Read-only metadata segment before pulling CTA on `d` pulls source `s` (L298–300). -/
def readMetaForPullSeg (d s : Fin 4) : Segment :=
  readOnlySeg (pullCtaOf d s) { outSplitsCell d s, outOffCell d s, recvOffsetsCell d s }

/-! ## 4. Transfers, step plans, and the parameterized `d3Launch` -/

/-- Signalling NBI put of `in_splits[d]` from `metaCta s` to `d`'s `recv_splits[s]` (L185). -/
def splitPut (s d : Fin 4) : Transfer :=
  ⟨[inSplitsCell s d], [recvSplitsCell d s], true,
   some ⟨.word (metaSigCell d s 0), .add, 1, .shmem .release⟩⟩

/-- Signalling NBI put of `per_node_offsets[d]` from `metaCta s` to `d`'s `recv_offsets[s]` (L194). -/
def offsetPut (s d : Fin 4) : Transfer :=
  ⟨[perNodeOffCell s d], [recvOffsetsCell d s], true,
   some ⟨.word (metaSigCell d s 1), .add, 1, .shmem .release⟩⟩

/-- Unsignalled NBI put of token payload from `pushCta s` to `relayOf s (nodeOf d)` (L215). -/
def dataPut (p : Params) (s d : Fin 4) : Transfer :=
  let ks := List.range (p.count s d * p.H)
  ⟨ks.map (p.sendDataCell s d), ks.map (p.relayDataCell s d), true,
   some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩

/-- Blocking get of token payload from `relayOf s (nodeOf d)` to `d`'s `output` (L299). -/
def getTransfer (p : Params) (s d : Fin 4) : Transfer :=
  let ks := List.range (p.count s d * p.H)
  ⟨ks.map (p.relayDataCell s d), ks.map (p.outputDataCell s d), false,
   some ⟨.delivered (pullCtaOf d s), .add, 1, .shmem .release⟩⟩

/-- Wait mode for C3 (L236–237) and C4 (before L272): `.shmem .acquire` when repaired
(`shmemWaits = true`), `.atomic .sys .acquire` (plain/CUDA-atomic poll under A3/W1) when C3 is
reverted (`shmemWaits = false`). -/
def waitMode (shmemWaits : Bool) : Mode :=
  if shmemWaits then .shmem .acquire else .atomic .sys .acquire

/-- One linear step of a CTA's program: a sequential segment followed by one emitted event. -/
structure PlanStep where
  seg : Segment
  emit : Emission

private def mkStep (a : Agent) (ev : Event) : PlanStep :=
  ⟨idleSeg a, ⟨a, ev, .noValue⟩⟩

/-- Complete 4-phase plan of `metaCta r` (CTA 0 on rank `r`) under `#1451` C3/C4/C6/C7.
When `waitSameNode = true`, C4 waits on both `relaySigCell r 0` and `relaySigCell r 1` on the
waiter's own rank `r` before L272 `intraBar`. When `waitSameNode = false`, C4 omits the own-node
wait `relaySigCell r (nodeOf r)` (modelling the original's `src_node == node_id` skip at L288). -/
noncomputable def metaPlan (withQuiet shmemWaits : Bool) (p : Params) (r : Fin 4)
    (waitSameNode : Bool := true) : List PlanStep :=
  let a := metaCta r
  let wm := waitMode shmemWaits
  let sendMeta : List PlanStep :=
    [ mkStep a (.initiate (splitPut r 0)), mkStep a (.initiate (offsetPut r 0)),
      mkStep a (.initiate (splitPut r 1)), mkStep a (.initiate (offsetPut r 1)),
      mkStep a (.initiate (splitPut r 2)), mkStep a (.initiate (offsetPut r 2)),
      mkStep a (.initiate (splitPut r 3)), mkStep a (.initiate (offsetPut r 3)) ]
  let waitMeta : List PlanStep :=
    [ mkStep a (.wait (.word (metaSigCell r 0 0)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 0 1)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 1 0)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 1 1)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 2 0)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 2 1)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 3 0)) .ge 1 wm),
      mkStep a (.wait (.word (metaSigCell r 3 1)) .ge 1 wm) ]
  let waitRelay : List PlanStep :=
    if waitSameNode then
      [ ⟨computeOutMetaSeg r, ⟨a, .wait (.word (relaySigCell r 0)) .ge 1 wm, .noValue⟩⟩,
        mkStep a (.wait (.word (relaySigCell r 1)) .ge 1 wm) ]
    else
      [ ⟨computeOutMetaSeg r, ⟨a, .wait (.word (relaySigCell r (if nodeOf r = 0 then 1 else 0))) .ge 1 wm, .noValue⟩⟩ ]
  let s0 := rankOf 0 0
  let s1 := rankOf 1 0
  let quietClose : List PlanStep :=
    if withQuiet then [mkStep a (.wait (.delivered a) .ge 2 (.shmem .acquire))] else []
  [ -- Phase 1 (L139 pad zeroing, L142 opening PE barrier, L154–174 buildMeta, L178 GR1)
    mkStep a (.bump ⟨peBar, .add, 1, .shmem .release⟩),
    mkStep a (.wait peBar .ge 4 (.shmem .acquire)),
    ⟨buildMetaSeg r, ⟨a, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩,
    mkStep a (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ]
  ++ sendMeta
  ++ waitMeta
  ++ waitRelay
  ++ [ -- Phase 3b (L272 intra-node barrier, L273 GR2)
    mkStep a (.bump ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩),
    mkStep a (.wait (intraBar (nodeOf r)) .ge 2 (.atomic .sys .acquire)),
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩),
    mkStep a (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)),
    -- Phase 4 (C6: reader poll L288–294 deleted; L299 blocking get for src_lr = 0, src_node = 0, 1)
    ⟨readMetaForPullSeg r s0, ⟨a, .initiate (getTransfer p s0 r), .noValue⟩⟩,
    ⟨readMetaForPullSeg r s1, ⟨a, .initiate (getTransfer p s1 r), .noValue⟩⟩ ]
  ++ quietClose
  ++ [ -- C7 + L308 GR3 + L310 closing all-PE barrier
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩),
    mkStep a (.wait (gridBar r) .ge 6 (.atomic .gpu .acquire)),
    mkStep a (.bump ⟨peBar, .add, 1, .shmem .release⟩),
    mkStep a (.wait peBar .ge 8 (.shmem .acquire)) ]

/-- Complete 4-phase plan of `pushCta r` (CTA 1 on rank `r`) under `#1451` C2/C6/C7. -/
def pushPlan (withQuiet : Bool) (p : Params) (r : Fin 4) : List PlanStep :=
  let a := pushCta r
  let q0 : List PlanStep :=
    if withQuiet then [mkStep a (.wait (.delivered a) .ge 2 (.shmem .acquire))] else []
  let q1 : List PlanStep :=
    if withQuiet then [mkStep a (.wait (.delivered a) .ge 4 (.shmem .acquire))] else []
  let qClose : List PlanStep :=
    if withQuiet then [mkStep a (.wait (.delivered a) .ge 6 (.shmem .acquire))] else []
  let s0 := rankOf 0 1
  let s1 := rankOf 1 1
  [ -- Phase 1 (L178 GR1)
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩),
    mkStep a (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)),
    -- Phase 2, target node 0 (L215 NBI puts, L224 fence, C2 quiet L222–226, L226 signal_op)
    ⟨readMetaForPushSeg r (rankOf 0 0), ⟨a, .initiate (dataPut p r (rankOf 0 0)), .noValue⟩⟩,
    ⟨readMetaForPushSeg r (rankOf 0 1), ⟨a, .initiate (dataPut p r (rankOf 0 1)), .noValue⟩⟩,
    mkStep a (.fence (.shmem .release)) ]
  ++ q0
  ++ [ mkStep a (.bump ⟨.word (relaySigCell (relayOf r 0) (nodeOf r)), .add, 1, .shmem .release⟩),
    -- Phase 2, target node 1 (L215 NBI puts, L224 fence, C2 quiet L222–226, L226 signal_op)
    ⟨readMetaForPushSeg r (rankOf 1 0), ⟨a, .initiate (dataPut p r (rankOf 1 0)), .noValue⟩⟩,
    ⟨readMetaForPushSeg r (rankOf 1 1), ⟨a, .initiate (dataPut p r (rankOf 1 1)), .noValue⟩⟩,
    mkStep a (.fence (.shmem .release)) ]
  ++ q1
  ++ [ mkStep a (.bump ⟨.word (relaySigCell (relayOf r 1) (nodeOf r)), .add, 1, .shmem .release⟩),
    -- Phase 3 (L273 GR2)
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩),
    mkStep a (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)),
    -- Phase 4 (C6: reader poll L288–294 deleted; L299 blocking get for src_lr = 1, src_node = 0, 1)
    ⟨readMetaForPullSeg r s0, ⟨a, .initiate (getTransfer p s0 r), .noValue⟩⟩,
    ⟨readMetaForPullSeg r s1, ⟨a, .initiate (getTransfer p s1 r), .noValue⟩⟩ ]
  ++ qClose
  ++ [ -- C7 + L308 GR3
    mkStep a (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩),
    mkStep a (.wait (gridBar r) .ge 6 (.atomic .gpu .acquire)) ]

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

/-- Program step list for agent `a`. Inactive agents have empty plans. -/
noncomputable def planOf (withQuiet shmemWaits : Bool) (p : Params) (a : Agent)
    (waitSameNode : Bool := true) : List PlanStep :=
  match agentRole a with
  | some (true, r) => metaPlan withQuiet shmemWaits p r waitSameNode
  | some (false, r) => pushPlan withQuiet p r
  | none => []

/-- Parameterized D3 distributed launch (`withQuiet = true, shmemWaits = true, waitSameNode = true`
is the `#1451` C2/C3/C4/C6/C7 repaired model, parameterized over `reach : ShmemReach`). -/
noncomputable def d3Launch (withQuiet shmemWaits : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) (waitSameNode : Bool := true) : Launch Nat where
  program a :=
    { segment := fun pc => match (planOf withQuiet shmemWaits p a waitSameNode)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (planOf withQuiet shmemWaits p a waitSameNode)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := d3Roster
  cells := w

/-- The repaired D3 launch (`#1451` C2, C3, C4, C6, C7 enabled), parameterized over `reach`. -/
noncomputable abbrev repairedLaunch (reach : ShmemReach) (p : Params) (w : CellWrites) : Launch Nat :=
  d3Launch true true reach p w true

/-! ## 5. Initial-state precondition, P8 metadata agreement, and S7 output views -/

/-- Valid initial state before the D3 kernel runs: `in_splits` initialized with `p.count`,
and all signal pad words zeroed (`AllToAllContext` L443 / L514). -/
def ValidInit (p : Params) (init : DistState) : Prop :=
  (∀ s d : Fin 4, init.cell (inSplitsCell s d) = .of .nat (p.count s d)) ∧
  (∀ d s : Fin 4, ∀ k : Fin 2, init.cell (metaSigCell d s k) = .of .nat 0) ∧
  (∀ relay : Fin 4, ∀ sn : Fin 2, init.cell (relaySigCell relay sn) = .of .nat 0)

/-- **P8 (`CountsAgree`)**: every receiver's `recv_splits` and `out_splits` agree with every
sender's transmitted split counts. -/
def CountsAgree (p : Params) (m : DistState) : Prop :=
  ∀ d s : Fin 4,
    m.cell (recvSplitsCell d s) = .of .nat (p.count s d) ∧
    m.cell (outSplitsCell d s) = .of .nat (p.count s d)

/-- **P8 (`OffsetsAgree`)**: every receiver's `recv_offsets` agree with every sender's
`per_node_offsets`, and its computed `out_offsets` equal the exclusive prefix sum `p.recvOffset`. -/
def OffsetsAgree (p : Params) (m : DistState) : Prop :=
  ∀ d s : Fin 4,
    m.cell (recvOffsetsCell d s) = .of .nat (p.perNodeOffset s d) ∧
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

/-- Cells written during a D3 call (used for exterior memory framing). -/
def WrittenCell (p : Params) (q : Addr) : Prop :=
  (∃ r d : Fin 4, q = perNodeOffCell r d ∨ q = inOffCell r d ∨
    q = recvSplitsCell r d ∨ q = recvOffsetsCell r d ∨
    q = outSplitsCell r d ∨ q = outOffCell r d) ∨
  (∃ d s : Fin 4, ∃ k : Fin 2, q = metaSigCell d s k) ∨
  (∃ relay : Fin 4, ∃ sn : Fin 2, q = relaySigCell relay sn) ∨
  (∃ s d : Fin 4, ∃ k < p.count s d * p.H, q = p.relayDataCell s d k ∨ q = p.outputDataCell s d k)

/-- Exact physical postcondition on completed runs: P8 metadata agreement, exact physical `MemCell`
delivery for every token element, signed S7 `AllToAllV p.compactLayout`, and exterior framing. -/
def Postcondition (p : Params) (init : DistState) (final : Config Nat) : Prop :=
  CountsAgree p final.mem ∧
  OffsetsAgree p final.mem ∧
  (∀ s d : Fin 4, ∀ k < p.count s d * p.H,
    final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)) ∧
  AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) ∧
  (∀ q, ¬ WrittenCell p q → final.mem.cell q = init.cell q)

/-! ## 6. Generic plan invariants and unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`) -/

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem metaPlan_seg_sound (wq sw wsn : Bool) (p : Params) (r : Fin 4) :
    ∀ st ∈ metaPlan wq sw p r wsn, st.seg.FootprintSound ∧ st.seg.agent = metaCta r ∧ st.emit.actor = metaCta r := by
  have hi : (idleSeg (metaCta r)).FootprintSound ∧ (idleSeg (metaCta r)).agent = metaCta r :=
    ⟨idleSeg_footprintSound _, rfl⟩
  have hb : (buildMetaSeg r).FootprintSound ∧ (buildMetaSeg r).agent = metaCta r :=
    ⟨buildMetaSeg_footprintSound r, rfl⟩
  have hc : (computeOutMetaSeg r).FootprintSound ∧ (computeOutMetaSeg r).agent = metaCta r :=
    ⟨computeOutMetaSeg_footprintSound r, rfl⟩
  have hp0 : (readMetaForPullSeg r (rankOf 0 0)).FootprintSound ∧ (readMetaForPullSeg r (rankOf 0 0)).agent = metaCta r :=
    ⟨readOnlySeg_footprintSound _ _, by simp [readMetaForPullSeg, readOnlySeg, pullCtaOf, localRankOf, rankOf]⟩
  have hp2 : (readMetaForPullSeg r (rankOf 1 0)).FootprintSound ∧ (readMetaForPullSeg r (rankOf 1 0)).agent = metaCta r :=
    ⟨readOnlySeg_footprintSound _ _, by simp [readMetaForPullSeg, readOnlySeg, pullCtaOf, localRankOf, rankOf]⟩
  unfold metaPlan
  cases wq <;> cases wsn <;>
    simp [mkStep, hi.1, hi.2, hb.1, hb.2, hc.1, hc.2, hp0.1, hp0.2, hp2.1, hp2.2]

private theorem pushPlan_seg_sound (wq : Bool) (p : Params) (r : Fin 4) :
    ∀ st ∈ pushPlan wq p r, st.seg.FootprintSound ∧ st.seg.agent = pushCta r ∧ st.emit.actor = pushCta r := by
  have hi : (idleSeg (pushCta r)).FootprintSound ∧ (idleSeg (pushCta r)).agent = pushCta r :=
    ⟨idleSeg_footprintSound _, rfl⟩
  have hpush : ∀ d, (readMetaForPushSeg r d).FootprintSound ∧ (readMetaForPushSeg r d).agent = pushCta r := fun _ =>
    ⟨readOnlySeg_footprintSound _ _, rfl⟩
  have hp1 : (readMetaForPullSeg r (rankOf 0 1)).FootprintSound ∧ (readMetaForPullSeg r (rankOf 0 1)).agent = pushCta r :=
    ⟨readOnlySeg_footprintSound _ _, by simp [readMetaForPullSeg, readOnlySeg, pullCtaOf, localRankOf, rankOf]⟩
  have hp3 : (readMetaForPullSeg r (rankOf 1 1)).FootprintSound ∧ (readMetaForPullSeg r (rankOf 1 1)).agent = pushCta r :=
    ⟨readOnlySeg_footprintSound _ _, by simp [readMetaForPullSeg, readOnlySeg, pullCtaOf, localRankOf, rankOf]⟩
  unfold pushPlan
  cases wq <;>
    simp [mkStep, hi.1, hi.2, hpush, hp1.1, hp1.2, hp3.1, hp3.2]

theorem planOf_step_props (wq sw wsn : Bool) (p : Params) (a : Agent) {st : PlanStep}
    (hst : st ∈ planOf wq sw p a wsn) :
    st.seg.FootprintSound ∧ st.seg.agent = a ∧ st.emit.actor = a := by
  unfold planOf at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; simp at hst
  | some pair =>
    rw [hr] at hst
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      exact pushPlan_seg_sound wq p r st hst
    · simp only [↓reduceIte] at ha; subst ha
      exact metaPlan_seg_sound wq sw wsn p r st hst

/-- Emissions issued by program `a` in `h`, in order. -/
def progEmits (h : History) (a : Agent) : List Emission :=
  h.filterMap fun
    | .issued b x => if b = a then some x else none
    | _ => none

@[simp] theorem progEmits_nil (a : Agent) : progEmits [] a = [] := rfl

theorem progEmits_append (h₁ h₂ : History) (a : Agent) :
    progEmits (h₁ ++ h₂) a = progEmits h₁ a ++ progEmits h₂ a := by
  simp [progEmits, List.filterMap_append]

/-- Lightweight cursor/prefix invariant holding for EVERY parameter setting `(wq, sw, wsn)`. -/
def PlanPosInv (wq sw wsn : Bool) (p : Params) (s : Config Nat) : Prop :=
  (∀ a, match s.pc a with
    | none =>
      (agentRole a = none ∧ progEmits s.history a = []) ∨
      ((agentRole a).isSome ∧ progEmits s.history a = (planOf wq sw p a wsn).map PlanStep.emit)
    | some (.ready k) =>
      (agentRole a).isSome ∧ k ≤ (planOf wq sw p a wsn).length ∧
      progEmits s.history a = ((planOf wq sw p a wsn).map PlanStep.emit).take k
    | some (.waiting h t cont) =>
      (agentRole a).isSome ∧ ∃ k st, (planOf wq sw p a wsn)[k]? = some st ∧
        h = st.emit ∧ t = [] ∧ cont = (fun _ => k + 1) ∧
        progEmits s.history a = ((planOf wq sw p a wsn).map PlanStep.emit).take k) ∧
  (∀ o ∈ s.history, ∀ a, o.program? = some a → (agentRole a).isSome ∧ o.owner = a) ∧
  (∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier)

private theorem planOf_transfer_not_barrier (wq sw wsn : Bool) (p : Params) (a : Agent)
    {st : PlanStep} (hst : st ∈ planOf wq sw p a wsn) {t : Transfer}
    (ht : st.emit.event = .initiate t) {b : Bump} (hb : t.completion = some b) :
    ¬ b.counter.IsBarrier := by
  suffices h : ∀ st ∈ planOf wq sw p a wsn, ∀ t, st.emit.event = .initiate t →
      ∀ b, t.completion = some b → ¬ b.counter.IsBarrier from h st hst t ht b hb
  unfold planOf
  cases hr : agentRole a with
  | none => simp
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · unfold pushPlan
      cases wq <;>
        simp [mkStep, dataPut, getTransfer, Counter.IsBarrier]
    · unfold metaPlan
      cases wq <;> cases wsn <;>
        simp [mkStep, splitPut, offsetPut, getTransfer, Counter.IsBarrier]

/-- Static M2 barrier discipline of one step `k` in `steps` with respect to its prefix `steps.take k`. -/
private def StepBarrierOk (a : Agent) (steps : List PlanStep) (k : Nat) (st : PlanStep) : Prop :=
  ∀ c, c.IsBarrier →
    (∀ b, st.emit.event.bump? = some b → b.counter = c →
      ∃ members m, d3Roster c = some members ∧ members.Nodup ∧ a ∈ members ∧
        b = ⟨c, .add, 1, m⟩ ∧
        let arr := ((steps.take k).map (fun s => (a, s.emit.event))).countP
          (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
        arr = 0 ∨ ∃ m', (a, .wait c .ge (arr * members.length) m') ∈
          (steps.take k).map (fun s => (a, s.emit.event))) ∧
    (∀ cmp n m members, st.emit.event = .wait c cmp n m → d3Roster c = some members →
      let arr := ((steps.take k).map (fun s => (a, s.emit.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
      a ∈ members ∧ cmp = .ge ∧ 0 < arr ∧ n = arr * members.length)

private def isBarrierBool : Counter → Bool
  | .phase .. | .rendezvous .. => true
  | _ => false

private theorem isBarrierBool_eq_true (c : Counter) : isBarrierBool c = true ↔ c.IsBarrier := by
  cases c <;> simp [isBarrierBool, Counter.IsBarrier]

/-- Project an event to its barrier-relevant skeleton (erasing non-barrier events so barrier
discipline is completely independent of `p : Params` and `sw : Bool`, and decidable in ms). -/
private def barSkel : Event → Event
  | .bump b => if isBarrierBool b.counter then .bump b else .fence .plain
  | .wait c cmp n m => if isBarrierBool c then .wait c cmp n m else .fence .plain
  | _ => .fence .plain

private def metaBarSkel (wq wsn : Bool) (r : Fin 4) : List Event :=
  let noBar := Event.fence .plain
  let qClose : List Event := if wq then [noBar] else []
  let wRel : List Event := if wsn then [noBar, noBar] else [noBar]
  [ .bump ⟨peBar, .add, 1, .shmem .release⟩,
    .wait peBar .ge 4 (.shmem .acquire),
    .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
    .wait (gridBar r) .ge 2 (.atomic .gpu .acquire) ]
  ++ List.replicate 16 noBar
  ++ wRel
  ++ [ .bump ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩,
       .wait (intraBar (nodeOf r)) .ge 2 (.atomic .sys .acquire),
       .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
       .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
       noBar, noBar ]
  ++ qClose
  ++ [ .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
       .wait (gridBar r) .ge 6 (.atomic .gpu .acquire),
       .bump ⟨peBar, .add, 1, .shmem .release⟩,
       .wait peBar .ge 8 (.shmem .acquire) ]

private def pushBarSkel (wq : Bool) (r : Fin 4) : List Event :=
  let noBar := Event.fence .plain
  let q : List Event := if wq then [noBar] else []
  [ .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
    .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
    noBar, noBar, noBar ] ++ q ++ [ noBar, noBar, noBar, noBar ] ++ q ++
  [ noBar,
    .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
    .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
    noBar, noBar ] ++ q ++
  [ .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
    .wait (gridBar r) .ge 6 (.atomic .gpu .acquire) ]

private theorem metaPlan_map_barSkel (wq sw wsn : Bool) (p : Params) (r : Fin 4) :
    (metaPlan wq sw p r wsn).map (fun st => barSkel st.emit.event) = metaBarSkel wq wsn r := by
  cases wq <;> cases wsn <;>
    simp [metaPlan, metaBarSkel, mkStep, barSkel, isBarrierBool, peBar, gridBar, intraBar]

private theorem pushPlan_map_barSkel (wq : Bool) (p : Params) (r : Fin 4) :
    (pushPlan wq p r).map (fun st => barSkel st.emit.event) = pushBarSkel wq r := by
  cases wq <;>
    simp [pushPlan, pushBarSkel, mkStep, barSkel, isBarrierBool, gridBar]

private def barCounters : List Counter :=
  [peBar, gridBar 0, gridBar 1, gridBar 2, gridBar 3, intraBar 0, intraBar 1]

private def checkSkelStep (a : Agent) (evs : List Event) (k : Nat) : Bool :=
  match evs[k]? with
  | none => true
  | some ev =>
    let pre := evs.take k
    match ev with
    | .bump b =>
      match d3Roster b.counter with
      | none => false
      | some members =>
        let arr := pre.countP (fun e => decide (e.bump?.map Bump.counter = some b.counter))
        members.Nodup && (a ∈ members) && decide (b.op = .add ∧ b.amount = 1) &&
          (arr == 0 || pre.any (fun e => match e with
            | .wait c cmp n _ => decide (c = b.counter ∧ cmp = .ge ∧ n = arr * members.length)
            | _ => false))
    | .wait c cmp n _ =>
      match d3Roster c with
      | none => true
      | some members =>
        let arr := pre.countP (fun e => decide (e.bump?.map Bump.counter = some c))
        (a ∈ members) && decide (cmp = .ge ∧ 0 < arr ∧ n = arr * members.length)
    | _ => true

private def checkSkelAll (a : Agent) (evs : List Event) : Bool :=
  (List.range evs.length).all (checkSkelStep a evs)

private theorem metaBarSkel_ok :
    ∀ (wq wsn : Bool) (r : Fin 4), checkSkelAll (metaCta r) (metaBarSkel wq wsn r) = true := by
  decide

private theorem pushBarSkel_ok :
    ∀ (wq : Bool) (r : Fin 4), checkSkelAll (pushCta r) (pushBarSkel wq r) = true := by
  decide

private theorem barSkel_bump_iff {e : Event} {c : Counter} (hc : c.IsBarrier)
    (hnc : ∀ t, e ≠ .complete t) :
    (barSkel e).bump?.map Bump.counter = some c ↔ e.bump?.map Bump.counter = some c := by
  cases e with
  | bump b =>
    unfold barSkel
    cases hb : isBarrierBool b.counter
    · simp only [hb, Bool.false_eq_true, ↓reduceIte, Event.bump?, Option.map_none, Option.map_some,
        reduceCtorEq, false_iff, Option.some.injEq]
      intro heq
      have h1 := (isBarrierBool_eq_true b.counter).mpr (heq ▸ hc)
      rw [hb] at h1; cases h1
    · simp [hb]
  | wait c' cmp n m =>
    unfold barSkel; cases hb : isBarrierBool c' <;> simp [hb, Event.bump?]
  | complete t => exact absurd rfl (hnc t)
  | access _ _ _ | fence _ | initiate _ =>
    simp [barSkel, Event.bump?]

private theorem barSkel_wait_eq {e : Event} {c : Counter} {cmp n m} (hc : c.IsBarrier)
    (h : barSkel e = .wait c cmp n m) : e = .wait c cmp n m := by
  cases e with
  | wait c' cmp' n' m' =>
    unfold barSkel at h
    cases hb : isBarrierBool c' <;> simp [hb] at h
    obtain ⟨rfl, rfl, rfl, rfl⟩ := h; rfl
  | bump b =>
    unfold barSkel at h; cases hb : isBarrierBool b.counter <;> simp [hb] at h
  | access _ _ _ | fence _ | initiate _ | complete _ => simp [barSkel] at h

private theorem stepBarrierOk_of_checkSkel {a : Agent} {steps : List PlanStep} {evs : List Event}
    (hmap : steps.map (fun st => barSkel st.emit.event) = evs)
    (hnc : ∀ st ∈ steps, ∀ t, st.emit.event ≠ .complete t)
    (hok : checkSkelAll a evs = true)
    {k : Nat} {st : PlanStep} (hget : steps[k]? = some st) :
    StepBarrierOk a steps k st := by
  have hkLt : k < evs.length := by
    rw [← hmap, List.length_map]; exact (List.getElem?_eq_some_iff.mp hget).1
  have hstep : checkSkelStep a evs k = true := by
    have hall := List.all_eq_true.mp hok
    exact hall k (List.mem_range.mpr hkLt)
  have hevAt : evs[k]? = some (barSkel st.emit.event) := by
    rw [← hmap, List.getElem?_map, hget]; rfl
  have hpreMap : (steps.take k).map (fun s => barSkel s.emit.event) = evs.take k := by
    rw [← hmap, List.map_take]
  have harrEq : ∀ c, c.IsBarrier →
      ((steps.take k).map (fun s => (a, s.emit.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) =
      (evs.take k).countP (fun e => decide (e.bump?.map Bump.counter = some c)) := by
    intro c hc
    rw [← hpreMap, List.countP_map, List.countP_map]
    refine List.countP_congr fun s hs => ?_
    have hsMem : s ∈ steps := List.mem_of_mem_take hs
    simp only [Function.comp_apply, true_and, barSkel_bump_iff hc (hnc s hsMem)]
  unfold checkSkelStep at hstep
  rw [hevAt] at hstep
  intro c hc
  constructor
  · intro b hb hbc
    cases hse : st.emit.event with
    | bump b' =>
      rw [hse] at hb hstep
      simp only [Event.bump?, Option.some.injEq] at hb; subst hb
      have hbBar : b'.counter.IsBarrier := hbc ▸ hc
      have hbBool : isBarrierBool b'.counter = true := (isBarrierBool_eq_true _).mpr hbBar
      simp only [barSkel, hbBool, ↓reduceIte] at hstep
      cases hros : d3Roster b'.counter with
      | none => rw [hros] at hstep; simp at hstep
      | some members =>
        rw [hros] at hstep
        simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, beq_iff_eq,
          List.any_eq_true] at hstep
        obtain ⟨⟨⟨hnd, hmem⟩, hop, hamt⟩, hprev⟩ := hstep
        refine ⟨members, b'.mode, hbc ▸ hros, hnd, hmem, ?_, ?_⟩
        · cases b'; simp only at hop hamt hbc; subst hop; subst hamt; subst hbc; rfl
        · rw [harrEq c hc, ← hbc]
          rcases hprev with h0 | ⟨e, hemem, hmatch⟩
          · exact Or.inl h0
          · right
            rw [← hpreMap, List.mem_map] at hemem
            obtain ⟨st', hst', rfl⟩ := hemem
            cases hbe : barSkel st'.emit.event with
            | wait c' cmp' n' m' =>
              rw [hbe] at hmatch
              simp only [decide_eq_true_eq] at hmatch
              obtain ⟨rfl, rfl, rfl⟩ := hmatch
              have heqEv := barSkel_wait_eq hbBar hbe
              refine ⟨m', List.mem_map.mpr ⟨st', hst', by rw [heqEv]⟩⟩
            | access _ _ _ | fence _ | bump _ | initiate _ | complete _ =>
              rw [hbe] at hmatch; simp at hmatch
    | complete t => exact absurd hse (hnc st (List.mem_of_getElem? hget) t)
    | access _ _ _ | fence _ | wait _ _ _ _ | initiate _ =>
      rw [hse] at hb; simp [Event.bump?] at hb
  · intro cmp n m members hw hros
    rw [hw] at hstep
    have hcBool : isBarrierBool c = true := (isBarrierBool_eq_true c).mpr hc
    simp only [barSkel, hcBool, ↓reduceIte, hros, Bool.and_eq_true, decide_eq_true_eq] at hstep
    obtain ⟨hmem, hcmp, hpos, hn⟩ := hstep
    rw [harrEq c hc]
    exact ⟨hmem, hcmp, hpos, hn⟩

private theorem metaPlan_noComplete (wq sw wsn : Bool) (p : Params) (r : Fin 4) :
    ∀ st ∈ metaPlan wq sw p r wsn, ∀ t, st.emit.event ≠ .complete t := by
  unfold metaPlan
  cases wq <;> cases wsn <;> simp [mkStep]

private theorem pushPlan_noComplete (wq : Bool) (p : Params) (r : Fin 4) :
    ∀ st ∈ pushPlan wq p r, ∀ t, st.emit.event ≠ .complete t := by
  unfold pushPlan
  cases wq <;> simp [mkStep]

private theorem metaPlan_barrierOk (wq sw wsn : Bool) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (metaPlan wq sw p r wsn)[k]? = some st) :
    StepBarrierOk (metaCta r) (metaPlan wq sw p r wsn) k st :=
  stepBarrierOk_of_checkSkel (metaPlan_map_barSkel wq sw wsn p r) (metaPlan_noComplete wq sw wsn p r) (metaBarSkel_ok wq wsn r) hget

private theorem pushPlan_barrierOk (wq : Bool) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (pushPlan wq p r)[k]? = some st) :
    StepBarrierOk (pushCta r) (pushPlan wq p r) k st :=
  stepBarrierOk_of_checkSkel (pushPlan_map_barSkel wq p r) (pushPlan_noComplete wq p r) (pushBarSkel_ok wq r) hget

private theorem planOf_barrierOk (wq sw wsn : Bool) (p : Params) (a : Agent)
    {k : Nat} {st : PlanStep} (hget : (planOf wq sw p a wsn)[k]? = some st) :
    StepBarrierOk a (planOf wq sw p a wsn) k st := by
  unfold planOf at hget ⊢
  cases hr : agentRole a with
  | none => rw [hr] at hget; simp at hget
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      simp only [agentRole_pushCta] at hget ⊢
      exact pushPlan_barrierOk wq p r hget
    · simp only [↓reduceIte] at ha; subst ha
      simp only [agentRole_metaCta] at hget ⊢
      exact metaPlan_barrierOk wq sw wsn p r hget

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
    subst htr; subst hxy
    exact hnew c hc
  | append_singleton post' z =>
    have heq' : tr ++ [x] = (pre ++ y :: post') ++ [z] := by
      simpa [List.append_assoc] using heq
    have htr : tr = pre ++ y :: post' := List.append_inj_left' heq' rfl
    exact hpre pre y post' htr c hc

private theorem trace_arrivals_eq_progEmits {wq sw wsn p s a c}
    (hinv : PlanPosInv wq sw wsn p s) (hc : c.IsBarrier)
    (hdeliv : ∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) :
    Trace.arrivals s.trace a c =
      ((progEmits s.history a).map (fun e => (a, e.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
  unfold Trace.arrivals Machine.trace progEmits
  have hown := hinv.2.1
  clear hinv
  generalize s.history = hist at hown hdeliv ⊢
  induction hist with
  | nil => rfl
  | cons o os ih =>
    have hown' : ∀ o' ∈ os, ∀ a', o'.program? = some a' → (agentRole a').isSome ∧ o'.owner = a' :=
      fun o' ho' => hown o' (List.mem_cons_of_mem _ ho')
    have hdeliv' : ∀ o' ∈ os, ∀ a' t st b, o' = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier :=
      fun o' ho' => hdeliv o' (List.mem_cons_of_mem _ ho')
    specialize ih hown' hdeliv'
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a' t st =>
      have hnb : ¬ (a' = a ∧ (Event.complete t).bump?.map Bump.counter = some c) := by
        rintro ⟨_, hb⟩
        simp only [Event.bump?, Option.map_eq_some_iff] at hb
        obtain ⟨b, htb, rfl⟩ := hb
        exact hdeliv (.delivered a' t st) List.mem_cons_self a' t st b rfl htb hc
      simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
      rw [if_neg (by simpa using hnb)]
      exact ih
    | issued prog e =>
      have heqActor : e.actor = prog := (hown (.issued prog e) List.mem_cons_self prog rfl).2
      by_cases hp : prog = a
      · subst hp
        simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.map_cons,
          List.countP_cons, heqActor]
        exact congrArg (· + _) ih
      · simp only [List.filterMap_cons, Occurrence.event?, hp, ↓reduceIte, List.countP_cons, heqActor]
        rw [if_neg (by simp)]
        exact ih

private theorem mem_trace_of_mem_progEmits {wq sw wsn p s a e}
    (hinv : PlanPosInv wq sw wsn p s) (he : e ∈ progEmits s.history a) :
    (a, e.event) ∈ s.trace := by
  unfold progEmits at he
  obtain ⟨o, ho, hsome⟩ := List.mem_filterMap.mp he
  cases o with
  | segment _ _ _ => simp at hsome
  | delivered _ _ _ => simp at hsome
  | issued prog x =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hsome
    obtain ⟨rfl, rfl⟩ := hsome
    have hact : x.actor = prog := (hinv.2.1 _ ho prog rfl).2
    unfold Machine.trace
    exact List.mem_filterMap.mpr ⟨.issued prog x, ho, by simp [Occurrence.event?, hact]⟩

private theorem planPos_and_roster_run (wq sw wsn : Bool) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d3Launch wq sw reach p w wsn) ((d3Launch wq sw reach p w wsn).initial init) sched f) :
    PlanPosInv wq sw wsn p f ∧
    (∀ o ∈ f.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    RosterDiscipline (d3Launch wq sw reach p w wsn) f.trace := by
  suffices h : ∀ {s t : Config Nat} {cs}, Run (d3Launch wq sw reach p w wsn) s cs t →
      (PlanPosInv wq sw wsn p s ∧
       (∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline (d3Launch wq sw reach p w wsn) s.trace) →
      (PlanPosInv wq sw wsn p t ∧
       (∀ o ∈ t.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline (d3Launch wq sw reach p w wsn) t.trace) by
    refine h run ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
    · intro a
      simp only [Launch.initial, d3Launch]
      cases hr : agentRole a with
      | none => simp
      | some pair => simp
    · intro o ho; simp [Launch.initial] at ho
    · intro o ho; simp [Launch.initial] at ho
    · intro o ho; simp [Launch.initial] at ho
    · intro pre x post heq; simp [Launch.initial, Machine.trace] at heq
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    intro ⟨hpos, hdel, hros⟩
    apply ih
    cases stp with
    | @segment a pc seg mem atPC hcode hown _ _ =>
      have hpa := hpos.1 a
      rw [atPC] at hpa
      obtain ⟨hact, hle, hpref⟩ := hpa
      refine ⟨⟨?_, ?_, hpos.2.2⟩, ?_, ?_⟩
      · intro b
        by_cases hba : b = a
        · subst hba
          simp only [Function.update_self, d3Launch]
          cases hget : (planOf wq sw p b wsn)[pc]? with
          | none =>
            simp only [Next.cursor]
            right
            have heqLen : pc = (planOf wq sw p b wsn).length := by
              have := List.getElem?_eq_none_iff.mp hget; omega
            refine ⟨hact, ?_⟩
            rw [progEmits_append, hpref, heqLen]
            simp [progEmits]
          | some st =>
            simp only [Next.cursor]
            exact ⟨hact, pc, st, hget, rfl, trivial, rfl, by rw [progEmits_append, hpref]; simp [progEmits]⟩
        · simp only [Function.update_of_ne hba]
          have hpb := hpos.1 b
          cases hpc : s.pc b with
          | none =>
            rw [hpc] at hpb
            simpa [progEmits_append, progEmits] using hpb
          | some cur =>
            rw [hpc] at hpb
            cases cur <;> simpa [progEmits_append, progEmits] using hpb
      · intro o ho b hprog
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hpos.2.1 o ho b hprog
        · simp only [Occurrence.program?, Option.some.injEq] at hprog
          subst hprog; exact ⟨hact, rfl⟩
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hdel o ho
        · intro _ _ _ _ h; cases h
      · simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hros
    | @fire a h tl k final values atPC owned events =>
      have hpa := hpos.1 a
      rw [atPC] at hpa
      obtain ⟨hact, idx, st, hget, rfl, rfl, rfl, hpref⟩ := hpa
      cases events with
      | cons _ _ _ fire_ rest =>
        cases rest
        have hstProp := planOf_step_props wq sw wsn p a (List.mem_of_getElem? hget)
        have hidxLt : idx < (planOf wq sw p a wsn).length := (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
        · intro b
          by_cases hba : b = a
          · subst hba
            simp only [Function.update_self]
            refine ⟨hact, hidxLt, ?_⟩
            rw [progEmits_append, hpref]
            simp only [progEmits, List.filterMap_cons, ↓reduceIte, List.filterMap_nil]
            rw [List.take_succ_eq_append_getElem (by simp [hidxLt])]
            simp [List.getElem?_eq_getElem hidxLt] at hget
            simp [hget]
          · simp only [Function.update_of_ne hba]
            have hpb := hpos.1 b
            cases hpc : s.pc b with
            | none =>
              rw [hpc] at hpb
              simpa [progEmits_append, progEmits, Ne.symm hba] using hpb
            | some cur =>
              rw [hpc] at hpb
              cases cur <;> simpa [progEmits_append, progEmits, Ne.symm hba] using hpb
        · intro o ho b hprog
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hpos.2.1 o ho b hprog
          · simp only [Occurrence.program?, Option.some.injEq] at hprog
            subst hprog; exact ⟨hact, hstProp.2.2⟩
        · intro o ho b hcomp
          have hmem := List.mem_of_getElem? hget
          generalize he : st.emit = em at fire_
          cases fire_ with
          | initiate a' tr _ =>
            simp only [List.mem_cons] at ho
            rcases ho with rfl | ho
            · exact planOf_transfer_not_barrier wq sw wsn p a hmem (congrArg Emission.event he) hcomp
            · exact hpos.2.2 o ho b hcomp
          | load | store | update | fence | wait | bump | discardAdd =>
            exact hpos.2.2 o ho b hcomp
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hdel o ho
          · intro _ _ _ _ heq; cases heq
        · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
            Occurrence.event?]
          apply rosterDiscipline_append_one hros
          intro c hc
          have hbar := planOf_barrierOk wq sw wsn p a hget c hc
          have harr : Trace.arrivals s.trace a c =
              (((planOf wq sw p a wsn).take idx).map (fun s => (a, s.emit.event))).countP
                (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
            rw [trace_arrivals_eq_progEmits hpos hc hdel, hpref, ← List.map_take, List.map_map]
            rfl
          rw [hstProp.2.2, harr]
          constructor
          · intro b hb hbc
            obtain ⟨members, m, hrosC, hnd, hmem, rfl, hprev⟩ := hbar.1 b hb hbc
            have hinit0 : (d3Launch wq sw reach p w wsn).initialCount c = 0 := by
              cases c <;> simp [Counter.IsBarrier] at hc <;> rfl
            refine ⟨members, m, hrosC, hnd, hinit0, hmem, rfl, ?_⟩
            rcases hprev with h0 | ⟨m', hwmem⟩
            · exact Or.inl h0
            · right; refine ⟨m', ?_⟩
              obtain ⟨st', hst', heq'⟩ := List.mem_map.mp hwmem
              have heqEv : st'.emit.event = .wait c .ge _ m' := (Prod.mk.inj heq').2
              rw [← heqEv]
              apply mem_trace_of_mem_progEmits hpos
              rw [hpref, ← List.map_take]
              exact List.mem_map.mpr ⟨st', hst', rfl⟩
          · intro cmp n m members hw hrosC
            exact hbar.2 cmp n m members hw hrosC
    | @deliver pre post o b old hout hbound _ _ _ _ _ =>
      have hnb : ¬ b.counter.IsBarrier :=
        hpos.2.2 o (by rw [hout]; simp) b hbound
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro a; have hpa := hpos.1 a
        cases hpc : s.pc a with
        | none => rw [hpc] at hpa; simpa [progEmits_append, progEmits] using hpa
        | some cur => rw [hpc] at hpa; cases cur <;> simpa [progEmits_append, progEmits] using hpa
      · intro o' ho' a hprog
        simp only [List.mem_append, List.mem_singleton] at ho'
        rcases ho' with ho' | rfl
        · exact hpos.2.1 o' ho' a hprog
        · simp [Occurrence.program?] at hprog
      · intro o' ho' b' hcomp
        exact hpos.2.2 o' (by rw [hout]; simp at ho' ⊢; tauto) b' hcomp
      · intro o' ho'
        simp only [List.mem_append, List.mem_singleton] at ho'
        rcases ho' with ho' | rfl
        · exact hdel o' ho'
        · intro _ _ _ _ heq htb
          cases heq; rw [hbound] at htb; cases htb; exact hnb
      · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?]
        apply rosterDiscipline_append_one hros
        intro c hc
        constructor
        · intro b' hb' hbc
          simp only [Event.bump?] at hb'
          rw [hbound] at hb'; cases hb'
          exact absurd (hbc ▸ hc) hnb
        · intro _ _ _ _ hw; cases hw

/-- Unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`) for `d3Launch` under
every `(withQuiet, shmemWaits, waitSameNode)`, every `reach : ShmemReach`, every `p : Params`, and
every `w : CellWrites`. -/
theorem d3Launch_sound (withQuiet shmemWaits : Bool) (reach : ShmemReach)
    (p : Params) (w : CellWrites) (waitSameNode : Bool := true) :
    SoundLaunch (d3Launch withQuiet shmemWaits reach p w waitSameNode) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    dsimp [d3Launch]
    cases h : (planOf withQuiet shmemWaits p a waitSameNode)[pc]? with
    | none => exact idleSeg_footprintSound a
    | some st => exact (planOf_step_props withQuiet shmemWaits waitSameNode p a (List.mem_of_getElem? h)).1
  pidLength a c hstart hcta := by
    dsimp [d3Launch] at hstart ⊢
    split_ifs at hstart with hr
    · obtain ⟨⟨isMeta, r⟩, hrole⟩ := Option.isSome_iff_exists.mp hr
      have ha := agentRole_eq_some_iff.mp hrole
      cases isMeta <;> simp [metaCta, pushCta] at ha <;> subst ha <;> simp [Agent.cta?] at hcta <;> subst hcta <;> rfl
    · cases hstart
  groups a pc _ h t k hnext := by
    dsimp [d3Launch] at hnext
    cases hg : (planOf withQuiet shmemWaits p a waitSameNode)[pc]? with
    | none => simp [hg] at hnext
    | some st =>
      simp only [hg, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, fun x hx => ?_⟩
      simp only [List.mem_singleton] at hx; subst hx
      rw [(planOf_step_props withQuiet shmemWaits waitSameNode p a (List.mem_of_getElem? hg)).2.2]
      exact agent_within_refl a
  nestedPath _ _ _ run x hx y hy a hpx hpy := by
    have hinv := (planPos_and_roster_run withQuiet shmemWaits waitSameNode reach p w run).1
    have hx' := (hinv.2.1 x hx a hpx).2
    have hy' := (hinv.2.1 y hy a hpy).2
    rw [hx', hy']; exact Or.inl (agent_within_refl a)
  uniqueThreadPath _ _ _ run x hx _ _ c g t hxo _ a _ hpx _ := by
    have hinv := (planPos_and_roster_run withQuiet shmemWaits waitSameNode reach p w run).1
    obtain ⟨hact, hown⟩ := hinv.2.1 x hx a hpx
    rw [hxo] at hown; subst hown
    simp [agentRole] at hact
  rosters _ _ _ run := (planPos_and_roster_run withQuiet shmemWaits waitSameNode reach p w run).2.2

theorem repaired_sound (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (repairedLaunch reach p w) :=
  d3Launch_sound true true reach p w true

#axiomsClean d3Launch_sound
#axiomsClean repaired_sound
#print_trust_assumptions repaired_sound

/-! ## 7. Transfer tags, ghost state, and step-by-step invariant `RepInv` -/

/-- Exact identity of every transfer in the repaired 4-rank D3 protocol. -/
inductive TxTag where
  | split (s d : Fin 4)
  | offset (s d : Fin 4)
  | data (s d : Fin 4)
  | get (s d : Fin 4)
  deriving DecidableEq

def TxTag.owner : TxTag → Agent
  | .split s _ | .offset s _ => metaCta s
  | .data s _ => pushCta s
  | .get s d => pullCtaOf d s

def TxTag.isMeta : TxTag → Bool
  | .split .. | .offset .. => true
  | .data .. => false
  | .get s _ => localRankOf s == 0

def TxTag.rank : TxTag → Fin 4
  | .split s _ | .offset s _ | .data s _ => s
  | .get _ d => d

def TxTag.initStep : TxTag → Nat
  | .split _ d => 4 + 2 * d.val
  | .offset _ d => 5 + 2 * d.val
  | .data _ d => if nodeOf d = 0 then 2 + (localRankOf d).val else 7 + (localRankOf d).val
  | .get s _ =>
      if localRankOf s = 0 then (if nodeOf s = 0 then 26 else 27)
      else (if nodeOf s = 0 then 14 else 15)

def TxTag.transfer (p : Params) : TxTag → Transfer
  | .split s d => splitPut s d
  | .offset s d => offsetPut s d
  | .data s d => dataPut p s d
  | .get s d => getTransfer p s d

private theorem TxTag.owner_eq (tag : TxTag) :
    tag.owner = if tag.isMeta then metaCta tag.rank else pushCta tag.rank := by
  cases tag with
  | split s d | offset s d | data s d => rfl
  | get s d =>
    unfold TxTag.owner TxTag.isMeta TxTag.rank pullCtaOf
    cases h : localRankOf s == 0 <;> simp_all

private theorem TxTag.key_inj {t₁ t₂ : TxTag}
    (h1 : t₁.isMeta = t₂.isMeta) (h2 : t₁.rank = t₂.rank) (h3 : t₁.initStep = t₂.initStep) :
    t₁ = t₂ := by
  cases t₁ with
  | split s₁ d₁ =>
    cases t₂ with
    | split s₂ d₂ =>
      simp only [TxTag.rank, TxTag.initStep] at h2 h3
      exact congrArg₂ TxTag.split h2 (Fin.ext (by omega))
    | offset s₂ d₂ => simp only [TxTag.initStep] at h3; omega
    | data s₂ d₂ => simp [TxTag.isMeta] at h1
    | get s₂ d₂ => simp only [TxTag.initStep] at h3; split_ifs at h3 <;> omega
  | offset s₁ d₁ =>
    cases t₂ with
    | split s₂ d₂ => simp only [TxTag.initStep] at h3; omega
    | offset s₂ d₂ =>
      simp only [TxTag.rank, TxTag.initStep] at h2 h3
      exact congrArg₂ TxTag.offset h2 (Fin.ext (by omega))
    | data s₂ d₂ => simp [TxTag.isMeta] at h1
    | get s₂ d₂ => simp only [TxTag.initStep] at h3; split_ifs at h3 <;> omega
  | data s₁ d₁ =>
    cases t₂ with
    | split _ _ => simp [TxTag.isMeta] at h1
    | offset _ _ => simp [TxTag.isMeta] at h1
    | data s₂ d₂ =>
      simp only [TxTag.rank, TxTag.initStep] at h2 h3
      have hd : d₁ = d₂ := by
        fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at h3 ⊢
      exact congrArg₂ TxTag.data h2 hd
    | get s₂ d₂ => simp only [TxTag.initStep] at h3; split_ifs at h3 <;> omega
  | get s₁ d₁ =>
    cases t₂ with
    | split _ _ => simp only [TxTag.initStep] at h3; split_ifs at h3 <;> omega
    | offset _ _ => simp only [TxTag.initStep] at h3; split_ifs at h3 <;> omega
    | data _ _ => simp only [TxTag.initStep] at h3; split_ifs at h3 <;> omega
    | get s₂ d₂ =>
      simp only [TxTag.rank, TxTag.initStep] at h2 h3
      have hs : s₁ = s₂ := by
        fin_cases s₁ <;> fin_cases s₂ <;> simp [nodeOf, localRankOf] at h3 ⊢
      exact congrArg₂ TxTag.get hs h2

/-- Step-index helpers for the repaired plans (`withQuiet = true, shmemWaits = true, waitSameNode = true`). -/
private noncomputable abbrev repMetaPlan (p : Params) (r : Fin 4) : List PlanStep := metaPlan true true p r true
private abbrev repPushPlan (p : Params) (r : Fin 4) : List PlanStep := pushPlan true p r

private theorem repMetaPlan_length (p : Params) (r : Fin 4) : (repMetaPlan p r).length = 33 := rfl
private theorem repPushPlan_length (p : Params) (r : Fin 4) : (repPushPlan p r).length = 19 := rfl

private theorem TxTag.initStep_lt (tag : TxTag) :
    tag.initStep < if tag.isMeta then 33 else 19 := by
  cases tag with
  | split s d | offset s d | data s d | get s d =>
    fin_cases s <;> fin_cases d <;> decide

private theorem TxTag.getElem_plan (p : Params) (tag : TxTag) :
    (if tag.isMeta then repMetaPlan p tag.rank else repPushPlan p tag.rank)[tag.initStep]? =
      some ⟨match tag with
              | .data s d => readMetaForPushSeg s d
              | .get s d => readMetaForPullSeg d s
              | .split s _ | .offset s _ => idleSeg (metaCta s),
            ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩⟩ := by
  cases tag with
  | split s d | offset s d | data s d | get s d =>
    fin_cases s <;> fin_cases d <;> rfl

/-- Generic `foldl` cell-write lemmas for transfer delivery. -/
private theorem foldl_put_not_mem (w : CellWrites) (mem : DistState)
    (pairs : List (Addr × MemCell)) {q : Addr} (hq : q ∉ pairs.map Prod.fst) :
    (pairs.foldl (fun acc pv => w.put acc pv.1 pv.2) mem).cell q = mem.cell q := by
  induction pairs generalizing mem with
  | nil => rfl
  | cons pv rest ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at hq
    simp only [List.foldl_cons]
    rw [ih (w.put mem pv.1 pv.2) hq.2, w.read_other mem pv.1 q pv.2 hq.1]

private theorem foldl_put_mem (w : CellWrites) (mem : DistState)
    (pairs : List (Addr × MemCell)) (hnd : (pairs.map Prod.fst).Nodup)
    {q : Addr} {v : MemCell} (hmem : (q, v) ∈ pairs) :
    (pairs.foldl (fun acc pv => w.put acc pv.1 pv.2) mem).cell q = v := by
  induction pairs generalizing mem with
  | nil => cases hmem
  | cons pv rest ih =>
    rcases pv with ⟨p₀, v₀⟩
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.mem_cons] at hmem
    simp only [List.foldl_cons]
    rcases hmem with heq | hrest
    · cases heq
      rw [foldl_put_not_mem w (w.put mem q v) rest hnd.1, w.read_same]
    · exact ih (w.put mem p₀ v₀) hnd.2 hrest

private theorem mem_zip_map_range {α β : Type} (n : Nat) (f : Nat → α) (g : Nat → β)
    {k : Nat} (hk : k < n) :
    (f k, g k) ∈ ((List.range n).map f).zip ((List.range n).map g) := by
  have hzip : ((List.range n).map f).zip ((List.range n).map g) =
      (List.range n).map (fun i => (f i, g i)) := by
    induction List.range n with
    | nil => rfl
    | cons x xs ih => simp [ih]
  rw [hzip]
  exact List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩

private theorem relayDataCell_k_inj (p : Params) (s d : Fin 4) {k₁ k₂ : Nat}
    (h : p.relayDataCell s d k₁ = p.relayDataCell s d k₂) : k₁ = k₂ := by
  simp only [Params.relayDataCell, relayCell, Addr.mk.injEq] at h
  exact Nat.add_left_cancel h.2.2

private theorem outputDataCell_k_inj (p : Params) (s d : Fin 4) {k₁ k₂ : Nat}
    (h : p.outputDataCell s d k₁ = p.outputDataCell s d k₂) : k₁ = k₂ := by
  simp only [Params.outputDataCell, outputCell, Addr.mk.injEq] at h
  exact Nat.add_left_cancel h.2.2

private theorem nodup_map_relayDataCell (p : Params) (s d : Fin 4) (n : Nat) :
    ((List.range n).map (p.relayDataCell s d)).Nodup :=
  List.Nodup.map (fun _ _ h => relayDataCell_k_inj p s d h) List.nodup_range

private theorem nodup_map_outputDataCell (p : Params) (s d : Fin 4) (n : Nat) :
    ((List.range n).map (p.outputDataCell s d)).Nodup :=
  List.Nodup.map (fun _ _ h => outputDataCell_k_inj p s d h) List.nodup_range

/-- Closed-form ghost state tracking exact step progress, history positions, and transfer delivery
for `repairedLaunch p w`. -/
private structure Ghost where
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

private def Ghost.init : Ghost where
  mSeg _ := 0
  mEmit _ := 0
  pSeg _ := 0
  pEmit _ := 0
  mSegIdx _ _ := 0
  mEmitIdx _ _ := 0
  pSegIdx _ _ := 0
  pEmitIdx _ _ := 0
  deliv _ := false
  delivIdx _ := 0

private def Ghost.tagInit (g : Ghost) (tag : TxTag) : Bool :=
  decide (tag.initStep < if tag.isMeta then g.mEmit tag.rank else g.pEmit tag.rank)

private def Ghost.tagInitIdx (g : Ghost) (tag : TxTag) : Nat :=
  if tag.isMeta then g.mEmitIdx tag.rank tag.initStep else g.pEmitIdx tag.rank tag.initStep

private def Ghost.relaySigStep (relay : Fin 4) : Nat :=
  if nodeOf relay = 0 then 6 else 11

private def Ghost.relaySigSrc (relay : Fin 4) (sn : Fin 2) : Fin 4 :=
  rankOf sn (localRankOf relay)

private def Ghost.relaySigEmitted (g : Ghost) (relay : Fin 4) (sn : Fin 2) : Bool :=
  decide (Ghost.relaySigStep relay < g.pEmit (Ghost.relaySigSrc relay sn))

private def Ghost.pushDelivCount (g : Ghost) (r : Fin 4) : Nat :=
  (if g.deliv (.data r 0) then 1 else 0) +
  (if g.deliv (.data r 1) then 1 else 0) +
  (if g.deliv (.data r 2) then 1 else 0) +
  (if g.deliv (.data r 3) then 1 else 0) +
  (if g.deliv (.get 1 r) then 1 else 0) +
  (if g.deliv (.get 3 r) then 1 else 0)

private def Ghost.metaDelivCount (g : Ghost) (r : Fin 4) : Nat :=
  (if g.deliv (.get 0 r) then 1 else 0) +
  (if g.deliv (.get 2 r) then 1 else 0)

private def Ghost.gridBarCount (g : Ghost) (r : Fin 4) : Nat :=
  (if 2 < g.mEmit r then 1 else 0) +
  (if 24 < g.mEmit r then 1 else 0) +
  (if 29 < g.mEmit r then 1 else 0) +
  (if 0 < g.pEmit r then 1 else 0) +
  (if 12 < g.pEmit r then 1 else 0) +
  (if 17 < g.pEmit r then 1 else 0)

private def Ghost.intraBarCount (g : Ghost) (n : Fin 2) : Nat :=
  (if 22 < g.mEmit (rankOf n 0) then 1 else 0) +
  (if 22 < g.mEmit (rankOf n 1) then 1 else 0)

private def Ghost.peBarCount (g : Ghost) : Nat :=
  (if 0 < g.mEmit 0 then 1 else 0) + (if 31 < g.mEmit 0 then 1 else 0) +
  (if 0 < g.mEmit 1 then 1 else 0) + (if 31 < g.mEmit 1 then 1 else 0) +
  (if 0 < g.mEmit 2 then 1 else 0) + (if 31 < g.mEmit 2 then 1 else 0) +
  (if 0 < g.mEmit 3 then 1 else 0) + (if 31 < g.mEmit 3 then 1 else 0)

/-- Full step-by-step invariant of `repairedLaunch reach p w` from a `ValidInit p init` state. -/
private structure RepInv (reach : ShmemReach) (p : Params) (w : CellWrites) (init : DistState)
    (g : Ghost) (s : Config Nat) : Prop where
  -- 1. Cursor alignment with ghost counters
  mBounds : ∀ r, g.mEmit r ≤ g.mSeg r ∧ g.mSeg r ≤ g.mEmit r + 1 ∧ g.mEmit r ≤ 33
  pBounds : ∀ r, g.pEmit r ≤ g.pSeg r ∧ g.pSeg r ≤ g.pEmit r + 1 ∧ g.pEmit r ≤ 19
  pcNone : ∀ a, agentRole a = none → s.pc a = none
  pcMeta : ∀ r,
    (g.mSeg r = g.mEmit r ∧ s.pc (metaCta r) = some (.ready (g.mEmit r))) ∨
    (g.mSeg r = g.mEmit r + 1 ∧ g.mEmit r < 33 ∧
      ∃ st, (repMetaPlan p r)[g.mEmit r]? = some st ∧
        s.pc (metaCta r) = some (.waiting st.emit [] (fun _ => g.mEmit r + 1))) ∨
    (g.mSeg r = 34 ∧ g.mEmit r = 33 ∧ s.pc (metaCta r) = none)
  pcPush : ∀ r,
    (g.pSeg r = g.pEmit r ∧ s.pc (pushCta r) = some (.ready (g.pEmit r))) ∨
    (g.pSeg r = g.pEmit r + 1 ∧ g.pEmit r < 19 ∧
      ∃ st, (repPushPlan p r)[g.pEmit r]? = some st ∧
        s.pc (pushCta r) = some (.waiting st.emit [] (fun _ => g.pEmit r + 1))) ∨
    (g.pSeg r = 20 ∧ g.pEmit r = 19 ∧ s.pc (pushCta r) = none)
  -- 2. Exact history positions & monotonicity
  mSegAt : ∀ r k, k < g.mSeg r → g.mSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.mSegIdx r k]? = some (.segment (metaCta r) R W) ∧
      ((k = 2 → R = buildMetaReads r ∧ W = buildMetaWrites r) ∧
       (k = 20 → R = computeOutMetaReads r ∧ W = computeOutMetaWrites r) ∧
       (k = 26 → R = { outSplitsCell r (rankOf 0 0), outOffCell r (rankOf 0 0), recvOffsetsCell r (rankOf 0 0) } ∧ W = ∅) ∧
       (k = 27 → R = { outSplitsCell r (rankOf 1 0), outOffCell r (rankOf 1 0), recvOffsetsCell r (rankOf 1 0) } ∧ W = ∅) ∧
       (k ≠ 2 → k ≠ 20 → k ≠ 26 → k ≠ 27 → R = ∅ ∧ W = ∅))
  mEmitAt : ∀ r k, k < g.mEmit r → g.mEmitIdx r k < s.history.length ∧
    ∃ st, (repMetaPlan p r)[k]? = some st ∧ s.history[g.mEmitIdx r k]? = some (.issued (metaCta r) st.emit)
  pSegAt : ∀ r k, k < g.pSeg r → g.pSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.pSegIdx r k]? = some (.segment (pushCta r) R W) ∧
      ((k = 2 → R = { inSplitsCell r (rankOf 0 0), inOffCell r (rankOf 0 0), perNodeOffCell r (rankOf 0 0) } ∧ W = ∅) ∧
       (k = 3 → R = { inSplitsCell r (rankOf 0 1), inOffCell r (rankOf 0 1), perNodeOffCell r (rankOf 0 1) } ∧ W = ∅) ∧
       (k = 7 → R = { inSplitsCell r (rankOf 1 0), inOffCell r (rankOf 1 0), perNodeOffCell r (rankOf 1 0) } ∧ W = ∅) ∧
       (k = 8 → R = { inSplitsCell r (rankOf 1 1), inOffCell r (rankOf 1 1), perNodeOffCell r (rankOf 1 1) } ∧ W = ∅) ∧
       (k = 14 → R = { outSplitsCell r (rankOf 0 1), outOffCell r (rankOf 0 1), recvOffsetsCell r (rankOf 0 1) } ∧ W = ∅) ∧
       (k = 15 → R = { outSplitsCell r (rankOf 1 1), outOffCell r (rankOf 1 1), recvOffsetsCell r (rankOf 1 1) } ∧ W = ∅) ∧
       (k ≠ 2 → k ≠ 3 → k ≠ 7 → k ≠ 8 → k ≠ 14 → k ≠ 15 → R = ∅ ∧ W = ∅))
  pEmitAt : ∀ r k, k < g.pEmit r → g.pEmitIdx r k < s.history.length ∧
    ∃ st, (repPushPlan p r)[k]? = some st ∧ s.history[g.pEmitIdx r k]? = some (.issued (pushCta r) st.emit)
  delivAt : ∀ tag, g.deliv tag = true →
    g.tagInit tag = true ∧ g.tagInitIdx tag < g.delivIdx tag ∧ g.delivIdx tag < s.history.length ∧
    s.history[g.delivIdx tag]? = some (.delivered tag.owner (tag.transfer p) (g.tagInitIdx tag))
  -- Program-order monotonicity of indices
  mSegEmitLt : ∀ r k, k < g.mEmit r → g.mSegIdx r k < g.mEmitIdx r k
  mEmitSegLt : ∀ r k, k + 1 < g.mSeg r → g.mEmitIdx r k < g.mSegIdx r (k + 1)
  pSegEmitLt : ∀ r k, k < g.pEmit r → g.pSegIdx r k < g.pEmitIdx r k
  pEmitSegLt : ∀ r k, k + 1 < g.pSeg r → g.pEmitIdx r k < g.pSegIdx r (k + 1)
  -- Exhaustive classification of every history entry (gives exact access/write uniqueness)
  histExhaust : ∀ i occ, s.history[i]? = some occ →
    (∃ r k, k < g.mSeg r ∧ i = g.mSegIdx r k) ∨
    (∃ r k, k < g.mEmit r ∧ i = g.mEmitIdx r k) ∨
    (∃ r k, k < g.pSeg r ∧ i = g.pSegIdx r k) ∨
    (∃ r k, k < g.pEmit r ∧ i = g.pEmitIdx r k) ∨
    (∃ tag, g.deliv tag = true ∧ i = g.delivIdx tag)
  -- 3. Pending transfer bijection with initiated-not-delivered TxTags
  pendingNodup : (s.pending.map Outstanding.start).Nodup
  pendingOfTag : ∀ tag, g.tagInit tag = true → g.deliv tag = false →
    ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧ o.start = g.tagInitIdx tag
  pendingToTag : ∀ o ∈ s.pending, ∃ tag : TxTag,
    g.tagInit tag = true ∧ g.deliv tag = false ∧
    o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧ o.start = g.tagInitIdx tag ∧
    (match tag with
      | .get s d => o.values = some ((List.range (p.count s d * p.H)).map (fun k => init.cell (p.sendDataCell s d k)))
      | _ => o.values = none)
  -- 4. Counter value equalities (QuietBalance + barriers)
  cntPushDeliv : ∀ r, Counter.value (repairedLaunch reach p w).initialCount s.trace (.delivered (pushCta r)) = g.pushDelivCount r
  cntMetaDeliv : ∀ r, Counter.value (repairedLaunch reach p w).initialCount s.trace (.delivered (metaCta r)) = g.metaDelivCount r
  cntGridBar : ∀ r, Counter.value (repairedLaunch reach p w).initialCount s.trace (gridBar r) = g.gridBarCount r
  cntIntraBar : ∀ n, Counter.value (repairedLaunch reach p w).initialCount s.trace (intraBar n) = g.intraBarCount n
  cntPeBar : Counter.value (repairedLaunch reach p w).initialCount s.trace peBar = g.peBarCount
  -- 5. The cross-agent causal ordering facts (append-only monotonic)
  ordGrid1 : ∀ r, 1 < g.pEmit r → 2 < g.mEmit r ∧ g.mEmitIdx r 2 < g.pEmitIdx r 1
  ordGrid2 : ∀ r, 13 < g.pEmit r → 24 < g.mEmit r ∧ g.mEmitIdx r 24 < g.pEmitIdx r 13
  ordIntra : ∀ (n : Fin 2) (a b : Fin 4), nodeOf a = n → nodeOf b = n → 23 < g.mEmit b →
    22 < g.mEmit a ∧ g.mEmitIdx a 22 < g.mEmitIdx b 23
  ordMetaSplit : ∀ d r : Fin 4, 12 + 2 * r.val < g.mEmit d →
    g.deliv (.split r d) = true ∧ g.delivIdx (.split r d) < g.mEmitIdx d (12 + 2 * r.val)
  ordMetaOffset : ∀ d r : Fin 4, 13 + 2 * r.val < g.mEmit d →
    g.deliv (.offset r d) = true ∧ g.delivIdx (.offset r d) < g.mEmitIdx d (13 + 2 * r.val)
  ordPushQuiet0 : ∀ s d : Fin 4, nodeOf d = 0 → 5 < g.pEmit s →
    g.deliv (.data s d) = true ∧ g.delivIdx (.data s d) < g.pEmitIdx s 5
  ordPushQuiet1 : ∀ s d : Fin 4, nodeOf d = 1 → 10 < g.pEmit s →
    g.deliv (.data s d) = true ∧ g.delivIdx (.data s d) < g.pEmitIdx s 10
  ordRelayWait : ∀ (rl : Fin 4) (sn : Fin 2), (if sn = 0 then 20 else 21) < g.mEmit rl →
    let s := rankOf sn (localRankOf rl)
    let sigStep := if nodeOf rl = 0 then 6 else 11
    sigStep < g.pEmit s ∧ g.pEmitIdx s sigStep < g.mEmitIdx rl (if sn = 0 then 20 else 21)
  -- 6. Memory value invariant (all 12 regions + exterior frame)
  memInSplits : ∀ r d, s.mem.cell (inSplitsCell r d) = .of .nat (p.count r d)
  memSendData : ∀ s0 d k, k < p.count s0 d * p.H → s.mem.cell (p.sendDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memPerNodeOff : ∀ r d, 2 < g.mSeg r → s.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d)
  memInOff : ∀ r d, 2 < g.mSeg r → s.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)
  memRecvSplits : ∀ d r, g.deliv (.split r d) = true → s.mem.cell (recvSplitsCell d r) = .of .nat (p.count r d)
  memRecvOffsets : ∀ d r, g.deliv (.offset r d) = true → s.mem.cell (recvOffsetsCell d r) = .of .nat (p.perNodeOffset r d)
  memOutSplits : ∀ d r, 20 < g.mSeg d → s.mem.cell (outSplitsCell d r) = .of .nat (p.count r d)
  memOutOff : ∀ d r, 20 < g.mSeg d → s.mem.cell (outOffCell d r) = .of .nat (p.recvOffset d r)
  memMetaSig : ∀ d r k, s.mem.cell (metaSigCell d r k) =
    .of .nat (if g.deliv (if k = 0 then .split r d else .offset r d) then 1 else 0)
  memRelaySig : ∀ relay sn, s.mem.cell (relaySigCell relay sn) =
    .of .nat (if g.relaySigEmitted relay sn then 1 else 0)
  memRelayData : ∀ s0 d k, k < p.count s0 d * p.H → g.deliv (.data s0 d) = true →
    s.mem.cell (p.relayDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memOutputData : ∀ s0 d k, k < p.count s0 d * p.H → g.deliv (.get s0 d) = true →
    s.mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memFrame : ∀ q, ¬ WrittenCell p q → s.mem.cell q = init.cell q

private theorem getElem?_append_old {α : Type} {xs : List α} {x : α} {i : Nat}
    (hi : i < xs.length) : (xs ++ [x])[i]? = xs[i]? :=
  List.getElem?_append_left hi

private theorem getElem?_append_new {α : Type} (xs : List α) (x : α) :
    (xs ++ [x])[xs.length]? = some x := by
  simp

private theorem counterValue_append_one (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem repInv_mEmitIdx_lt {reach p w init g s} (inv : RepInv reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (h12 : k₁ < k₂) (h2 : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ m ih =>
    have hmSeg : m + 1 < g.mSeg r := by have := (inv.mBounds r).1; omega
    have hstep : g.mEmitIdx r m < g.mEmitIdx r (m + 1) :=
      Nat.lt_trans (inv.mEmitSegLt r m hmSeg) (inv.mSegEmitLt r (m + 1) h2)
    by_cases hkm : k₁ = m
    · subst hkm; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem repInv_pEmitIdx_lt {reach p w init g s} (inv : RepInv reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (h12 : k₁ < k₂) (h2 : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ m ih =>
    have hmSeg : m + 1 < g.pSeg r := by have := (inv.pBounds r).1; omega
    have hstep : g.pEmitIdx r m < g.pEmitIdx r (m + 1) :=
      Nat.lt_trans (inv.pEmitSegLt r m hmSeg) (inv.pSegEmitLt r (m + 1) h2)
    by_cases hkm : k₁ = m
    · subst hkm; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem repInv_mSegIdx_lt {reach p w init g s} (inv : RepInv reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (h12 : k₁ < k₂) (h2 : k₂ < g.mSeg r) :
    g.mSegIdx r k₁ < g.mSegIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ m ih =>
    have hmEmit : m < g.mEmit r := by have := (inv.mBounds r).2.1; omega
    have hstep : g.mSegIdx r m < g.mSegIdx r (m + 1) :=
      Nat.lt_trans (inv.mSegEmitLt r m hmEmit) (inv.mEmitSegLt r m h2)
    by_cases hkm : k₁ = m
    · subst hkm; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem repInv_pSegIdx_lt {reach p w init g s} (inv : RepInv reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (h12 : k₁ < k₂) (h2 : k₂ < g.pSeg r) :
    g.pSegIdx r k₁ < g.pSegIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ m ih =>
    have hmEmit : m < g.pEmit r := by have := (inv.pBounds r).2.1; omega
    have hstep : g.pSegIdx r m < g.pSegIdx r (m + 1) :=
      Nat.lt_trans (inv.pSegEmitLt r m hmEmit) (inv.pEmitSegLt r m h2)
    by_cases hkm : k₁ = m
    · subst hkm; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem repInv_tagInitIdx_inj {reach p w init g s} (inv : RepInv reach p w init g s)
    {t₁ t₂ : TxTag} (h1 : g.tagInit t₁ = true) (h2 : g.tagInit t₂ = true)
    (heq : g.tagInitIdx t₁ = g.tagInitIdx t₂) : t₁ = t₂ := by
  unfold Ghost.tagInit at h1 h2
  unfold Ghost.tagInitIdx at heq
  simp only [decide_eq_true_eq] at h1 h2
  cases hm1 : t₁.isMeta <;> cases hm2 : t₂.isMeta <;> simp only [hm1, hm2, ↓reduceIte, Bool.false_eq_true] at h1 h2 heq
  · obtain ⟨_, st1, _, hat1⟩ := inv.pEmitAt t₁.rank t₁.initStep h1
    obtain ⟨_, st2, _, hat2⟩ := inv.pEmitAt t₂.rank t₂.initStep h2
    rw [heq] at hat1; rw [hat1] at hat2
    have hown : pushCta t₁.rank = pushCta t₂.rank := (Occurrence.issued.inj (Option.some.inj hat2)).1
    have hr : t₁.rank = t₂.rank := by
      simp only [pushCta, Agent.cta.injEq, Cta.mk.injEq] at hown; exact Fin.ext hown.1
    have hk : t₁.initStep = t₂.initStep := by
      rw [hr] at h1 heq
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · exact Nat.ne_of_lt (repInv_pEmitIdx_lt inv hlt h2) heq
      · exact Nat.ne_of_gt (repInv_pEmitIdx_lt inv hgt h1) heq
    exact TxTag.key_inj (hm1.trans hm2.symm) hr hk
  · obtain ⟨_, _, _, hat1⟩ := inv.pEmitAt t₁.rank t₁.initStep h1
    obtain ⟨_, _, _, hat2⟩ := inv.mEmitAt t₂.rank t₂.initStep h2
    rw [heq] at hat1; rw [hat1] at hat2
    have hown : pushCta t₁.rank = metaCta t₂.rank := (Occurrence.issued.inj (Option.some.inj hat2)).1
    simp [pushCta, metaCta] at hown
  · obtain ⟨_, _, _, hat1⟩ := inv.mEmitAt t₁.rank t₁.initStep h1
    obtain ⟨_, _, _, hat2⟩ := inv.pEmitAt t₂.rank t₂.initStep h2
    rw [heq] at hat1; rw [hat1] at hat2
    have hown : metaCta t₁.rank = pushCta t₂.rank := (Occurrence.issued.inj (Option.some.inj hat2)).1
    simp [pushCta, metaCta] at hown
  · obtain ⟨_, st1, _, hat1⟩ := inv.mEmitAt t₁.rank t₁.initStep h1
    obtain ⟨_, st2, _, hat2⟩ := inv.mEmitAt t₂.rank t₂.initStep h2
    rw [heq] at hat1; rw [hat1] at hat2
    have hown : metaCta t₁.rank = metaCta t₂.rank := (Occurrence.issued.inj (Option.some.inj hat2)).1
    have hr : t₁.rank = t₂.rank := by
      simp only [metaCta, Agent.cta.injEq, Cta.mk.injEq] at hown; exact Fin.ext hown.1
    have hk : t₁.initStep = t₂.initStep := by
      rw [hr] at h1 heq
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · exact Nat.ne_of_lt (repInv_mEmitIdx_lt inv hlt h2) heq
      · exact Nat.ne_of_gt (repInv_mEmitIdx_lt inv hgt h1) heq
    exact TxTag.key_inj (hm1.trans hm2.symm) hr hk

private theorem repInv_deliv_false_of_not_init {reach p w init g s} (inv : RepInv reach p w init g s)
    {tag : TxTag} (hni : g.tagInit tag = false) : g.deliv tag = false := by
  cases hd : g.deliv tag with
  | false => rfl
  | true =>
    have := (inv.delivAt tag hd).1
    rw [hni] at this; cases this

private theorem repInv_tagInitIdx_lt_len {reach p w init g s} (inv : RepInv reach p w init g s)
    {tag : TxTag} (hi : g.tagInit tag = true) : g.tagInitIdx tag < s.history.length := by
  unfold Ghost.tagInit at hi; simp only [decide_eq_true_eq] at hi
  unfold Ghost.tagInitIdx
  cases hm : tag.isMeta <;> simp only [hm, ↓reduceIte, Bool.false_eq_true] at hi ⊢
  · exact (inv.pEmitAt tag.rank tag.initStep hi).1
  · exact (inv.mEmitAt tag.rank tag.initStep hi).1

private theorem repInv_init (reach : ShmemReach) (p : Params) (w : CellWrites)
    {init : DistState} (hinit : ValidInit p init) :
    RepInv reach p w init Ghost.init ((repairedLaunch reach p w).initial init) where
  mBounds _ := by simp [Ghost.init]
  pBounds _ := by simp [Ghost.init]
  pcNone a ha := by simp [Launch.initial, repairedLaunch, d3Launch, ha]
  pcMeta r := Or.inl ⟨rfl, by simp [Launch.initial, repairedLaunch, d3Launch, Ghost.init]⟩
  pcPush r := Or.inl ⟨rfl, by simp [Launch.initial, repairedLaunch, d3Launch, Ghost.init]⟩
  mSegAt _ _ h := by simp [Ghost.init] at h
  mEmitAt _ _ h := by simp [Ghost.init] at h
  pSegAt _ _ h := by simp [Ghost.init] at h
  pEmitAt _ _ h := by simp [Ghost.init] at h
  delivAt _ h := by simp [Ghost.init] at h
  mSegEmitLt _ _ h := by simp [Ghost.init] at h
  mEmitSegLt _ _ h := by simp [Ghost.init] at h
  pSegEmitLt _ _ h := by simp [Ghost.init] at h
  pEmitSegLt _ _ h := by simp [Ghost.init] at h
  histExhaust _ _ h := by simp [Launch.initial] at h
  pendingNodup := by simp [Launch.initial]
  pendingOfTag tag h := by
    unfold Ghost.tagInit at h; simp [Ghost.init] at h
  pendingToTag _ h := by simp [Launch.initial] at h
  cntPushDeliv _ := rfl
  cntMetaDeliv _ := rfl
  cntGridBar _ := rfl
  cntIntraBar _ := rfl
  cntPeBar := rfl
  ordGrid1 _ h := by simp [Ghost.init] at h
  ordGrid2 _ h := by simp [Ghost.init] at h
  ordIntra _ _ _ _ _ h := by simp [Ghost.init] at h
  ordMetaSplit _ _ h := by simp [Ghost.init] at h
  ordMetaOffset _ _ h := by simp [Ghost.init] at h
  ordPushQuiet0 _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet1 _ _ _ h := by simp [Ghost.init] at h
  ordRelayWait _ _ h := by simp [Ghost.init] at h
  memInSplits r d := hinit.1 r d
  memSendData _ _ _ _ := rfl
  memPerNodeOff _ _ h := by simp [Ghost.init] at h
  memInOff _ _ h := by simp [Ghost.init] at h
  memRecvSplits _ _ h := by simp [Ghost.init] at h
  memRecvOffsets _ _ h := by simp [Ghost.init] at h
  memOutSplits _ _ h := by simp [Ghost.init] at h
  memOutOff _ _ h := by simp [Ghost.init] at h
  memMetaSig d r k := hinit.2.1 d r k
  memRelaySig relay sn := by
    change init.cell (relaySigCell relay sn) = .of .nat 0
    exact hinit.2.2 relay sn
  memRelayData _ _ _ _ h := by simp [Ghost.init] at h
  memOutputData _ _ _ _ h := by simp [Ghost.init] at h
  memFrame _ _ := rfl

private theorem repMetaPlan_seg_spec (reach : ShmemReach) (p : Params) (r : Fin 4) (k : Nat) (σ : DistState) :
    let seg := ((repairedLaunch reach p w).program (metaCta r)).segment k
    (k = 2 → seg = buildMetaSeg r) ∧
    (k = 20 → seg = computeOutMetaSeg r) ∧
    (k = 26 → seg = readMetaForPullSeg r (rankOf 0 0)) ∧
    (k = 27 → seg = readMetaForPullSeg r (rankOf 1 0)) ∧
    (k ≠ 2 → k ≠ 20 → k ≠ 26 → k ≠ 27 → seg = idleSeg (metaCta r)) := by
  dsimp only [repairedLaunch, d3Launch]
  have hpl : planOf true true p (metaCta r) true = repMetaPlan p r := by simp [planOf]
  rw [hpl]
  by_cases hlt : k < 33
  · interval_cases k <;> simp [repMetaPlan, metaPlan, mkStep]
  · have hnone : (repMetaPlan p r)[k]? = none :=
      List.getElem?_eq_none (by simpa [repMetaPlan_length] using Nat.le_of_not_lt hlt)
    rw [hnone]
    refine ⟨by omega, by omega, by omega, by omega, fun _ _ _ _ => rfl⟩

private theorem repPushPlan_seg_spec (reach : ShmemReach) (p : Params) (r : Fin 4) (k : Nat) :
    let seg := ((repairedLaunch reach p w).program (pushCta r)).segment k
    (k = 2 → seg = readMetaForPushSeg r (rankOf 0 0)) ∧
    (k = 3 → seg = readMetaForPushSeg r (rankOf 0 1)) ∧
    (k = 7 → seg = readMetaForPushSeg r (rankOf 1 0)) ∧
    (k = 8 → seg = readMetaForPushSeg r (rankOf 1 1)) ∧
    (k = 14 → seg = readMetaForPullSeg r (rankOf 0 1)) ∧
    (k = 15 → seg = readMetaForPullSeg r (rankOf 1 1)) ∧
    (k ≠ 2 → k ≠ 3 → k ≠ 7 → k ≠ 8 → k ≠ 14 → k ≠ 15 → seg = idleSeg (pushCta r)) := by
  dsimp only [repairedLaunch, d3Launch]
  have hpl : planOf true true p (pushCta r) true = repPushPlan p r := by simp [planOf]
  rw [hpl]
  by_cases hlt : k < 19
  · interval_cases k <;> simp [repPushPlan, pushPlan, mkStep]
  · have hnone : (repPushPlan p r)[k]? = none :=
      List.getElem?_eq_none (by simpa [repPushPlan_length] using Nat.le_of_not_lt hlt)
    rw [hnone]
    refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, fun _ _ _ _ _ _ => rfl⟩

private theorem or5_5 {A B C D E : Prop} (h : E) : A ∨ B ∨ C ∨ D ∨ E :=
  let h1 : D ∨ E := Or.inr h
  let h2 : C ∨ D ∨ E := Or.inr h1
  let h3 : B ∨ C ∨ D ∨ E := Or.inr h2
  Or.inr h3

private theorem mem_writtenCell_of_buildMeta (p : Params) (r : Fin 4) {q : Addr}
    (hq : q ∈ buildMetaWrites r) : WrittenCell p q := by
  rcases hq with ⟨d, rfl | rfl⟩
  · exact Or.inl ⟨r, d, Or.inl rfl⟩
  · exact Or.inl ⟨r, d, Or.inr (Or.inl rfl)⟩

private theorem mem_writtenCell_of_computeOutMeta (p : Params) (r : Fin 4) {q : Addr}
    (hq : q ∈ computeOutMetaWrites r) : WrittenCell p q := by
  rcases hq with ⟨s, rfl | rfl⟩
  · exact Or.inl ⟨r, s, by tauto⟩
  · exact Or.inl ⟨r, s, by tauto⟩

private theorem repInv_step_segment {reach p w init g s a pc seg mem}
    (inv : RepInv reach p w init g s)
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((repairedLaunch reach p w).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    ∃ g', RepInv reach p w init g' { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a ((((repairedLaunch reach p w).program a).next pc s.mem).cursor) } := by
  cases hr : agentRole a with
  | none =>
    have := inv.pcNone a hr; rw [atPC] at this; cases this
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · -- pushCta r
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hpc : g.pSeg r = g.pEmit r ∧ pc = g.pEmit r := by
        rcases inv.pcPush r with ⟨h1, h2⟩ | ⟨_, _, _, _, h2⟩ | ⟨_, _, h2⟩
        · rw [atPC] at h2; cases h2; exact ⟨h1, rfl⟩
        · rw [atPC] at h2; cases h2
        · rw [atPC] at h2; cases h2
      rcases hpc with ⟨hpEq, rfl⟩
      have hspec := repPushPlan_seg_spec (w := w) reach p r (g.pEmit r)
      have hmemEq : mem = s.mem := by
        rw [code] at success
        by_cases h2 : g.pEmit r = 2
        · rw [hspec.1 h2] at success; cases success; rfl
        by_cases h3 : g.pEmit r = 3
        · rw [hspec.2.1 h3] at success; cases success; rfl
        by_cases h7 : g.pEmit r = 7
        · rw [hspec.2.2.1 h7] at success; cases success; rfl
        by_cases h8 : g.pEmit r = 8
        · rw [hspec.2.2.2.1 h8] at success; cases success; rfl
        by_cases h14 : g.pEmit r = 14
        · rw [hspec.2.2.2.2.1 h14] at success; cases success; rfl
        by_cases h15 : g.pEmit r = 15
        · rw [hspec.2.2.2.2.2.1 h15] at success; cases success; rfl
        rw [hspec.2.2.2.2.2.2 h2 h3 h7 h8 h14 h15] at success; cases success; rfl
      subst hmemEq
      let g' : Ghost := { g with
        pSeg := Function.update g.pSeg r (g.pEmit r + 1)
        pSegIdx := Function.update g.pSegIdx r (Function.update (g.pSegIdx r) (g.pEmit r) s.history.length) }
      refine ⟨g', ?_⟩
      have htr : Machine.trace { s with
          history := s.history ++ [.segment (pushCta r) (seg.reads s.mem) (seg.writes s.mem)] } = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine
        { mBounds := inv.mBounds
          pBounds := fun r' => by
            dsimp [g']; by_cases h : r' = r
            · subst h; simp only [Function.update_self]; have := (inv.pBounds r').2.2; omega
            · simp only [Function.update_of_ne h]; exact inv.pBounds r'
          pcNone := fun b hb => by
            have hne : b ≠ pushCta r := by rintro rfl; simp at hb
            simp [Function.update_of_ne hne, inv.pcNone b hb]
          pcMeta := fun r' => by
            have hne : metaCta r' ≠ pushCta r := by simp [metaCta, pushCta]
            simpa [g', Function.update_of_ne hne] using inv.pcMeta r'
          pcPush := fun r' => by
            dsimp [g']; by_cases h : r' = r
            · subst h
              simp only [Function.update_self, repairedLaunch, d3Launch, planOf, agentRole_pushCta,
                Bool.false_eq_true, ↓reduceIte]
              have hle := (inv.pBounds r').2.2
              by_cases hlt : g.pEmit r' < 19
              · right; left
                have hlen : g.pEmit r' < (repPushPlan p r').length := by simpa [repPushPlan_length] using hlt
                refine ⟨trivial, hlt, (repPushPlan p r')[g.pEmit r'], List.getElem?_eq_getElem hlen, ?_⟩
                simp [List.getElem?_eq_getElem hlen, Next.cursor]
              · right; right
                have heq19 : g.pEmit r' = 19 := by omega
                have hnone : (repPushPlan p r')[19]? = none := by
                  rw [List.getElem?_eq_none_iff]; simp [repPushPlan_length]
                simp [heq19, hnone, Next.cursor]
            · simp only [Function.update_of_ne h]
              have hne : pushCta r' ≠ pushCta r := by
                intro heq; simp [pushCta] at heq; exact h (Fin.ext heq)
              simpa [Function.update_of_ne hne] using inv.pcPush r'
          mSegAt := fun r' k hk => by
            obtain ⟨hlt, R, W, hat, hspec'⟩ := inv.mSegAt r' k hk
            exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hspec'⟩
          mEmitAt := fun r' k hk => by
            obtain ⟨hlt, st, hst, hat⟩ := inv.mEmitAt r' k hk
            exact ⟨Nat.lt_trans hlt (by simp), st, hst, by rw [getElem?_append_old hlt]; exact hat⟩
          pSegAt := fun r' k hk => by
            dsimp [g'] at hk ⊢
            by_cases h : r' = r
            · subst h; simp only [Function.update_self] at hk ⊢
              by_cases hkEq : k = g.pEmit r'
              · subst hkEq; simp only [Function.update_self]
                refine ⟨by simp, seg.reads s.mem, seg.writes s.mem, getElem?_append_new _ _, ?_⟩
                rw [code]
                refine ⟨fun h2 => by rw [hspec.1 h2]; simp [readMetaForPushSeg, readOnlySeg],
                        fun h3 => by rw [hspec.2.1 h3]; simp [readMetaForPushSeg, readOnlySeg],
                        fun h7 => by rw [hspec.2.2.1 h7]; simp [readMetaForPushSeg, readOnlySeg],
                        fun h8 => by rw [hspec.2.2.2.1 h8]; simp [readMetaForPushSeg, readOnlySeg],
                        fun h14 => by rw [hspec.2.2.2.2.1 h14]; simp [readMetaForPullSeg, readOnlySeg],
                        fun h15 => by rw [hspec.2.2.2.2.2.1 h15]; simp [readMetaForPullSeg, readOnlySeg],
                        fun h2 h3 h7 h8 h14 h15 => by rw [hspec.2.2.2.2.2.2 h2 h3 h7 h8 h14 h15]; exact ⟨rfl, rfl⟩⟩
              · simp only [Function.update_of_ne hkEq]
                have hkOld : k < g.pSeg r' := by omega
                obtain ⟨hlt, R, W, hat, hspec'⟩ := inv.pSegAt r' k hkOld
                exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hspec'⟩
            · simp only [Function.update_of_ne h] at hk ⊢
              obtain ⟨hlt, R, W, hat, hspec'⟩ := inv.pSegAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hspec'⟩
          pEmitAt := fun r' k hk => by
            obtain ⟨hlt, st, hst, hat⟩ := inv.pEmitAt r' k hk
            exact ⟨Nat.lt_trans hlt (by simp), st, hst, by rw [getElem?_append_old hlt]; exact hat⟩
          delivAt := fun tag hd => by
            obtain ⟨hi, h1, h2, hat⟩ := inv.delivAt tag hd
            exact ⟨hi, h1, Nat.lt_trans h2 (by simp), by rw [getElem?_append_old h2]; exact hat⟩
          mSegEmitLt := inv.mSegEmitLt
          mEmitSegLt := inv.mEmitSegLt
          pSegEmitLt := fun r' k hk => by
            dsimp [g']; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_of_ne (Nat.ne_of_lt hk)]
              exact inv.pSegEmitLt r' k hk
            · rw [Function.update_of_ne h]; exact inv.pSegEmitLt r' k hk
          pEmitSegLt := fun r' k hk => by
            dsimp [g'] at hk ⊢; by_cases h : r' = r
            · subst h; simp only [Function.update_self] at hk ⊢
              by_cases hkeq : k + 1 = g.pEmit r'
              · rw [hkeq, Function.update_self]
                exact (inv.pEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkeq]
                exact inv.pEmitSegLt r' k (by omega)
            · simp only [Function.update_of_ne h] at hk ⊢; exact inv.pEmitSegLt r' k hk
          histExhaust := fun i occ hi => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hi
              rcases inv.histExhaust i occ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
              · exact Or.inl ⟨r', k, hk, rfl⟩
              · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
              · right; right; left; refine ⟨r', k, ?_, ?_⟩
                · dsimp [g']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h, hk]
                · dsimp [g']; by_cases h : r' = r
                  · subst h; simp [Function.update_of_ne (by omega : k ≠ g.pEmit r')]
                  · simp [h]
              · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
              · exact or5_5 ⟨tag, hd, rfl⟩
            · have hiEq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
              subst hiEq
              right; right; left
              exact ⟨r, g.pEmit r, by simp [g'], by simp [g']⟩
          pendingNodup := inv.pendingNodup
          pendingOfTag := inv.pendingOfTag
          pendingToTag := inv.pendingToTag
          cntPushDeliv := fun r' => by rw [htr]; exact inv.cntPushDeliv r'
          cntMetaDeliv := fun r' => by rw [htr]; exact inv.cntMetaDeliv r'
          cntGridBar := fun r' => by rw [htr]; exact inv.cntGridBar r'
          cntIntraBar := fun n => by rw [htr]; exact inv.cntIntraBar n
          cntPeBar := by rw [htr]; exact inv.cntPeBar
          ordGrid1 := inv.ordGrid1
          ordGrid2 := inv.ordGrid2
          ordIntra := inv.ordIntra
          ordMetaSplit := inv.ordMetaSplit
          ordMetaOffset := inv.ordMetaOffset
          ordPushQuiet0 := inv.ordPushQuiet0
          ordPushQuiet1 := inv.ordPushQuiet1
          ordRelayWait := inv.ordRelayWait
          memInSplits := inv.memInSplits
          memSendData := inv.memSendData
          memPerNodeOff := inv.memPerNodeOff
          memInOff := inv.memInOff
          memRecvSplits := inv.memRecvSplits
          memRecvOffsets := inv.memRecvOffsets
          memOutSplits := inv.memOutSplits
          memOutOff := inv.memOutOff
          memMetaSig := inv.memMetaSig
          memRelaySig := inv.memRelaySig
          memRelayData := inv.memRelayData
          memOutputData := inv.memOutputData
          memFrame := inv.memFrame }
    · -- metaCta r
      simp only [↓reduceIte] at ha; subst ha
      have hpc : g.mSeg r = g.mEmit r ∧ pc = g.mEmit r := by
        rcases inv.pcMeta r with ⟨h1, h2⟩ | ⟨_, _, _, _, h2⟩ | ⟨_, _, h2⟩
        · rw [atPC] at h2; cases h2; exact ⟨h1, rfl⟩
        · rw [atPC] at h2; cases h2
        · rw [atPC] at h2; cases h2
      rcases hpc with ⟨hmEq, rfl⟩
      have hspec := repMetaPlan_seg_spec (w := w) reach p r (g.mEmit r) s.mem
      let g' : Ghost := { g with
        mSeg := Function.update g.mSeg r (g.mEmit r + 1)
        mSegIdx := Function.update g.mSegIdx r (Function.update (g.mSegIdx r) (g.mEmit r) s.history.length) }
      refine ⟨g', ?_⟩
      have htr : Machine.trace { s with
          mem := mem
          history := s.history ++ [.segment (metaCta r) (seg.reads s.mem) (seg.writes s.mem)] } = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hmemOther : ∀ q,
          (g.mEmit r = 2 → q ∉ buildMetaWrites r) →
          (g.mEmit r = 20 → q ∉ computeOutMetaWrites r) →
          mem.cell q = s.mem.cell q := by
        intro q hnb hnc
        rw [code] at success
        by_cases h2 : g.mEmit r = 2
        · rw [hspec.1 h2] at success; cases success; exact buildMetaState_frame r s.mem (hnb h2)
        by_cases h20 : g.mEmit r = 20
        · rw [hspec.2.1 h20] at success; cases success; exact computeOutMetaState_frame r s.mem (hnc h20)
        by_cases h26 : g.mEmit r = 26
        · rw [hspec.2.2.1 h26] at success; cases success; rfl
        by_cases h27 : g.mEmit r = 27
        · rw [hspec.2.2.2.1 h27] at success; cases success; rfl
        rw [hspec.2.2.2.2 h2 h20 h26 h27] at success; cases success; rfl
      refine
        { mBounds := fun r' => by
            dsimp [g']; by_cases h : r' = r
            · subst h; simp only [Function.update_self]; have := (inv.mBounds r').2.2; omega
            · simp only [Function.update_of_ne h]; exact inv.mBounds r'
          pBounds := inv.pBounds
          pcNone := fun b hb => by
            have hne : b ≠ metaCta r := by rintro rfl; simp at hb
            simp [Function.update_of_ne hne, inv.pcNone b hb]
          pcMeta := fun r' => by
            dsimp [g']; by_cases h : r' = r
            · subst h
              simp only [Function.update_self, repairedLaunch, d3Launch, planOf, agentRole_metaCta, ↓reduceIte]
              have hle := (inv.mBounds r').2.2
              by_cases hlt : g.mEmit r' < 33
              · right; left
                have hlen : g.mEmit r' < (repMetaPlan p r').length := by simpa [repMetaPlan_length] using hlt
                refine ⟨trivial, hlt, (repMetaPlan p r')[g.mEmit r'], List.getElem?_eq_getElem hlen, ?_⟩
                simp [List.getElem?_eq_getElem hlen, Next.cursor]
              · right; right
                have heq33 : g.mEmit r' = 33 := by omega
                have hnone : (repMetaPlan p r')[33]? = none := by
                  rw [List.getElem?_eq_none_iff]; simp [repMetaPlan_length]
                simp [heq33, hnone, Next.cursor]
            · simp only [Function.update_of_ne h]
              have hne : metaCta r' ≠ metaCta r := by
                intro heq; simp [metaCta] at heq; exact h (Fin.ext heq)
              simpa [Function.update_of_ne hne] using inv.pcMeta r'
          pcPush := fun r' => by
            have hne : pushCta r' ≠ metaCta r := by simp [metaCta, pushCta]
            simpa [g', Function.update_of_ne hne] using inv.pcPush r'
          mSegAt := fun r' k hk => by
            dsimp [g'] at hk ⊢
            by_cases h : r' = r
            · subst h; simp only [Function.update_self] at hk ⊢
              by_cases hkEq : k = g.mEmit r'
              · subst hkEq; simp only [Function.update_self]
                refine ⟨by simp, seg.reads s.mem, seg.writes s.mem, getElem?_append_new _ _, ?_⟩
                rw [code]
                refine ⟨fun h2 => by rw [hspec.1 h2]; exact ⟨rfl, rfl⟩,
                        fun h20 => by rw [hspec.2.1 h20]; exact ⟨rfl, rfl⟩,
                        fun h26 => by rw [hspec.2.2.1 h26]; simp [readMetaForPullSeg, readOnlySeg],
                        fun h27 => by rw [hspec.2.2.2.1 h27]; simp [readMetaForPullSeg, readOnlySeg],
                        fun h2 h20 h26 h27 => by rw [hspec.2.2.2.2 h2 h20 h26 h27]; exact ⟨rfl, rfl⟩⟩
              · simp only [Function.update_of_ne hkEq]
                have hkOld : k < g.mSeg r' := by omega
                obtain ⟨hlt, R, W, hat, hspec'⟩ := inv.mSegAt r' k hkOld
                exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hspec'⟩
            · simp only [Function.update_of_ne h] at hk ⊢
              obtain ⟨hlt, R, W, hat, hspec'⟩ := inv.mSegAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hspec'⟩
          mEmitAt := fun r' k hk => by
            obtain ⟨hlt, st, hst, hat⟩ := inv.mEmitAt r' k hk
            exact ⟨Nat.lt_trans hlt (by simp), st, hst, by rw [getElem?_append_old hlt]; exact hat⟩
          pSegAt := fun r' k hk => by
            obtain ⟨hlt, R, W, hat, hspec'⟩ := inv.pSegAt r' k hk
            exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hspec'⟩
          pEmitAt := fun r' k hk => by
            obtain ⟨hlt, st, hst, hat⟩ := inv.pEmitAt r' k hk
            exact ⟨Nat.lt_trans hlt (by simp), st, hst, by rw [getElem?_append_old hlt]; exact hat⟩
          delivAt := fun tag hd => by
            obtain ⟨hi, h1, h2, hat⟩ := inv.delivAt tag hd
            exact ⟨hi, h1, Nat.lt_trans h2 (by simp), by rw [getElem?_append_old h2]; exact hat⟩
          mSegEmitLt := fun r' k hk => by
            dsimp [g']; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_of_ne (Nat.ne_of_lt hk)]
              exact inv.mSegEmitLt r' k hk
            · rw [Function.update_of_ne h]; exact inv.mSegEmitLt r' k hk
          mEmitSegLt := fun r' k hk => by
            dsimp [g'] at hk ⊢; by_cases h : r' = r
            · subst h; simp only [Function.update_self] at hk ⊢
              by_cases hkeq : k + 1 = g.mEmit r'
              · rw [hkeq, Function.update_self]
                exact (inv.mEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkeq]
                exact inv.mEmitSegLt r' k (by omega)
            · simp only [Function.update_of_ne h] at hk ⊢; exact inv.mEmitSegLt r' k hk
          pSegEmitLt := inv.pSegEmitLt
          pEmitSegLt := inv.pEmitSegLt
          histExhaust := fun i occ hi => by
            by_cases hlt : i < s.history.length
            · rw [getElem?_append_old hlt] at hi
              rcases inv.histExhaust i occ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
              · left; refine ⟨r', k, ?_, ?_⟩
                · dsimp [g']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h, hk]
                · dsimp [g']; by_cases h : r' = r
                  · subst h; simp [Function.update_of_ne (by omega : k ≠ g.mEmit r')]
                  · simp [h]
              · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
              · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
              · exact or5_5 ⟨tag, hd, rfl⟩
            · have hiEq : i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
              subst hiEq
              left
              exact ⟨r, g.mEmit r, by simp [g'], by simp [g']⟩
          pendingNodup := inv.pendingNodup
          pendingOfTag := inv.pendingOfTag
          pendingToTag := inv.pendingToTag
          cntPushDeliv := fun r' => by rw [htr]; exact inv.cntPushDeliv r'
          cntMetaDeliv := fun r' => by rw [htr]; exact inv.cntMetaDeliv r'
          cntGridBar := fun r' => by rw [htr]; exact inv.cntGridBar r'
          cntIntraBar := fun n => by rw [htr]; exact inv.cntIntraBar n
          cntPeBar := by rw [htr]; exact inv.cntPeBar
          ordGrid1 := inv.ordGrid1
          ordGrid2 := inv.ordGrid2
          ordIntra := inv.ordIntra
          ordMetaSplit := inv.ordMetaSplit
          ordMetaOffset := inv.ordMetaOffset
          ordPushQuiet0 := inv.ordPushQuiet0
          ordPushQuiet1 := inv.ordPushQuiet1
          ordRelayWait := inv.ordRelayWait
          memInSplits := fun r' d => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [inSplitsCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [inSplitsCell, outSplitsCell, outOffCell] at h)]
            exact inv.memInSplits r' d
          memSendData := fun s0 d k hk => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [Params.sendDataCell, inputCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [Params.sendDataCell, inputCell, outSplitsCell, outOffCell] at h)]
            exact inv.memSendData s0 d k hk
          memPerNodeOff := fun r' d hgt => by
            dsimp [g'] at hgt
            by_cases h2 : g.mEmit r = 2 ∧ r' = r
            · obtain ⟨heq2, rfl⟩ := h2
              rw [code, hspec.1 heq2] at success; cases success
              exact buildMetaState_perNodeOff p r' d s.mem (inv.memInSplits r')
            · rw [hmemOther _ (fun heq2 ⟨_, h⟩ => by
                  rcases h with h | h <;> simp [perNodeOffCell, inOffCell] at h
                  exact h2 ⟨heq2, Fin.ext h.1⟩)
                (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [perNodeOffCell, outSplitsCell, outOffCell] at h)]
              apply inv.memPerNodeOff r' d
              by_cases hr' : r' = r
              · subst hr'; simp only [Function.update_self] at hgt; omega
              · simp only [Function.update_of_ne hr'] at hgt; exact hgt
          memInOff := fun r' d hgt => by
            dsimp [g'] at hgt
            by_cases h2 : g.mEmit r = 2 ∧ r' = r
            · obtain ⟨heq2, rfl⟩ := h2
              rw [code, hspec.1 heq2] at success; cases success
              exact buildMetaState_inOff p r' d s.mem (inv.memInSplits r')
            · rw [hmemOther _ (fun heq2 ⟨_, h⟩ => by
                  rcases h with h | h <;> simp [perNodeOffCell, inOffCell] at h
                  exact h2 ⟨heq2, Fin.ext h.1⟩)
                (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [inOffCell, outSplitsCell, outOffCell] at h)]
              apply inv.memInOff r' d
              by_cases hr' : r' = r
              · subst hr'; simp only [Function.update_self] at hgt; omega
              · simp only [Function.update_of_ne hr'] at hgt; exact hgt
          memRecvSplits := fun d r' hd => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [recvSplitsCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [recvSplitsCell, outSplitsCell, outOffCell] at h)]
            exact inv.memRecvSplits d r' hd
          memRecvOffsets := fun d r' hd => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [recvOffsetsCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [recvOffsetsCell, outSplitsCell, outOffCell] at h)]
            exact inv.memRecvOffsets d r' hd
          memOutSplits := fun d r' hgt => by
            dsimp [g'] at hgt
            by_cases h20 : g.mEmit r = 20 ∧ d = r
            · obtain ⟨heq20, rfl⟩ := h20
              rw [code, hspec.2.1 heq20] at success; cases success
              have hrecv : ∀ k : Fin 4, s.mem.cell (recvSplitsCell d k) = .of .nat (p.count k d) := fun k =>
                inv.memRecvSplits d k (inv.ordMetaSplit d k (by omega)).1
              exact computeOutMetaState_outSplits p d r' s.mem hrecv
            · rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [outSplitsCell, perNodeOffCell, inOffCell] at h)
                (fun heq20 ⟨_, h⟩ => by
                  rcases h with h | h <;> simp [outSplitsCell, outOffCell] at h
                  exact h20 ⟨heq20, Fin.ext h.1⟩)]
              apply inv.memOutSplits d r'
              by_cases hd : d = r
              · subst hd; simp only [Function.update_self] at hgt; omega
              · simp only [Function.update_of_ne hd] at hgt; exact hgt
          memOutOff := fun d r' hgt => by
            dsimp [g'] at hgt
            by_cases h20 : g.mEmit r = 20 ∧ d = r
            · obtain ⟨heq20, rfl⟩ := h20
              rw [code, hspec.2.1 heq20] at success; cases success
              have hrecv : ∀ k : Fin 4, s.mem.cell (recvSplitsCell d k) = .of .nat (p.count k d) := fun k =>
                inv.memRecvSplits d k (inv.ordMetaSplit d k (by omega)).1
              exact computeOutMetaState_outOff p d r' s.mem hrecv
            · rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [outOffCell, perNodeOffCell, inOffCell] at h)
                (fun heq20 ⟨_, h⟩ => by
                  rcases h with h | h <;> simp [outSplitsCell, outOffCell] at h
                  exact h20 ⟨heq20, Fin.ext h.1⟩)]
              apply inv.memOutOff d r'
              by_cases hd : d = r
              · subst hd; simp only [Function.update_self] at hgt; omega
              · simp only [Function.update_of_ne hd] at hgt; exact hgt
          memMetaSig := fun d r' k => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [metaSigCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [metaSigCell, outSplitsCell, outOffCell] at h)]
            exact inv.memMetaSig d r' k
          memRelaySig := fun relay sn => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [relaySigCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [relaySigCell, outSplitsCell, outOffCell] at h)]
            exact inv.memRelaySig relay sn
          memRelayData := fun s0 d k hk hd => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [Params.relayDataCell, relayCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell] at h)]
            exact inv.memRelayData s0 d k hk hd
          memOutputData := fun s0 d k hk hd => by
            rw [hmemOther _ (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [Params.outputDataCell, outputCell, perNodeOffCell, inOffCell] at h)
              (fun _ ⟨_, h⟩ => by rcases h with h | h <;> simp [Params.outputDataCell, outputCell, outSplitsCell, outOffCell] at h)]
            exact inv.memOutputData s0 d k hk hd
          memFrame := fun q hnw => by
            rw [hmemOther q (fun _ h => hnw (mem_writtenCell_of_buildMeta p r h))
              (fun _ h => hnw (mem_writtenCell_of_computeOutMeta p r h))]
            exact inv.memFrame q hnw }

private theorem metaPlan_fire_init_of_tag (p : Params) (r : Fin 4) {k : Nat}
    {st : PlanStep} (hst : (repMetaPlan p r)[k]? = some st)
    (tag : TxTag) (hm : tag.isMeta = true) (hr : tag.rank = r) (hk : tag.initStep = k) :
    st.emit.event = .initiate (tag.transfer p) := by
  have hg := TxTag.getElem_plan p tag
  simp only [hm, hr, hk, ↓reduceIte] at hg
  rw [hg] at hst; cases hst; rfl

private theorem pushPlan_fire_init_of_tag (p : Params) (r : Fin 4) {k : Nat}
    {st : PlanStep} (hst : (repPushPlan p r)[k]? = some st)
    (tag : TxTag) (hm : tag.isMeta = false) (hr : tag.rank = r) (hk : tag.initStep = k) :
    st.emit.event = .initiate (tag.transfer p) := by
  have hg := TxTag.getElem_plan p tag
  simp only [hm, hr, hk, Bool.false_eq_true, ↓reduceIte] at hg
  rw [hg] at hst; cases hst; rfl

private theorem metaPlan_fire_classify (p : Params) (r : Fin 4) {k : Nat} (hk : k < 33)
    {st : PlanStep} (hst : (repMetaPlan p r)[k]? = some st) :
    (∀ t, st.emit.event = .initiate t →
      ∃ tag : TxTag, tag.isMeta = true ∧ tag.rank = r ∧ tag.initStep = k ∧ tag.transfer p = t) ∧
    (∀ tag : TxTag, tag.isMeta = true → tag.rank = r → tag.initStep = k →
      st.emit.event = .initiate (tag.transfer p)) ∧
    (∀ b, st.emit.event.bump? = some b →
      (k = 0 ∧ b = ⟨peBar, .add, 1, .shmem .release⟩) ∨
      (k = 2 ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
      (k = 22 ∧ b = ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩) ∨
      (k = 24 ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
      (k = 29 ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
      (k = 31 ∧ b = ⟨peBar, .add, 1, .shmem .release⟩)) ∧
    (k = 0 ∨ k = 31 → st.emit.event.bump? = some ⟨peBar, .add, 1, .shmem .release⟩) ∧
    (k = 2 ∨ k = 24 ∨ k = 29 → st.emit.event.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
    (k = 22 → st.emit.event.bump? = some ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩) ∧
    (∀ s : Fin 4, k = 12 + 2 * s.val → st.emit.event = .wait (.word (metaSigCell r s 0)) .ge 1 (.shmem .acquire)) ∧
    (∀ s : Fin 4, k = 13 + 2 * s.val → st.emit.event = .wait (.word (metaSigCell r s 1)) .ge 1 (.shmem .acquire)) ∧
    (k = 20 → st.emit.event = .wait (.word (relaySigCell r 0)) .ge 1 (.shmem .acquire)) ∧
    (k = 21 → st.emit.event = .wait (.word (relaySigCell r 1)) .ge 1 (.shmem .acquire)) ∧
    (k = 23 → st.emit.event = .wait (intraBar (nodeOf r)) .ge 2 (.atomic .sys .acquire)) := by
  refine ⟨?_, metaPlan_fire_init_of_tag p r hst, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · interval_cases k <;>
      (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; intro t ht; cases ht)
    · exact ⟨.split r 0, rfl, rfl, rfl, rfl⟩
    · exact ⟨.offset r 0, rfl, rfl, rfl, rfl⟩
    · exact ⟨.split r 1, rfl, rfl, rfl, rfl⟩
    · exact ⟨.offset r 1, rfl, rfl, rfl, rfl⟩
    · exact ⟨.split r 2, rfl, rfl, rfl, rfl⟩
    · exact ⟨.offset r 2, rfl, rfl, rfl, rfl⟩
    · exact ⟨.split r 3, rfl, rfl, rfl, rfl⟩
    · exact ⟨.offset r 3, rfl, rfl, rfl, rfl⟩
    · exact ⟨.get (rankOf 0 0) r, rfl, rfl, rfl, rfl⟩
    · exact ⟨.get (rankOf 1 0) r, rfl, rfl, rfl, rfl⟩
  · interval_cases k <;>
      (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; intro b hb; simp [Event.bump?] at hb)
    all_goals (subst hb; simp)
  · rintro (rfl | rfl) <;>
      (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; rfl)
  · rintro (rfl | rfl | rfl) <;>
      (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; rfl)
  · rintro rfl
    simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl
  · intro s hs; subst hs
    fin_cases s <;>
      (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; rfl)
  · intro s hs; subst hs
    fin_cases s <;>
      (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; rfl)
  · rintro rfl
    simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl
  · rintro rfl
    simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl
  · rintro rfl
    simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl

private theorem pushPlan_fire_classify (p : Params) (r : Fin 4) {k : Nat} (hk : k < 19)
    {st : PlanStep} (hst : (repPushPlan p r)[k]? = some st) :
    (∀ t, st.emit.event = .initiate t →
      ∃ tag : TxTag, tag.isMeta = false ∧ tag.rank = r ∧ tag.initStep = k ∧ tag.transfer p = t) ∧
    (∀ tag : TxTag, tag.isMeta = false → tag.rank = r → tag.initStep = k →
      st.emit.event = .initiate (tag.transfer p)) ∧
    (∀ b, st.emit.event.bump? = some b →
      (k = 0 ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
      (k = 6 ∧ b = ⟨.word (relaySigCell (relayOf r 0) (nodeOf r)), .add, 1, .shmem .release⟩) ∨
      (k = 11 ∧ b = ⟨.word (relaySigCell (relayOf r 1) (nodeOf r)), .add, 1, .shmem .release⟩) ∨
      (k = 12 ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∨
      (k = 17 ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)) ∧
    (k = 0 ∨ k = 12 ∨ k = 17 → st.emit.event.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
    (k = 1 → st.emit.event = .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∧
    (k = 5 → st.emit.event = .wait (.delivered (pushCta r)) .ge 2 (.shmem .acquire)) ∧
    (k = 10 → st.emit.event = .wait (.delivered (pushCta r)) .ge 4 (.shmem .acquire)) ∧
    (k = 13 → st.emit.event = .wait (gridBar r) .ge 4 (.atomic .gpu .acquire)) := by
  refine ⟨?_, pushPlan_fire_init_of_tag p r hst, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · interval_cases k <;>
      (simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; intro t ht; cases ht)
    · exact ⟨.data r (rankOf 0 0), rfl, rfl, rfl, rfl⟩
    · exact ⟨.data r (rankOf 0 1), rfl, rfl, rfl, rfl⟩
    · exact ⟨.data r (rankOf 1 0), rfl, rfl, rfl, rfl⟩
    · exact ⟨.data r (rankOf 1 1), rfl, rfl, rfl, rfl⟩
    · exact ⟨.get (rankOf 0 1) r, rfl, rfl, rfl, rfl⟩
    · exact ⟨.get (rankOf 1 1) r, rfl, rfl, rfl, rfl⟩
  · interval_cases k <;>
      (simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; intro b hb; simp [Event.bump?] at hb)
    all_goals (subst hb; simp)
  · rintro (rfl | rfl | rfl) <;>
      (simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
        List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hst; subst hst; rfl)
  · rintro rfl
    simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl
  · rintro rfl
    simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl
  · rintro rfl
    simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl
  · rintro rfl
    simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst; rfl

private theorem relaySig_eq_iff (relay : Fin 4) (sn : Fin 2) (r : Fin 4) (tn : Fin 2) :
    relaySigCell relay sn = relaySigCell (relayOf r tn) (nodeOf r) ↔
      relay = relayOf r tn ∧ sn = nodeOf r := by
  constructor
  · intro h
    simp only [relaySigCell, Addr.mk.injEq, Space.global.injEq] at h
    exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem relaySigSrc_relayOf (r : Fin 4) (tn : Fin 2) :
    Ghost.relaySigSrc (relayOf r tn) (nodeOf r) = r := by
  fin_cases r <;> fin_cases tn <;> rfl

private theorem relaySigStep_relayOf (r : Fin 4) (tn : Fin 2) :
    Ghost.relaySigStep (relayOf r tn) = if tn = 0 then 6 else 11 := by
  fin_cases r <;> fin_cases tn <;> rfl

private theorem relayOf_src_eq (d : Fin 4) (sn lr : Fin 2) :
    relayOf (rankOf sn lr) (nodeOf d) = rankOf (nodeOf d) lr := by
  fin_cases d <;> fin_cases sn <;> fin_cases lr <;> rfl

private theorem gridBarCount_update_push (g : Ghost) (r r' : Fin 4) (idx : Fin 4 → Nat → Nat) :
    Ghost.gridBarCount { g with pEmit := Function.update g.pEmit r (g.pEmit r + 1), pEmitIdx := idx } r' =
      g.gridBarCount r' + if r' = r ∧ (g.pEmit r = 0 ∨ g.pEmit r = 12 ∨ g.pEmit r = 17) then 1 else 0 := by
  unfold Ghost.gridBarCount
  by_cases hr : r' = r
  · subst hr; simp only [Function.update_self, true_and]
    by_cases h0 : g.pEmit r' = 0
    · simp [h0]
    by_cases h12 : g.pEmit r' = 12
    · simp [h12]
    by_cases h17 : g.pEmit r' = 17
    · simp [h17]
    have c0 : (0 < g.pEmit r' + 1) ↔ (0 < g.pEmit r') := by omega
    have c12 : (12 < g.pEmit r' + 1) ↔ (12 < g.pEmit r') := by omega
    have c17 : (17 < g.pEmit r' + 1) ↔ (17 < g.pEmit r') := by omega
    simp [h0, h12, h17, c0, c12, c17]
  · simp [Function.update_of_ne hr, hr]

private theorem gridBarCount_update_meta (g : Ghost) (r r' : Fin 4) (idx : Fin 4 → Nat → Nat) :
    Ghost.gridBarCount { g with mEmit := Function.update g.mEmit r (g.mEmit r + 1), mEmitIdx := idx } r' =
      g.gridBarCount r' + if r' = r ∧ (g.mEmit r = 2 ∨ g.mEmit r = 24 ∨ g.mEmit r = 29) then 1 else 0 := by
  unfold Ghost.gridBarCount
  by_cases hr : r' = r
  · subst hr; simp only [Function.update_self, true_and]
    by_cases h2 : g.mEmit r' = 2
    · simp [h2]; omega
    by_cases h24 : g.mEmit r' = 24
    · simp [h24]; omega
    by_cases h29 : g.mEmit r' = 29
    · simp [h29]; omega
    have c2 : (2 < g.mEmit r' + 1) ↔ (2 < g.mEmit r') := by omega
    have c24 : (24 < g.mEmit r' + 1) ↔ (24 < g.mEmit r') := by omega
    have c29 : (29 < g.mEmit r' + 1) ↔ (29 < g.mEmit r') := by omega
    simp [h2, h24, h29, c2, c24, c29]
  · simp [Function.update_of_ne hr, hr]

private theorem peBar_ne_gridBar (r : Fin 4) : peBar ≠ gridBar r := by
  simp [peBar, gridBar]; omega

private theorem peBar_ne_intraBar (n : Fin 2) : peBar ≠ intraBar n := by
  simp [peBar, intraBar]

private theorem gridBar_ne_intraBar (r : Fin 4) (n : Fin 2) : gridBar r ≠ intraBar n := by
  fin_cases r <;> fin_cases n <;> decide

private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by
  fin_cases r <;> simp

private theorem fin2_cases (n : Fin 2) : n = 0 ∨ n = 1 := by
  fin_cases n <;> simp

private theorem intraBarCount_update_meta (g : Ghost) (r : Fin 4) (n : Fin 2) (idx : Fin 4 → Nat → Nat) :
    Ghost.intraBarCount { g with mEmit := Function.update g.mEmit r (g.mEmit r + 1), mEmitIdx := idx } n =
      g.intraBarCount n + if nodeOf r = n ∧ g.mEmit r = 22 then 1 else 0 := by
  unfold Ghost.intraBarCount
  by_cases h22 : g.mEmit r = 22
  · rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    rcases fin2_cases n with rfl | rfl <;>
    simp [nodeOf, rankOf, Function.update_apply, h22] <;> (try omega)
  · rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    rcases fin2_cases n with rfl | rfl <;>
    (simp [nodeOf, rankOf, Function.update_apply, h22]; try (split_ifs <;> omega))

private theorem peBarCount_update_meta (g : Ghost) (r : Fin 4) (idx : Fin 4 → Nat → Nat) :
    Ghost.peBarCount { g with mEmit := Function.update g.mEmit r (g.mEmit r + 1), mEmitIdx := idx } =
      g.peBarCount + if g.mEmit r = 0 ∨ g.mEmit r = 31 then 1 else 0 := by
  unfold Ghost.peBarCount
  by_cases h0 : g.mEmit r = 0
  · rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    simp [Function.update_apply, h0] <;> omega
  by_cases h31 : g.mEmit r = 31
  · rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    simp [Function.update_apply, h31] <;> omega
  rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
  (simp [Function.update_apply, h0, h31]; split_ifs <;> omega)

private theorem pushDelivCount_update (g : Ghost) (tag : TxTag) (hdFalse : g.deliv tag = false)
    (r' : Fin 4) (idx : TxTag → Nat) :
    Ghost.pushDelivCount { g with deliv := Function.update g.deliv tag true, delivIdx := idx } r' =
      g.pushDelivCount r' +
        match tag with
        | .data s0 _ => if s0 = r' then 1 else 0
        | .get s0 d0 => if localRankOf s0 = 1 ∧ d0 = r' then 1 else 0
        | _ => 0 := by
  unfold Ghost.pushDelivCount
  cases tag with
  | split _ _ => simp [Function.update_apply]
  | offset _ _ => simp [Function.update_apply]
  | data s0 d0 =>
    by_cases hs : s0 = r'
    · subst hs
      rcases fin4_cases d0 with rfl | rfl | rfl | rfl <;>
        simp [Function.update_apply, hdFalse] <;> omega
    · simp [Function.update_apply, hs, Ne.symm hs]
  | get s0 d0 =>
    by_cases hd : d0 = r'
    · subst hd
      rcases fin4_cases s0 with rfl | rfl | rfl | rfl <;>
        simp [Function.update_apply, localRankOf, hdFalse] <;> omega
    · simp [Function.update_apply, hd, Ne.symm hd]

private theorem metaDelivCount_update (g : Ghost) (tag : TxTag) (hdFalse : g.deliv tag = false)
    (r' : Fin 4) (idx : TxTag → Nat) :
    Ghost.metaDelivCount { g with deliv := Function.update g.deliv tag true, delivIdx := idx } r' =
      g.metaDelivCount r' +
        match tag with
        | .get s0 d0 => if localRankOf s0 = 0 ∧ d0 = r' then 1 else 0
        | _ => 0 := by
  unfold Ghost.metaDelivCount
  cases tag with
  | split _ _ | offset _ _ | data _ _ => simp [Function.update_apply]
  | get s0 d0 =>
    by_cases hd : d0 = r'
    · subst hd
      rcases fin4_cases s0 with rfl | rfl | rfl | rfl <;>
        simp [Function.update_apply, localRankOf, hdFalse] <;> omega
    · simp [Function.update_apply, hd, Ne.symm hd]

private theorem repInv_step_fire_push {reach p w init g s r h tl k final values}
    (inv : RepInv reach p w init g s)
    (atPC : s.pc (pushCta r) = some (.waiting h tl k))
    (events : FireGroup (repairedLaunch reach p w) (pushCta r) s.toMachine (h :: tl) final values) :
    ∃ g', RepInv reach p w init g' { final with pc := Function.update s.pc (pushCta r) (some (.ready (k values))) } := by
      have hpc : g.pSeg r = g.pEmit r + 1 ∧ g.pEmit r < 19 ∧
          ∃ st, (repPushPlan p r)[g.pEmit r]? = some st ∧ st.emit = h ∧ tl = [] ∧ k = (fun _ => g.pEmit r + 1) := by
        rcases inv.pcPush r with ⟨_, h2⟩ | ⟨h1, hlt, st, hst, h2⟩ | ⟨_, _, h2⟩
        · rw [atPC] at h2; cases h2
        · rw [atPC] at h2; cases h2; exact ⟨h1, hlt, st, hst, rfl, rfl, rfl⟩
        · rw [atPC] at h2; cases h2
      rcases hpc with ⟨hpSeg, hpLt, ⟨stSeg, em⟩, hst, rfl, rfl, rfl⟩
      cases events with
      | @cons _ _ mem pend _ _ _ _ _ _ _ fire rest =>
        cases rest
        have hcls := pushPlan_fire_classify p r hpLt hst
        have hact : em.actor = pushCta r := (pushPlan_seg_sound true p r ⟨stSeg, em⟩ (List.mem_of_getElem? hst)).2.2
        have htr : Machine.trace { mem := mem, history := s.history ++ [.issued (pushCta r) em], pending := pend } =
            s.trace ++ [(pushCta r, em.event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
        let g' : Ghost := { g with
          pEmit := Function.update g.pEmit r (g.pEmit r + 1)
          pEmitIdx := Function.update g.pEmitIdx r (Function.update (g.pEmitIdx r) (g.pEmit r) s.history.length) }
        have hmemEq : (g.pEmit r ≠ 6 → g.pEmit r ≠ 11 → mem = s.mem) ∧
            (g.pEmit r = 6 → mem = w.put s.mem (relaySigCell (relayOf r 0) (nodeOf r)) (.of .nat 1)) ∧
            (g.pEmit r = 11 → mem = w.put s.mem (relaySigCell (relayOf r 1) (nodeOf r)) (.of .nat 1)) := by
          refine ⟨fun h6 h11 => ?_, fun h6 => ?_, fun h11 => ?_⟩
          · cases fire with
            | load | fence | wait | initiate => rfl
            | store | update | discardAdd =>
              exfalso; have := hst; interval_cases (g.pEmit r) <;>
                simp [repPushPlan, pushPlan, mkStep] at this
            | bump a' b old hread =>
              rcases hcls.2.2.1 b (by simp [Event.bump?]) with
                ⟨_, rfl⟩ | ⟨h6', _⟩ | ⟨h11', _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
              · rfl
              · exact absurd h6' h6
              · exact absurd h11' h11
              · rfl
              · rfl
          · have hst' : em = ⟨pushCta r, .bump ⟨.word (relaySigCell (relayOf r 0) (nodeOf r)), .add, 1, .shmem .release⟩, .noValue⟩ := by
              rw [h6] at hst; simp [repPushPlan, pushPlan, mkStep] at hst; exact hst.2.symm
            rw [hst'] at fire
            cases fire with
            | bump _ _ old hread =>
              have hr0 := hread rfl
              have hval := inv.memRelaySig (relayOf r 0) (nodeOf r)
              have hne : g.relaySigEmitted (relayOf r 0) (nodeOf r) = false := by
                simp [Ghost.relaySigEmitted, relaySigSrc_relayOf, relaySigStep_relayOf, h6]
              rw [hne] at hval
              simp only [Machine.count?, hval, MemCell.readAs_of_same, Option.some.injEq] at hr0
              subst hr0; rfl
          · have hst' : em = ⟨pushCta r, .bump ⟨.word (relaySigCell (relayOf r 1) (nodeOf r)), .add, 1, .shmem .release⟩, .noValue⟩ := by
              rw [h11] at hst; simp [repPushPlan, pushPlan, mkStep] at hst; exact hst.2.symm
            rw [hst'] at fire
            cases fire with
            | bump _ _ old hread =>
              have hr0 := hread rfl
              have hval := inv.memRelaySig (relayOf r 1) (nodeOf r)
              have hne : g.relaySigEmitted (relayOf r 1) (nodeOf r) = false := by
                simp [Ghost.relaySigEmitted, relaySigSrc_relayOf, relaySigStep_relayOf, h11]
              rw [hne] at hval
              simp only [Machine.count?, hval, MemCell.readAs_of_same, Option.some.injEq] at hr0
              subst hr0; rfl
        have hmemOther : ∀ q,
            (g.pEmit r = 6 → q ≠ relaySigCell (relayOf r 0) (nodeOf r)) →
            (g.pEmit r = 11 → q ≠ relaySigCell (relayOf r 1) (nodeOf r)) →
            mem.cell q = s.mem.cell q := by
          intro q h6 h11
          by_cases c6 : g.pEmit r = 6
          · rw [hmemEq.2.1 c6, w.read_other _ _ _ _ (h6 c6)]
          by_cases c11 : g.pEmit r = 11
          · rw [hmemEq.2.2 c11, w.read_other _ _ _ _ (h11 c11)]
          rw [hmemEq.1 c6 c11]
        have htagInitEq : ∀ tag : TxTag,
            g'.tagInit tag = (g.tagInit tag || decide (tag.isMeta = false ∧ tag.rank = r ∧ tag.initStep = g.pEmit r)) := by
          intro tag
          unfold Ghost.tagInit
          cases hm : tag.isMeta with
          | true => simp [g', hm]
          | false =>
            simp only [g', hm, Bool.false_eq_true, ↓reduceIte, true_and]
            by_cases hr' : tag.rank = r
            · subst hr'; simp only [Function.update_self, true_and]
              by_cases hlt : tag.initStep < g.pEmit tag.rank <;>
              by_cases heq : tag.initStep = g.pEmit tag.rank <;>
                simp [hlt, heq] <;> omega
            · simp [Function.update_of_ne hr', hr']
        have htagInitIdxOld : ∀ tag : TxTag, g.tagInit tag = true → g'.tagInitIdx tag = g.tagInitIdx tag := by
          intro tag hi
          unfold Ghost.tagInit at hi; simp only [decide_eq_true_eq] at hi
          unfold Ghost.tagInitIdx
          cases hm : tag.isMeta with
          | true => simp [g', hm]
          | false =>
            simp only [hm, Bool.false_eq_true, ↓reduceIte] at hi ⊢
            dsimp [g']
            by_cases hr' : tag.rank = r
            · subst hr'; simp [Function.update_self, Function.update_of_ne (Nat.ne_of_lt hi)]
            · simp [Function.update_of_ne hr']
        refine ⟨g', ?_⟩
        refine
          { mBounds := inv.mBounds
            pBounds := fun r' => by
              dsimp [g']; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self]; omega
              · simp only [Function.update_of_ne h']; exact inv.pBounds r'
            pcNone := fun b hb => by
              have hne : b ≠ pushCta r := by rintro rfl; simp at hb
              simp [Function.update_of_ne hne, inv.pcNone b hb]
            pcMeta := fun r' => by
              have hne : metaCta r' ≠ pushCta r := by simp [metaCta, pushCta]
              simpa [g', Function.update_of_ne hne] using inv.pcMeta r'
            pcPush := fun r' => by
              dsimp [g']; by_cases h' : r' = r
              · subst h'; left; simp [hpSeg]
              · simp only [Function.update_of_ne h']
                have hne : pushCta r' ≠ pushCta r := fun heq => by simp [pushCta] at heq; exact h' (Fin.ext heq)
                simpa [Function.update_of_ne hne] using inv.pcPush r'
            mSegAt := fun r' k hk => by
              obtain ⟨hlt, R, W, hat, hsp⟩ := inv.mSegAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hsp⟩
            mEmitAt := fun r' k hk => by
              obtain ⟨hlt, st', hst', hat⟩ := inv.mEmitAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), st', hst', by rw [getElem?_append_old hlt]; exact hat⟩
            pSegAt := fun r' k hk => by
              obtain ⟨hlt, R, W, hat, hsp⟩ := inv.pSegAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hsp⟩
            pEmitAt := fun r' k hk => by
              dsimp [g'] at hk ⊢; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self] at hk ⊢
                by_cases hkEq : k = g.pEmit r'
                · subst hkEq; simp only [Function.update_self]
                  exact ⟨by simp, ⟨stSeg, em⟩, hst, getElem?_append_new _ _⟩
                · simp only [Function.update_of_ne hkEq]
                  obtain ⟨hlt, st', hst', hat⟩ := inv.pEmitAt r' k (by omega)
                  exact ⟨Nat.lt_trans hlt (by simp), st', hst', by rw [getElem?_append_old hlt]; exact hat⟩
              · simp only [Function.update_of_ne h'] at hk ⊢
                obtain ⟨hlt, st', hst', hat⟩ := inv.pEmitAt r' k hk
                exact ⟨Nat.lt_trans hlt (by simp), st', hst', by rw [getElem?_append_old hlt]; exact hat⟩
            delivAt := fun tag hd => by
              obtain ⟨hi, h1, h2, hat⟩ := inv.delivAt tag hd
              rw [htagInitIdxOld tag hi]
              exact ⟨by rw [htagInitEq, hi]; rfl, h1, Nat.lt_trans h2 (by simp), by rw [getElem?_append_old h2]; exact hat⟩
            mSegEmitLt := inv.mSegEmitLt
            mEmitSegLt := inv.mEmitSegLt
            pSegEmitLt := fun r' k hk => by
              dsimp [g'] at hk ⊢; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self] at hk ⊢
                by_cases hkEq : k = g.pEmit r'
                · subst hkEq; simp only [Function.update_self]
                  exact (inv.pSegAt r' (g.pEmit r') (by omega)).1
                · simp only [Function.update_of_ne hkEq]
                  exact inv.pSegEmitLt r' k (by omega)
              · simp only [Function.update_of_ne h'] at hk ⊢; exact inv.pSegEmitLt r' k hk
            pEmitSegLt := fun r' k hk => by
              dsimp [g'] at hk ⊢; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self]
                have hkne : k ≠ g.pEmit r' := by omega
                rw [Function.update_of_ne hkne]; exact inv.pEmitSegLt r' k hk
              · simp only [Function.update_of_ne h']; exact inv.pEmitSegLt r' k hk
            histExhaust := fun i occ hi => by
              by_cases hlt : i < s.history.length
              · rw [getElem?_append_old hlt] at hi
                rcases inv.histExhaust i occ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
                · exact Or.inl ⟨r', k, hk, rfl⟩
                · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
                · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
                · right; right; right; left; refine ⟨r', k, ?_, ?_⟩
                  · dsimp [g']; by_cases h' : r' = r
                    · subst h'; simp; omega
                    · simp [h', hk]
                  · dsimp [g']; by_cases h' : r' = r
                    · subst h'; simp [Function.update_of_ne (by omega : k ≠ g.pEmit r')]
                    · simp [h']
                · exact or5_5 ⟨tag, hd, rfl⟩
              · have hiEq : i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                subst hiEq; right; right; right; left
                exact ⟨r, g.pEmit r, by simp [g'], by simp [g']⟩
            pendingNodup := by
              cases fire with
              | initiate _ t _ =>
                simp only [List.map_cons, List.nodup_cons]
                refine ⟨fun hmem => ?_, inv.pendingNodup⟩
                obtain ⟨o, ho, hst'⟩ := List.mem_map.mp hmem
                obtain ⟨tag, hti, _, _, _, hoSt, _⟩ := inv.pendingToTag o ho
                have := repInv_tagInitIdx_lt_len inv hti
                omega
              | load | store | update | fence | wait | bump | discardAdd => exact inv.pendingNodup
            pendingOfTag := fun tag hti hd => by
              rw [htagInitEq, Bool.or_eq_true, decide_eq_true_eq] at hti
              rcases hti with hOld | ⟨hm, hr', hst'⟩
              · rw [htagInitIdxOld tag hOld]
                obtain ⟨o, ho, h1, h2, h3⟩ := inv.pendingOfTag tag hOld hd
                cases fire with
                | initiate _ t _ => exact ⟨o, List.mem_cons_of_mem _ ho, h1, h2, h3⟩
                | load | store | update | fence | wait | bump | discardAdd => exact ⟨o, ho, h1, h2, h3⟩
              · have hinit := hcls.2.1 tag hm hr' hst'
                have hidx : g'.tagInitIdx tag = s.history.length := by
                  simp [Ghost.tagInitIdx, hm, g', hr', hst']
                rw [hidx]
                cases fire with
                | initiate a' t _ =>
                  simp only [Event.initiate.injEq] at hinit
                  refine ⟨_, List.mem_cons_self, ?_, hinit, rfl⟩
                  rw [tag.owner_eq, hm, hr']; exact hact
                | load | store | update | fence | wait | bump | discardAdd => simp at hinit
            pendingToTag := fun o ho => by
              cases fire with
              | initiate a' t _ =>
                simp only [List.mem_cons] at ho
                rcases ho with rfl | hOld
                · obtain ⟨tag, hm, hr', hst', htr'⟩ := hcls.1 t rfl
                  have htiOld : g.tagInit tag = false := by
                    simp [Ghost.tagInit, hm, hr', hst']
                  have hdFalse : g.deliv tag = false := repInv_deliv_false_of_not_init inv htiOld
                  have hidx : g'.tagInitIdx tag = s.history.length := by
                    simp [Ghost.tagInitIdx, hm, g', hr', hst']
                  refine ⟨tag, by rw [htagInitEq]; simp [hm, hr', hst'], hdFalse, ?_, htr'.symm, hidx.symm, ?_⟩
                  · rw [tag.owner_eq, hm, hr']; exact hact
                  · cases tag with
                    | split s0 d0 | offset s0 d0 => simp [TxTag.isMeta] at hm
                    | data s0 d0 => simp [← htr', TxTag.transfer, dataPut]
                    | get s0 d0 =>
                      simp only [← htr', TxTag.transfer, getTransfer, Bool.false_eq_true, ↓reduceIte,
                        List.map_map, Option.some.injEq]
                      refine List.map_congr_left fun k hk => ?_
                      have hkLt : k < p.count s0 d0 * p.H := List.mem_range.mp hk
                      simp only [Function.comp_apply]
                      have hdelData : g.deliv (.data s0 d0) = true := by
                        have hlr : localRankOf s0 = 1 := by
                          simp [TxTag.isMeta] at hm; omega
                        have hrEq : d0 = r := hr'
                        subst hrEq
                        have hstep : g.pEmit d0 = if nodeOf s0 = 0 then 14 else 15 := by
                          simp [TxTag.initStep, hlr] at hst'; omega
                        have hp13 : 13 < g.pEmit d0 := by split_ifs at hstep <;> omega
                        have hm24 := (inv.ordGrid2 d0 hp13).1
                        let rl := relayOf s0 (nodeOf d0)
                        have hndRl : nodeOf rl = nodeOf d0 := by simp [rl, relayOf]
                        have hm22 := (inv.ordIntra (nodeOf d0) rl d0 hndRl rfl (by omega)).1
                        have hrel := inv.ordRelayWait rl (nodeOf s0) (by split_ifs <;> omega)
                        have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by
                          simp [rl, relayOf]
                        rw [hsEq, hndRl] at hrel
                        cases hnd : nodeOf d0 using Fin.cases with
                        | zero =>
                          simp only [hnd, ↓reduceIte] at hrel
                          exact (inv.ordPushQuiet0 s0 d0 hnd (by omega)).1
                        | succ i =>
                          fin_cases i
                          have hnd1 : nodeOf d0 = 1 := hnd
                          simp only [hnd1, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrel
                          exact (inv.ordPushQuiet1 s0 d0 hnd1 (by omega)).1
                      exact inv.memRelayData s0 d0 k hkLt hdelData
                · obtain ⟨tag, hti, hd, h1, h2, h3, h4⟩ := inv.pendingToTag o hOld
                  exact ⟨tag, by rw [htagInitEq, hti]; rfl, hd, h1, h2, by rw [htagInitIdxOld tag hti]; exact h3, h4⟩
              | load | store | update | fence | wait | bump | discardAdd =>
                obtain ⟨tag, hti, hd, h1, h2, h3, h4⟩ := inv.pendingToTag o ho
                exact ⟨tag, by rw [htagInitEq, hti]; rfl, hd, h1, h2, by rw [htagInitIdxOld tag hti]; exact h3, h4⟩
            cntPushDeliv := fun r' => by
              rw [htr, counterValue_append_one, inv.cntPushDeliv r']
              cases hb : em.event.bump? with
              | none => rfl
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
                  (simp [gridBar]; rfl)
            cntMetaDeliv := fun r' => by
              rw [htr, counterValue_append_one, inv.cntMetaDeliv r']
              cases hb : em.event.bump? with
              | none => rfl
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
                  (simp [gridBar]; rfl)
            cntGridBar := fun r' => by
              rw [htr, counterValue_append_one, inv.cntGridBar r', gridBarCount_update_push]
              cases hb : em.event.bump? with
              | none =>
                have h0 : g.pEmit r ≠ 0 := fun h0 => by have := hcls.2.2.2.1 (Or.inl h0); rw [hb] at this; cases this
                have h12 : g.pEmit r ≠ 12 := fun h12 => by have := hcls.2.2.2.1 (Or.inr (Or.inl h12)); rw [hb] at this; cases this
                have h17 : g.pEmit r ≠ 17 := fun h17 => by have := hcls.2.2.2.1 (Or.inr (Or.inr h17)); rw [hb] at this; cases this
                simp [h0, h12, h17]
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨h0, rfl⟩ | ⟨h6, rfl⟩ | ⟨h11, rfl⟩ | ⟨h12, rfl⟩ | ⟨h17, rfl⟩
                · by_cases hr' : r' = r
                  · subst hr'; simp [h0, SignalOp.apply]
                  · have hne : gridBar r ≠ gridBar r' := fun heq => by simp [gridBar] at heq; exact hr' (Fin.ext heq.symm)
                    simp [hne, hr']
                · simp [gridBar, h6]
                · simp [gridBar, h11]
                · by_cases hr' : r' = r
                  · subst hr'; simp [h12, SignalOp.apply]
                  · have hne : gridBar r ≠ gridBar r' := fun heq => by simp [gridBar] at heq; exact hr' (Fin.ext heq.symm)
                    simp [hne, hr']
                · by_cases hr' : r' = r
                  · subst hr'; simp [h17, SignalOp.apply]
                  · have hne : gridBar r ≠ gridBar r' := fun heq => by simp [gridBar] at heq; exact hr' (Fin.ext heq.symm)
                    simp [hne, hr']
            cntIntraBar := fun n => by
              rw [htr, counterValue_append_one, inv.cntIntraBar n]
              cases hb : em.event.bump? with
              | none => rfl
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
                · simp [gridBar_ne_intraBar]; rfl
                · simp [intraBar]; rfl
                · simp [intraBar]; rfl
                · simp [gridBar_ne_intraBar]; rfl
                · simp [gridBar_ne_intraBar]; rfl
            cntPeBar := by
              rw [htr, counterValue_append_one, inv.cntPeBar]
              cases hb : em.event.bump? with
              | none => rfl
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
                · simp [(peBar_ne_gridBar r).symm]; rfl
                · simp [peBar]; rfl
                · simp [peBar]; rfl
                · simp [(peBar_ne_gridBar r).symm]; rfl
                · simp [(peBar_ne_gridBar r).symm]; rfl
            ordGrid1 := fun r' hgt => by
              dsimp [g'] at hgt ⊢; by_cases hr' : r' = r
              · subst hr'; simp only [Function.update_self] at hgt ⊢
                by_cases h1 : g.pEmit r' = 1
                · rw [h1, Function.update_self]
                  have hev := hcls.2.2.2.2.1 h1
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    have hcnt : Counter.value (repairedLaunch reach p w).initialCount s.trace (gridBar r') = old := by
                      simpa [Machine.count?, gridBar] using hread
                    rw [inv.cntGridBar r'] at hcnt; subst hcnt
                    simp only [Cmp.holds, Ghost.gridBarCount, h1] at hena
                    have hm2 : 2 < g.mEmit r' := by split_ifs at hena <;> omega
                    exact ⟨hm2, (inv.mEmitAt r' 2 hm2).1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (by omega : (1 : Nat) ≠ g.pEmit r')]
                  exact inv.ordGrid1 r' (by omega)
              · simp only [Function.update_of_ne hr'] at hgt ⊢; exact inv.ordGrid1 r' hgt
            ordGrid2 := fun r' hgt => by
              dsimp [g'] at hgt ⊢; by_cases hr' : r' = r
              · subst hr'; simp only [Function.update_self] at hgt ⊢
                by_cases h13 : g.pEmit r' = 13
                · rw [h13, Function.update_self]
                  have hev := hcls.2.2.2.2.2.2.2 h13
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    have hcnt : Counter.value (repairedLaunch reach p w).initialCount s.trace (gridBar r') = old := by
                      simpa [Machine.count?, gridBar] using hread
                    rw [inv.cntGridBar r'] at hcnt; subst hcnt
                    simp only [Cmp.holds, Ghost.gridBarCount, h13] at hena
                    have hm24 : 24 < g.mEmit r' := by split_ifs at hena <;> omega
                    exact ⟨hm24, (inv.mEmitAt r' 24 hm24).1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (by omega : (13 : Nat) ≠ g.pEmit r')]
                  exact inv.ordGrid2 r' (by omega)
              · simp only [Function.update_of_ne hr'] at hgt ⊢; exact inv.ordGrid2 r' hgt
            ordIntra := inv.ordIntra
            ordMetaSplit := inv.ordMetaSplit
            ordMetaOffset := inv.ordMetaOffset
            ordPushQuiet0 := fun s0 d0 hnd hgt => by
              dsimp [g'] at hgt ⊢; by_cases hs : s0 = r
              · subst hs; simp only [Function.update_self] at hgt ⊢
                by_cases h5 : g.pEmit s0 = 5
                · rw [h5, Function.update_self]
                  have hev := hcls.2.2.2.2.2.1 h5
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    have hcnt : Counter.value (repairedLaunch reach p w).initialCount s.trace (.delivered (pushCta s0)) = old := by
                      simpa [Machine.count?] using hread
                    rw [inv.cntPushDeliv s0] at hcnt; subst hcnt
                    have hnd2 : g.deliv (.data s0 2) = false :=
                      repInv_deliv_false_of_not_init inv (by simp [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, nodeOf, localRankOf, h5])
                    have hnd3 : g.deliv (.data s0 3) = false :=
                      repInv_deliv_false_of_not_init inv (by simp [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, nodeOf, localRankOf, h5])
                    have hng1 : g.deliv (.get 1 s0) = false :=
                      repInv_deliv_false_of_not_init inv (by simp [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, h5])
                    have hng3 : g.deliv (.get 3 s0) = false :=
                      repInv_deliv_false_of_not_init inv (by simp [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, h5])
                    simp only [Cmp.holds, Ghost.pushDelivCount, hnd2, hnd3, hng1, hng3,
                      Bool.false_eq_true, ↓reduceIte] at hena
                    have hd0 : g.deliv (.data s0 0) = true := by
                      cases h0 : g.deliv (.data s0 0)
                      · rw [h0] at hena; simp only [Bool.false_eq_true, ↓reduceIte] at hena; split_ifs at hena <;> omega
                      · rfl
                    have hd1 : g.deliv (.data s0 1) = true := by
                      cases h1 : g.deliv (.data s0 1)
                      · rw [h1] at hena; simp only [Bool.false_eq_true, ↓reduceIte] at hena; split_ifs at hena <;> omega
                      · rfl
                    have hdd : g.deliv (.data s0 d0) = true := by
                      fin_cases d0 <;> simp [nodeOf] at hnd
                      · exact hd0
                      · exact hd1
                    exact ⟨hdd, (inv.delivAt (.data s0 d0) hdd).2.2.1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (by omega : (5 : Nat) ≠ g.pEmit s0)]
                  exact inv.ordPushQuiet0 s0 d0 hnd (by omega)
              · simp only [Function.update_of_ne hs] at hgt ⊢; exact inv.ordPushQuiet0 s0 d0 hnd hgt
            ordPushQuiet1 := fun s0 d0 hnd hgt => by
              dsimp [g'] at hgt ⊢; by_cases hs : s0 = r
              · subst hs; simp only [Function.update_self] at hgt ⊢
                by_cases h10 : g.pEmit s0 = 10
                · rw [h10, Function.update_self]
                  have hev := hcls.2.2.2.2.2.2.1 h10
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    have hcnt : Counter.value (repairedLaunch reach p w).initialCount s.trace (.delivered (pushCta s0)) = old := by
                      simpa [Machine.count?] using hread
                    rw [inv.cntPushDeliv s0] at hcnt; subst hcnt
                    have hng1 : g.deliv (.get 1 s0) = false :=
                      repInv_deliv_false_of_not_init inv (by simp [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, h10])
                    have hng3 : g.deliv (.get 3 s0) = false :=
                      repInv_deliv_false_of_not_init inv (by simp [Ghost.tagInit, TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, h10])
                    simp only [Cmp.holds, Ghost.pushDelivCount, hng1, hng3,
                      Bool.false_eq_true, ↓reduceIte] at hena
                    have hd2 : g.deliv (.data s0 2) = true := by
                      cases h2 : g.deliv (.data s0 2)
                      · rw [h2] at hena; simp only [Bool.false_eq_true, ↓reduceIte] at hena; split_ifs at hena <;> omega
                      · rfl
                    have hd3 : g.deliv (.data s0 3) = true := by
                      cases h3 : g.deliv (.data s0 3)
                      · rw [h3] at hena; simp only [Bool.false_eq_true, ↓reduceIte] at hena; split_ifs at hena <;> omega
                      · rfl
                    have hdd : g.deliv (.data s0 d0) = true := by
                      fin_cases d0 <;> simp [nodeOf] at hnd
                      · exact hd2
                      · exact hd3
                    exact ⟨hdd, (inv.delivAt (.data s0 d0) hdd).2.2.1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (by omega : (10 : Nat) ≠ g.pEmit s0)]
                  exact inv.ordPushQuiet1 s0 d0 hnd (by omega)
              · simp only [Function.update_of_ne hs] at hgt ⊢; exact inv.ordPushQuiet1 s0 d0 hnd hgt
            ordRelayWait := fun rl sn hgt => by
              obtain ⟨h1, h2⟩ := inv.ordRelayWait rl sn hgt
              dsimp [g']
              by_cases hs : rankOf sn (localRankOf rl) = r
              · have h1' : (if nodeOf rl = 0 then 6 else 11) < g.pEmit r := by rwa [hs] at h1
                have h2' : g.pEmitIdx r (if nodeOf rl = 0 then 6 else 11) < g.mEmitIdx rl (if sn = 0 then 20 else 21) := by rwa [hs] at h2
                rw [hs, Function.update_self, Function.update_self, Function.update_of_ne (Nat.ne_of_lt h1')]
                exact ⟨by omega, h2'⟩
              · simp [Function.update_of_ne hs, h1, h2]
            memInSplits := fun r' d => by
              rw [hmemOther _ (fun _ h => by simp [inSplitsCell, relaySigCell] at h)
                (fun _ h => by simp [inSplitsCell, relaySigCell] at h)]
              exact inv.memInSplits r' d
            memSendData := fun s0 d k hk => by
              rw [hmemOther _ (fun _ h => by simp [Params.sendDataCell, inputCell, relaySigCell] at h)
                (fun _ h => by simp [Params.sendDataCell, inputCell, relaySigCell] at h)]
              exact inv.memSendData s0 d k hk
            memPerNodeOff := fun r' d hgt => by
              rw [hmemOther _ (fun _ h => by simp [perNodeOffCell, relaySigCell] at h)
                (fun _ h => by simp [perNodeOffCell, relaySigCell] at h)]
              exact inv.memPerNodeOff r' d hgt
            memInOff := fun r' d hgt => by
              rw [hmemOther _ (fun _ h => by simp [inOffCell, relaySigCell] at h)
                (fun _ h => by simp [inOffCell, relaySigCell] at h)]
              exact inv.memInOff r' d hgt
            memRecvSplits := fun d r' hd => by
              rw [hmemOther _ (fun _ h => by simp [recvSplitsCell, relaySigCell] at h)
                (fun _ h => by simp [recvSplitsCell, relaySigCell] at h)]
              exact inv.memRecvSplits d r' hd
            memRecvOffsets := fun d r' hd => by
              rw [hmemOther _ (fun _ h => by simp [recvOffsetsCell, relaySigCell] at h)
                (fun _ h => by simp [recvOffsetsCell, relaySigCell] at h)]
              exact inv.memRecvOffsets d r' hd
            memOutSplits := fun d r' hgt => by
              rw [hmemOther _ (fun _ h => by simp [outSplitsCell, relaySigCell] at h)
                (fun _ h => by simp [outSplitsCell, relaySigCell] at h)]
              exact inv.memOutSplits d r' hgt
            memOutOff := fun d r' hgt => by
              rw [hmemOther _ (fun _ h => by simp [outOffCell, relaySigCell] at h)
                (fun _ h => by simp [outOffCell, relaySigCell] at h)]
              exact inv.memOutOff d r' hgt
            memMetaSig := fun d r' k => by
              rw [hmemOther _ (fun _ h => by simp [metaSigCell, relaySigCell] at h)
                (fun _ h => by simp [metaSigCell, relaySigCell] at h)]
              exact inv.memMetaSig d r' k
            memRelaySig := fun relay sn => by
              by_cases h6 : g.pEmit r = 6 ∧ relay = relayOf r 0 ∧ sn = nodeOf r
              · obtain ⟨heq6, rfl, rfl⟩ := h6
                rw [hmemEq.2.1 heq6, w.read_same]
                have hem : g'.relaySigEmitted (relayOf r 0) (nodeOf r) = true := by
                  simp only [Ghost.relaySigEmitted, g', decide_eq_true_eq]
                  rw [relaySigSrc_relayOf, relaySigStep_relayOf, Function.update_self, heq6]; decide
                rw [hem]; rfl
              by_cases h11 : g.pEmit r = 11 ∧ relay = relayOf r 1 ∧ sn = nodeOf r
              · obtain ⟨heq11, rfl, rfl⟩ := h11
                rw [hmemEq.2.2 heq11, w.read_same]
                have hem : g'.relaySigEmitted (relayOf r 1) (nodeOf r) = true := by
                  simp only [Ghost.relaySigEmitted, g', decide_eq_true_eq]
                  rw [relaySigSrc_relayOf, relaySigStep_relayOf, Function.update_self, heq11]; decide
                rw [hem]; rfl
              rw [hmemOther _ (fun heq6 h => h6 ⟨heq6, (relaySig_eq_iff _ _ _ _).mp h⟩)
                (fun heq11 h => h11 ⟨heq11, (relaySig_eq_iff _ _ _ _).mp h⟩), inv.memRelaySig relay sn]
              have hemEq : g'.relaySigEmitted relay sn = g.relaySigEmitted relay sn := by
                unfold Ghost.relaySigEmitted; dsimp [g']
                have hiff : Ghost.relaySigStep relay < Function.update g.pEmit r (g.pEmit r + 1) (Ghost.relaySigSrc relay sn) ↔
                    Ghost.relaySigStep relay < g.pEmit (Ghost.relaySigSrc relay sn) := by
                  by_cases hsrc : Ghost.relaySigSrc relay sn = r
                  · rw [hsrc, Function.update_self]
                    have hne : Ghost.relaySigStep relay ≠ g.pEmit r := by
                      intro heq
                      rcases fin4_cases relay with rfl | rfl | rfl | rfl <;>
                      rcases fin2_cases sn with rfl | rfl <;>
                      rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
                        simp [Ghost.relaySigSrc, Ghost.relaySigStep, rankOf, localRankOf, nodeOf] at hsrc heq
                      all_goals first | exact h6 ⟨heq.symm, rfl, rfl⟩ | exact h11 ⟨heq.symm, rfl, rfl⟩
                    omega
                  · rw [Function.update_of_ne hsrc]
                exact decide_eq_decide.mpr hiff
              rw [hemEq]
            memRelayData := fun s0 d k hk hd => by
              rw [hmemOther _ (fun _ h => by simp [Params.relayDataCell, relayCell, relaySigCell] at h)
                (fun _ h => by simp [Params.relayDataCell, relayCell, relaySigCell] at h)]
              exact inv.memRelayData s0 d k hk hd
            memOutputData := fun s0 d k hk hd => by
              rw [hmemOther _ (fun _ h => by simp [Params.outputDataCell, outputCell, relaySigCell] at h)
                (fun _ h => by simp [Params.outputDataCell, outputCell, relaySigCell] at h)]
              exact inv.memOutputData s0 d k hk hd
            memFrame := fun q hnw => by
              rw [hmemOther q (fun _ h => hnw (Or.inr (Or.inr (Or.inl ⟨relayOf r 0, nodeOf r, h⟩))))
                (fun _ h => hnw (Or.inr (Or.inr (Or.inl ⟨relayOf r 1, nodeOf r, h⟩))))]
              exact inv.memFrame q hnw }

private theorem repInv_step_fire_meta {reach p w init g s r h tl k final values}
    (inv : RepInv reach p w init g s)
    (atPC : s.pc (metaCta r) = some (.waiting h tl k))
    (events : FireGroup (repairedLaunch reach p w) (metaCta r) s.toMachine (h :: tl) final values) :
    ∃ g', RepInv reach p w init g' { final with pc := Function.update s.pc (metaCta r) (some (.ready (k values))) } := by
      have hpc : g.mSeg r = g.mEmit r + 1 ∧ g.mEmit r < 33 ∧
          ∃ st, (repMetaPlan p r)[g.mEmit r]? = some st ∧ st.emit = h ∧ tl = [] ∧ k = (fun _ => g.mEmit r + 1) := by
        rcases inv.pcMeta r with ⟨_, h2⟩ | ⟨h1, hlt, st, hst, h2⟩ | ⟨_, _, h2⟩
        · rw [atPC] at h2; cases h2
        · rw [atPC] at h2; cases h2; exact ⟨h1, hlt, st, hst, rfl, rfl, rfl⟩
        · rw [atPC] at h2; cases h2
      rcases hpc with ⟨hmSeg, hmLt, ⟨stSeg, em⟩, hst, rfl, rfl, rfl⟩
      cases events with
      | @cons _ _ mem pend _ _ _ _ _ _ _ fire rest =>
        cases rest
        have hcls := metaPlan_fire_classify p r hmLt hst
        have hact : em.actor = metaCta r := (metaPlan_seg_sound true true true p r ⟨stSeg, em⟩ (List.mem_of_getElem? hst)).2.2
        have htr : Machine.trace { mem := mem, history := s.history ++ [.issued (metaCta r) em], pending := pend } =
            s.trace ++ [(metaCta r, em.event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
        have hmemEq : mem = s.mem := by
          cases fire with
          | load | fence | wait | initiate => rfl
          | store | update | discardAdd =>
            exfalso; have := hst; interval_cases (g.mEmit r) <;>
              simp [repMetaPlan, metaPlan, mkStep] at this
          | bump _ b _ _ =>
            rcases hcls.2.2.1 b (by simp [Event.bump?]) with
              ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> rfl
        let g' : Ghost := { g with
          mEmit := Function.update g.mEmit r (g.mEmit r + 1)
          mEmitIdx := Function.update g.mEmitIdx r (Function.update (g.mEmitIdx r) (g.mEmit r) s.history.length) }
        have htagInitEq : ∀ tag : TxTag,
            g'.tagInit tag = (g.tagInit tag || decide (tag.isMeta = true ∧ tag.rank = r ∧ tag.initStep = g.mEmit r)) := by
          intro tag
          unfold Ghost.tagInit
          cases hm : tag.isMeta with
          | false => simp [g', hm]
          | true =>
            simp only [g', hm, ↓reduceIte, true_and]
            by_cases hr' : tag.rank = r
            · subst hr'; simp only [Function.update_self, true_and]
              by_cases hlt : tag.initStep < g.mEmit tag.rank <;>
              by_cases heq : tag.initStep = g.mEmit tag.rank <;>
                simp [hlt, heq] <;> omega
            · simp [Function.update_of_ne hr', hr']
        have htagInitIdxOld : ∀ tag : TxTag, g.tagInit tag = true → g'.tagInitIdx tag = g.tagInitIdx tag := by
          intro tag hi
          unfold Ghost.tagInit at hi; simp only [decide_eq_true_eq] at hi
          unfold Ghost.tagInitIdx
          cases hm : tag.isMeta with
          | false => simp [g', hm]
          | true =>
            simp only [hm, ↓reduceIte] at hi ⊢
            dsimp [g']
            by_cases hr' : tag.rank = r
            · subst hr'; simp [Function.update_self, Function.update_of_ne (Nat.ne_of_lt hi)]
            · simp [Function.update_of_ne hr']
        refine ⟨g', ?_⟩
        refine
          { mBounds := fun r' => by
              dsimp [g']; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self]; omega
              · simp only [Function.update_of_ne h']; exact inv.mBounds r'
            pBounds := inv.pBounds
            pcNone := fun b hb => by
              have hne : b ≠ metaCta r := by rintro rfl; simp at hb
              simp [Function.update_of_ne hne, inv.pcNone b hb]
            pcMeta := fun r' => by
              dsimp [g']; by_cases h' : r' = r
              · subst h'; left; simp [hmSeg]
              · simp only [Function.update_of_ne h']
                have hne : metaCta r' ≠ metaCta r := fun heq => by simp [metaCta] at heq; exact h' (Fin.ext heq)
                simpa [Function.update_of_ne hne] using inv.pcMeta r'
            pcPush := fun r' => by
              have hne : pushCta r' ≠ metaCta r := by simp [metaCta, pushCta]
              simpa [g', Function.update_of_ne hne] using inv.pcPush r'
            mSegAt := fun r' k hk => by
              obtain ⟨hlt, R, W, hat, hsp⟩ := inv.mSegAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hsp⟩
            mEmitAt := fun r' k hk => by
              dsimp [g'] at hk ⊢; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self] at hk ⊢
                by_cases hkEq : k = g.mEmit r'
                · subst hkEq; simp only [Function.update_self]
                  exact ⟨by simp, ⟨stSeg, em⟩, hst, getElem?_append_new _ _⟩
                · simp only [Function.update_of_ne hkEq]
                  obtain ⟨hlt, st', hst', hat⟩ := inv.mEmitAt r' k (by omega)
                  exact ⟨Nat.lt_trans hlt (by simp), st', hst', by rw [getElem?_append_old hlt]; exact hat⟩
              · simp only [Function.update_of_ne h'] at hk ⊢
                obtain ⟨hlt, st', hst', hat⟩ := inv.mEmitAt r' k hk
                exact ⟨Nat.lt_trans hlt (by simp), st', hst', by rw [getElem?_append_old hlt]; exact hat⟩
            pSegAt := fun r' k hk => by
              obtain ⟨hlt, R, W, hat, hsp⟩ := inv.pSegAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hsp⟩
            pEmitAt := fun r' k hk => by
              obtain ⟨hlt, st', hst', hat⟩ := inv.pEmitAt r' k hk
              exact ⟨Nat.lt_trans hlt (by simp), st', hst', by rw [getElem?_append_old hlt]; exact hat⟩
            delivAt := fun tag hd => by
              obtain ⟨hi, h1, h2, hat⟩ := inv.delivAt tag hd
              rw [htagInitIdxOld tag hi]
              exact ⟨by rw [htagInitEq, hi]; rfl, h1, Nat.lt_trans h2 (by simp), by rw [getElem?_append_old h2]; exact hat⟩
            mSegEmitLt := fun r' k hk => by
              dsimp [g'] at hk ⊢; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self] at hk ⊢
                by_cases hkEq : k = g.mEmit r'
                · subst hkEq; simp only [Function.update_self]
                  exact (inv.mSegAt r' (g.mEmit r') (by omega)).1
                · simp only [Function.update_of_ne hkEq]
                  exact inv.mSegEmitLt r' k (by omega)
              · simp only [Function.update_of_ne h'] at hk ⊢; exact inv.mSegEmitLt r' k hk
            mEmitSegLt := fun r' k hk => by
              dsimp [g'] at hk ⊢; by_cases h' : r' = r
              · subst h'; simp only [Function.update_self]
                have hkne : k ≠ g.mEmit r' := by omega
                rw [Function.update_of_ne hkne]; exact inv.mEmitSegLt r' k hk
              · simp only [Function.update_of_ne h']; exact inv.mEmitSegLt r' k hk
            pSegEmitLt := inv.pSegEmitLt
            pEmitSegLt := inv.pEmitSegLt
            histExhaust := fun i occ hi => by
              by_cases hlt : i < s.history.length
              · rw [getElem?_append_old hlt] at hi
                rcases inv.histExhaust i occ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
                · exact Or.inl ⟨r', k, hk, rfl⟩
                · right; left; refine ⟨r', k, ?_, ?_⟩
                  · dsimp [g']; by_cases h' : r' = r
                    · subst h'; simp; omega
                    · simp [h', hk]
                  · dsimp [g']; by_cases h' : r' = r
                    · subst h'; simp [Function.update_of_ne (by omega : k ≠ g.mEmit r')]
                    · simp [h']
                · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
                · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
                · exact or5_5 ⟨tag, hd, rfl⟩
              · have hiEq : i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                subst hiEq; right; left
                exact ⟨r, g.mEmit r, by simp [g'], by simp [g']⟩
            pendingNodup := by
              cases fire with
              | initiate _ t _ =>
                simp only [List.map_cons, List.nodup_cons]
                refine ⟨fun hmem => ?_, inv.pendingNodup⟩
                obtain ⟨o, ho, hst'⟩ := List.mem_map.mp hmem
                obtain ⟨tag, hti, _, _, _, hoSt, _⟩ := inv.pendingToTag o ho
                have := repInv_tagInitIdx_lt_len inv hti
                omega
              | load | store | update | fence | wait | bump | discardAdd => exact inv.pendingNodup
            pendingOfTag := fun tag hti hd => by
              rw [htagInitEq, Bool.or_eq_true, decide_eq_true_eq] at hti
              rcases hti with hOld | ⟨hm, hr', hst'⟩
              · rw [htagInitIdxOld tag hOld]
                obtain ⟨o, ho, h1, h2, h3⟩ := inv.pendingOfTag tag hOld hd
                cases fire with
                | initiate _ t _ => exact ⟨o, List.mem_cons_of_mem _ ho, h1, h2, h3⟩
                | load | store | update | fence | wait | bump | discardAdd => exact ⟨o, ho, h1, h2, h3⟩
              · have hinit := hcls.2.1 tag hm hr' hst'
                have hidx : g'.tagInitIdx tag = s.history.length := by
                  simp [Ghost.tagInitIdx, hm, g', hr', hst']
                rw [hidx]
                cases fire with
                | initiate a' t _ =>
                  simp only [Event.initiate.injEq] at hinit
                  refine ⟨_, List.mem_cons_self, ?_, hinit, rfl⟩
                  rw [tag.owner_eq, hm, hr']; exact hact
                | load | store | update | fence | wait | bump | discardAdd => simp at hinit
            pendingToTag := fun o ho => by
              cases fire with
              | initiate a' t _ =>
                simp only [List.mem_cons] at ho
                rcases ho with rfl | hOld
                · obtain ⟨tag, hm, hr', hst', htr'⟩ := hcls.1 t rfl
                  have htiOld : g.tagInit tag = false := by
                    simp [Ghost.tagInit, hm, hr', hst']
                  have hdFalse : g.deliv tag = false := repInv_deliv_false_of_not_init inv htiOld
                  have hidx : g'.tagInitIdx tag = s.history.length := by
                    simp [Ghost.tagInitIdx, hm, g', hr', hst']
                  refine ⟨tag, by rw [htagInitEq]; simp [hm, hr', hst'], hdFalse, ?_, htr'.symm, hidx.symm, ?_⟩
                  · rw [tag.owner_eq, hm, hr']; exact hact
                  · cases tag with
                    | split s0 d0 => simp [← htr', TxTag.transfer, splitPut]
                    | offset s0 d0 => simp [← htr', TxTag.transfer, offsetPut]
                    | data s0 d0 => simp [TxTag.isMeta] at hm
                    | get s0 d0 =>
                      simp only [← htr', TxTag.transfer, getTransfer, Bool.false_eq_true, ↓reduceIte,
                        List.map_map, Option.some.injEq]
                      refine List.map_congr_left fun k hk => ?_
                      have hkLt : k < p.count s0 d0 * p.H := List.mem_range.mp hk
                      simp only [Function.comp_apply]
                      have hdelData : g.deliv (.data s0 d0) = true := by
                        have hlr : localRankOf s0 = 0 := by
                          simp [TxTag.isMeta] at hm; exact hm
                        have hrEq : d0 = r := hr'
                        subst hrEq
                        have hstep : g.mEmit d0 = if nodeOf s0 = 0 then 26 else 27 := by
                          simp [TxTag.initStep, hlr] at hst'; omega
                        have hm23 : 23 < g.mEmit d0 := by split_ifs at hstep <;> omega
                        let rl := relayOf s0 (nodeOf d0)
                        have hndRl : nodeOf rl = nodeOf d0 := by simp [rl, relayOf]
                        have hm22 := (inv.ordIntra (nodeOf d0) rl d0 hndRl rfl hm23).1
                        have hrel := inv.ordRelayWait rl (nodeOf s0) (by split_ifs <;> omega)
                        have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by
                          simp [rl, relayOf]
                        rw [hsEq, hndRl] at hrel
                        cases hnd : nodeOf d0 using Fin.cases with
                        | zero =>
                          simp only [hnd, ↓reduceIte] at hrel
                          exact (inv.ordPushQuiet0 s0 d0 hnd (by omega)).1
                        | succ i =>
                          fin_cases i
                          have hnd1 : nodeOf d0 = 1 := hnd
                          simp only [hnd1, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrel
                          exact (inv.ordPushQuiet1 s0 d0 hnd1 (by omega)).1
                      exact inv.memRelayData s0 d0 k hkLt hdelData
                · obtain ⟨tag, hti, hd, h1, h2, h3, h4⟩ := inv.pendingToTag o hOld
                  exact ⟨tag, by rw [htagInitEq, hti]; rfl, hd, h1, h2, by rw [htagInitIdxOld tag hti]; exact h3, h4⟩
              | load | store | update | fence | wait | bump | discardAdd =>
                obtain ⟨tag, hti, hd, h1, h2, h3, h4⟩ := inv.pendingToTag o ho
                exact ⟨tag, by rw [htagInitEq, hti]; rfl, hd, h1, h2, by rw [htagInitIdxOld tag hti]; exact h3, h4⟩
            cntPushDeliv := fun r' => by
              rw [htr, counterValue_append_one, inv.cntPushDeliv r']
              cases hb : em.event.bump? with
              | none => rfl
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
                  (simp [peBar, gridBar, intraBar]; rfl)
            cntMetaDeliv := fun r' => by
              rw [htr, counterValue_append_one, inv.cntMetaDeliv r']
              cases hb : em.event.bump? with
              | none => rfl
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
                  (simp [peBar, gridBar, intraBar]; rfl)
            cntGridBar := fun r' => by
              rw [htr, counterValue_append_one, inv.cntGridBar r', gridBarCount_update_meta]
              cases hb : em.event.bump? with
              | none =>
                have h2 : g.mEmit r ≠ 2 := fun h => by have := hcls.2.2.2.2.1 (Or.inl h); rw [hb] at this; cases this
                have h24 : g.mEmit r ≠ 24 := fun h => by have := hcls.2.2.2.2.1 (Or.inr (Or.inl h)); rw [hb] at this; cases this
                have h29 : g.mEmit r ≠ 29 := fun h => by have := hcls.2.2.2.2.1 (Or.inr (Or.inr h)); rw [hb] at this; cases this
                simp [h2, h24, h29]
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨h0, rfl⟩ | ⟨h2, rfl⟩ | ⟨h22, rfl⟩ | ⟨h24, rfl⟩ | ⟨h29, rfl⟩ | ⟨h31, rfl⟩
                · simp [peBar_ne_gridBar, h0]
                · by_cases hr' : r' = r
                  · subst hr'; simp [h2, SignalOp.apply]
                  · have hne : gridBar r ≠ gridBar r' := fun heq => by simp [gridBar] at heq; exact hr' (Fin.ext heq.symm)
                    simp [hne, hr']
                · simp [(gridBar_ne_intraBar r' (nodeOf r)).symm, h22]
                · by_cases hr' : r' = r
                  · subst hr'; simp [h24, SignalOp.apply]
                  · have hne : gridBar r ≠ gridBar r' := fun heq => by simp [gridBar] at heq; exact hr' (Fin.ext heq.symm)
                    simp [hne, hr']
                · by_cases hr' : r' = r
                  · subst hr'; simp [h29, SignalOp.apply]
                  · have hne : gridBar r ≠ gridBar r' := fun heq => by simp [gridBar] at heq; exact hr' (Fin.ext heq.symm)
                    simp [hne, hr']
                · simp [peBar_ne_gridBar, h31]
            cntIntraBar := fun n => by
              rw [htr, counterValue_append_one, inv.cntIntraBar n, intraBarCount_update_meta]
              cases hb : em.event.bump? with
              | none =>
                have h22 : g.mEmit r ≠ 22 := fun h => by have := hcls.2.2.2.2.2.1 h; rw [hb] at this; cases this
                simp [h22]
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨h0, rfl⟩ | ⟨h2, rfl⟩ | ⟨h22, rfl⟩ | ⟨h24, rfl⟩ | ⟨h29, rfl⟩ | ⟨h31, rfl⟩
                · simp [peBar_ne_intraBar, h0]
                · simp [gridBar_ne_intraBar, h2]
                · by_cases hn : nodeOf r = n
                  · subst hn; simp [h22, SignalOp.apply]
                  · have hne : intraBar (nodeOf r) ≠ intraBar n := fun heq => by simp [intraBar] at heq; exact hn (Fin.ext heq)
                    simp [hne, hn]
                · simp [gridBar_ne_intraBar, h24]
                · simp [gridBar_ne_intraBar, h29]
                · simp [peBar_ne_intraBar, h31]
            cntPeBar := by
              rw [htr, counterValue_append_one, inv.cntPeBar, peBarCount_update_meta]
              cases hb : em.event.bump? with
              | none =>
                have h0 : g.mEmit r ≠ 0 := fun h => by have := hcls.2.2.2.1 (Or.inl h); rw [hb] at this; cases this
                have h31 : g.mEmit r ≠ 31 := fun h => by have := hcls.2.2.2.1 (Or.inr h); rw [hb] at this; cases this
                simp [h0, h31]
              | some b =>
                rcases hcls.2.2.1 b hb with ⟨h0, rfl⟩ | ⟨h2, rfl⟩ | ⟨h22, rfl⟩ | ⟨h24, rfl⟩ | ⟨h29, rfl⟩ | ⟨h31, rfl⟩
                · simp [h0, SignalOp.apply]
                · simp [(peBar_ne_gridBar r).symm, h2]
                · simp [(peBar_ne_intraBar (nodeOf r)).symm, h22]
                · simp [(peBar_ne_gridBar r).symm, h24]
                · simp [(peBar_ne_gridBar r).symm, h29]
                · simp [h31, SignalOp.apply]
            ordGrid1 := fun r' hgt => by
              obtain ⟨h1, h2⟩ := inv.ordGrid1 r' hgt
              dsimp [g']; by_cases hr' : r' = r
              · subst hr'; simp [Function.update_self, Function.update_of_ne (Nat.ne_of_lt h1), h2]; omega
              · simp [Function.update_of_ne hr', h1, h2]
            ordGrid2 := fun r' hgt => by
              obtain ⟨h1, h2⟩ := inv.ordGrid2 r' hgt
              dsimp [g']; by_cases hr' : r' = r
              · subst hr'; simp [Function.update_self, Function.update_of_ne (Nat.ne_of_lt h1), h2]; omega
              · simp [Function.update_of_ne hr', h1, h2]
            ordIntra := fun n a b hna hnb hgt => by
              dsimp [g'] at hgt ⊢
              by_cases hb : b = r
              · subst hb; simp only [Function.update_self] at hgt ⊢
                by_cases h23 : g.mEmit b = 23
                · rw [h23, Function.update_self]
                  have hev := hcls.2.2.2.2.2.2.2.2.2.2 h23
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    have hcnt : Counter.value (repairedLaunch reach p w).initialCount s.trace (intraBar (nodeOf b)) = old := by
                      simpa [Machine.count?, intraBar] using hread
                    rw [inv.cntIntraBar (nodeOf b)] at hcnt; subst hcnt
                    simp only [Cmp.holds, Ghost.intraBarCount] at hena
                    have ha22 : 22 < g.mEmit a := by
                      have h0 : 22 < g.mEmit (rankOf (nodeOf b) 0) := by split_ifs at hena <;> omega
                      have h1 : 22 < g.mEmit (rankOf (nodeOf b) 1) := by split_ifs at hena <;> omega
                      have haEq : a = rankOf (nodeOf b) (localRankOf a) := by
                        rw [hnb, ← hna, rankOf_node_local]
                      rw [haEq]
                      rcases fin2_cases (localRankOf a) with hlr | hlr <;> rw [hlr]
                      · exact h0
                      · exact h1
                    by_cases hab : a = b
                    · subst hab
                      rw [Function.update_self, Function.update_self, Function.update_of_ne (by decide : (22 : Nat) ≠ 23)]
                      exact ⟨by omega, (inv.mEmitAt a 22 ha22).1⟩
                    · rw [Function.update_of_ne hab, Function.update_of_ne hab]
                      exact ⟨ha22, (inv.mEmitAt a 22 ha22).1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (by omega : (23 : Nat) ≠ g.mEmit b)]
                  obtain ⟨h1, h2⟩ := inv.ordIntra n a b hna hnb (by omega)
                  by_cases hab : a = b
                  · subst hab
                    rw [Function.update_self, Function.update_self, Function.update_of_ne (Nat.ne_of_lt h1)]
                    exact ⟨by omega, h2⟩
                  · rw [Function.update_of_ne hab, Function.update_of_ne hab]
                    exact ⟨h1, h2⟩
              · simp only [Function.update_of_ne hb] at hgt ⊢
                obtain ⟨h1, h2⟩ := inv.ordIntra n a b hna hnb hgt
                by_cases ha : a = r
                · subst ha
                  rw [Function.update_self, Function.update_self, Function.update_of_ne (Nat.ne_of_lt h1)]
                  exact ⟨by omega, h2⟩
                · rw [Function.update_of_ne ha, Function.update_of_ne ha]
                  exact ⟨h1, h2⟩
            ordMetaSplit := fun d0 s0 hgt => by
              dsimp [g'] at hgt ⊢; by_cases hd : d0 = r
              · subst hd; simp only [Function.update_self] at hgt ⊢
                by_cases hstEq : g.mEmit d0 = 12 + 2 * s0.val
                · rw [hstEq, Function.update_self]
                  have hev := hcls.2.2.2.2.2.2.1 s0 hstEq
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, ↓reduceIte, Option.some.injEq] at hread
                    subst hread; simp only [Cmp.holds] at hena
                    have hdel : g.deliv (.split s0 d0) = true := by
                      cases h' : g.deliv (.split s0 d0)
                      · rw [h'] at hena; simp at hena
                      · rfl
                    exact ⟨hdel, (inv.delivAt (.split s0 d0) hdel).2.2.1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (Ne.symm hstEq)]
                  exact inv.ordMetaSplit d0 s0 (by omega)
              · simp only [Function.update_of_ne hd] at hgt ⊢; exact inv.ordMetaSplit d0 s0 hgt
            ordMetaOffset := fun d0 s0 hgt => by
              dsimp [g'] at hgt ⊢; by_cases hd : d0 = r
              · subst hd; simp only [Function.update_self] at hgt ⊢
                by_cases hstEq : g.mEmit d0 = 13 + 2 * s0.val
                · rw [hstEq, Function.update_self]
                  have hev := hcls.2.2.2.2.2.2.2.1 s0 hstEq
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same,
                      show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, Option.some.injEq] at hread
                    subst hread; simp only [Cmp.holds] at hena
                    have hdel : g.deliv (.offset s0 d0) = true := by
                      cases h' : g.deliv (.offset s0 d0)
                      · rw [h'] at hena; simp at hena
                      · rfl
                    exact ⟨hdel, (inv.delivAt (.offset s0 d0) hdel).2.2.1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (Ne.symm hstEq)]
                  exact inv.ordMetaOffset d0 s0 (by omega)
              · simp only [Function.update_of_ne hd] at hgt ⊢; exact inv.ordMetaOffset d0 s0 hgt
            ordPushQuiet0 := inv.ordPushQuiet0
            ordPushQuiet1 := inv.ordPushQuiet1
            ordRelayWait := fun rl sn hgt => by
              dsimp [g'] at hgt ⊢; by_cases hrl : rl = r
              · subst hrl; simp only [Function.update_self] at hgt ⊢
                by_cases hstEq : g.mEmit rl = (if sn = 0 then 20 else 21)
                · rw [hstEq, Function.update_self]
                  have hev : em.event = .wait (.word (relaySigCell rl sn)) .ge 1 (.shmem .acquire) := by
                    fin_cases sn
                    · exact hcls.2.2.2.2.2.2.2.2.1 (by simpa using hstEq)
                    · exact hcls.2.2.2.2.2.2.2.2.2.1 (by simpa using hstEq)
                  cases fire with
                  | wait _ _ _ _ _ old hread hena =>
                    simp only [Event.wait.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    simp only [Machine.count?, inv.memRelaySig, MemCell.readAs_of_same, Option.some.injEq] at hread
                    subst hread; simp only [Cmp.holds] at hena
                    have hem : g.relaySigEmitted rl sn = true := by
                      cases he : g.relaySigEmitted rl sn
                      · rw [he] at hena; simp at hena
                      · rfl
                    unfold Ghost.relaySigEmitted Ghost.relaySigSrc Ghost.relaySigStep at hem
                    simp only [decide_eq_true_eq] at hem
                    exact ⟨hem, (inv.pEmitAt (rankOf sn (localRankOf rl)) _ hem).1⟩
                  | load | store | update | fence | bump | discardAdd | initiate => cases hev
                · rw [Function.update_of_ne (Ne.symm hstEq)]
                  exact inv.ordRelayWait rl sn (by omega)
              · simp only [Function.update_of_ne hrl] at hgt ⊢; exact inv.ordRelayWait rl sn hgt
            memInSplits := by rw [hmemEq]; exact inv.memInSplits
            memSendData := by rw [hmemEq]; exact inv.memSendData
            memPerNodeOff := by rw [hmemEq]; exact inv.memPerNodeOff
            memInOff := by rw [hmemEq]; exact inv.memInOff
            memRecvSplits := by rw [hmemEq]; exact inv.memRecvSplits
            memRecvOffsets := by rw [hmemEq]; exact inv.memRecvOffsets
            memOutSplits := by rw [hmemEq]; exact inv.memOutSplits
            memOutOff := by rw [hmemEq]; exact inv.memOutOff
            memMetaSig := by rw [hmemEq]; exact inv.memMetaSig
            memRelaySig := by rw [hmemEq]; exact inv.memRelaySig
            memRelayData := by rw [hmemEq]; exact inv.memRelayData
            memOutputData := by rw [hmemEq]; exact inv.memOutputData
            memFrame := by rw [hmemEq]; exact inv.memFrame }

private theorem repInv_step_fire {reach p w init g s a h tl k final values}
    (inv : RepInv reach p w init g s)
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (repairedLaunch reach p w) a s.toMachine (h :: tl) final values) :
    ∃ g', RepInv reach p w init g' { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
  cases hr : agentRole a with
  | none =>
    have := inv.pcNone a hr; rw [atPC] at this; cases this
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      exact repInv_step_fire_push inv atPC events
    · simp only [↓reduceIte] at ha; subst ha
      exact repInv_step_fire_meta inv atPC events

private theorem repInv_step_deliver {reach p w init g s pre post o b old}
    (hfits : p.FitsRelay)
    (inv : RepInv reach p w init g s)
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? (repairedLaunch reach p w).initialCount b.counter = some old) :
    ∃ g', RepInv reach p w init g' { s with
      mem := (let data := o.values.getD (o.transfer.src.map s.mem.cell)
              let copied := (o.transfer.dst.zip data).foldl (fun acc pv => w.put acc pv.1 pv.2) s.mem
              match b.counter with
              | .word q => w.put copied q (.of .nat (b.op.apply old b.amount))
              | _ => copied)
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoMem : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨tag, hti, hdFalse, hoOwn, hoTr, hoStart, hoVals⟩ := inv.pendingToTag o hoMem
  let g' : Ghost := { g with
    deliv := Function.update g.deliv tag true
    delivIdx := Function.update g.delivIdx tag s.history.length }
  let data := o.values.getD (o.transfer.src.map s.mem.cell)
  let copied := (o.transfer.dst.zip data).foldl (fun acc pv => w.put acc pv.1 pv.2) s.mem
  let mem' : DistState := match b.counter with
    | .word q => w.put copied q (.of .nat (b.op.apply old b.amount))
    | _ => copied
  have htr : Machine.trace { s with
      mem := mem', pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] } =
      s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hnodup' : ((pre ++ post).map Outstanding.start).Nodup := by
    have hnd := inv.pendingNodup
    rw [outstanding, List.map_append, List.map_cons, List.nodup_append] at hnd
    rw [List.map_append, List.nodup_append]
    exact ⟨hnd.1, (List.nodup_cons.mp hnd.2.1).2, fun a ha b' hb => hnd.2.2 a ha b' (List.mem_cons_of_mem _ hb)⟩
  have hmemOther : ∀ q, q ∉ o.transfer.dst → (∀ q', b.counter = .word q' → q ≠ q') → mem'.cell q = s.mem.cell q := by
    intro q hndst hnsig
    have hcop : copied.cell q = s.mem.cell q := by
      apply foldl_put_not_mem
      intro hmem
      obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp hmem
      exact hndst (List.of_mem_zip hpv).1
    dsimp [mem']
    cases hbc : b.counter with
    | word q' => rw [w.read_other _ _ _ _ (hnsig q' hbc), hcop]
    | phase _ _ | rendezvous _ | delivered _ => exact hcop
  have hmemTag :
      (∀ s0 d0, tag = .split s0 d0 →
        mem'.cell (recvSplitsCell d0 s0) = .of .nat (p.count s0 d0) ∧
        mem'.cell (metaSigCell d0 s0 0) = .of .nat 1 ∧
        ∀ q, q ≠ recvSplitsCell d0 s0 → q ≠ metaSigCell d0 s0 0 → mem'.cell q = s.mem.cell q) ∧
      (∀ s0 d0, tag = .offset s0 d0 →
        mem'.cell (recvOffsetsCell d0 s0) = .of .nat (p.perNodeOffset s0 d0) ∧
        mem'.cell (metaSigCell d0 s0 1) = .of .nat 1 ∧
        ∀ q, q ≠ recvOffsetsCell d0 s0 → q ≠ metaSigCell d0 s0 1 → mem'.cell q = s.mem.cell q) ∧
      (∀ s0 d0, tag = .data s0 d0 →
        (∀ k < p.count s0 d0 * p.H, mem'.cell (p.relayDataCell s0 d0 k) = init.cell (p.sendDataCell s0 d0 k)) ∧
        ∀ q, (∀ k < p.count s0 d0 * p.H, q ≠ p.relayDataCell s0 d0 k) → mem'.cell q = s.mem.cell q) ∧
      (∀ s0 d0, tag = .get s0 d0 →
        (∀ k < p.count s0 d0 * p.H, mem'.cell (p.outputDataCell s0 d0 k) = init.cell (p.sendDataCell s0 d0 k)) ∧
        ∀ q, (∀ k < p.count s0 d0 * p.H, q ≠ p.outputDataCell s0 d0 k) → mem'.cell q = s.mem.cell q) := by
    refine ⟨fun s0 d0 htg => ?_, fun s0 d0 htg => ?_, fun s0 d0 htg => ?_, fun s0 d0 htg => ?_⟩
    · subst htg
      simp only [hoTr, TxTag.transfer, splitPut, Option.some.injEq] at bound
      subst bound
      have hcnt := counter rfl
      simp only [Machine.count?, inv.memMetaSig, ↓reduceIte, hdFalse, Bool.false_eq_true,
        MemCell.readAs_of_same, Option.some.injEq] at hcnt
      subst hcnt
      have hcop : copied = w.put s.mem (recvSplitsCell d0 s0) (.of .nat (p.count s0 d0)) := by
        simp [copied, data, hoVals, hoTr, TxTag.transfer, splitPut, inv.memInSplits]
      refine ⟨?_, ?_, fun q h1 h2 => hmemOther q (by simp [hoTr, TxTag.transfer, splitPut, h1]) (fun q' h => by cases h; exact h2)⟩
      · dsimp [mem']; rw [hcop, w.read_other _ _ _ _ (by simp [recvSplitsCell, metaSigCell]), w.read_same]
      · dsimp [mem']; rw [w.read_same]; rfl
    · subst htg
      simp only [hoTr, TxTag.transfer, offsetPut, Option.some.injEq] at bound
      subst bound
      have hcnt := counter rfl
      simp only [Machine.count?, inv.memMetaSig, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, hdFalse,
        Bool.false_eq_true, MemCell.readAs_of_same, Option.some.injEq] at hcnt
      subst hcnt
      have h2seg : 2 < g.mSeg s0 := by
        unfold Ghost.tagInit at hti; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep] at hti
        have := (inv.mBounds s0).1; omega
      have hcop : copied = w.put s.mem (recvOffsetsCell d0 s0) (.of .nat (p.perNodeOffset s0 d0)) := by
        simp [copied, data, hoVals, hoTr, TxTag.transfer, offsetPut, inv.memPerNodeOff s0 d0 h2seg]
      refine ⟨?_, ?_, fun q h1 h2 => hmemOther q (by simp [hoTr, TxTag.transfer, offsetPut, h1]) (fun q' h => by cases h; exact h2)⟩
      · dsimp [mem']; rw [hcop, w.read_other _ _ _ _ (by simp [recvOffsetsCell, metaSigCell]), w.read_same]
      · dsimp [mem']; rw [w.read_same]; rfl
    · subst htg
      simp only [hoTr, TxTag.transfer, dataPut, Option.some.injEq] at bound
      subst bound
      have hmemEq : mem' = copied := rfl
      refine ⟨fun k hk => ?_, fun q hq => hmemOther q (by
        simp only [hoTr, TxTag.transfer, dataPut, List.mem_map, List.mem_range, not_exists, not_and]
        intro k' hk' heq; exact hq k' hk' heq.symm) (fun _ h => by cases h)⟩
      rw [hmemEq]
      have hdata : data = (List.range (p.count s0 d0 * p.H)).map (fun i => s.mem.cell (p.sendDataCell s0 d0 i)) := by
        simp [data, hoVals, hoTr, TxTag.transfer, dataPut]
      have hdst : o.transfer.dst = (List.range (p.count s0 d0 * p.H)).map (p.relayDataCell s0 d0) := by
        simp [hoTr, TxTag.transfer, dataPut]
      rw [← inv.memSendData s0 d0 k hk]
      dsimp only [copied]
      rw [hdata, hdst]
      apply foldl_put_mem w s.mem _
      · rw [List.map_fst_zip (by simp)]; exact nodup_map_relayDataCell p s0 d0 _
      · exact mem_zip_map_range (p.count s0 d0 * p.H) (p.relayDataCell s0 d0) (fun i => s.mem.cell (p.sendDataCell s0 d0 i)) hk
    · subst htg
      simp only [hoTr, TxTag.transfer, getTransfer, Option.some.injEq] at bound
      subst bound
      have hmemEq : mem' = copied := rfl
      refine ⟨fun k hk => ?_, fun q hq => hmemOther q (by
        simp only [hoTr, TxTag.transfer, getTransfer, List.mem_map, List.mem_range, not_exists, not_and]
        intro k' hk' heq; exact hq k' hk' heq.symm) (fun _ h => by cases h)⟩
      rw [hmemEq]
      apply foldl_put_mem w s.mem _
      · rw [hoTr]; simp only [TxTag.transfer, getTransfer, data, hoVals, Option.getD_some]
        rw [List.map_fst_zip (by simp)]; exact nodup_map_outputDataCell p s0 d0 _
      · rw [hoTr]; simp only [TxTag.transfer, getTransfer, data, hoVals, Option.getD_some]
        exact mem_zip_map_range (p.count s0 d0 * p.H) (p.outputDataCell s0 d0) (fun k => init.cell (p.sendDataCell s0 d0 k)) hk
  have hmemNotTag : ∀ q,
      (∀ s0 d0, tag = .split s0 d0 → q ≠ recvSplitsCell d0 s0 ∧ q ≠ metaSigCell d0 s0 0) →
      (∀ s0 d0, tag = .offset s0 d0 → q ≠ recvOffsetsCell d0 s0 ∧ q ≠ metaSigCell d0 s0 1) →
      (∀ s0 d0, tag = .data s0 d0 → ∀ k < p.count s0 d0 * p.H, q ≠ p.relayDataCell s0 d0 k) →
      (∀ s0 d0, tag = .get s0 d0 → ∀ k < p.count s0 d0 * p.H, q ≠ p.outputDataCell s0 d0 k) →
      mem'.cell q = s.mem.cell q := by
    intro q hsp hoff hda hgt
    cases tag with
    | split s0 d0 => exact (hmemTag.1 s0 d0 rfl).2.2 q (hsp s0 d0 rfl).1 (hsp s0 d0 rfl).2
    | offset s0 d0 => exact (hmemTag.2.1 s0 d0 rfl).2.2 q (hoff s0 d0 rfl).1 (hoff s0 d0 rfl).2
    | data s0 d0 => exact (hmemTag.2.2.1 s0 d0 rfl).2 q (hda s0 d0 rfl)
    | get s0 d0 => exact (hmemTag.2.2.2 s0 d0 rfl).2 q (hgt s0 d0 rfl)
  refine ⟨g', ?_⟩
  refine
    { mBounds := inv.mBounds
      pBounds := inv.pBounds
      pcNone := inv.pcNone
      pcMeta := inv.pcMeta
      pcPush := inv.pcPush
      mSegAt := fun r k hk => by
        obtain ⟨hlt, R, W, hat, hsp⟩ := inv.mSegAt r k hk
        exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hsp⟩
      mEmitAt := fun r k hk => by
        obtain ⟨hlt, st, hst, hat⟩ := inv.mEmitAt r k hk
        exact ⟨Nat.lt_trans hlt (by simp), st, hst, by rw [getElem?_append_old hlt]; exact hat⟩
      pSegAt := fun r k hk => by
        obtain ⟨hlt, R, W, hat, hsp⟩ := inv.pSegAt r k hk
        exact ⟨Nat.lt_trans hlt (by simp), R, W, by rw [getElem?_append_old hlt]; exact hat, hsp⟩
      pEmitAt := fun r k hk => by
        obtain ⟨hlt, st, hst, hat⟩ := inv.pEmitAt r k hk
        exact ⟨Nat.lt_trans hlt (by simp), st, hst, by rw [getElem?_append_old hlt]; exact hat⟩
      delivAt := fun tag' hd => by
        dsimp [g'] at hd ⊢; by_cases h' : tag' = tag
        · subst h'; simp only [Function.update_self]
          exact ⟨hti, repInv_tagInitIdx_lt_len inv hti, by simp,
            by rw [getElem?_append_new, hoOwn, hoTr, hoStart]; rfl⟩
        · simp only [Function.update_of_ne h'] at hd ⊢
          obtain ⟨hi, h1, h2, hat⟩ := inv.delivAt tag' hd
          exact ⟨hi, h1, Nat.lt_trans h2 (by simp), by rw [getElem?_append_old h2]; exact hat⟩
      mSegEmitLt := inv.mSegEmitLt
      mEmitSegLt := inv.mEmitSegLt
      pSegEmitLt := inv.pSegEmitLt
      pEmitSegLt := inv.pEmitSegLt
      histExhaust := fun i occ hi => by
        by_cases hlt : i < s.history.length
        · rw [getElem?_append_old hlt] at hi
          rcases inv.histExhaust i occ hi with h | h | h | h | ⟨tag', hd, rfl⟩
          · exact Or.inl h
          · exact Or.inr (Or.inl h)
          · exact Or.inr (Or.inr (Or.inl h))
          · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
          · have hne : tag' ≠ tag := fun heq => by subst heq; rw [hdFalse] at hd; cases hd
            exact or5_5 ⟨tag', by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne]⟩
        · have hiEq : i = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
          subst hiEq
          exact or5_5 ⟨tag, by simp [g'], by simp [g']⟩
      pendingNodup := hnodup'
      pendingOfTag := fun tag' hti' hd' => by
        dsimp [g'] at hd'
        have hne : tag' ≠ tag := fun heq => by subst heq; simp at hd'
        simp only [Function.update_of_ne hne] at hd'
        obtain ⟨o', ho', h1, h2, h3⟩ := inv.pendingOfTag tag' hti' hd'
        rw [outstanding] at ho'
        simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, h1, h2, h3⟩
        · exfalso; exact hne (repInv_tagInitIdx_inj inv hti' hti (h3.symm.trans hoStart))
        · exact ⟨o', List.mem_append_right _ hpost, h1, h2, h3⟩
      pendingToTag := fun o' ho' => by
        have hoMem' : o' ∈ s.pending := by
          rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
        obtain ⟨tag', hti', hd', h1, h2, h3, h4⟩ := inv.pendingToTag o' hoMem'
        have hneStart : o'.start ≠ o.start := by
          have hnd := inv.pendingNodup
          rw [outstanding, List.map_append, List.map_cons, List.nodup_append] at hnd
          intro heq
          rcases List.mem_append.mp ho' with hpre | hpost
          · exact hnd.2.2 o'.start (List.mem_map_of_mem hpre) o.start List.mem_cons_self heq
          · exact (List.nodup_cons.mp hnd.2.1).1 (heq ▸ List.mem_map_of_mem hpost)
        have hne : tag' ≠ tag := fun heq => by subst heq; exact hneStart (h3.trans hoStart.symm)
        exact ⟨tag', hti', by simp [g', Function.update_of_ne hne, hd'], h1, h2, h3, h4⟩
      cntPushDeliv := fun r' => by
        rw [htr, counterValue_append_one, inv.cntPushDeliv r', pushDelivCount_update g tag hdFalse r']
        simp only [Event.bump?, bound]
        cases tag with
        | split s0 d0 =>
          simp only [hoTr, TxTag.transfer, splitPut, Option.some.injEq] at bound; subst bound; simp
        | offset s0 d0 =>
          simp only [hoTr, TxTag.transfer, offsetPut, Option.some.injEq] at bound; subst bound; simp
        | data s0 d0 =>
          simp only [hoTr, TxTag.transfer, dataPut, Option.some.injEq] at bound; subst bound
          by_cases hs : s0 = r'
          · subst hs; simp [SignalOp.apply]
          · have hne : pushCta s0 ≠ pushCta r' := fun heq => by simp [pushCta] at heq; exact hs (Fin.ext heq)
            simp [hne, hs]
        | get s0 d0 =>
          simp only [hoTr, TxTag.transfer, getTransfer, Option.some.injEq] at bound; subst bound
          by_cases h1 : localRankOf s0 = 1 ∧ d0 = r'
          · obtain ⟨hlr, rfl⟩ := h1
            have hpull : pullCtaOf d0 s0 = pushCta d0 := by simp [pullCtaOf, hlr]
            simp [hpull, hlr, SignalOp.apply]
          · have hne : pullCtaOf d0 s0 ≠ pushCta r' := by
              unfold pullCtaOf; split_ifs with hlr0
              · simp [metaCta, pushCta]
              · intro heq; simp [pushCta] at heq
                exact h1 ⟨by have := (localRankOf s0).isLt; omega, Fin.ext heq⟩
            simp [hne, h1]
      cntMetaDeliv := fun r' => by
        rw [htr, counterValue_append_one, inv.cntMetaDeliv r', metaDelivCount_update g tag hdFalse r']
        simp only [Event.bump?, bound]
        cases tag with
        | split s0 d0 =>
          simp only [hoTr, TxTag.transfer, splitPut, Option.some.injEq] at bound; subst bound; simp
        | offset s0 d0 =>
          simp only [hoTr, TxTag.transfer, offsetPut, Option.some.injEq] at bound; subst bound; simp
        | data s0 d0 =>
          simp only [hoTr, TxTag.transfer, dataPut, Option.some.injEq] at bound; subst bound; simp [metaCta, pushCta]
        | get s0 d0 =>
          simp only [hoTr, TxTag.transfer, getTransfer, Option.some.injEq] at bound; subst bound
          by_cases h0 : localRankOf s0 = 0 ∧ d0 = r'
          · obtain ⟨hlr, rfl⟩ := h0
            have hpull : pullCtaOf d0 s0 = metaCta d0 := by simp [pullCtaOf, hlr]
            simp [hpull, hlr, SignalOp.apply]
          · have hne : pullCtaOf d0 s0 ≠ metaCta r' := by
              unfold pullCtaOf; split_ifs with hlr0
              · intro heq; simp [metaCta] at heq
                exact h0 ⟨hlr0, Fin.ext heq⟩
              · simp [metaCta, pushCta]
            simp [hne, h0]
      cntGridBar := fun r' => by
        rw [htr, counterValue_append_one, inv.cntGridBar r']
        simp only [Event.bump?, bound]
        cases tag with
        | split s0 d0 => simp only [hoTr, TxTag.transfer, splitPut, Option.some.injEq] at bound; subst bound; simp [gridBar]; rfl
        | offset s0 d0 => simp only [hoTr, TxTag.transfer, offsetPut, Option.some.injEq] at bound; subst bound; simp [gridBar]; rfl
        | data s0 d0 => simp only [hoTr, TxTag.transfer, dataPut, Option.some.injEq] at bound; subst bound; simp [gridBar]; rfl
        | get s0 d0 => simp only [hoTr, TxTag.transfer, getTransfer, Option.some.injEq] at bound; subst bound; simp [gridBar]; rfl
      cntIntraBar := fun n => by
        rw [htr, counterValue_append_one, inv.cntIntraBar n]
        simp only [Event.bump?, bound]
        cases tag with
        | split s0 d0 => simp only [hoTr, TxTag.transfer, splitPut, Option.some.injEq] at bound; subst bound; simp [intraBar]; rfl
        | offset s0 d0 => simp only [hoTr, TxTag.transfer, offsetPut, Option.some.injEq] at bound; subst bound; simp [intraBar]; rfl
        | data s0 d0 => simp only [hoTr, TxTag.transfer, dataPut, Option.some.injEq] at bound; subst bound; simp [intraBar]; rfl
        | get s0 d0 => simp only [hoTr, TxTag.transfer, getTransfer, Option.some.injEq] at bound; subst bound; simp [intraBar]; rfl
      cntPeBar := by
        rw [htr, counterValue_append_one, inv.cntPeBar]
        simp only [Event.bump?, bound]
        cases tag with
        | split s0 d0 => simp only [hoTr, TxTag.transfer, splitPut, Option.some.injEq] at bound; subst bound; simp [peBar]; rfl
        | offset s0 d0 => simp only [hoTr, TxTag.transfer, offsetPut, Option.some.injEq] at bound; subst bound; simp [peBar]; rfl
        | data s0 d0 => simp only [hoTr, TxTag.transfer, dataPut, Option.some.injEq] at bound; subst bound; simp [peBar]; rfl
        | get s0 d0 => simp only [hoTr, TxTag.transfer, getTransfer, Option.some.injEq] at bound; subst bound; simp [peBar]; rfl
      ordGrid1 := inv.ordGrid1
      ordGrid2 := inv.ordGrid2
      ordIntra := inv.ordIntra
      ordMetaSplit := fun d0 r0 hgt => by
        obtain ⟨hd, hlt⟩ := inv.ordMetaSplit d0 r0 hgt
        have hne : TxTag.split r0 d0 ≠ tag := fun heq => by subst heq; rw [hdFalse] at hd; cases hd
        simp [g', Function.update_of_ne hne, hd, hlt]
      ordMetaOffset := fun d0 r0 hgt => by
        obtain ⟨hd, hlt⟩ := inv.ordMetaOffset d0 r0 hgt
        have hne : TxTag.offset r0 d0 ≠ tag := fun heq => by subst heq; rw [hdFalse] at hd; cases hd
        simp [g', Function.update_of_ne hne, hd, hlt]
      ordPushQuiet0 := fun s0 d0 hnd hgt => by
        obtain ⟨hd, hlt⟩ := inv.ordPushQuiet0 s0 d0 hnd hgt
        have hne : TxTag.data s0 d0 ≠ tag := fun heq => by subst heq; rw [hdFalse] at hd; cases hd
        simp [g', Function.update_of_ne hne, hd, hlt]
      ordPushQuiet1 := fun s0 d0 hnd hgt => by
        obtain ⟨hd, hlt⟩ := inv.ordPushQuiet1 s0 d0 hnd hgt
        have hne : TxTag.data s0 d0 ≠ tag := fun heq => by subst heq; rw [hdFalse] at hd; cases hd
        simp [g', Function.update_of_ne hne, hd, hlt]
      ordRelayWait := inv.ordRelayWait
      memInSplits := fun r' d => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [inSplitsCell, recvSplitsCell], by simp [inSplitsCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [inSplitsCell, recvOffsetsCell], by simp [inSplitsCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [inSplitsCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [inSplitsCell, Params.outputDataCell, outputCell])]
        exact inv.memInSplits r' d
      memSendData := fun s0 d k hk => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [Params.sendDataCell, inputCell, recvSplitsCell], by simp [Params.sendDataCell, inputCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [Params.sendDataCell, inputCell, recvOffsetsCell], by simp [Params.sendDataCell, inputCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [Params.sendDataCell, inputCell, Params.outputDataCell, outputCell])]
        exact inv.memSendData s0 d k hk
      memPerNodeOff := fun r' d hgt => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [perNodeOffCell, recvSplitsCell], by simp [perNodeOffCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [perNodeOffCell, recvOffsetsCell], by simp [perNodeOffCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [perNodeOffCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [perNodeOffCell, Params.outputDataCell, outputCell])]
        exact inv.memPerNodeOff r' d hgt
      memInOff := fun r' d hgt => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [inOffCell, recvSplitsCell], by simp [inOffCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [inOffCell, recvOffsetsCell], by simp [inOffCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [inOffCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [inOffCell, Params.outputDataCell, outputCell])]
        exact inv.memInOff r' d hgt
      memRecvSplits := fun d r' hd => by
        dsimp [g'] at hd; by_cases h' : TxTag.split r' d = tag
        · exact (hmemTag.1 r' d h'.symm).1
        · simp only [Function.update_of_ne h'] at hd
          rw [hmemNotTag _ (fun s0 d0 htg => ⟨fun heq => by
              simp only [recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at heq
              exact h' (by rw [htg, Fin.ext heq.2.2, Fin.ext heq.1]),
              by simp [recvSplitsCell, metaSigCell]⟩)
            (fun _ _ _ => ⟨by simp [recvSplitsCell, recvOffsetsCell], by simp [recvSplitsCell, metaSigCell]⟩)
            (fun _ _ _ _ _ => by simp [recvSplitsCell, Params.relayDataCell, relayCell])
            (fun _ _ _ _ _ => by simp [recvSplitsCell, Params.outputDataCell, outputCell])]
          exact inv.memRecvSplits d r' hd
      memRecvOffsets := fun d r' hd => by
        dsimp [g'] at hd; by_cases h' : TxTag.offset r' d = tag
        · exact (hmemTag.2.1 r' d h'.symm).1
        · simp only [Function.update_of_ne h'] at hd
          rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [recvOffsetsCell, recvSplitsCell], by simp [recvOffsetsCell, metaSigCell]⟩)
            (fun s0 d0 htg => ⟨fun heq => by
              simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at heq
              exact h' (by rw [htg, Fin.ext heq.2.2, Fin.ext heq.1]),
              by simp [recvOffsetsCell, metaSigCell]⟩)
            (fun _ _ _ _ _ => by simp [recvOffsetsCell, Params.relayDataCell, relayCell])
            (fun _ _ _ _ _ => by simp [recvOffsetsCell, Params.outputDataCell, outputCell])]
          exact inv.memRecvOffsets d r' hd
      memOutSplits := fun d r' hgt => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [outSplitsCell, recvSplitsCell], by simp [outSplitsCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [outSplitsCell, recvOffsetsCell], by simp [outSplitsCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [outSplitsCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [outSplitsCell, Params.outputDataCell, outputCell])]
        exact inv.memOutSplits d r' hgt
      memOutOff := fun d r' hgt => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [outOffCell, recvSplitsCell], by simp [outOffCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [outOffCell, recvOffsetsCell], by simp [outOffCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [outOffCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [outOffCell, Params.outputDataCell, outputCell])]
        exact inv.memOutOff d r' hgt
      memMetaSig := fun d r' k => by
        by_cases h' : (if k = 0 then TxTag.split r' d else TxTag.offset r' d) = tag
        · have hup : g'.deliv (if k = 0 then TxTag.split r' d else TxTag.offset r' d) = true := by
            dsimp [g']; rw [h', Function.update_self]
          rw [hup]; simp only [↓reduceIte]
          rcases k with ⟨kv, hkv⟩
          interval_cases kv
          · simp only [Fin.mk_zero, ↓reduceIte] at h'; exact (hmemTag.1 r' d h'.symm).2.1
          · have hne0 : (⟨1, hkv⟩ : Fin 2) ≠ 0 := by intro h; cases h
            simp only [hne0, ↓reduceIte] at h'; exact (hmemTag.2.1 r' d h'.symm).2.1
        · have hup : g'.deliv (if k = 0 then TxTag.split r' d else TxTag.offset r' d) =
              g.deliv (if k = 0 then TxTag.split r' d else TxTag.offset r' d) := by
            simp [g', Function.update_of_ne h']
          rw [hup]
          rw [hmemNotTag _
            (fun s0 d0 htg => ⟨by simp [metaSigCell, recvSplitsCell], fun heq => by
              simp only [metaSigCell, Addr.mk.injEq, Space.global.injEq] at heq
              have hk0 : k = 0 := Fin.ext (by omega)
              have hs0 : r' = s0 := Fin.ext (by omega)
              have hd0 : d = d0 := Fin.ext heq.1
              exact h' (by simp [hk0, hs0, hd0, htg])⟩)
            (fun s0 d0 htg => ⟨by simp [metaSigCell, recvOffsetsCell], fun heq => by
              simp only [metaSigCell, Addr.mk.injEq, Space.global.injEq] at heq
              have hk1 : k = 1 := Fin.ext (by omega)
              have hs0 : r' = s0 := Fin.ext (by omega)
              have hd0 : d = d0 := Fin.ext heq.1
              exact h' (by simp [hk1, hs0, hd0, htg])⟩)
            (fun _ _ _ _ _ => by simp [metaSigCell, Params.relayDataCell, relayCell])
            (fun _ _ _ _ _ => by simp [metaSigCell, Params.outputDataCell, outputCell])]
          exact inv.memMetaSig d r' k
      memRelaySig := fun relay sn => by
        rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [relaySigCell, recvSplitsCell], by simp [relaySigCell, metaSigCell]⟩)
          (fun _ _ _ => ⟨by simp [relaySigCell, recvOffsetsCell], by simp [relaySigCell, metaSigCell]⟩)
          (fun _ _ _ _ _ => by simp [relaySigCell, Params.relayDataCell, relayCell])
          (fun _ _ _ _ _ => by simp [relaySigCell, Params.outputDataCell, outputCell])]
        exact inv.memRelaySig relay sn
      memRelayData := fun s0 d k hk hd => by
        dsimp [g'] at hd; by_cases h' : TxTag.data s0 d = tag
        · exact (hmemTag.2.2.1 s0 d h'.symm).1 k hk
        · simp only [Function.update_of_ne h'] at hd
          rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [Params.relayDataCell, relayCell, recvSplitsCell], by simp [Params.relayDataCell, relayCell, metaSigCell]⟩)
            (fun _ _ _ => ⟨by simp [Params.relayDataCell, relayCell, recvOffsetsCell], by simp [Params.relayDataCell, relayCell, metaSigCell]⟩)
            (fun s1 d1 htg k1 hk1 heq => by
              have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hk)
              obtain ⟨rfl, rfl, rfl⟩ := p.relayDataCell_inj hfits hH hk hk1 heq
              exact h' htg.symm)
            (fun _ _ _ _ _ => by simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell])]
          exact inv.memRelayData s0 d k hk hd
      memOutputData := fun s0 d k hk hd => by
        dsimp [g'] at hd; by_cases h' : TxTag.get s0 d = tag
        · exact (hmemTag.2.2.2 s0 d h'.symm).1 k hk
        · simp only [Function.update_of_ne h'] at hd
          rw [hmemNotTag _ (fun _ _ _ => ⟨by simp [Params.outputDataCell, outputCell, recvSplitsCell], by simp [Params.outputDataCell, outputCell, metaSigCell]⟩)
            (fun _ _ _ => ⟨by simp [Params.outputDataCell, outputCell, recvOffsetsCell], by simp [Params.outputDataCell, outputCell, metaSigCell]⟩)
            (fun _ _ _ _ _ => by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell])
            (fun s1 d1 htg k1 hk1 heq => by
              have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hk)
              obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk1 heq
              exact h' htg.symm)]
          exact inv.memOutputData s0 d k hk hd
      memFrame := fun q hnw => by
        rw [hmemNotTag q
          (fun s0 d0 _ => ⟨fun h => hnw (Or.inl ⟨d0, s0, Or.inr (Or.inr (Or.inl h))⟩),
            fun h => hnw (Or.inr (Or.inl ⟨d0, s0, 0, h⟩))⟩)
          (fun s0 d0 _ => ⟨fun h => hnw (Or.inl ⟨d0, s0, Or.inr (Or.inr (Or.inr (Or.inl h)))⟩),
            fun h => hnw (Or.inr (Or.inl ⟨d0, s0, 1, h⟩))⟩)
          (fun s0 d0 _ k hk h => hnw (Or.inr (Or.inr (Or.inr ⟨s0, d0, k, hk, Or.inl h⟩))))
          (fun s0 d0 _ k hk h => hnw (Or.inr (Or.inr (Or.inr ⟨s0, d0, k, hk, Or.inr h⟩))))]
        exact inv.memFrame q hnw }

private theorem repInv_run (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched f) :
    ∃ g, RepInv reach p w init g f := by
  suffices h : ∀ {s t : Config Nat} {cs}, Run (repairedLaunch reach p w) s cs t →
      (∃ g, RepInv reach p w init g s) → (∃ g', RepInv reach p w init g' t) from
    h run ⟨Ghost.init, repInv_init reach p w hinit⟩
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    rintro ⟨g, inv⟩
    apply ih
    cases stp with
    | segment atPC code _ _ success =>
      exact repInv_step_segment inv atPC code success
    | fire atPC _ events =>
      exact repInv_step_fire inv atPC events
    | deliver outstanding bound counter _ _ _ _ =>
      exact repInv_step_deliver hfits inv outstanding bound counter

/-! ## 8. Event-level P8 metadata agreement and zero-`CountingEdge` `DRF` -/

private theorem mem_iff_exists_getElem? {α : Type} {xs : List α} {x : α} (h : x ∈ xs) :
    ∃ i, i < xs.length ∧ xs[i]? = some x := by
  obtain ⟨i, hi, hget⟩ := List.getElem_of_mem h
  exact ⟨i, hi, by rw [List.getElem?_eq_getElem hi, hget]⟩

private theorem seg_access_iff {a R W q k m} :
    (Occurrence.segment a R W).access q k m ↔
      (k = .load ∧ m = .plain ∧ q ∈ R) ∨ (k = .store ∧ m = .plain ∧ q ∈ W) := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem seg_write_iff {a R W q k m} (hwr : k.writes = true) :
    (Occurrence.segment a R W).access q k m ↔ k = .store ∧ m = .plain ∧ q ∈ W := by
  cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hwr ⊢

private theorem mSeg_access_classify {reach p w init g s} (inv : RepInv reach p w init g s)
    {k : Nat} {r : Fin 4} (hk : k < g.mSeg r) {x : Occurrence}
    (hx : s.history[g.mSegIdx r k]? = some x) {q : Addr} {ka : AccessKind} {ma : Mode}
    (hacc : x.access q ka ma) :
    ma = .plain ∧
    ((k = 2 ∧ ((ka = .load ∧ ∃ d, q = inSplitsCell r d) ∨
               (ka = .store ∧ ∃ d, q = perNodeOffCell r d ∨ q = inOffCell r d))) ∨
     (k = 20 ∧ ((ka = .load ∧ ∃ s0, q = recvSplitsCell r s0 ∨ q = recvOffsetsCell r s0) ∨
                (ka = .store ∧ ∃ s0, q = outSplitsCell r s0 ∨ q = outOffCell r s0))) ∨
     ((k = 26 ∨ k = 27) ∧ ka = .load ∧
       ∃ s0, q = outSplitsCell r s0 ∨ q = outOffCell r s0 ∨ q = recvOffsetsCell r s0)) := by
  obtain ⟨_, R, W, hat, hsp⟩ := inv.mSegAt r k hk
  rw [hat] at hx; cases hx
  rw [seg_access_iff] at hacc
  by_cases h2 : k = 2
  · obtain ⟨hR, hW⟩ := hsp.1 h2
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨rfl, rfl, hq⟩
    · rw [hR] at hq; exact ⟨rfl, Or.inl ⟨h2, Or.inl ⟨rfl, hq⟩⟩⟩
    · rw [hW] at hq; exact ⟨rfl, Or.inl ⟨h2, Or.inr ⟨rfl, hq⟩⟩⟩
  by_cases h20 : k = 20
  · obtain ⟨hR, hW⟩ := hsp.2.1 h20
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨rfl, rfl, hq⟩
    · rw [hR] at hq; exact ⟨rfl, Or.inr (Or.inl ⟨h20, Or.inl ⟨rfl, hq⟩⟩)⟩
    · rw [hW] at hq; exact ⟨rfl, Or.inr (Or.inl ⟨h20, Or.inr ⟨rfl, hq⟩⟩)⟩
  by_cases h26 : k = 26
  · obtain ⟨hR, hW⟩ := hsp.2.2.1 h26
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨rfl, rfl, hq⟩
    · rw [hR] at hq; exact ⟨rfl, Or.inr (Or.inr ⟨Or.inl h26, rfl, rankOf 0 0, by simpa using hq⟩)⟩
    · rw [hW] at hq; exact False.elim hq
  by_cases h27 : k = 27
  · obtain ⟨hR, hW⟩ := hsp.2.2.2.1 h27
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨rfl, rfl, hq⟩
    · rw [hR] at hq; exact ⟨rfl, Or.inr (Or.inr ⟨Or.inr h27, rfl, rankOf 1 0, by simpa using hq⟩)⟩
    · rw [hW] at hq; exact False.elim hq
  · obtain ⟨hR, hW⟩ := hsp.2.2.2.2 h2 h20 h26 h27
    rcases hacc with ⟨_, _, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact False.elim hq
    · rw [hW] at hq; exact False.elim hq

private theorem pSeg_access_classify {reach p w init g s} (inv : RepInv reach p w init g s)
    {k : Nat} {r : Fin 4} (hk : k < g.pSeg r) {x : Occurrence}
    (hx : s.history[g.pSegIdx r k]? = some x) {q : Addr} {ka : AccessKind} {ma : Mode}
    (hacc : x.access q ka ma) :
    ka = .load ∧ ma = .plain ∧
    (((k = 2 ∨ k = 3 ∨ k = 7 ∨ k = 8) ∧
        ∃ d, q = inSplitsCell r d ∨ q = inOffCell r d ∨ q = perNodeOffCell r d) ∨
     ((k = 14 ∨ k = 15) ∧
        ∃ s0, q = outSplitsCell r s0 ∨ q = outOffCell r s0 ∨ q = recvOffsetsCell r s0)) := by
  obtain ⟨_, R, W, hat, hsp⟩ := inv.pSegAt r k hk
  rw [hat] at hx; cases hx
  rw [seg_access_iff] at hacc
  by_cases h2 : k = 2
  · obtain ⟨hR, hW⟩ := hsp.1 h2
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact ⟨rfl, rfl, Or.inl ⟨Or.inl h2, rankOf 0 0, by simpa using hq⟩⟩
    · rw [hW] at hq; exact False.elim hq
  by_cases h3 : k = 3
  · obtain ⟨hR, hW⟩ := hsp.2.1 h3
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact ⟨rfl, rfl, Or.inl ⟨Or.inr (Or.inl h3), rankOf 0 1, by simpa using hq⟩⟩
    · rw [hW] at hq; exact False.elim hq
  by_cases h7 : k = 7
  · obtain ⟨hR, hW⟩ := hsp.2.2.1 h7
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact ⟨rfl, rfl, Or.inl ⟨Or.inr (Or.inr (Or.inl h7)), rankOf 1 0, by simpa using hq⟩⟩
    · rw [hW] at hq; exact False.elim hq
  by_cases h8 : k = 8
  · obtain ⟨hR, hW⟩ := hsp.2.2.2.1 h8
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact ⟨rfl, rfl, Or.inl ⟨Or.inr (Or.inr (Or.inr h8)), rankOf 1 1, by simpa using hq⟩⟩
    · rw [hW] at hq; exact False.elim hq
  by_cases h14 : k = 14
  · obtain ⟨hR, hW⟩ := hsp.2.2.2.2.1 h14
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact ⟨rfl, rfl, Or.inr ⟨Or.inl h14, rankOf 0 1, by simpa using hq⟩⟩
    · rw [hW] at hq; exact False.elim hq
  by_cases h15 : k = 15
  · obtain ⟨hR, hW⟩ := hsp.2.2.2.2.2.1 h15
    rcases hacc with ⟨rfl, rfl, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact ⟨rfl, rfl, Or.inr ⟨Or.inr h15, rankOf 1 1, by simpa using hq⟩⟩
    · rw [hW] at hq; exact False.elim hq
  · obtain ⟨hR, hW⟩ := hsp.2.2.2.2.2.2 h2 h3 h7 h8 h14 h15
    rcases hacc with ⟨_, _, hq⟩ | ⟨_, _, hq⟩
    · rw [hR] at hq; exact False.elim hq
    · rw [hW] at hq; exact False.elim hq

private theorem mEmit_access_classify {reach p w init g s} (inv : RepInv reach p w init g s)
    {k : Nat} {r : Fin 4} (hk : k < g.mEmit r) {x : Occurrence}
    (hx : s.history[g.mEmitIdx r k]? = some x) {q : Addr} {ka : AccessKind} {ma : Mode}
    (hacc : x.access q ka ma) :
    (ka = .load ∧ ma = .shmem .acquire ∧
      ((∃ (s0 : Fin 4) (k0 : Fin 2), k = 12 + 2 * s0.val + k0.val ∧ q = metaSigCell r s0 k0) ∨
       (∃ sn : Fin 2, k = (if sn = 0 then 20 else 21) ∧ q = relaySigCell r sn))) ∨
    (ka = .load ∧ ma = .plain ∧
      ∃ (sn : Fin 2) (kk : Nat), k = (if sn = 0 then 26 else 27) ∧
        kk < p.count (rankOf sn 0) r * p.H ∧ q = p.relayDataCell (rankOf sn 0) r kk) := by
  obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r k hk
  rw [hat] at hx; cases hx
  simp only [Occurrence.access] at hacc
  have hkLt : k < 33 := by have := (inv.mBounds r).2.2; omega
  interval_cases k <;>
    (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst;
      simp [Event.accesses, Bump.accesses, splitPut, offsetPut, getTransfer, peBar, gridBar, intraBar] at hacc)
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨0, 0, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨0, 1, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨1, 0, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨1, 1, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨2, 0, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨2, 1, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨3, 0, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inl ⟨3, 1, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inr ⟨0, rfl, rfl⟩⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, Or.inr ⟨1, rfl, rfl⟩⟩
  · obtain ⟨kk, hkk, rfl, hq, rfl⟩ := hacc; exact Or.inr ⟨rfl, rfl, 0, kk, rfl, hkk, hq.symm⟩
  · obtain ⟨kk, hkk, rfl, hq, rfl⟩ := hacc; exact Or.inr ⟨rfl, rfl, 1, kk, rfl, hkk, hq.symm⟩

private theorem pEmit_access_classify {reach p w init g s} (inv : RepInv reach p w init g s)
    {k : Nat} {r : Fin 4} (hk : k < g.pEmit r) {x : Occurrence}
    (hx : s.history[g.pEmitIdx r k]? = some x) {q : Addr} {ka : AccessKind} {ma : Mode}
    (hacc : x.access q ka ma) :
    (ka = .update ∧ ma = .shmem .release ∧
      ∃ tn : Fin 2, k = (if tn = 0 then 6 else 11) ∧ q = relaySigCell (relayOf r tn) (nodeOf r)) ∨
    (ka = .load ∧ ma = .plain ∧
      ∃ (sn : Fin 2) (kk : Nat), k = (if sn = 0 then 14 else 15) ∧
        kk < p.count (rankOf sn 1) r * p.H ∧ q = p.relayDataCell (rankOf sn 1) r kk) := by
  obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r k hk
  rw [hat] at hx; cases hx
  simp only [Occurrence.access] at hacc
  have hkLt : k < 19 := by have := (inv.pBounds r).2.2; omega
  interval_cases k <;>
    (simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
      List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hst; subst hst;
      simp [Event.accesses, Bump.accesses, dataPut, getTransfer, gridBar] at hacc)
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, 0, rfl, rfl⟩
  · rcases hacc with ⟨rfl, rfl, rfl⟩; exact Or.inl ⟨rfl, rfl, 1, rfl, rfl⟩
  · obtain ⟨kk, hkk, rfl, hq, rfl⟩ := hacc; exact Or.inr ⟨rfl, rfl, 0, kk, rfl, hkk, hq.symm⟩
  · obtain ⟨kk, hkk, rfl, hq, rfl⟩ := hacc; exact Or.inr ⟨rfl, rfl, 1, kk, rfl, hkk, hq.symm⟩

/-- Event-level P8 (post-wait): on every reachable run of `repairedLaunch reach`, once `metaCta d`
has passed its 8 SHMEM `waitMeta` waits (C3, L236–237), `recv_splits[d][s]` and `recv_offsets[d][s]`
equal the sender's `in_splits[s][d]` and `per_node_offsets[s][d]` for every source rank `s`. -/
theorem repaired_p8_after_meta_wait (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) {sched : Schedule} {f : Config Nat}
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched f)
    (d : Fin 4)
    (hwaited : ∀ s : Fin 4, ∀ k : Fin 2,
      (metaCta d, .wait (.word (metaSigCell d s k)) .ge 1 (.shmem .acquire)) ∈ f.trace) :
    ∀ s : Fin 4,
      f.mem.cell (recvSplitsCell d s) = .of .nat (p.count s d) ∧
      f.mem.cell (recvOffsetsCell d s) = .of .nat (p.perNodeOffset s d) := by
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  intro s
  have hmem0 : ∃ (i : Nat) (occ : Occurrence), f.history[i]? = some occ ∧
      Occurrence.event? occ = some (metaCta d, Event.wait (.word (metaSigCell d s 0)) .ge 1 (.shmem .acquire)) := by
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp (hwaited s 0)
    obtain ⟨i, _, hget⟩ := mem_iff_exists_getElem? hocc
    exact ⟨i, occ, hget, hev⟩
  have hmem1 : ∃ (i : Nat) (occ : Occurrence), f.history[i]? = some occ ∧
      Occurrence.event? occ = some (metaCta d, Event.wait (.word (metaSigCell d s 1)) .ge 1 (.shmem .acquire)) := by
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp (hwaited s 1)
    obtain ⟨i, _, hget⟩ := mem_iff_exists_getElem? hocc
    exact ⟨i, occ, hget, hev⟩
  have hsplit : 12 + 2 * s.val < g.mEmit d := by
    obtain ⟨i, occ, hi, hev⟩ := hmem0
    rcases inv.histExhaust i occ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
    · obtain ⟨_, R, W, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hev
    · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      have hact := (metaPlan_seg_sound true true true p r' st (List.mem_of_getElem? hst)).2.2
      rw [hact] at hev
      have hrEq : r' = d := by
        have := hev.1; simp [metaCta] at this; exact Fin.ext this
      subst hrEq
      have hkLt : k < 33 := by have := (inv.mBounds r').2.2; omega
      have hkEq : k = 12 + 2 * s.val := by
        have hEv := hev.2
        interval_cases k <;>
          (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
            List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
            Option.some.injEq] at hst; subst hst; simp at hEv)
        all_goals
          simp [metaSigCell, relaySigCell] at hEv; try omega
      omega
    · obtain ⟨_, R, W, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hev
    · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      have hact := (pushPlan_seg_sound true p r' st (List.mem_of_getElem? hst)).2.2
      rw [hact] at hev; simp [pushCta, metaCta] at hev
    · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hev
  have hoff : 13 + 2 * s.val < g.mEmit d := by
    obtain ⟨i, occ, hi, hev⟩ := hmem1
    rcases inv.histExhaust i occ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
    · obtain ⟨_, R, W, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hev
    · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      have hact := (metaPlan_seg_sound true true true p r' st (List.mem_of_getElem? hst)).2.2
      rw [hact] at hev
      have hrEq : r' = d := by
        have := hev.1; simp [metaCta] at this; exact Fin.ext this
      subst hrEq
      have hkLt : k < 33 := by have := (inv.mBounds r').2.2; omega
      have hkEq : k = 13 + 2 * s.val := by
        have hEv := hev.2
        interval_cases k <;>
          (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
            List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
            Option.some.injEq] at hst; subst hst; simp at hEv)
        all_goals
          simp [metaSigCell, relaySigCell] at hEv; try omega
      omega
    · obtain ⟨_, R, W, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hev
    · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      have hact := (pushPlan_seg_sound true p r' st (List.mem_of_getElem? hst)).2.2
      rw [hact] at hev; simp [pushCta, metaCta] at hev
    · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hev
  exact ⟨inv.memRecvSplits d s (inv.ordMetaSplit d s hsplit).1,
         inv.memRecvOffsets d s (inv.ordMetaOffset d s hoff).1⟩

/-- Event-level P8 (post-`computeOutMeta`): once `metaCta d` has executed its Phase 3 output
metadata computation (L241–265), `recv_splits`, `out_splits`, `recv_offsets`, and `out_offsets`
on rank `d` all agree with the sender tables, and remain invariant at every subsequent read and
completion point. -/
theorem repaired_p8_after_compute_out_meta (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) {sched : Schedule} {f : Config Nat}
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched f)
    (d : Fin 4)
    (hcomp : Occurrence.segment (metaCta d) (computeOutMetaReads d) (computeOutMetaWrites d) ∈ f.history) :
    ∀ s : Fin 4,
      f.mem.cell (recvSplitsCell d s) = .of .nat (p.count s d) ∧
      f.mem.cell (outSplitsCell d s) = .of .nat (p.count s d) ∧
      f.mem.cell (recvOffsetsCell d s) = .of .nat (p.perNodeOffset s d) ∧
      f.mem.cell (outOffCell d s) = .of .nat (p.recvOffset d s) := by
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  obtain ⟨i, _, hi⟩ := mem_iff_exists_getElem? hcomp
  have h20 : 20 < g.mSeg d := by
    rcases inv.histExhaust i _ hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
    · obtain ⟨_, R, W, hat, hsp⟩ := inv.mSegAt r' k hk
      rw [hat] at hi
      have hseg := Occurrence.segment.inj (Option.some.inj hi)
      have hrEq : r' = d := by have := hseg.1; simp [metaCta] at this; exact Fin.ext this
      subst hrEq
      have hW : W = computeOutMetaWrites r' := hseg.2.2
      have hneW : computeOutMetaWrites r' ≠ ∅ := by
        intro h; have hmem : outSplitsCell r' 0 ∈ computeOutMetaWrites r' := ⟨0, Or.inl rfl⟩
        rw [h] at hmem; exact hmem
      have hneBW : computeOutMetaWrites r' ≠ buildMetaWrites r' := by
        intro h; have hmem : outSplitsCell r' 0 ∈ computeOutMetaWrites r' := ⟨0, Or.inl rfl⟩
        rw [h] at hmem; rcases hmem with ⟨_, h1 | h1⟩ <;> simp [outSplitsCell, perNodeOffCell, inOffCell] at h1
      have hk20 : k = 20 := by
        by_contra hne20
        by_cases h2 : k = 2
        · exact hneBW (hW ▸ (hsp.1 h2).2)
        by_cases h26 : k = 26
        · exact hneW (hW ▸ (hsp.2.2.1 h26).2)
        by_cases h27 : k = 27
        · exact hneW (hW ▸ (hsp.2.2.2.1 h27).2)
        exact hneW (hW ▸ (hsp.2.2.2.2 h2 hne20 h26 h27).2)
      omega
    · obtain ⟨_, _, _, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi
      have := (Occurrence.segment.inj (Option.some.inj hi)).1; simp [pushCta, metaCta] at this
    · obtain ⟨_, _, _, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
  have hmEmit20 : 20 ≤ g.mEmit d := by have := (inv.mBounds d).2.1; omega
  intro s
  exact ⟨inv.memRecvSplits d s (inv.ordMetaSplit d s (by omega)).1,
         inv.memOutSplits d s h20,
         inv.memRecvOffsets d s (inv.ordMetaOffset d s (by omega)).1,
         inv.memOutOff d s h20⟩

/-- Event-level P8 (completion): on every complete run of `repairedLaunch reach`, every receiver
rank's received split and offset tables agree with the sender's transmitted tables (`CountsAgree`
and `OffsetsAgree`). -/
theorem repaired_p8_complete (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) {sched : Schedule} {final : Config Nat}
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree p final.mem ∧ OffsetsAgree p final.mem := by
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  have hm34 : ∀ d : Fin 4, g.mSeg d = 34 ∧ g.mEmit d = 33 := fun d => by
    have hnone := hcomp.1 (metaCta d)
    rcases inv.pcMeta d with ⟨_, h⟩ | ⟨_, _, _, _, h⟩ | ⟨h1, h2, _⟩
    · rw [hnone] at h; cases h
    · rw [hnone] at h; cases h
    · exact ⟨h1, h2⟩
  refine ⟨fun d s => ?_, fun d s => ?_⟩
  · have h34 := hm34 d
    exact ⟨inv.memRecvSplits d s (inv.ordMetaSplit d s (by omega)).1,
           inv.memOutSplits d s (by omega)⟩
  · have h34 := hm34 d
    exact ⟨inv.memRecvOffsets d s (inv.ordMetaOffset d s (by omega)).1,
           inv.memOutOff d s (by omega)⟩

/-! ### Happens-before builders (zero direct `CountingEdge`s; valid for arbitrary `reach : ShmemReach`) -/

private theorem hb_po {l : Launch Nat} {h : History} {q : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h q i j :=
  .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_init_deliv {reach p w init g s} (inv : RepInv reach p w init g s)
    (q : Addr) {tag : TxTag} (hd : g.deliv tag = true) :
    HB (repairedLaunch reach p w) s.history q (g.tagInitIdx tag) (g.delivIdx tag) := by
  obtain ⟨hti, hlt, _, hdel⟩ := inv.delivAt tag hd
  have hstEv : s.history[g.tagInitIdx tag]? = some (.issued tag.owner ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
    unfold Ghost.tagInit at hti; simp only [decide_eq_true_eq] at hti
    unfold Ghost.tagInitIdx
    have hplan := TxTag.getElem_plan p tag
    cases hm : tag.isMeta <;> simp only [hm, ↓reduceIte, Bool.false_eq_true] at hti hplan ⊢
    · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt tag.rank tag.initStep hti
      rw [hplan] at hst; cases hst
      have hown : pushCta tag.rank = tag.owner := by simp [tag.owner_eq, hm]
      dsimp only at hat; rw [hown] at hat; exact hat
    · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt tag.rank tag.initStep hti
      rw [hplan] at hst; cases hst
      have hown : metaCta tag.rank = tag.owner := by simp [tag.owner_eq, hm]
      dsimp only at hat; rw [hown] at hat; exact hat
  exact .single ⟨_, _, hstEv, hdel, hlt, Or.inr (Or.inr (Or.inl ⟨tag.owner, tag.transfer p, rfl, rfl⟩))⟩

/-- CountP helper for `RoundEdge` arrival counts on `gridBar r`. -/
private theorem countP_filterMap_take_eq {α β : Type} (xs : List α) (f : α → Option β) (P : β → Bool)
    {n : Nat} (hn : n ≤ xs.length) :
    ((xs.take n).filterMap f).countP P =
      (List.range n).countP (fun i => match xs[i]? >>= f with | some b => P b | none => false) := by
  induction n with
  | zero => simp
  | succ m ih =>
    rw [List.take_succ_eq_append_getElem (by omega), List.filterMap_append, List.countP_append,
      List.range_succ, List.countP_append, ih (by omega)]
    simp only [List.filterMap_cons, List.filterMap_nil, List.countP_cons, List.countP_nil,
      List.getElem?_eq_getElem (by omega : m < xs.length), Option.bind_eq_bind, Option.bind_some]
    cases hf : f xs[m] <;> simp [hf]

private theorem countP_range_eq_one {n a : Nat} {P : Nat → Bool} (ha : a < n)
    (hpa : P a = true) (hother : ∀ i < n, i ≠ a → P i = false) :
    (List.range n).countP P = 1 := by
  have hgen : ∀ k ≤ n, (List.range k).countP P = if a < k then 1 else 0 := by
    intro k hk
    induction k with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.countP_append, ih (by omega)]
      simp only [List.countP_cons, List.countP_nil]
      by_cases hma : m = a
      · subst hma; simp [hpa]
      · have hpf := hother m (by omega) hma
        simp [hpf]; split_ifs <;> omega
  simpa [ha] using hgen n (Nat.le_refl n)

private theorem countP_range_eq_two {n a b : Nat} {P : Nat → Bool} (hab : a < b) (hb : b < n)
    (hpa : P a = true) (hpb : P b = true) (hother : ∀ i < n, i ≠ a → i ≠ b → P i = false) :
    (List.range n).countP P = 2 := by
  have hgen : ∀ k ≤ n, (List.range k).countP P = (if a < k then 1 else 0) + (if b < k then 1 else 0) := by
    intro k hk
    induction k with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.countP_append, ih (by omega)]
      simp only [List.countP_cons, List.countP_nil]
      by_cases hma : m = a
      · subst hma; simp [hpa]; split_ifs <;> omega
      by_cases hmb : m = b
      · subst hmb; simp [hpb]; split_ifs <;> omega
      have hpf := hother m (by omega) hma hmb
      simp [hpf]; split_ifs <;> omega
  simpa [Nat.lt_trans hab hb, hb] using hgen n (Nat.le_refl n)

private theorem countP_range_ge_one {n a : Nat} {P : Nat → Bool} (ha : a < n) (hpa : P a = true) :
    1 ≤ (List.range n).countP P := by
  have hmem : a ∈ List.range n := List.mem_range.mpr ha
  exact Nat.succ_le_of_lt (List.countP_pos_iff.mpr ⟨a, hmem, hpa⟩)

private theorem countP_range_ge_two {n a b : Nat} {P : Nat → Bool} (hab : a < b) (hb : b < n)
    (hpa : P a = true) (hpb : P b = true) :
    2 ≤ (List.range n).countP P := by
  have hgen : ∀ k ≤ n, (if a < k then 1 else 0) + (if b < k then 1 else 0) ≤ (List.range k).countP P := by
    intro k hk
    induction k with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.countP_append]
      simp only [List.countP_cons, List.countP_nil]
      have ihm := ih (by omega)
      by_cases hma : m = a
      · subst hma; simp only [hpa, ↓reduceIte]; split_ifs at ihm ⊢ <;> omega
      by_cases hmb : m = b
      · subst hmb; simp only [hpb, ↓reduceIte]; split_ifs at ihm ⊢ <;> omega
      split_ifs at ihm ⊢ <;> omega
  have h := hgen n (Nat.le_refl n)
  simp [Nat.lt_trans hab hb, hb] at h
  exact h

private theorem gridBar_bumps_classify {reach p w init g s} (inv : RepInv reach p w init g s) (r : Fin 4)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = gridBar r) :
    (ae = (metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ((2 < g.mEmit r ∧ i = g.mEmitIdx r 2) ∨
       (24 < g.mEmit r ∧ i = g.mEmitIdx r 24) ∨
       (29 < g.mEmit r ∧ i = g.mEmitIdx r 29))) ∨
    (ae = (pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ((0 < g.pEmit r ∧ i = g.pEmitIdx r 0) ∨
       (12 < g.pEmit r ∧ i = g.pEmitIdx r 12) ∨
       (17 < g.pEmit r ∧ i = g.pEmitIdx r 17))) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hact := (metaPlan_seg_sound true true true p r' st (List.mem_of_getElem? hst)).2.2
    have hcls := metaPlan_fire_classify p r' (by have := (inv.mBounds r').2.2; omega) hst
    rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨rfl, rfl⟩ | ⟨_, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨_, rfl⟩
    · exact absurd hbc (peBar_ne_gridBar r)
    · have hrEq : r' = r := by simp [gridBar] at hbc; exact Fin.ext hbc
      subst hrEq
      have hev : st.emit.event = .bump ⟨gridBar r', .add, 1, .atomic .gpu .release⟩ := by
        simp [repMetaPlan, metaPlan, mkStep] at hst; subst hst; rfl
      exact Or.inl ⟨Prod.ext hact hev, Or.inl ⟨hk, rfl⟩⟩
    · exact absurd hbc.symm (gridBar_ne_intraBar r (nodeOf r'))
    · have hrEq : r' = r := by simp [gridBar] at hbc; exact Fin.ext hbc
      subst hrEq
      have hev : st.emit.event = .bump ⟨gridBar r', .add, 1, .atomic .gpu .release⟩ := by
        simp [repMetaPlan, metaPlan, mkStep] at hst; subst hst; rfl
      exact Or.inl ⟨Prod.ext hact hev, Or.inr (Or.inl ⟨hk, rfl⟩)⟩
    · have hrEq : r' = r := by simp [gridBar] at hbc; exact Fin.ext hbc
      subst hrEq
      have hev : st.emit.event = .bump ⟨gridBar r', .add, 1, .atomic .gpu .release⟩ := by
        simp [repMetaPlan, metaPlan, mkStep] at hst; subst hst; rfl
      exact Or.inl ⟨Prod.ext hact hev, Or.inr (Or.inr ⟨hk, rfl⟩)⟩
    · exact absurd hbc (peBar_ne_gridBar r)
  · obtain ⟨_, R, W, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hact := (pushPlan_seg_sound true p r' st (List.mem_of_getElem? hst)).2.2
    have hcls := pushPlan_fire_classify p r' (by have := (inv.pBounds r').2.2; omega) hst
    rcases hcls.2.2.1 b hb with ⟨rfl, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · have hrEq : r' = r := by simp [gridBar] at hbc; exact Fin.ext hbc
      subst hrEq
      have hev : st.emit.event = .bump ⟨gridBar r', .add, 1, .atomic .gpu .release⟩ := by
        simp [repPushPlan, pushPlan, mkStep] at hst; subst hst; rfl
      exact Or.inr ⟨Prod.ext hact hev, Or.inl ⟨hk, rfl⟩⟩
    · simp [gridBar] at hbc
    · simp [gridBar] at hbc
    · have hrEq : r' = r := by simp [gridBar] at hbc; exact Fin.ext hbc
      subst hrEq
      have hev : st.emit.event = .bump ⟨gridBar r', .add, 1, .atomic .gpu .release⟩ := by
        simp [repPushPlan, pushPlan, mkStep] at hst; subst hst; rfl
      exact Or.inr ⟨Prod.ext hact hev, Or.inr (Or.inl ⟨hk, rfl⟩)⟩
    · have hrEq : r' = r := by simp [gridBar] at hbc; exact Fin.ext hbc
      subst hrEq
      have hev : st.emit.event = .bump ⟨gridBar r', .add, 1, .atomic .gpu .release⟩ := by
        simp [repPushPlan, pushPlan, mkStep] at hst; subst hst; rfl
      exact Or.inr ⟨Prod.ext hact hev, Or.inr (Or.inr ⟨hk, rfl⟩)⟩
  · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.bump?] at hb <;>
      (subst hb; simp [gridBar] at hbc)

private theorem hb_grid1 {reach p w init g s} (inv : RepInv reach p w init g s) (q : Addr) (r : Fin 4)
    (h1 : 1 < g.pEmit r) :
    HB (repairedLaunch reach p w) s.history q (g.mEmitIdx r 2) (g.pEmitIdx r 1) := by
  obtain ⟨hm2, hlt⟩ := inv.ordGrid1 r h1
  obtain ⟨hlti, stm, hstm, hati⟩ := inv.mEmitAt r 2 hm2
  obtain ⟨hltj, stp, hstp, hatj⟩ := inv.pEmitAt r 1 h1
  have hstM : stm = ⟨buildMetaSeg r, ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩ := by
    simp [repMetaPlan, metaPlan, mkStep] at hstm; exact hstm.symm
  have hstP : stp = ⟨idleSeg (pushCta r), ⟨pushCta r, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire), .noValue⟩⟩ := by
    simp [repPushPlan, pushPlan, mkStep] at hstp; exact hstp.symm
  have hp0lt : g.pEmitIdx r 0 < g.pEmitIdx r 1 := repInv_pEmitIdx_lt inv (by omega) h1
  obtain ⟨_, stp0, hstp0, hatp0⟩ := inv.pEmitAt r 0 (by omega)
  have hstP0 : stp0 = ⟨idleSeg (pushCta r), ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩ := by
    simp [repPushPlan, pushPlan, mkStep] at hstp0; exact hstp0.symm
  have hros : (repairedLaunch reach p w).roster (gridBar r) = some [metaCta r, pushCta r] := by
    fin_cases r <;> rfl
  refine .single ⟨_, _, hati, hatj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, metaCta r, pushCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    [metaCta r, pushCta r], 1, trivial, hros, ?_, by simp, by simp, rfl, Nat.zero_lt_one, hlt,
    by rw [hati, hstM]; rfl, by rw [hatj, hstP]; rfl, ?_, ?_, ?_⟩
  · simp [metaCta, pushCta]
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.pEmitIdx r 1 := by simp at hidxLt; omega
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp, rfl⟩
    · rw [heq]; exact ⟨by simp, rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (by omega : g.mEmitIdx r 2 + 1 ≤ s.history.length)]
      apply countP_range_eq_one (Nat.lt_succ_self _)
      · simp [hati, hstM, Occurrence.event?, Event.bump?]
      · intro idx hidx hne
        cases hx : s.history[idx]? with
        | none => rfl
        | some occ =>
          simp only [Option.bind_eq_bind, Option.bind_some]
          cases hev : occ.event? with
          | none => rfl
          | some ae =>
            simp only [decide_eq_false_iff_not, not_and]
            intro hact hbEq
            rcases gridBar_bumps_classify inv r hx hev hbEq rfl with ⟨_, hcases⟩ | ⟨heq, _⟩
            · rcases hcases with ⟨_, h0⟩ | ⟨h24, h0⟩ | ⟨h29, h0⟩
              · exact hne h0
              · have := repInv_mEmitIdx_lt inv (by omega : 2 < 24) h24; omega
              · have := repInv_mEmitIdx_lt inv (by omega : 2 < 29) h29; omega
            · rw [heq] at hact; simp [metaCta, pushCta] at hact
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (by omega : g.pEmitIdx r 1 ≤ s.history.length)]
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · apply countP_range_ge_one hlt
        simp [hati, hstM, Occurrence.event?, Event.bump?]
      · apply countP_range_ge_one hp0lt
        simp [hatp0, hstP0, Occurrence.event?, Event.bump?]
  · exact ⟨rfl, rfl, rfl, rfl⟩

private theorem hb_grid2 {reach p w init g s} (inv : RepInv reach p w init g s) (q : Addr) (r : Fin 4)
    (h13 : 13 < g.pEmit r) :
    HB (repairedLaunch reach p w) s.history q (g.mEmitIdx r 24) (g.pEmitIdx r 13) := by
  obtain ⟨hm24, hlt⟩ := inv.ordGrid2 r h13
  obtain ⟨hlti, stm, hstm, hati⟩ := inv.mEmitAt r 24 hm24
  obtain ⟨hltj, stp, hstp, hatj⟩ := inv.pEmitAt r 13 h13
  have hm2lt : g.mEmitIdx r 2 < g.mEmitIdx r 24 := repInv_mEmitIdx_lt inv (by omega) hm24
  obtain ⟨_, stm2, hstm2, hatm2⟩ := inv.mEmitAt r 2 (by omega)
  have hp012 : g.pEmitIdx r 0 < g.pEmitIdx r 12 := repInv_pEmitIdx_lt inv (by omega) (by omega)
  have hp1213 : g.pEmitIdx r 12 < g.pEmitIdx r 13 := repInv_pEmitIdx_lt inv (by omega) h13
  obtain ⟨_, stp0, hstp0, hatp0⟩ := inv.pEmitAt r 0 (by omega)
  obtain ⟨_, stp12, hstp12, hatp12⟩ := inv.pEmitAt r 12 (by omega)
  have hstM : stm = ⟨idleSeg (metaCta r), ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩ := by
    simp [repMetaPlan, metaPlan, mkStep] at hstm; exact hstm.symm
  have hstM2 : stm2 = ⟨buildMetaSeg r, ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩ := by
    simp [repMetaPlan, metaPlan, mkStep] at hstm2; exact hstm2.symm
  have hstP : stp = ⟨idleSeg (pushCta r), ⟨pushCta r, .wait (gridBar r) .ge 4 (.atomic .gpu .acquire), .noValue⟩⟩ := by
    simp [repPushPlan, pushPlan, mkStep] at hstp; exact hstp.symm
  have hstP0 : stp0 = ⟨idleSeg (pushCta r), ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩ := by
    simp [repPushPlan, pushPlan, mkStep] at hstp0; exact hstp0.symm
  have hstP12 : stp12 = ⟨idleSeg (pushCta r), ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩⟩ := by
    simp [repPushPlan, pushPlan, mkStep] at hstp12; exact hstp12.symm
  have hros : (repairedLaunch reach p w).roster (gridBar r) = some [metaCta r, pushCta r] := by
    fin_cases r <;> rfl
  refine .single ⟨_, _, hati, hatj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, metaCta r, pushCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    [metaCta r, pushCta r], 2, trivial, hros, ?_, by simp, by simp, rfl, by omega, hlt,
    by rw [hati, hstM]; rfl, by rw [hatj, hstP]; rfl, ?_, ?_, ?_⟩
  · simp [metaCta, pushCta]
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.pEmitIdx r 13 := by simp at hidxLt; omega
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp, rfl⟩
    · rw [heq]; exact ⟨by simp, rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (by omega : g.mEmitIdx r 24 + 1 ≤ s.history.length)]
      apply countP_range_eq_two hm2lt (Nat.lt_succ_self _)
      · simp [hatm2, hstM2, Occurrence.event?, Event.bump?]
      · simp [hati, hstM, Occurrence.event?, Event.bump?]
      · intro idx hidx hne2 hne24
        cases hx : s.history[idx]? with
        | none => rfl
        | some occ =>
          simp only [Option.bind_eq_bind, Option.bind_some]
          cases hev : occ.event? with
          | none => rfl
          | some ae =>
            simp only [decide_eq_false_iff_not, not_and]
            intro hact hbEq
            rcases gridBar_bumps_classify inv r hx hev hbEq rfl with ⟨_, hcases⟩ | ⟨heq, _⟩
            · rcases hcases with ⟨_, h0⟩ | ⟨_, h0⟩ | ⟨h29, h0⟩
              · exact hne2 h0
              · exact hne24 h0
              · have := repInv_mEmitIdx_lt inv (by omega : 24 < 29) h29; omega
            · rw [heq] at hact; simp [metaCta, pushCta] at hact
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (by omega : g.pEmitIdx r 13 ≤ s.history.length)]
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · apply countP_range_ge_two hm2lt hlt
        · simp [hatm2, hstM2, Occurrence.event?, Event.bump?]
        · simp [hati, hstM, Occurrence.event?, Event.bump?]
      · apply countP_range_ge_two hp012 hp1213
        · simp [hatp0, hstP0, Occurrence.event?, Event.bump?]
        · simp [hatp12, hstP12, Occurrence.event?, Event.bump?]
  · exact ⟨rfl, rfl, rfl, rfl⟩

/-- Classify every history bump to `intraBar n` (L272 intra-node barrier). -/
private theorem intraBar_bumps_classify {reach p w init g s} (inv : RepInv reach p w init g s) (n : Fin 2)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = intraBar n) :
    ∃ r' : Fin 4, nodeOf r' = n ∧
      ae = (metaCta r', .bump ⟨intraBar n, .add, 1, .atomic .sys .release⟩) ∧
      22 < g.mEmit r' ∧ i = g.mEmitIdx r' 22 := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hact := (metaPlan_seg_sound true true true p r' st (List.mem_of_getElem? hst)).2.2
    have hcls := metaPlan_fire_classify p r' (by have := (inv.mBounds r').2.2; omega) hst
    rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨rfl, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact absurd hbc (peBar_ne_intraBar n)
    · exact absurd hbc (gridBar_ne_intraBar r' n)
    · have hnEq : nodeOf r' = n := by simp [intraBar] at hbc; exact Fin.ext hbc
      have hev : st.emit.event = .bump ⟨intraBar n, .add, 1, .atomic .sys .release⟩ := by
        simp [repMetaPlan, metaPlan, mkStep] at hst; subst hst; simp [hnEq]
      exact ⟨r', hnEq, Prod.ext hact hev, hk, rfl⟩
    · exact absurd hbc (gridBar_ne_intraBar r' n)
    · exact absurd hbc (gridBar_ne_intraBar r' n)
    · exact absurd hbc (peBar_ne_intraBar n)
  · obtain ⟨_, R, W, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hcls := pushPlan_fire_classify p r' (by have := (inv.pBounds r').2.2; omega) hst
    rcases hcls.2.2.1 b hb with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact absurd hbc (gridBar_ne_intraBar r' n)
    · simp [intraBar] at hbc
    · simp [intraBar] at hbc
    · exact absurd hbc (gridBar_ne_intraBar r' n)
    · exact absurd hbc (gridBar_ne_intraBar r' n)
  · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.bump?] at hb <;>
      (subst hb; simp [intraBar] at hbc)

/-- L272 intra-node barrier `RoundEdge` (`.atomic .sys`), valid for arbitrary `reach : ShmemReach`
and arbitrary cell `q : Addr`: carries cross-rank visibility from relay `metaCta a` (after its C4
own-rank NVSHMEM wait) to same-node peer `metaCta b`. -/
private theorem hb_intra {reach p w init g s} (inv : RepInv reach p w init g s) (q : Addr)
    (n : Fin 2) (a b : Fin 4) (hna : nodeOf a = n) (hnb : nodeOf b = n) (h23 : 23 < g.mEmit b) :
    HB (repairedLaunch reach p w) s.history q (g.mEmitIdx a 22) (g.mEmitIdx b 23) := by
  obtain ⟨ha22, hlt⟩ := inv.ordIntra n a b hna hnb h23
  obtain ⟨hlti, sta, hsta, hati⟩ := inv.mEmitAt a 22 ha22
  obtain ⟨hltj, stb, hstb, hatj⟩ := inv.mEmitAt b 23 h23
  have hstA : sta = ⟨idleSeg (metaCta a), ⟨metaCta a, .bump ⟨intraBar n, .add, 1, .atomic .sys .release⟩, .noValue⟩⟩ := by
    simp [repMetaPlan, metaPlan, mkStep] at hsta; rw [← hna]; exact hsta.symm
  have hstB : stb = ⟨idleSeg (metaCta b), ⟨metaCta b, .wait (intraBar n) .ge 2 (.atomic .sys .acquire), .noValue⟩⟩ := by
    simp [repMetaPlan, metaPlan, mkStep] at hstb; rw [← hnb]; exact hstb.symm
  have hros : (repairedLaunch reach p w).roster (intraBar n) = some (intraRoster n) := by
    fin_cases n <;> rfl
  have hmemRoster : ∀ r' : Fin 4, nodeOf r' = n → metaCta r' ∈ intraRoster n := fun r' hr' => by
    unfold intraRoster
    have hEq : r' = rankOf n (localRankOf r') := by rw [← hr', rankOf_node_local]
    rw [hEq]
    rcases fin2_cases (localRankOf r') with hlr | hlr <;> simp [hlr]
  refine .single ⟨_, _, hati, hatj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨intraBar n, metaCta a, metaCta b, .atomic .sys .release, .atomic .sys .acquire,
    intraRoster n, 1, trivial, hros, intraRoster_nodup n, hmemRoster a hna, hmemRoster b hnb,
    rfl, Nat.zero_lt_one, hlt, by rw [hati, hstA]; rfl, by rw [hatj, hstB]; rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx b 23 := by simp at hidxLt; omega
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    obtain ⟨r', hnr', heq, _, _⟩ := intraBar_bumps_classify inv n hgetH hae hb hbc
    rw [heq]; exact ⟨hmemRoster r' hnr', rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (by omega : g.mEmitIdx a 22 + 1 ≤ s.history.length)]
      apply countP_range_eq_one (Nat.lt_succ_self _)
      · simp [hati, hstA, Occurrence.event?, Event.bump?]
      · intro idx hidx hne
        cases hx : s.history[idx]? with
        | none => rfl
        | some occ =>
          simp only [Option.bind_eq_bind, Option.bind_some]
          cases hev : occ.event? with
          | none => rfl
          | some ae =>
            simp only [decide_eq_false_iff_not, not_and]
            intro hact hbEq
            obtain ⟨r', _, heq, _, hidxEq⟩ := intraBar_bumps_classify inv n hx hev hbEq rfl
            rw [heq] at hact
            have hrEq : r' = a := metaCta_inj hact
            subst hrEq; exact hne hidxEq
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (by omega : g.mEmitIdx b 23 ≤ s.history.length)]
      simp only [intraRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · obtain ⟨h22_0, hlt0⟩ := inv.ordIntra n (rankOf n 0) b (nodeOf_rankOf n 0) hnb h23
        obtain ⟨_, st0, hst0, hat0⟩ := inv.mEmitAt (rankOf n 0) 22 h22_0
        have hst0Eq : st0 = ⟨idleSeg (metaCta (rankOf n 0)), ⟨metaCta (rankOf n 0), .bump ⟨intraBar n, .add, 1, .atomic .sys .release⟩, .noValue⟩⟩ := by
          simp [repMetaPlan, metaPlan, mkStep] at hst0; exact hst0.symm
        apply countP_range_ge_one hlt0
        simp [hat0, hst0Eq, Occurrence.event?, Event.bump?]
      · obtain ⟨h22_1, hlt1⟩ := inv.ordIntra n (rankOf n 1) b (nodeOf_rankOf n 1) hnb h23
        obtain ⟨_, st1, hst1, hat1⟩ := inv.mEmitAt (rankOf n 1) 22 h22_1
        have hst1Eq : st1 = ⟨idleSeg (metaCta (rankOf n 1)), ⟨metaCta (rankOf n 1), .bump ⟨intraBar n, .add, 1, .atomic .sys .release⟩, .noValue⟩⟩ := by
          simp [repMetaPlan, metaPlan, mkStep] at hst1; exact hst1.symm
        apply countP_range_ge_one hlt1
        simp [hat1, hst1Eq, Occurrence.event?, Event.bump?]
  · exact ⟨rfl, rfl, trivial, trivial⟩

/-- Every occurrence in `s.history` other than the single writer of `metaSigCell d s0 k` has no
write access to `metaSigCell d s0 k` (hence trivially satisfies `extendsRelease`). -/
private theorem no_other_metaSig_write {reach p w init g s} (inv : RepInv reach p w init g s)
    (d s0 : Fin 4) (k0 : Fin 2) {idx : Nat} {x : Occurrence}
    (hx : s.history[idx]? = some x)
    (hne : idx ≠ g.delivIdx (if k0 = 0 then .split s0 d else .offset s0 d)) :
    x.extendsRelease (.word (metaSigCell d s0 k0)) := by
  intro ak m hacc hwr
  exfalso
  rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk hx hacc
    rcases hcls with ⟨_, ⟨rfl, _⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨rfl, _⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, rfl, _⟩
    all_goals first | (simp [AccessKind.writes] at hwr; done) | simp [metaSigCell, perNodeOffCell, inOffCell, outSplitsCell, outOffCell] at h
  · rcases mEmit_access_classify inv hk hx hacc with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [AccessKind.writes] at hwr
  · obtain ⟨rfl, _⟩ := pSeg_access_classify inv hk hx hacc
    simp [AccessKind.writes] at hwr
  · rcases pEmit_access_classify inv hk hx hacc with ⟨_, _, _, _, h⟩ | ⟨rfl, _⟩
    · simp [metaSigCell, relaySigCell] at h
    · simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd
    rw [hat] at hx; cases hx
    simp only [Occurrence.access] at hacc
    cases tag with
    | split s1 d1 =>
      simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, metaSigCell, recvSplitsCell, inSplitsCell] at hacc
      rcases hacc with ⟨_, h⟩
      have hk0 : k0 = 0 := Fin.ext (by omega)
      have hsEq : s0 = s1 := Fin.ext (by omega)
      have hdEq : d = d1 := Fin.ext h.1.1
      subst hk0; subst hsEq; subst hdEq; exact hne rfl
    | offset s1 d1 =>
      simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, metaSigCell, recvOffsetsCell, perNodeOffCell] at hacc
      rcases hacc with ⟨_, h⟩
      have hk1 : k0 = 1 := Fin.ext (by omega)
      have hsEq : s0 = s1 := Fin.ext (by omega)
      have hdEq : d = d1 := Fin.ext h.1.1
      subst hk1; subst hsEq; subst hdEq
      simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hne
      exact hne rfl
    | data s1 d1 =>
      simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, metaSigCell, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell] at hacc
    | get s1 d1 =>
      simp [TxTag.transfer, getTransfer, Event.accesses, Bump.accesses, metaSigCell, Params.outputDataCell, outputCell] at hacc

private theorem hb_metaSplit {reach p w init g s} (inv : RepInv reach p w init g s) (q : Addr) (d s0 : Fin 4)
    (hq : q.space = .global d.val) (hgt : 12 + 2 * s0.val < g.mEmit d) :
    HB (repairedLaunch reach p w) s.history q (g.delivIdx (.split s0 d)) (g.mEmitIdx d (12 + 2 * s0.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordMetaSplit d s0 hgt
  obtain ⟨_, _, _, hdel⟩ := inv.delivAt (.split s0 d) hd
  obtain ⟨_, st, hst, hw⟩ := inv.mEmitAt d (12 + 2 * s0.val) hgt
  have hact := (metaPlan_seg_sound true true true p d st (List.mem_of_getElem? hst)).2.2
  have hev := (metaPlan_fire_classify p d (by omega) hst).2.2.2.2.2.2.1 s0 rfl
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 0)) (m := .shmem .release)
    (rel := (metaCta s0, .complete (splitPut s0 d)))
    (acq := (metaCta d, .wait (.word (metaSigCell d s0 0)) .ge 1 (.shmem .acquire)))
  · exact ⟨.word (metaSigCell d s0 0), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩
  · rw [hdel]; rfl
  · rw [hw]; simp [Occurrence.event?, hact, hev]
  · rfl
  · refine ⟨hlt, fun mid x h1 _ hmid => no_other_metaSig_write inv d s0 0 hmid (by simp; omega), fun h => h⟩

private theorem hb_metaOffset {reach p w init g s} (inv : RepInv reach p w init g s) (q : Addr) (d s0 : Fin 4)
    (hq : q.space = .global d.val) (hgt : 13 + 2 * s0.val < g.mEmit d) :
    HB (repairedLaunch reach p w) s.history q (g.delivIdx (.offset s0 d)) (g.mEmitIdx d (13 + 2 * s0.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordMetaOffset d s0 hgt
  obtain ⟨_, _, _, hdel⟩ := inv.delivAt (.offset s0 d) hd
  obtain ⟨_, st, hst, hw⟩ := inv.mEmitAt d (13 + 2 * s0.val) hgt
  have hact := (metaPlan_seg_sound true true true p d st (List.mem_of_getElem? hst)).2.2
  have hev := (metaPlan_fire_classify p d (by omega) hst).2.2.2.2.2.2.2.1 s0 rfl
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 1)) (m := .shmem .release)
    (rel := (metaCta s0, .complete (offsetPut s0 d)))
    (acq := (metaCta d, .wait (.word (metaSigCell d s0 1)) .ge 1 (.shmem .acquire)))
  · exact ⟨.word (metaSigCell d s0 1), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩
  · rw [hdel]; rfl
  · rw [hw]; simp [Occurrence.event?, hact, hev]
  · rfl
  · refine ⟨hlt, fun mid x h1 _ hmid => no_other_metaSig_write inv d s0 1 hmid (by simp; omega), fun h => h⟩

/-- Every occurrence in `s.history` satisfies `onlyAddsTo (.delivered a)` for any agent `a`. -/
private theorem all_onlyAddsTo_delivered {reach p w init g s} (inv : RepInv reach p w init g s)
    (a : Agent) {idx : Nat} {x : Occurrence} (hx : s.history[idx]? = some x) :
    x.onlyAddsTo (.delivered a) := by
  rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hx; cases hx
    intro _ h; cases h
  · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hx; cases hx
    have hcls := metaPlan_fire_classify p r' (by have := (inv.mBounds r').2.2; omega) hst
    simp only [Occurrence.onlyAddsTo]
    cases hev : st.emit.event with
    | bump b =>
      simp only [Event.onlyAddsTo]; intro hc
      rcases hcls.2.2.1 b (by simp [hev, Event.bump?]) with
        ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
        simp [peBar, gridBar, intraBar] at hc
    | access _ _ _ => simp [Event.onlyAddsTo]
    | fence _ | wait _ _ _ _ | initiate _ => trivial
    | complete t => exact absurd hev (metaPlan_noComplete true true true p r' st (List.mem_of_getElem? hst) t)
  · obtain ⟨_, R, W, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hx; cases hx
    intro _ h; cases h
  · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hx; cases hx
    have hcls := pushPlan_fire_classify p r' (by have := (inv.pBounds r').2.2; omega) hst
    simp only [Occurrence.onlyAddsTo]
    cases hev : st.emit.event with
    | bump b =>
      simp only [Event.onlyAddsTo]; intro hc
      rcases hcls.2.2.1 b (by simp [hev, Event.bump?]) with
        ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;>
        simp [gridBar] at hc
    | access _ _ _ => simp [Event.onlyAddsTo]
    | fence _ | wait _ _ _ _ | initiate _ => trivial
    | complete t => exact absurd hev (pushPlan_noComplete true p r' st (List.mem_of_getElem? hst) t)
  · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hx; cases hx
    refine ⟨fun b hb _ => ?_, fun _ _ h => by cases h⟩
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer] at hb <;>
      (subst hb; exact ⟨rfl, by simp⟩)

/-- Every occurrence in `s.history` other than the single `pushCta s0` signal bump has no write
access to `relaySigCell (relayOf s0 tn) (nodeOf s0)`. -/
private theorem no_other_relaySig_write {reach p w init g s} (inv : RepInv reach p w init g s)
    (s0 : Fin 4) (tn : Fin 2) {idx : Nat} {x : Occurrence}
    (hx : s.history[idx]? = some x)
    (hne : idx ≠ g.pEmitIdx s0 (if tn = 0 then 6 else 11)) :
    x.extendsRelease (.word (relaySigCell (relayOf s0 tn) (nodeOf s0))) := by
  intro ak m hacc hwr
  exfalso
  rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk hx hacc
    rcases hcls with ⟨_, ⟨rfl, _⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨rfl, _⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, rfl, _⟩
    all_goals first | (simp [AccessKind.writes] at hwr; done) | simp [relaySigCell, perNodeOffCell, inOffCell, outSplitsCell, outOffCell] at h
  · rcases mEmit_access_classify inv hk hx hacc with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [AccessKind.writes] at hwr
  · obtain ⟨rfl, _⟩ := pSeg_access_classify inv hk hx hacc
    simp [AccessKind.writes] at hwr
  · rcases pEmit_access_classify inv hk hx hacc with ⟨_, _, tn', hk', h⟩ | ⟨rfl, _⟩
    · obtain ⟨hrel, hnd⟩ := (relaySig_eq_iff _ _ _ _).mp h
      have htn : tn = tn' := (relayOf_eq_iff.mp hrel).1
      have hsEq : s0 = r' := sender_eq_of_relay_and_node (htn ▸ hrel) hnd
      subst htn; subst hsEq; subst hk'; exact hne rfl
    · simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hx; cases hx
    simp only [Occurrence.access] at hacc
    cases tag <;>
      simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
        relaySigCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell,
        Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at hacc

/-- Signed M6 `QuietCompletionEdge` (7th disjunct of `DirectHB`, zero direct `CountingEdge`s,
valid for arbitrary `reach : ShmemReach` including `.ownRank`):
the delivery of `dataPut p s0 d` into `rl := relayOf s0 (nodeOf d)` happens before `metaCta rl`'s
C4 own-rank wait on `relaySigCell rl (nodeOf s0)` (`p.space = .global (metaCta rl).rankOf`!). -/
private theorem hb_quiet_relay {reach p w init g s} (inv : RepInv reach p w init g s)
    (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwaitLt : (if nodeOf s0 = 0 then 20 else 21) < g.mEmit (relayOf s0 (nodeOf d))) :
    g.deliv (.data s0 d) = true ∧
    HB (repairedLaunch reach p w) s.history (p.relayDataCell s0 d k)
      (g.delivIdx (.data s0 d)) (g.mEmitIdx (relayOf s0 (nodeOf d)) (if nodeOf s0 = 0 then 20 else 21)) := by
  let rl := relayOf s0 (nodeOf d)
  have hndRl : nodeOf rl = nodeOf d := by simp [rl, relayOf]
  have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  have hsigLt : (if nodeOf d = 0 then 6 else 11) < g.pEmit s0 ∧
      g.pEmitIdx s0 (if nodeOf d = 0 then 6 else 11) < g.mEmitIdx rl (if nodeOf s0 = 0 then 20 else 21) := by
    have h0 := inv.ordRelayWait rl (nodeOf s0) hwaitLt
    simpa [hsEq, hndRl] using h0
  obtain ⟨_, stW, hstW, hatW⟩ := inv.mEmitAt rl (if nodeOf s0 = 0 then 20 else 21) hwaitLt
  have hwait : s.history[g.mEmitIdx rl (if nodeOf s0 = 0 then 20 else 21)]? =
      some (.issued (metaCta rl)
        ⟨metaCta rl, .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire), .noValue⟩) := by
    rw [hatW]
    rcases fin2_cases (nodeOf s0) with hns | hns
    · simp only [hns, ↓reduceIte] at hstW ⊢
      simp [repMetaPlan, metaPlan, mkStep, waitMode] at hstW; subst hstW; rfl
    · simp only [hns, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hstW ⊢
      simp [repMetaPlan, metaPlan, mkStep, waitMode] at hstW; subst hstW; rfl
  have hq : ∃ qStep qN,
      qStep = (if nodeOf d = 0 then 5 else 10) ∧
      qN = (if nodeOf d = 0 then 2 else 4) ∧
      qStep < g.pEmit s0 ∧
      g.deliv (.data s0 d) = true ∧
      g.delivIdx (.data s0 d) < g.pEmitIdx s0 qStep ∧
      g.pEmitIdx s0 qStep < g.pEmitIdx s0 (if nodeOf d = 0 then 6 else 11) := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet0 s0 d hnd (by omega)
      exact ⟨5, 2, rfl, rfl, by omega, hd, hlt, repInv_pEmitIdx_lt inv (by omega) hsigLt.1⟩
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet1 s0 d hnd (by omega)
      exact ⟨10, 4, rfl, rfl, by omega, hd, hlt, repInv_pEmitIdx_lt inv (by omega) hsigLt.1⟩
  obtain ⟨qStep, qN, hqStep, hqN, hqLt, hd, hdq, hqr⟩ := hq
  obtain ⟨_, _, _, hdel⟩ := inv.delivAt (.data s0 d) hd
  obtain ⟨_, stQ, hstQ, hatQ⟩ := inv.pEmitAt s0 qStep hqLt
  obtain ⟨_, stR, hstR, hatR⟩ := inv.pEmitAt s0 (if nodeOf d = 0 then 6 else 11) hsigLt.1
  have hstQEq : stQ.emit = ⟨pushCta s0, .wait (.delivered (pushCta s0)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte] at hqStep hqN; subst hqStep; subst hqN
      simp [repPushPlan, pushPlan, mkStep] at hstQ; subst hstQ; rfl
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hqStep hqN; subst hqStep; subst hqN
      simp [repPushPlan, pushPlan, mkStep] at hstQ; subst hstQ; rfl
  have hstREq : stR.emit = ⟨pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte] at hstR
      simp [repPushPlan, pushPlan, mkStep] at hstR; subst hstR; simp [rl, hnd]
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hstR
      simp [repPushPlan, pushPlan, mkStep] at hstR; subst hstR; simp [rl, hnd]
  refine ⟨hd, .single ⟨_, _, hdel, hwait, Nat.lt_trans (Nat.lt_trans hdq hqr) hsigLt.2,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨pushCta s0, dataPut p s0 d, g.tagInitIdx (.data s0 d), g.pEmitIdx s0 qStep,
    g.pEmitIdx s0 (if nodeOf d = 0 then 6 else 11), pushCta s0, metaCta rl,
    .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire),
    hdel, ?_, ?_, ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hwait]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [dataPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩, rfl, rfl⟩
  · exact ⟨pushCta s0, .complete (dataPut p s0 d), pushCta s0, .delivered (pushCta s0), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdel]; rfl, rfl, by rw [hatQ, hstQEq]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (pushCta s0) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · refine ⟨(pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩),
      .word (relaySigCell rl (nodeOf s0)), .shmem .release,
      by rw [hatR, hstREq]; rfl, rfl,
      ⟨hsigLt.2, fun mid x h1 _ hmid => no_other_relaySig_write inv s0 (nodeOf d) hmid (by omega), fun h => h⟩,
      ⟨.word (relaySigCell rl (nodeOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

private inductive WriteKind (p : Params) (g : Ghost) (i : Nat) (q : Addr) (m : Mode) : Prop
  | buildMeta (r d : Fin 4) (hm2 : 2 < g.mSeg r) (hi : i = g.mSegIdx r 2)
      (hq : q = perNodeOffCell r d ∨ q = inOffCell r d)
  | computeOut (d s0 : Fin 4) (hm20 : 20 < g.mSeg d) (hi : i = g.mSegIdx d 20)
      (hq : q = outSplitsCell d s0 ∨ q = outOffCell d s0)
  | relaySig (s0 : Fin 4) (tn : Fin 2) (hsig : (if tn = 0 then 6 else 11) < g.pEmit s0)
      (hi : i = g.pEmitIdx s0 (if tn = 0 then 6 else 11))
      (hq : q = relaySigCell (relayOf s0 tn) (nodeOf s0)) (hm : m = .shmem .release)
  | splitDeliv (s0 d : Fin 4) (hd : g.deliv (.split s0 d) = true) (hi : i = g.delivIdx (.split s0 d))
      (hq : q = recvSplitsCell d s0 ∨ (q = metaSigCell d s0 0 ∧ m = .shmem .release))
  | offsetDeliv (s0 d : Fin 4) (hd : g.deliv (.offset s0 d) = true) (hi : i = g.delivIdx (.offset s0 d))
      (hq : q = recvOffsetsCell d s0 ∨ (q = metaSigCell d s0 1 ∧ m = .shmem .release))
  | dataDeliv (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data s0 d) = true) (hi : i = g.delivIdx (.data s0 d)) (hq : q = p.relayDataCell s0 d kk)
  | getDeliv (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.get s0 d) = true) (hi : i = g.delivIdx (.get s0 d)) (hq : q = p.outputDataCell s0 d kk)

/-- Classify every occurrence in `s.history` that writes a cell `q`. -/
private theorem classify_write {reach p w init g s} (inv : RepInv reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {q : Addr} {k : AccessKind} {m : Mode} (hacc : x.access q k m) (hwr : k.writes = true) :
    WriteKind p g i q m := by
  rcases inv.histExhaust i x hi with ⟨r', stK, hk, rfl⟩ | ⟨r', stK, hk, rfl⟩ | ⟨r', stK, hk, rfl⟩ | ⟨r', stK, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk hi hacc
    rcases hcls with ⟨rfl, ⟨rfl, _⟩ | ⟨_, d, hq⟩⟩ | ⟨rfl, ⟨rfl, _⟩ | ⟨_, s0, hq⟩⟩ | ⟨_, rfl, _⟩
    · simp [AccessKind.writes] at hwr
    · exact .buildMeta r' d hk rfl hq
    · simp [AccessKind.writes] at hwr
    · exact .computeOut r' s0 hk rfl hq
    · simp [AccessKind.writes] at hwr
  · exfalso; rcases mEmit_access_classify inv hk hi hacc with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [AccessKind.writes] at hwr
  · exfalso; obtain ⟨rfl, _⟩ := pSeg_access_classify inv hk hi hacc; simp [AccessKind.writes] at hwr
  · rcases pEmit_access_classify inv hk hi hacc with ⟨_, rfl, tn, rfl, rfl⟩ | ⟨rfl, _⟩
    · exact .relaySig r' tn hk rfl rfl rfl
    · exfalso; simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split s0 d =>
      simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, _⟩ | ⟨rfl, rfl, rfl⟩
      · exact .splitDeliv s0 d hd rfl (Or.inl rfl)
      · simp [AccessKind.writes] at hwr
      · exact .splitDeliv s0 d hd rfl (Or.inr ⟨rfl, rfl⟩)
    | offset s0 d =>
      simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, _⟩ | ⟨rfl, rfl, rfl⟩
      · exact .offsetDeliv s0 d hd rfl (Or.inl rfl)
      · simp [AccessKind.writes] at hwr
      · exact .offsetDeliv s0 d hd rfl (Or.inr ⟨rfl, rfl⟩)
    | data s0 d =>
      simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨kk, hkk, rfl, rfl, rfl⟩ | ⟨_, _, rfl, _⟩
      · exact .dataDeliv s0 d kk hkk hd rfl rfl
      · simp [AccessKind.writes] at hwr
    | get s0 d =>
      simp [TxTag.transfer, getTransfer, Event.accesses, Bump.accesses] at hacc
      obtain ⟨kk, hkk, rfl, rfl, rfl⟩ := hacc
      exact .getDeliv s0 d kk hkk hd rfl rfl

/-- Given a conflicting pair `(iw, xw)` and `(ia, xa)` on cell `q` where `(iw, xw)` writes `q`,
either `iw = ia`, or `Mode.AtomicFor` holds, or `HB` orders `iw` before `ia` (valid for arbitrary
`reach : ShmemReach`). -/
private theorem ordered_write_access {reach p w init g s} (hfits : p.FitsRelay)
    (inv : RepInv reach p w init g s)
    {iw ia : Nat} {xw xa : Occurrence} {q : Addr} {kw ka : AccessKind} {mw ma : Mode}
    (hw : s.history[iw]? = some xw) (ha : s.history[ia]? = some xa)
    (haccW : xw.access q kw mw) (hwrW : kw.writes = true)
    (haccA : xa.access q ka ma) :
    iw = ia ∨ Mode.AtomicFor xw.owner xa.owner mw ma ∨
    HB (repairedLaunch reach p w) s.history q iw ia := by
  have hb_of_mSeg_to_pSeg : ∀ (r : Fin 4) (kp : Nat), 2 < g.mSeg r → kp < g.pSeg r → 1 < kp →
      HB (repairedLaunch reach p w) s.history q (g.mSegIdx r 2) (g.pSegIdx r kp) := fun r kp hm2 hkp hgt1 => by
    have hp1 : 1 < g.pEmit r := by have := (inv.pBounds r).2.1; omega
    have hm2e : 2 < g.mEmit r := (inv.ordGrid1 r hp1).1
    obtain ⟨_, _, _, hatm2, _⟩ := inv.mSegAt r 2 hm2
    obtain ⟨_, _, _, hatme2⟩ := inv.mEmitAt r 2 hm2e
    obtain ⟨_, _, _, hatpe1⟩ := inv.pEmitAt r 1 hp1
    obtain ⟨_, _, _, hatpk, _⟩ := inv.pSegAt r kp hkp
    have h1 := hb_po (l := repairedLaunch reach p w) (q := q) (inv.mSegEmitLt r 2 hm2e) hatm2 hatme2 rfl rfl
    have h2 := hb_grid1 inv q r hp1
    have hlt3 : g.pEmitIdx r 1 < g.pSegIdx r kp := by
      have h12 := inv.pEmitSegLt r 1 (by omega)
      by_cases h2k : kp = 2
      · subst h2k; exact h12
      · exact Nat.lt_trans h12 (repInv_pSegIdx_lt inv (by omega) hkp)
    have h3 := hb_po (l := repairedLaunch reach p w) (q := q) hlt3 hatpe1 hatpk rfl rfl
    exact HB.trans (HB.trans h1 h2) h3
  have hb_of_mSeg20_to_pSeg : ∀ (d : Fin 4) (kp : Nat), 20 < g.mSeg d → kp < g.pSeg d → 13 < kp →
      HB (repairedLaunch reach p w) s.history q (g.mSegIdx d 20) (g.pSegIdx d kp) := fun d kp hm20 hkp hgt13 => by
    have hp13 : 13 < g.pEmit d := by have := (inv.pBounds d).2.1; omega
    have hm24 : 24 < g.mEmit d := (inv.ordGrid2 d hp13).1
    obtain ⟨_, _, _, hatm20, _⟩ := inv.mSegAt d 20 hm20
    obtain ⟨_, _, _, hatme24⟩ := inv.mEmitAt d 24 hm24
    obtain ⟨_, _, _, hatpe13⟩ := inv.pEmitAt d 13 hp13
    obtain ⟨_, _, _, hatpk, _⟩ := inv.pSegAt d kp hkp
    have hlt1 : g.mSegIdx d 20 < g.mEmitIdx d 24 :=
      Nat.lt_trans (repInv_mSegIdx_lt inv (by omega) (by have := (inv.mBounds d).1; omega)) (inv.mSegEmitLt d 24 hm24)
    have h1 := hb_po (l := repairedLaunch reach p w) (q := q) hlt1 hatm20 hatme24 rfl rfl
    have h2 := hb_grid2 inv q d hp13
    have hlt3 : g.pEmitIdx d 13 < g.pSegIdx d kp := by
      have h1314 := inv.pEmitSegLt d 13 (by omega)
      by_cases h14k : kp = 14
      · subst h14k; exact h1314
      · exact Nat.lt_trans h1314 (repInv_pSegIdx_lt inv (by omega) hkp)
    have h3 := hb_po (l := repairedLaunch reach p w) (q := q) hlt3 hatpe13 hatpk rfl rfl
    exact HB.trans (HB.trans h1 h2) h3
  have hmetaSigAtomic : ∀ (d s0 : Fin 4) (k0 : Fin 2),
      q = metaSigCell d s0 k0 → mw = .shmem .release →
      Mode.AtomicFor xw.owner xa.owner mw ma := fun d s0 k0 hq hmw => by
    subst hq; subst hmw
    have hma : ∃ o, ma = .shmem o := by
      rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · exfalso; obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
        all_goals simp [metaSigCell, inSplitsCell, perNodeOffCell, inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell] at h
      · rcases mEmit_access_classify inv hk ha haccA with ⟨_, rfl, _⟩ | ⟨_, _, _, _, _, _, h⟩
        · exact ⟨.acquire, rfl⟩
        · simp [metaSigCell, Params.relayDataCell, relayCell] at h
      · exfalso; obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
        all_goals simp [metaSigCell, inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h
      · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        cases tag <;>
          simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
            metaSigCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell,
            Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA
        · exact ⟨.release, haccA.2.2⟩
        · exact ⟨.release, haccA.2.2⟩
    obtain ⟨o, rfl⟩ := hma; trivial
  cases classify_write inv hw haccW hwrW with
  | buildMeta r d hm2 hEq hq =>
    subst hEq
    rcases hq with rfl | rfl
    · -- `perNodeOffCell r d`
      rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨rfl, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
        all_goals first
          | (simp [perNodeOffCell, inSplitsCell, inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell] at h; done)
          | (simp only [perNodeOffCell, Addr.mk.injEq, Space.global.injEq] at h; exact Or.inl (by rw [Fin.ext h.1]))
      · exfalso; rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [perNodeOffCell, metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨hkset, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
        all_goals first
          | (simp [perNodeOffCell, inSplitsCell, inOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h; done)
          | (simp only [perNodeOffCell, Addr.mk.injEq, Space.global.injEq] at h
             have hrEq : r' = r := Fin.ext h.1.symm; subst hrEq
             exact Or.inr (Or.inr (hb_of_mSeg_to_pSeg r' k hm2 hk (by rcases hkset with rfl | rfl | rfl | rfl <;> omega))))
      · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [perNodeOffCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨hti, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        cases tag with
        | offset s1 d1 =>
          simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, perNodeOffCell, recvOffsetsCell, metaSigCell] at haccA
          obtain ⟨rfl, h1, rfl⟩ := haccA
          have hsEq : s1 = r := Fin.ext h1.1.symm; have hdEq : d1 = d := Fin.ext h1.2.symm
          subst hsEq; subst hdEq
          have hinitStep : 5 + 2 * d1.val < g.mEmit s1 := by
            unfold Ghost.tagInit at hti; simpa [TxTag.isMeta, TxTag.rank, TxTag.initStep] using hti
          obtain ⟨_, _, _, hatm2, _⟩ := inv.mSegAt s1 2 hm2
          obtain ⟨_, _, _, hatme⟩ := inv.mEmitAt s1 (5 + 2 * d1.val) hinitStep
          have hltPO : g.mSegIdx s1 2 < g.mEmitIdx s1 (5 + 2 * d1.val) :=
            Nat.lt_trans (repInv_mSegIdx_lt inv (by omega) (by have := (inv.mBounds s1).1; omega)) (inv.mSegEmitLt s1 _ hinitStep)
          exact Or.inr (Or.inr (HB.trans
            (hb_po (l := repairedLaunch reach p w) (q := perNodeOffCell s1 d1) hltPO hatm2 hatme rfl rfl)
            (hb_init_deliv inv (perNodeOffCell s1 d1) hd')))
        | split _ _ | data _ _ | get _ _ =>
          simp [TxTag.transfer, splitPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
            perNodeOffCell, recvSplitsCell, inSplitsCell, metaSigCell,
            Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA
    · -- `inOffCell r d`
      rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨rfl, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
        all_goals first
          | (simp [inOffCell, inSplitsCell, perNodeOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell] at h; done)
          | (simp only [inOffCell, Addr.mk.injEq, Space.global.injEq] at h; exact Or.inl (by rw [Fin.ext h.1]))
      · exfalso; rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [inOffCell, metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨hkset, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
        all_goals first
          | (simp [inOffCell, inSplitsCell, perNodeOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h; done)
          | (simp only [inOffCell, Addr.mk.injEq, Space.global.injEq] at h
             have hrEq : r' = r := Fin.ext h.1.symm; subst hrEq
             exact Or.inr (Or.inr (hb_of_mSeg_to_pSeg r' k hm2 hk (by rcases hkset with rfl | rfl | rfl | rfl <;> omega))))
      · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [inOffCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · exfalso; obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        cases tag <;>
          simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
            inOffCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell,
            Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA
  | computeOut d s0 hm20 hEq hq =>
    subst hEq
    have hOutAccess : ∀ (q' : Addr), (q' = outSplitsCell d s0 ∨ q' = outOffCell d s0) →
        q = q' → g.mSegIdx d 20 = ia ∨ HB (repairedLaunch reach p w) s.history q (g.mSegIdx d 20) ia := fun q' hq' hqq => by
      subst hqq
      rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨rfl, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨rfl, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨hk2627, _, _, h | h | h⟩
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, inSplitsCell] at h
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, perNodeOffCell] at h
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, inOffCell] at h
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, recvSplitsCell] at h
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, recvOffsetsCell] at h
        · rcases hq' with rfl | rfl
          · simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h; exact Or.inl (by rw [Fin.ext h.1])
          · simp [outSplitsCell, outOffCell] at h
        · rcases hq' with rfl | rfl
          · simp [outSplitsCell, outOffCell] at h
          · simp only [outOffCell, Addr.mk.injEq, Space.global.injEq] at h; exact Or.inl (by rw [Fin.ext h.1])
        · rcases hq' with rfl | rfl
          · simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
            have hrEq : r' = d := Fin.ext h.1.symm; subst hrEq
            obtain ⟨_, _, _, hat20, _⟩ := inv.mSegAt r' 20 hm20
            obtain ⟨_, _, _, hatk, _⟩ := inv.mSegAt r' k hk
            exact Or.inr (hb_po (l := repairedLaunch reach p w) (q := outSplitsCell r' s0)
              (repInv_mSegIdx_lt inv (by rcases hk2627 with rfl | rfl <;> omega) hk) hat20 hatk rfl rfl)
          · simp [outSplitsCell, outOffCell] at h
        · rcases hq' with rfl | rfl
          · simp [outSplitsCell, outOffCell] at h
          · simp only [outOffCell, Addr.mk.injEq, Space.global.injEq] at h
            have hrEq : r' = d := Fin.ext h.1.symm; subst hrEq
            obtain ⟨_, _, _, hat20, _⟩ := inv.mSegAt r' 20 hm20
            obtain ⟨_, _, _, hatk, _⟩ := inv.mSegAt r' k hk
            exact Or.inr (hb_po (l := repairedLaunch reach p w) (q := outOffCell r' s0)
              (repInv_mSegIdx_lt inv (by rcases hk2627 with rfl | rfl <;> omega) hk) hat20 hatk rfl rfl)
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, recvOffsetsCell] at h
      · exfalso; rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, _, h | h | h⟩ | ⟨hk1415, _, h | h | h⟩
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, inSplitsCell] at h
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, inOffCell] at h
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, perNodeOffCell] at h
        · rcases hq' with rfl | rfl
          · simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
            have hrEq : r' = d := Fin.ext h.1.symm; subst hrEq
            exact Or.inr (hb_of_mSeg20_to_pSeg r' k hm20 hk (by rcases hk1415 with rfl | rfl <;> omega))
          · simp [outSplitsCell, outOffCell] at h
        · rcases hq' with rfl | rfl
          · simp [outSplitsCell, outOffCell] at h
          · simp only [outOffCell, Addr.mk.injEq, Space.global.injEq] at h
            have hrEq : r' = d := Fin.ext h.1.symm; subst hrEq
            exact Or.inr (hb_of_mSeg20_to_pSeg r' k hm20 hk (by rcases hk1415 with rfl | rfl <;> omega))
        · exfalso; rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, recvOffsetsCell] at h
      · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals rcases hq' with rfl | rfl <;> simp [outSplitsCell, outOffCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · exfalso; obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        rcases hq' with rfl | rfl <;>
          (cases tag <;>
            simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
              outSplitsCell, outOffCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell,
              Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA)
    rcases hOutAccess q hq rfl with h1 | h2
    · exact Or.inl h1
    · exact Or.inr (Or.inr h2)
  | relaySig s0 tn hsig hEq hq hm =>
    subst hEq; subst hq; subst hm
    right; left
    have hmaShmem : ∃ o, ma = .shmem o := by
      rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · exfalso; obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
        all_goals simp [relaySigCell, inSplitsCell, perNodeOffCell, inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell] at h
      · rcases mEmit_access_classify inv hk ha haccA with ⟨_, rfl, _⟩ | ⟨_, _, _, _, _, _, h⟩
        · exact ⟨.acquire, rfl⟩
        · simp [relaySigCell, Params.relayDataCell, relayCell] at h
      · exfalso; obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
        all_goals simp [relaySigCell, inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h
      · rcases pEmit_access_classify inv hk ha haccA with ⟨_, rfl, _⟩ | ⟨_, _, _, _, _, _, h⟩
        · exact ⟨.release, rfl⟩
        · simp [relaySigCell, Params.relayDataCell, relayCell] at h
      · exfalso; obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        cases tag <;>
          simp [TxTag.transfer, splitPut, offsetPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
            relaySigCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell,
            Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA
    obtain ⟨o, rfl⟩ := hmaShmem; trivial
  | splitDeliv s0 d hd hEq hq =>
    subst hEq
    rcases hq with rfl | ⟨rfl, rfl⟩
    · rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨rfl, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
        all_goals first
          | (simp [recvSplitsCell, inSplitsCell, perNodeOffCell, inOffCell, recvOffsetsCell, outSplitsCell, outOffCell] at h; done)
          | (simp only [recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
             have hrEq : r' = d := Fin.ext h.1.symm; subst hrEq
             have hgt : 12 + 2 * s0.val < g.mEmit r' := by have := (inv.mBounds r').2.1; omega
             obtain ⟨_, _, _, hatw⟩ := inv.mEmitAt r' (12 + 2 * s0.val) hgt
             obtain ⟨_, _, _, hat20, _⟩ := inv.mSegAt r' 20 hk
             have h1 := hb_metaSplit inv (recvSplitsCell r' s0) r' s0 rfl hgt
             have hlt2 : g.mEmitIdx r' (12 + 2 * s0.val) < g.mSegIdx r' 20 := by
               have hstep := inv.mEmitSegLt r' (12 + 2 * s0.val) (by omega)
               by_cases h19 : 12 + 2 * s0.val + 1 = 20
               · rwa [h19] at hstep
               · exact Nat.lt_trans hstep (repInv_mSegIdx_lt inv (by omega) hk)
             exact Or.inr (Or.inr (HB.trans h1 (hb_po (l := repairedLaunch reach p w) (q := recvSplitsCell r' s0) hlt2 hatw hat20 rfl rfl))))
      · exfalso; rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [recvSplitsCell, metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · exfalso; obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
        all_goals simp [recvSplitsCell, inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h
      · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [recvSplitsCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        cases tag with
        | split s1 d1 =>
          simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, recvSplitsCell, inSplitsCell, metaSigCell] at haccA
          obtain ⟨_, h1, _⟩ := haccA; exact Or.inl (by rw [Fin.ext h1.1, Fin.ext h1.2])
        | offset _ _ | data _ _ | get _ _ =>
          simp [TxTag.transfer, offsetPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
            recvSplitsCell, recvOffsetsCell, perNodeOffCell, metaSigCell,
            Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA
    · exact Or.inr (Or.inl (hmetaSigAtomic d s0 0 rfl rfl))
  | offsetDeliv s0 d hd hEq hq =>
    subst hEq
    rcases hq with rfl | ⟨rfl, rfl⟩
    · rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
      · obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
        have hrk : r' = d ∧ 19 < k := by
          rcases hcls with ⟨_, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨rfl, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨hk2627, _, _, h | h | h⟩
          all_goals first
            | (simp [recvOffsetsCell, inSplitsCell, perNodeOffCell, inOffCell, recvSplitsCell, outSplitsCell, outOffCell] at h; done)
            | (simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h; exact ⟨Fin.ext h.1.symm, by omega⟩)
            | (simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h; exact ⟨Fin.ext h.1.symm, by rcases hk2627 with rfl | rfl <;> omega⟩)
        obtain ⟨rfl, hk20⟩ := hrk
        have hgt : 13 + 2 * s0.val < g.mEmit r' := by have := (inv.mBounds r').2.1; omega
        obtain ⟨_, _, _, hatw⟩ := inv.mEmitAt r' (13 + 2 * s0.val) hgt
        obtain ⟨_, _, _, hatk, _⟩ := inv.mSegAt r' k hk
        have h1 := hb_metaOffset inv (recvOffsetsCell r' s0) r' s0 rfl hgt
        have hlt2 : g.mEmitIdx r' (13 + 2 * s0.val) < g.mSegIdx r' k := by
          have hstep := inv.mEmitSegLt r' (13 + 2 * s0.val) (by omega)
          by_cases hEq' : 13 + 2 * s0.val + 1 = k
          · rwa [hEq'] at hstep
          · exact Nat.lt_trans hstep (repInv_mSegIdx_lt inv (by omega) hk)
        exact Or.inr (Or.inr (HB.trans h1 (hb_po (l := repairedLaunch reach p w) (q := recvOffsetsCell r' s0) hlt2 hatw hatk rfl rfl)))
      · exfalso; rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [recvOffsetsCell, metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
        rcases hcls with ⟨_, _, h | h | h⟩ | ⟨hk1415, _, h | h | h⟩
        all_goals first
          | (simp [recvOffsetsCell, inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell] at h; done)
          | (simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
             have hrEq : r' = d := Fin.ext h.1.symm; subst hrEq
             have hkgt13 : 13 < k := by rcases hk1415 with rfl | rfl <;> omega
             have hp13 : 13 < g.pEmit r' := by have := (inv.pBounds r').2.1; omega
             have hm24 : 24 < g.mEmit r' := (inv.ordGrid2 r' hp13).1
             have hgt : 13 + 2 * s0.val < g.mEmit r' := by omega
             obtain ⟨_, _, _, hatw⟩ := inv.mEmitAt r' (13 + 2 * s0.val) hgt
             obtain ⟨_, _, _, hat20, _⟩ := inv.mSegAt r' 20 (by have := (inv.mBounds r').1; omega)
             have h1 := hb_metaOffset inv (recvOffsetsCell r' s0) r' s0 rfl hgt
             have hlt2 : g.mEmitIdx r' (13 + 2 * s0.val) < g.mSegIdx r' 20 := by
               have hstep := inv.mEmitSegLt r' (13 + 2 * s0.val) (by have := (inv.mBounds r').1; omega)
               by_cases hEq' : 13 + 2 * s0.val + 1 = 20
               · rwa [hEq'] at hstep
               · exact Nat.lt_trans hstep (repInv_mSegIdx_lt inv (by omega) (by have := (inv.mBounds r').1; omega))
             exact Or.inr (Or.inr (HB.trans (HB.trans h1
               (hb_po (l := repairedLaunch reach p w) (q := recvOffsetsCell r' s0) hlt2 hatw hat20 rfl rfl))
               (hb_of_mSeg20_to_pSeg r' k (by have := (inv.mBounds r').1; omega) hk hkgt13))))
      · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
        all_goals simp [recvOffsetsCell, relaySigCell, Params.relayDataCell, relayCell] at h
      · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
        simp only [Occurrence.access] at haccA
        cases tag with
        | offset s1 d1 =>
          simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, recvOffsetsCell, perNodeOffCell, metaSigCell] at haccA
          obtain ⟨_, h1, _⟩ := haccA; exact Or.inl (by rw [Fin.ext h1.1, Fin.ext h1.2])
        | split _ _ | data _ _ | get _ _ =>
          simp [TxTag.transfer, splitPut, dataPut, getTransfer, Event.accesses, Bump.accesses,
            recvOffsetsCell, recvSplitsCell, inSplitsCell, metaSigCell,
            Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at haccA
    · exact Or.inr (Or.inl (hmetaSigAtomic d s0 1 rfl rfl))
  | dataDeliv s0 d kk hkk hd hEq hq =>
    subst hEq; subst hq
    have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hkk)
    rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
    · exfalso; obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
      rcases hcls with ⟨_, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
      all_goals simp [Params.relayDataCell, relayCell, inSplitsCell, perNodeOffCell, inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell] at h
    · -- Pulling CTA is `metaCta d` (`localRankOf s0 = 0`) at step `26` or `27`
      obtain ⟨_, _, _, hat⟩ := inv.mEmitAt r' k hk
      have hsn : ∃ sn : Fin 2, k = (if sn = 0 then 26 else 27) ∧ s0 = rankOf sn 0 ∧ r' = d := by
        rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, sn, k1, hk', hk1, hEq⟩
        · simp [Params.relayDataCell, relayCell, metaSigCell] at h
        · simp [Params.relayDataCell, relayCell, relaySigCell] at h
        · obtain ⟨hsEq, hdEq, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 hEq
          exact ⟨sn, hk', hsEq, hdEq.symm⟩
      obtain ⟨sn, hkEq, rfl, rfl⟩ := hsn
      have hm23 : 23 < g.mEmit r' := by split_ifs at hkEq <;> omega
      let rl := relayOf (rankOf sn 0) (nodeOf r')
      have hndRl : nodeOf rl = nodeOf r' := by simp [rl, relayOf]
      have hrl22 : 22 < g.mEmit rl := (inv.ordIntra (nodeOf r') rl r' hndRl rfl hm23).1
      have hwaitLt : (if nodeOf (rankOf sn 0) = 0 then 20 else 21) < g.mEmit rl := by split_ifs <;> omega
      have hq1 := (hb_quiet_relay inv (rankOf sn 0) r' hkk hwaitLt).2
      obtain ⟨_, stW, _, hatW⟩ := inv.mEmitAt rl (if nodeOf (rankOf sn 0) = 0 then 20 else 21) hwaitLt
      by_cases hdrl : r' = rl
      · have hatW' : s.history[g.mEmitIdx r' (if nodeOf (rankOf sn 0) = 0 then 20 else 21)]? =
            some (.issued (metaCta r') (stW.emit)) := by
          rw [hdrl]; exact hatW
        have hpo := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 0) r' kk)
          (repInv_mEmitIdx_lt inv (by split_ifs at hkEq ⊢ <;> omega) hk) hatW' hat rfl rfl
        have hidx : g.mEmitIdx (relayOf (rankOf sn 0) (nodeOf r')) (if nodeOf (rankOf sn 0) = 0 then 20 else 21) =
            g.mEmitIdx r' (if nodeOf (rankOf sn 0) = 0 then 20 else 21) := congrFun (congrArg g.mEmitIdx hdrl.symm) _
        have hq1' : HB (repairedLaunch reach p w) s.history (p.relayDataCell (rankOf sn 0) r' kk)
            (g.delivIdx (.data (rankOf sn 0) r')) (g.mEmitIdx r' (if nodeOf (rankOf sn 0) = 0 then 20 else 21)) :=
          hidx ▸ hq1
        exact Or.inr (Or.inr (HB.trans hq1' hpo))
      · obtain ⟨_, _, _, hatRl22⟩ := inv.mEmitAt rl 22 hrl22
        obtain ⟨_, _, _, hatD23⟩ := inv.mEmitAt r' 23 hm23
        have hpo1 := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 0) r' kk)
          (repInv_mEmitIdx_lt inv (by split_ifs <;> omega) hrl22) hatW hatRl22 rfl rfl
        have hintra := hb_intra inv (p.relayDataCell (rankOf sn 0) r' kk) (nodeOf r') rl r' hndRl rfl hm23
        have hpo2 := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 0) r' kk)
          (repInv_mEmitIdx_lt inv (by split_ifs at hkEq <;> omega) hk) hatD23 hat rfl rfl
        exact Or.inr (Or.inr (HB.trans (HB.trans (HB.trans hq1 hpo1) hintra) hpo2))
    · exfalso; obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
      rcases hcls with ⟨_, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
      all_goals simp [Params.relayDataCell, relayCell, inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h
    · -- Pulling CTA is `pushCta d` (`localRankOf s0 = 1`) at step `14` or `15`
      obtain ⟨_, _, _, hat⟩ := inv.pEmitAt r' k hk
      have hsn : ∃ sn : Fin 2, k = (if sn = 0 then 14 else 15) ∧ s0 = rankOf sn 1 ∧ r' = d := by
        rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, sn, k1, hk', hk1, hEq⟩
        · simp [Params.relayDataCell, relayCell, relaySigCell] at h
        · obtain ⟨hsEq, hdEq, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 hEq
          exact ⟨sn, hk', hsEq, hdEq.symm⟩
      obtain ⟨sn, hkEq, rfl, rfl⟩ := hsn
      have hp13 : 13 < g.pEmit r' := by split_ifs at hkEq <;> omega
      have hm24 : 24 < g.mEmit r' := (inv.ordGrid2 r' hp13).1
      have hm23 : 23 < g.mEmit r' := by omega
      let rl := relayOf (rankOf sn 1) (nodeOf r')
      have hndRl : nodeOf rl = nodeOf r' := by simp [rl, relayOf]
      have hrl22 : 22 < g.mEmit rl := (inv.ordIntra (nodeOf r') rl r' hndRl rfl hm23).1
      have hwaitLt : (if nodeOf (rankOf sn 1) = 0 then 20 else 21) < g.mEmit rl := by split_ifs <;> omega
      have hq1 := (hb_quiet_relay inv (rankOf sn 1) r' hkk hwaitLt).2
      obtain ⟨_, stW, _, hatW⟩ := inv.mEmitAt rl (if nodeOf (rankOf sn 1) = 0 then 20 else 21) hwaitLt
      obtain ⟨_, _, _, hatD24⟩ := inv.mEmitAt r' 24 hm24
      obtain ⟨_, _, _, hatP13⟩ := inv.pEmitAt r' 13 hp13
      have hgrid := hb_grid2 inv (p.relayDataCell (rankOf sn 1) r' kk) r' hp13
      have hpoP := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 1) r' kk)
        (repInv_pEmitIdx_lt inv (by split_ifs at hkEq <;> omega) hk) hatP13 hat rfl rfl
      by_cases hdrl : r' = rl
      · have hatW' : s.history[g.mEmitIdx r' (if nodeOf (rankOf sn 1) = 0 then 20 else 21)]? =
            some (.issued (metaCta r') (stW.emit)) := by
          rw [hdrl]; exact hatW
        have hpoM := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 1) r' kk)
          (repInv_mEmitIdx_lt inv (by split_ifs <;> omega) hm24) hatW' hatD24 rfl rfl
        have hidx : g.mEmitIdx (relayOf (rankOf sn 1) (nodeOf r')) (if nodeOf (rankOf sn 1) = 0 then 20 else 21) =
            g.mEmitIdx r' (if nodeOf (rankOf sn 1) = 0 then 20 else 21) := congrFun (congrArg g.mEmitIdx hdrl.symm) _
        have hq1' : HB (repairedLaunch reach p w) s.history (p.relayDataCell (rankOf sn 1) r' kk)
            (g.delivIdx (.data (rankOf sn 1) r')) (g.mEmitIdx r' (if nodeOf (rankOf sn 1) = 0 then 20 else 21)) :=
          hidx ▸ hq1
        exact Or.inr (Or.inr (HB.trans (HB.trans (HB.trans hq1' hpoM) hgrid) hpoP))
      · obtain ⟨_, _, _, hatRl22⟩ := inv.mEmitAt rl 22 hrl22
        obtain ⟨_, _, _, hatD23⟩ := inv.mEmitAt r' 23 hm23
        have hpo1 := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 1) r' kk)
          (repInv_mEmitIdx_lt inv (by split_ifs <;> omega) hrl22) hatW hatRl22 rfl rfl
        have hintra := hb_intra inv (p.relayDataCell (rankOf sn 1) r' kk) (nodeOf r') rl r' hndRl rfl hm23
        have hpo2 := hb_po (l := repairedLaunch reach p w) (q := p.relayDataCell (rankOf sn 1) r' kk)
          (repInv_mEmitIdx_lt inv (by omega : 23 < 24) hm24) hatD23 hatD24 rfl rfl
        exact Or.inr (Or.inr (HB.trans (HB.trans (HB.trans (HB.trans (HB.trans hq1 hpo1) hintra) hpo2) hgrid) hpoP))
    · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
      simp only [Occurrence.access] at haccA
      cases tag with
      | data s1 d1 =>
        simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, Params.sendDataCell, inputCell] at haccA
        rcases haccA with ⟨k1, hk1, _, hEq, _⟩ | ⟨_, _, _, hEq, _⟩
        · obtain ⟨rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 hEq.symm
          exact Or.inl rfl
        · simp [Params.relayDataCell, relayCell] at hEq
      | split _ _ | offset _ _ | get _ _ =>
        simp [TxTag.transfer, splitPut, offsetPut, getTransfer, Event.accesses, Bump.accesses,
          Params.relayDataCell, relayCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell,
          metaSigCell, Params.outputDataCell, outputCell] at haccA
  | getDeliv s0 d kk hkk hd hEq hq =>
    subst hEq; subst hq
    have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hkk)
    rcases inv.histExhaust ia xa ha with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd', rfl⟩
    · exfalso; obtain ⟨_, hcls⟩ := mSeg_access_classify inv hk ha haccA
      rcases hcls with ⟨_, ⟨_, _, h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, ⟨_, _, h | h⟩ | ⟨_, _, h | h⟩⟩ | ⟨_, _, _, h | h | h⟩
      all_goals simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell] at h
    · exfalso; rcases mEmit_access_classify inv hk ha haccA with ⟨_, _, ⟨_, _, _, h⟩ | ⟨_, _, h⟩⟩ | ⟨_, _, _, _, _, _, h⟩
      all_goals simp [Params.outputDataCell, outputCell, metaSigCell, relaySigCell, Params.relayDataCell, relayCell] at h
    · exfalso; obtain ⟨_, _, hcls⟩ := pSeg_access_classify inv hk ha haccA
      rcases hcls with ⟨_, _, h | h | h⟩ | ⟨_, _, h | h | h⟩
      all_goals simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell, recvOffsetsCell] at h
    · exfalso; rcases pEmit_access_classify inv hk ha haccA with ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
      all_goals simp [Params.outputDataCell, outputCell, relaySigCell, Params.relayDataCell, relayCell] at h
    · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at ha; cases ha
      simp only [Occurrence.access] at haccA
      cases tag with
      | get s1 d1 =>
        simp [TxTag.transfer, getTransfer, Event.accesses, Bump.accesses] at haccA
        obtain ⟨k1, hk1, _, hEq, _⟩ := haccA
        obtain ⟨rfl, rfl, _⟩ := p.outputDataCell_inj hH hkk hk1 hEq.symm
        exact Or.inl rfl
      | split _ _ | offset _ _ | data _ _ =>
        simp [TxTag.transfer, splitPut, offsetPut, dataPut, Event.accesses, Bump.accesses,
          Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell,
          metaSigCell, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell] at haccA

/-- All-schedules data-race freedom (`DRF`) for `repairedLaunch reach` (arbitrary `reach : ShmemReach`,
covering both `.ownRank` and `.global`), proved with zero direct `CountingEdge`s (using only PO,
`RoundEdge` on `gridBar` and L272 `intraBar`, init→deliv, `SyncEdge.hb_of_readsFrom`, and signed M6
`QuietCompletionEdge`). -/
theorem repaired_drf (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) :
    DRF (repairedLaunch reach p w) init := by
  intro sched final run hrace
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  obtain ⟨i, j, x, y, q, k, k', m, m', hij, hx, hy, hax, hay, hwr, hna, hnhb⟩ := hrace
  rcases hwr with hw1 | hw2
  · rcases ordered_write_access hfits inv hx hy hax hw1 hay with heq | hat | hhb
    · omega
    · exact hna hat
    · exact hnhb hhb
  · rcases ordered_write_access hfits inv hy hx hay hw2 hax with heq | hat | hhb
    · omega
    · exact hna (by
        cases m with
        | plain => simp [Mode.AtomicFor] at hat
        | shmem _ => cases m' <;> simp [Mode.AtomicFor] at hat ⊢
        | atomic s1 _ =>
          cases m' with
          | plain | shmem _ => simp [Mode.AtomicFor] at hat
          | atomic s2 _ =>
            simp only [Mode.AtomicFor] at hat ⊢
            exact ⟨by cases s1 <;> simp [Scope.covers] at hat ⊢
                      · exact ⟨by rw [← hat.2.2]; exact hat.2.1, hat.2.2.symm⟩
                      · exact hat.2.symm,
                   by cases s2 <;> simp [Scope.covers] at hat ⊢
                      · exact ⟨by rw [← hat.1.2]; exact hat.1.1, hat.1.2.symm⟩
                      · exact hat.1.symm⟩)
    · exact Nat.lt_asymm hij (HB.lt hhb)

/-! ## 9. Fault freedom, `Safe`, `CanCompleteFromEveryPrefix`, and `Completes` -/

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

/-- On any reachable run of any launch, every `InFlight` cell belongs to the destination of some
currently pending transfer. -/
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

private theorem pending_dst_classify {reach p w init g s} (inv : RepInv reach p w init g s)
    {o : Outstanding} (ho : o ∈ s.pending) {q : Addr} (hq : q ∈ o.transfer.dst) :
    (∃ s0 d, g.deliv (.split s0 d) = false ∧ q = recvSplitsCell d s0) ∨
    (∃ s0 d, g.deliv (.offset s0 d) = false ∧ q = recvOffsetsCell d s0) ∨
    (∃ s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.data s0 d) = false ∧ q = p.relayDataCell s0 d kk) ∨
    (∃ s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.get s0 d) = false ∧ q = p.outputDataCell s0 d kk) := by
  obtain ⟨tag, _, hd, _, htr, _, _⟩ := inv.pendingToTag o ho
  rw [htr] at hq
  cases tag with
  | split s0 d =>
    simp [TxTag.transfer, splitPut] at hq
    exact Or.inl ⟨s0, d, hd, hq⟩
  | offset s0 d =>
    simp [TxTag.transfer, offsetPut] at hq
    exact Or.inr (Or.inl ⟨s0, d, hd, hq⟩)
  | data s0 d =>
    simp [TxTag.transfer, dataPut] at hq
    obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inl ⟨s0, d, kk, hkk, hd, rfl⟩))
  | get s0 d =>
    simp [TxTag.transfer, getTransfer] at hq
    obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inr ⟨s0, d, kk, hkk, hd, rfl⟩))

private theorem tag_complete_accessible (p : Params) (tag : TxTag) :
    (Event.complete (tag.transfer p)).AccessibleBy isSymm tag.owner := by
  intro k q m hacc
  cases tag with
  | split s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvSplitsCell, inSplitsCell, metaSigCell, isSymm]
  | offset s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvOffsetsCell, perNodeOffCell, metaSigCell, isSymm]
  | data s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, isSymm]
  | get s0 d =>
    simp [TxTag.transfer, getTransfer, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, _, _, rfl, _⟩ := hacc
    refine ⟨trivial, Or.inl ?_⟩
    simp [Params.outputDataCell, outputCell, TxTag.owner, pullCtaOf, metaCta, pushCta]
    split_ifs <;> rfl

private theorem tag_complete_live {P : Type} (p : Params) (s : Config P) (tag : TxTag) :
    ∀ k q m, (k, q, m) ∈ (Event.complete (tag.transfer p)).accesses → q.space.live s.Running := by
  intro k q m hacc
  cases tag with
  | split s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvSplitsCell, inSplitsCell, metaSigCell]
  | offset s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvOffsetsCell, perNodeOffCell, metaSigCell]
  | data s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]
  | get s0 d =>
    simp [TxTag.transfer, getTransfer, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, _, _, rfl, _⟩ := hacc
    simp [Space.live, Params.outputDataCell, outputCell]

private theorem tag_completion_counter {reach p w init g s} (inv : RepInv reach p w init g s) (tag : TxTag) :
    ∃ b, (tag.transfer p).completion = some b ∧
      (∃ old, s.count? (repairedLaunch reach p w).initialCount b.counter = some old) ∧
      (∀ q, b.counter = .word q → q ∉ (tag.transfer p).dst) := by
  cases tag with
  | split s0 d =>
    refine ⟨_, rfl, ⟨if g.deliv (.split s0 d) then 1 else 0, ?_⟩, ?_⟩
    · simp [Machine.count?, inv.memMetaSig]
    · intro q hq; cases hq; simp [TxTag.transfer, splitPut, metaSigCell, recvSplitsCell]
  | offset s0 d =>
    refine ⟨_, rfl, ⟨if g.deliv (.offset s0 d) then 1 else 0, ?_⟩, ?_⟩
    · simp [Machine.count?, inv.memMetaSig]
    · intro q hq; cases hq; simp [TxTag.transfer, offsetPut, metaSigCell, recvOffsetsCell]
  | data s0 d =>
    refine ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩
  | get s0 d =>
    refine ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩

private theorem metaSeg_at (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((repairedLaunch reach p w).program (metaCta r)).segment k =
      if k = 2 then buildMetaSeg r
      else if k = 20 then computeOutMetaSeg r
      else if k = 26 then readMetaForPullSeg r (rankOf 0 0)
      else if k = 27 then readMetaForPullSeg r (rankOf 1 0)
      else idleSeg (metaCta r) := by
  by_cases hk : k < 33
  · interval_cases k <;> simp [repairedLaunch, d3Launch, planOf, metaPlan, mkStep]
  · have hnone : (planOf true true p (metaCta r) true)[k]? = none := by
      rw [List.getElem?_eq_none_iff]; simp [planOf, metaPlan]; omega
    simp only [repairedLaunch, d3Launch, hnone]
    split_ifs <;> try omega
    rfl

private theorem pushSeg_at (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((repairedLaunch reach p w).program (pushCta r)).segment k =
      if k = 2 then readMetaForPushSeg r (rankOf 0 0)
      else if k = 3 then readMetaForPushSeg r (rankOf 0 1)
      else if k = 7 then readMetaForPushSeg r (rankOf 1 0)
      else if k = 8 then readMetaForPushSeg r (rankOf 1 1)
      else if k = 14 then readMetaForPullSeg r (rankOf 0 1)
      else if k = 15 then readMetaForPullSeg r (rankOf 1 1)
      else idleSeg (pushCta r) := by
  by_cases hk : k < 19
  · interval_cases k <;> simp [repairedLaunch, d3Launch, planOf, pushPlan, mkStep]
  · have hnone : (planOf true true p (pushCta r) true)[k]? = none := by
      rw [List.getElem?_eq_none_iff]; simp [planOf, pushPlan]; omega
    simp only [repairedLaunch, d3Launch, hnone]
    split_ifs <;> try omega
    rfl

/-- Every ready agent on a reachable configuration of `repairedLaunch reach` can take `step.segment`. -/
private theorem ready_agent_can_step {reach p w init g s sched}
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched s)
    (inv : RepInv reach p w init g s) {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step (repairedLaunch reach p w) s (.agent a) next := by
  have hnotIF_of_nonDst : ∀ q,
      (∀ s0 d, q ≠ recvSplitsCell d s0) → (∀ s0 d, q ≠ recvOffsetsCell d s0) →
      (∀ s0 d kk, kk < p.count s0 d * p.H → q ≠ p.relayDataCell s0 d kk) →
      (∀ s0 d kk, kk < p.count s0 d * p.H → q ≠ p.outputDataCell s0 d kk) →
      ¬ InFlight s.trace q := fun q h1 h2 h3 h4 hif => by
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with ⟨s0, d, _, rfl⟩ | ⟨s0, d, _, rfl⟩ | ⟨s0, d, kk, hkk, _, rfl⟩ | ⟨s0, d, kk, hkk, _, rfl⟩
    · exact h1 s0 d rfl
    · exact h2 s0 d rfl
    · exact h3 s0 d kk hkk rfl
    · exact h4 s0 d kk hkk rfl
  have hnotIF_reg : ∀ q : Addr,
      q.region ≠ "recv_splits" → q.region ≠ "recv_offsets" →
      q.region ≠ "transfer_buffer" → q.region ≠ "output" → ¬ InFlight s.trace q :=
    fun q h1 h2 h3 h4 => hnotIF_of_nonDst q
      (fun _ _ h => h1 (by rw [h]; rfl)) (fun _ _ h => h2 (by rw [h]; rfl))
      (fun _ _ _ _ h => h3 (by rw [h]; rfl)) (fun _ _ _ _ h => h4 (by rw [h]; rfl))
  cases hr : agentRole a with
  | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := pushSeg_at reach p w r (g.pEmit r)
        by_cases c2 : g.pEmit r = 2
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = readMetaForPushSeg r (rankOf 0 0) := by
            rw [hsegEq, if_pos c2]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          all_goals refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
        by_cases c3 : g.pEmit r = 3
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = readMetaForPushSeg r (rankOf 0 1) := by
            rw [hsegEq, if_neg c2, if_pos c3]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          all_goals refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
        by_cases c7 : g.pEmit r = 7
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = readMetaForPushSeg r (rankOf 1 0) := by
            rw [hsegEq, if_neg c2, if_neg c3, if_pos c7]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          all_goals refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
        by_cases c8 : g.pEmit r = 8
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = readMetaForPushSeg r (rankOf 1 1) := by
            rw [hsegEq, if_neg c2, if_neg c3, if_neg c7, if_pos c8]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          all_goals refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
        by_cases c14 : g.pEmit r = 14
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = readMetaForPullSeg r (rankOf 0 1) := by
            rw [hsegEq, if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_pos c14]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPullSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
            obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
            rcases pending_dst_classify inv ho hq' with ⟨_, _, _, h⟩ | ⟨s0, d0, hd, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
            · simp [recvOffsetsCell, recvSplitsCell] at h
            · simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
              have hdEq : r = d0 := Fin.ext h.1; have hsEq : rankOf 0 1 = s0 := Fin.ext h.2.2
              subst hdEq; subst hsEq
              have hm24 := (inv.ordGrid2 r (by omega)).1
              have hdel := (inv.ordMetaOffset r (rankOf 0 1) (by omega)).1
              rw [hdel] at hd; cases hd
            · simp [recvOffsetsCell, Params.relayDataCell, relayCell] at h
            · simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h
        by_cases c15 : g.pEmit r = 15
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = readMetaForPullSeg r (rankOf 1 1) := by
            rw [hsegEq, if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_neg c14, if_pos c15]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPullSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
            obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
            rcases pending_dst_classify inv ho hq' with ⟨_, _, _, h⟩ | ⟨s0, d0, hd, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
            · simp [recvOffsetsCell, recvSplitsCell] at h
            · simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
              have hdEq : r = d0 := Fin.ext h.1; have hsEq : rankOf 1 1 = s0 := Fin.ext h.2.2
              subst hdEq; subst hsEq
              have hm24 := (inv.ordGrid2 r (by omega)).1
              have hdel := (inv.ordMetaOffset r (rankOf 1 1) (by omega)).1
              rw [hdel] at hd; cases hd
            · simp [recvOffsetsCell, Params.relayDataCell, relayCell] at h
            · simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h
        · have hseg : ((repairedLaunch reach p w).program (pushCta r)).segment (g.pEmit r) = idleSeg (pushCta r) := by
            rw [hsegEq, if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_neg c14, if_neg c15]
          exact ⟨_, step.segment atPC hseg.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := metaSeg_at reach p w r (g.mEmit r)
        by_cases c2 : g.mEmit r = 2
        · have hseg : ((repairedLaunch reach p w).program (metaCta r)).segment (g.mEmit r) = buildMetaSeg r := by
            rw [hsegEq, if_pos c2]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ (rfl : (buildMetaSeg r).run s.mem = some (buildMetaState r s.mem))⟩
          intro q hq
          simp only [Set.mem_union, buildMetaSeg, buildMetaReads, buildMetaWrites] at hq
          rcases hq with ⟨d, rfl⟩ | ⟨d, rfl | rfl⟩
          all_goals refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell])⟩
        by_cases c20 : g.mEmit r = 20
        · have hseg : ((repairedLaunch reach p w).program (metaCta r)).segment (g.mEmit r) = computeOutMetaSeg r := by
            rw [hsegEq, if_neg c2, if_pos c20]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ (rfl : (computeOutMetaSeg r).run s.mem = some (computeOutMetaState r s.mem))⟩
          intro q hq
          simp only [Set.mem_union, computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites] at hq
          rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
            obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
            rcases pending_dst_classify inv ho hq' with ⟨s1, d1, hd, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
            · simp only [recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
              have hdEq : r = d1 := Fin.ext h.1; have hsEq : s0 = s1 := Fin.ext h.2.2
              subst hdEq; subst hsEq
              have hdel := (inv.ordMetaSplit r s0 (by omega)).1; rw [hdel] at hd; cases hd
            · simp [recvSplitsCell, recvOffsetsCell] at h
            · simp [recvSplitsCell, Params.relayDataCell, relayCell] at h
            · simp [recvSplitsCell, Params.outputDataCell, outputCell] at h
          · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
            obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
            rcases pending_dst_classify inv ho hq' with ⟨_, _, _, h⟩ | ⟨s1, d1, hd, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
            · simp [recvOffsetsCell, recvSplitsCell] at h
            · simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
              have hdEq : r = d1 := Fin.ext h.1; have hsEq : s0 = s1 := Fin.ext h.2.2
              subst hdEq; subst hsEq
              have hdel := (inv.ordMetaOffset r s0 (by omega)).1; rw [hdel] at hd; cases hd
            · simp [recvOffsetsCell, Params.relayDataCell, relayCell] at h
            · simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
        by_cases c26 : g.mEmit r = 26
        · have hseg : ((repairedLaunch reach p w).program (metaCta r)).segment (g.mEmit r) = readMetaForPullSeg r (rankOf 0 0) := by
            rw [hsegEq, if_neg c2, if_neg c20, if_pos c26]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPullSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
            obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
            rcases pending_dst_classify inv ho hq' with ⟨_, _, _, h⟩ | ⟨s1, d1, hd, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
            · simp [recvOffsetsCell, recvSplitsCell] at h
            · simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
              have hdEq : r = d1 := Fin.ext h.1; have hsEq : rankOf 0 0 = s1 := Fin.ext h.2.2
              subst hdEq; subst hsEq
              have hdel := (inv.ordMetaOffset r (rankOf 0 0) (by omega)).1; rw [hdel] at hd; cases hd
            · simp [recvOffsetsCell, Params.relayDataCell, relayCell] at h
            · simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h
        by_cases c27 : g.mEmit r = 27
        · have hseg : ((repairedLaunch reach p w).program (metaCta r)).segment (g.mEmit r) = readMetaForPullSeg r (rankOf 1 0) := by
            rw [hsegEq, if_neg c2, if_neg c20, if_neg c26, if_pos c27]
          refine ⟨_, step.segment atPC hseg.symm rfl ?_ rfl⟩
          intro q hq; simp [readMetaForPullSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
            obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
            rcases pending_dst_classify inv ho hq' with ⟨_, _, _, h⟩ | ⟨s1, d1, hd, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
            · simp [recvOffsetsCell, recvSplitsCell] at h
            · simp only [recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
              have hdEq : r = d1 := Fin.ext h.1; have hsEq : rankOf 1 0 = s1 := Fin.ext h.2.2
              subst hdEq; subst hsEq
              have hdel := (inv.ordMetaOffset r (rankOf 1 0) (by omega)).1; rw [hdel] at hd; cases hd
            · simp [recvOffsetsCell, Params.relayDataCell, relayCell] at h
            · simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h
        · have hseg : ((repairedLaunch reach p w).program (metaCta r)).segment (g.mEmit r) = idleSeg (metaCta r) := by
            rw [hsegEq, if_neg c2, if_neg c20, if_neg c26, if_neg c27]
          exact ⟨_, step.segment atPC hseg.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc

/-- Every waiting agent on a reachable configuration of `repairedLaunch reach` has accessible,
non-in-flight emission `h` (`t = []`, `h.actor = a`), and either takes `step.fire` or is a
well-formed `BlockedGroup`. -/
private theorem relayData_not_inFlight_of_sig {reach p w init g s sched} (hfits : p.FitsRelay)
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched s)
    (inv : RepInv reach p w init g s) (s0 d : Fin 4) {kk : Nat} (hkk : kk < p.count s0 d * p.H)
    (hsig : (if nodeOf d = 0 then 6 else 11) < g.pEmit s0) :
    ¬ InFlight s.trace (p.relayDataCell s0 d kk) := by
  intro hif
  obtain ⟨o, ho, hq'⟩ := inFlight_implies_mem_pending run hif
  rcases pending_dst_classify inv ho hq' with ⟨_, _, _, h'⟩ | ⟨_, _, _, h'⟩ | ⟨s1, d1, k1, hk1, hd, h'⟩ | ⟨_, _, _, _, _, h'⟩
  · simp [Params.relayDataCell, relayCell, recvSplitsCell] at h'
  · simp [Params.relayDataCell, relayCell, recvOffsetsCell] at h'
  · have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hkk)
    obtain ⟨rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 h'
    have hdel : g.deliv (.data s0 d) = true := by
      cases hnd : nodeOf d using Fin.cases with
      | zero => exact (inv.ordPushQuiet0 s0 d hnd (by rw [hnd] at hsig; simp at hsig; omega)).1
      | succ i =>
        have hnd1 : nodeOf d = 1 := by fin_cases i; exact hnd
        exact (inv.ordPushQuiet1 s0 d hnd1 (by rw [hnd1] at hsig; simp at hsig; omega)).1
    rw [hdel] at hd; cases hd
  · simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h'

private theorem sig_emitted_of_meta_ge24 {reach p w init g s} (inv : RepInv reach p w init g s)
    (s0 d : Fin 4) (hm23 : 23 < g.mEmit d) :
    (if nodeOf d = 0 then 6 else 11) < g.pEmit s0 := by
  let rl := relayOf s0 (nodeOf d)
  have hndRl : nodeOf rl = nodeOf d := by simp [rl, relayOf]
  have hm22 := (inv.ordIntra (nodeOf d) rl d hndRl rfl hm23).1
  have hrel := (inv.ordRelayWait rl (nodeOf s0) (by split_ifs <;> omega)).1
  have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  simpa [hsEq, hndRl] using hrel

private theorem waiting_agent_step_or_blocked {reach p w init g s sched} (hfits : p.FitsRelay)
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched s)
    (inv : RepInv reach p w init g s) {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : s.pc a = some (.waiting h t k)) :
    (∃ next, step (repairedLaunch reach p w) s (.agent a) next) ∨
      ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup (repairedLaunch reach p w) a s.toMachine (h :: t)) := by
  have hinfo : h.actor = a ∧ t = [] ∧ h.data = .noValue ∧
      h.event.AccessibleBy isSymm a ∧
      (∀ ak q m, (ak, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ actual, s.count? (repairedLaunch reach p w).initialCount c = some actual) ∧
      (∀ b, h.event = .bump b → b.op = .add → ∃ old, s.count? (repairedLaunch reach p w).initialCount b.counter = some old) ∧
      (∀ tr, h.event = .initiate tr → tr.src.length = tr.dst.length) ∧
      (∀ ak q m, h.event ≠ .access ak q m) ∧
      (∀ tr, h.event ≠ .complete tr) := by
    have hnotIF_sig : ∀ q,
        (∀ s0 d, q ≠ recvSplitsCell d s0) → (∀ s0 d, q ≠ recvOffsetsCell d s0) →
        (∀ s0 d kk, kk < p.count s0 d * p.H → q ≠ p.relayDataCell s0 d kk) →
        (∀ s0 d kk, kk < p.count s0 d * p.H → q ≠ p.outputDataCell s0 d kk) →
        ¬ InFlight s.trace q := fun q h1 h2 h3 h4 hif => by
      obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
      rcases pending_dst_classify inv ho hq with ⟨s0, d, _, rfl⟩ | ⟨s0, d, _, rfl⟩ | ⟨s0, d, kk, hkk, _, rfl⟩ | ⟨s0, d, kk, hkk, _, rfl⟩
      · exact h1 s0 d rfl
      · exact h2 s0 d rfl
      · exact h3 s0 d kk hkk rfl
      · exact h4 s0 d kk hkk rfl
    cases hr : agentRole a with
    | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, hpe, st, hst, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          interval_cases hk : g.pEmit r <;>
            (simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
              List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
              Option.some.injEq] at hst; subst hst)
          all_goals
            refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, (fun _ _ _ he => by cases he), (fun _ he => by cases he)⟩
          all_goals first
            | (intro _ _ _ ha'; simp [Event.accesses, Bump.accesses, dataPut, getTransfer, gridBar] at ha'
               try (rcases ha' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm])
               try (obtain ⟨_, _, _, rfl, _⟩ := ha'; simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, isSymm])
               done)
            | (intro _ _ _ ha'; simp [Event.accesses, Bump.accesses, dataPut, getTransfer, gridBar] at ha'
               try (rcases ha' with ⟨_, rfl, _⟩; exact hnotIF_sig _ (fun _ _ => by simp [relaySigCell, recvSplitsCell]) (fun _ _ => by simp [relaySigCell, recvOffsetsCell]) (fun _ _ _ _ => by simp [relaySigCell, Params.relayDataCell, relayCell]) (fun _ _ _ _ => by simp [relaySigCell, Params.outputDataCell, outputCell]))
               try (obtain ⟨kk, hkk, _, rfl, _⟩ := ha'
                    exact relayData_not_inFlight_of_sig hfits run inv _ r hkk
                      (sig_emitted_of_meta_ge24 inv _ r (by have := (inv.ordGrid2 r (by omega)).1; omega)))
               done)
            | (intro c cmp n m he; cases he <;> exact ⟨_, rfl⟩)
            | (intro b he _; cases he <;>
               (first | exact ⟨_, rfl⟩ | exact ⟨_, by simp [Machine.count?, inv.memRelaySig]; rfl⟩))
            | (intro tr he; cases he <;> simp [dataPut, getTransfer])
        · rw [atPC] at hpc; cases hpc
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, hme, st, hst, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          interval_cases hk : g.mEmit r <;>
            (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
              List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
              Option.some.injEq] at hst; subst hst)
          all_goals
            refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, (fun _ _ _ he => by cases he), (fun _ he => by cases he)⟩
          all_goals first
            | (intro _ _ _ ha'; simp [Event.accesses, Bump.accesses, splitPut, offsetPut, getTransfer, peBar, gridBar, intraBar] at ha'
               try (rcases ha' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, relaySigCell, isSymm])
               try (obtain ⟨_, _, _, rfl, _⟩ := ha'; simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, isSymm])
               done)
            | (intro _ _ _ ha'; simp [Event.accesses, Bump.accesses, splitPut, offsetPut, getTransfer, peBar, gridBar, intraBar] at ha'
               try (rcases ha' with ⟨_, rfl, _⟩; exact hnotIF_sig _ (fun _ _ => by simp [metaSigCell, relaySigCell, recvSplitsCell]) (fun _ _ => by simp [metaSigCell, relaySigCell, recvOffsetsCell]) (fun _ _ _ _ => by simp [metaSigCell, relaySigCell, Params.relayDataCell, relayCell]) (fun _ _ _ _ => by simp [metaSigCell, relaySigCell, Params.outputDataCell, outputCell]))
               try (obtain ⟨kk, hkk, _, rfl, _⟩ := ha'
                    exact relayData_not_inFlight_of_sig hfits run inv _ r hkk
                      (sig_emitted_of_meta_ge24 inv _ r (by omega)))
               done)
            | (intro c cmp n m he; cases he <;>
               (first | exact ⟨_, rfl⟩ | exact ⟨_, by simp [Machine.count?, inv.memMetaSig]; rfl⟩ | exact ⟨_, by simp [Machine.count?, inv.memRelaySig]; rfl⟩))
            | (intro b he _; cases he <;> exact ⟨_, rfl⟩)
            | (intro tr he; cases he <;> simp [splitPut, offsetPut, getTransfer])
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
      have hfire : Fire (repairedLaunch reach p w) s.toMachine h s.mem s.pending none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .fence act m
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | wait c cmp n m =>
      obtain ⟨actual, hread⟩ := hwaitCnt c cmp n m hev
      by_cases hena : cmp.holds actual n
      · left
        obtain ⟨_, hfire⟩ : ∃ v, Fire (repairedLaunch reach p w) s.toMachine h s.mem s.pending v := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact ⟨_, .wait act c cmp n m actual hread hena⟩
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · right
        exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _,
          ⟨hact ▸ hacc, hfree, Or.inr ⟨c, cmp, n, m, actual, hdata, hev, hread, hena⟩⟩⟩
    | bump b =>
      left
      have hread : b.op = .add → ∃ old, s.count? (repairedLaunch reach p w).initialCount b.counter = some old :=
        hbumpCnt b hev
      have ⟨old, hold⟩ : ∃ old, b.op = .add → s.count? (repairedLaunch reach p w).initialCount b.counter = some old := by
        cases hop : b.op with
        | add => obtain ⟨old, h'⟩ := hread hop; exact ⟨old, fun _ => h'⟩
        | set => exact ⟨0, fun h' => by cases h'⟩
      have hfire : Fire (repairedLaunch reach p w) s.toMachine h (bumpMem w s.mem b old) s.pending
          (if b.op = .add then (match b.counter with | .word _ => some (.of .nat old) | _ => none) else none) := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b old hold
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | initiate tr =>
      left
      have hlen := hinitLen tr hev
      have hfire : Fire (repairedLaunch reach p w) s.toMachine h s.mem
          (⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending) none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .initiate act tr hlen
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩

/-- Unconditional fault freedom (`¬ Fault`) on every reachable configuration of `repairedLaunch reach`. -/
theorem repaired_no_fault (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched final →
      ¬ Fault (repairedLaunch reach p w) final := by
  intro sched final run hfault
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  rcases hfault with ⟨a, cursor, atPC, hnoStep, hnotBlk⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact hnoStep (ready_agent_can_step run inv atPC)
    | waiting h t k =>
      rcases waiting_agent_step_or_blocked hfits run inv atPC with hstep | hblk
      · exact hnoStep hstep
      · exact hnotBlk hblk
  · obtain ⟨tag, _, _, hown, htr, _, _⟩ := inv.pendingToTag o ho
    obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag
    rcases hpf with hacc | ⟨k, q, m, hacc, hdead⟩ | ⟨b', hb', _, hnone⟩ | ⟨b', q, hb', hcw, hmem⟩
    · exact hacc (hown ▸ htr ▸ tag_complete_accessible p tag)
    · exact hdead (tag_complete_live p final tag k q m (htr ▸ hacc))
    · rw [htr, hcomp] at hb'; cases hb'; rw [hcnt] at hnone; cases hnone
    · rw [htr, hcomp] at hb'; cases hb'; exact hdisj q hcw (htr ▸ hmem)

/-- Signed `Safe` judgment (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`) for `repairedLaunch reach`. -/
theorem repaired_safe (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) :
    Safe (repairedLaunch reach p w) init :=
  ⟨repaired_sound reach p w, repaired_drf reach p w hfits hinit, repaired_no_fault reach p w hfits hinit⟩

/-- No two pending transfers in `repairedLaunch reach` are ordered by `FencedBefore` (the only
blocking `nbi = false` transfers are `getTransfer`s at `pushCta` steps 14/15 and `metaCta` steps
26/27, whereas the only `.fence` events occur at `pushCta` steps 4 and 9). -/
private theorem no_fencedBefore {reach p w init g s} (inv : RepInv reach p w init g s)
    {x y : Outstanding} (hx : x ∈ s.pending) (hy : y ∈ s.pending) :
    ¬ FencedBefore s.toMachine x y := by
  rintro ⟨hnbiX, _, ⟨caller, idx, fm, hcovX, _, hlt1, _, hfence⟩, _⟩
  obtain ⟨tagX, htiX, _, hownX, htrX, hstX, _⟩ := inv.pendingToTag x hx
  have hxGet : ∃ s0 d0, tagX = .get s0 d0 := by
    cases tagX with
    | get s0 d0 => exact ⟨s0, d0, rfl⟩
    | split _ _ | offset _ _ | data _ _ => simp [TxTag.transfer, splitPut, offsetPut, dataPut] at htrX; rw [htrX] at hnbiX; cases hnbiX
  obtain ⟨s0, d0, rfl⟩ := hxGet
  cases hget : s.history[idx]? with
  | none => simp [hget] at hfence
  | some occ =>
    rw [hget] at hfence
    simp only [Option.bind_eq_bind, Option.bind_some] at hfence
    rcases inv.histExhaust idx occ hget with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
    · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hget; cases hget; simp [Occurrence.event?] at hfence
    · obtain ⟨_, st, hst, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hget; cases hget
      have hkLt : k < 33 := by have := (inv.mBounds r').2.2; omega
      interval_cases k <;>
        (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
          List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
          Option.some.injEq] at hst; subst hst; simp [Occurrence.event?] at hfence)
    · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hget; cases hget; simp [Occurrence.event?] at hfence
    · obtain ⟨_, st, hst, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hget; cases hget
      have hkLt : k < 19 := by have := (inv.pBounds r').2.2; omega
      have hcaller : caller = pushCta r' ∧ (k = 4 ∨ k = 9) := by
        interval_cases k <;>
          (simp only [repPushPlan, pushPlan, mkStep, ↓reduceIte,
            List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
            Option.some.injEq] at hst; subst hst; simp [Occurrence.event?] at hfence)
        · exact ⟨hfence.1.symm, Or.inl rfl⟩
        · exact ⟨hfence.1.symm, Or.inr rfl⟩
      obtain ⟨rfl, hk49⟩ := hcaller
      have hownEq : x.owner = pullCtaOf d0 s0 := hownX
      rw [hownEq] at hcovX
      have hsame : pushCta r' = pullCtaOf d0 s0 := by
        rcases hcovX with h | ⟨_, _, _, h, _⟩
        · exact h
        · simp [pushCta] at h
      unfold pullCtaOf at hsame
      split_ifs at hsame with hlr0
      · simp [pushCta, metaCta] at hsame
      · have hrEq : r' = d0 := by simp [pushCta] at hsame; exact Fin.ext hsame
        subst hrEq
        have hstEq : x.start = g.pEmitIdx r' (if nodeOf s0 = 0 then 14 else 15) := by
          rw [hstX]; unfold Ghost.tagInitIdx
          simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hlr0]
        have hltInit : (if nodeOf s0 = 0 then 14 else 15) < g.pEmit r' := by
          unfold Ghost.tagInit at htiX
          simpa [TxTag.isMeta, TxTag.rank, TxTag.initStep, hlr0] using htiX
        have hord := repInv_pEmitIdx_lt inv (k₁ := k) (k₂ := if nodeOf s0 = 0 then 14 else 15)
          (by rcases hk49 with rfl | rfl <;> split_ifs <;> omega) hltInit
        omega
    · obtain ⟨_, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hget; cases hget; simp [Occurrence.event?] at hfence

/-- Distinct pending tags in `repairedLaunch reach` have pairwise disjoint completion accesses vs
destination lists. -/
private theorem pending_complete_free {reach p w init g s} (hfits : p.FitsRelay)
    (inv : RepInv reach p w init g s)
    {o other : Outstanding} (ho : o ∈ s.pending) (hoth : other ∈ s.pending) (hne : o.start ≠ other.start) :
    ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → q ∉ other.transfer.dst := by
  intro k q m hacc hq
  obtain ⟨tag, _, _, _, htr, hst, _⟩ := inv.pendingToTag o ho
  obtain ⟨tag', _, _, _, htr', hst', _⟩ := inv.pendingToTag other hoth
  have hneTag : tag ≠ tag' := fun h => hne (by rw [hst, hst', h])
  rw [htr] at hacc; rw [htr'] at hq
  cases tag with
  | split s0 d0 =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split s1 d1 =>
        simp [TxTag.transfer, splitPut, recvSplitsCell, inSplitsCell, metaSigCell] at hq
        try exact hneTag (by rw [Fin.ext hq.1, Fin.ext hq.2])
      | offset s1 d1 => simp [TxTag.transfer, offsetPut, recvSplitsCell, inSplitsCell, metaSigCell, recvOffsetsCell] at hq
      | data s1 d1 => simp [TxTag.transfer, dataPut, recvSplitsCell, inSplitsCell, metaSigCell, Params.relayDataCell, relayCell] at hq
      | get s1 d1 => simp [TxTag.transfer, getTransfer, recvSplitsCell, inSplitsCell, metaSigCell, Params.outputDataCell, outputCell] at hq
  | offset s0 d0 =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split s1 d1 => simp [TxTag.transfer, splitPut, recvOffsetsCell, perNodeOffCell, metaSigCell, recvSplitsCell] at hq
      | offset s1 d1 =>
        simp [TxTag.transfer, offsetPut, recvOffsetsCell, perNodeOffCell, metaSigCell] at hq
        try exact hneTag (by rw [Fin.ext hq.1, Fin.ext hq.2])
      | data s1 d1 => simp [TxTag.transfer, dataPut, recvOffsetsCell, perNodeOffCell, metaSigCell, Params.relayDataCell, relayCell] at hq
      | get s1 d1 => simp [TxTag.transfer, getTransfer, recvOffsetsCell, perNodeOffCell, metaSigCell, Params.outputDataCell, outputCell] at hq
  | data s0 d0 =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split s1 d1 => simp [TxTag.transfer, splitPut, Params.relayDataCell, relayCell, recvSplitsCell] at hq
      | offset s1 d1 => simp [TxTag.transfer, offsetPut, Params.relayDataCell, relayCell, recvOffsetsCell] at hq
      | data s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq
        obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hkk)
        obtain ⟨rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm
        exact hneTag rfl
      | get s1 d1 => simp [TxTag.transfer, getTransfer, Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at hq
    · cases tag' with
      | split s1 d1 => simp [TxTag.transfer, splitPut, Params.sendDataCell, inputCell, recvSplitsCell] at hq
      | offset s1 d1 => simp [TxTag.transfer, offsetPut, Params.sendDataCell, inputCell, recvOffsetsCell] at hq
      | data s1 d1 => simp [TxTag.transfer, dataPut, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell] at hq
      | get s1 d1 => simp [TxTag.transfer, getTransfer, Params.sendDataCell, inputCell, Params.outputDataCell, outputCell] at hq
  | get s0 d0 =>
    simp [TxTag.transfer, getTransfer, Event.accesses, Bump.accesses] at hacc
    obtain ⟨kk, hkk, _, rfl, _⟩ := hacc
    cases tag' with
    | split s1 d1 => simp [TxTag.transfer, splitPut, Params.outputDataCell, outputCell, recvSplitsCell] at hq
    | offset s1 d1 => simp [TxTag.transfer, offsetPut, Params.outputDataCell, outputCell, recvOffsetsCell] at hq
    | data s1 d1 => simp [TxTag.transfer, dataPut, Params.outputDataCell, outputCell, Params.relayDataCell, relayCell] at hq
    | get s1 d1 =>
      simp [TxTag.transfer, getTransfer] at hq
      obtain ⟨k1, hk1, heq⟩ := hq
      have hH : 0 < p.H := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hkk)
      obtain ⟨rfl, rfl, _⟩ := p.outputDataCell_inj hH hkk hk1 heq.symm
      exact hneTag rfl

/-- Total remaining segment and emit steps across all 8 active CTAs (each `metaCta` runs 34
segments + 33 emits; each `pushCta` runs 20 segments + 19 emits). -/
private def remRank (g : Ghost) (r : Fin 4) : Nat :=
  (34 - g.mSeg r) + (33 - g.mEmit r) + (20 - g.pSeg r) + (19 - g.pEmit r)

private def remSteps (g : Ghost) : Nat :=
  remRank g 0 + remRank g 1 + remRank g 2 + remRank g 3

private theorem remSteps_zero_meta {g : Ghost} (h0 : remSteps g = 0) (r : Fin 4)
    (hb : g.mEmit r ≤ g.mSeg r ∧ g.mSeg r ≤ g.mEmit r + 1 ∧ g.mEmit r ≤ 33) :
    g.mSeg r = 34 ∧ g.mEmit r = 33 := by
  have hr : remRank g r = 0 := by
    unfold remSteps at h0; rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
  unfold remRank at hr; omega

private theorem remSteps_zero_push {g : Ghost} (h0 : remSteps g = 0) (r : Fin 4)
    (hb : g.pEmit r ≤ g.pSeg r ∧ g.pSeg r ≤ g.pEmit r + 1 ∧ g.pEmit r ≤ 19) :
    g.pSeg r = 20 ∧ g.pEmit r = 19 := by
  have hr : remRank g r = 0 := by
    unfold remSteps at h0; rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
  unfold remRank at hr; omega

private theorem remSteps_lt_of_meta_step {g g' : Ghost} (r : Fin 4)
    (hP : ∀ r' : Fin 4, g'.pSeg r' = g.pSeg r' ∧ g'.pEmit r' = g.pEmit r')
    (hM : ∀ r' : Fin 4, r' ≠ r → g'.mSeg r' = g.mSeg r' ∧ g'.mEmit r' = g.mEmit r')
    (h : (g'.mSeg r = g.mSeg r + 1 ∧ g'.mEmit r = g.mEmit r ∧ g.mSeg r < 34) ∨
         (g'.mSeg r = g.mSeg r ∧ g'.mEmit r = g.mEmit r + 1 ∧ g.mEmit r < 33)) :
    remSteps g' < remSteps g := by
  have hltR : remRank g' r < remRank g r := by
    have hp := hP r; unfold remRank
    rcases h with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ <;> omega
  have heqOther : ∀ r' : Fin 4, r' ≠ r → remRank g' r' = remRank g r' := fun r' hne => by
    have hm := hM r' hne; have hp := hP r'
    simp only [remRank, hm.1, hm.2, hp.1, hp.2]
  unfold remSteps
  rcases fin4_cases r with rfl | rfl | rfl | rfl
  · rw [heqOther 1 (by decide), heqOther 2 (by decide), heqOther 3 (by decide)]; omega
  · rw [heqOther 0 (by decide), heqOther 2 (by decide), heqOther 3 (by decide)]; omega
  · rw [heqOther 0 (by decide), heqOther 1 (by decide), heqOther 3 (by decide)]; omega
  · rw [heqOther 0 (by decide), heqOther 1 (by decide), heqOther 2 (by decide)]; omega

private theorem remSteps_lt_of_push_step {g g' : Ghost} (r : Fin 4)
    (hM : ∀ r' : Fin 4, g'.mSeg r' = g.mSeg r' ∧ g'.mEmit r' = g.mEmit r')
    (hP : ∀ r' : Fin 4, r' ≠ r → g'.pSeg r' = g.pSeg r' ∧ g'.pEmit r' = g.pEmit r')
    (h : (g'.pSeg r = g.pSeg r + 1 ∧ g'.pEmit r = g.pEmit r ∧ g.pSeg r < 20) ∨
         (g'.pSeg r = g.pSeg r ∧ g'.pEmit r = g.pEmit r + 1 ∧ g.pEmit r < 19)) :
    remSteps g' < remSteps g := by
  have hltR : remRank g' r < remRank g r := by
    have hm := hM r; unfold remRank
    rcases h with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ <;> omega
  have heqOther : ∀ r' : Fin 4, r' ≠ r → remRank g' r' = remRank g r' := fun r' hne => by
    have hm := hM r'; have hp := hP r' hne
    simp only [remRank, hm.1, hm.2, hp.1, hp.2]
  unfold remSteps
  rcases fin4_cases r with rfl | rfl | rfl | rfl
  · rw [heqOther 1 (by decide), heqOther 2 (by decide), heqOther 3 (by decide)]; omega
  · rw [heqOther 0 (by decide), heqOther 2 (by decide), heqOther 3 (by decide)]; omega
  · rw [heqOther 0 (by decide), heqOther 1 (by decide), heqOther 3 (by decide)]; omega
  · rw [heqOther 0 (by decide), heqOther 1 (by decide), heqOther 2 (by decide)]; omega

private theorem ghost_meta_eq_of_pc_eq {reach p w init g1 g2 s1 s2}
    (inv1 : RepInv reach p w init g1 s1) (inv2 : RepInv reach p w init g2 s2)
    (r : Fin 4) (hpc : s1.pc (metaCta r) = s2.pc (metaCta r)) :
    g1.mSeg r = g2.mSeg r ∧ g1.mEmit r = g2.mEmit r := by
  rcases inv1.pcMeta r with ⟨a1, p1⟩ | ⟨a1, _, st1, _, p1⟩ | ⟨a1, b1, p1⟩ <;>
    rcases inv2.pcMeta r with ⟨a2, p2⟩ | ⟨a2, _, st2, _, p2⟩ | ⟨a2, b2, p2⟩ <;>
    rw [p1, p2] at hpc <;>
    simp only [Option.some.injEq, Cursor.ready.injEq, Cursor.waiting.injEq, reduceCtorEq] at hpc
  · exact ⟨by omega, hpc⟩
  · have hk : g1.mEmit r + 1 = g2.mEmit r + 1 := congrFun hpc.2.2 []
    exact ⟨by omega, by omega⟩
  · exact ⟨by omega, by omega⟩

private theorem ghost_push_eq_of_pc_eq {reach p w init g1 g2 s1 s2}
    (inv1 : RepInv reach p w init g1 s1) (inv2 : RepInv reach p w init g2 s2)
    (r : Fin 4) (hpc : s1.pc (pushCta r) = s2.pc (pushCta r)) :
    g1.pSeg r = g2.pSeg r ∧ g1.pEmit r = g2.pEmit r := by
  rcases inv1.pcPush r with ⟨a1, p1⟩ | ⟨a1, _, st1, _, p1⟩ | ⟨a1, b1, p1⟩ <;>
    rcases inv2.pcPush r with ⟨a2, p2⟩ | ⟨a2, _, st2, _, p2⟩ | ⟨a2, b2, p2⟩ <;>
    rw [p1, p2] at hpc <;>
    simp only [Option.some.injEq, Cursor.ready.injEq, Cursor.waiting.injEq, reduceCtorEq] at hpc
  · exact ⟨by omega, hpc⟩
  · have hk : g1.pEmit r + 1 = g2.pEmit r + 1 := congrFun hpc.2.2 []
    exact ⟨by omega, by omega⟩
  · exact ⟨by omega, by omega⟩

/-- Drain every pending transfer without changing any agent's PC (`remSteps` preserved). -/
private theorem drainPending {reach p w init} (hfits : p.FitsRelay) :
    ∀ (n : Nat) {g s}, RepInv reach p w init g s → s.pending.length = n →
      ∃ rest s' g', Run (repairedLaunch reach p w) s rest s' ∧ RepInv reach p w init g' s' ∧
        s'.pending = [] ∧ remSteps g' = remSteps g := by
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
      obtain ⟨tag, _, _, hown, htr, _, _⟩ := inv.pendingToTag o ho
      obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag
      have hstep : step (repairedLaunch reach p w) s (.delivery o.start) _ :=
        step.deliver (l := repairedLaunch reach p w) (pre := []) (post := rest) (o := o) (b := b) (old := old)
          (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt)
          (fun prior hpr => no_fencedBefore inv (by rw [hp]; exact List.mem_cons_of_mem _ hpr) ho)
          (htr ▸ hdisj) (hown ▸ htr ▸ tag_complete_accessible p tag)
          (fun k q m hacc other hoth => by
            have hnodup := inv.pendingNodup
            rw [hp, List.map_cons, List.nodup_cons] at hnodup
            have hne : o.start ≠ other.start := fun heq => hnodup.1 (heq ▸ List.mem_map_of_mem hoth)
            exact pending_complete_free hfits inv ho (by rw [hp]; exact List.mem_cons_of_mem _ hoth) hne k q m hacc)
      obtain ⟨g1, inv1⟩ := repInv_step_deliver hfits inv (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt)
      have hlen1 : rest.length = m := by simp [hp] at hlen; exact hlen
      have hpcM : ∀ r : Fin 4, g1.mSeg r = g.mSeg r ∧ g1.mEmit r = g.mEmit r :=
        fun r => ghost_meta_eq_of_pc_eq inv1 inv r rfl
      have hpcP : ∀ r : Fin 4, g1.pSeg r = g.pSeg r ∧ g1.pEmit r = g.pEmit r :=
        fun r => ghost_push_eq_of_pc_eq inv1 inv r rfl
      have hrem1 : remSteps g1 = remSteps g := by
        simp only [remSteps, remRank, (hpcM 0).1, (hpcM 0).2, (hpcM 1).1, (hpcM 1).2,
          (hpcM 2).1, (hpcM 2).2, (hpcM 3).1, (hpcM 3).2,
          (hpcP 0).1, (hpcP 0).2, (hpcP 1).1, (hpcP 1).2,
          (hpcP 2).1, (hpcP 2).2, (hpcP 3).1, (hpcP 3).2]
      obtain ⟨tail, s', g', rtail, inv', hnil', hrem'⟩ := ih inv1 (by simpa using hlen1)
      exact ⟨.delivery o.start :: tail, s', g', .cons hstep rtail, inv', hnil', hrem'.trans hrem1⟩

/-- 15-level DAG phase rank for `metaCta` steps `0..32` (`33` = finished, rank `15`).
Steps 12..19 (C3 `waitMeta`) and 20..21 (C4 relay waits) both sit at rank 5, after all senders
have emitted their metadata puts and push-tail relay signals at rank 4. -/
private def metaPhaseRank : Nat → Nat
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 => 4
  | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 => 5
  | 22 => 6
  | 23 => 7
  | 24 => 8
  | 25 => 9
  | 26 | 27 | 28 => 10
  | 29 => 11
  | 30 => 12
  | 31 => 13
  | 32 => 14
  | _ => 15

/-- 15-level DAG phase rank for `pushCta` steps `0..18` (`19` = finished, rank `15`). -/
private def pushPhaseRank : Nat → Nat
  | 0 => 2
  | 1 => 3
  | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 => 4
  | 12 => 8
  | 13 => 9
  | 14 | 15 | 16 => 10
  | 17 => 11
  | 18 => 12
  | _ => 15

private theorem metaPhaseRank_lt_15 {k : Nat} (hk : k < 33) : metaPhaseRank k < 15 := by
  interval_cases k <;> decide

private theorem pushPhaseRank_lt_15 {k : Nat} (hk : k < 19) : pushPhaseRank k < 15 := by
  interval_cases k <;> decide

private theorem remSteps_after_step_lt {reach p w init g s g' s' a}
    (inv : RepInv reach p w init g s) (inv' : RepInv reach p w init g' s')
    (hstep : step (repairedLaunch reach p w) s (.agent a) s') :
    remSteps g' < remSteps g := by
  have hpcOther : ∀ b ≠ a, s'.pc b = s.pc b := by
    intro b hb; cases hstep <;> simp [Function.update_of_ne hb]
  have hM_other : ∀ r, metaCta r ≠ a → g'.mSeg r = g.mSeg r ∧ g'.mEmit r = g.mEmit r :=
    fun r hne => ghost_meta_eq_of_pc_eq inv' inv r (hpcOther _ hne)
  have hP_other : ∀ r, pushCta r ≠ a → g'.pSeg r = g.pSeg r ∧ g'.pEmit r = g.pEmit r :=
    fun r hne => ghost_push_eq_of_pc_eq inv' inv r (hpcOther _ hne)
  have hstepAdv : (∃ r, a = metaCta r ∧ ((g'.mSeg r = g.mSeg r + 1 ∧ g'.mEmit r = g.mEmit r ∧ g.mSeg r < 34) ∨
                                         (g'.mSeg r = g.mSeg r ∧ g'.mEmit r = g.mEmit r + 1 ∧ g.mEmit r < 33))) ∨
                  (∃ r, a = pushCta r ∧ ((g'.pSeg r = g.pSeg r + 1 ∧ g'.pEmit r = g.pEmit r ∧ g.pSeg r < 20) ∨
                                         (g'.pSeg r = g.pSeg r ∧ g'.pEmit r = g.pEmit r + 1 ∧ g.pEmit r < 19))) := by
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
      | true =>
        simp only [↓reduceIte] at ha; subst ha; left; refine ⟨r, rfl, ?_⟩
        have hm1 := inv.mBounds r; have hm2 := inv'.mBounds r
        cases hstep with
        | segment atPC _ _ _ _ =>
          rcases inv.pcMeta r with ⟨hse, hpc1⟩ | ⟨_, _, _, _, hpc1⟩ | ⟨_, _, hpc1⟩
          · rw [atPC] at hpc1; cases hpc1
            by_cases hlt33 : g.mEmit r < 33
            · have hget : (repMetaPlan p r)[g.mEmit r]? ≠ none := by
                rw [ne_eq, List.getElem?_eq_none_iff]; simp [repMetaPlan, metaPlan]; omega
              obtain ⟨st, hst⟩ := Option.ne_none_iff_exists'.mp hget
              have hpc2 := inv'.pcMeta r
              simp only [Function.update_self, repairedLaunch, d3Launch, planOf, agentRole_metaCta,
                repMetaPlan, hst, Next.cursor] at hpc2
              rcases hpc2 with ⟨_, hp'⟩ | ⟨hse', _, st', _, hp'⟩ | ⟨_, _, hp'⟩
              · simp at hp'
              · simp only [Option.some.injEq, Cursor.waiting.injEq] at hp'
                have hk : g.mEmit r + 1 = g'.mEmit r + 1 := congrFun hp'.2.2 []
                exact Or.inl ⟨by omega, by omega, by omega⟩
              · simp at hp'
            · have h33 : g.mEmit r = 33 := by omega
              have hnone : (planOf true true p (metaCta r) true)[33]? = none := by
                rw [List.getElem?_eq_none_iff]; simp [planOf, metaPlan]
              have hpc2 := inv'.pcMeta r
              simp only [Function.update_self, repairedLaunch, d3Launch, h33, hnone, Next.cursor] at hpc2
              rcases hpc2 with ⟨_, hp'⟩ | ⟨_, _, _, _, hp'⟩ | ⟨h34', h33', _⟩
              · simp at hp'
              · simp at hp'
              · exact Or.inl ⟨by omega, by omega, by omega⟩
          · rw [atPC] at hpc1; cases hpc1
          · rw [atPC] at hpc1; cases hpc1
        | fire atPC _ _ =>
          rcases inv.pcMeta r with ⟨_, hpc1⟩ | ⟨hse, hlt33, st, _, hpc1⟩ | ⟨_, _, hpc1⟩
          · rw [atPC] at hpc1; cases hpc1
          · rw [atPC] at hpc1; simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc1
            obtain ⟨_, _, hkEq⟩ := hpc1
            have hpc2 := inv'.pcMeta r
            simp only [Function.update_self, hkEq] at hpc2
            rcases hpc2 with ⟨hse', hp'⟩ | ⟨_, _, _, _, hp'⟩ | ⟨_, _, hp'⟩
            · simp only [Option.some.injEq, Cursor.ready.injEq] at hp'
              exact Or.inr ⟨by omega, by omega, hlt33⟩
            · simp at hp'
            · simp at hp'
          · rw [atPC] at hpc1; cases hpc1
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha; right; refine ⟨r, rfl, ?_⟩
        have hp1 := inv.pBounds r; have hp2 := inv'.pBounds r
        cases hstep with
        | segment atPC _ _ _ _ =>
          rcases inv.pcPush r with ⟨hse, hpc1⟩ | ⟨_, _, _, _, hpc1⟩ | ⟨_, _, hpc1⟩
          · rw [atPC] at hpc1; cases hpc1
            by_cases hlt19 : g.pEmit r < 19
            · have hget : (repPushPlan p r)[g.pEmit r]? ≠ none := by
                rw [ne_eq, List.getElem?_eq_none_iff]; simp [repPushPlan, pushPlan]; omega
              obtain ⟨st, hst⟩ := Option.ne_none_iff_exists'.mp hget
              have hpc2 := inv'.pcPush r
              simp only [Function.update_self, repairedLaunch, d3Launch, planOf, agentRole_pushCta,
                repPushPlan, hst, Next.cursor] at hpc2
              rcases hpc2 with ⟨_, hp'⟩ | ⟨hse', _, st', _, hp'⟩ | ⟨_, _, hp'⟩
              · simp at hp'
              · simp only [Option.some.injEq, Cursor.waiting.injEq] at hp'
                have hk : g.pEmit r + 1 = g'.pEmit r + 1 := congrFun hp'.2.2 []
                exact Or.inl ⟨by omega, by omega, by omega⟩
              · simp at hp'
            · have h19 : g.pEmit r = 19 := by omega
              have hnone : (planOf true true p (pushCta r) true)[19]? = none := by
                rw [List.getElem?_eq_none_iff]; simp [planOf, pushPlan]
              have hpc2 := inv'.pcPush r
              simp only [Function.update_self, repairedLaunch, d3Launch, h19, hnone, Next.cursor] at hpc2
              rcases hpc2 with ⟨_, hp'⟩ | ⟨_, _, _, _, hp'⟩ | ⟨h20', h19', _⟩
              · simp at hp'
              · simp at hp'
              · exact Or.inl ⟨by omega, by omega, by omega⟩
          · rw [atPC] at hpc1; cases hpc1
          · rw [atPC] at hpc1; cases hpc1
        | fire atPC _ _ =>
          rcases inv.pcPush r with ⟨_, hpc1⟩ | ⟨hse, hlt19, st, _, hpc1⟩ | ⟨_, _, hpc1⟩
          · rw [atPC] at hpc1; cases hpc1
          · rw [atPC] at hpc1; simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc1
            obtain ⟨_, _, hkEq⟩ := hpc1
            have hpc2 := inv'.pcPush r
            simp only [Function.update_self, hkEq] at hpc2
            rcases hpc2 with ⟨hse', hp'⟩ | ⟨_, _, _, _, hp'⟩ | ⟨_, _, hp'⟩
            · simp only [Option.some.injEq, Cursor.ready.injEq] at hp'
              exact Or.inr ⟨by omega, by omega, hlt19⟩
            · simp at hp'
            · simp at hp'
          · rw [atPC] at hpc1; cases hpc1
  rcases hstepAdv with ⟨r, rfl, h⟩ | ⟨r, rfl, h⟩
  · exact remSteps_lt_of_meta_step r
      (fun r' => hP_other r' (by simp [metaCta, pushCta]))
      (fun r' hne => hM_other r' (by intro heq; simp [metaCta] at heq; exact hne (Fin.ext heq))) h
  · exact remSteps_lt_of_push_step r
      (fun r' => hM_other r' (by simp [metaCta, pushCta]))
      (fun r' hne => hP_other r' (by intro heq; simp [pushCta] at heq; exact hne (Fin.ext heq))) h

/-- When `s.pending = []` and not yet complete, some active agent can take a step (either a ready
agent executes its segment, or a minimum-`phaseRank` waiting agent fires its emission). -/
private theorem step_when_no_pending {reach p w init g s sched} (hfits : p.FitsRelay)
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched s)
    (inv : RepInv reach p w init g s) (hnil : s.pending = []) (hnotComp : ¬ Complete s) :
    ∃ a s', step (repairedLaunch reach p w) s (.agent a) s' := by
  by_cases hready : ∃ a pc, s.pc a = some (.ready pc)
  · obtain ⟨a, pc, atPC⟩ := hready
    obtain ⟨s', hst⟩ := ready_agent_can_step run inv atPC
    exact ⟨a, s', hst⟩
  · have hallDeliv : ∀ tag : TxTag, g.tagInit tag = true → g.deliv tag = true := by
      intro tag hti
      cases hd : g.deliv tag
      · exfalso; obtain ⟨o, ho, _⟩ := inv.pendingOfTag tag hti hd; rw [hnil] at ho; cases ho
      · rfl
    have hnotAllDone : (∃ r : Fin 4, g.mEmit r < 33) ∨ (∃ r : Fin 4, g.pEmit r < 19) := by
      by_contra h; push_neg at h; obtain ⟨hM, hP⟩ := h
      apply hnotComp
      refine ⟨fun a => ?_, fun o ho => by rw [hnil] at ho; cases ho⟩
      cases hr : agentRole a with
      | none => exact inv.pcNone a hr
      | some pair =>
        rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        cases isMeta with
        | true =>
          simp only [↓reduceIte] at ha; subst ha
          rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, hlt, _, _, _⟩ | ⟨_, _, hpc⟩
          · exact False.elim (hready ⟨metaCta r, g.mEmit r, hpc⟩)
          · have := hM r; omega
          · exact hpc
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, hlt, _, _, _⟩ | ⟨_, _, hpc⟩
          · exact False.elim (hready ⟨pushCta r, g.pEmit r, hpc⟩)
          · have := hP r; omega
          · exact hpc
    let rkOf : Fin 8 → Nat := fun i =>
      if h : i.val < 4 then metaPhaseRank (g.mEmit ⟨i.val, h⟩)
      else pushPhaseRank (g.pEmit ⟨i.val - 4, by omega⟩)
    have hexLt : ∃ i : Fin 8, rkOf i < 15 := by
      rcases hnotAllDone with ⟨r, hr⟩ | ⟨r, hr⟩
      · exact ⟨⟨r.val, by omega⟩, by simp only [rkOf, r.isLt, ↓reduceDIte]; exact metaPhaseRank_lt_15 hr⟩
      · exact ⟨⟨r.val + 4, by omega⟩, by
          simp only [rkOf, show ¬ r.val + 4 < 4 by omega, ↓reduceDIte]
          have hEq : (⟨r.val + 4 - 4, by have := r.isLt; omega⟩ : Fin 4) = r := Fin.ext (Nat.add_sub_cancel r.val 4)
          rw [hEq]; exact pushPhaseRank_lt_15 hr⟩
    have hminEx : ∃ i : Fin 8, rkOf i < 15 ∧ ∀ j : Fin 8, rkOf i ≤ rkOf j := by
      have haux : ∀ (l : List (Fin 8)), l ≠ [] → ∃ i ∈ l, ∀ j ∈ l, rkOf i ≤ rkOf j := by
        intro l; induction l with
        | nil => intro h; exact absurd rfl h
        | cons x xs ih =>
          intro _
          cases xs with
          | nil => exact ⟨x, by simp, fun j hj => by simp at hj; subst hj; exact Nat.le_refl _⟩
          | cons y ys =>
            obtain ⟨m, hm, hle⟩ := ih (by simp)
            by_cases hxy : rkOf x ≤ rkOf m
            · exact ⟨x, List.mem_cons_self .., fun j hj => by
                rcases List.mem_cons.mp hj with rfl | hj'; exact Nat.le_refl _; exact Nat.le_trans hxy (hle j hj')⟩
            · exact ⟨m, List.mem_cons_of_mem _ hm, fun j hj => by
                rcases List.mem_cons.mp hj with rfl | hj'; omega; exact hle j hj'⟩
      obtain ⟨i, _, hle⟩ := haux (List.finRange 8) (by decide)
      obtain ⟨j0, hj0⟩ := hexLt
      exact ⟨i, Nat.lt_of_le_of_lt (hle j0 (List.mem_finRange j0)) hj0, fun j => hle j (List.mem_finRange j)⟩
    obtain ⟨imin, hminLt, hminLe⟩ := hminEx
    have hminM : ∀ r : Fin 4, rkOf imin ≤ metaPhaseRank (g.mEmit r) := fun r => by
      have := hminLe ⟨r.val, by omega⟩; simpa [rkOf, r.isLt] using this
    have hminP : ∀ r : Fin 4, rkOf imin ≤ pushPhaseRank (g.pEmit r) := fun r => by
      have := hminLe ⟨r.val + 4, by omega⟩
      have hEq : (⟨r.val + 4 - 4, by have := r.isLt; omega⟩ : Fin 4) = r := Fin.ext (Nat.add_sub_cancel r.val 4)
      simpa [rkOf, show ¬ r.val + 4 < 4 by omega, hEq] using this
    have hnoPF : ∀ x : Emission, ¬ PendingFence s.toMachine x := by
      intro x hpf
      rcases hpf with ⟨old, ho, _⟩ | ⟨_, old, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
    by_cases him : imin.val < 4
    · let r : Fin 4 := ⟨imin.val, him⟩
      have hrkEq : rkOf imin = metaPhaseRank (g.mEmit r) := by simp [rkOf, him, r]
      have hlt33 : g.mEmit r < 33 := by
        have := (inv.mBounds r).2.2
        by_contra h; have h33 : g.mEmit r = 33 := by omega
        rw [hrkEq, h33] at hminLt; simp [metaPhaseRank] at hminLt
      rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, st, hst, atPC⟩ | ⟨_, h33, _⟩
      · exact False.elim (hready ⟨metaCta r, g.mEmit r, hpc⟩)
      · rcases waiting_agent_step_or_blocked hfits run inv atPC with ⟨s', hstep⟩ | ⟨_, hblk⟩
        · exact ⟨metaCta r, s', hstep⟩
        · exfalso
          obtain ⟨pre, x, post, mid, vs, heq, hfg, _, _, hwhy⟩ := hblk
          have hpreNil : pre = [] ∧ x = st.emit := by
            cases pre with
            | nil => simp at heq; exact ⟨rfl, heq.1.symm⟩
            | cons _ rest => cases rest <;> simp at heq
          obtain ⟨rfl, rfl⟩ := hpreNil
          cases hfg
          rcases hwhy with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hdis⟩
          · exact hnoPF st.emit hpf
          · interval_cases hk : g.mEmit r <;>
              (simp only [repMetaPlan, metaPlan, mkStep, waitMode, ↓reduceIte,
                List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
                Option.some.injEq] at hst; subst hst; simp at hev)
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount peBar = some g.peBarCount := by
                change some (Counter.value _ _ peBar) = _; rw [inv.cntPeBar]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.peBarCount]
              have hge1 : ∀ r' : Fin 4, 0 < g.mEmit r' := fun r' => by
                have hle := hminM r'; rw [hrkEq] at hle
                by_contra h0; have : g.mEmit r' = 0 := by omega
                rw [this] at hle; simp [metaPhaseRank] at hle
              have h0 := hge1 0; have h1 := hge1 1; have h2 := hge1 2; have h3 := hge1 3
              simp [h0, h1, h2, h3]; omega
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (gridBar r) = some (g.gridBarCount r) := by
                change some (Counter.value _ _ (gridBar r)) = _; rw [inv.cntGridBar r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.gridBarCount]
              have hp0 : 0 < g.pEmit r := by
                have hle := hminP r; rw [hrkEq] at hle
                by_contra h0; have : g.pEmit r = 0 := by omega
                rw [this] at hle; simp [metaPhaseRank, pushPhaseRank] at hle
              split_ifs <;> omega
            · -- k = 12..19: C3 waitMeta
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 0 := by
                have hle := hminM 0; rw [hrkEq] at hle; have := (inv.mBounds 0).2.2
                by_contra hlt12; have hlt' : g.mEmit 0 < 12 := by omega
                interval_cases hm0 : g.mEmit 0 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.split 0 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 0 := by
                have hle := hminM 0; rw [hrkEq] at hle; have := (inv.mBounds 0).2.2
                by_contra hlt12; have hlt' : g.mEmit 0 < 12 := by omega
                interval_cases hm0 : g.mEmit 0 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.offset 0 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 1 := by
                have hle := hminM 1; rw [hrkEq] at hle; have := (inv.mBounds 1).2.2
                by_contra hlt12; have hlt' : g.mEmit 1 < 12 := by omega
                interval_cases hm0 : g.mEmit 1 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.split 1 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 1 := by
                have hle := hminM 1; rw [hrkEq] at hle; have := (inv.mBounds 1).2.2
                by_contra hlt12; have hlt' : g.mEmit 1 < 12 := by omega
                interval_cases hm0 : g.mEmit 1 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.offset 1 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 2 := by
                have hle := hminM 2; rw [hrkEq] at hle; have := (inv.mBounds 2).2.2
                by_contra hlt12; have hlt' : g.mEmit 2 < 12 := by omega
                interval_cases hm0 : g.mEmit 2 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.split 2 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 2 := by
                have hle := hminM 2; rw [hrkEq] at hle; have := (inv.mBounds 2).2.2
                by_contra hlt12; have hlt' : g.mEmit 2 < 12 := by omega
                interval_cases hm0 : g.mEmit 2 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.offset 2 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 3 := by
                have hle := hminM 3; rw [hrkEq] at hle; have := (inv.mBounds 3).2.2
                by_contra hlt12; have hlt' : g.mEmit 3 < 12 := by omega
                interval_cases hm0 : g.mEmit 3 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.split 3 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memMetaSig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : 12 ≤ g.mEmit 3 := by
                have hle := hminM 3; rw [hrkEq] at hle; have := (inv.mBounds 3).2.2
                by_contra hlt12; have hlt' : g.mEmit 3 < 12 := by omega
                interval_cases hm0 : g.mEmit 3 <;> simp [metaPhaseRank] at hle
              have hdel : g.deliv (.offset 3 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep]; omega)
              simp [hdel]
            · -- k = 20: C4 relay wait on own rank `r`, `sn = 0`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memRelaySig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : ∀ s0 : Fin 4, 12 ≤ g.pEmit s0 := fun s0 => by
                have hle := hminP s0; rw [hrkEq] at hle; have := (inv.pBounds s0).2.2
                by_contra hlt12; have hlt' : g.pEmit s0 < 12 := by omega
                interval_cases hp0 : g.pEmit s0 <;> simp [metaPhaseRank, pushPhaseRank] at hle
              have hem : g.relaySigEmitted r 0 = true := by
                unfold Ghost.relaySigEmitted; simp only [decide_eq_true_eq]
                have := hge12 (Ghost.relaySigSrc r 0)
                have hst' : Ghost.relaySigStep r ≤ 11 := by
                  unfold Ghost.relaySigStep; split_ifs <;> omega
                omega
              simp [hem]
            · -- k = 21: C4 relay wait on own rank `r`, `sn = 1`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, inv.memRelaySig, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread; apply hdis; simp only [Cmp.holds]
              have hge12 : ∀ s0 : Fin 4, 12 ≤ g.pEmit s0 := fun s0 => by
                have hle := hminP s0; rw [hrkEq] at hle; have := (inv.pBounds s0).2.2
                by_contra hlt12; have hlt' : g.pEmit s0 < 12 := by omega
                interval_cases hp0 : g.pEmit s0 <;> simp [metaPhaseRank, pushPhaseRank] at hle
              have hem : g.relaySigEmitted r 1 = true := by
                unfold Ghost.relaySigEmitted; simp only [decide_eq_true_eq]
                have := hge12 (Ghost.relaySigSrc r 1)
                have hst' : Ghost.relaySigStep r ≤ 11 := by
                  unfold Ghost.relaySigStep; split_ifs <;> omega
                omega
              simp [hem]
            · -- k = 23: L272 `intraBar` wait `.ge 2`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (intraBar (nodeOf r)) = some (g.intraBarCount (nodeOf r)) := by
                change some (Counter.value _ _ (intraBar (nodeOf r))) = _; rw [inv.cntIntraBar (nodeOf r)]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.intraBarCount]
              have hge23 : ∀ r' : Fin 4, 22 < g.mEmit r' := fun r' => by
                have hle := hminM r'; rw [hrkEq] at hle
                have := (inv.mBounds r').2.2
                by_contra hlt23
                have hlt' : g.mEmit r' < 23 := by omega
                interval_cases hm0 : g.mEmit r' <;> simp [metaPhaseRank] at hle
              have h0 := hge23 (rankOf (nodeOf r) 0); have h1 := hge23 (rankOf (nodeOf r) 1)
              simp [h0, h1]
            · -- k = 25: L273 `gridBar` round 2 wait `.ge 4`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (gridBar r) = some (g.gridBarCount r) := by
                change some (Counter.value _ _ (gridBar r)) = _; rw [inv.cntGridBar r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.gridBarCount]
              have hp13 : 12 < g.pEmit r := by
                have hle := hminP r; rw [hrkEq] at hle
                have := (inv.pBounds r).2.2
                by_contra hlt13
                have hlt' : g.pEmit r < 13 := by omega
                interval_cases hp0 : g.pEmit r <;> simp [metaPhaseRank, pushPhaseRank] at hle
              split_ifs <;> omega
            · -- k = 28: C7 `quietClose`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (.delivered (metaCta r)) = some (g.metaDelivCount r) := by
                change some (Counter.value _ _ (.delivered (metaCta r))) = _; rw [inv.cntMetaDeliv r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.metaDelivCount]
              have hd0 : g.deliv (.get 0 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, hk])
              have hd1 : g.deliv (.get 2 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, hk])
              simp [hd0, hd1]
            · -- k = 30: L308 `gridBar` round 3 wait `.ge 6`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (gridBar r) = some (g.gridBarCount r) := by
                change some (Counter.value _ _ (gridBar r)) = _; rw [inv.cntGridBar r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.gridBarCount]
              have hp18 : 17 < g.pEmit r := by
                have hle := hminP r; rw [hrkEq] at hle
                have := (inv.pBounds r).2.2
                by_contra hlt18
                have hlt' : g.pEmit r < 18 := by omega
                interval_cases hp0 : g.pEmit r <;> simp [metaPhaseRank, pushPhaseRank] at hle
              split_ifs <;> omega
            · -- k = 32: L310 `peBar` round 2 wait `.ge 8`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount peBar = some g.peBarCount := by
                change some (Counter.value _ _ peBar) = _; rw [inv.cntPeBar]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.peBarCount]
              have hge32 : ∀ r' : Fin 4, 31 < g.mEmit r' := fun r' => by
                have hle := hminM r'; rw [hrkEq] at hle
                have := (inv.mBounds r').2.2
                by_contra hlt32
                have hlt' : g.mEmit r' < 32 := by omega
                interval_cases hm0 : g.mEmit r' <;> simp [metaPhaseRank] at hle
              have h0 := hge32 0; have h1 := hge32 1; have h2 := hge32 2; have h3 := hge32 3
              simp [h0, h1, h2, h3, show 0 < g.mEmit 0 by omega, show 0 < g.mEmit 1 by omega,
                show 0 < g.mEmit 2 by omega, show 0 < g.mEmit 3 by omega]
      · omega
    · let r : Fin 4 := ⟨imin.val - 4, by omega⟩
      have hrkEq : rkOf imin = pushPhaseRank (g.pEmit r) := by simp [rkOf, him, r]
      have hlt19 : g.pEmit r < 19 := by
        have := (inv.pBounds r).2.2
        by_contra h; have h19 : g.pEmit r = 19 := by omega
        rw [hrkEq, h19] at hminLt; simp [pushPhaseRank] at hminLt
      rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, st, hst, atPC⟩ | ⟨_, h19, _⟩
      · exact False.elim (hready ⟨pushCta r, g.pEmit r, hpc⟩)
      · rcases waiting_agent_step_or_blocked hfits run inv atPC with ⟨s', hstep⟩ | ⟨_, hblk⟩
        · exact ⟨pushCta r, s', hstep⟩
        · exfalso
          obtain ⟨pre, x, post, mid, vs, heq, hfg, _, _, hwhy⟩ := hblk
          have hpreNil : pre = [] ∧ x = st.emit := by
            cases pre with
            | nil => simp at heq; exact ⟨rfl, heq.1.symm⟩
            | cons _ rest => cases rest <;> simp at heq
          obtain ⟨rfl, rfl⟩ := hpreNil
          cases hfg
          rcases hwhy with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hdis⟩
          · exact hnoPF st.emit hpf
          · interval_cases hk : g.pEmit r <;>
              (simp only [repPushPlan, pushPlan, mkStep, waitMode, ↓reduceIte,
                List.cons_append, List.nil_append, List.getElem?_cons_zero, List.getElem?_cons_succ,
                Option.some.injEq] at hst; subst hst; simp at hev)
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (gridBar r) = some (g.gridBarCount r) := by
                change some (Counter.value _ _ (gridBar r)) = _; rw [inv.cntGridBar r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.gridBarCount]
              have hm3 : 2 < g.mEmit r := by
                have hle := hminM r; rw [hrkEq] at hle
                have := (inv.mBounds r).2.2
                by_contra hlt3
                have hlt' : g.mEmit r < 3 := by omega
                interval_cases hm0 : g.mEmit r <;> simp [metaPhaseRank, pushPhaseRank] at hle
              split_ifs <;> omega
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (.delivered (pushCta r)) = some (g.pushDelivCount r) := by
                change some (Counter.value _ _ (.delivered (pushCta r))) = _; rw [inv.cntPushDeliv r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.pushDelivCount]
              have hd0 : g.deliv (.data r 0) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd1 : g.deliv (.data r 1) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              simp [rankOf, hd0, hd1]; omega
            · obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (.delivered (pushCta r)) = some (g.pushDelivCount r) := by
                change some (Counter.value _ _ (.delivered (pushCta r))) = _; rw [inv.cntPushDeliv r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.pushDelivCount]
              have hd0 : g.deliv (.data r 0) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd1 : g.deliv (.data r 1) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd2 : g.deliv (.data r 2) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd3 : g.deliv (.data r 3) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              simp [rankOf, hd0, hd1, hd2, hd3]; omega
            · -- k = 13: L273 `gridBar` round 2 wait `.ge 4`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (gridBar r) = some (g.gridBarCount r) := by
                change some (Counter.value _ _ (gridBar r)) = _; rw [inv.cntGridBar r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.gridBarCount]
              have hm25 : 24 < g.mEmit r := by
                have hle := hminM r; rw [hrkEq] at hle
                have := (inv.mBounds r).2.2
                by_contra hlt25
                have hlt' : g.mEmit r < 25 := by omega
                interval_cases hm0 : g.mEmit r <;> simp [metaPhaseRank, pushPhaseRank] at hle
              split_ifs <;> omega
            · -- k = 16: C7 `qClose`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (.delivered (pushCta r)) = some (g.pushDelivCount r) := by
                change some (Counter.value _ _ (.delivered (pushCta r))) = _; rw [inv.cntPushDeliv r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.pushDelivCount]
              have hd0 : g.deliv (.data r 0) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd1 : g.deliv (.data r 1) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd2 : g.deliv (.data r 2) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hd3 : g.deliv (.data r 3) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hk]; decide)
              have hg0 : g.deliv (.get 1 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, hk])
              have hg1 : g.deliv (.get 3 r) = true := hallDeliv _ (by
                unfold Ghost.tagInit; simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, localRankOf, nodeOf, hk])
              simp [rankOf, hd0, hd1, hd2, hd3, hg0, hg1]
            · -- k = 18: L308 `gridBar` round 3 wait `.ge 6`
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hcnt : s.toMachine.count? (repairedLaunch reach p w).initialCount (gridBar r) = some (g.gridBarCount r) := by
                change some (Counter.value _ _ (gridBar r)) = _; rw [inv.cntGridBar r]
              rw [hcnt] at hread; cases hread
              apply hdis; simp only [Cmp.holds, Ghost.gridBarCount]
              have hm30 : 29 < g.mEmit r := by
                have hle := hminM r; rw [hrkEq] at hle
                have := (inv.mBounds r).2.2
                by_contra hlt30
                have hlt' : g.mEmit r < 30 := by omega
                interval_cases hm0 : g.mEmit r <;> simp [metaPhaseRank, pushPhaseRank] at hle
              split_ifs <;> omega
      · omega

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Signed `CanCompleteFromEveryPrefix`: every reachable prefix of `repairedLaunch reach` admits a
finite continuation to `Complete` (deadlock freedom), for any `reach : ShmemReach` (`.ownRank` or
`.global`). -/
theorem repaired_can_complete_from_every_prefix (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (repairedLaunch reach p w) init := by
  have hstrong : ∀ (m : Nat) {sched : Schedule} {f : Config Nat} {g : Ghost},
      Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched f →
      RepInv reach p w init g f → remSteps g ≤ m →
      ∃ rest final, Run (repairedLaunch reach p w) f rest final ∧ Complete final := by
    intro m
    induction m with
    | zero =>
      intro sched f g run inv hrem
      obtain ⟨rest, s', g', rdrain, inv', hnil', hrem'⟩ := drainPending hfits f.pending.length inv rfl
      refine ⟨rest, s', rdrain, fun a => ?_, fun o ho => by rw [hnil'] at ho; cases ho⟩
      have hrem0 : remSteps g' = 0 := by omega
      cases hr : agentRole a with
      | none => exact inv'.pcNone a hr
      | some pair =>
        rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        cases isMeta with
        | true =>
          simp only [↓reduceIte] at ha; subst ha
          have h34 := remSteps_zero_meta hrem0 r (inv'.mBounds r)
          rcases inv'.pcMeta r with ⟨h1, _⟩ | ⟨_, h2, _, _, _⟩ | ⟨_, _, hpc⟩
          · omega
          · omega
          · exact hpc
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          have h20 := remSteps_zero_push hrem0 r (inv'.pBounds r)
          rcases inv'.pcPush r with ⟨h1, _⟩ | ⟨_, h2, _, _, _⟩ | ⟨_, _, hpc⟩
          · omega
          · omega
          · exact hpc
    | succ m ih =>
      intro sched f g run inv hrem
      obtain ⟨rest1, s1, g1, rdrain, inv1, hnil1, hrem1⟩ := drainPending hfits f.pending.length inv rfl
      by_cases hcomp : Complete s1
      · exact ⟨rest1, s1, rdrain, hcomp⟩
      · have run1 := run_append run rdrain
        obtain ⟨a, s2, hstep⟩ := step_when_no_pending hfits run1 inv1 hnil1 hcomp
        have run2 : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) (sched ++ rest1 ++ [.agent a]) s2 :=
          run_append run1 (.cons hstep (.nil _))
        obtain ⟨g2, inv2⟩ := repInv_run reach p w hfits hinit run2
        have hlt := remSteps_after_step_lt inv1 inv2 hstep
        obtain ⟨rest2, final, rtail, hfinal⟩ := ih run2 inv2 (by omega)
        exact ⟨rest1 ++ .agent a :: rest2, final, run_append rdrain (.cons hstep rtail), hfinal⟩
  intro sched f run
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  exact hstrong (remSteps g) run inv (Nat.le_refl _)

/-- Existential completion (`Completes`) for `repairedLaunch reach`. -/
theorem repaired_completes (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) :
    Completes (repairedLaunch reach p w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    repaired_can_complete_from_every_prefix reach p w hfits hinit [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, repaired_drf reach p w hfits hinit sched final run⟩

/-! ## 10. Full postcondition (`Postcondition`, signed S7 `AllToAllV`) and `ImplementsAll` -/

/-- Every completed run of `repairedLaunch reach` satisfies `Postcondition p init final`:
P8 `CountsAgree` and `OffsetsAgree`, exact physical `MemCell` delivery for every element,
signed S7 `AllToAllV p.compactLayout`, and exterior memory framing. -/
theorem repaired_post (reach : ShmemReach) (p : Params) (w : CellWrites) (hfits : p.FitsRelay)
    {init : DistState} (hinit : ValidInit p init) {sched : Schedule} {final : Config Nat}
    (run : Run (repairedLaunch reach p w) ((repairedLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition p init final := by
  obtain ⟨g, inv⟩ := repInv_run reach p w hfits hinit run
  have hM33 : ∀ r : Fin 4, g.mEmit r = 33 := fun r => by
    rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨_, h33, _⟩
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · exact h33
  have hP19 : ∀ r : Fin 4, g.pEmit r = 19 := fun r => by
    rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, _, _, hpc⟩ | ⟨_, h19, _⟩
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · exact h19
  have hAllDeliv : ∀ tag : TxTag, g.deliv tag = true := fun tag => by
    have hti : g.tagInit tag = true := by
      unfold Ghost.tagInit; simp only [decide_eq_true_eq]
      cases tag with
      | split s d => simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hM33]; omega
      | offset s d => simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hM33]; omega
      | data s d =>
        simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hP19]
        fin_cases d <;> decide
      | get s d =>
        simp [TxTag.isMeta, TxTag.rank, TxTag.initStep, hM33, hP19]
        fin_cases s <;> decide
    have hne : g.deliv tag ≠ false := fun hd => by
      obtain ⟨o, ho, _, htr, _⟩ := inv.pendingOfTag tag hti hd
      have hnone := hcomp.2 o ho
      obtain ⟨b, hb, _, _⟩ := tag_completion_counter inv tag
      rw [htr, hb] at hnone; simp at hnone
    exact Bool.eq_true_of_not_eq_false hne
  obtain ⟨hcnt, hoff⟩ := repaired_p8_complete reach p w hfits hinit run hcomp
  have hphys : ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k) :=
    fun s d k hk => inv.memOutputData s d k hk (hAllDeliv (.get s d))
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
  exact ⟨hcnt, hoff, hphys, ha2a, inv.memFrame⟩

/-- Signed `ImplementsAll` against `Postcondition p init` (including signed S7
`AllToAllV p.compactLayout`, P8 `CountsAgree` & `OffsetsAgree`, exact physical cell equality, and
exterior memory framing), for any `reach : ShmemReach` (`.ownRank` or `.global`). -/
theorem repaired_implements_all (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (repairedLaunch reach p w) init (Postcondition p init) :=
  ⟨repaired_safe reach p w hfits hinit, fun _ _ run hcomp => repaired_post reach p w hfits hinit run hcomp⟩

#axiomsClean d3Launch_sound
#axiomsClean repaired_sound
#axiomsClean repaired_p8_after_meta_wait
#axiomsClean repaired_p8_after_compute_out_meta
#axiomsClean repaired_p8_complete
#axiomsClean repaired_drf
#axiomsClean repaired_no_fault
#axiomsClean repaired_safe
#axiomsClean repaired_can_complete_from_every_prefix
#axiomsClean repaired_completes
#axiomsClean repaired_post
#axiomsClean repaired_implements_all

#print_trust_assumptions d3Launch_sound
#print_trust_assumptions repaired_sound
#print_trust_assumptions repaired_p8_after_meta_wait
#print_trust_assumptions repaired_p8_after_compute_out_meta
#print_trust_assumptions repaired_p8_complete
#print_trust_assumptions repaired_drf
#print_trust_assumptions repaired_no_fault
#print_trust_assumptions repaired_safe
#print_trust_assumptions repaired_can_complete_from_every_prefix
#print_trust_assumptions repaired_completes
#print_trust_assumptions repaired_post
#print_trust_assumptions repaired_implements_all

end VeriTile.Bench.MoeAllToAllInterNode.RepairedModel
