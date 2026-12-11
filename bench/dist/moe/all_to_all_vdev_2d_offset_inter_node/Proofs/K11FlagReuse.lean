import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Staging.Dist.TritonDistProgram
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Kernels

/-! Formal verification of the K11 flag-reuse invariant across consecutive launches in MoE D3
(`all_to_all_vdev_2d_offset_inter_node.py`, issue `#185`, owner decision `bq` q3 (a) 2026-12-04).

### Protocol under verification (D3 L131–133, L139–142, L272, L310; CO L154–168)

In D3, CTA 0 (`pid == 0`) on every rank `r < W = nnodes * local_world_size` reuses the same
persistent `i64` `signal_pad` words across consecutive launches (`k = 0, 1, ..., K - 1`):
- `exchange_meta_signal = signal_pad` (offset `0`)
- `per_node_data_signal = signal_pad + 1` (offsets `1 .. nnodes`)
- `intra_barrier_signal = signal_pad + 1 + nnodes` (K11 flags, offsets `1 + nnodes .. 1 + nnodes + L - 1`)

Each launch `k` executes on CTA 0 of every rank `r`:
1. **L139 (`zeroFlagsSeg`)**: CTA 0 plain-zeros `signal_pad[0 .. 1 + nnodes + L)` on rank `r`
   (covering all `L` K11 flag words `flagCell g r lp` as well as `exchange_meta_signal` and
   `per_node_data_signal`).
2. **L142 (`openArrive` / `openWait`)**: CTA 0 enters the all-PE barrier
   `libshmem_device.barrier_all_block()` (round `2 * k + 1` on `.rendezvous 0`), ordering every
   rank's L139 `signal_pad` zeroing before any rank reaches launch `k`'s K11 at L272.
3. **Pre-K11 publication (`writePayloadSeg`)**: CTA 0 writes launch `k`'s sentinel payload into
   the reused `payloadCell r`.
4. **L272 (`barrier_all_intra_node_atomic_cas_block`, CO L154–168)**:
   - Remote CAS (`sendCas`, CO L162): for each same-node peer `t < L`, `CAS_sys_release(0 → 1)`
     on `flagCell g (peerOf r t) (localRankOf r)`.
   - Local CAS (`recvCas`, CO L166): for each same-node peer `t < L`, `CAS_sys_acquire(1 → 0)`
     on `flagCell g r t`.
5. **Post-K11 intra-node observation (`readPeersSeg`)**: CTA 0 reads every same-node peer's
   `payloadCell` (and `per_node_data_signal` at `padSignalCell`, modeling L291) into `obsCell g r t k`.
6. **L310 (`closeArrive` / `closeWait`)**: CTA 0 enters the closing all-PE barrier
   `libshmem_device.barrier_all_block()` (round `2 * k + 2` on `.rendezvous 0`), ordering launch
   `k`'s accesses before launch `k + 1`'s opening L139 zeroing.

### Scope honesty & inter-launch premises

- **Reach (`reach = .global`)**: Ordering rank `d`'s L139 plain zeroing of `flagCell g d s`
  (`.global d`) before remote same-node peer `s`'s (`s ≠ d`) L272 K11 CAS on `flagCell g d s`
  via the L142 PE barrier (`RoundEdge`) requires `reach = .global` under `Mode.Pairs` (matching
  D2's NVLink-only intra-node reading for `.global`). This is a premise of every DRF-based result
  here, not a fact about D3: D3 is a mixed-fabric kernel, and under the signed D2 reading a
  cross-node system is not `.global`. The results that rest on race-freedom (DRF, `Safe`,
  `Completes`, the K11 `HB` result, `ImplementsAll`, the inductive step) hold only under
  `reach = .global` and are not a result for cross-node D3 (owner decision 2026-12-10, item 9.8).
  With `reach := .ownRank`, `roundEdge_of_bar` fails and those results lose their proofs; progress
  (`_canCompleteFromEveryPrefix`) and the flag values (`_flags_zero_at_k11_entry`) do not depend
  on the premise (reviewer mutation, not a committed theorem).
- **Inter-launch ordering premise**: Same-rank launch-to-launch stream order (launch `k`'s L310
  closing barrier before launch `k + 1`'s L139 opening zero on rank `r`) is encoded as program
  order of CTA 0 (`ctaAgent r = .cta ⟨r, [0]⟩`). Non-zero CTAs do not access `intra_barrier_signal`
  and synchronize with CTA 0 at the cooperative A9 grid barriers (L178, L273, L308).
- **Hand-written model, CTA 0 only.** `rankProgram` / `d3ReuseLaunch` are hand-written; no compiled
  D3 root exists (the front end refuses the full D3 entry, first at L155; #1476). What the
  projection leaves out:
  1. *K11 lanes collapsed into CTA 0.* The source runs K11 on lanes `t < L`, each lane doing its
     own send and receive in parallel, between an A14 region entry and the CO L168 CTA phase
     barrier. The model runs all sends, then all receives, in program order on one CTA agent, so it
     has fewer interleavings than the source. Why this is sound here (argument, not a theorem): the
     lanes touch only flag words and only with `.atomic .sys` CAS groups, so there is no plain
     conflict among them; every CTA event before K11 happens-before every lane event (A14 entry)
     and every lane event happens-before every CTA event after K11 (CO L168 phase), which program
     order gives; a send never blocks because its flag is 0 (proved), so the order of the receives
     does not affect progress.
  2. *Omitted:* the non-zero CTAs (pushing and pulling) and the grid barriers L178, L273, L308;
     every SHMEM transfer; the C3/C4 signal writers and waits; the host. Stream order between
     launches is taken as CTA 0's program order; real same-stream kernel completion orders all
     CTAs of launch `k` before launch `k + 1`, so this is a stand-in.
  3. *Stand-ins:* the payload and the `obs` cells are not source objects. `padSignalCell`
     (`signal_pad[1]`) represents the L291 poll; the real poll reads word `1 + src_node` of the
     relay, only for `src_node ≠ node_id`, so it never runs when `nnodes = 1`.
- **L139 coverage is for the K11 flag words only.** The L139 zeroing is proved ordered against
  every K11 CAS of the same launch (L142) and of the previous launch (L310), and against the
  stand-in read. Its ordering against the C3/C4 signal writers and waits on words `0 .. nnodes`
  is not covered: those words are written here only by the zeroing and read only by the stand-in
  poll. That proof moves into the P5 redo (owner decision 2026-12-10, item 9.8, Q2 (c)).
- `#print_trust_assumptions` reports `none`: zero `CountingEdge`s and zero trust axioms. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open private bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## 1. Multi-node D3 geometry and `signal_pad` address layout -/

/-- Multi-node geometry for D3 (`nnodes` nodes, `localWorldSize` ranks per node). -/
structure D3Geom where
  nnodes : Nat
  localWorldSize : Nat
  nnodes_pos : 0 < nnodes
  localWorldSize_pos : 0 < localWorldSize

abbrev D3Geom.W (g : D3Geom) : Nat := g.nnodes * g.localWorldSize

theorem D3Geom.W_pos (g : D3Geom) : 0 < g.W :=
  Nat.mul_pos g.nnodes_pos g.localWorldSize_pos

/-- Node index `rank // local_world_size` (D3 L116). -/
def D3Geom.nodeOf (g : D3Geom) (r : Fin g.W) : Fin g.nnodes :=
  ⟨r.val / g.localWorldSize, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact r.isLt)⟩

/-- Intra-node local rank `rank % local_world_size` (D3 L117). -/
def D3Geom.localRankOf (g : D3Geom) (r : Fin g.W) : Fin g.localWorldSize :=
  ⟨r.val % g.localWorldSize, Nat.mod_lt r.val g.localWorldSize_pos⟩

/-- Global rank of local peer `t` on the same node as `r`: `node_id * local_world_size + t`. -/
def D3Geom.peerOf (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) : Fin g.W :=
  ⟨(g.nodeOf r).val * g.localWorldSize + t.val, by
    have hn : (g.nodeOf r).val + 1 ≤ g.nnodes := (g.nodeOf r).isLt
    have h1 : (g.nodeOf r).val * g.localWorldSize + g.localWorldSize ≤ g.nnodes * g.localWorldSize := by
      have := Nat.mul_le_mul_right g.localWorldSize hn
      rwa [Nat.add_mul, Nat.one_mul] at this
    dsimp only [D3Geom.W]
    omega⟩

/-- Two ranks reside on the same node. -/
def D3Geom.SameNode (g : D3Geom) (r₁ r₂ : Fin g.W) : Prop :=
  g.nodeOf r₁ = g.nodeOf r₂

theorem D3Geom.nodeOf_peerOf (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) :
    g.nodeOf (g.peerOf r t) = g.nodeOf r := by
  apply Fin.ext
  dsimp only [nodeOf, peerOf]
  rw [Nat.mul_comm (r.val / g.localWorldSize) g.localWorldSize,
      Nat.mul_add_div g.localWorldSize_pos, Nat.div_eq_of_lt t.isLt, Nat.add_zero]

theorem D3Geom.localRankOf_peerOf (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) :
    g.localRankOf (g.peerOf r t) = t := by
  apply Fin.ext
  dsimp only [localRankOf, peerOf]
  rw [Nat.mul_comm _ g.localWorldSize, Nat.mul_add_mod, Nat.mod_eq_of_lt t.isLt]

theorem D3Geom.peerOf_localRankOf (g : D3Geom) (r : Fin g.W) :
    g.peerOf r (g.localRankOf r) = r := by
  apply Fin.ext
  dsimp only [peerOf, nodeOf, localRankOf]
  have h := Nat.div_add_mod r.val g.localWorldSize
  rw [Nat.mul_comm] at h
  exact h

theorem D3Geom.peerOf_sameNode (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) :
    g.SameNode r (g.peerOf r t) :=
  (g.nodeOf_peerOf r t).symm

theorem D3Geom.peerOf_localRankOf_of_sameNode (g : D3Geom) {r₁ r₂ : Fin g.W}
    (hs : g.SameNode r₁ r₂) : g.peerOf r₁ (g.localRankOf r₂) = r₂ := by
  apply Fin.ext
  have hnode : (g.nodeOf r₁).val = (g.nodeOf r₂).val := congrArg Fin.val hs
  dsimp only [peerOf, localRankOf]
  rw [hnode]
  exact congrArg Fin.val (g.peerOf_localRankOf r₂)

theorem D3Geom.peerOf_localRankOf_symm (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) :
    g.peerOf (g.peerOf r t) (g.localRankOf r) = r :=
  g.peerOf_localRankOf_of_sameNode (g.nodeOf_peerOf r t)

/-- CTA 0 on rank `r` (the elected CTA that zeroes `signal_pad`, runs K11, and enters PE barriers). -/
def ctaAgent {W : Nat} (r : Fin W) : Agent := .cta ⟨r.val, [0]⟩

theorem ctaAgent_inj {W : Nat} {r₁ r₂ : Fin W} (h : ctaAgent r₁ = ctaAgent r₂) : r₁ = r₂ := by
  simp only [ctaAgent, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

/-- D3 `intra_barrier_signal` base offset inside `signal_pad` (`1 + nnodes`, D3 L133 / vendored L136). -/
def D3Geom.flagBase (g : D3Geom) : Nat := 1 + g.nnodes

/-- Length of the zeroed prefix of `signal_pad` covering `exchange_meta_signal` (`0`),
`per_node_data_signal` (`1 .. nnodes`), and all `localWorldSize` K11 flags (`1 + nnodes ..`). -/
def D3Geom.padZeroLen (g : D3Geom) : Nat := 1 + g.nnodes + g.localWorldSize

/-- K11 flag word `intra_barrier_signal + lp` on rank `d` (`⟨.global d, "signal_pad", 1 + nnodes + lp⟩`). -/
def D3Geom.flagCell (g : D3Geom) (d : Fin g.W) (lp : Fin g.localWorldSize) : Addr :=
  ⟨.global d.val, "signal_pad", g.flagBase + lp.val⟩

/-- Representative `per_node_data_signal` word (`signal_pad + 1`, D3 L132 / L291) on rank `d`. -/
def D3Geom.padSignalCell (g : D3Geom) (d : Fin g.W) : Addr :=
  ⟨.global d.val, "signal_pad", 1⟩

/-- Reused per-rank payload cell written before K11 and read by same-node peers after K11. -/
def payloadCell {W : Nat} (r : Fin W) : Addr :=
  ⟨.global r.val, "payload", 0⟩

/-- Per-launch observation cell where rank `r` records same-node peer `t`'s launch-`k` payload. -/
def D3Geom.obsCell (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat) : Addr :=
  ⟨.global r.val, "obs", k * g.localWorldSize + t.val⟩

/-- Distinct nonzero launch-`k` sentinel written by rank `r` before K11. -/
def D3Geom.payloadVal (g : D3Geom) (r : Fin g.W) (k : Nat) : Nat :=
  (k + 1) * (g.W + 100) + r.val + 1

theorem D3Geom.flagCell_inj (g : D3Geom) {d₁ d₂ : Fin g.W} {lp₁ lp₂ : Fin g.localWorldSize}
    (h : g.flagCell d₁ lp₁ = g.flagCell d₂ lp₂) : d₁ = d₂ ∧ lp₁ = lp₂ := by
  have hd : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space h))
  have hoff := congrArg Addr.offset h
  dsimp only [flagCell, flagBase] at hoff
  exact ⟨hd, Fin.ext (by omega)⟩

theorem D3Geom.flagCell_ne_padSignalCell (g : D3Geom) (d₁ d₂ : Fin g.W)
    (lp : Fin g.localWorldSize) : g.flagCell d₁ lp ≠ g.padSignalCell d₂ := by
  intro h
  have hoff := congrArg Addr.offset h
  dsimp only [flagCell, padSignalCell, flagBase] at hoff
  have := g.nnodes_pos
  omega

theorem D3Geom.flagCell_offset_lt_padZeroLen (g : D3Geom) (d : Fin g.W)
    (lp : Fin g.localWorldSize) : (g.flagCell d lp).offset < g.padZeroLen := by
  dsimp only [flagCell, flagBase, padZeroLen]
  omega

theorem D3Geom.padSignalCell_offset_lt_padZeroLen (g : D3Geom) (d : Fin g.W) :
    (g.padSignalCell d).offset < g.padZeroLen := by
  dsimp only [padSignalCell, padZeroLen]
  have := g.nnodes_pos
  have := g.localWorldSize_pos
  omega

theorem D3Geom.padZeroLen_le_alloc (g : D3Geom) :
    g.padZeroLen ≤ 2 * g.nnodes + 2 * g.localWorldSize := by
  dsimp only [padZeroLen]
  have := g.nnodes_pos
  have := g.localWorldSize_pos
  omega

/-- All K11 flag words on all ranks hold `0` (discharging K11's `FlagsInitZero` precondition). -/
def FlagsZero (g : D3Geom) (σ : DistState) : Prop :=
  ∀ (d : Fin g.W) (lp : Fin g.localWorldSize), (σ.cell (g.flagCell d lp)).readAs .nat = some 0

/-! ## 2. Front-end lowering of a hand-quoted D3 K11 call (`signal_pad + 1 + nnodes`)

The front end lowers a hand-quoted copy of the L272 call (with L133's offset substituted), for
2 × 2, `i64`. It is not D3's compiled call; none exists until the front end accepts the full D3 entry (#1476).
`check_sources.py` does not tie the quotation to the pinned file, and the lowered emissions are
per-lane (`.thread ⟨r, [0]⟩ 0 t`) while the model's K11 groups are on the CTA agent; no theorem
relates the two. -/

section SourceBridge
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Hand-quoted copy of the D3 K11 call at `intra_barrier_signal = signal_pad + 1 + nnodes` (D3 L133, L272); not tied to the pinned file by `check_sources.py`. -/
def d3K11Body (localPE globalPE localWorldSize nnodes : Nat) (signal_pad : RegionName) : Body :=
  triton {
    barrier_all_intra_node_atomic_cas_block(
      $(localPE), $(globalPE), $(localWorldSize), signal_pad + $(1 + nnodes))
  }

end SourceBridge

/-- 2-node × 2-local-rank (4-PE) concrete D3 geometry used for the front-end lowering check. -/
def geom2x2 : D3Geom := ⟨2, 2, by decide, by decide⟩

abbrev SourceGroup := Emission × List Emission

noncomputable def sourceCuts (args : LaunchArgs) (pc : Frontend.TritonDist.Cursor)
    (s : BlockState) : Nat → Option (List SourceGroup)
  | 0 => do guard (← pc.prepare args s).next.isNone; return []
  | fuel + 1 => do
    let prepared ← pc.prepare args s
    let (g, rest) ← prepared.next
    guard g.readLane.isNone
    return (g.head.emission args.agent, g.tail.map (·.emission args.agent)) ::
      (← sourceCuts args rest prepared.evaluated.state fuel)

def d3SourceArgs (r : Fin geom2x2.W) (t : Nat) : LaunchArgs :=
  { agent := .thread ⟨r.val, [0]⟩ 0 t
    numRanks := 4
    -- D3 allocates `signal_pad` as `torch.int64` (`SIGNAL_DTYPE = torch.int64`, D3 L46/L442).
    signalRegion := fun addr => if addr.region = "signal_pad" then some .int64 else none
    symmetric := fun _ => Bool.true
    order := fun _ _ => Equiv.refl _
    wholeCta := Bool.false
    threadCount := 128
    waitReading := .eq }

def d3Lane (r : Fin geom2x2.W) (t : Nat) : Agent := .thread ⟨r.val, [0]⟩ 0 t

def srcSendGroup (r : Fin geom2x2.W) (t : Fin geom2x2.localWorldSize) : SourceGroup :=
  let a := d3Lane r t.val
  let cell := geom2x2.flagCell (geom2x2.peerOf r t) (geom2x2.localRankOf r)
  (⟨a, .wait (.word cell) .eq 0 (.atomic .sys .relaxed), .noValue⟩,
   [⟨a, .bump ⟨.word cell, .set, 1, .atomic .sys .release⟩, .noValue⟩])

def srcRecvGroup (r : Fin geom2x2.W) (t : Fin geom2x2.localWorldSize) : SourceGroup :=
  let a := d3Lane r t.val
  let cell := geom2x2.flagCell r t
  (⟨a, .wait (.word cell) .eq 1 (.atomic .sys .acquire), .noValue⟩,
   [⟨a, .bump ⟨.word cell, .set, 0, .atomic .sys .relaxed⟩, .noValue⟩])

def srcPhase128 (r : Fin geom2x2.W) (t : Nat) : List SourceGroup :=
  let a := d3Lane r t
  let c := Counter.phase ⟨r.val, [0]⟩ 0
  [(⟨a, .bump ⟨c, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
   (⟨a, .wait c .ge 128 (.atomic .cta .acquire), .noValue⟩, [])]

set_option maxRecDepth 24000 in
set_option maxHeartbeats 2500000 in
/-- Front-end lowering of the hand-quoted D3 K11 call (`d3K11Body`) on a 2-node × 2-local-rank (4-PE) world:
on node 1 (ranks 2 and 3, where `local_rank ≠ rank` and `intra_barrier_signal = signal_pad + 3`),
active lanes emit the exact send/recv `CASGroup`s on `geom2x2.flagCell` with `signalRegion = .int64`
followed by the 128-thread CTA phase barrier, while inactive lane 127 executes only the CTA phase
barrier, and an undeclared non-signal region is rejected. -/
theorem d3K11_source_cuts_4pe :
    let r2 : Fin geom2x2.W := ⟨2, by decide⟩
    let r3 : Fin geom2x2.W := ⟨3, by decide⟩
    let b2 := d3K11Body (geom2x2.localRankOf r2).val r2.val geom2x2.localWorldSize geom2x2.nnodes "signal_pad"
    let b3 := d3K11Body (geom2x2.localRankOf r3).val r3.val geom2x2.localWorldSize geom2x2.nnodes "signal_pad"
    sourceCuts (d3SourceArgs r2 1) b2.start default 4 =
      some ([srcSendGroup r2 ⟨1, by decide⟩, srcRecvGroup r2 ⟨1, by decide⟩] ++ srcPhase128 r2 1) ∧
    sourceCuts (d3SourceArgs r3 0) b3.start default 4 =
      some ([srcSendGroup r3 ⟨0, by decide⟩, srcRecvGroup r3 ⟨0, by decide⟩] ++ srcPhase128 r3 0) ∧
    sourceCuts (d3SourceArgs r3 127) b3.start default 2 =
      some (srcPhase128 r3 127) ∧
    (b2.start.prepare { d3SourceArgs r2 1 with signalRegion := fun _ => none } default).isNone =
      Bool.true := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-! ## 3. Footprint-sound plain-write segments -/

/-- A plain region name decodes to the executing CTA's home global space. -/
def PlainRegion (reg : RegionName) : Prop :=
  ∀ r off, ViewName.address (.cta ⟨r, [0]⟩) reg off = ⟨.global r, reg, off⟩

theorem PlainRegion.addr {W : Nat} (r : Fin W) {reg : RegionName} (hp : PlainRegion reg) (off : Nat) :
    ViewName.address (ctaAgent r) reg off = ⟨.global r.val, reg, off⟩ :=
  hp r.val off

theorem plainRegion_signal_pad : PlainRegion "signal_pad" := fun _ _ => rfl
theorem plainRegion_payload : PlainRegion "payload" := fun _ _ => rfl
theorem plainRegion_obs : PlainRegion "obs" := fun _ _ => rfl

private theorem visible_global_self {W : Nat} (r : Fin W) {reg : RegionName}
    (hp : PlainRegion reg) (off : Nat) :
    ViewName.Visible (ctaAgent r) ⟨.global r.val, reg, off⟩ := by
  rw [← hp.addr r off]
  exact ViewName.visible_address (ctaAgent r) reg off

private theorem name_eq_plain_iff {W : Nat} (r : Fin W) {reg : RegionName} (hp : PlainRegion reg)
    (q : Addr) (hvis : ViewName.Visible (ctaAgent r) q) :
    ViewName.name (ctaAgent r) q hvis = reg ↔ q.space = .global r.val ∧ q.region = reg := by
  constructor
  · intro hn
    have h1 := ViewName.address_name (ctaAgent r) q hvis
    rw [hn, hp.addr r q.offset] at h1
    exact ⟨congrArg Addr.space h1.symm, congrArg Addr.region h1.symm⟩
  · rintro ⟨hsp, hreg⟩
    cases q with | mk sp rn off =>
    dsimp only at hsp hreg
    subst hsp; cases hreg
    have hEq : (⟨.global r.val, reg, off⟩ : Addr) = ViewName.address (ctaAgent r) reg off :=
      (hp.addr r off).symm
    have hna := ViewName.name_address (ctaAgent r) reg off
      (ViewName.visible_address (ctaAgent r) reg off)
    have hdep : ∀ (q' : Addr) (hv' : ViewName.Visible (ctaAgent r) q'),
        q' = ViewName.address (ctaAgent r) reg off → ViewName.name (ctaAgent r) q' hv' = reg := by
      intro q' hv' heq; subst heq; exact hna
    exact hdep _ hvis hEq

private theorem write_cell_plain {W : Nat} (σ : DistState) (r : Fin W)
    {dstReg : RegionName} (hdst : PlainRegion dstReg) (f : Nat → MemCell) (q : Addr) :
    (σ.setView (ctaAgent r) { σ.view (ctaAgent r) with
        mem := fun reg off => if reg = dstReg then f off else (σ.view (ctaAgent r)).mem reg off }).cell q =
      if q.space = .global r.val ∧ q.region = dstReg then f q.offset else σ.cell q := by
  change (σ.setSubView (ctaAgent r) _).cell q = _
  by_cases hvis : ViewName.Visible (ctaAgent r) q
  · rw [DistState.cell_setSubView_of_visible σ rfl _ q hvis]
    dsimp only
    by_cases hcond : q.space = .global r.val ∧ q.region = dstReg
    · rw [if_pos ((name_eq_plain_iff r hdst q hvis).mpr hcond), if_pos hcond]
    · rw [if_neg (mt (name_eq_plain_iff r hdst q hvis).mp hcond), if_neg hcond]
      exact DistState.subView_mem_visible σ rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (ctaAgent r) _ q hvis]
    have hnot : ¬ (q.space = .global r.val ∧ q.region = dstReg) := by
      rintro ⟨hsp, hreg⟩
      apply hvis
      cases q; dsimp only at hsp hreg; subst hsp; subst hreg
      exact visible_global_self r hdst _
    simp [hnot]

private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem setView_mem_sameLocal_self {W : Nat} (σ : DistState) (r : Fin W)
    (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (ctaAgent r) σ
      (σ.setView (ctaAgent r) { σ.view (ctaAgent r) with mem := m }) := by
  let b : BlockState := { σ.view (ctaAgent r) with mem := m }
  change { σ.subView (ctaAgent r) with mem := ((σ.setSubView (ctaAgent r) b).subView (ctaAgent r)).mem } =
    (σ.setSubView (ctaAgent r) b).subView (ctaAgent r)
  rw [DistState.subView_setSubView σ (a := ctaAgent r) (c := ⟨r.val, [0]⟩) rfl b]
  have hpids : (σ.subView (ctaAgent r)).pids = DistState.programIds [0] :=
    DistState.subView_pids σ (a := ctaAgent r) (c := ⟨r.val, [0]⟩) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem setView_mem_sameLocal_other {W : Nat} (σ : DistState) (r : Fin W)
    (m : RegionName → Nat → MemCell) (a : Agent) (hne : a ≠ ctaAgent r) :
    DistState.SameLocal a σ
      (σ.setView (ctaAgent r) { σ.view (ctaAgent r) with mem := m }) := by
  let b : BlockState := { σ.view (ctaAgent r) with mem := m }
  have hctx : (σ.setSubView (ctaAgent r) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := ctaAgent r) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c =>
    change { σ.subView (.cta c) with mem := ((σ.setSubView (ctaAgent r) b).subView (.cta c)).mem } =
      (σ.setSubView (ctaAgent r) b).subView (.cta c)
    have hp1 := DistState.subView_pids σ (a := .cta c) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (ctaAgent r) b) (a := .cta c) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c g =>
    change { σ.subView (.group c g) with mem := ((σ.setSubView (ctaAgent r) b).subView (.group c g)).mem } =
      (σ.setSubView (ctaAgent r) b).subView (.group c g)
    have hp1 := DistState.subView_pids σ (a := .group c g) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (ctaAgent r) b) (a := .group c g) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c g t =>
    change { σ.subView (.thread c g t) with mem := ((σ.setSubView (ctaAgent r) b).subView (.thread c g t)).mem } =
      (σ.setSubView (ctaAgent r) b).subView (.thread c g t)
    have hp1 := DistState.subView_pids σ (a := .thread c g t) (c := c) rfl
    have hp2 := DistState.subView_pids (σ.setSubView (ctaAgent r) b) (a := .thread c g t) (c := c) rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

/-- Idle segment on `a` (reads and writes nothing, preserves state). -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block σ c.rank c.pid).symm
    | group c g =>
      change σ = σ.setSubView (.group c g) (σ.subView (.group c g))
      exact (DistState.setSubView_subView σ (.group c g)).symm
    | thread c g t =>
      change σ = σ.setSubView (.thread c g t) (σ.subView (.thread c g t))
      exact (DistState.setSubView_subView σ (.thread c g t)).symm
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

/-- Generic plain-write segment on `ctaAgent r` writing `val σ off` to `dstReg` whenever `wrOff off = Bool.true`. -/
noncomputable def plainWriteState {W : Nat} (r : Fin W) (dstReg : RegionName)
    (wrOff : Nat → Bool) (val : DistState → Nat → MemCell) (σ : DistState) : DistState :=
  σ.setView (ctaAgent r) { σ.view (ctaAgent r) with
    mem := fun reg off =>
      if reg = dstReg then
        if wrOff off = Bool.true then val σ off else (σ.view (ctaAgent r)).mem dstReg off
      else (σ.view (ctaAgent r)).mem reg off }

noncomputable def plainWriteSeg {W : Nat} (r : Fin W) (dstReg : RegionName)
    (rdSet : Set Addr) (wrOff : Nat → Bool) (val : DistState → Nat → MemCell) : Segment where
  agent := ctaAgent r
  run σ := some (plainWriteState r dstReg wrOff val σ)
  reads _ := rdSet
  writes _ := { q | q.space = .global r.val ∧ q.region = dstReg ∧ wrOff q.offset = Bool.true }

private theorem plainWriteState_cell {W : Nat} (r : Fin W) {dstReg : RegionName}
    (hp : PlainRegion dstReg) (wrOff : Nat → Bool) (val : DistState → Nat → MemCell)
    (σ : DistState) (q : Addr) :
    (plainWriteState r dstReg wrOff val σ).cell q =
      if q.space = .global r.val ∧ q.region = dstReg ∧ wrOff q.offset = Bool.true then
        val σ q.offset
      else σ.cell q := by
  unfold plainWriteState
  rw [write_cell_plain σ r hp]
  by_cases h1 : q.space = .global r.val ∧ q.region = dstReg
  · rw [if_pos h1]
    by_cases h2 : wrOff q.offset = Bool.true
    · simp [h1, h2]
    · simp only [h1, h2]
      rw [if_neg (by simp)]
      have hvis : ViewName.Visible (ctaAgent r) q := by
        cases q; dsimp only at h1; rcases h1 with ⟨rfl, rfl⟩; exact visible_global_self r hp _
      have hmem := DistState.subView_mem_visible σ rfl q hvis
      have hname := (name_eq_plain_iff r hp q hvis).mpr h1
      change (σ.subView (ctaAgent r)).mem dstReg q.offset = σ.cell q
      rw [← hname]; exact hmem
  · have h1' : ¬ (q.space = .global r.val ∧ q.region = dstReg ∧ wrOff q.offset = Bool.true) :=
      fun h => h1 ⟨h.1, h.2.1⟩
    rw [if_neg h1, if_neg h1']

private theorem plainWriteSeg_footprintSound {W : Nat} (r : Fin W) {dstReg : RegionName}
    (hp : PlainRegion dstReg) (rdSet : Set Addr) (wrOff : Nat → Bool)
    (val : DistState → Nat → MemCell)
    (hdet : ∀ σ₁ σ₂, DistState.AgreesOn rdSet σ₁ σ₂ → ∀ off, wrOff off = Bool.true → val σ₁ off = val σ₂ off) :
    (plainWriteSeg r dstReg rdSet wrOff val).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    rw [plainWriteState_cell r hp wrOff val σ q]
    exact if_neg hq
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    have hne : a ≠ ctaAgent r := fun heq => by
      subst heq; exact hna (show (ctaAgent r).within (ctaAgent r) from rfl)
    exact setView_mem_sameLocal_other σ r _ a hne
  reads_determine σ₁ σ₂ hagr hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨plainWriteState r dstReg wrOff val σ₂, rfl, ?_, ?_⟩
    · intro q hq
      change q.space = .global r.val ∧ q.region = dstReg ∧ wrOff q.offset = Bool.true at hq
      rw [plainWriteState_cell r hp wrOff val σ₁ q, plainWriteState_cell r hp wrOff val σ₂ q,
          if_pos hq, if_pos hq]
      exact hdet σ₁ σ₂ hagr q.offset hq.2.2
    · have h1 := setView_mem_sameLocal_self σ₁ r
        (fun reg off => if reg = dstReg then
          if wrOff off = Bool.true then val σ₁ off else (σ₁.view (ctaAgent r)).mem dstReg off
          else (σ₁.view (ctaAgent r)).mem reg off)
      have h2 := setView_mem_sameLocal_self σ₂ r
        (fun reg off => if reg = dstReg then
          if wrOff off = Bool.true then val σ₂ off else (σ₂.view (ctaAgent r)).mem dstReg off
          else (σ₂.view (ctaAgent r)).mem reg off)
      unfold DistState.SameLocal at h1 h2 hloc ⊢
      have h1' := congrArg (fun b => { b with mem := ((plainWriteState r dstReg wrOff val σ₂).view (ctaAgent r)).mem }) h1
      have hloc' := congrArg (fun b => { b with mem := ((plainWriteState r dstReg wrOff val σ₂).view (ctaAgent r)).mem }) hloc
      dsimp only at h1' hloc'
      exact h1'.symm.trans (hloc'.trans h2)

/-- D3 L139: CTA 0 plain-zeros `signal_pad[0 .. padZeroLen)` on rank `r`. -/
noncomputable def zeroFlagsSeg (g : D3Geom) (r : Fin g.W) : Segment :=
  plainWriteSeg r "signal_pad" ∅ (fun off => decide (off < g.padZeroLen)) (fun _ _ => .of .nat 0)

theorem zeroFlagsSeg_footprintSound (g : D3Geom) (r : Fin g.W) :
    (zeroFlagsSeg g r).FootprintSound :=
  plainWriteSeg_footprintSound r plainRegion_signal_pad ∅ _ _ (fun _ _ _ _ _ => rfl)

/-- Pre-K11 publication segment on rank `r` in launch `k`: writes `payloadVal g r k` to `payloadCell r`. -/
noncomputable def writePayloadSeg (g : D3Geom) (r : Fin g.W) (k : Nat) : Segment :=
  plainWriteSeg r "payload" ∅ (fun off => decide (off = 0))
    (fun _ _ => .of .nat (g.payloadVal r k))

theorem writePayloadSeg_footprintSound (g : D3Geom) (r : Fin g.W) (k : Nat) :
    (writePayloadSeg g r k).FootprintSound :=
  plainWriteSeg_footprintSound r plainRegion_payload ∅ _ _ (fun _ _ _ _ _ => rfl)

/-- Post-K11 intra-node read segment on rank `r` in launch `k`: reads every same-node peer's
`payloadCell` (and `per_node_data_signal` at `padSignalCell`, matching D3 L291) into `obsCell g r t k`. -/
noncomputable def readPeersSeg (g : D3Geom) (r : Fin g.W) (k : Nat) : Segment :=
  plainWriteSeg r "obs"
    { q | ∃ t : Fin g.localWorldSize,
        q = payloadCell (g.peerOf r t) ∨ q = g.padSignalCell (g.peerOf r t) }
    (fun off => decide (k * g.localWorldSize ≤ off ∧ off < (k + 1) * g.localWorldSize))
    (fun σ off =>
      if h : off - k * g.localWorldSize < g.localWorldSize then
        σ.cell (payloadCell (g.peerOf r ⟨off - k * g.localWorldSize, h⟩))
      else .of .nat 0)

theorem readPeersSeg_footprintSound (g : D3Geom) (r : Fin g.W) (k : Nat) :
    (readPeersSeg g r k).FootprintSound := by
  refine plainWriteSeg_footprintSound r plainRegion_obs _ _ _ ?_
  intro σ₁ σ₂ hagr off hoff
  simp only [decide_eq_true_eq] at hoff
  have hlt : off - k * g.localWorldSize < g.localWorldSize := by
    have : (k + 1) * g.localWorldSize = k * g.localWorldSize + g.localWorldSize := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  rw [dif_pos hlt, dif_pos hlt]
  exact hagr _ ⟨⟨off - k * g.localWorldSize, hlt⟩, Or.inl rfl⟩

/-! ## 4. Parametric `K`-launch D3 K11 flag-reuse launch (`d3ReuseLaunch`) -/

def peBarCounter : Counter := .rendezvous 0

def peRoster (W : Nat) : List Agent :=
  (List.finRange W).map ctaAgent

theorem peRoster_nodup (W : Nat) : (peRoster W).Nodup := by
  unfold peRoster
  exact (List.nodup_finRange W).map (fun _ _ h => ctaAgent_inj h)

theorem peRoster_length (W : Nat) : (peRoster W).length = W := by
  simp [peRoster]

theorem mem_peRoster_iff {W : Nat} {a : Agent} :
    a ∈ peRoster W ↔ ∃ r : Fin W, a = ctaAgent r := by
  simp only [peRoster, List.mem_map, List.mem_finRange, true_and]
  exact ⟨fun ⟨r, h⟩ => ⟨r, h.symm⟩, fun ⟨r, h⟩ => ⟨r, h.symm⟩⟩

def peArriveEv : Event := .bump ⟨peBarCounter, .add, 1, .shmem .release⟩
def peWaitEv (thresh : Nat) : Event := .wait peBarCounter .ge thresh (.shmem .acquire)

def sendCasHead (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) : Emission :=
  ⟨ctaAgent r,
   .wait (.word (g.flagCell (g.peerOf r t) (g.localRankOf r))) .eq 0 (.atomic .sys .relaxed),
   .noValue⟩

def sendCasTail (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) : List Emission :=
  [⟨ctaAgent r,
    .bump ⟨.word (g.flagCell (g.peerOf r t) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩,
    .noValue⟩]

def recvCasHead (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) : Emission :=
  ⟨ctaAgent r, .wait (.word (g.flagCell r t)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def recvCasTail (g : D3Geom) (r : Fin g.W) (t : Fin g.localWorldSize) : List Emission :=
  [⟨ctaAgent r, .bump ⟨.word (g.flagCell r t), .set, 0, .atomic .sys .relaxed⟩, .noValue⟩]

def D3Geom.launchStride (g : D3Geom) : Nat := 2 * g.localWorldSize + 4

theorem D3Geom.launchStride_pos (g : D3Geom) : 0 < g.launchStride := by
  unfold launchStride; omega

def D3Geom.halfStride (g : D3Geom) : Nat := 2 * g.launchStride

theorem D3Geom.halfStride_eq (g : D3Geom) : g.halfStride = 4 * g.localWorldSize + 8 := by
  unfold halfStride launchStride; omega

theorem D3Geom.halfStride_pos (g : D3Geom) : 0 < g.halfStride := by
  rw [g.halfStride_eq]; omega

noncomputable def rankProgram (g : D3Geom) (K : Nat) (r : Fin g.W) : AgentProgram Nat where
  segment pc :=
    if pc < K * g.launchStride then
      let k := pc / g.launchStride
      let rem := pc % g.launchStride
      if rem = 0 then zeroFlagsSeg g r
      else if rem = 2 then writePayloadSeg g r k
      else if rem = 2 + 2 * g.localWorldSize then readPeersSeg g r k
      else idleSeg (ctaAgent r)
    else idleSeg (ctaAgent r)
  next pc _ :=
    if pc < K * g.launchStride then
      let k := pc / g.launchStride
      let rem := pc % g.launchStride
      if h0 : rem = 0 then
        .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pc + 1)
      else if h1 : rem = 1 then
        .emitGroup ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩ [] (fun _ => pc + 1)
      else if hsend : rem < 2 + g.localWorldSize then
        .emitGroup (sendCasHead g r ⟨rem - 2, by omega⟩) (sendCasTail g r ⟨rem - 2, by omega⟩)
          (fun _ => pc + 1)
      else if hrecv : rem < 2 + 2 * g.localWorldSize then
        .emitGroup (recvCasHead g r ⟨rem - (2 + g.localWorldSize), by omega⟩)
          (recvCasTail g r ⟨rem - (2 + g.localWorldSize), by omega⟩)
          (fun _ => pc + 1)
      else if rem = 2 + 2 * g.localWorldSize then
        .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pc + 1)
      else
        .emitGroup ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩ [] (fun _ => pc + 1)
    else .finish

def dummyProgram (a : Agent) : AgentProgram Nat where
  segment _ := idleSeg a
  next _ _ := .finish

def d3Symm (reg : RegionName) : Bool :=
  decide (reg = "signal_pad" ∨ reg = "payload")

/-- Parametric `K`-launch D3 K11 flag-reuse S4 launch at `reach = .global`. -/
noncomputable def d3ReuseLaunch (g : D3Geom) (K : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if h : rv < g.W then rankProgram g K ⟨rv, h⟩ else dummyProgram a
    | _ => dummyProgram a
  start a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if rv < g.W then some 0 else none
    | _ => none
  symm := d3Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = peBarCounter then some (peRoster g.W) else none
  cells := w

theorem d3ReuseLaunch_program_rank (g : D3Geom) (K : Nat) (w : CellWrites) (r : Fin g.W) :
    (d3ReuseLaunch g K w).program (ctaAgent r) = rankProgram g K r := by
  simp [d3ReuseLaunch, ctaAgent, r.isLt]

theorem d3ReuseLaunch_start_rank (g : D3Geom) (K : Nat) (w : CellWrites) (r : Fin g.W) :
    (d3ReuseLaunch g K w).start (ctaAgent r) = some 0 := by
  simp [d3ReuseLaunch, ctaAgent, r.isLt]

theorem d3ReuseLaunch_start_other (g : D3Geom) (K : Nat) (w : CellWrites) {a : Agent}
    (ha : a ∉ peRoster g.W) : (d3ReuseLaunch g K w).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨rv, pid⟩
    cases pid with
    | nil => rfl
    | cons x xs =>
      cases x with
      | zero =>
        cases xs with
        | nil =>
          have hge : ¬ rv < g.W := fun hlt => ha (mem_peRoster_iff.mpr ⟨⟨rv, hlt⟩, rfl⟩)
          simp [d3ReuseLaunch, hge]
        | cons _ _ => rfl
      | succ _ => rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

/-! ## 5. Linear half-step stage coordinate and barrier/flag arithmetic -/

noncomputable def cursorOfStage (g : D3Geom) (K : Nat) (r : Fin g.W) (st : Nat) : Option (Cursor Nat) :=
  if st < 2 * (K * g.launchStride) then
    if st % 2 = 0 then some (.ready (st / 2))
    else ((rankProgram g K r).next (st / 2) (DistState.single default)).cursor
  else if st = 2 * (K * g.launchStride) then some (.ready (K * g.launchStride))
  else none

def stageArrivals (g : D3Geom) (K : Nat) (st : Nat) : Nat :=
  if st / g.halfStride < K then
    2 * (st / g.halfStride) +
      (if 2 ≤ st % g.halfStride then 1 else 0) +
      (if 4 * g.localWorldSize + 6 ≤ st % g.halfStride then 1 else 0)
  else 2 * K

def D3Geom.stZeroDone (g : D3Geom) (k : Nat) : Nat := k * g.halfStride + 1
def D3Geom.stOpenArr (g : D3Geom) (k : Nat) : Nat := k * g.halfStride + 2
def D3Geom.stOpenWait (g : D3Geom) (k : Nat) : Nat := k * g.halfStride + 4
def D3Geom.stPreWriteDone (g : D3Geom) (k : Nat) : Nat := k * g.halfStride + 5
def D3Geom.stSendFired (g : D3Geom) (k : Nat) (t : Fin g.localWorldSize) : Nat :=
  k * g.halfStride + 2 * (2 + t.val) + 2
def D3Geom.stRecvFired (g : D3Geom) (k : Nat) (t : Fin g.localWorldSize) : Nat :=
  k * g.halfStride + 2 * (2 + g.localWorldSize + t.val) + 2
def D3Geom.stPostReadDone (g : D3Geom) (k : Nat) : Nat :=
  k * g.halfStride + 2 * (2 + 2 * g.localWorldSize) + 1
def D3Geom.stCloseArr (g : D3Geom) (k : Nat) : Nat :=
  k * g.halfStride + 2 * (2 + 2 * g.localWorldSize) + 2
def D3Geom.stCloseWait (g : D3Geom) (k : Nat) : Nat :=
  (k + 1) * g.halfStride

def D3Geom.roundArrStage (g : D3Geom) (m : Nat) : Nat :=
  if m % 2 = 1 then g.stOpenArr (m / 2) else g.stCloseArr (m / 2 - 1)

def D3Geom.roundWaitStage (g : D3Geom) (m : Nat) : Nat :=
  if m % 2 = 1 then g.stOpenWait (m / 2) else g.stCloseWait (m / 2 - 1)

theorem stageArrivals_ge_iff (g : D3Geom) (K : Nat) {m : Nat} (hm1 : 1 ≤ m) (hm2 : m ≤ 2 * K)
    (st : Nat) :
    m ≤ stageArrivals g K st ↔ g.roundArrStage m ≤ st := by
  have hH : g.halfStride = 4 * g.localWorldSize + 8 := g.halfStride_eq
  have hpos : 0 < g.halfStride := g.halfStride_pos
  have hdm : (st / g.halfStride) * g.halfStride + st % g.halfStride = st := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod st g.halfStride
  have hmodlt : st % g.halfStride < g.halfStride := Nat.mod_lt st hpos
  unfold stageArrivals D3Geom.roundArrStage D3Geom.stOpenArr D3Geom.stCloseArr
  by_cases hodd : m % 2 = 1
  · simp only [hodd, ↓reduceIte]
    have hklt : m / 2 < K := by omega
    constructor
    · intro h
      by_cases hs : st / g.halfStride < K
      · rw [if_pos hs] at h
        by_cases hlt : m / 2 < st / g.halfStride
        · have : (m / 2 + 1) * g.halfStride ≤ (st / g.halfStride) * g.halfStride :=
            Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at this; omega
        · have heq : st / g.halfStride = m / 2 := by
            by_cases ha : 2 ≤ st % g.halfStride <;> by_cases hb : 4 * g.localWorldSize + 6 ≤ st % g.halfStride <;>
              simp [ha, hb] at h <;> omega
          rw [heq] at h hdm
          have hrem : 2 ≤ st % g.halfStride := by
            by_cases ha : 2 ≤ st % g.halfStride
            · exact ha
            · have hb : ¬ 4 * g.localWorldSize + 6 ≤ st % g.halfStride := by omega
              simp [ha, hb] at h; omega
          omega
      · have h1 : K * g.halfStride ≤ (st / g.halfStride) * g.halfStride :=
          Nat.mul_le_mul_right _ (by omega)
        have h2 : (m / 2 + 1) * g.halfStride ≤ K * g.halfStride :=
          Nat.mul_le_mul_right _ hklt
        rw [Nat.add_mul, Nat.one_mul] at h2; omega
    · intro h
      by_cases hs : st / g.halfStride < K
      · rw [if_pos hs]
        by_cases hlt : m / 2 < st / g.halfStride
        · by_cases ha : 2 ≤ st % g.halfStride <;> by_cases hb : 4 * g.localWorldSize + 6 ≤ st % g.halfStride <;>
            simp [ha, hb] <;> omega
        · have hge : m / 2 ≤ st / g.halfStride := by
            by_contra hlt2
            have : (st / g.halfStride + 1) * g.halfStride ≤ (m / 2) * g.halfStride :=
              Nat.mul_le_mul_right _ (by omega)
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          have heq : st / g.halfStride = m / 2 := by omega
          rw [heq] at hdm ⊢
          have hrem : 2 ≤ st % g.halfStride := by omega
          rw [if_pos hrem]; by_cases hb : 4 * g.localWorldSize + 6 ≤ st % g.halfStride <;> simp [hb] <;> omega
      · rw [if_neg hs]; omega
  · simp only [hodd, ↓reduceIte]
    have hklt : m / 2 - 1 < K := by omega
    constructor
    · intro h
      by_cases hs : st / g.halfStride < K
      · rw [if_pos hs] at h
        by_cases hlt : m / 2 - 1 < st / g.halfStride
        · have : (m / 2 - 1 + 1) * g.halfStride ≤ (st / g.halfStride) * g.halfStride :=
            Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at this; omega
        · have heq : st / g.halfStride = m / 2 - 1 := by
            by_cases ha : 2 ≤ st % g.halfStride <;> by_cases hb : 4 * g.localWorldSize + 6 ≤ st % g.halfStride <;>
              simp [ha, hb] at h <;> omega
          rw [heq] at h hdm
          have hrem : 4 * g.localWorldSize + 6 ≤ st % g.halfStride := by
            by_cases hb : 4 * g.localWorldSize + 6 ≤ st % g.halfStride
            · exact hb
            · by_cases ha : 2 ≤ st % g.halfStride <;> simp [ha, hb] at h <;> omega
          omega
      · have h1 : K * g.halfStride ≤ (st / g.halfStride) * g.halfStride :=
          Nat.mul_le_mul_right _ (by omega)
        have h2 : (m / 2 - 1 + 1) * g.halfStride ≤ K * g.halfStride :=
          Nat.mul_le_mul_right _ hklt
        rw [Nat.add_mul, Nat.one_mul] at h2; omega
    · intro h
      by_cases hs : st / g.halfStride < K
      · rw [if_pos hs]
        by_cases hlt : m / 2 - 1 < st / g.halfStride
        · by_cases ha : 2 ≤ st % g.halfStride <;> by_cases hb : 4 * g.localWorldSize + 6 ≤ st % g.halfStride <;>
            simp [ha, hb] <;> omega
        · have hge : m / 2 - 1 ≤ st / g.halfStride := by
            by_contra hlt2
            have : (st / g.halfStride + 1) * g.halfStride ≤ (m / 2 - 1) * g.halfStride :=
              Nat.mul_le_mul_right _ (by omega)
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          have heq : st / g.halfStride = m / 2 - 1 := by omega
          rw [heq] at hdm ⊢
          have hrem : 4 * g.localWorldSize + 6 ≤ st % g.halfStride := by omega
          have hrem2 : 2 ≤ st % g.halfStride := by omega
          rw [if_pos hrem2, if_pos hrem]; omega
      · rw [if_neg hs]; omega

theorem roundWaitStage_lt_next_roundArrStage (g : D3Geom) (m : Nat) (hm : 1 ≤ m) :
    g.roundWaitStage m < g.roundArrStage (m + 1) := by
  have hH : g.halfStride = 4 * g.localWorldSize + 8 := g.halfStride_eq
  unfold D3Geom.roundWaitStage D3Geom.roundArrStage D3Geom.stOpenWait D3Geom.stCloseWait
    D3Geom.stOpenArr D3Geom.stCloseArr
  by_cases hodd : m % 2 = 1
  · have hev : ¬ (m + 1) % 2 = 1 := by omega
    have hdiv : (m + 1) / 2 - 1 = m / 2 := by omega
    simp only [hodd, hev, ↓reduceIte, hdiv]; omega
  · have hodd2 : (m + 1) % 2 = 1 := by omega
    have hdiv : (m + 1) / 2 = m / 2 - 1 + 1 := by omega
    simp only [hodd, hodd2, ↓reduceIte, hdiv]; omega

theorem roundArrStage_lt_roundWaitStage (g : D3Geom) (m : Nat) (_hm : 1 ≤ m) :
    g.roundArrStage m < g.roundWaitStage m := by
  have hH : g.halfStride = 4 * g.localWorldSize + 8 := g.halfStride_eq
  unfold D3Geom.roundWaitStage D3Geom.roundArrStage D3Geom.stOpenWait D3Geom.stCloseWait
    D3Geom.stOpenArr D3Geom.stCloseArr
  by_cases hodd : m % 2 = 1
  · simp only [hodd, ↓reduceIte]; omega
  · simp only [hodd, ↓reduceIte]
    rw [Nat.add_mul, Nat.one_mul]; omega

private theorem sum_fin_eq_of_le {W m : Nat} {f : Fin W → Nat}
    (hle : ∀ q, f q ≤ m) (hge : m * W ≤ ((List.finRange W).map f).sum) :
    ∀ q, f q = m := by
  have aux : ∀ (l : List (Fin W)), (∀ q ∈ l, f q ≤ m) → m * l.length ≤ (l.map f).sum →
      ∀ q ∈ l, f q = m := by
    intro l
    induction l with
    | nil => intro _ _ _ h; cases h
    | cons a tl ih =>
      intro hle' hge' q hq
      have htl_le : (tl.map f).sum ≤ m * tl.length := by
        have aux2 : ∀ (ys : List (Fin W)), (∀ q ∈ ys, f q ≤ m) → (ys.map f).sum ≤ m * ys.length := by
          intro ys
          induction ys with
          | nil => intro _; simp
          | cons b bs ihb =>
            intro hys
            simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
            have hb := hys b (List.mem_cons_self ..)
            have hbs := ihb (fun x hx => hys x (List.mem_cons_of_mem _ hx))
            omega
        exact aux2 tl (fun x hx => hle' x (List.mem_cons_of_mem _ hx))
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ] at hge'
      have ha : f a ≤ m := hle' a (List.mem_cons_self ..)
      have ha_eq : f a = m := by omega
      have htl_ge : m * tl.length ≤ (tl.map f).sum := by omega
      rcases List.mem_cons.mp hq with rfl | hmem
      · exact ha_eq
      · exact ih (fun x hx => hle' x (List.mem_cons_of_mem _ hx)) htl_ge q hmem
  intro q
  have hlen : (List.finRange W).length = W := List.length_finRange
  exact aux (List.finRange W) (fun x _ => hle x) (by rwa [hlen]) q (List.mem_finRange q)

private theorem sum_fin_ge_of_forall_ge {W m : Nat} {f : Fin W → Nat}
    (hge : ∀ q, m ≤ f q) : m * W ≤ ((List.finRange W).map f).sum := by
  have aux : ∀ (l : List (Fin W)), (∀ q ∈ l, m ≤ f q) → m * l.length ≤ (l.map f).sum := by
    intro l
    induction l with
    | nil => intro _; simp
    | cons a tl ih =>
      intro h
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
      have ha := h a (List.mem_cons_self ..)
      have htl := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
      omega
  simpa [List.length_finRange] using aux (List.finRange W) (fun q _ => hge q)

private theorem sum_fin_update {W : Nat} (f : Fin W → Nat) (r : Fin W) (v : Nat) :
    ((List.finRange W).map (Function.update f r v)).sum + f r =
      ((List.finRange W).map f).sum + v := by
  have aux : ∀ (l : List (Fin W)), l.Nodup → r ∈ l →
      (l.map (Function.update f r v)).sum + f r = (l.map f).sum + v := by
    intro l hnd hmem
    induction l with
    | nil => cases hmem
    | cons a tl ih =>
      rw [List.nodup_cons] at hnd
      simp only [List.map_cons, List.sum_cons]
      by_cases har : a = r
      · subst har
        have htl : tl.map (Function.update f a v) = tl.map f :=
          List.map_congr_left fun x hx =>
            Function.update_of_ne (fun h => by subst h; exact hnd.1 hx) v f
        rw [htl, Function.update_self]; omega
      · have hmem' : r ∈ tl := by
          rcases List.mem_cons.mp hmem with rfl | h'
          · exact absurd rfl har
          · exact h'
        have ih' := ih hnd.2 hmem'
        rw [Function.update_of_ne har]
        omega
  exact aux (List.finRange W) (List.nodup_finRange W) (List.mem_finRange r)

/-! ## 6. Occurrence classification and global run invariant -/

/-- Exact provenance of every occurrence in a reachable history of `d3ReuseLaunch g K w`. -/
inductive OccTag (g : D3Geom) (K : Nat) where
  | zeroFlags (r : Fin g.W) (k : Nat) (hk : k < K)
  | openArr (r : Fin g.W) (k : Nat) (hk : k < K)
  | openWait (r : Fin g.W) (k : Nat) (hk : k < K)
  | preWrite (r : Fin g.W) (k : Nat) (hk : k < K)
  | sendWait (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | sendBump (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | recvWait (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | recvBump (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | postRead (r : Fin g.W) (k : Nat) (hk : k < K)
  | closeArr (r : Fin g.W) (k : Nat) (hk : k < K)
  | closeWait (r : Fin g.W) (k : Nat) (hk : k < K)
  | idle (r : Fin g.W) (st : Nat)

def OccTag.IsMilestone {g : D3Geom} {K : Nat} : OccTag g K → Prop
  | .idle _ _ => False
  | _ => True

def OccTag.toOcc {g : D3Geom} {K : Nat} : OccTag g K → Occurrence
  | .zeroFlags r _ _ =>
    .segment (ctaAgent r) ∅
      { q | q.space = .global r.val ∧ q.region = "signal_pad" ∧ decide (q.offset < g.padZeroLen) = Bool.true }
  | .openArr r _ _ => .issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩
  | .openWait r k _ => .issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩
  | .preWrite r _ _ =>
    .segment (ctaAgent r) ∅
      { q | q.space = .global r.val ∧ q.region = "payload" ∧ decide (q.offset = 0) = Bool.true }
  | .sendWait r _ _ t => .issued (ctaAgent r) (sendCasHead g r t)
  | .sendBump r _ _ t =>
    .issued (ctaAgent r) ⟨ctaAgent r,
      .bump ⟨.word (g.flagCell (g.peerOf r t) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩,
      .noValue⟩
  | .recvWait r _ _ t => .issued (ctaAgent r) (recvCasHead g r t)
  | .recvBump r _ _ t =>
    .issued (ctaAgent r) ⟨ctaAgent r,
      .bump ⟨.word (g.flagCell r t), .set, 0, .atomic .sys .relaxed⟩,
      .noValue⟩
  | .postRead r k _ =>
    .segment (ctaAgent r)
      { q | ∃ t : Fin g.localWorldSize,
          q = payloadCell (g.peerOf r t) ∨ q = g.padSignalCell (g.peerOf r t) }
      { q | q.space = .global r.val ∧ q.region = "obs" ∧
          decide (k * g.localWorldSize ≤ q.offset ∧ q.offset < (k + 1) * g.localWorldSize) = Bool.true }
  | .closeArr r _ _ => .issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩
  | .closeWait r k _ => .issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩
  | .idle r _ => .segment (ctaAgent r) ∅ ∅

/-- Exact half-step stage reached immediately after the step that emitted this tag. -/
def OccTag.stageAfter {g : D3Geom} {K : Nat} : OccTag g K → Nat
  | .zeroFlags _ k _ => g.stZeroDone k
  | .openArr _ k _ => g.stOpenArr k
  | .openWait _ k _ => g.stOpenWait k
  | .preWrite _ k _ => g.stPreWriteDone k
  | .sendWait _ k _ t => g.stSendFired k t
  | .sendBump _ k _ t => g.stSendFired k t
  | .recvWait _ k _ t => g.stRecvFired k t
  | .recvBump _ k _ t => g.stRecvFired k t
  | .postRead _ k _ => g.stPostReadDone k
  | .closeArr _ k _ => g.stCloseArr k
  | .closeWait _ k _ => g.stCloseWait k
  | .idle _ st => st

def OccTag.rankOf {g : D3Geom} {K : Nat} : OccTag g K → Fin g.W
  | .zeroFlags r _ _ | .openArr r _ _ | .openWait r _ _ | .preWrite r _ _
  | .sendWait r _ _ _ | .sendBump r _ _ _ | .recvWait r _ _ _ | .recvBump r _ _ _
  | .postRead r _ _ | .closeArr r _ _ | .closeWait r _ _ | .idle r _ => r

theorem OccTag.toOcc_program? {g : D3Geom} {K : Nat} (tag : OccTag g K) :
    tag.toOcc.program? = some (ctaAgent tag.rankOf) := by
  cases tag <;> rfl

theorem OccTag.toOcc_owner {g : D3Geom} {K : Nat} (tag : OccTag g K) :
    tag.toOcc.owner = ctaAgent tag.rankOf := by
  cases tag <;> rfl

/-- Exact flag cell value invariant at a stage vector `st`. -/
def expectedFlagCell (g : D3Geom) (K : Nat) (σ : DistState) (st : Fin g.W → Nat)
    (d : Fin g.W) (lp : Fin g.localWorldSize) : MemCell :=
  let s := g.peerOf d lp
  if K = 0 ∨ st d < g.stZeroDone 0 then σ.cell (g.flagCell d lp)
  else if ∃ k, k < K ∧ g.stSendFired k (g.localRankOf d) ≤ st s ∧ st d < g.stRecvFired k lp then
    .of .nat 1
  else .of .nat 0

/-- Complete inductive invariant for every reachable configuration of `d3ReuseLaunch g K w`. -/
structure ReuseInv (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (c : Config Nat) : Type where
  stage : Fin g.W → Nat
  stage_le : ∀ r, stage r ≤ 2 * (K * g.launchStride) + 1
  pc_rank : ∀ r, c.pc (ctaAgent r) = cursorOfStage g K r (stage r)
  pc_other : ∀ a, a ∉ peRoster g.W → c.pc a = none
  pending_empty : c.pending = []
  tags : List (OccTag g K)
  tags_eq : c.history = tags.map OccTag.toOcc
  tag_stage : ∀ i (hi : i < tags.length), (tags[i]).stageAfter ≤ stage (tags[i]).rankOf
  tag_mono : ∀ i j (hi : i < tags.length) (hj : j < tags.length), i < j →
    (tags[i]).rankOf = (tags[j]).rankOf →
    (tags[i]).stageAfter ≤ (tags[j]).stageAfter
  has_tag : ∀ (tag : OccTag g K), tag.IsMilestone → tag.stageAfter ≤ stage tag.rankOf →
    ∃ i : Nat, tags[i]? = some tag
  tag_unique : ∀ i j (hi : i < tags.length) (hj : j < tags.length),
    tags[i] = tags[j] → i = j
  arrivals_eq : ∀ r, Trace.arrivals c.trace (ctaAgent r) peBarCounter = stageArrivals g K (stage r)
  bar_count : Counter.value (d3ReuseLaunch g K w).initialCount c.trace peBarCounter =
    ((List.finRange g.W).map (fun r => stageArrivals g K (stage r))).sum
  phase_lock : ∀ m, 1 ≤ m → m ≤ 2 * K →
    (∃ r, g.roundWaitStage m ≤ stage r) → ∀ q, g.roundArrStage m ≤ stage q
  round_arr_lt_wait : ∀ i j (hi : i < tags.length) (hj : j < tags.length) k (hk : k < K) r₁ r₂,
    ((tags[i] = .openArr r₁ k hk ∧ tags[j] = .openWait r₂ k hk) ∨
     (tags[i] = .closeArr r₁ k hk ∧ tags[j] = .closeWait r₂ k hk)) → i < j
  k11_order : ∀ d k (_hk : k < K) (lp : Fin g.localWorldSize),
    g.stRecvFired k lp ≤ stage d → g.stSendFired k (g.localRankOf d) ≤ stage (g.peerOf d lp)
  k11_send_lt_recv : ∀ i j (hi : i < tags.length) (hj : j < tags.length) d k (hk : k < K)
    (lp : Fin g.localWorldSize),
    tags[i] = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) →
    tags[j] = .recvWait d k hk lp → i < j
  recvWait_lt_recvBump : ∀ i j (hi : i < tags.length) (hj : j < tags.length) d k (hk : k < K)
    (lp : Fin g.localWorldSize),
    tags[i] = .recvWait d k hk lp → tags[j] = .recvBump d k hk lp → i < j
  flag_mem : ∀ d lp, c.mem.cell (g.flagCell d lp) = expectedFlagCell g K σ stage d lp
  payload_mem : ∀ r k, k < K →
    g.stPreWriteDone k ≤ stage r →
    (k + 1 < K → stage r < g.stPreWriteDone (k + 1)) →
    c.mem.cell (payloadCell r) = .of .nat (g.payloadVal r k)
  obs_mem : ∀ r t k, k < K → g.stPostReadDone k ≤ stage r →
    c.mem.cell (g.obsCell r t k) = .of .nat (g.payloadVal (g.peerOf r t) k)
  exterior_mem : ∀ q,
    (∀ r : Fin g.W, ¬ (q.space = .global r.val ∧ q.region = ("signal_pad" : RegionName) ∧ q.offset < g.padZeroLen)) →
    (∀ r : Fin g.W, q ≠ payloadCell r) →
    (∀ (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K → q ≠ g.obsCell r t k) →
    c.mem.cell q = σ.cell q
  roster_ok : RosterDiscipline (d3ReuseLaunch g K w) c.trace

/-! ### Helper lemmas for `ReuseInv` -/

private theorem launch_milestones_order (g : D3Geom) (k : Nat) (t : Fin g.localWorldSize) :
    k * g.halfStride < g.stZeroDone k ∧
    g.stZeroDone k < g.stOpenArr k ∧
    g.stOpenArr k < g.stOpenWait k ∧
    g.stOpenWait k < g.stPreWriteDone k ∧
    g.stPreWriteDone k < g.stSendFired k t ∧
    g.stSendFired k t < g.stRecvFired k t ∧
    g.stRecvFired k t < g.stPostReadDone k ∧
    g.stPostReadDone k < g.stCloseArr k ∧
    g.stCloseArr k < g.stCloseWait k := by
  have hH := g.halfStride_eq
  unfold D3Geom.stZeroDone D3Geom.stOpenArr D3Geom.stOpenWait D3Geom.stPreWriteDone
    D3Geom.stSendFired D3Geom.stRecvFired D3Geom.stPostReadDone D3Geom.stCloseArr
    D3Geom.stCloseWait
  rw [Nat.add_mul, Nat.one_mul]
  have := t.isLt
  omega

private theorem stCloseWait_le_mul_halfStride (g : D3Geom) {k₁ k₂ : Nat} (h : k₁ < k₂) :
    g.stCloseWait k₁ ≤ k₂ * g.halfStride :=
  Nat.mul_le_mul_right _ h

private theorem not_inFlight_of_tags {g : D3Geom} {K : Nat} {tags : List (OccTag g K)}
    (p : Addr) : ¬ InFlight ((tags.map OccTag.toOcc).filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have hzero : ((tags.map OccTag.toOcc).filterMap Occurrence.event?).countP
      (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [List.mem_filterMap, List.mem_map] at hx
    rcases hx with ⟨_, ⟨tag, _, rfl⟩, hev⟩
    cases tag <;> simp [OccTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv,
      sendCasHead, recvCasHead] at hev <;> rcases hev with ⟨_, rfl⟩ <;> simp
  omega

private theorem counter_value_append_nonBump {init : Counter → Nat} {tr : Trace}
    {ae : Agent × Event} (hb : ∀ b, ae.2.bump? = some b → b.counter ≠ peBarCounter) :
    Counter.value init (tr ++ [ae]) peBarCounter = Counter.value init tr peBarCounter := by
  unfold Counter.value
  rw [List.foldl_append]
  simp only [List.foldl_cons, List.foldl_nil]
  cases h : ae.2.bump? with
  | none => rfl
  | some b => simp [hb b h]

private theorem counter_value_append_arrive {init : Counter → Nat} {tr : Trace} (a : Agent) :
    Counter.value init (tr ++ [(a, peArriveEv)]) peBarCounter =
      Counter.value init tr peBarCounter + 1 := by
  unfold Counter.value
  rw [List.foldl_append]
  simp [peArriveEv, Event.bump?, SignalOp.apply]

private theorem arrivals_append_nonArrive {tr : Trace} {a : Agent} {ae : Agent × Event}
    (h : ¬ (ae.1 = a ∧ ae.2.bump?.map Bump.counter = some peBarCounter)) :
    Trace.arrivals (tr ++ [ae]) a peBarCounter = Trace.arrivals tr a peBarCounter := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil,
    decide_eq_false h, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]

private theorem arrivals_append_arrive {tr : Trace} (a b : Agent) :
    Trace.arrivals (tr ++ [(b, peArriveEv)]) a peBarCounter =
      if b = a then Trace.arrivals tr a peBarCounter + 1 else Trace.arrivals tr a peBarCounter := by
  by_cases h : b = a
  · subst h; simp [Trace.arrivals, List.countP_append, peArriveEv, Event.bump?]
  · simp [Trace.arrivals, List.countP_append, peArriveEv, Event.bump?, h]

private theorem list_exists_append_last {α : Type} {l : List α} (h : l ≠ []) :
    ∃ p x, l = p ++ [x] := by
  induction l with
  | nil => exact absurd rfl h
  | cons a tl ih =>
    cases tl with
    | nil => exact ⟨[], a, rfl⟩
    | cons b bs =>
      obtain ⟨p, x, heq⟩ := ih (by simp)
      exact ⟨a :: p, x, by simp [heq]⟩

private theorem rosterDiscipline_append_nonBarrier {P : Type} {l : Launch P} {tr : Trace}
    (hr : RosterDiscipline l tr) (ae : Agent × Event)
    (hb : ∀ c, c.IsBarrier → ∀ b, ae.2.bump? = some b → b.counter ≠ c)
    (hw : ∀ c, c.IsBarrier → ∀ cmp n m, ae.2 ≠ .wait c cmp n m) :
    RosterDiscipline l (tr ++ [ae]) := by
  intro pre x post heq c hc
  by_cases hpost : post = []
  · subst hpost
    have hlen : pre.length = tr.length := by
      have := congrArg List.length heq; simp at this; omega
    have hpre : pre = tr := by
      have := congrArg (List.take tr.length) heq; simp [hlen] at this; exact this.symm
    subst hpre
    have hx : x = ae := by simpa using (List.append_cancel_left heq).symm
    subst hx
    exact ⟨fun b hbm hbc => absurd hbc (hb c hc b hbm),
      fun cmp n m _ hweq _ => absurd hweq (hw c hc cmp n m)⟩
  · obtain ⟨post', last, rfl⟩ := list_exists_append_last hpost
    have heq' : tr ++ [ae] = (pre ++ x :: post') ++ [last] := by simpa [List.append_assoc] using heq
    exact hr pre x post' (List.append_inj_left' heq' rfl) c hc

private theorem rosterDiscipline_append_arrive {g : D3Geom} {K : Nat} {w : CellWrites}
    {tr : Trace} (hr : RosterDiscipline (d3ReuseLaunch g K w) tr) (r : Fin g.W)
    (hprev : Trace.arrivals tr (ctaAgent r) peBarCounter = 0 ∨
      ∃ m', (ctaAgent r, .wait peBarCounter .ge
        (Trace.arrivals tr (ctaAgent r) peBarCounter * g.W) m') ∈ tr) :
    RosterDiscipline (d3ReuseLaunch g K w) (tr ++ [(ctaAgent r, peArriveEv)]) := by
  intro pre x post heq c hc
  by_cases hpost : post = []
  · subst hpost
    have hlen : pre.length = tr.length := by
      have := congrArg List.length heq; simp at this; omega
    have hpre : pre = tr := by
      have := congrArg (List.take tr.length) heq; simp [hlen] at this; exact this.symm
    subst hpre
    have hx : x = (ctaAgent r, peArriveEv) := by simpa using (List.append_cancel_left heq).symm
    subst hx
    refine ⟨fun b hbm hbc => ?_, fun cmp n m _ hweq _ => by simp [peArriveEv] at hweq⟩
    simp only [peArriveEv, Event.bump?, Option.some.injEq] at hbm
    subst hbm; subst hbc
    refine ⟨peRoster g.W, .shmem .release, by simp [d3ReuseLaunch], peRoster_nodup g.W,
      rfl, mem_peRoster_iff.mpr ⟨r, rfl⟩, rfl, ?_⟩
    rw [peRoster_length]; exact hprev
  · obtain ⟨post', last, rfl⟩ := list_exists_append_last hpost
    have heq' : tr ++ [(ctaAgent r, peArriveEv)] = (pre ++ x :: post') ++ [last] := by
      simpa [List.append_assoc] using heq
    exact hr pre x post' (List.append_inj_left' heq' rfl) c hc

private theorem rosterDiscipline_append_wait {g : D3Geom} {K : Nat} {w : CellWrites}
    {tr : Trace} (hr : RosterDiscipline (d3ReuseLaunch g K w) tr) (r : Fin g.W) (round : Nat)
    (hpos : 0 < round) (harr : Trace.arrivals tr (ctaAgent r) peBarCounter = round) :
    RosterDiscipline (d3ReuseLaunch g K w) (tr ++ [(ctaAgent r, peWaitEv (round * g.W))]) := by
  intro pre x post heq c hc
  by_cases hpost : post = []
  · subst hpost
    have hlen : pre.length = tr.length := by
      have := congrArg List.length heq; simp at this; omega
    have hpre : pre = tr := by
      have := congrArg (List.take tr.length) heq; simp [hlen] at this; exact this.symm
    subst hpre
    have hx : x = (ctaAgent r, peWaitEv (round * g.W)) := by simpa using (List.append_cancel_left heq).symm
    subst hx
    refine ⟨fun b hbm _ => by simp [peWaitEv, Event.bump?] at hbm, fun cmp n m members hweq hros => ?_⟩
    simp only [peWaitEv, Event.wait.injEq] at hweq
    obtain ⟨rfl, rfl, rfl, rfl⟩ := hweq
    simp only [d3ReuseLaunch, ↓reduceIte, Option.some.injEq] at hros
    subst hros
    refine ⟨mem_peRoster_iff.mpr ⟨r, rfl⟩, rfl, by rw [harr]; exact hpos, ?_⟩
    rw [harr, peRoster_length]
  · obtain ⟨post', last, rfl⟩ := list_exists_append_last hpost
    have heq' : tr ++ [(ctaAgent r, peWaitEv (round * g.W))] = (pre ++ x :: post') ++ [last] := by
      simpa [List.append_assoc] using heq
    exact hr pre x post' (List.append_inj_left' heq' rfl) c hc

private theorem getElem_append_one {α : Type} (xs : List α) (y : α) (i : Nat)
    (hi : i < (xs ++ [y]).length) :
    (xs ++ [y])[i] = if h : i < xs.length then xs[i] else y := by
  by_cases h : i < xs.length
  · rw [dif_pos h, List.getElem_append_left h]
  · rw [dif_neg h]
    have hieq : i = xs.length := by simp at hi; omega
    subst hieq; simp

private theorem getElem_append_two {α : Type} (xs : List α) (y z : α) (i : Nat)
    (hi : i < (xs ++ [y, z]).length) :
    (xs ++ [y, z])[i] =
      if h : i < xs.length then xs[i]
      else if i = xs.length then y
      else z := by
  by_cases h : i < xs.length
  · rw [dif_pos h, List.getElem_append_left h]
  · rw [dif_neg h]
    by_cases heq : i = xs.length
    · subst heq; simp
    · rw [if_neg heq]
      have hieq : i = xs.length + 1 := by simp at hi; omega
      subst hieq; simp

private theorem phase_lock_open {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) {k : Nat} (hk : k < K) {r : Fin g.W}
    (h : g.stOpenWait k ≤ inv.stage r) : ∀ q, g.stOpenArr k ≤ inv.stage q := by
  have hw : g.roundWaitStage (2 * k + 1) = g.stOpenWait k := by
    unfold D3Geom.roundWaitStage; simp [show (2 * k + 1) % 2 = 1 by omega, show (2 * k + 1) / 2 = k by omega]
  have ha : g.roundArrStage (2 * k + 1) = g.stOpenArr k := by
    unfold D3Geom.roundArrStage; simp [show (2 * k + 1) % 2 = 1 by omega, show (2 * k + 1) / 2 = k by omega]
  rw [← ha]
  exact inv.phase_lock (2 * k + 1) (by omega) (by omega) ⟨r, by rwa [hw]⟩

private theorem phase_lock_close {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) {k : Nat} (hk : k < K) {r : Fin g.W}
    (h : g.stCloseWait k ≤ inv.stage r) : ∀ q, g.stCloseArr k ≤ inv.stage q := by
  have hw : g.roundWaitStage (2 * k + 2) = g.stCloseWait k := by
    unfold D3Geom.roundWaitStage; simp
  have ha : g.roundArrStage (2 * k + 2) = g.stCloseArr k := by
    unfold D3Geom.roundArrStage; simp
  rw [← ha]
  exact inv.phase_lock (2 * k + 2) (by omega) (by omega) ⟨r, by rwa [hw]⟩

private theorem expectedFlagCell_at_send {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (s : Fin g.W) (k : Nat) (hk : k < K)
    (t : Fin g.localWorldSize) (hs : inv.stage s = k * g.halfStride + 2 * (2 + t.val) + 1) :
    expectedFlagCell g K σ inv.stage (g.peerOf s t) (g.localRankOf s) = .of .nat 0 := by
  set d := g.peerOf s t
  set lp := g.localRankOf s
  have hpeer : g.peerOf d lp = s := g.peerOf_localRankOf_symm s t
  have hloc : g.localRankOf d = t := g.localRankOf_peerOf s t
  have hH := g.halfStride_eq
  have hopenS : g.stOpenWait k ≤ inv.stage s := by unfold D3Geom.stOpenWait; omega
  have hopenD : g.stOpenArr k ≤ inv.stage d := phase_lock_open inv hk hopenS d
  have hzero0 : ¬ (K = 0 ∨ inv.stage d < g.stZeroDone 0) := by
    unfold D3Geom.stOpenArr at hopenD; unfold D3Geom.stZeroDone; omega
  unfold expectedFlagCell
  rw [hpeer, hloc, if_neg hzero0, if_neg]
  rintro ⟨k', hk', hsendS, hrecvD⟩
  by_cases hlt : k' < k
  · have hcw : g.stCloseWait k' ≤ inv.stage s := by
      have := stCloseWait_le_mul_halfStride g hlt; omega
    have hca : g.stCloseArr k' ≤ inv.stage d := phase_lock_close inv hk' hcw d
    have := (launch_milestones_order g k' lp).2.2.2.2.2.2
    omega
  · by_cases heq : k' = k
    · subst heq; unfold D3Geom.stSendFired at hsendS; omega
    · have hgt : k < k' := by omega
      have h1 : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at h1
      unfold D3Geom.stSendFired at hsendS
      have := t.isLt; omega

private theorem recv_not_yet_at_send {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (s : Fin g.W) (k : Nat) (hk : k < K)
    (t : Fin g.localWorldSize) (hs : inv.stage s = k * g.halfStride + 2 * (2 + t.val) + 1) :
    inv.stage (g.peerOf s t) < g.stRecvFired k (g.localRankOf s) := by
  by_contra hge
  push Not at hge
  have hk11 := inv.k11_order (g.peerOf s t) k hk (g.localRankOf s) hge
  rw [g.localRankOf_peerOf s t, g.peerOf_localRankOf_symm s t] at hk11
  unfold D3Geom.stSendFired at hk11; omega

private theorem send_done_of_flag_one {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (d : Fin g.W) (k : Nat) (hk : k < K)
    (lp : Fin g.localWorldSize)
    (hd : inv.stage d = k * g.halfStride + 2 * (2 + g.localWorldSize + lp.val) + 1)
    (hflag : (c.mem.cell (g.flagCell d lp)).readAs .nat = some 1) :
    g.stSendFired k (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) := by
  have hH := g.halfStride_eq
  rw [inv.flag_mem d lp] at hflag
  unfold expectedFlagCell at hflag
  have hnot0 : ¬ (K = 0 ∨ inv.stage d < g.stZeroDone 0) := by unfold D3Geom.stZeroDone; omega
  rw [if_neg hnot0] at hflag
  split_ifs at hflag with hex
  · obtain ⟨k', hk', hsendS, hrecvD⟩ := hex
    by_cases hlt : k' < k
    · have h1 := stCloseWait_le_mul_halfStride g hlt
      have := (launch_milestones_order g k' lp).2.2.2.2.2.2; omega
    · by_cases heq : k' = k
      · subst heq; exact hsendS
      · have hgt : k < k' := by omega
        have hopenS : g.stOpenWait k' ≤ inv.stage (g.peerOf d lp) := by
          have hord := launch_milestones_order g k' (g.localRankOf d); omega
        have hopenD : g.stOpenArr k' ≤ inv.stage d := phase_lock_open inv hk' hopenS d
        have h1 : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at h1
        unfold D3Geom.stOpenArr at hopenD
        have := lp.isLt; omega
  · simp [MemCell.readAs, MemCell.of] at hflag

private theorem no_active_send_at_zeroFlags {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (d : Fin g.W) (k : Nat) (_hk : k < K)
    (hd : inv.stage d = k * g.halfStride) (lp : Fin g.localWorldSize) :
    ¬ ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
      k * g.halfStride + 1 < g.stRecvFired k' lp := by
  rintro ⟨k', hk', hsendS, hrecvD⟩
  have hH := g.halfStride_eq
  by_cases hlt : k' < k
  · have h1 : (k' + 1) * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, Nat.one_mul] at h1
    unfold D3Geom.stRecvFired at hrecvD
    have := lp.isLt; omega
  · have hge : k ≤ k' := by omega
    have hopenS : g.stOpenWait k' ≤ inv.stage (g.peerOf d lp) := by
      have hord := launch_milestones_order g k' (g.localRankOf d); omega
    have hopenD : g.stOpenArr k' ≤ inv.stage d := phase_lock_open inv hk' hopenS d
    have h1 : k * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hge
    unfold D3Geom.stOpenArr at hopenD; omega

private theorem cursorOfStage_even {g : D3Geom} {K : Nat} {r : Fin g.W} {st : Nat}
    (h : cursorOfStage g K r st = some (.ready pc)) :
    (st < 2 * (K * g.launchStride) ∧ st % 2 = 0 ∧ pc = st / 2) ∨
    (st = 2 * (K * g.launchStride) ∧ pc = K * g.launchStride) := by
  unfold cursorOfStage at h
  by_cases h1 : st < 2 * (K * g.launchStride)
  · rw [if_pos h1] at h
    by_cases h2 : st % 2 = 0
    · rw [if_pos h2] at h
      simp only [Option.some.injEq, Cursor.ready.injEq] at h
      exact Or.inl ⟨h1, h2, h.symm⟩
    · rw [if_neg h2] at h
      exfalso
      have hlt : st / 2 < K * g.launchStride := by omega
      unfold rankProgram at h
      simp only [hlt] at h
      split_ifs at h <;> simp [Next.cursor] at h
  · rw [if_neg h1] at h
    by_cases h3 : st = 2 * (K * g.launchStride)
    · rw [if_pos h3] at h
      simp only [Option.some.injEq, Cursor.ready.injEq] at h
      exact Or.inr ⟨h3, h.symm⟩
    · rw [if_neg h3] at h; cases h

private theorem cursorOfStage_odd {g : D3Geom} {K : Nat} {r : Fin g.W} {st : Nat}
    {hd : Emission} {tl : List Emission} {kCont : List (Option MemCell) → Nat}
    (h : cursorOfStage g K r st = some (.waiting hd tl kCont)) :
    st < 2 * (K * g.launchStride) ∧ st % 2 = 1 ∧
      (rankProgram g K r).next (st / 2) (DistState.single default) = .emitGroup hd tl kCont := by
  unfold cursorOfStage at h
  by_cases h1 : st < 2 * (K * g.launchStride)
  · rw [if_pos h1] at h
    by_cases h2 : st % 2 = 0
    · rw [if_pos h2] at h; cases h
    · rw [if_neg h2] at h
      refine ⟨h1, by omega, ?_⟩
      cases hn : (rankProgram g K r).next (st / 2) (DistState.single default) with
      | finish => rw [hn] at h; simp [Next.cursor] at h
      | emitGroup h' t' k' =>
        rw [hn] at h; simp [Next.cursor] at h
        obtain ⟨rfl, rfl, rfl⟩ := h; rfl
  · rw [if_neg h1] at h
    by_cases h3 : st = 2 * (K * g.launchStride)
    · rw [if_pos h3] at h; cases h
    · rw [if_neg h3] at h; cases h

private theorem stageArrivals_step_even (g : D3Geom) (K : Nat) {st : Nat}
    (heven : st % 2 = 0) : stageArrivals g K (st + 1) = stageArrivals g K st := by
  have hH := g.halfStride_eq
  have hpos := g.halfStride_pos
  have hdm := Nat.div_add_mod st g.halfStride
  have hmod_lt : st % g.halfStride < g.halfStride := Nat.mod_lt st hpos
  have hmod_even : (st % g.halfStride) % 2 = 0 := by
    have hmul : g.halfStride * (st / g.halfStride) = 2 * ((2 * g.localWorldSize + 4) * (st / g.halfStride)) := by
      rw [hH]; rw [← Nat.mul_assoc]; congr 1; omega
    omega
  have hmod_le : st % g.halfStride + 1 < g.halfStride := by omega
  have hdecomp : st + 1 = (st / g.halfStride) * g.halfStride + (st % g.halfStride + 1) := by
    rw [Nat.mul_comm] at hdm; omega
  have hdiv : (st + 1) / g.halfStride = st / g.halfStride := by
    rw [hdecomp, Nat.mul_comm _ g.halfStride, Nat.mul_add_div hpos, Nat.div_eq_of_lt hmod_le, Nat.add_zero]
  have hmod : (st + 1) % g.halfStride = st % g.halfStride + 1 := by
    rw [hdecomp, Nat.mul_comm _ g.halfStride, Nat.mul_add_mod, Nat.mod_eq_of_lt hmod_le]
  unfold stageArrivals
  rw [hdiv, hmod]
  split_ifs <;> omega

/-- Exact `stageArrivals` value when `st = k * halfStride + off` with `off < halfStride` and `k < K`. -/
private theorem stageArrivals_in_launch (g : D3Geom) (K : Nat) {k off : Nat}
    (hk : k < K) (hoff : off < g.halfStride) :
    stageArrivals g K (k * g.halfStride + off) =
      2 * k + (if 2 ≤ off then 1 else 0) + (if 4 * g.localWorldSize + 6 ≤ off then 1 else 0) := by
  have hpos := g.halfStride_pos
  have hdiv : (k * g.halfStride + off) / g.halfStride = k := by
    rw [Nat.mul_comm k g.halfStride, Nat.mul_add_div hpos, Nat.div_eq_of_lt hoff, Nat.add_zero]
  have hmod : (k * g.halfStride + off) % g.halfStride = off := by
    rw [Nat.mul_comm k g.halfStride, Nat.mul_add_mod, Nat.mod_eq_of_lt hoff]
  unfold stageArrivals
  rw [hdiv, hmod, if_pos hk]

/-- Exact `stageArrivals` at `(k + 1) * halfStride` (`stCloseWait k`, for `k < K`). -/
private theorem stageArrivals_at_closeWait (g : D3Geom) (K : Nat) {k : Nat} (hk : k < K) :
    stageArrivals g K ((k + 1) * g.halfStride) = 2 * k + 2 := by
  have hpos := g.halfStride_pos
  have hdiv : ((k + 1) * g.halfStride) / g.halfStride = k + 1 := Nat.mul_div_cancel (k + 1) hpos
  have hmod : ((k + 1) * g.halfStride) % g.halfStride = 0 := Nat.mul_mod_left (k + 1) g.halfStride
  unfold stageArrivals
  rw [hdiv, hmod]
  split_ifs <;> omega

/-- Exact classification of milestone tags with `stageAfter = st`. -/
private theorem milestone_at_stage_eq {g : D3Geom} {K : Nat} {tag : OccTag g K}
    (hm : tag.IsMilestone) {k off : Nat} (hk : k < K) (hoff0 : 0 < off) (hoff : off < g.halfStride)
    (hsa : tag.stageAfter = k * g.halfStride + off) :
    (off = 1 ∧ tag = .zeroFlags tag.rankOf k hk) ∨
    (off = 2 ∧ tag = .openArr tag.rankOf k hk) ∨
    (off = 4 ∧ tag = .openWait tag.rankOf k hk) ∨
    (off = 5 ∧ tag = .preWrite tag.rankOf k hk) ∨
    (∃ t : Fin g.localWorldSize, off = 2 * (2 + t.val) + 2 ∧
      (tag = .sendWait tag.rankOf k hk t ∨ tag = .sendBump tag.rankOf k hk t)) ∨
    (∃ t : Fin g.localWorldSize, off = 2 * (2 + g.localWorldSize + t.val) + 2 ∧
      (tag = .recvWait tag.rankOf k hk t ∨ tag = .recvBump tag.rankOf k hk t)) ∨
    (off = 2 * (2 + 2 * g.localWorldSize) + 1 ∧ tag = .postRead tag.rankOf k hk) ∨
    (off = 2 * (2 + 2 * g.localWorldSize) + 2 ∧ tag = .closeArr tag.rankOf k hk) := by
  have hH := g.halfStride_eq
  have hpos := g.halfStride_pos
  have hdiv_off : ∀ (k' a : Nat), a < g.halfStride →
      k' * g.halfStride + a = k * g.halfStride + off → k' = k ∧ a = off := by
    intro k' a ha heq
    have h1 := congrArg (· / g.halfStride) heq
    have h2 := congrArg (· % g.halfStride) heq
    dsimp only at h1 h2
    rw [Nat.mul_comm k' _, Nat.mul_comm k _, Nat.mul_add_div hpos, Nat.mul_add_div hpos,
        Nat.div_eq_of_lt ha, Nat.div_eq_of_lt hoff, Nat.add_zero, Nat.add_zero] at h1
    rw [Nat.mul_comm k' _, Nat.mul_comm k _, Nat.mul_add_mod, Nat.mul_add_mod,
        Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hoff] at h2
    exact ⟨h1, h2⟩
  cases tag with
  | idle _ _ => exact hm.elim
  | zeroFlags r k' hk' =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' 1 (by omega) hsa
    exact Or.inl ⟨rfl, rfl⟩
  | openArr r k' hk' =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' 2 (by omega) hsa
    exact Or.inr (Or.inl ⟨rfl, rfl⟩)
  | openWait r k' hk' =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' 4 (by omega) hsa
    exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))
  | preWrite r k' hk' =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' 5 (by omega) hsa
    exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩)))
  | sendWait r k' hk' t =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' (2 * (2 + t.val) + 2) (by have := t.isLt; omega) hsa
    have h : ∃ t' : Fin g.localWorldSize, 2 * (2 + t.val) + 2 = 2 * (2 + t'.val) + 2 ∧
        (OccTag.sendWait r k' hk' t = .sendWait r k' hk' t' ∨ OccTag.sendWait r k' hk' t = .sendBump r k' hk' t') :=
      ⟨t, rfl, Or.inl rfl⟩
    simp [OccTag.rankOf, h]
  | sendBump r k' hk' t =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' (2 * (2 + t.val) + 2) (by have := t.isLt; omega) hsa
    have h : ∃ t' : Fin g.localWorldSize, 2 * (2 + t.val) + 2 = 2 * (2 + t'.val) + 2 ∧
        (OccTag.sendBump r k' hk' t = .sendWait r k' hk' t' ∨ OccTag.sendBump r k' hk' t = .sendBump r k' hk' t') :=
      ⟨t, rfl, Or.inr rfl⟩
    simp [OccTag.rankOf, h]
  | recvWait r k' hk' t =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' (2 * (2 + g.localWorldSize + t.val) + 2) (by have := t.isLt; omega) hsa
    have h : ∃ t' : Fin g.localWorldSize, 2 * (2 + g.localWorldSize + t.val) + 2 = 2 * (2 + g.localWorldSize + t'.val) + 2 ∧
        (OccTag.recvWait r k' hk' t = .recvWait r k' hk' t' ∨ OccTag.recvWait r k' hk' t = .recvBump r k' hk' t') :=
      ⟨t, rfl, Or.inl rfl⟩
    simp [OccTag.rankOf, h]
  | recvBump r k' hk' t =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' (2 * (2 + g.localWorldSize + t.val) + 2) (by have := t.isLt; omega) hsa
    have h : ∃ t' : Fin g.localWorldSize, 2 * (2 + g.localWorldSize + t.val) + 2 = 2 * (2 + g.localWorldSize + t'.val) + 2 ∧
        (OccTag.recvBump r k' hk' t = .recvWait r k' hk' t' ∨ OccTag.recvBump r k' hk' t = .recvBump r k' hk' t') :=
      ⟨t, rfl, Or.inr rfl⟩
    simp [OccTag.rankOf, h]
  | postRead r k' hk' =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' (2 * (2 + 2 * g.localWorldSize) + 1) (by omega) hsa
    simp [OccTag.rankOf]
  | closeArr r k' hk' =>
    obtain ⟨rfl, rfl⟩ := hdiv_off k' (2 * (2 + 2 * g.localWorldSize) + 2) (by omega) hsa
    simp [OccTag.rankOf]
  | closeWait r k' hk' =>
    exfalso
    have h2 := congrArg (· % g.halfStride) hsa
    dsimp only [OccTag.stageAfter, D3Geom.stCloseWait] at h2
    rw [Nat.mul_mod_left, Nat.mul_comm k _, Nat.mul_add_mod, Nat.mod_eq_of_lt hoff] at h2
    omega

private theorem milestone_at_closeWait_eq {g : D3Geom} {K : Nat} {tag : OccTag g K}
    (hm : tag.IsMilestone) {k : Nat} (hk : k < K)
    (hsa : tag.stageAfter = (k + 1) * g.halfStride) :
    tag = .closeWait tag.rankOf k hk := by
  have hH := g.halfStride_eq
  have hpos := g.halfStride_pos
  have hmod0 : ∀ (k' a : Nat), 0 < a → a < g.halfStride →
      k' * g.halfStride + a ≠ (k + 1) * g.halfStride := by
    intro k' a ha1 ha2 heq
    have h := congrArg (· % g.halfStride) heq
    dsimp only at h
    rw [Nat.mul_comm k' _, Nat.mul_add_mod, Nat.mod_eq_of_lt ha2, Nat.mul_mod_left] at h
    omega
  cases tag with
  | idle _ _ => exact hm.elim
  | zeroFlags _ k' _ => exact absurd hsa (hmod0 k' 1 (by omega) (by omega))
  | openArr _ k' _ => exact absurd hsa (hmod0 k' 2 (by omega) (by omega))
  | openWait _ k' _ => exact absurd hsa (hmod0 k' 4 (by omega) (by omega))
  | preWrite _ k' _ => exact absurd hsa (hmod0 k' 5 (by omega) (by omega))
  | sendWait _ k' _ t =>
    exact absurd hsa (hmod0 k' (2 * (2 + t.val) + 2) (by omega) (by have := t.isLt; omega))
  | sendBump _ k' _ t =>
    exact absurd hsa (hmod0 k' (2 * (2 + t.val) + 2) (by omega) (by have := t.isLt; omega))
  | recvWait _ k' _ t =>
    exact absurd hsa (hmod0 k' (2 * (2 + g.localWorldSize + t.val) + 2) (by omega) (by have := t.isLt; omega))
  | recvBump _ k' _ t =>
    exact absurd hsa (hmod0 k' (2 * (2 + g.localWorldSize + t.val) + 2) (by omega) (by have := t.isLt; omega))
  | postRead _ k' _ =>
    exact absurd hsa (hmod0 k' (2 * (2 + 2 * g.localWorldSize) + 1) (by omega) (by omega))
  | closeArr _ k' _ =>
    exact absurd hsa (hmod0 k' (2 * (2 + 2 * g.localWorldSize) + 2) (by omega) (by omega))
  | closeWait r k' hk' =>
    have h1 : (k' + 1) * g.halfStride = (k + 1) * g.halfStride := hsa
    have h2 : k' + 1 = k + 1 := Nat.eq_of_mul_eq_mul_right hpos h1
    have hkeq : k' = k := by omega
    subst hkeq; rfl

/-- Initial invariant on `(d3ReuseLaunch g K w).initial σ`. -/
private noncomputable def reuseInv_initial (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    ReuseInv g K w σ ((d3ReuseLaunch g K w).initial σ) where
  stage _ := 0
  stage_le _ := Nat.zero_le _
  pc_rank r := by
    simp only [Launch.initial, d3ReuseLaunch_start_rank, Option.map_some, cursorOfStage]
    by_cases h0 : 0 < 2 * (K * g.launchStride)
    · simp [h0]
    · have : K * g.launchStride = 0 := by omega
      simp [this]
  pc_other a ha := by simp [Launch.initial, d3ReuseLaunch_start_other g K w ha]
  pending_empty := rfl
  tags := []
  tags_eq := rfl
  tag_stage _ hi := absurd hi (Nat.not_lt_zero _)
  tag_mono _ _ hi := absurd hi (Nat.not_lt_zero _)
  has_tag tag hm hsa := by
    exfalso
    cases tag with
    | idle _ _ => exact hm.elim
    | zeroFlags _ k _ => dsimp only [OccTag.stageAfter, D3Geom.stZeroDone] at hsa; omega
    | openArr _ k _ => dsimp only [OccTag.stageAfter, D3Geom.stOpenArr] at hsa; omega
    | openWait _ k _ => dsimp only [OccTag.stageAfter, D3Geom.stOpenWait] at hsa; omega
    | preWrite _ k _ => dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone] at hsa; omega
    | sendWait _ k _ _ => dsimp only [OccTag.stageAfter, D3Geom.stSendFired] at hsa; omega
    | sendBump _ k _ _ => dsimp only [OccTag.stageAfter, D3Geom.stSendFired] at hsa; omega
    | recvWait _ k _ _ => dsimp only [OccTag.stageAfter, D3Geom.stRecvFired] at hsa; omega
    | recvBump _ k _ _ => dsimp only [OccTag.stageAfter, D3Geom.stRecvFired] at hsa; omega
    | postRead _ k _ => dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone] at hsa; omega
    | closeArr _ k _ => dsimp only [OccTag.stageAfter, D3Geom.stCloseArr] at hsa; omega
    | closeWait _ k _ =>
      dsimp only [OccTag.stageAfter, D3Geom.stCloseWait] at hsa
      have hpos : 0 < (k + 1) * g.halfStride := Nat.mul_pos (by omega) g.halfStride_pos
      omega
  tag_unique _ _ hi := absurd hi (Nat.not_lt_zero _)
  arrivals_eq r := by
    simp [Launch.initial, Machine.trace, Trace.arrivals, stageArrivals, Nat.zero_div, Nat.zero_mod]
  bar_count := by
    have h0 : stageArrivals g K 0 = 0 := by
      unfold stageArrivals; simp [Nat.zero_div, Nat.zero_mod]
    have hsum : ((List.finRange g.W).map (fun _ => stageArrivals g K 0)).sum = 0 := by
      have : ∀ (l : List (Fin g.W)), (l.map (fun _ => stageArrivals g K 0)).sum = 0 := by
        intro l; induction l with | nil => rfl | cons _ _ ih => simp [List.map_cons, List.sum_cons, h0]
      exact this _
    rw [hsum]; rfl
  phase_lock m hm1 _ hex := by
    rcases hex with ⟨_, hr⟩
    have hlt := roundArrStage_lt_roundWaitStage g m hm1
    intro q; omega
  round_arr_lt_wait _ _ hi := absurd hi (Nat.not_lt_zero _)
  k11_order _ k _ _ h := by unfold D3Geom.stRecvFired at h; omega
  k11_send_lt_recv _ _ hi := absurd hi (Nat.not_lt_zero _)
  recvWait_lt_recvBump _ _ hi := absurd hi (Nat.not_lt_zero _)
  flag_mem d lp := by simp [Launch.initial, expectedFlagCell, D3Geom.stZeroDone]
  payload_mem _ k _ h := by unfold D3Geom.stPreWriteDone at h; omega
  obs_mem _ _ k _ h := by unfold D3Geom.stPostReadDone at h; omega
  exterior_mem _ _ _ _ := rfl
  roster_ok _ _ _ heq := by simp [Launch.initial, Machine.trace] at heq

/-- Helper: when a rank advances by 1 (`stage' = Function.update inv.stage r (inv.stage r + 1)`)
and appends one tag `newTag` with `newTag.rankOf = r` and `newTag.stageAfter = inv.stage r + 1`. -/
private theorem lift_one_tag {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) (newTag : OccTag g K)
    (hrk : newTag.rankOf = r) (hsa : newTag.stageAfter = inv.stage r + 1)
    (hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
      tag.stageAfter = inv.stage r + 1 → tag = newTag) :
    let stage' := Function.update inv.stage r (inv.stage r + 1)
    let tags' := inv.tags ++ [newTag]
    (∀ i (hi : i < tags'.length), (tags'[i]).stageAfter ≤ stage' (tags'[i]).rankOf) ∧
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length), i < j →
      (tags'[i]).rankOf = (tags'[j]).rankOf → (tags'[i]).stageAfter ≤ (tags'[j]).stageAfter) ∧
    (∀ tag : OccTag g K, tag.IsMilestone → tag.stageAfter ≤ stage' tag.rankOf →
      ∃ i : Nat, tags'[i]? = some tag) ∧
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length), tags'[i] = tags'[j] → i = j) := by
  intro stage' tags'
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i hi
    rw [getElem_append_one inv.tags newTag i hi]
    split_ifs with hlt
    · have h1 := inv.tag_stage i hlt
      by_cases hqr : (inv.tags[i]).rankOf = r
      · rw [hqr] at h1 ⊢; simp only [stage', Function.update_self]; omega
      · simp only [stage', Function.update_of_ne hqr]; exact h1
    · rw [hrk, hsa]; simp [stage']
  · intro i j hi hj hij hsame
    rw [getElem_append_one inv.tags newTag i hi, getElem_append_one inv.tags newTag j hj] at hsame ⊢
    by_cases hjlt : j < inv.tags.length
    · have hilt : i < inv.tags.length := lt_trans hij hjlt
      rw [dif_pos hilt, dif_pos hjlt] at hsame ⊢
      exact inv.tag_mono i j hilt hjlt hij hsame
    · have hjeq : j = inv.tags.length := by simp [tags'] at hj; omega
      have hilt : i < inv.tags.length := by omega
      rw [dif_pos hilt, dif_neg hjlt] at hsame ⊢
      have h1 := inv.tag_stage i hilt
      rw [hsame, hrk] at h1
      rw [hsa]; omega
  · intro tag hm hle
    by_cases htr : tag.rankOf = r
    · rw [htr] at hle; simp only [stage', Function.update_self] at hle
      by_cases hold : tag.stageAfter ≤ inv.stage r
      · obtain ⟨i, hi⟩ := inv.has_tag tag hm (by rwa [htr])
        have hilt : i < inv.tags.length := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
      · have heq : tag.stageAfter = inv.stage r + 1 := by omega
        have hteq : tag = newTag := hcover tag hm htr heq
        subst hteq
        exact ⟨inv.tags.length, by simp [tags']⟩
    · simp only [stage', Function.update_of_ne htr] at hle
      obtain ⟨i, hi⟩ := inv.has_tag tag hm hle
      have hilt : i < inv.tags.length := (List.getElem?_eq_some_iff.mp hi).1
      exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
  · intro i j hi hj heq
    rw [getElem_append_one inv.tags newTag i hi, getElem_append_one inv.tags newTag j hj] at heq
    by_cases hilt : i < inv.tags.length
    · by_cases hjlt : j < inv.tags.length
      · rw [dif_pos hilt, dif_pos hjlt] at heq; exact inv.tag_unique i j hilt hjlt heq
      · rw [dif_pos hilt, dif_neg hjlt] at heq
        have h1 := inv.tag_stage i hilt
        rw [heq, hrk, hsa] at h1; omega
    · by_cases hjlt : j < inv.tags.length
      · rw [dif_neg hilt, dif_pos hjlt] at heq
        have h1 := inv.tag_stage j hjlt
        rw [← heq, hrk, hsa] at h1; omega
      · simp [tags'] at hi hj; omega

/-- Helper: when a rank advances by 1 (`stage' = Function.update inv.stage r (inv.stage r + 1)`)
and appends a 2-event CAS pair `[tagW, tagB]` with `tagW ≠ tagB`, both having `rankOf = r` and
`stageAfter = inv.stage r + 1`. -/
private theorem lift_two_tags {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) (tagW tagB : OccTag g K)
    (hne : tagW ≠ tagB) (hrkW : tagW.rankOf = r) (hrkB : tagB.rankOf = r)
    (hsaW : tagW.stageAfter = inv.stage r + 1) (hsaB : tagB.stageAfter = inv.stage r + 1)
    (hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
      tag.stageAfter = inv.stage r + 1 → tag = tagW ∨ tag = tagB) :
    let stage' := Function.update inv.stage r (inv.stage r + 1)
    let tags' := inv.tags ++ [tagW, tagB]
    (∀ i (hi : i < tags'.length), (tags'[i]).stageAfter ≤ stage' (tags'[i]).rankOf) ∧
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length), i < j →
      (tags'[i]).rankOf = (tags'[j]).rankOf → (tags'[i]).stageAfter ≤ (tags'[j]).stageAfter) ∧
    (∀ tag : OccTag g K, tag.IsMilestone → tag.stageAfter ≤ stage' tag.rankOf →
      ∃ i : Nat, tags'[i]? = some tag) ∧
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length), tags'[i] = tags'[j] → i = j) := by
  intro stage' tags'
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i hi
    rw [getElem_append_two inv.tags tagW tagB i hi]
    split_ifs with hlt heq
    · have h1 := inv.tag_stage i hlt
      by_cases hqr : (inv.tags[i]).rankOf = r
      · rw [hqr] at h1 ⊢; simp only [stage', Function.update_self]; omega
      · simp only [stage', Function.update_of_ne hqr]; exact h1
    · rw [hrkW, hsaW]; simp [stage']
    · rw [hrkB, hsaB]; simp [stage']
  · intro i j hi hj hij hsame
    rw [getElem_append_two inv.tags tagW tagB i hi, getElem_append_two inv.tags tagW tagB j hj] at hsame ⊢
    by_cases hjlt : j < inv.tags.length
    · have hilt : i < inv.tags.length := lt_trans hij hjlt
      rw [dif_pos hilt, dif_pos hjlt] at hsame ⊢
      exact inv.tag_mono i j hilt hjlt hij hsame
    · rw [dif_neg hjlt] at hsame ⊢
      by_cases hilt : i < inv.tags.length
      · rw [dif_pos hilt] at hsame ⊢
        have h1 := inv.tag_stage i hilt
        split_ifs at hsame ⊢ with hjeq
        · rw [hsame, hrkW] at h1; rw [hsaW]; omega
        · rw [hsame, hrkB] at h1; rw [hsaB]; omega
      · rw [dif_neg hilt] at hsame ⊢
        have hieq : i = inv.tags.length := by simp [tags'] at hj; omega
        have hjne : j ≠ inv.tags.length := by omega
        simp [hieq, hjne, hsaW, hsaB]
  · intro tag hm hle
    by_cases htr : tag.rankOf = r
    · rw [htr] at hle; simp only [stage', Function.update_self] at hle
      by_cases hold : tag.stageAfter ≤ inv.stage r
      · obtain ⟨i, hi⟩ := inv.has_tag tag hm (by rwa [htr])
        have hilt : i < inv.tags.length := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
      · have heq : tag.stageAfter = inv.stage r + 1 := by omega
        rcases hcover tag hm htr heq with rfl | rfl
        · exact ⟨inv.tags.length, by simp [tags']⟩
        · exact ⟨inv.tags.length + 1, by simp [tags']⟩
    · simp only [stage', Function.update_of_ne htr] at hle
      obtain ⟨i, hi⟩ := inv.has_tag tag hm hle
      have hilt : i < inv.tags.length := (List.getElem?_eq_some_iff.mp hi).1
      exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
  · intro i j hi hj heq
    rw [getElem_append_two inv.tags tagW tagB i hi, getElem_append_two inv.tags tagW tagB j hj] at heq
    by_cases hilt : i < inv.tags.length
    · by_cases hjlt : j < inv.tags.length
      · rw [dif_pos hilt, dif_pos hjlt] at heq; exact inv.tag_unique i j hilt hjlt heq
      · rw [dif_pos hilt, dif_neg hjlt] at heq
        have h1 := inv.tag_stage i hilt
        split_ifs at heq with hjeq
        · rw [heq, hrkW, hsaW] at h1; omega
        · rw [heq, hrkB, hsaB] at h1; omega
    · by_cases hjlt : j < inv.tags.length
      · rw [dif_neg hilt, dif_pos hjlt] at heq
        have h1 := inv.tag_stage j hjlt
        split_ifs at heq with hieq
        · rw [← heq, hrkW, hsaW] at h1; omega
        · rw [← heq, hrkB, hsaB] at h1; omega
      · rw [dif_neg hilt, dif_neg hjlt] at heq
        simp [tags'] at hi hj
        split_ifs at heq with h1 h2 h3
        · omega
        · exact absurd heq hne
        · exact absurd heq.symm hne
        · omega

/-- Helper: phase-lock stays preserved when a rank advances without crossing any `roundWaitStage m`. -/
private theorem phase_lock_of_no_new_wait {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W)
    (hno : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m) :
    let stage' := Function.update inv.stage r (inv.stage r + 1)
    ∀ m, 1 ≤ m → m ≤ 2 * K → (∃ q, g.roundWaitStage m ≤ stage' q) →
      ∀ q, g.roundArrStage m ≤ stage' q := by
  intro stage' m hm1 hm2 ⟨q₀, hq₀⟩ q
  have hex : ∃ q', g.roundWaitStage m ≤ inv.stage q' := by
    by_cases hqr : q₀ = r
    · subst hqr; simp only [stage', Function.update_self] at hq₀
      have hne := hno m hm1 hm2
      exact ⟨q₀, by omega⟩
    · simp only [stage', Function.update_of_ne hqr] at hq₀
      exact ⟨q₀, hq₀⟩
  have h1 := inv.phase_lock m hm1 hm2 hex q
  by_cases hqr : q = r
  · subst hqr; simp only [stage', Function.update_self]; omega
  · simp only [stage', Function.update_of_ne hqr]; exact h1

/-- Helper: phase-lock preservation when rank `r` crosses `roundWaitStage m₀` (`inv.stage r + 1 = g.roundWaitStage m₀`),
given that `m₀ * W ≤ ∑ stageArrivals`. -/
private theorem phase_lock_at_wait {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {m₀ : Nat}
    (hm₀1 : 1 ≤ m₀) (hm₀2 : m₀ ≤ 2 * K)
    (hstep : inv.stage r + 1 = g.roundWaitStage m₀)
    (hsum : m₀ * g.W ≤ ((List.finRange g.W).map (fun q => stageArrivals g K (inv.stage q))).sum) :
    (∀ q, g.roundArrStage m₀ ≤ inv.stage q) ∧
    (let stage' := Function.update inv.stage r (inv.stage r + 1)
     ∀ m, 1 ≤ m → m ≤ 2 * K → (∃ q, g.roundWaitStage m ≤ stage' q) →
       ∀ q, g.roundArrStage m ≤ stage' q) := by
  have hall_m0 : ∀ q, g.roundArrStage m₀ ≤ inv.stage q := by
    by_cases halready : ∃ q', g.roundWaitStage m₀ ≤ inv.stage q'
    · exact inv.phase_lock m₀ hm₀1 hm₀2 halready
    · push Not at halready
      have hle : ∀ q, stageArrivals g K (inv.stage q) ≤ m₀ := by
        intro q
        by_contra hgt
        push Not at hgt
        have hm1 : m₀ + 1 ≤ 2 * K := by
          have : stageArrivals g K (inv.stage q) ≤ 2 * K := by
            unfold stageArrivals; split_ifs <;> omega
          omega
        have harr := (stageArrivals_ge_iff g K (by omega) hm1 (inv.stage q)).mp hgt
        have hlt := roundWaitStage_lt_next_roundArrStage g m₀ hm₀1
        have := halready q
        omega
      have heq := sum_fin_eq_of_le hle hsum
      intro q
      exact (stageArrivals_ge_iff g K hm₀1 hm₀2 (inv.stage q)).mp (by rw [heq q])
  refine ⟨hall_m0, ?_⟩
  intro stage' m hm1 hm2 ⟨q₀, hq₀⟩ q
  by_cases hmeq : m = m₀
  · subst hmeq
    have h1 := hall_m0 q
    by_cases hqr : q = r
    · subst hqr; simp only [stage', Function.update_self]; omega
    · simp only [stage', Function.update_of_ne hqr]; exact h1
  · have hex : ∃ q', g.roundWaitStage m ≤ inv.stage q' := by
      by_cases hqr : q₀ = r
      · subst hqr; simp only [stage', Function.update_self] at hq₀
        have hne : g.roundWaitStage m₀ ≠ g.roundWaitStage m := by
          intro heqw
          have hH := g.halfStride_eq
          unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait at heqw
          by_cases h1 : m₀ % 2 = 1 <;> by_cases h2 : m % 2 = 1 <;>
            simp only [h1, h2, ↓reduceIte] at heqw
          · have : m₀ / 2 = m / 2 := by
              have h := congrArg (· / g.halfStride) heqw
              dsimp only at h
              rw [Nat.mul_comm (m₀ / 2) _, Nat.mul_comm (m / 2) _,
                  Nat.mul_add_div g.halfStride_pos, Nat.mul_add_div g.halfStride_pos,
                  Nat.div_eq_of_lt (by omega : 4 < g.halfStride)] at h
              omega
            omega
          · have h := congrArg (· % g.halfStride) heqw
            dsimp only at h
            rw [Nat.mul_comm (m₀ / 2) _, Nat.mul_add_mod,
                Nat.mod_eq_of_lt (by omega : 4 < g.halfStride), Nat.mul_mod_left] at h
            omega
          · have h := congrArg (· % g.halfStride) heqw
            dsimp only at h
            rw [Nat.mul_comm (m / 2) _, Nat.mul_add_mod,
                Nat.mod_eq_of_lt (by omega : 4 < g.halfStride), Nat.mul_mod_left] at h
            omega
          · have := Nat.eq_of_mul_eq_mul_right g.halfStride_pos heqw
            omega
        exact ⟨q₀, by omega⟩
      · simp only [stage', Function.update_of_ne hqr] at hq₀
        exact ⟨q₀, hq₀⟩
    have h1 := inv.phase_lock m hm1 hm2 hex q
    by_cases hqr : q = r
    · subst hqr; simp only [stage', Function.update_self]; omega
    · simp only [stage', Function.update_of_ne hqr]; exact h1

/-- Modular non-equality helper: `k * H + a = k' * H + b` is impossible when `a, b < H` and `a ≠ b`. -/
private theorem mul_halfStride_add_ne (g : D3Geom) (k k' a b : Nat)
    (ha : a < g.halfStride) (hb : b < g.halfStride) (hne : a ≠ b)
    (heq : k * g.halfStride + a = k' * g.halfStride + b) : False := by
  have h := congrArg (· % g.halfStride) heq
  dsimp only at h
  rw [Nat.mul_comm k _, Nat.mul_comm k' _, Nat.mul_add_mod, Nat.mul_add_mod,
      Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at h
  exact hne h

/-- Modular non-equality helper: `k * H + a = k' * H` is impossible when `0 < a < H`. -/
private theorem mul_halfStride_add_ne_mul (g : D3Geom) (k k' a : Nat)
    (ha0 : 0 < a) (ha : a < g.halfStride)
    (heq : k * g.halfStride + a = k' * g.halfStride) : False := by
  have h := congrArg (· % g.halfStride) heq
  dsimp only at h
  rw [Nat.mul_comm k _, Nat.mul_add_mod, Nat.mod_eq_of_lt ha, Nat.mul_mod_left] at h
  omega

/-- Modular equality helper: `k * H + a = k' * H + a` with `a < H` implies `k = k'`. -/
private theorem mul_halfStride_add_eq_k (g : D3Geom) (k k' a : Nat)
    (ha : a < g.halfStride) (heq : k * g.halfStride + a = k' * g.halfStride + a) : k = k' := by
  have h := congrArg (· / g.halfStride) heq
  dsimp only at h
  rw [Nat.mul_comm k _, Nat.mul_comm k' _,
      Nat.mul_add_div g.halfStride_pos, Nat.mul_add_div g.halfStride_pos,
      Nat.div_eq_of_lt ha] at h
  omega

/-- Single reusable lemma transferring `k11_order`, `flag_mem`, `payload_mem`, and `obs_mem` when
`mem = c.mem` and `inv.stage r + 1` does not hit any flag/payload/obs milestone. -/
private theorem lift_inert_mem {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W)
    (hnoZ0 : inv.stage r + 1 ≠ g.stZeroDone 0)
    (hnoPre : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPreWriteDone k')
    (hnoSend : ∀ k', k' < K → ∀ t, inv.stage r + 1 ≠ g.stSendFired k' t)
    (hnoRecv : ∀ k', k' < K → ∀ lp, inv.stage r + 1 ≠ g.stRecvFired k' lp)
    (hnoPost : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPostReadDone k') :
    let stage' := Function.update inv.stage r (inv.stage r + 1)
    (∀ d k' (_hk' : k' < K) (lp : Fin g.localWorldSize),
      g.stRecvFired k' lp ≤ stage' d → g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp)) ∧
    (∀ d lp, c.mem.cell (g.flagCell d lp) = expectedFlagCell g K σ stage' d lp) ∧
    (∀ q k', k' < K → g.stPreWriteDone k' ≤ stage' q →
      (k' + 1 < K → stage' q < g.stPreWriteDone (k' + 1)) →
      c.mem.cell (payloadCell q) = .of .nat (g.payloadVal q k')) ∧
    (∀ q t k', k' < K → g.stPostReadDone k' ≤ stage' q →
      c.mem.cell (g.obsCell q t k') = .of .nat (g.payloadVal (g.peerOf q t) k')) := by
  intro stage'
  have hle_back : ∀ (q : Fin g.W) (v : Nat), (q = r → inv.stage r + 1 ≠ v) →
      v ≤ stage' q → v ≤ inv.stage q := by
    intro q v hne hge
    by_cases hqr : q = r
    · subst hqr; simp only [stage', Function.update_self] at hge; have := hne rfl; omega
    · simpa [stage', hqr] using hge
  have hlt_fwd : ∀ (q : Fin g.W) (v : Nat), (q = r → inv.stage r + 1 ≠ v) →
      inv.stage q < v → stage' q < v := by
    intro q v hne hlt
    by_cases hqr : q = r
    · subst hqr; simp only [stage', Function.update_self]; have := hne rfl; omega
    · simpa [stage', hqr] using hlt
  have hge_fwd : ∀ (q : Fin g.W) (v : Nat), v ≤ inv.stage q → v ≤ stage' q := by
    intro q v hge
    by_cases hqr : q = r
    · subst hqr; simp only [stage', Function.update_self]; omega
    · simpa [stage', hqr] using hge
  have hlt_back : ∀ (q : Fin g.W) (v : Nat), stage' q < v → inv.stage q < v := by
    intro q v hlt
    by_cases hqr : q = r
    · subst hqr; simp only [stage', Function.update_self] at hlt; omega
    · simpa [stage', hqr] using hlt
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro d k' hk' lp hge
    exact hge_fwd _ _ (inv.k11_order d k' hk' lp (hle_back d _ (fun _ => hnoRecv k' hk' lp) hge))
  · intro d lp
    rw [inv.flag_mem d lp]
    unfold expectedFlagCell
    have hz : (K = 0 ∨ stage' d < g.stZeroDone 0) ↔ (K = 0 ∨ inv.stage d < g.stZeroDone 0) :=
      ⟨fun h => h.elim Or.inl (fun h' => Or.inr (hlt_back d _ h')),
       fun h => h.elim Or.inl (fun h' => Or.inr (hlt_fwd d _ (fun _ => hnoZ0) h'))⟩
    have hex : (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp) ∧
        stage' d < g.stRecvFired k' lp) ↔
      (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
        inv.stage d < g.stRecvFired k' lp) := by
      constructor <;> rintro ⟨k', hk', h1, h2⟩
      · exact ⟨k', hk', hle_back _ _ (fun _ => hnoSend k' hk' _) h1, hlt_back d _ h2⟩
      · exact ⟨k', hk', hge_fwd _ _ h1, hlt_fwd d _ (fun _ => hnoRecv k' hk' lp) h2⟩
    by_cases h0 : K = 0 ∨ inv.stage d < g.stZeroDone 0
    · rw [if_pos (hz.mpr h0), if_pos h0]
    · rw [if_neg (mt hz.mp h0), if_neg h0]
      by_cases hx : ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
          inv.stage d < g.stRecvFired k' lp
      · rw [if_pos (hex.mpr hx), if_pos hx]
      · rw [if_neg (mt hex.mp hx), if_neg hx]
  · intro q k' hk' hge hlt
    exact inv.payload_mem q k' hk' (hle_back q _ (fun _ => hnoPre k' hk') hge)
      (fun hk1 => hlt_back q _ (hlt hk1))
  · intro q t k' hk' hge
    exact inv.obs_mem q t k' hk' (hle_back q _ (fun _ => hnoPost k' hk') hge)

/-- Single reusable lemma transferring `round_arr_lt_wait`, `k11_send_lt_recv`, and
`recvWait_lt_recvBump` when appending a single tag `newTag` that is not a barrier/K11 event. -/
private theorem lift_one_tag_nonEv_orders {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (newTag : OccTag g K)
    (hnotArr : ∀ r' k' hk', newTag ≠ .openArr r' k' hk' ∧ newTag ≠ .closeArr r' k' hk')
    (hnotSend : ∀ r' k' hk' t', newTag ≠ .sendBump r' k' hk' t')
    (hnotRecvW : ∀ r' k' hk' t', newTag ≠ .recvWait r' k' hk' t') :
    let tags' := inv.tags ++ [newTag]
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length) k' (hk' : k' < K) r₁ r₂,
      ((tags'[i] = .openArr r₁ k' hk' ∧ tags'[j] = .openWait r₂ k' hk') ∨
       (tags'[i] = .closeArr r₁ k' hk' ∧ tags'[j] = .closeWait r₂ k' hk')) → i < j) ∧
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length) d k' (hk' : k' < K) lp,
      tags'[i] = .sendBump (g.peerOf d lp) k' hk' (g.localRankOf d) →
      tags'[j] = .recvWait d k' hk' lp → i < j) ∧
    (∀ i j (hi : i < tags'.length) (hj : j < tags'.length) d k' (hk' : k' < K) lp,
      tags'[i] = .recvWait d k' hk' lp → tags'[j] = .recvBump d k' hk' lp → i < j) := by
  intro tags'
  refine ⟨?_, ?_, ?_⟩
  · intro i j hi hj k' hk' r₁ r₂ hor
    rw [getElem_append_one inv.tags newTag i hi, getElem_append_one inv.tags newTag j hj] at hor
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [dif_pos hilt, dif_pos hjlt] at hor
      exact inv.round_arr_lt_wait i j hilt hjlt k' hk' r₁ r₂ hor
    · omega
    · rw [dif_neg hilt] at hor
      rcases hor with ⟨h, _⟩ | ⟨h, _⟩
      · exact absurd h (hnotArr r₁ k' hk').1
      · exact absurd h (hnotArr r₁ k' hk').2
    · rw [dif_neg hilt] at hor
      rcases hor with ⟨h, _⟩ | ⟨h, _⟩
      · exact absurd h (hnotArr r₁ k' hk').1
      · exact absurd h (hnotArr r₁ k' hk').2
  · intro i j hi hj d k' hk' lp h1 h2
    rw [getElem_append_one inv.tags newTag i hi] at h1
    rw [getElem_append_one inv.tags newTag j hj] at h2
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
      exact inv.k11_send_lt_recv i j hilt hjlt d k' hk' lp h1 h2
    · omega
    · rw [dif_neg hilt] at h1; exact absurd h1 (hnotSend _ _ _ _)
    · rw [dif_neg hilt] at h1; exact absurd h1 (hnotSend _ _ _ _)
  · intro i j hi hj d k' hk' lp h1 h2
    rw [getElem_append_one inv.tags newTag i hi] at h1
    rw [getElem_append_one inv.tags newTag j hj] at h2
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
      exact inv.recvWait_lt_recvBump i j hilt hjlt d k' hk' lp h1 h2
    · omega
    · rw [dif_neg hilt] at h1; exact absurd h1 (hnotRecvW _ _ _ _)
    · rw [dif_neg hilt] at h1; exact absurd h1 (hnotRecvW _ _ _ _)

/-- Helper: `pc_rank` and `pc_other` after `step.fire` with continuation `fun _ => pc0 + 1`. -/
private theorem lift_pc_after_fire {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W)
    (hstlt : inv.stage r < 2 * (K * g.launchStride)) (hodd : inv.stage r % 2 = 1) :
    let stage' := Function.update inv.stage r (inv.stage r + 1)
    let pc' := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1)))
    (∀ q, pc' (ctaAgent q) = cursorOfStage g K q (stage' q)) ∧
    (∀ b, b ∉ peRoster g.W → pc' b = none) := by
  intro stage' pc'
  refine ⟨fun q => ?_, fun b hb => ?_⟩
  · by_cases hqr : q = r
    · subst hqr; simp only [pc', Function.update_self, stage', cursorOfStage]
      by_cases hlt' : inv.stage q + 1 < 2 * (K * g.launchStride)
      · rw [if_pos hlt', if_pos (by omega)]
        congr 2; omega
      · have heq' : inv.stage q + 1 = 2 * (K * g.launchStride) := by omega
        rw [if_neg hlt', if_pos heq']
        congr 2; omega
    · have hne : ctaAgent q ≠ ctaAgent r := fun h => hqr (ctaAgent_inj h)
      simp [pc', stage', hqr, hne, inv.pc_rank q]
  · have hne : b ≠ ctaAgent r := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩)
    dsimp only [pc']; rw [Function.update_of_ne hne]; exact inv.pc_other b hb

/-- Branch 1: regular segment step (`stage r < 2 * (K * S)` and even). -/
private theorem reuseInv_step_seg_regular {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {seg : Segment} {mem : DistState}
    (hstlt : inv.stage r < 2 * (K * g.launchStride)) (heven : inv.stage r % 2 = 0)
    (hseg : seg = (rankProgram g K r).segment (inv.stage r / 2))
    (hrun : seg.run c.mem = some mem) :
    Nonempty (ReuseInv g K w σ
      { c with
        mem := mem
        history := c.history ++ [.segment (ctaAgent r) (seg.reads c.mem) (seg.writes c.mem)]
        pc := Function.update c.pc (ctaAgent r)
          (((d3ReuseLaunch g K w).program (ctaAgent r)).next (inv.stage r / 2) c.mem).cursor }) := by
  have hH := g.halfStride_eq
  have hLpos := g.localWorldSize_pos
  have hSpos := g.launchStride_pos
  set pc0 := inv.stage r / 2
  have hpc_lt : pc0 < K * g.launchStride := by omega
  set k := pc0 / g.launchStride
  set rem := pc0 % g.launchStride
  have hk : k < K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hpc_lt)
  have hrem_lt : rem < g.launchStride := Nat.mod_lt pc0 hSpos
  have hpc_decomp : pc0 = k * g.launchStride + rem := by
    have := Nat.div_add_mod pc0 g.launchStride; rw [Nat.mul_comm] at this; exact this.symm
  have hst_decomp : inv.stage r = k * g.halfStride + 2 * rem := by
    have hmul : 2 * (k * g.launchStride) = k * g.halfStride := by
      unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
    omega
  have hoff_lt : 2 * rem + 1 < g.halfStride := by unfold D3Geom.launchStride at hrem_lt; omega
  let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
  have hstage_eq_arr : ∀ q, stageArrivals g K (stage' q) = stageArrivals g K (inv.stage q) := by
    intro q; by_cases hqr : q = r
    · subst hqr; simp [stage', stageArrivals_step_even g K heven]
    · simp [stage', hqr]
  let newTag : OccTag g K :=
    if rem = 0 then .zeroFlags r k hk
    else if rem = 2 then .preWrite r k hk
    else if rem = 2 + 2 * g.localWorldSize then .postRead r k hk
    else .idle r (inv.stage r + 1)
  have hseg_eq : seg =
      if rem = 0 then zeroFlagsSeg g r
      else if rem = 2 then writePayloadSeg g r k
      else if rem = 2 + 2 * g.localWorldSize then readPeersSeg g r k
      else idleSeg (ctaAgent r) := by
    rw [hseg]; simp [rankProgram, hpc_lt, k, rem]
  have hocc_eq : Occurrence.segment (ctaAgent r) (seg.reads c.mem) (seg.writes c.mem) = newTag.toOcc := by
    rw [hseg_eq]; dsimp only [newTag]; split_ifs <;> rfl
  have hnew_rk : newTag.rankOf = r := by dsimp only [newTag]; split_ifs <;> rfl
  have hnew_sa : newTag.stageAfter = inv.stage r + 1 := by
    dsimp only [newTag]
    split_ifs with h0 h2 hpost
    · dsimp only [OccTag.stageAfter, D3Geom.stZeroDone]; omega
    · dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone]; omega
    · dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone]; omega
    · rfl
  have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
      tag.stageAfter = inv.stage r + 1 → tag = newTag := by
    intro tag hm htrk htsa
    have hcls := milestone_at_stage_eq hm hk (by omega) hoff_lt (by omega)
    dsimp only [newTag]
    rcases hcls with ⟨h1, ht⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, ht⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨h1, ht⟩ | ⟨h1, _⟩
    · rw [if_pos (by omega), ← htrk]; exact ht
    · omega
    · omega
    · rw [if_neg (by omega), if_pos (by omega), ← htrk]; exact ht
    · omega
    · omega
    · rw [if_neg (by omega), if_neg (by omega), if_pos (by omega), ← htrk]; exact ht
    · omega
  obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
    lift_one_tag inv r newTag hnew_rk hnew_sa hcover
  obtain ⟨hround_ord, hk11_ord_hist, hrecv_ord⟩ := lift_one_tag_nonEv_orders inv newTag
    (fun _ _ _ => by dsimp only [newTag]; split_ifs <;> simp)
    (fun _ _ _ _ => by dsimp only [newTag]; split_ifs <;> simp)
    (fun _ _ _ _ => by dsimp only [newTag]; split_ifs <;> simp)
  have hno_wait : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m := by
    intro m _ _ heq
    unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait at heq
    split_ifs at heq
    · exact mul_halfStride_add_ne g k (m / 2) (2 * rem + 1) 4 hoff_lt (by omega) (by omega) (by omega)
    · exact mul_halfStride_add_ne_mul g k (m / 2 - 1 + 1) (2 * rem + 1) (by omega) hoff_lt (by omega)
  have hnoSend : ∀ k', k' < K → ∀ t, inv.stage r + 1 ≠ g.stSendFired k' t := fun k' _ t heq =>
    mul_halfStride_add_ne g k k' (2 * rem + 1) (2 * (2 + t.val) + 2) hoff_lt (by have := t.isLt; omega) (by omega)
      (by unfold D3Geom.stSendFired at heq; omega)
  have hnoRecv : ∀ k', k' < K → ∀ lp, inv.stage r + 1 ≠ g.stRecvFired k' lp := fun k' _ lp heq =>
    mul_halfStride_add_ne g k k' (2 * rem + 1) (2 * (2 + g.localWorldSize + lp.val) + 2) hoff_lt
      (by have := lp.isLt; omega) (by omega) (by unfold D3Geom.stRecvFired at heq; omega)
  have hk11_order' : ∀ d k' (_hk' : k' < K) (lp : Fin g.localWorldSize),
      g.stRecvFired k' lp ≤ stage' d → g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp) := by
    intro d k' hk' lp hge
    have hge' : g.stRecvFired k' lp ≤ inv.stage d := by
      by_cases hdr : d = r
      · subst hdr; simp only [stage', Function.update_self] at hge
        have := hnoRecv k' hk' lp; omega
      · simpa [stage', hdr] using hge
    have h1 := inv.k11_order d k' hk' lp hge'
    by_cases hsr : g.peerOf d lp = r
    · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self]; omega
    · simpa [stage', hsr] using h1
  -- Helper: `expectedFlagCell` unchanged unless `d = r ∧ rem = 0 ∧ k = 0`
  have hexp_same : ∀ d lp, ¬ (d = r ∧ rem = 0 ∧ k = 0) →
      expectedFlagCell g K σ stage' d lp = expectedFlagCell g K σ inv.stage d lp := by
    intro d lp hnot
    unfold expectedFlagCell
    have hz : (K = 0 ∨ stage' d < g.stZeroDone 0) ↔ (K = 0 ∨ inv.stage d < g.stZeroDone 0) := by
      by_cases hdr : d = r
      · subst hdr; simp only [stage', Function.update_self, D3Geom.stZeroDone, Nat.zero_mul]
        constructor
        · intro h; omega
        · intro h
          rcases h with rfl | h
          · exact Or.inl rfl
          · have hk0 : k = 0 := by
              by_contra hne
              have hkpos : 1 ≤ k := Nat.pos_of_ne_zero hne
              have hge1 : 1 * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ hkpos
              rw [Nat.one_mul] at hge1; omega
            exact absurd ⟨rfl, by omega, hk0⟩ hnot
      · simp [stage', hdr]
    have hex : (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp) ∧
        stage' d < g.stRecvFired k' lp) ↔
      (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
        inv.stage d < g.stRecvFired k' lp) := by
      constructor <;> rintro ⟨k', hk', h1, h2⟩ <;> refine ⟨k', hk', ?_, ?_⟩
      · by_cases hsr : g.peerOf d lp = r
        · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self] at h1
          have := hnoSend k' hk' (g.localRankOf d); omega
        · simpa [stage', hsr] using h1
      · by_cases hdr : d = r
        · subst hdr; simp only [stage', Function.update_self] at h2; omega
        · simpa [stage', hdr] using h2
      · by_cases hsr : g.peerOf d lp = r
        · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self]; omega
        · simpa [stage', hsr] using h1
      · by_cases hdr : d = r
        · subst hdr; simp only [stage', Function.update_self]
          have := hnoRecv k' hk' lp; omega
        · simpa [stage', hdr] using h2
    by_cases h0 : K = 0 ∨ inv.stage d < g.stZeroDone 0
    · rw [if_pos (hz.mpr h0), if_pos h0]
    · rw [if_neg (mt hz.mp h0), if_neg h0]
      by_cases hx : ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
          inv.stage d < g.stRecvFired k' lp
      · rw [if_pos (hex.mpr hx), if_pos hx]
      · rw [if_neg (mt hex.mp hx), if_neg hx]
  -- Memory properties split on `rem`
  have hmem_props :
      (∀ d lp, mem.cell (g.flagCell d lp) = expectedFlagCell g K σ stage' d lp) ∧
      (∀ q k', k' < K → g.stPreWriteDone k' ≤ stage' q →
        (k' + 1 < K → stage' q < g.stPreWriteDone (k' + 1)) →
        mem.cell (payloadCell q) = .of .nat (g.payloadVal q k')) ∧
      (∀ q t k', k' < K → g.stPostReadDone k' ≤ stage' q →
        mem.cell (g.obsCell q t k') = .of .nat (g.payloadVal (g.peerOf q t) k')) ∧
      (∀ q, (∀ r' : Fin g.W, ¬ (q.space = .global r'.val ∧ q.region = ("signal_pad" : RegionName) ∧ q.offset < g.padZeroLen)) →
        (∀ r' : Fin g.W, q ≠ payloadCell r') →
        (∀ (r' : Fin g.W) (t : Fin g.localWorldSize) (k' : Nat), k' < K → q ≠ g.obsCell r' t k') →
        mem.cell q = σ.cell q) := by
    rw [hseg_eq] at hrun
    split_ifs at hrun with h0 h2 hpost
    · -- `zeroFlagsSeg` (`rem = 0`)
      simp only [zeroFlagsSeg, plainWriteSeg, Option.some.injEq] at hrun; subst hrun
      have hnoPre : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPreWriteDone k' := fun k' _ heq =>
        mul_halfStride_add_ne g k k' (2 * rem + 1) 5 hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega)
      have hnoPost : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPostReadDone k' := fun k' _ heq =>
        mul_halfStride_add_ne g k k' (2 * rem + 1) (2 * (2 + 2 * g.localWorldSize) + 1) hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPostReadDone at heq; omega)
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro d lp
        rw [plainWriteState_cell r plainRegion_signal_pad]
        by_cases hdr : d = r
        · subst hdr
          rw [if_pos ⟨rfl, rfl, decide_eq_true (g.flagCell_offset_lt_padZeroLen d lp)⟩]
          unfold expectedFlagCell
          rw [if_neg (by
            rintro (rfl | hltz)
            · exact Nat.not_lt_zero _ hk
            · simp only [stage', Function.update_self, D3Geom.stZeroDone, Nat.zero_mul] at hltz; omega)]
          rw [if_neg]
          rintro ⟨k', hk', h1, h2⟩
          have h1' : g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) := by
            by_cases hsr : g.peerOf d lp = d
            · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self] at h1
              have := hnoSend k' hk' (g.localRankOf d); omega
            · simpa [stage', hsr] using h1
          have h2' : k * g.halfStride + 1 < g.stRecvFired k' lp := by
            simp only [stage', Function.update_self] at h2; omega
          exact no_active_send_at_zeroFlags inv d k hk (by omega) lp ⟨k', hk', h1', h2'⟩
        · rw [if_neg (by rintro ⟨hsp, -, -⟩; exact hdr (Fin.ext (Space.global.inj hsp))),
              inv.flag_mem d lp, hexp_same d lp (fun h => hdr h.1)]
      · intro q k' hk' hge hlt
        rw [plainWriteState_cell r plainRegion_signal_pad, if_neg (by intro h; simp [payloadCell] at h)]
        apply inv.payload_mem q k' hk'
        · by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self] at hge
            have := hnoPre k' hk'; omega
          · simpa [stage', hqr] using hge
        · intro hk1; have h := hlt hk1
          by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self] at h; omega
          · simpa [stage', hqr] using h
      · intro q t k' hk' hge
        rw [plainWriteState_cell r plainRegion_signal_pad, if_neg (by intro h; simp [D3Geom.obsCell] at h)]
        apply inv.obs_mem q t k' hk'
        by_cases hqr : q = r
        · subst hqr; simp only [stage', Function.update_self] at hge
          have := hnoPost k' hk'; omega
        · simpa [stage', hqr] using hge
      · intro q h1 h2 h3
        rw [plainWriteState_cell r plainRegion_signal_pad,
            if_neg (by rintro ⟨ha, hb, hc⟩; exact h1 r ⟨ha, hb, of_decide_eq_true hc⟩)]
        exact inv.exterior_mem q h1 h2 h3
    · -- `writePayloadSeg` (`rem = 2`)
      simp only [writePayloadSeg, plainWriteSeg, Option.some.injEq] at hrun; subst hrun
      have hnoPost : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPostReadDone k' := fun k' _ heq =>
        mul_halfStride_add_ne g k k' (2 * rem + 1) (2 * (2 + 2 * g.localWorldSize) + 1) hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPostReadDone at heq; omega)
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro d lp
        rw [plainWriteState_cell r plainRegion_payload, if_neg (by intro h; simp [D3Geom.flagCell] at h),
            inv.flag_mem d lp, hexp_same d lp (by omega)]
      · intro q k' hk' hge hlt
        rw [plainWriteState_cell r plainRegion_payload]
        by_cases hqr : q = r
        · subst hqr; rw [if_pos ⟨rfl, rfl, rfl⟩]
          simp only [stage', Function.update_self] at hge hlt
          have hk'eq : k' = k := by
            by_cases hlt' : k' < k
            · have hstep := hlt (by omega)
              have : (k' + 1) * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ hlt'
              unfold D3Geom.stPreWriteDone at hstep; omega
            · by_cases hgt' : k < k'
              · have : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt'
                rw [Nat.add_mul, Nat.one_mul] at this
                unfold D3Geom.stPreWriteDone at hge; omega
              · omega
          subst hk'eq; rfl
        · rw [if_neg (by rintro ⟨hsp, -, -⟩; exact hqr (Fin.ext (Space.global.inj hsp)))]
          exact inv.payload_mem q k' hk' (by simpa [stage', hqr] using hge)
            (fun hk1 => by simpa [stage', hqr] using hlt hk1)
      · intro q t k' hk' hge
        rw [plainWriteState_cell r plainRegion_payload, if_neg (by intro h; simp [D3Geom.obsCell] at h)]
        apply inv.obs_mem q t k' hk'
        by_cases hqr : q = r
        · subst hqr; simp only [stage', Function.update_self] at hge
          have := hnoPost k' hk'; omega
        · simpa [stage', hqr] using hge
      · intro q h1 h2 h3
        rw [plainWriteState_cell r plainRegion_payload, if_neg (by
          rintro ⟨ha, hb, hc⟩; have hc' := of_decide_eq_true hc
          cases q; dsimp only at ha hb hc'; subst ha; subst hb; subst hc'; exact h2 r rfl)]
        exact inv.exterior_mem q h1 h2 h3
    · -- `readPeersSeg` (`rem = 2 + 2*L`)
      simp only [readPeersSeg, plainWriteSeg, Option.some.injEq] at hrun; subst hrun
      have hnoPre : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPreWriteDone k' := fun k' _ heq =>
        mul_halfStride_add_ne g k k' (2 * rem + 1) 5 hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega)
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro d lp
        rw [plainWriteState_cell r plainRegion_obs, if_neg (by intro h; simp [D3Geom.flagCell] at h),
            inv.flag_mem d lp, hexp_same d lp (by omega)]
      · intro q k' hk' hge hlt
        rw [plainWriteState_cell r plainRegion_obs, if_neg (by intro h; simp [payloadCell] at h)]
        apply inv.payload_mem q k' hk'
        · by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self] at hge
            have := hnoPre k' hk'; omega
          · simpa [stage', hqr] using hge
        · intro hk1; have h := hlt hk1
          by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self] at h; omega
          · simpa [stage', hqr] using h
      · intro q t k' hk' hge
        rw [plainWriteState_cell r plainRegion_obs]
        by_cases hhit : q = r ∧ k' = k
        · obtain ⟨rfl, rfl⟩ := hhit
          have hoff : k * g.localWorldSize ≤ k * g.localWorldSize + t.val ∧
              k * g.localWorldSize + t.val < (k + 1) * g.localWorldSize := by
            rw [Nat.add_mul, Nat.one_mul]; have := t.isLt; omega
          rw [if_pos ⟨rfl, rfl, decide_eq_true hoff⟩]
          dsimp only [D3Geom.obsCell]
          have hsub : k * g.localWorldSize + t.val - k * g.localWorldSize = t.val :=
            Nat.add_sub_cancel_left _ _
          rw [dif_pos (by omega)]
          have hfin : (⟨k * g.localWorldSize + t.val - k * g.localWorldSize, by omega⟩ : Fin g.localWorldSize) = t :=
            Fin.ext hsub
          rw [hfin]
          have hrecvDone : g.stRecvFired k t ≤ inv.stage q := by
            unfold D3Geom.stRecvFired; have := t.isLt; omega
          have hsendPeer := inv.k11_order q k hk t hrecvDone
          have hprePeer : g.stPreWriteDone k ≤ inv.stage (g.peerOf q t) := by
            have := (launch_milestones_order g k (g.localRankOf q)).2.2.2.2.1; omega
          have hnotNext : k + 1 < K → inv.stage (g.peerOf q t) < g.stPreWriteDone (k + 1) := by
            intro hk1; by_contra hgeNext; push Not at hgeNext
            have hcw : g.stCloseWait k ≤ inv.stage (g.peerOf q t) := by
              unfold D3Geom.stPreWriteDone at hgeNext; unfold D3Geom.stCloseWait; omega
            have hca := phase_lock_close inv hk hcw q
            unfold D3Geom.stCloseArr at hca; omega
          exact inv.payload_mem (g.peerOf q t) k hk hprePeer hnotNext
        · have hmiss : ¬ ((g.obsCell q t k').space = .global r.val ∧ (g.obsCell q t k').region = "obs" ∧
              decide (k * g.localWorldSize ≤ (g.obsCell q t k').offset ∧
                (g.obsCell q t k').offset < (k + 1) * g.localWorldSize) = Bool.true) := by
            rintro ⟨hsp, -, hoff⟩
            have hqr : q = r := Fin.ext (Space.global.inj hsp)
            have hkne : k' ≠ k := fun heq => hhit ⟨hqr, heq⟩
            simp only [D3Geom.obsCell, decide_eq_true_eq] at hoff
            have hmul : (k + 1) * g.localWorldSize = k * g.localWorldSize + g.localWorldSize := by
              rw [Nat.add_mul, Nat.one_mul]
            have := t.isLt
            by_cases hlt' : k' < k
            · have : (k' + 1) * g.localWorldSize ≤ k * g.localWorldSize := Nat.mul_le_mul_right _ hlt'
              rw [Nat.add_mul, Nat.one_mul] at this; omega
            · have : (k + 1) * g.localWorldSize ≤ k' * g.localWorldSize := Nat.mul_le_mul_right _ (by omega)
              omega
          rw [if_neg hmiss]
          apply inv.obs_mem q t k' hk'
          by_cases hqr : q = r
          · subst hqr; have hkne : k' ≠ k := fun heq => hhit ⟨rfl, heq⟩
            simp only [stage', Function.update_self] at hge
            have hne : inv.stage q + 1 ≠ g.stPostReadDone k' := by
              intro heq; unfold D3Geom.stPostReadDone at heq
              exact hkne (mul_halfStride_add_eq_k g k k' (2 * (2 + 2 * g.localWorldSize) + 1)
                (by omega) (by omega)).symm
            omega
          · simpa [stage', hqr] using hge
      · intro q h1 h2 h3
        rw [plainWriteState_cell r plainRegion_obs, if_neg (by
          rintro ⟨ha, hb, hc⟩; have hc' := of_decide_eq_true hc
          have hlt : q.offset - k * g.localWorldSize < g.localWorldSize := by
            rw [Nat.add_mul, Nat.one_mul] at hc'; omega
          apply h3 r ⟨q.offset - k * g.localWorldSize, hlt⟩ k hk
          cases q; dsimp only [D3Geom.obsCell] at ha hb hc' ⊢
          subst ha; subst hb; congr 1; omega)]
        exact inv.exterior_mem q h1 h2 h3
    · -- idle segment
      simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
      have hin := lift_inert_mem inv r
        (fun heq => mul_halfStride_add_ne g k 0 (2 * rem + 1) 1 hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stZeroDone at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' (2 * rem + 1) 5 hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega))
        hnoSend hnoRecv
        (fun k' _ heq => mul_halfStride_add_ne g k k' (2 * rem + 1) (2 * (2 + 2 * g.localWorldSize) + 1) hoff_lt
          (by omega) (by omega) (by unfold D3Geom.stPostReadDone at heq; omega))
      exact ⟨hin.2.1, hin.2.2.1, hin.2.2.2, inv.exterior_mem⟩
  have htrace_eq : (c.history ++ [Occurrence.segment (ctaAgent r) (seg.reads c.mem) (seg.writes c.mem)]).filterMap
      Occurrence.event? = c.toMachine.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  exact ⟨{
    stage := stage'
    stage_le := fun q => by
      by_cases hqr : q = r
      · subst hqr; simp only [stage', Function.update_self]; omega
      · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
    pc_rank := fun q => by
      by_cases hqr : q = r
      · subst hqr
        simp only [Function.update_self, stage', d3ReuseLaunch_program_rank, cursorOfStage]
        rw [if_pos (by omega), if_neg (by omega)]
        have hdiv : (inv.stage q + 1) / 2 = pc0 := by omega
        rw [hdiv]; rfl
      · have hne : ctaAgent q ≠ ctaAgent r := fun h => hqr (ctaAgent_inj h)
        simp [stage', hqr, hne, inv.pc_rank q]
    pc_other := fun b hb => by
      have hne : b ≠ ctaAgent r := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩)
      dsimp only; rw [Function.update_of_ne hne]; exact inv.pc_other b hb
    pending_empty := inv.pending_empty
    tags := inv.tags ++ [newTag]
    tags_eq := by simp [inv.tags_eq, hocc_eq]
    tag_stage := htag_stage
    tag_mono := htag_mono
    has_tag := hhas_tag
    tag_unique := htag_unique
    arrivals_eq := fun q => by
      change Trace.arrivals ((c.history ++ [_]).filterMap Occurrence.event?) _ _ = _
      rw [htrace_eq, hstage_eq_arr q]; exact inv.arrivals_eq q
    bar_count := by
      change Counter.value _ ((c.history ++ [_]).filterMap Occurrence.event?) _ = _
      rw [htrace_eq, inv.bar_count]
      congr 1; exact List.map_congr_left fun q _ => (hstage_eq_arr q).symm
    phase_lock := phase_lock_of_no_new_wait inv r hno_wait
    round_arr_lt_wait := hround_ord
    k11_order := hk11_order'
    k11_send_lt_recv := hk11_ord_hist
    recvWait_lt_recvBump := hrecv_ord
    flag_mem := hmem_props.1
    payload_mem := hmem_props.2.1
    obs_mem := hmem_props.2.2.1
    exterior_mem := hmem_props.2.2.2
    roster_ok := by
      change RosterDiscipline _ ((c.history ++ [_]).filterMap Occurrence.event?)
      rw [htrace_eq]; exact inv.roster_ok }⟩

/-- Branch 2: terminal segment step (`stage r = 2 * (K * S)` → `2 * (K * S) + 1`). -/
private theorem reuseInv_step_seg_done {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {seg : Segment} {mem : DistState}
    (hsteq : inv.stage r = 2 * (K * g.launchStride))
    (hseg : seg = (rankProgram g K r).segment (K * g.launchStride))
    (hrun : seg.run c.mem = some mem) :
    Nonempty (ReuseInv g K w σ
      { c with
        mem := mem
        history := c.history ++ [.segment (ctaAgent r) (seg.reads c.mem) (seg.writes c.mem)]
        pc := Function.update c.pc (ctaAgent r)
          (((d3ReuseLaunch g K w).program (ctaAgent r)).next (K * g.launchStride) c.mem).cursor }) := by
  have hH := g.halfStride_eq
  have hseg_idle : seg = idleSeg (ctaAgent r) := by rw [hseg]; simp [rankProgram]
  rw [hseg_idle] at hrun; simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
  let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
  have hmulK : 2 * (K * g.launchStride) = K * g.halfStride := by
    unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
  have hstage_eq_arr : ∀ q, stageArrivals g K (stage' q) = stageArrivals g K (inv.stage q) := by
    intro q; by_cases hqr : q = r
    · subst hqr; simp [stage', stageArrivals_step_even g K (by omega : inv.stage q % 2 = 0)]
    · simp [stage', hqr]
  have hlt_all : ∀ (tag : OccTag g K), tag.IsMilestone → tag.stageAfter ≤ K * g.halfStride := by
    intro tag hm
    cases tag with
    | idle _ _ => exact hm.elim
    | zeroFlags _ k hk =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stZeroDone]; omega
    | openArr _ k hk =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stOpenArr]; omega
    | openWait _ k hk =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait]; omega
    | preWrite _ k hk =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone]; omega
    | sendWait _ k hk t =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stSendFired]; have := t.isLt; omega
    | sendBump _ k hk t =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stSendFired]; have := t.isLt; omega
    | recvWait _ k hk t =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired]; have := t.isLt; omega
    | recvBump _ k hk t =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired]; have := t.isLt; omega
    | postRead _ k hk =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone]; omega
    | closeArr _ k hk =>
      have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
      rw [Nat.add_mul, Nat.one_mul] at this; dsimp only [OccTag.stageAfter, D3Geom.stCloseArr]; omega
    | closeWait _ k hk =>
      dsimp only [OccTag.stageAfter, D3Geom.stCloseWait]; exact Nat.mul_le_mul_right _ hk
  obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
    lift_one_tag inv r (.idle r (inv.stage r + 1)) rfl rfl
      (fun tag hm _ htsa => absurd (hlt_all tag hm) (by omega))
  obtain ⟨hround_ord, hk11_ord_hist, hrecv_ord⟩ := lift_one_tag_nonEv_orders inv (.idle r (inv.stage r + 1))
    (fun _ _ _ => ⟨by simp, by simp⟩) (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp)
  have hno_wait : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m := by
    intro m _ hm2 heq
    have : g.roundWaitStage m ≤ K * g.halfStride := by
      unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait
      split_ifs with hodd
      · have : (m / 2 + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · exact Nat.mul_le_mul_right _ (by omega)
    omega
  have hin : (∀ d k' (_hk' : k' < K) (lp : Fin g.localWorldSize),
      g.stRecvFired k' lp ≤ stage' d → g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp)) ∧
    (∀ d lp, c.mem.cell (g.flagCell d lp) = expectedFlagCell g K σ stage' d lp) ∧
    (∀ q k', k' < K → g.stPreWriteDone k' ≤ stage' q →
      (k' + 1 < K → stage' q < g.stPreWriteDone (k' + 1)) →
      c.mem.cell (payloadCell q) = .of .nat (g.payloadVal q k')) ∧
    (∀ q t k', k' < K → g.stPostReadDone k' ≤ stage' q →
      c.mem.cell (g.obsCell q t k') = .of .nat (g.payloadVal (g.peerOf q t) k')) := by
    by_cases hK0 : K = 0
    · subst hK0
      refine ⟨fun _ _ hk' => absurd hk' (Nat.not_lt_zero _),
        fun d lp => by rw [inv.flag_mem d lp]; simp [expectedFlagCell],
        fun _ _ hk' => absurd hk' (Nat.not_lt_zero _),
        fun _ _ _ hk' => absurd hk' (Nat.not_lt_zero _)⟩
    · have hKpos : 0 < K := by omega
      have hnoZ0 : inv.stage r + 1 ≠ g.stZeroDone 0 := by
        have := hlt_all (.zeroFlags r 0 hKpos) trivial
        dsimp only [OccTag.stageAfter] at this; omega
      exact lift_inert_mem inv r hnoZ0
        (fun k' hk' heq => by have := hlt_all (.preWrite r k' hk') trivial; dsimp only [OccTag.stageAfter] at this; omega)
        (fun k' hk' t heq => by have := hlt_all (.sendBump r k' hk' t) trivial; dsimp only [OccTag.stageAfter] at this; omega)
        (fun k' hk' lp heq => by have := hlt_all (.recvWait r k' hk' lp) trivial; dsimp only [OccTag.stageAfter] at this; omega)
        (fun k' hk' heq => by have := hlt_all (.postRead r k' hk') trivial; dsimp only [OccTag.stageAfter] at this; omega)
  have htrace_eq : (c.history ++ [Occurrence.segment (ctaAgent r) (seg.reads c.mem) (seg.writes c.mem)]).filterMap
      Occurrence.event? = c.toMachine.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hnext_fin : ((d3ReuseLaunch g K w).program (ctaAgent r)).next (K * g.launchStride) c.mem = .finish := by
    simp [d3ReuseLaunch_program_rank, rankProgram]
  exact ⟨{
    stage := stage'
    stage_le := fun q => by
      by_cases hqr : q = r
      · subst hqr; simp only [stage', Function.update_self]; omega
      · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
    pc_rank := fun q => by
      by_cases hqr : q = r
      · subst hqr; rw [hnext_fin]; simp only [Function.update_self, Next.cursor, stage', cursorOfStage]
        rw [if_neg (by omega), if_neg (by omega)]
      · have hne : ctaAgent q ≠ ctaAgent r := fun h => hqr (ctaAgent_inj h)
        simp [stage', hqr, hne, inv.pc_rank q]
    pc_other := fun b hb => by
      have hne : b ≠ ctaAgent r := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩)
      dsimp only; rw [Function.update_of_ne hne]; exact inv.pc_other b hb
    pending_empty := inv.pending_empty
    tags := inv.tags ++ [.idle r (inv.stage r + 1)]
    tags_eq := by rw [hseg_idle]; simp [inv.tags_eq, idleSeg, OccTag.toOcc]
    tag_stage := htag_stage
    tag_mono := htag_mono
    has_tag := hhas_tag
    tag_unique := htag_unique
    arrivals_eq := fun q => by
      change Trace.arrivals ((c.history ++ [_]).filterMap Occurrence.event?) _ _ = _
      rw [htrace_eq, hstage_eq_arr q]; exact inv.arrivals_eq q
    bar_count := by
      change Counter.value _ ((c.history ++ [_]).filterMap Occurrence.event?) _ = _
      rw [htrace_eq, inv.bar_count]
      congr 1; exact List.map_congr_left fun q _ => (hstage_eq_arr q).symm
    phase_lock := phase_lock_of_no_new_wait inv r hno_wait
    round_arr_lt_wait := hround_ord
    k11_order := hin.1
    k11_send_lt_recv := hk11_ord_hist
    recvWait_lt_recvBump := hrecv_ord
    flag_mem := hin.2.1
    payload_mem := hin.2.2.1
    obs_mem := hin.2.2.2
    exterior_mem := inv.exterior_mem
    roster_ok := by
      change RosterDiscipline _ ((c.history ++ [_]).filterMap Occurrence.event?)
      rw [htrace_eq]; exact inv.roster_ok }⟩
/-- Branch 3: fire `openArr` (`rem = 0`, `stage r = k * H + 1` → `k * H + 2`). -/
private theorem reuseInv_step_openArr {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {k : Nat} (hk : k < K)
    {final : Machine} {vals : List (Option MemCell)}
    (hstlt : inv.stage r < 2 * (K * g.launchStride))
    (hst : inv.stage r = k * g.halfStride + 1)
    (hfg : FireGroup (d3ReuseLaunch g K w) (ctaAgent r) c.toMachine
      [⟨ctaAgent r, peArriveEv, .noValue⟩] final vals) :
    Nonempty (ReuseInv g K w σ
      { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1))) }) := by
  have hH := g.halfStride_eq
  have hmulEven : (k * g.halfStride) % 2 = 0 := by unfold D3Geom.halfStride; rw [Nat.mul_left_comm]; omega
  cases hfg with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | bump _ _ old _ =>
      have hmem_eq : bumpMem (d3ReuseLaunch g K w).cells c.mem
          ⟨peBarCounter, .add, 1, .shmem .release⟩ old = c.mem := rfl
      let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
      obtain ⟨hpc_rank', hpc_other'⟩ := lift_pc_after_fire inv r hstlt (by omega)
      have hnew_sa : (OccTag.openArr r k hk).stageAfter = inv.stage r + 1 := by
        dsimp only [OccTag.stageAfter, D3Geom.stOpenArr]; omega
      have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
          tag.stageAfter = inv.stage r + 1 → tag = .openArr r k hk := by
        intro tag hm htrk htsa
        have hcls := milestone_at_stage_eq hm hk (by omega) (by omega : 2 < g.halfStride) (by omega)
        rcases hcls with ⟨h1, _⟩ | ⟨_, ht⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
        · omega
        · rw [← htrk]; exact ht
        · omega
        · omega
        · omega
        · omega
        · omega
        · omega
      obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
        lift_one_tag inv r (.openArr r k hk) rfl hnew_sa hcover
      have harr_before : stageArrivals g K (inv.stage r) = 2 * k := by
        rw [hst, stageArrivals_in_launch g K hk (off := 1) (by omega)]; simp
      have harr_after : stageArrivals g K (inv.stage r + 1) = 2 * k + 1 := by
        rw [show inv.stage r + 1 = k * g.halfStride + 2 by omega,
            stageArrivals_in_launch g K hk (off := 2) (by omega)]; simp
      have htrace_eq : (c.history ++ [Occurrence.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩]).filterMap
          Occurrence.event? = c.toMachine.trace ++ [(ctaAgent r, peArriveEv)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hsum_new : ((List.finRange g.W).map (fun q => stageArrivals g K (stage' q))).sum =
          ((List.finRange g.W).map (fun q => stageArrivals g K (inv.stage q))).sum + 1 := by
        have hf : (fun q => stageArrivals g K (stage' q)) =
            Function.update (fun q => stageArrivals g K (inv.stage q)) r (2 * k + 1) := by
          funext q; by_cases hqr : q = r
          · subst hqr; simp [stage', harr_after]
          · simp [stage', hqr]
        rw [hf]
        have hupd := sum_fin_update (fun q => stageArrivals g K (inv.stage q)) r (2 * k + 1)
        omega
      have hprev_wait : Trace.arrivals c.toMachine.trace (ctaAgent r) peBarCounter = 0 ∨
          ∃ m', (ctaAgent r, .wait peBarCounter .ge
            (Trace.arrivals c.toMachine.trace (ctaAgent r) peBarCounter * g.W) m') ∈ c.toMachine.trace := by
        rw [inv.arrivals_eq r, harr_before]
        cases k with
        | zero => exact Or.inl rfl
        | succ k0 =>
          right
          have hcw : g.stCloseWait k0 ≤ inv.stage r := by unfold D3Geom.stCloseWait; omega
          obtain ⟨idx, hidx⟩ := inv.has_tag (.closeWait r k0 (by omega)) trivial hcw
          refine ⟨.shmem .acquire, ?_⟩
          have hmem : Occurrence.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k0 + 2) * g.W), .noValue⟩ ∈ c.history := by
            rw [inv.tags_eq]
            exact List.mem_map.mpr ⟨.closeWait r k0 (by omega), List.mem_of_getElem? hidx, rfl⟩
          exact List.mem_filterMap.mpr ⟨_, hmem, by
            simp [Occurrence.event?, peWaitEv, show 2 * (k0 + 1) = 2 * k0 + 2 by omega]⟩
      have hno_wait : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m := by
        intro m _ _ heq
        unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait at heq
        split_ifs at heq
        · exact mul_halfStride_add_ne g k (m / 2) 2 4 (by omega) (by omega) (by omega) (by omega)
        · exact mul_halfStride_add_ne_mul g k (m / 2 - 1 + 1) 2 (by omega) (by omega) (by omega)
      have hin := lift_inert_mem inv r
        (fun heq => mul_halfStride_add_ne g k 0 2 1 (by omega) (by omega) (by omega)
          (by unfold D3Geom.stZeroDone at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' 2 5 (by omega) (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega))
        (fun k' _ t heq => mul_halfStride_add_ne g k k' 2 (2 * (2 + t.val) + 2) (by omega)
          (by have := t.isLt; omega) (by omega) (by unfold D3Geom.stSendFired at heq; omega))
        (fun k' _ lp heq => mul_halfStride_add_ne g k k' 2 (2 * (2 + g.localWorldSize + lp.val) + 2) (by omega)
          (by have := lp.isLt; omega) (by omega) (by unfold D3Geom.stRecvFired at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' 2 (2 * (2 + 2 * g.localWorldSize) + 1) (by omega)
          (by omega) (by omega) (by unfold D3Geom.stPostReadDone at heq; omega))
      exact ⟨{
        stage := stage'
        stage_le := fun q => by
          by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self]; omega
          · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
        pc_rank := hpc_rank'
        pc_other := hpc_other'
        pending_empty := inv.pending_empty
        tags := inv.tags ++ [.openArr r k hk]
        tags_eq := by simp [inv.tags_eq, OccTag.toOcc]
        tag_stage := htag_stage
        tag_mono := htag_mono
        has_tag := hhas_tag
        tag_unique := htag_unique
        arrivals_eq := fun q => by
          change Trace.arrivals ((c.history ++ [_]).filterMap Occurrence.event?) _ _ = _
          rw [htrace_eq, arrivals_append_arrive]
          by_cases hqr : q = r
          · subst hqr; simp [stage', inv.arrivals_eq q, harr_before, harr_after]
          · have hne : ctaAgent r ≠ ctaAgent q := fun h => hqr (ctaAgent_inj h).symm
            simp [stage', hqr, hne, inv.arrivals_eq q]
        bar_count := by
          change Counter.value _ ((c.history ++ [_]).filterMap Occurrence.event?) _ = _
          rw [htrace_eq, counter_value_append_arrive, inv.bar_count, hsum_new]
        phase_lock := phase_lock_of_no_new_wait inv r hno_wait
        round_arr_lt_wait := fun i j hi hj k' hk' r₁ r₂ hor => by
          rw [getElem_append_one inv.tags _ i hi, getElem_append_one inv.tags _ j hj] at hor
          by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
          · rw [dif_pos hilt, dif_pos hjlt] at hor
            exact inv.round_arr_lt_wait i j hilt hjlt k' hk' r₁ r₂ hor
          · omega
          · rw [dif_neg hilt, dif_pos hjlt] at hor
            rcases hor with ⟨h1, h2⟩ | ⟨h1, _⟩
            · cases h1
              have hstj := inv.tag_stage j hjlt; rw [h2] at hstj
              have hpl := phase_lock_open inv hk' hstj r
              unfold D3Geom.stOpenArr at hpl; omega
            · cases h1
          · rw [dif_neg hilt, dif_neg hjlt] at hor
            rcases hor with ⟨_, h2⟩ | ⟨h1, _⟩
            · cases h2
            · cases h1
        k11_order := hin.1
        k11_send_lt_recv := fun i j hi hj d k' hk' lp h1 h2 => by
          rw [getElem_append_one inv.tags _ i hi] at h1; rw [getElem_append_one inv.tags _ j hj] at h2
          by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
          · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
            exact inv.k11_send_lt_recv i j hilt hjlt d k' hk' lp h1 h2
          · omega
          · rw [dif_neg hilt] at h1; cases h1
          · rw [dif_neg hilt] at h1; cases h1
        recvWait_lt_recvBump := fun i j hi hj d k' hk' lp h1 h2 => by
          rw [getElem_append_one inv.tags _ i hi] at h1; rw [getElem_append_one inv.tags _ j hj] at h2
          by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
          · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
            exact inv.recvWait_lt_recvBump i j hilt hjlt d k' hk' lp h1 h2
          · omega
          · rw [dif_neg hilt] at h1; cases h1
          · rw [dif_neg hilt] at h1; cases h1
        flag_mem := fun d lp => by rw [hmem_eq]; exact hin.2.1 d lp
        payload_mem := fun q k' hk' hge hlt => by rw [hmem_eq]; exact hin.2.2.1 q k' hk' hge hlt
        obs_mem := fun q t k' hk' hge => by rw [hmem_eq]; exact hin.2.2.2 q t k' hk' hge
        exterior_mem := fun q h1 h2 h3 => by rw [hmem_eq]; exact inv.exterior_mem q h1 h2 h3
        roster_ok := by
          change RosterDiscipline _ ((c.history ++ [_]).filterMap Occurrence.event?)
          rw [htrace_eq]
          exact rosterDiscipline_append_arrive inv.roster_ok r hprev_wait }⟩

/-- Branch 4: fire `openWait` (`rem = 1`, `stage r = k * H + 3` → `k * H + 4`). -/
private theorem reuseInv_step_openWait {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {k : Nat} (hk : k < K)
    {final : Machine} {vals : List (Option MemCell)}
    (hstlt : inv.stage r < 2 * (K * g.launchStride))
    (hst : inv.stage r = k * g.halfStride + 3)
    (hfg : FireGroup (d3ReuseLaunch g K w) (ctaAgent r) c.toMachine
      [⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩] final vals) :
    Nonempty (ReuseInv g K w σ
      { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1))) }) := by
  have hH := g.halfStride_eq
  have hmulEven : (k * g.halfStride) % 2 = 0 := by unfold D3Geom.halfStride; rw [Nat.mul_left_comm]; omega
  cases hfg with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | wait _ _ _ _ _ old hread hen =>
      have hbar_ge : (2 * k + 1) * g.W ≤
          ((List.finRange g.W).map (fun q => stageArrivals g K (inv.stage q))).sum := by
        simp only [Machine.count?, peBarCounter, Option.some.injEq] at hread
        have hbc := inv.bar_count; unfold peBarCounter at hbc
        rw [← hread, hbc] at hen; exact hen
      have hstep_w : inv.stage r + 1 = g.roundWaitStage (2 * k + 1) := by
        unfold D3Geom.roundWaitStage D3Geom.stOpenWait
        simp [show (2 * k + 1) % 2 = 1 by omega, show (2 * k + 1) / 2 = k by omega]; omega
      obtain ⟨_, hphase'⟩ := phase_lock_at_wait inv r (by omega) (by omega) hstep_w hbar_ge
      let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
      obtain ⟨hpc_rank', hpc_other'⟩ := lift_pc_after_fire inv r hstlt (by omega)
      have hnew_sa : (OccTag.openWait r k hk).stageAfter = inv.stage r + 1 := by
        dsimp only [OccTag.stageAfter, D3Geom.stOpenWait]; omega
      have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
          tag.stageAfter = inv.stage r + 1 → tag = .openWait r k hk := by
        intro tag hm htrk htsa
        have hcls := milestone_at_stage_eq hm hk (by omega) (by omega : 4 < g.halfStride) (by omega)
        rcases hcls with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, ht⟩ | ⟨h1, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
        · omega
        · omega
        · rw [← htrk]; exact ht
        · omega
        · omega
        · omega
        · omega
        · omega
      obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
        lift_one_tag inv r (.openWait r k hk) rfl hnew_sa hcover
      obtain ⟨hround_ord, hk11_ord_hist, hrecv_ord⟩ := lift_one_tag_nonEv_orders inv (.openWait r k hk)
        (fun _ _ _ => ⟨by simp, by simp⟩) (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp)
      have harr_before : stageArrivals g K (inv.stage r) = 2 * k + 1 := by
        rw [hst, stageArrivals_in_launch g K hk (off := 3) (by omega)]; simp
      have harr_after : stageArrivals g K (inv.stage r + 1) = 2 * k + 1 := by
        rw [show inv.stage r + 1 = k * g.halfStride + 4 by omega,
            stageArrivals_in_launch g K hk (off := 4) (by omega)]; simp
      have hstage_eq_arr : ∀ q, stageArrivals g K (stage' q) = stageArrivals g K (inv.stage q) := by
        intro q; by_cases hqr : q = r
        · subst hqr; simp [stage', harr_before, harr_after]
        · simp [stage', hqr]
      have htrace_eq : (c.history ++ [Occurrence.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩]).filterMap
          Occurrence.event? = c.toMachine.trace ++ [(ctaAgent r, peWaitEv ((2 * k + 1) * g.W))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hin := lift_inert_mem inv r
        (fun heq => mul_halfStride_add_ne g k 0 4 1 (by omega) (by omega) (by omega)
          (by unfold D3Geom.stZeroDone at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' 4 5 (by omega) (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega))
        (fun k' _ t heq => mul_halfStride_add_ne g k k' 4 (2 * (2 + t.val) + 2) (by omega)
          (by have := t.isLt; omega) (by omega) (by unfold D3Geom.stSendFired at heq; omega))
        (fun k' _ lp heq => mul_halfStride_add_ne g k k' 4 (2 * (2 + g.localWorldSize + lp.val) + 2) (by omega)
          (by have := lp.isLt; omega) (by omega) (by unfold D3Geom.stRecvFired at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' 4 (2 * (2 + 2 * g.localWorldSize) + 1) (by omega)
          (by omega) (by omega) (by unfold D3Geom.stPostReadDone at heq; omega))
      exact ⟨{
        stage := stage'
        stage_le := fun q => by
          by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self]; omega
          · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
        pc_rank := hpc_rank'
        pc_other := hpc_other'
        pending_empty := inv.pending_empty
        tags := inv.tags ++ [.openWait r k hk]
        tags_eq := by simp [inv.tags_eq, OccTag.toOcc]
        tag_stage := htag_stage
        tag_mono := htag_mono
        has_tag := hhas_tag
        tag_unique := htag_unique
        arrivals_eq := fun q => by
          change Trace.arrivals ((c.history ++ [_]).filterMap Occurrence.event?) _ _ = _
          rw [htrace_eq, arrivals_append_nonArrive (by simp [peWaitEv, Event.bump?]), hstage_eq_arr q]
          exact inv.arrivals_eq q
        bar_count := by
          change Counter.value _ ((c.history ++ [_]).filterMap Occurrence.event?) _ = _
          rw [htrace_eq, counter_value_append_nonBump (by intro b hb; simp [peWaitEv, Event.bump?] at hb), inv.bar_count]
          congr 1; exact List.map_congr_left fun q _ => (hstage_eq_arr q).symm
        phase_lock := hphase'
        round_arr_lt_wait := hround_ord
        k11_order := hin.1
        k11_send_lt_recv := hk11_ord_hist
        recvWait_lt_recvBump := hrecv_ord
        flag_mem := hin.2.1
        payload_mem := hin.2.2.1
        obs_mem := hin.2.2.2
        exterior_mem := inv.exterior_mem
        roster_ok := by
          change RosterDiscipline _ ((c.history ++ [_]).filterMap Occurrence.event?)
          rw [htrace_eq]
          exact rosterDiscipline_append_wait inv.roster_ok r (2 * k + 1) (by omega)
            (by rw [inv.arrivals_eq r, harr_before]) }⟩

/-- Branch 5: fire `sendCas` (`2 ≤ rem < 2 + L`, `t = rem - 2`). -/
private theorem reuseInv_step_sendCas {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {k : Nat} (hk : k < K)
    (t : Fin g.localWorldSize) {final : Machine} {vals : List (Option MemCell)}
    (hstlt : inv.stage r < 2 * (K * g.launchStride))
    (hst : inv.stage r = k * g.halfStride + 2 * (2 + t.val) + 1)
    (hfg : FireGroup (d3ReuseLaunch g K w) (ctaAgent r) c.toMachine
      (sendCasHead g r t :: sendCasTail g r t) final vals) :
    Nonempty (ReuseInv g K w σ
      { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1))) }) := by
  have hH := g.halfStride_eq
  have hmulEven : (k * g.halfStride) % 2 = 0 := by unfold D3Geom.halfStride; rw [Nat.mul_left_comm]; omega
  have htlt := t.isLt
  have hoff_lt : 2 * (2 + t.val) + 2 < g.halfStride := by omega
  cases hfg with
  | cons _ _ _ hfireW hrest1 =>
    cases hrest1 with
    | cons _ _ _ hfireB hrest2 =>
      cases hrest2
      cases hfireW with
      | wait _ _ _ _ _ oldW _ _ =>
        cases hfireB with
        | bump _ _ oldB _ =>
          set targetCell := g.flagCell (g.peerOf r t) (g.localRankOf r)
          have hmem_eq : bumpMem (d3ReuseLaunch g K w).cells c.mem
              ⟨.word targetCell, .set, 1, .atomic .sys .release⟩ oldB =
              w.put c.mem targetCell (.of .nat 1) := rfl
          let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
          obtain ⟨hpc_rank', hpc_other'⟩ := lift_pc_after_fire inv r hstlt (by omega)
          have hnew_sa : g.stSendFired k t = inv.stage r + 1 := by unfold D3Geom.stSendFired; omega
          have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
              tag.stageAfter = inv.stage r + 1 →
              tag = .sendWait r k hk t ∨ tag = .sendBump r k hk t := by
            intro tag hm htrk htsa
            have hcls := milestone_at_stage_eq hm hk (by omega) hoff_lt (by omega)
            rcases hcls with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨t', h1, ht⟩ | ⟨t', h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
            · omega
            · omega
            · omega
            · omega
            · have hteq : t' = t := Fin.ext (by omega)
              subst hteq; rw [← htrk]; exact ht
            · omega
            · omega
            · omega
          obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
            lift_two_tags inv r (.sendWait r k hk t) (.sendBump r k hk t) (by simp)
              rfl rfl hnew_sa hnew_sa hcover
          have harr_before : stageArrivals g K (inv.stage r) = 2 * k + 1 := by
            rw [hst, show k * g.halfStride + 2 * (2 + t.val) + 1 = k * g.halfStride + (2 * (2 + t.val) + 1) by omega,
                stageArrivals_in_launch g K hk (by omega)]; split_ifs <;> omega
          have harr_after : stageArrivals g K (inv.stage r + 1) = 2 * k + 1 := by
            rw [show inv.stage r + 1 = k * g.halfStride + (2 * (2 + t.val) + 2) by omega,
                stageArrivals_in_launch g K hk hoff_lt]; split_ifs <;> omega
          have hstage_eq_arr : ∀ q, stageArrivals g K (stage' q) = stageArrivals g K (inv.stage q) := by
            intro q; by_cases hqr : q = r
            · subst hqr; simp [stage', harr_before, harr_after]
            · simp [stage', hqr]
          have htrace_eq : ((c.history ++ [Occurrence.issued (ctaAgent r) (sendCasHead g r t)]) ++
              [Occurrence.issued (ctaAgent r) ⟨ctaAgent r,
                .bump ⟨.word targetCell, .set, 1, .atomic .sys .release⟩, .noValue⟩]).filterMap
              Occurrence.event? =
              (c.toMachine.trace ++ [(ctaAgent r, (sendCasHead g r t).event)]) ++
                [(ctaAgent r, .bump ⟨.word targetCell, .set, 1, .atomic .sys .release⟩)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, sendCasHead]
          have hno_wait : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m := by
            intro m _ _ heq
            unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait at heq
            split_ifs at heq
            · exact mul_halfStride_add_ne g k (m / 2) (2 * (2 + t.val) + 2) 4 hoff_lt (by omega) (by omega) (by omega)
            · exact mul_halfStride_add_ne_mul g k (m / 2 - 1 + 1) (2 * (2 + t.val) + 2) (by omega) hoff_lt (by omega)
          have hnoRecv : ∀ k', k' < K → ∀ lp, inv.stage r + 1 ≠ g.stRecvFired k' lp := fun k' _ lp heq =>
            mul_halfStride_add_ne g k k' (2 * (2 + t.val) + 2) (2 * (2 + g.localWorldSize + lp.val) + 2) hoff_lt
              (by have := lp.isLt; omega) (by omega) (by unfold D3Geom.stRecvFired at heq; omega)
          have hnoPre : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPreWriteDone k' := fun k' _ heq =>
            mul_halfStride_add_ne g k k' (2 * (2 + t.val) + 2) 5 hoff_lt (by omega) (by omega)
              (by unfold D3Geom.stPreWriteDone at heq; omega)
          have hnoPost : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPostReadDone k' := fun k' _ heq =>
            mul_halfStride_add_ne g k k' (2 * (2 + t.val) + 2) (2 * (2 + 2 * g.localWorldSize) + 1) hoff_lt
              (by omega) (by omega) (by unfold D3Geom.stPostReadDone at heq; omega)
          have hrecv_lt := recv_not_yet_at_send inv r k hk t hst
          exact ⟨{
            stage := stage'
            stage_le := fun q => by
              by_cases hqr : q = r
              · subst hqr; simp only [stage', Function.update_self]; omega
              · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
            pc_rank := hpc_rank'
            pc_other := hpc_other'
            pending_empty := inv.pending_empty
            tags := inv.tags ++ [.sendWait r k hk t, .sendBump r k hk t]
            tags_eq := by simp [inv.tags_eq, OccTag.toOcc, targetCell, List.append_assoc]
            tag_stage := htag_stage
            tag_mono := htag_mono
            has_tag := hhas_tag
            tag_unique := htag_unique
            arrivals_eq := fun q => by
              change Trace.arrivals (((c.history ++ [_]) ++ [_]).filterMap Occurrence.event?) _ _ = _
              rw [htrace_eq,
                  arrivals_append_nonArrive (by simp [Event.bump?, peBarCounter]),
                  arrivals_append_nonArrive (by simp [sendCasHead, Event.bump?]), hstage_eq_arr q]
              exact inv.arrivals_eq q
            bar_count := by
              change Counter.value _ (((c.history ++ [_]) ++ [_]).filterMap Occurrence.event?) _ = _
              rw [htrace_eq,
                  counter_value_append_nonBump (by intro b hb; simp [Event.bump?] at hb; subst hb; simp [peBarCounter]),
                  counter_value_append_nonBump (by intro b hb; simp [sendCasHead, Event.bump?] at hb),
                  inv.bar_count]
              congr 1; exact List.map_congr_left fun q _ => (hstage_eq_arr q).symm
            phase_lock := phase_lock_of_no_new_wait inv r hno_wait
            round_arr_lt_wait := fun i j hi hj k' hk' r₁ r₂ hor => by
              rw [getElem_append_two inv.tags _ _ i hi, getElem_append_two inv.tags _ _ j hj] at hor
              by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
              · rw [dif_pos hilt, dif_pos hjlt] at hor
                exact inv.round_arr_lt_wait i j hilt hjlt k' hk' r₁ r₂ hor
              · omega
              · rw [dif_neg hilt] at hor; split_ifs at hor <;> rcases hor with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
              · rw [dif_neg hilt] at hor; split_ifs at hor <;> rcases hor with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
            k11_order := fun d k' hk' lp hge => by
              have hge' : g.stRecvFired k' lp ≤ inv.stage d := by
                by_cases hdr : d = r
                · subst hdr; simp only [stage', Function.update_self] at hge
                  have := hnoRecv k' hk' lp; omega
                · simpa [stage', hdr] using hge
              have h1 := inv.k11_order d k' hk' lp hge'
              by_cases hsr : g.peerOf d lp = r
              · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self]; omega
              · simpa [stage', hsr] using h1
            k11_send_lt_recv := fun i j hi hj d k' hk' lp h1 h2 => by
              rw [getElem_append_two inv.tags _ _ i hi] at h1
              rw [getElem_append_two inv.tags _ _ j hj] at h2
              by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
              · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
                exact inv.k11_send_lt_recv i j hilt hjlt d k' hk' lp h1 h2
              · omega
              · rw [dif_neg hilt] at h1; rw [dif_pos hjlt] at h2
                by_cases hieq : i = inv.tags.length
                · rw [if_pos hieq] at h1; cases h1
                · rw [if_neg hieq] at h1
                  injection h1 with hpeer hkeq hloc
                  subst hkeq
                  have hstj := inv.tag_stage j hjlt; rw [h2] at hstj
                  have hd_eq : d = g.peerOf r t := by
                    rw [hpeer, hloc]; exact (g.peerOf_localRankOf_symm d lp).symm
                  have hlp_eq : lp = g.localRankOf r := by rw [hpeer, g.localRankOf_peerOf]
                  subst hd_eq; subst hlp_eq
                  dsimp only [OccTag.stageAfter, OccTag.rankOf] at hstj; omega
              · rw [dif_neg hjlt] at h2; split_ifs at h2
            recvWait_lt_recvBump := fun i j hi hj d k' hk' lp h1 h2 => by
              rw [getElem_append_two inv.tags _ _ i hi] at h1
              rw [getElem_append_two inv.tags _ _ j hj] at h2
              by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
              · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
                exact inv.recvWait_lt_recvBump i j hilt hjlt d k' hk' lp h1 h2
              · omega
              · rw [dif_neg hilt] at h1; split_ifs at h1
              · rw [dif_neg hilt] at h1; split_ifs at h1
            flag_mem := fun d lp => by
              rw [hmem_eq]
              by_cases hhit : g.flagCell d lp = targetCell
              · rw [hhit, w.read_same]
                obtain ⟨rfl, rfl⟩ := g.flagCell_inj hhit
                unfold expectedFlagCell
                have hopenS : g.stOpenWait k ≤ inv.stage r := by unfold D3Geom.stOpenWait; omega
                have hopenD := phase_lock_open inv hk hopenS (g.peerOf r t)
                have hnot0 : ¬ (K = 0 ∨ stage' (g.peerOf r t) < g.stZeroDone 0) := by
                  by_cases hdr : g.peerOf r t = r
                  · rw [hdr]; simp only [stage', Function.update_self, D3Geom.stZeroDone, Nat.zero_mul]; omega
                  · simp only [stage', Function.update_of_ne hdr]
                    unfold D3Geom.stOpenArr at hopenD; unfold D3Geom.stZeroDone; omega
                rw [if_neg hnot0, if_pos]
                refine ⟨k, hk, ?_, ?_⟩
                · rw [g.peerOf_localRankOf_symm, g.localRankOf_peerOf]
                  simp only [stage', Function.update_self]; omega
                · by_cases hdr : g.peerOf r t = r
                  · rw [hdr]; simp only [stage', Function.update_self]
                    unfold D3Geom.stRecvFired; omega
                  · simpa [stage', hdr] using hrecv_lt
              · rw [w.read_other _ _ _ _ hhit, inv.flag_mem d lp]
                unfold expectedFlagCell
                have hpair_ne : ¬ (d = g.peerOf r t ∧ lp = g.localRankOf r) := by
                  rintro ⟨rfl, rfl⟩; exact hhit rfl
                have hz : (K = 0 ∨ stage' d < g.stZeroDone 0) ↔ (K = 0 ∨ inv.stage d < g.stZeroDone 0) := by
                  by_cases hdr : d = r
                  · subst hdr; simp only [stage', Function.update_self, D3Geom.stZeroDone, Nat.zero_mul]; omega
                  · simp [stage', hdr]
                have hex : (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp) ∧
                    stage' d < g.stRecvFired k' lp) ↔
                  (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
                    inv.stage d < g.stRecvFired k' lp) := by
                  constructor <;> rintro ⟨k', hk', h1, h2⟩ <;> refine ⟨k', hk', ?_, ?_⟩
                  · by_cases hsr : g.peerOf d lp = r
                    · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self] at h1
                      have hne_st : inv.stage r + 1 ≠ g.stSendFired k' (g.localRankOf d) := by
                        intro heq; unfold D3Geom.stSendFired at heq
                        by_cases hteq : g.localRankOf d = t
                        · have hkeq : k' = k := by
                            have htval : (g.localRankOf d).val = t.val := congrArg Fin.val hteq
                            exact (mul_halfStride_add_eq_k g k k' (2 * (2 + t.val) + 2) hoff_lt (by omega)).symm
                          have hlp_eq : lp = g.localRankOf r := by rw [← hsr, g.localRankOf_peerOf]
                          have hd_eq : d = g.peerOf r t := by
                            rw [← hsr, ← hteq]; exact (g.peerOf_localRankOf_symm d lp).symm
                          exact hpair_ne ⟨hd_eq, hlp_eq⟩
                        · have : (g.localRankOf d).val ≠ t.val := fun h => hteq (Fin.ext h)
                          exact mul_halfStride_add_ne g k k' (2 * (2 + t.val) + 2)
                            (2 * (2 + (g.localRankOf d).val) + 2) hoff_lt
                            (by have := (g.localRankOf d).isLt; omega) (by omega) (by omega)
                      omega
                    · simpa [stage', hsr] using h1
                  · by_cases hdr : d = r
                    · subst hdr; simp only [stage', Function.update_self] at h2; omega
                    · simpa [stage', hdr] using h2
                  · by_cases hsr : g.peerOf d lp = r
                    · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self]; omega
                    · simpa [stage', hsr] using h1
                  · by_cases hdr : d = r
                    · subst hdr; simp only [stage', Function.update_self]
                      have := hnoRecv k' hk' lp; omega
                    · simpa [stage', hdr] using h2
                by_cases h0 : K = 0 ∨ inv.stage d < g.stZeroDone 0
                · rw [if_pos (hz.mpr h0), if_pos h0]
                · rw [if_neg (mt hz.mp h0), if_neg h0]
                  by_cases hx : ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) ∧
                      inv.stage d < g.stRecvFired k' lp
                  · rw [if_pos (hex.mpr hx), if_pos hx]
                  · rw [if_neg (mt hex.mp hx), if_neg hx]
            payload_mem := fun q k' hk' hge hlt => by
              rw [hmem_eq, w.read_other _ _ _ _ (by intro h; simp [targetCell, D3Geom.flagCell, payloadCell] at h)]
              apply inv.payload_mem q k' hk'
              · by_cases hqr : q = r
                · subst hqr; simp only [stage', Function.update_self] at hge
                  have := hnoPre k' hk'; omega
                · simpa [stage', hqr] using hge
              · intro hk1; have h := hlt hk1
                by_cases hqr : q = r
                · subst hqr; simp only [stage', Function.update_self] at h; omega
                · simpa [stage', hqr] using h
            obs_mem := fun q t' k' hk' hge => by
              rw [hmem_eq, w.read_other _ _ _ _ (by intro h; simp [targetCell, D3Geom.flagCell, D3Geom.obsCell] at h)]
              apply inv.obs_mem q t' k' hk'
              by_cases hqr : q = r
              · subst hqr; simp only [stage', Function.update_self] at hge
                have := hnoPost k' hk'; omega
              · simpa [stage', hqr] using hge
            exterior_mem := fun q h1 h2 h3 => by
              rw [hmem_eq, w.read_other _ _ _ _ (by
                intro h; subst h; exact h1 (g.peerOf r t) ⟨rfl, rfl, g.flagCell_offset_lt_padZeroLen _ _⟩)]
              exact inv.exterior_mem q h1 h2 h3
            roster_ok := by
              change RosterDiscipline _ (((c.history ++ [_]) ++ [_]).filterMap Occurrence.event?)
              rw [htrace_eq]
              apply rosterDiscipline_append_nonBarrier
              · apply rosterDiscipline_append_nonBarrier inv.roster_ok
                · intro _ _ b hb; simp [sendCasHead, Event.bump?] at hb
                · intro c' hc' cmp n m hw
                  simp only [sendCasHead, Event.wait.injEq] at hw; rcases hw with ⟨rfl, -⟩; exact hc'
              · intro c' hc' b hb
                simp only [Event.bump?, Option.some.injEq] at hb; subst hb
                intro heq; rw [← heq] at hc'; exact hc'
              · intro _ _ _ _ _ hw; cases hw }⟩

/-- Branch 6: fire `recvCas` (`2 + L ≤ rem < 2 + 2*L`, `lp = rem - (2 + L)`). -/
private theorem reuseInv_step_recvCas {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {k : Nat} (hk : k < K)
    (lp : Fin g.localWorldSize) {final : Machine} {vals : List (Option MemCell)}
    (hstlt : inv.stage r < 2 * (K * g.launchStride))
    (hst : inv.stage r = k * g.halfStride + 2 * (2 + g.localWorldSize + lp.val) + 1)
    (hfg : FireGroup (d3ReuseLaunch g K w) (ctaAgent r) c.toMachine
      (recvCasHead g r lp :: recvCasTail g r lp) final vals) :
    Nonempty (ReuseInv g K w σ
      { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1))) }) := by
  have hH := g.halfStride_eq
  have hmulEven : (k * g.halfStride) % 2 = 0 := by unfold D3Geom.halfStride; rw [Nat.mul_left_comm]; omega
  have hlplt := lp.isLt
  have hoff_lt : 2 * (2 + g.localWorldSize + lp.val) + 2 < g.halfStride := by omega
  cases hfg with
  | cons _ _ _ hfireW hrest1 =>
    cases hrest1 with
    | cons _ _ _ hfireB hrest2 =>
      cases hrest2
      cases hfireW with
      | wait _ _ _ _ _ oldW hreadW henW =>
        cases hfireB with
        | bump _ _ oldB _ =>
          set targetCell := g.flagCell r lp
          have hmem_eq : bumpMem (d3ReuseLaunch g K w).cells c.mem
              ⟨.word targetCell, .set, 0, .atomic .sys .relaxed⟩ oldB =
              w.put c.mem targetCell (.of .nat 0) := rfl
          have hflag1 : (c.mem.cell targetCell).readAs .nat = some 1 := by
            have hEq : oldW = 1 := henW; subst hEq; exact hreadW
          have hsend_done := send_done_of_flag_one inv r k hk lp hst hflag1
          let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
          obtain ⟨hpc_rank', hpc_other'⟩ := lift_pc_after_fire inv r hstlt (by omega)
          have hnew_sa : g.stRecvFired k lp = inv.stage r + 1 := by unfold D3Geom.stRecvFired; omega
          have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
              tag.stageAfter = inv.stage r + 1 →
              tag = .recvWait r k hk lp ∨ tag = .recvBump r k hk lp := by
            intro tag hm htrk htsa
            have hcls := milestone_at_stage_eq hm hk (by omega) hoff_lt (by omega)
            rcases hcls with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨t', h1, _⟩ | ⟨t', h1, ht⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
            · omega
            · omega
            · omega
            · omega
            · have := t'.isLt; omega
            · have hteq : t' = lp := Fin.ext (by omega)
              subst hteq; rw [← htrk]; exact ht
            · omega
            · omega
          obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
            lift_two_tags inv r (.recvWait r k hk lp) (.recvBump r k hk lp) (by simp)
              rfl rfl hnew_sa hnew_sa hcover
          have harr_before : stageArrivals g K (inv.stage r) = 2 * k + 1 := by
            rw [hst, show k * g.halfStride + 2 * (2 + g.localWorldSize + lp.val) + 1 =
                  k * g.halfStride + (2 * (2 + g.localWorldSize + lp.val) + 1) by omega,
                stageArrivals_in_launch g K hk (by omega)]; split_ifs <;> omega
          have harr_after : stageArrivals g K (inv.stage r + 1) = 2 * k + 1 := by
            rw [show inv.stage r + 1 = k * g.halfStride + (2 * (2 + g.localWorldSize + lp.val) + 2) by omega,
                stageArrivals_in_launch g K hk hoff_lt]; split_ifs <;> omega
          have hstage_eq_arr : ∀ q, stageArrivals g K (stage' q) = stageArrivals g K (inv.stage q) := by
            intro q; by_cases hqr : q = r
            · subst hqr; simp [stage', harr_before, harr_after]
            · simp [stage', hqr]
          have htrace_eq : ((c.history ++ [Occurrence.issued (ctaAgent r) (recvCasHead g r lp)]) ++
              [Occurrence.issued (ctaAgent r) ⟨ctaAgent r,
                .bump ⟨.word targetCell, .set, 0, .atomic .sys .relaxed⟩, .noValue⟩]).filterMap
              Occurrence.event? =
              (c.toMachine.trace ++ [(ctaAgent r, (recvCasHead g r lp).event)]) ++
                [(ctaAgent r, .bump ⟨.word targetCell, .set, 0, .atomic .sys .relaxed⟩)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, recvCasHead]
          have hno_wait : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m := by
            intro m _ _ heq
            unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait at heq
            split_ifs at heq
            · exact mul_halfStride_add_ne g k (m / 2) (2 * (2 + g.localWorldSize + lp.val) + 2) 4
                hoff_lt (by omega) (by omega) (by omega)
            · exact mul_halfStride_add_ne_mul g k (m / 2 - 1 + 1) (2 * (2 + g.localWorldSize + lp.val) + 2)
                (by omega) hoff_lt (by omega)
          have hnoSend : ∀ k', k' < K → ∀ t, inv.stage r + 1 ≠ g.stSendFired k' t := fun k' _ t heq =>
            mul_halfStride_add_ne g k k' (2 * (2 + g.localWorldSize + lp.val) + 2) (2 * (2 + t.val) + 2)
              hoff_lt (by have := t.isLt; omega) (by have := t.isLt; omega)
              (by unfold D3Geom.stSendFired at heq; omega)
          have hnoPre : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPreWriteDone k' := fun k' _ heq =>
            mul_halfStride_add_ne g k k' (2 * (2 + g.localWorldSize + lp.val) + 2) 5
              hoff_lt (by omega) (by omega) (by unfold D3Geom.stPreWriteDone at heq; omega)
          have hnoPost : ∀ k', k' < K → inv.stage r + 1 ≠ g.stPostReadDone k' := fun k' _ heq =>
            mul_halfStride_add_ne g k k' (2 * (2 + g.localWorldSize + lp.val) + 2)
              (2 * (2 + 2 * g.localWorldSize) + 1) hoff_lt (by omega) (by omega)
              (by unfold D3Geom.stPostReadDone at heq; omega)
          exact ⟨{
            stage := stage'
            stage_le := fun q => by
              by_cases hqr : q = r
              · subst hqr; simp only [stage', Function.update_self]; omega
              · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
            pc_rank := hpc_rank'
            pc_other := hpc_other'
            pending_empty := inv.pending_empty
            tags := inv.tags ++ [.recvWait r k hk lp, .recvBump r k hk lp]
            tags_eq := by simp [inv.tags_eq, OccTag.toOcc, targetCell, List.append_assoc]
            tag_stage := htag_stage
            tag_mono := htag_mono
            has_tag := hhas_tag
            tag_unique := htag_unique
            arrivals_eq := fun q => by
              change Trace.arrivals (((c.history ++ [_]) ++ [_]).filterMap Occurrence.event?) _ _ = _
              rw [htrace_eq,
                  arrivals_append_nonArrive (by simp [Event.bump?, peBarCounter]),
                  arrivals_append_nonArrive (by simp [recvCasHead, Event.bump?]), hstage_eq_arr q]
              exact inv.arrivals_eq q
            bar_count := by
              change Counter.value _ (((c.history ++ [_]) ++ [_]).filterMap Occurrence.event?) _ = _
              rw [htrace_eq,
                  counter_value_append_nonBump (by intro b hb; simp [Event.bump?] at hb; subst hb; simp [peBarCounter]),
                  counter_value_append_nonBump (by intro b hb; simp [recvCasHead, Event.bump?] at hb),
                  inv.bar_count]
              congr 1; exact List.map_congr_left fun q _ => (hstage_eq_arr q).symm
            phase_lock := phase_lock_of_no_new_wait inv r hno_wait
            round_arr_lt_wait := fun i j hi hj k' hk' r₁ r₂ hor => by
              rw [getElem_append_two inv.tags _ _ i hi, getElem_append_two inv.tags _ _ j hj] at hor
              by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
              · rw [dif_pos hilt, dif_pos hjlt] at hor
                exact inv.round_arr_lt_wait i j hilt hjlt k' hk' r₁ r₂ hor
              · omega
              · rw [dif_neg hilt] at hor; split_ifs at hor <;> rcases hor with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
              · rw [dif_neg hilt] at hor; split_ifs at hor <;> rcases hor with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
            k11_order := fun d k' hk' lp' hge => by
              by_cases hhit : d = r ∧ k' = k ∧ lp' = lp
              · obtain ⟨rfl, rfl, rfl⟩ := hhit
                by_cases hsr : g.peerOf d lp' = d
                · rw [hsr] at hsend_done ⊢; simp only [stage', Function.update_self]; omega
                · simpa [stage', hsr] using hsend_done
              · have hge' : g.stRecvFired k' lp' ≤ inv.stage d := by
                  by_cases hdr : d = r
                  · subst hdr; simp only [stage', Function.update_self] at hge
                    have hne_st : inv.stage d + 1 ≠ g.stRecvFired k' lp' := by
                      intro heq; unfold D3Geom.stRecvFired at heq
                      by_cases hlpeq : lp' = lp
                      · subst hlpeq
                        have hkeq : k' = k := (mul_halfStride_add_eq_k g k k'
                          (2 * (2 + g.localWorldSize + lp'.val) + 2) hoff_lt (by omega)).symm
                        exact hhit ⟨rfl, hkeq, rfl⟩
                      · have : lp'.val ≠ lp.val := fun h => hlpeq (Fin.ext h)
                        exact mul_halfStride_add_ne g k k' (2 * (2 + g.localWorldSize + lp.val) + 2)
                          (2 * (2 + g.localWorldSize + lp'.val) + 2) hoff_lt (by have := lp'.isLt; omega)
                          (by omega) (by omega)
                    omega
                  · simpa [stage', hdr] using hge
                have h1 := inv.k11_order d k' hk' lp' hge'
                by_cases hsr : g.peerOf d lp' = r
                · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self]; omega
                · simpa [stage', hsr] using h1
            k11_send_lt_recv := fun i j hi hj d k' hk' lp' h1 h2 => by
              rw [getElem_append_two inv.tags _ _ i hi] at h1
              rw [getElem_append_two inv.tags _ _ j hj] at h2
              by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
              · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
                exact inv.k11_send_lt_recv i j hilt hjlt d k' hk' lp' h1 h2
              · omega
              · rw [dif_neg hilt] at h1; split_ifs at h1
              · rw [dif_neg hilt] at h1; split_ifs at h1
            recvWait_lt_recvBump := fun i j hi hj d k' hk' lp' h1 h2 => by
              rw [getElem_append_two inv.tags _ _ i hi] at h1
              rw [getElem_append_two inv.tags _ _ j hj] at h2
              by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
              · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
                exact inv.recvWait_lt_recvBump i j hilt hjlt d k' hk' lp' h1 h2
              · omega
              · rw [dif_neg hilt] at h1; rw [dif_pos hjlt] at h2
                by_cases hieq : i = inv.tags.length
                · rw [if_pos hieq] at h1
                  injection h1 with hdr hk'eq hlp'eq
                  subst hdr; subst hk'eq; subst hlp'eq
                  have hstj := inv.tag_stage j hjlt; rw [h2] at hstj
                  dsimp only [OccTag.stageAfter, OccTag.rankOf, D3Geom.stRecvFired] at hstj; omega
                · rw [if_neg hieq] at h1; cases h1
              · rw [dif_neg hilt] at h1; rw [dif_neg hjlt] at h2
                by_cases hieq : i = inv.tags.length
                · rw [if_pos hieq] at h1
                  by_cases hjeq : j = inv.tags.length
                  · rw [if_pos hjeq] at h2; cases h2
                  · simp at hj; omega
                · rw [if_neg hieq] at h1; cases h1
            flag_mem := fun d lp' => by
              rw [hmem_eq]
              by_cases hhit : g.flagCell d lp' = targetCell
              · rw [hhit, w.read_same]
                obtain ⟨rfl, rfl⟩ := g.flagCell_inj hhit
                unfold expectedFlagCell
                rw [if_neg (by simp only [stage', Function.update_self, D3Geom.stZeroDone, Nat.zero_mul]; omega)]
                rw [if_neg]
                rintro ⟨k', hk', h1, h2⟩
                simp only [stage', Function.update_self] at h2
                by_cases hle : k' ≤ k
                · by_cases heq : k' = k
                  · subst heq; unfold D3Geom.stRecvFired at h2; omega
                  · have : (k' + 1) * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ (by omega)
                    rw [Nat.add_mul, Nat.one_mul] at this
                    unfold D3Geom.stRecvFired at h2; omega
                · have hgt : k < k' := by omega
                  have h1' : g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp') := by
                    by_cases hsr : g.peerOf d lp' = d
                    · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self] at h1
                      have := hnoSend k' hk' (g.localRankOf d); omega
                    · simpa [stage', hsr] using h1
                  have hopenS : g.stOpenWait k' ≤ inv.stage (g.peerOf d lp') := by
                    have hord := launch_milestones_order g k' (g.localRankOf d); omega
                  have hopenD := phase_lock_open inv hk' hopenS d
                  have : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
                  rw [Nat.add_mul, Nat.one_mul] at this
                  unfold D3Geom.stOpenArr at hopenD; omega
              · rw [w.read_other _ _ _ _ hhit, inv.flag_mem d lp']
                unfold expectedFlagCell
                have hpair_ne : ¬ (d = r ∧ lp' = lp) := by rintro ⟨rfl, rfl⟩; exact hhit rfl
                have hz : (K = 0 ∨ stage' d < g.stZeroDone 0) ↔ (K = 0 ∨ inv.stage d < g.stZeroDone 0) := by
                  by_cases hdr : d = r
                  · subst hdr; simp only [stage', Function.update_self, D3Geom.stZeroDone, Nat.zero_mul]; omega
                  · simp [stage', hdr]
                have hex : (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ stage' (g.peerOf d lp') ∧
                    stage' d < g.stRecvFired k' lp') ↔
                  (∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp') ∧
                    inv.stage d < g.stRecvFired k' lp') := by
                  constructor <;> rintro ⟨k', hk', h1, h2⟩ <;> refine ⟨k', hk', ?_, ?_⟩
                  · by_cases hsr : g.peerOf d lp' = r
                    · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self] at h1
                      have := hnoSend k' hk' (g.localRankOf d); omega
                    · simpa [stage', hsr] using h1
                  · by_cases hdr : d = r
                    · subst hdr; simp only [stage', Function.update_self] at h2; omega
                    · simpa [stage', hdr] using h2
                  · by_cases hsr : g.peerOf d lp' = r
                    · rw [hsr] at h1 ⊢; simp only [stage', Function.update_self]; omega
                    · simpa [stage', hsr] using h1
                  · by_cases hdr : d = r
                    · subst hdr; simp only [stage', Function.update_self]
                      have hne_st : inv.stage d + 1 ≠ g.stRecvFired k' lp' := by
                        intro heq; unfold D3Geom.stRecvFired at heq
                        by_cases hlpeq : lp' = lp
                        · exact hpair_ne ⟨rfl, hlpeq⟩
                        · have : lp'.val ≠ lp.val := fun h => hlpeq (Fin.ext h)
                          exact mul_halfStride_add_ne g k k' (2 * (2 + g.localWorldSize + lp.val) + 2)
                            (2 * (2 + g.localWorldSize + lp'.val) + 2) hoff_lt (by have := lp'.isLt; omega)
                            (by omega) (by omega)
                      omega
                    · simpa [stage', hdr] using h2
                by_cases h0 : K = 0 ∨ inv.stage d < g.stZeroDone 0
                · rw [if_pos (hz.mpr h0), if_pos h0]
                · rw [if_neg (mt hz.mp h0), if_neg h0]
                  by_cases hx : ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp') ∧
                      inv.stage d < g.stRecvFired k' lp'
                  · rw [if_pos (hex.mpr hx), if_pos hx]
                  · rw [if_neg (mt hex.mp hx), if_neg hx]
            payload_mem := fun q k' hk' hge hlt => by
              rw [hmem_eq, w.read_other _ _ _ _ (by intro h; simp [targetCell, D3Geom.flagCell, payloadCell] at h)]
              apply inv.payload_mem q k' hk'
              · by_cases hqr : q = r
                · subst hqr; simp only [stage', Function.update_self] at hge
                  have := hnoPre k' hk'; omega
                · simpa [stage', hqr] using hge
              · intro hk1; have h := hlt hk1
                by_cases hqr : q = r
                · subst hqr; simp only [stage', Function.update_self] at h; omega
                · simpa [stage', hqr] using h
            obs_mem := fun q t' k' hk' hge => by
              rw [hmem_eq, w.read_other _ _ _ _ (by intro h; simp [targetCell, D3Geom.flagCell, D3Geom.obsCell] at h)]
              apply inv.obs_mem q t' k' hk'
              by_cases hqr : q = r
              · subst hqr; simp only [stage', Function.update_self] at hge
                have := hnoPost k' hk'; omega
              · simpa [stage', hqr] using hge
            exterior_mem := fun q h1 h2 h3 => by
              rw [hmem_eq, w.read_other _ _ _ _ (by
                intro h; subst h; exact h1 r ⟨rfl, rfl, g.flagCell_offset_lt_padZeroLen r lp⟩)]
              exact inv.exterior_mem q h1 h2 h3
            roster_ok := by
              change RosterDiscipline _ (((c.history ++ [_]) ++ [_]).filterMap Occurrence.event?)
              rw [htrace_eq]
              apply rosterDiscipline_append_nonBarrier
              · apply rosterDiscipline_append_nonBarrier inv.roster_ok
                · intro _ _ b hb; simp [recvCasHead, Event.bump?] at hb
                · intro c' hc' cmp n m hw
                  simp only [recvCasHead, Event.wait.injEq] at hw; rcases hw with ⟨rfl, -⟩; exact hc'
              · intro c' hc' b hb
                simp only [Event.bump?, Option.some.injEq] at hb; subst hb
                intro heq; rw [← heq] at hc'; exact hc'
              · intro _ _ _ _ _ hw; cases hw }⟩

/-- Branch 7: fire `closeArr` (`rem = 2 + 2*L`, `stage r = k*H + 4*L + 5` → `k*H + 4*L + 6`). -/
private theorem reuseInv_step_closeArr {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {k : Nat} (hk : k < K)
    {final : Machine} {vals : List (Option MemCell)}
    (hstlt : inv.stage r < 2 * (K * g.launchStride))
    (hst : inv.stage r = k * g.halfStride + (4 * g.localWorldSize + 5))
    (hfg : FireGroup (d3ReuseLaunch g K w) (ctaAgent r) c.toMachine
      [⟨ctaAgent r, peArriveEv, .noValue⟩] final vals) :
    Nonempty (ReuseInv g K w σ
      { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1))) }) := by
  have hH := g.halfStride_eq
  have hmulEven : (k * g.halfStride) % 2 = 0 := by unfold D3Geom.halfStride; rw [Nat.mul_left_comm]; omega
  have hoff_lt : 4 * g.localWorldSize + 6 < g.halfStride := by omega
  cases hfg with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | bump _ _ old _ =>
      have hmem_eq : bumpMem (d3ReuseLaunch g K w).cells c.mem
          ⟨peBarCounter, .add, 1, .shmem .release⟩ old = c.mem := rfl
      let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
      obtain ⟨hpc_rank', hpc_other'⟩ := lift_pc_after_fire inv r hstlt (by omega)
      have hnew_sa : (OccTag.closeArr r k hk).stageAfter = inv.stage r + 1 := by
        dsimp only [OccTag.stageAfter, D3Geom.stCloseArr]; omega
      have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
          tag.stageAfter = inv.stage r + 1 → tag = .closeArr r k hk := by
        intro tag hm htrk htsa
        have hcls := milestone_at_stage_eq hm hk (by omega) hoff_lt (by omega)
        rcases hcls with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨t', h1, _⟩ | ⟨t', h1, _⟩ | ⟨h1, _⟩ | ⟨_, ht⟩
        · omega
        · omega
        · omega
        · omega
        · have := t'.isLt; omega
        · have := t'.isLt; omega
        · omega
        · rw [← htrk]; exact ht
      obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
        lift_one_tag inv r (.closeArr r k hk) rfl hnew_sa hcover
      have harr_before : stageArrivals g K (inv.stage r) = 2 * k + 1 := by
        rw [hst, stageArrivals_in_launch g K hk (by omega)]; split_ifs <;> omega
      have harr_after : stageArrivals g K (inv.stage r + 1) = 2 * k + 2 := by
        rw [show inv.stage r + 1 = k * g.halfStride + (4 * g.localWorldSize + 6) by omega,
            stageArrivals_in_launch g K hk hoff_lt]; split_ifs <;> omega
      have htrace_eq : (c.history ++ [Occurrence.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩]).filterMap
          Occurrence.event? = c.toMachine.trace ++ [(ctaAgent r, peArriveEv)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hsum_new : ((List.finRange g.W).map (fun q => stageArrivals g K (stage' q))).sum =
          ((List.finRange g.W).map (fun q => stageArrivals g K (inv.stage q))).sum + 1 := by
        have hf : (fun q => stageArrivals g K (stage' q)) =
            Function.update (fun q => stageArrivals g K (inv.stage q)) r (2 * k + 2) := by
          funext q; by_cases hqr : q = r
          · subst hqr; simp [stage', harr_after]
          · simp [stage', hqr]
        rw [hf]
        have hupd := sum_fin_update (fun q => stageArrivals g K (inv.stage q)) r (2 * k + 2)
        omega
      have hprev_wait : Trace.arrivals c.toMachine.trace (ctaAgent r) peBarCounter = 0 ∨
          ∃ m', (ctaAgent r, .wait peBarCounter .ge
            (Trace.arrivals c.toMachine.trace (ctaAgent r) peBarCounter * g.W) m') ∈ c.toMachine.trace := by
        rw [inv.arrivals_eq r, harr_before]; right
        have how : g.stOpenWait k ≤ inv.stage r := by unfold D3Geom.stOpenWait; omega
        obtain ⟨idx, hidx⟩ := inv.has_tag (.openWait r k hk) trivial how
        refine ⟨.shmem .acquire, ?_⟩
        have hmem : Occurrence.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩ ∈ c.history := by
          rw [inv.tags_eq]
          exact List.mem_map.mpr ⟨.openWait r k hk, List.mem_of_getElem? hidx, rfl⟩
        exact List.mem_filterMap.mpr ⟨_, hmem, by simp [Occurrence.event?, peWaitEv]⟩
      have hno_wait : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ g.roundWaitStage m := by
        intro m _ _ heq
        unfold D3Geom.roundWaitStage D3Geom.stOpenWait D3Geom.stCloseWait at heq
        split_ifs at heq
        · exact mul_halfStride_add_ne g k (m / 2) (4 * g.localWorldSize + 6) 4 hoff_lt (by omega) (by omega) (by omega)
        · exact mul_halfStride_add_ne_mul g k (m / 2 - 1 + 1) (4 * g.localWorldSize + 6) (by omega) hoff_lt (by omega)
      have hin := lift_inert_mem inv r
        (fun heq => mul_halfStride_add_ne g k 0 (4 * g.localWorldSize + 6) 1 hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stZeroDone at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' (4 * g.localWorldSize + 6) 5 hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega))
        (fun k' _ t heq => mul_halfStride_add_ne g k k' (4 * g.localWorldSize + 6) (2 * (2 + t.val) + 2) hoff_lt
          (by have := t.isLt; omega) (by have := t.isLt; omega) (by unfold D3Geom.stSendFired at heq; omega))
        (fun k' _ lp heq => mul_halfStride_add_ne g k k' (4 * g.localWorldSize + 6)
          (2 * (2 + g.localWorldSize + lp.val) + 2) hoff_lt (by have := lp.isLt; omega) (by have := lp.isLt; omega)
          (by unfold D3Geom.stRecvFired at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne g k k' (4 * g.localWorldSize + 6)
          (2 * (2 + 2 * g.localWorldSize) + 1) hoff_lt (by omega) (by omega)
          (by unfold D3Geom.stPostReadDone at heq; omega))
      exact ⟨{
        stage := stage'
        stage_le := fun q => by
          by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self]; omega
          · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
        pc_rank := hpc_rank'
        pc_other := hpc_other'
        pending_empty := inv.pending_empty
        tags := inv.tags ++ [.closeArr r k hk]
        tags_eq := by simp [inv.tags_eq, OccTag.toOcc]
        tag_stage := htag_stage
        tag_mono := htag_mono
        has_tag := hhas_tag
        tag_unique := htag_unique
        arrivals_eq := fun q => by
          change Trace.arrivals ((c.history ++ [_]).filterMap Occurrence.event?) _ _ = _
          rw [htrace_eq, arrivals_append_arrive]
          by_cases hqr : q = r
          · subst hqr; simp [stage', inv.arrivals_eq q, harr_before, harr_after]
          · have hne : ctaAgent r ≠ ctaAgent q := fun h => hqr (ctaAgent_inj h).symm
            simp [stage', hqr, hne, inv.arrivals_eq q]
        bar_count := by
          change Counter.value _ ((c.history ++ [_]).filterMap Occurrence.event?) _ = _
          rw [htrace_eq, counter_value_append_arrive, inv.bar_count, hsum_new]
        phase_lock := phase_lock_of_no_new_wait inv r hno_wait
        round_arr_lt_wait := fun i j hi hj k' hk' r₁ r₂ hor => by
          rw [getElem_append_one inv.tags _ i hi, getElem_append_one inv.tags _ j hj] at hor
          by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
          · rw [dif_pos hilt, dif_pos hjlt] at hor
            exact inv.round_arr_lt_wait i j hilt hjlt k' hk' r₁ r₂ hor
          · omega
          · rw [dif_neg hilt, dif_pos hjlt] at hor
            rcases hor with ⟨h1, _⟩ | ⟨h1, h2⟩
            · cases h1
            · cases h1
              have hstj := inv.tag_stage j hjlt; rw [h2] at hstj
              have hpl := phase_lock_close inv hk' hstj r
              unfold D3Geom.stCloseArr at hpl; omega
          · rw [dif_neg hilt, dif_neg hjlt] at hor
            rcases hor with ⟨h1, _⟩ | ⟨_, h2⟩
            · cases h1
            · cases h2
        k11_order := hin.1
        k11_send_lt_recv := fun i j hi hj d k' hk' lp h1 h2 => by
          rw [getElem_append_one inv.tags _ i hi] at h1; rw [getElem_append_one inv.tags _ j hj] at h2
          by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
          · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
            exact inv.k11_send_lt_recv i j hilt hjlt d k' hk' lp h1 h2
          · omega
          · rw [dif_neg hilt] at h1; cases h1
          · rw [dif_neg hilt] at h1; cases h1
        recvWait_lt_recvBump := fun i j hi hj d k' hk' lp h1 h2 => by
          rw [getElem_append_one inv.tags _ i hi] at h1; rw [getElem_append_one inv.tags _ j hj] at h2
          by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
          · rw [dif_pos hilt] at h1; rw [dif_pos hjlt] at h2
            exact inv.recvWait_lt_recvBump i j hilt hjlt d k' hk' lp h1 h2
          · omega
          · rw [dif_neg hilt] at h1; cases h1
          · rw [dif_neg hilt] at h1; cases h1
        flag_mem := fun d lp => by rw [hmem_eq]; exact hin.2.1 d lp
        payload_mem := fun q k' hk' hge hlt => by rw [hmem_eq]; exact hin.2.2.1 q k' hk' hge hlt
        obs_mem := fun q t k' hk' hge => by rw [hmem_eq]; exact hin.2.2.2 q t k' hk' hge
        exterior_mem := fun q h1 h2 h3 => by rw [hmem_eq]; exact inv.exterior_mem q h1 h2 h3
        roster_ok := by
          change RosterDiscipline _ ((c.history ++ [_]).filterMap Occurrence.event?)
          rw [htrace_eq]
          exact rosterDiscipline_append_arrive inv.roster_ok r hprev_wait }⟩

/-- Branch 8: fire `closeWait` (`rem = 3 + 2*L`, `stage r = k*H + 4*L + 7` → `(k+1)*H`). -/
private theorem reuseInv_step_closeWait {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c : Config Nat} (inv : ReuseInv g K w σ c) (r : Fin g.W) {k : Nat} (hk : k < K)
    {final : Machine} {vals : List (Option MemCell)}
    (hstlt : inv.stage r < 2 * (K * g.launchStride))
    (hst : inv.stage r = k * g.halfStride + (4 * g.localWorldSize + 7))
    (hfg : FireGroup (d3ReuseLaunch g K w) (ctaAgent r) c.toMachine
      [⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩] final vals) :
    Nonempty (ReuseInv g K w σ
      { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (inv.stage r / 2 + 1))) }) := by
  have hH := g.halfStride_eq
  have hmulEven : (k * g.halfStride) % 2 = 0 := by unfold D3Geom.halfStride; rw [Nat.mul_left_comm]; omega
  have hst_next : inv.stage r + 1 = (k + 1) * g.halfStride := by
    rw [Nat.add_mul, Nat.one_mul]; omega
  cases hfg with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | wait _ _ _ _ _ old hread hen =>
      have hbar_ge : (2 * k + 2) * g.W ≤
          ((List.finRange g.W).map (fun q => stageArrivals g K (inv.stage q))).sum := by
        simp only [Machine.count?, peBarCounter, Option.some.injEq] at hread
        have hbc := inv.bar_count; unfold peBarCounter at hbc
        rw [← hread, hbc] at hen; exact hen
      have hstep_w : inv.stage r + 1 = g.roundWaitStage (2 * k + 2) := by
        unfold D3Geom.roundWaitStage D3Geom.stCloseWait
        have h1 : ¬ (2 * k + 2) % 2 = 1 := by omega
        have h2 : (2 * k + 2) / 2 - 1 = k := by omega
        rw [if_neg h1, h2]; exact hst_next
      obtain ⟨_, hphase'⟩ := phase_lock_at_wait inv r (by omega) (by omega) hstep_w hbar_ge
      let stage' : Fin g.W → Nat := Function.update inv.stage r (inv.stage r + 1)
      obtain ⟨hpc_rank', hpc_other'⟩ := lift_pc_after_fire inv r hstlt (by omega)
      have hnew_sa : (OccTag.closeWait r k hk).stageAfter = inv.stage r + 1 := by
        dsimp only [OccTag.stageAfter, D3Geom.stCloseWait]; exact hst_next.symm
      have hcover : ∀ tag : OccTag g K, tag.IsMilestone → tag.rankOf = r →
          tag.stageAfter = inv.stage r + 1 → tag = .closeWait r k hk := by
        intro tag hm htrk htsa
        have h1 := milestone_at_closeWait_eq hm hk (htsa.trans hst_next)
        rw [← htrk]; exact h1
      obtain ⟨htag_stage, htag_mono, hhas_tag, htag_unique⟩ :=
        lift_one_tag inv r (.closeWait r k hk) rfl hnew_sa hcover
      obtain ⟨hround_ord, hk11_ord_hist, hrecv_ord⟩ := lift_one_tag_nonEv_orders inv (.closeWait r k hk)
        (fun _ _ _ => ⟨by simp, by simp⟩) (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp)
      have harr_before : stageArrivals g K (inv.stage r) = 2 * k + 2 := by
        rw [hst, stageArrivals_in_launch g K hk (by omega)]; split_ifs <;> omega
      have harr_after : stageArrivals g K (inv.stage r + 1) = 2 * k + 2 := by
        rw [hst_next]; exact stageArrivals_at_closeWait g K hk
      have hstage_eq_arr : ∀ q, stageArrivals g K (stage' q) = stageArrivals g K (inv.stage q) := by
        intro q; by_cases hqr : q = r
        · subst hqr; simp [stage', harr_before, harr_after]
        · simp [stage', hqr]
      have htrace_eq : (c.history ++ [Occurrence.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩]).filterMap
          Occurrence.event? = c.toMachine.trace ++ [(ctaAgent r, peWaitEv ((2 * k + 2) * g.W))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hin := lift_inert_mem inv r
        (fun heq => mul_halfStride_add_ne_mul g 0 (k + 1) 1 (by omega) (by omega)
          (by unfold D3Geom.stZeroDone at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne_mul g k' (k + 1) 5 (by omega) (by omega)
          (by unfold D3Geom.stPreWriteDone at heq; omega))
        (fun k' _ t heq => mul_halfStride_add_ne_mul g k' (k + 1) (2 * (2 + t.val) + 2) (by omega)
          (by have := t.isLt; omega) (by unfold D3Geom.stSendFired at heq; omega))
        (fun k' _ lp heq => mul_halfStride_add_ne_mul g k' (k + 1) (2 * (2 + g.localWorldSize + lp.val) + 2)
          (by omega) (by have := lp.isLt; omega) (by unfold D3Geom.stRecvFired at heq; omega))
        (fun k' _ heq => mul_halfStride_add_ne_mul g k' (k + 1) (2 * (2 + 2 * g.localWorldSize) + 1)
          (by omega) (by omega) (by unfold D3Geom.stPostReadDone at heq; omega))
      exact ⟨{
        stage := stage'
        stage_le := fun q => by
          by_cases hqr : q = r
          · subst hqr; simp only [stage', Function.update_self]; omega
          · simp only [stage', Function.update_of_ne hqr]; exact inv.stage_le q
        pc_rank := hpc_rank'
        pc_other := hpc_other'
        pending_empty := inv.pending_empty
        tags := inv.tags ++ [.closeWait r k hk]
        tags_eq := by simp [inv.tags_eq, OccTag.toOcc]
        tag_stage := htag_stage
        tag_mono := htag_mono
        has_tag := hhas_tag
        tag_unique := htag_unique
        arrivals_eq := fun q => by
          change Trace.arrivals ((c.history ++ [_]).filterMap Occurrence.event?) _ _ = _
          rw [htrace_eq, arrivals_append_nonArrive (by simp [peWaitEv, Event.bump?]), hstage_eq_arr q]
          exact inv.arrivals_eq q
        bar_count := by
          change Counter.value _ ((c.history ++ [_]).filterMap Occurrence.event?) _ = _
          rw [htrace_eq, counter_value_append_nonBump (by intro b hb; simp [peWaitEv, Event.bump?] at hb), inv.bar_count]
          congr 1; exact List.map_congr_left fun q _ => (hstage_eq_arr q).symm
        phase_lock := hphase'
        round_arr_lt_wait := hround_ord
        k11_order := hin.1
        k11_send_lt_recv := hk11_ord_hist
        recvWait_lt_recvBump := hrecv_ord
        flag_mem := hin.2.1
        payload_mem := hin.2.2.1
        obs_mem := hin.2.2.2
        exterior_mem := inv.exterior_mem
        roster_ok := by
          change RosterDiscipline _ ((c.history ++ [_]).filterMap Occurrence.event?)
          rw [htrace_eq]
          exact rosterDiscipline_append_wait inv.roster_ok r (2 * k + 2) (by omega)
            (by rw [inv.arrivals_eq r, harr_before]) }⟩

/-- Main inductive step: `ReuseInv` is preserved by EVERY `step` of `d3ReuseLaunch g K w`. -/
private theorem reuseInv_step {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {c c' : Config Nat} {ch : Choice}
    (inv : ReuseInv g K w σ c) (mv : step (d3ReuseLaunch g K w) c ch c') :
    Nonempty (ReuseInv g K w σ c') := by
  have hH := g.halfStride_eq
  have hLpos := g.localWorldSize_pos
  have hSpos := g.launchStride_pos
  cases mv with
  | deliver hpend _ _ _ _ _ _ =>
    rw [inv.pending_empty] at hpend; simp at hpend
  | @segment a pc seg mem hpc hseg _ _ hrun =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hnot; rw [inv.pc_other a hnot] at hpc; cases hpc
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    rw [inv.pc_rank r] at hpc
    rw [d3ReuseLaunch_program_rank] at hseg
    rcases cursorOfStage_even hpc with ⟨hstlt, heven, rfl⟩ | ⟨hsteq, rfl⟩
    · exact reuseInv_step_seg_regular inv r hstlt heven hseg hrun
    · exact reuseInv_step_seg_done inv r hsteq hseg hrun
  | @fire a hd tl kCont final vals hpc _ hfg =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hnot; rw [inv.pc_other a hnot] at hpc; cases hpc
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    rw [inv.pc_rank r] at hpc
    obtain ⟨hstlt, hodd, hnext⟩ := cursorOfStage_odd hpc
    set pc0 := inv.stage r / 2
    have hpc_lt : pc0 < K * g.launchStride := by omega
    set k := pc0 / g.launchStride
    set rem := pc0 % g.launchStride
    have hk : k < K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hpc_lt)
    have hrem_lt : rem < g.launchStride := Nat.mod_lt pc0 hSpos
    have hpc_decomp : pc0 = k * g.launchStride + rem := by
      have := Nat.div_add_mod pc0 g.launchStride; rw [Nat.mul_comm] at this; exact this.symm
    have hst_decomp : inv.stage r = k * g.halfStride + 2 * rem + 1 := by
      have hmul : 2 * (k * g.launchStride) = k * g.halfStride := by
        unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
      omega
    unfold rankProgram at hnext
    simp only [hpc_lt, ↓reduceIte] at hnext
    split_ifs at hnext with h0 h1 hsend hrecv hclose
    · cases hnext; exact reuseInv_step_openArr inv r hk hstlt (by omega) hfg
    · cases hnext; exact reuseInv_step_openWait inv r hk hstlt (by omega) hfg
    · cases hnext
      exact reuseInv_step_sendCas inv r hk ⟨rem - 2, by omega⟩ hstlt (by dsimp only; omega) hfg
    · cases hnext
      exact reuseInv_step_recvCas inv r hk ⟨rem - (2 + g.localWorldSize), by omega⟩ hstlt (by dsimp only; omega) hfg
    · cases hnext; exact reuseInv_step_closeArr inv r hk hstlt (by omega) hfg
    · cases hnext
      have hrem_eq : rem = 3 + 2 * g.localWorldSize := by unfold D3Geom.launchStride at hrem_lt; omega
      exact reuseInv_step_closeWait inv r hk hstlt (by omega) hfg

private theorem reuseInv_of_run {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseLaunch g K w) ((d3ReuseLaunch g K w).initial σ) sched f) :
    Nonempty (ReuseInv g K w σ f) := by
  have go : ∀ {c f : Config Nat} {cs : Schedule},
      Nonempty (ReuseInv g K w σ c) → Run (d3ReuseLaunch g K w) c cs f →
      Nonempty (ReuseInv g K w σ f) := by
    intro c f cs hc hr
    induction hr with
    | nil _ => exact hc
    | cons mv _ ih => exact ih (hc.elim fun h => reuseInv_step h mv)
  exact go ⟨reuseInv_initial g K w σ⟩ run

/-! ## Section 7: Headline Positive Theorems (`SoundLaunch`, `DRF`, `Safe`, Progress, `HB`, Reuse) -/

/-- Helper: `Occurrence.program?` and `Occurrence.owner` of any `OccTag.toOcc`. -/
private theorem occTag_toOcc_program_owner {g : D3Geom} {K : Nat} (tag : OccTag g K) :
    tag.toOcc.program? = some (ctaAgent tag.rankOf) ∧ tag.toOcc.owner = ctaAgent tag.rankOf := by
  cases tag <;> simp [OccTag.toOcc, OccTag.rankOf, Occurrence.program?, Occurrence.owner,
    sendCasHead, recvCasHead]

private theorem ctaAgent_within_self {W : Nat} (r : Fin W) : (ctaAgent r).within (ctaAgent r) := rfl

private theorem ctaAgent_inj_iff {W : Nat} {r₁ r₂ : Fin W} :
    ctaAgent r₁ = ctaAgent r₂ ↔ r₁ = r₂ :=
  ⟨ctaAgent_inj, fun h => h ▸ rfl⟩

/-- Static launch soundness (`SoundLaunch`) for `d3ReuseLaunch g K w`. -/
theorem d3ReuseLaunch_sound (g : D3Geom) (K : Nat) (w : CellWrites) :
    SoundLaunch (d3ReuseLaunch g K w) where
  localNext a := by
    intro pc σ τ _ _
    unfold d3ReuseLaunch
    dsimp only
    split
    · split_ifs <;> rfl
    · rfl
  footprints a pc := by
    unfold d3ReuseLaunch
    dsimp only
    split
    · split_ifs
      · unfold rankProgram
        dsimp only
        split_ifs
        · exact zeroFlagsSeg_footprintSound g _
        · exact writePayloadSeg_footprintSound g _ _
        · exact readPeersSeg_footprintSound g _ _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
      · exact idleSeg_footprintSound _
    · exact idleSeg_footprintSound _
  pidLength a c hstart hcta := by
    unfold d3ReuseLaunch at hstart ⊢
    dsimp only at hstart ⊢
    split at hstart
    · simp [Agent.cta?] at hcta
      subst hcta; rfl
    · simp at hstart
  groups a pc s h t kCont hnext := by
    unfold d3ReuseLaunch at hnext
    dsimp only at hnext
    split at hnext
    · split_ifs at hnext with hlt
      · unfold rankProgram at hnext
        dsimp only at hnext
        split_ifs at hnext
        · cases hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
        · cases hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
        · cases hnext
          refine ⟨Or.inr ⟨ctaAgent ⟨_, hlt⟩, _, 0, 1, .sys, .relaxed, .release, rfl, rfl, rfl, rfl⟩,
            fun x hx => ?_⟩
          simp only [sendCasHead, sendCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl <;> exact ctaAgent_within_self _
        · cases hnext
          refine ⟨Or.inr ⟨ctaAgent ⟨_, hlt⟩, _, 1, 0, .sys, .acquire, .relaxed, rfl, rfl, rfl, rfl⟩,
            fun x hx => ?_⟩
          simp only [recvCasHead, recvCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl <;> exact ctaAgent_within_self _
        · cases hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
        · cases hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
      · cases hnext
    · cases hnext
  nestedPath s sched f run x hx y hy a hxa hya := by
    obtain ⟨inv⟩ := reuseInv_of_run run
    rw [inv.tags_eq, List.mem_map] at hx hy
    obtain ⟨tx, -, rfl⟩ := hx
    obtain ⟨ty, -, rfl⟩ := hy
    obtain ⟨hpx, hox⟩ := occTag_toOcc_program_owner tx
    obtain ⟨hpy, hoy⟩ := occTag_toOcc_program_owner ty
    rw [hpx, Option.some.injEq] at hxa
    rw [hpy, Option.some.injEq] at hya
    rw [hox, hoy, hxa, ← hya]
    exact Or.inl (ctaAgent_within_self _)
  uniqueThreadPath s sched f run x hx _ _ c gr t hox _ _ _ _ _ := by
    obtain ⟨inv⟩ := reuseInv_of_run run
    rw [inv.tags_eq, List.mem_map] at hx
    obtain ⟨tx, -, rfl⟩ := hx
    rw [(occTag_toOcc_program_owner tx).2] at hox
    cases hox
  rosters s sched f run :=
    (reuseInv_of_run run).elim fun inv => inv.roster_ok

/-! ### HB Edge Constructors (PO, `RoundEdge`, and K11 `SyncEdge.hb_of_readsFrom` — zero counting edges) -/

/-- Boolean predicate identifying PE-barrier arrival tags of rank `q`. -/
private def OccTag.isArrOf {g : D3Geom} {K : Nat} (q : Fin g.W) : OccTag g K → Bool
  | .openArr r _ _ => decide (r = q)
  | .closeArr r _ _ => decide (r = q)
  | _ => Bool.false

private theorem occTag_toOcc_isPeArrive {g : D3Geom} {K : Nat} (q : Fin g.W) (tag : OccTag g K) :
    (match tag.toOcc.event? with
     | some ae => decide (ae.1 = ctaAgent q ∧ ae.2.bump? = some ⟨peBarCounter, .add, 1, .shmem .release⟩)
     | none => Bool.false) = tag.isArrOf q := by
  cases tag with
  | openArr r _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, peArriveEv, Event.bump?, ctaAgent_inj_iff]
  | closeArr r _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, peArriveEv, Event.bump?, ctaAgent_inj_iff]
  | zeroFlags _ _ _ | preWrite _ _ _ | postRead _ _ _ | idle _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?]
  | openWait _ _ _ | closeWait _ _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, peWaitEv, Event.bump?]
  | sendWait _ _ _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, sendCasHead, Event.bump?]
  | sendBump _ _ _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, Event.bump?, peBarCounter]
  | recvWait _ _ _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, recvCasHead, Event.bump?]
  | recvBump _ _ _ _ =>
    simp [OccTag.toOcc, OccTag.isArrOf, Occurrence.event?, Event.bump?, peBarCounter]

private theorem countP_hist_take_arrivals {g : D3Geom} {K : Nat} (tags : List (OccTag g K))
    (n : Nat) (q : Fin g.W) :
    (((tags.map OccTag.toOcc).take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = ctaAgent q ∧ ae.2.bump? = some ⟨peBarCounter, .add, 1, .shmem .release⟩)) =
    (tags.take n).countP (OccTag.isArrOf q) := by
  rw [← List.map_take]
  induction (tags.take n) with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.filterMap_cons, List.countP_cons]
    have h1 := occTag_toOcc_isPeArrive q x
    cases he : x.toOcc.event? with
    | none =>
      rw [he] at h1
      simp only [← h1, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ih
    | some ae =>
      rw [he] at h1
      simp only [List.countP_cons, h1, ih]

private theorem nodup_length_le_of_subset {α : Type*} [DecidableEq α] {l₁ l₂ : List α}
    (hn₁ : l₁.Nodup) (hsub : ∀ x, x ∈ l₁ → x ∈ l₂) : l₁.length ≤ l₂.length := by
  induction l₁ generalizing l₂ with
  | nil => exact Nat.zero_le _
  | cons a t ih =>
    rw [List.nodup_cons] at hn₁
    have ha : a ∈ l₂ := hsub a (List.mem_cons_self ..)
    have hsub' : ∀ x, x ∈ t → x ∈ l₂.erase a := fun x hx => by
      have hne : x ≠ a := fun heq => hn₁.1 (heq ▸ hx)
      exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem _ hx))
    have hle := ih hn₁.2 hsub'
    have hlen : (l₂.erase a).length + 1 = l₂.length := by
      have := List.length_erase_of_mem ha
      have hpos : 0 < l₂.length := List.length_pos_of_mem ha
      omega
    simp only [List.length_cons]; omega

/-- Explicit list of the first `m` PE-barrier arrival tags of rank `q` (`m ≤ 2 * K`). -/
private def arrList (g : D3Geom) (K : Nat) (q : Fin g.W) : (m : Nat) → m ≤ 2 * K → List (OccTag g K)
  | 0, _ => []
  | m + 1, hm =>
    if _ : m % 2 = 0 then
      .openArr q (m / 2) (by omega) :: arrList g K q m (by omega)
    else
      .closeArr q (m / 2) (by omega) :: arrList g K q m (by omega)

private theorem arrList_length (g : D3Geom) (K : Nat) (q : Fin g.W) (m : Nat) (hm : m ≤ 2 * K) :
    (arrList g K q m hm).length = m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    unfold arrList
    split_ifs <;> simp [ih (by omega)]

private theorem roundArrStage_strict_mono (g : D3Geom) {m₁ m₂ : Nat} (hm1 : 1 ≤ m₁) (hlt : m₁ < m₂) :
    g.roundArrStage m₁ < g.roundArrStage m₂ := by
  have step1 : ∀ m, 1 ≤ m → g.roundArrStage m < g.roundArrStage (m + 1) := fun m hm =>
    Nat.lt_trans (roundArrStage_lt_roundWaitStage g m hm) (roundWaitStage_lt_next_roundArrStage g m hm)
  induction m₂ with
  | zero => omega
  | succ n ih =>
    by_cases heq : m₁ = n
    · subst heq; exact step1 m₁ hm1
    · exact Nat.lt_trans (ih (by omega)) (step1 n (by omega))

private theorem arrList_mem_iff (g : D3Geom) (K : Nat) (q : Fin g.W) (m : Nat) (hm : m ≤ 2 * K)
    (tag : OccTag g K) :
    tag ∈ arrList g K q m hm ↔
      tag.isArrOf q = Bool.true ∧
        (1 ≤ m ∧ tag.stageAfter ≤ g.roundArrStage m) := by
  have hH := g.halfStride_eq
  induction m with
  | zero =>
    simp [arrList]
  | succ m ih =>
    unfold arrList
    have ih' := ih (by omega)
    by_cases hev : m % 2 = 0
    · rw [dif_pos hev, List.mem_cons]
      have hra : g.roundArrStage (m + 1) = g.stOpenArr (m / 2) := by
        unfold D3Geom.roundArrStage
        rw [if_pos (by omega : (m + 1) % 2 = 1)]
        congr 1; omega
      constructor
      · rintro (rfl | hmem)
        · refine ⟨by simp [OccTag.isArrOf], by omega, ?_⟩
          rw [hra]; dsimp only [OccTag.stageAfter]; exact Nat.le_refl _
        · obtain ⟨harr, hm1, hle⟩ := ih'.mp hmem
          refine ⟨harr, by omega, Nat.le_trans hle ?_⟩
          rw [hra]
          have hlt := roundArrStage_strict_mono g (by omega : 1 ≤ m) (by omega : m < m + 1)
          rw [hra] at hlt; omega
      · rintro ⟨harr, -, hle⟩
        rw [hra] at hle
        cases tag with
        | openArr r k' hk' =>
          simp only [OccTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OccTag.stageAfter, D3Geom.stOpenArr] at hle
          have hk_le : k' ≤ m / 2 := by
            by_contra hgt; push Not at hgt
            have : (m / 2 + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          by_cases hkeq : k' = m / 2
          · subst hkeq; exact Or.inl rfl
          · right; apply ih'.mpr
            refine ⟨by simp [OccTag.isArrOf], by omega, ?_⟩
            unfold D3Geom.roundArrStage
            rw [if_neg (by omega : ¬ m % 2 = 1)]
            dsimp only [OccTag.stageAfter, D3Geom.stOpenArr, D3Geom.stCloseArr]
            have : k' * g.halfStride ≤ (m / 2 - 1) * g.halfStride := Nat.mul_le_mul_right _ (by omega)
            omega
        | closeArr r k' hk' =>
          simp only [OccTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OccTag.stageAfter, D3Geom.stCloseArr, D3Geom.stOpenArr] at hle
          have hk_lt : k' < m / 2 := by
            by_contra hge; push Not at hge
            have : (m / 2) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hge
            omega
          right; apply ih'.mpr
          refine ⟨by simp [OccTag.isArrOf], by omega, ?_⟩
          unfold D3Geom.roundArrStage
          rw [if_neg (by omega : ¬ m % 2 = 1)]
          dsimp only [OccTag.stageAfter, D3Geom.stCloseArr]
          have : k' * g.halfStride ≤ (m / 2 - 1) * g.halfStride := Nat.mul_le_mul_right _ (by omega)
          omega
        | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
        | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
          simp [OccTag.isArrOf] at harr
    · rw [dif_neg hev, List.mem_cons]
      have hra : g.roundArrStage (m + 1) = g.stCloseArr (m / 2) := by
        unfold D3Geom.roundArrStage
        rw [if_neg (by omega : ¬ (m + 1) % 2 = 1)]
        congr 1; omega
      constructor
      · rintro (rfl | hmem)
        · refine ⟨by simp [OccTag.isArrOf], by omega, ?_⟩
          rw [hra]; dsimp only [OccTag.stageAfter]; exact Nat.le_refl _
        · obtain ⟨harr, hm1, hle⟩ := ih'.mp hmem
          refine ⟨harr, by omega, Nat.le_trans hle ?_⟩
          have hlt := roundArrStage_strict_mono g (by omega : 1 ≤ m) (by omega : m < m + 1)
          omega
      · rintro ⟨harr, -, hle⟩
        rw [hra] at hle
        cases tag with
        | openArr r k' hk' =>
          simp only [OccTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OccTag.stageAfter, D3Geom.stOpenArr, D3Geom.stCloseArr] at hle
          have hk_le : k' ≤ m / 2 := by
            by_contra hgt; push Not at hgt
            have : (m / 2 + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          right; apply ih'.mpr
          refine ⟨by simp [OccTag.isArrOf], by omega, ?_⟩
          unfold D3Geom.roundArrStage
          rw [if_pos (by omega : m % 2 = 1)]
          dsimp only [OccTag.stageAfter, D3Geom.stOpenArr]
          have : k' * g.halfStride ≤ (m / 2) * g.halfStride := Nat.mul_le_mul_right _ hk_le
          omega
        | closeArr r k' hk' =>
          simp only [OccTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OccTag.stageAfter, D3Geom.stCloseArr] at hle
          have hk_le : k' ≤ m / 2 := by
            by_contra hgt; push Not at hgt
            have : (m / 2 + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          by_cases hkeq : k' = m / 2
          · subst hkeq; exact Or.inl rfl
          · right; apply ih'.mpr
            refine ⟨by simp [OccTag.isArrOf], by omega, ?_⟩
            unfold D3Geom.roundArrStage
            rw [if_pos (by omega : m % 2 = 1)]
            dsimp only [OccTag.stageAfter, D3Geom.stCloseArr, D3Geom.stOpenArr]
            have : (k' + 1) * g.halfStride ≤ (m / 2) * g.halfStride := Nat.mul_le_mul_right _ (by omega)
            rw [Nat.add_mul, Nat.one_mul] at this; omega
        | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
        | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
          simp [OccTag.isArrOf] at harr

private theorem arrList_nodup (g : D3Geom) (K : Nat) (q : Fin g.W) (m : Nat) (hm : m ≤ 2 * K) :
    (arrList g K q m hm).Nodup := by
  induction m with
  | zero => exact List.nodup_nil
  | succ m ih =>
    unfold arrList
    split_ifs with hev
    · rw [List.nodup_cons]
      refine ⟨fun hmem => ?_, ih (by omega)⟩
      rw [arrList_mem_iff] at hmem
      have hlt := roundArrStage_strict_mono g hmem.2.1 (by omega : m < m + 1)
      have hra : g.roundArrStage (m + 1) = g.stOpenArr (m / 2) := by
        unfold D3Geom.roundArrStage; rw [if_pos (by omega)]; congr 1; omega
      dsimp only [OccTag.stageAfter] at hmem
      omega
    · rw [List.nodup_cons]
      refine ⟨fun hmem => ?_, ih (by omega)⟩
      rw [arrList_mem_iff] at hmem
      have hlt := roundArrStage_strict_mono g hmem.2.1 (by omega : m < m + 1)
      have hra : g.roundArrStage (m + 1) = g.stCloseArr (m / 2) := by
        unfold D3Geom.roundArrStage; rw [if_neg (by omega)]; congr 1; omega
      dsimp only [OccTag.stageAfter] at hmem
      omega

private theorem inv_tags_nodup {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) : inv.tags.Nodup :=
  List.nodup_iff_injective_getElem.mpr fun i j heq => Fin.ext (inv.tag_unique i.val j.val i.isLt j.isLt heq)

private theorem occTag_isArrOf_rank_and_milestone {g : D3Geom} {K : Nat} {q : Fin g.W}
    {tag : OccTag g K} (h : tag.isArrOf q = Bool.true) :
    tag.rankOf = q ∧ tag.IsMilestone := by
  cases tag with
  | openArr r _ _ | closeArr r _ _ =>
    simp only [OccTag.isArrOf, decide_eq_true_eq] at h
    exact ⟨h, trivial⟩
  | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
  | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
    simp [OccTag.isArrOf] at h

private theorem occTag_isArrOf_eq_of_stageAfter {g : D3Geom} {K : Nat} {q : Fin g.W}
    {t₁ t₂ : OccTag g K} (h1 : t₁.isArrOf q = Bool.true) (h2 : t₂.isArrOf q = Bool.true)
    (hsa : t₁.stageAfter = t₂.stageAfter) : t₁ = t₂ := by
  have hH := g.halfStride_eq
  cases t₁ with
  | openArr r₁ k₁ hk₁ =>
    simp only [OccTag.isArrOf, decide_eq_true_eq] at h1; subst h1
    cases t₂ with
    | openArr r₂ k₂ hk₂ =>
      simp only [OccTag.isArrOf, decide_eq_true_eq] at h2; subst h2
      dsimp only [OccTag.stageAfter, D3Geom.stOpenArr] at hsa
      have := mul_halfStride_add_eq_k g k₁ k₂ 2 (by omega) (by omega); subst this; rfl
    | closeArr r₂ k₂ hk₂ =>
      simp only [OccTag.isArrOf, decide_eq_true_eq] at h2; subst h2
      dsimp only [OccTag.stageAfter, D3Geom.stOpenArr, D3Geom.stCloseArr] at hsa
      exact (mul_halfStride_add_ne g k₁ k₂ 2 (4 * g.localWorldSize + 6) (by omega) (by omega) (by omega) (by omega)).elim
    | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
    | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
      simp [OccTag.isArrOf] at h2
  | closeArr r₁ k₁ hk₁ =>
    simp only [OccTag.isArrOf, decide_eq_true_eq] at h1; subst h1
    cases t₂ with
    | openArr r₂ k₂ hk₂ =>
      simp only [OccTag.isArrOf, decide_eq_true_eq] at h2; subst h2
      dsimp only [OccTag.stageAfter, D3Geom.stOpenArr, D3Geom.stCloseArr] at hsa
      exact (mul_halfStride_add_ne g k₁ k₂ (4 * g.localWorldSize + 6) 2 (by omega) (by omega) (by omega) (by omega)).elim
    | closeArr r₂ k₂ hk₂ =>
      simp only [OccTag.isArrOf, decide_eq_true_eq] at h2; subst h2
      dsimp only [OccTag.stageAfter, D3Geom.stCloseArr] at hsa
      have := mul_halfStride_add_eq_k g k₁ k₂ (4 * g.localWorldSize + 6) (by omega) (by omega); subst this; rfl
    | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
    | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
      simp [OccTag.isArrOf] at h2
  | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
  | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
    simp [OccTag.isArrOf] at h1

/-- Program-order `HB` edge between two occurrences of the same rank (`i < j`). -/
private theorem hb_of_po {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) {i j : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hij : i < j)
    (hrk : (inv.tags[i]).rankOf = (inv.tags[j]).rankOf) (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hxi : f.history[i]? = some (inv.tags[i]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
  have hxj : f.history[j]? = some (inv.tags[j]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj]; rfl
  exact .single ⟨_, _, hxi, hxj, hij, Or.inl ⟨ctaAgent (inv.tags[i]).rankOf,
    (occTag_toOcc_program_owner _).1, hrk.symm ▸ (occTag_toOcc_program_owner _).1⟩⟩

/-- Unified `RoundEdge` helper for both opening (`m = 2*k+1`) and closing (`m = 2*k+2`) PE barriers. -/
private theorem roundEdge_of_bar {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j m : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length)
    (hm1 : 1 ≤ m) (hm2 : m ≤ 2 * K) (r₁ r₂ : Fin g.W)
    (harr_i : (inv.tags[i]).isArrOf r₁ = Bool.true ∧ (inv.tags[i]).stageAfter = g.roundArrStage m)
    (hevt_j : (inv.tags[j]).toOcc.event? = some (ctaAgent r₂, peWaitEv (m * g.W)))
    (hwait_j : (inv.tags[j]).stageAfter = g.roundWaitStage m)
    (harr_lt : ∀ (q : Fin g.W) (idx : Nat) (hidx : idx < inv.tags.length),
      (inv.tags[idx]).isArrOf q = Bool.true → (inv.tags[idx]).stageAfter = g.roundArrStage m → idx < j)
    (p : Addr) :
    RoundEdge (d3ReuseLaunch g K w) f.history p i j := by
  have hij : i < j := harr_lt r₁ i hi harr_i.1 harr_i.2
  have hxi : f.history[i]? = some (inv.tags[i]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
  have hxj : f.history[j]? = some (inv.tags[j]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj]; rfl
  have hevt_i : (inv.tags[i]).toOcc.event? = some (ctaAgent r₁, peArriveEv) := by
    cases hti : inv.tags[i] with
    | openArr r _ _ | closeArr r _ _ =>
      have h1 := harr_i.1; rw [hti] at h1
      simp only [OccTag.isArrOf, decide_eq_true_eq] at h1; subst h1
      rfl
    | zeroFlags _ _ _ | openWait _ _ _ | preWrite _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
    | recvWait _ _ _ _ | recvBump _ _ _ _ | postRead _ _ _ | closeWait _ _ _ | idle _ _ =>
      have h1 := harr_i.1; rw [hti] at h1; simp [OccTag.isArrOf] at h1
  refine ⟨peBarCounter, ctaAgent r₁, ctaAgent r₂, .shmem .release, .shmem .acquire,
    peRoster g.W, m, trivial, by simp [d3ReuseLaunch], peRoster_nodup g.W,
    mem_peRoster_iff.mpr ⟨r₁, rfl⟩, mem_peRoster_iff.mpr ⟨r₂, rfl⟩,
    rfl, hm1, hij, by rw [hxi]; exact hevt_i,
    by rw [hxj]; simp only [peRoster_length]; exact hevt_j, ?_, ?_,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, d3ReuseLaunch]⟩
  · -- Only `peRoster` members bump `peBarCounter` and only with `peArriveEv`
    intro occ hocc ae hae b hb hbc
    have hmemH : occ ∈ f.history := List.mem_of_mem_take hocc
    rw [inv.tags_eq, List.mem_map] at hmemH
    obtain ⟨tag, -, rfl⟩ := hmemH
    cases tag with
    | openArr r _ _ | closeArr r _ _ =>
      simp only [OccTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae
      exact ⟨mem_peRoster_iff.mpr ⟨r, rfl⟩, rfl⟩
    | zeroFlags _ _ _ | preWrite _ _ _ | postRead _ _ _ | idle _ _ =>
      simp [OccTag.toOcc, Occurrence.event?] at hae
    | openWait _ _ _ | closeWait _ _ _ =>
      simp only [OccTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [peWaitEv, Event.bump?] at hb
    | sendWait _ _ _ _ =>
      simp only [OccTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [sendCasHead, Event.bump?] at hb
    | recvWait _ _ _ _ =>
      simp only [OccTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [recvCasHead, Event.bump?] at hb
    | sendBump _ _ _ _ | recvBump _ _ _ _ =>
      simp only [OccTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [Event.bump?] at hb; subst hb; simp [peBarCounter] at hbc
  · -- Arrival counts: `arrivals (i + 1) (ctaAgent r₁) = m` and `∀ who ∈ peRoster, m ≤ arrivals j who`
    dsimp only
    rw [inv.tags_eq]
    refine ⟨?_, ?_⟩
    · rw [countP_hist_take_arrivals, List.countP_eq_length_filter]
      have hnd_filt : ((inv.tags.take (i + 1)).filter (OccTag.isArrOf r₁)).Nodup :=
        (inv_tags_nodup inv).take.filter _
      have hsub1 : ∀ x, x ∈ (inv.tags.take (i + 1)).filter (OccTag.isArrOf r₁) →
          x ∈ arrList g K r₁ m hm2 := by
        intro x hx
        rw [List.mem_filter] at hx
        obtain ⟨hx_take, hx_arr⟩ := hx
        rw [List.mem_iff_getElem] at hx_take
        obtain ⟨idx, hidx_lt, rfl⟩ := hx_take
        rw [List.getElem_take] at hx_arr ⊢
        have hidx_len : idx < inv.tags.length := by
          rw [List.length_take] at hidx_lt; omega
        have hidx_le : idx ≤ i := by
          rw [List.length_take] at hidx_lt; omega
        rw [arrList_mem_iff]
        refine ⟨hx_arr, hm1, ?_⟩
        by_cases heq : idx = i
        · subst heq; exact Nat.le_of_eq harr_i.2
        · have hrk_eq : (inv.tags[idx]).rankOf = (inv.tags[i]).rankOf := by
            rw [(occTag_isArrOf_rank_and_milestone hx_arr).1, (occTag_isArrOf_rank_and_milestone harr_i.1).1]
          have hle := inv.tag_mono idx i hidx_len hi (by omega) hrk_eq
          omega
      have hsub2 : ∀ x, x ∈ arrList g K r₁ m hm2 →
          x ∈ (inv.tags.take (i + 1)).filter (OccTag.isArrOf r₁) := by
        intro x hx
        rw [arrList_mem_iff] at hx
        obtain ⟨hx_arr, -, hx_le⟩ := hx
        obtain ⟨hx_rk, hx_ms⟩ := occTag_isArrOf_rank_and_milestone hx_arr
        have hsti := inv.tag_stage i hi
        rw [(occTag_isArrOf_rank_and_milestone harr_i.1).1, harr_i.2] at hsti
        obtain ⟨idx, hidx⟩ := inv.has_tag x hx_ms (by rw [hx_rk]; omega)
        have hidx_lt : idx < inv.tags.length := by
          by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx; cases hidx
        have hidx_eq : inv.tags[idx] = x := by
          rw [List.getElem?_eq_getElem hidx_lt, Option.some.injEq] at hidx; exact hidx
        have hidx_le : idx ≤ i := by
          by_contra hgt; push Not at hgt
          have hrk_eq : (inv.tags[i]).rankOf = (inv.tags[idx]).rankOf := by
            rw [(occTag_isArrOf_rank_and_milestone harr_i.1).1, hidx_eq, hx_rk]
          have hle := inv.tag_mono i idx hi hidx_lt hgt hrk_eq
          rw [harr_i.2, hidx_eq] at hle
          have hsaeq : x.stageAfter = (inv.tags[i]).stageAfter := by omega
          have hxeq : x = inv.tags[i] := occTag_isArrOf_eq_of_stageAfter hx_arr harr_i.1 hsaeq
          have := inv.tag_unique idx i hidx_lt hi (hidx_eq.trans hxeq)
          omega
        rw [List.mem_filter]
        refine ⟨?_, hx_arr⟩
        rw [List.mem_iff_getElem]
        refine ⟨idx, by rw [List.length_take]; omega, ?_⟩
        rw [List.getElem_take, hidx_eq]
      have hle1 := nodup_length_le_of_subset hnd_filt hsub1
      have hle2 := nodup_length_le_of_subset (arrList_nodup g K r₁ m hm2) hsub2
      rw [arrList_length] at hle1 hle2
      omega
    · intro who hwho
      obtain ⟨q, rfl⟩ := mem_peRoster_iff.mp hwho
      rw [countP_hist_take_arrivals, List.countP_eq_length_filter]
      have hstj := inv.tag_stage j hj
      have hpl := inv.phase_lock m hm1 hm2 ⟨(inv.tags[j]).rankOf, by rw [← hwait_j]; exact hstj⟩ q
      -- Find index `idx_m < j` of rank `q`'s `m`-th arrival tag
      have hex_m : ∃ t_m : OccTag g K, t_m ∈ arrList g K q m hm2 ∧ t_m.stageAfter = g.roundArrStage m := by
        cases m with
        | zero => omega
        | succ m0 =>
          unfold arrList
          split_ifs with hev
          · refine ⟨.openArr q (m0 / 2) (by omega), List.mem_cons_self .., ?_⟩
            unfold D3Geom.roundArrStage; rw [if_pos (by omega)]; dsimp only [OccTag.stageAfter]; congr 1; omega
          · refine ⟨.closeArr q (m0 / 2) (by omega), List.mem_cons_self .., ?_⟩
            unfold D3Geom.roundArrStage; rw [if_neg (by omega)]; dsimp only [OccTag.stageAfter]; congr 1; omega
      obtain ⟨t_m, htm_mem, htm_sa⟩ := hex_m
      have htm_arr := ((arrList_mem_iff g K q m hm2 t_m).mp htm_mem).1
      obtain ⟨htm_rk, htm_ms⟩ := occTag_isArrOf_rank_and_milestone htm_arr
      obtain ⟨idx_m, hidx_m⟩ := inv.has_tag t_m htm_ms (by rw [htm_rk, htm_sa]; exact hpl)
      have hidx_m_lt : idx_m < inv.tags.length := by
        by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx_m; cases hidx_m
      have hidx_m_eq : inv.tags[idx_m] = t_m := by
        rw [List.getElem?_eq_getElem hidx_m_lt, Option.some.injEq] at hidx_m; exact hidx_m
      have hidx_m_lt_j : idx_m < j := harr_lt q idx_m hidx_m_lt (hidx_m_eq ▸ htm_arr) (hidx_m_eq ▸ htm_sa)
      have hsub : ∀ x, x ∈ arrList g K q m hm2 → x ∈ (inv.tags.take j).filter (OccTag.isArrOf q) := by
        intro x hx
        rw [arrList_mem_iff] at hx
        obtain ⟨hx_arr, -, hx_le⟩ := hx
        obtain ⟨hx_rk, hx_ms⟩ := occTag_isArrOf_rank_and_milestone hx_arr
        obtain ⟨idx, hidx⟩ := inv.has_tag x hx_ms (by rw [hx_rk]; omega)
        have hidx_lt : idx < inv.tags.length := by
          by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx; cases hidx
        have hidx_eq : inv.tags[idx] = x := by
          rw [List.getElem?_eq_getElem hidx_lt, Option.some.injEq] at hidx; exact hidx
        have hidx_le_m : idx ≤ idx_m := by
          by_contra hgt; push Not at hgt
          have hrk_eq : (inv.tags[idx_m]).rankOf = (inv.tags[idx]).rankOf := by
            rw [hidx_m_eq, htm_rk, hidx_eq, hx_rk]
          have hle := inv.tag_mono idx_m idx hidx_m_lt hidx_lt hgt hrk_eq
          rw [hidx_m_eq, htm_sa, hidx_eq] at hle
          have hxeq : x = t_m := occTag_isArrOf_eq_of_stageAfter hx_arr htm_arr (by omega)
          have := inv.tag_unique idx idx_m hidx_lt hidx_m_lt (hidx_eq.trans (hxeq.trans hidx_m_eq.symm))
          omega
        rw [List.mem_filter]
        refine ⟨?_, hx_arr⟩
        rw [List.mem_iff_getElem]
        refine ⟨idx, by rw [List.length_take]; omega, ?_⟩
        rw [List.getElem_take, hidx_eq]
      have hle := nodup_length_le_of_subset (arrList_nodup g K q m hm2) hsub
      rw [arrList_length] at hle
      exact hle

/-- `HB` edge across opening PE barrier (`L142`) of launch `k`. -/
private theorem hb_of_open_round {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j k : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (r₁ r₂ : Fin g.W)
    (ht_i : inv.tags[i] = .openArr r₁ k hk) (ht_j : inv.tags[j] = .openWait r₂ k hk) (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hH := g.halfStride_eq
  have hround : RoundEdge (d3ReuseLaunch g K w) f.history p i j := by
    apply roundEdge_of_bar inv hi hj (m := 2 * k + 1) (by omega) (by omega) r₁ r₂
    · rw [ht_i]; refine ⟨by simp [OccTag.isArrOf], ?_⟩
      unfold D3Geom.roundArrStage; rw [if_pos (by omega)]; dsimp only [OccTag.stageAfter]; congr 1; omega
    · rw [ht_j]; rfl
    · rw [ht_j]; unfold D3Geom.roundWaitStage; rw [if_pos (by omega)]; dsimp only [OccTag.stageAfter]; congr 1; omega
    · intro q idx hidx harr hsa
      have hra : g.roundArrStage (2 * k + 1) = g.stOpenArr k := by
        unfold D3Geom.roundArrStage; rw [if_pos (by omega)]; congr 1; omega
      rw [hra] at hsa
      have heq_tag : inv.tags[idx] = .openArr q k hk :=
        occTag_isArrOf_eq_of_stageAfter harr (by simp [OccTag.isArrOf]) hsa
      exact inv.round_arr_lt_wait idx j hidx hj k hk q r₂ (Or.inl ⟨heq_tag, ht_j⟩)
  have hxi : f.history[i]? = some (inv.tags[i]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
  have hxj : f.history[j]? = some (inv.tags[j]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj]; rfl
  exact .single ⟨_, _, hxi, hxj, inv.round_arr_lt_wait i j hi hj k hk r₁ r₂ (Or.inl ⟨ht_i, ht_j⟩),
    Or.inr (Or.inl hround)⟩

/-- `HB` edge across closing PE barrier (`L310`) of launch `k`. -/
private theorem hb_of_close_round {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j k : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (r₁ r₂ : Fin g.W)
    (ht_i : inv.tags[i] = .closeArr r₁ k hk) (ht_j : inv.tags[j] = .closeWait r₂ k hk) (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hH := g.halfStride_eq
  have hround : RoundEdge (d3ReuseLaunch g K w) f.history p i j := by
    apply roundEdge_of_bar inv hi hj (m := 2 * k + 2) (by omega) (by omega) r₁ r₂
    · rw [ht_i]; refine ⟨by simp [OccTag.isArrOf], ?_⟩
      unfold D3Geom.roundArrStage; rw [if_neg (by omega)]; dsimp only [OccTag.stageAfter]; congr 1; omega
    · rw [ht_j]; rfl
    · rw [ht_j]; unfold D3Geom.roundWaitStage; rw [if_neg (by omega)]; dsimp only [OccTag.stageAfter]; congr 1; omega
    · intro q idx hidx harr hsa
      have hra : g.roundArrStage (2 * k + 2) = g.stCloseArr k := by
        unfold D3Geom.roundArrStage; rw [if_neg (by omega)]; congr 1; omega
      rw [hra] at hsa
      have heq_tag : inv.tags[idx] = .closeArr q k hk :=
        occTag_isArrOf_eq_of_stageAfter harr (by simp [OccTag.isArrOf]) hsa
      exact inv.round_arr_lt_wait idx j hidx hj k hk q r₂ (Or.inr ⟨heq_tag, ht_j⟩)
  have hxi : f.history[i]? = some (inv.tags[i]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
  have hxj : f.history[j]? = some (inv.tags[j]).toOcc := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj]; rfl
  exact .single ⟨_, _, hxi, hxj, inv.round_arr_lt_wait i j hi hj k hk r₁ r₂ (Or.inr ⟨ht_i, ht_j⟩),
    Or.inr (Or.inl hround)⟩

/-- Helper: strict order `i < j` for two tags of the same rank when `stageAfter i < stageAfter j`. -/
private theorem lt_of_same_rank_stageAfter_lt {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) {i j : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length)
    (hrk : (inv.tags[i]).rankOf = (inv.tags[j]).rankOf)
    (hlt : (inv.tags[i]).stageAfter < (inv.tags[j]).stageAfter) : i < j := by
  by_contra hge; push Not at hge
  by_cases heq : i = j
  · subst heq; omega
  · have hle := inv.tag_mono j i hj hi (by omega) hrk.symm
    omega

/-- Helper: compose `HB` through opening PE barrier of launch `k`. -/
private theorem hb_via_open {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j k : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (h1 : (inv.tags[i]).stageAfter < g.stOpenArr k)
    (h2 : g.stOpenWait k < (inv.tags[j]).stageAfter) (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hstj := inv.tag_stage j hj
  set r₁ := (inv.tags[i]).rankOf
  set r₂ := (inv.tags[j]).rankOf
  have hopenW : g.stOpenWait k ≤ inv.stage r₂ := by omega
  have hopenA : g.stOpenArr k ≤ inv.stage r₁ := phase_lock_open inv hk hopenW r₁
  obtain ⟨ia, hia⟩ := inv.has_tag (.openArr r₁ k hk) trivial hopenA
  obtain ⟨iw, hiw⟩ := inv.has_tag (.openWait r₂ k hk) trivial hopenW
  have hia_lt : ia < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hia; cases hia
  have hiw_lt : iw < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiw; cases hiw
  have hia_eq : inv.tags[ia] = .openArr r₁ k hk := by
    rw [List.getElem?_eq_getElem hia_lt, Option.some.injEq] at hia; exact hia
  have hiw_eq : inv.tags[iw] = .openWait r₂ k hk := by
    rw [List.getElem?_eq_getElem hiw_lt, Option.some.injEq] at hiw; exact hiw
  have hi_ia : i < ia := lt_of_same_rank_stageAfter_lt inv hi hia_lt
    (by rw [hia_eq]; rfl) (by rw [hia_eq]; exact h1)
  have hiw_j : iw < j := lt_of_same_rank_stageAfter_lt inv hiw_lt hj
    (by rw [hiw_eq]; rfl) (by rw [hiw_eq]; exact h2)
  exact Relation.TransGen.trans
    (Relation.TransGen.trans
      (hb_of_po inv hi hia_lt hi_ia (by rw [hia_eq]; rfl) p)
      (hb_of_open_round inv hia_lt hiw_lt hk r₁ r₂ hia_eq hiw_eq p))
    (hb_of_po inv hiw_lt hj hiw_j (by rw [hiw_eq]; rfl) p)

/-- Helper: compose `HB` through closing PE barrier of launch `k`. -/
private theorem hb_via_close {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j k : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (h1 : (inv.tags[i]).stageAfter < g.stCloseArr k)
    (h2 : g.stCloseWait k < (inv.tags[j]).stageAfter) (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hstj := inv.tag_stage j hj
  set r₁ := (inv.tags[i]).rankOf
  set r₂ := (inv.tags[j]).rankOf
  have hcloseW : g.stCloseWait k ≤ inv.stage r₂ := by omega
  have hcloseA : g.stCloseArr k ≤ inv.stage r₁ := phase_lock_close inv hk hcloseW r₁
  obtain ⟨ia, hia⟩ := inv.has_tag (.closeArr r₁ k hk) trivial hcloseA
  obtain ⟨iw, hiw⟩ := inv.has_tag (.closeWait r₂ k hk) trivial hcloseW
  have hia_lt : ia < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hia; cases hia
  have hiw_lt : iw < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiw; cases hiw
  have hia_eq : inv.tags[ia] = .closeArr r₁ k hk := by
    rw [List.getElem?_eq_getElem hia_lt, Option.some.injEq] at hia; exact hia
  have hiw_eq : inv.tags[iw] = .closeWait r₂ k hk := by
    rw [List.getElem?_eq_getElem hiw_lt, Option.some.injEq] at hiw; exact hiw
  have hi_ia : i < ia := lt_of_same_rank_stageAfter_lt inv hi hia_lt
    (by rw [hia_eq]; rfl) (by rw [hia_eq]; exact h1)
  have hiw_j : iw < j := lt_of_same_rank_stageAfter_lt inv hiw_lt hj
    (by rw [hiw_eq]; rfl) (by rw [hiw_eq]; exact h2)
  exact Relation.TransGen.trans
    (Relation.TransGen.trans
      (hb_of_po inv hi hia_lt hi_ia (by rw [hia_eq]; rfl) p)
      (hb_of_close_round inv hia_lt hiw_lt hk r₁ r₂ hia_eq hiw_eq p))
    (hb_of_po inv hiw_lt hj hiw_j (by rw [hiw_eq]; rfl) p)

/-- K11 CAS `HB` edge via CUDA `.atomic .sys` `SyncEdge.hb_of_readsFrom` on `flagCell d lp`. -/
private theorem hb_of_k11_cas {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j k : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (d : Fin g.W) (lp : Fin g.localWorldSize)
    (ht_i : inv.tags[i] = .sendBump (g.peerOf d lp) k hk (g.localRankOf d))
    (ht_j : inv.tags[j] = .recvWait d k hk lp) (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hH := g.halfStride_eq
  set s := g.peerOf d lp
  have hcell_eq : g.flagCell (g.peerOf s (g.localRankOf d)) (g.localRankOf s) = g.flagCell d lp := by
    rw [g.peerOf_localRankOf_symm, g.localRankOf_peerOf]
  have hsync : SyncEdge (d3ReuseLaunch g K w).reach p
      (ctaAgent s, .bump ⟨.word (g.flagCell d lp), .set, 1, .atomic .sys .release⟩)
      (ctaAgent d, .wait (.word (g.flagCell d lp)) .eq 1 (.atomic .sys .acquire)) :=
    ⟨.word (g.flagCell d lp), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
  have hxi : (f.history[i]? >>= Occurrence.event?) =
      some (ctaAgent s, .bump ⟨.word (g.flagCell d lp), .set, 1, .atomic .sys .release⟩) := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi, ht_i]
    simp only [Option.map_some, OccTag.toOcc, hcell_eq]; rfl
  have hxj : (f.history[j]? >>= Occurrence.event?) =
      some (ctaAgent d, .wait (.word (g.flagCell d lp)) .eq 1 (.atomic .sys .acquire)) := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj, ht_j]
    simp only [Option.map_some, OccTag.toOcc, recvCasHead]; rfl
  have hrf : ReadsFrom f.history i j (.word (g.flagCell d lp)) := by
    refine ⟨inv.k11_send_lt_recv i j hi hj d k hk lp ht_i ht_j, ?_, by simp [Counter.IsBarrier]⟩
    intro idx x hi_idx hidx_j hx
    have hidx_lt : idx < inv.tags.length := by
      by_contra hge; rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_none (by omega)] at hx; cases hx
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hidx_lt, Option.map_some, Option.some.injEq] at hx
    subst hx
    intro ak m hacc hwr
    cases htid : inv.tags[idx] with
    | openArr _ _ _ | openWait _ _ _ | closeArr _ _ _ | closeWait _ _ _ =>
      rw [htid] at hacc
      simp [OccTag.toOcc, Occurrence.access, peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hacc
    | idle _ _ =>
      rw [htid] at hacc
      cases ak <;> cases m <;> simp [OccTag.toOcc, Occurrence.access] at hacc
    | sendWait _ _ _ _ =>
      rw [htid] at hacc
      simp only [OccTag.toOcc, Occurrence.access, sendCasHead, Event.accesses,
        List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hak : ak = .load := congrArg Prod.fst hacc
      subst hak; simp [AccessKind.writes] at hwr
    | recvWait _ _ _ _ =>
      rw [htid] at hacc
      simp only [OccTag.toOcc, Occurrence.access, recvCasHead, Event.accesses,
        List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hak : ak = .load := congrArg Prod.fst hacc
      subst hak; simp [AccessKind.writes] at hwr
    | preWrite r' k' _ =>
      rw [htid] at hacc
      cases ak <;> cases m <;> simp [OccTag.toOcc, Occurrence.access, D3Geom.flagCell] at hacc
    | postRead r' k' _ =>
      rw [htid] at hacc
      cases ak <;> cases m <;> simp [OccTag.toOcc, Occurrence.access, D3Geom.flagCell] at hacc
      · simp [AccessKind.writes] at hwr
    | zeroFlags d' k' hk' =>
      exfalso
      rw [htid] at hacc
      cases ak <;> cases m <;> simp [OccTag.toOcc, Occurrence.access, D3Geom.flagCell] at hacc
      have hd_eq : d' = d := Fin.ext hacc.1.symm
      subst hd_eq
      by_cases hle : k' ≤ k
      · have hlt_i : idx < i := HB.lt (hb_via_open inv hidx_lt hi hk
          (by rw [htid]; dsimp only [OccTag.stageAfter, D3Geom.stZeroDone, D3Geom.stOpenArr]
              have : k' * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ hle; omega)
          (by rw [ht_i]; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait, D3Geom.stSendFired]; omega) p)
        omega
      · have hgt : k < k' := by omega
        have hlt_idx : j < idx := lt_of_same_rank_stageAfter_lt inv hj hidx_lt
          (by rw [ht_j, htid]; rfl)
          (by rw [ht_j, htid]; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired, D3Geom.stZeroDone]
              have : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
              rw [Nat.add_mul, Nat.one_mul] at this; have := lp.isLt; omega)
        omega
    | sendBump s' k' hk' t' =>
      exfalso
      rw [htid] at hacc
      simp only [OccTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses,
        List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hcell : g.flagCell d lp = g.flagCell (g.peerOf s' t') (g.localRankOf s') :=
        congrArg (fun x => x.2.1) hacc
      obtain ⟨hd_eq, hlp_eq⟩ := g.flagCell_inj hcell
      have hs_eq : s' = s := by
        dsimp only [s]; rw [hd_eq, hlp_eq]
        exact (g.peerOf_localRankOf_symm s' t').symm
      have ht_eq : t' = g.localRankOf d := by
        rw [hd_eq, g.localRankOf_peerOf]
      subst hs_eq; subst ht_eq
      by_cases hkeq : k' = k
      · subst hkeq
        have := inv.tag_unique idx i hidx_lt hi (htid.trans ht_i.symm)
        omega
      · by_cases hlt : k' < k
        · have hlt_i : idx < i := lt_of_same_rank_stageAfter_lt inv hidx_lt hi
            (by rw [htid, ht_i]; rfl)
            (by rw [htid, ht_i]; dsimp only [OccTag.stageAfter, D3Geom.stSendFired]
                have : (k' + 1) * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ hlt
                rw [Nat.add_mul, Nat.one_mul] at this; omega)
          omega
        · have hgt : k < k' := by omega
          have hlt_idx : j < idx := HB.lt (hb_via_close inv hj hidx_lt hk
            (by rw [ht_j]; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired, D3Geom.stCloseArr]
                have := lp.isLt; omega)
            (by rw [htid]; dsimp only [OccTag.stageAfter, D3Geom.stCloseWait, D3Geom.stSendFired]
                have : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
                omega) p)
          omega
    | recvBump d' k' hk' lp' =>
      exfalso
      rw [htid] at hacc
      simp only [OccTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses,
        List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hcell : g.flagCell d lp = g.flagCell d' lp' := congrArg (fun x => x.2.1) hacc
      obtain ⟨hd_eq, hlp_eq⟩ := g.flagCell_inj hcell
      subst hd_eq; subst hlp_eq
      by_cases hkeq : k' = k
      · subst hkeq
        have := inv.recvWait_lt_recvBump j idx hj hidx_lt d k' hk' lp ht_j htid
        omega
      · by_cases hlt : k' < k
        · have hlt_i : idx < i := HB.lt (hb_via_open inv hidx_lt hi hk
            (by rw [htid]; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired, D3Geom.stOpenArr]
                have : (k' + 1) * g.halfStride ≤ k * g.halfStride := Nat.mul_le_mul_right _ hlt
                rw [Nat.add_mul, Nat.one_mul] at this; have := lp.isLt; omega)
            (by rw [ht_i]; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait, D3Geom.stSendFired]; omega) p)
          omega
        · have hgt : k < k' := by omega
          have hlt_idx : j < idx := lt_of_same_rank_stageAfter_lt inv hj hidx_lt
            (by rw [ht_j, htid]; rfl)
            (by rw [ht_j, htid]; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired]
                have : (k + 1) * g.halfStride ≤ k' * g.halfStride := Nat.mul_le_mul_right _ hgt
                rw [Nat.add_mul, Nat.one_mul] at this; have := lp.isLt; omega)
          omega
  exact SyncEdge.hb_of_readsFrom hsync hxi hxj rfl hrf

/-- Compose `HB` across launch-`k` K11 intra-node CAS barrier (`s` → `d`, same node). -/
private theorem hb_via_k11 {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f)
    {i j k : Nat} (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (hsame : g.nodeOf (inv.tags[i]).rankOf = g.nodeOf (inv.tags[j]).rankOf)
    (h1 : (inv.tags[i]).stageAfter < g.stSendFired k (g.localRankOf (inv.tags[j]).rankOf))
    (h2 : g.stRecvFired k (g.localRankOf (inv.tags[i]).rankOf) < (inv.tags[j]).stageAfter)
    (p : Addr) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hstj := inv.tag_stage j hj
  set s := (inv.tags[i]).rankOf
  set d := (inv.tags[j]).rankOf
  set lp := g.localRankOf s
  have hs_peer : g.peerOf d lp = s := g.peerOf_localRankOf_of_sameNode hsame.symm
  have hrecvD : g.stRecvFired k lp ≤ inv.stage d := by omega
  have hsendS : g.stSendFired k (g.localRankOf d) ≤ inv.stage s := by
    have := inv.k11_order d k hk lp hrecvD
    rwa [hs_peer] at this
  obtain ⟨isb, hisb⟩ := inv.has_tag (.sendBump (g.peerOf d lp) k hk (g.localRankOf d)) trivial
    (by dsimp only [OccTag.stageAfter, OccTag.rankOf]; rw [hs_peer]; exact hsendS)
  obtain ⟨irw, hirw⟩ := inv.has_tag (.recvWait d k hk lp) trivial hrecvD
  have hisb_lt : isb < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hisb; cases hisb
  have hirw_lt : irw < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hirw; cases hirw
  have hisb_eq : inv.tags[isb] = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) := by
    rw [List.getElem?_eq_getElem hisb_lt, Option.some.injEq] at hisb; exact hisb
  have hirw_eq : inv.tags[irw] = .recvWait d k hk lp := by
    rw [List.getElem?_eq_getElem hirw_lt, Option.some.injEq] at hirw; exact hirw
  have hi_isb : i < isb := lt_of_same_rank_stageAfter_lt inv hi hisb_lt
    (by rw [hisb_eq]; dsimp only [OccTag.rankOf]; exact hs_peer.symm)
    (by rw [hisb_eq]; exact h1)
  have hirw_j : irw < j := lt_of_same_rank_stageAfter_lt inv hirw_lt hj
    (by rw [hirw_eq]; rfl) (by rw [hirw_eq]; exact h2)
  exact Relation.TransGen.trans
    (Relation.TransGen.trans
      (hb_of_po inv hi hisb_lt hi_isb (by rw [hisb_eq]; dsimp only [OccTag.rankOf]; exact hs_peer.symm) p)
      (hb_of_k11_cas inv hisb_lt hirw_lt hk d lp hisb_eq hirw_eq p))
    (hb_of_po inv hirw_lt hj hirw_j (by rw [hirw_eq]; rfl) p)

/-! ### Data-Race Freedom (`DRF`), Fault Freedom (`¬ Fault`), and `Safe` -/

/-- Classification of memory accesses made by any `OccTag`. -/
private inductive TagAccess (g : D3Geom) (K : Nat) (p : Addr) (ak : AccessKind) (m : Mode) :
    OccTag g K → Prop where
  | zeroFlags (r k hk) :
      p.space = .global r.val → p.region = ("signal_pad" : RegionName) → p.offset < g.padZeroLen →
      ak = .store → m = .plain → TagAccess g K p ak m (.zeroFlags r k hk)
  | preWrite (r k hk) :
      p = payloadCell r → ak = .store → m = .plain → TagAccess g K p ak m (.preWrite r k hk)
  | sendWait (r k hk t) :
      p = g.flagCell (g.peerOf r t) (g.localRankOf r) → ak = .load → m = .atomic .sys .relaxed →
      TagAccess g K p ak m (.sendWait r k hk t)
  | sendBump (r k hk t) :
      p = g.flagCell (g.peerOf r t) (g.localRankOf r) → ak = .store → m = .atomic .sys .release →
      TagAccess g K p ak m (.sendBump r k hk t)
  | recvWait (r k hk lp) :
      p = g.flagCell r lp → ak = .load → m = .atomic .sys .acquire →
      TagAccess g K p ak m (.recvWait r k hk lp)
  | recvBump (r k hk lp) :
      p = g.flagCell r lp → ak = .store → m = .atomic .sys .relaxed →
      TagAccess g K p ak m (.recvBump r k hk lp)
  | postReadPayload (r k hk) (t : Fin g.localWorldSize) :
      p = payloadCell (g.peerOf r t) → ak = .load → m = .plain →
      TagAccess g K p ak m (.postRead r k hk)
  | postReadPad (r k hk) (t : Fin g.localWorldSize) :
      p = g.padSignalCell (g.peerOf r t) → ak = .load → m = .plain →
      TagAccess g K p ak m (.postRead r k hk)
  | postReadObs (r k hk) (t : Fin g.localWorldSize) :
      p = g.obsCell r t k → ak = .store → m = .plain →
      TagAccess g K p ak m (.postRead r k hk)

private theorem tagAccess_of_toOcc {g : D3Geom} {K : Nat} {tag : OccTag g K} {p : Addr}
    {ak : AccessKind} {m : Mode} (h : tag.toOcc.access p ak m) : TagAccess g K p ak m tag := by
  cases tag with
  | openArr _ _ _ | openWait _ _ _ | closeArr _ _ _ | closeWait _ _ _ =>
    simp [OccTag.toOcc, Occurrence.access, peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at h
  | idle _ _ =>
    cases ak <;> cases m <;> simp [OccTag.toOcc, Occurrence.access] at h
  | zeroFlags r k hk =>
    cases ak <;> cases m <;> simp only [OccTag.toOcc, Occurrence.access] at h <;> try exact False.elim h
    exact .zeroFlags r k hk h.1 h.2.1 (of_decide_eq_true h.2.2) rfl rfl
  | preWrite r k hk =>
    cases ak <;> cases m <;> simp only [OccTag.toOcc, Occurrence.access] at h <;> try exact False.elim h
    have hp : p = payloadCell r := by
      cases p; rcases h with ⟨rfl, rfl, h3⟩
      have h3' := of_decide_eq_true h3; subst h3'; rfl
    exact .preWrite r k hk hp rfl rfl
  | sendWait r k hk t =>
    simp only [OccTag.toOcc, Occurrence.access, sendCasHead, Event.accesses,
      List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    exact .sendWait r k hk t rfl rfl rfl
  | sendBump r k hk t =>
    simp only [OccTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses,
      List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    exact .sendBump r k hk t rfl rfl rfl
  | recvWait r k hk lp =>
    simp only [OccTag.toOcc, Occurrence.access, recvCasHead, Event.accesses,
      List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    exact .recvWait r k hk lp rfl rfl rfl
  | recvBump r k hk lp =>
    simp only [OccTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses,
      List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    exact .recvBump r k hk lp rfl rfl rfl
  | postRead r k hk =>
    cases ak <;> cases m <;> simp only [OccTag.toOcc, Occurrence.access] at h <;> try exact False.elim h
    · obtain ⟨t, hp | hp⟩ := h
      · exact .postReadPayload r k hk t hp rfl rfl
      · exact .postReadPad r k hk t hp rfl rfl
    · obtain ⟨hsp, hreg, hoff⟩ := h
      have hoff' := of_decide_eq_true hoff
      have hlt : p.offset - k * g.localWorldSize < g.localWorldSize := by
        rw [Nat.add_mul, Nat.one_mul] at hoff'; omega
      refine .postReadObs r k hk ⟨p.offset - k * g.localWorldSize, hlt⟩ ?_ rfl rfl
      cases p; dsimp only [D3Geom.obsCell] at hsp hreg hoff' ⊢
      subst hsp; subst hreg; congr 1; omega

/-- Helper: ordering between `zeroFlags d k₁` and any post-`openWait` / pre-`closeArr` tag of `s` (`k₂`). -/
private theorem hb_zero_vs_launch_body {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) {i j : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hij : i < j)
    {k₁ k₂ : Nat} (_hk₁ : k₁ < K) (hk₂ : k₂ < K) (p : Addr)
    (h1 : (inv.tags[i]).stageAfter = g.stZeroDone k₁)
    (h2a : g.stOpenWait k₂ < (inv.tags[j]).stageAfter)
    (h2b : (inv.tags[j]).stageAfter < g.stCloseArr k₂) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hH := g.halfStride_eq
  by_cases hle : k₁ ≤ k₂
  · exact hb_via_open inv hi hj hk₂
      (by rw [h1]; unfold D3Geom.stZeroDone D3Geom.stOpenArr
          have : k₁ * g.halfStride ≤ k₂ * g.halfStride := Nat.mul_le_mul_right _ hle; omega)
      h2a p
  · exfalso
    have hgt : k₂ < k₁ := by omega
    have hji : j < i := HB.lt (hb_via_close inv hj hi hk₂ h2b
      (by rw [h1]; unfold D3Geom.stCloseWait D3Geom.stZeroDone
          have : (k₂ + 1) * g.halfStride ≤ k₁ * g.halfStride := Nat.mul_le_mul_right _ hgt
          omega) p)
    omega

/-- Symmetric helper: ordering when a launch-body tag (`k₁`) precedes `zeroFlags` (`k₂`). -/
private theorem hb_launch_body_vs_zero {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) {i j : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hij : i < j)
    {k₁ k₂ : Nat} (hk₁ : k₁ < K) (_hk₂ : k₂ < K) (p : Addr)
    (h1a : g.stOpenWait k₁ < (inv.tags[i]).stageAfter)
    (h1b : (inv.tags[i]).stageAfter < g.stCloseArr k₁)
    (h2 : (inv.tags[j]).stageAfter = g.stZeroDone k₂) :
    HB (d3ReuseLaunch g K w) f.history p i j := by
  have hH := g.halfStride_eq
  by_cases hlt : k₁ < k₂
  · exact hb_via_close inv hi hj hk₁ h1b
      (by rw [h2]; unfold D3Geom.stCloseWait D3Geom.stZeroDone
          have : (k₁ + 1) * g.halfStride ≤ k₂ * g.halfStride := Nat.mul_le_mul_right _ hlt
          omega) p
  · exfalso
    have hle : k₂ ≤ k₁ := by omega
    have hji : j < i := HB.lt (hb_via_open inv hj hi hk₁
      (by rw [h2]; unfold D3Geom.stZeroDone D3Geom.stOpenArr
          have : k₂ * g.halfStride ≤ k₁ * g.halfStride := Nat.mul_le_mul_right _ hle; omega)
      h1a p)
    omega

/-- Data-race freedom (`DRF`) of `d3ReuseLaunch g K w` from ANY initial state `σ` (even dirty!),
using ONLY program order, opening/closing `RoundEdge`s, and K11's CUDA `.atomic .sys` `SyncEdge`. -/
theorem d3ReuseLaunch_drf (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    DRF (d3ReuseLaunch g K w) σ := by
  intro sched f run hrace
  obtain ⟨inv⟩ := reuseInv_of_run run
  obtain ⟨i, j, x, y, p, ak1, ak2, m1, m2, hij, hxi, hxj, hacc1, hacc2, hwr, hnotAt, hnotHB⟩ := hrace
  have hH := g.halfStride_eq
  have hi : i < inv.tags.length := by
    by_contra hge; rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_none (by omega)] at hxi; cases hxi
  have hj : j < inv.tags.length := by
    by_contra hge; rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_none (by omega)] at hxj; cases hxj
  rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi, Option.map_some, Option.some.injEq] at hxi
  rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.some.injEq] at hxj
  subst hxi; subst hxj
  by_cases hrk : (inv.tags[i]).rankOf = (inv.tags[j]).rankOf
  · exact hnotHB (hb_of_po inv hi hj hij hrk p)
  · have hta1 := tagAccess_of_toOcc hacc1
    have hta2 := tagAccess_of_toOcc hacc2
    have hatom_sys : ∀ o₁ o₂, Mode.AtomicFor (inv.tags[i]).toOcc.owner (inv.tags[j]).toOcc.owner
        (.atomic .sys o₁) (.atomic .sys o₂) := fun _ _ => ⟨trivial, trivial⟩
    -- Generalize indexed tags so dependent `cases` succeeds cleanly
    have h1_stage : ∀ t1 t2, inv.tags[i] = t1 → inv.tags[j] = t2 →
        TagAccess g K p ak1 m1 t1 → TagAccess g K p ak2 m2 t2 → False := by
      intro t1 t2 ht1 ht2 hta1' hta2'
      cases hta1' with
      | zeroFlags r₁ k₁ hk₁ hsp1 hreg1 _ _ _ =>
        cases hta2' with
        | zeroFlags r₂ _ _ hsp2 _ _ _ _ =>
          rw [hsp1] at hsp2
          exact hrk (by rw [ht1, ht2]; dsimp only [OccTag.rankOf]; exact Fin.ext (Space.global.inj hsp2))
        | preWrite _ _ _ hp2 _ _ =>
          rw [hp2] at hreg1; simp [payloadCell] at hreg1
        | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp2] at hreg1; simp [payloadCell] at hreg1
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp2] at hreg1; simp [D3Geom.obsCell] at hreg1
        | recvWait r₂ _ _ _ hp2 _ _ | recvBump r₂ _ _ _ hp2 _ _ =>
          rw [hp2] at hsp1; simp only [D3Geom.flagCell] at hsp1
          exact hrk (by rw [ht1, ht2]; dsimp only [OccTag.rankOf]; exact Fin.ext (Space.global.inj hsp1).symm)
        | sendWait r₂ k₂ hk₂ t₂ _ _ _ | sendBump r₂ k₂ hk₂ t₂ _ _ _ =>
          exact hnotHB (hb_zero_vs_launch_body inv hi hj hij hk₁ hk₂ p (by rw [ht1]; rfl)
            (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait, D3Geom.stSendFired]; omega)
            (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stSendFired, D3Geom.stCloseArr]; have := t₂.isLt; omega))
        | postReadPad r₂ k₂ hk₂ _ _ _ _ =>
          exact hnotHB (hb_zero_vs_launch_body inv hi hj hij hk₁ hk₂ p (by rw [ht1]; rfl)
            (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait, D3Geom.stPostReadDone]; omega)
            (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone, D3Geom.stCloseArr]; omega))
      | preWrite r₁ k₁ hk₁ hp1 _ _ =>
        cases hta2' with
        | zeroFlags _ _ _ _ hreg2 _ _ _ =>
          rw [hp1] at hreg2; simp [payloadCell] at hreg2
        | preWrite r₂ _ _ hp2 _ _ =>
          rw [hp1] at hp2
          exact hrk (by rw [ht1, ht2]; dsimp only [OccTag.rankOf]; exact Fin.ext (Space.global.inj (congrArg Addr.space hp2)))
        | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.flagCell] at hp2
        | postReadPad _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.padSignalCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.obsCell] at hp2
        | postReadPayload r₂ k₂ hk₂ t₂ hp2 _ _ =>
          rw [hp1] at hp2
          have hr_eq : r₁ = g.peerOf r₂ t₂ := Fin.ext (Space.global.inj (congrArg Addr.space hp2))
          have hsame : g.nodeOf r₁ = g.nodeOf r₂ := hr_eq ▸ g.nodeOf_peerOf r₂ t₂
          by_cases hlt : k₁ < k₂
          · exact hnotHB (hb_via_close inv hi hj hk₁
              (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone, D3Geom.stCloseArr]; omega)
              (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stCloseWait, D3Geom.stPostReadDone]
                  have : (k₁ + 1) * g.halfStride ≤ k₂ * g.halfStride := Nat.mul_le_mul_right _ hlt; omega) p)
          · by_cases heq : k₁ = k₂
            · subst heq
              exact hnotHB (hb_via_k11 inv hi hj hk₁ (by rw [ht1, ht2]; exact hsame)
                (by rw [ht1, ht2]; dsimp only [OccTag.stageAfter, OccTag.rankOf, D3Geom.stPreWriteDone, D3Geom.stSendFired]; omega)
                (by rw [ht1, ht2]; dsimp only [OccTag.stageAfter, OccTag.rankOf, D3Geom.stRecvFired, D3Geom.stPostReadDone]
                    have := (g.localRankOf r₁).isLt; omega) p)
            · have hgt : k₂ < k₁ := by omega
              have hji : j < i := HB.lt (hb_via_close inv hj hi hk₂
                (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone, D3Geom.stCloseArr]; omega)
                (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stCloseWait, D3Geom.stPreWriteDone]
                    have : (k₂ + 1) * g.halfStride ≤ k₁ * g.halfStride := Nat.mul_le_mul_right _ hgt; omega) p)
              omega
      | sendWait r₁ k₁ hk₁ t₁ hp1 _ hm1 | sendBump r₁ k₁ hk₁ t₁ hp1 _ hm1 =>
        cases hta2' with
        | zeroFlags _ k₂ hk₂ _ _ _ _ _ =>
          exact hnotHB (hb_launch_body_vs_zero inv hi hj hij hk₁ hk₂ p
            (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait, D3Geom.stSendFired]; omega)
            (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stSendFired, D3Geom.stCloseArr]; have := t₁.isLt; omega)
            (by rw [ht2]; rfl))
        | preWrite _ _ _ hp2 _ _ | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.flagCell, payloadCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.flagCell, D3Geom.obsCell] at hp2
        | postReadPad _ _ _ _ hp2 _ _ =>
          exact g.flagCell_ne_padSignalCell _ _ _ (hp1.symm.trans hp2)
        | sendWait _ _ _ _ _ _ hm2 | sendBump _ _ _ _ _ _ hm2
        | recvWait _ _ _ _ _ _ hm2 | recvBump _ _ _ _ _ _ hm2 =>
          rw [hm1, hm2] at hnotAt; exact hnotAt (hatom_sys _ _)
      | recvWait r₁ k₁ hk₁ lp₁ hp1 _ hm1 | recvBump r₁ k₁ hk₁ lp₁ hp1 _ hm1 =>
        cases hta2' with
        | zeroFlags r₂ _ _ hsp2 _ _ _ _ =>
          rw [hp1] at hsp2; simp only [D3Geom.flagCell] at hsp2
          exact hrk (by rw [ht1, ht2]; dsimp only [OccTag.rankOf]; exact Fin.ext (Space.global.inj hsp2))
        | preWrite _ _ _ hp2 _ _ | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.flagCell, payloadCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.flagCell, D3Geom.obsCell] at hp2
        | postReadPad _ _ _ _ hp2 _ _ =>
          exact g.flagCell_ne_padSignalCell _ _ _ (hp1.symm.trans hp2)
        | sendWait _ _ _ _ _ _ hm2 | sendBump _ _ _ _ _ _ hm2
        | recvWait _ _ _ _ _ _ hm2 | recvBump _ _ _ _ _ _ hm2 =>
          rw [hm1, hm2] at hnotAt; exact hnotAt (hatom_sys _ _)
      | postReadPayload r₁ k₁ hk₁ t₁ hp1 hak1 _ =>
        cases hta2' with
        | zeroFlags _ _ _ _ hreg2 _ _ _ =>
          rw [hp1] at hreg2; simp [payloadCell] at hreg2
        | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.flagCell] at hp2
        | postReadPad _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.padSignalCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.obsCell] at hp2
        | postReadPayload _ _ _ _ _ hak2 _ =>
          rw [hak1, hak2] at hwr; simp [AccessKind.writes] at hwr
        | preWrite r₂ k₂ hk₂ hp2 _ _ =>
          rw [hp1] at hp2
          have hr_eq : g.peerOf r₁ t₁ = r₂ := Fin.ext (Space.global.inj (congrArg Addr.space hp2))
          have hsame : g.nodeOf r₂ = g.nodeOf r₁ := hr_eq ▸ g.nodeOf_peerOf r₁ t₁
          by_cases hlt : k₁ < k₂
          · exact hnotHB (hb_via_close inv hi hj hk₁
              (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone, D3Geom.stCloseArr]; omega)
              (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stCloseWait, D3Geom.stPreWriteDone]
                  have : (k₁ + 1) * g.halfStride ≤ k₂ * g.halfStride := Nat.mul_le_mul_right _ hlt; omega) p)
          · exfalso
            by_cases heq : k₁ = k₂
            · subst heq
              have hji : j < i := HB.lt (hb_via_k11 inv hj hi hk₁ (by rw [ht1, ht2]; exact hsame)
                (by rw [ht1, ht2]; dsimp only [OccTag.stageAfter, OccTag.rankOf, D3Geom.stPreWriteDone, D3Geom.stSendFired]; omega)
                (by rw [ht1, ht2]; dsimp only [OccTag.stageAfter, OccTag.rankOf, D3Geom.stRecvFired, D3Geom.stPostReadDone]
                    have := (g.localRankOf r₂).isLt; omega) p)
              omega
            · have hgt : k₂ < k₁ := by omega
              have hji : j < i := HB.lt (hb_via_close inv hj hi hk₂
                (by rw [ht2]; dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone, D3Geom.stCloseArr]; omega)
                (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stCloseWait, D3Geom.stPostReadDone]
                    have : (k₂ + 1) * g.halfStride ≤ k₁ * g.halfStride := Nat.mul_le_mul_right _ hgt; omega) p)
              omega
      | postReadPad r₁ k₁ hk₁ _ hp1 hak1 _ =>
        cases hta2' with
        | zeroFlags _ k₂ hk₂ _ _ _ _ _ =>
          exact hnotHB (hb_launch_body_vs_zero inv hi hj hij hk₁ hk₂ p
            (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stOpenWait, D3Geom.stPostReadDone]; omega)
            (by rw [ht1]; dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone, D3Geom.stCloseArr]; omega)
            (by rw [ht2]; rfl))
        | preWrite _ _ _ hp2 _ _ | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.padSignalCell, payloadCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.padSignalCell, D3Geom.obsCell] at hp2
        | postReadPad _ _ _ _ _ hak2 _ =>
          rw [hak1, hak2] at hwr; simp [AccessKind.writes] at hwr
        | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          exact g.flagCell_ne_padSignalCell _ _ _ (hp2.symm.trans hp1)
      | postReadObs r₁ _ _ _ hp1 _ _ =>
        cases hta2' with
        | zeroFlags _ _ _ _ hreg2 _ _ _ =>
          rw [hp1] at hreg2; simp [D3Geom.obsCell] at hreg2
        | preWrite _ _ _ hp2 _ _ | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.obsCell, payloadCell] at hp2
        | postReadPad _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.obsCell, D3Geom.padSignalCell] at hp2
        | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.obsCell, D3Geom.flagCell] at hp2
        | postReadObs r₂ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2
          exact hrk (by rw [ht1, ht2]; dsimp only [OccTag.rankOf]; exact Fin.ext (Space.global.inj (congrArg Addr.space hp2)))
    exact h1_stage _ _ rfl rfl hta1 hta2

/-! ### Fault Freedom (`¬ Fault`), `Safe`, and Progress (`CanCompleteFromEveryPrefix`, `Completes`) -/

/-- No cell is ever `InFlight` in a reachable `d3ReuseLaunch` trace (no async transfers are emitted). -/
private theorem not_inFlight_of_inv {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) (p : Addr) : ¬ InFlight f.toMachine.trace p := by
  rintro ⟨t, hpos, _⟩
  have hinit_pos : 0 < f.toMachine.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, hmem, hdec⟩ := List.countP_pos_iff.mp hinit_pos
  have heq_init : ae.2 = .initiate t := of_decide_eq_true hdec
  simp only [Machine.trace, inv.tags_eq, List.mem_filterMap, List.mem_map] at hmem
  obtain ⟨_, ⟨tag, -, rfl⟩, hevt⟩ := hmem
  cases tag <;> simp [OccTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv, sendCasHead, recvCasHead] at hevt
  all_goals (subst hevt; cases heq_init)

/-- No `PendingFence` ever holds in a reachable `d3ReuseLaunch` state (`pending = []`). -/
private theorem not_pendingFence_of_inv {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) (e : Emission) : ¬ PendingFence f.toMachine e := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> (rw [inv.pending_empty] at hold; cases hold)

/-- Accessibility of all segment accesses in `d3ReuseLaunch`. -/
private theorem seg_accessible_of_rank (g : D3Geom) (K : Nat) (w : CellWrites) (r : Fin g.W)
    (pc : Nat) (mem : DistState) (p : Addr)
    (hp : p ∈ ((rankProgram g K r).segment pc).reads mem ∪ ((rankProgram g K r).segment pc).writes mem) :
    AccessibleAt (d3ReuseLaunch g K w).symm (ctaAgent r) p := by
  unfold rankProgram at hp
  dsimp only at hp
  split_ifs at hp
  · -- `zeroFlagsSeg`
    rcases hp with hp | hp
    · exact False.elim hp
    · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩
  · -- `writePayloadSeg`
    rcases hp with hp | hp
    · exact False.elim hp
    · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩
  · -- `readPeersSeg`
    rcases hp with ⟨_, rfl | rfl⟩ | hp
    · exact ⟨trivial, Or.inr (by simp [d3ReuseLaunch, d3Symm, payloadCell])⟩
    · exact ⟨trivial, Or.inr (by simp [d3ReuseLaunch, d3Symm, D3Geom.padSignalCell])⟩
    · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩
  · rcases hp with hp | hp <;> exact False.elim hp
  · rcases hp with hp | hp <;> exact False.elim hp

/-- Every ready segment step of rank `r` is always enabled. -/
private theorem ready_step_exists {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) (r : Fin g.W) {pc : Nat}
    (hpc : f.pc (ctaAgent r) = some (.ready pc)) :
    ∃ next, step (d3ReuseLaunch g K w) f (.agent (ctaAgent r)) next := by
  set seg := (rankProgram g K r).segment pc
  have hown : seg.agent = ctaAgent r := by
    simp only [seg, rankProgram]; split_ifs <;> rfl
  have hrun : ∃ mem, seg.run f.mem = some mem := by
    simp only [seg, rankProgram]; split_ifs <;> exact ⟨_, rfl⟩
  obtain ⟨mem, hmem⟩ := hrun
  exact ⟨_, step.segment hpc (by simp [d3ReuseLaunch_program_rank, seg]) hown
    (fun p hp => ⟨seg_accessible_of_rank g K w r pc f.mem p hp, not_inFlight_of_inv inv p⟩) hmem⟩

/-- Helper: every waiting cursor of rank `r` either fires or forms a `BlockedGroup` (so never faults). -/
private theorem waiting_step_or_blocked {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) (r : Fin g.W) {hd : Emission} {tl : List Emission}
    {kCont : List (Option MemCell) → Nat}
    (hpc : f.pc (ctaAgent r) = some (.waiting hd tl kCont)) :
    (∃ next, step (d3ReuseLaunch g K w) f (.agent (ctaAgent r)) next) ∨
      ((∀ x ∈ hd :: tl, x.actor.within (ctaAgent r)) ∧
        BlockedGroup (d3ReuseLaunch g K w) (ctaAgent r) f.toMachine (hd :: tl)) := by
  have hH := g.halfStride_eq
  have hSpos := g.launchStride_pos
  have hpc' := hpc; rw [inv.pc_rank r] at hpc'
  obtain ⟨hstlt, hodd, hnext⟩ := cursorOfStage_odd hpc'
  set pc0 := inv.stage r / 2
  have hpc_lt : pc0 < K * g.launchStride := by omega
  set k := pc0 / g.launchStride
  set rem := pc0 % g.launchStride
  have hk : k < K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hpc_lt)
  have hrem_lt : rem < g.launchStride := Nat.mod_lt pc0 hSpos
  have hpc_decomp : pc0 = k * g.launchStride + rem := by
    have := Nat.div_add_mod pc0 g.launchStride; rw [Nat.mul_comm] at this; exact this.symm
  have hst_decomp : inv.stage r = k * g.halfStride + 2 * rem + 1 := by
    have hmul : 2 * (k * g.launchStride) = k * g.halfStride := by
      unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
    omega
  have hacc_pe : ∀ (ev : Event), ev = peArriveEv ∨ (∃ n, ev = peWaitEv n) →
      ev.AccessibleBy (d3ReuseLaunch g K w).symm (ctaAgent r) := by
    intro ev hev k' p m hmem
    rcases hev with rfl | ⟨n, rfl⟩ <;> simp [peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hmem
  have hnf_pe : ∀ (ev : Event), ev = peArriveEv ∨ (∃ n, ev = peWaitEv n) →
      ∀ k' p m, (k', p, m) ∈ ev.accesses → ¬ InFlight f.toMachine.trace p := by
    intro ev hev k' p m hmem
    rcases hev with rfl | ⟨n, rfl⟩ <;> simp [peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hmem
  have hacc_flag : ∀ (d : Fin g.W) (lp : Fin g.localWorldSize),
      AccessibleAt (d3ReuseLaunch g K w).symm (ctaAgent r) (g.flagCell d lp) := fun d lp =>
    ⟨trivial, Or.inr (by simp [d3ReuseLaunch, d3Symm, D3Geom.flagCell])⟩
  unfold rankProgram at hnext
  simp only [hpc_lt, ↓reduceIte] at hnext
  split_ifs at hnext with h0 h1 hsend hrecv hclose
  · -- `openArr`: always fires!
    cases hnext
    left
    exact ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
      (.cons (hacc_pe _ (Or.inl rfl)) (hnf_pe _ (Or.inl rfl))
        (not_pendingFence_of_inv inv _)
        (.bump _ _ (Counter.value (d3ReuseLaunch g K w).initialCount f.toMachine.trace peBarCounter)
          (fun _ => rfl))
        (.nil _))⟩
  · -- `openWait`: fires if `bar_count ≥ (2*k+1)*W`, else `BlockedGroup`!
    cases hnext
    set thr := (2 * k + 1) * g.W
    set cur := Counter.value (d3ReuseLaunch g K w).initialCount f.toMachine.trace peBarCounter
    by_cases hge : thr ≤ cur
    · left
      exact ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
        (.cons (hacc_pe _ (Or.inr ⟨thr, rfl⟩)) (hnf_pe _ (Or.inr ⟨thr, rfl⟩))
          (not_pendingFence_of_inv inv _) (.wait _ _ _ _ _ cur rfl hge) (.nil _))⟩
    · right
      refine ⟨fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r,
        [], _, [], f.toMachine, [], rfl, .nil _,
        hacc_pe _ (Or.inr ⟨thr, rfl⟩), hnf_pe _ (Or.inr ⟨thr, rfl⟩),
        Or.inr ⟨peBarCounter, .ge, thr, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩⟩
  · -- `sendCas`: flag is provably `0`, so ALWAYS fires!
    cases hnext
    set t : Fin g.localWorldSize := ⟨rem - 2, by omega⟩
    have hst_send : inv.stage r = k * g.halfStride + 2 * (2 + t.val) + 1 := by
      dsimp only [t]; omega
    have hflag0 : f.mem.cell (g.flagCell (g.peerOf r t) (g.localRankOf r)) = .of .nat 0 := by
      rw [inv.flag_mem, expectedFlagCell_at_send inv r k hk t hst_send]
    have hread0 : f.toMachine.count? (d3ReuseLaunch g K w).initialCount
        (.word (g.flagCell (g.peerOf r t) (g.localRankOf r))) = some 0 := by
      rw [Machine.count?, hflag0]; rfl
    have hown : ∀ x ∈ sendCasHead g r t :: sendCasTail g r t, x.actor.within (ctaAgent r) := by
      intro x hx
      simp only [sendCasHead, sendCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> exact ctaAgent_within_self r
    left
    exact ⟨_, step.fire hpc hown
      (.cons (fun _ _ _ hm => by simp [sendCasHead, Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _)
        (fun _ p _ _ => not_inFlight_of_inv inv p) (not_pendingFence_of_inv inv _)
        (.wait _ _ _ _ _ 0 hread0 rfl)
        (.cons (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _)
          (fun _ p _ _ => by
            intro hinf; apply not_inFlight_of_inv inv p
            rcases hinf with ⟨tr, hpos, hdst⟩
            refine ⟨tr, ?_, hdst⟩
            unfold Transfer.pending at hpos ⊢
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
              Occurrence.event?, sendCasHead, List.countP_append, List.countP_cons, List.countP_nil] at hpos
            simpa using hpos)
          (by
            rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> (rw [inv.pending_empty] at hold; cases hold))
          (.bump _ _ 0 (fun h => by cases h)) (.nil _)))⟩
  · -- `recvCas`: flag is `0` or `1`; if `1` fires, if `0` `BlockedGroup`!
    cases hnext
    set lp : Fin g.localWorldSize := ⟨rem - (2 + g.localWorldSize), by omega⟩
    have hown : ∀ x ∈ recvCasHead g r lp :: recvCasTail g r lp, x.actor.within (ctaAgent r) := by
      intro x hx
      simp only [recvCasHead, recvCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> exact ctaAgent_within_self r
    have hnotZ0 : ¬ (K = 0 ∨ inv.stage r < g.stZeroDone 0) := by
      rintro (rfl | hltz)
      · exact Nat.not_lt_zero _ hk
      · simp only [D3Geom.stZeroDone, Nat.zero_mul] at hltz; omega
    have hfm := inv.flag_mem r lp
    unfold expectedFlagCell at hfm
    rw [if_neg hnotZ0] at hfm
    by_cases hex : ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf r) ≤ inv.stage (g.peerOf r lp) ∧
        inv.stage r < g.stRecvFired k' lp
    · rw [if_pos hex] at hfm
      have hread1 : f.toMachine.count? (d3ReuseLaunch g K w).initialCount (.word (g.flagCell r lp)) = some 1 := by
        rw [Machine.count?, hfm]; rfl
      left
      exact ⟨_, step.fire hpc hown
        (.cons (fun _ _ _ hm => by simp [recvCasHead, Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _)
          (fun _ p _ _ => not_inFlight_of_inv inv p) (not_pendingFence_of_inv inv _)
          (.wait _ _ _ _ _ 1 hread1 rfl)
          (.cons (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _)
            (fun _ p _ _ => by
              intro hinf; apply not_inFlight_of_inv inv p
              rcases hinf with ⟨tr, hpos, hdst⟩
              refine ⟨tr, ?_, hdst⟩
              unfold Transfer.pending at hpos ⊢
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, recvCasHead, List.countP_append, List.countP_cons, List.countP_nil] at hpos
              simpa using hpos)
            (by
              rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> (rw [inv.pending_empty] at hold; cases hold))
            (.bump _ _ 0 (fun h => by cases h)) (.nil _)))⟩
    · rw [if_neg hex] at hfm
      have hread0 : f.toMachine.count? (d3ReuseLaunch g K w).initialCount (.word (g.flagCell r lp)) = some 0 := by
        rw [Machine.count?, hfm]; rfl
      right
      refine ⟨hown, [], recvCasHead g r lp, recvCasTail g r lp, f.toMachine, [], rfl, .nil _,
        fun _ _ _ hm => by simp [recvCasHead, Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _,
        fun _ p _ _ => not_inFlight_of_inv inv p,
        Or.inr ⟨.word (g.flagCell r lp), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl, hread0, by simp [Cmp.holds]⟩⟩
  · -- `closeArr`: always fires!
    cases hnext
    left
    exact ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
      (.cons (hacc_pe _ (Or.inl rfl)) (hnf_pe _ (Or.inl rfl))
        (not_pendingFence_of_inv inv _)
        (.bump _ _ (Counter.value (d3ReuseLaunch g K w).initialCount f.toMachine.trace peBarCounter)
          (fun _ => rfl))
        (.nil _))⟩
  · -- `closeWait`: fires if `bar_count ≥ (2*k+2)*W`, else `BlockedGroup`!
    cases hnext
    set thr := (2 * k + 2) * g.W
    set cur := Counter.value (d3ReuseLaunch g K w).initialCount f.toMachine.trace peBarCounter
    by_cases hge : thr ≤ cur
    · left
      exact ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
        (.cons (hacc_pe _ (Or.inr ⟨thr, rfl⟩)) (hnf_pe _ (Or.inr ⟨thr, rfl⟩))
          (not_pendingFence_of_inv inv _) (.wait _ _ _ _ _ cur rfl hge) (.nil _))⟩
    · right
      refine ⟨fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r,
        [], _, [], f.toMachine, [], rfl, .nil _,
        hacc_pe _ (Or.inr ⟨thr, rfl⟩), hnf_pe _ (Or.inr ⟨thr, rfl⟩),
        Or.inr ⟨peBarCounter, .ge, thr, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩⟩

/-- No reachable configuration of `d3ReuseLaunch g K w` is a `Fault`. -/
theorem d3ReuseLaunch_no_fault (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseLaunch g K w) ((d3ReuseLaunch g K w).initial σ) sched f) :
    ¬ Fault (d3ReuseLaunch g K w) f := by
  obtain ⟨inv⟩ := reuseInv_of_run run
  rintro (⟨a, cursor, hpc, hno, hbad⟩ | ⟨o, ho, _⟩)
  · have ha_mem : a ∈ peRoster g.W := by
      by_contra hnot; rw [inv.pc_other a hnot] at hpc; cases hpc
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    cases cursor with
    | ready pc => exact hno (ready_step_exists inv r hpc)
    | waiting hd tl kCont =>
      rcases waiting_step_or_blocked inv r hpc with hstep | hblk
      · exact hno hstep
      · exact hbad hblk
  · rw [inv.pending_empty] at ho; cases ho

/-- Full safety (`Safe = SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`) for arbitrary `K` launches
and arbitrary (including dirty) initial `σ`. -/
theorem d3ReuseLaunch_safe (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    Safe (d3ReuseLaunch g K w) σ :=
  ⟨d3ReuseLaunch_sound g K w, d3ReuseLaunch_drf g K w σ, fun _ _ run => d3ReuseLaunch_no_fault g K w σ run⟩

/-- Helper: a finite non-empty `Fin n` attains the minimum of any `f : Fin n → Nat`. -/
private theorem fin_exists_min {n : Nat} (hn : 0 < n) (f : Fin n → Nat) :
    ∃ r : Fin n, ∀ q : Fin n, f r ≤ f q := by
  induction n with
  | zero => omega
  | succ m ih =>
    by_cases hm : m = 0
    · subst hm
      refine ⟨⟨0, Nat.zero_lt_one⟩, fun q => ?_⟩
      have hq : q = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by have := q.isLt; simp only; omega)
      rw [hq]
    · obtain ⟨r0, hr0⟩ := ih (by omega) (fun q => f ⟨q.val, by omega⟩)
      by_cases hle : f ⟨r0.val, by omega⟩ ≤ f ⟨m, by omega⟩
      · refine ⟨⟨r0.val, by omega⟩, fun q => ?_⟩
        by_cases hqm : q.val < m
        · exact hr0 ⟨q.val, hqm⟩
        · have hq : q = ⟨m, by omega⟩ := Fin.ext (by have := q.isLt; dsimp only; omega)
          rw [hq]; exact hle
      · refine ⟨⟨m, by omega⟩, fun q => ?_⟩
        by_cases hqm : q.val < m
        · have h1 : f ⟨r0.val, by omega⟩ ≤ f q := hr0 ⟨q.val, hqm⟩
          omega
        · have hq : q = ⟨m, by omega⟩ := Fin.ext (by have := q.isLt; dsimp only; omega)
          rw [hq]

/-- Helper: a minimum-stage rank with `stage r < 2 * (K * S) + 1` is ALWAYS unblocked and advances by 1! -/
private theorem min_stage_rank_steps {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : ReuseInv g K w σ f) (r : Fin g.W)
    (hmin : ∀ q : Fin g.W, inv.stage r ≤ inv.stage q)
    (hlt : inv.stage r < 2 * (K * g.launchStride) + 1) :
    ∃ (f' : Config Nat) (inv' : ReuseInv g K w σ f'),
      step (d3ReuseLaunch g K w) f (.agent (ctaAgent r)) f' ∧
      ((List.finRange g.W).map (fun q => 2 * (K * g.launchStride) + 1 - inv'.stage q)).sum + 1 =
      ((List.finRange g.W).map (fun q => 2 * (K * g.launchStride) + 1 - inv.stage q)).sum := by
  have hH := g.halfStride_eq
  have hSpos := g.launchStride_pos
  have hstep : ∃ f', step (d3ReuseLaunch g K w) f (.agent (ctaAgent r)) f' := by
    cases hpc : f.pc (ctaAgent r) with
    | none =>
      rw [inv.pc_rank r] at hpc
      unfold cursorOfStage at hpc
      by_cases h1 : inv.stage r < 2 * (K * g.launchStride)
      · rw [if_pos h1] at hpc
        by_cases h2 : inv.stage r % 2 = 0
        · rw [if_pos h2] at hpc; cases hpc
        · rw [if_neg h2] at hpc
          have : inv.stage r / 2 < K * g.launchStride := by omega
          unfold rankProgram at hpc; simp only [this, ↓reduceIte] at hpc
          split_ifs at hpc <;> simp [Next.cursor] at hpc
      · rw [if_neg h1] at hpc
        by_cases h2 : inv.stage r = 2 * (K * g.launchStride)
        · rw [if_pos h2] at hpc; cases hpc
        · omega
    | some cur =>
      cases cur with
      | ready pc => exact ready_step_exists inv r hpc
      | waiting hd tl kCont =>
        rcases waiting_step_or_blocked inv r hpc with hstep | ⟨_, hblk⟩
        · exact hstep
        · exfalso
          -- Show a minimum-stage rank can NEVER be blocked!
          have hpc' := hpc; rw [inv.pc_rank r] at hpc'
          obtain ⟨hstlt, hodd, hnext⟩ := cursorOfStage_odd hpc'
          set pc0 := inv.stage r / 2
          have hpc_lt : pc0 < K * g.launchStride := by omega
          set k := pc0 / g.launchStride
          set rem := pc0 % g.launchStride
          have hk : k < K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hpc_lt)
          have hrem_lt : rem < g.launchStride := Nat.mod_lt pc0 hSpos
          have hpc_decomp : pc0 = k * g.launchStride + rem := by
            have := Nat.div_add_mod pc0 g.launchStride; rw [Nat.mul_comm] at this; exact this.symm
          have hst_decomp : inv.stage r = k * g.halfStride + 2 * rem + 1 := by
            have hmul : 2 * (k * g.launchStride) = k * g.halfStride := by
              unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
            omega
          obtain ⟨pre, x, post, mid, vs, heq, hpre, _, _, hwhy⟩ := hblk
          have hno_init : ∀ y ∈ hd :: tl, ∀ t, y.event ≠ .initiate t := by
            intro y hy t hev
            unfold rankProgram at hnext; simp only [hpc_lt, ↓reduceIte] at hnext
            split_ifs at hnext <;>
              (cases hnext; simp [peArriveEv, peWaitEv, sendCasHead, sendCasTail, recvCasHead, recvCasTail] at hy;
               rcases hy with rfl | rfl <;> cases hev)
          have hpend_stay : ∀ {s0 s1 : Machine} {xs : List Emission} {vs0 : List (Option MemCell)},
              (∀ y ∈ xs, ∀ t, y.event ≠ .initiate t) → s0.pending = [] →
              FireGroup (d3ReuseLaunch g K w) (ctaAgent r) s0 xs s1 vs0 → s1.pending = [] := by
            intro s0 s1 xs vs0 hni h0 hfg0
            induction hfg0 with
            | nil _ => exact h0
            | cons _ _ _ hfi _ ihf =>
              apply ihf (fun y hy => hni y (List.mem_cons_of_mem _ hy))
              cases hfi with
              | initiate _ _ _ => exact absurd rfl (hni _ (List.mem_cons_self ..) _)
              | _ => exact h0
          have hmid_pend : mid.pending = [] :=
            hpend_stay (fun y hy => hno_init y (by rw [heq]; exact List.mem_append_left _ hy)) inv.pending_empty hpre
          have hpre_nil : pre = [] := by
            cases pre with
            | nil => rfl
            | cons p0 ps =>
              rcases hwhy with hpf | ⟨_, _, _, _, _, _, hevx, _, _⟩
              · rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> (rw [hmid_pend] at hold; cases hold)
              · exfalso
                have hxin : x ∈ tl := by
                  have hcons := congrArg List.tail heq
                  simp only [List.tail_cons] at hcons
                  rw [hcons]; exact List.mem_append_right _ (List.mem_cons_self ..)
                unfold rankProgram at hnext; simp only [hpc_lt, ↓reduceIte] at hnext
                split_ifs at hnext <;> (cases hnext; simp [sendCasTail, recvCasTail] at hxin; try (subst hxin; cases hevx))
          subst hpre_nil; cases hpre
          simp only [List.nil_append, List.cons.injEq] at heq
          obtain ⟨rfl, rfl⟩ := heq
          rcases hwhy with hpf | ⟨c0, cmp0, n0, m0, actual, _, hevx, hread, hdis⟩
          · exact not_pendingFence_of_inv inv _ hpf
          · unfold rankProgram at hnext; simp only [hpc_lt, ↓reduceIte] at hnext
            split_ifs at hnext with h0 h1 hsend hrecv hclose
            · cases hnext; cases hevx
            · -- `openWait`: every rank `q` has `stage q ≥ stage r = k*H + 3 > stOpenArr k`, so `bar_count ≥ (2*k+1)*W`!
              cases hnext
              simp only [peWaitEv, Event.wait.injEq] at hevx
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hevx
              simp only [Machine.count?, peBarCounter, Option.some.injEq] at hread
              have hbc := inv.bar_count; unfold peBarCounter at hbc
              rw [hbc] at hread; subst hread
              have hall : ∀ q : Fin g.W, 2 * k + 1 ≤ stageArrivals g K (inv.stage q) := fun q => by
                have hq := hmin q
                exact (stageArrivals_ge_iff g K (m := 2 * k + 1) (by omega) (by omega) (inv.stage q)).mpr
                  (by unfold D3Geom.roundArrStage D3Geom.stOpenArr
                      rw [if_pos (by omega), show (2 * k + 1) / 2 = k by omega]; omega)
              exact hdis (sum_fin_ge_of_forall_ge hall)
            · -- `sendCas`: flag is `0`, cannot be disabled!
              cases hnext
              simp only [sendCasHead, Event.wait.injEq] at hevx
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hevx
              set t : Fin g.localWorldSize := ⟨rem - 2, by omega⟩
              have hflag0 : f.mem.cell (g.flagCell (g.peerOf r t) (g.localRankOf r)) = .of .nat 0 := by
                rw [inv.flag_mem, expectedFlagCell_at_send inv r k hk t (by dsimp only [t]; omega)]
              rw [Machine.count?, hflag0] at hread
              simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq, Option.some.injEq] at hread
              subst hread; exact hdis rfl
            · -- `recvCas`: peer `s = peerOf r lp` has `stage s ≥ stage r > stSendFired k (localRankOf r)`!
              cases hnext
              simp only [recvCasHead, Event.wait.injEq] at hevx
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hevx
              set lp : Fin g.localWorldSize := ⟨rem - (2 + g.localWorldSize), by omega⟩
              have hs_ge := hmin (g.peerOf r lp)
              have hflag1 : f.mem.cell (g.flagCell r lp) = .of .nat 1 := by
                rw [inv.flag_mem]; unfold expectedFlagCell
                have hnot0 : ¬ (K = 0 ∨ inv.stage r < g.stZeroDone 0) := by
                  rintro (rfl | hltz)
                  · exact Nat.not_lt_zero _ hk
                  · simp only [D3Geom.stZeroDone, Nat.zero_mul] at hltz; omega
                have hex : ∃ k', k' < K ∧ g.stSendFired k' (g.localRankOf r) ≤ inv.stage (g.peerOf r lp) ∧
                    inv.stage r < g.stRecvFired k' lp :=
                  ⟨k, hk,
                    by unfold D3Geom.stSendFired; have := (g.localRankOf r).isLt; omega,
                    by unfold D3Geom.stRecvFired; dsimp only [lp]; omega⟩
                rw [if_neg hnot0, if_pos hex]
              rw [Machine.count?, hflag1] at hread
              simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq, Option.some.injEq] at hread
              subst hread; exact hdis rfl
            · cases hnext; cases hevx
            · -- `closeWait`: every rank `q` has `stage q ≥ stage r = k*H + 4*L + 7 > stCloseArr k`, so `bar_count ≥ (2*k+2)*W`!
              cases hnext
              have hrem_eq : rem = 3 + 2 * g.localWorldSize := by unfold D3Geom.launchStride at hrem_lt; omega
              simp only [peWaitEv, Event.wait.injEq] at hevx
              obtain ⟨rfl, rfl, rfl, rfl⟩ := hevx
              simp only [Machine.count?, peBarCounter, Option.some.injEq] at hread
              have hbc := inv.bar_count; unfold peBarCounter at hbc
              rw [hbc] at hread; subst hread
              have hall : ∀ q : Fin g.W, 2 * k + 2 ≤ stageArrivals g K (inv.stage q) := fun q => by
                have hq := hmin q
                exact (stageArrivals_ge_iff g K (m := 2 * k + 2) (by omega) (by omega) (inv.stage q)).mpr
                  (by unfold D3Geom.roundArrStage D3Geom.stCloseArr
                      rw [if_neg (by omega), show (2 * k + 2) / 2 - 1 = k by omega]; omega)
              exact hdis (sum_fin_ge_of_forall_ge hall)
  obtain ⟨f', hmv⟩ := hstep
  obtain ⟨inv'⟩ := reuseInv_step inv hmv
  -- Show `inv'.stage = Function.update inv.stage r (inv.stage r + 1)`
  have hst_upd : ∀ q : Fin g.W, inv'.stage q =
      Function.update inv.stage r (inv.stage r + 1) q := by
    intro q
    have hpc_eq := inv'.pc_rank q
    have hpc_f' : f'.pc (ctaAgent q) = cursorOfStage g K q (Function.update inv.stage r (inv.stage r + 1) q) := by
      cases hmv with
      | @segment _ pc seg mem hpc_at _ _ _ _ =>
        by_cases hqr : q = r
        · subst hqr
          rw [inv.pc_rank q] at hpc_at
          rcases cursorOfStage_even hpc_at with ⟨hstlt, heven, rfl⟩ | ⟨hsteq, rfl⟩
          · simp only [Function.update_self, d3ReuseLaunch_program_rank, cursorOfStage]
            rw [if_pos (by omega), if_neg (by omega)]
            have hdiv : (inv.stage q + 1) / 2 = inv.stage q / 2 := by omega
            rw [hdiv]; rfl
          · simp only [Function.update_self, d3ReuseLaunch_program_rank, rankProgram, cursorOfStage, Next.cursor]
            rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
        · have hne : ctaAgent q ≠ ctaAgent r := fun h => hqr (ctaAgent_inj h)
          simp only [Function.update_of_ne hne, Function.update_of_ne hqr, inv.pc_rank q]
      | @fire _ hd tl kCont final vals hpc_at _ _ =>
        by_cases hqr : q = r
        · subst hqr
          rw [inv.pc_rank q] at hpc_at
          obtain ⟨hstlt, hodd, hnext⟩ := cursorOfStage_odd hpc_at
          have hkvals : kCont vals = inv.stage q / 2 + 1 := by
            have hpc_lt : inv.stage q / 2 < K * g.launchStride := by omega
            unfold rankProgram at hnext; simp only [hpc_lt, ↓reduceIte] at hnext
            split_ifs at hnext <;> (cases hnext; rfl)
          dsimp only
          rw [Function.update_self, Function.update_self, hkvals]
          unfold cursorOfStage
          by_cases hlt' : inv.stage q + 1 < 2 * (K * g.launchStride)
          · rw [if_pos hlt', if_pos (by omega)]; congr 2; omega
          · rw [if_neg hlt', if_pos (by omega)]; congr 2; omega
        · have hne : ctaAgent q ≠ ctaAgent r := fun h => hqr (ctaAgent_inj h)
          simp only [Function.update_of_ne hne, Function.update_of_ne hqr, inv.pc_rank q]
    rw [hpc_f'] at hpc_eq
    have hwait_of_lt : ∀ pc, pc < K * g.launchStride →
        ∃ hd tl, ((rankProgram g K q).next pc (DistState.single default)).cursor =
          some (.waiting hd tl (fun _ => pc + 1)) := by
      intro pc hpc_lt
      unfold rankProgram; simp only [hpc_lt, ↓reduceIte]
      split_ifs <;> exact ⟨_, _, rfl⟩
    have hcur_inj : ∀ s₁ s₂, s₁ ≤ 2 * (K * g.launchStride) + 1 → s₂ ≤ 2 * (K * g.launchStride) + 1 →
        cursorOfStage g K q s₁ = cursorOfStage g K q s₂ → s₁ = s₂ := by
      intro s₁ s₂ hs₁ hs₂ heqc
      unfold cursorOfStage at heqc
      by_cases h1lt : s₁ < 2 * (K * g.launchStride) <;> by_cases h2lt : s₂ < 2 * (K * g.launchStride)
      · rw [if_pos h1lt, if_pos h2lt] at heqc
        by_cases he1 : s₁ % 2 = 0 <;> by_cases he2 : s₂ % 2 = 0
        · rw [if_pos he1, if_pos he2] at heqc
          simp only [Option.some.injEq, Cursor.ready.injEq] at heqc; omega
        · rw [if_pos he1, if_neg he2] at heqc
          obtain ⟨_, _, hw2⟩ := hwait_of_lt (s₂ / 2) (by omega); rw [hw2] at heqc; cases heqc
        · rw [if_neg he1, if_pos he2] at heqc
          obtain ⟨_, _, hw1⟩ := hwait_of_lt (s₁ / 2) (by omega); rw [hw1] at heqc; cases heqc
        · rw [if_neg he1, if_neg he2] at heqc
          obtain ⟨_, _, hw1⟩ := hwait_of_lt (s₁ / 2) (by omega)
          obtain ⟨_, _, hw2⟩ := hwait_of_lt (s₂ / 2) (by omega)
          rw [hw1, hw2] at heqc
          have hfeq : (fun _ : List (Option MemCell) => s₁ / 2 + 1) [] = (fun _ : List (Option MemCell) => s₂ / 2 + 1) [] := by
            injection heqc with hcur; injection hcur with _ _ hfun; exact congrFun hfun []
          dsimp only at hfeq; omega
      · rw [if_pos h1lt, if_neg h2lt] at heqc
        by_cases he1 : s₁ % 2 = 0 <;> by_cases h2eq : s₂ = 2 * (K * g.launchStride)
        · rw [if_pos he1, if_pos h2eq] at heqc
          simp only [Option.some.injEq, Cursor.ready.injEq] at heqc; omega
        · rw [if_pos he1, if_neg h2eq] at heqc; cases heqc
        · rw [if_neg he1, if_pos h2eq] at heqc
          obtain ⟨_, _, hw1⟩ := hwait_of_lt (s₁ / 2) (by omega); rw [hw1] at heqc; cases heqc
        · rw [if_neg he1, if_neg h2eq] at heqc
          obtain ⟨_, _, hw1⟩ := hwait_of_lt (s₁ / 2) (by omega); rw [hw1] at heqc; cases heqc
      · rw [if_neg h1lt, if_pos h2lt] at heqc
        by_cases h1eq : s₁ = 2 * (K * g.launchStride) <;> by_cases he2 : s₂ % 2 = 0
        · rw [if_pos h1eq, if_pos he2] at heqc
          simp only [Option.some.injEq, Cursor.ready.injEq] at heqc; omega
        · rw [if_pos h1eq, if_neg he2] at heqc
          obtain ⟨_, _, hw2⟩ := hwait_of_lt (s₂ / 2) (by omega); rw [hw2] at heqc; cases heqc
        · rw [if_neg h1eq, if_pos he2] at heqc; cases heqc
        · rw [if_neg h1eq, if_neg he2] at heqc
          obtain ⟨_, _, hw2⟩ := hwait_of_lt (s₂ / 2) (by omega); rw [hw2] at heqc; cases heqc
      · rw [if_neg h1lt, if_neg h2lt] at heqc
        by_cases h1eq : s₁ = 2 * (K * g.launchStride) <;> by_cases h2eq : s₂ = 2 * (K * g.launchStride)
        · omega
        · rw [if_pos h1eq, if_neg h2eq] at heqc; cases heqc
        · rw [if_neg h1eq, if_pos h2eq] at heqc; cases heqc
        · omega
    exact hcur_inj _ _ (inv'.stage_le q) (by
      by_cases hqr : q = r
      · subst hqr; simp only [Function.update_self]; omega
      · simp only [Function.update_of_ne hqr]; exact inv.stage_le q) hpc_eq.symm
  refine ⟨f', inv', hmv, ?_⟩
  have hfun : (fun q => 2 * (K * g.launchStride) + 1 - inv'.stage q) =
      Function.update (fun q => 2 * (K * g.launchStride) + 1 - inv.stage q) r
        (2 * (K * g.launchStride) + 1 - (inv.stage r + 1)) := by
    funext q; rw [hst_upd q]
    by_cases hqr : q = r
    · subst hqr; simp
    · simp [hqr]
  rw [hfun]
  have hupd := sum_fin_update (fun q => 2 * (K * g.launchStride) + 1 - inv.stage q) r
    (2 * (K * g.launchStride) + 1 - (inv.stage r + 1))
  omega

/-- Every reachable prefix of `d3ReuseLaunch g K w` admits a finite continuation to `Complete`. -/
theorem d3ReuseLaunch_canCompleteFromEveryPrefix (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    CanCompleteFromEveryPrefix (d3ReuseLaunch g K w) σ := by
  intro sched f run
  obtain ⟨inv⟩ := reuseInv_of_run run
  suffices hgo : ∀ (n : Nat) (c : Config Nat) (ic : ReuseInv g K w σ c),
      ((List.finRange g.W).map (fun q => 2 * (K * g.launchStride) + 1 - ic.stage q)).sum = n →
      ∃ rest final, Run (d3ReuseLaunch g K w) c rest final ∧ Complete final from
    hgo _ f inv rfl
  intro n
  induction n with
  | zero =>
    intro c ic hsum
    refine ⟨[], c, .nil c, ?_, fun o ho => by rw [ic.pending_empty] at ho; cases ho⟩
    intro a
    by_cases ha : a ∈ peRoster g.W
    · obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha
      rw [ic.pc_rank r]
      have hterm0 : 2 * (K * g.launchStride) + 1 - ic.stage r = 0 := by
        have hmem : 2 * (K * g.launchStride) + 1 - ic.stage r ∈
            (List.finRange g.W).map (fun q => 2 * (K * g.launchStride) + 1 - ic.stage q) :=
          List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩
        have hle := List.le_sum_of_mem hmem
        omega
      have hdone : ic.stage r = 2 * (K * g.launchStride) + 1 := by have := ic.stage_le r; omega
      unfold cursorOfStage
      rw [if_neg (by omega), if_neg (by omega)]
    · exact ic.pc_other a ha
  | succ m ih =>
    intro c ic hsum
    obtain ⟨r, hmin⟩ := fin_exists_min g.W_pos ic.stage
    have hr_lt : ic.stage r < 2 * (K * g.launchStride) + 1 := by
      by_contra hge; push Not at hge
      have hall : ∀ q : Fin g.W, 2 * (K * g.launchStride) + 1 - ic.stage q = 0 := fun q => by
        have := hmin q; omega
      have h0 : ((List.finRange g.W).map (fun q => 2 * (K * g.launchStride) + 1 - ic.stage q)).sum = 0 := by
        have : ∀ l : List (Fin g.W), (l.map (fun q => 2 * (K * g.launchStride) + 1 - ic.stage q)).sum = 0 := by
          intro l; induction l with | nil => rfl | cons x xs ihs => simp [hall x, ihs]
        exact this _
      omega
    obtain ⟨c', ic', hmv, hdec⟩ := min_stage_rank_steps ic r hmin hr_lt
    obtain ⟨rest, final, hrest, hcomp⟩ := ih c' ic' (by omega)
    exact ⟨.agent (ctaAgent r) :: rest, final, .cons hmv hrest, hcomp⟩

/-- Existential completion + race freedom (`Completes`) for `d3ReuseLaunch g K w`. -/
theorem d3ReuseLaunch_completes (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    Completes (d3ReuseLaunch g K w) σ := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    d3ReuseLaunch_canCompleteFromEveryPrefix g K w σ [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, d3ReuseLaunch_drf g K w σ sched final hrun⟩

/-! ### K11 Flag-Zero Precondition Discharge, Intra-Node `HB`, Postcondition, and Inductive Reuse -/

/-- **K11 Precondition Discharge (L139–L142 → L272):** on EVERY reachable state of `d3ReuseLaunch`,
whenever rank `s` is about to issue its launch-`k` K11 remote CAS to same-node peer `d = peerOf s t`,
the target K11 flag word `flagCell d (localRankOf s)` provably holds `0` (`readAs .nat = some 0`),
even if the initial `signal_pad` state `σ` was arbitrarily dirty! -/
theorem d3ReuseLaunch_flags_zero_at_k11_entry (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseLaunch g K w) ((d3ReuseLaunch g K w).initial σ) sched f)
    (s : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
    (hat : f.pc (ctaAgent s) = some (.waiting (sendCasHead g s t) (sendCasTail g s t)
      (fun _ => k * g.launchStride + (2 + t.val) + 1))) :
    (f.mem.cell (g.flagCell (g.peerOf s t) (g.localRankOf s))).readAs .nat = some 0 := by
  obtain ⟨inv⟩ := reuseInv_of_run run
  have hH := g.halfStride_eq
  have hSpos := g.launchStride_pos
  have hpc' := hat; rw [inv.pc_rank s] at hpc'
  obtain ⟨hstlt, hodd, hnext⟩ := cursorOfStage_odd hpc'
  have hpc_lt : inv.stage s / 2 < K * g.launchStride := by omega
  have hpc_eq : inv.stage s / 2 = k * g.launchStride + (2 + t.val) := by
    unfold rankProgram at hnext; simp only [hpc_lt, ↓reduceIte] at hnext
    have hfn : ∀ (a b : Emission) (tl₁ tl₂ : List Emission) (f₁ f₂ : List (Option MemCell) → Nat),
        Next.emitGroup a tl₁ f₁ = Next.emitGroup b tl₂ f₂ → f₁ [] = f₂ [] := by
      intro _ _ _ _ _ _ h; cases h; rfl
    split_ifs at hnext <;> (have hfeq := hfn _ _ _ _ _ _ hnext; omega)
  have hst_eq : inv.stage s = k * g.halfStride + 2 * (2 + t.val) + 1 := by
    have hmul : 2 * (k * g.launchStride) = k * g.halfStride := by
      unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
    omega
  rw [inv.flag_mem, expectedFlagCell_at_send inv s k hk t hst_eq]
  rfl

/-- **All-Pair Intra-Node K11 `HB` in EVERY Launch `k < K`:** on EVERY completed run,
for every launch `k < K`, every pair of same-node ranks `r₁, r₂`, and every cell `p`,
there exist history indices `iPre < iSend < iRecv < iPost` where `r₁`'s launch-`k` payload write
happens-before `r₂`'s launch-`k` peer read via K11's CUDA `.atomic .sys` CAS `SyncEdge`! -/
theorem d3ReuseLaunch_k11_hb_every_launch (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseLaunch g K w) ((d3ReuseLaunch g K w).initial σ) sched f)
    (hcomp : Complete f) (k : Nat) (hk : k < K) (r₁ r₂ : Fin g.W)
    (hsame : g.nodeOf r₁ = g.nodeOf r₂) (p : Addr) :
    ∃ iPre iSend iRecv iPost,
      iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
      f.history[iPre]? = some (OccTag.preWrite r₁ k hk).toOcc ∧
      f.history[iSend]? = some (OccTag.sendBump r₁ k hk (g.localRankOf r₂)).toOcc ∧
      f.history[iRecv]? = some (OccTag.recvWait r₂ k hk (g.localRankOf r₁)).toOcc ∧
      f.history[iPost]? = some (OccTag.postRead r₂ k hk).toOcc ∧
      HB (d3ReuseLaunch g K w) f.history p iPre iSend ∧
      HB (d3ReuseLaunch g K w) f.history p iSend iRecv ∧
      HB (d3ReuseLaunch g K w) f.history p iRecv iPost ∧
      HB (d3ReuseLaunch g K w) f.history p iPre iPost := by
  obtain ⟨inv⟩ := reuseInv_of_run run
  have hH := g.halfStride_eq
  have hall_done : ∀ q : Fin g.W, inv.stage q = 2 * (K * g.launchStride) + 1 := fun q => by
    have hpc := hcomp.1 (ctaAgent q)
    rw [inv.pc_rank q] at hpc
    unfold cursorOfStage at hpc
    by_cases h1 : inv.stage q < 2 * (K * g.launchStride)
    · rw [if_pos h1] at hpc
      by_cases h2 : inv.stage q % 2 = 0
      · rw [if_pos h2] at hpc; cases hpc
      · rw [if_neg h2] at hpc
        have : inv.stage q / 2 < K * g.launchStride := by omega
        unfold rankProgram at hpc; simp only [this, ↓reduceIte] at hpc
        split_ifs at hpc <;> simp [Next.cursor] at hpc
    · rw [if_neg h1] at hpc
      by_cases h2 : inv.stage q = 2 * (K * g.launchStride)
      · rw [if_pos h2] at hpc; cases hpc
      · have := inv.stage_le q; omega
  have hmulK : 2 * (K * g.launchStride) = K * g.halfStride := by
    unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
  have hk_bound : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
  rw [Nat.add_mul, Nat.one_mul] at hk_bound
  have hpeer : g.peerOf r₂ (g.localRankOf r₁) = r₁ := g.peerOf_localRankOf_of_sameNode hsame.symm
  obtain ⟨iPre, hiPre⟩ := inv.has_tag (.preWrite r₁ k hk) trivial
    (by rw [hall_done]; dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone]; omega)
  obtain ⟨iSend, hiSend⟩ := inv.has_tag (.sendBump r₁ k hk (g.localRankOf r₂)) trivial
    (by rw [hall_done]; dsimp only [OccTag.stageAfter, D3Geom.stSendFired]
        have := (g.localRankOf r₂).isLt; omega)
  obtain ⟨iRecv, hiRecv⟩ := inv.has_tag (.recvWait r₂ k hk (g.localRankOf r₁)) trivial
    (by rw [hall_done]; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired]
        have := (g.localRankOf r₁).isLt; omega)
  obtain ⟨iPost, hiPost⟩ := inv.has_tag (.postRead r₂ k hk) trivial
    (by rw [hall_done]; dsimp only [OccTag.stageAfter, D3Geom.stPostReadDone]; omega)
  have hltPre : iPre < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiPre; cases hiPre
  have hltSend : iSend < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiSend; cases hiSend
  have hltRecv : iRecv < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiRecv; cases hiRecv
  have hltPost : iPost < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiPost; cases hiPost
  have heqPre : inv.tags[iPre] = .preWrite r₁ k hk := by
    rw [List.getElem?_eq_getElem hltPre, Option.some.injEq] at hiPre; exact hiPre
  have heqSend : inv.tags[iSend] = .sendBump r₁ k hk (g.localRankOf r₂) := by
    rw [List.getElem?_eq_getElem hltSend, Option.some.injEq] at hiSend; exact hiSend
  have heqRecv : inv.tags[iRecv] = .recvWait r₂ k hk (g.localRankOf r₁) := by
    rw [List.getElem?_eq_getElem hltRecv, Option.some.injEq] at hiRecv; exact hiRecv
  have heqPost : inv.tags[iPost] = .postRead r₂ k hk := by
    rw [List.getElem?_eq_getElem hltPost, Option.some.injEq] at hiPost; exact hiPost
  have hPreSend : iPre < iSend := lt_of_same_rank_stageAfter_lt inv hltPre hltSend
    (by rw [heqPre, heqSend]; rfl)
    (by rw [heqPre, heqSend]; dsimp only [OccTag.stageAfter, D3Geom.stPreWriteDone, D3Geom.stSendFired]; omega)
  have hSendRecv : iSend < iRecv := inv.k11_send_lt_recv iSend iRecv hltSend hltRecv r₂ k hk
    (g.localRankOf r₁) (by rw [hpeer]; exact heqSend) heqRecv
  have hRecvPost : iRecv < iPost := lt_of_same_rank_stageAfter_lt inv hltRecv hltPost
    (by rw [heqRecv, heqPost]; rfl)
    (by rw [heqRecv, heqPost]; dsimp only [OccTag.stageAfter, D3Geom.stRecvFired, D3Geom.stPostReadDone]
        have := (g.localRankOf r₁).isLt; omega)
  have hhb1 := hb_of_po inv hltPre hltSend hPreSend (by rw [heqPre, heqSend]; rfl) p
  have hhb2 := hb_of_k11_cas inv hltSend hltRecv hk r₂ (g.localRankOf r₁)
    (by rw [hpeer]; exact heqSend) heqRecv p
  have hhb3 := hb_of_po inv hltRecv hltPost hRecvPost (by rw [heqRecv, heqPost]; rfl) p
  refine ⟨iPre, iSend, iRecv, iPost, hPreSend, hSendRecv, hRecvPost,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hltPre, heqPre]; rfl,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hltSend, heqSend]; rfl,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hltRecv, heqRecv]; rfl,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hltPost, heqPost]; rfl,
    hhb1, hhb2, hhb3, Relation.TransGen.trans (Relation.TransGen.trans hhb1 hhb2) hhb3⟩

/-- Complete postcondition of `K` consecutive D3 launches (`d3ReuseLaunch g K w`) from `σ`:
1. If `0 < K`, ALL K11 flag words across ALL ranks and ALL local peers equal `0` (`FlagsZero`) —
   ready for launch `K` with zero dirty leftovers!
2. For EVERY launch `k < K`, EVERY rank `r`, and EVERY same-node local peer `t`, `r`'s observation
   cell `obsCell r t k` holds the exact launch-`k` payload of `peerOf r t` (proving no stale
   cross-launch bleed and no premature K11 release!).
3. Every exterior memory cell outside `signal_pad[0 .. padZeroLen)`, `payload`, and `obs[0 .. K*L)`
   is preserved byte-for-byte from `σ`. -/
def D3ReusePost (g : D3Geom) (K : Nat) (σ : DistState) (f : Config Nat) : Prop :=
  (0 < K → FlagsZero g f.mem) ∧
  (∀ (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K →
    f.mem.cell (g.obsCell r t k) = .of .nat (g.payloadVal (g.peerOf r t) k)) ∧
  (∀ q : Addr,
    (∀ r : Fin g.W, ¬ (q.space = .global r.val ∧ q.region = ("signal_pad" : RegionName) ∧ q.offset < g.padZeroLen)) →
    (∀ r : Fin g.W, q ≠ payloadCell r) →
    (∀ (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K → q ≠ g.obsCell r t k) →
    f.mem.cell q = σ.cell q)

/-- Full `ImplementsAll` for `K` consecutive D3 launches (`d3ReuseLaunch g K w`) from ANY initial
state `σ` (even arbitrarily dirty `signal_pad`!). -/
theorem d3ReuseLaunch_implementsAll (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    ImplementsAll (d3ReuseLaunch g K w) σ (D3ReusePost g K σ) := by
  refine ⟨d3ReuseLaunch_safe g K w σ, fun sched f run hcomp => ?_⟩
  obtain ⟨inv⟩ := reuseInv_of_run run
  have hH := g.halfStride_eq
  have hall_done : ∀ q : Fin g.W, inv.stage q = 2 * (K * g.launchStride) + 1 := fun q => by
    have hpc := hcomp.1 (ctaAgent q)
    rw [inv.pc_rank q] at hpc
    unfold cursorOfStage at hpc
    by_cases h1 : inv.stage q < 2 * (K * g.launchStride)
    · rw [if_pos h1] at hpc
      by_cases h2 : inv.stage q % 2 = 0
      · rw [if_pos h2] at hpc; cases hpc
      · rw [if_neg h2] at hpc
        have : inv.stage q / 2 < K * g.launchStride := by omega
        unfold rankProgram at hpc; simp only [this, ↓reduceIte] at hpc
        split_ifs at hpc <;> simp [Next.cursor] at hpc
    · rw [if_neg h1] at hpc
      by_cases h2 : inv.stage q = 2 * (K * g.launchStride)
      · rw [if_pos h2] at hpc; cases hpc
      · have := inv.stage_le q; omega
  have hmulK : 2 * (K * g.launchStride) = K * g.halfStride := by
    unfold D3Geom.halfStride; rw [Nat.mul_left_comm]
  refine ⟨?_, ?_, inv.exterior_mem⟩
  · intro hKpos d lp
    rw [inv.flag_mem d lp]; unfold expectedFlagCell
    rw [if_neg (by
      rintro (rfl | hltz)
      · omega
      · rw [hall_done] at hltz; unfold D3Geom.stZeroDone at hltz; omega)]
    rw [if_neg (by
      rintro ⟨k', hk', _, hlt⟩
      rw [hall_done] at hlt
      have : (k' + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk'
      rw [Nat.add_mul, Nat.one_mul] at this
      unfold D3Geom.stRecvFired at hlt; have := lp.isLt; omega)]
    rfl
  · intro r t k hk
    apply inv.obs_mem r t k hk
    rw [hall_done]
    have : (k + 1) * g.halfStride ≤ K * g.halfStride := Nat.mul_le_mul_right _ hk
    rw [Nat.add_mul, Nat.one_mul] at this
    unfold D3Geom.stPostReadDone; omega

/-- **Inductive `K`-Launch Flag-Reuse Composition Theorem:**
For ANY `K` (`0 < K`) and ANY (even dirty) initial state `σ`, after ANY complete `K`-launch execution
ending in state `f`, the resulting memory `f.mem` satisfies `g.FlagsZero f.mem` AND feeds directly
into a subsequent launch (or `M` additional launches) that is itself `Safe`, `Completes`,
`CanCompleteFromEveryPrefix`, and `ImplementsAll (D3ReusePost g M f.mem)` — preserving
`g.FlagsZero` inductively across arbitrary consecutive launch sequences! -/
theorem d3Reuse_inductive_step (g : D3Geom) (K M : Nat) (hK : 0 < K) (w : CellWrites)
    (σ : DistState) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseLaunch g K w) ((d3ReuseLaunch g K w).initial σ) sched f)
    (hcomp : Complete f) :
    FlagsZero g f.mem ∧
    ImplementsAll (d3ReuseLaunch g M w) f.mem (D3ReusePost g M f.mem) ∧
    CanCompleteFromEveryPrefix (d3ReuseLaunch g M w) f.mem ∧
    Completes (d3ReuseLaunch g M w) f.mem :=
  ⟨((d3ReuseLaunch_implementsAll g K w σ).2 sched f run hcomp).1 hK,
   d3ReuseLaunch_implementsAll g M w f.mem,
   d3ReuseLaunch_canCompleteFromEveryPrefix g M w f.mem,
   d3ReuseLaunch_completes g M w f.mem⟩

/-- Bundled headline positive theorem for arbitrary `D3Geom`, arbitrary `K` consecutive launches,
and arbitrary initial `σ`. -/
theorem d3ReuseLaunch_correct (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    SoundLaunch (d3ReuseLaunch g K w) ∧
    DRF (d3ReuseLaunch g K w) σ ∧
    Safe (d3ReuseLaunch g K w) σ ∧
    CanCompleteFromEveryPrefix (d3ReuseLaunch g K w) σ ∧
    Completes (d3ReuseLaunch g K w) σ ∧
    ImplementsAll (d3ReuseLaunch g K w) σ (D3ReusePost g K σ) :=
  ⟨d3ReuseLaunch_sound g K w,
   d3ReuseLaunch_drf g K w σ,
   d3ReuseLaunch_safe g K w σ,
   d3ReuseLaunch_canCompleteFromEveryPrefix g K w σ,
   d3ReuseLaunch_completes g K w σ,
   d3ReuseLaunch_implementsAll g K w σ⟩

/-! ## Section 8: Three Negative Controls on Variants of the Same D3 Model

Each negative control removes ONE mechanism of D3's K11 flag-reuse protocol, on a variant program
that reuses the model's segments and CAS groups on the 2-rank intra-node geometry `geom1x2`
(`nnodes = 1`, `localWorldSize = 2`, `W = 2`), and proves concrete defects while the unmodified
positive launch `d3ReuseLaunch` is `Safe` and `ImplementsAll`. Neg 1 needs a dirty flag `= 1` at
entry: the host zeroes the pad once at context creation (L440) and the positive theorems leave all
flags 0 after every completed launch, so (inference, not proved) without L139 the defect appears
only from a dirty start, such as an aborted launch. Neg 3's race is on the stand-in poll word,
which the real program does not read at `nnodes = 1`; it is evidence about the model. The real
hazard behind it (L291 remote reads of the relay's words against the next launch's L139) exists
only when `nnodes ≥ 2`, and only in the original source.

1. **Neg 1 (`negNoZeroLaunch`):** omit L139 `signal_pad` zeroing before L142 from a dirty flag
   `flagCell r1 lp0 = 1` → complete run with premature K11 release, concrete `DataRace` (`¬ DRF`)
   on `payloadCell r0`, stale cross-rank readback (`999 ≠ 103`), and leftover dirty flag (`¬ FlagsZero`).
2. **Neg 2 (`negNoOpenBarLaunch`):** omit L142 opening PE barrier between L139 zeroing and L272 K11
   from a clean zeroed `signal_pad` → reachable prefix with concrete `DataRace` (`¬ DRF`) on
   `flagCell r1 lp0` AND permanent lost-signal deadlock (`¬ CanCompleteFromEveryPrefix`).
3. **Neg 3 (`negNoCloseBarLaunch`):** omit L310 closing PE barrier between launch 0 and launch 1
   (keeping BOTH L139 and L142 in BOTH launches!) from clean zeroed `signal_pad` → reachable prefix
   with concrete `DataRace` (`¬ DRF`) on `padSignalCell r1` (`signal_pad + 1`) between launch 0's
   post-K11 read and launch 1's opening L139 zeroing. -/

/-- Shared 1-node × 2-local-rank geometry (`W = 2`) for all three negative controls. -/
def geom1x2 : D3Geom := ⟨1, 2, by decide, by decide⟩

def r0_1x2 : Fin geom1x2.W := ⟨0, by decide⟩
def r1_1x2 : Fin geom1x2.W := ⟨1, by decide⟩
def lp0_1x2 : Fin geom1x2.localWorldSize := ⟨0, by decide⟩
def lp1_1x2 : Fin geom1x2.localWorldSize := ⟨1, by decide⟩

/-- Clean initial state on `geom1x2`: all K11 flags `0`, `payloadCell r0 = 999`, `payloadCell r1 = 888`. -/
def cleanInit1x2 (w : CellWrites) : DistState :=
  let s0 := DistState.single default
  let s1 := w.put s0 (payloadCell r0_1x2) (.of .nat 999)
  let s2 := w.put s1 (payloadCell r1_1x2) (.of .nat 888)
  let s3 := w.put s2 (geom1x2.flagCell r0_1x2 lp0_1x2) (.of .nat 0)
  let s4 := w.put s3 (geom1x2.flagCell r0_1x2 lp1_1x2) (.of .nat 0)
  let s5 := w.put s4 (geom1x2.flagCell r1_1x2 lp0_1x2) (.of .nat 0)
  w.put s5 (geom1x2.flagCell r1_1x2 lp1_1x2) (.of .nat 0)

/-- Dirty initial state on `geom1x2`: identical to `cleanInit1x2` except `flagCell r1 lp0 = 1`
(modeling a stale / unzeroed K11 flag word from a prior round). -/
def dirtyInit1x2 (w : CellWrites) : DistState :=
  w.put (cleanInit1x2 w) (geom1x2.flagCell r1_1x2 lp0_1x2) (.of .nat 1)

/-- General 10-line no-HB lemma for adjacent indices `i` and `i + 1` where `h[i + 1]` is a
`.segment` owned by a different program `b` than `h[i]`. -/
private theorem not_hb_adj_segment {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i : Nat} {x : Occurrence} {b : Agent} {rd wr : Set Addr}
    (hxi : h[i]? = some x) (hxj : h[i + 1]? = some (.segment b rd wr))
    (hne : x.program? ≠ some b) : ¬ HB l h p i (i + 1) := by
  intro hhb
  -- Any `HB` chain from `i` to `i + 1` must be a single `DirectHB` edge!
  have hdir : DirectHB l h p i (i + 1) := by
    cases hhb with
    | single hd => exact hd
    | tail hpre hlast =>
      have h1 : i < _ := HB.lt hpre
      have h2 : _ < i + 1 := hlast.choose_spec.choose_spec.2.2.1
      omega
  obtain ⟨x', y', hx', hy', -, hdisj⟩ := hdir
  rw [hxi, Option.some.injEq] at hx'; subst hx'
  rw [hxj, Option.some.injEq] at hy'; subst hy'
  have hno_ev : (h[i + 1]? >>= Occurrence.event?) = none := by rw [hxj]; rfl
  rcases hdisj with ⟨a, ha1, ha2⟩ | hR | ⟨_, _, _, hy⟩ | ⟨_, _, _, _, _, hy, _⟩ | hC | hB | hQ
  · simp [Occurrence.program?] at ha2; subst ha2; exact hne ha1
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hR
    rw [hno_ev] at hdst; cases hdst
  · cases hy
  · simp [Occurrence.event?] at hy
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hC
    rw [hno_ev] at hdst; cases hdst
  · obtain ⟨_, _, _, _, _, _, _, _, _, hR⟩ := hB
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hR
    rw [hno_ev] at hdst; cases hdst
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hQ
    rw [hno_ev] at hdst; cases hdst

/-- Extract the post-step configuration of a concrete `step` derivation definitionally. -/
private abbrev stepTarget {P : Type} {l : Launch P} {c₁ c₂ : Config P} {ch : Choice}
    (_ : step l c₁ ch c₂) : Config P := c₂

/-- General helper: `Run` composition (`Run l s₁ cs₁ s₂ → Run l s₂ cs₂ s₃ → Run l s₁ (cs₁ ++ cs₂) s₃`). -/
private theorem run_append {P : Type} {l : Launch P} {s₁ s₂ s₃ : Config P} {cs₁ cs₂ : Schedule}
    (r₁ : Run l s₁ cs₁ s₂) (r₂ : Run l s₂ cs₂ s₃) : Run l s₁ (cs₁ ++ cs₂) s₃ := by
  induction r₁ with
  | nil _ => exact r₂
  | cons mv _ ih => exact .cons mv (ih r₂)

/-- Helper: no cell is `InFlight` when no occurrence in `history` is an `.initiate` event. -/
private theorem not_inFlight_of_no_init {tr : Trace} (hni : ∀ ae ∈ tr, ∀ t, ae.2 ≠ .initiate t)
    (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hinit_pos : 0 < tr.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, hmem, hdec⟩ := List.countP_pos_iff.mp hinit_pos
  exact hni ae hmem t (of_decide_eq_true hdec)

private theorem noInit_seg {h : History} {a : Agent} {rd wr : Set Addr}
    (hh : ∀ ae ∈ h.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t) :
    ∀ ae ∈ (h ++ [Occurrence.segment a rd wr]).filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t := by
  intro ae hae t hev
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    List.append_nil] at hae
  exact hh ae hae t hev

private theorem noInit_iss {h : History} {a : Agent} {e : Emission}
    (hh : ∀ ae ∈ h.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t)
    (he : ∀ t, e.event ≠ .initiate t) :
    ∀ ae ∈ (h ++ [Occurrence.issued a e]).filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t := by
  intro ae hae t hev
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hae
  rcases hae with hae | rfl
  · exact hh ae hae t hev
  · exact he t hev

/-- Compact snapshot along a concrete 2-rank (`geom1x2`) negative-control execution, avoiding
deep nested `Function.update` / `History` term blowup in `whnf`. -/
private structure NegSnap (L : Launch Nat) (σ₀ : DistState) where
  sched : Schedule
  cfg : Config Nat
  run : Run L (L.initial σ₀) sched cfg
  pc0 : Option (Cursor Nat)
  pc1 : Option (Cursor Nat)
  at0 : cfg.pc (ctaAgent r0_1x2) = pc0
  at1 : cfg.pc (ctaAgent r1_1x2) = pc1
  oth : ∀ a, a ≠ ctaAgent r0_1x2 → a ≠ ctaAgent r1_1x2 → cfg.pc a = none
  pend : cfg.pending = []
  noInit : ∀ ae ∈ cfg.history.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t
  barCount : Nat
  atBar : Counter.value L.initialCount cfg.toMachine.trace peBarCounter = barCount

private theorem hne01_1x2 : ctaAgent r0_1x2 ≠ ctaAgent r1_1x2 := by
  intro h; have := ctaAgent_inj h; cases this

private theorem hne10_1x2 : ctaAgent r1_1x2 ≠ ctaAgent r0_1x2 := hne01_1x2.symm

/-- Advance a `NegSnap` by one `step` of rank `r` with explicit post-step `mem`, `pc`, `history` tail, and `barCount`. -/
private def NegSnap.advance {L : Launch Nat} {σ₀ : DistState} (s : NegSnap L σ₀)
    (r : Fin geom1x2.W) {c' : Config Nat} (mv : step L s.cfg (.agent (ctaAgent r)) c')
    (pcNew : Option (Cursor Nat))
    (hpc' : c'.pc = Function.update s.cfg.pc (ctaAgent r) pcNew)
    (hpend' : c'.pending = [])
    (hni' : ∀ ae ∈ c'.history.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t)
    (b' : Nat)
    (hbar' : Counter.value L.initialCount c'.toMachine.trace peBarCounter = b') :
    NegSnap L σ₀ where
  sched := s.sched ++ [.agent (ctaAgent r)]
  cfg := c'
  run := run_append s.run (.cons mv (.nil _))
  pc0 := if r = r0_1x2 then pcNew else s.pc0
  pc1 := if r = r1_1x2 then pcNew else s.pc1
  at0 := by
    rw [hpc']
    by_cases h : r = r0_1x2
    · subst h; simp [Function.update_self]
    · have hne : ctaAgent r0_1x2 ≠ ctaAgent r := fun he => h (ctaAgent_inj he).symm
      simp [h, hne, s.at0]
  at1 := by
    rw [hpc']
    by_cases h : r = r1_1x2
    · subst h; simp [Function.update_self]
    · have hne : ctaAgent r1_1x2 ≠ ctaAgent r := fun he => h (ctaAgent_inj he).symm
      simp [h, hne, s.at1]
  oth := by
    intro a ha0 ha1; rw [hpc']
    have hne : a ≠ ctaAgent r := by
      have h01 : r = r0_1x2 ∨ r = r1_1x2 := by fin_cases r <;> simp [r0_1x2, r1_1x2]
      rcases h01 with rfl | rfl; exact ha0; exact ha1
    simp [hne, s.oth a ha0 ha1]
  pend := hpend'
  noInit := hni'
  barCount := b'
  atBar := hbar'

/-! ### Negative Control 1: Omit L139 Zeroing (`negNoZeroLaunch`) -/

/-- Mutated D3 program omitting ONLY L139 `zeroFlagsSeg` (`rem = 0` runs `idleSeg`),
keeping both L142 opening PE barrier and L310 closing PE barrier intact. -/
noncomputable def negNoZeroProgram (g : D3Geom) (K : Nat) (r : Fin g.W) : AgentProgram Nat where
  segment pc :=
    if pc < K * g.launchStride then
      let k := pc / g.launchStride
      let rem := pc % g.launchStride
      if rem = 2 then writePayloadSeg g r k
      else if rem = 2 + 2 * g.localWorldSize then readPeersSeg g r k
      else idleSeg (ctaAgent r)
    else idleSeg (ctaAgent r)
  next := (rankProgram g K r).next

/-- Negative-control launch 1: identical to `d3ReuseLaunch` except L139 `zeroFlagsSeg` is omitted. -/
noncomputable def negNoZeroLaunch (g : D3Geom) (K : Nat) (w : CellWrites) : Launch Nat :=
  { d3ReuseLaunch g K w with
    program := fun a =>
      match a with
      | .cta ⟨rv, [0]⟩ => if h : rv < g.W then negNoZeroProgram g K ⟨rv, h⟩ else dummyProgram a
      | _ => dummyProgram a }

/-- **Negative Control 1 (`negNoZero_defects`):** omitting L139 zeroing on `geom1x2` (`K = 1`) from
`dirtyInit1x2 w` (where `flagCell r1 lp0 = 1`) admits a **complete** run with:
1. a concrete `DataRace` (`¬ DRF`) on `payloadCell r0` (rank 1 reads stale `999` BEFORE rank 0 writes `103`),
2. stale cross-rank readback `obsCell r1 lp0 0 = .of .nat 999 ≠ .of .nat (geom1x2.payloadVal r0 0)`,
3. dirty leftover flag `flagCell r1 lp0 = .of .nat 1 ≠ .of .nat 0` (`¬ FlagsZero`),
while the unmodified positive `d3ReuseLaunch` from the EXACT SAME `dirtyInit1x2 w` IS `Safe`, `DRF`,
restores `FlagsZero`, and reads `103`! -/
theorem negNoZero_defects (w : CellWrites) :
    (∃ sched final,
      Run (negNoZeroLaunch geom1x2 1 w) ((negNoZeroLaunch geom1x2 1 w).initial (dirtyInit1x2 w)) sched final ∧
      Complete final ∧
      DataRace (negNoZeroLaunch geom1x2 1 w) final.history ∧
      final.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) = .of .nat 999 ∧
      final.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) ≠ .of .nat (geom1x2.payloadVal r0_1x2 0) ∧
      final.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 1 ∧
      ¬ FlagsZero geom1x2 final.mem) ∧
    ¬ DRF (negNoZeroLaunch geom1x2 1 w) (dirtyInit1x2 w) := by
  set L := negNoZeroLaunch geom1x2 1 w
  set σ₀ := dirtyInit1x2 w
  -- Initial memory values in `σ₀`
  have hσ_p0 : σ₀.cell (payloadCell r0_1x2) = .of .nat 999 := by
    simp only [σ₀, dirtyInit1x2, cleanInit1x2]
    rw [w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide),
        w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide),
        w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide), w.read_same]
  have hσ_f00 : σ₀.cell (geom1x2.flagCell r0_1x2 lp0_1x2) = .of .nat 0 := by
    simp only [σ₀, dirtyInit1x2, cleanInit1x2]
    rw [w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide),
        w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide), w.read_same]
  have hσ_f01 : σ₀.cell (geom1x2.flagCell r0_1x2 lp1_1x2) = .of .nat 0 := by
    simp only [σ₀, dirtyInit1x2, cleanInit1x2]
    rw [w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide),
        w.read_other _ _ _ _ (by decide), w.read_same]
  have hσ_f10 : σ₀.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 1 := by
    simp only [σ₀, dirtyInit1x2]; exact w.read_same _ _ _
  have hσ_f11 : σ₀.cell (geom1x2.flagCell r1_1x2 lp1_1x2) = .of .nat 0 := by
    simp only [σ₀, dirtyInit1x2, cleanInit1x2]
    rw [w.read_other _ _ _ _ (by decide), w.read_same]
  have hacc_flag : ∀ (r d : Fin geom1x2.W) (lp : Fin geom1x2.localWorldSize),
      AccessibleAt L.symm (ctaAgent r) (geom1x2.flagCell d lp) := fun _ _ _ =>
    ⟨trivial, Or.inr (by simp [L, negNoZeroLaunch, d3ReuseLaunch, d3Symm, D3Geom.flagCell])⟩
  have hacc_pe : ∀ (r : Fin geom1x2.W) (ev : Event), ev = peArriveEv ∨ (∃ n, ev = peWaitEv n) →
      ev.AccessibleBy L.symm (ctaAgent r) := fun r ev hev _ _ _ hm => by
    rcases hev with rfl | ⟨n, rfl⟩ <;> simp [peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hm
  -- Snapshot step builders (O(1) each; `mem` stays explicit, `pc`/`history`/`barCount` stay abstract!)
  have doIdle : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (pc : Nat) (pcNew : Option (Cursor Nat)),
      s.cfg.pc (ctaAgent r) = some (.ready pc) →
      (negNoZeroProgram geom1x2 1 r).segment pc = idleSeg (ctaAgent r) →
      ((negNoZeroProgram geom1x2 1 r).next pc s.cfg.mem).cursor = pcNew →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = s.cfg.mem ∧ s'.pc0 = (if r = r0_1x2 then pcNew else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then pcNew else s.pc1) ∧ s'.barCount = s.barCount ∧
        ∃ ext, s'.cfg.history = s.cfg.history ++ ext := by
    intro s r pc pcNew hpc hseg hnx
    have hprog : L.program (ctaAgent r) = negNoZeroProgram geom1x2 1 r := by
      simp [L, negNoZeroLaunch, ctaAgent, r.isLt]
    have hseg' : idleSeg (ctaAgent r) = (L.program (ctaAgent r)).segment pc := by rw [hprog, hseg]
    have hnx' : ((L.program (ctaAgent r)).next pc s.cfg.mem).cursor = pcNew := by rw [hprog]; exact hnx
    have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl
      (fun _ hp => by rcases hp with hp | hp <;> exact False.elim hp) rfl
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.segment (ctaAgent r) ∅ ∅]).filterMap Occurrence.event?) _ = _
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
      exact s.atBar
    exact ⟨s.advance r mv pcNew (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar',
      rfl, rfl, rfl, rfl, [Occurrence.segment (ctaAgent r) ∅ ∅], rfl⟩
  have doWritePayload : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W),
      s.cfg.pc (ctaAgent r) = some (.ready 2) →
      ∃ s' : NegSnap L σ₀,
        s'.cfg.mem = plainWriteState r "payload" (fun off => decide (off = 0))
          (fun _ _ => .of .nat (geom1x2.payloadVal r 0)) s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.waiting (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.waiting (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)) else s.pc1) ∧
        s'.barCount = s.barCount ∧
        s'.cfg.history = s.cfg.history ++ [Occurrence.segment (ctaAgent r)
          ((writePayloadSeg geom1x2 r 0).reads s.cfg.mem) ((writePayloadSeg geom1x2 r 0).writes s.cfg.mem)] := by
    intro s r hpc
    have hprog : L.program (ctaAgent r) = negNoZeroProgram geom1x2 1 r := by
      simp [L, negNoZeroLaunch, ctaAgent, r.isLt]
    have hseg' : writePayloadSeg geom1x2 r 0 = (L.program (ctaAgent r)).segment 2 := by
      rw [hprog]; simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]
    have hnx' : ((L.program (ctaAgent r)).next 2 s.cfg.mem).cursor =
        some (.waiting (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)) := by
      rw [hprog]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp0_1x2, Next.cursor]
    have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl (fun p hp => by
      refine ⟨?_, not_inFlight_of_no_init s.noInit p⟩
      rcases hp with hp | hp
      · exact False.elim hp
      · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
      exact s.atBar
    exact ⟨s.advance r mv _ (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar',
      rfl, rfl, rfl, rfl, rfl⟩
  have doReadPeers : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W),
      s.cfg.pc (ctaAgent r) = some (.ready 6) →
      ∃ s' : NegSnap L σ₀,
        s'.cfg.mem = plainWriteState r "obs"
          (fun off => decide (0 * geom1x2.localWorldSize ≤ off ∧ off < (0 + 1) * geom1x2.localWorldSize))
          (fun σ off => if h : off - 0 * geom1x2.localWorldSize < geom1x2.localWorldSize then
            σ.cell (payloadCell (geom1x2.peerOf r ⟨off - 0 * geom1x2.localWorldSize, h⟩))
            else .of .nat 0) s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 7)) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 7)) else s.pc1) ∧
        s'.barCount = s.barCount ∧
        s'.cfg.history = s.cfg.history ++ [Occurrence.segment (ctaAgent r)
          ((readPeersSeg geom1x2 r 0).reads s.cfg.mem) ((readPeersSeg geom1x2 r 0).writes s.cfg.mem)] := by
    intro s r hpc
    have hprog : L.program (ctaAgent r) = negNoZeroProgram geom1x2 1 r := by
      simp [L, negNoZeroLaunch, ctaAgent, r.isLt]
    have hseg' : readPeersSeg geom1x2 r 0 = (L.program (ctaAgent r)).segment 6 := by
      rw [hprog]; simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]
    have hnx' : ((L.program (ctaAgent r)).next 6 s.cfg.mem).cursor =
        some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 7)) := by
      rw [hprog]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, Next.cursor]
    have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl (fun p hp => by
      refine ⟨?_, not_inFlight_of_no_init s.noInit p⟩
      rcases hp with ⟨_, rfl | rfl⟩ | hp
      · exact ⟨trivial, Or.inr (by simp [L, negNoZeroLaunch, d3ReuseLaunch, d3Symm, payloadCell])⟩
      · exact ⟨trivial, Or.inr (by simp [L, negNoZeroLaunch, d3ReuseLaunch, d3Symm, D3Geom.padSignalCell])⟩
      · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
      exact s.atBar
    exact ⟨s.advance r mv _ (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar',
      rfl, rfl, rfl, rfl, rfl⟩
  have doArrive : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (pcNext : Nat),
      s.cfg.pc (ctaAgent r) = some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pcNext)) →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.ready pcNext) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.ready pcNext) else s.pc1) ∧
        s'.barCount = s.barCount + 1 ∧ ∃ ext, s'.cfg.history = s.cfg.history ++ ext := by
    intro s r pcNext hpc
    have hpend := s.pend
    have hfg : FireGroup L (ctaAgent r) s.cfg.toMachine [⟨ctaAgent r, peArriveEv, .noValue⟩]
        { mem := s.cfg.mem, history := s.cfg.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩], pending := [] }
        [none] :=
      .cons (hacc_pe r _ (Or.inl rfl))
        (fun _ _ _ hm => by simp [peArriveEv, Event.accesses, Bump.accesses, peBarCounter] at hm)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho))
        (by rw [← hpend]; exact .bump _ _ (Counter.value L.initialCount s.cfg.toMachine.trace peBarCounter) (fun _ => rfl))
        (.nil _)
    have mv := step.fire (l := L) (s := s.cfg) hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r) hfg
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount + 1 := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
      rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
      dsimp only [Occurrence.event?]
      rw [counter_value_append_arrive]
      exact congrArg (· + 1) s.atBar
    exact ⟨s.advance r mv (some (.ready pcNext)) rfl rfl (noInit_iss s.noInit (by rintro _ ⟨⟩)) (s.barCount + 1) hbar',
      rfl, rfl, rfl, rfl, [_], rfl⟩
  have doWait : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (thr pcNext : Nat),
      s.cfg.pc (ctaAgent r) = some (.waiting ⟨ctaAgent r, peWaitEv thr, .noValue⟩ [] (fun _ => pcNext)) →
      thr ≤ s.barCount →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.ready pcNext) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.ready pcNext) else s.pc1) ∧
        s'.barCount = s.barCount ∧ ∃ ext, s'.cfg.history = s.cfg.history ++ ext := by
    intro s r thr pcNext hpc hle
    have hpend := s.pend
    have hge : thr ≤ Counter.value L.initialCount s.cfg.toMachine.trace peBarCounter := by rw [s.atBar]; exact hle
    have hfg : FireGroup L (ctaAgent r) s.cfg.toMachine [⟨ctaAgent r, peWaitEv thr, .noValue⟩]
        { mem := s.cfg.mem, history := s.cfg.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv thr, .noValue⟩], pending := [] }
        [none] :=
      .cons (hacc_pe r _ (Or.inr ⟨thr, rfl⟩))
        (fun _ _ _ hm => by simp [peWaitEv, Event.accesses, peBarCounter] at hm)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho))
        (by rw [← hpend]; exact .wait _ _ _ _ _ (Counter.value L.initialCount s.cfg.toMachine.trace peBarCounter) rfl hge)
        (.nil _)
    have mv := step.fire (l := L) (s := s.cfg) hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r) hfg
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
      rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
      dsimp only [Occurrence.event?]
      rw [counter_value_append_nonBump (fun _ hb => by simp [peWaitEv, Event.bump?] at hb)]
      exact s.atBar
    exact ⟨s.advance r mv (some (.ready pcNext)) rfl rfl (noInit_iss s.noInit (by rintro _ ⟨⟩)) s.barCount hbar',
      rfl, rfl, rfl, rfl, [_], rfl⟩
  have doCas : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (hd : Emission) (tl : List Emission) (pcNext : Nat)
      (d : Fin geom1x2.W) (lp : Fin geom1x2.localWorldSize)
      (expected nextVal : Nat) (oR oW : MemOrder),
      hd = ⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩ →
      tl = [⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩] →
      s.cfg.pc (ctaAgent r) = some (.waiting hd tl (fun _ => pcNext)) →
      s.cfg.mem.cell (geom1x2.flagCell d lp) = .of .nat expected →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = w.put s.cfg.mem (geom1x2.flagCell d lp) (.of .nat nextVal) ∧
        s'.pc0 = (if r = r0_1x2 then some (.ready pcNext) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.ready pcNext) else s.pc1) ∧
        s'.barCount = s.barCount ∧ ∃ ext, s'.cfg.history = s.cfg.history ++ ext := by
    intro s r hd tl pcNext d lp expected nextVal oR oW hhd htl hpc hcell
    subst hhd; subst htl
    have hpend := s.pend
    have hread : s.cfg.toMachine.count? L.initialCount (.word (geom1x2.flagCell d lp)) = some expected := by
      rw [Machine.count?, hcell]; rfl
    have hown : ∀ x ∈ ([⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩,
        ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩] : List Emission),
        x.actor.within (ctaAgent r) := by
      intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> exact ctaAgent_within_self r
    have hni1 := noInit_iss s.noInit (a := ctaAgent r)
      (e := ⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩) (by rintro _ ⟨⟩)
    have hni2 := noInit_iss hni1 (a := ctaAgent r)
      (e := ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩) (by rintro _ ⟨⟩)
    have hfg : FireGroup L (ctaAgent r) s.cfg.toMachine
        [⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩,
         ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩]
        { mem := w.put s.cfg.mem (geom1x2.flagCell d lp) (.of .nat nextVal),
          history := (s.cfg.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩]) ++
            [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩],
          pending := [] }
        [some (.of .nat expected), none] :=
      .cons (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag r d lp)
        (fun _ p _ _ => not_inFlight_of_no_init s.noInit p)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho))
        (by rw [← hpend]; exact .wait _ _ _ _ _ expected hread rfl)
        (.cons (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag r d lp)
          (fun _ p _ _ => not_inFlight_of_no_init hni1 p)
          (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> cases ho)
          (.bump _ _ 0 (fun h => by cases h))
          (.nil _))
    have mv := step.fire (l := L) (s := s.cfg) hpc hown hfg
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ (((s.cfg.history ++ [_]) ++ [_]).filterMap Occurrence.event?) _ = _
      rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
      dsimp only [Occurrence.event?]
      rw [counter_value_append_nonBump (fun b hb => by simp [Event.bump?] at hb; subst hb; intro hc; cases hc),
          counter_value_append_nonBump (fun _ hb => by simp [Event.bump?] at hb)]
      exact s.atBar
    exact ⟨s.advance r mv (some (.ready pcNext)) rfl rfl hni2 s.barCount hbar',
      rfl, rfl, rfl, rfl, [_, _], by simp [NegSnap.advance, List.append_assoc]; exact ⟨rfl, rfl⟩⟩
  -- Initial snapshot `s0`
  let s0 : NegSnap L σ₀ :=
    { sched := [], cfg := L.initial σ₀, run := .nil _, pc0 := some (.ready 0), pc1 := some (.ready 0)
      at0 := by simp [Launch.initial, L, negNoZeroLaunch, d3ReuseLaunch, ctaAgent, r0_1x2, geom1x2, D3Geom.W]
      at1 := by simp [Launch.initial, L, negNoZeroLaunch, d3ReuseLaunch, ctaAgent, r1_1x2, geom1x2, D3Geom.W]
      oth := fun a ha0 ha1 => by
        simp [Launch.initial, L, negNoZeroLaunch, d3ReuseLaunch]
        cases a with
        | cta c =>
          cases c with
          | mk rv pid =>
            cases pid with
            | nil => rfl
            | cons p0 ps =>
              cases p0 with
              | zero =>
                cases ps with
                | nil =>
                  have hge : ¬ rv < geom1x2.W := by
                    intro hlt
                    match rv with
                    | 0 => exact ha0 rfl
                    | 1 => exact ha1 rfl
                    | n + 2 => exact Nat.not_lt.mpr (Nat.le_add_left 2 n) hlt
                  simp [hge]
                | cons _ _ => rfl
              | succ _ => rfl
        | _ => rfl
      pend := rfl, noInit := by simp [Launch.initial], barCount := 0
      atBar := rfl }
  -- Phase A: Both ranks pass opening barrier `L142` (omitting L139 zero!) to reach `pc = 2`.
  obtain ⟨s1, hm1, hp1_0, hp1_1, hb1, -⟩ := doIdle s0 r0_1x2 0 _ s0.at0 (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s2, hm2, hp2_0, hp2_1, hb2, -⟩ := doArrive s1 r0_1x2 1 (by rw [s1.at0, hp1_0]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, Next.cursor])
  obtain ⟨s3, hm3, hp3_0, hp3_1, hb3, -⟩ := doIdle s2 r1_1x2 0 _ (by rw [s2.at1, hp2_1, hp1_1]; simp [r0_1x2, r1_1x2, s0]) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s4, hm4, hp4_0, hp4_1, hb4, -⟩ := doArrive s3 r1_1x2 1 (by rw [s3.at1, hp3_1]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, Next.cursor])
  obtain ⟨s5, hm5, hp5_0, hp5_1, hb5, -⟩ := doIdle s4 r0_1x2 1 _ (by rw [s4.at0, hp4_0, hp3_0, hp2_0]; simp [r0_1x2, r1_1x2]) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s6, hm6, hp6_0, hp6_1, hb6, -⟩ := doWait s5 r0_1x2 2 2 (by rw [s5.at0, hp5_0]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, D3Geom.W, Next.cursor]) (by omega)
  obtain ⟨s7, hm7, hp7_0, hp7_1, hb7, -⟩ := doIdle s6 r1_1x2 1 _ (by rw [s6.at1, hp6_1, hp5_1, hp4_1]; simp [r0_1x2, r1_1x2]) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s8, hm8, hp8_0, hp8_1, hb8, -⟩ := doWait s7 r1_1x2 2 2 (by rw [s7.at1, hp7_1]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, D3Geom.W, Next.cursor]) (by omega)
  have hm8_eq : s8.cfg.mem = σ₀ := by rw [hm8, hm7, hm6, hm5, hm4, hm3, hm2, hm1]; rfl
  -- Phase B: Pause `r0` at `pc = 2`; `r1` runs `writePayload(2)`, `sendCas(0,1)`, `recvCas(0)` (PREMATURE!), `recvCas(1)`, `readPeers(6)` (STALE 999!).
  obtain ⟨s9, hm9, hp9_0, hp9_1, hb9, -⟩ := doWritePayload s8 r1_1x2 (by rw [s8.at1, hp8_1]; simp)
  have hmem9_p0 : s9.cfg.mem.cell (payloadCell r0_1x2) = .of .nat 999 := by
    rw [hm9, hm8_eq, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [payloadCell, r0_1x2, r1_1x2])]; exact hσ_p0
  have hmem9_f00 : s9.cfg.mem.cell (geom1x2.flagCell r0_1x2 lp0_1x2) = .of .nat 0 := by
    rw [hm9, hm8_eq, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hσ_f00
  have hmem9_f01 : s9.cfg.mem.cell (geom1x2.flagCell r0_1x2 lp1_1x2) = .of .nat 0 := by
    rw [hm9, hm8_eq, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hσ_f01
  have hmem9_f10 : s9.cfg.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 1 := by
    rw [hm9, hm8_eq, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hσ_f10
  have hmem9_f11 : s9.cfg.mem.cell (geom1x2.flagCell r1_1x2 lp1_1x2) = .of .nat 0 := by
    rw [hm9, hm8_eq, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hσ_f11
  obtain ⟨s10, hm10, hp10_0, hp10_1, hb10, -⟩ := doCas s9 r1_1x2 (sendCasHead geom1x2 r1_1x2 lp0_1x2) (sendCasTail geom1x2 r1_1x2 lp0_1x2) 3
    r0_1x2 lp1_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r1_1x2, r0_1x2, lp0_1x2, lp1_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r1_1x2, r0_1x2, lp0_1x2, lp1_1x2])
    (by rw [s9.at1, hp9_1]; simp) hmem9_f01
  obtain ⟨s11, hm11, hp11_0, hp11_1, hb11, -⟩ := doIdle s10 r1_1x2 3 _ (by rw [s10.at1, hp10_1]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s12, hm12, hp12_0, hp12_1, hb12, -⟩ := doCas s11 r1_1x2 (sendCasHead geom1x2 r1_1x2 lp1_1x2) (sendCasTail geom1x2 r1_1x2 lp1_1x2) 4
    r1_1x2 lp1_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r1_1x2, lp1_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r1_1x2, lp1_1x2])
    (by rw [s11.at1, hp11_1]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp1_1x2, Next.cursor])
    (by rw [hm11, hm10, w.read_other _ _ _ _ (by decide)]; exact hmem9_f11)
  obtain ⟨s13, hm13, hp13_0, hp13_1, hb13, -⟩ := doIdle s12 r1_1x2 4 _ (by rw [s12.at1, hp12_1]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  -- s14: `r1` fires `recvCas lp0` (**PREMATURELY SUCCEEDS** on dirty `flagCell r1 lp0 = 1 → 0`!)
  obtain ⟨s14, hm14, hp14_0, hp14_1, hb14, -⟩ := doCas s13 r1_1x2 (recvCasHead geom1x2 r1_1x2 lp0_1x2) (recvCasTail geom1x2 r1_1x2 lp0_1x2) 5
    r1_1x2 lp0_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s13.at1, hp13_1]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp0_1x2, Next.cursor])
    (by rw [hm13, hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_other _ _ _ _ (by decide)]; exact hmem9_f10)
  obtain ⟨s15, hm15, hp15_0, hp15_1, hb15, -⟩ := doIdle s14 r1_1x2 5 _ (by rw [s14.at1, hp14_1]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s16, hm16, hp16_0, hp16_1, hb16, -⟩ := doCas s15 r1_1x2 (recvCasHead geom1x2 r1_1x2 lp1_1x2) (recvCasTail geom1x2 r1_1x2 lp1_1x2) 6
    r1_1x2 lp1_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s15.at1, hp15_1]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp1_1x2, Next.cursor])
    (by rw [hm15, hm14, w.read_other _ _ _ _ (by decide), hm13, hm12, w.read_same])
  -- s17 (at index `kRace := s16.cfg.history.length`): `r1` runs `readPeersSeg` (**READS STALE `999`**)!
  obtain ⟨s17, hm17, hp17_0, hp17_1, hb17, hh17⟩ := doReadPeers s16 r1_1x2 (by rw [s16.at1, hp16_1]; simp)
  -- s18 (at index `kRace + 1`, IMMEDIATELY ADJACENT!): `r0` runs `writePayloadSeg` (**CONCRETE DATA RACE**)!
  obtain ⟨s18, hm18, hp18_0, hp18_1, hb18, hh18⟩ := doWritePayload s17 r0_1x2
    (by rw [s17.at0, hp17_0, hp16_0, hp15_0, hp14_0, hp13_0, hp12_0, hp11_0, hp10_0, hp9_0, hp8_0, hp7_0, hp6_0]; simp [r0_1x2, r1_1x2])
  -- Phase C: Complete both ranks!
  obtain ⟨s19, hm19, hp19_0, hp19_1, hb19, hhex19⟩ := doArrive s18 r1_1x2 7 (by rw [s18.at1, hp18_1, hp17_1]; simp [r0_1x2, r1_1x2])
  have hmem19_f00 : s19.cfg.mem.cell (geom1x2.flagCell r0_1x2 lp0_1x2) = .of .nat 0 := by
    rw [hm19, hm18, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]),
        hm17, plainWriteState_cell r1_1x2 plainRegion_obs, if_neg (by simp [D3Geom.flagCell]),
        hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_other _ _ _ _ (by decide),
        hm13, hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_other _ _ _ _ (by decide)]; exact hmem9_f00
  have hmem19_f10 : s19.cfg.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 := by
    rw [hm19, hm18, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]),
        hm17, plainWriteState_cell r1_1x2 plainRegion_obs, if_neg (by simp [D3Geom.flagCell]),
        hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_same]
  have hmem19_f01 : s19.cfg.mem.cell (geom1x2.flagCell r0_1x2 lp1_1x2) = .of .nat 1 := by
    rw [hm19, hm18, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]),
        hm17, plainWriteState_cell r1_1x2 plainRegion_obs, if_neg (by simp [D3Geom.flagCell]),
        hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_other _ _ _ _ (by decide),
        hm13, hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_same]
  have hmem19_obs : s19.cfg.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) = .of .nat 999 := by
    rw [hm19, hm18, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.obsCell]),
        hm17, plainWriteState_cell r1_1x2 plainRegion_obs, if_pos ⟨rfl, rfl, by decide⟩]
    simp only [D3Geom.obsCell, lp0_1x2, Nat.zero_mul, Nat.add_zero, Nat.sub_zero]
    rw [dif_pos (by decide : 0 < geom1x2.localWorldSize)]
    have hpeer : geom1x2.peerOf r1_1x2 ⟨0, by decide⟩ = r0_1x2 := by decide
    rw [hpeer, hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_other _ _ _ _ (by decide),
        hm13, hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_other _ _ _ _ (by decide)]; exact hmem9_p0
  obtain ⟨s20, hm20, hp20_0, hp20_1, hb20, hhex20⟩ := doCas s19 r0_1x2 (sendCasHead geom1x2 r0_1x2 lp0_1x2) (sendCasTail geom1x2 r0_1x2 lp0_1x2) 3
    r0_1x2 lp0_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, lp0_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, lp0_1x2])
    (by rw [s19.at0, hp19_0, hp18_0]; simp [r0_1x2, r1_1x2]) hmem19_f00
  obtain ⟨s21, hm21, hp21_0, hp21_1, hb21, hhex21⟩ := doIdle s20 r0_1x2 3 _ (by rw [s20.at0, hp20_0]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s22, hm22, hp22_0, hp22_1, hb22, hhex22⟩ := doCas s21 r0_1x2 (sendCasHead geom1x2 r0_1x2 lp1_1x2) (sendCasTail geom1x2 r0_1x2 lp1_1x2) 4
    r1_1x2 lp0_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, r1_1x2, lp0_1x2, lp1_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, r1_1x2, lp0_1x2, lp1_1x2])
    (by rw [s21.at0, hp21_0]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp1_1x2, Next.cursor])
    (by rw [hm21, hm20, w.read_other _ _ _ _ (by decide)]; exact hmem19_f10)
  obtain ⟨s23, hm23, hp23_0, hp23_1, hb23, hhex23⟩ := doIdle s22 r0_1x2 4 _ (by rw [s22.at0, hp22_0]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s24, hm24, hp24_0, hp24_1, hb24, hhex24⟩ := doCas s23 r0_1x2 (recvCasHead geom1x2 r0_1x2 lp0_1x2) (recvCasTail geom1x2 r0_1x2 lp0_1x2) 5
    r0_1x2 lp0_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s23.at0, hp23_0]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp0_1x2, Next.cursor])
    (by rw [hm23, hm22, w.read_other _ _ _ _ (by decide), hm21, hm20, w.read_same])
  obtain ⟨s25, hm25, hp25_0, hp25_1, hb25, hhex25⟩ := doIdle s24 r0_1x2 5 _ (by rw [s24.at0, hp24_0]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s26, hm26, hp26_0, hp26_1, hb26, hhex26⟩ := doCas s25 r0_1x2 (recvCasHead geom1x2 r0_1x2 lp1_1x2) (recvCasTail geom1x2 r0_1x2 lp1_1x2) 6
    r0_1x2 lp1_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s25.at0, hp25_0]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, lp1_1x2, Next.cursor])
    (by rw [hm25, hm24, w.read_other _ _ _ _ (by decide), hm23, hm22, w.read_other _ _ _ _ (by decide),
            hm21, hm20, w.read_other _ _ _ _ (by decide)]; exact hmem19_f01)
  obtain ⟨s27, hm27, hp27_0, hp27_1, hb27, hh27⟩ := doReadPeers s26 r0_1x2 (by rw [s26.at0, hp26_0]; simp)
  obtain ⟨s28, hm28, hp28_0, hp28_1, hb28, hhex28⟩ := doArrive s27 r0_1x2 7 (by rw [s27.at0, hp27_0]; simp)
  obtain ⟨s29, hm29, hp29_0, hp29_1, hb29, hhex29⟩ := doIdle s28 r0_1x2 7 _ (by rw [s28.at0, hp28_0]; simp) (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s30, hm30, hp30_0, hp30_1, hb30, hhex30⟩ := doWait s29 r0_1x2 4 8 (by rw [s29.at0, hp29_0]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, D3Geom.W, Next.cursor]) (by omega)
  obtain ⟨s31, hm31, hp31_0, hp31_1, hb31, hhex31⟩ := doIdle s30 r0_1x2 8 none (by rw [s30.at0, hp30_0]; simp)
    (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride])
    (by simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, Next.cursor])
  obtain ⟨s32, hm32, hp32_0, hp32_1, hb32, hhex32⟩ := doIdle s31 r1_1x2 7 _
    (by rw [s31.at1, hp31_1, hp30_1, hp29_1, hp28_1, hp27_1, hp26_1, hp25_1, hp24_1, hp23_1, hp22_1, hp21_1, hp20_1, hp19_1]; simp [r0_1x2, r1_1x2])
    (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride]) rfl
  obtain ⟨s33, hm33, hp33_0, hp33_1, hb33, hhex33⟩ := doWait s32 r1_1x2 4 8 (by rw [s32.at1, hp32_1]; simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, D3Geom.W, Next.cursor]) (by omega)
  obtain ⟨s34, hm34, hp34_0, hp34_1, hb34, hhex34⟩ := doIdle s33 r1_1x2 8 none (by rw [s33.at1, hp33_1]; simp)
    (by simp [negNoZeroProgram, geom1x2, D3Geom.launchStride])
    (by simp [negNoZeroProgram, rankProgram, geom1x2, D3Geom.launchStride, Next.cursor])
  -- Assemble history prefix `s18 → s34`
  obtain ⟨e19, he19⟩ := hhex19; obtain ⟨e20, he20⟩ := hhex20; obtain ⟨e21, he21⟩ := hhex21
  obtain ⟨e22, he22⟩ := hhex22; obtain ⟨e23, he23⟩ := hhex23; obtain ⟨e24, he24⟩ := hhex24
  obtain ⟨e25, he25⟩ := hhex25; obtain ⟨e26, he26⟩ := hhex26; obtain ⟨e28, he28⟩ := hhex28
  obtain ⟨e29, he29⟩ := hhex29; obtain ⟨e30, he30⟩ := hhex30; obtain ⟨e31, he31⟩ := hhex31
  obtain ⟨e32, he32⟩ := hhex32; obtain ⟨e33, he33⟩ := hhex33; obtain ⟨e34, he34⟩ := hhex34
  have hhist_fin : ∃ tail, s34.cfg.history =
      s16.cfg.history ++ [Occurrence.segment (ctaAgent r1_1x2) ((readPeersSeg geom1x2 r1_1x2 0).reads s16.cfg.mem)
        ((readPeersSeg geom1x2 r1_1x2 0).writes s16.cfg.mem),
        Occurrence.segment (ctaAgent r0_1x2) ((writePayloadSeg geom1x2 r0_1x2 0).reads s17.cfg.mem)
        ((writePayloadSeg geom1x2 r0_1x2 0).writes s17.cfg.mem)] ++ tail := by
    refine ⟨e19 ++ e20 ++ e21 ++ e22 ++ e23 ++ e24 ++ e25 ++ e26 ++
      [Occurrence.segment (ctaAgent r0_1x2) ((readPeersSeg geom1x2 r0_1x2 0).reads s26.cfg.mem)
        ((readPeersSeg geom1x2 r0_1x2 0).writes s26.cfg.mem)] ++
      e28 ++ e29 ++ e30 ++ e31 ++ e32 ++ e33 ++ e34, ?_⟩
    rw [he34, he33, he32, he31, he30, he29, he28, hh27, he26, he25, he24, he23, he22, he21, he20, he19, hh18, hh17]
    simp [List.append_assoc]
  -- `Complete s34.cfg`
  have hcomp : Complete s34.cfg := by
    refine ⟨fun a => ?_, fun o ho => by rw [s34.pend] at ho; cases ho⟩
    by_cases h1 : a = ctaAgent r1_1x2
    · subst h1; rw [s34.at1, hp34_1]; simp
    · by_cases h0 : a = ctaAgent r0_1x2
      · subst h0; rw [s34.at0, hp34_0, hp33_0, hp32_0, hp31_0]; simp [r0_1x2, r1_1x2]
      · exact s34.oth a h0 h1
  -- Concrete `DataRace` at adjacent indices `k = s16.cfg.history.length` (`r1` readPeersSeg) and `k + 1` (`r0` writePayloadSeg)!
  obtain ⟨tail, htail⟩ := hhist_fin
  set k := s16.cfg.history.length
  have hk0 : s34.cfg.history[k]? = some (Occurrence.segment (ctaAgent r1_1x2)
      ((readPeersSeg geom1x2 r1_1x2 0).reads s16.cfg.mem) ((readPeersSeg geom1x2 r1_1x2 0).writes s16.cfg.mem)) := by
    rw [htail, List.append_assoc, List.getElem?_append_right (Nat.le_refl k)]
    simp [k]
  have hk1 : s34.cfg.history[k + 1]? = some (Occurrence.segment (ctaAgent r0_1x2)
      ((writePayloadSeg geom1x2 r0_1x2 0).reads s17.cfg.mem) ((writePayloadSeg geom1x2 r0_1x2 0).writes s17.cfg.mem)) := by
    rw [htail, List.append_assoc, List.getElem?_append_right (Nat.le_succ k)]
    have : k + 1 - k = 1 := by omega
    simp [k, this]
  have hrace : DataRace L s34.cfg.history := by
    refine ⟨k, k + 1, _, _, payloadCell r0_1x2, .load, .store, .plain, .plain, by omega, hk0, hk1, ?_, ?_,
      Or.inr rfl, fun h => h, not_hb_adj_segment hk0 hk1 (by simp [Occurrence.program?, hne10_1x2])⟩
    · simp only [Occurrence.access, readPeersSeg, plainWriteSeg]
      exact ⟨lp0_1x2, Or.inl (by decide)⟩
    · simp only [Occurrence.access, writePayloadSeg, plainWriteSeg, payloadCell]
      exact ⟨rfl, rfl, rfl⟩
  -- Stale cross-rank readback `999 ≠ 103`!
  have hobs_stale : s34.cfg.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) = .of .nat 999 := by
    rw [hm34, hm33, hm32, hm31, hm30, hm29, hm28, hm27,
        plainWriteState_cell r0_1x2 plainRegion_obs, if_neg (by simp [D3Geom.obsCell, r0_1x2, r1_1x2]),
        hm26, w.read_other _ _ _ _ (by decide), hm25, hm24, w.read_other _ _ _ _ (by decide),
        hm23, hm22, w.read_other _ _ _ _ (by decide), hm21, hm20, w.read_other _ _ _ _ (by decide)]; exact hmem19_obs
  have hobs_ne : (.of .nat 999 : MemCell) ≠ .of .nat (geom1x2.payloadVal r0_1x2 0) := by
    intro h; simp [MemCell.of, geom1x2, D3Geom.payloadVal, D3Geom.W, r0_1x2] at h
  -- Dirty final flag `flagCell r1 lp0 = 1 ≠ 0`!
  have hflag_dirty : s34.cfg.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 1 := by
    rw [hm34, hm33, hm32, hm31, hm30, hm29, hm28, hm27,
        plainWriteState_cell r0_1x2 plainRegion_obs, if_neg (by simp [D3Geom.flagCell]),
        hm26, w.read_other _ _ _ _ (by decide), hm25, hm24, w.read_other _ _ _ _ (by decide),
        hm23, hm22, w.read_same]
  have hnot_fz : ¬ FlagsZero geom1x2 s34.cfg.mem := by
    intro hfz
    have h0 := hfz r1_1x2 lp0_1x2
    rw [hflag_dirty] at h0
    simp [MemCell.of, MemCell.readAs] at h0
  refine ⟨⟨s34.sched, s34.cfg, s34.run, hcomp, hrace, hobs_stale, hobs_stale ▸ hobs_ne, hflag_dirty, hnot_fz⟩,
    fun hdrf => hdrf _ _ s34.run hrace⟩

/-! ### Negative Control 2: Omit L142 Opening PE Barrier (`negNoOpenBarLaunch`) -/

/-- Mutated D3 program omitting ONLY the L142 opening PE barrier between L139 `zeroFlagsSeg` and
L272 K11 CAS (`pc = 0` runs `zeroFlagsSeg` and enters K11 `sendCas` directly; closing barrier L310
remains intact). -/
noncomputable def negNoOpenBarProgram (r : Fin geom1x2.W) : AgentProgram Nat where
  segment pc :=
    match pc with
    | 0 => zeroFlagsSeg geom1x2 r
    | 1 => writePayloadSeg geom1x2 r 0
    | 4 => readPeersSeg geom1x2 r 0
    | _ => idleSeg (ctaAgent r)
  next pc _ :=
    match pc with
    | 0 => .emitGroup (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 1)
    | 1 => .emitGroup (sendCasHead geom1x2 r lp1_1x2) (sendCasTail geom1x2 r lp1_1x2) (fun _ => 2)
    | 2 => .emitGroup (recvCasHead geom1x2 r lp0_1x2) (recvCasTail geom1x2 r lp0_1x2) (fun _ => 3)
    | 3 => .emitGroup (recvCasHead geom1x2 r lp1_1x2) (recvCasTail geom1x2 r lp1_1x2) (fun _ => 4)
    | 4 => .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 5)
    | 5 => .emitGroup ⟨ctaAgent r, peWaitEv 2, .noValue⟩ [] (fun _ => 6)
    | _ => .finish

/-- Negative-control launch 2: identical to `d3ReuseLaunch geom1x2 1 w` except L142 opening PE barrier is omitted. -/
noncomputable def negNoOpenBarLaunch (w : CellWrites) : Launch Nat :=
  { d3ReuseLaunch geom1x2 1 w with
    program := fun a =>
      match a with
      | .cta ⟨rv, [0]⟩ => if h : rv < geom1x2.W then negNoOpenBarProgram ⟨rv, h⟩ else dummyProgram a
      | _ => dummyProgram a }

/-- **Negative Control 2 (`negNoOpenBar_defects`):** omitting L142 PE barrier between L139 zeroing
and L272 K11 on `geom1x2` from a CLEAN zeroed `signal_pad` (`cleanInit1x2 w`) reaches a 5-step
prefix `mid` exhibiting BOTH:
1. a concrete `DataRace` (`¬ DRF`) on `flagCell r1 lp0` (`r0`'s K11 atomic CAS vs `r1`'s L139 plain store), AND
2. **permanent lost-signal deadlock (`¬ CanCompleteFromEveryPrefix`):** `r1`'s L139 zero clobbers
   `r0`'s already-posted signal (`1 → 0`), and no finite continuation from `mid` can EVER reach `Complete`! -/
theorem negNoOpenBar_defects (w : CellWrites) :
    (∃ sched mid,
      Run (negNoOpenBarLaunch w) ((negNoOpenBarLaunch w).initial (cleanInit1x2 w)) sched mid ∧
      DataRace (negNoOpenBarLaunch w) mid.history ∧
      ¬ ∃ rest final, Run (negNoOpenBarLaunch w) mid rest final ∧ Complete final) ∧
    ¬ DRF (negNoOpenBarLaunch w) (cleanInit1x2 w) ∧
    ¬ CanCompleteFromEveryPrefix (negNoOpenBarLaunch w) (cleanInit1x2 w) := by
  set L := negNoOpenBarLaunch w
  set σ₀ := cleanInit1x2 w
  have hne01 : ctaAgent r0_1x2 ≠ ctaAgent r1_1x2 := by intro h; have := ctaAgent_inj h; cases this
  have hne10 : ctaAgent r1_1x2 ≠ ctaAgent r0_1x2 := hne01.symm
  have hacc_flag : ∀ (r d : Fin geom1x2.W) (lp : Fin geom1x2.localWorldSize),
      AccessibleAt L.symm (ctaAgent r) (geom1x2.flagCell d lp) := fun _ _ _ =>
    ⟨trivial, Or.inr (by simp [L, negNoOpenBarLaunch, d3ReuseLaunch, d3Symm, D3Geom.flagCell])⟩
  have hσ_f10 : σ₀.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 := by
    simp only [σ₀, cleanInit1x2]; rw [w.read_other _ _ _ _ (by decide), w.read_same]
  let c0 := L.initial σ₀
  have h0_r0 : c0.pc (ctaAgent r0_1x2) = some (.ready 0) := by
    simp [c0, Launch.initial, L, negNoOpenBarLaunch, d3ReuseLaunch, ctaAgent, r0_1x2, geom1x2, D3Geom.W]
  have h0_r1 : c0.pc (ctaAgent r1_1x2) = some (.ready 0) := by
    simp [c0, Launch.initial, L, negNoOpenBarLaunch, d3ReuseLaunch, ctaAgent, r1_1x2, geom1x2, D3Geom.W]
  -- s1: r0 runs pc=0 (`zeroFlagsSeg r0`)
  have hseg1 : zeroFlagsSeg geom1x2 r0_1x2 = (L.program (ctaAgent r0_1x2)).segment 0 := by
    simp [L, negNoOpenBarLaunch, negNoOpenBarProgram, ctaAgent, r0_1x2, geom1x2, D3Geom.W]
  have s1 :=
    step.segment (l := L) (s := c0) h0_r0 hseg1 rfl
      (fun p hp => by
        refine ⟨?_, not_inFlight_of_no_init (fun _ h => by simp [c0, Launch.initial, Machine.trace] at h) p⟩
        rcases hp with hp | hp
        · exact False.elim hp
        · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
  -- s2: r0 fires `sendCas lp0` (`flagCell r0 lp0 : 0 → 1`)
  have hmem1_f00 : (stepTarget s1).mem.cell (geom1x2.flagCell r0_1x2 lp0_1x2) = .of .nat 0 := by
    rw [plainWriteState_cell r0_1x2 plainRegion_signal_pad, if_pos ⟨rfl, rfl, by decide⟩]
  have hmem1_f10 : (stepTarget s1).mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 := by
    rw [plainWriteState_cell r0_1x2 plainRegion_signal_pad, if_neg (by simp [D3Geom.flagCell, r0_1x2, r1_1x2])]; exact hσ_f10
  have hpeer00 : geom1x2.flagCell (geom1x2.peerOf r0_1x2 lp0_1x2) (geom1x2.localRankOf r0_1x2) =
      geom1x2.flagCell r0_1x2 lp0_1x2 := by decide
  have hpeer01 : geom1x2.flagCell (geom1x2.peerOf r0_1x2 lp1_1x2) (geom1x2.localRankOf r0_1x2) =
      geom1x2.flagCell r1_1x2 lp0_1x2 := by decide
  have hpc1 : (stepTarget s1).pc (ctaAgent r0_1x2) =
      some (.waiting (sendCasHead geom1x2 r0_1x2 lp0_1x2) (sendCasTail geom1x2 r0_1x2 lp0_1x2) (fun _ => 1)) := by
    simp [Function.update_self, L, negNoOpenBarLaunch, negNoOpenBarProgram, ctaAgent, r0_1x2, geom1x2, D3Geom.W, Next.cursor]
  have s2 :=
    step.fire (l := L) (s := stepTarget s1) hpc1
      (fun x hx => by simp [sendCasHead, sendCasTail] at hx; rcases hx with rfl | rfl <;> exact ctaAgent_within_self r0_1x2)
      (.cons (fun _ _ _ hm => by simp [sendCasHead, Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _ _)
        (fun _ p _ _ => not_inFlight_of_no_init (fun _ h => by simp [c0, Launch.initial, Machine.trace, Occurrence.event?] at h) p)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> cases ho)
        (.wait _ _ _ _ _ 0 (by rw [Machine.count?, hpeer00, hmem1_f00]; rfl) rfl)
        (.cons (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _ _)
          (fun _ p _ _ => not_inFlight_of_no_init (fun ae h t hev => by
            simp [c0, Launch.initial, Machine.trace, Occurrence.event?, sendCasHead] at h; subst h; cases hev) p)
          (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> cases ho)
          (.bump _ _ 0 (fun h => by cases h)) (.nil _)))
  -- s3: r0 runs pc=1 (`writePayloadSeg r0`)
  have hseg3 : writePayloadSeg geom1x2 r0_1x2 0 = (L.program (ctaAgent r0_1x2)).segment 1 := by
    simp [L, negNoOpenBarLaunch, negNoOpenBarProgram, ctaAgent, r0_1x2, geom1x2, D3Geom.W]
  have s3 :=
    step.segment (l := L) (s := stepTarget s2) (by simp [Function.update_self]) hseg3 rfl
      (fun p hp => by
        refine ⟨?_, not_inFlight_of_no_init (fun ae h t hev => by
          simp [c0, Launch.initial, Machine.trace, Occurrence.event?, sendCasHead] at h
          rcases h with rfl | rfl <;> cases hev) p⟩
        rcases hp with hp | hp
        · exact False.elim hp
        · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
  -- s4: r0 fires `sendCas lp1` (`flagCell r1 lp0 : 0 → 1`) — at history index 5!
  have hmem3_f10 : (stepTarget s3).mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 := by
    rw [plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]
    change (bumpMem w (stepTarget s1).mem ⟨.word (geom1x2.flagCell (geom1x2.peerOf r0_1x2 lp0_1x2) (geom1x2.localRankOf r0_1x2)), .set, 1, .atomic .sys .release⟩ 0).cell _ = _
    simp only [bumpMem]
    rw [w.read_other _ _ _ _ (by rw [hpeer00]; decide)]; exact hmem1_f10
  have hpc3 : (stepTarget s3).pc (ctaAgent r0_1x2) =
      some (.waiting (sendCasHead geom1x2 r0_1x2 lp1_1x2) (sendCasTail geom1x2 r0_1x2 lp1_1x2) (fun _ => 2)) := by
    simp [Function.update_self, L, negNoOpenBarLaunch, negNoOpenBarProgram, ctaAgent, r0_1x2, geom1x2, D3Geom.W, Next.cursor]
  have s4 :=
    step.fire (l := L) (s := stepTarget s3) hpc3
      (fun x hx => by simp [sendCasHead, sendCasTail] at hx; rcases hx with rfl | rfl <;> exact ctaAgent_within_self r0_1x2)
      (.cons (fun _ _ _ hm => by simp [sendCasHead, Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _ _)
        (fun _ p _ _ => not_inFlight_of_no_init (fun ae h t hev => by
          simp [c0, Launch.initial, Machine.trace, Occurrence.event?, sendCasHead] at h
          rcases h with rfl | rfl <;> cases hev) p)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> cases ho)
        (.wait _ _ _ _ _ 0 (by rw [Machine.count?, hpeer01, hmem3_f10]; rfl) rfl)
        (.cons (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag _ _ _)
          (fun _ p _ _ => not_inFlight_of_no_init (fun ae h t hev => by
            simp [c0, Launch.initial, Machine.trace, Occurrence.event?, sendCasHead] at h
            rcases h with rfl | rfl | rfl <;> cases hev) p)
          (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> cases ho)
          (.bump _ _ 0 (fun h => by cases h)) (.nil _)))
  -- s5 (**IMMEDIATELY ADJACENT!**): r1 runs pc=0 (`zeroFlagsSeg r1`, PLAIN-STORES `0` over `flagCell r1 lp0`, CLOBBERING `1 → 0`!) — at history index 6!
  have hseg5 : zeroFlagsSeg geom1x2 r1_1x2 = (L.program (ctaAgent r1_1x2)).segment 0 := by
    simp [L, negNoOpenBarLaunch, negNoOpenBarProgram, ctaAgent, r1_1x2, geom1x2, D3Geom.W]
  have s5 :=
    step.segment (l := L) (s := stepTarget s4) (by simp [hne10, h0_r1]) hseg5 rfl
      (fun p hp => by
        refine ⟨?_, not_inFlight_of_no_init (fun ae h t hev => by
          simp [c0, Launch.initial, Machine.trace, Occurrence.event?, sendCasHead] at h
          rcases h with rfl | rfl | rfl | rfl <;> cases hev) p⟩
        rcases hp with hp | hp
        · exact False.elim hp
        · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
  have hrun_mid : Run L c0 _ (stepTarget s5) := .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.nil _)))))
  -- Defect 2a: concrete `DataRace` at adjacent indices 5 (`r0` sendCas lp1 bump) and 6 (`r1` zeroFlagsSeg)!
  have h5 : (stepTarget s5).history[5]? = some (.issued (ctaAgent r0_1x2)
      ⟨ctaAgent r0_1x2, .bump ⟨.word (geom1x2.flagCell (geom1x2.peerOf r0_1x2 lp1_1x2) (geom1x2.localRankOf r0_1x2)), .set, 1, .atomic .sys .release⟩, .noValue⟩) := by
    simp [c0, Launch.initial]
  have h6 : (stepTarget s5).history[6]? = some (.segment (ctaAgent r1_1x2)
      ((zeroFlagsSeg geom1x2 r1_1x2).reads (stepTarget s4).mem)
      ((zeroFlagsSeg geom1x2 r1_1x2).writes (stepTarget s4).mem)) := by
    simp [c0, Launch.initial]
  have hrace : DataRace L (stepTarget s5).history := by
    refine ⟨5, 6, _, _, geom1x2.flagCell r1_1x2 lp0_1x2, .store, .store, .atomic .sys .release, .plain, by omega,
      h5, h6, ?_, ?_, Or.inl rfl, fun h => h,
      not_hb_adj_segment h5 h6 (by simp [Occurrence.program?, hne01])⟩
    · simp [Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind, hpeer01]
    · simp only [Occurrence.access, zeroFlagsSeg, plainWriteSeg, D3Geom.flagCell]
      exact ⟨rfl, rfl, by decide⟩
  -- Defect 2b: **PERMANENT LOST-SIGNAL DEADLOCK** (`¬ ∃ rest final, Run L mid rest final ∧ Complete final`)!
  -- Deadlock invariant preserved by every step from `mid`:
  -- `flagCell r1 lp0 = 0`, `r0` is past `pc = 1` (so never emits `sendCas lp1` again), and `r1` is at `pc ∈ {0,1,2}` (cannot pass `recvCas lp0`!).
  let DeadInv (s : Config Nat) : Prop :=
    s.pending = [] ∧
    s.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 ∧
    (∀ pc, s.pc (ctaAgent r0_1x2) = some (.ready pc) → 2 ≤ pc) ∧
    (∀ hd tl kCont, s.pc (ctaAgent r0_1x2) = some (.waiting hd tl kCont) →
      ∃ pc ≥ 2, ((negNoOpenBarProgram r0_1x2).next pc s.mem).cursor = some (.waiting hd tl kCont)) ∧
    (s.pc (ctaAgent r1_1x2) = some (.ready 1) ∨
     s.pc (ctaAgent r1_1x2) = some (.ready 2) ∨
     s.pc (ctaAgent r1_1x2) = some (.waiting (sendCasHead geom1x2 r1_1x2 lp0_1x2) (sendCasTail geom1x2 r1_1x2 lp0_1x2) (fun _ => 1)) ∨
     s.pc (ctaAgent r1_1x2) = some (.waiting (sendCasHead geom1x2 r1_1x2 lp1_1x2) (sendCasTail geom1x2 r1_1x2 lp1_1x2) (fun _ => 2)) ∨
     s.pc (ctaAgent r1_1x2) = some (.waiting (recvCasHead geom1x2 r1_1x2 lp0_1x2) (recvCasTail geom1x2 r1_1x2 lp0_1x2) (fun _ => 3))) ∧
    (∀ a, a ≠ ctaAgent r0_1x2 → a ≠ ctaAgent r1_1x2 → s.pc a = none)
  have hdead_init : DeadInv (stepTarget s5) := by
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · rw [plainWriteState_cell r1_1x2 plainRegion_signal_pad, if_pos ⟨rfl, rfl, by decide⟩]
    · intro pc hpc; simp [hne01, Function.update_self] at hpc; omega
    · intro hd tl kCont hpc; simp [hne01, Function.update_self] at hpc
    · right; right; left
      simp [Function.update_self, L, negNoOpenBarLaunch, negNoOpenBarProgram, ctaAgent, r1_1x2, geom1x2, D3Geom.W, Next.cursor]
    · intro a ha0 ha1
      simp [ha0, ha1, c0, Launch.initial, L, negNoOpenBarLaunch, d3ReuseLaunch]
      cases a with
      | cta c =>
        cases c with
        | mk rv pid =>
          cases pid with
          | nil => rfl
          | cons p0 ps =>
            cases p0 with
            | zero =>
              cases ps with
              | nil =>
                have hge : ¬ rv < geom1x2.W := by
                  intro hlt
                  match rv with
                  | 0 => exact ha0 rfl
                  | 1 => exact ha1 rfl
                  | n + 2 => exact Nat.not_lt.mpr (Nat.le_add_left 2 n) hlt
                simp [hge]
              | cons _ _ => rfl
            | succ _ => rfl
      | _ => rfl
  have hdead_step : ∀ {s s' : Config Nat} {ch : Choice}, DeadInv s → step L s ch s' → DeadInv s' := by
    intro s s' ch hdi hmv
    obtain ⟨hpend, hf0, hr0r, hr0w, hr1, hoth⟩ := hdi
    cases hmv with
    | deliver hpo _ _ _ _ _ _ => rw [hpend] at hpo; simp at hpo
    | @segment a pc seg mem hpc hseg _ _ hrun =>
      by_cases ha0 : a = ctaAgent r0_1x2
      · subst ha0
        have hpc2 : 2 ≤ pc := hr0r pc hpc
        have hprog : L.program (ctaAgent r0_1x2) = negNoOpenBarProgram r0_1x2 := by
          simp [L, negNoOpenBarLaunch, ctaAgent, r0_1x2, geom1x2, D3Geom.W]
        rw [hprog] at hseg
        have hmem_f10 : mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 := by
          rw [hseg] at hrun
          match pc with
          | 0 | 1 => omega
          | 4 =>
            simp only [negNoOpenBarProgram, readPeersSeg, plainWriteSeg, Option.some.injEq] at hrun; subst hrun
            rw [plainWriteState_cell r0_1x2 plainRegion_obs, if_neg (by simp [D3Geom.flagCell]), hf0]
          | 2 | 3 | 5 | 6 | _ + 7 =>
            simp only [negNoOpenBarProgram, idleSeg, Option.some.injEq] at hrun; subst hrun; exact hf0
        refine ⟨hpend, hmem_f10, ?_, ?_, ?_, fun b hb0 hb1 => by simp [hb0, hoth b hb0 hb1]⟩
        · intro pc' hpc'; simp only [Function.update_self, hprog] at hpc'
          match pc with
          | 0 | 1 => omega
          | 2 | 3 | 4 | 5 | 6 | _ + 7 => simp [negNoOpenBarProgram, Next.cursor] at hpc'
        · intro hd tl kCont hpc'; simp only [Function.update_self, hprog] at hpc'
          exact ⟨pc, hpc2, by simpa [negNoOpenBarProgram] using hpc'⟩
        · simpa [hne10] using hr1
      · by_cases ha1 : a = ctaAgent r1_1x2
        · subst ha1
          have hpc12 : pc = 1 ∨ pc = 2 := by
            rcases hr1 with h | h | h | h | h <;> rw [h] at hpc <;> simp at hpc
            · exact Or.inl hpc.symm
            · exact Or.inr hpc.symm
          have hprog : L.program (ctaAgent r1_1x2) = negNoOpenBarProgram r1_1x2 := by
            simp [L, negNoOpenBarLaunch, ctaAgent, r1_1x2, geom1x2, D3Geom.W]
          rw [hprog] at hseg
          rcases hpc12 with rfl | rfl
          · simp only [negNoOpenBarProgram, writePayloadSeg, plainWriteSeg] at hseg
            rw [hseg] at hrun; simp only [Option.some.injEq] at hrun; subst hrun
            refine ⟨hpend, by rw [plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]), hf0],
              fun p hp => hr0r p (by simpa [hne01] using hp),
              fun hd tl kC hp => hr0w hd tl kC (by simpa [hne01] using hp),
              Or.inr (Or.inr (Or.inr (Or.inl (by simp [Function.update_self, hprog, negNoOpenBarProgram, Next.cursor])))),
              fun b hb0 hb1 => by simp [hb1, hoth b hb0 hb1]⟩
          · simp only [negNoOpenBarProgram] at hseg; rw [hseg] at hrun
            simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
            refine ⟨hpend, hf0, fun p hp => hr0r p (by simpa [hne01] using hp),
              fun hd tl kC hp => hr0w hd tl kC (by simpa [hne01] using hp),
              by simp [Function.update_self, hprog, negNoOpenBarProgram, Next.cursor],
              fun b hb0 hb1 => by simp [hb1, hoth b hb0 hb1]⟩
        · rw [hoth a ha0 ha1] at hpc; cases hpc
    | @fire a hd tl kCont final vals hpc _ hfg =>
      by_cases ha0 : a = ctaAgent r0_1x2
      · subst ha0
        obtain ⟨pc0, hpc0_ge, hnx⟩ := hr0w hd tl kCont hpc
        match pc0 with
        | 0 | 1 => omega
        | 2 =>
          simp only [negNoOpenBarProgram, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hnx
          obtain ⟨rfl, rfl, rfl⟩ := hnx
          cases hfg with | cons _ _ _ hf1 hr1' => cases hr1' with | cons _ _ _ hf2 hr2' =>
          cases hr2'; cases hf1; cases hf2
          refine ⟨hpend, ?_,
            fun p hp => by simp [Function.update_self] at hp; omega,
            fun _ _ _ hp => by simp [Function.update_self] at hp,
            by simpa [hne10] using hr1, fun b hb0 hb1 => by simp [hb0, hoth b hb0 hb1]⟩
          simp only [bumpMem, L, negNoOpenBarLaunch, d3ReuseLaunch]
          rw [w.read_other _ _ _ _ (by decide)]; exact hf0
        | 3 =>
          simp only [negNoOpenBarProgram, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hnx
          obtain ⟨rfl, rfl, rfl⟩ := hnx
          cases hfg with | cons _ _ _ hf1 hr1' => cases hr1' with | cons _ _ _ hf2 hr2' =>
          cases hr2'; cases hf1; cases hf2
          refine ⟨hpend, ?_,
            fun p hp => by simp [Function.update_self] at hp; omega,
            fun _ _ _ hp => by simp [Function.update_self] at hp,
            by simpa [hne10] using hr1, fun b hb0 hb1 => by simp [hb0, hoth b hb0 hb1]⟩
          simp only [bumpMem, L, negNoOpenBarLaunch, d3ReuseLaunch]
          rw [w.read_other _ _ _ _ (by decide)]; exact hf0
        | 4 =>
          simp only [negNoOpenBarProgram, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hnx
          obtain ⟨rfl, rfl, rfl⟩ := hnx
          cases hfg with
          | cons _ _ _ hf1 hr1' =>
            cases hr1'; cases hf1
            refine ⟨hpend, by simp only [bumpMem, peBarCounter]; exact hf0,
              fun p hp => by simp [Function.update_self] at hp; omega,
              fun _ _ _ hp => by simp [Function.update_self] at hp,
              by simpa [hne10] using hr1, fun b hb0 hb1 => by simp [hb0, hoth b hb0 hb1]⟩
        | 5 =>
          simp only [negNoOpenBarProgram, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hnx
          obtain ⟨rfl, rfl, rfl⟩ := hnx
          cases hfg with
          | cons _ _ _ hf1 hr1' =>
            cases hr1'; cases hf1
            refine ⟨hpend, hf0, fun p hp => by simp [Function.update_self] at hp; omega,
              fun _ _ _ hp => by simp [Function.update_self] at hp,
              by simpa [hne10] using hr1, fun b hb0 hb1 => by simp [hb0, hoth b hb0 hb1]⟩
        | 6 | _ + 7 =>
          simp [negNoOpenBarProgram, Next.cursor] at hnx
      · by_cases ha1 : a = ctaAgent r1_1x2
        · subst ha1
          rcases hr1 with h | h | h | h | h <;> rw [h] at hpc <;> simp at hpc
          · obtain ⟨rfl, rfl, rfl⟩ := hpc
            cases hfg with | cons _ _ _ hf1 hr1' => cases hr1' with | cons _ _ _ hf2 hr2' =>
            cases hr2'; cases hf1; cases hf2
            have hcell_ne : geom1x2.flagCell r1_1x2 lp0_1x2 ≠
                geom1x2.flagCell (geom1x2.peerOf r1_1x2 lp0_1x2) (geom1x2.localRankOf r1_1x2) := by decide
            refine ⟨hpend, ?_,
              fun p hp => hr0r p (by simpa [hne01] using hp),
              fun hd' tl' kC' hp => hr0w hd' tl' kC' (by simpa [hne01] using hp),
              Or.inl (by simp [Function.update_self]),
              fun b hb0 hb1 => by simp [hb1, hoth b hb0 hb1]⟩
            simp only [bumpMem, L, negNoOpenBarLaunch, d3ReuseLaunch]
            rw [w.read_other _ _ _ _ hcell_ne]; exact hf0
          · obtain ⟨rfl, rfl, rfl⟩ := hpc
            cases hfg with | cons _ _ _ hf1 hr1' => cases hr1' with | cons _ _ _ hf2 hr2' =>
            cases hr2'; cases hf1; cases hf2
            have hcell_ne : geom1x2.flagCell r1_1x2 lp0_1x2 ≠
                geom1x2.flagCell (geom1x2.peerOf r1_1x2 lp1_1x2) (geom1x2.localRankOf r1_1x2) := by decide
            refine ⟨hpend, ?_,
              fun p hp => hr0r p (by simpa [hne01] using hp),
              fun hd' tl' kC' hp => hr0w hd' tl' kC' (by simpa [hne01] using hp),
              Or.inr (Or.inl (by simp [Function.update_self])),
              fun b hb0 hb1 => by simp [hb1, hoth b hb0 hb1]⟩
            simp only [bumpMem, L, negNoOpenBarLaunch, d3ReuseLaunch]
            rw [w.read_other _ _ _ _ hcell_ne]; exact hf0
          · -- Blocked permanently at `recvCas lp0`: `flagCell r1 lp0 = 0 ≠ 1`!
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            cases hfg with | cons _ _ _ hf1 _ =>
            cases hf1 with | wait _ _ _ _ _ old hread hen =>
            rw [Machine.count?, hf0] at hread
            simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq, Option.some.injEq] at hread
            subst hread; cases hen
        · rw [hoth a ha0 ha1] at hpc; cases hpc
  have hno_comp : ¬ ∃ rest final, Run L (stepTarget s5) rest final ∧ Complete final := by
    rintro ⟨rest, final, hrest, hcomp⟩
    have hgo : ∀ {s t : Config Nat} {cs : Schedule}, DeadInv s → Run L s cs t → DeadInv t := by
      intro s t cs hs hr
      induction hr with
      | nil _ => exact hs
      | cons mv _ ih => exact ih (hdead_step hs mv)
    have hfin := hgo hdead_init hrest
    have hr1_none := hcomp.1 (ctaAgent r1_1x2)
    rcases hfin.2.2.2.2.1 with h | h | h | h | h <;> rw [h] at hr1_none <;> cases hr1_none
  exact ⟨⟨_, _, hrun_mid, hrace, hno_comp⟩,
    fun hdrf => hdrf _ _ hrun_mid hrace,
    fun hcan => hno_comp (hcan _ _ hrun_mid)⟩

/-! ### Negative Control 3: Omit L310 Closing PE Barrier Between Consecutive Launches (`negNoCloseBarLaunch`) -/

/-- Mutated 2-launch D3 program keeping BOTH L139 `zeroFlagsSeg` AND L142 opening PE barrier in
BOTH launches, but omitting the L310 closing PE barrier between launch 0 and launch 1 (replacing it
with a CTA-only fence `.fence (.cta .acqRel)` that gives zero cross-PE ordering). -/
noncomputable def negNoCloseBarProgram (r : Fin geom1x2.W) : AgentProgram Nat where
  segment pc :=
    match pc with
    | 0 => zeroFlagsSeg geom1x2 r       -- Launch 0 L139 zero
    | 2 => writePayloadSeg geom1x2 r 0  -- Launch 0 payload write
    | 6 => readPeersSeg geom1x2 r 0     -- Launch 0 post-K11 read (`payload` + `padSignalCell`)
    | 7 => zeroFlagsSeg geom1x2 r       -- Launch 1 L139 zero (immediately after Launch 0 without L310!)
    | _ => idleSeg (ctaAgent r)
  next pc _ :=
    match pc with
    | 0 => .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 1)           -- Launch 0 L142 arrive
    | 1 => .emitGroup ⟨ctaAgent r, peWaitEv 2, .noValue⟩ [] (fun _ => 2)           -- Launch 0 L142 wait
    | 2 => .emitGroup (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)
    | 3 => .emitGroup (sendCasHead geom1x2 r lp1_1x2) (sendCasTail geom1x2 r lp1_1x2) (fun _ => 4)
    | 4 => .emitGroup (recvCasHead geom1x2 r lp0_1x2) (recvCasTail geom1x2 r lp0_1x2) (fun _ => 5)
    | 5 => .emitGroup (recvCasHead geom1x2 r lp1_1x2) (recvCasTail geom1x2 r lp1_1x2) (fun _ => 6)
    | 6 => .emitGroup ⟨ctaAgent r, .fence (.atomic .cta .acqRel), .noValue⟩ [] (fun _ => 7) -- NO L310 PE barrier!
    | 7 => .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 8)           -- Launch 1 L142 arrive
    | 8 => .emitGroup ⟨ctaAgent r, peWaitEv 4, .noValue⟩ [] (fun _ => 9)           -- Launch 1 L142 wait
    | _ => .finish

/-- Negative-control launch 3: 2-launch `geom1x2` model keeping L139 and L142 in both launches,
omitting ONLY L310 closing PE barrier between launch 0 and launch 1. -/
noncomputable def negNoCloseBarLaunch (w : CellWrites) : Launch Nat :=
  { d3ReuseLaunch geom1x2 2 w with
    program := fun a =>
      match a with
      | .cta ⟨rv, [0]⟩ => if h : rv < geom1x2.W then negNoCloseBarProgram ⟨rv, h⟩ else dummyProgram a
      | _ => dummyProgram a }

/-- **Negative Control 3 (`negNoCloseBar_defects`):** omitting L310 closing PE barrier between
launch 0 and launch 1 (even while keeping BOTH L139 zeroing AND L142 opening PE barrier in BOTH
launches!) admits a reachable prefix with a concrete `DataRace` (`¬ DRF`) on `padSignalCell r1`
(`signal_pad + 1`, read by `r0` in launch 0's `readPeersSeg` and plain-zeroed by `r1` in launch 1's
opening L139 `zeroFlagsSeg`)! -/
theorem negNoCloseBar_defects (w : CellWrites) :
    (∃ sched mid,
      Run (negNoCloseBarLaunch w) ((negNoCloseBarLaunch w).initial (cleanInit1x2 w)) sched mid ∧
      DataRace (negNoCloseBarLaunch w) mid.history) ∧
    ¬ DRF (negNoCloseBarLaunch w) (cleanInit1x2 w) := by
  set L := negNoCloseBarLaunch w
  set σ₀ := cleanInit1x2 w
  have hacc_flag : ∀ (r d : Fin geom1x2.W) (lp : Fin geom1x2.localWorldSize),
      AccessibleAt L.symm (ctaAgent r) (geom1x2.flagCell d lp) := fun _ _ _ =>
    ⟨trivial, Or.inr (by simp [L, negNoCloseBarLaunch, d3ReuseLaunch, d3Symm, D3Geom.flagCell])⟩
  have hacc_pe : ∀ (r : Fin geom1x2.W) (ev : Event),
      ev = peArriveEv ∨ (∃ n, ev = peWaitEv n) ∨ ev = .fence (.atomic .cta .acqRel) →
      ev.AccessibleBy L.symm (ctaAgent r) := fun r ev hev _ _ _ hm => by
    rcases hev with rfl | ⟨n, rfl⟩ | rfl <;>
      simp [peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hm
  -- Snapshot step builders (O(1) each!)
  have doZero : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (pc pcNext : Nat),
      (pc = 0 ∧ pcNext = 1 ∨ pc = 7 ∧ pcNext = 8) →
      s.cfg.pc (ctaAgent r) = some (.ready pc) →
      ∃ s' : NegSnap L σ₀,
        s'.cfg.mem = plainWriteState r "signal_pad" (fun off => decide (off < geom1x2.padZeroLen)) (fun _ _ => .of .nat 0) s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pcNext)) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pcNext)) else s.pc1) ∧
        s'.barCount = s.barCount ∧
        s'.cfg.history = s.cfg.history ++ [Occurrence.segment (ctaAgent r)
          ((zeroFlagsSeg geom1x2 r).reads s.cfg.mem) ((zeroFlagsSeg geom1x2 r).writes s.cfg.mem)] := by
    intro s r pc pcNext hpcn hpc
    have hprog : L.program (ctaAgent r) = negNoCloseBarProgram r := by
      simp [L, negNoCloseBarLaunch, ctaAgent, r.isLt]
    rcases hpcn with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · have hseg' : zeroFlagsSeg geom1x2 r = (L.program (ctaAgent r)).segment 0 := by rw [hprog]; rfl
      have hnx' : ((L.program (ctaAgent r)).next 0 s.cfg.mem).cursor =
          some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 1)) := by rw [hprog]; rfl
      have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl (fun p hp => by
        refine ⟨?_, not_inFlight_of_no_init s.noInit p⟩
        rcases hp with hp | hp
        · exact False.elim hp
        · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
      have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
        change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
        simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
        exact s.atBar
      exact ⟨s.advance r mv _ (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar', rfl, rfl, rfl, rfl, rfl⟩
    · have hseg' : zeroFlagsSeg geom1x2 r = (L.program (ctaAgent r)).segment 7 := by rw [hprog]; rfl
      have hnx' : ((L.program (ctaAgent r)).next 7 s.cfg.mem).cursor =
          some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 8)) := by rw [hprog]; rfl
      have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl (fun p hp => by
        refine ⟨?_, not_inFlight_of_no_init s.noInit p⟩
        rcases hp with hp | hp
        · exact False.elim hp
        · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
      have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
        change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
        simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
        exact s.atBar
      exact ⟨s.advance r mv _ (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar', rfl, rfl, rfl, rfl, rfl⟩
  have doIdle : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (pc : Nat) (pcNew : Option (Cursor Nat)),
      s.cfg.pc (ctaAgent r) = some (.ready pc) →
      (negNoCloseBarProgram r).segment pc = idleSeg (ctaAgent r) →
      ((negNoCloseBarProgram r).next pc s.cfg.mem).cursor = pcNew →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = s.cfg.mem ∧ s'.pc0 = (if r = r0_1x2 then pcNew else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then pcNew else s.pc1) ∧ s'.barCount = s.barCount := by
    intro s r pc pcNew hpc hseg hnx
    have hprog : L.program (ctaAgent r) = negNoCloseBarProgram r := by
      simp [L, negNoCloseBarLaunch, ctaAgent, r.isLt]
    have hseg' : idleSeg (ctaAgent r) = (L.program (ctaAgent r)).segment pc := by rw [hprog, hseg]
    have hnx' : ((L.program (ctaAgent r)).next pc s.cfg.mem).cursor = pcNew := by rw [hprog]; exact hnx
    have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl
      (fun _ hp => by rcases hp with hp | hp <;> exact False.elim hp) rfl
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
      exact s.atBar
    exact ⟨s.advance r mv pcNew (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar', rfl, rfl, rfl, rfl⟩
  have doWritePayload : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W),
      s.cfg.pc (ctaAgent r) = some (.ready 2) →
      ∃ s' : NegSnap L σ₀,
        s'.cfg.mem = plainWriteState r "payload" (fun off => decide (off = 0))
          (fun _ _ => .of .nat (geom1x2.payloadVal r 0)) s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.waiting (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.waiting (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)) else s.pc1) ∧
        s'.barCount = s.barCount := by
    intro s r hpc
    have hprog : L.program (ctaAgent r) = negNoCloseBarProgram r := by
      simp [L, negNoCloseBarLaunch, ctaAgent, r.isLt]
    have hseg' : writePayloadSeg geom1x2 r 0 = (L.program (ctaAgent r)).segment 2 := by rw [hprog]; rfl
    have hnx' : ((L.program (ctaAgent r)).next 2 s.cfg.mem).cursor =
        some (.waiting (sendCasHead geom1x2 r lp0_1x2) (sendCasTail geom1x2 r lp0_1x2) (fun _ => 3)) := by rw [hprog]; rfl
    have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl (fun p hp => by
      refine ⟨?_, not_inFlight_of_no_init s.noInit p⟩
      rcases hp with hp | hp
      · exact False.elim hp
      · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
      exact s.atBar
    exact ⟨s.advance r mv _ (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar', rfl, rfl, rfl, rfl⟩
  have doReadPeers : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W),
      s.cfg.pc (ctaAgent r) = some (.ready 6) →
      ∃ s' : NegSnap L σ₀,
        s'.cfg.mem = plainWriteState r "obs"
          (fun off => decide (0 * geom1x2.localWorldSize ≤ off ∧ off < (0 + 1) * geom1x2.localWorldSize))
          (fun σ off => if h : off - 0 * geom1x2.localWorldSize < geom1x2.localWorldSize then
            σ.cell (payloadCell (geom1x2.peerOf r ⟨off - 0 * geom1x2.localWorldSize, h⟩))
            else .of .nat 0) s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.waiting ⟨ctaAgent r, .fence (.atomic .cta .acqRel), .noValue⟩ [] (fun _ => 7)) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.waiting ⟨ctaAgent r, .fence (.atomic .cta .acqRel), .noValue⟩ [] (fun _ => 7)) else s.pc1) ∧
        s'.barCount = s.barCount ∧
        s'.cfg.history = s.cfg.history ++ [Occurrence.segment (ctaAgent r)
          ((readPeersSeg geom1x2 r 0).reads s.cfg.mem) ((readPeersSeg geom1x2 r 0).writes s.cfg.mem)] := by
    intro s r hpc
    have hprog : L.program (ctaAgent r) = negNoCloseBarProgram r := by
      simp [L, negNoCloseBarLaunch, ctaAgent, r.isLt]
    have hseg' : readPeersSeg geom1x2 r 0 = (L.program (ctaAgent r)).segment 6 := by rw [hprog]; rfl
    have hnx' : ((L.program (ctaAgent r)).next 6 s.cfg.mem).cursor =
        some (.waiting ⟨ctaAgent r, .fence (.atomic .cta .acqRel), .noValue⟩ [] (fun _ => 7)) := by rw [hprog]; rfl
    have mv := step.segment (l := L) (s := s.cfg) hpc hseg' rfl (fun p hp => by
      refine ⟨?_, not_inFlight_of_no_init s.noInit p⟩
      rcases hp with ⟨_, rfl | rfl⟩ | hp
      · exact ⟨trivial, Or.inr (by simp [L, negNoCloseBarLaunch, d3ReuseLaunch, d3Symm, payloadCell])⟩
      · exact ⟨trivial, Or.inr (by simp [L, negNoCloseBarLaunch, d3ReuseLaunch, d3Symm, D3Geom.padSignalCell])⟩
      · unfold AccessibleAt; rw [hp.1]; exact ⟨trivial, Or.inl rfl⟩) rfl
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) _ = _
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil]
      exact s.atBar
    exact ⟨s.advance r mv _ (by simp [hnx']) s.pend (noInit_seg s.noInit) s.barCount hbar', rfl, rfl, rfl, rfl, rfl⟩
  have doSingle : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (ev : Event) (pcNext bNext : Nat),
      s.cfg.pc (ctaAgent r) = some (.waiting ⟨ctaAgent r, ev, .noValue⟩ [] (fun _ => pcNext)) →
      ((ev = peArriveEv ∧ bNext = s.barCount + 1) ∨
       (∃ n, ev = peWaitEv n ∧ n ≤ s.barCount ∧ bNext = s.barCount) ∨
       (ev = .fence (.atomic .cta .acqRel) ∧ bNext = s.barCount)) →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = s.cfg.mem ∧
        s'.pc0 = (if r = r0_1x2 then some (.ready pcNext) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.ready pcNext) else s.pc1) ∧
        s'.barCount = bNext := by
    intro s r ev pcNext bNext hpc hev
    have hpend := s.pend
    have hfire : Fire L s.cfg.toMachine ⟨ctaAgent r, ev, .noValue⟩ s.cfg.mem [] none := by
      rw [← hpend]
      rcases hev with ⟨rfl, _⟩ | ⟨n, rfl, hle, _⟩ | ⟨rfl, _⟩
      · exact .bump _ _ (Counter.value L.initialCount s.cfg.toMachine.trace peBarCounter) (fun _ => rfl)
      · exact .wait _ _ _ _ _ (Counter.value L.initialCount s.cfg.toMachine.trace peBarCounter) rfl (by rw [s.atBar]; exact hle)
      · exact .fence _ _
    have hacc : ev.AccessibleBy L.symm (ctaAgent r) := by
      rcases hev with ⟨rfl, _⟩ | ⟨n, rfl, _, _⟩ | ⟨rfl, _⟩
      · exact hacc_pe r _ (Or.inl rfl)
      · exact hacc_pe r _ (Or.inr (Or.inl ⟨n, rfl⟩))
      · exact hacc_pe r _ (Or.inr (Or.inr rfl))
    have hnf : ∀ k p m, (k, p, m) ∈ ev.accesses → ¬ InFlight s.cfg.toMachine.trace p := by
      intro k p m hm
      rcases hev with ⟨rfl, _⟩ | ⟨n, rfl, _, _⟩ | ⟨rfl, _⟩ <;>
        simp [peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hm
    have hni' : ∀ ae ∈ (s.cfg.history ++ [Occurrence.issued (ctaAgent r) ⟨ctaAgent r, ev, .noValue⟩]).filterMap Occurrence.event?,
        ∀ t, ae.2 ≠ .initiate t := noInit_iss s.noInit (by
      rcases hev with ⟨rfl, _⟩ | ⟨n, rfl, _, _⟩ | ⟨rfl, _⟩ <;> rintro _ ⟨⟩)
    have mv := step.fire (l := L) (s := s.cfg) hpc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
      (.cons hacc hnf (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho)) hfire (.nil _))
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = bNext := by
      change Counter.value _ ((s.cfg.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) _ = _
      rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
      dsimp only [Occurrence.event?]
      rcases hev with ⟨rfl, rfl⟩ | ⟨n, rfl, _, rfl⟩ | ⟨rfl, rfl⟩
      · rw [counter_value_append_arrive]; exact congrArg (· + 1) s.atBar
      · rw [counter_value_append_nonBump (fun _ hb => by simp [peWaitEv, Event.bump?] at hb)]; exact s.atBar
      · rw [counter_value_append_nonBump (fun _ hb => by simp [Event.bump?] at hb)]; exact s.atBar
    exact ⟨s.advance r mv (some (.ready pcNext)) rfl rfl hni' bNext hbar', rfl, rfl, rfl, rfl⟩
  have doCas : ∀ (s : NegSnap L σ₀) (r : Fin geom1x2.W) (hd : Emission) (tl : List Emission) (pcNext : Nat)
      (d : Fin geom1x2.W) (lp : Fin geom1x2.localWorldSize)
      (expected nextVal : Nat) (oR oW : MemOrder),
      hd = ⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩ →
      tl = [⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩] →
      s.cfg.pc (ctaAgent r) = some (.waiting hd tl (fun _ => pcNext)) →
      s.cfg.mem.cell (geom1x2.flagCell d lp) = .of .nat expected →
      ∃ s' : NegSnap L σ₀, s'.cfg.mem = w.put s.cfg.mem (geom1x2.flagCell d lp) (.of .nat nextVal) ∧
        s'.pc0 = (if r = r0_1x2 then some (.ready pcNext) else s.pc0) ∧
        s'.pc1 = (if r = r1_1x2 then some (.ready pcNext) else s.pc1) ∧
        s'.barCount = s.barCount := by
    intro s r hd tl pcNext d lp expected nextVal oR oW hhd htl hpc hcell
    subst hhd; subst htl
    have hpend := s.pend
    have hread : s.cfg.toMachine.count? L.initialCount (.word (geom1x2.flagCell d lp)) = some expected := by
      rw [Machine.count?, hcell]; rfl
    have hown : ∀ x ∈ ([⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩,
        ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩] : List Emission),
        x.actor.within (ctaAgent r) := by
      intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> exact ctaAgent_within_self r
    have hni1 := noInit_iss s.noInit (a := ctaAgent r)
      (e := ⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩) (by rintro _ ⟨⟩)
    have hni2 := noInit_iss hni1 (a := ctaAgent r)
      (e := ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩) (by rintro _ ⟨⟩)
    have hfg : FireGroup L (ctaAgent r) s.cfg.toMachine
        [⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩,
         ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩]
        { mem := w.put s.cfg.mem (geom1x2.flagCell d lp) (.of .nat nextVal),
          history := (s.cfg.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, .wait (.word (geom1x2.flagCell d lp)) .eq expected (.atomic .sys oR), .noValue⟩]) ++
            [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (geom1x2.flagCell d lp), .set, nextVal, .atomic .sys oW⟩, .noValue⟩],
          pending := [] }
        [some (.of .nat expected), none] :=
      .cons (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag r d lp)
        (fun _ p _ _ => not_inFlight_of_no_init s.noInit p)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho))
        (by rw [← hpend]; exact .wait _ _ _ _ _ expected hread rfl)
        (.cons (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; exact hacc_flag r d lp)
          (fun _ p _ _ => not_inFlight_of_no_init hni1 p)
          (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> cases ho)
          (.bump _ _ 0 (fun h => by cases h)) (.nil _))
    have mv := step.fire (l := L) (s := s.cfg) hpc hown hfg
    have hbar' : Counter.value L.initialCount (stepTarget mv).toMachine.trace peBarCounter = s.barCount := by
      change Counter.value _ (((s.cfg.history ++ [_]) ++ [_]).filterMap Occurrence.event?) _ = _
      rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
      dsimp only [Occurrence.event?]
      rw [counter_value_append_nonBump (fun b hb => by simp [Event.bump?] at hb; subst hb; intro hc; cases hc),
          counter_value_append_nonBump (fun _ hb => by simp [Event.bump?] at hb)]
      exact s.atBar
    exact ⟨s.advance r mv (some (.ready pcNext)) rfl rfl hni2 s.barCount hbar', rfl, rfl, rfl, rfl⟩
  -- Initial snapshot `s0`
  let s0 : NegSnap L σ₀ :=
    { sched := [], cfg := L.initial σ₀, run := .nil _, pc0 := some (.ready 0), pc1 := some (.ready 0)
      at0 := by simp [Launch.initial, L, negNoCloseBarLaunch, d3ReuseLaunch, ctaAgent, r0_1x2, geom1x2, D3Geom.W]
      at1 := by simp [Launch.initial, L, negNoCloseBarLaunch, d3ReuseLaunch, ctaAgent, r1_1x2, geom1x2, D3Geom.W]
      oth := fun a ha0 ha1 => by
        simp [Launch.initial, L, negNoCloseBarLaunch, d3ReuseLaunch]
        cases a with
        | cta c =>
          cases c with
          | mk rv pid =>
            cases pid with
            | nil => rfl
            | cons p0 ps =>
              cases p0 with
              | zero =>
                cases ps with
                | nil =>
                  have hge : ¬ rv < geom1x2.W := by
                    intro hlt
                    match rv with
                    | 0 => exact ha0 rfl
                    | 1 => exact ha1 rfl
                    | n + 2 => exact Nat.not_lt.mpr (Nat.le_add_left 2 n) hlt
                  simp [hge]
                | cons _ _ => rfl
              | succ _ => rfl
        | _ => rfl
      pend := rfl, noInit := by simp [Launch.initial], barCount := 0
      atBar := rfl }
  -- Launch 0 L139 + L142 for both ranks
  obtain ⟨s1, hm1, hp1_0, hp1_1, hb1, -⟩ := doZero s0 r0_1x2 0 1 (Or.inl ⟨rfl, rfl⟩) s0.at0
  obtain ⟨s2, hm2, hp2_0, hp2_1, hb2⟩ := doSingle s1 r0_1x2 peArriveEv 1 (s1.barCount + 1) (by rw [s1.at0, hp1_0]; simp) (Or.inl ⟨rfl, rfl⟩)
  obtain ⟨s3, hm3, hp3_0, hp3_1, hb3, -⟩ := doZero s2 r1_1x2 0 1 (Or.inl ⟨rfl, rfl⟩) (by rw [s2.at1, hp2_1, hp1_1]; simp [r0_1x2, r1_1x2, s0])
  obtain ⟨s4, hm4, hp4_0, hp4_1, hb4⟩ := doSingle s3 r1_1x2 peArriveEv 1 (s3.barCount + 1) (by rw [s3.at1, hp3_1]; simp) (Or.inl ⟨rfl, rfl⟩)
  obtain ⟨s5, hm5, hp5_0, hp5_1, hb5⟩ := doIdle s4 r0_1x2 1 _ (by rw [s4.at0, hp4_0, hp3_0, hp2_0]; simp [r0_1x2, r1_1x2]) rfl rfl
  obtain ⟨s6, hm6, hp6_0, hp6_1, hb6⟩ := doSingle s5 r0_1x2 (peWaitEv 2) 2 s5.barCount (by rw [s5.at0, hp5_0]; simp [negNoCloseBarProgram, Next.cursor]) (Or.inr (Or.inl ⟨2, rfl, by omega, rfl⟩))
  obtain ⟨s7, hm7, hp7_0, hp7_1, hb7⟩ := doIdle s6 r1_1x2 1 _ (by rw [s6.at1, hp6_1, hp5_1, hp4_1]; simp [r0_1x2, r1_1x2]) rfl rfl
  obtain ⟨s8, hm8, hp8_0, hp8_1, hb8⟩ := doSingle s7 r1_1x2 (peWaitEv 2) 2 s7.barCount (by rw [s7.at1, hp7_1]; simp [negNoCloseBarProgram, Next.cursor]) (Or.inr (Or.inl ⟨2, rfl, by omega, rfl⟩))
  -- Launch 0 K11 send phase for both ranks
  obtain ⟨s9, hm9, hp9_0, hp9_1, hb9⟩ := doWritePayload s8 r0_1x2 (by rw [s8.at0, hp8_0, hp7_0, hp6_0]; simp [r0_1x2, r1_1x2])
  have hm8_f00 : s8.cfg.mem.cell (geom1x2.flagCell r0_1x2 lp0_1x2) = .of .nat 0 := by
    rw [hm8, hm7, hm6, hm5, hm4, hm3, plainWriteState_cell r1_1x2 plainRegion_signal_pad,
        if_neg (by simp [D3Geom.flagCell, r0_1x2, r1_1x2]), hm2, hm1,
        plainWriteState_cell r0_1x2 plainRegion_signal_pad, if_pos ⟨rfl, rfl, by decide⟩]
  have hm8_f01 : s8.cfg.mem.cell (geom1x2.flagCell r0_1x2 lp1_1x2) = .of .nat 0 := by
    rw [hm8, hm7, hm6, hm5, hm4, hm3, plainWriteState_cell r1_1x2 plainRegion_signal_pad,
        if_neg (by simp [D3Geom.flagCell, r0_1x2, r1_1x2]), hm2, hm1,
        plainWriteState_cell r0_1x2 plainRegion_signal_pad, if_pos ⟨rfl, rfl, by decide⟩]
  have hm8_f10 : s8.cfg.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 0 := by
    rw [hm8, hm7, hm6, hm5, hm4, hm3, plainWriteState_cell r1_1x2 plainRegion_signal_pad, if_pos ⟨rfl, rfl, by decide⟩]
  have hm8_f11 : s8.cfg.mem.cell (geom1x2.flagCell r1_1x2 lp1_1x2) = .of .nat 0 := by
    rw [hm8, hm7, hm6, hm5, hm4, hm3, plainWriteState_cell r1_1x2 plainRegion_signal_pad, if_pos ⟨rfl, rfl, by decide⟩]
  obtain ⟨s10, hm10, hp10_0, hp10_1, hb10⟩ := doCas s9 r0_1x2 (sendCasHead geom1x2 r0_1x2 lp0_1x2) (sendCasTail geom1x2 r0_1x2 lp0_1x2) 3
    r0_1x2 lp0_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, lp0_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, lp0_1x2])
    (by rw [s9.at0, hp9_0]; simp)
    (by rw [hm9, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hm8_f00)
  obtain ⟨s11, hm11, hp11_0, hp11_1, hb11⟩ := doIdle s10 r0_1x2 3 _ (by rw [s10.at0, hp10_0]; simp) rfl rfl
  obtain ⟨s12, hm12, hp12_0, hp12_1, hb12⟩ := doCas s11 r0_1x2 (sendCasHead geom1x2 r0_1x2 lp1_1x2) (sendCasTail geom1x2 r0_1x2 lp1_1x2) 4
    r1_1x2 lp0_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, r1_1x2, lp0_1x2, lp1_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, r1_1x2, lp0_1x2, lp1_1x2])
    (by rw [s11.at0, hp11_0]; simp [negNoCloseBarProgram, Next.cursor])
    (by rw [hm11, hm10, w.read_other _ _ _ _ (by decide), hm9, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hm8_f10)
  obtain ⟨s13, hm13, hp13_0, hp13_1, hb13⟩ := doWritePayload s12 r1_1x2 (by rw [s12.at1, hp12_1, hp11_1, hp10_1, hp9_1, hp8_1]; simp [r0_1x2, r1_1x2])
  obtain ⟨s14, hm14, hp14_0, hp14_1, hb14⟩ := doCas s13 r1_1x2 (sendCasHead geom1x2 r1_1x2 lp0_1x2) (sendCasTail geom1x2 r1_1x2 lp0_1x2) 3
    r0_1x2 lp1_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, r1_1x2, lp0_1x2, lp1_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r0_1x2, r1_1x2, lp0_1x2, lp1_1x2])
    (by rw [s13.at1, hp13_1]; simp)
    (by rw [hm13, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]),
            hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_other _ _ _ _ (by decide),
            hm9, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hm8_f01)
  obtain ⟨s15, hm15, hp15_0, hp15_1, hb15⟩ := doIdle s14 r1_1x2 3 _ (by rw [s14.at1, hp14_1]; simp) rfl rfl
  obtain ⟨s16, hm16, hp16_0, hp16_1, hb16⟩ := doCas s15 r1_1x2 (sendCasHead geom1x2 r1_1x2 lp1_1x2) (sendCasTail geom1x2 r1_1x2 lp1_1x2) 4
    r1_1x2 lp1_1x2 0 1 .relaxed .release
    (by simp [sendCasHead, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r1_1x2, lp1_1x2])
    (by simp [sendCasTail, geom1x2, D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf, r1_1x2, lp1_1x2])
    (by rw [s15.at1, hp15_1]; simp [negNoCloseBarProgram, Next.cursor])
    (by rw [hm15, hm14, w.read_other _ _ _ _ (by decide), hm13, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]),
            hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_other _ _ _ _ (by decide),
            hm9, plainWriteState_cell r0_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell])]; exact hm8_f11)
  -- Launch 0 K11 recv phase for both ranks
  obtain ⟨s17, hm17, hp17_0, hp17_1, hb17⟩ := doIdle s16 r0_1x2 4 _ (by rw [s16.at0, hp16_0, hp15_0, hp14_0, hp13_0, hp12_0]; simp [r0_1x2, r1_1x2]) rfl rfl
  obtain ⟨s18, hm18, hp18_0, hp18_1, hb18⟩ := doCas s17 r0_1x2 (recvCasHead geom1x2 r0_1x2 lp0_1x2) (recvCasTail geom1x2 r0_1x2 lp0_1x2) 5
    r0_1x2 lp0_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s17.at0, hp17_0]; simp [negNoCloseBarProgram, Next.cursor])
    (by rw [hm17, hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_other _ _ _ _ (by decide),
            hm13, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]),
            hm12, w.read_other _ _ _ _ (by decide), hm11, hm10, w.read_same])
  obtain ⟨s19, hm19, hp19_0, hp19_1, hb19⟩ := doIdle s18 r0_1x2 5 _ (by rw [s18.at0, hp18_0]; simp) rfl rfl
  obtain ⟨s20, hm20, hp20_0, hp20_1, hb20⟩ := doCas s19 r0_1x2 (recvCasHead geom1x2 r0_1x2 lp1_1x2) (recvCasTail geom1x2 r0_1x2 lp1_1x2) 6
    r0_1x2 lp1_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s19.at0, hp19_0]; simp [negNoCloseBarProgram, Next.cursor])
    (by rw [hm19, hm18, w.read_other _ _ _ _ (by decide), hm17, hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_same])
  obtain ⟨s21, hm21, hp21_0, hp21_1, hb21⟩ := doIdle s20 r1_1x2 4 _ (by rw [s20.at1, hp20_1, hp19_1, hp18_1, hp17_1, hp16_1]; simp [r0_1x2, r1_1x2]) rfl rfl
  obtain ⟨s22, hm22, hp22_0, hp22_1, hb22⟩ := doCas s21 r1_1x2 (recvCasHead geom1x2 r1_1x2 lp0_1x2) (recvCasTail geom1x2 r1_1x2 lp0_1x2) 5
    r1_1x2 lp0_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s21.at1, hp21_1]; simp [negNoCloseBarProgram, Next.cursor])
    (by rw [hm21, hm20, w.read_other _ _ _ _ (by decide), hm19, hm18, w.read_other _ _ _ _ (by decide),
            hm17, hm16, w.read_other _ _ _ _ (by decide), hm15, hm14, w.read_other _ _ _ _ (by decide),
            hm13, plainWriteState_cell r1_1x2 plainRegion_payload, if_neg (by simp [D3Geom.flagCell]), hm12, w.read_same])
  obtain ⟨s23, hm23, hp23_0, hp23_1, hb23⟩ := doIdle s22 r1_1x2 5 _ (by rw [s22.at1, hp22_1]; simp) rfl rfl
  obtain ⟨s24, hm24, hp24_0, hp24_1, hb24⟩ := doCas s23 r1_1x2 (recvCasHead geom1x2 r1_1x2 lp1_1x2) (recvCasTail geom1x2 r1_1x2 lp1_1x2) 6
    r1_1x2 lp1_1x2 1 0 .acquire .relaxed rfl rfl
    (by rw [s23.at1, hp23_1]; simp [negNoCloseBarProgram, Next.cursor])
    (by rw [hm23, hm22, w.read_other _ _ _ _ (by decide), hm21, hm20, w.read_other _ _ _ _ (by decide),
            hm19, hm18, w.read_other _ _ _ _ (by decide), hm17, hm16, w.read_same])
  -- Now BOTH ranks are at `pc = 6` (`readPeersSeg` of Launch 0)!
  obtain ⟨s25, hm25, hp25_0, hp25_1, hb25, -⟩ := doReadPeers s24 r1_1x2 (by rw [s24.at1, hp24_1]; simp)
  obtain ⟨s26, hm26, hp26_0, hp26_1, hb26⟩ := doSingle s25 r1_1x2 (.fence (.atomic .cta .acqRel)) 7 s25.barCount
    (by rw [s25.at1, hp25_1]; simp) (Or.inr (Or.inr ⟨rfl, rfl⟩))
  -- s27 (at index `k := s26.cfg.history.length`): `r1` executes Launch 1's opening L139 `zeroFlagsSeg`!
  obtain ⟨s27, hm27, hp27_0, hp27_1, hb27, hh27⟩ := doZero s26 r1_1x2 7 8 (Or.inr ⟨rfl, rfl⟩) (by rw [s26.at1, hp26_1]; simp)
  -- s28 (at index `k + 1`, IMMEDIATELY ADJACENT!): `r0` executes Launch 0's `readPeersSeg`!
  obtain ⟨s28, hm28, hp28_0, hp28_1, hb28, hh28⟩ := doReadPeers s27 r0_1x2
    (by rw [s27.at0, hp27_0, hp26_0, hp25_0, hp24_0, hp23_0, hp22_0, hp21_0, hp20_0]; simp [r0_1x2, r1_1x2])
  set k := s26.cfg.history.length
  have hk0 : s28.cfg.history[k]? = some (Occurrence.segment (ctaAgent r1_1x2)
      ((zeroFlagsSeg geom1x2 r1_1x2).reads s26.cfg.mem) ((zeroFlagsSeg geom1x2 r1_1x2).writes s26.cfg.mem)) := by
    rw [hh28, hh27, List.append_assoc, List.getElem?_append_right (Nat.le_refl k)]
    simp [k]
  have hk1 : s28.cfg.history[k + 1]? = some (Occurrence.segment (ctaAgent r0_1x2)
      ((readPeersSeg geom1x2 r0_1x2 0).reads s27.cfg.mem) ((readPeersSeg geom1x2 r0_1x2 0).writes s27.cfg.mem)) := by
    rw [hh28, hh27, List.append_assoc, List.getElem?_append_right (Nat.le_succ k)]
    have : k + 1 - k = 1 := by omega
    simp [k, this]
  have hrace : DataRace L s28.cfg.history := by
    refine ⟨k, k + 1, _, _, geom1x2.padSignalCell r1_1x2, .store, .load, .plain, .plain, by omega, hk0, hk1,
      ?_, ?_, Or.inl rfl, fun h => h, not_hb_adj_segment hk0 hk1 (by simp [Occurrence.program?, hne10_1x2])⟩
    · simp only [Occurrence.access, zeroFlagsSeg, plainWriteSeg, D3Geom.padSignalCell]
      exact ⟨rfl, rfl, by decide⟩
    · simp only [Occurrence.access, readPeersSeg, plainWriteSeg]
      exact ⟨lp1_1x2, Or.inr (by decide)⟩
  exact ⟨⟨s28.sched, s28.cfg, s28.run, hrace⟩, fun hdrf => hdrf _ _ s28.run hrace⟩

end VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse
