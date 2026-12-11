import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Staging.Dist.TritonDistProgram
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuse

/-! Formal verification of MoE D3 P7 K11 flag reuse strictly at `reach = .ownRank`
(`all_to_all_vdev_2d_offset_inter_node.py`, issue `#185`, owner 2026-12-10 decision 9.8,
after `#1488`/`#1490` replaced third-rank pulls with two-hop forwarding).

### Disposition of P7 after `#1488`/`#1490`

In merged `#1450`/`#1466` (`Proofs/K11FlagReuse.lean`), L139 plain-zeroed the K11 flag words
`flagCell g d lp` (`intra_barrier_signal + lp`), so ordering rank `d`'s L139 `.plain` store before
same-node peer `s ≠ d`'s L272 `.atomic .sys` `sendCas` across the L142 `.shmem` PE barrier required
`reach = .global` under `Mode.Pairs` (not valid for cross-node D3).

After `#1488`/`#1490` fixed the D3 forwarding protocol at `reach = .ownRank`:
- If `#1451` Q-a deletes L272 `barrier_all_intra_node_atomic_cas_block` (and its L139/L146 flag
  zeroing), P7 is no longer needed.
- If L272 is kept, this module proves that **both** of owner decision 9.8's alternatives work
  strictly at `reach = .ownRank` (and arbitrary `reach : ShmemReach`) with zero changes to
  `VeriTile/` and zero `CountingEdge`s:
  1. **`.sysAtomicZero` (`sysZeroLaunch`)**: zero each K11 flag word `g.flagCell r lp` with a
     CUDA `.atomic .sys .relaxed` store (`Event.access .store (g.flagCell r lp) (.atomic .sys .relaxed)`
     with `.store (.of .nat 0)`, matching the signed TritonDist frontend lowering of
     `st(signal_pad + 1 + nnodes + t, 0, scope="sys", semantic="relaxed")` under `signalRegion = .int64`).
     Every access to `g.flagCell d lp` (`zeroFlag`, `sendWait`, `sendBump`, `recvWait`, `recvBump`)
     is `.atomic .sys`, so `Mode.AtomicFor` holds between every pair of accesses on `flagCell` —
     giving zero `DataRace` at `reach = .ownRank` from **arbitrary dirty initial flags** (`σ`).
  2. **`.noZero` (`noZeroLaunch`)**: omit L139 zeroing on K11 flags altogether, taking `FlagsZero g σ`
     as a precondition before launch 0 (matching `signal_buf.zero_()` after allocation, pinned L440). Only K11's
     `.atomic .sys` CAS accesses touch `flagCell`, and K11's own `recvBump` (`1 → 0`) restores
     `FlagsZero` at the end of every launch at `reach = .ownRank`.

### Why reused `payloadCell r` is race-free at `reach = .ownRank`

- **Same launch (`k₁ = k₂`) and forward cross-launch (`k₁ < k₂`, `preWrite r k₁` → `postRead s k₂`)**:
  ordered by program order on `r` from `preWrite r k₁` to `r`'s launch-`k₂` `sendBump`, then K11's
  `.atomic .sys` `SyncEdge` (`hb_of_k11_cas`, independent of `reach`), then program order on `s`
  from `recvWait` to `postRead s k₂`. No PE barrier `RoundEdge` is needed in this direction.
- **Backward cross-launch (`k₁ < k₂`, `postRead s k₁` → `preWrite r k₂`)**: ordered by L310's
  closing PE barrier `RoundEdge` from `closeArr s k₁` to `closeWait r k₁`! Because the acquiring
  agent is the owner `ctaAgent r` and `(payloadCell r).space = .global r.val = .global (ctaAgent r).rankOf`,
  `Mode.Pairs .ownRank (payloadCell r) (ctaAgent s) (ctaAgent r) (.shmem .release) (.shmem .acquire)`
  holds via `Or.inr rfl`.

### Scope honesty & model-to-source limitations

- **Hand-written model, CTA 0 only.** `d3ReuseOwnRankLaunch` is hand-written and not tied to the
  pinned D3 source by `check_sources.py` (the front end refuses the full D3 entry, first at L155; #1476).
- **Focused on K11 flags + reused intra-node payload.** `padSignalCell` (words `0 .. nnodes`) is
  excluded here: `#1488`/`#1490` (`Proofs/ForwardingModel.lean`) already proved C8 `signal_op SET 0`
  on words `0 .. nnodes` at `reach = .ownRank`.
- **K11 lanes collapsed into CTA 0; non-zero CTAs, grid barriers, transfers, and host omitted.**
  Inter-launch stream order is encoded as CTA 0 program order; `payloadCell` and `obsCell` are
  stand-ins. Note that `preWrite` (`writePayloadSeg`) runs at the start of each launch before L142
  (modelling launch-entry / pre-L142 overwrite of reused buffers), so L310's closing barrier is genuinely load-bearing for `payloadCell` reuse.
- **Negative controls on the exact same `d3ReuseOwnRankLaunch` strictly at `reach = .ownRank`:**
  1. `plainZero_ownRank_race_and_not_drf`: `.plainZero` at `reach = .ownRank` has an explicit
     signed `DataRace` on `g.flagCell d lp` (`¬ DRF`, `¬ Safe`, `¬ ImplementsAll`).
  2. `noZero_dirty_init_deadlocks`: `.noZero` from a dirty initial flag deadlocks permanently
     (`¬ CanCompleteFromEveryPrefix`, `¬ Completes`), proving `FlagsZero g σ` is load-bearing.
  3. `noCloseBar_ownRank_payload_race`: omitting L310 (`withCloseBar = false`) at `reach = .ownRank`
     with `K ≥ 2` has an explicit signed `DataRace` on reused `payloadCell` between launch 0's
     `postRead` and launch 1's `preWrite` (`¬ DRF`, `¬ Safe`, `¬ ImplementsAll`).
- `#print_trust_assumptions` reports `none`: zero `CountingEdge`s and zero trust axioms. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse
open private bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## 1. Front-end lowering sanity check for `.sys` relaxed flag zeroing

Hand-quoted `st(signal_pad + 1 + nnodes + t, 0, scope="sys", semantic="relaxed")` snippet on
`geom2x2` (`signal_pad` declared `tl.int64`). Not tied by `check_sources.py` to the pinned D3
source (the front end refuses the full D3 entry, first at L155; #1476), and lowered per-lane
(`d3Lane r t`) while the model runs
on CTA 0 (`ctaAgent r`). The signed frontend (`Segments.lean:projectAccess`) lowers `st` to
`Event.access .store (geom2x2.flagCell r t) (.atomic .sys .relaxed)` with `.store (.of .nat 0)`
under `signalRegion = some .int64`. -/

section SourceBridge
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Hand-quoted D3 `.sys` relaxed atomic flag-zeroing snippet at `intra_barrier_signal + t =
signal_pad + 1 + nnodes + t`; not tied to the pinned file by `check_sources.py`. -/
def d3SysZeroBody (nnodes t : Nat) (signal_pad : RegionName) : Body :=
  triton {
    tl.region signal_pad = tl.int64
    st(signal_pad + $(1 + nnodes + t), 0, scope="sys", semantic="relaxed")
  }

end SourceBridge

/-- Expected per-lane frontend `SourceGroup` for `.sys` relaxed atomic zeroing of `flagCell r t`. -/
def srcSysZeroGroup (r : Fin geom2x2.W) (t : Fin geom2x2.localWorldSize) : SourceGroup :=
  (⟨d3Lane r t.val,
    .access .store (geom2x2.flagCell r t) (.atomic .sys .relaxed),
    .store (.of .nat 0)⟩, [])

set_option maxRecDepth 24000 in
set_option maxHeartbeats 2500000 in
/-- Frontend lowering sanity check on `geom2x2` (`2 × 2`, 4 PEs):
1. Under `d3SourceArgs` (`signalRegion = some .int64`), `d3SysZeroBody` lowers to the exact
   `.atomic .sys .relaxed` store of `.of .nat 0` to `geom2x2.flagCell r t`.
2. Without `signalRegion` (`fun _ => none`), the store carries raw `.of .int 0` whose
   `readAs .nat = none` (not a valid `.nat` flag cell for K11 `wait`).
3. Under an NVSHMEM signal-region ABI (`some (.nvshmem Bool.true)`), `prepare` rejects the CUDA
   `.sys` store (`isNone = true`, matching E-NV12). -/
theorem d3SysZero_source_cuts_4pe :
    let r2 : Fin geom2x2.W := ⟨2, by decide⟩
    let r3 : Fin geom2x2.W := ⟨3, by decide⟩
    let t0 : Fin geom2x2.localWorldSize := ⟨0, by decide⟩
    let t1 : Fin geom2x2.localWorldSize := ⟨1, by decide⟩
    let b2 := d3SysZeroBody geom2x2.nnodes t1.val "signal_pad"
    let b3 := d3SysZeroBody geom2x2.nnodes t0.val "signal_pad"
    sourceCuts (d3SourceArgs r2 1) b2.start default 1 = some [srcSysZeroGroup r2 t1] ∧
    sourceCuts (d3SourceArgs r3 0) b3.start default 1 = some [srcSysZeroGroup r3 t0] ∧
    sourceCuts { d3SourceArgs r2 1 with signalRegion := fun _ => none } b2.start default 1 =
      some [(⟨d3Lane r2 1,
        .access .store (geom2x2.flagCell r2 t1) (.atomic .sys .relaxed),
        .store (.of .int 0)⟩, [])] ∧
    (MemCell.of .int 0).readAs .nat = none ∧
    (b2.start.prepare { d3SourceArgs r2 1 with signalRegion := fun _ => some (.nvshmem Bool.true) }
      default).isNone = Bool.true := by
  exact ⟨by rfl', by rfl', by rfl', by rfl, by rfl'⟩

/-! ## 2. Footprint-sound segments (K11 flags + reused `payloadCell` + `obsCell`) -/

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

/-- Plain L139 zeroing of rank `r`'s `localWorldSize` K11 flag words `g.flagCell r lp`
(used exclusively by the `.plainZero` negative control). -/
noncomputable def plainZeroFlagsSeg (g : D3Geom) (r : Fin g.W) : Segment :=
  plainWriteSeg r "signal_pad" ∅
    (fun off => decide (g.flagBase ≤ off ∧ off < g.flagBase + g.localWorldSize))
    (fun _ _ => .of .nat 0)

theorem plainZeroFlagsSeg_footprintSound (g : D3Geom) (r : Fin g.W) :
    (plainZeroFlagsSeg g r).FootprintSound :=
  plainWriteSeg_footprintSound r plainRegion_signal_pad ∅ _ _ (fun _ _ _ _ _ => rfl)

/-- Post-K11 intra-node read segment on rank `r` in launch `k`: reads every same-node peer's
`payloadCell` into `g.obsCell r t k` (no `padSignalCell`, which is handled by C8 in `ForwardingModel`). -/
noncomputable def readPeersPayloadSeg (g : D3Geom) (r : Fin g.W) (k : Nat) : Segment :=
  plainWriteSeg r "obs"
    { q | ∃ t : Fin g.localWorldSize, q = payloadCell (g.peerOf r t) }
    (fun off => decide (k * g.localWorldSize ≤ off ∧ off < (k + 1) * g.localWorldSize))
    (fun σ off =>
      if h : off - k * g.localWorldSize < g.localWorldSize then
        σ.cell (payloadCell (g.peerOf r ⟨off - k * g.localWorldSize, h⟩))
      else .of .nat 0)

theorem readPeersPayloadSeg_footprintSound (g : D3Geom) (r : Fin g.W) (k : Nat) :
    (readPeersPayloadSeg g r k).FootprintSound := by
  refine plainWriteSeg_footprintSound r plainRegion_obs _ _ _ ?_
  intro σ₁ σ₂ hagr off hoff
  simp only [decide_eq_true_eq] at hoff
  have hlt : off - k * g.localWorldSize < g.localWorldSize := by
    have : (k + 1) * g.localWorldSize = k * g.localWorldSize + g.localWorldSize := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  rw [dif_pos hlt, dif_pos hlt]
  exact hagr _ ⟨⟨off - k * g.localWorldSize, hlt⟩, rfl⟩

/-! ## 3. Parameterized `d3ReuseOwnRankLaunch` (`FlagZeroMode` × `withCloseBar` × `reach`) -/

/-- How each launch zeroes K11 flag words `g.flagCell r lp` before L142. -/
inductive FlagZeroMode where
  /-- CUDA `.atomic .sys .relaxed` store of `0` to each `g.flagCell r lp` (owner 9.8 option 1). -/
  | sysAtomicZero
  /-- No L139 zeroing on K11 flags; relies on initial `FlagsZero` and K11's `1 → 0` reset (option 2). -/
  | noZero
  /-- Plain store zeroing of `g.flagCell r lp` (negative control: races at `reach = .ownRank`). -/
  | plainZero
  deriving DecidableEq, Repr

/-- Number of per-launch PC slots preceding L142 `openArr` in `rankProgramOwnRank`. -/
def zeroSteps (mode : FlagZeroMode) (g : D3Geom) : Nat :=
  match mode with
  | .sysAtomicZero => g.localWorldSize
  | .noZero => 0
  | .plainZero => 1

/-- Per-launch PC stride for `rankProgramOwnRank`. -/
def ownRankStride (mode : FlagZeroMode) (withCloseBar : Bool) (g : D3Geom) : Nat :=
  zeroSteps mode g + 2 * g.localWorldSize + (if withCloseBar then 4 else 3)

theorem ownRankStride_pos (mode : FlagZeroMode) (withCloseBar : Bool) (g : D3Geom) :
    0 < ownRankStride mode withCloseBar g := by
  unfold ownRankStride; split_ifs <;> omega

/-- Per-launch half-step stage stride (2 half-steps per PC: segment then fire). -/
def ownRankHalfStride (mode : FlagZeroMode) (withCloseBar : Bool) (g : D3Geom) : Nat :=
  2 * ownRankStride mode withCloseBar g

theorem ownRankHalfStride_pos (mode : FlagZeroMode) (withCloseBar : Bool) (g : D3Geom) :
    0 < ownRankHalfStride mode withCloseBar g := by
  unfold ownRankHalfStride; have := ownRankStride_pos mode withCloseBar g; omega

/-- CUDA `.atomic .sys .relaxed` store of `.of .nat 0` to rank `r`'s K11 flag word `lp`
(matching the signed frontend lowering of `st(signal_pad + 1 + nnodes + lp, 0, scope="sys", semantic="relaxed")`). -/
def sysZeroEm (g : D3Geom) (r : Fin g.W) (lp : Fin g.localWorldSize) : Emission :=
  ⟨ctaAgent r, .access .store (g.flagCell r lp) (.atomic .sys .relaxed), .store (.of .nat 0)⟩

/-- Parameterized CTA-0 program for `K` consecutive launches under `(mode, withCloseBar)`.
Within each launch `k < K` (stride `S = ownRankStride mode withCloseBar g`, `z = zeroSteps mode g`):
- `rem = 0`: `segment = writePayloadSeg g r k` (pre-K11 payload write before L142).
- `rem < z`: under `.sysAtomicZero`, emits `sysZeroEm g r ⟨rem, _⟩`; under `.plainZero` (`z = 1`),
  emits `.fence .plain` so `rem = 1` runs `plainZeroFlagsSeg g r`.
- `rem = z`: emits L142 `peArriveEv` (with `plainZeroFlagsSeg g r` as segment under `.plainZero`,
  `writePayloadSeg g r k` under `.noZero`, `idleSeg` under `.sysAtomicZero`).
- `rem = z + 1`: emits L142 `peWaitEv`.
- `z + 2 ≤ rem < z + 2 + L`: emits K11 `sendCas`.
- `z + 2 + L ≤ rem < z + 2 + 2 * L`: emits K11 `recvCas`.
- `rem = z + 2 + 2 * L`: `segment = readPeersPayloadSeg g r k`, then emits L310 `peArriveEv` if
  `withCloseBar = true`, or `.fence .plain` (W2 no-op advancing to launch `k + 1`) if `false`.
- `rem = z + 3 + 2 * L` (only when `withCloseBar = true`): emits L310 `peWaitEv`. -/
noncomputable def rankProgramOwnRank (mode : FlagZeroMode) (withCloseBar : Bool)
    (g : D3Geom) (K : Nat) (r : Fin g.W) : AgentProgram Nat where
  segment pc :=
    let S := ownRankStride mode withCloseBar g
    let z := zeroSteps mode g
    if pc < K * S then
      let k := pc / S
      let rem := pc % S
      if rem = 0 then writePayloadSeg g r k
      else if mode = .plainZero ∧ rem = 1 then plainZeroFlagsSeg g r
      else if rem = z + 2 + 2 * g.localWorldSize then readPeersPayloadSeg g r k
      else idleSeg (ctaAgent r)
    else idleSeg (ctaAgent r)
  next pc _ :=
    let S := ownRankStride mode withCloseBar g
    let z := zeroSteps mode g
    if pc < K * S then
      let k := pc / S
      let rem := pc % S
      if h0 : rem < z then
        match hm : mode with
        | .sysAtomicZero =>
          .emitGroup (sysZeroEm g r ⟨rem, by subst hm; exact h0⟩) [] (fun _ => pc + 1)
        | .plainZero =>
          .emitGroup ⟨ctaAgent r, .fence .plain, .noValue⟩ [] (fun _ => pc + 1)
        | .noZero =>
          absurd h0 (by subst hm; simp [z, zeroSteps])
      else if hz : rem = z then
        .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pc + 1)
      else if hz1 : rem = z + 1 then
        .emitGroup ⟨ctaAgent r, peWaitEv ((if withCloseBar then 2 * k + 1 else k + 1) * g.W), .noValue⟩
          [] (fun _ => pc + 1)
      else if hsend : rem < z + 2 + g.localWorldSize then
        .emitGroup (sendCasHead g r ⟨rem - (z + 2), by omega⟩)
          (sendCasTail g r ⟨rem - (z + 2), by omega⟩) (fun _ => pc + 1)
      else if hrecv : rem < z + 2 + 2 * g.localWorldSize then
        .emitGroup (recvCasHead g r ⟨rem - (z + 2 + g.localWorldSize), by omega⟩)
          (recvCasTail g r ⟨rem - (z + 2 + g.localWorldSize), by omega⟩) (fun _ => pc + 1)
      else if rem = z + 2 + 2 * g.localWorldSize then
        if withCloseBar then
          .emitGroup ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => pc + 1)
        else
          .emitGroup ⟨ctaAgent r, .fence .plain, .noValue⟩ [] (fun _ => pc + 1)
      else
        .emitGroup ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩ [] (fun _ => pc + 1)
    else .finish

/-- Parameterized `K`-launch D3 K11 flag-reuse launch at arbitrary `reach : ShmemReach`
(including `ShmemReach.ownRank`). -/
noncomputable def d3ReuseOwnRankLaunch (mode : FlagZeroMode) (withCloseBar : Bool := Bool.true)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) : Launch Nat where
  program a :=
    match a with
    | .cta ⟨rv, [0]⟩ =>
      if h : rv < g.W then rankProgramOwnRank mode withCloseBar g K ⟨rv, h⟩ else dummyProgram a
    | _ => dummyProgram a
  start a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if rv < g.W then some 0 else none
    | _ => none
  symm := d3Symm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = peBarCounter then some (peRoster g.W) else none
  cells := w

/-- Option 1 (owner 9.8): `.atomic .sys .relaxed` flag zeroing with L310 closing barrier. -/
noncomputable abbrev sysZeroLaunch (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) : Launch Nat :=
  d3ReuseOwnRankLaunch .sysAtomicZero Bool.true reach g K w

/-- Option 2 (owner 9.8): no L139 K11 flag zeroing (relies on initial `FlagsZero`), with L310 closing barrier. -/
noncomputable abbrev noZeroLaunch (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) : Launch Nat :=
  d3ReuseOwnRankLaunch .noZero Bool.true reach g K w

theorem d3ReuseOwnRankLaunch_program_rank (mode : FlagZeroMode) (wb : Bool) (reach : ShmemReach)
    (g : D3Geom) (K : Nat) (w : CellWrites) (r : Fin g.W) :
    (d3ReuseOwnRankLaunch mode wb reach g K w).program (ctaAgent r) =
      rankProgramOwnRank mode wb g K r := by
  simp [d3ReuseOwnRankLaunch, ctaAgent, r.isLt]

theorem d3ReuseOwnRankLaunch_start_rank (mode : FlagZeroMode) (wb : Bool) (reach : ShmemReach)
    (g : D3Geom) (K : Nat) (w : CellWrites) (r : Fin g.W) :
    (d3ReuseOwnRankLaunch mode wb reach g K w).start (ctaAgent r) = some 0 := by
  simp [d3ReuseOwnRankLaunch, ctaAgent, r.isLt]

theorem d3ReuseOwnRankLaunch_start_other (mode : FlagZeroMode) (wb : Bool) (reach : ShmemReach)
    (g : D3Geom) (K : Nat) (w : CellWrites) {a : Agent} (ha : a ∉ peRoster g.W) :
    (d3ReuseOwnRankLaunch mode wb reach g K w).start a = none := by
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
          simp [d3ReuseOwnRankLaunch, hge]
        | cons _ _ => rfl
      | succ _ => rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

/-! ## 4. Stage coordinates, occurrence tags, and unified invariant for `.sysAtomicZero` and `.noZero` -/

/-- Valid positive modes (`.sysAtomicZero` or `.noZero`). -/
def PositiveMode (mode : FlagZeroMode) : Prop :=
  mode = .sysAtomicZero ∨ mode = .noZero

/-- Initial-state precondition: vacuous for `.sysAtomicZero`, `FlagsZero g σ` for `.noZero`. -/
def InitOk (mode : FlagZeroMode) (g : D3Geom) (σ : DistState) : Prop :=
  mode = .noZero → FlagsZero g σ

/-- Cursor corresponding to half-step stage `st` for `rankProgramOwnRank mode Bool.true g K r`. -/
noncomputable def cursorAtStage (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (r : Fin g.W)
    (st : Nat) : Option (Cursor Nat) :=
  let S := ownRankStride mode Bool.true g
  if st < 2 * (K * S) then
    if st % 2 = 0 then some (.ready (st / 2))
    else ((rankProgramOwnRank mode Bool.true g K r).next (st / 2) (DistState.single default)).cursor
  else if st = 2 * (K * S) then some (.ready (K * S))
  else none

/-- Number of PE-barrier arrivals performed by a rank at half-step stage `st` (`withCloseBar = Bool.true`). -/
def ownStageArrivals (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (st : Nat) : Nat :=
  let H := ownRankHalfStride mode Bool.true g
  let z := zeroSteps mode g
  if st / H < K then
    2 * (st / H) +
      (if 2 * z + 2 ≤ st % H then 1 else 0) +
      (if 2 * (z + 2 + 2 * g.localWorldSize) + 2 ≤ st % H then 1 else 0)
  else 2 * K

def stPreWrite (mode : FlagZeroMode) (g : D3Geom) (k : Nat) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 1

def stZeroFlag (g : D3Geom) (k : Nat) (lp : Fin g.localWorldSize) : Nat :=
  k * ownRankHalfStride .sysAtomicZero Bool.true g + 2 * lp.val + 2

def stOpenArr (mode : FlagZeroMode) (g : D3Geom) (k : Nat) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 2 * zeroSteps mode g + 2

def stOpenWait (mode : FlagZeroMode) (g : D3Geom) (k : Nat) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 2 * zeroSteps mode g + 4

def stSendFired (mode : FlagZeroMode) (g : D3Geom) (k : Nat) (t : Fin g.localWorldSize) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 2 * (zeroSteps mode g + 2 + t.val) + 2

def stRecvFired (mode : FlagZeroMode) (g : D3Geom) (k : Nat) (t : Fin g.localWorldSize) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 2 * (zeroSteps mode g + 2 + g.localWorldSize + t.val) + 2

def stPostRead (mode : FlagZeroMode) (g : D3Geom) (k : Nat) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 1

def stCloseArr (mode : FlagZeroMode) (g : D3Geom) (k : Nat) : Nat :=
  k * ownRankHalfStride mode Bool.true g + 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2

def stCloseWait (mode : FlagZeroMode) (g : D3Geom) (k : Nat) : Nat :=
  (k + 1) * ownRankHalfStride mode Bool.true g

def roundArrSt (mode : FlagZeroMode) (g : D3Geom) (m : Nat) : Nat :=
  if m % 2 = 1 then stOpenArr mode g (m / 2) else stCloseArr mode g (m / 2 - 1)

def roundWaitSt (mode : FlagZeroMode) (g : D3Geom) (m : Nat) : Nat :=
  if m % 2 = 1 then stOpenWait mode g (m / 2) else stCloseWait mode g (m / 2 - 1)

private theorem ownRankHalfStride_eq (mode : FlagZeroMode) (g : D3Geom) :
    ownRankHalfStride mode Bool.true g = 2 * zeroSteps mode g + 4 * g.localWorldSize + 8 := by
  unfold ownRankHalfStride ownRankStride; simp only [↓reduceIte]; omega

private theorem two_mul_K_stride (mode : FlagZeroMode) (g : D3Geom) (K : Nat) :
    2 * (K * ownRankStride mode Bool.true g) = K * ownRankHalfStride mode Bool.true g := by
  unfold ownRankHalfStride; rw [Nat.mul_left_comm]

/-- Exact provenance of every occurrence in a reachable history of `d3ReuseOwnRankLaunch mode true`. -/
inductive OwnRankTag (g : D3Geom) (K : Nat) where
  | preWrite (r : Fin g.W) (k : Nat) (hk : k < K)
  | zeroFlag (r : Fin g.W) (k : Nat) (hk : k < K) (lp : Fin g.localWorldSize)
  | openArr (r : Fin g.W) (k : Nat) (hk : k < K)
  | openWait (r : Fin g.W) (k : Nat) (hk : k < K)
  | sendWait (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | sendBump (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | recvWait (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | recvBump (r : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
  | postRead (r : Fin g.W) (k : Nat) (hk : k < K)
  | closeArr (r : Fin g.W) (k : Nat) (hk : k < K)
  | closeWait (r : Fin g.W) (k : Nat) (hk : k < K)
  | idle (r : Fin g.W) (st : Nat)

def OwnRankTag.IsMilestone (mode : FlagZeroMode) {g : D3Geom} {K : Nat} : OwnRankTag g K → Prop
  | .idle _ _ => False
  | .zeroFlag _ _ _ _ => mode = .sysAtomicZero
  | _ => True

def OwnRankTag.toOcc {g : D3Geom} {K : Nat} : OwnRankTag g K → Occurrence
  | .preWrite r _ _ =>
    .segment (ctaAgent r) ∅
      { q | q.space = .global r.val ∧ q.region = "payload" ∧ decide (q.offset = 0) = Bool.true }
  | .zeroFlag r _ _ lp => .issued (ctaAgent r) (sysZeroEm g r lp)
  | .openArr r _ _ => .issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩
  | .openWait r k _ => .issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩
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
      { q | ∃ t : Fin g.localWorldSize, q = payloadCell (g.peerOf r t) }
      { q | q.space = .global r.val ∧ q.region = "obs" ∧
          decide (k * g.localWorldSize ≤ q.offset ∧ q.offset < (k + 1) * g.localWorldSize) = Bool.true }
  | .closeArr r _ _ => .issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩
  | .closeWait r k _ => .issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩
  | .idle r _ => .segment (ctaAgent r) ∅ ∅

def OwnRankTag.stageAfter (mode : FlagZeroMode) {g : D3Geom} {K : Nat} : OwnRankTag g K → Nat
  | .preWrite _ k _ => stPreWrite mode g k
  | .zeroFlag _ k _ lp => k * ownRankHalfStride mode Bool.true g + 2 * lp.val + 2
  | .openArr _ k _ => stOpenArr mode g k
  | .openWait _ k _ => stOpenWait mode g k
  | .sendWait _ k _ t => stSendFired mode g k t
  | .sendBump _ k _ t => stSendFired mode g k t
  | .recvWait _ k _ t => stRecvFired mode g k t
  | .recvBump _ k _ t => stRecvFired mode g k t
  | .postRead _ k _ => stPostRead mode g k
  | .closeArr _ k _ => stCloseArr mode g k
  | .closeWait _ k _ => stCloseWait mode g k
  | .idle _ st => st

def OwnRankTag.rankOf {g : D3Geom} {K : Nat} : OwnRankTag g K → Fin g.W
  | .preWrite r _ _ | .zeroFlag r _ _ _ | .openArr r _ _ | .openWait r _ _
  | .sendWait r _ _ _ | .sendBump r _ _ _ | .recvWait r _ _ _ | .recvBump r _ _ _
  | .postRead r _ _ | .closeArr r _ _ | .closeWait r _ _ | .idle r _ => r

theorem OwnRankTag.toOcc_program_owner {g : D3Geom} {K : Nat} (tag : OwnRankTag g K) :
    tag.toOcc.program? = some (ctaAgent tag.rankOf) ∧ tag.toOcc.owner = ctaAgent tag.rankOf := by
  cases tag <;> simp [OwnRankTag.toOcc, OwnRankTag.rankOf, Occurrence.program?, Occurrence.owner,
    sysZeroEm, sendCasHead, recvCasHead]

/-- Whether `g.flagCell d lp` has been written at least once in the run (by `zeroFlag 0 lp` under
`.sysAtomicZero`, or by `sendBump 0` under `.noZero`). -/
def flagWrittenOnce (mode : FlagZeroMode) (g : D3Geom) (st : Fin g.W → Nat)
    (d : Fin g.W) (lp : Fin g.localWorldSize) : Prop :=
  match mode with
  | .sysAtomicZero => stZeroFlag g 0 lp ≤ st d
  | .noZero => stSendFired .noZero g 0 (g.localRankOf d) ≤ st (g.peerOf d lp)
  | .plainZero => False

/-- Exact flag cell value invariant at a stage vector `st`. -/
noncomputable def expectedFlagCellOR (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (σ : DistState)
    (st : Fin g.W → Nat) (d : Fin g.W) (lp : Fin g.localWorldSize) : MemCell :=
  let s := g.peerOf d lp
  if K = 0 ∨ ¬ flagWrittenOnce mode g st d lp then σ.cell (g.flagCell d lp)
  else if ∃ k, k < K ∧ stSendFired mode g k (g.localRankOf d) ≤ st s ∧
      st d < stRecvFired mode g k lp then
    .of .nat 1
  else .of .nat 0

/-- Unified inductive invariant for every reachable configuration of
`d3ReuseOwnRankLaunch mode Bool.true reach g K w` (`mode ∈ {.sysAtomicZero, .noZero}`). -/
structure OwnRankInv (mode : FlagZeroMode) (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (σ : DistState) (c : Config Nat) : Type where
  stage : Fin g.W → Nat
  stage_le : ∀ r, stage r ≤ 2 * (K * ownRankStride mode Bool.true g) + 1
  pc_rank : ∀ r, c.pc (ctaAgent r) = cursorAtStage mode g K r (stage r)
  pc_other : ∀ a, a ∉ peRoster g.W → c.pc a = none
  pending_empty : c.pending = []
  tags : List (OwnRankTag g K)
  tags_eq : c.history = tags.map OwnRankTag.toOcc
  tag_stage : ∀ i (hi : i < tags.length), (tags[i]).stageAfter mode ≤ stage (tags[i]).rankOf
  tag_mono : ∀ i j (hi : i < tags.length) (hj : j < tags.length), i < j →
    (tags[i]).rankOf = (tags[j]).rankOf →
    (tags[i]).stageAfter mode ≤ (tags[j]).stageAfter mode
  tag_mode : ∀ i (hi : i < tags.length),
    (∀ r k hk lp, tags[i] = .zeroFlag r k hk lp → mode = .sysAtomicZero)
  has_tag : ∀ (tag : OwnRankTag g K), tag.IsMilestone mode →
    tag.stageAfter mode ≤ stage tag.rankOf → ∃ i : Nat, tags[i]? = some tag
  tag_unique : ∀ i j (hi : i < tags.length) (hj : j < tags.length),
    tags[i] = tags[j] → i = j
  arrivals_eq : ∀ r, Trace.arrivals c.trace (ctaAgent r) peBarCounter = ownStageArrivals mode g K (stage r)
  bar_count : Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount c.trace peBarCounter =
    ((List.finRange g.W).map (fun r => ownStageArrivals mode g K (stage r))).sum
  phase_lock : ∀ m, 1 ≤ m → m ≤ 2 * K →
    (∃ r, roundWaitSt mode g m ≤ stage r) → ∀ q, roundArrSt mode g m ≤ stage q
  round_arr_lt_wait : ∀ i j (hi : i < tags.length) (hj : j < tags.length) k (hk : k < K) r₁ r₂,
    ((tags[i] = .openArr r₁ k hk ∧ tags[j] = .openWait r₂ k hk) ∨
     (tags[i] = .closeArr r₁ k hk ∧ tags[j] = .closeWait r₂ k hk)) → i < j
  k11_order : ∀ d k (_hk : k < K) (lp : Fin g.localWorldSize),
    stRecvFired mode g k lp ≤ stage d → stSendFired mode g k (g.localRankOf d) ≤ stage (g.peerOf d lp)
  k11_send_lt_recv : ∀ i j (hi : i < tags.length) (hj : j < tags.length) d k (hk : k < K)
    (lp : Fin g.localWorldSize),
    tags[i] = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) →
    tags[j] = .recvWait d k hk lp → i < j
  recvWait_lt_recvBump : ∀ i j (hi : i < tags.length) (hj : j < tags.length) d k (hk : k < K)
    (lp : Fin g.localWorldSize),
    tags[i] = .recvWait d k hk lp → tags[j] = .recvBump d k hk lp → i < j
  flag_mem : ∀ d lp, c.mem.cell (g.flagCell d lp) = expectedFlagCellOR mode g K σ stage d lp
  payload_mem : ∀ r k, k < K →
    stPreWrite mode g k ≤ stage r →
    (k + 1 < K → stage r < stPreWrite mode g (k + 1)) →
    c.mem.cell (payloadCell r) = .of .nat (g.payloadVal r k)
  obs_mem : ∀ r t k, k < K → stPostRead mode g k ≤ stage r →
    c.mem.cell (g.obsCell r t k) = .of .nat (g.payloadVal (g.peerOf r t) k)
  exterior_mem : ∀ q,
    (∀ (r : Fin g.W) (lp : Fin g.localWorldSize), q ≠ g.flagCell r lp) →
    (∀ r : Fin g.W, q ≠ payloadCell r) →
    (∀ (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K → q ≠ g.obsCell r t k) →
    c.mem.cell q = σ.cell q
  roster_ok : RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w) c.trace

/-! ### Stage arithmetic, barrier counting, and trace helpers -/

private theorem ctaAgent_within_self {W : Nat} (r : Fin W) : (ctaAgent r).within (ctaAgent r) := rfl

private theorem ctaAgent_inj_iff {W : Nat} {r₁ r₂ : Fin W} :
    ctaAgent r₁ = ctaAgent r₂ ↔ r₁ = r₂ :=
  ⟨ctaAgent_inj, fun h => h ▸ rfl⟩

private theorem roundArrSt_lt_roundWaitSt (mode : FlagZeroMode) (g : D3Geom) (m : Nat)
    (hm : 1 ≤ m) : roundArrSt mode g m < roundWaitSt mode g m := by
  have hH := ownRankHalfStride_eq mode g
  unfold roundArrSt roundWaitSt stOpenArr stOpenWait stCloseArr stCloseWait
  split_ifs with hodd
  · omega
  · have hm2 : m / 2 - 1 + 1 = m / 2 := by omega
    rw [Nat.add_mul, Nat.one_mul]; omega

private theorem roundWaitSt_lt_next_roundArrSt (mode : FlagZeroMode) (g : D3Geom) (m : Nat)
    (hm : 1 ≤ m) : roundWaitSt mode g m < roundArrSt mode g (m + 1) := by
  have hH := ownRankHalfStride_eq mode g
  unfold roundArrSt roundWaitSt stOpenArr stOpenWait stCloseArr stCloseWait
  by_cases hodd : m % 2 = 1
  · have hev : ¬ (m + 1) % 2 = 1 := by omega
    rw [if_pos hodd, if_neg hev]
    have heq : (m + 1) / 2 - 1 = m / 2 := by omega
    rw [heq]; omega
  · have hodd' : (m + 1) % 2 = 1 := by omega
    rw [if_neg hodd, if_pos hodd']
    have heq : m / 2 - 1 + 1 = (m + 1) / 2 := by omega
    rw [heq]; omega

private theorem roundArrSt_strict_mono (mode : FlagZeroMode) (g : D3Geom) {m₁ m₂ : Nat}
    (hm1 : 1 ≤ m₁) (hlt : m₁ < m₂) : roundArrSt mode g m₁ < roundArrSt mode g m₂ := by
  have step1 : ∀ m, 1 ≤ m → roundArrSt mode g m < roundArrSt mode g (m + 1) := fun m hm =>
    Nat.lt_trans (roundArrSt_lt_roundWaitSt mode g m hm) (roundWaitSt_lt_next_roundArrSt mode g m hm)
  induction m₂ with
  | zero => omega
  | succ n ih =>
    by_cases heq : m₁ = n
    · subst heq; exact step1 m₁ hm1
    · exact Nat.lt_trans (ih (by omega)) (step1 n (by omega))

private theorem ownStageArrivals_ge_iff (mode : FlagZeroMode) (g : D3Geom) (K : Nat)
    {m : Nat} (hm1 : 1 ≤ m) (hm2 : m ≤ 2 * K) (st : Nat) :
    m ≤ ownStageArrivals mode g K st ↔ roundArrSt mode g m ≤ st := by
  have hH := ownRankHalfStride_eq mode g
  have hpos := ownRankHalfStride_pos mode Bool.true g
  have hdm : (st / ownRankHalfStride mode Bool.true g) * ownRankHalfStride mode Bool.true g +
      st % ownRankHalfStride mode Bool.true g = st := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod st (ownRankHalfStride mode Bool.true g)
  have hmodlt : st % ownRankHalfStride mode Bool.true g < ownRankHalfStride mode Bool.true g :=
    Nat.mod_lt st hpos
  unfold ownStageArrivals roundArrSt stOpenArr stCloseArr
  dsimp only
  by_cases hodd : m % 2 = 1
  · simp only [hodd, ↓reduceIte]
    have hklt : m / 2 < K := by omega
    constructor
    · intro h
      by_cases hs : st / ownRankHalfStride mode Bool.true g < K
      · rw [if_pos hs] at h
        by_cases hlt : m / 2 < st / ownRankHalfStride mode Bool.true g
        · have hle1 : (m / 2 + 1) * ownRankHalfStride mode Bool.true g ≤
              (st / ownRankHalfStride mode Bool.true g) * ownRankHalfStride mode Bool.true g :=
            Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hle1; omega
        · have heq : st / ownRankHalfStride mode Bool.true g = m / 2 := by
            by_cases ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g <;>
            by_cases hb : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
                st % ownRankHalfStride mode Bool.true g <;>
              simp [ha, hb] at h <;> omega
          rw [heq] at h hdm
          have hrem : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g := by
            by_cases ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g
            · exact ha
            · have hb : ¬ 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
                  st % ownRankHalfStride mode Bool.true g := by omega
              simp [ha, hb] at h; omega
          omega
      · have h1 : K * ownRankHalfStride mode Bool.true g ≤
            (st / ownRankHalfStride mode Bool.true g) * ownRankHalfStride mode Bool.true g :=
          Nat.mul_le_mul_right _ (by omega)
        have h2 : (m / 2 + 1) * ownRankHalfStride mode Bool.true g ≤
            K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hklt
        rw [Nat.add_mul, Nat.one_mul] at h2; omega
    · intro h
      by_cases hs : st / ownRankHalfStride mode Bool.true g < K
      · rw [if_pos hs]
        by_cases hlt : m / 2 < st / ownRankHalfStride mode Bool.true g
        · by_cases ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g <;>
          by_cases hb : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
              st % ownRankHalfStride mode Bool.true g <;>
            simp [ha, hb] <;> omega
        · have hge : m / 2 ≤ st / ownRankHalfStride mode Bool.true g := by
            by_contra hlt2
            have hle1 : (st / ownRankHalfStride mode Bool.true g + 1) * ownRankHalfStride mode Bool.true g ≤
                (m / 2) * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ (by omega)
            rw [Nat.add_mul, Nat.one_mul] at hle1; omega
          have heq : st / ownRankHalfStride mode Bool.true g = m / 2 := by omega
          rw [heq] at hdm ⊢
          have hrem : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g := by omega
          rw [if_pos hrem]
          by_cases hb : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
              st % ownRankHalfStride mode Bool.true g <;> simp [hb] <;> omega
      · rw [if_neg hs]; omega
  · simp only [hodd, ↓reduceIte]
    have hklt : m / 2 - 1 < K := by omega
    constructor
    · intro h
      by_cases hs : st / ownRankHalfStride mode Bool.true g < K
      · rw [if_pos hs] at h
        by_cases hlt : m / 2 - 1 < st / ownRankHalfStride mode Bool.true g
        · have hle1 : (m / 2 - 1 + 1) * ownRankHalfStride mode Bool.true g ≤
              (st / ownRankHalfStride mode Bool.true g) * ownRankHalfStride mode Bool.true g :=
            Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hle1; omega
        · have heq : st / ownRankHalfStride mode Bool.true g = m / 2 - 1 := by
            by_cases ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g <;>
            by_cases hb : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
                st % ownRankHalfStride mode Bool.true g <;>
              simp [ha, hb] at h <;> omega
          rw [heq] at h hdm
          have hrem : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
              st % ownRankHalfStride mode Bool.true g := by
            by_cases hb : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
                st % ownRankHalfStride mode Bool.true g
            · exact hb
            · by_cases ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g <;>
                simp [ha, hb] at h <;> omega
          omega
      · have h1 : K * ownRankHalfStride mode Bool.true g ≤
            (st / ownRankHalfStride mode Bool.true g) * ownRankHalfStride mode Bool.true g :=
          Nat.mul_le_mul_right _ (by omega)
        have h2 : (m / 2 - 1 + 1) * ownRankHalfStride mode Bool.true g ≤
            K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hklt
        rw [Nat.add_mul, Nat.one_mul] at h2; omega
    · intro h
      by_cases hs : st / ownRankHalfStride mode Bool.true g < K
      · rw [if_pos hs]
        by_cases hlt : m / 2 - 1 < st / ownRankHalfStride mode Bool.true g
        · by_cases ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g <;>
          by_cases hb : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
              st % ownRankHalfStride mode Bool.true g <;>
            simp [ha, hb] <;> omega
        · have hge : m / 2 - 1 ≤ st / ownRankHalfStride mode Bool.true g := by
            by_contra hlt2
            have hle1 : (st / ownRankHalfStride mode Bool.true g + 1) * ownRankHalfStride mode Bool.true g ≤
                (m / 2 - 1) * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ (by omega)
            rw [Nat.add_mul, Nat.one_mul] at hle1; omega
          have heq : st / ownRankHalfStride mode Bool.true g = m / 2 - 1 := by omega
          rw [heq] at hdm ⊢
          have hrem : 2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 ≤
              st % ownRankHalfStride mode Bool.true g := by omega
          have ha : 2 * zeroSteps mode g + 2 ≤ st % ownRankHalfStride mode Bool.true g := by omega
          rw [if_pos ha, if_pos hrem]; omega
      · rw [if_neg hs]; omega

private theorem ownStageArrivals_le (mode : FlagZeroMode) (g : D3Geom) (K st : Nat) :
    ownStageArrivals mode g K st ≤ 2 * K := by
  unfold ownStageArrivals; dsimp only; split_ifs <;> omega

private theorem ownStageArrivals_mono (mode : FlagZeroMode) (g : D3Geom) (K : Nat) {a b : Nat}
    (hab : a ≤ b) : ownStageArrivals mode g K a ≤ ownStageArrivals mode g K b := by
  have hle := ownStageArrivals_le mode g K a
  cases hm : ownStageArrivals mode g K a with
  | zero => exact Nat.zero_le _
  | succ m' =>
    have hm1 : 1 ≤ m' + 1 := by omega
    have hm2 : m' + 1 ≤ 2 * K := by omega
    rw [ownStageArrivals_ge_iff mode g K hm1 hm2 b]
    exact Nat.le_trans ((ownStageArrivals_ge_iff mode g K hm1 hm2 a).mp (by omega)) hab

private theorem ownStageArrivals_le_of_lt_roundArr (mode : FlagZeroMode) (g : D3Geom) (K : Nat)
    {m st : Nat} (hm1 : 1 ≤ m) (hm2 : m ≤ 2 * K) (hlt : st < roundArrSt mode g m) :
    ownStageArrivals mode g K st ≤ m - 1 := by
  by_contra hgt
  have hge : m ≤ ownStageArrivals mode g K st := by omega
  have := (ownStageArrivals_ge_iff mode g K hm1 hm2 st).mp hge
  omega

private theorem ownStageArrivals_at_openArr (mode : FlagZeroMode) (g : D3Geom) {K k : Nat}
    (hk : k < K) :
    ownStageArrivals mode g K (stOpenArr mode g k - 1) = 2 * k ∧
    ownStageArrivals mode g K (stOpenArr mode g k) = 2 * k + 1 := by
  have hH := ownRankHalfStride_eq mode g
  have hpos := ownRankHalfStride_pos mode Bool.true g
  have h1 : (k * ownRankHalfStride mode Bool.true g + (2 * zeroSteps mode g + 1)) /
      ownRankHalfStride mode Bool.true g = k := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have h2 : (k * ownRankHalfStride mode Bool.true g + (2 * zeroSteps mode g + 1)) %
      ownRankHalfStride mode Bool.true g = 2 * zeroSteps mode g + 1 := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  have h3 : (k * ownRankHalfStride mode Bool.true g + (2 * zeroSteps mode g + 2)) /
      ownRankHalfStride mode Bool.true g = k := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have h4 : (k * ownRankHalfStride mode Bool.true g + (2 * zeroSteps mode g + 2)) %
      ownRankHalfStride mode Bool.true g = 2 * zeroSteps mode g + 2 := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  constructor
  · have heq : stOpenArr mode g k - 1 =
        k * ownRankHalfStride mode Bool.true g + (2 * zeroSteps mode g + 1) := by
      unfold stOpenArr; omega
    rw [heq]; unfold ownStageArrivals; dsimp only; rw [h1, h2, if_pos hk]
    split_ifs <;> omega
  · have heq : stOpenArr mode g k =
        k * ownRankHalfStride mode Bool.true g + (2 * zeroSteps mode g + 2) := by
      unfold stOpenArr; omega
    rw [heq]; unfold ownStageArrivals; dsimp only; rw [h3, h4, if_pos hk]
    split_ifs <;> omega

private theorem ownStageArrivals_at_closeArr (mode : FlagZeroMode) (g : D3Geom) {K k : Nat}
    (hk : k < K) :
    ownStageArrivals mode g K (stCloseArr mode g k - 1) = 2 * k + 1 ∧
    ownStageArrivals mode g K (stCloseArr mode g k) = 2 * k + 2 := by
  have hH := ownRankHalfStride_eq mode g
  have hpos := ownRankHalfStride_pos mode Bool.true g
  have h1 : (k * ownRankHalfStride mode Bool.true g +
        (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 1)) /
      ownRankHalfStride mode Bool.true g = k := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have h2 : (k * ownRankHalfStride mode Bool.true g +
        (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 1)) %
      ownRankHalfStride mode Bool.true g =
      2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 1 := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  have h3 : (k * ownRankHalfStride mode Bool.true g +
        (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2)) /
      ownRankHalfStride mode Bool.true g = k := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have h4 : (k * ownRankHalfStride mode Bool.true g +
        (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2)) %
      ownRankHalfStride mode Bool.true g =
      2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2 := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  constructor
  · have heq : stCloseArr mode g k - 1 = k * ownRankHalfStride mode Bool.true g +
        (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 1) := by
      unfold stCloseArr; omega
    rw [heq]; unfold ownStageArrivals; dsimp only; rw [h1, h2, if_pos hk]
    split_ifs <;> omega
  · have heq : stCloseArr mode g k = k * ownRankHalfStride mode Bool.true g +
        (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2) := by
      unfold stCloseArr; omega
    rw [heq]; unfold ownStageArrivals; dsimp only; rw [h3, h4, if_pos hk]
    split_ifs <;> omega

private theorem ownStageArrivals_unchanged (mode : FlagZeroMode) (g : D3Geom) (K st : Nat)
    (hno : ∀ k, k < K → st + 1 ≠ stOpenArr mode g k ∧ st + 1 ≠ stCloseArr mode g k) :
    ownStageArrivals mode g K (st + 1) = ownStageArrivals mode g K st := by
  have hle := ownStageArrivals_mono mode g K (Nat.le_add_right st 1)
  by_contra hne
  have hlt : ownStageArrivals mode g K st < ownStageArrivals mode g K (st + 1) := by omega
  set m := ownStageArrivals mode g K (st + 1)
  have hm1 : 1 ≤ m := by omega
  have hm2 : m ≤ 2 * K := ownStageArrivals_le mode g K (st + 1)
  have hge : roundArrSt mode g m ≤ st + 1 := (ownStageArrivals_ge_iff mode g K hm1 hm2 (st + 1)).mp (Nat.le_refl _)
  have hnot : ¬ roundArrSt mode g m ≤ st := mt (ownStageArrivals_ge_iff mode g K hm1 hm2 st).mpr (by omega)
  have heq : st + 1 = roundArrSt mode g m := by omega
  unfold roundArrSt at heq
  split_ifs at heq with hodd
  · exact (hno (m / 2) (by omega)).1 heq
  · exact (hno (m / 2 - 1) (by omega)).2 heq

private theorem ownStageArrivals_zero (mode : FlagZeroMode) (g : D3Geom) (K : Nat) :
    ownStageArrivals mode g K 0 = 0 := by
  unfold ownStageArrivals
  have hpos := ownRankHalfStride_pos mode Bool.true g
  simp [Nat.zero_div, Nat.zero_mod]

private theorem sum_finRange_eq_zero {W : Nat} :
    ((List.finRange W).map (fun _ : Fin W => 0)).sum = 0 := by
  have aux : ∀ l : List (Fin W), (l.map (fun _ => 0)).sum = 0 := by
    intro l; induction l with | nil => rfl | cons _ t ih => simp only [List.map_cons, List.sum_cons, Nat.zero_add, ih]
  exact aux _

private theorem sum_finRange_update {W : Nat} (f : Fin W → Nat) (r : Fin W) (v : Nat) :
    ((List.finRange W).map (Function.update f r v)).sum + f r =
      ((List.finRange W).map f).sum + v := by
  have aux : ∀ (l : List (Fin W)), l.Nodup → r ∈ l →
      (l.map (Function.update f r v)).sum + f r = (l.map f).sum + v := by
    intro l hnd hmem
    induction l with
    | nil => cases hmem
    | cons a tl ih =>
      rw [List.nodup_cons] at hnd
      rcases List.mem_cons.mp hmem with hEq | htl
      · subst hEq
        have heq : tl.map (Function.update f r v) = tl.map f :=
          List.map_congr_left fun x hx =>
            Function.update_of_ne (fun (h : x = r) => hnd.1 (h ▸ hx)) v f
        simp only [List.map_cons, List.sum_cons, Function.update_self, heq]
        omega
      · have hne : a ≠ r := fun h => hnd.1 (h ▸ htl)
        have hrec := ih hnd.2 htl
        simp only [List.map_cons, List.sum_cons, Function.update_of_ne hne]
        omega
  exact aux (List.finRange W) (List.nodup_finRange W) (List.mem_finRange r)

private theorem sum_finRange_all_ge_of_le {W : Nat} (f : Fin W → Nat) (m : Nat)
    (hle : ∀ q : Fin W, f q ≤ m)
    (hsum : m * W ≤ ((List.finRange W).map f).sum) :
    ∀ q : Fin W, m ≤ f q := by
  have aux : ∀ (l : List (Fin W)),
      (l.map f).sum ≤ m * l.length ∧
      (∀ q ∈ l, f q < m → (l.map f).sum < m * l.length) := by
    intro l
    induction l with
    | nil => exact ⟨Nat.le_refl 0, fun _ h => nomatch h⟩
    | cons a tl ih =>
      obtain ⟨h1, h2⟩ := ih
      have ha := hle a
      refine ⟨by simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]; omega, ?_⟩
      intro q hq hqlt
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
      rcases List.mem_cons.mp hq with rfl | htl
      · omega
      · have := h2 q htl hqlt; omega
  intro q
  by_contra hlt
  have h1 := (aux (List.finRange W)).2 q (List.mem_finRange q) (by omega)
  rw [List.length_finRange] at h1
  omega

private theorem not_inFlight_of_tags {g : D3Geom} {K : Nat} {tags : List (OwnRankTag g K)}
    (p : Addr) : ¬ InFlight ((tags.map OwnRankTag.toOcc).filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have hzero : ((tags.map OwnRankTag.toOcc).filterMap Occurrence.event?).countP
      (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [List.mem_filterMap, List.mem_map] at hx
    rcases hx with ⟨_, ⟨tag, _, rfl⟩, hev⟩
    cases tag <;> simp [OwnRankTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv,
      sysZeroEm, sendCasHead, recvCasHead] at hev <;> rcases hev with ⟨_, rfl⟩ <;> simp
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

private theorem split_append_single {α : Type} {l pre post : List α} {x y : α}
    (h : l ++ [y] = pre ++ x :: post) :
    (pre = l ∧ x = y ∧ post = []) ∨
    (∃ post', post = post' ++ [y] ∧ l = pre ++ x :: post') := by
  cases post with
  | nil =>
    have h1 := List.append_inj_left' h rfl
    have h2 := List.append_inj_right' h rfl
    simp only [List.cons.injEq, and_true] at h2
    exact Or.inl ⟨h1.symm, h2.symm, rfl⟩
  | cons z zs =>
    obtain ⟨p, last, hp⟩ := list_exists_append_last (l := z :: zs) (by simp)
    have h' : l ++ [y] = (pre ++ x :: p) ++ [last] := by
      rw [h, hp]; simp [List.append_assoc]
    have h1 := List.append_inj_left' h' rfl
    have h2 := List.append_inj_right' h' rfl
    simp only [List.cons.injEq, and_true] at h2
    subst h2
    exact Or.inr ⟨p, hp, h1⟩

private theorem rosterDiscipline_append_nonBarrier {P : Type} {l : Launch P} {tr : Trace}
    (hr : RosterDiscipline l tr) (ae : Agent × Event)
    (hb : ∀ c, c.IsBarrier → ∀ b, ae.2.bump? = some b → b.counter ≠ c)
    (hw : ∀ c, c.IsBarrier → ∀ cmp n m, ae.2 ≠ .wait c cmp n m) :
    RosterDiscipline l (tr ++ [ae]) := by
  intro pre x post heq c hc
  rcases split_append_single heq with ⟨rfl, rfl, rfl⟩ | ⟨post', _, htr⟩
  · exact ⟨fun b hbm hbc => absurd hbc (hb c hc b hbm),
           fun cmp n m _ hwt _ => absurd hwt (hw c hc cmp n m)⟩
  · exact hr pre x post' htr c hc

private theorem rosterDiscipline_append_arrive (mode : FlagZeroMode) (reach : ShmemReach)
    (g : D3Geom) (K : Nat) (w : CellWrites) {tr : Trace} {r : Fin g.W}
    (hr : RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w) tr)
    (hprev : Trace.arrivals tr (ctaAgent r) peBarCounter = 0 ∨
      (ctaAgent r, peWaitEv (Trace.arrivals tr (ctaAgent r) peBarCounter * g.W)) ∈ tr) :
    RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      (tr ++ [(ctaAgent r, peArriveEv)]) := by
  intro pre x post heq c hc
  rcases split_append_single heq with ⟨rfl, rfl, rfl⟩ | ⟨post', _, htr⟩
  · constructor
    · intro b hbm hbc
      simp only [peArriveEv, Event.bump?, Option.some.injEq] at hbm
      subst hbm; subst hbc
      refine ⟨peRoster g.W, .shmem .release, by simp [d3ReuseOwnRankLaunch],
        peRoster_nodup g.W, rfl, mem_peRoster_iff.mpr ⟨r, rfl⟩, rfl, ?_⟩
      rcases hprev with h0 | hmem
      · exact Or.inl h0
      · exact Or.inr ⟨.shmem .acquire, by rw [peRoster_length]; exact hmem⟩
    · intro _ _ _ _ hwt _; simp [peArriveEv] at hwt
  · exact hr pre x post' htr c hc

private theorem rosterDiscipline_append_wait (mode : FlagZeroMode) (reach : ShmemReach)
    (g : D3Geom) (K : Nat) (w : CellWrites) {tr : Trace} {r : Fin g.W} {k : Nat}
    (hr : RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w) tr)
    (hpos : 0 < k)
    (harr : Trace.arrivals tr (ctaAgent r) peBarCounter = k) :
    RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      (tr ++ [(ctaAgent r, peWaitEv (k * g.W))]) := by
  intro pre x post heq c hc
  rcases split_append_single heq with ⟨rfl, rfl, rfl⟩ | ⟨post', _, htr⟩
  · constructor
    · intro _ hbm _; simp [peWaitEv, Event.bump?] at hbm
    · intro cmp n m members hwt hrost
      simp only [peWaitEv, Event.wait.injEq] at hwt
      rcases hwt with ⟨rfl, rfl, rfl, rfl⟩
      simp only [d3ReuseOwnRankLaunch, ↓reduceIte, Option.some.injEq] at hrost
      subst hrost
      refine ⟨mem_peRoster_iff.mpr ⟨r, rfl⟩, rfl, by rw [harr]; omega, by rw [harr, peRoster_length]⟩
  · exact hr pre x post' htr c hc

/-! ### Modular `OwnRankInv` step builders (`mkStepInv1`, `mkStepInv2`) -/

private theorem cursorAtStage_even (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (r : Fin g.W)
    {st pc : Nat} (h : cursorAtStage mode g K r st = some (.ready pc)) :
    st ≤ 2 * (K * ownRankStride mode Bool.true g) ∧ st % 2 = 0 ∧ pc = st / 2 := by
  unfold cursorAtStage at h; dsimp only at h
  by_cases hlt : st < 2 * (K * ownRankStride mode Bool.true g)
  · rw [if_pos hlt] at h
    by_cases hev : st % 2 = 0
    · rw [if_pos hev] at h; cases h; exact ⟨by omega, hev, rfl⟩
    · rw [if_neg hev] at h
      have hdiv : st / 2 < K * ownRankStride mode Bool.true g := by omega
      unfold rankProgramOwnRank at h; dsimp only at h; rw [if_pos hdiv] at h
      split_ifs at h with h0 <;> try (simp [Next.cursor] at h)
      cases mode with
      | noZero => simp [zeroSteps] at h0
      | sysAtomicZero | plainZero => simp at h
  · rw [if_neg hlt] at h
    by_cases heq : st = 2 * (K * ownRankStride mode Bool.true g)
    · rw [if_pos heq] at h; cases h
      exact ⟨by omega, by omega, by omega⟩
    · rw [if_neg heq] at h; cases h

private theorem cursorAtStage_odd (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (r : Fin g.W)
    {st : Nat} {hd : Emission} {tl : List Emission} {kCont : List (Option MemCell) → Nat}
    (h : cursorAtStage mode g K r st = some (.waiting hd tl kCont)) :
    st < 2 * (K * ownRankStride mode Bool.true g) ∧ st % 2 = 1 ∧
      (rankProgramOwnRank mode Bool.true g K r).next (st / 2) (DistState.single default) =
        .emitGroup hd tl kCont := by
  unfold cursorAtStage at h; dsimp only at h
  by_cases hlt : st < 2 * (K * ownRankStride mode Bool.true g)
  · rw [if_pos hlt] at h
    by_cases hev : st % 2 = 0
    · rw [if_pos hev] at h; cases h
    · rw [if_neg hev] at h
      cases hnx : (rankProgramOwnRank mode Bool.true g K r).next (st / 2) (DistState.single default) with
      | finish => rw [hnx] at h; cases h
      | emitGroup h' t' k' =>
        rw [hnx] at h; simp [Next.cursor] at h
        rcases h with ⟨rfl, rfl, rfl⟩
        exact ⟨hlt, by omega, rfl⟩
  · rw [if_neg hlt] at h
    by_cases heq : st = 2 * (K * ownRankStride mode Bool.true g) <;> simp [heq] at h

private theorem getElem_append_one {α : Type} (xs : List α) (a : α)
    (h : xs.length < (xs ++ [a]).length) : (xs ++ [a])[xs.length]'h = a := by
  simp

/-- Single-tag step builder for `OwnRankInv`: advances rank `r` from `inv.stage r` to `inv.stage r + 1`
and appends `[newTag]`. All structural history invariants (`stage_le`, `tag_stage`, `tag_mono`,
`tag_unique`, `has_tag`) are proved once here. -/
private def mkStepInv1 {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom} {K : Nat}
    {w : CellWrites} {σ : DistState} {c c' : Config Nat}
    (inv : OwnRankInv mode reach g K w σ c) (r : Fin g.W)
    (newTag : OwnRankTag g K)
    (hst : inv.stage r < 2 * (K * ownRankStride mode Bool.true g) + 1)
    (hrk : newTag.rankOf = r)
    (hsa : newTag.stageAfter mode = inv.stage r + 1)
    (hmode_new : ∀ r' k' hk' lp', newTag = .zeroFlag r' k' hk' lp' → mode = .sysAtomicZero)
    (huniq_mile : ∀ tag : OwnRankTag g K, tag.IsMilestone mode →
      tag.rankOf = r → tag.stageAfter mode = inv.stage r + 1 → tag = newTag)
    (hpc_rank : ∀ q, c'.pc (ctaAgent q) =
      cursorAtStage mode g K q (Function.update inv.stage r (inv.stage r + 1) q))
    (hpc_other : ∀ a, a ∉ peRoster g.W → c'.pc a = none)
    (hpending : c'.pending = [])
    (hhist : c'.history = c.history ++ [newTag.toOcc])
    (harr : ∀ q, Trace.arrivals c'.trace (ctaAgent q) peBarCounter =
      ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q))
    (hbar : Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount
        c'.trace peBarCounter =
      ((List.finRange g.W).map
        (fun q => ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q))).sum)
    (hphase : ∀ m, 1 ≤ m → m ≤ 2 * K →
      (∃ q, roundWaitSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q) →
      ∀ q, roundArrSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q)
    (harr_lt_wait : ∀ i (hi : i < inv.tags.length) k (hk : k < K) r₁ r₂,
      ((newTag = .openArr r₁ k hk ∧ inv.tags[i] = .openWait r₂ k hk) ∨
       (newTag = .closeArr r₁ k hk ∧ inv.tags[i] = .closeWait r₂ k hk)) → False)
    (hk11_ord : ∀ d k (_hk : k < K) (lp : Fin g.localWorldSize),
      stRecvFired mode g k lp ≤ Function.update inv.stage r (inv.stage r + 1) d →
      stSendFired mode g k (g.localRankOf d) ≤
        Function.update inv.stage r (inv.stage r + 1) (g.peerOf d lp))
    (hsend_not_new : ∀ i (hi : i < inv.tags.length) d k (hk : k < K) (lp : Fin g.localWorldSize),
      newTag = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) →
      inv.tags[i] = .recvWait d k hk lp → False)
    (hwait_not_new : ∀ i (hi : i < inv.tags.length) d k (hk : k < K) (lp : Fin g.localWorldSize),
      newTag = .recvWait d k hk lp → inv.tags[i] = .recvBump d k hk lp → False)
    (hflag : ∀ d lp, c'.mem.cell (g.flagCell d lp) =
      expectedFlagCellOR mode g K σ (Function.update inv.stage r (inv.stage r + 1)) d lp)
    (hpay : ∀ q k, k < K →
      stPreWrite mode g k ≤ Function.update inv.stage r (inv.stage r + 1) q →
      (k + 1 < K → Function.update inv.stage r (inv.stage r + 1) q < stPreWrite mode g (k + 1)) →
      c'.mem.cell (payloadCell q) = .of .nat (g.payloadVal q k))
    (hobs : ∀ q t k, k < K →
      stPostRead mode g k ≤ Function.update inv.stage r (inv.stage r + 1) q →
      c'.mem.cell (g.obsCell q t k) = .of .nat (g.payloadVal (g.peerOf q t) k))
    (hext : ∀ q,
      (∀ (r' : Fin g.W) (lp : Fin g.localWorldSize), q ≠ g.flagCell r' lp) →
      (∀ r' : Fin g.W, q ≠ payloadCell r') →
      (∀ (r' : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K → q ≠ g.obsCell r' t k) →
      c'.mem.cell q = σ.cell q)
    (hrost : RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w) c'.trace) :
    OwnRankInv mode reach g K w σ c' where
  stage := Function.update inv.stage r (inv.stage r + 1)
  stage_le q := by
    by_cases hq : q = r
    · subst hq; simp; omega
    · simp [Function.update_of_ne hq]; exact inv.stage_le q
  pc_rank := hpc_rank
  pc_other := hpc_other
  pending_empty := hpending
  tags := inv.tags ++ [newTag]
  tags_eq := by rw [hhist, inv.tags_eq, List.map_append]; rfl
  tag_stage i hi := by
    simp only [List.length_append, List.length_singleton] at hi
    by_cases hlt : i < inv.tags.length
    · rw [List.getElem_append_left hlt]
      have h1 := inv.tag_stage i hlt
      by_cases hq : (inv.tags[i]).rankOf = r
      · rw [hq, Function.update_self]; rw [hq] at h1; omega
      · rw [Function.update_of_ne hq]; exact h1
    · have heq : i = inv.tags.length := by omega
      subst heq
      rw [getElem_append_one, hrk, Function.update_self, hsa]
  tag_mono i j hi hj hij hrk_eq := by
    simp only [List.length_append, List.length_singleton] at hi hj
    by_cases hjlt : j < inv.tags.length
    · have hilt : i < inv.tags.length := by omega
      rw [List.getElem_append_left hilt, List.getElem_append_left hjlt] at hrk_eq ⊢
      exact inv.tag_mono i j hilt hjlt hij hrk_eq
    · have hj_eq : j = inv.tags.length := by omega
      have hilt : i < inv.tags.length := by omega
      subst hj_eq
      simp only [List.getElem_append_left hilt,
        List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at hrk_eq ⊢
      have h1 := inv.tag_stage i hilt
      rw [hrk_eq, hrk] at h1; rw [hsa]; omega
  tag_mode i hi := by
    simp only [List.length_append, List.length_singleton] at hi
    by_cases hilt : i < inv.tags.length
    · rw [List.getElem_append_left hilt]; exact inv.tag_mode i hilt
    · have heq : i = inv.tags.length := by omega
      subst heq
      simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero]
      exact hmode_new
  has_tag tag hmile hle := by
    by_cases hq : tag.rankOf = r
    · rw [hq, Function.update_self] at hle
      by_cases hold : tag.stageAfter mode ≤ inv.stage r
      · obtain ⟨i, hi⟩ := inv.has_tag tag hmile (hq ▸ hold)
        have hilt : i < inv.tags.length := by
          by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi; cases hi
        exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
      · have heq := huniq_mile tag hmile hq (by omega)
        subst heq
        exact ⟨inv.tags.length, by simp⟩
    · rw [Function.update_of_ne hq] at hle
      obtain ⟨i, hi⟩ := inv.has_tag tag hmile hle
      have hilt : i < inv.tags.length := by
        by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi; cases hi
      exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
  tag_unique i j hi hj heq := by
    simp only [List.length_append, List.length_singleton] at hi hj
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [List.getElem_append_left hilt, List.getElem_append_left hjlt] at heq
      exact inv.tag_unique i j hilt hjlt heq
    · have hj_eq : j = inv.tags.length := by omega
      subst hj_eq
      simp only [List.getElem_append_left hilt,
        List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at heq
      have h1 := inv.tag_stage i hilt
      rw [heq, hrk, hsa] at h1; omega
    · have hi_eq : i = inv.tags.length := by omega
      subst hi_eq
      simp only [List.getElem_append_left hjlt,
        List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at heq
      have h1 := inv.tag_stage j hjlt
      rw [← heq, hrk, hsa] at h1; omega
    · omega
  arrivals_eq := harr
  bar_count := hbar
  phase_lock := hphase
  round_arr_lt_wait i j hi hj k hk r₁ r₂ hdisj := by
    simp only [List.length_append, List.length_singleton] at hi hj
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · simp only [List.getElem_append_left hilt, List.getElem_append_left hjlt] at hdisj
      exact inv.round_arr_lt_wait i j hilt hjlt k hk r₁ r₂ hdisj
    · omega
    · have hi_eq : i = inv.tags.length := by omega
      subst hi_eq
      simp only [List.getElem_append_left hjlt,
        List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at hdisj
      exact False.elim (harr_lt_wait j hjlt k hk r₁ r₂ hdisj)
    · have hi_eq : i = inv.tags.length := by omega
      have hj_eq : j = inv.tags.length := by omega
      subst hi_eq; subst hj_eq
      simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at hdisj
      rcases hdisj with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1] at h2 <;> cases h2
  k11_order := hk11_ord
  k11_send_lt_recv i j hi hj d k hk lp h1 h2 := by
    simp only [List.length_append, List.length_singleton] at hi hj
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [List.getElem_append_left hilt] at h1; rw [List.getElem_append_left hjlt] at h2
      exact inv.k11_send_lt_recv i j hilt hjlt d k hk lp h1 h2
    · omega
    · have hi_eq : i = inv.tags.length := by omega
      subst hi_eq
      simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at h1
      rw [List.getElem_append_left hjlt] at h2
      exact False.elim (hsend_not_new j hjlt d k hk lp h1 h2)
    · have hi_eq : i = inv.tags.length := by omega
      have hj_eq : j = inv.tags.length := by omega
      subst hi_eq; subst hj_eq
      simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at h1 h2
      rw [h1] at h2; cases h2
  recvWait_lt_recvBump i j hi hj d k hk lp h1 h2 := by
    simp only [List.length_append, List.length_singleton] at hi hj
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [List.getElem_append_left hilt] at h1; rw [List.getElem_append_left hjlt] at h2
      exact inv.recvWait_lt_recvBump i j hilt hjlt d k hk lp h1 h2
    · omega
    · have hi_eq : i = inv.tags.length := by omega
      subst hi_eq
      simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at h1
      rw [List.getElem_append_left hjlt] at h2
      exact False.elim (hwait_not_new j hjlt d k hk lp h1 h2)
    · have hi_eq : i = inv.tags.length := by omega
      have hj_eq : j = inv.tags.length := by omega
      subst hi_eq; subst hj_eq
      simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at h1 h2
      rw [h1] at h2; cases h2
  flag_mem := hflag
  payload_mem := hpay
  obs_mem := hobs
  exterior_mem := hext
  roster_ok := hrost

private theorem getElem_append_two_0 {α : Type} (xs : List α) (a b : α)
    (h : xs.length < (xs ++ [a, b]).length) : (xs ++ [a, b])[xs.length]'h = a := by
  simp

private theorem getElem_append_two_1 {α : Type} (xs : List α) (a b : α)
    (h : xs.length + 1 < (xs ++ [a, b]).length) : (xs ++ [a, b])[xs.length + 1]'h = b := by
  rw [List.getElem_append_right (by omega)]
  have hsub : xs.length + 1 - xs.length = 1 := by omega
  simp [hsub]

/-- Two-tag step builder for `OwnRankInv` (used for K11 `sendCas` and `recvCas` groups):
advances rank `r` from `inv.stage r` to `inv.stage r + 1` and appends `[t1, t2]`. -/
private def mkStepInv2 {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom} {K : Nat}
    {w : CellWrites} {σ : DistState} {c c' : Config Nat}
    (inv : OwnRankInv mode reach g K w σ c) (r : Fin g.W)
    (t1 t2 : OwnRankTag g K)
    (hst : inv.stage r < 2 * (K * ownRankStride mode Bool.true g) + 1)
    (hne12 : t1 ≠ t2)
    (hrk1 : t1.rankOf = r) (hrk2 : t2.rankOf = r)
    (hsa1 : t1.stageAfter mode = inv.stage r + 1) (hsa2 : t2.stageAfter mode = inv.stage r + 1)
    (hnot_zero1 : ∀ r' k' hk' lp', t1 ≠ .zeroFlag r' k' hk' lp')
    (hnot_zero2 : ∀ r' k' hk' lp', t2 ≠ .zeroFlag r' k' hk' lp')
    (hnot_bar1 : ∀ r' k' hk', t1 ≠ .openArr r' k' hk' ∧ t1 ≠ .closeArr r' k' hk')
    (hnot_bar2 : ∀ r' k' hk', t2 ≠ .openArr r' k' hk' ∧ t2 ≠ .closeArr r' k' hk')
    (huniq_mile : ∀ tag : OwnRankTag g K, tag.IsMilestone mode →
      tag.rankOf = r → tag.stageAfter mode = inv.stage r + 1 → tag = t1 ∨ tag = t2)
    (hpc_rank : ∀ q, c'.pc (ctaAgent q) =
      cursorAtStage mode g K q (Function.update inv.stage r (inv.stage r + 1) q))
    (hpc_other : ∀ a, a ∉ peRoster g.W → c'.pc a = none)
    (hpending : c'.pending = [])
    (hhist : c'.history = c.history ++ [t1.toOcc, t2.toOcc])
    (harr : ∀ q, Trace.arrivals c'.trace (ctaAgent q) peBarCounter =
      ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q))
    (hbar : Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount
        c'.trace peBarCounter =
      ((List.finRange g.W).map
        (fun q => ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q))).sum)
    (hphase : ∀ m, 1 ≤ m → m ≤ 2 * K →
      (∃ q, roundWaitSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q) →
      ∀ q, roundArrSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q)
    (hk11_ord : ∀ d k (_hk : k < K) (lp : Fin g.localWorldSize),
      stRecvFired mode g k lp ≤ Function.update inv.stage r (inv.stage r + 1) d →
      stSendFired mode g k (g.localRankOf d) ≤
        Function.update inv.stage r (inv.stage r + 1) (g.peerOf d lp))
    (hsend_lt_recv : ∀ d k (hk : k < K) (lp : Fin g.localWorldSize),
      (∀ i (hi : i < inv.tags.length),
        (t1 = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) ∨
         t2 = .sendBump (g.peerOf d lp) k hk (g.localRankOf d)) →
        inv.tags[i] = .recvWait d k hk lp → False) ∧
      (t1 = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) → t2 ≠ .recvWait d k hk lp) ∧
      (t2 = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) → t1 ≠ .recvWait d k hk lp) ∧
      (t1 = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) → t1 ≠ .recvWait d k hk lp) ∧
      (t2 = .sendBump (g.peerOf d lp) k hk (g.localRankOf d) → t2 ≠ .recvWait d k hk lp))
    (hwait_lt_bump : ∀ d k (hk : k < K) (lp : Fin g.localWorldSize),
      (∀ i (hi : i < inv.tags.length),
        (t1 = .recvWait d k hk lp ∨ t2 = .recvWait d k hk lp) →
        inv.tags[i] = .recvBump d k hk lp → False) ∧
      (t2 = .recvWait d k hk lp → t1 ≠ .recvBump d k hk lp))
    (hflag : ∀ d lp, c'.mem.cell (g.flagCell d lp) =
      expectedFlagCellOR mode g K σ (Function.update inv.stage r (inv.stage r + 1)) d lp)
    (hpay : ∀ q k, k < K →
      stPreWrite mode g k ≤ Function.update inv.stage r (inv.stage r + 1) q →
      (k + 1 < K → Function.update inv.stage r (inv.stage r + 1) q < stPreWrite mode g (k + 1)) →
      c'.mem.cell (payloadCell q) = .of .nat (g.payloadVal q k))
    (hobs : ∀ q t k, k < K →
      stPostRead mode g k ≤ Function.update inv.stage r (inv.stage r + 1) q →
      c'.mem.cell (g.obsCell q t k) = .of .nat (g.payloadVal (g.peerOf q t) k))
    (hext : ∀ q,
      (∀ (r' : Fin g.W) (lp : Fin g.localWorldSize), q ≠ g.flagCell r' lp) →
      (∀ r' : Fin g.W, q ≠ payloadCell r') →
      (∀ (r' : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K → q ≠ g.obsCell r' t k) →
      c'.mem.cell q = σ.cell q)
    (hrost : RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w) c'.trace) :
    OwnRankInv mode reach g K w σ c' where
  stage := Function.update inv.stage r (inv.stage r + 1)
  stage_le q := by
    by_cases hq : q = r
    · subst hq; simp; omega
    · simp [Function.update_of_ne hq]; exact inv.stage_le q
  pc_rank := hpc_rank
  pc_other := hpc_other
  pending_empty := hpending
  tags := inv.tags ++ [t1, t2]
  tags_eq := by rw [hhist, inv.tags_eq, List.map_append]; rfl
  tag_stage i hi := by
    simp only [List.length_append, List.length_cons, List.length_nil] at hi
    by_cases hlt : i < inv.tags.length
    · rw [List.getElem_append_left hlt]
      have h1 := inv.tag_stage i hlt
      by_cases hq : (inv.tags[i]).rankOf = r
      · rw [hq, Function.update_self]; rw [hq] at h1; omega
      · rw [Function.update_of_ne hq]; exact h1
    · by_cases hi1 : i = inv.tags.length
      · subst hi1
        rw [getElem_append_two_0, hrk1, Function.update_self, hsa1]
      · have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2
        rw [getElem_append_two_1, hrk2, Function.update_self, hsa2]
  tag_mono i j hi hj hij hrk_eq := by
    simp only [List.length_append, List.length_cons, List.length_nil] at hi hj
    by_cases hjlt : j < inv.tags.length
    · have hilt : i < inv.tags.length := by omega
      rw [List.getElem_append_left hilt, List.getElem_append_left hjlt] at hrk_eq ⊢
      exact inv.tag_mono i j hilt hjlt hij hrk_eq
    · by_cases hilt : i < inv.tags.length
      · have h1 := inv.tag_stage i hilt
        by_cases hj1 : j = inv.tags.length
        · subst hj1
          simp only [List.getElem_append_left hilt,
            List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero] at hrk_eq ⊢
          rw [hrk_eq, hrk1] at h1; rw [hsa1]; omega
        · have hj2 : j = inv.tags.length + 1 := by omega
          subst hj2
          have hsub : inv.tags.length + 1 - inv.tags.length = 1 := by omega
          simp only [List.getElem_append_left hilt,
            List.getElem_append_right (by omega : inv.tags.length ≤ inv.tags.length + 1),
            hsub, List.getElem_cons_succ, List.getElem_cons_zero] at hrk_eq ⊢
          rw [hrk_eq, hrk2] at h1; rw [hsa2]; omega
      · have hi1 : i = inv.tags.length := by omega
        have hj2 : j = inv.tags.length + 1 := by omega
        subst hi1; subst hj2
        have hsub : inv.tags.length + 1 - inv.tags.length = 1 := by omega
        simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self,
          List.getElem_append_right (by omega : inv.tags.length ≤ inv.tags.length + 1),
          hsub, List.getElem_cons_succ, List.getElem_cons_zero]
        rw [hsa1, hsa2]
  tag_mode i hi := by
    simp only [List.length_append, List.length_cons, List.length_nil] at hi
    by_cases hilt : i < inv.tags.length
    · rw [List.getElem_append_left hilt]; exact inv.tag_mode i hilt
    · by_cases hi1 : i = inv.tags.length
      · subst hi1
        simp only [List.getElem_append_right (Nat.le_refl _), Nat.sub_self, List.getElem_cons_zero]
        intro r' k' hk' lp' h; exact absurd h (hnot_zero1 r' k' hk' lp')
      · have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2
        have hsub : inv.tags.length + 1 - inv.tags.length = 1 := by omega
        simp only [List.getElem_append_right (by omega : inv.tags.length ≤ inv.tags.length + 1),
          hsub, List.getElem_cons_succ, List.getElem_cons_zero]
        intro r' k' hk' lp' h; exact absurd h (hnot_zero2 r' k' hk' lp')
  has_tag tag hmile hle := by
    by_cases hq : tag.rankOf = r
    · rw [hq, Function.update_self] at hle
      by_cases hold : tag.stageAfter mode ≤ inv.stage r
      · obtain ⟨i, hi⟩ := inv.has_tag tag hmile (hq ▸ hold)
        have hilt : i < inv.tags.length := by
          by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi; cases hi
        exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
      · rcases huniq_mile tag hmile hq (by omega) with rfl | rfl
        · exact ⟨inv.tags.length, by simp⟩
        · exact ⟨inv.tags.length + 1, by
            rw [List.getElem?_append_right (by omega)]
            have hsub : inv.tags.length + 1 - inv.tags.length = 1 := by omega
            simp [hsub]⟩
    · rw [Function.update_of_ne hq] at hle
      obtain ⟨i, hi⟩ := inv.has_tag tag hmile hle
      have hilt : i < inv.tags.length := by
        by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi; cases hi
      exact ⟨i, by rw [List.getElem?_append_left hilt]; exact hi⟩
  tag_unique i j hi hj heq := by
    have hi' : i < inv.tags.length + 2 := by simp at hi; omega
    have hj' : j < inv.tags.length + 2 := by simp at hj; omega
    by_cases hilt : i < inv.tags.length <;> by_cases hjlt : j < inv.tags.length
    · rw [List.getElem_append_left hilt, List.getElem_append_left hjlt] at heq
      exact inv.tag_unique i j hilt hjlt heq
    · rw [List.getElem_append_left hilt] at heq
      have h1 := inv.tag_stage i hilt
      by_cases hj1 : j = inv.tags.length
      · subst hj1; rw [getElem_append_two_0] at heq; rw [heq, hrk1, hsa1] at h1; omega
      · have hj2 : j = inv.tags.length + 1 := by omega
        subst hj2; rw [getElem_append_two_1] at heq; rw [heq, hrk2, hsa2] at h1; omega
    · rw [List.getElem_append_left hjlt] at heq
      have h1 := inv.tag_stage j hjlt
      by_cases hi1 : i = inv.tags.length
      · subst hi1; rw [getElem_append_two_0] at heq; rw [← heq, hrk1, hsa1] at h1; omega
      · have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2; rw [getElem_append_two_1] at heq; rw [← heq, hrk2, hsa2] at h1; omega
    · by_cases hi1 : i = inv.tags.length <;> by_cases hj1 : j = inv.tags.length
      · omega
      · subst hi1; have hj2 : j = inv.tags.length + 1 := by omega
        subst hj2; rw [getElem_append_two_0, getElem_append_two_1] at heq; exact absurd heq hne12
      · subst hj1; have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2; rw [getElem_append_two_1, getElem_append_two_0] at heq; exact absurd heq.symm hne12
      · omega
  arrivals_eq := harr
  bar_count := hbar
  phase_lock := hphase
  round_arr_lt_wait i j hi hj k hk r₁ r₂ hdisj := by
    have hi' : i < inv.tags.length + 2 := by simp at hi; omega
    have hj' : j < inv.tags.length + 2 := by simp at hj; omega
    by_cases hilt : i < inv.tags.length
    · by_cases hjlt : j < inv.tags.length
      · simp only [List.getElem_append_left hilt, List.getElem_append_left hjlt] at hdisj
        exact inv.round_arr_lt_wait i j hilt hjlt k hk r₁ r₂ hdisj
      · omega
    · exfalso
      by_cases hi1 : i = inv.tags.length
      · subst hi1; rw [getElem_append_two_0] at hdisj
        rcases hdisj with ⟨h1, _⟩ | ⟨h1, _⟩
        · exact (hnot_bar1 r₁ k hk).1 h1
        · exact (hnot_bar1 r₁ k hk).2 h1
      · have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2; rw [getElem_append_two_1] at hdisj
        rcases hdisj with ⟨h1, _⟩ | ⟨h1, _⟩
        · exact (hnot_bar2 r₁ k hk).1 h1
        · exact (hnot_bar2 r₁ k hk).2 h1
  k11_order := hk11_ord
  k11_send_lt_recv i j hi hj d k hk lp h1 h2 := by
    have hi' : i < inv.tags.length + 2 := by simp at hi; omega
    have hj' : j < inv.tags.length + 2 := by simp at hj; omega
    obtain ⟨hno_old, h12, h21, h11, h22⟩ := hsend_lt_recv d k hk lp
    by_cases hilt : i < inv.tags.length
    · by_cases hjlt : j < inv.tags.length
      · rw [List.getElem_append_left hilt] at h1; rw [List.getElem_append_left hjlt] at h2
        exact inv.k11_send_lt_recv i j hilt hjlt d k hk lp h1 h2
      · omega
    · exfalso
      by_cases hi1 : i = inv.tags.length
      · subst hi1; rw [getElem_append_two_0] at h1
        by_cases hjlt : j < inv.tags.length
        · rw [List.getElem_append_left hjlt] at h2; exact hno_old j hjlt (Or.inl h1) h2
        · by_cases hj1 : j = inv.tags.length
          · subst hj1; rw [getElem_append_two_0] at h2; exact h11 h1 h2
          · have hj2 : j = inv.tags.length + 1 := by omega
            subst hj2; rw [getElem_append_two_1] at h2; exact h12 h1 h2
      · have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2; rw [getElem_append_two_1] at h1
        by_cases hjlt : j < inv.tags.length
        · rw [List.getElem_append_left hjlt] at h2; exact hno_old j hjlt (Or.inr h1) h2
        · by_cases hj1 : j = inv.tags.length
          · subst hj1; rw [getElem_append_two_0] at h2; exact h21 h1 h2
          · have hj2 : j = inv.tags.length + 1 := by omega
            subst hj2; rw [getElem_append_two_1] at h2; exact h22 h1 h2
  recvWait_lt_recvBump i j hi hj d k hk lp h1 h2 := by
    have hi' : i < inv.tags.length + 2 := by simp at hi; omega
    have hj' : j < inv.tags.length + 2 := by simp at hj; omega
    obtain ⟨hno_old, h21⟩ := hwait_lt_bump d k hk lp
    by_cases hilt : i < inv.tags.length
    · by_cases hjlt : j < inv.tags.length
      · rw [List.getElem_append_left hilt] at h1; rw [List.getElem_append_left hjlt] at h2
        exact inv.recvWait_lt_recvBump i j hilt hjlt d k hk lp h1 h2
      · omega
    · by_cases hi1 : i = inv.tags.length
      · subst hi1; rw [getElem_append_two_0] at h1
        by_cases hjlt : j < inv.tags.length
        · rw [List.getElem_append_left hjlt] at h2; exact absurd h2 (hno_old j hjlt (Or.inl h1))
        · by_cases hj1 : j = inv.tags.length
          · subst hj1; rw [getElem_append_two_0] at h2; rw [h1] at h2; cases h2
          · omega
      · exfalso
        have hi2 : i = inv.tags.length + 1 := by omega
        subst hi2; rw [getElem_append_two_1] at h1
        by_cases hjlt : j < inv.tags.length
        · rw [List.getElem_append_left hjlt] at h2; exact hno_old j hjlt (Or.inr h1) h2
        · by_cases hj1 : j = inv.tags.length
          · subst hj1; rw [getElem_append_two_0] at h2; exact h21 h1 h2
          · have hj2 : j = inv.tags.length + 1 := by omega
            subst hj2; rw [getElem_append_two_1] at h2; rw [h1] at h2; cases h2
  flag_mem := hflag
  payload_mem := hpay
  obs_mem := hobs
  exterior_mem := hext
  roster_ok := hrost

/-! ### Initial invariant, step preservation, and run invariant -/

private theorem mul_halfStride_even (mode : FlagZeroMode) (g : D3Geom) (k : Nat) :
    (k * ownRankHalfStride mode Bool.true g) % 2 = 0 := by
  unfold ownRankHalfStride; rw [← Nat.mul_left_comm]; omega

private theorem tag_stageAfter_odd_iff {mode : FlagZeroMode} {g : D3Geom} {K : Nat}
    (tag : OwnRankTag g K) (hmile : tag.IsMilestone mode) :
    tag.stageAfter mode % 2 = 1 ↔
      (∃ r k hk, tag = .preWrite r k hk) ∨ (∃ r k hk, tag = .postRead r k hk) := by
  cases tag with
  | preWrite r k hk =>
    have hev := mul_halfStride_even mode g k
    exact ⟨fun _ => Or.inl ⟨r, k, hk, rfl⟩, fun _ => by
      dsimp only [OwnRankTag.stageAfter, stPreWrite]; omega⟩
  | postRead r k hk =>
    have hev := mul_halfStride_even mode g k
    exact ⟨fun _ => Or.inr ⟨r, k, hk, rfl⟩, fun _ => by
      dsimp only [OwnRankTag.stageAfter, stPostRead]; omega⟩
  | idle _ _ => exact False.elim hmile
  | zeroFlag _ k _ _ | openArr _ k _ | openWait _ k _ | sendWait _ k _ _ | sendBump _ k _ _
  | recvWait _ k _ _ | recvBump _ k _ _ | closeArr _ k _ | closeWait _ k _ =>
    have hev := mul_halfStride_even mode g k
    have hev1 := mul_halfStride_even mode g (k + 1)
    constructor
    · intro hodd
      dsimp only [OwnRankTag.stageAfter, stOpenArr, stOpenWait, stSendFired, stRecvFired,
        stCloseArr, stCloseWait] at hodd
      omega
    · rintro (⟨_, _, _, h⟩ | ⟨_, _, _, h⟩) <;> cases h

private theorem stage_div_mod_of_pc {mode : FlagZeroMode} {g : D3Geom} {K pc : Nat}
    (h : pc < K * ownRankStride mode Bool.true g) :
    let S := ownRankStride mode Bool.true g
    let H := ownRankHalfStride mode Bool.true g
    2 * pc = (pc / S) * H + 2 * (pc % S) ∧ pc / S < K ∧ pc % S < S := by
  have hS := ownRankStride_pos mode Bool.true g
  have hdm : (pc / ownRankStride mode Bool.true g) * ownRankStride mode Bool.true g +
      pc % ownRankStride mode Bool.true g = pc := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod pc _
  have hlt : pc / ownRankStride mode Bool.true g < K := by
    by_contra hge
    have h1 : K * ownRankStride mode Bool.true g ≤
        (pc / ownRankStride mode Bool.true g) * ownRankStride mode Bool.true g :=
      Nat.mul_le_mul_right _ (by omega)
    omega
  refine ⟨?_, hlt, Nat.mod_lt pc hS⟩
  unfold ownRankHalfStride
  have h1 : 2 * ((pc / ownRankStride mode Bool.true g) * ownRankStride mode Bool.true g) =
      (pc / ownRankStride mode Bool.true g) * (2 * ownRankStride mode Bool.true g) := by
    rw [Nat.mul_left_comm]
  omega

private theorem milestone_eq_of_stageAfter_eq {mode : FlagZeroMode} {g : D3Geom} {K : Nat}
    {tag : OwnRankTag g K} (hmile : tag.IsMilestone mode) {r : Fin g.W} {k rem : Nat}
    (hk : k < K) (hrk : tag.rankOf = r)
    (hrem : rem < ownRankStride mode Bool.true g) :
    (tag.stageAfter mode = k * ownRankHalfStride mode Bool.true g + 2 * rem + 1 →
      (rem = 0 ∧ tag = .preWrite r k hk) ∨
      (rem = zeroSteps mode g + 2 + 2 * g.localWorldSize ∧ tag = .postRead r k hk)) ∧
    (tag.stageAfter mode = k * ownRankHalfStride mode Bool.true g + 2 * rem + 2 →
      (∃ (hlp : rem < zeroSteps mode g) (hm : mode = .sysAtomicZero),
        tag = .zeroFlag r k hk ⟨rem, by subst hm; exact hlp⟩) ∨
      (rem = zeroSteps mode g ∧ tag = .openArr r k hk) ∨
      (rem = zeroSteps mode g + 1 ∧ tag = .openWait r k hk) ∨
      (∃ (h1 : zeroSteps mode g + 2 ≤ rem) (h2 : rem < zeroSteps mode g + 2 + g.localWorldSize),
        tag = .sendWait r k hk ⟨rem - (zeroSteps mode g + 2), by omega⟩ ∨
        tag = .sendBump r k hk ⟨rem - (zeroSteps mode g + 2), by omega⟩) ∨
      (∃ (h1 : zeroSteps mode g + 2 + g.localWorldSize ≤ rem)
          (h2 : rem < zeroSteps mode g + 2 + 2 * g.localWorldSize),
        tag = .recvWait r k hk ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩ ∨
        tag = .recvBump r k hk ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩) ∨
      (rem = zeroSteps mode g + 2 + 2 * g.localWorldSize ∧ tag = .closeArr r k hk) ∨
      (rem = zeroSteps mode g + 3 + 2 * g.localWorldSize ∧ tag = .closeWait r k hk)) := by
  have hH := ownRankHalfStride_eq mode g
  have hS : ownRankStride mode Bool.true g = zeroSteps mode g + 2 * g.localWorldSize + 4 := by
    unfold ownRankStride; simp only [↓reduceIte]
  have hdiv : ∀ (k' off : Nat), off < ownRankHalfStride mode Bool.true g →
      ∀ (off' : Nat), off' < ownRankHalfStride mode Bool.true g →
      k' * ownRankHalfStride mode Bool.true g + off =
        k * ownRankHalfStride mode Bool.true g + off' → k' = k ∧ off = off' := by
    intro k' off hoff off' hoff' heq
    have hpos := ownRankHalfStride_pos mode Bool.true g
    have h1 := congrArg (· / ownRankHalfStride mode Bool.true g) heq
    have h2 := congrArg (· % ownRankHalfStride mode Bool.true g) heq
    dsimp only at h1 h2
    rw [Nat.mul_comm k' _, Nat.mul_comm k _, Nat.mul_add_div hpos, Nat.mul_add_div hpos,
        Nat.div_eq_of_lt hoff, Nat.div_eq_of_lt hoff', Nat.add_zero, Nat.add_zero] at h1
    rw [Nat.mul_comm k' _, Nat.mul_comm k _, Nat.mul_add_mod, Nat.mul_add_mod,
        Nat.mod_eq_of_lt hoff, Nat.mod_eq_of_lt hoff'] at h2
    exact ⟨h1, h2⟩
  have hrem_lt_of_pos_off : ∀ (k' off : Nat), 0 < off → off < ownRankHalfStride mode Bool.true g →
      k' * ownRankHalfStride mode Bool.true g + off =
        k * ownRankHalfStride mode Bool.true g + (2 * rem + 2) →
      2 * rem + 2 < ownRankHalfStride mode Bool.true g := by
    intro k' off hoff0 hoff heq
    by_contra hge
    have h1 : k' * ownRankHalfStride mode Bool.true g + off =
        (k + 1) * ownRankHalfStride mode Bool.true g := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have hm := congrArg (· % ownRankHalfStride mode Bool.true g) h1
    dsimp only at hm
    rw [Nat.mul_comm k' _, Nat.mul_add_mod, Nat.mod_eq_of_lt hoff, Nat.mul_mod_left] at hm
    omega
  have hkeven := mul_halfStride_even mode g k
  have hrem_bound : 2 * rem + 2 ≤ ownRankHalfStride mode Bool.true g := by omega
  constructor
  · intro heq
    cases tag with
    | idle _ _ => exact False.elim hmile
    | preWrite r' k' hk' =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stPreWrite] at heq
      obtain ⟨rfl, hoff⟩ := hdiv k' 1 (by omega) (2 * rem + 1) (by omega) heq
      exact Or.inl ⟨by omega, rfl⟩
    | postRead r' k' hk' =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stPostRead] at heq
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 1)
        (by omega) (2 * rem + 1) (by omega) heq
      exact Or.inr ⟨by omega, rfl⟩
    | zeroFlag _ _ _ _ | openArr _ _ _ | openWait _ _ _ | sendWait _ _ _ _ | sendBump _ _ _ _
    | recvWait _ _ _ _ | recvBump _ _ _ _ | closeArr _ _ _ | closeWait _ _ _ =>
      exfalso
      have hodd : (k * ownRankHalfStride mode Bool.true g + 2 * rem + 1) % 2 = 1 := by omega
      rw [← heq] at hodd
      have hnot := (tag_stageAfter_odd_iff _ hmile).mp hodd
      rcases hnot with ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> cases h
  · intro heq
    cases tag with
    | idle _ _ => exact False.elim hmile
    | preWrite _ _ _ | postRead _ _ _ =>
      exfalso
      have hodd : (k * ownRankHalfStride mode Bool.true g + 2 * rem + 2) % 2 = 0 := by omega
      rw [← heq] at hodd
      have := (tag_stageAfter_odd_iff _ hmile).mpr (by first | exact Or.inl ⟨_, _, _, rfl⟩ | exact Or.inr ⟨_, _, _, rfl⟩)
      omega
    | zeroFlag r' k' hk' lp =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.IsMilestone] at hmile
      dsimp only [OwnRankTag.stageAfter] at heq
      have hlp : lp.val < zeroSteps mode g := by rw [hmile]; exact lp.isLt
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * lp.val + 2) (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * lp.val + 2) (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      refine Or.inl ⟨by omega, hmile, ?_⟩
      congr 1; exact Fin.ext (by dsimp only; omega)
    | openArr r' k' hk' =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stOpenArr] at heq
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * zeroSteps mode g + 2) (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * zeroSteps mode g + 2) (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      exact Or.inr (Or.inl ⟨by omega, rfl⟩)
    | openWait r' k' hk' =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stOpenWait] at heq
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * zeroSteps mode g + 4) (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * zeroSteps mode g + 4) (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      exact Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩))
    | sendWait r' k' hk' t =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stSendFired] at heq
      have hlt_t := t.isLt
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * (zeroSteps mode g + 2 + t.val) + 2) (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * (zeroSteps mode g + 2 + t.val) + 2) (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      refine Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega, Or.inl ?_⟩)))
      congr 1; exact Fin.ext (by dsimp only; omega)
    | sendBump r' k' hk' t =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stSendFired] at heq
      have hlt_t := t.isLt
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * (zeroSteps mode g + 2 + t.val) + 2) (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * (zeroSteps mode g + 2 + t.val) + 2) (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      refine Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega, Or.inr ?_⟩)))
      congr 1; exact Fin.ext (by dsimp only; omega)
    | recvWait r' k' hk' t =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stRecvFired] at heq
      have hlt_t := t.isLt
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * (zeroSteps mode g + 2 + g.localWorldSize + t.val) + 2)
        (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * (zeroSteps mode g + 2 + g.localWorldSize + t.val) + 2)
        (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      refine Or.inr (Or.inr (Or.inr ?_))
      have ht : t = ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩ := Fin.ext (by dsimp only; omega)
      exact Or.inr (Or.inl ⟨by omega, by omega, Or.inl (by congr 1)⟩)
    | recvBump r' k' hk' t =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stRecvFired] at heq
      have hlt_t := t.isLt
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * (zeroSteps mode g + 2 + g.localWorldSize + t.val) + 2)
        (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * (zeroSteps mode g + 2 + g.localWorldSize + t.val) + 2)
        (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      refine Or.inr (Or.inr (Or.inr ?_))
      have ht : t = ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩ := Fin.ext (by dsimp only; omega)
      exact Or.inr (Or.inl ⟨by omega, by omega, Or.inr (by congr 1)⟩)
    | closeArr r' k' hk' =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stCloseArr] at heq
      have hrem_lt_H := hrem_lt_of_pos_off k' (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2)
        (by omega) (by omega) (by omega)
      obtain ⟨rfl, hoff⟩ := hdiv k' (2 * (zeroSteps mode g + 2 + 2 * g.localWorldSize) + 2)
        (by omega) (2 * rem + 2) hrem_lt_H (by omega)
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩)))))
    | closeWait r' k' hk' =>
      dsimp only [OwnRankTag.rankOf] at hrk; subst hrk
      dsimp only [OwnRankTag.stageAfter, stCloseWait] at heq
      have heq' : k' * ownRankHalfStride mode Bool.true g +
          (2 * (zeroSteps mode g + 3 + 2 * g.localWorldSize) + 2) =
          k * ownRankHalfStride mode Bool.true g + (2 * rem + 2) := by
        rw [Nat.add_mul, Nat.one_mul] at heq; omega
      have hdiv' : k' = k ∧ 2 * (zeroSteps mode g + 3 + 2 * g.localWorldSize) + 2 = 2 * rem + 2 := by
        by_cases hlt : k' < k
        · have hle1 : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
              k * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hle1; omega
        · by_cases hgt : k < k'
          · have hle1 : (k + 1) * ownRankHalfStride mode Bool.true g ≤
                k' * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hgt
            rw [Nat.add_mul, Nat.one_mul] at hle1; omega
          · have hk' : k' = k := by omega
            subst hk'; exact ⟨rfl, by omega⟩
      obtain ⟨rfl, hoff⟩ := hdiv'
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, rfl⟩)))))

private def ownRankInv_init (mode : FlagZeroMode) (reach : ShmemReach) (g : D3Geom)
    (K : Nat) (w : CellWrites) (σ : DistState) :
    OwnRankInv mode reach g K w σ
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) where
  stage _ := 0
  stage_le _ := Nat.zero_le _
  pc_rank r := by
    simp only [Launch.initial, d3ReuseOwnRankLaunch_start_rank, Option.map_some, cursorAtStage]
    by_cases h : 0 < 2 * (K * ownRankStride mode Bool.true g)
    · rw [if_pos h]; simp
    · rw [if_neg h]
      have h0 : 0 = 2 * (K * ownRankStride mode Bool.true g) := by omega
      rw [if_pos h0]; have h0' : K * ownRankStride mode Bool.true g = 0 := by omega
      rw [h0']
  pc_other a ha := by
    simp [Launch.initial, d3ReuseOwnRankLaunch_start_other mode Bool.true reach g K w ha]
  pending_empty := rfl
  tags := []
  tags_eq := rfl
  tag_stage _ hi := nomatch hi
  tag_mono _ _ hi := nomatch hi
  tag_mode _ hi := nomatch hi
  has_tag tag hmile hle := by
    exfalso
    have hH := ownRankHalfStride_eq mode g
    cases tag with
    | idle _ _ => exact hmile
    | closeWait _ _ _ =>
      dsimp only [OwnRankTag.stageAfter, stCloseWait] at hle
      rw [Nat.add_mul, Nat.one_mul] at hle; omega
    | preWrite _ _ _ | zeroFlag _ _ _ _ | openArr _ _ _ | openWait _ _ _
    | sendWait _ _ _ _ | sendBump _ _ _ _ | recvWait _ _ _ _ | recvBump _ _ _ _
    | postRead _ _ _ | closeArr _ _ _ =>
      dsimp only [OwnRankTag.stageAfter, stPreWrite, stOpenArr, stOpenWait, stSendFired,
        stRecvFired, stPostRead, stCloseArr] at hle
      omega
  tag_unique _ _ hi := nomatch hi
  arrivals_eq r := by simp [Launch.initial, Machine.trace, Trace.arrivals, ownStageArrivals_zero]
  bar_count := by
    simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount,
      d3ReuseOwnRankLaunch, peBarCounter, ownStageArrivals_zero]
  phase_lock m hm1 _ hex := by
    exfalso
    obtain ⟨r, hr⟩ := hex
    have hH := ownRankHalfStride_eq mode g
    unfold roundWaitSt stOpenWait stCloseWait at hr
    split_ifs at hr
    · omega
    · rw [Nat.add_mul, Nat.one_mul] at hr; omega
  round_arr_lt_wait _ _ hi := nomatch hi
  k11_order d k _ lp h := by
    exfalso; unfold stRecvFired at h; omega
  k11_send_lt_recv _ _ hi := nomatch hi
  recvWait_lt_recvBump _ _ hi := nomatch hi
  flag_mem d lp := by
    simp only [Launch.initial]
    unfold expectedFlagCellOR flagWrittenOnce
    cases mode with
    | sysAtomicZero =>
      rw [if_pos (Or.inr (by dsimp only; unfold stZeroFlag; omega))]
    | noZero =>
      rw [if_pos (Or.inr (by dsimp only; unfold stSendFired; omega))]
    | plainZero =>
      rw [if_pos (Or.inr id)]
  payload_mem r k _ h := by exfalso; unfold stPreWrite at h; omega
  obs_mem r t k _ h := by exfalso; unfold stPostRead at h; omega
  exterior_mem _ _ _ _ := rfl
  roster_ok _ _ _ heq := by
    simp [Launch.initial, Machine.trace] at heq

private theorem expectedFlagCellOR_eq_of_no_flag_boundary {mode : FlagZeroMode} {g : D3Geom}
    {K : Nat} {σ : DistState} {st : Fin g.W → Nat} (r : Fin g.W)
    (hno_zero : ∀ lp : Fin g.localWorldSize, mode = .sysAtomicZero → st r + 1 ≠ stZeroFlag g 0 lp)
    (hno_send : ∀ k (t : Fin g.localWorldSize), k < K → st r + 1 ≠ stSendFired mode g k t)
    (hno_recv : ∀ k (lp : Fin g.localWorldSize), k < K → st r + 1 ≠ stRecvFired mode g k lp)
    (d : Fin g.W) (lp : Fin g.localWorldSize) :
    expectedFlagCellOR mode g K σ (Function.update st r (st r + 1)) d lp =
      expectedFlagCellOR mode g K σ st d lp := by
  by_cases hK : K = 0
  · subst hK; simp [expectedFlagCellOR]
  · have hfw : flagWrittenOnce mode g (Function.update st r (st r + 1)) d lp ↔
        flagWrittenOnce mode g st d lp := by
      cases hm : mode with
      | plainZero => simp [flagWrittenOnce]
      | sysAtomicZero =>
        unfold flagWrittenOnce
        by_cases hdr : d = r
        · subst hdr; simp only [Function.update_self]
          have hne := hno_zero lp hm; omega
        · simp [Function.update_of_ne hdr]
      | noZero =>
        unfold flagWrittenOnce
        by_cases hsr : g.peerOf d lp = r
        · rw [hsr, Function.update_self]
          have hne := hno_send 0 (g.localRankOf d) (by omega)
          rw [hm] at hne; omega
        · simp [Function.update_of_ne hsr]
    unfold expectedFlagCellOR
    have h1 : (K = 0 ∨ ¬ flagWrittenOnce mode g (Function.update st r (st r + 1)) d lp) ↔
        (K = 0 ∨ ¬ flagWrittenOnce mode g st d lp) := by simp [hfw]
    have h2 : (∃ k, k < K ∧ stSendFired mode g k (g.localRankOf d) ≤
          Function.update st r (st r + 1) (g.peerOf d lp) ∧
          Function.update st r (st r + 1) d < stRecvFired mode g k lp) ↔
        (∃ k, k < K ∧ stSendFired mode g k (g.localRankOf d) ≤ st (g.peerOf d lp) ∧
          st d < stRecvFired mode g k lp) := by
      constructor <;> rintro ⟨k, hk, hs, hd⟩ <;> refine ⟨k, hk, ?_, ?_⟩
      · by_cases hsr : g.peerOf d lp = r
        · rw [hsr, Function.update_self] at hs; rw [hsr]
          have := hno_send k (g.localRankOf d) hk; omega
        · rwa [Function.update_of_ne hsr] at hs
      · by_cases hdr : d = r
        · subst hdr; simp only [Function.update_self] at hd; omega
        · rwa [Function.update_of_ne hdr] at hd
      · by_cases hsr : g.peerOf d lp = r
        · rw [hsr, Function.update_self]; rw [hsr] at hs; omega
        · rwa [Function.update_of_ne hsr]
      · by_cases hdr : d = r
        · subst hdr; simp only [Function.update_self]
          have := hno_recv k lp hk; omega
        · rwa [Function.update_of_ne hdr]
    simp only [h1, h2]

private theorem phase_lock_of_nonWait {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom}
    {K : Nat} {w : CellWrites} {σ : DistState} {c : Config Nat}
    (inv : OwnRankInv mode reach g K w σ c) (r : Fin g.W)
    (hno : ∀ m, 1 ≤ m → m ≤ 2 * K → inv.stage r + 1 ≠ roundWaitSt mode g m) :
    ∀ m, 1 ≤ m → m ≤ 2 * K →
      (∃ q, roundWaitSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q) →
      ∀ q, roundArrSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q := by
  intro m hm1 hm2 ⟨q0, hq0⟩ q
  have hex : ∃ q', roundWaitSt mode g m ≤ inv.stage q' := by
    by_cases hqr : q0 = r
    · subst hqr; simp only [Function.update_self] at hq0
      have hne := hno m hm1 hm2; exact ⟨q0, by omega⟩
    · rw [Function.update_of_ne hqr] at hq0; exact ⟨q0, hq0⟩
  have h1 := inv.phase_lock m hm1 hm2 hex q
  by_cases hqr : q = r
  · subst hqr; simp only [Function.update_self]; omega
  · rwa [Function.update_of_ne hqr]

private theorem phase_lock_of_wait {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom}
    {K : Nat} {w : CellWrites} {σ : DistState} {c : Config Nat}
    (inv : OwnRankInv mode reach g K w σ c) (r : Fin g.W)
    (m0 : Nat) (hm0_1 : 1 ≤ m0) (hm0_2 : m0 ≤ 2 * K)
    (hst : inv.stage r + 1 = roundWaitSt mode g m0)
    (hsum : m0 * g.W ≤ ((List.finRange g.W).map (fun q => ownStageArrivals mode g K (inv.stage q))).sum) :
    ∀ m, 1 ≤ m → m ≤ 2 * K →
      (∃ q, roundWaitSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q) →
      ∀ q, roundArrSt mode g m ≤ Function.update inv.stage r (inv.stage r + 1) q := by
  have hall_m0 : ∀ q, roundArrSt mode g m0 ≤ inv.stage q := by
    by_cases hex : ∃ q0, roundWaitSt mode g m0 ≤ inv.stage q0
    · exact inv.phase_lock m0 hm0_1 hm0_2 hex
    · push Not at hex
      have hle_arr : ∀ q : Fin g.W, ownStageArrivals mode g K (inv.stage q) ≤ m0 := by
        intro q
        by_cases hlast : m0 = 2 * K
        · rw [hlast]; exact ownStageArrivals_le mode g K (inv.stage q)
        · have hlt : inv.stage q < roundArrSt mode g (m0 + 1) :=
            Nat.lt_trans (hex q) (roundWaitSt_lt_next_roundArrSt mode g m0 hm0_1)
          have := ownStageArrivals_le_of_lt_roundArr mode g K (by omega) (by omega) hlt
          omega
      have hall_ge := sum_finRange_all_ge_of_le (fun q => ownStageArrivals mode g K (inv.stage q))
        m0 hle_arr hsum
      intro q
      exact (ownStageArrivals_ge_iff mode g K hm0_1 hm0_2 (inv.stage q)).mp (hall_ge q)
  intro m hm1 hm2 ⟨q0, hq0⟩ q
  by_cases hmeq : m = m0
  · subst hmeq
    have h1 := hall_m0 q
    by_cases hqr : q = r
    · subst hqr; simp only [Function.update_self]; omega
    · rwa [Function.update_of_ne hqr]
  · have hex : ∃ q', roundWaitSt mode g m ≤ inv.stage q' := by
      by_cases hqr : q0 = r
      · subst hqr; simp only [Function.update_self] at hq0
        have hne : inv.stage q0 + 1 ≠ roundWaitSt mode g m := by
          rw [hst]
          intro heq
          have hmono : ∀ a b, 1 ≤ a → a < b → roundWaitSt mode g a < roundWaitSt mode g b := by
            intro a b ha hab
            exact Nat.lt_trans (roundWaitSt_lt_next_roundArrSt mode g a ha)
              (Nat.lt_of_le_of_lt
                (by by_cases hEq : a + 1 = b
                    · rw [hEq]
                    · exact Nat.le_of_lt (roundArrSt_strict_mono mode g (by omega) (by omega)))
                (roundArrSt_lt_roundWaitSt mode g b (by omega)))
          by_cases hlt : m0 < m
          · have := hmono m0 m hm0_1 hlt; omega
          · have := hmono m m0 hm1 (by omega); omega
        exact ⟨q0, by omega⟩
      · rw [Function.update_of_ne hqr] at hq0; exact ⟨q0, hq0⟩
    have h1 := inv.phase_lock m hm1 hm2 hex q
    by_cases hqr : q = r
    · subst hqr; simp only [Function.update_self]; omega
    · rwa [Function.update_of_ne hqr]

private theorem k11_order_of_nonRecv {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom}
    {K : Nat} {w : CellWrites} {σ : DistState} {c : Config Nat}
    (inv : OwnRankInv mode reach g K w σ c) (r : Fin g.W)
    (hno : ∀ k (lp : Fin g.localWorldSize), k < K → inv.stage r + 1 ≠ stRecvFired mode g k lp) :
    ∀ d k (_hk : k < K) (lp : Fin g.localWorldSize),
      stRecvFired mode g k lp ≤ Function.update inv.stage r (inv.stage r + 1) d →
      stSendFired mode g k (g.localRankOf d) ≤
        Function.update inv.stage r (inv.stage r + 1) (g.peerOf d lp) := by
  intro d k hk lp hrecv
  have hrecv' : stRecvFired mode g k lp ≤ inv.stage d := by
    by_cases hdr : d = r
    · subst hdr; simp only [Function.update_self] at hrecv
      have := hno k lp hk; omega
    · rwa [Function.update_of_ne hdr] at hrecv
  have h1 := inv.k11_order d k hk lp hrecv'
  by_cases hsr : g.peerOf d lp = r
  · rw [hsr, Function.update_self]; rw [hsr] at h1; omega
  · rwa [Function.update_of_ne hsr]

set_option maxHeartbeats 800000 in
private theorem ownRankInv_step {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    (hInit : InitOk mode g σ) {c c' : Config Nat} {ch : Choice}
    (inv : OwnRankInv mode reach g K w σ c)
    (mv : step (d3ReuseOwnRankLaunch mode Bool.true reach g K w) c ch c') :
    Nonempty (OwnRankInv mode reach g K w σ c') := by
  have hH := ownRankHalfStride_eq mode g
  have hS : ownRankStride mode Bool.true g = zeroSteps mode g + 2 * g.localWorldSize + 4 := by
    unfold ownRankStride; simp only [↓reduceIte]
  have hmulK := two_mul_K_stride mode g K
  have hnotPlain : mode ≠ .plainZero := by rcases hmode with rfl | rfl <;> decide
  cases mv with
  | @deliver _ _ _ _ _ hout =>
    rw [inv.pending_empty] at hout; simp at hout
  | @segment a pc seg mem atPC hcode _ _ hrun =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hna; rw [inv.pc_other a hna] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    have hpc_eq := atPC; rw [inv.pc_rank r] at hpc_eq
    obtain ⟨hst_le, heven, hpc_div⟩ := cursorAtStage_even mode g K r hpc_eq
    have hpc_r : ∀ q,
        Function.update c.pc (ctaAgent r)
          (((d3ReuseOwnRankLaunch mode Bool.true reach g K w).program (ctaAgent r)).next pc c.mem).cursor
          (ctaAgent q) =
        cursorAtStage mode g K q (Function.update inv.stage r (inv.stage r + 1) q) := by
      intro q
      by_cases hqr : q = r
      · subst hqr
        simp only [Function.update_self, d3ReuseOwnRankLaunch_program_rank]
        unfold cursorAtStage
        by_cases hlt : inv.stage q < 2 * (K * ownRankStride mode Bool.true g)
        · have hlt1 : inv.stage q + 1 < 2 * (K * ownRankStride mode Bool.true g) := by omega
          have hodd1 : ¬ (inv.stage q + 1) % 2 = 0 := by omega
          have hdiv1 : (inv.stage q + 1) / 2 = pc := by omega
          rw [if_pos hlt1, if_neg hodd1, hdiv1]; rfl
        · have heq : inv.stage q = 2 * (K * ownRankStride mode Bool.true g) := by omega
          have hnotlt : ¬ inv.stage q + 1 < 2 * (K * ownRankStride mode Bool.true g) := by omega
          have hnoteq : ¬ inv.stage q + 1 = 2 * (K * ownRankStride mode Bool.true g) := by omega
          rw [if_neg hnotlt, if_neg hnoteq]
          have hpc_ge : ¬ pc < K * ownRankStride mode Bool.true g := by omega
          unfold rankProgramOwnRank; dsimp only; rw [if_neg hpc_ge]; rfl
      · rw [Function.update_of_ne (mt ctaAgent_inj hqr), Function.update_of_ne hqr]
        exact inv.pc_rank q
    have hpc_oth : ∀ b, b ∉ peRoster g.W →
        Function.update c.pc (ctaAgent r)
          (((d3ReuseOwnRankLaunch mode Bool.true reach g K w).program (ctaAgent r)).next pc c.mem).cursor b = none := by
      intro b hb
      have hne : b ≠ ctaAgent r := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩)
      rw [Function.update_of_ne hne]; exact inv.pc_other b hb
    have hno_arr : ∀ k, k < K → inv.stage r + 1 ≠ stOpenArr mode g k ∧ inv.stage r + 1 ≠ stCloseArr mode g k := by
      intro k _; have := mul_halfStride_even mode g k; unfold stOpenArr stCloseArr; omega
    have harr_same : ∀ q, ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q) =
        ownStageArrivals mode g K (inv.stage q) := by
      intro q
      by_cases hqr : q = r
      · subst hqr; simp only [Function.update_self]
        exact ownStageArrivals_unchanged mode g K (inv.stage q) hno_arr
      · rw [Function.update_of_ne hqr]
    have htrace_same : ∀ rd wr,
        Machine.trace ⟨mem, c.history ++ [.segment (ctaAgent r) rd wr], c.pending⟩ = c.trace := by
      intro rd wr; simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hflag_unch : ∀ d lp,
        expectedFlagCellOR mode g K σ (Function.update inv.stage r (inv.stage r + 1)) d lp =
        expectedFlagCellOR mode g K σ inv.stage d lp :=
      expectedFlagCellOR_eq_of_no_flag_boundary r
        (fun lp _ => by unfold stZeroFlag; omega)
        (fun k t _ => by have := mul_halfStride_even mode g k; unfold stSendFired; omega)
        (fun k lp _ => by have := mul_halfStride_even mode g k; unfold stRecvFired; omega)
    have hphase_unch := phase_lock_of_nonWait inv r (fun m _ _ => by
      unfold roundWaitSt stOpenWait stCloseWait
      split_ifs
      · have := mul_halfStride_even mode g (m / 2); omega
      · have := mul_halfStride_even mode g (m / 2 - 1 + 1); omega)
    have hk11_unch := k11_order_of_nonRecv inv r (fun k lp _ => by
      have := mul_halfStride_even mode g k; unfold stRecvFired; omega)
    have hbar_same :
        ((List.finRange g.W).map
          (fun q => ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q))).sum =
        ((List.finRange g.W).map (fun q => ownStageArrivals mode g K (inv.stage q))).sum := by
      congr 1; exact List.map_congr_left fun q _ => harr_same q
    rw [d3ReuseOwnRankLaunch_program_rank] at hcode
    unfold rankProgramOwnRank at hcode; dsimp only at hcode
    by_cases hpc_lt : pc < K * ownRankStride mode Bool.true g
    · rw [if_pos hpc_lt] at hcode
      obtain ⟨h2pc, hk_lt, hrem_lt⟩ := stage_div_mod_of_pc hpc_lt
      set k := pc / ownRankStride mode Bool.true g
      set rem := pc % ownRankStride mode Bool.true g
      have hst_eq : inv.stage r = k * ownRankHalfStride mode Bool.true g + 2 * rem := by omega
      by_cases hrem0 : rem = 0
      · -- Case 2b.1: `writePayloadSeg g r k`
        rw [if_pos hrem0] at hcode; subst hcode
        simp only [writePayloadSeg, plainWriteSeg, Option.some.injEq] at hrun
        subst hrun
        refine ⟨mkStepInv1 inv r (.preWrite r k hk_lt) (by omega) rfl
          (by dsimp only [OwnRankTag.stageAfter, stPreWrite]; omega)
          (fun _ _ _ _ h => nomatch h)
          (fun tag hmile hrk hsa => by
            have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).1 (by omega)
            rcases this with ⟨_, heq⟩ | ⟨hbad, _⟩
            · exact heq
            · omega)
          hpc_r hpc_oth inv.pending_empty rfl
          (fun q => by rw [htrace_same, harr_same]; exact inv.arrivals_eq q)
          (by rw [htrace_same, hbar_same]; exact inv.bar_count)
          hphase_unch
          (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
          hk11_unch
          (fun _ _ _ _ _ _ h => nomatch h)
          (fun _ _ _ _ _ _ h => nomatch h)
          (fun d lp => by
            rw [hflag_unch, plainWriteState_cell r plainRegion_payload]
            rw [if_neg (by simp [D3Geom.flagCell])]; exact inv.flag_mem d lp)
          (fun q k' hk' hge hlt' => by
            rw [plainWriteState_cell r plainRegion_payload]
            by_cases hqr : q = r
            · subst hqr; simp only [Function.update_self] at hge hlt'
              have hcond : (payloadCell q).space = .global q.val ∧
                  (payloadCell q).region = "payload" ∧ decide ((payloadCell q).offset = 0) = Bool.true := by
                simp [payloadCell]
              rw [if_pos hcond]
              have hkeq : k' = k := by
                by_cases hlt1 : k' < k
                · have h1 := hlt' (by omega)
                  have h2 : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                      k * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hlt1
                  unfold stPreWrite at h1; omega
                · by_cases hgt1 : k < k'
                  · have h2 : (k + 1) * ownRankHalfStride mode Bool.true g ≤
                        k' * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hgt1
                    rw [Nat.add_mul, Nat.one_mul] at h2
                    unfold stPreWrite at hge; omega
                  · omega
              subst hkeq; rfl
            · rw [Function.update_of_ne hqr] at hge hlt'
              rw [if_neg (by rintro ⟨hsp, _⟩; exact hqr (Fin.ext (Space.global.inj hsp)))]
              exact inv.payload_mem q k' hk' hge hlt')
          (fun q t k' hk' hge => by
            rw [plainWriteState_cell r plainRegion_payload, if_neg (by simp [D3Geom.obsCell])]
            have hge' : stPostRead mode g k' ≤ inv.stage q := by
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hge
                have hne : inv.stage q + 1 ≠ stPostRead mode g k' := by
                  intro heq
                  have := (milestone_eq_of_stageAfter_eq (tag := .postRead q k' hk')
                    trivial hk_lt rfl hrem_lt).1 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases this with ⟨_, hbad⟩ | ⟨hbad, _⟩
                  · cases hbad
                  · omega
                omega
              · rwa [Function.update_of_ne hqr] at hge
            exact inv.obs_mem q t k' hk' hge')
          (fun q hnf hnp hno => by
            rw [plainWriteState_cell r plainRegion_payload]
            rw [if_neg (by
              rintro ⟨hsp, hreg, hoff⟩
              have hoff' := of_decide_eq_true hoff
              apply hnp r
              cases q; dsimp only at hsp hreg hoff'; subst hsp; subst hreg; subst hoff'; rfl)]
            exact inv.exterior_mem q hnf hnp hno)
          (by rw [htrace_same]; exact inv.roster_ok)⟩
      · rw [if_neg hrem0, if_neg (fun h => hnotPlain h.1)] at hcode
        by_cases hremPost : rem = zeroSteps mode g + 2 + 2 * g.localWorldSize
        · -- Case 2b.2: `readPeersPayloadSeg g r k`
          rw [if_pos hremPost] at hcode; subst hcode
          simp only [readPeersPayloadSeg, plainWriteSeg, Option.some.injEq] at hrun
          subst hrun
          -- Every same-node peer `p = g.peerOf r t` has `payloadCell p = payloadVal p k`!
          have hpeer_pay : ∀ t : Fin g.localWorldSize,
              c.mem.cell (payloadCell (g.peerOf r t)) = .of .nat (g.payloadVal (g.peerOf r t) k) := by
            intro t
            have hrecv : stRecvFired mode g k t ≤ inv.stage r := by
              unfold stRecvFired; have := t.isLt; omega
            have hsend := inv.k11_order r k hk_lt t hrecv
            have hge : stPreWrite mode g k ≤ inv.stage (g.peerOf r t) := by
              have : stPreWrite mode g k ≤ stSendFired mode g k (g.localRankOf r) := by
                unfold stPreWrite stSendFired; omega
              omega
            have hlt_next : k + 1 < K → inv.stage (g.peerOf r t) < stPreWrite mode g (k + 1) := by
              intro hk1
              by_contra hge1
              have hcw : roundWaitSt mode g (2 * k + 2) ≤ inv.stage (g.peerOf r t) := by
                unfold roundWaitSt stCloseWait
                rw [if_neg (by omega)]
                have hdiv2 : (2 * k + 2) / 2 - 1 = k := by omega
                rw [hdiv2]; unfold stPreWrite at hge1; omega
              have hca := inv.phase_lock (2 * k + 2) (by omega) (by omega) ⟨_, hcw⟩ r
              unfold roundArrSt stCloseArr at hca
              rw [if_neg (by omega)] at hca
              have hdiv2 : (2 * k + 2) / 2 - 1 = k := by omega
              rw [hdiv2] at hca; omega
            exact inv.payload_mem (g.peerOf r t) k hk_lt hge hlt_next
          refine ⟨mkStepInv1 inv r (.postRead r k hk_lt) (by omega) rfl
            (by dsimp only [OwnRankTag.stageAfter, stPostRead]; omega)
            (fun _ _ _ _ h => nomatch h)
            (fun tag hmile hrk hsa => by
              have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).1 (by omega)
              rcases this with ⟨hbad, _⟩ | ⟨_, heq⟩
              · omega
              · exact heq)
            hpc_r hpc_oth inv.pending_empty rfl
            (fun q => by rw [htrace_same, harr_same]; exact inv.arrivals_eq q)
            (by rw [htrace_same, hbar_same]; exact inv.bar_count)
            hphase_unch
            (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            hk11_unch
            (fun _ _ _ _ _ _ h => nomatch h)
            (fun _ _ _ _ _ _ h => nomatch h)
            (fun d lp => by
              rw [hflag_unch, plainWriteState_cell r plainRegion_obs]
              rw [if_neg (by simp [D3Geom.flagCell])]; exact inv.flag_mem d lp)
            (fun q k' hk' hge hlt' => by
              rw [plainWriteState_cell r plainRegion_obs, if_neg (by simp [payloadCell])]
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hge hlt'
                have hne1 : inv.stage q + 1 ≠ stPreWrite mode g k' := by
                  intro heq
                  have := (milestone_eq_of_stageAfter_eq (tag := .preWrite q k' hk')
                    trivial hk_lt rfl hrem_lt).1 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases this with ⟨hbad, _⟩ | ⟨_, hbad⟩
                  · omega
                  · cases hbad
                exact inv.payload_mem q k' hk' (by omega) (fun hk1 => by have := hlt' hk1; omega)
              · rw [Function.update_of_ne hqr] at hge hlt'
                exact inv.payload_mem q k' hk' hge hlt')
            (fun q t k' hk' hge => by
              rw [plainWriteState_cell r plainRegion_obs]
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hge
                by_cases hkeq : k' = k
                · subst hkeq
                  have hcond : (g.obsCell q t k).space = .global q.val ∧
                      (g.obsCell q t k).region = "obs" ∧
                      decide (k * g.localWorldSize ≤ (g.obsCell q t k).offset ∧
                        (g.obsCell q t k).offset < (k + 1) * g.localWorldSize) = Bool.true := by
                    simp only [D3Geom.obsCell, decide_eq_true_eq, true_and]
                    rw [Nat.add_mul, Nat.one_mul]; have := t.isLt; omega
                  rw [if_pos hcond]
                  dsimp only [D3Geom.obsCell]
                  have hsub : k * g.localWorldSize + t.val - k * g.localWorldSize = t.val := by omega
                  rw [dif_pos (by omega)]
                  have hfin : (⟨k * g.localWorldSize + t.val - k * g.localWorldSize, by omega⟩ : Fin g.localWorldSize) = t :=
                    Fin.ext hsub
                  rw [hfin]; exact hpeer_pay t
                · have hcond : ¬ ((g.obsCell q t k').space = .global q.val ∧
                      (g.obsCell q t k').region = "obs" ∧
                      decide (k * g.localWorldSize ≤ (g.obsCell q t k').offset ∧
                        (g.obsCell q t k').offset < (k + 1) * g.localWorldSize) = Bool.true) := by
                    rintro ⟨_, _, hoff⟩
                    have hoff' := of_decide_eq_true hoff
                    dsimp only [D3Geom.obsCell] at hoff'
                    by_cases hlt1 : k' < k
                    · have hle1 : (k' + 1) * g.localWorldSize ≤ k * g.localWorldSize :=
                        Nat.mul_le_mul_right g.localWorldSize (by omega)
                      rw [Nat.add_mul, Nat.one_mul] at hle1; have := t.isLt; omega
                    · have hle1 : (k + 1) * g.localWorldSize ≤ k' * g.localWorldSize :=
                        Nat.mul_le_mul_right g.localWorldSize (by omega)
                      omega
                  rw [if_neg hcond]
                  have hne : inv.stage q + 1 ≠ stPostRead mode g k' := by
                    intro heq
                    have := (milestone_eq_of_stageAfter_eq (tag := .postRead q k' hk')
                      trivial hk_lt rfl hrem_lt).1 (by dsimp only [OwnRankTag.stageAfter]; omega)
                    rcases this with ⟨_, hbad⟩ | ⟨_, hbad⟩
                    · cases hbad
                    · cases hbad; exact hkeq rfl
                  exact inv.obs_mem q t k' hk' (by omega)
              · rw [Function.update_of_ne hqr] at hge
                rw [if_neg (by rintro ⟨hsp, _⟩; exact hqr (Fin.ext (Space.global.inj hsp)))]
                exact inv.obs_mem q t k' hk' hge)
            (fun q hnf hnp hno => by
              rw [plainWriteState_cell r plainRegion_obs]
              rw [if_neg (by
                rintro ⟨hsp, hreg, hoff⟩
                have hoff' := of_decide_eq_true hoff
                have hlt1 : q.offset - k * g.localWorldSize < g.localWorldSize := by
                  rw [Nat.add_mul, Nat.one_mul] at hoff'; omega
                apply hno r ⟨q.offset - k * g.localWorldSize, hlt1⟩ k hk_lt
                cases q; dsimp only [D3Geom.obsCell] at hsp hreg hoff' ⊢
                subst hsp; subst hreg; congr 1; omega)]
              exact inv.exterior_mem q hnf hnp hno)
            (by rw [htrace_same]; exact inv.roster_ok)⟩
        · -- Case 2b.3: `idleSeg` inside launch `k`
          rw [if_neg hremPost] at hcode; subst hcode
          simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
          refine ⟨mkStepInv1 inv r (.idle r (inv.stage r + 1)) (by omega) rfl rfl
            (fun _ _ _ _ h => nomatch h)
            (fun tag hmile hrk hsa => by
              exfalso
              have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).1 (by omega)
              rcases this with ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega)
            hpc_r hpc_oth inv.pending_empty rfl
            (fun q => by rw [htrace_same, harr_same]; exact inv.arrivals_eq q)
            (by rw [htrace_same, hbar_same]; exact inv.bar_count)
            hphase_unch
            (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            hk11_unch
            (fun _ _ _ _ _ _ h => nomatch h)
            (fun _ _ _ _ _ _ h => nomatch h)
            (fun d lp => by rw [hflag_unch]; exact inv.flag_mem d lp)
            (fun q k' hk' hge hlt' => by
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hge hlt'
                have hne : inv.stage q + 1 ≠ stPreWrite mode g k' := by
                  intro heq
                  have := (milestone_eq_of_stageAfter_eq (tag := .preWrite q k' hk')
                    trivial hk_lt rfl hrem_lt).1 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases this with ⟨h1, _⟩ | ⟨_, hbad⟩
                  · exact hrem0 h1
                  · cases hbad
                exact inv.payload_mem q k' hk' (by omega) (fun hk1 => by have := hlt' hk1; omega)
              · rw [Function.update_of_ne hqr] at hge hlt'; exact inv.payload_mem q k' hk' hge hlt')
            (fun q t k' hk' hge => by
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hge
                have hne : inv.stage q + 1 ≠ stPostRead mode g k' := by
                  intro heq
                  have := (milestone_eq_of_stageAfter_eq (tag := .postRead q k' hk')
                    trivial hk_lt rfl hrem_lt).1 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases this with ⟨_, hbad⟩ | ⟨h1, _⟩
                  · cases hbad
                  · exact hremPost h1
                exact inv.obs_mem q t k' hk' (by omega)
              · rw [Function.update_of_ne hqr] at hge; exact inv.obs_mem q t k' hk' hge)
            inv.exterior_mem
            (by rw [htrace_same]; exact inv.roster_ok)⟩
    · -- Case 2a: `st = 2 * (K * S)` final idle finish segment
      rw [if_neg hpc_lt] at hcode; subst hcode
      simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
      have hst_end : inv.stage r = 2 * (K * ownRankStride mode Bool.true g) := by omega
      refine ⟨mkStepInv1 inv r (.idle r (inv.stage r + 1)) (by omega) rfl rfl
        (fun _ _ _ _ h => nomatch h)
        (fun tag hmile hrk hsa => by
          exfalso
          have hbound : tag.stageAfter mode ≤ K * ownRankHalfStride mode Bool.true g := by
            cases tag with
            | idle _ _ => exact False.elim hmile
            | zeroFlag _ k' hk' lp =>
              have hleK : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                  K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk'
              rw [Nat.add_mul, Nat.one_mul] at hleK
              dsimp only [OwnRankTag.stageAfter]
              have := lp.isLt; omega
            | sendWait _ k' hk' t | sendBump _ k' hk' t | recvWait _ k' hk' t | recvBump _ k' hk' t =>
              have hleK : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                  K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk'
              rw [Nat.add_mul, Nat.one_mul] at hleK
              dsimp only [OwnRankTag.stageAfter, stSendFired, stRecvFired]
              have := t.isLt; omega
            | preWrite _ k' hk' | openArr _ k' hk' | openWait _ k' hk'
            | postRead _ k' hk' | closeArr _ k' hk' | closeWait _ k' hk' =>
              have hleK : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                  K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk'
              rw [Nat.add_mul, Nat.one_mul] at hleK
              dsimp only [OwnRankTag.stageAfter, stPreWrite, stOpenArr, stOpenWait,
                stPostRead, stCloseArr, stCloseWait]
              try rw [Nat.add_mul, Nat.one_mul]
              omega
          omega)
        hpc_r hpc_oth inv.pending_empty rfl
        (fun q => by rw [htrace_same, harr_same]; exact inv.arrivals_eq q)
        (by rw [htrace_same, hbar_same]; exact inv.bar_count)
        hphase_unch
        (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
        hk11_unch
        (fun _ _ _ _ _ _ h => nomatch h)
        (fun _ _ _ _ _ _ h => nomatch h)
        (fun d lp => by rw [hflag_unch]; exact inv.flag_mem d lp)
        (fun q k' hk' hge hlt' => by
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self] at hge hlt'
            have hleK : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk'
            rw [Nat.add_mul, Nat.one_mul] at hleK
            unfold stPreWrite at hge hlt'
            exact inv.payload_mem q k' hk' (by unfold stPreWrite; omega)
              (fun hk1 => by unfold stPreWrite; have := hlt' hk1; omega)
          · rw [Function.update_of_ne hqr] at hge hlt'; exact inv.payload_mem q k' hk' hge hlt')
        (fun q t k' hk' hge => by
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self] at hge
            have hleK : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk'
            rw [Nat.add_mul, Nat.one_mul] at hleK
            unfold stPostRead at hge
            exact inv.obs_mem q t k' hk' (by unfold stPostRead; omega)
          · rw [Function.update_of_ne hqr] at hge; exact inv.obs_mem q t k' hk' hge)
        inv.exterior_mem
        (by rw [htrace_same]; exact inv.roster_ok)⟩
  | @fire a hd tl kCont final vals atPC _ hfg =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hna; rw [inv.pc_other a hna] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    have hpc_eq := atPC; rw [inv.pc_rank r] at hpc_eq
    obtain ⟨hst_lt, hodd, hnext⟩ := cursorAtStage_odd mode g K r hpc_eq
    set pc := inv.stage r / 2
    have hpc_lt : pc < K * ownRankStride mode Bool.true g := by omega
    obtain ⟨h2pc, hk_lt, hrem_lt⟩ := stage_div_mod_of_pc hpc_lt
    set k := pc / ownRankStride mode Bool.true g
    set rem := pc % ownRankStride mode Bool.true g
    have hst_eq : inv.stage r = k * ownRankHalfStride mode Bool.true g + 2 * rem + 1 := by omega
    have hpc_after : ∀ (kCont' : List (Option MemCell) → Nat),
        (∀ vs, kCont' vs = pc + 1) →
        ∀ q, Function.update c.pc (ctaAgent r) (some (.ready (kCont' vals))) (ctaAgent q) =
          cursorAtStage mode g K q (Function.update inv.stage r (inv.stage r + 1) q) := by
      intro kCont' hkC q
      by_cases hqr : q = r
      · subst hqr; simp only [Function.update_self, hkC]
        unfold cursorAtStage
        by_cases hlt1 : inv.stage q + 1 < 2 * (K * ownRankStride mode Bool.true g)
        · rw [if_pos hlt1, if_pos (by omega)]; congr 2; omega
        · rw [if_neg hlt1, if_pos (by omega)]; congr 2; omega
      · rw [Function.update_of_ne (mt ctaAgent_inj hqr), Function.update_of_ne hqr]
        exact inv.pc_rank q
    have hpc_oth : ∀ b, b ∉ peRoster g.W →
        Function.update c.pc (ctaAgent r) (some (.ready (kCont vals))) b = none := by
      intro b hb
      have hne : b ≠ ctaAgent r := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩)
      rw [Function.update_of_ne hne]; exact inv.pc_other b hb
    -- Common payload & obs preservation for all fire steps (mem only changes at flagCell, and st+1 is even!)
    have hpay_of_mem : ∀ (mem' : DistState), (∀ q : Fin g.W, mem'.cell (payloadCell q) = c.mem.cell (payloadCell q)) →
        ∀ q k', k' < K →
          stPreWrite mode g k' ≤ Function.update inv.stage r (inv.stage r + 1) q →
          (k' + 1 < K → Function.update inv.stage r (inv.stage r + 1) q < stPreWrite mode g (k' + 1)) →
          mem'.cell (payloadCell q) = .of .nat (g.payloadVal q k') := by
      intro mem' hmem q k' hk' hge hlt'
      rw [hmem q]
      by_cases hqr : q = r
      · subst hqr; simp only [Function.update_self] at hge hlt'
        have hev := mul_halfStride_even mode g k'
        have hne : inv.stage q + 1 ≠ stPreWrite mode g k' := by unfold stPreWrite; omega
        exact inv.payload_mem q k' hk' (by omega) (fun hk1 => by have := hlt' hk1; omega)
      · rw [Function.update_of_ne hqr] at hge hlt'
        exact inv.payload_mem q k' hk' hge hlt'
    have hobs_of_mem : ∀ (mem' : DistState), (∀ (q : Fin g.W) (t : Fin g.localWorldSize) (k' : Nat), k' < K →
          mem'.cell (g.obsCell q t k') = c.mem.cell (g.obsCell q t k')) →
        ∀ q t k', k' < K →
          stPostRead mode g k' ≤ Function.update inv.stage r (inv.stage r + 1) q →
          mem'.cell (g.obsCell q t k') = .of .nat (g.payloadVal (g.peerOf q t) k') := by
      intro mem' hmem q t k' hk' hge
      rw [hmem q t k' hk']
      by_cases hqr : q = r
      · subst hqr; simp only [Function.update_self] at hge
        have hev := mul_halfStride_even mode g k'
        have hne : inv.stage q + 1 ≠ stPostRead mode g k' := by unfold stPostRead; omega
        exact inv.obs_mem q t k' hk' (by omega)
      · rw [Function.update_of_ne hqr] at hge
        exact inv.obs_mem q t k' hk' hge
    unfold rankProgramOwnRank at hnext; dsimp only at hnext
    rw [if_pos hpc_lt] at hnext
    simp only [↓reduceIte] at hnext
    by_cases h0 : rem < zeroSteps mode g
    · -- Case 3a: `.sysAtomicZero` `sysZeroEm`
      rw [dif_pos h0] at hnext
      have hm_sys : mode = .sysAtomicZero := by
        rcases hmode with rfl | rfl
        · rfl
        · simp [zeroSteps] at h0
      subst hm_sys
      simp only [Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      cases hfg with
      | cons _ _ _ hfire hfg_nil =>
        cases hfg_nil
        cases hfire
        set lp : Fin g.localWorldSize := ⟨rem, h0⟩
        have htr : ∀ (m' : DistState), Machine.trace ⟨m',
            c.history ++ [.issued (ctaAgent r) (sysZeroEm g r lp)], c.pending⟩ =
            c.trace ++ [(ctaAgent r, .access .store (g.flagCell r lp) (.atomic .sys .relaxed))] := fun _ => by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, sysZeroEm]
        have hno_arr : ∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr .sysAtomicZero g k' ∧
            inv.stage r + 1 ≠ stCloseArr .sysAtomicZero g k' := by
          intro k' hk'
          constructor <;> intro heq
          · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openArr r k' hk') trivial hk_lt rfl hrem_lt).2
              (by dsimp only [OwnRankTag.stageAfter]; omega)
            rcases h1 with ⟨_, _, hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
              <;> try cases hbad
            omega
          · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeArr r k' hk') trivial hk_lt rfl hrem_lt).2
              (by dsimp only [OwnRankTag.stageAfter]; omega)
            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩
              <;> try cases hbad
            omega
        have harr_same : ∀ q, ownStageArrivals .sysAtomicZero g K (Function.update inv.stage r (inv.stage r + 1) q) =
            ownStageArrivals .sysAtomicZero g K (inv.stage q) := by
          intro q
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self]
            exact ownStageArrivals_unchanged .sysAtomicZero g K (inv.stage q) hno_arr
          · rw [Function.update_of_ne hqr]
        refine ⟨mkStepInv1 inv r (.zeroFlag r k hk_lt lp) (by omega) rfl
          (by dsimp only [OwnRankTag.stageAfter, lp]; omega)
          (fun _ _ _ _ _ => rfl)
          (fun tag hmile hrk hsa => by
            have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
            rcases this with ⟨_, _, heq⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
            · exact heq
            all_goals omega)
          (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty rfl
          (fun q => by
            rw [htr, arrivals_append_nonArrive (by simp [Event.bump?]), harr_same]; exact inv.arrivals_eq q)
          (by
            rw [htr, counter_value_append_nonBump (by intro b hb; simp [Event.bump?] at hb)]
            rw [inv.bar_count]; congr 1; exact List.map_congr_left fun q _ => (harr_same q).symm)
          (phase_lock_of_nonWait inv r (fun m hm1 hm2 heq => by
            unfold roundWaitSt at heq
            split_ifs at heq with hodd
            · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait r (m / 2) (by omega))
                trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
              rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                <;> try cases hbad
              omega
            · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait r (m / 2 - 1) (by omega))
                trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
              rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩
                <;> try cases hbad
              omega))
          (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
          (k11_order_of_nonRecv inv r (fun k' lp' hk' heq => by
            have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
              trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
              <;> try cases hbad
            omega))
          (fun _ _ _ _ _ _ h => nomatch h)
          (fun _ _ _ _ _ _ h => nomatch h)
          (fun d lp' => by
            by_cases hsame : d = r ∧ lp' = lp
            · rcases hsame with ⟨rfl, rfl⟩
              dsimp only [d3ReuseOwnRankLaunch]
              rw [w.read_same]
              unfold expectedFlagCellOR flagWrittenOnce
              have hfw : stZeroFlag g 0 lp ≤ Function.update inv.stage d (inv.stage d + 1) d := by
                simp only [Function.update_self]; unfold stZeroFlag
                have hlp_val : lp.val = rem := rfl; omega
              rw [if_neg (by rintro (rfl | hnot); exact absurd hk_lt (by omega); exact hnot hfw)]
              rw [if_neg]
              rintro ⟨k', hk', hs, hd⟩
              simp only [Function.update_self] at hd
              by_cases hlt' : k' < k
              · have h1 : (k' + 1) * ownRankHalfStride .sysAtomicZero Bool.true g ≤
                    k * ownRankHalfStride .sysAtomicZero Bool.true g := Nat.mul_le_mul_right _ hlt'
                rw [Nat.add_mul, Nat.one_mul] at h1
                unfold stRecvFired at hd; have := lp.isLt; omega
              · have hge' : k ≤ k' := by omega
                have hsend_ge : roundWaitSt .sysAtomicZero g (2 * k + 1) ≤ inv.stage (g.peerOf d lp) := by
                  have hs' : stSendFired .sysAtomicZero g k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) := by
                    by_cases hsr : g.peerOf d lp = d
                    · rw [hsr, Function.update_self] at hs; rw [hsr]
                      have hne : inv.stage d + 1 ≠ stSendFired .sysAtomicZero g k' (g.localRankOf d) := by
                        intro heq
                        have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait d k' hk' (g.localRankOf d))
                          trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega
                      omega
                    · rwa [Function.update_of_ne hsr] at hs
                  have hmul : k * ownRankHalfStride .sysAtomicZero Bool.true g ≤
                      k' * ownRankHalfStride .sysAtomicZero Bool.true g := Nat.mul_le_mul_right _ hge'
                  unfold roundWaitSt stOpenWait
                  rw [if_pos (by omega)]
                  have hdiv2 : (2 * k + 1) / 2 = k := by omega
                  rw [hdiv2]; unfold stSendFired at hs'; omega
                have hoa := inv.phase_lock (2 * k + 1) (by omega) (by omega) ⟨_, hsend_ge⟩ d
                unfold roundArrSt stOpenArr at hoa
                rw [if_pos (by omega)] at hoa
                have hdiv2 : (2 * k + 1) / 2 = k := by omega
                rw [hdiv2] at hoa; omega
            · have hne_cell : g.flagCell d lp' ≠ g.flagCell r lp := fun h => hsame (g.flagCell_inj h)
              dsimp only [d3ReuseOwnRankLaunch]
              rw [w.read_other _ _ _ _ hne_cell, inv.flag_mem d lp']
              -- Neither `d = r ∧ lp' = lp` nor send/recv boundary!
              by_cases hK : K = 0
              · subst hK; simp [expectedFlagCellOR]
              · unfold expectedFlagCellOR
                have hfw_iff : flagWrittenOnce .sysAtomicZero g (Function.update inv.stage r (inv.stage r + 1)) d lp' ↔
                    flagWrittenOnce .sysAtomicZero g inv.stage d lp' := by
                  unfold flagWrittenOnce
                  by_cases hdr : d = r
                  · subst hdr; simp only [Function.update_self]
                    have hlp_ne : lp' ≠ lp := fun h => hsame ⟨rfl, h⟩
                    have hne_st : inv.stage d + 1 ≠ stZeroFlag g 0 lp' := by
                      intro heq; unfold stZeroFlag at heq
                      by_cases hk0 : k = 0
                      · rw [hk0] at hst_eq; simp at heq hst_eq
                        exact hlp_ne (Fin.ext (by change lp'.val = rem; omega))
                      · have hmul1 : 1 * ownRankHalfStride .sysAtomicZero Bool.true g ≤
                            k * ownRankHalfStride .sysAtomicZero Bool.true g :=
                          Nat.mul_le_mul_right _ (Nat.one_le_iff_ne_zero.mpr hk0)
                        rw [Nat.one_mul] at hmul1
                        simp only [Nat.zero_mul, Nat.zero_add] at heq
                        have : zeroSteps .sysAtomicZero g = g.localWorldSize := rfl
                        have := lp'.isLt; omega
                    omega
                  · simp [Function.update_of_ne hdr]
                have hex_iff : (∃ k', k' < K ∧ stSendFired .sysAtomicZero g k' (g.localRankOf d) ≤
                      Function.update inv.stage r (inv.stage r + 1) (g.peerOf d lp') ∧
                      Function.update inv.stage r (inv.stage r + 1) d < stRecvFired .sysAtomicZero g k' lp') ↔
                    (∃ k', k' < K ∧ stSendFired .sysAtomicZero g k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp') ∧
                      inv.stage d < stRecvFired .sysAtomicZero g k' lp') := by
                  have hns : ∀ k' t', k' < K → inv.stage r + 1 ≠ stSendFired .sysAtomicZero g k' t' := by
                    intro k' t' hk' heq
                    have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' t')
                      trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                    rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                      <;> try cases hbad
                    omega
                  have hnr : ∀ k' t', k' < K → inv.stage r + 1 ≠ stRecvFired .sysAtomicZero g k' t' := by
                    intro k' t' hk' heq
                    have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' t')
                      trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                    rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                      <;> try cases hbad
                    omega
                  constructor <;> rintro ⟨k', hk', hs, hd⟩ <;> refine ⟨k', hk', ?_, ?_⟩
                  · by_cases hsr : g.peerOf d lp' = r
                    · rw [hsr, Function.update_self] at hs; rw [hsr]; have := hns k' (g.localRankOf d) hk'; omega
                    · rwa [Function.update_of_ne hsr] at hs
                  · by_cases hdr : d = r
                    · subst hdr; simp only [Function.update_self] at hd; omega
                    · rwa [Function.update_of_ne hdr] at hd
                  · by_cases hsr : g.peerOf d lp' = r
                    · rw [hsr, Function.update_self]; rw [hsr] at hs; omega
                    · rwa [Function.update_of_ne hsr]
                  · by_cases hdr : d = r
                    · subst hdr; simp only [Function.update_self]; have := hnr k' lp' hk'; omega
                    · rwa [Function.update_of_ne hdr]
                simp only [hfw_iff, hex_iff])
          (hpay_of_mem _ (fun q => w.read_other _ _ _ _ (by simp [payloadCell, D3Geom.flagCell])))
          (hobs_of_mem _ (fun q t k' _ => w.read_other _ _ _ _ (by simp [D3Geom.obsCell, D3Geom.flagCell])))
          (fun q hnf hnp hno => by
            dsimp only [d3ReuseOwnRankLaunch]
            rw [w.read_other _ _ _ _ (hnf r lp)]; exact inv.exterior_mem q hnf hnp hno)
          (by
            rw [htr]
            exact rosterDiscipline_append_nonBarrier inv.roster_ok _
              (fun _ _ b hb => by simp [Event.bump?] at hb)
              (fun _ _ _ _ _ h => nomatch h))⟩
    · rw [dif_neg h0] at hnext
      by_cases hz : rem = zeroSteps mode g
      · -- Case 3b: `openArr`
        rw [dif_pos hz] at hnext
        simp only [Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hfg_nil =>
          cases hfg_nil
          cases hfire with
          | bump _ _ old _ =>
          have hmem_eq : bumpMem (d3ReuseOwnRankLaunch mode Bool.true reach g K w).cells c.mem
              ⟨peBarCounter, .add, 1, .shmem .release⟩ old = c.mem := rfl
          have htr : ∀ (m' : DistState), Machine.trace ⟨m',
              c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩], c.pending⟩ =
              c.trace ++ [(ctaAgent r, peArriveEv)] := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          have hst_oa : inv.stage r + 1 = stOpenArr mode g k := by unfold stOpenArr; omega
          obtain ⟨harr_before, harr_after⟩ := ownStageArrivals_at_openArr mode g hk_lt
          have hst_prev : inv.stage r = stOpenArr mode g k - 1 := by omega
          have hprev_rost : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 0 ∨
              (ctaAgent r, peWaitEv (Trace.arrivals c.trace (ctaAgent r) peBarCounter * g.W)) ∈ c.trace := by
            rw [inv.arrivals_eq r, hst_prev, harr_before]
            cases hk0 : k with
            | zero => exact Or.inl rfl
            | succ k' =>
              right
              have hk'_lt : k' < K := by rw [hk0] at hk_lt; omega
              have hcw : stCloseWait mode g k' ≤ inv.stage r := by
                unfold stCloseWait; rw [Nat.add_mul, Nat.one_mul]
                rw [hk0, Nat.add_mul, Nat.one_mul] at hst_eq; omega
              obtain ⟨idx, hidx⟩ := inv.has_tag (.closeWait r k' hk'_lt) trivial hcw
              have hilt : idx < inv.tags.length := by
                by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx; cases hidx
              have hmem_tag : OwnRankTag.closeWait r k' hk'_lt ∈ inv.tags := by
                rw [List.getElem?_eq_getElem hilt, Option.some.injEq] at hidx
                rw [← hidx]; exact List.getElem_mem hilt
              have hmem_occ : (OwnRankTag.closeWait r k' hk'_lt).toOcc ∈ c.history := by
                rw [inv.tags_eq]; exact List.mem_map.mpr ⟨_, hmem_tag, rfl⟩
              have heq_mul : 2 * k' + 2 = 2 * (k' + 1) := by omega
              rw [← heq_mul]
              exact List.mem_filterMap.mpr ⟨_, hmem_occ, rfl⟩
          refine ⟨mkStepInv1 inv r (.openArr r k hk_lt) (by omega) rfl hst_oa.symm
            (fun _ _ _ _ h => nomatch h)
            (fun tag hmile hrk hsa => by
              have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
              rcases this with ⟨h1, _, _⟩ | ⟨_, heq⟩ | ⟨h1, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
              · omega
              · exact heq
              all_goals omega)
            (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty rfl
            (fun q => by
              rw [htr, arrivals_append_arrive]
              by_cases hqr : q = r
              · subst hqr; rw [if_pos rfl, Function.update_self, inv.arrivals_eq q, hst_oa, hst_prev, harr_before, harr_after]
              · rw [if_neg (mt ctaAgent_inj (Ne.symm hqr)), Function.update_of_ne hqr, inv.arrivals_eq q])
            (by
              rw [htr, counter_value_append_arrive, inv.bar_count]
              have hupd := sum_finRange_update (fun q => ownStageArrivals mode g K (inv.stage q)) r
                (ownStageArrivals mode g K (inv.stage r + 1))
              have hfn : (fun q => ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q)) =
                  Function.update (fun q => ownStageArrivals mode g K (inv.stage q)) r
                    (ownStageArrivals mode g K (inv.stage r + 1)) := by
                funext q; by_cases hqr : q = r
                · subst hqr; simp only [Function.update_self]
                · rw [Function.update_of_ne hqr, Function.update_of_ne hqr]
              rw [hfn]
              have hval1 : ownStageArrivals mode g K (inv.stage r) = 2 * k := by rw [hst_prev, harr_before]
              have hval2 : ownStageArrivals mode g K (inv.stage r + 1) = 2 * k + 1 := by rw [hst_oa, harr_after]
              rw [hval1] at hupd; rw [hval2] at hupd ⊢; omega)
            (phase_lock_of_nonWait inv r (fun m hm1 hm2 heq => by
              unfold roundWaitSt at heq; split_ifs at heq with hodd
              · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait r (m / 2) (by omega))
                  trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                  <;> try cases hbad
                omega
              · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait r (m / 2 - 1) (by omega))
                  trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩
                  <;> try cases hbad
                omega))
            (fun i hi k' hk' r₁ r₂ hdisj => by
              rcases hdisj with ⟨h1, h2⟩ | ⟨h1, _⟩
              · injection h1 with hr_eq hk_eq; subst hr_eq; subst hk_eq
                have hst_w := inv.tag_stage i hi
                rw [h2] at hst_w; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf] at hst_w
                have hoa := inv.phase_lock (2 * k + 1) (by omega) (by omega)
                  ⟨r₂, by simp only [roundWaitSt, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                    show (2 * k + 1) / 2 = k by omega]; exact hst_w⟩ r
                simp only [roundArrSt, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                  show (2 * k + 1) / 2 = k by omega] at hoa
                omega
              · cases h1)
            (k11_order_of_nonRecv inv r (fun k' lp' hk' heq => by
              have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
              rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                <;> try cases hbad
              omega))
            (fun _ _ _ _ _ _ h => nomatch h)
            (fun _ _ _ _ _ _ h => nomatch h)
            (fun d lp => by
              rw [hmem_eq, inv.flag_mem d lp]
              exact (expectedFlagCellOR_eq_of_no_flag_boundary r
                (fun lp' hm => by
                  intro heq; subst hm
                  have h1 := (milestone_eq_of_stageAfter_eq (tag := .zeroFlag r 0 (by omega) lp')
                    rfl hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; unfold stZeroFlag at heq; omega)
                  rcases h1 with ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                    <;> try cases hbad
                  omega)
                (fun k' t' hk' heq => by
                  have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' t')
                    trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                    <;> try cases hbad
                  omega)
                (fun k' lp' hk' heq => by
                  have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                    trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                    <;> try cases hbad
                  omega) d lp).symm)
            (hpay_of_mem _ (fun _ => by rw [hmem_eq]))
            (hobs_of_mem _ (fun _ _ _ _ => by rw [hmem_eq]))
            (fun q hnf hnp hno => by rw [hmem_eq]; exact inv.exterior_mem q hnf hnp hno)
            (by rw [htr]; exact rosterDiscipline_append_arrive mode reach g K w inv.roster_ok hprev_rost)⟩
      · rw [dif_neg hz] at hnext
        by_cases hz1 : rem = zeroSteps mode g + 1
        · -- Case 3c: `openWait`
          rw [dif_pos hz1] at hnext
          simp only [Next.emitGroup.injEq] at hnext
          rcases hnext with ⟨rfl, rfl, rfl⟩
          cases hfg with
          | cons _ _ _ hfire hfg_nil =>
            cases hfg_nil
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              simp only [Machine.count?, peBarCounter, Option.some.injEq] at hread
              subst hread
              simp only [Cmp.holds] at henab
              change (2 * k + 1) * g.W ≤ Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount c.trace peBarCounter at henab
              rw [inv.bar_count] at henab
              have htr : ∀ (m' : DistState), Machine.trace ⟨m',
                  c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩], c.pending⟩ =
                  c.trace ++ [(ctaAgent r, peWaitEv ((2 * k + 1) * g.W))] := fun _ => by
                simp [Machine.trace, List.filterMap_append, Occurrence.event?]
              have hst_ow : inv.stage r + 1 = stOpenWait mode g k := by unfold stOpenWait; omega
              have hno_arr : ∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr mode g k' ∧
                  inv.stage r + 1 ≠ stCloseArr mode g k' := by
                intro k' hk'; constructor <;> intro heq
                · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openArr r k' hk') trivial hk_lt rfl hrem_lt).2
                    (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases h1 with ⟨_, _, hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                    <;> try cases hbad
                  omega
                · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeArr r k' hk') trivial hk_lt rfl hrem_lt).2
                    (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩
                    <;> try cases hbad
                  omega
              have harr_same : ∀ q, ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q) =
                  ownStageArrivals mode g K (inv.stage q) := by
                intro q
                by_cases hqr : q = r
                · subst hqr; simp only [Function.update_self]
                  exact ownStageArrivals_unchanged mode g K (inv.stage q) hno_arr
                · rw [Function.update_of_ne hqr]
              have harr_r : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 2 * k + 1 := by
                rw [inv.arrivals_eq r]
                have hge := (ownStageArrivals_ge_iff mode g K (m := 2 * k + 1) (by omega) (by omega) (inv.stage r)).mpr
                  (by simp only [roundArrSt, stOpenArr, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                        show (2 * k + 1) / 2 = k by omega]; omega)
                have hle := ownStageArrivals_le_of_lt_roundArr mode g K (m := 2 * k + 2) (st := inv.stage r) (by omega) (by omega)
                  (by simp only [roundArrSt, stCloseArr, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                        show (2 * k + 2) / 2 - 1 = k by omega]; omega)
                omega
              refine ⟨mkStepInv1 inv r (.openWait r k hk_lt) (by omega) rfl hst_ow.symm
                (fun _ _ _ _ h => nomatch h)
                (fun tag hmile hrk hsa => by
                  have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
                  rcases this with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨_, heq⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
                  · omega
                  · omega
                  · exact heq
                  all_goals omega)
                (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty rfl
                (fun q => by
                  rw [htr, arrivals_append_nonArrive (by simp [peWaitEv, Event.bump?]), harr_same]; exact inv.arrivals_eq q)
                (by
                  rw [htr, counter_value_append_nonBump (by intro b hb; simp [peWaitEv, Event.bump?] at hb), inv.bar_count]
                  congr 1; exact List.map_congr_left fun q _ => (harr_same q).symm)
                (phase_lock_of_wait inv r (2 * k + 1) (by omega) (by omega)
                  (by simp only [roundWaitSt, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                        show (2 * k + 1) / 2 = k by omega]; exact hst_ow)
                  henab)
                (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
                (k11_order_of_nonRecv inv r (fun k' lp' hk' heq => by
                  have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                    trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                  rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                    <;> try cases hbad
                  omega))
                (fun _ _ _ _ _ _ h => nomatch h)
                (fun _ _ _ _ _ _ h => nomatch h)
                (fun d lp => by
                  rw [inv.flag_mem d lp]
                  exact (expectedFlagCellOR_eq_of_no_flag_boundary r
                    (fun lp' hm => by
                      intro heq; subst hm
                      have h1 := (milestone_eq_of_stageAfter_eq (tag := .zeroFlag r 0 (by omega) lp')
                        rfl hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; unfold stZeroFlag at heq; omega)
                      rcases h1 with ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                        <;> try cases hbad
                      omega)
                    (fun k' t' hk' heq => by
                      have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' t')
                        trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                        <;> try cases hbad
                      omega)
                    (fun k' lp' hk' heq => by
                      have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                        trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                        <;> try cases hbad
                      omega) d lp).symm)
                (hpay_of_mem _ (fun _ => rfl))
                (hobs_of_mem _ (fun _ _ _ _ => rfl))
                inv.exterior_mem
                (by rw [htr]; exact rosterDiscipline_append_wait mode reach g K w inv.roster_ok (by omega) harr_r)⟩
        · rw [dif_neg hz1] at hnext
          by_cases hsend : rem < zeroSteps mode g + 2 + g.localWorldSize
          · -- Case 3d: `sendCas` (`sendWait` + `sendBump`)
            rw [dif_pos hsend] at hnext
            simp only [Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, rfl⟩
            set t : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2), by omega⟩
            cases hfg with
            | cons _ _ _ hfire1 hfg1 =>
              cases hfg1 with
              | cons _ _ _ hfire2 hfg2 =>
                cases hfg2
                cases hfire1 with
                | wait _ _ _ _ _ old1 hread1 henab1 =>
                  cases hfire2 with
                  | bump _ _ old2 _ =>
                    have hbm : bumpMem w c.mem
                        ⟨.word (g.flagCell (g.peerOf r t) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩ old2 =
                        w.put c.mem (g.flagCell (g.peerOf r t) (g.localRankOf r)) (.of .nat 1) := rfl
                    have htr : ∀ (m' : DistState), Machine.trace ⟨m',
                        (c.history ++ [.issued (ctaAgent r) (sendCasHead g r t)]) ++
                          [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (g.flagCell (g.peerOf r t) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩, .noValue⟩],
                        c.pending⟩ =
                        (c.trace ++ [(ctaAgent r, (sendCasHead g r t).event)]) ++
                          [(ctaAgent r, .bump ⟨.word (g.flagCell (g.peerOf r t) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩)] := fun _ => by
                      simp [Machine.trace, List.filterMap_append, Occurrence.event?, List.append_assoc, sendCasHead]
                    have hst_sf : inv.stage r + 1 = stSendFired mode g k t := by
                      unfold stSendFired; dsimp only [t]; omega
                    have hno_arr : ∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr mode g k' ∧
                        inv.stage r + 1 ≠ stCloseArr mode g k' := by
                      intro k' hk'; constructor <;> intro heq
                      · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openArr r k' hk') trivial hk_lt rfl hrem_lt).2
                          (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega
                      · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeArr r k' hk') trivial hk_lt rfl hrem_lt).2
                          (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega
                    have harr_same : ∀ q, ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q) =
                        ownStageArrivals mode g K (inv.stage q) := by
                      intro q
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self]
                        exact ownStageArrivals_unchanged mode g K (inv.stage q) hno_arr
                      · rw [Function.update_of_ne hqr]
                    refine ⟨mkStepInv2 inv r (.sendWait r k hk_lt t) (.sendBump r k hk_lt t)
                      (by omega) (by intro h; cases h) rfl rfl hst_sf.symm hst_sf.symm
                      (fun _ _ _ _ h => nomatch h) (fun _ _ _ _ h => nomatch h)
                      (fun _ _ _ => ⟨(fun h => nomatch h), (fun h => nomatch h)⟩)
                      (fun _ _ _ => ⟨(fun h => nomatch h), (fun h => nomatch h)⟩)
                      (fun tag hmile hrk hsa => by
                        have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
                        rcases this with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, _, heq⟩ | ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
                        · omega
                        · omega
                        · omega
                        · exact heq
                        all_goals omega)
                      (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty
                      (by simp [List.append_assoc, OwnRankTag.toOcc])
                      (fun q => by
                        rw [htr, arrivals_append_nonArrive (by simp [Event.bump?, peBarCounter]),
                          arrivals_append_nonArrive (by simp [sendCasHead, Event.bump?]), harr_same]
                        exact inv.arrivals_eq q)
                      (by
                        rw [htr,
                          counter_value_append_nonBump (by intro b hb; simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; cases h),
                          counter_value_append_nonBump (by intro b hb; simp [sendCasHead, Event.bump?] at hb),
                          inv.bar_count]
                        congr 1; exact List.map_congr_left fun q _ => (harr_same q).symm)
                      (phase_lock_of_nonWait inv r (fun m hm1 hm2 heq => by
                        unfold roundWaitSt at heq; split_ifs at heq with hodd
                        · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait r (m / 2) (by omega))
                            trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                          rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                            <;> try cases hbad
                          omega
                        · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait r (m / 2 - 1) (by omega))
                            trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                          rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩
                            <;> try cases hbad
                          omega))
                      (k11_order_of_nonRecv inv r (fun k' lp' hk' heq => by
                        have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                          trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega))
                      (fun d k' hk' lp' =>
                        ⟨(fun i hi hdisj hrw => by
                          rcases hdisj with h1 | h1
                          · cases h1
                          · injection h1 with hpeer hk_eq hlr; subst hk_eq
                            have hst_d := inv.tag_stage i hi
                            rw [hrw] at hst_d; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf] at hst_d
                            have hord := inv.k11_order d k hk' lp' hst_d
                            rw [← hpeer, ← hlr] at hord
                            omega),
                         (fun h _ => nomatch h), (fun _ h => nomatch h), (fun h _ => nomatch h), (fun _ h => nomatch h)⟩)
                      (fun _ _ _ _ => ⟨(fun _ _ h _ => by rcases h with h | h <;> cases h), (fun h _ => nomatch h)⟩)
                      (fun d lp' => by
                        dsimp only [d3ReuseOwnRankLaunch]
                        rw [hbm]
                        by_cases hsame : d = g.peerOf r t ∧ lp' = g.localRankOf r
                        · rcases hsame with ⟨rfl, rfl⟩
                          rw [w.read_same]
                          have hpeer_back : g.peerOf (g.peerOf r t) (g.localRankOf r) = r :=
                            g.peerOf_localRankOf_symm r t
                          have hlr_d : g.localRankOf (g.peerOf r t) = t := g.localRankOf_peerOf r t
                          unfold expectedFlagCellOR
                          have hfw : flagWrittenOnce mode g (Function.update inv.stage r (inv.stage r + 1))
                              (g.peerOf r t) (g.localRankOf r) := by
                            rcases hmode with rfl | rfl
                            · unfold flagWrittenOnce
                              have hopen_r : roundWaitSt .sysAtomicZero g (2 * k + 1) ≤ inv.stage r := by
                                simp only [roundWaitSt, stOpenWait, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                                  show (2 * k + 1) / 2 = k by omega]; omega
                              have hoa_d := inv.phase_lock (2 * k + 1) (by omega) (by omega) ⟨r, hopen_r⟩ (g.peerOf r t)
                              simp only [roundArrSt, stOpenArr, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                                show (2 * k + 1) / 2 = k by omega] at hoa_d
                              have hlt_z : stZeroFlag g 0 (g.localRankOf r) ≤ inv.stage (g.peerOf r t) := by
                                unfold stZeroFlag; have : zeroSteps .sysAtomicZero g = g.localWorldSize := rfl
                                have := (g.localRankOf r).isLt; omega
                              by_cases hpr : g.peerOf r t = r
                              · rw [hpr, Function.update_self]; rw [hpr] at hlt_z; omega
                              · rwa [Function.update_of_ne hpr]
                            · unfold flagWrittenOnce
                              rw [hpeer_back, hlr_d, Function.update_self]
                              unfold stSendFired; dsimp only [t]; omega
                          rw [if_neg (by rintro (rfl | hnot); exact absurd hk_lt (by omega); exact hnot hfw)]
                          rw [if_pos]
                          refine ⟨k, hk_lt, ?_, ?_⟩
                          · rw [hpeer_back, hlr_d, Function.update_self, hst_sf]
                          · have hd_lt : inv.stage (g.peerOf r t) < stRecvFired mode g k (g.localRankOf r) := by
                              by_contra hge
                              have hord := inv.k11_order (g.peerOf r t) k hk_lt (g.localRankOf r) (by omega)
                              rw [hpeer_back, hlr_d] at hord; omega
                            by_cases hpr : g.peerOf r t = r
                            · rw [hpr, Function.update_self]
                              rw [hpr] at hd_lt
                              unfold stRecvFired; have := t.isLt; have := (g.localRankOf r).isLt; omega
                            · rwa [Function.update_of_ne hpr]
                        · have hne_cell : g.flagCell d lp' ≠ g.flagCell (g.peerOf r t) (g.localRankOf r) :=
                            fun h => hsame (g.flagCell_inj h)
                          rw [w.read_other _ _ _ _ hne_cell, inv.flag_mem d lp']
                          by_cases hK : K = 0
                          · subst hK; simp [expectedFlagCellOR]
                          · unfold expectedFlagCellOR
                            have hns_other : g.peerOf d lp' = r → g.localRankOf d ≠ t := by
                              intro hsr hlt_eq
                              apply hsame
                              have hlp_eq : lp' = g.localRankOf r := by
                                have := congrArg g.localRankOf hsr; rw [g.localRankOf_peerOf] at this; exact this
                              have hd_eq : d = g.peerOf r t := by
                                rw [← hlt_eq, ← hsr, g.peerOf_localRankOf_symm]
                              exact ⟨hd_eq, hlp_eq⟩
                            have hfw_iff : flagWrittenOnce mode g (Function.update inv.stage r (inv.stage r + 1)) d lp' ↔
                                flagWrittenOnce mode g inv.stage d lp' := by
                              rcases hmode with rfl | rfl
                              · unfold flagWrittenOnce
                                by_cases hdr : d = r
                                · subst hdr; simp only [Function.update_self]
                                  have : stZeroFlag g 0 lp' ≤ inv.stage d := by
                                    unfold stZeroFlag; have : zeroSteps .sysAtomicZero g = g.localWorldSize := rfl
                                    have := lp'.isLt; omega
                                  omega
                                · simp [Function.update_of_ne hdr]
                              · unfold flagWrittenOnce
                                by_cases hsr : g.peerOf d lp' = r
                                · rw [hsr, Function.update_self]
                                  have hne_t := hns_other hsr
                                  have hne_st : inv.stage r + 1 ≠ stSendFired .noZero g 0 (g.localRankOf d) := by
                                    intro heq
                                    have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r 0 (by omega) (g.localRankOf d))
                                      trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                    rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hsw_eq | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                      <;> try cases hbad
                                    injection hsw_eq with _ _ ht_eq; exact hne_t ht_eq
                                  omega
                                · simp [Function.update_of_ne hsr]
                            have hex_iff : (∃ k', k' < K ∧ stSendFired mode g k' (g.localRankOf d) ≤
                                  Function.update inv.stage r (inv.stage r + 1) (g.peerOf d lp') ∧
                                  Function.update inv.stage r (inv.stage r + 1) d < stRecvFired mode g k' lp') ↔
                                (∃ k', k' < K ∧ stSendFired mode g k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp') ∧
                                  inv.stage d < stRecvFired mode g k' lp') := by
                              have hnr : ∀ k' t', k' < K → inv.stage r + 1 ≠ stRecvFired mode g k' t' := by
                                intro k' t' hk' heq
                                have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' t')
                                  trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                  <;> try cases hbad
                                omega
                              constructor <;> rintro ⟨k', hk', hs, hd⟩ <;> refine ⟨k', hk', ?_, ?_⟩
                              · by_cases hsr : g.peerOf d lp' = r
                                · rw [hsr, Function.update_self] at hs; rw [hsr]
                                  have hne_t := hns_other hsr
                                  have hne_st : inv.stage r + 1 ≠ stSendFired mode g k' (g.localRankOf d) := by
                                    intro heq
                                    have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' (g.localRankOf d))
                                      trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                    rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hsw_eq | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                      <;> try cases hbad
                                    injection hsw_eq with _ _ ht_eq; exact hne_t ht_eq
                                  omega
                                · rwa [Function.update_of_ne hsr] at hs
                              · by_cases hdr : d = r
                                · subst hdr; simp only [Function.update_self] at hd; omega
                                · rwa [Function.update_of_ne hdr] at hd
                              · by_cases hsr : g.peerOf d lp' = r
                                · rw [hsr, Function.update_self]; rw [hsr] at hs; omega
                                · rwa [Function.update_of_ne hsr]
                              · by_cases hdr : d = r
                                · subst hdr; simp only [Function.update_self]; have := hnr k' lp' hk'; omega
                                · rwa [Function.update_of_ne hdr]
                            simp only [hfw_iff, hex_iff])
                      (hpay_of_mem _ (fun q => by dsimp only [d3ReuseOwnRankLaunch]; rw [hbm]; exact w.read_other _ _ _ _ (by simp [payloadCell, D3Geom.flagCell])))
                      (hobs_of_mem _ (fun q t' k' _ => by dsimp only [d3ReuseOwnRankLaunch]; rw [hbm]; exact w.read_other _ _ _ _ (by simp [D3Geom.obsCell, D3Geom.flagCell])))
                      (fun q hnf hnp hno => by
                        dsimp only [d3ReuseOwnRankLaunch]; rw [hbm, w.read_other _ _ _ _ (hnf _ _)]
                        exact inv.exterior_mem q hnf hnp hno)
                      (by
                        rw [htr]
                        exact rosterDiscipline_append_nonBarrier
                          (rosterDiscipline_append_nonBarrier inv.roster_ok _
                            (fun _ _ b hb => by simp [sendCasHead, Event.bump?] at hb)
                            (fun c hc _ _ _ h => by
                              simp only [sendCasHead, Event.wait.injEq] at h
                              rcases h with ⟨rfl, _⟩; exact hc))
                          _ (fun c hc b hb => by
                              simp only [Event.bump?, Option.some.injEq] at hb; subst hb
                              intro h; subst h; exact hc)
                          (fun _ _ _ _ _ h => nomatch h))⟩
          · rw [dif_neg hsend] at hnext
            by_cases hrecv : rem < zeroSteps mode g + 2 + 2 * g.localWorldSize
            · -- Case 3e: `recvCas` (`recvWait` + `recvBump`)
              rw [dif_pos hrecv] at hnext
              simp only [Next.emitGroup.injEq] at hnext
              rcases hnext with ⟨rfl, rfl, rfl⟩
              set lp : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩
              cases hfg with
              | cons _ _ _ hfire1 hfg1 =>
                cases hfg1 with
                | cons _ _ _ hfire2 hfg2 =>
                  cases hfg2
                  cases hfire1 with
                  | wait _ _ _ _ _ old1 hread1 henab1 =>
                    cases hfire2 with
                    | bump _ _ old2 _ =>
                      simp only [Cmp.holds] at henab1; subst henab1
                      simp only [Machine.count?] at hread1
                      rw [inv.flag_mem r lp] at hread1
                      -- Derive `stSendFired mode g k (g.localRankOf r) ≤ inv.stage (g.peerOf r lp)`!
                      have hsend_done : stSendFired mode g k (g.localRankOf r) ≤ inv.stage (g.peerOf r lp) := by
                        unfold expectedFlagCellOR at hread1
                        have hnot1 : ¬ (K = 0 ∨ ¬ flagWrittenOnce mode g inv.stage r lp) := by
                          rintro (rfl | hnot)
                          · omega
                          · rcases hmode with rfl | rfl
                            · apply hnot; unfold flagWrittenOnce stZeroFlag; have := lp.isLt; omega
                            · rw [if_pos (Or.inr hnot)] at hread1
                              have h0 := hInit rfl r lp
                              rw [h0] at hread1; cases hread1
                        rw [if_neg hnot1] at hread1
                        by_cases hex : ∃ k', k' < K ∧ stSendFired mode g k' (g.localRankOf r) ≤
                            inv.stage (g.peerOf r lp) ∧ inv.stage r < stRecvFired mode g k' lp
                        · obtain ⟨k', hk', hs', hd'⟩ := hex
                          have hkeq : k' = k := by
                            by_cases hlt1 : k' < k
                            · have hmul : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
                                  k * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ (by omega)
                              rw [Nat.add_mul, Nat.one_mul] at hmul
                              unfold stRecvFired at hd'; have := lp.isLt; omega
                            · by_cases hgt1 : k < k'
                              · have hcw : roundWaitSt mode g (2 * k + 2) ≤ inv.stage (g.peerOf r lp) := by
                                  have hmul : (k + 1) * ownRankHalfStride mode Bool.true g ≤
                                      k' * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ (by omega)
                                  unfold roundWaitSt stCloseWait; rw [if_neg (by omega)]
                                  have hdiv2 : (2 * k + 2) / 2 - 1 = k := by omega
                                  rw [hdiv2]; unfold stSendFired at hs'; omega
                                have hca := inv.phase_lock (2 * k + 2) (by omega) (by omega) ⟨_, hcw⟩ r
                                unfold roundArrSt stCloseArr at hca; rw [if_neg (by omega)] at hca
                                have hdiv2 : (2 * k + 2) / 2 - 1 = k := by omega
                                rw [hdiv2] at hca; omega
                              · omega
                          subst hkeq; exact hs'
                        · rw [if_neg hex] at hread1; cases hread1
                      have hbm : bumpMem w c.mem
                          ⟨.word (g.flagCell r lp), .set, 0, .atomic .sys .relaxed⟩ old2 =
                          w.put c.mem (g.flagCell r lp) (.of .nat 0) := rfl
                      have htr : ∀ (m' : DistState), Machine.trace ⟨m',
                          (c.history ++ [.issued (ctaAgent r) (recvCasHead g r lp)]) ++
                            [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (g.flagCell r lp), .set, 0, .atomic .sys .relaxed⟩, .noValue⟩],
                          c.pending⟩ =
                          (c.trace ++ [(ctaAgent r, (recvCasHead g r lp).event)]) ++
                            [(ctaAgent r, .bump ⟨.word (g.flagCell r lp), .set, 0, .atomic .sys .relaxed⟩)] := fun _ => by
                        simp [Machine.trace, List.filterMap_append, Occurrence.event?, List.append_assoc, recvCasHead]
                      have hst_rf : inv.stage r + 1 = stRecvFired mode g k lp := by
                        unfold stRecvFired; dsimp only [lp]; omega
                      have hno_arr : ∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr mode g k' ∧
                          inv.stage r + 1 ≠ stCloseArr mode g k' := by
                        intro k' hk'; constructor <;> intro heq
                        · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openArr r k' hk') trivial hk_lt rfl hrem_lt).2
                            (by dsimp only [OwnRankTag.stageAfter]; omega)
                          rcases h1 with ⟨_, _, hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                            <;> try cases hbad
                          omega
                        · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeArr r k' hk') trivial hk_lt rfl hrem_lt).2
                            (by dsimp only [OwnRankTag.stageAfter]; omega)
                          rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩
                            <;> try cases hbad
                          omega
                      have harr_same : ∀ q, ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q) =
                          ownStageArrivals mode g K (inv.stage q) := by
                        intro q
                        by_cases hqr : q = r
                        · subst hqr; simp only [Function.update_self]
                          exact ownStageArrivals_unchanged mode g K (inv.stage q) hno_arr
                        · rw [Function.update_of_ne hqr]
                      refine ⟨mkStepInv2 inv r (.recvWait r k hk_lt lp) (.recvBump r k hk_lt lp)
                        (by omega) (by intro h; cases h) rfl rfl hst_rf.symm hst_rf.symm
                        (fun _ _ _ _ h => nomatch h) (fun _ _ _ _ h => nomatch h)
                        (fun _ _ _ => ⟨(fun h => nomatch h), (fun h => nomatch h)⟩)
                        (fun _ _ _ => ⟨(fun h => nomatch h), (fun h => nomatch h)⟩)
                        (fun tag hmile hrk hsa => by
                          have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
                          rcases this with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, h2, _⟩ | ⟨_, _, heq⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
                          · omega
                          · omega
                          · omega
                          · omega
                          · exact heq
                          all_goals omega)
                        (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty
                        (by simp [List.append_assoc, OwnRankTag.toOcc])
                        (fun q => by
                          rw [htr, arrivals_append_nonArrive (by simp [Event.bump?, peBarCounter]),
                            arrivals_append_nonArrive (by simp [recvCasHead, Event.bump?]), harr_same]
                          exact inv.arrivals_eq q)
                        (by
                          rw [htr,
                            counter_value_append_nonBump (by intro b hb; simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; cases h),
                            counter_value_append_nonBump (by intro b hb; simp [recvCasHead, Event.bump?] at hb),
                            inv.bar_count]
                          congr 1; exact List.map_congr_left fun q _ => (harr_same q).symm)
                        (phase_lock_of_nonWait inv r (fun m hm1 hm2 heq => by
                          unfold roundWaitSt at heq; split_ifs at heq with hodd
                          · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait r (m / 2) (by omega))
                              trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                              <;> try cases hbad
                            omega
                          · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait r (m / 2 - 1) (by omega))
                              trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩
                              <;> try cases hbad
                            omega))
                        (fun d k' hk' lp' hrec => by
                          by_cases hsame : d = r ∧ k' = k ∧ lp' = lp
                          · rcases hsame with ⟨rfl, rfl, rfl⟩
                            by_cases hsr : g.peerOf d lp = d
                            · rw [hsr, Function.update_self]; rw [hsr] at hsend_done; omega
                            · rwa [Function.update_of_ne hsr]
                          · have hrec' : stRecvFired mode g k' lp' ≤ inv.stage d := by
                              by_cases hdr : d = r
                              · subst hdr; simp only [Function.update_self] at hrec
                                have hne_st : inv.stage d + 1 ≠ stRecvFired mode g k' lp' := by
                                  intro heq
                                  have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait d k' hk' lp')
                                    trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                  rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hrw_eq | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                    <;> try cases hbad
                                  injection hrw_eq with _ hk_eq hlp_eq
                                  exact hsame ⟨rfl, hk_eq, hlp_eq⟩
                                omega
                              · rwa [Function.update_of_ne hdr] at hrec
                            have h1 := inv.k11_order d k' hk' lp' hrec'
                            by_cases hsr : g.peerOf d lp' = r
                            · rw [hsr, Function.update_self]; rw [hsr] at h1; omega
                            · rwa [Function.update_of_ne hsr])
                        (fun _ _ _ _ => ⟨(fun _ _ h _ => by rcases h with h | h <;> cases h),
                          (fun h _ => nomatch h), (fun h _ => nomatch h), (fun h _ => nomatch h), (fun h _ => nomatch h)⟩)
                        (fun d k' hk' lp' =>
                          ⟨(fun i hi hdisj hrb => by
                            rcases hdisj with h1 | h1
                            · injection h1 with hd_eq hk_eq hlp_eq; subst hd_eq; subst hk_eq; subst hlp_eq
                              have hst_d := inv.tag_stage i hi
                              rw [hrb] at hst_d; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf] at hst_d
                              omega
                            · cases h1),
                           (fun h _ => nomatch h)⟩)
                        (fun d lp' => by
                          dsimp only [d3ReuseOwnRankLaunch]; rw [hbm]
                          by_cases hsame : d = r ∧ lp' = lp
                          · rcases hsame with ⟨rfl, rfl⟩
                            rw [w.read_same]
                            unfold expectedFlagCellOR
                            have hfw : flagWrittenOnce mode g (Function.update inv.stage d (inv.stage d + 1)) d lp := by
                              rcases hmode with rfl | rfl
                              · unfold flagWrittenOnce; simp only [Function.update_self]
                                unfold stZeroFlag; have := lp.isLt; omega
                              · unfold flagWrittenOnce
                                have h0 : stSendFired .noZero g 0 (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) := by
                                  have : stSendFired .noZero g 0 (g.localRankOf d) ≤
                                      stSendFired .noZero g k (g.localRankOf d) := by
                                    unfold stSendFired; omega
                                  omega
                                by_cases hsr : g.peerOf d lp = d
                                · rw [hsr, Function.update_self]; rw [hsr] at h0; omega
                                · rwa [Function.update_of_ne hsr]
                            rw [if_neg (by rintro (rfl | hnot); exact absurd hk_lt (by omega); exact hnot hfw)]
                            rw [if_neg]
                            rintro ⟨k', hk', hs', hd'⟩
                            simp only [Function.update_self] at hd'
                            by_cases hle' : k' ≤ k
                            · have : stRecvFired mode g k' lp ≤ stRecvFired mode g k lp := by
                                unfold stRecvFired; have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hle'; omega
                              omega
                            · have hgt' : k < k' := by omega
                              have hs_old : stSendFired mode g k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp) := by
                                by_cases hsr : g.peerOf d lp = d
                                · rw [hsr, Function.update_self] at hs'; rw [hsr]
                                  have hne_st : inv.stage d + 1 ≠ stSendFired mode g k' (g.localRankOf d) := by
                                    intro heq
                                    have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait d k' hk' (g.localRankOf d))
                                      trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                    rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                      <;> try cases hbad
                                    omega
                                  omega
                                · rwa [Function.update_of_ne hsr] at hs'
                              have hcw : roundWaitSt mode g (2 * k + 2) ≤ inv.stage (g.peerOf d lp) := by
                                have hmul : (k + 1) * ownRankHalfStride mode Bool.true g ≤
                                    k' * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ (by omega)
                                unfold roundWaitSt stCloseWait; rw [if_neg (by omega)]
                                have hdiv2 : (2 * k + 2) / 2 - 1 = k := by omega
                                rw [hdiv2]; unfold stSendFired at hs_old; omega
                              have hca := inv.phase_lock (2 * k + 2) (by omega) (by omega) ⟨_, hcw⟩ d
                              unfold roundArrSt stCloseArr at hca; rw [if_neg (by omega)] at hca
                              have hdiv2 : (2 * k + 2) / 2 - 1 = k := by omega
                              rw [hdiv2] at hca; omega
                          · have hne_cell : g.flagCell d lp' ≠ g.flagCell r lp := fun h => hsame (g.flagCell_inj h)
                            rw [w.read_other _ _ _ _ hne_cell, inv.flag_mem d lp']
                            by_cases hK : K = 0
                            · subst hK; simp [expectedFlagCellOR]
                            · unfold expectedFlagCellOR
                              have hfw_iff : flagWrittenOnce mode g (Function.update inv.stage r (inv.stage r + 1)) d lp' ↔
                                  flagWrittenOnce mode g inv.stage d lp' := by
                                rcases hmode with rfl | rfl
                                · unfold flagWrittenOnce
                                  by_cases hdr : d = r
                                  · subst hdr; simp only [Function.update_self]
                                    have : stZeroFlag g 0 lp' ≤ inv.stage d := by unfold stZeroFlag; have := lp'.isLt; omega
                                    omega
                                  · simp [Function.update_of_ne hdr]
                                · unfold flagWrittenOnce
                                  by_cases hsr : g.peerOf d lp' = r
                                  · rw [hsr, Function.update_self]
                                    have : stSendFired .noZero g 0 (g.localRankOf d) ≤ inv.stage r := by
                                      unfold stSendFired; have := (g.localRankOf d).isLt; omega
                                    omega
                                  · simp [Function.update_of_ne hsr]
                              have hex_iff : (∃ k', k' < K ∧ stSendFired mode g k' (g.localRankOf d) ≤
                                    Function.update inv.stage r (inv.stage r + 1) (g.peerOf d lp') ∧
                                    Function.update inv.stage r (inv.stage r + 1) d < stRecvFired mode g k' lp') ↔
                                  (∃ k', k' < K ∧ stSendFired mode g k' (g.localRankOf d) ≤ inv.stage (g.peerOf d lp') ∧
                                    inv.stage d < stRecvFired mode g k' lp') := by
                                have hns : ∀ k' t', k' < K → inv.stage r + 1 ≠ stSendFired mode g k' t' := by
                                  intro k' t' hk' heq
                                  have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' t')
                                    trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                  rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                    <;> try cases hbad
                                  omega
                                constructor <;> rintro ⟨k', hk', hs, hd⟩ <;> refine ⟨k', hk', ?_, ?_⟩
                                · by_cases hsr : g.peerOf d lp' = r
                                  · rw [hsr, Function.update_self] at hs; rw [hsr]; have := hns k' (g.localRankOf d) hk'; omega
                                  · rwa [Function.update_of_ne hsr] at hs
                                · by_cases hdr : d = r
                                  · subst hdr; simp only [Function.update_self] at hd; omega
                                  · rwa [Function.update_of_ne hdr] at hd
                                · by_cases hsr : g.peerOf d lp' = r
                                  · rw [hsr, Function.update_self]; rw [hsr] at hs; omega
                                  · rwa [Function.update_of_ne hsr]
                                · by_cases hdr : d = r
                                  · subst hdr; simp only [Function.update_self]
                                    have hlp_ne : lp' ≠ lp := fun h => hsame ⟨rfl, h⟩
                                    have hne_st : inv.stage d + 1 ≠ stRecvFired mode g k' lp' := by
                                      intro heq
                                      have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait d k' hk' lp')
                                        trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                                      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hrw_eq | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                                        <;> try cases hbad
                                      injection hrw_eq with _ _ hlp_eq; exact hlp_ne hlp_eq
                                    omega
                                  · rwa [Function.update_of_ne hdr]
                              simp only [hfw_iff, hex_iff])
                        (hpay_of_mem _ (fun q => by dsimp only [d3ReuseOwnRankLaunch]; rw [hbm]; exact w.read_other _ _ _ _ (by simp [payloadCell, D3Geom.flagCell])))
                        (hobs_of_mem _ (fun q t' k' _ => by dsimp only [d3ReuseOwnRankLaunch]; rw [hbm]; exact w.read_other _ _ _ _ (by simp [D3Geom.obsCell, D3Geom.flagCell])))
                        (fun q hnf hnp hno => by
                          dsimp only [d3ReuseOwnRankLaunch]; rw [hbm, w.read_other _ _ _ _ (hnf _ _)]
                          exact inv.exterior_mem q hnf hnp hno)
                        (by
                          rw [htr]
                          exact rosterDiscipline_append_nonBarrier
                            (rosterDiscipline_append_nonBarrier inv.roster_ok _
                              (fun _ _ b hb => by simp [recvCasHead, Event.bump?] at hb)
                              (fun c hc _ _ _ h => by
                                simp only [recvCasHead, Event.wait.injEq] at h
                                rcases h with ⟨rfl, _⟩; exact hc))
                            _ (fun c hc b hb => by
                                simp only [Event.bump?, Option.some.injEq] at hb; subst hb
                                intro h; subst h; exact hc)
                            (fun _ _ _ _ _ h => nomatch h))⟩
            · rw [dif_neg hrecv] at hnext
              by_cases hca : rem = zeroSteps mode g + 2 + 2 * g.localWorldSize
              · -- Case 3f: `closeArr`
                rw [if_pos hca] at hnext
                simp only [Next.emitGroup.injEq] at hnext
                rcases hnext with ⟨rfl, rfl, rfl⟩
                cases hfg with
                | cons _ _ _ hfire hfg_nil =>
                  cases hfg_nil
                  cases hfire with
                  | bump _ _ old _ =>
                  have hmem_eq : bumpMem (d3ReuseOwnRankLaunch mode Bool.true reach g K w).cells c.mem
                      ⟨peBarCounter, .add, 1, .shmem .release⟩ old = c.mem := rfl
                  have htr : ∀ (m' : DistState), Machine.trace ⟨m',
                      c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩], c.pending⟩ =
                      c.trace ++ [(ctaAgent r, peArriveEv)] := fun _ => by
                    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                  have hst_ca : inv.stage r + 1 = stCloseArr mode g k := by unfold stCloseArr; omega
                  obtain ⟨harr_before, harr_after⟩ := ownStageArrivals_at_closeArr mode g hk_lt
                  have hst_prev : inv.stage r = stCloseArr mode g k - 1 := by omega
                  have hprev_rost : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 0 ∨
                      (ctaAgent r, peWaitEv (Trace.arrivals c.trace (ctaAgent r) peBarCounter * g.W)) ∈ c.trace := by
                    right
                    rw [inv.arrivals_eq r, hst_prev, harr_before]
                    have how : stOpenWait mode g k ≤ inv.stage r := by unfold stOpenWait; omega
                    obtain ⟨idx, hidx⟩ := inv.has_tag (.openWait r k hk_lt) trivial how
                    have hilt : idx < inv.tags.length := by
                      by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx; cases hidx
                    have hmem_tag : OwnRankTag.openWait r k hk_lt ∈ inv.tags := by
                      rw [List.getElem?_eq_getElem hilt, Option.some.injEq] at hidx
                      rw [← hidx]; exact List.getElem_mem hilt
                    have hmem_occ : (OwnRankTag.openWait r k hk_lt).toOcc ∈ c.history := by
                      rw [inv.tags_eq]; exact List.mem_map.mpr ⟨_, hmem_tag, rfl⟩
                    exact List.mem_filterMap.mpr ⟨_, hmem_occ, rfl⟩
                  refine ⟨mkStepInv1 inv r (.closeArr r k hk_lt) (by omega) rfl hst_ca.symm
                    (fun _ _ _ _ h => nomatch h)
                    (fun tag hmile hrk hsa => by
                      have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
                      rcases this with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, h2, _⟩ | ⟨_, h2, _⟩ | ⟨_, heq⟩ | ⟨h1, _⟩
                      · omega
                      · omega
                      · omega
                      · omega
                      · omega
                      · exact heq
                      · omega)
                    (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty rfl
                    (fun q => by
                      rw [htr, arrivals_append_arrive]
                      by_cases hqr : q = r
                      · subst hqr; rw [if_pos rfl, Function.update_self, inv.arrivals_eq q, hst_ca, hst_prev, harr_before, harr_after]
                      · rw [if_neg (mt ctaAgent_inj (Ne.symm hqr)), Function.update_of_ne hqr, inv.arrivals_eq q])
                    (by
                      rw [htr, counter_value_append_arrive, inv.bar_count]
                      have hupd := sum_finRange_update (fun q => ownStageArrivals mode g K (inv.stage q)) r
                        (ownStageArrivals mode g K (inv.stage r + 1))
                      have hfn : (fun q => ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q)) =
                          Function.update (fun q => ownStageArrivals mode g K (inv.stage q)) r
                            (ownStageArrivals mode g K (inv.stage r + 1)) := by
                        funext q; by_cases hqr : q = r
                        · subst hqr; simp only [Function.update_self]
                        · rw [Function.update_of_ne hqr, Function.update_of_ne hqr]
                      rw [hfn]
                      have hval1 : ownStageArrivals mode g K (inv.stage r) = 2 * k + 1 := by rw [hst_prev, harr_before]
                      have hval2 : ownStageArrivals mode g K (inv.stage r + 1) = 2 * k + 2 := by rw [hst_ca, harr_after]
                      rw [hval1] at hupd; rw [hval2] at hupd ⊢; omega)
                    (phase_lock_of_nonWait inv r (fun m hm1 hm2 heq => by
                      unfold roundWaitSt at heq; split_ifs at heq with hodd
                      · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait r (m / 2) (by omega))
                          trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega
                      · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait r (m / 2 - 1) (by omega))
                          trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩
                          <;> try cases hbad
                        omega))
                    (fun i hi k' hk' r₁ r₂ hdisj => by
                      rcases hdisj with ⟨h1, _⟩ | ⟨h1, h2⟩
                      · cases h1
                      · injection h1 with hr_eq hk_eq; subst hr_eq; subst hk_eq
                        have hst_w := inv.tag_stage i hi
                        rw [h2] at hst_w; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf] at hst_w
                        have hca' := inv.phase_lock (2 * k + 2) (by omega) (by omega)
                          ⟨r₂, by simp only [roundWaitSt, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                            show (2 * k + 2) / 2 - 1 = k by omega]; exact hst_w⟩ r
                        simp only [roundArrSt, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                          show (2 * k + 2) / 2 - 1 = k by omega] at hca'
                        omega)
                    (k11_order_of_nonRecv inv r (fun k' lp' hk' heq => by
                      have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                        trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                        <;> try cases hbad
                      omega))
                    (fun _ _ _ _ _ _ h => nomatch h)
                    (fun _ _ _ _ _ _ h => nomatch h)
                    (fun d lp => by
                      rw [hmem_eq, inv.flag_mem d lp]
                      exact (expectedFlagCellOR_eq_of_no_flag_boundary r
                        (fun lp' hm => by
                          intro heq; subst hm
                          have h1 := (milestone_eq_of_stageAfter_eq (tag := .zeroFlag r 0 (by omega) lp')
                            rfl hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; unfold stZeroFlag at heq; omega)
                          rcases h1 with ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                            <;> try cases hbad
                          omega)
                        (fun k' t' hk' heq => by
                          have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' t')
                            trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                          rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                            <;> try cases hbad
                          omega)
                        (fun k' lp' hk' heq => by
                          have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                            trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                          rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                            <;> try cases hbad
                          omega) d lp).symm)
                    (hpay_of_mem _ (fun _ => by rw [hmem_eq]))
                    (hobs_of_mem _ (fun _ _ _ _ => by rw [hmem_eq]))
                    (fun q hnf hnp hno => by rw [hmem_eq]; exact inv.exterior_mem q hnf hnp hno)
                    (by rw [htr]; exact rosterDiscipline_append_arrive mode reach g K w inv.roster_ok hprev_rost)⟩
              · -- Case 3g: `closeWait`
                rw [if_neg hca] at hnext
                have hcw_rem : rem = zeroSteps mode g + 3 + 2 * g.localWorldSize := by omega
                simp only [Next.emitGroup.injEq] at hnext
                rcases hnext with ⟨rfl, rfl, rfl⟩
                cases hfg with
                | cons _ _ _ hfire hfg_nil =>
                  cases hfg_nil
                  cases hfire with
                  | wait _ _ _ _ _ old hread henab =>
                    simp only [Machine.count?, peBarCounter, Option.some.injEq] at hread
                    subst hread
                    simp only [Cmp.holds] at henab
                    change (2 * k + 2) * g.W ≤ Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount c.trace peBarCounter at henab
                    rw [inv.bar_count] at henab
                    have htr : ∀ (m' : DistState), Machine.trace ⟨m',
                        c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩], c.pending⟩ =
                        c.trace ++ [(ctaAgent r, peWaitEv ((2 * k + 2) * g.W))] := fun _ => by
                      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                    have hst_cw : inv.stage r + 1 = stCloseWait mode g k := by
                      unfold stCloseWait; rw [Nat.add_mul, Nat.one_mul]; omega
                    have hno_arr : ∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr mode g k' ∧
                        inv.stage r + 1 ≠ stCloseArr mode g k' := by
                      intro k' hk'; constructor <;> intro heq
                      · have h1 := (milestone_eq_of_stageAfter_eq (tag := .openArr r k' hk') trivial hk_lt rfl hrem_lt).2
                          (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega
                      · have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeArr r k' hk') trivial hk_lt rfl hrem_lt).2
                          (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega
                    have harr_same : ∀ q, ownStageArrivals mode g K (Function.update inv.stage r (inv.stage r + 1) q) =
                        ownStageArrivals mode g K (inv.stage q) := by
                      intro q
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self]
                        exact ownStageArrivals_unchanged mode g K (inv.stage q) hno_arr
                      · rw [Function.update_of_ne hqr]
                    have harr_r : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 2 * k + 2 := by
                      rw [inv.arrivals_eq r]
                      have hge := (ownStageArrivals_ge_iff mode g K (m := 2 * k + 2) (by omega) (by omega) (inv.stage r)).mpr
                        (by simp only [roundArrSt, stCloseArr, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                              show (2 * k + 2) / 2 - 1 = k by omega]; omega)
                      by_cases hlast : k + 1 = K
                      · have hle := ownStageArrivals_le mode g K (inv.stage r); omega
                      · have hle := ownStageArrivals_le_of_lt_roundArr mode g K (m := 2 * k + 3) (st := inv.stage r) (by omega) (by omega)
                          (by simp only [roundArrSt, stOpenArr, show (2 * k + 3) % 2 = 1 by omega, ↓reduceIte,
                                show (2 * k + 3) / 2 = k + 1 by omega]
                              rw [Nat.add_mul, Nat.one_mul]; omega)
                        omega
                    refine ⟨mkStepInv1 inv r (.closeWait r k hk_lt) (by omega) rfl hst_cw.symm
                      (fun _ _ _ _ h => nomatch h)
                      (fun tag hmile hrk hsa => by
                        have := (milestone_eq_of_stageAfter_eq hmile hk_lt hrk hrem_lt).2 (by omega)
                        rcases this with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, h2, _⟩ | ⟨_, h2, _⟩ | ⟨h1, _⟩ | ⟨_, heq⟩
                        · omega
                        · omega
                        · omega
                        · omega
                        · omega
                        · omega
                        · exact heq)
                      (hpc_after _ (fun _ => rfl)) hpc_oth inv.pending_empty rfl
                      (fun q => by
                        rw [htr, arrivals_append_nonArrive (by simp [peWaitEv, Event.bump?]), harr_same]; exact inv.arrivals_eq q)
                      (by
                        rw [htr, counter_value_append_nonBump (by intro b hb; simp [peWaitEv, Event.bump?] at hb), inv.bar_count]
                        congr 1; exact List.map_congr_left fun q _ => (harr_same q).symm)
                      (phase_lock_of_wait inv r (2 * k + 2) (by omega) (by omega)
                        (by simp only [roundWaitSt, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                              show (2 * k + 2) / 2 - 1 = k by omega]; exact hst_cw)
                        henab)
                      (fun _ _ _ _ _ _ h => by rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
                      (k11_order_of_nonRecv inv r (fun k' lp' hk' heq => by
                        have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                          trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                        rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                          <;> try cases hbad
                        omega))
                      (fun _ _ _ _ _ _ h => nomatch h)
                      (fun _ _ _ _ _ _ h => nomatch h)
                      (fun d lp => by
                        rw [inv.flag_mem d lp]
                        exact (expectedFlagCellOR_eq_of_no_flag_boundary r
                          (fun lp' hm => by
                            intro heq; subst hm
                            have h1 := (milestone_eq_of_stageAfter_eq (tag := .zeroFlag r 0 (by omega) lp')
                              rfl hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; unfold stZeroFlag at heq; omega)
                            rcases h1 with ⟨hbad, _, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                              <;> try cases hbad
                            omega)
                          (fun k' t' hk' heq => by
                            have h1 := (milestone_eq_of_stageAfter_eq (tag := .sendWait r k' hk' t')
                              trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                              <;> try cases hbad
                            omega)
                          (fun k' lp' hk' heq => by
                            have h1 := (milestone_eq_of_stageAfter_eq (tag := .recvWait r k' hk' lp')
                              trivial hk_lt rfl hrem_lt).2 (by dsimp only [OwnRankTag.stageAfter]; omega)
                            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                              <;> try cases hbad
                            omega) d lp).symm)
                      (hpay_of_mem _ (fun _ => rfl))
                      (hobs_of_mem _ (fun _ _ _ _ => rfl))
                      inv.exterior_mem
                      (by rw [htr]; exact rosterDiscipline_append_wait mode reach g K w inv.roster_ok (by omega) harr_r)⟩

private theorem ownRankInv_of_run {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    (hInit : InitOk mode g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) sched f) :
    Nonempty (OwnRankInv mode reach g K w σ f) := by
  have go : ∀ {s u : Config Nat} {cs : Schedule},
      Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w) s cs u →
      Nonempty (OwnRankInv mode reach g K w σ s) →
      Nonempty (OwnRankInv mode reach g K w σ u) := by
    intro s u cs r
    induction r with
    | nil => exact id
    | cons first _ ih =>
      intro ⟨inv⟩
      exact ih (ownRankInv_step hmode hInit inv first)
  exact go run ⟨ownRankInv_init mode reach g K w σ⟩

/-! ## 5. Unconditional `SoundLaunch` (for all initial states, including dirty states) -/

/-- Lightweight structural invariant needing no initial-flag hypothesis (`InitOk`),
proving `nestedPath`, `uniqueThreadPath`, and `RosterDiscipline` for `SoundLaunch`. -/
private structure RostInv (mode : FlagZeroMode) (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (c : Config Nat) : Type where
  stage : Fin g.W → Nat
  stage_le : ∀ r, stage r ≤ 2 * (K * ownRankStride mode Bool.true g) + 1
  pc_rank : ∀ r, c.pc (ctaAgent r) = cursorAtStage mode g K r (stage r)
  pc_other : ∀ a, a ∉ peRoster g.W → c.pc a = none
  pending_empty : c.pending = []
  hist_owner : ∀ x ∈ c.history, ∃ r : Fin g.W, x.program? = some (ctaAgent r) ∧ x.owner = ctaAgent r
  arrivals_eq : ∀ r, Trace.arrivals c.trace (ctaAgent r) peBarCounter = ownStageArrivals mode g K (stage r)
  has_openWait : ∀ r k, k < K → stOpenWait mode g k ≤ stage r →
    (ctaAgent r, peWaitEv ((2 * k + 1) * g.W)) ∈ c.trace
  has_closeWait : ∀ r k, k < K → stCloseWait mode g k ≤ stage r →
    (ctaAgent r, peWaitEv ((2 * k + 2) * g.W)) ∈ c.trace
  roster_ok : RosterDiscipline (d3ReuseOwnRankLaunch mode Bool.true reach g K w) c.trace

private def rostInv_init (mode : FlagZeroMode) (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (σ : DistState) :
    RostInv mode reach g K w ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) where
  stage _ := 0
  stage_le _ := Nat.zero_le _
  pc_rank r := (ownRankInv_init mode reach g K w σ).pc_rank r
  pc_other a ha := (ownRankInv_init mode reach g K w σ).pc_other a ha
  pending_empty := rfl
  hist_owner _ hx := nomatch hx
  arrivals_eq r := (ownRankInv_init mode reach g K w σ).arrivals_eq r
  has_openWait _ _ _ h := by exfalso; unfold stOpenWait at h; omega
  has_closeWait _ _ _ h := by
    exfalso; have := ownRankHalfStride_eq mode g; unfold stCloseWait at h
    rw [Nat.add_mul, Nat.one_mul] at h; omega
  roster_ok := (ownRankInv_init mode reach g K w σ).roster_ok

private theorem rostInv_step {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {c c' : Config Nat} {ch : Choice}
    (inv : RostInv mode reach g K w c)
    (mv : step (d3ReuseOwnRankLaunch mode Bool.true reach g K w) c ch c') :
    Nonempty (RostInv mode reach g K w c') := by
  have hH := ownRankHalfStride_eq mode g
  have hS : ownRankStride mode Bool.true g = zeroSteps mode g + 2 * g.localWorldSize + 4 := by
    unfold ownRankStride; simp only [↓reduceIte]
  cases mv with
  | @deliver _ _ _ _ _ hout =>
    rw [inv.pending_empty] at hout; simp at hout
  | @segment a pc seg mem atPC _ _ _ _ =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hna; rw [inv.pc_other a hna] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    have hpc_eq := atPC; rw [inv.pc_rank r] at hpc_eq
    obtain ⟨hst_le, heven, hpc_div⟩ := cursorAtStage_even mode g K r hpc_eq
    have htr : Machine.trace ⟨mem, c.history ++ [.segment (ctaAgent r) (seg.reads c.mem) (seg.writes c.mem)],
        c.pending⟩ = c.trace := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hno_arr : ∀ k, k < K → inv.stage r + 1 ≠ stOpenArr mode g k ∧ inv.stage r + 1 ≠ stCloseArr mode g k := by
      intro k _; have := mul_halfStride_even mode g k; unfold stOpenArr stCloseArr; omega
    refine ⟨{
      stage := Function.update inv.stage r (inv.stage r + 1)
      stage_le := fun q => by
        by_cases hqr : q = r
        · subst hqr; simp; omega
        · rw [Function.update_of_ne hqr]; exact inv.stage_le q
      pc_rank := fun q => by
        dsimp only
        by_cases hqr : q = r
        · subst hqr; simp only [Function.update_self, d3ReuseOwnRankLaunch_program_rank]
          unfold cursorAtStage
          by_cases hlt : inv.stage q < 2 * (K * ownRankStride mode Bool.true g)
          · rw [if_pos (by omega), if_neg (by omega), show (inv.stage q + 1) / 2 = pc by omega]; rfl
          · rw [if_neg (by omega), if_neg (by omega)]
            unfold rankProgramOwnRank; dsimp only; rw [if_neg (by omega)]; rfl
        · rw [Function.update_of_ne (mt ctaAgent_inj hqr), Function.update_of_ne hqr]; exact inv.pc_rank q
      pc_other := fun b hb => by
        dsimp only
        rw [Function.update_of_ne (fun (h : b = ctaAgent r) => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩))]
        exact inv.pc_other b hb
      pending_empty := inv.pending_empty
      hist_owner := fun x hx => by
        rcases List.mem_append.mp hx with h1 | h2
        · exact inv.hist_owner x h1
        · simp only [List.mem_singleton] at h2; subst h2; exact ⟨r, rfl, rfl⟩
      arrivals_eq := fun q => by
        rw [htr]
        by_cases hqr : q = r
        · subst hqr; simp only [Function.update_self, ownStageArrivals_unchanged mode g K _ hno_arr]
          exact inv.arrivals_eq q
        · rw [Function.update_of_ne hqr]; exact inv.arrivals_eq q
      has_openWait := fun q k hk hle => by
        rw [htr]
        by_cases hqr : q = r
        · subst hqr; simp only [Function.update_self] at hle
          have := mul_halfStride_even mode g k
          have hne : inv.stage q + 1 ≠ stOpenWait mode g k := by unfold stOpenWait; omega
          exact inv.has_openWait q k hk (by omega)
        · rw [Function.update_of_ne hqr] at hle; exact inv.has_openWait q k hk hle
      has_closeWait := fun q k hk hle => by
        rw [htr]
        by_cases hqr : q = r
        · subst hqr; simp only [Function.update_self] at hle
          have := mul_halfStride_even mode g (k + 1)
          have hne : inv.stage q + 1 ≠ stCloseWait mode g k := by unfold stCloseWait; omega
          exact inv.has_closeWait q k hk (by omega)
        · rw [Function.update_of_ne hqr] at hle; exact inv.has_closeWait q k hk hle
      roster_ok := by rw [htr]; exact inv.roster_ok
    }⟩
  | @fire a hd tl kCont final vals atPC _ hfg =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hna; rw [inv.pc_other a hna] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    have hpc_eq := atPC; rw [inv.pc_rank r] at hpc_eq
    obtain ⟨hst_lt, hodd, hnext⟩ := cursorAtStage_odd mode g K r hpc_eq
    set pc := inv.stage r / 2
    have hpc_lt : pc < K * ownRankStride mode Bool.true g := by omega
    obtain ⟨h2pc, hk_lt, hrem_lt⟩ := stage_div_mod_of_pc hpc_lt
    set k := pc / ownRankStride mode Bool.true g
    set rem := pc % ownRankStride mode Bool.true g
    have hst_eq : inv.stage r = k * ownRankHalfStride mode Bool.true g + 2 * rem + 1 := by omega
    have hpc_after : ∀ (kCont' : List (Option MemCell) → Nat), (∀ vs, kCont' vs = pc + 1) →
        ∀ q, Function.update c.pc (ctaAgent r) (some (.ready (kCont' vals))) (ctaAgent q) =
          cursorAtStage mode g K q (Function.update inv.stage r (inv.stage r + 1) q) := by
      intro kCont' hkC q
      by_cases hqr : q = r
      · subst hqr; simp only [Function.update_self, hkC]
        unfold cursorAtStage
        by_cases hlt1 : inv.stage q + 1 < 2 * (K * ownRankStride mode Bool.true g)
        · rw [if_pos hlt1, if_pos (by omega)]; congr 2; omega
        · rw [if_neg hlt1, if_pos (by omega)]; congr 2; omega
      · rw [Function.update_of_ne (mt ctaAgent_inj hqr), Function.update_of_ne hqr]; exact inv.pc_rank q
    have hpc_oth : ∀ b, b ∉ peRoster g.W →
        Function.update c.pc (ctaAgent r) (some (.ready (kCont vals))) b = none := by
      intro b hb; rw [Function.update_of_ne (fun (h : b = ctaAgent r) => hb (h ▸ mem_peRoster_iff.mpr ⟨r, rfl⟩))]
      exact inv.pc_other b hb
    -- Helper: single non-barrier fire step
    have mkNonBar1 : ∀ (ev : Event) (data : AccessValue),
        final.pending = [] →
        final.history = c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, ev, data⟩] →
        (∀ vs, kCont vs = pc + 1) →
        (∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr mode g k' ∧ inv.stage r + 1 ≠ stCloseArr mode g k') →
        (∀ k', k' < K → inv.stage r + 1 ≠ stOpenWait mode g k') →
        (∀ k', k' < K → inv.stage r + 1 ≠ stCloseWait mode g k') →
        (∀ b, ev.bump? = some b → b.counter ≠ peBarCounter) →
        (∀ c, c.IsBarrier → ∀ b, ev.bump? = some b → b.counter ≠ c) →
        (∀ c, c.IsBarrier → ∀ cmp n m, ev ≠ .wait c cmp n m) →
        Nonempty (RostInv mode reach g K w { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (kCont vals))) }) := by
      intro ev data hpend hhist hkC hno_arr hno_ow hno_cw hnb1 hnb2 hnw
      have htr : ({ final with pc := Function.update c.pc (ctaAgent r) (some (.ready (kCont vals))) } : Config Nat).trace =
          c.trace ++ [(ctaAgent r, ev)] := by
        simp [Machine.trace, hhist, List.filterMap_append, Occurrence.event?]
      refine ⟨{
        stage := Function.update inv.stage r (inv.stage r + 1)
        stage_le := fun q => by
          by_cases hqr : q = r
          · subst hqr; simp; omega
          · rw [Function.update_of_ne hqr]; exact inv.stage_le q
        pc_rank := hpc_after kCont hkC
        pc_other := hpc_oth
        pending_empty := hpend
        hist_owner := fun x hx => by
          rw [hhist] at hx
          rcases List.mem_append.mp hx with h1 | h2
          · exact inv.hist_owner x h1
          · simp only [List.mem_singleton] at h2; subst h2; exact ⟨r, rfl, rfl⟩
        arrivals_eq := fun q => by
          rw [htr, arrivals_append_nonArrive (by
            rintro ⟨_, hb⟩
            cases hev : ev.bump? with
            | none => rw [hev] at hb; cases hb
            | some b => rw [hev] at hb; simp at hb; exact hnb1 b hev hb)]
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self, ownStageArrivals_unchanged mode g K _ hno_arr]
            exact inv.arrivals_eq q
          · rw [Function.update_of_ne hqr]; exact inv.arrivals_eq q
        has_openWait := fun q k' hk' hle => by
          rw [htr]; apply List.mem_append_left
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self] at hle
            have := hno_ow k' hk'; exact inv.has_openWait q k' hk' (by omega)
          · rw [Function.update_of_ne hqr] at hle; exact inv.has_openWait q k' hk' hle
        has_closeWait := fun q k' hk' hle => by
          rw [htr]; apply List.mem_append_left
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self] at hle
            have := hno_cw k' hk'; exact inv.has_closeWait q k' hk' (by omega)
          · rw [Function.update_of_ne hqr] at hle; exact inv.has_closeWait q k' hk' hle
        roster_ok := by rw [htr]; exact rosterDiscipline_append_nonBarrier inv.roster_ok _ hnb2 hnw
      }⟩
    -- Helper: two-event non-barrier fire step (sendCas / recvCas)
    have mkNonBar2 : ∀ (ev1 ev2 : Event),
        final.pending = [] →
        final.history = c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, ev1, .noValue⟩,
                                      .issued (ctaAgent r) ⟨ctaAgent r, ev2, .noValue⟩] →
        (∀ vs, kCont vs = pc + 1) →
        (∀ k', k' < K → inv.stage r + 1 ≠ stOpenArr mode g k' ∧ inv.stage r + 1 ≠ stCloseArr mode g k') →
        (∀ k', k' < K → inv.stage r + 1 ≠ stOpenWait mode g k') →
        (∀ k', k' < K → inv.stage r + 1 ≠ stCloseWait mode g k') →
        (∀ b, ev1.bump? = some b → b.counter ≠ peBarCounter) →
        (∀ b, ev2.bump? = some b → b.counter ≠ peBarCounter) →
        (∀ c, c.IsBarrier → ∀ b, ev1.bump? = some b → b.counter ≠ c) →
        (∀ c, c.IsBarrier → ∀ cmp n m, ev1 ≠ .wait c cmp n m) →
        (∀ c, c.IsBarrier → ∀ b, ev2.bump? = some b → b.counter ≠ c) →
        (∀ c, c.IsBarrier → ∀ cmp n m, ev2 ≠ .wait c cmp n m) →
        Nonempty (RostInv mode reach g K w { final with pc := Function.update c.pc (ctaAgent r) (some (.ready (kCont vals))) }) := by
      intro ev1 ev2 hpend hhist hkC hno_arr hno_ow hno_cw h1a h2a h1b h1w h2b h2w
      have htr : ({ final with pc := Function.update c.pc (ctaAgent r) (some (.ready (kCont vals))) } : Config Nat).trace =
          (c.trace ++ [(ctaAgent r, ev1)]) ++ [(ctaAgent r, ev2)] := by
        simp [Machine.trace, hhist, List.filterMap_append, Occurrence.event?, List.append_assoc]
      refine ⟨{
        stage := Function.update inv.stage r (inv.stage r + 1)
        stage_le := fun q => by
          by_cases hqr : q = r
          · subst hqr; simp; omega
          · rw [Function.update_of_ne hqr]; exact inv.stage_le q
        pc_rank := hpc_after kCont hkC
        pc_other := hpc_oth
        pending_empty := hpend
        hist_owner := fun x hx => by
          rw [hhist] at hx
          rcases List.mem_append.mp hx with h1 | h2
          · exact inv.hist_owner x h1
          · simp only [List.mem_cons, List.not_mem_nil, or_false] at h2
            rcases h2 with rfl | rfl <;> exact ⟨r, rfl, rfl⟩
        arrivals_eq := fun q => by
          rw [htr,
            arrivals_append_nonArrive (by
              rintro ⟨_, hb⟩
              cases hev : ev2.bump? with
              | none => rw [hev] at hb; cases hb
              | some b => rw [hev] at hb; simp at hb; exact h2a b hev hb),
            arrivals_append_nonArrive (by
              rintro ⟨_, hb⟩
              cases hev : ev1.bump? with
              | none => rw [hev] at hb; cases hb
              | some b => rw [hev] at hb; simp at hb; exact h1a b hev hb)]
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self, ownStageArrivals_unchanged mode g K _ hno_arr]
            exact inv.arrivals_eq q
          · rw [Function.update_of_ne hqr]; exact inv.arrivals_eq q
        has_openWait := fun q k' hk' hle => by
          rw [htr]; apply List.mem_append_left; apply List.mem_append_left
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self] at hle
            have := hno_ow k' hk'; exact inv.has_openWait q k' hk' (by omega)
          · rw [Function.update_of_ne hqr] at hle; exact inv.has_openWait q k' hk' hle
        has_closeWait := fun q k' hk' hle => by
          rw [htr]; apply List.mem_append_left; apply List.mem_append_left
          by_cases hqr : q = r
          · subst hqr; simp only [Function.update_self] at hle
            have := hno_cw k' hk'; exact inv.has_closeWait q k' hk' (by omega)
          · rw [Function.update_of_ne hqr] at hle; exact inv.has_closeWait q k' hk' hle
        roster_ok := by
          rw [htr]
          exact rosterDiscipline_append_nonBarrier
            (rosterDiscipline_append_nonBarrier inv.roster_ok _ h1b h1w) _ h2b h2w
      }⟩
    -- Reusable non-equality helper via `milestone_eq_of_stageAfter_eq`
    have ne_oa : ∀ k', k' < K → rem ≠ zeroSteps mode g → inv.stage r + 1 ≠ stOpenArr mode g k' := by
      intro k' hk' hne heq
      have h1 := (milestone_eq_of_stageAfter_eq (tag := .openArr r k' hk') trivial hk_lt rfl hrem_lt).2
        (by dsimp only [OwnRankTag.stageAfter]; omega)
      rcases h1 with ⟨_, _, hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
        <;> try cases hbad
      exact hne hbad
    have ne_ca : ∀ k', k' < K → rem ≠ zeroSteps mode g + 2 + 2 * g.localWorldSize →
        inv.stage r + 1 ≠ stCloseArr mode g k' := by
      intro k' hk' hne heq
      have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeArr r k' hk') trivial hk_lt rfl hrem_lt).2
        (by dsimp only [OwnRankTag.stageAfter]; omega)
      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨hbad, _⟩ | ⟨_, hbad⟩
        <;> try cases hbad
      exact hne hbad
    have ne_ow : ∀ k', k' < K → rem ≠ zeroSteps mode g + 1 → inv.stage r + 1 ≠ stOpenWait mode g k' := by
      intro k' hk' hne heq
      have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait r k' hk') trivial hk_lt rfl hrem_lt).2
        (by dsimp only [OwnRankTag.stageAfter]; omega)
      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
        <;> try cases hbad
      exact hne hbad
    have ne_cw : ∀ k', k' < K → rem ≠ zeroSteps mode g + 3 + 2 * g.localWorldSize →
        inv.stage r + 1 ≠ stCloseWait mode g k' := by
      intro k' hk' hne heq
      have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait r k' hk') trivial hk_lt rfl hrem_lt).2
        (by dsimp only [OwnRankTag.stageAfter]; omega)
      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨hbad, _⟩
        <;> try cases hbad
      exact hne hbad
    unfold rankProgramOwnRank at hnext; dsimp only at hnext; rw [if_pos hpc_lt] at hnext
    simp only [↓reduceIte] at hnext
    by_cases h0 : rem < zeroSteps mode g
    · rw [dif_pos h0] at hnext
      have hm_sys : mode = .sysAtomicZero := by
        rcases hmode with rfl | rfl
        · rfl
        · simp [zeroSteps] at h0
      subst hm_sys; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
      cases hfg with
      | cons _ _ _ hfire hfg_nil =>
        cases hfg_nil; cases hfire
        exact mkNonBar1 _ _ inv.pending_empty rfl (fun _ => rfl)
          (fun k' hk' => ⟨ne_oa k' hk' (by omega), ne_ca k' hk' (by omega)⟩)
          (fun k' hk' => ne_ow k' hk' (by omega)) (fun k' hk' => ne_cw k' hk' (by omega))
          (fun _ hb => by simp [Event.bump?] at hb)
          (fun _ _ _ hb => by simp [Event.bump?] at hb)
          (fun _ _ _ _ _ h => nomatch h)
    · rw [dif_neg h0] at hnext
      by_cases hz : rem = zeroSteps mode g
      · rw [dif_pos hz] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hfg_nil =>
          cases hfg_nil; cases hfire with
          | bump _ _ old _ =>
          have htr : ∀ (m' : DistState), Machine.trace ⟨m',
              c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩], c.pending⟩ =
              c.trace ++ [(ctaAgent r, peArriveEv)] := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          have hst_oa : inv.stage r + 1 = stOpenArr mode g k := by unfold stOpenArr; omega
          obtain ⟨harr_before, harr_after⟩ := ownStageArrivals_at_openArr mode g hk_lt
          have hst_prev : inv.stage r = stOpenArr mode g k - 1 := by omega
          have hprev_rost : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 0 ∨
              (ctaAgent r, peWaitEv (Trace.arrivals c.trace (ctaAgent r) peBarCounter * g.W)) ∈ c.trace := by
            rw [inv.arrivals_eq r, hst_prev, harr_before]
            cases hk0 : k with
            | zero => exact Or.inl rfl
            | succ k' =>
              right
              have heq_mul : 2 * k' + 2 = 2 * (k' + 1) := by omega
              rw [← heq_mul]
              exact inv.has_closeWait r k' (by rw [hk0] at hk_lt; omega)
                (by unfold stCloseWait; rw [Nat.add_mul, Nat.one_mul]; rw [hk0, Nat.add_mul, Nat.one_mul] at hst_eq; omega)
          refine ⟨{
            stage := Function.update inv.stage r (inv.stage r + 1)
            stage_le := fun q => by
              by_cases hqr : q = r
              · subst hqr; simp; omega
              · rw [Function.update_of_ne hqr]; exact inv.stage_le q
            pc_rank := hpc_after _ (fun _ => rfl)
            pc_other := hpc_oth
            pending_empty := inv.pending_empty
            hist_owner := fun x hx => by
              rcases List.mem_append.mp hx with h1 | h2
              · exact inv.hist_owner x h1
              · simp only [List.mem_singleton] at h2; subst h2; exact ⟨r, rfl, rfl⟩
            arrivals_eq := fun q => by
              rw [htr, arrivals_append_arrive]
              by_cases hqr : q = r
              · subst hqr; rw [if_pos rfl, Function.update_self, inv.arrivals_eq q, hst_oa, hst_prev, harr_before, harr_after]
              · rw [if_neg (mt ctaAgent_inj (Ne.symm hqr)), Function.update_of_ne hqr, inv.arrivals_eq q]
            has_openWait := fun q k' hk' hle => by
              rw [htr]; apply List.mem_append_left
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hle
                have := ne_ow k' hk' (by omega); exact inv.has_openWait q k' hk' (by omega)
              · rw [Function.update_of_ne hqr] at hle; exact inv.has_openWait q k' hk' hle
            has_closeWait := fun q k' hk' hle => by
              rw [htr]; apply List.mem_append_left
              by_cases hqr : q = r
              · subst hqr; simp only [Function.update_self] at hle
                have := ne_cw k' hk' (by omega); exact inv.has_closeWait q k' hk' (by omega)
              · rw [Function.update_of_ne hqr] at hle; exact inv.has_closeWait q k' hk' hle
            roster_ok := by rw [htr]; exact rosterDiscipline_append_arrive mode reach g K w inv.roster_ok hprev_rost
          }⟩
      · rw [dif_neg hz] at hnext
        by_cases hz1 : rem = zeroSteps mode g + 1
        · rw [dif_pos hz1] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
          cases hfg with
          | cons _ _ _ hfire hfg_nil =>
            cases hfg_nil; cases hfire with
            | wait _ _ _ _ _ _ _ _ =>
            have htr : Machine.trace ⟨c.mem,
                c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 1) * g.W), .noValue⟩], c.pending⟩ =
                c.trace ++ [(ctaAgent r, peWaitEv ((2 * k + 1) * g.W))] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            have harr_r : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 2 * k + 1 := by
              rw [inv.arrivals_eq r]
              have hge := (ownStageArrivals_ge_iff mode g K (m := 2 * k + 1) (by omega) (by omega) (inv.stage r)).mpr
                (by simp only [roundArrSt, stOpenArr, show (2 * k + 1) % 2 = 1 by omega, ↓reduceIte,
                      show (2 * k + 1) / 2 = k by omega]; omega)
              have hle := ownStageArrivals_le_of_lt_roundArr mode g K (m := 2 * k + 2) (st := inv.stage r) (by omega) (by omega)
                (by simp only [roundArrSt, stCloseArr, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                      show (2 * k + 2) / 2 - 1 = k by omega]; omega)
              omega
            refine ⟨{
              stage := Function.update inv.stage r (inv.stage r + 1)
              stage_le := fun q => by
                by_cases hqr : q = r
                · subst hqr; simp; omega
                · rw [Function.update_of_ne hqr]; exact inv.stage_le q
              pc_rank := hpc_after _ (fun _ => rfl)
              pc_other := hpc_oth
              pending_empty := inv.pending_empty
              hist_owner := fun x hx => by
                rcases List.mem_append.mp hx with h1 | h2
                · exact inv.hist_owner x h1
                · simp only [List.mem_singleton] at h2; subst h2; exact ⟨r, rfl, rfl⟩
              arrivals_eq := fun q => by
                rw [htr, arrivals_append_nonArrive (by simp [peWaitEv, Event.bump?])]
                by_cases hqr : q = r
                · subst hqr; simp only [Function.update_self,
                    ownStageArrivals_unchanged mode g K _ (fun k' hk' => ⟨ne_oa k' hk' (by omega), ne_ca k' hk' (by omega)⟩)]
                  exact inv.arrivals_eq q
                · rw [Function.update_of_ne hqr]; exact inv.arrivals_eq q
              has_openWait := fun q k' hk' hle => by
                rw [htr]
                by_cases hqr : q = r
                · subst hqr; simp only [Function.update_self] at hle
                  by_cases hkeq : k' = k
                  · subst hkeq; exact List.mem_append_right _ (List.mem_singleton.mpr rfl)
                  · have hne : inv.stage q + 1 ≠ stOpenWait mode g k' := by
                      intro heq
                      have h1 := (milestone_eq_of_stageAfter_eq (tag := .openWait q k' hk') trivial hk_lt rfl hrem_lt).2
                        (by dsimp only [OwnRankTag.stageAfter]; omega)
                      rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, how_eq⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩
                        <;> try cases hbad
                      injection how_eq with _ hkk; exact hkeq hkk
                    exact List.mem_append_left _ (inv.has_openWait q k' hk' (by omega))
                · rw [Function.update_of_ne hqr] at hle
                  exact List.mem_append_left _ (inv.has_openWait q k' hk' hle)
              has_closeWait := fun q k' hk' hle => by
                rw [htr]; apply List.mem_append_left
                by_cases hqr : q = r
                · subst hqr; simp only [Function.update_self] at hle
                  have := ne_cw k' hk' (by omega); exact inv.has_closeWait q k' hk' (by omega)
                · rw [Function.update_of_ne hqr] at hle; exact inv.has_closeWait q k' hk' hle
              roster_ok := by rw [htr]; exact rosterDiscipline_append_wait mode reach g K w inv.roster_ok (by omega) harr_r
            }⟩
        · rw [dif_neg hz1] at hnext
          by_cases hsend : rem < zeroSteps mode g + 2 + g.localWorldSize
          · rw [dif_pos hsend] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
            set t : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2), by omega⟩
            simp only [sendCasHead, sendCasTail] at hfg
            cases hfg with
            | cons _ _ _ hfire1 hfg1 =>
              cases hfg1 with
              | cons _ _ _ hfire2 hfg2 =>
                cases hfg2; cases hfire1; cases hfire2
                exact mkNonBar2
                  (.wait (.word (g.flagCell (g.peerOf r t) (g.localRankOf r))) .eq 0 (.atomic .sys .relaxed))
                  (.bump ⟨.word (g.flagCell (g.peerOf r t) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩)
                  inv.pending_empty (by simp [List.append_assoc]) (fun _ => rfl)
                  (fun k' hk' => ⟨ne_oa k' hk' (by omega), ne_ca k' hk' (by omega)⟩)
                  (fun k' hk' => ne_ow k' hk' (by omega)) (fun k' hk' => ne_cw k' hk' (by omega))
                  (fun _ hb => by simp [Event.bump?] at hb)
                  (fun _ hb => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; cases h)
                  (fun _ _ _ hb => by simp [Event.bump?] at hb)
                  (fun c hc _ _ _ h => by simp only [Event.wait.injEq] at h; rcases h with ⟨rfl, _⟩; exact hc)
                  (fun c hc _ hb => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; subst h; exact hc)
                  (fun _ _ _ _ _ h => nomatch h)
          · rw [dif_neg hsend] at hnext
            by_cases hrecv : rem < zeroSteps mode g + 2 + 2 * g.localWorldSize
            · rw [dif_pos hrecv] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
              set lp : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩
              simp only [recvCasHead, recvCasTail] at hfg
              cases hfg with
              | cons _ _ _ hfire1 hfg1 =>
                cases hfg1 with
                | cons _ _ _ hfire2 hfg2 =>
                  cases hfg2; cases hfire1; cases hfire2
                  exact mkNonBar2
                    (.wait (.word (g.flagCell r lp)) .eq 1 (.atomic .sys .acquire))
                    (.bump ⟨.word (g.flagCell r lp), .set, 0, .atomic .sys .relaxed⟩)
                    inv.pending_empty (by simp [List.append_assoc]) (fun _ => rfl)
                    (fun k' hk' => ⟨ne_oa k' hk' (by omega), ne_ca k' hk' (by omega)⟩)
                    (fun k' hk' => ne_ow k' hk' (by omega)) (fun k' hk' => ne_cw k' hk' (by omega))
                    (fun _ hb => by simp [Event.bump?] at hb)
                    (fun _ hb => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; cases h)
                    (fun _ _ _ hb => by simp [Event.bump?] at hb)
                    (fun c hc _ _ _ h => by simp only [Event.wait.injEq] at h; rcases h with ⟨rfl, _⟩; exact hc)
                    (fun c hc _ hb => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; subst h; exact hc)
                    (fun _ _ _ _ _ h => nomatch h)
            · rw [dif_neg hrecv] at hnext
              by_cases hca : rem = zeroSteps mode g + 2 + 2 * g.localWorldSize
              · rw [if_pos hca] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
                cases hfg with
                | cons _ _ _ hfire hfg_nil =>
                  cases hfg_nil; cases hfire with
                  | bump _ _ old _ =>
                  have htr : ∀ (m' : DistState), Machine.trace ⟨m',
                      c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩], c.pending⟩ =
                      c.trace ++ [(ctaAgent r, peArriveEv)] := fun _ => by
                    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                  have hst_ca : inv.stage r + 1 = stCloseArr mode g k := by unfold stCloseArr; omega
                  obtain ⟨harr_before, harr_after⟩ := ownStageArrivals_at_closeArr mode g hk_lt
                  have hst_prev : inv.stage r = stCloseArr mode g k - 1 := by omega
                  have hprev_rost : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 0 ∨
                      (ctaAgent r, peWaitEv (Trace.arrivals c.trace (ctaAgent r) peBarCounter * g.W)) ∈ c.trace := by
                    right; rw [inv.arrivals_eq r, hst_prev, harr_before]
                    exact inv.has_openWait r k hk_lt (by unfold stOpenWait; omega)
                  refine ⟨{
                    stage := Function.update inv.stage r (inv.stage r + 1)
                    stage_le := fun q => by
                      by_cases hqr : q = r
                      · subst hqr; simp; omega
                      · rw [Function.update_of_ne hqr]; exact inv.stage_le q
                    pc_rank := hpc_after _ (fun _ => rfl)
                    pc_other := hpc_oth
                    pending_empty := inv.pending_empty
                    hist_owner := fun x hx => by
                      rcases List.mem_append.mp hx with h1 | h2
                      · exact inv.hist_owner x h1
                      · simp only [List.mem_singleton] at h2; subst h2; exact ⟨r, rfl, rfl⟩
                    arrivals_eq := fun q => by
                      rw [htr, arrivals_append_arrive]
                      by_cases hqr : q = r
                      · subst hqr; rw [if_pos rfl, Function.update_self, inv.arrivals_eq q, hst_ca, hst_prev, harr_before, harr_after]
                      · rw [if_neg (mt ctaAgent_inj (Ne.symm hqr)), Function.update_of_ne hqr, inv.arrivals_eq q]
                    has_openWait := fun q k' hk' hle => by
                      rw [htr]; apply List.mem_append_left
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self] at hle
                        have := ne_ow k' hk' (by omega); exact inv.has_openWait q k' hk' (by omega)
                      · rw [Function.update_of_ne hqr] at hle; exact inv.has_openWait q k' hk' hle
                    has_closeWait := fun q k' hk' hle => by
                      rw [htr]; apply List.mem_append_left
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self] at hle
                        have := ne_cw k' hk' (by omega); exact inv.has_closeWait q k' hk' (by omega)
                      · rw [Function.update_of_ne hqr] at hle; exact inv.has_closeWait q k' hk' hle
                    roster_ok := by rw [htr]; exact rosterDiscipline_append_arrive mode reach g K w inv.roster_ok hprev_rost
                  }⟩
              · rw [if_neg hca] at hnext
                have hcw_rem : rem = zeroSteps mode g + 3 + 2 * g.localWorldSize := by omega
                simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
                cases hfg with
                | cons _ _ _ hfire hfg_nil =>
                  cases hfg_nil; cases hfire with
                  | wait _ _ _ _ _ _ _ _ =>
                  have htr : Machine.trace ⟨c.mem,
                      c.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv ((2 * k + 2) * g.W), .noValue⟩], c.pending⟩ =
                      c.trace ++ [(ctaAgent r, peWaitEv ((2 * k + 2) * g.W))] := by
                    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                  have harr_r : Trace.arrivals c.trace (ctaAgent r) peBarCounter = 2 * k + 2 := by
                    rw [inv.arrivals_eq r]
                    have hge := (ownStageArrivals_ge_iff mode g K (m := 2 * k + 2) (by omega) (by omega) (inv.stage r)).mpr
                      (by simp only [roundArrSt, stCloseArr, show ¬ ((2 * k + 2) % 2 = 1) by omega, ↓reduceIte,
                            show (2 * k + 2) / 2 - 1 = k by omega]; omega)
                    by_cases hlast : k + 1 = K
                    · have hle := ownStageArrivals_le mode g K (inv.stage r); omega
                    · have hle := ownStageArrivals_le_of_lt_roundArr mode g K (m := 2 * k + 3) (st := inv.stage r) (by omega) (by omega)
                        (by simp only [roundArrSt, stOpenArr, show (2 * k + 3) % 2 = 1 by omega, ↓reduceIte,
                              show (2 * k + 3) / 2 = k + 1 by omega]
                            rw [Nat.add_mul, Nat.one_mul]; omega)
                      omega
                  refine ⟨{
                    stage := Function.update inv.stage r (inv.stage r + 1)
                    stage_le := fun q => by
                      by_cases hqr : q = r
                      · subst hqr; simp; omega
                      · rw [Function.update_of_ne hqr]; exact inv.stage_le q
                    pc_rank := hpc_after _ (fun _ => rfl)
                    pc_other := hpc_oth
                    pending_empty := inv.pending_empty
                    hist_owner := fun x hx => by
                      rcases List.mem_append.mp hx with h1 | h2
                      · exact inv.hist_owner x h1
                      · simp only [List.mem_singleton] at h2; subst h2; exact ⟨r, rfl, rfl⟩
                    arrivals_eq := fun q => by
                      rw [htr, arrivals_append_nonArrive (by simp [peWaitEv, Event.bump?])]
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self,
                          ownStageArrivals_unchanged mode g K _ (fun k' hk' => ⟨ne_oa k' hk' (by omega), ne_ca k' hk' (by omega)⟩)]
                        exact inv.arrivals_eq q
                      · rw [Function.update_of_ne hqr]; exact inv.arrivals_eq q
                    has_openWait := fun q k' hk' hle => by
                      rw [htr]; apply List.mem_append_left
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self] at hle
                        have := ne_ow k' hk' (by omega); exact inv.has_openWait q k' hk' (by omega)
                      · rw [Function.update_of_ne hqr] at hle; exact inv.has_openWait q k' hk' hle
                    has_closeWait := fun q k' hk' hle => by
                      rw [htr]
                      by_cases hqr : q = r
                      · subst hqr; simp only [Function.update_self] at hle
                        by_cases hkeq : k' = k
                        · subst hkeq; exact List.mem_append_right _ (List.mem_singleton.mpr rfl)
                        · have hne : inv.stage q + 1 ≠ stCloseWait mode g k' := by
                            intro heq
                            have h1 := (milestone_eq_of_stageAfter_eq (tag := .closeWait q k' hk') trivial hk_lt rfl hrem_lt).2
                              (by dsimp only [OwnRankTag.stageAfter]; omega)
                            rcases h1 with ⟨_, _, hbad⟩ | ⟨_, hbad⟩ | ⟨_, hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, _, hbad | hbad⟩ | ⟨_, hbad⟩ | ⟨_, hcw_eq⟩
                              <;> try cases hbad
                            injection hcw_eq with _ hkk; exact hkeq hkk
                          exact List.mem_append_left _ (inv.has_closeWait q k' hk' (by omega))
                      · rw [Function.update_of_ne hqr] at hle
                        exact List.mem_append_left _ (inv.has_closeWait q k' hk' hle)
                    roster_ok := by rw [htr]; exact rosterDiscipline_append_wait mode reach g K w inv.roster_ok (by omega) harr_r
                  }⟩

private theorem rostInv_of_run {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) sched f) :
    Nonempty (RostInv mode reach g K w f) := by
  have go : ∀ {s u : Config Nat} {cs : Schedule},
      Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w) s cs u →
      Nonempty (RostInv mode reach g K w s) →
      Nonempty (RostInv mode reach g K w u) := by
    intro s u cs r
    induction r with
    | nil => exact id
    | cons first _ ih => intro ⟨inv⟩; exact ih (rostInv_step hmode inv first)
  exact go run ⟨rostInv_init mode reach g K w σ⟩

private theorem positive_sound {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) :
    SoundLaunch (d3ReuseOwnRankLaunch mode Bool.true reach g K w) where
  localNext a := by
    intro pc σ τ _ _
    unfold d3ReuseOwnRankLaunch; dsimp only
    split
    · split_ifs <;> rfl
    · rfl
  footprints a pc := by
    unfold d3ReuseOwnRankLaunch; dsimp only
    split
    · split_ifs
      · unfold rankProgramOwnRank; dsimp only
        split_ifs
        · exact writePayloadSeg_footprintSound g _ _
        · exact plainZeroFlagsSeg_footprintSound g _
        · exact readPeersPayloadSeg_footprintSound g _ _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
      · exact idleSeg_footprintSound _
    · exact idleSeg_footprintSound _
  pidLength a c hstart hcta := by
    unfold d3ReuseOwnRankLaunch at hstart ⊢; dsimp only at hstart ⊢
    split at hstart
    · simp [Agent.cta?] at hcta; subst hcta; rfl
    · simp at hstart
  groups a pc s h t kCont hnext := by
    unfold d3ReuseOwnRankLaunch at hnext; dsimp only at hnext
    split at hnext
    · split_ifs at hnext with hlt
      · unfold rankProgramOwnRank at hnext; dsimp only at hnext
        simp only [↓reduceIte] at hnext
        split_ifs at hnext with hpc h0
        · rcases hmode with rfl | rfl
          · cases hnext
            exact ⟨Or.inl rfl, fun x hx => by simp [sysZeroEm] at hx; subst hx; exact ctaAgent_within_self _⟩
          · simp [zeroSteps] at h0
        · cases hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
        · cases hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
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
        · cases hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
        · cases hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self _⟩
      · cases hnext
    · cases hnext
  nestedPath s sched f run x hx y hy a hxa hya := by
    obtain ⟨inv⟩ := rostInv_of_run hmode run
    obtain ⟨rx, hpx, hox⟩ := inv.hist_owner x hx
    obtain ⟨ry, hpy, hoy⟩ := inv.hist_owner y hy
    rw [hpx, Option.some.injEq] at hxa; rw [hpy, Option.some.injEq] at hya
    rw [hox, hoy, hxa, ← hya]; exact Or.inl (ctaAgent_within_self _)
  uniqueThreadPath s sched f run x hx _ _ c gr t hox _ _ _ _ _ := by
    obtain ⟨inv⟩ := rostInv_of_run hmode run
    obtain ⟨rx, _, hox'⟩ := inv.hist_owner x hx
    rw [hox'] at hox; cases hox
  rosters s sched f run := (rostInv_of_run hmode run).elim fun inv => inv.roster_ok

/-! ## 6. `HB` edges at arbitrary `reach` (including `.ownRank`), `DRF`, `Safe`, Progress, and Postcondition -/

private theorem lt_of_same_rank_stageAfter_lt {mode : FlagZeroMode} {reach : ShmemReach}
    {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length)
    (hrk : (inv.tags[i]).rankOf = (inv.tags[j]).rankOf)
    (hlt : (inv.tags[i]).stageAfter mode < (inv.tags[j]).stageAfter mode) : i < j := by
  by_contra hge
  by_cases heq : i = j
  · subst heq; omega
  · have hji : j < i := by omega
    have hle := inv.tag_mono j i hj hi hji hrk.symm
    omega

private theorem hb_of_po {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom} {K : Nat}
    {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hij : i < j)
    (hrk : (inv.tags[i]).rankOf = (inv.tags[j]).rankOf) (p : Addr) :
    HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p i j := by
  refine Relation.TransGen.single ⟨(inv.tags[i]).toOcc, (inv.tags[j]).toOcc,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj]; rfl,
    hij, Or.inl ⟨ctaAgent (inv.tags[i]).rankOf,
      (inv.tags[i]).toOcc_program_owner.1,
      by rw [(inv.tags[j]).toOcc_program_owner.1, hrk]⟩⟩

/-- Pure history-index order across launch-`k` opening PE barrier (NO `HB`, NO `reach` needed). -/
private theorem lt_via_open {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom} {K : Nat}
    {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j k : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (h1 : (inv.tags[i]).stageAfter mode < stOpenArr mode g k)
    (h2 : stOpenWait mode g k < (inv.tags[j]).stageAfter mode) : i < j := by
  have hstj := inv.tag_stage j hj
  set r₁ := (inv.tags[i]).rankOf
  set r₂ := (inv.tags[j]).rankOf
  have how : stOpenWait mode g k ≤ inv.stage r₂ := by omega
  have hoa : stOpenArr mode g k ≤ inv.stage r₁ := by
    have h := inv.phase_lock (2 * k + 1) (by omega) (by omega)
      ⟨r₂, by unfold roundWaitSt; rw [if_pos (by omega), show (2 * k + 1) / 2 = k by omega]; exact how⟩ r₁
    unfold roundArrSt at h; rw [if_pos (by omega), show (2 * k + 1) / 2 = k by omega] at h; exact h
  obtain ⟨ioa, hioa⟩ := inv.has_tag (.openArr r₁ k hk) trivial hoa
  obtain ⟨iow, hiow⟩ := inv.has_tag (.openWait r₂ k hk) trivial how
  have hlt_oa : ioa < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hioa; cases hioa
  have hlt_ow : iow < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiow; cases hiow
  have heq_oa : inv.tags[ioa] = .openArr r₁ k hk := by
    rw [List.getElem?_eq_getElem hlt_oa, Option.some.injEq] at hioa; exact hioa
  have heq_ow : inv.tags[iow] = .openWait r₂ k hk := by
    rw [List.getElem?_eq_getElem hlt_ow, Option.some.injEq] at hiow; exact hiow
  have hi_oa : i < ioa := lt_of_same_rank_stageAfter_lt inv hi hlt_oa
    (by rw [heq_oa]; rfl) (by rw [heq_oa]; exact h1)
  have hoa_ow : ioa < iow := inv.round_arr_lt_wait ioa iow hlt_oa hlt_ow k hk r₁ r₂ (Or.inl ⟨heq_oa, heq_ow⟩)
  have how_j : iow < j := lt_of_same_rank_stageAfter_lt inv hlt_ow hj
    (by rw [heq_ow]; rfl) (by rw [heq_ow]; exact h2)
  omega

/-- Pure history-index order across launch-`k` closing PE barrier (NO `HB`, NO `reach` needed). -/
private theorem lt_via_close {mode : FlagZeroMode} {reach : ShmemReach} {g : D3Geom} {K : Nat}
    {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j k : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (h1 : (inv.tags[i]).stageAfter mode < stCloseArr mode g k)
    (h2 : stCloseWait mode g k < (inv.tags[j]).stageAfter mode) : i < j := by
  have hstj := inv.tag_stage j hj
  set r₁ := (inv.tags[i]).rankOf
  set r₂ := (inv.tags[j]).rankOf
  have hcw : stCloseWait mode g k ≤ inv.stage r₂ := by omega
  have hca : stCloseArr mode g k ≤ inv.stage r₁ := by
    have h := inv.phase_lock (2 * k + 2) (by omega) (by omega)
      ⟨r₂, by unfold roundWaitSt; rw [if_neg (by omega), show (2 * k + 2) / 2 - 1 = k by omega]; exact hcw⟩ r₁
    unfold roundArrSt at h; rw [if_neg (by omega), show (2 * k + 2) / 2 - 1 = k by omega] at h; exact h
  obtain ⟨ica, hica⟩ := inv.has_tag (.closeArr r₁ k hk) trivial hca
  obtain ⟨icw, hicw⟩ := inv.has_tag (.closeWait r₂ k hk) trivial hcw
  have hlt_ca : ica < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hica; cases hica
  have hlt_cw : icw < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hicw; cases hicw
  have heq_ca : inv.tags[ica] = .closeArr r₁ k hk := by
    rw [List.getElem?_eq_getElem hlt_ca, Option.some.injEq] at hica; exact hica
  have heq_cw : inv.tags[icw] = .closeWait r₂ k hk := by
    rw [List.getElem?_eq_getElem hlt_cw, Option.some.injEq] at hicw; exact hicw
  have hi_ca : i < ica := lt_of_same_rank_stageAfter_lt inv hi hlt_ca
    (by rw [heq_ca]; rfl) (by rw [heq_ca]; exact h1)
  have hca_cw : ica < icw := inv.round_arr_lt_wait ica icw hlt_ca hlt_cw k hk r₁ r₂ (Or.inr ⟨heq_ca, heq_cw⟩)
  have hcw_j : icw < j := lt_of_same_rank_stageAfter_lt inv hlt_cw hj
    (by rw [heq_cw]; rfl) (by rw [heq_cw]; exact h2)
  omega

/-- Boolean predicate identifying PE-barrier arrival tags of rank `q`. -/
private def OwnRankTag.isArrOf {g : D3Geom} {K : Nat} (q : Fin g.W) : OwnRankTag g K → Bool
  | .openArr r _ _ => decide (r = q)
  | .closeArr r _ _ => decide (r = q)
  | _ => Bool.false

private theorem ownRankTag_toOcc_isPeArrive {g : D3Geom} {K : Nat} (q : Fin g.W)
    (tag : OwnRankTag g K) :
    (match tag.toOcc.event? with
     | some ae => decide (ae.1 = ctaAgent q ∧ ae.2.bump? = some ⟨peBarCounter, .add, 1, .shmem .release⟩)
     | none => Bool.false) = tag.isArrOf q := by
  cases tag with
  | openArr r _ _ | closeArr r _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?, peArriveEv, Event.bump?, ctaAgent_inj_iff]
  | preWrite _ _ _ | postRead _ _ _ | idle _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?]
  | zeroFlag _ _ _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?, sysZeroEm, Event.bump?]
  | openWait _ _ _ | closeWait _ _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?, peWaitEv, Event.bump?]
  | sendWait _ _ _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?, sendCasHead, Event.bump?]
  | sendBump _ _ _ _ | recvBump _ _ _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?, Event.bump?, peBarCounter]
  | recvWait _ _ _ _ =>
    simp [OwnRankTag.toOcc, OwnRankTag.isArrOf, Occurrence.event?, recvCasHead, Event.bump?]

private theorem countP_hist_take_arrivals_or {g : D3Geom} {K : Nat} (tags : List (OwnRankTag g K))
    (n : Nat) (q : Fin g.W) :
    (((tags.map OwnRankTag.toOcc).take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = ctaAgent q ∧ ae.2.bump? = some ⟨peBarCounter, .add, 1, .shmem .release⟩)) =
    (tags.take n).countP (OwnRankTag.isArrOf q) := by
  rw [← List.map_take]
  induction (tags.take n) with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.filterMap_cons, List.countP_cons]
    have h1 := ownRankTag_toOcc_isPeArrive q x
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

private def arrListOR (g : D3Geom) (K : Nat) (q : Fin g.W) : (m : Nat) → m ≤ 2 * K → List (OwnRankTag g K)
  | 0, _ => []
  | m + 1, hm =>
    if _ : m % 2 = 0 then
      .openArr q (m / 2) (by omega) :: arrListOR g K q m (by omega)
    else
      .closeArr q (m / 2) (by omega) :: arrListOR g K q m (by omega)

private theorem arrListOR_length (g : D3Geom) (K : Nat) (q : Fin g.W) (m : Nat) (hm : m ≤ 2 * K) :
    (arrListOR g K q m hm).length = m := by
  induction m with
  | zero => rfl
  | succ m ih => unfold arrListOR; split_ifs <;> simp [ih (by omega)]

private theorem arrListOR_mem_iff (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (q : Fin g.W)
    (m : Nat) (hm : m ≤ 2 * K) (tag : OwnRankTag g K) :
    tag ∈ arrListOR g K q m hm ↔
      tag.isArrOf q = Bool.true ∧ (1 ≤ m ∧ tag.stageAfter mode ≤ roundArrSt mode g m) := by
  have hH := ownRankHalfStride_eq mode g
  induction m with
  | zero => simp [arrListOR]
  | succ m ih =>
    unfold arrListOR
    have ih' := ih (by omega)
    by_cases hev : m % 2 = 0
    · rw [dif_pos hev, List.mem_cons]
      have hra : roundArrSt mode g (m + 1) = stOpenArr mode g (m / 2) := by
        unfold roundArrSt; rw [if_pos (by omega)]; congr 1; omega
      constructor
      · rintro (rfl | hmem)
        · refine ⟨by simp [OwnRankTag.isArrOf], by omega, ?_⟩
          rw [hra]; exact Nat.le_refl _
        · obtain ⟨harr, hm1, hle⟩ := ih'.mp hmem
          refine ⟨harr, by omega, Nat.le_trans hle ?_⟩
          exact Nat.le_of_lt (roundArrSt_strict_mono mode g hm1 (by omega))
      · rintro ⟨harr, _, hle⟩
        rw [hra] at hle
        cases tag with
        | openArr r k hk =>
          simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OwnRankTag.stageAfter, stOpenArr] at hle
          by_cases hkeq : k = m / 2
          · subst hkeq; exact Or.inl rfl
          · right; apply ih'.mpr
            refine ⟨by simp [OwnRankTag.isArrOf], ?_, ?_⟩
            · by_contra hlt; have : m = 0 := by omega
              subst this; simp at hle
              have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : 1 ≤ k)
              omega
            · have hklt : k < m / 2 := by
                by_contra hge
                have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : m / 2 + 1 ≤ k)
                rw [Nat.add_mul, Nat.one_mul] at this; omega
              unfold roundArrSt; rw [if_neg (by omega)]
              have hdiv2 : m / 2 - 1 ≥ k := by omega
              have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hdiv2
              dsimp only [OwnRankTag.stageAfter, stOpenArr, stCloseArr]; omega
        | closeArr r k hk =>
          simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OwnRankTag.stageAfter, stCloseArr, stOpenArr] at hle
          right; apply ih'.mpr
          have hklt : k < m / 2 := by
            by_contra hge
            have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : m / 2 ≤ k)
            omega
          refine ⟨by simp [OwnRankTag.isArrOf], by omega, ?_⟩
          unfold roundArrSt; rw [if_neg (by omega)]
          have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k ≤ m / 2 - 1)
          dsimp only [OwnRankTag.stageAfter, stCloseArr]; omega
        | _ => simp [OwnRankTag.isArrOf] at harr
    · rw [dif_neg hev, List.mem_cons]
      have hra : roundArrSt mode g (m + 1) = stCloseArr mode g (m / 2) := by
        unfold roundArrSt; rw [if_neg (by omega)]; congr 1; omega
      constructor
      · rintro (rfl | hmem)
        · refine ⟨by simp [OwnRankTag.isArrOf], by omega, ?_⟩
          rw [hra]; exact Nat.le_refl _
        · obtain ⟨harr, hm1, hle⟩ := ih'.mp hmem
          refine ⟨harr, by omega, Nat.le_trans hle ?_⟩
          exact Nat.le_of_lt (roundArrSt_strict_mono mode g hm1 (by omega))
      · rintro ⟨harr, _, hle⟩
        rw [hra] at hle
        cases tag with
        | closeArr r k hk =>
          simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OwnRankTag.stageAfter, stCloseArr] at hle
          by_cases hkeq : k = m / 2
          · subst hkeq; exact Or.inl rfl
          · right; apply ih'.mpr
            have hklt : k < m / 2 := by
              by_contra hge
              have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : m / 2 + 1 ≤ k)
              rw [Nat.add_mul, Nat.one_mul] at this; omega
            refine ⟨by simp [OwnRankTag.isArrOf], by omega, ?_⟩
            unfold roundArrSt; rw [if_pos (by omega)]
            have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ m / 2)
            rw [Nat.add_mul, Nat.one_mul] at this
            dsimp only [OwnRankTag.stageAfter, stCloseArr, stOpenArr]; omega
        | openArr r k hk =>
          simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
          dsimp only [OwnRankTag.stageAfter, stOpenArr, stCloseArr] at hle
          right; apply ih'.mpr
          have hkle : k ≤ m / 2 := by
            by_contra hgt
            have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : m / 2 + 1 ≤ k)
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          refine ⟨by simp [OwnRankTag.isArrOf], by omega, ?_⟩
          unfold roundArrSt; rw [if_pos (by omega)]
          have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hkle
          dsimp only [OwnRankTag.stageAfter, stOpenArr]; omega
        | _ => simp [OwnRankTag.isArrOf] at harr

private theorem arrListOR_nodup (g : D3Geom) (K : Nat) (q : Fin g.W) (m : Nat) (hm : m ≤ 2 * K) :
    (arrListOR g K q m hm).Nodup := by
  induction m with
  | zero => exact List.nodup_nil
  | succ m ih =>
    unfold arrListOR
    split_ifs with hev
    · rw [List.nodup_cons]
      refine ⟨fun hmem => ?_, ih (by omega)⟩
      obtain ⟨_, hm1, hle⟩ := (arrListOR_mem_iff .noZero g K q m (by omega) _).mp hmem
      have hlt := roundArrSt_strict_mono .noZero g hm1 (by omega : m < m + 1)
      have hra : roundArrSt .noZero g (m + 1) = stOpenArr .noZero g (m / 2) := by
        unfold roundArrSt; rw [if_pos (by omega)]; congr 1; omega
      rw [hra] at hlt; dsimp only [OwnRankTag.stageAfter] at hle; omega
    · rw [List.nodup_cons]
      refine ⟨fun hmem => ?_, ih (by omega)⟩
      obtain ⟨_, hm1, hle⟩ := (arrListOR_mem_iff .noZero g K q m (by omega) _).mp hmem
      have hlt := roundArrSt_strict_mono .noZero g hm1 (by omega : m < m + 1)
      have hra : roundArrSt .noZero g (m + 1) = stCloseArr .noZero g (m / 2) := by
        unfold roundArrSt; rw [if_neg (by omega)]; congr 1; omega
      rw [hra] at hlt; dsimp only [OwnRankTag.stageAfter] at hle; omega

/-- `RoundEdge` across launch-`k` closing PE barrier on any cell `p` owned by the acquiring rank
(`p.space = .global r₂.val`), valid for **ARBITRARY `reach : ShmemReach` (including `.ownRank`)**! -/
private theorem roundEdge_of_closeBar_ownRank {mode : FlagZeroMode} {reach : ShmemReach}
    {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j k : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (r₁ r₂ : Fin g.W) (p : Addr) (hown : p.space = .global r₂.val)
    (ht1 : inv.tags[i] = .closeArr r₁ k hk) (ht2 : inv.tags[j] = .closeWait r₂ k hk) :
    RoundEdge (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p i j := by
  have hij : i < j := inv.round_arr_lt_wait i j hi hj k hk r₁ r₂ (Or.inr ⟨ht1, ht2⟩)
  set m := 2 * k + 2
  have hm1 : 1 ≤ m := by omega
  have hm2 : m ≤ 2 * K := by omega
  have hrm : roundArrSt mode g m = stCloseArr mode g k := by
    unfold roundArrSt; rw [if_neg (by omega)]; congr 1; omega
  have h_nodup_take : ∀ n, (inv.tags.take n).Nodup := fun n => by
    rw [List.nodup_iff_injective_getElem]
    intro a b hab
    have ha_lt : a.val < inv.tags.length := by have := a.isLt; simp at this; omega
    have hb_lt : b.val < inv.tags.length := by have := b.isLt; simp at this; omega
    dsimp only at hab
    rw [List.getElem_take, List.getElem_take] at hab
    exact Fin.ext (inv.tag_unique a.val b.val ha_lt hb_lt hab)
  have hcount_i : (inv.tags.take (i + 1)).countP (OwnRankTag.isArrOf r₁) = m := by
    rw [List.countP_eq_length_filter]
    have hnd_filt : ((inv.tags.take (i + 1)).filter (OwnRankTag.isArrOf r₁)).Nodup :=
      (h_nodup_take (i + 1)).filter _
    have hsub1 : ∀ x, x ∈ (inv.tags.take (i + 1)).filter (OwnRankTag.isArrOf r₁) →
        x ∈ arrListOR g K r₁ m hm2 := by
      intro x hx
      rw [List.mem_filter] at hx
      obtain ⟨hmem, harr⟩ := hx
      obtain ⟨idx, hidx, hget⟩ := List.mem_iff_getElem.mp hmem
      have hidx_i : idx < i + 1 := by simp at hidx; omega
      have hidx_len : idx < inv.tags.length := by omega
      rw [List.getElem_take] at hget
      apply (arrListOR_mem_iff mode g K r₁ m hm2 x).mpr
      refine ⟨harr, hm1, ?_⟩
      have hrk_x : x.rankOf = r₁ := by cases x <;> simp [OwnRankTag.isArrOf] at harr <;> exact harr
      rw [hrm]
      by_cases heq : idx = i
      · subst heq; rw [← hget, ht1]; exact Nat.le_refl _
      · have hle := inv.tag_mono idx i hidx_len hi (by omega) (by rw [hget, ht1]; exact hrk_x)
        rw [hget, ht1] at hle; exact hle
    have hsub2 : ∀ x, x ∈ arrListOR g K r₁ m hm2 →
        x ∈ (inv.tags.take (i + 1)).filter (OwnRankTag.isArrOf r₁) := by
      intro x hx
      obtain ⟨harr, _, hle⟩ := (arrListOR_mem_iff mode g K r₁ m hm2 x).mp hx
      have hmile : x.IsMilestone mode := by cases x <;> simp [OwnRankTag.isArrOf] at harr <;> trivial
      have hrk_x : x.rankOf = r₁ := by cases x <;> simp [OwnRankTag.isArrOf] at harr <;> exact harr
      have hst_i := inv.tag_stage i hi
      rw [ht1] at hst_i; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf] at hst_i
      rw [hrm] at hle
      obtain ⟨idx, hidx⟩ := inv.has_tag x hmile (by rw [hrk_x]; omega)
      have hidx_len : idx < inv.tags.length := by
        by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx; cases hidx
      have hget : inv.tags[idx] = x := by
        rw [List.getElem?_eq_getElem hidx_len, Option.some.injEq] at hidx; exact hidx
      have hidx_le : idx ≤ i := by
        by_cases hxeq : x = .closeArr r₁ k hk
        · have := inv.tag_unique idx i hidx_len hi (by rw [hget, ht1, hxeq]); omega
        · have hlt_st : x.stageAfter mode < stCloseArr mode g k := by
            cases x with
            | openArr r' k' hk' =>
              simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
              dsimp only [OwnRankTag.stageAfter, stOpenArr, stCloseArr] at hle ⊢
              have hH := ownRankHalfStride_eq mode g
              by_cases hlt1 : k' ≤ k
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hlt1; omega
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
                rw [Nat.add_mul, Nat.one_mul] at this; omega
            | closeArr r' k' hk' =>
              simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
              have hkne : k' ≠ k := fun h => by subst h; exact hxeq rfl
              dsimp only [OwnRankTag.stageAfter, stCloseArr] at hle ⊢
              have hH := ownRankHalfStride_eq mode g
              by_cases hlt1 : k' < k
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k' + 1 ≤ k)
                rw [Nat.add_mul, Nat.one_mul] at this; omega
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
                rw [Nat.add_mul, Nat.one_mul] at this; omega
            | _ => simp [OwnRankTag.isArrOf] at harr
          exact Nat.le_of_lt (lt_of_same_rank_stageAfter_lt inv hidx_len hi
            (by rw [hget, ht1]; exact hrk_x) (by rw [hget, ht1]; exact hlt_st))
      rw [List.mem_filter]
      refine ⟨?_, harr⟩
      rw [List.mem_iff_getElem]
      exact ⟨idx, by simp; omega, by rw [List.getElem_take]; exact hget⟩
    have hle1 := nodup_length_le_of_subset hnd_filt hsub1
    have hle2 := nodup_length_le_of_subset (arrListOR_nodup g K r₁ m hm2) hsub2
    rw [arrListOR_length] at hle1 hle2; omega
  have hcount_j : ∀ q : Fin g.W, m ≤ (inv.tags.take j).countP (OwnRankTag.isArrOf q) := by
    intro q
    rw [List.countP_eq_length_filter]
    have hst_j := inv.tag_stage j hj
    rw [ht2] at hst_j; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf] at hst_j
    have hca_q : stCloseArr mode g k ≤ inv.stage q := by
      have h := inv.phase_lock m hm1 hm2
        ⟨r₂, by unfold roundWaitSt; rw [if_neg (by omega), show m / 2 - 1 = k by omega]; exact hst_j⟩ q
      unfold roundArrSt at h; rw [if_neg (by omega), show m / 2 - 1 = k by omega] at h; exact h
    have hsub : ∀ x, x ∈ arrListOR g K q m hm2 → x ∈ (inv.tags.take j).filter (OwnRankTag.isArrOf q) := by
      intro x hx
      obtain ⟨harr, _, hle⟩ := (arrListOR_mem_iff mode g K q m hm2 x).mp hx
      have hmile : x.IsMilestone mode := by cases x <;> simp [OwnRankTag.isArrOf] at harr <;> trivial
      have hrk_x : x.rankOf = q := by cases x <;> simp [OwnRankTag.isArrOf] at harr <;> exact harr
      rw [hrm] at hle
      obtain ⟨idx, hidx⟩ := inv.has_tag x hmile (by rw [hrk_x]; omega)
      have hidx_len : idx < inv.tags.length := by
        by_contra hge; rw [List.getElem?_eq_none (by omega)] at hidx; cases hidx
      have hget : inv.tags[idx] = x := by
        rw [List.getElem?_eq_getElem hidx_len, Option.some.injEq] at hidx; exact hidx
      have hidx_lt : idx < j := by
        obtain ⟨ica, hica⟩ := inv.has_tag (.closeArr q k hk) trivial hca_q
        have hica_len : ica < inv.tags.length := by
          by_contra hge; rw [List.getElem?_eq_none (by omega)] at hica; cases hica
        have hget_ca : inv.tags[ica] = .closeArr q k hk := by
          rw [List.getElem?_eq_getElem hica_len, Option.some.injEq] at hica; exact hica
        have hca_j : ica < j := inv.round_arr_lt_wait ica j hica_len hj k hk q r₂ (Or.inr ⟨hget_ca, ht2⟩)
        by_cases hxeq : x = .closeArr q k hk
        · have := inv.tag_unique idx ica hidx_len hica_len (by rw [hget, hget_ca, hxeq]); omega
        · have hlt_st : x.stageAfter mode < stCloseArr mode g k := by
            cases x with
            | openArr r' k' hk' =>
              simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
              dsimp only [OwnRankTag.stageAfter, stOpenArr, stCloseArr] at hle ⊢
              have hH := ownRankHalfStride_eq mode g
              by_cases hlt1 : k' ≤ k
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hlt1; omega
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
                rw [Nat.add_mul, Nat.one_mul] at this; omega
            | closeArr r' k' hk' =>
              simp only [OwnRankTag.isArrOf, decide_eq_true_eq] at harr; subst harr
              have hkne : k' ≠ k := fun h => by subst h; exact hxeq rfl
              dsimp only [OwnRankTag.stageAfter, stCloseArr] at hle ⊢
              have hH := ownRankHalfStride_eq mode g
              by_cases hlt1 : k' < k
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k' + 1 ≤ k)
                rw [Nat.add_mul, Nat.one_mul] at this; omega
              · have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
                rw [Nat.add_mul, Nat.one_mul] at this; omega
            | _ => simp [OwnRankTag.isArrOf] at harr
          have hidx_ca := lt_of_same_rank_stageAfter_lt inv hidx_len hica_len
            (by rw [hget, hget_ca]; exact hrk_x) (by rw [hget, hget_ca]; exact hlt_st)
          omega
      rw [List.mem_filter]
      refine ⟨?_, harr⟩
      rw [List.mem_iff_getElem]
      exact ⟨idx, by simp; omega, by rw [List.getElem_take]; exact hget⟩
    have := nodup_length_le_of_subset (arrListOR_nodup g K q m hm2) hsub
    rwa [arrListOR_length] at this
  refine ⟨peBarCounter, ctaAgent r₁, ctaAgent r₂, .shmem .release, .shmem .acquire, peRoster g.W, m,
    trivial, by simp [d3ReuseOwnRankLaunch], peRoster_nodup g.W,
    mem_peRoster_iff.mpr ⟨r₁, rfl⟩, mem_peRoster_iff.mpr ⟨r₂, rfl⟩,
    rfl, by omega, hij,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi, ht1]; rfl,
    by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj, ht2, peRoster_length]; rfl,
    ?_, ?_, ⟨rfl, rfl, Or.inr hown⟩⟩
  · intro x hx ae hae bump hbump hbc
    rw [inv.tags_eq, ← List.map_take, List.mem_map] at hx
    obtain ⟨tag, _, rfl⟩ := hx
    cases tag with
    | openArr r' _ _ | closeArr r' _ _ =>
      simp only [OwnRankTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae
      exact ⟨mem_peRoster_iff.mpr ⟨r', rfl⟩, rfl⟩
    | preWrite _ _ _ | postRead _ _ _ | idle _ _ =>
      simp [OwnRankTag.toOcc, Occurrence.event?] at hae
    | zeroFlag _ _ _ _ =>
      simp only [OwnRankTag.toOcc, Occurrence.event?, sysZeroEm, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [Event.bump?] at hbump
    | openWait _ _ _ | closeWait _ _ _ =>
      simp only [OwnRankTag.toOcc, Occurrence.event?, peWaitEv, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [Event.bump?] at hbump
    | sendWait _ _ _ _ =>
      simp only [OwnRankTag.toOcc, Occurrence.event?, sendCasHead, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [Event.bump?] at hbump
    | recvWait _ _ _ _ =>
      simp only [OwnRankTag.toOcc, Occurrence.event?, recvCasHead, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp [Event.bump?] at hbump
    | sendBump _ _ _ _ | recvBump _ _ _ _ =>
      simp only [OwnRankTag.toOcc, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae; simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hbump
      subst hbump; simp [peBarCounter] at hbc
  · rw [inv.tags_eq]
    refine ⟨?_, ?_⟩
    · dsimp only; rw [countP_hist_take_arrivals_or]; exact hcount_i
    · intro who hwho
      obtain ⟨q, rfl⟩ := mem_peRoster_iff.mp hwho
      dsimp only; rw [countP_hist_take_arrivals_or]; exact hcount_j q

/-- Compose `HB` across launch-`k` closing PE barrier on any cell `p` owned by the target rank `r₂`
(valid at **arbitrary `reach : ShmemReach`**, including `ShmemReach.ownRank`!). -/
private theorem hb_via_close_ownRank {mode : FlagZeroMode} {reach : ShmemReach}
    {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j k : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (h1 : (inv.tags[i]).stageAfter mode < stCloseArr mode g k)
    (h2 : stCloseWait mode g k < (inv.tags[j]).stageAfter mode)
    (p : Addr) (hown : p.space = .global (inv.tags[j]).rankOf.val) :
    HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p i j := by
  have hstj := inv.tag_stage j hj
  set r₁ := (inv.tags[i]).rankOf
  set r₂ := (inv.tags[j]).rankOf
  have hcw : stCloseWait mode g k ≤ inv.stage r₂ := by omega
  have hca : stCloseArr mode g k ≤ inv.stage r₁ := by
    have h := inv.phase_lock (2 * k + 2) (by omega) (by omega)
      ⟨r₂, by unfold roundWaitSt; rw [if_neg (by omega), show (2 * k + 2) / 2 - 1 = k by omega]; exact hcw⟩ r₁
    unfold roundArrSt at h; rw [if_neg (by omega), show (2 * k + 2) / 2 - 1 = k by omega] at h; exact h
  obtain ⟨ica, hica⟩ := inv.has_tag (.closeArr r₁ k hk) trivial hca
  obtain ⟨icw, hicw⟩ := inv.has_tag (.closeWait r₂ k hk) trivial hcw
  have hlt_ca : ica < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hica; cases hica
  have hlt_cw : icw < inv.tags.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hicw; cases hicw
  have heq_ca : inv.tags[ica] = .closeArr r₁ k hk := by
    rw [List.getElem?_eq_getElem hlt_ca, Option.some.injEq] at hica; exact hica
  have heq_cw : inv.tags[icw] = .closeWait r₂ k hk := by
    rw [List.getElem?_eq_getElem hlt_cw, Option.some.injEq] at hicw; exact hicw
  have hi_ca : i < ica := lt_of_same_rank_stageAfter_lt inv hi hlt_ca
    (by rw [heq_ca]; rfl) (by rw [heq_ca]; exact h1)
  have hcw_j : icw < j := lt_of_same_rank_stageAfter_lt inv hlt_cw hj
    (by rw [heq_cw]; rfl) (by rw [heq_cw]; exact h2)
  have hround := roundEdge_of_closeBar_ownRank inv hlt_ca hlt_cw hk r₁ r₂ p hown heq_ca heq_cw
  have hhb_mid : HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p ica icw :=
    Relation.TransGen.single ⟨(inv.tags[ica]).toOcc, (inv.tags[icw]).toOcc,
      by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hlt_ca]; rfl,
      by rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hlt_cw]; rfl,
      inv.round_arr_lt_wait ica icw hlt_ca hlt_cw k hk r₁ r₂ (Or.inr ⟨heq_ca, heq_cw⟩),
      Or.inr (Or.inl hround)⟩
  exact Relation.TransGen.trans
    (Relation.TransGen.trans
      (hb_of_po inv hi hlt_ca hi_ca (by rw [heq_ca]; rfl) p) hhb_mid)
    (hb_of_po inv hlt_cw hj hcw_j (by rw [heq_cw]; rfl) p)

/-- K11 CUDA `.atomic .sys` `SyncEdge` (`sendBump` → `recvWait`) for **ARBITRARY `p : Addr`** and
**ARBITRARY `reach : ShmemReach` (including `.ownRank`)**, using zero `CountingEdge`s! -/
private theorem hb_of_k11_cas {mode : FlagZeroMode} {reach : ShmemReach}
    {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j k : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (d : Fin g.W) (lp : Fin g.localWorldSize)
    (ht_i : inv.tags[i] = .sendBump (g.peerOf d lp) k hk (g.localRankOf d))
    (ht_j : inv.tags[j] = .recvWait d k hk lp) (p : Addr) :
    HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p i j := by
  have hH := ownRankHalfStride_eq mode g
  set s := g.peerOf d lp
  have hij : i < j := inv.k11_send_lt_recv i j hi hj d k hk lp ht_i ht_j
  have hcell_eq : g.flagCell (g.peerOf s (g.localRankOf d)) (g.localRankOf s) = g.flagCell d lp := by
    rw [g.peerOf_localRankOf_symm, g.localRankOf_peerOf]
  have hxi : (f.history[i]? >>= Occurrence.event?) =
      some (ctaAgent s, .bump ⟨.word (g.flagCell d lp), .set, 1, .atomic .sys .release⟩) := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi, ht_i]
    simp [OwnRankTag.toOcc, Occurrence.event?, hcell_eq]
  have hxj : (f.history[j]? >>= Occurrence.event?) =
      some (ctaAgent d, .wait (.word (g.flagCell d lp)) .eq 1 (.atomic .sys .acquire)) := by
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj, ht_j]
    simp [OwnRankTag.toOcc, Occurrence.event?, recvCasHead]
  have hsync : SyncEdge reach p
      (ctaAgent s, .bump ⟨.word (g.flagCell d lp), .set, 1, .atomic .sys .release⟩)
      (ctaAgent d, .wait (.word (g.flagCell d lp)) .eq 1 (.atomic .sys .acquire)) :=
    ⟨.word (g.flagCell d lp), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
     ⟨rfl, rfl, trivial, trivial⟩⟩
  have hrf : ReadsFrom f.history i j (.word (g.flagCell d lp)) := by
    refine ⟨hij, fun idx x hlt1 hlt2 hx => ?_, fun h => h⟩
    have hidx_lt : idx < inv.tags.length := by omega
    rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hidx_lt, Option.map_some, Option.some.injEq] at hx
    subst hx
    intro ak m hacc hwr
    cases htid : inv.tags[idx] with
    | openArr _ _ _ | openWait _ _ _ | closeArr _ _ _ | closeWait _ _ _ =>
      rw [htid] at hacc
      simp [OwnRankTag.toOcc, Occurrence.access, peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at hacc
    | idle _ _ =>
      rw [htid] at hacc; cases ak <;> cases m <;> simp [OwnRankTag.toOcc, Occurrence.access] at hacc
    | preWrite _ _ _ =>
      rw [htid] at hacc; cases ak <;> cases m <;> simp [OwnRankTag.toOcc, Occurrence.access, D3Geom.flagCell] at hacc
    | postRead _ _ _ =>
      rw [htid] at hacc; cases ak <;> cases m <;> simp [OwnRankTag.toOcc, Occurrence.access, D3Geom.flagCell] at hacc
      · simp [AccessKind.writes] at hwr
    | sendWait _ _ _ _ =>
      rw [htid] at hacc
      simp only [OwnRankTag.toOcc, Occurrence.access, sendCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hak : ak = .load := congrArg Prod.fst hacc
      rw [hak] at hwr; cases hwr
    | recvWait _ _ _ _ =>
      rw [htid] at hacc
      simp only [OwnRankTag.toOcc, Occurrence.access, recvCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hak : ak = .load := congrArg Prod.fst hacc
      rw [hak] at hwr; cases hwr
    | zeroFlag d' k' hk' lp' =>
      exfalso
      have hm_sys := inv.tag_mode idx hidx_lt d' k' hk' lp' htid
      rw [htid] at hacc
      simp only [OwnRankTag.toOcc, Occurrence.access, sysZeroEm, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hcell : g.flagCell d lp = g.flagCell d' lp' := congrArg (fun x => x.2.1) hacc
      obtain ⟨rfl, rfl⟩ := g.flagCell_inj hcell
      by_cases hle : k' ≤ k
      · have hlt_i : idx < i := lt_via_open inv hidx_lt hi hk
          (by rw [htid]; dsimp only [OwnRankTag.stageAfter, stOpenArr]
              have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hle
              have : zeroSteps mode g = g.localWorldSize := by rw [hm_sys]; rfl
              have := lp.isLt; omega)
          (by rw [ht_i]; dsimp only [OwnRankTag.stageAfter, stOpenWait, stSendFired]; omega)
        omega
      · have hgt : k < k' := by omega
        have hlt_idx : j < idx := lt_of_same_rank_stageAfter_lt inv hj hidx_lt
          (by rw [ht_j, htid]; rfl)
          (by rw [ht_j, htid]; dsimp only [OwnRankTag.stageAfter, stRecvFired]
              have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
              rw [Nat.add_mul, Nat.one_mul] at this; have := lp.isLt; omega)
        omega
    | sendBump s' k' hk' t' =>
      exfalso
      rw [htid] at hacc
      simp only [OwnRankTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hcell : g.flagCell d lp = g.flagCell (g.peerOf s' t') (g.localRankOf s') := congrArg (fun x => x.2.1) hacc
      obtain ⟨hd_eq, hlp_eq⟩ := g.flagCell_inj hcell
      have hs_eq : s' = s := by dsimp only [s]; rw [hd_eq, hlp_eq]; exact (g.peerOf_localRankOf_symm s' t').symm
      have ht_eq : t' = g.localRankOf d := by rw [hd_eq, g.localRankOf_peerOf]
      subst hs_eq; subst ht_eq
      by_cases hkeq : k' = k
      · subst hkeq; have := inv.tag_unique idx i hidx_lt hi (htid.trans ht_i.symm); omega
      · by_cases hlt : k' < k
        · have hlt_i : idx < i := lt_of_same_rank_stageAfter_lt inv hidx_lt hi
            (by rw [htid, ht_i]; rfl)
            (by rw [htid, ht_i]; dsimp only [OwnRankTag.stageAfter, stSendFired]
                have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k' + 1 ≤ k)
                rw [Nat.add_mul, Nat.one_mul] at this; omega)
          omega
        · have hgt : k < k' := by omega
          have hlt_idx : j < idx := lt_via_close inv hj hidx_lt hk
            (by rw [ht_j]; dsimp only [OwnRankTag.stageAfter, stRecvFired, stCloseArr]; have := lp.isLt; omega)
            (by rw [htid]; dsimp only [OwnRankTag.stageAfter, stCloseWait, stSendFired]
                have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
                omega)
          omega
    | recvBump d' k' hk' lp' =>
      exfalso
      rw [htid] at hacc
      simp only [OwnRankTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
      have hcell : g.flagCell d lp = g.flagCell d' lp' := congrArg (fun x => x.2.1) hacc
      obtain ⟨rfl, rfl⟩ := g.flagCell_inj hcell
      by_cases hkeq : k' = k
      · subst hkeq; have := inv.recvWait_lt_recvBump j idx hj hidx_lt d k' hk' lp ht_j htid; omega
      · by_cases hlt : k' < k
        · have hlt_i : idx < i := lt_via_open inv hidx_lt hi hk
            (by rw [htid]; dsimp only [OwnRankTag.stageAfter, stRecvFired, stOpenArr]
                have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k' + 1 ≤ k)
                rw [Nat.add_mul, Nat.one_mul] at this; have := lp.isLt; omega)
            (by rw [ht_i]; dsimp only [OwnRankTag.stageAfter, stOpenWait, stSendFired]; omega)
          omega
        · have hgt : k < k' := by omega
          have hlt_idx : j < idx := lt_of_same_rank_stageAfter_lt inv hj hidx_lt
            (by rw [ht_j, htid]; rfl)
            (by rw [ht_j, htid]; dsimp only [OwnRankTag.stageAfter, stRecvFired]
                have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k + 1 ≤ k')
                rw [Nat.add_mul, Nat.one_mul] at this; omega)
          omega
  exact SyncEdge.hb_of_readsFrom hsync hxi hxj rfl hrf

/-- Compose `HB` across launch-`k` K11 intra-node CAS barrier (`s` → `d`, same node),
valid for **ARBITRARY `p : Addr`** and **ARBITRARY `reach : ShmemReach` (including `.ownRank`)**! -/
private theorem hb_via_k11 {mode : FlagZeroMode} {reach : ShmemReach}
    {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) {i j k : Nat}
    (hi : i < inv.tags.length) (hj : j < inv.tags.length) (hk : k < K)
    (hsame : g.nodeOf (inv.tags[i]).rankOf = g.nodeOf (inv.tags[j]).rankOf)
    (h1 : (inv.tags[i]).stageAfter mode < stSendFired mode g k (g.localRankOf (inv.tags[j]).rankOf))
    (h2 : stRecvFired mode g k (g.localRankOf (inv.tags[i]).rankOf) < (inv.tags[j]).stageAfter mode)
    (p : Addr) :
    HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p i j := by
  have hstj := inv.tag_stage j hj
  set s := (inv.tags[i]).rankOf
  set d := (inv.tags[j]).rankOf
  set lp := g.localRankOf s
  have hs_peer : g.peerOf d lp = s := g.peerOf_localRankOf_of_sameNode hsame.symm
  have hrecvD : stRecvFired mode g k lp ≤ inv.stage d := by omega
  have hsendS : stSendFired mode g k (g.localRankOf d) ≤ inv.stage s := by
    have := inv.k11_order d k hk lp hrecvD; rwa [hs_peer] at this
  obtain ⟨isb, hisb⟩ := inv.has_tag (.sendBump (g.peerOf d lp) k hk (g.localRankOf d)) trivial
    (by dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf]; rw [hs_peer]; exact hsendS)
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
    (by rw [hisb_eq]; dsimp only [OwnRankTag.rankOf]; exact hs_peer.symm)
    (by rw [hisb_eq]; exact h1)
  have hirw_j : irw < j := lt_of_same_rank_stageAfter_lt inv hirw_lt hj
    (by rw [hirw_eq]; rfl) (by rw [hirw_eq]; exact h2)
  exact Relation.TransGen.trans
    (Relation.TransGen.trans
      (hb_of_po inv hi hisb_lt hi_isb (by rw [hisb_eq]; dsimp only [OwnRankTag.rankOf]; exact hs_peer.symm) p)
      (hb_of_k11_cas inv hisb_lt hirw_lt hk d lp hisb_eq hirw_eq p))
    (hb_of_po inv hirw_lt hj hirw_j (by rw [hirw_eq]; rfl) p)

/-! ### Unified `DRF`, `NoFault`, `Safe`, Progress, `HB`, Postcondition, and Inductive Reuse -/

private inductive TagAccessOR (g : D3Geom) (K : Nat) (p : Addr) (ak : AccessKind) (m : Mode) :
    OwnRankTag g K → Prop where
  | preWrite (r k hk) :
      p = payloadCell r → ak = .store → m = .plain → TagAccessOR g K p ak m (.preWrite r k hk)
  | zeroFlag (r k hk lp) :
      p = g.flagCell r lp → ak = .store → m = .atomic .sys .relaxed →
      TagAccessOR g K p ak m (.zeroFlag r k hk lp)
  | sendWait (r k hk t) :
      p = g.flagCell (g.peerOf r t) (g.localRankOf r) → ak = .load → m = .atomic .sys .relaxed →
      TagAccessOR g K p ak m (.sendWait r k hk t)
  | sendBump (r k hk t) :
      p = g.flagCell (g.peerOf r t) (g.localRankOf r) → ak = .store → m = .atomic .sys .release →
      TagAccessOR g K p ak m (.sendBump r k hk t)
  | recvWait (r k hk lp) :
      p = g.flagCell r lp → ak = .load → m = .atomic .sys .acquire →
      TagAccessOR g K p ak m (.recvWait r k hk lp)
  | recvBump (r k hk lp) :
      p = g.flagCell r lp → ak = .store → m = .atomic .sys .relaxed →
      TagAccessOR g K p ak m (.recvBump r k hk lp)
  | postReadPayload (r k hk) (t : Fin g.localWorldSize) :
      p = payloadCell (g.peerOf r t) → ak = .load → m = .plain →
      TagAccessOR g K p ak m (.postRead r k hk)
  | postReadObs (r k hk) (t : Fin g.localWorldSize) :
      p = g.obsCell r t k → ak = .store → m = .plain →
      TagAccessOR g K p ak m (.postRead r k hk)

private theorem tagAccessOR_of_toOcc {g : D3Geom} {K : Nat} {tag : OwnRankTag g K} {p : Addr}
    {ak : AccessKind} {m : Mode} (h : tag.toOcc.access p ak m) : TagAccessOR g K p ak m tag := by
  cases tag with
  | openArr _ _ _ | openWait _ _ _ | closeArr _ _ _ | closeWait _ _ _ =>
    simp [OwnRankTag.toOcc, Occurrence.access, peArriveEv, peWaitEv, Event.accesses, Bump.accesses, peBarCounter] at h
  | idle _ _ =>
    cases ak <;> cases m <;> simp [OwnRankTag.toOcc, Occurrence.access] at h
  | preWrite r k hk =>
    cases ak <;> cases m <;> simp only [OwnRankTag.toOcc, Occurrence.access] at h <;> try exact False.elim h
    have hp : p = payloadCell r := by
      cases p; rcases h with ⟨rfl, rfl, h3⟩; have h3' := of_decide_eq_true h3; subst h3'; rfl
    exact .preWrite r k hk hp rfl rfl
  | zeroFlag r k hk lp =>
    simp only [OwnRankTag.toOcc, Occurrence.access, sysZeroEm, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩; exact .zeroFlag r k hk lp rfl rfl rfl
  | sendWait r k hk t =>
    simp only [OwnRankTag.toOcc, Occurrence.access, sendCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩; exact .sendWait r k hk t rfl rfl rfl
  | sendBump r k hk t =>
    simp only [OwnRankTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩; exact .sendBump r k hk t rfl rfl rfl
  | recvWait r k hk lp =>
    simp only [OwnRankTag.toOcc, Occurrence.access, recvCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩; exact .recvWait r k hk lp rfl rfl rfl
  | recvBump r k hk lp =>
    simp only [OwnRankTag.toOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with ⟨rfl, rfl, rfl⟩; exact .recvBump r k hk lp rfl rfl rfl
  | postRead r k hk =>
    cases ak <;> cases m <;> simp only [OwnRankTag.toOcc, Occurrence.access] at h <;> try exact False.elim h
    · obtain ⟨t, hp⟩ := h; exact .postReadPayload r k hk t hp rfl rfl
    · obtain ⟨hsp, hreg, hoff⟩ := h
      have hoff' := of_decide_eq_true hoff
      have hlt : p.offset - k * g.localWorldSize < g.localWorldSize := by
        rw [Nat.add_mul, Nat.one_mul] at hoff'; omega
      refine .postReadObs r k hk ⟨p.offset - k * g.localWorldSize, hlt⟩ ?_ rfl rfl
      cases p; dsimp only [D3Geom.obsCell] at hsp hreg hoff' ⊢
      subst hsp; subst hreg; congr 1; omega

/-- Unified `DRF` at **arbitrary `reach : ShmemReach` (including `ShmemReach.ownRank`)**
for both `.sysAtomicZero` (from arbitrary dirty `σ`) and `.noZero` (from `FlagsZero g σ`). -/
private theorem positive_drf {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) :
    DRF (d3ReuseOwnRankLaunch mode Bool.true reach g K w) σ := by
  intro sched f run hrace
  obtain ⟨inv⟩ := ownRankInv_of_run hmode hInit run
  obtain ⟨i, j, x, y, p, ak1, ak2, m1, m2, hij, hxi, hxj, hacc1, hacc2, hwr, hnotAt, hnotHB⟩ := hrace
  have hH := ownRankHalfStride_eq mode g
  have hi : i < inv.tags.length := by
    by_contra hge; rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_none (by omega)] at hxi; cases hxi
  have hj : j < inv.tags.length := by
    by_contra hge; rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_none (by omega)] at hxj; cases hxj
  rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hi, Option.map_some, Option.some.injEq] at hxi
  rw [inv.tags_eq, List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.some.injEq] at hxj
  subst hxi; subst hxj
  by_cases hrk : (inv.tags[i]).rankOf = (inv.tags[j]).rankOf
  · exact hnotHB (hb_of_po inv hi hj hij hrk p)
  · have hta1 := tagAccessOR_of_toOcc hacc1
    have hta2 := tagAccessOR_of_toOcc hacc2
    have hatom_sys : ∀ o₁ o₂, Mode.AtomicFor (inv.tags[i]).toOcc.owner (inv.tags[j]).toOcc.owner
        (.atomic .sys o₁) (.atomic .sys o₂) := fun _ _ => ⟨trivial, trivial⟩
    have hgo : ∀ t1 t2, inv.tags[i] = t1 → inv.tags[j] = t2 →
        TagAccessOR g K p ak1 m1 t1 → TagAccessOR g K p ak2 m2 t2 → False := by
      intro t1 t2 ht1 ht2 hta1' hta2'
      cases hta1' with
      | zeroFlag _ _ _ _ hp1 _ hm1 | sendWait _ _ _ _ hp1 _ hm1 | sendBump _ _ _ _ hp1 _ hm1
      | recvWait _ _ _ _ hp1 _ hm1 | recvBump _ _ _ _ hp1 _ hm1 =>
        cases hta2' with
        | zeroFlag _ _ _ _ _ _ hm2 | sendWait _ _ _ _ _ _ hm2 | sendBump _ _ _ _ _ _ hm2
        | recvWait _ _ _ _ _ _ hm2 | recvBump _ _ _ _ _ _ hm2 =>
          rw [hm1, hm2] at hnotAt; exact hnotAt (hatom_sys _ _)
        | preWrite _ _ _ hp2 _ _ | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.flagCell, payloadCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.flagCell, D3Geom.obsCell] at hp2
      | preWrite r₁ k₁ hk₁ hp1 _ _ =>
        cases hta2' with
        | zeroFlag _ _ _ _ hp2 _ _ | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.flagCell] at hp2
        | preWrite r₂ _ _ hp2 _ _ =>
          rw [hp1] at hp2
          exact hrk (by rw [ht1, ht2]; exact Fin.ext (Space.global.inj (congrArg Addr.space hp2)))
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.obsCell] at hp2
        | postReadPayload r₂ k₂ hk₂ t₂ hp2 _ _ =>
          rw [hp1] at hp2
          have hr_eq : r₁ = g.peerOf r₂ t₂ := Fin.ext (Space.global.inj (congrArg Addr.space hp2))
          have hsame : g.nodeOf r₁ = g.nodeOf r₂ := hr_eq ▸ g.nodeOf_peerOf r₂ t₂
          by_cases hle : k₁ ≤ k₂
          · -- Same launch (`k₁ = k₂`) AND forward cross-launch (`k₁ < k₂`):
            -- PO on `r₁` → launch-`k₂` K11 `.atomic .sys` `SyncEdge` → PO on `r₂`!
            -- Works at `reach = .ownRank` with ZERO PE barrier needed!
            exact hnotHB (hb_via_k11 inv hi hj hk₂ (by rw [ht1, ht2]; exact hsame)
              (by rw [ht1, ht2]; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf, stPreWrite, stSendFired]
                  have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hle; omega)
              (by rw [ht1, ht2]; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf, stRecvFired, stPostRead]
                  have := (g.localRankOf r₁).isLt; omega) p)
          · have hgt : k₂ < k₁ := by omega
            have hji : j < i := lt_via_close inv hj hi hk₂
              (by rw [ht2]; dsimp only [OwnRankTag.stageAfter, stPostRead, stCloseArr]; omega)
              (by rw [ht1]; dsimp only [OwnRankTag.stageAfter, stCloseWait, stPreWrite]
                  have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k₂ + 1 ≤ k₁)
                  omega)
            omega
      | postReadPayload r₁ k₁ hk₁ t₁ hp1 hak1 _ =>
        cases hta2' with
        | zeroFlag _ _ _ _ hp2 _ _ | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.flagCell] at hp2
        | postReadObs _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [payloadCell, D3Geom.obsCell] at hp2
        | postReadPayload _ _ _ _ _ hak2 _ =>
          rw [hak1, hak2] at hwr; simp [AccessKind.writes] at hwr
        | preWrite r₂ k₂ hk₂ hp2 _ _ =>
          rw [hp1] at hp2
          have hr_eq : g.peerOf r₁ t₁ = r₂ := Fin.ext (Space.global.inj (congrArg Addr.space hp2))
          have hsame : g.nodeOf r₂ = g.nodeOf r₁ := hr_eq ▸ g.nodeOf_peerOf r₁ t₁
          by_cases hlt : k₁ < k₂
          · -- Backward cross-launch (`postRead r₁ k₁` → `preWrite r₂ k₂`):
            -- L310 closing PE barrier `RoundEdge` on `payloadCell r₂`!
            -- Acquiring rank is `r₂` and `(payloadCell r₂).space = .global r₂.val` → holds at `.ownRank`!
            exact hnotHB (hb_via_close_ownRank inv hi hj hk₁
              (by rw [ht1]; dsimp only [OwnRankTag.stageAfter, stPostRead, stCloseArr]; omega)
              (by rw [ht2]; dsimp only [OwnRankTag.stageAfter, stCloseWait, stPreWrite]
                  have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) (by omega : k₁ + 1 ≤ k₂)
                  omega)
              p (by rw [hp1, hr_eq, ht2]; rfl))
          · have hle : k₂ ≤ k₁ := by omega
            have hji : j < i := HB.lt (hb_via_k11 inv hj hi hk₁ (by rw [ht1, ht2]; exact hsame)
              (by rw [ht1, ht2]; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf, stPreWrite, stSendFired]
                  have := Nat.mul_le_mul_right (ownRankHalfStride mode Bool.true g) hle; omega)
              (by rw [ht1, ht2]; dsimp only [OwnRankTag.stageAfter, OwnRankTag.rankOf, stRecvFired, stPostRead]
                  have := (g.localRankOf r₂).isLt; omega) p)
            omega
      | postReadObs r₁ _ _ _ hp1 _ _ =>
        cases hta2' with
        | zeroFlag _ _ _ _ hp2 _ _ | sendWait _ _ _ _ hp2 _ _ | sendBump _ _ _ _ hp2 _ _
        | recvWait _ _ _ _ hp2 _ _ | recvBump _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.obsCell, D3Geom.flagCell] at hp2
        | preWrite _ _ _ hp2 _ _ | postReadPayload _ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2; simp [D3Geom.obsCell, payloadCell] at hp2
        | postReadObs r₂ _ _ _ hp2 _ _ =>
          rw [hp1] at hp2
          exact hrk (by rw [ht1, ht2]; exact Fin.ext (Space.global.inj (congrArg Addr.space hp2)))
    exact hgo _ _ rfl rfl hta1 hta2

/-- Helper: every `segment` step at `ready pc` succeeds from any reachable state. -/
private theorem ready_can_step {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    {f : Config Nat} (inv : OwnRankInv mode reach g K w σ f)
    (r : Fin g.W) (pc : Nat) (hat : f.pc (ctaAgent r) = some (.ready pc)) :
    ∃ next, step (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f (.agent (ctaAgent r)) next := by
  have hnotPlain : mode ≠ .plainZero := by rcases hmode with rfl | rfl <;> decide
  have hnoIF : ∀ p, ¬ InFlight f.trace p := fun p => by
    rw [Machine.trace, inv.tags_eq]; exact not_inFlight_of_tags p
  have hseg_ok : ∀ (seg : Segment) (mem : DistState),
      (rankProgramOwnRank mode Bool.true g K r).segment pc = seg →
      seg.agent = ctaAgent r →
      (∀ p, p ∈ seg.reads f.mem ∪ seg.writes f.mem → AccessibleAt d3Symm (ctaAgent r) p) →
      seg.run f.mem = some mem →
      ∃ next, step (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f (.agent (ctaAgent r)) next := by
    intro seg mem hcode hown hacc hrun
    exact ⟨_, step.segment hat (by rw [d3ReuseOwnRankLaunch_program_rank]; exact hcode.symm)
      hown (fun p hp => ⟨hacc p hp, hnoIF p⟩) hrun⟩
  by_cases hpc_lt : pc < K * ownRankStride mode Bool.true g
  · by_cases hrem0 : pc % ownRankStride mode Bool.true g = 0
    · refine hseg_ok (writePayloadSeg g r (pc / ownRankStride mode Bool.true g)) _
        (by unfold rankProgramOwnRank; simp [hpc_lt, hrem0]) rfl (fun p hp => ?_) rfl
      rcases hp with h | h
      · cases h
      · change p.space = .global r.val ∧ _ at h
        exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩
    · by_cases hremPost : pc % ownRankStride mode Bool.true g = zeroSteps mode g + 2 + 2 * g.localWorldSize
      · refine hseg_ok (readPeersPayloadSeg g r (pc / ownRankStride mode Bool.true g)) _
          (by unfold rankProgramOwnRank; simp [hpc_lt, hnotPlain, hremPost]) rfl (fun p hp => ?_) rfl
        rcases hp with ⟨t, rfl⟩ | h
        · exact ⟨trivial, Or.inr (by simp [d3Symm, payloadCell])⟩
        · change p.space = .global r.val ∧ _ at h
          exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩
      · refine hseg_ok (idleSeg (ctaAgent r)) _
          (by unfold rankProgramOwnRank; simp [hpc_lt, hrem0, hnotPlain, hremPost]) rfl
          (fun _ hp => by cases hp with | inl h => cases h | inr h => cases h) rfl
  · refine hseg_ok (idleSeg (ctaAgent r)) _ (by unfold rankProgramOwnRank; simp [hpc_lt]) rfl
      (fun _ hp => by cases hp with | inl h => cases h | inr h => cases h) rfl

/-- Helper: at a `sendWait` waiting cursor, the target flag cell holds `.readAs .nat = some 0`! -/
private theorem flag_zero_at_send {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    (hInit : InitOk mode g σ) {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) (s : Fin g.W) (k : Nat) (hk : k < K)
    (t : Fin g.localWorldSize)
    (hst : inv.stage s = k * ownRankHalfStride mode Bool.true g + 2 * (zeroSteps mode g + 2 + t.val) + 1) :
    (f.mem.cell (g.flagCell (g.peerOf s t) (g.localRankOf s))).readAs .nat = some 0 := by
  have hH := ownRankHalfStride_eq mode g
  set d := g.peerOf s t
  set lp := g.localRankOf s
  have hpeer_back : g.peerOf d lp = s := g.peerOf_localRankOf_symm s t
  have hlr_d : g.localRankOf d = t := g.localRankOf_peerOf s t
  rw [inv.flag_mem d lp]
  unfold expectedFlagCellOR
  have hopen_s : roundWaitSt mode g (2 * k + 1) ≤ inv.stage s := by
    unfold roundWaitSt stOpenWait; rw [if_pos (by omega), show (2 * k + 1) / 2 = k by omega]; omega
  have hoa_d : stOpenArr mode g k ≤ inv.stage d := by
    have h := inv.phase_lock (2 * k + 1) (by omega) (by omega) ⟨s, hopen_s⟩ d
    unfold roundArrSt at h; rw [if_pos (by omega), show (2 * k + 1) / 2 = k by omega] at h; exact h
  by_cases hfw : flagWrittenOnce mode g inv.stage d lp
  · rw [if_neg (by rintro (rfl | hnot); exact absurd hk (by omega); exact hnot hfw)]
    rw [if_neg]
    · rfl
    · rintro ⟨k', hk', hs', hd'⟩
      rw [hpeer_back, hlr_d] at hs'
      by_cases hlt1 : k' < k
      · have h1 : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
            k * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul] at h1
        unfold stRecvFired at hd'; unfold stOpenArr at hoa_d; have := lp.isLt; omega
      · have hge1 : k ≤ k' := by omega
        have h1 : k * ownRankHalfStride mode Bool.true g ≤
            k' * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hge1
        unfold stSendFired at hs'; omega
  · rw [if_pos (Or.inr hfw)]
    rcases hmode with rfl | rfl
    · exfalso; apply hfw; unfold flagWrittenOnce stZeroFlag
      unfold stOpenArr at hoa_d; have := lp.isLt
      have : zeroSteps .sysAtomicZero g = g.localWorldSize := rfl; omega
    · exact hInit rfl d lp

/-- Unified fault-freedom (`¬ Fault`) for `.sysAtomicZero` and `.noZero` at arbitrary `reach`. -/
private theorem positive_no_fault {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) sched f) :
    ¬ Fault (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f := by
  obtain ⟨inv⟩ := ownRankInv_of_run hmode hInit run
  have hnoIF : ∀ p, ¬ InFlight f.trace p := fun p => by
    rw [Machine.trace, inv.tags_eq]; exact not_inFlight_of_tags p
  have hnoPF : ∀ x, ¬ PendingFence f.toMachine x := fun x hpf => by
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho
  rintro (⟨a, cur, hat, hnostep, hbad⟩ | ⟨o, ho, _⟩)
  · have ha_mem : a ∈ peRoster g.W := by
      by_contra hna; rw [inv.pc_other a hna] at hat; cases hat
    obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha_mem
    cases cur with
    | ready pc => exact hnostep (ready_can_step hmode inv r pc hat)
    | waiting hd tl kCont =>
      have hpc_eq := hat; rw [inv.pc_rank r] at hpc_eq
      obtain ⟨hst_lt, hodd, hnext⟩ := cursorAtStage_odd mode g K r hpc_eq
      set pc := inv.stage r / 2
      have hpc_lt : pc < K * ownRankStride mode Bool.true g := by omega
      obtain ⟨h2pc, hk_lt, hrem_lt⟩ := stage_div_mod_of_pc hpc_lt
      set k := pc / ownRankStride mode Bool.true g
      set rem := pc % ownRankStride mode Bool.true g
      have hst_eq : inv.stage r = k * ownRankHalfStride mode Bool.true g + 2 * rem + 1 := by omega
      unfold rankProgramOwnRank at hnext; dsimp only at hnext; rw [if_pos hpc_lt] at hnext
      simp only [↓reduceIte] at hnext
      by_cases h0 : rem < zeroSteps mode g
      · rw [dif_pos h0] at hnext
        have hm_sys : mode = .sysAtomicZero := by
          rcases hmode with rfl | rfl
          · rfl
          · simp [zeroSteps] at h0
        subst hm_sys; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
        exact hnostep ⟨_, step.fire hat (fun x hx => by simp [sysZeroEm] at hx; subst hx; exact ctaAgent_within_self r)
          (.cons (fun _ _ _ hacc => by
              simp only [sysZeroEm, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
              rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => hnoIF p) (hnoPF _) (.store _ _ _ _) (.nil _))⟩
      · rw [dif_neg h0] at hnext
        by_cases hz : rem = zeroSteps mode g
        · rw [dif_pos hz] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
          exact hnostep ⟨_, step.fire hat (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
            (.cons (fun _ _ _ hacc => by simp [peArriveEv, Event.accesses, Bump.accesses, peBarCounter] at hacc)
              (fun _ p _ _ => hnoIF p) (hnoPF _)
              (.bump _ _ (Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter)
                (fun _ => rfl)) (.nil _))⟩
        · rw [dif_neg hz] at hnext
          by_cases hz1 : rem = zeroSteps mode g + 1
          · rw [dif_pos hz1] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
            by_cases hge : (2 * k + 1) * g.W ≤ Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter
            · exact hnostep ⟨_, step.fire hat (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
                (.cons (fun _ _ _ hacc => by simp [peWaitEv, Event.accesses, peBarCounter] at hacc)
                  (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ _ rfl hge) (.nil _))⟩
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r,
                ⟨[], _, [], f.toMachine, [], rfl, .nil _,
                  ⟨fun _ _ _ hacc => by simp [peWaitEv, Event.accesses, peBarCounter] at hacc,
                   fun _ p _ _ => hnoIF p,
                   Or.inr ⟨peBarCounter, .ge, _, .shmem .acquire, _, rfl, rfl, rfl, by simp only [Cmp.holds]; exact hge⟩⟩⟩⟩
          · rw [dif_neg hz1] at hnext
            by_cases hsend : rem < zeroSteps mode g + 2 + g.localWorldSize
            · rw [dif_pos hsend] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
              set t : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2), by omega⟩
              have hzero := flag_zero_at_send hmode hInit inv r k hk_lt t (by dsimp only [t]; omega)
              exact hnostep ⟨_, step.fire hat
                (fun x hx => by
                  simp only [sendCasHead, sendCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
                  rcases hx with rfl | rfl <;> exact ctaAgent_within_self r)
                (.cons (fun _ _ _ hacc => by
                    simp only [sendCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                    rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
                  (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ 0 hzero rfl)
                  (.cons (fun _ _ _ hacc => by
                      simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                      rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
                    (fun _ p _ _ => by
                      have : ¬ InFlight (f.trace ++ [(ctaAgent r, (sendCasHead g r t).event)]) p := by
                        rintro ⟨tr, hpos, _⟩
                        unfold Transfer.pending at hpos
                        have h0' : (f.trace ++ [(ctaAgent r, (sendCasHead g r t).event)]).countP
                            (fun x => decide (x.2 = .initiate tr)) = 0 := by
                          rw [List.countP_append, List.countP_singleton]
                          have h1 : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
                            rw [List.countP_eq_zero]; intro x hx
                            rw [Machine.trace, inv.tags_eq, List.mem_filterMap] at hx
                            obtain ⟨_, hmem, hev⟩ := hx
                            obtain ⟨tag, _, rfl⟩ := List.mem_map.mp hmem
                            cases tag <;> simp [OwnRankTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv,
                              sysZeroEm, sendCasHead, recvCasHead] at hev <;> rcases hev with ⟨_, rfl⟩ <;> simp
                          simp [h1, sendCasHead]
                        omega
                      simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using this)
                    (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho)
                    (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))⟩
            · rw [dif_neg hsend] at hnext
              by_cases hrecv : rem < zeroSteps mode g + 2 + 2 * g.localWorldSize
              · rw [dif_pos hrecv] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
                set lp : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩
                have hval : (f.mem.cell (g.flagCell r lp)).readAs .nat = some 1 ∨
                    (f.mem.cell (g.flagCell r lp)).readAs .nat = some 0 := by
                  rw [inv.flag_mem r lp]; unfold expectedFlagCellOR
                  by_cases h1 : K = 0 ∨ ¬ flagWrittenOnce mode g inv.stage r lp
                  · rw [if_pos h1]
                    rcases h1 with rfl | hnot
                    · omega
                    · rcases hmode with rfl | rfl
                      · exfalso; apply hnot; unfold flagWrittenOnce stZeroFlag; have := lp.isLt; omega
                      · exact Or.inr (hInit rfl r lp)
                  · rw [if_neg h1]
                    by_cases h2 : ∃ k', k' < K ∧ stSendFired mode g k' (g.localRankOf r) ≤
                        inv.stage (g.peerOf r lp) ∧ inv.stage r < stRecvFired mode g k' lp
                    · rw [if_pos h2]; exact Or.inl rfl
                    · rw [if_neg h2]; exact Or.inr rfl
                rcases hval with h1 | h0'
                · exact hnostep ⟨_, step.fire hat
                    (fun x hx => by
                      simp only [recvCasHead, recvCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
                      rcases hx with rfl | rfl <;> exact ctaAgent_within_self r)
                    (.cons (fun _ _ _ hacc => by
                        simp only [recvCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                        rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
                      (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ 1 h1 rfl)
                      (.cons (fun _ _ _ hacc => by
                          simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                          rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
                        (fun _ p _ _ => by
                          have : ¬ InFlight (f.trace ++ [(ctaAgent r, (recvCasHead g r lp).event)]) p := by
                            rintro ⟨tr, hpos, _⟩
                            unfold Transfer.pending at hpos
                            have h0'' : (f.trace ++ [(ctaAgent r, (recvCasHead g r lp).event)]).countP
                                (fun x => decide (x.2 = .initiate tr)) = 0 := by
                              rw [List.countP_append, List.countP_singleton]
                              have h1' : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
                                rw [List.countP_eq_zero]; intro x hx
                                rw [Machine.trace, inv.tags_eq, List.mem_filterMap] at hx
                                obtain ⟨_, hmem, hev⟩ := hx
                                obtain ⟨tag, _, rfl⟩ := List.mem_map.mp hmem
                                cases tag <;> simp [OwnRankTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv,
                                  sysZeroEm, sendCasHead, recvCasHead] at hev <;> rcases hev with ⟨_, rfl⟩ <;> simp
                              simp [h1', recvCasHead]
                            omega
                          simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using this)
                        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho)
                        (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))⟩
                · exact hbad ⟨fun x hx => by
                      simp only [recvCasHead, recvCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
                      rcases hx with rfl | rfl <;> exact ctaAgent_within_self r,
                    ⟨[], _, recvCasTail g r lp, f.toMachine, [], rfl, .nil _,
                      ⟨fun _ _ _ hacc => by
                          simp only [recvCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                          rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩,
                       fun _ p _ _ => hnoIF p,
                       Or.inr ⟨.word (g.flagCell r lp), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl, h0', by simp [Cmp.holds]⟩⟩⟩⟩
              · rw [dif_neg hrecv] at hnext
                by_cases hca : rem = zeroSteps mode g + 2 + 2 * g.localWorldSize
                · rw [if_pos hca] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
                  exact hnostep ⟨_, step.fire hat (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
                    (.cons (fun _ _ _ hacc => by simp [peArriveEv, Event.accesses, Bump.accesses, peBarCounter] at hacc)
                      (fun _ p _ _ => hnoIF p) (hnoPF _)
                      (.bump _ _ (Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter)
                        (fun _ => rfl)) (.nil _))⟩
                · rw [if_neg hca] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
                  by_cases hge : (2 * k + 2) * g.W ≤ Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter
                  · exact hnostep ⟨_, step.fire hat (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
                      (.cons (fun _ _ _ hacc => by simp [peWaitEv, Event.accesses, peBarCounter] at hacc)
                        (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ _ rfl hge) (.nil _))⟩
                  · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r,
                      ⟨[], _, [], f.toMachine, [], rfl, .nil _,
                        ⟨fun _ _ _ hacc => by simp [peWaitEv, Event.accesses, peBarCounter] at hacc,
                         fun _ p _ _ => hnoIF p,
                         Or.inr ⟨peBarCounter, .ge, _, .shmem .acquire, _, rfl, rfl, rfl, by simp only [Cmp.holds]; exact hge⟩⟩⟩⟩
  · rw [inv.pending_empty] at ho; cases ho

private theorem positive_safe {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) :
    Safe (d3ReuseOwnRankLaunch mode Bool.true reach g K w) σ :=
  ⟨positive_sound hmode reach g K w,
   positive_drf hmode reach g K w σ hInit,
   fun _ _ run => positive_no_fault hmode reach g K w σ hInit run⟩

/-- Helper: minimum-stage incomplete rank can always take a step (proving `CanCompleteFromEveryPrefix`). -/
private theorem min_incomplete_can_step {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState}
    (hInit : InitOk mode g σ) {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) (r : Fin g.W)
    (hlt : inv.stage r < 2 * (K * ownRankStride mode Bool.true g) + 1)
    (hmin : ∀ q : Fin g.W, inv.stage r ≤ inv.stage q) :
    ∃ next, step (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f (.agent (ctaAgent r)) next := by
  have hnoIF : ∀ p, ¬ InFlight f.trace p := fun p => by
    rw [Machine.trace, inv.tags_eq]; exact not_inFlight_of_tags p
  have hnoPF : ∀ x, ¬ PendingFence f.toMachine x := fun x hpf => by
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho
  have hpc := inv.pc_rank r
  by_cases hev : inv.stage r % 2 = 0
  · have hready : f.pc (ctaAgent r) = some (.ready (inv.stage r / 2)) := by
      rw [hpc]; unfold cursorAtStage
      by_cases h1 : inv.stage r < 2 * (K * ownRankStride mode Bool.true g)
      · rw [if_pos h1, if_pos hev]
      · rw [if_neg h1, if_pos (by omega)]; congr 2; omega
    exact ready_can_step hmode inv r (inv.stage r / 2) hready
  · have hlt2 : inv.stage r < 2 * (K * ownRankStride mode Bool.true g) := by omega
    set pc := inv.stage r / 2
    have hpc_lt : pc < K * ownRankStride mode Bool.true g := by omega
    obtain ⟨h2pc, hk_lt, hrem_lt⟩ := stage_div_mod_of_pc hpc_lt
    set k := pc / ownRankStride mode Bool.true g
    set rem := pc % ownRankStride mode Bool.true g
    have hst_eq : inv.stage r = k * ownRankHalfStride mode Bool.true g + 2 * rem + 1 := by omega
    have hwait_pc : f.pc (ctaAgent r) =
        ((rankProgramOwnRank mode Bool.true g K r).next pc (DistState.single default)).cursor := by
      rw [hpc]; unfold cursorAtStage; rw [if_pos hlt2, if_neg hev]
    have hsum_ge : ∀ m, 1 ≤ m → m ≤ 2 * K → roundArrSt mode g m ≤ inv.stage r →
        m * g.W ≤ Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter := by
      intro m hm1 hm2 hra
      rw [inv.bar_count]
      have haux : ∀ l : List (Fin g.W), m * l.length ≤ (l.map (fun q => ownStageArrivals mode g K (inv.stage q))).sum := by
        intro l
        induction l with
        | nil => simp
        | cons a tl ih =>
          have ha : m ≤ ownStageArrivals mode g K (inv.stage a) :=
            (ownStageArrivals_ge_iff mode g K hm1 hm2 (inv.stage a)).mpr (Nat.le_trans hra (hmin a))
          simp only [List.length_cons, List.map_cons, List.sum_cons, Nat.mul_succ]; omega
      have h1 := haux (List.finRange g.W)
      rwa [List.length_finRange] at h1
    unfold rankProgramOwnRank at hwait_pc; dsimp only at hwait_pc; rw [if_pos hpc_lt] at hwait_pc
    by_cases h0 : rem < zeroSteps mode g
    · rw [dif_pos h0] at hwait_pc
      have hm_sys : mode = .sysAtomicZero := by
        rcases hmode with rfl | rfl
        · rfl
        · simp [zeroSteps] at h0
      subst hm_sys; simp only [Next.cursor] at hwait_pc
      exact ⟨_, step.fire hwait_pc (fun x hx => by simp [sysZeroEm] at hx; subst hx; exact ctaAgent_within_self r)
        (.cons (fun _ _ _ hacc => by
            simp only [sysZeroEm, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ p _ _ => hnoIF p) (hnoPF _) (.store _ _ _ _) (.nil _))⟩
    · rw [dif_neg h0] at hwait_pc
      by_cases hz : rem = zeroSteps mode g
      · rw [dif_pos hz] at hwait_pc; simp only [Next.cursor] at hwait_pc
        exact ⟨_, step.fire hwait_pc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
          (.cons (fun _ _ _ hacc => by simp [peArriveEv, Event.accesses, Bump.accesses, peBarCounter] at hacc)
            (fun _ p _ _ => hnoIF p) (hnoPF _)
            (.bump _ _ (Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter)
              (fun _ => rfl)) (.nil _))⟩
      · rw [dif_neg hz] at hwait_pc
        by_cases hz1 : rem = zeroSteps mode g + 1
        · rw [dif_pos hz1] at hwait_pc; simp only [Next.cursor] at hwait_pc
          have hge := hsum_ge (2 * k + 1) (by omega) (by omega)
            (by unfold roundArrSt stOpenArr; rw [if_pos (by omega), show (2 * k + 1) / 2 = k by omega]; omega)
          exact ⟨_, step.fire hwait_pc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
            (.cons (fun _ _ _ hacc => by simp [peWaitEv, Event.accesses, peBarCounter] at hacc)
              (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ _ rfl hge) (.nil _))⟩
        · rw [dif_neg hz1] at hwait_pc
          by_cases hsend : rem < zeroSteps mode g + 2 + g.localWorldSize
          · rw [dif_pos hsend] at hwait_pc; simp only [Next.cursor] at hwait_pc
            set t : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2), by omega⟩
            have hzero := flag_zero_at_send hmode hInit inv r k hk_lt t (by dsimp only [t]; omega)
            exact ⟨_, step.fire hwait_pc
              (fun x hx => by
                simp only [sendCasHead, sendCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
                rcases hx with rfl | rfl <;> exact ctaAgent_within_self r)
              (.cons (fun _ _ _ hacc => by
                  simp only [sendCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                  rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
                (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ 0 hzero rfl)
                (.cons (fun _ _ _ hacc => by
                    simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                    rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
                  (fun _ p _ _ => by
                    have : ¬ InFlight (f.trace ++ [(ctaAgent r, (sendCasHead g r t).event)]) p := by
                      rintro ⟨tr, hpos, _⟩
                      unfold Transfer.pending at hpos
                      have h0' : (f.trace ++ [(ctaAgent r, (sendCasHead g r t).event)]).countP
                          (fun x => decide (x.2 = .initiate tr)) = 0 := by
                        rw [List.countP_append, List.countP_singleton]
                        have h1 : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
                          rw [List.countP_eq_zero]; intro x hx
                          rw [Machine.trace, inv.tags_eq, List.mem_filterMap] at hx
                          obtain ⟨_, hmem, hev⟩ := hx
                          obtain ⟨tag, _, rfl⟩ := List.mem_map.mp hmem
                          cases tag <;> simp [OwnRankTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv,
                            sysZeroEm, sendCasHead, recvCasHead] at hev <;> rcases hev with ⟨_, rfl⟩ <;> simp
                        simp [h1, sendCasHead]
                      omega
                    simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using this)
                  (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho)
                  (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))⟩
          · rw [dif_neg hsend] at hwait_pc
            by_cases hrecv : rem < zeroSteps mode g + 2 + 2 * g.localWorldSize
            · rw [dif_pos hrecv] at hwait_pc; simp only [Next.cursor] at hwait_pc
              set lp : Fin g.localWorldSize := ⟨rem - (zeroSteps mode g + 2 + g.localWorldSize), by omega⟩
              have h1 : (f.mem.cell (g.flagCell r lp)).readAs .nat = some 1 := by
                rw [inv.flag_mem r lp]; unfold expectedFlagCellOR
                have hs_ge : stSendFired mode g k (g.localRankOf r) ≤ inv.stage (g.peerOf r lp) := by
                  have hmr := hmin (g.peerOf r lp)
                  unfold stSendFired; have := (g.localRankOf r).isLt; omega
                have hfw : flagWrittenOnce mode g inv.stage r lp := by
                  rcases hmode with rfl | rfl
                  · unfold flagWrittenOnce stZeroFlag; have := lp.isLt; omega
                  · unfold flagWrittenOnce
                    have : stSendFired .noZero g 0 (g.localRankOf r) ≤ stSendFired .noZero g k (g.localRankOf r) := by
                      unfold stSendFired; omega
                    omega
                rw [if_neg (by rintro (rfl | hnot); exact absurd hk_lt (by omega); exact hnot hfw)]
                rw [if_pos ⟨k, hk_lt, hs_ge, by unfold stRecvFired; dsimp only [lp]; omega⟩]
                rfl
              exact ⟨_, step.fire hwait_pc
                (fun x hx => by
                  simp only [recvCasHead, recvCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
                  rcases hx with rfl | rfl <;> exact ctaAgent_within_self r)
                (.cons (fun _ _ _ hacc => by
                    simp only [recvCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                    rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
                  (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ 1 h1 rfl)
                  (.cons (fun _ _ _ hacc => by
                      simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
                      rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
                    (fun _ p _ _ => by
                      have : ¬ InFlight (f.trace ++ [(ctaAgent r, (recvCasHead g r lp).event)]) p := by
                        rintro ⟨tr, hpos, _⟩
                        unfold Transfer.pending at hpos
                        have h0' : (f.trace ++ [(ctaAgent r, (recvCasHead g r lp).event)]).countP
                            (fun x => decide (x.2 = .initiate tr)) = 0 := by
                          rw [List.countP_append, List.countP_singleton]
                          have h1' : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
                            rw [List.countP_eq_zero]; intro x hx
                            rw [Machine.trace, inv.tags_eq, List.mem_filterMap] at hx
                            obtain ⟨_, hmem, hev⟩ := hx
                            obtain ⟨tag, _, rfl⟩ := List.mem_map.mp hmem
                            cases tag <;> simp [OwnRankTag.toOcc, Occurrence.event?, peArriveEv, peWaitEv,
                              sysZeroEm, sendCasHead, recvCasHead] at hev <;> rcases hev with ⟨_, rfl⟩ <;> simp
                          simp [h1', recvCasHead]
                        omega
                      simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using this)
                    (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho)
                    (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))⟩
            · rw [dif_neg hrecv] at hwait_pc
              by_cases hca : rem = zeroSteps mode g + 2 + 2 * g.localWorldSize
              · rw [if_pos hca, if_pos rfl] at hwait_pc; simp only [Next.cursor] at hwait_pc
                exact ⟨_, step.fire hwait_pc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
                  (.cons (fun _ _ _ hacc => by simp [peArriveEv, Event.accesses, Bump.accesses, peBarCounter] at hacc)
                    (fun _ p _ _ => hnoIF p) (hnoPF _)
                    (.bump _ _ (Counter.value (d3ReuseOwnRankLaunch mode Bool.true reach g K w).initialCount f.trace peBarCounter)
                      (fun _ => rfl)) (.nil _))⟩
              · rw [if_neg hca] at hwait_pc; simp only [Next.cursor] at hwait_pc
                have hge := hsum_ge (2 * k + 2) (by omega) (by omega)
                  (by unfold roundArrSt stCloseArr; rw [if_neg (by omega), show (2 * k + 2) / 2 - 1 = k by omega]; omega)
                exact ⟨_, step.fire hwait_pc (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
                  (.cons (fun _ _ _ hacc => by simp [peWaitEv, Event.accesses, peBarCounter] at hacc)
                    (fun _ p _ _ => hnoIF p) (hnoPF _) (.wait _ _ _ _ _ _ rfl hge) (.nil _))⟩

private def remainingMeasure (mode : FlagZeroMode) (g : D3Geom) (K : Nat) (st : Fin g.W → Nat) : Nat :=
  ((List.finRange g.W).map (fun r => 2 * (K * ownRankStride mode Bool.true g) + 1 - st r)).sum

private theorem exists_min_rank (W : Nat) (hW : 0 < W) (f : Fin W → Nat) :
    ∃ r : Fin W, ∀ q : Fin W, f r ≤ f q := by
  have aux : ∀ l : List (Fin W), l ≠ [] → ∃ r ∈ l, ∀ q ∈ l, f r ≤ f q := by
    intro l hne
    induction l with
    | nil => exact absurd rfl hne
    | cons a tl ih =>
      cases tl with
      | nil => exact ⟨a, List.mem_cons_self .., fun q hq => by simp at hq; subst hq; exact Nat.le_refl _⟩
      | cons b bs =>
        obtain ⟨r, hr, hmin⟩ := ih (by simp)
        by_cases hab : f a ≤ f r
        · exact ⟨a, List.mem_cons_self .., fun q hq => by
            rcases List.mem_cons.mp hq with rfl | htl
            · exact Nat.le_refl _
            · exact Nat.le_trans hab (hmin q htl)⟩
        · exact ⟨r, List.mem_cons_of_mem _ hr, fun q hq => by
            rcases List.mem_cons.mp hq with rfl | htl
            · omega
            · exact hmin q htl⟩
  have hne : List.finRange W ≠ [] := by
    intro h; have := congrArg List.length h; rw [List.length_finRange, List.length_nil] at this; omega
  obtain ⟨r, _, hmin⟩ := aux (List.finRange W) hne
  exact ⟨r, fun q => hmin q (List.mem_finRange q)⟩

private theorem cursorAtStage_inj (mode : FlagZeroMode) (hmode : PositiveMode mode) (g : D3Geom)
    (K : Nat) (r : Fin g.W) {st₁ st₂ : Nat}
    (h1 : st₁ ≤ 2 * (K * ownRankStride mode Bool.true g) + 1)
    (h2 : st₂ ≤ 2 * (K * ownRankStride mode Bool.true g) + 1)
    (heq : cursorAtStage mode g K r st₁ = cursorAtStage mode g K r st₂) : st₁ = st₂ := by
  have hnext_cont : ∀ pc, pc < K * ownRankStride mode Bool.true g →
      ∃ hd tl, (rankProgramOwnRank mode Bool.true g K r).next pc (DistState.single default) =
        .emitGroup hd tl (fun _ => pc + 1) := by
    intro pc hpc
    unfold rankProgramOwnRank; dsimp only; rw [if_pos hpc]
    split_ifs with h0
    · rcases hmode with rfl | rfl
      · exact ⟨_, _, rfl⟩
      · simp [zeroSteps] at h0
    all_goals exact ⟨_, _, rfl⟩
  cases hcur : cursorAtStage mode g K r st₁ with
  | none =>
    rw [hcur] at heq
    have hnone : ∀ st, st ≤ 2 * (K * ownRankStride mode Bool.true g) + 1 →
        cursorAtStage mode g K r st = none → st = 2 * (K * ownRankStride mode Bool.true g) + 1 := by
      intro st hle hst
      unfold cursorAtStage at hst
      by_cases hlt : st < 2 * (K * ownRankStride mode Bool.true g)
      · rw [if_pos hlt] at hst
        by_cases hev : st % 2 = 0
        · rw [if_pos hev] at hst; cases hst
        · rw [if_neg hev] at hst
          obtain ⟨hd, tl, hnx⟩ := hnext_cont (st / 2) (by omega)
          rw [hnx] at hst; cases hst
      · rw [if_neg hlt] at hst
        by_cases heq0 : st = 2 * (K * ownRankStride mode Bool.true g)
        · rw [if_pos heq0] at hst; cases hst
        · omega
    exact (hnone st₁ h1 hcur).trans (hnone st₂ h2 heq.symm).symm
  | some cur =>
    rw [hcur] at heq
    cases cur with
    | ready pc =>
      obtain ⟨_, hev1, hdiv1⟩ := cursorAtStage_even mode g K r hcur
      obtain ⟨_, hev2, hdiv2⟩ := cursorAtStage_even mode g K r heq.symm
      omega
    | waiting hd tl kCont =>
      obtain ⟨hlt1, hodd1, hnx1⟩ := cursorAtStage_odd mode g K r hcur
      obtain ⟨hlt2, hodd2, hnx2⟩ := cursorAtStage_odd mode g K r heq.symm
      obtain ⟨_, _, hc1⟩ := hnext_cont (st₁ / 2) (by omega)
      obtain ⟨_, _, hc2⟩ := hnext_cont (st₂ / 2) (by omega)
      rw [hc1] at hnx1; rw [hc2] at hnx2
      have hfn1 : kCont [] = st₁ / 2 + 1 := by cases hnx1; rfl
      have hfn2 : kCont [] = st₂ / 2 + 1 := by cases hnx2; rfl
      omega

private theorem positive_canCompleteFromEveryPrefix {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) :
    CanCompleteFromEveryPrefix (d3ReuseOwnRankLaunch mode Bool.true reach g K w) σ := by
  intro sched f run
  obtain ⟨inv⟩ := ownRankInv_of_run hmode hInit run
  have hgo : ∀ n, ∀ (f' : Config Nat) (inv' : OwnRankInv mode reach g K w σ f'),
      remainingMeasure mode g K inv'.stage ≤ n →
      ∃ rest fin, Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f' rest fin ∧ Complete fin := by
    intro n
    induction n with
    | zero =>
      intro f' inv' hle
      refine ⟨[], f', .nil _, fun a => ?_, fun _ ho => by rw [inv'.pending_empty] at ho; cases ho⟩
      by_cases ha : a ∈ peRoster g.W
      · obtain ⟨r, rfl⟩ := mem_peRoster_iff.mp ha
        have hzero_r : 2 * (K * ownRankStride mode Bool.true g) + 1 - inv'.stage r = 0 := by
          have hmem : (2 * (K * ownRankStride mode Bool.true g) + 1 - inv'.stage r) ∈
              (List.finRange g.W).map (fun q => 2 * (K * ownRankStride mode Bool.true g) + 1 - inv'.stage q) :=
            List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩
          have hle_sum : ∀ (x : Nat) (l : List Nat), x ∈ l → x ≤ l.sum := by
            intro x l hx; induction l with
            | nil => cases hx
            | cons y ys ih =>
              rcases List.mem_cons.mp hx with rfl | hys
              · simp
              · have := ih hys; simp; omega
          have := hle_sum _ _ hmem
          unfold remainingMeasure at hle; omega
        have hdone : inv'.stage r = 2 * (K * ownRankStride mode Bool.true g) + 1 := by
          have := inv'.stage_le r; omega
        rw [inv'.pc_rank r, hdone]; unfold cursorAtStage; rw [if_neg (by omega), if_neg (by omega)]
      · exact inv'.pc_other a ha
    | succ n ih =>
      intro f' inv' hle
      obtain ⟨r, hmin⟩ := exists_min_rank g.W g.W_pos inv'.stage
      by_cases hlt : inv'.stage r < 2 * (K * ownRankStride mode Bool.true g) + 1
      · obtain ⟨next, hstep⟩ := min_incomplete_can_step hmode hInit inv' r hlt hmin
        obtain ⟨inv''⟩ := ownRankInv_step hmode hInit inv' hstep
        have hst_eq : ∀ q, inv''.stage q = Function.update inv'.stage r (inv'.stage r + 1) q := by
          intro q
          apply cursorAtStage_inj mode hmode g K q (inv''.stage_le q)
            (by by_cases hqr : q = r
                · subst hqr; simp; omega
                · rw [Function.update_of_ne hqr]; exact inv'.stage_le q)
          rw [← inv''.pc_rank q]
          cases hstep with
          | @segment _ pc _ _ atPC' =>
            dsimp only
            by_cases hqr : q = r
            · subst hqr
              simp only [Function.update_self, d3ReuseOwnRankLaunch_program_rank]
              have h1 := atPC'; rw [inv'.pc_rank q] at h1
              obtain ⟨_, hev, hdiv⟩ := cursorAtStage_even mode g K q h1
              unfold cursorAtStage
              by_cases hlt1 : inv'.stage q < 2 * (K * ownRankStride mode Bool.true g)
              · rw [if_pos (by omega), if_neg (by omega), show (inv'.stage q + 1) / 2 = pc by omega]; rfl
              · rw [if_neg (by omega), if_neg (by omega)]
                unfold rankProgramOwnRank; dsimp only; rw [if_neg (by omega)]; rfl
            · rw [Function.update_of_ne (mt ctaAgent_inj hqr), Function.update_of_ne hqr]; exact inv'.pc_rank q
          | @fire _ hd tl kCont _ vals atPC' =>
            dsimp only
            by_cases hqr : q = r
            · subst hqr
              simp only [Function.update_self]
              have h1 := atPC'; rw [inv'.pc_rank q] at h1
              obtain ⟨hlt1, hodd1, hnx⟩ := cursorAtStage_odd mode g K q h1
              have hkv : kCont vals = inv'.stage q / 2 + 1 := by
                unfold rankProgramOwnRank at hnx; dsimp only at hnx; rw [if_pos (by omega)] at hnx
                simp only [↓reduceIte] at hnx
                split_ifs at hnx with h0
                · rcases hmode with rfl | rfl
                  · cases hnx; rfl
                  · simp [zeroSteps] at h0
                all_goals (cases hnx; rfl)
              rw [hkv]; unfold cursorAtStage
              by_cases hlt2 : inv'.stage q + 1 < 2 * (K * ownRankStride mode Bool.true g)
              · rw [if_pos hlt2, if_pos (by omega)]
                exact congrArg (fun x => some (Cursor.ready x)) (by omega)
              · rw [if_neg hlt2, if_pos (by omega)]
                exact congrArg (fun x => some (Cursor.ready x)) (by omega)
            · rw [Function.update_of_ne (mt ctaAgent_inj hqr), Function.update_of_ne hqr]; exact inv'.pc_rank q
        have hmeas_lt : remainingMeasure mode g K inv''.stage < remainingMeasure mode g K inv'.stage := by
          unfold remainingMeasure
          have hfn : (fun q => 2 * (K * ownRankStride mode Bool.true g) + 1 - inv''.stage q) =
              Function.update (fun q => 2 * (K * ownRankStride mode Bool.true g) + 1 - inv'.stage q) r
                (2 * (K * ownRankStride mode Bool.true g) + 1 - (inv'.stage r + 1)) := by
            funext q; rw [hst_eq q]
            by_cases hqr : q = r
            · subst hqr; simp
            · simp [hqr]
          rw [hfn]
          have hupd := sum_finRange_update
            (fun q => 2 * (K * ownRankStride mode Bool.true g) + 1 - inv'.stage q) r
            (2 * (K * ownRankStride mode Bool.true g) + 1 - (inv'.stage r + 1))
          omega
        obtain ⟨rest, fin, hrun', hcomp'⟩ := ih next inv'' (by omega)
        exact ⟨.agent (ctaAgent r) :: rest, fin, .cons hstep hrun', hcomp'⟩
      · refine ⟨[], f', .nil _, fun a => ?_, fun _ ho => by rw [inv'.pending_empty] at ho; cases ho⟩
        by_cases ha : a ∈ peRoster g.W
        · obtain ⟨q, rfl⟩ := mem_peRoster_iff.mp ha
          have hdone : inv'.stage q = 2 * (K * ownRankStride mode Bool.true g) + 1 := by
            have := inv'.stage_le q; have := hmin q; omega
          rw [inv'.pc_rank q, hdone]; unfold cursorAtStage; rw [if_neg (by omega), if_neg (by omega)]
        · exact inv'.pc_other a ha
  exact hgo (remainingMeasure mode g K inv.stage) f inv (Nat.le_refl _)

private theorem positive_completes {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) :
    Completes (d3ReuseOwnRankLaunch mode Bool.true reach g K w) σ := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    positive_canCompleteFromEveryPrefix hmode reach g K w σ hInit [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, positive_drf hmode reach g K w σ hInit sched final hrun⟩

private theorem positive_flags_zero_at_k11_entry {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) sched f)
    (s : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
    (hat : f.pc (ctaAgent s) = some (.waiting (sendCasHead g s t) (sendCasTail g s t)
      (fun _ => k * ownRankStride mode Bool.true g + (zeroSteps mode g + 2 + t.val) + 1))) :
    (f.mem.cell (g.flagCell (g.peerOf s t) (g.localRankOf s))).readAs .nat = some 0 := by
  obtain ⟨inv⟩ := ownRankInv_of_run hmode hInit run
  have hpc' := hat; rw [inv.pc_rank s] at hpc'
  obtain ⟨hstlt, hodd, hnext⟩ := cursorAtStage_odd mode g K s hpc'
  have hpc_lt : inv.stage s / 2 < K * ownRankStride mode Bool.true g := by omega
  have hpc_eq : inv.stage s / 2 = k * ownRankStride mode Bool.true g + (zeroSteps mode g + 2 + t.val) := by
    unfold rankProgramOwnRank at hnext; dsimp only at hnext; rw [if_pos hpc_lt] at hnext
    have hfn : ∀ (a b : Emission) (tl₁ tl₂ : List Emission) (f₁ f₂ : List (Option MemCell) → Nat),
        Next.emitGroup a tl₁ f₁ = Next.emitGroup b tl₂ f₂ → f₁ [] = f₂ [] := by
      intro _ _ _ _ _ _ h; cases h; rfl
    split_ifs at hnext with h0
    · rcases hmode with rfl | rfl
      · have hfeq := hfn _ _ _ _ _ _ hnext; omega
      · simp [zeroSteps] at h0
    all_goals (have hfeq := hfn _ _ _ _ _ _ hnext; omega)
  have hst_eq : inv.stage s =
      k * ownRankHalfStride mode Bool.true g + 2 * (zeroSteps mode g + 2 + t.val) + 1 := by
    have hmul : 2 * (k * ownRankStride mode Bool.true g) = k * ownRankHalfStride mode Bool.true g := by
      unfold ownRankHalfStride; rw [Nat.mul_left_comm]
    omega
  exact flag_zero_at_send hmode hInit inv s k hk t hst_eq

private theorem stage_done_of_complete {mode : FlagZeroMode} (hmode : PositiveMode mode)
    {reach : ShmemReach} {g : D3Geom} {K : Nat} {w : CellWrites} {σ : DistState} {f : Config Nat}
    (inv : OwnRankInv mode reach g K w σ f) (hcomp : Complete f) (q : Fin g.W) :
    inv.stage q = 2 * (K * ownRankStride mode Bool.true g) + 1 := by
  have hpc := hcomp.1 (ctaAgent q)
  rw [inv.pc_rank q] at hpc
  apply cursorAtStage_inj mode hmode g K q (inv.stage_le q) (Nat.le_refl _)
  rw [hpc]; unfold cursorAtStage; rw [if_neg (by omega), if_neg (by omega)]

/-- Complete postcondition of `K` consecutive D3 launches at `reach = .ownRank` (and any `reach`):
1. If `0 < K`, ALL K11 flag words across ALL ranks and ALL local peers equal `0` (`FlagsZero`).
2. For EVERY launch `k < K`, EVERY rank `r`, and EVERY same-node local peer `t`, `g.obsCell r t k`
   holds the exact launch-`k` payload of `g.peerOf r t`.
3. Every exterior cell outside `g.flagCell`, `payloadCell`, and `g.obsCell _ _ k` (`k < K`) is
   preserved byte-for-byte from `σ`. -/
def D3OwnRankPost (g : D3Geom) (K : Nat) (σ : DistState) (f : Config Nat) : Prop :=
  (0 < K → FlagsZero g f.mem) ∧
  (∀ (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K →
    f.mem.cell (g.obsCell r t k) = .of .nat (g.payloadVal (g.peerOf r t) k)) ∧
  (∀ q : Addr,
    (∀ (r : Fin g.W) (lp : Fin g.localWorldSize), q ≠ g.flagCell r lp) →
    (∀ r : Fin g.W, q ≠ payloadCell r) →
    (∀ (r : Fin g.W) (t : Fin g.localWorldSize) (k : Nat), k < K → q ≠ g.obsCell r t k) →
    f.mem.cell q = σ.cell q)

private theorem positive_post {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) sched f)
    (hcomp : Complete f) :
    D3OwnRankPost g K σ f := by
  obtain ⟨inv⟩ := ownRankInv_of_run hmode hInit run
  have hH := ownRankHalfStride_eq mode g
  have hmulK := two_mul_K_stride mode g K
  have hall_done := stage_done_of_complete hmode inv hcomp
  refine ⟨?_, ?_, inv.exterior_mem⟩
  · intro hKpos d lp
    rw [inv.flag_mem d lp]; unfold expectedFlagCellOR
    have hfw : flagWrittenOnce mode g inv.stage d lp := by
      rcases hmode with rfl | rfl
      · unfold flagWrittenOnce stZeroFlag
        rw [hall_done d]
        have h1 : 1 * ownRankHalfStride .sysAtomicZero Bool.true g ≤
            K * ownRankHalfStride .sysAtomicZero Bool.true g := Nat.mul_le_mul_right _ hKpos
        have := lp.isLt
        have : zeroSteps .sysAtomicZero g = g.localWorldSize := rfl; omega
      · unfold flagWrittenOnce stSendFired
        rw [hall_done (g.peerOf d lp)]
        have h1 : 1 * ownRankHalfStride .noZero Bool.true g ≤
            K * ownRankHalfStride .noZero Bool.true g := Nat.mul_le_mul_right _ hKpos
        have := (g.localRankOf d).isLt; omega
    rw [if_neg (by rintro (rfl | hnot); exact absurd hKpos (by omega); exact hnot hfw)]
    rw [if_neg]
    · rfl
    · rintro ⟨k', hk', _, hlt⟩
      rw [hall_done d] at hlt
      have h1 : (k' + 1) * ownRankHalfStride mode Bool.true g ≤
          K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk'
      rw [Nat.add_mul, Nat.one_mul] at h1
      unfold stRecvFired at hlt; have := lp.isLt; omega
  · intro r t k hk
    apply inv.obs_mem r t k hk
    rw [hall_done r]
    have h1 : (k + 1) * ownRankHalfStride mode Bool.true g ≤
        K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk
    rw [Nat.add_mul, Nat.one_mul] at h1
    unfold stPostRead; omega

private theorem positive_implementsAll {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) :
    ImplementsAll (d3ReuseOwnRankLaunch mode Bool.true reach g K w) σ (D3OwnRankPost g K σ) :=
  ⟨positive_safe hmode reach g K w σ hInit,
   fun _ _ run hcomp => positive_post hmode reach g K w σ hInit run hcomp⟩

private theorem positive_k11_hb_every_launch {mode : FlagZeroMode} (hmode : PositiveMode mode)
    (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : InitOk mode g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (d3ReuseOwnRankLaunch mode Bool.true reach g K w)
      ((d3ReuseOwnRankLaunch mode Bool.true reach g K w).initial σ) sched f)
    (hcomp : Complete f) (k : Nat) (hk : k < K) (r₁ r₂ : Fin g.W)
    (hsame : g.nodeOf r₁ = g.nodeOf r₂) (p : Addr) :
    ∃ iPre iSend iRecv iPost,
      iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
      f.history[iPre]? = some (OwnRankTag.preWrite r₁ k hk).toOcc ∧
      f.history[iSend]? = some (OwnRankTag.sendBump r₁ k hk (g.localRankOf r₂)).toOcc ∧
      f.history[iRecv]? = some (OwnRankTag.recvWait r₂ k hk (g.localRankOf r₁)).toOcc ∧
      f.history[iPost]? = some (OwnRankTag.postRead r₂ k hk).toOcc ∧
      HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p iPre iSend ∧
      HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p iSend iRecv ∧
      HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p iRecv iPost ∧
      HB (d3ReuseOwnRankLaunch mode Bool.true reach g K w) f.history p iPre iPost := by
  obtain ⟨inv⟩ := ownRankInv_of_run hmode hInit run
  have hH := ownRankHalfStride_eq mode g
  have hmulK := two_mul_K_stride mode g K
  have hall_done := stage_done_of_complete hmode inv hcomp
  have hk_bound : (k + 1) * ownRankHalfStride mode Bool.true g ≤
      K * ownRankHalfStride mode Bool.true g := Nat.mul_le_mul_right _ hk
  rw [Nat.add_mul, Nat.one_mul] at hk_bound
  have hpeer : g.peerOf r₂ (g.localRankOf r₁) = r₁ := g.peerOf_localRankOf_of_sameNode hsame.symm
  obtain ⟨iPre, hiPre⟩ := inv.has_tag (.preWrite r₁ k hk) trivial
    (by rw [hall_done]; dsimp only [OwnRankTag.stageAfter, stPreWrite]; omega)
  obtain ⟨iSend, hiSend⟩ := inv.has_tag (.sendBump r₁ k hk (g.localRankOf r₂)) trivial
    (by rw [hall_done]; dsimp only [OwnRankTag.stageAfter, stSendFired]; have := (g.localRankOf r₂).isLt; omega)
  obtain ⟨iRecv, hiRecv⟩ := inv.has_tag (.recvWait r₂ k hk (g.localRankOf r₁)) trivial
    (by rw [hall_done]; dsimp only [OwnRankTag.stageAfter, stRecvFired]; have := (g.localRankOf r₁).isLt; omega)
  obtain ⟨iPost, hiPost⟩ := inv.has_tag (.postRead r₂ k hk) trivial
    (by rw [hall_done]; dsimp only [OwnRankTag.stageAfter, stPostRead]; omega)
  have hltPre : iPre < inv.tags.length := by by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiPre; cases hiPre
  have hltSend : iSend < inv.tags.length := by by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiSend; cases hiSend
  have hltRecv : iRecv < inv.tags.length := by by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiRecv; cases hiRecv
  have hltPost : iPost < inv.tags.length := by by_contra hge; rw [List.getElem?_eq_none (by omega)] at hiPost; cases hiPost
  have heqPre : inv.tags[iPre] = .preWrite r₁ k hk := by rw [List.getElem?_eq_getElem hltPre, Option.some.injEq] at hiPre; exact hiPre
  have heqSend : inv.tags[iSend] = .sendBump r₁ k hk (g.localRankOf r₂) := by rw [List.getElem?_eq_getElem hltSend, Option.some.injEq] at hiSend; exact hiSend
  have heqRecv : inv.tags[iRecv] = .recvWait r₂ k hk (g.localRankOf r₁) := by rw [List.getElem?_eq_getElem hltRecv, Option.some.injEq] at hiRecv; exact hiRecv
  have heqPost : inv.tags[iPost] = .postRead r₂ k hk := by rw [List.getElem?_eq_getElem hltPost, Option.some.injEq] at hiPost; exact hiPost
  have hPreSend : iPre < iSend := lt_of_same_rank_stageAfter_lt inv hltPre hltSend
    (by rw [heqPre, heqSend]; rfl)
    (by rw [heqPre, heqSend]; dsimp only [OwnRankTag.stageAfter, stPreWrite, stSendFired]; omega)
  have hSendRecv : iSend < iRecv := inv.k11_send_lt_recv iSend iRecv hltSend hltRecv r₂ k hk
    (g.localRankOf r₁) (by rw [hpeer]; exact heqSend) heqRecv
  have hRecvPost : iRecv < iPost := lt_of_same_rank_stageAfter_lt inv hltRecv hltPost
    (by rw [heqRecv, heqPost]; rfl)
    (by rw [heqRecv, heqPost]; dsimp only [OwnRankTag.stageAfter, stRecvFired, stPostRead]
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

/-! ### Public Headline Theorems for Option 1 (`.sysAtomicZero`, arbitrary dirty `σ`) -/

theorem sysZero_sound (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) :
    SoundLaunch (sysZeroLaunch reach g K w) :=
  positive_sound (Or.inl rfl) reach g K w

theorem sysZero_drf (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    DRF (sysZeroLaunch reach g K w) σ :=
  positive_drf (Or.inl rfl) reach g K w σ (fun h => nomatch h)

theorem sysZero_no_fault (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    {sched : Schedule} {f : Config Nat}
    (run : Run (sysZeroLaunch reach g K w) ((sysZeroLaunch reach g K w).initial σ) sched f) :
    ¬ Fault (sysZeroLaunch reach g K w) f :=
  positive_no_fault (Or.inl rfl) reach g K w σ (fun h => nomatch h) run

theorem sysZero_safe (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) :
    Safe (sysZeroLaunch reach g K w) σ :=
  positive_safe (Or.inl rfl) reach g K w σ (fun h => nomatch h)

theorem sysZero_canCompleteFromEveryPrefix (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (σ : DistState) :
    CanCompleteFromEveryPrefix (sysZeroLaunch reach g K w) σ :=
  positive_canCompleteFromEveryPrefix (Or.inl rfl) reach g K w σ (fun h => nomatch h)

theorem sysZero_completes (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) :
    Completes (sysZeroLaunch reach g K w) σ :=
  positive_completes (Or.inl rfl) reach g K w σ (fun h => nomatch h)

theorem sysZero_flags_zero_at_k11_entry (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (σ : DistState) {sched : Schedule} {f : Config Nat}
    (run : Run (sysZeroLaunch reach g K w) ((sysZeroLaunch reach g K w).initial σ) sched f)
    (s : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
    (hat : f.pc (ctaAgent s) = some (.waiting (sendCasHead g s t) (sendCasTail g s t)
      (fun _ => k * ownRankStride .sysAtomicZero Bool.true g + (g.localWorldSize + 2 + t.val) + 1))) :
    (f.mem.cell (g.flagCell (g.peerOf s t) (g.localRankOf s))).readAs .nat = some 0 :=
  positive_flags_zero_at_k11_entry (Or.inl rfl) reach g K w σ (fun h => nomatch h) run s k hk t hat

theorem sysZero_post (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    {sched : Schedule} {f : Config Nat}
    (run : Run (sysZeroLaunch reach g K w) ((sysZeroLaunch reach g K w).initial σ) sched f)
    (hcomp : Complete f) :
    D3OwnRankPost g K σ f :=
  positive_post (Or.inl rfl) reach g K w σ (fun h => nomatch h) run hcomp

theorem sysZero_implementsAll (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) :
    ImplementsAll (sysZeroLaunch reach g K w) σ (D3OwnRankPost g K σ) :=
  positive_implementsAll (Or.inl rfl) reach g K w σ (fun h => nomatch h)

theorem sysZero_k11_hb_every_launch (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) {sched : Schedule} {f : Config Nat}
    (run : Run (sysZeroLaunch reach g K w) ((sysZeroLaunch reach g K w).initial σ) sched f)
    (hcomp : Complete f) (k : Nat) (hk : k < K) (r₁ r₂ : Fin g.W)
    (hsame : g.nodeOf r₁ = g.nodeOf r₂) (p : Addr) :
    ∃ iPre iSend iRecv iPost,
      iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
      f.history[iPre]? = some (OwnRankTag.preWrite r₁ k hk).toOcc ∧
      f.history[iSend]? = some (OwnRankTag.sendBump r₁ k hk (g.localRankOf r₂)).toOcc ∧
      f.history[iRecv]? = some (OwnRankTag.recvWait r₂ k hk (g.localRankOf r₁)).toOcc ∧
      f.history[iPost]? = some (OwnRankTag.postRead r₂ k hk).toOcc ∧
      HB (sysZeroLaunch reach g K w) f.history p iPre iSend ∧
      HB (sysZeroLaunch reach g K w) f.history p iSend iRecv ∧
      HB (sysZeroLaunch reach g K w) f.history p iRecv iPost ∧
      HB (sysZeroLaunch reach g K w) f.history p iPre iPost :=
  positive_k11_hb_every_launch (Or.inl rfl) reach g K w σ (fun h => nomatch h) run hcomp k hk r₁ r₂ hsame p

theorem sysZero_inductive_reuse (reach : ShmemReach) (g : D3Geom) (K M : Nat) (hK : 0 < K)
    (w : CellWrites) (σ : DistState) {sched : Schedule} {f : Config Nat}
    (run : Run (sysZeroLaunch reach g K w) ((sysZeroLaunch reach g K w).initial σ) sched f)
    (hcomp : Complete f) :
    FlagsZero g f.mem ∧
    ImplementsAll (sysZeroLaunch reach g M w) f.mem (D3OwnRankPost g M f.mem) ∧
    CanCompleteFromEveryPrefix (sysZeroLaunch reach g M w) f.mem ∧
    Completes (sysZeroLaunch reach g M w) f.mem :=
  ⟨(sysZero_post reach g K w σ run hcomp).1 hK,
   sysZero_implementsAll reach g M w f.mem,
   sysZero_canCompleteFromEveryPrefix reach g M w f.mem,
   sysZero_completes reach g M w f.mem⟩

/-! ### Public Headline Theorems for Option 2 (`.noZero`, from `FlagsZero g σ`) -/

theorem noZero_sound (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) :
    SoundLaunch (noZeroLaunch reach g K w) :=
  positive_sound (Or.inr rfl) reach g K w

theorem noZero_drf (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : FlagsZero g σ) :
    DRF (noZeroLaunch reach g K w) σ :=
  positive_drf (Or.inr rfl) reach g K w σ (fun _ => hInit)

theorem noZero_no_fault (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : FlagsZero g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (noZeroLaunch reach g K w) ((noZeroLaunch reach g K w).initial σ) sched f) :
    ¬ Fault (noZeroLaunch reach g K w) f :=
  positive_no_fault (Or.inr rfl) reach g K w σ (fun _ => hInit) run

theorem noZero_safe (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : FlagsZero g σ) :
    Safe (noZeroLaunch reach g K w) σ :=
  positive_safe (Or.inr rfl) reach g K w σ (fun _ => hInit)

theorem noZero_canCompleteFromEveryPrefix (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (σ : DistState) (hInit : FlagsZero g σ) :
    CanCompleteFromEveryPrefix (noZeroLaunch reach g K w) σ :=
  positive_canCompleteFromEveryPrefix (Or.inr rfl) reach g K w σ (fun _ => hInit)

theorem noZero_completes (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) (hInit : FlagsZero g σ) :
    Completes (noZeroLaunch reach g K w) σ :=
  positive_completes (Or.inr rfl) reach g K w σ (fun _ => hInit)

theorem noZero_flags_zero_at_k11_entry (reach : ShmemReach) (g : D3Geom) (K : Nat)
    (w : CellWrites) (σ : DistState) (hInit : FlagsZero g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (noZeroLaunch reach g K w) ((noZeroLaunch reach g K w).initial σ) sched f)
    (s : Fin g.W) (k : Nat) (hk : k < K) (t : Fin g.localWorldSize)
    (hat : f.pc (ctaAgent s) = some (.waiting (sendCasHead g s t) (sendCasTail g s t)
      (fun _ => k * ownRankStride .noZero Bool.true g + (2 + t.val) + 1))) :
    (f.mem.cell (g.flagCell (g.peerOf s t) (g.localRankOf s))).readAs .nat = some 0 :=
  positive_flags_zero_at_k11_entry (Or.inr rfl) reach g K w σ (fun _ => hInit) run s k hk t hat

theorem noZero_post (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState)
    (hInit : FlagsZero g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (noZeroLaunch reach g K w) ((noZeroLaunch reach g K w).initial σ) sched f)
    (hcomp : Complete f) :
    D3OwnRankPost g K σ f :=
  positive_post (Or.inr rfl) reach g K w σ (fun _ => hInit) run hcomp

theorem noZero_implementsAll (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) (hInit : FlagsZero g σ) :
    ImplementsAll (noZeroLaunch reach g K w) σ (D3OwnRankPost g K σ) :=
  positive_implementsAll (Or.inr rfl) reach g K w σ (fun _ => hInit)

theorem noZero_k11_hb_every_launch (reach : ShmemReach) (g : D3Geom) (K : Nat) (w : CellWrites)
    (σ : DistState) (hInit : FlagsZero g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (noZeroLaunch reach g K w) ((noZeroLaunch reach g K w).initial σ) sched f)
    (hcomp : Complete f) (k : Nat) (hk : k < K) (r₁ r₂ : Fin g.W)
    (hsame : g.nodeOf r₁ = g.nodeOf r₂) (p : Addr) :
    ∃ iPre iSend iRecv iPost,
      iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
      f.history[iPre]? = some (OwnRankTag.preWrite r₁ k hk).toOcc ∧
      f.history[iSend]? = some (OwnRankTag.sendBump r₁ k hk (g.localRankOf r₂)).toOcc ∧
      f.history[iRecv]? = some (OwnRankTag.recvWait r₂ k hk (g.localRankOf r₁)).toOcc ∧
      f.history[iPost]? = some (OwnRankTag.postRead r₂ k hk).toOcc ∧
      HB (noZeroLaunch reach g K w) f.history p iPre iSend ∧
      HB (noZeroLaunch reach g K w) f.history p iSend iRecv ∧
      HB (noZeroLaunch reach g K w) f.history p iRecv iPost ∧
      HB (noZeroLaunch reach g K w) f.history p iPre iPost :=
  positive_k11_hb_every_launch (Or.inr rfl) reach g K w σ (fun _ => hInit) run hcomp k hk r₁ r₂ hsame p

theorem noZero_inductive_reuse (reach : ShmemReach) (g : D3Geom) (K M : Nat) (hK : 0 < K)
    (w : CellWrites) (σ : DistState) (hInit : FlagsZero g σ) {sched : Schedule} {f : Config Nat}
    (run : Run (noZeroLaunch reach g K w) ((noZeroLaunch reach g K w).initial σ) sched f)
    (hcomp : Complete f) :
    FlagsZero g f.mem ∧
    ImplementsAll (noZeroLaunch reach g M w) f.mem (D3OwnRankPost g M f.mem) ∧
    CanCompleteFromEveryPrefix (noZeroLaunch reach g M w) f.mem ∧
    Completes (noZeroLaunch reach g M w) f.mem := by
  have hfz : FlagsZero g f.mem := (noZero_post reach g K w σ hInit run hcomp).1 hK
  exact ⟨hfz,
   noZero_implementsAll reach g M w f.mem hfz,
   noZero_canCompleteFromEveryPrefix reach g M w f.mem hfz,
   noZero_completes reach g M w f.mem hfz⟩

/-! ## Section 7: Three Must-Fail Negative Controls at `reach = .ownRank`

All three negative controls run on the exact same `d3ReuseOwnRankLaunch` strictly at
`reach = .ownRank`:
1. `plainZero_ownRank_race_and_not_drf`: L139 `.plain` zeroing on `flagCell d lp` races with
   same-node peer `s ≠ d`'s L272 `.atomic .sys` `sendCas`, because at `reach = .ownRank`,
   L142's `.shmem` `RoundEdge` cannot cross-order `d`'s cell to `s ≠ d`.
2. `noZero_dirty_init_deadlocks`: `.noZero` without `FlagsZero g σ` deadlocks on launch 0
   (while `sysZeroLaunch` succeeds on that exact same dirty initial state).
3. `noCloseBar_ownRank_payload_race`: dropping L310 (`withCloseBar = false`) causes a signed
   `DataRace` on reused `payloadCell` between launch 0's `postRead` and launch 1's `preWrite`,
   proving L310's `.ownRank` `RoundEdge` is load-bearing. -/

private theorem run_append {l : Launch Nat} {c₁ c₂ c₃ : Config Nat} {s₁ s₂ : Schedule}
    (r₁ : Run l c₁ s₁ c₂) (r₂ : Run l c₂ s₂ c₃) : Run l c₁ (s₁ ++ s₂) c₃ := by
  induction r₁ with
  | nil => exact r₂
  | cons first _ ih => exact .cons first (ih r₂)

private theorem run_step {l : Launch Nat} {c₁ c₂ : Config Nat} {ch : Choice}
    (h : step l c₁ ch c₂) : Run l c₁ [ch] c₂ :=
  .cons h (.nil _)

private theorem not_drf_safe_impl_of_race {l : Launch Nat} {σ : DistState}
    {sched : Schedule} {f : Config Nat}
    (hrun : Run l (l.initial σ) sched f) (hrace : DataRace l f.history) :
    ¬ DRF l σ ∧ ¬ Safe l σ ∧ ∀ Post, ¬ ImplementsAll l σ Post :=
  ⟨fun hdrf => hdrf sched f hrun hrace,
   fun hsafe => hsafe.2.1 sched f hrun hrace,
   fun _ himpl => himpl.1.2.1 sched f hrun hrace⟩

private theorem not_inFlight_of_no_init {h : History}
    (hno : ∀ o ∈ h, ∀ a t, o.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨tr, hpos, _⟩
  unfold Transfer.pending at hpos
  have hz : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    rw [List.countP_eq_zero]; intro ae hae
    obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro heq
    have : o.event? = some (ae.1, .initiate tr) := by rw [heo, ← heq]
    exact hno o ho ae.1 tr this
  omega

private theorem initial_pc_rank (mode : FlagZeroMode) (withCloseBar : Bool) (reach : ShmemReach)
    (g : D3Geom) (K : Nat) (w : CellWrites) (σ : DistState) (r : Fin g.W) :
    ((d3ReuseOwnRankLaunch mode withCloseBar reach g K w).initial σ).pc (ctaAgent r) =
      some (.ready 0) := by
  simp [Launch.initial, d3ReuseOwnRankLaunch_start_rank]

private theorem directHB_lt_idx {l : Launch Nat} {h : History} {p : Addr} {u v : Nat}
    (e : DirectHB l h p u v) : u < v := e.choose_spec.choose_spec.2.2.1

private theorem hb_succ_is_direct {l : Launch Nat} {h : History} {p : Addr} {i : Nat}
    (hb : HB l h p i (i + 1)) : DirectHB l h p i (i + 1) := by
  cases hb with
  | single e => exact e
  | tail h1 e =>
    have hlt1 := HB.lt h1
    have hlt2 := directHB_lt_idx e
    omega

private def payloadWriteSet {W : Nat} (r : Fin W) : Set Addr :=
  { q | q.space = .global r.val ∧ q.region = "payload" ∧ decide (q.offset = 0) = Bool.true }

private def plainFlagsWriteSet (g : D3Geom) (r : Fin g.W) : Set Addr :=
  { q | q.space = .global r.val ∧ q.region = "signal_pad" ∧
    decide (g.flagBase ≤ q.offset ∧ q.offset < g.flagBase + g.localWorldSize) = Bool.true }

private def peerPayloadReadSet (g : D3Geom) (r : Fin g.W) : Set Addr :=
  { q | ∃ t : Fin g.localWorldSize, q = payloadCell (g.peerOf r t) }

private def obsWriteSet (g : D3Geom) (r : Fin g.W) (k : Nat) : Set Addr :=
  { q | q.space = .global r.val ∧ q.region = "obs" ∧
    decide (k * g.localWorldSize ≤ q.offset ∧ q.offset < (k + 1) * g.localWorldSize) = Bool.true }

/-! ### Negative Control 1: `.plainZero` at `reach = .ownRank` has a signed `DataRace` -/

private structure PlainZeroPhaseInv (g : D3Geom) (K : Nat) (w : CellWrites)
    (rs : List (Fin g.W)) (c : Config Nat) : Prop where
  pc_done : ∀ r ∈ rs, c.pc (ctaAgent r) = some (.ready 2)
  pc_todo : ∀ r, r ∉ rs → c.pc (ctaAgent r) = some (.ready 0)
  pending_nil : c.pending = []
  hist_shape : ∀ o ∈ c.history,
    (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
    (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
    (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩)
  bar_count : Counter.value
    (d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w).initialCount
    c.trace peBarCounter = rs.length
  flags_zero : ∀ r ∈ rs, ∀ lp : Fin g.localWorldSize,
    c.mem.cell (g.flagCell r lp) = .of .nat 0
  has_plain_zero : ∀ r ∈ rs, ∃ i : Nat,
    c.history[i]? = some (Occurrence.segment (ctaAgent r) ∅ (plainFlagsWriteSet g r))

private theorem plainZero_step_one_rank {g : D3Geom} {K : Nat} (hK : 1 ≤ K) {w : CellWrites}
    {rs : List (Fin g.W)} {r : Fin g.W} (hnot : r ∉ rs) {c : Config Nat}
    (inv : PlainZeroPhaseInv g K w rs c) :
    ∃ sched c',
      Run (d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w) c sched c' ∧
      PlainZeroPhaseInv g K w (r :: rs) c' := by
  set l := d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w
  have hS : ownRankStride .plainZero Bool.true g = 2 * g.localWorldSize + 5 := by
    unfold ownRankStride zeroSteps; simp only [↓reduceIte]; omega
  have hlt0 : 0 < K * ownRankStride .plainZero Bool.true g := by nlinarith
  have hlt1 : 1 < K * ownRankStride .plainZero Bool.true g := by nlinarith
  have hnoIF : ∀ h : History,
      (∀ o ∈ h, (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
        (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
        (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩)) →
      ∀ p, ¬ InFlight (h.filterMap Occurrence.event?) p := by
    intro h hh p
    apply not_inFlight_of_no_init
    intro o ho a t hev
    rcases hh o ho with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Occurrence.event?, peArriveEv] at hev
  -- Step 1: segment PC 0 (writePayloadSeg g r 0)
  have hprog_r : l.program (ctaAgent r) = rankProgramOwnRank .plainZero Bool.true g K r :=
    d3ReuseOwnRankLaunch_program_rank .plainZero Bool.true .ownRank g K w r
  have hseg0 : (l.program (ctaAgent r)).segment 0 = writePayloadSeg g r 0 := by
    rw [hprog_r]; unfold rankProgramOwnRank; simp [hlt0]
  have hnext0 : ∀ mem, ((l.program (ctaAgent r)).next 0 mem).cursor =
      some (.waiting ⟨ctaAgent r, .fence .plain, .noValue⟩ [] (fun _ => 1)) := fun mem => by
    rw [hprog_r]; unfold rankProgramOwnRank; simp [hlt0, zeroSteps, Next.cursor]
  set mem1 := plainWriteState r "payload" (fun off => decide (off = 0))
    (fun _ _ => .of .nat (g.payloadVal r 0)) c.mem
  have hrun0 : (writePayloadSeg g r 0).run c.mem = some mem1 := rfl
  have hmem0_flags : ∀ (q : Fin g.W) (lp : Fin g.localWorldSize),
      mem1.cell (g.flagCell q lp) = c.mem.cell (g.flagCell q lp) := by
    intro q lp; simp only [mem1, plainWriteState_cell r plainRegion_payload]
    rw [if_neg (by simp [D3Geom.flagCell])]
  have hs1 : step l c (.agent (ctaAgent r))
      { mem := mem1
        history := c.history ++ [.segment (ctaAgent r) ∅ (payloadWriteSet r)]
        pending := c.pending
        pc := Function.update c.pc (ctaAgent r)
          (some (.waiting ⟨ctaAgent r, .fence .plain, .noValue⟩ [] (fun _ => 1))) } := by
    have hst := step.segment (l := l) (s := c) (a := ctaAgent r) (pc := 0) (seg := writePayloadSeg g r 0)
      (mem := mem1) (inv.pc_todo r hnot) hseg0.symm rfl
      (fun p hp => ⟨by
        rcases hp with h | h
        · cases h
        · change p.space = .global r.val ∧ _ at h
          exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩,
        hnoIF c.history inv.hist_shape p⟩)
      hrun0
    simpa only [hnext0, writePayloadSeg, plainWriteSeg, payloadWriteSet] using hst
  set c1 : Config Nat := {
    mem := mem1
    history := c.history ++ [.segment (ctaAgent r) ∅ (payloadWriteSet r)]
    pending := c.pending
    pc := Function.update c.pc (ctaAgent r)
      (some (.waiting ⟨ctaAgent r, .fence .plain, .noValue⟩ [] (fun _ => 1))) }
  have hh1 : ∀ o ∈ c1.history,
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) := by
    intro o ho; rcases List.mem_append.mp ho with h | h
    · exact inv.hist_shape o h
    · simp only [List.mem_singleton] at h; subst h; exact Or.inl ⟨r, _, _, rfl⟩
  -- Step 2: fire PC 0 (.fence .plain)
  have hs2 : step l c1 (.agent (ctaAgent r))
      { mem := c1.mem
        history := c1.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, .fence .plain, .noValue⟩]
        pending := c1.pending
        pc := Function.update c1.pc (ctaAgent r) (some (.ready 1)) } :=
    step.fire (Function.update_self (ctaAgent r) _ c.pc)
      (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
      (.cons (fun _ _ _ hacc => by simp [Event.accesses] at hacc)
        (fun _ p _ _ => hnoIF c1.history hh1 p)
        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_nil] at ho <;> cases ho)
        (.fence _ _) (.nil _))
  set c2 : Config Nat := {
    mem := c1.mem
    history := c1.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, .fence .plain, .noValue⟩]
    pending := c1.pending
    pc := Function.update c1.pc (ctaAgent r) (some (.ready 1)) }
  have hh2 : ∀ o ∈ c2.history,
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) := by
    intro o ho; rcases List.mem_append.mp ho with h | h
    · exact hh1 o h
    · simp only [List.mem_singleton] at h; subst h; exact Or.inr (Or.inl ⟨r, rfl⟩)
  -- Step 3: segment PC 1 (plainZeroFlagsSeg g r)
  have h1mod : 1 % ownRankStride .plainZero Bool.true g = 1 := Nat.mod_eq_of_lt (by omega)
  have hseg1 : (l.program (ctaAgent r)).segment 1 = plainZeroFlagsSeg g r := by
    rw [hprog_r]; unfold rankProgramOwnRank; simp [hlt1, h1mod]
  have hnext1 : ∀ mem, ((l.program (ctaAgent r)).next 1 mem).cursor =
      some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 2)) := fun mem => by
    rw [hprog_r]; unfold rankProgramOwnRank; simp [hlt1, h1mod, zeroSteps, Next.cursor]
  set mem3 := plainWriteState r "signal_pad"
    (fun off => decide (g.flagBase ≤ off ∧ off < g.flagBase + g.localWorldSize))
    (fun _ _ => .of .nat 0) c2.mem
  have hrun1 : (plainZeroFlagsSeg g r).run c2.mem = some mem3 := rfl
  have hs3 : step l c2 (.agent (ctaAgent r))
      { mem := mem3
        history := c2.history ++ [.segment (ctaAgent r) ∅ (plainFlagsWriteSet g r)]
        pending := c2.pending
        pc := Function.update c2.pc (ctaAgent r)
          (some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 2))) } := by
    have hst := step.segment (l := l) (s := c2) (a := ctaAgent r) (pc := 1) (seg := plainZeroFlagsSeg g r)
      (mem := mem3) (Function.update_self (ctaAgent r) _ c1.pc) hseg1.symm rfl
      (fun p hp => ⟨by
        rcases hp with h | h
        · cases h
        · change p.space = .global r.val ∧ _ at h
          exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩,
        hnoIF c2.history hh2 p⟩)
      hrun1
    simpa only [hnext1, plainZeroFlagsSeg, plainWriteSeg, plainFlagsWriteSet] using hst
  set c3 : Config Nat := {
    mem := mem3
    history := c2.history ++ [.segment (ctaAgent r) ∅ (plainFlagsWriteSet g r)]
    pending := c2.pending
    pc := Function.update c2.pc (ctaAgent r)
      (some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => 2))) }
  have hh3 : ∀ o ∈ c3.history,
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) := by
    intro o ho; rcases List.mem_append.mp ho with h | h
    · exact hh2 o h
    · simp only [List.mem_singleton] at h; subst h; exact Or.inl ⟨r, _, _, rfl⟩
  -- Step 4: fire PC 1 (peArriveEv)
  set oldBar := Counter.value l.initialCount c3.trace peBarCounter
  have hs4 : step l c3 (.agent (ctaAgent r))
      { mem := c3.mem
        history := c3.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩]
        pending := c3.pending
        pc := Function.update c3.pc (ctaAgent r) (some (.ready 2)) } :=
    step.fire (Function.update_self (ctaAgent r) _ c2.pc)
      (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
      (.cons (fun _ _ _ hacc => by simp [Event.accesses, Bump.accesses, peBarCounter] at hacc)
        (fun _ p _ _ => hnoIF c3.history hh3 p)
        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_nil] at ho <;> cases ho)
        (.bump _ _ oldBar (fun _ => rfl)) (.nil _))
  set c4 : Config Nat := {
    mem := c3.mem
    history := c3.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩]
    pending := c3.pending
    pc := Function.update c3.pc (ctaAgent r) (some (.ready 2)) }
  refine ⟨[.agent (ctaAgent r), .agent (ctaAgent r), .agent (ctaAgent r), .agent (ctaAgent r)], c4,
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.nil _)))), ?_⟩
  have htr_c4 : c4.trace = (c.trace ++ [(ctaAgent r, .fence .plain)]) ++ [(ctaAgent r, peArriveEv)] := by
    simp [c4, c3, c2, c1, Machine.trace, List.filterMap_append, Occurrence.event?, List.append_assoc]
  refine {
    pc_done := fun q hq => by
      rcases List.mem_cons.mp hq with rfl | hq'
      · simp [c4]
      · have hne : ctaAgent q ≠ ctaAgent r := fun h => hnot (ctaAgent_inj h ▸ hq')
        simp [c4, c3, c2, c1, Function.update_of_ne hne, inv.pc_done q hq']
    pc_todo := fun q hq => by
      have hne : ctaAgent q ≠ ctaAgent r := fun h => hq (List.mem_cons_self .. |> fun hm => ctaAgent_inj h ▸ hm)
      have hq' : q ∉ rs := fun hm => hq (List.mem_cons_of_mem _ hm)
      simp [c4, c3, c2, c1, Function.update_of_ne hne, inv.pc_todo q hq']
    pending_nil := inv.pending_nil
    hist_shape := fun o ho => by
      rcases List.mem_append.mp ho with h | h
      · exact hh3 o h
      · simp only [List.mem_singleton] at h; subst h; exact Or.inr (Or.inr ⟨r, rfl⟩)
    bar_count := by
      rw [htr_c4, counter_value_append_arrive,
        counter_value_append_nonBump (by intro b hb; simp [Event.bump?] at hb)]
      simp [inv.bar_count]
    flags_zero := fun q hq lp => by
      dsimp only [c4, c3, mem3, c2, c1]
      rw [plainWriteState_cell r plainRegion_signal_pad]
      rcases List.mem_cons.mp hq with rfl | hq'
      · rw [if_pos (by simp only [D3Geom.flagCell, decide_eq_true_eq, true_and]; have := lp.isLt; omega)]
      · have hne : q.val ≠ r.val := fun h => hnot (Fin.ext h ▸ hq')
        rw [if_neg (by simp [D3Geom.flagCell, hne]), hmem0_flags q lp]
        exact inv.flags_zero q hq' lp
    has_plain_zero := fun q hq => by
      rcases List.mem_cons.mp hq with rfl | hq'
      · refine ⟨c2.history.length, ?_⟩
        simp [c4, c3]
      · obtain ⟨i, hi⟩ := inv.has_plain_zero q hq'
        have hilt : i < c.history.length := (List.getElem?_eq_some_iff.mp hi).1
        refine ⟨i, ?_⟩
        simp only [c4, c3, c2, c1, List.append_assoc]
        rw [List.getElem?_append_left hilt, hi]
  }

private theorem plainZero_run_prefix {g : D3Geom} {K : Nat} (hK : 1 ≤ K) {w : CellWrites}
    {σ : DistState} (rs : List (Fin g.W)) (hnodup : rs.Nodup) :
    ∃ sched c,
      Run (d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w)
        ((d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w).initial σ) sched c ∧
      PlainZeroPhaseInv g K w rs c := by
  induction rs with
  | nil =>
    refine ⟨[], _, .nil _, {
      pc_done := fun _ h => nomatch h
      pc_todo := fun r _ => initial_pc_rank .plainZero Bool.true .ownRank g K w σ r
      pending_nil := rfl
      hist_shape := fun _ h => nomatch h
      bar_count := by simp [Launch.initial, Machine.trace, Counter.value, d3ReuseOwnRankLaunch, Launch.initialCount, peBarCounter]
      flags_zero := fun _ h => nomatch h
      has_plain_zero := fun _ h => nomatch h
    }⟩
  | cons r tl ih =>
    obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨s1, c1, hr1, hinv1⟩ := ih hnd
    obtain ⟨s2, c2, hr2, hinv2⟩ := plainZero_step_one_rank hK hnot hinv1
    exact ⟨s1 ++ s2, c2, run_append hr1 hr2, hinv2⟩

/-- Negative Control 1 (strictly at `reach = .ownRank`): L139 `.plain` zeroing on `flagCell d lp`
has an explicit signed `DataRace` with same-node peer `s ≠ d`'s L272 `.atomic .sys` `sendCas`,
because at `reach = .ownRank` the L142 `.shmem` PE barrier cannot cross-order `d`'s cell to `s`. -/
theorem plainZero_ownRank_race_and_not_drf (g : D3Geom) (hL : 2 ≤ g.localWorldSize)
    (K : Nat) (hK : 1 ≤ K) (w : CellWrites) (σ : DistState) :
    let l := d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w
    let d : Fin g.W := ⟨0, by have := g.W_pos; omega⟩
    let s : Fin g.W := ⟨1, by unfold D3Geom.W; have := g.nnodes_pos; nlinarith⟩
    let lp : Fin g.localWorldSize := g.localRankOf s
    (∃ sched f i j x y,
      Run l (l.initial σ) sched f ∧
      i < j ∧ f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access (g.flagCell d lp) .store .plain ∧
      y.access (g.flagCell d lp) .load (.atomic .sys .relaxed) ∧
      ¬ Mode.AtomicFor x.owner y.owner .plain (.atomic .sys .relaxed) ∧
      ¬ HB l f.history (g.flagCell d lp) i j ∧
      DataRace l f.history) ∧
    ¬ DRF l σ ∧ ¬ Safe l σ ∧ ∀ Post, ¬ ImplementsAll l σ Post := by
  dsimp only
  set l := d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w
  set d : Fin g.W := ⟨0, by have := g.W_pos; omega⟩
  set s : Fin g.W := ⟨1, by unfold D3Geom.W; have := g.nnodes_pos; nlinarith⟩
  set lp : Fin g.localWorldSize := g.localRankOf s
  set t0 : Fin g.localWorldSize := ⟨0, by omega⟩
  have hpeer_s0 : g.peerOf s t0 = d := by
    apply Fin.ext
    simp only [D3Geom.peerOf, D3Geom.nodeOf, s, t0, d]
    have hdiv : 1 / g.localWorldSize = 0 := Nat.div_eq_of_lt (by omega)
    rw [hdiv]; simp
  have hS : ownRankStride .plainZero Bool.true g = 2 * g.localWorldSize + 5 := by
    unfold ownRankStride zeroSteps; simp only [↓reduceIte]; omega
  have hlt2 : 2 < K * ownRankStride .plainZero Bool.true g := by nlinarith
  have hlt3 : 3 < K * ownRankStride .plainZero Bool.true g := by nlinarith
  have h2mod : 2 % ownRankStride .plainZero Bool.true g = 2 := Nat.mod_eq_of_lt (by omega)
  have h2div : 2 / ownRankStride .plainZero Bool.true g = 0 := Nat.div_eq_of_lt (by omega)
  have h3mod : 3 % ownRankStride .plainZero Bool.true g = 3 := Nat.mod_eq_of_lt (by omega)
  -- Phase 1: run all ranks through PC 0 and PC 1
  obtain ⟨sched1, c, hrun1, hinv⟩ := plainZero_run_prefix (g := g) (w := w) (σ := σ) hK
    (List.finRange g.W) (List.nodup_finRange g.W)
  have hbar_W : Counter.value l.initialCount c.trace peBarCounter = g.W := by
    rw [hinv.bar_count, List.length_finRange]
  have hpc_s : c.pc (ctaAgent s) = some (.ready 2) := hinv.pc_done s (List.mem_finRange s)
  have hprog_s : l.program (ctaAgent s) = rankProgramOwnRank .plainZero Bool.true g K s :=
    d3ReuseOwnRankLaunch_program_rank .plainZero Bool.true .ownRank g K w s
  have hflag0 : c.mem.cell (g.flagCell d lp) = .of .nat 0 :=
    hinv.flags_zero d (List.mem_finRange d) lp
  obtain ⟨i, hi_eq⟩ := hinv.has_plain_zero d (List.mem_finRange d)
  have hi_lt : i < c.history.length := (List.getElem?_eq_some_iff.mp hi_eq).1
  have hnoIF_shape : ∀ h : History,
      (∀ o ∈ h, (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
        (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
        (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) ∨
        (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peWaitEv (1 * g.W), .noValue⟩) ∨
        o = .issued (ctaAgent s) (sendCasHead g s t0)) →
      ∀ p, ¬ InFlight (h.filterMap Occurrence.event?) p := by
    intro h hh p
    apply not_inFlight_of_no_init
    intro o ho a t hev
    rcases hh o ho with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | rfl <;>
      simp [Occurrence.event?, peArriveEv, peWaitEv, sendCasHead] at hev
  -- Step A: s segment PC 2 (idleSeg)
  have hseg2 : (l.program (ctaAgent s)).segment 2 = idleSeg (ctaAgent s) := by
    rw [hprog_s]; unfold rankProgramOwnRank; simp [hlt2, h2mod, zeroSteps]; omega
  have hnext2 : ∀ mem, ((l.program (ctaAgent s)).next 2 mem).cursor =
      some (.waiting ⟨ctaAgent s, peWaitEv (1 * g.W), .noValue⟩ [] (fun _ => 3)) := fun mem => by
    rw [hprog_s]; unfold rankProgramOwnRank; simp [hlt2, h2mod, h2div, zeroSteps, Next.cursor]
  have hsA : step l c (.agent (ctaAgent s))
      { mem := c.mem
        history := c.history ++ [.segment (ctaAgent s) ∅ ∅]
        pending := c.pending
        pc := Function.update c.pc (ctaAgent s)
          (some (.waiting ⟨ctaAgent s, peWaitEv (1 * g.W), .noValue⟩ [] (fun _ => 3))) } := by
    have hst := step.segment (l := l) (s := c) (a := ctaAgent s) (pc := 2) (seg := idleSeg (ctaAgent s))
      (mem := c.mem) hpc_s hseg2.symm rfl
      (fun _ hp => by rcases hp with h | h <;> cases h) rfl
    simpa only [hnext2, idleSeg] using hst
  set cA : Config Nat := {
    mem := c.mem
    history := c.history ++ [.segment (ctaAgent s) ∅ ∅]
    pending := c.pending
    pc := Function.update c.pc (ctaAgent s)
      (some (.waiting ⟨ctaAgent s, peWaitEv (1 * g.W), .noValue⟩ [] (fun _ => 3))) }
  have hhA : ∀ o ∈ cA.history,
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peWaitEv (1 * g.W), .noValue⟩) ∨
      o = .issued (ctaAgent s) (sendCasHead g s t0) := by
    intro o ho; rcases List.mem_append.mp ho with h | h
    · rcases hinv.hist_shape o h with h1 | h1 | h1
      · exact Or.inl h1
      · exact Or.inr (Or.inl h1)
      · exact Or.inr (Or.inr (Or.inl h1))
    · simp only [List.mem_singleton] at h; subst h; exact Or.inl ⟨s, _, _, rfl⟩
  -- Step B: s fire PC 2 (peWaitEv (1 * g.W))
  have hbarA : Counter.value l.initialCount cA.trace peBarCounter = g.W := by
    have : cA.trace = c.trace := by simp [cA, Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [this, hbar_W]
  have hsB : step l cA (.agent (ctaAgent s))
      { mem := cA.mem
        history := cA.history ++ [.issued (ctaAgent s) ⟨ctaAgent s, peWaitEv (1 * g.W), .noValue⟩]
        pending := cA.pending
        pc := Function.update cA.pc (ctaAgent s) (some (.ready 3)) } := by
    refine step.fire (l := l) (Function.update_self (ctaAgent s) _ c.pc)
      (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self s)
      (.cons (fun _ _ _ hacc => by simp [Event.accesses, peBarCounter] at hacc)
        (fun _ p _ _ => hnoIF_shape cA.history hhA p)
        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hinv.pending_nil] at ho <;> cases ho)
        (.wait (ctaAgent s) peBarCounter .ge (1 * g.W) (.shmem .acquire) g.W
          (by simp [Machine.count?, peBarCounter]; exact hbarA)
          (by simp [Cmp.holds])) (.nil _))
  set cB : Config Nat := {
    mem := cA.mem
    history := cA.history ++ [.issued (ctaAgent s) ⟨ctaAgent s, peWaitEv (1 * g.W), .noValue⟩]
    pending := cA.pending
    pc := Function.update cA.pc (ctaAgent s) (some (.ready 3)) }
  have hhB : ∀ o ∈ cB.history,
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peWaitEv (1 * g.W), .noValue⟩) ∨
      o = .issued (ctaAgent s) (sendCasHead g s t0) := by
    intro o ho; rcases List.mem_append.mp ho with h | h
    · exact hhA o h
    · simp only [List.mem_singleton] at h; subst h; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨s, rfl⟩)))
  -- Step C: s segment PC 3 (idleSeg → sendCasHead g s t0)
  have hseg3 : (l.program (ctaAgent s)).segment 3 = idleSeg (ctaAgent s) := by
    rw [hprog_s]; unfold rankProgramOwnRank; simp [hlt3, h3mod, zeroSteps]; omega
  have hnext3 : ∀ mem, ((l.program (ctaAgent s)).next 3 mem).cursor =
      some (.waiting (sendCasHead g s t0) (sendCasTail g s t0) (fun _ => 4)) := fun mem => by
    rw [hprog_s]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hlt3]
    simp only [zeroSteps, h3mod]
    rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_pos (by omega)]
    simp only [Next.cursor, t0]
  have hsC : step l cB (.agent (ctaAgent s))
      { mem := cB.mem
        history := cB.history ++ [.segment (ctaAgent s) ∅ ∅]
        pending := cB.pending
        pc := Function.update cB.pc (ctaAgent s)
          (some (.waiting (sendCasHead g s t0) (sendCasTail g s t0) (fun _ => 4))) } := by
    have hst := step.segment (l := l) (s := cB) (a := ctaAgent s) (pc := 3) (seg := idleSeg (ctaAgent s))
      (mem := cB.mem) (Function.update_self (ctaAgent s) _ cA.pc) hseg3.symm rfl
      (fun _ hp => by rcases hp with h | h <;> cases h) rfl
    simpa only [hnext3, idleSeg] using hst
  set cC : Config Nat := {
    mem := cB.mem
    history := cB.history ++ [.segment (ctaAgent s) ∅ ∅]
    pending := cB.pending
    pc := Function.update cB.pc (ctaAgent s)
      (some (.waiting (sendCasHead g s t0) (sendCasTail g s t0) (fun _ => 4))) }
  have hhC : ∀ o ∈ cC.history,
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peWaitEv (1 * g.W), .noValue⟩) ∨
      o = .issued (ctaAgent s) (sendCasHead g s t0) := by
    intro o ho; rcases List.mem_append.mp ho with h | h
    · exact hhB o h
    · simp only [List.mem_singleton] at h; subst h; exact Or.inl ⟨s, _, _, rfl⟩
  -- Step D: s fire PC 3 (sendCas on flagCell d lp)
  have hread0 : (cC.mem.cell (g.flagCell (g.peerOf s t0) (g.localRankOf s))).readAs .nat = some 0 := by
    change (c.mem.cell (g.flagCell (g.peerOf s t0) lp)).readAs .nat = some 0
    rw [hpeer_s0, hflag0]; rfl
  have hsD : step l cC (.agent (ctaAgent s))
      { mem := w.put cC.mem (g.flagCell (g.peerOf s t0) (g.localRankOf s)) (.of .nat 1)
        history := (cC.history ++ [.issued (ctaAgent s) (sendCasHead g s t0)]) ++
          [.issued (ctaAgent s) ⟨ctaAgent s, .bump ⟨.word (g.flagCell (g.peerOf s t0) (g.localRankOf s)),
            .set, 1, .atomic .sys .release⟩, .noValue⟩]
        pending := cC.pending
        pc := Function.update cC.pc (ctaAgent s) (some (.ready 4)) } := by
    have hst := step.fire (l := l) (s := cC) (a := ctaAgent s)
      (Function.update_self (ctaAgent s) _ cB.pc)
      (fun x hx => by
        simp only [sendCasHead, sendCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl <;> exact ctaAgent_within_self s)
      (.cons (fun _ _ _ hacc => by
          simp only [sendCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
          rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
        (fun _ p _ _ => hnoIF_shape cC.history hhC p)
        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hinv.pending_nil] at ho <;> cases ho)
        (.wait _ _ _ _ _ 0 hread0 rfl)
        (.cons (fun _ _ _ hacc => by
            simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
          (fun _ p _ _ => by
            change ¬ InFlight (List.filterMap Occurrence.event? (cC.history ++ [.issued (ctaAgent s) (sendCasHead g s t0)])) p
            exact hnoIF_shape (cC.history ++ [.issued (ctaAgent s) (sendCasHead g s t0)])
              (fun o ho => by
                rcases List.mem_append.mp ho with h | h
                · exact hhC o h
                · simp only [List.mem_singleton] at h; subst h
                  refine Or.inr (Or.inr (Or.inr ?_))
                  have : True := trivial
                  exact Or.inr rfl) p)
          (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hinv.pending_nil] at ho <;> cases ho)
          (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))
    simpa only [sendCasTail] using hst
  set f : Config Nat := {
    mem := w.put cC.mem (g.flagCell (g.peerOf s t0) (g.localRankOf s)) (.of .nat 1)
    history := (cC.history ++ [.issued (ctaAgent s) (sendCasHead g s t0)]) ++
      [.issued (ctaAgent s) ⟨ctaAgent s, .bump ⟨.word (g.flagCell (g.peerOf s t0) (g.localRankOf s)),
        .set, 1, .atomic .sys .release⟩, .noValue⟩]
    pending := cC.pending
    pc := Function.update cC.pc (ctaAgent s) (some (.ready 4)) }
  have hrun_f : Run l (l.initial σ)
      (sched1 ++ [.agent (ctaAgent s), .agent (ctaAgent s), .agent (ctaAgent s), .agent (ctaAgent s)]) f :=
    run_append hrun1 (.cons hsA (.cons hsB (.cons hsC (.cons hsD (.nil _)))))
  -- Positions i (d's plainZeroFlagsSeg) and j (s's sendCasHead)
  set j := cC.history.length
  have hij : i < j := by simp [j, cC, cB, cA]; omega
  have hfi : f.history[i]? = some (Occurrence.segment (ctaAgent d) ∅ (plainFlagsWriteSet g d)) := by
    have hlt_cC : i < cC.history.length := hij
    simp only [f, List.append_assoc]
    rw [List.getElem?_append_left hlt_cC]
    simp only [cC, cB, cA, List.append_assoc]
    rw [List.getElem?_append_left hi_lt, hi_eq]
  have hfj : f.history[j]? = some (.issued (ctaAgent s) (sendCasHead g s t0)) := by
    simp only [f, j]
    rw [List.getElem?_append_left (by simp), List.getElem?_append_right (Nat.le_refl _)]
    simp
  have hprefix_j : ∀ u o, u ≤ j → f.history[u]? = some o →
      (∃ (q : Fin g.W) (rdS wrS : Set Addr), o = .segment (ctaAgent q) rdS wrS) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, .fence .plain, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peArriveEv, .noValue⟩) ∨
      (∃ q : Fin g.W, o = .issued (ctaAgent q) ⟨ctaAgent q, peWaitEv (1 * g.W), .noValue⟩) ∨
      o = .issued (ctaAgent s) (sendCasHead g s t0) := by
    intro u o hle hu
    by_cases hlt : u < j
    · simp only [f, List.append_assoc] at hu
      rw [List.getElem?_append_left hlt] at hu
      exact hhC o (List.mem_of_getElem? hu)
    · have hu_eq : u = j := by omega
      subst hu_eq; rw [hfj] at hu; cases hu
      refine Or.inr (Or.inr (Or.inr ?_))
      have : True := trivial
      exact Or.inr rfl
  have hdirect_pres : ∀ u v, DirectHB l f.history (g.flagCell d lp) u v → v ≤ j →
      (∃ o, f.history[u]? = some o ∧ o.owner = ctaAgent d) →
      (∃ o, f.history[v]? = some o ∧ o.owner = ctaAgent d) := by
    intro u v hdhb hvle ⟨ou, hou, hown_u⟩
    obtain ⟨x, y, hx, hy, huv, hcases⟩ := hdhb
    rw [hou] at hx; cases hx
    rcases hcases with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, _, hy_del⟩ | ⟨a, b, c_ctr, m, hex, hey, hrel, hrf, _⟩ |
        hcnt | hbarc | hqce
    · have hu_sh := hprefix_j u ou (by omega) hou
      have hv_sh := hprefix_j v y hvle hy
      have hox : ou.program? = some ou.owner := by
        rcases hu_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | rfl <;> rfl
      have hoy : y.program? = some y.owner := by
        rcases hv_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | rfl <;> rfl
      rw [hox, Option.some.injEq] at hpx
      rw [hoy, Option.some.injEq] at hpy
      exact ⟨y, hy, hpy.trans (hpx.symm.trans hown_u)⟩
    · obtain ⟨c_ctr, a, b, m, m', members, k_r, _, _, _, _, _, _, _, _, hsrc, hdst, _, _, hpairs⟩ := hround
      rw [hou] at hsrc; rw [hy] at hdst
      have hu_sh := hprefix_j u ou (by omega) hou
      have hv_sh := hprefix_j v y hvle hy
      have hm_eq : m = .shmem .release := by
        rcases hu_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨q, rfl⟩ | ⟨_, rfl⟩ | rfl
        all_goals simp [Occurrence.event?, peArriveEv, peWaitEv, sendCasHead] at hsrc
        rcases hsrc with ⟨_, _, _, rfl⟩; rfl
      have hm'_eq : ∃ q : Fin g.W, b = ctaAgent q ∧ y.owner = ctaAgent q ∧ m' = .shmem .acquire := by
        rcases hv_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨q, rfl⟩ | rfl
        all_goals simp [Occurrence.event?, peArriveEv, peWaitEv, sendCasHead] at hdst
        rcases hdst with ⟨rfl, _, _, rfl⟩; exact ⟨q, rfl, rfl, rfl⟩
      obtain ⟨q, rfl, hoy, rfl⟩ := hm'_eq
      subst hm_eq
      simp only [Mode.Pairs, l, d3ReuseOwnRankLaunch, D3Geom.flagCell, ctaAgent, Agent.rankOf,
        Space.global.injEq, false_or, reduceCtorEq] at hpairs
      exact ⟨y, hy, by rw [hoy]; congr 1; exact Fin.ext hpairs.2.2.symm⟩
    · have hv_sh := hprefix_j v y hvle hy
      rcases hv_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | rfl <;> cases hy_del
    · have hu_sh := hprefix_j u ou (by omega) hou
      rcases hu_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨q, rfl⟩ | ⟨_, rfl⟩ | rfl
      · simp [Occurrence.event?] at hex
      · simp [Occurrence.event?] at hex; subst hex; simp [Event.releaseOf?] at hrel
      · simp [Occurrence.event?, peArriveEv] at hex; subst hex
        simp [Event.releaseOf?] at hrel; rcases hrel with ⟨rfl, rfl⟩
        exact absurd (show peBarCounter.IsBarrier from trivial) hrf.2.2
      · simp [Occurrence.event?, peWaitEv] at hex; subst hex; simp [Event.releaseOf?] at hrel
      · simp [Occurrence.event?, sendCasHead] at hex; subst hex; simp [Event.releaseOf?] at hrel
    · obtain ⟨_, _, _, c_ctr, _, _, _, _, _, _, hsrc, hbump, _, _, hnotBar, _, _⟩ := hcnt
      rw [hou] at hsrc
      have hu_sh := hprefix_j u ou (by omega) hou
      rcases hu_sh with ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨q, rfl⟩ | ⟨_, rfl⟩ | rfl
      all_goals simp [Occurrence.event?, peArriveEv, peWaitEv, sendCasHead] at hsrc
      · rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump
      · rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump; rcases hbump with ⟨rfl, _⟩
        exact absurd (show peBarCounter.IsBarrier from trivial) hnotBar
      · rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump
      · rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump
    · obtain ⟨_, _, _, hdel⟩ := hbarc.delivered
      rw [hou] at hdel; cases hdel
      have hu_sh := hprefix_j u (.delivered _ _ _) (by omega) hou
      rcases hu_sh with ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | h <;> cases h
    · obtain ⟨_, _, _, hdel⟩ := hqce.delivered
      rw [hou] at hdel; cases hdel
      have hu_sh := hprefix_j u (.delivered _ _ _) (by omega) hou
      rcases hu_sh with ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | h <;> cases h
  have hhb_pres : ∀ u v, HB l f.history (g.flagCell d lp) u v → v ≤ j →
      (∃ o, f.history[u]? = some o ∧ o.owner = ctaAgent d) →
      (∃ o, f.history[v]? = some o ∧ o.owner = ctaAgent d) := by
    intro u v hhb
    induction hhb with
    | single e => exact hdirect_pres _ _ e
    | tail h1 e ih =>
      intro hvle hu
      exact hdirect_pres _ _ e hvle (ih (by have := directHB_lt_idx e; omega) hu)
  have hno_hb : ¬ HB l f.history (g.flagCell d lp) i j := by
    intro hhb
    obtain ⟨oj, hoj, hown_j⟩ := hhb_pres i j hhb (Nat.le_refl _) ⟨_, hfi, rfl⟩
    rw [hfj] at hoj; cases hoj
    have hsd : s = d := ctaAgent_inj hown_j
    have : s.val = d.val := congrArg Fin.val hsd
    simp [s, d] at this
  have hacc_x : (Occurrence.segment (ctaAgent d) ∅ (plainFlagsWriteSet g d)).access (g.flagCell d lp) .store .plain := by
    change (g.flagCell d lp).space = .global d.val ∧ (g.flagCell d lp).region = "signal_pad" ∧
      decide (g.flagBase ≤ (g.flagCell d lp).offset ∧ (g.flagCell d lp).offset < g.flagBase + g.localWorldSize) = Bool.true
    refine ⟨rfl, rfl, decide_eq_true ⟨Nat.le_add_right _ _, ?_⟩⟩
    have := lp.isLt
    change g.flagBase + lp.val < g.flagBase + g.localWorldSize
    omega
  have hacc_y : (Occurrence.issued (ctaAgent s) (sendCasHead g s t0)).access
      (g.flagCell d lp) .load (.atomic .sys .relaxed) := by
    simp [Occurrence.access, sendCasHead, Event.accesses, hpeer_s0, lp]
  have hnot_at : ¬ Mode.AtomicFor (Occurrence.segment (ctaAgent d) ∅ (plainFlagsWriteSet g d)).owner
      (Occurrence.issued (ctaAgent s) (sendCasHead g s t0)).owner .plain (.atomic .sys .relaxed) := by
    simp [Mode.AtomicFor]
  have hrace : DataRace l f.history :=
    ⟨i, j, _, _, g.flagCell d lp, .store, .load, .plain, .atomic .sys .relaxed,
      hij, hfi, hfj, hacc_x, hacc_y, Or.inl rfl, hnot_at, hno_hb⟩
  exact ⟨⟨_, f, i, j, _, _, hrun_f, hij, hfi, hfj, hacc_x, hacc_y, hnot_at, hno_hb, hrace⟩,
    not_drf_safe_impl_of_race hrun_f hrace⟩

/-! ### Negative Control 2: `.noZero` with dirty initial flag deadlocks at `reach = .ownRank` -/

private structure DirtyStuckInv (g : D3Geom) (K : Nat) (σ : DistState)
    (r : Fin g.W) (c : Config Nat) : Prop where
  flag_unch : c.mem.cell (g.flagCell r (g.localRankOf r)) = σ.cell (g.flagCell r (g.localRankOf r))
  pending_nil : c.pending = []
  pc_other_none : ∀ a, a ∉ peRoster g.W → c.pc a = none
  all_waiting : ∀ a hd tl kCont, c.pc a = some (.waiting hd tl kCont) →
    ∃ (q : Fin g.W) (pc : Nat), a = ctaAgent q ∧ pc < K * ownRankStride .noZero Bool.true g ∧
      (rankProgramOwnRank .noZero Bool.true g K q).next pc c.mem = .emitGroup hd tl kCont
  pc_bounded : match c.pc (ctaAgent r) with
    | none => False
    | some (.ready pc) => pc ≤ 2 + (g.localRankOf r).val
    | some (.waiting hd tl kCont) =>
      ∃ pc ≤ 2 + (g.localRankOf r).val,
        (rankProgramOwnRank .noZero Bool.true g K r).next pc c.mem = .emitGroup hd tl kCont

private theorem peerOf_localRankOf_self_eq (g : D3Geom) (r : Fin g.W) :
    g.peerOf r (g.localRankOf r) = r := by
  apply Fin.ext
  simp only [D3Geom.peerOf, D3Geom.nodeOf, D3Geom.localRankOf]
  rw [Nat.mul_comm]; exact Nat.div_add_mod r.val g.localWorldSize

private theorem noZero_dirty_step {g : D3Geom} {K : Nat} (hK : 1 ≤ K) {w : CellWrites}
    {σ : DistState} {r : Fin g.W}
    (hdirty : (σ.cell (g.flagCell r (g.localRankOf r))).readAs .nat ≠ some 0)
    {c c' : Config Nat} {ch : Choice}
    (inv : DirtyStuckInv g K σ r c)
    (hstep : step (noZeroLaunch .ownRank g K w) c ch c') :
    DirtyStuckInv g K σ r c' := by
  have hS : ownRankStride .noZero Bool.true g = 2 * g.localWorldSize + 4 := by
    unfold ownRankStride zeroSteps; simp only [↓reduceIte]; omega
  have hlt_pc0 : 2 + (g.localRankOf r).val < K * ownRankStride .noZero Bool.true g := by
    have := (g.localRankOf r).isLt; nlinarith
  cases hstep with
  | deliver ho _ _ _ _ _ _ => simp [inv.pending_nil] at ho
  | @segment a pc seg mem atPC hcode _ _ hrun =>
    have ha_mem : a ∈ peRoster g.W := by
      by_contra hna; rw [inv.pc_other_none a hna] at atPC; cases atPC
    obtain ⟨q, rfl⟩ := mem_peRoster_iff.mp ha_mem
    have hprog : (noZeroLaunch .ownRank g K w).program (ctaAgent q) =
        rankProgramOwnRank .noZero Bool.true g K q :=
      d3ReuseOwnRankLaunch_program_rank .noZero Bool.true .ownRank g K w q
    rw [hprog] at hcode
    have hmem_unch : mem.cell (g.flagCell r (g.localRankOf r)) =
        c.mem.cell (g.flagCell r (g.localRankOf r)) := by
      subst hcode; unfold rankProgramOwnRank at hrun; dsimp only at hrun
      split_ifs at hrun
      · simp only [writePayloadSeg, plainWriteSeg, Option.some.injEq] at hrun; subst hrun
        simp [plainWriteState_cell q plainRegion_payload, D3Geom.flagCell]
      · rename_i hbad; exact absurd hbad.1 (by decide)
      · simp only [readPeersPayloadSeg, plainWriteSeg, Option.some.injEq] at hrun; subst hrun
        simp [plainWriteState_cell q plainRegion_obs, D3Geom.flagCell]
      · simp only [idleSeg, Option.some.injEq] at hrun; subst hrun; rfl
      · simp only [idleSeg, Option.some.injEq] at hrun; subst hrun; rfl
    refine ⟨hmem_unch.trans inv.flag_unch, inv.pending_nil, fun b hb => ?_, fun a' hd' tl' kC' ha' => ?_, ?_⟩
    · dsimp only
      have hne : b ≠ ctaAgent q := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨q, rfl⟩)
      rw [Function.update_of_ne hne]; exact inv.pc_other_none b hb
    · dsimp only at ha'
      by_cases hae : a' = ctaAgent q
      · subst hae; simp only [Function.update_self, hprog] at ha'
        by_cases hpc_lt : pc < K * ownRankStride .noZero Bool.true g
        · cases hnx : (rankProgramOwnRank .noZero Bool.true g K q).next pc c.mem with
          | finish => rw [hnx] at ha'; cases ha'
          | emitGroup hd tl kC =>
            rw [hnx] at ha'; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at ha'
            rcases ha' with ⟨rfl, rfl, rfl⟩
            exact ⟨q, pc, rfl, hpc_lt, hnx⟩
        · have hfin : (rankProgramOwnRank .noZero Bool.true g K q).next pc c.mem = .finish := by
            unfold rankProgramOwnRank; simp [hpc_lt]
          rw [hfin] at ha'; cases ha'
      · rw [Function.update_of_ne hae] at ha'
        exact inv.all_waiting a' hd' tl' kC' ha'
    · dsimp only
      by_cases hqr : q = r
      · subst hqr
        have hpc := inv.pc_bounded; rw [atPC] at hpc
        simp only [Function.update_self, hprog]
        cases hnx : (rankProgramOwnRank .noZero Bool.true g K q).next pc c.mem with
        | finish =>
          unfold rankProgramOwnRank at hnx; dsimp only at hnx
          rw [if_pos (by omega)] at hnx
          simp only [zeroSteps, Nat.zero_add, ↓reduceIte] at hnx
          rw [dif_neg (by omega)] at hnx
          split_ifs at hnx
        | emitGroup hd tl kC =>
          simp only [Next.cursor]; exact ⟨pc, hpc, hnx⟩
      · simp only [Function.update_of_ne (mt ctaAgent_inj (Ne.symm hqr))]
        exact inv.pc_bounded
  | @fire a hd tl kCont final vals atPC _ hfg =>
    obtain ⟨q, pc, rfl, hpc_lt, hnext⟩ := inv.all_waiting a hd tl kCont atPC
    have hpc_le_r : q = r → pc ≤ 2 + (g.localRankOf r).val := by
      rintro rfl
      have hpc := inv.pc_bounded; rw [atPC] at hpc
      obtain ⟨pc', hle', hnx'⟩ := hpc
      have hkc : ∀ pc1, pc1 < K * ownRankStride .noZero Bool.true g →
          (rankProgramOwnRank .noZero Bool.true g K q).next pc1 c.mem = .emitGroup hd tl kCont →
          kCont [] = pc1 + 1 := by
        intro pc1 hlt1 hnx1
        unfold rankProgramOwnRank at hnx1; dsimp only at hnx1; rw [if_pos hlt1] at hnx1
        simp only [zeroSteps, Nat.zero_add, ↓reduceIte] at hnx1
        split_ifs at hnx1 with h0
        · omega
        all_goals (cases hnx1; rfl)
      have h1 := hkc pc hpc_lt hnext
      have h2 := hkc pc' (by omega) hnx'
      omega
    set rem := pc % ownRankStride .noZero Bool.true g
    have hrem_lt : rem < ownRankStride .noZero Bool.true g := Nat.mod_lt pc (ownRankStride_pos _ _ _)
    unfold rankProgramOwnRank at hnext; dsimp only at hnext; rw [if_pos hpc_lt] at hnext
    simp only [zeroSteps, Nat.zero_add, ↓reduceIte] at hnext
    have hnot0 : ¬ rem < 0 := by omega
    rw [dif_neg hnot0] at hnext
    have mk_inv : ∀ (hmem_eq : final.mem.cell (g.flagCell r (g.localRankOf r)) = c.mem.cell (g.flagCell r (g.localRankOf r)))
        (hpend_eq : final.pending = [])
        (hkc : kCont vals = pc + 1)
        (hno_pass : q = r → pc + 1 ≤ 2 + (g.localRankOf r).val),
        DirtyStuckInv g K σ r { final with pc := Function.update c.pc (ctaAgent q) (some (.ready (kCont vals))) } := by
      intro hmem_eq hpend_eq hkc hno_pass
      refine ⟨hmem_eq.trans inv.flag_unch, hpend_eq, fun b hb => ?_, fun a' hd' tl' kC' ha' => ?_, ?_⟩
      · dsimp only
        have hne : b ≠ ctaAgent q := fun h => hb (h ▸ mem_peRoster_iff.mpr ⟨q, rfl⟩)
        rw [Function.update_of_ne hne]; exact inv.pc_other_none b hb
      · dsimp only at ha'
        by_cases hae : a' = ctaAgent q
        · subst hae; simp at ha'
        · rw [Function.update_of_ne hae] at ha'; exact inv.all_waiting a' hd' tl' kC' ha'
      · dsimp only
        by_cases hqr : q = r
        · subst hqr; simp only [Function.update_self, hkc]; exact hno_pass rfl
        · simp only [Function.update_of_ne (mt ctaAgent_inj (Ne.symm hqr))]; exact inv.pc_bounded
    by_cases hz : rem = 0
    · rw [dif_pos hz] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
      cases hfg with
      | cons _ _ _ hfire hfg_nil =>
        cases hfg_nil; cases hfire
        exact mk_inv rfl inv.pending_nil rfl (fun hqr => by
          subst hqr
          have hle := hpc_le_r rfl
          have hrem_eq : rem = pc := Nat.mod_eq_of_lt (by have := (g.localRankOf q).isLt; omega)
          omega)
    · rw [dif_neg hz] at hnext
      by_cases hz1 : rem = 1
      · rw [dif_pos hz1] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hfg_nil =>
          cases hfg_nil; cases hfire
          exact mk_inv rfl inv.pending_nil rfl (fun hqr => by
            subst hqr
            have hle := hpc_le_r rfl
            have hrem_eq : rem = pc := Nat.mod_eq_of_lt (by have := (g.localRankOf q).isLt; omega)
            omega)
      · rw [dif_neg hz1] at hnext
        by_cases hsend : rem < 2 + g.localWorldSize
        · rw [dif_pos hsend] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
          set t : Fin g.localWorldSize := ⟨rem - 2, by omega⟩
          simp only [sendCasHead, sendCasTail] at hfg
          cases hfg with
          | cons _ _ _ hfire1 hfg1 =>
            cases hfg1 with
            | cons _ _ _ hfire2 hfg2 =>
              cases hfg2
              cases hfire1 with
              | wait _ _ _ _ _ old1 hread1 henab1 =>
                cases hfire2 with
                | bump _ _ old2 _ =>
                  simp only [Cmp.holds] at henab1; subst henab1
                  by_cases hcell_eq : g.flagCell (g.peerOf q t) (g.localRankOf q) = g.flagCell r (g.localRankOf r)
                  · exfalso
                    simp only [Machine.count?] at hread1
                    rw [hcell_eq, inv.flag_unch] at hread1
                    exact hdirty hread1
                  · refine mk_inv (w.read_other _ _ _ _ (Ne.symm hcell_eq)) inv.pending_nil rfl (fun hqr => ?_)
                    subst hqr
                    have hle := hpc_le_r rfl
                    have hrem_eq : rem = pc := Nat.mod_eq_of_lt (by have := (g.localRankOf q).isLt; omega)
                    by_cases heq_pc : pc = 2 + (g.localRankOf q).val
                    · exfalso; apply hcell_eq
                      have ht_eq : t = g.localRankOf q := Fin.ext (by dsimp only [t]; omega)
                      rw [ht_eq, peerOf_localRankOf_self_eq]
                    · omega
        · rw [dif_neg hsend] at hnext
          by_cases hrecv : rem < 2 + 2 * g.localWorldSize
          · rw [dif_pos hrecv] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
            set lp : Fin g.localWorldSize := ⟨rem - (2 + g.localWorldSize), by omega⟩
            have hqr_ne : q ≠ r := by
              rintro rfl
              have hle := hpc_le_r rfl
              have hrem_eq : rem = pc := Nat.mod_eq_of_lt (by have := (g.localRankOf q).isLt; omega)
              have := (g.localRankOf q).isLt; omega
            have hcell_ne : g.flagCell r (g.localRankOf r) ≠ g.flagCell q lp := fun h =>
              hqr_ne (g.flagCell_inj h).1.symm
            simp only [recvCasHead, recvCasTail] at hfg
            cases hfg with
            | cons _ _ _ hfire1 hfg1 =>
              cases hfg1 with
              | cons _ _ _ hfire2 hfg2 =>
                cases hfg2; cases hfire1; cases hfire2
                exact mk_inv (w.read_other _ _ _ _ hcell_ne) inv.pending_nil rfl (fun h => absurd h hqr_ne)
          · rw [dif_neg hrecv] at hnext
            have hqr_ne : q ≠ r := by
              rintro rfl
              have hle := hpc_le_r rfl
              have hrem_eq : rem = pc := Nat.mod_eq_of_lt (by have := (g.localRankOf q).isLt; omega)
              have := (g.localRankOf q).isLt; omega
            by_cases hca : rem = 2 + 2 * g.localWorldSize
            · rw [if_pos hca] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
              cases hfg with
              | cons _ _ _ hfire hfg_nil =>
                cases hfg_nil; cases hfire
                exact mk_inv rfl inv.pending_nil rfl (fun h => absurd h hqr_ne)
            · rw [if_neg hca] at hnext; simp only [Next.emitGroup.injEq] at hnext; rcases hnext with ⟨rfl, rfl, rfl⟩
              cases hfg with
              | cons _ _ _ hfire hfg_nil =>
                cases hfg_nil; cases hfire
                exact mk_inv rfl inv.pending_nil rfl (fun h => absurd h hqr_ne)

/-- Negative Control 2 (strictly at `reach = .ownRank`): `.noZero` without `FlagsZero g σ`
deadlocks on launch 0 whenever any self-flag `g.flagCell r (g.localRankOf r)` starts dirty
(including `= 1` or `= 7`), proving `FlagsZero g σ` is load-bearing for Option 2 while
Option 1 (`sysZeroLaunch`) succeeds on the exact same dirty initial state. -/
theorem noZero_dirty_init_deadlocks (g : D3Geom) (K : Nat) (hK : 1 ≤ K)
    (w : CellWrites) (σ : DistState) (r : Fin g.W)
    (hdirty : (σ.cell (g.flagCell r (g.localRankOf r))).readAs .nat ≠ some 0) :
    ¬ CanCompleteFromEveryPrefix (noZeroLaunch .ownRank g K w) σ ∧
    ¬ Completes (noZeroLaunch .ownRank g K w) σ := by
  have hinv0 : DirtyStuckInv g K σ r ((noZeroLaunch .ownRank g K w).initial σ) := {
    flag_unch := rfl
    pending_nil := rfl
    pc_other_none := fun a ha => by
      simp [Launch.initial, noZeroLaunch, d3ReuseOwnRankLaunch_start_other .noZero Bool.true .ownRank g K w ha]
    all_waiting := fun a hd tl kC ha => by
      by_cases hmem : a ∈ peRoster g.W
      · obtain ⟨q, rfl⟩ := mem_peRoster_iff.mp hmem
        rw [noZeroLaunch, initial_pc_rank] at ha; cases ha
      · simp [Launch.initial, noZeroLaunch, d3ReuseOwnRankLaunch_start_other .noZero Bool.true .ownRank g K w hmem] at ha
    pc_bounded := by
      rw [noZeroLaunch, initial_pc_rank]; omega
  }
  have hrun_inv : ∀ {s f : Config Nat} {sched : Schedule},
      Run (noZeroLaunch .ownRank g K w) s sched f →
      DirtyStuckInv g K σ r s → DirtyStuckInv g K σ r f := by
    intro s f sched hrun
    induction hrun with
    | nil => exact id
    | cons first _ ih => intro hinv; exact ih (noZero_dirty_step hK hdirty hinv first)
  have hno_comp : ∀ sched f,
      Run (noZeroLaunch .ownRank g K w) ((noZeroLaunch .ownRank g K w).initial σ) sched f →
      ¬ Complete f := by
    intro sched f hrun hcomp
    have hinv := hrun_inv hrun hinv0
    have hpc := hinv.pc_bounded
    rw [hcomp.1 (ctaAgent r)] at hpc
    exact hpc
  exact ⟨fun hcan => by
      obtain ⟨rest, fin, hrun, hcomp⟩ := hcan [] _ (.nil _)
      exact hno_comp rest fin hrun hcomp,
    fun ⟨sched, fin, hrun, hcomp, _⟩ => hno_comp sched fin hrun hcomp⟩

/-! ### Negative Control 3: dropping L310 (`withCloseBar = false`) races on reused `payloadCell` -/

private structure NoClosePhase1Inv (g : D3Geom) (K : Nat) (w : CellWrites)
    (rs : List (Fin g.W)) (c : Config Nat) : Prop where
  pc_done : ∀ r ∈ rs, c.pc (ctaAgent r) = some (.ready (g.localWorldSize + 1))
  pc_todo : ∀ r, r ∉ rs → c.pc (ctaAgent r) = some (.ready 0)
  pending_nil : c.pending = []
  no_init : ∀ o ∈ c.history, ∀ a t, o.event? ≠ some (a, .initiate t)
  bar_count : Counter.value
    (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initialCount
    c.trace peBarCounter = rs.length
  flags_zero : ∀ r ∈ rs, ∀ lp : Fin g.localWorldSize,
    c.mem.cell (g.flagCell r lp) = .of .nat 0

private theorem noClose_phase1_zero_loop {g : D3Geom} {K : Nat} (hK : 2 ≤ K) {w : CellWrites}
    {r : Fin g.W} {n : Nat} (hn : n ≤ g.localWorldSize) {c0 : Config Nat}
    (hpc0 : c0.pc (ctaAgent r) = some (.ready 0))
    (hpend0 : c0.pending = [])
    (hno0 : ∀ o ∈ c0.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∃ sched c,
      Run (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w) c0 sched c ∧
      c.pc = Function.update c0.pc (ctaAgent r) (some (.ready n)) ∧
      c.pending = [] ∧
      (∀ o ∈ c.history, ∀ a t, o.event? ≠ some (a, .initiate t)) ∧
      Counter.value (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initialCount
        c.trace peBarCounter =
      Counter.value (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initialCount
        c0.trace peBarCounter ∧
      (∀ lp : Fin g.localWorldSize, lp.val < n → c.mem.cell (g.flagCell r lp) = .of .nat 0) ∧
      (∀ q : Fin g.W, q ≠ r → ∀ lp : Fin g.localWorldSize,
        c.mem.cell (g.flagCell q lp) = c0.mem.cell (g.flagCell q lp)) := by
  set l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
  have hS : ownRankStride .sysAtomicZero Bool.false g = 3 * g.localWorldSize + 3 := by
    unfold ownRankStride zeroSteps; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  have hprog_r : l.program (ctaAgent r) = rankProgramOwnRank .sysAtomicZero Bool.false g K r :=
    d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w r
  induction n with
  | zero =>
    refine ⟨[], c0, .nil _, ?_, hpend0, hno0, rfl, fun lp h => by omega, fun _ _ _ => rfl⟩
    funext a; by_cases ha : a = ctaAgent r
    · subst ha; rw [Function.update_self, hpc0]
    · rw [Function.update_of_ne ha]
  | succ m ih =>
    obtain ⟨s1, c1, hr1, hpc1, hpend1, hno1, hbar1, hfz1, hoth1⟩ := ih (by omega)
    have hm_lt : m < g.localWorldSize := by omega
    have hm_lt_KS : m < K * ownRankStride .sysAtomicZero Bool.false g := by nlinarith
    have hm_mod : m % ownRankStride .sysAtomicZero Bool.false g = m := Nat.mod_eq_of_lt (by omega)
    have hpc1_r : c1.pc (ctaAgent r) = some (.ready m) := by rw [hpc1, Function.update_self]
    set lp_m : Fin g.localWorldSize := ⟨m, hm_lt⟩
    have hnext_m : ∀ mem, ((l.program (ctaAgent r)).next m mem).cursor =
        some (.waiting (sysZeroEm g r lp_m) [] (fun _ => m + 1)) := fun mem => by
      rw [hprog_r]; unfold rankProgramOwnRank; simp [hm_lt_KS, hm_mod, zeroSteps, hm_lt, lp_m, Next.cursor]
    -- Case split m = 0 vs m > 0 for clean segment execution
    have hseg_step : ∃ mem2, ∃ (rdS wrS : Set Addr),
        step l c1 (.agent (ctaAgent r))
          { mem := mem2
            history := c1.history ++ [.segment (ctaAgent r) rdS wrS]
            pending := c1.pending
            pc := Function.update c1.pc (ctaAgent r)
              (some (.waiting (sysZeroEm g r lp_m) [] (fun _ => m + 1))) } ∧
        (∀ (q : Fin g.W) (lp : Fin g.localWorldSize), mem2.cell (g.flagCell q lp) = c1.mem.cell (g.flagCell q lp)) := by
      by_cases hm0 : m = 0
      · subst hm0
        have hseg0 : (l.program (ctaAgent r)).segment 0 = writePayloadSeg g r 0 := by
          rw [hprog_r]; unfold rankProgramOwnRank; simp [hm_lt_KS]
        set mem2 := plainWriteState r "payload" (fun off => decide (off = 0))
          (fun _ _ => .of .nat (g.payloadVal r 0)) c1.mem
        refine ⟨mem2, ∅, payloadWriteSet r, ?_, fun q lp => by
          simp only [mem2, plainWriteState_cell r plainRegion_payload]
          rw [if_neg (by simp [D3Geom.flagCell])]⟩
        have hst := step.segment (l := l) (s := c1) (a := ctaAgent r) (pc := 0) (seg := writePayloadSeg g r 0)
          (mem := mem2) hpc1_r hseg0.symm rfl
          (fun p hp => ⟨by
            rcases hp with h | h
            · cases h
            · change p.space = .global r.val ∧ _ at h
              exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩,
            not_inFlight_of_no_init hno1 p⟩) rfl
        simpa only [hnext_m, writePayloadSeg, plainWriteSeg, payloadWriteSet] using hst
      · have hseg_id : (l.program (ctaAgent r)).segment m = idleSeg (ctaAgent r) := by
          rw [hprog_r]; unfold rankProgramOwnRank; simp [hm_lt_KS, hm_mod, zeroSteps, hm0]; omega
        refine ⟨c1.mem, ∅, ∅, ?_, fun _ _ => rfl⟩
        have hst := step.segment (l := l) (s := c1) (a := ctaAgent r) (pc := m) (seg := idleSeg (ctaAgent r))
          (mem := c1.mem) hpc1_r hseg_id.symm rfl
          (fun _ hp => by rcases hp with h | h <;> cases h) rfl
        simpa only [hnext_m, idleSeg] using hst
    obtain ⟨mem2, rdS, wrS, hs1, hseg_flags⟩ := hseg_step
    set c2 : Config Nat := {
      mem := mem2
      history := c1.history ++ [.segment (ctaAgent r) rdS wrS]
      pending := c1.pending
      pc := Function.update c1.pc (ctaAgent r)
        (some (.waiting (sysZeroEm g r lp_m) [] (fun _ => m + 1))) }
    have hno2 : ∀ o ∈ c2.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
      intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hno1 o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    -- Step 2: fire sysZeroEm g r lp_m
    have hs2 : step l c2 (.agent (ctaAgent r))
        { mem := w.put c2.mem (g.flagCell r lp_m) (.of .nat 0)
          history := c2.history ++ [.issued (ctaAgent r) (sysZeroEm g r lp_m)]
          pending := c2.pending
          pc := Function.update c2.pc (ctaAgent r) (some (.ready (m + 1))) } :=
      step.fire (Function.update_self (ctaAgent r) _ c1.pc)
        (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
        (.cons (fun _ _ _ hacc => by
            simp only [Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ p _ _ => not_inFlight_of_no_init hno2 p)
          (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend1] at ho <;> cases ho)
          (.store _ _ _ _) (.nil _))
    set c3 : Config Nat := {
      mem := w.put c2.mem (g.flagCell r lp_m) (.of .nat 0)
      history := c2.history ++ [.issued (ctaAgent r) (sysZeroEm g r lp_m)]
      pending := c2.pending
      pc := Function.update c2.pc (ctaAgent r) (some (.ready (m + 1))) }
    refine ⟨s1 ++ [.agent (ctaAgent r), .agent (ctaAgent r)], c3,
      run_append hr1 (.cons hs1 (.cons hs2 (.nil _))), ?_, hpend1, ?_, ?_, ?_, ?_⟩
    · funext a; simp only [c3, c2, hpc1]
      by_cases ha : a = ctaAgent r
      · subst ha; simp
      · simp [Function.update_of_ne ha]
    · intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hno2 o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, sysZeroEm] at hev
    · have htr : c3.trace = c1.trace ++ [(ctaAgent r, (sysZeroEm g r lp_m).event)] := by
        simp [c3, c2, Machine.trace, List.filterMap_append, Occurrence.event?, sysZeroEm]
      rw [htr, counter_value_append_nonBump (by intro b hb; simp [sysZeroEm, Event.bump?] at hb), hbar1]
    · intro lp hlp
      dsimp only [c3, c2]
      by_cases heq : lp = lp_m
      · subst heq; exact w.read_same _ _ _
      · have hne : g.flagCell r lp ≠ g.flagCell r lp_m := fun h => heq (g.flagCell_inj h).2
        rw [w.read_other _ _ _ _ hne, hseg_flags r lp]
        exact hfz1 lp (by have : lp.val ≠ m := fun hv => heq (Fin.ext hv); omega)
    · intro q hqr lp
      dsimp only [c3, c2]
      have hne : g.flagCell q lp ≠ g.flagCell r lp_m := fun h => hqr (g.flagCell_inj h).1
      rw [w.read_other _ _ _ _ hne, hseg_flags q lp, hoth1 q hqr lp]

private theorem noClose_phase1_prefix {g : D3Geom} {K : Nat} (hK : 2 ≤ K) {w : CellWrites}
    {σ : DistState} (rs : List (Fin g.W)) (hnodup : rs.Nodup) :
    ∃ sched c,
      Run (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w)
        ((d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initial σ) sched c ∧
      NoClosePhase1Inv g K w rs c := by
  set l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
  have hS : ownRankStride .sysAtomicZero Bool.false g = 3 * g.localWorldSize + 3 := by
    unfold ownRankStride zeroSteps; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  induction rs with
  | nil =>
    refine ⟨[], _, .nil _, {
      pc_done := fun _ h => nomatch h
      pc_todo := fun r _ => initial_pc_rank .sysAtomicZero Bool.false .ownRank g K w σ r
      pending_nil := rfl
      no_init := fun _ h => nomatch h
      bar_count := by simp [Launch.initial, Machine.trace, Counter.value, l, d3ReuseOwnRankLaunch, Launch.initialCount, peBarCounter]
      flags_zero := fun _ h => nomatch h
    }⟩
  | cons r tl ih =>
    obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨s1, c1, hr1, hinv1⟩ := ih hnd
    obtain ⟨s2, c2, hr2, hpc2, hpend2, hno2, hbar2, hfz2, hoth2⟩ :=
      noClose_phase1_zero_loop hK (Nat.le_refl g.localWorldSize)
        (hinv1.pc_todo r hnot) hinv1.pending_nil hinv1.no_init
    have hL_lt : g.localWorldSize < K * ownRankStride .sysAtomicZero Bool.false g := by nlinarith
    have hL_mod : g.localWorldSize % ownRankStride .sysAtomicZero Bool.false g = g.localWorldSize :=
      Nat.mod_eq_of_lt (by omega)
    have hprog_r : l.program (ctaAgent r) = rankProgramOwnRank .sysAtomicZero Bool.false g K r :=
      d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w r
    have hsegL : (l.program (ctaAgent r)).segment g.localWorldSize = idleSeg (ctaAgent r) := by
      rw [hprog_r]; unfold rankProgramOwnRank; dsimp only
      rw [if_pos hL_lt, hL_mod]; simp only [zeroSteps]
      have := g.localWorldSize_pos
      rw [if_neg (by omega), if_neg (by simp), if_neg (by omega)]
    have hnextL : ∀ mem, ((l.program (ctaAgent r)).next g.localWorldSize mem).cursor =
        some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => g.localWorldSize + 1)) := fun mem => by
      rw [hprog_r]; unfold rankProgramOwnRank; simp [hL_lt, hL_mod, zeroSteps, Next.cursor]
    have hsA : step l c2 (.agent (ctaAgent r))
        { mem := c2.mem
          history := c2.history ++ [.segment (ctaAgent r) ∅ ∅]
          pending := c2.pending
          pc := Function.update c2.pc (ctaAgent r)
            (some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => g.localWorldSize + 1))) } := by
      have hst := step.segment (l := l) (s := c2) (a := ctaAgent r) (pc := g.localWorldSize)
        (seg := idleSeg (ctaAgent r)) (mem := c2.mem)
        (by rw [hpc2, Function.update_self]) hsegL.symm rfl
        (fun _ hp => by rcases hp with h | h <;> cases h) rfl
      simpa only [hnextL, idleSeg] using hst
    set c3 : Config Nat := {
      mem := c2.mem
      history := c2.history ++ [.segment (ctaAgent r) ∅ ∅]
      pending := c2.pending
      pc := Function.update c2.pc (ctaAgent r)
        (some (.waiting ⟨ctaAgent r, peArriveEv, .noValue⟩ [] (fun _ => g.localWorldSize + 1))) }
    have hno3 : ∀ o ∈ c3.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
      intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hno2 o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    set oldBar := Counter.value l.initialCount c3.trace peBarCounter
    have hsB : step l c3 (.agent (ctaAgent r))
        { mem := c3.mem
          history := c3.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩]
          pending := c3.pending
          pc := Function.update c3.pc (ctaAgent r) (some (.ready (g.localWorldSize + 1))) } :=
      step.fire (Function.update_self (ctaAgent r) _ c2.pc)
        (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
        (.cons (fun _ _ _ hacc => by simp [Event.accesses, Bump.accesses, peBarCounter] at hacc)
          (fun _ p _ _ => not_inFlight_of_no_init hno3 p)
          (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend2] at ho <;> cases ho)
          (.bump _ _ oldBar (fun _ => rfl)) (.nil _))
    set c4 : Config Nat := {
      mem := c3.mem
      history := c3.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peArriveEv, .noValue⟩]
      pending := c3.pending
      pc := Function.update c3.pc (ctaAgent r) (some (.ready (g.localWorldSize + 1))) }
    refine ⟨(s1 ++ s2) ++ [.agent (ctaAgent r), .agent (ctaAgent r)], c4,
      run_append (run_append hr1 hr2) (.cons hsA (.cons hsB (.nil _))), ?_⟩
    refine {
      pc_done := fun q hq => by
        rcases List.mem_cons.mp hq with rfl | hq'
        · simp [c4]
        · have hne : ctaAgent q ≠ ctaAgent r := fun h => hnot (ctaAgent_inj h ▸ hq')
          simp [c4, c3, hpc2, Function.update_of_ne hne, hinv1.pc_done q hq']
      pc_todo := fun q hq => by
        have hne : ctaAgent q ≠ ctaAgent r := fun h => hq (List.mem_cons_self .. |> fun hm => ctaAgent_inj h ▸ hm)
        have hq' : q ∉ tl := fun hm => hq (List.mem_cons_of_mem _ hm)
        simp [c4, c3, hpc2, Function.update_of_ne hne, hinv1.pc_todo q hq']
      pending_nil := hpend2
      no_init := fun o ho a t hev => by
        rcases List.mem_append.mp ho with h | h
        · exact hno3 o h a t hev
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, peArriveEv] at hev
      bar_count := by
        have htr : c4.trace = c2.trace ++ [(ctaAgent r, peArriveEv)] := by
          simp [c4, c3, Machine.trace, List.filterMap_append, Occurrence.event?]
        rw [htr, counter_value_append_arrive, hbar2, hinv1.bar_count]; simp
      flags_zero := fun q hq lp => by
        dsimp only [c4, c3]
        rcases List.mem_cons.mp hq with rfl | hq'
        · exact hfz2 lp lp.isLt
        · have hne : q ≠ r := fun h => hnot (h ▸ hq')
          rw [hoth2 q hne lp]; exact hinv1.flags_zero q hq' lp
    }

private theorem noClose_send_loop {g : D3Geom} {K : Nat} (hK : 2 ≤ K) {w : CellWrites}
    {r : Fin g.W} {n : Nat} (hn : n ≤ g.localWorldSize) {c0 : Config Nat}
    (hpc0 : c0.pc (ctaAgent r) = some (.ready (g.localWorldSize + 2)))
    (hpend0 : c0.pending = [])
    (hno0 : ∀ o ∈ c0.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hfz0 : ∀ t : Fin g.localWorldSize, t.val < n →
      c0.mem.cell (g.flagCell (g.peerOf r t) (g.localRankOf r)) = .of .nat 0) :
    ∃ sched c,
      Run (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w) c0 sched c ∧
      c.pc = Function.update c0.pc (ctaAgent r) (some (.ready (g.localWorldSize + 2 + n))) ∧
      c.pending = [] ∧
      (∀ o ∈ c.history, ∀ a t, o.event? ≠ some (a, .initiate t)) ∧
      Counter.value (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initialCount
        c.trace peBarCounter =
      Counter.value (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initialCount
        c0.trace peBarCounter ∧
      (∀ t : Fin g.localWorldSize, t.val < n →
        c.mem.cell (g.flagCell (g.peerOf r t) (g.localRankOf r)) = .of .nat 1) ∧
      (∀ d lp, (∀ t : Fin g.localWorldSize, t.val < n → g.flagCell d lp ≠ g.flagCell (g.peerOf r t) (g.localRankOf r)) →
        c.mem.cell (g.flagCell d lp) = c0.mem.cell (g.flagCell d lp)) := by
  set l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
  have hS : ownRankStride .sysAtomicZero Bool.false g = 3 * g.localWorldSize + 3 := by
    unfold ownRankStride zeroSteps; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  have hprog_r : l.program (ctaAgent r) = rankProgramOwnRank .sysAtomicZero Bool.false g K r :=
    d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w r
  induction n with
  | zero =>
    refine ⟨[], c0, .nil _, ?_, hpend0, hno0, rfl, fun _ h => by omega, fun _ _ _ => rfl⟩
    funext a; by_cases ha : a = ctaAgent r
    · subst ha; rw [Function.update_self, hpc0]
    · rw [Function.update_of_ne ha]
  | succ m ih =>
    obtain ⟨s1, c1, hr1, hpc1, hpend1, hno1, hbar1, hf1, hoth1⟩ :=
      ih (by omega) (fun t ht => hfz0 t (by omega))
    set pc_m := g.localWorldSize + 2 + m
    have hm_lt : m < g.localWorldSize := by omega
    have hpc_lt : pc_m < K * ownRankStride .sysAtomicZero Bool.false g := by
      have : 1 * ownRankStride .sysAtomicZero Bool.false g < K * ownRankStride .sysAtomicZero Bool.false g :=
        Nat.mul_lt_mul_of_pos_right (by omega) (ownRankStride_pos _ _ _)
      dsimp only [pc_m]; omega
    have hpc_mod : pc_m % ownRankStride .sysAtomicZero Bool.false g = pc_m := Nat.mod_eq_of_lt (by omega)
    set tm : Fin g.localWorldSize := ⟨m, hm_lt⟩
    have hseg_m : (l.program (ctaAgent r)).segment pc_m = idleSeg (ctaAgent r) := by
      rw [hprog_r]; unfold rankProgramOwnRank; simp [hpc_lt, hpc_mod, zeroSteps, pc_m]
      intro h; omega
    have hnext_m : ∀ mem, ((l.program (ctaAgent r)).next pc_m mem).cursor =
        some (.waiting (sendCasHead g r tm) (sendCasTail g r tm) (fun _ => pc_m + 1)) := fun mem => by
      rw [hprog_r]; unfold rankProgramOwnRank; dsimp only
      rw [if_pos hpc_lt]
      simp only [zeroSteps]
      rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_pos (by omega)]
      simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq]
      refine ⟨?_, ?_, trivial⟩
      · congr 1; exact Fin.ext (by simp [tm, hpc_mod, pc_m])
      · congr 1; exact Fin.ext (by simp [tm, hpc_mod, pc_m])
    have hs1 : step l c1 (.agent (ctaAgent r))
        { mem := c1.mem
          history := c1.history ++ [.segment (ctaAgent r) ∅ ∅]
          pending := c1.pending
          pc := Function.update c1.pc (ctaAgent r)
            (some (.waiting (sendCasHead g r tm) (sendCasTail g r tm) (fun _ => pc_m + 1))) } := by
      have hst := step.segment (l := l) (s := c1) (a := ctaAgent r) (pc := pc_m)
        (seg := idleSeg (ctaAgent r)) (mem := c1.mem)
        (by rw [hpc1, Function.update_self]) hseg_m.symm rfl
        (fun _ hp => by rcases hp with h | h <;> cases h) rfl
      simpa only [hnext_m, idleSeg] using hst
    set c2 : Config Nat := {
      mem := c1.mem
      history := c1.history ++ [.segment (ctaAgent r) ∅ ∅]
      pending := c1.pending
      pc := Function.update c1.pc (ctaAgent r)
        (some (.waiting (sendCasHead g r tm) (sendCasTail g r tm) (fun _ => pc_m + 1))) }
    have hno2 : ∀ o ∈ c2.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
      intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hno1 o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    have hread0 : (c2.mem.cell (g.flagCell (g.peerOf r tm) (g.localRankOf r))).readAs .nat = some 0 := by
      have hne_prev : ∀ t : Fin g.localWorldSize, t.val < m →
          g.flagCell (g.peerOf r tm) (g.localRankOf r) ≠ g.flagCell (g.peerOf r t) (g.localRankOf r) := by
        intro t ht heq
        have hpeq := (g.flagCell_inj heq).1
        have hteq : tm = t := by
          have := congrArg g.localRankOf hpeq; simp [g.localRankOf_peerOf] at this; exact this
        have : tm.val = t.val := congrArg Fin.val hteq
        simp [tm] at this; omega
      dsimp only [c2]
      rw [hoth1 _ _ hne_prev, hfz0 tm (by simp [tm])]; rfl
    have hs2 : step l c2 (.agent (ctaAgent r))
        { mem := w.put c2.mem (g.flagCell (g.peerOf r tm) (g.localRankOf r)) (.of .nat 1)
          history := (c2.history ++ [.issued (ctaAgent r) (sendCasHead g r tm)]) ++
            [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (g.flagCell (g.peerOf r tm) (g.localRankOf r)),
              .set, 1, .atomic .sys .release⟩, .noValue⟩]
          pending := c2.pending
          pc := Function.update c2.pc (ctaAgent r) (some (.ready (pc_m + 1))) } := by
      have hst := step.fire (l := l) (s := c2) (a := ctaAgent r)
        (Function.update_self (ctaAgent r) _ c1.pc)
        (fun x hx => by
          simp only [sendCasHead, sendCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl <;> exact ctaAgent_within_self r)
        (.cons (fun _ _ _ hacc => by
            simp only [sendCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
          (fun _ p _ _ => not_inFlight_of_no_init hno2 p)
          (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend1] at ho <;> cases ho)
          (.wait _ _ _ _ _ 0 hread0 rfl)
          (.cons (fun _ _ _ hacc => by
              simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
              rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3ReuseOwnRankLaunch, d3Symm, D3Geom.flagCell])⟩)
            (fun _ p _ _ => not_inFlight_of_no_init (fun o ho a t hev => by
              rcases List.mem_append.mp ho with h | h
              · exact hno2 o h a t hev
              · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, sendCasHead] at hev) p)
            (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend1] at ho <;> cases ho)
            (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))
      simpa only [sendCasTail] using hst
    set c3 : Config Nat := {
      mem := w.put c2.mem (g.flagCell (g.peerOf r tm) (g.localRankOf r)) (.of .nat 1)
      history := (c2.history ++ [.issued (ctaAgent r) (sendCasHead g r tm)]) ++
        [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (g.flagCell (g.peerOf r tm) (g.localRankOf r)),
          .set, 1, .atomic .sys .release⟩, .noValue⟩]
      pending := c2.pending
      pc := Function.update c2.pc (ctaAgent r) (some (.ready (pc_m + 1))) }
    refine ⟨s1 ++ [.agent (ctaAgent r), .agent (ctaAgent r)], c3,
      run_append hr1 (.cons hs1 (.cons hs2 (.nil _))), ?_, hpend1, ?_, ?_, ?_, ?_⟩
    · funext a; simp only [c3, c2, hpc1]
      by_cases ha : a = ctaAgent r
      · subst ha; simp [pc_m, Nat.add_assoc]
      · simp [Function.update_of_ne ha]
    · intro o ho a t hev
      rcases List.mem_append.mp ho with h | h
      · rcases List.mem_append.mp h with h1 | h1
        · exact hno2 o h1 a t hev
        · simp only [List.mem_singleton] at h1; subst h1; simp [Occurrence.event?, sendCasHead] at hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    · have htr : c3.trace = (c1.trace ++ [(ctaAgent r, (sendCasHead g r tm).event)]) ++
          [(ctaAgent r, .bump ⟨.word (g.flagCell (g.peerOf r tm) (g.localRankOf r)), .set, 1, .atomic .sys .release⟩)] := by
        simp [c3, c2, Machine.trace, List.filterMap_append, Occurrence.event?, List.append_assoc, sendCasHead]
      rw [htr, counter_value_append_nonBump (by intro b hb; simp only [Event.bump?, Option.some.injEq] at hb; subst hb; intro h; cases h),
        counter_value_append_nonBump (by intro b hb; simp [sendCasHead, Event.bump?] at hb), hbar1]
    · intro t ht
      dsimp only [c3, c2]
      by_cases heq : t = tm
      · subst heq; exact w.read_same _ _ _
      · have hne : g.flagCell (g.peerOf r t) (g.localRankOf r) ≠ g.flagCell (g.peerOf r tm) (g.localRankOf r) := by
          intro h; apply heq
          have hpeq := (g.flagCell_inj h).1
          have := congrArg g.localRankOf hpeq; simp [g.localRankOf_peerOf] at this; exact this
        rw [w.read_other _ _ _ _ hne]
        exact hf1 t (by have : t.val ≠ m := fun hv => heq (Fin.ext hv); omega)
    · intro d lp hne_all
      dsimp only [c3, c2]
      rw [w.read_other _ _ _ _ (hne_all tm (by simp [tm]))]
      exact hoth1 d lp (fun t ht => hne_all t (by omega))

private structure NoClosePhase2Inv (g : D3Geom) (K : Nat) (w : CellWrites)
    (rs : List (Fin g.W)) (c : Config Nat) : Prop where
  pc_done : ∀ r ∈ rs, c.pc (ctaAgent r) = some (.ready (2 * g.localWorldSize + 2))
  pc_todo : ∀ r, r ∉ rs → c.pc (ctaAgent r) = some (.ready (g.localWorldSize + 1))
  pending_nil : c.pending = []
  no_init : ∀ o ∈ c.history, ∀ a t, o.event? ≠ some (a, .initiate t)
  bar_count : Counter.value
    (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w).initialCount
    c.trace peBarCounter = g.W
  flags_val : ∀ (d : Fin g.W) (lp : Fin g.localWorldSize),
    c.mem.cell (g.flagCell d lp) = if g.peerOf d lp ∈ rs then .of .nat 1 else .of .nat 0

private theorem noClose_phase2_prefix {g : D3Geom} {K : Nat} (hK : 2 ≤ K) {w : CellWrites}
    {c_init : Config Nat}
    (hinv0 : NoClosePhase1Inv g K w (List.finRange g.W) c_init)
    (rs : List (Fin g.W)) (hnodup : rs.Nodup) :
    ∃ sched c,
      Run (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w) c_init sched c ∧
      NoClosePhase2Inv g K w rs c := by
  set l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
  have hS : ownRankStride .sysAtomicZero Bool.false g = 3 * g.localWorldSize + 3 := by
    unfold ownRankStride zeroSteps; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  induction rs with
  | nil =>
    refine ⟨[], c_init, .nil _, {
      pc_done := fun _ h => nomatch h
      pc_todo := fun r _ => hinv0.pc_done r (List.mem_finRange r)
      pending_nil := hinv0.pending_nil
      no_init := hinv0.no_init
      bar_count := by rw [hinv0.bar_count, List.length_finRange]
      flags_val := fun d lp => by simp [hinv0.flags_zero d (List.mem_finRange d) lp]
    }⟩
  | cons r tl ih =>
    obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨s1, c1, hr1, hinv1⟩ := ih hnd
    set pcW := g.localWorldSize + 1
    have hpcW_lt : pcW < K * ownRankStride .sysAtomicZero Bool.false g := by
      have : 1 * ownRankStride .sysAtomicZero Bool.false g < K * ownRankStride .sysAtomicZero Bool.false g :=
        Nat.mul_lt_mul_of_pos_right (by omega) (ownRankStride_pos _ _ _)
      dsimp only [pcW]; omega
    have hpcW_mod : pcW % ownRankStride .sysAtomicZero Bool.false g = pcW := Nat.mod_eq_of_lt (by omega)
    have hpcW_div : pcW / ownRankStride .sysAtomicZero Bool.false g = 0 := Nat.div_eq_of_lt (by omega)
    have hprog_r : l.program (ctaAgent r) = rankProgramOwnRank .sysAtomicZero Bool.false g K r :=
      d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w r
    have hsegW : (l.program (ctaAgent r)).segment pcW = idleSeg (ctaAgent r) := by
      rw [hprog_r]; unfold rankProgramOwnRank; simp [hpcW_lt, hpcW_mod, zeroSteps, pcW]; omega
    have hnextW : ∀ mem, ((l.program (ctaAgent r)).next pcW mem).cursor =
        some (.waiting ⟨ctaAgent r, peWaitEv (1 * g.W), .noValue⟩ [] (fun _ => g.localWorldSize + 2)) := fun mem => by
      rw [hprog_r]; unfold rankProgramOwnRank; simp [hpcW_lt, hpcW_mod, hpcW_div, zeroSteps, pcW, Next.cursor]
    have hsA : step l c1 (.agent (ctaAgent r))
        { mem := c1.mem
          history := c1.history ++ [.segment (ctaAgent r) ∅ ∅]
          pending := c1.pending
          pc := Function.update c1.pc (ctaAgent r)
            (some (.waiting ⟨ctaAgent r, peWaitEv (1 * g.W), .noValue⟩ [] (fun _ => g.localWorldSize + 2))) } := by
      have hst := step.segment (l := l) (s := c1) (a := ctaAgent r) (pc := pcW)
        (seg := idleSeg (ctaAgent r)) (mem := c1.mem)
        (hinv1.pc_todo r hnot) hsegW.symm rfl
        (fun _ hp => by rcases hp with h | h <;> cases h) rfl
      simpa only [hnextW, idleSeg] using hst
    set c2 : Config Nat := {
      mem := c1.mem
      history := c1.history ++ [.segment (ctaAgent r) ∅ ∅]
      pending := c1.pending
      pc := Function.update c1.pc (ctaAgent r)
        (some (.waiting ⟨ctaAgent r, peWaitEv (1 * g.W), .noValue⟩ [] (fun _ => g.localWorldSize + 2))) }
    have hno2 : ∀ o ∈ c2.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
      intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hinv1.no_init o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    have hbar2 : Counter.value l.initialCount c2.trace peBarCounter = g.W := by
      have : c2.trace = c1.trace := by simp [c2, Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [this, hinv1.bar_count]
    have hsB : step l c2 (.agent (ctaAgent r))
        { mem := c2.mem
          history := c2.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv (1 * g.W), .noValue⟩]
          pending := c2.pending
          pc := Function.update c2.pc (ctaAgent r) (some (.ready (g.localWorldSize + 2))) } :=
      step.fire (Function.update_self (ctaAgent r) _ c1.pc)
        (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self r)
        (.cons (fun _ _ _ hacc => by simp [Event.accesses, peBarCounter] at hacc)
          (fun _ p _ _ => not_inFlight_of_no_init hno2 p)
          (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hinv1.pending_nil] at ho <;> cases ho)
          (.wait _ _ _ _ _ g.W (by simp [Machine.count?, peBarCounter]; exact hbar2) (by simp [Cmp.holds])) (.nil _))
    set c3 : Config Nat := {
      mem := c2.mem
      history := c2.history ++ [.issued (ctaAgent r) ⟨ctaAgent r, peWaitEv (1 * g.W), .noValue⟩]
      pending := c2.pending
      pc := Function.update c2.pc (ctaAgent r) (some (.ready (g.localWorldSize + 2))) }
    have hno3 : ∀ o ∈ c3.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
      intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hno2 o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, peWaitEv] at hev
    have hbar3 : Counter.value l.initialCount c3.trace peBarCounter = g.W := by
      have : c3.trace = c2.trace ++ [(ctaAgent r, peWaitEv (1 * g.W))] := by
        simp [c3, Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [this, counter_value_append_nonBump (by intro b hb; simp [peWaitEv, Event.bump?] at hb), hbar2]
    obtain ⟨s2, c4, hr2, hpc4, hpend4, hno4, hbar4, hf4, hoth4⟩ :=
      noClose_send_loop hK (r := r) (Nat.le_refl g.localWorldSize) (c0 := c3)
        (by simp [c3]) hinv1.pending_nil hno3
        (fun t _ => by
          dsimp only [c3, c2]
          rw [hinv1.flags_val, g.peerOf_localRankOf_symm, if_neg hnot])
    refine ⟨s1 ++ [.agent (ctaAgent r), .agent (ctaAgent r)] ++ s2, c4,
      run_append (run_append hr1 (.cons hsA (.cons hsB (.nil _)))) hr2, ?_⟩
    refine {
      pc_done := fun q hq => by
        rcases List.mem_cons.mp hq with rfl | hq'
        · rw [hpc4, Function.update_self]; congr 2; omega
        · have hne : ctaAgent q ≠ ctaAgent r := fun h => hnot (ctaAgent_inj h ▸ hq')
          rw [hpc4, Function.update_of_ne hne]; simp only [c3, c2]; rw [Function.update_of_ne hne, Function.update_of_ne hne]
          exact hinv1.pc_done q hq'
      pc_todo := fun q hq => by
        have hne : ctaAgent q ≠ ctaAgent r := fun h => hq (List.mem_cons_self .. |> fun hm => ctaAgent_inj h ▸ hm)
        have hq' : q ∉ tl := fun hm => hq (List.mem_cons_of_mem _ hm)
        rw [hpc4, Function.update_of_ne hne]; simp only [c3, c2]; rw [Function.update_of_ne hne, Function.update_of_ne hne]
        exact hinv1.pc_todo q hq'
      pending_nil := hpend4
      no_init := hno4
      bar_count := by rw [hbar4, hbar3]
      flags_val := fun d lp => by
        by_cases hpr : g.peerOf d lp = r
        · have hlp_eq : lp = g.localRankOf r := by
            have := congrArg g.localRankOf hpr; rw [g.localRankOf_peerOf] at this; exact this
          have hd_eq : d = g.peerOf r (g.localRankOf d) := by
            rw [← hpr, g.peerOf_localRankOf_symm]
          rw [if_pos (by rw [hpr]; exact List.mem_cons_self ..)]
          rw [hd_eq, hlp_eq]
          exact hf4 (g.localRankOf d) (g.localRankOf d).isLt
        · have hne_all : ∀ t : Fin g.localWorldSize, t.val < g.localWorldSize →
              g.flagCell d lp ≠ g.flagCell (g.peerOf r t) (g.localRankOf r) := by
            intro t _ heq
            obtain ⟨hd_eq, hlp_eq⟩ := g.flagCell_inj heq
            apply hpr; rw [hd_eq, hlp_eq, g.peerOf_localRankOf_symm]
          rw [hoth4 d lp hne_all]
          change c1.mem.cell (g.flagCell d lp) = _
          rw [hinv1.flags_val d lp]
          simp [hpr]
    }

private theorem noClose_recv_loop {g : D3Geom} {K : Nat} (hK : 2 ≤ K) {w : CellWrites}
    {r : Fin g.W} {n : Nat} (hn : n ≤ g.localWorldSize) {c0 : Config Nat}
    (hpc0 : c0.pc (ctaAgent r) = some (.ready (2 * g.localWorldSize + 2)))
    (hpend0 : c0.pending = [])
    (hno0 : ∀ o ∈ c0.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hf1_0 : ∀ lp : Fin g.localWorldSize, lp.val < n → c0.mem.cell (g.flagCell r lp) = .of .nat 1) :
    ∃ sched c,
      Run (d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w) c0 sched c ∧
      c.pc = Function.update c0.pc (ctaAgent r) (some (.ready (2 * g.localWorldSize + 2 + n))) ∧
      c.pending = [] ∧
      (∀ o ∈ c.history, ∀ a t, o.event? ≠ some (a, .initiate t)) ∧
      (∀ lp : Fin g.localWorldSize, n ≤ lp.val →
        c.mem.cell (g.flagCell r lp) = c0.mem.cell (g.flagCell r lp)) ∧
      (∀ q : Fin g.W, q ≠ r → ∀ lp : Fin g.localWorldSize,
        c.mem.cell (g.flagCell q lp) = c0.mem.cell (g.flagCell q lp)) := by
  set l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
  have hS : ownRankStride .sysAtomicZero Bool.false g = 3 * g.localWorldSize + 3 := by
    unfold ownRankStride zeroSteps; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  have hprog_r : l.program (ctaAgent r) = rankProgramOwnRank .sysAtomicZero Bool.false g K r :=
    d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w r
  induction n with
  | zero =>
    refine ⟨[], c0, .nil _, ?_, hpend0, hno0, fun _ _ => rfl, fun _ _ _ => rfl⟩
    funext a; by_cases ha : a = ctaAgent r
    · subst ha; rw [Function.update_self, hpc0]
    · rw [Function.update_of_ne ha]
  | succ m ih =>
    obtain ⟨s1, c1, hr1, hpc1, hpend1, hno1, hrem1, hoth1⟩ :=
      ih (by omega) (fun lp hlp => hf1_0 lp (by omega))
    set pc_m := 2 * g.localWorldSize + 2 + m
    have hm_lt : m < g.localWorldSize := by omega
    have hpc_lt : pc_m < K * ownRankStride .sysAtomicZero Bool.false g := by
      have : 1 * ownRankStride .sysAtomicZero Bool.false g < K * ownRankStride .sysAtomicZero Bool.false g :=
        Nat.mul_lt_mul_of_pos_right (by omega) (ownRankStride_pos _ _ _)
      dsimp only [pc_m]; omega
    have hpc_mod : pc_m % ownRankStride .sysAtomicZero Bool.false g = pc_m := Nat.mod_eq_of_lt (by omega)
    set lp_m : Fin g.localWorldSize := ⟨m, hm_lt⟩
    have hseg_m : (l.program (ctaAgent r)).segment pc_m = idleSeg (ctaAgent r) := by
      rw [hprog_r]; unfold rankProgramOwnRank; simp [hpc_lt, hpc_mod, zeroSteps, pc_m]
      intro h; omega
    have hnext_m : ∀ mem, ((l.program (ctaAgent r)).next pc_m mem).cursor =
        some (.waiting (recvCasHead g r lp_m) (recvCasTail g r lp_m) (fun _ => pc_m + 1)) := fun mem => by
      rw [hprog_r]; unfold rankProgramOwnRank; dsimp only
      rw [if_pos hpc_lt]
      simp only [zeroSteps]
      rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_pos (by omega)]
      simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq]
      refine ⟨?_, ?_, trivial⟩
      · congr 1; exact Fin.ext (by simp [lp_m, hpc_mod, pc_m]; omega)
      · congr 1; exact Fin.ext (by simp [lp_m, hpc_mod, pc_m]; omega)
    have hs1 : step l c1 (.agent (ctaAgent r))
        { mem := c1.mem
          history := c1.history ++ [.segment (ctaAgent r) ∅ ∅]
          pending := c1.pending
          pc := Function.update c1.pc (ctaAgent r)
            (some (.waiting (recvCasHead g r lp_m) (recvCasTail g r lp_m) (fun _ => pc_m + 1))) } := by
      have hst := step.segment (l := l) (s := c1) (a := ctaAgent r) (pc := pc_m)
        (seg := idleSeg (ctaAgent r)) (mem := c1.mem)
        (by rw [hpc1, Function.update_self]) hseg_m.symm rfl
        (fun _ hp => by rcases hp with h | h <;> cases h) rfl
      simpa only [hnext_m, idleSeg] using hst
    set c2 : Config Nat := {
      mem := c1.mem
      history := c1.history ++ [.segment (ctaAgent r) ∅ ∅]
      pending := c1.pending
      pc := Function.update c1.pc (ctaAgent r)
        (some (.waiting (recvCasHead g r lp_m) (recvCasTail g r lp_m) (fun _ => pc_m + 1))) }
    have hno2 : ∀ o ∈ c2.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
      intro o ho a t hev; rcases List.mem_append.mp ho with h | h
      · exact hno1 o h a t hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    have hread1 : (c2.mem.cell (g.flagCell r lp_m)).readAs .nat = some 1 := by
      dsimp only [c2]
      rw [hrem1 lp_m (by simp [lp_m]), hf1_0 lp_m (by simp [lp_m])]; rfl
    have hs2 : step l c2 (.agent (ctaAgent r))
        { mem := w.put c2.mem (g.flagCell r lp_m) (.of .nat 0)
          history := (c2.history ++ [.issued (ctaAgent r) (recvCasHead g r lp_m)]) ++
            [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (g.flagCell r lp_m),
              .set, 0, .atomic .sys .relaxed⟩, .noValue⟩]
          pending := c2.pending
          pc := Function.update c2.pc (ctaAgent r) (some (.ready (pc_m + 1))) } := by
      have hst := step.fire (l := l) (s := c2) (a := ctaAgent r)
        (Function.update_self (ctaAgent r) _ c1.pc)
        (fun x hx => by
          simp only [recvCasHead, recvCasTail, List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl <;> exact ctaAgent_within_self r)
        (.cons (fun _ _ _ hacc => by
            simp only [recvCasHead, Event.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
          (fun _ p _ _ => not_inFlight_of_no_init hno2 p)
          (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend1] at ho <;> cases ho)
          (.wait _ _ _ _ _ 1 hread1 rfl)
          (.cons (fun _ _ _ hacc => by
              simp only [Event.accesses, Bump.accesses, List.mem_cons, List.not_mem_nil, or_false] at hacc
              rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
            (fun _ p _ _ => not_inFlight_of_no_init (fun o ho a t hev => by
              rcases List.mem_append.mp ho with h | h
              · exact hno2 o h a t hev
              · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, recvCasHead] at hev) p)
            (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend1] at ho <;> cases ho)
            (.bump _ _ 0 (fun h => nomatch h)) (.nil _)))
      simpa only [recvCasTail] using hst
    set c3 : Config Nat := {
      mem := w.put c2.mem (g.flagCell r lp_m) (.of .nat 0)
      history := (c2.history ++ [.issued (ctaAgent r) (recvCasHead g r lp_m)]) ++
        [.issued (ctaAgent r) ⟨ctaAgent r, .bump ⟨.word (g.flagCell r lp_m),
          .set, 0, .atomic .sys .relaxed⟩, .noValue⟩]
      pending := c2.pending
      pc := Function.update c2.pc (ctaAgent r) (some (.ready (pc_m + 1))) }
    refine ⟨s1 ++ [.agent (ctaAgent r), .agent (ctaAgent r)], c3,
      run_append hr1 (.cons hs1 (.cons hs2 (.nil _))), ?_, hpend1, ?_, ?_, ?_⟩
    · funext a; simp only [c3, c2, hpc1]
      by_cases ha : a = ctaAgent r
      · subst ha; simp [pc_m, Nat.add_assoc]
      · simp [Function.update_of_ne ha]
    · intro o ho a t hev
      rcases List.mem_append.mp ho with h | h
      · rcases List.mem_append.mp h with h1 | h1
        · exact hno2 o h1 a t hev
        · simp only [List.mem_singleton] at h1; subst h1; simp [Occurrence.event?, recvCasHead] at hev
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
    · intro lp hlp
      dsimp only [c3, c2]
      have hne : g.flagCell r lp ≠ g.flagCell r lp_m := fun h => by
        have := congrArg Fin.val (g.flagCell_inj h).2; simp [lp_m] at this; omega
      rw [w.read_other _ _ _ _ hne]; exact hrem1 lp (by omega)
    · intro q hqr lp
      dsimp only [c3, c2]
      have hne : g.flagCell q lp ≠ g.flagCell r lp_m := fun h => hqr (g.flagCell_inj h).1
      rw [w.read_other _ _ _ _ hne]; exact hoth1 q hqr lp

/-- Negative Control 3 (strictly at `reach = .ownRank`): dropping L310 (`withCloseBar = false`)
causes an explicit signed `DataRace` on reused `payloadCell d` between launch 0's `postRead`
by same-node peer `s ≠ d` and launch 1's `preWrite` by owner `d`, proving L310's `.ownRank`
`RoundEdge` is load-bearing. -/
theorem noCloseBar_ownRank_payload_race (g : D3Geom) (hL : 2 ≤ g.localWorldSize)
    (K : Nat) (hK : 2 ≤ K) (w : CellWrites) (σ : DistState) :
    let l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
    let d : Fin g.W := ⟨0, by have := g.W_pos; omega⟩
    (∃ sched f i j x y,
      Run l (l.initial σ) sched f ∧
      i < j ∧ f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access (payloadCell d) .load .plain ∧
      y.access (payloadCell d) .store .plain ∧
      ¬ Mode.AtomicFor x.owner y.owner .plain .plain ∧
      ¬ HB l f.history (payloadCell d) i j ∧
      DataRace l f.history) ∧
    ¬ DRF l σ ∧ ¬ Safe l σ ∧ ∀ Post, ¬ ImplementsAll l σ Post := by
  dsimp only
  set l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank g K w
  set d : Fin g.W := ⟨0, by have := g.W_pos; omega⟩
  set s : Fin g.W := ⟨1, by unfold D3Geom.W; have := g.nnodes_pos; nlinarith⟩
  have hsd_ne : s ≠ d := fun h => by have := congrArg Fin.val h; simp [s, d] at this
  have hS : ownRankStride .sysAtomicZero Bool.false g = 3 * g.localWorldSize + 3 := by
    unfold ownRankStride zeroSteps; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  set S := ownRankStride .sysAtomicZero Bool.false g
  set pcPost := 3 * g.localWorldSize + 2
  have hpcPost_lt : pcPost < K * S := by
    have : 1 * S < K * S := Nat.mul_lt_mul_of_pos_right (by omega) (ownRankStride_pos _ _ _)
    dsimp only [pcPost, S] at *; omega
  have hpcPost_mod : pcPost % S = pcPost := Nat.mod_eq_of_lt (by omega)
  have hpcPost_div : pcPost / S = 0 := Nat.div_eq_of_lt (by omega)
  have hS_lt : S < K * S := by
    have : 1 * S < K * S := Nat.mul_lt_mul_of_pos_right (by omega) (ownRankStride_pos _ _ _)
    simpa using this
  have hS_mod : S % S = 0 := Nat.mod_self S
  have hS_div : S / S = 1 := Nat.div_self (ownRankStride_pos _ _ _)
  have hprog_d : l.program (ctaAgent d) = rankProgramOwnRank .sysAtomicZero Bool.false g K d :=
    d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w d
  have hprog_s : l.program (ctaAgent s) = rankProgramOwnRank .sysAtomicZero Bool.false g K s :=
    d3ReuseOwnRankLaunch_program_rank .sysAtomicZero Bool.false .ownRank g K w s
  -- Phase 1: all ranks run PC 0 .. L (zeroFlags + openArr)
  obtain ⟨sched1, c1, hr1, hinv1⟩ := noClose_phase1_prefix (g := g) (w := w) (σ := σ) hK
    (List.finRange g.W) (List.nodup_finRange g.W)
  -- Phase 2: all ranks run PC L+1 .. 2L+1 (openWait + sendCas) → all flags = 1
  obtain ⟨sched2, c2, hr2, hinv2⟩ := noClose_phase2_prefix hK hinv1
    (List.finRange g.W) (List.nodup_finRange g.W)
  -- Phase 3a: d runs recvCas 0 .. L-1 → d at PC 3L+2 = pcPost
  obtain ⟨sched3, c3, hr3, hpc3, hpend3, hno3, _, hoth3⟩ :=
    noClose_recv_loop (w := w) hK (Nat.le_refl g.localWorldSize)
      (hinv2.pc_done d (List.mem_finRange d)) hinv2.pending_nil hinv2.no_init
      (fun lp _ => by rw [hinv2.flags_val, if_pos (List.mem_finRange _)])
  have hpc3_d : c3.pc (ctaAgent d) = some (.ready pcPost) := by
    rw [hpc3, Function.update_self]; congr 2; omega
  have hpc3_s : c3.pc (ctaAgent s) = some (.ready (2 * g.localWorldSize + 2)) := by
    rw [hpc3, Function.update_of_ne (mt ctaAgent_inj hsd_ne)]
    exact hinv2.pc_done s (List.mem_finRange s)
  -- Phase 3b: d executes postRead (PC pcPost) and fires .fence .plain → d at PC S (Launch 1 preWrite!)
  have hsegPost_d : (l.program (ctaAgent d)).segment pcPost = readPeersPayloadSeg g d 0 := by
    rw [hprog_d]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hpcPost_lt, hpcPost_mod, hpcPost_div]
    simp only [zeroSteps, pcPost]
    rw [if_neg (by omega), if_neg (by simp), if_pos (by omega)]
  have hnextPost_d : ∀ mem, ((l.program (ctaAgent d)).next pcPost mem).cursor =
      some (.waiting ⟨ctaAgent d, .fence .plain, .noValue⟩ [] (fun _ => S)) := fun mem => by
    rw [hprog_d]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hpcPost_lt]
    have hmod_d : pcPost % ownRankStride .sysAtomicZero Bool.false g = pcPost := hpcPost_mod
    simp only [zeroSteps, Bool.false_eq_true, ↓reduceIte, hmod_d]
    rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_neg (by omega),
      dif_neg (by omega), if_pos (by omega)]
    simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq]
    exact ⟨trivial, trivial, funext fun _ => by omega⟩
  set mem4 := plainWriteState d "obs"
    (fun off => decide (0 * g.localWorldSize ≤ off ∧ off < (0 + 1) * g.localWorldSize))
    (fun st off => if h : off - 0 * g.localWorldSize < g.localWorldSize then
      st.cell (payloadCell (g.peerOf d ⟨off - 0 * g.localWorldSize, h⟩)) else .of .nat 0) c3.mem
  have hsD1 : step l c3 (.agent (ctaAgent d))
      { mem := mem4
        history := c3.history ++ [.segment (ctaAgent d) (peerPayloadReadSet g d) (obsWriteSet g d 0)]
        pending := c3.pending
        pc := Function.update c3.pc (ctaAgent d)
          (some (.waiting ⟨ctaAgent d, .fence .plain, .noValue⟩ [] (fun _ => S))) } := by
    have hst := step.segment (l := l) (s := c3) (a := ctaAgent d) (pc := pcPost)
      (seg := readPeersPayloadSeg g d 0) (mem := mem4) hpc3_d hsegPost_d.symm rfl
      (fun p hp => ⟨by
        rcases hp with ⟨t, rfl⟩ | h
        · exact ⟨trivial, Or.inr (by simp [l, d3ReuseOwnRankLaunch, d3Symm, payloadCell])⟩
        · change p.space = .global d.val ∧ _ at h
          exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩,
        not_inFlight_of_no_init hno3 p⟩) rfl
    simpa only [hnextPost_d, readPeersPayloadSeg, plainWriteSeg, peerPayloadReadSet, obsWriteSet] using hst
  set c4 : Config Nat := {
    mem := mem4
    history := c3.history ++ [.segment (ctaAgent d) (peerPayloadReadSet g d) (obsWriteSet g d 0)]
    pending := c3.pending
    pc := Function.update c3.pc (ctaAgent d)
      (some (.waiting ⟨ctaAgent d, .fence .plain, .noValue⟩ [] (fun _ => S))) }
  have hno4 : ∀ o ∈ c4.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
    intro o ho a t hev; rcases List.mem_append.mp ho with h | h
    · exact hno3 o h a t hev
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
  have hsD2 : step l c4 (.agent (ctaAgent d))
      { mem := c4.mem
        history := c4.history ++ [.issued (ctaAgent d) ⟨ctaAgent d, .fence .plain, .noValue⟩]
        pending := c4.pending
        pc := Function.update c4.pc (ctaAgent d) (some (.ready S)) } :=
    step.fire (Function.update_self (ctaAgent d) _ c3.pc)
      (fun x hx => by simp at hx; subst hx; exact ctaAgent_within_self d)
      (.cons (fun _ _ _ hacc => by simp [Event.accesses] at hacc)
        (fun _ p _ _ => not_inFlight_of_no_init hno4 p)
        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hpend3] at ho <;> cases ho)
        (.fence _ _) (.nil _))
  set c5 : Config Nat := {
    mem := c4.mem
    history := c4.history ++ [.issued (ctaAgent d) ⟨ctaAgent d, .fence .plain, .noValue⟩]
    pending := c4.pending
    pc := Function.update c4.pc (ctaAgent d) (some (.ready S)) }
  have hno5 : ∀ o ∈ c5.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
    intro o ho a t hev; rcases List.mem_append.mp ho with h | h
    · exact hno4 o h a t hev
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
  -- Phase 4: s runs recvCas 0 .. L-1 → s at PC pcPost
  have hpc5_s : c5.pc (ctaAgent s) = some (.ready (2 * g.localWorldSize + 2)) := by
    simp [c5, c4, Function.update_of_ne (mt ctaAgent_inj hsd_ne), hpc3_s]
  have hs_flags1 : ∀ lp : Fin g.localWorldSize, lp.val < g.localWorldSize →
      c5.mem.cell (g.flagCell s lp) = .of .nat 1 := fun lp _ => by
    dsimp only [c5, c4, mem4]
    rw [plainWriteState_cell d plainRegion_obs, if_neg (by simp [D3Geom.flagCell]),
      hoth3 s hsd_ne lp, hinv2.flags_val, if_pos (List.mem_finRange _)]
  obtain ⟨sched4, c6, hr4, hpc6, hpend6, hno6, _, _⟩ :=
    noClose_recv_loop (w := w) hK (Nat.le_refl g.localWorldSize) hpc5_s hpend3 hno5 hs_flags1
  have hpc6_s : c6.pc (ctaAgent s) = some (.ready pcPost) := by
    rw [hpc6, Function.update_self]; congr 2; omega
  have hpc6_d : c6.pc (ctaAgent d) = some (.ready S) := by
    rw [hpc6, Function.update_of_ne (mt ctaAgent_inj hsd_ne.symm)]
    simp [c5]
  -- Phase 5a: s execs Launch 0 postRead (reads payloadCell d!) at index i = c6.history.length
  have hsegPost_s : (l.program (ctaAgent s)).segment pcPost = readPeersPayloadSeg g s 0 := by
    rw [hprog_s]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hpcPost_lt, hpcPost_mod, hpcPost_div]
    simp only [zeroSteps, pcPost]
    rw [if_neg (by omega), if_neg (by simp), if_pos (by omega)]
  have hnextPost_s : ∀ mem, ((l.program (ctaAgent s)).next pcPost mem).cursor =
      some (.waiting ⟨ctaAgent s, .fence .plain, .noValue⟩ [] (fun _ => S)) := fun mem => by
    rw [hprog_s]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hpcPost_lt]
    have hmod_s : pcPost % ownRankStride .sysAtomicZero Bool.false g = pcPost := hpcPost_mod
    simp only [zeroSteps, Bool.false_eq_true, ↓reduceIte, hmod_s]
    rw [dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_neg (by omega),
      dif_neg (by omega), if_pos (by omega)]
    simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq]
    exact ⟨trivial, trivial, funext fun _ => by omega⟩
  set mem7 := plainWriteState s "obs"
    (fun off => decide (0 * g.localWorldSize ≤ off ∧ off < (0 + 1) * g.localWorldSize))
    (fun st off => if h : off - 0 * g.localWorldSize < g.localWorldSize then
      st.cell (payloadCell (g.peerOf s ⟨off - 0 * g.localWorldSize, h⟩)) else .of .nat 0) c6.mem
  have hsS : step l c6 (.agent (ctaAgent s))
      { mem := mem7
        history := c6.history ++ [.segment (ctaAgent s) (peerPayloadReadSet g s) (obsWriteSet g s 0)]
        pending := c6.pending
        pc := Function.update c6.pc (ctaAgent s)
          (some (.waiting ⟨ctaAgent s, .fence .plain, .noValue⟩ [] (fun _ => S))) } := by
    have hst := step.segment (l := l) (s := c6) (a := ctaAgent s) (pc := pcPost)
      (seg := readPeersPayloadSeg g s 0) (mem := mem7) hpc6_s hsegPost_s.symm rfl
      (fun p hp => ⟨by
        rcases hp with ⟨t, rfl⟩ | h
        · exact ⟨trivial, Or.inr (by simp [l, d3ReuseOwnRankLaunch, d3Symm, payloadCell])⟩
        · change p.space = .global s.val ∧ _ at h
          exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩,
        not_inFlight_of_no_init hno6 p⟩) rfl
    simpa only [hnextPost_s, readPeersPayloadSeg, plainWriteSeg, peerPayloadReadSet, obsWriteSet] using hst
  set c7 : Config Nat := {
    mem := mem7
    history := c6.history ++ [.segment (ctaAgent s) (peerPayloadReadSet g s) (obsWriteSet g s 0)]
    pending := c6.pending
    pc := Function.update c6.pc (ctaAgent s)
      (some (.waiting ⟨ctaAgent s, .fence .plain, .noValue⟩ [] (fun _ => S))) }
  have hno7 : ∀ o ∈ c7.history, ∀ a t, o.event? ≠ some (a, .initiate t) := by
    intro o ho a t hev; rcases List.mem_append.mp ho with h | h
    · exact hno6 o h a t hev
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?] at hev
  -- Phase 5b: IMMEDIATELY d execs Launch 1 preWrite (writes payloadCell d!) at index j = i + 1!
  have hpc7_d : c7.pc (ctaAgent d) = some (.ready S) := by
    simp [c7, Function.update_of_ne (mt ctaAgent_inj hsd_ne.symm), hpc6_d]
  have hsegPre_d : (l.program (ctaAgent d)).segment S = writePayloadSeg g d 1 := by
    rw [hprog_d]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hS_lt, if_pos hS_mod, hS_div]
  set t0 : Fin g.localWorldSize := ⟨0, by omega⟩
  have hnextPre_d : ∀ mem, ((l.program (ctaAgent d)).next S mem).cursor =
      some (.waiting (sysZeroEm g d t0) [] (fun _ => S + 1)) := fun mem => by
    rw [hprog_d]; unfold rankProgramOwnRank; dsimp only
    rw [if_pos hS_lt]
    have hmod0 : S % ownRankStride .sysAtomicZero Bool.false g = 0 := hS_mod
    simp only [zeroSteps, hmod0]
    rw [dif_pos (by omega)]
    simp only [Next.cursor, t0]
  set mem8 := plainWriteState d "payload" (fun off => decide (off = 0))
    (fun _ _ => .of .nat (g.payloadVal d 1)) c7.mem
  have hsD3 : step l c7 (.agent (ctaAgent d))
      { mem := mem8
        history := c7.history ++ [.segment (ctaAgent d) ∅ (payloadWriteSet d)]
        pending := c7.pending
        pc := Function.update c7.pc (ctaAgent d)
          (some (.waiting (sysZeroEm g d t0) [] (fun _ => S + 1))) } := by
    have hst := step.segment (l := l) (s := c7) (a := ctaAgent d) (pc := S)
      (seg := writePayloadSeg g d 1) (mem := mem8) hpc7_d hsegPre_d.symm rfl
      (fun p hp => ⟨by
        rcases hp with h | h
        · cases h
        · change p.space = .global d.val ∧ _ at h
          exact ⟨by rw [h.1]; trivial, by rw [h.1]; exact Or.inl rfl⟩,
        not_inFlight_of_no_init hno7 p⟩) rfl
    simpa only [hnextPre_d, writePayloadSeg, plainWriteSeg, payloadWriteSet] using hst
  set f : Config Nat := {
    mem := mem8
    history := c7.history ++ [.segment (ctaAgent d) ∅ (payloadWriteSet d)]
    pending := c7.pending
    pc := Function.update c7.pc (ctaAgent d)
      (some (.waiting (sysZeroEm g d t0) [] (fun _ => S + 1))) }
  have hrun_f : Run l (l.initial σ)
      ((((sched1 ++ sched2) ++ sched3) ++ [.agent (ctaAgent d), .agent (ctaAgent d)]) ++
        sched4 ++ [.agent (ctaAgent s), .agent (ctaAgent d)]) f :=
    run_append (run_append (run_append (run_append (run_append hr1 hr2) hr3)
      (.cons hsD1 (.cons hsD2 (.nil _)))) hr4) (.cons hsS (.cons hsD3 (.nil _)))
  set i := c6.history.length
  set j := i + 1
  have hij : i < j := Nat.lt_succ_self i
  have hfi : f.history[i]? = some (Occurrence.segment (ctaAgent s) (peerPayloadReadSet g s) (obsWriteSet g s 0)) := by
    simp only [f, c7, i]
    rw [List.getElem?_append_left (by simp), List.getElem?_append_right (Nat.le_refl _)]
    simp
  have hfj : f.history[j]? = some (Occurrence.segment (ctaAgent d) ∅ (payloadWriteSet d)) := by
    have hlen7 : c7.history.length = j := by simp [c7, i, j]
    simp only [f]
    rw [← hlen7, List.getElem?_append_right (Nat.le_refl _)]
    simp
  have hno_hb : ¬ HB l f.history (payloadCell d) i j := by
    intro hhb
    have hdir := hb_succ_is_direct hhb
    obtain ⟨x, y, hx, hy, _, hcases⟩ := hdir
    rw [hfi] at hx; rw [hfj] at hy; cases hx; cases hy
    rcases hcases with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨_, _, _, _, hex, _⟩ |
        hcnt | hbarc | hqce
    · simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
      exact hsd_ne (ctaAgent_inj (hpx.trans hpy.symm))
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
      rw [hfi] at hsrc; simp [Occurrence.event?] at hsrc
    · cases hdel
    · simp [Occurrence.event?] at hex
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hcnt
      rw [hfi] at hsrc; simp [Occurrence.event?] at hsrc
    · obtain ⟨_, _, _, hdel⟩ := hbarc.delivered
      rw [hfi] at hdel; cases hdel
    · obtain ⟨_, _, _, hdel⟩ := hqce.delivered
      rw [hfi] at hdel; cases hdel
  have hpeer_s0 : g.peerOf s t0 = d := by
    apply Fin.ext
    simp only [D3Geom.peerOf, D3Geom.nodeOf, s, t0, d]
    have hdiv : 1 / g.localWorldSize = 0 := Nat.div_eq_of_lt (by omega)
    rw [hdiv]; simp
  have hacc_x : (Occurrence.segment (ctaAgent s) (peerPayloadReadSet g s) (obsWriteSet g s 0)).access
      (payloadCell d) .load .plain := ⟨t0, by rw [hpeer_s0]⟩
  have hacc_y : (Occurrence.segment (ctaAgent d) ∅ (payloadWriteSet d)).access
      (payloadCell d) .store .plain := ⟨rfl, rfl, rfl⟩
  have hnot_at : ¬ Mode.AtomicFor (Occurrence.segment (ctaAgent s) (peerPayloadReadSet g s) (obsWriteSet g s 0)).owner
      (Occurrence.segment (ctaAgent d) ∅ (payloadWriteSet d)).owner .plain .plain := by
    simp [Mode.AtomicFor]
  have hrace : DataRace l f.history :=
    ⟨i, j, _, _, payloadCell d, .load, .store, .plain, .plain,
      hij, hfi, hfj, hacc_x, hacc_y, Or.inr rfl, hnot_at, hno_hb⟩
  exact ⟨⟨_, f, i, j, _, _, hrun_f, hij, hfi, hfj, hacc_x, hacc_y, hnot_at, hno_hb, hrace⟩,
    not_drf_safe_impl_of_race hrun_f hrace⟩

/-! ## Section 8: Axiom & Trust-Assumption Audit -/

#axiomsClean d3SysZero_source_cuts_4pe

#axiomsClean sysZero_sound
#axiomsClean sysZero_drf
#axiomsClean sysZero_no_fault
#axiomsClean sysZero_safe
#axiomsClean sysZero_canCompleteFromEveryPrefix
#axiomsClean sysZero_completes
#axiomsClean sysZero_flags_zero_at_k11_entry
#axiomsClean sysZero_post
#axiomsClean sysZero_implementsAll
#axiomsClean sysZero_k11_hb_every_launch
#axiomsClean sysZero_inductive_reuse

#axiomsClean noZero_sound
#axiomsClean noZero_drf
#axiomsClean noZero_no_fault
#axiomsClean noZero_safe
#axiomsClean noZero_canCompleteFromEveryPrefix
#axiomsClean noZero_completes
#axiomsClean noZero_flags_zero_at_k11_entry
#axiomsClean noZero_post
#axiomsClean noZero_implementsAll
#axiomsClean noZero_k11_hb_every_launch
#axiomsClean noZero_inductive_reuse

#axiomsClean plainZero_ownRank_race_and_not_drf
#axiomsClean noZero_dirty_init_deadlocks
#axiomsClean noCloseBar_ownRank_payload_race

#print_trust_assumptions d3SysZero_source_cuts_4pe
#print_trust_assumptions sysZero_sound
#print_trust_assumptions sysZero_safe
#print_trust_assumptions sysZero_canCompleteFromEveryPrefix
#print_trust_assumptions sysZero_completes
#print_trust_assumptions sysZero_implementsAll
#print_trust_assumptions sysZero_inductive_reuse
#print_trust_assumptions noZero_sound
#print_trust_assumptions noZero_safe
#print_trust_assumptions noZero_canCompleteFromEveryPrefix
#print_trust_assumptions noZero_completes
#print_trust_assumptions noZero_implementsAll
#print_trust_assumptions noZero_inductive_reuse
#print_trust_assumptions plainZero_ownRank_race_and_not_drf
#print_trust_assumptions noZero_dirty_init_deadlocks
#print_trust_assumptions noCloseBar_ownRank_payload_race

end VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank


