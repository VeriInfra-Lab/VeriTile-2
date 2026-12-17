-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: D3 host launch contract (D3HostLaunch, explicit nnodes ≥ 1) and primitive-body launches re-expressing the model (repairedSliceLaunch, repairedSliceDropRelayLaunch; not derived from the compiled slices, no theorem links them) over agentProgramLocal (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCuts
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Primitive-Body Launch Re-expression of `ForwardingNoIntraBar` & Host Launch Contract (`#1534`)

This module defines:
1. **`D3HostLaunch`** (matching D6's `HostLaunch` pattern in `allgather_group_gemm/Proofs/Grid.lean`):
   bundles the host-checked buffer bounds (`H1`, `H2`, signal pad size, cooperative grid launch,
   `profiling = false`) together with the explicit unchecked host premises — including the
   owner-accepted plain hypothesis `hnnodes : nnodes ≥ 1` (until `#1476` lands its named form),
   `localWorldSize > 0`, `numPid ≥ 2`, `MAJOR_ALIGN = 1`, `rank_in_row = true`, `has_input_off = false`.
   **Note on `D3HostLaunch2x2`:** `D3HostLaunch2x2` fixes `nnodes = 2`, so `hnnodes` is discharged
   as `2 ≥ 1` (`by omega`) and the other `D3HostLaunch` fields are closed by `rfl` / `le_refl` in
   `D3HostLaunch2x2.canonical`. `hnnodes` (and those host fields) are carried in the host record and
   not used by the bundle proofs at this fixed 2×2 geometry (which use only `host.fitsRelay`).
2. **`repairedSliceLaunchCore`** (instantiated as `repairedSliceLaunch` and
   `repairedSliceDropRelayLaunch` — note: despite its name, this launch is **not** lowered from the
   repaired source; it is `ForwardingNoIntraBar.fwdNoIntraBarLaunch` re-expressed step by step with
   single-call front-end primitive bodies chosen from `metaNoIntraStepKind` / `pushStepKind` and
   `Params`): a `Launch Nat` running `VeriTile.Staging.Dist.agentProgramLocal` on `metaStepCursor` /
   `pushStepCursor`, with the 4 local compute boundaries supplied by `ForwardingModel`'s abstract
   segments (`buildMetaSeg`, `computeOutMetaSeg`, `readMetaForPushSeg`, `localCopySeg`) and
   `fwdNoIntraBarRoster` (ONLY `peBar` and `gridBar 0..3`; zero `intraBar`).
3. **Direct transition & segment characterization lemmas (by construction against the model):**
   - `repairedSliceLaunchCore_next_eq`: proves that for every agent `a`, every `pc : Nat`, and every
     `σ : DistState`, `(repairedSliceLaunchCore dropRelay K reach p w).program a |>.next pc σ` is
     **identical** to `fwdNoIntraBarLaunch` / `fwdNoIntraBarDropRelayWaitLaunch`.
   - `repairedSliceLaunchCore_seg_equiv`: proves that every segment of `repairedSliceLaunchCore` is
     `FootprintSound`, belongs to `a`, and either equals the corresponding `ForwardingNoIntraBar`
     compute segment or is a `PureRegSeg` (`reads = ∅`, `writes = ∅`, total `run` preserving
     `σ.cell` and `σ.numRanks`).

## Explicit Scope Boundary & Divergences from the Compiled Source Slices

- **No theorem links the 14 compiled source slices (or `verbatim_*_lowers` in `RepairedSourceCuts.lean`)
  to `repairedSliceLaunchCore`.** `repairedSliceLaunchCore_next_eq` holds by construction because the
  single-call primitive step bodies were chosen to emit the model's events.
- **Four divergences between this launch's step bodies and the compiled source slices:**
  1. forward signal: `ADD 1` / wait `GE 1` here vs. `SET 1` / `EQ 1` in the source
     (`verbatim_c11QuietSignal_lowers`, `verbatim_c12C14Waits_lowers`);
  2. metadata signal: 8 split per-sender words waited `GE 1` here vs. one `exchange_meta_signal`
     counter waited `EQ 2 * world_size` in the source;
  3. signal regions: invented regions `meta_signal`, `relay_signal`, `fwd_signal`, `recv_splits`,
     `recv_offsets` here vs. the single `signal_pad` with offsets in the source;
  4. metadata put: block-level `putmem_signal_nbi_block` here vs. warp-level `putmem_signal_nbi_warp`
     in the source.
- This is **not** the lowered repaired entry; `#1534` acceptance sentence 1 remains open (building
  the launch from the lowered source slices themselves, and whole-entry root elaboration of
  `SourceCasesFixed.lean.in` pending `#1476` step 2; current probe on `main@1aba6532b`:
  `<stdin>:45:26: error: distributed source requires stable actuals`).
- The 4 local compute segments (`buildMetaSeg`, `computeOutMetaSeg`, `readMetaForPushSeg`,
  `localCopySeg`) remain abstract segments because the scan helper's warp shuffles are unspecified
  under M7 and `#1476` step 2 is pending. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts

/-! ## 1. Host Launch Contract (`D3HostLaunch`, explicit `nnodes ≥ 1`) -/

/-- Host-side launch contract for `all_to_all_vdev_2d_offset_inter_node_fixed.py`
(`AllToAllContext.__post_init__`, `create_context`, `all_to_all_v_offset_op`, `all_to_all_vdev_2d`).

Separates host-checked assertions (`worldEq`, `nsplitsEq`, `H1: splitMetaBound`,
`signalBufBound`, `H2: dataMetaBound`, `launchCooperativeGrid`, `profiling = false`) from
unchecked host premises (`hnnodes : nnodes ≥ 1`, `posLocalWorld`, `twoCtas : numPid ≥ 2`,
`posExperts`, `posTokenLen`, `majorAlignOne`, `rankInRowTrue`, `hasInputOffFalse`). -/
structure D3HostLaunch (nnodes localWorldSize worldSize numExpertPerRank nsplits
    numPid numWarps tokenLenElem maxRecvTokensPerRank splitMetaNumel signalBufNumel dataMetaNumel
    majorAlign : Nat)
    (launchCooperativeGrid rankInRow hasInputOff profiling : Bool) : Prop where
  /-- Unchecked by host: positive world size (`world_size > 0`). -/
  posWorld : 0 < worldSize
  /-- Unchecked by host: positive local world size (`local_world_size > 0`). -/
  posLocalWorld : 0 < localWorldSize
  /-- Host-checked (`fixed.py:391`): `world_size % local_world_size == 0`. -/
  worldDiv : worldSize % localWorldSize = 0
  /-- Host-defined (`fixed.py:393`): `nnodes = world_size // local_world_size`. -/
  nnodesEq : nnodes = worldSize / localWorldSize
  /-- Unchecked by host: at least one expert per rank (`ne > 0`). -/
  posExperts : 0 < numExpertPerRank
  /-- Host-defined (`fixed.py:394`): `nsplits = world_size * ne`. -/
  nsplitsEq : nsplits = worldSize * numExpertPerRank
  /-- Unchecked by host (`#1534` comment `7665501236`): `nsplits < 2^31` so `tl.cast(nsplits, tl.int32) - 1`
  at `fixed.py:279,282` does not overflow signed 32-bit integers. -/
  nsplitsLtI32 : nsplits < 2 ^ 31
  /-- Unchecked by host (`fixed.py:567-568`): `num_pid ≥ 2` (`pid = 0` meta/forward, `pid ≥ 1` push). -/
  twoCtas : numPid ≥ 2
  /-- Unchecked by host (`#1534`, `GridStep.step_eq`): `num_pid < 2^31` so the L218 guarded step
  `num_pid - 1` matches Triton's `int32` value. -/
  numPidLtI32 : numPid < 2 ^ 31
  /-- Host-set (`fixed.py:596`): `num_warps = 32`. -/
  numWarpsEq : numWarps = 32
  /-- Unchecked by host: positive token length (`token_len_elem > 0`). -/
  posTokenLen : 0 < tokenLenElem
  /-- Host-checked H1 (`fixed.py:396, 474`): `split_meta_buf.numel() ≥ 10 * nsplits`. -/
  splitMetaBound : splitMetaNumel ≥ 10 * nsplits
  /-- Host-checked (`fixed.py:398, 475`): `signal_buf.numel() ≥ 2 * nnodes + 2 * local_world_size`. -/
  signalBufBound : signalBufNumel ≥ 2 * nnodes + 2 * localWorldSize
  /-- Host-checked H2 (`fixed.py:416, 489`):
  `data_meta_buf.numel() ≥ (nnodes + 1 + world_size) * (max_recv_tokens_per_rank * token_len_elem)`. -/
  dataMetaBound :
    dataMetaNumel ≥ (nnodes + 1 + worldSize) * (maxRecvTokensPerRank * tokenLenElem)
  /-- Unchecked by host (owner list 42 item 1 (b); bound re-derived in the #1868 review): the int32
  token offsets `(nnodes + 1) * max_num_token` (`fixed.py:140`), `node_id * max_num_token + per_node_off_val`
  (`fixed.py:229`), the forward offsets (`fixed.py:297, 298`) and `fixed.py:337` stay below `2^31` given P11;
  the exact bound is `max(nnodes + 1, world_size) · max_num_token ≤ 2^31 − 1`
  (`max_num_token = max_recv_tokens_per_rank`, `fixed.py:589`). -/
  offsetsFitI32 : max (nnodes + 1) worldSize * maxRecvTokensPerRank ≤ 2 ^ 31 - 1
  /-- Host-set (`fixed.py:595`): `launch_cooperative_grid = True` (required for `barrier_on_this_grid`). -/
  coopEq : launchCooperativeGrid = Bool.true
  /-- Unchecked / caller-chosen (`fixed.py:626`): `MAJOR_ALIGN = 1`. -/
  majorAlignOne : majorAlign = 1
  /-- Host-set by `all_to_all_vdev_2d` (`fixed.py:620`): `rank_in_row = True`. -/
  rankInRowTrue : rankInRow = Bool.true
  /-- Host-set by `all_to_all_vdev_2d` (`fixed.py:628`): `has_input_off = False`. -/
  hasInputOffFalse : hasInputOff = Bool.false
  /-- Host-set (`fixed.py:597`): `profiling = False`. -/
  profEq : profiling = Bool.false

/-- Derived node-count lower bound (`nnodes ≥ 1`) from `world_size % local_world_size = 0`,
`0 < world_size`, `0 < local_world_size`, and `nnodes = world_size / local_world_size`
(`#1534` comment `7665501236`). -/
theorem D3HostLaunch.nnodes_ge_one {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (h : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof) :
    nnodes ≥ 1 := by
  rw [h.nnodesEq]
  have hmul : ws = lws * (ws / lws) := by
    have hdm := Nat.div_add_mod ws lws
    rw [h.worldDiv, Nat.add_zero] at hdm
    exact hdm.symm
  have hpos := h.posWorld
  by_contra hlt
  have hzero : ws / lws = 0 := Nat.eq_zero_of_not_pos (fun hp => hlt hp)
  rw [hzero, Nat.mul_zero] at hmul
  omega

/-- Derived product identity `worldSize = nnodes * localWorldSize`. -/
theorem D3HostLaunch.world_eq {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (h : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof) :
    ws = nnodes * lws := by
  rw [h.nnodesEq, Nat.mul_comm]
  have hdm := Nat.div_add_mod ws lws
  rw [h.worldDiv, Nat.add_zero] at hdm
  exact hdm.symm

/-- Derived `nsplits` signed-i32 positive range `1 ≤ nsplits ∧ nsplits < 2 ^ 31`
(`#1534` comment `7665501236`). -/
theorem D3HostLaunch.nsplits_bounds {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (h : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof) :
    1 ≤ ns ∧ ns < 2 ^ 31 :=
  ⟨by rw [h.nsplitsEq]; exact Nat.mul_pos h.posWorld h.posExperts, h.nsplitsLtI32⟩

/-- Derived scan warp-count premise `0 < numWarps ∧ numWarps ≤ 32` from `num_warps = 32`
(`fixed.py:596`, matching `ScanBridge.exact_premises`). -/
theorem D3HostLaunch.numWarps_pos_le32 {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (h : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof) :
    0 < nw ∧ nw ≤ 32 := by
  rw [h.numWarpsEq]; decide

/-- Derived L218 guarded grid-step bounds `1 < numPid ∧ numPid < 2 ^ 31`
(matching `GridStep.step_eq`). -/
theorem D3HostLaunch.numPid_gridStep_bounds {nnodes lws ws ne ns np nw tl mr sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (h : D3HostLaunch nnodes lws ws ne ns np nw tl mr sm sb dm ma coop rir hio prof) :
    1 < np ∧ np < 2 ^ 31 :=
  ⟨by have := h.twoCtas; omega, h.numPidLtI32⟩

/-- Instantiated 2-node × 2-local-rank, 2-CTA/PE, 32-warp host launch contract tied to a
`ForwardingModel.Params` instance `p` (`nnodes = 2 ≥ 1`, `localWorldSize = 2`, `worldSize = 4`,
`numPid = 2`, `numWarps = 32`, `numExpertPerRank = 1`, `nsplits = 4`, `tokenLenElem = p.H`,
`maxRecvTokensPerRank = p.maxNumToken`, `p.FitsRelay`). -/
structure D3HostLaunch2x2 (p : Params) (splitMetaNumel signalBufNumel dataMetaNumel : Nat) : Prop where
  host : D3HostLaunch 2 2 4 1 4 2 32 p.H p.maxNumToken
    splitMetaNumel signalBufNumel dataMetaNumel 1 Bool.true Bool.true Bool.false Bool.false
  fitsRelay : p.FitsRelay

/-- Canonical witness builder for `D3HostLaunch2x2` when the host allocates the exact minimum
buffer sizes (`10 * 4 = 40` split-meta words, `2 * 2 + 2 * 2 = 8` signal words,
`(2 + 1 + 4) * (p.maxNumToken * p.H)` data-meta elements) and `p.H > 0`, `p.FitsRelay`, and the
int32 offset bound `max 3 4 * p.maxNumToken ≤ 2^31 − 1`. -/
theorem D3HostLaunch2x2.canonical (p : Params) (hH : 0 < p.H) (hfit : p.FitsRelay)
    (hi32 : max (2 + 1) 4 * p.maxNumToken ≤ 2 ^ 31 - 1) :
    D3HostLaunch2x2 p 40 8 (7 * (p.maxNumToken * p.H)) :=
  ⟨{ posWorld := by omega
     posLocalWorld := by omega
     worldDiv := rfl
     nnodesEq := rfl
     posExperts := by omega
     nsplitsEq := rfl
     nsplitsLtI32 := by decide
     twoCtas := by omega
     numPidLtI32 := by decide
     numWarpsEq := rfl
     posTokenLen := hH
     splitMetaBound := le_refl _
     signalBufBound := le_refl _
     dataMetaBound := le_refl _
     offsetsFitI32 := hi32
     coopEq := rfl
     majorAlignOne := rfl
     rankInRowTrue := rfl
     hasInputOffFalse := rfl
     profEq := rfl }, hfit⟩

/-! ## 2. Primitive-Body Re-Expression of `fwdNoIntraBarLaunch` over `agentProgramLocal` -/

/-- Remap the continuation state of a `Next P` transition to `Q` without altering the emitted
head or tail events. -/
def Next.mapCont {P Q : Type} (f : (List (Option MemCell) → P) → List (Option MemCell) → Q) :
    Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (f k)

/-- Step segment for `metaCta r` at launch `l`, step `s : Fin 59` of `repairedSliceLaunchCore`:
uses `ForwardingModel`'s 3 local compute segments at their exact step boundaries (`buildMetaGr1Bump`,
`computeOutRelayWait0`, `localCopy0C7Quiet`) and `(agentProgramLocal (d3SliceArgs r 0)).segment`
on the compiled `metaStepCursor` at all other 56 steps. -/
noncomputable def metaSliceSeg (dropRelay : Bool) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) :
    Segment :=
  match metaNoIntraStepKind s with
  | .buildMetaGr1Bump => buildMetaSeg r
  | .computeOutRelayWait0 => computeOutMetaSeg l r
  | .localCopy0C7Quiet => localCopySeg l p r 0
  | _ => (agentProgramLocal (d3SliceArgs r 0)).segment (metaStepCursor dropRelay p r l s)

/-- Step segment for `pushCta r` at launch `l`, step `s : Fin 27` of `repairedSliceLaunchCore`:
uses `ForwardingModel`'s 2 local compute segments at their exact step boundaries (`dataPut`,
`localCopy1C7Quiet`) and `(agentProgramLocal (d3SliceArgs r 1)).segment` on the compiled
`pushStepCursor` at all other 22 steps. -/
noncomputable def pushSliceSeg (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) : Segment :=
  match pushStepKind s with
  | .dataPut tn dLr => readMetaForPushSeg r (rankOf tn dLr)
  | .localCopy1C7Quiet => localCopySeg l p r 1
  | _ => (agentProgramLocal (d3SliceArgs r 1)).segment (pushStepCursor p r l s)

/-- Parameterized `K`-launch primitive-body D3 launch (the model `fwdNoIntraBarLaunch` re-expressed; not derived from the compiled slices, no theorem links them) built from `agentProgramLocal` on
the compiled repaired `triton_dist` slice `Cursor`s (`metaStepCursor` / `pushStepCursor`):
- `dropRelay = false`: full repaired no-`intraBar` forwarding launch (`repairedSliceLaunch`).
- `dropRelay = true`: must-fail negative control dropping ONLY the primitive C4-style relay-signal wait bodies at steps 32-33
  (`repairedSliceDropRelayLaunch`). -/
noncomputable def repairedSliceLaunchCore (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    match agentRole a with
    | some (Bool.true, r) =>
      { segment := fun pc =>
          if pc < K * 59 then
            metaSliceSeg dropRelay p r (pc / 59) ⟨pc % 59, Nat.mod_lt _ (by decide)⟩
          else idleSeg (metaCta r)
        next := fun pc σ =>
          if pc < K * 59 then
            Next.mapCont (fun _ _ => pc + 1)
              ((agentProgramLocal (d3SliceArgs r 0)).next
                (metaStepCursor dropRelay p r (pc / 59) ⟨pc % 59, Nat.mod_lt _ (by decide)⟩) σ)
          else .finish }
    | some (Bool.false, r) =>
      { segment := fun pc =>
          if pc < K * 27 then
            pushSliceSeg p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩
          else idleSeg (pushCta r)
        next := fun pc σ =>
          if pc < K * 27 then
            Next.mapCont (fun _ _ => pc + 1)
              ((agentProgramLocal (d3SliceArgs r 1)).next
                (pushStepCursor p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩) σ)
          else .finish }
    | none =>
      { segment := fun _ => idleSeg a
        next := fun _ _ => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fwdNoIntraBarRoster
  cells := w

/-- Multi-launch (`K` launches) primitive-body re-expression of the repaired D3 launch (not derived from the compiled slices) (zero `intraBar`). -/
noncomputable abbrev repairedSliceLaunch (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  repairedSliceLaunchCore Bool.false K reach p w

/-- Single-launch (`K = 1`) primitive-body re-expression of the repaired D3 launch (not derived from the compiled slices) (zero `intraBar`). -/
noncomputable abbrev repairedSliceSingleLaunch (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  repairedSliceLaunch 1 reach p w

/-- Must-fail negative control on the primitive-body D3 launch (not derived from the compiled slices): drops ONLY the primitive
C4 relay-signal waits at steps 32 and 33 (replacing them with `stepPlainMembarBody`),
keeping every other repair and `computeOutMetaSeg` intact. -/
noncomputable abbrev repairedSliceDropRelayLaunch (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  repairedSliceLaunchCore Bool.true K reach p w

/-! ## 3. Exact Transition & Segment Correspondence to `ForwardingNoIntraBar` -/

/-- Reference `ForwardingNoIntraBar` launch corresponding to `repairedSliceLaunchCore dropRelay`. -/
noncomputable def refNoIntraLaunch (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  if dropRelay then fwdNoIntraBarDropRelayWaitLaunch K .repaired reach p w
  else fwdNoIntraBarLaunch K .repaired reach p w

/-- Exact `next` equality: for EVERY agent `a`, EVERY `pc : Nat`, and EVERY `σ : DistState`,
`repairedSliceLaunchCore`'s `agentProgramLocal`-driven `next` transition is literally equal to
`refNoIntraLaunch`'s `next` transition! -/
theorem repairedSliceLaunchCore_next_eq (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) (a : Agent) (pc : Nat) (σ : DistState) :
    ((repairedSliceLaunchCore dropRelay K reach p w).program a).next pc σ =
      ((refNoIntraLaunch dropRelay K reach p w).program a).next pc σ := by
  unfold repairedSliceLaunchCore refNoIntraLaunch
  cases hr : agentRole a with
  | none =>
    cases dropRelay <;> simp [fwdNoIntraBarLaunch, fwdNoIntraBarDropRelayWaitLaunch,
      planNoIntraOf, planNoIntraDropRelayOf, hr]
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · -- pushCta r
      simp only [hr]
      by_cases hpc : pc < K * 27
      · rw [if_pos hpc]
        obtain ⟨k, hk⟩ := pushStepCursor_next_eq p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩ σ
        rw [hk]
        cases dropRelay <;>
          simp [Next.mapCont, fwdNoIntraBarLaunch, fwdNoIntraBarDropRelayWaitLaunch,
            planNoIntraOf, planNoIntraDropRelayOf, hr, pushPlan_getElem?, hpc, pushRepStep]
      · rw [if_neg hpc]
        cases dropRelay <;>
          simp [fwdNoIntraBarLaunch, fwdNoIntraBarDropRelayWaitLaunch,
            planNoIntraOf, planNoIntraDropRelayOf, hr, pushPlan_getElem?, hpc]
    · -- metaCta r
      simp only [hr]
      by_cases hpc : pc < K * 59
      · rw [if_pos hpc]
        obtain ⟨k, hk⟩ :=
          metaStepCursor_next_eq dropRelay p r (pc / 59) ⟨pc % 59, Nat.mod_lt _ (by decide)⟩ σ
        rw [hk]
        cases dropRelay <;>
          simp [Next.mapCont, fwdNoIntraBarLaunch, fwdNoIntraBarDropRelayWaitLaunch,
            planNoIntraOf, planNoIntraDropRelayOf, hr,
            metaNoIntraPlan_getElem?, metaNoIntraDropRelayPlan_getElem?, hpc, metaNoIntraRepStep]
      · rw [if_neg hpc]
        cases dropRelay <;>
          simp [fwdNoIntraBarLaunch, fwdNoIntraBarDropRelayWaitLaunch,
            planNoIntraOf, planNoIntraDropRelayOf, hr,
            metaNoIntraPlan_getElem?, metaNoIntraDropRelayPlan_getElem?, hpc]

/-- Two segments are cell-equivalent if they have the same `agent`, the same `reads` and `writes`
for cell-identical states, and lockstep `run` preserving cell equality. -/
structure SegCellEquiv (a : Agent) (seg₁ seg₂ : Segment) : Prop where
  agent₁ : seg₁.agent = a
  agent₂ : seg₂.agent = a
  sound₁ : seg₁.FootprintSound
  reads_eq : ∀ σ₁ σ₂, σ₁.cell = σ₂.cell → seg₁.reads σ₁ = seg₂.reads σ₂
  writes_eq : ∀ σ₁ σ₂, σ₁.cell = σ₂.cell → seg₁.writes σ₁ = seg₂.writes σ₂
  run_fwd : ∀ σ₁ σ₂ σ₁', σ₁.cell = σ₂.cell → seg₁.run σ₁ = some σ₁' →
    ∃ σ₂', seg₂.run σ₂ = some σ₂' ∧ σ₁'.cell = σ₂'.cell
  run_bwd : ∀ σ₁ σ₂ σ₂', σ₁.cell = σ₂.cell → seg₂.run σ₂ = some σ₂' →
    ∃ σ₁', seg₁.run σ₁ = some σ₁' ∧ σ₁'.cell = σ₂'.cell

private theorem segCellEquiv_pure_idle {a : Agent} {seg : Segment} (hp : PureRegSeg a seg) :
    SegCellEquiv a seg (idleSeg a) where
  agent₁ := hp.agent_eq
  agent₂ := rfl
  sound₁ := hp.sound
  reads_eq σ₁ _ _ := by rw [hp.reads_empty σ₁]; rfl
  writes_eq σ₁ _ _ := by rw [hp.writes_empty σ₁]; rfl
  run_fwd σ₁ σ₂ σ₁' hcell hrun := by
    obtain ⟨σ₁'', hrun'', hc'', _⟩ := hp.run_preserves σ₁
    rw [hrun] at hrun''; cases hrun''
    exact ⟨σ₂, rfl, hc''.trans hcell⟩
  run_bwd σ₁ σ₂ σ₂' hcell hrun := by
    simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
    obtain ⟨σ₁', hrun', hc', _⟩ := hp.run_preserves σ₁
    exact ⟨σ₁', hrun', hc'.trans hcell⟩

private theorem segCellEquiv_buildMeta (r : Fin 4) :
    SegCellEquiv (metaCta r) (buildMetaSeg r) (buildMetaSeg r) where
  agent₁ := rfl
  agent₂ := rfl
  sound₁ := buildMetaSeg_footprintSound r
  reads_eq _ _ _ := rfl
  writes_eq _ _ _ := rfl
  run_fwd σ₁ σ₂ σ₁' hcell hrun := by
    simp only [buildMetaSeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, rfl, ?_⟩
    funext q; simp only [buildMetaState_cell, hcell]
  run_bwd σ₁ σ₂ σ₂' hcell hrun := by
    simp only [buildMetaSeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, rfl, ?_⟩
    funext q; simp only [buildMetaState_cell, hcell]

private theorem segCellEquiv_computeOutMeta (l : Nat) (r : Fin 4) :
    SegCellEquiv (metaCta r) (computeOutMetaSeg l r) (computeOutMetaSeg l r) where
  agent₁ := rfl
  agent₂ := rfl
  sound₁ := computeOutMetaSeg_footprintSound l r
  reads_eq _ _ _ := rfl
  writes_eq _ _ _ := rfl
  run_fwd σ₁ σ₂ σ₁' hcell hrun := by
    simp only [computeOutMetaSeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, rfl, ?_⟩
    funext q; simp only [computeOutMetaState_cell, hcell]
  run_bwd σ₁ σ₂ σ₂' hcell hrun := by
    simp only [computeOutMetaSeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, rfl, ?_⟩
    funext q; simp only [computeOutMetaState_cell, hcell]

private theorem segCellEquiv_localCopy (l : Nat) (p : Params) (r : Fin 4) (half : Fin 2) :
    SegCellEquiv (copyCtaOf r half)
      (localCopySeg l p r half) (localCopySeg l p r half) where
  agent₁ := rfl
  agent₂ := rfl
  sound₁ := localCopySeg_footprintSound l p r half
  reads_eq _ _ _ := rfl
  writes_eq _ _ _ := rfl
  run_fwd σ₁ σ₂ σ₁' hcell hrun := by
    simp only [localCopySeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, rfl, ?_⟩
    funext q; simp only [localCopyState_cell, hcell]
  run_bwd σ₁ σ₂ σ₂' hcell hrun := by
    simp only [localCopySeg, Option.some.injEq] at hrun; subst hrun
    refine ⟨_, rfl, ?_⟩
    funext q; simp only [localCopyState_cell, hcell]

private theorem segCellEquiv_readOnly (a : Agent) (R : Set Addr) :
    SegCellEquiv a (readOnlySeg a R) (readOnlySeg a R) where
  agent₁ := rfl
  agent₂ := rfl
  sound₁ := readOnlySeg_footprintSound a R
  reads_eq _ _ _ := rfl
  writes_eq _ _ _ := rfl
  run_fwd σ₁ σ₂ σ₁' hcell hrun := by
    simp only [readOnlySeg, Option.some.injEq] at hrun; subst hrun
    exact ⟨σ₂, rfl, hcell⟩
  run_bwd σ₁ σ₂ σ₂' hcell hrun := by
    simp only [readOnlySeg, Option.some.injEq] at hrun; subst hrun
    exact ⟨σ₁, rfl, hcell⟩

private theorem segCellEquiv_idle (a : Agent) : SegCellEquiv a (idleSeg a) (idleSeg a) where
  agent₁ := rfl
  agent₂ := rfl
  sound₁ := idleSeg_footprintSound a
  reads_eq _ _ _ := rfl
  writes_eq _ _ _ := rfl
  run_fwd σ₁ σ₂ σ₁' hcell hrun := by
    simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
    exact ⟨σ₂, rfl, hcell⟩
  run_bwd σ₁ σ₂ σ₂' hcell hrun := by
    simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
    exact ⟨σ₁, rfl, hcell⟩

/-- Every segment of `repairedSliceLaunchCore` is `SegCellEquiv` to the corresponding segment of
`refNoIntraLaunch`, giving `FootprintSound`, exact `agent`, identical `reads`/`writes`, and
lockstep cell-preserving execution. -/
theorem repairedSliceLaunchCore_seg_equiv (dropRelay : Bool) (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) (a : Agent) (pc : Nat) :
    SegCellEquiv a
      (((repairedSliceLaunchCore dropRelay K reach p w).program a).segment pc)
      (((refNoIntraLaunch dropRelay K reach p w).program a).segment pc) := by
  unfold repairedSliceLaunchCore refNoIntraLaunch
  cases hr : agentRole a with
  | none =>
    cases dropRelay <;> simp only [Bool.false_eq_true, ↓reduceIte, fwdNoIntraBarLaunch,
      fwdNoIntraBarDropRelayWaitLaunch, planNoIntraOf, planNoIntraDropRelayOf, hr, List.getElem?_nil]
    all_goals exact segCellEquiv_idle a
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · -- pushCta r
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      simp only [hr]
      by_cases hpc : pc < K * 27
      · rw [if_pos hpc]
        have hsegPure := pushStepCursor_seg_pure p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩
        cases dropRelay
        · simp only [Bool.false_eq_true, ↓reduceIte, fwdNoIntraBarLaunch, planNoIntraOf, hr,
            pushPlan_getElem?, hpc]
          unfold pushSliceSeg pushFlagStep
          generalize hk : pushStepKind ⟨pc % 27, Nat.mod_lt _ (by decide)⟩ = kind at hsegPure ⊢
          cases kind with
          | dataPut tn dLr => exact segCellEquiv_readOnly (pushCta r) _
          | localCopy1C7Quiet => simpa [copyCtaOf] using segCellEquiv_localCopy (pc / 27) p r 1
          | _ =>
            simp only [mkStep]
            exact segCellEquiv_pure_idle hsegPure
        · simp only [↓reduceIte, fwdNoIntraBarDropRelayWaitLaunch, planNoIntraDropRelayOf, hr,
            pushPlan_getElem?, hpc]
          unfold pushSliceSeg pushFlagStep
          generalize hk : pushStepKind ⟨pc % 27, Nat.mod_lt _ (by decide)⟩ = kind at hsegPure ⊢
          cases kind with
          | dataPut tn dLr => exact segCellEquiv_readOnly (pushCta r) _
          | localCopy1C7Quiet => simpa [copyCtaOf] using segCellEquiv_localCopy (pc / 27) p r 1
          | _ =>
            simp only [mkStep]
            exact segCellEquiv_pure_idle hsegPure
      · rw [if_neg hpc]
        cases dropRelay <;>
          simp only [Bool.false_eq_true, ↓reduceIte, fwdNoIntraBarLaunch,
            fwdNoIntraBarDropRelayWaitLaunch, planNoIntraOf, planNoIntraDropRelayOf, hr,
            pushPlan_getElem?, hpc]
        all_goals exact segCellEquiv_idle (pushCta r)
    · -- metaCta r
      simp only [↓reduceIte] at ha; subst ha
      simp only [hr]
      by_cases hpc : pc < K * 59
      · rw [if_pos hpc]
        let s : Fin 59 := ⟨pc % 59, Nat.mod_lt _ (by decide)⟩
        have hne := metaNoIntraStepKind_ne_intraBar s
        have hsegPure := metaStepCursor_seg_pure dropRelay p r (pc / 59) s
        cases dropRelay
        · simp only [Bool.false_eq_true, ↓reduceIte, fwdNoIntraBarLaunch, planNoIntraOf, hr,
            metaNoIntraPlan_getElem?, hpc]
          unfold metaSliceSeg metaNoIntraStep metaNoIntraStepKind metaFlagStep
          change SegCellEquiv (metaCta r) _ _
          generalize hk : metaStepKind (embedNoIntra s) = kind at hne hsegPure ⊢
          cases kind with
          | intraBarBump => exact absurd rfl hne.1
          | intraBarWait => exact absurd rfl hne.2
          | buildMetaGr1Bump => exact segCellEquiv_buildMeta r
          | computeOutRelayWait0 => exact segCellEquiv_computeOutMeta (pc / 59) r
          | localCopy0C7Quiet => simpa [copyCtaOf] using segCellEquiv_localCopy (pc / 59) p r 0
          | _ =>
            dsimp only [mkStep]
            try split
            all_goals exact segCellEquiv_pure_idle hsegPure
        · simp only [↓reduceIte, fwdNoIntraBarDropRelayWaitLaunch, planNoIntraDropRelayOf, hr,
            metaNoIntraDropRelayPlan_getElem?, hpc]
          unfold metaSliceSeg metaNoIntraDropRelayStep metaNoIntraStep metaNoIntraStepKind metaFlagStep
          generalize hk : metaStepKind (embedNoIntra s) = kind at hne hsegPure ⊢
          cases kind with
          | intraBarBump => exact absurd rfl hne.1
          | intraBarWait => exact absurd rfl hne.2
          | buildMetaGr1Bump => exact segCellEquiv_buildMeta r
          | computeOutRelayWait0 => exact segCellEquiv_computeOutMeta (pc / 59) r
          | localCopy0C7Quiet => simpa [copyCtaOf] using segCellEquiv_localCopy (pc / 59) p r 0
          | _ =>
            dsimp only [mkStep]
            try split
            all_goals exact segCellEquiv_pure_idle hsegPure
      · rw [if_neg hpc]
        cases dropRelay <;>
          simp only [Bool.false_eq_true, ↓reduceIte, fwdNoIntraBarLaunch,
            fwdNoIntraBarDropRelayWaitLaunch, planNoIntraOf, planNoIntraDropRelayOf, hr,
            metaNoIntraPlan_getElem?, metaNoIntraDropRelayPlan_getElem?, hpc]
        all_goals exact segCellEquiv_idle (metaCta r)

#axiomsClean D3HostLaunch.nnodes_ge_one
#axiomsClean D3HostLaunch.world_eq
#axiomsClean D3HostLaunch.nsplits_bounds
#axiomsClean D3HostLaunch.numWarps_pos_le32
#axiomsClean D3HostLaunch.numPid_gridStep_bounds
#axiomsClean D3HostLaunch2x2.canonical
#axiomsClean repairedSliceLaunchCore_next_eq
#axiomsClean repairedSliceLaunchCore_seg_equiv

#print_trust_assumptions D3HostLaunch.nnodes_ge_one
#print_trust_assumptions D3HostLaunch.nsplits_bounds
#print_trust_assumptions D3HostLaunch.numWarps_pos_le32
#print_trust_assumptions D3HostLaunch.numPid_gridStep_bounds
#print_trust_assumptions D3HostLaunch2x2.canonical
#print_trust_assumptions repairedSliceLaunchCore_next_eq
#print_trust_assumptions repairedSliceLaunchCore_seg_equiv

end VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
