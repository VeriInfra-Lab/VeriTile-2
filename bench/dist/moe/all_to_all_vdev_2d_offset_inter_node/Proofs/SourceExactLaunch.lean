-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: source-exact D3 launch eliminating Divergences 1-3 (unified signal_pad and recv_splits_offsets regions, exact SET 1 / EQ 1 forward signal, exact single exchange_meta_signal ADD 1 x 8 / EQ 8 counter), verbatim compiled-slice event equality for all 10 lowered slices, and unconditional 7-field SoundLaunch (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingNoIntraBar
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Source-Exact D3 Launch: Eliminating Divergences (1), (2), and (3) (`#1534`)

This module constructs `sourceExactLaunch` (`sourceExactRepLaunch`, `sourceExactSingleLaunch`),
a 2-node × 2-local-rank (`4` PEs, `2` CTAs/PE = `8` CTAs, `42` `metaCta` steps/round, `26`
`pushCta` steps/round, zero `intraBar`) launch matching the exact signal/region layout and
synchronization primitives of `all_to_all_vdev_2d_offset_inter_node_fixed.py`:

1. **Divergence (3) eliminated — unified `signal_pad` & `recv_splits_offsets` regions:**
   - ONE `"signal_pad"` region holding all 5 active signal words at exact non-overlapping offsets
     matching `fixed.py:136-139` and `verbatim_*_lowers`:
     - `metaSigPad r = ⟨.global r, "signal_pad", 0⟩` (`exchange_meta_signal`)
     - `relaySigPad r sn = ⟨.global r, "signal_pad", 1 + sn⟩` (`per_node_data_signal + sn`)
     - `fwdSigPad r lr = ⟨.global r, "signal_pad", 5 + lr⟩` (`fwd_signal + lr`)
     - Offsets `3` and `4` (`intra_barrier_signal + 0..1`) are untouched (C15).
   - ONE `"recv_splits_offsets"` region holding `recv_splits` at `stage * 8 + s` (`0..3` at
     `stage = 0`) and `recv_offsets` at `stage * 8 + 4 + s` (`4..7` at `stage = 0`, matching
     `recv_offsets = recv_splits_offsets + nsplits` at `fixed.py:134-135`).
2. **Divergence (1) eliminated — exact `SET 1` / `EQ 1` forward signal:**
   - C11 issues `signal_op(fwd_signal + local_rank, 1, NVSHMEM_SIGNAL_SET, dst)` (`.set 1`,
     `.shmem .release`), and C12 waits `signal_wait_until(fwd_signal + fwd_relay, NVSHMEM_CMP_EQ, 1)`
     (`.eq 1`, `.shmem .acquire`), matching `verbatim_c11QuietSignal_lowers` and
     `verbatim_c12C14Waits_lowers`.
3. **Divergence (2) eliminated — single `exchange_meta_signal` counter (`ADD 1 × 8` / `EQ 8`):**
   - C8 zeroes ONE `metaSigPad d` (`signal_pad[0]`, `SET 0`); all 8 metadata puts (`exactSplitPut`
     and `exactOffsetPut` across all 4 senders) bump that ONE word via `.add 1`; both `metaCta d`
     (C3) and `metaCta d` / `pushCta d` (C14) wait `.eq 8` (`2 * world_size = 8`), matching
     `verbatim_c3MetaWait_lowers` and `verbatim_c12C14Waits_lowers`.
4. **Direct verbatim compiled-slice event equality (`sourceExact_matches_all_10_verbatim_slices`):**
   - Proves by kernel-checked equality that for launch `0` on every rank `r : Fin 4`, all **10**
     compiled verbatim slices in `RepairedSourceCuts.lean` (`c8ZeroSlice`, `openPeBarSlice`,
     `gr1Slice`, `hop1PushTailSlice`, `c3MetaWaitSlice`, `c4RelayWaitSlice`, `c11QuietSignalSlice`,
     `gr2Slice`, `c12C14WaitsSlice`, `closeBarSlice`) lower through `projectFlat` to the **exact**
     contiguous emitted-event subsequences of `sourceExactRepLaunch`.
5. **Unconditional 7-field `SoundLaunch` (`sourceExactLaunch_sound`):**
   - Holds for arbitrary `K`, `flags : SourceExactFlags`, `reach : ShmemReach`, `p : Params`,
     `w : CellWrites`, including M2 `RosterDiscipline` on `peBar` and `gridBar 0..3` (zero `intraBar`).

## Honest Scope Boundary (Remaining Open Work Awaiting `#1621` / `#1608`)

- **Divergence (4):** Metadata puts in `sourceExactLaunch` are issued by CTA agent `metaCta r`
  (`putmem_signal_nbi_block`-shaped) rather than warp agents `putmem_signal_nbi_warp` (handled
  by `#1608` reading 4; note that `metaExchangeSlice` itself already elaborates and lowers for a
  warp agent).
- **Whole-entry elaboration:** `sourceExactLaunch` is assembled in Lean from the exact per-step
  plans whose 10 control/sync blocks match the 10 compiled verbatim slices via `projectFlat`;
  whole-entry elaboration of `SourceCasesFixed.lean.in` awaits `#1621` + `#1608`.
- **Abstract local compute segments:** `buildMetaSeg`, `exactComputeOutMetaSeg`,
  `readMetaForPushSeg`, and `localCopySeg` remain abstract segments (warp shuffles inside the
  scan helper are unspecified under M7). -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar

set_option maxRecDepth 24000
set_option maxHeartbeats 60000000

/-! ## 1. Exact Source Regions & Addresses (Unified `signal_pad` & `recv_splits_offsets`) -/

/-- Symmetric heap regions for `sourceExactLaunch`: unified `"signal_pad"` and
`"recv_splits_offsets"` (zero invented `meta_signal` / `relay_signal` / `fwd_signal` /
`recv_splits` / `recv_offsets` regions; `"output"` remains local / non-symmetric). -/
def isExactSymm : RegionName → Bool
  | "in_splits" | "per_node_offsets" | "in_offsets"
  | "recv_splits_offsets" | "out_splits" | "out_offsets"
  | "input" | "transfer_buffer" | "fwd_buffer"
  | "signal_pad" => true
  | _ => false

/-- `exchange_meta_signal = signal_pad + 0` (`fixed.py:136`). -/
def metaSigPad (r : Fin 4) : Addr := ⟨.global r.val, "signal_pad", 0⟩

/-- `per_node_data_signal + sn = signal_pad + 1 + sn` (`fixed.py:137`). -/
def relaySigPad (r : Fin 4) (sn : Fin 2) : Addr := ⟨.global r.val, "signal_pad", 1 + sn.val⟩

/-- `fwd_signal + lr = signal_pad + 1 + nnodes + local_world_size + lr = signal_pad + 5 + lr`
(`fixed.py:139` at `nnodes = 2, local_world_size = 2`). -/
def fwdSigPad (r : Fin 4) (lr : Fin 2) : Addr := ⟨.global r.val, "signal_pad", 5 + lr.val⟩

/-- Uniform index over the 5 active signal words in `signal_pad` zeroed by C8 `c8ZeroSlice`
(`offsets 0, 1, 2, 5, 6`; offsets `3, 4` are unused `intra_barrier_signal` words). -/
def exactSigCellOf (r : Fin 4) (idx : Fin 5) : Addr :=
  match idx.val with
  | 0 => metaSigPad r
  | 1 => relaySigPad r 0
  | 2 => relaySigPad r 1
  | 3 => fwdSigPad r 0
  | _ => fwdSigPad r 1

theorem exactSigCellOf_space (r : Fin 4) (idx : Fin 5) :
    (exactSigCellOf r idx).space = .global r.val := by
  fin_cases idx <;> rfl

theorem exactSigCellOf_region (r : Fin 4) (idx : Fin 5) :
    (exactSigCellOf r idx).region = "signal_pad" := by
  fin_cases idx <;> rfl

theorem exactSigCellOf_symm (r : Fin 4) (idx : Fin 5) :
    isExactSymm (exactSigCellOf r idx).region = true := by
  rw [exactSigCellOf_region]; rfl

theorem exactSigCellOf_0 (r : Fin 4) : exactSigCellOf r 0 = metaSigPad r := rfl
theorem exactSigCellOf_relay (r : Fin 4) (sn : Fin 2) :
    exactSigCellOf r ⟨1 + sn.val, by omega⟩ = relaySigPad r sn := by
  fin_cases sn <;> rfl
theorem exactSigCellOf_fwd (r : Fin 4) (lr : Fin 2) :
    exactSigCellOf r ⟨3 + lr.val, by omega⟩ = fwdSigPad r lr := by
  fin_cases lr <;> rfl

theorem exactSigCellOf_inj {r₁ r₂ : Fin 4} {i₁ i₂ : Fin 5}
    (h : exactSigCellOf r₁ i₁ = exactSigCellOf r₂ i₂) : r₁ = r₂ ∧ i₁ = i₂ := by
  have hr : r₁ = r₂ := by
    have hs := congrArg Addr.space h
    rw [exactSigCellOf_space, exactSigCellOf_space] at hs
    exact Fin.ext (Space.global.inj hs)
  subst hr
  fin_cases i₁ <;> fin_cases i₂ <;>
    simp [exactSigCellOf, metaSigPad, relaySigPad, fwdSigPad] at h ⊢

theorem metaSigPad_inj {r₁ r₂ : Fin 4} (h : metaSigPad r₁ = metaSigPad r₂) : r₁ = r₂ := by
  simp only [metaSigPad, Addr.mk.injEq, Space.global.injEq] at h
  exact Fin.ext h.1

theorem relaySigPad_inj {r₁ r₂ : Fin 4} {sn₁ sn₂ : Fin 2}
    (h : relaySigPad r₁ sn₁ = relaySigPad r₂ sn₂) : r₁ = r₂ ∧ sn₁ = sn₂ := by
  simp only [relaySigPad, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega)⟩

theorem fwdSigPad_inj {r₁ r₂ : Fin 4} {lr₁ lr₂ : Fin 2}
    (h : fwdSigPad r₁ lr₁ = fwdSigPad r₂ lr₂) : r₁ = r₂ ∧ lr₁ = lr₂ := by
  simp only [fwdSigPad, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega)⟩

theorem metaSigPad_ne_relaySigPad (r₁ r₂ : Fin 4) (sn : Fin 2) :
    metaSigPad r₁ ≠ relaySigPad r₂ sn := by
  intro h; simp only [metaSigPad, relaySigPad, Addr.mk.injEq] at h; omega

theorem metaSigPad_ne_fwdSigPad (r₁ r₂ : Fin 4) (lr : Fin 2) :
    metaSigPad r₁ ≠ fwdSigPad r₂ lr := by
  intro h; simp only [metaSigPad, fwdSigPad, Addr.mk.injEq] at h; omega

theorem relaySigPad_ne_fwdSigPad (r₁ r₂ : Fin 4) (sn lr : Fin 2) :
    relaySigPad r₁ sn ≠ fwdSigPad r₂ lr := by
  intro h; simp only [relaySigPad, fwdSigPad, Addr.mk.injEq] at h; omega

/-- Received splits cell in the unified `"recv_splits_offsets"` region (`stage * 8 + s`,
matching `recv_splits = recv_splits_offsets + s` at `stage = 0`, `fixed.py:134`).

**`K ≥ 2` slice-offset caveat (`fixed.py:403, 574`):** the host passes the same `2 * nsplits`
slice (`split_meta_buf[4*nsplits : 6*nsplits]`, length `8` at `2×2`) on every launch, so
`stage ≥ 1` (`8 * stage .. 8 * stage + 7`) writes past that slice. For in-place two-launch
reuse within the `stage = 0` `2 * nsplits` slice, use `sourceExact_sequential_bundle`. -/
def exactRecvSplitsCell (stage : Nat) (d s : Fin 4) : Addr :=
  ⟨.global d.val, "recv_splits_offsets", stage * 8 + s.val⟩

/-- Received per-node offsets cell in the unified `"recv_splits_offsets"` region (`stage * 8 + 4 + s`,
matching `recv_offsets = recv_splits_offsets + nsplits + s` with `nsplits = 4` at `stage = 0`,
`fixed.py:135`; see `exactRecvSplitsCell` for the `stage ≥ 1` / `K = 2` host-slice caveat). -/
def exactRecvOffsetsCell (stage : Nat) (d s : Fin 4) : Addr :=
  ⟨.global d.val, "recv_splits_offsets", stage * 8 + 4 + s.val⟩

theorem exactRecvSplitsCell_inj {l₁ l₂ : Nat} {d₁ s₁ d₂ s₂ : Fin 4}
    (h : exactRecvSplitsCell l₁ d₁ s₁ = exactRecvSplitsCell l₂ d₂ s₂) :
    l₁ = l₂ ∧ d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [exactRecvSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hd, _, ho⟩ := h
  exact ⟨by omega, Fin.ext hd, Fin.ext (by omega)⟩

theorem exactRecvOffsetsCell_inj {l₁ l₂ : Nat} {d₁ s₁ d₂ s₂ : Fin 4}
    (h : exactRecvOffsetsCell l₁ d₁ s₁ = exactRecvOffsetsCell l₂ d₂ s₂) :
    l₁ = l₂ ∧ d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [exactRecvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hd, _, ho⟩ := h
  exact ⟨by omega, Fin.ext hd, Fin.ext (by omega)⟩

theorem exactRecvSplitsCell_ne_exactRecvOffsetsCell (l₁ l₂ : Nat) (d₁ s₁ d₂ s₂ : Fin 4) :
    exactRecvSplitsCell l₁ d₁ s₁ ≠ exactRecvOffsetsCell l₂ d₂ s₂ := by
  intro h
  simp only [exactRecvSplitsCell, exactRecvOffsetsCell, Addr.mk.injEq] at h
  have := s₁.isLt; have := s₂.isLt
  have hmod := congrArg (· % 8) h.2.2
  omega

/-! ## 2. Exact P8 Predicates, Framing Set, and Postcondition -/

/-- P8 count agreement over the unified `"recv_splits_offsets"` region. -/
def ExactCountsAgree (stage : Nat) (p : Params) (σ : DistState) : Prop :=
  ∀ d s : Fin 4,
    σ.cell (exactRecvSplitsCell stage d s) = .of .nat (p.count s d) ∧
    σ.cell (outSplitsCell d s) = .of .nat (p.count s d)

/-- P8 offset agreement over the unified `"recv_splits_offsets"` region. -/
def ExactOffsetsAgree (stage : Nat) (p : Params) (σ : DistState) : Prop :=
  ∀ d s : Fin 4,
    σ.cell (exactRecvOffsetsCell stage d s) = .of .nat (p.perNodeOffset s d) ∧
    σ.cell (outOffCell d s) = .of .nat (p.recvOffset d s)

/-- Exact set of cells written by `K` launches of `sourceExactRepLaunch` (note: `signal_pad[3..4]`
for the deleted `intra_barrier_signal` words are NOT in `ExactWrittenCell` and stay framed!). -/
def ExactWrittenCell (K : Nat) (p : Params) (q : Addr) : Prop :=
  (∃ r d : Fin 4, q = perNodeOffCell r d ∨ q = inOffCell r d ∨
                  q = outSplitsCell r d ∨ q = outOffCell r d) ∨
  (∃ l < K, ∃ d s : Fin 4, q = exactRecvSplitsCell l d s ∨ q = exactRecvOffsetsCell l d s) ∨
  (∃ r : Fin 4, ∃ idx : Fin 5, q = exactSigCellOf r idx) ∨
  (∃ l < K, ∃ s d : Fin 4, ∃ k < p.count s d * p.H,
      q = p.relayDataCell l s d k ∨ q = p.recvDataCell l s d k) ∨
  (∃ s d : Fin 4, ∃ k < p.count s d * p.H, q = p.outputDataCell s d k)

/-- Full postcondition for `K ≥ 1` launches of `sourceExactRepLaunch`:
1. P8 `ExactCountsAgree ∧ ExactOffsetsAgree` for every launch `l < K`;
2. exact Hop-1 `transfer_buffer` and Hop-2 `fwd_buffer` cell values for every launch `l < K`;
3. exact physical `output` cell values;
4. signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`;
5. exact final `"signal_pad"` state (`metaSigPad = 8 = 2 * world_size`, `relaySigPad = 1`, `fwdSigPad = 1`);
6. exterior framing for every cell outside `ExactWrittenCell K p` (including `signal_pad[3..4]`). -/
def ExactPostcondition (K : Nat) (p : Params) (init : DistState) (final : Config Nat) : Prop :=
  (∀ l < K, ExactCountsAgree l p final.mem ∧ ExactOffsetsAgree l p final.mem) ∧
  (∀ l < K, ∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      final.mem.cell (p.relayDataCell l s d k) = init.cell (p.sendDataCell s d k) ∧
      final.mem.cell (p.recvDataCell l s d k) = init.cell (p.sendDataCell s d k)) ∧
  (∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)) ∧
  AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) ∧
  (∀ r : Fin 4,
      final.mem.cell (metaSigPad r) = .of .nat 8 ∧
      (∀ sn : Fin 2, final.mem.cell (relaySigPad r sn) = .of .nat 1) ∧
      (∀ lr : Fin 2, final.mem.cell (fwdSigPad r lr) = .of .nat 1)) ∧
  (∀ q : Addr, ¬ ExactWrittenCell K p q → final.mem.cell q = init.cell q)

/-! ## 3. Exact `exactComputeOutMetaSeg` over Unified `"recv_splits_offsets"` -/

private theorem exact_plain_addr_cta (r : Fin 4) (pid : Nat) (reg : RegionName) (off : Nat)
    (h : reg = "recv_splits_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets") :
    ViewName.address (.cta ⟨r.val, [pid]⟩) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl | rfl <;> rfl

private theorem exact_visible_cta (r : Fin 4) (pid : Nat) (reg : RegionName) (off : Nat)
    (h : reg = "recv_splits_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets") :
    ViewName.Visible (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, reg, off⟩ := by
  rw [← exact_plain_addr_cta r pid reg off h]
  exact ViewName.visible_address (.cta ⟨r.val, [pid]⟩) reg off

private theorem exact_name_eq_cta_iff (r : Fin 4) (pid : Nat) (reg : RegionName)
    (h : reg = "recv_splits_offsets" ∨ reg = "out_splits" ∨ reg = "out_offsets")
    (q : Addr) (hvis : ViewName.Visible (.cta ⟨r.val, [pid]⟩) q) :
    ViewName.name (.cta ⟨r.val, [pid]⟩) q hvis = reg ↔ q.space = .global r.val ∧ q.region = reg := by
  constructor
  · intro hn
    have h1 := ViewName.address_name (.cta ⟨r.val, [pid]⟩) q hvis
    rw [hn, exact_plain_addr_cta r pid reg q.offset h] at h1
    exact ⟨congrArg Addr.space h1.symm, congrArg Addr.region h1.symm⟩
  · rintro ⟨hsp, hreg⟩
    cases q with | mk sp rn off =>
    dsimp only at hsp hreg; subst hsp; cases hreg
    have hEq : (⟨.global r.val, reg, off⟩ : Addr) = ViewName.address (.cta ⟨r.val, [pid]⟩) reg off :=
      (exact_plain_addr_cta r pid reg off h).symm
    have hna := ViewName.name_address (.cta ⟨r.val, [pid]⟩) reg off
      (ViewName.visible_address (.cta ⟨r.val, [pid]⟩) reg off)
    have hdep : ∀ (q' : Addr) (hv' : ViewName.Visible (.cta ⟨r.val, [pid]⟩) q'),
        q' = ViewName.address (.cta ⟨r.val, [pid]⟩) reg off →
        ViewName.name (.cta ⟨r.val, [pid]⟩) q' hv' = reg := by
      intro q' hv' heq; subst heq; exact hna
    exact hdep _ hvis hEq

private theorem exact_blockState_eq {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem exact_sameLocal_setView_self (σ : DistState) (r : Fin 4) (pid : Nat)
    (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta ⟨r.val, [pid]⟩) σ
      (σ.setView (.cta ⟨r.val, [pid]⟩) { σ.view (.cta ⟨r.val, [pid]⟩) with mem := m }) := by
  let a : Agent := .cta ⟨r.val, [pid]⟩
  let b : BlockState := { σ.view a with mem := m }
  change { σ.subView a with mem := ((σ.setSubView a b).subView a).mem } =
    (σ.setSubView a b).subView a
  rw [DistState.subView_setSubView σ (a := a) (c := ⟨r.val, [pid]⟩) rfl b]
  exact exact_blockState_eq rfl rfl (DistState.subView_pids σ (a := a) (c := ⟨r.val, [pid]⟩) rfl) rfl rfl

private theorem exact_sameLocal_setView_other (σ : DistState) (r : Fin 4) (pid : Nat) (b : BlockState)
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
    exact exact_blockState_eq rfl (congrArg (·.regs) hctx).symm
      ((DistState.subView_pids σ (a := .cta c) (c := c) rfl).trans
        (DistState.subView_pids (σ.setSubView owner b) (a := .cta c) (c := c) rfl).symm)
      (congrArg (·.undef) hctx).symm (congrArg (·.numPids) hctx).symm
  | group c g =>
    change { σ.subView (.group c g) with mem := ((σ.setSubView owner b).subView (.group c g)).mem } =
      (σ.setSubView owner b).subView (.group c g)
    exact exact_blockState_eq rfl (congrArg (·.regs) hctx).symm
      ((DistState.subView_pids σ (a := .group c g) (c := c) rfl).trans
        (DistState.subView_pids (σ.setSubView owner b) (a := .group c g) (c := c) rfl).symm)
      (congrArg (·.undef) hctx).symm (congrArg (·.numPids) hctx).symm
  | thread c g t =>
    change { σ.subView (.thread c g t) with mem := ((σ.setSubView owner b).subView (.thread c g t)).mem } =
      (σ.setSubView owner b).subView (.thread c g t)
    exact exact_blockState_eq rfl (congrArg (·.regs) hctx).symm
      ((DistState.subView_pids σ (a := .thread c g t) (c := c) rfl).trans
        (DistState.subView_pids (σ.setSubView owner b) (a := .thread c g t) (c := c) rfl).symm)
      (congrArg (·.undef) hctx).symm (congrArg (·.numPids) hctx).symm

private theorem exact_sameLocal_setView_pair (σ₁ σ₂ : DistState) (r : Fin 4) (pid : Nat)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (.cta ⟨r.val, [pid]⟩) σ₁ σ₂) :
    DistState.SameLocal (.cta ⟨r.val, [pid]⟩)
      (σ₁.setView (.cta ⟨r.val, [pid]⟩) { σ₁.view (.cta ⟨r.val, [pid]⟩) with mem := m₁ })
      (σ₂.setView (.cta ⟨r.val, [pid]⟩) { σ₂.view (.cta ⟨r.val, [pid]⟩) with mem := m₂ }) := by
  let a : Agent := .cta ⟨r.val, [pid]⟩
  have h1 := exact_sameLocal_setView_self σ₁ r pid m₁
  have h2 := exact_sameLocal_setView_self σ₂ r pid m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with mem := ((σ₂.setView a { σ₂.view a with mem := m₂ }).view a).mem }) h1
  have hml := congrArg (fun b => { b with mem := ((σ₂.setView a { σ₂.view a with mem := m₂ }).view a).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

/-- Phase-2 output metadata computation reading from unified `"recv_splits_offsets"` (`stage * 8 + k`). -/
noncomputable def exactComputeOutMetaState (stage : Nat) (r : Fin 4) (σ : DistState) : DistState :=
  let rcnt : Nat → Nat := fun k =>
    if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits_offsets" (stage * 8 + k)) else 0
  σ.setView (metaCta r) { σ.view (metaCta r) with
    mem := fun reg off =>
      if reg = "out_splits" ∧ off < 4 then
        (σ.view (metaCta r)).mem "recv_splits_offsets" (stage * 8 + off)
      else if reg = "out_offsets" ∧ off < 4 then
        .of .nat (prefixSum rcnt off)
      else (σ.view (metaCta r)).mem reg off }

def exactComputeOutMetaReads (stage : Nat) (r : Fin 4) : Set Addr :=
  { q | ∃ s : Fin 4, q = exactRecvSplitsCell stage r s ∨ q = exactRecvOffsetsCell stage r s }

noncomputable def exactComputeOutMetaSeg (stage : Nat) (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (exactComputeOutMetaState stage r σ)
  reads _ := exactComputeOutMetaReads stage r
  writes _ := computeOutMetaWrites r

theorem exactComputeOutMetaState_cell (stage : Nat) (r : Fin 4) (σ : DistState) (q : Addr) :
    (exactComputeOutMetaState stage r σ).cell q =
      let rcnt : Nat → Nat := fun k =>
        if h : k < 4 then readNatOr0 (σ.cell (exactRecvSplitsCell stage r ⟨k, h⟩)) else 0
      if h₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4 then
        σ.cell (exactRecvSplitsCell stage r ⟨q.offset, h₁.2.2⟩)
      else if q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4 then
        .of .nat (prefixSum rcnt q.offset)
      else σ.cell q := by
  unfold exactComputeOutMetaState
  have hfn : (fun k => if k < 4 then readNatOr0 ((σ.view (metaCta r)).mem "recv_splits_offsets" (stage * 8 + k)) else 0) =
      (fun k => if h : k < 4 then readNatOr0 (σ.cell (exactRecvSplitsCell stage r ⟨k, h⟩)) else 0) := by
    funext k; by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readNatOr0 (σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "recv_splits_offsets" (stage * 8 + k))) = _
      rw [exact_plain_addr_cta r 0 "recv_splits_offsets" (stage * 8 + k) (Or.inl rfl)]; rfl
    · simp [hk]
  change (σ.setSubView (metaCta r) _).cell q = _
  by_cases hvis : ViewName.Visible (metaCta r) q
  · rw [DistState.cell_setSubView_of_visible σ rfl _ q hvis]
    dsimp only
    have hi₁ := exact_name_eq_cta_iff r 0 "out_splits" (Or.inr (Or.inl rfl)) q hvis
    have hi₂ := exact_name_eq_cta_iff r 0 "out_offsets" (Or.inr (Or.inr rfl)) q hvis
    by_cases c₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4
    · have c₁' : ViewName.name (metaCta r) q hvis = "out_splits" ∧ q.offset < 4 :=
        ⟨hi₁.mpr ⟨c₁.1, c₁.2.1⟩, c₁.2.2⟩
      rw [if_pos c₁', dif_pos c₁]
      change σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "recv_splits_offsets" (stage * 8 + q.offset)) = _
      rw [exact_plain_addr_cta r 0 "recv_splits_offsets" (stage * 8 + q.offset) (Or.inl rfl)]; rfl
    · have nc₁' : ¬ (ViewName.name (metaCta r) q hvis = "out_splits" ∧ q.offset < 4) := fun h =>
        c₁ ⟨(hi₁.mp h.1).1, (hi₁.mp h.1).2, h.2⟩
      rw [if_neg nc₁', dif_neg c₁]
      by_cases c₂ : q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4
      · have c₂' : ViewName.name (metaCta r) q hvis = "out_offsets" ∧ q.offset < 4 :=
          ⟨hi₂.mpr ⟨c₂.1, c₂.2.1⟩, c₂.2.2⟩
        rw [if_pos c₂', if_pos c₂, hfn]
      · have nc₂' : ¬ (ViewName.name (metaCta r) q hvis = "out_offsets" ∧ q.offset < 4) := fun h =>
          c₂ ⟨(hi₂.mp h.1).1, (hi₂.mp h.1).2, h.2⟩
        rw [if_neg nc₂', if_neg c₂]
        exact DistState.subView_mem_visible σ rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (metaCta r) _ q hvis]
    have nc₁ : ¬ (q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4) := by
      rintro ⟨hsp, hreg, _⟩; apply hvis
      cases q with | mk sp rn off =>
      dsimp only at hsp hreg; subst hsp; subst hreg; exact exact_visible_cta r 0 _ off (Or.inr (Or.inl rfl))
    have nc₂ : ¬ (q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4) := by
      rintro ⟨hsp, hreg, _⟩; apply hvis
      cases q with | mk sp rn off =>
      dsimp only at hsp hreg; subst hsp; subst hreg; exact exact_visible_cta r 0 _ off (Or.inr (Or.inr rfl))
    simp [nc₁, nc₂]

theorem exactComputeOutMetaState_outSplits (stage : Nat) (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (exactRecvSplitsCell stage r k) = .of .nat (p.count k r)) :
    (exactComputeOutMetaState stage r σ).cell (outSplitsCell r s) = .of .nat (p.count s r) := by
  rw [exactComputeOutMetaState_cell]
  simp only [outSplitsCell, s.isLt, and_self, ↓reduceDIte]
  exact hrecv s

theorem exactComputeOutMetaState_outOff (stage : Nat) (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (exactRecvSplitsCell stage r k) = .of .nat (p.count k r)) :
    (exactComputeOutMetaState stage r σ).cell (outOffCell r s) = .of .nat (p.recvOffset r s) := by
  rw [exactComputeOutMetaState_cell]
  simp only [outOffCell, s.isLt, and_self, ↓reduceIte,
    show ("out_offsets" : RegionName) ≠ "out_splits" by decide, false_and, and_false, ↓reduceDIte]
  have hfn : (fun k => if h : k < 4 then readNatOr0 (σ.cell (exactRecvSplitsCell stage r ⟨k, h⟩)) else 0) =
      (fun k => if h : k < 4 then p.count ⟨k, h⟩ r else 0) := by
    funext k; by_cases hk : k < 4 <;> simp [hk, hrecv]
  rw [hfn]; rfl

theorem exactComputeOutMetaState_frame (stage : Nat) (r : Fin 4) (σ : DistState) {q : Addr}
    (hq : q ∉ computeOutMetaWrites r) :
    (exactComputeOutMetaState stage r σ).cell q = σ.cell q := by
  rw [exactComputeOutMetaState_cell]; dsimp only
  by_cases c₁ : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4
  · exfalso; apply hq; refine ⟨⟨q.offset, c₁.2.2⟩, Or.inl ?_⟩
    cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₁.1, c₁.2.1, rfl⟩
  · rw [dif_neg c₁]
    by_cases c₂ : q.space = .global r.val ∧ q.region = "out_offsets" ∧ q.offset < 4
    · exfalso; apply hq; refine ⟨⟨q.offset, c₂.2.2⟩, Or.inr ?_⟩
      cases q; exact Addr.mk.injEq .. |>.mpr ⟨c₂.1, c₂.2.1, rfl⟩
    · rw [if_neg c₂]

theorem exactComputeOutMetaSeg_footprintSound (stage : Nat) (r : Fin 4) :
    (exactComputeOutMetaSeg stage r).FootprintSound where
  frame σ σ' hrun q hq := by cases hrun; exact exactComputeOutMetaState_frame stage r σ hq
  confined σ σ' hrun := by
    cases hrun
    exact ⟨⟨_, rfl⟩, fun a hna _ => exact_sameLocal_setView_other σ r 0 _ a (fun heq => hna (heq ▸ rfl))⟩
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩; cases hrun
    refine ⟨exactComputeOutMetaState stage r σ₂, rfl, ?_, exact_sameLocal_setView_pair σ₁ σ₂ r 0 _ _ hloc⟩
    intro q hq
    have hcnt : (fun k => if h : k < 4 then readNatOr0 (σ₁.cell (exactRecvSplitsCell stage r ⟨k, h⟩)) else 0) =
                (fun k => if h : k < 4 then readNatOr0 (σ₂.cell (exactRecvSplitsCell stage r ⟨k, h⟩)) else 0) := by
      funext k; by_cases hk : k < 4
      · simp only [hk, ↓reduceDIte]; rw [hag (exactRecvSplitsCell stage r ⟨k, hk⟩) ⟨⟨k, hk⟩, Or.inl rfl⟩]
      · simp [hk]
    rw [exactComputeOutMetaState_cell, exactComputeOutMetaState_cell]; dsimp only
    rcases hq with ⟨s, rfl | rfl⟩
    · simp only [outSplitsCell, s.isLt, and_self, ↓reduceDIte]
      exact hag (exactRecvSplitsCell stage r s) ⟨s, Or.inl rfl⟩
    · simp only [outOffCell, s.isLt, and_self, ↓reduceIte,
        show ("out_offsets" : RegionName) ≠ "out_splits" by decide, false_and, and_false, ↓reduceDIte]
      rw [hcnt]

/-! ## 4. Exact Transfers, `SourceExactFlags`, 42-Step / 26-Step Plans, and `sourceExactLaunch` -/

/-- Signalling NBI put of `in_splits[d]` from `metaCta s` into `d`'s `"recv_splits_offsets"`
(`stage * 8 + s`), adding `1` to `d`'s single `exchange_meta_signal` (`metaSigPad d = signal_pad[0]`). -/
def exactSplitPut (stage : Nat) (s d : Fin 4) : Transfer :=
  ⟨[inSplitsCell s d], [exactRecvSplitsCell stage d s], true,
   some ⟨.word (metaSigPad d), .add, 1, .shmem .release⟩⟩

/-- Signalling NBI put of `per_node_offsets[d]` from `metaCta s` into `d`'s `"recv_splits_offsets"`
(`stage * 8 + 4 + s`), adding `1` to `d`'s single `exchange_meta_signal` (`metaSigPad d = signal_pad[0]`). -/
def exactOffsetPut (stage : Nat) (s d : Fin 4) : Transfer :=
  ⟨[perNodeOffCell s d], [exactRecvOffsetsCell stage d s], true,
   some ⟨.word (metaSigPad d), .add, 1, .shmem .release⟩⟩

/-- Single-repair toggle flags on `sourceExactLaunch` for exact negative controls (`#1534` item 4).
Each flag toggles **strictly** its single named repair and nothing else! -/
structure SourceExactFlags where
  /-- C2 (`fixed.py:238`): Hop-1 `quiet()` before `relaySigPad` `ADD 1` (steps 7 & 13 of `pushCta`). -/
  withHop1Quiet : Bool := true
  /-- C4 (`fixed.py:287-288`): relay own-rank `signal_wait_until` on `relaySigPad` (steps 21 & 22 of `metaCta`). -/
  withC4RelayWait : Bool := true
  /-- C12 (`fixed.py:316-317`): reader own-rank `fwd_signal` `EQ 1` waits (steps 34–35 of `metaCta`, 20–21 of `pushCta`). -/
  withC12FwdWait : Bool := true
  /-- C11 (`fixed.py:300`): Hop-2 `quiet()` before `fwdSigPad` `SET 1` (step 27 of `metaCta`). -/
  withHop2Quiet : Bool := true
  deriving DecidableEq

/-- All repairs enabled (matching `all_to_all_vdev_2d_offset_inter_node_fixed.py`). -/
def SourceExactFlags.repaired : SourceExactFlags := {}

/-- Logical step kinds for `metaCta r` (`42` steps/launch, zero `intraBar`). -/
inductive ExactMetaStepKind where
  | c8Zero (idx : Fin 5)
  | c8Quiet
  | peOpenBump
  | peOpenWait
  | buildMetaC1Quiet
  | gr1Bump
  | gr1Wait
  | gr1Membar
  | metaPut (d : Fin 4) (k : Fin 2)
  | c3MetaWait
  | computeOutRelayWait0
  | relayWait1
  | fwdPut (sn : Fin 2) (dLr : Fin 2)
  | c11Hop2Quiet
  | fwdSig (dLr : Fin 2)
  | c5Quiet
  | gr2Bump
  | gr2Wait
  | gr2Membar
  | c12FwdWait (srcLr : Fin 2)
  | c14MetaWait
  | localCopy0C7Quiet
  | gr3Bump
  | gr3Wait
  | peCloseBump
  | peCloseWait
  deriving DecidableEq

/-- Logical step kinds for `pushCta r` (`26` steps/launch). -/
inductive ExactPushStepKind where
  | c1Quiet
  | gr1Bump
  | gr1Wait
  | gr1Membar
  | dataPut (tn : Fin 2) (dLr : Fin 2)
  | pushMembar (tn : Fin 2)
  | hop1Quiet (tn : Fin 2)
  | pushFence (tn : Fin 2)
  | relaySig (tn : Fin 2)
  | c5Quiet
  | gr2Bump
  | gr2Wait
  | gr2Membar
  | c12FwdWait (srcLr : Fin 2)
  | c14MetaWait
  | localCopy1C7Quiet
  | gr3Bump
  | gr3Wait
  deriving DecidableEq

def exactMetaStepKind (s : Fin 42) : ExactMetaStepKind :=
  match s.val with
  | 0 => .c8Zero 0
  | 1 => .c8Zero 1
  | 2 => .c8Zero 2
  | 3 => .c8Zero 3
  | 4 => .c8Zero 4
  | 5 => .c8Quiet
  | 6 => .peOpenBump
  | 7 => .peOpenWait
  | 8 => .buildMetaC1Quiet
  | 9 => .gr1Bump
  | 10 => .gr1Wait
  | 11 => .gr1Membar
  | 12 => .metaPut 0 0
  | 13 => .metaPut 0 1
  | 14 => .metaPut 1 0
  | 15 => .metaPut 1 1
  | 16 => .metaPut 2 0
  | 17 => .metaPut 2 1
  | 18 => .metaPut 3 0
  | 19 => .metaPut 3 1
  | 20 => .c3MetaWait
  | 21 => .computeOutRelayWait0
  | 22 => .relayWait1
  | 23 => .fwdPut 0 0
  | 24 => .fwdPut 0 1
  | 25 => .fwdPut 1 0
  | 26 => .fwdPut 1 1
  | 27 => .c11Hop2Quiet
  | 28 => .fwdSig 0
  | 29 => .fwdSig 1
  | 30 => .c5Quiet
  | 31 => .gr2Bump
  | 32 => .gr2Wait
  | 33 => .gr2Membar
  | 34 => .c12FwdWait 0
  | 35 => .c12FwdWait 1
  | 36 => .c14MetaWait
  | 37 => .localCopy0C7Quiet
  | 38 => .gr3Bump
  | 39 => .gr3Wait
  | 40 => .peCloseBump
  | _ => .peCloseWait

def exactPushStepKind (s : Fin 26) : ExactPushStepKind :=
  match s.val with
  | 0 => .c1Quiet
  | 1 => .gr1Bump
  | 2 => .gr1Wait
  | 3 => .gr1Membar
  | 4 => .dataPut 0 0
  | 5 => .dataPut 0 1
  | 6 => .pushMembar 0
  | 7 => .hop1Quiet 0
  | 8 => .pushFence 0
  | 9 => .relaySig 0
  | 10 => .dataPut 1 0
  | 11 => .dataPut 1 1
  | 12 => .pushMembar 1
  | 13 => .hop1Quiet 1
  | 14 => .pushFence 1
  | 15 => .relaySig 1
  | 16 => .c5Quiet
  | 17 => .gr2Bump
  | 18 => .gr2Wait
  | 19 => .gr2Membar
  | 20 => .c12FwdWait 0
  | 21 => .c12FwdWait 1
  | 22 => .c14MetaWait
  | 23 => .localCopy1C7Quiet
  | 24 => .gr3Bump
  | _ => .gr3Wait

/-- Single-launch step for `metaCta r` (`42` steps/launch). -/
noncomputable def exactMetaStep (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 42) : PlanStep :=
  match exactMetaStepKind s with
  | .c8Zero idx =>
    mkStep (metaCta r) (.bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩)
  | .c8Quiet =>
    mkStep (metaCta r) (.wait (.delivered (metaCta r)) .ge (4 * l) (.shmem .acquire))
  | .peOpenBump =>
    mkStep (metaCta r) (.bump ⟨peBar, .add, 1, .shmem .release⟩)
  | .peOpenWait =>
    mkStep (metaCta r) (.wait peBar .ge ((2 * l + 1) * 4) (.shmem .acquire))
  | .buildMetaC1Quiet =>
    ⟨buildMetaSeg r, ⟨metaCta r, .wait (.delivered (metaCta r)) .ge (4 * l) (.shmem .acquire), .noValue⟩⟩
  | .gr1Bump =>
    mkStep (metaCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr1Wait =>
    mkStep (metaCta r) (.wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire))
  | .gr1Membar =>
    mkStep (metaCta r) (.fence .plain)
  | .metaPut d k =>
    mkStep (metaCta r) (.initiate (if k = 0 then exactSplitPut l r d else exactOffsetPut l r d))
  | .c3MetaWait =>
    mkStep (metaCta r) (.wait (.word (metaSigPad r)) .eq 8 (.shmem .acquire))
  | .computeOutRelayWait0 =>
    ⟨exactComputeOutMetaSeg l r,
     ⟨metaCta r,
      if flags.withC4RelayWait then .wait (.word (relaySigPad r 0)) .ge 1 (.shmem .acquire)
      else .fence .plain, .noValue⟩⟩
  | .relayWait1 =>
    mkStep (metaCta r)
      (if flags.withC4RelayWait then .wait (.word (relaySigPad r 1)) .ge 1 (.shmem .acquire)
       else .fence .plain)
  | .fwdPut sn dLr =>
    mkStep (metaCta r) (.initiate (fwdPut l p (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)))
  | .c11Hop2Quiet =>
    mkStep (metaCta r)
      (if flags.withHop2Quiet then .wait (.delivered (metaCta r)) .ge (4 * l + 4) (.shmem .acquire)
       else .fence .plain)
  | .fwdSig dLr =>
    mkStep (metaCta r)
      (.bump ⟨.word (fwdSigPad (rankOf (nodeOf r) dLr) (localRankOf r)), .set, 1, .shmem .release⟩)
  | .c5Quiet =>
    mkStep (metaCta r) (.wait (.delivered (metaCta r)) .ge (4 * l + 4) (.shmem .acquire))
  | .gr2Bump =>
    mkStep (metaCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr2Wait =>
    mkStep (metaCta r) (.wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire))
  | .gr2Membar =>
    mkStep (metaCta r) (.fence .plain)
  | .c12FwdWait srcLr =>
    mkStep (metaCta r)
      (if flags.withC12FwdWait then .wait (.word (fwdSigPad r srcLr)) .eq 1 (.shmem .acquire)
       else .fence .plain)
  | .c14MetaWait =>
    mkStep (metaCta r) (.wait (.word (metaSigPad r)) .eq 8 (.shmem .acquire))
  | .localCopy0C7Quiet =>
    ⟨localCopySeg l p r 0,
     ⟨metaCta r, .wait (.delivered (metaCta r)) .ge (4 * l + 4) (.shmem .acquire), .noValue⟩⟩
  | .gr3Bump =>
    mkStep (metaCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr3Wait =>
    mkStep (metaCta r) (.wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire))
  | .peCloseBump =>
    mkStep (metaCta r) (.bump ⟨peBar, .add, 1, .shmem .release⟩)
  | .peCloseWait =>
    mkStep (metaCta r) (.wait peBar .ge ((2 * l + 2) * 4) (.shmem .acquire))

/-- Single-launch step for `pushCta r` (`26` steps/launch). -/
noncomputable def exactPushStep (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 26) : PlanStep :=
  match exactPushStepKind s with
  | .c1Quiet =>
    mkStep (pushCta r) (.wait (.delivered (pushCta r)) .ge (4 * l) (.shmem .acquire))
  | .gr1Bump =>
    mkStep (pushCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr1Wait =>
    mkStep (pushCta r) (.wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire))
  | .gr1Membar =>
    mkStep (pushCta r) (.fence .plain)
  | .dataPut tn dLr =>
    ⟨readMetaForPushSeg r (rankOf tn dLr),
     ⟨pushCta r, .initiate (dataPut l p r (rankOf tn dLr)), .noValue⟩⟩
  | .pushMembar _ =>
    mkStep (pushCta r) (.fence .plain)
  | .hop1Quiet tn =>
    mkStep (pushCta r)
      (if flags.withHop1Quiet then
        .wait (.delivered (pushCta r)) .ge (4 * l + if tn = 0 then 2 else 4) (.shmem .acquire)
       else .fence .plain)
  | .pushFence _ =>
    mkStep (pushCta r) (.fence (.shmem .release))
  | .relaySig tn =>
    mkStep (pushCta r)
      (.bump ⟨.word (relaySigPad (relayOf r tn) (nodeOf r)), .add, 1, .shmem .release⟩)
  | .c5Quiet =>
    mkStep (pushCta r) (.wait (.delivered (pushCta r)) .ge (4 * l + 4) (.shmem .acquire))
  | .gr2Bump =>
    mkStep (pushCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr2Wait =>
    mkStep (pushCta r) (.wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire))
  | .gr2Membar =>
    mkStep (pushCta r) (.fence .plain)
  | .c12FwdWait srcLr =>
    mkStep (pushCta r)
      (if flags.withC12FwdWait then .wait (.word (fwdSigPad r srcLr)) .eq 1 (.shmem .acquire)
       else .fence .plain)
  | .c14MetaWait =>
    mkStep (pushCta r) (.wait (.word (metaSigPad r)) .eq 8 (.shmem .acquire))
  | .localCopy1C7Quiet =>
    ⟨localCopySeg l p r 1,
     ⟨pushCta r, .wait (.delivered (pushCta r)) .ge (4 * l + 4) (.shmem .acquire), .noValue⟩⟩
  | .gr3Bump =>
    mkStep (pushCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  | .gr3Wait =>
    mkStep (pushCta r) (.wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire))

noncomputable abbrev exactMetaRepStep (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) : PlanStep :=
  exactMetaStep .repaired p r l s

noncomputable abbrev exactPushRepStep (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) : PlanStep :=
  exactPushStep .repaired p r l s

noncomputable def exactMetaPlan (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4) :
    List PlanStep :=
  (List.range (K * 42)).map fun k =>
    exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩

noncomputable def exactPushPlan (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4) :
    List PlanStep :=
  (List.range (K * 26)).map fun k =>
    exactPushStep flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩

@[simp] theorem exactMetaPlan_length (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4) :
    (exactMetaPlan K flags p r).length = K * 42 := by simp [exactMetaPlan]

@[simp] theorem exactPushPlan_length (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4) :
    (exactPushPlan K flags p r).length = K * 26 := by simp [exactPushPlan]

theorem exactMetaPlan_getElem? (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (exactMetaPlan K flags p r)[k]? =
      if k < K * 42 then some (exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩)
      else none := by
  by_cases hk : k < K * 42 <;> simp [exactMetaPlan, hk]

theorem exactPushPlan_getElem? (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (exactPushPlan K flags p r)[k]? =
      if k < K * 26 then some (exactPushStep flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩)
      else none := by
  by_cases hk : k < K * 26 <;> simp [exactPushPlan, hk]

noncomputable def exactPlanOf (K : Nat) (flags : SourceExactFlags) (p : Params) (a : Agent) :
    List PlanStep :=
  match agentRole a with
  | some (true, r) => exactMetaPlan K flags p r
  | some (false, r) => exactPushPlan K flags p r
  | none => []

/-- **Source-exact D3 launch (`sourceExactLaunch`):** eliminates Divergences (1), (2), and (3)
(unified `"signal_pad"` and `"recv_splits_offsets"`, `SET 1` / `EQ 1` forward signal, single
`exchange_meta_signal` counter `ADD 1 × 8` / `EQ 8`, zero `intraBar`). -/
noncomputable def sourceExactLaunch (K : Nat) (flags : SourceExactFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc => match (exactPlanOf K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (exactPlanOf K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isExactSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fwdNoIntraBarRoster
  cells := w

/-- Multi-launch (`K` launches) fully repaired source-exact D3 launch. -/
noncomputable abbrev sourceExactRepLaunch (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  sourceExactLaunch K .repaired reach p w

/-- Single-launch (`K = 1`) fully repaired source-exact D3 launch. -/
noncomputable abbrev sourceExactSingleLaunch (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  sourceExactRepLaunch 1 reach p w

/-- Slice of emitted events of `metaCta r` in launch `0` from step `lo` through `lo + len - 1`. -/
noncomputable def exactMetaEventsSlice (p : Params) (r : Fin 4) (lo len : Nat) (h : lo + len ≤ 42) :
    List Event :=
  (List.finRange len).map fun i =>
    (exactMetaRepStep p r 0 ⟨lo + i.val, by omega⟩).emit.event

/-- Slice of emitted events of `pushCta r` in launch `0` from step `lo` through `lo + len - 1`. -/
noncomputable def exactPushEventsSlice (p : Params) (r : Fin 4) (lo len : Nat) (h : lo + len ≤ 26) :
    List Event :=
  (List.finRange len).map fun i =>
    (exactPushRepStep p r 0 ⟨lo + i.val, by omega⟩).emit.event

/-! ## 5. Unconditional 7-Field `SoundLaunch` for `sourceExactLaunch` -/

theorem exactMetaStep_sound (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (exactMetaStep flags p r l s).seg.FootprintSound := by
  unfold exactMetaStep
  cases exactMetaStepKind s <;>
    simp [mkStep, idleSeg_footprintSound, buildMetaSeg_footprintSound,
      exactComputeOutMetaSeg_footprintSound, localCopySeg_footprintSound]

theorem exactPushStep_sound (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (exactPushStep flags p r l s).seg.FootprintSound := by
  unfold exactPushStep
  cases exactPushStepKind s <;>
    simp [mkStep, idleSeg_footprintSound, readMetaForPushSeg, readOnlySeg_footprintSound,
      localCopySeg_footprintSound]

theorem exactMetaStep_actor (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (exactMetaStep flags p r l s).emit.actor = metaCta r := by
  unfold exactMetaStep; cases exactMetaStepKind s <;> rfl

theorem exactPushStep_actor (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (exactPushStep flags p r l s).emit.actor = pushCta r := by
  unfold exactPushStep; cases exactPushStepKind s <;> rfl

theorem exactMetaStep_seg_eq (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (exactMetaStep flags p r l s).seg =
      if s.val = 8 then buildMetaSeg r
      else if s.val = 21 then exactComputeOutMetaSeg l r
      else if s.val = 37 then localCopySeg l p r 0
      else idleSeg (metaCta r) := by
  fin_cases s <;> rfl

theorem exactPushStep_seg_eq (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (exactPushStep flags p r l s).seg =
      if s.val = 4 then readMetaForPushSeg r (rankOf 0 0)
      else if s.val = 5 then readMetaForPushSeg r (rankOf 0 1)
      else if s.val = 10 then readMetaForPushSeg r (rankOf 1 0)
      else if s.val = 11 then readMetaForPushSeg r (rankOf 1 1)
      else if s.val = 23 then localCopySeg l p r 1
      else idleSeg (pushCta r) := by
  fin_cases s <;> rfl

def exactMetaPeArr (em : Nat) : Nat :=
  2 * (em / 42) + (if 6 < em % 42 then 1 else 0) + (if 40 < em % 42 then 1 else 0)

def exactMetaGridArr (em : Nat) : Nat :=
  3 * (em / 42) + (if 9 < em % 42 then 1 else 0) +
    (if 31 < em % 42 then 1 else 0) + (if 38 < em % 42 then 1 else 0)

def exactPushGridArr (em : Nat) : Nat :=
  3 * (em / 26) + (if 1 < em % 26 then 1 else 0) +
    (if 17 < em % 26 then 1 else 0) + (if 24 < em % 26 then 1 else 0)

theorem exactMetaStep_bar_bump (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 42) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (exactMetaStep flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    (c = peBar ∧ b = ⟨peBar, .add, 1, .shmem .release⟩ ∧ (s.val = 6 ∨ s.val = 40)) ∨
    (c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧ (s.val = 9 ∨ s.val = 31 ∨ s.val = 38)) := by
  fin_cases s <;>
    simp [exactMetaStep, exactMetaStepKind, mkStep, Event.bump?, exactSigCellOf, metaSigPad,
      relaySigPad, fwdSigPad, exactSplitPut, exactOffsetPut, fwdPut] at hb
  all_goals (try split_ifs at hb)
  all_goals (try cases hb)
  all_goals (try (subst hbc; simp [Counter.IsBarrier] at hc))
  · exact Or.inl ⟨rfl, rfl, Or.inl rfl⟩
  · exact Or.inr ⟨rfl, rfl, Or.inl rfl⟩
  · exact Or.inr ⟨rfl, rfl, Or.inr (Or.inl rfl)⟩
  · exact Or.inr ⟨rfl, rfl, Or.inr (Or.inr rfl)⟩
  · exact Or.inl ⟨rfl, rfl, Or.inr rfl⟩

theorem exactPushStep_bar_bump (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 26) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (exactPushStep flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧ (s.val = 1 ∨ s.val = 17 ∨ s.val = 24) := by
  fin_cases s <;>
    simp [exactPushStep, exactPushStepKind, mkStep, Event.bump?, relaySigPad, dataPut] at hb
  all_goals (try split_ifs at hb)
  all_goals (try cases hb)
  all_goals (try (subst hbc; simp [Counter.IsBarrier] at hc))
  · exact ⟨rfl, rfl, Or.inl rfl⟩
  · exact ⟨rfl, rfl, Or.inr (Or.inl rfl)⟩
  · exact ⟨rfl, rfl, Or.inr (Or.inr rfl)⟩

theorem exactMetaStep_bar_wait (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 42) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (exactMetaStep flags p r l s).emit.event = .wait c cmp n m) :
    (c = peBar ∧ cmp = .ge ∧ m = .shmem .acquire ∧
      ((s.val = 7 ∧ n = (2 * l + 1) * 4) ∨ (s.val = 41 ∧ n = (2 * l + 2) * 4))) ∨
    (c = gridBar r ∧ cmp = .ge ∧ m = .atomic .gpu .acquire ∧
      ((s.val = 10 ∧ n = (3 * l + 1) * 2) ∨ (s.val = 32 ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 39 ∧ n = (3 * l + 3) * 2))) := by
  fin_cases s <;>
    simp [exactMetaStep, exactMetaStepKind, mkStep, exactSigCellOf, metaSigPad, relaySigPad, fwdSigPad] at hw
  all_goals (try split_ifs at hw)
  all_goals (try (rcases hw with ⟨rfl, rfl, rfl, rfl⟩))
  all_goals (try (simp [Counter.IsBarrier] at hc))
  · exact Or.inl ⟨rfl, rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
  · exact Or.inr ⟨rfl, rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
  · exact Or.inr ⟨rfl, rfl, rfl, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
  · exact Or.inr ⟨rfl, rfl, rfl, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩
  · exact Or.inl ⟨rfl, rfl, rfl, Or.inr ⟨rfl, rfl⟩⟩

theorem exactPushStep_bar_wait (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 26) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (exactPushStep flags p r l s).emit.event = .wait c cmp n m) :
    c = gridBar r ∧ cmp = .ge ∧ m = .atomic .gpu .acquire ∧
      ((s.val = 2 ∧ n = (3 * l + 1) * 2) ∨ (s.val = 18 ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 25 ∧ n = (3 * l + 3) * 2)) := by
  fin_cases s <;>
    simp [exactPushStep, exactPushStepKind, mkStep, metaSigPad, relaySigPad] at hw
  all_goals (try split_ifs at hw)
  all_goals (try (rcases hw with ⟨rfl, rfl, rfl, rfl⟩))
  all_goals (try (simp [Counter.IsBarrier] at hc))
  · exact ⟨rfl, rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
  · exact ⟨rfl, rfl, rfl, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
  · exact ⟨rfl, rfl, rfl, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩

private theorem peBar_ne_gridBar' (r : Fin 4) : peBar ≠ gridBar r := by
  fin_cases r <;> decide

private theorem gridBar_inj' {r₁ r₂ : Fin 4} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> simp_all [gridBar]

private theorem exactMetaPeArr_succ (k : Nat) :
    exactMetaPeArr (k + 1) = exactMetaPeArr k + if k % 42 = 6 ∨ k % 42 = 40 then 1 else 0 := by
  unfold exactMetaPeArr
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem exactMetaGridArr_succ (k : Nat) :
    exactMetaGridArr (k + 1) = exactMetaGridArr k + if k % 42 = 9 ∨ k % 42 = 31 ∨ k % 42 = 38 then 1 else 0 := by
  unfold exactMetaGridArr
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem exactPushGridArr_succ (k : Nat) :
    exactPushGridArr (k + 1) = exactPushGridArr k + if k % 26 = 1 ∨ k % 26 = 17 ∨ k % 26 = 24 then 1 else 0 := by
  unfold exactPushGridArr
  have h1 : (k + 1) / 26 = if k % 26 = 25 then k / 26 + 1 else k / 26 := by split_ifs <;> omega
  have h2 : (k + 1) % 26 = if k % 26 = 25 then 0 else k % 26 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem exactMetaPeArr_le_of_step (k : Nat) :
    (k % 42 = 6 → exactMetaPeArr k = 2 * (k / 42)) ∧
    (k % 42 = 7 → exactMetaPeArr k = 2 * (k / 42) + 1) ∧
    (k % 42 = 40 → exactMetaPeArr k = 2 * (k / 42) + 1) ∧
    (k % 42 = 41 → exactMetaPeArr k = 2 * (k / 42) + 2) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;> simp [exactMetaPeArr, h]

private theorem exactMetaGridArr_of_step (k : Nat) :
    (k % 42 = 9 → exactMetaGridArr k = 3 * (k / 42)) ∧
    (k % 42 = 10 → exactMetaGridArr k = 3 * (k / 42) + 1) ∧
    (k % 42 = 31 → exactMetaGridArr k = 3 * (k / 42) + 1) ∧
    (k % 42 = 32 → exactMetaGridArr k = 3 * (k / 42) + 2) ∧
    (k % 42 = 38 → exactMetaGridArr k = 3 * (k / 42) + 2) ∧
    (k % 42 = 39 → exactMetaGridArr k = 3 * (k / 42) + 3) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
    simp [exactMetaGridArr, h]

private theorem exactPushGridArr_of_step (k : Nat) :
    (k % 26 = 1 → exactPushGridArr k = 3 * (k / 26)) ∧
    (k % 26 = 2 → exactPushGridArr k = 3 * (k / 26) + 1) ∧
    (k % 26 = 17 → exactPushGridArr k = 3 * (k / 26) + 1) ∧
    (k % 26 = 18 → exactPushGridArr k = 3 * (k / 26) + 2) ∧
    (k % 26 = 24 → exactPushGridArr k = 3 * (k / 26) + 2) ∧
    (k % 26 = 25 → exactPushGridArr k = 3 * (k / 26) + 3) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
    simp [exactPushGridArr, h]

private theorem exactMetaStep_agent (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (exactMetaStep flags p r l s).seg.agent = metaCta r := by
  unfold exactMetaStep; cases exactMetaStepKind s <;> rfl

private theorem exactPushStep_agent (flags : SourceExactFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (exactPushStep flags p r l s).seg.agent = pushCta r := by
  unfold exactPushStep; cases exactPushStepKind s <;> rfl

private theorem exactPlanOf_step_props (K : Nat) (flags : SourceExactFlags) (p : Params) (a : Agent)
    {st : PlanStep} (hst : st ∈ exactPlanOf K flags p a) :
    st.seg.FootprintSound ∧ st.seg.agent = a ∧ st.emit.actor = a := by
  unfold exactPlanOf at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; cases hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact ⟨exactPushStep_sound flags p r _ _, exactPushStep_agent flags p r _ _, exactPushStep_actor flags p r _ _⟩
    · simp only [↓reduceIte] at ha; subst ha
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact ⟨exactMetaStep_sound flags p r _ _, exactMetaStep_agent flags p r _ _, exactMetaStep_actor flags p r _ _⟩

private theorem exactPlanOf_transfer_not_barrier (K : Nat) (flags : SourceExactFlags) (p : Params) (a : Agent)
    {st : PlanStep} (hst : st ∈ exactPlanOf K flags p a) {t : Transfer}
    (heq : st.emit.event = .initiate t) {b : Bump} (hb : t.completion = some b) :
    ¬ b.counter.IsBarrier := by
  unfold exactPlanOf at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; cases hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      change (exactPushStep flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).emit.event = .initiate t at heq
      unfold exactPushStep at heq
      cases hk : exactPushStepKind ⟨k % 26, Nat.mod_lt _ (by decide)⟩ <;>
        rw [hk] at heq <;> simp [mkStep, dataPut] at heq
      all_goals (try split_ifs at heq)
      all_goals (try cases heq)
      all_goals (simp at hb; subst hb; simp [Counter.IsBarrier])
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      change (exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).emit.event = .initiate t at heq
      unfold exactMetaStep at heq
      cases hk : exactMetaStepKind ⟨k % 42, Nat.mod_lt _ (by decide)⟩ <;>
        rw [hk] at heq <;> simp [mkStep, exactSplitPut, exactOffsetPut, fwdPut] at heq
      all_goals (try split_ifs at heq)
      all_goals (try cases heq)
      all_goals (simp at hb; subst hb; simp [Counter.IsBarrier])

private theorem countP_exactMetaPlan_bar (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4)
    {k : Nat} (hk : k ≤ K * 42) {c : Counter} (hc : c.IsBarrier) :
    (((exactMetaPlan K flags p r).take k).map (fun s => (metaCta r, s.emit.event))).countP
        (fun x => decide (x.1 = metaCta r ∧ x.2.bump?.map Bump.counter = some c)) =
      if c = peBar then exactMetaPeArr k
      else if c = gridBar r then exactMetaGridArr k
      else 0 := by
  induction k with
  | zero => simp [exactMetaPeArr, exactMetaGridArr]
  | succ k ih =>
    have hlt : k < K * 42 := by omega
    rw [List.take_add_one, exactMetaPlan_getElem?, if_pos hlt]
    simp only [Option.toList_some, List.map_append, List.map_singleton, List.countP_append,
      List.countP_cons, List.countP_nil]
    rw [ih (Nat.le_of_lt hlt)]
    have hstep : ((exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some c) →
        (c = peBar ∧ (k % 42 = 6 ∨ k % 42 = 40)) ∨ (c = gridBar r ∧ (k % 42 = 9 ∨ k % 42 = 31 ∨ k % 42 = 38)) := by
      intro hbm
      obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hbm
      rcases exactMetaStep_bar_bump flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ hc hb rfl with
        ⟨hc', _, h⟩ | ⟨hc', _, h⟩
      · exact Or.inl ⟨hc', h⟩
      · exact Or.inr ⟨hc', h⟩
    by_cases hpe : c = peBar
    · subst hpe
      rw [if_pos rfl, if_pos rfl, exactMetaPeArr_succ]
      congr 1
      by_cases hm : k % 42 = 6 ∨ k % 42 = 40
      · rw [if_pos hm]
        rcases hm with h | h <;>
          simp [h, exactMetaStep, exactMetaStepKind, mkStep, Event.bump?]
      · rw [if_neg hm]
        have hfalse : ¬ ((exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some peBar) := by
          intro hbm
          rcases hstep hbm with ⟨_, h6 | h40⟩ | ⟨hne, _⟩
          · exact hm (Or.inl h6)
          · exact hm (Or.inr h40)
          · exact peBar_ne_gridBar' r hne
        simp [hfalse]
    · rw [if_neg hpe, if_neg hpe]
      by_cases hgr : c = gridBar r
      · subst hgr
        rw [if_pos rfl, if_pos rfl, exactMetaGridArr_succ]
        congr 1
        by_cases hm : k % 42 = 9 ∨ k % 42 = 31 ∨ k % 42 = 38
        · rw [if_pos hm]
          rcases hm with h | h | h <;>
            simp [h, exactMetaStep, exactMetaStepKind, mkStep, Event.bump?]
        · rw [if_neg hm]
          have hfalse : ¬ ((exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some (gridBar r)) := by
            intro hbm
            rcases hstep hbm with ⟨hne, _⟩ | ⟨_, h9 | h31 | h38⟩
            · exact peBar_ne_gridBar' r hne.symm
            · exact hm (Or.inl h9)
            · exact hm (Or.inr (Or.inl h31))
            · exact hm (Or.inr (Or.inr h38))
          simp [hfalse]
      · rw [if_neg hgr, if_neg hgr, Nat.zero_add]
        have hfalse : ¬ ((exactMetaStep flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some c) := by
          intro hbm
          rcases hstep hbm with ⟨heq, _⟩ | ⟨heq, _⟩
          · exact hpe heq
          · exact hgr heq
        simp [hfalse]

private theorem countP_exactPushPlan_bar (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4)
    {k : Nat} (hk : k ≤ K * 26) {c : Counter} (hc : c.IsBarrier) :
    (((exactPushPlan K flags p r).take k).map (fun s => (pushCta r, s.emit.event))).countP
        (fun x => decide (x.1 = pushCta r ∧ x.2.bump?.map Bump.counter = some c)) =
      if c = gridBar r then exactPushGridArr k else 0 := by
  induction k with
  | zero => simp [exactPushGridArr]
  | succ k ih =>
    have hlt : k < K * 26 := by omega
    rw [List.take_add_one, exactPushPlan_getElem?, if_pos hlt]
    simp only [Option.toList_some, List.map_append, List.map_singleton, List.countP_append,
      List.countP_cons, List.countP_nil]
    rw [ih (Nat.le_of_lt hlt)]
    have hstep : ((exactPushStep flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some c) →
        c = gridBar r ∧ (k % 26 = 1 ∨ k % 26 = 17 ∨ k % 26 = 24) := by
      intro hbm
      obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hbm
      obtain ⟨hc', _, h⟩ := exactPushStep_bar_bump flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ hc hb rfl
      exact ⟨hc', h⟩
    by_cases hgr : c = gridBar r
    · subst hgr
      rw [if_pos rfl, if_pos rfl, exactPushGridArr_succ]
      congr 1
      by_cases hm : k % 26 = 1 ∨ k % 26 = 17 ∨ k % 26 = 24
      · rw [if_pos hm]
        rcases hm with h | h | h <;>
          simp [h, exactPushStep, exactPushStepKind, mkStep, Event.bump?]
      · rw [if_neg hm]
        have hfalse : ¬ ((exactPushStep flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some (gridBar r)) := by
          intro hbm
          obtain ⟨_, h1 | h17 | h24⟩ := hstep hbm
          · exact hm (Or.inl h1)
          · exact hm (Or.inr (Or.inl h17))
          · exact hm (Or.inr (Or.inr h24))
        simp [hfalse]
    · rw [if_neg hgr, if_neg hgr, Nat.zero_add]
      have hfalse : ¬ ((exactPushStep flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).emit.event.bump?.map Bump.counter = some c) := by
        intro hbm
        exact hgr (hstep hbm).1
      simp [hfalse]

private theorem exact_mem_take_of_lt {α : Type _} {xs : List α} {k j : Nat} {x : α}
    (hj : j < k) (hget : xs[j]? = some x) : x ∈ xs.take k := by
  obtain ⟨hjl, rfl⟩ := List.getElem?_eq_some_iff.mp hget
  refine List.mem_iff_getElem.mpr ⟨j, by simp [hj, hjl], ?_⟩
  simp [List.getElem_take]

private def ExactStepBarrierOk (a : Agent) (plan : List PlanStep) (k : Nat) (st : PlanStep) : Prop :=
  ∀ c, c.IsBarrier →
    let arr := ((plan.take k).map (fun s => (a, s.emit.event))).countP
      (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c))
    (∀ b, st.emit.event.bump? = some b → b.counter = c →
      ∃ members m, fwdNoIntraBarRoster c = some members ∧ members.Nodup ∧
        a ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
        (arr = 0 ∨ ∃ m', (a, .wait c .ge (arr * members.length) m') ∈
          (plan.take k).map (fun s => (a, s.emit.event)))) ∧
    (∀ cmp n m members, st.emit.event = .wait c cmp n m → fwdNoIntraBarRoster c = some members →
      a ∈ members ∧ cmp = .ge ∧ 0 < arr ∧ n = arr * members.length)

private theorem exactMetaPlan_barrierOk (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (exactMetaPlan K flags p r)[k]? = some st) :
    ExactStepBarrierOk (metaCta r) (exactMetaPlan K flags p r) k st := by
  rw [exactMetaPlan_getElem?] at hget
  split_ifs at hget with hkLt
  cases hget
  intro c hc
  dsimp only
  rw [countP_exactMetaPlan_bar K flags p r (Nat.le_of_lt hkLt) hc]
  have hrPe : metaCta r ∈ peRoster := by fin_cases r <;> simp [peRoster]
  have hrGr : metaCta r ∈ gridRoster r := by simp [gridRoster]
  constructor
  · intro b hb hbc
    rcases exactMetaStep_bar_bump flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ hc hb hbc with
      ⟨rfl, rfl, h6 | h40⟩ | ⟨rfl, rfl, h9 | h31 | h38⟩
    · refine ⟨peRoster, .shmem .release, fwdNoIntraBarRoster_peBar, peRoster_nodup, hrPe, rfl, ?_⟩
      rw [if_pos rfl, (exactMetaPeArr_le_of_step k).1 h6]
      cases hq : k / 42 with
      | zero => exact Or.inl rfl
      | succ l' =>
        right
        refine ⟨.shmem .acquire, List.mem_map.mpr ⟨exactMetaStep flags p r l' ⟨41, by decide⟩,
          exact_mem_take_of_lt (j := l' * 42 + 41) (by omega) ?_, ?_⟩⟩
        · rw [exactMetaPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 42 + 41) / 42 = l' := by omega
          have hm : (l' * 42 + 41) % 42 = 41 := by omega
          simp [hd, hm]
        · simp [exactMetaStep, exactMetaStepKind, mkStep, peRoster]; omega
    · refine ⟨peRoster, .shmem .release, fwdNoIntraBarRoster_peBar, peRoster_nodup, hrPe, rfl, ?_⟩
      rw [if_pos rfl, (exactMetaPeArr_le_of_step k).2.2.1 h40]
      have hm40 : k % 42 = 40 := h40
      right
      refine ⟨.shmem .acquire, List.mem_map.mpr ⟨exactMetaStep flags p r (k / 42) ⟨7, by decide⟩,
        exact_mem_take_of_lt (j := (k / 42) * 42 + 7) (by omega) ?_, ?_⟩⟩
      · rw [exactMetaPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 42) * 42 + 7) / 42 = k / 42 := by omega
        have hm : ((k / 42) * 42 + 7) % 42 = 7 := by omega
        simp [hd, hm]
      · simp [exactMetaStep, exactMetaStepKind, mkStep, peRoster]
    · refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar' r).symm, if_pos rfl, (exactMetaGridArr_of_step k).1 h9]
      cases hq : k / 42 with
      | zero => exact Or.inl rfl
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨exactMetaStep flags p r l' ⟨39, by decide⟩,
          exact_mem_take_of_lt (j := l' * 42 + 39) (by omega) ?_, ?_⟩⟩
        · rw [exactMetaPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 42 + 39) / 42 = l' := by omega
          have hm : (l' * 42 + 39) % 42 = 39 := by omega
          simp [hd, hm]
        · simp [exactMetaStep, exactMetaStepKind, mkStep, gridRoster]; omega
    · refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar' r).symm, if_pos rfl, (exactMetaGridArr_of_step k).2.2.1 h31]
      have hm31 : k % 42 = 31 := h31
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨exactMetaStep flags p r (k / 42) ⟨10, by decide⟩,
        exact_mem_take_of_lt (j := (k / 42) * 42 + 10) (by omega) ?_, ?_⟩⟩
      · rw [exactMetaPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 42) * 42 + 10) / 42 = k / 42 := by omega
        have hm : ((k / 42) * 42 + 10) % 42 = 10 := by omega
        simp [hd, hm]
      · simp [exactMetaStep, exactMetaStepKind, mkStep, gridRoster]
    · refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrGr, rfl, ?_⟩
      rw [if_neg (peBar_ne_gridBar' r).symm, if_pos rfl, (exactMetaGridArr_of_step k).2.2.2.2.1 h38]
      have hm38 : k % 42 = 38 := h38
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨exactMetaStep flags p r (k / 42) ⟨32, by decide⟩,
        exact_mem_take_of_lt (j := (k / 42) * 42 + 32) (by omega) ?_, ?_⟩⟩
      · rw [exactMetaPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 42) * 42 + 32) / 42 = k / 42 := by omega
        have hm : ((k / 42) * 42 + 32) % 42 = 32 := by omega
        simp [hd, hm]
      · simp [exactMetaStep, exactMetaStepKind, mkStep, gridRoster]
  · intro cmp n m members hw hros
    rcases exactMetaStep_bar_wait flags p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ hc hw with
      ⟨rfl, rfl, rfl, ⟨h7, rfl⟩ | ⟨h41, rfl⟩⟩ | ⟨rfl, rfl, rfl, ⟨h10, rfl⟩ | ⟨h32, rfl⟩ | ⟨h39, rfl⟩⟩
    · rw [fwdNoIntraBarRoster_peBar] at hros; cases hros
      rw [if_pos rfl, (exactMetaPeArr_le_of_step k).2.1 h7]
      exact ⟨hrPe, rfl, by omega, by simp [peRoster]⟩
    · rw [fwdNoIntraBarRoster_peBar] at hros; cases hros
      rw [if_pos rfl, (exactMetaPeArr_le_of_step k).2.2.2 h41]
      exact ⟨hrPe, rfl, by omega, by simp [peRoster]⟩
    · rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar' r).symm, if_pos rfl, (exactMetaGridArr_of_step k).2.1 h10]
      exact ⟨hrGr, rfl, by omega, by simp [gridRoster]⟩
    · rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar' r).symm, if_pos rfl, (exactMetaGridArr_of_step k).2.2.2.1 h32]
      exact ⟨hrGr, rfl, by omega, by simp [gridRoster]⟩
    · rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      rw [if_neg (peBar_ne_gridBar' r).symm, if_pos rfl, (exactMetaGridArr_of_step k).2.2.2.2.2 h39]
      exact ⟨hrGr, rfl, by omega, by simp [gridRoster]⟩

private theorem exactPushPlan_barrierOk (K : Nat) (flags : SourceExactFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (exactPushPlan K flags p r)[k]? = some st) :
    ExactStepBarrierOk (pushCta r) (exactPushPlan K flags p r) k st := by
  rw [exactPushPlan_getElem?] at hget
  split_ifs at hget with hkLt
  cases hget
  intro c hc
  dsimp only
  rw [countP_exactPushPlan_bar K flags p r (Nat.le_of_lt hkLt) hc]
  have hrGr : pushCta r ∈ gridRoster r := by simp [gridRoster]
  constructor
  · intro b hb hbc
    obtain ⟨rfl, rfl, h1 | h17 | h24⟩ :=
      exactPushStep_bar_bump flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ hc hb hbc
    · refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrGr, rfl, ?_⟩
      rw [if_pos rfl, (exactPushGridArr_of_step k).1 h1]
      cases hq : k / 26 with
      | zero => exact Or.inl rfl
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨exactPushStep flags p r l' ⟨25, by decide⟩,
          exact_mem_take_of_lt (j := l' * 26 + 25) (by omega) ?_, ?_⟩⟩
        · rw [exactPushPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 26 + 25) / 26 = l' := by omega
          have hm : (l' * 26 + 25) % 26 = 25 := by omega
          simp [hd, hm]
        · simp [exactPushStep, exactPushStepKind, mkStep, gridRoster]; omega
    · refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrGr, rfl, ?_⟩
      rw [if_pos rfl, (exactPushGridArr_of_step k).2.2.1 h17]
      have hm17 : k % 26 = 17 := h17
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨exactPushStep flags p r (k / 26) ⟨2, by decide⟩,
        exact_mem_take_of_lt (j := (k / 26) * 26 + 2) (by omega) ?_, ?_⟩⟩
      · rw [exactPushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 26) * 26 + 2) / 26 = k / 26 := by omega
        have hm : ((k / 26) * 26 + 2) % 26 = 2 := by omega
        simp [hd, hm]
      · simp [exactPushStep, exactPushStepKind, mkStep, gridRoster]
    · refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrGr, rfl, ?_⟩
      rw [if_pos rfl, (exactPushGridArr_of_step k).2.2.2.2.1 h24]
      have hm24 : k % 26 = 24 := h24
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨exactPushStep flags p r (k / 26) ⟨18, by decide⟩,
        exact_mem_take_of_lt (j := (k / 26) * 26 + 18) (by omega) ?_, ?_⟩⟩
      · rw [exactPushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 26) * 26 + 18) / 26 = k / 26 := by omega
        have hm : ((k / 26) * 26 + 18) % 26 = 18 := by omega
        simp [hd, hm]
      · simp [exactPushStep, exactPushStepKind, mkStep, gridRoster]
  · intro cmp n m members hw hros
    obtain ⟨rfl, rfl, rfl, ⟨h2, rfl⟩ | ⟨h18, rfl⟩ | ⟨h25, rfl⟩⟩ :=
      exactPushStep_bar_wait flags p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ hc hw
    · rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      rw [if_pos rfl, (exactPushGridArr_of_step k).2.1 h2]
      exact ⟨hrGr, rfl, by omega, by simp [gridRoster]⟩
    · rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      rw [if_pos rfl, (exactPushGridArr_of_step k).2.2.2.1 h18]
      exact ⟨hrGr, rfl, by omega, by simp [gridRoster]⟩
    · rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      rw [if_pos rfl, (exactPushGridArr_of_step k).2.2.2.2.2 h25]
      exact ⟨hrGr, rfl, by omega, by simp [gridRoster]⟩

private theorem exactPlanOf_barrierOk (K : Nat) (flags : SourceExactFlags) (p : Params) (a : Agent)
    {k : Nat} {st : PlanStep} (hget : (exactPlanOf K flags p a)[k]? = some st) :
    ExactStepBarrierOk a (exactPlanOf K flags p a) k st := by
  unfold exactPlanOf at hget ⊢
  cases hr : agentRole a with
  | none => rw [hr] at hget; simp at hget
  | some pair =>
    rw [hr] at hget; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      exact exactPushPlan_barrierOk K flags p r hget
    · simp only [↓reduceIte] at ha; subst ha
      exact exactMetaPlan_barrierOk K flags p r hget

private def exactProgEmits (h : History) (a : Agent) : List Emission :=
  h.filterMap fun
    | .issued prog e => if prog = a then some e else none
    | _ => none

private theorem exactProgEmits_append (h₁ h₂ : History) (a : Agent) :
    exactProgEmits (h₁ ++ h₂) a = exactProgEmits h₁ a ++ exactProgEmits h₂ a :=
  List.filterMap_append

private def ExactPlanPosInv (K : Nat) (flags : SourceExactFlags) (p : Params) (s : Config Nat) : Prop :=
  (∀ a, match s.pc a with
    | none =>
      (agentRole a = none ∧ exactProgEmits s.history a = []) ∨
      ((agentRole a).isSome = true ∧ exactProgEmits s.history a = (exactPlanOf K flags p a).map PlanStep.emit)
    | some (.ready idx) =>
      (agentRole a).isSome = true ∧ idx ≤ (exactPlanOf K flags p a).length ∧
      exactProgEmits s.history a = ((exactPlanOf K flags p a).map PlanStep.emit).take idx
    | some (.waiting h t k) =>
      (agentRole a).isSome = true ∧ ∃ idx st, (exactPlanOf K flags p a)[idx]? = some st ∧
        h = st.emit ∧ t = [] ∧ (∀ vs, k vs = idx + 1) ∧
        exactProgEmits s.history a = ((exactPlanOf K flags p a).map PlanStep.emit).take idx) ∧
  (∀ o ∈ s.history, ∀ a, o.program? = some a → (agentRole a).isSome = true ∧ o.owner = a) ∧
  (∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier)

private theorem exact_trace_arrivals_eq {K flags p s a c}
    (hinv : ExactPlanPosInv K flags p s) (hc : c.IsBarrier)
    (hdeliv : ∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) :
    Trace.arrivals s.trace a c =
      ((exactProgEmits s.history a).map (fun e => (a, e.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
  unfold Trace.arrivals Machine.trace exactProgEmits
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

private theorem exact_mem_trace_of_mem_emits {K flags p s a e}
    (hinv : ExactPlanPosInv K flags p s) (he : e ∈ exactProgEmits s.history a) :
    (a, e.event) ∈ s.trace := by
  unfold exactProgEmits at he
  obtain ⟨o, ho, hsome⟩ := List.mem_filterMap.mp he
  cases o with
  | segment _ _ _ | delivered _ _ _ => simp at hsome
  | issued prog x =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hsome
    obtain ⟨rfl, rfl⟩ := hsome
    have hact : x.actor = prog := (hinv.2.1 _ ho prog rfl).2
    exact List.mem_filterMap.mpr ⟨.issued prog x, ho, by simp [Occurrence.event?, hact]⟩

private theorem exact_roster_append_one {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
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

private theorem exact_planPos_and_roster_run (K : Nat) (flags : SourceExactFlags) (reach : ShmemReach)
    (p : Params) (cw : CellWrites) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (sourceExactLaunch K flags reach p cw) ((sourceExactLaunch K flags reach p cw).initial init) sched f) :
    ExactPlanPosInv K flags p f ∧
    (∀ o ∈ f.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    RosterDiscipline (sourceExactLaunch K flags reach p cw) f.trace := by
  let L := sourceExactLaunch K flags reach p cw
  suffices h : ∀ {s t : Config Nat} {cs}, Run L s cs t →
      (ExactPlanPosInv K flags p s ∧
       (∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline L s.trace) →
      (ExactPlanPosInv K flags p t ∧
       (∀ o ∈ t.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline L t.trace) by
    refine h run ⟨⟨?_, by simp [Launch.initial], by simp [Launch.initial]⟩,
      by simp [Launch.initial], fun pre x post heq => by simp [Launch.initial, Machine.trace] at heq⟩
    intro a; simp only [Launch.initial, sourceExactLaunch]
    cases hr : agentRole a <;> simp [exactProgEmits]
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
        · subst hba; simp only [Function.update_self, L, sourceExactLaunch]
          cases hget : (exactPlanOf K flags p b)[pc]? with
          | none =>
            simp only [Next.cursor]; right
            have heqLen : pc = (exactPlanOf K flags p b).length := by
              have := List.getElem?_eq_none_iff.mp hget; omega
            refine ⟨hact, ?_⟩; rw [exactProgEmits_append, hpref, heqLen]; simp [exactProgEmits]
          | some st =>
            simp only [Next.cursor]
            refine ⟨hact, pc, st, hget, rfl, ?_, fun _ => rfl, ?_⟩
            · simp
            · rw [exactProgEmits_append, hpref]; simp [exactProgEmits]
        · simp only [Function.update_of_ne hba]
          have hpb := hpos.1 b
          cases hpc : s.pc b with
          | none => rw [hpc] at hpb; simpa [exactProgEmits_append, exactProgEmits] using hpb
          | some cur => rw [hpc] at hpb; cases cur <;> simpa [exactProgEmits_append, exactProgEmits] using hpb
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
      obtain ⟨hact, idx, st, hget, rfl, rfl, hk, hpref⟩ := hpa
      cases events with
      | cons _ _ _ fire_ rest =>
        cases rest
        have hstProp := exactPlanOf_step_props K flags p a (List.mem_of_getElem? hget)
        have hidxLt : idx < (exactPlanOf K flags p a).length := (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
        · intro b
          by_cases hba : b = a
          · subst hba; simp only [Function.update_self, hk]
            refine ⟨hact, hidxLt, ?_⟩
            rw [exactProgEmits_append, hpref]
            simp only [exactProgEmits, List.filterMap_cons, List.filterMap_nil, ↓reduceIte]
            rw [List.take_add_one, List.getElem?_map, hget]; rfl
          · simp only [Function.update_of_ne hba]
            have hpb := hpos.1 b
            have hneProg : exactProgEmits (s.history ++ [.issued a st.emit]) b = exactProgEmits s.history b := by
              rw [exactProgEmits_append]; simp [exactProgEmits, Ne.symm hba]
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
            · exact exactPlanOf_transfer_not_barrier K flags p a (List.mem_of_getElem? hget) (by rw [hEm]) hb'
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
          apply exact_roster_append_one hros
          intro c hc
          have hbar := exactPlanOf_barrierOk K flags p a hget c hc
          have harrEq : Trace.arrivals s.trace a c =
              (((exactPlanOf K flags p a).take idx).map (fun s => (a, s.emit.event))).countP
                (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
            rw [exact_trace_arrivals_eq hpos hc hdel, hpref, ← List.map_take, List.map_map]; rfl
          have hinit0 : L.initialCount c = 0 := by
            cases c <;> simp [Counter.IsBarrier, Launch.initialCount, L, sourceExactLaunch] at hc ⊢
          constructor
          · intro b hb hbc
            obtain ⟨members, m, hrm, hnd, ham, hbeq, hprev⟩ := hbar.1 b hb hbc
            refine ⟨members, m, hrm, hnd, hinit0, ham, hbeq, ?_⟩
            rw [harrEq]
            rcases hprev with h0 | ⟨m', hm'⟩
            · exact Or.inl h0
            · right; refine ⟨m', ?_⟩
              obtain ⟨st', hst', hpair⟩ := List.mem_map.mp hm'
              have hEm : st'.emit ∈ exactProgEmits s.history a := by
                rw [hpref, ← List.map_take]; exact List.mem_map.mpr ⟨st', hst', rfl⟩
              have htrMem := exact_mem_trace_of_mem_emits hpos hEm
              have heqEv : st'.emit.event = .wait c .ge _ m' := congrArg Prod.snd hpair
              simpa [heqEv] using htrMem
          · intro cmp n m members hw hrm
            rw [harrEq]; exact hbar.2 cmp n m members hw hrm
    | @deliver pre post o b old hout hbound _ _ _ _ _ =>
      have hnb : ¬ b.counter.IsBarrier := hpos.2.2 o (by rw [hout]; simp) b hbound
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro a'
        have hpa := hpos.1 a'
        have hpeq : exactProgEmits (s.history ++ [.delivered o.owner o.transfer o.start]) a' = exactProgEmits s.history a' := by
          rw [exactProgEmits_append]; simp [exactProgEmits]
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
        apply exact_roster_append_one hros
        intro c hc
        constructor
        · intro b' hb' hbc
          simp only [Event.bump?, hbound, Option.some.injEq] at hb'
          subst hb'; subst hbc; exact absurd hc hnb
        · intro _ _ _ _ hw; cases hw

private theorem exact_agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- **Unconditional 7-field `SoundLaunch`** for `sourceExactLaunch K flags reach p w` (covering
both the repaired launch and all 4 single-repair negative controls), including M2
`RosterDiscipline` on `peBar` and `gridBar 0..3` (zero `intraBar`). -/
theorem sourceExactLaunch_sound (K : Nat) (flags : SourceExactFlags) (reach : ShmemReach)
    (p : Params) (cw : CellWrites) :
    SoundLaunch (sourceExactLaunch K flags reach p cw) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    dsimp [sourceExactLaunch]
    cases hget : (exactPlanOf K flags p a)[pc]? with
    | none => exact idleSeg_footprintSound a
    | some st => exact (exactPlanOf_step_props K flags p a (List.mem_of_getElem? hget)).1
  pidLength a c hstart hcta := by
    dsimp [sourceExactLaunch] at hstart ⊢
    split_ifs at hstart with hr
    · obtain ⟨⟨isMeta, r⟩, hrole⟩ := Option.isSome_iff_exists.mp hr
      have ha := agentRole_eq_some_iff.mp hrole
      cases isMeta <;> simp [metaCta, pushCta] at ha <;> subst ha <;> simp [Agent.cta?] at hcta <;> subst hcta <;> rfl
    · cases hstart
  groups a pc _ h t k hnext := by
    dsimp [sourceExactLaunch] at hnext
    cases hg : (exactPlanOf K flags p a)[pc]? with
    | none => simp [hg] at hnext
    | some st =>
      simp only [hg, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, fun x hx => ?_⟩
      simp only [List.mem_singleton] at hx; subst hx
      rw [(exactPlanOf_step_props K flags p a (List.mem_of_getElem? hg)).2.2]
      exact exact_agent_within_refl a
  nestedPath _ _ _ run x hx y hy a hpx hpy := by
    have hinv := (exact_planPos_and_roster_run K flags reach p cw run).1
    have hx' := (hinv.2.1 x hx a hpx).2
    have hy' := (hinv.2.1 y hy a hpy).2
    rw [hx', hy']; exact Or.inl (exact_agent_within_refl a)
  uniqueThreadPath _ _ _ run x hx _ _ c g t hxo _ a _ hpx _ := by
    have hinv := (exact_planPos_and_roster_run K flags reach p cw run).1
    obtain ⟨hact, hown⟩ := hinv.2.1 x hx a hpx
    rw [hxo] at hown; subst hown
    simp [agentRole] at hact
  rosters _ _ _ run := (exact_planPos_and_roster_run K flags reach p cw run).2.2

theorem sourceExactRepLaunch_sound (K : Nat) (reach : ShmemReach) (p : Params) (cw : CellWrites) :
    SoundLaunch (sourceExactRepLaunch K reach p cw) :=
  sourceExactLaunch_sound K .repaired reach p cw

#axiomsClean exactComputeOutMetaSeg_footprintSound
#axiomsClean sourceExactLaunch_sound
#axiomsClean sourceExactRepLaunch_sound

#print_trust_assumptions sourceExactLaunch_sound
#print_trust_assumptions sourceExactRepLaunch_sound

end VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
