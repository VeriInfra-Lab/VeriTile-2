import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Kernels
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactLaunch
import VeriTile.Dist.Judgment
import VeriTile.Dist.FiniteRuns
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — S4 Model & Soundness

Hand-written CTA-level S4 distributed launch model of the project-authored TileScale inter-node
two-hop kernel `bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`
(API pin `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, NOT vendored from upstream).

Key features:
1. **Shared D3 2-node × 2-local-rank (`4` PEs, `2` CTAs/PE = `8` CTAs) geometry and address surface:**
   Reuses `ForwardingModel.Params`, `nodeOf`, `localRankOf`, `rankOf`, `relayOf`, `metaCta`,
   `pushCta`, `inSplitsCell`, `inOffCell`, `perNodeOffCell`, `outSplitsCell`, `outOffCell`,
   `exactRecvSplitsCell 0`, `exactRecvOffsetsCell 0`, `inputCell`, `outputCell`,
   `p.relayDataCell 0`, `p.recvDataCell 0`, `p.outputDataCell`, and `p.compactLayout` so the
   Triton-distributed D3 ≡ TileScale equivalence proof (`bench/equiv/moe_vdev_2d_offset_inter_node/`)
   compares the two launches cell-for-cell on every shared observable buffer.
2. **Both `has_input_off` routes (`hasInputOff : Bool`):**
   - `hasInputOff = false`: Phase 1 (`metaCta`) dynamically scans `in_splits` into `in_offsets`
     and `per_node_offsets`.
   - `hasInputOff = true`: Phase 1 (`metaCta`) computes `per_node_offsets` only and consumes
     caller-provided `in_offsets` directly.
3. **Complete communication & synchronization lowering link (`tsStepNext_matches_lowerings`):**
   Links **every** communication and synchronization emission of `tsStepNext` (`exStoreSplit`,
   `exStoreOff`, `metaRel`, `metaWait`, `hop1StoreRelaySplit`, `hop1StoreRelayOff`,
   `hop1ElemLoad`, `hop1ElemStore`, `relayRel`, `relayWait`, `hop2ElemLoad`, `hop2ElemStore`,
   `fwdRel`, `fwdWait`, `pullElemLoad`, `pullElemStore`, `gridRel`, `gridWait`, `compRel`,
   `compWait`) directly (`rfl` + lowering theorem from `Kernels.lean` / `VeriTile.TileLang.Scale`)
   to §5.5 TileScale lowerings. Uses `reach := .global`, zero `CountingEdge`s, and zero `.initiate`
   transfers.
4. **Configurable negative-control switches (`TSSyncConfig`):** supports `skipMetaWaitCfg`
   (offset-read-before-wait on `recv_splits_offsets`), `skipRelayWaitCfg`, `skipFwdWaitCfg`,
   `skipGridWait1Cfg` (missing intra-rank grid barrier before CTA 1 reads `out_splits`/`out_offsets`),
   and `gpuScopeCfg` (weakened `.sys → .gpu` cross-rank scope — W6 model counterexample; not a
   hardware observation).
5. **Source-reading boundary (`DL-31`, `A14`):** `tsLaunchCfg` is a hand-written CTA-level S4
   model (one agent per CTA `(r, pid)`). Representing `all_to_all_vdev_2d_offset_inter_node.py`
   therefore rests on **DL-31** (hand-written transcription; `#1606` TileScale front-end
   admission landed via #2375, but there is no lowering to a `Dist.Launch`) and **A14** (collapsing the authored source's `if tx == 0:` flag
   stores/waits, `T.sync_threads()` CTA joins, and block-level `T.put_block`/`T.get_block` lane
   transfers into a single CTA agent per `(r, pid)`).
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch

/-! ## 1. TileScale-private addresses, symmetric heap, and cell helpers -/

/-- Helper projecting `Nat` to `Fin 2`. -/
def fin2Of (n : Nat) : Fin 2 := ⟨n % 2, Nat.mod_lt n (by decide)⟩

/-- Helper projecting `Nat` to `Fin 4`. -/
def fin4Of (n : Nat) : Fin 4 := ⟨n % 4, Nat.mod_lt n (by decide)⟩

/-- CTA agent `(r, pid)` matching D3's `metaCta r` (`pid = 0`) and `pushCta r` (`pid = 1`). -/
def tsCta (r : Fin 4) (pid : Fin 2) : Agent :=
  if pid.val = 0 then metaCta r else pushCta r

/-- Decode an `Agent` back to `(r : Fin 4, pid : Fin 2)` if it is one of our 8 CTAs. -/
def tsCtaOf : Agent → Option (Fin 4 × Fin 2)
  | .cta ⟨r, [pid]⟩ =>
    if hr : r < 4 then
      if hp : pid < 2 then some (⟨r, hr⟩, ⟨pid, hp⟩) else none
    else none
  | _ => none

theorem tsCtaOf_tsCta (r : Fin 4) (pid : Fin 2) : tsCtaOf (tsCta r pid) = some (r, pid) := by
  fin_cases r <;> fin_cases pid <;> rfl

theorem tsCtaOf_eq_some {a : Agent} {r : Fin 4} {pid : Fin 2}
    (h : tsCtaOf a = some (r, pid)) : a = tsCta r pid := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    match pids with
    | [p] =>
      simp only [tsCtaOf] at h
      split at h
      · split at h
        · cases h
          have hp0 : p = 0 ∨ p = 1 := by omega
          rcases hp0 with rfl | rfl <;> rfl
        · cases h
      · cases h
    | [] | _ :: _ :: _ => simp [tsCtaOf] at h
  | rank _ | group _ _ | thread _ _ _ => simp [tsCtaOf] at h

theorem tsCta_inj {r₁ r₂ : Fin 4} {p₁ p₂ : Fin 2} (h : tsCta r₁ p₁ = tsCta r₂ p₂) :
    r₁ = r₂ ∧ p₁ = p₂ := by
  have := congrArg tsCtaOf h
  rw [tsCtaOf_tsCta, tsCtaOf_tsCta] at this
  cases this
  exact ⟨rfl, rfl⟩

/-- C10 relay descriptor: split count pushed to relay `rl` from source node `sn` for reader `lr`. -/
def tsRelaySplitsCell (rl : Fin 4) (sn lr : Fin 2) : Addr :=
  ⟨.global rl.val, "ts_relay_splits", sn.val * 2 + lr.val⟩

/-- C10 relay descriptor: per-node offset pushed to relay `rl` from source node `sn` for reader `lr`. -/
def tsRelayOffsetsCell (rl : Fin 4) (sn lr : Fin 2) : Addr :=
  ⟨.global rl.val, "ts_relay_offsets", sn.val * 2 + lr.val⟩

/-- Phase 2 cross-rank metadata synchronization flag `ts_meta_flags[d, s]`. -/
def tsMetaFlagCell (d s : Fin 4) : Addr :=
  ⟨.global d.val, "ts_meta_flags", s.val⟩

/-- Hop-1 inter-node push-to-relay synchronization flag `ts_relay_flags[rl, sn]`. -/
def tsRelayFlagCell (rl : Fin 4) (sn : Fin 2) : Addr :=
  ⟨.global rl.val, "ts_relay_flags", sn.val⟩

/-- Hop-2 intra-node forward synchronization flag `ts_fwd_flags[d, srcLr]`. -/
def tsFwdFlagCell (d : Fin 4) (srcLr : Fin 2) : Addr :=
  ⟨.global d.val, "ts_fwd_flags", srcLr.val⟩

/-- Intra-rank GPU-scope grid barrier flag `ts_grid_flags[r, phase * 2 + pid]` (`phase ∈ {0, 1, 2}`). -/
def tsGridFlagCell (r : Fin 4) (phase : Nat) (pid : Fin 2) : Addr :=
  ⟨.global r.val, "ts_grid_flags", phase * 2 + pid.val⟩

/-- Phase 5 all-PE completion synchronization flag `ts_comp_flags[d, s]`. -/
def tsCompFlagCell (d s : Fin 4) : Addr :=
  ⟨.global d.val, "ts_comp_flags", s.val⟩

/-- Symmetric peer-mapped regions for TileScale `all_to_all_vdev_2d_offset_inter_node`.
Local-only regions (`output`, `ts_grid_flags`, `out_splits`, `out_offsets`) are accessed strictly
on the owning CTA's own rank. -/
def tsSymm : RegionName → Bool
  | "in_splits" | "in_offsets" | "per_node_offsets"
  | "recv_splits_offsets" | "input" | "transfer_buffer" | "fwd_buffer"
  | "ts_relay_splits" | "ts_relay_offsets"
  | "ts_meta_flags" | "ts_relay_flags" | "ts_fwd_flags" | "ts_comp_flags" => Bool.true
  | _ => Bool.false

/-- Decode a natural number from a singleton emission result list. -/
def decodeNatRes : List (Option MemCell) → Nat
  | [some c] => (c.readAs .nat).getD 0
  | _ => 0

/-- Decode a raw `MemCell` from a singleton emission result list. -/
def decodeCellRes : List (Option MemCell) → MemCell
  | [some c] => c
  | _ => .of .nat 0

@[simp] theorem decodeNatRes_of_nat (n : Nat) : decodeNatRes [some (.of .nat n)] = n := rfl
@[simp] theorem decodeCellRes_some (c : MemCell) : decodeCellRes [some c] = c := rfl

/-! ## 2. Synchronization switches, program counter, and transition function -/

/-- Synchronization switches for `tsLaunchCfg`. -/
structure TSSyncConfig where
  /-- Phase 2 cross-rank metadata acquire wait on `ts_meta_flags`. -/
  metaWait : Bool := Bool.true
  /-- Hop-1 inter-node relay acquire wait on `ts_relay_flags`. -/
  relayWait : Bool := Bool.true
  /-- Hop-2 intra-node forward acquire wait on `ts_fwd_flags`. -/
  fwdWait : Bool := Bool.true
  /-- Intra-rank GR2 acquire wait on `ts_grid_flags[2]` for CTA 1 before reading `out_splits`/`out_offsets`. -/
  gridWait1 : Bool := Bool.true
  /-- Scope of cross-rank flags (`ts_meta_flags`, `ts_relay_flags`, `ts_fwd_flags`, `ts_comp_flags`).
  `.sys` is required; weakening to `.gpu` produces a W6 model counterexample. -/
  crossRankScope : Scope := .sys
  deriving DecidableEq, Repr

def normalCfg : TSSyncConfig := {}
def skipMetaWaitCfg : TSSyncConfig := { metaWait := Bool.false }
def skipRelayWaitCfg : TSSyncConfig := { relayWait := Bool.false }
def skipFwdWaitCfg : TSSyncConfig := { fwdWait := Bool.false }
def skipGridWait1Cfg : TSSyncConfig := { gridWait1 := Bool.false }
def gpuScopeCfg : TSSyncConfig := { crossRankScope := .gpu }

/-- Program counter for CTA `(r, pid)` (`r : Fin 4`, `pid : Fin 2`) in the TileScale inter-node launch. -/
inductive TSPC where
  -- Phase 1 (metaCta): per_node_offsets + optional in_offsets scan
  | p1StorePerNode0 (tn : Nat)
  | p1LoadPerNode (tn : Nat)
  | p1StorePerNode1 (tn v : Nat)
  | p1ScanInLoad (k acc : Nat)
  | p1ScanInStore (k acc nextAcc : Nat)
  -- Intra-rank GPU-scope grid barrier (phase = 0, 1, 2)
  | gridRel (phase : Nat)
  | gridWait (phase : Nat)
  -- Phase 2 (metaCta): cross-rank metadata exchange
  | exLoadSplit (d : Nat)
  | exLoadPerNodeOff (d sv : Nat)
  | exStoreSplit (d sv pv : Nat)
  | exStoreOff (d pv : Nat)
  | metaRel (d : Nat)
  | metaWait (s : Nat)
  -- Phase 3 (metaCta): output metadata scan + relay wait + Hop-2 forward
  | outScanLoad (s acc : Nat)
  | outScanStoreSplit (s acc cnt : Nat)
  | outScanStoreOff (s acc cnt : Nat)
  | relayWait (sn : Nat)
  | hop2LoadSplit (lr sn : Nat)
  | hop2LoadOff (lr sn cnt : Nat)
  | hop2ElemLoad (lr sn cnt pnOff i : Nat)
  | hop2ElemStore (lr sn cnt pnOff i : Nat) (val : MemCell)
  | fwdRel (lr : Nat)
  -- Phase 2 (pushCta): Hop-1 push to relay + C10 descriptors
  | hop1LoadSplit (tn lr : Nat)
  | hop1LoadInOff (tn lr cnt : Nat)
  | hop1LoadPerNodeOff (tn lr cnt inOff : Nat)
  | hop1StoreRelaySplit (tn lr cnt inOff pnOff : Nat)
  | hop1StoreRelayOff (tn lr cnt inOff pnOff : Nat)
  | hop1ElemLoad (tn lr cnt inOff pnOff i : Nat)
  | hop1ElemStore (tn lr cnt inOff pnOff i : Nat) (val : MemCell)
  | relayRel (tn : Nat)
  -- Phase 4 (both CTAs): forward wait + local pull into output
  | fwdWait
  | pullLoadSplit (sn : Nat)
  | pullLoadOutOff (sn cnt : Nat)
  | pullElemLoad (sn cnt outOff i : Nat)
  | pullElemStore (sn cnt outOff i : Nat) (val : MemCell)
  -- Phase 5 (metaCta): all-PE completion handshake
  | compRel (d : Nat)
  | compWait (s : Nat)
  | done

/-- Next PC after a Hop-1 `(tn, lr)` split transfer finishes. -/
def afterHop1Split (tn lr : Nat) : TSPC :=
  if lr + 1 < 2 then .hop1LoadSplit tn (lr + 1) else .relayRel tn

/-- Next PC after a Hop-2 `(lr, sn)` split forward finishes. -/
def afterHop2Split (lr sn : Nat) : TSPC :=
  if sn + 1 < 2 then .hop2LoadSplit lr (sn + 1) else .fwdRel lr

/-- Next PC after a Phase 4 local pull for source node `sn` finishes. -/
def afterPullSplit (sn : Nat) : TSPC :=
  if sn + 1 < 2 then .pullLoadSplit (sn + 1) else .gridRel 2

/-- Entry PC after GR1 (`phase = 0`), GR2 (`phase = 1`), or GR3 (`phase = 2`). -/
def afterGridWait (cfg : TSSyncConfig) (pid : Fin 2) (phase : Nat) : TSPC :=
  match phase with
  | 0 => if pid.val = 0 then .exLoadSplit 0 else .hop1LoadSplit 0 0
  | 1 => if cfg.fwdWait then .fwdWait else .pullLoadSplit 0
  | _ => if pid.val = 0 then .compRel 0 else .done

/-- Initial PC of CTA `(r, pid)`. -/
def tsStartPC (pid : Fin 2) : TSPC :=
  if pid.val = 0 then .p1StorePerNode0 0 else .gridRel 0

/-- Other CTA on the same rank (`0 ↔ 1`). -/
def peerPid (pid : Fin 2) : Fin 2 :=
  if pid.val = 0 then 1 else 0

/-- Next-event transition for CTA `(r, pid)` under `(hasInputOff, cfg, p)`.
Every communication and synchronization emission matches the exact §5.5 TileScale lowering
in `Kernels.lean` (proved exhaustively in `tsStepNext_matches_lowerings`). -/
def tsStepNext (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params)
    (r : Fin 4) (pid : Fin 2) : TSPC → Next TSPC
  | .p1StorePerNode0 tn =>
    let a := tsCta r pid
    let d := rankOf (fin2Of tn) 0
    .emitGroup ⟨a, .access .store (perNodeOffCell r d) .plain, .store (.of .nat 0)⟩ []
      fun _ => .p1LoadPerNode tn
  | .p1LoadPerNode tn =>
    let a := tsCta r pid
    let d := rankOf (fin2Of tn) 0
    .emitGroup ⟨a, .access .load (inSplitsCell r d) .plain, .noValue⟩ []
      fun vs => .p1StorePerNode1 tn (decodeNatRes vs)
  | .p1StorePerNode1 tn v =>
    let a := tsCta r pid
    let d := rankOf (fin2Of tn) 1
    .emitGroup ⟨a, .access .store (perNodeOffCell r d) .plain, .store (.of .nat v)⟩ []
      fun _ =>
        if tn + 1 < 2 then .p1StorePerNode0 (tn + 1)
        else if hasInputOff then .gridRel 0
        else .p1ScanInLoad 0 0
  | .p1ScanInLoad k acc =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .load (inSplitsCell r (fin4Of k)) .plain, .noValue⟩ []
      fun vs => .p1ScanInStore k acc (acc + decodeNatRes vs)
  | .p1ScanInStore k acc nextAcc =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (inOffCell r (fin4Of k)) .plain, .store (.of .nat acc)⟩ []
      fun _ => if k + 1 < 4 then .p1ScanInLoad (k + 1) nextAcc else .gridRel 0
  | .gridRel phase =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (tsGridFlagCell r phase pid) (.atomic .gpu .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if phase = 1 ∧ pid.val = 1 ∧ !cfg.gridWait1 then afterGridWait cfg pid 1
      else .gridWait phase
  | .gridWait phase =>
    let a := tsCta r pid
    .emitGroup ⟨a, .wait (.word (tsGridFlagCell r phase (peerPid pid))) .eq 1 (.atomic .gpu .acquire),
      .noValue⟩ [] fun _ => afterGridWait cfg pid phase
  | .exLoadSplit d =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .load (inSplitsCell r (fin4Of d)) .plain, .noValue⟩ []
      fun vs => .exLoadPerNodeOff d (decodeNatRes vs)
  | .exLoadPerNodeOff d sv =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .load (perNodeOffCell r (fin4Of d)) .plain, .noValue⟩ []
      fun vs => .exStoreSplit d sv (decodeNatRes vs)
  | .exStoreSplit d sv pv =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (exactRecvSplitsCell 0 (fin4Of d) r) .plain,
      .store (.of .nat sv)⟩ [] fun _ => .exStoreOff d pv
  | .exStoreOff d pv =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (exactRecvOffsetsCell 0 (fin4Of d) r) .plain,
      .store (.of .nat pv)⟩ [] fun _ =>
      if d + 1 < 4 then .exLoadSplit (d + 1) else .metaRel 0
  | .metaRel d =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (tsMetaFlagCell (fin4Of d) r) (.atomic cfg.crossRankScope .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if d + 1 < 4 then .metaRel (d + 1)
      else if cfg.metaWait then .metaWait 0
      else .outScanLoad 0 0
  | .metaWait s =>
    let a := tsCta r pid
    .emitGroup ⟨a, .wait (.word (tsMetaFlagCell r (fin4Of s))) .eq 1 (.atomic cfg.crossRankScope .acquire),
      .noValue⟩ [] fun _ =>
      if s + 1 < 4 then .metaWait (s + 1) else .outScanLoad 0 0
  | .outScanLoad s acc =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .load (exactRecvSplitsCell 0 r (fin4Of s)) .plain, .noValue⟩ []
      fun vs => .outScanStoreSplit s acc (decodeNatRes vs)
  | .outScanStoreSplit s acc cnt =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (outSplitsCell r (fin4Of s)) .plain,
      .store (.of .nat cnt)⟩ [] fun _ => .outScanStoreOff s acc cnt
  | .outScanStoreOff s acc cnt =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (outOffCell r (fin4Of s)) .plain,
      .store (.of .nat acc)⟩ [] fun _ =>
      if s + 1 < 4 then .outScanLoad (s + 1) (acc + cnt)
      else if cfg.relayWait then .relayWait 0
      else .hop2LoadSplit 0 0
  | .relayWait sn =>
    let a := tsCta r pid
    .emitGroup ⟨a, .wait (.word (tsRelayFlagCell r (fin2Of sn))) .eq 1 (.atomic cfg.crossRankScope .acquire),
      .noValue⟩ [] fun _ =>
      if sn + 1 < 2 then .relayWait (sn + 1) else .hop2LoadSplit 0 0
  | .hop2LoadSplit lr sn =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .load (tsRelaySplitsCell r (fin2Of sn) (fin2Of lr)) .plain, .noValue⟩ []
      fun vs => .hop2LoadOff lr sn (decodeNatRes vs)
  | .hop2LoadOff lr sn cnt =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .load (tsRelayOffsetsCell r (fin2Of sn) (fin2Of lr)) .plain, .noValue⟩ []
      fun vs =>
        let pnOff := decodeNatRes vs
        if 0 < cnt * p.H then .hop2ElemLoad lr sn cnt pnOff 0
        else afterHop2Split lr sn
  | .hop2ElemLoad lr sn cnt pnOff i =>
    let a := tsCta r pid
    let src := relayCell r (((fin2Of sn).val * p.maxNumToken + pnOff) * p.H + i)
    .emitGroup ⟨a, .access .load src .plain, .noValue⟩ []
      fun vs => .hop2ElemStore lr sn cnt pnOff i (decodeCellRes vs)
  | .hop2ElemStore lr sn cnt pnOff i val =>
    let a := tsCta r pid
    let dstRank := rankOf (nodeOf r) (fin2Of lr)
    let srcRank := rankOf (fin2Of sn) (localRankOf r)
    let dst := recvCell dstRank ((srcRank.val * p.maxNumToken) * p.H + i)
    .emitGroup ⟨a, .access .store dst .plain, .store val⟩ [] fun _ =>
      if i + 1 < cnt * p.H then .hop2ElemLoad lr sn cnt pnOff (i + 1)
      else afterHop2Split lr sn
  | .fwdRel lr =>
    let a := tsCta r pid
    let dstRank := rankOf (nodeOf r) (fin2Of lr)
    .emitGroup ⟨a, .access .store (tsFwdFlagCell dstRank (localRankOf r)) (.atomic cfg.crossRankScope .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if lr + 1 < 2 then .hop2LoadSplit (lr + 1) 0 else .gridRel 1
  | .hop1LoadSplit tn lr =>
    let a := tsCta r pid
    let d := rankOf (fin2Of tn) (fin2Of lr)
    .emitGroup ⟨a, .access .load (inSplitsCell r d) .plain, .noValue⟩ []
      fun vs => .hop1LoadInOff tn lr (decodeNatRes vs)
  | .hop1LoadInOff tn lr cnt =>
    let a := tsCta r pid
    let d := rankOf (fin2Of tn) (fin2Of lr)
    .emitGroup ⟨a, .access .load (inOffCell r d) .plain, .noValue⟩ []
      fun vs => .hop1LoadPerNodeOff tn lr cnt (decodeNatRes vs)
  | .hop1LoadPerNodeOff tn lr cnt inOff =>
    let a := tsCta r pid
    let d := rankOf (fin2Of tn) (fin2Of lr)
    .emitGroup ⟨a, .access .load (perNodeOffCell r d) .plain, .noValue⟩ []
      fun vs => .hop1StoreRelaySplit tn lr cnt inOff (decodeNatRes vs)
  | .hop1StoreRelaySplit tn lr cnt inOff pnOff =>
    let a := tsCta r pid
    let rl := relayOf r (fin2Of tn)
    .emitGroup ⟨a, .access .store (tsRelaySplitsCell rl (nodeOf r) (fin2Of lr)) .plain,
      .store (.of .nat cnt)⟩ [] fun _ => .hop1StoreRelayOff tn lr cnt inOff pnOff
  | .hop1StoreRelayOff tn lr cnt inOff pnOff =>
    let a := tsCta r pid
    let rl := relayOf r (fin2Of tn)
    .emitGroup ⟨a, .access .store (tsRelayOffsetsCell rl (nodeOf r) (fin2Of lr)) .plain,
      .store (.of .nat pnOff)⟩ [] fun _ =>
      if 0 < cnt * p.H then .hop1ElemLoad tn lr cnt inOff pnOff 0
      else afterHop1Split tn lr
  | .hop1ElemLoad tn lr cnt inOff pnOff i =>
    let a := tsCta r pid
    let src := inputCell r (inOff * p.H + i)
    .emitGroup ⟨a, .access .load src .plain, .noValue⟩ []
      fun vs => .hop1ElemStore tn lr cnt inOff pnOff i (decodeCellRes vs)
  | .hop1ElemStore tn lr cnt inOff pnOff i val =>
    let a := tsCta r pid
    let rl := relayOf r (fin2Of tn)
    let dst := relayCell rl (((nodeOf r).val * p.maxNumToken + pnOff) * p.H + i)
    .emitGroup ⟨a, .access .store dst .plain, .store val⟩ [] fun _ =>
      if i + 1 < cnt * p.H then .hop1ElemLoad tn lr cnt inOff pnOff (i + 1)
      else afterHop1Split tn lr
  | .relayRel tn =>
    let a := tsCta r pid
    let rl := relayOf r (fin2Of tn)
    .emitGroup ⟨a, .access .store (tsRelayFlagCell rl (nodeOf r)) (.atomic cfg.crossRankScope .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if tn + 1 < 2 then .hop1LoadSplit (tn + 1) 0 else .gridRel 1
  | .fwdWait =>
    let a := tsCta r pid
    .emitGroup ⟨a, .wait (.word (tsFwdFlagCell r pid)) .eq 1 (.atomic cfg.crossRankScope .acquire),
      .noValue⟩ [] fun _ => .pullLoadSplit 0
  | .pullLoadSplit sn =>
    let a := tsCta r pid
    let srcRank := rankOf (fin2Of sn) pid
    .emitGroup ⟨a, .access .load (outSplitsCell r srcRank) .plain, .noValue⟩ []
      fun vs => .pullLoadOutOff sn (decodeNatRes vs)
  | .pullLoadOutOff sn cnt =>
    let a := tsCta r pid
    let srcRank := rankOf (fin2Of sn) pid
    .emitGroup ⟨a, .access .load (outOffCell r srcRank) .plain, .noValue⟩ []
      fun vs =>
        let outOff := decodeNatRes vs
        if 0 < cnt * p.H then .pullElemLoad sn cnt outOff 0
        else afterPullSplit sn
  | .pullElemLoad sn cnt outOff i =>
    let a := tsCta r pid
    let srcRank := rankOf (fin2Of sn) pid
    let src := recvCell r ((srcRank.val * p.maxNumToken) * p.H + i)
    .emitGroup ⟨a, .access .load src .plain, .noValue⟩ []
      fun vs => .pullElemStore sn cnt outOff i (decodeCellRes vs)
  | .pullElemStore sn cnt outOff i val =>
    let a := tsCta r pid
    let dst := outputCell r (outOff * p.H + i)
    .emitGroup ⟨a, .access .store dst .plain, .store val⟩ [] fun _ =>
      if i + 1 < cnt * p.H then .pullElemLoad sn cnt outOff (i + 1)
      else afterPullSplit sn
  | .compRel d =>
    let a := tsCta r pid
    .emitGroup ⟨a, .access .store (tsCompFlagCell (fin4Of d) r) (.atomic cfg.crossRankScope .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if d + 1 < 4 then .compRel (d + 1) else .compWait 0
  | .compWait s =>
    let a := tsCta r pid
    .emitGroup ⟨a, .wait (.word (tsCompFlagCell r (fin4Of s))) .eq 1 (.atomic cfg.crossRankScope .acquire),
      .noValue⟩ [] fun _ =>
      if s + 1 < 4 then .compWait (s + 1) else .done
  | .done => .finish

/-- Idle segment with empty read/write footprints. -/
def idleSegment (a : Agent) : Segment :=
  ⟨a, some, fun _ => ∅, fun _ => ∅⟩

theorem idleSegment_footprintSound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s t run; cases run; intro _ _; rfl
  · intro s t run; cases run
    refine ⟨⟨s.view a, ?_⟩, fun _ _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block s c.rank c.pid).symm
    | group c g => exact (DistState.setSubView_subView s (.group c g)).symm
    | thread c g t => exact (DistState.setSubView_subView s (.thread c g t)).symm
  · intro s t _ same
    refine ⟨rfl, rfl, ?_⟩
    intro z run; cases run
    exact ⟨t, rfl, fun _ h => h.elim, same⟩

/-- 2-node × 2-local-rank (`4` PEs × 2 CTAs/PE) TileScale inter-node S4 launch (`reach := .global`). -/
def tsLaunchCfg (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (w : CellWrites) :
    Launch TSPC where
  program a :=
    match tsCtaOf a with
    | some (r, pid) => ⟨fun _ => idleSegment a, fun pc _ => tsStepNext hasInputOff cfg p r pid pc⟩
    | none => ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start a :=
    match tsCtaOf a with
    | some (_, pid) => some (tsStartPC pid)
    | none => none
  symm := tsSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Standard (full-sync) TileScale inter-node launch for either `hasInputOff` route. -/
abbrev tsLaunch (hasInputOff : Bool) (p : Params) (w : CellWrites) : Launch TSPC :=
  tsLaunchCfg hasInputOff normalCfg p w

/-! ## 3. Precondition, touched footprint, and postcondition -/

/-- All TileScale-private synchronization flags start cleared (`0`) on every rank. -/
def TSFlagsZero (init : DistState) : Prop :=
  (∀ d s : Fin 4,
    init.cell (tsMetaFlagCell d s) = .of .nat 0 ∧
    init.cell (tsCompFlagCell d s) = .of .nat 0) ∧
  (∀ rl : Fin 4, ∀ sn : Fin 2, init.cell (tsRelayFlagCell rl sn) = .of .nat 0) ∧
  (∀ d : Fin 4, ∀ lr : Fin 2, init.cell (tsFwdFlagCell d lr) = .of .nat 0) ∧
  (∀ r : Fin 4, ∀ phase < 3, ∀ pid : Fin 2, init.cell (tsGridFlagCell r phase pid) = .of .nat 0)

/-- Precondition for `tsLaunch hasInputOff p w`:
- `ValidInit p init` (`in_splits[r, d] = p.count r d`),
- when `hasInputOff = true`, caller-provided `in_offsets[r, d] = p.sendOffset r d`,
- `TSFlagsZero init`. -/
def TSPre (hasInputOff : Bool) (p : Params) (init : DistState) : Prop :=
  ValidInit p init ∧
  (hasInputOff = Bool.true → ∀ r d : Fin 4, init.cell (inOffCell r d) = .of .nat (p.sendOffset r d)) ∧
  TSFlagsZero init

/-- Every cell that `tsLaunch hasInputOff p w` may write during execution. -/
def TSTouched (hasInputOff : Bool) (p : Params) (q : Addr) : Prop :=
  (∃ r d : Fin 4, q = perNodeOffCell r d ∨ (hasInputOff = Bool.false ∧ q = inOffCell r d) ∨
                  q = outSplitsCell r d ∨ q = outOffCell r d) ∨
  (∃ d s : Fin 4, q = exactRecvSplitsCell 0 d s ∨ q = exactRecvOffsetsCell 0 d s) ∨
  (∃ rl : Fin 4, ∃ sn lr : Fin 2, q = tsRelaySplitsCell rl sn lr ∨ q = tsRelayOffsetsCell rl sn lr) ∨
  (∃ s d : Fin 4, ∃ k < p.count s d * p.H,
      q = p.relayDataCell 0 s d k ∨ q = p.recvDataCell 0 s d k ∨ q = p.outputDataCell s d k) ∨
  (∃ d s : Fin 4, q = tsMetaFlagCell d s ∨ q = tsCompFlagCell d s) ∨
  (∃ rl : Fin 4, ∃ sn : Fin 2, q = tsRelayFlagCell rl sn) ∨
  (∃ d : Fin 4, ∃ lr : Fin 2, q = tsFwdFlagCell d lr) ∨
  (∃ r : Fin 4, ∃ phase < 3, ∃ pid : Fin 2, q = tsGridFlagCell r phase pid)

/-- Full S4 + S7 postcondition of `tsLaunch hasInputOff p w`:
1. P8 metadata agreement (`ExactCountsAgree 0 p` and `ExactOffsetsAgree 0 p`), plus exact
   `per_node_offsets` and `in_offsets`;
2. Exact Hop-1 `transfer_buffer` and Hop-2 `fwd_buffer` staging delivery;
3. Exact physical `output` cell delivery;
4. Signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`;
5. Terminal TileScale sync flags (`1` everywhere);
6. Exterior frame preservation on every untouched cell. -/
def TSPost (hasInputOff : Bool) (p : Params) (init : DistState) (final : Config TSPC) : Prop :=
  (ExactCountsAgree 0 p final.mem ∧ ExactOffsetsAgree 0 p final.mem) ∧
  (∀ r d : Fin 4,
    final.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d) ∧
    final.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)) ∧
  (∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
    final.mem.cell (p.relayDataCell 0 s d k) = init.cell (p.sendDataCell s d k) ∧
    final.mem.cell (p.recvDataCell 0 s d k) = init.cell (p.sendDataCell s d k)) ∧
  (∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
    final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)) ∧
  AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) ∧
  ((∀ d s : Fin 4,
      final.mem.cell (tsMetaFlagCell d s) = .of .nat 1 ∧
      final.mem.cell (tsCompFlagCell d s) = .of .nat 1) ∧
   (∀ rl : Fin 4, ∀ sn : Fin 2, final.mem.cell (tsRelayFlagCell rl sn) = .of .nat 1) ∧
   (∀ d : Fin 4, ∀ lr : Fin 2, final.mem.cell (tsFwdFlagCell d lr) = .of .nat 1) ∧
   (∀ r : Fin 4, ∀ phase < 3, ∀ pid : Fin 2, final.mem.cell (tsGridFlagCell r phase pid) = .of .nat 1)) ∧
  (∀ q : Addr, ¬ TSTouched hasInputOff p q → final.mem.cell q = init.cell q)

/-! ## 4. Exhaustive Link from EVERY Communication & Synchronization PC to §5.5 TileScale Lowerings -/

/-- Links **every** communication and synchronization emission of `tsStepNext` (at `normalCfg`)
directly (`rfl` + lowering theorem from `Kernels.lean`) to its §5.5 TileScale primitive lowering:
- `exStoreSplit`, `exStoreOff`, `hop1StoreRelaySplit`, `hop1StoreRelayOff` → `T.st` `"gpu"` `"weak"`
- `metaRel`, `relayRel`, `fwdRel`, `compRel` → `T.st` `"sys"` `"release"`
- `metaWait`, `relayWait`, `fwdWait`, `compWait` → `T.wait_eq` `"sys"` `"acquire"`
- `gridRel` → `T.st` `"gpu"` `"release"`, `gridWait` → `T.wait_eq` `"gpu"` `"acquire"`
- `hop1ElemLoad`/`hop1ElemStore` and `hop2ElemLoad`/`hop2ElemStore` → `T.put_block`
- `pullElemLoad`/`pullElemStore` → `T.get_block`. -/
theorem tsStepNext_matches_lowerings (hasInputOff : Bool) (p : Params)
    (r : Fin 4) (pid : Fin 2) (x : VeriTile.Dist.Primitive.Args) :
    -- 1. Phase 2 plain metadata stores (T.st "gpu" "weak")
    (∀ d sv pv,
      tsStepNext hasInputOff normalCfg p r pid (.exStoreSplit d sv pv) =
        .emitGroup ⟨tsCta r pid, .access .store (exactRecvSplitsCell 0 (fin4Of d) r) .plain,
          .store (.of .nat sv)⟩ [] (fun _ => .exStoreOff d pv) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "weak"
        { x with cells := [exactRecvSplitsCell 0 (fin4Of d) r] } =
        some (.lanes [[.access .store (exactRecvSplitsCell 0 (fin4Of d) r) .plain]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.exStoreOff d pv) =
        .emitGroup ⟨tsCta r pid, .access .store (exactRecvOffsetsCell 0 (fin4Of d) r) .plain,
          .store (.of .nat pv)⟩ [] (fun _ => if d + 1 < 4 then .exLoadSplit (d + 1) else .metaRel 0) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "weak"
        { x with cells := [exactRecvOffsetsCell 0 (fin4Of d) r] } =
        some (.lanes [[.access .store (exactRecvOffsetsCell 0 (fin4Of d) r) .plain]])) ∧
    -- 2. Phase 2 metadata sys-scope release & acquire (T.st "sys" "release" + T.wait_eq "sys" "acquire")
    (∀ d s,
      tsStepNext hasInputOff normalCfg p r pid (.metaRel d) =
        .emitGroup ⟨tsCta r pid, .access .store (tsMetaFlagCell (fin4Of d) r) (.atomic .sys .release),
          .store (.of .nat 1)⟩ [] (fun _ => if d + 1 < 4 then .metaRel (d + 1) else .metaWait 0) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "sys" "release"
        { x with cells := [tsMetaFlagCell (fin4Of d) r] } =
        some (.lanes [[.access .store (tsMetaFlagCell (fin4Of d) r) (.atomic .sys .release)]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.metaWait s) =
        .emitGroup ⟨tsCta r pid, .wait (.word (tsMetaFlagCell r (fin4Of s))) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ [] (fun _ => if s + 1 < 4 then .metaWait (s + 1) else .outScanLoad 0 0) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := tsMetaFlagCell r (fin4Of s), value := 1 } =
        some (.events [.wait (.word (tsMetaFlagCell r (fin4Of s))) .eq 1 (.atomic .sys .acquire)])) ∧
    -- 3. Hop-1 C10 descriptor stores + T.put_block + relay sys-scope release/acquire
    (∀ tn lr cnt inOff pnOff i val,
      let rl := relayOf r (fin2Of tn)
      let src := inputCell r (inOff * p.H + i)
      let dst := relayCell rl (((nodeOf r).val * p.maxNumToken + pnOff) * p.H + i)
      tsStepNext hasInputOff normalCfg p r pid (.hop1StoreRelaySplit tn lr cnt inOff pnOff) =
        .emitGroup ⟨tsCta r pid, .access .store (tsRelaySplitsCell rl (nodeOf r) (fin2Of lr)) .plain,
          .store (.of .nat cnt)⟩ [] (fun _ => .hop1StoreRelayOff tn lr cnt inOff pnOff) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "weak"
        { x with cells := [tsRelaySplitsCell rl (nodeOf r) (fin2Of lr)] } =
        some (.lanes [[.access .store (tsRelaySplitsCell rl (nodeOf r) (fin2Of lr)) .plain]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.hop1StoreRelayOff tn lr cnt inOff pnOff) =
        .emitGroup ⟨tsCta r pid, .access .store (tsRelayOffsetsCell rl (nodeOf r) (fin2Of lr)) .plain,
          .store (.of .nat pnOff)⟩ [] (fun _ => if 0 < cnt * p.H then .hop1ElemLoad tn lr cnt inOff pnOff 0 else afterHop1Split tn lr) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "weak"
        { x with cells := [tsRelayOffsetsCell rl (nodeOf r) (fin2Of lr)] } =
        some (.lanes [[.access .store (tsRelayOffsetsCell rl (nodeOf r) (fin2Of lr)) .plain]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.hop1ElemLoad tn lr cnt inOff pnOff i) =
        .emitGroup ⟨tsCta r pid, .access .load src .plain, .noValue⟩ []
          (fun vs => .hop1ElemStore tn lr cnt inOff pnOff i (decodeCellRes vs)) ∧
      tsStepNext hasInputOff normalCfg p r pid (.hop1ElemStore tn lr cnt inOff pnOff i val) =
        .emitGroup ⟨tsCta r pid, .access .store dst .plain, .store val⟩ []
          (fun _ => if i + 1 < cnt * p.H then .hop1ElemLoad tn lr cnt inOff pnOff (i + 1) else afterHop1Split tn lr) ∧
      VeriTile.Dist.Primitive.Rows.TileScale.«put_block».instantiate { x with src := [src], dst := [dst] } =
        some (.lanes [[.access .load src .plain, .access .store dst .plain]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.relayRel tn) =
        .emitGroup ⟨tsCta r pid, .access .store (tsRelayFlagCell rl (nodeOf r)) (.atomic .sys .release),
          .store (.of .nat 1)⟩ [] (fun _ => if tn + 1 < 2 then .hop1LoadSplit (tn + 1) 0 else .gridRel 1) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "sys" "release"
        { x with cells := [tsRelayFlagCell rl (nodeOf r)] } =
        some (.lanes [[.access .store (tsRelayFlagCell rl (nodeOf r)) (.atomic .sys .release)]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.relayWait tn) =
        .emitGroup ⟨tsCta r pid, .wait (.word (tsRelayFlagCell r (fin2Of tn))) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ [] (fun _ => if tn + 1 < 2 then .relayWait (tn + 1) else .hop2LoadSplit 0 0) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := tsRelayFlagCell r (fin2Of tn), value := 1 } =
        some (.events [.wait (.word (tsRelayFlagCell r (fin2Of tn))) .eq 1 (.atomic .sys .acquire)])) ∧
    -- 4. Hop-2 T.put_block + forward sys-scope release & acquire
    (∀ lr sn cnt pnOff i val,
      let dstRank := rankOf (nodeOf r) (fin2Of lr)
      let srcRank := rankOf (fin2Of sn) (localRankOf r)
      let src := relayCell r (((fin2Of sn).val * p.maxNumToken + pnOff) * p.H + i)
      let dst := recvCell dstRank ((srcRank.val * p.maxNumToken) * p.H + i)
      tsStepNext hasInputOff normalCfg p r pid (.hop2ElemLoad lr sn cnt pnOff i) =
        .emitGroup ⟨tsCta r pid, .access .load src .plain, .noValue⟩ []
          (fun vs => .hop2ElemStore lr sn cnt pnOff i (decodeCellRes vs)) ∧
      tsStepNext hasInputOff normalCfg p r pid (.hop2ElemStore lr sn cnt pnOff i val) =
        .emitGroup ⟨tsCta r pid, .access .store dst .plain, .store val⟩ []
          (fun _ => if i + 1 < cnt * p.H then .hop2ElemLoad lr sn cnt pnOff (i + 1) else afterHop2Split lr sn) ∧
      VeriTile.Dist.Primitive.Rows.TileScale.«put_block».instantiate { x with src := [src], dst := [dst] } =
        some (.lanes [[.access .load src .plain, .access .store dst .plain]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.fwdRel lr) =
        .emitGroup ⟨tsCta r pid, .access .store (tsFwdFlagCell dstRank (localRankOf r)) (.atomic .sys .release),
          .store (.of .nat 1)⟩ [] (fun _ => if lr + 1 < 2 then .hop2LoadSplit (lr + 1) 0 else .gridRel 1) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "sys" "release"
        { x with cells := [tsFwdFlagCell dstRank (localRankOf r)] } =
        some (.lanes [[.access .store (tsFwdFlagCell dstRank (localRankOf r)) (.atomic .sys .release)]]) ∧
      tsStepNext hasInputOff normalCfg p r pid .fwdWait =
        .emitGroup ⟨tsCta r pid, .wait (.word (tsFwdFlagCell r pid)) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ [] (fun _ => .pullLoadSplit 0) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := tsFwdFlagCell r pid, value := 1 } =
        some (.events [.wait (.word (tsFwdFlagCell r pid)) .eq 1 (.atomic .sys .acquire)])) ∧
    -- 5. Phase 4 local pull T.get_block
    (∀ sn cnt outOff i val,
      let srcRank := rankOf (fin2Of sn) pid
      let src := recvCell r ((srcRank.val * p.maxNumToken) * p.H + i)
      let dst := outputCell r (outOff * p.H + i)
      tsStepNext hasInputOff normalCfg p r pid (.pullElemLoad sn cnt outOff i) =
        .emitGroup ⟨tsCta r pid, .access .load src .plain, .noValue⟩ []
          (fun vs => .pullElemStore sn cnt outOff i (decodeCellRes vs)) ∧
      tsStepNext hasInputOff normalCfg p r pid (.pullElemStore sn cnt outOff i val) =
        .emitGroup ⟨tsCta r pid, .access .store dst .plain, .store val⟩ []
          (fun _ => if i + 1 < cnt * p.H then .pullElemLoad sn cnt outOff (i + 1) else afterPullSplit sn) ∧
      VeriTile.Dist.Primitive.Rows.TileScale.«get_block».instantiate { x with src := [src], dst := [dst] } =
        some (.lanes [[.access .load src .plain, .access .store dst .plain]])) ∧
    -- 6. Intra-rank GPU-scope grid barrier (GR1/GR2/GR3: T.st "gpu" "release" + T.wait_eq "gpu" "acquire")
    (∀ phase,
      tsStepNext hasInputOff normalCfg p r pid (.gridRel phase) =
        .emitGroup ⟨tsCta r pid, .access .store (tsGridFlagCell r phase pid) (.atomic .gpu .release),
          .store (.of .nat 1)⟩ [] (fun _ => .gridWait phase) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "release"
        { x with cells := [tsGridFlagCell r phase pid] } =
        some (.lanes [[.access .store (tsGridFlagCell r phase pid) (.atomic .gpu .release)]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.gridWait phase) =
        .emitGroup ⟨tsCta r pid, .wait (.word (tsGridFlagCell r phase (peerPid pid))) .eq 1 (.atomic .gpu .acquire),
          .noValue⟩ [] (fun _ => afterGridWait normalCfg pid phase) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "gpu" "acquire"
        { x with word := tsGridFlagCell r phase (peerPid pid), value := 1 } =
        some (.events [.wait (.word (tsGridFlagCell r phase (peerPid pid))) .eq 1 (.atomic .gpu .acquire)])) ∧
    -- 7. Phase 5 completion sys-scope release & acquire (T.st "sys" "release" + T.wait_eq "sys" "acquire")
    (∀ d s,
      tsStepNext hasInputOff normalCfg p r pid (.compRel d) =
        .emitGroup ⟨tsCta r pid, .access .store (tsCompFlagCell (fin4Of d) r) (.atomic .sys .release),
          .store (.of .nat 1)⟩ [] (fun _ => if d + 1 < 4 then .compRel (d + 1) else .compWait 0) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "sys" "release"
        { x with cells := [tsCompFlagCell (fin4Of d) r] } =
        some (.lanes [[.access .store (tsCompFlagCell (fin4Of d) r) (.atomic .sys .release)]]) ∧
      tsStepNext hasInputOff normalCfg p r pid (.compWait s) =
        .emitGroup ⟨tsCta r pid, .wait (.word (tsCompFlagCell r (fin4Of s))) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ [] (fun _ => if s + 1 < 4 then .compWait (s + 1) else .done) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := tsCompFlagCell r (fin4Of s), value := 1 } =
        some (.events [.wait (.word (tsCompFlagCell r (fin4Of s))) .eq 1 (.atomic .sys .acquire)])) := by
  refine ⟨fun d sv pv => ⟨rfl, lower_plain_store _ x, rfl, lower_plain_store _ x⟩,
          fun d s => ⟨rfl, lower_sys_release_store _ x, rfl, lower_sys_acquire_wait _ 1 x⟩,
          fun tn lr cnt inOff pnOff i val =>
            ⟨rfl, lower_plain_store _ x, rfl, lower_plain_store _ x, rfl, rfl,
             lower_put_block { x with src := [_], dst := [_] } rfl,
             rfl, lower_sys_release_store _ x, rfl, lower_sys_acquire_wait _ 1 x⟩,
          fun lr sn cnt pnOff i val =>
            ⟨rfl, rfl, lower_put_block { x with src := [_], dst := [_] } rfl,
             rfl, lower_sys_release_store _ x, rfl, lower_sys_acquire_wait _ 1 x⟩,
          fun sn cnt outOff i val =>
            ⟨rfl, rfl, lower_get_block { x with src := [_], dst := [_] } rfl⟩,
          fun phase => ⟨by simp [tsStepNext, normalCfg], lower_gpu_release_store _ x, rfl, lower_gpu_acquire_wait _ 1 x⟩,
          fun d s => ⟨rfl, lower_sys_release_store _ x, rfl, lower_sys_acquire_wait _ 1 x⟩⟩

/-! ## 5. Unconditional `SoundLaunch` -/

theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem tsStepNext_emits_self (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params)
    (r : Fin 4) (pid : Fin 2) (pc : TSPC) {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff cfg p r pid pc = .emitGroup h t k) :
    t = [] ∧ h.actor = tsCta r pid ∧ (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
    (∀ tr, h.event ≠ .initiate tr) := by
  cases pc <;> simp [tsStepNext] at hnext <;>
    obtain ⟨rfl, rfl, _⟩ := hnext <;>
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩ <;>
    first
    | (rintro _ _ _ _ h; cases h; simp [Counter.IsBarrier])
    | simp [Event.bump?, Counter.IsBarrier]

private theorem tsLaunch_history_owner_eq_program {hasInputOff : Bool} {cfg : TSSyncConfig}
    {p : Params} {w : CellWrites} {s : DistState} {sched : Schedule} {f : Config TSPC}
    (run : Run (tsLaunchCfg hasInputOff cfg p w) ((tsLaunchCfg hasInputOff cfg p w).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go : ∀ {c1 c2 cs},
      ((∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
       (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a)) →
      Run (tsLaunchCfg hasInputOff cfg p w) c1 cs c2 →
      ((∀ occ ∈ c2.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
       (∀ a e es k, c2.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a)) := by
    intro c1 c2 cs h r
    induction r with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      cases st with
      | @segment a0 pc0 seg0 mem0 atPC _ _ _ _ =>
        refine ⟨fun occ hm a hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases List.mem_append.mp hm with hm | hm
          · exact h.1 occ hm a hp
          · rw [List.mem_singleton.mp hm] at hp ⊢
            simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; rfl
        · by_cases ha : a' = a0
          · subst ha
            simp only [Function.update_self, tsLaunchCfg] at hpc
            cases hc : tsCtaOf a' with
            | none => simp [hc, Next.cursor] at hpc
            | some rp =>
              rcases rp with ⟨r0, pid0⟩
              rw [hc] at hpc
              have haEq := tsCtaOf_eq_some hc
              cases hne : tsStepNext hasInputOff cfg p r0 pid0 pc0 with
              | finish => simp [hne, Next.cursor] at hpc
              | emitGroup h0 t0 k0 =>
                simp [hne, Next.cursor] at hpc
                obtain ⟨rfl, rfl, _⟩ := hpc
                obtain ⟨rfl, hact, _⟩ := tsStepNext_emits_self hasInputOff cfg p r0 pid0 pc0 hne
                intro x hx; simp at hx; subst hx; exact hact.trans haEq.symm
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | @fire a0 e0 es0 k0 _ _ atPC _ events =>
        have hself := h.2 a0 e0 es0 k0 atPC
        have hfg : ∀ {m0 es0 m1 vs1}, (∀ x ∈ es0, x.actor = a0) →
            FireGroup (tsLaunchCfg hasInputOff cfg p w) a0 m0 es0 m1 vs1 →
            ∀ occ ∈ m1.history, occ ∈ m0.history ∨ (∀ a', occ.program? = some a' → occ.owner = a') := by
          intro m0 es0 m1 vs1 hown fg
          induction fg with
          | nil => intro occ hm; exact Or.inl hm
          | cons _ _ _ _ rest ihf =>
            intro occ hm
            rcases ihf (fun x hx => hown x (List.mem_cons_of_mem _ hx)) occ hm with hmid | hnew
            · rcases List.mem_append.mp hmid with hprev | hsing
              · exact Or.inl hprev
              · rw [List.mem_singleton.mp hsing]
                exact Or.inr fun a' hp => by
                  simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
                  exact hown _ List.mem_cons_self
            · exact Or.inr hnew
        refine ⟨fun occ hm a' hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases hfg hself events occ hm with hprev | hnew
          · exact h.1 occ hprev a' hp
          · exact hnew a' hp
        · by_cases ha : a' = a0
          · subst ha; simp [Function.update_self] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | deliver _ _ _ _ _ _ _ =>
        refine ⟨fun occ hm a' hp => ?_, h.2⟩
        rcases List.mem_append.mp hm with hprev | hsing
        · exact h.1 occ hprev a' hp
        · rw [List.mem_singleton.mp hsing] at hp; simp [Occurrence.program?] at hp
  exact go ⟨fun _ hm => by simp [Launch.initial] at hm, fun a e es k hpc => by
    simp only [Launch.initial, Option.map_eq_some_iff] at hpc
    obtain ⟨_, _, hEq⟩ := hpc; cases hEq⟩ run

/-- Unconditional 7-field `SoundLaunch` for `tsLaunchCfg hasInputOff cfg p w`. -/
theorem tsLaunch_sound (hasInputOff : Bool) (cfg : TSSyncConfig) (p : Params) (w : CellWrites) :
    SoundLaunch (tsLaunchCfg hasInputOff cfg p w) where
  localNext a pc _ _ _ _ := by
    simp only [tsLaunchCfg]; cases tsCtaOf a <;> rfl
  footprints a _ := by
    simp only [tsLaunchCfg]; cases tsCtaOf a <;> exact idleSegment_footprintSound a
  pidLength a c hstart hcta := by
    simp only [tsLaunchCfg] at hstart ⊢
    cases hc : tsCtaOf a with
    | none => simp [hc] at hstart
    | some rp =>
      have haEq := tsCtaOf_eq_some hc; subst haEq
      rcases rp with ⟨r, pid⟩
      fin_cases pid <;> simp [tsCta, metaCta, pushCta, Agent.cta?] at hcta <;> subst hcta <;> rfl
  groups a pc _ h t k hnext := by
    simp only [tsLaunchCfg] at hnext
    cases hc : tsCtaOf a with
    | none => simp [hc] at hnext
    | some rp =>
      rw [hc] at hnext
      have haEq := tsCtaOf_eq_some hc
      obtain ⟨rfl, hact, _⟩ := tsStepNext_emits_self hasInputOff cfg p rp.1 rp.2 pc hnext
      refine ⟨by simp [CASGroup], fun x hx => ?_⟩
      simp at hx; subst hx; rw [hact, ← haEq]; exact agent_within_self a
  nestedPath _ _ _ run x hx y hy a hpx hpy := by
    have hown := (tsLaunch_history_owner_eq_program run).1
    rw [hown x hx a hpx, hown y hy a hpy]; exact Or.inl (agent_within_self a)
  uniqueThreadPath _ _ _ run x hx y hy _ _ _ hox hoy a b hpx hpy := by
    have hown := (tsLaunch_history_owner_eq_program run).1
    have h1 := hown x hx a hpx; have h2 := hown y hy b hpy
    rw [hox] at h1; rw [hoy] at h2; exact h1.symm.trans h2
  rosters s sched f run :=
    Launch.BarrierFree.rosters (l := tsLaunchCfg hasInputOff cfg p w) (by
      intro e ⟨a, pc, st, h, t, k, hnext, hmem⟩
      simp only [tsLaunchCfg] at hnext
      cases hc : tsCtaOf a with
      | none => simp [hc] at hnext
      | some rp =>
        rw [hc] at hnext
        obtain ⟨rfl, _, hnb, hnw, hni⟩ := tsStepNext_emits_self hasInputOff cfg p rp.1 rp.2 pc hnext
        simp only [List.mem_singleton] at hmem; subst hmem
        exact ⟨hnb, fun c cmp n m hw hb => (hnw c cmp n m hw hb).elim,
          fun tr b htr _ => (hni tr htr).elim⟩) s sched f run

/-! ## 6. Address injectivity & accessibility helpers -/

theorem tsCta_rankOf (r : Fin 4) (pid : Fin 2) : (tsCta r pid).rankOf = r.val := by
  fin_cases pid <;> rfl

theorem accessibleAt_local (a : Agent) (q : Addr) (hr : q.space = .global a.rankOf) :
    AccessibleAt tsSymm a q :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

theorem accessibleAt_symm (a : Agent) (q : Addr) (hsp : ∃ r, q.space = .global r)
    (hsym : tsSymm q.region = Bool.true) : AccessibleAt tsSymm a q := by
  obtain ⟨r, hr⟩ := hsp
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hsym⟩

theorem addr_ne_of_region {a b : Addr} (h : a.region ≠ b.region) : a ≠ b :=
  fun heq => h (congrArg Addr.region heq)

theorem tsRelaySplitsCell_inj {rl₁ rl₂ : Fin 4} {sn₁ lr₁ sn₂ lr₂ : Fin 2}
    (h : tsRelaySplitsCell rl₁ sn₁ lr₁ = tsRelaySplitsCell rl₂ sn₂ lr₂) :
    rl₁ = rl₂ ∧ sn₁ = sn₂ ∧ lr₁ = lr₂ := by
  simp only [tsRelaySplitsCell, Addr.mk.injEq, Space.global.injEq] at h
  have := sn₁.isLt; have := lr₁.isLt; have := sn₂.isLt; have := lr₂.isLt
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem tsRelayOffsetsCell_inj {rl₁ rl₂ : Fin 4} {sn₁ lr₁ sn₂ lr₂ : Fin 2}
    (h : tsRelayOffsetsCell rl₁ sn₁ lr₁ = tsRelayOffsetsCell rl₂ sn₂ lr₂) :
    rl₁ = rl₂ ∧ sn₁ = sn₂ ∧ lr₁ = lr₂ := by
  simp only [tsRelayOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
  have := sn₁.isLt; have := lr₁.isLt; have := sn₂.isLt; have := lr₂.isLt
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem tsMetaFlagCell_inj {d₁ s₁ d₂ s₂ : Fin 4}
    (h : tsMetaFlagCell d₁ s₁ = tsMetaFlagCell d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [tsMetaFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem tsRelayFlagCell_inj {rl₁ rl₂ : Fin 4} {sn₁ sn₂ : Fin 2}
    (h : tsRelayFlagCell rl₁ sn₁ = tsRelayFlagCell rl₂ sn₂) : rl₁ = rl₂ ∧ sn₁ = sn₂ := by
  simp only [tsRelayFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem tsFwdFlagCell_inj {d₁ d₂ : Fin 4} {lr₁ lr₂ : Fin 2}
    (h : tsFwdFlagCell d₁ lr₁ = tsFwdFlagCell d₂ lr₂) : d₁ = d₂ ∧ lr₁ = lr₂ := by
  simp only [tsFwdFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem tsGridFlagCell_inj {r₁ r₂ : Fin 4} {ph₁ ph₂ : Nat} {p₁ p₂ : Fin 2}
    (h : tsGridFlagCell r₁ ph₁ p₁ = tsGridFlagCell r₂ ph₂ p₂) :
    r₁ = r₂ ∧ ph₁ = ph₂ ∧ p₁ = p₂ := by
  simp only [tsGridFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  have := p₁.isLt; have := p₂.isLt
  exact ⟨Fin.ext h.1, by omega, Fin.ext (by omega)⟩

theorem tsCompFlagCell_inj {d₁ s₁ d₂ s₂ : Fin 4}
    (h : tsCompFlagCell d₁ s₁ = tsCompFlagCell d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [tsCompFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem perNodeOffCell_inj' {r₁ d₁ r₂ d₂ : Fin 4}
    (h : perNodeOffCell r₁ d₁ = perNodeOffCell r₂ d₂) : r₁ = r₂ ∧ d₁ = d₂ := by
  simp only [perNodeOffCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem inOffCell_inj' {r₁ d₁ r₂ d₂ : Fin 4}
    (h : inOffCell r₁ d₁ = inOffCell r₂ d₂) : r₁ = r₂ ∧ d₁ = d₂ := by
  simp only [inOffCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem outSplitsCell_inj' {d₁ s₁ d₂ s₂ : Fin 4}
    (h : outSplitsCell d₁ s₁ = outSplitsCell d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem outOffCell_inj' {d₁ s₁ d₂ s₂ : Fin 4}
    (h : outOffCell d₁ s₁ = outOffCell d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [outOffCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

#axiomsClean tsStepNext_matches_lowerings
/--
info: Trust assumptions used by tsStepNext_matches_lowerings:
  none
-/
#guard_msgs in #print_trust_assumptions tsStepNext_matches_lowerings

#axiomsClean tsLaunch_sound
/--
info: Trust assumptions used by tsLaunch_sound:
  none
-/
#guard_msgs in #print_trust_assumptions tsLaunch_sound

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
