import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartPrefix
import bench.tilelang.moe.all_to_all_vdev_2d_offset.Kernels
import VeriTile.Dist.Judgment
import VeriTile.Dist.FiniteRuns
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.20 (#285): TileScale `all_to_all_vdev_2d_offset` — Symbolic Multi-Rank S4 Model & Soundness

Parametric multi-rank (`W` ranks × 2 CTAs/rank, arbitrary `E` experts/rank, both `rankInRow`
routes, arbitrary split/offset tables `Params W`, arbitrary `CellWrites`) S4 launch model of
the authored TileScale kernel `bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py`
(`#284`, API pin `71e71457d40ed6e6a2dad297936bfdbff21d104b`, hand-written transcription: `#1606`
TileScale admission landed via #2375, but there is no lowering to a `Dist.Launch`).

Key features:
1. **Dynamic memory reads of every offset table:** Phase 2 loads `in_splits`/`in_offset` and
   writes remote `out_splits`/`source_offset`; Phase 3 loads `out_splits` and computes the
   exclusive prefix scan into `local_split_offset`; Phase 4 Loop 1 loads `out_splits`,
   `source_offset`, and `local_split_offset` from memory and uses those loaded values to issue
   W1 plain per-row `T.get_block` loads/stores (`send_data` → `recv_data`); Phase 4 Loop 2
   (`cw` repair) loads `local_split_offset` and writes back into `source_offset`.
2. **Exact `#284` TileScale primitive lowerings:** `tsStepNext_matches_284_lowerings` proves
   that every communication and synchronization emission of `tsStepNext` (`exStoreSplit`,
   `exStoreOff`, `metaRel`, `metaWait`, `gridArr0`, `gridWait0`, `gridArr1`, `gridWait1`,
   `compRel`, `compWait`, `pullRowLoad`, `pullRowStore`) matches the §5.5 lowering theorems in
   `bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean` (`T.st` `"gpu"`/`"weak"`,
   `T.st` `"sys"`/`"release"`, `T.wait_eq` `"sys"`/`"acquire"`, `T.atom_add` `"gpu"`/`"release"`,
   `T.wait_eq` `"gpu"`/`"acquire"`, `T.get_block` plain load+store). Uses `reach := .global`,
   zero `CountingEdge`s, and zero `.initiate` transfers.
3. **Configurable negative-control switches (`TSSyncConfig`):** supports both `skipMetaWait`
   (CTA 0 reads `out_splits`/`source_offset` before `meta_flags` `T.wait_eq`) and
   `skipGridWait0` (CTA 1 reads `local_split_offset` before `grid_barrier[0]` `T.wait_eq`).
4. **Unconditional `SoundLaunch` (`tsLaunch_sound`)** for every `W`, `P : Params W`,
   `cfg : TSSyncConfig`, and `w : CellWrites`.
5. **Source-reading boundary (DL-31, A14):** `tsLaunchCfg` is a hand-written CTA-level S4 model
   (one agent per CTA `(r, pid)`). Representing `all_to_all_vdev_2d_offset.py` therefore rests on
   **DL-31** (hand-written transcription; `#1606` admission landed, no lowering to a launch) and
   **A14** (collapsing the authored source's thread-strided exchange `idx = step * threads + tx`,
   per-peer `if tx == peer:` signal/wait guarded by `T.sync_threads()`, and `if tx == 0:` grid
   barrier into one CTA agent per `(r, pid)`).
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Bench.TileScale.AllToAllVdev2DOffset

/-! ## 1. Addresses, symmetric heap predicate, and cell helpers -/

/-- Outgoing split table cell `in_splits[r, k]` on rank `r`. -/
def inSplitsCell (r k : Nat) : Addr := ⟨.global r, "in_splits", k⟩

/-- Outgoing offset table cell `in_offset[r, k]` on rank `r`. -/
def inOffCell (r k : Nat) : Addr := ⟨.global r, "in_offset", k⟩

/-- Cross-rank Phase 2 metadata synchronization flag `meta_flags[r, peer]` on rank `r`. -/
def metaFlagCell (r peer : Nat) : Addr := ⟨.global r, "meta_flags", peer⟩

/-- Cross-rank Phase 4 completion synchronization flag `comp_flags[r, peer]` on rank `r`. -/
def compFlagCell (r peer : Nat) : Addr := ⟨.global r, "comp_flags", peer⟩

/-- Same-rank GPU-scope grid barrier word `grid_barrier[r, idx]` (`idx ∈ {0, 1}`) on rank `r`. -/
def gridBarCell (r idx : Nat) : Addr := ⟨.global r, "grid_barrier", idx⟩

/-- Symmetric peer-mapped regions for TileScale `all_to_all_vdev_2d_offset`.
Local-only regions (`local_split_offset`, `recv_data`, `grid_barrier`) are accessed strictly
on the owning CTA's own rank. -/
def tsSymm : RegionName → Bool
  | "in_splits" | "in_offset" | "out_splits" | "source_offset"
  | "send_data" | "meta_flags" | "comp_flags" => Bool.true
  | _ => Bool.false

/-- Atomic fetch-add-1 cell update modelling `T.atom_add(bar, 1, scope="gpu", sem="release")`. -/
def addOne (c : MemCell) : MemCell :=
  match c.readAs .nat with
  | some n => .of .nat (n + 1)
  | none => .of .nat 1

/-- Decode a natural number from a singleton emission result list. -/
def decodeNatRes : List (Option MemCell) → Nat
  | [some c] => (c.readAs .nat).getD 0
  | _ => 0

/-- Decode the raw `MemCell` payload from a singleton emission result list. -/
def decodeCellRes : List (Option MemCell) → MemCell
  | [some c] => c
  | _ => .of .nat 0

theorem eq_of_readAs_nat {c : MemCell} {v : Nat} (h : c.readAs .nat = some v) :
    c = .of .nat v := by
  cases c with
  | mk dt val =>
    cases dt <;> simp [MemCell.readAs] at h
    subst h; rfl

theorem readsNat_iff {σ : DistState} {q : Addr} {v : Nat} :
    ReadsNat σ q v ↔ σ.cell q = .of .nat v :=
  ⟨eq_of_readAs_nat, fun h => by simp [ReadsNat, h]⟩

@[simp] theorem addOne_of_nat (n : Nat) : addOne (.of .nat n) = .of .nat (n + 1) := rfl
@[simp] theorem decodeNatRes_of_nat (n : Nat) : decodeNatRes [some (.of .nat n)] = n := rfl
@[simp] theorem decodeCellRes_some (c : MemCell) : decodeCellRes [some c] = c := rfl

/-! ## 2. Synchronization switches, program counter, and transition function -/

/-- Synchronization switches for the TileScale `all_to_all_vdev_2d_offset` S4 launch. -/
structure TSSyncConfig where
  /-- Phase 2 cross-rank acquire wait `T.wait_eq(meta_flags[peer], 1, scope="sys", semantics="acquire")`. -/
  metaWait : Bool := Bool.true
  /-- Phase 3→4 same-rank acquire wait `T.wait_eq(grid_barrier[0], 2, scope="gpu", semantics="acquire")`
  on CTA 1 (setting `false` causes CTA 1 to read `local_split_offset` before its wait). -/
  gridWait0 : Bool := Bool.true
  deriving DecidableEq, Repr

def normalCfg : TSSyncConfig := {}
def skipMetaWaitCfg : TSSyncConfig := { metaWait := Bool.false }
def skipGridWait0Cfg : TSSyncConfig := { gridWait0 := Bool.false }

/-- Program counter for CTA `(r, pid)` (`r : Fin W`, `pid : Fin 2`) in the TileScale S4 launch. -/
inductive TSPC where
  | exLoadSplit (idx : Nat)
  | exLoadOff (idx sVal : Nat)
  | exStoreSplit (idx sVal oVal : Nat)
  | exStoreOff (idx oVal : Nat)
  | metaRel (peer : Nat)
  | metaWait (peer : Nat)
  | scanLoad (k acc : Nat)
  | scanStore (k acc nextAcc : Nat)
  | gridArr0
  | gridWait0
  | pullLoadSplit (tIdx : Nat)
  | pullLoadSrcOff (tIdx cnt : Nat)
  | pullLoadLocalOff (tIdx cnt srcOff : Nat)
  | pullRowLoad (tIdx cnt srcOff localOff i : Nat)
  | pullRowStore (tIdx cnt srcOff localOff i : Nat) (val : MemCell)
  | gridArr1
  | gridWait1
  | wbLoad (tIdx : Nat)
  | wbStore (tIdx : Nat) (val : MemCell)
  | compRel (peer : Nat)
  | compWait (peer : Nat)
  | done

/-- Entry state of Phase 3 scan (or `gridArr0` when `nsplits = 0`). -/
def afterMetaPhase {W : Nat} (P : Params W) : TSPC :=
  if 0 < P.nsplits then .scanLoad 0 0 else .gridArr0

/-- Entry state of Phase 4 Loop 1 starting at task index `tIdx`. -/
def afterPullTask {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) (tIdx : Nat) : TSPC :=
  if tIdx < (P.tasks r pid).length then .pullLoadSplit tIdx else .gridArr1

/-- Entry state of Phase 4 Loop 2 (`cw` writeback) starting at task index `tIdx`. -/
def afterWbTask {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) (tIdx : Nat) : TSPC :=
  if tIdx < (P.tasks r pid).length then .wbLoad tIdx
  else if pid.val = 0 then .compRel 0
  else .done

/-- Initial PC of CTA `(r, pid)`. -/
def tsStartPC {W : Nat} (P : Params W) (_r : Fin W) (pid : Fin 2) : TSPC :=
  if pid.val = 0 then
    if 0 < P.nsplits then .exLoadSplit 0 else .metaRel 0
  else
    .gridArr0

/-- Next-event transition for CTA `(r, pid)` under `cfg : TSSyncConfig`.
Every emitted event is a singleton group whose `Event` matches the corresponding `#284`
TileScale primitive lowering in `bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean`. -/
def tsStepNext {W : Nat} (P : Params W) (cfg : TSSyncConfig) (r : Fin W) (pid : Fin 2) :
    TSPC → Next TSPC
  | .exLoadSplit idx =>
    let a := cta r pid
    .emitGroup ⟨a, .access .load (inSplitsCell r.val (P.route.exLd r.val idx)) .plain, .noValue⟩ []
      fun vs => .exLoadOff idx (decodeNatRes vs)
  | .exLoadOff idx sVal =>
    let a := cta r pid
    .emitGroup ⟨a, .access .load (inOffCell r.val (P.route.exLd r.val idx)) .plain, .noValue⟩ []
      fun vs => .exStoreSplit idx sVal (decodeNatRes vs)
  | .exStoreSplit idx sVal oVal =>
    let a := cta r pid
    let peer := P.route.exPeer r.val idx
    let dstOff := P.route.exDst r.val idx
    .emitGroup ⟨a, .access .store (outSplitsCell peer dstOff) .plain, .store (.of .nat sVal)⟩ []
      fun _ => .exStoreOff idx oVal
  | .exStoreOff idx oVal =>
    let a := cta r pid
    let peer := P.route.exPeer r.val idx
    let dstOff := P.route.exDst r.val idx
    .emitGroup ⟨a, .access .store (srcOffCell peer dstOff) .plain, .store (.of .nat oVal)⟩ []
      fun _ => if idx + 1 < P.nsplits then .exLoadSplit (idx + 1) else .metaRel 0
  | .metaRel peer =>
    let a := cta r pid
    .emitGroup ⟨a, .access .store (metaFlagCell peer r.val) (.atomic .sys .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if peer + 1 < W then .metaRel (peer + 1)
      else if cfg.metaWait then .metaWait 0
      else afterMetaPhase P
  | .metaWait peer =>
    let a := cta r pid
    .emitGroup ⟨a, .wait (.word (metaFlagCell r.val peer)) .eq 1 (.atomic .sys .acquire),
      .noValue⟩ [] fun _ =>
      if peer + 1 < W then .metaWait (peer + 1) else afterMetaPhase P
  | .scanLoad k acc =>
    let a := cta r pid
    .emitGroup ⟨a, .access .load (outSplitsCell r.val k) .plain, .noValue⟩ []
      fun vs => .scanStore k acc (acc + decodeNatRes vs)
  | .scanStore k acc nextAcc =>
    let a := cta r pid
    .emitGroup ⟨a, .access .store (localOffCell r.val k) .plain, .store (.of .nat acc)⟩ []
      fun _ => if k + 1 < P.nsplits then .scanLoad (k + 1) nextAcc else .gridArr0
  | .gridArr0 =>
    let a := cta r pid
    .emitGroup ⟨a, .access .update (gridBarCell r.val 0) (.atomic .gpu .release),
      .update addOne⟩ [] fun _ =>
      if pid.val = 0 ∨ cfg.gridWait0 then .gridWait0 else afterPullTask P r pid 0
  | .gridWait0 =>
    let a := cta r pid
    .emitGroup ⟨a, .wait (.word (gridBarCell r.val 0)) .eq 2 (.atomic .gpu .acquire),
      .noValue⟩ [] fun _ => afterPullTask P r pid 0
  | .pullLoadSplit tIdx =>
    let a := cta r pid
    let k := (P.tasks r pid).getD tIdx 0
    .emitGroup ⟨a, .access .load (outSplitsCell r.val k) .plain, .noValue⟩ []
      fun vs => .pullLoadSrcOff tIdx (decodeNatRes vs)
  | .pullLoadSrcOff tIdx cnt =>
    let a := cta r pid
    let k := (P.tasks r pid).getD tIdx 0
    .emitGroup ⟨a, .access .load (srcOffCell r.val k) .plain, .noValue⟩ []
      fun vs => .pullLoadLocalOff tIdx cnt (decodeNatRes vs)
  | .pullLoadLocalOff tIdx cnt srcOff =>
    let a := cta r pid
    let k := (P.tasks r pid).getD tIdx 0
    .emitGroup ⟨a, .access .load (localOffCell r.val k) .plain, .noValue⟩ []
      fun vs =>
        let localOff := decodeNatRes vs
        if 0 < cnt then .pullRowLoad tIdx cnt srcOff localOff 0
        else afterPullTask P r pid (tIdx + 1)
  | .pullRowLoad tIdx cnt srcOff localOff i =>
    let a := cta r pid
    let k := (P.tasks r pid).getD tIdx 0
    let peer := P.route.taskPeer k
    .emitGroup ⟨a, .access .load (sendCell peer (srcOff + i)) .plain, .noValue⟩ []
      fun vs => .pullRowStore tIdx cnt srcOff localOff i (decodeCellRes vs)
  | .pullRowStore tIdx cnt srcOff localOff i val =>
    let a := cta r pid
    .emitGroup ⟨a, .access .store (recvCell r.val (localOff + i)) .plain, .store val⟩ []
      fun _ =>
        if i + 1 < cnt then .pullRowLoad tIdx cnt srcOff localOff (i + 1)
        else afterPullTask P r pid (tIdx + 1)
  | .gridArr1 =>
    let a := cta r pid
    .emitGroup ⟨a, .access .update (gridBarCell r.val 1) (.atomic .gpu .release),
      .update addOne⟩ [] fun _ => .gridWait1
  | .gridWait1 =>
    let a := cta r pid
    .emitGroup ⟨a, .wait (.word (gridBarCell r.val 1)) .eq 2 (.atomic .gpu .acquire),
      .noValue⟩ [] fun _ => afterWbTask P r pid 0
  | .wbLoad tIdx =>
    let a := cta r pid
    let k := (P.tasks r pid).getD tIdx 0
    .emitGroup ⟨a, .access .load (localOffCell r.val k) .plain, .noValue⟩ []
      fun vs => .wbStore tIdx (decodeCellRes vs)
  | .wbStore tIdx val =>
    let a := cta r pid
    let k := (P.tasks r pid).getD tIdx 0
    .emitGroup ⟨a, .access .store (srcOffCell r.val k) .plain, .store val⟩ []
      fun _ => afterWbTask P r pid (tIdx + 1)
  | .compRel peer =>
    let a := cta r pid
    .emitGroup ⟨a, .access .store (compFlagCell peer r.val) (.atomic .sys .release),
      .store (.of .nat 1)⟩ [] fun _ =>
      if peer + 1 < W then .compRel (peer + 1) else .compWait 0
  | .compWait peer =>
    let a := cta r pid
    .emitGroup ⟨a, .wait (.word (compFlagCell r.val peer)) .eq 1 (.atomic .sys .acquire),
      .noValue⟩ [] fun _ =>
      if peer + 1 < W then .compWait (peer + 1) else .done
  | .done => .finish

/-- Idle segment with empty read/write sets. -/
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

/-- Parametric `W`-rank × 2-CTA TileScale `all_to_all_vdev_2d_offset` S4 launch (`reach := .global`). -/
def tsLaunchCfg {W : Nat} (P : Params W) (cfg : TSSyncConfig) (w : CellWrites) : Launch TSPC where
  program a :=
    match ctaOf W a with
    | some (r, pid) => ⟨fun _ => idleSegment a, fun pc _ => tsStepNext P cfg r pid pc⟩
    | none => ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start a :=
    match ctaOf W a with
    | some (r, pid) => some (tsStartPC P r pid)
    | none => none
  symm := tsSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Standard (repaired, full-sync) TileScale `all_to_all_vdev_2d_offset` S4 launch. -/
abbrev tsLaunch {W : Nat} (P : Params W) (w : CellWrites) : Launch TSPC :=
  tsLaunchCfg P normalCfg w

/-! ## 3. Precondition, touched footprint, and postcondition -/

/-- All TileScale private synchronization flags start cleared (`0`) on every rank. -/
def TSFlagsZero (W : Nat) (init : DistState) : Prop :=
  (∀ d s : Fin W,
    ReadsNat init (metaFlagCell d.val s.val) 0 ∧
    ReadsNat init (compFlagCell d.val s.val) 0) ∧
  (∀ r : Fin W,
    ReadsNat init (gridBarCell r.val 0) 0 ∧
    ReadsNat init (gridBarCell r.val 1) 0)

/-- Precondition for `tsLaunch P w`: each rank's `in_splits` and `in_offset` match `P`
and all TileScale synchronization flags start at `0`. -/
def TSPre {W : Nat} (P : Params W) (init : DistState) : Prop :=
  (∀ s : Fin W, ∀ j < P.nsplits,
    ReadsNat init (inSplitsCell s.val j) (P.inSplits s.val j) ∧
    ReadsNat init (inOffCell s.val j) (P.inOff s.val j)) ∧
  TSFlagsZero W init

/-- Every cell that `tsLaunch P w` may write during execution. -/
def TSTouched {W : Nat} (P : Params W) (q : Addr) : Prop :=
  (∃ d : Fin W, ∃ k < P.nsplits,
    q = outSplitsCell d.val k ∨ q = srcOffCell d.val k ∨ q = localOffCell d.val k) ∨
  (∃ d : Fin W, ∃ k < P.nsplits, ∃ i < P.route.outSplits P.inSplits d.val k,
    q = recvCell d.val (P.localOff d.val k + i)) ∨
  (∃ d s : Fin W, q = metaFlagCell d.val s.val ∨ q = compFlagCell d.val s.val) ∨
  (∃ r : Fin W, q = gridBarCell r.val 0 ∨ q = gridBarCell r.val 1)

/-- Full S4 + S7 postcondition of `tsLaunch P w`:
exact payload delivery (`Delivered`), signed S7 `AllToAllV (P.route.layout ... e)` for every
decoding `dec` and expert `e < P.E`, exact final metadata tables (`out_splits`, post-`cw`
`source_offset`, `local_split_offset`), completed synchronization flags, and frame preservation
on every untouched cell. -/
def TSPost {W : Nat} (P : Params W) (init : DistState) (final : Config TSPC) : Prop :=
  Delivered P init final.mem ∧
  (∀ dec, ∀ e < P.E, AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)
    (view W dec init "send_data") (view W dec final.mem "recv_data")) ∧
  (∀ d : Fin W, ∀ k < P.nsplits,
    ReadsNat final.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k) ∧
    ReadsNat final.mem (srcOffCell d.val k) (P.localOff d.val k) ∧
    ReadsNat final.mem (localOffCell d.val k) (P.localOff d.val k)) ∧
  (∀ d s : Fin W,
    ReadsNat final.mem (metaFlagCell d.val s.val) 1 ∧
    ReadsNat final.mem (compFlagCell d.val s.val) 1) ∧
  (∀ r : Fin W,
    ReadsNat final.mem (gridBarCell r.val 0) 2 ∧
    ReadsNat final.mem (gridBarCell r.val 1) 2) ∧
  (∀ q, ¬ TSTouched P q → final.mem.cell q = init.cell q)

/-! ## 4. Direct tie to `#284` TileScale primitive lowering theorems (`Kernels.lean`) -/

/-- Every communication and synchronization emission of `tsStepNext` (`exStoreSplit`,
`exStoreOff`, `metaRel`, `metaWait`, `gridArr0`, `gridWait0`, `gridArr1`, `gridWait1`,
`compRel`, `compWait`, `pullRowLoad`, `pullRowStore`) matches the exact `Scale.Mem` /
`Scale.Comm` / `Rows.TileScale.«get_block»` lowering proved in `#284` (`Kernels.lean`). -/
theorem tsStepNext_matches_284_lowerings {W : Nat} (P : Params W) (cfg : TSSyncConfig)
    (r : Fin W) (pid : Fin 2) (x : VeriTile.Dist.Primitive.Args) :
    (∀ idx sVal oVal,
      tsStepNext P cfg r pid (.exStoreSplit idx sVal oVal) =
        .emitGroup ⟨cta r pid, .access .store (outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)) .plain,
          .store (.of .nat sVal)⟩ [] (fun _ => .exStoreOff idx oVal) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "weak"
        { x with cells := [outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)] } =
        some (.lanes [[.access .store (outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)) .plain]]) ∧
      tsStepNext P cfg r pid (.exStoreOff idx oVal) =
        .emitGroup ⟨cta r pid, .access .store (srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)) .plain,
          .store (.of .nat oVal)⟩ []
          (fun _ => if idx + 1 < P.nsplits then .exLoadSplit (idx + 1) else .metaRel 0) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "gpu" "weak"
        { x with cells := [srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)] } =
        some (.lanes [[.access .store (srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)) .plain]])) ∧
    (∀ peer,
      tsStepNext P cfg r pid (.metaRel peer) =
        .emitGroup ⟨cta r pid, .access .store (metaFlagCell peer r.val) (.atomic .sys .release),
          .store (.of .nat 1)⟩ []
          (fun _ => if peer + 1 < W then .metaRel (peer + 1) else if cfg.metaWait then .metaWait 0 else afterMetaPhase P) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "sys" "release"
        { x with cells := [metaFlagCell peer r.val] } =
        some (.lanes [[.access .store (metaFlagCell peer r.val) (.atomic .sys .release)]]) ∧
      tsStepNext P cfg r pid (.metaWait peer) =
        .emitGroup ⟨cta r pid, .wait (.word (metaFlagCell r.val peer)) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ []
          (fun _ => if peer + 1 < W then .metaWait (peer + 1) else afterMetaPhase P) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := metaFlagCell r.val peer, value := 1 } =
        some (.events [.wait (.word (metaFlagCell r.val peer)) .eq 1 (.atomic .sys .acquire)])) ∧
    (tsStepNext P cfg r pid .gridArr0 =
        .emitGroup ⟨cta r pid, .access .update (gridBarCell r.val 0) (.atomic .gpu .release),
          .update addOne⟩ []
          (fun _ => if pid.val = 0 ∨ cfg.gridWait0 then .gridWait0 else afterPullTask P r pid 0) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .atomAdd "gpu" "release"
        { x with cells := [gridBarCell r.val 0] } =
        some (.lanes [[.access .update (gridBarCell r.val 0) (.atomic .gpu .release)]]) ∧
      tsStepNext P cfg r pid .gridWait0 =
        .emitGroup ⟨cta r pid, .wait (.word (gridBarCell r.val 0)) .eq 2 (.atomic .gpu .acquire),
          .noValue⟩ [] (fun _ => afterPullTask P r pid 0) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "gpu" "acquire"
        { x with word := gridBarCell r.val 0, value := 2 } =
        some (.events [.wait (.word (gridBarCell r.val 0)) .eq 2 (.atomic .gpu .acquire)]) ∧
      tsStepNext P cfg r pid .gridArr1 =
        .emitGroup ⟨cta r pid, .access .update (gridBarCell r.val 1) (.atomic .gpu .release),
          .update addOne⟩ [] (fun _ => .gridWait1) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .atomAdd "gpu" "release"
        { x with cells := [gridBarCell r.val 1] } =
        some (.lanes [[.access .update (gridBarCell r.val 1) (.atomic .gpu .release)]]) ∧
      tsStepNext P cfg r pid .gridWait1 =
        .emitGroup ⟨cta r pid, .wait (.word (gridBarCell r.val 1)) .eq 2 (.atomic .gpu .acquire),
          .noValue⟩ [] (fun _ => afterWbTask P r pid 0) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "gpu" "acquire"
        { x with word := gridBarCell r.val 1, value := 2 } =
        some (.events [.wait (.word (gridBarCell r.val 1)) .eq 2 (.atomic .gpu .acquire)])) ∧
    (∀ peer,
      tsStepNext P cfg r pid (.compRel peer) =
        .emitGroup ⟨cta r pid, .access .store (compFlagCell peer r.val) (.atomic .sys .release),
          .store (.of .nat 1)⟩ []
          (fun _ => if peer + 1 < W then .compRel (peer + 1) else .compWait 0) ∧
      VeriTile.TileLang.Scale.Mem.lower apiPin .st "sys" "release"
        { x with cells := [compFlagCell peer r.val] } =
        some (.lanes [[.access .store (compFlagCell peer r.val) (.atomic .sys .release)]]) ∧
      tsStepNext P cfg r pid (.compWait peer) =
        .emitGroup ⟨cta r pid, .wait (.word (compFlagCell r.val peer)) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ []
          (fun _ => if peer + 1 < W then .compWait (peer + 1) else .done) ∧
      VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := compFlagCell r.val peer, value := 1 } =
        some (.events [.wait (.word (compFlagCell r.val peer)) .eq 1 (.atomic .sys .acquire)])) ∧
    (∀ tIdx cnt srcOff localOff i val,
      let k := (P.tasks r pid).getD tIdx 0
      let peer := P.route.taskPeer k
      let src := sendCell peer (srcOff + i)
      let dst := recvCell r.val (localOff + i)
      tsStepNext P cfg r pid (.pullRowLoad tIdx cnt srcOff localOff i) =
        .emitGroup ⟨cta r pid, .access .load src .plain, .noValue⟩ []
          (fun vs => .pullRowStore tIdx cnt srcOff localOff i (decodeCellRes vs)) ∧
      tsStepNext P cfg r pid (.pullRowStore tIdx cnt srcOff localOff i val) =
        .emitGroup ⟨cta r pid, .access .store dst .plain, .store val⟩ []
          (fun _ => if i + 1 < cnt then .pullRowLoad tIdx cnt srcOff localOff (i + 1) else afterPullTask P r pid (tIdx + 1)) ∧
      VeriTile.Dist.Primitive.Rows.TileScale.«get_block».instantiate { x with src := [src], dst := [dst] } =
        some (.lanes [[.access .load src .plain, .access .store dst .plain]])) := by
  refine ⟨fun idx sVal oVal => ⟨rfl, lower_meta_plain_store _ x, rfl, lower_meta_plain_store _ x⟩,
          fun peer => ⟨rfl, lower_sys_release_store _ x, rfl, lower_sys_acquire_wait _ 1 x⟩,
          ⟨rfl, lower_grid_atom_add_release _ x, rfl, lower_grid_acquire_wait _ 2 x,
           rfl, lower_grid_atom_add_release _ x, rfl, lower_grid_acquire_wait _ 2 x⟩,
          fun peer => ⟨rfl, lower_sys_release_store _ x, rfl, lower_sys_acquire_wait _ 1 x⟩,
          fun tIdx cnt srcOff localOff i val => ⟨rfl, rfl, ?_⟩⟩
  simpa using lower_get_block
    { x with
      src := [sendCell (P.route.taskPeer ((P.tasks r pid).getD tIdx 0)) (srcOff + i)]
      dst := [recvCell r.val (localOff + i)] } rfl

/-! ## 5. Unconditional `SoundLaunch` for every `W`, `P`, `cfg`, `w` -/

theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem tsStepNext_emits_self {W : Nat} (P : Params W) (cfg : TSSyncConfig)
    (r : Fin W) (pid : Fin 2) (pc : TSPC) {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext P cfg r pid pc = .emitGroup h t k) :
    t = [] ∧ h.actor = cta r pid ∧ (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
    (∀ tr, h.event ≠ .initiate tr) := by
  cases pc <;> simp [tsStepNext] at hnext <;>
    obtain ⟨rfl, rfl, _⟩ := hnext <;>
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩ <;>
    first
    | (rintro _ _ _ _ h; cases h; simp [Counter.IsBarrier])
    | simp [Event.bump?, Counter.IsBarrier]

private theorem tsLaunch_history_owner_eq_program {W : Nat} {P : Params W} {cfg : TSSyncConfig}
    {w : CellWrites} {s : DistState} {sched : Schedule} {f : Config TSPC}
    (run : Run (tsLaunchCfg P cfg w) ((tsLaunchCfg P cfg w).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go : ∀ {c1 c2 cs},
      ((∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
       (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a)) →
      Run (tsLaunchCfg P cfg w) c1 cs c2 →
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
            cases hc : ctaOf W a' with
            | none => simp [hc, Next.cursor] at hpc
            | some rp =>
              rcases rp with ⟨r0, pid0⟩
              rw [hc] at hpc
              have haEq := ctaOf_eq_some hc
              cases hne : tsStepNext P cfg r0 pid0 pc0 with
              | finish => simp [hne, Next.cursor] at hpc
              | emitGroup h0 t0 k0 =>
                simp [hne, Next.cursor] at hpc
                obtain ⟨rfl, rfl, _⟩ := hpc
                obtain ⟨rfl, hact, _⟩ := tsStepNext_emits_self P cfg r0 pid0 pc0 hne
                intro x hx; simp at hx; subst hx; exact hact.trans haEq.symm
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | @fire a0 e0 es0 k0 _ _ atPC _ events =>
        have hself := h.2 a0 e0 es0 k0 atPC
        have hfg : ∀ {m0 es0 m1 vs1}, (∀ x ∈ es0, x.actor = a0) →
            FireGroup (tsLaunchCfg P cfg w) a0 m0 es0 m1 vs1 →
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

/-- Unconditional `SoundLaunch` for `tsLaunchCfg P cfg w` (every `W`, `P`, `cfg`, `w`). -/
theorem tsLaunch_sound {W : Nat} (P : Params W) (cfg : TSSyncConfig) (w : CellWrites) :
    SoundLaunch (tsLaunchCfg P cfg w) where
  localNext a pc _ _ _ _ := by
    simp only [tsLaunchCfg]; cases ctaOf W a <;> rfl
  footprints a _ := by
    simp only [tsLaunchCfg]; cases ctaOf W a <;> exact idleSegment_footprintSound a
  pidLength a c hstart hcta := by
    simp only [tsLaunchCfg] at hstart ⊢
    cases hc : ctaOf W a with
    | none => simp [hc] at hstart
    | some rp =>
      have haEq := ctaOf_eq_some hc; subst haEq
      simp only [cta, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
  groups a pc _ h t k hnext := by
    simp only [tsLaunchCfg] at hnext
    cases hc : ctaOf W a with
    | none => simp [hc] at hnext
    | some rp =>
      rw [hc] at hnext
      have haEq := ctaOf_eq_some hc
      obtain ⟨rfl, hact, _⟩ := tsStepNext_emits_self P cfg rp.1 rp.2 pc hnext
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
    Launch.BarrierFree.rosters (l := tsLaunchCfg P cfg w) (by
      intro e ⟨a, pc, st, h, t, k, hnext, hmem⟩
      simp only [tsLaunchCfg] at hnext
      cases hc : ctaOf W a with
      | none => simp [hc] at hnext
      | some rp =>
        rw [hc] at hnext
        obtain ⟨rfl, _, hnb, hnw, hni⟩ := tsStepNext_emits_self P cfg rp.1 rp.2 pc hnext
        simp only [List.mem_singleton] at hmem; subst hmem
        exact ⟨hnb, fun c cmp n m hw hb => (hnw c cmp n m hw hb).elim,
          fun tr b htr _ => (hni tr htr).elim⟩) s sched f run

/-! ## 6. Address injectivity & accessibility helpers -/

theorem accessibleAt_local (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt tsSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

theorem accessibleAt_symm (a : Agent) (p : Addr) (hsp : ∃ r, p.space = .global r)
    (hsym : tsSymm p.region = Bool.true) : AccessibleAt tsSymm a p := by
  obtain ⟨r, hr⟩ := hsp
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hsym⟩

theorem cta_inj {W : Nat} {r₁ r₂ : Fin W} {p₁ p₂ : Fin 2}
    (h : cta r₁ p₁ = cta r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [cta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem addr_ne_of_region {a b : Addr} (h : a.region ≠ b.region) : a ≠ b :=
  fun heq => h (congrArg Addr.region heq)

theorem metaFlagCell_inj {r₁ p₁ r₂ p₂ : Nat}
    (h : metaFlagCell r₁ p₁ = metaFlagCell r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [metaFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem compFlagCell_inj {r₁ p₁ r₂ p₂ : Nat}
    (h : compFlagCell r₁ p₁ = compFlagCell r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [compFlagCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem gridBarCell_inj {r₁ i₁ r₂ i₂ : Nat}
    (h : gridBarCell r₁ i₁ = gridBarCell r₂ i₂) : r₁ = r₂ ∧ i₁ = i₂ := by
  simp only [gridBarCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem outSplitsCell_inj {r₁ k₁ r₂ k₂ : Nat}
    (h : outSplitsCell r₁ k₁ = outSplitsCell r₂ k₂) : r₁ = r₂ ∧ k₁ = k₂ := by
  simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem srcOffCell_inj {r₁ k₁ r₂ k₂ : Nat}
    (h : srcOffCell r₁ k₁ = srcOffCell r₂ k₂) : r₁ = r₂ ∧ k₁ = k₂ := by
  simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem localOffCell_inj {r₁ k₁ r₂ k₂ : Nat}
    (h : localOffCell r₁ k₁ = localOffCell r₂ k₂) : r₁ = r₂ ∧ k₁ = k₂ := by
  simp only [localOffCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem recvCell_inj' {r₁ i₁ r₂ i₂ : Nat}
    (h : recvCell r₁ i₁ = recvCell r₂ i₂) : r₁ = r₂ ∧ i₁ = i₂ := by
  simp only [recvCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

#axiomsClean tsStepNext_matches_284_lowerings
/--
info: Trust assumptions used by tsStepNext_matches_284_lowerings:
  none
-/
#guard_msgs in #print_trust_assumptions tsStepNext_matches_284_lowerings

#axiomsClean tsLaunch_sound
/--
info: Trust assumptions used by tsLaunch_sound:
  none
-/
#guard_msgs in #print_trust_assumptions tsLaunch_sound

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
