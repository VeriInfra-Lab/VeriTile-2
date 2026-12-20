import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Model

/-!
# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — Ghost-PC Invariant & Step Budget

Defines the reachable-state invariant `InvAt` / `RunInv` for `tsLaunch hasInputOff p w`
(both `hasInputOff = false` and `hasInputOff = true`), using a ghost PC map
`g : Fin 4 → Fin 2 → Option (TSPC × Bool)` so that:
1. Every memory milestone (`perNodeDone`, `inOffDone`, `gridRelDone`, `gridWaitDone`,
   `exSplitDone`, `exOffDone`, `metaRelDone`, `metaWaitDone`, `outSplitDone`, `outOffDone`,
   `relayWaitDone`, `hop1DescSplitDone`, `hop1DescOffDone`, `hop1ElemDone`, `relayRelDone`,
   `hop2ElemDone`, `fwdRelDone`, `fwdWaitDone`, `pullElemDone`, `compRelDone`, `compWaitDone`)
   is a pure function of `Option (TSPC × Bool)` invariant under `segment` steps.
2. `totalBudget hasInputOff p g` decreases strictly by `1` on every S4 step and reaches `0`
   iff `Complete c`, giving the exact closed-form step bound `tsStepBound hasInputOff p`.
3. `AccessTag` classifies every recorded memory access in `c.history`, supplying pure
   `po` + `SyncEdge.hb_of_readsFrom` chains (zero `CountingEdge`s) for `DRF`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch

/-! ## 1. Ghost PC map, cursor decoding, and coarse monotonic phase ranks -/

/-- Ghost state per CTA: `some (pc, false)` = `.ready pc`, `some (pc, true)` = `.waiting` on
`tsStepNext`'s emission for `pc`, `none` = finished (`c.pc = none`). -/
abbrev GhostMap := Fin 4 → Fin 2 → Option (TSPC × Bool)

/-- Decode a ghost entry into its concrete `Option (Cursor TSPC)` at `normalCfg`. -/
def ghostCursor (hasInputOff : Bool) (p : Params) (r : Fin 4) (pid : Fin 2) :
    Option (TSPC × Bool) → Option (Cursor TSPC)
  | some (pc, Bool.false) => some (.ready pc)
  | some (pc, Bool.true) => (tsStepNext hasInputOff normalCfg p r pid pc).cursor
  | none => none

/-- Coarse monotonic phase rank (0..18) of each `TSPC` state. -/
def pcRank : TSPC → Nat
  | .p1StorePerNode0 _ | .p1LoadPerNode _ | .p1StorePerNode1 _ _ => 0
  | .p1ScanInLoad _ _ | .p1ScanInStore _ _ _ => 1
  | .gridRel 0 => 2
  | .gridWait 0 => 3
  | .exLoadSplit _ | .exLoadPerNodeOff _ _ | .exStoreSplit _ _ _ | .exStoreOff _ _ => 4
  | .hop1LoadSplit _ _ | .hop1LoadInOff _ _ _ | .hop1LoadPerNodeOff _ _ _ _
  | .hop1StoreRelaySplit _ _ _ _ _ | .hop1StoreRelayOff _ _ _ _ _
  | .hop1ElemLoad _ _ _ _ _ _ | .hop1ElemStore _ _ _ _ _ _ _ | .relayRel _ => 4
  | .metaRel _ => 5
  | .metaWait _ => 6
  | .outScanLoad _ _ | .outScanStoreSplit _ _ _ | .outScanStoreOff _ _ _ => 7
  | .relayWait _ => 8
  | .hop2LoadSplit _ _ | .hop2LoadOff _ _ _ | .hop2ElemLoad _ _ _ _ _
  | .hop2ElemStore _ _ _ _ _ _ | .fwdRel _ => 9
  | .gridRel 1 => 10
  | .gridWait 1 => 11
  | .fwdWait => 12
  | .pullLoadSplit _ | .pullLoadOutOff _ _ | .pullElemLoad _ _ _ _ | .pullElemStore _ _ _ _ _ => 13
  | .gridRel _ => 14
  | .gridWait _ => 15
  | .compRel _ => 16
  | .compWait _ => 17
  | .done => 18

def ghostRank : Option (TSPC × Bool) → Nat
  | some (pc, _) => pcRank pc
  | none => 18

/-! ## 2. Named milestone emissions -/

def gridRelEmit (r : Fin 4) (phase : Nat) (pid : Fin 2) : Emission :=
  ⟨tsCta r pid, .access .store (tsGridFlagCell r phase pid) (.atomic .gpu .release), .store (.of .nat 1)⟩

def gridWaitEmit (r : Fin 4) (phase : Nat) (pid : Fin 2) : Emission :=
  ⟨tsCta r pid, .wait (.word (tsGridFlagCell r phase (peerPid pid))) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def metaRelEmit (s d : Fin 4) : Emission :=
  ⟨tsCta s 0, .access .store (tsMetaFlagCell d s) (.atomic .sys .release), .store (.of .nat 1)⟩

def metaWaitEmit (d s : Fin 4) : Emission :=
  ⟨tsCta d 0, .wait (.word (tsMetaFlagCell d s)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def relayRelEmit (s : Fin 4) (tn : Fin 2) : Emission :=
  ⟨tsCta s 1, .access .store (tsRelayFlagCell (relayOf s tn) (nodeOf s)) (.atomic .sys .release), .store (.of .nat 1)⟩

def relayWaitEmit (rl : Fin 4) (sn : Fin 2) : Emission :=
  ⟨tsCta rl 0, .wait (.word (tsRelayFlagCell rl sn)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def fwdRelEmit (rl : Fin 4) (lr : Fin 2) : Emission :=
  ⟨tsCta rl 0, .access .store (tsFwdFlagCell (rankOf (nodeOf rl) lr) (localRankOf rl)) (.atomic .sys .release), .store (.of .nat 1)⟩

def fwdWaitEmit (d : Fin 4) (pid : Fin 2) : Emission :=
  ⟨tsCta d pid, .wait (.word (tsFwdFlagCell d pid)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def compRelEmit (s d : Fin 4) : Emission :=
  ⟨tsCta s 0, .access .store (tsCompFlagCell d s) (.atomic .sys .release), .store (.of .nat 1)⟩

def compWaitEmit (d s : Fin 4) : Emission :=
  ⟨tsCta d 0, .wait (.word (tsCompFlagCell d s)) .eq 1 (.atomic .sys .acquire), .noValue⟩

/-! ## 3. Pure milestone predicates (manifestly invariant under `segment` steps) -/

def perNodeDone (d : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.p1StorePerNode0 tn, _) => decide ((nodeOf d).val < tn)
  | some (.p1LoadPerNode tn, _) | some (.p1StorePerNode1 tn _, _) =>
      decide ((nodeOf d).val < tn ∨ ((nodeOf d).val = tn ∧ localRankOf d = 0))
  | _ => Bool.true

def inOffDone (d : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.p1ScanInLoad k _, _) | some (.p1ScanInStore k _ _, _) => decide (d.val < k)
  | g => decide (2 ≤ ghostRank g)

def gridRelDone (phase : Nat) (g : Option (TSPC × Bool)) : Bool :=
  match phase with
  | 0 => decide (3 ≤ ghostRank g)
  | 1 => decide (11 ≤ ghostRank g)
  | _ => decide (15 ≤ ghostRank g)

def gridWaitDone (phase : Nat) (g : Option (TSPC × Bool)) : Bool :=
  match phase with
  | 0 => decide (4 ≤ ghostRank g)
  | 1 => decide (12 ≤ ghostRank g)
  | _ => decide (16 ≤ ghostRank g)

def exSplitDone (d : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.exLoadSplit k, _) | some (.exLoadPerNodeOff k _, _) | some (.exStoreSplit k _ _, _) =>
      decide (d.val < k)
  | some (.exStoreOff k _, _) => decide (d.val ≤ k)
  | g => decide (5 ≤ ghostRank g)

def exOffDone (d : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.exLoadSplit k, _) | some (.exLoadPerNodeOff k _, _)
  | some (.exStoreSplit k _ _, _) | some (.exStoreOff k _, _) =>
      decide (d.val < k)
  | g => decide (5 ≤ ghostRank g)

def metaRelDone (d : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.metaRel k, _) => decide (d.val < k)
  | g => decide (6 ≤ ghostRank g)

def metaWaitDone (s : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.metaWait k, _) => decide (s.val < k)
  | g => decide (7 ≤ ghostRank g)

def outSplitDone (s : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.outScanLoad k _, _) | some (.outScanStoreSplit k _ _, _) => decide (s.val < k)
  | some (.outScanStoreOff k _ _, _) => decide (s.val ≤ k)
  | g => decide (8 ≤ ghostRank g)

def outOffDone (s : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.outScanLoad k _, _) | some (.outScanStoreSplit k _ _, _) | some (.outScanStoreOff k _ _, _) =>
      decide (s.val < k)
  | g => decide (8 ≤ ghostRank g)

def relayWaitDone (sn : Fin 2) : Option (TSPC × Bool) → Bool
  | some (.relayWait k, _) => decide (sn.val < k)
  | g => decide (9 ≤ ghostRank g)

def hop1DescSplitDone (tn lr : Fin 2) : Option (TSPC × Bool) → Bool
  | some (.hop1LoadSplit t l, _) | some (.hop1LoadInOff t l _, _)
  | some (.hop1LoadPerNodeOff t l _ _, _) | some (.hop1StoreRelaySplit t l _ _ _, _) =>
      decide (tn.val < t ∨ (tn.val = t ∧ lr.val < l))
  | some (.hop1StoreRelayOff t l _ _ _, _) | some (.hop1ElemLoad t l _ _ _ _, _)
  | some (.hop1ElemStore t l _ _ _ _ _, _) =>
      decide (tn.val < t ∨ (tn.val = t ∧ lr.val ≤ l))
  | some (.relayRel t, _) => decide (tn.val ≤ t)
  | g => decide (10 ≤ ghostRank g)

def hop1DescOffDone (tn lr : Fin 2) : Option (TSPC × Bool) → Bool
  | some (.hop1LoadSplit t l, _) | some (.hop1LoadInOff t l _, _)
  | some (.hop1LoadPerNodeOff t l _ _, _) | some (.hop1StoreRelaySplit t l _ _ _, _)
  | some (.hop1StoreRelayOff t l _ _ _, _) =>
      decide (tn.val < t ∨ (tn.val = t ∧ lr.val < l))
  | some (.hop1ElemLoad t l _ _ _ _, _) | some (.hop1ElemStore t l _ _ _ _ _, _) =>
      decide (tn.val < t ∨ (tn.val = t ∧ lr.val ≤ l))
  | some (.relayRel t, _) => decide (tn.val ≤ t)
  | g => decide (10 ≤ ghostRank g)

def hop1ElemDone (tn lr : Fin 2) (i : Nat) : Option (TSPC × Bool) → Bool
  | some (.hop1LoadSplit t l, _) | some (.hop1LoadInOff t l _, _)
  | some (.hop1LoadPerNodeOff t l _ _, _) | some (.hop1StoreRelaySplit t l _ _ _, _)
  | some (.hop1StoreRelayOff t l _ _ _, _) =>
      decide (tn.val < t ∨ (tn.val = t ∧ lr.val < l))
  | some (.hop1ElemLoad t l _ _ _ j, _) | some (.hop1ElemStore t l _ _ _ j _, _) =>
      decide (tn.val < t ∨ (tn.val = t ∧ lr.val < l) ∨ (tn.val = t ∧ lr.val = l ∧ i < j))
  | some (.relayRel t, _) => decide (tn.val ≤ t)
  | g => decide (10 ≤ ghostRank g)

def relayRelDone (tn : Fin 2) : Option (TSPC × Bool) → Bool
  | some (.hop1LoadSplit t _, _) | some (.hop1LoadInOff t _ _, _)
  | some (.hop1LoadPerNodeOff t _ _ _, _) | some (.hop1StoreRelaySplit t _ _ _ _, _)
  | some (.hop1StoreRelayOff t _ _ _ _, _) | some (.hop1ElemLoad t _ _ _ _ _, _)
  | some (.hop1ElemStore t _ _ _ _ _ _, _) | some (.relayRel t, _) =>
      decide (tn.val < t)
  | g => decide (10 ≤ ghostRank g)

def hop2ElemDone (lr sn : Fin 2) (i : Nat) : Option (TSPC × Bool) → Bool
  | some (.hop2LoadSplit l s, _) | some (.hop2LoadOff l s _, _) =>
      decide (lr.val < l ∨ (lr.val = l ∧ sn.val < s))
  | some (.hop2ElemLoad l s _ _ j, _) | some (.hop2ElemStore l s _ _ j _, _) =>
      decide (lr.val < l ∨ (lr.val = l ∧ sn.val < s) ∨ (lr.val = l ∧ sn.val = s ∧ i < j))
  | some (.fwdRel l, _) => decide (lr.val ≤ l)
  | g => decide (10 ≤ ghostRank g)

def fwdRelDone (lr : Fin 2) : Option (TSPC × Bool) → Bool
  | some (.hop2LoadSplit l _, _) | some (.hop2LoadOff l _ _, _)
  | some (.hop2ElemLoad l _ _ _ _, _) | some (.hop2ElemStore l _ _ _ _ _, _)
  | some (.fwdRel l, _) =>
      decide (lr.val < l)
  | g => decide (10 ≤ ghostRank g)

def fwdWaitDone (g : Option (TSPC × Bool)) : Bool := decide (13 ≤ ghostRank g)

def pullElemDone (sn : Fin 2) (i : Nat) : Option (TSPC × Bool) → Bool
  | some (.pullLoadSplit s, _) | some (.pullLoadOutOff s _, _) => decide (sn.val < s)
  | some (.pullElemLoad s _ _ j, _) | some (.pullElemStore s _ _ j _, _) =>
      decide (sn.val < s ∨ (sn.val = s ∧ i < j))
  | g => decide (14 ≤ ghostRank g)

def compRelDone (d : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.compRel k, _) => decide (d.val < k)
  | g => decide (17 ≤ ghostRank g)

def compWaitDone (s : Fin 4) : Option (TSPC × Bool) → Bool
  | some (.compWait k, _) => decide (s.val < k)
  | g => decide (18 ≤ ghostRank g)

/-! ## 4. Well-typedness of `TSPC` payloads (`ValidPC`, `ValidGhost`) -/

def ValidPC (hasInputOff : Bool) (p : Params) (init : DistState) (r : Fin 4) (pid : Fin 2) :
    TSPC → Prop
  | .p1StorePerNode0 tn => pid = 0 ∧ tn < 2
  | .p1LoadPerNode tn => pid = 0 ∧ tn < 2
  | .p1StorePerNode1 tn v =>
      pid = 0 ∧ tn < 2 ∧ v = p.count r (rankOf (fin2Of tn) 0)
  | .p1ScanInLoad k acc =>
      pid = 0 ∧ hasInputOff = Bool.false ∧ k < 4 ∧ acc = p.sendOffset r (fin4Of k)
  | .p1ScanInStore k acc nextAcc =>
      pid = 0 ∧ hasInputOff = Bool.false ∧ k < 4 ∧
      acc = p.sendOffset r (fin4Of k) ∧ nextAcc = acc + p.count r (fin4Of k)
  | .gridRel phase => phase < 3
  | .gridWait phase => phase < 3
  | .exLoadSplit d => pid = 0 ∧ d < 4
  | .exLoadPerNodeOff d sv => pid = 0 ∧ d < 4 ∧ sv = p.count r (fin4Of d)
  | .exStoreSplit d sv pv =>
      pid = 0 ∧ d < 4 ∧ sv = p.count r (fin4Of d) ∧ pv = p.perNodeOffset r (fin4Of d)
  | .exStoreOff d pv => pid = 0 ∧ d < 4 ∧ pv = p.perNodeOffset r (fin4Of d)
  | .metaRel d => pid = 0 ∧ d < 4
  | .metaWait s => pid = 0 ∧ s < 4
  | .outScanLoad s acc => pid = 0 ∧ s < 4 ∧ acc = p.recvOffset r (fin4Of s)
  | .outScanStoreSplit s acc cnt =>
      pid = 0 ∧ s < 4 ∧ acc = p.recvOffset r (fin4Of s) ∧ cnt = p.count (fin4Of s) r
  | .outScanStoreOff s acc cnt =>
      pid = 0 ∧ s < 4 ∧ acc = p.recvOffset r (fin4Of s) ∧ cnt = p.count (fin4Of s) r
  | .relayWait sn => pid = 0 ∧ sn < 2
  | .hop2LoadSplit lr sn => pid = 0 ∧ lr < 2 ∧ sn < 2
  | .hop2LoadOff lr sn cnt =>
      pid = 0 ∧ lr < 2 ∧ sn < 2 ∧
      cnt = p.count (rankOf (fin2Of sn) (localRankOf r)) (rankOf (nodeOf r) (fin2Of lr))
  | .hop2ElemLoad lr sn cnt pnOff i =>
      pid = 0 ∧ lr < 2 ∧ sn < 2 ∧
      let src := rankOf (fin2Of sn) (localRankOf r)
      let dst := rankOf (nodeOf r) (fin2Of lr)
      cnt = p.count src dst ∧ pnOff = p.perNodeOffset src dst ∧ i < cnt * p.H
  | .hop2ElemStore lr sn cnt pnOff i val =>
      pid = 0 ∧ lr < 2 ∧ sn < 2 ∧
      let src := rankOf (fin2Of sn) (localRankOf r)
      let dst := rankOf (nodeOf r) (fin2Of lr)
      cnt = p.count src dst ∧ pnOff = p.perNodeOffset src dst ∧ i < cnt * p.H ∧
      val = init.cell (p.sendDataCell src dst i)
  | .fwdRel lr => pid = 0 ∧ lr < 2
  | .hop1LoadSplit tn lr => pid = 1 ∧ tn < 2 ∧ lr < 2
  | .hop1LoadInOff tn lr cnt =>
      pid = 1 ∧ tn < 2 ∧ lr < 2 ∧ cnt = p.count r (rankOf (fin2Of tn) (fin2Of lr))
  | .hop1LoadPerNodeOff tn lr cnt inOff =>
      pid = 1 ∧ tn < 2 ∧ lr < 2 ∧
      let d := rankOf (fin2Of tn) (fin2Of lr)
      cnt = p.count r d ∧ inOff = p.sendOffset r d
  | .hop1StoreRelaySplit tn lr cnt inOff pnOff =>
      pid = 1 ∧ tn < 2 ∧ lr < 2 ∧
      let d := rankOf (fin2Of tn) (fin2Of lr)
      cnt = p.count r d ∧ inOff = p.sendOffset r d ∧ pnOff = p.perNodeOffset r d
  | .hop1StoreRelayOff tn lr cnt inOff pnOff =>
      pid = 1 ∧ tn < 2 ∧ lr < 2 ∧
      let d := rankOf (fin2Of tn) (fin2Of lr)
      cnt = p.count r d ∧ inOff = p.sendOffset r d ∧ pnOff = p.perNodeOffset r d
  | .hop1ElemLoad tn lr cnt inOff pnOff i =>
      pid = 1 ∧ tn < 2 ∧ lr < 2 ∧
      let d := rankOf (fin2Of tn) (fin2Of lr)
      cnt = p.count r d ∧ inOff = p.sendOffset r d ∧ pnOff = p.perNodeOffset r d ∧ i < cnt * p.H
  | .hop1ElemStore tn lr cnt inOff pnOff i val =>
      pid = 1 ∧ tn < 2 ∧ lr < 2 ∧
      let d := rankOf (fin2Of tn) (fin2Of lr)
      cnt = p.count r d ∧ inOff = p.sendOffset r d ∧ pnOff = p.perNodeOffset r d ∧ i < cnt * p.H ∧
      val = init.cell (p.sendDataCell r d i)
  | .relayRel tn => pid = 1 ∧ tn < 2
  | .fwdWait => True
  | .pullLoadSplit sn => sn < 2
  | .pullLoadOutOff sn cnt => sn < 2 ∧ cnt = p.count (rankOf (fin2Of sn) pid) r
  | .pullElemLoad sn cnt outOff i =>
      sn < 2 ∧
      let src := rankOf (fin2Of sn) pid
      cnt = p.count src r ∧ outOff = p.recvOffset r src ∧ i < cnt * p.H
  | .pullElemStore sn cnt outOff i val =>
      sn < 2 ∧
      let src := rankOf (fin2Of sn) pid
      cnt = p.count src r ∧ outOff = p.recvOffset r src ∧ i < cnt * p.H ∧
      val = init.cell (p.sendDataCell src r i)
  | .compRel d => pid = 0 ∧ d < 4
  | .compWait s => pid = 0 ∧ s < 4
  | .done => True

def ValidGhost (hasInputOff : Bool) (p : Params) (init : DistState) (r : Fin 4) (pid : Fin 2) :
    Option (TSPC × Bool) → Prop
  | some (pc, Bool.false) => ValidPC hasInputOff p init r pid pc
  | some (pc, Bool.true) => ValidPC hasInputOff p init r pid pc ∧ pc ≠ .done
  | none => True

/-! ## 5. Exact remaining step budget (`totalBudget`, `tsStepBound`) -/

/-- Remaining steps for CTA `(r, pid)` from GR3 (`gridRel 2`) to completion (`none`). -/
def tailFromGR3 (pid : Fin 2) : Nat :=
  4 + (if pid = 0 then 16 + 1 else 1)

/-- Remaining steps for a single Phase 4 pull split `(r, pid, sn)` from `pullLoadSplit sn`. -/
def pullSplitCost (p : Params) (r : Fin 4) (pid : Fin 2) (sn : Nat) : Nat :=
  4 + 4 * (p.count (rankOf (fin2Of sn) pid) r * p.H)

/-- Remaining steps for Phase 4 pulls starting at `sn ∈ {0, 1, 2}` plus GR3..done. -/
def tailFromPull (p : Params) (r : Fin 4) (pid : Fin 2) (sn : Nat) : Nat :=
  (if sn = 0 then pullSplitCost p r pid 0 + pullSplitCost p r pid 1
   else if sn = 1 then pullSplitCost p r pid 1
   else 0) + tailFromGR3 pid

/-- Remaining steps from GR2 (`gridRel 1`) to completion. -/
def tailFromGR2 (p : Params) (r : Fin 4) (pid : Fin 2) : Nat :=
  4 + 2 + tailFromPull p r pid 0

/-- Remaining steps for one Hop-2 split `(r, lr, sn)` from `hop2LoadSplit lr sn`. -/
def hop2SplitCost (p : Params) (r : Fin 4) (lr sn : Nat) : Nat :=
  4 + 4 * (p.count (rankOf (fin2Of sn) (localRankOf r)) (rankOf (nodeOf r) (fin2Of lr)) * p.H)

/-- Remaining steps for Hop-2 for destination `lr` starting at `sn ∈ {0, 1, 2}` through `fwdRel lr`. -/
def hop2NodeCost (p : Params) (r : Fin 4) (lr sn : Nat) : Nat :=
  (if sn = 0 then hop2SplitCost p r lr 0 + hop2SplitCost p r lr 1
   else if sn = 1 then hop2SplitCost p r lr 1
   else 0) + 2

/-- Remaining steps from `hop2LoadSplit lr 0` (`lr ∈ {0, 1, 2}`) through GR2..done. -/
def tailFromHop2 (p : Params) (r : Fin 4) (lr : Nat) : Nat :=
  (if lr = 0 then hop2NodeCost p r 0 0 + hop2NodeCost p r 1 0
   else if lr = 1 then hop2NodeCost p r 1 0
   else 0) + tailFromGR2 p r 0

/-- Remaining steps for one Hop-1 split `(r, tn, lr)` from `hop1LoadSplit tn lr`. -/
def hop1SplitCost (p : Params) (r : Fin 4) (tn lr : Nat) : Nat :=
  10 + 4 * (p.count r (rankOf (fin2Of tn) (fin2Of lr)) * p.H)

/-- Remaining steps for Hop-1 for target node `tn` starting at `lr ∈ {0, 1, 2}` through `relayRel tn`. -/
def hop1NodeCost (p : Params) (r : Fin 4) (tn lr : Nat) : Nat :=
  (if lr = 0 then hop1SplitCost p r tn 0 + hop1SplitCost p r tn 1
   else if lr = 1 then hop1SplitCost p r tn 1
   else 0) + 2

/-- Remaining steps from `hop1LoadSplit tn 0` (`tn ∈ {0, 1, 2}`) through GR2..done. -/
def tailFromHop1 (p : Params) (r : Fin 4) (tn : Nat) : Nat :=
  (if tn = 0 then hop1NodeCost p r 0 0 + hop1NodeCost p r 1 0
   else if tn = 1 then hop1NodeCost p r 1 0
   else 0) + tailFromGR2 p r 1

/-- Remaining steps from `exLoadSplit 0` (`metaCta`) or `hop1LoadSplit 0 0` (`pushCta`). -/
def tailFromGR1End (p : Params) (r : Fin 4) (pid : Fin 2) : Nat :=
  if pid = 0 then 32 + 16 + 24 + 4 + tailFromHop2 p r 0
  else tailFromHop1 p r 0

/-- Exact remaining S4 steps starting from `.ready pc`. -/
def pcRem (hasInputOff : Bool) (p : Params) (r : Fin 4) (pid : Fin 2) : TSPC → Nat
  | .done => 1
  | .compWait s => 2 * (4 - s) + 1
  | .compRel d => 2 * (4 - d) + 8 + 1
  | .gridWait 2 => 2 + (if pid = 0 then 16 + 1 else 1)
  | .gridRel 2 => tailFromGR3 pid
  | .pullElemStore sn cnt _ i _ =>
      2 + 4 * (cnt * p.H - (i + 1)) + tailFromPull p r pid (sn + 1)
  | .pullElemLoad sn cnt _ i =>
      4 + 4 * (cnt * p.H - (i + 1)) + tailFromPull p r pid (sn + 1)
  | .pullLoadOutOff sn cnt =>
      2 + 4 * (cnt * p.H) + tailFromPull p r pid (sn + 1)
  | .pullLoadSplit sn => tailFromPull p r pid sn
  | .fwdWait => 2 + tailFromPull p r pid 0
  | .gridWait 1 => 2 + 2 + tailFromPull p r pid 0
  | .gridRel 1 => tailFromGR2 p r pid
  | .fwdRel lr => 2 + tailFromHop2 p r (lr + 1)
  | .hop2ElemStore lr sn cnt _ i _ =>
      2 + 4 * (cnt * p.H - (i + 1)) + hop2NodeCost p r lr (sn + 1) + tailFromHop2 p r (lr + 1)
  | .hop2ElemLoad lr sn cnt _ i =>
      4 + 4 * (cnt * p.H - (i + 1)) + hop2NodeCost p r lr (sn + 1) + tailFromHop2 p r (lr + 1)
  | .hop2LoadOff lr sn cnt =>
      2 + 4 * (cnt * p.H) + hop2NodeCost p r lr (sn + 1) + tailFromHop2 p r (lr + 1)
  | .hop2LoadSplit lr sn =>
      hop2NodeCost p r lr sn + tailFromHop2 p r (lr + 1)
  | .relayWait sn => 2 * (2 - sn) + tailFromHop2 p r 0
  | .outScanStoreOff s _ _ => 2 + 6 * (3 - s) + 4 + tailFromHop2 p r 0
  | .outScanStoreSplit s _ _ => 4 + 6 * (3 - s) + 4 + tailFromHop2 p r 0
  | .outScanLoad s _ => 6 + 6 * (3 - s) + 4 + tailFromHop2 p r 0
  | .metaWait s => 2 * (4 - s) + 24 + 4 + tailFromHop2 p r 0
  | .metaRel d => 2 * (4 - d) + 8 + 24 + 4 + tailFromHop2 p r 0
  | .exStoreOff d _ => 2 + 8 * (3 - d) + 16 + 24 + 4 + tailFromHop2 p r 0
  | .exStoreSplit d _ _ => 4 + 8 * (3 - d) + 16 + 24 + 4 + tailFromHop2 p r 0
  | .exLoadPerNodeOff d _ => 6 + 8 * (3 - d) + 16 + 24 + 4 + tailFromHop2 p r 0
  | .exLoadSplit d => 8 + 8 * (3 - d) + 16 + 24 + 4 + tailFromHop2 p r 0
  | .relayRel tn => 2 + tailFromHop1 p r (tn + 1)
  | .hop1ElemStore tn lr cnt _ _ i _ =>
      2 + 4 * (cnt * p.H - (i + 1)) + hop1NodeCost p r tn (lr + 1) + tailFromHop1 p r (tn + 1)
  | .hop1ElemLoad tn lr cnt _ _ i =>
      4 + 4 * (cnt * p.H - (i + 1)) + hop1NodeCost p r tn (lr + 1) + tailFromHop1 p r (tn + 1)
  | .hop1StoreRelayOff tn lr cnt _ _ =>
      2 + 4 * (cnt * p.H) + hop1NodeCost p r tn (lr + 1) + tailFromHop1 p r (tn + 1)
  | .hop1StoreRelaySplit tn lr cnt _ _ =>
      4 + 4 * (cnt * p.H) + hop1NodeCost p r tn (lr + 1) + tailFromHop1 p r (tn + 1)
  | .hop1LoadPerNodeOff tn lr cnt _ =>
      6 + 4 * (cnt * p.H) + hop1NodeCost p r tn (lr + 1) + tailFromHop1 p r (tn + 1)
  | .hop1LoadInOff tn lr cnt =>
      8 + 4 * (cnt * p.H) + hop1NodeCost p r tn (lr + 1) + tailFromHop1 p r (tn + 1)
  | .hop1LoadSplit tn lr =>
      hop1NodeCost p r tn lr + tailFromHop1 p r (tn + 1)
  | .gridWait 0 => 2 + tailFromGR1End p r pid
  | .gridRel 0 => 4 + tailFromGR1End p r pid
  | .p1ScanInStore k _ _ => 2 + 4 * (3 - k) + 4 + tailFromGR1End p r pid
  | .p1ScanInLoad k _ => 4 + 4 * (3 - k) + 4 + tailFromGR1End p r pid
  | .p1StorePerNode1 tn _ =>
      2 + 6 * (1 - tn) + (if hasInputOff then 0 else 16) + 4 + tailFromGR1End p r pid
  | .p1LoadPerNode tn =>
      4 + 6 * (1 - tn) + (if hasInputOff then 0 else 16) + 4 + tailFromGR1End p r pid
  | .p1StorePerNode0 tn =>
      6 + 6 * (1 - tn) + (if hasInputOff then 0 else 16) + 4 + tailFromGR1End p r pid
  | .gridRel (_ + 3) => 2
  | .gridWait (_ + 3) => 2

theorem pcRem_ge_two (hasInputOff : Bool) (p : Params) (r : Fin 4) (pid : Fin 2)
    {pc : TSPC} {init : DistState} (hv : ValidPC hasInputOff p init r pid pc) (hne : pc ≠ .done) :
    2 ≤ pcRem hasInputOff p r pid pc := by
  cases pc with
  | done => exact (hne rfl).elim
  | compWait s => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | compRel d => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | gridRel ph =>
    rcases ph with _ | _ | _ | ph <;> simp only [pcRem, tailFromGR3, tailFromGR2] <;> omega
  | gridWait ph =>
    rcases ph with _ | _ | _ | ph <;> simp only [pcRem] <;> omega
  | metaWait s => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | metaRel d => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | relayWait sn => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | pullLoadSplit sn =>
    simp only [ValidPC] at hv
    simp only [pcRem, tailFromPull, pullSplitCost, tailFromGR3]
    split_ifs <;> omega
  | hop2LoadSplit lr sn =>
    simp only [pcRem, hop2NodeCost, hop2SplitCost]; omega
  | hop1LoadSplit tn lr =>
    simp only [pcRem, hop1NodeCost, hop1SplitCost]; omega
  | _ => simp only [pcRem]; omega

def ghostBudget (hasInputOff : Bool) (p : Params) (r : Fin 4) (pid : Fin 2) :
    Option (TSPC × Bool) → Nat
  | none => 0
  | some (pc, Bool.false) => pcRem hasInputOff p r pid pc
  | some (pc, Bool.true) => pcRem hasInputOff p r pid pc - 1

def totalBudget (hasInputOff : Bool) (p : Params) (g : GhostMap) : Nat :=
  Finset.univ.sum fun r : Fin 4 =>
    ghostBudget hasInputOff p r 0 (g r 0) + ghostBudget hasInputOff p r 1 (g r 1)

/-- Closed-form exact step count of every complete run of `tsLaunch hasInputOff p w`. -/
def tsStepBound (hasInputOff : Bool) (p : Params) : Nat :=
  totalBudget hasInputOff p (fun _ pid => some (tsStartPC pid, Bool.false))

/-! ## 6. Access classification for `DRF` (`AccessTag`) -/

/-- Classification of every memory access recorded in `c.history` of `tsLaunch hasInputOff p w`.
Monotone under appending occurrences to `h` (`AccessTag.extend`). -/
inductive AccessTag (hasInputOff : Bool) (p : Params) (h : History) (i : Nat) (occ : Occurrence)
    (addr : Addr) (ak : AccessKind) (m : Mode) : Prop where
  | readOnly (ha : (∃ r d, addr = inSplitsCell r d) ∨
                   (∃ s idx, addr = inputCell s idx) ∨
                   (hasInputOff = Bool.true ∧ ∃ r d, addr = inOffCell r d))
      (hak : ak = .load) (hm : m = .plain)
  | syncSys (ha : (∃ d s, addr = tsMetaFlagCell d s ∨ addr = tsCompFlagCell d s) ∨
                  (∃ rl sn, addr = tsRelayFlagCell rl sn) ∨
                  (∃ d lr, addr = tsFwdFlagCell d lr))
      (hm : m = .atomic .sys (if ak.writes then .release else .acquire))
  | syncGrid (r : Fin 4) (phase : Nat) (pid : Fin 2)
      (ha : addr = tsGridFlagCell r phase pid)
      (hown : occ.owner.rankOf = r.val)
      (hm : m = .atomic .gpu (if ak.writes then .release else .acquire))
  | perNodeW (r d : Fin 4) (ha : addr = perNodeOffCell r d)
      (hprog : occ.program? = some (tsCta r 0)) (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta r 0) (gridRelEmit r 0 0)))
  | perNodeR (r d : Fin 4) (pid : Fin 2) (ha : addr = perNodeOffCell r d)
      (hprog : occ.program? = some (tsCta r pid)) (hak : ak = .load) (hm : m = .plain)
      (hord : (pid = 0 ∧ ∃ iR < i, h[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 0 0))) ∨
              (pid = 1 ∧ ∃ iR iW, iR < iW ∧ iW < i ∧
                h[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 0 0)) ∧
                h[iW]? = some (.issued (tsCta r 1) (gridWaitEmit r 0 1))))
  | inOffW (r d : Fin 4) (hio : hasInputOff = Bool.false) (ha : addr = inOffCell r d)
      (hprog : occ.program? = some (tsCta r 0)) (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta r 0) (gridRelEmit r 0 0)))
  | inOffR (r d : Fin 4) (hio : hasInputOff = Bool.false) (ha : addr = inOffCell r d)
      (hprog : occ.program? = some (tsCta r 1)) (hak : ak = .load) (hm : m = .plain)
      (iR iW : Nat) (hRW : iR < iW) (hWi : iW < i)
      (hR : h[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 0 0)))
      (hW : h[iW]? = some (.issued (tsCta r 1) (gridWaitEmit r 0 1)))
  | recvSplitW (d s : Fin 4) (ha : addr = exactRecvSplitsCell 0 d s)
      (hprog : occ.program? = some (tsCta s 0)) (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta s 0) (metaRelEmit s d)))
  | recvSplitR (d s : Fin 4) (ha : addr = exactRecvSplitsCell 0 d s)
      (hprog : occ.program? = some (tsCta d 0)) (hak : ak = .load) (hm : m = .plain)
      (iR iW : Nat) (hRW : iR < iW) (hWi : iW < i)
      (hR : h[iR]? = some (.issued (tsCta s 0) (metaRelEmit s d)))
      (hW : h[iW]? = some (.issued (tsCta d 0) (metaWaitEmit d s)))
  | recvOffW (d s : Fin 4) (ha : addr = exactRecvOffsetsCell 0 d s)
      (hprog : occ.program? = some (tsCta s 0)) (hak : ak = .store) (hm : m = .plain)
  | relayDescW (rl : Fin 4) (sn lr : Fin 2)
      (ha : addr = tsRelaySplitsCell rl sn lr ∨ addr = tsRelayOffsetsCell rl sn lr)
      (hprog : occ.program? = some (tsCta (rankOf sn (localRankOf rl)) 1))
      (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta (rankOf sn (localRankOf rl)) 1)
        (relayRelEmit (rankOf sn (localRankOf rl)) (nodeOf rl))))
  | relayDescR (rl : Fin 4) (sn lr : Fin 2)
      (ha : addr = tsRelaySplitsCell rl sn lr ∨ addr = tsRelayOffsetsCell rl sn lr)
      (hprog : occ.program? = some (tsCta rl 0)) (hak : ak = .load) (hm : m = .plain)
      (iR iW : Nat) (hRW : iR < iW) (hWi : iW < i)
      (hR : h[iR]? = some (.issued (tsCta (rankOf sn (localRankOf rl)) 1)
        (relayRelEmit (rankOf sn (localRankOf rl)) (nodeOf rl))))
      (hW : h[iW]? = some (.issued (tsCta rl 0) (relayWaitEmit rl sn)))
  | relayDataW (s d : Fin 4) (k : Nat) (hk : k < p.count s d * p.H)
      (ha : addr = p.relayDataCell 0 s d k)
      (hprog : occ.program? = some (tsCta s 1)) (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta s 1) (relayRelEmit s (nodeOf d))))
  | relayDataR (s d : Fin 4) (k : Nat) (hk : k < p.count s d * p.H)
      (ha : addr = p.relayDataCell 0 s d k)
      (hprog : occ.program? = some (tsCta (relayOf s (nodeOf d)) 0)) (hak : ak = .load) (hm : m = .plain)
      (iR iW : Nat) (hRW : iR < iW) (hWi : iW < i)
      (hR : h[iR]? = some (.issued (tsCta s 1) (relayRelEmit s (nodeOf d))))
      (hW : h[iW]? = some (.issued (tsCta (relayOf s (nodeOf d)) 0)
        (relayWaitEmit (relayOf s (nodeOf d)) (nodeOf s))))
  | outMetaW (d s : Fin 4) (ha : addr = outSplitsCell d s ∨ addr = outOffCell d s)
      (hprog : occ.program? = some (tsCta d 0)) (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta d 0) (gridRelEmit d 1 0)))
  | outMetaR (d s : Fin 4) (pid : Fin 2) (ha : addr = outSplitsCell d s ∨ addr = outOffCell d s)
      (hprog : occ.program? = some (tsCta d pid)) (hak : ak = .load) (hm : m = .plain)
      (hord : (pid = 0 ∧ ∃ iR < i, h[iR]? = some (.issued (tsCta d 0) (gridRelEmit d 1 0))) ∨
              (pid = 1 ∧ ∃ iR iW, iR < iW ∧ iW < i ∧
                h[iR]? = some (.issued (tsCta d 0) (gridRelEmit d 1 0)) ∧
                h[iW]? = some (.issued (tsCta d 1) (gridWaitEmit d 1 1))))
  | fwdDataW (s d : Fin 4) (k : Nat) (hk : k < p.count s d * p.H)
      (ha : addr = p.recvDataCell 0 s d k)
      (hprog : occ.program? = some (tsCta (relayOf s (nodeOf d)) 0)) (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (tsCta (relayOf s (nodeOf d)) 0)
        (fwdRelEmit (relayOf s (nodeOf d)) (localRankOf d))))
  | fwdDataR (s d : Fin 4) (k : Nat) (hk : k < p.count s d * p.H)
      (ha : addr = p.recvDataCell 0 s d k)
      (hprog : occ.program? = some (tsCta d (localRankOf s))) (hak : ak = .load) (hm : m = .plain)
      (iR iW : Nat) (hRW : iR < iW) (hWi : iW < i)
      (hR : h[iR]? = some (.issued (tsCta (relayOf s (nodeOf d)) 0)
        (fwdRelEmit (relayOf s (nodeOf d)) (localRankOf d))))
      (hW : h[iW]? = some (.issued (tsCta d (localRankOf s)) (fwdWaitEmit d (localRankOf s))))
  | outDataW (s d : Fin 4) (k : Nat) (hk : k < p.count s d * p.H)
      (ha : addr = p.outputDataCell s d k)
      (hprog : occ.program? = some (tsCta d (localRankOf s))) (hak : ak = .store) (hm : m = .plain)

private theorem getElem?_append_lt {α : Type _} {xs ys : List α} {i : Nat} (hi : i < xs.length) :
    (xs ++ ys)[i]? = xs[i]? :=
  List.getElem?_append_left hi

/-- `AccessTag` is preserved verbatim when appending any occurrence to the history. -/
theorem AccessTag.extend {hasInputOff : Bool} {p : Params} {h : History} {i : Nat}
    {occ extra : Occurrence} {addr : Addr} {ak : AccessKind} {m : Mode}
    (hi : i < h.length) (ht : AccessTag hasInputOff p h i occ addr ak m) :
    AccessTag hasInputOff p (h ++ [extra]) i occ addr ak m := by
  cases ht with
  | readOnly ha hak hm => exact .readOnly ha hak hm
  | syncSys ha hm => exact .syncSys ha hm
  | syncGrid r ph pid ha hown hm => exact .syncGrid r ph pid ha hown hm
  | perNodeW r d ha hprog hak hm hno =>
    exact .perNodeW r d ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | perNodeR r d pid ha hprog hak hm hord =>
    refine .perNodeR r d pid ha hprog hak hm ?_
    rcases hord with ⟨rfl, iR, hRi, hR⟩ | ⟨rfl, iR, iW, hRW, hWi, hR, hW⟩
    · exact Or.inl ⟨rfl, iR, hRi, by rw [getElem?_append_lt (by omega)]; exact hR⟩
    · exact Or.inr ⟨rfl, iR, iW, hRW, hWi, by rw [getElem?_append_lt (by omega)]; exact hR,
        by rw [getElem?_append_lt (by omega)]; exact hW⟩
  | inOffW r d hio ha hprog hak hm hno =>
    exact .inOffW r d hio ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | inOffR r d hio ha hprog hak hm iR iW hRW hWi hR hW =>
    exact .inOffR r d hio ha hprog hak hm iR iW hRW hWi
      (by rw [getElem?_append_lt (by omega)]; exact hR)
      (by rw [getElem?_append_lt (by omega)]; exact hW)
  | recvSplitW d s ha hprog hak hm hno =>
    exact .recvSplitW d s ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | recvSplitR d s ha hprog hak hm iR iW hRW hWi hR hW =>
    exact .recvSplitR d s ha hprog hak hm iR iW hRW hWi
      (by rw [getElem?_append_lt (by omega)]; exact hR)
      (by rw [getElem?_append_lt (by omega)]; exact hW)
  | recvOffW d s ha hprog hak hm => exact .recvOffW d s ha hprog hak hm
  | relayDescW rl sn lr ha hprog hak hm hno =>
    exact .relayDescW rl sn lr ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | relayDescR rl sn lr ha hprog hak hm iR iW hRW hWi hR hW =>
    exact .relayDescR rl sn lr ha hprog hak hm iR iW hRW hWi
      (by rw [getElem?_append_lt (by omega)]; exact hR)
      (by rw [getElem?_append_lt (by omega)]; exact hW)
  | relayDataW s d k hk ha hprog hak hm hno =>
    exact .relayDataW s d k hk ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | relayDataR s d k hk ha hprog hak hm iR iW hRW hWi hR hW =>
    exact .relayDataR s d k hk ha hprog hak hm iR iW hRW hWi
      (by rw [getElem?_append_lt (by omega)]; exact hR)
      (by rw [getElem?_append_lt (by omega)]; exact hW)
  | outMetaW d s ha hprog hak hm hno =>
    exact .outMetaW d s ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | outMetaR d s pid ha hprog hak hm hord =>
    refine .outMetaR d s pid ha hprog hak hm ?_
    rcases hord with ⟨rfl, iR, hRi, hR⟩ | ⟨rfl, iR, iW, hRW, hWi, hR, hW⟩
    · exact Or.inl ⟨rfl, iR, hRi, by rw [getElem?_append_lt (by omega)]; exact hR⟩
    · exact Or.inr ⟨rfl, iR, iW, hRW, hWi, by rw [getElem?_append_lt (by omega)]; exact hR,
        by rw [getElem?_append_lt (by omega)]; exact hW⟩
  | fwdDataW s d k hk ha hprog hak hm hno =>
    exact .fwdDataW s d k hk ha hprog hak hm fun j hj => by rw [getElem?_append_lt (by omega)]; exact hno j hj
  | fwdDataR s d k hk ha hprog hak hm iR iW hRW hWi hR hW =>
    exact .fwdDataR s d k hk ha hprog hak hm iR iW hRW hWi
      (by rw [getElem?_append_lt (by omega)]; exact hR)
      (by rw [getElem?_append_lt (by omega)]; exact hW)
  | outDataW s d k hk ha hprog hak hm => exact .outDataW s d k hk ha hprog hak hm

/-- Flag regions whose cells are written at most once (0 → 1) by a single designated release emission. -/
def isFlagRegion (r : RegionName) : Bool :=
  r == "ts_meta_flags" || r == "ts_relay_flags" || r == "ts_fwd_flags" ||
  r == "ts_grid_flags" || r == "ts_comp_flags"

/-! ## 7. Main Reachable-State Invariant (`InvAt`, `RunInv`) -/

structure InvAt (hasInputOff : Bool) (p : Params) (w : CellWrites) (init : DistState)
    (g : GhostMap) (c : Config TSPC) : Prop where
  noPending : c.pending = []
  pcs : ∀ a, c.pc a = match tsCtaOf a with
    | some (r, pid) => ghostCursor hasInputOff p r pid (g r pid)
    | none => none
  valid : ∀ r pid, ValidGhost hasInputOff p init r pid (g r pid)
  -- Memory invariants
  memInSplits : ∀ r d : Fin 4, c.mem.cell (inSplitsCell r d) = .of .nat (p.count r d)
  memInput : ∀ (s : Fin 4) (idx : Nat), c.mem.cell (inputCell s idx) = init.cell (inputCell s idx)
  memPerNode : ∀ r d : Fin 4, perNodeDone d (g r 0) = Bool.true →
      c.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d)
  memInOff : ∀ r d : Fin 4, (hasInputOff = Bool.true ∨ inOffDone d (g r 0) = Bool.true) →
      c.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)
  memRecvSplits : ∀ d s : Fin 4, exSplitDone d (g s 0) = Bool.true →
      c.mem.cell (exactRecvSplitsCell 0 d s) = .of .nat (p.count s d)
  memRecvOff : ∀ d s : Fin 4, exOffDone d (g s 0) = Bool.true →
      c.mem.cell (exactRecvOffsetsCell 0 d s) = .of .nat (p.perNodeOffset s d)
  memOutSplits : ∀ d s : Fin 4, outSplitDone s (g d 0) = Bool.true →
      c.mem.cell (outSplitsCell d s) = .of .nat (p.count s d)
  memOutOff : ∀ d s : Fin 4, outOffDone s (g d 0) = Bool.true →
      c.mem.cell (outOffCell d s) = .of .nat (p.recvOffset d s)
  memRelaySplits : ∀ (rl : Fin 4) (sn lr : Fin 2),
      hop1DescSplitDone (nodeOf rl) lr (g (rankOf sn (localRankOf rl)) 1) = Bool.true →
      c.mem.cell (tsRelaySplitsCell rl sn lr) =
        .of .nat (p.count (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) lr))
  memRelayOff : ∀ (rl : Fin 4) (sn lr : Fin 2),
      hop1DescOffDone (nodeOf rl) lr (g (rankOf sn (localRankOf rl)) 1) = Bool.true →
      c.mem.cell (tsRelayOffsetsCell rl sn lr) =
        .of .nat (p.perNodeOffset (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) lr))
  memRelayData : ∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      hop1ElemDone (nodeOf d) (localRankOf d) k (g s 1) = Bool.true →
      c.mem.cell (p.relayDataCell 0 s d k) = init.cell (p.sendDataCell s d k)
  memFwdData : ∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      hop2ElemDone (localRankOf d) (nodeOf s) k (g (relayOf s (nodeOf d)) 0) = Bool.true →
      c.mem.cell (p.recvDataCell 0 s d k) = init.cell (p.sendDataCell s d k)
  memOutData : ∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      pullElemDone (nodeOf s) k (g d (localRankOf s)) = Bool.true →
      c.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k)
  -- Synchronization flag values
  memMetaFlag : ∀ d s : Fin 4,
      c.mem.cell (tsMetaFlagCell d s) = .of .nat (if metaRelDone d (g s 0) then 1 else 0)
  memRelayFlag : ∀ (rl : Fin 4) (sn : Fin 2),
      c.mem.cell (tsRelayFlagCell rl sn) =
        .of .nat (if relayRelDone (nodeOf rl) (g (rankOf sn (localRankOf rl)) 1) then 1 else 0)
  memFwdFlag : ∀ (d : Fin 4) (lr : Fin 2),
      c.mem.cell (tsFwdFlagCell d lr) =
        .of .nat (if fwdRelDone (localRankOf d) (g (rankOf (nodeOf d) lr) 0) then 1 else 0)
  memGridFlag : ∀ (r : Fin 4) (phase : Nat), phase < 3 → ∀ pid : Fin 2,
      c.mem.cell (tsGridFlagCell r phase pid) =
        .of .nat (if gridRelDone phase (g r pid) then 1 else 0)
  memCompFlag : ∀ d s : Fin 4,
      c.mem.cell (tsCompFlagCell d s) = .of .nat (if compRelDone d (g s 0) then 1 else 0)
  memFrame : ∀ q : Addr, ¬ TSTouched hasInputOff p q → c.mem.cell q = init.cell q
  -- History milestone witnesses for HB chains
  gridRelHist : ∀ (r : Fin 4) (phase : Nat) (pid : Fin 2), phase < 3 →
      (gridRelDone phase (g r pid) = Bool.true ↔
        ∃ i < c.history.length, c.history[i]? = some (.issued (tsCta r pid) (gridRelEmit r phase pid)))
  gridWaitHist : ∀ (r : Fin 4) (phase : Nat) (pid : Fin 2), phase < 3 →
      gridWaitDone phase (g r pid) = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < c.history.length ∧
        c.history[iR]? = some (.issued (tsCta r (peerPid pid)) (gridRelEmit r phase (peerPid pid))) ∧
        c.history[iW]? = some (.issued (tsCta r pid) (gridWaitEmit r phase pid))
  metaRelHist : ∀ s d : Fin 4,
      (metaRelDone d (g s 0) = Bool.true ↔
        ∃ i < c.history.length, c.history[i]? = some (.issued (tsCta s 0) (metaRelEmit s d)))
  metaWaitHist : ∀ d s : Fin 4,
      metaWaitDone s (g d 0) = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < c.history.length ∧
        c.history[iR]? = some (.issued (tsCta s 0) (metaRelEmit s d)) ∧
        c.history[iW]? = some (.issued (tsCta d 0) (metaWaitEmit d s))
  relayRelHist : ∀ (s : Fin 4) (tn : Fin 2),
      (relayRelDone tn (g s 1) = Bool.true ↔
        ∃ i < c.history.length, c.history[i]? = some (.issued (tsCta s 1) (relayRelEmit s tn)))
  relayWaitHist : ∀ (rl : Fin 4) (sn : Fin 2),
      relayWaitDone sn (g rl 0) = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < c.history.length ∧
        c.history[iR]? = some (.issued (tsCta (rankOf sn (localRankOf rl)) 1)
          (relayRelEmit (rankOf sn (localRankOf rl)) (nodeOf rl))) ∧
        c.history[iW]? = some (.issued (tsCta rl 0) (relayWaitEmit rl sn))
  fwdRelHist : ∀ (rl : Fin 4) (lr : Fin 2),
      (fwdRelDone lr (g rl 0) = Bool.true ↔
        ∃ i < c.history.length, c.history[i]? = some (.issued (tsCta rl 0) (fwdRelEmit rl lr)))
  fwdWaitHist : ∀ (d : Fin 4) (pid : Fin 2),
      fwdWaitDone (g d pid) = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < c.history.length ∧
        c.history[iR]? = some (.issued (tsCta (rankOf (nodeOf d) pid) 0)
          (fwdRelEmit (rankOf (nodeOf d) pid) (localRankOf d))) ∧
        c.history[iW]? = some (.issued (tsCta d pid) (fwdWaitEmit d pid))
  -- Unique flag writes (0 → 1) for instant ReadsFrom
  flagWriteUnique : ∀ (i j : Nat) (occ₁ occ₂ : Occurrence) (addr : Addr)
      (ak₁ : AccessKind) (m₁ : Mode) (ak₂ : AccessKind) (m₂ : Mode),
      c.history[i]? = some occ₁ → c.history[j]? = some occ₂ →
      occ₁.access addr ak₁ m₁ → occ₂.access addr ak₂ m₂ →
      ak₁.writes = Bool.true → ak₂.writes = Bool.true →
      isFlagRegion addr.region = Bool.true → i = j
  -- Flag writes only appear when their corresponding relDone is true
  flagWriteImpliesRel : ∀ (i : Nat) (occ : Occurrence) (addr : Addr)
      (ak : AccessKind) (m : Mode),
      c.history[i]? = some occ → occ.access addr ak m → ak.writes = Bool.true →
      (∀ d s, addr = tsMetaFlagCell d s → metaRelDone d (g s 0) = Bool.true) ∧
      (∀ rl sn, addr = tsRelayFlagCell rl sn → relayRelDone (nodeOf rl) (g (rankOf sn (localRankOf rl)) 1) = Bool.true) ∧
      (∀ d lr, addr = tsFwdFlagCell d lr → fwdRelDone (localRankOf d) (g (rankOf (nodeOf d) lr) 0) = Bool.true) ∧
      (∀ r phase pid, phase < 3 → addr = tsGridFlagCell r phase pid → gridRelDone phase (g r pid) = Bool.true) ∧
      (∀ d s, addr = tsCompFlagCell d s → compRelDone d (g s 0) = Bool.true)
  -- Access classification & exact step accounting
  tags : ∀ (i : Nat) (occ : Occurrence) (addr : Addr) (ak : AccessKind) (m : Mode),
      c.history[i]? = some occ → occ.access addr ak m →
      AccessTag hasInputOff p c.history i occ addr ak m
  budgetEq : c.history.length + totalBudget hasInputOff p g = tsStepBound hasInputOff p

def RunInv (hasInputOff : Bool) (p : Params) (w : CellWrites) (init : DistState)
    (c : Config TSPC) : Prop :=
  ∃ g, InvAt hasInputOff p w init g c

/-- Initial configuration satisfies `InvAt`. -/
theorem InvAt.initial (hasInputOff : Bool) (p : Params) (w : CellWrites) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    InvAt hasInputOff p w init (fun _ pid => some (tsStartPC pid, Bool.false))
      ((tsLaunch hasInputOff p w).initial init) := by
  obtain ⟨hval, hio, hmeta, hrel, hfwd, hgrid⟩ := hpre
  refine
    { noPending := rfl
      pcs := fun a => by
        simp only [Launch.initial, tsLaunchCfg]
        cases tsCtaOf a with
        | none => rfl
        | some rp => rfl
      valid := fun r pid => by
        fin_cases pid <;> simp [ValidGhost, ValidPC, tsStartPC]
      memInSplits := hval
      memInput := fun _ _ => rfl
      memPerNode := fun r d h => by simp [perNodeDone, tsStartPC] at h
      memInOff := fun r d h => by
        rcases h with h1 | h2
        · exact hio h1 r d
        · simp [inOffDone, ghostRank, pcRank, tsStartPC] at h2
      memRecvSplits := fun d s h => by simp [exSplitDone, ghostRank, pcRank, tsStartPC] at h
      memRecvOff := fun d s h => by simp [exOffDone, ghostRank, pcRank, tsStartPC] at h
      memOutSplits := fun d s h => by simp [outSplitDone, ghostRank, pcRank, tsStartPC] at h
      memOutOff := fun d s h => by simp [outOffDone, ghostRank, pcRank, tsStartPC] at h
      memRelaySplits := fun rl sn lr h => by simp [hop1DescSplitDone, ghostRank, pcRank, tsStartPC] at h
      memRelayOff := fun rl sn lr h => by simp [hop1DescOffDone, ghostRank, pcRank, tsStartPC] at h
      memRelayData := fun s d k _ h => by simp [hop1ElemDone, ghostRank, pcRank, tsStartPC] at h
      memFwdData := fun s d k _ h => by simp [hop2ElemDone, ghostRank, pcRank, tsStartPC] at h
      memOutData := fun s d k _ h => by
        fin_cases s <;> simp [pullElemDone, ghostRank, pcRank, tsStartPC, localRankOf] at h
      memMetaFlag := fun d s => by simp [Launch.initial, metaRelDone, ghostRank, pcRank, tsStartPC, (hmeta d s).1]
      memRelayFlag := fun rl sn => by simp [Launch.initial, relayRelDone, ghostRank, pcRank, tsStartPC, hrel rl sn]
      memFwdFlag := fun d lr => by simp [Launch.initial, fwdRelDone, ghostRank, pcRank, tsStartPC, hfwd d lr]
      memGridFlag := fun r phase hph pid => by
        rcases phase with _ | _ | _ | phase <;> try omega
        all_goals (fin_cases pid <;> simp [Launch.initial, gridRelDone, ghostRank, pcRank, tsStartPC, hgrid r _ hph])
      memCompFlag := fun d s => by simp [Launch.initial, compRelDone, ghostRank, pcRank, tsStartPC, (hmeta d s).2]
      memFrame := fun _ _ => rfl
      gridRelHist := fun r phase pid hph => by
        constructor
        · intro h
          rcases phase with _ | _ | _ | phase <;> try omega
          all_goals (fin_cases pid <;> simp [gridRelDone, ghostRank, pcRank, tsStartPC] at h)
        · rintro ⟨i, hi, _⟩; simp [Launch.initial] at hi
      gridWaitHist := fun r phase pid hph h => by
        rcases phase with _ | _ | _ | phase <;> try omega
        all_goals (fin_cases pid <;> simp [gridWaitDone, ghostRank, pcRank, tsStartPC] at h)
      metaRelHist := fun s d => by
        constructor
        · intro h; simp [metaRelDone, ghostRank, pcRank, tsStartPC] at h
        · rintro ⟨i, hi, _⟩; simp [Launch.initial] at hi
      metaWaitHist := fun d s h => by simp [metaWaitDone, ghostRank, pcRank, tsStartPC] at h
      relayRelHist := fun s tn => by
        constructor
        · intro h; simp [relayRelDone, ghostRank, pcRank, tsStartPC] at h
        · rintro ⟨i, hi, _⟩; simp [Launch.initial] at hi
      relayWaitHist := fun rl sn h => by simp [relayWaitDone, ghostRank, pcRank, tsStartPC] at h
      fwdRelHist := fun rl lr => by
        constructor
        · intro h; simp [fwdRelDone, ghostRank, pcRank, tsStartPC] at h
        · rintro ⟨i, hi, _⟩; simp [Launch.initial] at hi
      fwdWaitHist := fun d pid h => by
        fin_cases pid <;> simp [fwdWaitDone, ghostRank, pcRank, tsStartPC] at h
      flagWriteUnique := fun i _ _ _ _ _ _ _ _ hi => by simp [Launch.initial] at hi
      flagWriteImpliesRel := fun i _ _ _ _ hi => by simp [Launch.initial] at hi
      tags := fun i _ _ _ _ hi => by simp [Launch.initial] at hi
      budgetEq := by simp [Launch.initial, tsStepBound] }

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
