import bench.dist.tutorials.T07.Kernels
import bench.dist.tutorials.T07.Proofs.Routing
import bench.dist.tutorials.T07.Proofs.Concurrent
import VeriTile.Dist.HB
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Four-path writer classification, relay routing, quoted `await_forward` lowering,
and five-hop relay happens-before ordering for T07's 2D AllGather.

Every `(dst, src)` slice pair in an `n × l` topology falls into exactly one of four
paths: local bootstrap (`src = dst`), intra-node direct copy (`src/l = dst/l ∧ src ≠ dst`),
inter-node direct K18 put (`src/l ≠ dst/l ∧ src%l = dst%l`), or two-hop relay through
`relay = (dst/l) * l + src%l` (`src/l ≠ dst/l ∧ src%l ≠ dst%l`). All synchronization edges
use standard NVSHMEM release/acquire `SyncEdge.hb_of_readsFrom`, PO, and transfer
delivery (zero `CountingEdge`s). -/

namespace VeriTile.Bench.T07.RelayOrder
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07

open private visitWork visitNodes visitNode visitSite lowerSite lowerShmem
  shmemEventWork Prefix.run scalarAddress operandAddress operandValue bytesAt
  nvSignalOperand operandNat readOperand CallSite.checkedReading CallSite.operandType pointerAddr
  SignalStorage.agrees
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private remoteWord from VeriTile.Dist.Frontend.TritonDist.Shmem

noncomputable section
set_option maxHeartbeats 800000

private theorem nvOperand_toNat {val : Nat} (hval : val < 2^64) :
    (do return (← Frontend.SignalRegion.nvOperand (val : Int)).toNat) = some val := by
  unfold Frontend.SignalRegion.nvOperand
  have h1 : (-(2^63 : Int) ≤ (val : Int) && (val : Int) < 2^64) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
  rw [h1]
  simp only [guard, ite_true, bind, Option.bind_some, pure, BitVec.ofInt_natCast, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hval]

private theorem nvSignalOperand_int (s : BlockState) (site : CallSite) (syn : Lean.Syntax)
    (name : RegName) {val : Nat} (hval : val < 2^64)
    (htype : CallSite.operandType site syn = some ⟨name, .int, []⟩)
    (hreg : s.regs .int [] name = some (Tile.scalar (val : Int))) :
    nvSignalOperand s site syn = some val := by
  have hro : readOperand s ⟨name, .int, []⟩ 0 = some ⟨.int, (val : Int)⟩ := by
    unfold readOperand; rw [hreg]; rfl
  have hgen (f : Int → Option Nat) :
      (do
        guard ([] : TileShape).isEmpty
        let v ← readOperand s ⟨name, .int, []⟩ 0
        let i : Int ← match v with
          | ⟨.int, i⟩ => some i
          | ⟨.nat, n⟩ => some (Int.ofNat n)
          | _ => none
        f i) = f (val : Int) := by
    rw [hro]; rfl
  unfold nvSignalOperand
  rw [htype]
  exact (hgen (fun i => do return (← Frontend.SignalRegion.nvOperand i).toNat)).trans
    (nvOperand_toNat hval)

private theorem viewName_address_plain (a : Agent) (word : RegionName) (off : Nat)
    (hword : word.name.toList.head? ≠ some '@') :
    ViewName.address a word off = ⟨.global a.rankOf, word, off⟩ := by
  have h1 : ViewName.ofSpace a (.global a.rankOf) word = word := ViewName.plain_home a word hword
  have h2 := ViewName.address_name a ⟨.global a.rankOf, word, off⟩ (ViewName.visible_global a a.rankOf word off)
  change ViewName.address a (ViewName.ofSpace a (.global a.rankOf) word) off = ⟨.global a.rankOf, word, off⟩ at h2
  rwa [h1] at h2

/-! ### Four-path classification and unique host relay indices -/

/-- Disjoint classification of how source slice `src` reaches destination rank `dst`. -/
inductive WriterPath (w : Nat) where
  | localBootstrap
  | directIntra
  | directK18
  | relayed (relay : Fin w)
  deriving DecidableEq

/-- The unique relay rank on `dst`'s node sharing `src`'s local rank. -/
def relayRank (n l : Nat) (hl : 0 < l) (dst src : Fin (n * l)) : Fin (n * l) :=
  ⟨(dst.val / l) * l + src.val % l, by
    have hd : dst.val / l < n := (Nat.div_lt_iff_lt_mul hl).mpr dst.isLt
    have hs : src.val % l < l := Nat.mod_lt _ hl
    have h1 : (dst.val / l + 1) * l ≤ n * l := Nat.mul_le_mul_right l hd
    rw [Nat.add_mul, one_mul] at h1
    omega⟩

/-- Classify every `(dst, src)` pair into its unique delivery path. -/
def writerPath (n l : Nat) (hl : 0 < l) (dst src : Fin (n * l)) : WriterPath (n * l) :=
  if src = dst then .localBootstrap
  else if src.val / l = dst.val / l then .directIntra
  else if src.val % l = dst.val % l then .directK18
  else .relayed (relayRank n l hl dst src)

private theorem sub_rotate_unique {m a b : Nat} (ha : a < m) (hb : b < m) (hne : b ≠ a) :
    ∃! i : Fin (m - 1), (a + m - (i.val + 1)) % m = b := by
  let idx : Nat := if b < a then a - b - 1 else a + m - b - 1
  have hidx : idx < m - 1 := by
    dsimp only [idx]; split <;> omega
  refine ⟨⟨idx, hidx⟩, ?_, ?_⟩
  · dsimp only [idx]
    split
    · have : a + m - (a - b - 1 + 1) = m + b := by omega
      rw [this, Nat.add_mod_left, Nat.mod_eq_of_lt hb]
    · have : a + m - (a + m - b - 1 + 1) = b := by omega
      rw [this, Nat.mod_eq_of_lt hb]
  · intro j hj
    apply Fin.ext
    dsimp only [idx]
    have hjlt := j.isLt
    by_cases hlt : j.val + 1 ≤ a
    · have h1 : a + m - (j.val + 1) = m + (a - (j.val + 1)) := by omega
      rw [h1, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)] at hj
      split <;> omega
    · have h1 : a + m - (j.val + 1) < m := by omega
      rw [Nat.mod_eq_of_lt h1] at hj
      split <;> omega

/-- Intra-node copy engine loop 1 destination rank (`cp_engine_producer_all_gather_put` lines 333-351). -/
def intraDst (l src step : Nat) : Nat :=
  (src / l) * l + (src % l + l - step) % l

/-- Intra-node relay outer loop source rank (`cp_engine_producer_all_gather_put` lines 353-355). -/
def relayRecvRank (n l relay step : Nat) : Nat :=
  relay % l + ((relay / l + n - step) % n) * l

/-- Every `(dst, src)` pair is covered by a unique path, with exact matching host loop indices
for `cp_engine_producer_all_gather_put` and exact matching K18 CTA index via `Routing.unique_direct`. -/
theorem writerPath_spec {n l : Nat} (hl : 0 < l) (dst src : Fin (n * l)) (count : Nat) :
    match writerPath n l hl dst src with
    | .localBootstrap => src = dst
    | .directIntra =>
        src.val / l = dst.val / l ∧ src ≠ dst ∧
        ∃! i : Fin (l - 1), intraDst l src.val (i.val + 1) = dst.val
    | .directK18 =>
        src.val / l ≠ dst.val / l ∧ src.val % l = dst.val % l ∧
        ∃! i : Fin (n - 1),
          Routing.sourcePeer Publication.wrBody (Publication.registers (n * l) l count src i) = some (dst.val : Int)
    | .relayed relay =>
        src.val / l ≠ dst.val / l ∧ src.val % l ≠ dst.val % l ∧
        relay = relayRank n l hl dst src ∧
        relay.val / l = dst.val / l ∧ relay.val % l = src.val % l ∧
        relay ≠ src ∧ relay ≠ dst ∧
        (∃! i : Fin (n - 1),
          Routing.sourcePeer Publication.wrBody (Publication.registers (n * l) l count src i) = some (relay.val : Int)) ∧
        (∃! i : Fin (n - 1), relayRecvRank n l relay.val (i.val + 1) = src.val) ∧
        (∃! j : Fin (l - 1), intraDst l relay.val (j.val + 1) = dst.val) := by
  unfold writerPath
  by_cases heq : src = dst
  · rw [if_pos heq]; exact heq
  · rw [if_neg heq]
    by_cases hnode : src.val / l = dst.val / l
    · rw [if_pos hnode]
      have hmodNe : dst.val % l ≠ src.val % l := by
        intro hmod
        apply heq; apply Fin.ext
        have h1 := Nat.div_add_mod src.val l
        have h2 := Nat.div_add_mod dst.val l
        rw [hnode, ← hmod] at h1
        omega
      refine ⟨hnode, heq, ?_⟩
      obtain ⟨i, hi, huniq⟩ := sub_rotate_unique (Nat.mod_lt src.val hl) (Nat.mod_lt dst.val hl) hmodNe
      refine ⟨i, ?_, ?_⟩
      · dsimp only; unfold intraDst
        rw [hnode, hi, Nat.mul_comm, Nat.div_add_mod]
      · intro j hj
        apply huniq
        unfold intraDst at hj
        have hmod := congrArg (· % l) hj
        simpa [Nat.mul_add_mod, Nat.add_mul_mod_self_right, Nat.mod_mod] using hmod
    · rw [if_neg hnode]
      by_cases hloc : src.val % l = dst.val % l
      · rw [if_pos hloc]
        exact ⟨hnode, hloc, Routing.unique_direct hl src dst hloc.symm (Ne.symm hnode) count⟩
      · rw [if_neg hloc]
        let r := relayRank n l hl dst src
        have hr_div : r.val / l = dst.val / l := by
          change ((dst.val / l) * l + src.val % l) / l = dst.val / l
          rw [Nat.add_comm, Nat.add_mul_div_right _ _ hl, Nat.div_eq_of_lt (Nat.mod_lt _ hl), Nat.zero_add]
        have hr_mod : r.val % l = src.val % l := by
          change ((dst.val / l) * l + src.val % l) % l = src.val % l
          rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (Nat.mod_lt _ hl)]
        have hr_ne_src : r ≠ src := by
          intro h; apply hnode; rw [← hr_div, h]
        have hr_ne_dst : r ≠ dst := by
          intro h; apply hloc; rw [← hr_mod, h]
        have hhop1 := Routing.unique_direct hl src r hr_mod (by rw [hr_div]; exact Ne.symm hnode) count
        have hr_node_lt : r.val / l < n := (Nat.div_lt_iff_lt_mul hl).mpr r.isLt
        have hs_node_lt : src.val / l < n := (Nat.div_lt_iff_lt_mul hl).mpr src.isLt
        have hhop2_outer : ∃! i : Fin (n - 1), relayRecvRank n l r.val (i.val + 1) = src.val := by
          obtain ⟨i, hi, huniq⟩ := sub_rotate_unique hr_node_lt hs_node_lt (by rw [hr_div]; exact hnode)
          refine ⟨i, ?_, ?_⟩
          · dsimp only; unfold relayRecvRank
            rw [hr_mod, hi, Nat.mul_comm (src.val / l) l, Nat.add_comm, Nat.div_add_mod]
          · intro j hj
            apply huniq
            unfold relayRecvRank at hj
            have hdiv := congrArg (· / l) hj
            simpa [Nat.add_mul_div_right _ _ hl, Nat.div_eq_of_lt (Nat.mod_lt _ hl)] using hdiv
        have hhop2_inner : ∃! j : Fin (l - 1), intraDst l r.val (j.val + 1) = dst.val := by
          obtain ⟨j, hj, huniq⟩ := sub_rotate_unique (Nat.mod_lt r.val hl) (Nat.mod_lt dst.val hl)
            (by rw [hr_mod]; exact Ne.symm hloc)
          refine ⟨j, ?_, ?_⟩
          · dsimp only; unfold intraDst
            rw [hr_div, hj, Nat.mul_comm, Nat.div_add_mod]
          · intro k hk
            apply huniq
            unfold intraDst at hk
            have hmod := congrArg (· % l) hk
            simpa [Nat.add_mul_mod_self_right, Nat.mod_mod] using hmod
        exact ⟨hnode, hloc, rfl, hr_div, hr_mod, hr_ne_src, hr_ne_dst, hhop1, hhop2_outer, hhop2_inner⟩

/-! ### Quoted `await_forward` lowering via `Cursor.prepare` -/

private abbrev afArg0 : RegName := "__triton_dist_site0_arg0"
private abbrev afArg1 : RegName := "__triton_dist_site0_arg1"

/-- Launch arguments for the quoted `await_forward` helper kernel on `word`. -/
def awaitForwardArgs (w : Nat) (word : RegionName) (a : Agent) : LaunchArgs where
  agent := a
  numRanks := w
  symmetric := fun _ => Bool.true
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  byteRange := fun _ p off bytes =>
    if off.isNone && bytes == 8 && p.region == word && p.offset == 0 then some [p] else none
  signalRegion := fun p =>
    if p.region == word && p.offset == 0 then some (.nvshmem Bool.true) else none

/-- The event group emitted by quoted `await_forward word` on rank `r` waiting for `val`. -/
def awaitForwardGroup (word : RegionName) (r val : Nat) : SiteGroup where
  head := .mk (.wait (.word ⟨.global r, word, 0⟩) .eq val (.shmem .acquire)) none
  tail := []
  readLane := none

private def afSite (word : RegionName) : CallSite :=
  match (await_forward word).nodes with
  | [_, .site s] => s
  | _ => ⟨0, .shmem .fence, [], none, none, [], none, Bool.false, []⟩

private def afPre (word : RegionName) : List Stmt :=
  match (await_forward word).nodes with
  | [.code ss, _] => ss
  | _ => []

/-- Executing the quoted `await_forward` kernel through `Cursor.prepare` emits the exact
NVSHMEM `.shmem .acquire` wait on `⟨.global r, word, 0⟩` with empty memory footprint,
and completes cleanly after firing. -/
theorem await_forward_prepare {w r val : Nat} (hr : r < w) (hval : val < 2^64)
    (word : RegionName) (hword : word.name.toList.head? ≠ some '@')
    {a : Agent} (hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = r)
    (s : BlockState) (hv : s.regs .int [] "value" = some (Tile.scalar (val : Int))) :
    ∃ cut, (await_forward word).start.prepare (awaitForwardArgs w word a) s = some cut ∧
      cut.evaluated.state.mem = s.mem ∧
      Concurrent.Footprint.Empty cut.evaluated.code ∧
      cut.next = some (awaitForwardGroup word r val, { (await_forward word).start with work := [.code []], returned := none }) ∧
      ∀ s', ({ (await_forward word).start with work := [.code []], returned := none } : Cursor).prepare
        (awaitForwardArgs w word a) s' = some ⟨⟨s', []⟩, none⟩ := by
  have hnodes : (await_forward word).nodes = [.code (afPre word), .site (afSite word)] := rfl
  have hpre_eq : afPre word =
      [.assign .ptr [] afArg0 (.ptrAdd .nil (.ptrBase word) (.constNat 0)),
       .assign .int [] afArg1 (.ref .int [] "value")] := rfl
  let s1 := s.setReg afArg0 .ptr [] (Tile.scalar (word, 0))
  let s2 := s1.setReg afArg1 .int [] (Tile.scalar (val : Int))
  have h1 : stepStmt (.assign .ptr [] afArg0 (.ptrAdd .nil (.ptrBase word) (.constNat 0))) s = some s1 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ptrAdd, evalOp, evalOp]
    simp [-Tile.scalar_eta, Tile.ptrAdd, Tile.scalar]
  have h2 : stepStmt (.assign .int [] afArg1 (.ref .int [] "value")) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref]
    dsimp only [s1]; rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hv
  have hstep : stepStmts (afPre word) s = some s2 := by
    rw [hpre_eq]; exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans stepStmts.nil)
  have hno : noAtomicStmts (afPre word) = Bool.true := rfl
  have hrun : Prefix.run ⟨s, []⟩ (afPre word) = some ⟨s2, [] ++ afPre word⟩ := by
    rw [Concurrent.prefix_exact]; unfold Concurrent.fastPrefix
    rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3), hno, hstep]; rfl
  have hlow : lowerSite (awaitForwardArgs w word a)
      { (await_forward word).start with work := [], returned := none } s2 (afSite word) =
      some ({ (await_forward word).start with work := [], returned := none },
            [.emit (awaitForwardGroup word r val)]) := by
    have hp_acc : AccessibleAt (awaitForwardArgs w word a).symmetric a ⟨.global r, word, 0⟩ := by
      simp [AccessibleAt, Accessible, awaitForwardArgs, hrank]
    have h0 : s2.regs .ptr [] afArg0 = some (Tile.scalar (word, 0)) := by
      dsimp only [s2, s1]
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
    have h1' : s2.regs .int [] afArg1 = some (Tile.scalar (val : Int)) := BlockState.setReg_same ..
    cases hcall : (afSite word).call with
    | shmem shcall =>
      cases shcall with
      | signalWait syn0 syn1 cmp =>
        have hcmp : cmp = .eq := by
          have h' : (match (afSite word).call with | .shmem (.signalWait _ _ c) => some c | _ => none) = some .eq := rfl
          rw [hcall] at h'; exact Option.some.inj h'
        subst hcmp
        have htype0 : CallSite.operandType (afSite word) syn0 = some (⟨afArg0, .ptr, []⟩ : ResultRegister) := by
          have h' : (match (afSite word).call with | .shmem (.signalWait s0 _ _) => CallSite.operandType (afSite word) s0 | _ => none) =
              some (⟨afArg0, .ptr, []⟩ : ResultRegister) := rfl
          rw [hcall] at h'; exact h'
        have htype1 : CallSite.operandType (afSite word) syn1 = some (⟨afArg1, .int, []⟩ : ResultRegister) := by
          have h' : (match (afSite word).call with | .shmem (.signalWait _ s1 _) => CallSite.operandType (afSite word) s1 | _ => none) =
              some (⟨afArg1, .int, []⟩ : ResultRegister) := rfl
          rw [hcall] at h'; exact h'
        have haddr : scalarAddress s2 (afSite word) (awaitForwardArgs w word a) syn0 =
            some ⟨.global r, word, 0⟩ := by
          unfold scalarAddress operandAddress operandValue
          have haddr_w : ViewName.address a word 0 = ⟨.global r, word, 0⟩ := by
            rw [viewName_address_plain a word 0 hword, hrank]
          have hptr : pointerAddr a (MemCell.of .ptr (word, 0)) = some (⟨.global r, word, 0⟩ : Addr) := by
            simp [pointerAddr, MemCell.readAs, MemCell.of, haddr_w]
          have hagent : (awaitForwardArgs w word a).agent = a := rfl
          simp [htype0, readOperand, h0, hagent, hptr, hp_acc]
        have hvalOp : nvSignalOperand s2 (afSite word) syn1 = some val :=
          nvSignalOperand_int s2 (afSite word) syn1 afArg1 hval htype1 h1'
        have hsig : CallSite.checkedReading (afSite word) (awaitForwardArgs w word a).signalRegion ⟨.global r, word, 0⟩ =
            some (some (.nvshmem Bool.true)) := by
          have hok : ((afSite word).sourceStorage.all fun x =>
              x.1 != word || SignalStorage.agrees x.2 (.nvshmem Bool.true)) = Bool.true := by
            have hsrc : (afSite word).sourceStorage = [(word, .i64)] := rfl
            rw [hsrc]; simp [SignalStorage.agrees]
          simp only [CallSite.checkedReading, awaitForwardArgs, beq_self_eq_true, Bool.and_self,
            ↓reduceIte, hok, guard, bind, Option.bind_some, pure]
        have hdest : (afSite word).dest = none := rfl
        unfold lowerSite; rw [hcall]; unfold lowerShmem
        simp only [Shmem.Call.lower, remoteWord, symmAt, Option.getD_some, haddr, hvalOp,
          bind, Option.bind_some, pure, guard]
        simp only [awaitForwardArgs, hrank, ite_true, Option.bind_some]
        have hsig' : CallSite.checkedReading (afSite word) (awaitForwardArgs w word a).signalRegion ⟨.global r, word, 0⟩ =
            some (some (.nvshmem Bool.true)) := hsig
        dsimp only [awaitForwardArgs] at hsig'
        rw [hsig']
        simp only [Option.join_some, Option.bind_some, pure, shmemEventWork, hdest]
        rfl
      | _ =>
        have h' : (match (afSite word).call with | .shmem (.signalWait _ _ _) => Bool.true | _ => Bool.false) = Bool.true := rfl
        rw [hcall] at h'; cases h'
    | _ =>
      have h' : (match (afSite word).call with | .shmem (.signalWait _ _ _) => Bool.true | _ => Bool.false) = Bool.true := rfl
      rw [hcall] at h'; cases h'
  have hprep : (await_forward word).start.prepare (awaitForwardArgs w word a) s =
      some ⟨⟨s2, [] ++ afPre word⟩,
        some (awaitForwardGroup word r val, { (await_forward word).start with work := [.code []], returned := none })⟩ := by
    unfold Cursor.prepare
    have hws : (await_forward word).start.wholeSimt = Bool.false := rfl
    have hent : (await_forward word).start.enter s = some s := rfl
    simp only [hws, Bool.not_false, Bool.true_or, Bool.and_true, awaitForwardArgs, hcta, hrank, hr,
      decide_true, guard, ite_true, hent, bind, Option.bind_some, pure]
    change visitWork (awaitForwardArgs w word a) [.code (await_forward word).nodes] ⟨s, []⟩
      { (await_forward word).start with work := [], returned := none } = _
    rw [hnodes]
    simp only [visitWork, visitNodes, visitNode, hrun, hlow, visitSite, bind, Option.bind_some,
      pure, List.nil_append]
    rfl
  refine ⟨_, hprep, rfl, ?_, rfl, ?_⟩
  · intro st
    rw [List.nil_append, hpre_eq]
    simp [stmtsFoot, stmtFoot, opReads, stepStmt, evalOp, Foot.seq]
  · intro s'
    have hws : (await_forward word).start.wholeSimt = Bool.false := rfl
    have hinv : (await_forward word).start.invalid = Bool.false := rfl
    unfold Cursor.prepare
    simp [hws, hinv, awaitForwardArgs, hcta, hrank, hr, Cursor.enter, visitWork, visitNodes]

/-! ### Five-hop relay happens-before chain (zero `CountingEdge`s) -/

/-- Direct PO edge in `HB` for two occurrences by the same agent. -/
theorem hb_po {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    {x y : Occurrence} (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

/-- Direct initiate-to-delivery edge in `HB` for a transfer. -/
theorem hb_transfer {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    {t : Transfer} {x : Occurrence}
    (hi : h[i]? = some x) (hj : h[j]? = some (.delivered a t i)) (hlt : i < j)
    (hx : x.event? = some (a, .initiate t)) :
    HB l h p i j :=
  .single ⟨x, .delivered a t i, hi, hj, hlt, Or.inr (Or.inr (Or.inl ⟨a, t, hx, rfl⟩))⟩

/-- NVSHMEM release-completion to acquire-wait edge in `HB` via `SyncEdge.hb_of_readsFrom`
(zero `CountingEdge`s). -/
theorem hb_shmem_handoff {l : Launch P} {h : History} {p sig : Addr} {i j val : Nat}
    {aRel aAcq : Agent} {t : Transfer} {initIdx : Nat} {res : AccessValue}
    (hreach : l.reach = .global)
    (hrel : h[i]? = some (.delivered aRel t initIdx))
    (hcomp : t.completion = some ⟨.word sig, .set, val, .shmem .release⟩)
    (hacq : h[j]? = some (.issued aAcq ⟨aAcq, .wait (.word sig) .eq val (.shmem .acquire), res⟩))
    (hlt : i < j)
    (hclean : ∀ k x, i < k → k < j → h[k]? = some x →
      ∀ kind mode, x.access sig kind mode → kind.writes = Bool.false) :
    HB l h p i j := by
  apply SyncEdge.hb_of_readsFrom
    (rel := (aRel, .complete t))
    (acq := (aAcq, .wait (.word sig) .eq val (.shmem .acquire)))
    (c := .word sig) (m := .shmem .release)
  · exact ⟨.word sig, .shmem .release, .shmem .acquire,
      by simp [Event.releaseOf?, hcomp], rfl, rfl, rfl, Or.inl (by simp [hreach])⟩
  · simp [hrel, Occurrence.event?]
  · simp [hacq, Occurrence.event?]
  · simp [Event.releaseOf?, hcomp]
  · refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
    intro k x hk1 hk2 hkx kind mode hacc hwr
    have hnf := hclean k x hk1 hk2 hkx kind mode hacc
    rw [hnf] at hwr; cases hwr

/-- Complete five-hop relay happens-before theorem:
1. K18 inter-node delivery (`i_k18`) → relay acquire (`i_rwait`) via `SyncEdge.hb_of_readsFrom` on `sig1`,
2. relay acquire (`i_rwait`) → relay intra-node copy initiate (`i_rinit`) via PO on `aRelay`,
3. relay copy initiate (`i_rinit`) → relay copy delivery (`i_rdeliv`) via transfer delivery,
4. relay copy delivery (`i_rdeliv`) → K17 consumer acquire (`i_cwait`) via `SyncEdge.hb_of_readsFrom` on `sig2`,
5. K17 consumer acquire (`i_cwait`) → K17 consumer GEMM segment (`i_cread`) via PO on `aCons`.

Yields `HB` for every hop and the full end-to-end `HB l h p i_k18 i_cread` without any `CountingEdge`. -/
theorem relay_hb_chain {l : Launch P} {h : History} {p sig1 sig2 : Addr}
    {i_k18 i_rwait i_rinit i_rdeliv i_cwait i_cread init1 val : Nat}
    {aK18 aRelay aCons : Agent} {t1 t2 : Transfer}
    {res1 res2 : AccessValue} {rd wr : Set Addr}
    (hreach : l.reach = .global)
    (h1 : h[i_k18]? = some (.delivered aK18 t1 init1))
    (hc1 : t1.completion = some ⟨.word sig1, .set, val, .shmem .release⟩)
    (h2 : h[i_rwait]? = some (.issued aRelay ⟨aRelay, .wait (.word sig1) .eq val (.shmem .acquire), res1⟩))
    (h3 : h[i_rinit]? = some (.issued aRelay ⟨aRelay, .initiate t2, .noValue⟩))
    (h4 : h[i_rdeliv]? = some (.delivered aRelay t2 i_rinit))
    (hc2 : t2.completion = some ⟨.word sig2, .set, val, .shmem .release⟩)
    (h5 : h[i_cwait]? = some (.issued aCons ⟨aCons, .wait (.word sig2) .eq val (.shmem .acquire), res2⟩))
    (h6 : h[i_cread]? = some (.segment aCons rd wr))
    (hlt12 : i_k18 < i_rwait) (hlt23 : i_rwait < i_rinit)
    (hlt34 : i_rinit < i_rdeliv) (hlt45 : i_rdeliv < i_cwait) (hlt56 : i_cwait < i_cread)
    (hclean1 : ∀ k x, i_k18 < k → k < i_rwait → h[k]? = some x →
      ∀ kind mode, x.access sig1 kind mode → kind.writes = Bool.false)
    (hclean2 : ∀ k x, i_rdeliv < k → k < i_cwait → h[k]? = some x →
      ∀ kind mode, x.access sig2 kind mode → kind.writes = Bool.false) :
    HB l h p i_k18 i_rwait ∧
    HB l h p i_k18 i_rinit ∧
    HB l h p i_rdeliv i_cwait ∧
    HB l h p i_rdeliv i_cread ∧
    HB l h p i_k18 i_cread := by
  have hb12 : HB l h p i_k18 i_rwait :=
    hb_shmem_handoff hreach h1 hc1 h2 hlt12 hclean1
  have hb23 : HB l h p i_rwait i_rinit :=
    hb_po (a := aRelay) h2 h3 hlt23 rfl rfl
  have hb13 : HB l h p i_k18 i_rinit := hb12.trans hb23
  have hb34 : HB l h p i_rinit i_rdeliv :=
    hb_transfer h3 h4 hlt34 (by simp [Occurrence.event?])
  have hb45 : HB l h p i_rdeliv i_cwait :=
    hb_shmem_handoff hreach h4 hc2 h5 hlt45 hclean2
  have hb56 : HB l h p i_cwait i_cread :=
    hb_po (a := aCons) h5 h6 hlt56 rfl rfl
  have hb46 : HB l h p i_rdeliv i_cread := hb45.trans hb56
  have hb16 : HB l h p i_k18 i_cread := (hb13.trans hb34).trans hb46
  exact ⟨hb12, hb13, hb45, hb46, hb16⟩

#axiomsClean writerPath_spec
#axiomsClean await_forward_prepare
#axiomsClean hb_shmem_handoff
#axiomsClean relay_hb_chain
#print_trust_assumptions relay_hb_chain

end
end VeriTile.Bench.T07.RelayOrder
