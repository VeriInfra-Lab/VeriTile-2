import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.TritonDistRegions

/-! #1066: `SoundLaunch` path, group, locality, and footprint conditions for
the two-rank K15 (`barrier_all_intra_node_non_atomic_block`, CO:184; helper K16
at CO:172) cursor launch built from `agentProgramLocal` over `Body.threadArgs`,
superseding `#845`'s rank-0 `k15LaunchSound` stand-in.

Decision 1a wraps `Cursor` in `K15State` (reachable cursors of the four K15
threads across ranks 0 and 1 under `agentProgramLocal`), delegating `segment`
and valid-length continuations to `agentProgramLocal args`.

All four path/group conditions (`pidLength`, `groups`, `nestedPath`,
`uniqueThreadPath`) plus `localNext` and `footprints` are proved
unconditionally for both ranks, yielding `k15CursorLaunch_sound : SoundLaunch
(k15CursorLaunch w)` with standard axioms only.

Limits (what this launch does not cover):
- CTA count: one CTA per rank (`gridRank = 1`);
- active lanes: two active threads per CTA (`threadCount := 2`; higher lanes of
  a larger CTA are not launched here and receive the empty segment);
- single node: `local_rank = rank` with `local_world_size = 2`;
- `localNext`, `footprints`, and `groups` are proved over the `K15State`
  reachable-cursor wrapper (Decision 1a), not over arbitrary unreachable
  `Cursor` values; wrong-length continuation calls restart at `body.start`
  (which `FireGroup` never triggers);
- `SoundLaunch.rosters` (to be added once `#1044` / `#818` merges);
- the K15/K16 barrier correctness proof under the documented precondition
  (`symm_flags` ≥ 2 × `num_ranks`) is not proved here (separate follow-up
  ticket after `#160`). -/

namespace VeriTile.Tests.K15CursorLaunch

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.TritonDistRegions
open private prepareLocal from VeriTile.Staging.Dist.TritonDistProgram
open private k15Body k15Programs k15Expected cuts launchArgs from tests.lean.dist.TritonDistRegions

/-! ## Read-free syntactic checker for K15 (`st`, `while ld != target`, `__syncthreads`) -/

private def opReadFreeBool : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .negInf | .programId _ | .numPrograms _ | .ref _ _ _ | .arange _
  | .ptrBase _ | .makeBlockPtr _ _ _ _ _ _ => Bool.true
  | .broadcast e _ | .full _ e | .withPrecision _ _ e | .castFloat _ _ e
  | .castNatToInt e | .castIntToNat e | .castRealToInt8 e | .boolNot e
  | .natToReal e | .intToReal e => opReadFreeBool e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b | .floorDiv _ _ a b
  | .mod _ _ a b | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b
  | .ge _ _ a b | .ne _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .ptrAdd _ a b | .ptrSub _ a b => opReadFreeBool a && opReadFreeBool b
  | .where c a b | .ite c a b => opReadFreeBool c && opReadFreeBool a && opReadFreeBool b
  | .philox4x32 _ _ _ _ _ _ _ _ | .uniform32 _ | .rand _ _ _ | .randTensor _ _ _
  | .negFloat _ _ | .absFloat _ _ | .floatToInt _ _ _ _ | .floatToNat _ _ _ _
  | .decodeFloat8E5 _ _ | .divRN _ _ _ | .bitAnd _ _ _ | .bitOr _ _ _ | .bitXor _ _ _
  | .shiftLeft _ _ _ | .shiftRight _ _ _ | .exp _ | .libdeviceExp _ | .libdeviceLog _
  | .libdeviceExpm1 _ | .libdeviceTanh _ | .libdeviceLog1p _ | .exp2 _ | .log _ | .log2 _
  | .sigmoid _ | .sqrt _ | .rsqrt _ | .libdeviceRsqrt _ | .tanh _ | .sin _ | .cos _
  | .tan _ | .atan _ | .cosh _ | .sinh _ | .erf _ | .minPosInf _ | .max2 _ _ _
  | .maximumFloat _ _ _ _ | .minimumFloat _ _ _ _ | .pow _ _ _ | .libdevicePowi _ _ _
  | .reduceMin _ _ _ | .reduceMax _ _ _ | .reduceMaxNat _ _ _ | .reduceMaxInt _ _ _
  | .reduceSum _ _ _ | .reduceSumBool _ _ _ | .reduceSumTyped _ _ _ _
  | .reduceMaxTyped _ _ _ _ | .scan _ _ _ _ | .argMax _ _ | .argMaxInt _ _
  | .argMaxTyped _ _ _ _ | .indexedMaxValue _ _ _ | .argMin _ _ | .sort _ _
  | .dot _ _ _ | .dotAcc _ _ _ _ _ _ _ | .dotTyped _ _ _ _ _ _ | .dotInt _ _ _
  | .transpose _ | .reshape _ _ | .remap _ _ _ | .join _ _ | .split _ _ | .expandDim _ _
  | .makeBlockPtrDyn _ _ _ _ _ _ | .makeBlockPtrDynOffsets _ _ _ _ _ _
  | .makeBlockPtrDynMetadata _ _ _ _ _ _ | .advanceBlockPtr _ _
  | .advanceBlockPtrDyn _ _ | .load _ _ _ _ => Bool.false

private theorem opReads_empty_of_bool :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
      opReadFreeBool e = Bool.true → ∀ s, opReads e s = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _ | _, _, .negInf, _, _
  | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _ | _, _, .ref _ _ _, _, _
  | _, _, .arange _, _, _ | _, _, .ptrBase _, _, _ | _, _, .makeBlockPtr _ _ _ _ _ _, _, _ => by
    simp only [opReads]
  | _, _, .broadcast x _, h, s | _, _, .full _ x, h, s | _, _, .withPrecision _ _ x, h, s
  | _, _, .castFloat _ _ x, h, s | _, _, .castNatToInt x, h, s | _, _, .castIntToNat x, h, s
  | _, _, .castRealToInt8 x, h, s | _, _, .boolNot x, h, s | _, _, .natToReal x, h, s
  | _, _, .intToReal x, h, s => by
    simp only [opReads]
    exact opReads_empty_of_bool x h s
  | _, _, .add _ _ a b, h, s | _, _, .sub _ _ a b, h, s | _, _, .mul _ _ a b, h, s
  | _, _, .div _ _ a b, h, s | _, _, .floorDiv _ _ a b, h, s | _, _, .mod _ _ a b, h, s
  | _, _, .lt _ _ a b, h, s | _, _, .le _ _ a b, h, s | _, _, .eq _ _ a b, h, s
  | _, _, .gt _ _ a b, h, s | _, _, .ge _ _ a b, h, s | _, _, .ne _ _ a b, h, s
  | _, _, .boolAnd _ a b, h, s | _, _, .boolOr _ a b, h, s
  | _, _, .ptrAdd _ a b, h, s | _, _, .ptrSub _ a b, h, s => by
    have ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
    simp only [opReads, opReads_empty_of_bool a ha s, opReads_empty_of_bool b hb s, Set.union_empty]
  | _, _, .where c a b, h, s | _, _, .ite c a b, h, s => by
    have ⟨hca, hb⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, ha⟩ := Bool.and_eq_true_iff.mp hca
    simp only [opReads, opReads_empty_of_bool c hc s, opReads_empty_of_bool a ha s,
      opReads_empty_of_bool b hb s, Set.union_empty]
  | _, _, .philox4x32 _ _ _ _ _ _ _ _, h, _ | _, _, .uniform32 _, h, _
  | _, _, .rand _ _ _, h, _ | _, _, .randTensor _ _ _, h, _
  | _, _, .negFloat _ _, h, _ | _, _, .absFloat _ _, h, _
  | _, _, .floatToInt _ _ _ _, h, _ | _, _, .floatToNat _ _ _ _, h, _
  | _, _, .decodeFloat8E5 _ _, h, _ | _, _, .divRN _ _ _, h, _
  | _, _, .bitAnd _ _ _, h, _ | _, _, .bitOr _ _ _, h, _ | _, _, .bitXor _ _ _, h, _
  | _, _, .shiftLeft _ _ _, h, _ | _, _, .shiftRight _ _ _, h, _
  | _, _, .exp _, h, _ | _, _, .libdeviceExp _, h, _ | _, _, .libdeviceLog _, h, _
  | _, _, .libdeviceExpm1 _, h, _ | _, _, .libdeviceTanh _, h, _ | _, _, .libdeviceLog1p _, h, _
  | _, _, .exp2 _, h, _ | _, _, .log _, h, _ | _, _, .log2 _, h, _
  | _, _, .sigmoid _, h, _ | _, _, .sqrt _, h, _ | _, _, .rsqrt _, h, _
  | _, _, .libdeviceRsqrt _, h, _ | _, _, .tanh _, h, _ | _, _, .sin _, h, _ | _, _, .cos _, h, _
  | _, _, .tan _, h, _ | _, _, .atan _, h, _ | _, _, .cosh _, h, _ | _, _, .sinh _, h, _
  | _, _, .erf _, h, _ | _, _, .minPosInf _, h, _ | _, _, .max2 _ _ _, h, _
  | _, _, .maximumFloat _ _ _ _, h, _ | _, _, .minimumFloat _ _ _ _, h, _
  | _, _, .pow _ _ _, h, _ | _, _, .libdevicePowi _ _ _, h, _
  | _, _, .reduceMin _ _ _, h, _ | _, _, .reduceMax _ _ _, h, _
  | _, _, .reduceMaxNat _ _ _, h, _ | _, _, .reduceMaxInt _ _ _, h, _
  | _, _, .reduceSum _ _ _, h, _ | _, _, .reduceSumBool _ _ _, h, _
  | _, _, .reduceSumTyped _ _ _ _, h, _ | _, _, .reduceMaxTyped _ _ _ _, h, _
  | _, _, .scan _ _ _ _, h, _ | _, _, .argMax _ _, h, _ | _, _, .argMaxInt _ _, h, _
  | _, _, .argMaxTyped _ _ _ _, h, _ | _, _, .indexedMaxValue _ _ _, h, _
  | _, _, .argMin _ _, h, _ | _, _, .sort _ _, h, _
  | _, _, .dot _ _ _, h, _ | _, _, .dotAcc _ _ _ _ _ _ _, h, _
  | _, _, .dotTyped _ _ _ _ _ _, h, _ | _, _, .dotInt _ _ _, h, _
  | _, _, .transpose _, h, _ | _, _, .reshape _ _, h, _ | _, _, .remap _ _ _, h, _
  | _, _, .join _ _, h, _ | _, _, .split _ _, h, _ | _, _, .expandDim _ _, h, _
  | _, _, .makeBlockPtrDyn _ _ _ _ _ _, h, _ | _, _, .makeBlockPtrDynOffsets _ _ _ _ _ _, h, _
  | _, _, .makeBlockPtrDynMetadata _ _ _ _ _ _, h, _ | _, _, .advanceBlockPtr _ _, h, _
  | _, _, .advanceBlockPtrDyn _ _, h, _ | _, _, .load _ _ _ _, h, _ => nomatch h

private def stmtReadFreeBool : Stmt → Bool
  | .assign _ _ _ e => opReadFreeBool e
  | _ => Bool.false

private theorem stmtReadFree_of_bool {st : Stmt} (h : stmtReadFreeBool st = Bool.true) :
    stmtReadFree st := by
  cases st with
  | assign _ _ _ e =>
    intro s
    simp only [stmtFoot]
    exact opReads_empty_of_bool e h s
  | _ => cases h

private def callReadFreeBool : Call → Bool
  | .dl _ | .simtParam _ | .selectRole _ | .handoff _ | .extra .barrier
  | .extra (.compareExchangeSpin ..) | .extra (.wait ..) | .extra (.ldAcquireSpin ..)
  | .extra (.memory _ _ _ (.store _)) => Bool.true
  | _ => Bool.false

private theorem callReadFree_of_bool {c : Call} (h : callReadFreeBool c = Bool.true) :
    c.ReadFree := by
  cases c with
  | dl _ | simtParam _ | selectRole _ | handoff _ => trivial
  | extra ec =>
    cases ec with
    | barrier | compareExchangeSpin _ _ _ _ | wait _ _ _ _ | ldAcquireSpin _ _ _ => trivial
    | memory _ _ _ op =>
      cases op with
      | store _ => trivial
      | load | add _ | compareExchange _ _ => cases h
    | _ => cases h
  | _ => cases h

mutual
private def nodeReadFreeBool : Node → Bool
  | .code stmts => stmts.all stmtReadFreeBool
  | .site s => callReadFreeBool s.call
  | .loop _ _ body => nodesReadFreeBool body
  | .branch _ yes no => nodesReadFreeBool yes && nodesReadFreeBool no
  | .atomic .. => Bool.false

private def nodesReadFreeBool : List Node → Bool
  | [] => Bool.true
  | n :: rest => nodeReadFreeBool n && nodesReadFreeBool rest
end

mutual
private theorem nodeReadFree_of_bool {n : Node} (h : nodeReadFreeBool n = Bool.true) :
    Node.ReadFree n := by
  cases n with
  | code stmts =>
    intro st hm
    exact stmtReadFree_of_bool (List.all_eq_true.mp h st hm)
  | site s => exact callReadFree_of_bool h
  | loop _ _ body => exact nodesReadFree_of_bool h
  | branch _ yes no =>
    simp only [nodeReadFreeBool, Bool.and_eq_true] at h
    exact ⟨nodesReadFree_of_bool h.1, nodesReadFree_of_bool h.2⟩
  | atomic _ _ _ _ _ _ => cases h

private theorem nodesReadFree_of_bool {ns : List Node} (h : nodesReadFreeBool ns = Bool.true) :
    Nodes.ReadFree ns := by
  cases ns with
  | nil => trivial
  | cons n rest =>
    simp only [nodesReadFreeBool, Bool.and_eq_true] at h
    exact ⟨nodeReadFree_of_bool h.1, nodesReadFree_of_bool h.2⟩
end

/-! ## Two-rank K15 `Body.threadArgs` roster and lane specs -/

/-- The two-thread `Body.threadArgs` roster for K15 on rank `rank : Fin 2`. -/
def k15Roster (rank : Fin 2) : Option (List LaunchArgs) :=
  (k15Body "flag" rank.val rank.val 2 1).threadArgs (launchArgs (.cta ⟨rank.val, [0]⟩)) 2

/-- Closed form of the `LaunchArgs` produced by `Body.threadArgs` for `(rank, lane)`. -/
def k15LaneArgs (rank lane : Fin 2) : LaunchArgs :=
  { launchArgs (.cta ⟨rank.val, [0]⟩) with
    agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    wholeCta := Bool.false
    threadCount := 2 }

theorem k15Roster_eq (rank : Fin 2) :
    k15Roster rank = some [k15LaneArgs rank 0, k15LaneArgs rank 1] := by
  fin_cases rank <;> rfl

/-- Look up an agent's `(LaunchArgs, Body)` in the union of both ranks'
`Body.threadArgs` rosters. -/
def k15ThreadSpec (a : Agent) : Option (LaunchArgs × Body) :=
  ([(0 : Fin 2), 1]).findSome? fun rank => do
    let roster ← k15Roster rank
    let args ← roster.find? (fun x => x.agent == a)
    pure (args, k15Body "flag" rank.val rank.val 2 1)

theorem k15ThreadSpec_lane (rank lane : Fin 2) :
    k15ThreadSpec (.thread ⟨rank.val, [0]⟩ 0 lane.val) =
      some (k15LaneArgs rank lane, k15Body "flag" rank.val rank.val 2 1) := by
  fin_cases rank <;> fin_cases lane <;>
    simp [k15ThreadSpec, k15Roster_eq, k15LaneArgs]

theorem k15ThreadSpec_cases {a : Agent} {args : LaunchArgs} {body : Body}
    (h : k15ThreadSpec a = some (args, body)) :
    ∃ rank lane : Fin 2,
      a = .thread ⟨rank.val, [0]⟩ 0 lane.val ∧
      args = k15LaneArgs rank lane ∧
      body = k15Body "flag" rank.val rank.val 2 1 := by
  unfold k15ThreadSpec at h
  simp only [List.findSome?_cons, List.findSome?_nil, k15Roster_eq] at h
  dsimp only [List.find?, Bind.bind, Option.bind, Pure.pure, Option.pure_def] at h
  cases h00 : ((k15LaneArgs 0 0).agent == a)
  · simp only [h00] at h
    cases h01 : ((k15LaneArgs 0 1).agent == a)
    · simp only [h01] at h
      cases h10 : ((k15LaneArgs 1 0).agent == a)
      · simp only [h10] at h
        cases h11 : ((k15LaneArgs 1 1).agent == a)
        · simp [h11] at h
        · simp only [h11, Option.some.injEq, Prod.mk.injEq] at h
          exact ⟨1, 1, (beq_iff_eq.mp h11).symm, h.1.symm, h.2.symm⟩
      · simp only [h10, Option.some.injEq, Prod.mk.injEq] at h
        exact ⟨1, 0, (beq_iff_eq.mp h10).symm, h.1.symm, h.2.symm⟩
    · simp only [h01, Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨0, 1, (beq_iff_eq.mp h01).symm, h.1.symm, h.2.symm⟩
  · simp only [h00, Option.some.injEq, Prod.mk.injEq] at h
    exact ⟨0, 0, (beq_iff_eq.mp h00).symm, h.1.symm, h.2.symm⟩

theorem k15Body_atomicCasModes (rank : Fin 2) :
    Nodes.atomicCasModes (k15Body "flag" rank.val rank.val 2 1).nodes = Bool.true := by
  fin_cases rank <;> rfl

/-- Every statement and distributed call in `k15Body "flag" rank rank 2 1` is
read-free (no memory loads outside the emitted synchronization events, and
`readLane = none`). -/
theorem k15Body_readFree (rank : Fin 2) :
    Nodes.ReadFree (k15Body "flag" rank.val rank.val 2 1).nodes := by
  fin_cases rank <;> exact nodesReadFree_of_bool (by rfl)

/-- `k15LaneArgs rank lane` uses a memory-independent byte-range resolver (`fun _ _ _ _ => none`). -/
theorem k15LaneArgs_byteRangeRespects (rank lane : Fin 2) :
    (k15LaneArgs rank lane).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ (fun _ _ _ => none) (fun _ => rfl) ∅

/-! ## Reachable cursors under `agentProgramLocal` (Decision 1a) -/

/-- Cursors reachable from `start` under `agentProgramLocal args`. -/
inductive K15Reachable (args : LaunchArgs) (start : Cursor) : Cursor → Prop where
  | start : K15Reachable args start start
  | step {pc σ h t k vs} :
      K15Reachable args start pc →
      (agentProgramLocal args).next pc σ = .emitGroup h t k →
      vs.length = t.length + 1 →
      K15Reachable args start (k vs)

theorem K15Reachable.validWork {args : LaunchArgs} {rank : Fin 2} {pc : Cursor}
    (hreach : K15Reachable args (k15Body "flag" rank.val rank.val 2 1).start pc) :
    pc.ValidWork args.agent := by
  induction hreach with
  | start => exact Body.start_validWork _ (k15Body_atomicCasModes rank)
  | step _ hnext _ ih => exact (agentProgramLocal_next_validGroup ih hnext).2.2 _

theorem K15Reachable.readFree {args : LaunchArgs} {rank : Fin 2} {pc : Cursor}
    (hreach : K15Reachable args (k15Body "flag" rank.val rank.val 2 1).start pc) :
    pc.ReadFree := by
  induction hreach with
  | start => exact Body.start_readFree (k15Body_readFree rank)
  | step _ hnext _ ih => exact agentProgramLocal_next_readFree ih hnext _

/-- Reachable cursor wrapper for the two-rank K15 cursor launch (Decision 1a). -/
structure K15State where
  owner : Agent
  cursor : Cursor
  spec : ∃ args body, k15ThreadSpec owner = some (args, body) ∧
    K15Reachable args body.start cursor

theorem K15State.cursor_readFree (s : K15State) : s.cursor.ReadFree := by
  obtain ⟨args, body, hspec, hreach⟩ := s.spec
  obtain ⟨rank, lane, -, rfl, rfl⟩ := k15ThreadSpec_cases hspec
  exact hreach.readFree

private noncomputable def k15CursorProgram (a : Agent) : AgentProgram K15State :=
  match hspec : k15ThreadSpec a with
  | none =>
    { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }
  | some (args, body) =>
    { segment := fun s => (agentProgramLocal args).segment s.cursor
      next := fun s σ =>
        if ho : s.owner = a then
          match hn : (agentProgramLocal args).next s.cursor σ with
          | .finish => .finish
          | .emitGroup h t k =>
            .emitGroup h t fun vs =>
              if hlen : vs.length = t.length + 1 then
                ⟨a, k vs, args, body, hspec, .step (by
                  obtain ⟨a', b', hs', hr⟩ := s.spec
                  rw [ho, hspec] at hs'
                  cases hs'
                  exact hr) hn hlen⟩
              else
                ⟨a, body.start, args, body, hspec, .start⟩
        else .finish }

/-- Two-rank K15 cursor launch built from `agentProgramLocal` over `Body.threadArgs`,
superseding `#845`'s rank-0 `k15LaunchSound` stand-in. Both rank 0 and rank 1
launch their two active CTA threads (`.thread ⟨rank, [0]⟩ 0 0` and
`.thread ⟨rank, [0]⟩ 0 1`) and bind their CTA phase rosters from `k15Programs`.

Limits (not covered here):
- one CTA per rank (`gridRank = 1`);
- two active threads per CTA (`threadCount := 2`; higher lanes in a larger CTA
  are unlaunched here);
- single node (`local_rank = rank`, `local_world_size = 2`);
- `localNext`, `footprints`, and `groups` are proved over the `K15State`
  reachable-cursor wrapper rather than arbitrary unreachable `Cursor` values;
- wrong-length continuation calls restart at `body.start` (never triggered by
  `FireGroup`);
- `SoundLaunch.rosters` awaits `#1044` (`#818`);
- K15/K16 barrier correctness under `symm_flags` ≥ 2 × `num_ranks` belongs to
  the follow-up proof ticket after `#160`. -/
noncomputable def k15CursorLaunch (w : CellWrites) : Launch K15State where
  program := k15CursorProgram
  start a := match h : k15ThreadSpec a with
    | some (args, body) => some ⟨a, body.start, args, body, h, .start⟩
    | none => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨0, [0]⟩ 0 => (k15Programs 0).map (List.map Prod.fst)
    | .phase ⟨1, [0]⟩ 0 => (k15Programs 1).map (List.map Prod.fst)
    | _ => none
  cells := w

/-- Both ranks' CTA barrier rosters match `k15TwoRegions`. -/
theorem k15CursorLaunch_roster (w : CellWrites) (rank : Fin 2) :
    (k15CursorLaunch w).roster (.phase ⟨rank.val, [0]⟩ 0) =
      some [.thread ⟨rank.val, [0]⟩ 0 0, .thread ⟨rank.val, [0]⟩ 0 1] := by
  fin_cases rank
  · change (k15Programs ((0 : Fin 2) : Nat)).map (List.map Prod.fst) = _
    rw [k15TwoRegions 0]; rfl
  · change (k15Programs ((1 : Fin 2) : Nat)).map (List.map Prod.fst) = _
    rw [k15TwoRegions 1]; rfl

/-! ## Reusing `k15TwoRegions`: every thread emits all 8 groups across both SIMT regions -/

/-- Extracts each `(rank, lane)` thread's 8-group two-region cut sequence from `k15TwoRegions`. -/
theorem k15Cuts_eq_expected (rank lane : Fin 2) :
    cuts (k15LaneArgs rank lane) (k15Body "flag" rank.val rank.val 2 1).start default 8 =
      some (k15Expected rank.val lane.val) := by
  have hp := k15TwoRegions rank
  unfold k15Programs at hp
  change (k15Roster rank).bind _ = _ at hp
  rw [k15Roster_eq rank, Option.bind_some] at hp
  simp only [List.mapM_cons, List.mapM_nil, Option.pure_def] at hp
  obtain ⟨⟨a0, g0⟩, h0, hrest⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨rest, hrest, heq⟩ := Option.bind_eq_some_iff.mp hrest
  obtain ⟨⟨a1, g1⟩, h1, htail⟩ := Option.bind_eq_some_iff.mp hrest
  obtain ⟨tail, htail, hrestEq⟩ := Option.bind_eq_some_iff.mp htail
  cases htail; cases hrestEq; cases heq
  obtain ⟨gs0, hgs0, h0eq⟩ := Option.bind_eq_some_iff.mp h0
  obtain ⟨gs1, hgs1, h1eq⟩ := Option.bind_eq_some_iff.mp h1
  cases h0eq; cases h1eq
  fin_cases lane
  · exact hgs0
  · exact hgs1

/-- Initial 2-rank distributed state whose view for every K15 thread is `default`. -/
private noncomputable def k15InitState : DistState :=
  { (DistState.single default) with numRanks := 2 }

private theorem k15InitState_view (rank lane : Fin 2) :
    k15InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val) = default := by
  have hcta : (Agent.thread ⟨rank.val, [0]⟩ 0 lane.val).cta? = some ⟨rank.val, [0]⟩ := rfl
  have hpids : (default : BlockState).pids = DistState.programIds [0] := by
    funext ax
    cases ax with
    | zero => rfl
    | succ k => cases k <;> rfl
  have hmem : ∀ r o, (k15InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).mem r o =
      (default : BlockState).mem r o := by
    intro r o
    have hv := DistState.subView_mem_visible k15InitState hcta
      (ViewName.address (.thread ⟨rank.val, [0]⟩ 0 lane.val) r o)
      (ViewName.visible_address _ _ _)
    rw [DistState.view_eq_subView]
    rw [ViewName.name_address] at hv
    exact hv
  cases h : k15InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val) with
  | mk mem regs pids undef numPids =>
    have hmem' : mem = (default : BlockState).mem := by
      funext r o; simpa [h] using hmem r o
    have hsub : k15InitState.subView (.thread ⟨rank.val, [0]⟩ 0 lane.val) =
        { mem := mem, regs := regs, pids := pids, undef := undef, numPids := numPids } := by
      rw [← DistState.view_eq_subView]; exact h
    have hp : pids = (default : BlockState).pids := by
      have hp' := DistState.subView_pids k15InitState hcta
      rw [hsub] at hp'
      exact hp'.trans hpids.symm
    have hr : regs = (default : BlockState).regs := by
      have hr' : (k15InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).regs =
          (default : BlockState).regs := rfl
      rw [h] at hr'; exact hr'
    have hu : undef = (default : BlockState).undef := by
      have hu' : (k15InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).undef =
          (default : BlockState).undef := rfl
      rw [h] at hu'; exact hu'
    have hn : numPids = (default : BlockState).numPids := by
      have hn' : (k15InitState.view (.thread ⟨rank.val, [0]⟩ 0 lane.val)).numPids =
          (default : BlockState).numPids := rfl
      rw [h] at hn'; exact hn'
    subst hmem'; subst hp; subst hr; subst hu; subst hn; rfl

/-- Step-level correspondence: any finite K15 `cuts` sequence yields an
`AgentProgram.Steps` trace of `k15CursorLaunch` emitting the exact same groups
and finishing. -/
theorem k15Cuts_steps {w : CellWrites} {rank lane : Fin 2} {fuel : Nat}
    {pc : Cursor} {σ : DistState} {state : BlockState}
    {groups : List (Emission × List Emission)}
    (hreach : K15Reachable (k15LaneArgs rank lane) (k15Body "flag" rank.val rank.val 2 1).start pc)
    (hret : pc.returned = none)
    (hview : σ.view (.thread ⟨rank.val, [0]⟩ 0 lane.val) = state)
    (hcuts : cuts (k15LaneArgs rank lane) pc state fuel = some groups) :
    ∃ trace,
      ((k15CursorLaunch w).program (.thread ⟨rank.val, [0]⟩ 0 lane.val)).Steps
        ⟨.thread ⟨rank.val, [0]⟩ 0 lane.val, pc,
          k15LaneArgs rank lane, k15Body "flag" rank.val rank.val 2 1,
          k15ThreadSpec_lane rank lane, hreach⟩
        trace ∧
      trace.filterMap Sum.getRight? =
        groups.flatMap (fun g => (g.1 :: g.2).map (·.event)) := by
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  let args := k15LaneArgs rank lane
  let body := k15Body "flag" rank.val rank.val 2 1
  have hspec : k15ThreadSpec a = some (args, body) := k15ThreadSpec_lane rank lane
  have hagent : args.agent = a := rfl
  have hctaA : a.cta? = some ⟨rank.val, [0]⟩ := rfl
  induction fuel generalizing pc σ state groups with
  | zero =>
    unfold cuts at hcuts
    obtain ⟨prep, hprep, hguard⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨_, hnone, hretEq⟩ := Option.bind_eq_some_iff.mp hguard
    cases hretEq
    have hnone' : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone)
    have hdyn : (agentProgramLocal args).next pc σ = .finish := by
      have hprepLoc : prepareLocal args pc σ = some prep := by
        simpa [prepareLocal, hagent, hctaA, args, a, hview] using hprep
      simp [agentProgramLocal, hprepLoc, hnone']
    have hnext : ((k15CursorLaunch w).program a).next
        ⟨a, pc, args, body, hspec, hreach⟩ σ = .finish := by
      dsimp only [k15CursorLaunch, k15CursorProgram]
      split
      · rfl
      · rename_i args' body' hsomeSpec
        rw [hspec] at hsomeSpec; cases hsomeSpec
        dsimp only
        rw [dif_pos rfl]
        split
        · rfl
        · rename_i _ _ _ heq; rw [hdyn] at heq; cases heq
    exact ⟨[.inl (((k15CursorLaunch w).program a).segment ⟨a, pc, args, body, hspec, hreach⟩)],
      .finish hnext, rfl⟩
  | succ n ih =>
    unfold cuts at hcuts
    obtain ⟨prep, hprep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨⟨group, rest⟩, hnextPrep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨_, hreadNone, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
    obtain ⟨tailGroups, htailCuts, hretEq⟩ := Option.bind_eq_some_iff.mp hcuts
    cases hretEq
    have hrl : group.readLane = none :=
      Option.isNone_iff_eq_none.mp (by simpa [guard] using hreadNone)
    have hdyn : (agentProgramLocal args).next pc σ =
        .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
          (rest.resume group) := by
      have hprepLoc : prepareLocal args pc σ = some prep := by
        simpa [prepareLocal, hagent, hctaA, args, a, hview] using hprep
      simp [agentProgramLocal, hprepLoc, hnextPrep]
    let vs : List (Option MemCell) := List.replicate (group.tail.length + 1) none
    have hlen : vs.length = (group.tail.map (·.emission args.agent)).length + 1 := by
      simp [vs]
    have hresume : rest.resume group vs = rest := by simp [Cursor.resume, hrl]
    have hreach' : K15Reachable args body.start rest := by
      rw [← hresume]
      exact .step hreach hdyn hlen
    let σ' : DistState := σ.setView a prep.evaluated.state
    have hviewNext : σ'.view a = prep.evaluated.state := by
      have hprep' := hprep
      unfold Cursor.prepare at hprep'
      obtain ⟨_, _, hprep'⟩ := Option.bind_eq_some_iff.mp hprep'
      obtain ⟨entered, henter, _⟩ := Option.bind_eq_some_iff.mp hprep'
      have heqState : entered = state := by
        unfold Cursor.enter at henter
        obtain ⟨_, _, he⟩ := Option.bind_eq_some_iff.mp henter
        simp [hret] at he
        exact he.symm
      subst heqState
      have hcode := Cursor.prepare_code_runs hprep henter
      rw [← hview] at hcode
      exact DistState.view_setView_after_stepStmts hctaA σ prep.evaluated.code hcode
    have hretNext : rest.returned = none := by
      have := Cursor.prepare_rest_returned_none hprep hnextPrep
      simpa using this
    obtain ⟨tailTrace, htailSteps, htailEvs⟩ :=
      ih hreach' hretNext hviewNext htailCuts
    have hnextProg : ((k15CursorLaunch w).program a).next
        ⟨a, pc, args, body, hspec, hreach⟩ σ =
        .emitGroup (group.head.emission args.agent) (group.tail.map (·.emission args.agent))
          (fun vs' =>
            if hlen' : vs'.length = (group.tail.map (·.emission args.agent)).length + 1 then
              ⟨a, rest.resume group vs', args, body, hspec, .step hreach hdyn hlen'⟩
            else ⟨a, body.start, args, body, hspec, .start⟩) := by
      dsimp only [k15CursorLaunch, k15CursorProgram]
      split
      · rename_i hnoneSpec; rw [hspec] at hnoneSpec; cases hnoneSpec
      · rename_i args' body' hsomeSpec
        rw [hspec] at hsomeSpec; cases hsomeSpec
        dsimp only
        rw [dif_pos rfl]
        split
        · rename_i heq; rw [hdyn] at heq; cases heq
        · rename_i h' t' k' heq
          rw [hdyn] at heq; cases heq
          rfl
    have hcont : (if hlen' : vs.length = (group.tail.map (·.emission args.agent)).length + 1 then
        ⟨a, rest.resume group vs, args, body, hspec, .step hreach hdyn hlen'⟩
      else ⟨a, body.start, args, body, hspec, .start⟩ : K15State) =
      ⟨a, rest, args, body, hspec, hreach'⟩ := by
      simp only [hlen, ↓reduceDIte, K15State.mk.injEq, true_and]
      exact hresume
    refine ⟨_, AgentProgram.Steps.emitGroup hnextProg hlen (hcont ▸ htailSteps), ?_⟩
    simp [List.filterMap_append, List.filterMap_map, Function.comp_def, htailEvs, args]

/-- Every thread across both ranks in `k15CursorLaunch` starts and has an
`AgentProgram.Steps` trace emitting all 8 groups of both SIMT regions given by
`k15TwoRegions`. -/
theorem k15CursorLaunch_emits_expected (w : CellWrites) (rank lane : Fin 2) :
    let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    ∃ s0 trace,
      (k15CursorLaunch w).start a = some s0 ∧
      ((k15CursorLaunch w).program a).Steps s0 trace ∧
      trace.filterMap Sum.getRight? =
        (k15Expected rank.val lane.val).flatMap (fun g => (g.1 :: g.2).map (·.event)) := by
  dsimp only
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  have hspec := k15ThreadSpec_lane rank lane
  obtain ⟨trace, hsteps, hevs⟩ :=
    k15Cuts_steps (w := w) (rank := rank) (lane := lane) .start rfl
      (σ := k15InitState) (k15InitState_view rank lane) (k15Cuts_eq_expected rank lane)
  refine ⟨⟨a, (k15Body "flag" rank.val rank.val 2 1).start, k15LaneArgs rank lane,
    k15Body "flag" rank.val rank.val 2 1, hspec, .start⟩, trace, ?_, hsteps, hevs⟩
  dsimp only [k15CursorLaunch]
  split
  · rename_i args' body' hsome
    rw [hspec] at hsome; cases hsome; rfl
  · rename_i hnone
    rw [hspec] at hnone; cases hnone

/-! ## Unconditional `SoundLaunch` obligations (both ranks) -/

/-- `localNext`: every agent program in `k15CursorLaunch` satisfies
`AgentProgram.NextLocal`, including across states with different `numRanks`. -/
theorem k15CursorLaunch_localNext (w : CellWrites) :
    ∀ a, ((k15CursorLaunch w).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  dsimp only [k15CursorLaunch, k15CursorProgram] at hlocal ⊢
  split
  · rfl
  · rename_i args body hspec
    have hlocal' : DistState.SameLocal args.agent σ τ := by
      split at hlocal
      · rename_i hnone; rw [hspec] at hnone; cases hnone
      · rename_i args' body' hsome
        rw [hspec] at hsome; cases hsome
        exact hlocal
    obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k15ThreadSpec_cases hspec
    by_cases ho : pc.owner = .thread ⟨rank.val, [0]⟩ 0 lane.val
    · have hcongr :
          (agentProgramLocal (k15LaneArgs rank lane)).next pc.cursor σ =
            (agentProgramLocal (k15LaneArgs rank lane)).next pc.cursor τ :=
        agentProgramLocal_next_congr_of_readFree
          (k15LaneArgs_byteRangeRespects rank lane) pc.cursor_readFree hlocal'
      dsimp only
      rw [dif_pos ho, dif_pos ho]
      split
      · rename_i hn1
        split
        · rfl
        · rename_i h2 t2 k2 hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
      · rename_i h1 t1 k1 hn1
        split
        · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
        · rename_i h2 t2 k2 hn2
          rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
          obtain ⟨rfl, rfl, rfl⟩ := hn1
          rfl
    · dsimp only
      rw [dif_neg ho, dif_neg ho]

/-- `footprints`: every agent (active K15 threads and unlaunched agents) at
every `K15State` satisfies `Segment.FootprintSound`. -/
theorem k15CursorLaunch_footprints (w : CellWrites) :
    ∀ a pc, (((k15CursorLaunch w).program a).segment pc).FootprintSound := by
  intro a pc
  dsimp only [k15CursorLaunch, k15CursorProgram]
  split
  · exact emptySegment_footprintSound a
  · rename_i args body hspec
    obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k15ThreadSpec_cases hspec
    exact agentProgramLocal_segment_footprintSound_of_readFree
      (c := ⟨rank.val, [0]⟩) rfl (k15LaneArgs_byteRangeRespects rank lane) pc.cursor_readFree

/-- Obligation 1 (`pidLength`): every started thread of `k15CursorLaunch` across
rank 0 and rank 1 has 1D CTA PID matching `gridRank`. -/
theorem k15CursorLaunch_pidLength (w : CellWrites) :
    ∀ a c, ((k15CursorLaunch w).start a).isSome → a.cta? = some c →
      c.pid.length = (k15CursorLaunch w).gridRank c.rank := by
  intro a c hstart hcta
  dsimp only [k15CursorLaunch] at hstart
  split at hstart
  · rename_i args body hspec
    obtain ⟨rank, lane, rfl, -, -⟩ := k15ThreadSpec_cases hspec
    simp only [Agent.cta?, Option.some.injEq] at hcta
    subst hcta
    rfl
  · cases hstart

/-- Obligation 2 (`groups`): every group emitted by `k15CursorLaunch` from any
reachable `K15State` at any `DistState` is a `CASGroup` whose members stay
within the owning thread agent. -/
theorem k15CursorLaunch_groups (w : CellWrites) :
    ∀ a pc s h t k, ((k15CursorLaunch w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k hnext
  dsimp only [k15CursorLaunch, k15CursorProgram] at hnext
  split at hnext
  · cases hnext
  · rename_i args body hspec
    dsimp only at hnext
    by_cases ho : pc.owner = a
    · rw [dif_pos ho] at hnext
      split at hnext
      · cases hnext
      · rename_i h' t' k' hn
        cases hnext
        obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k15ThreadSpec_cases hspec
        obtain ⟨a', b', hs', hreach⟩ := pc.spec
        rw [ho, hspec] at hs'
        cases hs'
        have hvalid := hreach.validWork
        obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup hvalid hn
        exact ⟨hcas, hwithin⟩
    · rw [dif_neg ho] at hnext; cases hnext

private def K15RunInv (c : Config K15State) : Prop :=
  (∀ a, (c.pc a).isSome → (k15ThreadSpec a).isSome) ∧
  (∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a)

private theorem k15RunInv_initial (w : CellWrites) (s : DistState) :
    K15RunInv ((k15CursorLaunch w).initial s) := by
  refine ⟨?_, fun _ hx => nomatch hx⟩
  intro a hpc
  dsimp only [Launch.initial, k15CursorLaunch] at hpc
  split at hpc
  · rename_i args body hspec; simp [hspec]
  · cases hpc

private theorem fireGroup_owner {w : CellWrites} {a : Agent} {m final : Machine}
    {es : List Emission} {vals : List (Option MemCell)}
    (hthread : ∃ c g t, a = .thread c g t)
    (howned : ∀ x ∈ es, x.actor.within a)
    (hhist : ∀ x ∈ m.history, ∀ b, x.program? = some b → x.owner = b)
    (hfg : FireGroup (k15CursorLaunch w) a m es final vals) :
    ∀ x ∈ final.history, ∀ b, x.program? = some b → x.owner = b := by
  induction hfg with
  | nil _ => exact hhist
  | @cons s x mem pending v xs final vs _ _ _ _ _ ih =>
    apply ih (fun y hy => howned y (List.mem_cons_of_mem _ hy))
    intro occ hocc b hb
    rcases List.mem_append.mp hocc with hpre | hnew
    · exact hhist occ hpre b hb
    · simp only [List.mem_singleton] at hnew
      subst hnew
      simp only [Occurrence.program?, Option.some.injEq] at hb
      subst hb
      obtain ⟨c, g, t, rfl⟩ := hthread
      exact howned x (List.mem_cons_self ..)

private theorem k15RunInv_step {w : CellWrites} {c c' : Config K15State} {ch : Choice}
    (hinv : K15RunInv c) (hstep : step (k15CursorLaunch w) c ch c') :
    K15RunInv c' := by
  obtain ⟨hdom, hhist⟩ := hinv
  cases hstep with
  | @segment a _ _ _ hpc _ _ _ _ =>
    have hsome : (k15ThreadSpec a).isSome := hdom a (by simp [hpc])
    refine ⟨?_, ?_⟩
    · intro b hb
      by_cases hba : b = a
      · subst hba; exact hsome
      · exact hdom b (by simpa [Function.update, hba] using hb)
    · intro occ hocc b hb
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact hhist occ hpre b hb
      · simp only [List.mem_singleton] at hnew
        subst hnew
        simp only [Occurrence.program?, Option.some.injEq] at hb
        subst hb
        rfl
  | @fire a _ _ _ _ _ hpc howned hfg =>
    have hsome : (k15ThreadSpec a).isSome := hdom a (by simp [hpc])
    cases hspec : k15ThreadSpec a with
    | none => simp [hspec] at hsome
    | some pair =>
      obtain ⟨args, body⟩ := pair
      obtain ⟨rank, lane, ha, -, -⟩ := k15ThreadSpec_cases hspec
      refine ⟨?_, fireGroup_owner ⟨⟨rank.val, [0]⟩, 0, lane.val, ha⟩ howned hhist hfg⟩
      intro b hb
      by_cases hba : b = a
      · subst hba; exact hsome
      · exact hdom b (by simpa [Function.update, hba] using hb)
  | deliver _ _ _ _ _ _ _ =>
    refine ⟨hdom, ?_⟩
    intro occ hocc b hb
    rcases List.mem_append.mp hocc with hpre | hnew
    · exact hhist occ hpre b hb
    · simp only [List.mem_singleton] at hnew
      subst hnew
      cases hb

/-- Every occurrence attributed to program `a` in any reachable run of
`k15CursorLaunch` has `owner = a`. -/
theorem k15CursorLaunch_run_owner (w : CellWrites) {s : DistState} {sched : List Choice}
    {f : Config K15State} (hrun : Run (k15CursorLaunch w) ((k15CursorLaunch w).initial s) sched f) :
    ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a := by
  have hinv : ∀ {c f : Config K15State} {sched : List Choice},
      K15RunInv c → Run (k15CursorLaunch w) c sched f → K15RunInv f := by
    intro c f sched hc hr
    induction hr with
    | nil _ => exact hc
    | cons hs _ ih => exact ih (k15RunInv_step hc hs)
  exact (hinv (k15RunInv_initial w s) hrun).2

/-- Obligation 3 (`nestedPath`): every two occurrences of the same program in
any reachable run of `k15CursorLaunch` have nested owners (identical thread
owners). -/
theorem k15CursorLaunch_nestedPath (w : CellWrites) :
    ∀ s sched f, Run (k15CursorLaunch w) ((k15CursorLaunch w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f hrun x hx y hy a px py
  have hx' := k15CursorLaunch_run_owner w hrun x hx a px
  have hy' := k15CursorLaunch_run_owner w hrun y hy a py
  left
  rw [hx', hy']
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

/-- Obligation 4 (`uniqueThreadPath`): every explicit thread occurrence in any
reachable run of `k15CursorLaunch` belongs to the unique source path of that
thread. -/
theorem k15CursorLaunch_uniqueThreadPath (w : CellWrites) :
    ∀ s sched f, Run (k15CursorLaunch w) ((k15CursorLaunch w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f hrun x hx y hy c g t ox oy a b px py
  have hx' := k15CursorLaunch_run_owner w hrun x hx a px
  have hy' := k15CursorLaunch_run_owner w hrun y hy b py
  exact hx'.symm.trans (ox.trans (oy.symm.trans hy'))

/-- Unconditional `SoundLaunch` for the two-rank K15 cursor launch over
`agentProgramLocal` (#1066), superseding `#845`'s rank-0 `k15LaunchSound`
stand-in. Note: `SoundLaunch.rosters` will be added once `#1044` (`#818`)
merges. -/
theorem k15CursorLaunch_sound (w : CellWrites) :
    SoundLaunch (k15CursorLaunch w) where
  localNext := k15CursorLaunch_localNext w
  footprints := k15CursorLaunch_footprints w
  pidLength := k15CursorLaunch_pidLength w
  groups := k15CursorLaunch_groups w
  nestedPath := k15CursorLaunch_nestedPath w
  uniqueThreadPath := k15CursorLaunch_uniqueThreadPath w

/-! ## Non-degeneracy and `numRanks`-invariance witness -/

/-- Non-degeneracy witness AND `numRanks` invariance check (#1066): for every
`(rank, lane)` across both ranks and any `n : Nat`, `k15CursorLaunch` starts
the thread and emits its first expected `st` group identically from
`{ k15InitState with numRanks := n }`. -/
theorem k15CursorLaunch_nondegenerate (w : CellWrites) (rank lane : Fin 2) (n : Nat) :
    let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    let σ : DistState := { k15InitState with numRanks := n }
    ∃ s0 h t k,
      (k15CursorLaunch w).start a = some s0 ∧
      ((k15CursorLaunch w).program a).next s0 σ = .emitGroup h t k ∧
      ((k15CursorLaunch w).program a).next s0 k15InitState = .emitGroup h t k ∧
      (k15Expected rank.val lane.val).head? = some (h, t) := by
  dsimp only
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  let σ : DistState := { k15InitState with numRanks := n }
  have hspec := k15ThreadSpec_lane rank lane
  have hcuts := k15Cuts_eq_expected rank lane
  unfold cuts at hcuts
  obtain ⟨prep, hprep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨⟨group, rest⟩, hnextPrep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, _, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, _, hret⟩ := Option.bind_eq_some_iff.mp hcuts
  have hview0 : k15InitState.view a = default := k15InitState_view rank lane
  have hviewN : σ.view a = k15InitState.view a := rfl
  have hagent : (k15LaneArgs rank lane).agent = a := rfl
  have hctaA : a.cta? = some ⟨rank.val, [0]⟩ := rfl
  have hprep0 : prepareLocal (k15LaneArgs rank lane)
      (k15Body "flag" rank.val rank.val 2 1).start k15InitState = some prep := by
    simp [prepareLocal, hagent, hctaA, hview0, hprep]
  have hprepN : prepareLocal (k15LaneArgs rank lane)
      (k15Body "flag" rank.val rank.val 2 1).start σ = some prep := by
    simp [prepareLocal, hagent, hctaA, hviewN, hview0, hprep]
  have hdyn0 : (agentProgramLocal (k15LaneArgs rank lane)).next
      (k15Body "flag" rank.val rank.val 2 1).start k15InitState =
      .emitGroup (group.head.emission a) (group.tail.map (·.emission a)) (rest.resume group) := by
    simp [agentProgramLocal, hprep0, hnextPrep, hagent]
  have hdynN : (agentProgramLocal (k15LaneArgs rank lane)).next
      (k15Body "flag" rank.val rank.val 2 1).start σ =
      .emitGroup (group.head.emission a) (group.tail.map (·.emission a)) (rest.resume group) := by
    simp [agentProgramLocal, hprepN, hnextPrep, hagent]
  let s0 : K15State := ⟨a, (k15Body "flag" rank.val rank.val 2 1).start, k15LaneArgs rank lane,
    k15Body "flag" rank.val rank.val 2 1, hspec, .start⟩
  let h0 : Emission := group.head.emission a
  let t0 : List Emission := group.tail.map (·.emission a)
  let k0 : List (Option MemCell) → K15State := fun vs =>
    if hlen : vs.length = t0.length + 1 then
      ⟨a, rest.resume group vs, k15LaneArgs rank lane, k15Body "flag" rank.val rank.val 2 1, hspec,
        .step .start hdyn0 hlen⟩
    else s0
  refine ⟨s0, h0, t0, k0, ?_, ?_, ?_, ?_⟩
  · dsimp only [k15CursorLaunch]
    split
    · rename_i args' body' hsome; rw [hspec] at hsome; cases hsome; rfl
    · rename_i hnone; rw [hspec] at hnone; cases hnone
  · dsimp only [k15CursorLaunch, k15CursorProgram]
    split
    · rename_i hnone; rw [hspec] at hnone; cases hnone
    · rename_i args' body' hsome; rw [hspec] at hsome; cases hsome
      dsimp only
      rw [dif_pos rfl]
      split
      · rename_i heq; rw [hdynN] at heq; cases heq
      · rename_i h' t' k' heq
        rw [hdynN, Next.emitGroup.injEq] at heq
        obtain ⟨rfl, rfl, rfl⟩ := heq
        rfl
  · dsimp only [k15CursorLaunch, k15CursorProgram]
    split
    · rename_i hnone; rw [hspec] at hnone; cases hnone
    · rename_i args' body' hsome; rw [hspec] at hsome; cases hsome
      dsimp only
      rw [dif_pos rfl]
      split
      · rename_i heq; rw [hdyn0] at heq; cases heq
      · rename_i h' t' k' heq
        rw [hdyn0, Next.emitGroup.injEq] at heq
        obtain ⟨rfl, rfl, rfl⟩ := heq
        rfl
  · rw [← Option.some_inj.mp hret]; rfl

#axiomsClean k15Roster_eq
#axiomsClean k15Body_readFree
#axiomsClean k15LaneArgs_byteRangeRespects
#axiomsClean k15CursorLaunch_roster
#axiomsClean k15Cuts_eq_expected
#axiomsClean k15Cuts_steps
#axiomsClean k15CursorLaunch_emits_expected
#axiomsClean k15CursorLaunch_localNext
#axiomsClean k15CursorLaunch_footprints
#axiomsClean k15CursorLaunch_pidLength
#axiomsClean k15CursorLaunch_groups
#axiomsClean k15CursorLaunch_run_owner
#axiomsClean k15CursorLaunch_nestedPath
#axiomsClean k15CursorLaunch_uniqueThreadPath
#axiomsClean k15CursorLaunch_sound
#axiomsClean k15CursorLaunch_nondegenerate

end VeriTile.Tests.K15CursorLaunch
