import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.K11CursorLaunch

/-! #1047: Unconditional `SoundLaunch` (`localNext`, `footprints`, `pidLength`,
`groups`, `nestedPath`, `uniqueThreadPath`, `rosters`) for the two-rank K11 cursor launch
using `agentProgramLocal`, plus thread-agent `FootprintSound` / `NextLocal` for
every lane of the 128-thread CTA (including all 126 inactive lanes), and the
negative counterexample showing why raw `agentProgram` fails `NextLocal`. -/

namespace VeriTile.Tests.K11LocalSoundLaunch

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.TritonDistFrontend VeriTile.Tests.K11CursorLaunch
open private prepareLocal prepareIn from VeriTile.Staging.Dist.TritonDistProgram
open private k11CursorProgram k11InitState k11InitState_view from tests.lean.dist.K11CursorLaunch

/-! ## Read-free and static-byte-range properties of K11 -/

private def opReadFreeBool : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .negInf | .programId _ | .numPrograms _ | .ref _ _ _ | .arange _
  | .ptrBase _ | .makeBlockPtr _ _ _ _ _ _ => Bool.true
  | .broadcast e _ | .full _ e | .withPrecision _ _ e | .castFloat _ _ e
  | .castNatToInt e | .castIntToNat e | .castRealToInt8 e | .boolNot e
  | .natToReal e | .intToReal e | .sqrtRN e | .reduceSumInt _ _ e => opReadFreeBool e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b | .floorDiv _ _ a b
  | .mod _ _ a b | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b
  | .ge _ _ a b | .ne _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .natRequire a b | .intRequire a b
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
  | _, _, .intToReal x, h, s | _, _, .sqrtRN x, h, s | _, _, .reduceSumInt _ _ x, h, s => by
    simp only [opReads]
    exact opReads_empty_of_bool x h s
  | _, _, .add _ _ a b, h, s | _, _, .sub _ _ a b, h, s | _, _, .mul _ _ a b, h, s
  | _, _, .div _ _ a b, h, s | _, _, .floorDiv _ _ a b, h, s | _, _, .mod _ _ a b, h, s
  | _, _, .lt _ _ a b, h, s | _, _, .le _ _ a b, h, s | _, _, .eq _ _ a b, h, s
  | _, _, .gt _ _ a b, h, s | _, _, .ge _ _ a b, h, s | _, _, .ne _ _ a b, h, s
  | _, _, .boolAnd _ a b, h, s | _, _, .boolOr _ a b, h, s
  | _, _, .natRequire a b, h, s | _, _, .intRequire a b, h, s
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
  | _, _, .libdeviceRsqrt _, h, _ | _, _, .tanh _, h, _ | _, _, .sin _, h, _
  | _, _, .cos _, h, _ | _, _, .tan _, h, _ | _, _, .atan _, h, _
  | _, _, .cosh _, h, _ | _, _, .sinh _, h, _ | _, _, .erf _, h, _
  | _, _, .minPosInf _, h, _ | _, _, .max2 _ _ _, h, _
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
  | .dl _ | .simtParam _ | .extra .barrier | .extra (.compareExchangeSpin ..) => Bool.true
  | _ => Bool.false

private theorem callReadFree_of_bool {c : Call} (h : callReadFreeBool c = Bool.true) :
    c.ReadFree := by
  cases c with
  | dl _ | simtParam _ => trivial
  | extra ec =>
    cases ec with
    | barrier | compareExchangeSpin _ _ _ _ => trivial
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

/-- Every statement and distributed call in `k11Body "flag" rank` is read-free
(no memory loads outside the emitted synchronization events, and `readLane = none`). -/
theorem k11Body_readFree (rank : Fin 2) :
    Nodes.ReadFree (k11Body "flag" rank.val).nodes := by
  fin_cases rank <;> exact nodesReadFree_of_bool (by rfl)

/-- `k11LaneArgs rank lane` uses a memory-independent byte-range resolver (`fun _ _ _ _ => none`). -/
theorem k11LaneArgs_byteRangeRespects (rank lane : Fin 2) :
    (k11LaneArgs rank lane).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ (fun _ _ _ => none) (fun _ => rfl) ∅

/-- `LaunchArgs` for any lane `0..127` of the 4-warp / 128-thread K11 CTA on rank `rank`. -/
def k11Full128LaneArgs (rank : Fin 2) (lane : Fin 128) : LaunchArgs :=
  { launchArgs (.cta ⟨rank.val, [0]⟩) with
    agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    wholeCta := Bool.false
    threadCount := 128 }

theorem k11Full128LaneArgs_byteRangeRespects (rank : Fin 2) (lane : Fin 128) :
    (k11Full128LaneArgs rank lane).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ (fun _ _ _ => none) (fun _ => rfl) ∅

/-! ## Reachable cursors under `agentProgramLocal` -/

/-- Cursors reachable from `start` under `agentProgramLocal args`. -/
inductive K11LocalReachable (args : LaunchArgs) (start : Cursor) : Cursor → Prop where
  | start : K11LocalReachable args start start
  | step {pc σ h t k vs} :
      K11LocalReachable args start pc →
      (agentProgramLocal args).next pc σ = .emitGroup h t k →
      vs.length = t.length + 1 →
      K11LocalReachable args start (k vs)

theorem K11LocalReachable.validWork {args : LaunchArgs} {rank : Fin 2} {pc : Cursor}
    (hreach : K11LocalReachable args (k11Body "flag" rank.val).start pc) :
    pc.ValidWork args.agent := by
  induction hreach with
  | start => exact Body.start_validWork _ (k11Body_atomicCasModes rank)
  | step _ hnext _ ih => exact (agentProgramLocal_next_validGroup ih hnext).2.2 _

theorem K11LocalReachable.readFree {args : LaunchArgs} {rank : Fin 2} {pc : Cursor}
    (hreach : K11LocalReachable args (k11Body "flag" rank.val).start pc) :
    pc.ReadFree := by
  induction hreach with
  | start => exact Body.start_readFree (k11Body_readFree rank)
  | step _ hnext _ ih => exact agentProgramLocal_next_readFree ih hnext _

/-- Thread-agent `NextLocal` congruence and `FootprintSound` for EVERY lane
`0..127` of the 128-thread K11 CTA (both active lanes `0, 1` and all 126
inactive lanes `2..127`) at every reachable cursor of `agentProgramLocal` (#1047). -/
theorem k11Full128_thread_local_and_footprint (rank : Fin 2) (lane : Fin 128) {pc : Cursor}
    (hreach : K11LocalReachable (k11Full128LaneArgs rank lane)
      (k11Body "flag" rank.val).start pc) :
    (∀ σ₁ σ₂, DistState.SameLocal (k11Full128LaneArgs rank lane).agent σ₁ σ₂ →
      (agentProgramLocal (k11Full128LaneArgs rank lane)).next pc σ₁ =
        (agentProgramLocal (k11Full128LaneArgs rank lane)).next pc σ₂) ∧
    ((agentProgramLocal (k11Full128LaneArgs rank lane)).segment pc).FootprintSound := by
  have hrf : pc.ReadFree := hreach.readFree
  have hbr := k11Full128LaneArgs_byteRangeRespects rank lane
  refine ⟨fun σ₁ σ₂ hl => agentProgramLocal_next_congr_of_readFree hbr hrf hl,
    agentProgramLocal_segment_footprintSound_of_readFree (c := ⟨rank.val, [0]⟩) rfl hbr hrf⟩

/-! ## Two-rank K11 local-preparation cursor launch -/

/-- Reachable cursor wrapper for the two-rank K11 launch over `agentProgramLocal`. -/
structure K11LocalState where
  owner : Agent
  cursor : Cursor
  spec : ∃ args body, k11ThreadSpec owner = some (args, body) ∧
    K11LocalReachable args body.start cursor

theorem K11LocalState.cursor_readFree (s : K11LocalState) : s.cursor.ReadFree := by
  obtain ⟨args, body, hspec, hreach⟩ := s.spec
  obtain ⟨rank, lane, -, rfl, rfl⟩ := k11ThreadSpec_cases hspec
  exact hreach.readFree

private noncomputable def k11LocalProgram (a : Agent) : AgentProgram K11LocalState :=
  match hspec : k11ThreadSpec a with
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

/-- Two-rank K11 cursor launch built from `agentProgramLocal` over `Body.threadArgs`.
Both rank 0 and rank 1 launch their two active CTA threads
(`.thread ⟨rank, [0]⟩ 0 0` and `.thread ⟨rank, [0]⟩ 0 1`), delegating segments
and valid-length continuations to `agentProgramLocal` (no `σ.numRanks` guard);
a continuation called with a value list of the wrong length restarts at
`body.start` (which `FireGroup` never triggers).

Limits (what this launch does not cover):
- one CTA per rank (`gridRank = 1`);
- two active threads per CTA (`threadCount := 2`; the pinned 4-warp / 128-thread
  AOT launch's 126 inactive lanes are unlaunched here and receive the empty
  segment, while `k11Full128_thread_local_and_footprint` separately establishes
  `NextLocal` and `FootprintSound` for all 128 source-cursor lanes);
- `local_rank = rank` on one node;
- `localNext`, `footprints`, and `groups` are proved over the `K11LocalState`
  reachable-cursor wrapper rather than over arbitrary unreachable `Cursor` values. -/
noncomputable def k11LocalLaunch (w : CellWrites) : Launch K11LocalState where
  program := k11LocalProgram
  start a := match h : k11ThreadSpec a with
    | some (args, body) => some ⟨a, body.start, args, body, h, .start⟩
    | none => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨0, [0]⟩ 0 => (k11Programs 0).map (List.map Prod.fst)
    | .phase ⟨1, [0]⟩ 0 => (k11Programs 1).map (List.map Prod.fst)
    | _ => none
  cells := w

/-! ## Unconditional `SoundLaunch` proofs (#1047) -/

/-- Gap 1 (`localNext`): every agent program in `k11LocalLaunch` satisfies
`AgentProgram.NextLocal`, including across states with different `numRanks`. -/
theorem k11LocalLaunch_localNext (w : CellWrites) :
    ∀ a, ((k11LocalLaunch w).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  dsimp only [k11LocalLaunch, k11LocalProgram] at hlocal ⊢
  split
  · rfl
  · rename_i args body hspec
    have hlocal' : DistState.SameLocal args.agent σ τ := by
      split at hlocal
      · rename_i hnone; rw [hspec] at hnone; cases hnone
      · rename_i args' body' hsome
        rw [hspec] at hsome; cases hsome
        exact hlocal
    obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k11ThreadSpec_cases hspec
    by_cases ho : pc.owner = .thread ⟨rank.val, [0]⟩ 0 lane.val
    · have hcongr :
          (agentProgramLocal (k11LaneArgs rank lane)).next pc.cursor σ =
            (agentProgramLocal (k11LaneArgs rank lane)).next pc.cursor τ :=
        agentProgramLocal_next_congr_of_readFree
          (k11LaneArgs_byteRangeRespects rank lane) pc.cursor_readFree hlocal'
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

/-- Gap 2 (`footprints`): every agent (active K11 threads AND all inactive lanes /
non-launched agents) at every `K11LocalState` satisfies `Segment.FootprintSound`. -/
theorem k11LocalLaunch_footprints (w : CellWrites) :
    ∀ a pc, (((k11LocalLaunch w).program a).segment pc).FootprintSound := by
  intro a pc
  dsimp only [k11LocalLaunch, k11LocalProgram]
  split
  · exact emptySegment_footprintSound a
  · rename_i args body hspec
    obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k11ThreadSpec_cases hspec
    exact agentProgramLocal_segment_footprintSound_of_readFree
      (c := ⟨rank.val, [0]⟩) rfl (k11LaneArgs_byteRangeRespects rank lane) pc.cursor_readFree

/-- `pidLength` for `k11LocalLaunch`. -/
theorem k11LocalLaunch_pidLength (w : CellWrites) :
    ∀ a c, ((k11LocalLaunch w).start a).isSome → a.cta? = some c →
      c.pid.length = (k11LocalLaunch w).gridRank c.rank := by
  intro a c hstart hcta
  dsimp only [k11LocalLaunch] at hstart ⊢
  split at hstart
  · rename_i args body hspec
    obtain ⟨rank, lane, rfl, -, -⟩ := k11ThreadSpec_cases hspec
    simp [Agent.cta?] at hcta
    subst hcta
    rfl
  · cases hstart

/-- `groups` for `k11LocalLaunch`. -/
theorem k11LocalLaunch_groups (w : CellWrites) :
    ∀ a pc s h t k, ((k11LocalLaunch w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k hnext
  dsimp only [k11LocalLaunch, k11LocalProgram] at hnext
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
        obtain ⟨rank, lane, rfl, rfl, rfl⟩ := k11ThreadSpec_cases hspec
        obtain ⟨a', b', hs', hreach⟩ := pc.spec
        rw [ho, hspec] at hs'
        cases hs'
        have hvalid := hreach.validWork
        obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup hvalid hn
        exact ⟨hcas, hwithin⟩
    · rw [dif_neg ho] at hnext; cases hnext

private def K11LocalRunInv (c : Config K11LocalState) : Prop :=
  (∀ a, (c.pc a).isSome → (k11ThreadSpec a).isSome) ∧
  (∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a)

private theorem k11LocalRunInv_initial (w : CellWrites) (s : DistState) :
    K11LocalRunInv ((k11LocalLaunch w).initial s) := by
  refine ⟨?_, fun _ hx => nomatch hx⟩
  intro a hpc
  dsimp only [Launch.initial, k11LocalLaunch] at hpc
  split at hpc
  · rename_i args body hspec; simp [hspec]
  · cases hpc

private theorem fireGroup_owner {w : CellWrites} {a : Agent} {m final : Machine}
    {es : List Emission} {vals : List (Option MemCell)}
    (hthread : ∃ c g t, a = .thread c g t)
    (howned : ∀ x ∈ es, x.actor.within a)
    (hhist : ∀ x ∈ m.history, ∀ b, x.program? = some b → x.owner = b)
    (hfg : FireGroup (k11LocalLaunch w) a m es final vals) :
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

private theorem k11LocalRunInv_step {w : CellWrites} {c c' : Config K11LocalState} {ch : Choice}
    (hinv : K11LocalRunInv c) (hstep : step (k11LocalLaunch w) c ch c') :
    K11LocalRunInv c' := by
  obtain ⟨hdom, hhist⟩ := hinv
  cases hstep with
  | @segment a _ _ _ hpc _ _ _ _ =>
    have hsome : (k11ThreadSpec a).isSome := hdom a (by simp [hpc])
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
    have hsome : (k11ThreadSpec a).isSome := hdom a (by simp [hpc])
    cases hspec : k11ThreadSpec a with
    | none => simp [hspec] at hsome
    | some pair =>
      obtain ⟨args, body⟩ := pair
      obtain ⟨rank, lane, ha, -, -⟩ := k11ThreadSpec_cases hspec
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

theorem k11LocalLaunch_run_owner (w : CellWrites) {s : DistState} {sched : List Choice}
    {f : Config K11LocalState} (hrun : Run (k11LocalLaunch w) ((k11LocalLaunch w).initial s) sched f) :
    ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a := by
  have hinv : ∀ {c f : Config K11LocalState} {sched : List Choice},
      K11LocalRunInv c → Run (k11LocalLaunch w) c sched f → K11LocalRunInv f := by
    intro c f sched hc hr
    induction hr with
    | nil _ => exact hc
    | cons hs _ ih => exact ih (k11LocalRunInv_step hc hs)
  exact (hinv (k11LocalRunInv_initial w s) hrun).2

/-- `nestedPath` for `k11LocalLaunch`. -/
theorem k11LocalLaunch_nestedPath (w : CellWrites) :
    ∀ s sched f, Run (k11LocalLaunch w) ((k11LocalLaunch w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f hrun x hx y hy a px py
  have hx' := k11LocalLaunch_run_owner w hrun x hx a px
  have hy' := k11LocalLaunch_run_owner w hrun y hy a py
  left
  rw [hx', hy']
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

/-- `uniqueThreadPath` for `k11LocalLaunch`. -/
theorem k11LocalLaunch_uniqueThreadPath (w : CellWrites) :
    ∀ s sched f, Run (k11LocalLaunch w) ((k11LocalLaunch w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f hrun x hx y hy c g t ox oy a b px py
  have hx' := k11LocalLaunch_run_owner w hrun x hx a px
  have hy' := k11LocalLaunch_run_owner w hrun y hy b py
  exact hx'.symm.trans (ox.trans (oy.symm.trans hy'))

/-! ## `rosters` (#818 B)

Each lane makes one `add 1` arrival on its CTA phase counter (roster of two)
and then waits for `ge 2`. The run invariant `K11RunInv`: the trace entries of
each lane are a prefix of its four pilot groups, and its program state still
cuts the rest of them from a block state that agrees with the lane's current
view on every field but memory. Other agents change that view only in memory,
so the agreement survives their steps. -/

open private blockAgree_empty_of_sameLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private bumpMem from VeriTile.Dist.Exec

private abbrev laneAgent (rank lane : Fin 2) : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val

private theorem laneAgent_inj {r l r' l' : Fin 2} (h : laneAgent r l = laneAgent r' l') :
    r = r' ∧ l = l' := by
  injection h with h₁ _ h₃
  injection h₁ with h₄
  exact ⟨Fin.ext h₄, Fin.ext h₃⟩

/-- The trace entries of a list of groups. -/
private def groupEntries (gs : List K11Group) : VeriTile.Dist.Trace :=
  gs.flatMap fun g => (g.1 :: g.2).map fun x => (x.actor, x.event)

private theorem k11PilotGroups_eq (rank lane : Fin 2) :
    k11PilotGroups rank lane =
      [(⟨laneAgent rank lane, .wait (.word ⟨.global lane.val, "flag", rank.val⟩) .eq 0
            (.atomic .sys .relaxed), .noValue⟩,
          [⟨laneAgent rank lane, .bump ⟨.word ⟨.global lane.val, "flag", rank.val⟩, .set, 1,
            .atomic .sys .release⟩, .noValue⟩]),
       (⟨laneAgent rank lane, .wait (.word ⟨.global rank.val, "flag", lane.val⟩) .eq 1
            (.atomic .sys .acquire), .noValue⟩,
          [⟨laneAgent rank lane, .bump ⟨.word ⟨.global rank.val, "flag", lane.val⟩, .set, 0,
            .atomic .sys .relaxed⟩, .noValue⟩]),
       (⟨laneAgent rank lane, .bump ⟨.phase ⟨rank.val, [0]⟩ 0, .add, 1, .atomic .cta .release⟩,
          .noValue⟩, []),
       (⟨laneAgent rank lane, .wait (.phase ⟨rank.val, [0]⟩ 0) .ge 2 (.atomic .cta .acquire),
          .noValue⟩, [])] := by
  fin_cases rank <;> fin_cases lane <;> rfl

/-- Every pilot emission of a lane is its own and initiates no transfer. -/
private theorem k11Pilot_emission {rank lane : Fin 2} {g : K11Group}
    (hg : g ∈ k11PilotGroups rank lane) :
    ∀ x ∈ g.1 :: g.2, x.actor = laneAgent rank lane ∧ ∀ t, x.event ≠ .initiate t := by
  rw [k11PilotGroups_eq] at hg
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hg
  rcases hg with rfl | rfl | rfl | rfl <;> simp

private theorem k11LocalLaunch_roster (w : CellWrites) (rank : Fin 2) :
    (k11LocalLaunch w).roster (.phase ⟨rank.val, [0]⟩ 0) =
      some [.thread ⟨rank.val, [0]⟩ 0 0, .thread ⟨rank.val, [0]⟩ 0 1] := by
  fin_cases rank
  · change (k11Programs (0 : Fin 2)).map (List.map Prod.fst) = _
    rw [k11MatchesPilot 0]; rfl
  · change (k11Programs (1 : Fin 2)).map (List.map Prod.fst) = _
    rw [k11MatchesPilot 1]; rfl

/-- A lane's complete pilot script satisfies the discipline. -/
private theorem k11Pilot_discipline (w : CellWrites) (rank lane : Fin 2) :
    RosterDiscipline (k11LocalLaunch w) (groupEntries (k11PilotGroups rank lane)) := by
  have roster := k11LocalLaunch_roster w rank
  have mem : laneAgent rank lane ∈
      [Agent.thread ⟨rank.val, [0]⟩ 0 0, Agent.thread ⟨rank.val, [0]⟩ 0 1] := by
    fin_cases lane <;> simp
  have nodup : [Agent.thread ⟨rank.val, [0]⟩ 0 0, Agent.thread ⟨rank.val, [0]⟩ 0 1].Nodup := by
    simp
  rw [k11PilotGroups_eq]
  refine RosterDiscipline.of_entries fun i hi c barrier => ?_
  simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
    List.cons_append, List.nil_append, List.append_nil, List.length_cons, List.length_nil] at hi ⊢
  interval_cases i <;>
    simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons,
      List.take_zero] <;>
    refine ⟨fun b hb hc => ?_, fun cmp n m ms hw hr => ?_⟩
  all_goals first
    | (simp only [Event.bump?, reduceCtorEq] at hb; done)
    | (simp only [Event.wait.injEq, reduceCtorEq] at hw; done)
    | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
       simp [Counter.IsBarrier] at barrier; done)
    | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, -⟩ := hw
       simp [Counter.IsBarrier] at barrier; done)
    | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
       exact ⟨_, _, roster, nodup, rfl, mem, rfl, .inl (by simp [Trace.arrivals, Event.bump?])⟩)
    | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
       rw [roster, Option.some.injEq] at hr; subst hr
       refine ⟨mem, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?])

private theorem blockAgree_trans {s t u : BlockState} (h₁ : BlockAgree ∅ s t)
    (h₂ : BlockAgree ∅ t u) : BlockAgree ∅ s u :=
  ⟨fun _ _ h => False.elim h, h₁.regs.trans h₂.regs, h₁.pids.trans h₂.pids,
    h₁.undef.trans h₂.undef, h₁.numPids.trans h₂.numPids⟩

/-- A read-free cut replayed on a block state agreeing on every field but
memory: same group, continuation and code, agreeing result. -/
private theorem prepare_agree {args : LaunchArgs} {pc : Cursor} {s t : BlockState}
    {cut : CutResult} (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree)
    (agree : BlockAgree ∅ s t) (h : pc.prepare args s = some cut) :
    ∃ cut', pc.prepare args t = some cut' ∧ cut'.next = cut.next ∧
      cut'.evaluated.code = cut.evaluated.code ∧
      BlockAgree ∅ cut.evaluated.state cut'.evaluated.state ∧ pc.enter t = some t := by
  have valid : pc.invalid = Bool.false := by
    unfold Cursor.prepare at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, he, _⟩ := Option.bind_eq_some_iff.mp h
    unfold Cursor.enter at he
    cases hi : pc.invalid <;> simp_all
  have enter : ∀ u, pc.enter u = some u := fun u => by simp [Cursor.enter, valid, hrf.1]
  obtain ⟨cut', h', hn, hc, ha⟩ := Cursor.prepare_frame hbr h (enter s) agree
    (by rw [(Cursor.prepare_readFree hrf h).1])
  exact ⟨cut', h', hn, hc, ha, enter t⟩

/-- A program state of lane `(rank, lane)` that cuts the pilot groups after
the first `j`, from a block state agreeing with the lane's view of `σ`. -/
private def Resumes (rank lane : Fin 2) (j : Nat) (σ : DistState) (st : K11LocalState) : Prop :=
  st.owner = laneAgent rank lane ∧ ∃ s₀ n, BlockAgree ∅ s₀ (σ.view (laneAgent rank lane)) ∧
    k11Cuts (k11LaneArgs rank lane) st.cursor s₀ n = some ((k11PilotGroups rank lane).drop j)

private def LaneInv (rank lane : Fin 2) (c : Config K11LocalState) : Prop :=
  ∃ j, c.trace.filter (fun y => decide (y.1 = laneAgent rank lane)) =
      groupEntries ((k11PilotGroups rank lane).take j) ∧
    match c.pc (laneAgent rank lane) with
    | none => True
    | some (.ready st) => Resumes rank lane j c.mem st
    | some (.waiting h t k) => (k11PilotGroups rank lane)[j]? = some (h, t) ∧
        ∀ vs : List (Option MemCell), vs.length = t.length + 1 →
          Resumes rank lane (j + 1) c.mem (k vs)

private def K11RunInv (c : Config K11LocalState) : Prop :=
  c.pending = [] ∧ (∀ x, (c.pc x).isSome → ∃ rank lane, x = laneAgent rank lane) ∧
    (∀ y ∈ c.trace, ∃ rank lane, y.1 = laneAgent rank lane) ∧ ∀ rank lane, LaneInv rank lane c

private theorem LaneInv.frame {rank lane : Fin 2} {c c' : Config K11LocalState}
    (inv : LaneInv rank lane c) (pc : c'.pc (laneAgent rank lane) = c.pc (laneAgent rank lane))
    (tr : c'.trace.filter (fun y => decide (y.1 = laneAgent rank lane)) =
      c.trace.filter (fun y => decide (y.1 = laneAgent rank lane)))
    (agree : BlockAgree ∅ (c.mem.view (laneAgent rank lane)) (c'.mem.view (laneAgent rank lane))) :
    LaneInv rank lane c' := by
  obtain ⟨j, htr, hpc⟩ := inv
  have frame : ∀ {j st}, Resumes rank lane j c.mem st → Resumes rank lane j c'.mem st :=
    fun ⟨own, s₀, n, ag, cuts⟩ => ⟨own, s₀, n, blockAgree_trans ag agree, cuts⟩
  refine ⟨j, tr.trans htr, ?_⟩
  rw [pc]
  revert hpc
  rcases c.pc (laneAgent rank lane) with _ | _ | ⟨h, t, k⟩
  · exact id
  · exact frame
  · exact fun ⟨hj, rs⟩ => ⟨hj, fun vs hl => frame (rs vs hl)⟩

private theorem prepareLocal_lane {rank lane : Fin 2} {pc : Cursor} {σ : DistState} :
    prepareLocal (k11LaneArgs rank lane) pc σ =
      pc.prepare (k11LaneArgs rank lane) (σ.view (laneAgent rank lane)) := rfl

private theorem k11LocalLaunch_segment {w : CellWrites} {rank lane : Fin 2} {st : K11LocalState} :
    ((k11LocalLaunch w).program (laneAgent rank lane)).segment st =
      (agentProgramLocal (k11LaneArgs rank lane)).segment st.cursor := by
  dsimp only [k11LocalLaunch, k11LocalProgram]
  split
  · rename_i hnone; rw [k11ThreadSpec_lane] at hnone; cases hnone
  · rename_i args body hsome; rw [k11ThreadSpec_lane] at hsome; cases hsome; rfl

private theorem k11LocalLaunch_next {w : CellWrites} {rank lane : Fin 2} {st : K11LocalState}
    {σ : DistState} (own : st.owner = laneAgent rank lane) :
    (∀ (_ : (agentProgramLocal (k11LaneArgs rank lane)).next st.cursor σ = .finish),
      ((k11LocalLaunch w).program (laneAgent rank lane)).next st σ = .finish) ∧
    ∀ h t k, (agentProgramLocal (k11LaneArgs rank lane)).next st.cursor σ = .emitGroup h t k →
      ∃ k', ((k11LocalLaunch w).program (laneAgent rank lane)).next st σ = .emitGroup h t k' ∧
        ∀ vs, vs.length = t.length + 1 →
          (k' vs).owner = laneAgent rank lane ∧ (k' vs).cursor = k vs := by
  dsimp only [k11LocalLaunch, k11LocalProgram]
  split
  · rename_i hnone; rw [k11ThreadSpec_lane] at hnone; cases hnone
  · rename_i args body hsome
    rw [k11ThreadSpec_lane] at hsome; cases hsome
    dsimp only
    rw [dif_pos own]
    refine ⟨fun hf => ?_, fun h t k he => ?_⟩
    · split
      · rfl
      · rename_i heq; rw [hf] at heq; cases heq
    · split
      · rename_i heq; rw [he] at heq; cases heq
      · rename_i h' t' k' heq
        rw [he] at heq; cases heq
        exact ⟨_, rfl, fun vs hl => by simp [hl]⟩

/-- A group fired from the pilot appends its entries, adds no pending
transfer and changes every view only in memory. -/
private theorem fireGroup_frame {P : Type} {l : Launch P} {a : Agent} {s f : Machine}
    {es : List Emission} {vs : List (Option MemCell)} (g : FireGroup l a s es f vs)
    (noInit : ∀ x ∈ es, ∀ t, x.event ≠ .initiate t) :
    f.history = s.history ++ es.map (.issued a) ∧ f.pending = s.pending ∧
      (∀ b, BlockAgree ∅ (s.mem.view b) (f.mem.view b)) ∧ vs.length = es.length := by
  induction g with
  | nil s => exact ⟨by simp, rfl, fun b => BlockState.AgreeOn.refl _ _, rfl⟩
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    obtain ⟨hh, hp, ha, hl⟩ := ih fun y hy => noInit y (.tail _ hy)
    have put : ∀ p u b, BlockAgree ∅ (s.mem.view b) ((l.cells.put s.mem p u).view b) :=
      fun p u b => blockAgree_empty_of_sameLocal (l.cells.local_frame _ _ _ b)
    have one : pending = s.pending ∧ ∀ b, BlockAgree ∅ (s.mem.view b) (mem.view b) := by
      cases fire with
      | load | fence | wait => exact ⟨rfl, fun b => BlockState.AgreeOn.refl _ _⟩
      | store => exact ⟨rfl, put _ _⟩
      | update => exact ⟨rfl, put _ _⟩
      | discardAdd => exact ⟨rfl, put _ _⟩
      | bump a b old _ =>
        refine ⟨rfl, ?_⟩
        unfold bumpMem
        split
        · exact put _ _
        · exact fun b => BlockState.AgreeOn.refl _ _
      | initiate a t _ => exact absurd rfl (noInit _ (.head _) t)
    exact ⟨by simp [hh], hp.trans one.1, fun b => blockAgree_trans (one.2 b) (ha b), by simp [hl]⟩

private theorem k11RunInv_initial (w : CellWrites) (σ : DistState) :
    K11RunInv ((k11LocalLaunch w).initial σ) := by
  have start : ∀ x, ((k11LocalLaunch w).start x).isSome → ∃ rank lane, x = laneAgent rank lane := by
    intro x hx
    dsimp only [k11LocalLaunch] at hx
    split at hx
    · rename_i args body hspec
      obtain ⟨rank, lane, rfl, -, -⟩ := k11ThreadSpec_cases hspec
      exact ⟨rank, lane, rfl⟩
    · cases hx
  refine ⟨rfl, fun x hx => start x (by simpa [Launch.initial] using hx),
    fun y hy => by simp [Launch.initial, Machine.trace] at hy, fun rank lane => ⟨0, ?_, ?_⟩⟩
  · simp [Launch.initial, Machine.trace, groupEntries]
  · have hst : (k11LocalLaunch w).start (laneAgent rank lane) =
        some ⟨laneAgent rank lane, (k11Body "flag" rank.val).start, k11LaneArgs rank lane,
          k11Body "flag" rank.val, k11ThreadSpec_lane rank lane, .start⟩ := by
      dsimp only [k11LocalLaunch]
      split
      · rename_i args body hsome; rw [k11ThreadSpec_lane] at hsome; cases hsome; rfl
      · rename_i hnone; rw [k11ThreadSpec_lane] at hnone; cases hnone
    simp only [Launch.initial, hst, Option.map_some]
    refine ⟨rfl, σ.view (laneAgent rank lane), 4, BlockState.AgreeOn.refl _ _, ?_⟩
    fin_cases rank <;> fin_cases lane <;> rfl'

private theorem k11RunInv_step {w : CellWrites} {c c' : Config K11LocalState} {ch : Choice}
    (inv : K11RunInv c) (move : step (k11LocalLaunch w) c ch c') : K11RunInv c' := by
  obtain ⟨pend, live, actors, lanes⟩ := inv
  cases move with
  | @segment a st seg mem atPC code owner _ success =>
    obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
    refine ⟨pend, fun x hx => ?_,
      fun y hy => actors y (by simpa [Machine.trace, Occurrence.event?] using hy), fun rank lane => ?_⟩
    · by_cases hxa : x = laneAgent r₀ l₀
      · exact ⟨r₀, l₀, hxa⟩
      · exact live x (by simpa [Function.update_of_ne hxa] using hx)
    by_cases same : laneAgent rank lane = laneAgent r₀ l₀
    · -- the lane's own segment
      obtain ⟨rfl, rfl⟩ := laneAgent_inj same
      obtain ⟨j, htr, hpc⟩ := lanes rank lane
      rw [atPC] at hpc
      obtain ⟨own, s₀, n, agree, cuts⟩ := hpc
      have hrf := st.cursor_readFree
      have hbr := k11LaneArgs_byteRangeRespects rank lane
      refine ⟨j, by simpa [Machine.trace, Occurrence.event?] using htr, ?_⟩
      simp only [Function.update_self]
      cases n with
      | zero =>
        unfold k11Cuts at cuts
        obtain ⟨prep, hprep, hg⟩ := Option.bind_eq_some_iff.mp cuts
        obtain ⟨_, hnone, -⟩ := Option.bind_eq_some_iff.mp hg
        obtain ⟨prep', hprep', hn, -⟩ := prepare_agree hbr hrf agree hprep
        have fin : (agentProgramLocal (k11LaneArgs rank lane)).next st.cursor c.mem = .finish := by
          have hnone' : prep.next = none :=
            Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone)
          unfold agentProgramLocal; dsimp only
          rw [prepareLocal_lane, hprep', Option.bind_some, hn, hnone']
        rw [(k11LocalLaunch_next (w := w) own).1 fin]
        trivial
      | succ n =>
        unfold k11Cuts at cuts
        obtain ⟨prep, hprep, cuts⟩ := Option.bind_eq_some_iff.mp cuts
        obtain ⟨⟨group, rest⟩, hnext, cuts⟩ := Option.bind_eq_some_iff.mp cuts
        obtain ⟨_, hread, cuts⟩ := Option.bind_eq_some_iff.mp cuts
        obtain ⟨tail, htail, hret⟩ := Option.bind_eq_some_iff.mp cuts
        have drop : (k11PilotGroups rank lane).drop j = _ := (Option.some.inj hret).symm
        have hrl : group.readLane = none :=
          Option.isNone_iff_eq_none.mp (by simpa [guard] using hread)
        obtain ⟨prep', hprep', hn, hcode, agree', enter⟩ := prepare_agree hbr hrf agree hprep
        have emit : (agentProgramLocal (k11LaneArgs rank lane)).next st.cursor c.mem =
            .emitGroup (group.head.emission (k11LaneArgs rank lane).agent)
              (group.tail.map (·.emission (k11LaneArgs rank lane).agent)) (rest.resume group) := by
          unfold agentProgramLocal; dsimp only
          rw [prepareLocal_lane, hprep', Option.bind_some, hn, hnext]
        obtain ⟨k', hk', hcont⟩ := (k11LocalLaunch_next (w := w) own).2 _ _ _ emit
        -- the segment wrote the cut's state back as the lane's view
        have hmem : mem.view (laneAgent rank lane) = prep'.evaluated.state := by
          rw [code, k11LocalLaunch_segment] at success
          have runs := Cursor.prepare_code_runs hprep' enter
          have hent : enterDist (k11LaneArgs rank lane) st.cursor c.mem = some c.mem := by
            simp [enterDist, hrf.1]
          unfold agentProgramLocal at success; dsimp only at success
          rw [prepareLocal_lane, hprep', hent] at success
          change (stepStmts prep'.evaluated.code (c.mem.view (laneAgent rank lane))).map
            (c.mem.setView (laneAgent rank lane)) = some mem at success
          rw [runs, Option.map_some, Option.some.injEq] at success
          rw [← success]
          exact DistState.view_setView_after_stepStmts (c := ⟨rank.val, [0]⟩) rfl c.mem _ runs
        rw [hk']
        refine ⟨?_, fun vs hl => ⟨(hcont vs hl).1, prep.evaluated.state, n, hmem ▸ agree', ?_⟩⟩
        · rw [← List.head?_drop, drop]; rfl
        · rw [(hcont vs hl).2, show rest.resume group vs = rest by simp [Cursor.resume, hrl],
            htail, ← List.drop_drop, drop]
          rfl
    · -- another lane's segment changes this lane's view only in memory
      obtain ⟨-, confined⟩ := (k11LocalLaunch_footprints w (laneAgent r₀ l₀) st).confined c.mem mem
        (code ▸ success)
      have hloc := confined (laneAgent rank lane)
        (by rw [← code, owner]; simpa [Agent.within] using same)
        (by rw [← code, owner]; simpa [Agent.within] using Ne.symm same)
      exact (lanes rank lane).frame (by simp [Function.update_of_ne same])
        (by simp [Machine.trace, Occurrence.event?]) (blockAgree_empty_of_sameLocal hloc)
  | @fire a h t k final values atPC _ events =>
    obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
    obtain ⟨j₀, htr₀, hpc₀⟩ := lanes r₀ l₀
    rw [atPC] at hpc₀
    obtain ⟨hj₀, resumes⟩ := hpc₀
    have pilot := k11Pilot_emission (List.mem_of_getElem? hj₀)
    obtain ⟨hh, hp, agree, hl⟩ := fireGroup_frame events fun x hx => (pilot x hx).2
    have trace : final.trace = c.trace ++ (h :: t).map fun x => (x.actor, x.event) := by
      simp [Machine.trace, hh, List.filterMap_map, Occurrence.event?]
    have newActor : ∀ y ∈ (h :: t).map (fun x => (x.actor, x.event)), y.1 = laneAgent r₀ l₀ := by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
      exact (pilot x hx).1
    refine ⟨hp.trans pend, fun x hx => ?_, fun y hy => ?_, fun rank lane => ?_⟩
    · by_cases hxa : x = laneAgent r₀ l₀
      · exact ⟨r₀, l₀, hxa⟩
      · exact live x (by simpa [Function.update_of_ne hxa] using hx)
    · change y ∈ final.trace at hy
      rw [trace, List.mem_append] at hy
      rcases hy with hy | hy
      · exact actors y hy
      · exact ⟨r₀, l₀, newActor y hy⟩
    by_cases same : laneAgent rank lane = laneAgent r₀ l₀
    · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
      refine ⟨j₀ + 1, ?_, ?_⟩
      · change final.trace.filter _ = _
        rw [trace, List.filter_append, htr₀,
          List.filter_eq_self.2 fun y hy => decide_eq_true (newActor y hy), List.take_add_one, hj₀]
        simp [groupEntries]
      · simp only [Function.update_self]
        obtain ⟨own, s₀, n, ag, cuts⟩ := resumes values (by simpa using hl)
        exact ⟨own, s₀, n, blockAgree_trans ag (agree _), cuts⟩
    · refine (lanes rank lane).frame (by simp [Function.update_of_ne same]) ?_ (agree _)
      change final.trace.filter _ = _
      have none : ((h :: t).map fun x => (x.actor, x.event)).filter
          (fun y => decide (y.1 = laneAgent rank lane)) = [] :=
        List.filter_eq_nil_iff.2 fun y hy hya =>
          same ((of_decide_eq_true hya).symm.trans (newActor y hy))
      rw [trace, List.filter_append, none, List.append_nil]
  | @deliver pre post o =>
    rename_i outstanding _ _ _ _ _ _
    rw [pend] at outstanding
    simp at outstanding

/-- #818 B: every reachable trace of the two-rank K11 launch keeps the roster
and phase discipline of both CTA phase counters. -/
theorem k11LocalLaunch_rosters (w : CellWrites) :
    ∀ s sched f, Run (k11LocalLaunch w) ((k11LocalLaunch w).initial s) sched f →
      RosterDiscipline (k11LocalLaunch w) f.trace := by
  intro s sched f run
  have go : ∀ {c d : Config K11LocalState} {cs}, Run (k11LocalLaunch w) c cs d →
      K11RunInv c → K11RunInv d := by
    intro c d cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k11RunInv_step inv first)
  obtain ⟨-, -, actors, lanes⟩ := go run (k11RunInv_initial w s)
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases hx : ∃ rank lane, x = laneAgent rank lane
  · obtain ⟨rank, lane, rfl⟩ := hx
    obtain ⟨j, htr, -⟩ := lanes rank lane
    rw [htr]
    refine (k11Pilot_discipline w rank lane).of_prefix
      ⟨groupEntries ((k11PilotGroups rank lane).drop j), ?_⟩
    rw [groupEntries, groupEntries, groupEntries, ← List.flatMap_append, List.take_append_drop]
  · rw [List.filter_eq_nil_iff.2 fun y hy hyx => hx (by
      obtain ⟨rank, lane, e⟩ := actors y hy
      exact ⟨rank, lane, (of_decide_eq_true hyx).symm.trans e⟩)]
    exact RosterDiscipline.of_quiet (by simp)

/-- **Unconditional `SoundLaunch` for the two-rank K11 cursor launch** (#1047),
closing both `localNext` (Gap 1) and thread-agent `footprints` (Gap 2) with
zero vacuous premises; `rosters` (#818 B) is `k11LocalLaunch_rosters`. -/
theorem k11LocalLaunch_sound (w : CellWrites) :
    SoundLaunch (k11LocalLaunch w) where
  localNext := k11LocalLaunch_localNext w
  footprints := k11LocalLaunch_footprints w
  pidLength := k11LocalLaunch_pidLength w
  groups := k11LocalLaunch_groups w
  nestedPath := k11LocalLaunch_nestedPath w
  uniqueThreadPath := k11LocalLaunch_uniqueThreadPath w
  rosters := k11LocalLaunch_rosters w

/-! ## Non-degeneracy and negative / regression check (`numRanks` counterexample) -/

/-- Non-degeneracy witness AND `numRanks` invariance check (#1047):
for every `(rank, lane)` thread and ANY `n : Nat` (including `n = 2`, `n = 3`,
and `n = 1`), `k11LocalLaunch` starts the thread and emits its first pilot CAS
group identically from `{ k11InitState with numRanks := n }`. -/
theorem k11LocalLaunch_numRanks_invariant (w : CellWrites) (rank lane : Fin 2) (n : Nat) :
    let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
    let σ : DistState := { k11InitState with numRanks := n }
    ∃ s0 h t k,
      (k11LocalLaunch w).start a = some s0 ∧
      ((k11LocalLaunch w).program a).next s0 σ = .emitGroup h t k ∧
      ((k11LocalLaunch w).program a).next s0 k11InitState = .emitGroup h t k ∧
      (k11PilotGroups rank lane).head? = some (h, t) := by
  dsimp only
  let a : Agent := .thread ⟨rank.val, [0]⟩ 0 lane.val
  let σ : DistState := { k11InitState with numRanks := n }
  have hspec := k11ThreadSpec_lane rank lane
  have hcuts := k11Cuts_eq_pilot rank lane
  unfold k11Cuts at hcuts
  obtain ⟨prep, hprep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨⟨group, rest⟩, hnextPrep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, _, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, _, hret⟩ := Option.bind_eq_some_iff.mp hcuts
  have hview0 : k11InitState.view a = default := k11InitState_view rank lane
  have hviewN : σ.view a = k11InitState.view a := rfl
  have hagent : (k11LaneArgs rank lane).agent = a := rfl
  have hctaA : a.cta? = some ⟨rank.val, [0]⟩ := rfl
  have hprep0 : prepareLocal (k11LaneArgs rank lane) (k11Body "flag" rank.val).start k11InitState =
      some prep := by
    simp [prepareLocal, hagent, hctaA, hview0, hprep]
  have hprepN : prepareLocal (k11LaneArgs rank lane) (k11Body "flag" rank.val).start σ =
      some prep := by
    simp [prepareLocal, hagent, hctaA, hviewN, hview0, hprep]
  have hdyn0 : (agentProgramLocal (k11LaneArgs rank lane)).next
      (k11Body "flag" rank.val).start k11InitState =
      .emitGroup (group.head.emission a) (group.tail.map (·.emission a)) (rest.resume group) := by
    simp [agentProgramLocal, hprep0, hnextPrep, hagent]
  have hdynN : (agentProgramLocal (k11LaneArgs rank lane)).next
      (k11Body "flag" rank.val).start σ =
      .emitGroup (group.head.emission a) (group.tail.map (·.emission a)) (rest.resume group) := by
    simp [agentProgramLocal, hprepN, hnextPrep, hagent]
  let s0 : K11LocalState := ⟨a, (k11Body "flag" rank.val).start, k11LaneArgs rank lane,
    k11Body "flag" rank.val, hspec, .start⟩
  let h0 : Emission := group.head.emission a
  let t0 : List Emission := group.tail.map (·.emission a)
  let k0 : List (Option MemCell) → K11LocalState := fun vs =>
    if hlen : vs.length = t0.length + 1 then
      ⟨a, rest.resume group vs, k11LaneArgs rank lane, k11Body "flag" rank.val, hspec,
        .step .start hdyn0 hlen⟩
    else s0
  refine ⟨s0, h0, t0, k0, ?_, ?_, ?_, ?_⟩
  · dsimp only [k11LocalLaunch]
    split
    · rename_i args' body' hsome; rw [hspec] at hsome; cases hsome; rfl
    · rename_i hnone; rw [hspec] at hnone; cases hnone
  · dsimp only [k11LocalLaunch, k11LocalProgram]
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
  · dsimp only [k11LocalLaunch, k11LocalProgram]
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

/-- Negative check (from the #1062 review and #1047 acceptance):
raw `k11CursorLaunch` (using `agentProgram` with `prepareIn`'s `numRanks` guard)
violates `AgentProgram.NextLocal`. On lane `(0, 0)` at its start cursor,
`k11InitState` (`numRanks := 2`) and `τ := { k11InitState with numRanks := 3 }`
satisfy both `DistState.AgreesOn` and `DistState.SameLocal`, yet `next` changes
from `.emitGroup ...` to `.finish`. -/
theorem k11CursorLaunch_not_nextLocal (w : CellWrites) :
    ¬ ∀ a, ((k11CursorLaunch w).program a).NextLocal := by
  intro hLocal
  let a : Agent := .thread ⟨0, [0]⟩ 0 0
  let τ : DistState := { k11InitState with numRanks := 3 }
  obtain ⟨s0, h0, t0, k0, hstart, hEmit, _⟩ := k11CursorLaunch_nondegenerate w 0 0
  change (k11CursorLaunch w).start a = some s0 at hstart
  change ((k11CursorLaunch w).program a).next s0 k11InitState = .emitGroup h0 t0 k0 at hEmit
  have hSpec0 : k11ThreadSpec a = some (k11LaneArgs 0 0, k11Body "flag" 0) := k11ThreadSpec_lane 0 0
  have hStartEq : s0 = ⟨a, (k11Body "flag" 0).start, k11LaneArgs 0 0, k11Body "flag" 0, hSpec0, .start⟩ := by
    dsimp only [k11CursorLaunch] at hstart
    split at hstart
    · rename_i args' body' hsome
      rw [hSpec0] at hsome; cases hsome
      exact (Option.some.inj hstart).symm
    · rename_i hnone
      rw [hSpec0] at hnone; cases hnone
  have hAgree : DistState.AgreesOn ((((k11CursorLaunch w).program a).segment s0).reads k11InitState)
      k11InitState τ := fun _ _ => rfl
  have hSame : DistState.SameLocal ((((k11CursorLaunch w).program a).segment s0).agent)
      k11InitState τ := by
    unfold DistState.SameLocal
    rfl
  have hEq := hLocal a s0 k11InitState τ hAgree hSame
  have hFin : ((k11CursorLaunch w).program a).next s0 τ = .finish := by
    subst hStartEq
    have hnextRaw : (agentProgram (k11LaneArgs 0 0)).next (k11Body "flag" 0).start τ = .finish := by
      simp [agentProgram, prepareIn, τ, k11LaneArgs, launchArgs]
    dsimp only [k11CursorLaunch, k11CursorProgram]
    split
    · rfl
    · rename_i args' body' hsome
      rw [hSpec0] at hsome; cases hsome
      dsimp only
      rw [dif_pos rfl]
      split
      · rfl
      · rename_i h' t' k' heq
        rw [hnextRaw] at heq
        cases heq
  rw [hEmit, hFin] at hEq
  cases hEq

#axiomsClean k11Body_readFree
#axiomsClean k11LaneArgs_byteRangeRespects
#axiomsClean k11Full128_thread_local_and_footprint
#axiomsClean k11LocalLaunch_localNext
#axiomsClean k11LocalLaunch_footprints
#axiomsClean k11LocalLaunch_pidLength
#axiomsClean k11LocalLaunch_groups
#axiomsClean k11LocalLaunch_run_owner
#axiomsClean k11LocalLaunch_nestedPath
#axiomsClean k11LocalLaunch_uniqueThreadPath
#axiomsClean k11LocalLaunch_rosters
#axiomsClean k11LocalLaunch_sound
#axiomsClean k11LocalLaunch_numRanks_invariant
#axiomsClean k11CursorLaunch_not_nextLocal

end VeriTile.Tests.K11LocalSoundLaunch
